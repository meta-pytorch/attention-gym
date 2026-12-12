"""Chat with a checkpoint decoded on the GPU by a megakernel (or a baseline backend), showing
output tokens per second.

    python -m attn_gym.warpdrive.examples.megakernel.chat --model Qwen/Qwen3-8B
    python -m attn_gym.warpdrive.examples.megakernel.chat --model Qwen/Qwen3-0.6B --backend compile
    python -m attn_gym.warpdrive.examples.megakernel.chat --model thinkingmachines/Inkling-2-Mini \
        --backend reference --prompt "Hi"

The checkpoint's ``config.json`` selects the model family (``FAMILIES``): Qwen3 dense and MoE
(``qwen_megakernel.chat``) or Inkling 2 Mini (``inkling_megakernel.chat``). A family builds a
``ChatModel``: its chat template, a prefill (one forward pass of the new prompt tokens into its
caches) and a ``DecodeBackend`` that decodes one token per step, or a ``MultiTokenBackend`` that
commits a variable number of tokens per step (speculative decoding).

Before the first prompt, the chat compiles the backend's kernels that are not in the compile
cache (``kernels()``; after a code change, all of them), several in parallel worker processes,
then warms up and captures its decode step, so the first turn starts decoding at once.

Each turn prefills the new prompt tokens, then decodes. A backend whose step is CUDA-graph
capturable decodes inside one graph of steps feeding up to SYNC_EVERY positions per replay,
sampling on the device; the host reads the tokens (and each step's count) once per replay and
streams their text while the next replay decodes. Other backends run the same steps eagerly.
The conversation's caches carry over between turns; when the chat template re-renders an
earlier turn differently, the caches are rebuilt from the start.
"""

import importlib
import json
import logging
import math
import os
import sys
import time
from dataclasses import dataclass, fields
from functools import partial
from pathlib import Path
from typing import Protocol, runtime_checkable

import torch
import typer
from rich.console import Console
from rich.progress import (
    BarColumn,
    DownloadColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
    TransferSpeedColumn,
)
from rich.text import Text

from attn_gym.warpdrive.cache import CacheStorageError, get_cache_path, precompile_calls

SYNC_EVERY = 8  # positions a replay may feed between host reads of the sampled tokens

# config.json model_type -> the family's module: ``DEFAULT_BACKEND``, ``OPTIONS`` (the
# family-specific ``ChatOptions`` fields it reads), ``check_options(options)``,
# ``checkpoint_dir(model, tqdm_class, options=options)`` (the local directory of the files the
# backend reads, downloaded if needed) and ``load_chat_model(checkpoint, options)``, which builds
# the ChatModel.
FAMILIES = {
    "qwen3": "attn_gym.warpdrive.examples.qwen_megakernel.chat",
    "qwen3_moe": "attn_gym.warpdrive.examples.qwen_megakernel.chat",
    "inkling2_loop": "attn_gym.warpdrive.examples.inkling_megakernel.chat",
}
SUPPORTED_MODELS = (
    "Qwen3 dense and MoE (e.g. Qwen/Qwen3-0.6B, Qwen/Qwen3-30B-A3B) or Inkling 2 Mini "
    "(thinkingmachines/Inkling-2-Mini or thinkingmachines/TML-d24-varloop-research), "
    "as a Hub repo or a local checkpoint directory"
)

app = typer.Typer(add_completion=False, help=__doc__.splitlines()[0])
console = Console()


class DecodeBackend(Protocol):
    """One decode step: feeds ``token`` (one-element device tensor) at position ``pos`` (one-element
    int32 device tensor), writes the model's caches there, and returns fp32 logits ``(vocab,)``.
    ``capturable``: the step reads both on the device and syncs nothing, so it can run inside a
    CUDA graph."""

    capturable: bool

    def kernels(self) -> list[tuple]:
        """The ``jit_cache`` compile calls ``(compile_fn, *args)`` its steps and prefill launch
        (``attn_gym.warpdrive.cache.precompile_calls``' items); empty without CuTeDSL kernels."""

    def step(self, token: torch.Tensor, pos: torch.Tensor) -> torch.Tensor: ...


@runtime_checkable
class MultiTokenBackend(Protocol):
    """A greedy step that commits ``1 .. tokens_per_step`` tokens (speculative decoding):
    ``decode`` feeds ``token`` at position ``pos + 1`` (``pos``: the last fed position, as
    ``DecodeBackend``'s callers keep it), then writes how many tokens it committed, ``count``,
    into ``out[0]`` and them into ``out[1 : 1 + count]`` (``out``: ``(1 + tokens_per_step,)``
    int64), the last one into ``token`` (not fed yet), and advances ``pos`` by ``count``. It
    may write the caches at up to ``tokens_per_step`` positions from ``pos + 1``.
    ``tokens_per_step`` is at most SYNC_EVERY; ``capturable`` as ``DecodeBackend``'s."""

    capturable: bool
    tokens_per_step: int

    def kernels(self) -> list[tuple]:
        """As ``DecodeBackend.kernels``."""

    def decode(self, token: torch.Tensor, pos: torch.Tensor, out: torch.Tensor) -> None: ...


@runtime_checkable
class EpochLimitedBackend(Protocol):
    def reserve_steps(self, steps: int) -> None:
        """Reserve launch generations for at most this many model steps on the current stream."""
        ...


class ChatModel(Protocol):
    """A model family's side of the chat."""

    backend: DecodeBackend | MultiTokenBackend
    label: str  # the backend as shown to the user
    max_len: int  # cache capacity in tokens
    stops: set[int]  # token ids that end a reply (not fed)

    def prompt_ids(self, messages: list[dict]) -> list[int]:
        """The conversation rendered by the chat template, ready for the model's reply."""

    def prefill(self, ids: list[int], start: int) -> torch.Tensor:
        """Feed ``ids`` at positions ``start ..`` into the caches; the last token's logits."""

    def reply_text(self, ids: list[int]) -> str:
        """The text shown for a partial or complete reply."""

    def assistant_message(self, ids: list[int]) -> dict:
        """The reply as a chat-template message, for the next turn's history."""


@dataclass(frozen=True)
class ChatOptions:
    """Settings from the command line. Family-specific ones default to None, meaning not given:
    each family applies its defaults, and ``check_options`` rejects those it does not read."""

    backend: str
    max_len: int = 4096
    temperature: float = 0.0  # 0: greedy
    engine: str | None = None  # Qwen megakernel GEMV engine
    thinking: bool | None = None  # Qwen3 thinking mode
    yarn_factor: float | None = None  # Qwen3 YaRN
    reasoning_effort: str | None = None  # Inkling
    verify_tokens: int | None = None  # Inkling speculative verify block
    loops: int | None = None  # Inkling target core passes
    adapter: str | None = None  # Inkling LoRA adapter merged into the attention weights


def quiet_libraries():
    """Hide library chatter the chat cannot act on: the Hub's server-sent advice (an
    unauthenticated-requests notice on every run) and transformers' config warnings (loading the
    tokenizer of a composite checkpoint such as Inkling 2's warns that its ``model_type`` is not
    the tokenizer config's). Errors still print; ``HF_HUB_VERBOSITY`` and
    ``TRANSFORMERS_VERBOSITY`` set by the user win."""
    os.environ.setdefault("HF_HUB_VERBOSITY", "error")
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    for name, var in (
        ("huggingface_hub", "HF_HUB_VERBOSITY"),
        ("transformers", "TRANSFORMERS_VERBOSITY"),
    ):
        if name in sys.modules:  # already configured its logger from the environment
            logging.getLogger(name).setLevel(os.environ[var].upper())


def download(model: str, checkpoint_dir) -> Path:
    """The local checkpoint directory of ``model`` (resolved by the family's ``checkpoint_dir``),
    drawing any Hub download as one progress bar of bytes written to disk. huggingface_hub's own
    tqdm bars (files fetched, network bytes and bytes written) would be three interleaved lines,
    and one line per redraw under a rich status. ``HF_HUB_DISABLE_PROGRESS_BARS`` and
    non-terminal output hide the bar. A local checkpoint path skips both."""
    if Path(model).exists():
        return checkpoint_dir(model)
    from huggingface_hub.utils import are_progress_bars_disabled
    from tqdm.std import tqdm  # huggingface_hub's dependency, needed only to download

    progress = Progress(
        TextColumn(f"downloading [bold]{model}[/]"),
        BarColumn(),
        DownloadColumn(),
        TransferSpeedColumn(),
        TimeRemainingColumn(),
        console=console,
        transient=True,
        disable=not console.is_terminal or are_progress_bars_disabled(),
    )

    class DiskBytes(tqdm):
        """Draws the snapshot's bytes-written bar on ``progress`` and hides the others: the
        file-count bar (unit "it") and the network-bytes bar, whose total is a guess."""

        def __init__(self, *args, **kwargs):
            kwargs.update(gui=True, disable=False)  # gui: count but print nothing
            super().__init__(*args, **kwargs)
            shown = self.unit == "B" and self.desc != "Downloading bytes"
            self.task = progress.add_task("", total=self.total or None) if shown else None

        def display(self, *_, **__):  # tqdm's refresh draws through here
            if self.task is not None:
                progress.update(self.task, completed=self.n, total=self.total or None)

        def clear(self, *_, **__):  # tqdm's clear writes to the terminal
            pass

    with progress:
        return checkpoint_dir(model, tqdm_class=DiskBytes)


def family_module(model: str):
    """The family module of a Hub repo or checkpoint directory, read from its ``config.json``
    (fetched alone, before any weights). A repo or directory without a readable one, and an
    unsupported ``model_type``, raise ``typer.BadParameter`` naming the supported models."""

    def unsupported(reason: str) -> typer.BadParameter:
        return typer.BadParameter(
            f"{reason}. Supported: {SUPPORTED_MODELS}.", param_hint="--model"
        )

    path = Path(model)
    if path.is_file():
        path = path.parent
    if path.is_dir():
        config = path / "config.json"
    else:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import (
            EntryNotFoundError,
            GatedRepoError,
            HFValidationError,
            RemoteEntryNotFoundError,
            RepositoryNotFoundError,
        )

        try:
            config = Path(hf_hub_download(model, "config.json"))
        except (RepositoryNotFoundError, RemoteEntryNotFoundError, HFValidationError) as error:
            if isinstance(error, GatedRepoError):  # exists: keep the Hub's access instructions
                raise unsupported(f"could not fetch {model!r}'s config.json: {error}") from error
            reason = (
                f"{model!r} is neither a checkpoint directory nor a Hub repo with a config.json"
            )
            raise unsupported(f"{reason} ({type(error).__name__})") from error
        except (OSError, EntryNotFoundError) as error:  # offline, network, auth
            raise unsupported(f"could not fetch {model!r}'s config.json: {error}") from error
    try:
        loaded = json.loads(config.read_text())
    except (OSError, ValueError) as error:
        raise unsupported(f"{model!r} has no readable config.json ({error})") from error
    match loaded:
        case {"model_type": str(model_type)} if model_type in FAMILIES:
            return importlib.import_module(FAMILIES[model_type])
        case {"model_type": str(model_type)}:
            known = sorted(FAMILIES)
            raise unsupported(f"unsupported model_type {model_type!r} (known: {known})")
        case _:
            raise unsupported(f"{model!r}'s config.json names no model_type")


def check_options(family, options: ChatOptions):
    """Reject the family-specific options that ``family`` does not read (``OPTIONS``), then apply
    the family's own checks."""
    family_specific = [f.name for f in fields(ChatOptions) if f.default is None]
    given = [name for name in family_specific if getattr(options, name) is not None]
    if foreign := [f"--{name.replace('_', '-')}" for name in given if name not in family.OPTIONS]:
        raise typer.BadParameter(f"options of another model family: {', '.join(foreign)}")
    family.check_options(options)


class CacheFull(typer.BadParameter):
    """A turn whose prompt and reply would not fit the caches."""


@dataclass
class Reply:
    """A decoded reply (``Chat.generate``)."""

    tokens: list[int]  # stop token excluded
    prompt_tokens: int  # tokens prefilled (past the cached prefix)
    prefill_s: float
    decode_s: float
    stopped: bool  # ended at a stop token, not at max_new_tokens or by the caller


class Chat:
    """A conversation whose caches hold every token fed so far (positions 0 .. len - 1)."""

    def __init__(self, model: ChatModel):
        if model.max_len <= SYNC_EVERY:  # a warm-up run writes positions 1 .. SYNC_EVERY
            raise CacheFull(f"max_len = {model.max_len} cannot hold a decode run from position 0")
        self.model = model
        self.messages: list[dict] = []
        self.cached: list[int] = []  # token ids whose cache entries are written
        self.pos = torch.zeros(1, device="cuda", dtype=torch.int32)
        self.graphs: dict[float, tuple] = {}  # temperature -> (graph, token in, rows out)

    @torch.no_grad()
    def prefill(self, ids: list[int]) -> tuple[torch.Tensor, int]:
        """Feed the tokens past the cached prefix; returns the last one's logits and how many
        tokens were fed."""
        if ids[: len(self.cached)] != self.cached or len(ids) == len(self.cached):
            self.cached = []  # the template re-rendered history: start over
        new = ids[len(self.cached) :]
        if isinstance(self.model.backend, EpochLimitedBackend):
            self.model.backend.reserve_steps(len(new))  # at most one step per prompt token
        logits = self.model.prefill(new, len(self.cached))
        self.cached = list(ids)
        return logits, len(new)

    def steps(self, token: torch.Tensor, out: torch.Tensor, temperature: float):
        """One run's decode steps: each feeds ``token`` at the next position (``self.pos`` + 1,
        on the device) and puts the next token into ``token``, recording the tokens it committed
        in its row of ``out`` (``[count, tokens ...]``; one sampled token in a one-token step,
        whose count column stays 1)."""
        backend = self.model.backend
        multi = isinstance(backend, MultiTokenBackend)
        for row in out:
            if multi:
                backend.decode(token, self.pos, row)
                continue
            self.pos.add_(1)
            logits = backend.step(token, self.pos)
            token.copy_(sample(logits, temperature))
            row[1].copy_(token[0])

    @torch.no_grad()
    def decoder(self, temperature: float):
        """``(run, token in, rows out)``: ``run()`` decodes from ``token`` by SYNC_EVERY //
        tokens_per_step steps (rows ``[count, tokens ...]``), so that it feeds at most
        SYNC_EVERY positions, replaying one CUDA graph when the backend is capturable."""
        if temperature in self.graphs:
            return self.graphs[temperature]
        backend = self.model.backend
        per_step = self.tokens_per_step(temperature)
        steps = SYNC_EVERY // per_step
        token = torch.zeros(1, device="cuda", dtype=torch.long)
        out = torch.ones(steps, 1 + per_step, device="cuda", dtype=torch.long)
        run = lambda: self.steps(token, out, temperature)
        reserve = backend.reserve_steps if isinstance(backend, EpochLimitedBackend) else None
        if backend.capturable:
            if reserve is not None:
                reserve(2 * steps)  # warm-up and capture, before switching streams
            # Warm-up and capture run real steps at positions 1 .. SYNC_EVERY (at most): the
            # cached prefix is gone, so the next prefill rebuilds from position 0.
            self.cached = []
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):  # warm up outside the capture
                self.pos.fill_(0)
                run()
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                run()
            run = graph.replay
        if reserve is not None:
            launch = run

            def run():
                reserve(steps)
                launch()

        self.graphs[temperature] = (run, token, out)
        return self.graphs[temperature]

    def tokens_per_step(self, temperature: float) -> int:
        """The backend's tokens per step, checked against SYNC_EVERY and ``temperature``."""
        backend = self.model.backend
        per_step = backend.tokens_per_step if isinstance(backend, MultiTokenBackend) else 1
        if not 1 <= per_step <= SYNC_EVERY:
            raise ValueError(f"tokens_per_step must be in 1 .. {SYNC_EVERY}, got {per_step}")
        if per_step > 1 and temperature > 0:
            raise typer.BadParameter("multi-token (speculative) backends decode greedily only")
        return per_step

    def reply(
        self, prompt: str, max_new_tokens: int | None, temperature: float, on_token
    ) -> Reply:
        """Answer ``prompt`` (``generate``). A rejected turn leaves the history unchanged."""
        model = self.model
        self.messages.append({"role": "user", "content": prompt})
        try:
            reply = self.generate(
                model.prompt_ids(self.messages), max_new_tokens, temperature, on_token
            )
        except Exception:
            self.messages.pop()
            raise
        self.messages.append(model.assistant_message(reply.tokens))
        return reply

    def room(self, ids: list[int]) -> int:
        """The most tokens a reply to the prompt ``ids`` may have. A run feeds up to SYNC_EVERY
        positions, writing cache rows past the last kept token; this much room keeps every row
        inside the caches."""
        return self.model.max_len - len(ids) - SYNC_EVERY - 1

    def generate(
        self, ids: list[int], max_new_tokens: int | None, temperature: float, on_token
    ) -> Reply:
        """Decode a reply to the rendered prompt ``ids``, streaming through
        ``on_token(ids, elapsed)``, which may return False to end the reply early (any other
        value continues).
        ``max_new_tokens``: None decodes until a stop token or full caches."""
        model = self.model
        check_temperature(temperature)
        self.tokens_per_step(temperature)
        room = self.room(ids)
        max_new_tokens = room if max_new_tokens is None else max_new_tokens
        if not 0 < max_new_tokens <= room:
            raise CacheFull(f"the conversation would pass max_len = {model.max_len}")
        run, fed, rows = self.decoder(temperature)  # before prefill: warm-up writes caches
        start = time.perf_counter()
        logits, prefilled = self.prefill(ids)
        token = sample(logits, temperature)
        stream = torch.cuda.current_stream(rows.device)
        stream.synchronize()
        prefill_s = time.perf_counter() - start
        # One run decodes up to SYNC_EVERY tokens on the GPU; the host then reads them, looks for
        # a stop token and streams text. A replayed graph decodes the next run meanwhile; an
        # eager run blocks the host, so the text streams first. Steps past a stop are discarded
        # (their cache rows are overwritten by the next prefill).
        stream_first = not model.backend.capturable
        host_rows = torch.empty_like(rows, device="cpu", pin_memory=True)

        def enqueue_readback():
            # A callback can switch the ambient stream between runs. Keep the producer and
            # pinned D2H copy on the stream we wait for before reading the CPU storage.
            with torch.cuda.stream(stream):
                run()
                host_rows.copy_(rows, non_blocking=True)

        fed.copy_(token)
        self.pos.fill_(len(self.cached) - 1)  # each step feeds at pos + 1
        out: list[int] = []
        tokens = [int(fed.item())]  # the prefill's token leads
        # Replays may overwrite the prompt's convolution history. Advertise a reusable prefix
        # only after decode completes, including a normal early stop requested by the callback.
        cached, self.cached = self.cached, []
        start = time.perf_counter()
        enqueue_readback()
        fed_count, done, stopped = 0, False, False  # tokens the runs fed
        while not done:
            stream.synchronize()
            for count, *committed in host_rows.tolist():
                tokens += committed[:count]
                fed_count += count  # a step feeds as many tokens as it commits
            for t in tokens:
                stopped = t in model.stops
                if stopped or len(out) == max_new_tokens:
                    done = True
                    break
                out.append(t)
            tokens = []
            if stream_first and on_token(out, time.perf_counter() - start) is False:
                done = True
            if not done:  # its buffers were read: the next run may overwrite them
                enqueue_readback()
            if not stream_first:
                keep_going = False
                try:
                    keep_going = on_token(out, time.perf_counter() - start) is not False
                finally:
                    if not keep_going and not done:
                        # Canceled with a replay in flight. The next turn may reuse its caches
                        # on the callback's stream; finish the overrun before returning.
                        stream.synchronize()
                done = done or not keep_going
        decode_s = time.perf_counter() - start
        cached.extend(out[:fed_count])  # the last run's final token was not fed
        self.cached = cached
        return Reply(out, prefilled, prefill_s, decode_s, stopped)

    def restart(self):
        self.messages, self.cached = [], []


def check_temperature(temperature: float):
    """A sampling temperature is finite; 0 (or less) decodes greedily."""
    if not math.isfinite(temperature):
        raise typer.BadParameter(f"--temperature must be finite, got {temperature}")


def sample(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """The next token as a one-element device tensor: no host sync."""
    if temperature <= 0:
        return logits.argmax().reshape(1)
    return torch.multinomial(torch.softmax(logits / temperature, dim=-1), 1)


def stats_line(tokens: int, seconds: float, prompt_tokens: int, prefill_s: float) -> Text:
    rate = tokens / seconds if seconds > 0 else 0.0
    line = Text()
    line.append(f"{rate:,.0f} tok/s", style="bold green")
    line.append(f"  {tokens} tokens in {seconds:.2f} s", style="dim")
    if tokens:
        line.append(f"  {1e3 * seconds / tokens:.2f} ms/token", style="dim")
    line.append(f"  prefill {prompt_tokens} tokens in {1e3 * prefill_s:.0f} ms", style="dim")
    return line


def compile_kernels(calls: list[tuple]):
    """Compile those of ``calls`` (``DecodeBackend.kernels``) missing from the disk cache,
    drawing their progress; says nothing when all are cached. Several compile in parallel worker
    processes (``precompile_calls``). A single one, and those the disk cache cannot hold
    (``CUTE_DSL_NO_CACHE``, a cache directory it cannot lock or write), compile here one at a
    time, as their first launch would."""
    disk = all(fn.disk_cache_enabled() for fn, *_ in calls)
    cold = [(fn, *args) for fn, *args in calls if not (disk and fn.is_cached(*args))]
    if not cold:
        return
    cache = str(get_cache_path()).replace(str(Path.home()), "~", 1)
    note = f"first run after a code change; cached in {cache} afterwards"
    console.print(f"[dim]compiling {len(cold)} kernels ({note if disk else 'disk cache off'})[/]")
    # A narrow line: rich drops the bar and counts when the columns overflow the terminal.
    progress = Progress(
        SpinnerColumn(),
        TextColumn("compiling kernels"),
        BarColumn(bar_width=24),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console,
        transient=True,
    )
    start = time.perf_counter()
    with progress:
        task = progress.add_task("", total=len(cold))

        def compile_here(calls: list[tuple]):
            for fn, *args in calls:
                fn(*args)  # the launch's own lookup, which compiles without a usable disk cache
                progress.advance(task)

        if not disk or len(cold) == 1:  # one kernel: skip the compiler process's startup
            compile_here(cold)
        else:
            try:
                precompile_calls(
                    cold,
                    workers=min(len(cold), os.cpu_count() or 1),
                    progress=lambda done, _: progress.update(task, completed=done),
                )
            except CacheStorageError as error:
                console.print(Text(f"{error}\ncompiling the rest in this process", "yellow"))
                compile_here([(fn, *args) for fn, *args in cold if not fn.is_cached(*args)])
    kernels = f"{len(cold)} kernel" + "s" * (len(cold) > 1)
    where = f" ({cache})" if disk else ""
    console.print(f"[dim]compiled {kernels} in {time.perf_counter() - start:.0f} s{where}[/]")


def prepare(chat: Chat, temperature: float):
    """Everything the first turn would otherwise wait for: the backend's cold kernels, then the
    decode warm-up and CUDA-graph capture at ``temperature`` (``Chat.decoder``)."""
    compile_kernels(chat.model.backend.kernels())
    with console.status("warming up the decode step"):
        chat.decoder(temperature)
        torch.cuda.synchronize()


def run_turn(chat: Chat, prompt: str, max_new_tokens: int | None, temperature: float):
    """Stream the reply as plain text (appended, so replies taller than the terminal keep
    scrolling), then its stats."""
    shown = 0  # characters of the reply already written

    def write(text: str):
        nonlocal shown
        console.out(text[shown:], end="", highlight=False)
        console.file.flush()
        shown = len(text)

    def on_token(out, elapsed):
        text = chat.model.reply_text(out)
        if not text.endswith("\ufffd"):  # wait for the rest of a multi-byte character
            write(text)

    reply = chat.reply(prompt, max_new_tokens, temperature, on_token)
    write(chat.model.reply_text(reply.tokens))
    console.print()
    console.print(
        stats_line(len(reply.tokens), reply.decode_s, reply.prompt_tokens, reply.prefill_s)
    )


def load_chat(family, model: str, options: ChatOptions) -> Chat:
    """The chat on ``family``'s model ``model`` (a Hub repo or checkpoint directory), its
    kernels compiled and its decode step captured (``prepare``)."""
    check_options(family, options)
    # Before the spinner (it garbles bars); the backend chooses the checkpoint files.
    checkpoint = download(model, partial(family.checkpoint_dir, options=options))
    with console.status(f"loading {model} for the {options.backend} backend"):
        chat_model = family.load_chat_model(checkpoint, options)
        torch.cuda.synchronize()
    chat = Chat(chat_model)
    prepare(chat, options.temperature)
    return chat


@app.command()
def main(
    model: str = typer.Option("Qwen/Qwen3-0.6B", help=f"the model: {SUPPORTED_MODELS}"),
    backend: str | None = typer.Option(
        None,
        help="decode backend of the model's family (an unknown name lists them). Default: the "
        "family's DEFAULT_BACKEND.",
    ),
    engine: str | None = typer.Option(
        None, help="Qwen megakernel engine: cuda_core (default) or tcgen05"
    ),
    max_len: int = typer.Option(4096, help="cache capacity (tokens)"),
    yarn_factor: float | None = typer.Option(
        None,
        help="Qwen3 YaRN RoPE factor over the pretraining context (32K for Qwen3; 4 gives 128K, "
        "as Qwen documents). Default: max_len / 32K when max_len passes the checkpoint's "
        "max_position_embeddings and it has no RoPE scaling of its own; 0 turns YaRN off.",
    ),
    max_new_tokens: int | None = typer.Option(
        None, help="cap on tokens per reply; default: until a stop token or full caches"
    ),
    temperature: float = typer.Option(0.0, help="0: greedy"),
    thinking: bool | None = typer.Option(None, help="Qwen3 thinking mode (default off)"),
    reasoning_effort: str | None = typer.Option(
        None,
        help="Inkling thinking effort: none, minimal, low (default), medium, high, xhigh, max "
        "or 0-0.99",
    ),
    loops: int | None = typer.Option(
        None,
        min=1,
        help="Inkling target core passes (checkpoint default; Varloop trained with 1–5)",
    ),
    adapter: str | None = typer.Option(
        None,
        help="Inkling LoRA adapter (Hub repo or directory) merged into the attention weights, "
        "e.g. harness-hub/Inkling-2-Mini-pi-adapted",
    ),
    verify_tokens: int | None = typer.Option(
        None, help="Inkling speculative backends' verify block k (default 4)"
    ),
    prompt: str | None = typer.Option(None, help="answer one prompt and exit"),
):
    check_temperature(temperature)
    quiet_libraries()
    family = family_module(model)
    backend = family.DEFAULT_BACKEND if backend is None else backend
    options = ChatOptions(
        backend=backend,
        engine=engine,
        max_len=max_len,
        temperature=temperature,
        thinking=thinking,
        yarn_factor=yarn_factor,
        reasoning_effort=reasoning_effort,
        verify_tokens=verify_tokens,
        loops=loops,
        adapter=adapter,
    )
    chat = load_chat(family, model, options)
    if prompt is not None:
        run_turn(chat, prompt, max_new_tokens, temperature)
        return
    console.print(
        f"[bold]{model}[/] on {chat.model.label}, {max_len} tokens. Empty line or Ctrl-D to quit."
    )
    while True:
        try:
            text = console.input("[bold cyan]you>[/] ")
        except (EOFError, KeyboardInterrupt):
            break
        if not text.strip():
            break
        try:
            run_turn(chat, text, max_new_tokens, temperature)
        except CacheFull:
            console.print(
                f"[yellow]The conversation filled max_len = {max_len}: starting over.[/]"
            )
            chat.restart()
            try:
                run_turn(chat, text, max_new_tokens, temperature)
            except CacheFull as error:
                console.print(f"[red]{error}[/]")


def run(default_model: str):
    """The CLI with another default ``--model`` (a family module's ``python -m`` entry)."""
    typer.main.get_command(app).main(default_map={"model": default_model})


if __name__ == "__main__":
    app()
