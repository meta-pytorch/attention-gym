"""Qwen4-35B-A3B text chat. Prefill runs the eager oracle (the megakernel backend feeds short
prompts through its decode step instead); decode backends:

- ``megakernel`` (default, SM100 only): cooperative layer fusion over the oracle's
  position-indexed caches in CUDA graphs. ``visit`` forces one cooperative launch per layer;
  ``staged`` runs the same model with stream-ordered stage kernels. Their GEMV reductions
  can produce different greedy tokens from torch on close logits;
- ``torch``: ``fast.decode_step``, captured by the chat's CUDA graphs. Its grouped expert
  GEMMs are capturable on SM90-SM110 only (elsewhere ``grouped_mm`` syncs);
- ``reference``: eager oracle steps (a host sync per step).

    python -m attn_gym.warpdrive.examples.megakernel.chat --model Qwen/Qwen4-35B-A3B --prompt Hi
"""

from functools import partial
from pathlib import Path

import torch
import typer

from attn_gym.warpdrive.examples.megakernel.chat import SYNC_EVERY, ChatOptions, run
from attn_gym.warpdrive.examples.qwen4_megakernel import fast, geometry, ref

# Bound both the number of new queries and the oracle's fp32 attention score matrix
# (query heads, new queries, cached + new keys), including on a long conversation's cache miss.
PREFILL_CHUNK = 2048
PREFILL_SCORE_BYTES = 2 << 30


class Reference:
    capturable = False

    def __init__(self, weights: ref.Qwen4Weights, cache: ref.Qwen4Cache):
        self.weights, self.cache = weights, cache

    def kernels(self) -> list[tuple]:
        return []

    def step(self, token: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        return ref.forward_tokens(self.weights, token, int(pos.item()), self.cache)

    def prefill(self, ids: list[int], start: int) -> torch.Tensor:
        tokens = torch.tensor(ids, device=self.weights.embed.device)
        group = self.weights.config.index_group
        bytes_per_score = self.weights.config.num_q_heads * torch.float32.itemsize
        while tokens.numel():
            cap = min(PREFILL_CHUNK, tokens.numel())
            # start + cap is an upper bound on the actual span, even after shrinking the chunk.
            queries = PREFILL_SCORE_BYTES // (bytes_per_score * (start + cap))
            count = min(cap, max(group, queries // group * group))
            logits = ref.forward_tokens(self.weights, tokens[:count], start, self.cache)
            tokens = tokens[count:]
            start += count
        return logits


class Torch(Reference):
    capturable = True

    def __init__(self, weights: ref.Qwen4Weights, cache: ref.Qwen4Cache):
        major, _ = torch.cuda.get_device_capability(weights.embed.device)
        if not 9 <= major <= 11:
            raise ValueError("the torch backend's grouped_mm is capturable on SM90-SM110 only")
        super().__init__(weights, cache)

    def step(self, token: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        return fast.decode_step(self.weights, token, pos, self.cache)


# Keep the oracle for long prompts. On the staged backend, 32 / 256 / 1024 tokens took
# 0.18 / 1.47 / 5.87 s by step replay and 0.76 / 1.29 / 1.91 s by oracle (GB200, 2026-12-04).
ORACLE_PREFILL = 200


class Megakernel(Reference):
    capturable = True

    def __init__(self, weights: ref.Qwen4Weights, cache: ref.Qwen4Cache, *, layer_mode=None):
        # Imported here so that the torch and reference backends never load CuTeDSL.
        from attn_gym.warpdrive.examples.qwen4_megakernel.runner import Qwen4Megakernel

        super().__init__(weights, cache)
        self.runner = Qwen4Megakernel(weights, cache, layer_mode=layer_mode)
        device = weights.embed.device
        self.token = torch.zeros(1, device=device, dtype=torch.long)
        self.pos = torch.zeros(1, device=device, dtype=torch.int32)
        self.prefill_step: torch.cuda.CUDAGraph | None = None
        self.logits: torch.Tensor | None = None

    def kernels(self) -> list[tuple]:
        return self.runner.kernels()

    def step(self, token: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        return self.runner.step(token, pos)

    def prefill(self, ids: list[int], start: int) -> torch.Tensor:
        """Feed up to ``ORACLE_PREFILL`` tokens through the decode step, one CUDA-graph replay
        per token, so that their caches come from the same kernels as the reply; longer prompts
        go through the oracle."""
        if len(ids) > ORACLE_PREFILL:
            return super().prefill(ids, start)
        tokens = torch.tensor(ids, device=self.token.device)
        for i in range(len(ids)):
            self.token.copy_(tokens[i : i + 1])
            self.pos.fill_(start + i)
            if self.prefill_step is None:
                self.capture()  # replay idempotently rewrites the first token fed by warm-up
            self.prefill_step.replay()
        return self.logits.clone()  # the chat's decode graph overwrites the runner's logits

    def capture(self):
        """Capture one step on ``self.token`` and ``self.pos`` after an eager warm-up step,
        which feeds the current token at the current position."""
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            self.runner.step(self.token, self.pos)
        torch.cuda.current_stream().wait_stream(stream)
        self.prefill_step = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.prefill_step):
            self.logits = self.runner.step(self.token, self.pos)


BACKENDS = {
    "reference": Reference,
    "torch": Torch,
    "megakernel": Megakernel,
    "staged": partial(Megakernel, layer_mode="staged"),
    "visit": partial(Megakernel, layer_mode="visit"),
}
DEFAULT_BACKEND = "megakernel"
OPTIONS = frozenset({"thinking"})


def check_options(options: ChatOptions) -> None:
    if options.backend not in BACKENDS:
        raise typer.BadParameter(f"Qwen4 backends: {sorted(BACKENDS)}, got {options.backend!r}")
    group = ref.Qwen4Config.index_group
    if options.backend in {"megakernel", "visit", "staged"}:
        try:
            geometry.check_capacity(options.max_len, group)
            geometry.check_device(torch.device("cuda"))
        except ValueError as error:
            raise typer.BadParameter(str(error)) from error
    elif options.max_len % group:
        raise typer.BadParameter(f"--max-len must be a multiple of {group}")


def checkpoint_dir(path_or_repo: str | Path, tqdm_class=None, *, options: ChatOptions) -> Path:
    return ref.checkpoint_dir(path_or_repo, tqdm_class)


def assistant_message(text: str, thinking: bool) -> dict[str, str]:
    """Split a generated reply after the template's prefilled ``<think>`` or ``</think>``."""
    if thinking:
        reasoning, _, content = text.partition("</think>")
        return {"role": "assistant", "content": content, "reasoning_content": reasoning}
    return {"role": "assistant", "content": text}


class Qwen4ChatModel:
    def __init__(self, checkpoint: Path, options: ChatOptions):
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(ref.tokenizer_dir(checkpoint))
        weights = ref.load_qwen4_weights(checkpoint)
        config = weights.config
        # After discarding a chat replay, prefill at L needs the conv inputs back to L - lookback
        # and the GDN recurrent state at L - 1, untouched by the SYNC_EVERY discarded positions.
        lookback = max(config.linear_conv, config.ple_state)
        if lookback + SYNC_EVERY > ref.CONV_RING or SYNC_EVERY + 1 > ref.STATE_RING:
            raise ValueError(f"Qwen4 cache rings cannot rewind {SYNC_EVERY} positions")
        self.max_len, self.thinking = options.max_len, bool(options.thinking)
        cache = ref.Qwen4Cache.empty(config, self.max_len)
        self.backend = BACKENDS[options.backend](weights, cache)
        self.label = f"the {options.backend} backend"
        self.stops = ref.stop_tokens(self.tokenizer)

    def prompt_ids(self, messages: list[dict]) -> list[int]:
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            return_dict=False,
            add_generation_prompt=True,
            enable_thinking=self.thinking,
        )

    def prefill(self, ids: list[int], start: int) -> torch.Tensor:
        return self.backend.prefill(ids, start)

    def reply_text(self, ids: list[int]) -> str:
        # The opening tag is in the prompt; the generated text includes the closing tag.
        prefix = "<think>" if self.thinking and ids else ""
        return prefix + self.tokenizer.decode(ids, skip_special_tokens=False)

    def assistant_message(self, ids: list[int]) -> dict[str, str]:
        return assistant_message(
            self.tokenizer.decode(ids, skip_special_tokens=False), self.thinking
        )


def load_chat_model(checkpoint: Path, options: ChatOptions) -> Qwen4ChatModel:
    return Qwen4ChatModel(checkpoint, options)


if __name__ == "__main__":
    run("Qwen/Qwen4-35B-A3B")
