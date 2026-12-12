"""Inkling 2 Mini batch-one decode timings in CUDA graphs: each launch kind of the megakernel
decode step (``megakernel.InklingDecoder``) and the whole step, with the checkpoint's experts
as stored (``quant.load_quantized_inkling_weights``) and, in the same process, dequantized to
bf16 (``--bf16``, the default; also times the torch step ``fast.decode_step`` on them).

    python -m attn_gym.warpdrive.examples.inkling_megakernel.bench --context 1100

The cache is prefilled with ``context`` tokens by the oracle (``0 < context < max_len``);
every timed call decodes at that position with the inputs a real megakernel step produced
there, rewriting the same cache rows (a fixed-position, reused-buffer workload: weights larger
than L2 stream from DRAM, the caches and activations may stay in L2). Visits with the same
one-token kernel (and, when timing blocks, the same block kernel) share a row. Each graph
replays ``reps`` calls of that row's first launch back to back, with its message state saved
when the step ran it, and reports the time per call. The breakdown multiplies each kind's time
by its launches per step; the residual (step minus that sum) holds the gaps between launches,
whatever a repeated launch gains over its first run inside a step (a layer's ~54 MB of
attention weights may stay partly in L2 across repeats despite evict-first loads) and the
differences between a kind's launches. Graphs are timed in ``rounds`` interleaved rounds
(rotating order) and each row reports the median of the round medians. Default DVFS.

Every launch of a visit occupies the whole GPU (a cooperative grid of one CTA per SM): run the
benchmark alone on its GPU.
"""

import dataclasses
import json
from functools import partial
from pathlib import Path
from statistics import median_high
from typing import Annotated

import torch
import typer

from attn_gym.warpdrive.examples.bench_support import capture, provenance, time_graphs
from attn_gym.warpdrive.examples.inkling_megakernel import quant, ref
from attn_gym.warpdrive.examples.inkling_megakernel.fast import decode_step
from attn_gym.warpdrive.examples.inkling_megakernel.megakernel import (
    GateArgs,
    InklingDecoder,
    check_block_tokens,
)
from attn_gym.warpdrive.examples.inkling_megakernel.multi_tc_kernel import (
    InklingMultiTcVisitKernel,
)
from attn_gym.warpdrive.examples.megakernel.constants import BLOCK


def snapshot(value):
    """``value`` with the message state that later launches of the step overwrite copied: a
    ``GateArgs``' messages and message halves (``msg_kernel`` rewrites them every pass). The
    other arguments (weights, per-visit states, caches, position) keep their contents through
    the step."""
    if isinstance(value, GateArgs):
        return value._replace(mhalf=value.mhalf.clone(), messages=value.messages.clone())
    return value


class Recorder:
    """A runner whose calls also append themselves to ``calls``, ready to replay with the
    operands they read (``snapshot``)."""

    def __init__(self, runner, calls: list):
        self.runner, self.calls = runner, calls

    def __call__(self, *args, **kwargs):
        frozen = [snapshot(a) for a in args]
        self.calls.append(
            partial(self.runner, *frozen, **{k: snapshot(v) for k, v in kwargs.items()})
        )
        return self.runner(*args, **kwargs)


def launch_kinds(decoder: InklingDecoder) -> dict[str, tuple[str, int, int]]:
    """For each launch kind, its runner, representative call index and count per step."""
    config = decoder.config
    groups = {}
    for visit, layer, p in config.visits():
        args = (decoder.weights.layers[layer], layer, config.is_loop(layer) and p > 0)
        op = decoder.token_runners.visit.launch_of(*args).op
        block_op = None
        if decoder.block_tokens is not None:
            block_op = decoder.block_runners.visit.launch_of(*args).op
        groups.setdefault((op, block_op), []).append(visit)

    kinds = {}
    for (op, block_op), visits in groups.items():
        first = visits[0]
        attention = "full" if op.full else "sliding"
        messages = " + messages" if op.messages else ""
        formats = f"W={op.experts_format} A={op.activation_format}"
        kind = f"visit {first}: {attention}{messages}, {formats}"
        if block_op is not None:
            engine = "tcgen05" if isinstance(block_op, InklingMultiTcVisitKernel) else "mma.sync"
            kind += f", block={engine}"
        kinds[kind] = ("visit", first, len(visits))
    if config.num_passes > 1:
        kinds["messages"] = ("msg", 0, config.num_passes - 1)
    kinds["head"] = ("head", 0, 1)
    return kinds


def record_calls(decoder: InklingDecoder, tokens, pos, cache, block=False) -> dict[str, list]:
    """Every launch of one ``decoder`` step of ``tokens`` (``block``: a ``decode_block`` step),
    by runner (``visit``, ``msg``, ``head``), ready to replay."""
    runners = decoder.block_runners if block else decoder.token_runners
    calls = {name: [] for name in ("visit", "msg", "head")}
    recorders = {
        name: Recorder(runner, calls[name])
        for name in calls
        if (runner := getattr(runners, name)) is not None
    }
    decoder.step(dataclasses.replace(runners, **recorders), tokens.reshape(-1), pos, cache)
    expected = {
        "visit": decoder.config.num_visits,
        "msg": 0 if block else decoder.config.num_passes - 1,
        "head": 1,
    }
    for name, count in expected.items():
        if len(calls[name]) != count:
            raise RuntimeError(f"expected {count} {name} launches, recorded {len(calls[name])}")
    return calls


def union_sizes(decoder: InklingDecoder, tokens, pos, cache) -> list[int]:
    """The expert union's size at each visit of one ``decode_block`` step of ``tokens``
    (eager, synchronizing after every visit)."""
    sizes = []
    runner = decoder.block_runners.visit

    def visit(*args, **kwargs):
        out = runner(*args, **kwargs)
        sizes.append(int(runner.union_size().item()))
        return out

    decoder.step(dataclasses.replace(decoder.block_runners, visit=visit), tokens, pos, cache)
    return sizes


@torch.no_grad()
def main(
    context: Annotated[int, typer.Option(help="prefilled tokens; the decoded position")] = 1100,
    max_len: Annotated[int, typer.Option(help="cache capacity (a multiple of 64)")] = 2048,
    reps: Annotated[int, typer.Option(help="calls per launch graph replay")] = 20,
    rounds: Annotated[int, typer.Option(help="interleaved timing rounds (odd)")] = 5,
    iters: Annotated[int, typer.Option(help="replays per graph per round")] = 50,
    bf16: Annotated[bool, typer.Option(help="also time bf16 experts and the torch step")] = True,
    block_tokens: Annotated[
        int, typer.Option(help="also time decode_block steps of this many tokens (0: none)")
    ] = 8,
    checkpoint: str = "thinkingmachines/Inkling-2-Mini",
    json_out: Annotated[Path | None, typer.Option(help="write results, provenance")] = None,
):
    # Checked before the weights load: the capacity, the block size and the positions written.
    if max_len % BLOCK:
        raise typer.BadParameter(f"--max-len must be a multiple of {BLOCK}, got {max_len}")
    if block_tokens:
        check_block_tokens(block_tokens)
    if not 0 < context <= max_len - max(block_tokens, 1):
        raise typer.BadParameter(
            f"need 0 < context and context + max(block_tokens, 1) <= max_len, got {context}, "
            f"{block_tokens} and {max_len}"
        )
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    weights = quant.load_quantized_inkling_weights(checkpoint)
    memory = {"quantized": torch.cuda.memory_allocated() - before}
    config = weights.config
    cache = ref.InklingCache.empty(config, max_len)
    gen = torch.Generator(device="cuda").manual_seed(0)
    prompt = torch.randint(1000, 100000, (context,), device="cuda", generator=gen)
    token = quant.forward_tokens(weights, prompt, 0, cache).argmax().reshape(1)
    pos = torch.tensor([context], device="cuda", dtype=torch.int32)
    block = None
    if block_tokens:
        # The block: the megakernel's greedy continuation (a fully accepted verify block),
        # decoded on a scratch copy of the cache.
        scratch = ref.InklingCache(**{k: v.clone() for k, v in vars(cache).items()})
        greedy = InklingDecoder(weights)
        block, step_pos = [token], pos.clone()
        for _ in range(block_tokens - 1):
            block.append(greedy(block[-1], step_pos, scratch).argmax().reshape(1))
            step_pos += 1
        block = torch.cat(block)
        del scratch, greedy  # untimed: their memory goes to the bf16 model
    models = {"quantized": weights}
    if bf16:
        allocated = torch.cuda.memory_allocated()
        models["bf16"] = dense = quant.dequantized_weights(weights)
        # The bf16 model shares every tensor but the experts with the quantized one.
        stored = sum(e.nbytes for w in weights.layers for e in (w.w13, w.w2))
        memory["bf16"] = memory["quantized"] - stored + torch.cuda.memory_allocated() - allocated

    kinds = {}
    graphs = {}
    unions = {}
    for name, model in models.items():
        decoder = InklingDecoder(model, block_tokens=block_tokens or None)
        kinds[name] = launch_kinds(decoder)
        calls = record_calls(decoder, token, pos, cache)
        for kind, (runner, call, _) in kinds[name].items():
            graphs[f"{name}: {kind}"] = capture(calls[runner][call], reps)
        graphs[f"decode step: megakernel, {name}"] = capture(
            partial(decoder, token, pos, cache), 1
        )
        if block_tokens:
            calls = record_calls(decoder, block, pos, cache, block=True)
            for kind, (runner, call, _) in kinds[name].items():
                if runner != "msg":  # block visits fold the standalone message launches
                    graphs[f"{name}, T={block_tokens}: {kind}"] = capture(
                        calls[runner][call], reps
                    )
            graphs[f"block step: megakernel, {name}"] = capture(
                partial(decoder.decode_block, block, pos, cache), 1
            )
            unions[name] = union_sizes(decoder, block, pos, cache)
    if bf16:
        graphs["decode step: torch, bf16"] = capture(
            partial(decode_step, dense, token, pos, cache), 1
        )
    results = {name: median_high(us) for name, us in time_graphs(graphs, rounds, iters).items()}
    for name in models:
        width = max(40, max(map(len, kinds[name])))
        header = f"{name + ' experts: launch kind':{width}s} {'us/launch':>10s} {'per step':>9s}"
        if block_tokens:
            header += f" {'T=' + str(block_tokens):>10s} {'ratio':>6s}"
        print(header)
        launches = blocks = 0.0
        for kind, (runner, _, count) in kinds[name].items():
            us = results[f"{name}: {kind}"]
            launches += count * us
            line = f"{kind:{width}s} {us:10.1f} {count:9d}"
            if block_tokens:
                key = f"{name}, T={block_tokens}: {kind}"
                if runner == "msg":
                    line += f" {'folded':>10s} {'':>6s}"
                else:
                    block_us = results[key]
                    blocks += count * block_us
                    line += f" {block_us:10.1f} {block_us / us:6.2f}"
            print(line)
        step = results[f"decode step: megakernel, {name}"]
        print(f"{'launches (sum, us/step)':{width}s} {launches:10.1f} {'':9s} {blocks:10.1f}")
        if block_tokens:
            block_step = results[f"block step: megakernel, {name}"]
            print(f"{'step (us)':{width}s} {step:10.1f} {'':9s} {block_step:10.1f} "
                  f"{block_step / step:6.2f}")  # fmt: skip
            sizes = unions[name]
            print(f"{'expert union per visit':{width}s} mean {sum(sizes) / len(sizes):.1f}, min "
                  f"{min(sizes)}, max {max(sizes)} of {block_tokens} x top-k: {sizes}")  # fmt: skip
        print(f"{'model weights (GB)':{width}s} {memory[name] / 1e9:10.1f}")
    for name, us in results.items():
        if name.startswith(("decode step", "block step")):
            print(f"{name:40s} {us:10.1f} us")
    if json_out is not None:
        here = Path(__file__).parent
        sources = {p.stem: p for p in sorted(here.glob("*.py"))}
        arguments = {"context": context, "max_len": max_len, "reps": reps, "rounds": rounds,
                     "iters": iters, "bf16": bf16, "block_tokens": block_tokens}  # fmt: skip
        json_out.write_text(
            json.dumps(
                {
                    "results_us": results,
                    "weight_bytes": memory,
                    "union_sizes": unions,
                    **provenance(sources, arguments),
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    typer.run(main)
