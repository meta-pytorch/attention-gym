"""Compare batch-one Qwen4 torch, staged, fused-half and full-visit decode on one checkpoint.

    python -m attn_gym.warpdrive.examples.qwen4_megakernel.bench --json-out qwen4.json

Context includes the token being decoded. Each CUDA graph repeatedly rewrites only that
position: fixed input pointers, identical prefix state and actual routing. Timings cover
whole graph replays, without per-kernel Python dispatch, sampling, or prefill. Weights may
stream from DRAM; no cache flush or clock lock is requested. The real checkpoint's modeled
minimum traffic is 6.80/6.82 GB per token at 1K/8K respectively (about 0.85 ms at the
GB200's nominal 8 TB/s, not a timing).
"""

import json
import math
import statistics
import time
from functools import partial
from pathlib import Path
from typing import Annotated

import torch
import typer

from attn_gym.warpdrive.examples.bench_support import (
    benchmark_cuda_graph_stats,
    capture,
    provenance,
    replay_timed,
    settle,
)
from attn_gym.warpdrive.examples.qwen4_megakernel import fast, geometry, ref
from attn_gym.warpdrive.examples.qwen4_megakernel.runner import Qwen4Megakernel


def graph_nodes(graph: torch.cuda.CUDAGraph) -> list[dict]:
    """One replay's ordered CUPTI nodes, in microseconds relative to its first CUDA node.

    Keep signed gaps: overlapping kernels can start before the preceding kernel finishes.
    This trace is collected *after* the uninstrumented benchmark.
    """
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        graph.replay()
        torch.cuda.synchronize()
    nodes = sorted(
        (e.time_range.start, e.time_range.end, e.name)
        for e in prof.events()
        if e.device_type == torch.autograd.DeviceType.CUDA and e.device_time > 0
    )
    if not nodes:
        raise RuntimeError("CUPTI returned no CUDA nodes for the captured step")
    start = previous_end = nodes[0][0]
    records = []
    for a, b, name in nodes:
        records.append(
            {
                "kernel": name,
                "start_us": a - start,
                "duration_us": b - a,
                "gap_us": a - previous_end,
            }
        )
        previous_end = b
    return records


def cache_capacity(context: int, group: int, capacity: int | None) -> int:
    if capacity is None:
        capacity = math.ceil(context / group) * group
    if capacity < context:
        raise ValueError(f"capacity {capacity} is smaller than context {context}")
    geometry.check_capacity(capacity, group)
    return capacity


@torch.no_grad()
def benchmark_context(
    weights: ref.Qwen4Weights,
    prompt: torch.Tensor,
    rounds: int,
    iters: int,
    schedules: list[str] | None = None,
    *,
    capacity: int | None = None,
    timeline: bool = False,
) -> dict:
    c = weights.config
    context = prompt.numel() + 1
    capacity = cache_capacity(context, c.index_group, capacity)
    baseline = ref.Qwen4Cache.empty(c, capacity, device=prompt.device)
    # Bounded prefill chunks keep the dense attention score and expert workspaces small at 8K.
    for start in range(0, prompt.numel(), 256):
        first = ref.forward_tokens(
            weights, prompt[start : start + 256], start, baseline, kernels=fast.FAST
        )
    token = first.argmax().reshape(1)
    pos = torch.tensor([prompt.numel()], dtype=torch.int32, device=prompt.device)
    modes = {"staged": "staged", "halves": "halves", "visit": "visit", "megakernel": None}
    for linear in ("halves", "visit"):
        for indexed in ("staged", "mlp", "halves", "visit"):
            if linear != indexed:
                modes[f"gdn-{linear}/indexed-{indexed}"] = tuple(
                    linear if kind == ref.LINEAR else indexed for kind in c.layer_types
                )
    labels = schedules or ["staged", "visit", "megakernel"]
    if missing := set(labels) - modes.keys():
        raise ValueError(f"unknown schedules {sorted(missing)}; choose from {sorted(modes)}")
    runners = {
        name: Qwen4Megakernel(
            weights,
            ref.Qwen4Cache(**{k: v.clone() for k, v in vars(baseline).items()}),
            layer_mode=modes[name],
        )
        for name in labels
    }
    eager = partial(fast.decode_step, weights, token, pos, baseline)
    expected = eager()
    graphs = {"torch": capture(eager, 1)}
    compile_s, parity = {}, {}
    for label, runner in runners.items():
        start = time.perf_counter()
        for fn, *args in runner.kernels():
            fn(*args)
        compile_s[label] = time.perf_counter() - start
        step = partial(runner.step, token, pos)
        actual = step().clone()
        # Fail on a non-finite result or a top-1 mismatch outside this step's error bound.
        diff = actual - expected
        max_error = diff.abs().max().item()
        prediction = actual.argmax().item()
        gap = (expected.max() - expected[prediction]).item()
        if not math.isfinite(max_error) or gap > max_error:
            raise RuntimeError(
                f"context {context}: {label} prediction {prediction}, "
                f"oracle gap {gap}, max error {max_error}, torch top two {expected.topk(2)}"
            )
        parity[label] = {
            "prediction": prediction,
            "oracle_gap": gap,
            "max_logit_error": max_error,
            "rms_logit_error": diff.square().mean().sqrt().item(),
        }
        graphs[label] = capture(step, 1)
        runner.logits.fill_(float("nan"))
        graphs[label].graph.replay()
        torch.testing.assert_close(runner.logits, actual, rtol=0, atol=0)
    settle((g.graph for g in graphs.values()), 1.0)
    round_ms = {name: [] for name in graphs}
    names = list(graphs)
    for r in range(rounds):
        start = r % len(names)
        for name in names[start:] + names[:start]:
            stats = benchmark_cuda_graph_stats(graphs[name].graph, num_iters=iters, warmup_iters=5)
            round_ms[name].append(stats.median_us / 1_000)
    launches, timelines = {}, {}
    for name, graph in graphs.items():
        if timeline and name != "torch":
            timelines[name] = graph_nodes(graph.graph)
            launches[name] = len(timelines[name])
        else:
            _, events = replay_timed(graph.graph, reps=1, warmup=0)
            launches[name] = sum(len(samples) for samples in events.values())
    return {
        **({"node_timelines": timelines} if timeline else {}),
        "context": context,
        "capacity": capacity,
        "token": token.item(),
        "torch_prediction": expected.argmax().item(),
        "parity": parity,
        "compile_or_cache_load_s": compile_s,
        "launches_per_step": launches,
        "round_medians_ms_per_token": round_ms,
        "median_ms_per_token": {
            name: statistics.median(times) for name, times in round_ms.items()
        },
    }


def main(
    checkpoint: str = "Qwen/Qwen4-35B-A3B",
    context: Annotated[
        list[int] | None,
        typer.Option(help="tokens including this step; repeatable (default 1024,8192)"),
    ] = None,
    capacity: Annotated[
        int | None,
        typer.Option(
            help="KV cache capacity in tokens (default: each context rounded to a group)"
        ),
    ] = None,
    rounds: Annotated[int, typer.Option(min=1, help="interleaved rotating rounds (odd)")] = 5,
    iters: Annotated[int, typer.Option(min=1, help="timed replays per round per backend")] = 20,
    schedule: Annotated[
        list[str] | None,
        typer.Option(
            help="Repeat to compare schedules: staged, visit, megakernel (the default set; "
            "megakernel is the runner's default, two fused halves per layer), halves (that "
            "schedule by name), or gdn-{halves,visit}/indexed-{staged,mlp,halves,visit} for two "
            "different modes."
        ),
    ] = None,
    json_out: Path | None = None,
    timeline: Annotated[
        bool, typer.Option(help="Include ordered CUDA node durations and signed gaps (non-torch).")
    ] = False,
):
    contexts = context or [1024, 8192]
    if not rounds % 2 or min(contexts) < 2:
        raise typer.BadParameter("rounds must be odd; contexts must have at least two tokens")
    try:
        cache_capacity(max(contexts), ref.Qwen4Config.index_group, capacity)
    except ValueError as error:
        raise typer.BadParameter(str(error)) from error
    weights = ref.load_qwen4_weights(checkpoint)
    device = weights.embed.device
    rng = torch.Generator(device=device).manual_seed(0)
    prompt = torch.randint(
        weights.config.vocab_size, (max(contexts) - 1,), generator=rng, device=device
    )
    output = provenance(
        {p.stem: p for p in Path(__file__).parent.glob("*.py")},
        {
            "checkpoint": checkpoint,
            "contexts": contexts,
            "capacity": capacity,
            "rounds": rounds,
            "schedules": schedule,
            "timeline": timeline,
            "iters": iters,
            "seed": 0,
        },
    )
    output["results"] = []
    for length in contexts:
        row = benchmark_context(
            weights,
            prompt[: length - 1],
            rounds,
            iters,
            schedule,
            capacity=capacity,
            timeline=timeline,
        )
        print(json.dumps(row), flush=True)
        output["results"].append(row)
    if json_out is not None:
        json_out.write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    typer.run(main)
