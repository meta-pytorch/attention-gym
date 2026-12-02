"""Benchmark paged indexer decode with one new query per request.

    python benchmarks/sparse/paged_indexer_benchmark.py --batch 16 --candidates 8192 --profile-rep 5

Timing and profiling use Transformer Nuggets:
    uv pip install "git+https://github.com/drisspg/transformer_nuggets.git@020d19f700a35bd9be7417a4a3111156204bd23b"
"""

from functools import partial
from itertools import product
from pathlib import Path
from typing import Annotated, Literal

import torch
import typer

from attn_gym.sparse import paged_lightning_indexer
from attn_gym.testing.indexer import assert_paged_indexer_selection, make_paged_indexer_test_inputs


def dense_selection(args, topk, candidates):
    """Gather and score the live pool; match the requested tie and output ordering."""
    q, cache, weights, table, _, _ = args
    keys = cache[table[:, : candidates // cache.shape[1]].long()].flatten(1, 2)
    dots = torch.matmul(q.float(), keys.float().transpose(-1, -2))
    scores = (dots.relu() * weights.float().unsqueeze(-1)).sum(1)
    scores *= (q.shape[1] * q.shape[2]) ** -0.5
    width = min(topk, candidates)
    if torch.are_deterministic_algorithms_enabled():
        ranked = scores.argsort(dim=-1, descending=True, stable=True)
        output = ranked[:, :width].sort(dim=-1).values.int()
    else:
        output = scores.topk(width, dim=-1, sorted=False).indices.int()
    if candidates < topk:
        output = torch.nn.functional.pad(output, (0, topk - candidates), value=-1)
    return output


def main(
    batch: Annotated[
        list[int] | None, typer.Option(min=1, help="Requests; repeat to sweep.")
    ] = None,
    candidates: Annotated[
        list[int] | None, typer.Option(min=1, help="Live candidates per request; repeat to sweep.")
    ] = None,
    capacity: Annotated[
        int | None,
        typer.Option(
            min=1,
            max=2**22,
            help="Reserved candidate slots per request; defaults to the live pool.",
        ),
    ] = None,
    heads: Annotated[int, typer.Option(min=1, max=128)] = 4,
    head_dim: Annotated[int, typer.Option(min=1, max=256)] = 128,
    topk: Annotated[int, typer.Option(min=0)] = 512,
    page_size: Annotated[int, typer.Option(min=1)] = 64,
    backend: Literal["auto", "cute", "triton"] = "auto",
    dtype: Literal["bfloat16", "float16"] = "bfloat16",
    deterministic: bool = False,
    reference: Annotated[
        bool, typer.Option(help="Also time a dense gather + PyTorch Top-K.")
    ] = False,
    rep: Annotated[int, typer.Option(min=1)] = 100,
    warmup: Annotated[int, typer.Option(min=1)] = 25,
    profile_rep: Annotated[
        int, typer.Option(min=0, help="Profile this many fused replays; prints per-kernel times.")
    ] = 0,
    trace_dir: Annotated[
        Path | None,
        typer.Option(
            help="Save the kernel profile as a Perfetto trace per shape instead of printing it."
        ),
    ] = None,
    seed: int = 77,
) -> None:
    """Time warm CUDA Graph replay. Use --profile-rep to see the scoring and Top-K kernels."""
    from transformer_nuggets.utils.benchmark import (
        ProfileConfig,
        benchmark_cuda_graph_stats,
        profile_function,
    )

    batches = batch or [1, 16, 64]
    pools = candidates or [1024, 8192, 32768]
    if any(n % page_size or n > 2**22 for n in pools):
        raise typer.BadParameter(
            "use whole pages, up to 2**22 candidates", param_hint="--candidates"
        )
    if capacity is not None and (capacity < max(pools) or capacity % page_size):
        raise typer.BadParameter(
            "reserve whole pages covering the largest pool", param_hint="--capacity"
        )
    if trace_dir:
        trace_dir.mkdir(parents=True, exist_ok=True)

    torch.use_deterministic_algorithms(deterministic)
    print(
        f"{torch.cuda.get_device_name()} | {dtype} | H={heads} D={head_dim} K={topk} | warm graph replay"
    )
    print("batch candidates capacity route median_us")
    for b, live in product(batches, pools):
        args = list(
            make_paged_indexer_test_inputs(
                (1,) * b,
                (4 * live,) * b,
                heads=heads,
                head_dim=head_dim,
                page_size=page_size,
                dtype=getattr(torch, dtype),
                seed=seed,
            )
        )
        reserved = capacity or live
        if reserved > live:
            args[3] = torch.nn.functional.pad(
                args[3], (0, (reserved - live) // page_size), value=-1
            )
        fused = partial(
            paged_lightning_indexer,
            *args,
            topk=topk,
            kernel_options=None if backend == "auto" else {"backend": backend},
        )
        routes = [(f"fused/{backend}", fused)]
        if reference:
            routes.append(("gather+torch", partial(dense_selection, args, topk, live)))
        for name, run in routes:
            run()  # Compile before capture.
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                ids = run()
            graph.replay()
            assert_paged_indexer_selection(args, ids, topk)
            stats = benchmark_cuda_graph_stats(graph, num_iters=rep, warmup_iters=warmup)
            print(f"{b:5} {live:10} {reserved:8} {name:12} {stats.median_us:9.3f}", flush=True)
            if run is fused and (profile_rep or trace_dir):
                trace = (
                    trace_dir / f"{backend}-b{b}-s{live}-c{reserved}.pftrace"
                    if trace_dir
                    else None
                )
                profile_function(
                    ProfileConfig(
                        file_path=str(trace) if trace else None, iters=profile_rep or 1, sync=True
                    ),
                    graph.replay,
                )


if __name__ == "__main__":
    typer.run(main)
