"""Time warpdrive ``paged_chunk_gdn`` prefills with and without state checkpoints.

The evidence behind NOTE [Checkpoint chunk] (attn_gym/linear/_delta_rule/warpdrive/gdn_prefill.py).
Each ``HK,HV:NxT`` case packs N sequences of T tokens (BF16 Q/K/V, FP32 gate and beta, D=128) with
every sequence resuming a BF16 pool slot, and writes into a slice of a larger output buffer. The
checkpoint variants pass a BF16 checkpoint pool: ``none`` passes no checkpoints, ``mid`` requests
position T/2 (rounded down to a multiple of 64), ``end`` requests T, and ``noop`` passes the mid
positions with slot 0 (no request). A row is one JSON line of median microseconds over CUDA-graph
replays, each after a 512 MiB L2 flush. To compare two checkouts, run each with its own
``PYTHONPATH`` on one GPU.

    python benchmarks/paged_gdn_checkpoints.py out.jsonl
    python benchmarks/paged_gdn_checkpoints.py out.jsonl --case 16,32:4x8192 --case 2,4:1x16384
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import torch
import torch.nn.functional as F

from attn_gym.linear import StateCheckpoints, paged_chunk_gdn
from attn_gym.linear._delta_rule.warpdrive.drivers import gdn

D = 128
# Uncut, d_v-split and chained forward plans on a 152-SM GB300.
CASES = (
    "16,32:4x8192",
    "16,64:4x8192",
    "16,32:16x1024",
    "8,16:4x8192",
    "16,64:1x16384",
    "2,4:1x16384",
    "8,16:1x16384",
)


def parse_case(text: str) -> tuple[int, int, int, int]:
    heads, pack = text.split(":")
    return (*(int(x) for x in heads.split(",")), *(int(x) for x in pack.split("x")))


def device_time_us(fn, replays: int, warmup: int = 5) -> float:
    """Median CUDA-graph replay time, each replay after an untimed L2 flush."""
    for _ in range(warmup):
        fn()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    flush = torch.empty(512 << 20, dtype=torch.uint8, device="cuda")
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(replays):
        flush.zero_()
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1e3)
    return statistics.median(times)


@torch.no_grad()
def time_case(hk: int, hv: int, sequences: int, length: int, replays: int) -> dict[str, object]:
    tokens = sequences * length
    q, k = (F.normalize(torch.randn(1, tokens, hk, D, device="cuda"), dim=-1).bfloat16() for _ in range(2))
    v = torch.randn(1, tokens, hv, D, device="cuda").bfloat16()
    gate = F.logsigmoid(torch.randn(1, tokens, hv, device="cuda") + 3.0)
    beta = torch.rand(1, tokens, hv, device="cuda")
    cu_seqlens = torch.arange(0, tokens + 1, length, dtype=torch.int32, device="cuda")
    pool = (torch.randn(sequences + 1, hv, D, D, device="cuda") * 0.05).bfloat16()
    routes = torch.arange(1, sequences + 1, dtype=torch.int32, device="cuda")
    resumed = torch.ones(sequences, dtype=torch.bool, device="cuda")
    out = torch.empty(tokens + 8, hv, D, device="cuda", dtype=torch.bfloat16)[8:].unsqueeze(0)
    checkpoint_pool = torch.zeros_like(pool)

    def checkpoints(position: int, slots: torch.Tensor) -> StateCheckpoints:
        return StateCheckpoints(checkpoint_pool, torch.full_like(routes, position), slots)

    mid = length // 2 // 64 * 64
    variants = {
        "none": None,
        "mid": checkpoints(mid, routes),
        "end": checkpoints(length, routes),
        "noop": checkpoints(mid, torch.zeros_like(routes)),
    }
    plan = gdn.ForwardPlan.build(tokens, sequences, hv, D, "cuda")
    row: dict[str, object] = {
        "case": f"{hk},{hv}:{sequences}x{length}",
        "plan": "chain" if plan.chain else f"u{plan.tiles_per_head}",
    }
    for name, state_checkpoints in variants.items():

        def call(state_checkpoints=state_checkpoints):
            paged_chunk_gdn(
                q,
                k,
                v,
                gate,
                beta,
                pool,
                routes,
                cu_seqlens=cu_seqlens,
                has_initial_state=resumed,
                kernel_options={"backend": "warpdrive"},
                state_checkpoints=state_checkpoints,
                out=out,
            )

        row[name] = round(device_time_us(call, replays), 1)
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path, help="JSON-lines output file")
    parser.add_argument("--case", action="append", help="HK,HV:NxT (repeatable; default: the table above)")
    parser.add_argument("--replays", type=int, default=50)
    args = parser.parse_args()
    with args.output.open("w") as sink:
        for case in args.case or CASES:
            row = time_case(*parse_case(case), args.replays)
            print(json.dumps(row), flush=True)
            sink.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
