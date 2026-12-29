"""Measure CPU time to enqueue warm warpdrive paged calls, not device time or graph replay.

Run once per checkout in alternating order. Use the same script on main without --plan.

    python benchmarks/paged_chunk_host.py
    python benchmarks/paged_chunk_host.py --plan

BF16, H=16, D=128, FP32 pool, checkpoints and caller-owned output. Each call starts its
sequences fresh so every iteration sees the same inputs. The first column times calls just
after a synchronization, the second times bursts. Neither includes synchronization or planning.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from statistics import median
from time import perf_counter_ns

import torch

from attn_gym import linear
from attn_gym.testing import cumulative_sequence_offsets, make_paged_test_inputs, paged_operations


def host_us(call: Callable) -> tuple[float, float]:
    for _ in range(5):
        call()
    first, burst = [], []
    for _ in range(25):
        torch.cuda.synchronize()
        start = perf_counter_ns()
        call()
        first.append(perf_counter_ns() - start)
        start = perf_counter_ns()
        for _ in range(10):
            call()
        burst.append((perf_counter_ns() - start) / 10)
    torch.cuda.synchronize()
    return median(first) / 1000, median(burst) / 1000


@torch.inference_mode()
def measure(family: str, sequences: int, length: int, planned: bool) -> None:
    paged, _ = paged_operations(family)
    inputs = make_paged_test_inputs(family, sequences * length, heads=16)
    pool = torch.zeros(2 * sequences + 1, 16, 128, 128, device="cuda")
    routes = torch.arange(1, sequences + 1, device="cuda", dtype=torch.int32)
    args = (*inputs, pool, routes)
    kwargs = {
        "cu_seqlens": cumulative_sequence_offsets([length] * sequences),
        "has_initial_state": torch.zeros(sequences, device="cuda", dtype=torch.bool),
        "state_checkpoints": linear.StateCheckpoints(pool, torch.full_like(routes, length), routes + sequences),
        "out": torch.empty_like(inputs[2]),
    }
    options = {"backend": "warpdrive"}
    if planned:
        build = linear.paged_chunk_gdn_plan if family == "gdn" else linear.paged_chunk_kda_plan
        kwargs["plan"] = build(*args, **kwargs, kernel_options=options)
    else:
        kwargs["kernel_options"] = options
    first, burst = host_us(lambda: paged(*args, **kwargs))
    print(f"{family} {sequences}x{length} plan={planned} first_us={first:.1f} burst_us={burst:.1f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", action="store_true", help="build once and reuse the launch and scratch")
    args = parser.parse_args()
    for family in ("gdn", "kda"):
        for sequences, length in ((1, 16384), (16, 1024)):
            measure(family, sequences, length, args.plan)
