"""Check a Qwen3-0.6B decode step against PyTorch, then time its CUDA-graph replay.

Each replay decodes the same token at the same position on the same buffers. Timing
excludes checkpoint loading, prefill, compilation, graph capture and warmup.
"""

import argparse
from functools import partial
from pathlib import Path

import torch

from attn_gym.warpdrive.examples.bench_support import benchmark_cuda_graph_stats, capture, settle
from attn_gym.warpdrive.examples.qwen_megakernel.core import BLOCK
from attn_gym.warpdrive.examples.qwen_megakernel.ref import (
    compare_logits,
    decode_step_ref,
    load_qwen3_weights,
    make_decode_state,
)
from attn_gym.warpdrive.examples.qwen_megakernel.runner import QwenMegakernel


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="local Qwen3-0.6B checkpoint (default: download from the Hub)")
    parser.add_argument("--ctx-len", type=int, default=1024, help="prefilled tokens")
    parser.add_argument("--iters", type=int, default=100, help="timed replays")
    args = parser.parse_args()
    if args.ctx_len < 1 or args.iters < 1:
        parser.error("--ctx-len and --iters must be positive")

    weights = load_qwen3_weights(args.checkpoint)
    max_len = (args.ctx_len // BLOCK + 1) * BLOCK  # room for the new KV row
    caches, token, pos = make_decode_state(weights, args.ctx_len, max_len)
    eager = decode_step_ref(weights, token, pos, *caches)
    high = decode_step_ref(weights, token, pos, *caches, dtype=torch.float32)
    runner = QwenMegakernel(weights, max_len)
    for cache in caches:
        cache[:, :, pos:].fill_(float("nan"))
    logits = runner.decode(token, pos, *caches)
    metrics = compare_logits(logits, eager, high)
    if not metrics["passed"]:
        raise AssertionError(f"megakernel logits exceed the eager bf16 error budget: {metrics}")
    print(
        f"reference check passed: RMS error vs fp32 {metrics['test_fp32_rms_err']:.4g} "
        f"(eager bf16 {metrics['bf16_fp32_rms_err']:.4g})"
    )

    graph = capture(partial(runner.launch, *caches), reps=1).graph
    runner.logits.fill_(float("nan"))
    graph.replay()
    torch.testing.assert_close(runner.logits, logits, atol=0, rtol=0)
    settle([graph], 1.0)
    stats = benchmark_cuda_graph_stats(graph, num_iters=args.iters)
    print(
        f"{torch.cuda.get_device_name()}, context {pos}: {stats.median_us / 1000:.3f} ms/token "
        f"(p05–p95 {stats.p05_us / 1000:.3f}–{stats.p95_us / 1000:.3f}, {args.iters} replays)"
    )


if __name__ == "__main__":
    main()
