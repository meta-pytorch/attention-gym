"""Benchmark packed_short_seq_sdpa against PyTorch attention backends for very short sequences.

Compares, at one shape (default B=512, H=16, T=4, D=128, causal, bf16), against
``F.scaled_dot_product_attention`` with default backend selection as the baseline:

- ``F.scaled_dot_product_attention`` with default backend selection (baseline)
- ``F.scaled_dot_product_attention`` pinned to the MATH backend
- ``flex_attention`` with a causal ``BlockMask``
- ``packed_short_seq_sdpa``

Usage:
    python benchmarks/packed_short_seq_benchmark.py
    python benchmarks/packed_short_seq_benchmark.py --batch 2048 --seq-len 8 --no-causal
"""

from collections.abc import Callable
from typing import Annotated

import torch
import torch.nn.functional as F
import triton
import typer
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.attention.flex_attention import create_block_mask, flex_attention

from attn_gym.dense import packed_short_seq_sdpa
from attn_gym.masks import causal_mask

DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16}
BASELINE = "sdpa (default)"
AttentionFn = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]


def _noop_mask(b, h, q_idx, kv_idx):
    return q_idx >= 0


def _backends(seq_len: int, causal: bool) -> dict[str, AttentionFn]:
    """Map each implementation name to its attention function."""
    flex = torch.compile(flex_attention, dynamic=False)
    mask_mod = causal_mask if causal else _noop_mask
    block_mask = create_block_mask(mask_mod, None, None, seq_len, seq_len, device="cuda")

    def sdpa_default(q, k, v):
        return F.scaled_dot_product_attention(q, k, v, is_causal=causal)

    def sdpa_math(q, k, v):
        with sdpa_kernel(SDPBackend.MATH):
            return F.scaled_dot_product_attention(q, k, v, is_causal=causal)

    def flex_causal(q, k, v):
        return flex(q, k, v, block_mask=block_mask)

    def packed(q, k, v):
        return packed_short_seq_sdpa(q, k, v, is_causal=causal)

    return {
        BASELINE: sdpa_default,
        "sdpa (MATH)": sdpa_math,
        "flex_attention": flex_causal,
        "packed_short_seq_sdpa": packed,
    }


def main(
    batch: int = 512,
    heads: int = 16,
    seq_len: int = 4,
    head_dim: int = 128,
    causal: bool = True,
    dtype: Annotated[str, typer.Option(help="float16 or bfloat16")] = "bfloat16",
    warmup: Annotated[int, typer.Option(help="Warmup duration in ms")] = 100,
    rep: Annotated[int, typer.Option(help="Measurement duration in ms")] = 500,
    seed: int = 0,
) -> None:
    if dtype not in DTYPES:
        raise typer.BadParameter("Choose float16 or bfloat16", param_hint="--dtype")
    if not torch.cuda.is_available():
        raise RuntimeError("This benchmark requires a CUDA GPU.")
    print(f"device: {torch.cuda.get_device_name()}  torch {torch.__version__}")
    print(f"shape: B={batch} H={heads} T={seq_len} D={head_dim} causal={causal} dtype={dtype}")
    print("timing: triton.testing.do_bench median, L2 cleared before each call")

    generator = torch.Generator(device="cuda").manual_seed(seed)
    shape = (batch, heads, seq_len, head_dim)
    q, k, v, grad_out = (
        torch.randn(shape, device="cuda", dtype=DTYPES[dtype], generator=generator)
        for _ in range(4)
    )

    def bench_us(fn, *args, **kwargs) -> float:
        # do_bench clears L2 before every timed call, so inputs come from HBM.
        ms = triton.testing.do_bench(
            lambda: fn(*args, **kwargs), warmup=warmup, rep=rep, return_mode="median"
        )
        return ms * 1e3

    rows = []
    for name, fn in _backends(seq_len, causal).items():
        with torch.no_grad():
            fwd_us = bench_us(fn, q, k, v)
        bq, bk, bv = (t.detach().requires_grad_(True) for t in (q, k, v))
        out = fn(bq, bk, bv)
        bwd_us = bench_us(torch.autograd.grad, out, (bq, bk, bv), grad_out, retain_graph=True)
        rows.append((name, fwd_us, fwd_us + bwd_us))

    base_fwd, base_total = next((fwd, total) for name, fwd, total in rows if name == BASELINE)
    print()
    print("| implementation | fwd (us) | fwd speedup | fwd+bwd (us) | fwd+bwd speedup |")
    print("|---|---|---|---|---|")
    for name, fwd_us, total_us in rows:
        print(
            f"| {name} | {fwd_us:.1f} | {base_fwd / fwd_us:.1f}x "
            f"| {total_us:.1f} | {base_total / total_us:.1f}x |"
        )
    print(f"\nspeedup = {BASELINE} time / implementation time")


if __name__ == "__main__":
    typer.run(main)
