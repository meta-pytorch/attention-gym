# Copyright (c) 2025 Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Deterministic reduction of per-value-head q/k gradients onto grouped q/k heads.

Grouped-head backward kernels write one dq/dk slice per value head ``[..., HK * G, D]``, where
the ``G`` consecutive value heads of a group share one q/k head. This kernel sums each group in
a fixed order with FP64 accumulation and writes ``[..., HK, D]`` in the requested dtype in one
pass. It uses no atomics, so results are
bitwise reproducible.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from attn_gym.utils import cdiv, next_power_of_2


# ``rows`` only bounds the mask: one compile serves every token count.
@triton.jit(do_not_specialize=["rows"])
def group_sum_kernel(
    x,
    out,
    rows,
    G: tl.constexpr,
    D: tl.constexpr,
    D_POW2: tl.constexpr,
    BLOCK_R: tl.constexpr,
    other=None,
    other_out=None,
):
    """Sum ``G`` consecutive ``[D]`` slices into one output row for ``BLOCK_R`` rows."""
    if other is not None:
        second = tl.program_id(1) == 1
        x = tl.where(second, other, x)
        out = tl.where(second, other_out, out)
    row = tl.program_id(0).to(tl.int64) * BLOCK_R + tl.arange(0, BLOCK_R)
    col = tl.arange(0, D_POW2)
    mask = (row < rows)[:, None] & (col < D)[None, :]
    source = row[:, None] * (G * D) + col[None, :]
    # FP64: finite FP32 partials can overflow an FP32 running sum whose total fits.
    acc = tl.zeros([BLOCK_R, D_POW2], dtype=tl.float64)
    for group in tl.static_range(G):
        acc += tl.load(x + source + group * D, mask=mask).to(tl.float64)
    tl.store(out + row[:, None] * D + col[None, :], acc.to(out.dtype.element_ty), mask=mask)


def _allocate_output(x: torch.Tensor, groups: int, dtype: torch.dtype) -> torch.Tensor:
    if not x.is_contiguous():
        raise ValueError("group_sum requires a contiguous input")
    heads, dim = x.shape[-2:]
    if heads % groups:
        raise ValueError(f"heads={heads} must be divisible by groups={groups}")
    return x.new_empty((*x.shape[:-2], heads // groups, dim), dtype=dtype)


def _launch(x, out, groups, other=None, other_out=None) -> None:
    dim = x.shape[-1]
    rows = out.numel() // dim
    if rows == 0:
        return
    # GB200, [40960, 48, 128] -> [40960, 16, 128]: ~7 TB/s for BF16 inputs.
    block_rows = 4
    group_sum_kernel[(cdiv(rows, block_rows), 1 if other is None else 2)](
        x,
        out,
        rows,
        G=groups,
        D=dim,
        D_POW2=next_power_of_2(dim),
        BLOCK_R=block_rows,
        other=other,
        other_out=other_out,
        num_warps=4,
    )


def group_sum(x: torch.Tensor, groups: int, *, out_dtype: torch.dtype) -> torch.Tensor:
    """Return ``x.unflatten(-2, (-1, groups)).sum(-2)`` in ``out_dtype``.

    ``x`` is a contiguous ``[..., HK * groups, D]`` tensor. The sum runs in FP64 in a fixed group
    order, so it is deterministic, and is rounded once to ``out_dtype``.
    """
    out = _allocate_output(x, groups, out_dtype)
    _launch(x, out, groups)
    return out


def group_sum_pair(
    x: torch.Tensor, y: torch.Tensor, groups: int, *, out_dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reduce two matching gradient tensors in one launch, into independent output storages."""
    if x.shape != y.shape or x.dtype != y.dtype or x.device != y.device or not y.is_contiguous():
        raise ValueError("group_sum_pair requires matching compact tensors")
    out = _allocate_output(x, groups, out_dtype)
    other_out = torch.empty_like(out)
    _launch(x, out, groups, y, other_out)
    return out, other_out


__all__ = ["group_sum", "group_sum_pair"]
