# Copyright (c) 2026 Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause AND Apache-2.0
#
# The tile operations and four-stripe gate scan are adapted from cudnn-frontend a2e1aec9,
# frost/kernel/mamba2_{prefill,recompute}_f16.py; backward precision options are Attention Gym code.

"""Shared geometry, step scan, state updates and precision choices for 128-token Mamba2.

TMEM has 128 rows (state features) by 64 columns (value features). An entry checkpoint
has the transposed layout: two swizzled 64x64 panels in SMEM, then [P,N] in global memory.
Only the use sites know when the tiles are free; these helpers issue no cross-role signals.
"""

from dataclasses import dataclass, fields

import cutlass
import torch
from cutlass import Float32, Int32, cute

from attn_gym._backends.cute.utils import requires_int64_abi
from attn_gym.warpdrive.primitives.tma_tiles import stage_boxes

from .common import RCP_LN2, chunk_series_rows
from .mamba2_decay import (
    decay_span,
    exp2_factors,
    exp2_third,
    log2_abs,
    outside_normal_range,
    transformed_step,
)
from .ptx import (
    shfl_idx,
    shfl_up,
)
from .umma import MmaDesc, instr_desc

TRAIN_B_T, N, P = 128, 128, 64


@dataclass(frozen=True, kw_only=True)
class Mamba2BwdPrecision:
    """The defaults preserve the full backward contract; each relaxation is explicit.

    ``range_safe`` uses split exponential products, tile normalization and wide carry dots
    rather than assuming the products fit in the activation dtype. ``fp32_partials`` keeps
    each head's dB/dC in FP32 until the FP64 group reduction; it has no effect if B/C are
    unshared. ``direct_gate_grad`` computes the strictly crossing gate derivative and a
    separate write derivative even at zero step. Turning it off reconstructs these from
    row dots: cancellation is possible and the write derivative at a zero step is lost.
    """

    range_safe: bool = True
    fp32_partials: bool = True
    direct_gate_grad: bool = True

    def __post_init__(self) -> None:
        for field in fields(self):
            if type(getattr(self, field.name)) is not bool:
                raise TypeError(f"{field.name} must be a bool")


FULL_BWD_PRECISION = Mamba2BwdPrecision()


def exit_slot_rows(tokens: int, seqs: int) -> int:
    """Capacity of the boundary tape: one extra row per sequence beyond its chunk series."""
    return chunk_series_rows(tokens, seqs, TRAIN_B_T) + seqs


@cute.jit
def exit_slot_row(start, batch, boundary):
    """Boundary 0 precedes the first chunk; boundary c+1 follows chunk c."""
    return exit_slot_rows(start, batch) + boundary


@cute.jit
def gate128(
    dt,
    a,
    bias,
    start,
    end,
    head,
    lane,
    dt_softplus: cutlass.Constexpr[bool],
    limits: cutlass.Constexpr,
):
    """Return this lane's four steps, inclusive log2 prefixes and the warp-wide decay span.

    Each lane owns one token per stripe. A partial tail contributes zero *after* the
    transform; the last prefix is the whole chunk's log2 transition even for ragged items.
    """
    steps = [Float32(0.0) for _ in range(4)]
    if start < end:
        # Issue all four independent loads before the first softplus. Clamp load addresses
        # to the last live row; padding must contribute zero *after* bias/softplus/clamp.
        tokens = [start + lane + 32 * stripe for stripe in range(4)]
        raw = [dt[cutlass.min(token, end - 1), head] for token in tokens]
        values = [transformed_step(v, bias, dt_softplus, limits) for v in raw]
        steps = [v if token < end else Float32(0.0) for v, token in zip(values, tokens)]
    prefix = [(step * a) * Float32(RCP_LN2) for step in steps]
    for offset in (1, 2, 4, 8, 16):
        for stripe in cutlass.range_constexpr(4):
            prev = shfl_up(prefix[stripe], offset)
            if lane >= offset:
                prefix[stripe] += prev
    for stripe in cutlass.range_constexpr(1, 4):
        prefix[stripe] += shfl_idx(prefix[stripe - 1], 31)
    # The span's warp reductions remain in production PTX even when a caller discards it.
    # Keep the audited scan instruction stream common to recompute, summary and backward.
    return steps, prefix, decay_span(prefix)


def validate_chunk128_int32(tokens: int, *operands: torch.Tensor | None) -> None:
    """The last tile's padded token indices and all tensor layouts use the int32 ABI."""
    if tokens >= 2**31 - TRAIN_B_T:
        raise ValueError("Mamba2 needs an int32 token capacity with one tile of headroom")
    if requires_int64_abi(*operands):
        raise ValueError("Mamba2 tensor strides and offsets must fit int32")


@cute.jit
def claim_row(counter, units, lane):
    """CTAs start on rows [0, units), then one lane claims each subsequent work item."""
    claim = Int32(0)
    if lane == 0:
        claim = cute.arch.atomic_add(counter.iterator, Int32(1), sem="relaxed", scope="gpu")
    return shfl_idx(claim, 0) + units


def state_update_desc(io, k: int) -> MmaDesc:
    """[N, K] @ [K, P] -> FP32 state, with both 16-bit SMEM operands MN-major."""
    return MmaDesc(
        N,
        P,
        k,
        2,
        2,
        instr_desc(Float32, io, io, m=N, n=P, a_mn_major=True, b_mn_major=True),
        atranspose=True,
        btranspose=True,
    )


def tma_stage_boxes(ring, stage, layout):
    """Keep the swizzle on each SMEM pointer so its TMA tile has a static byte count."""
    return (
        cute.make_tensor(cute.recast_ptr(box.iterator, layout.inner, ring.element_type), layout.outer)
        for box in stage_boxes(ring, stage, layout)
    )


@cute.jit
def carry_factors(last):
    """Keep the 128-token kernels' equal-thirds association for a growing carry."""
    return exp2_factors(last, growth="thirds")


@cute.jit
def write_factors(step, delta):
    """Return (weight, residual, split) for dt * exp2(delta), with the sign on weight.

    Round step * exp2(delta) in FP32 before multiplying by x when that weight is normal.
    Otherwise split its log2 exponent across three factors: even a subnormal step can
    restore a tiny decay.
    """
    weight = step * cute.math.exp2(delta, fastmath=True) if step != 0.0 else Float32(0.0)
    split = (step != 0.0) & outside_normal_range(weight)
    residual = Float32(1.0)
    if split:
        residual = exp2_third(delta + log2_abs(step))
        weight = cute.math.copysign(residual, step)
    return weight, residual, split
