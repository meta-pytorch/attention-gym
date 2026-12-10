# Copyright (c) 2026 Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause AND Apache-2.0
#
# The decay helpers down to state_tile_scale: BSD-3-Clause (repository LICENSE). The step, span
# and write-weight helpers after it moved here from the Apache-2.0 mamba2_prefill.py; see
# LICENSING.md, LICENSE.txt and NOTICE.

"""Scalar step and decay math shared by the warpdrive Mamba2 kernels.

The Mamba2 kernels import their step and decay math from this leaf module, which imports no
kernel, so an edit to one kernel leaves the others' compile caches valid.

Decays that must not underflow early. A chunk's cumulative log2 decay ``g`` can fall below
FP32's ``2**-126`` while the decayed value stays representable (a ``2**79`` state decayed by
``2**-155``). ``exp2_factors`` returns three factors whose ordered product applies ``2**g``
without that underflow, a port of the Mamba2 Triton ``scale_by_exp2`` that also caps growth
from signed steps. ``is_steep`` of the chunk's ``decay_span`` identifies in-chunk exponents
that may leave FP32's normal range; ``state_tile_scale`` chooses the power-of-two scale of a
staged state cotangent.

Steps. ``transformed_step`` prepares a raw step (bias, softplus, clamp), ``raw_gate64`` scans
a 64-token chunk of them and ``write_weights`` folds each step into its decayed state write.
"""

import cutlass
from cutlass import Float32, cute
from cutlass.cute.arch import inline_ptx

from attn_gym.linear._delta_rule.wd_support import NO_DT_LIMIT
from attn_gym.warpdrive.ssm import step_transform as transformed_step

from .common import GDN_B_T
from .gate_scan import log2_cumsum
from .ptx import fmul2

SCAN_B_T = GDN_B_T  # tokens per chunk of the 64-token scans (prefill, direct prefix)
MIN_NORMAL_LOG2 = -126.0
MAX_FINITE = 3.4028234663852886e38  # FP32's largest finite value


@cute.jit
def scale_pair(lo, hi, factors):
    """``(lo, hi)`` times the decay factors, in order."""
    for i in cutlass.range_constexpr(3):
        lo, hi = fmul2(lo, hi, factors[i], factors[i])
    return lo, hi


@cute.jit
def scale_values(values, factors):
    """Every value of the even-length list ``values`` times the decay factors."""
    out = []
    for j in cutlass.range_constexpr(len(values) // 2):
        lo, hi = scale_pair(values[2 * j], values[2 * j + 1], factors)
        out += [lo, hi]
    return out


@cute.jit
def log2_abs(value):
    """``log2 |value|`` that keeps a subnormal ``value`` (``-inf`` for zero, NaN for NaN):
    ``cute.math.log2(..., fastmath=True)`` is ``lg2.approx.ftz``, which flushes it to zero and
    returns ``-inf``, so a step below ``2**-126`` would zero its decayed products."""
    return inline_ptx(
        "{ .reg .f32 a; abs.f32 a, $1; lg2.approx.f32 $0, a; }",
        write_only_types=[Float32],
        read_only_args=[value],
    )


@cute.jit
def state_tile_scale(max_abs, span: cutlass.Constexpr[int]):
    """``(down, k)``: the 16-bit copy of a state-cotangent tile is the tile times ``down =
    2**-k``, so products of it times ``2**k`` (folded into their decay exponents) restore the
    unscaled values. ``k`` is the exponent of a nonzero ``max_abs`` outside ``+-span``
    (clamped to +-126), else 0: a moderate tile is staged unchanged, a large one no longer
    overflows its 16-bit copy (FP16, ``span = 14``) or its FP32 products with B or x, and a
    small one keeps 16-bit precision."""
    return inline_ptx(
        "{ .reg .b32 e; .reg .s32 k; .reg .pred big, small, live; mov.b32 e, $2; "
        "shr.u32 e, e, 23; and.b32 e, e, 255; sub.s32 k, e, 127; "
        f"setp.gt.s32 big, k, {span}; setp.lt.s32 small, k, -{span}; "
        "setp.ne.s32 live, e, 0; and.pred small, small, live; or.pred big, big, small; "
        "selp.s32 k, k, 0, big; min.s32 k, k, 126; max.s32 k, k, -126; "
        "cvt.rn.f32.s32 $1, k; sub.s32 k, 127, k; shl.b32 k, k, 23; mov.b32 $0, k; }",
        write_only_types=[Float32, Float32],
        read_only_args=[max_abs],
    )


# ---- Moved from mamba2_prefill.py (Apache-2.0, see the file header) ------------------------

# A 16-bit FP16 tile entry below ``2**15`` rounds to a finite value (FP16's largest is 65504).
FP16_TILE_LOG2_BOUND = 15


def step_name_suffix(
    has_bias: bool, softplus: bool, limits: tuple[float, float], save_dt: bool = False
) -> str:
    """Kernel-name suffix of a raw-step transform (``transformed_step``) and its saved tape,
    in the compile-name alphabet (``1e-05`` becomes ``1em05``, ``0.5`` ``0p5``)."""
    suffix = "_bias" * has_bias + "_sp" * softplus
    if limits != NO_DT_LIMIT:
        spell = str.maketrans({".": "p", "-": "m", "+": None})
        suffix += "_limit" + "_".join(str(float(v)).translate(spell) for v in limits)
    return suffix + "_savedt" * save_dt


@cute.jit
def raw_gate64(
    dt, a, bias, start, end, head, lane, dt_softplus: cutlass.Constexpr, limits: cutlass.Constexpr
):
    """This lane's two tokens of a 64-token chunk: ``(tokens, steps, valid steps, log2 prefix)``,
    the step transform and prefix shared by the output scan and the direct prefix."""
    toks = [start + lane + 32 * col for col in range(2)]
    raw = [dt[cutlass.min(t, end - 1), head] for t in toks]
    steps = [transformed_step(v, bias, dt_softplus, limits) for v in raw]
    # The ragged tail adds zero after every transform, including multiplication by A.
    valid_steps = [v if t < end else Float32(0.0) for t, v in zip(toks, steps)]
    gates = [v * a if t < end else Float32(0.0) for t, v in zip(toks, steps)]
    return toks, steps, valid_steps, log2_cumsum(gates[0], gates[1], lane)


@cute.jit
def decay_span(g):
    """``max - min`` over a chunk's cumulative log2 gates (this lane's two, ``g``, across the
    warp) and the chunk start's zero: every in-chunk decay exponent (``g[i]``, ``g[i] - g[j]``,
    ``g[63] - g[j]``) lies within ``[-span, span]``, whatever the signs of the steps and
    however the parallel scan rounds. NaN gates do not widen the span."""
    lo, hi = Float32(0.0), Float32(0.0)
    for value in g:
        lo, hi = widen(lo, hi, value, value)
    # redux.sync without .NaN ignores NaN inputs, as widen does.
    return cute.arch.warp_redux_sync(hi, "fmax") - cute.arch.warp_redux_sync(lo, "fmin")


@cute.jit
def widen(lo, hi, low, high):
    """``(min(lo, low), max(hi, high))`` by comparison selects: a NaN compares false and leaves
    its bound."""
    lo = low if low < lo else lo  # noqa: FURB136
    hi = high if high > hi else hi  # noqa: FURB136
    return lo, hi


@cute.jit
def is_steep(span):
    """Whether a chunk's decays may leave FP32's normal range: its ``decay_span`` exceeds
    126 (the Triton kernels' ``steep`` tests ``min(g) < -126``; the span also covers negative
    steps and growth). A NaN span is not steep."""
    return span > Float32(126.0)


@cute.jit
def exp2_factors(log2_scale, growth: cutlass.Constexpr[str] = "peel"):
    """Three factors whose product is ``2**log2_scale``. For a decay (``log2_scale <= 0``)
    this is the split of the Mamba2 Triton ``scale_by_exp2``
    (``mamba2/triton/chunk_fwd.py``): multiplied into a finite value in order, the two split-off
    factors of at least ``2**-126`` keep normal FP32 results that one underflowing ``exp2``
    would zero. Results in the subnormal range round once per factor, as in Triton, so they may
    differ from one correctly rounded product by a subnormal step (or round to zero at the
    halfway boundary). A scale at or above ``-126`` leaves the last two factors at one.

    Growth (signed steps that sum to a positive log2 transition) splits the same way into
    factors of at most ``2**126``, so every factor is finite: zero stays zero where one
    overflowing ``exp2`` would make it NaN, and a small value reaches its representable
    product. Capping the last factor changes no other result, since three capped factors
    overflow every nonzero FP32 value. A NaN scale still yields a NaN factor.

    The 128-token training kernels use three equal factors for growth above 126, retaining
    their original product association. This choice is static."""
    floor, ceiling = Float32(MIN_NORMAL_LOG2), Float32(-MIN_NORMAL_LOG2)
    first = cute.arch.fmax(log2_scale, floor)
    if cutlass.const_expr(growth == "peel"):
        first = cute.arch.fmin(first, ceiling)
    rest = log2_scale - first
    second = cute.arch.fmax(rest, floor)
    if cutlass.const_expr(growth == "peel"):
        second = cute.arch.fmin(second, ceiling)
    last = rest - second
    if cutlass.const_expr(growth == "peel"):
        # Only this factor sees a NaN scale (the floors above replace it); keep it NaN.
        last = cute.math.min(last, ceiling, propagate_nan=True)
    factors = (
        cute.math.exp2(first, fastmath=True),
        cute.math.exp2(second, fastmath=True),
        cute.math.exp2(last, fastmath=True),
    )
    if cutlass.const_expr(growth == "thirds"):  # noqa: SIM102 (static policy, runtime scale)
        if log2_scale > ceiling:
            third = exp2_third(log2_scale)
            factors = (third, third, third)
    return factors


@cute.jit
def exp2_third(log2_scale):
    """One of three equal factors of ``2**log2_scale``: one ``exp2`` per value where
    ``exp2_factors`` takes three. Each factor of a scale at or above ``-378`` is normal; below
    it, every decayed finite FP32 value underflows anyway. The rounded third costs about
    ``2e-5`` extra relative error for finite normal results. Growth thirds stop at ``2**126``,
    which already overflows every nonzero value, so zero stays zero instead of ``0 * inf``; a
    NaN scale keeps a NaN factor."""
    third = log2_scale * Float32(1.0 / 3.0)
    return cute.math.exp2(
        cute.math.min(third, Float32(-MIN_NORMAL_LOG2), propagate_nan=True), fastmath=True
    )


@cute.jit
def fp16_tile_scale(max_abs):
    """``(down, up)``: reciprocal powers of two with ``max_abs * down < 2**15``, both 1 when
    ``max_abs`` already is (or is zero). A tile scaled by ``down`` before its FP16 narrowing
    keeps its entries finite; an accumulator of its products times ``up`` restores them
    exactly. An infinite or NaN ``max_abs`` takes the largest step, ``2**-114``."""
    return inline_ptx(
        "{ .reg .b32 e, k; mov.b32 e, $2; shr.u32 e, e, 23; and.b32 e, e, 255; "
        f"sub.s32 k, e, {127 + FP16_TILE_LOG2_BOUND - 1}; max.s32 k, k, 0; shl.b32 k, k, 23; "
        "sub.s32 e, 1065353216, k; mov.b32 $0, e; add.s32 k, 1065353216, k; mov.b32 $1, k; }",
        write_only_types=[Float32, Float32],
        read_only_args=[max_abs],
    )


@cute.jit
def outside_normal_range(value):
    """Whether ``value`` is zero, subnormal or infinite (false for NaN): a step-weighted decay
    that left FP32's normal range although its product with ``x`` may not."""
    magnitude = cute.math.absf(value)
    return (magnitude < Float32(2.0**MIN_NORMAL_LOG2)) | (magnitude > Float32(MAX_FINITE))


@cute.jit
def write_weights(dt, deltas):
    """Per token, the weight that scales ``x`` into its decayed state write
    ``dt * x * 2**delta`` (``deltas`` the log2 decays to the chunk end), and whether this
    warp's chunk applies it three times.

    Ordinarily the weight is ``dt * 2**delta`` in FP32 (as in Triton's non-steep chunks,
    ``mamba2/triton/chunk_fwd.py``), which keeps ``x * dt`` from overflowing on its own
    (``x = 2**70``, ``dt = 2**60``, ``delta = -64``).
    If any nonzero weight of the chunk leaves FP32's normal range although the write may not,
    every token of the chunk instead takes ``copysign(r, dt)`` with
    ``r = exp2_third(delta + log2|dt|)`` and the write multiplies it, then ``r`` twice more:
    each factor stays finite and normal while the product is representable. NaN steps keep
    NaN weights; zero steps write zero."""
    # A zero step must not meet an infinite growth factor (0 * inf).
    weights = [
        step * cute.math.exp2(delta, fastmath=True) if step != 0.0 else Float32(0.0)
        for step, delta in zip(dt, deltas)
    ]
    split = cutlass.Boolean(False)
    for i in cutlass.range_constexpr(len(dt)):
        split = split | ((dt[i] != 0.0) & outside_normal_range(weights[i]))
    split = cute.arch.vote_any_sync(split)
    # Form the factors before the zero select: do not branch around each lane's log2/exp2.
    factors = [
        cute.math.copysign(exp2_third(delta + log2_abs(step)), step)
        for step, delta in zip(dt, deltas)
    ]
    thirds = [f if step != 0.0 else Float32(0.0) for step, f in zip(dt, factors)]
    return [t if split else w for t, w in zip(thirds, weights)], split
