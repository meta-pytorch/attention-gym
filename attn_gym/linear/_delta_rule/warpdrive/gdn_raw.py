# SPDX-License-Identifier: BSD-3-Clause

"""Raw inputs of the scalar-GDN forward kernels.

NOTE [Raw GDN inputs]
With ``raw_inputs`` (``RawInputs``) the forward kernels apply a serving layer's transforms in FP32::

    gate  -> -exp(A_log[h]) * softplus(gate + dt_bias[h])               (natural log)
    beta  -> sigmoid(beta)
    q, k  -> nq * q, nk * k  with  nx[i] = rsqrt(sum_d x[i, d]^2 + 1e-6)

Shared memory keeps the raw rows of Q and K, so no GEMM waits for a norm: each norm scales FP32 values
the kernels compute anyway. They solve for ``W = nk U`` instead of the U of a chunk. In the notation of the module
docstring of ``gdn_prefill``, that leaves three factors of nk and one of nq::

    Y        = V - nk (KS * exp2(g))
    L[i, j]  = beta[i] nk[i]^2 (K K^T)[i, j] T[i, j]                    (i > j)
    W        = (I + L)^-1 (beta nk Y)
    O        = nq (QS * exp2(g) * scale + (Q K^T * T) W * scale)
    S       <- S * exp2(g[63]) + K^T (W * exp2(g[63] - g))

The KK GEMM already sums the squares of K's rows, on its diagonal. The kernels without that GEMM, and Q's
norms, read the rows (``inverse_norm``). W carries nk, 1000 for a zero key, and is staged in the input dtype,
whose range FP16 would exceed: raw inputs are BF16.
"""

import math

import cutlass
from cutlass import Float32, cute

from attn_gym.linear._delta_rule.gate import RawInputs
from attn_gym.warpdrive import fence_async_shared

from .common import RCP_LN2
from .kda_common import lds_v4
from .ptx import f16x2_to_f32, ffma2, shfl_idx


@cute.jit
def gate_params(raw_inputs: RawInputs | None, head):
    """The ``(amplitude, bias)`` of one head's raw gates, or None for a natural-log gate."""
    params = None
    if cutlass.const_expr(raw_inputs is not None):
        params = (cute.math.exp(raw_inputs.A_log[head], fastmath=True), raw_inputs.dt_bias[head])
    return params


@cute.jit
def sigmoid(value):
    value = cute.math.exp(-value.to(Float32), fastmath=True)
    return cute.math.rcp(Float32(1.0) + value, approx=True, ftz=True)


@cute.jit
def natural_log_gate(value, params):
    """A loaded gate as an FP32 natural-log decay, raw ones as NOTE [Fastmath Softplus] in
    ``triton/gate_transform.py`` computes them."""
    value = value.to(Float32)
    if cutlass.const_expr(params is not None):
        amplitude, bias = params
        z = value + bias
        e = cute.math.exp2(-cute.math.absf(z) * Float32(RCP_LN2), fastmath=True)
        tail = cute.math.log2(Float32(1.0) + e, fastmath=True) * Float32(math.log(2.0))
        tail = cutlass.select_(e < Float32(2.0**-8), e - Float32(0.5) * e * e, tail)
        value = -amplitude * (cute.math.max(z, Float32(0.0)) + tail)
    return value


@cute.jit
def wait_epoch(barriers, stages: cutlass.Constexpr[int], epoch):
    """Wait for the ``epoch``-th completion (from zero) of ``stages`` barriers used in turn; returns its stage."""
    stage = epoch % stages
    cute.arch.mbarrier_wait(barriers + stage, (epoch // stages) % 2)
    return stage


@cute.jit
def inverse_norm(stage, row, rows: cutlass.Constexpr[int], d_k: cutlass.Constexpr[int], dtype: cutlass.Constexpr):
    """``rsqrt(sum_d x^2 + 1e-6)`` of one row of a staged tile of ``rows`` 16-bit rows, whose ``d_k / 64``
    swizzled 64-column boxes sit ``rows`` rows apart. Fences the reads before the stage's next fill."""
    # The swizzle permutes 16-byte fragments within the row's 128 bytes.
    base = stage + row * 128 + (row % 8) * 16
    s = [Float32(0.0) for _ in range(4)]
    for words in [lds_v4((base ^ (i % 8 * 16)) + i // 8 * rows * 128) for i in range(d_k // 8)]:
        for i in cutlass.range_constexpr(4):
            lo, hi = f16x2_to_f32(words[i], dtype=dtype)
            j = 2 * (i % 2)
            s[j], s[j + 1] = ffma2(lo, hi, lo, hi, s[j], s[j + 1])
    fence_async_shared()
    return cute.math.rsqrt((s[0] + s[1]) + (s[2] + s[3]) + Float32(1e-6), fastmath=True)


@cute.jit
def diagonal_inverse_norms(kk_lo, kk_hi, row_base, lane):
    """``(nk, owner)``: the inverse norms of the keys ``row_base + lane // 4 + 8 w`` (w < 4), whose rows of
    ``K K^T`` this lane shares with three others, and whether it is the one that held their diagonal.

    ``kk_lo`` and ``kk_hi`` are the 16x256b fragments of the warp's 32 rows from ``row_base`` (0 or 32).
    Value ``k`` is column ``lane % 4 * 2 + k // 4 * 8 + k % 2``, 8 rows further down where ``k // 2 % 2``."""
    row = lane // 4
    lower = row_base == 32  # the diagonal is in columns 32-63
    norms = []
    for w in cutlass.range_constexpr(4):
        vals = kk_hi if w >= 2 else kk_lo
        first = 4 * w + 2 * (w % 2)
        even, odd = (cutlass.select_(lower, vals[16 + first + i], vals[first + i]) for i in range(2))
        square = shfl_idx(cutlass.select_(row % 2 == 1, odd, even), row * 4 + row // 2)
        norms.append(cute.math.rsqrt(square + Float32(1e-6), fastmath=True))
    return norms, lane % 4 == row // 2
