"""One core-pass message for one token, shared by folded visits and standalone block messages."""

import cutlass
from cutlass import Float32, cute

from attn_gym.warpdrive.examples.megakernel.constants import COMPUTE_THREADS
from attn_gym.warpdrive.examples.megakernel.regmath import (
    bf16x8_to_f32,
    cta_sum,
    fp32,
    fp32_reciprocal,
    load_frag,
    rcp_approx,
    store_vec,
)


@cute.jit
def block_message_row(
    block, partial, query, t, raw, raw_base, write_raw, normed, norm_base,
    h: cutlass.Constexpr, rms_eps: cutlass.Constexpr, red, csync, tid, warp, lane,
):  # fmt: skip
    """Write the query's fp32 mixture (one owner) and its bf16 RMS-normalized gate input.

    Normalize both states *before* the query dots, as in ``ref.block_residual``: a dot with
    the unnormalized state can overflow even when the normalized dot and softmax are finite.
    Reduction slots 0, 1 and 2 hold the input norms, logits and output norm respectively.
    """
    chunks = h // 8
    per = -(-chunks // COMPUTE_THREADS)
    inv_h = fp32_reciprocal(h)
    b = cute.make_rmem_tensor((per, 8), Float32)
    p = cute.make_rmem_tensor((per, 8), Float32)
    ss0, ss1 = Float32(0.0), Float32(0.0)
    for i in cutlass.range_constexpr(per):
        c = i * COMPUTE_THREADS + tid
        if c < chunks:
            bv = bf16x8_to_f32(load_frag(block, t * h + 8 * c, 8))
            pv = bf16x8_to_f32(load_frag(partial, t * h + 8 * c, 8))
            for e in cutlass.range_constexpr(8):
                b[i, e], p[i, e] = bv[e], pv[e]
                ss0 = ss0 + bv[e] * bv[e]
                ss1 = ss1 + pv[e] * pv[e]
    ss0, ss1 = cta_sum(red, csync, [ss0, ss1], 0, warp, lane)
    r0 = cute.math.rsqrt(ss0 * inv_h + Float32(1e-6))
    r1 = cute.math.rsqrt(ss1 * inv_h + Float32(1e-6))
    d0, d1 = Float32(0.0), Float32(0.0)
    for i in cutlass.range_constexpr(per):
        c = i * COMPUTE_THREADS + tid
        if c < chunks:
            for half in cutlass.range_constexpr(2):
                q = load_frag(query, 8 * c + 4 * half, 4)
                for j in cutlass.range_constexpr(4):
                    e = 4 * half + j
                    b[i, e] = b[i, e] * r0
                    p[i, e] = p[i, e] * r1
                    d0 = d0 + q[j] * b[i, e]
                    d1 = d1 + q[j] * p[i, e]
    d0, d1 = cta_sum(red, csync, [d0, d1], 1, warp, lane)
    scale = fp32(h**-0.5)
    sc0, sc1 = d0 * scale, d1 * scale
    top = cutlass.max(sc0, sc1)
    e0, e1 = cute.math.exp(sc0 - top), cute.math.exp(sc1 - top)
    inv_total = rcp_approx(e0 + e1)
    w0, w1 = e0 * inv_total, e1 * inv_total
    m = cute.make_rmem_tensor((per, 8), Float32)
    ss = Float32(0.0)
    for i in cutlass.range_constexpr(per):
        c = i * COMPUTE_THREADS + tid
        if c < chunks:
            for half in cutlass.range_constexpr(2):
                vals = cute.make_rmem_tensor((4,), Float32)
                for j in cutlass.range_constexpr(4):
                    e = 4 * half + j
                    v = w0 * b[i, e] + w1 * p[i, e]
                    m[i, e], vals[j] = v, v
                    ss = ss + v * v
                if write_raw:
                    store_vec(raw, raw_base + 8 * c + 4 * half, vals, 4)
    ss = cta_sum(red, csync, [ss], 2, warp, lane)[0]
    rm = cute.math.rsqrt(ss * inv_h + Float32(rms_eps))
    for i in cutlass.range_constexpr(per):
        c = i * COMPUTE_THREADS + tid
        if c < chunks:
            vals = cute.make_rmem_tensor((8,), Float32)
            for e in cutlass.range_constexpr(8):
                vals[e] = m[i, e] * rm
            store_vec(normed, norm_base + 8 * c, vals, 8)
