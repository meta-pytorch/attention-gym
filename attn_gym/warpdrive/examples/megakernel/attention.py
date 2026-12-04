"""Flash-decoding helpers for KV split assignment, head slices and online-softmax merges.

In the attention rows' lane layout, lane group ``lane // 8`` holds a position and lane
``j = lane % 8`` its dims ``8j .. 8j + 7`` and their rotate-half partners
``64 + 8j .. 64 + 8j + 7``.
"""

import cutlass
from cutlass import BFloat16, Float32, Int32, cute

from attn_gym.warpdrive.examples.megakernel.constants import BLOCK, COMPUTE_WARPS, HEAD_DIM
from attn_gym.warpdrive.examples.megakernel.regmath import load_vec

# Finite so subtracting two empty maxima is defined; empty partials have zero sum.
EMPTY_MAX = -1e30


@cute.jit
def split_blocks(pos, split, splits: cutlass.Constexpr, window: cutlass.Constexpr = None):
    """``(blk0, blk1, newest)``: the KV blocks ``[blk0, blk1)`` of cached keys that ``split`` of
    ``splits`` reads (positions ``[0, pos)``; with a sliding ``window``, only the last
    ``window - 1``), and the split of the last such block, which also scores the new token at
    ``pos`` (split 0 when no key is cached). Later splits are empty."""
    first = 0
    if cutlass.const_expr(window is not None):
        first = cutlass.max(pos - (window - 1), Int32(0)) // BLOCK
    last = (pos + BLOCK - 1) // BLOCK
    n = last - first
    per = cutlass.max((n + splits - 1) // splits, Int32(1))
    blk0 = first + split * per
    blk1 = cutlass.max(cutlass.min(blk0 + per, last), blk0)
    newest = cutlass.max(n - 1, Int32(0)) // per
    return blk0, blk1, newest


@cute.jit
def head_vec(src, base, d0):
    """This lane's dims d0..d0+7 and 64+d0..64+d0+7 of a head starting at ``base``."""
    lo = load_vec(src, base + d0, 8)
    hi = load_vec(src, base + 64 + d0, 8)
    out = cute.make_rmem_tensor((16,), Float32)
    for e in cutlass.range_constexpr(8):
        out[e] = lo[e]
        out[8 + e] = hi[e]
    return out


@cute.jit
def stage_row(stage, t, d0):
    """Dims d0..d0+7 and 64+d0..64+d0+7 of position ``t`` of a KV stage, as fp32."""
    out = cute.make_rmem_tensor((16,), Float32)
    for half in cutlass.range_constexpr(2):
        frag = cute.make_rmem_tensor((1, 8), BFloat16)
        cute.autovec_copy(cute.local_tile(stage, (1, 8), (t, d0 // 8 + 8 * half)), frag)
        vals = frag.load().to(Float32)
        for e in cutlass.range_constexpr(8):
            out[8 * half + e] = vals[0, e]
    return out


@cute.jit
def merge_states(att: cute.Tensor, heads: cutlass.Constexpr, hq, d, newest):
    """Merge the warps' states for head ``hq``, dim ``d`` into ``(num, max, den)``.

    Each row of ``att`` stores all heads' numerators, then maxima in log2 units, then
    denominator sums. The last row holds the new token's state, written only in the
    newest split. Merge it after the compute warps, when present.
    """
    mx = Float32(EMPTY_MAX)
    for e in cutlass.range_constexpr(COMPUTE_WARPS):
        mx = cutlass.max(mx, att[e, heads * HEAD_DIM + hq])
    if newest:
        mx = cutlass.max(mx, att[COMPUTE_WARPS, heads * HEAD_DIM + hq])
    num = Float32(0.0)
    den = Float32(0.0)
    for e in cutlass.range_constexpr(COMPUTE_WARPS):
        scale = cute.math.exp2(att[e, heads * HEAD_DIM + hq] - mx)
        num = num + att[e, hq * HEAD_DIM + d] * scale
        den = den + att[e, heads * HEAD_DIM + heads + hq] * scale
    if newest:
        scale = cute.math.exp2(att[COMPUTE_WARPS, heads * HEAD_DIM + hq] - mx)
        num = num + att[COMPUTE_WARPS, hq * HEAD_DIM + d] * scale
        den = den + att[COMPUTE_WARPS, heads * HEAD_DIM + heads + hq] * scale
    return num, mx, den


@cute.jit
def split_scales(ml: cute.Tensor, splits: cutlass.Constexpr, sink=None):
    """Return the split scales and merged denominator from the warp's partial stats.

    Lane ``s`` holds split ``s``'s max (log2 units) and sum in ``ml[0:2]`` for
    ``s < splits <= 32``. The optional sink logit (also in log2 units) contributes
    to the maximum and seeds the denominator before accumulating in split order.
    """
    ms = cute.make_rmem_tensor((splits,), Float32)
    m = Float32(EMPTY_MAX) if cutlass.const_expr(sink is None) else sink
    for sp in cutlass.range_constexpr(splits):
        ms[sp] = cute.arch.shuffle_sync(ml[0], offset=sp)
        m = cutlass.max(m, ms[sp])
    den = Float32(0.0) if cutlass.const_expr(sink is None) else cute.math.exp2(sink - m)
    for sp in cutlass.range_constexpr(splits):
        ms[sp] = cute.math.exp2(ms[sp] - m)
        den = den + cute.arch.shuffle_sync(ml[1], offset=sp) * ms[sp]
    return ms, den
