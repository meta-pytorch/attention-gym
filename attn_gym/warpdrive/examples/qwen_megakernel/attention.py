"""Flash-decoding attention: each CTA scores two query heads sharing one KV head over
one split of the cache. The output projection merges splits before its GEMV."""

import cutlass
from cutlass import BFloat16, Float32, Int32, Int64, cute

from .tagged import fetch, publish
from .tiles import (
    BLOCK,
    COMPUTE_WARPS,
    HEAD_DIM,
    LOG2E,
    bf16_round,
    bf16x8_to_f32,
    group_sum,
    load_tile,
    load_vec,
    store_vec,
)

# Finite so subtracting two empty maxima is defined; empty partials have zero sum.
EMPTY_MAX = -1e30
ATTN_SCALE = HEAD_DIM**-0.5


@cute.jit
def split_blocks(pos, split, splits: cutlass.Constexpr):
    """Cached blocks [blk0, blk1) assigned to this split, and the split owning the new token."""
    blocks = (pos + BLOCK - 1) // BLOCK
    per = cutlass.max((blocks + splits - 1) // splits, Int32(1))
    blk0 = split * per
    blk1 = cutlass.max(cutlass.min(blk0 + per, blocks), blk0)
    newest = cutlass.max(blocks - 1, Int32(0)) // per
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
        vals = bf16x8_to_f32(load_tile(stage[t, None], d0 // 8 + 8 * half, 8))
        for e in cutlass.range_constexpr(8):
            out[8 * half + e] = vals[e]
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
def head_norm_rope(head, base, weight, cos, sin, rms_eps: cutlass.Constexpr):
    """HF q/k RMSNorm then rotate-half RoPE of one head in SMEM, in place, by one warp.
    This lane owns dims ``base``, ``base + 1`` and their partners ``base + 64``, ``+ 65``."""
    x = cute.make_rmem_tensor((4,), Float32)
    for half in cutlass.range_constexpr(2):
        for e in cutlass.range_constexpr(2):
            x[2 * half + e] = head[base + 64 * half + e]
    ss = Float32(0.0)
    for e in cutlass.range_constexpr(4):
        ss = ss + x[e] * x[e]
    ss = group_sum(ss, 32)
    rinv = cute.math.rsqrt(ss / HEAD_DIM + rms_eps)
    for e in cutlass.range_constexpr(2):
        lo = bf16_round(weight[e] * bf16_round(x[e] * rinv))
        hi = bf16_round(weight[2 + e] * bf16_round(x[2 + e] * rinv))
        head[base + e] = bf16_round(bf16_round(lo * cos[e]) + bf16_round(-hi * sin[e]))
        head[base + 64 + e] = bf16_round(bf16_round(hi * cos[2 + e]) + bf16_round(lo * sin[2 + e]))


def attn_o_index(op, layer, group, split, head, d):
    index = (layer * op.kv_heads + group) * op.splits + split
    return (index * op.per_row + head) * HEAD_DIM + d


def attn_ml_index(op, layer, group, head, split):
    index = (layer * op.kv_heads + group) * op.per_row + head
    return (index * op.splits + split) * 2


@cute.jit
def publish_empty_partial(op: cutlass.Constexpr, p, layer, group, split, epoch, tid):
    """An empty KV split publishes its zero-weight partial without waiting for QKV."""
    head, d = tid // HEAD_DIM, tid % HEAD_DIM
    publish(p.attn_o, attn_o_index(op, layer, group, split, head, d), 0.0, epoch)
    if d == 0:
        ml = attn_ml_index(op, layer, group, head, split)
        publish(p.attn_ml, ml, Float32(EMPTY_MAX), epoch)
        publish(p.attn_ml, ml + 1, Float32(0.0), epoch)


@cute.jit
def attention(op: cutlass.Constexpr, p, w, layer, group, split, pos, epoch, tid, warp, lane):
    """Score one KV split for a pair of query heads. Warp w scores positions 8w + 4i + g
    (i = 0, 1) in each 64-position block. Lane group g = lane // 8 holds a position;
    lane j = lane % 8 holds dimensions 8j..8j+7 and 64+8j..64+8j+7 (rotate-half pairs).
    Merge the warp-local online-softmax states, including the new token only in its split."""
    g = lane // 8
    j = lane % 8
    d0 = 8 * j
    heads = op.per_row
    max_len = p.k_cache.shape[0] // (op.layers * op.kv_heads)
    # Warps 0 .. heads - 1 norm and rotate the q heads, warp ``heads`` k: lane l owns dims
    # 2l, 2l + 1 and their rotate-half partners 64 + 2l, 65 + 2l. Norm weights and RoPE
    # depend on no other row, so they load before the fetch.
    norm = cute.make_rmem_tensor((4,), Float32)
    cos = cute.make_rmem_tensor((4,), Float32)
    sin = cute.make_rmem_tensor((4,), Float32)
    norm_weight = p.q_norm[layer, None]
    if warp == heads:
        norm_weight = p.k_norm[layer, None]
    for half in cutlass.range_constexpr(2):
        dim = 2 * lane + 64 * half
        pair = load_vec(norm_weight, dim, 2)
        cs = load_vec(p.rope[pos, 0, None], dim, 2)
        sn = load_vec(p.rope[pos, 1, None], dim, 2)
        for e in cutlass.range_constexpr(2):
            norm[2 * half + e] = pair[e]
            cos[2 * half + e] = cs[e]
            sin[2 * half + e] = sn[e]
    # Thread t fetches words 2t, 2t + 1 of [two query heads | key | value].
    q_words = heads * HEAD_DIM
    word = 2 * tid
    column = group * q_words + word
    k_column = (op.q_heads + group) * HEAD_DIM + word - q_words
    column = cutlass.select_(word >= q_words, k_column, column)
    v_column = k_column + (op.kv_heads - 1) * HEAD_DIM
    column = cutlass.select_(word >= q_words + HEAD_DIM, v_column, column)
    raw = cute.make_rmem_tensor((2,), Float32)
    fetch([(p.qkv, layer * op.qkv_rows + column, 2)], raw, epoch)
    p.qkvs[word] = raw[0]
    p.qkvs[word + 1] = raw[1]
    op.csync.sync()
    if warp < heads + 1:
        head_norm_rope(p.qkvs, warp * HEAD_DIM + 2 * lane, norm, cos, sin, op.rms_eps)
    op.csync.sync()
    q = cute.make_rmem_tensor((heads, 16), Float32)
    for hq in cutlass.range_constexpr(heads):
        qh = head_vec(p.qkvs, hq * HEAD_DIM, d0)
        for e in cutlass.range_constexpr(16):
            q[hq, e] = qh[e]
    m = cute.make_rmem_tensor((heads,), Float32)  # running max (log2 domain), warp-uniform
    lsum = cute.make_rmem_tensor((heads,), Float32)  # this lane group's sum of p
    o = cute.make_rmem_tensor((heads, 16), Float32)  # this lane group's sum of p * v
    m.fill(EMPTY_MAX)
    lsum.fill(0.0)
    o.fill(0.0)
    blk0, blk1, newest_split = split_blocks(pos, split, op.splits)
    for blk in cutlass.range(blk0, blk1, unroll=1):
        sc = cute.make_rmem_tensor((heads, 2), Float32)  # (head, i)
        with w.consume() as h:
            sK = h.view("KV", read=True)
            for i in cutlass.range_constexpr(2):
                pt = 8 * warp + 4 * i + g
                kv = stage_row(sK, pt, d0)
                valid = blk * BLOCK + pt < pos
                for hq in cutlass.range_constexpr(heads):
                    dot = Float32(0.0)
                    for e in cutlass.range_constexpr(16):
                        dot = dot + q[hq, e] * kv[e]
                    dot = group_sum(dot, 8)
                    score = bf16_round(bf16_round(dot) * ATTN_SCALE) * LOG2E
                    sc[hq, i] = cutlass.select_(valid, score, -Float32.inf)
        pr = cute.make_rmem_tensor((heads, 2), Float32)
        for hq in cutlass.range_constexpr(heads):
            bm = cutlass.max(sc[hq, 0], sc[hq, 1])
            bm = cutlass.max(bm, cute.arch.shuffle_sync_bfly(bm, offset=8))
            bm = cutlass.max(bm, cute.arch.shuffle_sync_bfly(bm, offset=16))
            m_new = cutlass.max(m[hq], bm)
            alpha = cute.math.exp2(m[hq] - m_new)
            m[hq] = m_new
            pr[hq, 0] = cute.math.exp2(sc[hq, 0] - m_new)
            pr[hq, 1] = cute.math.exp2(sc[hq, 1] - m_new)
            lsum[hq] = lsum[hq] * alpha + pr[hq, 0] + pr[hq, 1]
            for e in cutlass.range_constexpr(16):
                o[hq, e] = o[hq, e] * alpha
        with w.consume() as h:
            sV = h.view("KV", read=True)
            for i in cutlass.range_constexpr(2):
                pt = 8 * warp + 4 * i + g
                if blk * BLOCK + pt < pos:  # masked: p is 0 but stale v may be NaN
                    vv = stage_row(sV, pt, d0)
                    for hq in cutlass.range_constexpr(heads):
                        for e in cutlass.range_constexpr(16):
                            o[hq, e] = o[hq, e] + pr[hq, i] * vv[e]
    # The new token belongs to the split of the last KV block (``split_blocks``), which also
    # appends its K/V row at pos. Only that split's last block can hold pos, so only it
    # TMA-loads that row (masked above), and it stores after its own loads completed: no
    # async-proxy read races the generic store. When pos starts a new block, no split reads it.
    newest = split == newest_split
    k_new = head_vec(p.qkvs, heads * HEAD_DIM, d0)
    v_new = head_vec(p.qkvs, (heads + 1) * HEAD_DIM, d0)
    if newest:
        if tid < 8:  # warp 0, lane group 0
            row = (layer * op.kv_heads + group) * max_len + pos
            # Long caches can span more than 2^31 elements; widen before multiplying.
            offset = Int64(row) * HEAD_DIM
            row_layout = cute.make_layout((HEAD_DIM,))
            k_row = cute.make_tensor(p.k_cache.iterator + offset, row_layout)
            v_row = cute.make_tensor(p.v_cache.iterator + offset, row_layout)
            for half in cutlass.range_constexpr(2):
                kf = cute.make_rmem_tensor((8,), Float32)
                vf = cute.make_rmem_tensor((8,), Float32)
                for e in cutlass.range_constexpr(8):
                    kf[e] = k_new[half * 8 + e]
                    vf[e] = v_new[half * 8 + e]
                store_vec(k_row, d0 + 64 * half, kf, 8)
                store_vec(v_row, d0 + 64 * half, vf, 8)
    # Merge the four lane groups (they share m), then publish this warp's state to SMEM.
    for hq in cutlass.range_constexpr(heads):
        lsum[hq] = lsum[hq] + cute.arch.shuffle_sync_bfly(lsum[hq], offset=8)
        lsum[hq] = lsum[hq] + cute.arch.shuffle_sync_bfly(lsum[hq], offset=16)
        for e in cutlass.range_constexpr(16):
            o[hq, e] = o[hq, e] + cute.arch.shuffle_sync_bfly(o[hq, e], offset=8)
            o[hq, e] = o[hq, e] + cute.arch.shuffle_sync_bfly(o[hq, e], offset=16)
    att = p.att
    if g == 0:
        for hq in cutlass.range_constexpr(heads):
            for e in cutlass.range_constexpr(8):
                att[warp, hq * HEAD_DIM + d0 + e] = o[hq, e]
                att[warp, hq * HEAD_DIM + d0 + 64 + e] = o[hq, 8 + e]
        if j == 0:
            for hq in cutlass.range_constexpr(heads):
                att[warp, heads * HEAD_DIM + hq] = m[hq]
                att[warp, heads * HEAD_DIM + heads + hq] = lsum[hq]
    if newest:
        if warp == 0:  # entry COMPUTE_WARPS is the new token: m = its score, l = 1, O = v
            for hq in cutlass.range_constexpr(heads):
                dot = Float32(0.0)
                for e in cutlass.range_constexpr(16):
                    dot = dot + q[hq, e] * k_new[e]
                dot = group_sum(dot, 8)
                score = bf16_round(bf16_round(dot) * ATTN_SCALE) * LOG2E
                if g == 0:
                    for e in cutlass.range_constexpr(8):
                        att[COMPUTE_WARPS, hq * HEAD_DIM + d0 + e] = v_new[e]
                        att[COMPUTE_WARPS, hq * HEAD_DIM + d0 + 64 + e] = v_new[8 + e]
                    if j == 0:
                        att[COMPUTE_WARPS, heads * HEAD_DIM + hq] = score
                        att[COMPUTE_WARPS, heads * HEAD_DIM + heads + hq] = Float32(1.0)
    op.csync.sync()
    # Thread t merges dim t % HEAD_DIM of query head t // HEAD_DIM.
    hq, d = tid // HEAD_DIM, tid % HEAD_DIM
    num, mx, den = merge_states(p.att, heads, hq, d, newest)
    publish(p.attn_o, attn_o_index(op, layer, group, split, hq, d), num, epoch)
    if d == 0:
        ml = attn_ml_index(op, layer, group, hq, split)
        publish(p.attn_ml, ml, mx, epoch)
        publish(p.attn_ml, ml + 1, den, epoch)
    # The next attention row rewrites att and qkvs.
    op.csync.sync()
    return w


@cute.jit
def combine_attention(op: cutlass.Constexpr, p, layer, ks, epoch, xs, warp, lane):
    """Build one output-projection split's four query heads. Each warp merges half a
    head, and each lane merges two dimensions, in KV split order. Each half-warp
    reduces its 16 split maxima, then broadcasts each split's scale and denominator."""
    hh, half = warp // 2, warp % 2
    q_head = ks * op.heads_per_split + hh
    group, head = q_head // op.per_row, q_head % op.per_row
    ml = attn_ml_index(op, layer, group, head, lane % op.splits)
    d = (lane + 32 * half) * 2
    segments = [(p.attn_ml, ml, 2)] + [
        (p.attn_o, attn_o_index(op, layer, group, sp, head, d), 2) for sp in range(op.splits)
    ]
    vals = cute.make_rmem_tensor((2 + 2 * op.splits,), Float32)
    fetch(segments, vals, epoch)
    mx = vals[0]
    for i in cutlass.range_constexpr(op.splits.bit_length() - 1):
        mx = cutlass.max(mx, cute.arch.shuffle_sync_bfly(mx, offset=1 << i))
    local_scale = cute.math.exp2(vals[0] - mx)
    den, num0, num1 = Float32(0.0), Float32(0.0), Float32(0.0)
    for sp in cutlass.range_constexpr(op.splits):
        s = cute.arch.shuffle_sync(local_scale, offset=sp)
        den = den + cute.arch.shuffle_sync(vals[1], offset=sp) * s
        num0 = num0 + vals[2 + sp * 2] * s
        num1 = num1 + vals[3 + sp * 2] * s
    xs[hh * HEAD_DIM + d] = BFloat16(num0 / den)
    xs[hh * HEAD_DIM + d + 1] = BFloat16(num1 / den)
