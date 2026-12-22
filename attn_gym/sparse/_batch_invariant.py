"""Fixed per-query sparse attention shared by gather and paged decode.

One CTA owns up to 16 consecutive query heads of one KV head. It walks a compact
selection followed by the local window, including a tile straddling the two sets.
Tile size depends only on the device, dtype and feature dimensions, never batching.
Neither query packing nor cache pages change the arithmetic. Metadata
only changes addresses; FP fusion is disabled for the same reason as the recurrent
delta-rule scan. Backward remains the gather backend's existing implementation.
"""

import torch
import triton
import triton.language as tl

from attn_gym._backends.arch import get_device_properties
from attn_gym._backends.triton.utils import (
    _document_ids,
    launch_addressed,
    offset_strides,
    ptr_offset,
)

from .gather_attn.impl.triton.primitives import online_softmax_update, resolve_selected_rows


def _key_tile(dtype, dim, dim_v, shared_memory):
    # Large FP32 tiles require additional storage for tf32x3. Smaller Ampere GPUs
    # also cannot fit 64 BF16 keys at width 512. Keep the choice common to both APIs.
    if dtype == torch.float32 and max(dim, dim_v) >= 256:
        return 16
    if max(dim, dim_v) > 256 and shared_memory < 163840:
        return 16
    return 64


def _head_tile(dtype, dim, dim_v, shared_memory):
    # FP32 width 512 needs fewer query heads on consumer Ampere: a 16x16 tile
    # uses 133120 bytes, while a 4x16 tile uses 82432 bytes (limit 101376).
    return 4 if dtype == torch.float32 and max(dim, dim_v) > 256 and shared_memory < 133120 else 16


@triton.jit
def _row_ptrs(
    base_ptr,
    row_indices,
    dims,
    strides,
    UNIT_LAST_STRIDE: tl.constexpr,
    ALIGNED_16B: tl.constexpr,
):
    if UNIT_LAST_STRIDE:
        base = ptr_offset(row_indices, strides[:3])
        if ALIGNED_16B:
            align: tl.constexpr = 128 // base_ptr.dtype.element_ty.primitive_bitwidth
            base = tl.multiple_of(base, (1, align))
        return base_ptr + base + dims[None, :]
    return base_ptr + ptr_offset(row_indices + (dims[None, :],), strides)


@triton.jit
def _load_cache(
    K,
    strides,
    page,
    slot,
    head,
    dims,
    valid_rows,
    WIDTH: tl.constexpr,
    UNIT_LAST_STRIDE: tl.constexpr,
    ALIGNED_16B: tl.constexpr,
):
    return tl.load(
        _row_ptrs(K, (page[:, None], slot[:, None], head), dims, strides, UNIT_LAST_STRIDE, ALIGNED_16B),
        valid_rows[:, None] & (dims[None, :] < WIDTH),
        0.0,
    )


@triton.jit
def _load_straddling_cache(
    K,
    WK,
    strides_k,
    strides_wk,
    page,
    slot,
    wpage,
    wslot,
    head,
    dims,
    sparse,
    valid_rows,
    WIDTH: tl.constexpr,
    UNIT_LAST_STRIDE: tl.constexpr,
    ALIGNED_16B: tl.constexpr,
):
    # Select row pointers rather than loaded tiles so only one (BN, WIDTH) tile is live in registers.
    if UNIT_LAST_STRIDE:
        k_base = ptr_offset((page[:, None], slot[:, None], head), strides_k[:3])
        wk_base = ptr_offset((wpage[:, None], wslot[:, None], head), strides_wk[:3])
        row_ptrs = tl.where(sparse[:, None], K + k_base, WK + wk_base)
        if ALIGNED_16B:
            # Triton pointer tt.divisibility is in bytes, unlike integer offsets (in elements).
            row_ptrs = tl.multiple_of(row_ptrs, (1, 16))
        ptrs = row_ptrs + dims[None, :]
    else:
        k_ptrs = K + ptr_offset((page[:, None], slot[:, None], head, dims[None, :]), strides_k)
        wk_ptrs = WK + ptr_offset((wpage[:, None], wslot[:, None], head, dims[None, :]), strides_wk)
        ptrs = tl.where(sparse[:, None], k_ptrs, wk_ptrs)
    return tl.load(ptrs, valid_rows[:, None] & (dims[None, :] < WIDTH), 0.0)


@triton.jit
def _single_pool_tile(
    q,
    qr,
    accumulator,
    maximum,
    denominator,
    K,
    V,
    KR,
    Table,
    strides_k,
    strides_v,
    strides_kr,
    table_strides,
    sequence,
    batch,
    kv_head,
    entry,
    valid,
    head_valid,
    dims,
    dims_v,
    dims_r,
    PAGE,
    D: tl.constexpr,
    DV: tl.constexpr,
    DR: tl.constexpr,
    BN: tl.constexpr,
    SCALE: tl.constexpr,
    PAGED: tl.constexpr,
    V_IS_K: tl.constexpr,
    UNIT_LAST_STRIDE: tl.constexpr,
    ALIGNED_16B: tl.constexpr,
    offset_type: tl.constexpr,
):
    """Load one BN-key tile from a single KV pool and merge into online softmax state."""
    if PAGED:
        page = tl.load(
            Table + ptr_offset((sequence, entry // PAGE), table_strides),
            valid,
            0,
        ).to(offset_type)
        slot = entry % PAGE
    else:
        page = tl.full((BN,), 0, offset_type) + batch
        slot = entry
    keys = _load_cache(K, strides_k, page, slot, kv_head, dims, valid, D, UNIT_LAST_STRIDE, ALIGNED_16B)
    logits = tl.dot(q, tl.trans(keys), input_precision="tf32x3")
    if DR:
        ropes = _load_cache(KR, strides_kr, page, slot, kv_head, dims_r, valid, DR, UNIT_LAST_STRIDE, ALIGNED_16B)
        logits += tl.dot(qr, tl.trans(ropes), input_precision="tf32x3")
    logits = tl.where(head_valid[:, None] & valid[None, :], logits * SCALE, -float("inf"))
    if V_IS_K:
        values = keys
    else:
        values = _load_cache(V, strides_v, page, slot, kv_head, dims_v, valid, DV, UNIT_LAST_STRIDE, ALIGNED_16B)
    return online_softmax_update(accumulator, maximum, denominator, logits, values, WIDE_FP16_PV=True)


@triton.jit
def _straddling_tile(
    q,
    qr,
    accumulator,
    maximum,
    denominator,
    K,
    V,
    KR,
    Table,
    WK,
    WV,
    WR,
    WTable,
    strides_k,
    strides_v,
    strides_kr,
    table_strides,
    strides_wk,
    strides_wv,
    strides_wr,
    wtable_strides,
    sequence,
    batch,
    kv_head,
    entry,
    sparse,
    valid,
    head_valid,
    dims,
    dims_v,
    dims_r,
    PAGE,
    WPAGE,
    D: tl.constexpr,
    DV: tl.constexpr,
    DR: tl.constexpr,
    BN: tl.constexpr,
    SCALE: tl.constexpr,
    PAGED: tl.constexpr,
    V_IS_K: tl.constexpr,
    UNIT_LAST_STRIDE: tl.constexpr,
    ALIGNED_16B: tl.constexpr,
    offset_type: tl.constexpr,
):
    """Load one BN-key tile straddling separate sparse and window KV pools."""
    sparse_valid = sparse & valid
    window_valid = ~sparse & valid
    if PAGED:
        page = tl.load(
            Table + ptr_offset((sequence, entry // PAGE), table_strides),
            sparse_valid,
            0,
        ).to(offset_type)
        wpage = tl.load(
            WTable + ptr_offset((sequence, entry // WPAGE), wtable_strides),
            window_valid,
            0,
        ).to(offset_type)
        slot, wslot = entry % PAGE, entry % WPAGE
    else:
        page = tl.full((BN,), 0, offset_type) + batch
        wpage = page
        slot = entry
        wslot = entry
    keys = _load_straddling_cache(
        K,
        WK,
        strides_k,
        strides_wk,
        page,
        slot,
        wpage,
        wslot,
        kv_head,
        dims,
        sparse,
        valid,
        D,
        UNIT_LAST_STRIDE,
        ALIGNED_16B,
    )
    logits = tl.dot(q, tl.trans(keys), input_precision="tf32x3")
    if DR:
        ropes = _load_straddling_cache(
            KR,
            WR,
            strides_kr,
            strides_wr,
            page,
            slot,
            wpage,
            wslot,
            kv_head,
            dims_r,
            sparse,
            valid,
            DR,
            UNIT_LAST_STRIDE,
            ALIGNED_16B,
        )
        logits += tl.dot(qr, tl.trans(ropes), input_precision="tf32x3")
    logits = tl.where(head_valid[:, None] & valid[None, :], logits * SCALE, -float("inf"))
    if V_IS_K:
        values = keys
    else:
        values = _load_straddling_cache(
            V,
            WV,
            strides_v,
            strides_wv,
            page,
            slot,
            wpage,
            wslot,
            kv_head,
            dims_v,
            sparse,
            valid,
            DV,
            UNIT_LAST_STRIDE,
            ALIGNED_16B,
        )
    return online_softmax_update(accumulator, maximum, denominator, logits, values, WIDE_FP16_PV=True)


# Triton 3.9 still specializes tuple members. Pass arbitrary layout strides as
# scalars at the JIT boundary, then group them by operand for address arithmetic.
@triton.jit(
    do_not_specialize=[
        "T",
        "batch_start",
        "TOPK",
        "N",
        "PAGE",
        "WPAGE",
        "table_seq",
        "table_page",
        "wtable_seq",
        "wtable_page",
        "q_batch",
        "q_head",
        "q_token",
        "q_dim",
        "k_page",
        "k_slot",
        "k_head",
        "k_dim",
        "v_page",
        "v_slot",
        "v_head",
        "v_dim",
        "wk_page",
        "wk_slot",
        "wk_head",
        "wk_dim",
        "wv_page",
        "wv_slot",
        "wv_head",
        "wv_dim",
        "qr_batch",
        "qr_head",
        "qr_token",
        "qr_dim",
        "kr_page",
        "kr_slot",
        "kr_head",
        "kr_dim",
        "wr_page",
        "wr_slot",
        "wr_head",
        "wr_dim",
        "o_batch",
        "o_head",
        "o_token",
        "o_dim",
        "lse_batch",
        "lse_head",
        "lse_token",
    ]
)
def _attention(
    Q,
    K,
    V,
    WK,
    WV,
    QR,
    KR,
    WR,
    Indices,
    Counts,
    CuQ,
    Table,
    WTable,
    Meta,
    Sink,
    Out,
    Lse,
    T,
    batch_start,
    TOPK,
    N,
    PAGE,
    WPAGE,
    table_seq,
    table_page,
    wtable_seq,
    wtable_page,
    q_batch,
    q_head,
    q_token,
    q_dim,
    k_page,
    k_slot,
    k_head,
    k_dim,
    v_page,
    v_slot,
    v_head,
    v_dim,
    wk_page,
    wk_slot,
    wk_head,
    wk_dim,
    wv_page,
    wv_slot,
    wv_head,
    wv_dim,
    qr_batch,
    qr_head,
    qr_token,
    qr_dim,
    kr_page,
    kr_slot,
    kr_head,
    kr_dim,
    wr_page,
    wr_slot,
    wr_head,
    wr_dim,
    o_batch,
    o_head,
    o_token,
    o_dim,
    lse_batch,
    lse_head,
    lse_token,
    H: tl.constexpr,
    HK: tl.constexpr,
    D: tl.constexpr,
    DV: tl.constexpr,
    DR: tl.constexpr,
    BD: tl.constexpr,
    BV: tl.constexpr,
    BR: tl.constexpr,
    BN: tl.constexpr,
    BH: tl.constexpr,
    WINDOW: tl.constexpr,
    SCALE: tl.constexpr,
    PAGED: tl.constexpr,
    HAS_CU: tl.constexpr,
    HAS_SINK: tl.constexpr,
    V_IS_K: tl.constexpr,
    HAS_WINDOW: tl.constexpr,
    SAME_WINDOW_POOL: tl.constexpr,
    UNIT_LAST_STRIDE: tl.constexpr,
    ALIGNED_16B: tl.constexpr,
    USE_INT64_OFFSETS: tl.constexpr,
):
    offset_type: tl.constexpr = tl.int64 if USE_INT64_OFFSETS else tl.int32
    head_tile = tl.program_id(2).to(offset_type)
    group = H // HK
    kv_head = head_tile // tl.cdiv(group, BH)
    heads = kv_head * group + head_tile % tl.cdiv(group, BH) * BH + tl.arange(0, BH)
    head_valid = heads < (kv_head + 1) * group
    # All address products widen before multiplication on the wide ABI.
    query = tl.program_id(0).to(offset_type)
    batch = 0 if PAGED else tl.program_id(1).to(offset_type) + batch_start
    strides_q = offset_strides((q_batch, q_head, q_token, q_dim), USE_INT64_OFFSETS)
    strides_k = offset_strides((k_page, k_slot, k_head, k_dim), USE_INT64_OFFSETS)
    strides_v = offset_strides((v_page, v_slot, v_head, v_dim), USE_INT64_OFFSETS)
    strides_wk = offset_strides((wk_page, wk_slot, wk_head, wk_dim), USE_INT64_OFFSETS)
    strides_wv = offset_strides((wv_page, wv_slot, wv_head, wv_dim), USE_INT64_OFFSETS)
    row = batch * T + query
    count = tl.load(Counts + row).to(offset_type)
    table_strides = offset_strides((table_seq, table_page), USE_INT64_OFFSETS)
    wtable_strides = offset_strides((wtable_seq, wtable_page), USE_INT64_OFFSETS)
    if PAGED:
        sequence = tl.load(Meta + row * 3)
        window_start = tl.load(Meta + row * 3 + 1)
        window_end = tl.load(Meta + row * 3 + 2)
    else:
        sequence = batch
        first = 0
        if HAS_CU:
            doc = _document_ids(CuQ, query, N, USE_INT64_OFFSETS)
            first = tl.load(CuQ + doc)
        window_start = tl.maximum(first, query + 1 - WINDOW)
        window_end = query + 1 if WINDOW else window_start
        if HAS_CU:
            window_end = tl.where(query < tl.load(CuQ + N), window_end, window_start)
    total = count + window_end - window_start
    dims = tl.arange(0, BD)
    dims_v = tl.arange(0, BV)
    q = tl.load(
        _row_ptrs(Q, (batch, heads[:, None], query), dims, strides_q, UNIT_LAST_STRIDE, ALIGNED_16B),
        head_valid[:, None] & (dims[None, :] < D),
        0.0,
    )
    dims_r = tl.arange(0, BR)
    strides_kr = offset_strides((kr_page, kr_slot, kr_head, kr_dim), USE_INT64_OFFSETS)
    strides_wr = offset_strides((wr_page, wr_slot, wr_head, wr_dim), USE_INT64_OFFSETS)
    if DR:
        strides_qr = offset_strides((qr_batch, qr_head, qr_token, qr_dim), USE_INT64_OFFSETS)
        qr = tl.load(
            _row_ptrs(QR, (batch, heads[:, None], query), dims_r, strides_qr, UNIT_LAST_STRIDE, ALIGNED_16B),
            head_valid[:, None] & (dims_r[None, :] < DR),
            0.0,
        )
    else:
        qr = q
    maximum = tl.full((BH,), -float("inf"), tl.float32)
    denominator = tl.full((BH,), 0.0, tl.float32)
    accumulator = tl.zeros((BH, BV), tl.float32)
    if SAME_WINDOW_POOL or not HAS_WINDOW:
        for start in range(0, total, BN):
            column = start + tl.arange(0, BN)
            valid = column < total
            if HAS_WINDOW:
                sparse = column < count
                selected = tl.load(Indices + row * TOPK + column, sparse, 0)
                entry = tl.where(sparse, selected, window_start + column - count).to(offset_type)
            else:
                entry = tl.load(Indices + row * TOPK + column, valid, 0).to(offset_type)
            accumulator, maximum, denominator = _single_pool_tile(
                q,
                qr,
                accumulator,
                maximum,
                denominator,
                K,
                V,
                KR,
                Table,
                strides_k,
                strides_v,
                strides_kr,
                table_strides,
                sequence,
                batch,
                kv_head,
                entry,
                valid,
                head_valid,
                dims,
                dims_v,
                dims_r,
                PAGE,
                D,
                DV,
                DR,
                BN,
                SCALE,
                PAGED,
                V_IS_K,
                UNIT_LAST_STRIDE,
                ALIGNED_16B,
                offset_type,
            )
    else:
        # Split into pure sparse tiles, at most one straddling tile, and pure window tiles.
        # Every tile covers the exact same BN columns and runs identical FP operations.
        full_sparse = count - (count % BN)
        all_valid = tl.full((BN,), True, tl.int1)
        for start in range(0, full_sparse, BN):
            column = start + tl.arange(0, BN)
            entry = tl.load(Indices + row * TOPK + column).to(offset_type)
            accumulator, maximum, denominator = _single_pool_tile(
                q,
                qr,
                accumulator,
                maximum,
                denominator,
                K,
                V,
                KR,
                Table,
                strides_k,
                strides_v,
                strides_kr,
                table_strides,
                sequence,
                batch,
                kv_head,
                entry,
                all_valid,
                head_valid,
                dims,
                dims_v,
                dims_r,
                PAGE,
                D,
                DV,
                DR,
                BN,
                SCALE,
                PAGED,
                V_IS_K,
                UNIT_LAST_STRIDE,
                ALIGNED_16B,
                offset_type,
            )
        if full_sparse < count:
            column = full_sparse + tl.arange(0, BN)
            sparse = column < count
            selected = tl.load(Indices + row * TOPK + column, sparse, 0)
            entry = tl.where(sparse, selected, window_start + column - count).to(offset_type)
            valid = column < total
            accumulator, maximum, denominator = _straddling_tile(
                q,
                qr,
                accumulator,
                maximum,
                denominator,
                K,
                V,
                KR,
                Table,
                WK,
                WV,
                WR,
                WTable,
                strides_k,
                strides_v,
                strides_kr,
                table_strides,
                strides_wk,
                strides_wv,
                strides_wr,
                wtable_strides,
                sequence,
                batch,
                kv_head,
                entry,
                sparse,
                valid,
                head_valid,
                dims,
                dims_v,
                dims_r,
                PAGE,
                WPAGE,
                D,
                DV,
                DR,
                BN,
                SCALE,
                PAGED,
                V_IS_K,
                UNIT_LAST_STRIDE,
                ALIGNED_16B,
                offset_type,
            )
        window_tile_start = tl.where(full_sparse < count, full_sparse + BN, full_sparse)
        for start in range(window_tile_start, total, BN):
            column = start + tl.arange(0, BN)
            valid = column < total
            entry = (window_start + column - count).to(offset_type)
            accumulator, maximum, denominator = _single_pool_tile(
                q,
                qr,
                accumulator,
                maximum,
                denominator,
                WK,
                WV,
                WR,
                WTable,
                strides_wk,
                strides_wv,
                strides_wr,
                wtable_strides,
                sequence,
                batch,
                kv_head,
                entry,
                valid,
                head_valid,
                dims,
                dims_v,
                dims_r,
                WPAGE,
                D,
                DV,
                DR,
                BN,
                SCALE,
                PAGED,
                V_IS_K,
                UNIT_LAST_STRIDE,
                ALIGNED_16B,
                offset_type,
            )
    key_scale = 1.0
    if HAS_SINK:
        # Merge the zero-value sink without adding a column to the value dot.
        sink = tl.load(Sink + heads, head_valid, -float("inf")).to(tl.float32)
        merged_max = tl.maximum(maximum, sink)
        safe_max = tl.where(merged_max == -float("inf"), 0.0, merged_max)
        key_scale = tl.exp(maximum - safe_max)
        sink_weight = tl.where(sink == float("inf"), 1.0, tl.exp(sink - safe_max))
        denominator = denominator * key_scale + sink_weight
        maximum = merged_max
    output = accumulator * tl.where(denominator > 0, key_scale / denominator, 0.0)[:, None]
    strides_o = offset_strides((o_batch, o_head, o_token, o_dim), USE_INT64_OFFSETS)
    tl.store(
        _row_ptrs(Out, (batch, heads[:, None], query), dims_v, strides_o, UNIT_LAST_STRIDE, ALIGNED_16B),
        output,
        head_valid[:, None] & (dims_v[None, :] < DV),
    )
    if Lse is not None:
        lse = tl.where(denominator > 0, maximum + tl.log(denominator), -float("inf"))
        if HAS_SINK:
            # With no keys the LSE is the sink itself, including the sign of zero.
            lse = tl.where(total == 0, sink, lse)
        strides_lse = offset_strides((lse_batch, lse_head, lse_token), USE_INT64_OFFSETS)
        tl.store(Lse + ptr_offset((batch, heads, query), strides_lse), lse, head_valid)


def _same_tensor(a, b):
    return a is b or (
        a is not None
        and b is not None
        and a.device == b.device
        and a.device.type == "cuda"
        and a.dtype == b.dtype
        and a.shape == b.shape
        and a.stride() == b.stride()
        and a.data_ptr() != 0
        and a.data_ptr() == b.data_ptr()
    )


def _launch(
    query,
    key,
    value,
    local_key,
    local_value,
    indices,
    counts,
    sink,
    out,
    lse,
    *,
    kv_heads,
    scale,
    window=0,
    has_window=True,
    cu_seqlens=None,
    query_rope=None,
    key_rope=None,
    local_rope=None,
    table=None,
    window_table=None,
    metadata=None,
):
    batch, heads, tokens, dim = query.shape
    if query.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("batch-invariant sparse attention supports FP16, BF16, and FP32 inputs.")
    if not batch or not tokens:
        return
    dim_v = value.shape[-1]
    dim_r = 0 if query_rope is None else query_rope.shape[-1]
    if max(dim, dim_v) > 512 or dim_r > 128:
        raise ValueError("batch-invariant sparse attention requires head dims <= 512 and RoPE <= 128")
    query_rope = query if not dim_r else query_rope
    key_rope = key if not dim_r else key_rope
    if not has_window:
        local_key = key
        local_value = value
        local_rope = key_rope
        window_table = table
    else:
        local_key = key if local_key is None else local_key
        local_value = value if local_value is None else local_value
        local_rope = key_rope if local_rope is None else local_rope
    qkv = (query, key, value, local_key, local_value)
    ropes = (query_rope, key_rope, local_rope)
    routing = (indices, counts, cu_seqlens, table, window_table, metadata)
    tensors = (*qkv, *ropes, *routing, sink, out, lse)
    strides = (
        *((0, 0) if table is None else table.stride()),
        *((0, 0) if window_table is None else window_table.stride()),
        *(stride for tensor in (*qkv, *ropes, out) for stride in tensor.stride()),
        *((0, 0, 0) if lse is None else lse.stride()),
    )
    shared_memory = get_device_properties(query.device.index).shared_memory_per_block_optin
    block_d = max(16, triton.next_power_of_2(dim))
    block_v = max(16, triton.next_power_of_2(dim_v))
    block_r = max(16, triton.next_power_of_2(dim_r))
    block_n = _key_tile(query.dtype, block_d, block_v, shared_memory)
    wide_counts = tokens + indices.shape[-1] + block_n - 1 >= 2**31
    if table is not None:
        wide_counts |= max(table.shape[1] * key.shape[1], window_table.shape[1] * local_key.shape[1]) >= 2**31
    head_tile = _head_tile(query.dtype, dim, dim_v, shared_memory)
    head_tiles = kv_heads * triton.cdiv(heads // kv_heads, head_tile)
    v_is_k = _same_tensor(value, key) and _same_tensor(local_value, local_key)
    same_window_pool = not has_window or (
        _same_tensor(local_key, key)
        and _same_tensor(local_value, value)
        and _same_tensor(local_rope, key_rope)
        and (table is None or _same_tensor(window_table, table))
    )
    unit_last_stride = all(tensor.stride(-1) == 1 for tensor in (*qkv, *ropes, out))
    elem_align = max(1, 16 // query.element_size())
    aligned_16b = unit_last_stride and all(
        tensor.data_ptr() % 16 == 0 and all(s % elem_align == 0 for s in tensor.stride()[:-1])
        for tensor in (*qkv, *ropes, out)
    )
    num_warps = 8 if max(block_d, block_v) > 256 and shared_memory >= 163840 else 4
    effective_d = block_d + (block_r if dim_r else 0)
    num_stages = (
        2 if shared_memory >= 163840 and query.dtype != torch.float32 and max(effective_d, block_v) <= 256 else 1
    )
    # CUDA grid Y is limited to 65535; keep the full token range on grid X.
    for batch_start in range(0, batch, 65535):
        grid = (tokens, min(65535, batch - batch_start), head_tiles)
        launch_addressed(
            _attention[grid],
            *tensors,
            tokens,
            batch_start,
            indices.shape[-1],
            0 if cu_seqlens is None else cu_seqlens.numel() - 1,
            key.shape[1],
            local_key.shape[1],
            *strides,
            H=heads,
            HK=kv_heads,
            D=dim,
            DV=dim_v,
            DR=dim_r,
            BD=block_d,
            BV=block_v,
            BR=block_r,
            BN=block_n,
            BH=head_tile,
            WINDOW=window,
            SCALE=scale,
            PAGED=table is not None,
            HAS_CU=cu_seqlens is not None,
            HAS_SINK=sink is not None,
            V_IS_K=v_is_k,
            HAS_WINDOW=has_window,
            SAME_WINDOW_POOL=same_window_pool,
            UNIT_LAST_STRIDE=unit_last_stride,
            ALIGNED_16B=aligned_16b,
            int64_offsets=wide_counts,
            num_warps=num_warps,
            num_stages=num_stages,
            enable_fp_fusion=False,
        )


def gather_forward(
    query,
    sparse_kv,
    local_kv,
    indices,
    sink,
    cu_seqlens,
    cu_seqlens_k,
    window,
    scale,
    *,
    kv_heads,
    sparse_v=None,
    local_v=None,
    query_rope=None,
    sparse_rope=None,
    local_rope=None,
):
    if query_rope is not None:
        from .gather_attn.impl.triton.forward import ROPE_REQUIREMENTS
        from .gather_attn.impl.triton.primitives import can_use_shared_kv_schedule

        if not can_use_shared_kv_schedule(query, sparse_kv, local_kv, window, query_rope, sparse_rope, local_rope):
            raise ValueError(ROPE_REQUIREMENTS)
    rows, counts, _, _ = resolve_selected_rows(indices, sparse_kv.shape[2], cu_seqlens, cu_seqlens_k)
    out = query.new_empty(query.shape)
    lse = query.new_empty(query.shape[:3], dtype=torch.float32)

    def cache(tensor):
        return None if tensor is None else tensor.permute(0, 2, 1, 3)

    key = cache(sparse_kv)
    value = key if sparse_v is None else cache(sparse_v)
    local_key = cache(local_kv)
    local_value = local_key if local_v is None else cache(local_v)

    _launch(
        query,
        key,
        value,
        local_key,
        local_value,
        rows,
        counts,
        sink,
        out,
        lse,
        kv_heads=kv_heads,
        scale=scale,
        window=window,
        has_window=window > 0,
        cu_seqlens=cu_seqlens,
        query_rope=query_rope,
        key_rope=cache(sparse_rope),
        local_rope=cache(local_rope),
    )
    return out, lse


@triton.jit(do_not_specialize=["TOPK", "N", "CAPACITY", "WCAPACITY", "I_STRIDE"])
def _paged_rows(
    Indices,
    Length,
    CuQ,
    Used,
    Rows,
    Counts,
    Meta,
    TOPK,
    N,
    CAPACITY,
    WCAPACITY,
    I_STRIDE,
    INDEX_BLOCK: tl.constexpr,
    WINDOW: tl.constexpr,
    SHARED: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    sequence = _document_ids(CuQ, row, N, True)
    end = tl.load(CuQ + sequence + 1, mask=sequence < N, other=0)
    position = tl.load(Used + sequence, sequence < N, 0).to(tl.int64) - end + row
    active = (row < end) & (position >= 0)
    window_start = tl.maximum(position + 1 - WINDOW, 0)
    if SHARED:
        window_start -= window_start % INDEX_BLOCK
    window_end = tl.minimum(position + 1, WCAPACITY)
    window_end = tl.maximum(window_start, window_end)
    window_end = tl.where(active, window_end, window_start)
    limit = window_start if SHARED else CAPACITY
    n = TOPK if Length is None else tl.minimum(tl.maximum(tl.load(Length + row), 0), TOPK)
    n = tl.where(active, n, 0).to(tl.int64)
    count = 0
    for start in range(0, n * INDEX_BLOCK, 256):
        column = start + tl.arange(0, 256)
        block = tl.load(Indices + row * I_STRIDE + column // INDEX_BLOCK, column < n * INDEX_BLOCK, -1).to(tl.int64)
        entry = block * INDEX_BLOCK + column % INDEX_BLOCK
        valid = (column < n * INDEX_BLOCK) & (block >= 0) & (entry < limit)
        rank = tl.cumsum(valid.to(tl.int32)) - 1
        tl.store(Rows + row * TOPK * INDEX_BLOCK + count + rank, entry, valid)
        count += tl.sum(valid.to(tl.int32), 0)
    tl.store(Counts + row, count)
    tl.store(Meta + row * 3, sequence)
    tl.store(Meta + row * 3 + 1, window_start)
    tl.store(Meta + row * 3 + 2, window_end)


def paged_forward(
    query,
    kv,
    indices,
    cu_q,
    used,
    topk_length,
    window_kv,
    sink,
    index_block_size,
    window,
    scale,
    *,
    shared_window,
    return_lse,
):
    key, value, table = kv
    window_key, window_value, window_table = window_kv
    tokens, heads, _ = query.shape
    out = query.new_empty(tokens, heads, value.shape[-1])
    lse = query.new_empty((tokens, heads), dtype=torch.float32) if return_lse else None
    if tokens == 0 or used.numel() == 0:
        return out, lse
    capacity = table.shape[1] * key.shape[1]
    window_capacity = window_table.shape[1] * window_key.shape[1]
    expanded_width = indices.shape[1] * index_block_size
    # Repeated blocks count separately in the int32 per-query count, even for a small cache.
    if expanded_width >= 2**31:
        raise ValueError("batch-invariant paged decode: topk * index_block_size must fit in int32.")
    rows = torch.empty(
        (1, tokens, expanded_width),
        device=query.device,
        dtype=torch.int32 if capacity < 2**31 else torch.int64,
    )
    counts = torch.empty((tokens,), device=query.device, dtype=torch.int32)
    metadata = torch.empty((tokens, 3), device=query.device, dtype=torch.int64)
    _paged_rows[(tokens,)](
        indices,
        topk_length,
        cu_q,
        used,
        rows,
        counts,
        metadata,
        indices.shape[1],
        used.numel(),
        capacity,
        window_capacity,
        indices.stride(0),
        INDEX_BLOCK=index_block_size,
        WINDOW=window,
        SHARED=shared_window,
        num_warps=4,
    )
    _launch(
        query.permute(1, 0, 2).unsqueeze(0),
        key,
        value,
        window_key,
        window_value,
        rows,
        counts,
        sink,
        out.permute(1, 0, 2).unsqueeze(0),
        None if lse is None else lse.T.unsqueeze(0),
        kv_heads=key.shape[2],
        scale=scale,
        has_window=window > 0 or (shared_window and index_block_size > 1),
        table=table,
        window_table=window_table,
        metadata=metadata,
    )
    return out, lse
