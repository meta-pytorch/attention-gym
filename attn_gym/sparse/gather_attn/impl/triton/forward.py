"""Forward kernels and launcher for Triton gather attention."""

import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

from attn_gym._backends.triton.tune import TritonTuner, tuning_key
from attn_gym._backends.triton.utils import (
    can_use_tma,
    launch_addressed,
    offset_strides,
    ptr_offset,
)

from ..routing import require_grouped_schedule, uses_grouped_schedule
from .primitives import (
    DENSE_TILE_ROWS,
    TileConfig,
    can_use_shared_kv_schedule,
    causal_window_mask,
    dense_tile_rows,
    dense_tile_shape,
    head_block_heads,
    in_dense_tile,
    index_domains,
    load_bhsd,
    load_document_bounds,
    online_softmax_update,
    optional_strides,
    plan_dense_tiles,
    resolve_selected_rows,
    select_tiles,
    selection_bits,
    shared_forward_tiles,
    store_bhsd,
)

# Counts drop only the multiple-of-16 hint; == 1 folds the single-document search.


@triton.jit(do_not_specialize_on_alignment=["num_documents", "SPARSE_SEQ_LEN"])
def _gather_attn_fwd(
    query_ptr,
    sparse_kv_ptr,
    local_kv_ptr,
    kv_indices_ptr,
    cu_seqlens_ptr,
    cu_seqlens_k_ptr,
    attention_sink_ptr,
    output_ptr,
    lse_ptr,
    QUERY_STRIDES,
    SPARSE_KV_STRIDES,
    LOCAL_KV_STRIDES,
    KV_INDICES_STRIDES,
    num_documents,
    LSE_STRIDES,
    H: tl.constexpr,
    PER_KV_HEAD: tl.constexpr,
    S,
    D: tl.constexpr,
    SPARSE_SEQ_LEN,
    TOPK: tl.constexpr,
    WINDOW: tl.constexpr,
    SCALE: tl.constexpr,
    HAS_CU_SEQLENS: tl.constexpr,
    USE_INT64_OFFSETS: tl.constexpr,
    NUM_LOCAL_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Apply online softmax over selected sparse entries and the local window.

    Local KV is None when WINDOW is 0.
    """
    S = tl.cast(S, tl.int64 if USE_INT64_OFFSETS else tl.int32)
    SPARSE_SEQ_LEN = tl.cast(SPARSE_SEQ_LEN, tl.int64 if USE_INT64_OFFSETS else tl.int32)
    QUERY_STRIDES = offset_strides(QUERY_STRIDES, USE_INT64_OFFSETS)
    SPARSE_KV_STRIDES = offset_strides(SPARSE_KV_STRIDES, USE_INT64_OFFSETS)
    if WINDOW:
        LOCAL_KV_STRIDES = offset_strides(LOCAL_KV_STRIDES, USE_INT64_OFFSETS)
    KV_INDICES_STRIDES = offset_strides(KV_INDICES_STRIDES, USE_INT64_OFFSETS)
    LSE_STRIDES = offset_strides(LSE_STRIDES, USE_INT64_OFFSETS)

    query_block = tl.program_id(0)
    if USE_INT64_OFFSETS:
        query_block = query_block.to(tl.int64)
    batch_head = tl.program_id(1)
    head = batch_head % H
    batch = batch_head // H
    domain = batch_head if PER_KV_HEAD else batch

    offsets_m = query_block * BLOCK_M + tl.arange(0, BLOCK_M)
    offsets_d = tl.arange(0, BLOCK_D)
    query_mask = offsets_m < S
    dimension_mask = offsets_d < D

    query = load_bhsd(
        query_ptr,
        QUERY_STRIDES,
        batch,
        head,
        offsets_m,
        offsets_d,
        query_mask[:, None] & dimension_mask[None, :],
    )

    candidate_start = 0
    candidate_end = SPARSE_SEQ_LEN
    if HAS_CU_SEQLENS:
        query_start, query_end, candidate_start, candidate_end = load_document_bounds(
            cu_seqlens_ptr, cu_seqlens_k_ptr, offsets_m, num_documents, S, USE_INT64_OFFSETS
        )
        live_q = query_mask & (query_start < S)
        tile_min_start = tl.min(tl.where(live_q, query_start, S), axis=0)
        tile_max_start = tl.max(tl.where(live_q, query_start, 0), axis=0)
        tile_max_end = tl.max(tl.where(live_q, query_end, 0), axis=0)

    sink = tl.load(attention_sink_ptr + head).to(tl.float32)
    running_max = tl.full((BLOCK_M,), sink, tl.float32)
    if HAS_CU_SEQLENS:
        running_max = tl.where(query_start < S, running_max, -float("inf"))
    running_sum = tl.full((BLOCK_M,), 1.0, tl.float32)
    # FP64 values promote the weighted sum, and a runtime loop cannot change its type.
    accumulator = tl.zeros((BLOCK_M, BLOCK_D), tl.float64 if query.dtype == tl.float64 else tl.float32)

    # Each query has its own set of selected sparse entries.
    # Keep tl.range: unrolling makes compile time and code size grow with top-k.
    for selected_slot in tl.range(0, TOPK):
        selected_idx = tl.load(
            kv_indices_ptr
            + domain * KV_INDICES_STRIDES[0]
            + offsets_m * KV_INDICES_STRIDES[1]
            + selected_slot * KV_INDICES_STRIDES[2],
            mask=query_mask,
            other=0,
        )
        valid = query_mask & (selected_idx >= 0) & (selected_idx < candidate_end - candidate_start)
        # Mask local coordinates before adding the document base, including int64 sentinels.
        selected_idx = tl.where(valid, selected_idx, 0) + candidate_start
        sparse_value = load_bhsd(
            sparse_kv_ptr,
            SPARSE_KV_STRIDES,
            batch,
            head,
            selected_idx,
            offsets_d,
            valid[:, None] & dimension_mask[None, :],
        )
        # Promote before multiplying: tl.sum preserves floating-point input dtypes.
        logit = tl.sum(query.to(tl.float32) * sparse_value.to(tl.float32), axis=1) * SCALE
        logit = tl.where(valid, logit, -float("inf"))
        new_max = tl.maximum(running_max, logit)
        posinf_max = new_max == float("inf")
        safe_max = tl.where((new_max == -float("inf")) | posinf_max, 0.0, new_max)
        alpha = tl.where(posinf_max, 0.0, tl.exp(running_max - safe_max))
        probability = tl.where(posinf_max, 0.0, tl.exp(logit - safe_max))
        accumulator = accumulator * alpha[:, None] + probability[:, None] * sparse_value
        running_sum = tl.where(posinf_max, 1.0, running_sum * alpha + probability)
        running_max = new_max

    # The local window is processed in tensor-core-friendly tiles.
    first_local_position = query_block * BLOCK_M - WINDOW + 1
    offsets_n_base = tl.arange(0, BLOCK_N)
    for local_tile in tl.static_range(0, NUM_LOCAL_TILES):
        local_start = first_local_position + local_tile * BLOCK_N
        offsets_n = local_start + offsets_n_base
        local_mask = (offsets_n >= 0) & (offsets_n < S)
        if HAS_CU_SEQLENS:
            local_mask &= (offsets_n >= tile_min_start) & (offsets_n < tile_max_end)
        local_values = load_bhsd(
            local_kv_ptr,
            LOCAL_KV_STRIDES,
            batch,
            head,
            offsets_n,
            offsets_d,
            local_mask[:, None] & dimension_mask[None, :],
        )
        if HAS_CU_SEQLENS and tile_min_start < tile_max_start:
            # Tile straddles a document boundary: isolate each document so 0 * NaN never leaks across docs.
            cur_start = tile_min_start
            while cur_start <= tile_max_start:
                in_doc = live_q & (query_start == cur_start)
                cur_end = tl.max(tl.where(in_doc, query_end, 0), axis=0)
                doc_k_mask = local_mask & (offsets_n >= cur_start) & (offsets_n < cur_end)
                doc_vals = tl.where(doc_k_mask[:, None], local_values, 0.0)
                doc_logits = tl.dot(query, tl.trans(doc_vals), input_precision="tf32x3") * SCALE
                doc_valid = causal_window_mask(offsets_m, offsets_n, in_doc, doc_k_mask, WINDOW)
                doc_logits = tl.where(doc_valid, doc_logits, -float("inf"))
                new_acc, new_max, new_sum = online_softmax_update(
                    accumulator, running_max, running_sum, doc_logits, doc_vals
                )
                accumulator = tl.where(in_doc[:, None], new_acc, accumulator)
                running_max = tl.where(in_doc, new_max, running_max)
                running_sum = tl.where(in_doc, new_sum, running_sum)
                cur_start = tl.min(tl.where(live_q & (query_start > cur_start), query_start, S + 1), axis=0)
        else:
            logits = tl.dot(query, tl.trans(local_values), input_precision="tf32x3") * SCALE
            valid = causal_window_mask(offsets_m, offsets_n, query_mask, local_mask, WINDOW)
            if HAS_CU_SEQLENS:
                valid &= offsets_n[None, :] >= query_start[:, None]
            logits = tl.where(valid, logits, -float("inf"))
            accumulator, running_max, running_sum = online_softmax_update(
                accumulator, running_max, running_sum, logits, local_values
            )

    output = accumulator / tl.where(running_sum > 0, running_sum, 1.0)[:, None]
    store_bhsd(
        output_ptr,
        output,
        QUERY_STRIDES,
        batch,
        head,
        offsets_m,
        offsets_d,
        query_mask[:, None] & dimension_mask[None, :],
    )
    tl.store(
        lse_ptr + batch * LSE_STRIDES[0] + head * LSE_STRIDES[1] + offsets_m * LSE_STRIDES[2],
        running_max + tl.log(running_sum),
        mask=query_mask,
    )


@triton.jit
def _resolved_sparse_tile(
    query,
    sparse_kv_ptr,
    sparse_v_ptr,
    selected_rows_ptr,
    remaining,
    batch,
    kv_head,
    offsets_k,
    offsets_d,
    dimension_mask,
    head_mask,
    accumulator,
    running_max,
    running_sum,
    SPARSE_KV_STRIDES,
    SPARSE_V_STRIDES,
    V_IS_K: tl.constexpr,
    SCALE: tl.constexpr,
    MASKED: tl.constexpr,
):
    """Merge one tile of compacted selections; only the last, partial tile is MASKED."""
    if MASKED:
        selected_valid = offsets_k < remaining
        selected_idx = tl.load(selected_rows_ptr + offsets_k, mask=selected_valid, other=0)
        selected_mask = selected_valid[:, None] & dimension_mask[None, :]
    else:
        selected_idx = tl.load(selected_rows_ptr + offsets_k)
        selected_mask = dimension_mask[None, :]
    sparse_values = tl.load(
        sparse_kv_ptr + ptr_offset((batch, kv_head, selected_idx[:, None], offsets_d[None, :]), SPARSE_KV_STRIDES),
        mask=selected_mask,
        other=0.0,
    )
    if V_IS_K:
        sparse_v = sparse_values
    else:
        sparse_v = tl.load(
            sparse_v_ptr + ptr_offset((batch, kv_head, selected_idx[:, None], offsets_d[None, :]), SPARSE_V_STRIDES),
            mask=selected_mask,
            other=0.0,
        )
    logits = tl.dot(query, tl.trans(sparse_values), input_precision="tf32x3") * SCALE
    if MASKED:
        logits = tl.where(head_mask[:, None] & selected_valid[None, :], logits, -float("inf"))
    else:
        logits = tl.where(head_mask[:, None], logits, -float("inf"))
    return online_softmax_update(accumulator, running_max, running_sum, logits, sparse_v)


@triton.jit(do_not_specialize_on_alignment=["num_documents", "SPARSE_SEQ_LEN"])
def _gather_attn_fwd_shared(
    query_ptr,
    sparse_kv_ptr,
    local_kv_ptr,
    sparse_v_ptr,
    local_v_ptr,
    query_rope_ptr,
    sparse_rope_ptr,
    local_rope_ptr,
    kv_indices_ptr,
    selected_counts_ptr,
    cu_seqlens_ptr,
    cu_seqlens_k_ptr,
    attention_sink_ptr,
    output_ptr,
    lse_ptr,
    QUERY_STRIDES,
    SPARSE_KV_STRIDES,
    LOCAL_KV_STRIDES,
    SPARSE_V_STRIDES,
    LOCAL_V_STRIDES,
    QUERY_ROPE_STRIDES,
    SPARSE_ROPE_STRIDES,
    LOCAL_ROPE_STRIDES,
    KV_INDICES_STRIDES,
    num_documents,
    LSE_STRIDES,
    H: tl.constexpr,
    KV_HEADS: tl.constexpr,
    V_IS_K: tl.constexpr,
    S,
    D: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    SPARSE_SEQ_LEN,
    TOPK: tl.constexpr,
    WINDOW: tl.constexpr,
    SCALE: tl.constexpr,
    HAS_CU_SEQLENS: tl.constexpr,
    USE_INT64_OFFSETS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    SPARSE_STAGES: tl.constexpr,
    RESOLVED_INDICES: tl.constexpr,
    tile_spans_ptr=None,
    DENSE_TILE_QUERIES: tl.constexpr = 0,
    PER_KV_HEAD: tl.constexpr = False,
):
    """Process one sequence position across the query heads that share one KV head.

    With KV_HEADS == 1 every query head reads KV head 0. Otherwise the head-block grid axis
    enumerates (KV head, block of its H // KV_HEADS query heads), so each gathered K/V row is
    loaded once per group. V_IS_K reuses each key tile as its value tile; otherwise D is the
    width of both the key and the separate value tiles. With RESOLVED_INDICES,
    ``kv_indices_ptr`` and ``selected_counts_ptr`` hold ``resolve_selected_rows`` output
    (compacted global pool rows and their counts) instead of document-local indices, so only
    the last selection tile needs masks. Raw indices are read only by the shared-KV schedule:
    one KV head that is also the values. DENSE_TILE_QUERIES skips the queries
    ``_gather_attn_fwd_dense`` already wrote.

    With ROPE_DIM (shared-KV schedule only), separate key-only query and KV tensors add a
    second logit dot; they never reach the output. Local tensors are None when WINDOW is 0.
    """
    tl.static_assert(RESOLVED_INDICES or (KV_HEADS == 1 and V_IS_K))
    tl.static_assert(not (RESOLVED_INDICES and ROPE_DIM))
    S = tl.cast(S, tl.int64 if USE_INT64_OFFSETS else tl.int32)
    SPARSE_SEQ_LEN = tl.cast(SPARSE_SEQ_LEN, tl.int64 if USE_INT64_OFFSETS else tl.int32)
    QUERY_STRIDES = offset_strides(QUERY_STRIDES, USE_INT64_OFFSETS)
    SPARSE_KV_STRIDES = offset_strides(SPARSE_KV_STRIDES, USE_INT64_OFFSETS)
    KV_INDICES_STRIDES = offset_strides(KV_INDICES_STRIDES, USE_INT64_OFFSETS)
    LSE_STRIDES = offset_strides(LSE_STRIDES, USE_INT64_OFFSETS)
    if not V_IS_K:
        SPARSE_V_STRIDES = offset_strides(SPARSE_V_STRIDES, USE_INT64_OFFSETS)
    if WINDOW:
        LOCAL_KV_STRIDES = offset_strides(LOCAL_KV_STRIDES, USE_INT64_OFFSETS)
        if not V_IS_K:
            LOCAL_V_STRIDES = offset_strides(LOCAL_V_STRIDES, USE_INT64_OFFSETS)
    if ROPE_DIM:
        QUERY_ROPE_STRIDES = offset_strides(QUERY_ROPE_STRIDES, USE_INT64_OFFSETS)
        SPARSE_ROPE_STRIDES = offset_strides(SPARSE_ROPE_STRIDES, USE_INT64_OFFSETS)
        if WINDOW:
            LOCAL_ROPE_STRIDES = offset_strides(LOCAL_ROPE_STRIDES, USE_INT64_OFFSETS)

    sequence = tl.program_id(0)
    if USE_INT64_OFFSETS:
        sequence = sequence.to(tl.int64)
    batch = tl.program_id(1)
    head_block = tl.program_id(2).to(S.dtype)
    domain, kv_head, offsets_h, head_mask = head_block_heads(batch, head_block, H, KV_HEADS, BLOCK_H, PER_KV_HEAD)
    if in_dense_tile(tile_spans_ptr, domain, sequence, S, DENSE_TILE_QUERIES):
        return

    offsets_d = tl.arange(0, BLOCK_D)
    dimension_mask = offsets_d < D

    query = tl.load(
        query_ptr
        + ptr_offset(
            (batch, offsets_h[:, None], sequence, offsets_d[None, :]),
            QUERY_STRIDES,
        ),
        mask=head_mask[:, None] & dimension_mask[None, :],
        other=0.0,
    )
    if ROPE_DIM:
        offsets_rope = tl.arange(0, ROPE_DIM)
        query_rope = tl.load(
            query_rope_ptr
            + ptr_offset(
                (batch, offsets_h[:, None], sequence, offsets_rope[None, :]),
                QUERY_ROPE_STRIDES,
            ),
            mask=head_mask[:, None],
            other=0.0,
        )
    sink = tl.load(attention_sink_ptr + offsets_h, mask=head_mask, other=0.0).to(tl.float32)
    running_max = sink
    running_sum = tl.full((BLOCK_H,), 1.0, tl.float32)
    accumulator = tl.zeros((BLOCK_H, BLOCK_D), tl.float32)

    candidate_start = 0
    candidate_end = SPARSE_SEQ_LEN
    if HAS_CU_SEQLENS:
        query_start, _, candidate_start, candidate_end = load_document_bounds(
            cu_seqlens_ptr, cu_seqlens_k_ptr, sequence, num_documents, S, USE_INT64_OFFSETS
        )
        running_max = tl.where(query_start < S, running_max, -float("inf"))

    if TOPK and RESOLVED_INDICES:
        offsets_k = tl.arange(0, BLOCK_K)
        selected_rows_ptr = kv_indices_ptr + ptr_offset((domain, sequence, 0), KV_INDICES_STRIDES)
        selected_count = tl.load(selected_counts_ptr + domain * S + sequence).to(S.dtype)
        full_end = selected_count // BLOCK_K * BLOCK_K
        for selected_start in tl.range(0, full_end, BLOCK_K, num_stages=SPARSE_STAGES):
            accumulator, running_max, running_sum = _resolved_sparse_tile(
                query,
                sparse_kv_ptr,
                sparse_v_ptr,
                selected_rows_ptr + selected_start,
                selected_count - selected_start,
                batch,
                kv_head,
                offsets_k,
                offsets_d,
                dimension_mask,
                head_mask,
                accumulator,
                running_max,
                running_sum,
                SPARSE_KV_STRIDES,
                SPARSE_V_STRIDES,
                V_IS_K,
                SCALE,
                False,
            )
        if full_end < selected_count:
            accumulator, running_max, running_sum = _resolved_sparse_tile(
                query,
                sparse_kv_ptr,
                sparse_v_ptr,
                selected_rows_ptr + full_end,
                selected_count - full_end,
                batch,
                kv_head,
                offsets_k,
                offsets_d,
                dimension_mask,
                head_mask,
                accumulator,
                running_max,
                running_sum,
                SPARSE_KV_STRIDES,
                SPARSE_V_STRIDES,
                V_IS_K,
                SCALE,
                True,
            )
    elif TOPK:
        # Keep on-chip storage bounded when the selected set contains hundreds of entries.
        offsets_k = tl.arange(0, BLOCK_K)
        for selected_start in tl.range(0, tl.cast(TOPK, S.dtype), BLOCK_K, num_stages=SPARSE_STAGES):
            selected_offsets = selected_start + offsets_k
            selected_idx = tl.load(
                kv_indices_ptr + ptr_offset((batch, sequence, selected_offsets), KV_INDICES_STRIDES),
                mask=selected_offsets < TOPK,
                other=-1,
            )
            selected_valid = (
                (selected_offsets < TOPK) & (selected_idx >= 0) & (selected_idx < candidate_end - candidate_start)
            )
            selected_idx = tl.where(selected_valid, selected_idx, 0) + candidate_start
            # Only the shared-KV schedule reads raw indices: one KV head that is also V.
            sparse_values = tl.load(
                sparse_kv_ptr
                + ptr_offset(
                    (batch, 0, selected_idx[:, None], offsets_d[None, :]),
                    SPARSE_KV_STRIDES,
                ),
                mask=selected_valid[:, None] & dimension_mask[None, :],
                other=0.0,
            )
            logits = tl.dot(query, tl.trans(sparse_values), input_precision="tf32x3")
            if ROPE_DIM:
                sparse_rope = tl.load(
                    sparse_rope_ptr
                    + ptr_offset(
                        (batch, 0, selected_idx[:, None], offsets_rope[None, :]),
                        SPARSE_ROPE_STRIDES,
                    ),
                    mask=selected_valid[:, None],
                    other=0.0,
                )
                logits = tl.dot(query_rope, tl.trans(sparse_rope), acc=logits, input_precision="tf32x3")
            logits *= SCALE
            logits = tl.where(head_mask[:, None] & selected_valid[None, :], logits, -float("inf"))
            accumulator, running_max, running_sum = online_softmax_update(
                accumulator, running_max, running_sum, logits, sparse_values
            )

    if WINDOW:
        offsets_n_base = tl.arange(0, BLOCK_N)
        first_local_position = sequence - WINDOW + 1
        for local_start in tl.range(0, WINDOW, BLOCK_N, num_stages=2):
            offsets_n = first_local_position + local_start + offsets_n_base
            local_valid = (offsets_n >= 0) & (offsets_n <= sequence) & (offsets_n < S)
            if HAS_CU_SEQLENS:
                local_valid &= offsets_n >= query_start
            local_mask = local_valid[:, None] & dimension_mask[None, :]
            local_values = tl.load(
                local_kv_ptr
                + ptr_offset(
                    (batch, kv_head, offsets_n[:, None], offsets_d[None, :]),
                    LOCAL_KV_STRIDES,
                ),
                mask=local_mask,
                other=0.0,
            )
            if V_IS_K:
                local_v = local_values
            else:
                local_v = tl.load(
                    local_v_ptr
                    + ptr_offset(
                        (batch, kv_head, offsets_n[:, None], offsets_d[None, :]),
                        LOCAL_V_STRIDES,
                    ),
                    mask=local_mask,
                    other=0.0,
                )
            logits = tl.dot(query, tl.trans(local_values), input_precision="tf32x3")
            if ROPE_DIM:
                local_rope = tl.load(
                    local_rope_ptr
                    + ptr_offset(
                        (batch, 0, offsets_n[:, None], offsets_rope[None, :]),
                        LOCAL_ROPE_STRIDES,
                    ),
                    mask=local_valid[:, None],
                    other=0.0,
                )
                logits = tl.dot(query_rope, tl.trans(local_rope), acc=logits, input_precision="tf32x3")
            logits *= SCALE
            logits = tl.where(head_mask[:, None] & local_valid[None, :], logits, -float("inf"))
            accumulator, running_max, running_sum = online_softmax_update(
                accumulator, running_max, running_sum, logits, local_v
            )

    tl.store(
        output_ptr
        + ptr_offset(
            (batch, offsets_h[:, None], sequence, offsets_d[None, :]),
            QUERY_STRIDES,
        ),
        accumulator / tl.where(running_sum > 0, running_sum, 1.0)[:, None],
        mask=head_mask[:, None] & dimension_mask[None, :],
    )
    tl.store(
        lse_ptr + ptr_offset((batch, offsets_h, sequence), LSE_STRIDES),
        running_max + tl.log(running_sum),
        mask=head_mask,
    )


@triton.jit(do_not_specialize=["LSE_BATCH_STRIDE", "LSE_HEAD_STRIDE", "num_documents", "num_tiles", "S"])
def _gather_attn_fwd_dense(
    query_ptr,
    sparse_kv_ptr,
    sparse_v_ptr,
    masks_ptr,
    tile_spans_ptr,
    cu_seqlens_ptr,
    cu_seqlens_k_ptr,
    attention_sink_ptr,
    output_ptr,
    lse_ptr,
    QUERY_STRIDES,
    SPARSE_KV_STRIDES,
    SPARSE_V_STRIDES,
    LSE_BATCH_STRIDE,
    LSE_HEAD_STRIDE,
    LSE_STRIDES,
    num_documents,
    num_tiles,
    H: tl.constexpr,
    KV_HEADS: tl.constexpr,
    V_IS_K: tl.constexpr,
    S,
    D: tl.constexpr,
    MASK_WORDS: tl.constexpr,
    SCALE: tl.constexpr,
    HAS_CU_SEQLENS: tl.constexpr,
    USE_INT64_OFFSETS: tl.constexpr,
    TILE_QUERIES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Walk every key in a dense tile's selection span, masked by each query's bitmap.

    Rows are the (query, head) pairs of TILE_QUERIES consecutive queries and the query heads
    sharing one KV head, so contiguous K/V tiles feed full tensor-core tiles instead of one
    query's gathered rows. Tiles ``plan_dense_tiles`` left to the gather kernel exit at once.
    """
    S = tl.cast(S, tl.int64 if USE_INT64_OFFSETS else tl.int32)
    QUERY_STRIDES = offset_strides(QUERY_STRIDES, USE_INT64_OFFSETS)
    SPARSE_KV_STRIDES = offset_strides(SPARSE_KV_STRIDES, USE_INT64_OFFSETS)
    if not V_IS_K:
        SPARSE_V_STRIDES = offset_strides(SPARSE_V_STRIDES, USE_INT64_OFFSETS)
    LSE_STRIDES = offset_strides((LSE_BATCH_STRIDE, LSE_HEAD_STRIDE, LSE_STRIDES[0]), USE_INT64_OFFSETS)

    tile = tl.program_id(0).to(S.dtype)
    batch = tl.program_id(1)
    kv_head = tl.program_id(2).to(S.dtype)
    tile_row = batch.to(tl.int64) * num_tiles + tile
    span_hi = tl.load(tile_spans_ptr + tile_row * 2 + 1)
    if span_hi < 0:
        return
    span_lo = tl.load(tile_spans_ptr + tile_row * 2).to(S.dtype)

    positions, heads, row_mask = dense_tile_rows(
        tile, kv_head, 0, S, H // KV_HEADS, TILE_QUERIES, BLOCK_M, USE_INT64_OFFSETS
    )
    offsets_d = tl.arange(0, BLOCK_D)
    dimension_mask = offsets_d < D
    query = tl.load(
        query_ptr + ptr_offset((batch, heads[:, None], positions[:, None], offsets_d[None, :]), QUERY_STRIDES),
        mask=row_mask[:, None] & dimension_mask[None, :],
        other=0.0,
    )
    candidate_start = 0
    if HAS_CU_SEQLENS:
        _, _, candidate_start, _ = load_document_bounds(
            cu_seqlens_ptr,
            cu_seqlens_k_ptr,
            tile * TILE_QUERIES,
            num_documents,
            S,
            USE_INT64_OFFSETS,
        )

    # Base-2 online softmax: the running max and logits carry a factor of log2(e).
    LOG2E: tl.constexpr = 1.4426950408889634
    sink = tl.load(attention_sink_ptr + heads, mask=row_mask, other=0.0).to(tl.float32)
    running_max = sink * LOG2E
    running_sum = tl.full((BLOCK_M,), 1.0, tl.float32)
    accumulator = tl.zeros((BLOCK_M, BLOCK_D), tl.float32)
    mask_rows = masks_ptr + (batch.to(tl.int64) * S + positions) * MASK_WORDS
    offsets_n = tl.arange(0, BLOCK_N)
    for start in tl.range(span_lo // BLOCK_N * BLOCK_N, span_hi + 1, BLOCK_N):
        local = start + offsets_n
        key_mask = (local <= span_hi)[:, None] & dimension_mask[None, :]
        keys = tl.load(
            sparse_kv_ptr
            + ptr_offset(
                (batch, kv_head, (candidate_start + local)[:, None], offsets_d[None, :]),
                SPARSE_KV_STRIDES,
            ),
            mask=key_mask,
            other=0.0,
        )
        if V_IS_K:
            values = keys
        else:
            values = tl.load(
                sparse_v_ptr
                + ptr_offset(
                    (batch, kv_head, (candidate_start + local)[:, None], offsets_d[None, :]),
                    SPARSE_V_STRIDES,
                ),
                mask=key_mask,
                other=0.0,
            )
        selected = selection_bits(mask_rows, row_mask, start, MASK_WORDS, BLOCK_M, BLOCK_N)
        logits = tl.dot(query, tl.trans(keys)) * (SCALE * LOG2E)
        logits = tl.where(selected, logits, -float("inf"))
        new_max = tl.maximum(running_max, tl.max(logits, axis=1))
        safe_max = tl.where(new_max == -float("inf"), 0.0, new_max)
        alpha = tl.math.exp2(running_max - safe_max)
        probabilities = tl.math.exp2(logits - safe_max[:, None])
        accumulator = tl.dot(probabilities.to(values.dtype), values, accumulator * alpha[:, None])
        running_sum = running_sum * alpha + tl.sum(probabilities, axis=1)
        running_max = new_max

    tl.store(
        output_ptr + ptr_offset((batch, heads[:, None], positions[:, None], offsets_d[None, :]), QUERY_STRIDES),
        accumulator / tl.where(running_sum > 0, running_sum, 1.0)[:, None],
        mask=row_mask[:, None] & dimension_mask[None, :],
    )
    tl.store(
        lse_ptr + ptr_offset((batch, heads, positions), LSE_STRIDES),
        (running_max + tl.math.log2(running_sum)) / LOG2E,
        mask=row_mask,
    )


@triton.jit(do_not_specialize_on_alignment=["num_documents", "SPARSE_SEQ_LEN"])
def _gather_attn_fwd_tma(
    query_desc,
    sparse_kv_ptr,
    local_desc,
    kv_indices_ptr,
    cu_seqlens_ptr,
    cu_seqlens_k_ptr,
    attention_sink_ptr,
    output_desc,
    lse_ptr,
    SPARSE_KV_STRIDES,
    KV_INDICES_STRIDES,
    num_documents,
    LSE_STRIDES,
    H: tl.constexpr,
    PER_KV_HEAD: tl.constexpr,
    S,
    D: tl.constexpr,
    SPARSE_SEQ_LEN,
    TOPK: tl.constexpr,
    WINDOW: tl.constexpr,
    SCALE: tl.constexpr,
    HAS_CU_SEQLENS: tl.constexpr,
    USE_INT64_OFFSETS: tl.constexpr,
    NUM_LOCAL_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """TMA forward using host-created descriptors for dense tiles."""
    S = tl.cast(S, tl.int64 if USE_INT64_OFFSETS else tl.int32)
    SPARSE_SEQ_LEN = tl.cast(SPARSE_SEQ_LEN, tl.int64 if USE_INT64_OFFSETS else tl.int32)
    SPARSE_KV_STRIDES = offset_strides(SPARSE_KV_STRIDES, USE_INT64_OFFSETS)
    KV_INDICES_STRIDES = offset_strides(KV_INDICES_STRIDES, USE_INT64_OFFSETS)
    LSE_STRIDES = offset_strides(LSE_STRIDES, USE_INT64_OFFSETS)

    query_block = tl.program_id(0)
    if USE_INT64_OFFSETS:
        query_block = query_block.to(tl.int64)
    batch_head = tl.program_id(1)
    head = batch_head % H
    batch = batch_head // H
    domain = batch_head if PER_KV_HEAD else batch

    offsets_m = query_block * BLOCK_M + tl.arange(0, BLOCK_M)
    offsets_d = tl.arange(0, BLOCK_D)
    query_mask = offsets_m < S
    dimension_mask = offsets_d < D
    query = tl.reshape(
        # TMA coordinates are int32 even when descriptor byte strides need int64.
        query_desc.load([batch, head, (query_block * BLOCK_M).to(tl.int32), 0]),
        (BLOCK_M, BLOCK_D),
    )

    candidate_start = 0
    candidate_end = SPARSE_SEQ_LEN
    if HAS_CU_SEQLENS:
        query_start, query_end, candidate_start, candidate_end = load_document_bounds(
            cu_seqlens_ptr, cu_seqlens_k_ptr, offsets_m, num_documents, S, USE_INT64_OFFSETS
        )
        live_q = query_mask & (query_start < S)
        tile_min_start = tl.min(tl.where(live_q, query_start, S), axis=0)
        tile_max_start = tl.max(tl.where(live_q, query_start, 0), axis=0)
        tile_max_end = tl.max(tl.where(live_q, query_end, 0), axis=0)

    sink = tl.load(attention_sink_ptr + head).to(tl.float32)
    running_max = tl.full((BLOCK_M,), sink, tl.float32)
    if HAS_CU_SEQLENS:
        running_max = tl.where(query_start < S, running_max, -float("inf"))
    running_sum = tl.full((BLOCK_M,), 1.0, tl.float32)
    # FP64 values promote the weighted sum, and a runtime loop cannot change its type.
    accumulator = tl.zeros((BLOCK_M, BLOCK_D), tl.float64 if query.dtype == tl.float64 else tl.float32)

    for selected_slot in tl.range(0, TOPK):
        selected_idx = tl.load(
            kv_indices_ptr
            + domain * KV_INDICES_STRIDES[0]
            + offsets_m * KV_INDICES_STRIDES[1]
            + selected_slot * KV_INDICES_STRIDES[2],
            mask=query_mask,
            other=0,
        )
        valid = query_mask & (selected_idx >= 0) & (selected_idx < candidate_end - candidate_start)
        # Mask local coordinates before adding the document base, including int64 sentinels.
        selected_idx = tl.where(valid, selected_idx, 0) + candidate_start
        sparse_value = load_bhsd(
            sparse_kv_ptr,
            SPARSE_KV_STRIDES,
            batch,
            head,
            selected_idx,
            offsets_d,
            valid[:, None] & dimension_mask[None, :],
        )
        logit = tl.sum(query.to(tl.float32) * sparse_value.to(tl.float32), axis=1) * SCALE
        logit = tl.where(valid, logit, -float("inf"))
        new_max = tl.maximum(running_max, logit)
        posinf_max = new_max == float("inf")
        safe_max = tl.where((new_max == -float("inf")) | posinf_max, 0.0, new_max)
        alpha = tl.where(posinf_max, 0.0, tl.exp(running_max - safe_max))
        probability = tl.where(posinf_max, 0.0, tl.exp(logit - safe_max))
        accumulator = accumulator * alpha[:, None] + probability[:, None] * sparse_value
        running_sum = tl.where(posinf_max, 1.0, running_sum * alpha + probability)
        running_max = new_max

    first_local_position = query_block * BLOCK_M - WINDOW + 1
    offsets_n_base = tl.arange(0, BLOCK_N)
    for local_tile in tl.static_range(0, NUM_LOCAL_TILES):
        local_start = first_local_position + local_tile * BLOCK_N
        offsets_n = local_start + offsets_n_base
        local_mask = (offsets_n >= 0) & (offsets_n < S)
        local_values = tl.reshape(
            local_desc.load([batch, head, local_start.to(tl.int32), 0]),
            (BLOCK_N, BLOCK_D),
        )
        if HAS_CU_SEQLENS:
            # TMA clips to capacity, not live doc bounds. Zero times NaN would poison PV.
            local_mask &= (offsets_n >= tile_min_start) & (offsets_n < tile_max_end)
            local_values = tl.where(local_mask[:, None], local_values, 0.0)
        if HAS_CU_SEQLENS and tile_min_start < tile_max_start:
            cur_start = tile_min_start
            while cur_start <= tile_max_start:
                in_doc = live_q & (query_start == cur_start)
                cur_end = tl.max(tl.where(in_doc, query_end, 0), axis=0)
                doc_k_mask = local_mask & (offsets_n >= cur_start) & (offsets_n < cur_end)
                doc_vals = tl.where(doc_k_mask[:, None], local_values, 0.0)
                doc_logits = tl.dot(query, tl.trans(doc_vals), input_precision="tf32x3") * SCALE
                doc_valid = causal_window_mask(offsets_m, offsets_n, in_doc, doc_k_mask, WINDOW)
                doc_logits = tl.where(doc_valid, doc_logits, -float("inf"))
                new_acc, new_max, new_sum = online_softmax_update(
                    accumulator, running_max, running_sum, doc_logits, doc_vals
                )
                accumulator = tl.where(in_doc[:, None], new_acc, accumulator)
                running_max = tl.where(in_doc, new_max, running_max)
                running_sum = tl.where(in_doc, new_sum, running_sum)
                cur_start = tl.min(tl.where(live_q & (query_start > cur_start), query_start, S + 1), axis=0)
        else:
            logits = tl.dot(query, tl.trans(local_values), input_precision="tf32x3") * SCALE
            valid = causal_window_mask(offsets_m, offsets_n, query_mask, local_mask, WINDOW)
            if HAS_CU_SEQLENS:
                valid &= offsets_n[None, :] >= query_start[:, None]
            logits = tl.where(valid, logits, -float("inf"))
            accumulator, running_max, running_sum = online_softmax_update(
                accumulator, running_max, running_sum, logits, local_values
            )

    output_desc.store(
        [batch, head, (query_block * BLOCK_M).to(tl.int32), 0],
        tl.reshape(
            accumulator / tl.where(running_sum > 0, running_sum, 1.0)[:, None],
            (1, 1, BLOCK_M, BLOCK_D),
        ),
    )
    tl.store(
        lse_ptr + batch * LSE_STRIDES[0] + head * LSE_STRIDES[1] + offsets_m * LSE_STRIDES[2],
        running_max + tl.log(running_sum),
        mask=query_mask,
    )


def prune_shared_forward_configs(configs, args):
    """Limit local tiles to those that fit the device's shared memory.

    D <= 128 with a 64-key device tile tunes 64-, 128-, and 256-key local tiles; every other
    case uses only the device's key tile.
    """
    _, key_rows = shared_forward_tiles(args["query_ptr"], args["ROPE_DIM"])
    if key_rows == 64 and args["D"] <= 128:
        return [config for config in configs if config.kwargs["BLOCK_N"] >= 64]
    return [config for config in configs if config.kwargs["BLOCK_N"] == key_rows]


_shared_forward_arguments_key = tuning_key("query_ptr", "H", "D", "ROPE_DIM", "TOPK", "WINDOW", "HAS_CU_SEQLENS")


def shared_forward_key(args):
    """Include the device's key tile because it determines pruning."""
    _, key_rows = shared_forward_tiles(args["query_ptr"], args["ROPE_DIM"])
    return (*_shared_forward_arguments_key(args), key_rows)


_FWD_SHARED = TritonTuner(
    _gather_attn_fwd_shared,
    [
        triton.Config({"BLOCK_N": block_n}, num_warps=num_warps, num_stages=1)
        for block_n in (64, 128, 256, 32, 16)
        for num_warps in (4, 8)
    ],
    key=shared_forward_key,
    prune=prune_shared_forward_configs,
)
_FWD_TMA = TritonTuner(
    _gather_attn_fwd_tma,
    [triton.Config({}, num_warps=num_warps, num_stages=num_stages) for num_warps in (4, 8) for num_stages in (1, 3)],
    # The fixed tile changes the winner, so it is part of the key.
    key=tuning_key("query_desc", "H", "D", "TOPK", "WINDOW", "HAS_CU_SEQLENS", "BLOCK_M", "BLOCK_N"),
)

ROPE_REQUIREMENTS = (
    "Triton gather_attn supports key-only RoPE tensors only on the shared-KV schedule: "
    "Ampere or newer, BF16, shared KV, 1-128 heads, latent width <= 128 or 512, RoPE width "
    "16, 32, 64, or 128, with sparse RoPE (and local RoPE under a window) broadcast across heads."
)

# Preferred first; later entries fit smaller shared memory (e.g. SM86 at D=256). On Blackwell,
# FP32 D=256 skips the 64x64 tile: it fits shared memory but needs 576 tensor-memory columns.
# FP32 heads padded to 512 need the 16x16 fallback on 99 KiB devices.
GENERIC_FORWARD_TILES = (
    TileConfig(64, 128, 8, 3, shared_rows=256, tmem_cols=512),
    TileConfig(64, 64, 8, 3, shared_rows=192, tmem_cols=576),
    TileConfig(32, 32, 4, 1, shared_rows=96),
    TileConfig(16, 16, 4, 1),
)


def prune_grouped_forward_configs(configs, args):
    """Bound the selection tile by the top-k and the local tile by the head dimension."""
    max_block_k = max(32, triton.next_power_of_2(args["TOPK"]))
    max_block_n = 64 if args["D"] > 128 or args["WINDOW"] == 0 else 256
    return [
        config
        for config in configs
        if config.kwargs["BLOCK_K"] <= max_block_k and config.kwargs["BLOCK_N"] <= max_block_n
    ]


# The grouped schedule also tunes the selection tile and its software-pipelining depth.
_FWD_GROUPED = TritonTuner(
    _gather_attn_fwd_shared,
    [
        triton.Config(
            {"BLOCK_K": block_k, "BLOCK_N": block_n, "SPARSE_STAGES": stages},
            num_warps=num_warps,
            num_stages=1,
            maxnreg=maxnreg,
        )
        for block_k, stages in ((64, 3), (64, 2), (32, 3), (32, 2))
        for block_n in (64, 128, 256)
        # Capping registers can fit a third 4-warp CTA per SM, worth a few spills.
        for num_warps, maxnreg in ((4, None), (4, 168), (8, None))
    ],
    key=tuning_key("query_ptr", "H", "KV_HEADS", "V_IS_K", "D", "TOPK", "WINDOW", "HAS_CU_SEQLENS"),
    prune=prune_grouped_forward_configs,
)
_FWD_DENSE = TritonTuner(
    _gather_attn_fwd_dense,
    [
        triton.Config({"BLOCK_N": block_n}, num_warps=8, num_stages=num_stages)
        for block_n in (64, 32)
        for num_stages in (2, 1)
    ],
    key=tuning_key("query_ptr", "H", "KV_HEADS", "V_IS_K", "D", "TILE_QUERIES", "HAS_CU_SEQLENS"),
)


def forward_schedule(
    query: torch.Tensor,
    sparse_kv: torch.Tensor,
    local_kv: torch.Tensor | None,
    sparse_v: torch.Tensor | None,
    local_v: torch.Tensor | None,
    *,
    kv_heads: int,
    per_kv_head: bool,
    sliding_window_size: int,
    query_rope: torch.Tensor | None = None,
    sparse_rope: torch.Tensor | None = None,
    local_rope: torch.Tensor | None = None,
) -> str:
    """Name the forward kernel for these inputs: grouped, shared, tma, or generic.

    Separate values and 1 < kv_heads < heads run only on the grouped schedule; inputs it
    cannot run raise rather than fall back to a schedule that would ignore them. The shared
    kernel needs a single selection list even when expanded MHA shares physical KV storage.
    """
    if uses_grouped_schedule(query.shape[1], kv_heads, sparse_v is not None):
        kv_tensors = [sparse_kv, local_kv, sparse_v, local_v]
        require_grouped_schedule(
            query,
            [tensor for tensor in kv_tensors if tensor is not None],
            sliding_window_size=sliding_window_size,
        )
        return "grouped"
    if not per_kv_head and can_use_shared_kv_schedule(
        query, sparse_kv, local_kv, sliding_window_size, query_rope, sparse_rope, local_rope
    ):
        return "shared"
    if can_use_tma(query) and (local_kv is None or can_use_tma(local_kv)):
        return "tma"
    return "generic"


def _launch_grouped_forward(
    query: torch.Tensor,
    sparse_kv: torch.Tensor,
    local_kv: torch.Tensor | None,
    kv_indices: torch.Tensor,
    attention_sink: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_k: torch.Tensor | None,
    sliding_window_size: int,
    scale: float,
    *,
    kv_heads: int,
    sparse_v: torch.Tensor | None,
    local_v: torch.Tensor | None,
    autotune: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Forward for separate values or grouped KV heads (see ``forward_schedule``).

    Selections are first resolved to compacted global rows. Dense tiles (see
    ``plan_dense_tiles``) walk their span in ``_gather_attn_fwd_dense``; the grouped gather
    kernel skips their queries and runs the rest. Local tensors are None without a window.
    """
    batch, heads, seq_len, head_dim = query.shape
    topk = kv_indices.shape[-1]
    sparse_seq_len = sparse_kv.shape[2]
    block_d = max(16, triton.next_power_of_2(head_dim))
    output = torch.empty(query.shape, dtype=query.dtype, device=query.device)
    lse = torch.empty((batch, heads, seq_len), dtype=torch.float32, device=query.device)
    has_cu_seqlens = cu_seqlens is not None
    num_documents = cu_seqlens.numel() - 1 if has_cu_seqlens else 0
    group = heads // kv_heads
    # tl.dot needs at least 16 rows; partial head tiles are masked. The D cap matches the
    # shared schedule's head tile for wide heads.
    block_h = max(16, min(32 if head_dim > 128 else 128, triton.next_power_of_2(group)))
    v_is_k = sparse_v is None
    sparse_v = sparse_kv if v_is_k else sparse_v
    local_v = local_kv if v_is_k or not sliding_window_size else local_v
    per_kv_head = kv_indices.ndim == 4
    kv_indices = index_domains(kv_indices)
    dense_shape = dense_tile_shape(heads, kv_heads, topk, sliding_window_size, per_kv_head)
    tile_queries, mask_words = dense_shape or (0, 0)
    selected_rows, selected_counts, masks, spans = resolve_selected_rows(
        kv_indices, sparse_seq_len, cu_seqlens, cu_seqlens_k, mask_words=mask_words
    )
    tile_spans = None
    if dense_shape is not None:
        tile_spans, _ = plan_dense_tiles(
            selected_counts, spans, cu_seqlens, tile_queries, mask_words, document_bounds=False
        )
        num_tiles = tile_spans.shape[1]
        launch_addressed(
            _FWD_DENSE[(num_tiles, batch, kv_heads)],
            query,
            sparse_kv,
            sparse_v,
            masks,
            tile_spans,
            cu_seqlens,
            cu_seqlens_k,
            attention_sink,
            output,
            lse,
            QUERY_STRIDES=query.stride(),
            SPARSE_KV_STRIDES=sparse_kv.stride(),
            SPARSE_V_STRIDES=sparse_v.stride(),
            LSE_BATCH_STRIDE=lse.stride(0),
            LSE_HEAD_STRIDE=lse.stride(1),
            LSE_STRIDES=lse.stride()[2:],
            num_documents=num_documents,
            num_tiles=num_tiles,
            H=heads,
            KV_HEADS=kv_heads,
            V_IS_K=v_is_k,
            S=seq_len,
            D=head_dim,
            MASK_WORDS=mask_words,
            SCALE=scale,
            HAS_CU_SEQLENS=has_cu_seqlens,
            TILE_QUERIES=tile_queries,
            BLOCK_M=DENSE_TILE_ROWS,
            BLOCK_D=block_d,
            autotune=autotune,
        )
    launch_addressed(
        _FWD_GROUPED[(seq_len, batch, kv_heads * triton.cdiv(group, block_h))],
        query,
        sparse_kv,
        local_kv,
        sparse_v,
        local_v,
        None,
        None,
        None,
        selected_rows,
        selected_counts,
        cu_seqlens,
        cu_seqlens_k,
        attention_sink,
        output,
        lse,
        QUERY_STRIDES=query.stride(),
        SPARSE_KV_STRIDES=sparse_kv.stride(),
        LOCAL_KV_STRIDES=optional_strides(local_kv),
        SPARSE_V_STRIDES=sparse_v.stride(),
        LOCAL_V_STRIDES=optional_strides(local_v),
        QUERY_ROPE_STRIDES=None,
        SPARSE_ROPE_STRIDES=None,
        LOCAL_ROPE_STRIDES=None,
        KV_INDICES_STRIDES=selected_rows.stride(),
        num_documents=num_documents,
        LSE_STRIDES=lse.stride(),
        H=heads,
        KV_HEADS=kv_heads,
        V_IS_K=v_is_k,
        S=seq_len,
        D=head_dim,
        ROPE_DIM=0,
        SPARSE_SEQ_LEN=sparse_seq_len,
        TOPK=topk,
        WINDOW=sliding_window_size,
        SCALE=scale,
        HAS_CU_SEQLENS=has_cu_seqlens,
        BLOCK_H=block_h,
        BLOCK_D=block_d,
        RESOLVED_INDICES=True,
        PER_KV_HEAD=per_kv_head,
        tile_spans_ptr=tile_spans,
        DENSE_TILE_QUERIES=tile_queries,
        autotune=autotune,
    )
    return output, lse


def _launch_forward(
    query: torch.Tensor,
    sparse_kv: torch.Tensor,
    local_kv: torch.Tensor | None,
    kv_indices: torch.Tensor,
    attention_sink: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_k: torch.Tensor | None,
    sliding_window_size: int,
    scale: float,
    *,
    kv_heads: int,
    sparse_v: torch.Tensor | None = None,
    local_v: torch.Tensor | None = None,
    query_rope: torch.Tensor | None = None,
    sparse_rope: torch.Tensor | None = None,
    local_rope: torch.Tensor | None = None,
    autotune: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Launch forward with query, indices, and sink made contiguous by the opaque op.

    ``kv_heads`` is the KV head count before the op broadcasts a single shared head. Without
    separate values the keys are also the values, so the output is as wide as ``query``.
    Key-only RoPE tensors run only on the shared-KV schedule; local tensors may be None
    without a window. ``autotune=False`` pins each tuned kernel's configuration.
    """
    if not sliding_window_size:
        # Kernels never read local tensors without a window, so they are passed as None.
        local_kv = local_v = local_rope = None
    per_kv_head = kv_indices.ndim == 4
    schedule = forward_schedule(
        query,
        sparse_kv,
        local_kv,
        sparse_v,
        local_v,
        kv_heads=kv_heads,
        per_kv_head=per_kv_head,
        sliding_window_size=sliding_window_size,
        query_rope=query_rope,
        sparse_rope=sparse_rope,
        local_rope=local_rope,
    )
    if schedule == "grouped":
        return _launch_grouped_forward(
            query,
            sparse_kv,
            local_kv,
            kv_indices,
            attention_sink,
            cu_seqlens,
            cu_seqlens_k,
            sliding_window_size,
            scale,
            kv_heads=kv_heads,
            sparse_v=sparse_v,
            local_v=local_v,
            autotune=autotune,
        )
    batch, heads, seq_len, head_dim = query.shape
    topk = kv_indices.shape[-1]
    sparse_seq_len = sparse_kv.shape[2]
    block_d = max(16, triton.next_power_of_2(head_dim))
    output = torch.empty_like(query)
    lse = torch.empty(batch, heads, seq_len, device=query.device, dtype=torch.float32)
    has_cu_seqlens = cu_seqlens is not None
    num_documents = cu_seqlens.numel() - 1 if has_cu_seqlens else 0
    if query_rope is not None:
        query_rope = query_rope.contiguous()

    # This head-major schedule shares each gathered key tile across the query heads.
    if schedule == "shared":
        rope_dim = 0 if query_rope is None else query_rope.shape[-1]
        block_h, key_rows = shared_forward_tiles(query, rope_dim)
        block_k = max(16, min(key_rows, triton.next_power_of_2(topk)))
        launch_addressed(
            _FWD_SHARED[(seq_len, batch, triton.cdiv(heads, block_h))],
            query,
            sparse_kv,
            local_kv,
            sparse_kv,
            local_kv,
            query_rope,
            sparse_rope,
            local_rope,
            kv_indices,
            None,
            cu_seqlens,
            cu_seqlens_k,
            attention_sink,
            output,
            lse,
            QUERY_STRIDES=query.stride(),
            SPARSE_KV_STRIDES=sparse_kv.stride(),
            LOCAL_KV_STRIDES=optional_strides(local_kv),
            SPARSE_V_STRIDES=sparse_kv.stride(),
            LOCAL_V_STRIDES=optional_strides(local_kv),
            QUERY_ROPE_STRIDES=optional_strides(query_rope),
            SPARSE_ROPE_STRIDES=optional_strides(sparse_rope),
            LOCAL_ROPE_STRIDES=optional_strides(local_rope),
            KV_INDICES_STRIDES=kv_indices.stride(),
            num_documents=num_documents,
            LSE_STRIDES=lse.stride(),
            H=heads,
            KV_HEADS=1,
            V_IS_K=True,
            S=seq_len,
            D=head_dim,
            ROPE_DIM=rope_dim,
            SPARSE_SEQ_LEN=sparse_seq_len,
            TOPK=topk,
            WINDOW=sliding_window_size,
            SCALE=scale,
            HAS_CU_SEQLENS=has_cu_seqlens,
            int64_offsets=topk + block_k - 1 >= 2**31,
            BLOCK_H=block_h,
            BLOCK_K=block_k,
            BLOCK_D=block_d,
            SPARSE_STAGES=2,
            RESOLVED_INDICES=False,
            autotune=autotune,
        )
        return output, lse
    if query_rope is not None:
        raise ValueError(ROPE_REQUIREMENTS)

    # D=512 must also fit the generic path (FP16/FP32, unshared KV, or under 16 heads).
    block_m, block_n, num_warps, num_stages, *_ = (
        GENERIC_FORWARD_TILES[-1]
        if head_dim == 512
        else select_tiles(GENERIC_FORWARD_TILES, block_d, query.element_size(), query.device)
    )
    num_local_tiles = triton.cdiv(sliding_window_size + block_m - 1, block_n) if sliding_window_size else 0
    # The final local tile includes masked lanes past the final query.
    wide_counts = max(seq_len + block_m + block_n, sliding_window_size + block_m) >= 2**31
    # With per-KV-head MHA the grid's batch_head already indexes a metadata domain.
    kv_indices = index_domains(kv_indices)
    grid = (triton.cdiv(seq_len, block_m), batch * heads)
    if schedule == "tma":
        query_desc = TensorDescriptor.from_tensor(query, [1, 1, block_m, block_d])
        local_desc = None if local_kv is None else TensorDescriptor.from_tensor(local_kv, [1, 1, block_n, block_d])
        output_desc = TensorDescriptor.from_tensor(output, [1, 1, block_m, block_d])
        launch_addressed(
            _FWD_TMA[grid],
            query_desc,
            sparse_kv,
            local_desc,
            kv_indices,
            cu_seqlens,
            cu_seqlens_k,
            attention_sink,
            output_desc,
            lse,
            SPARSE_KV_STRIDES=sparse_kv.stride(),
            KV_INDICES_STRIDES=kv_indices.stride(),
            num_documents=num_documents,
            LSE_STRIDES=lse.stride(),
            H=heads,
            PER_KV_HEAD=per_kv_head,
            S=seq_len,
            D=head_dim,
            SPARSE_SEQ_LEN=sparse_seq_len,
            TOPK=topk,
            WINDOW=sliding_window_size,
            SCALE=scale,
            HAS_CU_SEQLENS=has_cu_seqlens,
            int64_offsets=wide_counts,
            NUM_LOCAL_TILES=num_local_tiles,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_D=block_d,
            autotune=autotune,
        )
    else:
        launch_addressed(
            _gather_attn_fwd[grid],
            query,
            sparse_kv,
            local_kv,
            kv_indices,
            cu_seqlens,
            cu_seqlens_k,
            attention_sink,
            output,
            lse,
            QUERY_STRIDES=query.stride(),
            SPARSE_KV_STRIDES=sparse_kv.stride(),
            LOCAL_KV_STRIDES=optional_strides(local_kv),
            KV_INDICES_STRIDES=kv_indices.stride(),
            num_documents=num_documents,
            LSE_STRIDES=lse.stride(),
            H=heads,
            PER_KV_HEAD=per_kv_head,
            S=seq_len,
            D=head_dim,
            SPARSE_SEQ_LEN=sparse_seq_len,
            TOPK=topk,
            WINDOW=sliding_window_size,
            SCALE=scale,
            HAS_CU_SEQLENS=has_cu_seqlens,
            int64_offsets=wide_counts,
            NUM_LOCAL_TILES=num_local_tiles,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_D=block_d,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    return output, lse
