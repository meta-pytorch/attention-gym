"""Shared-KV schedules for gather-attention backward.

The default sparse-dKV schedule forms query-owned top-k-by-dimension gradient tiles and
atomically scatters them into one FP32 shared-KV gradient. Deterministic mode instead uses
an inverted query map so each sparse-KV program exclusively owns its output.
"""

import torch
import triton
import triton.language as tl

from attn_gym._backends.arch import get_device_properties
from attn_gym._backends.triton.tune import TritonTuner, tuning_key
from attn_gym._backends.triton.utils import offset_strides, ptr_offset

from .primitives import (
    head_block_heads,
    in_dense_tile,
    load_document_bounds,
    prune_wide_backward_configs,
)


@triton.jit
def _resolved_dq_tile(
    query,
    grad_output,
    lse_log2,
    delta,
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
    grad_query,
    SPARSE_KV_STRIDES,
    SPARSE_V_STRIDES,
    V_IS_K: tl.constexpr,
    SCALE_LOG2: tl.constexpr,
    MASKED: tl.constexpr,
):
    """Accumulate unscaled dQ over one tile of compacted selections; only the last tile is MASKED."""
    if MASKED:
        selected_valid = offsets_k < remaining
        selected_idx = tl.load(selected_rows_ptr + offsets_k, mask=selected_valid, other=0)
        selected_mask = selected_valid[:, None] & dimension_mask[None, :]
        probability_mask = head_mask[:, None] & selected_valid[None, :]
    else:
        selected_idx = tl.load(selected_rows_ptr + offsets_k)
        selected_mask = dimension_mask[None, :]
        probability_mask = head_mask[:, None]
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
    scores = tl.dot(query, tl.trans(sparse_values)) * SCALE_LOG2
    probabilities = tl.where(probability_mask, tl.math.exp2(scores - lse_log2[:, None]), 0.0)
    grad_probabilities = tl.dot(grad_output, tl.trans(sparse_v))
    grad_scores = probabilities * (grad_probabilities - delta[:, None])
    return tl.dot(grad_scores.to(sparse_values.dtype), sparse_values, acc=grad_query)


# Counts drop only the multiple-of-16 hint; == 1 folds the single-document search.
@triton.jit(do_not_specialize_on_alignment=["num_documents", "SPARSE_SEQ_LEN"])
def _gather_attn_bwd_dq_shared(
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
    output_ptr,
    grad_output_ptr,
    lse_ptr,
    attention_sink_ptr,
    grad_query_ptr,
    grad_query_rope_ptr,
    grad_sink_partials_ptr,
    delta_ptr,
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
    GRAD_SINK_PARTIALS_STRIDES,
    H: tl.constexpr,
    KV_HEADS: tl.constexpr,
    V_IS_K: tl.constexpr,
    STORE_DELTA: tl.constexpr,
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
):
    """Compute query gradients across the query heads that share one KV head.

    Heads map to KV heads as in the shared forward schedule; V_IS_K reuses each key tile
    as its value tile for the dP = dO V^T product. STORE_DELTA also writes rowsum(dO * O),
    laid out like the LSE, for the key-major sparse dK/dV pass. RESOLVED_INDICES reads
    ``resolve_selected_rows`` output (compacted rows and counts) as in the shared forward.
    DENSE_TILE_QUERIES skips the queries ``_gather_attn_bwd_dq_dense`` already handled.

    With ROPE_DIM (shared-KV schedule only) the key-only query receives its own gradient,
    stored with the query RoPE strides. Local tensors are None when WINDOW is 0.
    """
    tl.static_assert(RESOLVED_INDICES or (KV_HEADS == 1 and V_IS_K))
    tl.static_assert(not (RESOLVED_INDICES and ROPE_DIM))
    S = tl.cast(S, tl.int64 if USE_INT64_OFFSETS else tl.int32)
    SPARSE_SEQ_LEN = tl.cast(SPARSE_SEQ_LEN, tl.int64 if USE_INT64_OFFSETS else tl.int32)
    QUERY_STRIDES = offset_strides(QUERY_STRIDES, USE_INT64_OFFSETS)
    SPARSE_KV_STRIDES = offset_strides(SPARSE_KV_STRIDES, USE_INT64_OFFSETS)
    KV_INDICES_STRIDES = offset_strides(KV_INDICES_STRIDES, USE_INT64_OFFSETS)
    LSE_STRIDES = offset_strides(LSE_STRIDES, USE_INT64_OFFSETS)
    GRAD_SINK_PARTIALS_STRIDES = offset_strides(GRAD_SINK_PARTIALS_STRIDES, USE_INT64_OFFSETS)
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

    sequence = tl.program_id(0).to(S.dtype)
    batch = tl.program_id(1)
    head_block = tl.program_id(2).to(S.dtype)
    if in_dense_tile(tile_spans_ptr, batch, sequence, S, DENSE_TILE_QUERIES):
        return

    kv_head, offsets_h, head_mask = head_block_heads(head_block, H, KV_HEADS, BLOCK_H)
    offsets_d = tl.arange(0, BLOCK_D)
    dimension_mask = offsets_d < D
    matrix_mask = head_mask[:, None] & dimension_mask[None, :]

    # Output and grad_output share the contiguous query layout.
    tensor_offsets = ptr_offset((batch, offsets_h[:, None], sequence, offsets_d[None, :]), QUERY_STRIDES)
    query = tl.load(query_ptr + tensor_offsets, mask=matrix_mask, other=0.0)
    output = tl.load(output_ptr + tensor_offsets, mask=matrix_mask, other=0.0)
    grad_output = tl.load(grad_output_ptr + tensor_offsets, mask=matrix_mask, other=0.0)
    if ROPE_DIM:
        offsets_rope = tl.arange(0, ROPE_DIM)
        rope_offsets = ptr_offset((batch, offsets_h[:, None], sequence, offsets_rope[None, :]), QUERY_ROPE_STRIDES)
        query_rope = tl.load(query_rope_ptr + rope_offsets, mask=head_mask[:, None], other=0.0)
        grad_query_rope = tl.zeros((BLOCK_H, ROPE_DIM), tl.float32)
    LOG2E: tl.constexpr = 1.4426950408889634
    SCALE_LOG2: tl.constexpr = SCALE * LOG2E
    lse = tl.load(
        lse_ptr + ptr_offset((batch, offsets_h, sequence), LSE_STRIDES),
        mask=head_mask,
        other=0.0,
    )
    lse_log2 = lse * LOG2E
    delta = tl.sum(grad_output.to(tl.float32) * output.to(tl.float32), axis=1)
    if STORE_DELTA:
        tl.store(
            delta_ptr + ptr_offset((batch, offsets_h, sequence), LSE_STRIDES),
            delta,
            mask=head_mask,
        )
    grad_query = tl.zeros((BLOCK_H, BLOCK_D), tl.float32)

    candidate_start = 0
    candidate_end = SPARSE_SEQ_LEN
    if HAS_CU_SEQLENS:
        query_start, _, candidate_start, candidate_end = load_document_bounds(
            cu_seqlens_ptr, cu_seqlens_k_ptr, sequence, num_documents, S, USE_INT64_OFFSETS
        )

    if TOPK and RESOLVED_INDICES:
        offsets_k = tl.arange(0, BLOCK_K)
        selected_rows_ptr = kv_indices_ptr + ptr_offset((batch, sequence, 0), KV_INDICES_STRIDES)
        selected_count = tl.load(selected_counts_ptr + batch * S + sequence).to(S.dtype)
        full_end = selected_count // BLOCK_K * BLOCK_K
        for selected_start in tl.range(0, full_end, BLOCK_K, num_stages=SPARSE_STAGES):
            grad_query = _resolved_dq_tile(
                query,
                grad_output,
                lse_log2,
                delta,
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
                grad_query,
                SPARSE_KV_STRIDES,
                SPARSE_V_STRIDES,
                V_IS_K,
                SCALE_LOG2,
                False,
            )
        if full_end < selected_count:
            grad_query = _resolved_dq_tile(
                query,
                grad_output,
                lse_log2,
                delta,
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
                grad_query,
                SPARSE_KV_STRIDES,
                SPARSE_V_STRIDES,
                V_IS_K,
                SCALE_LOG2,
                True,
            )
    elif TOPK:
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
            scores = tl.dot(query, tl.trans(sparse_values))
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
                scores = tl.dot(query_rope, tl.trans(sparse_rope), acc=scores)
            scores *= SCALE_LOG2
            probabilities = tl.where(
                head_mask[:, None] & selected_valid[None, :],
                tl.math.exp2(scores - lse_log2[:, None]),
                0.0,
            )
            grad_probabilities = tl.dot(grad_output, tl.trans(sparse_values))
            grad_scores = probabilities * (grad_probabilities - delta[:, None])
            grad_query = tl.dot(grad_scores.to(sparse_values.dtype), sparse_values, acc=grad_query)
            if ROPE_DIM:
                grad_query_rope = tl.dot(grad_scores.to(sparse_rope.dtype), sparse_rope, acc=grad_query_rope)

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
            scores = tl.dot(query, tl.trans(local_values))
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
                scores = tl.dot(query_rope, tl.trans(local_rope), acc=scores)
            scores *= SCALE_LOG2
            probabilities = tl.where(
                head_mask[:, None] & local_valid[None, :],
                tl.math.exp2(scores - lse_log2[:, None]),
                0.0,
            )
            grad_probabilities = tl.dot(grad_output, tl.trans(local_v))
            grad_scores = probabilities * (grad_probabilities - delta[:, None])
            grad_query = tl.dot(grad_scores.to(local_values.dtype), local_values, acc=grad_query)
            if ROPE_DIM:
                grad_query_rope = tl.dot(grad_scores.to(local_rope.dtype), local_rope, acc=grad_query_rope)

    tl.store(grad_query_ptr + tensor_offsets, grad_query * SCALE, mask=matrix_mask)
    if ROPE_DIM:
        tl.store(grad_query_rope_ptr + rope_offsets, grad_query_rope * SCALE, mask=head_mask[:, None])

    sink = tl.load(attention_sink_ptr + offsets_h, mask=head_mask, other=0.0)
    sink_probability = tl.where(lse == -float("inf"), 0.0, tl.exp(sink - lse))
    sink_gradient = -sink_probability * delta
    tl.store(
        grad_sink_partials_ptr + ptr_offset((batch, offsets_h, sequence), GRAD_SINK_PARTIALS_STRIDES),
        sink_gradient,
        mask=head_mask,
    )


@triton.jit(
    do_not_specialize=[
        "KV_INDICES_BATCH_STRIDE",
        "num_documents",
        "LSE_BATCH_STRIDE",
        "LSE_HEAD_STRIDE",
        "S",
        "SPARSE_SEQ_LEN",
        "split_k",
    ]
)
def _gather_attn_bwd_dsparse_kv_shared_atomic(
    query_ptr,
    sparse_kv_ptr,
    sparse_v_ptr,
    query_rope_ptr,
    sparse_rope_ptr,
    kv_indices_ptr,
    cu_seqlens_ptr,
    cu_seqlens_k_ptr,
    grad_output_ptr,
    lse_ptr,
    delta_ptr,
    grad_sparse_kv_ptr,
    grad_sparse_v_ptr,
    grad_sparse_rope_ptr,
    QUERY_STRIDES,
    SPARSE_KV_STRIDES,
    SPARSE_V_STRIDES,
    QUERY_ROPE_STRIDES,
    SPARSE_ROPE_STRIDES,
    KV_INDICES_BATCH_STRIDE,
    KV_INDICES_STRIDES,
    num_documents,
    LSE_BATCH_STRIDE,
    LSE_HEAD_STRIDE,
    LSE_STRIDES,
    GRAD_SPARSE_KV_STRIDES,
    GRAD_SPARSE_V_STRIDES,
    GRAD_SPARSE_ROPE_STRIDES,
    H: tl.constexpr,
    KV_HEADS: tl.constexpr,
    V_IS_K: tl.constexpr,
    S,
    D: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    SPARSE_SEQ_LEN,
    TOPK: tl.constexpr,
    SCALE: tl.constexpr,
    HAS_CU_SEQLENS: tl.constexpr,
    USE_INT64_OFFSETS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_D: tl.constexpr,
    split_k,
    tile_spans_ptr=None,
    DENSE_TILE_QUERIES: tl.constexpr = 0,
):
    """Atomically scatter a query's sparse-KV gradient tiles into its KV head's dKV.

    Each program loads Q, dO, LSE, and precomputed delta once and loops over its slice of
    TOPK keys (1 slice when the grid already fills the GPU, more slices for small S). With
    V_IS_K key and value gradients sum into one shared dKV; otherwise dK and dV scatter
    separately. DENSE_TILE_QUERIES skips queries handled by ``_gather_attn_bwd_dsparse_kv_dense``.
    """
    tl.static_assert(not ROPE_DIM or (KV_HEADS == 1 and V_IS_K))
    S = tl.cast(S, tl.int64 if USE_INT64_OFFSETS else tl.int32)
    SPARSE_SEQ_LEN = tl.cast(SPARSE_SEQ_LEN, tl.int64 if USE_INT64_OFFSETS else tl.int32)
    QUERY_STRIDES = offset_strides(QUERY_STRIDES, USE_INT64_OFFSETS)
    SPARSE_KV_STRIDES = offset_strides(SPARSE_KV_STRIDES, USE_INT64_OFFSETS)
    KV_INDICES_STRIDES = offset_strides(
        (KV_INDICES_BATCH_STRIDE, KV_INDICES_STRIDES[0], KV_INDICES_STRIDES[1]),
        USE_INT64_OFFSETS,
    )
    LSE_STRIDES = offset_strides((LSE_BATCH_STRIDE, LSE_HEAD_STRIDE, LSE_STRIDES[0]), USE_INT64_OFFSETS)
    GRAD_SPARSE_KV_STRIDES = offset_strides(GRAD_SPARSE_KV_STRIDES, USE_INT64_OFFSETS)
    if not V_IS_K:
        SPARSE_V_STRIDES = offset_strides(SPARSE_V_STRIDES, USE_INT64_OFFSETS)
        GRAD_SPARSE_V_STRIDES = offset_strides(GRAD_SPARSE_V_STRIDES, USE_INT64_OFFSETS)
    if ROPE_DIM:
        QUERY_ROPE_STRIDES = offset_strides(QUERY_ROPE_STRIDES, USE_INT64_OFFSETS)
        SPARSE_ROPE_STRIDES = offset_strides(SPARSE_ROPE_STRIDES, USE_INT64_OFFSETS)
        GRAD_SPARSE_ROPE_STRIDES = offset_strides(GRAD_SPARSE_ROPE_STRIDES, USE_INT64_OFFSETS)

    num_head_blocks: tl.constexpr = KV_HEADS * tl.cdiv(H // KV_HEADS, BLOCK_H)
    split_id = (tl.program_id(0) % split_k).to(S.dtype)
    query_slab = tl.program_id(0) // split_k
    query_position = query_slab.to(S.dtype) * tl.num_programs(1) + tl.program_id(1)
    batch = tl.program_id(2) // num_head_blocks
    head_block = (tl.program_id(2) % num_head_blocks).to(S.dtype)
    if query_position >= S:
        return
    if in_dense_tile(tile_spans_ptr, batch, query_position, S, DENSE_TILE_QUERIES):
        return

    num_k_tiles: tl.constexpr = tl.cdiv(TOPK, BLOCK_K)
    tiles_per_split = tl.cdiv(num_k_tiles, split_k).to(S.dtype)
    k_start = split_id * tiles_per_split * BLOCK_K
    if k_start >= TOPK:
        return
    k_end = tl.minimum(k_start + tiles_per_split * BLOCK_K, tl.cast(TOPK, S.dtype))

    kv_head, offsets_h, head_mask = head_block_heads(head_block, H, KV_HEADS, BLOCK_H)
    offsets_d = tl.arange(0, BLOCK_D)
    dimension_mask = offsets_d < D

    candidate_start = 0
    candidate_end = SPARSE_SEQ_LEN
    if HAS_CU_SEQLENS:
        _, _, candidate_start, candidate_end = load_document_bounds(
            cu_seqlens_ptr, cu_seqlens_k_ptr, query_position, num_documents, S, USE_INT64_OFFSETS
        )

    head_dimension_mask = head_mask[:, None] & dimension_mask[None, :]
    tensor_offsets = ptr_offset(
        (batch, offsets_h[:, None], query_position, offsets_d[None, :]),
        QUERY_STRIDES,
    )
    query = tl.load(query_ptr + tensor_offsets, mask=head_dimension_mask, other=0.0)
    grad_output = tl.load(grad_output_ptr + tensor_offsets, mask=head_dimension_mask, other=0.0)
    LOG2E: tl.constexpr = 1.4426950408889634
    SCALE_LOG2: tl.constexpr = SCALE * LOG2E
    stat_offsets = ptr_offset((batch, offsets_h, query_position), LSE_STRIDES)
    lse_log2 = tl.load(lse_ptr + stat_offsets, mask=head_mask, other=0.0) * LOG2E
    delta = tl.load(delta_ptr + stat_offsets, mask=head_mask, other=0.0)
    if ROPE_DIM:
        offsets_rope = tl.arange(0, ROPE_DIM)
        query_rope = tl.load(
            query_rope_ptr
            + ptr_offset(
                (batch, offsets_h[:, None], query_position, offsets_rope[None, :]),
                QUERY_ROPE_STRIDES,
            ),
            mask=head_mask[:, None],
            other=0.0,
        )

    offsets_k_base = tl.arange(0, BLOCK_K)
    for selected_start in tl.range(k_start, k_end, BLOCK_K):
        offsets_k = selected_start + offsets_k_base
        selected_mask = offsets_k < TOPK
        selected_indices = tl.load(
            kv_indices_ptr + ptr_offset((batch, query_position, offsets_k), KV_INDICES_STRIDES),
            mask=selected_mask,
            other=-1,
        )
        selected_valid = selected_mask & (selected_indices >= 0) & (selected_indices < candidate_end - candidate_start)
        selected_indices = tl.where(selected_valid, selected_indices, 0) + candidate_start
        selected_dimension_mask = selected_valid[:, None] & dimension_mask[None, :]
        sparse_values = tl.load(
            sparse_kv_ptr
            + ptr_offset(
                (batch, kv_head, selected_indices[:, None], offsets_d[None, :]),
                SPARSE_KV_STRIDES,
            ),
            mask=selected_dimension_mask,
            other=0.0,
        )
        if V_IS_K:
            sparse_v = sparse_values
        else:
            sparse_v = tl.load(
                sparse_v_ptr
                + ptr_offset(
                    (batch, kv_head, selected_indices[:, None], offsets_d[None, :]),
                    SPARSE_V_STRIDES,
                ),
                mask=selected_dimension_mask,
                other=0.0,
            )

        scores = tl.dot(query, tl.trans(sparse_values))
        if ROPE_DIM:
            sparse_rope = tl.load(
                sparse_rope_ptr
                + ptr_offset(
                    (batch, 0, selected_indices[:, None], offsets_rope[None, :]),
                    SPARSE_ROPE_STRIDES,
                ),
                mask=selected_valid[:, None],
                other=0.0,
            )
            scores = tl.dot(query_rope, tl.trans(sparse_rope), acc=scores)
        scores *= SCALE_LOG2
        prob_mask = head_mask[:, None] & selected_valid[None, :]
        probabilities = tl.where(prob_mask, tl.math.exp2(scores - lse_log2[:, None]), 0.0)
        grad_probabilities = tl.dot(grad_output, tl.trans(sparse_v))
        grad_scores = tl.where(prob_mask, probabilities * (grad_probabilities - delta[:, None]), 0.0)
        if V_IS_K:
            grad_values = tl.dot(tl.trans(probabilities.to(grad_output.dtype)), grad_output)
            grad_values = tl.dot(tl.trans((grad_scores * SCALE).to(query.dtype)), query, acc=grad_values)
            tl.atomic_add(
                grad_sparse_kv_ptr
                + ptr_offset(
                    (batch, kv_head, selected_indices[:, None], offsets_d[None, :]),
                    GRAD_SPARSE_KV_STRIDES,
                ),
                grad_values,
                mask=selected_dimension_mask,
            )
        else:
            grad_value_tile = tl.dot(tl.trans(probabilities.to(grad_output.dtype)), grad_output)
            grad_key_tile = tl.dot(tl.trans((grad_scores * SCALE).to(query.dtype)), query)
            tl.atomic_add(
                grad_sparse_kv_ptr
                + ptr_offset(
                    (batch, kv_head, selected_indices[:, None], offsets_d[None, :]),
                    GRAD_SPARSE_KV_STRIDES,
                ),
                grad_key_tile,
                mask=selected_dimension_mask,
            )
            tl.atomic_add(
                grad_sparse_v_ptr
                + ptr_offset(
                    (batch, kv_head, selected_indices[:, None], offsets_d[None, :]),
                    GRAD_SPARSE_V_STRIDES,
                ),
                grad_value_tile,
                mask=selected_dimension_mask,
            )
        if ROPE_DIM:
            grad_rope = tl.dot(tl.trans((grad_scores * SCALE).to(query_rope.dtype)), query_rope)
            tl.atomic_add(
                grad_sparse_rope_ptr
                + ptr_offset(
                    (batch, 0, selected_indices[:, None], offsets_rope[None, :]),
                    GRAD_SPARSE_ROPE_STRIDES,
                ),
                grad_rope,
                mask=selected_valid[:, None],
            )


@triton.jit(
    do_not_specialize=[
        "KV_INDICES_BATCH_STRIDE",
        "num_documents",
        "LSE_BATCH_STRIDE",
        "LSE_HEAD_STRIDE",
        "S",
        "SPARSE_SEQ_LEN",
    ]
)
def _gather_attn_bwd_dsparse_kv_shared_atomic_wide(
    query_ptr,
    sparse_kv_ptr,
    query_rope_ptr,
    sparse_rope_ptr,
    kv_indices_ptr,
    cu_seqlens_ptr,
    cu_seqlens_k_ptr,
    grad_output_ptr,
    lse_ptr,
    delta_ptr,
    grad_sparse_kv_ptr,
    grad_sparse_rope_ptr,
    QUERY_STRIDES,
    SPARSE_KV_STRIDES,
    QUERY_ROPE_STRIDES,
    SPARSE_ROPE_STRIDES,
    KV_INDICES_BATCH_STRIDE,
    KV_INDICES_STRIDES,
    num_documents,
    LSE_BATCH_STRIDE,
    LSE_HEAD_STRIDE,
    LSE_STRIDES,
    GRAD_SPARSE_KV_STRIDES,
    GRAD_SPARSE_ROPE_STRIDES,
    H: tl.constexpr,
    S,
    ROPE_DIM: tl.constexpr,
    SPARSE_SEQ_LEN,
    TOPK: tl.constexpr,
    SCALE: tl.constexpr,
    HAS_CU_SEQLENS: tl.constexpr,
    USE_INT64_OFFSETS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """D=512 shared-KV sparse dKV: one CTA owns a key tile and loops over all H query heads.

    Splitting D=512 into two 256-wide halves keeps accumulators inside TMEM/registers while
    loading each sparse key once and emitting one atomic per key across all H heads instead
    of H / BLOCK_H atomics.
    """
    HALF_D: tl.constexpr = 256
    S = tl.cast(S, tl.int64 if USE_INT64_OFFSETS else tl.int32)
    SPARSE_SEQ_LEN = tl.cast(SPARSE_SEQ_LEN, tl.int64 if USE_INT64_OFFSETS else tl.int32)
    QUERY_STRIDES = offset_strides(QUERY_STRIDES, USE_INT64_OFFSETS)
    SPARSE_KV_STRIDES = offset_strides(SPARSE_KV_STRIDES, USE_INT64_OFFSETS)
    KV_INDICES_STRIDES = offset_strides(
        (KV_INDICES_BATCH_STRIDE, KV_INDICES_STRIDES[0], KV_INDICES_STRIDES[1]),
        USE_INT64_OFFSETS,
    )
    LSE_STRIDES = offset_strides((LSE_BATCH_STRIDE, LSE_HEAD_STRIDE, LSE_STRIDES[0]), USE_INT64_OFFSETS)
    GRAD_SPARSE_KV_STRIDES = offset_strides(GRAD_SPARSE_KV_STRIDES, USE_INT64_OFFSETS)
    if ROPE_DIM:
        QUERY_ROPE_STRIDES = offset_strides(QUERY_ROPE_STRIDES, USE_INT64_OFFSETS)
        SPARSE_ROPE_STRIDES = offset_strides(SPARSE_ROPE_STRIDES, USE_INT64_OFFSETS)
        GRAD_SPARSE_ROPE_STRIDES = offset_strides(GRAD_SPARSE_ROPE_STRIDES, USE_INT64_OFFSETS)

    num_selected_tiles: tl.constexpr = tl.cdiv(TOPK, BLOCK_K)
    selected_block = (tl.program_id(0) % num_selected_tiles).to(S.dtype)
    query_slab = tl.program_id(0) // num_selected_tiles
    query_position = query_slab.to(S.dtype) * tl.num_programs(1) + tl.program_id(1)
    batch = tl.program_id(2)
    if query_position >= S:
        return

    offsets_k = selected_block * BLOCK_K + tl.arange(0, BLOCK_K)
    selected_mask = offsets_k < TOPK
    selected_indices = tl.load(
        kv_indices_ptr + ptr_offset((batch, query_position, offsets_k), KV_INDICES_STRIDES),
        mask=selected_mask,
        other=-1,
    )
    candidate_start = 0
    candidate_end = SPARSE_SEQ_LEN
    if HAS_CU_SEQLENS:
        _, _, candidate_start, candidate_end = load_document_bounds(
            cu_seqlens_ptr, cu_seqlens_k_ptr, query_position, num_documents, S, USE_INT64_OFFSETS
        )
    selected_valid = selected_mask & (selected_indices >= 0) & (selected_indices < candidate_end - candidate_start)
    selected_indices = tl.where(selected_valid, selected_indices, 0) + candidate_start

    d0 = tl.arange(0, HALF_D)
    d1 = HALF_D + tl.arange(0, HALF_D)
    k0 = tl.load(
        sparse_kv_ptr + ptr_offset((batch, 0, selected_indices[:, None], d0[None, :]), SPARSE_KV_STRIDES),
        mask=selected_valid[:, None],
        other=0.0,
    )
    k1 = tl.load(
        sparse_kv_ptr + ptr_offset((batch, 0, selected_indices[:, None], d1[None, :]), SPARSE_KV_STRIDES),
        mask=selected_valid[:, None],
        other=0.0,
    )
    g0 = tl.zeros((BLOCK_K, HALF_D), tl.float32)
    g1 = tl.zeros((BLOCK_K, HALF_D), tl.float32)
    if ROPE_DIM:
        offsets_rope = tl.arange(0, ROPE_DIM)
        k_rope = tl.load(
            sparse_rope_ptr
            + ptr_offset((batch, 0, selected_indices[:, None], offsets_rope[None, :]), SPARSE_ROPE_STRIDES),
            mask=selected_valid[:, None],
            other=0.0,
        )
        g_rope = tl.zeros((BLOCK_K, ROPE_DIM), tl.float32)

    LOG2E: tl.constexpr = 1.4426950408889634
    SCALE_LOG2: tl.constexpr = SCALE * LOG2E
    offsets_h_base = tl.arange(0, BLOCK_H)
    for h_start in tl.range(0, H, BLOCK_H):
        offsets_h = h_start + offsets_h_base
        head_mask = offsets_h < H
        q0_off = ptr_offset((batch, offsets_h[:, None], query_position, d0[None, :]), QUERY_STRIDES)
        q1_off = ptr_offset((batch, offsets_h[:, None], query_position, d1[None, :]), QUERY_STRIDES)
        q0 = tl.load(query_ptr + q0_off, mask=head_mask[:, None], other=0.0)
        q1 = tl.load(query_ptr + q1_off, mask=head_mask[:, None], other=0.0)
        do0 = tl.load(grad_output_ptr + q0_off, mask=head_mask[:, None], other=0.0)
        do1 = tl.load(grad_output_ptr + q1_off, mask=head_mask[:, None], other=0.0)
        stat_off = ptr_offset((batch, offsets_h, query_position), LSE_STRIDES)
        lse_log2 = tl.load(lse_ptr + stat_off, mask=head_mask, other=0.0) * LOG2E
        delta = tl.load(delta_ptr + stat_off, mask=head_mask, other=0.0)

        scores = tl.dot(q0, tl.trans(k0))
        scores = tl.dot(q1, tl.trans(k1), acc=scores)
        if ROPE_DIM:
            q_rope = tl.load(
                query_rope_ptr
                + ptr_offset((batch, offsets_h[:, None], query_position, offsets_rope[None, :]), QUERY_ROPE_STRIDES),
                mask=head_mask[:, None],
                other=0.0,
            )
            scores = tl.dot(q_rope, tl.trans(k_rope), acc=scores)
        scores *= SCALE_LOG2
        prob_mask = head_mask[:, None] & selected_valid[None, :]
        probs = tl.where(prob_mask, tl.math.exp2(scores - lse_log2[:, None]), 0.0)
        dp = tl.dot(do0, tl.trans(k0))
        dp = tl.dot(do1, tl.trans(k1), acc=dp)
        ds_scaled = tl.where(prob_mask, probs * (dp - delta[:, None]) * SCALE, 0.0)
        pt = tl.trans(probs.to(do0.dtype))
        dst = tl.trans(ds_scaled.to(q0.dtype))
        g0 = tl.dot(pt, do0, acc=g0)
        g0 = tl.dot(dst, q0, acc=g0)
        g1 = tl.dot(pt, do1, acc=g1)
        g1 = tl.dot(dst, q1, acc=g1)
        if ROPE_DIM:
            g_rope = tl.dot(dst, q_rope, acc=g_rope)

    tl.atomic_add(
        grad_sparse_kv_ptr + ptr_offset((batch, 0, selected_indices[:, None], d0[None, :]), GRAD_SPARSE_KV_STRIDES),
        g0,
        mask=selected_valid[:, None],
    )
    tl.atomic_add(
        grad_sparse_kv_ptr + ptr_offset((batch, 0, selected_indices[:, None], d1[None, :]), GRAD_SPARSE_KV_STRIDES),
        g1,
        mask=selected_valid[:, None],
    )
    if ROPE_DIM:
        tl.atomic_add(
            grad_sparse_rope_ptr
            + ptr_offset((batch, 0, selected_indices[:, None], offsets_rope[None, :]), GRAD_SPARSE_ROPE_STRIDES),
            g_rope,
            mask=selected_valid[:, None],
        )


@triton.jit(do_not_specialize=["head_splits"], do_not_specialize_on_alignment=["num_documents", "S"])
def _gather_attn_bwd_dlocal_kv_shared(
    query_ptr,
    local_kv_ptr,
    query_rope_ptr,
    local_rope_ptr,
    cu_seqlens_ptr,
    cu_seqlens_k_ptr,
    grad_output_ptr,
    lse_ptr,
    delta_ptr,
    grad_local_kv_ptr,
    grad_local_rope_ptr,
    QUERY_STRIDES,
    LOCAL_KV_STRIDES,
    QUERY_ROPE_STRIDES,
    LOCAL_ROPE_STRIDES,
    num_documents,
    LSE_STRIDES,
    GRAD_LOCAL_KV_STRIDES,
    GRAD_LOCAL_ROPE_STRIDES,
    H: tl.constexpr,
    S,
    D: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    WINDOW: tl.constexpr,
    SCALE: tl.constexpr,
    HAS_CU_SEQLENS: tl.constexpr,
    USE_INT64_OFFSETS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
    head_splits,
):
    """Deterministic shared-KV local window dKV: one CTA owns BLOCK_N keys across a head split.

    Loads local_kv once per split, reuses precomputed delta (no output reload), and writes
    directly into [B, HEAD_SPLITS, S, D], avoiding the [B, H, S, D] partial allocation.
    """
    S = tl.cast(S, tl.int64 if USE_INT64_OFFSETS else tl.int32)
    QUERY_STRIDES = offset_strides(QUERY_STRIDES, USE_INT64_OFFSETS)
    LOCAL_KV_STRIDES = offset_strides(LOCAL_KV_STRIDES, USE_INT64_OFFSETS)
    LSE_STRIDES = offset_strides(LSE_STRIDES, USE_INT64_OFFSETS)
    GRAD_LOCAL_KV_STRIDES = offset_strides(GRAD_LOCAL_KV_STRIDES, USE_INT64_OFFSETS)
    if ROPE_DIM:
        QUERY_ROPE_STRIDES = offset_strides(QUERY_ROPE_STRIDES, USE_INT64_OFFSETS)
        LOCAL_ROPE_STRIDES = offset_strides(LOCAL_ROPE_STRIDES, USE_INT64_OFFSETS)
        GRAD_LOCAL_ROPE_STRIDES = offset_strides(GRAD_LOCAL_ROPE_STRIDES, USE_INT64_OFFSETS)

    key_block = tl.program_id(0).to(S.dtype)
    batch = tl.program_id(1)
    head_split = tl.program_id(2).to(S.dtype)

    offsets_n = key_block * BLOCK_N + tl.arange(0, BLOCK_N)
    key_mask = offsets_n < S
    offsets_d = tl.arange(0, BLOCK_D)
    dimension_mask = offsets_d < D
    local_k = tl.load(
        local_kv_ptr + ptr_offset((batch, 0, offsets_n[:, None], offsets_d[None, :]), LOCAL_KV_STRIDES),
        mask=key_mask[:, None] & dimension_mask[None, :],
        other=0.0,
    )
    if ROPE_DIM:
        offsets_rope = tl.arange(0, ROPE_DIM)
        local_rope = tl.load(
            local_rope_ptr + ptr_offset((batch, 0, offsets_n[:, None], offsets_rope[None, :]), LOCAL_ROPE_STRIDES),
            mask=key_mask[:, None],
            other=0.0,
        )
        grad_rope = tl.zeros((BLOCK_N, ROPE_DIM), tl.float32)

    if HAS_CU_SEQLENS:
        num_doc_off = tl.cast(num_documents, tl.int64) if USE_INT64_OFFSETS else num_documents
        active_end = tl.load(cu_seqlens_ptr + num_doc_off).to(S.dtype)
        active_mask = key_mask & (offsets_n < active_end)
        _, key_end, _, _ = load_document_bounds(
            cu_seqlens_ptr, cu_seqlens_k_ptr, offsets_n, num_documents, S, USE_INT64_OFFSETS
        )
        key_end = key_end.to(S.dtype)
    else:
        active_mask = key_mask

    grad_kv = tl.zeros((BLOCK_N, BLOCK_D), tl.float32)
    LOG2E: tl.constexpr = 1.4426950408889634
    SCALE_LOG2: tl.constexpr = SCALE * LOG2E
    heads_per_split = tl.cdiv(H, head_splits)
    split_h_start = head_split * heads_per_split
    split_h_end = tl.minimum(split_h_start + heads_per_split, H)

    grad_kv_offsets = ptr_offset(
        (batch, head_split, offsets_n[:, None], offsets_d[None, :]),
        GRAD_LOCAL_KV_STRIDES,
    )
    if ROPE_DIM:
        grad_rope_offsets = ptr_offset(
            (batch, head_split, offsets_n[:, None], offsets_rope[None, :]),
            GRAD_LOCAL_ROPE_STRIDES,
        )

    q_start = key_block * BLOCK_N
    q_end = tl.minimum(q_start + BLOCK_N + WINDOW - 1, S)
    if HAS_CU_SEQLENS:
        q_end = tl.minimum(q_end, tl.max(tl.where(active_mask, key_end, q_start), axis=0))
        seg_end = tl.min(tl.where(active_mask, key_end, active_end), axis=0)
    offsets_h_base = tl.arange(0, BLOCK_H)
    for q_pos in tl.range(q_start, q_end):
        if HAS_CU_SEQLENS:  # noqa: SIM102 — constexpr branch compiles out when False
            # Flush completed document rows and reset accumulators before crossing a document
            # boundary so 0.0 * NaN in tl.dot cannot leak across packed documents.
            if q_pos == seg_end:
                seg_mask = active_mask & (key_end == seg_end)
                tl.store(grad_local_kv_ptr + grad_kv_offsets, grad_kv, mask=seg_mask[:, None] & dimension_mask[None, :])
                grad_kv = tl.zeros((BLOCK_N, BLOCK_D), tl.float32)
                if ROPE_DIM:
                    tl.store(grad_local_rope_ptr + grad_rope_offsets, grad_rope, mask=seg_mask[:, None])
                    grad_rope = tl.zeros((BLOCK_N, ROPE_DIM), tl.float32)
                seg_end = tl.min(tl.where(active_mask & (key_end > seg_end), key_end, active_end), axis=0)
        valid_n = active_mask & (offsets_n <= q_pos) & (offsets_n >= q_pos - WINDOW + 1)
        if HAS_CU_SEQLENS:
            valid_n &= q_pos < key_end
        for h_start in tl.range(split_h_start, split_h_end, BLOCK_H):
            offsets_h = h_start + offsets_h_base
            h_mask = offsets_h < split_h_end
            q_off = ptr_offset((batch, offsets_h[:, None], q_pos, offsets_d[None, :]), QUERY_STRIDES)
            query = tl.load(query_ptr + q_off, mask=h_mask[:, None] & dimension_mask[None, :], other=0.0)
            grad_output = tl.load(grad_output_ptr + q_off, mask=h_mask[:, None] & dimension_mask[None, :], other=0.0)
            stat_off = ptr_offset((batch, offsets_h, q_pos), LSE_STRIDES)
            lse_log2 = tl.load(lse_ptr + stat_off, mask=h_mask, other=0.0) * LOG2E
            delta = tl.load(delta_ptr + stat_off, mask=h_mask, other=0.0)

            scores = tl.dot(query, tl.trans(local_k))
            if ROPE_DIM:
                q_rope = tl.load(
                    query_rope_ptr
                    + ptr_offset((batch, offsets_h[:, None], q_pos, offsets_rope[None, :]), QUERY_ROPE_STRIDES),
                    mask=h_mask[:, None],
                    other=0.0,
                )
                scores = tl.dot(q_rope, tl.trans(local_rope), acc=scores)
            scores *= SCALE_LOG2
            prob_mask = h_mask[:, None] & valid_n[None, :]
            probs = tl.where(prob_mask, tl.math.exp2(scores - lse_log2[:, None]), 0.0)
            dp = tl.dot(grad_output, tl.trans(local_k))
            ds_scaled = tl.where(prob_mask, probs * (dp - delta[:, None]) * SCALE, 0.0)
            grad_kv = tl.dot(tl.trans(probs.to(grad_output.dtype)), grad_output, acc=grad_kv)
            grad_kv = tl.dot(tl.trans(ds_scaled.to(query.dtype)), query, acc=grad_kv)
            if ROPE_DIM:
                grad_rope = tl.dot(tl.trans(ds_scaled.to(q_rope.dtype)), q_rope, acc=grad_rope)

    if HAS_CU_SEQLENS:
        # Write the final active document segment and zero any inactive padded tail rows.
        final_rows = (active_mask & (key_end == seg_end)) | (key_mask & ~active_mask)
        tl.store(
            grad_local_kv_ptr + grad_kv_offsets,
            tl.where(active_mask[:, None], grad_kv, 0.0),
            mask=final_rows[:, None] & dimension_mask[None, :],
        )
        if ROPE_DIM:
            tl.store(
                grad_local_rope_ptr + grad_rope_offsets,
                tl.where(active_mask[:, None], grad_rope, 0.0),
                mask=final_rows[:, None],
            )
    else:
        tl.store(grad_local_kv_ptr + grad_kv_offsets, grad_kv, mask=key_mask[:, None] & dimension_mask[None, :])
        if ROPE_DIM:
            tl.store(grad_local_rope_ptr + grad_rope_offsets, grad_rope, mask=key_mask[:, None])


@triton.jit(do_not_specialize_on_alignment=["SPARSE_SEQ_LEN"])
def _gather_attn_bwd_dsparse_kv_shared(
    query_ptr,
    sparse_kv_ptr,
    selected_queries_ptr,
    block_offsets_ptr,
    output_ptr,
    grad_output_ptr,
    lse_ptr,
    grad_sparse_kv_ptr,
    QUERY_STRIDES,
    SPARSE_KV_STRIDES,
    SELECTED_QUERIES_STRIDES,
    BLOCK_OFFSETS_STRIDES,
    LSE_STRIDES,
    GRAD_SPARSE_KV_STRIDES,
    H: tl.constexpr,
    S,
    D: tl.constexpr,
    SPARSE_SEQ_LEN,
    TOPK: tl.constexpr,
    SCALE: tl.constexpr,
    USE_INT64_OFFSETS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Accumulate a head tile into one partial shared sparse-KV gradient."""
    S = tl.cast(S, tl.int64 if USE_INT64_OFFSETS else tl.int32)
    QUERY_STRIDES = offset_strides(QUERY_STRIDES, USE_INT64_OFFSETS)
    SPARSE_KV_STRIDES = offset_strides(SPARSE_KV_STRIDES, USE_INT64_OFFSETS)
    SELECTED_QUERIES_STRIDES = offset_strides(SELECTED_QUERIES_STRIDES, USE_INT64_OFFSETS)
    BLOCK_OFFSETS_STRIDES = offset_strides(BLOCK_OFFSETS_STRIDES, USE_INT64_OFFSETS)
    LSE_STRIDES = offset_strides(LSE_STRIDES, USE_INT64_OFFSETS)
    GRAD_SPARSE_KV_STRIDES = offset_strides(GRAD_SPARSE_KV_STRIDES, USE_INT64_OFFSETS)

    sparse_index = tl.program_id(0).to(S.dtype)
    batch = tl.program_id(1)
    head_block = tl.program_id(2).to(S.dtype)

    offsets_h = head_block * BLOCK_H + tl.arange(0, BLOCK_H)
    offsets_m_base = tl.arange(0, BLOCK_M)
    offsets_d = tl.arange(0, BLOCK_D)
    dot_rows = tl.arange(0, 16)
    head_mask = offsets_h < H
    dimension_mask = offsets_d < D
    sparse_value = tl.load(
        sparse_kv_ptr + ptr_offset((batch, 0, sparse_index, offsets_d), SPARSE_KV_STRIDES),
        mask=dimension_mask,
        other=0.0,
    )
    dot_value = tl.where(dot_rows[None, :] == 0, sparse_value[:, None], 0.0)
    grad_value = tl.zeros((16, BLOCK_D), tl.float32)
    entry_start = tl.load(block_offsets_ptr + ptr_offset((batch, sparse_index), BLOCK_OFFSETS_STRIDES)).to(S.dtype)
    entry_end = tl.load(block_offsets_ptr + ptr_offset((batch, sparse_index + 1), BLOCK_OFFSETS_STRIDES)).to(S.dtype)

    for entry_tile in tl.range(entry_start, entry_end, BLOCK_M):
        entry_offsets = entry_tile + offsets_m_base
        entry_mask = entry_offsets < entry_end
        query_positions = tl.load(
            selected_queries_ptr + ptr_offset((batch, entry_offsets), SELECTED_QUERIES_STRIDES),
            mask=entry_mask,
            other=0,
        )
        query_mask = entry_mask & (query_positions >= 0) & (query_positions < S)
        row_mask = head_mask[:, None] & query_mask[None, :]
        matrix_mask = row_mask[:, :, None] & dimension_mask[None, None, :]
        tensor_offsets = ptr_offset(
            (
                batch,
                offsets_h[:, None, None],
                query_positions[None, :, None],
                offsets_d[None, None, :],
            ),
            QUERY_STRIDES,
        )
        query = tl.reshape(
            tl.load(query_ptr + tensor_offsets, mask=matrix_mask, other=0.0),
            (BLOCK_H * BLOCK_M, BLOCK_D),
        )
        output = tl.reshape(
            tl.load(output_ptr + tensor_offsets, mask=matrix_mask, other=0.0),
            (BLOCK_H * BLOCK_M, BLOCK_D),
        )
        grad_output = tl.reshape(
            tl.load(grad_output_ptr + tensor_offsets, mask=matrix_mask, other=0.0),
            (BLOCK_H * BLOCK_M, BLOCK_D),
        )
        flat_row_mask = tl.reshape(row_mask, (BLOCK_H * BLOCK_M,))
        lse = tl.reshape(
            tl.load(
                lse_ptr
                + ptr_offset(
                    (batch, offsets_h[:, None], query_positions[None, :]),
                    LSE_STRIDES,
                ),
                mask=row_mask,
                other=0.0,
            ),
            (BLOCK_H * BLOCK_M,),
        )
        score_tile = tl.dot(query, dot_value, input_precision="tf32x3")
        scores = tl.sum(score_tile * (dot_rows[None, :] == 0), axis=1) * SCALE
        grad_probability_tile = tl.dot(grad_output, dot_value, input_precision="tf32x3")
        grad_probabilities = tl.sum(grad_probability_tile * (dot_rows[None, :] == 0), axis=1)
        delta = tl.sum(grad_output.to(tl.float32) * output.to(tl.float32), axis=1)
        probabilities = tl.where(flat_row_mask, tl.exp(scores - lse), 0.0)
        grad_scores = probabilities * (grad_probabilities - delta)
        combined_weights = tl.cat(probabilities, grad_scores * SCALE, dim=0)
        combined_values = tl.cat(grad_output, query, dim=0)
        combined_weight_tile = tl.where(
            dot_rows[:, None] == 0,
            combined_weights[None, :],
            0.0,
        )
        grad_value = tl.dot(
            combined_weight_tile.to(query.dtype),
            combined_values,
            acc=grad_value,
            input_precision="tf32x3",
        )

    tl.store(
        grad_sparse_kv_ptr + ptr_offset((batch, head_block, sparse_index, offsets_d), GRAD_SPARSE_KV_STRIDES),
        tl.sum(grad_value * (dot_rows[:, None] == 0), axis=0),
        mask=dimension_mask,
    )


def prune_shared_dq_configs(configs, args):
    query = args.get("query_ptr")
    shared_budget = get_device_properties(query.device).shared_memory_per_block_optin if query is not None else 0
    if args["D"] == 512:
        if shared_budget < 147456:
            return prune_wide_backward_configs(configs, args)
        allowed_n = (32, 16) if args.get("WINDOW", 0) else (16,)
        return [c for c in configs if c.kwargs["BLOCK_N"] in allowed_n and c.num_warps == 4 and c.num_stages == 1]
    if "WINDOW" in args and args["WINDOW"] == 0:
        # WINDOW == 0 never executes the local loop; keep one BLOCK_N to avoid dead trials.
        return [c for c in configs if c.kwargs["BLOCK_N"] == 64]
    if args["D"] > 128 and shared_budget < 147456:
        kept = [config for config in configs if config.kwargs["BLOCK_N"] in (32, 64)]
        kept.sort(key=lambda c: c.kwargs["BLOCK_N"] != 32)
        return kept
    return [config for config in configs if config.kwargs["BLOCK_N"] in (64, 128)]


def _zero_grad_sparse_kv(_grid, args):
    """Clear the zero-initialized outputs that candidates accumulate into or partially write."""
    outputs = [args["grad_sparse_kv_ptr"], args.get("grad_sparse_rope_ptr")]
    outputs = [output for output in outputs if output is not None]

    def restore():
        for output in outputs:
            output.zero_()

    return restore


def _restore_grad_sparse_kv_and_v(_grid, args):
    """Restore every atomic output, zeros or the dense tiles' gradients, before each launch.

    With V_IS_K the key and value outputs are the same tensor.
    """
    outputs = (
        args["grad_sparse_kv_ptr"],
        args.get("grad_sparse_v_ptr"),
        args.get("grad_sparse_rope_ptr"),
    )
    unique = {id(output): output for output in outputs if output is not None}.values()
    snapshots = [(output, output.clone()) for output in unique]

    def restore():
        for output, snapshot in snapshots:
            output.copy_(snapshot)

    return restore


_bwd_dq_shared_base_key = tuning_key(
    "query_ptr",
    "H",
    "KV_HEADS",
    "V_IS_K",
    "STORE_DELTA",
    "D",
    "ROPE_DIM",
    "TOPK",
    "WINDOW",
    "HAS_CU_SEQLENS",
)


def _bwd_dq_shared_key(args):
    query = args["query_ptr"]
    return (*_bwd_dq_shared_base_key(args), get_device_properties(query.device).shared_memory_per_block_optin)


BWD_DQ_SHARED = TritonTuner(
    _gather_attn_bwd_dq_shared,
    [
        triton.Config({"BLOCK_N": block_n}, num_warps=num_warps, num_stages=1)
        for block_n in (64, 128, 32, 16)
        for num_warps in (4, 8)
    ],
    key=_bwd_dq_shared_key,
    prune=prune_shared_dq_configs,
)


def prune_grouped_dq_configs(configs, args):
    """Bound the selection tile by the top-k and the local tile by the head dimension."""
    max_block_k = max(32, triton.next_power_of_2(args["TOPK"]))
    block_ns = (64,) if args["D"] > 128 or args["WINDOW"] == 0 else (64, 128)
    return [
        config for config in configs if config.kwargs["BLOCK_K"] <= max_block_k and config.kwargs["BLOCK_N"] in block_ns
    ]


# The grouped schedule also tunes the selection tile and its software-pipelining depth.
BWD_DQ_GROUPED = TritonTuner(
    _gather_attn_bwd_dq_shared,
    [
        triton.Config(
            {"BLOCK_K": block_k, "BLOCK_N": block_n, "SPARSE_STAGES": stages},
            num_warps=num_warps,
            num_stages=1,
            maxnreg=maxnreg,
        )
        for block_k, stages in ((64, 3), (64, 2), (32, 3), (32, 2))
        for block_n in (64, 128)
        # Capping registers can fit a third 4-warp CTA per SM, worth a few spills.
        for num_warps, maxnreg in ((4, None), (4, 168), (8, None))
    ],
    key=tuning_key(
        "query_ptr",
        "H",
        "KV_HEADS",
        "V_IS_K",
        "STORE_DELTA",
        "D",
        "TOPK",
        "WINDOW",
        "HAS_CU_SEQLENS",
        "DENSE_TILE_QUERIES",
    ),
    prune=prune_grouped_dq_configs,
)


def sparse_atomic_split_k(batch: int, seq_len: int, kv_heads: int, topk: int) -> int:
    """Choose K-splits per (query, head_block): 1 when queries already saturate the GPU."""
    base_ctas = batch * seq_len * kv_heads
    if base_ctas >= 512:
        return 1
    num_k_tiles = max(1, triton.cdiv(topk, 64))
    return min(num_k_tiles, triton.cdiv(512, max(1, base_ctas)))


def sparse_atomic_grid(args: dict) -> tuple[int, int, int]:
    """Keep split_k on X; fold long query sequences onto X in slabs of grid Y."""
    queries = args["S"]
    query_slabs = triton.cdiv(queries, 65535)
    split_k = args["split_k"]
    head_blocks = args["KV_HEADS"] * triton.cdiv(args["H"] // args["KV_HEADS"], args["BLOCK_H"])
    # Batch slabbing already bounds batch * heads, hence batch * head_blocks as well.
    return (
        query_slabs * split_k,
        triton.cdiv(queries, query_slabs),
        args["query_ptr"].shape[0] * head_blocks,
    )


def sparse_atomic_wide_grid(args: dict) -> tuple[int, int, int]:
    """Grid for D=512 loop-over-H atomic dKV: one CTA per (k_tile, query, batch)."""
    queries = args["S"]
    query_slabs = triton.cdiv(queries, 65535)
    selected_tiles = triton.cdiv(args["TOPK"], args["BLOCK_K"])
    return (
        query_slabs * selected_tiles,
        triton.cdiv(queries, query_slabs),
        args["query_ptr"].shape[0],
    )


def prune_shared_atomic_configs(configs, args):
    """Prune shared-atomic tiles by head-group size, head dim, and device shared memory."""
    if args["D"] == 512:
        return prune_wide_backward_configs(configs, args)
    if "H" not in args or "KV_HEADS" not in args or "TOPK" not in args:
        return list(configs)
    query = args.get("query_ptr")
    shared_budget = get_device_properties(query.device).shared_memory_per_block_optin if query is not None else 0
    effective_d = args.get("BLOCK_D", max(16, triton.next_power_of_2(args["D"]))) + args.get("ROPE_DIM", 0)
    group = args["H"] // args["KV_HEADS"]
    max_bh = max(16, triton.next_power_of_2(group))
    max_bk = max(16, min(64, triton.next_power_of_2(args["TOPK"])))
    if effective_d > 128:
        max_bh = min(max_bh, 64 if shared_budget >= 163840 else 32)
        if shared_budget < 147456:
            max_bk = min(max_bk, 32)
    else:
        max_bh = min(max_bh, 128 if shared_budget >= 147456 else 64)
    allow_maxnreg = torch.version.hip is None
    kept = []
    for config in configs:
        bh = config.kwargs["BLOCK_H"]
        bk = config.kwargs["BLOCK_K"]
        if bh > max_bh or bk > max_bk:
            continue
        if config.maxnreg is not None:
            if not allow_maxnreg:
                continue
            # Looping over K keeps Q and dO live in registers across tiles; capping registers
            # restores 2-8 CTAs/SM occupancy to hide global atomic latency without spilling on wide D.
            expected_cap = 128 if (effective_d > 128 or bh == 128) else 64
            if config.maxnreg != expected_cap:
                continue
        kept.append(config)
    return kept or [configs[-1]]


_bwd_atomic_base_key = tuning_key(
    "query_ptr",
    "H",
    "KV_HEADS",
    "V_IS_K",
    "D",
    "ROPE_DIM",
    "TOPK",
    "HAS_CU_SEQLENS",
    "DENSE_TILE_QUERIES",
)


def _bwd_atomic_key(args):
    query = args["query_ptr"]
    return (*_bwd_atomic_base_key(args), get_device_properties(query.device).shared_memory_per_block_optin)


# Atomic configs accumulate into the same FP32 output, so it is restored between trials.
# Occupancy-capped tiles come first so pinned runs also hide global atomic latency.
BWD_DSPARSE_KV_SHARED_ATOMIC = TritonTuner(
    _gather_attn_bwd_dsparse_kv_shared_atomic,
    [
        triton.Config({"BLOCK_H": block_h, "BLOCK_K": block_k}, num_warps=num_warps, num_stages=1, maxnreg=maxnreg)
        for block_h, block_k, num_warps, maxnreg in (
            (128, 64, 8, 128),
            (128, 64, 8, None),
            (64, 64, 8, 64),
            (64, 64, 8, 128),
            (64, 64, 8, None),
            (32, 64, 8, 64),
            (32, 64, 8, 128),
            (32, 64, 8, None),
            (32, 32, 8, None),
            (16, 32, 4, 64),
            (16, 64, 8, 64),
            (16, 32, 4, 128),
            (16, 32, 4, None),
            (32, 16, 4, None),
            (16, 16, 4, None),
        )
    ],
    key=_bwd_atomic_key,
    prune=prune_shared_atomic_configs,
    reset=_restore_grad_sparse_kv_and_v,
)


def _prune_wide_atomic_configs(configs, args):
    query = args.get("query_ptr")
    shared_budget = get_device_properties(query.device).shared_memory_per_block_optin if query is not None else 0
    if shared_budget < 220000:
        return [c for c in configs if c.kwargs["BLOCK_K"] == 32 and c.kwargs["BLOCK_H"] == 32]
    return list(configs)


_bwd_wide_atomic_base_key = tuning_key("query_ptr", "H", "ROPE_DIM", "TOPK", "HAS_CU_SEQLENS")


def _bwd_wide_atomic_key(args):
    query = args["query_ptr"]
    return (*_bwd_wide_atomic_base_key(args), get_device_properties(query.device).shared_memory_per_block_optin)


BWD_DSPARSE_KV_SHARED_ATOMIC_WIDE = TritonTuner(
    _gather_attn_bwd_dsparse_kv_shared_atomic_wide,
    [
        triton.Config({"BLOCK_H": block_h, "BLOCK_K": block_k}, num_warps=num_warps, num_stages=1)
        for block_h, block_k, num_warps in (
            (32, 64, 8),
            (64, 64, 8),
            (32, 32, 4),
        )
    ],
    key=_bwd_wide_atomic_key,
    prune=_prune_wide_atomic_configs,
    reset=_restore_grad_sparse_kv_and_v,
)
# Different BLOCK_H configs write different partial slots, so stale slots are cleared.
BWD_DSPARSE_KV_SHARED = TritonTuner(
    _gather_attn_bwd_dsparse_kv_shared,
    [
        triton.Config({"BLOCK_H": block_h, "BLOCK_M": block_m}, num_warps=num_warps, num_stages=1)
        for block_h, block_m, num_warps in (
            (2, 32, 4),
            (4, 16, 4),
            (4, 32, 4),
            (4, 32, 8),
            (8, 16, 4),
            (8, 16, 8),
        )
    ],
    key=tuning_key("query_ptr", "H", "D", "TOPK"),
    reset=_zero_grad_sparse_kv,
)
