"""Triton index construction for the native warpdrive sparse MLA gather-attention adapter."""

import torch
import triton
import triton.language as tl
from torch import Tensor

from attn_gym._backends.device import on_tensor_device
from attn_gym._backends.triton.utils import _document_ids, launch_addressed, ptr_offset
from attn_gym.utils import cdiv


# num_documents keeps its == 1 specialization, which folds the document search away. The
# batch stride keeps its alignment hint, which vectorizes the index loads; that hint is stable
# only when top-k is a multiple of 16, otherwise the stride changes class with T.
@triton.jit(
    do_not_specialize=["num_candidates", "T", "window", "out_k"],
    do_not_specialize_on_alignment=["num_documents"],
)
def _build_gather_indices_kernel(
    Indices,
    GatherIndices,
    CuQ,
    CuK,
    num_documents,
    num_candidates,
    T,
    K: tl.constexpr,
    stride_b,
    stride_t,
    stride_k,
    window,
    out_k,
    PACKED: tl.constexpr,
    HAS_LOCAL: tl.constexpr,
    USE_INT64_OFFSETS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    query = tl.program_id(0)
    tile = tl.program_id(1)
    batch = tl.program_id(2)
    if USE_INT64_OFFSETS:
        query = query.to(tl.int64)
        tile = tile.to(tl.int64)
        batch = batch.to(tl.int64)
        window = window.to(tl.int64)
        out_k = out_k.to(tl.int64)
    row = batch * T + query
    start = 0
    query_end = T
    sparse_start = 0
    sparse_end = num_candidates
    if PACKED:
        document = _document_ids(CuQ, query, num_documents, USE_INT64_OFFSETS)
        offset = document.to(tl.int64) if USE_INT64_OFFSETS else document
        start = tl.load(CuQ + offset)
        query_end = tl.load(CuQ + offset + 1, document < num_documents, T)
        sparse_start = tl.load(CuK + offset)
        sparse_end = tl.load(CuK + tl.minimum(offset + 1, num_documents))
    slot = tile * BLOCK + tl.arange(0, BLOCK)
    local_position = query - window + 1 + slot
    local_valid = (slot < window) & (local_position >= start)
    index = tl.load(
        Indices + ptr_offset((batch, query, slot - window), (stride_b, stride_t, stride_k)),
        (slot >= window) & (slot < window + K),
        -1,
    )
    sparse_valid = (index >= 0) & (index < sparse_end - sparse_start)
    sparse_position = tl.where(sparse_valid, index, 0) + (query_end - start if HAS_LOCAL else 0)
    sparse_position = tl.where(sparse_valid, sparse_position, -1)
    combined = tl.where(slot < window, tl.where(local_valid, local_position - start, -1), sparse_position)
    tl.store(GatherIndices + row * out_k + slot, combined, slot < out_k)


def build_gather_indices(
    kv_indices: Tensor,
    cu_seqlens: Tensor | None,
    cu_seqlens_k: Tensor | None,
    sliding_window_size: int,
    sparse_kv_len: int,
    *,
    has_local: bool = True,
) -> Tensor:
    """Build CuTe MLA's padded indices relative to each document's [local KV; sparse KV] pool.

    Each row lists its document-clipped sliding window, then sparse selections after
    local KV, padded to a multiple of 128 with -1.
    """
    batch, tokens, topk = kv_indices.shape
    kv_tokens = sparse_kv_len + (tokens if has_local else 0)
    if max(tokens, kv_tokens) >= 2**31:
        raise ValueError("Query and combined KV capacity must fit in int32 CuTe MLA lengths.")
    slots = cdiv(max(sliding_window_size + topk, 1), 128) * 128
    indices = kv_indices.new_empty((batch, tokens, slots), dtype=torch.int32)
    if batch * tokens == 0:
        return indices
    with on_tensor_device(kv_indices):
        launch_addressed(
            _build_gather_indices_kernel[(tokens, cdiv(slots, 256), batch)],
            kv_indices,
            indices,
            cu_seqlens,
            cu_seqlens_k,
            0 if cu_seqlens is None else cu_seqlens.numel() - 1,
            sparse_kv_len,
            tokens,
            topk,
            *kv_indices.stride(),
            sliding_window_size,
            slots,
            cu_seqlens is not None,
            has_local,
            BLOCK=256,
            num_warps=4,
        )
    return indices
