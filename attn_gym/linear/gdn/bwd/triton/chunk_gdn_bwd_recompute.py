"""Backward-only recomputation for scalar chunk GDN."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from attn_gym._backends.triton.utils import launch_addressed, offset_strides, ptr_offset
from attn_gym.linear._delta_rule.triton.chunk_scheduler import (
    RaggedChunkMetadata,
    load_ragged_chunk_count,
    load_ragged_chunk_work,
)


@triton.heuristics({"IS_VARLEN": lambda args: args["cu_seqlens"] is not None})
@triton.jit(do_not_specialize=["T", "num_sequences"])
def chunk_gdn_recompute_aqk_kernel(
    q,
    k,
    q_stride_t,
    k_stride_t,
    cumulative_gate,
    aqk,
    cu_seqlens,
    chunk_offsets,
    scale,
    T,
    num_sequences,
    H: tl.constexpr,
    G: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_INT64_OFFSETS: tl.constexpr,
):
    """Recompute causal scalar-decayed QK without reciprocal gate factors."""
    q_strides = offset_strides((q_stride_t, K, 1), USE_INT64_OFFSETS)
    k_strides = offset_strides((k_stride_t, K, 1), USE_INT64_OFFSETS)
    gate_strides = offset_strides((H, 1), USE_INT64_OFFSETS)
    aqk_strides = offset_strides((H * BT, BT, 1), USE_INT64_OFFSETS)
    chunk = tl.program_id(0)
    head = tl.program_id(1)
    if USE_INT64_OFFSETS:
        chunk = chunk.to(tl.int64)
    qk_head = head // G
    row = tl.arange(0, BT)
    column = tl.arange(0, BT)
    if IS_VARLEN:
        if chunk >= load_ragged_chunk_count(chunk_offsets, num_sequences):
            return
        _sequence, _local_chunk, token_start, valid_tokens = load_ragged_chunk_work(
            cu_seqlens, chunk_offsets, chunk, num_sequences, BT
        )
        token = token_start + row
        token_mask = row < valid_tokens
    else:
        token = chunk * BT + row
        token_mask = row < BT
        valid_tokens = BT

    qk = tl.zeros((BT, BT), dtype=tl.float32)
    for key_block in range(0, K, BK):
        feature = key_block + tl.arange(0, BK)
        q_offset = ptr_offset((token[:, None], qk_head, feature[None, :]), q_strides)
        k_offset = ptr_offset((token[:, None], qk_head, feature[None, :]), k_strides)
        q_tile = tl.load(
            q + q_offset,
            mask=token_mask[:, None],
            other=0.0,
        )
        k_tile = tl.load(
            k + k_offset,
            mask=token_mask[:, None],
            other=0.0,
        )
        qk += tl.dot(q_tile, tl.trans(k_tile))

    gate = tl.load(
        cumulative_gate + ptr_offset((token, head), gate_strides),
        mask=token_mask,
        other=0.0,
    ).to(tl.float32)
    gate_delta = gate[:, None] - gate[None, :]
    causal = (
        (row[:, None] >= column[None, :])
        & (row[:, None] < valid_tokens)
        & (column[None, :] < valid_tokens)
    )
    decay = tl.where(causal, tl.exp2(tl.where(causal, gate_delta, 0.0)), 0.0)
    output_offset = ptr_offset((token[:, None], head, column[None, :]), aqk_strides)
    tl.store(
        aqk + output_offset,
        tl.where(causal, qk * decay * scale, 0.0),
        mask=token_mask[:, None],
    )


def chunk_gdn_recompute_aqk(
    q: torch.Tensor,
    k: torch.Tensor,
    cumulative_gate: torch.Tensor,
    scale: float,
    metadata: RaggedChunkMetadata | None,
) -> torch.Tensor:
    """Recompute dense or packed BT64 Aqk for staged reverse summaries."""
    if metadata is not None:
        metadata.validate_chunk_size(64)
    batch, tokens, key_heads, key_dim = q.shape
    heads = cumulative_gate.shape[2]
    if batch != 1 or key_dim not in (64, 128) or k.shape != q.shape:
        raise ValueError(
            "fused chunk GDN Aqk recompute requires B=1, matching Q/K, and K in {64, 128}"
        )
    if metadata is None:
        if tokens % 64:
            raise ValueError("dense fused chunk GDN Aqk recompute requires complete BT64 chunks")
        chunks = tokens // 64
        cu_seqlens = chunk_offsets = None
        num_sequences = 0
    else:
        chunks = metadata.capacity
        cu_seqlens, chunk_offsets = metadata.cu_seqlens, metadata.chunk_offsets
        num_sequences = cu_seqlens.shape[0] - 1

    aqk = torch.empty(batch, tokens, heads, 64, dtype=q.dtype, device=q.device)
    launch_addressed(
        chunk_gdn_recompute_aqk_kernel[(chunks, heads)],
        q,
        k,
        q.stride(1),
        k.stride(1),
        cumulative_gate,
        aqk,
        cu_seqlens,
        chunk_offsets,
        scale,
        tokens,
        num_sequences,
        H=heads,
        G=heads // key_heads,
        K=key_dim,
        BT=64,
        BK=32,
        num_warps=8,
        num_stages=2,
    )
    return aqk


__all__ = ["chunk_gdn_recompute_aqk"]
