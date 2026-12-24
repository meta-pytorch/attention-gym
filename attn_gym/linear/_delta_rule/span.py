# Copyright (c) 2025 Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Span preparation shared by the staged KDA and GDN primitives."""

from __future__ import annotations

from typing import NamedTuple

import torch

from attn_gym._backends.cute import normalize_compact_tensor, normalize_tma_rows
from attn_gym.linear._delta_rule.chunk_schedule import (
    RaggedChunkMetadata,
    prepare_ragged_chunk_metadata,
)
from attn_gym.linear._delta_rule.constants import DEFAULT_CHUNK_SIZE as CHUNK_SIZE
from attn_gym.linear._delta_rule.validation import resolve_scale


def requires_packing(batch: int, tokens: int, packed_only: bool) -> bool:
    """Whether a dense Triton call must run packed: the dense path takes one row of whole chunks.

    ``packed_only`` asks for the packed kernels anyway. The dense ones can round gradients
    differently, which batch invariance forbids, and have no persistent grid.
    """
    return packed_only or batch != 1 or tokens % CHUNK_SIZE != 0


def dense_cu_seqlens(batch: int, tokens: int, device: torch.device) -> torch.Tensor:
    """Pack equal-length dense sequences into the int32 boundary ABI."""
    if batch * tokens > torch.iinfo(torch.int32).max:
        raise ValueError("dense token count must fit int32 packed offsets")
    return torch.arange(0, batch * tokens + 1, tokens, dtype=torch.int32, device=device)


def pack_dense_batch(
    *tensors: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    """Flatten dense ``[B, T, ...]`` tensors into one packed row.

    Returns ``(cu_seqlens, *packed)`` with one logical sequence per batch row so
    a partial chunk never reads into the next sequence.
    """
    batch, tokens = tensors[0].shape[:2]
    cu_seqlens = dense_cu_seqlens(batch, tokens, tensors[0].device)
    if batch == 1:  # already one packed row: skip a host-side view per tensor
        return cu_seqlens, *tensors
    return cu_seqlens, *(tensor.reshape(1, batch * tokens, *tensor.shape[2:]) for tensor in tensors)


class PreparedSpan(NamedTuple):
    """Normalized operands and chunk schedule of one ``B=1`` span."""

    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    beta: torch.Tensor  # FP32, compact
    metadata: RaggedChunkMetadata | None  # None on the dense path
    cu_seqlens: torch.Tensor | None
    chunk_offsets: torch.Tensor | None
    scale: float


def prepare_span(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    *,
    cu_seqlens: torch.Tensor | None,
    scale: float | None,
    packed_only: bool = False,
) -> PreparedSpan:
    """Normalize the operands of a ``B=1`` span and build its chunk schedule.

    Partial chunks and ``packed_only`` spans run as packed sequences (``requires_packing``). For an
    invariant span this keeps a standalone full chunk on the same lowering as a chunk with neighbors.
    """
    tokens = q.shape[1]
    if cu_seqlens is None and requires_packing(1, tokens, packed_only):
        cu_seqlens = dense_cu_seqlens(1, tokens, q.device)
    q, k, v, beta, scale = normalize_span(q, k, v, beta, scale=scale)
    metadata = None if cu_seqlens is None else prepare_ragged_chunk_metadata(cu_seqlens, tokens, CHUNK_SIZE)
    return PreparedSpan(
        q,
        k,
        v,
        beta,
        metadata,
        None if metadata is None else metadata.cu_seqlens,
        None if metadata is None else metadata.chunk_offsets,
        scale,
    )


def normalize_span(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    *,
    scale: float | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """``prepare_span``'s operand normalization without the chunk schedule, for a backend that
    builds its own: ``(q, k, v, beta, scale)`` with FP32 compact ``beta``."""
    if q.shape[0] != 1:
        raise ValueError("staged primitives require B=1; pack sequences with cu_seqlens")
    q, k, v = (normalize_tma_rows(tensor) for tensor in (q, k, v))
    return q, k, v, normalize_compact_tensor(beta.float()), resolve_scale(scale, q.shape[-1])


def normalize_backward_span(
    v: torch.Tensor, key_dim: int, d_output: torch.Tensor | None, scale: float
) -> tuple[torch.Tensor, float]:
    """A staged backward's ``(d_output, scale)`` for the saved values ``v``: a compact
    ``d_output`` of ``v``'s shape, dtype and device (zeros when None) and the validated forward
    scale, checked before either backward route launches anything."""
    if d_output is None:
        d_output = torch.zeros_like(v)
    elif d_output.shape != v.shape or d_output.device != v.device:
        raise ValueError(f"d_output must have shape {tuple(v.shape)} on {v.device}")
    else:
        d_output = normalize_compact_tensor(d_output.to(v.dtype))
    return d_output, resolve_scale(float(scale), key_dim)


def zero_state(q: torch.Tensor, v: torch.Tensor, cu_seqlens: torch.Tensor | None) -> torch.Tensor:
    """FP32 ``[N, HV, V, K]`` zeros, one per packed sequence (per batch row when dense)."""
    sequences = q.shape[0] if cu_seqlens is None else cu_seqlens.shape[0] - 1
    return q.new_zeros(sequences, v.shape[2], v.shape[-1], q.shape[-1], dtype=torch.float32)
