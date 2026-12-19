# SPDX-License-Identifier: BSD-3-Clause

"""Operand checks and normalization at the boundary of the registered warpdrive operators.

The registered GDN and KDA forward operators check their operands once (``check_packed_forward``)
and pass every operand through these helpers (or ``normalize_tma_tensor`` for TMA operands),
which copy only an operand whose layout the kernels cannot address, so aligned inputs stay
zero-copy. The launchers below them check nothing. This module imports no CuTeDSL; the launchers
stay lazily loaded.
"""

from __future__ import annotations

from collections.abc import Collection

import torch
from torch import Tensor

from attn_gym._backends.cute import normalize_compact_tensor, tensor_supports_contiguous_dim
from attn_gym.linear._delta_rule.validation import resolve_scale
from attn_gym.linear._delta_rule.wd_support import validate_warpdrive_device

_IO_DTYPES = (torch.float16, torch.bfloat16)


def normalize_scalar_rows(tensor: Tensor) -> Tensor:
    """Copy unless the innermost mode is contiguous with element-aligned slice origins."""
    if tensor_supports_contiguous_dim(tensor, alignment_bytes=tensor.element_size()):
        return tensor
    return tensor.clone(memory_format=torch.contiguous_format)


def normalize_cu_seqlens(cu_seqlens: Tensor) -> Tensor:
    """Copy packed offsets unless they are contiguous and 8-byte aligned."""
    if cu_seqlens.is_contiguous() and cu_seqlens.data_ptr() % 8 == 0:
        return cu_seqlens
    return cu_seqlens.clone(memory_format=torch.contiguous_format)


def normalize_saved_states(states: Tensor | None) -> Tensor | None:
    """Copy the piece states a forward saved for its backward unless they are compact rows: a
    saved-tensor hook may restore other strides. Only for operator inputs; the forward's own
    output buffer must stay the tensor the kernels write."""
    if states is None:
        return None
    return normalize_compact_tensor(states, alignment_bytes=16)


def check_packed_forward(
    q: Tensor,
    k: Tensor,
    value: Tensor,
    gate: Tensor,
    beta: Tensor,
    cu_seqlens: Tensor,
    initial_state: Tensor | None,
    *,
    scale: float | None,
    split: bool,
    batch_invariant: bool,
    output_final_state: bool,
    head_dims: Collection[int],
    vector_gate: bool,
    family: str,
) -> float:
    """Check a packed ``[1, T, H, D]`` forward operator call before any operand is normalized and
    return its resolved scale. GDN (``vector_gate=False``) takes a ``[1, T, H]`` gate and value
    heads that are a multiple of the query heads; KDA takes a gate like ``q`` and equal heads.
    Layouts are not checked: the operators copy operands the kernels cannot address. The public
    operations guarantee all of it before their eager calls skip the dispatcher
    (``attn_gym._backends.dispatch.runs_eagerly``)."""
    if split and (initial_state is not None or output_final_state):
        raise ValueError("the split forward schedule requires a no-state call")
    if split and batch_invariant:
        raise ValueError("batch_invariant excludes the split schedules")
    if q.ndim != 4 or q.shape[0] != 1 or q.shape[-1] not in head_dims:
        raise ValueError(f"q must have shape [1, T, HK, K] with K in {tuple(head_dims)}, got {tuple(q.shape)}")
    _, tokens, key_heads, key_dim = q.shape
    if k.shape != q.shape:
        raise ValueError("k must match q")
    heads = value.shape[2] if value.ndim == 4 else 0
    if (
        value.shape != (1, tokens, heads, key_dim)
        or not heads
        or not key_heads
        or heads % key_heads
        or (vector_gate and heads != key_heads)
    ):
        relation = "equal to" if vector_gate else "a positive multiple of"
        raise ValueError(f"value must have shape [1, T, H, {key_dim}] with H {relation} the {key_heads} query heads")
    gate_shape = (1, tokens, heads, key_dim) if vector_gate else (1, tokens, heads)
    if gate.shape != gate_shape or beta.shape != (1, tokens, heads):
        raise ValueError(f"gate must have shape {gate_shape} and beta [1, T, H]")
    if q.dtype not in _IO_DTYPES or k.dtype != q.dtype or value.dtype != q.dtype:
        raise TypeError("q, k, and value must share dtype float16 or bfloat16")
    if gate.dtype != torch.float32 or beta.dtype != torch.float32:
        raise TypeError("gate and beta must be float32")
    if any(tensor.device != q.device for tensor in (k, value, gate, beta)):
        raise ValueError("all inputs must be on q.device")
    # Not the layout: the operators compact strided offsets (``normalize_cu_seqlens``).
    if cu_seqlens.ndim != 1 or cu_seqlens.numel() < 2:
        raise ValueError("cu_seqlens must have shape [num_sequences + 1]")
    if cu_seqlens.dtype != torch.int32:
        raise ValueError(f"cu_seqlens must be int32, got {cu_seqlens.dtype}")
    if cu_seqlens.device != q.device:
        raise ValueError(f"cu_seqlens must be on the same device as the input ({q.device})")
    if initial_state is not None:
        expected_state = (cu_seqlens.shape[0] - 1, heads, key_dim, key_dim)
        if initial_state.shape != expected_state or initial_state.dtype != torch.float32:
            raise TypeError(f"initial_state must be float32 with shape {expected_state}")
        if initial_state.device != q.device:
            raise ValueError("initial_state must be on q.device")
    validate_warpdrive_device(q, family)
    return resolve_scale(scale, key_dim)


__all__ = [
    "check_packed_forward",
    "normalize_cu_seqlens",
    "normalize_saved_states",
    "normalize_scalar_rows",
]
