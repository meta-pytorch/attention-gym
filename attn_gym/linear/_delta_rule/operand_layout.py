# SPDX-License-Identifier: BSD-3-Clause

"""Operand checks and normalization at the boundary of the registered warpdrive operators.

The registered GDN and KDA forward operators and their fakes check their operands once
(``check_packed_forward``). The operators then pass every operand through these helpers (or
``normalize_tma_tensor`` for TMA operands), which copy only an operand whose layout the kernels
cannot address, so aligned inputs stay zero-copy. The forward launchers check nothing. This module
imports no CuTeDSL; the launchers stay lazily loaded.
"""

from __future__ import annotations

from typing import Literal

import torch
from torch import Tensor

from attn_gym._backends.cute import normalize_compact_tensor, tensor_supports_contiguous_dim
from attn_gym._cu_seqlens import validate_packed_offsets
from attn_gym.linear._delta_rule.gate import RawInputs
from attn_gym.linear._delta_rule.validation import resolve_scale
from attn_gym.linear._delta_rule.wd_support import HEAD_DIMS, IO_DTYPE_NAMES


def normalize_scalar_rows(tensor: Tensor) -> Tensor:
    """Copy unless the innermost mode is contiguous with element-aligned slice origins."""
    if tensor_supports_contiguous_dim(tensor, alignment_bytes=tensor.element_size()):
        return tensor
    return tensor.clone(memory_format=torch.contiguous_format)


def normalize_raw_inputs(raw_inputs: RawInputs | None) -> RawInputs | None:
    """Copy gate parameters that are not compact."""
    if raw_inputs is None:
        return None
    A_log, dt_bias = (normalize_compact_tensor(tensor, alignment_bytes=4) for tensor in raw_inputs[:2])
    return raw_inputs._replace(A_log=A_log, dt_bias=dt_bias)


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
    family: Literal["GDN", "KDA"],
    q: Tensor,
    k: Tensor,
    value: Tensor,
    gate: Tensor,
    beta: Tensor,
    initial_state: Tensor | None,
    cu_seqlens: Tensor,
    scale: float,
    split: bool,
    batch_invariant: bool,
    output_final_state: bool,
    device_plan: bool = False,
    raw_inputs: RawInputs | None = None,
) -> None:
    """Check a packed ``[1, T, H, D]`` forward operator call, in the operators' argument order, before
    any operand is normalized.
    GDN takes ``HEAD_DIMS``, a ``[1, T, H]`` gate and value heads that are a multiple of the query
    heads; KDA takes ``D = 128``, a gate like ``q`` and equal heads. Layouts are not checked: the
    operators copy operands the kernels cannot address. ``raw_inputs`` takes gate and beta in q's
    dtype. Reads only metadata, so the fakes run it too; the operators check the device afterwards
    (``validate_available``)."""
    if split and (initial_state is not None or output_final_state):
        raise ValueError("the split forward schedule requires a no-state call")
    if split and batch_invariant:
        raise ValueError("batch_invariant excludes the split schedules")
    if device_plan and (split or batch_invariant):
        raise ValueError("device_plan excludes batch_invariant and the split forward")
    vector_gate = family == "KDA"
    head_dims = (128,) if vector_gate else HEAD_DIMS
    q_shape, value_shape = q.shape, value.shape
    if len(q_shape) != 4 or q_shape[0] != 1 or q_shape[-1] not in head_dims:
        raise ValueError(f"q must have shape [1, T, HK, K] with K in {head_dims}, got {tuple(q_shape)}")
    _, tokens, key_heads, key_dim = q_shape
    if k.shape != q_shape:
        raise ValueError("k must match q")
    heads = value_shape[2] if len(value_shape) == 4 else 0
    if (
        value_shape != (1, tokens, heads, key_dim)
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
    dtype, device = q.dtype, q.device
    if dtype not in IO_DTYPE_NAMES or k.dtype != dtype or value.dtype != dtype:
        raise TypeError("q, k, and value must share dtype float16 or bfloat16")
    gate_dtype = torch.float32 if raw_inputs is None else dtype
    if gate.dtype != gate_dtype or beta.dtype != gate_dtype:
        raise TypeError("gate and beta must be float32, or have q's dtype with raw_inputs")
    if raw_inputs is not None and family == "GDN" and dtype != torch.bfloat16:
        raise TypeError("raw GDN inputs must be bfloat16")  # NOTE [Raw GDN inputs] in warpdrive/gdn_raw.py
    if k.device != device or value.device != device or gate.device != device or beta.device != device:
        raise ValueError("all inputs must be on q.device")
    validate_packed_offsets(cu_seqlens, device)
    if initial_state is not None:
        expected_state = (cu_seqlens.shape[0] - 1, heads, key_dim, key_dim)
        if initial_state.shape != expected_state:
            raise ValueError(f"initial_state must have shape {expected_state}, got {tuple(initial_state.shape)}")
        if initial_state.dtype != torch.float32:
            raise TypeError("initial_state must be float32")
        if initial_state.device != device:
            raise ValueError("initial_state must be on q.device")
    resolve_scale(scale, key_dim)


__all__ = [
    "check_packed_forward",
    "normalize_cu_seqlens",
    "normalize_raw_inputs",
    "normalize_saved_states",
    "normalize_scalar_rows",
]
