# SPDX-License-Identifier: BSD-3-Clause

"""Torch launcher for the scalar-GDN warpdrive forward."""

from __future__ import annotations

import torch

from attn_gym._backends.arch import SM100_KERNELS_REQUIREMENT, runs_sm100_kernels
from attn_gym._backends.cute import tensor_supports_contiguous_dim, tensor_supports_tma
from attn_gym._backends.cute.utils import get_device_properties
from attn_gym.linear._delta_rule.paged_state import PagedState
from attn_gym.linear._delta_rule.validation import resolve_scale
from attn_gym.linear._delta_rule.warpdrive.drivers.gdn import gdn_forward
from attn_gym.linear._delta_rule.wd_support import HEAD_DIMS

_SUPPORTED_IO_DTYPES = (torch.float16, torch.bfloat16)


def validate_available(q: torch.Tensor) -> None:
    """Validate the scalar-GDN device contract without launching work."""
    if not q.is_cuda:
        raise ValueError("the warpdrive GDN backend requires CUDA tensors")
    properties = get_device_properties(q.device)
    if not runs_sm100_kernels((properties.major, properties.minor)):
        raise ValueError(f"the warpdrive GDN backend requires {SM100_KERNELS_REQUIREMENT}")


def run_forward_on_current_device(
    q: torch.Tensor,
    k: torch.Tensor,
    value: torch.Tensor,
    gate: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.Tensor,
    state: torch.Tensor | PagedState | None,
    *,
    scale: float | None,
    output_final_state: bool,
    split: bool = False,
    batch_invariant: bool = False,
    nonempty: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Validate and launch one packed scalar-GDN forward.

    A ``PagedState`` is advanced in place and produces no separate final state. ``split``
    enables the approximate forgetting-horizon work table (see ``work_tables.py``)
    and is available only without recurrent state. ``batch_invariant`` instead scans whole
    sequences; value tiles may split without changing a sequence's bits. ``nonempty``
    promises that every sequence has tokens (see ``gdn_forward``).
    """
    if split and (state is not None or output_final_state):
        raise ValueError("the split forward schedule requires a no-state call")
    if split and batch_invariant:
        raise ValueError("batch_invariant excludes the split schedules")
    paged_state = state if isinstance(state, PagedState) else None
    initial_state = paged_state.cache if paged_state is not None else state
    scale = resolve_scale(scale, q.shape[-1])
    validate_available(q)
    if q.ndim != 4 or q.shape[0] != 1 or q.shape[-1] not in HEAD_DIMS:
        raise ValueError(f"q must have shape [1, T, HK, K] with K in {HEAD_DIMS}")
    if k.shape != q.shape:
        raise ValueError("k must match q")
    _, tokens, key_heads, key_dim = q.shape
    if value.ndim != 4 or value.shape[:2] != (1, tokens) or value.shape[-1] != key_dim:
        raise ValueError(f"value must have shape [1, T, H, {key_dim}]")
    heads = value.shape[2]
    if heads % key_heads:
        raise ValueError("value heads must be a positive multiple of query/key heads")
    if gate.shape != (1, tokens, heads) or beta.shape != gate.shape:
        raise ValueError("gate and beta must have shape [1, T, H]")
    if q.dtype not in _SUPPORTED_IO_DTYPES or k.dtype != q.dtype or value.dtype != q.dtype:
        raise TypeError("q, k, and value must share dtype float16 or bfloat16")
    if gate.dtype != torch.float32 or beta.dtype != torch.float32:
        raise TypeError("gate and beta must be float32")

    inputs = (q, k, value, gate, beta)
    if any(not tensor.is_cuda for tensor in inputs):
        raise ValueError("all inputs must be CUDA tensors")
    if any(tensor.device != q.device for tensor in inputs[1:]):
        raise ValueError("all inputs must be on q.device")
    if any(not tensor_supports_tma(tensor) for tensor in (q, k, value)):
        raise TypeError("q, k, and value require a TMA-compatible inner mode")
    if any(
        not tensor_supports_contiguous_dim(tensor, alignment_bytes=4) for tensor in (gate, beta)
    ):
        raise TypeError("gate and beta require a contiguous, element-aligned head mode")
    if (
        cu_seqlens.ndim != 1
        or cu_seqlens.shape[0] < 2
        or cu_seqlens.dtype != torch.int32
        or not cu_seqlens.is_contiguous()
        or not cu_seqlens.is_cuda
        or cu_seqlens.device != q.device
        or cu_seqlens.data_ptr() % 8
    ):
        raise TypeError("cu_seqlens must be aligned contiguous int32 on q.device")

    num_sequences = cu_seqlens.shape[0] - 1
    if paged_state is not None:
        if output_final_state:
            raise ValueError("paged state advances the pool in place; drop output_final_state")
    elif initial_state is not None:
        expected_state = (num_sequences, heads, key_dim, key_dim)
        if initial_state.shape != expected_state or initial_state.dtype != torch.float32:
            raise TypeError(f"initial_state must be float32 with shape {expected_state}")
        if not initial_state.is_cuda or initial_state.device != q.device:
            raise ValueError("initial_state must be on q.device")
        if not tensor_supports_tma(initial_state):
            raise TypeError("initial_state requires a TMA-compatible inner mode")
    output, final_state = gdn_forward(
        q[0],
        k[0],
        value[0],
        gate[0],
        beta[0],
        cu_seqlens,
        scale=scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
        split=split,
        state_indices=None if paged_state is None else paged_state.indices,
        has_initial_state=None if paged_state is None else paged_state.byte_mask,
        state_checkpoints=None if paged_state is None else paged_state.checkpoints,
        batch_invariant=batch_invariant,
        nonempty=nonempty,
    )
    return output.unsqueeze(0), final_state


def run_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    value: torch.Tensor,
    gate: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.Tensor,
    state: torch.Tensor | PagedState | None,
    *,
    scale: float | None,
    output_final_state: bool,
    split: bool = False,
    batch_invariant: bool = False,
    nonempty: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Launch under the input tensor's CUDA device guard."""
    if not q.is_cuda:
        raise ValueError("q must be a CUDA tensor")
    with torch.cuda.device(q.device):
        return run_forward_on_current_device(
            q,
            k,
            value,
            gate,
            beta,
            cu_seqlens,
            state,
            scale=scale,
            output_final_state=output_final_state,
            split=split,
            batch_invariant=batch_invariant,
            nonempty=nonempty,
        )


__all__ = ["run_forward", "validate_available"]
