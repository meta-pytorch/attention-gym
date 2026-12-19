# SPDX-License-Identifier: BSD-3-Clause

"""Validated KDA launchers over the v1.30 kernels, including paged recurrent state."""

from __future__ import annotations

import torch

from attn_gym._backends.arch import (
    SM100_KERNELS_REQUIREMENT,
    device_runs_sm100_kernels,
)
from attn_gym._backends.cute import tensor_supports_contiguous_dim, tensor_supports_tma
from attn_gym._cu_seqlens import validate_packed_offsets
from attn_gym.linear._delta_rule.paged_state import PagedState
from attn_gym.linear._delta_rule.validation import resolve_scale
from attn_gym.linear._delta_rule.wd_support import KDA_QKV_ALIGNMENT

from ..drivers.kda import OPERAND_ALIGNMENT, PagedForward, kda_forward

_SUPPORTED_IO_DTYPES = (torch.float16, torch.bfloat16)


def validate_available(q: torch.Tensor) -> None:
    """Validate the device contract without launching asynchronous work."""
    if not q.is_cuda:
        raise ValueError("the warpdrive KDA backend requires CUDA tensors")
    if not device_runs_sm100_kernels(q.device):
        raise ValueError(f"the warpdrive KDA backend requires {SM100_KERNELS_REQUIREMENT}")


def _validate_operands(
    q: torch.Tensor,
    k: torch.Tensor,
    value: torch.Tensor,
    gate: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.Tensor,
    *,
    paged: bool,
    bounded_gate: tuple[torch.Tensor, torch.Tensor, float] | None,
    beta_sigmoid: bool,
) -> None:
    """Check the device, shapes, dtypes and layouts the kernels read the operands in."""
    validate_available(q)
    if q.ndim != 4 or q.shape[0] != 1 or q.shape[-1] != 128:
        raise ValueError("q must have shape [1, T, H, 128]")
    if k.shape != q.shape or gate.shape != q.shape:
        raise ValueError("k and gate must match q")
    if value.shape != q.shape:
        raise ValueError("value must match q")
    if beta.shape != q.shape[:3]:
        raise ValueError("beta must have shape [1, T, H]")
    if q.dtype not in _SUPPORTED_IO_DTYPES or k.dtype != q.dtype or value.dtype != q.dtype:
        raise TypeError("q, k, and value must share dtype float16 or bfloat16")
    raw = (torch.float32, q.dtype)
    if gate.dtype not in (raw if bounded_gate else raw[:1]) or beta.dtype not in (raw if beta_sigmoid else raw[:1]):
        raise TypeError("gate and beta must be float32, or in q's dtype when transformed")
    inputs = (q, k, value, gate, beta)
    if any(not tensor.is_cuda for tensor in inputs):
        raise ValueError("all inputs must be CUDA tensors")
    if any(tensor.device != q.device for tensor in inputs[1:]):
        raise ValueError("all inputs must be on q.device")
    if not paged:
        if any(not tensor_supports_tma(tensor) for tensor in (q, k, value, gate)):
            raise TypeError("q, k, value, and gate require a TMA-compatible inner mode")
    else:
        if not tensor_supports_tma(gate):
            raise TypeError("gate requires a TMA-compatible inner mode")
        if any(not tensor_supports_contiguous_dim(t, alignment_bytes=KDA_QKV_ALIGNMENT) for t in (q, k, value)):
            raise TypeError(f"q, k and value require contiguous, {KDA_QKV_ALIGNMENT}-byte aligned rows")
    if not tensor_supports_contiguous_dim(beta, alignment_bytes=beta.element_size()):
        raise TypeError("beta requires a contiguous, element-aligned inner mode")
    validate_packed_offsets(cu_seqlens, q.device)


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
    fastmath: bool = True,
    intra_chunk_dtypes: str,
    nonempty: bool = False,
    batch_invariant: bool = False,
    exact_recompute: bool = False,
    entry_states: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    bounded_gate: tuple[torch.Tensor, torch.Tensor, float] | None = None,
    beta_sigmoid: bool = False,
    qk_l2norm: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Validate and launch one packed forward invocation.

    ``split`` enables the forgetting-horizon work table: long sequences are cut where the gate has
    saturated and each cut item rebuilds its entry state from zero over a warmup window, so it is
    approximate and only offered for calls without recurrent state. ``fastmath=False`` selects
    the non-flushing gate exponentials. ``intra_chunk_dtypes`` selects the operand precision
    (``KernelOptions``). ``nonempty`` promises that every sequence holds a token (dense
    batches), so the final state needs no seeding for empty sequences. ``batch_invariant`` skips
    piece chains and shared KDA prep; it does not forbid splitting the value dimension.
    ``exact_recompute`` keeps the plan to the kernels the backward recomputes (``kda_forward``).
    ``entry_states`` receives the piece entry states a chain backward reads (NOTE [Piece entry
    states] in ``drivers.kda``). ``out`` holds optional validated ``[T, H, V]`` output rows
    (``paged_output_rows``). ``bounded_gate``, ``beta_sigmoid`` and ``qk_l2norm`` select the driver's fused
    input transforms, which also take a raw gate or beta logits in the Q/K/V dtype.
    """
    paged_state = state if isinstance(state, PagedState) else None
    if split and (state is not None or output_final_state):
        raise ValueError("the split forward schedule requires a no-state call")
    if split and batch_invariant:
        raise ValueError("batch_invariant excludes the split schedules")
    initial_state = paged_state.cache if paged_state is not None else state
    scale = resolve_scale(scale, q.shape[-1])
    _validate_operands(
        q,
        k,
        value,
        gate,
        beta,
        cu_seqlens,
        paged=paged_state is not None,
        bounded_gate=bounded_gate,
        beta_sigmoid=beta_sigmoid,
    )
    heads = q.shape[2]
    num_sequences = cu_seqlens.shape[0] - 1
    if paged_state is not None:
        if output_final_state:
            raise ValueError("paged state advances the pool in place; drop output_final_state")
    elif initial_state is not None:
        expected_state = (num_sequences, heads, 128, 128)
        if initial_state.shape != expected_state or initial_state.dtype != torch.float32:
            raise TypeError(f"initial_state must be float32 with shape {expected_state}")
        if not initial_state.is_cuda or initial_state.device != q.device:
            raise ValueError("initial_state must be on the input CUDA device")
        if not tensor_supports_tma(initial_state):
            raise TypeError("initial_state requires a TMA-compatible inner mode")
    if output_final_state and initial_state is None:
        raise ValueError("output_final_state requires an initial_state buffer")

    output, final_state = kda_forward(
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
        fastmath=fastmath,
        intra_chunk_dtypes=intra_chunk_dtypes,
        nonempty=nonempty,
        batch_invariant=batch_invariant,
        exact_recompute=exact_recompute,
        entry_states=entry_states,
        out=out,
        bounded_gate=bounded_gate,
        beta_sigmoid=beta_sigmoid,
        qk_l2norm=qk_l2norm,
    )
    return output.unsqueeze(0), final_state


def plan_paged_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    value: torch.Tensor,
    gate: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.Tensor,
    state: PagedState,
    *,
    intra_chunk_dtypes: str,
    batch_invariant: bool,
    out: torch.Tensor | None,
    bounded_gate: tuple[torch.Tensor, torch.Tensor, float] | None,
    beta_sigmoid: bool,
    qk_l2norm: bool,
) -> PagedForward:
    """Validate a paged ``run_forward`` and build its driver launch without launching it. ``out``
    holds the output rows the calls write, or ``None`` for fresh outputs. Raises ``ValueError``,
    before allocating anything, unless the kernels read the operands as given: in their dtypes and
    layouts, at the bases ``kda_forward`` keeps."""
    with torch.cuda.device(q.device):
        try:
            _validate_operands(
                q, k, value, gate, beta, cu_seqlens, paged=True, bounded_gate=bounded_gate, beta_sigmoid=beta_sigmoid
            )
        except TypeError as error:
            raise ValueError(f"planned operands must run without a cast or copy: {error}") from error
        operands = (q, k, value, gate, beta, cu_seqlens)
        if any(tensor.data_ptr() % alignment for tensor, alignment in zip(operands, OPERAND_ALIGNMENT)):
            raise ValueError("planned operands need the base alignment the kernels assume")
        return PagedForward(
            q[0],
            k[0],
            value[0],
            gate[0],
            beta[0],
            value.new_empty(value.shape[1:]) if out is None else out,
            cu_seqlens,
            state.cache,
            state.indices,
            state.byte_mask,
            state.checkpoints,
            intra_chunk_dtypes=intra_chunk_dtypes,
            fastmath=True,
            batch_invariant=batch_invariant,
            bounded_gate=bounded_gate,
            beta_sigmoid=beta_sigmoid,
            qk_l2norm=qk_l2norm,
        )


def run_forward(q: torch.Tensor, *args, **kwargs) -> tuple[torch.Tensor, torch.Tensor | None]:
    """``run_forward_on_current_device`` under the input tensor's CUDA device guard."""
    if not q.is_cuda:
        raise ValueError("q must be a CUDA tensor")
    with torch.cuda.device(q.device):
        return run_forward_on_current_device(q, *args, **kwargs)


__all__ = ["plan_paged_forward", "run_forward", "validate_available"]
