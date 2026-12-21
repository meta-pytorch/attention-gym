# SPDX-License-Identifier: BSD-3-Clause

"""Autograd integration for the optional scalar-GDN warpdrive implementation."""

from __future__ import annotations

from functools import partial

import torch
from torch import Tensor

from attn_gym._backends.dispatch import runs_eagerly
from attn_gym.linear._delta_rule.replay import replay_paged_chunk_forward
from attn_gym.linear._delta_rule.span import pack_dense_batch
from attn_gym.linear._delta_rule.state_checkpoints import state_checkpoint_op_args
from attn_gym.linear._delta_rule.validation import require_inference_only, tracks_grad
from attn_gym.linear._delta_rule.wd_support import HEAD_DIMS, IO_DTYPE_NAMES
from attn_gym.linear._delta_rule.wd_support import entry_state_rows as _entry_state_rows
from attn_gym.linear.gdn.impl.warpdrive_ops import (
    chunk_gdn_warpdrive_packed_bwd_op,
    chunk_gdn_warpdrive_packed_bwd_with_state_op,
    chunk_gdn_warpdrive_packed_fwd_op,
    chunk_gdn_warpdrive_packed_fwd_paged_op,
    packed_fwd_cuda,
    packed_fwd_paged_cuda,
    validate_warpdrive_available,
)
from attn_gym.linear.types import ReplayState, StateCheckpoints


def validate_warpdrive_constraints(q: Tensor, k: Tensor, value: Tensor) -> None:
    """Validate the Q/K/V dtypes and head dimensions the scalar-GDN warpdrive kernels support.

    ``chunk_gdn`` casts gate, beta, and entry states to FP32 before dispatch
    (``cast_to_kernel_dtypes``), and the registered operators copy operands their launchers
    cannot address.
    """
    if q.shape[-1] != value.shape[-1] or q.shape[-1] not in HEAD_DIMS:
        raise ValueError(f"the warpdrive GDN backend requires K=V in {HEAD_DIMS}")
    if q.dtype not in IO_DTYPE_NAMES or k.dtype != q.dtype or value.dtype != q.dtype:
        raise TypeError("q, k, and value must share dtype float16 or bfloat16")


def packed_backward(
    operands: tuple[Tensor, ...],
    cu_seqlens: Tensor,
    initial_state: Tensor | None,
    d_final_state: Tensor | None,
    *,
    scale: float,
    batch_invariant: bool,
    split: bool = False,
    entry_states: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor | None]:
    """Return the five token gradients and the optional entry-state gradient. ``entry_states``
    holds the piece states the forward saved (``entry_state_rows``)."""
    if initial_state is None:
        grads = chunk_gdn_warpdrive_packed_bwd_op(
            *operands, cu_seqlens, split, scale, batch_invariant, d_final_state, entry_states
        )
        return (*grads, None)
    return chunk_gdn_warpdrive_packed_bwd_with_state_op(
        *operands, initial_state, d_final_state, cu_seqlens, scale, batch_invariant, entry_states
    )


def entry_state_rows(gate: Tensor, value: Tensor, cu_seqlens: Tensor):
    """``wd_support.entry_state_rows`` for this packed ``[1, T, H]`` scalar-GDN gate."""
    from attn_gym.linear._delta_rule.warpdrive.drivers import gdn as driver

    return _entry_state_rows(driver, gate, value, cu_seqlens)


class ChunkGdnWarpdrivePacked(torch.autograd.Function):
    """Attach autograd to packed scalar-GDN warpdrive calls with optional recurrent state.

    Forward and backward normally choose their own plans from the packed shape. When forward
    sets ``batch_invariant``, both run unchained. ``device_plan`` changes the forward only: the
    backward plans from the shape and reads no state of a forward the device planned. An absent
    initial state is an implicit zero, independent of whether the caller requests or
    differentiates the final state. When autograd records the call (``differentiated``) and both
    plans chain the same pieces, the forward saves its piece states for the backward (NOTE [Piece
    entry states] in the warpdrive KDA driver).
    """

    @staticmethod
    def forward(
        ctx,
        q: Tensor,
        k: Tensor,
        value: Tensor,
        gate: Tensor,
        beta: Tensor,
        initial_state: Tensor | None,
        cu_seqlens: Tensor,
        scale: float,
        output_final_state: bool,
        split_backward: bool,
        split_forward: bool,
        batch_invariant: bool,
        device_plan: bool,
        differentiated: bool,
    ) -> Tensor | tuple[Tensor, Tensor]:
        ctx.scale = scale
        ctx.split_backward = split_backward
        ctx.batch_invariant = batch_invariant
        entry_rows = None
        if differentiated and not (split_forward or split_backward or batch_invariant):
            entry_rows = entry_state_rows(gate, value, cu_seqlens)
        saves_states = entry_rows is not None
        # Plain eager calls run the operator's implementation, which checks the operands, without
        # the dispatcher, unless the schema would convert or reject the flag.
        direct = type(output_final_state) is bool and runs_eagerly(q, k, value, gate, beta, initial_state, cu_seqlens)
        output, final_state, entry_states = (packed_fwd_cuda if direct else chunk_gdn_warpdrive_packed_fwd_op)(
            q,
            k,
            value,
            gate,
            beta,
            initial_state,
            cu_seqlens,
            scale,
            split_forward,
            batch_invariant,
            output_final_state,
            entry_rows if saves_states else 0,
            device_plan,
        )
        ctx.save_for_backward(
            q,
            k,
            value,
            gate,
            beta,
            initial_state,
            cu_seqlens,
            entry_states if saves_states else None,
        )
        ctx.set_materialize_grads(False)
        if output_final_state:
            return output, final_state
        return output

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(
        ctx,
        d_output: Tensor | None,
        d_final_state: Tensor | None = None,
    ) -> tuple[Tensor | None, ...]:
        q, k, value, gate, beta, initial_state, cu_seqlens, entry_states = ctx.saved_tensors
        if d_output is None:
            d_output = torch.zeros_like(value)
        gradients = packed_backward(
            (q, k, value, gate, beta, d_output),
            cu_seqlens,
            initial_state,
            d_final_state,
            scale=ctx.scale,
            batch_invariant=ctx.batch_invariant,
            split=ctx.split_backward,
            entry_states=entry_states,
        )
        return *gradients, *(None,) * 8


def chunk_forward(
    q: Tensor,
    k: Tensor,
    value: Tensor,
    gate: Tensor,
    beta: Tensor,
    initial_state: Tensor | None = None,
    *,
    cu_seqlens: Tensor | None = None,
    scale: float,
    output_final_state: bool = False,
    split_backward: bool = False,
    split_forward: bool = False,
    batch_invariant: bool,
    device_plan: bool,
) -> tuple[Tensor, Tensor | None]:
    """Run scalar GDN through the warpdrive backend behind the shared chunk contract.

    Gate, beta, and the entry state arrive in FP32 (``chunk_gdn`` casts them). The forward operator
    checks the packed operands (``check_packed_forward``).
    """
    if not q.is_cuda:  # The operators dispatch only CUDA tensors.
        raise ValueError("the warpdrive GDN backend requires CUDA tensors")
    if split_backward and (initial_state is not None or output_final_state):
        raise ValueError("split_backward currently requires a no-state call")

    differentiated = tracks_grad((q, k, value, gate, beta, initial_state))
    output_shape = value.shape
    if cu_seqlens is None:
        cu_seqlens, q, k, value, gate, beta = pack_dense_batch(q, k, value, gate, beta)
        device_plan = False  # Equal rows in every replay: nothing to choose.

    result = ChunkGdnWarpdrivePacked.apply(
        q,
        k,
        value,
        gate,
        beta,
        initial_state,
        cu_seqlens,
        scale,
        output_final_state,
        split_backward,
        split_forward,
        batch_invariant,
        device_plan,
        differentiated,
    )
    if output_final_state:
        output, final_state = result
        return output.reshape(output_shape), final_state
    return result.reshape(output_shape), None


def paged_chunk_forward(
    q: Tensor,
    k: Tensor,
    value: Tensor,
    gate: Tensor,
    beta: Tensor,
    state_cache: Tensor,
    state_indices: Tensor,
    *,
    cu_seqlens: Tensor | None,
    has_initial_state: Tensor | None,
    scale: float,
    batch_invariant: bool,
    device_plan: bool,
    replay_state: ReplayState | None = None,
    state_checkpoints: StateCheckpoints | None = None,
    out: Tensor | None = None,
    direct: bool = False,
) -> Tensor:
    """Advance selected ``state_cache`` slots in place with the warpdrive chunk kernel,
    optionally through replay-backed decode and prefill. A validated caller-owned ``out``
    receives the output: the plain paged forward and replay's unpack store into it. The plain
    paged forward operator checks its operands; replay checks the backend before it moves state.
    ``direct`` runs the paged operator without the dispatcher (``validate_paged_chunk_call``)."""
    require_inference_only(
        (q, k, value, gate, beta, state_cache, *(replay_state or ())),
        "paged_chunk_gdn is inference-only; call under torch.no_grad() or torch.inference_mode()",
    )
    if not q.is_cuda:  # The operators dispatch only CUDA tensors.
        raise ValueError("the warpdrive GDN backend requires CUDA tensors")
    if replay_state is not None:
        if not torch.compiler.is_compiling():
            validate_warpdrive_available(q)
        validate_warpdrive_constraints(q, k, value)
    return replay_paged_chunk_forward(
        q,
        k,
        value,
        gate,
        beta,
        state_cache,
        state_indices,
        replay_state,
        cu_seqlens=cu_seqlens,
        has_initial_state=has_initial_state,
        paged_forward=partial(
            _paged_chunk_state_forward,
            scale=scale,
            batch_invariant=batch_invariant,
            # Only caller-packed lengths can vary by more than a replay suffix (<64 tokens).
            device_plan=device_plan and cu_seqlens is not None,
            direct=direct,
        ),
        state_checkpoints=state_checkpoints,
        out=out,
    )


def _paged_chunk_state_forward(
    q: Tensor,
    k: Tensor,
    value: Tensor,
    gate: Tensor,
    beta: Tensor,
    state_cache: Tensor,
    state_indices: Tensor,
    *,
    cu_seqlens: Tensor | None,
    has_initial_state: Tensor | None,
    scale: float,
    batch_invariant: bool,
    device_plan: bool,
    state_checkpoints: StateCheckpoints | None = None,
    out: Tensor | None = None,
    commit_boundary: bool = False,
    direct: bool = False,
) -> Tensor:
    """Advance selected state-cache slots with the paged warpdrive GDN forward, storing into
    ``out`` or a fresh compact output."""
    output = value.new_empty(value.shape) if out is None else out
    if cu_seqlens is None:
        cu_seqlens, q, k, value, gate, beta = pack_dense_batch(q, k, value, gate, beta)
    operands = (q, k, value, gate, beta, state_cache, state_indices, has_initial_state, cu_seqlens)
    # Dense batches pack their output rows into one token axis (``paged_output_rows``).
    rows = output.view(1, -1, *output.shape[2:])
    checkpoints = state_checkpoint_op_args(state_checkpoints)
    # The implementation checks the operands, as the operator does.
    forward = packed_fwd_paged_cuda if direct else chunk_gdn_warpdrive_packed_fwd_paged_op
    forward(*operands, scale, rows, batch_invariant, *checkpoints, device_plan, commit_boundary)
    return output


__all__ = [
    "chunk_forward",
    "packed_backward",
    "paged_chunk_forward",
    "validate_warpdrive_constraints",
]
