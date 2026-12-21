# SPDX-License-Identifier: BSD-3-Clause

"""Autograd integration for the warpdrive KDA kernels."""

from __future__ import annotations

from functools import partial

import torch

from attn_gym._backends.dispatch import runs_eagerly
from attn_gym.linear._delta_rule.replay import replay_paged_chunk_forward
from attn_gym.linear._delta_rule.span import pack_dense_batch
from attn_gym.linear._delta_rule.state_checkpoints import state_checkpoint_op_args
from attn_gym.linear._delta_rule.validation import (
    require_inference_only,
    tracks_grad,
)
from attn_gym.linear._delta_rule.wd_support import entry_state_rows as _entry_state_rows
from attn_gym.linear.kda.impl.warpdrive_ops import (
    chunk_warpdrive_packed_bwd_with_exit_cotangent_op,
    chunk_warpdrive_packed_bwd_with_state_op,
    chunk_warpdrive_packed_fwd_op,
    chunk_warpdrive_packed_fwd_paged_op,
    chunk_warpdrive_packed_local_bwd_op,
    packed_fwd_cuda,
    packed_fwd_paged_cuda,
    validate_warpdrive_available,
)
from attn_gym.linear.kda.validation import cast_to_kernel_dtypes
from attn_gym.linear.types import ReplayState, StateCheckpoints


def normalize_output_grad(d_output: torch.Tensor | None, value: torch.Tensor) -> torch.Tensor:
    """Materialize the contiguous output cotangent required by the warpdrive operator ABI."""
    return torch.zeros_like(value) if d_output is None else d_output.contiguous()


class ChunkKdaWarpdrive(torch.autograd.Function):
    """Attach warpdrive's BT16 backward to the warpdrive forward.

    One forward operator serves every state mode; the entry and exit states determine which
    backward operator is called. Forward and backward normally choose their own plans from the
    packed shape. When the forward pins its plan with ``batch_invariant``, the backward also
    runs unchained. ``exact_recompute`` keeps the forward off the shared prep and the
    replay-time device plan, so the backward recomputes the forward's states bit for bit. When
    autograd records the call (``differentiated``), the forward also saves the piece states a
    chain backward reads (NOTE [Piece entry states] in the warpdrive KDA driver); no backward
    reads them otherwise. With an
    entry state the backward carries the state cotangent in FP32 across chunks, pieces and work
    items.
    """

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        value: torch.Tensor,
        gate: torch.Tensor,
        beta: torch.Tensor,
        initial_state: torch.Tensor | None,
        cu_seqlens: torch.Tensor,
        scale: float,
        split_backward: bool,
        split_forward: bool,
        output_final_state: bool,
        fastmath: bool,
        intra_chunk_dtypes: str,
        nonempty: bool,
        batch_invariant: bool,
        exact_recompute: bool,
        differentiated: bool,
        device_plan: bool,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        # Rebuild the forward's operands at the same precision during backward.
        ctx.split_backward = split_backward
        ctx.intra_chunk_dtypes = intra_chunk_dtypes
        ctx.scale, ctx.fastmath = scale, fastmath
        ctx.batch_invariant = batch_invariant
        entry_rows = None
        if exact_recompute and differentiated and not (split_forward or split_backward or batch_invariant):
            entry_rows = entry_state_rows(gate, value, cu_seqlens)
        saves_states = entry_rows is not None
        # Plain eager calls run the operator's implementation, which checks the operands, without
        # the dispatcher, unless the schema would convert or reject a flag or the dtype choice.
        flags = type(output_final_state) is bool and type(fastmath) is bool and type(intra_chunk_dtypes) is str
        direct = flags and runs_eagerly(q, k, value, gate, beta, initial_state, cu_seqlens)
        output, final_state, entry_states = (packed_fwd_cuda if direct else chunk_warpdrive_packed_fwd_op)(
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
            fastmath,
            nonempty,
            intra_chunk_dtypes,
            exact_recompute,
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
    def backward(ctx, d_output: torch.Tensor | None, d_final_state: torch.Tensor | None = None):
        q, k, value, gate, beta, initial_state, cu_seqlens, entry_states = ctx.saved_tensors
        d_output = normalize_output_grad(d_output, value)
        if initial_state is None and d_final_state is None:
            gradients = chunk_warpdrive_packed_local_bwd_op(
                q,
                k,
                value,
                gate,
                beta,
                d_output,
                cu_seqlens,
                ctx.split_backward,
                ctx.scale,
                ctx.fastmath,
                ctx.intra_chunk_dtypes,
                ctx.batch_invariant,
                entry_states,
            )
            gradients = (*gradients, None)
        elif initial_state is None:
            gradients = chunk_warpdrive_packed_bwd_with_exit_cotangent_op(
                q,
                k,
                value,
                gate,
                beta,
                d_output,
                cu_seqlens,
                d_final_state,
                ctx.scale,
                ctx.fastmath,
                ctx.intra_chunk_dtypes,
                ctx.batch_invariant,
                entry_states,
            )
            gradients = (*gradients, None)
        else:
            gradients = chunk_warpdrive_packed_bwd_with_state_op(
                q,
                k,
                value,
                gate,
                beta,
                d_output,
                cu_seqlens,
                initial_state,
                d_final_state,
                ctx.scale,
                ctx.fastmath,
                ctx.intra_chunk_dtypes,
                ctx.batch_invariant,
                entry_states,
            )
        return *gradients, *(None,) * 12


def entry_state_rows(gate: torch.Tensor, value: torch.Tensor, cu_seqlens: torch.Tensor):
    """``wd_support.entry_state_rows`` for this packed ``[1, T, H, D]`` KDA gate."""
    from attn_gym.linear._delta_rule.warpdrive.drivers import kda as driver

    return _entry_state_rows(driver, gate, value, cu_seqlens)


def validate_warpdrive_constraints(q: torch.Tensor, value: torch.Tensor) -> None:
    """Validate the device and head dimensions the warpdrive KDA kernels support.

    Dtypes and layouts are normalized instead: ``cast_to_kernel_dtypes`` applies the fused
    dtype policy and the registered operators copy operands their launchers cannot address.
    """
    if not q.is_cuda:
        raise ValueError("the warpdrive KDA backend requires CUDA tensors")
    if q.shape[-1] != 128 or value.shape[-1] != 128:
        raise ValueError("the warpdrive KDA backend requires K=V=128")


def chunk_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    value: torch.Tensor,
    gate: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None = None,
    *,
    cu_seqlens: torch.Tensor | None = None,
    scale: float,
    output_final_state: bool = False,
    fastmath: bool = True,
    split_backward: bool = False,
    split_forward: bool = False,
    intra_chunk_dtypes: str,
    batch_invariant: bool,
    device_plan: bool,
    exact_recompute: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run the optional warpdrive implementation behind the shared ``chunk_kda`` contract, with the
    scale ``chunk_kda`` resolved. The forward operator checks the packed operands
    (``check_packed_forward``).

    ``exact_recompute=None`` (the option omitted) infers it from grad mode (``KernelOptions``).
    """
    if not q.is_cuda:  # The operators dispatch only CUDA tensors.
        raise ValueError("the warpdrive KDA backend requires CUDA tensors")
    if split_backward and (initial_state is not None or output_final_state):
        raise ValueError("split_backward currently requires a no-state call")

    # Inferred while tracing under torch.compile; inference and no_grad keep the shared prep.
    differentiated = tracks_grad((q, k, value, gate, beta, initial_state))
    if exact_recompute is None:
        exact_recompute = differentiated
    output_dtype, output_shape = q.dtype, value.shape
    q, k, value, gate, beta = cast_to_kernel_dtypes(q, k, value, gate, beta)
    # Dense batches with tokens have no empty sequences, so the final state needs no seeding.
    nonempty = cu_seqlens is None and q.shape[1] > 0
    if cu_seqlens is None:
        cu_seqlens, q, k, value, gate, beta = pack_dense_batch(q, k, value, gate, beta)
        device_plan = False  # Equal rows in every replay: nothing to choose.
    if initial_state is not None:
        initial_state = initial_state.float()
        if initial_state.stride(-1) != 1:
            initial_state = initial_state.contiguous()
    result = ChunkKdaWarpdrive.apply(
        q,
        k,
        value,
        gate,
        beta,
        initial_state,
        cu_seqlens,
        scale,
        split_backward,
        split_forward,
        output_final_state,
        fastmath,
        intra_chunk_dtypes,
        nonempty,
        batch_invariant,
        exact_recompute,
        differentiated,
        device_plan,
    )
    output, final_state = result if output_final_state else (result, None)
    return output.reshape(output_shape).to(output_dtype), final_state


def paged_chunk_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    value: torch.Tensor,
    gate: torch.Tensor,
    beta: torch.Tensor,
    state_cache: torch.Tensor,
    state_indices: torch.Tensor,
    *,
    cu_seqlens: torch.Tensor | None,
    has_initial_state: torch.Tensor | None,
    scale: float,
    replay_state: ReplayState | None = None,
    state_checkpoints: StateCheckpoints | None = None,
    intra_chunk_dtypes: str,
    batch_invariant: bool,
    device_plan: bool,
    out: torch.Tensor | None = None,
    direct: bool = False,
) -> torch.Tensor:
    """Advance selected state-cache slots with the warpdrive KDA kernels, optionally through
    the replay-backed packed pass; ``batch_invariant`` pins its plan. A validated
    caller-owned ``out`` receives the output: the plain paged forward stores into it when the
    kernels run in its dtype, replay's unpack stores into it and other paths copy into it. The plain
    paged forward operator checks its operands; replay checks the backend before it moves state.
    ``direct`` runs the paged operator without the dispatcher (``validate_paged_chunk_call``)."""
    require_inference_only(
        (q, k, value, gate, beta, state_cache, *(replay_state or ())),
        "paged_chunk_kda is inference-only; call under torch.no_grad() or torch.inference_mode()",
    )
    if replay_state is not None:
        if not torch.compiler.is_compiling():
            validate_warpdrive_available(q)
        validate_warpdrive_constraints(q, value)
    elif not q.is_cuda:  # The operators dispatch only CUDA tensors.
        raise ValueError("the warpdrive KDA backend requires CUDA tensors")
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
            intra_chunk_dtypes=intra_chunk_dtypes,
            batch_invariant=batch_invariant,
            # Only caller-packed lengths can vary by more than a replay suffix (<64 tokens).
            device_plan=device_plan and cu_seqlens is not None,
            direct=direct,
        ),
        state_checkpoints=state_checkpoints,
        out=out,
    )


def _paged_chunk_state_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    value: torch.Tensor,
    gate: torch.Tensor,
    beta: torch.Tensor,
    state_cache: torch.Tensor,
    state_indices: torch.Tensor,
    *,
    cu_seqlens: torch.Tensor | None,
    has_initial_state: torch.Tensor | None,
    scale: float,
    intra_chunk_dtypes: str,
    batch_invariant: bool,
    device_plan: bool,
    state_checkpoints: StateCheckpoints | None = None,
    out: torch.Tensor | None = None,
    commit_boundary: bool = False,
    direct: bool = False,
) -> torch.Tensor:
    """Advance selected state-cache slots with the paged warpdrive KDA forward, storing into
    ``out`` when the kernels run in its dtype, else into a fresh compact output in the kernels'
    dtype (FP32 Q/K/V compute in BF16)."""
    q, k, value, gate, beta = cast_to_kernel_dtypes(q, k, value, gate, beta)
    output = out if out is not None and out.dtype == value.dtype else value.new_empty(value.shape)
    if cu_seqlens is None:
        cu_seqlens, q, k, value, gate, beta = pack_dense_batch(q, k, value, gate, beta)
    operands = (q, k, value, gate, beta, state_cache, state_indices, has_initial_state, cu_seqlens)
    # Dense batches pack their output rows into one token axis (``paged_output_rows``).
    rows = output.view(1, -1, *output.shape[2:])
    checkpoints = state_checkpoint_op_args(state_checkpoints)
    # The implementation checks the operands, as the operator does; the schema would convert or
    # reject a dtype choice that is not a ``str``.
    direct = direct and type(intra_chunk_dtypes) is str
    forward = packed_fwd_paged_cuda if direct else chunk_warpdrive_packed_fwd_paged_op
    forward(*operands, scale, rows, intra_chunk_dtypes, batch_invariant, *checkpoints, device_plan, commit_boundary)
    return output


__all__ = ["chunk_forward", "paged_chunk_forward"]
