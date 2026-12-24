# SPDX-License-Identifier: BSD-3-Clause

"""Validation of a paged chunk call, shared by `paged_chunk_gdn` and `paged_chunk_kda`.

Every check runs before the call moves any state. Structural checks read shapes and strides, so
they trace under `torch.compile`. The output checks that need the real tensor (inference mode,
alignment and aliasing) run in an opaque operator, so compiled calls make them too.

The public check owns a caller-owned ``out``'s relation to the call (aliasing, inference mode); the
raw operators own only what makes their stores safe (``paged_output_rows`` and alignment), so the
rows an implementation allocates itself cost no alias scan. A direct caller of a raw operator owns
its output's aliasing and autograd version.
"""

from __future__ import annotations

import torch
from torch._higher_order_ops.effects import _EffectType

from attn_gym.linear._delta_rule.paged_state import (
    PagedState,
    overlaps_any,
    validate_paged_output_alignment,
    validate_paged_output_storage,
    validate_state_pool,
)
from attn_gym.linear._delta_rule.state_checkpoints import state_checkpoints_from_op_args, validate_state_checkpoints
from attn_gym.linear._delta_rule.validation import validate_paged_state
from attn_gym.linear.types import RawInputs, ReplayState, StateCheckpoints

torch.library.define("attn_gym::validate_paged_output", "(Tensor out, Tensor?[] operands) -> ()")
torch.library.impl("attn_gym::validate_paged_output", ("CPU", "CUDA"), validate_paged_output_storage)


@torch.library.register_fake("attn_gym::validate_paged_output")
def _validate_paged_output_fake(out: torch.Tensor, operands: list[torch.Tensor | None]) -> None:
    return None


_validate_paged_output_op = torch.ops.attn_gym.validate_paged_output.default
# Compiled graphs drop an operator without outputs or mutations; an ordered effect keeps the check,
# and unlike a declared mutation it hands the check the real tensors rather than functionalized
# copies. It reads every operand, so it runs before any operator that writes one.
torch.library._register_effectful_op(_validate_paged_output_op, _EffectType.ORDERED)


def paged_output_rows(out: torch.Tensor, like: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Return a caller-owned paged chunk output as ``[1, tokens, H, V]`` rows once its layout lets the
    kernels store into it in place (it is never copied): ``like``'s shape in ``dtype`` on its device,
    not requiring grad, contiguous ``[H, V]`` token rows that do not overlap, and dense batch rows
    that pack into one token axis. A size-one axis carries no layout: one-token rows (decode) step by
    the batch stride, a single row's stride is unused, and so is a single head's. ``validate_paged_output_storage``
    checks the rest on the real tensor."""
    shape = out.shape
    if shape != like.shape:
        raise ValueError(f"out must have shape {tuple(like.shape)}, got {tuple(out.shape)}")
    if out.dtype != dtype:
        raise TypeError(f"out must use q.dtype ({dtype}), got {out.dtype}")
    if out.device != like.device:
        raise ValueError("out must be on q.device")
    if out.requires_grad:
        raise ValueError("out must not require grad: paged chunk calls are inference-only")
    batch, tokens, heads, dim_v = shape
    batch_stride, row_stride, head_stride, value_stride = out.stride()
    if value_stride != 1 or (heads > 1 and head_stride != dim_v):
        raise ValueError("out must be contiguous within each [H, V] token row")
    if batch > 1 and tokens > 1 and batch_stride != tokens * row_stride:
        raise ValueError("dense-batch out must pack its batch rows into one token axis")
    rows = out if batch == 1 else out.view(1, batch * tokens, heads, dim_v)
    token_stride = heads * dim_v if batch * tokens == 1 else rows.stride(1)
    if token_stride < heads * dim_v:
        raise ValueError("out token rows must not overlap")
    strides = (token_stride, dim_v, 1)
    # Size-one axes get the strides the kernels expect; the leading one is never stepped.
    if rows.stride()[1:] == strides:
        return rows
    return rows.as_strided(rows.shape, (batch * tokens * token_stride, *strides))


def validate_paged_chunk_call(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gate: torch.Tensor,
    beta: torch.Tensor,
    state_cache: torch.Tensor,
    state_indices: torch.Tensor,
    *,
    cu_seqlens: torch.Tensor | None,
    has_initial_state: torch.Tensor | None,
    state_checkpoints: StateCheckpoints | None,
    replay_state: ReplayState | None,
    out: torch.Tensor | None,
    warpdrive_operator: bool = False,
    raw_inputs: RawInputs | None = None,
) -> ReplayState | None:
    """Validate the state, checkpoints, replay state and caller-owned ``out`` of a paged chunk call
    (operands already validated) and return the replay state as a ``ReplayState``.
    The replay pack checks the replay buffers and routes before the plan kernel reads them.
    Without replay, the registered warpdrive operator checks the state and checkpoints itself.
    Check the caller's output here, before any forward can change the pool."""
    # The operator receives the raw inputs flattened and converted, so their container is checked here.
    if raw_inputs is not None:
        if not (
            isinstance(raw_inputs, RawInputs)
            and isinstance(raw_inputs.A_log, torch.Tensor)
            and isinstance(raw_inputs.dt_bias, torch.Tensor)
            and not isinstance(raw_inputs.lower_bound, (bool, torch.Tensor))
        ):
            raise TypeError("raw_inputs must be a RawInputs of two tensors and a Python lower_bound")
        if not warpdrive_operator:
            raise ValueError("raw_inputs need the warpdrive backend without replay_state; prepare the inputs instead")
    if warpdrive_operator:
        # The operator receives the checkpoints flattened, so their container is checked here.
        if state_checkpoints is not None and (
            not isinstance(state_checkpoints, StateCheckpoints) or state_checkpoints.state_pool is None
        ):
            raise TypeError("state_checkpoints must be a StateCheckpoints instance of tensors")
        paged_state = (
            None if out is None else PagedState(state_cache, state_indices, has_initial_state, state_checkpoints)
        )
    elif replay_state is not None:
        replay_state = ReplayState(*replay_state)
        # Pack sizes the replay caches from the pool and translates the checkpoint positions.
        validate_state_pool(state_cache, heads=v.shape[2], value_dim=v.shape[-1], key_dim=q.shape[3], device=q.device)
        validate_state_checkpoints(state_checkpoints, q, v, cu_seqlens)
        paged_state = PagedState(state_cache, state_indices, has_initial_state, state_checkpoints)
    else:
        validate_state_checkpoints(state_checkpoints, q, v, cu_seqlens)
        paged_state = validate_paged_state(
            q, v, state_cache, cu_seqlens, state_indices, has_initial_state, state_checkpoints
        )
    if out is not None:
        rows = paged_output_rows(out, v, q.dtype)
        extra = (*(raw_inputs or ())[:2], *(replay_state or ()))
        operands = [q, k, v, gate, beta, cu_seqlens, *paged_state.operands, *extra]
        _validate_paged_output_op(rows, operands)
    return replay_state


def check_paged_operator_call(
    q: torch.Tensor,
    value: torch.Tensor,
    state_cache: torch.Tensor,
    state_indices: torch.Tensor,
    has_initial_state: torch.Tensor | None,
    cu_seqlens: torch.Tensor,
    out: torch.Tensor,
    checkpoint_states: torch.Tensor | None,
    checkpoint_positions: torch.Tensor | None,
    checkpoint_slots: torch.Tensor | None,
    *,
    commit_boundary: bool = False,
) -> tuple[PagedState, torch.Tensor]:
    """Check a raw paged forward operator's pool, routes, checkpoints and ``out`` layout from their
    metadata (operands already checked), so the fakes run it too. Returns the paged state and
    ``out``'s ``[1, tokens, H, V]`` rows once the kernels can store into them."""
    checkpoints = state_checkpoints_from_op_args(checkpoint_states, checkpoint_positions, checkpoint_slots)
    validate_state_checkpoints(checkpoints, q, value, cu_seqlens)
    rows = paged_output_rows(out, value, q.dtype)
    paged_state = validate_paged_state(
        q,
        value,
        state_cache,
        cu_seqlens,
        state_indices,
        has_initial_state,
        checkpoints,
        commit_boundary=commit_boundary,
    )
    return paged_state, rows


def validate_paged_operator_call(
    q: torch.Tensor,
    k: torch.Tensor,
    value: torch.Tensor,
    gate: torch.Tensor,
    beta: torch.Tensor,
    state_cache: torch.Tensor,
    state_indices: torch.Tensor,
    has_initial_state: torch.Tensor | None,
    cu_seqlens: torch.Tensor,
    out: torch.Tensor,
    checkpoint_states: torch.Tensor | None,
    checkpoint_positions: torch.Tensor | None,
    checkpoint_slots: torch.Tensor | None,
    *,
    commit_boundary: bool = False,
    raw_inputs: RawInputs | None = None,
) -> tuple[PagedState, torch.Tensor]:
    """Validate a raw paged forward operator's real operands before any is normalized into a copy:
    ``check_paged_operator_call``, then the alignment of ``out`` and the pool's aliasing, which read
    data pointers. Returns the paged state and ``out``'s ``[1, tokens, H, V]`` rows; their aliasing is
    the caller's."""
    paged_state, rows = check_paged_operator_call(
        q,
        value,
        state_cache,
        state_indices,
        has_initial_state,
        cu_seqlens,
        out,
        checkpoint_states,
        checkpoint_positions,
        checkpoint_slots,
        commit_boundary=commit_boundary,
    )
    validate_paged_output_alignment(rows)
    read_only = (q, k, value, gate, beta, cu_seqlens, *(raw_inputs or ())[:2], *paged_state.routing)
    if overlaps_any(state_cache, read_only):
        raise ValueError("the paged state pool must not alias read-only inputs")
    return paged_state, rows


__all__ = [
    "check_paged_operator_call",
    "paged_output_rows",
    "validate_paged_chunk_call",
    "validate_paged_operator_call",
]
