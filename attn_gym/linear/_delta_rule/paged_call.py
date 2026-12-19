# SPDX-License-Identifier: BSD-3-Clause

"""Validation of a paged chunk call, shared by `paged_chunk_gdn` and `paged_chunk_kda`.

Every check runs before the call moves any state. Structural checks read shapes and strides, so
they trace under `torch.compile`. The checks that need real tensors (``out``'s inference mode,
alignment and aliasing) run inline in an eager call (``runs_eagerly``), otherwise in an opaque
operator, so compiled calls make them too. The pool's aliasing is checked against the inputs the
kernels read, after any cast: by the warpdrive operator, or by the implementation when an eager call
runs that operator's body directly.

The public check owns a caller-owned ``out``'s relation to the call (aliasing, inference mode); the
raw operators own only what makes their stores safe (``paged_output_rows`` and alignment), so the
rows an implementation allocates itself cost no alias scan. A direct caller of a raw operator owns
its output's aliasing and autograd version.
"""

from __future__ import annotations

import torch
from torch._higher_order_ops.effects import _EffectType

from attn_gym._backends.dispatch import runs_eagerly
from attn_gym.linear._delta_rule.paged_state import (
    PagedState,
    validate_paged_output_alignment,
    validate_paged_output_storage,
)
from attn_gym.linear._delta_rule.state_checkpoints import state_checkpoints_from_op_args, validate_state_checkpoints
from attn_gym.linear._delta_rule.validation import validate_paged_state, validate_replay_state
from attn_gym.linear.types import ReplayState, StateCheckpoints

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
    """Return a caller-owned paged chunk output as ``[tokens, H, V]`` rows once its layout lets the
    kernels store into it in place (it is never copied): ``like``'s shape in ``dtype`` on its device,
    not requiring grad, contiguous ``[H, V]`` token rows that do not overlap, and dense batch rows
    that pack into one token axis. A size-one axis carries no layout: one-token rows (decode) step by
    the batch stride, a single row's stride is unused, and so is a single head's. ``validate_paged_output_storage``
    checks the rest on the real tensor."""
    if out.shape != like.shape:
        raise ValueError(f"out must have shape {tuple(like.shape)}, got {tuple(out.shape)}")
    if out.dtype != dtype:
        raise TypeError(f"out must use q.dtype ({dtype}), got {out.dtype}")
    if out.device != like.device:
        raise ValueError("out must be on q.device")
    if out.requires_grad:
        raise ValueError("out must not require grad: paged chunk calls are inference-only")
    batch, tokens, heads, dim_v = out.shape
    if out.stride(-1) != 1 or (heads > 1 and out.stride(-2) != dim_v):
        raise ValueError("out must be contiguous within each [H, V] token row")
    if batch > 1 and tokens > 1 and out.stride(0) != tokens * out.stride(1):
        raise ValueError("dense-batch out must pack its batch rows into one token axis")
    rows = packed_rows(out)
    if rows.stride(0) < heads * dim_v:
        raise ValueError("out token rows must not overlap")
    return rows


def packed_rows(out: torch.Tensor) -> torch.Tensor:
    """View ``[B, T, H, V]`` output rows that ``paged_output_rows`` accepts as the ``[B*T, H, V]``
    rows the kernels store into, with the strides they expect on size-one axes."""
    batch, tokens, heads, dim_v = out.shape
    rows = out.view(batch * tokens, heads, dim_v)
    strides = (heads * dim_v if batch * tokens == 1 else rows.stride(0), dim_v, 1)
    return rows if rows.stride() == strides else rows.as_strided(rows.shape, strides)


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
    warpdrive: bool,
    scalar_gate: bool = False,
) -> tuple[ReplayState | None, bool]:
    """Validate the state, checkpoints, replay state and caller-owned ``out`` of a paged chunk call
    (operands already validated) on the ``warpdrive`` or fused backend. Return the replay state as a
    ``ReplayState``, and whether the warpdrive paged forward may run its operator's body directly
    (``runs_eagerly``), skipping the operator's check; it then checks the pool's aliasing itself
    (``validate_pool_aliasing``). ``scalar_gate=True`` selects GDN's replay gate layout."""
    validate_state_checkpoints(state_checkpoints, q, v, cu_seqlens)
    if replay_state is not None:
        replay_state = ReplayState(*replay_state)
    inputs = (q, k, v, gate, beta, cu_seqlens)
    # Decided once, on the caller's tensors: the implementation casts and packs them.
    eager = (out is not None or (warpdrive and replay_state is None)) and runs_eagerly(
        *inputs, state_cache, state_indices, has_initial_state, out, *(state_checkpoints or ()), *(replay_state or ())
    )
    direct = eager and warpdrive and replay_state is None
    paged_state = validate_paged_state(
        q, v, state_cache, cu_seqlens, state_indices, has_initial_state, state_checkpoints
    )
    if replay_state is not None:
        validate_replay_state(replay_state, q, v, state_cache.shape[0], scalar_gate=scalar_gate)
    if out is not None:
        rows = paged_output_rows(out, v, q.dtype)
        operands = [*inputs, *paged_state.operands, *(replay_state or ())]
        (validate_paged_output_storage if eager else _validate_paged_output_op)(rows, operands)
    return replay_state, direct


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
) -> tuple[PagedState, torch.Tensor]:
    """Validate a raw paged forward operator's real operands before any is normalized into a copy:
    direct callers bypass ``validate_paged_chunk_call``. Returns the paged state and ``out``'s
    ``[tokens, H, V]`` rows once the kernels can store into them; their aliasing is the caller's."""
    checkpoints = state_checkpoints_from_op_args(checkpoint_states, checkpoint_positions, checkpoint_slots)
    validate_state_checkpoints(checkpoints, q, value, cu_seqlens)
    rows = paged_output_rows(out, value, q.dtype)
    validate_paged_output_alignment(rows)
    paged_state = validate_paged_state(
        q,
        value,
        state_cache,
        cu_seqlens,
        state_indices,
        has_initial_state,
        checkpoints,
        read_only_inputs=(q, k, value, gate, beta, cu_seqlens),
    )
    return paged_state, rows


__all__ = [
    "packed_rows",
    "paged_output_rows",
    "validate_paged_chunk_call",
    "validate_paged_operator_call",
]
