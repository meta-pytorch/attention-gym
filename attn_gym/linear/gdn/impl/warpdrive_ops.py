# SPDX-License-Identifier: BSD-3-Clause

"""Private registered operators around the optional scalar-GDN warpdrive launchers.

The opaque operators keep CuTeDSL imports and launch-time setup outside captured graphs. Public
input normalization and autograd live in :mod:`attn_gym.linear.gdn.impl.warpdrive`; these operators
own fixed kernel ABIs and device-side boundary validation.
"""

from __future__ import annotations

import functools
import importlib

import torch
from torch import Tensor

from attn_gym._backends.cute import normalize_tma_tensor
from attn_gym.linear._delta_rule.gate import check_raw_inputs
from attn_gym.linear._delta_rule.operand_layout import (
    check_packed_forward,
    normalize_cu_seqlens,
    normalize_raw_inputs,
    normalize_saved_states,
    normalize_scalar_rows,
)
from attn_gym.linear._delta_rule.paged_call import check_paged_operator_call, validate_paged_operator_call
from attn_gym.linear.types import GateTransform

# All results are compact whatever the operand strides: the launchers allocate them so, and
# reproducing a caller's gapped token rows (V unbound from a fused QKV projection) would cost
# a copy here and slow the caller's next op. The paged forward stores into an output its caller
# allocates (compact, or a validated caller-owned buffer).

# The non-paged forward. An absent ``initial_state`` is zero; without ``output_final_state`` the
# final state is empty. ``entry_rows`` sizes the piece states a chain backward reads
# (``entry_state_rows`` in ``warpdrive``; NOTE [Piece entry states] in the warpdrive KDA driver),
# returned in the third output; 0 saves none and returns an empty buffer.
torch.library.define(
    "attn_gym::gdn_chunk_warpdrive_packed_fwd",
    "(Tensor q, Tensor k, Tensor value, Tensor gate, Tensor beta, Tensor? initial_state, "
    "Tensor cu_seqlens, float scale, bool split, bool batch_invariant, bool output_final_state, "
    "SymInt entry_rows, bool device_plan=False) -> (Tensor, Tensor, Tensor)",
)
# The dispatcher omits trailing arguments set to their schema defaults, so the Python
# implementations and fakes below need those defaults too.
# Version both paged warpdrive ops: Inductor can cache an explicit commit_boundary=False
# even for a plain call. An older branch sharing that cache rejects the unknown keyword.
# The paged forward checks that it can store into ``out``, not that ``out`` aliases nothing, and
# leaves its autograd version alone: its caller owns both (``paged_call.py``).
torch.library.define(
    "attn_gym::gdn_chunk_warpdrive_packed_fwd_paged_v3",
    "(Tensor q, Tensor k, Tensor value, Tensor gate, Tensor beta, Tensor(a!) state_cache, "
    "Tensor state_indices, Tensor? has_initial_state, Tensor cu_seqlens, float scale, Tensor(c!) out, "
    "bool batch_invariant=False, Tensor(b!)? checkpoint_states=None, "
    "Tensor? checkpoint_positions=None, Tensor? checkpoint_slots=None, "
    "bool device_plan=False, bool commit_boundary=False, Tensor? A_log=None, Tensor? dt_bias=None, "
    "float? lower_bound=None) -> ()",
)
torch.library.define(
    "attn_gym::gdn_chunk_warpdrive_packed_bwd",
    "(Tensor q, Tensor k, Tensor value, Tensor gate, Tensor beta, Tensor d_output, "
    "Tensor cu_seqlens, bool split, float scale, bool batch_invariant=False, "
    "Tensor? d_final_state=None, Tensor? entry_states=None) "
    "-> (Tensor, Tensor, Tensor, Tensor, Tensor)",
)
torch.library.define(
    "attn_gym::gdn_chunk_warpdrive_packed_bwd_with_state",
    "(Tensor q, Tensor k, Tensor value, Tensor gate, Tensor beta, Tensor d_output, "
    "Tensor initial_state, Tensor? d_final_state, Tensor cu_seqlens, float scale, "
    "bool batch_invariant=False, Tensor? entry_states=None) "
    "-> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)",
)


@functools.cache
def _forward_backend() -> object:
    """Lazily import the optional forward launcher."""
    try:
        return importlib.import_module("attn_gym.linear._delta_rule.warpdrive.launchers.gdn_forward")
    except ImportError as error:
        raise ImportError("the warpdrive GDN backend requires CUDA and attn-gym[linear]") from error


@functools.cache
def _backward_backend() -> object:
    """Lazily import the optional checkpoint-recompute and backward launcher."""
    try:
        return importlib.import_module("attn_gym.linear._delta_rule.warpdrive.launchers.gdn_backward")
    except ImportError as error:
        raise ImportError("the warpdrive GDN backend requires CUDA and attn-gym[linear]") from error


def validate_warpdrive_available(q: Tensor) -> None:
    """Fail before caller-side setup when the optional backend cannot run."""
    _forward_backend().validate_available(q)


def _state_shape(q: Tensor, value: Tensor, rows) -> tuple:
    return (rows, value.shape[2], value.shape[3], q.shape[3])


def _packed_fwd_cuda(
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
    entry_rows: int,
    device_plan: bool = False,
) -> tuple[Tensor, Tensor, Tensor]:
    """Check the operands, then run the fixed-arity forward launcher; its prologue kernel checks
    the packed boundaries."""
    check_packed_forward(
        "GDN",
        q,
        k,
        value,
        gate,
        beta,
        initial_state,
        cu_seqlens,
        scale,
        split,
        batch_invariant,
        output_final_state,
        device_plan,
    )
    validate_warpdrive_available(q)
    q, k, value = (normalize_tma_tensor(tensor) for tensor in (q, k, value))
    if initial_state is not None:
        initial_state = normalize_tma_tensor(initial_state)
    gate, beta = (normalize_scalar_rows(tensor) for tensor in (gate, beta))
    cu_seqlens = normalize_cu_seqlens(cu_seqlens)
    entry_states = q.new_empty(_state_shape(q, value, entry_rows), dtype=torch.float32)
    output, final_state = _forward_backend().run_forward(
        q,
        k,
        value,
        gate,
        beta,
        cu_seqlens,
        initial_state,
        scale=scale,
        output_final_state=output_final_state,
        split=split,
        batch_invariant=batch_invariant,
        device_plan=device_plan,
        # The driver views a non-None buffer as the chain's states, so an empty one stays out.
        entry_states=entry_states if entry_rows else None,
    )
    if final_state is None:
        final_state = q.new_empty((0,), dtype=torch.float32)
    return output, final_state, entry_states


def _packed_fwd_paged_cuda(
    q: Tensor,
    k: Tensor,
    value: Tensor,
    gate: Tensor,
    beta: Tensor,
    state_cache: Tensor,
    state_indices: Tensor,
    has_initial_state: Tensor | None,
    cu_seqlens: Tensor,
    scale: float,
    out: Tensor,
    batch_invariant: bool = False,
    checkpoint_states: Tensor | None = None,
    checkpoint_positions: Tensor | None = None,
    checkpoint_slots: Tensor | None = None,
    device_plan: bool = False,
    commit_boundary: bool = False,
    A_log: Tensor | None = None,
    dt_bias: Tensor | None = None,
    lower_bound: float | None = None,
) -> None:
    """Advance selected pool slots in place and store into ``out``; neither is ever copied. The
    caller's operands are validated before any is normalized into a copy."""
    raw_inputs = check_raw_inputs(GateTransform.SOFTPLUS, gate, A_log, dt_bias, lower_bound)
    check_packed_forward(
        "GDN", q, k, value, gate, beta, None, cu_seqlens, scale, False, batch_invariant, False, device_plan, raw_inputs
    )
    validate_warpdrive_available(q)
    paged_state, out = validate_paged_operator_call(
        q,
        k,
        value,
        gate,
        beta,
        state_cache,
        state_indices,
        has_initial_state,
        cu_seqlens,
        out,
        checkpoint_states,
        checkpoint_positions,
        checkpoint_slots,
        commit_boundary=commit_boundary,
        raw_inputs=raw_inputs,
    )
    q, k, value = (normalize_tma_tensor(tensor) for tensor in (q, k, value))
    gate, beta = (normalize_scalar_rows(tensor) for tensor in (gate, beta))
    cu_seqlens = normalize_cu_seqlens(cu_seqlens)
    _forward_backend().run_forward(
        q,
        k,
        value,
        gate,
        beta,
        cu_seqlens,
        paged_state,
        scale=scale,
        output_final_state=False,
        batch_invariant=batch_invariant,
        device_plan=device_plan,
        out=out,
        raw_inputs=normalize_raw_inputs(raw_inputs),
    )


def _run_packed_bwd(
    q: Tensor,
    k: Tensor,
    value: Tensor,
    gate: Tensor,
    beta: Tensor,
    d_output: Tensor,
    cu_seqlens: Tensor,
    split: bool,
    scale: float,
    batch_invariant: bool = False,
    d_final_state: Tensor | None = None,
    entry_states: Tensor | None = None,
    *,
    initial_state: Tensor | None = None,
) -> tuple[Tensor, ...]:
    """The two backward schemas return one gradient per supplied differentiable input."""
    if initial_state is not None:
        initial_state = normalize_tma_tensor(initial_state)
    q, k, value, d_output = (normalize_tma_tensor(tensor) for tensor in (q, k, value, d_output))
    if d_final_state is not None:
        d_final_state = normalize_tma_tensor(d_final_state)
    gate, beta = (normalize_scalar_rows(tensor) for tensor in (gate, beta))
    cu_seqlens = normalize_cu_seqlens(cu_seqlens)
    entry_states = normalize_saved_states(entry_states)
    *gradients, d_initial_state = _backward_backend().chunk_gdn_bwd_warpdrive_packed(
        q,
        k,
        value,
        gate,
        beta,
        d_output,
        cu_seqlens,
        initial_state,
        d_final_state,
        scale=scale,
        split=split,
        batch_invariant=batch_invariant,
        entry_states=entry_states,
    )
    if d_initial_state is not None:
        gradients.append(d_initial_state)
    return tuple(gradients)


def _packed_bwd_with_state_cuda(
    q: Tensor,
    k: Tensor,
    value: Tensor,
    gate: Tensor,
    beta: Tensor,
    d_output: Tensor,
    initial_state: Tensor,
    d_final_state: Tensor | None,
    cu_seqlens: Tensor,
    scale: float,
    batch_invariant: bool = False,
    entry_states: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    return _run_packed_bwd(
        q,
        k,
        value,
        gate,
        beta,
        d_output,
        cu_seqlens,
        False,
        scale,
        batch_invariant,
        d_final_state,
        entry_states,
        initial_state=initial_state,
    )


torch.library.impl("attn_gym::gdn_chunk_warpdrive_packed_fwd", "CUDA", _packed_fwd_cuda)
torch.library.impl("attn_gym::gdn_chunk_warpdrive_packed_fwd_paged_v3", "CUDA", _packed_fwd_paged_cuda)
torch.library.impl("attn_gym::gdn_chunk_warpdrive_packed_bwd", "CUDA", _run_packed_bwd)
torch.library.impl(
    "attn_gym::gdn_chunk_warpdrive_packed_bwd_with_state",
    "CUDA",
    _packed_bwd_with_state_cuda,
)


@torch.library.register_fake("attn_gym::gdn_chunk_warpdrive_packed_fwd")
def _packed_fwd_fake(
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
    entry_rows: int,
    device_plan: bool = False,
) -> tuple[Tensor, Tensor, Tensor]:
    check_packed_forward(
        "GDN",
        q,
        k,
        value,
        gate,
        beta,
        initial_state,
        cu_seqlens,
        scale,
        split,
        batch_invariant,
        output_final_state,
        device_plan,
    )
    final_shape = _state_shape(q, value, cu_seqlens.shape[0] - 1) if output_final_state else (0,)
    final_state = q.new_empty(final_shape, dtype=torch.float32)
    entry_states = q.new_empty(_state_shape(q, value, entry_rows), dtype=torch.float32)
    return value.new_empty(value.shape), final_state, entry_states


@torch.library.register_fake("attn_gym::gdn_chunk_warpdrive_packed_fwd_paged_v3")
def _packed_fwd_paged_fake(
    q: Tensor,
    k: Tensor,
    value: Tensor,
    gate: Tensor,
    beta: Tensor,
    state_cache: Tensor,
    state_indices: Tensor,
    has_initial_state: Tensor | None,
    cu_seqlens: Tensor,
    scale: float,
    out: Tensor,
    batch_invariant: bool = False,
    checkpoint_states: Tensor | None = None,
    checkpoint_positions: Tensor | None = None,
    checkpoint_slots: Tensor | None = None,
    device_plan: bool = False,
    commit_boundary: bool = False,
    A_log: Tensor | None = None,
    dt_bias: Tensor | None = None,
    lower_bound: float | None = None,
) -> None:
    """The pool, checkpoint and output mutations are declared in the schema."""
    raw_inputs = check_raw_inputs(GateTransform.SOFTPLUS, gate, A_log, dt_bias, lower_bound)
    check_packed_forward(
        "GDN", q, k, value, gate, beta, None, cu_seqlens, scale, False, batch_invariant, False, device_plan, raw_inputs
    )
    check_paged_operator_call(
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
    )


def _compact_gradients(q: Tensor, k: Tensor, value: Tensor, gate: Tensor, beta: Tensor) -> tuple[Tensor, ...]:
    return (
        q.new_empty(q.shape),
        k.new_empty(k.shape),
        value.new_empty(value.shape),
        gate.new_empty(gate.shape, dtype=torch.float32),
        beta.new_empty(beta.shape, dtype=torch.float32),
    )


@torch.library.register_fake("attn_gym::gdn_chunk_warpdrive_packed_bwd")
def _packed_bwd_fake(
    q: Tensor,
    k: Tensor,
    value: Tensor,
    gate: Tensor,
    beta: Tensor,
    d_output: Tensor,
    cu_seqlens: Tensor,
    split: bool,
    scale: float,
    batch_invariant: bool = False,
    d_final_state: Tensor | None = None,
    entry_states: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Describe the five no-state backward gradients."""
    return _compact_gradients(q, k, value, gate, beta)


@torch.library.register_fake("attn_gym::gdn_chunk_warpdrive_packed_bwd_with_state")
def _packed_bwd_with_state_fake(
    q: Tensor,
    k: Tensor,
    value: Tensor,
    gate: Tensor,
    beta: Tensor,
    d_output: Tensor,
    initial_state: Tensor,
    d_final_state: Tensor | None,
    cu_seqlens: Tensor,
    scale: float,
    batch_invariant: bool = False,
    entry_states: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Describe stateful backward gradients, including the initial-state cotangent."""
    state = initial_state if d_final_state is None else d_final_state
    return (*_compact_gradients(q, k, value, gate, beta), state.new_empty(state.shape))


chunk_gdn_warpdrive_packed_fwd_op = torch.ops.attn_gym.gdn_chunk_warpdrive_packed_fwd.default
chunk_gdn_warpdrive_packed_fwd_paged_op = torch.ops.attn_gym.gdn_chunk_warpdrive_packed_fwd_paged_v3.default
chunk_gdn_warpdrive_packed_bwd_op = torch.ops.attn_gym.gdn_chunk_warpdrive_packed_bwd.default
chunk_gdn_warpdrive_packed_bwd_with_state_op = torch.ops.attn_gym.gdn_chunk_warpdrive_packed_bwd_with_state.default


__all__ = [
    "chunk_gdn_warpdrive_packed_bwd_op",
    "chunk_gdn_warpdrive_packed_bwd_with_state_op",
    "chunk_gdn_warpdrive_packed_fwd_op",
    "chunk_gdn_warpdrive_packed_fwd_paged_op",
    "validate_warpdrive_available",
]
