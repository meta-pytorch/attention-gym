# SPDX-License-Identifier: BSD-3-Clause

"""Private KDA operators around the shared warpdrive launchers."""

from __future__ import annotations

import functools
import importlib
from collections.abc import Callable

import torch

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

# The non-paged forward. An absent ``initial_state`` is zero; without ``output_final_state`` the
# final state is empty. ``entry_rows`` sizes the piece entry states a chain backward reads (NOTE
# [Piece entry states] in the warpdrive KDA driver; ``entry_state_rows`` in ``warpdrive``),
# returned in the third output; 0 saves none and returns an empty buffer.
torch.library.define(
    "attn_gym::kda_chunk_warpdrive_packed_fwd",
    "(Tensor q, Tensor k, Tensor v, Tensor gate, Tensor beta, Tensor? initial_state, "
    "Tensor cu_seqlens, float scale, bool split, bool batch_invariant, bool output_final_state, "
    "bool fastmath, bool nonempty, str intra_chunk_dtypes, bool exact_recompute, "
    "SymInt entry_rows, bool device_plan=False) -> (Tensor, Tensor, Tensor)",
)
# Append new arguments so existing positional calls still bind. Defaults keep the original
# operand precision for the Q/K/V dtype and the shape-dependent work plans, not the historical
# rounding of backward intermediates.
# The paged forward checks that it can store into ``out``, not that ``out`` aliases nothing, and
# leaves its autograd version alone: its caller owns both (``paged_call.py``).
torch.library.define(
    "attn_gym::kda_chunk_warpdrive_packed_fwd_paged_v3",
    "(Tensor q, Tensor k, Tensor v, Tensor gate, Tensor beta, Tensor(a!) state_cache, "
    "Tensor state_indices, Tensor? has_initial_state, Tensor cu_seqlens, float scale, Tensor(c!) out, "
    'str intra_chunk_dtypes="bf16", bool batch_invariant=False, Tensor(b!)? checkpoint_states=None, '
    "Tensor? checkpoint_positions=None, Tensor? checkpoint_slots=None, "
    "bool device_plan=False, bool commit_boundary=False, Tensor? A_log=None, Tensor? dt_bias=None, "
    "float? lower_bound=None) -> ()",
)
torch.library.define(
    "attn_gym::kda_chunk_warpdrive_packed_local_bwd",
    "(Tensor q, Tensor k, Tensor v, Tensor gate, Tensor beta, Tensor d_output, "
    "Tensor cu_seqlens, bool split, float scale, bool fastmath=True, "
    'str intra_chunk_dtypes="bf16", bool batch_invariant=False, Tensor? entry_states=None) '
    "-> (Tensor, Tensor, Tensor, Tensor, Tensor)",
)
# Fixed-arity pair over one launcher: only the with-state backward returns the entry cotangent.
torch.library.define(
    "attn_gym::kda_chunk_warpdrive_packed_bwd_with_state",
    "(Tensor q, Tensor k, Tensor v, Tensor gate, Tensor beta, Tensor d_output, "
    "Tensor cu_seqlens, Tensor initial_state, Tensor? d_final_state, float scale, "
    'bool fastmath=True, str intra_chunk_dtypes="bf16", bool batch_invariant=False, '
    "Tensor? entry_states=None) -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)",
)
torch.library.define(
    "attn_gym::kda_chunk_warpdrive_packed_bwd_with_exit_cotangent",
    "(Tensor q, Tensor k, Tensor v, Tensor gate, Tensor beta, Tensor d_output, "
    "Tensor cu_seqlens, Tensor? d_final_state, float scale, bool fastmath=True, "
    'str intra_chunk_dtypes="bf16", bool batch_invariant=False, Tensor? entry_states=None) '
    "-> (Tensor, Tensor, Tensor, Tensor, Tensor)",
)


@functools.cache
def _forward_backend():
    """Lazily import the optional forward launcher."""
    try:
        return importlib.import_module("attn_gym.linear._delta_rule.warpdrive.launchers.forward")
    except ImportError as error:
        raise ImportError("the warpdrive KDA backend requires CUDA and attn-gym[linear]") from error


def _backend(q: torch.Tensor):
    """Import and preflight the optional backend before launching asynchronous work."""
    backend = _forward_backend()
    backend.validate_available(q)
    return backend


def validate_warpdrive_available(q: torch.Tensor) -> None:
    """Fail before caller-side setup when the optional backend cannot run."""
    _backend(q)


def _normalize_operands(q, k, value, gate, beta, cu_seqlens, *states):
    """Copy only the operands whose layout the kernels cannot address; ``states`` may hold ``None``."""
    return (
        *(normalize_tma_tensor(tensor) for tensor in (q, k, value, gate)),
        normalize_scalar_rows(beta),
        normalize_cu_seqlens(cu_seqlens),
        *(None if state is None else normalize_tma_tensor(state) for state in states),
    )


def _empty_like_token_operand(tensor: torch.Tensor) -> torch.Tensor:
    """Allocate a ``[1, T, ...]`` result as the launchers do: like the operand's token rows."""
    return torch.empty_like(tensor.select(0, 0)).unsqueeze(0)


def _restore_layout(
    result: torch.Tensor,
    normalized: torch.Tensor,
    template: torch.Tensor,
    allocate: Callable[[torch.Tensor], torch.Tensor] = _empty_like_token_operand,
) -> torch.Tensor:
    """Give a result computed from a normalized operand the layout ``allocate(template)`` that
    the fake declares. The launchers allocate results like their operand, so a result whose
    operand was not copied already has it. The expected strides come from a meta-device
    allocation, so storage is allocated only when the layout differs and a copy is needed."""
    if normalized is template:
        return result
    expected = allocate(template.to("meta")).stride()
    if result.stride() == expected:
        return result
    out = torch.empty_strided(result.shape, expected, dtype=result.dtype, device=result.device)
    return out.copy_(result)


def _entry_state_shape(q, value, rows):
    # Lazy like the launchers: ``import attn_gym.linear`` loads no warpdrive module. This one
    # imports nothing else, so fake implementations work without CuTeDSL.
    from attn_gym.linear._delta_rule.warpdrive.drivers.entry_states import entry_state_shape

    return entry_state_shape(rows, value.shape[2], value.shape[3], q.shape[3])


def _final_state_shape(q, value, cu_seqlens):
    """FP32 ``[N, H, V, K]``: one state per packed sequence."""
    return (cu_seqlens.shape[0] - 1, value.shape[2], value.shape[3], q.shape[3])


def _packed_fwd_cuda(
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
    fastmath,
    nonempty,
    intra_chunk_dtypes,
    exact_recompute,
    entry_rows,
    device_plan: bool = False,
):
    check_packed_forward(
        "KDA",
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
    if output_final_state and initial_state is None:
        # The launcher seeds the final state from a buffer. A zero entry state has no cotangent,
        # so the autograd backward still skips every state access.
        initial_state = torch.zeros(_final_state_shape(q, value, cu_seqlens), dtype=torch.float32, device=q.device)
    template, state_template = value, initial_state
    q, k, value, gate, beta, cu_seqlens, initial_state = _normalize_operands(
        q, k, value, gate, beta, cu_seqlens, initial_state
    )
    entry_states = torch.empty(_entry_state_shape(q, value, entry_rows), dtype=torch.float32, device=q.device)
    output, final_state = _backend(q).run_forward(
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
        fastmath=fastmath,
        intra_chunk_dtypes=intra_chunk_dtypes,
        nonempty=nonempty,
        batch_invariant=batch_invariant,
        exact_recompute=exact_recompute,
        device_plan=device_plan,
        # The driver views a non-None buffer as the chain's states, so an empty one stays out.
        entry_states=entry_states if entry_rows else None,
    )
    if final_state is None:
        final_state = q.new_empty((0,), dtype=torch.float32)
    else:
        final_state = _restore_layout(final_state, initial_state, state_template, torch.empty_like)
    return _restore_layout(output, value, template), final_state, entry_states


# The dispatcher drops trailing arguments left at their schema default, so the Python impls and
# fakes of the ops with defaults repeat them.
def _packed_fwd_paged_cuda(
    q,
    k,
    value,
    gate,
    beta,
    state_cache,
    state_indices,
    has_initial_state,
    cu_seqlens,
    scale,
    out,
    intra_chunk_dtypes="bf16",
    batch_invariant=False,
    checkpoint_states=None,
    checkpoint_positions=None,
    checkpoint_slots=None,
    device_plan: bool = False,
    commit_boundary=False,
    A_log=None,
    dt_bias=None,
    lower_bound=None,
):
    """Advance selected pool slots in place and store into ``out``; neither is ever copied. The
    caller's operands are validated before any is normalized into a copy."""
    raw_inputs = check_raw_inputs(GateTransform.BOUNDED, gate, A_log, dt_bias, lower_bound)
    check_packed_forward(
        "KDA", q, k, value, gate, beta, None, cu_seqlens, scale, False, batch_invariant, False, device_plan, raw_inputs
    )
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
    q, k, value, gate, beta, cu_seqlens = _normalize_operands(q, k, value, gate, beta, cu_seqlens)
    _backend(q).run_forward(
        q,
        k,
        value,
        gate,
        beta,
        cu_seqlens,
        paged_state,
        scale=scale,
        output_final_state=False,
        intra_chunk_dtypes=intra_chunk_dtypes,
        batch_invariant=batch_invariant,
        out=out,
        device_plan=device_plan,
        raw_inputs=normalize_raw_inputs(raw_inputs),
    )


def _packed_bwd_cuda(
    q,
    k,
    value,
    gate,
    beta,
    d_output,
    cu_seqlens,
    initial_state,
    d_final_state,
    scale,
    split,
    fastmath,
    intra_chunk_dtypes,
    batch_invariant,
    entry_states=None,
):
    from attn_gym.linear._delta_rule.warpdrive.launchers.backward import (
        chunk_delta_rule_bwd_warpdrive_packed,
    )

    templates = (q, k, value, gate, beta)
    *normalized, cu_seqlens, d_output, initial_state, d_final_state = _normalize_operands(
        q, k, value, gate, beta, cu_seqlens, d_output, initial_state, d_final_state
    )
    entry_states = normalize_saved_states(entry_states)
    *gradients, d_initial_state = chunk_delta_rule_bwd_warpdrive_packed(
        *normalized,
        d_output,
        cu_seqlens,
        scale=scale,
        split=split,
        initial_state=initial_state,
        d_final_state=d_final_state,
        fastmath=fastmath,
        intra_chunk_dtypes=intra_chunk_dtypes,
        batch_invariant=batch_invariant,
        entry_states=entry_states,
    )
    return (
        *(_restore_layout(*operand) for operand in zip(gradients, normalized, templates, strict=True)),
        d_initial_state,
    )


def _packed_local_bwd_cuda(
    q,
    k,
    value,
    gate,
    beta,
    d_output,
    cu_seqlens,
    split,
    scale,
    fastmath=True,
    intra_chunk_dtypes="bf16",
    batch_invariant=False,
    entry_states=None,
):
    return _packed_bwd_cuda(
        q,
        k,
        value,
        gate,
        beta,
        d_output,
        cu_seqlens,
        None,
        None,
        scale,
        split,
        fastmath,
        intra_chunk_dtypes,
        batch_invariant,
        entry_states,
    )[:5]


def _packed_bwd_with_state_cuda(
    q,
    k,
    value,
    gate,
    beta,
    d_output,
    cu_seqlens,
    initial_state,
    d_final_state,
    scale,
    fastmath=True,
    intra_chunk_dtypes="bf16",
    batch_invariant=False,
    entry_states=None,
):
    return _packed_bwd_cuda(
        q,
        k,
        value,
        gate,
        beta,
        d_output,
        cu_seqlens,
        initial_state,
        d_final_state,
        scale,
        False,
        fastmath,
        intra_chunk_dtypes,
        batch_invariant,
        entry_states,
    )


def _packed_bwd_with_exit_cotangent_cuda(
    q,
    k,
    value,
    gate,
    beta,
    d_output,
    cu_seqlens,
    d_final_state,
    scale,
    fastmath=True,
    intra_chunk_dtypes="bf16",
    batch_invariant=False,
    entry_states=None,
):
    return _packed_bwd_cuda(
        q,
        k,
        value,
        gate,
        beta,
        d_output,
        cu_seqlens,
        None,
        d_final_state,
        scale,
        False,
        fastmath,
        intra_chunk_dtypes,
        batch_invariant,
        entry_states,
    )[:5]


torch.library.impl("attn_gym::kda_chunk_warpdrive_packed_fwd", "CUDA", _packed_fwd_cuda)
torch.library.impl("attn_gym::kda_chunk_warpdrive_packed_fwd_paged_v3", "CUDA", _packed_fwd_paged_cuda)
torch.library.impl("attn_gym::kda_chunk_warpdrive_packed_local_bwd", "CUDA", _packed_local_bwd_cuda)
torch.library.impl("attn_gym::kda_chunk_warpdrive_packed_bwd_with_state", "CUDA", _packed_bwd_with_state_cuda)
torch.library.impl(
    "attn_gym::kda_chunk_warpdrive_packed_bwd_with_exit_cotangent",
    "CUDA",
    _packed_bwd_with_exit_cotangent_cuda,
)


@torch.library.register_fake("attn_gym::kda_chunk_warpdrive_packed_fwd")
def _packed_fwd_fake(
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
    fastmath,
    nonempty,
    intra_chunk_dtypes,
    exact_recompute,
    entry_rows,
    device_plan: bool = False,
):
    """The final state follows the seed layout, is contiguous FP32 without a seed, or is empty;
    then the FP32 piece entry states."""
    check_packed_forward(
        "KDA",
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
    final_state = q.new_empty((0,), dtype=torch.float32)
    if output_final_state:
        final_state = (
            q.new_empty(_final_state_shape(q, value, cu_seqlens), dtype=torch.float32)
            if initial_state is None
            else torch.empty_like(initial_state)
        )
    entry_states = q.new_empty(_entry_state_shape(q, value, entry_rows), dtype=torch.float32)
    return _empty_like_token_operand(value), final_state, entry_states


@torch.library.register_fake("attn_gym::kda_chunk_warpdrive_packed_fwd_paged_v3")
def _packed_fwd_paged_fake(
    q,
    k,
    value,
    gate,
    beta,
    state_cache,
    state_indices,
    has_initial_state,
    cu_seqlens,
    scale,
    out,
    intra_chunk_dtypes="bf16",
    batch_invariant=False,
    checkpoint_states=None,
    checkpoint_positions=None,
    checkpoint_slots=None,
    device_plan: bool = False,
    commit_boundary=False,
    A_log=None,
    dt_bias=None,
    lower_bound=None,
):
    """The pool, checkpoint and output mutations are declared in the schema."""
    raw_inputs = check_raw_inputs(GateTransform.BOUNDED, gate, A_log, dt_bias, lower_bound)
    check_packed_forward(
        "KDA", q, k, value, gate, beta, None, cu_seqlens, scale, False, batch_invariant, False, device_plan, raw_inputs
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


def _token_gradients_fake(q, k, value, gate, beta):
    """One gradient per token operand, as the backward launchers allocate them."""
    return tuple(_empty_like_token_operand(tensor) for tensor in (q, k, value, gate, beta))


@torch.library.register_fake("attn_gym::kda_chunk_warpdrive_packed_local_bwd")
def _packed_local_bwd_fake(
    q,
    k,
    value,
    gate,
    beta,
    d_output,
    cu_seqlens,
    split,
    scale,
    fastmath=True,
    intra_chunk_dtypes="bf16",
    batch_invariant=False,
    entry_states=None,
):
    return _token_gradients_fake(q, k, value, gate, beta)


@torch.library.register_fake("attn_gym::kda_chunk_warpdrive_packed_bwd_with_state")
def _packed_bwd_with_state_fake(
    q,
    k,
    value,
    gate,
    beta,
    d_output,
    cu_seqlens,
    initial_state,
    d_final_state,
    scale,
    fastmath=True,
    intra_chunk_dtypes="bf16",
    batch_invariant=False,
    entry_states=None,
):
    # The launcher allocates a compact FP32 cotangent whatever the entry state's outer strides.
    return (
        *_token_gradients_fake(q, k, value, gate, beta),
        initial_state.new_empty(initial_state.shape),
    )


@torch.library.register_fake("attn_gym::kda_chunk_warpdrive_packed_bwd_with_exit_cotangent")
def _packed_bwd_with_exit_cotangent_fake(
    q,
    k,
    value,
    gate,
    beta,
    d_output,
    cu_seqlens,
    d_final_state,
    scale,
    fastmath=True,
    intra_chunk_dtypes="bf16",
    batch_invariant=False,
    entry_states=None,
):
    return _token_gradients_fake(q, k, value, gate, beta)


chunk_warpdrive_packed_fwd_op = torch.ops.attn_gym.kda_chunk_warpdrive_packed_fwd.default
chunk_warpdrive_packed_fwd_paged_op = torch.ops.attn_gym.kda_chunk_warpdrive_packed_fwd_paged_v3.default
chunk_warpdrive_packed_local_bwd_op = torch.ops.attn_gym.kda_chunk_warpdrive_packed_local_bwd.default
chunk_warpdrive_packed_bwd_with_state_op = torch.ops.attn_gym.kda_chunk_warpdrive_packed_bwd_with_state.default
chunk_warpdrive_packed_bwd_with_exit_cotangent_op = (
    torch.ops.attn_gym.kda_chunk_warpdrive_packed_bwd_with_exit_cotangent.default
)


__all__ = [
    "chunk_warpdrive_packed_bwd_with_exit_cotangent_op",
    "chunk_warpdrive_packed_bwd_with_state_op",
    "chunk_warpdrive_packed_fwd_op",
    "chunk_warpdrive_packed_fwd_paged_op",
    "chunk_warpdrive_packed_local_bwd_op",
    "validate_warpdrive_available",
]
