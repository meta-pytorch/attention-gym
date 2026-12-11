# SPDX-License-Identifier: BSD-3-Clause

"""Private registered operators around the optional scalar-GDN warpdrive launchers.

The opaque operators keep CuTeDSL imports and launch-time setup outside captured graphs. Public
input normalization and autograd live in :mod:`attn_gym.linear.gdn.impl.warpdrive`; these operators
own fixed kernel ABIs and device-side boundary validation.
"""

from __future__ import annotations

import importlib

import torch
from torch import Tensor

from attn_gym._backends.cute import normalize_compact_tensor, normalize_tma_tensor
from attn_gym._cu_seqlens import validate_packed_offsets
from attn_gym.linear._delta_rule.operand_layout import (
    normalize_cu_seqlens,
    normalize_scalar_rows,
)
from attn_gym.linear._delta_rule.paged_state import PagedState
from attn_gym.linear._delta_rule.state_checkpoints import (
    state_checkpoints_from_op_args,
    validate_state_checkpoints,
)

# batch_invariant=False is appended so positional calls keep their shape-dependent plans. The
# dispatcher omits trailing arguments set to their schema defaults, so the Python
# implementations and fakes need those defaults too.
torch.library.define(
    "attn_gym::gdn_chunk_warpdrive_packed_fwd",
    "(Tensor q, Tensor k, Tensor value, Tensor gate, Tensor beta, Tensor cu_seqlens, "
    "bool split, float scale, bool batch_invariant=False) -> Tensor",
)
torch.library.define(
    "attn_gym::gdn_chunk_warpdrive_packed_fwd_with_initial_state",
    "(Tensor q, Tensor k, Tensor value, Tensor gate, Tensor beta, Tensor initial_state, "
    "Tensor cu_seqlens, float scale, bool batch_invariant=False) -> Tensor",
)
torch.library.define(
    "attn_gym::gdn_chunk_warpdrive_packed_fwd_with_state",
    "(Tensor q, Tensor k, Tensor value, Tensor gate, Tensor beta, Tensor? initial_state, "
    "Tensor cu_seqlens, float scale, bool batch_invariant=False) -> (Tensor, Tensor)",
)
# The forward of a backward that reads its chain's piece states (``gdn_forward`` in the warpdrive
# GDN driver): ``entry_rows`` sizes them (``entry_state_rows`` in ``warpdrive``); an absent
# ``initial_state`` is zero, and without ``output_final_state`` the final state is empty.
torch.library.define(
    "attn_gym::gdn_chunk_warpdrive_packed_fwd_entry_states",
    "(Tensor q, Tensor k, Tensor value, Tensor gate, Tensor beta, Tensor? initial_state, "
    "Tensor cu_seqlens, float scale, bool output_final_state, SymInt entry_rows) "
    "-> (Tensor, Tensor, Tensor)",
)
torch.library.define(
    "attn_gym::gdn_chunk_warpdrive_packed_fwd_paged",
    "(Tensor q, Tensor k, Tensor value, Tensor gate, Tensor beta, Tensor(a!) state_cache, "
    "Tensor state_indices, Tensor? has_initial_state, Tensor cu_seqlens, float scale, "
    "bool batch_invariant=False, Tensor(b!)? checkpoint_states=None, "
    "Tensor? checkpoint_positions=None, Tensor? checkpoint_slots=None) -> Tensor",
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


def _empty_with_layout(template: Tensor) -> Tensor:
    """Allocate with the template's strides, or contiguously if it broadcasts (stride 0)."""
    if 0 in template.stride():
        return template.new_empty(template.shape)
    return torch.empty_strided(
        template.shape,
        template.stride(),
        dtype=template.dtype,
        device=template.device,
    )


def _copy_to_layout(tensor: Tensor, template: Tensor) -> Tensor:
    """Return a gradient/output with the fake-visible input layout."""
    if tensor.stride() == template.stride():
        return tensor
    return _empty_with_layout(template).copy_(tensor)


def _forward_backend() -> object:
    """Lazily import the optional forward launcher."""
    try:
        return importlib.import_module(
            "attn_gym.linear._delta_rule.warpdrive.launchers.gdn_forward"
        )
    except ImportError as error:
        raise ImportError(
            "the warpdrive GDN backend requires CUDA and attn-gym[linear]"
        ) from error


def _backward_backend() -> object:
    """Lazily import the optional checkpoint-recompute and backward launcher."""
    try:
        return importlib.import_module(
            "attn_gym.linear._delta_rule.warpdrive.launchers.gdn_backward"
        )
    except ImportError as error:
        raise ImportError(
            "the warpdrive GDN backend requires CUDA and attn-gym[linear]"
        ) from error


def validate_warpdrive_available(q: Tensor) -> None:
    """Fail before caller-side setup when the optional backend cannot run."""
    _forward_backend().validate_available(q)


def _packed_fwd_cuda(
    q: Tensor,
    k: Tensor,
    value: Tensor,
    gate: Tensor,
    beta: Tensor,
    cu_seqlens: Tensor,
    split: bool,
    scale: float,
    batch_invariant: bool = False,
) -> Tensor:
    """Run the fixed-arity forward launcher; its prologue kernel checks the packed boundaries."""
    value_template = value
    q, k, value = (normalize_tma_tensor(tensor) for tensor in (q, k, value))
    gate, beta = (normalize_scalar_rows(tensor) for tensor in (gate, beta))
    cu_seqlens = normalize_cu_seqlens(cu_seqlens)
    validate_packed_offsets(cu_seqlens, q.device, require_cuda=True)
    output, _ = _forward_backend().run_forward(
        q,
        k,
        value,
        gate,
        beta,
        cu_seqlens,
        None,
        scale=scale,
        output_final_state=False,
        split=split,
        batch_invariant=batch_invariant,
    )
    return _copy_to_layout(output, value_template)


def _packed_fwd_with_initial_state_cuda(
    q: Tensor,
    k: Tensor,
    value: Tensor,
    gate: Tensor,
    beta: Tensor,
    initial_state: Tensor,
    cu_seqlens: Tensor,
    scale: float,
    batch_invariant: bool = False,
) -> Tensor:
    """Run the fixed-arity forward launcher; its prologue kernel checks the packed boundaries."""
    value_template = value
    q, k, value, initial_state = (
        normalize_tma_tensor(tensor) for tensor in (q, k, value, initial_state)
    )
    gate, beta = (normalize_scalar_rows(tensor) for tensor in (gate, beta))
    cu_seqlens = normalize_cu_seqlens(cu_seqlens)
    validate_packed_offsets(cu_seqlens, q.device, require_cuda=True)
    output, _ = _forward_backend().run_forward(
        q,
        k,
        value,
        gate,
        beta,
        cu_seqlens,
        initial_state,
        scale=scale,
        output_final_state=False,
        batch_invariant=batch_invariant,
    )
    return _copy_to_layout(output, value_template)


def _packed_fwd_with_state_cuda(
    q: Tensor,
    k: Tensor,
    value: Tensor,
    gate: Tensor,
    beta: Tensor,
    initial_state: Tensor | None,
    cu_seqlens: Tensor,
    scale: float,
    batch_invariant: bool = False,
) -> tuple[Tensor, Tensor]:
    """Run the fixed-arity forward launcher; its prologue kernel checks the packed boundaries."""
    value_template, state_template = value, initial_state
    q, k, value = (normalize_tma_tensor(tensor) for tensor in (q, k, value))
    if initial_state is not None:
        initial_state = normalize_tma_tensor(initial_state)
    gate, beta = (normalize_scalar_rows(tensor) for tensor in (gate, beta))
    cu_seqlens = normalize_cu_seqlens(cu_seqlens)
    validate_packed_offsets(cu_seqlens, q.device, require_cuda=True)
    output, final_state = _forward_backend().run_forward(
        q,
        k,
        value,
        gate,
        beta,
        cu_seqlens,
        initial_state,
        scale=scale,
        output_final_state=True,
        batch_invariant=batch_invariant,
    )
    assert final_state is not None
    if state_template is not None:
        final_state = _copy_to_layout(final_state, state_template)
    return _copy_to_layout(output, value_template), final_state


def _entry_state_shape(q: Tensor, value: Tensor, rows) -> tuple:
    """FP32 ``[rows, H, V, K]``: a chain's piece entry states, then its transitions."""
    return (rows, value.shape[2], value.shape[3], q.shape[3])


def _packed_fwd_entry_states_cuda(
    q: Tensor,
    k: Tensor,
    value: Tensor,
    gate: Tensor,
    beta: Tensor,
    initial_state: Tensor | None,
    cu_seqlens: Tensor,
    scale: float,
    output_final_state: bool,
    entry_rows: int,
) -> tuple[Tensor, Tensor, Tensor]:
    """Run the forward launcher, saving the chain's piece states for the backward."""
    value_template, state_template = value, initial_state
    q, k, value = (normalize_tma_tensor(tensor) for tensor in (q, k, value))
    if initial_state is not None:
        initial_state = normalize_tma_tensor(initial_state)
    gate, beta = (normalize_scalar_rows(tensor) for tensor in (gate, beta))
    cu_seqlens = normalize_cu_seqlens(cu_seqlens)
    validate_packed_offsets(cu_seqlens, q.device, require_cuda=True)
    entry_states = q.new_empty(_entry_state_shape(q, value, entry_rows), dtype=torch.float32)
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
        entry_states=entry_states,
    )
    if final_state is None:
        final_state = q.new_empty((0,), dtype=torch.float32)
    elif state_template is not None:
        final_state = _copy_to_layout(final_state, state_template)
    return _copy_to_layout(output, value_template), final_state, entry_states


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
    batch_invariant: bool = False,
    checkpoint_states: Tensor | None = None,
    checkpoint_positions: Tensor | None = None,
    checkpoint_slots: Tensor | None = None,
) -> Tensor:
    """Advance selected pool slots in place; the pool itself is never copied."""
    value_template = value
    q, k, value = (normalize_tma_tensor(tensor) for tensor in (q, k, value))
    gate, beta = (normalize_scalar_rows(tensor) for tensor in (gate, beta))
    cu_seqlens = normalize_cu_seqlens(cu_seqlens)
    validate_packed_offsets(cu_seqlens, q.device, require_cuda=True)
    backend = _forward_backend()
    checkpoints = state_checkpoints_from_op_args(
        checkpoint_states, checkpoint_positions, checkpoint_slots
    )
    validate_state_checkpoints(checkpoints, q, value, cu_seqlens)
    paged_state = PagedState.validate(
        state_cache,
        state_indices,
        has_initial_state,
        num_sequences=cu_seqlens.shape[0] - 1,
        heads=value.shape[2],
        value_dim=value.shape[3],
        key_dim=q.shape[3],
        device=q.device,
        read_only_inputs=(q, k, value, gate, beta, cu_seqlens),
        checkpoints=checkpoints,
    )
    output, _ = backend.run_forward(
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
    )
    return _copy_to_layout(output, value_template)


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
    templates = (q, k, value, gate, beta)
    if initial_state is not None:
        templates = (*templates, initial_state)
        initial_state = normalize_tma_tensor(initial_state)
    q, k, value, d_output = (normalize_tma_tensor(tensor) for tensor in (q, k, value, d_output))
    if d_final_state is not None:
        d_final_state = normalize_tma_tensor(d_final_state)
    gate, beta = (normalize_scalar_rows(tensor) for tensor in (gate, beta))
    cu_seqlens = normalize_cu_seqlens(cu_seqlens)
    if entry_states is not None:
        # The kernels read compact rows; a saved-tensor hook may restore other strides.
        entry_states = normalize_compact_tensor(entry_states, alignment_bytes=16)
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
    return tuple(
        _copy_to_layout(gradient, template)
        for gradient, template in zip(gradients, templates, strict=True)
    )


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
torch.library.impl(
    "attn_gym::gdn_chunk_warpdrive_packed_fwd_with_initial_state",
    "CUDA",
    _packed_fwd_with_initial_state_cuda,
)
torch.library.impl(
    "attn_gym::gdn_chunk_warpdrive_packed_fwd_with_state",
    "CUDA",
    _packed_fwd_with_state_cuda,
)
torch.library.impl(
    "attn_gym::gdn_chunk_warpdrive_packed_fwd_entry_states",
    "CUDA",
    _packed_fwd_entry_states_cuda,
)
torch.library.impl(
    "attn_gym::gdn_chunk_warpdrive_packed_fwd_paged", "CUDA", _packed_fwd_paged_cuda
)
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
    cu_seqlens: Tensor,
    split: bool,
    scale: float,
    batch_invariant: bool = False,
) -> Tensor:
    """Describe the output allocation made by the no-state forward launcher."""
    return _empty_with_layout(value)


@torch.library.register_fake("attn_gym::gdn_chunk_warpdrive_packed_fwd_with_initial_state")
def _packed_fwd_with_initial_state_fake(
    q: Tensor,
    k: Tensor,
    value: Tensor,
    gate: Tensor,
    beta: Tensor,
    initial_state: Tensor,
    cu_seqlens: Tensor,
    scale: float,
    batch_invariant: bool = False,
) -> Tensor:
    """Describe the output-only stateful forward launcher."""
    return _empty_with_layout(value)


@torch.library.register_fake("attn_gym::gdn_chunk_warpdrive_packed_fwd_with_state")
def _packed_fwd_with_state_fake(
    q: Tensor,
    k: Tensor,
    value: Tensor,
    gate: Tensor,
    beta: Tensor,
    initial_state: Tensor | None,
    cu_seqlens: Tensor,
    scale: float,
    batch_invariant: bool = False,
) -> tuple[Tensor, Tensor]:
    """The final state follows the seed layout, or is contiguous FP32 without a seed."""
    if initial_state is None:
        shape = (cu_seqlens.shape[0] - 1, value.shape[2], value.shape[3], q.shape[3])
        final_state = q.new_empty(shape, dtype=torch.float32)
    else:
        final_state = _empty_with_layout(initial_state)
    return _empty_with_layout(value), final_state


@torch.library.register_fake("attn_gym::gdn_chunk_warpdrive_packed_fwd_entry_states")
def _packed_fwd_entry_states_fake(
    q: Tensor,
    k: Tensor,
    value: Tensor,
    gate: Tensor,
    beta: Tensor,
    initial_state: Tensor | None,
    cu_seqlens: Tensor,
    scale: float,
    output_final_state: bool,
    entry_rows: int,
) -> tuple[Tensor, Tensor, Tensor]:
    """The final state as in the with-state forward, or empty; the FP32 piece states."""
    final_state = q.new_empty((0,), dtype=torch.float32)
    if output_final_state:
        _, final_state = _packed_fwd_with_state_fake(
            q, k, value, gate, beta, initial_state, cu_seqlens, scale
        )
    entry_states = q.new_empty(_entry_state_shape(q, value, entry_rows), dtype=torch.float32)
    return _empty_with_layout(value), final_state, entry_states


@torch.library.register_fake("attn_gym::gdn_chunk_warpdrive_packed_fwd_paged")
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
    batch_invariant: bool = False,
    checkpoint_states: Tensor | None = None,
    checkpoint_positions: Tensor | None = None,
    checkpoint_slots: Tensor | None = None,
) -> Tensor:
    """Describe the paged forward launcher; the pool mutation is declared in the schema."""
    return _empty_with_layout(value)


def _gradient_allocation(tensor: Tensor) -> Tensor:
    """Match the CUDA wrapper's exact-layout gradient allocation."""
    return _empty_with_layout(tensor)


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
    return tuple(_gradient_allocation(tensor) for tensor in (q, k, value, gate, beta))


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
    return (
        *(_gradient_allocation(tensor) for tensor in (q, k, value, gate, beta)),
        _empty_with_layout(initial_state),
    )


chunk_gdn_warpdrive_packed_fwd_op = torch.ops.attn_gym.gdn_chunk_warpdrive_packed_fwd.default
chunk_gdn_warpdrive_packed_fwd_with_initial_state_op = (
    torch.ops.attn_gym.gdn_chunk_warpdrive_packed_fwd_with_initial_state.default
)
chunk_gdn_warpdrive_packed_fwd_with_state_op = (
    torch.ops.attn_gym.gdn_chunk_warpdrive_packed_fwd_with_state.default
)
chunk_gdn_warpdrive_packed_fwd_entry_states_op = (
    torch.ops.attn_gym.gdn_chunk_warpdrive_packed_fwd_entry_states.default
)
chunk_gdn_warpdrive_packed_fwd_paged_op = (
    torch.ops.attn_gym.gdn_chunk_warpdrive_packed_fwd_paged.default
)
chunk_gdn_warpdrive_packed_bwd_op = torch.ops.attn_gym.gdn_chunk_warpdrive_packed_bwd.default
chunk_gdn_warpdrive_packed_bwd_with_state_op = (
    torch.ops.attn_gym.gdn_chunk_warpdrive_packed_bwd_with_state.default
)


__all__ = [
    "chunk_gdn_warpdrive_packed_bwd_op",
    "chunk_gdn_warpdrive_packed_bwd_with_state_op",
    "chunk_gdn_warpdrive_packed_fwd_entry_states_op",
    "chunk_gdn_warpdrive_packed_fwd_op",
    "chunk_gdn_warpdrive_packed_fwd_paged_op",
    "chunk_gdn_warpdrive_packed_fwd_with_initial_state_op",
    "chunk_gdn_warpdrive_packed_fwd_with_state_op",
    "validate_warpdrive_available",
]
