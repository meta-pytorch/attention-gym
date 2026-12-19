# SPDX-License-Identifier: BSD-3-Clause

"""Private registered operators around the optional scalar-GDN warpdrive launchers.

The opaque operators keep CuTeDSL imports and launch-time setup outside captured graphs. Public
input normalization and autograd live in :mod:`attn_gym.linear.gdn.impl.warpdrive`; these operators
own fixed kernel ABIs and device-side boundary validation.
"""

from __future__ import annotations

import importlib
from functools import partial

import torch
from torch import Tensor

from attn_gym._backends.cute import normalize_tma_tensor, tensor_supports_contiguous_dim
from attn_gym._cu_seqlens import validate_packed_offsets
from attn_gym.linear._delta_rule.operand_layout import (
    normalize_cu_seqlens,
    normalize_saved_states,
    normalize_scalar_rows,
    require_rank4,
)
from attn_gym.linear._delta_rule.paged_state import PagedState
from attn_gym.linear._delta_rule.replay import replay_decode_by_chunk_forward
from attn_gym.linear._delta_rule.replay_ops import _paged_replay_backend
from attn_gym.linear._delta_rule.span import pack_dense_batch
from attn_gym.linear._delta_rule.state_checkpoints import (
    state_checkpoint_op_args,
    state_checkpoints_from_op_args,
    validate_state_checkpoints,
)
from attn_gym.linear.types import ReplayState, StateCheckpoints

# All results are compact whatever the operand strides: the launchers allocate them so, and
# reproducing a caller's gapped token rows (V unbound from a fused QKV projection) would cost
# a copy here and slow the caller's next op.

# The non-paged forward. An absent ``initial_state`` is zero; without ``output_final_state`` the
# final state is empty. ``entry_rows`` sizes the piece states a chain backward reads
# (``entry_state_rows`` in ``warpdrive``; NOTE [Piece entry states] in the warpdrive KDA driver),
# returned in the third output; 0 saves none and returns an empty buffer.
torch.library.define(
    "attn_gym::gdn_chunk_warpdrive_packed_fwd",
    "(Tensor q, Tensor k, Tensor value, Tensor gate, Tensor beta, Tensor? initial_state, "
    "Tensor cu_seqlens, float scale, bool split, bool batch_invariant, bool output_final_state, "
    "SymInt entry_rows) -> (Tensor, Tensor, Tensor)",
)
# The dispatcher omits trailing arguments set to their schema defaults, so the Python
# implementations and fakes below need those defaults too.
torch.library.define(
    "attn_gym::gdn_chunk_warpdrive_packed_fwd_paged",
    "(Tensor q, Tensor k, Tensor value, Tensor gate, Tensor beta, Tensor(a!) state_cache, "
    "Tensor state_indices, Tensor? has_initial_state, Tensor cu_seqlens, float scale, "
    "bool batch_invariant=False, Tensor(b!)? checkpoint_states=None, "
    "Tensor? checkpoint_positions=None, Tensor? checkpoint_slots=None, Tensor? write_state=None) -> Tensor",
)
# One-token replay decode (``replay.ReplayDecodeForward``): q, k, value [B, 1, ...] BF16, gate and
# beta [B, 1, H] FP32; returns the [B, 1, H, V] BF16 output. ``batch_invariant`` reaches only the
# chunk replay that serves pools and replay buffers without 16-byte rows.
torch.library.define(
    "attn_gym::gdn_chunk_warpdrive_replay_decode",
    "(Tensor q, Tensor k, Tensor value, Tensor gate, Tensor beta, Tensor(a!) state_cache, "
    "Tensor(b!) replay_q, Tensor(c!) replay_k, Tensor(d!) replay_v, Tensor(e!) replay_gate, "
    "Tensor(f!) replay_beta, Tensor(g!) replay_count, Tensor state_indices, Tensor? has_initial_state, "
    "float scale, bool batch_invariant, Tensor(h!)? checkpoint_states=None, "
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


def _forward_backend() -> object:
    """Lazily import the optional forward launcher."""
    try:
        return importlib.import_module("attn_gym.linear._delta_rule.warpdrive.launchers.gdn_forward")
    except ImportError as error:
        raise ImportError("the warpdrive GDN backend requires CUDA and attn-gym[linear]") from error


def _replay_decode_backend() -> object:
    """Lazily import the row-j replay decode kernel."""
    try:
        return importlib.import_module("attn_gym.linear._delta_rule.warpdrive.gdn_replay_decode")
    except ImportError as error:
        raise ImportError("the warpdrive GDN backend requires CUDA and attn-gym[linear]") from error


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
) -> tuple[Tensor, Tensor, Tensor]:
    """Run the fixed-arity forward launcher; its prologue kernel checks the packed boundaries."""
    require_rank4(q=q, value=value)
    q, k, value = (normalize_tma_tensor(tensor) for tensor in (q, k, value))
    if initial_state is not None:
        initial_state = normalize_tma_tensor(initial_state)
    gate, beta = (normalize_scalar_rows(tensor) for tensor in (gate, beta))
    cu_seqlens = normalize_cu_seqlens(cu_seqlens)
    validate_packed_offsets(cu_seqlens, q.device, require_cuda=True)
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
    batch_invariant: bool = False,
    checkpoint_states: Tensor | None = None,
    checkpoint_positions: Tensor | None = None,
    checkpoint_slots: Tensor | None = None,
    write_state: Tensor | None = None,
) -> Tensor:
    """Advance selected pool slots in place; the pool itself is never copied."""
    q, k, value = (normalize_tma_tensor(tensor) for tensor in (q, k, value))
    gate, beta = (normalize_scalar_rows(tensor) for tensor in (gate, beta))
    cu_seqlens = normalize_cu_seqlens(cu_seqlens)
    validate_packed_offsets(cu_seqlens, q.device, require_cuda=True)
    backend = _forward_backend()
    checkpoints = state_checkpoints_from_op_args(checkpoint_states, checkpoint_positions, checkpoint_slots)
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
        write_state=write_state,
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
    return output


def _replay_decode_cuda(
    q: Tensor,
    k: Tensor,
    value: Tensor,
    gate: Tensor,
    beta: Tensor,
    state_cache: Tensor,
    replay_q: Tensor,
    replay_k: Tensor,
    replay_v: Tensor,
    replay_gate: Tensor,
    replay_beta: Tensor,
    replay_count: Tensor,
    state_indices: Tensor,
    has_initial_state: Tensor | None,
    scale: float,
    batch_invariant: bool,
    checkpoint_states: Tensor | None = None,
    checkpoint_positions: Tensor | None = None,
    checkpoint_slots: Tensor | None = None,
) -> Tensor:
    """Decode with the row-j kernel when the pool and replay rows are 16-byte vectors; otherwise
    replay the chunk through the paged forward, which addresses any element-aligned rows."""
    # The public wrapper skips its own check under torch.compile, and both routes mutate caches.
    validate_warpdrive_available(q)
    replay_state = ReplayState(replay_q, replay_k, replay_v, replay_gate, replay_beta, replay_count)
    rows = (state_cache, replay_q, replay_k, replay_v)
    if not all(tensor_supports_contiguous_dim(tensor, alignment_bytes=16) for tensor in rows):
        return replay_decode_by_chunk_forward(
            q, k, value, gate, beta, state_cache, state_indices, replay_state,
            has_initial_state=has_initial_state,
            state_checkpoints=state_checkpoints_from_op_args(checkpoint_states, checkpoint_positions, checkpoint_slots),
            paged_forward=partial(_paged_chunk_state_forward, scale=scale, batch_invariant=batch_invariant),
        )  # fmt: skip
    # Kernel resolution and allocations run before the counts kernel commits this token.
    with torch.cuda.device(q.device):
        launch = _replay_decode_backend().build_gdn_replay_decode(
            q.shape[-1],
            value.shape[-1],
            state_cache.dtype,
            has_initial_state=has_initial_state is not None,
            checkpoint_dtype=None if checkpoint_states is None else checkpoint_states.dtype,
        )
        tokens = [normalize_tma_tensor(tensor[:, 0]) for tensor in (q, k, value)]
        output = value.new_empty((value.shape[0], *value.shape[2:]))
        # The counts kernel validates aliasing against the caller's views, not their copies.
        counts, _, _, publish_slots = _paged_replay_backend().prepare_decode_counts(
            q, k, value, gate, beta, state_cache, *replay_state, state_indices, has_initial_state,
            checkpoint_states, checkpoint_positions, checkpoint_slots, chunk_replay=False,
        )  # fmt: skip
        launch(
            output,
            *tokens, gate[:, 0], beta[:, 0], *replay_state[:-1], state_cache, state_indices, counts,
            has_initial_state, checkpoint_states, publish_slots if checkpoint_states is not None else None,
            scale=scale,
        )  # fmt: skip
    return output.unsqueeze(1)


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
    state_checkpoints: StateCheckpoints | None = None,
    write_state: Tensor | None = None,
) -> Tensor:
    """Advance selected state-cache slots with the paged warpdrive GDN forward."""
    batch = q.shape[0]
    output_shape = value.shape
    if cu_seqlens is None:
        cu_seqlens, q, k, value, gate, beta = pack_dense_batch(q, k, value, gate, beta)
    elif batch != 1:
        raise ValueError("packed cu_seqlens require q to have batch size one")

    output = chunk_gdn_warpdrive_packed_fwd_paged_op(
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
        batch_invariant,
        *state_checkpoint_op_args(state_checkpoints),
        write_state,
    )
    return output.reshape(output_shape)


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
torch.library.impl("attn_gym::gdn_chunk_warpdrive_packed_fwd_paged", "CUDA", _packed_fwd_paged_cuda)
torch.library.impl("attn_gym::gdn_chunk_warpdrive_replay_decode", "CUDA", _replay_decode_cuda)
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
) -> tuple[Tensor, Tensor, Tensor]:
    final_shape = _state_shape(q, value, cu_seqlens.shape[0] - 1) if output_final_state else (0,)
    final_state = q.new_empty(final_shape, dtype=torch.float32)
    entry_states = q.new_empty(_state_shape(q, value, entry_rows), dtype=torch.float32)
    return value.new_empty(value.shape), final_state, entry_states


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
    write_state: Tensor | None = None,
) -> Tensor:
    """Describe the paged forward launcher; the pool mutation is declared in the schema."""
    return value.new_empty(value.shape)


@torch.library.register_fake("attn_gym::gdn_chunk_warpdrive_replay_decode")
def _replay_decode_fake(
    q: Tensor,
    k: Tensor,
    value: Tensor,
    gate: Tensor,
    beta: Tensor,
    state_cache: Tensor,
    replay_q: Tensor,
    replay_k: Tensor,
    replay_v: Tensor,
    replay_gate: Tensor,
    replay_beta: Tensor,
    replay_count: Tensor,
    state_indices: Tensor,
    has_initial_state: Tensor | None,
    scale: float,
    batch_invariant: bool,
    checkpoint_states: Tensor | None = None,
    checkpoint_positions: Tensor | None = None,
    checkpoint_slots: Tensor | None = None,
) -> Tensor:
    """Describe the compact decode output; the cache mutations are declared in the schema."""
    return value.new_empty(value.shape)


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
chunk_gdn_warpdrive_packed_fwd_paged_op = torch.ops.attn_gym.gdn_chunk_warpdrive_packed_fwd_paged.default
chunk_gdn_warpdrive_replay_decode_op = torch.ops.attn_gym.gdn_chunk_warpdrive_replay_decode.default
chunk_gdn_warpdrive_packed_bwd_op = torch.ops.attn_gym.gdn_chunk_warpdrive_packed_bwd.default
chunk_gdn_warpdrive_packed_bwd_with_state_op = torch.ops.attn_gym.gdn_chunk_warpdrive_packed_bwd_with_state.default


__all__ = [
    "chunk_gdn_warpdrive_packed_bwd_op",
    "chunk_gdn_warpdrive_packed_bwd_with_state_op",
    "chunk_gdn_warpdrive_packed_fwd_op",
    "chunk_gdn_warpdrive_packed_fwd_paged_op",
    "chunk_gdn_warpdrive_replay_decode_op",
    "validate_warpdrive_available",
]
