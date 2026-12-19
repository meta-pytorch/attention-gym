# SPDX-License-Identifier: BSD-3-Clause

"""Replay-backed paged chunk KDA and GDN, shared by the fused and warpdrive backends.

``state_cache`` holds each slot's state at its last complete 64-token chunk boundary and
``replay_state`` the unfinished suffix (see ``paged_chunk_kda`` and ``paged_chunk_gdn``).
The Triton replay-cache kernels manage the 64-token tail buffer and per-sequence ``write_state``
masks; a chunk backend supplies ``paged_forward`` below, which reads and conditionally
advances ``state_cache`` in place, and may supply a ``decode_forward`` that replaces the chunk
replay of one-token decode. Because both backends' chunk forwards are prefix-invariant and
restart exactly from an FP32 boundary state, replay reproduces the backend's ``chunk_kda`` or
``chunk_gdn`` over the whole stream whenever both run the same plan (docs/linear.md).
"""

from __future__ import annotations

from functools import partial
from typing import Protocol

import torch

from attn_gym.linear._delta_rule.chunk_schedule import chunk_capacity
from attn_gym.linear._delta_rule.constants import DEFAULT_CHUNK_SIZE as _CHUNK_SIZE
from attn_gym.linear._delta_rule.replay_ops import (
    chunk_replay_decode_prepare_op,
    chunk_replay_prefill_commit_op,
    chunk_replay_prefill_prepare_op,
    copy_replay_tails_op,
)
from attn_gym.linear._delta_rule.span import dense_cu_seqlens
from attn_gym.linear._delta_rule.state_checkpoints import state_checkpoint_op_args
from attn_gym.linear._delta_rule.validation import require_inference_only
from attn_gym.linear.types import ReplayState, StateCheckpoints


class PagedChunkForward(Protocol):
    """A state-only paged chunk forward that reads and optionally updates ``state_cache`` in place.

    Its optional ``state_checkpoints`` count from each packed sequence's start, and ``write_state``
    selects which sequences commit their exit state (leaving non-committing resumed slots untouched
    and zeroing fresh slots).
    """

    def __call__(
        self,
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
        write_state: torch.Tensor | None = None,
    ) -> torch.Tensor: ...


class ReplayDecodeForward(Protocol):
    """A one-token replay decode: appends each sequence's token to its replay tail, advances the
    counts and, when the token completes a 64-token chunk, the state pool and its optional
    checkpoint. Inputs are BF16 Q/K/V and FP32 gate/beta shaped ``[B, 1, ...]``; returns the
    ``[B, 1, H, V]`` output in V's dtype, bitwise equal (up to the sign of exact zeros) to
    ``replay_decode_by_chunk_forward`` over the backend's paged forward."""

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        gate: torch.Tensor,
        beta: torch.Tensor,
        state_cache: torch.Tensor,
        state_indices: torch.Tensor,
        replay_state: ReplayState,
        *,
        has_initial_state: torch.Tensor | None,
        state_checkpoints: StateCheckpoints | None,
    ) -> torch.Tensor: ...


def replay_chunk_capacity(num_sequences: int) -> int:
    """Bound the 64-token replay pass (one row per request) so callers check grid Y before mutation."""
    return chunk_capacity(num_sequences * _CHUNK_SIZE, num_sequences, _CHUNK_SIZE)


def replay_paged_chunk_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gate: torch.Tensor,
    beta: torch.Tensor,
    state_cache: torch.Tensor,
    state_indices: torch.Tensor,
    replay_state: ReplayState | None,
    *,
    cu_seqlens: torch.Tensor | None,
    has_initial_state: torch.Tensor | None,
    paged_forward: PagedChunkForward,
    state_checkpoints: StateCheckpoints | None = None,
    decode_forward: ReplayDecodeForward | None = None,
) -> torch.Tensor:
    """Run plain paged forward when ``replay_state`` is absent, otherwise replay-backed decode
    (one token per dense batch row) or streaming prefill. A backend's ``decode_forward``
    replaces the chunk replay of decode.

    Checkpoint positions count new tokens only. With replay, the state pool receives the last
    complete chunk boundary at or before the requested position, if one was completed during
    this call. The caller retains the intervening replay tokens separately.
    """
    if replay_state is None:
        return paged_forward(
            q,
            k,
            v,
            gate,
            beta,
            state_cache,
            state_indices,
            cu_seqlens=cu_seqlens,
            has_initial_state=has_initial_state,
            state_checkpoints=state_checkpoints,
        )
    replay_q, replay_k, replay_v, replay_gate, replay_beta, replay_count = replay_state
    if cu_seqlens is None and q.shape[1] == 1:
        inputs = (q.to(torch.bfloat16), k.to(torch.bfloat16), v.to(torch.bfloat16), gate.float(), beta.float())
        decode = decode_forward or partial(replay_decode_by_chunk_forward, paged_forward=paged_forward)
        output = decode(
            *inputs,
            state_cache,
            state_indices,
            replay_state,
            has_initial_state=has_initial_state,
            state_checkpoints=state_checkpoints,
        )
        return output.to(q.dtype)

    if cu_seqlens is None:
        cu_seqlens = dense_cu_seqlens(q.shape[0], q.shape[1], q.device)
    (
        prefix_q,
        prefix_k,
        prefix_v,
        prefix_gate,
        prefix_beta,
        prefix_cu_seqlens,
        output_route,
        tail_q,
        tail_k,
        tail_v,
        tail_gate,
        tail_beta,
        tail_counts,
        prefix_checkpoint_positions,
    ) = chunk_replay_prefill_prepare_op(
        q.to(torch.bfloat16),
        k.to(torch.bfloat16),
        v.to(torch.bfloat16),
        gate.float(),
        beta.float(),
        state_cache,
        replay_q,
        replay_k,
        replay_v,
        replay_gate,
        replay_beta,
        replay_count,
        state_indices,
        has_initial_state,
        cu_seqlens,
        None if state_checkpoints is None else state_checkpoints.checkpoint_positions,
    )
    if state_checkpoints is not None:
        state_checkpoints = StateCheckpoints(
            state_checkpoints.state_pool,
            prefix_checkpoint_positions,
            state_checkpoints.checkpoint_slots,
        )
    prefix_output = paged_forward(
        prefix_q,
        prefix_k,
        prefix_v,
        prefix_gate,
        prefix_beta,
        state_cache,
        state_indices,
        cu_seqlens=prefix_cu_seqlens,
        has_initial_state=has_initial_state,
        state_checkpoints=state_checkpoints,
    )
    no_write = torch.zeros((state_indices.shape[0],), dtype=torch.bool, device=q.device)
    tail_output = paged_forward(
        tail_q,
        tail_k,
        tail_v,
        tail_gate,
        tail_beta,
        state_cache,
        state_indices,
        cu_seqlens=None,
        has_initial_state=None,
        state_checkpoints=None,
        write_state=no_write,
    )
    # GDN requires matching Q/V dtypes; mixed-dtype KDA has equal heads and K=V=128.
    return chunk_replay_prefill_commit_op(
        prefix_output,
        tail_output,
        output_route,
        tail_q,
        tail_k,
        tail_v,
        tail_gate,
        tail_beta,
        tail_counts,
        state_indices,
        replay_q,
        replay_k,
        replay_v,
        replay_gate,
        replay_beta,
        replay_count,
        v if v.dtype == q.dtype else q,
    )


def replay_decode_by_chunk_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gate: torch.Tensor,
    beta: torch.Tensor,
    state_cache: torch.Tensor,
    state_indices: torch.Tensor,
    replay_state: ReplayState,
    *,
    has_initial_state: torch.Tensor | None,
    state_checkpoints: StateCheckpoints | None,
    paged_forward: PagedChunkForward,
) -> torch.Tensor:
    """One-token replay decode by the backend's paged forward over each slot's whole replayed
    chunk, keeping the row of the new token (the ``ReplayDecodeForward`` contract)."""
    replay_q, replay_k, replay_v, replay_gate, replay_beta, replay_count = replay_state
    (
        active_q,
        active_k,
        active_v,
        active_gate,
        active_beta,
        active_counts,
        write_state,
        paged_checkpoint_positions,
        paged_checkpoint_slots,
    ) = chunk_replay_decode_prepare_op(
        q,
        k,
        v,
        gate,
        beta,
        state_cache,
        replay_q,
        replay_k,
        replay_v,
        replay_gate,
        replay_beta,
        replay_count,
        state_indices,
        has_initial_state,
        *state_checkpoint_op_args(state_checkpoints),
    )
    decode_checkpoints = None
    if state_checkpoints is not None:
        decode_checkpoints = StateCheckpoints(
            state_checkpoints.state_pool,
            paged_checkpoint_positions,
            paged_checkpoint_slots,
        )
    output = paged_forward(
        active_q,
        active_k,
        active_v,
        active_gate,
        active_beta,
        state_cache,
        state_indices,
        cu_seqlens=None,
        has_initial_state=has_initial_state,
        state_checkpoints=decode_checkpoints,
        write_state=write_state,
    )
    # A gather, not advanced indexing: it traces with fake CUDA tensors (#890).
    token_indices = active_counts.to(torch.int64).reshape(-1, 1, 1, 1)
    return output.gather(1, token_indices.expand(-1, 1, output.shape[2], output.shape[3]))


def copy_replay_tails(
    replay_state: ReplayState,
    inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    *,
    cu_seqlens: torch.Tensor,
    state_indices: torch.Tensor,
    checkpoint_positions: torch.Tensor,
    checkpoint_slots: torch.Tensor,
    has_initial_state: torch.Tensor | None = None,
) -> None:
    """Copy the unfinished KDA or GDN chunk for each selected prefix into its destination replay slot.

    Call immediately **before** packed ``paged_chunk_kda`` or ``paged_chunk_gdn`` on the same
    stream, with the same Q, K, V, gate, beta inputs, replay state, packed offsets and source
    routing. The helper reads the pre-call counts (zero for a fresh route). Pass the positions
    and slots used by ``StateCheckpoints``; publish the destinations only after both calls
    complete. This op copies replay data, not the recurrent boundary state.

    Positions count new tokens in this call. With 19 buffered tokens and position 50, the
    last completed boundary is at new-token position 45: copy input rows [45:50] and set the
    count to five. At position 45, just reset the count. Inactive routes, non-positive
    destinations and prefixes that reach no boundary in this call do not write.

    The contiguous int32 position and slot vectors have one entry per sequence. Written slots
    must be in bounds, distinct, and disjoint from **all** active source slots. The replay
    buffers may share packed pages but their rows must not overlap one another or the inputs.
    Mixed-dtype views of one allocation work in eager mode and CUDA graphs. For
    ``torch.compile(fullgraph=True)``, use separate backing allocations: AOTAutograd cannot
    functionalize mutations of differently typed views on the same storage. This inference-only
    CUDA operation updates the destination buffers and counts in place.
    """
    require_inference_only((*inputs, *replay_state), "copy_replay_tails is inference-only")
    q, k, v, gate, beta = inputs
    copy_replay_tails_op(
        q,
        k,
        v,
        gate,
        beta,
        *replay_state,
        cu_seqlens,
        state_indices,
        has_initial_state,
        checkpoint_positions,
        checkpoint_slots,
    )


__all__ = [
    "ReplayDecodeForward",
    "copy_replay_tails",
    "replay_chunk_capacity",
    "replay_decode_by_chunk_forward",
    "replay_paged_chunk_forward",
]
