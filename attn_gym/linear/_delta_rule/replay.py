# SPDX-License-Identifier: BSD-3-Clause

"""Replay-backed paged chunk KDA and GDN, shared by the fused and warpdrive backends.

``state_cache`` holds each slot's state at its last complete 64-token chunk boundary and
``replay_state`` the unfinished suffix (see ``paged_chunk_kda`` and ``paged_chunk_gdn``).
The Triton replay-cache kernels move tokens and boundary states in and out of those caches; a
chunk backend supplies only the two forwards below. Because both backends' chunk forwards are
prefix-invariant and restart exactly from an FP32 boundary state, replay reproduces the
backend's ``chunk_kda`` or ``chunk_gdn`` over the whole stream whenever both run the same plan
(docs/linear.md).
"""

from __future__ import annotations

from typing import Protocol

import torch

from attn_gym.linear._delta_rule.chunk_schedule import chunk_capacity
from attn_gym.linear._delta_rule.constants import DEFAULT_CHUNK_SIZE as _CHUNK_SIZE
from attn_gym.linear._delta_rule.replay_ops import (
    chunk_replay_commit_op,
    chunk_replay_prefill_commit_op,
    chunk_replay_prefill_prepare_op,
    chunk_replay_prepare_op,
    chunk_replay_state_gather_op,
    copy_replay_tails_op,
)
from attn_gym.linear._delta_rule.span import dense_cu_seqlens
from attn_gym.linear._delta_rule.state_checkpoints import state_checkpoint_op_args
from attn_gym.linear._delta_rule.validation import require_inference_only
from attn_gym.linear.types import ReplayState, StateCheckpoints


class ChunkForward(Protocol):
    """A chunk forward over dense 64-token replay windows from FP32 entry states."""

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        gate: torch.Tensor,
        beta: torch.Tensor,
        initial_state: torch.Tensor,
        *,
        output_final_state: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]: ...


class PagedChunkForward(Protocol):
    """A state-only paged chunk forward that advances ``state_cache`` in place.

    Its optional ``state_checkpoints`` count from each packed sequence's start. It returns its
    output in the kernels' dtype, or a validated caller-owned ``out`` after storing into it; a
    forward may ignore ``out`` and leave the copy to its caller.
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
        out: torch.Tensor | None = None,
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
    chunk_forward: ChunkForward,
    paged_forward: PagedChunkForward,
    state_checkpoints: StateCheckpoints | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run plain paged forward when ``replay_state`` is absent, otherwise replay-backed decode
    (one token per dense batch row) or streaming prefill.

    Checkpoint positions count new tokens only. With replay, the state pool receives the last
    complete chunk boundary at or before the requested position, if one was completed during
    this call. The caller retains the intervening replay tokens separately.

    The output is in ``q.dtype``; a validated caller-owned ``out`` receives it and is returned.
    Replay assembles its output from two packs and copies it into ``out`` once.
    """
    if replay_state is None:
        output = paged_forward(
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
            out=out,
        )
        return _store_output(output, out, q.dtype)
    replay_q, replay_k, replay_v, replay_gate, replay_beta, replay_count = replay_state
    if cu_seqlens is None and q.shape[1] == 1:
        (
            active_q,
            active_k,
            active_v,
            active_gate,
            active_beta,
            active_state,
            active_counts,
        ) = chunk_replay_prepare_op(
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
        )
        output, final_state = chunk_forward(
            active_q,
            active_k,
            active_v,
            active_gate,
            active_beta,
            active_state,
            output_final_state=True,
        )
        assert final_state is not None
        chunk_replay_commit_op(
            final_state,
            state_indices,
            has_initial_state,
            active_counts,
            state_cache,
            replay_count,
            *state_checkpoint_op_args(state_checkpoints),
        )
        # A gather, not advanced indexing: it traces with fake CUDA tensors (#890).
        token_indices = active_counts.to(torch.int64).reshape(-1, 1, 1, 1)
        output = output.gather(1, token_indices.expand(-1, 1, output.shape[2], output.shape[3]))
        return _store_output(output, out, q.dtype)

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
    tail_output, _ = chunk_forward(
        tail_q,
        tail_k,
        tail_v,
        tail_gate,
        tail_beta,
        chunk_replay_state_gather_op(state_cache, state_indices),
        output_final_state=False,
    )
    # GDN requires matching Q/V dtypes; mixed-dtype KDA has equal heads and K=V=128.
    output = chunk_replay_prefill_commit_op(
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
    return _store_output(output, out, q.dtype)


def _store_output(output: torch.Tensor, out: torch.Tensor | None, dtype: torch.dtype) -> torch.Tensor:
    """Return ``output`` in ``dtype``, or ``out`` holding it with its autograd version advanced: a
    forward may already have stored into ``out`` through an operator that does not advance it, and
    ``copy_`` converts and advances it. Compiled calls advance it too, whatever the backend."""
    if out is None:
        return output.to(dtype)
    if output is not out:
        return out.copy_(output)
    torch.autograd.graph.increment_version(out)
    return out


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


__all__ = ["copy_replay_tails", "replay_chunk_capacity", "replay_paged_chunk_forward"]
