# SPDX-License-Identifier: BSD-3-Clause

"""Replay-backed paged chunk KDA and GDN, shared by the fused and warpdrive backends.

``state_cache`` holds each slot's state at its last complete 64-token chunk boundary and
``replay_state`` the unfinished suffix (see ``paged_chunk_kda`` and ``paged_chunk_gdn``).
The Triton replay-cache kernels pack each sequence's replayed suffix ahead of its new tokens,
one boundary-committing paged forward (NOTE [Boundary commit]) advances the pool, and the
kernels keep the new suffix. Because both backends' chunk forwards are prefix-invariant and
restart exactly from an FP32 boundary state, replay reproduces the backend's ``chunk_kda`` or
``chunk_gdn`` over the whole stream whenever both run the same plan (docs/linear.md).
"""

from __future__ import annotations

from typing import Protocol

import torch

from attn_gym.linear._delta_rule.chunk_schedule import chunk_capacity
from attn_gym.linear._delta_rule.constants import DEFAULT_CHUNK_SIZE as _CHUNK_SIZE
from attn_gym.linear._delta_rule.replay_ops import chunk_replay_pack_op, chunk_replay_unpack_op, copy_replay_tails_op
from attn_gym.linear._delta_rule.validation import replay_pack_capacity, require_inference_only
from attn_gym.linear.types import ReplayState, StateCheckpoints


class PagedChunkForward(Protocol):
    """A state-only paged chunk forward that advances ``state_cache`` in place.

    Its optional ``state_checkpoints`` count from each packed sequence's start. It returns its
    output in the kernels' dtype, or a validated caller-owned ``out`` after storing into it; a
    forward may ignore ``out`` and leave the copy to its caller. With ``commit_boundary`` each
    active slot receives the state at its sequence's last complete chunk boundary instead of its
    exit state (NOTE [Boundary commit]).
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
        /,
        *,
        cu_seqlens: torch.Tensor | None,
        has_initial_state: torch.Tensor | None,
        state_checkpoints: StateCheckpoints | None,
        out: torch.Tensor | None = None,
        commit_boundary: bool = False,
    ) -> torch.Tensor: ...


def replay_chunk_capacity(tokens: int, num_sequences: int) -> int:
    """Bound the replay forward's chunks so callers check grid Y before mutation."""
    return chunk_capacity(replay_pack_capacity(tokens, num_sequences), num_sequences, _CHUNK_SIZE)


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
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run plain paged forward when ``replay_state`` is absent, otherwise one replay-backed
    forward over each sequence's replayed suffix and new tokens.

    Checkpoint positions count new tokens only. With replay, the state pool receives the last
    complete chunk boundary at or before the requested position, if one was completed during
    this call. The caller retains the intervening replay tokens separately.

    The output is in ``q.dtype``; a validated caller-owned ``out`` receives it and is returned.
    Replay's unpack stores the new tokens' outputs into ``out`` directly.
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
    (
        pack_q,
        pack_k,
        pack_v,
        pack_gate,
        pack_beta,
        pack_cu_seqlens,
        output_route,
        tail_route,
        pack_checkpoint_positions,
    ) = chunk_replay_pack_op(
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
            pack_checkpoint_positions,
            state_checkpoints.checkpoint_slots,
        )
    pack_output = paged_forward(
        pack_q,
        pack_k,
        pack_v,
        pack_gate,
        pack_beta,
        state_cache,
        state_indices,
        cu_seqlens=pack_cu_seqlens,
        has_initial_state=has_initial_state,
        state_checkpoints=state_checkpoints,
        commit_boundary=True,
    )
    # The unpack stores each new token's row into ``out``, whose ``[H, V]`` token rows
    # (``paged_output_rows``) view as one ``H * V`` row per token. GDN requires matching Q/V
    # dtypes; mixed-dtype KDA has equal heads and K=V=128.
    output = torch.empty(v.shape, dtype=q.dtype, device=v.device) if out is None else out
    chunk_replay_unpack_op(
        pack_output,
        output_route,
        tail_route,
        pack_q,
        pack_k,
        pack_v,
        pack_gate,
        pack_beta,
        replay_q,
        replay_k,
        replay_v,
        replay_gate,
        replay_beta,
        output.view(-1, output.shape[2] * output.shape[3]),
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
