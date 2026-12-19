# SPDX-License-Identifier: BSD-3-Clause

"""Torch-only contracts for shared delta-rule replay cache operators.

Register before graph capture; import Triton launchers only during CUDA dispatch.
Operators use the ``kda_`` prefix that predates GDN replay support.
"""

from __future__ import annotations

import importlib
import math

import torch

from attn_gym._cu_seqlens import validate_cu_seqlens
from attn_gym.linear._delta_rule.paged_state import (
    validate_has_initial_state,
    validate_sequence_vector,
    validate_state_indices,
)
from attn_gym.linear._delta_rule.validation import has_dense_token_rows, replay_pack_capacity, validate_replay_state
from attn_gym.linear._lazy import register_lazy_cuda_impls
from attn_gym.linear.types import ReplayState

torch.library.define(
    "attn_gym::kda_chunk_replay_pack",
    "(Tensor q, Tensor k, Tensor v, Tensor gate, Tensor beta, Tensor state_cache,"
    " Tensor replay_q, Tensor replay_k, Tensor replay_v, Tensor replay_gate,"
    " Tensor replay_beta, Tensor replay_count, Tensor state_indices,"
    " Tensor? has_initial_state, Tensor? input_cu_seqlens, Tensor? checkpoint_positions=None)"
    " -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)",
)
torch.library.define(
    "attn_gym::kda_chunk_replay_unpack",
    "(Tensor pack_output, Tensor pack_cu_seqlens, Tensor output_route, Tensor tail_route,"
    " Tensor pack_q, Tensor pack_k, Tensor pack_v, Tensor pack_gate, Tensor pack_beta,"
    " Tensor(a!) replay_q, Tensor(b!) replay_k, Tensor(c!) replay_v, Tensor(d!) replay_gate,"
    " Tensor(e!) replay_beta, Tensor(f!) replay_count, Tensor state_indices, Tensor(g!) out) -> ()",
)
torch.library.define(
    "attn_gym::kda_copy_replay_tails",
    "(Tensor q, Tensor k, Tensor v, Tensor gate, Tensor beta, Tensor(a!) replay_q, "
    "Tensor(b!) replay_k, Tensor(c!) replay_v, Tensor(d!) replay_gate, Tensor(e!) replay_beta, "
    "Tensor(f!) replay_count, Tensor cu_seqlens, Tensor state_indices, Tensor? has_initial_state, "
    "Tensor checkpoint_positions, Tensor checkpoint_slots) -> ()",
)


def _paged_replay_backend():
    try:
        return importlib.import_module("attn_gym.linear._delta_rule.triton.paged_replay")
    except ImportError as error:
        raise ImportError("paged chunk replay requires CUDA with Triton support") from error


register_lazy_cuda_impls(
    lambda: importlib.import_module("attn_gym.linear._delta_rule.triton.copy_replay_tails"),
    {"kda_copy_replay_tails": "copy_replay_tails_cuda"},
)
register_lazy_cuda_impls(
    _paged_replay_backend,
    {
        "kda_chunk_replay_pack": "pack_paged_chunk_replay",
        "kda_chunk_replay_unpack": "unpack_paged_chunk_replay",
    },
)


def check_replay_pack(
    sources: tuple[torch.Tensor, ...],
    state_cache: torch.Tensor,
    replay: ReplayState,
    state_indices: torch.Tensor,
    has_initial_state: torch.Tensor | None,
    input_cu_seqlens: torch.Tensor | None,
    checkpoint_positions: torch.Tensor | None,
) -> tuple[int, int, int]:
    """Check the planner's inputs and return the request, input token and packed token capacities."""
    q, _, v, gate, _ = sources
    batch, tokens = q.shape[:2]
    if input_cu_seqlens is None:
        num_sequences = batch
    else:
        validate_cu_seqlens(batch, q.device, cu_seqlens=input_cu_seqlens)
        num_sequences = input_cu_seqlens.shape[0] - 1
    validate_state_indices(state_indices, num_sequences, q.device)
    validate_has_initial_state(has_initial_state, num_sequences, q.device)
    if checkpoint_positions is not None:
        validate_sequence_vector("checkpoint_positions", checkpoint_positions, num_sequences, q.device)
    validate_replay_state(replay, q, v, state_cache.shape[0], scalar_gate=gate.ndim == 3)
    for name, source, cache in zip(ReplayState._fields[:-1], sources, replay[:-1], strict=True):
        if source.shape[:2] != (batch, tokens) or source.shape[2:] != cache.shape[2:]:
            raise ValueError(f"{name} token rows must match q's tokens and the replay_state {name} rows")
    return num_sequences, batch * tokens, replay_pack_capacity(batch * tokens, num_sequences)


def check_replay_unpack(
    pack_output: torch.Tensor,
    pack_cu_seqlens: torch.Tensor,
    output_route: torch.Tensor,
    tail_route: torch.Tensor,
    packs: tuple[torch.Tensor, ...],
    replay_caches: tuple[torch.Tensor, ...],
    state_indices: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """Check the raw unpack's routes and the rows it reads and writes, without reading storage."""
    if not pack_output.is_contiguous():
        raise ValueError("pack_output must be contiguous")
    tokens, feature_size = out.shape
    if tokens != output_route.shape[0] or feature_size != math.prod(pack_output.shape[2:]) or out.stride(1) != 1:
        raise ValueError("out must hold one contiguous output row per input token")
    if tokens > 1 and out.stride(0) < feature_size:
        raise ValueError("out token rows must not overlap")
    if tail_route.shape != output_route.shape:
        raise ValueError("tail_route must have one entry per input token")
    validate_state_indices(state_indices, pack_cu_seqlens.shape[0] - 1, out.device)
    for name, cache, pack in zip(ReplayState._fields[:-1], replay_caches, packs, strict=True):
        if cache.shape[2:] != pack.shape[2:]:
            raise ValueError(f"packed {name} rows must match the replay_state {name} rows")
        if not has_dense_token_rows(cache):
            raise ValueError(f"replay_state {name} tensor must have dense per-token rows")
        if not pack.is_contiguous():
            raise ValueError(f"packed {name} must be contiguous")


@torch.library.register_fake("attn_gym::kda_chunk_replay_pack")
def _chunk_replay_pack_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gate: torch.Tensor,
    beta: torch.Tensor,
    state_cache: torch.Tensor,
    replay_q: torch.Tensor,
    replay_k: torch.Tensor,
    replay_v: torch.Tensor,
    replay_gate: torch.Tensor,
    replay_beta: torch.Tensor,
    replay_count: torch.Tensor,
    state_indices: torch.Tensor,
    has_initial_state: torch.Tensor | None,
    input_cu_seqlens: torch.Tensor | None,
    checkpoint_positions: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...]:
    replay = ReplayState(replay_q, replay_k, replay_v, replay_gate, replay_beta, replay_count)
    num_sequences, output_capacity, pack_capacity = check_replay_pack(
        (q, k, v, gate, beta),
        state_cache,
        replay,
        state_indices,
        has_initial_state,
        input_cu_seqlens,
        checkpoint_positions,
    )
    return (
        *(cache.new_empty((1, pack_capacity, *cache.shape[2:])) for cache in replay[:-1]),
        replay_count.new_empty((num_sequences + 1,)),
        q.new_empty((output_capacity,), dtype=torch.int64),
        q.new_empty((output_capacity,), dtype=torch.int64),
        replay_count.new_empty((0,)) if checkpoint_positions is None else torch.empty_like(checkpoint_positions),
    )


@torch.library.register_fake("attn_gym::kda_chunk_replay_unpack")
def _chunk_replay_unpack_fake(
    pack_output: torch.Tensor,
    pack_cu_seqlens: torch.Tensor,
    output_route: torch.Tensor,
    tail_route: torch.Tensor,
    pack_q: torch.Tensor,
    pack_k: torch.Tensor,
    pack_v: torch.Tensor,
    pack_gate: torch.Tensor,
    pack_beta: torch.Tensor,
    replay_q: torch.Tensor,
    replay_k: torch.Tensor,
    replay_v: torch.Tensor,
    replay_gate: torch.Tensor,
    replay_beta: torch.Tensor,
    replay_count: torch.Tensor,
    state_indices: torch.Tensor,
    out: torch.Tensor,
) -> None:
    check_replay_unpack(
        pack_output,
        pack_cu_seqlens,
        output_route,
        tail_route,
        (pack_q, pack_k, pack_v, pack_gate, pack_beta),
        (replay_q, replay_k, replay_v, replay_gate, replay_beta),
        state_indices,
        out,
    )


@torch.library.register_fake("attn_gym::kda_copy_replay_tails")
def _copy_replay_tails_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gate: torch.Tensor,
    beta: torch.Tensor,
    replay_q: torch.Tensor,
    replay_k: torch.Tensor,
    replay_v: torch.Tensor,
    replay_gate: torch.Tensor,
    replay_beta: torch.Tensor,
    replay_count: torch.Tensor,
    cu_seqlens: torch.Tensor,
    state_indices: torch.Tensor,
    has_initial_state: torch.Tensor | None,
    checkpoint_positions: torch.Tensor,
    checkpoint_slots: torch.Tensor,
) -> None:
    return None


chunk_replay_pack_op = torch.ops.attn_gym.kda_chunk_replay_pack.default
chunk_replay_unpack_op = torch.ops.attn_gym.kda_chunk_replay_unpack.default
copy_replay_tails_op = torch.ops.attn_gym.kda_copy_replay_tails.default

__all__ = ["chunk_replay_pack_op", "chunk_replay_unpack_op", "copy_replay_tails_op"]
