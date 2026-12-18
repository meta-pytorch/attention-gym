# SPDX-License-Identifier: BSD-3-Clause

"""Torch-only contracts for shared delta-rule replay cache operators.

Register before graph capture; import Triton launchers only during CUDA dispatch.
Operators keep their original ``kda_`` names so existing exported graphs and compile caches still resolve them.
"""

from __future__ import annotations

import importlib

import torch

from attn_gym.linear._delta_rule.constants import DEFAULT_CHUNK_SIZE as _CHUNK_SIZE
from attn_gym.linear._delta_rule.validation import replay_pack_capacity
from attn_gym.linear._lazy import register_lazy_cuda_impls

torch.library.define(
    "attn_gym::kda_chunk_replay_prepare",
    "(Tensor q, Tensor k, Tensor v, Tensor gate, Tensor beta, Tensor state_cache,"
    " Tensor(a!) replay_q, Tensor(b!) replay_k, Tensor(c!) replay_v,"
    " Tensor(d!) replay_gate, Tensor(e!) replay_beta, Tensor replay_count,"
    " Tensor state_indices, Tensor? has_initial_state)"
    " -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)",
)
torch.library.define(
    "attn_gym::kda_chunk_replay_decode_prepare",
    "(Tensor q, Tensor k, Tensor v, Tensor gate, Tensor beta, Tensor state_cache,"
    " Tensor(a!) replay_q, Tensor(b!) replay_k, Tensor(c!) replay_v,"
    " Tensor(d!) replay_gate, Tensor(e!) replay_beta, Tensor(f!) replay_count,"
    " Tensor state_indices, Tensor? has_initial_state,"
    " Tensor? checkpoint_states=None, Tensor? checkpoint_positions=None,"
    " Tensor? checkpoint_slots=None)"
    " -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)",
)
torch.library.define(
    "attn_gym::kda_chunk_replay_commit",
    "(Tensor final_state, Tensor state_indices, Tensor? has_initial_state,"
    " Tensor active_counts, Tensor(a!) state_cache, Tensor(b!) replay_count,"
    " Tensor(c!)? checkpoint_states=None, Tensor? checkpoint_positions=None,"
    " Tensor? checkpoint_slots=None) -> ()",
)
torch.library.define(
    "attn_gym::kda_chunk_replay_prefill_prepare",
    "(Tensor q, Tensor k, Tensor v, Tensor gate, Tensor beta, Tensor state_cache,"
    " Tensor replay_q, Tensor replay_k, Tensor replay_v, Tensor replay_gate,"
    " Tensor replay_beta, Tensor replay_count, Tensor state_indices,"
    " Tensor? has_initial_state, Tensor input_cu_seqlens, Tensor? checkpoint_positions=None)"
    " -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor,"
    " Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor?)",
)
torch.library.define(
    "attn_gym::kda_chunk_replay_state_gather",
    "(Tensor state_cache, Tensor state_indices) -> Tensor",
)
torch.library.define(
    "attn_gym::kda_chunk_replay_prefill_commit",
    "(Tensor prefix_output, Tensor tail_output, Tensor output_route,"
    " Tensor tail_q, Tensor tail_k, Tensor tail_v, Tensor tail_gate, Tensor tail_beta,"
    " Tensor tail_counts, Tensor state_indices, Tensor(a!) replay_q, Tensor(b!) replay_k,"
    " Tensor(c!) replay_v, Tensor(d!) replay_gate, Tensor(e!) replay_beta,"
    " Tensor(f!) replay_count, Tensor output_template) -> Tensor",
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
        "kda_chunk_replay_prepare": "prepare_paged_chunk_replay",
        "kda_chunk_replay_decode_prepare": "prepare_paged_chunk_replay_decode",
        "kda_chunk_replay_commit": "commit_paged_chunk_replay",
        "kda_chunk_replay_prefill_prepare": "prepare_paged_chunk_prefill",
        "kda_chunk_replay_state_gather": "gather_paged_chunk_state",
        "kda_chunk_replay_prefill_commit": "commit_paged_chunk_prefill",
    },
)


@torch.library.register_fake("attn_gym::kda_chunk_replay_prepare")
def _chunk_replay_prepare_fake(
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
) -> tuple[torch.Tensor, ...]:
    del k, v, gate, beta, replay_count, has_initial_state
    num_active = q.shape[0]
    return (
        replay_q.new_empty((num_active, *replay_q.shape[1:])),
        replay_k.new_empty((num_active, *replay_k.shape[1:])),
        replay_v.new_empty((num_active, *replay_v.shape[1:])),
        replay_gate.new_empty((num_active, *replay_gate.shape[1:])),
        replay_beta.new_empty((num_active, *replay_beta.shape[1:])),
        state_cache.new_empty((num_active, *state_cache.shape[1:]), dtype=torch.float32),
        state_indices.new_empty((num_active,)),
    )


@torch.library.register_fake("attn_gym::kda_chunk_replay_decode_prepare")
def _chunk_replay_decode_prepare_fake(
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
    checkpoint_states: torch.Tensor | None = None,
    checkpoint_positions: torch.Tensor | None = None,
    checkpoint_slots: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...]:
    del k, v, gate, beta, state_cache, replay_count, has_initial_state, checkpoint_states
    num_active = q.shape[0]
    return (
        replay_q.new_empty((num_active, *replay_q.shape[1:])),
        replay_k.new_empty((num_active, *replay_k.shape[1:])),
        replay_v.new_empty((num_active, *replay_v.shape[1:])),
        replay_gate.new_empty((num_active, *replay_gate.shape[1:])),
        replay_beta.new_empty((num_active, *replay_beta.shape[1:])),
        state_indices.new_empty((num_active,)),
        torch.empty((num_active,), dtype=torch.bool, device=q.device),
        q.new_empty((0,), dtype=torch.int32)
        if checkpoint_positions is None
        else torch.empty_like(checkpoint_positions),
        q.new_empty((0,), dtype=torch.int32) if checkpoint_slots is None else torch.empty_like(checkpoint_slots),
    )


@torch.library.register_fake("attn_gym::kda_chunk_replay_commit")
def _chunk_replay_commit_fake(
    final_state: torch.Tensor,
    state_indices: torch.Tensor,
    has_initial_state: torch.Tensor | None,
    active_counts: torch.Tensor,
    state_cache: torch.Tensor,
    replay_count: torch.Tensor,
    checkpoint_states: torch.Tensor | None = None,
    checkpoint_positions: torch.Tensor | None = None,
    checkpoint_slots: torch.Tensor | None = None,
) -> None:
    del final_state, state_indices, has_initial_state, active_counts, state_cache, replay_count
    del checkpoint_states, checkpoint_positions, checkpoint_slots


@torch.library.register_fake("attn_gym::kda_chunk_replay_prefill_prepare")
def _chunk_replay_prefill_prepare_fake(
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
    input_cu_seqlens: torch.Tensor,
    checkpoint_positions: torch.Tensor | None = None,
) -> tuple[torch.Tensor | None, ...]:
    del k, v, gate, beta, state_cache, has_initial_state, input_cu_seqlens
    num_sequences = state_indices.shape[0]
    max_pack_tokens = replay_pack_capacity(q.shape[0] * q.shape[1], num_sequences)
    prefix_capacity = (max_pack_tokens + _CHUNK_SIZE - 1) // _CHUNK_SIZE * _CHUNK_SIZE
    return (
        *(
            cache.new_empty((1, prefix_capacity, *cache.shape[2:]))
            for cache in (replay_q, replay_k, replay_v, replay_gate, replay_beta)
        ),
        replay_count.new_empty((num_sequences + 1,)),
        q.new_empty((q.shape[0] * q.shape[1],), dtype=torch.int64),
        *(
            cache.new_empty((num_sequences, _CHUNK_SIZE, *cache.shape[2:]))
            for cache in (replay_q, replay_k, replay_v, replay_gate, replay_beta)
        ),
        replay_count.new_empty((num_sequences,)),
        None if checkpoint_positions is None else torch.empty_like(checkpoint_positions),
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


@torch.library.register_fake("attn_gym::kda_chunk_replay_state_gather")
def _chunk_replay_state_gather_fake(
    state_cache: torch.Tensor,
    state_indices: torch.Tensor,
) -> torch.Tensor:
    return state_cache.new_empty((state_indices.shape[0], *state_cache.shape[1:]), dtype=torch.float32)


@torch.library.register_fake("attn_gym::kda_chunk_replay_prefill_commit")
def _chunk_replay_prefill_commit_fake(
    prefix_output: torch.Tensor,
    tail_output: torch.Tensor,
    output_route: torch.Tensor,
    tail_q: torch.Tensor,
    tail_k: torch.Tensor,
    tail_v: torch.Tensor,
    tail_gate: torch.Tensor,
    tail_beta: torch.Tensor,
    tail_counts: torch.Tensor,
    state_indices: torch.Tensor,
    replay_q: torch.Tensor,
    replay_k: torch.Tensor,
    replay_v: torch.Tensor,
    replay_gate: torch.Tensor,
    replay_beta: torch.Tensor,
    replay_count: torch.Tensor,
    output_template: torch.Tensor,
) -> torch.Tensor:
    del (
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
    )
    return output_template.new_empty(output_template.shape)


chunk_replay_prepare_op = torch.ops.attn_gym.kda_chunk_replay_prepare.default
chunk_replay_decode_prepare_op = torch.ops.attn_gym.kda_chunk_replay_decode_prepare.default
chunk_replay_commit_op = torch.ops.attn_gym.kda_chunk_replay_commit.default
chunk_replay_prefill_prepare_op = torch.ops.attn_gym.kda_chunk_replay_prefill_prepare.default
copy_replay_tails_op = torch.ops.attn_gym.kda_copy_replay_tails.default
chunk_replay_state_gather_op = torch.ops.attn_gym.kda_chunk_replay_state_gather.default
chunk_replay_prefill_commit_op = torch.ops.attn_gym.kda_chunk_replay_prefill_commit.default

__all__ = [
    "chunk_replay_commit_op",
    "chunk_replay_decode_prepare_op",
    "chunk_replay_prefill_commit_op",
    "chunk_replay_prefill_prepare_op",
    "chunk_replay_prepare_op",
    "chunk_replay_state_gather_op",
    "copy_replay_tails_op",
]
