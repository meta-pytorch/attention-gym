# SPDX-License-Identifier: BSD-3-Clause

"""Torch-only contracts for shared delta-rule replay cache operators.

Register before graph capture; import Triton launchers only during CUDA dispatch.
Operators use the ``kda_`` prefix that predates GDN replay support.
"""

from __future__ import annotations

import importlib

import torch

from attn_gym.linear._delta_rule.validation import replay_pack_capacity
from attn_gym.linear._lazy import register_lazy_cuda_impls

torch.library.define(
    "attn_gym::kda_chunk_replay_pack",
    "(Tensor q, Tensor k, Tensor v, Tensor gate, Tensor beta, Tensor state_cache,"
    " Tensor replay_q, Tensor replay_k, Tensor replay_v, Tensor replay_gate,"
    " Tensor replay_beta, Tensor(a!) replay_count, Tensor state_indices,"
    " Tensor? has_initial_state, Tensor? input_cu_seqlens, Tensor? checkpoint_positions=None)"
    " -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)",
)
torch.library.define(
    "attn_gym::kda_chunk_replay_unpack",
    "(Tensor pack_output, Tensor output_route, Tensor tail_route,"
    " Tensor pack_q, Tensor pack_k, Tensor pack_v, Tensor pack_gate, Tensor pack_beta,"
    " Tensor(a!) replay_q, Tensor(b!) replay_k, Tensor(c!) replay_v, Tensor(d!) replay_gate,"
    " Tensor(e!) replay_beta, Tensor(f!) out) -> ()",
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
    del k, v, gate, beta, state_cache, has_initial_state, input_cu_seqlens
    num_sequences = state_indices.shape[0]
    output_capacity = q.shape[0] * q.shape[1]
    pack_capacity = replay_pack_capacity(output_capacity, num_sequences)
    return (
        *(
            cache.new_empty((1, pack_capacity, *cache.shape[2:]))
            for cache in (replay_q, replay_k, replay_v, replay_gate, replay_beta)
        ),
        replay_count.new_empty((num_sequences + 1,)),
        q.new_empty((output_capacity,), dtype=torch.int64),
        q.new_empty((output_capacity,), dtype=torch.int64),
        replay_count.new_empty((0,)) if checkpoint_positions is None else torch.empty_like(checkpoint_positions),
    )


@torch.library.register_fake("attn_gym::kda_chunk_replay_unpack")
def _chunk_replay_unpack_fake(
    pack_output: torch.Tensor,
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
    out: torch.Tensor,
) -> None:
    return None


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
