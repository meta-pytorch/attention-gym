# SPDX-License-Identifier: BSD-3-Clause

"""Triton lowering of the shared paged-state routing contract, and the state movement that
lets an unpaged forward serve a paged call (NOTE [Paged piece chain] at ``gather_chain_seeds``)."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from attn_gym._backends.triton.utils import ptr_offset
from attn_gym.linear._delta_rule.paged_state import (
    validate_has_initial_state,
    validate_state_indices,
    validate_state_pool,
)

_BLOCK = 1024


@triton.jit
def resolve_paged_state(
    sequence,
    state_indices,
    has_initial_state,
    USE_STATE_INDICES: tl.constexpr,
    USE_HAS_INITIAL_STATE: tl.constexpr,
):
    """Return the effective slot and active/load predicates for one sequence."""
    slot = sequence
    active = True
    load_initial = True
    if USE_STATE_INDICES:
        route = tl.load(state_indices + sequence).to(tl.int64)
        active = route > 0
        slot = tl.where(active, route, 0)
        load_initial = active
        if USE_HAS_INITIAL_STATE:
            has_state = tl.load(has_initial_state + sequence) != 0
            load_initial = active & has_state
    return slot, active, load_initial


@triton.jit
def block_offsets(BLOCK: tl.constexpr, USE_INT64_OFFSETS: tl.constexpr):
    """Return this program's element offsets, widened before the block product can overflow."""
    block = tl.program_id(0)
    if USE_INT64_OFFSETS:
        block = block.to(tl.int64)
    return block * BLOCK + tl.arange(0, BLOCK)


@triton.jit(do_not_specialize=["slot_stride"])
def _move_state_tile(
    state_cache,
    state_indices,
    has_initial_state,
    states,
    cu_seqlens,
    output,
    slot_stride,
    output_strides,
    STATE_SIZE: tl.constexpr,
    DIM_V: tl.constexpr,
    FEATURES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Gather or scatter one state tile. Null scatters zero the corresponding token interval instead."""
    tiles: tl.constexpr = tl.cdiv(STATE_SIZE, BLOCK)
    program = tl.program_id(0).to(tl.int64)
    sequence = program // tiles
    first = (program % tiles) * BLOCK
    lanes = tl.arange(0, BLOCK)
    offset = first + lanes
    slot, active, load = resolve_paged_state(
        sequence, state_indices, has_initial_state, True, has_initial_state is not None
    )
    pooled = state_cache + slot * slot_stride + offset
    dense = states + sequence * STATE_SIZE + offset
    if output is None:
        tl.store(dense, tl.load(pooled, mask=load & (offset < STATE_SIZE), other=0), mask=offset < STATE_SIZE)
    else:
        begin = tl.load(cu_seqlens + sequence).to(tl.int64)
        end = tl.load(cu_seqlens + sequence + 1).to(tl.int64)
        if active:
            # A resumed empty slot must keep its storage bits, even a BF16 NaN payload.
            if (begin != end) | ~load:
                tl.store(pooled, tl.load(dense, mask=offset < STATE_SIZE, other=0), mask=offset < STATE_SIZE)
        else:
            count = (end - begin) * FEATURES
            for start in range(first, count, tiles * BLOCK):
                element = start + lanes
                feature = element % FEATURES
                row = (begin + element // FEATURES, feature // DIM_V, feature % DIM_V)
                tl.store(output + ptr_offset(row, output_strides), 0, mask=element < count)


def gather_paged_states(
    state_cache: torch.Tensor,
    state_indices: torch.Tensor,
    has_initial_state: torch.Tensor | None,
    out: torch.Tensor,
) -> None:
    """Gather into contiguous ``out[N,H,V,K]``, converting to its dtype. A non-positive route
    or a zero entry in the optional bool/uint8 ``has_initial_state`` mask gathers zeros."""
    size = out.shape[1:].numel()
    grid = (len(state_indices) * triton.cdiv(size, _BLOCK),)
    _move_state_tile[grid](
        state_cache, state_indices, has_initial_state, out, None, None, state_cache.stride(0), (), size, 1, 1, _BLOCK
    )


def chain_seed_buffer(
    pool: torch.Tensor,
    state_indices: torch.Tensor,
    has_initial_state: torch.Tensor | None,
    cu_seqlens: torch.Tensor,
    *,
    heads: int,
    dim_v: int,
    dim_k: int,
) -> torch.Tensor:
    """Validate a paged call's pool and routes for an unpaged piece chain and allocate its dense
    FP32 ``[N, H, V, K]`` seed buffer, unfilled. A CUDA-graph device plan allocates it here, before
    the region that may not allocate, and fills it inside that region (NOTE [Device plan forward]
    in the warpdrive GDN driver); ``gather_chain_seeds`` does both at once."""
    if cu_seqlens.dtype != torch.int32:
        raise ValueError("paged piece chains require int32 cu_seqlens")
    num_seqs = cu_seqlens.shape[0] - 1
    device = cu_seqlens.device
    validate_state_pool(pool, heads=heads, value_dim=dim_v, key_dim=dim_k, device=device)
    validate_state_indices(state_indices, num_seqs, device)
    validate_has_initial_state(has_initial_state, num_seqs, device, dtype=torch.uint8)
    return torch.empty((num_seqs, heads, dim_v, dim_k), dtype=torch.float32, device=device)


def gather_chain_seeds(
    pool: torch.Tensor,
    state_indices: torch.Tensor,
    has_initial_state: torch.Tensor | None,
    cu_seqlens: torch.Tensor,
    *,
    heads: int,
    dim_v: int,
    dim_k: int,
) -> torch.Tensor:
    """Validate a paged call's pool and routes, then gather its dense FP32 ``[N, H, V, K]`` entry
    states (zero for fresh or null routes) for an unpaged piece chain.

    NOTE [Paged piece chain]: the state chain reads these seeds and consumes them before the
    prefill, the next launch on the same stream, writes the final states into the same buffer.
    ``scatter_paged_states`` then stores them through the routes and zeroes null routes' rows.
    """
    seeds = chain_seed_buffer(pool, state_indices, has_initial_state, cu_seqlens, heads=heads, dim_v=dim_v, dim_k=dim_k)
    gather_paged_states(pool, state_indices, has_initial_state, seeds)
    return seeds


def scatter_paged_states(
    final_state: torch.Tensor,
    output: torch.Tensor,
    cu_seqlens: torch.Tensor,
    state_indices: torch.Tensor,
    state_cache: torch.Tensor,
    has_initial_state: torch.Tensor | None,
) -> None:
    """Apply paged routes to an unpaged forward's results: store ``final_state[i]`` (contiguous
    ``[N, H, V, K]``) into slot ``state_indices[i]`` of ``state_cache``, converted to its dtype,
    and zero the ``[T, H, V]`` output rows of sequences with a null route. A resumed empty slot is untouched."""
    size = final_state.shape[1:].numel()
    grid = (len(state_indices) * triton.cdiv(size, _BLOCK),)
    _move_state_tile[grid](
        state_cache,
        state_indices,
        has_initial_state,
        final_state,
        cu_seqlens,
        output,
        state_cache.stride(0),
        output.stride(),
        size,
        output.shape[2],
        output.shape[1:].numel(),
        _BLOCK,
    )


__all__ = [
    "block_offsets",
    "chain_seed_buffer",
    "gather_chain_seeds",
    "gather_paged_states",
    "resolve_paged_state",
    "scatter_paged_states",
]
