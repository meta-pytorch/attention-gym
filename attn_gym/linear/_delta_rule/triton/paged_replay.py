# Copyright (c) 2025 Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Replay-cache packing and commit around the boundary-committing paged forward of KDA and GDN.

Request counts, batch sizes, and token counts reach the kernels as device offsets or
unspecialized runtime arguments, so serving traffic does not recompile them. The kernels
copy whole token rows, so model-fixed feature strides stay compile-time constants.
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

from attn_gym._backends.triton.utils import launch_addressed, offset_strides, ptr_offset
from attn_gym._cu_seqlens import validate_cu_seqlens
from attn_gym.linear._delta_rule.constants import DEFAULT_CHUNK_SIZE
from attn_gym.linear._delta_rule.paged_state import tensors_overlap, validate_has_initial_state, validate_state_indices
from attn_gym.linear._delta_rule.triton.chunk_scheduler import assert_packed_offsets
from attn_gym.linear._delta_rule.validation import has_dense_token_rows, replay_pack_capacity

# Host arithmetic on this value yields ``tl.constexpr`` objects, which Triton treats as
# compile-time constants even in runtime argument slots; cast such sizes with ``int()``.
_CHUNK_SIZE = tl.constexpr(DEFAULT_CHUNK_SIZE)


def _token_strides(tensor: torch.Tensor) -> tuple[int, ...]:
    """Return ``(batch, token, head, dim)`` strides, treating a 3-D tensor as ``dim == 1``."""
    return tensor.stride() if tensor.ndim == 4 else (*tensor.stride(), 0)


def _row_layouts(replay_caches: tuple[torch.Tensor, ...], packs: tuple[torch.Tensor, ...]) -> dict[str, tuple]:
    """Replay slot and token strides and per-token row sizes shared by the pack and unpack launches.

    Both kernels copy whole rows, so the replay caches need dense token rows and the packs
    must be contiguous; the raw custom ops check this here, not only the public validation.
    """
    for name, cache, pack in zip(_PACKED_INPUTS, replay_caches, packs, strict=True):
        if cache.shape[2:] != pack.shape[2:]:
            raise ValueError(f"packed {name} rows must match the replay_state {name} rows")
        if not has_dense_token_rows(cache):
            raise ValueError(f"replay_state {name} tensor must have dense per-token rows")
        if not pack.is_contiguous():
            raise ValueError(f"packed {name} must be contiguous")
    return {
        "replay_slot_strides": tuple(_token_strides(cache)[:2] for cache in replay_caches),
        "feature_sizes": tuple(math.prod(pack.shape[2:]) for pack in packs),
    }


def _validate_replay_aliases(
    replay_tensors: tuple[tuple[str, torch.Tensor], ...],
    state_cache: torch.Tensor | None,
    read_only_tensors: tuple[tuple[str, torch.Tensor | None], ...],
) -> None:
    """Reject storage aliasing that would make replay updates order-dependent: the replay buffers
    and the state pool are written while the inputs and routes are still being read."""
    for index, (name, tensor) in enumerate(replay_tensors):
        for other_name, other_tensor in replay_tensors[index + 1 :]:
            if tensors_overlap(tensor, other_tensor):
                raise ValueError(f"replay_state {name} must not alias replay_state {other_name}")
        for other_name, other_tensor in (("state_cache", state_cache), *read_only_tensors):
            if other_tensor is not None and tensors_overlap(tensor, other_tensor):
                raise ValueError(f"replay_state {name} must not alias {other_name}")
    for other_name, other_tensor in read_only_tensors:
        if state_cache is not None and other_tensor is not None and tensors_overlap(state_cache, other_tensor):
            raise ValueError(f"state_cache must not alias {other_name}")


# debug=True for assert_packed_offsets: this is the first kernel that reads the caller's offsets.
@triton.jit(
    debug=True, do_not_specialize=["count_stride_s", "num_sequences", "search_capacity", "tokens", "dense_tokens"]
)
def _plan_kernel(
    replay_count,
    state_indices,
    has_initial_state,
    cu_seqlens,
    pack_cu_seqlens,
    search_offsets,
    checkpoint_positions,
    pack_checkpoint_positions,
    output_route,
    tail_route,
    count_stride_s,
    num_sequences,
    search_capacity,
    tokens,
    dense_tokens,
    use_has_initial_state: tl.constexpr,
    USE_INT64_OFFSETS: tl.constexpr,
    BLOCK: tl.constexpr,
    ROUTE_BLOCK: tl.constexpr,
):
    # Inactive requests and input padding get no writes in pack. Clear their routes in parallel.
    pid = tl.program_id(0)
    if pid != 0:
        token = (pid.to(tl.int64) - 1) * ROUTE_BLOCK + tl.arange(0, ROUTE_BLOCK)
        tl.store(output_route + token, 0, mask=token < tokens)
        tl.store(tail_route + token, 0, mask=token < tokens)
        return
    sequence = tl.arange(0, BLOCK)
    in_bounds = sequence < num_sequences
    sequence_offset = sequence
    if USE_INT64_OFFSETS:
        sequence_offset = sequence_offset.to(tl.int64)

    slot = tl.load(state_indices + sequence_offset, mask=in_bounds, other=0).to(tl.int64)
    active = in_bounds & (slot > 0)
    count_stride_s = offset_strides((count_stride_s,), USE_INT64_OFFSETS)[0]
    count = tl.load(replay_count + slot * count_stride_s, mask=active, other=0)
    if use_has_initial_state:
        count = tl.where(tl.load(has_initial_state + sequence_offset, mask=in_bounds, other=0), count, 0)
    # Emit dense input offsets for pack here, with no arange or multiply launch.
    if dense_tokens >= 0:
        tl.store(cu_seqlens, 0)
        tl.store(cu_seqlens + sequence_offset + 1, (sequence.to(tl.int64) + 1) * dense_tokens, mask=in_bounds)
        input_length = tl.full((BLOCK,), dense_tokens, tl.int32)
    else:
        begin = tl.load(cu_seqlens + sequence_offset, mask=in_bounds, other=0)
        end = tl.load(cu_seqlens + sequence_offset + 1, mask=in_bounds, other=0)
        assert_packed_offsets(begin, end, sequence, tokens, in_bounds)
        input_length = end - begin
    logical_length = tl.where(active, count + input_length, 0)

    if checkpoint_positions is not None:
        # Positions count only this call's tokens. The forward also sees the replayed tokens,
        # and can publish only the completed boundary at or before the selected position.
        position = tl.load(checkpoint_positions + sequence_offset, mask=in_bounds, other=0)
        valid = (slot > 0) & (position > 0) & (position <= input_length)
        boundary = (tl.where(valid, position, 0) + count) // _CHUNK_SIZE * _CHUNK_SIZE
        tl.store(pack_checkpoint_positions + sequence_offset, boundary, mask=in_bounds)

    # The forward commits each slot's state at its last complete chunk boundary (see NOTE
    # [Boundary commit]), so the replay cache keeps the tokens after it. Every later kernel
    # derives the old count from the packed offsets, so it is updated here.
    tl.store(replay_count + slot * count_stride_s, logical_length % _CHUNK_SIZE, mask=active)
    pack_end = tl.cumsum(logical_length, axis=0)
    tl.store(pack_cu_seqlens, 0)
    tl.store(pack_cu_seqlens + sequence_offset + 1, pack_end, mask=in_bounds)
    # Entries past the last request repeat the total so the pack search can probe the whole
    # power-of-two capacity without bounds checks.
    tl.store(search_offsets, 0)
    tl.store(search_offsets + sequence_offset + 1, pack_end, mask=sequence < search_capacity)


_PACKED_INPUTS = ("q", "k", "v", "gate", "beta")
_SEARCH_TAIL_STEPS = 7
_STRIDE_AXES = ("batch", "token", "head", "dim")


@triton.jit
def _copy_row(src, dst, size: tl.constexpr, BLOCK_F: tl.constexpr):
    # _row_layouts requires dense rows, even when slots are padded.
    for start in tl.static_range(0, size, BLOCK_F):
        offset = start + tl.arange(0, BLOCK_F)
        valid = offset < size
        tl.store(dst + offset, tl.load(src + offset, mask=valid, other=0.0), mask=valid)


# Source strides can scale with T (for example in token-innermost conv views), so each is a
# named runtime scalar: Triton ignores do_not_specialize inside tuple arguments.
@triton.jit(
    do_not_specialize=[
        *(f"{name}_{axis}_stride" for name in _PACKED_INPUTS for axis in _STRIDE_AXES),
        "dense_batch",
    ]
)
def _pack_kernel(
    sources,
    replay_caches,
    packs,
    state_indices,
    input_cu_seqlens,
    search_offsets,
    output_route,
    tail_route,
    q_batch_stride,
    q_token_stride,
    q_head_stride,
    q_dim_stride,
    k_batch_stride,
    k_token_stride,
    k_head_stride,
    k_dim_stride,
    v_batch_stride,
    v_token_stride,
    v_head_stride,
    v_dim_stride,
    gate_batch_stride,
    gate_token_stride,
    gate_head_stride,
    gate_dim_stride,
    beta_batch_stride,
    beta_token_stride,
    beta_head_stride,
    beta_dim_stride,
    dense_batch,
    replay_slot_strides,
    feature_sizes: tl.constexpr,
    head_dims: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
    SEARCH_TAIL_STEPS: tl.constexpr,
    USE_INT64_OFFSETS: tl.constexpr,
    BLOCK_F: tl.constexpr,
):
    packed_token = tl.program_id(0)
    if USE_INT64_OFFSETS:
        packed_token = packed_token.to(tl.int64)
    if packed_token >= tl.load(search_offsets + (1 << SEARCH_STEPS)):
        return

    # Count ends at or before this token, including repeated ends for empty requests.
    # The planner pads to a power of two with copies of the total, so the last 128
    # candidates can be tested in parallel instead of chaining seven dependent loads.
    low = tl.full((), 0, tl.int32)
    for step in tl.static_range(SEARCH_STEPS - SEARCH_TAIL_STEPS):
        probe = low + (1 << (SEARCH_STEPS - 1 - step))
        low = tl.where(tl.load(search_offsets + probe) <= packed_token, probe, low)
    ends = tl.load(search_offsets + low + tl.arange(0, 1 << SEARCH_TAIL_STEPS) + 1)
    sequence = low + tl.sum((ends <= packed_token).to(tl.int32), axis=0)
    pack_start = tl.load(search_offsets + sequence).to(tl.int64)
    pack_end = tl.load(search_offsets + sequence + 1).to(tl.int64)
    slot = tl.load(state_indices + sequence).to(tl.int64)
    input_end = tl.load(input_cu_seqlens + sequence + 1).to(tl.int64)
    input_start = tl.load(input_cu_seqlens + sequence).to(tl.int64)
    logical_token = packed_token - pack_start
    # Input and packed rows end together. Matching by distance from the end puts
    # replayed tokens before input_start, without reading the already-updated count.
    input_token = input_end - (pack_end - packed_token)
    # A dense batch row holds one request (zero batch stride when packed); a runtime flag
    # rather than a constexpr keeps one variant across batch sizes, one included.
    source_index = (sequence, input_token - input_start * dense_batch)
    source_strides = (
        (q_batch_stride, q_token_stride, q_head_stride, q_dim_stride),
        (k_batch_stride, k_token_stride, k_head_stride, k_dim_stride),
        (v_batch_stride, v_token_stride, v_head_stride, v_dim_stride),
        (gate_batch_stride, gate_token_stride, gate_head_stride, gate_dim_stride),
        (beta_batch_stride, beta_token_stride, beta_head_stride, beta_dim_stride),
    )
    # A whole CTA reads either a dense replay row or a strided input row.
    if input_token < input_start:
        for i in tl.static_range(len(sources)):
            src = replay_caches[i] + ptr_offset(
                (slot, logical_token), offset_strides(replay_slot_strides[i], USE_INT64_OFFSETS)
            )
            dst = packs[i] + packed_token * feature_sizes[i]
            _copy_row(src, dst, feature_sizes[i], BLOCK_F)
    else:
        for i in tl.static_range(len(sources)):
            strides = offset_strides(source_strides[i], USE_INT64_OFFSETS)
            src = sources[i] + ptr_offset(source_index, (strides[0], strides[1]))
            dst = packs[i] + packed_token * feature_sizes[i]
            for start in tl.static_range(0, feature_sizes[i], BLOCK_F):
                offset = start + tl.arange(0, BLOCK_F)
                valid = offset < feature_sizes[i]
                source = ptr_offset((offset // head_dims[i], offset % head_dims[i]), (strides[2], strides[3]))
                tl.store(dst + offset, tl.load(src + source, mask=valid, other=0.0), mask=valid)
        tl.store(output_route + input_token, packed_token + 1)
        # Tokens after the last complete boundary stay in the replay cache.
        complete_length = (pack_end - pack_start) // _CHUNK_SIZE * _CHUNK_SIZE
        tl.store(
            tail_route + input_token,
            tl.where(logical_token >= complete_length, slot * _CHUNK_SIZE + logical_token - complete_length + 1, 0),
        )


@triton.jit
def _unpack_kernel(
    pack_output,
    output,
    output_route,
    tail_route,
    packs,
    replay_caches,
    replay_slot_strides,
    output_token_stride,
    feature_sizes: tl.constexpr,
    output_feature_size: tl.constexpr,
    USE_INT64_OFFSETS: tl.constexpr,
    BLOCK_F: tl.constexpr,
):
    # Split the output and the five cache rows across CTAs. Each program copies
    # contiguous features from a single packed row into a single destination.
    token = tl.program_id(0)
    if USE_INT64_OFFSETS:
        token = token.to(tl.int64)
    row = tl.program_id(1)
    output_token_stride = offset_strides((output_token_stride,), USE_INT64_OFFSETS)[0]
    packed_token = tl.load(output_route + token) - 1
    if row == 0:
        for start in tl.static_range(0, output_feature_size, BLOCK_F):
            offset = start + tl.arange(0, BLOCK_F)
            valid = offset < output_feature_size
            value = tl.load(
                pack_output + packed_token * output_feature_size + offset, mask=(packed_token >= 0) & valid, other=0.0
            )
            tl.store(output + token * output_token_stride + offset, value, mask=valid)
        return
    if packed_token < 0:
        return
    destination = tl.load(tail_route + token) - 1
    if destination < 0:
        return
    for i in tl.static_range(len(packs)):
        if (tl.num_programs(1) == 2) | (row == i + 1):
            dst = replay_caches[i] + ptr_offset(
                (destination // _CHUNK_SIZE, destination % _CHUNK_SIZE),
                offset_strides(replay_slot_strides[i], USE_INT64_OFFSETS),
            )
            src = packs[i] + packed_token * feature_sizes[i]
            _copy_row(src, dst, feature_sizes[i], BLOCK_F)


def pack_paged_chunk_replay(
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
    """Pack each sequence's replayed tokens and new tokens for one boundary-committing forward.

    ``input_cu_seqlens=None`` means one request per dense batch row of ``q.shape[1]`` tokens; the
    plan kernel then writes those offsets itself. Also advances ``replay_count`` to each
    sequence's tokens after its last complete boundary.
    Returns the five packed inputs, the packed offsets, the packed index plus one of each new token's output (0: none), its replay
    cache destination ``slot * 64 + row`` plus one (0: none), and the checkpoint positions
    in packed coordinates.
    """
    _validate_replay_aliases(
        (
            ("q", replay_q),
            ("k", replay_k),
            ("v", replay_v),
            ("gate", replay_gate),
            ("beta", replay_beta),
            ("count", replay_count),
        ),
        state_cache,
        (
            ("q", q),
            ("k", k),
            ("v", v),
            ("gate", gate),
            ("beta", beta),
            ("state_indices", state_indices),
            ("has_initial_state", has_initial_state),
            ("cu_seqlens", input_cu_seqlens),
        ),
    )
    # The pack copies replay-cache-wide rows from each source token.
    sources = (q, k, v, gate, beta)
    replay_caches = (replay_q, replay_k, replay_v, replay_gate, replay_beta)
    for name, source, cache in zip(_PACKED_INPUTS, sources, replay_caches, strict=True):
        if source.shape[:2] != q.shape[:2] or source.shape[2:] != cache.shape[2:]:
            raise ValueError(f"{name} token rows must match q's tokens and the replay_state {name} rows")
    # The plan kernel reads one route, mask entry and offset pair per request.
    dense_tokens = -1
    if input_cu_seqlens is None:
        num_sequences, dense_tokens = q.shape[:2]
        input_cu_seqlens = replay_count.new_empty((num_sequences + 1,))
    else:
        validate_cu_seqlens(q.shape[0], q.device, input_cu_seqlens=input_cu_seqlens)
        num_sequences = input_cu_seqlens.shape[0] - 1
    validate_state_indices(state_indices, num_sequences, q.device)
    validate_has_initial_state(has_initial_state, num_sequences, q.device)
    # Mutating custom ops cannot return an optional tensor: no checkpoints return an empty one.
    pack_checkpoint_positions = replay_count.new_empty((0,))
    if checkpoint_positions is not None:
        if (
            checkpoint_positions.shape != (num_sequences,)
            or checkpoint_positions.dtype != torch.int32
            or checkpoint_positions.device != q.device
            or not checkpoint_positions.is_contiguous()
        ):
            raise ValueError("checkpoint_positions must be contiguous int32 [N] on the input device")
        pack_checkpoint_positions = torch.empty_like(checkpoint_positions)
    # Keep the token axis on grid X: CUDA grid Y is limited to 65,535. This aggregate
    # capacity also avoids repeating the total packed-token bound for every request.
    output_capacity = q.shape[0] * q.shape[1]
    pack_capacity = replay_pack_capacity(output_capacity, num_sequences)
    # The pack kernel searches the requests over a power-of-two capacity and tests its last
    # 2 ** _SEARCH_TAIL_STEPS candidates at once, so the capacity must cover that tail. The
    # floor also lets decode batch sizes up to 128 share one variant.
    search_capacity = triton.next_power_of_2(max(1 << _SEARCH_TAIL_STEPS, num_sequences))
    pack_cu_seqlens = replay_count.new_empty((num_sequences + 1,))
    search_offsets = replay_count.new_empty((search_capacity + 1,))
    output_route = q.new_empty((output_capacity,), dtype=torch.int64)
    tail_route = torch.empty_like(output_route)
    packs = tuple(cache.new_empty((1, pack_capacity, *cache.shape[2:])) for cache in replay_caches)
    # Check the row layouts before the plan kernel advances the counts.
    row_layouts = _row_layouts(replay_caches, packs)
    plan_block = search_capacity
    route_block = 512
    launch_addressed(
        _plan_kernel[(1 + triton.cdiv(output_capacity, route_block),)],
        replay_count,
        state_indices,
        has_initial_state if has_initial_state is not None else state_indices,
        input_cu_seqlens,
        pack_cu_seqlens,
        search_offsets,
        checkpoint_positions,
        pack_checkpoint_positions if checkpoint_positions is not None else None,
        output_route,
        tail_route,
        count_stride_s=replay_count.stride(0),
        num_sequences=num_sequences,
        search_capacity=search_capacity,
        tokens=output_capacity,
        dense_tokens=dense_tokens,
        use_has_initial_state=has_initial_state is not None,
        BLOCK=plan_block,
        ROUTE_BLOCK=route_block,
        num_warps=min(8, max(1, plan_block // 32)),
    )

    is_packed = q.shape[0] == 1
    source_strides = {
        f"{name}_{axis}_stride": 0 if is_packed and axis == "batch" else stride
        for name, source in zip(_PACKED_INPUTS, sources, strict=True)
        for axis, stride in zip(_STRIDE_AXES, _token_strides(source), strict=True)
    }
    launch_addressed(
        _pack_kernel[(pack_capacity,)],
        sources,
        replay_caches,
        packs,
        state_indices,
        input_cu_seqlens,
        search_offsets,
        output_route,
        tail_route,
        **source_strides,
        dense_batch=0 if is_packed else 1,
        **row_layouts,
        head_dims=tuple(pack.shape[3] if pack.ndim == 4 else 1 for pack in packs),
        SEARCH_STEPS=search_capacity.bit_length() - 1,
        SEARCH_TAIL_STEPS=_SEARCH_TAIL_STEPS,
        BLOCK_F=2048,
    )
    return (*packs, pack_cu_seqlens, output_route, tail_route, pack_checkpoint_positions)


def unpack_paged_chunk_replay(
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
    """Scatter new-token outputs into ``out``, one ``H * V`` row per input token, and keep the
    tokens after each last complete boundary."""
    if not pack_output.is_contiguous():
        raise ValueError("pack_output must be contiguous")
    tokens, feature_size = out.shape
    if tokens != output_route.shape[0] or feature_size != math.prod(pack_output.shape[2:]) or out.stride(1) != 1:
        raise ValueError("out must hold one contiguous output row per input token")
    if tokens > 1 and out.stride(0) < feature_size:
        raise ValueError("out token rows must not overlap")
    if tail_route.shape != output_route.shape:
        raise ValueError("tail_route must have one entry per input token")
    packs = (pack_q, pack_k, pack_v, pack_gate, pack_beta)
    replay_caches = (replay_q, replay_k, replay_v, replay_gate, replay_beta)
    row_layouts = _row_layouts(replay_caches, packs)
    launch_addressed(
        # One CTA per output row and per cache row hides latency on small steps. Past 1024
        # input tokens most rows commit no tail, so one CTA per token copies all five caches.
        _unpack_kernel[(output_route.shape[0], len(packs) + 1 if output_route.shape[0] <= 1024 else 2)],
        pack_output,
        out,
        output_route,
        tail_route,
        packs,
        replay_caches,
        **row_layouts,
        # A single row's stride is unused.
        output_token_stride=out.stride(0) if tokens > 1 else feature_size,
        output_feature_size=feature_size,
        BLOCK_F=4096,
    )


__all__ = ["pack_paged_chunk_replay", "unpack_paged_chunk_replay"]
