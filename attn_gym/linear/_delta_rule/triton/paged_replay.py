# Copyright (c) 2025 Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Active-slot cache movement for streaming paged chunk KDA and GDN.

Request counts, batch sizes, and token counts reach the kernels as runtime arguments so
serving traffic does not recompile them. Element-count bounds keep Triton's default
integer specialization: the ``% 16`` divisibility hint keeps the bound mask aligned so
loads and stores stay vectorized (dropping it is slower), and the counts
carry a factor of the 64-token window or of the head dimension, so they stay in one class.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from attn_gym._backends.triton.utils import launch_addressed, offset_strides, ptr_offset
from attn_gym.linear._delta_rule.constants import DEFAULT_CHUNK_SIZE
from attn_gym.linear._delta_rule.paged_state import validate_has_initial_state, validate_state_indices
from attn_gym.linear._delta_rule.state_checkpoints import (
    checkpoint_writes,
    state_checkpoints_from_op_args,
    validate_state_checkpoints_metadata,
)
from attn_gym.linear._delta_rule.triton.chunk_scheduler import assert_packed_offsets
from attn_gym.linear._delta_rule.triton.paged_state import block_offsets, gather_paged_states
from attn_gym.linear._delta_rule.triton.state_checkpoints import store_checkpoint
from attn_gym.linear._delta_rule.validation import replay_pack_capacity

# Host arithmetic on this value yields ``tl.constexpr`` objects, which Triton treats as
# compile-time constants even in runtime argument slots; cast such sizes with ``int()``.
_CHUNK_SIZE = tl.constexpr(DEFAULT_CHUNK_SIZE)


def _packed_rows_are_disjoint(left: torch.Tensor, right: torch.Tensor) -> bool:
    """Prove that two dense-row views of the same paged storage do not overlap."""

    def row_layout(tensor: torch.Tensor) -> tuple[int, int, int, int] | None:
        if tensor.ndim == 0 or tensor.shape[0] == 0:
            return None
        expected_stride = 1
        for size, stride in reversed(tuple(zip(tensor.shape[1:], tensor.stride()[1:]))):
            if size != 1 and stride != expected_stride:
                return None
            expected_stride *= size
        element_size = tensor.element_size()
        return (
            tensor.storage_offset() * element_size,
            expected_stride * element_size,
            tensor.stride(0) * element_size,
            tensor.shape[0],
        )

    left_layout = row_layout(left)
    right_layout = row_layout(right)
    if left_layout is None or right_layout is None:
        return False
    left_start, left_size, left_stride, left_rows = left_layout
    right_start, right_size, right_stride, right_rows = right_layout
    left_end = left_start + (left_rows - 1) * left_stride + left_size
    right_end = right_start + (right_rows - 1) * right_stride + right_size
    if left_end <= right_start or right_end <= left_start:
        return True
    if left_stride <= 0 or left_stride != right_stride:
        return False
    if left_size > left_stride or right_size > right_stride:
        return False
    right_offset = (right_start - left_start) % left_stride
    return right_offset >= left_size and left_stride - right_offset >= right_size


def _tensors_overlap(left: torch.Tensor, right: torch.Tensor) -> bool:
    return torch._C._overlaps(left, right) and not _packed_rows_are_disjoint(left, right)


def _token_strides(tensor: torch.Tensor) -> tuple[int, ...]:
    """Return ``(batch, token, head, dim)`` strides, treating a 3-D tensor as ``dim == 1``."""
    return tensor.stride() if tensor.ndim == 4 else (*tensor.stride(), 0)


def _validate_replay_aliases(
    replay_tensors: tuple[tuple[str, torch.Tensor], ...],
    state_cache: torch.Tensor | None,
    read_only_tensors: tuple[tuple[str, torch.Tensor | None], ...],
) -> None:
    """Reject storage aliasing that would make replay updates order-dependent: the replay buffers
    and the state pool are written while the inputs and routes are still being read."""
    for index, (name, tensor) in enumerate(replay_tensors):
        for other_name, other_tensor in replay_tensors[index + 1 :]:
            if _tensors_overlap(tensor, other_tensor):
                raise ValueError(f"replay_state {name} must not alias replay_state {other_name}")
        for other_name, other_tensor in (("state_cache", state_cache), *read_only_tensors):
            if other_tensor is not None and _tensors_overlap(tensor, other_tensor):
                raise ValueError(f"replay_state {name} must not alias {other_name}")
    for other_name, other_tensor in read_only_tensors:
        if state_cache is not None and other_tensor is not None and _tensors_overlap(state_cache, other_tensor):
            raise ValueError(f"state_cache must not alias {other_name}")


# debug=True for assert_packed_offsets: this is the first kernel that reads the caller's offsets;
# warpdrive and the fused kernels only see the derived prefix offsets.
@triton.jit(debug=True, do_not_specialize=["num_sequences", "search_capacity", "tokens"])
def _plan_prefill_kernel(
    replay_count,
    state_indices,
    has_initial_state,
    cu_seqlens,
    tail_counts,
    prefix_cu_seqlens,
    pack_cu_seqlens,
    checkpoint_positions,
    prefix_checkpoint_positions,
    count_stride_s: tl.constexpr,
    num_sequences,
    search_capacity,
    tokens,
    use_has_initial_state: tl.constexpr,
    USE_INT64_OFFSETS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    sequence = tl.arange(0, BLOCK)
    in_bounds = sequence < num_sequences
    sequence_offset = sequence
    if USE_INT64_OFFSETS:
        sequence_offset = sequence_offset.to(tl.int64)

    slot = tl.load(state_indices + sequence_offset, mask=in_bounds, other=0).to(tl.int64)
    count = tl.load(
        replay_count + slot * count_stride_s,
        mask=in_bounds & (slot > 0),
        other=0,
    )
    if use_has_initial_state:
        count = tl.where(
            tl.load(has_initial_state + sequence_offset, mask=in_bounds, other=0),
            count,
            0,
        )
    begin = tl.load(cu_seqlens + sequence_offset, mask=in_bounds, other=0)
    end = tl.load(cu_seqlens + sequence_offset + 1, mask=in_bounds, other=0)
    assert_packed_offsets(begin, end, sequence, tokens, in_bounds)
    input_length = end - begin
    logical_length = tl.where(in_bounds & (slot > 0), count + input_length, 0)
    complete_length = logical_length // _CHUNK_SIZE * _CHUNK_SIZE
    tail_count = logical_length - complete_length

    if checkpoint_positions is not None:
        # Positions count only this call's tokens. The prefix pass sees replayed tokens too,
        # and can publish only the completed boundary at or before the selected position.
        position = tl.load(checkpoint_positions + sequence_offset, mask=in_bounds, other=0)
        valid = (slot > 0) & (position > 0) & (position <= input_length)
        boundary = (tl.where(valid, position, 0) + count) // _CHUNK_SIZE * _CHUNK_SIZE
        tl.store(prefix_checkpoint_positions + sequence_offset, boundary, mask=in_bounds)

    tl.store(prefix_cu_seqlens, 0)
    tl.store(pack_cu_seqlens, 0)
    tl.store(tail_counts + sequence_offset, tail_count, mask=in_bounds)
    tl.store(
        prefix_cu_seqlens + sequence_offset + 1,
        tl.cumsum(complete_length, axis=0),
        mask=in_bounds,
    )
    # Entries past the last request repeat the total so the pack search can probe the whole
    # power-of-two capacity without bounds checks.
    tl.store(
        pack_cu_seqlens + sequence_offset + 1,
        tl.cumsum(logical_length, axis=0),
        mask=sequence < search_capacity,
    )


@triton.jit(
    do_not_specialize=[
        "source_batch_stride",
        "source_token_stride",
        "source_head_stride",
        "source_dim_stride",
    ]
)
def _pack_prefill_kernel(
    source,
    replay_cache,
    state_indices,
    input_cu_seqlens,
    prefix_cu_seqlens,
    pack_cu_seqlens,
    tail_counts,
    prefix,
    tail,
    output_route,
    source_batch_stride,
    source_token_stride,
    source_head_stride,
    source_dim_stride,
    replay_strides: tl.constexpr,
    prefix_strides: tl.constexpr,
    tail_strides: tl.constexpr,
    num_heads: tl.constexpr,
    head_dim: tl.constexpr,
    is_packed: tl.constexpr,
    write_output_routes: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
    USE_INT64_OFFSETS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offset = block_offsets(BLOCK, USE_INT64_OFFSETS)
    feature_size = num_heads * head_dim
    feature = offset % feature_size
    packed_token = offset // feature_size

    # Find the request owning each token in the compact logical work space: the number of
    # boundaries at or before the token. The search halves a power-of-two candidate range
    # ``[low, low + 2 ** SEARCH_STEPS)`` whose boundaries the plan kernel padded past the
    # last request with the total, so every probe is in bounds and repeated boundaries skip
    # inactive, empty, and padding requests alike. Starting from a compile-time range lets
    # the compiler fold the first probes to fixed addresses.
    total_tokens = tl.load(pack_cu_seqlens + (1 << SEARCH_STEPS))
    low = tl.zeros_like(packed_token)
    for step in tl.static_range(SEARCH_STEPS):
        probe = low + (1 << (SEARCH_STEPS - 1 - step))
        boundary = tl.load(pack_cu_seqlens + probe)
        low = tl.where(boundary <= packed_token, probe, low)
    sequence = low
    # Tokens at or past the total belong to no request and land on the last candidate, so
    # this is the only bound the launch needs.
    in_bounds = packed_token < total_tokens
    pack_start = tl.load(
        pack_cu_seqlens + sequence,
        mask=in_bounds,
        other=0,
    ).to(tl.int64)
    logical_token = packed_token - pack_start
    head = feature // head_dim
    dim = feature % head_dim
    slot = tl.load(state_indices + sequence, mask=in_bounds, other=0).to(tl.int64)
    input_start = tl.load(input_cu_seqlens + sequence, mask=in_bounds, other=0).to(tl.int64)
    input_length = tl.load(input_cu_seqlens + sequence + 1, mask=in_bounds, other=0) - input_start
    prefix_start = tl.load(prefix_cu_seqlens + sequence, mask=in_bounds, other=0).to(tl.int64)
    complete_length = tl.load(prefix_cu_seqlens + sequence + 1, mask=in_bounds, other=0) - prefix_start
    tail_count = tl.load(tail_counts + sequence, mask=in_bounds, other=0)
    count = tl.where(slot > 0, complete_length + tail_count - input_length, 0)
    active = in_bounds & (slot > 0) & (logical_token < complete_length + tail_count)

    from_replay = active & (logical_token < count)
    input_token = input_start + logical_token - count
    value = tl.where(
        from_replay,
        tl.load(
            replay_cache + ptr_offset((slot, logical_token, head, dim), replay_strides),
            mask=from_replay,
            other=0.0,
        ),
        tl.load(
            source
            + ptr_offset(
                (
                    0 if is_packed else sequence,
                    input_token if is_packed else input_token - input_start,
                    head,
                    dim,
                ),
                offset_strides(
                    (source_batch_stride, source_token_stride, source_head_stride, source_dim_stride),
                    USE_INT64_OFFSETS,
                ),
            ),
            mask=active & ~from_replay,
            other=0.0,
        ),
    )

    in_prefix = active & (logical_token < complete_length)
    tl.store(
        prefix
        + ptr_offset(
            (
                0,
                prefix_start + logical_token,
                head,
                dim,
            ),
            prefix_strides,
        ),
        value,
        mask=in_prefix,
    )
    tl.store(
        tail
        + ptr_offset(
            (sequence, logical_token - complete_length, head, dim),
            tail_strides,
        ),
        value,
        mask=active & ~in_prefix,
    )
    if write_output_routes:
        is_input = active & (logical_token >= count)
        output_token = input_start + logical_token - count
        first_feature = feature == 0
        tl.store(
            output_route + output_token,
            tl.where(
                in_prefix,
                prefix_start + logical_token + 1,
                -(sequence * _CHUNK_SIZE + logical_token - complete_length + 1),
            ),
            mask=is_input & first_feature,
        )


@triton.jit
def _scatter_output_kernel(
    prefix,
    tail,
    output_route,
    output,
    feature_size: tl.constexpr,
    num_elements,
    USE_INT64_OFFSETS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offset = block_offsets(BLOCK, USE_INT64_OFFSETS)
    in_bounds = offset < num_elements
    output_token = offset // feature_size
    feature = offset % feature_size
    route = tl.load(output_route + output_token, mask=in_bounds, other=0).to(tl.int64)
    from_prefix = in_bounds & (route > 0)
    from_tail = in_bounds & (route < 0)
    prefix_token = route - 1
    tail_token = -route - 1
    value = tl.where(
        from_prefix,
        tl.load(prefix + prefix_token * feature_size + feature, mask=from_prefix, other=0.0),
        tl.load(tail + tail_token * feature_size + feature, mask=from_tail, other=0.0),
    )
    tl.store(
        output + offset,
        value,
        mask=from_prefix | from_tail,
    )


@triton.jit
def _commit_tail_kernel(
    tail,
    tail_counts,
    state_indices,
    replay_cache,
    replay_count,
    tail_strides: tl.constexpr,
    replay_strides: tl.constexpr,
    count_stride_s: tl.constexpr,
    num_heads: tl.constexpr,
    head_dim: tl.constexpr,
    write_count: tl.constexpr,
    num_elements,
    USE_INT64_OFFSETS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offset = block_offsets(BLOCK, USE_INT64_OFFSETS)
    feature_size = num_heads * head_dim
    sequence_size = _CHUNK_SIZE * feature_size
    in_bounds = offset < num_elements
    sequence = offset // sequence_size
    local_offset = offset % sequence_size
    feature = local_offset % feature_size
    token = local_offset // feature_size
    head = feature // head_dim
    dim = feature % head_dim
    slot = tl.load(state_indices + sequence, mask=in_bounds, other=0).to(tl.int64)
    tail_count = tl.load(tail_counts + sequence, mask=in_bounds, other=0)
    active = in_bounds & (slot > 0) & (token < tail_count)
    tl.store(
        replay_cache + ptr_offset((slot, token, head, dim), replay_strides),
        tl.load(
            tail + ptr_offset((sequence, token, head, dim), tail_strides),
            mask=active,
            other=0.0,
        ),
        mask=active,
    )
    if write_count:
        tl.store(
            replay_count + slot * count_stride_s + local_offset * 0,
            tail_count,
            mask=in_bounds & (local_offset == 0) & (slot > 0),
        )


@triton.jit(do_not_specialize=["num_active"])
def _gather_counts_kernel(
    replay_count,
    state_indices,
    has_initial_state,
    active_counts,
    count_stride_s: tl.constexpr,
    num_active,
    use_has_initial_state: tl.constexpr,
    USE_INT64_OFFSETS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    active_index = block_offsets(BLOCK, USE_INT64_OFFSETS)
    in_bounds = active_index < num_active
    slot = tl.load(state_indices + active_index, mask=in_bounds, other=0).to(tl.int64)
    count = tl.load(
        replay_count + slot * count_stride_s,
        mask=in_bounds & (slot > 0),
        other=0,
    )
    if use_has_initial_state:
        count = tl.where(
            tl.load(has_initial_state + active_index, mask=in_bounds, other=0),
            count,
            0,
        )
    tl.store(active_counts + active_index, count, mask=in_bounds)


@triton.jit(do_not_specialize=["num_active"])
def _prepare_decode_counts_kernel(
    replay_count,
    state_indices,
    has_initial_state,
    active_counts,
    write_state,
    checkpoint_positions,
    checkpoint_slots,
    paged_checkpoint_positions,
    paged_checkpoint_slots,
    count_stride_s: tl.constexpr,
    num_active,
    chunk_size: tl.constexpr,
    use_has_initial_state: tl.constexpr,
    USE_INT64_OFFSETS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    active_index = block_offsets(BLOCK, USE_INT64_OFFSETS)
    in_bounds = active_index < num_active
    slot = tl.load(state_indices + active_index, mask=in_bounds, other=0).to(tl.int64)
    active = in_bounds & (slot > 0)
    count = tl.load(replay_count + slot * count_stride_s, mask=active, other=0)
    if use_has_initial_state:
        count = tl.where(
            tl.load(has_initial_state + active_index, mask=in_bounds, other=0),
            count,
            0,
        )
    completes_chunk = count == chunk_size - 1
    tl.store(active_counts + active_index, count, mask=in_bounds)
    if write_state is not None:
        tl.store(write_state + active_index, completes_chunk, mask=in_bounds)
    tl.store(
        replay_count + slot * count_stride_s,
        tl.where(completes_chunk, 0, count + 1),
        mask=active,
    )
    if checkpoint_positions is not None:
        position = tl.load(checkpoint_positions + active_index, mask=active, other=0)
        publish = active & completes_chunk & (position == 1)
        target = tl.load(checkpoint_slots + active_index, mask=active, other=0)
        tl.device_assert(
            tl.where(active & ~publish, target, 0) <= 0,
            "invalid state checkpoint position",
        )
        if paged_checkpoint_positions is not None:
            tl.store(
                paged_checkpoint_positions + active_index,
                tl.where(publish, chunk_size, 0),
                mask=in_bounds,
            )
        tl.store(
            paged_checkpoint_slots + active_index,
            tl.where(publish, target, 0),
            mask=in_bounds,
        )


@triton.jit
def _update_and_gather_kernel(
    replay_cache,
    current,
    state_indices,
    active_counts,
    active_cache,
    cache_strides: tl.constexpr,
    current_strides: tl.constexpr,
    active_strides: tl.constexpr,
    head_dim: tl.constexpr,
    num_tokens: tl.constexpr,
    feature_size: tl.constexpr,
    FEATURE_CONTIGUOUS: tl.constexpr,
    USE_INT64_OFFSETS: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_F: tl.constexpr,
):
    index_type: tl.constexpr = tl.int64 if USE_INT64_OFFSETS else tl.int32
    active_index = tl.program_id(0).to(index_type)
    pid_t = tl.program_id(1).to(index_type)
    pid_f = tl.program_id(2).to(index_type)
    slot = tl.load(state_indices + active_index).to(tl.int64)
    count = tl.load(active_counts + active_index)
    token_base = pid_t * BLOCK_T
    tokens = token_base + tl.arange(0, BLOCK_T).to(index_type)
    features = pid_f * BLOCK_F + tl.arange(0, BLOCK_F).to(index_type)
    token_mask = tokens < num_tokens
    feature_mask = features < feature_size
    mask2d = token_mask[:, None] & feature_mask[None, :]
    act_s = offset_strides(active_strides, USE_INT64_OFFSETS)
    if FEATURE_CONTIGUOUS:
        active_offset = active_index * act_s[0] + tokens[:, None] * act_s[1] + features[None, :]
    else:
        head = features // head_dim
        dim = features % head_dim
        active_offset = ptr_offset((active_index, tokens[:, None], head[None, :], dim[None, :]), act_s)
    if (slot <= 0) | (token_base > count):
        tl.store(
            active_cache + active_offset,
            tl.zeros([BLOCK_T, BLOCK_F], dtype=active_cache.dtype.element_ty),
            mask=mask2d,
        )
        return
    cache_s = offset_strides(cache_strides, USE_INT64_OFFSETS)
    cur_s = offset_strides(current_strides, USE_INT64_OFFSETS)
    if FEATURE_CONTIGUOUS:
        cache_offset = slot * cache_s[0] + tokens[:, None] * cache_s[1] + features[None, :]
        cur_cache_offset = slot * cache_s[0] + count.to(index_type) * cache_s[1] + features
        current_offset = active_index * cur_s[0] + features
    else:
        head = features // head_dim
        dim = features % head_dim
        cache_offset = ptr_offset((slot, tokens[:, None], head[None, :], dim[None, :]), cache_s)
        cur_cache_offset = ptr_offset((slot, count.to(index_type), head, dim), cache_s)
        current_offset = ptr_offset((active_index, 0, head, dim), cur_s)
    value = tl.load(replay_cache + cache_offset, mask=mask2d & (tokens[:, None] < count), other=0.0)
    if (count >= token_base) & (count < token_base + BLOCK_T):
        current_value = tl.load(current + current_offset, mask=feature_mask, other=0.0)
        tl.store(replay_cache + cur_cache_offset, current_value, mask=feature_mask)
        value = tl.where((tokens[:, None] == count) & feature_mask[None, :], current_value[None, :], value)
    tl.store(active_cache + active_offset, value, mask=mask2d)


@triton.jit
def _commit_state_kernel(
    final_state,
    state_indices,
    has_initial_state,
    active_counts,
    state_cache,
    replay_count,
    checkpoints,
    final_stride_b: tl.constexpr,
    state_stride_s: tl.constexpr,
    count_stride_s: tl.constexpr,
    state_size: tl.constexpr,
    chunk_size: tl.constexpr,
    num_elements,
    use_has_initial_state: tl.constexpr,
    USE_INT64_OFFSETS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offset = block_offsets(BLOCK, USE_INT64_OFFSETS)
    in_bounds = offset < num_elements
    state_offset = offset % state_size
    active_index = offset // state_size
    slot = tl.load(state_indices + active_index, mask=in_bounds, other=0).to(tl.int64)
    active = in_bounds & (slot > 0)
    count = tl.load(active_counts + active_index, mask=in_bounds, other=0)
    completes_chunk = count == chunk_size - 1
    fresh_slot = False
    if use_has_initial_state:
        fresh_slot = ~tl.load(has_initial_state + active_index, mask=in_bounds, other=0)
    boundary_state = tl.load(
        final_state + ptr_offset((active_index, state_offset), (final_stride_b, 1)),
        mask=active & completes_chunk,
        other=0.0,
    )
    tl.store(
        state_cache + ptr_offset((slot, state_offset), (state_stride_s, 1)),
        boundary_state,
        mask=active & (completes_chunk | fresh_slot),
    )
    if checkpoints is not None:
        position = tl.load(checkpoints.checkpoint_positions + active_index, mask=active, other=0)
        publish = active & completes_chunk & (position == 1)
        # In debug builds, a positive destination requires a reachable boundary. The extra
        # slot lookup for a skipped write is used only by the assertion.
        tl.device_assert(
            tl.load(checkpoints.checkpoint_slots + active_index, mask=active & ~publish, other=0) <= 0,
            "invalid state checkpoint position",
        )
        target = tl.load(checkpoints.checkpoint_slots + active_index, mask=publish, other=0)
        store_checkpoint(checkpoints, target, state_offset, boundary_state, publish & (target > 0))
    tl.store(
        replay_count + slot * count_stride_s,
        tl.where(count == chunk_size - 1, 0, count + 1),
        mask=active & (state_offset == 0),
    )


def prepare_paged_chunk_replay(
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
    """Append one token and gather active replay windows and boundary states."""
    num_active = q.shape[0]
    validate_state_indices(state_indices, num_active, q.device)
    validate_has_initial_state(has_initial_state, num_active, q.device)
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
        ),
    )
    active_counts = replay_count.new_empty((num_active,))
    active_state = state_cache.new_empty((num_active, *state_cache.shape[1:]), dtype=torch.float32)
    active_caches = tuple(
        cache.new_empty((num_active, *cache.shape[1:]))
        for cache in (replay_q, replay_k, replay_v, replay_gate, replay_beta)
    )
    count_block = 128
    launch_addressed(
        _gather_counts_kernel[(triton.cdiv(num_active, count_block),)],
        replay_count,
        state_indices,
        has_initial_state if has_initial_state is not None else state_indices,
        active_counts,
        count_stride_s=replay_count.stride(0),
        num_active=num_active,
        use_has_initial_state=has_initial_state is not None,
        BLOCK=count_block,
    )

    _launch_update_and_gather(
        (replay_q, replay_k, replay_v, replay_gate, replay_beta),
        (q, k, v, gate, beta),
        active_caches,
        state_indices,
        active_counts,
    )
    gather_paged_states(state_cache, state_indices, has_initial_state, active_state)
    return (*active_caches, active_state, active_counts)


def _is_feature_contiguous(strides: tuple[int, int, int, int], head_dim: int) -> bool:
    return strides[3] == 1 and strides[2] == head_dim


def _launch_update_and_gather(
    caches: tuple[torch.Tensor, ...],
    currents: tuple[torch.Tensor, ...],
    active_caches: tuple[torch.Tensor, ...],
    state_indices: torch.Tensor,
    active_counts: torch.Tensor,
) -> None:
    num_active = state_indices.shape[0]
    for cache, current, active_cache in zip(caches, currents, active_caches, strict=True):
        head_dim = current.shape[3] if current.ndim == 4 else 1
        feature_size = current.shape[2] * head_dim
        num_tokens = cache.shape[1]
        cache_strides = _token_strides(cache)
        current_strides = _token_strides(current)
        active_strides = _token_strides(active_cache)
        feature_contiguous = (
            _is_feature_contiguous(cache_strides, head_dim)
            and _is_feature_contiguous(current_strides, head_dim)
            and _is_feature_contiguous(active_strides, head_dim)
        )
        if feature_size >= 512:
            block_t, block_f = 4, 512
        else:
            block_t = triton.next_power_of_2(num_tokens)
            block_f = max(32, triton.next_power_of_2(feature_size))
        grid = (num_active, triton.cdiv(num_tokens, block_t), triton.cdiv(feature_size, block_f))
        launch_addressed(
            _update_and_gather_kernel[grid],
            cache,
            current,
            state_indices,
            active_counts,
            active_cache,
            cache_strides=cache_strides,
            current_strides=current_strides,
            active_strides=active_strides,
            head_dim=head_dim,
            num_tokens=num_tokens,
            feature_size=feature_size,
            FEATURE_CONTIGUOUS=feature_contiguous,
            BLOCK_T=block_t,
            BLOCK_F=block_f,
        )


def prepare_paged_chunk_replay_decode(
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
) -> tuple[torch.Tensor | None, ...]:
    """Append one decode token, advance replay counts, and build state-write / checkpoint masks."""
    num_active = q.shape[0]
    # Allocated before the counts advance, so a failed allocation leaves the caches unchanged.
    active_caches = tuple(
        cache.new_empty((num_active, *cache.shape[1:]))
        for cache in (replay_q, replay_k, replay_v, replay_gate, replay_beta)
    )
    active_counts, write_state, paged_checkpoint_positions, paged_checkpoint_slots = prepare_decode_counts(
        q, k, v, gate, beta, state_cache, replay_q, replay_k, replay_v, replay_gate, replay_beta, replay_count,
        state_indices, has_initial_state, checkpoint_states, checkpoint_positions, checkpoint_slots,
        chunk_replay=True,
    )  # fmt: skip
    _launch_update_and_gather(
        (replay_q, replay_k, replay_v, replay_gate, replay_beta),
        (q, k, v, gate, beta),
        active_caches,
        state_indices,
        active_counts,
    )
    return (*active_caches, active_counts, write_state, paged_checkpoint_positions, paged_checkpoint_slots)


def prepare_decode_counts(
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
    checkpoint_states: torch.Tensor | None,
    checkpoint_positions: torch.Tensor | None,
    checkpoint_slots: torch.Tensor | None,
    *,
    chunk_replay: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor]:
    """Validate a one-token replay decode and advance its counts. Returns each sequence's buffered
    tokens before this one (zero for a fresh slot), its state-write mask, and the checkpoint
    position (64 or 0) and slot (or 0) that this token's completed chunk publishes. The mask
    and positions feed only the chunk replay's paged forward and are None unless
    `chunk_replay`. Without checkpoints the slot vector, and in chunk replay the position
    vector, are empty."""
    num_active = q.shape[0]
    validate_state_indices(state_indices, num_active, q.device)
    validate_has_initial_state(has_initial_state, num_active, q.device)
    checkpoints = state_checkpoints_from_op_args(checkpoint_states, checkpoint_positions, checkpoint_slots)
    if checkpoints is not None:
        validate_state_checkpoints_metadata(
            checkpoints,
            num_sequences=num_active,
            state_shape=state_cache.shape[1:],
            device=q.device,
        )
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
            ("checkpoint_positions", checkpoint_positions),
            ("checkpoint_slots", checkpoint_slots),
        ),
    )
    active_counts = replay_count.new_empty((num_active,))
    write_state = torch.empty((num_active,), dtype=torch.bool, device=q.device) if chunk_replay else None
    paged_checkpoint_positions = None
    if chunk_replay:
        paged_checkpoint_positions = (
            q.new_empty((0,), dtype=torch.int32)
            if checkpoint_positions is None
            else torch.empty_like(checkpoint_positions)
        )
    paged_checkpoint_slots = (
        q.new_empty((0,), dtype=torch.int32) if checkpoint_slots is None else torch.empty_like(checkpoint_slots)
    )
    count_block = 128
    launch_addressed(
        _prepare_decode_counts_kernel[(triton.cdiv(num_active, count_block),)],
        replay_count,
        state_indices,
        has_initial_state if has_initial_state is not None else state_indices,
        active_counts,
        write_state,
        checkpoint_positions,
        checkpoint_slots,
        paged_checkpoint_positions,
        paged_checkpoint_slots,
        count_stride_s=replay_count.stride(0),
        num_active=num_active,
        chunk_size=_CHUNK_SIZE,
        use_has_initial_state=has_initial_state is not None,
        BLOCK=count_block,
    )
    return active_counts, write_state, paged_checkpoint_positions, paged_checkpoint_slots


def commit_paged_chunk_replay(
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
    """Commit completed boundaries, their optional checkpoints, and active replay counts."""
    checkpoints = state_checkpoints_from_op_args(checkpoint_states, checkpoint_positions, checkpoint_slots)
    if checkpoints is not None:
        validate_state_checkpoints_metadata(
            checkpoints,
            num_sequences=final_state.shape[0],
            state_shape=final_state.shape[1:],
            device=final_state.device,
        )
    num_active = final_state.shape[0]
    state_size = final_state.shape[1] * final_state.shape[2] * final_state.shape[3]
    num_elements = num_active * state_size
    block = 256
    launch_addressed(
        _commit_state_kernel[(triton.cdiv(num_elements, block),)],
        final_state,
        state_indices,
        has_initial_state if has_initial_state is not None else state_indices,
        active_counts,
        state_cache,
        replay_count,
        checkpoint_writes(checkpoints),
        final_stride_b=final_state.stride(0),
        state_stride_s=state_cache.stride(0),
        count_stride_s=replay_count.stride(0),
        state_size=state_size,
        chunk_size=_CHUNK_SIZE,
        num_elements=num_elements,
        use_has_initial_state=has_initial_state is not None,
        BLOCK=block,
    )


def prepare_paged_chunk_prefill(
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
    """Pack complete chunks and tails for graph-safe two-pass replay prefill."""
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
    num_sequences = state_indices.shape[0]
    prefix_checkpoint_positions = None
    if checkpoint_positions is not None:
        if (
            checkpoint_positions.shape != (num_sequences,)
            or checkpoint_positions.dtype != torch.int32
            or checkpoint_positions.device != q.device
            or not checkpoint_positions.is_contiguous()
        ):
            raise ValueError("checkpoint_positions must be contiguous int32 [N] on the input device")
        prefix_checkpoint_positions = torch.empty_like(checkpoint_positions)
    chunk_size = int(_CHUNK_SIZE)
    # Keep all work on grid X: CUDA grid Y is limited to 65,535. This aggregate
    # capacity also avoids repeating the total packed-token bound for every request.
    output_capacity = q.shape[0] * q.shape[1]
    max_pack_tokens = replay_pack_capacity(output_capacity, num_sequences)
    prefix_capacity = triton.cdiv(max_pack_tokens, chunk_size) * chunk_size
    # The pack kernels search the requests over a power-of-two capacity, so they compile
    # once per doubling of the request count instead of once per count.
    search_capacity = triton.next_power_of_2(max(1, num_sequences))
    tail_counts = replay_count.new_empty((num_sequences,))
    prefix_cu_seqlens = replay_count.new_empty((num_sequences + 1,))
    pack_cu_seqlens = replay_count.new_empty((search_capacity + 1,))
    output_route = q.new_zeros((output_capacity,), dtype=torch.int64)
    prefix_caches = tuple(
        cache.new_zeros((1, prefix_capacity, *cache.shape[2:]))
        for cache in (replay_q, replay_k, replay_v, replay_gate, replay_beta)
    )
    tail_caches = tuple(
        cache.new_zeros((num_sequences, chunk_size, *cache.shape[2:]))
        for cache in (replay_q, replay_k, replay_v, replay_gate, replay_beta)
    )
    # One single-CTA variant serves every request count up to the floor.
    plan_block = max(128, search_capacity)
    launch_addressed(
        _plan_prefill_kernel[(1,)],
        replay_count,
        state_indices,
        has_initial_state if has_initial_state is not None else state_indices,
        input_cu_seqlens,
        tail_counts,
        prefix_cu_seqlens,
        pack_cu_seqlens,
        checkpoint_positions,
        prefix_checkpoint_positions,
        count_stride_s=replay_count.stride(0),
        num_sequences=num_sequences,
        search_capacity=search_capacity,
        tokens=output_capacity,
        use_has_initial_state=has_initial_state is not None,
        BLOCK=plan_block,
        num_warps=min(8, max(1, plan_block // 32)),
    )

    is_packed = q.shape[0] == 1
    pack_block = 256
    for index, (source, replay_cache, prefix, tail) in enumerate(
        zip(
            (q, k, v, gate, beta),
            (replay_q, replay_k, replay_v, replay_gate, replay_beta),
            prefix_caches,
            tail_caches,
            strict=True,
        )
    ):
        num_heads = source.shape[2]
        head_dim = source.shape[3] if source.ndim == 4 else 1
        num_elements = max_pack_tokens * num_heads * head_dim
        # Source strides can scale with T (for example in token-innermost conv views), so
        # pass all four as runtime scalars and group them inside the kernel.
        source_strides = _token_strides(source)
        launch_addressed(
            _pack_prefill_kernel[(triton.cdiv(num_elements, pack_block),)],
            source,
            replay_cache,
            state_indices,
            input_cu_seqlens,
            prefix_cu_seqlens,
            pack_cu_seqlens,
            tail_counts,
            prefix,
            tail,
            output_route,
            source_batch_stride=0 if is_packed else source_strides[0],
            source_token_stride=source_strides[1],
            source_head_stride=source_strides[2],
            source_dim_stride=source_strides[3],
            replay_strides=_token_strides(replay_cache),
            prefix_strides=(0, *_token_strides(prefix)[1:]),
            tail_strides=_token_strides(tail),
            num_heads=num_heads,
            head_dim=head_dim,
            is_packed=is_packed,
            write_output_routes=index == 0,
            SEARCH_STEPS=search_capacity.bit_length() - 1,
            BLOCK=pack_block,
        )
    return (
        *prefix_caches,
        prefix_cu_seqlens,
        output_route,
        *tail_caches,
        tail_counts,
        prefix_checkpoint_positions,
    )


def gather_paged_chunk_state(
    state_cache: torch.Tensor,
    state_indices: torch.Tensor,
) -> torch.Tensor:
    """Gather post-prefix boundary states for the fixed tail pass."""
    active_state = state_cache.new_empty((state_indices.shape[0], *state_cache.shape[1:]), dtype=torch.float32)
    gather_paged_states(state_cache, state_indices, None, active_state)
    return active_state


def commit_paged_chunk_prefill(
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
    """Scatter new-token outputs and retain the final incomplete chunks."""
    output = output_template.new_zeros(output_template.shape)
    feature_size = output.shape[2] * output.shape[3]
    block = 256
    num_elements = output.shape[0] * output.shape[1] * feature_size
    launch_addressed(
        _scatter_output_kernel[(triton.cdiv(num_elements, block),)],
        prefix_output,
        tail_output,
        output_route,
        output,
        feature_size=feature_size,
        num_elements=num_elements,
        BLOCK=block,
    )

    num_sequences = state_indices.shape[0]
    for index, (tail, replay_cache) in enumerate(
        zip(
            (tail_q, tail_k, tail_v, tail_gate, tail_beta),
            (replay_q, replay_k, replay_v, replay_gate, replay_beta),
            strict=True,
        )
    ):
        num_heads = tail.shape[2]
        head_dim = tail.shape[3] if tail.ndim == 4 else 1
        num_elements = num_sequences * int(_CHUNK_SIZE) * num_heads * head_dim
        launch_addressed(
            _commit_tail_kernel[(triton.cdiv(num_elements, block),)],
            tail,
            tail_counts,
            state_indices,
            replay_cache,
            replay_count,
            tail_strides=_token_strides(tail),
            replay_strides=_token_strides(replay_cache),
            count_stride_s=replay_count.stride(0),
            num_heads=num_heads,
            head_dim=head_dim,
            write_count=index == 0,
            num_elements=num_elements,
            BLOCK=block,
        )
    return output


__all__ = [
    "commit_paged_chunk_prefill",
    "commit_paged_chunk_replay",
    "gather_paged_chunk_state",
    "prepare_decode_counts",
    "prepare_paged_chunk_prefill",
    "prepare_paged_chunk_replay",
]
