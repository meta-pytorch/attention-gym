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
from attn_gym.linear._delta_rule.paged_state import tensors_overlap, validate_has_initial_state, validate_state_indices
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
    if not _allocations_may_alias(
        (*(tensor for _, tensor in replay_tensors), state_cache), tuple(tensor for _, tensor in read_only_tensors)
    ):
        return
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


def _allocations_may_alias(written: tuple[torch.Tensor | None, ...], read: tuple[torch.Tensor | None, ...]) -> bool:
    """Whether a written tensor's storage allocation shares a byte with another tensor's on one device.

    One sort over the allocations settles every pairwise ``tensors_overlap`` check in the common
    case, where each buffer the call writes has its own allocation: tensors in disjoint
    allocations never overlap. Inputs may share one allocation with each other (a fused QKV
    projection) without leaving this path. A True result says nothing about the tensors
    themselves; run the exact checks.
    """
    spans = []
    for is_written, tensors in ((True, written), (False, read)):
        for tensor in tensors:
            if tensor is not None and tensor.numel():
                storage = tensor.untyped_storage()
                start = storage.data_ptr()
                spans.append((tensor.get_device(), start, start + storage.nbytes(), is_written))
    spans.sort()
    device = None
    for span_device, start, end, is_written in spans:
        if span_device != device:
            device, any_end, written_end = span_device, start, start
        # Sorted by start, a span intersects an earlier one exactly when it starts before that
        # span's end; track the furthest end of every span and of the written spans.
        if start < written_end or (is_written and start < any_end):
            return True
        any_end = max(any_end, end)
        if is_written:
            written_end = max(written_end, end)
    return False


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


@triton.jit
def _operand_offsets(block, BLOCK: tl.constexpr, USE_INT64_OFFSETS: tl.constexpr):
    """Return the element offsets of an operand's ``block``, widened before the block product."""
    if USE_INT64_OFFSETS:
        block = block.to(tl.int64)
    return block * BLOCK + tl.arange(0, BLOCK)


# Programs per grid row of an operand-range launch. Rows keep HIP's grid-X thread count below
# 2**32, which the summed ranges of all five operands can pass even when each operand's own
# launch did not; a launch rarely needs more than one row.
_OPERAND_GRID_X = 2**16


def _operand_grid(operand_elements: tuple[int, ...], block: int) -> tuple[int, int]:
    """Return the grid for ``_operand_block``: the operands' blocks in equal rows, so fewer than
    one block per row is left idle."""
    blocks = sum(triton.cdiv(elements, block) for elements in operand_elements)
    rows = max(1, triton.cdiv(blocks, _OPERAND_GRID_X))
    return triton.cdiv(blocks, rows), rows


@triton.jit
def _operand_block(operand_elements, BLOCK: tl.constexpr, USE_INT64_OFFSETS: tl.constexpr):
    """Return this program's operand and its block within that operand.

    The grid (``_operand_grid``) holds one block range per operand, in order, each as long as a
    separate launch over that operand's elements would be, so small operands such as beta add few
    blocks. Programs past the last range get no operand.
    """
    block = tl.program_id(1)
    if USE_INT64_OFFSETS:
        block = block.to(tl.int64)
    block = block * tl.num_programs(0) + tl.program_id(0)
    operand = tl.zeros_like(block)
    for index in tl.static_range(len(operand_elements)):
        past = (operand == index) & (block >= tl.cdiv(operand_elements[index], BLOCK))
        block = tl.where(past, block - tl.cdiv(operand_elements[index], BLOCK), block)
        operand = tl.where(past, operand + 1, operand)
    return operand, block


# The five replay operands, in ``ReplayState`` order; one launch serves all of them (see ``_operand_block``).
_OPERANDS = ("q", "k", "v", "gate", "beta")


@triton.jit
def _pack_operand(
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
    source_strides,
    replay_strides: tl.constexpr,
    prefix_strides: tl.constexpr,
    tail_strides: tl.constexpr,
    num_heads: tl.constexpr,
    head_dim: tl.constexpr,
    is_packed: tl.constexpr,
    write_output_routes: tl.constexpr,
    block,
    SEARCH_STEPS: tl.constexpr,
    USE_INT64_OFFSETS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offset = _operand_offsets(block, BLOCK, USE_INT64_OFFSETS)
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
                offset_strides(source_strides, USE_INT64_OFFSETS),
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


# Source strides can scale with T (for example in token-innermost conv views) and Triton
# specializes integers inside tuples even under do_not_specialize, so each operand's
# (batch, token, head, dim) strides are top-level runtime scalars, grouped inside the kernel.
@triton.jit(do_not_specialize=["max_pack_tokens", *(f"{operand}_{axis}" for operand in _OPERANDS for axis in "bthd")])
def _pack_prefill_kernel(
    sources,
    replay_caches,
    state_indices,
    input_cu_seqlens,
    prefix_cu_seqlens,
    pack_cu_seqlens,
    tail_counts,
    prefixes,
    tails,
    output_route,
    max_pack_tokens,
    q_b,
    q_t,
    q_h,
    q_d,
    k_b,
    k_t,
    k_h,
    k_d,
    v_b,
    v_t,
    v_h,
    v_d,
    gate_b,
    gate_t,
    gate_h,
    gate_d,
    beta_b,
    beta_t,
    beta_h,
    beta_d,
    replay_strides: tl.constexpr,
    prefix_strides: tl.constexpr,
    tail_strides: tl.constexpr,
    num_heads: tl.constexpr,
    head_dims: tl.constexpr,
    is_packed: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
    USE_INT64_OFFSETS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    source_strides = (
        (q_b, q_t, q_h, q_d),
        (k_b, k_t, k_h, k_d),
        (v_b, v_t, v_h, v_d),
        (gate_b, gate_t, gate_h, gate_d),
        (beta_b, beta_t, beta_h, beta_d),
    )
    pack_tokens = max_pack_tokens
    if USE_INT64_OFFSETS:
        pack_tokens = pack_tokens.to(tl.int64)
    operand, block = _operand_block(
        (
            pack_tokens * num_heads[0] * head_dims[0],
            pack_tokens * num_heads[1] * head_dims[1],
            pack_tokens * num_heads[2] * head_dims[2],
            pack_tokens * num_heads[3] * head_dims[3],
            pack_tokens * num_heads[4] * head_dims[4],
        ),
        BLOCK,
        USE_INT64_OFFSETS,
    )
    for index in tl.static_range(5):
        if operand == index:
            _pack_operand(
                sources[index],
                replay_caches[index],
                state_indices,
                input_cu_seqlens,
                prefix_cu_seqlens,
                pack_cu_seqlens,
                tail_counts,
                prefixes[index],
                tails[index],
                output_route,
                source_strides[index],
                replay_strides[index],
                prefix_strides[index],
                tail_strides[index],
                num_heads[index],
                head_dims[index],
                is_packed,
                index == 0,
                block,
                SEARCH_STEPS,
                USE_INT64_OFFSETS,
                BLOCK,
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
def _commit_tail_operand(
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
    block,
    USE_INT64_OFFSETS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offset = _operand_offsets(block, BLOCK, USE_INT64_OFFSETS)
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


@triton.jit
def _commit_tail_kernel(
    tails,
    tail_counts,
    state_indices,
    replay_caches,
    replay_count,
    tail_strides: tl.constexpr,
    replay_strides: tl.constexpr,
    count_stride_s: tl.constexpr,
    num_heads: tl.constexpr,
    head_dims: tl.constexpr,
    num_elements,
    USE_INT64_OFFSETS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Retain each operand's tail in the replay cache; operand 0 also writes the counts."""
    operand, block = _operand_block(num_elements, BLOCK, USE_INT64_OFFSETS)
    for index in tl.static_range(5):
        if operand == index:
            _commit_tail_operand(
                tails[index],
                tail_counts,
                state_indices,
                replay_caches[index],
                replay_count,
                tail_strides[index],
                replay_strides[index],
                count_stride_s,
                num_heads[index],
                head_dims[index],
                index == 0,
                num_elements[index],
                block,
                USE_INT64_OFFSETS,
                BLOCK,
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


@triton.jit
def _update_and_gather_operand(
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
    num_elements,
    block,
    USE_INT64_OFFSETS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offset = _operand_offsets(block, BLOCK, USE_INT64_OFFSETS)
    in_bounds = offset < num_elements
    feature = offset % feature_size
    remaining = offset // feature_size
    token = remaining % num_tokens
    active_index = remaining // num_tokens

    slot = tl.load(state_indices + active_index, mask=in_bounds, other=0).to(tl.int64)
    active = in_bounds & (slot > 0)
    count = tl.load(active_counts + active_index, mask=in_bounds, other=0)
    head = feature // head_dim
    dim = feature % head_dim
    cache_offset = ptr_offset((slot, token, head, dim), cache_strides)
    current_offset = ptr_offset((active_index, 0, head, dim), current_strides)
    active_offset = ptr_offset((active_index, token, head, dim), active_strides)
    cache_ptr = replay_cache + cache_offset
    is_current = active & (token == count)
    value = tl.load(cache_ptr, mask=active & (token < count), other=0.0)
    value = tl.where(
        is_current,
        tl.load(current + current_offset, mask=is_current, other=0.0),
        value,
    )
    tl.store(cache_ptr, value, mask=is_current)
    tl.store(active_cache + active_offset, value, mask=in_bounds)


@triton.jit
def _update_and_gather_kernel(
    replay_caches,
    currents,
    state_indices,
    active_counts,
    active_caches,
    cache_strides: tl.constexpr,
    current_strides: tl.constexpr,
    active_strides: tl.constexpr,
    head_dims: tl.constexpr,
    num_tokens: tl.constexpr,
    feature_sizes: tl.constexpr,
    num_elements,
    USE_INT64_OFFSETS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Append the current token to each operand's replay window and gather the windows."""
    operand, block = _operand_block(num_elements, BLOCK, USE_INT64_OFFSETS)
    for index in tl.static_range(5):
        if operand == index:
            _update_and_gather_operand(
                replay_caches[index],
                currents[index],
                state_indices,
                active_counts,
                active_caches[index],
                cache_strides[index],
                current_strides[index],
                active_strides[index],
                head_dims[index],
                num_tokens[index],
                feature_sizes[index],
                num_elements[index],
                block,
                USE_INT64_OFFSETS,
                BLOCK,
            )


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

    caches = (replay_q, replay_k, replay_v, replay_gate, replay_beta)
    currents = (q, k, v, gate, beta)
    feature_sizes = tuple(current.shape[2] * (current.shape[3] if current.ndim == 4 else 1) for current in currents)
    num_elements = tuple(
        num_active * cache.shape[1] * feature_size for cache, feature_size in zip(caches, feature_sizes, strict=True)
    )
    block = 256
    launch_addressed(
        _update_and_gather_kernel[_operand_grid(num_elements, block)],
        caches,
        currents,
        state_indices,
        active_counts,
        active_caches,
        cache_strides=tuple(_token_strides(cache) for cache in caches),
        current_strides=tuple(_token_strides(current) for current in currents),
        active_strides=tuple(_token_strides(active_cache) for active_cache in active_caches),
        head_dims=tuple(current.shape[-1] if current.ndim == 4 else 1 for current in currents),
        num_tokens=tuple(cache.shape[1] for cache in caches),
        feature_sizes=feature_sizes,
        num_elements=num_elements,
        BLOCK=block,
    )

    gather_paged_states(state_cache, state_indices, has_initial_state, active_state)
    return (*active_caches, active_state, active_counts)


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
    # One flat range over this aggregate capacity, not a grid axis per request: grid Y is limited
    # to 65,535, and the total packed-token bound is not repeated for every request.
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
    sources = (q, k, v, gate, beta)
    replay_caches = (replay_q, replay_k, replay_v, replay_gate, replay_beta)
    num_heads = tuple(source.shape[2] for source in sources)
    head_dims = tuple(source.shape[3] if source.ndim == 4 else 1 for source in sources)
    pack_block = 256
    # Source strides can scale with T, so they reach the kernel as runtime scalars.
    source_strides = [
        stride for source in sources for stride in (0 if is_packed else source.stride(0), *_token_strides(source)[1:])
    ]
    launch_addressed(
        _pack_prefill_kernel[
            _operand_grid(
                tuple(max_pack_tokens * heads * head_dim for heads, head_dim in zip(num_heads, head_dims, strict=True)),
                pack_block,
            )
        ],
        sources,
        replay_caches,
        state_indices,
        input_cu_seqlens,
        prefix_cu_seqlens,
        pack_cu_seqlens,
        tail_counts,
        prefix_caches,
        tail_caches,
        output_route,
        max_pack_tokens,
        *source_strides,
        replay_strides=tuple(_token_strides(replay_cache) for replay_cache in replay_caches),
        prefix_strides=tuple((0, *_token_strides(prefix)[1:]) for prefix in prefix_caches),
        tail_strides=tuple(_token_strides(tail) for tail in tail_caches),
        num_heads=num_heads,
        head_dims=head_dims,
        is_packed=is_packed,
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

    tails = (tail_q, tail_k, tail_v, tail_gate, tail_beta)
    replay_caches = (replay_q, replay_k, replay_v, replay_gate, replay_beta)
    num_heads = tuple(tail.shape[2] for tail in tails)
    head_dims = tuple(tail.shape[3] if tail.ndim == 4 else 1 for tail in tails)
    tail_elements = tuple(
        state_indices.shape[0] * int(_CHUNK_SIZE) * heads * head_dim
        for heads, head_dim in zip(num_heads, head_dims, strict=True)
    )
    launch_addressed(
        _commit_tail_kernel[_operand_grid(tail_elements, block)],
        tails,
        tail_counts,
        state_indices,
        replay_caches,
        replay_count,
        tail_strides=tuple(_token_strides(tail) for tail in tails),
        replay_strides=tuple(_token_strides(replay_cache) for replay_cache in replay_caches),
        count_stride_s=replay_count.stride(0),
        num_heads=num_heads,
        head_dims=head_dims,
        num_elements=tail_elements,
        BLOCK=block,
    )
    return output


__all__ = [
    "commit_paged_chunk_prefill",
    "commit_paged_chunk_replay",
    "gather_paged_chunk_state",
    "prepare_paged_chunk_prefill",
    "prepare_paged_chunk_replay",
]
