# Copyright (c) 2025 Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Portable Triton paged short-convolution prefill.

The kernels share the tap sum and launch options of :mod:`attn_gym.linear.short_conv.fused`, so a
sequence split across the operations gives the bits of one pass (NOTE [Triton short-convolution
order]). Prefill advances the history pool in place, so it is never tuned.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from attn_gym._backends.triton.utils import _document_ids, ceil_div, launch_addressed, offset_strides, ptr_offset
from attn_gym.linear.short_conv.fused import (
    LAUNCH_OPTIONS,
    activate,
    batch_rows,
    check_grid,
    coefficients,
    convolve,
    launch_specialization,
    layout_strides,
    padded_rows_need_int64,
    strided_layout,
)
from attn_gym.linear.short_conv.validation import validate_paged_inputs, validate_triton_activation
from attn_gym.utils import cdiv, next_power_of_2

# NOTE [Paged prefill history ownership]
# Output rows near a sequence start read the slot's old history, and the slot then receives the
# sequence's last W - 1 inputs. Two launches on one stream order the two: the output kernel only
# reads history, then the history kernel gives each (sequence, channel block) one program that reads
# its slot's old rows and its inputs and overwrites those rows. Positive slot indices are unique and
# channel blocks own disjoint channels, so no two programs touch the same elements, and a barrier
# puts every thread's read before any write. The launcher rejects a pool aliasing a read-only
# operand. Stream order keeps this correct under CUDA Graph capture.


# The kernels take the x and pool strides as found: the x batch stride, which scales with T, at
# runtime, the others as tuples that keep Triton's divisibility specialization. NOTE [Triton
# short-convolution specialization] explains BATCH_ALIGNED and the weight strides. The output is the
# launcher's contiguous allocation; taking its strides made BF16 prefill on GB300 2% slower, dense
# or packed.
@triton.jit(do_not_specialize=["tokens", "num_sequences", "x_batch_stride"])
def short_conv_paged_output_kernel(
    x,
    weight,
    output,
    cu_seqlens,
    state,
    state_indices,
    has_initial_state,
    tokens,
    num_sequences,
    x_batch_stride,
    x_strides,
    weight_strides,
    state_strides,
    C: tl.constexpr,
    W: tl.constexpr,
    SILU: tl.constexpr,
    BATCH_ALIGNED: tl.constexpr,
    USE_INT64_OFFSETS: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Write one (time tile, channel block) of output, reading but never writing history."""
    tile = tl.program_id(0)
    channel_block = tl.program_id(1)
    if USE_INT64_OFFSETS:
        tile = tile.to(tl.int64)
        # The weight address multiplies channels by the weight's channel stride.
        channel_block = channel_block.to(tl.int64)
    channels = channel_block * BLOCK_C + tl.arange(0, BLOCK_C)
    channel_mask = channels < C
    if cu_seqlens is not None:
        batch = 0
        time = tile * BLOCK_T + tl.arange(0, BLOCK_T)
        # num_sequences for rows past the active endpoint.
        sequence = _document_ids(cu_seqlens, time, num_sequences, USE_INT64_OFFSETS)
        valid = time < tokens
        routed = sequence < num_sequences
        start = tl.load(cu_seqlens + sequence, routed, 0)
        slot = tl.load(state_indices + sequence, routed, 0)
        resumed = routed
        if has_initial_state is not None:
            resumed = tl.load(has_initial_state + sequence, routed, False)
    else:
        tiles_per_sequence = ceil_div(tokens, BLOCK_T)
        batch = tile // tiles_per_sequence
        time = (tile % tiles_per_sequence) * BLOCK_T + tl.arange(0, BLOCK_T)
        valid = time < tokens
        start = 0
        slot = tl.load(state_indices + batch) + tl.zeros(time.shape, tl.int32)
        routed = valid
        resumed = True
        if has_initial_state is not None:
            resumed = tl.load(has_initial_state + batch)
    live = routed & (slot > 0)
    resumed = live & resumed
    offset = time - start

    (x_batch_stride,) = offset_strides((x_batch_stride,), USE_INT64_OFFSETS)
    x_strides = offset_strides(x_strides, USE_INT64_OFFSETS)
    state_strides = offset_strides(state_strides, USE_INT64_OFFSETS)
    x_rows, _ = batch_rows(x, batch, x_batch_stride, x_strides[0], BATCH_ALIGNED)
    load_mask = live[:, None] & channel_mask[None, :]
    # The window tiles, oldest first: tile W - 1 - age holds the input age rows back, resolved to
    # input, history, or zero.
    tiles = ()
    for age in tl.static_range(W):
        in_input = offset >= age
        value = tl.load(
            x_rows + ptr_offset(((time - age)[:, None], channels[None, :]), x_strides),
            load_mask & in_input[:, None],
            0.0,
        ).to(tl.float32)
        if age > 0:
            # History row W - 1 + offset - age holds the input age positions back.
            in_history = (~in_input)[:, None]
            stored = tl.load(
                state + ptr_offset((slot[:, None], (W - 1 + offset - age)[:, None], channels[None, :]), state_strides),
                (load_mask & resumed[:, None]) & in_history,
                0.0,
            )
            value = tl.where(in_history, stored.to(tl.float32), value)
        tiles = (value,) + tiles
    taps = coefficients(weight, layout_strides(weight_strides, (W, 1), USE_INT64_OFFSETS), channels, C, W)
    result = activate(convolve(tiles, taps, 0, W), SILU)
    # Null routes and packed rows past the endpoint write zeros.
    result = tl.where(live[:, None], result, 0.0)
    output_strides = offset_strides((C, 1), USE_INT64_OFFSETS)
    tl.store(
        output + ptr_offset(((batch * tokens + time)[:, None], channels[None, :]), output_strides),
        result.to(output.dtype.element_ty),
        valid[:, None] & channel_mask[None, :],
    )


@triton.jit(do_not_specialize=["tokens", "x_batch_stride"])
def short_conv_paged_history_kernel(
    x,
    cu_seqlens,
    state,
    state_indices,
    has_initial_state,
    tokens,
    x_batch_stride,
    x_strides,
    state_strides,
    C: tl.constexpr,
    W: tl.constexpr,
    USE_INT64_OFFSETS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Advance one (sequence, channel block) of a slot to the sequence's last W - 1 inputs.

    Rows a sequence shorter than W - 1 cannot fill shift in from the old history, or from zeros
    when the sequence starts fresh.
    """
    # Convert before concatenating: Triton 3.7's tuple + unwraps a specialized stride of 1 to a bare int,
    # which cannot be passed to a jitted helper.
    x_strides = offset_strides((x_batch_stride,), USE_INT64_OFFSETS) + offset_strides(x_strides, USE_INT64_OFFSETS)
    state_strides = offset_strides(state_strides, USE_INT64_OFFSETS)
    sequence = tl.program_id(0)
    slot = tl.load(state_indices + sequence)
    if slot > 0:
        if cu_seqlens is not None:
            batch = 0
            start = tl.load(cu_seqlens + sequence)
            end = tl.load(cu_seqlens + sequence + 1)
        else:
            batch = sequence
            start = 0
            end = tokens
        resumed = True
        if has_initial_state is not None:
            resumed = tl.load(has_initial_state + sequence)
        channels = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
        rows = tl.arange(0, BLOCK_H)
        mask = (rows < W - 1)[:, None] & (channels < C)[None, :]
        position = end - (W - 1) + rows
        in_input = (position >= start)[:, None]
        history = state + ptr_offset((slot, rows[:, None], channels[None, :]), state_strides)
        inputs = tl.load(x + ptr_offset((batch, position[:, None], channels[None, :]), x_strides), mask & in_input)
        # The sequence holds end - start rows, so history row end - start + r becomes row r.
        shifted = tl.load(
            state + ptr_offset((slot, (end - start + rows)[:, None], channels[None, :]), state_strides),
            mask & ~in_input & resumed,
            0.0,
        )
        updated = tl.where(in_input, inputs, shifted)
        # Other threads may still be reading the rows this program overwrites.
        tl.debug_barrier()
        tl.store(history, updated, mask)


def triton_short_conv_paged_fwd_cuda(
    x: torch.Tensor,
    weight: torch.Tensor,
    state: torch.Tensor,
    state_indices: torch.Tensor,
    has_initial_state: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    *,
    activation: str | None = None,
) -> torch.Tensor:
    """Write the paged prefill output, then advance the selected slots in place.

    Two launches on the current stream; see NOTE [Paged prefill history ownership].
    """
    validate_paged_inputs(x, weight, state, state_indices, has_initial_state, cu_seqlens, reject_aliasing=True)
    validate_triton_activation(activation)
    batches, tokens, channels = x.shape
    width = weight.shape[1]
    # Fixed tiles: prefill is never tuned.
    block_t, block_c, num_warps, history_warps = 32, min(128, next_power_of_2(channels)), 4, 4
    channel_blocks = cdiv(channels, block_c)
    # Grid axis 1 holds the channel blocks of both launches.
    output_grid = (batches * cdiv(tokens, block_t), channel_blocks)
    history_grid = (state_indices.shape[0], channel_blocks)
    for grid, warps in ((output_grid, num_warps), (history_grid, history_warps)):
        check_grid("paged_causal_conv1d", x.device, grid, warps)
    output = x.new_empty(x.shape)
    # A batch of one (packed x included) never steps the batch axis; a zero stride keeps it uniform.
    x_batch_stride = x.stride(0) if batches > 1 else 0
    launch_addressed(
        short_conv_paged_output_kernel[output_grid],
        x,
        weight,
        output,
        cu_seqlens,
        state,
        state_indices,
        has_initial_state,
        tokens,
        state_indices.shape[0],
        x_batch_stride,
        x.stride()[1:],
        strided_layout(weight),
        state.stride(),
        # The last time tile reaches block_t - 1 rows past the input.
        int64_offsets=padded_rows_need_int64(x, block_t),
        **launch_specialization(x, weight, activation),
        BLOCK_T=block_t,
        BLOCK_C=block_c,
        num_warps=num_warps,
        **LAUNCH_OPTIONS,
    )
    launch_addressed(
        short_conv_paged_history_kernel[history_grid],
        x,
        cu_seqlens,
        state,
        state_indices,
        has_initial_state,
        tokens,
        x_batch_stride,
        x.stride()[1:],
        state.stride(),
        C=channels,
        W=width,
        BLOCK_H=next_power_of_2(width - 1),
        BLOCK_C=block_c,
        num_warps=history_warps,
        **LAUNCH_OPTIONS,
    )
    return output
