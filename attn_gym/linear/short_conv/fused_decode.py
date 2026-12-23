# Copyright (c) 2025 Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Portable Triton one-token decode of the short convolution.

Each program owns one sequence's slice of BLOCK_C channels: it reads the slot's W - 1 history
rows, convolves the new token, and writes the shifted history back. No other program touches that
slice, and the launcher rejects a pool sharing storage with a read-only input. The tap sum and
launch options are those of :mod:`attn_gym.linear.short_conv.fused`, so consecutive steps continue
a sequence with the bits of one pass (NOTE [Triton short-convolution order]).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from attn_gym._backends.triton.utils import launch_addressed, offset_strides, ptr_offset
from attn_gym.linear.short_conv.fused import (
    LAUNCH_OPTIONS,
    activate,
    check_grid,
    convolve,
    layout_strides,
    program_tile,
    strided_layout,
)
from attn_gym.linear.short_conv.validation import validate_decode_inputs, validate_triton_activation
from attn_gym.utils import cdiv, next_power_of_2


# The sequence count reaches the kernel only through the grid. The x and pool strides are fixed by
# the model and keep Triton's divisibility specialization (one, a multiple of 16, or neither):
# vectorized row accesses were 12% faster at 256 sequences on GB300. NOTE [Triton short-convolution
# specialization] explains the weight strides. The output is the launcher's contiguous allocation.
@triton.jit
def short_conv_decode_kernel(
    x,
    weight,
    output,
    state,
    state_indices,
    has_initial_state,
    x_strides,
    weight_strides,
    state_strides,
    C: tl.constexpr,
    W: tl.constexpr,
    BLOCK_C: tl.constexpr,
    SILU: tl.constexpr,
    USE_INT64_OFFSETS: tl.constexpr,
):
    sequence, _, channels = program_tile(1, C, BLOCK_C, USE_INT64_OFFSETS)
    in_bounds = channels < C
    output_strides = offset_strides((C, 1), USE_INT64_OFFSETS)
    output_offsets = ptr_offset((sequence, channels), output_strides)

    slot = sequence
    if state_indices is not None:
        slot = tl.load(state_indices + sequence)
        if USE_INT64_OFFSETS:
            slot = slot.to(tl.int64)
        if slot <= 0:
            # A null route writes zeros and leaves the pool untouched.
            tl.store(output + output_offsets, tl.zeros((BLOCK_C,), output.dtype.element_ty), mask=in_bounds)
            return
    read_history = in_bounds
    if has_initial_state is not None:
        # A fresh slot starts from zeros without reading its possibly uninitialized bytes.
        read_history = in_bounds & tl.load(has_initial_state + sequence)

    x_strides = offset_strides(x_strides, USE_INT64_OFFSETS)
    state_strides = offset_strides(state_strides, USE_INT64_OFFSETS)
    newest = tl.load(x + ptr_offset((sequence, channels), x_strides), mask=in_bounds)
    # The FP32 window is the history, oldest first, then the new token.
    history = ()
    window = ()
    for row in tl.static_range(W - 1):
        stored = tl.load(state + ptr_offset((slot, row, channels), state_strides), mask=read_history, other=0.0)
        history += (stored,)
        window += (stored.to(tl.float32),)
    window += (newest.to(tl.float32),)
    weight_strides = layout_strides(weight_strides, (W, 1), USE_INT64_OFFSETS)
    taps = ()
    for tap in tl.static_range(W):
        taps += (tl.load(weight + ptr_offset((channels, tap), weight_strides), mask=in_bounds).to(tl.float32),)
    result = activate(convolve(window, taps, 0, W), SILU)
    tl.store(output + output_offsets, result.to(output.dtype.element_ty), mask=in_bounds)
    for row in tl.static_range(W - 2):
        tl.store(state + ptr_offset((slot, row, channels), state_strides), history[row + 1], mask=in_bounds)
    tl.store(state + ptr_offset((slot, W - 2, channels), state_strides), newest, mask=in_bounds)


def triton_short_conv_decode_cuda(
    x: torch.Tensor,
    weight: torch.Tensor,
    state: torch.Tensor,
    state_indices: torch.Tensor | None,
    has_initial_state: torch.Tensor | None,
    *,
    activation: str | None = None,
) -> torch.Tensor:
    validate_decode_inputs(x, weight, state, state_indices, has_initial_state, reject_aliasing=True)
    validate_triton_activation(activation)
    sequences, channels = x.shape
    # Two channels per thread; decode is never tuned. On GB300 (BF16, W=4, C in {8192, 12288},
    # CUDA-graph replay) 256 channels on four warps were fastest or within 4% of the fastest of
    # 128-2048 channels on one to eight warps, for 1 to 256 sequences.
    block_c = min(256, next_power_of_2(channels))
    num_warps = max(1, block_c // 64)
    grid = (sequences * cdiv(channels, block_c),)
    check_grid("causal_conv1d_decode", x.device, grid, num_warps)
    output = x.new_empty(x.shape)
    launch_addressed(
        short_conv_decode_kernel[grid],
        x,
        weight,
        output,
        state,
        state_indices,
        has_initial_state,
        x.stride(),
        strided_layout(weight),
        state.stride(),
        C=channels,
        W=weight.shape[1],
        BLOCK_C=block_c,
        SILU=activation == "silu",
        num_warps=num_warps,
        **LAUNCH_OPTIONS,
    )
    return output
