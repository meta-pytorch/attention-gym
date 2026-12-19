# Copyright (c) 2025 Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Portable Triton causal depthwise convolution with a first-order backward.

The kernels use only portable ``tl`` operations, so one source compiles for NVIDIA and ROCm.

NOTE [Triton short-convolution order]: every output row sums its ``W`` taps in FP32 from the
newest input back, whether a tap reads the input, the initial history, or zero, and applies the
activation to the FP32 sum, as :mod:`attn_gym.linear.short_conv.reference` does. Kernels launch
without FMA contraction, so outputs without an activation equal the eager reference bitwise; SiLU
outputs are within ``2 * eps * max(1, |y|)`` in FP32. The order does not depend on the tile, so a
sequence split across calls reproduces one pass and an all-zero history equals none.

The backward keeps intermediates in FP32 and rounds once, at each gradient's store. Input-gradient
elements are independent fixed-order sums; each channel's weight gradient sums its rows in order
within fixed ``WEIGHT_GRAD_CHUNK``-row chunks, then reduces the FP32 chunk partials with one
fixed-shape sum. Tuning therefore never changes bits, but the weight gradient's bits depend on how
sequences are batched (dense or packed, ``B``, ``T``).
"""

from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl

from attn_gym._backends.triton.tune import TritonTuner
from attn_gym._backends.triton.utils import (
    _document_ids,
    ceil_div,
    grid_limit_violation,
    launch_addressed,
    offset_strides,
    ptr_offset,
)
from attn_gym.linear.short_conv.validation import validate_inputs, validate_triton_activation

# Rows per weight-gradient partial. Fixed, not tuned: it sets where the FP32 reduction splits.
WEIGHT_GRAD_CHUNK = 64

# Without contraction, a tap's product rounds before its sum, as in the reference.
LAUNCH_OPTIONS = {"enable_fp_fusion": False}


@triton.jit
def activate(z, SILU: tl.constexpr):
    if SILU:
        return z * tl.sigmoid(z)
    return z


@triton.jit
def program_tile(row_blocks, C: tl.constexpr, BLOCK_C: tl.constexpr, USE_INT64_OFFSETS: tl.constexpr):
    """Split the program id, channel block fastest, into ``(batch, row block, channels)``."""
    program = tl.program_id(0)
    if USE_INT64_OFFSETS:
        program = program.to(tl.int64)
    channel_blocks: tl.constexpr = ceil_div(C, BLOCK_C)
    channels = (program % channel_blocks) * BLOCK_C + tl.arange(0, BLOCK_C)
    row_block = program // channel_blocks
    return row_block // row_blocks, row_block % row_blocks, channels


@triton.jit
def batch_rows(base, batch, batch_stride, token_stride, BATCH_ALIGNED: tl.constexpr):
    """Return ``(batch base pointer, token stride)`` of a ``[B, T, C]`` operand.

    NOTE [Triton short-convolution specialization] explains ``BATCH_ALIGNED``.
    """
    offset = batch * batch_stride
    if BATCH_ALIGNED:
        offset = tl.multiple_of(offset, 16)
    return base + offset, token_stride


@triton.jit
def layout_strides(strides, compact, USE_INT64_OFFSETS: tl.constexpr):
    """Type an operand's runtime ``strides``, or its ``compact`` ones when the launcher passed None.

    NOTE [Triton short-convolution specialization] explains why a contiguous operand passes None.
    """
    if strides is None:
        strides = compact
    return offset_strides(strides, USE_INT64_OFFSETS)


@triton.jit
def row_spans(cu_seqlens, batch, rows, tokens, num_sequences, USE_INT64_OFFSETS: tl.constexpr):
    """Return each row's ``(sequence, first row, length)``.

    Packed rows past ``cu_seqlens[-1]`` belong to no sequence and get length zero, so every read
    and gradient term for them is masked off.
    """
    zero = tl.zeros(rows.shape, tl.int32)
    if cu_seqlens is not None:
        sequence = _document_ids(cu_seqlens, rows, num_sequences, USE_INT64_OFFSETS)
        live = sequence < num_sequences
        start = tl.load(cu_seqlens + sequence, mask=live, other=0)
        length = tl.load(cu_seqlens + sequence + 1, mask=live, other=0) - start
    else:
        sequence, start, length = zero + batch, zero, zero + tokens
    return sequence, start, length


@triton.jit
def load_tap(inputs, span, position, channels, C: tl.constexpr, W: tl.constexpr):
    """Load the FP32 window value at each row's ``position``: input, history, or zero."""
    x, x_token_stride, _, state, state_strides = inputs
    sequence, start, length = span
    channel_mask = channels[None, :] < C
    in_input = (position >= 0) & (position < length)
    value = tl.load(
        x + ptr_offset(((start + position)[:, None], channels[None, :]), (x_token_stride, 1)),
        mask=in_input[:, None] & channel_mask,
        other=0.0,
    ).to(tl.float32)
    if state is not None:
        # Only a sequence with rows reads history; rows outside every sequence have length zero.
        in_history = (position < 0) & (position >= 1 - W) & (length > 0)
        history = ptr_offset((sequence[:, None], (position + (W - 1))[:, None], channels[None, :]), state_strides)
        stored = tl.load(state + history, mask=in_history[:, None] & channel_mask, other=0.0).to(tl.float32)
        # Select rather than add, so a -0.0 history value keeps its sign as in the reference.
        value = tl.where(in_history[:, None], stored, value)
    return value


@triton.jit
def window(inputs, span, position, channels, LEADS: tl.constexpr, C: tl.constexpr, W: tl.constexpr):
    """Window tiles at offsets ``1 - W`` through ``LEADS - 1`` from ``position``, in order."""
    tiles = ()
    for index in tl.static_range(W - 1 + LEADS):
        tiles = tiles + (load_tap(inputs, span, position + (index - (W - 1)), channels, C, W),)
    return tiles


@triton.jit
def coefficients(weight, weight_strides, channels, C: tl.constexpr, W: tl.constexpr):
    """Load the FP32 taps of ``channels`` once, as a tuple of ``W`` rows ``[1, BLOCK_C]``."""
    taps = ()
    for tap in tl.static_range(W):
        tap_weights = tl.load(weight + ptr_offset((channels, tap), weight_strides), mask=channels < C, other=0.0)
        taps = taps + (tap_weights.to(tl.float32)[None, :],)
    return taps


@triton.jit
def convolve(tiles, taps, lead: tl.constexpr, W: tl.constexpr):
    """FP32 preactivation of the window ``tiles[lead:lead + W]`` (oldest first), newest tap first.

    ``taps[k]`` multiplies ``tiles[lead + k]``. Every Triton short-convolution kernel sums through
    this function (NOTE [Triton short-convolution order]).
    """
    newest: tl.constexpr = lead + W - 1
    accumulator = tiles[newest] * taps[W - 1]
    for age in tl.static_range(1, W):
        accumulator = accumulator + tiles[newest - age] * taps[W - 1 - age]
    return accumulator


@triton.jit
def output_gradient(
    tiles,
    inputs,
    grads,
    span,
    position,
    channels,
    lead: tl.constexpr,
    SILU: tl.constexpr,
    C: tl.constexpr,
    W: tl.constexpr,
):
    """FP32 preactivation cotangent at ``position + lead``; zero outside the row's sequence.

    Dropping cotangents there also drops packed padding. The zero is selected after the activation
    derivative: a row outside the sequence may recompute a preactivation whose derivative is NaN.
    """
    grad_output, grad_token_stride = grads
    _, start, length = span
    target = position + lead
    live = (target >= 0) & (target < length)
    gradient = tl.load(
        grad_output + ptr_offset(((start + target)[:, None], channels[None, :]), (grad_token_stride, 1)),
        mask=live[:, None] & (channels[None, :] < C),
        other=0.0,
    ).to(tl.float32)
    if SILU:
        z = convolve(tiles, inputs[2], lead, W)
        gate = tl.sigmoid(z)
        gradient = tl.where(live[:, None], gradient * (gate * (1.0 + z * (1.0 - gate))), 0.0)
    return gradient


@triton.jit
def input_gradient_rows(
    inputs,
    grads,
    span,
    position,
    channels,
    SILU: tl.constexpr,
    C: tl.constexpr,
    W: tl.constexpr,
):
    """Return the input gradient at each row's ``position``, recomputing later cotangents.

    A negative position is a history row, whose input gradient is the history gradient. Terms are
    added in the backward kernel's order and, as there, a row outside the sequence adds nothing:
    selecting after the product keeps its zero cotangent times an infinite tap out. The rows in the
    sequence are consecutive, so the first of them starts the sum.
    """
    tiles = window(inputs, span, position, channels, W, C, W)
    gradient = tl.zeros(tiles[0].shape, tl.float32)
    for lead in tl.static_range(W):
        target = position + lead
        cotangent = output_gradient(tiles, inputs, grads, span, position, channels, lead, SILU, C, W)
        term = cotangent * inputs[2][W - 1 - lead]
        if lead > 0:
            term = tl.where((target > 0)[:, None], gradient + term, term)
        gradient = tl.where(((target >= 0) & (target < span[2]))[:, None], term, gradient)
    return gradient


@triton.jit(do_not_specialize=["tokens", "num_sequences", "x_batch_stride"])
def short_conv_fwd_kernel(
    x,
    weight,
    state,
    cu_seqlens,
    output,
    tokens,
    num_sequences,
    x_batch_stride,
    x_token_stride,
    weight_strides,
    state_strides,
    C: tl.constexpr,
    W: tl.constexpr,
    SILU: tl.constexpr,
    BATCH_ALIGNED: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
    USE_INT64_OFFSETS: tl.constexpr,
):
    x_strides = offset_strides((x_batch_stride, x_token_stride), USE_INT64_OFFSETS)
    batch, block, channels = program_tile(ceil_div(tokens, BLOCK_T), C, BLOCK_C, USE_INT64_OFFSETS)
    x_rows, x_token_stride = batch_rows(x, batch, x_strides[0], x_strides[1], BATCH_ALIGNED)
    inputs = (
        x_rows,
        x_token_stride,
        coefficients(weight, layout_strides(weight_strides, (W, 1), USE_INT64_OFFSETS), channels, C, W),
        state,
        layout_strides(state_strides, ((W - 1) * C, C, 1), USE_INT64_OFFSETS),
    )
    rows = block * BLOCK_T + tl.arange(0, BLOCK_T)
    span = row_spans(cu_seqlens, batch, rows, tokens, num_sequences, USE_INT64_OFFSETS)
    position = rows - span[1]
    tiles = window(inputs, span, position, channels, 1, C, W)
    result = activate(convolve(tiles, inputs[2], 0, W), SILU)
    # Packed rows past the active end hold zeros, never values convolved across sequences.
    result = tl.where((position < span[2])[:, None], result, 0.0)
    (row_stride,) = offset_strides((C,), USE_INT64_OFFSETS)
    tl.store(
        output + ptr_offset(((batch * tokens + rows)[:, None], channels[None, :]), (row_stride, 1)),
        result.to(output.dtype.element_ty),
        mask=(rows < tokens)[:, None] & (channels[None, :] < C),
    )


@triton.jit(do_not_specialize=["tokens", "num_sequences", "x_batch_stride", "grad_batch_stride"])
def short_conv_bwd_kernel(
    x,
    weight,
    state,
    cu_seqlens,
    grad_output,
    grad_input,
    weight_partials,
    tokens,
    num_sequences,
    x_batch_stride,
    x_token_stride,
    grad_batch_stride,
    grad_token_stride,
    weight_strides,
    state_strides,
    C: tl.constexpr,
    W: tl.constexpr,
    SILU: tl.constexpr,
    BATCH_ALIGNED: tl.constexpr,
    CHUNK: tl.constexpr,
    BLOCK_C: tl.constexpr,
    USE_INT64_OFFSETS: tl.constexpr,
):
    """Write one chunk's input gradient and its FP32 weight-gradient partial.

    Each program walks its ``CHUNK`` rows in order, so every channel's partial sums its rows
    sequentially whatever the tuned channel tile or warp count. The last ``W - 1`` input
    gradients also need the next chunk's first cotangents, which the program recomputes.
    """
    x_strides = offset_strides((x_batch_stride, x_token_stride), USE_INT64_OFFSETS)
    grad_strides = offset_strides((grad_batch_stride, grad_token_stride), USE_INT64_OFFSETS)
    (row_stride,) = offset_strides((C,), USE_INT64_OFFSETS)
    chunks = ceil_div(tokens, CHUNK)
    batch, chunk, channels = program_tile(chunks, C, BLOCK_C, USE_INT64_OFFSETS)
    x_rows, x_token_stride = batch_rows(x, batch, x_strides[0], x_strides[1], BATCH_ALIGNED)
    taps = coefficients(weight, layout_strides(weight_strides, (W, 1), USE_INT64_OFFSETS), channels, C, W)
    state_strides = layout_strides(state_strides, ((W - 1) * C, C, 1), USE_INT64_OFFSETS)
    inputs = (x_rows, x_token_stride, taps, state, state_strides)
    grads = batch_rows(grad_output, batch, grad_strides[0], grad_strides[1], BATCH_ALIGNED)
    zero = tl.zeros((1, BLOCK_C), tl.float32)
    # The input-gradient sums of the W - 1 previous rows.
    pending = ()
    for _ in tl.static_range(W - 1):
        pending = pending + (zero,)
    weight_grads = ()
    for _ in tl.static_range(W):
        weight_grads = weight_grads + (zero,)
    first = chunk * CHUNK
    if cu_seqlens is not None:
        # One search for the chunk's first row; the walk below advances the sequence row by row.
        sequence = _document_ids(cu_seqlens, first, num_sequences, USE_INT64_OFFSETS)
        live = sequence < num_sequences
        start = tl.load(cu_seqlens + sequence, mask=live, other=0)
        end = tl.load(cu_seqlens + sequence + 1, mask=live, other=0)
    else:
        sequence, start, end = batch, 0, tokens
    one = tl.zeros((1,), tl.int32)
    for row in tl.range(first, first + CHUNK + W - 1):
        if cu_seqlens is not None:
            # Rows past cu_seqlens[-1] end with sequence == num_sequences and an empty span.
            while (sequence < num_sequences) & (row >= end):
                sequence += 1
                live = sequence < num_sequences
                start = tl.load(cu_seqlens + sequence, mask=live, other=0)
                end = tl.load(cu_seqlens + sequence + 1, mask=live, other=0)
        rows = one + row
        # Dense rows past T get length zero, like packed padding.
        span = (one + sequence, one + start, one + tl.where(row < tokens, end - start, 0))
        position = rows - span[1]
        tiles = window(inputs, span, position, channels, 1, C, W)
        cotangent = output_gradient(tiles, inputs, grads, span, position, channels, 0, SILU, C, W)
        # A row outside every sequence (dense rows past T, packed padding) leaves every sum unchanged.
        # Selecting after the product and sum keeps ``0 * inf`` from live window values out of them and
        # keeps the sign of a zero sum independent of the padding that follows it.
        in_sequence = (position < span[2])[:, None]
        # The last W - 1 rows belong to the next chunk: they only complete this chunk's input gradients.
        if row < first + CHUNK:
            updated = ()
            for tap in tl.static_range(W):
                updated = updated + (
                    tl.where(in_sequence, weight_grads[tap] + cotangent * tiles[tap], weight_grads[tap]),
                )
            weight_grads = updated
        # Each row's input gradient starts with its own cotangent's term and adds later rows' terms in
        # row order while they stay in its sequence; the oldest is then complete and stored.
        line = ()
        for age in tl.static_range(W - 1, 0, -1):
            # The row ``age`` rows back belongs to this row's sequence only if ``position >= age``.
            term = pending[W - 1 - age] + cotangent * taps[W - 1 - age]
            line = line + (tl.where((position >= age)[:, None] & in_sequence, term, pending[W - 1 - age]),)
        line = line + (cotangent * taps[W - 1],)
        complete = rows - (W - 1)
        tl.store(
            grad_input + ptr_offset(((batch * tokens + complete)[:, None], channels[None, :]), (row_stride, 1)),
            line[0].to(grad_input.dtype.element_ty),
            mask=((complete >= first) & (complete < tokens))[:, None] & (channels[None, :] < C),
        )
        pending = line[1:]
    # Partials are [B, chunks, C, W].
    partial_strides = offset_strides((chunks, C * W), USE_INT64_OFFSETS)
    partials = weight_partials + ptr_offset(
        (batch * partial_strides[0] + chunk, channels[None, :]), (partial_strides[1], W)
    )
    for tap in tl.static_range(W):
        tl.store(partials + tap, weight_grads[tap], mask=channels[None, :] < C)


@triton.jit(do_not_specialize=["tokens", "x_batch_stride", "grad_batch_stride"])
def short_conv_state_grad_kernel(
    x,
    weight,
    state,
    cu_seqlens,
    grad_output,
    grad_state,
    tokens,
    x_batch_stride,
    x_token_stride,
    grad_batch_stride,
    grad_token_stride,
    weight_strides,
    state_strides,
    C: tl.constexpr,
    W: tl.constexpr,
    SILU: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_C: tl.constexpr,
    USE_INT64_OFFSETS: tl.constexpr,
):
    """Write each sequence's history gradient: the input gradient at positions ``1 - W`` to ``-1``."""
    x_strides = offset_strides((x_batch_stride, x_token_stride), USE_INT64_OFFSETS)
    grad_strides = offset_strides((grad_batch_stride, grad_token_stride), USE_INT64_OFFSETS)
    weight_strides = layout_strides(weight_strides, (W, 1), USE_INT64_OFFSETS)
    # The gradient is the launcher's contiguous allocation.
    grad_state_strides = offset_strides(((W - 1) * C, C, 1), USE_INT64_OFFSETS)
    state_strides = layout_strides(state_strides, grad_state_strides, USE_INT64_OFFSETS)
    sequence, _, channels = program_tile(1, C, BLOCK_C, USE_INT64_OFFSETS)
    history = tl.arange(0, BLOCK_H)
    zero = tl.zeros(history.shape, tl.int32)
    if cu_seqlens is not None:
        batch = 0
        start = zero + tl.load(cu_seqlens + sequence)
        span = (zero + sequence, start, zero + tl.load(cu_seqlens + sequence + 1) - start)
    else:
        batch = sequence
        span = (zero + sequence, zero, zero + tokens)
    x_rows, x_token_stride = batch_rows(x, batch, x_strides[0], x_strides[1], False)
    inputs = (x_rows, x_token_stride, coefficients(weight, weight_strides, channels, C, W), state, state_strides)
    grads = batch_rows(grad_output, batch, grad_strides[0], grad_strides[1], False)
    gradient = input_gradient_rows(inputs, grads, span, history - (W - 1), channels, SILU, C, W)
    tl.store(
        grad_state + ptr_offset((sequence, history[:, None], channels[None, :]), grad_state_strides),
        gradient.to(grad_state.dtype.element_ty),
        mask=(history < W - 1)[:, None] & (channels[None, :] < C),
    )


def check_grid(op_name: str, device: torch.device, grid: tuple[int, ...], num_warps: int) -> None:
    """Reject a launch past the grid limits of the device's target, from shape metadata alone."""
    if (violation := grid_limit_violation(grid, device, num_warps)) is not None:
        raise ValueError(f"{op_name}(backend='fused') needs {violation}; split the call")


def forward_programs(batch: int, tokens: int, channels: int, meta) -> tuple[int]:
    return (batch * triton.cdiv(tokens, meta["BLOCK_T"]) * triton.cdiv(channels, meta["BLOCK_C"]),)


def backward_programs(batch: int, tokens: int, channels: int, meta) -> tuple[int]:
    return (batch * triton.cdiv(tokens, WEIGHT_GRAD_CHUNK) * triton.cdiv(channels, meta["BLOCK_C"]),)


class Candidates(list):
    """Tuning candidates with their bounding launch: the smallest tiles on the most warps."""

    def __init__(self, configs: list[triton.Config]):
        super().__init__(configs)
        self.smallest = {name: min(config.kwargs[name] for config in configs) for name in configs[0].kwargs}
        self.most_warps = max(config.num_warps for config in configs)


def grid_violations(programs, configs: Candidates, x: torch.Tensor) -> list[str | None]:
    """Each candidate's first launch-limit violation over ``x``, or None where its grid fits.

    A grid shrinks as its tiles grow, so when the bounding launch fits, every candidate does and
    none is checked alone.
    """

    def violation(meta, num_warps: int) -> str | None:
        return grid_limit_violation(programs(*x.shape, meta), x.device, num_warps)

    if violation(configs.smallest, configs.most_warps) is None:
        return [None] * len(configs)
    return [violation(config.kwargs, config.num_warps) for config in configs]


def launchable_candidates(programs, configs: Candidates, x: torch.Tensor) -> list[triton.Config]:
    """Keep each candidate whose grid fits, preferring the channel tiles ``x`` needs (at least the
    narrowest) when any of them fits; raise ValueError if none does."""
    violations = grid_violations(programs, configs, x)
    if all(violations):
        raise ValueError(f"causal_conv1d(backend='fused') needs {violations[0]}; split the call")
    fitting = [config for config, violation in zip(configs, violations, strict=True) if violation is None]
    narrowest = min(config.kwargs["BLOCK_C"] for config in configs)
    width = max(triton.next_power_of_2(x.shape[2]), narrowest)
    return [config for config in fitting if config.kwargs["BLOCK_C"] <= width] or fitting


def candidate_tuner(kernel, programs, configs: Candidates) -> TritonTuner:
    """Tune ``kernel`` over its ``launchable_candidates``; the key records which candidates fit."""

    def key(args) -> tuple:
        x = args["x"]
        fits = tuple(violation is None for violation in grid_violations(programs, configs, x))
        # The winner moves with grid fill, so rows are bucketed by power of two.
        rows = min(triton.next_power_of_2(x.shape[0] * x.shape[1]), 1 << 20)
        presence = (args["cu_seqlens"] is not None, args["state"] is not None)
        return (x.dtype, args["C"], args["W"], args["SILU"], *presence, rows, fits)

    return TritonTuner(
        kernel, configs, key=key, prune=lambda _, args: launchable_candidates(programs, configs, args["x"])
    )


# Every candidate computes the same bits: tiles only regroup independent fixed-order sums.
FORWARD_CONFIGS = Candidates(
    [
        triton.Config({"BLOCK_T": 32, "BLOCK_C": 128}, num_warps=4),
        triton.Config({"BLOCK_T": 16, "BLOCK_C": 128}, num_warps=4),
        triton.Config({"BLOCK_T": 64, "BLOCK_C": 64}, num_warps=4),
        triton.Config({"BLOCK_T": 32, "BLOCK_C": 256}, num_warps=8),
        triton.Config({"BLOCK_T": 64, "BLOCK_C": 128}, num_warps=8),
        triton.Config({"BLOCK_T": 16, "BLOCK_C": 64}, num_warps=2),
        triton.Config({"BLOCK_T": 32, "BLOCK_C": 32}, num_warps=1),
    ]
)
forward_tuner = candidate_tuner(short_conv_fwd_kernel, forward_programs, FORWARD_CONFIGS)
# Rows the forward's last time tile reaches past the input: the widest candidate tile.
FORWARD_PADDING = max(config.kwargs["BLOCK_T"] for config in FORWARD_CONFIGS)

# The row chunk is fixed by the weight-gradient reduction; only channel tiles and warps are tuned.
# On GB300 (BF16, B=1, T=16384, C=12288, SiLU) the pinned first candidate was the fastest for 16 and
# 1024 packed sequences (0.599 and 0.608 ms; the next took 0.689 and 0.700 ms) and within 1% of the
# fastest for a dense batch (0.574 ms against 0.570 ms for 256 channels on one warp).
BACKWARD_CONFIGS = Candidates(
    [
        triton.Config({"BLOCK_C": 256}, num_warps=2),
        triton.Config({"BLOCK_C": 128}, num_warps=1),
        triton.Config({"BLOCK_C": 256}, num_warps=1),
        triton.Config({"BLOCK_C": 512}, num_warps=2),
        triton.Config({"BLOCK_C": 1024}, num_warps=4),
        triton.Config({"BLOCK_C": 64}, num_warps=1),
    ]
)
backward_tuner = candidate_tuner(short_conv_bwd_kernel, backward_programs, BACKWARD_CONFIGS)
# Warps of the history gradient's fixed launch, one program per sequence and channel block.
STATE_GRAD_WARPS = 4


def padded_rows_need_int64(x: torch.Tensor, padding: int) -> bool:
    """Whether a ``[B, T, C]`` row offset ``padding`` rows past the last row of ``x`` leaves int32.

    Kernels form the indices of rows past the end of the input (a partial last tile, and the
    backward's lookahead into the next chunk) before masking them, which no tensor extent shows.
    """
    batch, tokens, channels = x.shape
    return (batch * tokens + padding) * channels >= 2**31


def strided_layout(tensor: torch.Tensor | None) -> tuple[int, ...] | None:
    """The strides a kernel takes for ``tensor``: None when it is absent or contiguous."""
    return None if tensor is None or tensor.is_contiguous() else tensor.stride()


def sequence_count(x: torch.Tensor, cu_seqlens: torch.Tensor | None) -> int:
    return x.shape[0] if cu_seqlens is None else cu_seqlens.shape[0] - 1


# NOTE [Triton short-convolution specialization]
# Token, batch and sequence counts and batch strides (which grow with T) are runtime values. Two
# layout properties stay specialized because they prove the 16-element alignment that vectorizes
# channel loads: BATCH_ALIGNED, and Triton's default class of each token stride (one, a multiple of
# 16, or neither). A kernel thus compiles one variant per class combination, never one per size.
# On GB300 (BF16, B=4, T=4096, C=4096, SiLU) dropping either made the forward 1.46x slower and the
# fastest backward candidate 3-4% slower.
# A weight or history (training initial_state) passes its strides as a runtime tuple only when it is
# not contiguous. A contiguous one passes None and the kernel folds its compact strides from C and
# W: as runtime values they compiled to more address arithmetic and, for C not a multiple of 16,
# scalar instead of vector history loads.
def launch_specialization(x, weight, activation, *operands) -> dict[str, object]:
    channels, width = weight.shape
    return {
        "C": channels,
        "W": width,
        "SILU": activation == "silu",
        # Every [B, T, C] operand's batch offsets keep 16-element alignment.
        "BATCH_ALIGNED": all(tensor.shape[0] == 1 or tensor.stride(0) % 16 == 0 for tensor in (x, *operands)),
    }


def triton_short_conv_fwd_cuda(
    x: torch.Tensor,
    weight: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    initial_state: torch.Tensor | None,
    autotune: bool,
    *,
    activation: str | None = None,
) -> torch.Tensor:
    """Check a raw operator call, then launch the forward."""
    validate_inputs(x, weight, cu_seqlens, initial_state)
    validate_triton_activation(activation)
    return launch_forward(x, weight, cu_seqlens, initial_state, autotune, activation=activation)


def launch_forward(
    x: torch.Tensor,
    weight: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    initial_state: torch.Tensor | None,
    autotune: bool,
    *,
    activation: str | None = None,
) -> torch.Tensor:
    """Launch the forward on checked inputs."""
    # Raise from shape metadata before allocating.
    launchable_candidates(forward_programs, FORWARD_CONFIGS, x)
    output = x.new_empty(x.shape)
    launch_addressed(
        forward_tuner[functools.partial(forward_programs, *x.shape)],
        x,
        weight,
        initial_state,
        cu_seqlens,
        output,
        x.shape[1],
        sequence_count(x, cu_seqlens),
        x.stride(0),
        x.stride(1),
        strided_layout(weight),
        strided_layout(initial_state),
        autotune=autotune,
        int64_offsets=padded_rows_need_int64(x, FORWARD_PADDING),
        **launch_specialization(x, weight, activation),
        **LAUNCH_OPTIONS,
    )
    return output


def launch_backward(
    x: torch.Tensor,
    weight: torch.Tensor,
    grad_output: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    initial_state: torch.Tensor | None,
    activation: str | None,
    autotune: bool,
    compute_state_grad: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    batch, tokens, channels = x.shape
    width = weight.shape[1]
    num_sequences = sequence_count(x, cu_seqlens)
    # Grids are checked from shape metadata before anything is allocated.
    launchable_candidates(backward_programs, BACKWARD_CONFIGS, x)
    state_block_c = min(triton.next_power_of_2(channels), 128)
    state_grid = (num_sequences * triton.cdiv(channels, state_block_c),)
    if compute_state_grad:
        check_grid("causal_conv1d", x.device, state_grid, STATE_GRAD_WARPS)
    if grad_output.stride(-1) != 1:
        grad_output = grad_output.contiguous()
    grad_input = x.new_empty(x.shape)
    chunks = triton.cdiv(tokens, WEIGHT_GRAD_CHUNK)
    partials = x.new_empty((batch, chunks, channels, width), dtype=torch.float32)
    specialization = launch_specialization(x, weight, activation, grad_output)
    launch_addressed(
        backward_tuner[functools.partial(backward_programs, *x.shape)],
        x,
        weight,
        initial_state,
        cu_seqlens,
        grad_output,
        grad_input,
        partials,
        tokens,
        num_sequences,
        x.stride(0),
        x.stride(1),
        grad_output.stride(0),
        grad_output.stride(1),
        strided_layout(weight),
        strided_layout(initial_state),
        autotune=autotune,
        # The last chunk is padded to a full chunk and looks ahead W - 1 rows.
        int64_offsets=padded_rows_need_int64(x, WEIGHT_GRAD_CHUNK + width - 1),
        CHUNK=WEIGHT_GRAD_CHUNK,
        **specialization,
        **LAUNCH_OPTIONS,
    )
    # One fixed-shape reduction over (batch, chunk): its order does not depend on any candidate.
    grad_weight = partials.sum(dim=(0, 1)).to(weight.dtype)

    grad_state = None
    if compute_state_grad:
        grad_state = initial_state.new_empty(initial_state.shape)
        launch_addressed(
            short_conv_state_grad_kernel[state_grid],
            x,
            weight,
            initial_state,
            cu_seqlens,
            grad_output,
            grad_state,
            tokens,
            x.stride(0),
            x.stride(1),
            grad_output.stride(0),
            grad_output.stride(1),
            strided_layout(weight),
            strided_layout(initial_state),
            C=channels,
            W=width,
            SILU=specialization["SILU"],
            BLOCK_H=triton.next_power_of_2(width - 1),
            BLOCK_C=state_block_c,
            num_warps=STATE_GRAD_WARPS,
            **LAUNCH_OPTIONS,
        )
    return grad_input, grad_weight, grad_state


def triton_short_conv_bwd_cuda(x, weight, grad_output, cu_seqlens, initial_state, autotune, *, activation=None):
    grad_input, grad_weight, _ = launch_backward(
        x, weight, grad_output, cu_seqlens, initial_state, activation, autotune, compute_state_grad=False
    )
    return grad_input, grad_weight


def triton_short_conv_bwd_with_state_grad_cuda(
    x, weight, grad_output, cu_seqlens, initial_state, autotune, *, activation=None
):
    return launch_backward(
        x, weight, grad_output, cu_seqlens, initial_state, activation, autotune, compute_state_grad=True
    )
