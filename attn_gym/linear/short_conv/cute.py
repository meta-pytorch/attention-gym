# Copyright (c) 2025 Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CuTeDSL causal depthwise convolution with a first-order backward.

The implementation accepts FP16, BF16, or FP32 ``[B, T, C]`` input with contiguous channels
and reads it in place through its batch and token strides, treating every batch row as an
independent sequence. Dense inputs may supply their preceding ``W - 1`` input positions as
functional state. An optional CUDA ``cu_seqlens`` tensor instead delimits independent
sequences packed into ``[1, T, C]``. Its final offset is the dynamic active endpoint and may
be smaller than the physical capacity ``T``. Inference prefill and decode can instead address
a mutable paged history pool directly. Each thread owns a compile-time number of adjacent
channels. Forward stages its input window in registers, while backward computes input
gradients and FP32 weight-gradient partials followed by a Torch reduction.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import ClassVar, TypedDict

import cutlass
import torch
from cuda.bindings import driver as cuda
from cutlass import Float32, Int32, Int64, cute, pipeline
from cutlass.cute.nvgpu import cpasync

from attn_gym._backends.cute import get_device_properties
from attn_gym._backends.cute.device import upper_bound
from attn_gym._backends.cute.ragged import load_ragged_token_count
from attn_gym._backends.cute.utils import (
    TMA_ALIGNMENT_BYTES,
    CuteDType,
    cute_dtype,
    requires_int64_abi,
    tensor_supports_contiguous_dim,
)
from attn_gym._backends.tune import tune
from attn_gym.linear.short_conv import ops as short_conv_ops
from attn_gym.linear.short_conv.activations import Activation, resolve_activation
from attn_gym.linear.short_conv.spec_decode import short_conv_spec_decode_op
from attn_gym.types import KernelOptionSpec, validate_kernel_options
from attn_gym.utils import cdiv
from attn_gym.warpdrive.cache import compile_tvm_ffi, jit_cache, make_fake_strided_tensor
from attn_gym.warpdrive.compat import SmemAllocator
from attn_gym.warpdrive.scheduling import BoundWork, OneShot, WorkStream

ShortConvDType = CuteDType
SHORT_CONV_DTYPES = {
    dtype: cute_dtype(dtype) for dtype in (torch.float16, torch.bfloat16, torch.float32)
}


_MINIMUM_TMA_CAPABILITY = (9, 0)
_PERSISTENT_TMA_DX_CTAS_PER_SM = 8


def _persistent_tma_dx_workers(
    channels: int,
    config: ShortConvConfig,
    device: torch.device,
) -> int:
    """Return the hardware-bound worker cap; the launcher clamps it to runtime T."""
    channel_blocks = cdiv(channels, config.threads * config.channels_per_thread)
    device_workers = (
        get_device_properties(device).multi_processor_count * _PERSISTENT_TMA_DX_CTAS_PER_SM
    )
    return cdiv(device_workers, channel_blocks)


@dataclass(frozen=True)
class ShortConvConfig:
    """Compile-time launch and register-tiling specialization."""

    threads: int
    channels_per_thread: int
    times_per_block: int


@dataclass(frozen=True)
class ShortConvTunedConfig:
    """Selected specializations for forward and both first-order gradients."""

    forward: ShortConvConfig
    input_gradient: ShortConvConfig
    weight_gradient: ShortConvConfig

    @classmethod
    def default(
        cls,
        dtype: torch.dtype = torch.bfloat16,
        *,
        packed: bool = False,
    ) -> ShortConvTunedConfig:
        """Return measured GB300 defaults for one storage dtype and layout mode."""
        match dtype:
            case torch.float16 | torch.bfloat16:
                forward = ShortConvConfig(128, 4, 16)
                gradients = (
                    (ShortConvConfig(128, 4, 16), ShortConvConfig(128, 2, 32))
                    if packed
                    else (ShortConvConfig(128, 2, 32), ShortConvConfig(128, 2, 64))
                )
            case torch.float32:
                forward = ShortConvConfig(128, 4, 4)
                gradients = (
                    (ShortConvConfig(128, 2, 16), ShortConvConfig(128, 4, 32))
                    if packed
                    else (ShortConvConfig(128, 2, 12), ShortConvConfig(128, 2, 160))
                )
            case _:
                raise ValueError(f"unsupported short-convolution dtype {dtype}")
        return cls(forward, *gradients)

    def kernel_options(self) -> ShortConvKernelOptions:
        """Return these specializations as ``kernel_options`` for :func:`causal_conv1d`."""
        return {
            "forward_config": self.forward,
            "input_grad_config": self.input_gradient,
            "weight_grad_config": self.weight_gradient,
        }


class ShortConvDecodeKernelOptions(TypedDict, total=False):
    """Kernel options of :func:`causal_conv1d_decode`."""

    forward_config: ShortConvConfig
    """Forward schedule specialization. Defaults to a measured schedule for the inputs and device."""


class ShortConvKernelOptions(ShortConvDecodeKernelOptions, total=False):
    """Kernel options of :func:`causal_conv1d`.

    An absent schedule uses the measured default for the dtype and layout. The operation never
    benchmarks on its own, so there is no ``autotune`` key; :func:`tune_causal_conv1d` selects
    schedules explicitly.
    """

    input_grad_config: ShortConvConfig
    """Input-gradient schedule specialization."""

    weight_grad_config: ShortConvConfig
    """Weight-gradient schedule specialization."""

    persistent_tma_input_gradient: bool
    """Use an explicit machine-bounded persistent worker grid for packed TMA input gradients.
    Defaults to ``False`` because it favors overcaptured replays and can regress full-capacity
    backward. Requires ``x``'s base and outer strides to be 16-byte aligned; backward raises
    otherwise."""


DECODE_KERNEL_OPTION_SPEC: KernelOptionSpec = {"forward_config": (ShortConvConfig, None)}
KERNEL_OPTION_SPEC: KernelOptionSpec = {
    **DECODE_KERNEL_OPTION_SPEC,
    "input_grad_config": (ShortConvConfig, None),
    "weight_grad_config": (ShortConvConfig, None),
    "persistent_tma_input_gradient": (bool, False),
}


@cute.jit
def sequence_bounds(cu_seqlens: cute.Tensor, time: Int32):
    """Find the packed sequence containing a physical token position."""
    if cutlass.const_expr(cute.is_static(cu_seqlens.shape) and cute.size(cu_seqlens) == 2):
        sequence = Int32(0)
        sequence_start = Int32(cu_seqlens[0])
        sequence_end = Int32(cu_seqlens[1])
    else:
        num_offsets = Int32(cute.size(cu_seqlens))
        sequence = upper_bound(cu_seqlens, time, Int32(1), num_offsets) - 1
        if sequence >= num_offsets - 1:
            sequence = num_offsets - 2
        sequence_start = Int32(cu_seqlens[sequence])
        sequence_end = Int32(cu_seqlens[sequence + 1])
    if sequence_start < 0:
        sequence_start = Int32(0)
    return sequence, sequence_start, sequence_end


@cute.jit
def tile_sequence_bounds(
    cu_seqlens: cute.Tensor | None,
    time: Int32,
    batch: Int32,
    tokens: Int32,
):
    """Initialize sequence metadata for a dense or packed physical tile."""
    if cutlass.const_expr(cu_seqlens is None):
        return batch, Int32(0), Int32(tokens)
    return sequence_bounds(cu_seqlens, time)


@cute.jit
def advance_sequence_bounds(
    cu_seqlens: cute.Tensor,
    sequence: Int32,
    sequence_start: Int32,
    sequence_end: Int32,
    time: Int32,
):
    """Advance packed sequence metadata when time crosses a boundary.

    NOTE [Boundary trigger forms]: offsets are monotone with ``end <= tokens``
    (device-asserted by the scheduler; ``sequence_bounds`` is a binary search).
    Kernels resolve bounds at tile entry and walk ``time`` with unit stride, so
    every boundary is hit by equality: side-effect-free refreshes may use ``>=``
    (self-healing) or ``==`` (skips the inactive-tail re-lookup); once-only side
    effects such as the input-gradient terminal flush MUST use ``==``. Any
    traversal-stride change must revisit every ``== sequence_end`` trigger. The
    ``skip_sequence_boundaries`` constexpr fast path is perf-load-bearing for
    full-capacity replays; a runtime bool in its place is slower still.
    """
    if time >= sequence_end:
        sequence, sequence_start, sequence_end = sequence_bounds(cu_seqlens, time)
    return sequence, sequence_start, sequence_end


@cute.jit
def unrolled_dot(
    inputs: cute.Tensor,
    weights: cute.Tensor,
    input_offset: cutlass.Constexpr,
    width: cutlass.Constexpr,
    explicit_fma: cutlass.Constexpr = False,
):
    """Build a descending compile-time convolution dot product."""
    last_tap = width - 1
    value = (
        inputs[(None, input_offset + last_tap)].load().to(Float32)
        * weights[(None, last_tap)].load()
    )
    for step in cutlass.range_constexpr(width - 1):
        tap = width - 2 - step
        if cutlass.const_expr(explicit_fma):
            # Keep decode's accumulation order independent of masking and compiler
            # contraction decisions (scalar multiplies plus packed adds need not fuse).
            value = cute.math.fma(
                inputs[(None, input_offset + tap)].load().to(Float32),
                weights[(None, tap)].load(),
                value,
            )
        else:
            value = (
                value
                + inputs[(None, input_offset + tap)].load().to(Float32)
                * weights[(None, tap)].load()
            )
    return value


@cute.jit
def load_history(
    initial_state: cute.Tensor,
    sequence: Int32,
    input_time: Int32,
    sequence_start: Int32,
    channel_group: Int32,
    width: cutlass.Constexpr,
):
    """Load one vector from a sequence's compact caller-provided history."""
    state_offset = width - 1 + input_time - sequence_start
    return (
        initial_state[
            (
                (0, None),
                (sequence * (width - 1) + state_offset, channel_group),
            )
        ]
        .load()
        .to(Float32)
    )


@cute.jit
def resumes_history(has_initial_state: cute.Tensor | None, sequence: Int32):
    """Whether to resume a sequence's history; returns True when the mask is absent."""
    if cutlass.const_expr(has_initial_state is None):
        return True
    return has_initial_state[sequence]


@cute.jit
def sequence_span(cu_seqlens: cute.Tensor | None, sequence: Int32, tokens: Int32):
    """Return ``(batch, start, end)`` of a sequence: a dense batch row or a packed interval."""
    if cutlass.const_expr(cu_seqlens is None):
        return Int32(sequence), Int32(0), tokens
    return Int32(0), Int32(cu_seqlens[sequence]), Int32(cu_seqlens[sequence + 1])


@cute.jit
def load_paged_history(
    state: cute.Tensor,
    state_indices: cute.Tensor,
    has_initial_state: cute.Tensor | None,
    sequence: Int32,
    input_time: Int32,
    sequence_start: Int32,
    channel_group: Int32,
    channels_per_thread: cutlass.Constexpr,
    width: cutlass.Constexpr,
):
    """Load selected paged history, using zeros for null and fresh slots."""
    values = cute.make_rmem_tensor((channels_per_thread,), Float32)
    values.fill(Float32(0.0))
    slot = state_indices[sequence]
    if slot > 0:
        state_offset = width - 1 + input_time - sequence_start
        state_groups = cute.zipped_divide(state, (1, 1, channels_per_thread))
        if resumes_history(has_initial_state, sequence):
            values.store(
                state_groups[((0, 0, None), (slot, state_offset, channel_group))]
                .load()
                .to(Float32)
            )
    return values.load()


@cute.jit
def history_dot(
    inputs: cute.Tensor,
    weights: cute.Tensor,
    state: cute.Tensor,
    sequence: Int32,
    output_time: Int32,
    sequence_start: Int32,
    input_offset: cutlass.Constexpr,
    channel_group: Int32,
    channels_per_thread: cutlass.Constexpr,
    width: cutlass.Constexpr,
    state_indices: cute.Tensor | None = None,
    has_initial_state: cute.Tensor | None = None,
):
    """Evaluate an early convolution dot product from staged input and history.

    ``state`` is compact channel-grouped history, or a paged pool when ``state_indices``
    is given.
    """
    products = cute.make_rmem_tensor((channels_per_thread, width), Float32)
    for tap in cutlass.range_constexpr(width):
        input_time = output_time + tap - (width - 1)
        input_value = cute.make_rmem_tensor((channels_per_thread,), Float32)
        if input_time >= sequence_start:
            input_value.store(inputs[(None, input_offset + tap)].load().to(Float32))
        elif cutlass.const_expr(state_indices is None):
            input_value.store(
                load_history(state, sequence, input_time, sequence_start, channel_group, width)
            )
        else:
            input_value.store(
                load_paged_history(
                    state,
                    state_indices,
                    has_initial_state,
                    sequence,
                    input_time,
                    sequence_start,
                    channel_group,
                    channels_per_thread,
                    width,
                )
            )
        products[(None, tap)].store(input_value.load() * weights[(None, tap)].load())
    return products.load().reduce(
        cute.ReductionOp.ADD,
        Float32(0.0),
        reduction_profile=(None, 1),
    )


class ShortConvKernel:
    """Own static channel/width geometry, schedule, and artifact naming."""

    kernel_kind: ClassVar[str]
    time_tiled: ClassVar[bool] = True
    tma_stage_tokens: ClassVar[int] = 0

    def __init__(
        self,
        channels: int,
        width: int,
        config: ShortConvConfig,
        dtype: ShortConvDType,
        use_int64_offsets: bool = False,
    ):
        self.channels = channels
        self.width = width
        self.threads = config.threads
        self.channels_per_thread = config.channels_per_thread
        self.times_per_block = config.times_per_block
        self.dtype = dtype
        self.use_int64_offsets = use_int64_offsets

    @cute.jit
    def upcast_offset(self, value):
        """Widen an address operand before any potentially overflowing arithmetic."""
        return Int64(value) if cutlass.const_expr(self.use_int64_offsets) else value

    @cute.jit
    def flattened_row(self, batch, time, tokens):
        """Return ``batch * tokens + time`` without overflowing before widening."""
        return self.upcast_offset(batch) * tokens + self.upcast_offset(time)

    @cute.jit
    def input_group(self, x: cute.Tensor, batch, time, channel_group):
        """Select one channel group of ``[B, T, C]`` input through its batch and token strides."""
        x_groups = cute.zipped_divide(x, (1, 1, self.channels_per_thread))
        return x_groups[
            ((0, 0, None), (self.upcast_offset(batch), self.upcast_offset(time), channel_group))
        ]

    @cute.jit
    def row_group(self, groups: cute.Tensor, batch, time, tokens, channel_group):
        """Select one channel group of a channel-grouped compact ``[B * T, C]`` matrix."""
        return groups[((0, None), (self.flattened_row(batch, time, tokens), channel_group))]

    @cute.jit
    def load_weights(self, weight: cute.Tensor, channel):
        """Load this thread's ``[channels_per_thread, W]`` weights as FP32 registers."""
        weights = cute.make_rmem_tensor((self.channels_per_thread, self.width), Float32)
        for channel_offset in cutlass.range_constexpr(self.channels_per_thread):
            for tap in cutlass.range_constexpr(self.width):
                weights[channel_offset, tap] = Float32(weight[channel + channel_offset, tap])
        return weights

    @property
    def channel_blocks(self) -> int:
        """Number of CTAs needed to cover the channels, with one channel group per thread."""
        return cdiv(self.channels, self.threads * self.channels_per_thread)

    def launch_grid(self, time_blocks, batches, cu_seqlens: cute.Tensor | None):
        """Return the time-tiled grid; see NOTE [Long-sequence launch grids]."""
        return (
            time_blocks,
            self.channel_blocks,
            1 if cutlass.const_expr(cu_seqlens is not None) else batches,
        )

    def get_name(self) -> str:
        """Return the stable compiled-artifact name."""
        name = f"short_conv_{self.kernel_kind}_{self.dtype.name}"
        name += f"_c{self.channels}_w{self.width}_th{self.threads}"
        if self.time_tiled:
            name += f"_bt{self.times_per_block}"
        name += f"_v{self.channels_per_thread}"
        if self.tma_stage_tokens:
            name += f"_tma{self.tma_stage_tokens}"
        if self.use_int64_offsets:
            name += "_i64"
        return name


# NOTE [Long-sequence launch grids]
# CUDA limits grid.y and grid.z to 65,535 blocks, while grid.x supports over two billion.
# Time is the only practically unbounded launch axis, so every time-tiled kernel maps time
# to grid.x, channels to grid.y, and batch to grid.z.

# NOTE [Sequence launch grids]
# The kernels without a time axis (decode, paged state update, initial-state gradient) run one
# CTA per (channel block, row, sequence) item of a warpdrive ``OneShot`` stream and read it with
# ``BoundWork.single_item()``. Rows are the ``W - 1`` history positions of the initial-state
# gradient and a single row elsewhere. The sequence is the stream's ``l``. The launcher picks
# the grid with ``_sequence_grid``: the tile grid while the sequences fit grid.z, and above
# 65,535 the ``"2d"`` variant, which folds the sequence into grid.x and recovers it with one
# division. The kernels ignore ``single_item()``'s ``valid``: input validation rejects an empty
# space.


def _sequence_work(grid: str) -> WorkStream:
    """Declare the stream of NOTE [Sequence launch grids] on one static ``grid``."""
    return WorkStream(schedule=OneShot(grid=grid))


def _sequence_grid(sequences: int) -> str:
    """Pick the static grid of NOTE [Sequence launch grids] for one launch."""
    # Only the sequence count can pass a grid limit: grid.x fits any channel-block count, and
    # the rows are bounded by the unrolled width.
    return OneShot.grid_for((1, 1, sequences))


# NOTE [Packed forward active endpoint]
# CUDA Graph capture fixes the physical token capacity T, while cu_seqlens[-1]
# supplies the runtime active token count L. Keep the natural capacity launch grid
# for full-length throughput, but let CTAs whose tile begins at or beyond L return
# before loading weights or allocating tile-local registers. Active CTAs also clamp
# their input window and stores to L. The inactive output suffix is intentionally
# undefined and is masked by the KDA wrapper before another operation consumes it.


class CausalConv1dSiluForward(ShortConvKernel):
    """Compute causal depthwise convolution followed by a compile-time activation."""

    kernel_kind = "fwd"

    def __init__(
        self,
        channels: int,
        width: int,
        config: ShortConvConfig,
        dtype: ShortConvDType,
        activation,
        use_int64_offsets: bool = False,
        full_time_tiles: bool = False,
    ):
        super().__init__(
            channels,
            width,
            config,
            dtype,
            use_int64_offsets,
        )
        self.activation = activation
        # The exact launch grid and T % BT == 0 prove full physical tile ownership.
        # Other calls classify each CTA against the runtime active endpoint.
        self.full_time_tiles = full_time_tiles

    def get_name(self) -> str:
        name = super().get_name()
        return f"{name}_fulltiles" if self.full_time_tiles else name

    @cute.jit
    def run_tile(
        self,
        x: cute.Tensor,
        weight: cute.Tensor,
        output: cute.Tensor,
        cu_seqlens: cute.Tensor | None,
        initial_state: cute.Tensor | None,
        state_indices: cute.Tensor | None,
        has_initial_state: cute.Tensor | None,
        full_tile: cutlass.Constexpr,
        active_endpoint: Int32,
        tokens: Int32,
    ):
        """Compute the physical time tile owned by this CTA."""
        thread_idx, _, _ = cute.arch.thread_idx()
        time_block, channel_block, batch = cute.arch.block_idx()
        if cutlass.const_expr(cu_seqlens is not None and state_indices is None):
            batch = Int32(0)
        channel_group = channel_block * self.threads + thread_idx
        channel = channel_group * self.channels_per_thread
        time_start = time_block * self.times_per_block
        # The caller proves this tile starts before the active endpoint.
        # See NOTE [Packed forward active endpoint].
        if channel < self.channels:
            weights = self.load_weights(weight, channel)
            output_groups = cute.zipped_divide(output, (1, self.channels_per_thread))
            initial_groups = initial_state
            if cutlass.const_expr(initial_state is not None and state_indices is None):
                initial_groups = cute.zipped_divide(initial_state, (1, self.channels_per_thread))
            inputs = cute.make_rmem_tensor(
                (self.channels_per_thread, self.times_per_block + self.width - 1),
                self.dtype.cute_type,
            )
            inputs.fill(self.dtype.cute_type(0.0))
            for input_offset in cutlass.range_constexpr(self.times_per_block + self.width - 1):
                input_time = time_start + input_offset - (self.width - 1)
                if input_time >= 0 and (
                    cutlass.const_expr(full_tile) or input_time < active_endpoint
                ):
                    inputs[(None, input_offset)].store(
                        self.input_group(x, batch, input_time, channel_group).load()
                    )

            tile_sequence, tile_sequence_start, tile_sequence_end = tile_sequence_bounds(
                cu_seqlens,
                Int32(time_start),
                Int32(batch),
                tokens,
            )

            for time_offset in cutlass.range_constexpr(self.times_per_block):
                time = time_start + time_offset
                sequence = tile_sequence
                sequence_start = tile_sequence_start
                if cutlass.const_expr(full_tile) or time < active_endpoint:
                    if cutlass.const_expr(cu_seqlens is not None):
                        sequence, sequence_start, _ = advance_sequence_bounds(
                            cu_seqlens,
                            tile_sequence,
                            tile_sequence_start,
                            tile_sequence_end,
                            Int32(time),
                        )
                    else:
                        sequence_start = Int32(0)

                    if cutlass.const_expr(initial_state is not None):
                        value = unrolled_dot(inputs, weights, time_offset, self.width)
                        if time - (self.width - 1) < sequence_start:
                            value = history_dot(
                                inputs,
                                weights,
                                initial_groups,
                                sequence,
                                Int32(time),
                                sequence_start,
                                time_offset,
                                channel_group,
                                self.channels_per_thread,
                                self.width,
                                state_indices,
                                has_initial_state,
                            )
                    elif cutlass.const_expr(cu_seqlens is None):
                        value = unrolled_dot(inputs, weights, time_offset, self.width)
                    else:
                        last_tap = self.width - 1
                        value = (
                            inputs[(None, time_offset + last_tap)].load().to(Float32)
                            * weights[(None, last_tap)].load()
                        )
                        if time - last_tap >= sequence_start:
                            value = unrolled_dot(inputs, weights, time_offset, self.width)
                        else:
                            for step in cutlass.range_constexpr(self.width - 1):
                                tap = self.width - 2 - step
                                if time + tap - last_tap >= sequence_start:
                                    value = (
                                        value
                                        + inputs[(None, time_offset + tap)].load().to(Float32)
                                        * weights[(None, tap)].load()
                                    )
                    value = self.activation(value).to(self.dtype.cute_type)
                    if cutlass.const_expr(state_indices is not None):  # noqa: SIM102
                        if state_indices[sequence] <= 0:
                            padding = cute.make_rmem_tensor(
                                (self.channels_per_thread,), self.dtype.cute_type
                            )
                            padding.fill(self.dtype.cute_type(0.0))
                            value = padding.load()
                    self.row_group(output_groups, batch, time, tokens, channel_group).store(value)

    @cute.kernel
    def kernel(
        self,
        x: cute.Tensor,
        weight: cute.Tensor,
        output: cute.Tensor,
        cu_seqlens: cute.Tensor | None,
        initial_state: cute.Tensor | None,
        state_indices: cute.Tensor | None,
        has_initial_state: cute.Tensor | None,
        tokens: Int32,
    ):
        """Dispatch one capacity tile using the runtime packed endpoint."""
        time_block, _, _ = cute.arch.block_idx()
        time_start = time_block * self.times_per_block
        active_endpoint = Int32(tokens)
        if cutlass.const_expr(cu_seqlens is not None):
            active_endpoint = load_ragged_token_count(cu_seqlens)
        if cutlass.const_expr(cu_seqlens is None and self.full_time_tiles):
            self.run_tile(
                x,
                weight,
                output,
                cu_seqlens,
                initial_state,
                state_indices,
                has_initial_state,
                True,
                active_endpoint,
                tokens,
            )
        else:
            # Subtraction avoids overflowing the last physical tile's upper edge.
            if active_endpoint - time_start >= self.times_per_block:
                self.run_tile(
                    x,
                    weight,
                    output,
                    cu_seqlens,
                    initial_state,
                    state_indices,
                    has_initial_state,
                    True,
                    active_endpoint,
                    tokens,
                )
            elif time_start < active_endpoint:
                self.run_tile(
                    x,
                    weight,
                    output,
                    cu_seqlens,
                    initial_state,
                    state_indices,
                    has_initial_state,
                    False,
                    active_endpoint,
                    tokens,
                )

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        weight: cute.Tensor,
        output: cute.Tensor,
        cu_seqlens: cute.Tensor | None,
        initial_state: cute.Tensor | None,
        tokens: Int32,
        stream,
    ):
        """Launch the configured functional forward specialization."""
        self.kernel.set_name_prefix(self.get_name())
        self.kernel(
            x,
            weight,
            output,
            cu_seqlens,
            initial_state,
            None,
            None,
            tokens,
        ).launch(
            grid=self.launch_grid(
                cute.ceil_div(tokens, self.times_per_block), x.shape[0], cu_seqlens
            ),
            block=(self.threads, 1, 1),
            stream=stream,
        )


class CausalConv1dPagedForward(CausalConv1dSiluForward):
    """Launch forward with direct paged-history addressing."""

    kernel_kind = "paged_fwd"

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        weight: cute.Tensor,
        output: cute.Tensor,
        cu_seqlens: cute.Tensor | None,
        state: cute.Tensor,
        state_indices: cute.Tensor,
        has_initial_state: cute.Tensor | None,
        tokens: Int32,
        stream,
    ):
        """Launch the mutable-history forward specialization."""
        self.kernel.set_name_prefix(self.get_name())
        self.kernel(
            x,
            weight,
            output,
            cu_seqlens,
            state,
            state_indices,
            has_initial_state,
            tokens,
        ).launch(
            grid=self.launch_grid(
                cute.ceil_div(tokens, self.times_per_block), cute.size(state_indices), cu_seqlens
            ),
            block=(self.threads, 1, 1),
            stream=stream,
        )


def _decode_launch_bound(
    width: int,
    dtype: ShortConvDType,
    config: ShortConvConfig,
    input_alignment: int,
    activation: Activation,
    history: bool,
) -> dict:
    """Launch options pinning decode at 32 registers (a full SM: 2048 threads, at most 32 CTAs).

    Only the measured case gets them: width 4, 4 x 16-bit channels per thread loaded as one
    vector, 64-256 threads, a built-in activation and the initial-state flag. Unbounded,
    ptxas gives the BF16 ones more registers, which costs resident CTAs per SM, and all fit 32
    without spilling. Wider groups (8 x 16-bit, 4 x FP32), scalar loads and width 5 spill at
    32, and the other measured decodes compile to the same code under the bound, so they keep
    ptxas's choice. With a bound above one CTA, CuTeDSL also derives a shared-memory carveout
    (0, all L1), which is slower where the bound leaves the code unchanged, so the driver
    default is kept.
    """
    if not (
        history
        and width == 4
        and config.channels_per_thread == 4
        and dtype.cute_type.width == 16
        and input_alignment == 8
        and config.threads in (64, 128, 256)
        and activation.name in ("silu", None)
    ):
        return {}
    return {
        "min_blocks_per_mp": 2048 // config.threads,
        "preferred_smem_carveout": int(cuda.CUshared_carveout.CU_SHAREDMEM_CARVEOUT_DEFAULT),
    }


class CausalConv1dSiluDecode(ShortConvKernel):
    """Advance a paged causal history by one token per sequence, activation fused."""

    kernel_kind = "decode"
    time_tiled = False

    def __init__(
        self,
        channels: int,
        width: int,
        config: ShortConvConfig,
        dtype: ShortConvDType,
        activation,
        grid: str,
        use_has_initial_state: bool = False,
        launch_bound: dict | None = None,
    ):
        """``launch_bound``: extra ``launch`` options (``_decode_launch_bound``)."""
        assert channels % config.channels_per_thread == 0, (
            f"decode channels ({channels}) must be divisible by channels_per_thread "
            f"({config.channels_per_thread})"
        )
        super().__init__(channels, width, config, dtype)
        self.activation = activation
        self.use_has_initial_state = use_has_initial_state
        self.work = _sequence_work(grid)
        self.launch_bound = launch_bound or {}

    def get_name(self) -> str:
        """Name the artifact without the runtime-bound sequence axis."""
        return (
            f"{super().get_name()}_his{int(self.use_has_initial_state)}_{self.work.schedule.grid}"
        )

    @cute.kernel
    def kernel(
        self,
        x: cute.Tensor,
        weight: cute.Tensor,
        output: cute.Tensor,
        state: cute.Tensor,
        state_indices: cute.Tensor | None,
        has_initial_state: cute.Tensor | None,
        work: BoundWork,
    ):
        """Advance one packed channel group of one sequence's history."""
        thread_idx, _, _ = cute.arch.thread_idx()
        _, (channel_block, _, sequence) = work.single_item()
        channel_group = channel_block * self.threads + thread_idx
        channel = channel_group * self.channels_per_thread

        if channel < self.channels:
            slot = Int32(sequence)
            active = cutlass.Boolean(True)
            if cutlass.const_expr(state_indices is not None):
                slot = state_indices[sequence]
                active = cutlass.Boolean(slot > 0)

            x_groups = cute.zipped_divide(x, (1, self.channels_per_thread))
            output_groups = cute.zipped_divide(output, (1, self.channels_per_thread))
            state_groups = cute.zipped_divide(state, (1, 1, self.channels_per_thread))

            if active:
                weights = self.load_weights(weight, channel)

                taps = cute.make_rmem_tensor(
                    (self.channels_per_thread, self.width), self.dtype.cute_type
                )
                if resumes_history(has_initial_state, sequence):
                    for row in cutlass.range_constexpr(self.width - 1):
                        taps[(None, row)].store(
                            state_groups[((0, 0, None), (slot, row, channel_group))].load()
                        )
                else:
                    # Fresh slots may contain NaNs: never load their old history.
                    taps.fill(self.dtype.cute_type(0.0))
                taps[(None, self.width - 1)].store(
                    x_groups[((0, None), (sequence, channel_group))].load()
                )

                output_groups[((0, None), (sequence, channel_group))].store(
                    self.activation(
                        unrolled_dot(taps, weights, 0, self.width, explicit_fma=True)
                    ).to(self.dtype.cute_type)
                )
                for row in cutlass.range_constexpr(self.width - 1):
                    state_groups[((0, 0, None), (slot, row, channel_group))].store(
                        taps[(None, row + 1)].load()
                    )
            else:
                padding = cute.make_rmem_tensor((self.channels_per_thread,), self.dtype.cute_type)
                padding.fill(self.dtype.cute_type(0.0))
                output_groups[((0, None), (sequence, channel_group))].store(padding.load())

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        weight: cute.Tensor,
        output: cute.Tensor,
        state: cute.Tensor,
        state_indices: cute.Tensor | None,
        has_initial_state: cute.Tensor | None,
        stream,
    ):
        """Launch the configured decode specialization."""
        self.kernel.set_name_prefix(self.get_name())
        work = self.work.bind((self.channel_blocks, 1, cute.size(x, mode=[0])))
        self.kernel(x, weight, output, state, state_indices, has_initial_state, work).launch(
            grid=work.grid(),
            block=(self.threads, 1, 1),
            stream=stream,
            **self.launch_bound,
        )


class CausalConv1dPagedStateUpdate(ShortConvKernel):
    """Write each sequence's final causal history directly into its selected slot."""

    kernel_kind = "paged_state"
    time_tiled = False

    def __init__(
        self,
        channels: int,
        width: int,
        config: ShortConvConfig,
        dtype: ShortConvDType,
        grid: str,
        use_int64_offsets: bool = False,
    ):
        super().__init__(channels, width, config, dtype, use_int64_offsets)
        self.work = _sequence_work(grid)

    def get_name(self) -> str:
        """Name the artifact without the runtime-bound sequence axis."""
        return f"{super().get_name()}_{self.work.schedule.grid}"

    @cute.kernel
    def kernel(
        self,
        x: cute.Tensor,
        state: cute.Tensor,
        state_indices: cute.Tensor,
        has_initial_state: cute.Tensor | None,
        cu_seqlens: cute.Tensor | None,
        tokens: Int32,
        work: BoundWork,
    ):
        """Advance one selected history slot without a compact staging tensor."""
        thread_idx, _, _ = cute.arch.thread_idx()
        _, (channel_block, _, sequence) = work.single_item()
        channel_group = channel_block * self.threads + thread_idx
        channel = channel_group * self.channels_per_thread

        if channel < self.channels:
            slot = state_indices[sequence]
            if slot > 0:
                batch, sequence_start, sequence_end = sequence_span(cu_seqlens, sequence, tokens)
                sequence_length = sequence_end - sequence_start
                state_groups = cute.zipped_divide(state, (1, 1, self.channels_per_thread))

                for row in cutlass.range_constexpr(self.width - 1):
                    values = cute.make_rmem_tensor(
                        (self.channels_per_thread,), self.dtype.cute_type
                    )
                    values.fill(self.dtype.cute_type(0.0))
                    input_time = sequence_end - (self.width - 1) + row
                    if input_time >= sequence_start:
                        values.store(self.input_group(x, batch, input_time, channel_group).load())
                    # For short sequences the source row is ``row + sequence_length``,
                    # so ascending stores cannot overwrite a value before it is read.
                    elif resumes_history(has_initial_state, sequence):
                        values.store(
                            state_groups[
                                ((0, 0, None), (slot, row + sequence_length, channel_group))
                            ].load()
                        )
                    state_groups[((0, 0, None), (slot, row, channel_group))].store(values.load())

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        state: cute.Tensor,
        state_indices: cute.Tensor,
        has_initial_state: cute.Tensor | None,
        cu_seqlens: cute.Tensor | None,
        tokens: Int32,
        stream,
    ):
        """Launch one state-update task per sequence and channel group."""
        self.kernel.set_name_prefix(self.get_name())
        work = self.work.bind((self.channel_blocks, 1, cute.size(state_indices)))
        self.kernel(x, state, state_indices, has_initial_state, cu_seqlens, tokens, work).launch(
            grid=work.grid(),
            block=(self.threads, 1, 1),
            stream=stream,
        )


class ShortConvGradientKernel(ShortConvKernel):
    """Own the compile-time activation derivative shared by the gradient kernels."""

    def __init__(
        self,
        channels: int,
        width: int,
        config: ShortConvConfig,
        dtype: ShortConvDType,
        d_activation,
        use_int64_offsets: bool = False,
    ):
        super().__init__(
            channels,
            width,
            config,
            dtype,
            use_int64_offsets,
        )
        self.d_activation = d_activation


class CausalConv1dSiluInputGradient(ShortConvGradientKernel):
    """Recompute the preactivation and apply a compile-time activation derivative."""

    kernel_kind = "dx"

    @cute.kernel
    def kernel(
        self,
        x: cute.Tensor,
        weight: cute.Tensor,
        grad_output: cute.Tensor,
        grad_x: cute.Tensor,
        cu_seqlens: cute.Tensor | None,
        initial_state: cute.Tensor | None,
        tokens: Int32,
    ):
        """Compute ``times_per_block`` input-gradient tokens of one packed channel group."""
        thread_idx, _, _ = cute.arch.thread_idx()
        time_block, channel_block, batch = cute.arch.block_idx()
        if cutlass.const_expr(cu_seqlens is not None):
            batch = Int32(0)
        channel_group = channel_block * self.threads + thread_idx
        channel = channel_group * self.channels_per_thread
        time_start = time_block * self.times_per_block

        if channel < self.channels:
            dy_groups = cute.zipped_divide(grad_output, (1, self.channels_per_thread))
            dx_groups = cute.zipped_divide(grad_x, (1, self.channels_per_thread))
            if cutlass.const_expr(initial_state is not None):
                initial_groups = cute.zipped_divide(initial_state, (1, self.channels_per_thread))
            weights = self.load_weights(weight, channel)

            inputs = cute.make_rmem_tensor(
                (self.channels_per_thread, self.times_per_block + 2 * (self.width - 1)),
                self.dtype.cute_type,
            )
            inputs.fill(self.dtype.cute_type(0.0))
            for input_offset in cutlass.range_constexpr(
                self.times_per_block + 2 * (self.width - 1)
            ):
                input_time = time_start + input_offset - (self.width - 1)
                if input_time >= 0 and input_time < tokens:
                    inputs[(None, input_offset)].store(
                        self.input_group(x, batch, input_time, channel_group).load()
                    )

            grad_z = cute.make_rmem_tensor(
                (self.channels_per_thread, self.times_per_block + self.width - 1),
                Float32,
            )
            grad_z.fill(Float32(0.0))
            output_sequence, output_sequence_start, output_sequence_end = tile_sequence_bounds(
                cu_seqlens,
                Int32(time_start),
                Int32(batch),
                tokens,
            )
            for output_offset in cutlass.range_constexpr(self.times_per_block + self.width - 1):
                output_time = time_start + output_offset
                if output_time < tokens:
                    if cutlass.const_expr(cu_seqlens is not None):
                        (
                            output_sequence,
                            output_sequence_start,
                            output_sequence_end,
                        ) = advance_sequence_bounds(
                            cu_seqlens,
                            output_sequence,
                            output_sequence_start,
                            output_sequence_end,
                            Int32(output_time),
                        )
                    if cutlass.const_expr(initial_state is not None):
                        value = unrolled_dot(inputs, weights, output_offset, self.width)
                        if output_time - (self.width - 1) < output_sequence_start:
                            value = history_dot(
                                inputs,
                                weights,
                                initial_groups,
                                output_sequence,
                                Int32(output_time),
                                output_sequence_start,
                                output_offset,
                                channel_group,
                                self.channels_per_thread,
                                self.width,
                            )
                    else:
                        products = cute.make_rmem_tensor(
                            (self.channels_per_thread, self.width), Float32
                        )
                        products.fill(Float32(0.0))
                        for tap in cutlass.range_constexpr(self.width):
                            input_time = output_time + tap - (self.width - 1)
                            if (
                                cutlass.const_expr(cu_seqlens is None)
                                or input_time >= output_sequence_start
                            ):
                                products[(None, tap)].store(
                                    inputs[(None, output_offset + tap)].load().to(Float32)
                                    * weights[(None, tap)].load()
                                )
                        value = products.load().reduce(
                            cute.ReductionOp.ADD,
                            Float32(0.0),
                            reduction_profile=(None, 1),
                        )
                    derivative = self.d_activation(value)
                    incoming = (
                        self.row_group(dy_groups, batch, output_time, tokens, channel_group)
                        .load()
                        .to(Float32)
                    )
                    grad_z[(None, output_offset)].store(incoming * derivative)

            input_sequence, input_sequence_start, input_sequence_end = tile_sequence_bounds(
                cu_seqlens,
                Int32(time_start),
                Int32(batch),
                tokens,
            )
            for time_offset in cutlass.range_constexpr(self.times_per_block):
                time = time_start + time_offset
                if time < tokens:
                    if cutlass.const_expr(cu_seqlens is not None):
                        (
                            input_sequence,
                            input_sequence_start,
                            input_sequence_end,
                        ) = advance_sequence_bounds(
                            cu_seqlens,
                            input_sequence,
                            input_sequence_start,
                            input_sequence_end,
                            Int32(time),
                        )
                    products = cute.make_rmem_tensor(
                        (self.channels_per_thread, self.width), Float32
                    )
                    products.fill(Float32(0.0))
                    for future_offset in cutlass.range_constexpr(self.width):
                        if cutlass.const_expr(cu_seqlens is None):
                            products[(None, future_offset)].store(
                                grad_z[(None, time_offset + future_offset)].load()
                                * weights[(None, self.width - 1 - future_offset)].load()
                            )
                        else:
                            if time + future_offset < input_sequence_end:
                                products[(None, future_offset)].store(
                                    grad_z[(None, time_offset + future_offset)].load()
                                    * weights[(None, self.width - 1 - future_offset)].load()
                                )
                    value = products.load().reduce(
                        cute.ReductionOp.ADD,
                        Float32(0.0),
                        reduction_profile=(None, 1),
                    )
                    self.row_group(dx_groups, batch, time, tokens, channel_group).store(
                        value.to(self.dtype.cute_type)
                    )

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        weight: cute.Tensor,
        grad_output: cute.Tensor,
        grad_x: cute.Tensor,
        cu_seqlens: cute.Tensor | None,
        initial_state: cute.Tensor | None,
        tokens: Int32,
        stream,
    ):
        """Launch the configured input-gradient specialization."""
        self.kernel.set_name_prefix(self.get_name())
        self.kernel(
            x,
            weight,
            grad_output,
            grad_x,
            cu_seqlens,
            initial_state,
            tokens,
        ).launch(
            grid=self.launch_grid(
                cute.ceil_div(tokens, self.times_per_block), x.shape[0], cu_seqlens
            ),
            block=(self.threads, 1, 1),
            stream=stream,
        )


class CausalConv1dSiluWeightGradientPartials(ShortConvGradientKernel):
    """Compute FP32 batch/time-tile partial sums for the weight gradient."""

    kernel_kind = "dw"

    @cute.kernel
    def kernel(
        self,
        x: cute.Tensor,
        weight: cute.Tensor,
        grad_output: cute.Tensor,
        partials: cute.Tensor,
        cu_seqlens: cute.Tensor | None,
        initial_state: cute.Tensor | None,
        tokens: Int32,
    ):
        """Compute one FP32 weight-gradient partial per tap and owned channel."""
        thread_idx, _, _ = cute.arch.thread_idx()
        time_block, channel_block, batch = cute.arch.block_idx()
        if cutlass.const_expr(cu_seqlens is not None):
            batch = Int32(0)
        channel_group = channel_block * self.threads + thread_idx
        channel = channel_group * self.channels_per_thread
        time_start = time_block * self.times_per_block

        if channel < self.channels:
            dy_groups = cute.zipped_divide(grad_output, (1, self.channels_per_thread))
            if cutlass.const_expr(initial_state is not None):
                initial_groups = cute.zipped_divide(initial_state, (1, self.channels_per_thread))
            accumulators = cute.make_rmem_tensor((self.channels_per_thread, self.width), Float32)
            accumulators.fill(Float32(0.0))
            weights = self.load_weights(weight, channel)

            sequence, sequence_start, sequence_end = tile_sequence_bounds(
                cu_seqlens,
                Int32(time_start),
                Int32(batch),
                tokens,
            )
            for time_offset in cutlass.range(self.times_per_block, unroll_full=True):
                time = time_start + time_offset
                if time < tokens:
                    active_time = True
                    if cutlass.const_expr(cu_seqlens is not None):
                        sequence, sequence_start, sequence_end = advance_sequence_bounds(
                            cu_seqlens,
                            sequence,
                            sequence_start,
                            sequence_end,
                            Int32(time),
                        )
                        active_time = time < sequence_end
                    if active_time:
                        input_taps = cute.make_rmem_tensor(
                            (self.channels_per_thread, self.width), Float32
                        )
                        input_taps.fill(Float32(0.0))
                        for tap in cutlass.range_constexpr(self.width):
                            input_time = time + tap - (self.width - 1)
                            if input_time >= sequence_start:
                                input_taps[(None, tap)].store(
                                    self.input_group(x, batch, input_time, channel_group)
                                    .load()
                                    .to(Float32)
                                )
                            elif cutlass.const_expr(initial_state is not None):
                                input_taps[(None, tap)].store(
                                    load_history(
                                        initial_groups,
                                        sequence,
                                        input_time,
                                        sequence_start,
                                        channel_group,
                                        self.width,
                                    )
                                )
                        value = (input_taps.load() * weights.load()).reduce(
                            cute.ReductionOp.ADD,
                            Float32(0.0),
                            reduction_profile=(None, 1),
                        )
                        derivative = self.d_activation(value)
                        incoming = (
                            self.row_group(dy_groups, batch, time, tokens, channel_group)
                            .load()
                            .to(Float32)
                        )
                        grad_z = incoming * derivative
                        for tap in cutlass.range_constexpr(self.width):
                            accumulators[(None, tap)].store(
                                accumulators[(None, tap)].load()
                                + grad_z * input_taps[(None, tap)].load()
                            )

            for channel_offset in cutlass.range_constexpr(self.channels_per_thread):
                for tap in cutlass.range_constexpr(self.width):
                    partials[batch, time_block, channel + channel_offset, tap] = accumulators[
                        channel_offset, tap
                    ]

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        weight: cute.Tensor,
        grad_output: cute.Tensor,
        partials: cute.Tensor,
        cu_seqlens: cute.Tensor | None,
        initial_state: cute.Tensor | None,
        tokens: Int32,
        stream,
    ):
        """Launch the configured weight-gradient specialization."""
        self.kernel.set_name_prefix(self.get_name())
        self.kernel(
            x,
            weight,
            grad_output,
            partials,
            cu_seqlens,
            initial_state,
            tokens,
        ).launch(
            grid=self.launch_grid(
                cute.ceil_div(tokens, self.times_per_block), x.shape[0], cu_seqlens
            ),
            block=(self.threads, 1, 1),
            stream=stream,
        )


class ShortConvTmaKernel:
    """Share the dense two-input TMA stage layout and issue protocol."""

    stages = 2
    tma_stage_tokens = 8

    def __init__(
        self,
        channels: int,
        width: int,
        config: ShortConvConfig,
        dtype: ShortConvDType,
        d_activation,
        use_int64_offsets: bool = False,
    ):
        channel_tile = config.threads * config.channels_per_thread
        assert channels % channel_tile == 0, (
            f"TMA channels ({channels}) must be divisible by the channel tile ({channel_tile})"
        )
        super().__init__(
            channels,
            width,
            config,
            dtype,
            d_activation,
            use_int64_offsets,
        )

    def staged_layout(self):
        channels_per_block = self.threads * self.channels_per_thread
        return cute.make_layout(
            (self.tma_stage_tokens, channels_per_block, self.stages),
            stride=(
                channels_per_block,
                1,
                self.tma_stage_tokens * channels_per_block,
            ),
        )

    @cute.jit
    def load_input_taps(self, history: cute.Tensor, current: cute.Tensor):
        """Append the current per-channel fragment to the FP32 convolution window."""
        input_taps = cute.make_rmem_tensor(
            (self.channels_per_thread, self.width),
            Float32,
        )
        if cutlass.const_expr(self.dtype.name == "fp32"):
            for channel_offset in cutlass.range_constexpr(self.channels_per_thread):
                for tap in cutlass.range_constexpr(self.width - 1):
                    input_taps[channel_offset, tap] = history[channel_offset, tap].to(Float32)
                input_taps[channel_offset, self.width - 1] = current[channel_offset].to(Float32)
        else:
            for tap in cutlass.range_constexpr(self.width - 1):
                input_taps[(None, tap)].store(history[(None, tap)].load().to(Float32))
            input_taps[(None, self.width - 1)].store(current.load().to(Float32))
        return input_taps

    @cute.jit
    def advance_history(self, history: cute.Tensor, current: cute.Tensor):
        """Shift a raw-input register window and append one channel fragment."""
        if cutlass.const_expr(self.dtype.name == "fp32"):
            for channel_offset in cutlass.range_constexpr(self.channels_per_thread):
                for tap in cutlass.range_constexpr(self.width - 2):
                    history[channel_offset, tap] = history[channel_offset, tap + 1]
                history[channel_offset, self.width - 2] = current[channel_offset]
        else:
            for tap in cutlass.range_constexpr(self.width - 2):
                history[(None, tap)].store(history[(None, tap + 1)].load())
            history[(None, self.width - 2)].store(current.load())

    @cute.jit
    def initialize_history(
        self,
        history: cute.Tensor,
        x: cute.Tensor,
        initial_state: cute.Tensor | None,
        sequence: Int32,
        sequence_start: Int32,
        output_time: Int32,
        batch: Int32,
        channel_group: Int32,
        tokens: Int32,
    ):
        """Initialize a convolution window from physical input, state, or zeros."""
        history.fill(self.dtype.cute_type(0.0))
        initial_groups = initial_state
        if cutlass.const_expr(initial_state is not None):
            initial_groups = cute.zipped_divide(initial_state, (1, self.channels_per_thread))
        for history_offset in cutlass.range_constexpr(self.width - 1):
            history_time = output_time + history_offset - (self.width - 1)
            if history_time >= sequence_start:
                history[(None, history_offset)].store(
                    self.input_group(x, batch, history_time, channel_group).load()
                )
            elif cutlass.const_expr(initial_state is not None):
                history[(None, history_offset)].store(
                    load_history(
                        initial_groups,
                        sequence,
                        history_time,
                        sequence_start,
                        channel_group,
                        self.width,
                    ).to(self.dtype.cute_type)
                )

    @cute.jit
    def make_pipeline(
        self,
        tidx: Int32,
        batch: Int32,
        tma_atom_x: cute.CopyAtom,
        tma_tensor_x: cute.Tensor,
        tma_atom_dy: cute.CopyAtom,
        tma_tensor_dy: cute.Tensor,
    ):
        """Allocate and partition the shared two-input TMA pipeline."""
        channels_per_block = self.threads * self.channels_per_thread
        smem = SmemAllocator()
        barriers = smem.allocate_array(Int64, self.stages * 2)
        sX = smem.allocate_tensor(
            self.dtype.cute_type,
            self.staged_layout(),
            byte_alignment=128,
        )
        sD = smem.allocate_tensor(
            self.dtype.cute_type,
            self.staged_layout(),
            byte_alignment=128,
        )
        tile = cute.make_layout(
            (self.tma_stage_tokens, channels_per_block),
            stride=(channels_per_block, 1),
        )
        tile_pipeline = pipeline.PipelineTmaAsync.create(
            num_stages=self.stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread,
                self.threads // 32,
            ),
            tx_count=2 * cute.size_in_bytes(self.dtype.cute_type, tile),
            barrier_storage=barriers,
            tidx=tidx,
        )

        cta_tiler = (self.tma_stage_tokens, channels_per_block)
        gX_tiles = cute.local_tile(tma_tensor_x, cta_tiler, (None, None, batch))
        gD_tiles = cute.local_tile(tma_tensor_dy, cta_tiler, (None, None, batch))
        tXsX, tXgX = cpasync.tma_partition(
            tma_atom_x,
            0,
            cute.make_layout(1),
            cute.group_modes(sX, 0, 2),
            cute.group_modes(gX_tiles, 0, 2),
        )
        tDsD, tDgD = cpasync.tma_partition(
            tma_atom_dy,
            0,
            cute.make_layout(1),
            cute.group_modes(sD, 0, 2),
            cute.group_modes(gD_tiles, 0, 2),
        )
        producer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer,
            self.stages,
        )
        consumer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer,
            self.stages,
        )
        return (
            tile_pipeline,
            producer_state,
            consumer_state,
            sX,
            sD,
            tXsX,
            tXgX,
            tDsD,
            tDgD,
        )

    @cute.jit
    def make_tma_atoms(
        self, x: cute.Tensor, grad_output: cute.Tensor, tokens: Int32, packed: cutlass.Constexpr
    ):
        """Build matching per-batch TMA load atoms for input and output-gradient tiles."""
        staged = self.staged_layout()
        cta_tiler = (
            self.tma_stage_tokens,
            self.threads * self.channels_per_thread,
        )
        # Keep the batch mode separate so a partial trailing time box clamps
        # (zero-fills) inside its own batch instead of straddling batch rows.
        # The input keeps its caller's batch and token strides; grad_output is compact rows.
        compact = cute.make_layout(
            (tokens, self.channels, 1 if cutlass.const_expr(packed) else x.shape[0]),
            stride=(self.channels, 1, self.upcast_offset(tokens) * self.channels),
        )
        load_op = cpasync.CopyBulkTensorTileG2SOp()
        tma_atom_x, tma_tensor_x = cpasync.make_tiled_tma_atom(
            load_op,
            cute.make_tensor(x.iterator, cute.select(x.layout, mode=[1, 2, 0])),
            staged,
            cta_tiler,
        )
        tma_atom_dy, tma_tensor_dy = cpasync.make_tiled_tma_atom(
            load_op,
            cute.make_tensor(grad_output.iterator, compact),
            staged,
            cta_tiler,
        )
        return tma_atom_x, tma_tensor_x, tma_atom_dy, tma_tensor_dy

    @cute.jit
    def issue_stage(
        self,
        tile_pipeline: pipeline.PipelineTmaAsync,
        producer_state: pipeline.PipelineState,
        tma_atom_x: cute.CopyAtom,
        tXgX: cute.Tensor,
        tXsX: cute.Tensor,
        tma_atom_dy: cute.CopyAtom,
        tDgD: cute.Tensor,
        tDsD: cute.Tensor,
        time_tile: Int32,
        channel_tile: Int32,
    ):
        """Issue one two-input stage and return the advanced producer state."""
        tile_pipeline.producer_acquire(producer_state)
        barrier = tile_pipeline.producer_get_barrier(producer_state)
        cute.copy(
            tma_atom_x,
            tXgX[(None, time_tile, channel_tile)],
            tXsX[(None, producer_state.index)],
            tma_bar_ptr=barrier,
        )
        cute.copy(
            tma_atom_dy,
            tDgD[(None, time_tile, channel_tile)],
            tDsD[(None, producer_state.index)],
            tma_bar_ptr=barrier,
        )
        producer_state.advance()
        return producer_state

    @cute.jit
    def issue_prologue(
        self,
        tile_pipeline: pipeline.PipelineTmaAsync,
        producer_state: pipeline.PipelineState,
        tma_atom_x: cute.CopyAtom,
        tXgX: cute.Tensor,
        tXsX: cute.Tensor,
        tma_atom_dy: cute.CopyAtom,
        tDgD: cute.Tensor,
        tDsD: cute.Tensor,
        first_time_tile: Int32,
        channel_tile: Int32,
    ):
        """Fill every pipeline stage starting at ``first_time_tile``."""
        for issued in cutlass.range_constexpr(self.stages):
            producer_state = self.issue_stage(
                tile_pipeline,
                producer_state,
                tma_atom_x,
                tXgX,
                tXsX,
                tma_atom_dy,
                tDgD,
                tDsD,
                first_time_tile + Int32(issued),
                channel_tile,
            )
        return producer_state


class CausalConv1dSiluInputGradientTma(
    ShortConvTmaKernel,
    CausalConv1dSiluInputGradient,
):
    """Stream boundary-aware input gradients from TMA-staged physical tiles."""

    def __init__(
        self,
        channels: int,
        width: int,
        config: ShortConvConfig,
        dtype: ShortConvDType,
        d_activation,
        time_workers: int = 0,
        use_int64_offsets: bool = False,
    ):
        super().__init__(
            channels,
            width,
            config,
            dtype,
            d_activation,
            use_int64_offsets,
        )
        if time_workers:
            assert config.times_per_block >= self.stages * self.tma_stage_tokens, (
                "persistent TMA input gradients require at least one full pipeline cycle"
            )
        self.time_workers = time_workers

    def get_name(self) -> str:
        """Include the explicit persistent worker count in the artifact name."""
        name = super().get_name()
        return f"{name}_tw{self.time_workers}" if self.time_workers else name

    @cute.jit
    def emit_input_gradient(
        self,
        grad_z: cute.Tensor,
        weights: cute.Tensor,
        grad_x_groups: cute.Tensor,
        batch: Int32,
        channel_group: Int32,
        output_time: Int32,
        time_start: Int32,
        sequence_start: Int32,
        packed: cutlass.Constexpr,
        tokens: Int32,
    ):
        """Reduce one completed input gradient without crossing sequence or CTA ownership."""
        products = cute.make_rmem_tensor(
            (self.channels_per_thread, self.width),
            Float32,
        )
        for future_offset in cutlass.range_constexpr(self.width):
            products[(None, future_offset)].store(
                grad_z[(None, future_offset)].load()
                * weights[(None, self.width - 1 - future_offset)].load()
            )
        dx_value = products.load().reduce(
            cute.ReductionOp.ADD,
            Float32(0.0),
            reduction_profile=(None, 1),
        )
        input_time = output_time - (self.width - 1)
        owns_input = input_time >= time_start and input_time < tokens
        if cutlass.const_expr(packed):
            owns_input = owns_input and input_time >= sequence_start
        if owns_input:
            self.row_group(grad_x_groups, batch, input_time, tokens, channel_group).store(
                dx_value.to(self.dtype.cute_type)
            )

    @cute.jit
    def flush_mainloop_sequence(
        self,
        grad_z: cute.Tensor,
        weights: cute.Tensor,
        grad_x_groups: cute.Tensor,
        batch: Int32,
        channel_group: Int32,
        boundary_time: Int32,
        time_start: Int32,
        sequence_start: Int32,
        tokens: Int32,
    ):
        """Complete a sequence ending inside the CTA's main output tile."""
        for flush in cutlass.range_constexpr(self.width - 1):
            for tap in cutlass.range_constexpr(self.width - 1):
                grad_z[(None, tap)].store(grad_z[(None, tap + 1)].load())
            grad_z[(None, self.width - 1)].fill(Float32(0.0))
            self.emit_input_gradient(
                grad_z,
                weights,
                grad_x_groups,
                batch,
                channel_group,
                boundary_time + flush,
                time_start,
                sequence_start,
                True,
                tokens,
            )

    @cute.jit
    def advance_token(
        self,
        current: cute.Tensor,
        incoming: cute.Tensor,
        weights: cute.Tensor,
        history: cute.Tensor,
        grad_z: cute.Tensor,
        grad_x_groups: cute.Tensor,
        batch: Int32,
        channel_group: Int32,
        output_time: Int32,
        time_start: Int32,
        sequence_start: Int32,
        packed: cutlass.Constexpr,
        emit_gradient: cutlass.Constexpr,
        tokens: Int32,
    ):
        """Advance one convolution window and optionally emit its completed input gradient."""
        input_taps = self.load_input_taps(history, current)
        value = (input_taps.load() * weights.load()).reduce(
            cute.ReductionOp.ADD,
            Float32(0.0),
            reduction_profile=(None, 1),
        )
        for tap in cutlass.range_constexpr(self.width - 1):
            grad_z[(None, tap)].store(grad_z[(None, tap + 1)].load())
        grad_z[(None, self.width - 1)].store(incoming.load() * self.d_activation(value))

        if cutlass.const_expr(emit_gradient):
            self.emit_input_gradient(
                grad_z,
                weights,
                grad_x_groups,
                batch,
                channel_group,
                output_time,
                time_start,
                sequence_start,
                packed,
                tokens,
            )

        self.advance_history(history, current)

    @cute.jit
    def run_mainloop(
        self,
        tile_pipeline: pipeline.PipelineTmaAsync,
        producer_state: pipeline.PipelineState,
        consumer_state: pipeline.PipelineState,
        sX: cute.Tensor,
        sD: cute.Tensor,
        tma_atom_x: cute.CopyAtom,
        tXgX: cute.Tensor,
        tXsX: cute.Tensor,
        tma_atom_dy: cute.CopyAtom,
        tDgD: cute.Tensor,
        tDsD: cute.Tensor,
        x: cute.Tensor,
        weight: cute.Tensor,
        grad_output: cute.Tensor,
        grad_x: cute.Tensor,
        cu_seqlens: cute.Tensor | None,
        initial_state: cute.Tensor | None,
        time_block: Int32,
        skip_sequence_boundaries: cutlass.Constexpr,
        tokens: Int32,
    ):
        """Run one staged logical time tile with an optional sequence fast path."""
        tidx, _, _ = cute.arch.thread_idx()
        _, channel_block, batch = cute.arch.block_idx()
        if cutlass.const_expr(cu_seqlens is not None):
            batch = Int32(0)
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        channel_group = channel_block * self.threads + tidx
        time_start = time_block * self.times_per_block
        stage_tokens = self.tma_stage_tokens
        subtiles = self.times_per_block // stage_tokens
        first_time_tile = Int32(time_start // stage_tokens)

        dy_groups = cute.zipped_divide(grad_output, (1, self.channels_per_thread))
        dx_groups = cute.zipped_divide(grad_x, (1, self.channels_per_thread))
        sX_groups = cute.zipped_divide(sX, (1, self.channels_per_thread, 1))
        sD_groups = cute.zipped_divide(sD, (1, self.channels_per_thread, 1))
        weights = cute.make_rmem_tensor((self.channels_per_thread, self.width), Float32)
        history = cute.make_rmem_tensor(
            (self.channels_per_thread, self.width - 1),
            self.dtype.cute_type,
        )
        grad_z = cute.make_rmem_tensor(
            (self.channels_per_thread, self.width),
            Float32,
        )
        grad_z.fill(Float32(0.0))
        sequence, sequence_start, sequence_end = tile_sequence_bounds(
            cu_seqlens,
            Int32(time_start),
            Int32(batch),
            tokens,
        )
        weight_tile = cute.local_tile(
            weight,
            (self.channels_per_thread, self.width),
            (channel_group, 0),
        )
        weights.store(weight_tile.load().to(Float32))
        self.initialize_history(
            history,
            x,
            initial_state,
            sequence,
            sequence_start,
            Int32(time_start),
            Int32(batch),
            Int32(channel_group),
            tokens,
        )

        for subtile in cutlass.range_constexpr(subtiles):
            tile_pipeline.consumer_wait(consumer_state)
            stage = consumer_state.index
            for slot in cutlass.range_constexpr(stage_tokens):
                output_offset = subtile * stage_tokens + slot
                output_time = time_start + output_offset
                current = cute.make_rmem_tensor(
                    (self.channels_per_thread,),
                    self.dtype.cute_type,
                )
                incoming = cute.make_rmem_tensor(
                    (self.channels_per_thread,),
                    Float32,
                )
                current.fill(self.dtype.cute_type(0.0))
                incoming.fill(Float32(0.0))
                if output_time < tokens:
                    if cutlass.const_expr(cu_seqlens is not None):  # noqa: SIM102
                        if cutlass.const_expr(not skip_sequence_boundaries):  # noqa: SIM102
                            # Once-only flush: must be "=="; see NOTE [Boundary trigger forms].
                            if output_time == sequence_end:
                                previous_sequence_start = sequence_start
                                sequence, sequence_start, sequence_end = sequence_bounds(
                                    cu_seqlens,
                                    Int32(output_time),
                                )
                                self.flush_mainloop_sequence(
                                    grad_z,
                                    weights,
                                    dx_groups,
                                    batch,
                                    channel_group,
                                    Int32(output_time),
                                    Int32(time_start),
                                    previous_sequence_start,
                                    tokens,
                                )
                                if output_time < sequence_end:
                                    if cutlass.const_expr(initial_state is None):
                                        history.fill(self.dtype.cute_type(0.0))
                                    else:
                                        self.initialize_history(
                                            history,
                                            x,
                                            initial_state,
                                            sequence,
                                            sequence_start,
                                            Int32(output_time),
                                            Int32(batch),
                                            Int32(channel_group),
                                            tokens,
                                        )
                                else:
                                    # Keep inactive recurrence steps from overwriting the flushed prefix.
                                    sequence_start = Int32(output_time)
                                grad_z.fill(Float32(0.0))
                    current.store(sX_groups[((0, None, 0), (slot, tidx, stage))].load())
                    incoming.store(
                        sD_groups[((0, None, 0), (slot, tidx, stage))].load().to(Float32)
                    )
                self.advance_token(
                    current,
                    incoming,
                    weights,
                    history,
                    grad_z,
                    dx_groups,
                    batch,
                    channel_group,
                    output_time,
                    Int32(time_start),
                    sequence_start,
                    cu_seqlens is not None,
                    output_offset >= self.width - 1,
                    tokens,
                )
            cute.arch.fence_view_async_shared()
            cute.arch.sync_warp()
            tile_pipeline.consumer_release(consumer_state)
            consumer_state.advance()
            if cutlass.const_expr(subtile + self.stages < subtiles) and warp_idx == 0:
                producer_state = self.issue_stage(
                    tile_pipeline,
                    producer_state,
                    tma_atom_x,
                    tXgX,
                    tXsX,
                    tma_atom_dy,
                    tDgD,
                    tDsD,
                    first_time_tile + Int32(subtile + self.stages),
                    Int32(channel_block),
                )

        # A boundary in the lookahead belongs to the next CTA; zero-fill this CTA's tail.
        for tail in cutlass.range_constexpr(self.width - 1):
            output_offset = self.times_per_block + tail
            output_time = time_start + output_offset
            current = cute.make_rmem_tensor(
                (self.channels_per_thread,),
                self.dtype.cute_type,
            )
            incoming = cute.make_rmem_tensor(
                (self.channels_per_thread,),
                Float32,
            )
            current.fill(self.dtype.cute_type(0.0))
            incoming.fill(Float32(0.0))
            has_input = output_time < tokens
            if cutlass.const_expr(cu_seqlens is not None):
                has_input = has_input and output_time < sequence_end
            if has_input:
                current.store(self.input_group(x, batch, output_time, channel_group).load())
                incoming.store(
                    self.row_group(dy_groups, batch, output_time, tokens, channel_group)
                    .load()
                    .to(Float32)
                )
            self.advance_token(
                current,
                incoming,
                weights,
                history,
                grad_z,
                dx_groups,
                batch,
                channel_group,
                output_time,
                Int32(time_start),
                sequence_start,
                cu_seqlens is not None,
                True,
                tokens,
            )
        return producer_state, consumer_state

    @cute.kernel
    def tma_kernel(
        self,
        x: cute.Tensor,
        weight: cute.Tensor,
        grad_output: cute.Tensor,
        grad_x: cute.Tensor,
        cu_seqlens: cute.Tensor | None,
        initial_state: cute.Tensor | None,
        tma_atom_x: cute.CopyAtom,
        tma_tensor_x: cute.Tensor,
        tma_atom_dy: cute.CopyAtom,
        tma_tensor_dy: cute.Tensor,
        tokens: Int32,
    ):
        """Compute boundary-aware input gradients while retaining one convolution window."""
        tidx, _, _ = cute.arch.thread_idx()
        time_block, channel_block, batch = cute.arch.block_idx()
        if cutlass.const_expr(cu_seqlens is not None):
            batch = Int32(0)
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        time_start = time_block * self.times_per_block
        stage_tokens = self.tma_stage_tokens

        (
            tile_pipeline,
            producer_state,
            consumer_state,
            sX,
            sD,
            tXsX,
            tXgX,
            tDsD,
            tDgD,
        ) = self.make_pipeline(
            tidx,
            Int32(batch),
            tma_atom_x,
            tma_tensor_x,
            tma_atom_dy,
            tma_tensor_dy,
        )
        first_time_tile = Int32(time_start // stage_tokens)
        if warp_idx == 0:
            cpasync.prefetch_descriptor(tma_atom_x)
            cpasync.prefetch_descriptor(tma_atom_dy)
            producer_state = self.issue_prologue(
                tile_pipeline,
                producer_state,
                tma_atom_x,
                tXgX,
                tXsX,
                tma_atom_dy,
                tDgD,
                tDsD,
                first_time_tile,
                Int32(channel_block),
            )

        if cutlass.const_expr(cu_seqlens is None):
            producer_state, consumer_state = self.run_mainloop(
                tile_pipeline,
                producer_state,
                consumer_state,
                sX,
                sD,
                tma_atom_x,
                tXgX,
                tXsX,
                tma_atom_dy,
                tDgD,
                tDsD,
                x,
                weight,
                grad_output,
                grad_x,
                cu_seqlens,
                initial_state,
                Int32(time_block),
                False,
                tokens,
            )
        elif cute.size(cu_seqlens) == 2 and Int32(cu_seqlens[1]) == tokens:
            producer_state, consumer_state = self.run_mainloop(
                tile_pipeline,
                producer_state,
                consumer_state,
                sX,
                sD,
                tma_atom_x,
                tXgX,
                tXsX,
                tma_atom_dy,
                tDgD,
                tDsD,
                x,
                weight,
                grad_output,
                grad_x,
                cu_seqlens,
                initial_state,
                Int32(time_block),
                True,
                tokens,
            )
        else:
            producer_state, consumer_state = self.run_mainloop(
                tile_pipeline,
                producer_state,
                consumer_state,
                sX,
                sD,
                tma_atom_x,
                tXgX,
                tXsX,
                tma_atom_dy,
                tDgD,
                tDsD,
                x,
                weight,
                grad_output,
                grad_x,
                cu_seqlens,
                initial_state,
                Int32(time_block),
                False,
                tokens,
            )

    @cute.kernel
    def persistent_tma_kernel(
        self,
        x: cute.Tensor,
        weight: cute.Tensor,
        grad_output: cute.Tensor,
        grad_x: cute.Tensor,
        cu_seqlens: cute.Tensor,
        initial_state: cute.Tensor | None,
        tma_atom_x: cute.CopyAtom,
        tma_tensor_x: cute.Tensor,
        tma_atom_dy: cute.CopyAtom,
        tma_tensor_dy: cute.Tensor,
        tokens: Int32,
    ):
        """Stride a fixed TMA worker grid over runtime-active input-gradient tiles."""
        tidx, _, _ = cute.arch.thread_idx()
        worker, channel_block, _ = cute.arch.block_idx()
        batch = Int32(0)
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        (
            tile_pipeline,
            producer_state,
            consumer_state,
            sX,
            sD,
            tXsX,
            tXgX,
            tDsD,
            tDgD,
        ) = self.make_pipeline(
            tidx,
            Int32(batch),
            tma_atom_x,
            tma_tensor_x,
            tma_atom_dy,
            tma_tensor_dy,
        )
        if warp_idx == 0:
            cpasync.prefetch_descriptor(tma_atom_x)
            cpasync.prefetch_descriptor(tma_atom_dy)

        active_endpoint = load_ragged_token_count(cu_seqlens)
        active_time_blocks = cute.ceil_div(active_endpoint, self.times_per_block)
        stages_per_tile = self.times_per_block // self.tma_stage_tokens
        for time_block in cutlass.range(worker, active_time_blocks, cute.arch.grid_dim()[0]):
            first_time_tile = time_block * stages_per_tile
            if warp_idx == 0:
                producer_state = self.issue_prologue(
                    tile_pipeline,
                    producer_state,
                    tma_atom_x,
                    tXgX,
                    tXsX,
                    tma_atom_dy,
                    tDgD,
                    tDsD,
                    Int32(first_time_tile),
                    Int32(channel_block),
                )
            producer_state, consumer_state = self.run_mainloop(
                tile_pipeline,
                producer_state,
                consumer_state,
                sX,
                sD,
                tma_atom_x,
                tXgX,
                tXsX,
                tma_atom_dy,
                tDgD,
                tDsD,
                x,
                weight,
                grad_output,
                grad_x,
                cu_seqlens,
                initial_state,
                Int32(time_block),
                False,
                tokens,
            )

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        weight: cute.Tensor,
        grad_output: cute.Tensor,
        grad_x: cute.Tensor,
        cu_seqlens: cute.Tensor | None,
        initial_state: cute.Tensor | None,
        tokens: Int32,
        stream,
    ):
        """Build TMA descriptors and launch the boundary-aware streaming specialization."""
        tma_atom_x, tma_tensor_x, tma_atom_dy, tma_tensor_dy = self.make_tma_atoms(
            x,
            grad_output,
            tokens,
            cu_seqlens is not None,
        )
        kernel = self.tma_kernel
        time_blocks = cute.ceil_div(tokens, self.times_per_block)
        if cutlass.const_expr(self.time_workers > 0):
            kernel = self.persistent_tma_kernel
            time_blocks = cutlass.min(Int32(self.time_workers), time_blocks)
        kernel.set_name_prefix(self.get_name())
        kernel(
            x,
            weight,
            grad_output,
            grad_x,
            cu_seqlens,
            initial_state,
            tma_atom_x,
            tma_tensor_x,
            tma_atom_dy,
            tma_tensor_dy,
            tokens,
        ).launch(
            grid=self.launch_grid(time_blocks, x.shape[0], cu_seqlens),
            block=(self.threads, 1, 1),
            stream=stream,
        )


class CausalConv1dSiluWeightGradientPartialsTma(
    ShortConvTmaKernel,
    CausalConv1dSiluWeightGradientPartials,
):
    """Stage physical input and output-gradient tiles through a two-stage TMA pipeline."""

    @cute.kernel
    def tma_kernel(
        self,
        x: cute.Tensor,
        weight: cute.Tensor,
        grad_output: cute.Tensor,
        partials: cute.Tensor,
        cu_seqlens: cute.Tensor | None,
        initial_state: cute.Tensor | None,
        tma_atom_x: cute.CopyAtom,
        tma_tensor_x: cute.Tensor,
        tma_atom_dy: cute.CopyAtom,
        tma_tensor_dy: cute.Tensor,
        tokens: Int32,
    ):
        """Compute boundary-aware weight-gradient partials from asynchronously staged tiles."""
        tidx, _, _ = cute.arch.thread_idx()
        time_block, channel_block, batch = cute.arch.block_idx()
        if cutlass.const_expr(cu_seqlens is not None):
            batch = Int32(0)
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        channel_group = channel_block * self.threads + tidx
        channel = channel_group * self.channels_per_thread
        time_start = time_block * self.times_per_block
        stage_tokens = self.tma_stage_tokens
        subtiles = self.times_per_block // stage_tokens

        (
            tile_pipeline,
            producer_state,
            consumer_state,
            sX,
            sD,
            tXsX,
            tXgX,
            tDsD,
            tDgD,
        ) = self.make_pipeline(
            tidx,
            Int32(batch),
            tma_atom_x,
            tma_tensor_x,
            tma_atom_dy,
            tma_tensor_dy,
        )
        first_time_tile = Int32(time_start // stage_tokens)

        if warp_idx == 0:
            cpasync.prefetch_descriptor(tma_atom_x)
            cpasync.prefetch_descriptor(tma_atom_dy)
            producer_state = self.issue_prologue(
                tile_pipeline,
                producer_state,
                tma_atom_x,
                tXgX,
                tXsX,
                tma_atom_dy,
                tDgD,
                tDsD,
                first_time_tile,
                Int32(channel_block),
            )

        sX_groups = cute.zipped_divide(sX, (1, self.channels_per_thread, 1))
        sD_groups = cute.zipped_divide(sD, (1, self.channels_per_thread, 1))
        weights = cute.make_rmem_tensor((self.channels_per_thread, self.width), Float32)
        accumulators = cute.make_rmem_tensor((self.channels_per_thread, self.width), Float32)
        history = cute.make_rmem_tensor(
            (self.channels_per_thread, self.width - 1),
            self.dtype.cute_type,
        )
        accumulators.fill(Float32(0.0))
        history.fill(self.dtype.cute_type(0.0))
        sequence, sequence_start, sequence_end = tile_sequence_bounds(
            cu_seqlens,
            Int32(time_start),
            Int32(batch),
            tokens,
        )
        weight_tile = cute.local_tile(
            weight,
            (self.channels_per_thread, self.width),
            (channel_group, 0),
        )
        weights.store(weight_tile.load().to(Float32))
        if cutlass.const_expr(initial_state is None and self.dtype.name == "fp32"):
            for history_offset in cutlass.range_constexpr(self.width - 1):
                history_time = time_start + history_offset - (self.width - 1)
                if history_time >= sequence_start:
                    for channel_offset in cutlass.range_constexpr(self.channels_per_thread):
                        history[channel_offset, history_offset] = x[
                            self.upcast_offset(batch),
                            self.upcast_offset(history_time),
                            channel + channel_offset,
                        ]
        else:
            self.initialize_history(
                history,
                x,
                initial_state,
                sequence,
                sequence_start,
                Int32(time_start),
                Int32(batch),
                Int32(channel_group),
                tokens,
            )

        for subtile in cutlass.range_constexpr(subtiles):
            tile_pipeline.consumer_wait(consumer_state)
            stage = consumer_state.index
            for slot in cutlass.range_constexpr(stage_tokens):
                time = time_start + subtile * stage_tokens + slot
                if time < tokens:
                    active_time = True
                    if cutlass.const_expr(cu_seqlens is not None):
                        # "==" skips the inactive-tail re-lookup; legal because the
                        # walk is unit-stride -- see NOTE [Boundary trigger forms].
                        if time == sequence_end:
                            sequence, sequence_start, sequence_end = sequence_bounds(
                                cu_seqlens,
                                Int32(time),
                            )
                            if time < sequence_end:
                                if cutlass.const_expr(initial_state is None):
                                    history.fill(self.dtype.cute_type(0.0))
                                else:
                                    self.initialize_history(
                                        history,
                                        x,
                                        initial_state,
                                        sequence,
                                        sequence_start,
                                        Int32(time),
                                        Int32(batch),
                                        Int32(channel_group),
                                        tokens,
                                    )
                        active_time = time < sequence_end
                    if active_time:
                        current = cute.make_rmem_tensor(
                            (self.channels_per_thread,),
                            self.dtype.cute_type,
                        )
                        if cutlass.const_expr(self.dtype.name == "fp32"):
                            for channel_offset in cutlass.range_constexpr(
                                self.channels_per_thread
                            ):
                                current[channel_offset] = sX[
                                    slot,
                                    tidx * self.channels_per_thread + channel_offset,
                                    stage,
                                ]
                        else:
                            current.store(sX_groups[((0, None, 0), (slot, tidx, stage))].load())
                        input_taps = self.load_input_taps(history, current)
                        value = (input_taps.load() * weights.load()).reduce(
                            cute.ReductionOp.ADD,
                            Float32(0.0),
                            reduction_profile=(None, 1),
                        )
                        incoming = cute.make_rmem_tensor(
                            (self.channels_per_thread,),
                            Float32,
                        )
                        if cutlass.const_expr(self.dtype.name == "fp32"):
                            for channel_offset in cutlass.range_constexpr(
                                self.channels_per_thread
                            ):
                                incoming[channel_offset] = sD[
                                    slot,
                                    tidx * self.channels_per_thread + channel_offset,
                                    stage,
                                ].to(Float32)
                        else:
                            incoming.store(
                                sD_groups[((0, None, 0), (slot, tidx, stage))].load().to(Float32)
                            )
                        grad_z = incoming.load() * self.d_activation(value)
                        for tap in cutlass.range_constexpr(self.width):
                            accumulators[(None, tap)].store(
                                accumulators[(None, tap)].load()
                                + grad_z * input_taps[(None, tap)].load()
                            )
                        self.advance_history(history, current)
            cute.arch.fence_view_async_shared()
            cute.arch.sync_warp()
            tile_pipeline.consumer_release(consumer_state)
            consumer_state.advance()

            if cutlass.const_expr(subtile + self.stages < subtiles) and warp_idx == 0:
                producer_state = self.issue_stage(
                    tile_pipeline,
                    producer_state,
                    tma_atom_x,
                    tXgX,
                    tXsX,
                    tma_atom_dy,
                    tDgD,
                    tDsD,
                    first_time_tile + Int32(subtile + self.stages),
                    Int32(channel_block),
                )

        for channel_offset in cutlass.range_constexpr(self.channels_per_thread):
            for tap in cutlass.range_constexpr(self.width):
                partials[batch, time_block, channel + channel_offset, tap] = accumulators[
                    channel_offset, tap
                ]

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        weight: cute.Tensor,
        grad_output: cute.Tensor,
        partials: cute.Tensor,
        cu_seqlens: cute.Tensor | None,
        initial_state: cute.Tensor | None,
        tokens: Int32,
        stream,
    ):
        """Build TMA descriptors and launch the boundary-aware staged specialization."""
        tma_atom_x, tma_tensor_x, tma_atom_dy, tma_tensor_dy = self.make_tma_atoms(
            x,
            grad_output,
            tokens,
            cu_seqlens is not None,
        )
        self.tma_kernel.set_name_prefix(self.get_name())
        self.tma_kernel(
            x,
            weight,
            grad_output,
            partials,
            cu_seqlens,
            initial_state,
            tma_atom_x,
            tma_tensor_x,
            tma_atom_dy,
            tma_tensor_dy,
            tokens,
        ).launch(
            grid=self.launch_grid(
                cute.ceil_div(tokens, self.times_per_block), x.shape[0], cu_seqlens
            ),
            block=(self.threads, 1, 1),
            stream=stream,
        )


class CausalConv1dSiluInitialStateGradient(ShortConvGradientKernel):
    """Differentiate causal history using its triangular output dependency.

    History position ``s`` contributes to output positions ``o <= s`` through
    weight tap ``s - o``. Each block computes that short sum for one sequence,
    history position, and channel group.
    """

    kernel_kind = "dstate"
    time_tiled = False

    def __init__(
        self,
        channels: int,
        width: int,
        config: ShortConvConfig,
        dtype: ShortConvDType,
        d_activation,
        grid: str,
        use_int64_offsets: bool = False,
    ):
        super().__init__(channels, width, config, dtype, d_activation, use_int64_offsets)
        self.work = _sequence_work(grid)
        # The tile grid launches a sequence's history positions back to back. Folding sequences
        # into grid.x with history on grid.y separates them by a pass over all sequences,
        # which is slower. Keep them adjacent by folding history into m:
        # m = channel_block + channel_blocks * history.
        self.fold_history = grid == "2d"

    def get_name(self) -> str:
        """Name the artifact without the runtime-bound sequence axis."""
        return f"{super().get_name()}_{self.work.schedule.grid}"

    @cute.kernel
    def kernel(
        self,
        x: cute.Tensor,
        weight: cute.Tensor,
        initial_state: cute.Tensor,
        grad_output: cute.Tensor,
        grad_initial_state: cute.Tensor,
        cu_seqlens: cute.Tensor | None,
        tokens: Int32,
        work: BoundWork,
    ):
        """Differentiate one history position and packed channel group."""
        thread_idx, _, _ = cute.arch.thread_idx()
        _, (channel_block, history_offset, sequence) = work.single_item()
        if cutlass.const_expr(self.fold_history):
            history_offset = channel_block // self.channel_blocks
            channel_block = channel_block % self.channel_blocks
        channel_group = channel_block * self.threads + thread_idx
        channel = channel_group * self.channels_per_thread

        batch, sequence_start, sequence_end = sequence_span(cu_seqlens, sequence, tokens)
        sequence_length = sequence_end - sequence_start

        if channel < self.channels:
            state_groups = cute.zipped_divide(initial_state, (1, self.channels_per_thread))
            dy_groups = cute.zipped_divide(grad_output, (1, self.channels_per_thread))
            dstate_groups = cute.zipped_divide(grad_initial_state, (1, self.channels_per_thread))
            weights = self.load_weights(weight, channel)

            gradient = cute.make_rmem_tensor((self.channels_per_thread,), Float32)
            gradient.fill(Float32(0.0))
            for output_offset in cutlass.range_constexpr(self.width - 1):
                if output_offset <= history_offset and output_offset < sequence_length:
                    products = cute.make_rmem_tensor(
                        (self.channels_per_thread, self.width), Float32
                    )
                    for tap in cutlass.range_constexpr(self.width):
                        input_offset = output_offset + tap - (self.width - 1)
                        input_value = cute.make_rmem_tensor((self.channels_per_thread,), Float32)
                        if input_offset >= 0:
                            input_value.store(
                                self.input_group(
                                    x, batch, sequence_start + input_offset, channel_group
                                )
                                .load()
                                .to(Float32)
                            )
                        else:
                            input_value.store(
                                load_history(
                                    state_groups,
                                    Int32(sequence),
                                    input_offset,
                                    Int32(0),
                                    channel_group,
                                    self.width,
                                )
                            )
                        products[(None, tap)].store(
                            input_value.load() * weights[(None, tap)].load()
                        )
                    value = products.load().reduce(
                        cute.ReductionOp.ADD,
                        Float32(0.0),
                        reduction_profile=(None, 1),
                    )
                    output_gradient = (
                        self.row_group(
                            dy_groups, batch, sequence_start + output_offset, tokens, channel_group
                        )
                        .load()
                        .to(Float32)
                    )
                    weight_tap = history_offset - output_offset
                    gradient.store(
                        gradient.load()
                        + output_gradient
                        * self.d_activation(value)
                        * weights[(None, weight_tap)].load()
                    )
            dstate_groups[
                (
                    (0, None),
                    (
                        self.upcast_offset(sequence) * (self.width - 1)
                        + self.upcast_offset(history_offset),
                        channel_group,
                    ),
                )
            ].store(gradient.load().to(self.dtype.cute_type))

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        weight: cute.Tensor,
        initial_state: cute.Tensor,
        grad_output: cute.Tensor,
        grad_initial_state: cute.Tensor,
        cu_seqlens: cute.Tensor | None,
        tokens: Int32,
        stream,
    ):
        """Launch the initial-state gradient specialization."""
        self.kernel.set_name_prefix(self.get_name())
        sequences = initial_state.shape[0] // (self.width - 1)
        work = self.work.bind(
            (self.channel_blocks * (self.width - 1), 1, sequences)
            if cutlass.const_expr(self.fold_history)
            else (self.channel_blocks, self.width - 1, sequences)
        )
        self.kernel(
            x,
            weight,
            initial_state,
            grad_output,
            grad_initial_state,
            cu_seqlens,
            tokens,
            work,
        ).launch(
            grid=work.grid(),
            block=(self.threads, 1, 1),
            stream=stream,
        )


def _fake_matrix(dtype: ShortConvDType, rows: int, columns: int):
    """Create a row-major fake tensor for one storage-dtype specialization."""
    return cute.runtime.make_fake_compact_tensor(
        dtype.cute_type,
        (rows, columns),
        stride_order=(1, 0),
        assumed_align=16,
    )


@jit_cache
def _compile_forward(
    channels: int,
    width: int,
    dtype: ShortConvDType,
    config: ShortConvConfig,
    input_alignment: int,
    packed: bool,
    has_initial_state: bool,
    activation: Activation,
    use_int64_offsets: bool = False,
    full_time_tiles: bool = False,
):
    """Compile forward with runtime batch, token, and sequence extents and input strides."""
    activation_fn = activation.forward
    operation = CausalConv1dSiluForward(
        channels,
        width,
        config,
        dtype,
        activation_fn,
        use_int64_offsets,
        full_time_tiles,
    )
    return compile_tvm_ffi(
        operation,
        _fake_input(dtype, channels, input_alignment, use_int64_offsets),
        _fake_matrix(dtype, channels, width),
        _fake_dynamic_rows(dtype, channels, use_int64_offsets),
        _fake_indices(packed),
        _fake_dynamic_rows(dtype, channels, use_int64_offsets) if has_initial_state else None,
        Int32(0),
    )


def tuned_config(dtype: ShortConvDType, *, packed: bool = False) -> ShortConvTunedConfig:
    """Resolve measured defaults from a compile-time storage descriptor."""
    match dtype.name:
        case "fp16":
            return ShortConvTunedConfig.default(torch.float16, packed=packed)
        case "bf16":
            return ShortConvTunedConfig.default(torch.bfloat16, packed=packed)
        case "fp32":
            return ShortConvTunedConfig.default(torch.float32, packed=packed)
        case _:
            raise ValueError(f"unsupported short-convolution dtype {dtype.name}")


def supports_tma(
    operation_type: type[ShortConvTmaKernel],
    config: ShortConvConfig,
    selected_config: ShortConvConfig | None,
    channels: int,
    width: int,
    capability: tuple[int, int],
) -> bool:
    """Return whether the target and static schedule support a TMA gradient kernel.

    TMA zero-fills out-of-bounds token rows, so any token count works; only the
    target capability and schedule's channel and stage divisibility matter.
    """
    return (
        capability >= _MINIMUM_TMA_CAPABILITY
        and config == selected_config
        and width > 1
        and channels % (config.threads * config.channels_per_thread) == 0
        and config.times_per_block % operation_type.tma_stage_tokens == 0
    )


def _input_gradient_uses_tma(
    dtype: ShortConvDType,
    config: ShortConvConfig,
    packed: bool,
    channels: int,
    width: int,
    capability: tuple[int, int],
) -> bool:
    """Return whether this specialization uses the staged input-gradient kernel."""
    return supports_tma(
        CausalConv1dSiluInputGradientTma,
        config,
        None
        if dtype.name == "fp32" and not packed
        else tuned_config(dtype, packed=packed).input_gradient,
        channels,
        width,
        capability,
    )


@jit_cache
def _compile_input_gradient(
    channels: int,
    width: int,
    dtype: ShortConvDType,
    config: ShortConvConfig,
    input_alignment: int,
    packed: bool,
    has_initial_state: bool,
    activation: Activation,
    capability: tuple[int, int],
    time_workers: int = 0,
    use_int64_offsets: bool = False,
):
    """Compile one static or explicitly persistent TMA input-gradient specialization.

    TMA requires a 16-byte input alignment; other inputs use the vector or general kernel.
    """
    derivative = activation.derivative
    use_tma = input_alignment == TMA_ALIGNMENT_BYTES and _input_gradient_uses_tma(
        dtype,
        config,
        packed,
        channels,
        width,
        capability,
    )
    if time_workers:
        assert use_tma and packed, (
            "persistent input-gradient scheduling requires a packed TMA specialization"
        )
    operation = (
        CausalConv1dSiluInputGradientTma(
            channels,
            width,
            config,
            dtype,
            derivative,
            time_workers,
            use_int64_offsets,
        )
        if use_tma
        else CausalConv1dSiluInputGradient(
            channels,
            width,
            config,
            dtype,
            derivative,
            use_int64_offsets,
        )
    )
    return compile_tvm_ffi(
        operation,
        _fake_input(dtype, channels, input_alignment, use_int64_offsets),
        _fake_matrix(dtype, channels, width),
        _fake_dynamic_rows(dtype, channels, use_int64_offsets),
        _fake_dynamic_rows(dtype, channels, use_int64_offsets),
        _fake_indices(packed),
        _fake_dynamic_rows(dtype, channels, use_int64_offsets) if has_initial_state else None,
        Int32(0),
    )


@jit_cache
def _compile_weight_gradient(
    channels: int,
    width: int,
    dtype: ShortConvDType,
    config: ShortConvConfig,
    input_alignment: int,
    packed: bool,
    has_initial_state: bool,
    activation: Activation,
    capability: tuple[int, int],
    use_int64_offsets: bool = False,
):
    """Compile weight gradients with runtime batch, token, and partial extents.

    TMA requires a 16-byte input alignment; other inputs use the vector or general kernel.
    """
    derivative = activation.derivative
    sym_offset = cute.sym_int64 if use_int64_offsets else cute.sym_int32
    partials = cute.runtime.make_fake_compact_tensor(
        Float32,
        (sym_offset(), sym_offset(), channels, width),
        stride_order=(3, 2, 1, 0),
        assumed_align=16,
    )
    use_tma = input_alignment == TMA_ALIGNMENT_BYTES and supports_tma(
        CausalConv1dSiluWeightGradientPartialsTma,
        config,
        tuned_config(dtype, packed=packed).weight_gradient,
        channels,
        width,
        capability,
    )
    operation_type = (
        CausalConv1dSiluWeightGradientPartialsTma
        if use_tma
        else CausalConv1dSiluWeightGradientPartials
    )
    operation = operation_type(
        channels,
        width,
        config,
        dtype,
        derivative,
        use_int64_offsets,
    )
    return compile_tvm_ffi(
        operation,
        _fake_input(dtype, channels, input_alignment, use_int64_offsets),
        _fake_matrix(dtype, channels, width),
        _fake_dynamic_rows(dtype, channels, use_int64_offsets),
        partials,
        _fake_indices(packed),
        _fake_dynamic_rows(dtype, channels, use_int64_offsets) if has_initial_state else None,
        Int32(0),
    )


@jit_cache
def _compile_initial_state_gradient(
    channels: int,
    width: int,
    dtype: ShortConvDType,
    threads: int,
    channels_per_thread: int,
    input_alignment: int,
    packed: bool,
    activation: Activation,
    grid: str,
    use_int64_offsets: bool = False,
):
    """Compile one initial-state gradient specialization."""
    derivative = activation.derivative
    config = ShortConvConfig(threads, channels_per_thread, times_per_block=1)
    operation = CausalConv1dSiluInitialStateGradient(
        channels,
        width,
        config,
        dtype,
        derivative,
        grid,
        use_int64_offsets,
    )
    return compile_tvm_ffi(
        operation,
        _fake_input(dtype, channels, input_alignment, use_int64_offsets),
        _fake_matrix(dtype, channels, width),
        _fake_dynamic_rows(dtype, channels, use_int64_offsets),
        _fake_dynamic_rows(dtype, channels, use_int64_offsets),
        _fake_dynamic_rows(dtype, channels, use_int64_offsets),
        _fake_indices(packed),
        Int32(0),
    )


def _validate_channel_contiguous_input(x: torch.Tensor) -> None:
    """Validate the read-only input without constraining outer strides."""
    if x.dtype not in SHORT_CONV_DTYPES or not x.is_cuda or x.stride(-1) != 1:
        raise ValueError("x must be a CUDA FP16, BF16, or FP32 tensor with contiguous channels")


def _validate_inputs(
    x: torch.Tensor,
    weight: torch.Tensor,
    cu_seqlens: torch.Tensor | None = None,
    initial_state: torch.Tensor | None = None,
) -> None:
    """Validate the shared training, tuning, and paged-prefill tensor contract."""
    if x.ndim != 3:
        raise ValueError(f"x must have shape [B, T, C], got {tuple(x.shape)}")
    if x.shape[0] < 1 or x.shape[1] < 1 or x.shape[2] < 1:
        raise ValueError(f"x must have positive B, T, and C dimensions, got {tuple(x.shape)}")
    _validate_channel_contiguous_input(x)
    if weight.ndim != 2 or weight.shape[0] != x.shape[2] or weight.shape[1] < 1:
        raise ValueError(
            f"weight must have shape [C, W] with W positive, got {tuple(weight.shape)}"
        )
    if weight.dtype != x.dtype or weight.device != x.device or not weight.is_contiguous():
        raise ValueError("weight must match x dtype and be contiguous on x.device")
    if cu_seqlens is not None:
        if x.shape[0] != 1:
            raise ValueError("packed cu_seqlens require x to have batch size 1")
        if cu_seqlens.ndim != 1 or cu_seqlens.shape[0] < 2:
            raise ValueError("cu_seqlens must have shape [num_sequences + 1]")
        if (
            cu_seqlens.dtype != torch.int32
            or cu_seqlens.device != x.device
            or not cu_seqlens.is_contiguous()
        ):
            raise ValueError("cu_seqlens must be contiguous CUDA int32 on x.device")
    if initial_state is not None:
        state_sequences = x.shape[0] if cu_seqlens is None else cu_seqlens.shape[0] - 1
        expected_state = (state_sequences, weight.shape[1] - 1, x.shape[2])
        if initial_state.shape != expected_state:
            raise ValueError(
                f"initial_state must have shape {expected_state}, got {tuple(initial_state.shape)}"
            )
        if (
            initial_state.dtype != x.dtype
            or initial_state.device != x.device
            or not initial_state.is_contiguous()
        ):
            raise ValueError("initial_state must match x dtype and be contiguous on x.device")


def _validate_state_pool(x: torch.Tensor, weight: torch.Tensor, state: torch.Tensor) -> None:
    """Validate a mutable history pool of compact, non-overlapping ``[W - 1, C]`` slots."""
    channels = x.shape[-1]
    if state.dtype != x.dtype or state.device != x.device:
        raise ValueError("state must match x dtype and be on x.device")
    if state.stride()[1:] != (channels, 1):
        raise ValueError("state must be contiguous within each [W - 1, C] slot")
    if state.stride(0) < (weight.shape[1] - 1) * channels:
        raise ValueError("state slots must not overlap")


def _validate_sequence_vector(
    x: torch.Tensor,
    tensor: torch.Tensor | None,
    sequences: int,
    dtype: torch.dtype,
    name: str,
) -> None:
    """Validate an optional contiguous per-sequence vector on ``x.device``."""
    if tensor is not None and (
        tensor.shape != (sequences,)
        or tensor.dtype != dtype
        or tensor.device != x.device
        or not tensor.is_contiguous()
    ):
        dtype_name = str(dtype).removeprefix("torch.")
        raise ValueError(
            f"{name} must be contiguous {dtype_name} with shape ({sequences},) on x.device"
        )


def _validate_decode_inputs(
    x: torch.Tensor,
    weight: torch.Tensor,
    state: torch.Tensor,
    state_indices: torch.Tensor | None,
    has_initial_state: torch.Tensor | None = None,
) -> None:
    """Validate the one-token in-place decode tensor contract."""
    if x.ndim != 2:
        raise ValueError(f"x must have shape [num_sequences, C], got {tuple(x.shape)}")
    if x.shape[0] < 1 or x.shape[1] < 1:
        raise ValueError(
            f"x must have positive sequence and channel dimensions, got {tuple(x.shape)}"
        )
    _validate_channel_contiguous_input(x)
    if weight.ndim != 2 or weight.shape[0] != x.shape[1] or weight.shape[1] < 2:
        raise ValueError(
            f"weight must have shape [{x.shape[1]}, W] with W >= 2, got {tuple(weight.shape)}"
        )
    if weight.dtype != x.dtype or weight.device != x.device or not weight.is_contiguous():
        raise ValueError("weight must match x dtype and be contiguous on x.device")

    sequences, channels = x.shape
    slots = sequences if state_indices is None else (state.shape[0] if state.ndim == 3 else -1)
    expected_state = (slots, weight.shape[1] - 1, channels)
    if slots < 1 or state.ndim != 3 or state.shape != expected_state:
        raise ValueError(f"state must have shape {expected_state}, got {tuple(state.shape)}")
    _validate_state_pool(x, weight, state)
    _validate_sequence_vector(x, state_indices, sequences, torch.int32, "state_indices")
    _validate_sequence_vector(x, has_initial_state, sequences, torch.bool, "has_initial_state")


def _validate_spec_decode_inputs(
    x: torch.Tensor,
    weight: torch.Tensor,
    state: torch.Tensor,
    state_indices: torch.Tensor | None,
    cu_seqlens: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
    activation: str | None,
) -> None:
    """Validate the speculative verify-row tensor contract."""
    if x.ndim != 2 or x.shape[1] < 1:
        raise ValueError(f"x must have shape [T, C], got {tuple(x.shape)}")
    _validate_channel_contiguous_input(x)
    channels = x.shape[1]
    if weight.ndim != 2 or weight.shape[0] != channels or weight.shape[1] < 2:
        raise ValueError(
            f"weight must have shape [{channels}, W] with W >= 2, got {tuple(weight.shape)}"
        )
    if weight.dtype != x.dtype or weight.device != x.device or not weight.is_contiguous():
        raise ValueError("weight must match x dtype and be contiguous on x.device")
    if activation not in (None, "silu"):
        raise ValueError("speculative decode supports activation None or 'silu'")
    if (
        cu_seqlens.ndim != 1
        or cu_seqlens.shape[0] < 2
        or cu_seqlens.dtype != torch.int32
        or cu_seqlens.device != x.device
        or not cu_seqlens.is_contiguous()
    ):
        raise ValueError("cu_seqlens must be contiguous CUDA int32 with shape [N + 1]")
    sequences = cu_seqlens.shape[0] - 1
    if (
        state_indices is None
        or state_indices.shape != (sequences,)
        or state_indices.dtype != torch.int32
        or state_indices.device != x.device
    ):
        raise ValueError(f"speculative decode needs int32 state_indices with shape ({sequences},)")
    _validate_sequence_vector(
        x, num_accepted_tokens, sequences, torch.int32, "num_accepted_tokens"
    )
    if state.ndim != 3 or state.shape[2] != channels or state.shape[1] < weight.shape[1] - 1:
        raise ValueError(
            f"state must have shape [num_slots, L, {channels}] with L >= {weight.shape[1] - 1}, "
            f"got {tuple(state.shape)}"
        )
    if state.dtype != x.dtype or state.device != x.device:
        raise ValueError("state must match x dtype and be on x.device")
    if state.stride()[1:] != (channels, 1) or state.stride(0) < state.shape[1] * channels:
        raise ValueError(
            "state must be contiguous within each [L, C] slot and slots must not overlap"
        )


def _validate_paged_inputs(
    x: torch.Tensor,
    weight: torch.Tensor,
    state: torch.Tensor,
    state_indices: torch.Tensor,
    has_initial_state: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
) -> None:
    """Validate multi-token convolution over a mutable paged history pool."""
    _validate_inputs(x, weight, cu_seqlens)
    if weight.shape[1] < 2:
        raise ValueError("paged causal convolution requires W >= 2; width one carries no history")

    sequences = x.shape[0] if cu_seqlens is None else cu_seqlens.shape[0] - 1
    channels = x.shape[2]
    expected_tail = (weight.shape[1] - 1, channels)
    if state.ndim != 3 or state.shape[1:] != expected_tail or state.shape[0] < 1:
        raise ValueError(
            f"state must have shape [num_slots, {expected_tail[0]}, {channels}], "
            f"got {tuple(state.shape)}"
        )
    _validate_state_pool(x, weight, state)
    _validate_sequence_vector(x, state_indices, sequences, torch.int32, "state_indices")
    _validate_sequence_vector(x, has_initial_state, sequences, torch.bool, "has_initial_state")


def _needs_int64(x: torch.Tensor, *tensors: torch.Tensor | None) -> bool:
    """Return whether a ``[B, T, C]`` launch needs 64-bit offsets and ABI fields."""
    # The flattened row count is itself an ABI field, not just an address bound.
    return x.shape[0] * x.shape[1] > 2**31 - 1 or requires_int64_abi(x, *tensors)


def _aligned(tensor: torch.Tensor) -> torch.Tensor:
    """Materialize the uncommon contiguous view that misses the launcher ABI alignment."""
    return tensor if tensor.data_ptr() % 16 == 0 else tensor.clone()


def _input_alignment(x: torch.Tensor, config: ShortConvConfig, *, tma: bool = False) -> int:
    """Select the widest input signature ``x`` satisfies in place, in bytes.

    Candidates are TMA's 16 bytes when ``tma`` is set, then one channel group's vector
    width, then the element size, which every channel-contiguous view satisfies.
    """
    vector = min(TMA_ALIGNMENT_BYTES, config.channels_per_thread * x.element_size())
    for alignment in (TMA_ALIGNMENT_BYTES, vector) if tma else (vector,):
        if tensor_supports_contiguous_dim(x, alignment_bytes=alignment):
            return alignment
    return x.element_size()


def _full_time_tiles(tokens: int, config: ShortConvConfig, *, packed: bool) -> bool:
    """Whether a dense forward can skip tail bounds because every time tile is full.

    Packed tiles always bound by the runtime endpoint, so packed launches never key on T.
    """
    return not packed and tokens % config.times_per_block == 0


def _launch_forward(
    x: torch.Tensor,
    weight: torch.Tensor,
    config: ShortConvConfig,
    cu_seqlens: torch.Tensor | None = None,
    initial_state: torch.Tensor | None = None,
    *,
    activation: str | None,
) -> torch.Tensor:
    """Allocate a contiguous output and launch the compiled forward on ``x`` in place."""
    resolved_activation = resolve_activation(activation)
    weight = _aligned(weight)
    if initial_state is not None:
        initial_state = _aligned(initial_state)
    batches, tokens, channels = x.shape
    width = weight.shape[1]
    dtype = SHORT_CONV_DTYPES[x.dtype]
    output = x.new_empty(x.shape)
    compiled = _compile_forward(
        channels,
        width,
        dtype,
        config,
        _input_alignment(x, config),
        cu_seqlens is not None,
        initial_state is not None,
        resolved_activation,
        _needs_int64(x, weight, output, initial_state),
        _full_time_tiles(tokens, config, packed=cu_seqlens is not None),
    )
    compiled(
        x,
        weight,
        output.view(batches * tokens, channels),
        cu_seqlens,
        None if initial_state is None else initial_state.flatten(0, 1),
        tokens,
    )
    return output


def _launch_backward(
    x: torch.Tensor,
    weight: torch.Tensor,
    grad_output: torch.Tensor,
    input_config: ShortConvConfig,
    weight_config: ShortConvConfig,
    cu_seqlens: torch.Tensor | None = None,
    initial_state: torch.Tensor | None = None,
    compute_initial_state_grad: bool = True,
    *,
    persistent_tma_input_gradient: bool = False,
    activation: str | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Launch configured gradient kernels on ``x`` in place and reduce FP32 partials.

    ``grad_x`` is a fresh contiguous tensor whatever the input strides; autograd routes it
    back through any view that produced ``x``.
    """
    resolved_activation = resolve_activation(activation)
    weight = _aligned(weight)
    if initial_state is not None:
        initial_state = _aligned(initial_state)
    batches, tokens, channels = x.shape
    width = weight.shape[1]
    packed = cu_seqlens is not None
    dtype = SHORT_CONV_DTYPES[x.dtype]
    properties = get_device_properties(x.device)
    capability = (properties.major, properties.minor)
    input_uses_tma = _input_gradient_uses_tma(
        dtype, input_config, packed, channels, width, capability
    )
    if persistent_tma_input_gradient and not (packed and input_uses_tma):
        raise ValueError("persistent TMA input gradients require a packed staged specialization")
    input_alignment = _input_alignment(x, input_config, tma=input_uses_tma)
    input_time_workers = 0
    if persistent_tma_input_gradient:
        if input_alignment != TMA_ALIGNMENT_BYTES:
            raise ValueError(
                "persistent TMA input gradients require x's base and outer strides to be "
                f"{TMA_ALIGNMENT_BYTES}-byte aligned"
            )
        input_time_workers = _persistent_tma_dx_workers(channels, input_config, x.device)
    grad_output = _aligned(grad_output.contiguous())
    grad_x = x.new_empty(x.shape)
    _compile_input_gradient(
        channels,
        width,
        dtype,
        input_config,
        input_alignment,
        packed,
        initial_state is not None,
        resolved_activation,
        capability,
        input_time_workers,
        _needs_int64(x, weight, grad_output, grad_x, initial_state),
    )(
        x,
        weight,
        grad_output.view(batches * tokens, channels),
        grad_x.view(batches * tokens, channels),
        cu_seqlens,
        None if initial_state is None else initial_state.flatten(0, 1),
        tokens,
    )

    num_time_blocks = cdiv(tokens, weight_config.times_per_block)
    if initial_state is None or not compute_initial_state_grad:
        grad_initial_state = None
    elif width == 1:
        grad_initial_state = torch.zeros_like(initial_state)
    else:
        grad_initial_state = torch.empty_like(initial_state)
    partials = torch.empty(
        (batches, num_time_blocks, channels, width),
        dtype=torch.float32,
        device=x.device,
    )
    _compile_weight_gradient(
        channels,
        width,
        dtype,
        weight_config,
        _input_alignment(x, weight_config, tma=True),
        packed,
        initial_state is not None,
        resolved_activation,
        capability,
        _needs_int64(x, weight, grad_output, partials, initial_state),
    )(
        x,
        weight,
        grad_output.view(batches * tokens, channels),
        partials,
        cu_seqlens,
        None if initial_state is None else initial_state.flatten(0, 1),
        tokens,
    )
    if grad_initial_state is not None and width > 1:
        _compile_initial_state_gradient(
            channels,
            width,
            dtype,
            input_config.threads,
            input_config.channels_per_thread,
            _input_alignment(x, input_config),
            packed,
            resolved_activation,
            _sequence_grid(initial_state.shape[0]),
            _needs_int64(x, weight, grad_output, initial_state, grad_initial_state),
        )(
            x,
            weight,
            initial_state.flatten(0, 1),
            grad_output.view(batches * tokens, channels),
            grad_initial_state.flatten(0, 1),
            cu_seqlens,
            tokens,
        )
    return grad_x, partials.sum(dim=(0, 1)).to(x.dtype), grad_initial_state


def _compatible_config(config: ShortConvConfig, channels: int) -> ShortConvConfig:
    """Adapt the packed channel width while preserving the tuned schedule."""
    channels_per_thread = 1
    for divisor in range(config.channels_per_thread, 1, -1):
        if config.channels_per_thread % divisor == 0 and channels % divisor == 0:
            channels_per_thread = divisor
            break
    return ShortConvConfig(config.threads, channels_per_thread, config.times_per_block)


def _default_decode_config(x: torch.Tensor, width: int, activation: str | None) -> ShortConvConfig:
    """Select the measured one-token schedule for the active architecture."""
    default = ShortConvTunedConfig.default(x.dtype).forward
    if x.dtype is torch.bfloat16 and width == 4 and activation == "silu":
        major = get_device_properties(x.device).major
        if major == 9:
            # Narrower channel ownership gives Qwen's small H100 decode grids more CTAs.
            default = ShortConvConfig(
                default.threads,
                1 if x.shape[0] <= 8 else 2,
                default.times_per_block,
            )
        elif major == 10 and x.shape[0] <= 256 and x.shape[1] in (768, 1536, 3072, 6144):
            local_heads = x.shape[1] // (3 * 128)
            sequence_heads = x.shape[0] * local_heads
            default = ShortConvConfig(
                default.threads,
                1 if sequence_heads <= 128 else 2,
                default.times_per_block,
            )
    return _compatible_config(default, x.shape[1])


def _candidate_configs(
    kind: str,
    channels: int,
    dtype: torch.dtype = torch.bfloat16,
    *,
    packed: bool = False,
) -> tuple[ShortConvConfig, ...]:
    """Return the focused schedule space used by the explicit tuning flow."""
    defaults = ShortConvTunedConfig.default(dtype, packed=packed)
    if kind == "forward":
        default = defaults.forward
        candidates = (
            ShortConvConfig(64, 4, 8),
            ShortConvConfig(128, 2, 8),
            ShortConvConfig(128, 4, 4),
            ShortConvConfig(128, 4, 8),
            ShortConvConfig(128, 4, 16),
            ShortConvConfig(256, 4, 8),
        )
    elif kind == "input_gradient":
        default = defaults.input_gradient
        candidates = (
            ShortConvConfig(64, 4, 8),
            ShortConvConfig(128, 2, 8),
            ShortConvConfig(128, 4, 6),
            ShortConvConfig(128, 4, 8),
            ShortConvConfig(128, 4, 10),
            ShortConvConfig(128, 4, 12),
            ShortConvConfig(256, 4, 8),
        )
    elif kind == "weight_gradient":
        default = defaults.weight_gradient
        candidates = (
            ShortConvConfig(64, 4, 128),
            ShortConvConfig(128, 2, 64),
            ShortConvConfig(128, 4, 32),
            ShortConvConfig(128, 4, 64),
            ShortConvConfig(128, 4, 128),
            ShortConvConfig(256, 4, 128),
        )
    else:  # pragma: no cover - internal callers use the literals above.
        raise ValueError(f"unknown short-convolution kernel kind {kind!r}")
    candidates = (*candidates, _compatible_config(default, channels))
    return tuple(
        dict.fromkeys(
            config for config in candidates if channels % config.channels_per_thread == 0
        )
    )


def tune_causal_conv1d(
    x: torch.Tensor,
    weight: torch.Tensor,
    grad_output: torch.Tensor,
    *,
    activation: str | None = None,
    cu_seqlens: torch.Tensor | None = None,
    initial_state: torch.Tensor | None = None,
    forward_configs: Iterable[ShortConvConfig] | None = None,
    input_grad_configs: Iterable[ShortConvConfig] | None = None,
    weight_grad_configs: Iterable[ShortConvConfig] | None = None,
    parallel_compile: bool = True,
) -> ShortConvTunedConfig:
    """Compile and benchmark forward, input-gradient, and weight-gradient schedules.

    Width is an operation parameter and is specialized but not autotuned. Packed
    offsets, activation, and initial state use the same inputs accepted by the public
    operation. Pass the result to :func:`causal_conv1d` as
    ``kernel_options=tuned.kernel_options()``.
    Tuning uses the shared CuTeDSL ``tune`` flow: cached variants compile in
    parallel and execute sequentially under the vetted Inductor GPU benchmarker.
    """
    resolved_activation = resolve_activation(activation)
    # Script-defined (__main__) activations cannot be pickled into the fresh
    # compiler driver; compile those candidates in this process instead.
    parallel_compile = parallel_compile and resolved_activation.crosses_process_boundary
    _validate_inputs(x, weight, cu_seqlens, initial_state)
    if grad_output.shape != x.shape or grad_output.dtype != x.dtype:
        raise ValueError("grad_output must match x shape and dtype")
    if grad_output.device != x.device or not grad_output.is_contiguous():
        raise ValueError("grad_output must be contiguous on x.device")

    weight, grad_output = _aligned(weight), _aligned(grad_output)
    if initial_state is not None:
        initial_state = _aligned(initial_state)
    batches, tokens, channels = x.shape
    width = weight.shape[1]
    dtype = SHORT_CONV_DTYPES[x.dtype]
    properties = get_device_properties(x.device)
    capability = (properties.major, properties.minor)
    packed = cu_seqlens is not None
    grad_matrix = grad_output.view(batches * tokens, channels)
    kernel_initial_state = None if width == 1 else initial_state
    state_matrix = None if kernel_initial_state is None else kernel_initial_state.flatten(0, 1)
    use_int64_offsets = _needs_int64(x, weight, grad_output, state_matrix)

    forward_candidates = tuple(
        _candidate_configs("forward", channels, x.dtype, packed=packed)
        if forward_configs is None
        else forward_configs
    )
    for config in forward_candidates:
        _validate_config(config, channels, "forward_configs")
    forward_output = x.new_empty(batches * tokens, channels)
    forward = tune(
        forward_candidates,
        _compile_forward,
        lambda compiled, _config: compiled(
            x,
            weight,
            forward_output,
            cu_seqlens,
            state_matrix,
            tokens,
        ),
        compile_call=lambda config: (
            channels,
            width,
            dtype,
            config,
            _input_alignment(x, config),
            packed,
            kernel_initial_state is not None,
            resolved_activation,
            use_int64_offsets,
            _full_time_tiles(tokens, config, packed=packed),
        ),
        parallel_compile=parallel_compile,
    )

    input_candidates = tuple(
        _candidate_configs("input_gradient", channels, x.dtype, packed=packed)
        if input_grad_configs is None
        else input_grad_configs
    )
    for config in input_candidates:
        _validate_config(config, channels, "input_grad_configs")
    grad_x = x.new_empty(batches * tokens, channels)
    input_gradient = tune(
        input_candidates,
        _compile_input_gradient,
        lambda compiled, _config: compiled(
            x, weight, grad_matrix, grad_x, cu_seqlens, state_matrix, tokens
        ),
        compile_call=lambda config: (
            channels,
            width,
            dtype,
            config,
            _input_alignment(
                x,
                config,
                tma=_input_gradient_uses_tma(dtype, config, packed, channels, width, capability),
            ),
            packed,
            kernel_initial_state is not None,
            resolved_activation,
            capability,
            0,
            use_int64_offsets,
        ),
        parallel_compile=parallel_compile,
    )

    weight_candidates = tuple(
        _candidate_configs("weight_gradient", channels, x.dtype, packed=packed)
        if weight_grad_configs is None
        else weight_grad_configs
    )
    for config in weight_candidates:
        _validate_config(config, channels, "weight_grad_configs")
    partials = {
        config: torch.empty(
            batches,
            cdiv(tokens, config.times_per_block),
            channels,
            width,
            dtype=torch.float32,
            device=x.device,
        )
        for config in weight_candidates
    }
    weight_gradient = tune(
        weight_candidates,
        _compile_weight_gradient,
        lambda compiled, config: compiled(
            x,
            weight,
            grad_matrix,
            partials[config],
            cu_seqlens,
            state_matrix,
            tokens,
        ),
        compile_call=lambda config: (
            channels,
            width,
            dtype,
            config,
            _input_alignment(x, config, tma=True),
            packed,
            kernel_initial_state is not None,
            resolved_activation,
            capability,
            use_int64_offsets or requires_int64_abi(partials[config]),
        ),
        parallel_compile=parallel_compile,
    )
    return ShortConvTunedConfig(forward, input_gradient, weight_gradient)


def _fake_dynamic_rows(dtype: ShortConvDType, columns: int, use_int64_offsets: bool = False):
    """Create a row-major fake tensor whose row count binds at launch."""
    return cute.runtime.make_fake_compact_tensor(
        dtype.cute_type,
        (cute.sym_int64() if use_int64_offsets else cute.sym_int32(), columns),
        stride_order=(1, 0),
        assumed_align=16,
    )


def _fake_input(
    dtype: ShortConvDType,
    channels: int,
    alignment: int,
    use_int64_offsets: bool = False,
    *,
    outer_modes: int = 2,
):
    """Create read-only input with contiguous channels and runtime outer extents and strides.

    ``alignment`` bytes bound the base and every outer stride: the TMA or vector width for
    fast paths, or the element size for the general path, whose loads stay scalar.
    """
    sym_int = cute.sym_int64 if use_int64_offsets else cute.sym_int32
    return make_fake_strided_tensor(
        dtype.cute_type,
        (*(sym_int() for _ in range(outer_modes)), channels),
        stride_divisibility=alignment * 8 // dtype.cute_type.width,
        assumed_align=alignment,
        use_int64_strides=use_int64_offsets,
    )


def _fake_indices(enabled: bool):
    """Create runtime-bound int32 routing or packed-boundary storage."""
    if not enabled:
        return None
    return cute.runtime.make_fake_compact_tensor(
        Int32,
        (cute.sym_int32(),),
        stride_order=(0,),
        assumed_align=4,
    )


def _fake_decode_state(dtype: ShortConvDType, width: int, channels: int):
    """Create a state pool with a dynamic slot stride and compact slot contents."""
    return cute.runtime.make_fake_tensor(
        dtype.cute_type,
        (cute.sym_int32(), width - 1, channels),
        stride=(
            cute.sym_int64(),
            channels,
            1,
        ),
        assumed_align=16,
    )


def _fake_has_initial_state(enabled: bool):
    """Create a runtime-bound fresh-slot mask or preserve the all-resumed specialization."""
    if not enabled:
        return None
    return cute.runtime.make_fake_compact_tensor(
        cutlass.Boolean,
        (cute.sym_int32(),),
        stride_order=(0,),
        assumed_align=1,
    )


@jit_cache
def _compile_paged_forward(
    channels: int,
    width: int,
    dtype: ShortConvDType,
    config: ShortConvConfig,
    input_alignment: int,
    packed: bool,
    use_has_initial_state: bool,
    activation: Activation,
    use_int64_offsets: bool = False,
):
    """Compile paged forward with runtime batch, token, and sequence counts and input strides."""
    operation = CausalConv1dPagedForward(
        channels,
        width,
        config,
        dtype,
        activation.forward,
        use_int64_offsets,
    )
    return compile_tvm_ffi(
        operation,
        _fake_input(dtype, channels, input_alignment, use_int64_offsets),
        _fake_matrix(dtype, channels, width),
        _fake_dynamic_rows(dtype, channels, use_int64_offsets),
        _fake_indices(packed),
        _fake_decode_state(dtype, width, channels),
        _fake_indices(True),
        _fake_has_initial_state(use_has_initial_state),
        Int32(0),
    )


@jit_cache
def _compile_paged_state_update(
    channels: int,
    width: int,
    dtype: ShortConvDType,
    config: ShortConvConfig,
    input_alignment: int,
    packed: bool,
    use_has_initial_state: bool,
    grid: str,
    use_int64_offsets: bool = False,
):
    """Compile paged state updates with runtime token and sequence counts and input strides."""
    operation = CausalConv1dPagedStateUpdate(
        channels,
        width,
        config,
        dtype,
        grid,
        use_int64_offsets,
    )
    return compile_tvm_ffi(
        operation,
        _fake_input(dtype, channels, input_alignment, use_int64_offsets),
        _fake_decode_state(dtype, width, channels),
        _fake_indices(True),
        _fake_has_initial_state(use_has_initial_state),
        _fake_indices(packed),
        Int32(0),
    )


@jit_cache
def _compile_decode(
    channels: int,
    width: int,
    dtype: ShortConvDType,
    config: ShortConvConfig,
    input_alignment: int,
    paged: bool,
    activation: Activation,
    grid: str,
    use_has_initial_state: bool = False,
):
    """Compile one decode specialization, shared across batch sizes and pool depths."""
    bound = _decode_launch_bound(
        width, dtype, config, input_alignment, activation, use_has_initial_state
    )
    operation = CausalConv1dSiluDecode(
        channels, width, config, dtype, activation.forward, grid, use_has_initial_state, bound
    )
    return compile_tvm_ffi(
        operation,
        _fake_input(dtype, channels, input_alignment, outer_modes=1),
        _fake_matrix(dtype, channels, width),
        _fake_dynamic_rows(dtype, channels),
        _fake_decode_state(dtype, width, channels),
        _fake_indices(paged),
        _fake_has_initial_state(use_has_initial_state),
    )


def _launch_decode(
    x: torch.Tensor,
    weight: torch.Tensor,
    state: torch.Tensor,
    config: ShortConvConfig,
    state_indices: torch.Tensor | None,
    *,
    activation: str | None,
    has_initial_state: torch.Tensor | None = None,
) -> torch.Tensor:
    """Allocate a contiguous output and launch the compiled decode on ``x`` in place."""
    resolved_activation = resolve_activation(activation)
    weight = _aligned(weight)
    if state.data_ptr() % 16 != 0:
        raise ValueError("state storage must be 16-byte aligned for the in-place advance")
    channels = x.shape[1]
    width = weight.shape[1]
    _validate_config(config, channels, "forward_config")
    dtype = SHORT_CONV_DTYPES[x.dtype]
    output = x.new_empty(x.shape)
    compiled = _compile_decode(
        channels,
        width,
        dtype,
        # Decode has no time tile, so the caller's tile size stays out of the compile key.
        ShortConvConfig(config.threads, config.channels_per_thread, 1),
        _input_alignment(x, config),
        state_indices is not None,
        resolved_activation,
        _sequence_grid(x.shape[0]),
        has_initial_state is not None,
    )
    compiled(x, weight, output, state, state_indices, has_initial_state)
    return output


def _launch_paged_forward(
    x: torch.Tensor,
    weight: torch.Tensor,
    state: torch.Tensor,
    state_indices: torch.Tensor,
    has_initial_state: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    config: ShortConvConfig,
    *,
    activation: str | None,
) -> torch.Tensor:
    """Run paged prefill and advance selected history slots in place."""
    resolved_activation = resolve_activation(activation)
    weight = _aligned(weight)
    if state.data_ptr() % 16 != 0:
        raise ValueError("state storage must be 16-byte aligned for the in-place advance")
    batches, tokens, channels = x.shape
    width = weight.shape[1]
    packed = cu_seqlens is not None
    _validate_config(config, channels, "forward_config")
    dtype = SHORT_CONV_DTYPES[x.dtype]
    output = x.new_empty(x.shape)
    use_int64_offsets = _needs_int64(x, output)
    # Both kernels share channel ownership, so they read x through one signature.
    input_alignment = _input_alignment(x, config)
    _compile_paged_forward(
        channels,
        width,
        dtype,
        config,
        input_alignment,
        packed,
        has_initial_state is not None,
        resolved_activation,
        use_int64_offsets,
    )(
        x,
        weight,
        output.view(batches * tokens, channels),
        cu_seqlens,
        state,
        state_indices,
        has_initial_state,
        tokens,
    )
    _compile_paged_state_update(
        channels,
        width,
        dtype,
        ShortConvConfig(config.threads, config.channels_per_thread, 1),
        input_alignment,
        packed,
        has_initial_state is not None,
        _sequence_grid(state_indices.shape[0]),
        use_int64_offsets,
    )(
        x,
        state,
        state_indices,
        has_initial_state,
        cu_seqlens,
        tokens,
    )
    return output


def _cute_short_conv_fwd_cuda(
    x: torch.Tensor,
    weight: torch.Tensor,
    cu_seqlens: torch.Tensor | None = None,
    initial_state: torch.Tensor | None = None,
    *,
    activation: str | None = None,
) -> torch.Tensor:
    """Launch the tuned K3 defaults through the lean production schema."""
    return _launch_forward(
        x,
        weight,
        ShortConvTunedConfig.default(x.dtype).forward,
        cu_seqlens,
        initial_state,
        activation=activation,
    )


torch.library.impl("attn_gym::_cute_short_conv_fwd", "CUDA", _cute_short_conv_fwd_cuda)


@torch.library.register_fake("attn_gym::_cute_short_conv_fwd")
def _default_forward_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    cu_seqlens: torch.Tensor | None = None,
    initial_state: torch.Tensor | None = None,
    *,
    activation: str | None = None,
) -> torch.Tensor:
    del weight, cu_seqlens, initial_state, activation
    return x.new_empty(x.shape)


def _cute_short_conv_paged_fwd_cuda(
    x: torch.Tensor,
    weight: torch.Tensor,
    state: torch.Tensor,
    state_indices: torch.Tensor,
    has_initial_state: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    *,
    activation: str | None = None,
) -> torch.Tensor:
    """Launch paged prefill with the tuned forward defaults."""
    _validate_paged_inputs(x, weight, state, state_indices, has_initial_state, cu_seqlens)
    default = ShortConvTunedConfig.default(x.dtype, packed=cu_seqlens is not None).forward
    config = _compatible_config(default, x.shape[2])
    return _launch_paged_forward(
        x,
        weight,
        state,
        state_indices,
        has_initial_state,
        cu_seqlens,
        config,
        activation=activation,
    )


torch.library.impl("attn_gym::_cute_short_conv_paged_fwd", "CUDA", _cute_short_conv_paged_fwd_cuda)


@torch.library.register_fake("attn_gym::_cute_short_conv_paged_fwd")
def _paged_forward_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    state: torch.Tensor,
    state_indices: torch.Tensor,
    has_initial_state: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    *,
    activation: str | None = None,
) -> torch.Tensor:
    del weight, state, state_indices, has_initial_state, cu_seqlens, activation
    return x.new_empty(x.shape)


def _cute_short_conv_decode_cuda(
    x: torch.Tensor,
    weight: torch.Tensor,
    state: torch.Tensor,
    state_indices: torch.Tensor | None = None,
    *,
    activation: str | None = None,
    has_initial_state: torch.Tensor | None = None,
) -> torch.Tensor:
    """Launch the tuned forward defaults through the decode schema."""
    _validate_decode_inputs(x, weight, state, state_indices, has_initial_state)
    config = _default_decode_config(x, weight.shape[1], activation)
    return _launch_decode(
        x,
        weight,
        state,
        config,
        state_indices,
        activation=activation,
        has_initial_state=has_initial_state,
    )


torch.library.impl("attn_gym::_cute_short_conv_decode", "CUDA", _cute_short_conv_decode_cuda)


@torch.library.register_fake("attn_gym::_cute_short_conv_decode")
def _decode_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    state: torch.Tensor,
    state_indices: torch.Tensor | None = None,
    *,
    activation: str | None = None,
    has_initial_state: torch.Tensor | None = None,
) -> torch.Tensor:
    del weight, state, state_indices, activation, has_initial_state
    return x.new_empty(x.shape)


def _cute_short_conv_configured_decode_cuda(
    x: torch.Tensor,
    weight: torch.Tensor,
    state: torch.Tensor,
    state_indices: torch.Tensor | None,
    forward_threads: int,
    forward_channels: int,
    forward_times: int,
    *,
    activation: str | None = None,
    has_initial_state: torch.Tensor | None = None,
) -> torch.Tensor:
    """Keep configured decode compilation and launch work behind an opaque operator."""
    _validate_decode_inputs(x, weight, state, state_indices, has_initial_state)
    return _launch_decode(
        x,
        weight,
        state,
        ShortConvConfig(forward_threads, forward_channels, forward_times),
        state_indices,
        activation=activation,
        has_initial_state=has_initial_state,
    )


torch.library.impl(
    "attn_gym::_cute_short_conv_configured_decode",
    "CUDA",
    _cute_short_conv_configured_decode_cuda,
)


@torch.library.register_fake("attn_gym::_cute_short_conv_configured_decode")
def _configured_decode_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    state: torch.Tensor,
    state_indices: torch.Tensor | None,
    forward_threads: int,
    forward_channels: int,
    forward_times: int,
    *,
    activation: str | None = None,
    has_initial_state: torch.Tensor | None = None,
) -> torch.Tensor:
    del (
        weight,
        state,
        state_indices,
        forward_threads,
        forward_channels,
        forward_times,
        activation,
        has_initial_state,
    )
    return x.new_empty(x.shape)


def _cute_short_conv_bwd_cuda(
    x: torch.Tensor,
    weight: torch.Tensor,
    grad_output: torch.Tensor,
    cu_seqlens: torch.Tensor | None = None,
    *,
    activation: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Launch the tuned K3 backward defaults through the lean schema."""
    defaults = ShortConvTunedConfig.default(x.dtype, packed=cu_seqlens is not None)
    grad_x, grad_weight, _ = _launch_backward(
        x,
        weight,
        grad_output,
        defaults.input_gradient,
        defaults.weight_gradient,
        cu_seqlens,
        activation=activation,
    )
    return grad_x, grad_weight


torch.library.impl("attn_gym::_cute_short_conv_bwd", "CUDA", _cute_short_conv_bwd_cuda)


@torch.library.register_fake("attn_gym::_cute_short_conv_bwd")
def _default_backward_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    grad_output: torch.Tensor,
    cu_seqlens: torch.Tensor | None = None,
    *,
    activation: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    del grad_output, cu_seqlens, activation
    return x.new_empty(x.shape), weight.new_empty(weight.shape)


def _cute_short_conv_configured_fwd_cuda(
    x: torch.Tensor,
    weight: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    initial_state: torch.Tensor | None,
    forward_threads: int,
    forward_channels: int,
    forward_times: int,
    input_threads: int,
    input_channels: int,
    input_times: int,
    weight_threads: int,
    weight_channels: int,
    weight_times: int,
    *,
    activation: str | None = None,
) -> torch.Tensor:
    """Keep the configured CuTeDSL forward launcher behind an opaque operator."""
    del input_threads, input_channels, input_times, weight_threads, weight_channels, weight_times
    return _launch_forward(
        x,
        weight,
        ShortConvConfig(forward_threads, forward_channels, forward_times),
        cu_seqlens,
        initial_state,
        activation=activation,
    )


torch.library.impl(
    "attn_gym::_cute_short_conv_configured_fwd", "CUDA", _cute_short_conv_configured_fwd_cuda
)


@torch.library.register_fake("attn_gym::_cute_short_conv_configured_fwd")
def _forward_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    initial_state: torch.Tensor | None,
    forward_threads: int,
    forward_channels: int,
    forward_times: int,
    input_threads: int,
    input_channels: int,
    input_times: int,
    weight_threads: int,
    weight_channels: int,
    weight_times: int,
    *,
    activation: str | None = None,
) -> torch.Tensor:
    """Describe forward output metadata without invoking the compiler."""
    del (
        weight,
        cu_seqlens,
        initial_state,
        forward_threads,
        forward_channels,
        forward_times,
        input_threads,
        input_channels,
        input_times,
        weight_threads,
        weight_channels,
        weight_times,
        activation,
    )
    return x.new_empty(x.shape)


def _cute_short_conv_configured_bwd_cuda(
    x: torch.Tensor,
    weight: torch.Tensor,
    grad_output: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    initial_state: torch.Tensor | None,
    input_threads: int,
    input_channels: int,
    input_times: int,
    weight_threads: int,
    weight_channels: int,
    weight_times: int,
    persistent_tma_input_gradient: bool,
    *,
    activation: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Keep the configured first-order backward launchers opaque.

    ``initial_state`` remains an optional input for preactivation recomputation,
    but its gradient is never computed; use the ``_with_state_grad`` variant for that.
    """
    grad_x, grad_weight, _ = _launch_backward(
        x,
        weight,
        grad_output,
        ShortConvConfig(input_threads, input_channels, input_times),
        ShortConvConfig(weight_threads, weight_channels, weight_times),
        cu_seqlens,
        initial_state,
        compute_initial_state_grad=False,
        persistent_tma_input_gradient=persistent_tma_input_gradient,
        activation=activation,
    )
    return grad_x, grad_weight


def _cute_short_conv_configured_bwd_with_state_grad_cuda(
    x: torch.Tensor,
    weight: torch.Tensor,
    grad_output: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    initial_state: torch.Tensor,
    input_threads: int,
    input_channels: int,
    input_times: int,
    weight_threads: int,
    weight_channels: int,
    weight_times: int,
    persistent_tma_input_gradient: bool,
    *,
    activation: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute the configured first-order backward including the state gradient."""
    grad_x, grad_weight, grad_initial_state = _launch_backward(
        x,
        weight,
        grad_output,
        ShortConvConfig(input_threads, input_channels, input_times),
        ShortConvConfig(weight_threads, weight_channels, weight_times),
        cu_seqlens,
        initial_state,
        compute_initial_state_grad=True,
        persistent_tma_input_gradient=persistent_tma_input_gradient,
        activation=activation,
    )
    return grad_x, grad_weight, grad_initial_state


torch.library.impl(
    "attn_gym::_cute_short_conv_configured_bwd", "CUDA", _cute_short_conv_configured_bwd_cuda
)
torch.library.impl(
    "attn_gym::_cute_short_conv_configured_bwd_with_state_grad",
    "CUDA",
    _cute_short_conv_configured_bwd_with_state_grad_cuda,
)


@torch.library.register_fake("attn_gym::_cute_short_conv_configured_bwd")
def _backward_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    grad_output: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    initial_state: torch.Tensor | None,
    input_threads: int,
    input_channels: int,
    input_times: int,
    weight_threads: int,
    weight_channels: int,
    weight_times: int,
    persistent_tma_input_gradient: bool,
    *,
    activation: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Describe backward output metadata without invoking the compiler."""
    del (
        grad_output,
        cu_seqlens,
        initial_state,
        input_threads,
        input_channels,
        input_times,
        weight_threads,
        weight_channels,
        weight_times,
        persistent_tma_input_gradient,
        activation,
    )
    return x.new_empty(x.shape), weight.new_empty(weight.shape)


@torch.library.register_fake("attn_gym::_cute_short_conv_configured_bwd_with_state_grad")
def _backward_with_state_grad_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    grad_output: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    initial_state: torch.Tensor,
    input_threads: int,
    input_channels: int,
    input_times: int,
    weight_threads: int,
    weight_channels: int,
    weight_times: int,
    persistent_tma_input_gradient: bool,
    *,
    activation: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Describe stateful backward output metadata without invoking the compiler."""
    del (
        grad_output,
        cu_seqlens,
        input_threads,
        input_channels,
        input_times,
        weight_threads,
        weight_channels,
        weight_times,
        persistent_tma_input_gradient,
        activation,
    )
    return (
        x.new_empty(x.shape),
        weight.new_empty(weight.shape),
        torch.empty_like(initial_state),
    )


class _ShortConv(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        cu_seqlens: torch.Tensor | None,
        initial_state: torch.Tensor | None,
        activation: str | None,
    ) -> torch.Tensor:
        output = short_conv_ops.short_conv_forward_op(
            x, weight, cu_seqlens, initial_state, activation=activation
        )
        ctx.save_for_backward(x, weight, cu_seqlens, initial_state)
        ctx.activation = activation
        return output

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        x, weight, cu_seqlens, initial_state = ctx.saved_tensors
        activation = ctx.activation
        if initial_state is None:
            grad_x, grad_weight = short_conv_ops.short_conv_backward_op(
                x, weight, grad_output, cu_seqlens, activation=activation
            )
            grad_initial_state = None
        else:
            defaults = ShortConvTunedConfig.default(
                x.dtype,
                packed=cu_seqlens is not None,
            )
            input_config = defaults.input_gradient
            weight_config = defaults.weight_gradient
            configs = (
                input_config.threads,
                input_config.channels_per_thread,
                input_config.times_per_block,
                weight_config.threads,
                weight_config.channels_per_thread,
                weight_config.times_per_block,
                0,
            )
            if ctx.needs_input_grad[3]:
                grad_x, grad_weight, grad_initial_state = (
                    short_conv_ops.short_conv_configured_backward_with_state_grad_op(
                        x,
                        weight,
                        grad_output,
                        cu_seqlens,
                        initial_state,
                        *configs,
                        activation=activation,
                    )
                )
            else:
                grad_x, grad_weight = short_conv_ops.short_conv_configured_backward_op(
                    x,
                    weight,
                    grad_output,
                    cu_seqlens,
                    initial_state,
                    *configs,
                    activation=activation,
                )
                grad_initial_state = None
        return grad_x, grad_weight, None, grad_initial_state, None


class _ConfiguredShortConv(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        cu_seqlens: torch.Tensor | None,
        initial_state: torch.Tensor | None,
        activation: str | None,
        forward_threads: int,
        forward_channels: int,
        forward_times: int,
        input_threads: int,
        input_channels: int,
        input_times: int,
        weight_threads: int,
        weight_channels: int,
        weight_times: int,
        persistent_tma_input_gradient: bool,
    ) -> torch.Tensor:
        output = short_conv_ops.short_conv_configured_forward_op(
            x,
            weight,
            cu_seqlens,
            initial_state,
            forward_threads,
            forward_channels,
            forward_times,
            input_threads,
            input_channels,
            input_times,
            weight_threads,
            weight_channels,
            weight_times,
            activation=activation,
        )
        # Save inputs and backward specializations for preactivation recomputation.
        ctx.save_for_backward(x, weight, cu_seqlens, initial_state)
        ctx.activation = activation
        ctx.backward_config = (
            input_threads,
            input_channels,
            input_times,
            weight_threads,
            weight_channels,
            weight_times,
            persistent_tma_input_gradient,
        )
        return output

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        """Dispatch the registered first-order backward operator."""
        x, weight, cu_seqlens, initial_state = ctx.saved_tensors
        configs = ctx.backward_config
        if initial_state is not None and ctx.needs_input_grad[3]:
            grad_x, grad_weight, grad_initial_state = (
                short_conv_ops.short_conv_configured_backward_with_state_grad_op(
                    x,
                    weight,
                    grad_output,
                    cu_seqlens,
                    initial_state,
                    *configs,
                    activation=ctx.activation,
                )
            )
        else:
            grad_x, grad_weight = short_conv_ops.short_conv_configured_backward_op(
                x,
                weight,
                grad_output,
                cu_seqlens,
                initial_state,
                *configs,
                activation=ctx.activation,
            )
            grad_initial_state = None
        return (
            grad_x,
            grad_weight,
            None,
            grad_initial_state,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def _validate_config(config: ShortConvConfig, channels: int, name: str) -> None:
    """Reject launch configurations that cannot form safe packed channel groups."""
    if config.threads < 32 or config.threads > 1024 or config.threads % 32 != 0:
        raise ValueError(f"{name}.threads must be a warp multiple in [32, 1024]")
    if config.channels_per_thread < 1 or channels % config.channels_per_thread != 0:
        raise ValueError(f"C must be divisible by positive {name}.channels_per_thread")
    if config.times_per_block < 1:
        raise ValueError(f"{name}.times_per_block must be positive")


def dense_final_conv_state(
    x: torch.Tensor,
    initial_state: torch.Tensor | None,
    state_length: int,
) -> torch.Tensor:
    """Return the final dense history for a positive state length."""
    if x.shape[1] >= state_length:
        if initial_state is None:
            return x[:, -state_length:].clone()
        # Preserve the shaped zero gradient of replaced caller history.
        return x[:, -state_length:] + initial_state[:, :0].sum()
    prefix = (
        x.new_zeros(x.shape[0], state_length - x.shape[1], x.shape[2])
        if initial_state is None
        else initial_state[:, x.shape[1] :]
    )
    return torch.cat((prefix, x), dim=1)


def packed_final_conv_state(
    x: torch.Tensor,
    initial_state: torch.Tensor | None,
    state_length: int,
    cu_seqlens: torch.Tensor,
) -> torch.Tensor:
    """Gather final histories from packed sequences without host reads."""
    starts = cu_seqlens[:-1].to(torch.int64)
    ends = cu_seqlens[1:].to(torch.int64)
    offsets = torch.arange(state_length, device=x.device)
    positions = ends[:, None] - state_length + offsets
    from_input = positions >= starts[:, None]
    input_values = x[0, positions.clamp(0, x.shape[1] - 1)]
    if initial_state is None:
        state_values = torch.zeros_like(input_values)
    else:
        state_positions = (offsets + (ends - starts)[:, None]).clamp(0, state_length - 1)
        state_values = initial_state.gather(
            1,
            state_positions[:, :, None].expand(-1, -1, x.shape[2]),
        )
    return torch.where(from_input[:, :, None], input_values, state_values)


def final_conv_state(
    x: torch.Tensor,
    initial_state: torch.Tensor | None,
    state_length: int,
    cu_seqlens: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return each sequence's final short history without copying the complete input."""
    if state_length == 0:
        num_sequences = x.shape[0] if cu_seqlens is None else cu_seqlens.shape[0] - 1
        final_state = x[:, :0].expand(num_sequences, -1, -1).clone()
        return final_state if initial_state is None else final_state + initial_state
    if cu_seqlens is None:
        return dense_final_conv_state(x, initial_state, state_length)
    return packed_final_conv_state(x, initial_state, state_length, cu_seqlens)


def causal_conv1d(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    activation: str | None = None,
    cu_seqlens: torch.Tensor | None = None,
    initial_state: torch.Tensor | None = None,
    return_final_state: bool = False,
    kernel_options: ShortConvKernelOptions | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Apply causal depthwise convolution with an optional fused activation.

    Width is inferred from ``weight.shape[1]`` and compile-time specialized.
    Schedule fields control register shapes, vector partitioning, unrolled loops,
    and block mapping, so changing one compiles and caches a distinct kernel.

    Args:
        x: CUDA FP16, BF16, or FP32 input with shape ``[B, T, C]`` and contiguous
            channels. Batch and token strides are arbitrary, so slices, permutations, and
            expanded views are read in place. Each batch row is convolved as an
            independent sequence.
        weight: Contiguous depthwise weights with shape ``[C, W]`` matching
            ``x`` dtype and device.
        activation: Optional activation fused into the convolution epilogue and
            recomputed by the backward kernels. ``None`` applies no activation;
            ``"silu"`` is built in and :func:`register_activation` adds custom
            names. The name is an ordinary string argument, so compiled graphs
            specialize on it like any other static scalar.
        cu_seqlens: Optional contiguous CUDA int32 offsets delimiting independent
            sequences in a packed ``[1, T, C]`` input. Offsets must be nondecreasing,
            begin at zero, and end at an active endpoint ``L <= T``; repeated offsets
            represent empty padding slots for static-shape CUDA Graph replay. Only
            output positions before ``L`` are defined.
        initial_state: Optional causal history with shape ``[N, W - 1, C]``, where
            ``N`` is the dense batch size or the number of packed sequences. Absence
            is equivalent to an all-zero history.
        return_final_state: Return the final ``W - 1`` input positions with the output.
        kernel_options: Optional :class:`ShortConvKernelOptions` selecting the forward and
            gradient schedules. There is no ``autotune`` key: this operation never benchmarks.

    Returns:
        A contiguous tensor with the same shape, dtype, and device as ``x``. The input
        gradient is also computed contiguous and flows back through any view that produced
        ``x``. For packed input, only output and input-gradient positions in ``[0, L)`` are
        defined; parameter, state, and final-state values exclude the inactive suffix. When
        ``return_final_state`` is true, also returns ``[N, W - 1, C]`` history.
    """
    options = validate_kernel_options(kernel_options, KERNEL_OPTION_SPEC, op_name="causal_conv1d")
    persistent_tma_input_gradient = options["persistent_tma_input_gradient"]
    resolve_activation(activation)
    _validate_inputs(x, weight, cu_seqlens, initial_state)
    channels = x.shape[2]
    kernel_initial_state = None if weight.shape[1] == 1 else initial_state
    defaults = ShortConvTunedConfig.default(
        x.dtype,
        packed=cu_seqlens is not None,
    )
    default_forward = defaults.forward
    default_input_grad = defaults.input_gradient
    default_weight_grad = defaults.weight_gradient
    forward_config = options["forward_config"]
    input_grad_config = options["input_grad_config"]
    weight_grad_config = options["weight_grad_config"]
    forward = forward_config or _compatible_config(default_forward, channels)
    input_grad = input_grad_config or _compatible_config(default_input_grad, channels)
    weight_grad = weight_grad_config or _compatible_config(default_weight_grad, channels)
    for name, config in (
        ("forward_config", forward),
        ("input_grad_config", input_grad),
        ("weight_grad_config", weight_grad),
    ):
        _validate_config(config, channels, name)
    if persistent_tma_input_gradient:
        if cu_seqlens is None:
            raise ValueError("persistent TMA input gradients require packed cu_seqlens")
        descriptor = SHORT_CONV_DTYPES[x.dtype]
        # The opaque backward launcher validates the physical capability at execution time.
        capability = _MINIMUM_TMA_CAPABILITY
        if not torch.compiler.is_compiling():
            properties = get_device_properties(x.device)
            capability = (properties.major, properties.minor)
        if not _input_gradient_uses_tma(
            descriptor,
            input_grad,
            True,
            channels,
            weight.shape[1],
            capability,
        ):
            raise ValueError(
                "persistent TMA input gradients require the staged input-gradient specialization"
            )
    if (
        forward_config is None
        and input_grad_config is None
        and weight_grad_config is None
        and not persistent_tma_input_gradient
        and forward == default_forward
        and input_grad == default_input_grad
        and weight_grad == default_weight_grad
    ):
        output = _ShortConv.apply(x, weight, cu_seqlens, kernel_initial_state, activation)
    else:
        output = _ConfiguredShortConv.apply(
            x,
            weight,
            cu_seqlens,
            kernel_initial_state,
            activation,
            forward.threads,
            forward.channels_per_thread,
            forward.times_per_block,
            input_grad.threads,
            input_grad.channels_per_thread,
            input_grad.times_per_block,
            weight_grad.threads,
            weight_grad.channels_per_thread,
            weight_grad.times_per_block,
            persistent_tma_input_gradient,
        )
    if initial_state is not None and weight.shape[1] == 1:
        output = output + initial_state.sum()
    if not return_final_state:
        return output
    return output, final_conv_state(
        x,
        initial_state,
        weight.shape[1] - 1,
        cu_seqlens,
    )


def paged_causal_conv1d(
    x: torch.Tensor,
    weight: torch.Tensor,
    state_cache: torch.Tensor,
    state_indices: torch.Tensor,
    *,
    activation: str | None = None,
    cu_seqlens: torch.Tensor | None = None,
    has_initial_state: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply multi-token convolution while advancing a paged history in place.

    Args:
        x: ``[B, T, C]`` input with contiguous channels. Batch and token strides are
            arbitrary, as in a column slice of a fused projection, and are read in place.
            With ``cu_seqlens``, ``B`` must be one and the physical token axis contains
            packed logical sequences.
        weight: Contiguous depthwise weights ``[C, W]`` with ``W >= 2``.
        state_cache: Mutable history pool ``[num_slots, W - 1, C]``. Each slot
            must be compact, while padding between slots is supported. The storage
            base must be 16-byte aligned.
        state_indices: Contiguous int32 slot indices, one per logical sequence.
            Positive indices must be unique and less than ``state_cache.shape[0]``.
            Non-positive entries produce zero output and leave the pool untouched.
        activation: Any registered activation name, or ``None``.
        cu_seqlens: Optional contiguous int32 packed boundaries ``[N + 1]``.
        has_initial_state: Optional contiguous bool mask with one entry per
            sequence. False entries read zero history before overwriting the slot.

    Returns:
        The activated contiguous output with the same shape and dtype as ``x``. For packed
        input, only rows before ``cu_seqlens[-1]`` are defined. ``state_cache`` is advanced in place.
        Empty fresh sequences clear their selected history; empty resumed sequences
        preserve it.

    Batch size, token capacity, and sequence count bind at launch and reuse a compiled
    kernel. Packed/dense mode, optional-mask presence, channels, width, dtype, activation,
    schedule, and address width remain specialized.

    This operation is inference-only. Use :func:`causal_conv1d` for autograd.
    """
    resolve_activation(activation)
    _validate_paged_inputs(
        x,
        weight,
        state_cache,
        state_indices,
        has_initial_state,
        cu_seqlens,
    )
    if torch.is_grad_enabled() and any(
        tensor.requires_grad for tensor in (x, weight, state_cache)
    ):
        raise RuntimeError(
            "paged_causal_conv1d is inference-only and has no backward; use "
            "causal_conv1d for training or call under torch.no_grad()"
        )
    return short_conv_ops.short_conv_paged_forward_op(
        x,
        weight,
        state_cache,
        state_indices,
        has_initial_state,
        cu_seqlens,
        activation=activation,
    )


def causal_conv1d_decode(
    x: torch.Tensor,
    weight: torch.Tensor,
    state: torch.Tensor,
    *,
    activation: str | None = None,
    state_indices: torch.Tensor | None = None,
    has_initial_state: torch.Tensor | None = None,
    cu_seqlens: torch.Tensor | None = None,
    num_accepted_tokens: torch.Tensor | None = None,
    kernel_options: ShortConvDecodeKernelOptions | None = None,
) -> torch.Tensor:
    """Advance the convolution by one token per sequence over a paged history.

    The decode counterpart to :func:`causal_conv1d`, fused: one program reads a slot's
    history, convolves the new token in, and writes the shifted history back, so no
    gather or scatter surrounds the call.

    Args:
        x: ``[num_sequences, C]`` input, one token per sequence, matching ``weight`` and
            ``state`` in dtype. Channels must be contiguous; the row stride is arbitrary,
            as in a column slice of a fused projection, and rows are read in place.
        weight: Contiguous depthwise weights ``[C, W]``. ``W >= 2``; a width-1
            convolution carries no history and needs no update.
        state: Causal history ``[num_slots, W - 1, C]`` holding each slot's trailing
            ``W - 1`` inputs, oldest first -- the layout :func:`causal_conv1d` takes as
            ``initial_state`` and returns as its final state. Advanced **in place**: the
            rows shift left and ``x`` becomes the newest. Each slot must be contiguous,
            but padding between slots is supported. The storage must be 16-byte aligned,
            since the launcher cannot realign it without losing the update.
        activation: Any name registered with :func:`register_activation`, or ``None``.
        state_indices: Optional contiguous int32 slot indices, one per sequence, selecting
            rows of a paged ``state`` pool. Without them, sequence ``i`` uses slot ``i``.
            Positive slots must be distinct. Non-positive entries produce zero output and
            leave the pool untouched.
        has_initial_state: Optional contiguous CUDA bool mask, one entry per sequence.
            ``True`` reads the selected history; ``False`` starts from zeros without
            reading that slot, even if it contains NaNs. ``None`` resumes every live
            slot. Non-positive explicit indices remain inactive regardless of this mask;
            without ``state_indices``, slot zero is a valid sequence slot.
        cu_seqlens: Optional packed row offsets ``[N + 1]``. Supplying it together with
            ``num_accepted_tokens`` selects speculative decode: ``x`` is ``[T, C]`` holding
            ``N`` ragged rows (a token and its drafts), ``state_indices`` names one slot per
            row and may be strided, and ``state`` is ``[num_slots, L, C]`` with
            ``L >= W - 1``. A row reads its history from rows
            ``num_accepted_tokens[i] - 1`` onward and rewrites the slot from row zero as the
            last ``W - 2`` history rows followed by its inputs, so the next step can resume
            after any accepted prefix. Row lengths and accepted counts must be at most
            ``L - W + 2``; these device-resident constraints are not host-validated.
            Non-positive slots produce zero output; empty rows are untouched. Only ``None``
            and ``"silu"`` activations are supported, without ``has_initial_state`` or
            ``kernel_options``.
        num_accepted_tokens: Optional contiguous int32 ``[N]``, at least one per row.
        kernel_options: Optional :class:`ShortConvDecodeKernelOptions` selecting the schedule.

    Returns:
        The activated contiguous output ``[num_sequences, C]`` (``[T, C]`` in speculative
        decode, where rows past ``cu_seqlens[-1]`` are unspecified), same dtype as ``x``.

    Inference-only: the single-token step has no backward, so gradient-tracking inputs
    are rejected when autograd is enabled.
    """
    options = validate_kernel_options(
        kernel_options, DECODE_KERNEL_OPTION_SPEC, op_name="causal_conv1d_decode"
    )
    resolve_activation(activation)
    if (cu_seqlens is None) != (num_accepted_tokens is None):
        raise ValueError("cu_seqlens and num_accepted_tokens must be supplied together")
    if cu_seqlens is not None:
        assert num_accepted_tokens is not None
        if has_initial_state is not None or options["forward_config"] is not None:
            raise ValueError(
                "speculative decode supports neither has_initial_state nor forward_config"
            )
        _validate_spec_decode_inputs(
            x, weight, state, state_indices, cu_seqlens, num_accepted_tokens, activation
        )
        if torch.is_grad_enabled() and any(t.requires_grad for t in (x, weight, state)):
            raise RuntimeError(
                "causal_conv1d_decode is inference-only and has no backward; use "
                "causal_conv1d for training or call under torch.no_grad()"
            )
        return short_conv_spec_decode_op(
            x,
            weight,
            state,
            state_indices,
            num_accepted_tokens,
            cu_seqlens,
            activation=activation,
        )
    _validate_decode_inputs(x, weight, state, state_indices, has_initial_state)
    if torch.is_grad_enabled() and any(tensor.requires_grad for tensor in (x, weight, state)):
        raise RuntimeError(
            "causal_conv1d_decode is inference-only and has no backward; use "
            "causal_conv1d for training or call under torch.no_grad()"
        )
    forward_config = options["forward_config"]
    if forward_config is None:
        return short_conv_ops.short_conv_decode_op(
            x,
            weight,
            state,
            state_indices,
            activation=activation,
            has_initial_state=has_initial_state,
        )
    _validate_config(forward_config, x.shape[1], "forward_config")
    return short_conv_ops.short_conv_configured_decode_op(
        x,
        weight,
        state,
        state_indices,
        forward_config.threads,
        forward_config.channels_per_thread,
        forward_config.times_per_block,
        activation=activation,
        has_initial_state=has_initial_state,
    )


__all__ = [
    "ShortConvConfig",
    "ShortConvDecodeKernelOptions",
    "ShortConvKernelOptions",
    "ShortConvTunedConfig",
    "causal_conv1d",
    "causal_conv1d_decode",
    "paged_causal_conv1d",
    "tune_causal_conv1d",
]
