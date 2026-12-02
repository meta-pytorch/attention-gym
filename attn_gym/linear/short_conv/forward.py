# Copyright (c) 2025 Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Short-convolution forward, paged history updates, and single-token and speculative decode
kernels."""

from __future__ import annotations

from dataclasses import dataclass

import cutlass
from cuda.bindings import driver as cuda
from cutlass import Float32, Int32, cute

from attn_gym._backends.cute.ragged import load_ragged_token_count
from attn_gym._backends.cute.utils import CuteDType
from attn_gym.linear.short_conv._common import (
    ShortConvConfig,
    ShortConvKernel,
    _fake_dynamic_rows,
    _fake_indices,
    _fake_input,
    _fake_matrix,
    _sequence_work,
    advance_sequence_bounds,
    history_dot,
    resumes_history,
    sequence_span,
    tile_sequence_bounds,
    unrolled_dot,
)
from attn_gym.linear.short_conv.activations import Activation
from attn_gym.utils import cdiv
from attn_gym.warpdrive import Local, OneShot, RoleConfig, WarpSpecialized, WorkStream, role
from attn_gym.warpdrive.cache import compile_tvm_ffi, jit_cache
from attn_gym.warpdrive.scheduling import BoundWork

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
        dtype: CuteDType,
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
    dtype: CuteDType,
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
        dtype: CuteDType,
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
        dtype: CuteDType,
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


@jit_cache
def _compile_forward(
    channels: int,
    width: int,
    dtype: CuteDType,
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


def _fake_decode_state(dtype: CuteDType, width: int, channels: int):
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
    dtype: CuteDType,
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
    dtype: CuteDType,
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
    dtype: CuteDType,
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


@dataclass(frozen=True)
class SpecDecodeParams:
    """The tensors one launch reads and writes."""

    x: cute.Tensor
    weight: cute.Tensor
    output: cute.Tensor
    state: cute.Tensor
    state_indices: cute.Tensor
    num_accepted_tokens: cute.Tensor
    cu_seqlens: cute.Tensor


class CausalConv1dSpecDecode(WarpSpecialized):
    """Convolve speculative verify rows over each slot's sliding history.

    CTA ``(channel_block, sequence)`` owns ``threads * channels_per_thread`` channels of row
    ``sequence``: tokens ``cu_seqlens[sequence] .. cu_seqlens[sequence + 1]`` of ``x``, whose
    history is rows ``num_accepted_tokens[sequence] - 1 ..`` of slot
    ``state_indices[sequence]``, a ``[rows, C]`` slot with ``rows = W - 1 + k``. Each thread
    keeps its channels' ``W - 1`` history rows and the row's first ``rows - W + 2`` inputs in
    registers (inputs are loaded before anything is stored), writes every output, and rewrites
    the slot from row zero as the last ``W - 2`` history rows followed by the inputs. Inputs
    past ``rows - W + 2`` still produce outputs from a rolling register window but are not
    saved. Non-positive slots and accepted counts outside ``[1, rows - W + 2]`` produce zero
    output and leave the pool untouched; empty rows are untouched. Each CTA also zeroes every
    ``N``-th output row outside ``[cu_seqlens[0], cu_seqlens[-1])`` for its channels.

    Not warp-specialized: one raw role of all the CTA's warps. warpdrive supplies the work item
    (one per CTA from a ``OneShot`` stream) and the constructor-keyed compile. There is no
    shared memory and no cross-thread communication: each thread reads and writes only its own
    channel group, and the slot's reads all precede its writes in that thread's program order.
    """

    def __init__(
        self,
        channels: int,
        width: int,
        rows: int,
        dtype: CuteDType,
        activation: Activation,
        threads: int,
        channels_per_thread: int,
        input_alignment: int,
        grid: str,
    ):
        if width < 2 or rows < width - 1:
            raise ValueError(f"need W >= 2 and rows >= W - 1, got W={width}, rows={rows}")
        if threads % 32 or not 32 <= threads <= 1024:
            raise ValueError(f"threads must be a warp multiple in [32, 1024], got {threads}")
        if channels % channels_per_thread:
            raise ValueError(f"{channels} channels do not split into {channels_per_thread}")
        self.channels, self.width, self.rows = channels, width, rows
        self.saved_tokens = rows - width + 2
        self.dtype, self.activation = dtype, activation
        self.threads, self.channels_per_thread = threads, channels_per_thread
        self.input_alignment = input_alignment
        self.channel_blocks = cdiv(channels, threads * channels_per_thread)
        self.roles = {"convolve": RoleConfig(range(threads // 32), raw=True)}
        self.work = WorkStream(schedule=OneShot(grid=grid))

    def get_name(self) -> str:
        return (
            f"short_conv_spec_decode_{self.dtype.name}_c{self.channels}_w{self.width}"
            f"_r{self.rows}_th{self.threads}_v{self.channels_per_thread}"
            f"_a{self.input_alignment}_{self.work.schedule.grid}"
        )

    @role(warps=range(4), raw=True)
    @cute.jit
    def convolve(self, params: SpecDecodeParams, me: Local):
        """Every warp: one channel group per thread of this CTA's row (see the class docstring)."""
        W, cpt, saved = self.width, self.channels_per_thread, self.saved_tokens
        _, (channel_block, _, sequence) = self.work.single_item()
        group = channel_block * self.threads + me.tid
        if group * cpt < self.channels:
            x = cute.zipped_divide(params.x, (1, cpt))
            output = cute.zipped_divide(params.output, (1, cpt))
            state = cute.zipped_divide(params.state, (1, 1, cpt))
            tokens = cute.size(params.x, mode=[0])
            sequences = cute.size(params.cu_seqlens) - 1
            bos = Int32(params.cu_seqlens[sequence])
            eos = cutlass.min(Int32(params.cu_seqlens[sequence + 1]), tokens)
            length = eos - bos
            slot = Int32(params.state_indices[sequence])
            offset = Int32(params.num_accepted_tokens[sequence]) - 1
            zeros = cute.make_rmem_tensor((cpt,), self.dtype.cute_type)
            zeros.fill(self.dtype.cute_type(0.0))

            if (slot <= 0) | (offset < 0) | (offset > saved - 1):
                for token in cutlass.range(bos, eos, unroll=1):
                    output[((0, None), (token, group))].store(zeros.load())
            elif length > 0:
                weights = cute.make_rmem_tensor((cpt, W), Float32)
                for channel in cutlass.range_constexpr(cpt):
                    for tap in cutlass.range_constexpr(W):
                        weights[channel, tap] = Float32(params.weight[group * cpt + channel, tap])
                # Columns 0 .. W - 2: history rows offset ..; then the row's saved inputs. Every
                # load issues before any store; rows past the end repeat the last input.
                window = cute.make_rmem_tensor((cpt, W - 1 + saved), self.dtype.cute_type)
                for row in cutlass.range_constexpr(W - 1):
                    window[(None, row)].store(
                        state[((0, 0, None), (slot, offset + row, group))].load()
                    )
                for index in cutlass.range_constexpr(saved):
                    token = bos + cutlass.min(Int32(index), length - 1)
                    window[(None, W - 1 + index)].store(x[((0, None), (token, group))].load())

                for row in cutlass.range_constexpr(W - 2):
                    state[((0, 0, None), (slot, row, group))].store(window[(None, row + 1)].load())
                for index in cutlass.range_constexpr(saved):
                    if index < length:
                        state[((0, 0, None), (slot, W - 2 + index, group))].store(
                            window[(None, W - 1 + index)].load()
                        )
                        value = unrolled_dot(window, weights, index, W, explicit_fma=True)
                        output[((0, None), (bos + index, group))].store(
                            self.activation.forward(value).to(self.dtype.cute_type)
                        )

                if length > saved:
                    # Longer rows: roll the last W - 1 inputs and save nothing past the slot.
                    ring = cute.make_rmem_tensor((cpt, W), self.dtype.cute_type)
                    for column in cutlass.range_constexpr(W - 1):
                        ring[(None, column)].store(window[(None, saved + column)].load())
                    for token in cutlass.range(bos + saved, eos, unroll=1):
                        ring[(None, W - 1)].store(x[((0, None), (token, group))].load())
                        value = unrolled_dot(ring, weights, 0, W, explicit_fma=True)
                        output[((0, None), (token, group))].store(
                            self.activation.forward(value).to(self.dtype.cute_type)
                        )
                        for column in cutlass.range_constexpr(W - 1):
                            ring[(None, column)].store(ring[(None, column + 1)].load())

            # Padding rows before the first and after the last packed token.
            first = Int32(params.cu_seqlens[0])
            last = Int32(params.cu_seqlens[sequences])
            for token in cutlass.range(sequence, first, sequences, unroll=1):
                output[((0, None), (token, group))].store(zeros.load())
            for token in cutlass.range(last + sequence, tokens, sequences, unroll=1):
                output[((0, None), (token, group))].store(zeros.load())

    @cute.kernel
    def kernel(
        self,
        x: cute.Tensor,
        weight: cute.Tensor,
        output: cute.Tensor,
        state: cute.Tensor,
        state_indices: cute.Tensor,
        num_accepted_tokens: cute.Tensor,
        cu_seqlens: cute.Tensor,
        bound,
    ):
        self.begin_roles(work=bound)
        self.run_roles(
            SpecDecodeParams(
                x, weight, output, state, state_indices, num_accepted_tokens, cu_seqlens
            )
        )

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        weight: cute.Tensor,
        output: cute.Tensor,
        state: cute.Tensor,
        state_indices: cute.Tensor,
        num_accepted_tokens: cute.Tensor,
        cu_seqlens: cute.Tensor,
        stream,
    ):
        bound = self.work.bind((self.channel_blocks, 1, cute.size(cu_seqlens) - 1))
        self.kernel.set_name_prefix(self.get_name())
        self.kernel(
            x, weight, output, state, state_indices, num_accepted_tokens, cu_seqlens, bound
        ).launch(**self.launch_config(bound), stream=stream)


@jit_cache
def _compile_spec_decode(op: CausalConv1dSpecDecode):
    """Compile one specialization, shared across token, sequence and slot counts."""
    return compile_tvm_ffi(
        op,
        _fake_input(op.dtype, op.channels, op.input_alignment, outer_modes=1),
        _fake_matrix(op.dtype, op.channels, op.width),
        _fake_dynamic_rows(op.dtype, op.channels),
        cute.runtime.make_fake_tensor(
            op.dtype.cute_type,
            (cute.sym_int32(), op.rows, op.channels),
            stride=(cute.sym_int64(), op.channels, 1),
            assumed_align=16,
        ),
        cute.runtime.make_fake_tensor(
            Int32, (cute.sym_int32(),), stride=(cute.sym_int32(),), assumed_align=4
        ),
        _fake_indices(True),
        _fake_indices(True),
        name=op.get_name(),
    )
