# Copyright (c) 2025 Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Short-convolution input, weight and initial-state gradient kernels and their compilers."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import NamedTuple

import cutlass
from cutlass import Float32, Int32, cute, pipeline
from cutlass.cute.nvgpu import cpasync

from attn_gym._backends.cute.ragged import load_ragged_token_count
from attn_gym._backends.cute.utils import TMA_ALIGNMENT_BYTES, CuteDType
from attn_gym.linear.short_conv._common import (
    ShortConvConfig,
    ShortConvKernel,
    _fake_dynamic_rows,
    _fake_indices,
    _fake_input,
    _fake_matrix,
    advance_sequence_bounds,
    history_dot,
    load_history,
    sequence_bounds,
    sequence_span,
    tile_sequence_bounds,
    unrolled_dot,
)
from attn_gym.linear.short_conv.activations import Activation
from attn_gym.warpdrive.cache import compile_tvm_ffi, jit_cache
from attn_gym.warpdrive.channels import Barriers
from attn_gym.warpdrive.kernel import WARP_SIZE
from attn_gym.warpdrive.protocol import unchecked
from attn_gym.warpdrive.scheduling import BoundWork
from attn_gym.warpdrive.storage import SmemPlan


@dataclass(frozen=True)
class GradientParams:
    """The tensors of one input- or weight-gradient launch."""

    x: cute.Tensor
    weight: cute.Tensor
    grad_output: cute.Tensor
    result: cute.Tensor  # grad_x, or the FP32 weight-gradient partials
    cu_seqlens: cute.Tensor | None
    initial_state: cute.Tensor | None
    tokens: Int32


class ShortConvGradientKernel(ShortConvKernel):
    """Own the compile-time activation derivative shared by the gradient kernels."""

    def __init__(
        self,
        channels: int,
        width: int,
        config: ShortConvConfig,
        dtype: CuteDType,
        d_activation,
        use_int64_offsets: bool = False,
        grid: str = "3d",
    ):
        super().__init__(channels, width, config, dtype, use_int64_offsets, grid)
        self.d_activation = d_activation

    @cute.jit
    def launch_params(self, gradient: GradientParams):
        """The launch's kernel parameters."""
        return gradient

    @cute.jit
    def time_blocks(self, tokens: Int32):
        """The launched time tiles of each channel block and batch row."""
        return cute.ceil_div(tokens, self.times_per_block)

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        weight: cute.Tensor,
        grad_output: cute.Tensor,
        result: cute.Tensor,
        cu_seqlens: cute.Tensor | None,
        initial_state: cute.Tensor | None,
        tokens: Int32,
        stream,
    ):
        """Launch the configured specialization into ``result`` (grad_x or the partials)."""
        gradient = GradientParams(
            x, weight, grad_output, result, cu_seqlens, initial_state, tokens
        )
        space = self.time_space(self.time_blocks(tokens), x.shape[0], cu_seqlens)
        self.launch(self.launch_params(gradient), space, stream)


class CausalConv1dSiluInputGradient(ShortConvGradientKernel):
    """Recompute the preactivation and apply a compile-time activation derivative."""

    kernel_kind = "dx"

    @cute.jit
    def run_item(self, params: GradientParams, thread_idx: Int32, item):
        """Compute ``times_per_block`` input-gradient tokens of one packed channel group."""
        x, weight, grad_output, grad_x = params.x, params.weight, params.grad_output, params.result
        cu_seqlens, initial_state, tokens = params.cu_seqlens, params.initial_state, params.tokens
        time_block, channel_block, batch = item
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


class CausalConv1dSiluWeightGradientPartials(ShortConvGradientKernel):
    """Compute FP32 batch/time-tile partial sums for the weight gradient."""

    kernel_kind = "dw"

    @cute.jit
    def run_item(self, params: GradientParams, thread_idx: Int32, item):
        """Compute one FP32 weight-gradient partial per tap and owned channel."""
        x, weight, grad_output = params.x, params.weight, params.grad_output
        partials = params.result
        cu_seqlens, initial_state, tokens = params.cu_seqlens, params.initial_state, params.tokens
        time_block, channel_block, batch = item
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


class _StagedOperand(NamedTuple):
    atom: cute.CopyAtom
    source: cute.Tensor
    destination: cute.Tensor
    shared: cute.Tensor


class _GradientStages(NamedTuple):
    pipeline: pipeline.PipelineTmaAsync
    x: _StagedOperand
    dy: _StagedOperand


_PAST_TOKENS = (
    "a CTA's last time tiles may start past the tokens, where TMA loads zeros and still "
    "completes the stage's transaction bytes"
)


@dataclass(frozen=True)
class TmaGradientParams:
    """A gradient launch's tensors and TMA atoms; the kernel adds the stage pipeline."""

    gradient: GradientParams
    x_atom: cute.CopyAtom
    x_tiles: cute.Tensor
    dy_atom: cute.CopyAtom
    dy_tiles: cute.Tensor
    pipeline: pipeline.PipelineTmaAsync | None = None


class ShortConvTmaKernel:
    """Share the dense two-input TMA stage layout and issue protocol.

    The protocol is raw inside the single role (see ``ShortConvKernel``), since warp 0 both
    issues the loads and consumes them with every other warp: a ``PipelineTmaAsync`` of
    ``stages`` stages over the user-initialized ``stage_barriers`` (full, then empty) and the
    ``x``/``dy`` buffers of ``smem_plan``. Warp 0 acquires a stage's empty barrier, arms its
    full barrier with both tiles' bytes and issues the two TMA loads onto it; every warp waits
    on the full barrier, reads its tokens, orders the reads with ``fence_view_async_shared``
    and ``sync_warp``, and arrives once on the empty barrier. No warpdrive check covers the
    barriers or buffers, and TMA checks do not apply to raw barrier pointers.
    """

    stages = 2
    tma_stage_tokens = 8

    def __init__(
        self,
        channels: int,
        width: int,
        config: ShortConvConfig,
        dtype: CuteDType,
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
        self.stage_barriers = Barriers(2 * self.stages)
        self.smem_plan = SmemPlan()
        self.smem_plan.buffer("x", dtype.cute_type, align=128)
        self.smem_plan.buffer("dy", dtype.cute_type, align=128)

    def smem_layouts(self) -> dict:
        return {"x": self.staged_layout(), "dy": self.staged_layout()}

    @cute.jit
    def launch_params(self, gradient: GradientParams):
        """Add matching per-batch TMA atoms for the input and output-gradient tiles."""
        atoms = self.make_tma_atoms(
            gradient.x, gradient.grad_output, gradient.tokens, gradient.cu_seqlens is not None
        )
        return TmaGradientParams(gradient, *atoms)

    @cute.kernel
    def kernel(self, params: TmaGradientParams, work: BoundWork):
        """Initialize the stage barriers before the roles' entry barrier publishes them."""
        self.begin_roles(work=work, layouts=self.smem_layouts())
        tidx, _, _ = cute.arch.thread_idx()
        channels_per_block = self.threads * self.channels_per_thread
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
            barrier_storage=self.barrier_ptr("stage_barriers"),
            tidx=tidx,
            defer_sync=True,
        )
        self.run_roles(dataclasses.replace(params, pipeline=tile_pipeline))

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
    def make_stages(self, params: TmaGradientParams, batch: Int32):
        """Partition the staged tiles of ``batch`` and start the pipeline states."""
        channels_per_block = self.threads * self.channels_per_thread
        sX, sD = self.buffer("x"), self.buffer("dy")
        cta_tiler = (self.tma_stage_tokens, channels_per_block)
        gX_tiles = cute.local_tile(params.x_tiles, cta_tiler, (None, None, batch))
        gD_tiles = cute.local_tile(params.dy_tiles, cta_tiler, (None, None, batch))
        tXsX, tXgX = cpasync.tma_partition(
            params.x_atom,
            0,
            cute.make_layout(1),
            cute.group_modes(sX, 0, 2),
            cute.group_modes(gX_tiles, 0, 2),
        )
        tDsD, tDgD = cpasync.tma_partition(
            params.dy_atom,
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
        stages = _GradientStages(
            params.pipeline,
            _StagedOperand(params.x_atom, tXgX, tXsX, sX),
            _StagedOperand(params.dy_atom, tDgD, tDsD, sD),
        )
        return stages, producer_state, consumer_state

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
        stages: _GradientStages,
        producer_state: pipeline.PipelineState,
        time_tile: Int32,
        channel_tile: Int32,
    ):
        """Issue one two-input stage and return the advanced producer state."""
        stages.pipeline.producer_acquire(producer_state)
        barrier = stages.pipeline.producer_get_barrier(producer_state)
        for operand in (stages.x, stages.dy):
            with unchecked("bounds", reason=_PAST_TOKENS):
                source = operand.source[(None, time_tile, channel_tile)]
            cute.copy(
                operand.atom,
                source,
                operand.destination[(None, producer_state.index)],
                tma_bar_ptr=barrier,
            )
        producer_state.advance()
        return producer_state

    @cute.jit
    def issue_prologue(
        self,
        stages: _GradientStages,
        producer_state: pipeline.PipelineState,
        first_time_tile: Int32,
        channel_tile: Int32,
    ):
        """Fill every pipeline stage starting at ``first_time_tile``."""
        for issued in cutlass.range_constexpr(self.stages):
            producer_state = self.issue_stage(
                stages,
                producer_state,
                first_time_tile + Int32(issued),
                channel_tile,
            )
        return producer_state

    @cute.jit
    def release_and_refill(
        self,
        stages: _GradientStages,
        producer_state: pipeline.PipelineState,
        consumer_state: pipeline.PipelineState,
        first_time_tile: Int32,
        channel_tile: Int32,
        warp_idx: Int32,
        subtile: cutlass.Constexpr,
        subtiles: cutlass.Constexpr,
    ):
        """Order the last shared reads before making this stage available to TMA again."""
        cute.arch.fence_view_async_shared()
        cute.arch.sync_warp()
        stages.pipeline.consumer_release(consumer_state)
        consumer_state.advance()
        if cutlass.const_expr(subtile + self.stages < subtiles) and warp_idx == 0:
            producer_state = self.issue_stage(
                stages,
                producer_state,
                first_time_tile + Int32(subtile + self.stages),
                channel_tile,
            )
        return producer_state, consumer_state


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
        dtype: CuteDType,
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
    def time_blocks(self, tokens: Int32):
        """Launch at most ``time_workers`` persistent workers per channel block."""
        time_blocks = cute.ceil_div(tokens, self.times_per_block)
        if cutlass.const_expr(self.time_workers > 0):
            time_blocks = cutlass.min(Int32(self.time_workers), time_blocks)
        return time_blocks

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
        stages: _GradientStages,
        producer_state: pipeline.PipelineState,
        consumer_state: pipeline.PipelineState,
        params: GradientParams,
        tidx: Int32,
        warp_idx: Int32,
        time_block: Int32,
        channel_block: Int32,
        batch: Int32,
        skip_sequence_boundaries: cutlass.Constexpr,
    ):
        """Run one staged logical time tile with an optional sequence fast path."""
        x, weight, grad_output, grad_x = params.x, params.weight, params.grad_output, params.result
        cu_seqlens, initial_state, tokens = params.cu_seqlens, params.initial_state, params.tokens
        channel_group = channel_block * self.threads + tidx
        time_start = time_block * self.times_per_block
        stage_tokens = self.tma_stage_tokens
        subtiles = self.times_per_block // stage_tokens
        first_time_tile = Int32(time_start // stage_tokens)

        dy_groups = cute.zipped_divide(grad_output, (1, self.channels_per_thread))
        dx_groups = cute.zipped_divide(grad_x, (1, self.channels_per_thread))
        sX_groups = cute.zipped_divide(stages.x.shared, (1, self.channels_per_thread, 1))
        sD_groups = cute.zipped_divide(stages.dy.shared, (1, self.channels_per_thread, 1))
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
        )

        for subtile in cutlass.range_constexpr(subtiles):
            stages.pipeline.consumer_wait(consumer_state)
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
                                        )
                                else:
                                    # Keep inactive recurrence steps from overwriting
                                    # the flushed prefix.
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
            producer_state, consumer_state = self.release_and_refill(
                stages,
                producer_state,
                consumer_state,
                first_time_tile,
                Int32(channel_block),
                warp_idx,
                subtile,
                subtiles,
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

    @cute.jit
    def run_item(self, params: TmaGradientParams, thread_idx: Int32, item):
        """Compute boundary-aware input gradients while retaining one convolution window; a
        persistent worker strides a fixed grid over the runtime-active time tiles."""
        gradient = params.gradient
        cu_seqlens = gradient.cu_seqlens
        time_block, channel_block, batch = item
        if cutlass.const_expr(cu_seqlens is not None):
            batch = Int32(0)
        warp_idx = cute.arch.make_warp_uniform(thread_idx // WARP_SIZE)
        stages, producer_state, consumer_state = self.make_stages(params, Int32(batch))
        tile = (thread_idx, warp_idx)
        if cutlass.const_expr(self.time_workers > 0):
            if warp_idx == 0:
                cpasync.prefetch_descriptor(params.x_atom)
                cpasync.prefetch_descriptor(params.dy_atom)
            active_endpoint = load_ragged_token_count(cu_seqlens)
            active_time_blocks = cute.ceil_div(active_endpoint, self.times_per_block)
            stages_per_tile = self.times_per_block // self.tma_stage_tokens
            for block in cutlass.range(time_block, active_time_blocks, cute.arch.grid_dim()[0]):
                if warp_idx == 0:
                    producer_state = self.issue_prologue(
                        stages,
                        producer_state,
                        Int32(block * stages_per_tile),
                        Int32(channel_block),
                    )
                producer_state, consumer_state = self.run_mainloop(
                    stages, producer_state, consumer_state, gradient, *tile, Int32(block),
                    channel_block, batch, False,
                )  # fmt: skip
        else:
            first_time_tile = Int32(time_block * self.times_per_block // self.tma_stage_tokens)
            if warp_idx == 0:
                cpasync.prefetch_descriptor(params.x_atom)
                cpasync.prefetch_descriptor(params.dy_atom)
                producer_state = self.issue_prologue(
                    stages,
                    producer_state,
                    first_time_tile,
                    Int32(channel_block),
                )
            # Name the states in each branch: the DSL carries a branch's state through the
            # variables it reads and rebinds, and the mainloop advances them in place.
            if cutlass.const_expr(cu_seqlens is None):
                producer_state, consumer_state = self.run_mainloop(
                    stages, producer_state, consumer_state, gradient, *tile, time_block,
                    channel_block, batch, False,
                )  # fmt: skip
            elif cute.size(cu_seqlens) == 2 and Int32(cu_seqlens[1]) == gradient.tokens:
                producer_state, consumer_state = self.run_mainloop(
                    stages, producer_state, consumer_state, gradient, *tile, time_block,
                    channel_block, batch, True,
                )  # fmt: skip
            else:
                producer_state, consumer_state = self.run_mainloop(
                    stages, producer_state, consumer_state, gradient, *tile, time_block,
                    channel_block, batch, False,
                )  # fmt: skip


class CausalConv1dSiluWeightGradientPartialsTma(
    ShortConvTmaKernel,
    CausalConv1dSiluWeightGradientPartials,
):
    """Stage physical input and output-gradient tiles through a two-stage TMA pipeline."""

    @cute.jit
    def run_item(self, params: TmaGradientParams, tidx: Int32, item):
        """Compute boundary-aware weight-gradient partials from asynchronously staged tiles."""
        x, weight, partials = params.gradient.x, params.gradient.weight, params.gradient.result
        cu_seqlens, initial_state = params.gradient.cu_seqlens, params.gradient.initial_state
        tokens = params.gradient.tokens
        time_block, channel_block, batch = item
        if cutlass.const_expr(cu_seqlens is not None):
            batch = Int32(0)
        warp_idx = cute.arch.make_warp_uniform(tidx // WARP_SIZE)
        channel_group = channel_block * self.threads + tidx
        channel = channel_group * self.channels_per_thread
        time_start = time_block * self.times_per_block
        stage_tokens = self.tma_stage_tokens
        subtiles = self.times_per_block // stage_tokens

        stages, producer_state, consumer_state = self.make_stages(params, Int32(batch))
        first_time_tile = Int32(time_start // stage_tokens)

        if warp_idx == 0:
            cpasync.prefetch_descriptor(params.x_atom)
            cpasync.prefetch_descriptor(params.dy_atom)
            producer_state = self.issue_prologue(
                stages,
                producer_state,
                first_time_tile,
                Int32(channel_block),
            )

        sX_groups = cute.zipped_divide(stages.x.shared, (1, self.channels_per_thread, 1))
        sD_groups = cute.zipped_divide(stages.dy.shared, (1, self.channels_per_thread, 1))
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
            )

        for subtile in cutlass.range_constexpr(subtiles):
            stages.pipeline.consumer_wait(consumer_state)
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
                                current[channel_offset] = stages.x.shared[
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
                                incoming[channel_offset] = stages.dy.shared[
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
            producer_state, consumer_state = self.release_and_refill(
                stages,
                producer_state,
                consumer_state,
                first_time_tile,
                Int32(channel_block),
                warp_idx,
                subtile,
                subtiles,
            )

        for channel_offset in cutlass.range_constexpr(self.channels_per_thread):
            for tap in cutlass.range_constexpr(self.width):
                partials[batch, time_block, channel + channel_offset, tap] = accumulators[
                    channel_offset, tap
                ]


@dataclass(frozen=True)
class InitialStateGradientParams:
    x: cute.Tensor
    weight: cute.Tensor
    initial_state: cute.Tensor
    grad_output: cute.Tensor
    grad_initial_state: cute.Tensor
    cu_seqlens: cute.Tensor | None
    tokens: Int32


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
        dtype: CuteDType,
        d_activation,
        grid: str,
        use_int64_offsets: bool = False,
    ):
        super().__init__(channels, width, config, dtype, d_activation, use_int64_offsets, grid)
        # The tile grid launches a sequence's history positions back to back. Folding sequences
        # into grid.x with history on grid.y separates them by a pass over all sequences,
        # which is slower. Keep them adjacent by folding history into m:
        # m = channel_block + channel_blocks * history.
        self.fold_history = grid == "2d"

    def get_name(self) -> str:
        """Name the artifact without the runtime-bound sequence axis."""
        return f"{super().get_name()}_{self.work.schedule.grid}"

    @cute.jit
    def run_item(self, params: InitialStateGradientParams, thread_idx: Int32, item):
        """Differentiate one history position and packed channel group."""
        x, weight, initial_state = params.x, params.weight, params.initial_state
        grad_output, grad_initial_state = params.grad_output, params.grad_initial_state
        cu_seqlens, tokens = params.cu_seqlens, params.tokens
        channel_block, history_offset, sequence = item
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
        params = InitialStateGradientParams(
            x, weight, initial_state, grad_output, grad_initial_state, cu_seqlens, tokens
        )
        sequences = initial_state.shape[0] // (self.width - 1)
        space = (
            (self.channel_blocks * (self.width - 1), 1, sequences)
            if cutlass.const_expr(self.fold_history)
            else (self.channel_blocks, self.width - 1, sequences)
        )
        self.launch(params, space, stream)


@jit_cache
def _compile_input_gradient(
    channels: int,
    width: int,
    dtype: CuteDType,
    config: ShortConvConfig,
    input_alignment: int,
    packed: bool,
    has_initial_state: bool,
    activation: Activation,
    use_tma: bool,
    time_workers: int = 0,
    use_int64_offsets: bool = False,
):
    """Compile the selected input-gradient kernel, optionally with a persistent TMA grid."""
    assert not use_tma or input_alignment == TMA_ALIGNMENT_BYTES
    derivative = activation.derivative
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
    dtype: CuteDType,
    config: ShortConvConfig,
    input_alignment: int,
    packed: bool,
    has_initial_state: bool,
    activation: Activation,
    use_tma: bool,
    use_int64_offsets: bool = False,
):
    """Compile the selected weight-gradient kernel with runtime batch, token and partial
    extents."""
    assert not use_tma or input_alignment == TMA_ALIGNMENT_BYTES
    derivative = activation.derivative
    sym_offset = cute.sym_int64 if use_int64_offsets else cute.sym_int32
    partials = cute.runtime.make_fake_compact_tensor(
        Float32,
        (sym_offset(), sym_offset(), channels, width),
        stride_order=(3, 2, 1, 0),
        assumed_align=16,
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
    dtype: CuteDType,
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
