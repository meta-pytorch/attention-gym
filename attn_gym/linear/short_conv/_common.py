# Copyright (c) 2025 Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Shared sequence bounds, kernel geometry, and fake tensor signatures for short convolution."""

from __future__ import annotations

from typing import ClassVar

import cutlass
from cuda.bindings import driver as cuda
from cutlass import Float32, Int32, Int64, cute

from attn_gym._backends.cute.device import upper_bound
from attn_gym._backends.cute.utils import CuteDType
from attn_gym.linear.short_conv.config import ShortConvConfig
from attn_gym.utils import cdiv
from attn_gym.warpdrive.cache import make_fake_strided_tensor
from attn_gym.warpdrive.kernel import REGS_PER_SM, WARP_SIZE, Local, RoleConfig, WarpSpecialized, role
from attn_gym.warpdrive.scheduling import BoundWork, OneShot, PdlWait, WorkStream


@cute.jit
def sequence_bounds(cu_seqlens: cute.Tensor, time: Int32):
    """Find the packed sequence containing a physical token position."""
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
    by the packed-input contract; ``sequence_bounds`` is a binary search.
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
def last_sequence_starting_at(cu_seqlens: cute.Tensor, sequence: Int32, start: Int32):
    """Return the last sequence at or after ``sequence`` that starts at ``start``.

    Given ``cu_seqlens[sequence] == start`` before the active endpoint, this is the non-empty
    sequence starting there, past any empty ones. The binary search takes fixed power-of-two
    steps: ``upper_bound``'s loop, in its place, made ptxas spill the large paged-prefill tile
    under its register cap.
    """
    sequences = Int32(cute.size(cu_seqlens)) - 1
    for bit in cutlass.range_constexpr(30, -1, -1):
        # Subtraction avoids overflowing past the last sequence.
        if (1 << bit) < sequences - sequence:  # noqa: SIM102
            if Int32(cu_seqlens[sequence + (1 << bit)]) <= start:
                sequence = sequence + (1 << bit)
    return sequence


@cute.jit
def unrolled_dot(
    inputs: cute.Tensor,
    weights: cute.Tensor,
    input_offset: cutlass.Constexpr,
    width: cutlass.Constexpr,
):
    """Build a descending compile-time convolution dot product.

    Explicit FMAs keep the accumulation independent of masking and of the compiler's
    contraction choices, which otherwise change with the surrounding code (a product shared
    with another expression is not fused): forward, paged prefill and decode round alike.
    """
    last_tap = width - 1
    value = inputs[(None, input_offset + last_tap)].load().to(Float32) * weights[(None, last_tap)].load()
    for step in cutlass.range_constexpr(width - 1):
        tap = width - 2 - step
        value = cute.math.fma(inputs[(None, input_offset + tap)].load().to(Float32), weights[(None, tap)].load(), value)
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
            values.store(state_groups[((0, 0, None), (slot, state_offset, channel_group))].load().to(Float32))
    return values.load()


@cute.jit
def history_dot(
    inputs: cute.Tensor,
    weights: cute.Tensor,
    state: cute.Tensor | None,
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

    ``state`` is implicit zero history, compact channel-grouped history, or a paged pool when
    ``state_indices`` is given. All three use ``unrolled_dot``, so even the paged forward's
    outputs past its tile (NOTE [Fused paged history advance]) match the compact-state
    forward bit for bit.
    """
    taps = cute.make_rmem_tensor((channels_per_thread, width), Float32)
    for tap in cutlass.range_constexpr(width):
        input_time = output_time + tap - (width - 1)
        input_value = cute.make_rmem_tensor((channels_per_thread,), Float32)
        if input_time >= sequence_start:
            input_value.store(inputs[(None, input_offset + tap)].load().to(Float32))
        elif cutlass.const_expr(state is None):
            input_value.fill(Float32(0.0))
        elif cutlass.const_expr(state_indices is None):
            input_value.store(load_history(state, sequence, input_time, sequence_start, channel_group, width))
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
        taps[(None, tap)].store(input_value.load())
    return unrolled_dot(taps, weights, 0, width)


class ShortConvKernel(WarpSpecialized):
    """Own static channel/width geometry, schedule, artifact naming and the warpdrive frame.

    Not warp-specialized: one raw role of all ``threads // 32`` warps computes the CTA's work
    item, one channel group per thread. warpdrive supplies the kernel structure (the item from
    a ``OneShot`` stream, see NOTE [Long-sequence launch grids] and NOTE [Sequence launch
    grids], and any SMEM declared in ``smem_plan``); subclasses implement
    ``run_item(params, thread, item)``. Launches set no cluster attribute. With
    ``programmatic_launch`` they are programmatic dependent launches: every warp waits
    (``griddepcontrol.wait``, before it reads its work item) until the preceding kernel has
    finished and flushed its writes, so no memory access overlaps that kernel. A subclass may
    release its dependents before it exits (``griddepcontrol.launch_dependents``); they wait
    for the whole grid in turn. ``pdl_async_proxy`` says whether that wait is followed by the
    global proxy fence (``PdlWait(async_proxy=...)``): a kernel that accesses earlier grids'
    data through the async proxy (TMA, bulk copies) needs it.

    Every compile-time choice is a constructor argument, the input signature's included: the
    compile functions take only the kernel and derive their fake tensors from its attributes.
    ``input_alignment`` bytes bound the input's base and outer strides (``_fake_input``).
    """

    kernel_kind: ClassVar[str]
    time_tiled: ClassVar[bool] = True
    tma_stage_tokens: ClassVar[int] = 0
    pdl_async_proxy: ClassVar[bool] = True

    def __init__(
        self,
        channels: int,
        width: int,
        config: ShortConvConfig,
        dtype: CuteDType,
        input_alignment: int,
        use_int64_offsets: bool = False,
        grid: str = "3d",
        programmatic_launch: bool = False,
    ):
        self.channels = channels
        self.width = width
        self.threads = config.threads
        self.channels_per_thread = config.channels_per_thread
        self.times_per_block = config.times_per_block
        self.dtype = dtype
        self.input_alignment = input_alignment
        self.use_int64_offsets = use_int64_offsets
        self.programmatic_launch = programmatic_launch
        self.roles = {"run": RoleConfig(range(config.threads // WARP_SIZE), raw=True)}
        ready = PdlWait(async_proxy=self.pdl_async_proxy) if programmatic_launch else None
        self.work = WorkStream(schedule=OneShot(grid=grid), ready=ready)

    @role(warps=0, raw=True)
    @cute.jit
    def run(self, params, me: Local):
        """Every warp: compute this CTA's item (its validity is ignored, see NOTE [Sequence
        launch grids])."""
        _, item = self.work.single_item()
        self.run_item(params, me.tid, item)

    @cute.kernel
    def kernel(self, params, work: BoundWork):
        """Bind the item stream and any declared SMEM, then run the role."""
        self.begin_roles(work=work, layouts=self.smem_layouts())
        self.run_roles(params, entry_sync=False)

    def smem_layouts(self) -> dict:
        """The layout of each ``smem_plan`` buffer; the register-only kernels declare none."""
        return {}

    def launch_options(self) -> dict:
        """Extra ``launch`` options beyond grid and block."""
        return {}

    def register_cap(self, registers: int) -> dict:
        """Launch options bounding each thread to ``registers`` through resident CTAs per SM.

        With a bound above one CTA, CuTeDSL also derives a shared-memory carveout (0, all L1),
        which measured slower where the bound leaves the code unchanged, so the driver default
        is kept.
        """
        return {
            "min_blocks_per_mp": REGS_PER_SM // (registers * self.threads),
            "preferred_smem_carveout": int(cuda.CUshared_carveout.CU_SHAREDMEM_CARVEOUT_DEFAULT),
        }

    @cute.jit
    def launch(self, params, space, stream):
        """Launch one CTA per item of ``space``."""
        work = self.work.bind(space)
        config = self.launch_config(work)
        # Short convolution has always launched without a cluster attribute.
        del config["cluster"]
        self.kernel.set_name_prefix(self.get_name())
        self.kernel(params, work).launch(
            **config, **self.launch_options(), use_pdl=self.programmatic_launch, stream=stream
        )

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
        return x_groups[((0, 0, None), (self.upcast_offset(batch), self.upcast_offset(time), channel_group))]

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

    @cute.jit
    def zero_group(self):
        """A zero channel group, the output of a sequence without a live slot."""
        zeros = cute.make_rmem_tensor((self.channels_per_thread,), self.dtype.cute_type)
        zeros.fill(self.dtype.cute_type(0.0))
        return zeros.load()

    @property
    def channel_blocks(self) -> int:
        """Number of CTAs needed to cover the channels, with one channel group per thread."""
        return cdiv(self.channels, self.threads * self.channels_per_thread)

    def time_space(self, time_blocks, batches, cu_seqlens: cute.Tensor | None):
        """Return the time-tiled item space; see NOTE [Long-sequence launch grids]."""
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
        if self.time_tiled and self.work.schedule.grid != "3d":
            name += f"_{self.work.schedule.grid}"
        if self.use_int64_offsets:
            name += "_i64"
        if self.programmatic_launch:
            name += "_pdl"
        return name


# NOTE [Long-sequence launch grids]
# CUDA limits grid.y and grid.z to 65,535 blocks, while grid.x supports over two billion.
# Time is the only practically unbounded launch axis, so every time-tiled kernel maps time
# to grid.x, channels to grid.y, and batch to grid.z: the item space of a ``OneShot(grid="3d")``
# stream, read with ``single_item()`` as ``(time block, channel block, batch)``. A dense batch
# past 65,535 launches the ``"2d"`` variant instead, which folds the batch into grid.x and
# recovers it with one division (``_time_grid``); a space no grid can launch raises before
# compiling.

# NOTE [Sequence launch grids]
# The kernels without a time axis (decode, initial-state gradient) run one
# CTA per (channel block, row, sequence) item of a warpdrive ``OneShot`` stream and read it with
# ``single_item()``. Rows are the ``W - 1`` history positions of the initial-state
# gradient and a single row elsewhere. The sequence is the stream's ``l``. The launcher picks
# the grid with ``_sequence_grid``: the tile grid while the sequences fit grid.z, and above
# 65,535 the ``"2d"`` variant, which folds the sequence into grid.x and recovers it with one
# division. The kernels ignore ``single_item()``'s ``valid``: input validation rejects an empty
# space.


def _fake_matrix(dtype: CuteDType, rows: int, columns: int):
    """Create a row-major fake tensor for one storage-dtype specialization."""
    return cute.runtime.make_fake_compact_tensor(
        dtype.cute_type,
        (rows, columns),
        stride_order=(1, 0),
        assumed_align=16,
    )


def _fake_dynamic_rows(dtype: CuteDType, columns: int, use_int64_offsets: bool = False):
    """Create a row-major fake tensor whose row count binds at launch."""
    return cute.runtime.make_fake_compact_tensor(
        dtype.cute_type,
        (cute.sym_int64() if use_int64_offsets else cute.sym_int32(), columns),
        stride_order=(1, 0),
        assumed_align=16,
    )


def _fake_input(
    dtype: CuteDType,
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
