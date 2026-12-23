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
    advance_sequence_bounds,
    history_dot,
    last_sequence_starting_at,
    resumes_history,
    tile_sequence_bounds,
    unrolled_dot,
)
from attn_gym.linear.short_conv.activations import Activation
from attn_gym.warpdrive.cache import compile_tvm_ffi, jit_cache

# NOTE [Packed forward active endpoint]
# CUDA Graph capture fixes the physical token capacity T, while cu_seqlens[-1]
# supplies the runtime active token count L. Keep the natural capacity launch grid
# for full-length throughput, but let CTAs whose tile begins at or beyond L return
# before loading weights or allocating tile-local registers. Active CTAs also clamp
# their input window and stores to L. The inactive output suffix is intentionally
# undefined and is masked by the KDA wrapper before another operation consumes it.

# NOTE [Fused paged history advance]
# Paged prefill reads each sequence's old history and overwrites the same slot in one launch, so
# exactly one CTA per channel block, the sequence's owner, touches each slot. A non-empty
# sequence belongs to the time tile holding its first token. That tile computes the sequence's
# first W - 1 outputs, the only ones that read the old history, even where they spill past it
# (the next tile skips them), then writes the new history: the sequence's last W - 1 inputs,
# shifted behind the old history for a sequence shorter than W - 1. Empty sequences hold no
# token: CUDA Graph replays pad their requests with them, often hundreds at the active endpoint,
# too many for one CTA to walk. The packed time axis therefore begins with
# ceil(N / EMPTY_SEQUENCES_PER_ITEM) extra items, each advancing the empty sequences among a fixed
# range of sequence indices, and tiles skip empty sequences. Placing these items before the
# tiles rather than after them measured 0.82-0.89x the time on large GB300 prefills (CuTeDSL
# 4.8.1 with its bundled CUDA 13.4.59 ptxas). The gain is ptxas code generation (the tile index
# math leaves the uniform datapath), not the order itself, so re-measure on toolchain updates.
# Each thread reads and writes only its own channels, so program order puts the reads before
# the writes without a barrier.

# Per-thread register cap of the large paged-prefill default; see
# CausalConv1dPagedForward.launch_options.
PAGED_PREFILL_REGISTERS = 96

# The 16-bit paged-prefill default for capacities too large for narrow tiles; the register cap
# applies to it alone.
PAGED_PREFILL_LARGE_CONFIG = ShortConvConfig(64, 4, 8)

# Sequence indices covered by one empty-sequence item; see NOTE [Fused paged history advance].
EMPTY_SEQUENCES_PER_ITEM = 8


@dataclass(frozen=True)
class ForwardParams:
    """The tensors of one (paged) forward launch; ``state_indices`` selects paged history."""

    x: cute.Tensor
    weight: cute.Tensor
    output: cute.Tensor
    cu_seqlens: cute.Tensor | None
    initial_state: cute.Tensor | None
    state_indices: cute.Tensor | None
    has_initial_state: cute.Tensor | None
    tokens: Int32


class CausalConv1dSiluForward(ShortConvKernel):
    """Compute causal depthwise convolution followed by a compile-time activation.

    ``packed`` takes ``cu_seqlens`` and ``has_initial_state`` takes compact initial history.
    """

    kernel_kind = "fwd"

    def __init__(
        self,
        channels: int,
        width: int,
        config: ShortConvConfig,
        dtype: CuteDType,
        input_alignment: int,
        activation: Activation,
        packed: bool,
        has_initial_state: bool,
        use_int64_offsets: bool = False,
        full_time_tiles: bool = False,
        grid: str = "3d",
        zero_history: bool = False,
    ):
        super().__init__(channels, width, config, dtype, input_alignment, use_int64_offsets, grid)
        self.activation = activation
        self.packed = packed
        self.has_initial_state = has_initial_state
        # Packed input normally skips missing taps. For batch invariance, include the same
        # zero FMAs as dense input: skipping them can leave a different sign on a zero result.
        self.zero_history = zero_history
        # The exact launch grid and T % BT == 0 prove full physical tile ownership.
        # Other calls classify each CTA against the runtime active endpoint.
        self.full_time_tiles = full_time_tiles

    def get_name(self) -> str:
        name = super().get_name()
        if self.zero_history:
            return f"{name}_zerohistory"
        return f"{name}_fulltiles" if self.full_time_tiles else name

    @cute.jit
    def run_tile(
        self,
        params: ForwardParams,
        thread_idx: Int32,
        time_block: Int32,
        channel_block: Int32,
        batch: Int32,
        full_tile: cutlass.Constexpr,
        active_endpoint: Int32,
    ):
        """Compute the physical time tile owned by this CTA."""
        x, weight, output, tokens = params.x, params.weight, params.output, params.tokens
        cu_seqlens, initial_state = params.cu_seqlens, params.initial_state
        state_indices, has_initial_state = params.state_indices, params.has_initial_state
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
                if input_time >= 0 and (cutlass.const_expr(full_tile) or input_time < active_endpoint):
                    inputs[(None, input_offset)].store(self.input_group(x, batch, input_time, channel_group).load())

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

                    # A paged sequence's first W - 1 outputs read its old history, so only the tile
                    # holding its first token computes them; see NOTE [Fused paged history advance].
                    owned = True
                    if cutlass.const_expr(state_indices is not None and time_offset < self.width - 2):
                        owned = sequence_start >= time_start or time - (self.width - 1) >= sequence_start
                    if owned:
                        if cutlass.const_expr(initial_state is not None or self.zero_history):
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
                                        value = cute.math.fma(
                                            inputs[(None, time_offset + tap)].load().to(Float32),
                                            weights[(None, tap)].load(),
                                            value,
                                        )
                        value = self.activation.forward(value).to(self.dtype.cute_type)
                        if cutlass.const_expr(state_indices is not None):  # noqa: SIM102
                            if state_indices[sequence] <= 0:
                                value = self.zero_group()
                        self.row_group(output_groups, batch, time, tokens, channel_group).store(value)
            if cutlass.const_expr(state_indices is not None):
                self.advance_owned_histories(
                    params,
                    batch,
                    Int32(time_start),
                    tile_sequence,
                    tile_sequence_start,
                    tile_sequence_end,
                    active_endpoint,
                    channel_group,
                )

    @cute.jit
    def run_item(self, params: ForwardParams, thread_idx: Int32, item):
        """Dispatch one capacity tile using the runtime packed endpoint."""
        time_block, channel_block, batch = item
        time_start = time_block * self.times_per_block
        active_endpoint = Int32(params.tokens)
        if cutlass.const_expr(params.cu_seqlens is not None):
            active_endpoint = load_ragged_token_count(params.cu_seqlens)
        tile = (params, thread_idx, time_block, channel_block, batch)
        if cutlass.const_expr(params.cu_seqlens is None and self.full_time_tiles):
            self.run_tile(*tile, True, active_endpoint)
        else:
            # Subtraction avoids overflowing the last physical tile's upper edge.
            if active_endpoint - time_start >= self.times_per_block:
                self.run_tile(*tile, True, active_endpoint)
            elif time_start < active_endpoint:
                self.run_tile(*tile, False, active_endpoint)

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
        params = ForwardParams(x, weight, output, cu_seqlens, initial_state, None, None, tokens)
        time_blocks = cute.ceil_div(tokens, self.times_per_block)
        self.launch(params, self.time_space(time_blocks, x.shape[0], cu_seqlens), stream)


class CausalConv1dPagedForward(CausalConv1dSiluForward):
    """Launch forward with direct paged-history addressing, advancing each selected history in
    place (NOTE [Fused paged history advance]).

    ``use_has_initial_state`` takes the fresh-slot mask ``has_initial_state``.
    """

    kernel_kind = "paged_fwd"

    def __init__(
        self,
        channels: int,
        width: int,
        config: ShortConvConfig,
        dtype: CuteDType,
        input_alignment: int,
        activation: Activation,
        packed: bool,
        use_has_initial_state: bool,
        use_int64_offsets: bool = False,
        grid: str = "3d",
    ):
        super().__init__(
            channels,
            width,
            config,
            dtype,
            input_alignment,
            activation,
            packed,
            has_initial_state=True,
            use_int64_offsets=use_int64_offsets,
            grid=grid,
        )
        self.use_has_initial_state = use_has_initial_state

    def launch_options(self) -> dict:
        """Launch options holding the large-prefill default at the unfused register count.

        Measured on GB300 with CuTeDSL 4.8.1 and its bundled CUDA 13.4.59 ptxas: for the 16-bit,
        width-4 ``PAGED_PREFILL_LARGE_CONFIG``, ptxas left to itself takes 108 registers, which
        leaves 9 CTAs per SM (1.12x slower on a 16 x 8192-token prefill). Bounded to 96
        registers, the separate forward's count and the most that keeps 10 CTAs per SM, it spills
        16 bytes (11 local accesses) and is still the faster build. Re-check the cap when the
        toolchain or this kernel changes. Other schedules keep ptxas's choice: they are
        unmeasured, or serve prefills too small to fill the GPU.
        """
        config = ShortConvConfig(self.threads, self.channels_per_thread, self.times_per_block)
        if not (
            self.width == 4
            and config == PAGED_PREFILL_LARGE_CONFIG
            and self.dtype.cute_type.width == 16
            and self.input_alignment == 8
            and not self.use_int64_offsets
            and self.activation.name in ("silu", None)
        ):
            return {}
        return self.register_cap(PAGED_PREFILL_REGISTERS)

    @cute.jit
    def run_item(self, params: ForwardParams, thread_idx: Int32, item):
        """Run one capacity tile, or advance one range of empty packed sequences (NOTE [Fused
        paged history advance])."""
        if cutlass.const_expr(params.cu_seqlens is None):
            CausalConv1dSiluForward.run_item(self, params, thread_idx, item)
        else:
            time_block, channel_block, batch = item
            empty_blocks = cute.ceil_div(cute.size(params.state_indices), EMPTY_SEQUENCES_PER_ITEM)
            if time_block >= empty_blocks:
                CausalConv1dSiluForward.run_item(
                    self, params, thread_idx, (time_block - empty_blocks, channel_block, batch)
                )
            else:
                channel_group = channel_block * self.threads + thread_idx
                if channel_group * self.channels_per_thread < self.channels:
                    self.advance_empty_histories(params, time_block, channel_group)

    @cute.jit
    def advance_owned_histories(
        self,
        params: ForwardParams,
        batch: Int32,
        time_start: Int32,
        tile_sequence: Int32,
        tile_sequence_start: Int32,
        tile_sequence_end: Int32,
        active_endpoint: Int32,
        channel_group: Int32,
    ):
        """Advance every non-empty sequence starting in this tile; see NOTE [Fused paged history
        advance].

        The tile's sequence bounds come from its entry lookup, so a tile that holds no sequence
        start loads nothing more. Empty sequences between two owned ones are skipped by one
        search, not walked.
        """
        cu_seqlens = params.cu_seqlens
        if cutlass.const_expr(cu_seqlens is None):
            if time_start == 0:
                self.advance_history(params, batch, batch, Int32(0), params.tokens, time_start, channel_group)
        else:
            # The tile's first sequence starts at its first token, or in an earlier tile. Each
            # iteration starts with cu_seqlens[sequence] == start.
            sequence = tile_sequence + 1
            start = tile_sequence_end
            if tile_sequence_start == time_start:
                sequence = tile_sequence
                start = time_start
            # Subtraction avoids overflowing the last physical tile's upper edge.
            while start - time_start < self.times_per_block and start < active_endpoint:
                end = Int32(cu_seqlens[sequence + 1])
                if end == start:
                    sequence = last_sequence_starting_at(cu_seqlens, sequence, start)
                    end = Int32(cu_seqlens[sequence + 1])
                self.advance_history(params, batch, sequence, start, end, time_start, channel_group)
                sequence = sequence + 1
                start = end

    @cute.jit
    def advance_history(
        self,
        params: ForwardParams,
        batch: Int32,
        sequence: Int32,
        sequence_start: Int32,
        sequence_end: Int32,
        time_start: Int32,
        channel_group: Int32,
    ):
        """Compute a sequence's early outputs past the tile at ``time_start``, which holds its first
        token and read its old history, then overwrite its slot with the new history."""
        x, state, state_indices = params.x, params.initial_state, params.state_indices
        slot = state_indices[sequence]
        output_groups = cute.zipped_divide(params.output, (1, self.channels_per_thread))
        for offset in cutlass.range_constexpr(1, self.width - 1):
            # Both differences avoid overflowing past the sequence end or the tile.
            if offset < sequence_end - sequence_start and sequence_start - time_start + offset >= self.times_per_block:
                time = sequence_start + offset
                # Reloaded here so the tile loop's weights die with it.
                weights = self.load_weights(params.weight, channel_group * self.channels_per_thread)
                window = cute.make_rmem_tensor((self.channels_per_thread, self.width), self.dtype.cute_type)
                window.fill(self.dtype.cute_type(0.0))
                for tap in cutlass.range_constexpr(self.width):
                    input_time = time + tap - (self.width - 1)
                    if input_time >= sequence_start:
                        window[(None, tap)].store(self.input_group(x, batch, input_time, channel_group).load())
                value = history_dot(
                    window,
                    weights,
                    state,
                    sequence,
                    time,
                    sequence_start,
                    0,
                    channel_group,
                    self.channels_per_thread,
                    self.width,
                    state_indices,
                    params.has_initial_state,
                )
                value = self.activation.forward(value).to(self.dtype.cute_type)
                if slot <= 0:
                    value = self.zero_group()
                self.row_group(output_groups, batch, time, params.tokens, channel_group).store(value)
        self.write_history(params, batch, sequence, sequence_start, sequence_end, slot, channel_group)

    @cute.jit
    def advance_empty_histories(self, params: ForwardParams, empty_block: Int32, channel_group: Int32):
        """Advance the empty sequences among the ``empty_block``-th range of sequence indices. The
        range's offsets load together, before any slot is written."""
        cu_seqlens = params.cu_seqlens
        sequences = Int32(cute.size(cu_seqlens)) - 1
        first = empty_block * EMPTY_SEQUENCES_PER_ITEM
        offsets = cute.make_rmem_tensor((EMPTY_SEQUENCES_PER_ITEM + 1,), Int32)
        for index in cutlass.range_constexpr(EMPTY_SEQUENCES_PER_ITEM + 1):
            if first + index <= sequences:
                offsets[index] = cu_seqlens[first + index]
        for index in cutlass.range_constexpr(EMPTY_SEQUENCES_PER_ITEM):
            sequence = first + index
            if sequence < sequences and offsets[index] == offsets[index + 1]:
                start = offsets[index]
                slot = params.state_indices[sequence]
                self.write_history(params, Int32(0), sequence, start, start, slot, channel_group)

    @cute.jit
    def write_history(
        self,
        params: ForwardParams,
        batch: Int32,
        sequence: Int32,
        sequence_start: Int32,
        sequence_end: Int32,
        slot: Int32,
        channel_group: Int32,
    ):
        """Overwrite a live slot with the sequence's last W - 1 inputs behind its old history."""
        if slot > 0:
            state_groups = cute.zipped_divide(params.initial_state, (1, 1, self.channels_per_thread))
            # Read every new row before writing any: a short sequence shifts old rows down.
            rows = cute.make_rmem_tensor((self.channels_per_thread, self.width - 1), self.dtype.cute_type)
            rows.fill(self.dtype.cute_type(0.0))
            for row in cutlass.range_constexpr(self.width - 1):
                input_time = sequence_end - (self.width - 1) + row
                if input_time >= sequence_start:
                    rows[(None, row)].store(self.input_group(params.x, batch, input_time, channel_group).load())
                elif resumes_history(params.has_initial_state, sequence):
                    source = (slot, row + sequence_end - sequence_start, channel_group)
                    rows[(None, row)].store(state_groups[((0, 0, None), source)].load())
            for row in cutlass.range_constexpr(self.width - 1):
                state_groups[((0, 0, None), (slot, row, channel_group))].store(rows[(None, row)].load())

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
        params = ForwardParams(x, weight, output, cu_seqlens, state, state_indices, has_initial_state, tokens)
        time_blocks = cute.ceil_div(tokens, self.times_per_block)
        if cutlass.const_expr(cu_seqlens is not None):
            # See NOTE [Fused paged history advance].
            time_blocks += cute.ceil_div(cute.size(state_indices), EMPTY_SEQUENCES_PER_ITEM)
        space = self.time_space(time_blocks, cute.size(state_indices), cu_seqlens)
        self.launch(params, space, stream)


@dataclass(frozen=True)
class DecodeParams:
    x: cute.Tensor
    weight: cute.Tensor
    output: cute.Tensor
    state: cute.Tensor
    state_indices: cute.Tensor | None
    has_initial_state: cute.Tensor | None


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
        input_alignment: int,
        activation: Activation,
        paged: bool,
        grid: str,
        state_alignment: int,
        use_has_initial_state: bool = False,
        programmatic_launch: bool = False,
    ):
        """``paged`` takes ``state_indices``; ``use_has_initial_state`` takes the fresh-slot
        mask. ``state_alignment`` bytes bound the state pool's slot stride, as
        ``input_alignment`` bounds the input's row stride."""
        assert channels % config.channels_per_thread == 0, (
            f"decode channels ({channels}) must be divisible by channels_per_thread ({config.channels_per_thread})"
        )
        super().__init__(
            channels, width, config, dtype, input_alignment, grid=grid, programmatic_launch=programmatic_launch
        )
        self.activation = activation
        self.paged = paged
        self.state_alignment = state_alignment
        self.use_has_initial_state = use_has_initial_state

    def get_name(self) -> str:
        """Name the artifact without the runtime-bound sequence axis."""
        return f"{super().get_name()}_sa{self.state_alignment}_his{int(self.use_has_initial_state)}_{self.work.schedule.grid}"

    def launch_options(self) -> dict:
        """Launch options pinning decode at 32 registers (a full SM: 2048 threads, at most 32
        CTAs).

        Only the measured case gets them: width 4, 4 x 16-bit channels per thread loaded as one
        vector, 64-256 threads, a built-in activation and the initial-state flag. Unbounded,
        ptxas gives the BF16 ones more registers, which costs resident CTAs per SM, and all fit
        32 without spilling. Wider groups (8 x 16-bit, 4 x FP32), scalar loads and width 5 spill
        at 32, and the other measured decodes compile to the same code under the bound, so they
        keep ptxas's choice.
        """
        if not (
            self.use_has_initial_state
            and self.width == 4
            and self.channels_per_thread == 4
            and self.dtype.cute_type.width == 16
            and self.input_alignment == 8
            and self.threads in (64, 128, 256)
            and self.activation.name in ("silu", None)
        ):
            return {}
        return self.register_cap(32)

    @cute.jit
    def run_item(self, params: DecodeParams, thread_idx: Int32, item):
        """Advance one packed channel group of one sequence's history."""
        x, weight, output, state = params.x, params.weight, params.output, params.state
        state_indices, has_initial_state = params.state_indices, params.has_initial_state
        channel_block, _, sequence = item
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
                weights = self.load_weight_group(weight, channel_group)

                taps = cute.make_rmem_tensor((self.channels_per_thread, self.width), self.dtype.cute_type)
                if resumes_history(has_initial_state, sequence):
                    for row in cutlass.range_constexpr(self.width - 1):
                        taps[(None, row)].store(state_groups[((0, 0, None), (slot, row, channel_group))].load())
                else:
                    # Fresh slots may contain NaNs: never load their old history.
                    taps.fill(self.dtype.cute_type(0.0))
                taps[(None, self.width - 1)].store(x_groups[((0, None), (sequence, channel_group))].load())
                if cutlass.const_expr(self.programmatic_launch):
                    # Every load is issued: let the next kernel launch into the tail. It still waits
                    # for this grid to finish before reading its outputs.
                    cute.arch.griddepcontrol_launch_dependents()

                output_groups[((0, None), (sequence, channel_group))].store(
                    self.activation.forward(unrolled_dot(taps, weights, 0, self.width)).to(self.dtype.cute_type)
                )
                for row in cutlass.range_constexpr(self.width - 1):
                    state_groups[((0, 0, None), (slot, row, channel_group))].store(taps[(None, row + 1)].load())
            else:
                output_groups[((0, None), (sequence, channel_group))].store(self.zero_group())

    @cute.jit
    def load_weight_group(self, weight: cute.Tensor, channel_group):
        """Load this thread's ``[channels_per_thread, W]`` weights, one contiguous block of the
        ``[C, W]`` matrix, with the widest vectors its alignment allows (per-element loads
        merge only within one channel's taps).

        Decode's counterpart of ``load_weights``. The forward and backward kernels keep the
        per-element loads: the vector form, measured only on decode, would change their code
        generation, including the register-capped paged prefill's.
        """
        source = cute.zipped_divide(weight, (self.channels_per_thread, self.width))[((None, None), (channel_group, 0))]
        staged = cute.make_fragment_like(source)
        cute.autovec_copy(source, staged)
        weights = cute.make_rmem_tensor((self.channels_per_thread, self.width), Float32)
        weights.store(staged.load().to(Float32))
        return weights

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
        params = DecodeParams(x, weight, output, state, state_indices, has_initial_state)
        self.launch(params, (self.channel_blocks, 1, cute.size(x, mode=[0])), stream)


@jit_cache
def _compile_forward(op: CausalConv1dSiluForward):
    """Compile forward with runtime batch, token, and sequence extents and input strides."""
    dtype, channels, use_int64_offsets = op.dtype, op.channels, op.use_int64_offsets
    return compile_tvm_ffi(
        op,
        _fake_input(dtype, channels, op.input_alignment, use_int64_offsets),
        _fake_matrix(dtype, channels, op.width),
        _fake_dynamic_rows(dtype, channels, use_int64_offsets),
        _fake_indices(op.packed),
        _fake_dynamic_rows(dtype, channels, use_int64_offsets) if op.has_initial_state else None,
        Int32(0),
    )


def _fake_decode_state(dtype: CuteDType, width: int, channels: int, state_alignment: int | None = None):
    """Create a state pool with a dynamic slot stride and compact slot contents.

    ``state_alignment`` bytes bound the slot stride, so a channel group of any slot loads and
    stores as one vector; without it every access is a scalar element access.
    """
    divisibility = 1 if state_alignment is None else state_alignment * 8 // dtype.cute_type.width
    return cute.runtime.make_fake_tensor(
        dtype.cute_type,
        (cute.sym_int32(), width - 1, channels),
        stride=(
            cute.sym_int64(divisibility=divisibility),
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
def _compile_paged_forward(op: CausalConv1dPagedForward):
    """Compile paged forward with runtime batch, token, and sequence counts and input strides."""
    return compile_tvm_ffi(
        op,
        _fake_input(op.dtype, op.channels, op.input_alignment, op.use_int64_offsets),
        _fake_matrix(op.dtype, op.channels, op.width),
        _fake_dynamic_rows(op.dtype, op.channels, op.use_int64_offsets),
        _fake_indices(op.packed),
        _fake_decode_state(op.dtype, op.width, op.channels),
        _fake_indices(True),
        _fake_has_initial_state(op.use_has_initial_state),
        Int32(0),
    )


@jit_cache
def _compile_decode(op: CausalConv1dSiluDecode):
    """Compile one decode specialization, shared across batch sizes within a grid and launch
    class (NOTE [Programmatic decode launches]) and pool depths."""
    return compile_tvm_ffi(
        op,
        _fake_input(op.dtype, op.channels, op.input_alignment, outer_modes=1),
        _fake_matrix(op.dtype, op.channels, op.width),
        _fake_dynamic_rows(op.dtype, op.channels),
        _fake_decode_state(op.dtype, op.width, op.channels, op.state_alignment),
        _fake_indices(op.paged),
        _fake_has_initial_state(op.use_has_initial_state),
    )


@dataclass(frozen=True)
class SpecDecodeParams:
    """The tensors one launch reads and writes."""

    x: cute.Tensor
    weight: cute.Tensor
    output: cute.Tensor
    state: cute.Tensor
    state_indices: cute.Tensor
    cu_seqlens: cute.Tensor
    checkpoint_slots: cute.Tensor


class CausalConv1dSpecDecode(ShortConvKernel):
    """Convolve speculative verify rows and save each token's history to its checkpoint slot.

    CTA ``(channel_block, sequence)`` owns ``threads * channels_per_thread`` channels of row
    ``sequence``: tokens ``cu_seqlens[sequence] .. cu_seqlens[sequence + 1]`` of ``x``, whose
    history is the ``[W - 1, C]`` slot ``state_indices[sequence]``. Each thread loads its
    channels' ``W - 1`` history rows into a register window before any store, then walks the
    row's tokens in chunks of ``tokens_per_chunk``: it loads the chunk's inputs and checkpoint
    slots, then for each token writes the output and the history after it to slot
    ``checkpoint_slots[sequence, t]``.
    Non-positive checkpoint slots and tokens past the table's last column save nothing. A
    non-positive read slot produces zero output and saves nothing; empty rows are untouched.
    Each CTA also zeroes every ``N``-th output row outside ``[cu_seqlens[0], cu_seqlens[-1])``
    for its channels.

    In a sliding pool (slot stride ``S`` dividing ``C``) slot ``s + C / S`` shares ``W - 2`` rows
    with slot ``s``. When a token's checkpoint slot is one row after the previous token's, the
    thread just wrote those rows with the same values, so it writes only the new last row: a row
    of ``k + 1`` tokens over consecutive rows stores ``W - 1 + k`` rows.

    The caller owns ``0 <= cu_seqlens[0] <= ... <= cu_seqlens[N] <= T``; the kernel only clamps
    the row ends and the leading padding to ``T``. Token, row, slot and table counts and the
    slot stride are runtime values; only the bucketed chunk size depends on the table width. There is no shared memory and no cross-thread
    communication: each thread reads and writes only its own channel group, and the slot's reads
    all precede its writes in that thread's program order.
    """

    kernel_kind = "spec_decode"
    time_tiled = False

    def __init__(
        self,
        channels: int,
        width: int,
        config: ShortConvConfig,
        dtype: CuteDType,
        input_alignment: int,
        state_alignment: int,
        activation: Activation,
        grid: str,
        tokens_per_chunk: int,
        use_int64_offsets: bool = False,
    ):
        """``state_alignment`` bytes bound the pool's slot stride, as ``input_alignment`` bounds
        the input's row stride. ``tokens_per_chunk`` tokens load their inputs and checkpoint
        slots before any of their stores, so a row of at most that many tokens waits for memory
        once; the launcher buckets it from the checkpoint table's width."""
        assert channels % config.channels_per_thread == 0, (
            f"spec decode channels ({channels}) must be divisible by channels_per_thread ({config.channels_per_thread})"
        )
        super().__init__(channels, width, config, dtype, input_alignment, use_int64_offsets, grid)
        self.state_alignment = state_alignment
        self.activation = activation
        self.tokens_per_chunk = tokens_per_chunk

    def get_name(self) -> str:
        """Name the artifact without the runtime-bound token, row, slot and table counts."""
        return (
            f"{super().get_name()}_a{self.input_alignment}_sa{self.state_alignment}"
            f"_p{self.tokens_per_chunk}_{self.work.schedule.grid}"
        )

    @cute.jit
    def run_item(self, params: SpecDecodeParams, thread_idx: Int32, item):
        """Verify one channel group of one row (see the class docstring)."""
        W, cpt = self.width, self.channels_per_thread
        channel_block, _, sequence = item
        group = channel_block * self.threads + thread_idx
        if group * cpt < self.channels:
            x = cute.zipped_divide(params.x, (1, cpt))
            output = cute.zipped_divide(params.output, (1, cpt))
            state = cute.zipped_divide(params.state, (1, 1, cpt))
            tokens = Int32(cute.size(params.x, mode=[0]))
            sequences = cute.size(params.cu_seqlens) - 1
            row = self.upcast_offset(sequence)
            bos = Int32(params.cu_seqlens[sequence])
            eos = cutlass.min(Int32(params.cu_seqlens[sequence + 1]), tokens)
            read_slot = Int32(params.state_indices[row])

            if read_slot <= 0:
                for token in cutlass.range(bos, eos, unroll=1):
                    output[((0, None), (self.upcast_offset(token), group))].store(self.zero_group())
            elif eos > bos:
                weights = self.load_weights(params.weight, group * cpt)
                chunk_tokens = self.tokens_per_chunk
                # Columns 0 .. W - 2 hold the history before the chunk, then the chunk's inputs.
                window = cute.make_rmem_tensor((cpt, W - 1 + chunk_tokens), self.dtype.cute_type)
                for column in cutlass.range_constexpr(W - 1):
                    window[(None, column)].store(state[((0, 0, None), (read_slot, column, group))].load())
                slot_stride = params.state.layout.stride[0]
                length = eos - bos
                table = params.checkpoint_slots[row, None]
                table_width = Int32(cute.size(table))
                slots = cute.make_rmem_tensor((chunk_tokens,), Int32)
                previous_slot = Int32(0)
                for chunk in cutlass.range(0, length, chunk_tokens, unroll=1):
                    # Issue the chunk's input and slot loads before its stores; indices past the
                    # row or the table repeat the last one and save nothing.
                    for index in cutlass.range_constexpr(chunk_tokens):
                        step = chunk + index
                        token = self.upcast_offset(bos + cutlass.min(step, length - 1))
                        window[(None, W - 1 + index)].store(x[((0, None), (token, group))].load())
                        slots[index] = Int32(table[cutlass.min(step, table_width - 1)])
                        if step >= table_width:
                            slots[index] = Int32(0)
                    for index in cutlass.range_constexpr(chunk_tokens):
                        step = chunk + index
                        if step < length:
                            value = unrolled_dot(window, weights, index, W)
                            output[((0, None), (self.upcast_offset(bos + step), group))].store(
                                self.activation.forward(value).to(self.dtype.cute_type)
                            )
                            slot = slots[index]
                            if slot > 0:
                                # One row apart in memory. Multiplying avoids C / S, whose division
                                # slowed B200 calls by up to 27% (BF16, W = 4, C = 6144, k = 7).
                                if (previous_slot > 0) & ((slot - previous_slot) * slot_stride == self.channels):
                                    state[((0, 0, None), (slot, W - 2, group))].store(
                                        window[(None, W - 1 + index)].load()
                                    )
                                else:
                                    for column in cutlass.range_constexpr(W - 1):
                                        state[((0, 0, None), (slot, column, group))].store(
                                            window[(None, index + 1 + column)].load()
                                        )
                            previous_slot = slot
                    for column in cutlass.range_constexpr(W - 1):
                        window[(None, column)].store(window[(None, chunk_tokens + column)].load())

            # Padding rows before the first and after the last packed token.
            first = cutlass.min(Int32(params.cu_seqlens[0]), tokens)
            last = Int32(params.cu_seqlens[sequences])
            self.zero_padding(output, group, Int32(0), first, sequence, sequences)
            self.zero_padding(output, group, last, tokens, sequence, sequences)

    @cute.jit
    def zero_padding(self, output: cute.Tensor, group, begin, end, sequence, sequences):
        """Zero this CTA's share of padding rows ``[begin, end)``: every ``sequences``-th row from
        ``begin + sequence``.

        The loop counts rows because a token index stepped past ``end`` can exceed int32.
        """
        padding = end - begin
        if sequence < padding:
            for index in cutlass.range((padding - sequence - 1) // sequences + 1, unroll=1):
                token = begin + sequence + index * sequences
                output[((0, None), (self.upcast_offset(token), group))].store(self.zero_group())

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        weight: cute.Tensor,
        output: cute.Tensor,
        state: cute.Tensor,
        state_indices: cute.Tensor,
        cu_seqlens: cute.Tensor,
        checkpoint_slots: cute.Tensor,
        stream,
    ):
        """Launch one CTA per (channel block, row)."""
        params = SpecDecodeParams(x, weight, output, state, state_indices, cu_seqlens, checkpoint_slots)
        self.launch(params, (self.channel_blocks, 1, cute.size(cu_seqlens) - 1), stream)


@jit_cache
def _compile_spec_decode(op: CausalConv1dSpecDecode):
    """Compile one specialization, shared across token, row, slot and table counts and slot
    strides."""
    sym_int = cute.sym_int64 if op.use_int64_offsets else cute.sym_int32
    return compile_tvm_ffi(
        op,
        _fake_input(op.dtype, op.channels, op.input_alignment, op.use_int64_offsets, outer_modes=1),
        _fake_matrix(op.dtype, op.channels, op.width),
        _fake_dynamic_rows(op.dtype, op.channels, op.use_int64_offsets),
        # Slot offsets stay 32-bit unless the pool needs 64-bit ones.
        cute.runtime.make_fake_tensor(
            op.dtype.cute_type,
            (cute.sym_int32(), op.width - 1, op.channels),
            stride=(sym_int(divisibility=op.state_alignment * 8 // op.dtype.cute_type.width), op.channels, 1),
            assumed_align=16,
        ),
        cute.runtime.make_fake_tensor(Int32, (sym_int(),), stride=(sym_int(),), assumed_align=4),
        _fake_indices(True),
        cute.runtime.make_fake_tensor(
            Int32, (sym_int(), cute.sym_int32()), stride=(sym_int(), sym_int()), assumed_align=4
        ),
    )
