# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Derived from cudnn-frontend v1.30.0 (python/cudnn/linear_attention/frost/kernel/kda_*_f16.py
# pointer loads and barrier wrappers), rewritten by Attention Gym in 2026 for the warpdrive KDA
# forward ports.

"""Helpers shared by the warpdrive KDA kernels: raw TMEM-handoff barrier ops, swizzled SMEM
offsets, staged operands and the upstream pointer loads and stores."""

from typing import NamedTuple

import cutlass
import torch
from cutlass import Float32, Int32, Int64, cute
from cutlass.cute.arch import inline_ptx
from cutlass.cute.nvgpu import tcgen05

from attn_gym.warpdrive import AFTER_FENCE_COVERED, BEFORE_FENCE_COVERED
from attn_gym.warpdrive.cache import make_fake_compact_tensor
from attn_gym.warpdrive.thread_sync import tcgen05_after_thread_sync, tcgen05_before_thread_sync

from .blockwise_inverse import invert_unit_lower_16x16_fragments, invert_unit_lower_16x16_tf32
from .common import CUTE_DTYPES, RCP_LN2, uncut_work_items
from .common import KDA_B_T as B_T
from .ptx import (
    elect_sync,
    f16x2_to_f32,
    fadd2,
    ffma2,
    fmul2,
    fp32_to_fp16,
    ld_global_v,
    ld_shared_f32,
    ldmatrix,
    mma_step,
    mma_step_tf32,
    shfl_bfly,
    st_global_v,
    st_shared_v4,
    stmatrix,
    swizzle_xor_128b,
    tf32_round,
    tmem_ld,
    tmem_st,
)
from .umma import (
    SWIZZLE_32B,
    MmaDesc,
    desc_opaque,
    instr_desc,
    mma_ts_op,
    mma_ts_tf32_op,
    smem_desc,
    tf32_k_major_desc,
)


def uncut_work(cu_seqlens: torch.Tensor, heads: int, tiles_per_head: int = 1):
    """Standalone KDA's longest-first table, count and zeroed scheduler."""
    items, count = uncut_work_items(cu_seqlens, heads, tiles_per_head, b_t=B_T, dstate_dst=True)
    return items, count, torch.zeros(1, dtype=torch.int32, device=cu_seqlens.device)


@cute.jit
def spin_wait(bar, phase, fence: cutlass.Constexpr[bool] = True):
    """Hint-less ``mbarrier.try_wait.parity`` loop (the upstream kernels' ``spin=True`` wait):
    ptxas keeps it a ``SYNCS.PHASECHK`` retry branch, without the ``NANOSLEEP`` of the
    suspend-hint form that ``cute.arch.mbarrier_wait`` (and so a channel wait) emits. Then
    ``tcgen05.fence::after_thread_sync``, which orders the caller's later tcgen05 operations
    after the wait (PTX ISA 9.7.18.6.3), as a managed wait in a TMEM role does; ``fence=False``
    omits it where a later wait's fence precedes the caller's next tcgen05 operation
    (``AFTER_FENCE_COVERED``)."""
    inline_ptx(
        "{\n\t.reg .pred P1;\n\tLAB_WAIT:\n\t"
        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 P1, [$0], $1;\n\t"
        "@P1 bra.uni DONE;\n\tbra.uni LAB_WAIT;\n\tDONE:\n\t}",
        read_only_args=[Int32(bar.toint()), Int32(phase)],
    )
    if cutlass.const_expr(fence):
        tcgen05_after_thread_sync()


@cute.jit
def warp_arrive(bar, fence: cutlass.Constexpr[bool] = True):
    """One arrival per warp after all its lanes (the ``Warps`` signal): every lane fences its
    tcgen05 operations (``tcgen05.fence::before_thread_sync``; ``fence=False`` omits it where an
    earlier fence already follows them, ``BEFORE_FENCE_COVERED``), then the warp sync orders
    every lane's prior accesses and completion waits before the elected lane's arrive."""
    if cutlass.const_expr(fence):
        tcgen05_before_thread_sync()
    cute.arch.sync_warp()
    if elect_sync():
        cute.arch.mbarrier_arrive(bar)


@cute.jit
def umma_commit(bar, elect):
    """``tcgen05.commit`` of the issuing lane's MMAs to ``bar``."""
    if elect:
        cute.nvgpu.tcgen05.commit(bar)


@cute.jit
def box128(row, col):
    """16-bit ``(row, col)`` in segment-major 128-byte swizzled ``[16 x 64]`` boxes."""
    box = col // 64
    return box * (B_T * 64) + row * 64 + swizzle_xor_128b(row, col - box * 64)


@cute.jit
def swz32(row, col):
    """16-bit column of ``(row, col)`` in a 32-byte swizzled 16 x 16 tile."""
    return ((col // 8) ^ ((row >> 2) & 1)) * 8 + col % 8


@cute.jit
def opaque_i32(value):
    """Identity ``mov.b32`` that keeps a per-lane offset in its own register."""
    return inline_ptx("mov.b32 $0, $1;", write_only_types=[Int32], read_only_args=[Int32(value)])


@cute.jit
def lds_f32(addr):
    return inline_ptx("ld.shared.f32 $0, [$1];", write_only_types=[Float32], read_only_args=[Int32(addr)])


@cute.jit
def lds_16_f32(addr, dtype: cutlass.Constexpr):
    """One 16-bit element widened to fp32 (exact)."""
    if cutlass.const_expr(dtype is cutlass.BFloat16):
        return inline_ptx(
            "{ .reg .b16 h; ld.shared.b16 h, [$1]; mov.b32 $0, {0, h}; }",
            write_only_types=[Float32],
            read_only_args=[Int32(addr)],
        )
    return inline_ptx(
        "{ .reg .b16 h; ld.shared.b16 h, [$1]; cvt.f32.f16 $0, h; }",
        write_only_types=[Float32],
        read_only_args=[Int32(addr)],
    )


@cute.jit
def lds_v4(addr):
    return list(
        inline_ptx(
            "ld.shared.v4.b32 {$0, $1, $2, $3}, [$4];",
            write_only_types=[Int32] * 4,
            read_only_args=[Int32(addr)],
        )
    )


@cute.jit
def sts_f32(addr, value):
    inline_ptx("st.shared.f32 [$0], $1;", read_only_args=[Int32(addr), value])


@cute.jit
def as_f32(word):
    return inline_ptx("mov.b32 $0, $1;", write_only_types=[Float32], read_only_args=[word])


@cute.jit
def as_i32(value):
    return inline_ptx("mov.b32 $0, $1;", write_only_types=[Int32], read_only_args=[value])


def state_align_suffix(state_align: int) -> str:
    """Kernel-name tag of a state row alignment; empty for the default 16 bytes."""
    return "" if state_align == 16 else f"_a{state_align}"


# NOTE [Unaligned state rows]
# A paged pool carved from packed byte pages may place a state row at any element offset, so
# its 16-byte blocks start at a per-row runtime misalignment ``m = addr & 15``. Each thread owns
# one row, so element loads and stores would split every warp access into 32 scattered words
# (measured up to 2.6x the aligned prefill time on state-bound GB300 calls). Instead the row
# keeps its 16-byte vector accesses on the enclosing aligned blocks and realigns in registers:
# words move by ``m // 4`` through two levels of selects and, for an odd BF16 offset, by one
# more half word through a funnel shift. Only interior blocks may be loaded or stored whole:
# bytes beyond the row may be unmapped, or belong to a concurrently updated cache slot.


def _shift_word(words, j: int, odd, high):
    """``words[j + shift]`` for a runtime ``shift`` in ``[0, 3]`` given as its two bits."""
    low_pair = cutlass.select_(odd, words[j + 1], words[j])
    high_pair = cutlass.select_(odd, words[j + 3], words[j + 2])
    return cutlass.select_(high, high_pair, low_pair)


@cute.jit
def shift_words(words, shift, count: cutlass.Constexpr[int]):
    """``words[j + shift]`` for ``j < count``, with ``shift`` a runtime value in ``[0, 3]``."""
    odd, high = (shift & 1) != 0, (shift & 2) != 0
    # A comprehension, not range_constexpr: half-row loads shift 65 words, past its unroll warning.
    return [_shift_word(words, j, odd, high) for j in range(count)]


@cute.jit
def funnel_half(low, high):
    """The 32-bit word that starts half way into ``low`` (``(high:low) >> 16``)."""
    return inline_ptx("shf.r.clamp.b32 $0, $1, $2, 16;", write_only_types=[Int32], read_only_args=[low, high])


@cute.jit
def realign_words(words, misalignment, count: cutlass.Constexpr[int]):
    """``count`` words of the byte stream that starts ``misalignment`` (runtime, a multiple of
    two below 16) bytes into ``words``; needs ``count + 4`` words."""
    shifted = shift_words(words, misalignment >> 2, count + 1)
    half = ((misalignment >> 1) & 1) != 0
    return [cutlass.select_(half, funnel_half(shifted[j], shifted[j + 1]), shifted[j]) for j in range(count)]


@cute.jit
def load_state(tile, align: cutlass.Constexpr[int] = 16):
    """The fp32 or bf16 state values of the global ``tile`` (a multiple of 16 bytes) as fp32.
    Below 16-byte ``align``, the row is realigned in registers (NOTE [Unaligned state rows])."""
    dtype = tile.element_type
    blocks = cute.size(tile) * (dtype.width // 8) // 16
    addr = tile.iterator.toint()
    words = []
    if cutlass.const_expr(align < 16):
        misalignment = addr & 15
        base = addr - misalignment
        # Join the two partial blocks into one register block: wrap would-be reads before
        # the tile to its tail. The same block then supplies both ends of the realignment.
        elem_bytes = dtype.width // 8
        edge = cute.make_rmem_tensor((16 // elem_bytes,), dtype)
        for e in cutlass.range_constexpr(16 // elem_bytes):
            idx = cute.size(tile) + e - misalignment // elem_bytes
            edge[e] = tile[idx % cute.size(tile)]
        packed = cute.recast_tensor(edge, Int32)
        edge_words = [packed[j] for j in range(4)]
        words = list(edge_words)
        for g in cutlass.range_constexpr(1, blocks):
            words += ld_global_v(base + g * 16, Int32, 4)
        words = realign_words(words + edge_words, misalignment, 4 * blocks)
    else:
        for g in cutlass.range_constexpr(blocks):
            words += ld_global_v(addr + g * 16, Int32, 4)
    vals = []
    for w in words:
        if cutlass.const_expr(dtype is cutlass.Float32):
            vals.append(as_f32(w))
        else:
            lo, hi = f16x2_to_f32(w, dtype=dtype)
            vals += [lo, hi]
    return vals


@cute.jit
def load_seed(tile, align: cutlass.Constexpr[int], load_initial):
    # A null route may have no backing pool at all. Zero the operand, not the seed handshake.
    vals = [Float32(0.0)] * cute.size(tile)
    if load_initial:
        vals = load_state(tile, align)
    return vals


@cute.jit
def store_unaligned_state_32(tile, vals):
    """Store 32 fp32 ``vals`` into the element-aligned global ``tile`` (NOTE [Unaligned state
    rows])."""
    dtype = tile.element_type
    element_bytes = dtype.width // 8
    if cutlass.const_expr(dtype is Float32):
        words = [as_i32(v) for v in vals]
    else:
        words = [fp32_to_fp16(vals[2 * j], vals[2 * j + 1], dtype=dtype) for j in range(16)]
    blocks = len(words) // 4
    addr = tile.iterator.toint()
    misalignment = addr & 15
    base = addr - misalignment
    if misalignment == 0:
        for g in cutlass.range_constexpr(blocks):
            st_global_v(base + g * 16, words[4 * g : 4 * g + 4], Int32)
    else:
        # A head of 16 - misalignment bytes up to the first 16-byte boundary, blocks - 1 full
        # blocks from base + 16 holding the values from that byte on, and a tail of
        # misalignment bytes.
        interior = realign_words(words, 16 - misalignment, len(words) - 4)
        for g in cutlass.range_constexpr(blocks - 1):
            st_global_v(base + (g + 1) * 16, interior[4 * g : 4 * g + 4], Int32)
        head_elems = (16 - misalignment) // element_bytes
        tail_elems = misalignment // element_bytes
        for e in cutlass.range_constexpr(16 // element_bytes - 1):
            if e < head_elems:
                tile[e] = vals[e].to(dtype)
            if e < tail_elems:
                tile[31 - e] = vals[31 - e].to(dtype)


@cute.jit
def store_state_32(tile, vals, align: cutlass.Constexpr[int] = 16):
    """Store 32 fp32 ``vals`` into the global ``tile`` as its dtype (fp32, or bf16 rounded to
    nearest even). Below 16-byte ``align``, the row is realigned in registers (NOTE [Unaligned
    state rows])."""
    if cutlass.const_expr(align < 16):
        store_unaligned_state_32(tile, vals)
    else:
        dtype = tile.element_type
        addr = tile.iterator.toint()
        if cutlass.const_expr(dtype is Float32):
            for g in cutlass.range_constexpr(8):
                st_global_v(addr + g * 16, [as_i32(vals[g * 4 + t]) for t in range(4)], Int32)
        else:
            for g in cutlass.range_constexpr(4):
                words = [fp32_to_fp16(vals[g * 8 + 2 * t], vals[g * 8 + 2 * t + 1], dtype=dtype) for t in range(4)]
                st_global_v(addr + g * 16, words, Int32)


@cute.jit
def store_tmem_state(
    dst,
    taddr,
    row_valid,
    first: cutlass.Constexpr[int],
    width: cutlass.Constexpr[int],
    align: cutlass.Constexpr[int],
):
    """Store a key slice of this lane's FP32 TMEM state row as the destination dtype.

    The load is warp-wide even for a 64-row value tile, where only half the lanes own rows.
    """
    for block in cutlass.range_constexpr(first // 32, (first + width) // 32):
        vals = tmem_ld("32x32b", 32, taddr + block * 32)
        if row_valid:
            store_state_32(cute.local_tile(dst, (32,), (block,)), vals, align)


@cute.jit
def next_tile(sched, skip_fence=None):
    """The next tile of the item list; ``skip_fence`` as for the consume (its reason is
    ``AFTER_FENCE_COVERED``/``BEFORE_FENCE_COVERED``)."""
    reason = BEFORE_FENCE_COVERED if skip_fence == "before" else AFTER_FENCE_COVERED
    with sched.consume(skip_fence=skip_fence, reason=reason) as h:
        tile = h.data[0]
    return sched, tile


@cute.jit
def raw_beta_wait(raw, beta, n, stages: cutlass.Constexpr[int], fence: cutlass.Constexpr[bool] = True):
    """Waits on chunk ``n``'s stages of two ``stages``-deep rings that a compute group consumes
    once per chunk, in order, driven by one shared counter through the end accessors, then
    ``tcgen05.fence::after_thread_sync`` as after a managed wait in a TMEM role (``fence`` as
    for ``spin_wait``). Returns the stage."""
    if cutlass.const_expr(stages & (stages - 1) == 0):
        stage = n & (stages - 1)
    else:
        stage = n % stages
    phase = (n // stages) & 1
    cute.arch.mbarrier_wait(raw.full_barrier(stage), phase)
    cute.arch.mbarrier_wait(beta.full_barrier(stage), phase)
    if cutlass.const_expr(fence):
        tcgen05_after_thread_sync()
    return stage


@cute.jit
def raw_beta_release(raw, beta, stage):
    """Release ``stage`` of both rings as their managed ``Warps`` consumer would: every lane runs
    the raw ring's derived ``smem_async`` release fence (generic reads before the TMA refill),
    the warp syncs, one lane arrives on each empty barrier."""
    cute.arch.fence_view_async_shared()
    cute.arch.sync_warp()
    with cute.arch.elect_one():
        cute.arch.mbarrier_arrive(raw.empty_barrier(stage))
        cute.arch.mbarrier_arrive(beta.empty_barrier(stage))


@cute.jit
def ldg_l2_f32(addr, dtype: cutlass.Constexpr):
    """One fp32 or 16-bit element at global ``addr`` widened to fp32 (exact), loaded with
    ``.cg`` (cached in L2 only): a per-chunk scalar load that allocated L1 lines next to the
    TMA ring made the KDA summary bimodal (6-18% slower) depending on the sequence offsets."""
    if cutlass.const_expr(dtype is Float32):
        return inline_ptx("ld.global.cg.f32 $0, [$1];", write_only_types=[Float32], read_only_args=[Int64(addr)])
    if cutlass.const_expr(dtype is cutlass.BFloat16):
        return inline_ptx(
            "{ .reg .b16 h; ld.global.cg.b16 h, [$1]; mov.b32 $0, {0, h}; }",
            write_only_types=[Float32],
            read_only_args=[Int64(addr)],
        )
    return inline_ptx(
        "{ .reg .b16 h; ld.global.cg.b16 h, [$1]; cvt.f32.f16 $0, h; }",
        write_only_types=[Float32],
        read_only_args=[Int64(addr)],
    )


def prefetch_l2(addr):
    inline_ptx("prefetch.global.L2 [$0];", read_only_args=[Int64(addr)])


def gate_tile(d_k: int):
    """Layout of the in-place exp2(g) gate exchange in fp32 elements, indexed by ``(row,
    channel)`` after ``gate_offset``'s segment fold: one ``[16, 32]`` tile of 128-byte rows per
    32-channel segment, whose 16-byte chunks ``Swizzle<3, 2, 3>`` XORs with ``row & 7``."""
    rows = cute.make_layout((B_T, (4, 8, d_k // 32)), stride=(32, (1, 4, B_T * 32)))
    return cute.make_composed_layout(cute.make_swizzle(3, 2, 3), 0, rows)


@cute.jit
def gate_offset(row, channel, layout=None):
    """Byte offset of exp2(g) in the gate exchange. Chunk ``c`` of segment ``s`` sits at
    ``c ^ ((row ^ s) & 7)`` so eight lanes can read two segments without bank conflicts.

    Prefill and bprop-summary fold the segment into the column before ``gate_tile`` swizzles
    the row. The other kernels address the segments directly: the layout decomposition adds
    address instructions on SM103a and grows bprop's stack from 8 to 24 bytes.
    """
    if cutlass.const_expr(layout is not None):
        return 4 * cute.crd2idx((row, channel ^ ((channel >> 5) << 2)), layout)
    return segment_gate_offset(row, channel, channel // 32)


@cute.jit
def segment_gate_offset(row, channel, segment):
    """Address within a known segment; bprop reuses its per-channel segment here."""
    base = segment * (B_T * 32) + row * 32
    col = swizzle_xor_128b(row ^ segment, channel - segment * 32, 4)
    return 4 * (base + col)


# NOTE [Fused input prep]
# Serving models project raw KDA inputs: a gate for the bounded transform, beta logits and
# unnormalized q and k. ``InputPrep`` selects transforms the forward kernels apply in FP32 as they
# read each operand, so every kernel of a route (prefill, summary, shared prep) sees the same
# values:
#
#   gate  -> lower_bound * sigmoid(exp(A_log[h]) * (gate + dt_bias[h, d]))   (natural log)
#   beta  -> sigmoid(beta)
#   q, k  -> x * rsqrt(sum_d x^2 + 1e-6)                                     (per token and head)
#
# These match vLLM's unfused ``fused_kda_gate(lower_bound=...)``, ``beta.float().sigmoid()`` and
# ``l2norm_fwd`` up to FP32 rounding, except that the unfused path rounds the normalized q and k
# to the input dtype before the forward and the fused path does not. Transformed betas and gates
# stay FP32. Without a transform the kernels are unchanged.


class InputPrep(NamedTuple):
    """Static fused input transforms (NOTE [Fused input prep])."""

    bounded_gate: bool = False
    beta_sigmoid: bool = False
    qk_l2norm: bool = False

    def suffix(self) -> str:
        """Kernel-name tag; empty without transforms."""
        tags = "".join(tag for tag, on in zip("gbn", self) if on)
        return f"_in{tags}" if tags else ""


NO_INPUT_PREP = InputPrep()


class BoundedGate(NamedTuple):
    """Runtime parameters of the bounded gate transform (NOTE [Fused input prep])."""

    a_log: torch.Tensor | cute.Tensor  # (heads,) fp32
    dt_bias: torch.Tensor | cute.Tensor  # (heads, d_k) fp32
    lower_bound: float | Float32  # finite, nonpositive


def make_bounded_gate_signature(input_prep: InputPrep) -> BoundedGate | None:
    """Compile signature of the bounded gate's parameters: compact FP32 ``A_log`` and ``dt_bias``
    and a runtime ``lower_bound``."""
    if not input_prep.bounded_gate:
        return None
    heads = cute.sym_int()
    return BoundedGate(
        make_fake_compact_tensor(Float32, (heads,), assumed_align=4),
        make_fake_compact_tensor(Float32, (heads, cute.sym_int()), assumed_align=4),
        Float32(0.0),
    )


@cute.jit
def sigmoid(x, fastmath: cutlass.Constexpr):
    return cute.math.rcp(Float32(1.0) + cute.math.exp(-x, fastmath=fastmath), approx=True, ftz=fastmath)


@cute.jit
def gate_lane(bounded_gate: BoundedGate | None, head, channel):
    """The bounded gate's ``(A_log, dt_bias, lower_bound)`` of key channel ``channel`` of
    ``head``, or None without it. Loaded at the item start, used after the first input wait."""
    lane = None
    if cutlass.const_expr(bounded_gate is not None):
        lane = (bounded_gate.a_log[head], bounded_gate.dt_bias[head, channel], bounded_gate.lower_bound)
    return lane


# A loader carries each beta from its global load to the shared-memory store of its weight. FP32
# weights convert on load. Logits stay in their dtype until ``beta_weight`` at the store, so the
# conversion and sigmoid wait for the load there rather than right after issuing it.


def beta_padding(beta_sigmoid: bool, dtype):
    """The carried beta of a token past the sequence end, whose weight is zero."""
    return dtype(-float("inf")) if beta_sigmoid else Float32(0.0)


@cute.jit
def beta_carry(value, beta_sigmoid: cutlass.Constexpr):
    """A loaded beta as carried to its store."""
    if cutlass.const_expr(not beta_sigmoid):
        value = value.to(Float32)
    return value


@cute.jit
def beta_weight(value, beta_sigmoid: cutlass.Constexpr, fastmath: cutlass.Constexpr):
    """A carried beta as the FP32 weight of the delta rule."""
    if cutlass.const_expr(beta_sigmoid):
        value = sigmoid(value.to(Float32), fastmath)
    return value


@cute.jit
def l2_normalize(vals):
    """Normalize a token row held as the fragments of eight consecutive lanes (``lane_in_row``):
    ``x * rsqrt(sum x^2 + 1e-6)`` in FP32."""
    even, odd = Float32(0.0), Float32(0.0)
    for i in cutlass.range_constexpr(len(vals) // 2):
        even, odd = ffma2(vals[2 * i], vals[2 * i + 1], vals[2 * i], vals[2 * i + 1], even, odd)
    total = even + odd
    for offset in cutlass.range_constexpr(3):
        total = total + shfl_bfly(total, 4 >> offset)
    inv = cute.math.rsqrt(total + Float32(1e-6), fastmath=True)
    out = []
    for i in cutlass.range_constexpr(len(vals) // 2):
        out += fmul2(vals[2 * i], vals[2 * i + 1], inv, inv)
    return out


@cute.jit
def load_log_gate(s_gate, gate_offsets, dtype: cutlass.Constexpr, gate=None, fastmath: cutlass.Constexpr = True):
    """This lane's log2 gates over the chunk's rows; ``gate`` holds ``gate_lane``'s bounded-gate
    parameters, or None for a natural-log gate."""
    g = cute.make_rmem_tensor((B_T,), Float32)
    for row in cutlass.range_constexpr(B_T):
        if cutlass.const_expr(dtype is Float32):
            raw_g = lds_f32(s_gate + 4 * (gate_offsets[row % 8] + row * 32))
        else:
            raw_g = lds_16_f32(s_gate + 2 * (gate_offsets[row % 8] + row * 64), dtype)
        if cutlass.const_expr(gate is None):
            raw_g = raw_g * Float32(RCP_LN2)
        g[row] = raw_g
    if cutlass.const_expr(gate is not None):
        # exp2(c*x + c*dt_bias), c = -exp(A_log)/ln(2), folds a multiply into FMA (~2% at H16×16k on GB200).
        # Far outside trained values (A_log ≈ 88), c*dt_bias can overflow before cancellation.
        a_log, dt_bias, lower_bound = gate
        scale = -cute.math.exp(a_log, fastmath=fastmath) * Float32(RCP_LN2)
        bias, bound = scale * dt_bias, lower_bound * Float32(RCP_LN2)
        for pair in cutlass.range_constexpr(B_T // 2):
            x0, x1 = ffma2(g[2 * pair], g[2 * pair + 1], scale, scale, bias, bias)
            e0, e1 = cute.math.exp2(x0, fastmath=fastmath), cute.math.exp2(x1, fastmath=fastmath)
            d0, d1 = fadd2(e0, e1, Float32(1.0), Float32(1.0))
            s0 = cute.math.rcp(d0, approx=True, ftz=fastmath)
            s1 = cute.math.rcp(d1, approx=True, ftz=fastmath)
            g[2 * pair], g[2 * pair + 1] = fmul2(s0, s1, bound, bound)
    return g


@cute.jit
def exp_gate_prefix(g, chunk_start, seqlen, fastmath: cutlass.Constexpr):
    ragged = chunk_start + B_T > seqlen
    if ragged:  # padded rows carry no decay
        for row in cutlass.range_constexpr(B_T):
            g[row] = Float32(0.0) if chunk_start + row >= seqlen else g[row]
    acc = Float32(0.0)
    for pair in cutlass.range_constexpr(B_T // 2):
        g0 = g[2 * pair]
        g1 = g[2 * pair + 1]
        p0, pair_sum = cute.arch.add_packed_f32x2((acc, g0), (g0, g1))
        p1 = acc + pair_sum
        g[2 * pair] = p0
        g[2 * pair + 1] = p1
        acc = p1
    for row in cutlass.range_constexpr(B_T):
        g[row] = cute.math.exp2(g[row], fastmath=fastmath)
    return ragged


@cute.jit
def load_gate_prefix(
    s_gate,
    gate_offsets,
    chunk_start,
    seqlen,
    dtype: cutlass.Constexpr,
    fastmath: cutlass.Constexpr,
    gate=None,
):
    g = load_log_gate(s_gate, gate_offsets, dtype, gate, fastmath)
    if cutlass.const_expr(dtype is Float32):
        # The exp2(g) stores below go in place over this raw gate stage, into slots that
        # only this warp read: the warp sync orders every lane's reads before them.
        cute.arch.sync_warp()
    ragged = exp_gate_prefix(g, chunk_start, seqlen, fastmath)
    return g, ragged


@cute.jit
def store_gate_prefix(s_ex, g, lane, segment, seg_base, col, prefix_offsets, d_k: cutlass.Constexpr[int]):
    channel_rows = d_k // 4
    store_rows = B_T * channel_rows // 32
    store_row_base = (lane // channel_rows) * store_rows
    for row_off in cutlass.range_constexpr(store_rows):
        if cutlass.const_expr(channel_rows < 32):
            row = store_row_base + row_off
            value = g[row_off + B_T // 2] if lane >= channel_rows else g[row_off]
            idx = seg_base + swizzle_xor_128b(row ^ segment, row * 32 + col, 4)
        else:
            value = g[row_off]
            idx = prefix_offsets[row_off % 8] + row_off * 32
        sts_f32(s_ex + 4 * idx, value)


@cute.jit
def gate_fragment(s_ex, row, dim_base, layout=None):
    """The eight contiguous key channels of one lane's FP32 decay fragment."""
    vals = []
    for grp in cutlass.range_constexpr(2):
        vals += ld_shared_f32(s_ex + gate_offset(row, dim_base + grp * 4, layout), 4)
    return vals


@cute.jit
def decay_operands(
    raw_k,
    exp_g,
    exp_last,
    io: cutlass.Constexpr,
    tf32: cutlass.Constexpr,
    fastmath: cutlass.Constexpr,
):
    """K_decay, K_inv and K_restore, plus the unrounded inputs to TF32 decay products."""
    kd, ki, kr, kd32, ki32 = [], [], [], [], []
    for p in cutlass.range_constexpr(len(raw_k) // 2):
        i = 2 * p
        kd0, kd1 = fmul2(raw_k[i], raw_k[i + 1], exp_g[i], exp_g[i + 1])
        kd.append(fp32_to_fp16(kd0, kd1, dtype=io))
        inv0 = cute.math.rcp(exp_g[i], approx=True, ftz=fastmath)
        inv1 = cute.math.rcp(exp_g[i + 1], approx=True, ftz=fastmath)
        ki0, ki1 = fmul2(raw_k[i], raw_k[i + 1], inv0, inv1)
        if cutlass.const_expr(tf32):
            kd32 += [kd0, kd1]
            ki32 += [ki0, ki1]
        else:
            ki.append(fp32_to_fp16(ki0, ki1, dtype=io))
        kr0, kr1 = fmul2(ki0, ki1, exp_last[i], exp_last[i + 1])
        kr.append(fp32_to_fp16(kr0, kr1, dtype=io))
    return kd, ki, kr, kd32, ki32


@cute.jit
def decay_tile(
    raw_k,
    exp_g,
    s_ex,
    lane_in_row,
    io: cutlass.Constexpr,
    tf32: cutlass.Constexpr,
    fastmath: cutlass.Constexpr,
    layout=None,
):
    """Load the last-row decay and form the operands one key half at a time; hoisting both
    halves' SMEM loads ahead of the arithmetic changes their instruction schedule."""
    operands = ([], [], [], [], [])
    for half in cutlass.range_constexpr(len(raw_k) // 8):
        lo, hi = half * 8, (half + 1) * 8
        exp_last = gate_fragment(s_ex, B_T - 1, half * 64 + lane_in_row * 8, layout)
        parts = decay_operands(raw_k[lo:hi], exp_g[lo:hi], exp_last, io, tf32, fastmath)
        for operand, part in zip(operands, parts):
            operand.extend(part)
    return operands


@cute.jit
def pair_token(lane, r: cutlass.Constexpr[int]):
    return ((r // 2) * 4 + (lane & 3)) * 2


@cute.jit
def mask_pair(word, token0, valid):
    """Zero the halves of a packed (token0, token0 + 1) pair at or past ``valid`` tokens."""
    word = word if token0 + 1 < valid else word & Int32(0x0000FFFF)
    return word if token0 < valid else Int32(0)


@cute.jit
def load_v(s_v, stage, ov_lo, ov_hi, lane, chunk_start, seqlen, d_v: cutlass.Constexpr[int]):
    """The transposed V pairs for this lane, zeroed past the sequence end."""
    addr = s_v + stage * (d_v * B_T * 2)
    lo = ldmatrix(addr + 2 * ov_lo, 4, trans=True)
    hi = [Int32(0)] * 4
    if cutlass.const_expr(d_v == 128):
        hi = ldmatrix(addr + 2 * ov_hi, 4, trans=True)
    if chunk_start + B_T > seqlen:
        valid = seqlen - chunk_start
        for r in cutlass.range_constexpr(4):
            token = pair_token(lane, r)
            lo[r] = mask_pair(lo[r], token, valid)
            if cutlass.const_expr(d_v == 128):
                hi[r] = mask_pair(hi[r], token, valid)
    return lo, hi


@cute.jit
def value_residual(v_word, ks0, ks1, dtype: cutlass.Constexpr):
    """Unpack one V pair and subtract the state product, when present, in FP32."""
    v0, v1 = f16x2_to_f32(v_word, dtype=dtype)
    if cutlass.const_expr(ks0 is not None):
        v0, v1 = cute.arch.add_packed_f32x2((v0, v1), (-ks0, -ks1))
    return v0, v1


@cute.jit
def beta_residual(v_word, beta0, beta1, ks0, ks1, dtype: cutlass.Constexpr):
    """``beta * (v - ks)`` for one packed V pair, in fp32."""
    v0, v1 = value_residual(v_word, ks0, ks1, dtype)
    return fmul2(beta0, beta1, v0, v1)


@cute.jit
def stage_y(dst, y_lo, y_hi, two: cutlass.Constexpr[bool], dtype: cutlass.Constexpr, ready):
    """Round the FP32 residual Y to the solve dtype and publish it to the MMA warp."""
    store_solve_operand([(dst + h, y) for h, y in zip(row_halves(two), (y_lo, y_hi))], dtype)
    cute.arch.fence_view_async_tmem_store()
    warp_arrive(ready)


@cute.jit
def stage_u16(src, dst, dtype: cutlass.Constexpr, ready):
    """Publish U in the input dtype for the state update."""
    vals = tmem_ld("32x32b", B_T, src)
    words = [fp32_to_fp16(vals[2 * i], vals[2 * i + 1], dtype=dtype) for i in range(8)]
    tmem_st("32x32b", dst, words)
    cute.arch.fence_view_async_tmem_store()
    warp_arrive(ready)


# ---- Operand precision options -----------------------------------------------------------
# NOTE [KDA operand precision]
# Each chunk builds two triangular matrices from decayed queries and keys: the strictly lower
# update matrix L = diag(beta) strict_lower(K_decay @ K_inv.T) and the causal attention matrix
# A = lower(Q_decay @ K_inv.T). ``decay_dtype`` controls the operands of these two products.
# ``solve_dtype`` controls the inverse of T = I + L and the operands of U = inv(T) @ Y and
# A @ U, where Y is the gated value residual. Both choices apply to forward, checkpoint
# recomputation, summaries and backward. Backward rebuilds the per-tile forward's unscaled
# Q_decay and A, and pairs its rounded K_restore with dS rounded before decay. Shared prep
# instead folds the inverse and beta into the forward's output and state updates, so those
# products can round differently; a forward takes it only when
# ``kernel_options["exact_recompute"]`` is false (by default, when autograd does not record the
# forward). State products use the Q/K/V kernel dtype (``io``);
# all of these matrix products accumulate in FP32.
#
# TF32 decay also widens the pairwise dQ/dK products. TF32 solve rounds dU to TF32 for dY
# and keeps TF32 U as a BF16 high part plus a residual for dA/dM. With a BF16 solve, beta*dM
# must round to BF16 before the TF32 pairwise multiply to match the rounded solve contribution.
#
# With a TF32 solve, each operand rounds independently to 10 fraction bits with FP32 exponent
# range. No token borrows a scale from later tokens. The inverse uses m16n8k8 TF32 mma.sync;
# the solve uses K-major shared-memory tiles for inv(T) and A, and tensor memory for Y and U.
# Shared prep writes A @ inv(T) @ diag(beta) to global memory in that same K-major layout.


class OperandDtypes(NamedTuple):
    """Kernel dtype names of the intra-chunk matmul operands (NOTE [KDA operand precision])."""

    decay_dtype: str  # "tf32" or the io dtype
    solve_dtype: str  # "tf32" or the io dtype


# ``intra_chunk_dtypes`` value -> its operand dtypes under bf16 io.
INTRA_CHUNK_DTYPES = {
    "tf32": OperandDtypes("tf32", "tf32"),
    "tf32+bf16": OperandDtypes("tf32", "bf16"),
    "bf16": OperandDtypes("bf16", "bf16"),
}
FP16_INTRA_CHUNK_DTYPES = "tf32+fp16"
FP16_OPERAND_DTYPES = OperandDtypes("tf32", "fp16")


def operand_dtypes(io: str, intra_chunk_dtypes: str) -> OperandDtypes:
    """Map a validated option to its kernel dtypes. FP16 kernels also accept the old raw-op
    default (``"bf16"``) so serialized calls still select TF32 decay and FP16 solve operands.
    """
    if io == "fp16" and intra_chunk_dtypes == FP16_INTRA_CHUNK_DTYPES:
        return FP16_OPERAND_DTYPES
    if intra_chunk_dtypes not in INTRA_CHUNK_DTYPES:
        raise ValueError(f"intra_chunk_dtypes must be one of {tuple(INTRA_CHUNK_DTYPES)}, got {intra_chunk_dtypes!r}")
    if io == "fp16":
        return FP16_OPERAND_DTYPES
    return INTRA_CHUNK_DTYPES[intra_chunk_dtypes]


def check_operand_dtypes(io: str, dtypes: OperandDtypes) -> None:
    """Validate a kernel's resolved operand dtypes (``operand_dtypes``)."""
    decay_dtype, solve_dtype = dtypes
    if decay_dtype not in ("tf32", io) or (io == "fp16" and decay_dtype != "tf32"):
        raise ValueError(f"decay_dtype must be tf32 (or bf16 for bf16 io), got {decay_dtype}")
    if solve_dtype not in ("tf32", io) or (io == "fp16" and solve_dtype != io):
        raise ValueError(f"solve_dtype must be tf32 (bf16 io) or the io dtype, got {solve_dtype}")


def solve_suffix(io: str, solve_dtype: str) -> str:
    """Distinguish TF32 solve kernels without renaming the original 16-bit kernels."""
    return "_ictf32" if solve_dtype == "tf32" else ""


def precision_suffix(io: str, dtypes: OperandDtypes) -> str:
    """Kernel-name tag of non-io operand dtypes under bf16 io; empty for fp16 io."""
    decay = "_kktf32" if io != "fp16" and dtypes.decay_dtype == "tf32" else ""
    return decay + solve_suffix(io, dtypes.solve_dtype)


def row_halves(two: bool) -> tuple[int, ...]:
    """TMEM address offsets of a fragment's 16-lane halves: ``(0, 16 << 16)`` when ``two``."""
    return (0, 16 << 16) if two else (0,)


@cute.jit
def pack_fragment(vals, dtype: cutlass.Constexpr):
    """Pack eight FP32 values into four 32-bit words, two 16-bit operands per word."""
    return [fp32_to_fp16(vals[2 * r], vals[2 * r + 1], dtype=dtype) for r in range(4)]


@cute.jit
def store_tf32_rows(rows):
    """Store the fp32 fragments of ``rows`` (``(TMEM address, 16x256b x2 fragment)`` pairs),
    rounded to tf32, as a ``.kind::tf32`` TMEM operand (one column per token). The caller
    completes the stores (``tcgen05.wait::st``)."""
    for addr, vals in rows:
        tmem_st("16x256b", addr, [tf32_round(vals[i]) for i in range(8)])


def tf32_k_major_tile():
    """Map (n, k) to a 32-bit word in the 16 x 16 TF32 B tile. Each unswizzled core matrix
    has eight rows of four words; ``tf32_k_major_desc`` describes that layout to the MMA."""
    return cute.make_layout(((8, 2), (4, 4)), stride=((4, 128), (1, 32)))


TF32_TILE_BYTES = B_T * B_T * 4


@cute.jit
def store_tf32_k_major(base, acc, lane, transpose: cutlass.Constexpr[bool] = False):
    """Round an m16n16 mma.sync accumulator fragment to tf32 and store it K-major."""
    for p in cutlass.range_constexpr(4):
        n = lane // 4 + (8 if p % 2 else 0)
        k = (p // 2) * 8 + 2 * (lane % 4)
        if cutlass.const_expr(transpose):
            for j in cutlass.range_constexpr(2):
                addr = base + 4 * cute.crd2idx((k + j, n), tf32_k_major_tile())
                inline_ptx("st.shared.b32 [$0], $1;", read_only_args=[addr, tf32_round(acc[2 * p + j])])
        else:
            addr = base + 4 * cute.crd2idx((n, k), tf32_k_major_tile())
            sts_v2_b32(addr, tf32_round(acc[2 * p]), tf32_round(acc[2 * p + 1]))


@cute.jit
def sts_v2_b32(addr, lo, hi):
    inline_ptx("st.shared.v2.b32 [$0], {$1, $2};", read_only_args=[Int32(addr), lo, hi])


def solve_type(dtypes: OperandDtypes):
    """CuTe dtype of the solve operands of ``dtypes`` (Float32 for tf32)."""
    return CUTE_DTYPES["fp32" if dtypes.solve_dtype == "tf32" else dtypes.solve_dtype]


def solve_mma_desc(m: int, dtype) -> MmaDesc:
    """Describe an [m, 16] by [16, 16] multiply: two K=8 steps for TF32, one K=16 otherwise."""
    width = dtype.width // 8
    return MmaDesc(
        M=m,
        N=B_T,
        K=B_T,
        bpe_a=width,
        bpe_b=width,
        tile_k_hw=8 if dtype is Float32 else 16,
        idesc=instr_desc(Float32, dtype, dtype, m=m, n=B_T),
    )


def a_record_words(dtypes: OperandDtypes) -> int:
    """Number of int32 words in a prep record holding one 16 x 16 attention tile."""
    return solve_tile_bytes(solve_type(dtypes)) // 4


def solve_tile_bytes(dtype) -> int:
    """Bytes of one 16 x 16 T^-1 or A tile of solve dtype ``dtype``."""
    return TF32_TILE_BYTES if dtype is Float32 else B_T * B_T * 2


@cute.jit
def store_solve_operand(rows, dtype: cutlass.Constexpr):
    """Round each (TMEM address, FP32 fragment) pair to the solve dtype and store it as a TMEM
    A operand. The caller waits for the stores before publishing the operand."""
    if cutlass.const_expr(dtype is Float32):
        store_tf32_rows(rows)
    else:
        for addr, vals in rows:
            tmem_st("16x128b", addr, pack_fragment(vals, dtype))


@cute.jit
def store_solve_tile(base, acc, lane, idx, dtype: cutlass.Constexpr):
    """Store a 16 x 16 fp32 mma.sync accumulator fragment (T^-1 or A) as the solve MMA's B tile
    at shared address ``base``: K-major tf32 (``store_tf32_k_major``), or 16-bit through
    ``stmatrix`` at the lane's 32-byte swizzled element offset ``idx``."""
    if cutlass.const_expr(dtype is Float32):
        store_tf32_k_major(base, acc, lane)
    else:
        stmatrix(
            base + 2 * idx,
            [fp32_to_fp16(acc[2 * i], acc[2 * i + 1], dtype=dtype) for i in range(4)],
        )


@cute.jit
def invert_solve(l_regs, lane, dtype: cutlass.Constexpr):
    """``(I + L)^-1`` of a strictly lower 16 x 16 fp32 fragment with ``dtype`` operands."""
    if cutlass.const_expr(dtype is Float32):
        return invert_unit_lower_16x16_tf32([l_regs[i] for i in range(8)], lane)
    return invert_unit_lower_16x16_fragments(l_regs, lane, dtype)


@cute.jit
def solve_tile_desc(addr, dtype: cutlass.Constexpr):
    """Shared-memory descriptor of the solve B tile at ``addr`` (``store_solve_tile``)."""
    if cutlass.const_expr(dtype is Float32):
        return desc_opaque(tf32_k_major_desc(addr))
    return desc_opaque(smem_desc(addr, 16, 256, SWIZZLE_32B))


@cute.jit
def solve_mma(desc: cutlass.Constexpr, tmem_a, desc_b, tmem_d, accumulate, issue):
    """Multiply the TMEM operand by the shared-memory solve tile, optionally adding to D."""
    if cutlass.const_expr(desc.bpe_a == 4):
        mma_ts_tf32_op(desc.idesc, tmem_a, desc_b, tmem_d, accumulate, issue)
    else:
        mma_ts_op(desc, tmem_a, desc_b, tmem_d, 0, accumulate, issue)


# ---- TF32 decay operands -----------------------------------------------------------------
# NOTE [TF32 decay operands]
# With g the per-channel prefix log2 decay of a 16-token chunk, the in-chunk products are
# A[i, j] = (Q[i] * 2^g[i]) . (K[j] * 2^-g[j]) for j <= i, and KK[i, j], which uses K[i] in place
# of Q[i]. On the diagonal the decay cancels exactly in the math, but staging the operands in
# fp16 can turn one into zero and the other into infinity before they multiply: their ratio spans
# the whole 16-token gate sum. FP16 kernels therefore form both operands in FP32 and round
# to TF32. BF16 kernels use the same path when TF32 decay is selected: here the benefit is
# more fraction bits, not a wider exponent range. Accumulation is FP32 in either case.
#
# The operands are fp32 ``[16, d_k]`` tiles in one of two layouts (``tf32_tile``), which both the
# row stores (``sts_tf32x8``) and the fragment loads (``tf32_fragment_offsets``) index by
# (row, column). Rows are 16-byte chunks of four fp32 columns.
# - mma.sync only (``umma=False``): rows of ``4 d_k`` bytes; logical chunk
#   ``c = (c4, c3 c2 c1, c0)`` sits at physical chunk ``(c4, c0, c3 c2 c1 ^ row & 7)``, so the
#   eight rows each ``ldmatrix`` matrix reads, and the eight chunks ``2 l + c0`` that eight lanes
#   of a row store, land in distinct 16-byte bank groups.
# - also a tcgen05 MN-major operand (``umma=True``): CuTe's ``MN_SW128_32B`` atom
#   (SWIZZLE_128B_BASE32B) tiled rows first, so 2048-byte boxes of 32 columns hold the 16 rows of
#   128 bytes, the 32-byte unit XORed with ``row & 3`` (2-way conflicts on those reads and stores).


def tf32_tile(d_k: int, umma: bool = False):
    """Layout of a tf32 decay tile (NOTE [TF32 decay operands]). mma.sync: in fp32 elements,
    indexed by ``(row, column)``, the column permutation, then ``Swizzle<3, 2, log2(d_k) - 2>``
    XORs the chunk bits ``c3 c2 c1`` with ``row & 7``. ``umma``: in bytes, indexed by
    ``(column, row)``, the ``MN_SW128_32B`` atom tiled to ``[max(d_k, 32), 16]`` rows first (a
    16-column tile uses half of one box); the atom's swizzle acts on byte offsets."""
    if umma:
        atom = tcgen05.make_smem_layout_atom(tcgen05.SmemLayoutAtomKind.MN_SW128_32B, Float32)
        tiled = cute.tile_to_shape(atom, (max(d_k, 32), B_T), (1, 0))
        to_bytes = cute.make_layout(cute.cosize(tiled.outer), stride=4)
        return cute.make_composed_layout(atom.inner, 0, cute.composition(to_bytes, tiled.outer))
    perm = cute.make_layout((B_T, (4, 2, 8, d_k // 64)), stride=(d_k, (1, 32, 4, 64)))
    return cute.make_composed_layout(cute.make_swizzle(3, 2, d_k.bit_length() - 3), 0, perm)


@cute.jit
def tf32_offset(row, dim, d_k: cutlass.Constexpr[int], umma: cutlass.Constexpr[bool] = False):
    """Byte offset of fp32 ``(row, dim)`` in a tf32 decay tile."""
    if cutlass.const_expr(umma):
        return cute.crd2idx((dim, row), tf32_tile(d_k, True))
    return 4 * cute.crd2idx((row, dim), tf32_tile(d_k))


@cute.jit
def sts_tf32x8(base, row, dim, values, d_k: cutlass.Constexpr[int], umma: cutlass.Constexpr = False):
    """Round eight fp32 ``values`` of row ``row``, columns ``[dim, dim + 8)``, to tf32
    (``tf32_round``) and store them into the tile at ``base``."""
    words = [tf32_round(v) for v in values]
    for half in cutlass.range_constexpr(2):
        st_shared_v4(base + tf32_offset(row, dim + 4 * half, d_k, umma), words[4 * half : 4 * half + 4])


def _tf32_period(umma: bool) -> tuple[int, int]:
    """K steps after which a tile's row offsets repeat, and the bytes the next period adds."""
    return (4, 2048) if umma else (8, 256)


def tf32_fragment_offsets(lane, d_k: int, *, b_operand: bool, umma: bool = False):
    """This lane's ``ldmatrix.x4`` row offsets of the first period of k-steps (see
    ``mma_tf32_16x16``). With ``lane = r + 8 u + 16 v``, k-step ``s`` reads
    ``(r + 8 u, 8 s + 4 v)`` for the A fragment of rows ``[0, 16)`` and, swapping ``u`` and
    ``v``, ``(r + 8 v, 8 s + 4 u)`` for the B fragment of tokens ``[0, 16)``. Within a period
    the swizzle only permutes a row's units, so step ``s`` is step 0 XOR the row-0 offset of
    column ``8 s``. Evaluating ``tf32_tile`` at every step instead lengthened the roles' setup
    code and measured about 9% slower FP16 prefill."""
    r, u, v = lane % 8, (lane // 8) % 2, lane // 16
    if b_operand:
        u, v = v, u
    period, _ = _tf32_period(umma)
    base = tf32_offset(r + 8 * u, 4 * v, d_k, umma)
    return [opaque_i32(base ^ tf32_offset(0, 8 * ks, d_k, umma)) for ks in range(period)]


@cute.jit
def mma_tf32_16x16(acc, s_a, s_b, a_offs, b_offs, d_k: cutlass.Constexpr[int], umma: cutlass.Constexpr = False):
    """``acc[16, 16] += A B^T`` over ``d_k`` columns of two tf32 decay tiles (A rows at ``s_a``,
    B rows at ``s_b``), in the m16n8k16 accumulator layout."""
    period, box = _tf32_period(umma)
    for ks in cutlass.range_constexpr(d_k // 8):
        step = (ks // period) * box
        af = ldmatrix(s_a + a_offs[ks % period] + step, 4)
        bf = ldmatrix(s_b + b_offs[ks % period] + step, 4)
        mma_step_tf32(acc, af, bf, M=16, N=16)


@cute.jit
def mma_decay_16x16(
    acc,
    s_a,
    s_kinv,
    stage,
    a_offs,
    b_offs,
    d_k: cutlass.Constexpr[int],
    dtype: cutlass.Constexpr,
    umma: cutlass.Constexpr = False,
):
    """``acc[16, 16] += A K_inv^T`` over ``d_k`` columns of one decay stage, ``A`` the decayed
    rows (K_decay for KK, Q_decay for A) at ``s_a + stage`` and K_inv at ``s_kinv + stage``:
    tf32 tiles (``umma`` selecting their layout) when ``dtype`` is Float32, else ``dtype`` tiles
    of 64-column 128-byte-swizzled boxes. ``a_offs`` and ``b_offs`` come from
    ``decay_fragment_offsets`` (the tcgen05 layout's from ``tf32_fragment_offsets``)."""
    if cutlass.const_expr(dtype is Float32):
        mma_tf32_16x16(acc, s_a + stage, s_kinv + stage, a_offs, b_offs, d_k, umma)
    else:
        for i in cutlass.range_constexpr(d_k // 16):
            box = (i // 4) * (B_T * 64)
            kif = ldmatrix(s_kinv + stage + 2 * (b_offs[i % 4] + box), 4)
            af = ldmatrix(s_a + stage + 2 * (a_offs[i % 4] + box), 4)
            mma_step(acc, af, kif, k_step=0, M=16, N=16, dtype=dtype)


@cute.jit
def decay_fragment_offsets(lane, d_k: cutlass.Constexpr[int], tf32: cutlass.Constexpr[bool]):
    """This lane's ``mma_decay_16x16`` fragment offsets ``(a_offs, kinv_offs)``, hoisted out of
    the chunk loop by the caller: ``tf32_fragment_offsets`` under ``tf32``, else the element
    offsets of the first 16-bit box's four 16-column steps."""
    if cutlass.const_expr(tf32):
        a_offs = tf32_fragment_offsets(lane, d_k, b_operand=False)
        kinv_offs = tf32_fragment_offsets(lane, d_k, b_operand=True)
    else:
        ki_row = lane % 8 + (8 if lane // 16 else 0)
        ki_col = 8 if (lane // 8) % 2 else 0
        a_row = lane % 8 + (8 if (lane // 8) % 2 else 0)
        a_col = 8 if (lane // 8) // 2 else 0
        kinv_offs = [opaque_i32(ki_row * 64 + swizzle_xor_128b(ki_row, i * 16 + ki_col)) for i in range(4)]
        a_offs = [opaque_i32(swizzle_xor_128b(a_row, a_row * 64 + i * 16 + a_col)) for i in range(4)]
    return a_offs, kinv_offs


def decay_stage_addresses(h_rows, rows: str, kh, s_rows, s_kinv, d_k: int, tf32: bool):
    """``mma_decay_16x16``'s ``(s_a, s_kinv, stage)`` at a decay ring stage, recording the
    reads: the views of the tf32 tiles ``rows + "32"`` of handle ``h_rows`` and ``Kinv`` of
    ``kh`` (stage 0) under ``tf32``, else the 16-bit tiles at ``s_rows`` and ``s_kinv`` and
    ``h_rows``'s stage offset (the rings advance together)."""
    if tf32:
        return (
            h_rows.view(rows + "32", read=True).iterator.toint(),
            kh.view("Kinv", read=True).iterator.toint(),
            0,
        )
    h_rows.access(rows, read=True, by="threads")
    kh.access("Kinv", read=True, by="threads")
    return s_rows, s_kinv, h_rows.index * (d_k * B_T * 2)
