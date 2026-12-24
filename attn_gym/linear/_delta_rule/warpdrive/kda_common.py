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
from cutlass.cute.nvgpu import tcgen05

from attn_gym.linear._delta_rule.gate import RawInputs
from attn_gym.warpdrive import AFTER_FENCE_COVERED, BEFORE_FENCE_COVERED
from attn_gym.warpdrive.compat import inline_ptx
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
    swizzle_xor_128b,
    tf32_round,
)
from .tmem_tiles import lane_half, load_tmem, pack_operand, store_tmem, tmem_tile
from .umma import (
    SWIZZLE_32B,
    SWIZZLE_NONE,
    MmaDesc,
    desc_opaque,
    instr_desc,
    mma_ts_op,
    mma_ts_tf32_op,
    smem_desc,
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
    state: cute.Tensor,
    row_valid,
    first: cutlass.Constexpr[int],
    width: cutlass.Constexpr[int],
    align: cutlass.Constexpr[int],
):
    """Store a key slice of this lane's row of the FP32 TMEM ``state`` tile as the destination dtype.
    The loads stay uncompleted: a caller whose next signal lets a GEMM rewrite the state waits for them.

    The load is warp-wide even for a 64-row value tile, where only half the lanes own rows.
    """
    for block in cutlass.range_constexpr(first // 32, (first + width) // 32):
        vals = load_tmem(cute.local_tile(state, (32, 32), (block, 0)))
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
def decay_state_row(vals, first: int, s_ex, layout=None) -> list:
    """This lane's 32x32b row ``vals`` of state columns ``first`` on, times the chunk's last-row
    decay exp2(g_last) from the gate exchange ``s_ex``, read four columns per vector load."""
    scaled = []
    for grp in cutlass.range_constexpr(len(vals) // 4):
        f = ld_shared_f32(s_ex + gate_offset(B_T - 1, first + grp * 4, layout), 4)
        for t in cutlass.range_constexpr(2):
            scaled += fmul2(vals[grp * 4 + 2 * t], vals[grp * 4 + 2 * t + 1], f[2 * t], f[2 * t + 1])
    return scaled


@cute.jit
def segment_gate_offset(row, channel, segment):
    """Address within a known segment; bprop reuses its per-channel segment here."""
    base = segment * (B_T * 32) + row * 32
    col = swizzle_xor_128b(row ^ segment, channel - segment * 32, 4)
    return 4 * (base + col)


# NOTE [Raw inputs]
# With ``raw_inputs`` (``RawInputs``) the forward kernels apply a serving layer's transforms as they read each
# operand, so the prefill, summary and shared prep see the same values. They repeat the arithmetic of the
# separate kernels operation by operation, and a raw call returns the bits of a prepared one:
#
#   gate  -> gate_transform(gate, A_log, dt_bias, kind="bounded", lower_bound=lower_bound)
#   beta  -> beta.float().sigmoid()
#   q, k  -> l2norm(x), rounded to the input dtype
#
# Reordering or fusing an operation changes FP32 bits, which flip roundings of the 16-bit operands
# downstream. Only paged calls, which always run ``fastmath``, take raw inputs.


@cute.jit
def gate_params(raw_inputs: RawInputs | None, head, channel):
    """The ``(A_log, dt_bias, lower_bound)`` of one key channel, or None for a natural-log gate."""
    params = None
    if cutlass.const_expr(raw_inputs is not None):
        params = (raw_inputs.A_log[head], raw_inputs.dt_bias[head, channel], raw_inputs.lower_bound)
    return params


# The prefill and prep loaders carry each beta in its own dtype from the global load to the store of its weight, so
# the conversion and sigmoid wait for the load there, not right after issuing it.


@cute.jit
def beta_weight(value, raw: cutlass.Constexpr[bool]):
    """A carried beta as the FP32 weight of the delta rule."""
    value = value.to(Float32)
    if cutlass.const_expr(raw):
        value = Float32(1.0) / (Float32(1.0) + cute.math.exp(-value))
    return value


@cute.jit
def l2_normalize(vals, dtype: cutlass.Constexpr):
    """``l2norm`` of a token row held as the fragments of eight consecutive lanes: 8 adjacent values per 64."""
    halves = []
    for half in cutlass.range_constexpr(len(vals) // 8):  # adjacent pairs first, as ``fixed_tree_sum``
        x = vals[8 * half : 8 * half + 8]
        a0, a1 = ffma2(x[0], x[2], x[0], x[2], *fmul2(x[1], x[3], x[1], x[3]))
        a2, a3 = ffma2(x[4], x[6], x[4], x[6], *fmul2(x[5], x[7], x[5], x[7]))
        total = (a0 + a1) + (a2 + a3)
        for level in cutlass.range_constexpr(3):
            total = total + shfl_bfly(total, 1 << level)
        halves.append(total)
    total = halves[0] + halves[1] if cutlass.const_expr(len(halves) == 2) else halves[0]
    inv = cute.math.rcp(cute.math.sqrt(total + Float32(1e-6), fastmath=True), approx=True, ftz=True)
    out = []
    for i in cutlass.range_constexpr(len(vals) // 2):
        out += f16x2_to_f32(fp32_to_fp16(*fmul2(vals[2 * i], vals[2 * i + 1], inv, inv), dtype=dtype), dtype=dtype)
    return out


@cute.jit
def bounded_log2_gate(g, params):
    """Replace the raw gates ``g`` of one key channel by their bounded log2 decays."""
    a_log, dt_bias, lower_bound = params
    to_log2 = Float32(RCP_LN2)
    amplitude = cute.math.exp2(a_log * to_log2, fastmath=True)
    for pair in cutlass.range_constexpr(B_T // 2):
        x = fmul2(*fadd2(g[2 * pair], g[2 * pair + 1], dt_bias, dt_bias), amplitude, amplitude)
        e = [cute.math.exp2(cute.math.absf(v) * -to_log2, fastmath=True) for v in x]
        r = [cute.math.rcp(v, approx=True, ftz=True) for v in fadd2(*e, Float32(1.0), Float32(1.0))]
        s = [cutlass.select_(v >= Float32(0.0), pos, neg) for v, pos, neg in zip(x, r, fmul2(*e, *r))]
        g[2 * pair], g[2 * pair + 1] = fmul2(*fmul2(*s, lower_bound, lower_bound), to_log2, to_log2)


@cute.jit
def load_log_gate(s_gate, gate_offsets, dtype: cutlass.Constexpr, params=None):
    """This lane's log2 gates over the chunk's rows, raw ones through ``gate_params``."""
    g = cute.make_rmem_tensor((B_T,), Float32)
    for row in cutlass.range_constexpr(B_T):
        if cutlass.const_expr(dtype is Float32):
            raw_g = lds_f32(s_gate + 4 * (gate_offsets[row % 8] + row * 32))
        else:
            raw_g = lds_16_f32(s_gate + 2 * (gate_offsets[row % 8] + row * 64), dtype)
        if cutlass.const_expr(params is None):
            raw_g = raw_g * Float32(RCP_LN2)
        g[row] = raw_g
    if cutlass.const_expr(params is not None):
        bounded_log2_gate(g, params)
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
    params=None,
):
    g = load_log_gate(s_gate, gate_offsets, dtype, params)
    if cutlass.const_expr(dtype is Float32):
        # The caller may store exp2(g) in place over this raw gate stage, into slots that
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
def stage_y(dst, y_lo, y_hi, two: cutlass.Constexpr[bool], dtype: cutlass.Constexpr):
    """Round Y to the solve dtype and stage it for the caller's publication."""
    for half, y in enumerate((y_lo, y_hi) if two else (y_lo,)):
        store_solve_operand(lane_half(dst, half), y, dtype)


@cute.jit
def stage_u16(src: cute.Tensor, dst: cute.Tensor, dtype: cutlass.Constexpr):
    """Stage the FP32 U tile in the input dtype for the caller's publication."""
    store_tmem(dst, pack_operand(load_tmem(src), dtype))


@cute.jit
def publish_tmem(ready):
    """Publish a staged operand where the arriving role varies by epoch."""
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

    def __cute_runtime_key__(self) -> tuple[str, str]:
        return tuple(self)


# ``intra_chunk_dtypes`` value -> its operand dtypes under bf16 io.
INTRA_CHUNK_DTYPES = {
    "tf32": OperandDtypes("tf32", "tf32"),
    "tf32+bf16": OperandDtypes("tf32", "bf16"),
    "bf16": OperandDtypes("bf16", "bf16"),
}
FP16_INTRA_CHUNK_DTYPES = "tf32+fp16"
FP16_OPERAND_DTYPES = OperandDtypes("tf32", "fp16")


def operand_dtypes(io: str, intra_chunk_dtypes: str) -> OperandDtypes:
    """Map a validated option to its kernel dtypes. FP16 io has one kernel set, so every valid value
    selects it."""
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


def tf32_k_major_tile():
    """Map (n, k) to a 32-bit word in the 16 x 16 TF32 B tile. Each unswizzled core matrix
    has eight rows of four words; ``solve_tile_desc`` describes that layout to the MMA."""
    return cute.make_layout(((8, 2), (4, 4)), stride=((4, 128), (1, 32)))


@cute.jit
def store_tf32_k_major(dst: cute.Tensor, acc, lane, transpose: cutlass.Constexpr[bool] = False):
    """Round an m16n16 mma.sync accumulator fragment to tf32 and store it K-major."""
    # Keep the byte address as a scalar until the stores. Native indexed stores split the
    # pairs and grow the TF32 recompute stack; per-element pointer casts also spill in bprop.
    base = dst.iterator.toint()
    for p in cutlass.range_constexpr(4):
        n = lane // 4 + (8 if p % 2 else 0)
        k = (p // 2) * 8 + 2 * (lane % 4)
        if cutlass.const_expr(transpose):
            for j in cutlass.range_constexpr(2):
                addr = base + 4 * dst.layout((k + j, n))
                inline_ptx("st.shared.b32 [$0], $1;", read_only_args=[addr, tf32_round(acc[2 * p + j])])
        else:
            addr = base + 4 * dst.layout((n, k))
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
    return B_T * B_T * (dtype.width // 8)


def solve_tile(tmem, name: str, warp, dtype):
    """This warp's tile of a 16-token solve operand region: TF32 words, or 16-bit pairs."""
    if dtype is Float32:
        return tmem_tile(tmem, name, warp, B_T)
    return tmem_tile(tmem, name, warp, B_T // 2, Int32)


@cute.jit
def store_solve_operand(dst, vals, dtype: cutlass.Constexpr):
    """Round one FP32 16x256b x2 fragment to the solve dtype and store it to the 16-row operand
    tile ``dst`` (``solve_tile``, one column per token). The caller waits for the store before
    publishing the operand."""
    if cutlass.const_expr(dtype is Float32):
        store_tmem(dst, [tf32_round(vals[i]) for i in range(8)])
    else:
        store_tmem(dst, pack_operand(vals, dtype))


def solve_smem_layout(dtype, stages: int):
    """SMEM (row, column, stage) layout shared by the inverse and causal-score rings: K-major
    TF32, or 16-bit rows in a 32-byte swizzle. ``solve_tile_desc`` describes it to the MMA."""
    if dtype is Float32:
        return cute.append(tf32_k_major_tile(), cute.make_layout(stages, stride=B_T * B_T))
    atom = tcgen05.make_smem_layout_atom(tcgen05.SmemLayoutAtomKind.K_SW32, dtype)
    return cute.tile_to_shape(atom, (B_T, B_T, stages), (0, 1, 2))


@cute.jit
def store_solve_tile(dst: cute.Tensor, acc, lane, adjoint: cutlass.Constexpr[bool] = False):
    """Store one 16 x 16 accumulator as T^-1 or A. The adjoint uses an MN-major
    16-bit MMA, but TF32 must transpose the tile itself to stay K-major."""
    dtype = dst.element_type
    if cutlass.const_expr(dtype is Float32):
        store_tf32_k_major(dst, acc, lane, transpose=adjoint)
    else:
        atom = cute.make_copy_atom(cute.nvgpu.warp.StMatrix8x8x16bOp(num_matrices=4), dtype)
        regs = cute.make_rmem_tensor((4,), Int32)
        for i in cutlass.range_constexpr(4):
            regs[i] = fp32_to_fp16(acc[2 * i], acc[2 * i + 1], dtype=dtype)
        # Each lane supplies one 16-byte row of the four 8 x 8 matrices, rows first.
        row = cute.local_tile(dst, (1, 8), (lane % 16, lane // 16))
        cute.copy(atom, cute.recast_tensor(regs, dtype), cute.coalesce(row))


@cute.jit
def invert_solve(l_regs, lane, dtype: cutlass.Constexpr):
    """``(I + L)^-1`` of a strictly lower 16 x 16 fp32 fragment with ``dtype`` operands."""
    if cutlass.const_expr(dtype is Float32):
        return invert_unit_lower_16x16_tf32([l_regs[i] for i in range(8)], lane)
    return invert_unit_lower_16x16_fragments(l_regs, lane, dtype)


@cute.jit
def solve_tile_desc(src: cute.Tensor, stage=None):
    """The solve MMA's B descriptor. The stride spans eight rows; the leading offset is
    128 bytes between adjacent TF32 core matrices in K, or 16 bytes for SW32."""
    width = src.element_type.width // 8
    addr = src.iterator.toint()
    if cutlass.const_expr(stage is not None):
        # KDA summary: keeping the stage displacement in bytes avoids extra spills for d_k=64.
        addr += src.layout((0, 0, stage)) * width
        src = src[None, None, 0]
    stride = src.layout((8, 0)) * width
    if cutlass.const_expr(src.element_type is Float32):
        return desc_opaque(smem_desc(addr, src.layout((0, 4)) * width, stride, SWIZZLE_NONE))
    return desc_opaque(smem_desc(addr, 16, stride, SWIZZLE_32B))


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


def stage_offset(tile: cute.Tensor, stage):
    """Byte offset of a decay stage in a flat (element, stage) ring. Keep it separate
    from the lane offset: projecting 16-bit stores first with ``h.view`` costs four spill
    pairs on d_k 128 KDA prefill. Scaling the combined offsets also changes scheduling."""
    return tile.layout((0, stage)) * (tile.element_type.width // 8)


def stage_address(tile: cute.Tensor, stage):
    return tile.iterator.toint() + stage_offset(tile, stage)


@cute.jit
def store_decay_keys(params, kh, row, lane_in_row, kd, ki, kd32, ki32, restore=None):
    """Store this lane's K decay and inverse rows. Backward summary includes the restored
    key in this stage; other kernels pass it on a separate channel."""
    decay, inv = params.s_kdecay, params.s_kinv
    kh.access("Kdecay", write=True)
    d_k = cute.size(decay, mode=[0]) // B_T
    if cutlass.const_expr(inv.element_type is Float32):
        inv32 = kh.view("Kinv", write=True)
        decay32 = kh.view("Kdecay32", write=True)
    else:
        assert decay.layout == inv.layout
        kh.access("Kinv", write=True)
    if cutlass.const_expr(restore is not None):
        restored = kh.view("Krestore", write=True)
    for half in cutlass.range_constexpr(d_k // 64):
        col = half * 64 + lane_in_row * 8
        box = 2 * box128(row, col)
        off = stage_offset(decay, kh.index) + box
        if cutlass.const_expr(inv.element_type is Float32):
            sts_tf32x8(inv32.iterator.toint(), row, col, ki32[8 * half : 8 * half + 8], d_k)
            sts_tf32x8(decay32.iterator.toint(), row, col, kd32[8 * half : 8 * half + 8], d_k)
        else:
            st_shared_v4(inv.iterator.toint() + off, ki[4 * half : 4 * half + 4])
        if cutlass.const_expr(restore is not None):
            st_shared_v4(restored.iterator.toint() + box, restore[4 * half : 4 * half + 4])
        st_shared_v4(decay.iterator.toint() + off, kd[4 * half : 4 * half + 4])


@cute.jit
def store_decay_queries(decay: cute.Tensor, qh, row, lane_in_row, qd, qd32, tf32: cutlass.Constexpr[bool]):
    """Store the IO query and, for a TF32 decay product, its TF32 copy."""
    qh.access("Qdecay", write=True)
    d_k = cute.size(decay, mode=[0]) // B_T
    if cutlass.const_expr(tf32):
        decay32 = qh.view("Qdecay32", write=True)
    for half in cutlass.range_constexpr(d_k // 64):
        col = half * 64 + lane_in_row * 8
        off = stage_offset(decay, qh.index) + 2 * box128(row, col)
        st_shared_v4(decay.iterator.toint() + off, qd[4 * half : 4 * half + 4])
        if cutlass.const_expr(tf32):
            sts_tf32x8(decay32.iterator.toint(), row, col, qd32[8 * half : 8 * half + 8], d_k)


@cute.jit
def store_restore(dst: cute.Tensor, h, row, lane_in_row, words):
    """Store one lane of the restored key at its own ring stage."""
    h.access("Krestore", write=True)
    for half in cutlass.range_constexpr(cute.size(dst, mode=[0]) // (B_T * 64)):
        col = half * 64 + lane_in_row * 8
        off = stage_offset(dst, h.index) + 2 * box128(row, col)
        st_shared_v4(dst.iterator.toint() + off, words[4 * half : 4 * half + 4])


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


def decay_stage_addresses(h_rows, rows: str, kh, src: cute.Tensor, inv: cute.Tensor):
    """Return (s_a, s_kinv, stage) for the register MMA, recording both reads. The byte
    displacement stage is zero for TF32: those views already select the stage."""
    if inv.element_type is Float32:
        return (
            h_rows.view(rows + "32", read=True).iterator.toint(),
            kh.view("Kinv", read=True).iterator.toint(),
            0,
        )
    assert src.layout == inv.layout
    h_rows.access(rows, read=True)
    kh.access("Kinv", read=True)
    # The two rings advance together; share the stage displacement across all ldmatrix loads.
    return src.iterator.toint(), inv.iterator.toint(), stage_offset(src, h_rows.index)
