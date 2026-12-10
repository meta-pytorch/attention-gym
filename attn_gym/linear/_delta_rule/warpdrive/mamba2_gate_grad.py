# SPDX-License-Identifier: BSD-3-Clause
"""Strictly crossing intra-chunk Mamba2 gate gradients (SM100).

``cu_seqlens[S+1]`` is a monotone int32 vector from zero to at most T. ``C,B[T,G,128]`` and
``x,dO[T,H,64]`` are packed BF16 or FP16 of the same dtype, feature-contiguous with 16-byte
aligned rows. ``dO`` is the cotangent **after** undoing the output gate. ``beta,g[T,H]`` are
strided FP32: the transformed (possibly signed) step and the inclusive log2 prefix of
``A * beta / ln(2)``, reset at each **sequence-local** 128-token boundary. No state checkpoint
is needed. Head h reads C and B at group ``h // (H/G)``. For each chunk and head return one
FP32 value per token (packed ``[T,H]``, zero in capacity slack)::

    R = C @ B.T; Z = dO @ x.T
    P[i,j] = R[i,j] Z[i,j] beta[j] 2**(g[i] - g[j])
    crossing[k] = sum(P[i,j] for j < k <= i)

This is a cotangent of the **natural-log** increments ``A * beta``: do not multiply it by
ln(2). A bprop128 supplying ``dbeta = <x,dU>`` (without the decay derivative), the per-write
exit-state contribution ``w``, the inter-output gate term ``dg``, and the decayed entering-
state/exit-cotangent dot ``carry`` combines them within each chunk::

    da[k] = crossing[k] + sum(dg[k:]) + carry + sum(w[:k])
    ddt_raw[k] = transform_slope[k] * (dbeta[k] + A * da[k])
    dA = sum(beta * da)                         # over tokens, for each head

Both MMAs accumulate in FP32. No score or weighted product is narrowed to 16 bits, so there
is no pre-narrowing tile scale to undo. The crossing reduction only adds included terms, in
FP32: no diagonal subtraction, row-dot difference or division by beta. TMA can fetch rows
past a sequence into an unused part of its tile. Each dot reduces *features*, not tokens;
explicit selects exclude noncausal dots and invalid rows even if they overflow or contain NaN.
Included raw MMA dots and the individual weighted terms and crossing partial sums must fit
FP32; this kernel does not recover precision already lost in the supplied prefix.

A persistent CTA walks (chunk, team of up to eight consecutive heads of one group) items. The
TMA and MMA warps produce R **once** per item and pipeline the per-head Z in a two-stage ring.
C and dO rows are loaded so that TMEM lane block L holds token groups L and 7 - L: each of the
four lane blocks then owns 9 of the 36 causal 16x16 tiles. Two warps stage the item's gates
and publish one stage containing all its heads and their range flags.
Five epilogue warps per lane block reduce its tiles and publish row sums, column sums,
diagonal crossings and rectangle sums through a two-stage ring. One final warpgroup folds
these disjoint pieces while the next head computes.
"""

from dataclasses import dataclass

import cutlass
import torch
from cuda.bindings import driver as cuda
from cutlass import Float32, Float64, Int32, Int64, cute
from cutlass.cute.arch import inline_ptx
from cutlass.cute.nvgpu import cpasync

from attn_gym._backends.arch import get_device_properties
from attn_gym._backends.cute.utils import validate_tma_tensor
from attn_gym.linear._delta_rule.wd_support import IO_DTYPE_NAMES
from attn_gym.warpdrive import (
    Consumer,
    Local,
    Producer,
    Ring,
    SmemPlan,
    StaticPersistent,
    Threads,
    Tma,
    Tmem,
    TmemPlan,
    Umma,
    WarpSpecialized,
    WorkCursor,
    WorkStream,
    role,
)
from attn_gym.warpdrive.cache import (
    compile_tvm_ffi,
    get_compile_target,
    jit_cache,
    make_fake_compact_tensor,
    make_fake_strided_tensor,
)
from attn_gym.warpdrive.cache.target import compile_target_scope, detect_compile_target
from attn_gym.warpdrive.primitives.tma_tiles import smem_box, swizzled_box, tma_load, tma_load_boxes, tma_stage_boxes

from .common import BOX, IO_CUTE_DTYPES, chunk_series_rows
from .contract import validate_cuda_tensors, validate_disjoint_outputs, validate_head_groups, validate_tensor
from .mamba2_chunk128 import TRAIN_B_T, N, P, validate_chunk128_int32
from .mamba2_decay import is_steep
from .ptx import fmul2, shfl_bfly, shfl_down, shfl_idx, shfl_up
from .ragged import token_major
from .tmem_tiles import lane_half, load_tmem, warp_tile
from .umma import SWIZZLE_128B, MmaDesc, instr_desc, mma_ss, smem_desc
from .work_tables import locate_row

G16 = 16  # tokens per row group and keys per column block
GROUPS = TRAIN_B_T // G16
EPILOGUE_TASKS = 5  # warps per lane block, which owns 9 causal tiles
TILE_VALUES = 8  # one lane's entries of a 16x16 tile in the 16x256b fragment
HEADS_PER_TILE, STAGES = 8, 2
HEADS_PER_GATE_WARP = HEADS_PER_TILE // 2
TOKENS_PER_COPY = 32 // HEADS_PER_GATE_WARP
# One C/B stage suffices: the R MMA releases it at the start of each chunk.
QK_STAGES, VALUE_STAGES, GATE_STAGES = 1, 2, 2
FOLD_STAGES = 2


@dataclass(frozen=True)
class GateGradParams:
    loads: tuple
    box: cute.ComposedLayout
    box16: cute.ComposedLayout
    beta: cute.Tensor
    g: cute.Tensor
    cu: cute.Tensor
    crossing: cute.Tensor
    groups: Int32
    teams_per_group: Int32


@dataclass(frozen=True)
class GateGradItem:
    """One chunk of one head team; ``valid <= 0`` (capacity slack or an empty chunk) skips it."""

    start: Int32
    valid: Int32
    slack: cutlass.Boolean
    group: Int32
    first_head: Int32
    heads: Int32


@cute.jit
def decode_item(p: GateGradParams, index) -> GateGradItem:
    teams = p.groups * p.teams_per_group
    slot, team = index // teams, index % teams
    group = team // p.teams_per_group
    offset = (team % p.teams_per_group) * HEADS_PER_TILE
    ratio = p.beta.shape[1] // p.groups
    # Include cu[-1] in the search: its artificial sequence covers capacity slack.
    seq = locate_row(TRAIN_B_T, p.cu.shape[0], p.cu, slot)
    bos = p.cu[seq]
    start = Int64(bos) + Int64(slot - chunk_series_rows(bos, seq, TRAIN_B_T)) * TRAIN_B_T
    slack = seq == p.cu.shape[0] - 1
    valid = Int32(0)
    if not slack:
        valid = Int32(cutlass.min(Int64(p.cu[seq + 1]) - start, TRAIN_B_T))
    return GateGradItem(
        Int32(start),
        valid,
        slack,
        group,
        group * ratio + offset,
        cutlass.min(HEADS_PER_TILE, ratio - offset),
    )


@cute.jit
def _normal_products(products):
    """All products in this warp's tile pair must have biased exponent 64..191."""
    valid = Int32(-1)
    for i in cutlass.range_constexpr(0, len(products), 4):
        # Gather four high bytes. Bit 6 of each byte is the high exponent bit, bit 5 the
        # next one: they must differ. This also rejects zero (the multiply may have flushed).
        tags = inline_ptx(
            "{ .reg .b32 a,b; prmt.b32 a, $1, $2, 0x7733; prmt.b32 b, $3, $4, 0x7733; prmt.b32 $0, a, b, 0x6420; }",
            write_only_types=[Int32],
            read_only_args=products[i : i + 4],
        )
        valid &= tags ^ (tags << 1)
    return cute.arch.vote_all_sync(valid & 0x40404040 == 0x40404040)


@cute.jit
def _fold_lanes(values, lane, bits):
    """Sum ``values`` over the lanes that differ in ``bits``. While two or more values remain,
    each bit halves them (the lane with the bit set keeps the upper half); afterwards a bit
    adds across lanes, which then agree."""
    for bit in bits:
        if cutlass.const_expr(len(values) > 1):
            high = lane & bit != 0
            half = len(values) // 2
            partials = []
            for j in cutlass.range_constexpr(half):
                lo, hi = values[j], values[j + half]
                peer = shfl_bfly(lo if high else hi, bit)
                partials.append(peer + (hi if high else lo))
            values = partials
        else:
            values = [values[0] + shfl_bfly(values[0], bit)]
    return values[0]


@cute.jit
def _quad_exclusive(value, q):
    """Exclusive prefix of ``value`` over the four lanes of a quad; ``q`` is the lane's rank."""
    total = Float32(0)
    for shift in (1, 2, 3):
        earlier = shfl_up(value, shift)
        total += earlier if q >= shift else Float32(0)
    return total


def group_rows(group: int) -> int:
    """First accumulator row (TMEM lane) of the 16-token ``group``. Lane block ``L`` holds
    groups ``L`` and ``7 - L``, so each block owns 9 of the 36 causal 16x16 tiles."""
    return 32 * group if group < GROUPS // 2 else 32 * (GROUPS - 1 - group) + G16


class Mamba2GateGrad(WarpSpecialized):
    def __init__(self, io_name: str):
        self.dtype = IO_CUTE_DTYPES[io_name]
        self.smem_plan = SmemPlan()
        self.qk = Ring(
            QK_STAGES,
            Tma(2 * TRAIN_B_T * N * 2),
            Umma,
            buffer={name: self.smem_plan.buffer(name, self.dtype, align=1024) for name in ("C", "B")},
        )
        self.values = Ring(
            VALUE_STAGES,
            Tma(2 * TRAIN_B_T * P * 2),
            Umma,
            buffer={name: self.smem_plan.buffer(name, self.dtype, align=1024) for name in ("dO", "x")},
        )
        # Two R and Z accumulators let the MMA prepare the next head (and chunk) while the
        # epilogue finishes the current one; R and Z fill all 512 TMEM columns.
        self.r = Ring(STAGES, Umma, Threads, release_fence="tmem_load")
        self.z = Ring(STAGES, Umma, Threads, release_fence="tmem_load")
        self.tmem_plan = TmemPlan().region("R", STAGES * TRAIN_B_T).region("Z", STAGES * TRAIN_B_T)
        self.gates = Ring(
            GATE_STAGES,
            Threads,
            Threads,
            buffer={
                name: self.smem_plan.buffer(name, Int32 if name == "Mode" else Float32)
                for name in ("G", "Beta", "HalfG", "Mode")
            },
        )
        self.fold = Ring(
            FOLD_STAGES,
            Threads,
            Threads,
            buffer={n: self.smem_plan.buffer(n, Float32) for n in ("Rows", "Cols", "Rect")},
        )
        self.work = WorkStream(schedule=StaticPersistent())

    def get_name(self) -> str:
        return f"warpdrive_mamba2_gate_grad_{self.dtype.__name__.lower()}"

    @cute.jit
    def _load(self, p, it, index: cutlass.Constexpr[int], name: cutlass.Constexpr[str], head, h):
        atom, view = p.loads[index]
        rows = cute.domain_offset((it.start, 0), view[None, None, head])
        boxes = tma_stage_boxes(h.view(name, write=True, by="tma"), 0, p.box)
        tma_load_boxes(atom, rows, boxes, h.barrier)

    @cute.jit
    def _load_grouped(self, p, it, index: cutlass.Constexpr[int], name, head, h):
        """Load an MMA row operand with token group ``g`` at rows ``group_rows(g)``."""
        atom, view = p.loads[index]
        stage = h.view(name, write=True, by="tma")
        for col in cutlass.range_constexpr(cute.size(stage) // (TRAIN_B_T * BOX)):
            for g in cutlass.range_constexpr(GROUPS):
                rows = cute.domain_offset((it.start + G16 * g, 0), view[None, None, head])
                addr = stage.iterator.toint() + (col * TRAIN_B_T + group_rows(g)) * BOX * 2
                dst = smem_box(self.dtype, addr, p.box16)
                dst = cute.make_tensor(cute.recast_ptr(dst.iterator, p.box16.inner, self.dtype), p.box16.outer)
                tma_load(atom, cute.local_tile(rows, (G16, BOX), (0, col)), dst, h.barrier)

    @role(warps=20, regs=56)
    @cute.jit
    def load(self, p: GateGradParams, *, qk: Producer, values: Producer, work: WorkCursor):
        while work.valid:
            it = decode_item(p, work.item[0])
            if it.valid > 0:
                with qk.produce() as h:
                    self._load_grouped(p, it, 0, "C", it.group, h)
                    self._load(p, it, 1, "B", it.group, h)
                for i in cutlass.range(it.heads, unroll=1):
                    with values.produce() as h:
                        self._load_grouped(p, it, 2, "dO", it.first_head + i, h)
                        self._load(p, it, 3, "x", it.first_head + i, h)
            work.advance()
        return qk, values, work

    @role(warps=range(22, 24), regs=56)
    @cute.jit
    def gate(self, p: GateGradParams, *, gates: Producer, work: WorkCursor, me: Local):
        while work.valid:
            it = decode_item(p, work.item[0])
            if it.valid > 0:
                with gates.produce() as gh:
                    self._stage_gates(p, it, gh, me)
                    self._prepare_gates(it, gh, me)
            work.advance()
        return gates, work

    @cute.jit
    def _stage_gates(self, p, it, gh, me):
        raw, steps = gh.view("G", write=True), gh.view("Beta", write=True)
        h = me.warp * HEADS_PER_GATE_WARP + me.lane % HEADS_PER_GATE_WARP
        # Short teams have lanes past the last head; keep the sliced source column in-bounds
        # for checked builds while the predicate still zero-fills those lanes.
        head = cutlass.select_(h < it.heads, it.first_head + h, it.first_head)
        atom = cute.make_copy_atom(cpasync.CopyG2SOp(), Float32, num_bits_per_copy=32)
        pred = cute.make_rmem_tensor((1,), cutlass.Boolean)
        # Each warp copies, then reads, its own four heads. Zero-fill short teams
        # and tails; the chunk ring publishes only after both warps finish.
        for m in cutlass.range_constexpr(TRAIN_B_T // TOKENS_PER_COPY):
            k = me.lane // HEADS_PER_GATE_WARP + TOKENS_PER_COPY * m
            pred[0] = (k < it.valid) & (h < it.heads)
            cute.copy(
                atom,
                cute.local_tile(p.g[None, head], (1,), (it.start + k,)),
                cute.local_tile(raw[None, h], (1,), (k,)),
                pred=pred,
            )
            cute.copy(
                atom,
                cute.local_tile(p.beta[None, head], (1,), (it.start + k,)),
                cute.local_tile(steps[None, h], (1,), (k,)),
                pred=pred,
            )
        cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_warp()

    @cute.jit
    def _prepare_gates(self, it, gh, me):
        raw, steps = gh.view("G", read=True), gh.view("Beta", read=True)
        half_g, mode = gh.view("HalfG", write=True), gh.view("Mode", write=True)
        start = me.warp * HEADS_PER_GATE_WARP
        for j in cutlass.range(
            cutlass.max(0, cutlass.min(HEADS_PER_GATE_WARP, it.heads - start)),
            unroll=1,
        ):
            stage = start + j
            gs = [raw[me.lane + 32 * s, stage] for s in range(4)]
            bs = [steps[me.lane + 32 * s, stage] for s in range(4)]
            lo, hi = Float32(0), Float32(0)  # include the chunk's incoming zero prefix
            normal_steps = cutlass.Boolean(True)
            for s in cutlass.range_constexpr(4):
                k = me.lane + 32 * s
                g, b = gs[s], bs[s]
                lo = cute.arch.fmin(lo, g)
                hi = cute.arch.fmax(hi, g)
                ab = cute.math.absf(b)
                normal_steps &= (k >= it.valid) | ((ab >= Float32(2.0**-24)) & (ab <= Float32(2.0**24)))
            lo = cute.arch.warp_redux_sync(lo, "fmin")
            hi = cute.arch.warp_redux_sync(hi, "fmax")
            span = hi - lo
            fast = cute.arch.vote_ballot_sync(normal_steps) == -1
            if me.lane == 0:
                mode[stage] = Int32(fast) | (Int32(is_steep(span)) << 1)
            for s in cutlass.range_constexpr(4):
                k = me.lane + 32 * s
                half_g[k, stage] = gs[s] * Float32(0.5)

    @cute.jit
    def _gemm(
        self,
        a: cutlass.Constexpr[str],
        b: cutlass.Constexpr[str],
        dim: cutlass.Constexpr[int],
        h,
        dst,
    ):
        desc = MmaDesc(
            TRAIN_B_T,
            TRAIN_B_T,
            dim,
            2,
            2,
            instr_desc(Float32, self.dtype, self.dtype, m=TRAIN_B_T, n=TRAIN_B_T),
        )
        lhs = smem_desc(h.view(a, read=True, by="umma").iterator.toint(), 16, 8 * 128, SWIZZLE_128B)
        rhs = smem_desc(h.view(b, read=True, by="umma").iterator.toint(), 16, 8 * 128, SWIZZLE_128B)
        mma_ss(desc, lhs, rhs, dst, False)

    @role(warps=21, regs=56)
    @cute.jit
    def mma(
        self,
        p: GateGradParams,
        *,
        qk: Consumer,
        values: Consumer,
        r: Producer,
        z: Producer,
        work: WorkCursor,
        tmem: Tmem,
    ):
        while work.valid:
            it = decode_item(p, work.item[0])
            if it.valid > 0:
                with qk.consume() as c, r.produce() as s:
                    dst = (
                        tmem.view("R", read=True, write=True, by="umma", lanes=range(128)).toint() + s.index * TRAIN_B_T
                    )
                    self._gemm("C", "B", N, c, dst)
                for i in cutlass.range(it.heads, unroll=1):
                    with values.consume() as v, z.produce() as s:
                        dst = (
                            tmem.view("Z", read=True, write=True, by="umma", lanes=range(128)).toint()
                            + s.index * TRAIN_B_T
                        )
                        self._gemm("dO", "x", P, v, dst)
            work.advance()
        return qk, values, r, z, work

    @cute.jit
    def _weights(self, tiles, stage, gh, flags, me):
        """This lane's eight P entries of each 16x16 tile ``(scores, values, group, block)``
        (TMEM addresses, row group, key block) in the 16x256b fragment: entry ``k`` is row
        ``16 * group + lane // 4 + 8 * ((k // 2) % 2)`` and key
        ``16 * block + 2 * (lane % 4) + k % 2 + 8 * (k // 4)``. A diagonal tile's noncausal
        entries are included: the fold masks them. The warp's tiles share one range vote, so
        their loads and products overlap; scores are re-read only on range failure."""
        raw, steps = gh.view("G", read=True), gh.view("Beta", read=True)
        out = []
        for _ in cutlass.range_constexpr(len(tiles)):
            vals = cute.make_rmem_tensor(TILE_VALUES, Float32)
            vals.fill(0)
            out.append(vals)
        fast = flags & 1 != 0
        if fast:
            rs = [load_tmem(tile[0]) for tile in tiles]
            zs = [load_tmem(tile[1]) for tile in tiles]
            q = []
            for t in cutlass.range_constexpr(len(tiles)):
                for k in cutlass.range_constexpr(TILE_VALUES // 2):
                    a, b = rs[t][2 * k], rs[t][2 * k + 1]
                    q.extend(fmul2(a, b, zs[t][2 * k], zs[t][2 * k + 1]))
            if cutlass.const_expr(self.dtype == cutlass.BFloat16):
                fast = _normal_products(q)
            if fast:
                # Each FP16 dot is a multiple of 2^-48 and below 2^39. With these bounds
                # (or the BF16 exponent check) Q*beta is normal or zero. Applying two half-
                # exponent factors cannot lose a representable normal result to range.
                half = gh.view("HalfG", read=True)
                for t in cutlass.range_constexpr(len(tiles)):
                    rows = [tiles[t][2] * G16 + me.lane // 4 + 8 * h for h in range(2)]
                    key0 = tiles[t][3] * G16 + 2 * (me.lane % 4)
                    for k in cutlass.range_constexpr(TILE_VALUES // 2):
                        a = half[rows[k % 2], stage]
                        key = key0 + 8 * (k // 2)
                        e0, e1 = a - half[key, stage], a - half[key + 1, stage]
                        if cutlass.const_expr(self.dtype == cutlass.Float16):
                            # Preserve 0 * scale when the scale overflows. The smallest
                            # nonzero |Q*beta| is 2^-120, so saturation cannot affect a
                            # finite term.
                            e0 = cutlass.min(126.0, e0)
                            e1 = cutlass.min(126.0, e1)
                        f0 = cute.math.exp2(e0, fastmath=True)
                        f1 = cute.math.exp2(e1, fastmath=True)
                        i = t * TILE_VALUES + 2 * k
                        u, v = fmul2(q[i], q[i + 1], steps[key, stage], steps[key + 1, stage])
                        u, v = fmul2(u, v, f0, f1)
                        out[t][2 * k], out[t][2 * k + 1] = fmul2(u, v, f0, f1)
        if not fast:
            # The unweighted product of three finite FP32 numbers fits FP64. In a steep
            # chunk split exp2(delta) into eighths: delta/8 is exact, and clipping at +/-768
            # cannot change a representable FP32 result (raw exponents range -447..384).
            steep = flags & 2 != 0
            for t in cutlass.range_constexpr(len(tiles)):
                rows = [tiles[t][2] * G16 + me.lane // 4 + 8 * h for h in range(2)]
                key0 = tiles[t][3] * G16 + 2 * (me.lane % 4)
                rs = load_tmem(tiles[t][0])
                zs = load_tmem(tiles[t][1])
                for k in cutlass.range_constexpr(TILE_VALUES):
                    key = key0 + k % 2 + 8 * (k // 4)
                    delta = raw[rows[(k // 2) % 2], stage] - raw[key, stage]
                    scale = Float64(cute.math.exp2(delta, fastmath=True))
                    if steep:
                        delta = cutlass.max(-768.0, cutlass.min(768.0, delta))
                        scale = Float64(cute.math.exp2(delta * Float32(0.125), fastmath=True))
                        for _ in cutlass.range_constexpr(3):
                            scale *= scale
                    v = Float64(rs[k]) * Float64(zs[k]) * Float64(steps[key, stage])
                    out[t][k] = Float32(v * scale)
        return out

    @cute.jit
    def _tile(self, lane_block, idx, diag: cutlass.Constexpr[bool]):
        """Causal tile ``idx`` (0..8) of a lane block as (bottom half, row group, key block).
        Tiles 1 and 2 are the diagonals."""
        if cutlass.const_expr(diag):
            bottom = idx == 2
            group = (GROUPS - 1 - lane_block) if bottom else lane_block
            return bottom, group, group
        off = idx - 2 if idx >= 3 else idx
        bottom = off >= lane_block
        group = (GROUPS - 1 - lane_block) if bottom else lane_block
        return bottom, group, (off - lane_block) if bottom else off

    @cute.jit
    def _tile_sums(self, it, vals, group, diag: cutlass.Constexpr[bool], sums, slot, me):
        """Reduce one tile into ``sums[slot]``: (column value, row sum, tile total). Below the
        diagonal the column value is the column sum (finalize takes its key prefix); on it,
        the in-tile crossing: rows ``i >= c`` of each row's exclusive prefix at key ``c``."""
        r, q = me.lane // 4, me.lane % 4
        live = [group * G16 + r + 8 * h < it.valid for h in range(2)]
        terms = cute.make_rmem_tensor(TILE_VALUES, Float32)
        if cutlass.const_expr(diag):
            for h in cutlass.range_constexpr(2):
                pairs = [vals[4 * x + 2 * h] + vals[4 * x + 2 * h + 1] for x in range(2)]
                before = [_quad_exclusive(pair, q) for pair in pairs]
                first = shfl_idx(before[0] + pairs[0], me.lane | 3)
                for x in cutlass.range_constexpr(2):
                    k = 4 * x + 2 * h
                    start = before[0] if x == 0 else first + before[1]
                    row, col = r + 8 * h, 2 * q + 8 * x
                    terms[k] = start if live[h] & (row >= col) else Float32(0)
                    terms[k + 1] = (start + vals[k]) if live[h] & (row > col) else Float32(0)
        else:
            for k in cutlass.range_constexpr(TILE_VALUES):
                terms[k] = vals[k] if live[(k // 2) % 2] else Float32(0)
        cols = [terms[4 * x + p] + terms[4 * x + 2 + p] for x in range(2) for p in range(2)]
        col = _fold_lanes(cols, me.lane, (16, 8, 4))
        sums[slot, 0] = col
        if cutlass.const_expr(not diag):
            halves = [(terms[2 * h] + terms[2 * h + 1]) + (terms[4 + 2 * h] + terms[5 + 2 * h])
                      for h in range(2)]  # fmt: skip
            sums[slot, 1] = _fold_lanes(halves, me.lane, (1, 2))
            sums[slot, 2] = _fold_lanes([col], me.lane, (1, 2, 8, 16))

    @cute.jit
    def _tiles(self, it, lane_block, idxs, diags, r_warp, z_warp, stage, gh, flags, sums, me):
        """Reduce a warp's tiles ``idxs`` (diagonal per ``diags``) of one head into ``sums``."""
        tiles = []
        for s in cutlass.range_constexpr(len(idxs)):
            bottom, group, block = self._tile(lane_block, idxs[s], diags[s])
            r_tile = cute.local_tile(lane_half(r_warp, Int32(bottom)), (G16, 16), (block, 0))
            z_tile = cute.local_tile(lane_half(z_warp, Int32(bottom)), (G16, 16), (block, 0))
            tiles.append((r_tile, z_tile, group, block))
        vals = self._weights(tiles, stage, gh, flags, me)
        for s in cutlass.range_constexpr(len(idxs)):
            self._tile_sums(it, vals[s], tiles[s][2], diags[s], sums, s, me)

    @cute.jit
    def _stores(self, lane_block, idxs, diags, sums, f, me):
        cols, rows, rect = f.view("Cols", write=True), f.view("Rows", write=True), f.view("Rect", write=True)
        col = 2 * (me.lane % 4) + (me.lane >> 3) % 2 + 8 * (me.lane >> 4)
        row = me.lane // 4 + 8 * (me.lane % 2)
        for s in cutlass.range_constexpr(len(idxs)):
            _, group, block = self._tile(lane_block, idxs[s], diags[s])
            if me.lane & 4 == 0:
                cols[col, block, group] = sums[s, 0]
            if cutlass.const_expr(not diags[s]):
                if me.lane & 2 == 0:
                    rows[row, block, group] = sums[s, 1]
                if me.lane == 0:
                    rect[block, group] = sums[s, 2]

    @role(warps=range(4 * EPILOGUE_TASKS), regs=80)
    @cute.jit
    def epilogue(
        self,
        p: GateGradParams,
        *,
        r: Consumer,
        z: Consumer,
        gates: Consumer,
        fold: Producer,
        work: WorkCursor,
        tmem: Tmem,
        me: Local,
    ):
        while work.valid:
            it = decode_item(p, work.item[0])
            if it.valid > 0:
                r, z, gates, fold = self._epilogue_item(it, r, z, gates, fold, tmem, me)
            work.advance()
        return r, z, gates, fold, work

    @cute.jit
    def _epilogue_item(self, it, r, z, gates, fold, tmem, me):
        """Warp ``(task, lane block)`` reduces its lane block's causal tiles ``task`` and
        ``task + 5`` (task 4: tile 4 alone), then stores them once the fold stage is free.
        Dispatch before the head loop: the same warp always owns the same pair of tiles."""
        lane_block, task = me.warp % 4, me.warp // 4
        if task == EPILOGUE_TASKS - 1:
            r, z, gates, fold = self._epilogue_tiles(
                it, r, z, gates, fold, tmem, me, lane_block, (EPILOGUE_TASKS - 1,), (False,)
            )
        elif (task == 1) | (task == 2):
            r, z, gates, fold = self._epilogue_tiles(
                it,
                r,
                z,
                gates,
                fold,
                tmem,
                me,
                lane_block,
                (task, task + EPILOGUE_TASKS),
                (True, False),
            )
        else:
            r, z, gates, fold = self._epilogue_tiles(
                it,
                r,
                z,
                gates,
                fold,
                tmem,
                me,
                lane_block,
                (task, task + EPILOGUE_TASKS),
                (False, False),
            )
        return r, z, gates, fold

    @cute.jit
    def _epilogue_tiles(self, it, r, z, gates, fold, tmem, me, lane_block, idxs, diags):
        """Hold the shared R and the item's gates while cycling only Z and the fold per head."""
        with r.consume() as rh, gates.consume() as gh:
            r_warp = cute.local_tile(
                warp_tile(tmem.view("R", read=True), lane_block, STAGES * TRAIN_B_T), (TRAIN_B_T, 32), (rh.index, 0)
            )
            for i in cutlass.range(it.heads, unroll=1):
                sums = cute.make_rmem_tensor((len(idxs), 3), Float32)
                with z.consume() as zh:
                    z_warp = cute.local_tile(
                        warp_tile(tmem.view("Z", read=True), lane_block, STAGES * TRAIN_B_T),
                        (TRAIN_B_T, 32),
                        (zh.index, 0),
                    )
                    flags = gh.view("Mode", read=True)[i]
                    self._tiles(it, lane_block, idxs, diags, r_warp, z_warp, i, gh, flags, sums, me)
                with fold.produce() as f:
                    self._stores(lane_block, idxs, diags, sums, f, me)
        return r, z, gates, fold

    @role(warps=range(24, 28), regs=48)
    @cute.jit
    def finalize(self, p: GateGradParams, *, fold: Consumer, work: WorkCursor, me: Local):
        while work.valid:
            it = decode_item(p, work.item[0])
            if it.slack:
                # Capacity slack has no sequence: its tokens get zero crossings.
                if it.start + me.tid < p.beta.shape[0]:
                    for i in cutlass.range(it.heads, unroll=1):
                        p.crossing[it.start + me.tid, it.first_head + i] = Float32(0)
            elif it.valid > 0:
                fold = self._finalize_item(p, it, fold, me)
            work.advance()
        return fold, work

    @cute.jit
    def _finalize_item(self, p, it, fold, me):
        """A crossing is its diagonal tile's + the key prefix (within its block) of the column
        sums below + the row suffix (within its group) of the row sums left + the full
        rectangles below-left."""
        k = me.warp * 32 + me.lane
        block, lane16 = k // G16, me.lane % G16
        for i in cutlass.range(it.heads, unroll=1):
            with fold.consume() as f:
                cols, rows, rect = f.view("Cols", read=True), f.view("Rows", read=True), f.view("Rect", read=True)
                below, height, whole = Float32(0), Float32(0), Float32(0)
                for a in cutlass.range_constexpr(GROUPS):
                    if a > block:
                        below += cols[lane16, block, a]
                        for b in cutlass.range_constexpr(a):
                            if b < block:
                                whole += rect[b, a]
                    if a < block:
                        height += rows[lane16, a, block]
                left = shfl_up(below, 1)
                left = left if lane16 >= 1 else Float32(0)
                for shift in (1, 2, 4, 8):
                    earlier = shfl_up(left, shift)
                    if lane16 >= shift:
                        left += earlier
                for shift in (1, 2, 4, 8):
                    later = shfl_down(height, shift)
                    if lane16 < G16 - shift:
                        height += later
                if k < it.valid:
                    p.crossing[it.start + k, it.first_head + i] = cols[lane16, block, block] + ((left + height) + whole)
        return fold

    @cute.kernel
    def kernel(self, loads, box, box16, beta, g, cu, out, groups, teams_per_group, bound):
        layouts = {name: cute.make_layout((TRAIN_B_T * N, QK_STAGES)) for name in ("C", "B")}
        for name in ("dO", "x"):
            layouts[name] = cute.make_layout((TRAIN_B_T * P, VALUE_STAGES))
        # In gate copies, eight consecutive token banks per head must not alias. In the
        # epilogue each head still has contiguous tokens.
        for name in ("HalfG", "Beta", "G"):
            layouts[name] = cute.make_layout(
                (TRAIN_B_T, HEADS_PER_TILE, GATE_STAGES),
                stride=(1, TRAIN_B_T + TOKENS_PER_COPY, HEADS_PER_TILE * (TRAIN_B_T + TOKENS_PER_COPY)),
            )
        for name in ("Rows", "Cols"):
            layouts[name] = cute.make_layout((G16, GROUPS, GROUPS, FOLD_STAGES))
        layouts["Rect"] = cute.make_layout((GROUPS, GROUPS, FOLD_STAGES))
        layouts["Mode"] = cute.make_layout((HEADS_PER_TILE, GATE_STAGES))
        self.begin_roles(work=bound, layouts=layouts)
        self.run_roles(GateGradParams(loads, box, box16, beta, g, cu, out, groups, teams_per_group))

    @cute.jit
    def __call__(self, c, b, x, do, beta, g, cu, out, max_ctas: Int32, stream: cuda.CUstream):
        box = swizzled_box(self.dtype, TRAIN_B_T, BOX)
        op = cpasync.CopyBulkTensorTileG2SOp()
        # C and dO are MMA row operands, loaded one 16-token group per box.
        box16 = swizzled_box(self.dtype, G16, BOX)
        loads = tuple(
            cpasync.make_tiled_tma_atom(op, token_major(t), layout, (rows, BOX))
            for t, layout, rows in (
                (c, box16, G16),
                (b, box, TRAIN_B_T),
                (do, box16, G16),
                (x, box, TRAIN_B_T),
            )
        )
        slots = chunk_series_rows(beta.shape[0], cu.shape[0], TRAIN_B_T)
        teams = cute.ceil_div(beta.shape[1] // b.shape[1], HEADS_PER_TILE)
        bound = self.work.bind((slots * b.shape[1] * teams, 1, 1), max_ctas=max_ctas)
        self.kernel.set_name_prefix(self.get_name())
        self.kernel(loads, box, box16, beta, g, cu, out, b.shape[1], teams, bound).launch(
            **self.launch_config(bound, min_blocks_per_mp=1), stream=stream
        )


@jit_cache
def compile_mamba2_gate_grad(op: Mamba2GateGrad):
    t, h, g = (cute.sym_int() for _ in range(3))
    # Distinct fake tensors share shapes, not strides (e.g. a transposed gate-prefix tape).
    c, b, x, do = (
        make_fake_strided_tensor(op.dtype, shape, stride_divisibility=8)
        for shape in ((t, g, N), (t, g, N), (t, h, P), (t, h, P))
    )
    beta, prefix = (make_fake_strided_tensor(Float32, (t, h), contiguous_dim=None) for _ in range(2))
    cu = make_fake_compact_tensor(Int32, (cute.sym_int(),), assumed_align=4)
    out = make_fake_strided_tensor(Float32, (t, h), assumed_align=4)
    return compile_tvm_ffi(op, c, b, x, do, beta, prefix, cu, out, Int32(1), gpu_arch=get_compile_target().gpu_arch)


def mamba2_gate_grad(
    c: torch.Tensor,
    b: torch.Tensor,
    x: torch.Tensor,
    do: torch.Tensor,
    beta: torch.Tensor,
    g: torch.Tensor,
    cu_seqlens: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    checked: bool = False,
) -> torch.Tensor:
    """Return the FP32 crossing term; see the module contract for the bprop128 epilogue."""
    if x.ndim != 3 or b.ndim != 3:
        raise ValueError("expected x[T,H,64] and B[T,G,128]")
    t, h, p = x.shape
    groups = b.shape[1]
    if p != P or do.shape != x.shape or b.shape != (t, groups, N) or c.shape != b.shape:
        raise ValueError("expected C,B[T,G,128] and x,dO[T,H,64]")
    validate_head_groups(h, groups)
    if x.dtype not in IO_DTYPE_NAMES or any(a.dtype != x.dtype for a in (do, c, b)):
        raise ValueError("all four activation tensors must share BF16 or FP16 dtype")
    validate_cuda_tensors(x, c=c, b=b, do=do, beta=beta, g=g, cu_seqlens=cu_seqlens)
    for name, a in (("c", c), ("b", b), ("x", x), ("do", do)):
        validate_tma_tensor(name, a)
    if any(a.shape != (t, h) or a.dtype != torch.float32 for a in (beta, g)):
        raise ValueError("expected FP32 beta and g of shape [T,H]")
    if (
        cu_seqlens.ndim != 1
        or not cu_seqlens.numel()
        or not cu_seqlens.is_contiguous()
        or cu_seqlens.dtype != torch.int32
    ):
        raise ValueError("cu_seqlens must be a nonempty contiguous int32 vector")
    validate_chunk128_int32(t, x, do, b, c, beta, g, cu_seqlens)
    teams = (h // groups + HEADS_PER_TILE - 1) // HEADS_PER_TILE
    slots = chunk_series_rows(t, cu_seqlens.numel(), TRAIN_B_T)
    # The device binary search adds two sequence indices; ceil_div rounds the head ratio up.
    if (
        max(h, h // groups + HEADS_PER_TILE - 1) >= 2**31
        or t * h > 2**31
        or cu_seqlens.numel() > 2**30
        or slots * groups * teams >= 2**31
    ):
        raise ValueError("packed dimensions, chunk search and launch grid must fit int32")
    if out is None:
        out = torch.empty((t, h), device=x.device, dtype=torch.float32)
    else:
        validate_cuda_tensors(x, out=out)
        validate_tensor("out", out, (t, h), ("float32",), align=4, compact=True)
        validate_disjoint_outputs((c, b, x, do, beta, g, cu_seqlens), out=out)
    if t:
        op = Mamba2GateGrad.get_or_build(IO_DTYPE_NAMES[x.dtype], checked=checked)
        sms = get_device_properties(x.device).multi_processor_count
        with compile_target_scope(detect_compile_target(x.device.index)):
            compile_mamba2_gate_grad(op)(c, b, x, do, beta, g, cu_seqlens, out, sms)
    return out
