# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Adapted from cudnn-frontend a2e1aec9, frost/kernel/mamba2_bprop_f16.py.

"""128-token Mamba2 backward on SM100 (state width N=128, value width P=64).

A CTA walks a sequence/head in reverse. A score, dQ, dK or dV accumulator row belongs
to one token; a dS row belongs to one state feature. The MMA warp issues:

    1 X Oᵀ -> Z          2 X dSᵀ -> dK        3 K dS -> dV
    4 K Qᵀ -> R          5 Qᵀ O′ += dS        6 O Sᵀ -> dQ
    7 dR K += dQ         8 dRᵀ Q += dK        9 Mᵀ O -> dV

CG0 weights Z/R and drains dQ. CG1 stages O′, applies the inter-chunk dK weight,
combines the two dV terms into dX and computes the write derivative (even at zero step).
CG2 prepares the entering dS, computes the carry dot and drains dK. In the row-dot
variant MMA2 and MMA6 instead use preweighted 16-bit X′ and O′; row dots replace the
separate decay and write derivatives. See docs/developers/mamba2-backward.md.
"""

from dataclasses import dataclass

import cutlass
from cuda.bindings import driver as cuda
from cutlass import Float32, Float64, Int32, cute
from cutlass.cute.arch import inline_ptx
from cutlass.cute.nvgpu import cpasync

from attn_gym.warpdrive import (
    AFTER_FENCE_COVERED,
    Consumer,
    Local,
    NamedBarrier,
    OneShot,
    Producer,
    Ring,
    RoleConfig,
    Slots,
    SmemPlan,
    Threads,
    Tma,
    Tmem,
    TmemPlan,
    Umma,
    Warps,
    WarpSpecialized,
    WorkCursor,
    WorkStream,
    bulk_commit_group,
    bulk_wait_group,
    fence_async_shared,
    role,
)
from attn_gym.warpdrive.cache import (
    compile_tvm_ffi,
    get_compile_target,
    jit_cache,
    make_fake_strided_tensor,
)
from attn_gym.warpdrive.primitives.ragged_tma import (
    RaggedTma,
    make_fake_tma_slots,
    ragged_load_boxes,
    ragged_store,
    ragged_store_boxes,
    segment_descriptors,
    tma_slot_rows,
)
from attn_gym.warpdrive.primitives.tma_tiles import smem_box, swizzled_box, tma_load_boxes, tma_stage_boxes

from .common import BOX, DSTATE_DST, IO_CUTE_DTYPES, WORK_ITEM_FIELDS, chunk_row
from .kda_common import lds_v4
from .mamba2_chunk128 import (
    FULL_BWD_PRECISION,
    TRAIN_B_T,
    Mamba2BwdPrecision,
    N,
    P,
    carry_factors,
    claim_row,
    exit_slot_row,
    gate128,
    write_factors,
)
from .mamba2_decay import (
    MAX_FINITE,
    NO_DT_LIMIT,
    fp16_tile_scale,
    is_steep,
    log2_abs,
    scale_values,
    state_tile_scale,
)
from .ptx import (
    elect_sync,
    f16x2_to_f32,
    fadd2,
    ffma2,
    fmul2,
    fp32_to_fp16,
    ld_shared_f32,
    opaque_f32_zero,
    shfl_bfly,
    shfl_idx,
    st_global_v,
    st_global_v4_f32,
    st_shared_f32,
    st_shared_v4,
    swizzle_xor_128b,
)
from .ragged import make_ragged_tmas
from .tmem_tiles import load_tmem, store_tmem, warp_tile
from .umma import (
    SWIZZLE_128B,
    MmaDesc,
    desc_opaque,
    instr_desc,
    mma_ss_op,
    mma_tmem_view,
    mma_ts_all_op,
    smem_desc,
)
from .work_item import WorkItem


@dataclass(frozen=True)
class ChunkItem(WorkItem):
    """The decoded work row as a loop-carriable CuTeDSL argument."""

    batch: Int32
    head: Int32
    write_start: Int32
    write_end: Int32
    compute_start: Int32
    compute_end: Int32
    batch_start: Int32
    batch_end: Int32


def decode_item(table, row):
    return ChunkItem(**vars(WorkItem(table, row)))


# (elements per stage, stages). DR stages dR for MMA7/8, then dQ for the store.
TILES = {
    "Q": (TRAIN_B_T * N, 1),
    "K": (TRAIN_B_T * N, 1),
    "X": (TRAIN_B_T * P, 1),
    "O": (TRAIN_B_T * P, 2),
    "S": (P * N, 1),
    "DS": (N * P, 1),
    "DR": (TRAIN_B_T * N, 1),
    "DK": (TRAIN_B_T * N, 1),
    "DX": (TRAIN_B_T * P, 1),
}


@dataclass(frozen=True)
class Params:
    q: RaggedTma
    k: RaggedTma
    x: RaggedTma
    o: RaggedTma
    dq: RaggedTma
    dk: RaggedTma
    dx: RaggedTma
    ck_atom: cute.CopyAtom
    ck_coord: cute.Tensor
    dt: cute.Tensor
    a: cute.Tensor
    items: cute.Tensor
    count: cute.Tensor
    counter: cute.Tensor
    dc: cute.Tensor
    db: cute.Tensor
    dbeta: cute.Tensor
    w: cute.Tensor
    dg: cute.Tensor
    carry: cute.Tensor
    beta: cute.Tensor | None
    g: cute.Tensor | None
    # Original, read-only MMA6 operands for BF16 overflow recovery.
    raw_o: cute.Tensor | None
    checkpoints: cute.Tensor | None
    seed: cute.Tensor | None
    dstate0: cute.Tensor | None
    d_skip: cute.Tensor | None
    box: cute.ComposedLayout
    ck_box: cute.ComposedLayout
    ratio: Int32
    units: Int32


class Mamba2Bprop128(WarpSpecialized):
    """Direct gate tapes with per-head partials, or final dB/dC for unshared heads."""

    row_dot = False

    def __init__(
        self,
        dtype_name: str,
        *,
        has_d: bool = False,
        scalar_d: bool = False,
        has_seed: bool = False,
        write_dstate: bool = False,
        final_bc: bool = False,
        range_safe: bool = True,
    ):
        self.range_safe = range_safe
        control_regs = 32
        if range_safe and not self.row_dot:
            # CG1 holds an inter dX row across its write dot. CG2 holds both the
            # entering and decayed adjoints until it selects the carry-dot precision.
            bf16_seed = dtype_name == "bf16" and has_seed
            self.roles = {
                "cg0": RoleConfig(range(4), regs=192 if bf16_seed else 208),
                "cg1": RoleConfig(range(4, 8), regs=128 if bf16_seed else 120),
                "cg2": RoleConfig(range(8, 12), regs=144),
            }
            control_regs = 48 if bf16_seed else 40
        elif not range_safe:
            # IO-dtype dQ uses a wider packed row than the FP32 panel drain.
            self.roles = {
                "cg0": RoleConfig(range(4), regs=232 if self.row_dot or final_bc else 224),
                "cg1": RoleConfig(range(4, 8), regs=112),
                "cg2": RoleConfig(range(8, 12), regs=120 if final_bc and not self.row_dot else 128),
            }
            control_regs = 40 if self.row_dot else 48
        if control_regs != 32:
            self.roles.update(
                {
                    name: RoleConfig(warp, regs=control_regs)
                    for warp, name in enumerate(("mma", "load", "scan", "store"), 12)
                }
            )
        if scalar_d and not has_d:
            raise ValueError("scalar_d requires a [heads] skip tensor")
        self.scalar_d, self.has_d = scalar_d, has_d
        self.dtype_name, self.io = dtype_name, IO_CUTE_DTYPES[dtype_name]
        self.has_seed, self.write_dstate = has_seed, write_dstate
        self.bc_dtype = self.io if final_bc else Float32
        # A preweighted inter term needs an intervening RMW only to match MMA7/8's scale.
        self.scale_dr = range_safe and self.io is cutlass.Float16
        self.scale_dq = not self.row_dot or self.scale_dr
        self.scale_dk = not self.row_dot or range_safe
        # Only ordinary-range row dots leave room for two whole IO-dtype partials in SMEM.
        self.store_bc = self.row_dot and final_bc and not range_safe
        self.smem_plan = plan = SmemPlan()
        gate_buf = plan.buffer("Gate", Float32)
        ticket_buf = plan.buffer("Ticket", Int32)
        self.scratch = {"Dot2": 4}
        if range_safe:
            self.scratch.update(StateScale=1, Mscale=TRAIN_B_T, Max0=4, Max2=4)
            if self.io is cutlass.Float16:
                self.scratch["DrScale"] = 2
        for name in self.scratch:
            plan.buffer(name, Float32, align=16)
        self.tiles = dict(TILES)
        # Direct gradients hold X and O until dX: a second raw O cannot get ahead of X.
        # Give O′ a dedicated stage so its producer need not wait for the preceding dX store.
        # Row dots release X early. Double-buffer raw O there and reuse DX for O′ until MMA6.
        if not self.row_dot:
            self.tiles["O"] = self.tiles["Prime"] = (TRAIN_B_T * P, 1)
        if not self.store_bc:
            # A full-chunk dB store uses SW128 panels. The wider gate payload
            # and M row scales in range-safe mode leave room for one, not two, panels.
            del self.tiles["DK"]
            self.tiles["PartialB"] = (TRAIN_B_T * (64 if self.range_safe else 128), 1)
        for name in self.tiles:
            plan.buffer(name, self.io, align=1024)

        def load(name, consumers):
            elements, stages = self.tiles[name]
            return Ring(stages, Tma(elements * 2), consumers, buffer=plan[name])

        self.x = load("X", {"mma": Umma, "cg1": Threads})
        self.o = load("O", {"mma": Umma, "cg1": Threads})
        self.k = load("K", {"mma": Umma, "cg2": Threads} if self.row_dot else Umma)
        self.q = load("Q", {"mma": Umma, "cg0": Threads})
        self.s = load("S", {"mma": Umma, "cg2": Threads})
        self.prime = Slots(1, Threads, Umma, buffer=plan["DX" if self.row_dot else "Prime"])
        self.scores = Ring(1, Umma, Threads, release_fence="tmem_load")
        self.m_weight = Slots(1, Threads, Umma, commit_fence="tmem_store")
        self.dstate = Slots(1, Threads, Umma, buffer=plan["DS"], commit_fence=("smem_async", "tmem_load", "tmem_store"))
        self.dr = Slots(1, Threads, Umma, buffer=plan["DR"])
        # Only range-safe chunks exchange scalar exponents. Ordinary chunks have no
        # scale epochs: their tensor handoffs do not wait for extra scalar readers.
        self.state_scale = Slots(
            1, Threads, Threads, buffer={k: plan[k] for k in ("StateScale", "Max2")} if range_safe else None
        )
        self.m_scale = Slots(
            1, Threads, Threads, buffer={k: plan[k] for k in ("Mscale", "Max0")} if range_safe else None
        )
        self.dr_scale = Slots(1, Threads, Threads, buffer=plan["DrScale"] if self.scale_dr else None)
        # dV has two epochs per chunk: MMA3's inter terms (CG1 scales dK), then MMA9's
        # intra term. MMA6 publishes an inter dQ only if CG0 must scale it. CG0 returns
        # that update with its dR operand; one MMA8 commit publishes both final dQ and dK.
        rmw = ("tmem_load", "tmem_store")
        self.dv = Slots(1, Umma, Threads, release_fence=rmw if self.scale_dk else "tmem_load")
        self.dq_inter = Slots(1, Umma, Threads, release_fence=rmw)
        self.dqk = Slots(1, Umma, Threads, release_fence="tmem_load")
        self.gate = Ring(2, Threads, Threads, buffer=gate_buf)
        self.ticket = Ring(2, Warps, Threads, buffer=ticket_buf)
        # In panel mode CG0/2 issue and drain their own dB/dC stores; the store
        # warp only reads the whole-tile outputs.
        bc_fence = "smem_async" if self.store_bc else None
        self.dq_out = Slots(1, Threads, Threads, buffer=plan["DR"], commit_fence=bc_fence)
        self.dk_out = Ring(
            1, Threads, Threads, buffer=plan["DK" if self.store_bc else "PartialB"], commit_fence=bc_fence
        )
        self.dx_out = Slots(1, Threads, Threads, buffer=plan["DX"], commit_fence="smem_async")
        self.cg0_sync = NamedBarrier(threads=128)
        self.cg2_sync = NamedBarrier(threads=128)
        self.tmem_plan = (
            TmemPlan()
            .region("ds", P)
            .region("dv", P)
            .region("dk", N)
            .region("dq", N)
            .region("score", TRAIN_B_T)
            .alias("m", "score", 0, TRAIN_B_T // 2)
        )
        if self.row_dot:
            # U′ occupies the leading dQ columns until MMA2 reads them. Before the next U′
            # write, both MMA's dQ update and CG0's final dQ load must release this epoch.
            self.udq = Slots(
                1,
                Threads,
                {"mma": Umma, "cg0": Threads},
                commit_fence="tmem_store",
                release_fence=("tmem_load", "tmem_store") if self.scale_dq else "tmem_load",
            )
            self.tmem_plan.alias("u", "dq", 0, P // 2)
        self.work = WorkStream(schedule=OneShot(grid="1d"))

    @cute.jit
    def _tmem_tile(self, ptr, me, columns: cutlass.Constexpr[int], dtype: cutlass.Constexpr = Float32):
        return warp_tile(ptr, me.warp % 4, columns, dtype)

    @cute.jit
    def read_row(
        self,
        tile,
        row,
        col: cutlass.Constexpr[int],
        count: cutlass.Constexpr[int],
    ):
        base = tile.iterator.toint() + ((col // BOX) * TRAIN_B_T + row) * BOX * 2
        values = []
        for off in cutlass.range_constexpr(0, count, 8):
            words = lds_v4(base + 2 * swizzle_xor_128b(row, (col + off) % BOX))
            for word in words:
                lo, hi = f16x2_to_f32(word, dtype=self.io)
                values += [lo, hi]
        return values

    @cute.jit
    def write_row(self, tile, row, col: cutlass.Constexpr[int], values):
        for off in cutlass.range_constexpr(0, len(values), 8):
            panel = (col + off) // BOX
            base = tile.iterator.toint() + (panel * TRAIN_B_T + row) * BOX * 2
            addr = base + 2 * swizzle_xor_128b(row, (col + off) % BOX)
            words = [fp32_to_fp16(values[off + i], values[off + i + 1], dtype=self.io) for i in range(0, 8, 2)]
            st_shared_v4(addr, words)

    @cute.jit
    def store_global_row(self, tensor, token, head, col: cutlass.Constexpr[int], values):
        ptr = tensor.iterator + tensor.layout((token, head, col))
        # Aligned partials write one complete 32-byte sector per lane. Keep the
        # 16-byte host contract (e.g. a strided destination with a 4-float offset).
        if (ptr.toint() & 31) == 0:
            for off in cutlass.range_constexpr(0, len(values), 8):
                inline_ptx(
                    "st.global.v8.f32 [$0], {$1,$2,$3,$4,$5,$6,$7,$8};",
                    read_only_args=[(ptr + off).toint(), *values[off : off + 8]],
                )
        else:
            for off in cutlass.range_constexpr(0, len(values), 4):
                st_global_v4_f32((ptr + off).toint(), *values[off : off + 4])

    def gemm_desc(self, n, k, at=False, bt=False):
        return MmaDesc(
            128,
            n,
            k,
            2,
            2,
            instr_desc(Float32, self.io, self.io, m=128, n=n, a_mn_major=at, b_mn_major=bt),
            atranspose=at,
            btranspose=bt,
        )

    @cute.jit
    def sdesc(self, tile, lbo: cutlass.Constexpr[int] = 16):
        return desc_opaque(smem_desc(tile.iterator.toint(), lbo, 1024, SWIZZLE_128B))

    def get_name(self) -> str:
        suffix = "_finalbc" if self.bc_dtype is self.io else ""
        if not self.range_safe:
            suffix += "_ordinary"
        if self.row_dot:
            suffix += "_rowdot"
        return f"wd_mamba2_bprop128_{self.dtype_name}{suffix}{self.trace_key()}"

    @staticmethod
    def tma_slot_rows(heads: int) -> int:
        return tma_slot_rows(7, TRAIN_B_T, heads)

    @cute.jit
    def next_row(self, ticket):
        with ticket.consume() as h:
            row = h.view(read=True)[0]
        return row, ticket

    @cute.jit
    def load_box(self, channel, rt, desc, head, rows, box):
        with channel.produce() as h:
            boxes = tma_stage_boxes(h.view(write=True, by="tma"), 0, box)
            ragged_load_boxes(rt, boxes, rows, (head,), h.barrier, desc)
        return channel

    @cute.jit
    def load_state(self, sh, p, it, c):
        ck = chunk_row(it.batch_start, it.batch, c, TRAIN_B_T)
        tma_load_boxes(
            p.ck_atom,
            p.ck_coord[None, None, it.head, ck],
            tma_stage_boxes(sh.view(write=True, by="tma"), 0, p.ck_box),
            sh.barrier,
        )

    @role(warps=13, regs=32)
    @cute.jit
    def load(
        self,
        p: Params,
        *,
        x: Producer,
        o: Producer,
        k: Producer,
        q: Producer,
        s: Producer,
        ticket: Producer,
        work: WorkCursor,
        me: Local,
    ):
        while work.valid:
            row, _, _ = work.item
            total = p.count[0]
            while row < total:
                it = decode_item(p.items, row)
                descs = segment_descriptors((p.x, p.o, p.k, p.q), it.batch_end, it.head, it.backward_chunks > 0)
                group = it.head // p.ratio
                for rev in cutlass.range(it.backward_chunks, unroll=1):
                    c = it.compute_end - 1 - rev
                    with self.trace_region("load.chunk", payload=c):
                        rows = it.chunk_rows(c, TRAIN_B_T)
                        x = self.load_box(x, p.x, descs[0], it.head, rows, p.box)
                        if cutlass.const_expr(self.row_dot):
                            # MMA2 needs the CG2 state publication, not the next K/Q pair.
                            with s.produce() as sh:
                                self.load_state(sh, p, it, c)
                        o = self.load_box(o, p.o, descs[1], it.head, rows, p.box)
                        k = self.load_box(k, p.k, descs[2], group, rows, p.box)
                        q = self.load_box(q, p.q, descs[3], group, rows, p.box)
                        if cutlass.const_expr(not self.row_dot):
                            with s.produce() as sh:
                                self.load_state(sh, p, it, c)
                row = claim_row(p.counter, p.units, me.lane)
                with ticket.produce() as th:
                    if me.lane == 0:
                        th.view(write=True)[0] = row
            work.advance()
        return x, o, k, q, s, ticket, work

    @role(warps=14, regs=32)
    @cute.jit
    def scan(self, p: Params, *, gate: Producer, ticket: Consumer, work: WorkCursor, me: Local):
        while work.valid:
            row, _, _ = work.item
            total = p.count[0]
            while row < total:
                it = decode_item(p.items, row)
                for rev in cutlass.range(it.backward_chunks, unroll=1):
                    c = it.compute_end - 1 - rev
                    with self.trace_region("scan.chunk", payload=c):
                        start, valid = it.chunk_rows(c, TRAIN_B_T)
                        steps, prefix, span = gate128(
                            p.dt,
                            p.a[it.head],
                            Float32(0.0),
                            start,
                            it.batch_end,
                            it.head,
                            me.lane,
                            False,
                            NO_DT_LIMIT,
                        )
                        with gate.produce() as gh:
                            gate_tile = gh.view(write=True)
                            for i in cutlass.range_constexpr(4):
                                j = me.lane + 32 * i
                                gate_tile[j, 0], gate_tile[j, 1] = prefix[i], steps[i]
                                if cutlass.const_expr(self.range_safe):
                                    gate_tile[j, 2] = span
                                if cutlass.const_expr(not self.row_dot):  # noqa: SIM102
                                    if (c < it.write_end) & (j < valid):
                                        p.beta[start + j, it.head] = steps[i]
                                        p.g[start + j, it.head] = prefix[i]
                row, ticket = self.next_row(ticket)
            work.advance()
        return gate, ticket, work

    @cute.jit
    def store_box(self, rt, h, desc, p, it, c):
        if c < it.write_end:
            boxes = tma_stage_boxes(h.view(read=True, by="tma"), 0, p.box)
            ragged_store_boxes(rt, boxes, it.chunk_rows(c, TRAIN_B_T), (it.head,), desc)
        # Keep exactly one group per staged output, including chunks that do not write.
        bulk_commit_group()

    @role(warps=15, regs=32)
    @cute.jit
    def store(
        self,
        p: Params,
        *,
        dq_out: Consumer,
        dk_out: Consumer,
        dx_out: Consumer,
        ticket: Consumer,
        work: WorkCursor,
    ):
        while work.valid:
            row, _, _ = work.item
            total = p.count[0]
            while row < total:
                it = decode_item(p.items, row)
                if cutlass.const_expr(not self.store_bc):
                    (xdesc,) = segment_descriptors((p.dx,), it.batch_end, it.head, it.backward_chunks > 0)
                else:
                    qdesc, kdesc, xdesc = segment_descriptors(
                        (p.dq, p.dk, p.dx), it.batch_end, it.head, it.backward_chunks > 0
                    )
                for rev in cutlass.range(it.backward_chunks, unroll=1):
                    c = it.compute_end - 1 - rev
                    with self.trace_region("store.chunk", payload=c):
                        if cutlass.const_expr(self.store_bc):
                            qh = dq_out.wait(0)
                            self.store_box(p.dq, qh, qdesc, p, it, c)
                            kh = dk_out.wait()
                            self.store_box(p.dk, kh, kdesc, p, it, c)
                        else:
                            dq_out.consume_unread(0)
                            dk_out.consume_unread()
                        xh = dx_out.wait(0)
                        self.store_box(p.dx, xh, xdesc, p, it, c)
                        if cutlass.const_expr(self.store_bc):
                            bulk_wait_group(2, read=True)
                            qh.release()
                            bulk_wait_group(1, read=True)
                            kh.release()
                        bulk_wait_group(0, read=True)
                        xh.release()
                row, ticket = self.next_row(ticket)
            work.advance()
        bulk_wait_group(0)
        return dq_out, dk_out, dx_out, ticket, work

    @role(warps=12, regs=32)
    @cute.jit
    def mma(
        self,
        p,
        *,
        x: Consumer,
        o: Consumer,
        k: Consumer,
        q: Consumer,
        s: Consumer,
        prime: Consumer,
        scores: Producer,
        m_weight: Consumer,
        ticket: Consumer,
        dstate: Consumer,
        dr: Consumer,
        dv: Producer,
        dq_inter: Producer,
        dqk: Producer,
        work: WorkCursor,
        tmem: Tmem,
    ):
        return self._mma_group(
            p, x, o, k, q, s, prime, scores, m_weight, ticket, dstate, dr, dv, dq_inter, dqk, work, tmem, None
        )

    @cute.jit
    def _mma_group(
        self, p, x, o, k, q, s, prime, scores, m_weight, ticket, dstate, dr, dv, dq_inter, dqk, work, tmem, udq
    ):
        issue = elect_sync()
        while work.valid:
            row, _, _ = work.item
            total = p.count[0]
            while row < total:
                it = decode_item(p.items, row)
                for rev in cutlass.range(it.backward_chunks, unroll=1):
                    c = it.compute_end - 1 - rev
                    with self.trace_region("mma.chunk", payload=c):
                        has_state = cutlass.Boolean(True) if cutlass.const_expr(self.has_seed) else rev > 0
                        xh = x.wait(skip_fence="after", reason=AFTER_FENCE_COVERED)
                        oh = o.wait(skip_fence="after", reason=AFTER_FENCE_COVERED)
                        zh = scores.acquire()
                        # Even an initializing GEMM reads its accumulator on subsequent K steps.
                        score = mma_tmem_view(tmem, "score", TRAIN_B_T, read=True, write=True).toint()
                        mma_ss_op(
                            self.gemm_desc(TRAIN_B_T, P),
                            self.sdesc(xh.view(read=True, by="umma")),
                            self.sdesc(oh.view(read=True, by="umma")),
                            score,
                            False,
                            issue,
                        )
                        zh.commit()
                        if cutlass.const_expr(self.row_dot):
                            xh.release()
                        dkh = dqk.acquire(0, skip_fence="after", reason=AFTER_FENCE_COVERED)
                        if cutlass.const_expr(self.row_dot):
                            u_stage = udq.wait(0, skip_fence="after", reason=AFTER_FENCE_COVERED)
                        kh = k.wait(skip_fence="after", reason=AFTER_FENCE_COVERED)
                        inter = dv.acquire(0, skip_fence="after", reason=AFTER_FENCE_COVERED)
                        dsh = dstate.wait(0)
                        if has_state:
                            state = dsh.view("DS", read=True, by="umma")
                            if cutlass.const_expr(not self.row_dot):
                                mma_ss_op(
                                    self.gemm_desc(N, P),
                                    self.sdesc(xh.view(read=True, by="umma")),
                                    self.sdesc(state),
                                    mma_tmem_view(tmem, "dk", TRAIN_B_T, read=True, write=True).toint(),
                                    False,
                                    issue,
                                )
                            else:
                                u = mma_tmem_view(tmem, "u", TRAIN_B_T, read=True).toint()
                                mma_ts_all_op(
                                    self.gemm_desc(N, P),
                                    u,
                                    self.sdesc(state),
                                    mma_tmem_view(tmem, "dk", TRAIN_B_T, read=True, write=True).toint(),
                                    False,
                                    issue,
                                )
                            mma_ss_op(
                                self.gemm_desc(P, N, bt=True),
                                self.sdesc(kh.view(read=True, by="umma")),
                                self.sdesc(dsh.view("DS", read=True, by="umma"), N * 128),
                                mma_tmem_view(tmem, "dv", TRAIN_B_T, read=True, write=True).toint(),
                                False,
                                issue,
                            )
                        if cutlass.const_expr(not self.row_dot):
                            xh.release()
                        inter.commit()
                        qh = q.wait(skip_fence="after", reason=AFTER_FENCE_COVERED)
                        rh = scores.acquire()
                        score = mma_tmem_view(tmem, "score", TRAIN_B_T, read=True, write=True).toint()
                        mma_ss_op(
                            self.gemm_desc(TRAIN_B_T, N),
                            self.sdesc(kh.view(read=True, by="umma")),
                            self.sdesc(qh.view(read=True, by="umma")),
                            score,
                            False,
                            issue,
                        )
                        rh.commit()
                        uh = prime.wait(0)
                        ds = mma_tmem_view(tmem, "ds", TRAIN_B_T, read=True, write=True).toint()
                        mma_ss_op(
                            self.gemm_desc(P, TRAIN_B_T, at=True, bt=True),
                            self.sdesc(qh.view(read=True, by="umma"), TRAIN_B_T * 128),
                            self.sdesc(uh.view(read=True, by="umma"), TRAIN_B_T * 128),
                            ds,
                            has_state,
                            issue,
                        )
                        dsh.release()
                        sh = s.wait()
                        if cutlass.const_expr(self.scale_dq):
                            dqh = dq_inter.acquire(0)
                        mma_ss_op(
                            self.gemm_desc(N, P, bt=True),
                            self.sdesc(uh.view(read=True, by="umma"))
                            if cutlass.const_expr(self.row_dot)
                            else self.sdesc(oh.view(read=True, by="umma")),
                            self.sdesc(sh.view(read=True, by="umma"), P * 128),
                            mma_tmem_view(tmem, "dq", TRAIN_B_T, read=True, write=True).toint(),
                            False,
                            issue,
                        )
                        sh.release()
                        uh.release()
                        if cutlass.const_expr(self.scale_dq):
                            dqh.commit()
                        drh = dr.wait(0)
                        mma_ss_op(
                            self.gemm_desc(N, TRAIN_B_T, at=True, bt=True),
                            self.sdesc(drh.view("DR", read=True, by="umma"), TRAIN_B_T * 128),
                            self.sdesc(kh.view(read=True, by="umma"), TRAIN_B_T * 128),
                            mma_tmem_view(tmem, "dq", TRAIN_B_T, read=True, write=True).toint(),
                            True,
                            issue,
                        )
                        if cutlass.const_expr(self.row_dot):
                            u_stage.release()
                        kh.release()
                        if cutlass.const_expr(self.scale_dk):
                            intra = dv.acquire(0)
                        mma_ss_op(
                            self.gemm_desc(N, TRAIN_B_T, bt=True),
                            self.sdesc(drh.view("DR", read=True, by="umma")),
                            self.sdesc(qh.view(read=True, by="umma"), TRAIN_B_T * 128),
                            mma_tmem_view(tmem, "dk", TRAIN_B_T, read=True, write=True).toint(),
                            has_state,
                            issue,
                        )
                        drh.release()
                        dkh.commit()
                        qh.release()
                        if cutlass.const_expr(not self.scale_dk):
                            # MMA9 overwrites MMA3's dV after CG1 has read the inter term.
                            intra = dv.acquire(0, skip_fence="after", reason=AFTER_FENCE_COVERED)
                        mh = m_weight.wait(0)
                        m = mma_tmem_view(tmem, "m", TRAIN_B_T, read=True).toint()
                        mma_ts_all_op(
                            self.gemm_desc(P, TRAIN_B_T, bt=True),
                            m,
                            self.sdesc(oh.view(read=True, by="umma"), TRAIN_B_T * 128),
                            mma_tmem_view(tmem, "dv", TRAIN_B_T, read=True, write=True).toint(),
                            False,
                            issue,
                        )
                        intra.commit()
                        mh.release()
                        oh.release()
                row, ticket = self.next_row(ticket)
            work.advance()
        if cutlass.const_expr(self.row_dot):
            return x, o, k, q, s, prime, scores, m_weight, ticket, work, dstate, dr, dv, dq_inter, dqk, udq
        return x, o, k, q, s, prime, scores, m_weight, ticket, work, dstate, dr, dv, dq_inter, dqk

    # ---- Score group (CG0): Z/R weighting, dQ inter term ----

    @cute.jit
    def _store_dr_words(self, dr_tile, row, col: cutlass.Constexpr[int], words):
        # DR is two swizzled 128x64 panels. Keep the first half packed while reading the second.
        base = dr_tile.iterator.toint() + ((col // BOX) * TRAIN_B_T + row) * BOX * 2
        for w in cutlass.range_constexpr(0, len(words), 4):
            offset = swizzle_xor_128b(row, (col + 2 * w) % BOX)
            st_shared_v4(base + 2 * offset, words[w : w + 4])

    @cute.jit
    def _load_score_half(self, tile):
        vals = load_tmem(tile, columns=32)
        cute.arch.fence_view_async_tmem_load()
        return vals

    @cute.jit
    def _score_values(self, mscale, raw, gate_tile, col, j, valid, shift, sign):
        """Consume the common query factors when both operands are representable."""
        span = gate_tile[0, 2]
        last = gate_tile[127, 0]
        gj = gate_tile[j, 0]
        root = Float32(1.0 / 3.0) if span > 126.0 else Float32(1.0)
        wide = span > 126.0
        radius = span - cute.math.absf(last * Float32(0.5))
        factored = ((radius + cute.math.absf(shift)) <= (375.0 if wide else 125.0)) & (
            (span + cute.math.absf(shift) <= 125.0) | wide
        )
        f = [Float32(0.0) for _ in raw]
        if factored:
            key = (last * Float32(0.5) - gj) + shift
            factor = cute.math.copysign(cute.math.exp2(key * root, fastmath=True), sign)
            for i in cutlass.range_constexpr(0, len(raw), 2):
                f[i], f[i + 1] = fmul2(mscale[col + i], mscale[col + i + 1], factor, factor)
            if span + cute.math.absf(shift) > 375.0:
                for i in cutlass.range_constexpr(len(raw)):
                    f[i] = cute.math.copysign(cute.arch.fmin(cute.math.absf(f[i]), Float32(2.0**126)), sign)
        else:
            wide = cutlass.Boolean(True)
            for i in cutlass.range_constexpr(len(raw)):
                e = (gate_tile[col + i, 0] - gj) + shift
                f[i] = cute.math.copysign(
                    cute.math.exp2(cute.arch.fmin(e * Float32(1.0 / 3.0), 126.0), fastmath=True),
                    sign,
                )
        vals = []
        for i in cutlass.range_constexpr(0, len(raw), 2):
            vals += list(fmul2(raw[i], raw[i + 1], f[i], f[i + 1]))
        if wide:
            for i in cutlass.range_constexpr(0, len(raw), 2):
                lo, hi = fmul2(vals[i], vals[i + 1], f[i], f[i + 1])
                vals[i], vals[i + 1] = fmul2(lo, hi, f[i], f[i + 1])
        # Clipping selects the *final* result: a masked raw score can overflow.
        for i in cutlass.range_constexpr(len(raw)):
            vals[i] = vals[i] if (j <= col + i) & (col + i < valid) & (sign != 0.0) else Float32(0.0)
        return vals

    @cute.jit
    def _scaled_m_tile(self, mscale, tmem, gate_tile, valid, me):
        """Fast path: form the weighted row's FP32 peak, retaining packed M at k=0.

        If every causal product underflowed, the peak is subnormal, or a product
        overflowed, recover the peak exponent from raw R and the log-prefix first.
        Only rows outside the safe window need a second weighting/pack pass.
        """
        src = self._tmem_tile(tmem.view("score", read=True), me, TRAIN_B_T)
        io = self.io
        span = cutlass.const_expr(14 if io is cutlass.Float16 else 40)
        gj = gate_tile[me.tid, 0]
        maximum = Float32(0.0)
        live_raw = cutlass.Boolean(False)
        packed = []
        for col in cutlass.range_constexpr(0, TRAIN_B_T, 16):
            raw = load_tmem(cute.local_tile(src, (16, 32), (col // 16, 0)))
            val = self._score_values(mscale, raw, gate_tile, col, me.tid, valid, Float32(0.0), Float32(1.0))
            for i in cutlass.range_constexpr(16):
                maximum = cute.arch.fmax(maximum, cute.math.absf(val[i]))
                live_raw = live_raw | ((me.tid <= col + i) & (col + i < valid) & (raw[i] != 0.0))
            for i in cutlass.range_constexpr(0, 16, 2):
                packed.append(fp32_to_fp16(val[i], val[i + 1], dtype=io))
        k = Float32(0.0)
        too_small = maximum < Float32(2.0**-126)
        too_big = maximum > Float32(MAX_FINITE)
        if cute.arch.vote_any_sync(live_raw & (too_small | too_big)):
            log_peak = Float32(-float("inf"))
            for block in cutlass.range(8, unroll=1):
                raw = load_tmem(cute.local_tile(src, (16, 32), (block, 0)))
                for i in cutlass.range_constexpr(16):
                    col = block * 16 + i
                    e = log2_abs(raw[i]) + (gate_tile[col, 0] - gj)
                    live = (me.tid <= col) & (col < valid) & (raw[i] != 0.0)
                    log_peak = cute.arch.fmax(log_peak, e if live else Float32(-float("inf")))
            if (cute.math.absf(log_peak) > span) & (log_peak != Float32(-float("inf"))):
                k = Float32(Int32(cute.arch.fmax(cute.arch.fmin(log_peak, 126.0), -126.0)))
        else:
            _, k = state_tile_scale(maximum, span)
        if cute.arch.vote_any_sync(k != 0.0):
            for col in cutlass.range_constexpr(0, TRAIN_B_T, 16):
                raw = load_tmem(cute.local_tile(src, (16, 32), (col // 16, 0)))
                val = self._score_values(mscale, raw, gate_tile, col, me.tid, valid, -k, Float32(1.0))
                for i in cutlass.range_constexpr(0, 16, 2):
                    packed[(col + i) // 2] = fp32_to_fp16(val[i], val[i + 1], dtype=io)
        cute.arch.fence_view_async_tmem_load()
        dst = self._tmem_tile(tmem.view("m", write=True), me, TRAIN_B_T // 2, Int32)
        store_tmem(dst, packed)
        cute.arch.fence_view_async_tmem_store()
        self.cg0_sync.sync(aligned=True)
        mscale[me.tid] = k

    @cute.jit
    def _range_dq_inter(self, query_tile, p, it, c, tmem, gate_tile, down, me):
        """Apply Gamma after dO @ S.T, dot with Q, then normalize for the dR accumulation."""
        dq = self._tmem_tile(tmem.view("dq", read=True, write=True), me, N)
        g = gate_tile[me.tid, 0]
        split = is_steep(gate_tile[0, 2])
        factor = cute.math.exp2(g, fastmath=True)
        if split:
            factor = cute.math.exp2(cute.arch.fmin(g * Float32(1.0 / 3.0), 126.0), fastmath=True)
        dot0, dot1 = Float32(0.0), Float32(0.0)
        for col in cutlass.range_constexpr(0, 128, 32):
            strip = cute.local_tile(dq, (32, 32), (col // 32, 0))
            raw = load_tmem(strip)
            q = self.read_row(query_tile, me.tid, col, 32)
            out = []
            for i in cutlass.range_constexpr(0, 32, 2):
                lo, hi = fmul2(raw[i], raw[i + 1], factor, factor)
                if split:
                    lo, hi = fmul2(lo, hi, factor, factor)
                    lo, hi = fmul2(lo, hi, factor, factor)
                dot0, dot1 = ffma2(lo, hi, q[i], q[i + 1], dot0, dot1)
                if cutlass.const_expr(self.io is cutlass.Float16):
                    lo, hi = fmul2(lo, hi, down, down)
                out += [lo, hi]
            store_tmem(strip, out)
        cute.arch.fence_view_async_tmem_load()
        dot = dot0 + dot1
        if cutlass.const_expr(self.io is cutlass.BFloat16):  # noqa: SIM102
            # Any non-finite MMA6 entry poisons this row dot, even where Q is zero. Only
            # replay the affected warps; original GMEM inputs outlive both MMA operand rings.
            if cute.arch.vote_any_sync(not (cute.math.absf(dot) <= MAX_FINITE)):
                dot = self._wide_query_inter(query_tile, p, it, c, g, dq, me)
        return dot

    @cute.jit
    def _wide_query_inter(self, query_tile, p, it, c, g, dq, me):
        start, valid = it.chunk_rows(c, TRAIN_B_T)
        ck = chunk_row(it.batch_start, it.batch, c, TRAIN_B_T)
        factor = self._wide_factor(g)
        dot = Float64(0.0)
        for n in cutlass.range(N, unroll=1):
            value = Float64(0.0)
            if me.tid < valid:
                for j in cutlass.range(P, unroll=1):
                    o = Float32(p.raw_o[start + me.tid, it.head, j])
                    s = Float32(p.checkpoints[ck, it.head, j, n])
                    value += Float64(o) * Float64(s)
            # The BF16 protocol does not down-scale dR; MMA7 expects the weighted FP32 dQ.
            store_tmem(cute.local_tile(dq, (1, 32), (n, 0)), [Float32(value * factor)])
            offset = ((n // BOX) * TRAIN_B_T + me.tid) * BOX + swizzle_xor_128b(me.tid, n % BOX)
            dot += value * Float64(Float32(query_tile[offset]))
        return Float32(dot * factor)

    @cute.jit
    def _stream_factors(self, mscale, gate_tile, me):
        center = gate_tile[TRAIN_B_T - 1, 0] * Float32(0.5)
        delta = gate_tile[me.tid, 0] - center
        third = Float32(1 / 3) if gate_tile[0, 2] > 126.0 else Float32(1.0)
        mscale[me.tid] = cute.math.exp2(delta * third, fastmath=True)
        self.cg0_sync.sync(aligned=True)
        # Only used for ordinary rows. Finish E from this column factor and the shared
        # query factor where it is consumed, not in 128 registers across the R barrier.
        return cute.math.exp2(-delta, fastmath=True)

    @cute.jit
    def _stream_values(self, raw, q, key, col, me, valid, enabled):
        n = len(raw)
        values = [Float32(0.0)] * n
        if (me.warp * 32 < col + n) & (col < valid) & enabled:
            for i in cutlass.range_constexpr(0, n, 2):
                f0, f1 = fmul2(q[col + i], q[col + i + 1], key, key)
                values[i], values[i + 1] = fmul2(raw[i], raw[i + 1], f0, f1)
            if (me.warp * 32 + 31 > col) | (col + n > valid):
                for i in cutlass.range_constexpr(n):
                    values[i] = values[i] if (me.tid <= col + i) & (col + i < valid) else Float32(0.0)
        return values

    @cute.jit
    def _stream_dr_pass(
        self,
        dr_tile,
        mscale,
        tmem,
        gate_tile,
        key,
        shift,
        beta,
        down,
        me,
        valid,
        fast: cutlass.Constexpr[bool],
        peak_needed: cutlass.Constexpr[bool],
        scaled: cutlass.Constexpr[bool],
    ):
        src = self._tmem_tile(tmem.view("score", read=True), me, TRAIN_B_T)
        dst = dr_tile.iterator.toint()
        stepped = key * beta
        peak = Float32(0.0)
        for block in cutlass.range(TRAIN_B_T // 16, unroll=1):
            col = block * 16
            raw = load_tmem(cute.local_tile(src, (16, 32), (block, 0)))
            if cutlass.const_expr(fast):
                vals = self._stream_values(raw, mscale, stepped, col, me, valid, beta != 0.0)
            else:
                vals = self._score_values(mscale, raw, gate_tile, col, me.tid, valid, shift, beta)
            if cutlass.const_expr(peak_needed):
                for value in vals:
                    peak = cute.arch.fmax(peak, cute.math.absf(value))
            base = dst + ((col // BOX) * TRAIN_B_T + me.tid) * BOX * 2
            for off in cutlass.range_constexpr(0, 16, 8):
                packed = []
                for i in cutlass.range_constexpr(off, off + 8, 2):
                    lo, hi = vals[i], vals[i + 1]
                    if cutlass.const_expr(scaled):
                        lo, hi = fmul2(lo, hi, down, down)
                    packed.append(fp32_to_fp16(lo, hi, dtype=self.io))
                st_shared_v4(base + 2 * swizzle_xor_128b(me.tid, (col + off) % BOX), packed)
        return peak

    @cute.jit
    def _group_max(self, peak, scratch, barrier, me):
        peak = cute.arch.warp_redux_sync(peak, "fmax")
        if me.lane == 0:
            scratch[me.warp] = peak
        barrier.sync(aligned=True)
        return cute.arch.fmax(
            cute.arch.fmax(scratch[0], scratch[1]),
            cute.arch.fmax(scratch[2], scratch[3]),
        )

    @cute.jit
    def _warp_vote_count(self, scratch, vote, me):
        if me.lane == 0:
            scratch[me.warp] = Float32(vote)
        self.cg0_sync.sync(aligned=True)
        return scratch[0] + scratch[1] + scratch[2] + scratch[3]

    @cute.jit
    def _stream_dr(self, scratch, dr_tile, mscale, tmem, gate_tile, key, valid, me):
        beta = gate_tile[me.tid, 1]
        shift = log2_abs(beta) if beta != 0.0 else Float32(0.0)
        fast = cute.arch.vote_all_sync(gate_tile[0, 2] + cute.math.absf(shift) <= 125.0)
        fp16 = cutlass.const_expr(self.scale_dr)
        one, peak = Float32(1.0), Float32(0.0)
        if fast:
            peak = self._stream_dr_pass(
                dr_tile, mscale, tmem, gate_tile, key, shift, beta, one, me, valid, True, fp16, False
            )
        else:
            peak = self._stream_dr_pass(
                dr_tile, mscale, tmem, gate_tile, key, shift, beta, one, me, valid, False, fp16, False
            )
        down, up = one, one
        if cutlass.const_expr(fp16):
            maximum = self._group_max(peak, scratch, self.cg0_sync, me)
            down, up = fp16_tile_scale(maximum)
            # The common tile is already packed; only a large tile is traversed again.
            if down != 1.0:
                if fast:
                    self._stream_dr_pass(
                        dr_tile, mscale, tmem, gate_tile, key, shift, beta, down, me, valid, True, False, True
                    )
                else:
                    self._stream_dr_pass(
                        dr_tile, mscale, tmem, gate_tile, key, shift, beta, down, me, valid, False, False, True
                    )
        return down, up

    @cute.jit
    def _stream_m_unscaled(self, mscale, tmem, gate_tile, key, valid, me):
        # A packed strip occupies half its raw TMEM width. Read low to high so the
        # in-place write never clobbers a raw strip before its last read.
        src = self._tmem_tile(tmem.view("score", read=True), me, TRAIN_B_T)
        dst = self._tmem_tile(tmem.view("m", write=True), me, TRAIN_B_T // 2, Int32)
        ordinary = gate_tile[0, 2] <= 125.0
        for block in cutlass.range(TRAIN_B_T // 16, unroll=1):
            col = block * 16
            raw = load_tmem(cute.local_tile(src, (16, 32), (block, 0)))
            vals = [Float32(0.0)] * 16
            if ordinary:
                vals = self._stream_values(raw, mscale, key, col, me, valid, cutlass.Boolean(True))
            else:
                vals = self._score_values(mscale, raw, gate_tile, col, me.tid, valid, Float32(0.0), Float32(1.0))
            words = [fp32_to_fp16(vals[i], vals[i + 1], dtype=self.io) for i in range(0, 16, 2)]
            cute.arch.fence_view_async_tmem_load()
            store_tmem(cute.local_tile(dst, (8, 32), (block, 0)), words)

    @cute.jit
    def _pack_m_and_check_range(self, scratch, mscale, tmem, key, valid, me):
        src = self._tmem_tile(tmem.view("score", read=True), me, TRAIN_B_T)
        maximum = Float32(0.0)
        packed = []
        for col in cutlass.range_constexpr(0, TRAIN_B_T, 32):
            raw = load_tmem(cute.local_tile(src, (32, 32), (col // 32, 0)))
            vals = self._stream_values(raw, mscale, key, col, me, valid, cutlass.Boolean(True))
            for v in vals:
                maximum = cute.arch.fmax(maximum, cute.math.absf(v))
            for i in cutlass.range_constexpr(0, 32, 2):
                packed.append(fp32_to_fp16(vals[i], vals[i + 1], dtype=self.io))
        cute.arch.fence_view_async_tmem_load()
        rerange = (me.tid < valid) & ((maximum < Float32(2.0**-14)) | (maximum >= Float32(2.0**14)))
        rerange = cute.arch.vote_any_sync(rerange)
        return packed, self._warp_vote_count(scratch, rerange, me) != 0.0

    @cute.jit
    def _bf16_nominal_m(self, scratch, tmem, gate_tile, valid, me):
        # When the prefix is nonincreasing, |R[j,j]| <= max_i |M[j,i]| <= max_i |R[j,i]|.
        # Certify k=0 inside BF16's +/-40 log2 window, leaving a bit of rounding margin.
        src = self._tmem_tile(tmem.view("score", read=True), me, TRAIN_B_T)
        upper, diagonal = Float32(0.0), Float32(0.0)
        for block in cutlass.range(TRAIN_B_T // 32, unroll=1):
            raw = load_tmem(cute.local_tile(src, (32, 32), (block, 0)))
            for i in cutlass.range_constexpr(32):
                upper = cute.arch.fmax(upper, cute.math.absf(raw[i]))
            if block == me.warp:
                for i in cutlass.range_constexpr(32):
                    diagonal = cute.math.absf(raw[i]) if me.lane == i else diagonal
        prev = me.tid - 1 if me.tid > 0 else cutlass.Int32(0)
        bounded = (gate_tile[me.tid, 0] <= gate_tile[prev, 0]) & (diagonal >= 2.0**-39) & (upper < 2.0**39)
        warp_ok = cute.arch.vote_all_sync((me.tid >= valid) | bounded)
        return self._warp_vote_count(scratch, warp_ok, me) == 4.0

    @cute.jit
    def _stream_m(self, scratch, mscale, tmem, gate_tile, key, valid, me):
        if cutlass.const_expr(self.io is cutlass.BFloat16):
            if self._bf16_nominal_m(scratch, tmem, gate_tile, valid, me):
                self._stream_m_unscaled(mscale, tmem, gate_tile, key, valid, me)
                # Retire readers of the centered table before publishing the row exponents.
                self.cg0_sync.sync(aligned=True)
                mscale[me.tid] = Float32(0.0)
            else:
                self._scaled_m_tile(mscale, tmem, gate_tile, valid, me)
        else:
            self._stream_m_fp16(scratch, mscale, tmem, gate_tile, key, valid, me)

    @cute.jit
    def _stream_m_fp16(self, scratch, mscale, tmem, gate_tile, key, valid, me):
        rerange = cutlass.Boolean(True)
        packed = [cutlass.Int32(0)] * (TRAIN_B_T // 2)
        if gate_tile[0, 2] <= 125.0:
            packed, rerange = self._pack_m_and_check_range(scratch, mscale, tmem, key, valid, me)
        if rerange:
            self._scaled_m_tile(mscale, tmem, gate_tile, valid, me)
        else:
            dst = self._tmem_tile(tmem.view("m", write=True), me, TRAIN_B_T // 2, Int32)
            store_tmem(dst, packed)
            mscale[me.tid] = Float32(0.0)

    @cute.jit
    def _prepare_factors(self, gate_tile, me, prefix, valid):
        factors = [Float32(0.0)] * TRAIN_B_T
        for col in cutlass.range_constexpr(0, TRAIN_B_T, 32):
            needed = (32 * me.warp <= col) & (col < valid)
            if needed:
                if cutlass.const_expr(self.row_dot and self.store_bc):
                    # Gate payloads start at 16-byte boundaries with the tokens contiguous.
                    for i in cutlass.range_constexpr(0, 32, 4):
                        values = ld_shared_f32(gate_tile.iterator + gate_tile.layout((col + i, 0)), 4)
                        for j in cutlass.range_constexpr(0, 4, 2):
                            lo, hi = fadd2(values[j], values[j + 1], -prefix, -prefix)
                            factors[col + i + j] = cute.math.exp2(lo, fastmath=True)
                            factors[col + i + j + 1] = cute.math.exp2(hi, fastmath=True)
                else:
                    for i in cutlass.range_constexpr(32):
                        delta = gate_tile[col + i, 0] - prefix
                        factors[col + i] = cute.math.exp2(delta, fastmath=True)
        return factors

    @cute.jit
    def _simple_values(self, raw, factors, col, me, valid, beta, stepped: cutlass.Constexpr[bool]):
        # Only the diagonal and ragged strips need per-entry selects. Select the final
        # product, not its factor: zero times a masked infinite score is NaN.
        live = (32 * me.warp <= col) & (col < valid)
        if cutlass.const_expr(stepped):
            live = live & (beta != 0.0)
        values = [Float32(0.0)] * len(raw)
        if live:
            for i in cutlass.range_constexpr(0, len(raw), 2):
                lo, hi = factors[i], factors[i + 1]
                if cutlass.const_expr(stepped):
                    lo, hi = fmul2(lo, hi, beta, beta)
                values[i], values[i + 1] = fmul2(raw[i], raw[i + 1], lo, hi)
            if (32 * me.warp == col) | (col + len(raw) > valid):
                for i in cutlass.range_constexpr(len(raw)):
                    values[i] = values[i] if (me.tid <= col + i) & (col + i < valid) else Float32(0.0)
        return values

    @cute.jit
    def _score_words(
        self,
        raw,
        factors,
        col: cutlass.Constexpr[int],
        me,
        valid,
        beta,
        stepped: cutlass.Constexpr[bool],
    ):
        vals = self._simple_values(raw, factors, col, me, valid, beta, stepped)
        return [fp32_to_fp16(vals[i], vals[i + 1], dtype=self.io) for i in range(0, 32, 2)]

    @cute.jit
    def _read_z(self, tmem, factors, beta, valid, me):
        score = self._tmem_tile(tmem.view("score", read=True), me, TRAIN_B_T)
        first = self._load_score_half(cute.local_tile(score, (TRAIN_B_T // 2, 32), (0, 0)))
        packed = []
        for col in cutlass.range_constexpr(0, TRAIN_B_T // 2, 32):
            packed += self._score_words(first[col : col + 32], factors[col : col + 32], col, me, valid, beta, True)
        return packed, self._load_score_half(cute.local_tile(score, (TRAIN_B_T // 2, 32), (1, 0)))

    @cute.jit
    def _store_z(self, dr_tile, packed, second, factors, beta, valid, me):
        self._store_dr_words(dr_tile, me.tid, 0, packed)
        for col in cutlass.range_constexpr(TRAIN_B_T // 2, TRAIN_B_T, 32):
            off = col - TRAIN_B_T // 2
            words = self._score_words(second[off : off + 32], factors[col : col + 32], col, me, valid, beta, True)
            self._store_dr_words(dr_tile, me.tid, col, words)

    @cute.jit
    def _direct_dr(self, dr_tile, tmem, factors, beta, valid, me):
        score = self._tmem_tile(tmem.view("score", read=True), me, TRAIN_B_T)
        for col in cutlass.range_constexpr(0, TRAIN_B_T, 32):
            raw = load_tmem(cute.local_tile(score, (32, 32), (col // 32, 0)))
            values = self._simple_values(raw, factors[col : col + 32], col, me, valid, beta, True)
            words = [fp32_to_fp16(values[i], values[i + 1], dtype=self.io) for i in range(0, 32, 2)]
            self._store_dr_words(dr_tile, me.tid, col, words)

    @cute.jit
    def _direct_m(self, tmem, factors, valid, me):
        score = self._tmem_tile(tmem.view("score", read=True), me, TRAIN_B_T)
        dst = self._tmem_tile(tmem.view("m", write=True), me, TRAIN_B_T // 2, Int32)
        for col in cutlass.range_constexpr(0, TRAIN_B_T, 32):
            raw = load_tmem(cute.local_tile(score, (32, 32), (col // 32, 0)))
            values = self._simple_values(raw, factors[col : col + 32], col, me, valid, Float32(1.0), False)
            words = [fp32_to_fp16(values[i], values[i + 1], dtype=self.io) for i in range(0, 32, 2)]
            cute.arch.fence_view_async_tmem_load()
            store_tmem(cute.local_tile(dst, (16, 32), (col // 32, 0)), words)

    @cute.jit
    def _direct_query_inter(self, query_tile, p, it, c, tmem, gate_tile, down, me):
        if cutlass.const_expr(self.range_safe):
            return self._range_dq_inter(query_tile, p, it, c, tmem, gate_tile, down, me)
        dq = self._tmem_tile(tmem.view("dq", read=True, write=True), me, N)
        gamma = cute.math.exp2(gate_tile[me.tid, 0], fastmath=True)
        lo, hi = Float32(0.0), Float32(0.0)
        for col in cutlass.range_constexpr(0, N, 32):
            strip = cute.local_tile(dq, (32, 32), (col // 32, 0))
            raw = load_tmem(strip)
            query = self.read_row(query_tile, me.tid, col, 32)
            for i in cutlass.range_constexpr(0, 32, 2):
                raw[i], raw[i + 1] = fmul2(raw[i], raw[i + 1], gamma, gamma)
                lo, hi = ffma2(raw[i], raw[i + 1], query[i], query[i + 1], lo, hi)
            store_tmem(strip, raw)
        cute.arch.fence_view_async_tmem_load()
        return lo + hi

    @cute.jit
    def _normalize_query_inter(self, tmem, down, me):
        # O' already carries the decay. Normalize the inter term before MMA7 adds scaled dR K.
        if cutlass.const_expr(self.scale_dr):
            dq = self._tmem_tile(tmem.view("dq", read=True, write=True), me, N)
            for col in cutlass.range_constexpr(0, N, 32):
                strip = cute.local_tile(dq, (32, 32), (col // 32, 0))
                raw = load_tmem(strip)
                for i in cutlass.range_constexpr(0, 32, 2):
                    raw[i], raw[i + 1] = fmul2(raw[i], raw[i + 1], down, down)
                store_tmem(strip, raw)

    # ---- dC / dB drains (CG0 and CG2) ----

    @cute.jit
    def _partial_panel(
        self,
        rt,
        out,
        start,
        head,
        col: cutlass.Constexpr[int],
        values,
        me,
        barrier,
    ):
        # A panel is 128 bytes per row in either dtype. DR (retired by MMA8)
        # holds two panels, while the dB allocation holds one on the full path.
        tile = out.view(write=True)
        base = tile.iterator.toint()
        panels = cute.size(tile) // (TRAIN_B_T * BOX)
        width = 1024 // self.bc_dtype.width
        panel = (col // width) % panels
        if cutlass.const_expr(self.bc_dtype is self.io):
            self.write_row(tile, me.tid, col % (panels * width), values)
        else:
            ptr = cute.make_ptr(Float32, base, cute.AddressSpace.smem, assumed_align=1024)
            row = ptr + (panel * TRAIN_B_T + me.tid) * 32
            for i in cutlass.range_constexpr(0, 32, 4):
                st_shared_f32(row + swizzle_xor_128b(me.tid, i, 4), values[i : i + 4])
        if cutlass.const_expr((col + 32) % (panels * width) == 0):
            fence_async_shared()
            barrier.sync(aligned=True)
            if me.warp == 0:
                out.access(read=True, by="tma")
                box = swizzled_box(self.bc_dtype, TRAIN_B_T, width)
                for k in cutlass.range_constexpr(panels):
                    source = smem_box(self.bc_dtype, base + k * TRAIN_B_T * 128, box)
                    source = cute.make_tensor(cute.recast_ptr(source.iterator, box.inner, self.bc_dtype), box.outer)
                    # Only full chunks reach this drain, so no per-segment descriptor is needed.
                    ragged_store(rt, source, (start, TRAIN_B_T), (col // width - (panels - 1) + k, head), None)
                bulk_commit_group()
                bulk_wait_group(0, read=False)
            barrier.sync(aligned=True)

    @cute.jit
    def _partial_tail(self, out, token, head, col: cutlass.Constexpr[int], values):
        if cutlass.const_expr(self.bc_dtype is self.io):
            ptr = out.iterator + out.layout((token, head, col))
            for i in cutlass.range_constexpr(0, 32, 8):
                words = [fp32_to_fp16(values[i + j], values[i + j + 1], dtype=self.io) for j in range(0, 8, 2)]
                st_global_v((ptr + i).toint(), words, Int32)
        else:
            self.store_global_row(out, token, head, col, values)

    @cute.jit
    def _unscale_bc_strip(self, values, up, operand, col: cutlass.Constexpr[int], me, lo, hi):
        if cutlass.const_expr(self.scale_dr):
            for i in cutlass.range_constexpr(0, 32, 2):
                values[i], values[i + 1] = fmul2(values[i], values[i + 1], up, up)
        if cutlass.const_expr(self.row_dot):
            row = self.read_row(operand, me.tid, col, 32)
            for i in cutlass.range_constexpr(0, 32, 2):
                lo, hi = ffma2(row[i], row[i + 1], values[i], values[i + 1], lo, hi)
        return values, lo, hi

    @cute.jit
    def _drain_query(self, p, tmem, up, token, head, write, full, dqh, out, query_tile, me, u_stage):
        # CG0 prefetches dQ strips only for whole-tile stores; other paths fence on
        # the final strip. CG2 below prefetches and fences on every strip.
        dq = self._tmem_tile(tmem.view("dq", read=True), me, N)
        lo, hi = Float32(0.0), Float32(0.0)
        if cutlass.const_expr(self.row_dot and self.store_bc):
            following = load_tmem(cute.local_tile(dq, (32, 32), (0, 0)))
        for col in cutlass.range_constexpr(0, N, 32):
            if cutlass.const_expr(self.row_dot and self.store_bc):
                values = following
                if cutlass.const_expr(col + 32 < N):
                    following = load_tmem(cute.local_tile(dq, (32, 32), (col // 32 + 1, 0)))
            else:
                values = load_tmem(cute.local_tile(dq, (32, 32), (col // 32, 0)))
            if cutlass.const_expr(col + 32 == N):
                if cutlass.const_expr(self.row_dot):
                    u_stage.release()
                dqh.release()
            values, lo, hi = self._unscale_bc_strip(values, up, query_tile, col, me, lo, hi)
            if cutlass.const_expr(self.store_bc):
                self.write_row(out.view(write=True), me.tid, col, values)
            elif full:
                self._partial_panel(p.dq, out, token - me.tid, head, col, values, me, self.cg0_sync)
            elif write:
                self._partial_tail(p.dc, token, head, col, values)
        if cutlass.const_expr(self.row_dot):  # noqa: SIM102
            if write:
                p.dg[token, head] = lo + hi

    @cute.jit
    def _drain_key(self, p, it, c, dkh, out, key_tile, up, tmem, me):
        dk = self._tmem_tile(tmem.view("dk", read=True), me, N)
        start, valid = it.chunk_rows(c, TRAIN_B_T)
        write = (c < it.write_end) & (me.tid < valid)
        lo, hi = Float32(0.0), Float32(0.0)
        raw = load_tmem(cute.local_tile(dk, (32, 32), (0, 0)))
        for col in cutlass.range_constexpr(0, N, 32):
            if cutlass.const_expr(col + 32 < N):
                following = load_tmem(cute.local_tile(dk, (32, 32), (col // 32 + 1, 0)))
            if cutlass.const_expr(col + 32 == N):
                dkh.release()
            else:
                cute.arch.fence_view_async_tmem_load()
            raw, lo, hi = self._unscale_bc_strip(raw, up, key_tile, col, me, lo, hi)
            if cutlass.const_expr(self.store_bc):
                self.write_row(out.view(write=True), me.tid, col, raw)
            elif (valid == TRAIN_B_T) & (c < it.write_end):
                self._partial_panel(p.dk, out, start, it.head, col, raw, me, self.cg2_sync)
            elif write:
                self._partial_tail(p.db, start + me.tid, it.head, col, raw)
            if cutlass.const_expr(col + 32 < N):
                raw = following
        if cutlass.const_expr(self.row_dot):  # noqa: SIM102
            if write:
                p.w[start + me.tid, it.head] = lo + hi

    @role(warps=range(4), regs=232)
    @cute.jit
    def cg0(
        self,
        p,
        *,
        q: Consumer,
        gate: Consumer,
        dq_out: Producer,
        scores: Consumer,
        m_weight: Producer,
        ticket: Consumer,
        work: WorkCursor,
        tmem: Tmem,
        me: Local,
        dr: Producer,
        dr_scale: Producer,
        m_scale: Producer,
        dq_inter: Consumer,
        dqk: Consumer,
    ):
        return self._score_group(
            p, q, gate, dq_out, scores, m_weight, ticket, work, tmem, me, dr, dr_scale, m_scale, dq_inter, dqk, None
        )

    @cute.jit
    def _score_group(
        self, p, q, gate, dq_out, scores, m_weight, ticket, work, tmem, me, dr, dr_scale, m_scale, dq_inter, dqk, udq
    ):
        while work.valid:
            row, _, _ = work.item
            total = p.count[0]
            while row < total:
                it = decode_item(p.items, row)
                for rev in cutlass.range(it.backward_chunks, unroll=1):
                    c = it.compute_end - 1 - rev
                    with self.trace_region("cg0.chunk", payload=c):
                        start, valid = it.chunk_rows(c, TRAIN_B_T)
                        token, write = start + me.tid, (c < it.write_end) & (me.tid < valid)
                        gh = gate.wait()
                        gate_tile = gh.view(read=True)
                        buffer_z = cutlass.const_expr(self.row_dot and not self.range_safe and not self.store_bc)
                        if cutlass.const_expr(buffer_z):
                            beta = gate_tile[me.tid, 1]
                            factors = self._prepare_factors(gate_tile, me, gate_tile[me.tid, 0], valid)
                        zh = scores.wait()
                        if cutlass.const_expr(buffer_z):
                            # Retire Z before waiting on the previous FP32 dC store: MMA4 reuses it.
                            packed, second = self._read_z(tmem, factors, beta, valid, me)
                            zh.release()
                        # The previous dQ store must have drained before this same tile becomes dR.
                        out = dq_out.acquire(0)
                        drh = dr.acquire(0)
                        dr_tile = drh.view("DR", write=True)
                        if cutlass.const_expr(self.range_safe):
                            sc = m_scale.acquire(0)
                            mscale = sc.view("Mscale", read=True, write=True)
                            scratch = sc.view("Max0", read=True, write=True)
                            key = self._stream_factors(mscale, gate_tile, me)
                            down, up = self._stream_dr(scratch, dr_tile, mscale, tmem, gate_tile, key, valid, me)
                        elif cutlass.const_expr(buffer_z):
                            down, up = Float32(1.0), Float32(1.0)
                            self._store_z(dr_tile, packed, second, factors, beta, valid, me)
                        else:
                            down, up = Float32(1.0), Float32(1.0)
                            factors = self._prepare_factors(gate_tile, me, gate_tile[me.tid, 0], valid)
                            self._direct_dr(dr_tile, tmem, factors, gate_tile[me.tid, 1], valid, me)
                        if cutlass.const_expr(not buffer_z):
                            zh.release()
                        if cutlass.const_expr(self.scale_dr):
                            with dr_scale.produce(0) as scale_h:
                                if me.tid == 0:
                                    scales = scale_h.view(write=True)
                                    scales[0], scales[1] = down, up
                        if cutlass.const_expr(not self.scale_dq):
                            drh.commit()

                        rh = scores.wait()
                        mh = m_weight.acquire(0)
                        if cutlass.const_expr(self.range_safe):
                            self._stream_m(scratch, mscale, tmem, gate_tile, key, valid, me)
                        else:
                            self._direct_m(tmem, factors, valid, me)
                        mh.commit()
                        if cutlass.const_expr(self.range_safe):
                            sc.commit()
                        rh.release()

                        u_stage = udq.wait(0) if cutlass.const_expr(self.row_dot) else None
                        qh = q.wait()
                        query_tile = qh.view(read=True)
                        if cutlass.const_expr(self.scale_dq):
                            inter = dq_inter.wait(0)
                            if cutlass.const_expr(self.row_dot):
                                if down != 1.0:
                                    self._normalize_query_inter(tmem, down, me)
                            else:
                                dot = self._direct_query_inter(query_tile, p, it, c, tmem, gate_tile, down, me)
                            inter.release()
                            drh.commit()
                        if cutlass.const_expr(not self.row_dot):
                            qh.release()
                        gh.release()
                        if cutlass.const_expr(not self.row_dot):  # noqa: SIM102
                            if write:
                                p.dg[token, it.head] = dot
                        # MMA publishes the final dQ only after both MMA7 and MMA8 have read dR.
                        dqh = dqk.wait(0)
                        self._drain_query(
                            p,
                            tmem,
                            up,
                            token,
                            it.head,
                            write,
                            (c < it.write_end) & (valid == TRAIN_B_T),
                            dqh,
                            out,
                            query_tile,
                            me,
                            u_stage,
                        )
                        if cutlass.const_expr(self.row_dot):
                            qh.release()
                        out.commit()
                row, ticket = self.next_row(ticket)
            work.advance()
        if cutlass.const_expr(self.row_dot):
            return q, gate, dq_out, scores, m_weight, ticket, work, dr, dr_scale, m_scale, dq_inter, dqk, udq
        return q, gate, dq_out, scores, m_weight, ticket, work, dr, dr_scale, m_scale, dq_inter, dqk

    # ---- Value group (CG1): weighted operands, dX and gate tapes ----

    @cute.jit
    def _cg1_weight(self, exponent, step, steep):
        """Signed step * 2**exponent, as (first, rest, rest) to apply to data in order."""
        first, rest, _ = write_factors(step, exponent)
        if steep and step != 0.0:
            third = (exponent + log2_abs(step)) * Float32(1.0 / 3.0)
            rest = cute.math.exp2(cute.arch.fmin(third, Float32(126.0)), fastmath=True)
            first = cute.math.copysign(rest, step)
        return first, rest

    @cute.jit
    def _cg1_scale(self, values, weight):
        first, rest = weight
        scaled = []
        for i in cutlass.range_constexpr(0, len(values), 2):
            scaled += list(fmul2(values[i], values[i + 1], first, first))
        if rest != 1.0:
            for i in cutlass.range_constexpr(0, len(values), 2):
                lo, hi = fmul2(scaled[i], scaled[i + 1], rest, rest)
                scaled[i], scaled[i + 1] = fmul2(lo, hi, rest, rest)
        return scaled

    @cute.jit
    def _cg1_dot(self, acc, lhs, rhs):
        lo, hi = acc
        for i in cutlass.range_constexpr(0, len(lhs), 2):
            lo, hi = ffma2(lhs[i], lhs[i + 1], rhs[i], rhs[i + 1], lo, hi)
        return lo, hi

    @cute.jit
    def _direct_weight(self, exponent, step, steep):
        if cutlass.const_expr(self.range_safe):
            return self._cg1_weight(exponent, step, steep)
        first = step * cute.math.exp2(exponent, fastmath=True) if step != 0.0 else Float32(0.0)
        return first, Float32(1.0)

    @cute.jit
    def _direct_prime(self, raw_o, prime_o, me, g, steep):
        weight = self._direct_weight(g, Float32(1.0), steep)
        for col in cutlass.range_constexpr(0, P, 8):
            raw = self.read_row(raw_o, me.tid, col, 8)
            self.write_row(prime_o, me.tid, col, self._cg1_scale(raw, weight))

    @cute.jit
    def _row_dot_u(self, x_tile, tmem, me, weight):
        """Publish preweighted X for MMA2; X stays leased through MMA3's exit-state dot."""
        u = self._tmem_tile(tmem.view("u", write=True), me, P // 2, Int32)
        for col in cutlass.range_constexpr(0, P, 32):
            raw = self.read_row(x_tile, me.tid, col, 32)
            vals = self._cg1_scale(raw, weight)
            packed = [fp32_to_fp16(vals[i], vals[i + 1], dtype=self.io) for i in range(0, 32, 2)]
            store_tmem(cute.local_tile(u, (16, 32), (col // 32, 0)), packed)

    @cute.jit
    def _wide_factor(self, exponent):
        # A 128-term dot of finite FP32 operands spans at most [-298, 263] in log2.
        # Beyond +/-768 the FP32 result is already decided; keep the multiplier finite
        # so both zero dots and subnormal operand products can participate.
        bounded = cute.math.min(exponent, Float32(768.0), propagate_nan=True)
        return cute.math.exp2(Float64(cute.math.max(bounded, Float32(-768.0), propagate_nan=True)))

    @cute.jit
    def _wide_write_dot(self, x_tile, dv, me, exponent):
        db = Float64(0.0)
        base = x_tile.iterator.toint() + me.tid * P * 2
        for block in cutlass.range(P // 16, unroll=1):
            col = block * 16
            raw = load_tmem(cute.local_tile(dv, (16, 32), (block, 0)))
            for off in cutlass.range_constexpr(0, 16, 8):
                words = lds_v4(base + 2 * swizzle_xor_128b(me.tid, col + off))
                for i in cutlass.range_constexpr(4):
                    lo, hi = f16x2_to_f32(words[i], dtype=self.io)
                    db += Float64(lo) * Float64(raw[off + 2 * i])
                    db += Float64(hi) * Float64(raw[off + 2 * i + 1])
        return Float32(db * self._wide_factor(exponent))

    @cute.jit
    def _direct_inter(self, x_tile, tmem, me, exponent, state_scale, decay, stepped):
        dv = self._tmem_tile(tmem.view("dv", read=True), me, P)
        zero = opaque_f32_zero()
        db, w = (zero, zero), (zero, zero)
        inter = []
        for col in cutlass.range_constexpr(0, P, 16):
            raw = load_tmem(cute.local_tile(dv, (16, 32), (col // 16, 0)))
            x = self.read_row(x_tile, me.tid, col, 16)
            if cutlass.const_expr(not self.row_dot):
                db = self._cg1_dot(db, x, self._cg1_scale(raw, decay))
            dx = self._cg1_scale(raw, stepped)
            w = self._cg1_dot(w, x, dx)
            inter += dx
        if cutlass.const_expr(self.range_safe and not self.row_dot):
            write_dot = db[0] + db[1]
            # A normalized dS needs its scale *after* the dot. Also recover ordinary
            # tiles whose suffix decay takes the provisional FP32 dot out of range.
            magnitude = cute.math.absf(write_dot)
            wide = (state_scale != 0.0) | (not (magnitude <= MAX_FINITE))
            wide = wide | ((exponent < 0.0) & (magnitude < Float32(2.0**-126)))
            if cute.arch.vote_any_sync(wide):
                restored = self._wide_write_dot(x_tile, dv, me, exponent)
                write_dot = restored if wide else write_dot
            cute.arch.fence_view_async_tmem_load()
        else:
            cute.arch.fence_view_async_tmem_load()
            write_dot = db[0] + db[1]
        return inter, write_dot, w[0] + w[1]

    @cute.jit
    def _direct_dk(self, tmem, me, stepped):
        dk = self._tmem_tile(tmem.view("dk", read=True, write=True), me, N)
        for col in cutlass.range_constexpr(0, N, 16):
            strip = cute.local_tile(dk, (16, 32), (col // 16, 0))
            raw = load_tmem(strip)
            store_tmem(strip, self._cg1_scale(raw, stepped))

    @cute.jit
    def _direct_intra(self, tmem, me, o_tile, x_tile, dx_tile, beta, inter, d, vh, m):
        dv = self._tmem_tile(tmem.view("dv", read=True), me, P)
        if cutlass.const_expr(self.range_safe):
            # The row exponent fits [-126, 126]; beta * 2**m may not.
            stepped = self._cg1_weight(m, beta, False)
        else:
            stepped = (beta, Float32(1.0))
        zero = opaque_f32_zero()
        db = (zero, zero)
        if cutlass.const_expr(self.range_safe and not self.row_dot):
            restored = zero
            # Mscale is zero for ordinary rows. Only normalized rows require the
            # FP64 dot, before releasing these TMEM columns to MMA3.
            if cute.arch.vote_any_sync(m != 0.0):
                restored = self._wide_write_dot(x_tile, dv, me, m)
        for col in cutlass.range_constexpr(0, P, 16):
            raw = load_tmem(cute.local_tile(dv, (16, 32), (col // 16, 0)))
            if cutlass.const_expr(col + 16 == P):
                vh.release()
            if cutlass.const_expr(not self.row_dot):
                x = self.read_row(x_tile, me.tid, col, 16)
                db = self._cg1_dot(db, x, raw)
            dx = self._cg1_scale(raw, stepped)
            if cutlass.const_expr(self.has_d):
                do = self.read_row(o_tile, me.tid, col, 16)
            for i in cutlass.range_constexpr(0, 16, 2):
                lo, hi = fadd2(dx[i], dx[i + 1], inter[col + i], inter[col + i + 1])
                if cutlass.const_expr(self.has_d):
                    # Each warp holds D in two registers per lane for this entire work item.
                    if cutlass.const_expr(self.scalar_d):
                        d0, d1 = d[0], d[0]
                    else:
                        d0 = shfl_idx(d[col // 32], (col + i) % 32)
                        d1 = shfl_idx(d[col // 32], (col + i + 1) % 32)
                    lo, hi = ffma2(d0, d1, do[i], do[i + 1], lo, hi)
                dx[i], dx[i + 1] = lo, hi
            self.write_row(dx_tile, me.tid, col, dx)
        write_dot = db[0] + db[1]
        if cutlass.const_expr(self.range_safe and not self.row_dot):
            write_dot = restored if m != 0.0 else write_dot
        return write_dot

    @role(warps=range(4, 8), regs=120)
    @cute.jit
    def cg1(
        self,
        p,
        *,
        x: Consumer,
        o: Consumer,
        gate: Consumer,
        prime: Producer,
        dx_out: Producer,
        ticket: Consumer,
        work: WorkCursor,
        tmem: Tmem,
        me: Local,
        state_scale: Consumer,
        dr_scale: Consumer,
        m_scale: Consumer,
        dv: Consumer,
    ):
        return self._value_group(
            p, x, o, gate, prime, dx_out, ticket, work, tmem, me, state_scale, dr_scale, m_scale, dv, None
        )

    @cute.jit
    def _value_group(
        self, p, x, o, gate, prime, dx_out, ticket, work, tmem, me, state_scale, dr_scale, m_scale, dv, udq
    ):
        while work.valid:
            row, _, _ = work.item
            total = p.count[0]
            while row < total:
                it = decode_item(p.items, row)
                if cutlass.const_expr(self.scalar_d):
                    d = (p.d_skip[it.head],)
                elif cutlass.const_expr(self.has_d):
                    d = (p.d_skip[it.head, me.lane], p.d_skip[it.head, me.lane + 32])
                else:
                    d = (Float32(0.0), Float32(0.0))
                for rev in cutlass.range(it.backward_chunks, unroll=1):
                    c = it.compute_end - 1 - rev
                    with self.trace_region("cg1.chunk", payload=c):
                        have_ds = cutlass.Boolean(True) if cutlass.const_expr(self.has_seed) else rev > 0
                        gh = gate.wait()
                        gate_tile = gh.view(read=True)
                        g, beta = gate_tile[me.tid, 0], gate_tile[me.tid, 1]
                        if cutlass.const_expr(self.range_safe):
                            steep = is_steep(gate_tile[me.tid, 2])
                        else:
                            steep = cutlass.Boolean(False)
                        xh = x.wait()
                        x_tile = xh.view(read=True)
                        if cutlass.const_expr(self.row_dot):
                            with udq.produce(0):
                                if have_ds:
                                    exponent = gate_tile[TRAIN_B_T - 1, 0] - g
                                    weight = self._direct_weight(exponent, beta, steep)
                                    self._row_dot_u(x_tile, tmem, me, weight)
                        oh = o.wait()
                        o_tile = oh.view(read=True)
                        if cutlass.const_expr(self.row_dot):
                            # The previous dX store must have drained before DX stages O′.
                            dh = dx_out.acquire(0)
                        with prime.produce(0) as uh:
                            self._direct_prime(o_tile, uh.view(write=True), me, g, steep)

                        vh = dv.wait(0)
                        zero = opaque_f32_zero()
                        inter, db_inter, w = [zero] * P, zero, zero
                        delta = gate_tile[TRAIN_B_T - 1, 0] - g
                        stepped = (zero, Float32(1.0))
                        state_exp = Float32(0.0)
                        if have_ds:
                            if cutlass.const_expr(self.range_safe):
                                with state_scale.consume(0) as ss:
                                    state_exp = ss.view("StateScale", read=True)[0]
                                delta += state_exp
                            decay = self._direct_weight(delta, Float32(1.0), steep)
                            stepped = self._direct_weight(delta, beta, steep)
                            inter, db_inter, w = self._direct_inter(x_tile, tmem, me, delta, state_exp, decay, stepped)
                        if cutlass.const_expr(self.row_dot):
                            xh.release()
                        if cutlass.const_expr(self.scale_dr):
                            with dr_scale.consume(0) as scale_h:
                                down = scale_h.view(read=True)[0]
                        if have_ds:
                            if cutlass.const_expr(self.row_dot):
                                # MMA2 consumed U' already: restore only the dS/dR tile scales.
                                if cutlass.const_expr(self.range_safe):
                                    k = state_exp
                                    if cutlass.const_expr(self.io is cutlass.Float16):
                                        k += log2_abs(down)
                                    if k != 0.0:
                                        self._direct_dk(tmem, me, self._direct_weight(k, Float32(1.0), False))
                            elif cutlass.const_expr(self.scale_dr):  # noqa: SIM102 (static, then dynamic)
                                if down != 1.0:
                                    stepped = self._cg1_weight(delta + log2_abs(down), beta, steep)
                            if cutlass.const_expr(not self.row_dot):
                                self._direct_dk(tmem, me, stepped)
                        vh.release()

                        intra = dv.wait(0)
                        m = Float32(0.0)
                        if cutlass.const_expr(self.range_safe):
                            with m_scale.consume(0) as sc:
                                m = sc.view("Mscale", read=True)[me.tid]
                        # MMA9's completion retires both earlier reads of O′ on the row-dot path.
                        if cutlass.const_expr(not self.row_dot):
                            dh = dx_out.acquire(0)
                        db_intra = self._direct_intra(
                            tmem, me, o_tile, x_tile, dh.view(write=True), beta, inter, d, intra, m
                        )
                        dh.commit()
                        if cutlass.const_expr(not self.row_dot):
                            xh.release()
                        oh.release()
                        gh.release()
                        start, valid = it.chunk_rows(c, TRAIN_B_T)
                        if (c < it.write_end) & (me.tid < valid):
                            if cutlass.const_expr(self.row_dot):
                                p.dbeta[start + me.tid, it.head] = w
                            else:
                                p.dbeta[start + me.tid, it.head] = db_inter + db_intra
                                p.w[start + me.tid, it.head] = w
                row, ticket = self.next_row(ticket)
            work.advance()
        if cutlass.const_expr(self.row_dot):
            return x, o, gate, prime, dx_out, ticket, work, state_scale, dr_scale, m_scale, dv, udq
        return x, o, gate, prime, dx_out, ticket, work, state_scale, dr_scale, m_scale, dv

    # ---- State group (CG2): reverse recurrence and boundary gradients ----

    @cute.jit
    def _seed_row(self, p, it, me):
        return [Float32(p.seed[it.batch, it.head, i, me.tid]) for i in range(P)]

    @cute.jit
    def _write_dstate(self, p, dst, head, me, values):
        for i in cutlass.range_constexpr(P):
            p.dstate0[dst, head, i, me.tid] = values[i]

    @cute.jit
    def _cg2_warp_sum(self, value):
        for offset in (16, 8, 4, 2, 1):
            value += shfl_bfly(value, offset)
        return value

    @cute.jit
    def _state_scale(self, ss, values, me):
        down, k = Float32(1.0), Float32(0.0)
        if cutlass.const_expr(self.range_safe):
            peak = Float32(0.0)
            for v in values:
                peak = cute.arch.fmax(peak, cute.math.absf(v))
            peak = self._group_max(peak, ss.view("Max2", read=True, write=True), self.cg2_sync, me)
            down, k = state_tile_scale(peak, 14 if cutlass.const_expr(self.io is cutlass.Float16) else 40)
        return down, k

    @cute.jit
    def _prepare_state(self, p, it, rev, gate_tile, tmem, dsh, ss, me):
        vals = [Float32(0.0)] * P
        if rev > 0:
            vals = load_tmem(self._tmem_tile(tmem.view("ds", read=True), me, P), columns=32)
            cute.arch.fence_view_async_tmem_load()
        elif cutlass.const_expr(self.has_seed):
            chunks = cute.ceil_div(it.batch_end - it.batch_start, TRAIN_B_T)
            if it.compute_end == chunks:
                vals = self._seed_row(p, it, me)
        down, k = self._state_scale(ss, vals, me)
        staged = vals[:]
        if cutlass.const_expr(self.range_safe):  # noqa: SIM102
            if k != 0.0:
                for i in cutlass.range_constexpr(0, P, 2):
                    staged[i], staged[i + 1] = fmul2(vals[i], vals[i + 1], down, down)
        self.write_row(dsh.view("DS", write=True), me.tid, 0, staged)
        if cutlass.const_expr(self.range_safe):  # noqa: SIM102
            if me.tid == 0:
                ss.view("StateScale", write=True)[0] = k
        last = gate_tile[TRAIN_B_T - 1, 0]
        if cutlass.const_expr(self.range_safe):
            decayed = scale_values(vals, carry_factors(last))
        else:
            gamma = cute.math.exp2(last, fastmath=True)
            decayed = []
            for i in cutlass.range_constexpr(0, P, 2):
                decayed += list(fmul2(vals[i], vals[i + 1], gamma, gamma))
        store_tmem(self._tmem_tile(tmem.view("ds", write=True), me, P), decayed, columns=32)
        return vals, decayed, last, k

    @cute.jit
    def _carry_dot(self, vals, decayed, last, k, state, me):
        panel, n = (me.tid // 64) * P * 64, me.tid % 64
        lo, hi = Float32(0.0), Float32(0.0)
        wide = cutlass.Boolean(False)
        if cutlass.const_expr(self.range_safe):
            # A moderate decay can push an already-small adjoint below FP32. Even a
            # zero in the rounded tile cannot certify a zero carry. k bounds its peak
            # (k == 0 for the ordinary +/-40 window).
            wide = (cute.math.absf(last) > 126.0) | (last + cute.arch.fmax(k, 40.0) >= 126.0)
            if (not wide) & (last < 0.0):
                smallest = Float32(float("inf"))
                for v in decayed:
                    smallest = cute.arch.fmin(smallest, cute.math.absf(v))
                wide = smallest < Float32(2.0**-126)
        if wide:
            big = Float64(0.0)
            for i in cutlass.range_constexpr(P):
                v = Float32(state[panel + i * 64 + swizzle_xor_128b(i, n)])
                big += Float64(vals[i]) * Float64(v)
            lo = Float32(big * self._wide_factor(last))
        else:
            for i in cutlass.range_constexpr(0, P, 2):
                v = Float32(state[panel + i * 64 + swizzle_xor_128b(i, n)])
                w = Float32(state[panel + (i + 1) * 64 + swizzle_xor_128b(i + 1, n)])
                lo, hi = ffma2(v, w, decayed[i], decayed[i + 1], lo, hi)
        return lo + hi

    @role(warps=range(8, 12), regs=128)
    @cute.jit
    def cg2(
        self,
        p,
        *,
        s: Consumer,
        gate: Consumer,
        dk_out: Producer,
        ticket: Consumer,
        work: WorkCursor,
        tmem: Tmem,
        me: Local,
        dstate: Producer,
        state_scale: Producer,
        dr_scale: Consumer,
        dqk: Consumer,
    ):
        return self._state_group(p, s, gate, dk_out, ticket, work, tmem, me, dstate, state_scale, dr_scale, dqk, None)

    @cute.jit
    def _state_group(self, p, s, gate, dk_out, ticket, work, tmem, me, dstate, state_scale, dr_scale, dqk, k):
        while work.valid:
            row, _, _ = work.item
            total = p.count[0]
            while row < total:
                it = decode_item(p.items, row)
                for rev in cutlass.range(it.backward_chunks, unroll=1):
                    c = it.compute_end - 1 - rev
                    with self.trace_region("cg2.chunk", payload=c):
                        gh = gate.wait()
                        sh = s.wait()
                        rowdot = Float32(0.0)
                        has_state = cutlass.Boolean(True) if cutlass.const_expr(self.has_seed) else rev > 0
                        if has_state:
                            if cutlass.const_expr(self.range_safe):
                                ss = state_scale.acquire(0)
                            else:
                                ss = None
                            with dstate.produce(0) as dsh:
                                vals, decayed, last, k_exp = self._prepare_state(
                                    p, it, rev, gh.view(read=True), tmem, dsh, ss, me
                                )
                            if cutlass.const_expr(self.range_safe):
                                ss.commit()
                            # MMA2/3 and MMA5 can issue while CG2 contracts the state with S.
                            rowdot = self._carry_dot(vals, decayed, last, k_exp, sh.view(read=True), me)
                        else:
                            # MMA5 still owns the accumulator on the first unseeded chunk;
                            # this epoch carries no incoming state or SMEM operands.
                            with dstate.produce(0):
                                pass
                        sh.release()
                        gh.release()
                        rowdot = self._cg2_warp_sum(rowdot)
                        # MMA8's completion covers MMA5's dS and retires the previous carry readers.
                        dkh = dqk.wait(0)
                        # Private to CG2: four warp sums; reuse is ordered because the next
                        # dqk.wait follows warp 0's dkh.release.
                        sums = self.buffer("Dot2")
                        if me.lane == 0:
                            sums[me.warp, 0] = rowdot
                        self.cg2_sync.sync(aligned=True)
                        if me.tid == 0 and c < it.write_end:
                            p.carry[exit_slot_row(it.batch_start, it.batch, c), it.head] = (sums[0, 0] + sums[1, 0]) + (
                                sums[2, 0] + sums[3, 0]
                            )
                        if cutlass.const_expr(self.write_dstate):
                            dst = p.items[row, DSTATE_DST]
                            if (c == 0) & (dst >= 0):
                                # Retire the final dS read before dstate's commit (tmem_load fence)
                                # lets MMA overwrite it with another item's first chunk.
                                vals = load_tmem(self._tmem_tile(tmem.view("ds", read=True), me, P))
                                cute.arch.fence_view_async_tmem_load()
                                self._write_dstate(p, dst, it.head, me, vals)
                        up = Float32(1.0)
                        if cutlass.const_expr(self.scale_dr):
                            with dr_scale.consume(0) as sc:
                                up = sc.view(read=True)[1]
                        if cutlass.const_expr(self.row_dot):
                            kh = k.wait()
                            key_tile = kh.view(read=True)
                        else:
                            key_tile = None
                        with dk_out.produce() as dh:
                            self._drain_key(p, it, c, dkh, dh, key_tile, up, tmem, me)
                        if cutlass.const_expr(self.row_dot):
                            kh.release()
                if cutlass.const_expr(self.write_dstate):
                    dst = p.items[row, DSTATE_DST]
                    if (dst >= 0) & (it.write_start == 0) & (it.backward_chunks == 0):
                        vals = [Float32(0.0)] * P
                        if cutlass.const_expr(self.has_seed):
                            vals = self._seed_row(p, it, me)
                        self._write_dstate(p, dst, it.head, me, vals)
                row, ticket = self.next_row(ticket)
            work.advance()
        if cutlass.const_expr(self.row_dot):
            return s, gate, dk_out, ticket, work, dstate, state_scale, dr_scale, dqk, k
        return s, gate, dk_out, ticket, work, dstate, state_scale, dr_scale, dqk

    @cute.kernel
    def kernel(self, operands, inputs, box, ck_box, ratio, units, bound):
        layouts = {name: cute.make_layout(shape) for name, shape in self.tiles.items()}
        layouts.update({name: cute.make_layout((size, 1)) for name, size in self.scratch.items()})
        layouts["Gate"] = cute.make_layout((TRAIN_B_T, 3 if self.range_safe else 2, 2))
        layouts["Ticket"] = cute.make_layout((1, 2))
        self.begin_roles(work=bound, layouts=layouts)
        self.run_roles(Params(*operands, *inputs, box, ck_box, ratio, units))

    @cute.jit
    def __call__(
        self,
        c,
        b,
        x,
        o,
        dt,
        a,
        items,
        count,
        counter,
        checkpoints,
        dc,
        db,
        dx,
        dbeta,
        w,
        dg,
        carry,
        beta,
        g,
        seed,
        dstate0,
        d_skip,
        slots,
        units: Int32,
        stream: cuda.CUstream,
    ):
        h = Int32(x.shape[1])
        box = swizzled_box(self.io, TRAIN_B_T, BOX)
        ck_box = swizzled_box(self.io, P, BOX)
        g2s = cpasync.CopyBulkTensorTileG2SOp(cute.nvgpu.tcgen05.CtaGroup.ONE)
        loads = make_ragged_tmas(g2s, (c, b, x, o), box, slots, h)
        stores = (
            *make_ragged_tmas(
                cpasync.CopyBulkTensorTileS2GOp(),
                (dc, db),
                swizzled_box(self.bc_dtype, TRAIN_B_T, 1024 // self.bc_dtype.width),
                slots,
                h,
                first_index=5,
            ),
            *make_ragged_tmas(cpasync.CopyBulkTensorTileS2GOp(), (dx,), box, slots, h, first_index=4),
        )
        ck = cute.make_tensor(checkpoints.iterator, cute.select(checkpoints.layout, mode=[2, 3, 1, 0]))
        ck_atom, ck_coord = cpasync.make_tiled_tma_atom(g2s, ck, ck_box, (P, BOX))
        recover_mma6 = self.range_safe and not self.row_dot and self.io is cutlass.BFloat16
        bound = self.work.bind((units, 1, 1))
        self.kernel.set_name_prefix(self.get_name())
        self.kernel(
            (*loads, *stores, ck_atom, ck_coord),
            (
                dt,
                a,
                items,
                count,
                counter,
                dc,
                db,
                dbeta,
                w,
                dg,
                carry,
                beta,
                g,
                o if cutlass.const_expr(recover_mma6) else None,
                checkpoints if cutlass.const_expr(recover_mma6) else None,
                seed,
                dstate0,
                d_skip,
            ),
            box,
            ck_box,
            h // Int32(b.shape[1]),
            units,
            bound,
        ).launch(**self.launch_config(bound), stream=stream)


class Mamba2RowDotBprop128(Mamba2Bprop128):
    """Recover decay gradients from the suffix of <C,dC> − <B,dB> and an exit-state dot.

    MMA2/6 contract narrowed U'/O' rather than X/O. CG1 releases X after the MMA3 exit dot.
    The exit-state dot is the inherited carry plus the sum of the inter-chunk write dots
    (in the dbeta argument). The row dots are saved in dg and w before narrowing dC/dB.
    """

    row_dot = True

    @role(warps=12, regs=32)
    @cute.jit
    def mma(
        self,
        p,
        *,
        x: Consumer,
        o: Consumer,
        k: Consumer,
        q: Consumer,
        s: Consumer,
        prime: Consumer,
        scores: Producer,
        m_weight: Consumer,
        ticket: Consumer,
        dstate: Consumer,
        dr: Consumer,
        dv: Producer,
        dq_inter: Producer,
        dqk: Producer,
        work: WorkCursor,
        tmem: Tmem,
        udq: Consumer,
    ):
        return self._mma_group(
            p, x, o, k, q, s, prime, scores, m_weight, ticket, dstate, dr, dv, dq_inter, dqk, work, tmem, udq
        )

    @role(warps=range(4), regs=232)
    @cute.jit
    def cg0(
        self,
        p,
        *,
        q: Consumer,
        gate: Consumer,
        dq_out: Producer,
        scores: Consumer,
        m_weight: Producer,
        ticket: Consumer,
        work: WorkCursor,
        tmem: Tmem,
        me: Local,
        dr: Producer,
        dr_scale: Producer,
        m_scale: Producer,
        dq_inter: Consumer,
        dqk: Consumer,
        udq: Consumer,
    ):
        return self._score_group(
            p, q, gate, dq_out, scores, m_weight, ticket, work, tmem, me, dr, dr_scale, m_scale, dq_inter, dqk, udq
        )

    @role(warps=range(4, 8), regs=120)
    @cute.jit
    def cg1(
        self,
        p,
        *,
        x: Consumer,
        o: Consumer,
        gate: Consumer,
        prime: Producer,
        dx_out: Producer,
        ticket: Consumer,
        work: WorkCursor,
        tmem: Tmem,
        me: Local,
        state_scale: Consumer,
        dr_scale: Consumer,
        m_scale: Consumer,
        dv: Consumer,
        udq: Producer,
    ):
        return self._value_group(
            p, x, o, gate, prime, dx_out, ticket, work, tmem, me, state_scale, dr_scale, m_scale, dv, udq
        )

    @role(warps=range(8, 12), regs=128)
    @cute.jit
    def cg2(
        self,
        p,
        *,
        s: Consumer,
        gate: Consumer,
        dk_out: Producer,
        ticket: Consumer,
        work: WorkCursor,
        tmem: Tmem,
        me: Local,
        dstate: Producer,
        state_scale: Producer,
        dr_scale: Consumer,
        dqk: Consumer,
        k: Consumer,
    ):
        return self._state_group(p, s, gate, dk_out, ticket, work, tmem, me, dstate, state_scale, dr_scale, dqk, k)


def get_bprop_kernel(
    dtype_name: str,
    *,
    precision: Mamba2BwdPrecision = FULL_BWD_PRECISION,
    final_bc: bool = False,
    **kwargs,
) -> Mamba2Bprop128:
    """Select the gate protocol; singleton groups have no intermediate dB/dC partials."""
    kernel = Mamba2Bprop128 if precision.direct_gate_grad else Mamba2RowDotBprop128
    # Shared heads with early rounding and unshared heads both write IO-dtype values.
    # Key only that storage choice; group_sum (if needed) is outside this kernel.
    return kernel.get_or_build(
        dtype_name,
        range_safe=precision.range_safe,
        final_bc=final_bc or not precision.fp32_partials,
        **kwargs,
    )


@jit_cache
def compile_mamba2_bprop128(op: Mamba2Bprop128):
    t, h, groups, rows = (cute.sym_int() for _ in range(4))
    fake = make_fake_strided_tensor

    def act(heads, d):
        return fake(op.io, (t, heads, d), stride_divisibility=8)

    def state():
        # The terminal cotangent is piece-indexed; DSTATE_DST addresses original sequences.
        # Even their leading extents, as well as their strides, are independent.
        return fake(Float32, (cute.sym_int(), h, P, N), assumed_align=4)

    token = fake(Float32, (t, h), assumed_align=4)
    head = fake(Float32, (h,), assumed_align=4)
    if op.bc_dtype is Float32:
        partial = fake(Float32, (t, h, N), stride_divisibility=4)
    else:
        partial = act(h, N)
    return compile_tvm_ffi(
        op,
        act(groups, N),
        act(groups, N),
        act(h, P),
        act(h, P),
        fake(Float32, (t, h), contiguous_dim=None),  # Token- or head-contiguous step tape.
        head,
        fake(Int32, (cute.sym_int(), WORK_ITEM_FIELDS)),
        fake(Int32, (cute.sym_int(),), assumed_align=4),
        fake(Int32, (cute.sym_int(),), assumed_align=4),
        fake(op.io, (rows, h, P, N), stride_divisibility=8),
        partial,
        partial,
        act(h, P),
        token,
        token,
        token,
        fake(Float32, (cute.sym_int(), h), assumed_align=4),
        None if op.row_dot else token,
        None if op.row_dot else token,
        state() if op.has_seed else None,
        state() if op.write_dstate else None,
        (head if op.scalar_d else fake(Float32, (h, P), assumed_align=4)) if op.has_d else None,
        make_fake_tma_slots(),
        Int32(1),
        opt_level=2,
        gpu_arch=get_compile_target().gpu_arch,
    )
