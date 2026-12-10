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
    Barriers,
    Consumer,
    Local,
    NamedBarrier,
    OneShot,
    Producer,
    Ring,
    RoleConfig,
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
from attn_gym.warpdrive.thread_sync import tcgen05_before_thread_sync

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
    tma_stage_boxes,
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
    tmem_ld,
    tmem_st,
)
from .ragged import (
    RaggedTma,
    fake_tma_slots,
    load_boxes,
    make_ragged_tmas,
    ragged_load_boxes,
    ragged_store,
    ragged_store_boxes,
    sequence_descriptors,
    smem_box,
    swizzled_box,
    tma_slot_rows,
)
from .raw_signals import RawSignals
from .umma import (
    SWIZZLE_128B,
    MmaDesc,
    desc_opaque,
    instr_desc,
    mma_ss_op,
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


# Each slot is both a wait-parity bit and an mbarrier index. Count the holes so the
# elected-lane UMMA handoffs and 128-thread compute handoffs share one numbering in all variants.
SIGNALS = (
    (1, (None, None, "du_ready", "ds_ready", "dk_ready", "dv_ready", "prime_done", "o_done")),
    (
        128,
        (
            None,
            "dr_ready",
            None,
            "dq_read",
            "u_ready",
            "dv_scaled",
            "ds_smem",
            "ds_scaled",
            "dv_read",
        ),
    ),
    (1, ("dq_inter",)),
    (128, ("dq_scaled", "dk_scaled", "dp_scale", "dk_read")),
)
SIG = RawSignals(name for _, names in SIGNALS for name in names)
ARRIVALS = [count for count, names in SIGNALS for _ in names]


# (elements per stage, stages). Raw O and weighted O' alternate physical buffers; no
# separate allocation for O'. DR is written twice per epoch, first as dR and then as dQ.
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
    release_zero: Int32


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
        if range_safe and not self.row_dot:
            # CG2 keeps the unscaled state live through the carry dot. On BF16, give CG1
            # eight more registers for the live dX row across its guarded write-dot restore.
            bf16 = dtype_name == "bf16"
            self.roles = {
                "cg0": RoleConfig(range(4), regs=208 if bf16 else 216),
                "cg1": RoleConfig(range(4, 8), regs=128 if bf16 else 120),
                "cg2": RoleConfig(range(8, 12), regs=144),
            }
        if scalar_d and not has_d:
            raise ValueError("scalar_d requires a [heads] skip tensor")
        self.scalar_d, self.has_d = scalar_d, has_d
        self.dtype_name, self.io = dtype_name, IO_CUTE_DTYPES[dtype_name]
        self.has_seed, self.write_dstate = has_seed, write_dstate
        self.bc_dtype = self.io if final_bc else Float32
        # A preweighted inter term needs an intervening RMW only to match MMA7/8's scale.
        self.scale_dq = not self.row_dot or (range_safe and self.io is cutlass.Float16)
        self.scale_dk = not self.row_dot or range_safe
        # Only ordinary-range row dots leave room for two whole IO-dtype partials in SMEM.
        self.store_bc = self.row_dot and final_bc and not range_safe
        self.smem_plan = plan = SmemPlan()
        self.scratch = {"Dot2": 12, "Scales": 3, "Max2": 4}
        if range_safe:
            self.scratch.update(Mscale=TRAIN_B_T, Max0=4)
        for name in self.scratch:
            plan.buffer(name, Float32, align=16)
        self.tiles = dict(TILES)
        if not self.store_bc:
            # A full-chunk dB store uses SW128 panels. The wider gate payload
            # and M row scales in range-safe mode leave room for one, not two, panels.
            del self.tiles["DK"]
            self.tiles["PartialB"] = (TRAIN_B_T * (64 if self.range_safe else 128), 1)
        for name in self.tiles:
            plan.buffer(name, self.io, align=1024)

        def load(name, consumers):
            elements, stages = TILES[name]
            return Ring(stages, Tma(elements * 2), consumers, buffer=plan[name])

        self.x = load("X", {"mma": Umma, "cg1": Threads})
        self.o = load("O", {"mma": Umma, "cg1": Threads})
        self.k = load("K", {"mma": Umma, "cg2": Threads} if self.row_dot else Umma)
        self.q = load("Q", {"mma": Umma, "cg0": Threads})
        self.s = load("S", {"mma": Umma, "cg2": Threads})
        self.prime = Ring(2, Threads, Umma, commit_fence="smem_async")
        self.scores = Ring(1, Umma, Threads, release_fence="tmem_load")
        self.m_weight = Ring(1, Threads, Umma, commit_fence="tmem_store")
        self.gate = Ring(
            2, Threads, Threads, payload=(Float32, (TRAIN_B_T, 3 if self.range_safe else 2))
        )
        self.ticket = Ring(2, Warps, Threads, payload=(Int32, (1,)))
        for channel, name in (("dq_out", "DR"), ("dk_out", "DK"), ("dx_out", "DX")):
            setattr(
                self,
                channel,
                Ring(1, Threads, Threads, buffer=plan[name], commit_fence="smem_async")
                if name in self.tiles
                else Ring(1, Threads, Threads),
            )
        self.cg0_sync = NamedBarrier(threads=128)
        self.sig = Barriers(len(ARRIVALS), counts=ARRIVALS)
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
            # CG1 waits for the preceding dq_read before storing U'. Its u_ready publishes
            # to MMA2; the same issuer's MMA2 A-read precedes MMA6's overlapping D-write.
            # The raw epochs are not visible to warpdrive's channel-based alias check.
            self.tmem_plan.alias("u", "dq", 0, P // 2)
        self.work = WorkStream(schedule=OneShot(grid="1d"))

    @cute.jit
    def tile(self, name: cutlass.Constexpr[str]):
        return self.buffer(name)

    @cute.jit
    def rowaddr(self, tmem, name: cutlass.Constexpr[str], me):
        return tmem.ptr(name).toint() + ((32 * (me.tmem_row // 32)) << 16)

    @cute.jit
    def read_row(
        self,
        name: cutlass.Constexpr[str],
        row,
        col: cutlass.Constexpr[int],
        count: cutlass.Constexpr[int],
    ):
        base = self.buffer(name).iterator.toint() + ((col // BOX) * TRAIN_B_T + row) * BOX * 2
        values = []
        for off in cutlass.range_constexpr(0, count, 8):
            words = lds_v4(base + 2 * swizzle_xor_128b(row, (col + off) % BOX))
            for word in words:
                lo, hi = f16x2_to_f32(word, dtype=self.io)
                values += [lo, hi]
        return values

    @cute.jit
    def write_row(self, name: cutlass.Constexpr[str], row, col: cutlass.Constexpr[int], values):
        for off in cutlass.range_constexpr(0, len(values), 8):
            panel = (col + off) // BOX
            base = self.buffer(name).iterator.toint() + (panel * TRAIN_B_T + row) * BOX * 2
            addr = base + 2 * swizzle_xor_128b(row, (col + off) % BOX)
            words = [
                fp32_to_fp16(values[off + i], values[off + i + 1], dtype=self.io)
                for i in range(0, 8, 2)
            ]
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
    def sdesc(self, name: cutlass.Constexpr[str], lbo: cutlass.Constexpr[int] = 16):
        return desc_opaque(smem_desc(self.tile(name).iterator.toint(), lbo, 1024, SWIZZLE_128B))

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
    def read_o(self, stage, row, col: cutlass.Constexpr[int], count: cutlass.Constexpr[int]):
        base = self.tile("O").iterator.toint() + 2 * (stage * TRAIN_B_T + row) * P
        values = []
        for i in cutlass.range_constexpr(0, count, 8):
            words = lds_v4(base + 2 * swizzle_xor_128b(row, col + i))
            for word in words:
                lo, hi = f16x2_to_f32(word, dtype=self.io)
                values += [lo, hi]
        return values

    @cute.jit
    def write_o(self, stage, row, col: cutlass.Constexpr[int], values):
        base = self.tile("O").iterator.toint() + 2 * (stage * TRAIN_B_T + row) * P
        for i in cutlass.range_constexpr(0, len(values), 8):
            words = [
                fp32_to_fp16(values[i + j], values[i + j + 1], dtype=self.io)
                for j in range(0, 8, 2)
            ]
            st_shared_v4(base + 2 * swizzle_xor_128b(row, col + i), words)

    @cute.jit
    def next_row(self, ticket, release_zero):
        h = ticket.wait()
        row = h.data[0]
        # All 480 consumer lanes release their ticket only after the loaded row is in a
        # register. Kernel argument 0, not an inlinable constant: this dependency survives
        # assembly. Raw release because the channel API does not accept consumed values.
        empty = h.empty_barrier + (row & release_zero)
        tcgen05_before_thread_sync()
        cute.arch.mbarrier_arrive(empty)
        h.release(signal=False)
        return row, ticket

    @cute.jit
    def load_box(self, channel, rt, desc, name: cutlass.Constexpr[str], head, rows, box):
        with channel.produce() as h:
            h.access(write=True, by="tma")
            ragged_load_boxes(
                rt, rows, head, tma_stage_boxes(self.tile(name), h.index, box), h.barrier, desc
            )
        return channel

    @cute.jit
    def load_state(self, sh, p, it, c):
        sh.access(write=True, by="tma")
        ck = chunk_row(it.batch_start, it.batch, c, TRAIN_B_T)
        load_boxes(
            p.ck_atom,
            p.ck_coord[None, None, it.head, ck],
            tma_stage_boxes(self.tile("S"), 0, p.ck_box),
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
        sig: Barriers,
        work: WorkCursor,
        me: Local,
    ):
        ph = SIG.phases("prime_done")
        while work.valid:
            row, _, _ = work.item
            total = p.count[0]
            while row < total:
                it = decode_item(p.items, row)
                descs = sequence_descriptors(
                    (p.x, p.o, p.k, p.q), it.batch_end, it.head, TRAIN_B_T, it.backward_chunks > 0
                )
                group = it.head // p.ratio
                for rev in cutlass.range(it.backward_chunks, unroll=1):
                    c = it.compute_end - 1 - rev
                    with self.trace_region("load.chunk", payload=c):
                        rows = it.chunk_rows(c, TRAIN_B_T)
                        x = self.load_box(x, p.x, descs[0], "X", it.head, rows, p.box)
                        if cutlass.const_expr(self.row_dot):
                            # MMA2 needs the CG2 state publication, not the next K/Q pair.
                            with s.produce() as sh:
                                self.load_state(sh, p, it, c)
                        ph = SIG.wait(sig, ph, "prime_done", fence=False)
                        o = self.load_box(o, p.o, descs[1], "O", it.head, rows, p.box)
                        k = self.load_box(k, p.k, descs[2], "K", group, rows, p.box)
                        q = self.load_box(q, p.q, descs[3], "Q", group, rows, p.box)
                        if cutlass.const_expr(not self.row_dot):
                            with s.produce() as sh:
                                self.load_state(sh, p, it, c)
                row = claim_row(p.counter, p.units, me.lane)
                with ticket.produce() as th:
                    if me.lane == 0:
                        th.data[0] = row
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
                            for i in cutlass.range_constexpr(4):
                                j = me.lane + 32 * i
                                gh.data[j, 0], gh.data[j, 1] = prefix[i], steps[i]
                                if cutlass.const_expr(self.range_safe):
                                    gh.data[j, 2] = span
                                if cutlass.const_expr(not self.row_dot):  # noqa: SIM102
                                    if (c < it.write_end) & (j < valid):
                                        p.beta[start + j, it.head] = steps[i]
                                        p.g[start + j, it.head] = prefix[i]
                row, ticket = self.next_row(ticket, p.release_zero)
            work.advance()
        return gate, ticket, work

    @cute.jit
    def odesc(self, stage, lbo: cutlass.Constexpr[int]):
        addr = self.tile("O").iterator.toint() + stage * (2 * TRAIN_B_T * P)
        return desc_opaque(smem_desc(addr, lbo, 1024, SWIZZLE_128B))

    @cute.jit
    def store_box(self, rt, h, desc, name: cutlass.Constexpr[str], p, it, c):
        h.access(read=True, by="tma")
        if c < it.write_end:
            ragged_store_boxes(
                rt,
                it.chunk_rows(c, TRAIN_B_T),
                it.head,
                tma_stage_boxes(self.tile(name), 0, p.box),
                desc,
            )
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
                    (xdesc,) = sequence_descriptors(
                        (p.dx,), it.batch_end, it.head, TRAIN_B_T, it.backward_chunks > 0
                    )
                else:
                    qdesc, kdesc, xdesc = sequence_descriptors(
                        (p.dq, p.dk, p.dx),
                        it.batch_end,
                        it.head,
                        TRAIN_B_T,
                        it.backward_chunks > 0,
                    )
                for rev in cutlass.range(it.backward_chunks, unroll=1):
                    c = it.compute_end - 1 - rev
                    with self.trace_region("store.chunk", payload=c):
                        qh = dq_out.wait()
                        if cutlass.const_expr(self.store_bc):
                            self.store_box(p.dq, qh, qdesc, "DR", p, it, c)
                        kh = dk_out.wait()
                        if cutlass.const_expr(self.store_bc):
                            self.store_box(p.dk, kh, kdesc, "DK", p, it, c)
                        xh = dx_out.wait()
                        self.store_box(p.dx, xh, xdesc, "DX", p, it, c)
                        bulk_wait_group(2, read=True)
                        # dk_out and dx_out must have arrived before releasing dq_out:
                        # CG2 has consumed the FP16 up-scale; CG1 has consumed Mscale.
                        qh.release()
                        bulk_wait_group(1, read=True)
                        kh.release()
                        bulk_wait_group(0, read=True)
                        xh.release()
                row, ticket = self.next_row(ticket, p.release_zero)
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
        sig: Barriers,
        work: WorkCursor,
        tmem: Tmem,
    ):
        ph = SIG.phases("dv_read", "dk_read", "dq_read")
        issue = elect_sync()
        while work.valid:
            row, _, _ = work.item
            total = p.count[0]
            while row < total:
                it = decode_item(p.items, row)
                for rev in cutlass.range(it.backward_chunks, unroll=1):
                    c = it.compute_end - 1 - rev
                    with self.trace_region("mma.chunk", payload=c):
                        has_state = (
                            cutlass.Boolean(True) if cutlass.const_expr(self.has_seed) else rev > 0
                        )
                        xh = x.wait()
                        oh = o.wait()
                        raw_o = self.odesc(oh.index, 16)
                        w_o = self.odesc(1 - oh.index, 16)
                        zh = scores.acquire()
                        score = tmem.view("score", write=True, by="umma").toint()
                        mma_ss_op(
                            self.gemm_desc(TRAIN_B_T, P),
                            self.sdesc("X"),
                            raw_o,
                            score,
                            False,
                            issue,
                        )
                        zh.commit()
                        if cutlass.const_expr(self.row_dot):
                            xh.release()
                        ph = SIG.wait(sig, ph, "dk_read")
                        dk = tmem.view("dk", write=True, by="umma").toint()
                        if has_state:
                            ph = SIG.wait(sig, ph, "ds_smem")
                            if cutlass.const_expr(not self.row_dot):
                                mma_ss_op(
                                    self.gemm_desc(N, P),
                                    self.sdesc("X"),
                                    self.sdesc("DS"),
                                    dk,
                                    False,
                                    issue,
                                )
                            else:
                                ph = SIG.wait(sig, ph, "u_ready")
                                u = tmem.view("u", read=True, by="umma").toint()
                                mma_ts_all_op(
                                    self.gemm_desc(N, P), u, self.sdesc("DS"), dk, False, issue
                                )
                        if cutlass.const_expr(not self.row_dot):
                            xh.release()
                        kh = k.wait()
                        ph = SIG.wait(sig, ph, "dv_read")
                        dv = tmem.view("dv", write=True, by="umma").toint()
                        if has_state:
                            mma_ss_op(
                                self.gemm_desc(P, N, bt=True),
                                self.sdesc("K"),
                                self.sdesc("DS", N * 128),
                                dv,
                                False,
                                issue,
                            )
                        if issue:
                            SIG.commit(sig, "du_ready")
                        qh = q.wait()
                        rh = scores.acquire()
                        score = tmem.view("score", write=True, by="umma").toint()
                        mma_ss_op(
                            self.gemm_desc(TRAIN_B_T, N),
                            self.sdesc("K"),
                            self.sdesc("Q"),
                            score,
                            False,
                            issue,
                        )
                        rh.commit()
                        if has_state:
                            ph = SIG.wait(sig, ph, "ds_scaled")
                        uh = prime.wait()
                        ds = tmem.view("ds", read=True, write=True, by="umma").toint()
                        mma_ss_op(
                            self.gemm_desc(P, TRAIN_B_T, at=True, bt=True),
                            self.sdesc("Q", TRAIN_B_T * 128),
                            self.odesc(1 - oh.index, TRAIN_B_T * 128),
                            ds,
                            has_state,
                            issue,
                        )
                        if issue:
                            SIG.commit(sig, "ds_ready")
                        sh = s.wait()
                        ph = SIG.wait(sig, ph, "dq_read")
                        dq = tmem.view("dq", write=True, by="umma").toint()
                        mma_ss_op(
                            self.gemm_desc(N, P, bt=True),
                            raw_o if cutlass.const_expr(not self.row_dot) else w_o,
                            self.sdesc("S", P * 128),
                            dq,
                            False,
                            issue,
                        )
                        sh.release()
                        uh.release()
                        if issue:
                            SIG.commit(sig, "prime_done")
                            if cutlass.const_expr(self.scale_dq):
                                SIG.commit(sig, "dq_inter")
                        ph = SIG.wait(sig, ph, "dr_ready")
                        if cutlass.const_expr(self.scale_dq):
                            ph = SIG.wait(sig, ph, "dq_scaled")
                        mma_ss_op(
                            self.gemm_desc(N, TRAIN_B_T, at=True, bt=True),
                            self.sdesc("DR", TRAIN_B_T * 128),
                            self.sdesc("K", TRAIN_B_T * 128),
                            dq,
                            True,
                            issue,
                        )
                        kh.release()
                        if cutlass.const_expr(self.scale_dk):
                            ph = SIG.wait(sig, ph, "dk_scaled")
                        mma_ss_op(
                            self.gemm_desc(N, TRAIN_B_T, bt=True),
                            self.sdesc("DR"),
                            self.sdesc("Q", TRAIN_B_T * 128),
                            dk,
                            has_state,
                            issue,
                        )
                        if issue:
                            SIG.commit(sig, "dk_ready")
                        qh.release()
                        if cutlass.const_expr(not self.scale_dk):
                            # MMA9 overwrites MMA3's dV after CG1 has read the inter term.
                            ph = SIG.wait(sig, ph, "dv_scaled")
                        mh = m_weight.wait()
                        m = tmem.view("m", read=True, by="umma").toint()
                        mma_ts_all_op(
                            self.gemm_desc(P, TRAIN_B_T, bt=True),
                            m,
                            self.odesc(oh.index, TRAIN_B_T * 128),
                            dv,
                            False,
                            issue,
                        )
                        if issue:
                            SIG.commit(sig, "dv_ready")
                            SIG.commit(sig, "o_done")
                        mh.release()
                        oh.release()
                row, ticket = self.next_row(ticket, p.release_zero)
            work.advance()
        return x, o, k, q, s, prime, scores, m_weight, ticket, work

    # ---- Score group (CG0): Z/R weighting, dQ inter term ----

    @cute.jit
    def _store_dr_words(self, row, col: cutlass.Constexpr[int], words):
        # DR is two swizzled 128x64 panels. Keep the first half packed while reading the second.
        base = self.buffer("DR").iterator.toint() + ((col // BOX) * TRAIN_B_T + row) * BOX * 2
        for w in cutlass.range_constexpr(0, len(words), 4):
            offset = swizzle_xor_128b(row, (col + 2 * w) % BOX)
            st_shared_v4(base + 2 * offset, words[w : w + 4])

    @cute.jit
    def _load_score_half(self, addr):
        left = tmem_ld("32x32b", 32, addr)
        right = tmem_ld("32x32b", 32, addr + 32)
        cute.arch.fence_view_async_tmem_load()
        return left + right

    @cute.jit
    def _score_values(self, raw, gh, col, j, valid, shift, sign):
        """Consume the common query factors when both operands are representable."""
        span = gh.data[0, 2]
        last = gh.data[127, 0]
        gj = gh.data[j, 0]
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
            query = self.tile("Mscale")
            for i in cutlass.range_constexpr(0, len(raw), 2):
                f[i], f[i + 1] = fmul2(query[col + i, 0], query[col + i + 1, 0], factor, factor)
            if span + cute.math.absf(shift) > 375.0:
                for i in cutlass.range_constexpr(len(raw)):
                    f[i] = cute.math.copysign(
                        cute.arch.fmin(cute.math.absf(f[i]), Float32(2.0**126)), sign
                    )
        else:
            wide = cutlass.Boolean(True)
            for i in cutlass.range_constexpr(len(raw)):
                e = (gh.data[col + i, 0] - gj) + shift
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
            vals[i] = (
                vals[i] if (j <= col + i) & (col + i < valid) & (sign != 0.0) else Float32(0.0)
            )
        return vals

    @cute.jit
    def _scaled_m_tile(self, tmem, gh, valid, me):
        """Fast path: form the weighted row's FP32 peak, retaining packed M at k=0.

        If every causal product underflowed, the peak is subnormal, or a product
        overflowed, recover the peak exponent from raw R and the log-prefix first.
        Only rows outside the safe window need a second weighting/pack pass.
        """
        tmem.access("score", read=True)
        src = self.rowaddr(tmem, "score", me)
        io = self.io
        span = cutlass.const_expr(14 if io is cutlass.Float16 else 40)
        gj = gh.data[me.tid, 0]
        maximum = Float32(0.0)
        live_raw = cutlass.Boolean(False)
        packed = []
        for col in cutlass.range_constexpr(0, TRAIN_B_T, 16):
            raw = tmem_ld("32x32b", 16, src + col)
            val = self._score_values(raw, gh, col, me.tid, valid, Float32(0.0), Float32(1.0))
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
                raw = tmem_ld("32x32b", 16, src + block * 16)
                for i in cutlass.range_constexpr(16):
                    col = block * 16 + i
                    e = log2_abs(raw[i]) + (gh.data[col, 0] - gj)
                    live = (me.tid <= col) & (col < valid) & (raw[i] != 0.0)
                    log_peak = cute.arch.fmax(log_peak, e if live else Float32(-float("inf")))
            if (cute.math.absf(log_peak) > span) & (log_peak != Float32(-float("inf"))):
                k = Float32(Int32(cute.arch.fmax(cute.arch.fmin(log_peak, 126.0), -126.0)))
        else:
            _, k = state_tile_scale(maximum, span)
        if cute.arch.vote_any_sync(k != 0.0):
            for col in cutlass.range_constexpr(0, TRAIN_B_T, 16):
                raw = tmem_ld("32x32b", 16, src + col)
                val = self._score_values(raw, gh, col, me.tid, valid, -k, Float32(1.0))
                for i in cutlass.range_constexpr(0, 16, 2):
                    packed[(col + i) // 2] = fp32_to_fp16(val[i], val[i + 1], dtype=io)
        cute.arch.fence_view_async_tmem_load()
        tmem.access("m", write=True)
        dst = self.rowaddr(tmem, "m", me)
        tmem_st("32x32b", dst, packed)
        cute.arch.fence_view_async_tmem_store()
        self.cg0_sync.sync(aligned=True)
        row_exponents = self.tile("Mscale")
        row_exponents[me.tid, 0] = k

    @cute.jit
    def _range_dq_inter(self, p, it, c, tmem, gh, down, me):
        """Apply Gamma after dO @ S.T, dot with Q, then normalize for the dR accumulation."""
        tmem.access("dq", read=True, write=True)
        addr = self.rowaddr(tmem, "dq", me)
        g = gh.data[me.tid, 0]
        split = is_steep(gh.data[0, 2])
        factor = cute.math.exp2(g, fastmath=True)
        if split:
            factor = cute.math.exp2(cute.arch.fmin(g * Float32(1.0 / 3.0), 126.0), fastmath=True)
        dot0, dot1 = Float32(0.0), Float32(0.0)
        for col in cutlass.range_constexpr(0, 128, 32):
            raw = tmem_ld("32x32b", 32, addr + col)
            q = self.read_row("Q", me.tid, col, 32)
            out = []
            for i in cutlass.range_constexpr(0, 32, 2):
                lo, hi = fmul2(raw[i], raw[i + 1], factor, factor)
                if split:
                    lo, hi = fmul2(lo, hi, factor, factor)
                    lo, hi = fmul2(lo, hi, factor, factor)
                dot0, dot1 = ffma2(lo, hi, q[i], q[i + 1], dot0, dot1)
                if cutlass.const_expr(self.tile("DR").element_type is cutlass.Float16):
                    lo, hi = fmul2(lo, hi, down, down)
                out += [lo, hi]
            tmem_st("32x32b", addr + col, out)
        cute.arch.fence_view_async_tmem_load()
        cute.arch.fence_view_async_tmem_store()
        dot = dot0 + dot1
        if cutlass.const_expr(self.io is cutlass.BFloat16):  # noqa: SIM102
            # Any non-finite MMA6 entry poisons this row dot, even where Q is zero. Only
            # replay the affected warps; original GMEM inputs outlive both MMA operand rings.
            if cute.arch.vote_any_sync(not (cute.math.absf(dot) <= MAX_FINITE)):
                dot = self._wide_query_inter(p, it, c, g, addr, me)
        cute.arch.fence_view_async_shared()
        return dot

    @cute.jit
    def _wide_query_inter(self, p, it, c, g, addr, me):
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
            tmem_st("32x32b", addr + n, [Float32(value * factor)])
            offset = ((n // BOX) * TRAIN_B_T + me.tid) * BOX + swizzle_xor_128b(me.tid, n % BOX)
            dot += value * Float64(Float32(self.buffer("Q")[offset, 0]))
        cute.arch.fence_view_async_tmem_store()
        return Float32(dot * factor)

    @cute.jit
    def _stream_factors(self, gh, me):
        center = gh.data[TRAIN_B_T - 1, 0] * Float32(0.5)
        delta = gh.data[me.tid, 0] - center
        third = Float32(1 / 3) if gh.data[0, 2] > 126.0 else Float32(1.0)
        q = self.tile("Mscale")
        q[me.tid, 0] = cute.math.exp2(delta * third, fastmath=True)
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
                f0, f1 = fmul2(q[col + i, 0], q[col + i + 1, 0], key, key)
                values[i], values[i + 1] = fmul2(raw[i], raw[i + 1], f0, f1)
            if (me.warp * 32 + 31 > col) | (col + n > valid):
                for i in cutlass.range_constexpr(n):
                    values[i] = (
                        values[i] if (me.tid <= col + i) & (col + i < valid) else Float32(0.0)
                    )
        return values

    @cute.jit
    def _stream_dr_pass(
        self,
        tmem,
        gh,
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
        src = self.rowaddr(tmem, "score", me)
        dst = self.tile("DR").iterator.toint()
        q = self.tile("Mscale")
        stepped = key * beta
        peak = Float32(0.0)
        for block in cutlass.range(TRAIN_B_T // 16, unroll=1):
            col = block * 16
            raw = tmem_ld("32x32b", 16, src + col)
            if cutlass.const_expr(fast):
                vals = self._stream_values(raw, q, stepped, col, me, valid, beta != 0.0)
            else:
                vals = self._score_values(raw, gh, col, me.tid, valid, shift, beta)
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
            scratch[me.warp, 0] = peak
        barrier.sync(aligned=True)
        return cute.arch.fmax(
            cute.arch.fmax(scratch[0, 0], scratch[1, 0]),
            cute.arch.fmax(scratch[2, 0], scratch[3, 0]),
        )

    @cute.jit
    def _warp_vote_count(self, vote, me):
        scratch = self.tile("Max0")
        if me.lane == 0:
            scratch[me.warp, 0] = Float32(vote)
        self.cg0_sync.sync(aligned=True)
        return scratch[0, 0] + scratch[1, 0] + scratch[2, 0] + scratch[3, 0]

    @cute.jit
    def _stream_dr(self, tmem, gh, key, valid, me):
        tmem.access("score", read=True)
        beta = gh.data[me.tid, 1]
        shift = log2_abs(beta) if beta != 0.0 else Float32(0.0)
        fast = cute.arch.vote_all_sync(gh.data[0, 2] + cute.math.absf(shift) <= 125.0)
        fp16 = cutlass.const_expr(self.range_safe and self.io is cutlass.Float16)
        one, peak = Float32(1.0), Float32(0.0)
        if fast:
            peak = self._stream_dr_pass(
                tmem, gh, key, shift, beta, one, me, valid, True, fp16, False
            )
        else:
            peak = self._stream_dr_pass(
                tmem, gh, key, shift, beta, one, me, valid, False, fp16, False
            )
        down, up = one, one
        if cutlass.const_expr(fp16):
            maximum = self._group_max(peak, self.tile("Max0"), self.cg0_sync, me)
            down, up = fp16_tile_scale(maximum)
            # The common tile is already packed; only a large tile is traversed again.
            if down != 1.0:
                if fast:
                    self._stream_dr_pass(
                        tmem, gh, key, shift, beta, down, me, valid, True, False, True
                    )
                else:
                    self._stream_dr_pass(
                        tmem, gh, key, shift, beta, down, me, valid, False, False, True
                    )
        cute.arch.fence_view_async_shared()
        return down, up

    @cute.jit
    def _stream_m_unscaled(self, tmem, gh, key, valid, me):
        # A packed strip occupies half its raw TMEM width. Read low to high so the
        # in-place write never clobbers a raw strip before its last read.
        tmem.access("score", read=True)
        src = self.rowaddr(tmem, "score", me)
        dst = self.rowaddr(tmem, "m", me)
        q = self.tile("Mscale")
        ordinary = gh.data[0, 2] <= 125.0
        for block in cutlass.range(TRAIN_B_T // 16, unroll=1):
            col = block * 16
            raw = tmem_ld("32x32b", 16, src + col)
            vals = [Float32(0.0)] * 16
            if ordinary:
                vals = self._stream_values(raw, q, key, col, me, valid, cutlass.Boolean(True))
            else:
                vals = self._score_values(raw, gh, col, me.tid, valid, Float32(0.0), Float32(1.0))
            words = [fp32_to_fp16(vals[i], vals[i + 1], dtype=self.io) for i in range(0, 16, 2)]
            cute.arch.fence_view_async_tmem_load()
            tmem.access("m", write=True)
            tmem_st("32x32b", dst + col // 2, words)
        cute.arch.fence_view_async_tmem_store()

    @cute.jit
    def _pack_m_and_check_range(self, tmem, key, valid, me):
        src = self.rowaddr(tmem, "score", me)
        q = self.tile("Mscale")
        maximum = Float32(0.0)
        packed = []
        for col in cutlass.range_constexpr(0, TRAIN_B_T, 32):
            raw = tmem_ld("32x32b", 32, src + col)
            vals = self._stream_values(raw, q, key, col, me, valid, cutlass.Boolean(True))
            for v in vals:
                maximum = cute.arch.fmax(maximum, cute.math.absf(v))
            for i in cutlass.range_constexpr(0, 32, 2):
                packed.append(fp32_to_fp16(vals[i], vals[i + 1], dtype=self.io))
        cute.arch.fence_view_async_tmem_load()
        rerange = (me.tid < valid) & (
            (maximum < Float32(2.0**-14)) | (maximum >= Float32(2.0**14))
        )
        rerange = cute.arch.vote_any_sync(rerange)
        return packed, self._warp_vote_count(rerange, me) != 0.0

    @cute.jit
    def _bf16_nominal_m(self, tmem, gh, valid, me):
        # When the prefix is nonincreasing, |R[j,j]| <= max_i |M[j,i]| <= max_i |R[j,i]|.
        # Certify k=0 inside BF16's +/-40 log2 window, leaving a bit of rounding margin.
        src = self.rowaddr(tmem, "score", me)
        upper, diagonal = Float32(0.0), Float32(0.0)
        for block in cutlass.range(TRAIN_B_T // 32, unroll=1):
            raw = tmem_ld("32x32b", 32, src + block * 32)
            for i in cutlass.range_constexpr(32):
                upper = cute.arch.fmax(upper, cute.math.absf(raw[i]))
            if block == me.warp:
                for i in cutlass.range_constexpr(32):
                    diagonal = cute.math.absf(raw[i]) if me.lane == i else diagonal
        prev = me.tid - 1 if me.tid > 0 else cutlass.Int32(0)
        bounded = (
            (gh.data[me.tid, 0] <= gh.data[prev, 0]) & (diagonal >= 2.0**-39) & (upper < 2.0**39)
        )
        warp_ok = cute.arch.vote_all_sync((me.tid >= valid) | bounded)
        return self._warp_vote_count(warp_ok, me) == 4.0

    @cute.jit
    def _stream_m(self, tmem, gh, key, valid, me):
        tmem.access("score", read=True)
        if cutlass.const_expr(self.io is cutlass.BFloat16):
            if self._bf16_nominal_m(tmem, gh, valid, me):
                self._stream_m_unscaled(tmem, gh, key, valid, me)
                # Retire readers of the centered table before publishing the row exponents.
                self.cg0_sync.sync(aligned=True)
                exps = self.tile("Mscale")
                exps[me.tid, 0] = Float32(0.0)
            else:
                self._scaled_m_tile(tmem, gh, valid, me)
        else:
            self._stream_m_fp16(tmem, gh, key, valid, me)

    @cute.jit
    def _stream_m_fp16(self, tmem, gh, key, valid, me):
        dst = self.rowaddr(tmem, "m", me)
        q = self.tile("Mscale")
        rerange = cutlass.Boolean(True)
        packed = [cutlass.Int32(0)] * (TRAIN_B_T // 2)
        if gh.data[0, 2] <= 125.0:
            packed, rerange = self._pack_m_and_check_range(tmem, key, valid, me)
        if rerange:
            self._scaled_m_tile(tmem, gh, valid, me)
        else:
            tmem.access("m", write=True)
            tmem_st("32x32b", dst, packed)
            q[me.tid, 0] = Float32(0.0)
            cute.arch.fence_view_async_tmem_store()

    @cute.jit
    def _prepare_factors(self, gh, me, prefix, valid):
        factors = [Float32(0.0)] * TRAIN_B_T
        for col in cutlass.range_constexpr(0, TRAIN_B_T, 32):
            needed = (32 * me.warp <= col) & (col < valid)
            if needed:
                if cutlass.const_expr(self.row_dot and self.store_bc):
                    # Gate payloads start at 16-byte boundaries with the tokens contiguous.
                    for i in cutlass.range_constexpr(0, 32, 4):
                        values = ld_shared_f32(gh.data.iterator + gh.data.layout((col + i, 0)), 4)
                        for j in cutlass.range_constexpr(0, 4, 2):
                            lo, hi = fadd2(values[j], values[j + 1], -prefix, -prefix)
                            factors[col + i + j] = cute.math.exp2(lo, fastmath=True)
                            factors[col + i + j + 1] = cute.math.exp2(hi, fastmath=True)
                else:
                    for i in cutlass.range_constexpr(32):
                        delta = gh.data[col + i, 0] - prefix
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
                    values[i] = (
                        values[i] if (me.tid <= col + i) & (col + i < valid) else Float32(0.0)
                    )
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
        tmem.access("score", read=True)
        addr = self.rowaddr(tmem, "score", me)
        first = self._load_score_half(addr)
        packed = []
        for col in cutlass.range_constexpr(0, TRAIN_B_T // 2, 32):
            packed += self._score_words(
                first[col : col + 32], factors[col : col + 32], col, me, valid, beta, True
            )
        return packed, self._load_score_half(addr + TRAIN_B_T // 2)

    @cute.jit
    def _store_z(self, packed, second, factors, beta, valid, me):
        self._store_dr_words(me.tid, 0, packed)
        for col in cutlass.range_constexpr(TRAIN_B_T // 2, TRAIN_B_T, 32):
            off = col - TRAIN_B_T // 2
            words = self._score_words(
                second[off : off + 32], factors[col : col + 32], col, me, valid, beta, True
            )
            self._store_dr_words(me.tid, col, words)
        cute.arch.fence_view_async_shared()

    @cute.jit
    def _direct_dr(self, tmem, factors, beta, valid, me):
        tmem.access("score", read=True)
        addr = self.rowaddr(tmem, "score", me)
        for col in cutlass.range_constexpr(0, TRAIN_B_T, 32):
            raw = tmem_ld("32x32b", 32, addr + col)
            values = self._simple_values(raw, factors[col : col + 32], col, me, valid, beta, True)
            words = [
                fp32_to_fp16(values[i], values[i + 1], dtype=self.io) for i in range(0, 32, 2)
            ]
            self._store_dr_words(me.tid, col, words)
        cute.arch.fence_view_async_shared()

    @cute.jit
    def _direct_m(self, tmem, factors, valid, me):
        tmem.access("score", read=True)
        addr = self.rowaddr(tmem, "score", me)
        dst = self.rowaddr(tmem, "m", me)
        for col in cutlass.range_constexpr(0, TRAIN_B_T, 32):
            raw = tmem_ld("32x32b", 32, addr + col)
            values = self._simple_values(
                raw, factors[col : col + 32], col, me, valid, Float32(1.0), False
            )
            words = [
                fp32_to_fp16(values[i], values[i + 1], dtype=self.io) for i in range(0, 32, 2)
            ]
            cute.arch.fence_view_async_tmem_load()
            tmem.access("m", write=True)
            tmem_st("32x32b", dst + col // 2, words)
        cute.arch.fence_view_async_tmem_load()
        cute.arch.fence_view_async_tmem_store()

    @cute.jit
    def _direct_query_inter(self, p, it, c, tmem, gh, down, me):
        if cutlass.const_expr(self.range_safe):
            return self._range_dq_inter(p, it, c, tmem, gh, down, me)
        tmem.access("dq", read=True, write=True)
        addr = self.rowaddr(tmem, "dq", me)
        gamma = cute.math.exp2(gh.data[me.tid, 0], fastmath=True)
        lo, hi = Float32(0.0), Float32(0.0)
        for col in cutlass.range_constexpr(0, N, 32):
            raw = tmem_ld("32x32b", 32, addr + col)
            query = self.read_row("Q", me.tid, col, 32)
            for i in cutlass.range_constexpr(0, 32, 2):
                raw[i], raw[i + 1] = fmul2(raw[i], raw[i + 1], gamma, gamma)
                lo, hi = ffma2(raw[i], raw[i + 1], query[i], query[i + 1], lo, hi)
            tmem_st("32x32b", addr + col, raw)
        cute.arch.fence_view_async_tmem_load()
        cute.arch.fence_view_async_tmem_store()
        cute.arch.fence_view_async_shared()
        return lo + hi

    @cute.jit
    def _normalize_query_inter(self, tmem, down, me):
        # O' already carries the decay. Normalize the inter term before MMA7 adds scaled dR K.
        if cutlass.const_expr(self.range_safe and self.io is cutlass.Float16):
            tmem.access("dq", read=True, write=True)
            addr = self.rowaddr(tmem, "dq", me)
            for col in cutlass.range_constexpr(0, N, 32):
                raw = tmem_ld("32x32b", 32, addr + col)
                for i in cutlass.range_constexpr(0, 32, 2):
                    raw[i], raw[i + 1] = fmul2(raw[i], raw[i + 1], down, down)
                tmem_st("32x32b", addr + col, raw)
            cute.arch.fence_view_async_tmem_load()
            cute.arch.fence_view_async_tmem_store()

    # ---- dC / dB drains (CG0 and CG2) ----

    @cute.jit
    def _partial_panel(
        self,
        rt,
        name: cutlass.Constexpr[str],
        start,
        head,
        col: cutlass.Constexpr[int],
        values,
        me,
        barrier,
    ):
        # A panel is 128 bytes per row in either dtype. DR (retired by MMA8)
        # holds two panels, while the dB allocation holds one on the full path.
        base = self.tile(name).iterator.toint()
        panels = 1 if cutlass.const_expr(name == "PartialB" and self.range_safe) else 2
        width = 1024 // self.bc_dtype.width
        panel = (col // width) % panels
        if cutlass.const_expr(self.bc_dtype is self.io):
            self.write_row(name, me.tid, col % (panels * width), values)
        else:
            ptr = cute.make_ptr(Float32, base, cute.AddressSpace.smem, assumed_align=1024)
            row = ptr + (panel * TRAIN_B_T + me.tid) * 32
            for i in cutlass.range_constexpr(0, 32, 4):
                st_shared_f32(row + swizzle_xor_128b(me.tid, i, 4), values[i : i + 4])
        if cutlass.const_expr((col + 32) % (panels * width) == 0):
            fence_async_shared()
            barrier.sync(aligned=True)
            if me.warp == 0:
                box = swizzled_box(self.bc_dtype, TRAIN_B_T, width)
                for k in cutlass.range_constexpr(panels):
                    source = smem_box(self.bc_dtype, base + k * TRAIN_B_T * 128, box)
                    source = cute.make_tensor(
                        cute.recast_ptr(source.iterator, box.inner, self.bc_dtype), box.outer
                    )
                    ragged_store(
                        rt,
                        source,
                        start,
                        TRAIN_B_T,
                        head,
                        col // width - (panels - 1) + k,
                        TRAIN_B_T,
                        width,
                    )
                bulk_commit_group()
                bulk_wait_group(0, read=False)
            barrier.sync(aligned=True)

    @cute.jit
    def _partial_tail(self, out, token, head, col: cutlass.Constexpr[int], values):
        if cutlass.const_expr(self.bc_dtype is self.io):
            ptr = out.iterator + out.layout((token, head, col))
            for i in cutlass.range_constexpr(0, 32, 8):
                words = [
                    fp32_to_fp16(values[i + j], values[i + j + 1], dtype=self.io)
                    for j in range(0, 8, 2)
                ]
                st_global_v((ptr + i).toint(), words, Int32)
        else:
            self.store_global_row(out, token, head, col, values)

    @cute.jit
    def _unscale_bc_strip(
        self, values, up, operand: cutlass.Constexpr[str], col: cutlass.Constexpr[int], me, lo, hi
    ):
        if cutlass.const_expr(self.range_safe and self.io is cutlass.Float16):
            for i in cutlass.range_constexpr(0, 32, 2):
                values[i], values[i + 1] = fmul2(values[i], values[i + 1], up, up)
        if cutlass.const_expr(self.row_dot):
            row = self.read_row(operand, me.tid, col, 32)
            for i in cutlass.range_constexpr(0, 32, 2):
                lo, hi = ffma2(row[i], row[i + 1], values[i], values[i + 1], lo, hi)
        return values, lo, hi

    @cute.jit
    def _drain_query(self, p, tmem, up, token, head, write, full, sig, me):
        # CG0 prefetches dQ strips only for whole-tile stores; other paths fence on
        # the final strip. CG2 below prefetches and fences on every strip.
        tmem.access("dq", read=True)
        addr = self.rowaddr(tmem, "dq", me)
        lo, hi = Float32(0.0), Float32(0.0)
        if cutlass.const_expr(self.row_dot and self.store_bc):
            following = tmem_ld("32x32b", 32, addr)
        for col in cutlass.range_constexpr(0, N, 32):
            if cutlass.const_expr(self.row_dot and self.store_bc):
                values = following
                if cutlass.const_expr(col + 32 < N):
                    following = tmem_ld("32x32b", 32, addr + col + 32)
            else:
                values = tmem_ld("32x32b", 32, addr + col)
            if cutlass.const_expr(col + 32 == N):
                cute.arch.fence_view_async_tmem_load()
                SIG.before_sync_and_arrive(sig, "dq_read")
            values, lo, hi = self._unscale_bc_strip(values, up, "Q", col, me, lo, hi)
            if cutlass.const_expr(self.store_bc):
                self.write_row("DR", me.tid, col, values)
            elif full:
                self._partial_panel(
                    p.dq, "DR", token - me.tid, head, col, values, me, self.cg0_sync
                )
            elif write:
                self._partial_tail(p.dc, token, head, col, values)
        if cutlass.const_expr(self.row_dot):  # noqa: SIM102
            if write:
                p.dg[token, head] = lo + hi

    @cute.jit
    def _drain_key(self, p, it, c, sig, tmem, me):
        addr = self.rowaddr(tmem, "dk", me)
        tmem.access("dk", read=True)
        start, valid = it.chunk_rows(c, TRAIN_B_T)
        write = (c < it.write_end) & (me.tid < valid)
        up = Float32(1.0)
        if cutlass.const_expr(self.range_safe and self.io is cutlass.Float16):
            up = self.tile("Scales")[1, 0]
        lo, hi = Float32(0.0), Float32(0.0)
        raw = tmem_ld("32x32b", 32, addr)
        for col in cutlass.range_constexpr(0, N, 32):
            if cutlass.const_expr(col + 32 < N):
                following = tmem_ld("32x32b", 32, addr + col + 32)
            cute.arch.fence_view_async_tmem_load()
            if cutlass.const_expr(col + 32 == N):
                SIG.before_sync_and_arrive(sig, "dk_read")
            raw, lo, hi = self._unscale_bc_strip(raw, up, "K", col, me, lo, hi)
            if cutlass.const_expr(self.store_bc):
                self.write_row("DK", me.tid, col, raw)
            elif (valid == TRAIN_B_T) & (c < it.write_end):
                self._partial_panel(p.dk, "PartialB", start, it.head, col, raw, me, self.cg2_sync)
            elif write:
                self._partial_tail(p.db, start + me.tid, it.head, col, raw)
            if cutlass.const_expr(col + 32 < N):
                raw = following
        if cutlass.const_expr(self.row_dot):  # noqa: SIM102
            if write:
                p.w[start + me.tid, it.head] = lo + hi

    @cute.jit
    def cg0_item(self, p, it, q, gate, dq_out, scores, m_weight, sig, tmem, me, ph: Int32):
        for rev in cutlass.range(it.backward_chunks, unroll=1):
            c = it.compute_end - 1 - rev
            with self.trace_region("cg0.chunk", payload=c):
                start, valid = it.chunk_rows(c, TRAIN_B_T)
                token, write = start + me.tid, (c < it.write_end) & (me.tid < valid)
                gh = gate.wait()
                buffer_z = cutlass.const_expr(
                    self.row_dot and not self.range_safe and not self.store_bc
                )
                if cutlass.const_expr(buffer_z):
                    beta = gh.data[me.tid, 1]
                    factors = self._prepare_factors(gh, me, gh.data[me.tid, 0], valid)
                zh = scores.wait()
                if cutlass.const_expr(buffer_z):
                    # Retire Z before waiting on the previous FP32 dC store: MMA4 reuses it.
                    packed, second = self._read_z(tmem, factors, beta, valid, me)
                    zh.release()
                out = dq_out.acquire()
                out.access(write=True, by="threads")
                # dq_out's release after dk_out/dx_out retires CG2's read of the FP16
                # up-scale and CG1's read of Mscale before either table is overwritten.
                if cutlass.const_expr(self.range_safe):
                    key = self._stream_factors(gh, me)
                    down, up = self._stream_dr(tmem, gh, key, valid, me)
                elif cutlass.const_expr(buffer_z):
                    down, up = Float32(1.0), Float32(1.0)
                    self._store_z(packed, second, factors, beta, valid, me)
                else:
                    down, up = Float32(1.0), Float32(1.0)
                    factors = self._prepare_factors(gh, me, gh.data[me.tid, 0], valid)
                    self._direct_dr(tmem, factors, gh.data[me.tid, 1], valid, me)
                if cutlass.const_expr(not buffer_z):
                    zh.release()
                if cutlass.const_expr(self.scale_dq):  # noqa: SIM102
                    if me.tid == 0:
                        scales = self.tile("Scales")
                        scales[0, 0], scales[1, 0] = down, up
                SIG.before_sync_and_arrive(sig, "dr_ready")
                if cutlass.const_expr(self.scale_dq):
                    SIG.before_sync_and_arrive(sig, "dp_scale")

                rh = scores.wait()
                with m_weight.produce():
                    if cutlass.const_expr(self.range_safe):
                        self._stream_m(tmem, gh, key, valid, me)
                    else:
                        self._direct_m(tmem, factors, valid, me)
                rh.release()

                qh = q.wait()
                qh.access(read=True, by="threads")
                if cutlass.const_expr(self.scale_dq):
                    ph = SIG.wait(sig, ph, "dq_inter")
                    if cutlass.const_expr(self.row_dot):
                        if down != 1.0:
                            self._normalize_query_inter(tmem, down, me)
                    else:
                        dot = self._direct_query_inter(p, it, c, tmem, gh, down, me)
                    SIG.before_sync_and_arrive(sig, "dq_scaled")
                if cutlass.const_expr(not self.row_dot):
                    qh.release()
                gh.release()
                if cutlass.const_expr(not self.row_dot):  # noqa: SIM102
                    if write:
                        p.dg[token, it.head] = dot
                ph = SIG.wait(sig, ph, "dk_ready")
                self._drain_query(
                    p,
                    tmem,
                    up,
                    token,
                    it.head,
                    write,
                    (c < it.write_end) & (valid == TRAIN_B_T),
                    sig,
                    me,
                )
                if cutlass.const_expr(self.row_dot):
                    qh.release()
                out.commit()
        return q, gate, dq_out, scores, m_weight, ph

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
        sig: Barriers,
    ):
        ph = Int32(0)
        while work.valid:
            row, _, _ = work.item
            total = p.count[0]
            while row < total:
                q, gate, dq_out, scores, m_weight, ph = self.cg0_item(
                    p,
                    decode_item(p.items, row),
                    q,
                    gate,
                    dq_out,
                    scores,
                    m_weight,
                    sig,
                    tmem,
                    me,
                    ph,
                )
                row, ticket = self.next_row(ticket, p.release_zero)
            work.advance()
        return q, gate, dq_out, scores, m_weight, ticket, work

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
    def _direct_prime(self, stage, me, g, steep):
        weight = self._direct_weight(g, Float32(1.0), steep)
        for col in cutlass.range_constexpr(0, P, 8):
            raw = self.read_o(stage, me.tid, col, 8)
            self.write_o(1 - stage, me.tid, col, self._cg1_scale(raw, weight))

    @cute.jit
    def _row_dot_u(self, tmem, me, weight):
        """Publish preweighted X for MMA2; X stays leased through MMA3's exit-state dot."""
        tmem.access("u", write=True)
        addr = self.rowaddr(tmem, "u", me)
        for col in cutlass.range_constexpr(0, P, 32):
            raw = self.read_row("X", me.tid, col, 32)
            vals = self._cg1_scale(raw, weight)
            packed = [fp32_to_fp16(vals[i], vals[i + 1], dtype=self.io) for i in range(0, 32, 2)]
            tmem_st("32x32b", addr + col // 2, packed)
        cute.arch.fence_view_async_tmem_store()

    @cute.jit
    def _wide_factor(self, exponent):
        # A 128-term dot of finite FP32 operands spans at most [-298, 263] in log2.
        # Beyond +/-768 the FP32 result is already decided; keep the multiplier finite
        # so both zero dots and subnormal operand products can participate.
        bounded = cute.math.min(exponent, Float32(768.0), propagate_nan=True)
        return cute.math.exp2(Float64(cute.math.max(bounded, Float32(-768.0), propagate_nan=True)))

    @cute.jit
    def _wide_write_dot(self, addr, me, exponent):
        db = Float64(0.0)
        base = self.buffer("X").iterator.toint() + me.tid * P * 2
        for block in cutlass.range(P // 16, unroll=1):
            col = block * 16
            raw = tmem_ld("32x32b", 16, addr + col)
            for off in cutlass.range_constexpr(0, 16, 8):
                words = lds_v4(base + 2 * swizzle_xor_128b(me.tid, col + off))
                for i in cutlass.range_constexpr(4):
                    lo, hi = f16x2_to_f32(words[i], dtype=self.io)
                    db += Float64(lo) * Float64(raw[off + 2 * i])
                    db += Float64(hi) * Float64(raw[off + 2 * i + 1])
        return Float32(db * self._wide_factor(exponent))

    @cute.jit
    def _direct_inter(self, tmem, me, exponent, state_scale, decay, stepped):
        tmem.access("dv", read=True)
        addr = self.rowaddr(tmem, "dv", me)
        zero = opaque_f32_zero()
        db, w = (zero, zero), (zero, zero)
        inter = []
        for col in cutlass.range_constexpr(0, P, 16):
            raw = tmem_ld("32x32b", 16, addr + col)
            x = self.read_row("X", me.tid, col, 16)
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
                restored = self._wide_write_dot(addr, me, exponent)
                write_dot = restored if wide else write_dot
            cute.arch.fence_view_async_tmem_load()
        else:
            cute.arch.fence_view_async_tmem_load()
            write_dot = db[0] + db[1]
        return inter, write_dot, w[0] + w[1]

    @cute.jit
    def _direct_dk(self, tmem, me, stepped):
        tmem.access("dk", read=True, write=True)
        addr = self.rowaddr(tmem, "dk", me)
        for col in cutlass.range_constexpr(0, N, 16):
            raw = tmem_ld("32x32b", 16, addr + col)
            tmem_st("32x32b", addr + col, self._cg1_scale(raw, stepped))
        cute.arch.fence_view_async_tmem_store()

    @cute.jit
    def _direct_intra(self, tmem, me, stage, beta, inter, d, sig):
        tmem.access("dv", read=True)
        addr = self.rowaddr(tmem, "dv", me)
        if cutlass.const_expr(self.range_safe):
            m = self.tile("Mscale")[me.tid, 0]
            # The row exponent fits [-126, 126]; beta * 2**m may not.
            stepped = self._cg1_weight(m, beta, False)
        else:
            stepped = (beta, Float32(1.0))
        zero = opaque_f32_zero()
        db = (zero, zero)
        if cutlass.const_expr(self.range_safe and not self.row_dot):
            restored = zero
            # Mscale is zero for ordinary rows. Only normalized rows require the
            # FP64 dot, before dv_read returns these TMEM columns to MMA3.
            if cute.arch.vote_any_sync(m != 0.0):
                restored = self._wide_write_dot(addr, me, m)
        for col in cutlass.range_constexpr(0, P, 16):
            raw = tmem_ld("32x32b", 16, addr + col)
            if cutlass.const_expr(col + 16 == P):
                cute.arch.fence_view_async_tmem_load()
                SIG.before_sync_and_arrive(sig, "dv_read")
            if cutlass.const_expr(not self.row_dot):
                x = self.read_row("X", me.tid, col, 16)
                db = self._cg1_dot(db, x, raw)
            dx = self._cg1_scale(raw, stepped)
            if cutlass.const_expr(self.has_d):
                do = self.read_o(stage, me.tid, col, 16)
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
            self.write_row("DX", me.tid, col, dx)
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
        sig: Barriers,
    ):
        ph = (
            SIG.phases("o_done", "dq_read")
            if cutlass.const_expr(self.row_dot)
            else SIG.phases("o_done")
        )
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
                        have_ds = (
                            cutlass.Boolean(True) if cutlass.const_expr(self.has_seed) else rev > 0
                        )
                        gh = gate.wait()
                        g, beta = gh.data[me.tid, 0], gh.data[me.tid, 1]
                        if cutlass.const_expr(self.range_safe):
                            steep = is_steep(gh.data[me.tid, 2])
                        else:
                            steep = cutlass.Boolean(False)
                        xh = x.wait()
                        xh.access(read=True, by="threads")
                        if cutlass.const_expr(self.row_dot):
                            if have_ds:
                                ph = SIG.wait(sig, ph, "dq_read")
                                exponent = gh.data[TRAIN_B_T - 1, 0] - g
                                weight = self._direct_weight(exponent, beta, steep)
                                self._row_dot_u(tmem, me, weight)
                                SIG.before_sync_and_arrive(sig, "u_ready")
                            else:
                                ph = SIG.flip(ph, "dq_read")
                        oh = o.wait()
                        oh.access(read=True, by="threads")
                        ph = SIG.wait(sig, ph, "o_done")
                        with prime.produce():
                            self._direct_prime(oh.index, me, g, steep)

                        ph = SIG.wait(sig, ph, "du_ready")
                        zero = opaque_f32_zero()
                        inter, db_inter, w = [zero] * P, zero, zero
                        delta = gh.data[TRAIN_B_T - 1, 0] - g
                        stepped = (zero, Float32(1.0))
                        if have_ds:
                            state_scale = Float32(0.0)
                            if cutlass.const_expr(self.range_safe):
                                state_scale = self.tile("Scales")[2, 0]
                                delta += state_scale
                            decay = self._direct_weight(delta, Float32(1.0), steep)
                            stepped = self._direct_weight(delta, beta, steep)
                            inter, db_inter, w = self._direct_inter(
                                tmem, me, delta, state_scale, decay, stepped
                            )
                        if cutlass.const_expr(self.row_dot):
                            xh.release()
                        if cutlass.const_expr(self.scale_dq):
                            ph = SIG.wait(sig, ph, "dp_scale")
                        if have_ds:
                            if cutlass.const_expr(self.row_dot):
                                # MMA2 consumed U' already: restore only the dS/dR tile scales.
                                if cutlass.const_expr(self.range_safe):
                                    k = self.tile("Scales")[2, 0]
                                    if cutlass.const_expr(self.io is cutlass.Float16):
                                        k += log2_abs(self.tile("Scales")[0, 0])
                                    if k != 0.0:
                                        self._direct_dk(
                                            tmem, me, self._direct_weight(k, Float32(1.0), False)
                                        )
                            elif cutlass.const_expr(
                                self.range_safe and self.io is cutlass.Float16
                            ):
                                down = self.tile("Scales")[0, 0]
                                if down != 1.0:
                                    stepped = self._cg1_weight(delta + log2_abs(down), beta, steep)
                            if cutlass.const_expr(not self.row_dot):
                                self._direct_dk(tmem, me, stepped)
                        if cutlass.const_expr(self.scale_dk):
                            SIG.before_sync_and_arrive(sig, "dk_scaled")
                        else:
                            SIG.before_sync_and_arrive(sig, "dv_scaled")

                        ph = SIG.wait(sig, ph, "dv_ready")
                        with dx_out.produce() as dh:
                            dh.access(write=True, by="threads")
                            db_intra = self._direct_intra(tmem, me, oh.index, beta, inter, d, sig)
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
                row, ticket = self.next_row(ticket, p.release_zero)
            work.advance()
        return x, o, gate, prime, dx_out, ticket, work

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
    def _state_scale(self, values, me):
        down, k = Float32(1.0), Float32(0.0)
        if cutlass.const_expr(self.range_safe):
            peak = Float32(0.0)
            for v in values:
                peak = cute.arch.fmax(peak, cute.math.absf(v))
            peak = self._group_max(peak, self.tile("Max2"), self.cg2_sync, me)
            down, k = state_tile_scale(
                peak, 14 if cutlass.const_expr(self.io is cutlass.Float16) else 40
            )
        return down, k

    @cute.jit
    def _prepare_state(self, p, it, rev, gh, tmem, sig, me):
        addr = self.rowaddr(tmem, "ds", me)
        vals = [Float32(0.0)] * P
        if rev > 0:
            tmem.access("ds", read=True)
            vals = tmem_ld("32x32b", 32, addr) + tmem_ld("32x32b", 32, addr + 32)
            cute.arch.fence_view_async_tmem_load()
        elif cutlass.const_expr(self.has_seed):
            chunks = cute.ceil_div(it.batch_end - it.batch_start, TRAIN_B_T)
            if it.compute_end == chunks:
                vals = self._seed_row(p, it, me)
        down, k = self._state_scale(vals, me)
        staged = vals[:]
        if cutlass.const_expr(self.range_safe):  # noqa: SIM102
            if k != 0.0:
                for i in cutlass.range_constexpr(0, P, 2):
                    staged[i], staged[i + 1] = fmul2(vals[i], vals[i + 1], down, down)
        self.write_row("DS", me.tid, 0, staged)
        scales = self.tile("Scales")
        if me.tid == 0:
            scales[2, 0] = k
        cute.arch.fence_view_async_shared()
        SIG.before_sync_and_arrive(sig, "ds_smem")
        last = gh.data[TRAIN_B_T - 1, 0]
        if cutlass.const_expr(self.range_safe):
            decayed = scale_values(vals, carry_factors(last))
        else:
            gamma = cute.math.exp2(last, fastmath=True)
            decayed = []
            for i in cutlass.range_constexpr(0, P, 2):
                decayed += list(fmul2(vals[i], vals[i + 1], gamma, gamma))
        tmem.access("ds", write=True)
        tmem_st("32x32b", addr, decayed[:32])
        tmem_st("32x32b", addr + 32, decayed[32:])
        cute.arch.fence_view_async_tmem_store()
        SIG.before_sync_and_arrive(sig, "ds_scaled")
        state = self.tile("S")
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
                v = Float32(state[panel + i * 64 + swizzle_xor_128b(i, n), 0])
                big += Float64(vals[i]) * Float64(v)
            lo = Float32(big * self._wide_factor(last))
        else:
            for i in cutlass.range_constexpr(0, P, 2):
                v = Float32(state[panel + i * 64 + swizzle_xor_128b(i, n), 0])
                w = Float32(state[panel + (i + 1) * 64 + swizzle_xor_128b(i + 1, n), 0])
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
        sig: Barriers,
    ):
        return self._state_group(p, s, gate, dk_out, ticket, work, tmem, me, sig, None)

    @cute.jit
    def _state_group(self, p, s, gate, dk_out, ticket, work, tmem, me, sig, k):
        ph = Int32(0)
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
                        sh.access(read=True, by="threads")
                        rowdot = Float32(0.0)
                        has_state = (
                            cutlass.Boolean(True) if cutlass.const_expr(self.has_seed) else rev > 0
                        )
                        if has_state:
                            rowdot = self._prepare_state(p, it, rev, gh, tmem, sig, me)
                        sh.release()
                        gh.release()
                        rowdot = self._cg2_warp_sum(rowdot)
                        # MMA waits for the previous dk_read before issuing this ds_ready.
                        # Thus the last carry reader has retired before any warp reuses Dot2.
                        ph = SIG.wait(sig, ph, "ds_ready")
                        sums = self.tile("Dot2")
                        if me.lane == 0:
                            sums[me.warp, 0] = rowdot
                        self.cg2_sync.sync(aligned=True)
                        if me.tid == 0 and c < it.write_end:
                            p.carry[exit_slot_row(it.batch_start, it.batch, c), it.head] = (
                                sums[0, 0] + sums[1, 0]
                            ) + (sums[2, 0] + sums[3, 0])
                        if cutlass.const_expr(self.write_dstate):
                            dst = p.items[row, DSTATE_DST]
                            if (c == 0) & (dst >= 0):
                                # Retire the final dS read before dk_read lets the issuer
                                # overwrite it with an unseeded first chunk of another item.
                                tmem.access("ds", read=True)
                                vals = tmem_ld("32x32b", 64, self.rowaddr(tmem, "ds", me))
                                cute.arch.fence_view_async_tmem_load()
                                self._write_dstate(p, dst, it.head, me, vals)
                        ph = SIG.wait(sig, ph, "dk_ready")
                        if cutlass.const_expr(self.row_dot):
                            kh = k.wait()
                            kh.access(read=True, by="threads")
                        with dk_out.produce() as dh:
                            if cutlass.const_expr(self.store_bc):
                                dh.access(write=True, by="threads")
                            self._drain_key(p, it, c, sig, tmem, me)
                        if cutlass.const_expr(self.row_dot):
                            kh.release()
                if cutlass.const_expr(self.write_dstate):
                    dst = p.items[row, DSTATE_DST]
                    if (dst >= 0) & (it.write_start == 0) & (it.backward_chunks == 0):
                        vals = [Float32(0.0)] * P
                        if cutlass.const_expr(self.has_seed):
                            vals = self._seed_row(p, it, me)
                        self._write_dstate(p, dst, it.head, me, vals)
                row, ticket = self.next_row(ticket, p.release_zero)
            work.advance()
        if cutlass.const_expr(self.row_dot):
            return s, gate, dk_out, ticket, work, k
        return s, gate, dk_out, ticket, work

    @cute.kernel
    def kernel(self, operands, inputs, box, ck_box, ratio, units, bound, release_zero: Int32):
        layouts = {name: cute.make_layout(shape) for name, shape in self.tiles.items()}
        layouts.update({name: cute.make_layout((size, 1)) for name, size in self.scratch.items()})
        self.begin_roles(work=bound, layouts=layouts)
        self.run_roles(Params(*operands, *inputs, box, ck_box, ratio, units, release_zero))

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
            *make_ragged_tmas(
                cpasync.CopyBulkTensorTileS2GOp(), (dx,), box, slots, h, first_index=4
            ),
        )
        ck = cute.make_tensor(
            checkpoints.iterator, cute.select(checkpoints.layout, mode=[2, 3, 1, 0])
        )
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
            Int32(0),
        ).launch(**self.launch_config(bound), stream=stream)


class Mamba2RowDotBprop128(Mamba2Bprop128):
    """Recover decay gradients from the suffix of <C,dC> − <B,dB> and an exit-state dot.

    MMA2/6 contract narrowed U'/O' rather than X/O. CG1 releases X after the MMA3 exit dot.
    The exit-state dot is the inherited carry plus the sum of the inter-chunk write dots
    (in the dbeta argument). The row dots are saved in dg and w before narrowing dC/dB.
    """

    row_dot = True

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
        sig: Barriers,
        k: Consumer,
    ):
        return self._state_group(p, s, gate, dk_out, ticket, work, tmem, me, sig, k)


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
        fake_tma_slots(),
        Int32(1),
        opt_level=2,
        gpu_arch=get_compile_target().gpu_arch,
    )
