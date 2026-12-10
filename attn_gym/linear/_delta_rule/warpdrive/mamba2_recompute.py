# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Adapted from cudnn-frontend a2e1aec9, frost/kernel/mamba2_recompute_f16.py.

"""Recompute Mamba2 training checkpoints, affine summaries and direct prefill entries.

The checkpoint ABI is ``[T // 128 + sequences, H, P, N]`` in activation dtype (N contiguous).
``chunk_row(start, batch, c, 128)`` addresses the state *before* chunk c. Slack rows are not
written. With ``checkpoints=False`` there is no series or checkpoint staging tile. A chain
summary indexes outputs by the work item's piece (batch) slot: FP32 final update
``[pieces, H, P, N]`` from zero and FP32 log2 transition ``[pieces, H]``. An explicitly
scheduled empty piece writes the identity summary (zero update and zero log2 transition).
Only a direct prefix uses 64-token chunks: its 16-bit MMA writes narrow at the same points
as the prefill output scan. It reads the sequence seed at BATCH and writes the actual state
at FINAL_DST instead of an affine update. With checkpointing, the optional FP32 final state
is ``[sequences, H, P, N]``. Internally S is FP32 in TMEM, with the opposite orientation:
N=128 rows, P=64 columns. No scale accompanies a checkpoint.

Each item covers one head's forward chunk interval; only its write interval emits checkpoints.
The load warp (5) claims items, loads B (4 stages) for MMA and x (2 stages) for compute. Warp
4 transforms raw steps and scans log2 gates g (3 stages). Compute warps 0-3 optionally stage
one checkpoint tile for store warp 7, rescale S by split exp2(g[last]), and publish one SMEM
U' tile. Both walks apply ``x[j] * (dt[j] * exp2(g[last] - g[j]))``. Training splits an
out-of-range weight per token; the direct prefix uses the output scan's chunk-wide split.
Warp 6 issues the only MMA: ``S[N,P] += B.T @ U'``. Its completion licenses the next S read,
including across item boundaries. All five roles carry their epochs across scheduler claims.
"""

from dataclasses import dataclass

import cutlass
import torch
from cuda.bindings import driver as cuda
from cutlass import Float32, Int32, cute
from cutlass.cute.nvgpu import cpasync

from attn_gym._backends.arch import get_device_properties
from attn_gym.linear._delta_rule.wd_support import IO_DTYPE_NAMES, check_supplied_op
from attn_gym.warpdrive import (
    Barriers,
    Consumer,
    Local,
    OneShot,
    Producer,
    Ring,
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
    role,
)
from attn_gym.warpdrive.cache import (
    compile_tvm_ffi,
    get_compile_target,
    jit_cache,
    make_fake_strided_tensor,
)
from attn_gym.warpdrive.cache.target import compile_target_scope, detect_compile_target

from .common import (
    BOX,
    CUTE_DTYPES,
    FINAL_DST,
    IO_CUTE_DTYPES,
    STATE_NAMES,
    WORK_ITEM_FIELDS,
    chunk_row,
    chunk_series_rows,
)
from .contract import (
    dtype_name,
    resolve_tma_slots,
    validate_cuda_tensors,
    validate_disjoint_outputs,
    validate_head_groups,
    validate_mamba2_steps,
    validate_tensor,
    validate_work_table,
)
from .kda_common import lds_v4
from .mamba2_chunk128 import (
    TRAIN_B_T,
    N,
    P,
    carry_factors,
    claim_row,
    gate128,
    state_update_desc,
    tma_stage_boxes,
    validate_chunk128_int32,
    write_factors,
)
from .mamba2_decay import (
    NO_DT_LIMIT,
    SCAN_B_T,
    exp2_factors,
    raw_gate64,
    scale_values,
    step_name_suffix,
    write_weights,
)
from .ptx import (
    elect_sync,
    f16x2_to_f32,
    fmul2,
    fp32_to_fp16,
    shfl_idx,
    st_shared_v4,
    stmatrix,
    swizzle_xor_128b,
    tmem_ld,
    tmem_st,
)
from .ragged import (
    RaggedTma,
    fake_tma_slots,
    make_ragged_tmas,
    ragged_load_boxes,
    sequence_descriptors,
    smem_box,
    swizzled_box,
    tma_box_store,
    tma_slot_rows,
)
from .raw_signals import RawSignals
from .umma import SWIZZLE_128B, desc_opaque, mma_ss_op, smem_desc
from .work_item import WorkItem

K_STAGES, X_STAGES = 4, 2
# After the SCAN_B_T signed weights, the gate warp publishes two chunk-wide values.
PREFIX_LAST, PREFIX_SPLIT = SCAN_B_T, SCAN_B_T + 1
STATE = RawSignals(["state"])


@cute.jit
def state_halves(state_addr):
    """Read this warp's 32 rows as two groups of 16, in the fragments stmatrix transposes."""
    halves = [tmem_ld("16x256b", 8, state_addr + ((half * 16) << 16)) for half in range(2)]
    cute.arch.fence_view_async_tmem_load()
    return halves


@cute.jit
def checkpoint_tile(base, halves, tmem_row, lane, io: cutlass.Constexpr):
    """Narrow and transpose unscaled fragments to a P x N 16-bit checkpoint at SMEM base."""
    panel = base + (tmem_row // 64) * P * BOX * 2
    matrix = lane // 8
    for half in cutlass.range_constexpr(2):
        col = (tmem_row // 32 % 2) * 32 + half * 16 + (matrix % 2) * 8
        for c in cutlass.range_constexpr(4):
            row = (2 * c + matrix // 2) * 8 + lane % 8
            values = halves[half]
            words = [
                fp32_to_fp16(values[8 * c + 2 * i], values[8 * c + 2 * i + 1], dtype=io)
                for i in range(4)
            ]
            stmatrix(panel + 2 * (row * BOX + swizzle_xor_128b(row, col)), words, trans=True)


@cute.jit
def rescale_state(state_addr, halves, factors):
    for half in cutlass.range_constexpr(2):
        tmem_st("16x256b", state_addr + ((half * 16) << 16), scale_values(halves[half], factors))
    cute.arch.fence_view_async_tmem_store()


@cute.jit
def write_pair(lo, hi, weight, residual, split):
    """The two FP32 values of U' immediately before packing to the activation dtype."""
    lo, hi = fmul2(lo, hi, weight, weight)
    if split:
        lo, hi = fmul2(lo, hi, residual, residual)
        lo, hi = fmul2(lo, hi, residual, residual)
    return lo, hi


@cute.jit
def stage_update(x_base, u_base, step, delta, tid, io: cutlass.Constexpr):
    """Stage one 128-token training row per thread; each row selects its own weight split."""
    weight, residual, split = write_factors(step, delta)
    stage_weighted_row(x_base, u_base, weight, residual, split, tid, 0, P, io)


@cute.jit
def stage_prefix_update(x_base, u_base, weight, split, tid, io: cutlass.Constexpr):
    """Stage half a prefix row per thread using the gate warp's signed weight and chunk split."""
    token, col = tid % SCAN_B_T, (tid // SCAN_B_T) * (P // 2)
    stage_weighted_row(
        x_base, u_base, weight, cute.math.absf(weight), split, token, col, P // 2, io
    )


@cute.jit
def stage_weighted_row(
    x_base,
    u_base,
    weight,
    residual,
    split,
    token,
    col,
    width: cutlass.Constexpr,
    io: cutlass.Constexpr,
):
    for vector in cutlass.range_constexpr(width // 8):
        offset = (token * P + swizzle_xor_128b(token, col + 8 * vector)) * 2
        words = lds_v4(x_base + offset)
        result = []
        for i in cutlass.range_constexpr(4):
            lo, hi = f16x2_to_f32(words[i], dtype=io)
            lo, hi = write_pair(lo, hi, weight, residual, split)
            result.append(fp32_to_fp16(lo, hi, dtype=io))
        st_shared_v4(u_base + offset, result)


@dataclass(frozen=True)
class Params:
    b: RaggedTma
    x: RaggedTma
    checkpoint_atom: cute.CopyAtom | None
    checkpoints: cute.Tensor | None
    dt: cute.Tensor
    a: cute.Tensor
    bias: cute.Tensor | None
    seed: cute.Tensor | None
    final: cute.Tensor | None
    transition: cute.Tensor | None
    items: cute.Tensor
    count: cute.Tensor
    counter: cute.Tensor
    sB: cute.Tensor
    sX: cute.Tensor
    sU: cute.Tensor
    sCheckpoint: cute.Tensor | None
    box: cute.ComposedLayout
    state_box: cute.ComposedLayout | None
    group_size: Int32
    units: Int32


class Mamba2Recompute(WarpSpecialized):
    def __init__(
        self,
        dtype_name: str,
        *,
        state_dtype: str | None = None,
        final_state: bool = False,
        transition_out: bool = False,
        checkpoints: bool = True,
        has_bias: bool = False,
        dt_softplus: bool = False,
        dt_limit: tuple[float, float] = NO_DT_LIMIT,
        chunk_size: int = TRAIN_B_T,
    ):
        if chunk_size not in (SCAN_B_T, TRAIN_B_T):
            raise ValueError("chunk_size must be 64 or 128")
        self.direct_prefix = chunk_size == SCAN_B_T
        if self.direct_prefix and (checkpoints or transition_out or not final_state):
            raise ValueError("a 64-token prefix returns only its final state")
        self.chunk_size = chunk_size
        self.box_bytes = chunk_size * BOX * 2
        self.dtype_name, self.state_dtype = dtype_name, state_dtype
        if not (checkpoints or self.direct_prefix) and not (
            final_state and transition_out and state_dtype is None
        ):
            raise ValueError("an affine summary needs final_state, transition_out and no seed")
        self.final_state, self.transition_out = final_state, transition_out
        self.checkpoints = checkpoints
        self.has_bias, self.dt_softplus, self.dt_limit = has_bias, dt_softplus, dt_limit
        self.io = IO_CUTE_DTYPES[dtype_name]
        self.smem_plan = SmemPlan()

        def buf(name):
            return self.smem_plan.buffer(name, self.io, align=1024)

        self.k = Ring(K_STAGES, Tma(chunk_size * N * 2), Umma, buffer=buf("B"))
        self.v = Ring(X_STAGES, Tma(chunk_size * P * 2), Threads, buffer=buf("X"))
        self.u = Ring(1, Threads, Umma, commit_fence="smem_async", buffer=buf("U"))
        self.ck = Ring(
            1,
            Threads,
            Threads,
            commit_fence="smem_async" if checkpoints else None,
            buffer=buf("checkpoint") if checkpoints else None,
        )
        gate_shape = (SCAN_B_T + 2,) if self.direct_prefix else (TRAIN_B_T, 2)
        self.gate = Ring(3, Threads, Threads, payload=(Float32, gate_shape))
        self.ticket = Ring(2, Warps, Warps, payload=(Int32, (1,)))
        self.done = Barriers(1, counts=[1])
        # Only the first P columns hold state. Reserve the full Blackwell TMEM allotment
        # for this persistent CTA: a second CTA on its SM cannot acquire TMEM until teardown.
        self.tmem_plan = TmemPlan().region("state", P).region("reserved", 512 - P)
        self.work = WorkStream(schedule=OneShot(grid="1d"))

    def get_name(self) -> str:
        kind = "series" if self.checkpoints else "summary"
        if self.direct_prefix:
            kind = "prefix"
        step = step_name_suffix(self.has_bias, self.dt_softplus, self.dt_limit)
        return f"wd_mamba2_recompute_{kind}_{self.dtype_name}{step}"

    def tma_slot_rows(self, heads: int) -> int:
        return tma_slot_rows(2, self.chunk_size, heads)

    @cute.jit
    def next_row(self, ticket):
        with ticket.consume() as th:
            row = th.data[0]
        return row, ticket

    @role(warps=5, regs=40)
    @cute.jit
    def load(
        self, p: Params, *, k: Producer, v: Producer, ticket: Producer, work: WorkCursor, me: Local
    ):
        while work.valid:
            row, _, _ = work.item
            total = p.count[0]
            while row < total:
                k, v = self.load_item(p, WorkItem(p.items, row), k, v)
                row = claim_row(p.counter, p.units, me.lane)
                with ticket.produce() as th:
                    th.data[0] = row
            work.advance()
        cute.arch.griddepcontrol_launch_dependents()
        return k, v, ticket, work

    @cute.jit
    def load_item(self, p, it, k, v):
        if it.forward_chunks > 0:
            kb, vx = sequence_descriptors((p.b, p.x), it.batch_end, it.head, self.chunk_size)
            for c in cutlass.range(it.compute_start, it.write_end, unroll=1):
                start = it.batch_start + c * self.chunk_size
                rows = start, cutlass.min(it.batch_end - start, self.chunk_size)
                with k.produce() as kh:
                    kh.access(write=True, by="tma")
                    ragged_load_boxes(
                        p.b,
                        rows,
                        it.head // p.group_size,
                        tma_stage_boxes(p.sB, kh.index, p.box),
                        kh.barrier,
                        kb,
                    )
                with v.produce() as vh:
                    vh.access(write=True, by="tma")
                    ragged_load_boxes(
                        p.x,
                        rows,
                        it.head,
                        tma_stage_boxes(p.sX, vh.index, p.box),
                        vh.barrier,
                        vx,
                    )
        return k, v

    @role(warps=4, regs=40)
    @cute.jit
    def scan(self, p: Params, *, gate: Producer, ticket: Consumer, work: WorkCursor, me: Local):
        while work.valid:
            row, _, _ = work.item
            total = p.count[0]
            while row < total:
                gate = self.scan_item(p, WorkItem(p.items, row), gate, me)
                row, ticket = self.next_row(ticket)
            work.advance()
        return gate, ticket, work

    @cute.jit
    def scan_item(self, p, it, gate, me):
        bias = Float32(0.0)
        if cutlass.const_expr(self.has_bias):
            bias = p.bias[it.head]
        a = p.a[it.head]
        decay = Float32(0.0)
        for c in cutlass.range(it.compute_start, it.write_end, unroll=1):
            start = it.batch_start + c * self.chunk_size
            if cutlass.const_expr(self.direct_prefix):
                _, _, steps, g = raw_gate64(
                    p.dt, a, bias, start, it.batch_end, it.head, me.lane,
                    self.dt_softplus, self.dt_limit,
                )  # fmt: skip
                last = shfl_idx(g[1], 31)
                weights, split = write_weights(steps, [last - v for v in g])
                with gate.produce() as gh:
                    for stripe in cutlass.range_constexpr(SCAN_B_T // 32):
                        gh.data[me.lane + 32 * stripe] = weights[stripe]
                    if me.lane == 0:
                        gh.data[PREFIX_LAST] = last
                        gh.data[PREFIX_SPLIT] = split.to(Float32)
            else:
                steps, g, _ = gate128(
                    p.dt, a, bias, start, it.batch_end, it.head, me.lane,
                    self.dt_softplus, self.dt_limit,
                )  # fmt: skip
                with gate.produce() as gh:
                    for stripe in cutlass.range_constexpr(TRAIN_B_T // 32):
                        j = me.lane + 32 * stripe
                        gh.data[j, 0] = g[stripe]
                        gh.data[j, 1] = steps[stripe]
                if cutlass.const_expr(self.transition_out):
                    decay += shfl_idx(g[TRAIN_B_T // 32 - 1], 31)
        if cutlass.const_expr(self.transition_out):  # noqa: SIM102 (optional tensor)
            if (
                me.lane == 0
                and it.write_start == 0
                and it.write_end == cute.ceil_div(it.batch_end - it.batch_start, self.chunk_size)
            ):
                p.transition[it.batch, it.head] = decay
        return gate

    @role(warps=6, regs=40)
    @cute.jit
    def mma(
        self,
        p: Params,
        *,
        k: Consumer,
        u: Consumer,
        done: Barriers,
        ticket: Consumer,
        work: WorkCursor,
        tmem: Tmem,
    ):
        desc = state_update_desc(self.io, self.chunk_size)
        u_desc = desc_opaque(smem_desc(p.sU.iterator.toint(), self.box_bytes, 1024, SWIZZLE_128B))
        col = tmem.ptr("state").toint()
        issue = elect_sync()
        while work.valid:
            row, _, _ = work.item
            total = p.count[0]
            while row < total:
                k, u = self.mma_item(
                    p, WorkItem(p.items, row), k, u, done, tmem, desc, u_desc, col, issue
                )
                row, ticket = self.next_row(ticket)
            work.advance()
        return k, u, ticket, work

    @cute.jit
    def mma_item(self, p, it, k, u, done, tmem, desc: cutlass.Constexpr, u_desc, col, issue):
        for c in cutlass.range(it.compute_start, it.write_end, unroll=1):
            kh = k.wait()
            kh.access(read=True, by="umma")
            addr = p.sB.iterator.toint() + kh.index * self.chunk_size * N * 2
            k_desc = desc_opaque(smem_desc(addr, self.box_bytes, 1024, SWIZZLE_128B))
            uh = u.wait()
            uh.access(read=True, by="umma")
            tmem.access("state", read=True, write=True, by="umma")
            acc = c != it.compute_start
            if cutlass.const_expr(self.state_dtype is not None):
                acc = acc or it.compute_start == 0
            mma_ss_op(desc, k_desc, u_desc, col, acc, issue)
            if issue:
                STATE.commit(done, "state")
            uh.release()
            kh.release()
        return k, u

    @cute.jit
    def restage(self, p: Params, state_addr, ck, write, last, tmem, me):
        tmem.access("state", read=True, write=True)
        halves = state_halves(state_addr)
        if cutlass.const_expr(self.checkpoints):  # noqa: SIM102 (optional buffer)
            if write:
                with ck.produce() as ch:
                    ch.access(write=True, by="threads")
                    checkpoint_tile(
                        p.sCheckpoint.iterator.toint(), halves, me.tmem_row, me.lane, self.io
                    )
        factors = (
            exp2_factors(last) if cutlass.const_expr(self.direct_prefix) else carry_factors(last)
        )
        rescale_state(state_addr, halves, factors)
        return ck

    @role(warps=range(4), regs=256)
    @cute.jit
    def compute(
        self,
        p: Params,
        *,
        v: Consumer,
        u: Producer,
        gate: Consumer,
        ck: Producer,
        done: Barriers,
        ticket: Consumer,
        work: WorkCursor,
        tmem: Tmem,
        me: Local,
    ):
        ph = Int32(0)
        state_addr = ((me.tmem_row // 32 * 32) << 16) + tmem.ptr("state").toint()
        while work.valid:
            row, _, _ = work.item
            total = p.count[0]
            while row < total:
                v, u, gate, ck, ph = self.compute_item(
                    p, row, v, u, gate, ck, ph, done, state_addr, tmem, me
                )
                row, ticket = self.next_row(ticket)
            work.advance()
        return v, u, gate, ck, ticket, work

    @cute.jit
    def compute_item(self, p, row, v, u, gate, ck, ph, done, state_addr, tmem, me):
        it = WorkItem(p.items, row)
        seeded = cutlass.Boolean(False)
        if cutlass.const_expr(self.state_dtype is not None):
            seeded = it.compute_start == 0
            if seeded and it.forward_chunks > 0:
                tmem.access("state", write=True)
                for half in cutlass.range_constexpr(2):
                    vals = [
                        Float32(p.seed[it.batch, it.head, 32 * half + i, me.tmem_row])
                        for i in range(32)
                    ]
                    tmem_st("32x32b", state_addr + half * 32, vals)
                cute.arch.fence_view_async_tmem_store()
        for c in cutlass.range(it.compute_start, it.write_end, unroll=1):
            gh = gate.wait()
            last = (
                gh.data[PREFIX_LAST]
                if cutlass.const_expr(self.direct_prefix)
                else gh.data[TRAIN_B_T - 1, 0]
            )
            if c > it.compute_start:
                ph = STATE.wait(done, ph, "state")
            if c > it.compute_start or seeded:
                ck = self.restage(p, state_addr, ck, c >= it.write_start, last, tmem, me)
            elif cutlass.const_expr(self.checkpoints):  # noqa: SIM102 (optional buffer)
                if c >= it.write_start:
                    with ck.produce() as ch:
                        ch.access(write=True, by="threads")
                        base = p.sCheckpoint.iterator.toint()
                        for i in cutlass.range_constexpr(P * N * 2 // 16 // 128):
                            st_shared_v4(base + 16 * (me.tid + 128 * i), [Int32(0)] * 4)
            if cutlass.const_expr(self.direct_prefix):
                write_args = (gh.data[me.tid % SCAN_B_T], gh.data[PREFIX_SPLIT] != Float32(0.0))
            else:
                write_args = (gh.data[me.tid, 1], last - gh.data[me.tid, 0])
            gh.release()
            vh = v.wait()
            with u.produce() as uh:
                vh.access(read=True, by="threads")
                uh.access(write=True, by="threads")
                x_base = p.sX.iterator.toint() + vh.index * self.chunk_size * P * 2
                u_base = p.sU.iterator.toint()
                if cutlass.const_expr(self.direct_prefix):
                    stage_prefix_update(x_base, u_base, *write_args, me.tid, self.io)
                else:
                    stage_update(x_base, u_base, *write_args, me.tid, self.io)
            vh.release()
        if it.forward_chunks > 0:
            ph = STATE.wait(done, ph, "state")
        if cutlass.const_expr(self.direct_prefix):
            # A routed empty prefix still supplies its seed; -1 disables the store entirely.
            dst = p.items[row, FINAL_DST]
            if dst >= 0:
                self.store_final(p, it, dst, state_addr, tmem, me)
        elif cutlass.const_expr(self.final_state):
            chunks = cute.ceil_div(it.batch_end - it.batch_start, self.chunk_size)
            if it.write_end == chunks:
                self.store_final(p, it, it.batch, state_addr, tmem, me)
        return v, u, gate, ck, ph

    @cute.jit
    def store_final(self, p: Params, it, dst, state_addr, tmem, me):
        if it.forward_chunks > 0:
            tmem.access("state", read=True)
            for half in cutlass.range_constexpr(2):
                values = tmem_ld("32x32b", 32, state_addr + 32 * half)
                for i in cutlass.range_constexpr(32):
                    p.final[dst, it.head, 32 * half + i, me.tmem_row] = values[i]
            cute.arch.fence_view_async_tmem_load()
        else:
            for i in cutlass.range_constexpr(P):
                value = Float32(0.0)
                if cutlass.const_expr(self.state_dtype is not None):
                    value = Float32(p.seed[it.batch, it.head, i, me.tmem_row])
                p.final[dst, it.head, i, me.tmem_row] = value

    @role(warps=7, regs=40)
    @cute.jit
    def store(self, p: Params, *, ck: Consumer, ticket: Consumer, work: WorkCursor):
        while work.valid:
            row, _, _ = work.item
            total = p.count[0]
            while row < total:
                if cutlass.const_expr(self.checkpoints):
                    ck = self.store_item(p, WorkItem(p.items, row), ck)
                row, ticket = self.next_row(ticket)
            work.advance()
        if cutlass.const_expr(self.checkpoints):
            bulk_wait_group(0)
        return ck, ticket, work

    @cute.jit
    def store_item(self, p, it, ck):
        first = chunk_row(it.batch_start, it.batch, 0, self.chunk_size)
        for c in cutlass.range(
            cutlass.max(it.compute_start, it.write_start), it.write_end, unroll=1
        ):
            with ck.consume() as ch:
                ch.access(read=True, by="tma")
                for panel in cutlass.range_constexpr(N // BOX):
                    src = smem_box(
                        self.io,
                        p.sCheckpoint.iterator.toint() + panel * P * BOX * 2,
                        p.state_box,
                    )
                    dst = cute.local_tile(
                        p.checkpoints[None, None, it.head, first + c], (P, BOX), (0, panel)
                    )
                    tma_box_store(p.checkpoint_atom, src, dst)
                bulk_commit_group()
                bulk_wait_group(0, read=True)
        return ck

    @cute.kernel
    def kernel(self, operands, inputs, layouts, box, state_box, group_size, units, trace, bound):
        cute.arch.griddepcontrol_wait()
        self.begin_roles(work=bound, layouts=dict(zip(("B", "X", "U", "checkpoint"), layouts)))
        p = Params(
            *operands,
            *inputs,
            self.buffer("B"),
            self.buffer("X"),
            self.buffer("U"),
            self.buffer("checkpoint") if cutlass.const_expr(self.checkpoints) else None,
            box,
            state_box,
            group_size,
            units,
        )
        self.run_roles(p, trace_buffer=trace)

    @cute.jit
    def __call__(
        self,
        b,
        x,
        dt,
        a,
        bias,
        items,
        count,
        counter,
        checkpoints,
        slots,
        seed,
        final,
        transition,
        units: Int32,
        trace,
        stream: cuda.CUstream,
    ):
        heads = Int32(x.shape[1])
        box = swizzled_box(self.io, self.chunk_size, BOX)
        loads = make_ragged_tmas(
            cpasync.CopyBulkTensorTileG2SOp(cute.nvgpu.tcgen05.CtaGroup.ONE),
            (b, x),
            box,
            slots,
            heads,
        )
        ck_atom, ck_coord, state_box = None, None, None
        if cutlass.const_expr(self.checkpoints):
            state_box = swizzled_box(self.io, P, BOX)
            ck = cute.make_tensor(
                checkpoints.iterator, cute.select(checkpoints.layout, mode=[2, 3, 1, 0])
            )
            ck_atom, ck_coord = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(), ck, state_box, (P, BOX)
            )
        operands = (*loads, ck_atom, ck_coord)
        inputs = (dt, a, bias, seed, final, transition, items, count, counter)
        shapes = (
            (self.chunk_size * N, K_STAGES),
            (self.chunk_size * P, X_STAGES),
            (self.chunk_size * P, 1),
        )
        if cutlass.const_expr(self.checkpoints):
            shapes += ((P * N, 1),)
        layouts = tuple(cute.make_layout(shape) for shape in shapes)
        bound = self.work.bind((units, 1, 1))
        self.kernel.set_name_prefix(self.get_name())
        self.kernel(
            operands,
            inputs,
            layouts,
            box,
            state_box,
            heads // Int32(b.shape[1]),
            units,
            trace,
            bound,
        ).launch(**self.launch_config(bound), stream=stream, use_pdl=True)


@jit_cache
def compile_mamba2_recompute(op: Mamba2Recompute):
    """Only model/math and protocol choices specialize; work and tensor extents are symbolic."""
    t, h, g, batches, rows = (cute.sym_int() for _ in range(5))
    fake = make_fake_strided_tensor
    scalar = fake(Float32, (h,))
    state = (batches, h, P, N)
    final_shape = (cute.sym_int(), h, P, N) if op.direct_prefix else state
    return compile_tvm_ffi(
        op,
        fake(op.io, (t, g, N), stride_divisibility=8),
        fake(op.io, (t, h, P), stride_divisibility=8),
        fake(Float32, (t, h), contiguous_dim=None),
        scalar,
        scalar if op.has_bias else None,
        fake(Int32, (cute.sym_int(), WORK_ITEM_FIELDS)),
        fake(Int32, (cute.sym_int(),)),
        fake(Int32, (cute.sym_int(),)),
        fake(op.io, (rows, h, P, N), stride_divisibility=8) if op.checkpoints else None,
        fake_tma_slots(),
        fake(CUTE_DTYPES[op.state_dtype], state) if op.state_dtype else None,
        fake(Float32, final_shape) if op.final_state else None,
        fake(Float32, (batches, h)) if op.transition_out else None,
        Int32(1),
        fake(cutlass.Int64, (cute.sym_int(),)) if op.trace_backend == "globaltimer" else None,
        gpu_arch=get_compile_target().gpu_arch,
    )


def mamba2_recompute(
    b: torch.Tensor,
    x: torch.Tensor,
    dt: torch.Tensor,
    a: torch.Tensor,
    dt_bias: torch.Tensor | None,
    items: torch.Tensor,
    count: torch.Tensor,
    scheduler: torch.Tensor,
    checkpoints: torch.Tensor | None,
    *,
    num_sequences: int | None = None,
    state_in: torch.Tensor | None = None,
    final_state: torch.Tensor | None = None,
    transition_out: torch.Tensor | None = None,
    dt_softplus: bool = False,
    dt_limit: tuple[float, float] = NO_DT_LIMIT,
    op: Mamba2Recompute | None = None,
    max_ctas: int | None = None,
    tma_slots: torch.Tensor | None = None,
    trace: torch.Tensor | None = None,
) -> None:
    """Launch on a work table in the op's chunk units (device count, zeroed claim counter).

    Training can pass the already transformed FP32 steps: leave dt_bias=None, dt_softplus=False
    and dt_limit=(0, inf). The raw-step path applies the requested transform in the scan warp.

    A whole item optionally emits its summed log2 transition. To summarize a piece chain,
    supply each piece as its own sequence, no initial state, and request final_state and
    transition_out. Empty sequences omitted by a planner have no item, hence no stores.

    Checkpoint rows use the original sequence (or piece) indices, including empty ones. For
    a checkpoint-only launch, the default table capacity is one row per sequence and head
    (as reserved by the uncut and piece planners). A caller passing compacted rows or spare
    capacity must supply num_sequences, unless a per-sequence state or transition provides it.
    Output tensors must have disjoint storage from inputs, workspace and each other.
    """
    inputs = {
        "b": b,
        "dt": dt,
        "a": a,
        "dt_bias": dt_bias,
        "items": items,
        "count": count,
        "scheduler": scheduler,
        "state_in": state_in,
        "tma_slots": tma_slots,
        "trace": trace,
    }
    outputs = {
        "checkpoints": checkpoints,
        "final_state": final_state,
        "transition_out": transition_out,
    }
    validate_cuda_tensors(x, **inputs, **outputs)
    if b.dtype not in IO_DTYPE_NAMES:
        raise TypeError("b must be bf16 or fp16")
    t, h, _ = x.shape
    io = (dtype_name(b.dtype),)
    validate_tensor("b", b, (t, None, N), io, tma=True)
    validate_tensor("x", x, (t, h, P), io, tma=True)
    validate_head_groups(h, b.shape[1])
    validate_chunk128_int32(t, x, *inputs.values(), *outputs.values())
    validate_mamba2_steps(x, dt, a, dt_bias, dt_limit)
    validate_work_table(items, count, scheduler, min_rows=1)
    if num_sequences is not None and num_sequences < 0:
        raise ValueError("num_sequences must be nonnegative")
    batches = num_sequences
    for name, state, dtypes in (
        ("state_in", state_in, ("float32", "bfloat16")),
        ("final_state", final_state, ("float32",)),
    ):
        if state is not None:
            rows = (
                None if name == "final_state" and op is not None and op.direct_prefix else batches
            )
            validate_tensor(name, state, (rows, h, P, N), dtypes, align=state.element_size())
            batches = state.shape[0]
    if transition_out is not None:
        validate_tensor("transition_out", transition_out, (batches, h), ("float32",), align=4)
        batches = transition_out.shape[0]
    if checkpoints is not None:
        if batches is None:
            batches, extra_rows = divmod(items.shape[0], h)
            if extra_rows:
                raise ValueError("num_sequences is required for a nonstandard work table capacity")
        validate_tensor(
            "checkpoints",
            checkpoints,
            (None, h, P, N),
            io,
            tma=True,
            min_rows=chunk_series_rows(t, batches, TRAIN_B_T),
        )
    validate_disjoint_outputs((x, *inputs.values()), **outputs)
    config = {
        "dtype_name": IO_DTYPE_NAMES[b.dtype],
        "state_dtype": STATE_NAMES[state_in.dtype] if state_in is not None else None,
        "checkpoints": checkpoints is not None,
        "final_state": final_state is not None,
        "transition_out": transition_out is not None,
        "has_bias": dt_bias is not None,
        "dt_softplus": dt_softplus,
        "dt_limit": dt_limit,
    }
    if op is None:
        op = Mamba2Recompute.get_or_build(**config)
    else:
        check_supplied_op(op, config)
    tma_slots = resolve_tma_slots(tma_slots, op.tma_slot_rows(h), x.device)
    if max_ctas is None:
        max_ctas = get_device_properties(x.device).multi_processor_count
    if max_ctas < 1:
        raise ValueError("max_ctas must be positive")
    units = min(max_ctas, items.shape[0])
    with compile_target_scope(detect_compile_target(x.device.index)):
        compiled = compile_mamba2_recompute(op)
    compiled(
        b,
        x,
        dt,
        a,
        dt_bias,
        items,
        count,
        scheduler,
        checkpoints,
        tma_slots,
        state_in,
        final_state,
        transition_out,
        units,
        trace,
    )
