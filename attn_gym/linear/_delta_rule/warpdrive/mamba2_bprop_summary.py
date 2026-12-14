# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Reverse summary adapted from cudnn-frontend a2e1aec9, frost/kernel/mamba2_bprop_summary_f16.py.

"""Mamba2 reverse affine summary for a 128-token work table, N=128, P=64.

One CTA per (piece, head) walks its chunks backwards. For each chunk with inclusive
log2 decay prefixes ``g``, it computes one 128x64x128 MMA. In public P-major order:

    dS = 2**g[-1] * dS + (2**g[:, None] * dpre).T @ C

The carry is FP32 throughout; the only 16-bit intermediate is the weighted dpre tile.
To cover very large/small weights the tile has a common power-of-two scale, restored
*after* the MMA. Entries far below their tile maximum can still underflow on narrowing.
The forward piece summary supplies the same scalar log transition for the paired chain.

Each chunk exchanges one epoch on each edge (even a partial last chunk):

    load (9) -> C [TMA, 2] -----------------------> mma (10)
             -> dpre [TMA, 2] -> weight (0:4) -----> mma    (weighted dpre, separate SMEM)
    gate (8) -> prefixes -----> weight             -> state (weight scale and log decay)
    mma      -> chunk update [TMEM, 2] ------------> state (4:8)

The state role keeps its own register carry; the MMA never reads it. This separates
successive contractions, and a slot is free as soon as the state role loads it. There
are no aliased stages or nonstandard completion signals. Empty items do no exchanges
and return their seed (or zero).
"""

from dataclasses import dataclass

import cutlass
import torch
from cuda.bindings import driver as cuda
from cutlass import Float32, Int32, cute
from cutlass.cute.nvgpu import cpasync, tcgen05

from attn_gym.linear._delta_rule.wd_support import IO_DTYPE_NAMES, check_supplied_op
from attn_gym.warpdrive import (
    Consumer,
    LastEntry,
    Local,
    NamedBarrier,
    OneShot,
    Producer,
    Ring,
    SmemPlan,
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
    make_fake_strided_tensor,
)
from attn_gym.warpdrive.cache.target import compile_target_scope, detect_compile_target
from attn_gym.warpdrive.primitives.ragged_tma import (
    RaggedTma,
    make_fake_tma_slots,
    ragged_load_boxes,
    segment_descriptors,
    tma_slot_rows,
)
from attn_gym.warpdrive.primitives.tma_tiles import swizzled_box

from .common import BOX, COMPUTE_END, IO_CUTE_DTYPES, WORK_ITEM_FIELDS, WRITE_START
from .contract import (
    IO_DTYPES,
    dtype_name,
    resolve_tma_slots,
    validate_cuda_tensors,
    validate_disjoint_outputs,
    validate_head_groups,
    validate_mamba2_steps,
    validate_tensor,
)
from .mamba2_chunk128 import (
    TRAIN_B_T,
    N,
    P,
    carry_factors,
    gate128,
    state_update_desc,
    tma_stage_boxes,
    validate_chunk128_int32,
)
from .mamba2_decay import NO_DT_LIMIT, log2_abs, scale_pair, step_name_suffix
from .ptx import fadd2, fp32_to_fp16, st_shared_v4, swizzle_xor_128b, tmem_ld
from .ragged import make_ragged_tmas
from .umma import SWIZZLE_128B, desc_opaque, mma_ss, smem_desc
from .work_item import SummaryRows, chunk_rows

BOX_BYTES = TRAIN_B_T * BOX * 2
STAGES = 2


@dataclass(frozen=True)
class SummaryParams:
    c_load: RaggedTma
    dpre_load: RaggedTma
    dt: cute.Tensor
    a: cute.Tensor
    bias: cute.Tensor | None
    terminal: cute.Tensor | None
    update: cute.Tensor
    box: cute.ComposedLayout
    heads_per_group: Int32


class Mamba2BpropSummary(WarpSpecialized):
    def __init__(
        self,
        dtype_name: str,
        *,
        use_terminal: bool = False,
        has_bias: bool = False,
        dt_softplus: bool = False,
        dt_limit: tuple[float, float] = NO_DT_LIMIT,
    ):
        self.dtype_name = dtype_name
        self.io_dtype = IO_CUTE_DTYPES[dtype_name]
        self.use_terminal = use_terminal
        self.has_bias = has_bias
        self.dt_softplus, self.dt_limit = dt_softplus, dt_limit
        self.smem_plan = SmemPlan()
        prefix = self.smem_plan.buffer("Prefix", Float32)
        scales = self.smem_plan.buffer("Scales", Float32)
        c = self.smem_plan.buffer("C", self.io_dtype, align=1024)
        raw = self.smem_plan.buffer("Raw", self.io_dtype, align=1024)
        weighted = self.smem_plan.buffer("Weighted", self.io_dtype, align=1024)
        # Maxima shares the scales ring index. With STAGES >= 2, every warp must pass
        # the next chunk's weight_sync before it can overwrite a slot another warp is reading.
        self.smem_plan.buffer("Maxima", Float32)
        self.c = Ring(STAGES, Tma(2 * BOX_BYTES), Umma, buffer=c)
        self.raw = Ring(STAGES, Tma(BOX_BYTES), Threads, buffer=raw)
        self.weighted = Ring(STAGES, Threads, Umma, buffer=weighted)
        self.prefix = Ring(STAGES, Threads, Threads, buffer=prefix)
        self.scales = Ring(STAGES, Threads, Threads, buffer=scales)
        self.acc = Ring(STAGES, Umma, Threads, release_fence="tmem_load")
        self.weight_sync = NamedBarrier(threads=TRAIN_B_T)
        self.tmem_plan = TmemPlan().region("update", P, STAGES)
        self.work = WorkStream(mapping=SummaryRows(WRITE_START, COMPUTE_END), schedule=OneShot())

    def get_name(self) -> str:
        step = step_name_suffix(self.has_bias, self.dt_softplus, self.dt_limit)
        return f"wd_mamba2_bprop_summary128_{self.dtype_name}{step}"

    def tma_slot_rows(self, heads: int) -> int:
        return tma_slot_rows(2, TRAIN_B_T, heads)

    @role(warps=9)
    @cute.jit
    def load(self, p: SummaryParams, *, c: Producer, raw: Producer, work: WorkCursor):
        while work.valid:
            _, head, first, stop, start, end = work.item
            group = head // p.heads_per_group
            c_desc, raw_desc = segment_descriptors((p.c_load, p.dpre_load), end, head, stop > first)
            for r in cutlass.range(stop - first, unroll=1):
                rows = chunk_rows(start, end, stop - r - 1, TRAIN_B_T)
                with raw.produce() as h:
                    h.access(write=True, by="tma")
                    boxes = tma_stage_boxes(self.buffer("Raw"), h.index, p.box)
                    ragged_load_boxes(p.dpre_load, boxes, rows, (head,), h.barrier, raw_desc)
                with c.produce() as h:
                    h.access(write=True, by="tma")
                    boxes = tma_stage_boxes(self.buffer("C"), h.index, p.box)
                    ragged_load_boxes(p.c_load, boxes, rows, (group,), h.barrier, c_desc)
            work.advance()
        cute.arch.griddepcontrol_launch_dependents()
        return c, raw, work

    @role(warps=8)
    @cute.jit
    def gate(self, p: SummaryParams, *, prefix: Producer, work: WorkCursor, me: Local):
        while work.valid:
            _, head, first, stop, start, end = work.item
            a = p.a[head]
            bias = Float32(0.0)
            if cutlass.const_expr(self.has_bias):
                bias = p.bias[head]
            for r in cutlass.range(stop - first, unroll=1):
                token = start + (stop - r - 1) * TRAIN_B_T
                _, g, _ = gate128(p.dt, a, bias, token, end, head, me.lane, self.dt_softplus, self.dt_limit)
                with prefix.produce() as h:
                    for i in cutlass.range_constexpr(4):
                        h.data[me.lane + i * 32] = g[i]
            work.advance()
        return prefix, work

    @role(warps=range(4))
    @cute.jit
    def weight(
        self,
        p: SummaryParams,
        *,
        raw: Consumer,
        prefix: Consumer,
        weighted: Producer,
        scales: Producer,
        work: WorkCursor,
        me: Local,
    ):
        io = self.io_dtype
        maxima = self.buffer("Maxima")
        while work.valid:
            _, _, first, stop, _, _ = work.item
            for _ in cutlass.range(stop - first, unroll=1):
                gh = prefix.wait()
                exponent, carry = gh.data[me.tid], gh.data[TRAIN_B_T - 1]
                gh.release()
                rh = raw.wait()
                rh.access(read=True, by="threads")
                source = self.buffer("Raw").iterator + rh.index * TRAIN_B_T * P + me.tid * P
                values = cute.make_rmem_tensor(P, Float32)
                peak = Float32(0.0)
                for j in cutlass.range_constexpr(P // 8):
                    col = swizzle_xor_128b(me.tid, 8 * j)
                    vec = (
                        cute.make_tensor(
                            cute.make_ptr(
                                io,
                                (source + col).toint(),
                                cute.AddressSpace.smem,
                                assumed_align=16,
                            ),
                            cute.make_layout(8),
                        )
                        .load()
                        .to(Float32)
                    )
                    for k in cutlass.range_constexpr(8):
                        values[8 * j + k] = vec[k]
                        peak = cute.arch.fmax(peak, cute.math.absf(vec[k]))
                rh.release()
                # Reduce in log space: the weighted value itself may not fit even FP32
                # before normalizing the operand. A zero row cannot set the common scale.
                row_exp = log2_abs(peak) + exponent if peak != 0.0 else Float32(-float("inf"))
                warp_exp = cute.arch.warp_redux_sync(row_exp, "fmax")
                with scales.produce() as sh:
                    slot = sh.index
                    if me.lane == 0:
                        maxima[me.warp, slot] = warp_exp
                    self.weight_sync.sync(aligned=True)
                    peak_exp = cute.arch.fmax(
                        cute.arch.fmax(maxima[0, slot], maxima[1, slot]),
                        cute.arch.fmax(maxima[2, slot], maxima[3, slot]),
                    )
                    # Bring a large tile down only as far as necessary: normalizing it
                    # to unity can flush another row before that row contracts with C.
                    ceiling = 14 if cutlass.const_expr(io is cutlass.Float16) else 126
                    floor = -14 if cutlass.const_expr(io is cutlass.Float16) else -40
                    shift = Float32(0.0)
                    if peak_exp >= ceiling + 1:
                        shift = cute.math.floor(peak_exp) - Float32(ceiling)
                    if (peak_exp < floor) & (peak_exp != -float("inf")):
                        shift = cute.math.floor(peak_exp)
                        # When bringing a tiny tile *up*, leave room for a 128-term FP32
                        # sum even with C near BF16 max, before restoring the true scale.
                        if cutlass.const_expr(io is cutlass.BFloat16):
                            shift += Float32(TRAIN_B_T.bit_length())
                    if me.tid == 0:
                        sh.data[0], sh.data[1] = carry, shift
                    factors = carry_factors(exponent - shift if peak != 0.0 else Float32(0.0))
                    with weighted.produce() as wh:
                        wh.access(write=True, by="threads")
                        dest = self.buffer("Weighted").iterator + wh.index * TRAIN_B_T * P + me.tid * P
                        for j in cutlass.range_constexpr(P // 8):
                            words = []
                            for k in cutlass.range_constexpr(4):
                                idx = 8 * j + 2 * k
                                lo, hi = scale_pair(values[idx], values[idx + 1], factors)
                                words.append(fp32_to_fp16(lo, hi, dtype=io))
                            col = swizzle_xor_128b(me.tid, 8 * j)
                            st_shared_v4((dest + col).toint(), words)
            work.advance()
        return raw, prefix, weighted, scales, work

    @role(warps=10)
    @cute.jit
    def mma(
        self,
        p: SummaryParams,
        *,
        c: Consumer,
        weighted: Consumer,
        acc: Producer,
        tmem: Tmem,
        work: WorkCursor,
    ):
        desc = state_update_desc(self.io_dtype, TRAIN_B_T)
        while work.valid:
            _, _, first, stop, _, _ = work.item
            for _ in cutlass.range(stop - first, unroll=1):
                ch, wh = c.wait(), weighted.wait()
                ch.access(read=True, by="umma")
                wh.access(read=True, by="umma")
                ca = self.buffer("C").iterator.toint() + ch.index * 2 * BOX_BYTES
                wa = self.buffer("Weighted").iterator.toint() + wh.index * BOX_BYTES
                with acc.produce() as ah:
                    tmem.access("update", write=True, by="umma")
                    mma_ss(
                        desc,
                        desc_opaque(smem_desc(ca, BOX_BYTES, 1024, SWIZZLE_128B)),
                        desc_opaque(smem_desc(wa, BOX_BYTES, 1024, SWIZZLE_128B)),
                        tmem.ptr("update").toint() + ah.index * P,
                        cutlass.Boolean(False),
                    )
                wh.release()
                ch.release()
            work.advance()
        return c, weighted, acc, work

    @role(warps=range(4, 8))
    @cute.jit
    def state(
        self,
        p: SummaryParams,
        *,
        scales: Consumer,
        acc: Consumer,
        work: WorkCursor,
        tmem: Tmem,
        me: Local,
    ):
        lane0 = (32 * (me.tmem_row // 32)) << 16
        while work.valid:
            piece, head, first, stop, _, _ = work.item
            state = cute.make_rmem_tensor(P, Float32)
            for j in cutlass.range_constexpr(P):
                if cutlass.const_expr(self.use_terminal):
                    state[j] = p.terminal[piece, head, j, me.tid]
                else:
                    state[j] = Float32(0.0)
            for _ in cutlass.range(stop - first, unroll=1):
                with scales.consume() as sh:
                    decay, restore = carry_factors(sh.data[0]), carry_factors(sh.data[1])
                with acc.consume() as ah:
                    tmem.access("update", read=True)
                    col = lane0 + tmem.ptr("update").toint() + ah.index * P
                    for k in cutlass.range_constexpr(P // 32):
                        tile = tmem_ld("32x32b", 32, col + k * 32)
                        for j in cutlass.range_constexpr(0, 32, 2):
                            pos = k * 32 + j
                            lo, hi = scale_pair(state[pos], state[pos + 1], decay)
                            u0, u1 = scale_pair(tile[j], tile[j + 1], restore)
                            state[pos], state[pos + 1] = fadd2(lo, hi, u0, u1)
            for j in cutlass.range_constexpr(P):
                p.update[piece, head, j, me.tid] = state[j]
            work.advance()
        return scales, acc, work

    @cute.kernel
    def kernel(self, p: SummaryParams, bound):
        cute.arch.griddepcontrol_wait()
        self.begin_roles(
            work=bound,
            layouts={
                "Prefix": cute.make_layout((TRAIN_B_T, STAGES)),
                "Scales": cute.make_layout((2, STAGES)),
                "C": cute.make_layout((TRAIN_B_T * N, STAGES)),
                "Raw": cute.make_layout((TRAIN_B_T * P, STAGES)),
                "Weighted": cute.make_layout((TRAIN_B_T * P, STAGES)),
                "Maxima": cute.make_layout((4, STAGES)),
            },
        )
        self.run_roles(p)

    @cute.jit
    def __call__(
        self,
        c: cute.Tensor,
        dpre: cute.Tensor,
        dt: cute.Tensor,
        a: cute.Tensor,
        dt_bias: cute.Tensor | None,
        items: cute.Tensor,
        count: cute.Tensor,
        tma_slots: cute.Tensor,
        terminal: cute.Tensor | None,
        update: cute.Tensor,
        stream: cuda.CUstream,
    ):
        """Launch inside a chain bundle with an initialized 128-token device work table."""
        box = swizzled_box(self.io_dtype, TRAIN_B_T, BOX)
        c_load, dpre_load = make_ragged_tmas(
            cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE),
            (c, dpre),
            box,
            tma_slots,
            Int32(dt.shape[1]),
        )
        p = SummaryParams(
            c_load,
            dpre_load,
            dt,
            a,
            dt_bias,
            terminal,
            update,
            box,
            Int32(dt.shape[1]) // Int32(c.shape[1]),
        )
        limit = cute.make_tensor(count.iterator, cute.make_layout(1))
        bound = self.work.bind(items, limit=LastEntry(limit))
        self.kernel.set_name_prefix(self.get_name())
        self.kernel(p, bound).launch(**self.launch_config(bound), stream=stream, use_pdl=True)


@jit_cache
def compile_mamba2_bprop_summary(op: Mamba2BpropSummary):
    """Compile for dynamic token/slot counts, work capacity, heads and groups."""
    tokens, slots, heads, groups = (cute.sym_int() for _ in range(4))
    fake = make_fake_strided_tensor
    per_head = fake(Float32, (heads,))
    state_shape = (slots, heads, P, N)
    return compile_tvm_ffi(
        op,
        fake(op.io_dtype, (tokens, groups, N), stride_divisibility=8),
        fake(op.io_dtype, (tokens, heads, P), stride_divisibility=8),
        fake(Float32, (tokens, heads), contiguous_dim=None),
        per_head,
        per_head if op.has_bias else None,
        fake(Int32, (cute.sym_int(), WORK_ITEM_FIELDS)),
        fake(Int32, (1,)),
        make_fake_tma_slots(),
        fake(Float32, state_shape) if op.use_terminal else None,
        fake(Float32, state_shape),
        gpu_arch=get_compile_target().gpu_arch,
    )


def run_mamba2_bprop_summary(
    c: torch.Tensor,
    dpre: torch.Tensor,
    dt: torch.Tensor,
    a: torch.Tensor,
    dt_bias: torch.Tensor | None,
    items: torch.Tensor,
    count: torch.Tensor,
    update: torch.Tensor,
    *,
    terminal: torch.Tensor | None = None,
    dt_softplus: bool = False,
    dt_limit: tuple[float, float] = NO_DT_LIMIT,
    op: Mamba2BpropSummary | None = None,
    tma_slots: torch.Tensor | None = None,
) -> None:
    """Write the reverse state update to the FP32 ``update[slot,H,P,N]``.

    ``c[T,G,128]`` and the pre-gate cotangent ``dpre[T,H,64]`` share an I/O dtype. The
    work table supplies a single writer for each live (slot, head); unlisted slots are not
    touched. Terminal cotangents are indexed by that same slot. No host reads of the table.
    """
    inputs = {
        "dpre": dpre,
        "dt": dt,
        "a": a,
        "dt_bias": dt_bias,
        "items": items,
        "count": count,
        "tma_slots": tma_slots,
        "terminal": terminal,
    }
    validate_cuda_tensors(c, update=update, **inputs)
    validate_tensor("c", c, (None, None, N), IO_DTYPES, tma=True)
    tokens, groups, _ = c.shape
    validate_chunk128_int32(tokens, c, update, *inputs.values())
    validate_tensor("dpre", dpre, (tokens, None, P), (dtype_name(c.dtype),), tma=True)
    heads = dpre.shape[1]
    validate_head_groups(heads, groups)
    fp32 = ("float32",)
    validate_mamba2_steps(dpre, dt, a, dt_bias, dt_limit)
    validate_tensor("items", items, (None, WORK_ITEM_FIELDS), ("int32",), align=4, min_rows=1)
    validate_tensor("count", count, (1,), ("int32",), align=4)
    validate_tensor("update", update, (None, heads, P, N), fp32, align=4)
    if terminal is not None:
        validate_tensor("terminal", terminal, update.shape, fp32, align=4)
    validate_disjoint_outputs((c, *inputs.values()), update=update)
    config = {
        "dtype_name": IO_DTYPE_NAMES[c.dtype],
        "use_terminal": terminal is not None,
        "has_bias": dt_bias is not None,
        "dt_softplus": dt_softplus,
        "dt_limit": dt_limit,
    }
    if op is None:
        op = Mamba2BpropSummary.get_or_build(**config)
    else:
        check_supplied_op(op, config)
    tma_slots = resolve_tma_slots(tma_slots, op.tma_slot_rows(heads), c.device)
    with compile_target_scope(detect_compile_target(c.device.index)):
        compiled = compile_mamba2_bprop_summary(op)
    compiled(
        c,
        dpre,
        dt,
        a,
        dt_bias,
        items,
        count,
        tma_slots,
        terminal,
        update,
    )
