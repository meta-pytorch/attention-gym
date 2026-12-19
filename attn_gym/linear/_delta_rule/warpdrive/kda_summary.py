# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Derived from cudnn-frontend v1.30.0 (python/cudnn/linear_attention/frost/kernel/
# kda_summary_f16.py), rewritten by Attention Gym in 2026 on attn_gym.warpdrive roles and
# channels with CuTeDSL 4.6.2 APIs: one TMA descriptor per tensor replaces the per-piece
# descriptor arrays, and the zero-seeded H is the only form, its gate natural-log or the bounded gate
# of the optional fused input transforms (with an unrounded beta sigmoid and an eps-added K L2 norm).

"""KDA piece summaries (BT = 16, per-key-channel decay) for SM100.

Per (piece, head) work item, the state a piece produces from a zero seed (``H``, ``[d_v, d_k]``)
and its transition (``M``, ``[d_k, d_k]``), the two recurrences the piece chain composes::

    X_end = X_start @ M + H

Per chunk of 16 tokens and chain ``X`` in {H, M} (``g`` the in-chunk cumulative log2 gate per
key channel, ``S_X`` the fp32 state carried across chunks)::

    K_decay = K exp2(g)   K_inv = K exp2(-g)   K_restore = K exp2(g_last - g)
    L    = beta * strict_lower(K_decay K_inv^T)        T = (I + L)^-1  (16x16 blockwise, mma.sync)
    Y_H  = beta (V - K_decay S_H)                       Y_M = beta (0 - K_decay S_M)
    U_X  = T Y_X                                        S_X <- exp2(g_last) S_X + K_restore^T U_X

``H`` starts from zero (its first chunk has no ``K_decay S_H``); ``M`` starts from the identity
when the item starts at the piece's first chunk (``compute_start == 0``) and from zero
otherwise. Items are the first ``work_count[0]`` rows of the work table (``WORK_ITEM_FIELDS``;
``piece_chain`` builds it and zeroes the scheduler counter): chunks
``[compute_start, write_end)`` of the piece at tokens ``[batch_start, batch_end)``. The states
land at ``state_h[piece, head]`` and ``state_m[piece, head]`` when ``write_end`` is the piece's
last chunk; an empty piece writes ``H = 0`` and ``M = I``.

K/V/gate rows past a piece end load as zeros, by ragged TMA or, for 8-byte-aligned K/V,
``cp.async`` (``kda_projection``). Beta is zero there.

Roles (16 warps) and their handoffs, one epoch per chunk except for the per-item scheduler::

    load (14)         --raw: 8 x K,V,Gate-->           cg0, cg1
                      --beta: 8 x f32[16]-->           regmma, cg1
                      --sched: 8 x next item-->        every other role
    cg0 (0-3)         --kk: K_decay, K_inv-->          mma, regmma
                      --kr: K_restore-->               mma
                      --exchange: exp2(g) rows-->      cg1
    regmma (12, 15)   --tinv (alternating chunks)-->   mma (13)

The two cg1 warpgroups run the independent H (4-7) and M (8-11) recurrences in parallel.
Each owns both key halves, so it can start the next chunk as soon as its own update lands.
The TMEM recurrences of both chains between the MMA warp and the compute groups (fp16 state
operand halves, KS / U accumulators, Y / U operands, state-update completion) use
signal-only barriers (``tstate``, ``TSTATE_COUNTS``): every stage they guard is reused only after a
later handoff of the same recurrence, so a channel's reuse wait would only lengthen the
per-chunk critical path.
"""

from dataclasses import dataclass

import cutlass
import torch
from cuda.bindings import driver as cuda
from cutlass import Float32, Int32, cute
from cutlass.cute.nvgpu import cpasync, tcgen05

from attn_gym.linear._delta_rule.wd_support import HEAD_DIMS, standalone_dtype
from attn_gym.warpdrive import (
    Barriers,
    Consumer,
    Instance,
    Local,
    NamedBarrier,
    OneShot,
    PdlWait,
    Producer,
    Ring,
    RoleConfig,
    Sharing,
    SmemPlan,
    Tma,
    Tmem,
    TmemPlan,
    Umma,
    Warps,
    WarpSpecialized,
    WorkCursor,
    WorkStream,
    role,
)
from attn_gym.warpdrive.cache import (
    compile_tvm_ffi,
    jit_cache,
    make_fake_compact_tensor,
    make_fake_strided_tensor,
)
from attn_gym.warpdrive.primitives.ragged_tma import (
    RaggedTma,
    make_fake_tma_slots,
    new_tma_slots,
    ragged_load_boxes,
    tma_slot_rows,
)
from attn_gym.warpdrive.primitives.tma_tiles import (
    boxes_at,
    swizzled_box,
)

from .common import (
    BATCH,
    BATCH_END,
    BATCH_START,
    COMPUTE_START,
    CUTE_DTYPES,
    DSTATE_DST,
    FINAL_DST,
    HEAD,
    TORCH_NAMES,
    WORK_ITEM_FIELDS,
    WRITE_END,
)
from .common import KDA_B_T as B_T
from .contract import tma_divisibility
from .kda_common import (
    NO_INPUT_PREP,
    BoundedGate,
    InputPrep,
    OperandDtypes,
    as_i32,
    beta_padding,
    beta_residual,
    beta_weight,
    box128,
    check_operand_dtypes,
    decay_fragment_offsets,
    decay_stage_addresses,
    decay_tile,
    gate_fragment,
    gate_lane,
    gate_offset,
    invert_solve,
    l2_normalize,
    ldg_l2_f32,
    lds_f32,
    lds_v4,
    load_gate_prefix,
    load_v,
    mma_decay_16x16,
    next_tile,
    opaque_i32,
    operand_dtypes,
    pair_token,
    precision_suffix,
    solve_mma,
    solve_mma_desc,
    solve_tile_bytes,
    solve_tile_desc,
    solve_type,
    spin_wait,
    stage_u16,
    stage_y,
    store_gate_prefix,
    store_solve_tile,
    sts_f32,
    sts_tf32x8,
    swz32,
    umma_commit,
    warp_arrive,
)
from .kda_projection import Projection
from .ptx import (
    elect_sync,
    f16x2_to_f32,
    fmul2,
    fp32_to_fp16,
    ld_shared_f32,
    opaque_f32_zero,
    opaque_i32_zero,
    st_global_v,
    st_shared_v4,
    swizzle_xor_128b,
    tmem_ld,
    tmem_st,
)
from .ragged import make_ragged_tmas
from .umma import SWIZZLE_128B, MmaDesc, desc_opaque, instr_desc, mma_ts_op, smem_desc

RAW_STAGES = 8
SCHED_STAGES = 8
DECAY_STAGES = 2
INTER_STAGES = 2

# Per-chain TMEM handoffs. One warpgroup publishes each operand, the MMA warp each result.
# SIN_L/R: cg1 publishes the left half first so KS can start while it stages the right.
# KS / U: MMA commits the result; cg1 reads it before publishing YIN / UIN respectively.
# YIN / UIN: MMA reads Y for U and U for the state update. The next stores follow U / SACC.
# SACC: the update waits for UIN (including state decay); cg1 waits before reading the
# updated state for either the next SIN_L/R or the final store.
SIN_L, SIN_R, KS, U, YIN, UIN, SACC = range(7)
TSTATE_COUNTS = (4, 4, 1, 1, 4, 4, 1)
H, M = 0, len(TSTATE_COUNTS)


@dataclass(frozen=True)
class KdaSummaryParams:
    k_load: RaggedTma | cute.Tensor
    v_load: RaggedTma | cute.Tensor | None  # None when transition_only
    g_load: RaggedTma
    box_io: cute.ComposedLayout  # one 16 x 64 16-bit swizzled box
    box_g: cute.ComposedLayout  # one 16 x 128-byte gate box
    beta: cute.Tensor  # (token, head)
    bounded_gate: BoundedGate | None
    state_h: cute.Tensor | None  # (piece, head, d_v, d_k) fp32; None when transition_only
    state_m: cute.Tensor  # (piece, head, d_k, d_k) fp32
    work_items: cute.Tensor  # (rows, WORK_ITEM_FIELDS)
    work_count: cute.Tensor  # (1,)
    scheduler: cute.Tensor  # (>= 1,) zeroed ticket counter
    k_ratio: Int32  # heads per k / v head
    v_ratio: Int32
    s_k: Int32  # SMEM byte addresses of the buffers (stage 0)
    s_v: Int32
    s_g: Int32
    s_kdecay: Int32
    s_krestore: Int32
    s_kinv: Int32  # fp32 (tf32) under tf32 decay products
    s_tinv: Int32
    s_beta: Int32


class KdaSummary(WarpSpecialized):
    """Warpdrive KDA piece summaries for ``io`` fp16/bf16 operands and an fp32 or ``io`` gate;
    fp32 ``H`` and ``M``.
    ``fastmath=False`` exponentiates the gates with the non-flushing ``exp2`` and reciprocal.
    Use the forward's decay dtype for KK and its solve dtype for the inverse and Y. The
    state update reads U in the input dtype. ``transition_only`` runs only the M chain (a
    backward handed the pieces' entry states needs no H); its M has the bits of the full one.
    ``input_prep`` selects the fused input transforms (NOTE [Fused input prep] in kda_common)."""

    def __init__(
        self,
        io: str,
        gate: str,
        d_k: int,
        d_v: int,
        num_ctas: int,
        fastmath: bool = True,
        *,
        precision: OperandDtypes,
        beta_dtype: str | None = None,
        transition_only: bool = False,
        skip_edges: tuple[bool, bool] = (False, False),
        input_prep: InputPrep = NO_INPUT_PREP,
        projection: Projection = Projection.TMA,
    ):
        if d_k not in HEAD_DIMS or d_v not in HEAD_DIMS:
            raise ValueError(f"the KDA summary serves d_k, d_v in {HEAD_DIMS}, got {d_k}, {d_v}")
        self.transition_only = transition_only
        self.skip_first, self.skip_last = skip_edges
        if gate not in ("fp32", io):
            raise ValueError(f"the gate must be fp32 or the io dtype, got {gate}")
        check_operand_dtypes(io, precision)
        self.io, self.gate, self.d_k, self.d_v, self.num_ctas = io, gate, d_k, d_v, num_ctas
        self.fastmath = fastmath
        self.input_prep = input_prep
        self.projection = projection
        self.precision = precision
        # Standalone compiles read these; a bundle's host passes its own tensors (None).
        self.beta_dtype = beta_dtype
        self.io_dtype = CUTE_DTYPES[io]
        self.gate_dtype = CUTE_DTYPES[gate]
        # KK from tf32 decay tiles (NOTE [TF32 decay operands] in ``kda_common``).
        self.tf32_decay = precision.decay_dtype == "tf32"
        self.decay_t = Float32 if self.tf32_decay else self.io_dtype
        # T^-1 and Y operand dtype, as in the forward (NOTE [KDA operand precision]).
        self.solve_type = solve_t = solve_type(precision)
        # An fp32 gate is exchanged in place (exp2 prefixes over the raw gate stage); a 16-bit
        # gate exchanges through its own 4-stage fp32 buffer.
        self.ex_stages = RAW_STAGES if gate == "fp32" else 4
        io_t, f32 = self.io_dtype, Float32
        plan = self.smem_plan = SmemPlan()
        sched_buf = plan.buffer("Ticket", Int32)
        buf = {
            "Kdecay": plan.buffer("Kdecay", io_t, align=1024),
            "Krestore": plan.buffer("Krestore", io_t, align=1024),
            "Tinv": plan.buffer("Tinv", solve_t, align=1024),
            "K": plan.buffer("K", io_t, align=1024),
        }
        if not transition_only:  # M's update has no value term
            buf["V"] = plan.buffer("V", io_t, align=1024)
        buf["Gate"] = plan.buffer("Gate", self.gate_dtype, align=1024)
        if gate != "fp32":
            buf["Exchange"] = plan.buffer("Exchange", f32, align=1024)
        buf["Kinv"] = plan.buffer("Kinv", self.decay_t, align=1024)
        if self.tf32_decay:
            buf["Kdecay32"] = plan.buffer("Kdecay32", f32, align=1024)
        buf["Beta"] = plan.buffer("Beta", f32, align=16)
        self.buf = buf
        io_b = io_t.width // 8
        v_bytes = 0 if transition_only else d_v * io_b
        kv_bytes = d_k * io_b + v_bytes if projection.tma else 0
        raw_bytes = B_T * (kv_bytes + d_k * (self.gate_dtype.width // 8))
        # The TMA check reports raw unverified: it cannot follow the per-item domain_offset views.
        self.raw = Ring(
            RAW_STAGES,
            Tma(raw_bytes),
            {"cg0": Warps, "cg1": Warps},
            override=projection.override,
            buffer={k: buf[k] for k in ("K", "V", "Gate") if k in buf},
        )
        self.exchange = Ring(self.ex_stages, Warps, Warps, buffer=buf.get("Exchange"))
        self.beta = Ring(RAW_STAGES, Warps, Warps, buffer=buf["Beta"])
        self.sched = Ring(SCHED_STAGES, Warps, Warps, buffer=sched_buf)
        smem_commit = "smem_async"  # generic SMEM stores, then tcgen05.mma reads
        # kk and tinv waits spin (the upstream waits): same median as suspend, without its
        # occasional +7% outlier launches.
        self.kk = Ring(
            DECAY_STAGES,
            Warps,
            {"mma": Umma, "regmma": Warps},
            wait="spin",
            commit_fence=smem_commit,
            buffer={k: buf[k] for k in ("Kdecay", "Kinv", "Kdecay32") if k in buf},
        )
        self.kr = Ring(
            DECAY_STAGES,
            Warps,
            Umma,
            commit_fence=smem_commit,
            buffer=buf["Krestore"],
        )
        self.tinv = Ring(
            INTER_STAGES,
            Warps,
            Umma,
            producer_sharing=Sharing.ROUND_ROBIN,
            wait="spin",
            commit_fence=smem_commit,
            buffer=buf["Tinv"],
        )
        self.tstate = Barriers(2 * len(TSTATE_COUNTS), counts=list(TSTATE_COUNTS) * 2)
        self.prefix_ready = NamedBarrier(threads=128)
        # M alone takes the idle H warpgroup's registers; at 144 it spills on SM107.
        self.roles = {"cg1": RoleConfig(range(8, 12), regs=208)} if transition_only else {}
        tmem_plan = TmemPlan()
        for _, chain in self.chain_names():
            (
                tmem_plan.region(f"state_{chain}", d_k)
                .region(f"sin_{chain}", d_k // 2)
                .region(f"ks_{chain}", B_T)
                .region(f"u_{chain}", B_T)
                .region(f"yin_{chain}", B_T * solve_t.width // 32)  # 16- or 32-bit
                .region(f"uin_{chain}", B_T // 2)
            )
        self.tmem_plan = tmem_plan
        self.work = WorkStream(schedule=OneShot(grid="1d"), ready=PdlWait())
        # MMA geometry per chain (M = d_v rows for H, d_k for M): KS (TMEM state operand x
        # K_decay), U (TMEM Y x the 16 x 16 T_inv tile), the state update (TMEM U x MN-major
        # K_restore).
        self.ks_desc, self.t_desc, self.kr_desc = {}, {}, {}
        for chain, rows in ((H, d_v), (M, d_k)):
            acc_idesc = instr_desc(f32, io_t, io_t, m=rows, n=B_T)
            self.ks_desc[chain] = MmaDesc(M=rows, N=B_T, K=d_k, bpe_a=2, bpe_b=2, idesc=acc_idesc)
            self.t_desc[chain] = solve_mma_desc(rows, solve_t)
            self.kr_desc[chain] = MmaDesc(
                M=rows,
                N=d_k,
                K=B_T,
                bpe_a=2,
                bpe_b=2,
                btranspose=True,
                idesc=instr_desc(f32, io_t, io_t, m=rows, n=d_k, b_mn_major=True),
            )

    def tma_slot_rows(self, heads: int) -> int:
        """Rows of the TMA slot buffer: K, V and gate, keyed by head."""
        return tma_slot_rows(3, B_T, heads)

    def chain_names(self) -> tuple[tuple[int, str], ...]:
        """``(tstate offset, TMEM region suffix)`` of each chain this summary runs."""
        return ((M, "m"),) if self.transition_only else ((H, "h"), (M, "m"))

    def get_name(self) -> str:
        name = f"wd_kda_summary_{self.io}_g{self.gate}_k{self.d_k}_v{self.d_v}"
        name += "_m" if self.transition_only else ""
        name += "_skip_first" if self.skip_first else ""
        name += "_skip_last" if self.skip_last else ""
        name += precision_suffix(self.io, self.precision)
        return (name if self.fastmath else f"{name}_nofm") + self.input_prep.suffix() + self.projection.suffix

    # ---- work decode -------------------------------------------------------------------

    @cute.jit
    def item(self, params: KdaSummaryParams, tile):
        """``(piece, head, write_end, compute_start, batch_start, seqlen)`` of work row
        ``tile``."""
        row = params.work_items
        start = row[tile, BATCH_START]
        begin, end = row[tile, COMPUTE_START], row[tile, WRITE_END]
        # A dead endpoint is a nonempty piece with no chunk work, not an empty sequence
        # (which would write an identity). Every role takes its trip count from this interval.
        if cutlass.const_expr(self.skip_first):
            end = begin if row[tile, DSTATE_DST] >= 0 else end
        if cutlass.const_expr(self.skip_last):
            end = begin if row[tile, FINAL_DST] >= 0 else end
        return (
            row[tile, BATCH],
            row[tile, HEAD],
            end,
            begin,
            start,
            row[tile, BATCH_END] - start,
        )

    # ---- load (warp 14): beta one chunk ahead, K/Gate/V TMA, next item -------------------

    @role(warps=14, regs=56)
    @cute.jit
    def load(
        self,
        params: KdaSummaryParams,
        *,
        raw: Producer,
        beta: Producer,
        sched: Producer,
        work: WorkCursor,
        me: Local,
    ):
        lane = me.lane
        while work.valid:
            unit, _, _ = work.item
            total = params.work_count[0]
            tile = Int32(unit)
            while tile < total:
                fields = self.item(params, tile)
                raw, beta = self.load_item(params, fields, raw, beta, lane)
                with sched.produce() as sh:
                    if elect_sync():
                        sh.data[0] = Int32(self.num_ctas) + cute.arch.atomic_add(
                            params.scheduler.iterator.llvm_ptr,
                            Int32(1),
                            sem="relaxed",
                            scope="gpu",
                        )
                    cute.arch.sync_warp()
                    tile = sh.data[0]
            work.advance()
        cute.arch.griddepcontrol_launch_dependents()
        return raw, beta, sched, work

    @cute.jit
    def beta_row(self, params, start, seqlen, head, chunk, lane):
        """Lane ``lane``'s raw beta of ``chunk`` as fp32 (``beta_padding`` past the piece end and
        on lanes past the chunk), loaded through L2 only (``ldg_l2_f32``)."""
        value = beta_padding(self.input_prep.beta_sigmoid, Float32)
        token = chunk * B_T + lane
        if lane < B_T and token < seqlen:
            beta = params.beta
            addr = (beta.iterator + beta.layout((start + token, head))).toint()
            value = ldg_l2_f32(addr, beta.element_type)
        return value

    @cute.jit
    def load_item(self, params, fields, raw, beta, lane):
        """Beta (one chunk ahead) and the K, Gate and V boxes of every chunk of one item."""
        _p, head, write_end, compute_start, start, seqlen = fields
        head_k = head // params.k_ratio
        head_v = head // params.v_ratio
        loads = (params.k_load, params.g_load)
        if cutlass.const_expr(not self.transition_only):
            loads = (*loads, params.v_load)
        descs = self.projection.descriptors(loads, start + seqlen, head, write_end > compute_start)
        carry = self.beta_row(params, start, seqlen, head, compute_start, lane)
        for chunk in cutlass.range(compute_start, write_end, 1, unroll=1):
            weight = beta_weight(carry, self.input_prep.beta_sigmoid, self.fastmath)
            with beta.produce() as bh:
                bh.access(write=True, by="threads")
                if lane < B_T:
                    sts_f32(params.s_beta + bh.index * (B_T * 4) + 4 * lane, weight)
            carry = self.beta_row(params, start, seqlen, head, chunk + 1, lane)
            rows = (start + chunk * B_T, cutlass.min(seqlen - chunk * B_T, B_T))
            raw = self.load_chunk(params, raw, rows, head_k, head_v, head, descs)
        return raw, beta

    @cute.jit
    def load_chunk(self, params, raw, rows, head_k, head_v, head, descs):
        """Load one chunk's K, Gate and V boxes (tokens ``rows = (token, valid)``, zero past
        them) into one ``raw`` stage through the item's ``descs`` (no V when
        ``transition_only``)."""
        k_desc, g_desc = descs[:2]
        io, io_b = self.io_dtype, self.io_dtype.width // 8
        g_cols = 128 // (self.gate_dtype.width // 8)
        with raw.produce() as h:
            h.access("K", write=True, by="tma" if self.projection.tma else "threads")
            if cutlass.const_expr(not self.transition_only):
                h.access("V", write=True, by="tma" if self.projection.tma else "threads")
            h.access("Gate", write=True, by="tma")
            k_stage = h.index * (self.d_k * B_T * io_b)
            k_boxes = boxes_at(io, params.s_k + k_stage, params.box_io, self.d_k // 64)
            self.projection.load_boxes(params.k_load, k_boxes, rows, head_k, h.barrier, k_desc)
            g_stage = h.index * (self.d_k * B_T * (self.gate_dtype.width // 8))
            g_boxes = boxes_at(self.gate_dtype, params.s_g + g_stage, params.box_g, self.d_k // g_cols)
            ragged_load_boxes(params.g_load, g_boxes, rows, (head,), h.barrier, g_desc)
            if cutlass.const_expr(not self.transition_only):
                v_stage = h.index * (self.d_v * B_T * io_b)
                v_boxes = boxes_at(io, params.s_v + v_stage, params.box_io, self.d_v // 64)
                self.projection.load_boxes(params.v_load, v_boxes, rows, head_v, h.barrier, descs[2])
            self.projection.arrive(h.barrier)
        return raw

    # ---- compute group 0 (warps 0-3): gate scan and decay operands -----------------------

    @role(warps=range(4), regs=168)
    @cute.jit
    def cg0(
        self,
        params: KdaSummaryParams,
        *,
        raw: Consumer,
        exchange: Producer,
        kk: Producer,
        kr: Producer,
        sched: Consumer,
        work: WorkCursor,
        me: Local,
    ):
        lane, warp = me.lane, me.warp
        d_k = self.d_k
        channel_rows = d_k // 4
        if cutlass.const_expr(channel_rows < 32):
            channel = warp * channel_rows + lane % channel_rows
        else:
            channel = warp * 32 + lane
        segment = channel // 32
        seg_base = segment * (B_T * 32)
        col = channel - segment * 32
        prefix_offsets = [opaque_i32(seg_base + swizzle_xor_128b(j ^ segment, col, 4)) for j in range(8)]
        if cutlass.const_expr(self.gate == "fp32"):
            gate_offsets = [opaque_i32(seg_base + swizzle_xor_128b(j, col, 4)) for j in range(8)]
        else:
            raw_seg = channel // 64
            raw_col = channel - raw_seg * 64
            gate_offsets = [opaque_i32(raw_seg * (B_T * 64) + swizzle_xor_128b(j, raw_col, 2)) for j in range(8)]
        decay_row = warp * 4 + lane // 8
        lane_in_row = lane - (lane // 8) * 8
        while work.valid:
            unit, _, _ = work.item
            total = params.work_count[0]
            tile = Int32(unit)
            while tile < total:
                _p, head, write_end, compute_start, _s, seqlen = self.item(params, tile)
                gate = gate_lane(params.bounded_gate, head, channel)
                for chunk in cutlass.range(compute_start, write_end, unroll=1):
                    raw, exchange, kk, kr = self.cg0_chunk(
                        params,
                        raw,
                        exchange,
                        kk,
                        kr,
                        chunk * B_T,
                        seqlen,
                        lane,
                        decay_row,
                        lane_in_row,
                        prefix_offsets,
                        gate_offsets,
                        seg_base,
                        segment,
                        col,
                        gate,
                    )
                sched, tile = next_tile(sched)
            work.advance()
        return raw, exchange, kk, kr, sched, work

    @cute.jit
    def cg0_chunk(
        self,
        params,
        raw,
        exchange,
        kk,
        kr,
        chunk_start,
        seqlen,
        lane,
        decay_row,
        lane_in_row,
        prefix_offsets,
        gate_offsets,
        seg_base,
        segment,
        col,
        gate,
    ):
        io = self.io_dtype
        d_k = self.d_k
        dk_halves = d_k // 64
        rh = raw.wait()
        rh.access("K", read=True, by="threads")
        rh.access("Gate", read=True, write=self.gate == "fp32", by="threads")
        g_stage_bytes = d_k * B_T * (self.gate_dtype.width // 8)
        s_gate = params.s_g + rh.index * g_stage_bytes
        # ---- gate prefix scan (log2 domain), exp2 -------------------------------------------
        g, ragged = load_gate_prefix(s_gate, gate_offsets, chunk_start, seqlen, self.gate_dtype, self.fastmath, gate)
        ex = exchange.acquire()
        if cutlass.const_expr(self.gate == "fp32"):
            s_ex = s_gate  # in place over this raw gate stage
        else:
            s_ex = ex.view(write=True, read=True).iterator.toint()
        store_gate_prefix(s_ex, g, lane, segment, seg_base, col, prefix_offsets, d_k)
        self.prefix_ready.sync(aligned=True)

        # ---- raw K rows (zeroed past the piece end), exp2(g) of the row ----------------------
        k_stage = rh.index * (d_k * B_T * 2)
        k_words = []
        row_valid = chunk_start + decay_row < seqlen
        for half in cutlass.range_constexpr(dk_halves):
            kw = lds_v4(params.s_k + k_stage + 2 * box128(decay_row, half * 64 + lane_in_row * 8))
            if ragged:
                for i in cutlass.range_constexpr(4):
                    kw[i] = kw[i] if row_valid else Int32(0)
            k_words += kw
        raw_k = []
        for i in cutlass.range_constexpr(dk_halves * 4):
            lo, hi = f16x2_to_f32(k_words[i], dtype=io)
            raw_k += [lo, hi]
        if cutlass.const_expr(self.input_prep.qk_l2norm):
            raw_k = l2_normalize(raw_k)
        exp_g = []
        for half in cutlass.range_constexpr(dk_halves):
            exp_g += gate_fragment(s_ex, decay_row, half * 64 + lane_in_row * 8)

        # ---- K decay / K inv / K restore ---------------------------------------------------
        kd_pack, ki_pack, kr_pack, kd32, ki32 = decay_tile(
            raw_k, exp_g, s_ex, lane_in_row, io, self.tf32_decay, self.fastmath
        )
        ex.commit()
        kh = kk.acquire()
        kh.access("Kdecay", write=True, by="threads")
        if cutlass.const_expr(self.tf32_decay):
            tiles32 = [
                (kh.view(name, write=True).iterator.toint(), vals)
                for name, vals in (("Kinv", ki32), ("Kdecay32", kd32))
            ]
        else:
            kh.access("Kinv", write=True, by="threads")
        decay_stage = kh.index * (d_k * B_T * 2)
        for half in cutlass.range_constexpr(dk_halves):
            off = decay_stage + 2 * box128(decay_row, half * 64 + lane_in_row * 8)
            if cutlass.const_expr(self.tf32_decay):
                for base, vals in tiles32:
                    sts_tf32x8(
                        base,
                        decay_row,
                        half * 64 + lane_in_row * 8,
                        vals[8 * half : 8 * half + 8],
                        d_k,
                    )
            else:
                st_shared_v4(params.s_kinv + off, ki_pack[4 * half : 4 * half + 4])
            st_shared_v4(params.s_kdecay + off, kd_pack[4 * half : 4 * half + 4])
        kh.commit()
        rsh = kr.acquire()
        rsh.access(write=True, by="threads")
        restore_stage = rsh.index * (d_k * B_T * 2)
        for half in cutlass.range_constexpr(dk_halves):
            off = restore_stage + 2 * box128(decay_row, half * 64 + lane_in_row * 8)
            st_shared_v4(params.s_krestore + off, kr_pack[4 * half : 4 * half + 4])
        rsh.commit()

        rh.release()
        return raw, exchange, kk, kr

    # ---- compute group 1 (warps 4-7: H, 8-11: M): state operands, Y / U, stores ---------

    @role(warps=[range(4, 8), range(8, 12)], regs=144)
    @cute.jit
    def cg1(
        self,
        params: KdaSummaryParams,
        *,
        stage: Instance,
        raw: Consumer,
        beta: Consumer,
        exchange: Consumer,
        sched: Consumer,
        work: WorkCursor,
        tstate: Barriers,
        tmem: Tmem,
        me: Local,
    ):
        lane, warp = me.lane, me.warp
        chain, name = self.chain_names()[stage]
        rows = self.d_v if chain == H else self.d_k
        out = params.state_h if chain == H else params.state_m
        # A 64-row tile uses 16 lanes of each TMEM subpartition.
        row_base = warp * (rows // 4)
        row = row_base + lane % (rows // 4)
        valid = lane < rows // 4
        lane_base = tmem.base.toint() + ((32 * (me.tmem_row // 32)) << 16)
        cols = {
            region: lane_base + tmem.cols(f"{region}_{name}") for region in ("state", "sin", "ks", "u", "yin", "uin")
        }
        ov_row = (lane // 16) * 8 + (lane & 7)
        ov_col = ((lane // 8) & 1) * 8
        ov_lo = box128(ov_row, row_base + ov_col)
        ov_hi = box128(ov_row, row_base + 16 + ov_col)
        # KS skips unseeded first chunks. All other handoffs advance once per chunk.
        n_ks = Int32(0)
        cum = Int32(0)
        while work.valid:
            unit, _, _ = work.item
            total = params.work_count[0]
            tile = Int32(unit)
            while tile < total:
                piece, head, write_end, compute_start, _s, seqlen = self.item(params, tile)
                n_local = write_end - compute_start
                for local in cutlass.range(n_local, unroll=1):
                    chunk_start = (compute_start + local) * B_T
                    c = cum + local
                    rh = raw.wait()
                    bh = beta.wait()
                    eh = exchange.wait()
                    if cutlass.const_expr(self.gate == "fp32"):
                        s_ex = rh.view("Gate", read=True).iterator.toint()
                    else:
                        s_ex = eh.view(read=True).iterator.toint()
                    if local > 0:
                        with self.trace_region("sacc.wait"):
                            spin_wait(tstate + chain + SACC, (c - 1) & 1)
                        self.stage_state(cols, tstate + chain, s_ex)
                    if cutlass.const_expr(chain == M):
                        have_state = local > 0 or compute_start == 0
                        if local == 0 and compute_start == 0:
                            self.stage_state(cols, tstate + chain, s_ex, row)
                    else:
                        have_state = local > 0
                    eh.release()
                    bh.access(read=True, by="threads")
                    betas = self.load_betas(params, bh.index, lane)
                    if cutlass.const_expr(chain == H):
                        rh.access("V", read=True, by="threads")
                        v_lo, v_hi = load_v(params.s_v, rh.index, ov_lo, ov_hi, lane, chunk_start, seqlen, self.d_v)
                    else:
                        zero = opaque_i32_zero()
                        v_lo, v_hi = [zero] * 4, [zero] * 4
                    if have_state:
                        with self.trace_region("ks.wait"):
                            spin_wait(tstate + chain + KS, n_ks & 1)
                        n_ks += 1
                        self.publish_y(cols, tstate + chain, v_lo, v_hi, betas, rows, True)
                    else:
                        self.publish_y(cols, tstate + chain, v_lo, v_hi, betas, rows, False)
                    rh.release()
                    bh.release()
                    with self.trace_region("u.wait"):
                        spin_wait(tstate + chain + U, c & 1)
                    stage_u16(cols["u"], cols["uin"], self.io_dtype, tstate + chain + UIN)
                cum += n_local
                if n_local > 0:
                    with self.trace_region("sacc.wait"):
                        spin_wait(tstate + chain + SACC, (cum - 1) & 1)
                self.store_state(out, cols["state"], row, valid, piece, head, write_end, seqlen, chain)
                sched, tile = next_tile(sched)
            work.advance()
        return raw, beta, exchange, sched, work

    @cute.jit
    def stage_state(self, cols, signals, s_ex, identity_row=None):
        """Publish the two low-precision halves for KS, decaying the FP32 state in place.
        M starts from the identity. The Y publication drains the last state stores before UIN."""
        blocks = self.d_k // 64
        for half in cutlass.range_constexpr(2):
            offset = half * (self.d_k // 2)
            state_col = cols["state"] + offset
            sin_col = cols["sin"] + offset // 2
            if cutlass.const_expr(identity_row is None):
                state = [tmem_ld("32x32b", 32, state_col + 32 * b) for b in range(blocks)]
            else:
                zero = opaque_f32_zero()
                one = zero + Float32(1.0)
                state = [
                    [one if identity_row == offset + b * 32 + j else zero for j in range(32)] for b in range(blocks)
                ]
            for b in cutlass.range_constexpr(blocks):
                words = [fp32_to_fp16(state[b][2 * i], state[b][2 * i + 1], dtype=self.io_dtype) for i in range(16)]
                tmem_st("32x32b", sin_col + 16 * b, words)
            cute.arch.fence_view_async_tmem_store()
            warp_arrive(signals + (SIN_L if half == 0 else SIN_R))
            for b in cutlass.range_constexpr(blocks):
                scaled = []
                for grp in cutlass.range_constexpr(8):
                    f = ld_shared_f32(s_ex + gate_offset(B_T - 1, offset + b * 32 + grp * 4), 4)
                    for t in cutlass.range_constexpr(2):
                        i = grp * 4 + 2 * t
                        scaled += fmul2(state[b][i], state[b][i + 1], f[2 * t], f[2 * t + 1])
                tmem_st("32x32b", state_col + b * 32, scaled)

    @cute.jit
    def load_betas(self, params, stage, lane):
        s_beta = params.s_beta + stage * (B_T * 4)
        betas = []
        for r in cutlass.range_constexpr(4):
            token0 = pair_token(lane, r)
            betas.append((lds_f32(s_beta + 4 * token0), lds_f32(s_beta + 4 * token0 + 4)))
        return betas

    @cute.jit
    def publish_y(self, cols, signals, v_lo, v_hi, betas, rows: cutlass.Constexpr, have_state: cutlass.Constexpr):
        """Publish Y = beta (V - KS), omitting KS for a zero seed."""
        y = []
        for half in cutlass.range_constexpr(rows // 64):
            v = v_lo if half == 0 else v_hi
            ks = tmem_ld("16x256b", 2, cols["ks"] + (half * 16 << 16)) if have_state else [None] * 8
            frag = []
            for r in cutlass.range_constexpr(4):
                frag += beta_residual(v[r], *betas[r], ks[2 * r], ks[2 * r + 1], self.io_dtype)
            y.append(frag)
        stage_y(cols["yin"], y[0], y[-1], rows == 128, self.solve_type, signals + YIN)

    @cute.jit
    def store_state(self, out, state_col, row, valid, piece, head, write_end, seqlen, chain: cutlass.Constexpr):
        """Store the completed piece's map; an empty piece writes H = 0 and M = I."""
        if seqlen > 0:
            if write_end == (seqlen + B_T - 1) // B_T:
                addr = (out.iterator + out.layout((piece, head, row, 0))).toint()
                for kb in cutlass.range_constexpr(0, self.d_k, 32):
                    vals = tmem_ld("32x32b", 32, state_col + kb)
                    if valid:
                        for g in cutlass.range_constexpr(8):
                            st_global_v(addr + (kb + g * 4) * 4, [as_i32(vals[g * 4 + t]) for t in range(4)], Int32)
        elif valid:
            for k in cutlass.range(self.d_k, unroll=1):
                out[piece, head, row, k] = Float32(0.0)
            if cutlass.const_expr(chain == M):
                out[piece, head, row, row] = Float32(1.0)

    # ---- register MMA (warps 12, 15): KK, L, T_inv ----------------------------------------

    @role(warps=[range(12, 13), range(15, 16)], regs=56)
    @cute.jit
    def regmma(
        self,
        params: KdaSummaryParams,
        *,
        stage: Instance,
        kk: Consumer,
        beta: Consumer,
        tinv: Producer,
        sched: Consumer,
        work: WorkCursor,
        me: Local,
    ):
        lane = me.lane
        t_row = (lane & 7) + (8 if (lane // 8) & 1 else 0)
        t_col = 8 if lane // 8 >= 2 else 0
        t_idx = t_row * B_T + swz32(t_row, t_col)
        kd_offs, ki_offs = decay_fragment_offsets(lane, self.d_k, self.tf32_decay)
        row_lo = lane // 4
        row_hi = row_lo + 8
        seen = Int32(0)  # next kk / beta epoch this instance takes (both instances join them)
        cum_base = Int32(0)  # chunks before the current tile, across work items: kk epochs
        while work.valid:
            unit, _, _ = work.item
            total = params.work_count[0]
            tile = Int32(unit)
            while tile < total:
                _p, _h, write_end, compute_start, _s, _len = self.item(params, tile)
                n_local = write_end - compute_start
                for local in cutlass.range((stage + cum_base) & 1, n_local, 2, unroll=1):
                    c = cum_base + local
                    if seen < c:  # the other instance's chunk: release its stages
                        kk.consume_unread()
                        beta.consume_unread()
                    seen = c + 1
                    kh = kk.wait()
                    acc = cute.make_rmem_tensor((8,), Float32)
                    for i in cutlass.range_constexpr(8):
                        acc[i] = Float32(0.0)
                    operands = decay_stage_addresses(
                        kh, "Kdecay", kh, params.s_kdecay, params.s_kinv, self.d_k, self.tf32_decay
                    )
                    mma_decay_16x16(acc, *operands, kd_offs, ki_offs, self.d_k, self.decay_t)
                    bh = beta.wait()
                    bh.access(read=True, by="threads")
                    s_beta = params.s_beta + bh.index * (B_T * 4)
                    beta_lo = lds_f32(s_beta + 4 * row_lo)
                    beta_hi = lds_f32(s_beta + 4 * row_hi)
                    l_regs = cute.make_rmem_tensor((8,), Float32)
                    for i in cutlass.range_constexpr(8):
                        r = row_hi if cutlass.const_expr(i % 4 >= 2) else row_lo
                        cc = (i // 4) * 8 + 2 * (lane % 4) + (i % 2)
                        l_regs[i] = acc[i] if r > cc else Float32(0.0)
                    for p in cutlass.range_constexpr(4):
                        bs = beta_hi if cutlass.const_expr(p % 2 == 1) else beta_lo
                        l_regs[2 * p], l_regs[2 * p + 1] = fmul2(l_regs[2 * p], l_regs[2 * p + 1], bs, bs)
                    bh.release()
                    solve = self.solve_type
                    t = invert_solve(l_regs, lane, solve)
                    with tinv.produce() as th:
                        th.access(write=True, by="threads")
                        s_t = params.s_tinv + th.index * solve_tile_bytes(solve)
                        store_solve_tile(s_t, t, lane, t_idx, solve)
                    kh.release()
                cum_base += n_local
                sched, tile = next_tile(sched)
            work.advance()
        if seen < cum_base:  # the other instance took the last chunk: release its stages
            kk.consume_unread()
            beta.consume_unread()
        return kk, beta, tinv, sched, work

    # ---- tcgen05 MMA (warp 13) ------------------------------------------------------------

    @role(warps=13, regs=56)
    @cute.jit
    def mma(
        self,
        params: KdaSummaryParams,
        *,
        kk: Consumer,
        kr: Consumer,
        tinv: Consumer,
        sched: Consumer,
        work: WorkCursor,
        tstate: Barriers,
        tmem: Tmem,
    ):
        elect = elect_sync()
        t0 = tmem.base.toint()
        cols = {}
        for chain, name in self.chain_names():
            for region in ("state", "sin", "ks", "u", "yin", "uin"):
                cols[chain, region] = t0 + tmem.cols(f"{region}_{name}")
        stage_bytes = self.d_k * B_T * 2
        # Seeded KS counts differ between H and M; Y and U advance every chunk.
        n_sin_h = Int32(0)
        n_sin_m = Int32(0)
        cum = Int32(0)
        while work.valid:
            unit, _, _ = work.item
            total = params.work_count[0]
            tile = Int32(unit)
            while tile < total:
                _p, _h, write_end, compute_start, _s, _len = self.item(params, tile)
                seeded = compute_start == 0
                for local in cutlass.range(write_end - compute_start, unroll=1):
                    have_h = local > 0
                    have_m = local > 0 or seeded
                    kh = kk.wait()
                    kh.access("Kdecay", read=True, by="umma")
                    qh = kr.wait()
                    qh.access(read=True, by="umma")
                    # ---- KS_X = S_X K_decay^T, H then M (H has a state only if M has) ----------
                    if have_m:
                        if cutlass.const_expr(not self.transition_only):  # noqa: SIM102
                            if have_h:
                                n_sin_h = self.ks_gemm(params, tstate, cols, H, n_sin_h, kh, elect)
                        n_sin_m = self.ks_gemm(params, tstate, cols, M, n_sin_m, kh, elect)
                    kh.release(signal=False)  # the role's elected lane commits (below)
                    umma_commit(kh.empty_barrier, elect)
                    # ---- U_X = T_inv Y_X --------------------------------------------------------
                    th = tinv.wait()
                    th.access(read=True, by="umma")
                    # Each descriptor is built right after its wait: one kept live across a wait
                    # moved the channel state out of uniform registers (R2UR per MMA).
                    for chain, _ in self.chain_names():
                        with self.trace_region("yin.wait"):
                            spin_wait(tstate + chain + YIN, cum & 1)
                        desc_t = solve_tile_desc(
                            params.s_tinv + th.index * solve_tile_bytes(self.solve_type),
                            self.solve_type,
                        )
                        solve_mma(
                            self.t_desc[chain],
                            cols[chain, "yin"],
                            desc_t,
                            cols[chain, "u"],
                            cutlass.Boolean(False),
                            elect,
                        )
                        umma_commit(tstate + chain + U, elect)
                    th.release(signal=False)
                    umma_commit(th.empty_barrier, elect)
                    # ---- S_X += K_restore^T U_X, H then M --------------------------------------
                    for chain, _ in self.chain_names():
                        krd = self.kr_desc[chain]
                        with self.trace_region("uin.wait"):
                            spin_wait(tstate + chain + UIN, cum & 1)
                        desc_kr = desc_opaque(
                            smem_desc(
                                params.s_krestore + qh.index * stage_bytes,
                                2048,
                                1024,
                                SWIZZLE_128B,
                            )
                        )
                        mma_ts_op(
                            krd,
                            cols[chain, "uin"],
                            desc_kr,
                            cols[chain, "state"],
                            0,
                            have_h if chain == H else have_m,
                            elect,
                        )
                        if cutlass.const_expr(chain == M):
                            qh.release(signal=False)
                            umma_commit(qh.empty_barrier, elect)
                        umma_commit(tstate + chain + SACC, elect)
                    cum += 1
                sched, tile = next_tile(sched)
            work.advance()
        return kk, kr, tinv, sched, work

    @cute.jit
    def ks_gemm(self, params, tstate, cols, chain: cutlass.Constexpr, n_sin, kh, elect):
        """KS_X = S_X K_decay^T after the left half of the state operand lands, the right half
        before the second half of the K steps; returns the next wait count."""
        ksd = self.ks_desc[chain]
        a_seg = ksd.sps_B * ksd.tmem_advance_A  # TMEM columns of one 64-wide K box
        b_seg = ksd.smem_subtile_B >> 4
        stage_bytes = self.d_k * B_T * 2
        desc_kd = desc_opaque(smem_desc(params.s_kdecay + kh.index * stage_bytes, 16, 1024, SWIZZLE_128B))
        with self.trace_region("sin_l.wait"):
            spin_wait(tstate + chain + SIN_L, n_sin & 1)
        for f in cutlass.range_constexpr(ksd.num_k_steps):
            if cutlass.const_expr(f == ksd.num_k_steps // 2):
                with self.trace_region("sin_r.wait"):
                    spin_wait(tstate + chain + SIN_R, n_sin & 1)
            sb = f // ksd.sps_B
            mma_ts_op(
                ksd,
                cols[chain, "sin"] + sb * a_seg,
                desc_kd + sb * b_seg,
                cols[chain, "ks"],
                f - sb * ksd.sps_B,
                cutlass.Boolean(f > 0),
                elect,
            )
        umma_commit(tstate + chain + KS, elect)
        return n_sin + 1

    # ---- kernel and entry point ---------------------------------------------------------

    @cute.kernel
    def kernel(
        self,
        k_load,
        v_load,
        g_load,
        box_io,
        box_g,
        beta,
        bounded_gate,
        state_h,
        state_m,
        work_items,
        work_count,
        scheduler,
        k_ratio,
        v_ratio,
        layouts,
        trace_buffer,
        bound,
    ):
        self.begin_roles(work=bound, layouts=layouts)
        addr = {name: self.buffer(name).iterator.toint() for name in self.buf}
        params = KdaSummaryParams(
            k_load=k_load,
            v_load=v_load,
            g_load=g_load,
            box_io=box_io,
            box_g=box_g,
            beta=beta,
            bounded_gate=bounded_gate,
            state_h=state_h,
            state_m=state_m,
            work_items=work_items,
            work_count=work_count,
            scheduler=scheduler,
            k_ratio=k_ratio,
            v_ratio=v_ratio,
            s_k=addr["K"],
            s_v=addr["V"] if "V" in addr else addr["K"],  # unread when transition_only
            s_g=addr["Gate"],
            s_kdecay=addr["Kdecay"],
            s_krestore=addr["Krestore"],
            s_kinv=addr["Kinv"],
            s_tinv=addr["Tinv"],
            s_beta=addr["Beta"],
        )
        self.run_roles(params, trace_buffer=trace_buffer)

    @cute.jit
    def launch(
        self,
        k: cute.Tensor,  # (tokens, k heads, d_k)
        v: cute.Tensor,  # (tokens, v heads, d_v)
        gate: cute.Tensor,  # (tokens, heads, d_k) natural-log decay
        beta: cute.Tensor,  # (tokens, heads)
        state_h: cute.Tensor | None,  # (pieces, heads, d_v, d_k) fp32
        state_m: cute.Tensor,  # (pieces, heads, d_k, d_k) fp32
        work_items: cute.Tensor,  # (rows, WORK_ITEM_FIELDS) int32
        work_count: cute.Tensor,  # (1,) int32 rows to run
        scheduler: cute.Tensor,  # (>= 1,) int32, zero
        tma_slots: cute.Tensor,  # (>= self.tma_slot_rows(heads), 16) int64
        stream: cuda.CUstream,
        trace_buffer: cute.Tensor | None = None,
        bounded_gate: BoundedGate | None = None,
    ):
        """Launch on ``num_ctas`` CTAs (PDL); callable from another ``@cute.jit`` host such as
        a launch bundle, after a kernel that wrote ``work_items``/``work_count`` and zeroed
        ``scheduler``."""
        assert (bounded_gate is not None) == self.input_prep.bounded_gate, "the gate follows the op configuration"
        io, gdt = self.io_dtype, self.gate_dtype
        heads = Int32(gate.shape[1])
        k_ratio = heads // Int32(k.shape[1])
        v_ratio = heads // Int32(v.shape[1])
        box_io = swizzled_box(io, B_T, 64)
        box_g = swizzled_box(gdt, B_T, 128 // (gdt.width // 8))
        g2s = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
        # clipped at each sequence end, keyed by head
        (k_load,) = self.projection.make_loads(g2s, (k,), box_io, tma_slots, heads)
        v_load = None
        if cutlass.const_expr(not self.transition_only):
            (v_load,) = self.projection.make_loads(g2s, (v,), box_io, tma_slots, heads, 1)
        (g_load,) = make_ragged_tmas(g2s, (gate,), box_g, tma_slots, heads, 2)
        d_k, d_v = self.d_k, self.d_v
        layouts = {
            "Ticket": cute.make_layout((1, SCHED_STAGES)),
            "Kdecay": cute.make_layout((d_k * B_T, DECAY_STAGES)),
            "Krestore": cute.make_layout((d_k * B_T, DECAY_STAGES)),
            "Kinv": cute.make_layout((d_k * B_T, DECAY_STAGES)),
            "Tinv": cute.make_layout((B_T * B_T, INTER_STAGES)),
            "K": cute.make_layout((d_k * B_T, RAW_STAGES)),
            "Gate": cute.make_layout((d_k * B_T, RAW_STAGES)),
            "Beta": cute.make_layout((B_T, RAW_STAGES)),
        }
        if cutlass.const_expr(not self.transition_only):
            layouts["V"] = cute.make_layout((d_v * B_T, RAW_STAGES))
        if cutlass.const_expr(self.tf32_decay):
            layouts["Kdecay32"] = cute.make_layout((d_k * B_T, DECAY_STAGES))
        if cutlass.const_expr(self.gate != "fp32"):
            layouts["Exchange"] = cute.make_layout((d_k * B_T, self.ex_stages))
        bound = self.work.bind((self.num_ctas, 1, 1))
        self.kernel.set_name_prefix(self.get_name())
        self.kernel(
            k_load,
            v_load,
            g_load,
            box_io,
            box_g,
            beta,
            bounded_gate,
            state_h,
            state_m,
            work_items,
            work_count,
            scheduler,
            k_ratio,
            v_ratio,
            layouts,
            trace_buffer,
            bound,
        ).launch(**self.launch_config(bound), stream=stream, use_pdl=True)

    @cute.jit
    def __call__(
        self,
        k: cute.Tensor,
        v: cute.Tensor,
        gate: cute.Tensor,
        beta: cute.Tensor,
        state_h: cute.Tensor,
        state_m: cute.Tensor,
        work_items: cute.Tensor,
        work_count: cute.Tensor,
        scheduler: cute.Tensor,
        tma_slots: cute.Tensor,
        stream: cuda.CUstream,
    ):
        self.launch(
            k,
            v,
            gate,
            beta,
            state_h,
            state_m,
            work_items,
            work_count,
            scheduler,
            tma_slots,
            stream,
        )


# ---- standalone entry point (tests) ---------------------------------------------------------


@jit_cache
def compile_kda_summary(op: KdaSummary):
    """Compile for dynamic tokens, heads, pieces and work rows."""
    io, i32 = op.io_dtype, cutlass.Int32
    tokens, hk, hv, heads, rows, pieces = (cute.sym_int() for _ in range(6))

    def packed(dtype, h, d):
        return make_fake_strided_tensor(dtype, (tokens, h, d), stride_divisibility=tma_divisibility(dtype))

    def state(rows_, cols_):
        return make_fake_strided_tensor(Float32, (pieces, heads, rows_, cols_), stride_divisibility=4)

    return compile_tvm_ffi(
        op,
        packed(io, hk, op.d_k),
        packed(io, hv, op.d_v),
        packed(op.gate_dtype, heads, op.d_k),
        make_fake_strided_tensor(CUTE_DTYPES[standalone_dtype(op, "beta_dtype")], (tokens, heads)),
        state(op.d_v, op.d_k),
        state(op.d_k, op.d_k),
        # Compact like the chain prologue's table: a dynamic row stride measured 3-5% slower.
        make_fake_compact_tensor(i32, (rows, WORK_ITEM_FIELDS), stride_order=(1, 0), assumed_align=16),
        make_fake_strided_tensor(i32, (1,)),
        make_fake_strided_tensor(i32, (cute.sym_int(),)),
        make_fake_tma_slots(),
        name=op.get_name(),
        opt_level=2,  # the chain forward's level (every KDA module compiles at 2)
    )


def kda_summary(
    k: torch.Tensor,
    v: torch.Tensor,
    gate: torch.Tensor,
    beta: torch.Tensor,
    state_h: torch.Tensor,
    state_m: torch.Tensor,
    work_items: torch.Tensor,
    work_count: torch.Tensor,
    scheduler: torch.Tensor | None = None,
    *,
    fastmath: bool = True,
    intra_chunk_dtypes: str,
) -> None:
    """Packed ``[T, H, D]`` piece summaries into ``state_h [pieces, H, d_v, d_k]`` and
    ``state_m [pieces, H, d_k, d_k]`` (fp32): natural-log channel gate ``[T, H, d_k]``, beta
    ``[T, H]``, the first ``work_count[0]`` rows of ``work_items`` (see the module docstring).
    ``intra_chunk_dtypes`` is the public option (``operand_dtypes``)."""
    if k.dtype not in (torch.float16, torch.bfloat16) or v.dtype != k.dtype:
        raise TypeError("k and v must share a 16-bit dtype")
    if state_h.dtype != torch.float32 or state_m.dtype != torch.float32:
        raise TypeError("H and M are fp32")
    if not work_items.is_contiguous() or beta.stride(-1) != 1:
        raise ValueError("work_items must be compact and beta contiguous over heads")
    if scheduler is None:
        scheduler = torch.zeros(1, dtype=torch.int32, device=k.device)
    op = KdaSummary.get_or_build(
        TORCH_NAMES[k.dtype],
        TORCH_NAMES[gate.dtype],
        k.shape[-1],
        v.shape[-1],
        torch.cuda.get_device_properties(k.device).multi_processor_count,
        fastmath,
        precision=operand_dtypes(TORCH_NAMES[k.dtype], intra_chunk_dtypes),
        beta_dtype=TORCH_NAMES[beta.dtype],
    )
    fn = compile_kda_summary(op)
    slots = new_tma_slots(op.tma_slot_rows(gate.shape[1]), k.device)
    fn(k, v, gate, beta, state_h, state_m, work_items, work_count, scheduler, slots)
