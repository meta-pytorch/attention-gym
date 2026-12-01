# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Derived from cudnn-frontend v1.30.0 (python/cudnn/linear_attention/frost/kernel/
# kda_prefill_f16.py), rewritten by Attention Gym in 2026 on attn_gym.warpdrive roles and
# channels with CuTeDSL 4.6.2 APIs: one TMA descriptor per tensor replaces the per-sequence
# descriptor arrays, the natural-log gate is the only gate form, and the upstream periodic
# checkpoints are omitted.

"""KDA chunked prefill forward (BT = 16, per-key-channel decay) for SM100.

Per chunk of 16 tokens (``g`` the in-chunk cumulative log2 gate per key channel, ``S`` the
``[d_k, d_v]`` fp32 state carried across chunks)::

    K_decay = K exp2(g)   K_inv = K exp2(-g)   K_restore = K exp2(g_last - g)   Q_decay = Q exp2(g)
    L   = beta * strict_lower(K_decay K_inv^T)        T = (I + L)^-1  (16x16 blockwise, mma.sync)
    A   = lower(Q_decay K_inv^T)                      Y = beta (V - K_decay S)
    U   = T Y                                         O = scale (Q_decay S + A U)
    S  <- exp2(g_last) S + K_restore^T U

The work table (one row per (sequence, head x value tile) item, see ``WORK_ITEM_FIELDS``) and
the zeroed scheduler counter come from the caller (``work_tables`` in the launch bundles,
``uncut_work_items`` standalone). CTA ``b`` starts at item ``b``; the load warp claims the next
item from the counter after issuing an item's loads and broadcasts it to every role.

Q/K/V/Gate rows past a sequence end load as zeros (``ragged.RaggedTma``), as from
upstream's per-sequence descriptors; beta is zero there and O rows past the end are clipped by
the ragged TMA store view.

Roles (16 warps) and their handoffs. Two-way SMEM/TMA handoffs are warpdrive Rings; ``rr``
marks a round-robin side of the two ``cg0`` instances, which take the CTA's cumulative chunks
alternately (``c % 2``). The raw and beta rings have n=4 stages for TF32 decay, n=8 otherwise::

    load (14)     --raw: n x Q,K,V,Gate (TMA)-->      cg0 (both instances), cg1
                  --beta: n x f32[16]-->              inverse, cg1
                  --sched: 8 x next item-->           every other role
    cg0 (0-7) rr  --kk: K_decay, K_inv-->             mma, inverse, epilogue
                  --qk: Q_decay, K_restore-->         mma, epilogue
                  --exchange: exp2(g) rows-->         cg1 (signal-only; see __init__)
    cg1 (8-11)    --o_smem: 2 x O-->                  epilogue (15): TMA store
    inverse (12)  --tinv-->  mma (13)  <--a--  epilogue
    mma           --o_acc: 2 x O accumulator-->       cg1

With shared factors (``KdaFactorPrefill``), warp 12 instead TMA-loads a packed (T_inv, A)
record per chunk into a four-stage ring. Only MMA consumes kk, qk and the record; it holds the
record until the A U multiply completes. Warp 15 only stores O; CG1 alone consumes beta.

The TMEM state recurrence between the MMA warp and the compute groups (fp16 state operand,
KS / U accumulators, Y / U operands, state-update completion) uses the upstream signal-only
barriers (``tstate``, ``TSTATE``): every stage they guard is reused only after a later handoff
of the same recurrence, so a channel's reuse wait would only lengthen the per-chunk critical
path. CG1 drives its ``raw`` and ``beta`` consumer ends with one shared chunk counter through
the end accessors (``raw_beta_wait``), as upstream shares one stage index between them.
"""

from dataclasses import dataclass

import cutlass
import cutlass.utils.blackwell_helpers as sm100_utils
import torch
from cuda.bindings import driver as cuda
from cutlass import Float32, Int32, cute
from cutlass.cute.nvgpu import cpasync, tcgen05

from attn_gym.linear._delta_rule.wd_support import HEAD_DIMS, standalone_dtype
from attn_gym.warpdrive import (
    AFTER_FENCE_COVERED,
    BEFORE_FENCE_COVERED,
    BOTH_FENCES_COVERED,
    Barriers,
    Consumer,
    Instance,
    Local,
    NamedBarriers,
    OneShot,
    PdlWait,
    Producer,
    Ring,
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
    bulk_commit_group,
    bulk_wait_group,
    role,
)
from attn_gym.warpdrive.cache import (
    compile_tvm_ffi,
    jit_cache,
    make_fake_compact_tensor,
    make_fake_strided_tensor,
)
from attn_gym.warpdrive.compat import LayoutEnum

from .contract import tma_divisibility
from .kda_common import (
    B_T,
    CUTE_DTYPES,
    FACTOR_RECORD_WORDS,
    FINAL_DST,
    INTRA_CHUNK_DTYPES,
    TORCH_NAMES,
    WORK_ITEM_FIELDS,
    OperandDtypes,
    beta_residual,
    box128,
    check_operand_dtypes,
    decay_fragment_offsets,
    decay_stage_addresses,
    gate_offset,
    invert_solve,
    lds_16_f32,
    lds_f32,
    lds_v2_f32,
    lds_v4,
    lds_v4_f32,
    load_rows,
    load_seed,
    load_state,
    mask_pair,
    mma_decay_16x16,
    opaque_i32,
    operand_dtypes,
    pack_fragment,
    precision_suffix,
    raw_beta_release,
    raw_beta_wait,
    resolve_paged_state,
    row_halves,
    solve_mma,
    solve_mma_desc,
    solve_tile_bytes,
    solve_tile_desc,
    solve_type,
    spin_wait,
    state_align_suffix,
    store_solve_operand,
    store_solve_tile,
    store_tmem_state,
    sts_f32,
    sts_tf32x8,
    swz32,
    swz128,
    umma_commit,
    warp_arrive,
)
from .piece_chain import sequence_pieces
from .ptx import (
    elect_sync,
    f16x2_to_f32,
    fmul2,
    fp32_to_fp16,
    ldmatrix,
    st_global_v,
    st_shared_v4,
    stmatrix,
    tmem_ld,
    tmem_st,
)
from .ragged import (
    RaggedTma,
    fake_tma_slots,
    make_ragged_tma,
    new_tma_slots,
    ragged_store,
    sequence_descriptors,
    slot_region,
    tma_slot_rows,
)
from .state_checkpoints import CheckpointTensors, checkpoint_row, store_checkpoint
from .umma import (
    SWIZZLE_128B,
    MmaDesc,
    desc_opaque,
    instr_desc,
    mma_ts_op,
    smem_desc,
)

LOG2_E = 1.4426950408889634
RAW_STAGES = 8
# Halving the raw ring makes room for three extra FP32 decay tiles per stage. Both ring sizes
# are powers of two so the raw and exchange rings can wrap their indices with a mask.
TF32_RAW_STAGES = 4
SCHED_STAGES = 8
DECAY_STAGES = 2
INTER_STAGES = 2
FACTOR_STAGES = 4
O_STAGES = 2
# CG1 releases chunk c-1's O accumulator only after staging Y(c), while the MMA warp claims
# chunk c's slot before KS/QS/U(c): with one slot that would cycle, so keep two or more.
QS_STAGES = 2
assert QS_STAGES >= 2, "CG1's late o_acc release needs two O accumulator slots"

# TMEM state handoffs (``tstate`` barriers, upstream counts), each completing once per epoch:
#   SIN_L  left key half of the fp16 state operand: CG0 instance (chunks after an item's first),
#          CG1 (the seed); MMA waits before KS k-steps [0, n/2). Reuse: rewritten after SACC_L.
#   SIN_R  right half, CG1; MMA waits before the rest of KS.
#   KS, U  KS / U accumulators, MMA commit; CG1 reads. KS(c+1) / U(c+1) follow YIN / UIN waits
#          that CG1 signals after reading them.
#   YIN    Y operand, CG1; MMA waits before U. Rewritten after U completes.
#   UIN    U operand (CG1) and the left-half state decay (CG0 instance): 4 + 4 arrivals; MMA
#          waits before the state update.
#   SACC_L / SACC_R (2 stages)  left / right state update committed; CG0 / CG1 read the state.
#   U32    tf32 U operand of A U (CG1, ``tf32_solve`` only), published after UIN so its store
#          stays off the state update's path; MMA waits before A U. Rewritten after U(c+1)
#          completes, as the U operand is.
# The TMEM loads need no tcgen05.wait::ld where the same warp issues a tcgen05.st after them
# and completes it (wait::st) before the signal that lets the MMA overwrite their columns: a
# warp's ld -> st pair is pipelined (PTX ISA 9.7.18.6.2), while a register dependency orders no
# memory (9.7.18.6.4.5). Each load names its store; drain_o has none and waits for its loads.
# final_state's loads precede the next item's stores, or on the CTA's last item the layer's
# teardown, which completes every TMEM user's loads before the allocator warp frees TMEM.
SIN_L, SIN_R, KS, U, YIN, UIN, SACC_L, SACC_R, U32 = 0, 1, 2, 3, 4, 5, 6, 8, 10
TSTATE_COUNTS = (4, 4, 1, 1, 4, 8, 1, 1, 1, 1)
U32_COUNT = 4


@dataclass(frozen=True)
class KdaPrefillParams:
    q_load: RaggedTma  # (token, dim, head) loads, zero past each sequence end
    k_load: RaggedTma
    v_load: RaggedTma
    g_load: RaggedTma
    o_store: RaggedTma  # (token, d_v, head) stores, dropping rows past each sequence end
    box_io: cute.ComposedLayout  # one 16 x 64 16-bit swizzled box
    box_g: cute.ComposedLayout  # one 16 x 128-byte gate box
    beta: cute.Tensor  # (token, head)
    state_in: cute.Tensor | None  # (row, head, d_v, d_k)
    state_out: cute.Tensor | None
    checkpoints: CheckpointTensors | None
    state_indices: cute.Tensor | None
    has_initial_state: cute.Tensor | None
    entry_states: cute.Tensor | None  # (slot, head, d_k // 4, d_v, 4) fp32, see entry_quad
    cu_seqlens: cute.Tensor | None  # with entry_states only
    pieces: Int32  # the chain backward's pieces per sequence (``piece_chain``)
    work_items: cute.Tensor  # (rows, WORK_ITEM_FIELDS)
    work_count: cute.Tensor  # (1,)
    scheduler: cute.Tensor  # (>= 1,) zeroed ticket counter
    q_ratio: Int32  # tile heads per q / k / v head
    k_ratio: Int32
    v_ratio: Int32
    scale: Float32
    s_q: Int32  # SMEM byte addresses of the buffers (stage 0)
    s_k: Int32
    s_v: Int32
    s_g: Int32
    s_ex: Int32
    s_kdecay: Int32
    s_qdecay: Int32
    s_krestore: Int32
    s_kinv: Int32 | None  # per-tile factors only; fp32 under tf32 decay products
    s_a: Int32 | None
    s_tinv: Int32 | None
    factor_load: tuple[cute.CopyAtom, cute.Tensor] | None
    s_o: Int32
    s_beta: Int32


class KdaPrefill(WarpSpecialized):
    """Warpdrive KDA prefill for ``io`` fp16/bf16 operands and an fp32 or ``io`` gate.

    ``d_v`` is the tile width (64 under the d_v split, ``tiles_per_head = 2``). The static state
    flags and ``paged_state`` (0 none, 1 routes, 2 routes + fresh-slot mask) select code; the
    state dtype follows the traced tensors. ``state_align`` is the byte alignment of every state
    row: below 16 only for a paged pool with unaligned rows (NOTE [Unaligned state rows] in
    kda_common). ``fastmath=False`` exponentiates the gates with the non-flushing ``exp2`` and
    reciprocal. ``precision`` holds the operand dtypes of NOTE [KDA operand precision] in
    kda_common (``operand_dtypes`` resolves the public options). ``entry_states`` stores the
    fp32 state entering every piece of a chain backward's piece table (``store_entry``)."""

    shared_factors = False  # KdaFactorPrefill binds different ends on warps 12, 13 and 15.

    def __init__(
        self,
        io: str,
        gate: str,
        d_k: int,
        d_v: int,
        tiles_per_head: int,
        use_initial_state: bool,
        store_final_state: bool,
        paged_state: int,
        num_ctas: int,
        fastmath: bool = True,
        state_align: int = 16,
        *,
        precision: OperandDtypes,
        beta_dtype: str | None = None,
        state_dtype: str | None = None,
        entry_states: bool = False,
    ):
        if d_k not in HEAD_DIMS or d_v not in HEAD_DIMS:
            raise ValueError(f"the KDA prefill serves d_k, d_v in {HEAD_DIMS}, got {d_k}, {d_v}")
        if gate not in ("fp32", io):
            raise ValueError(f"the gate must be fp32 or the io dtype, got {gate}")
        if paged_state and not (use_initial_state and store_final_state):
            raise ValueError("paged state routes one pool in and out")
        if paged_state and entry_states:
            raise ValueError("a paged prefill stores no piece entry states")
        if entry_states and (tiles_per_head != 2 or d_v != 64):
            # A chain backward has two or more slots per sequence, so its uncut forward splits
            # d_v = 128 into two 64-wide tiles (``ForwardPlan.uncut``): only 16x256b rows store.
            raise ValueError("piece entry states are stored from 64-wide value tiles only")
        if self.shared_factors and not (
            entry_states
            and d_k == 128
            and gate == "fp32"
            and io == "bf16"
            and precision == INTRA_CHUNK_DTYPES["tf32+bf16"]
        ):
            raise ValueError("shared factors need d128 BF16/FP32-gate TFloat32+BF16 piece entries")
        self.entry_states = entry_states
        check_operand_dtypes(io, precision)
        self.io, self.gate, self.d_k, self.d_v = io, gate, d_k, d_v
        self.precision = precision
        self.tiles_per_head, self.num_ctas = tiles_per_head, num_ctas
        self.use_initial_state, self.store_final_state = use_initial_state, store_final_state
        self.paged_state, self.fastmath = paged_state, fastmath
        self.state_align = state_align
        # Standalone compiles read these; a bundle's host passes its own tensors (None).
        self.beta_dtype, self.state_dtype = beta_dtype, state_dtype
        self.io_dtype = CUTE_DTYPES[io]
        self.gate_dtype = CUTE_DTYPES[gate]
        gate_bytes = self.gate_dtype.width // 8
        # Local A and KK use extra decay tiles. A shared-factor CTA never forms these products.
        self.tf32_decay = precision.decay_dtype == "tf32" and not self.shared_factors
        self.decay_t = Float32 if self.tf32_decay else self.io_dtype
        # T^-1, Y, A and U operand dtype (NOTE [KDA operand precision]): tf32 takes fp32 tiles
        # and TMEM operands for the .kind::tf32 U and A U MMAs.
        self.tf32_solve = precision.solve_dtype == "tf32"
        self.solve_type = solve_t = solve_type(precision)
        self.raw_stages = TF32_RAW_STAGES if precision.decay_dtype == "tf32" else RAW_STAGES
        # An fp32 gate is exchanged in place (exp2 prefixes over the raw gate stage); a 16-bit
        # gate exchanges through its own 4-stage fp32 buffer.
        self.ex_stages = self.raw_stages if gate == "fp32" else 4
        io_t, f32 = self.io_dtype, Float32
        plan = self.smem_plan = SmemPlan()
        buf = {
            "Kdecay": plan.buffer("Kdecay", io_t, align=1024),
            "Qdecay": plan.buffer("Qdecay", io_t, align=1024),
            "Krestore": plan.buffer("Krestore", io_t, align=1024),
        }
        if self.shared_factors:
            buf["Factors"] = plan.buffer("Factors", Int32, align=1024)
        else:
            for name in ("A", "Tinv"):
                buf[name] = plan.buffer(name, solve_t, align=1024)
        for name in ("Q", "K", "V"):
            buf[name] = plan.buffer(name, io_t, align=1024)
        buf["Gate"] = plan.buffer("Gate", self.gate_dtype, align=1024)
        if gate != "fp32":
            buf["Exchange"] = plan.buffer("Exchange", f32, align=1024)
        if not self.shared_factors:
            buf["Kinv"] = plan.buffer("Kinv", self.decay_t, align=1024)
        if self.tf32_decay:
            for name in ("Kdecay32", "Qdecay32"):
                buf[name] = plan.buffer(name, f32, align=1024)
        buf["O"] = plan.buffer("O", io_t, align=1024)
        buf["Beta"] = plan.buffer("Beta", f32, align=16)
        self.buf = buf
        rr = Sharing.ROUND_ROBIN
        raw_bytes = B_T * (
            2 * d_k * (io_t.width // 8) + d_v * (io_t.width // 8) + d_k * gate_bytes
        )
        # The TMA check reports raw unverified: it cannot follow the per-item domain_offset views.
        self.raw = Ring(
            self.raw_stages,
            Tma(raw_bytes),
            {"cg0": Warps, "cg1": Warps},
            buffer={k: buf[k] for k in ("Q", "K", "V", "Gate")},
        )
        # Signal-only (the upstream gate_exchange_ready): CG0 instances arrive raw, CG1 waits. An
        # fp32 gate exchanges inside the raw gate stage, which the raw ring recycles; a 16-bit
        # gate's own stage is rewritten 4 chunks later, after CG1 read it (CG0 has by then
        # waited for the state update of 3 chunks later, whose U operand CG1 published after).
        self.exchange = Ring(
            self.ex_stages,
            consumer=Warps,
            external="producer",
            override={"full_counts": 4},
            buffer=None if gate == "fp32" else buf["Exchange"],
        )
        self.beta = Ring(self.raw_stages, Warps, Warps, buffer=buf["Beta"])
        self.sched = Ring(SCHED_STAGES, Warps, Warps, payload=(Int32, (1,)))
        smem_commit = "smem_async"  # generic SMEM stores, then tcgen05.mma / TMA reads
        self.kk = Ring(
            DECAY_STAGES,
            Warps,
            Umma if self.shared_factors else {"mma": Umma, "inverse": Warps, "epilogue": Warps},
            producer_sharing=rr,
            commit_fence=smem_commit,
            buffer={k: buf[k] for k in ("Kdecay", "Kinv", "Kdecay32") if k in buf},
        )
        self.qk = Ring(
            DECAY_STAGES,
            Warps,
            Umma if self.shared_factors else {"mma": Umma, "epilogue": Warps},
            producer_sharing=rr,
            commit_fence=smem_commit,
            buffer={k: buf[k] for k in ("Qdecay", "Krestore", "Qdecay32") if k in buf},
        )
        if self.shared_factors:
            self.factors = Ring(
                FACTOR_STAGES, Tma(4 * FACTOR_RECORD_WORDS), Umma, buffer=buf["Factors"]
            )
        else:
            # The MMA warp spins on the single-warp T_inv / A handoffs, as upstream does: a
            # suspended T_inv wait delayed U on the per-chunk recurrence (0.9% at d128).
            # Spinning o_acc too (CG1's four warps) cost more issue slots than it saved.
            self.tinv = Ring(
                INTER_STAGES,
                Warps,
                Umma,
                commit_fence=smem_commit,
                buffer=buf["Tinv"],
                wait="spin",
            )
            self.a = Ring(
                INTER_STAGES, Warps, Umma, commit_fence=smem_commit, buffer=buf["A"], wait="spin"
            )
        self.o_smem = Ring(O_STAGES, Warps, Warps, commit_fence=smem_commit, buffer=buf["O"])
        self.o_acc = Ring(QS_STAGES, Umma, Warps)
        # The TMEM state recurrence (upstream protocol): signal-only barriers whose stage reuse
        # is implied by the recurrence itself (see ``TSTATE``), so no channel reuse waits sit
        # on the per-chunk critical path.
        counts = [*TSTATE_COUNTS, *((U32_COUNT,) if self.tf32_solve else ())]
        self.tstate = Barriers(len(counts), counts=counts)
        # Each CG0 instance syncs its four warps between its exchange stores and their reads.
        self.exchange_sync = NamedBarriers(2, threads=128)
        self.tmem_plan = (
            TmemPlan()
            .region("state", d_k)
            .region("sin", d_k // 2)
            .region("qs", B_T, QS_STAGES)
            .region("ks", B_T)
            .region("u", B_T)
            .region("yin", B_T if self.tf32_solve else B_T // 2)  # 32- or 16-bit
            .region("uin", B_T // 2)
        )
        if self.tf32_solve:  # the tf32 U operand of A U
            self.tmem_plan.region("u32", B_T)
        self.work = WorkStream(schedule=OneShot(grid="1d"), ready=PdlWait())
        # MMA geometry: KS/QS (TMEM state operand x K/Q decay), U and O (TMEM Y/U x the 16 x 16
        # T_inv/A tiles, intra-chunk dtype), the state update (TMEM U x MN-major K_restore),
        # split in two key halves when d_k = 128.
        self.n_update = d_k // 2 if d_k // 2 >= 64 else d_k
        acc_idesc = instr_desc(f32, io_t, io_t, m=d_v, n=B_T)
        self.ks_desc = MmaDesc(M=d_v, N=B_T, K=d_k, bpe_a=2, bpe_b=2, idesc=acc_idesc)
        self.t_desc = solve_mma_desc(d_v, solve_t)
        self.tile_bytes = solve_tile_bytes(solve_t)
        self.kr_desc = MmaDesc(
            M=d_v,
            N=self.n_update,
            K=B_T,
            bpe_a=2,
            bpe_b=2,
            btranspose=True,
            idesc=instr_desc(f32, io_t, io_t, m=d_v, n=self.n_update, b_mn_major=True),
        )

    def tma_slot_rows(self, heads: int) -> int:
        """Rows of the TMA slot buffer for ``heads`` gate heads: Q, K, V, gate and O, keyed by
        tile head."""
        return tma_slot_rows(5, B_T, heads * self.tiles_per_head)

    def get_name(self) -> str:
        flags = f"{int(self.use_initial_state)}{int(self.store_final_state)}{self.paged_state}"
        source = "factor_" if self.shared_factors else ""
        return (
            f"wd_kda_prefill_{source}{self.io}_g{self.gate}_k{self.d_k}_v{self.d_v}"
            f"_t{self.tiles_per_head}_f{flags}{state_align_suffix(self.state_align)}"
            + ("_e" if self.entry_states else "")
            + precision_suffix(self.io, self.precision)
            + ("" if self.fastmath else "_nofm")
        )

    # ---- work decode -------------------------------------------------------------------

    @cute.jit
    def item(self, params: KdaPrefillParams, tile):
        """``(batch, head_o, v_offset, write_start, write_end, compute_start, batch_start,
        seqlen, tile head)`` of work row ``tile``."""
        row = params.work_items
        head = row[tile, 1]
        head_o = head
        v_offset = Int32(0)
        if cutlass.const_expr(self.tiles_per_head > 1):
            head_o = head // self.tiles_per_head
            v_offset = (head - head_o * self.tiles_per_head) * self.d_v
        start = row[tile, 6]
        return (
            row[tile, 0],
            head_o,
            v_offset,
            row[tile, 2],
            row[tile, 3],
            row[tile, 4],
            start,
            row[tile, 7] - start,
            head,
        )

    @cute.jit
    def item_entry(self, params: KdaPrefillParams, batch, head_o, v_offset, row):
        """Per-item ``(first slot, chunks per piece, head, v_offset, row)`` of sequence ``batch`` in
        the chain backward's piece table (``piece_chain.sequence_pieces``; unused without entry
        states). ``row`` is this thread's first state row (``entry_row``)."""
        slot0, span = Int32(0), Int32(1 << 30)
        if cutlass.const_expr(params.entry_states is not None):
            slot0, span = sequence_pieces(B_T, params.pieces, params.cu_seqlens, batch)
        return slot0, span, head_o, v_offset, row

    def entry_row(self, warp, lane):
        """The first state row (value dim) of this thread's 64-wide TMEM state loads: the
        ``16x256b`` rows ``r`` and ``r + 8``."""
        return warp % 4 * 16 + lane // 4

    @cute.jit
    def next_piece(self, entry, chunk, next_start, piece):
        """Advance ``(next_start, piece)``, the first piece starting at or after the previous
        chunk, to ``chunk``; return whether a piece starts there, and the two counters."""
        span = entry[1]
        while next_start < chunk:
            next_start += span
            piece += 1
        return next_start == chunk, next_start, piece

    @cute.jit
    def entry_quad(self, params: KdaPrefillParams, entry, piece, quad, row):
        """Global address of the four state values ``(row, 4 * quad .. 4 * quad + 3)`` of piece
        ``piece``. NOTE [Entry state layout]: ``entry_states`` is ``[slot, head, d_k // 4,
        d_v, 4]``, so a column quad's rows are contiguous and the warp stores here (a row pair
        per thread, as TMEM loads them) and the backward's seed loads coalesce."""
        slot0, _span, head_o, v_offset, _row = entry
        return params.entry_states[
            slot0 + piece, head_o, quad, row + v_offset, None
        ].iterator.toint()

    @cute.jit
    def store_entry(self, params: KdaPrefillParams, entry, piece, state, half: int, lane):
        """Store the fp32 key half ``half`` of the state entering piece ``piece`` (``state``,
        this thread's values as loaded from TMEM)."""
        row = entry[4]
        quads = self.d_k // 8  # per key half
        # 16x256b: rows row and row + 8, columns 8 m + 2 (lane % 4) + (0, 1).
        for m in cutlass.range_constexpr(quads // 2):
            quad = half * quads + 2 * m + lane % 4 // 2
            for r in cutlass.range_constexpr(2):
                addr = self.entry_quad(params, entry, piece, quad, row + 8 * r)
                vals = [state[4 * m + 2 * r], state[4 * m + 2 * r + 1]]
                st_global_v(addr + 8 * (lane % 2), vals, Float32)

    @cute.jit
    def store_seed_entry(self, params: KdaPrefillParams, entry, batch, value_dim, row_valid):
        """The first piece's entry state: the initial state row, or zeros."""
        head_o, v_offset = entry[2], entry[3]
        if row_valid:
            for i in cutlass.range_constexpr(self.d_k // 32):
                vals = [Float32(0.0)] * 32
                if cutlass.const_expr(params.state_in is not None):
                    src = params.state_in[batch, head_o, value_dim + v_offset, None]
                    vals = load_state(cute.local_tile(src, (32,), (i,)))
                for q in cutlass.range_constexpr(8):
                    addr = self.entry_quad(params, entry, Int32(0), 8 * i + q, value_dim)
                    st_global_v(addr, vals[4 * q : 4 * q + 4], Float32)

    @cute.jit
    def next_tile(self, sched, skip_fence=None):
        """The next tile of the item list; ``skip_fence`` as for the consume (its reason is
        ``AFTER_FENCE_COVERED``/``BEFORE_FENCE_COVERED``)."""
        reason = BEFORE_FENCE_COVERED if skip_fence == "before" else AFTER_FENCE_COVERED
        with sched.consume(skip_fence=skip_fence, reason=reason) as h:
            tile = h.data[0]
        return sched, tile

    # ---- load (warp 14): beta one chunk ahead, Q/K/Gate/V TMA, next item -----------------

    @role(warps=14, regs=56)
    @cute.jit
    def load(
        self,
        params: KdaPrefillParams,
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
    def load_item(self, params, fields, raw, beta, lane):
        """Beta (one chunk ahead) and the Q, K, Gate and V boxes of every chunk of one item."""
        _b, head_o, v_offset, _ws, write_end, compute_start, start, seqlen, head = fields
        head_q = head // params.q_ratio
        head_k = head // params.k_ratio
        head_v = head // params.v_ratio
        loads = (params.q_load, params.k_load, params.g_load, params.v_load)
        moves_rows = write_end > compute_start
        descs = sequence_descriptors(loads, start + seqlen, head, B_T, moves_rows)
        carry = Float32(0.0)
        token = compute_start * B_T + lane
        if lane < B_T and token < seqlen:
            carry = params.beta[start + token, head_o].to(Float32)
        for chunk in cutlass.range(compute_start, write_end, 1, unroll=1):
            with beta.produce() as bh:
                bh.access(write=True, by="threads")
                if lane < B_T:
                    sts_f32(params.s_beta + bh.index * (B_T * 4) + 4 * lane, carry)
            carry = Float32(0.0)
            token = (chunk + 1) * B_T + lane
            if lane < B_T and token < seqlen:
                carry = params.beta[start + token, head_o].to(Float32)
            rows = (start + chunk * B_T, cutlass.min(seqlen - chunk * B_T, B_T))
            raw = self.load_chunk(
                params, raw, rows, head_q, head_k, head_v, head_o, v_offset, descs
            )
        return raw, beta

    @cute.jit
    def load_chunk(self, params, raw, rows, head_q, head_k, head_v, head_o, v_offset, descs):
        """TMA one chunk's Q, K, Gate and V boxes (tokens ``rows = (token, valid)``, zero past
        them) into one ``raw`` stage through the item's ``descs``."""
        q_desc, k_desc, g_desc, v_desc = descs
        io, io_b = self.io_dtype, self.io_dtype.width // 8
        g_cols = 128 // (self.gate_dtype.width // 8)
        box = B_T * 128  # bytes of one 16-row 128-byte box
        with raw.produce() as h:
            h.access("Q", write=True, by="tma")
            h.access("K", write=True, by="tma")
            h.access("V", write=True, by="tma")
            h.access("Gate", write=True, by="tma")
            qk_stage = h.index * (self.d_k * B_T * io_b)
            bar = h.barrier
            for kb in cutlass.range_constexpr(self.d_k // 64):
                off = qk_stage + kb * box
                load_rows(
                    params.q_load,
                    io,
                    params.s_q + off,
                    params.box_io,
                    rows,
                    head_q,
                    kb,
                    64,
                    bar,
                    q_desc,
                )
                load_rows(
                    params.k_load,
                    io,
                    params.s_k + off,
                    params.box_io,
                    rows,
                    head_k,
                    kb,
                    64,
                    bar,
                    k_desc,
                )
            g_stage = h.index * (self.d_k * B_T * (self.gate_dtype.width // 8))
            for kb in cutlass.range_constexpr(self.d_k // g_cols):
                load_rows(
                    params.g_load,
                    self.gate_dtype,
                    params.s_g + g_stage + kb * box,
                    params.box_g,
                    rows,
                    head_o,
                    kb,
                    g_cols,
                    bar,
                    g_desc,
                )
            v_stage = h.index * (self.d_v * B_T * io_b)
            for kb in cutlass.range_constexpr(self.d_v // 64):
                load_rows(
                    params.v_load,
                    io,
                    params.s_v + v_stage + kb * box,
                    params.box_io,
                    rows,
                    head_v,
                    v_offset // 64 + kb,
                    64,
                    bar,
                    v_desc,
                )
        return raw

    # ---- compute group 0 (warps 0-7): gate scan, decay operands, left state half --------

    @role(warps=[range(4), range(4, 8)], regs=160, shared_body=True)
    @cute.jit
    def cg0(
        self,
        params: KdaPrefillParams,
        *,
        stage: Instance,
        raw: Consumer,
        kk: Producer,
        qk: Producer,
        sched: Consumer,
        work: WorkCursor,
        tstate: Barriers,
        tmem: Tmem,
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
        prefix_offsets = [opaque_i32(seg_base + swz128(j ^ segment, col, 4)) for j in range(8)]
        if cutlass.const_expr(self.gate == "fp32"):
            gate_offsets = [opaque_i32(seg_base + swz128(j, col, 4)) for j in range(8)]
        else:
            raw_seg = channel // 64
            raw_col = channel - raw_seg * 64
            gate_offsets = [
                opaque_i32(raw_seg * (B_T * 64) + swz128(j, raw_col, 2)) for j in range(8)
            ]
        pack_col = opaque_i32(2 * (lane % 4))
        pack_col_x = opaque_i32(2 * (lane % 4) ^ 4)
        decay_row = warp * 4 + lane // 8
        lane_in_row = lane - (lane // 8) * 8
        lane_base = tmem.base.toint() + (
            (32 * (warp % 4)) << 16
        )  # warp-uniform: this subpartition
        state_col = lane_base + tmem.cols("state")
        sin_col = lane_base + tmem.cols("sin")
        barrier = self.exchange_sync[stage]
        entry_row = self.entry_row(warp, lane)
        raw_next = Int32(0)  # next raw epoch this instance takes (both instances join raw)
        while work.valid:
            unit, _, _ = work.item
            total = params.work_count[0]
            tile = Int32(unit)
            cum_base = Int32(0)
            while tile < total:
                batch, head_o, v_offset, _ws, write_end, compute_start, _s, seqlen, _t = self.item(
                    params, tile
                )
                entry = self.item_entry(params, batch, head_o, v_offset, entry_row)
                row = (warp % 4) * (self.d_v // 4) + lane % (self.d_v // 4)
                checkpoint = checkpoint_row(
                    params.checkpoints, params.state_indices, batch, seqlen, head_o, row + v_offset
                )
                next_start, piece, starts = Int32(0), Int32(0), cutlass.Boolean(False)
                n_local = write_end - compute_start
                for local in cutlass.range((stage + cum_base) & 1, n_local, 2, unroll=1):
                    c = cum_base + local
                    if raw_next < c:  # the other instance's chunk: release its stage
                        raw.consume_unread(skip_fence="both", reason=BOTH_FENCES_COVERED)
                    raw_next = c + 1
                    if cutlass.const_expr(params.entry_states is not None):
                        starts, next_start, piece = self.next_piece(
                            entry, compute_start + local, next_start, piece
                        )
                    raw, kk, qk = self.cg0_chunk(
                        params,
                        raw,
                        kk,
                        qk,
                        tstate,
                        c,
                        barrier,
                        (compute_start + local) * B_T,
                        seqlen,
                        local,
                        lane,
                        decay_row,
                        lane_in_row,
                        prefix_offsets,
                        gate_offsets,
                        seg_base,
                        segment,
                        col,
                        pack_col,
                        pack_col_x,
                        state_col,
                        sin_col,
                        (entry, starts, piece),
                        checkpoint,
                    )
                cum_base += n_local
                sched, tile = self.next_tile(sched, skip_fence="before")
            work.advance()
        return raw, kk, qk, sched, work

    @cute.jit
    def cg0_chunk(
        self,
        params,
        raw,
        kk,
        qk,
        tstate,
        c,
        barrier,
        chunk_start,
        seqlen,
        local,
        lane,
        decay_row,
        lane_in_row,
        prefix_offsets,
        gate_offsets,
        seg_base,
        segment,
        col,
        pack_col,
        pack_col_x,
        state_col,
        sin_col,
        entry,
        checkpoint,
    ):
        """One chunk; ``entry = (item entry, starts, piece)`` stores the left key half of the
        state entering the chunk when piece ``piece`` starts there."""
        io = self.io_dtype
        d_k = self.d_k
        dk_halves = d_k // 64
        channel_rows = d_k // 4
        store_rows = B_T * channel_rows // 32
        store_row_base = (lane // channel_rows) * store_rows
        rh = raw.wait(skip_fence="both", reason=BOTH_FENCES_COVERED)
        rh.access("Q", read=True, by="threads")
        rh.access("K", read=True, by="threads")
        rh.access("Gate", read=True, by="threads")
        g_stage_bytes = d_k * B_T * (self.gate_dtype.width // 8)
        s_gate = params.s_g + rh.index * g_stage_bytes
        # ---- gate prefix scan (log2 domain), exp2 -------------------------------------------
        g = cute.make_rmem_tensor((B_T,), Float32)
        for row in cutlass.range_constexpr(B_T):
            if cutlass.const_expr(self.gate == "fp32"):
                raw_g = lds_f32(s_gate + 4 * (gate_offsets[row % 8] + row * 32))
            else:
                raw_g = lds_16_f32(
                    s_gate + 2 * (gate_offsets[row % 8] + row * 64), self.gate_dtype
                )
            g[row] = raw_g * Float32(LOG2_E)
        if cutlass.const_expr(self.gate == "fp32"):
            # The exp2(g) stores below go in place over this raw gate stage, into slots that
            # only this warp read: the warp sync orders every lane's reads before them.
            cute.arch.sync_warp()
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
            g[row] = cute.math.exp2(g[row], fastmath=self.fastmath)
        if cutlass.const_expr(self.gate == "fp32"):
            s_ex = s_gate  # in place over this raw gate stage
        else:
            s_ex = params.s_ex + (c & (self.ex_stages - 1)) * (d_k * B_T * 4)
        for row_off in cutlass.range_constexpr(store_rows):
            if cutlass.const_expr(channel_rows < 32):
                row = store_row_base + row_off
                value = g[row_off + B_T // 2] if lane >= channel_rows else g[row_off]
                idx = seg_base + swz128(row ^ segment, row * 32 + col, 4)
            else:
                value = g[row_off]
                idx = prefix_offsets[row_off % 8] + row_off * 32
            sts_f32(s_ex + 4 * idx, value)
        barrier.sync(aligned=True, skip_fence="both", reason=BOTH_FENCES_COVERED)
        warp_arrive(self.barrier_ptr("exchange") + (c & (self.ex_stages - 1)), fence=False)

        # ---- raw Q / K rows (zeroed past the sequence end), exp2(g) of the row ---------------
        qk_stage = rh.index * (d_k * B_T * 2)
        q_words = []
        k_words = []
        row_valid = chunk_start + decay_row < seqlen
        for half in cutlass.range_constexpr(dk_halves):
            idx = box128(decay_row, half * 64 + lane_in_row * 8)
            qw = lds_v4(params.s_q + qk_stage + 2 * idx)
            kw = lds_v4(params.s_k + qk_stage + 2 * idx)
            if ragged:
                for i in cutlass.range_constexpr(4):
                    qw[i] = qw[i] if row_valid else Int32(0)
                    kw[i] = kw[i] if row_valid else Int32(0)
            q_words += qw
            k_words += kw
        raw_q = []
        raw_k = []
        for i in cutlass.range_constexpr(dk_halves * 4):
            lo, hi = f16x2_to_f32(q_words[i], dtype=io)
            raw_q += [lo, hi]
            lo, hi = f16x2_to_f32(k_words[i], dtype=io)
            raw_k += [lo, hi]
        exp_g = []
        for half in cutlass.range_constexpr(dk_halves):
            dim_base = half * 64 + lane_in_row * 8
            for grp in cutlass.range_constexpr(2):
                f_dim = dim_base + grp * 4
                exp_g += lds_v4_f32(s_ex + gate_offset(decay_row, f_dim, d_k))

        # ---- K decay / K inv / K restore ---------------------------------------------------
        kd_pack = []
        ki_pack = []
        kr_pack = []
        kd32 = []  # fp32 K_decay / K_inv for the tf32 tiles (tf32 decay products)
        ki32 = []
        for half in cutlass.range_constexpr(dk_halves):
            dim_base = half * 64 + lane_in_row * 8
            exp_last = []
            for grp in cutlass.range_constexpr(2):
                f_dim = dim_base + grp * 4
                exp_last += lds_v4_f32(s_ex + gate_offset(B_T - 1, f_dim, d_k))
            for p in cutlass.range_constexpr(4):
                r0 = half * 8 + 2 * p
                kd0, kd1 = fmul2(raw_k[r0], raw_k[r0 + 1], exp_g[r0], exp_g[r0 + 1])
                kd_pack.append(fp32_to_fp16(kd0, kd1, dtype=io))
                inv0 = cute.math.rcp(exp_g[r0], approx=True, ftz=self.fastmath)
                inv1 = cute.math.rcp(exp_g[r0 + 1], approx=True, ftz=self.fastmath)
                ki0, ki1 = fmul2(raw_k[r0], raw_k[r0 + 1], inv0, inv1)
                if cutlass.const_expr(self.tf32_decay):
                    kd32 += [kd0, kd1]
                    ki32 += [ki0, ki1]
                elif cutlass.const_expr(not self.shared_factors):
                    ki_pack.append(fp32_to_fp16(ki0, ki1, dtype=io))
                kr0, kr1 = fmul2(ki0, ki1, exp_last[2 * p], exp_last[2 * p + 1])
                kr_pack.append(fp32_to_fp16(kr0, kr1, dtype=io))
        kh = kk.acquire(skip_fence="both", reason=BOTH_FENCES_COVERED)
        kh.access("Kdecay", write=True, by="threads")
        if cutlass.const_expr(self.tf32_decay):
            tiles32 = [
                (kh.view(name, write=True).iterator.toint(), vals)
                for name, vals in (("Kinv", ki32), ("Kdecay32", kd32))
            ]
        elif cutlass.const_expr(not self.shared_factors):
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
            elif cutlass.const_expr(not self.shared_factors):
                st_shared_v4(params.s_kinv + off, ki_pack[4 * half : 4 * half + 4])
            st_shared_v4(params.s_kdecay + off, kd_pack[4 * half : 4 * half + 4])
        kh.commit()

        # ---- Q decay, K restore --------------------------------------------------------------
        qd_pack = []
        qd32 = []
        for i in cutlass.range_constexpr(dk_halves * 4):
            qd0, qd1 = fmul2(raw_q[2 * i], raw_q[2 * i + 1], exp_g[2 * i], exp_g[2 * i + 1])
            qd_pack.append(fp32_to_fp16(qd0, qd1, dtype=io))
            if cutlass.const_expr(self.tf32_decay):
                qd32 += [qd0, qd1]
        qh = qk.acquire()
        qh.access("Qdecay", write=True, by="threads")
        qh.access("Krestore", write=True, by="threads")
        if cutlass.const_expr(self.tf32_decay):
            s_qd32 = qh.view("Qdecay32", write=True).iterator.toint()
        decay_stage = qh.index * (d_k * B_T * 2)
        for half in cutlass.range_constexpr(dk_halves):
            off = decay_stage + 2 * box128(decay_row, half * 64 + lane_in_row * 8)
            st_shared_v4(params.s_qdecay + off, qd_pack[4 * half : 4 * half + 4])
            if cutlass.const_expr(self.tf32_decay):
                sts_tf32x8(
                    s_qd32,
                    decay_row,
                    half * 64 + lane_in_row * 8,
                    qd32[8 * half : 8 * half + 8],
                    d_k,
                )
        for half in cutlass.range_constexpr(dk_halves):
            off = decay_stage + 2 * box128(decay_row, half * 64 + lane_in_row * 8)
            st_shared_v4(params.s_krestore + off, kr_pack[4 * half : 4 * half + 4])
        qh.commit(skip_fence="before", reason=BEFORE_FENCE_COVERED)

        # ---- left key half of the state: fp16 operand, then decay by exp2(g_last) -----------
        if c > 0:  # the previous chunk's left update has landed
            with self.trace_region("sacc_l.wait"):
                spin_wait(tstate + SACC_L + ((c - 1) & 1), ((c - 1) >> 1) & 1)
        if local > 0:
            store_checkpoint(checkpoint, chunk_start, state_col, lane < self.d_v // 4, 0, d_k // 2)
            state = cute.make_rmem_tensor((d_k // 2,), Float32)
            # Ordered before the state update (UIN) by the SIN store below and its wait::st.
            if cutlass.const_expr(self.d_v == 128):
                blocks = [tmem_ld("32x32b", 32, state_col + b * 32) for b in range(dk_halves)]
                for b in cutlass.range_constexpr(dk_halves):
                    for i in cutlass.range_constexpr(32):
                        state[b * 32 + i] = blocks[b][i]
                for b in cutlass.range_constexpr(dk_halves):
                    words = [
                        fp32_to_fp16(blocks[b][2 * i], blocks[b][2 * i + 1], dtype=io)
                        for i in range(16)
                    ]
                    tmem_st("32x32b", sin_col + b * 16, words)
            else:
                vals = tmem_ld("16x256b", d_k // 16, state_col)
                for i in cutlass.range_constexpr(d_k // 4):
                    state[i] = vals[i]
                words = []
                for m in cutlass.range_constexpr(d_k // 16):
                    words.append(fp32_to_fp16(vals[4 * m], vals[4 * m + 1], dtype=io))
                    words.append(fp32_to_fp16(vals[4 * m + 2], vals[4 * m + 3], dtype=io))
                tmem_st("16x128b", sin_col, words)
            cute.arch.fence_view_async_tmem_store()
            warp_arrive(tstate + SIN_L)
            if cutlass.const_expr(params.entry_states is not None):  # noqa: SIM102 (static, then dynamic)
                if entry[1]:
                    self.store_entry(params, entry[0], entry[2], state, 0, lane)
            if cutlass.const_expr(self.d_v == 128):
                for b in cutlass.range_constexpr(dk_halves):
                    scaled = []
                    for grp in cutlass.range_constexpr(8):
                        f = lds_v4_f32(s_ex + gate_offset(B_T - 1, b * 32 + grp * 4, d_k))
                        for t in cutlass.range_constexpr(2):
                            s0, s1 = fmul2(
                                state[b * 32 + grp * 4 + 2 * t],
                                state[b * 32 + grp * 4 + 2 * t + 1],
                                f[2 * t],
                                f[2 * t + 1],
                            )
                            scaled += [s0, s1]
                    tmem_st("32x32b", state_col + b * 32, scaled)
            else:
                scaled = []
                for m in cutlass.range_constexpr(d_k // 16):
                    dim = 8 * m
                    seg = dim // 32
                    sxor = (7 ^ (seg & 7)) * 4
                    base = seg * (B_T * 32) + (B_T - 1) * 32 + ((dim % 32) ^ (sxor & 0x18))
                    f = lds_v2_f32(
                        s_ex
                        + 4 * (base + (pack_col_x if cutlass.const_expr(sxor & 4) else pack_col))
                    )
                    s0, s1 = fmul2(state[4 * m], state[4 * m + 1], f[0], f[1])
                    s2, s3 = fmul2(state[4 * m + 2], state[4 * m + 3], f[0], f[1])
                    scaled += [s0, s1, s2, s3]
                tmem_st("16x256b", state_col, scaled)
            cute.arch.fence_view_async_tmem_store()
        warp_arrive(tstate + UIN)  # the left half is decayed (with CG1's U operand)
        rh.release()
        return raw, kk, qk

    # ---- compute group 1 (warps 8-11): seed, right state half, O drain, Y / U staging ----

    @role(warps=range(8, 12), regs=136)
    @cute.jit
    def cg1(
        self,
        params: KdaPrefillParams,
        *,
        raw: Consumer,
        beta: Consumer,
        exchange: Consumer,
        o_acc: Consumer,
        o_smem: Producer,
        sched: Consumer,
        work: WorkCursor,
        tstate: Barriers,
        tmem: Tmem,
        me: Local,
    ):
        lane, warp = me.lane, me.warp
        ov_row = (lane // 16) * 8 + (lane & 7)
        ov_col = ((lane // 8) & 1) * 8
        if cutlass.const_expr(self.d_v == 128):
            value_dim = warp * 32 + lane
            value_base = warp * 32
            row_valid = cutlass.Boolean(True)
        else:
            value_dim = warp * 16 + lane % 16
            value_base = warp * 16
            row_valid = lane < 16
        lane_base = tmem.base.toint() + (
            (32 * (warp % 4)) << 16
        )  # warp-uniform: this subpartition
        names = ["state", "sin", "qs", "ks", "u", "yin", "uin"]
        if cutlass.const_expr(self.tf32_solve):
            names += ["u32"]
        cols = {name: tmem.cols(name) for name in names}
        ov_lo = box128(ov_row, value_base + ov_col)
        ov_hi = box128(ov_row, value_base + 16 + ov_col)
        pack_col = opaque_i32(2 * (lane % 4))
        pack_col_x = opaque_i32(2 * (lane % 4) ^ 4)
        geo = (lane, lane_base, cols, ov_lo, ov_hi, pack_col, pack_col_x, value_dim, row_valid)
        entry_row = self.entry_row(warp, lane)
        # Completed waits on the KS and U accumulators and on the right-half state updates.
        n_ks = Int32(0)
        n_u = Int32(0)
        n_upd = Int32(0)
        n_raw = Int32(0)  # chunks consumed from raw and beta (see raw_beta_wait)
        while work.valid:
            unit, _, _ = work.item
            total = params.work_count[0]
            tile = Int32(unit)
            while tile < total:
                batch, head_o, v_offset, _ws, write_end, compute_start, _s, seqlen, _t = self.item(
                    params, tile
                )
                n_local = write_end - compute_start
                slot, active, load_initial, clear_empty = resolve_paged_state(
                    batch, params.state_indices, params.has_initial_state
                )
                seed = cutlass.Boolean(False)
                if cutlass.const_expr(self.use_initial_state):
                    seed = compute_start == 0
                seed_row = batch
                if cutlass.const_expr(self.paged_state > 0):
                    seed_row = slot
                entry = self.item_entry(params, batch, head_o, v_offset, entry_row)
                checkpoint = checkpoint_row(
                    params.checkpoints,
                    params.state_indices,
                    batch,
                    seqlen,
                    head_o,
                    value_dim + v_offset,
                )
                next_start, piece, starts = Int32(0), Int32(0), cutlass.Boolean(False)
                if cutlass.const_expr(params.entry_states is not None):  # noqa: SIM102 (static, then dynamic)
                    if n_local > 0:
                        self.store_seed_entry(params, entry, batch, value_dim, row_valid)
                if n_local > 0:
                    exchange, n_ks, n_u = self.cg1_first(
                        params,
                        raw,
                        beta,
                        exchange,
                        tstate,
                        n_raw,
                        n_ks,
                        n_u,
                        geo,
                        seed,
                        seed_row,
                        head_o,
                        v_offset,
                        load_initial,
                        compute_start * B_T,
                        seqlen,
                    )
                for local in cutlass.range(1, n_local, 1, unroll=1):
                    if cutlass.const_expr(params.entry_states is not None):
                        starts, next_start, piece = self.next_piece(
                            entry, compute_start + local, next_start, piece
                        )
                    exchange, o_acc, o_smem, n_ks, n_u, n_upd = self.cg1_chunk(
                        params,
                        raw,
                        beta,
                        exchange,
                        o_acc,
                        o_smem,
                        tstate,
                        n_raw + local,
                        n_ks,
                        n_u,
                        n_upd,
                        geo,
                        active,
                        (compute_start + local) * B_T,
                        seqlen,
                        (entry, starts, piece),
                        checkpoint,
                    )
                n_raw += n_local
                if n_local > 0:
                    with self.trace_region("sacc_r.wait"):
                        # The last update; drain_o's O wait fences its TMEM loads.
                        spin_wait(tstate + SACC_R + (n_upd & 1), (n_upd >> 1) & 1, fence=False)
                    n_upd += 1
                    o_acc, o_smem = self.drain_o(params, o_acc, o_smem, geo, active)
                    store_checkpoint(
                        checkpoint,
                        write_end * B_T,
                        lane_base + cols["state"],
                        row_valid,
                        0,
                        self.d_k,
                    )
                final_dst = params.work_items[tile, FINAL_DST]
                if cutlass.const_expr(self.store_final_state):
                    self.final_state(
                        params,
                        geo,
                        batch,
                        head_o,
                        v_offset,
                        seqlen,
                        final_dst,
                        slot,
                        active,
                        clear_empty,
                    )
                sched, tile = self.next_tile(sched)
            work.advance()
        return raw, beta, exchange, o_acc, o_smem, sched, work

    @cute.jit
    def cg1_first(
        self,
        params,
        raw,
        beta,
        exchange,
        tstate,
        n_raw,
        n_ks,
        n_u,
        geo,
        seed,
        seed_row,
        head_o,
        v_offset,
        load_initial,
        chunk_start,
        seqlen,
    ):
        """Seed both state halves if needed, then stage Y and U for the first chunk."""
        lane, lane_base, cols, _lo, _hi, _pc, _pcx, _vd, _rv = geo
        io = self.io_dtype
        # Without an initial state no seed loads TMEM before the next fenced wait.
        skip = None if self.use_initial_state else "after"
        eh = exchange.wait(skip_fence=skip, reason=AFTER_FENCE_COVERED)
        s_ex = params.s_g + eh.index * (self.d_k * B_T * 4)
        if cutlass.const_expr(self.gate != "fp32"):
            s_ex = params.s_ex + eh.index * (self.d_k * B_T * 4)
        if cutlass.const_expr(self.use_initial_state):  # noqa: SIM102 (static, then dynamic)
            if seed:
                self.seed_state(
                    params, geo, tstate, seed_row, head_o, v_offset, load_initial, s_ex
                )
        stage = raw_beta_wait(raw, beta, n_raw, self.raw_stages)
        v_lo, v_hi = self.load_v(params, stage, geo, chunk_start, seqlen)
        s_beta = params.s_beta + stage * (B_T * 4)
        betas = []
        for r in cutlass.range_constexpr(4):
            token0 = ((r // 2) * 4 + (lane & 3)) * 2
            betas.append((lds_f32(s_beta + 4 * token0), lds_f32(s_beta + 4 * token0 + 4)))
        y_lo = [Float32(0.0)] * 8
        y_hi = [Float32(0.0)] * 8
        if seed:
            with self.trace_region("ks.wait"):
                spin_wait(tstate + KS, n_ks & 1)
            n_ks += 1
            # Ordered before KS(c+1) by stage_y's Y store and its wait::st.
            ks_lo = tmem_ld("16x256b", 2, lane_base + cols["ks"])
            for r in cutlass.range_constexpr(4):
                y_lo[2 * r], y_lo[2 * r + 1] = beta_residual(
                    v_lo[r], *betas[r], ks_lo[2 * r], ks_lo[2 * r + 1], io, True
                )
            if cutlass.const_expr(self.d_v == 128):
                ks_hi = tmem_ld("16x256b", 2, lane_base + (16 << 16) + cols["ks"])
                for r in cutlass.range_constexpr(4):
                    y_hi[2 * r], y_hi[2 * r + 1] = beta_residual(
                        v_hi[r], *betas[r], ks_hi[2 * r], ks_hi[2 * r + 1], io, True
                    )
        else:
            for r in cutlass.range_constexpr(4):
                y_lo[2 * r], y_lo[2 * r + 1] = beta_residual(
                    v_lo[r], *betas[r], None, None, io, False
                )
                if cutlass.const_expr(self.d_v == 128):
                    y_hi[2 * r], y_hi[2 * r + 1] = beta_residual(
                        v_hi[r], *betas[r], None, None, io, False
                    )
        self.stage_y(tstate, geo, y_lo, y_hi)
        n_u = self.stage_u(tstate, n_u, geo)
        raw_beta_release(raw, beta, stage)
        eh.release(signal=False)  # signal-only channel (see __init__)
        return exchange, n_ks, n_u

    @cute.jit
    def seed_state(self, params, geo, tstate, seed_row, head_o, v_offset, load_initial, s_ex):
        """Initial state row -> fp16 state operand (left half, then right, each published as
        soon as it is stored) and fp32 state decayed by the first chunk's exp2(g_last)."""
        _l, lane_base, cols, _lo, _hi, _pc, _pcx, value_dim, _rv = geo
        io = self.io_dtype
        src = params.state_in[seed_row, head_o, value_dim + v_offset, None]
        for half in cutlass.range_constexpr(2):
            blocks = range(half * (self.d_k // 32), (half + 1) * (self.d_k // 32))
            tile = cute.local_tile(src, (self.d_k // 2,), (half,))
            vals = load_seed(tile, self.state_align, load_initial)
            vecs = [vals[16 * j : 16 * j + 16] for j in range(len(blocks))]
            for j, i in enumerate(blocks):
                words = [
                    fp32_to_fp16(vecs[j][2 * p], vecs[j][2 * p + 1], dtype=io) for p in range(8)
                ]
                tmem_st("32x32b", lane_base + cols["sin"] + i * 8, words)
            cute.arch.fence_view_async_tmem_store()
            warp_arrive(tstate + (SIN_L if half == 0 else SIN_R))
            for j, i in enumerate(blocks):
                scaled = []
                for grp in cutlass.range_constexpr(4):
                    f = lds_v4_f32(s_ex + gate_offset(B_T - 1, i * 16 + grp * 4, self.d_k))
                    for t in cutlass.range_constexpr(2):
                        s0, s1 = fmul2(
                            vecs[j][grp * 4 + 2 * t],
                            vecs[j][grp * 4 + 2 * t + 1],
                            f[2 * t],
                            f[2 * t + 1],
                        )
                        scaled += [s0, s1]
                tmem_st("32x32b", lane_base + cols["state"] + i * 16, scaled)
        cute.arch.fence_view_async_tmem_store()

    @cute.jit
    def load_v(self, params, stage, geo, chunk_start, seqlen):
        """This thread's transposed V pairs (``ldmatrix.trans``), zeroed past the sequence end."""
        lane, _lb, _c, ov_lo, ov_hi, _pc, _pcx, _vd, _rv = geo
        s_v = params.s_v + stage * (self.d_v * B_T * 2)
        v_lo = ldmatrix(s_v + 2 * ov_lo, 4, trans=True)
        v_hi = [Int32(0)] * 4
        if cutlass.const_expr(self.d_v == 128):
            v_hi = ldmatrix(s_v + 2 * ov_hi, 4, trans=True)
        if chunk_start + B_T > seqlen:
            valid = seqlen - chunk_start
            for r in cutlass.range_constexpr(4):
                token0 = ((r // 2) * 4 + (lane & 3)) * 2
                v_lo[r] = mask_pair(v_lo[r], token0, valid)
                v_hi[r] = mask_pair(v_hi[r], token0, valid)
        return v_lo, v_hi

    @cute.jit
    def stage_y(self, tstate, geo, y_lo, y_hi):
        """Round the FP32 residual Y to the solve dtype and publish it to the MMA warp."""
        _l, lane_base, cols, _lo, _hi, _pc, _pcx, _vd, _rv = geo
        rows = [
            (lane_base + h + cols["yin"], y)
            for h, y in zip(row_halves(self.d_v == 128), (y_lo, y_hi))
        ]
        store_solve_operand(rows, self.solve_type)
        cute.arch.fence_view_async_tmem_store()
        warp_arrive(tstate + YIN)

    @cute.jit
    def stage_u(self, tstate, n_u, geo):
        """Publish the solved U in the input dtype for the state update (UIN), then in TF32
        for A @ U (U32) if the solve uses TF32."""
        _l, lane_base, cols, _lo, _hi, _pc, _pcx, _vd, _rv = geo
        with self.trace_region("u.wait"):
            spin_wait(tstate + U, n_u & 1)
        # Ordered before U(c+1) by the UIN stores below and their wait::st.
        if cutlass.const_expr(self.tf32_solve):
            halves = row_halves(self.d_v == 128)
            u = [tmem_ld("16x256b", 2, lane_base + h + cols["u"]) for h in halves]
            for h, f in zip(halves, u):
                tmem_st("16x128b", lane_base + h + cols["uin"], pack_fragment(f, self.io_dtype))
            cute.arch.fence_view_async_tmem_store()
            warp_arrive(tstate + UIN)
            store_solve_operand(
                [(lane_base + h + cols["u32"], f) for h, f in zip(halves, u)], Float32
            )
            cute.arch.fence_view_async_tmem_store()
            warp_arrive(tstate + U32)
        else:
            vals = tmem_ld("32x32b", B_T, lane_base + cols["u"])
            words = [
                fp32_to_fp16(vals[2 * i], vals[2 * i + 1], dtype=self.io_dtype) for i in range(8)
            ]
            tmem_st("32x32b", lane_base + cols["uin"], words)
            cute.arch.fence_view_async_tmem_store()
            warp_arrive(tstate + UIN)
        return n_u + 1

    @cute.jit
    def load_o(self, geo, slot):
        """Chunk ``slot``'s O accumulator tile ``(lo, hi)`` (``16x256b`` layout)."""
        _l, lane_base, cols, _lo, _hi, _pc, _pcx, _vd, _rv = geo
        two = self.d_v == 128
        o = [
            tmem_ld("16x256b", 2, lane_base + h + cols["qs"] + slot * B_T) for h in row_halves(two)
        ]
        return o[0], (o[1] if two else [Float32(0.0)] * 8)

    @cute.jit
    def cg1_chunk(
        self,
        params,
        raw,
        beta,
        exchange,
        o_acc,
        o_smem,
        tstate,
        n_raw,
        n_ks,
        n_u,
        n_upd,
        geo,
        active,
        chunk_start,
        seqlen,
        entry,
        checkpoint,
    ):
        """A chunk after the first: right state half, the previous chunk's O, Y, U; ``entry`` as
        in ``cg0_chunk`` for the right key half."""
        lane, lane_base, cols, ov_lo, ov_hi, pack_col, pack_col_x, _vd, row_valid = geo
        io = self.io_dtype
        d_k = self.d_k
        half_blocks = d_k // 32
        stage = raw_beta_wait(raw, beta, n_raw, self.raw_stages, fence=False)
        with self.trace_region("sacc_r.wait"):
            spin_wait(tstate + SACC_R + (n_upd & 1), (n_upd >> 1) & 1)
        n_upd += 1
        store_checkpoint(
            checkpoint, chunk_start, lane_base + cols["state"], row_valid, d_k // 2, d_k // 2
        )
        state = cute.make_rmem_tensor((d_k // 2,), Float32)
        # Ordered before the state update (UIN) by the SIN store below and its wait::st.
        if cutlass.const_expr(self.d_v == 128):
            for j in cutlass.range_constexpr(half_blocks):
                vals = tmem_ld("32x32b", 16, lane_base + cols["state"] + (half_blocks + j) * 16)
                for i in cutlass.range_constexpr(16):
                    state[j * 16 + i] = vals[i]
        else:
            vals = tmem_ld("16x256b", d_k // 16, lane_base + cols["state"] + d_k // 2)
            for i in cutlass.range_constexpr(d_k // 4):
                state[i] = vals[i]
        oh = o_smem.acquire()
        if cutlass.const_expr(self.d_v == 128):
            for j in cutlass.range_constexpr(half_blocks):
                words = [
                    fp32_to_fp16(state[j * 16 + 2 * p], state[j * 16 + 2 * p + 1], dtype=io)
                    for p in range(8)
                ]
                tmem_st("32x32b", lane_base + cols["sin"] + (half_blocks + j) * 8, words)
        else:
            words = []
            for m in cutlass.range_constexpr(d_k // 16):
                words.append(fp32_to_fp16(state[4 * m], state[4 * m + 1], dtype=io))
                words.append(fp32_to_fp16(state[4 * m + 2], state[4 * m + 3], dtype=io))
            tmem_st("16x128b", lane_base + cols["sin"] + d_k // 4, words)
        if cutlass.const_expr(params.entry_states is not None):  # noqa: SIM102 (static, then dynamic)
            if entry[1]:
                self.store_entry(params, entry[0], entry[2], state, 1, lane)
        eh = exchange.wait(skip_fence="after", reason=AFTER_FENCE_COVERED)
        s_ex = params.s_g + eh.index * (d_k * B_T * 4)
        if cutlass.const_expr(self.gate != "fp32"):
            s_ex = params.s_ex + eh.index * (d_k * B_T * 4)
        scaled = cute.make_rmem_tensor((d_k // 2,), Float32)
        if cutlass.const_expr(self.d_v == 128):
            for j in cutlass.range_constexpr(half_blocks):
                for grp in cutlass.range_constexpr(4):
                    dim = (half_blocks + j) * 16 + grp * 4
                    f = lds_v4_f32(s_ex + gate_offset(B_T - 1, dim, d_k))
                    for t in cutlass.range_constexpr(2):
                        k = j * 16 + grp * 4 + 2 * t
                        scaled[k], scaled[k + 1] = fmul2(
                            state[k], state[k + 1], f[2 * t], f[2 * t + 1]
                        )
        else:
            for m in cutlass.range_constexpr(d_k // 16):
                dim = d_k // 2 + 8 * m
                seg = dim // 32
                sxor = (7 ^ (seg & 7)) * 4
                base = seg * (B_T * 32) + (B_T - 1) * 32 + ((dim % 32) ^ (sxor & 0x18))
                f = lds_v2_f32(
                    s_ex + 4 * (base + (pack_col_x if cutlass.const_expr(sxor & 4) else pack_col))
                )
                scaled[4 * m], scaled[4 * m + 1] = fmul2(
                    state[4 * m], state[4 * m + 1], f[0], f[1]
                )
                scaled[4 * m + 2], scaled[4 * m + 3] = fmul2(
                    state[4 * m + 2], state[4 * m + 3], f[0], f[1]
                )
        cute.arch.fence_view_async_tmem_store()
        warp_arrive(tstate + SIN_R)
        oa = o_acc.wait()
        # Ordered before oa.release() by the state store below and stage_y's wait::st.
        o_lo, o_hi = self.load_o(geo, oa.index)
        if cutlass.const_expr(self.d_v == 128):
            for j in cutlass.range_constexpr(half_blocks):
                tmem_st(
                    "32x32b",
                    lane_base + cols["state"] + (half_blocks + j) * 16,
                    [scaled[j * 16 + i] for i in range(16)],
                )
        else:
            tmem_st(
                "16x256b",
                lane_base + cols["state"] + d_k // 2,
                [scaled[i] for i in range(d_k // 4)],
            )
        self.stage_o(params, oh, o_lo, o_hi, ov_lo, ov_hi, active)
        # ---- Y = beta (V - K_decay S), U -------------------------------------------------------
        v_lo, v_hi = self.load_v(params, stage, geo, chunk_start, seqlen)
        s_beta = params.s_beta + stage * (B_T * 4)
        with self.trace_region("ks.wait"):
            spin_wait(tstate + KS, n_ks & 1)
        n_ks += 1
        # Ordered before KS(c+1) by stage_y's Y store and its wait::st.
        ks_lo = tmem_ld("16x256b", 2, lane_base + cols["ks"])
        ks_hi = [Float32(0.0)] * 8
        if cutlass.const_expr(self.d_v == 128):
            ks_hi = tmem_ld("16x256b", 2, lane_base + (16 << 16) + cols["ks"])
        y_lo = []
        y_hi = [Float32(0.0)] * 8
        for r in cutlass.range_constexpr(4):
            token0 = ((r // 2) * 4 + (lane & 3)) * 2
            b0 = lds_f32(s_beta + 4 * token0)
            b1 = lds_f32(s_beta + 4 * token0 + 4)
            y_lo += beta_residual(v_lo[r], b0, b1, ks_lo[2 * r], ks_lo[2 * r + 1], io, True)
            if cutlass.const_expr(self.d_v == 128):
                y_hi[2 * r], y_hi[2 * r + 1] = beta_residual(
                    v_hi[r], b0, b1, ks_hi[2 * r], ks_hi[2 * r + 1], io, True
                )
        self.stage_y(tstate, geo, y_lo, y_hi)
        # Publish the staged O only now: its smem_async commit fence (MEMBAR.ALL.CTA) stalls the
        # warp, which between SIN_R and Y lay on the per-chunk recurrence; here it overlaps the
        # U wait (0.9% at d128, 3% at d64). Needs QS_STAGES >= 2 (see its declaration).
        oh.commit(skip_fence="before", reason=BEFORE_FENCE_COVERED)
        oa.release(skip_fence="before", reason=BEFORE_FENCE_COVERED)
        n_u = self.stage_u(tstate, n_u, geo)
        raw_beta_release(raw, beta, stage)
        eh.release(signal=False)  # signal-only channel (see __init__)
        return exchange, o_acc, o_smem, n_ks, n_u, n_upd

    @cute.jit
    def stage_o(self, params, oh, o_lo, o_hi, ov_lo, ov_hi, active):
        """Scale one O accumulator tile and stage it (``stmatrix.trans``) for the TMA store."""
        oh.access(write=True, by="threads")
        s_o = params.s_o + oh.index * (B_T * self.d_v * 2)
        scale = params.scale
        lo = []
        hi = []
        for r in cutlass.range_constexpr(4):
            a0, a1 = fmul2(o_lo[2 * r], o_lo[2 * r + 1], scale, scale)
            if cutlass.const_expr(self.paged_state > 0):
                # Null routes emit zero output (predicated, so NaN inputs cannot leak).
                a0 = Float32(cutlass.select_(active, a0, Float32(0.0)))
                a1 = Float32(cutlass.select_(active, a1, Float32(0.0)))
            lo.append(fp32_to_fp16(a0, a1, dtype=self.io_dtype))
            if cutlass.const_expr(self.d_v == 128):
                b0, b1 = fmul2(o_hi[2 * r], o_hi[2 * r + 1], scale, scale)
                if cutlass.const_expr(self.paged_state > 0):
                    b0 = Float32(cutlass.select_(active, b0, Float32(0.0)))
                    b1 = Float32(cutlass.select_(active, b1, Float32(0.0)))
                hi.append(fp32_to_fp16(b0, b1, dtype=self.io_dtype))
        stmatrix(s_o + 2 * ov_lo, lo, trans=True)
        if cutlass.const_expr(self.d_v == 128):
            stmatrix(s_o + 2 * ov_hi, hi, trans=True)

    @cute.jit
    def drain_o(self, params, o_acc, o_smem, geo, active):
        """The item's last chunk's O."""
        _l, _lb, _c, ov_lo, ov_hi, _pc, _pcx, _vd, _rv = geo
        oa = o_acc.wait()
        o_lo, o_hi = self.load_o(geo, oa.index)
        # Paged calls store final state, so checkpoint reads also retain this fence.
        skip = None if self.store_final_state else "after"
        with o_smem.produce(skip_fence=skip, reason=AFTER_FENCE_COVERED) as oh:
            self.stage_o(params, oh, o_lo, o_hi, ov_lo, ov_hi, active)
        # Unlike cg1_chunk, no TMEM store follows these loads before the release: wait for them.
        cute.arch.fence_view_async_tmem_load()
        oa.release(skip_fence="before", reason=BEFORE_FENCE_COVERED)
        return o_acc, o_smem

    @cute.jit
    def final_state(
        self, params, geo, batch, head_o, v_offset, seqlen, final_dst, slot, active, clear_empty
    ):
        """TMEM state -> ``state_out``; empty items copy the initial state or write zeros (paged:
        fresh empty routes clear their slot)."""
        _l, lane_base, cols, _lo, _hi, _pc, _pcx, value_dim, row_valid = geo
        out = params.state_out
        owns = final_dst >= 0
        if cutlass.const_expr(self.paged_state > 0):
            owns = owns and active
        if seqlen > 0:
            if owns:
                row = final_dst
                if cutlass.const_expr(self.paged_state > 0):
                    row = slot
                dst = out[row, head_o, value_dim + v_offset, None]
                store_tmem_state(
                    dst, lane_base + cols["state"], row_valid, 0, self.d_k, self.state_align
                )
        else:
            if cutlass.const_expr(self.paged_state > 0):
                if row_valid and owns and clear_empty:
                    for k in cutlass.range(self.d_k, unroll=1):  # cold: empty items
                        out[slot, head_o, value_dim + v_offset, k] = Float32(0.0).to(
                            out.element_type
                        )
            else:
                if row_valid and final_dst >= 0:
                    for k in cutlass.range(self.d_k, unroll=1):  # cold: empty items
                        if cutlass.const_expr(params.state_in is not None):
                            out[final_dst, head_o, value_dim + v_offset, k] = params.state_in[
                                batch, head_o, value_dim + v_offset, k
                            ].to(out.element_type)
                        else:
                            out[final_dst, head_o, value_dim + v_offset, k] = Float32(0.0).to(
                                out.element_type
                            )

    # ---- register MMA (warp 12): KK, L, T_inv ---------------------------------------------

    @role(warps=12, regs=56)
    @cute.jit
    def inverse(
        self,
        params: KdaPrefillParams,
        *,
        kk: Consumer,
        beta: Consumer,
        tinv: Producer,
        sched: Consumer,
        work: WorkCursor,
        me: Local,
    ):
        lane = me.lane
        solve = self.solve_type
        t_row = (lane & 7) + (8 if (lane // 8) & 1 else 0)
        t_col = 8 if lane // 8 >= 2 else 0
        t_idx = t_row * B_T + swz32(t_row, t_col)
        kd_offs, ki_offs = decay_fragment_offsets(lane, self.d_k, self.tf32_decay)
        row_lo = lane // 4
        row_hi = row_lo + 8
        # Kept in registers: otherwise ptxas rematerializes the lane id (S2R) in the chunk loop
        # in front of the beta loads, and the T_inv chain, on the d128 critical path, waits.
        beta_lo_off = opaque_i32(4 * row_lo)
        beta_hi_off = opaque_i32(4 * row_hi)
        while work.valid:
            unit, _, _ = work.item
            total = params.work_count[0]
            tile = Int32(unit)
            while tile < total:
                _b, _h, _v, _ws, write_end, compute_start, _s, _len, _t = self.item(params, tile)
                for _ in cutlass.range(write_end - compute_start, unroll=1):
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
                    beta_lo = lds_f32(s_beta + beta_lo_off)
                    beta_hi = lds_f32(s_beta + beta_hi_off)
                    l_regs = cute.make_rmem_tensor((8,), Float32)
                    for i in cutlass.range_constexpr(8):
                        r = row_hi if cutlass.const_expr(i % 4 >= 2) else row_lo
                        c = (i // 4) * 8 + 2 * (lane % 4) + (i % 2)
                        l_regs[i] = acc[i] if r > c else Float32(0.0)
                    for p in cutlass.range_constexpr(4):
                        bs = beta_hi if cutlass.const_expr(p % 2 == 1) else beta_lo
                        l_regs[2 * p], l_regs[2 * p + 1] = fmul2(
                            l_regs[2 * p], l_regs[2 * p + 1], bs, bs
                        )
                    bh.release()
                    t = invert_solve(l_regs, lane, solve)
                    with tinv.produce() as th:
                        th.access(write=True, by="threads")
                        s_t = params.s_tinv + th.index * self.tile_bytes
                        store_solve_tile(s_t, t, lane, t_idx, solve)
                    kh.release()
                sched, tile = self.next_tile(sched)
            work.advance()
        return kk, beta, tinv, sched, work

    # ---- epilogue (warp 15): A = lower(Q_decay K_inv^T), O stores ---------------------------

    @role(warps=15, regs=56)
    @cute.jit
    def epilogue(
        self,
        params: KdaPrefillParams,
        *,
        kk: Consumer,
        qk: Consumer,
        a: Producer,
        o_smem: Consumer,
        sched: Consumer,
        work: WorkCursor,
        me: Local,
    ):
        lane = me.lane
        a_row = (lane & 7) + (8 if (lane // 8) & 1 else 0)
        a_col = 8 if lane // 8 >= 2 else 0
        a_idx = a_row * B_T + swz32(a_row, a_col)
        qd_offs, ki_offs = decay_fragment_offsets(lane, self.d_k, self.tf32_decay)
        while work.valid:
            unit, _, _ = work.item
            total = params.work_count[0]
            tile = Int32(unit)
            while tile < total:
                _b, head_o, v_offset, write_start, write_end, compute_start, start, seqlen, key = (
                    self.item(params, tile)
                )
                n_local = write_end - compute_start
                o_desc = sequence_descriptors(
                    (params.o_store,), start + seqlen, key, B_T, n_local > 0
                )
                for local in cutlass.range(n_local, unroll=1):
                    chunk = compute_start + local
                    qh = qk.wait()
                    kh = kk.wait()
                    acc = cute.make_rmem_tensor((8,), Float32)
                    for i in cutlass.range_constexpr(8):
                        acc[i] = Float32(0.0)
                    operands = decay_stage_addresses(
                        qh, "Qdecay", kh, params.s_qdecay, params.s_kinv, self.d_k, self.tf32_decay
                    )
                    mma_decay_16x16(acc, *operands, qd_offs, ki_offs, self.d_k, self.decay_t)
                    for i in cutlass.range_constexpr(8):
                        r = lane // 4 + (8 if i % 4 >= 2 else 0)
                        c = (i // 4) * 8 + 2 * (lane % 4) + (i % 2)
                        acc[i] = acc[i] if r >= c else Float32(0.0)
                    with a.produce() as ah:
                        ah.access(write=True, by="threads")
                        s_a = params.s_a + ah.index * self.tile_bytes
                        store_solve_tile(s_a, acc, lane, a_idx, self.solve_type)
                    kh.release()
                    qh.release()
                    if local > 0:
                        o_smem = self.store_o(
                            params,
                            o_smem,
                            chunk - 1,
                            write_start,
                            start,
                            seqlen,
                            head_o,
                            v_offset,
                            o_desc,
                            True,
                        )
                if n_local > 0:  # the last chunk's store
                    last = (write_end - 1, write_start, start, seqlen, head_o, v_offset, o_desc)
                    o_smem = self.store_o(params, o_smem, *last, False)
                sched, tile = self.next_tile(sched)
            work.advance()
        bulk_wait_group(0)
        return kk, qk, a, o_smem, sched, work

    @cute.jit
    def store_o(
        self,
        params,
        o_smem,
        chunk,
        write_start,
        start,
        seqlen,
        head_o,
        v_offset,
        descs,
        warmup_check: cutlass.Constexpr[bool],
    ):
        """TMA-store one staged O chunk through the item's ``descs`` (rows past the sequence end
        are clipped); warm-up chunks before ``write_start`` release their stage unstored."""
        with o_smem.consume() as oh:
            oh.access(read=True, by="tma")
            do_store = cutlass.Boolean(True)
            if cutlass.const_expr(warmup_check):
                do_store = chunk >= write_start
            if do_store:
                valid = cutlass.min(seqlen - chunk * B_T, B_T)
                token = start + chunk * B_T
                (desc,) = descs
                s_o = params.s_o + oh.index * (B_T * self.d_v * 2)
                for vb in cutlass.range_constexpr(self.d_v // 64):
                    src = cute.make_tensor(
                        cute.make_ptr(
                            self.io_dtype,
                            s_o + vb * (B_T * 128),
                            cute.AddressSpace.smem,
                            assumed_align=1024,
                        ),
                        params.box_io,
                    )
                    col = v_offset // 64 + vb
                    ragged_store(params.o_store, src, token, valid, head_o, col, B_T, 64, desc)
                bulk_commit_group()
            bulk_wait_group(0, read=True)
        return o_smem

    # ---- tcgen05 MMA (warp 13) ------------------------------------------------------------

    @role(warps=13, regs=56)
    @cute.jit
    def mma(
        self,
        params: KdaPrefillParams,
        *,
        kk: Consumer,
        qk: Consumer,
        tinv: Consumer,
        a: Consumer,
        o_acc: Producer,
        sched: Consumer,
        work: WorkCursor,
        tstate: Barriers,
        tmem: Tmem,
    ):
        return self.mma_loop(params, kk, qk, tinv, a, o_acc, sched, work, tstate, tmem)

    @cute.jit
    def mma_loop(self, params, kk, qk, tinv, a, o_acc, sched, work, tstate, tmem):
        """In shared mode ``tinv`` carries both operands and ``a`` has no separate channel."""
        elect = elect_sync()
        ksd, td, krd = self.ks_desc, self.t_desc, self.kr_desc
        t0 = tmem.base.toint()
        sin_col = t0 + tmem.cols("sin")
        ks_col = t0 + tmem.cols("ks")
        u_col = t0 + tmem.cols("u")
        yin_col = t0 + tmem.cols("yin")
        uin_col = t0 + tmem.cols("uin")
        qs_col = t0 + tmem.cols("qs")
        state_col = t0 + tmem.cols("state")
        if cutlass.const_expr(self.tf32_solve):
            u32_col = t0 + tmem.cols("u32")
        a_seg = ksd.sps_B * ksd.tmem_advance_A  # TMEM columns of one 64-wide K box
        b_seg = ksd.smem_subtile_B >> 4
        half_steps = ksd.num_k_steps // 2
        split = self.n_update < self.d_k
        stage_bytes = self.d_k * B_T * 2
        # Completed waits on the two state-operand halves, Y and the U operand.
        n_sin = Int32(0)
        n_y = Int32(0)
        n_uin = Int32(0)
        cum = Int32(0)
        while work.valid:
            unit, _, _ = work.item
            total = params.work_count[0]
            tile = Int32(unit)
            while tile < total:
                _b, _h, _v, _ws, write_end, compute_start, _s, _len, _t = self.item(params, tile)
                seeded = cutlass.Boolean(False)
                if cutlass.const_expr(self.use_initial_state):
                    seeded = compute_start == 0
                for local in cutlass.range(write_end - compute_start, unroll=1):
                    have_state = local > 0 or seeded
                    kh = kk.wait(skip_fence="after", reason=AFTER_FENCE_COVERED)
                    kh.access("Kdecay", read=True, by="umma")
                    desc_kd = desc_opaque(
                        smem_desc(params.s_kdecay + kh.index * stage_bytes, 16, 1024, SWIZZLE_128B)
                    )
                    qh = qk.wait(skip_fence="after", reason=AFTER_FENCE_COVERED)
                    qh.access("Qdecay", read=True, by="umma")
                    qh.access("Krestore", read=True, by="umma")
                    # Every MMA below follows a fenced spin wait.
                    oh = o_acc.acquire(skip_fence="after", reason=AFTER_FENCE_COVERED)
                    qs = qs_col + oh.index * B_T
                    # KS and QS under one branch: a second ``have_state`` branch after the managed
                    # acquire made ptxas wrap the QS MMAs in per-lane ELECT loops.
                    if have_state:
                        # ---- KS = S K_decay^T: the left half of S lands first ----------------
                        with self.trace_region("sin_l.wait"):
                            spin_wait(tstate + SIN_L, n_sin & 1)
                        for f in cutlass.range_constexpr(ksd.num_k_steps):
                            if cutlass.const_expr(f == half_steps):
                                with self.trace_region("sin_r.wait"):
                                    spin_wait(tstate + SIN_R, n_sin & 1)
                            sb = f // ksd.sps_B
                            mma_ts_op(
                                ksd,
                                sin_col + sb * a_seg,
                                desc_kd + sb * b_seg,
                                ks_col,
                                f - sb * ksd.sps_B,
                                cutlass.Boolean(f > 0),
                                elect,
                            )
                        n_sin += 1
                        umma_commit(tstate + KS, elect)
                        # ---- QS = S Q_decay^T into the O accumulator -------------------------
                        desc_qd = desc_opaque(
                            smem_desc(
                                params.s_qdecay + qh.index * stage_bytes, 16, 1024, SWIZZLE_128B
                            )
                        )
                        for sb in cutlass.range_constexpr(ksd.num_k_steps // ksd.sps_B):
                            for k in cutlass.range_constexpr(ksd.sps_B):
                                mma_ts_op(
                                    ksd,
                                    sin_col + sb * a_seg,
                                    desc_qd + sb * b_seg,
                                    qs,
                                    k,
                                    cutlass.Boolean(sb + k > 0),
                                    elect,
                                )
                    kh.release(signal=False)  # the role's elected lane commits (below)
                    umma_commit(kh.empty_barrier, elect)
                    # ---- U = T_inv Y ------------------------------------------------------------
                    # YIN fences the thread before the MMA reads either shared-memory tile.
                    th = tinv.wait(skip_fence="after", reason=AFTER_FENCE_COVERED)
                    if cutlass.const_expr(self.shared_factors):
                        s_t = th.view(read=True, by="umma").iterator.toint()
                    else:
                        th.access(read=True, by="umma")
                        s_t = params.s_tinv + th.index * self.tile_bytes
                    desc_t = solve_tile_desc(s_t, self.solve_type)
                    with self.trace_region("yin.wait"):
                        spin_wait(tstate + YIN, n_y & 1)
                    n_y += 1
                    solve_mma(td, yin_col, desc_t, u_col, cutlass.Boolean(False), elect)
                    if cutlass.const_expr(not self.shared_factors):
                        th.release(signal=False)
                        umma_commit(th.empty_barrier, elect)
                    umma_commit(tstate + U, elect)
                    # ---- S += K_restore^T U, left then right key half ---------------------------
                    desc_kr = desc_opaque(
                        smem_desc(
                            params.s_krestore + qh.index * stage_bytes, 2048, 1024, SWIZZLE_128B
                        )
                    )
                    with self.trace_region("uin.wait"):
                        spin_wait(tstate + UIN, n_uin & 1)
                    n_uin += 1
                    mma_ts_op(krd, uin_col, desc_kr, state_col, 0, have_state, elect)
                    umma_commit(tstate + SACC_L + (cum & 1), elect)
                    if cutlass.const_expr(split):
                        mma_ts_op(
                            krd,
                            uin_col,
                            desc_kr + ((B_T * 128) >> 4),
                            state_col + self.n_update,
                            0,
                            have_state,
                            elect,
                        )
                    qh.release(signal=False)
                    umma_commit(qh.empty_barrier, elect)
                    umma_commit(tstate + SACC_R + (cum & 1), elect)
                    # ---- O += U A -------------------------------------------------------------
                    if cutlass.const_expr(self.shared_factors):
                        ah = th  # protect both operands until A U has finished reading A
                        s_a = s_t + self.tile_bytes
                    else:
                        ah = a.wait()
                        ah.access(read=True, by="umma")
                        s_a = params.s_a + ah.index * self.tile_bytes
                    desc_a = solve_tile_desc(s_a, self.solve_type)
                    if cutlass.const_expr(self.tf32_solve):  # U's tf32 copy
                        with self.trace_region("u32.wait"):
                            spin_wait(tstate + U32, (n_uin - 1) & 1)
                        solve_mma(td, u32_col, desc_a, qs, have_state, elect)
                    else:
                        mma_ts_op(td, uin_col, desc_a, qs, 0, have_state, elect)
                    oh.commit(signal=False)
                    umma_commit(oh.full_barrier, elect)
                    ah.release(signal=False)
                    umma_commit(ah.empty_barrier, elect)
                    cum += 1
                sched, tile = self.next_tile(sched)
            work.advance()
        return kk, qk, tinv, a, o_acc, sched, work

    # ---- kernel and entry point ---------------------------------------------------------

    @cute.kernel
    def kernel(
        self,
        q_load,
        k_load,
        v_load,
        g_load,
        o_store,
        box_io,
        box_g,
        factor_load,
        beta,
        state_in,
        state_out,
        state_indices,
        has_initial_state,
        checkpoints,
        entry_states,
        cu_seqlens,
        pieces,
        work_items,
        work_count,
        scheduler,
        q_ratio,
        k_ratio,
        v_ratio,
        scale,
        layouts,
        trace_buffer,
        bound,
    ):
        self.begin_roles(work=bound, layouts=layouts)
        addr = {name: self.buffer(name).iterator.toint() for name in self.buf}
        params = KdaPrefillParams(
            q_load=q_load,
            k_load=k_load,
            v_load=v_load,
            g_load=g_load,
            o_store=o_store,
            box_io=box_io,
            box_g=box_g,
            beta=beta,
            state_in=state_in,
            state_out=state_out,
            checkpoints=checkpoints,
            state_indices=state_indices,
            has_initial_state=has_initial_state,
            entry_states=entry_states,
            cu_seqlens=cu_seqlens,
            pieces=pieces,
            work_items=work_items,
            work_count=work_count,
            scheduler=scheduler,
            q_ratio=q_ratio,
            k_ratio=k_ratio,
            v_ratio=v_ratio,
            scale=scale,
            s_q=addr["Q"],
            s_k=addr["K"],
            s_v=addr["V"],
            s_g=addr["Gate"],
            s_ex=addr["Exchange"] if "Exchange" in addr else addr["Gate"],
            s_kdecay=addr["Kdecay"],
            s_qdecay=addr["Qdecay"],
            s_krestore=addr["Krestore"],
            s_kinv=addr.get("Kinv"),
            s_a=addr.get("A"),
            s_tinv=addr.get("Tinv"),
            factor_load=factor_load,
            s_o=addr["O"],
            s_beta=addr["Beta"],
        )
        self.run_roles(params, trace_buffer=trace_buffer)

    @cute.jit
    def launch(
        self,
        q: cute.Tensor,  # (tokens, q heads, d_k)
        k: cute.Tensor,  # (tokens, k heads, d_k)
        v: cute.Tensor,  # (tokens, v heads, d_v x tiles_per_head)
        gate: cute.Tensor,  # (tokens, heads, d_k) natural-log decay
        beta: cute.Tensor,  # (tokens, heads)
        state_in: cute.Tensor | None,  # (rows, heads, d_v x tiles_per_head, d_k)
        o: cute.Tensor,  # (tokens, heads, d_v x tiles_per_head)
        state_out: cute.Tensor | None,
        state_indices: cute.Tensor | None,  # (sequences,) int32 paged routes
        has_initial_state: cute.Tensor | None,  # (sequences,) uint8
        work_items: cute.Tensor,  # (rows, WORK_ITEM_FIELDS) int32
        work_count: cute.Tensor,  # (1,) int32 rows to run
        scheduler: cute.Tensor,  # (>= 1,) int32, zero
        tma_slots: cute.Tensor,  # (>= self.tma_slot_rows(heads), 16) int64
        scale: Float32,
        stream: cuda.CUstream,
        trace_buffer: cute.Tensor | None = None,
        entries: tuple | None = None,
        checkpoints: CheckpointTensors | None = None,
        factors: cute.Tensor | None = None,  # (record rows, heads, FACTOR_RECORD_WORDS) int32
    ):
        """Launch on ``num_ctas`` CTAs (PDL); callable from another ``@cute.jit`` host such as
        a launch bundle, after a kernel that wrote ``work_items``/``work_count`` and zeroed
        ``scheduler``. ``entries = (entry_states, cu_seqlens, pieces)`` (with the op's
        ``entry_states``) stores the state entering every piece of a ``pieces``-piece chain."""
        assert (entries is not None) == self.entry_states, "entries follow the op's entry_states"
        assert (factors is not None) == self.shared_factors, "only KdaFactorPrefill loads factors"
        entry_states, cu_seqlens, pieces = entries if entries is not None else (None, None, 0)
        pieces = Int32(pieces)
        io, gdt = self.io_dtype, self.gate_dtype
        heads_out = Int32(gate.shape[1]) * self.tiles_per_head
        q_ratio = heads_out // Int32(q.shape[1])
        k_ratio = heads_out // Int32(k.shape[1])
        v_ratio = heads_out // Int32(v.shape[1])
        box_io = cute.select(
            sm100_utils.make_smem_layout_epi(io, LayoutEnum.ROW_MAJOR, (B_T, 64), 1), mode=[0, 1]
        )
        g_cols = 128 // (gdt.width // 8)
        box_g = cute.select(
            sm100_utils.make_smem_layout_epi(gdt, LayoutEnum.ROW_MAJOR, (B_T, g_cols), 1),
            mode=[0, 1],
        )

        def tdh(t):  # (token, head, dim) -> (token, dim, head)
            return cute.make_tensor(t.iterator, cute.select(t.layout, mode=[0, 2, 1]))

        g2s = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)

        def ragged(op, t, box, cols, index):  # clipped at each sequence end, keyed by tile head
            slots = slot_region(tma_slots, index, B_T, heads_out)
            return make_ragged_tma(op, tdh(t), box, B_T, cols, slots)

        q_load = ragged(g2s, q, box_io, 64, 0)
        k_load = ragged(g2s, k, box_io, 64, 1)
        v_load = ragged(g2s, v, box_io, 64, 2)
        g_load = ragged(g2s, gate, box_g, g_cols, 3)
        o_store = ragged(cpasync.CopyBulkTensorTileS2GOp(), o, box_io, 64, 4)
        d_k, d_v = self.d_k, self.d_v
        layouts = {
            "Kdecay": cute.make_layout((d_k * B_T, DECAY_STAGES)),
            "Qdecay": cute.make_layout((d_k * B_T, DECAY_STAGES)),
            "Krestore": cute.make_layout((d_k * B_T, DECAY_STAGES)),
            "Q": cute.make_layout((d_k * B_T, self.raw_stages)),
            "K": cute.make_layout((d_k * B_T, self.raw_stages)),
            "V": cute.make_layout((d_v * B_T, self.raw_stages)),
            "Gate": cute.make_layout((d_k * B_T, self.raw_stages)),
            "O": cute.make_layout((d_v * B_T, O_STAGES)),
            "Beta": cute.make_layout((B_T, self.raw_stages)),
        }
        if cutlass.const_expr(self.shared_factors):
            box = (FACTOR_RECORD_WORDS,)
            view = cute.make_tensor(factors.iterator, cute.select(factors.layout, mode=[2, 1, 0]))
            factor_load = cpasync.make_tiled_tma_atom(g2s, view, cute.make_layout(box), box)
            layouts["Factors"] = cute.make_layout((FACTOR_RECORD_WORDS, self.factors.n))
        else:
            factor_load = None
            layouts["Kinv"] = cute.make_layout((d_k * B_T, DECAY_STAGES))
            for name in ("A", "Tinv"):
                layouts[name] = cute.make_layout((B_T * B_T, INTER_STAGES))
            if cutlass.const_expr(self.tf32_decay):
                for name in ("Kdecay32", "Qdecay32"):
                    layouts[name] = cute.make_layout((d_k * B_T, DECAY_STAGES))
        if cutlass.const_expr(self.gate != "fp32"):
            layouts["Exchange"] = cute.make_layout((d_k * B_T, self.ex_stages))
        bound = self.work.bind((self.num_ctas, 1, 1))
        self.kernel.set_name_prefix(self.get_name())
        self.kernel(
            q_load,
            k_load,
            v_load,
            g_load,
            o_store,
            box_io,
            box_g,
            factor_load,
            beta,
            state_in,
            state_out,
            state_indices,
            has_initial_state,
            checkpoints,
            entry_states,
            cu_seqlens,
            pieces,
            work_items,
            work_count,
            scheduler,
            q_ratio,
            k_ratio,
            v_ratio,
            scale,
            layouts,
            trace_buffer,
            bound,
        ).launch(**self.launch_config(bound), stream=stream, use_pdl=True)

    @cute.jit
    def __call__(
        self,
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        gate: cute.Tensor,
        beta: cute.Tensor,
        state_in: cute.Tensor | None,
        o: cute.Tensor,
        state_out: cute.Tensor | None,
        state_indices: cute.Tensor | None,
        has_initial_state: cute.Tensor | None,
        work_items: cute.Tensor,
        work_count: cute.Tensor,
        scheduler: cute.Tensor,
        tma_slots: cute.Tensor,
        scale: Float32,
        stream: cuda.CUstream,
    ):
        self.launch(
            q,
            k,
            v,
            gate,
            beta,
            state_in,
            o,
            state_out,
            state_indices,
            has_initial_state,
            work_items,
            work_count,
            scheduler,
            tma_slots,
            scale,
            stream,
        )


class KdaFactorPrefill(KdaPrefill):
    """Share one (T_inv, A) record between the two value tiles; keep the native state walk."""

    shared_factors = True

    @role(warps=12, regs=56)
    @cute.jit
    def inverse(
        self, params: KdaPrefillParams, *, factors: Producer, sched: Consumer, work: WorkCursor
    ):
        atom, view = params.factor_load
        while work.valid:
            unit, _, _ = work.item
            total = params.work_count[0]
            tile = Int32(unit)
            while tile < total:
                batch, head_o, _v, _ws, end, begin, start, _len, _t = self.item(params, tile)
                # The prep table reserves one padding record per sequence (no prefix sum).
                base = start // B_T + batch
                for chunk in cutlass.range(begin, end, 1, unroll=1):
                    with factors.produce() as h:
                        record = cute.local_tile(
                            view[None, head_o, base + chunk], (FACTOR_RECORD_WORDS,), (0,)
                        )
                        dst, src = cpasync.tma_partition(
                            atom, 0, cute.make_layout(1), h.view(write=True, by="tma"), record
                        )
                        cute.copy(atom, src, dst, tma_bar_ptr=h.barrier)
                sched, tile = self.next_tile(sched)
            work.advance()
        return factors, sched, work

    @role(warps=15, regs=56)
    @cute.jit
    def epilogue(
        self, params: KdaPrefillParams, *, o_smem: Consumer, sched: Consumer, work: WorkCursor
    ):
        while work.valid:
            unit, _, _ = work.item
            total = params.work_count[0]
            tile = Int32(unit)
            while tile < total:
                _b, head_o, v_offset, ws, end, begin, start, seqlen, key = self.item(params, tile)
                desc = sequence_descriptors(
                    (params.o_store,), start + seqlen, key, B_T, end > begin
                )
                for chunk in cutlass.range(begin, end, 1, unroll=1):
                    o_smem = self.store_o(
                        params,
                        o_smem,
                        chunk,
                        ws,
                        start,
                        seqlen,
                        head_o,
                        v_offset,
                        desc,
                        warmup_check=False,
                    )
                sched, tile = self.next_tile(sched)
            work.advance()
        bulk_wait_group(0)
        return o_smem, sched, work

    @role(warps=13, regs=56)
    @cute.jit
    def mma(
        self,
        params: KdaPrefillParams,
        *,
        kk: Consumer,
        qk: Consumer,
        factors: Consumer,
        o_acc: Producer,
        sched: Consumer,
        work: WorkCursor,
        tstate: Barriers,
        tmem: Tmem,
    ):
        kk, qk, factors, _a, o_acc, sched, work = self.mma_loop(
            params, kk, qk, factors, None, o_acc, sched, work, tstate, tmem
        )
        return kk, qk, factors, o_acc, sched, work


# ---- standalone entry point (tests) ---------------------------------------------------------


def uncut_work_items(cu_seqlens: torch.Tensor, heads: int, tiles_per_head: int = 1):
    """``(work_items, work_count, scheduler)`` of the uncut forward: one item per (sequence, head
    x value tile) with any tokens, longest first (the LPT order of ``work_tables``)."""
    lens = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
    starts = cu_seqlens[:-1].tolist()
    rows = []
    for b, (start, length) in enumerate(zip(starts, lens, strict=True)):
        chunks = -(-length // B_T)
        if chunks:
            for h in range(heads * tiles_per_head):
                rows.append([b, h, 0, chunks, 0, chunks, start, start + length, b, b])
    rows.sort(key=lambda r: -(r[5] - r[4]))
    device = cu_seqlens.device
    table = torch.tensor(rows or [[0] * WORK_ITEM_FIELDS], dtype=torch.int32, device=device)
    count = torch.tensor([len(rows)], dtype=torch.int32, device=device)
    return table, count, torch.zeros(1, dtype=torch.int32, device=device)


@jit_cache
def compile_kda_prefill(op: KdaPrefill):
    """Compile for dynamic tokens, heads, sequences and work rows."""
    if op.entry_states:
        raise ValueError("piece entry states require the KDA forward bundle")
    io, i32 = op.io_dtype, cutlass.Int32
    tokens, hq, hk, hv, heads, rows = (cute.sym_int() for _ in range(6))
    dv_full = op.d_v * op.tiles_per_head

    def packed(dtype, h, d):
        return make_fake_strided_tensor(
            dtype, (tokens, h, d), stride_divisibility=tma_divisibility(dtype)
        )

    def state():
        # Separate row extents: a chain-mode prefill reads piece states and stores sequences.
        return make_fake_strided_tensor(
            CUTE_DTYPES[standalone_dtype(op, "state_dtype")],
            (cute.sym_int(), heads, dv_full, op.d_k),
            stride_divisibility=4,
        )

    return compile_tvm_ffi(
        op,
        packed(io, hq, op.d_k),
        packed(io, hk, op.d_k),
        packed(io, hv, dv_full),
        packed(op.gate_dtype, heads, op.d_k),
        make_fake_strided_tensor(
            CUTE_DTYPES[standalone_dtype(op, "beta_dtype")], (tokens, heads), contiguous_dim=None
        ),
        state() if op.use_initial_state else None,
        packed(io, heads, dv_full),
        state() if op.store_final_state else None,
        None,
        None,
        # Compact like the bundle prologues' tables (a dynamic row stride costs a few %).
        make_fake_compact_tensor(
            i32, (rows, WORK_ITEM_FIELDS), stride_order=(1, 0), assumed_align=16
        ),
        make_fake_strided_tensor(i32, (1,)),
        make_fake_strided_tensor(i32, (cute.sym_int(),)),
        fake_tma_slots(),
        Float32(1.0),
        name=op.get_name(),
        opt_level=2,  # the launch bundles' level
    )


def kda_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gate: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.Tensor,
    *,
    scale: float,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    tiles_per_head: int = 1,
    intra_chunk_dtypes: str,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Packed ``[T, H, D]`` KDA forward: natural-log channel gate ``[T, H, d_k]``, beta ``[T, H]``,
    state ``[N, H, d_v, d_k]``; returns ``(o, final_state)``. ``intra_chunk_dtypes`` is the public
    option (``operand_dtypes``)."""
    if q.dtype not in (torch.float16, torch.bfloat16) or k.dtype != q.dtype or v.dtype != q.dtype:
        raise TypeError("q, k and v must share a 16-bit dtype")
    heads, d_k, d_v = gate.shape[1], q.shape[-1], v.shape[-1]
    num_seqs = cu_seqlens.shape[0] - 1
    o = torch.empty(q.shape[0], heads, d_v, dtype=q.dtype, device=q.device)
    final = None
    if output_final_state:
        final = (
            initial_state.clone()
            if initial_state is not None
            else torch.zeros(num_seqs, heads, d_v, d_k, dtype=torch.float32, device=q.device)
        )
    state_name = None
    for t in (initial_state, final):
        if t is not None:
            state_name = TORCH_NAMES[t.dtype]
    op = KdaPrefill.get_or_build(
        TORCH_NAMES[q.dtype],
        TORCH_NAMES[gate.dtype],
        d_k,
        d_v // tiles_per_head,
        tiles_per_head,
        initial_state is not None,
        final is not None,
        0,
        torch.cuda.get_device_properties(q.device).multi_processor_count,
        precision=operand_dtypes(TORCH_NAMES[q.dtype], intra_chunk_dtypes),
        beta_dtype=TORCH_NAMES[beta.dtype],
        state_dtype=state_name,
    )
    table, count, scheduler = uncut_work_items(cu_seqlens, heads, tiles_per_head)
    fn = compile_kda_prefill(op)
    slots = new_tma_slots(op.tma_slot_rows(gate.shape[1]), q.device)
    fn(
        q,
        k,
        v,
        gate,
        beta,
        initial_state,
        o,
        final,
        None,
        None,
        table,
        count,
        scheduler,
        slots,
        scale,
    )
    return o, final
