# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Derived from cudnn-frontend v1.30.0 (python/cudnn/linear_attention/frost/kernel/
# kda_bprop_f16.py), rewritten by Attention Gym in 2026 on attn_gym.warpdrive roles and channels
# with CuTeDSL 4.6.2 APIs: one TMA descriptor per tensor replaces the per-sequence descriptor
# arrays, checkpoints are addressed at closed-form rows, and only the natural-log gate the
# drivers compile remains.

"""KDA backward (bprop, BT = 16, per-key-channel decay) for SM100.

Per work item, the gradients of one output head over the chunks ``[write_start, compute_end)``
of one sequence (or chain piece), walked backward (``c = compute_end - 1`` down to
``write_start``). Here ``g`` is the in-chunk cumulative log2 gate per key channel, ``S`` the
checkpoint entering the chunk and ``dS`` the gradient of the state leaving it. cg0 rebuilds
``K_decay = K 2^g``, ``K_inv = K 2^-g``, ``K_restore = K 2^(g_last - g)`` and ``Q_decay = Q 2^g``
without the output scale, just as in the per-tile forward. regmma builds ``KK = K_decay K_inv^T``,
``T = (I + beta strict_lower(KK))^-1`` and ``dM = dY U^T``. The epilogue forms
``A = lower(Q_decay K_inv^T)`` and ``dA = lower(dO U^T)``. With token rows as in ``kda_prefill``
and ``io`` the Q/K/V dtype, the state and solve products are::

    U        = T @ Y,  Y = beta (V - K_decay @ S)
    dU       = K_restore @ io(dS) + scale (A^T @ dO)       (combine in FP32)
    dY       = T^T @ solve_dtype(dU)
    dS_entry = 2^g_last dS + Q_decay^T @ io(scale dO) + K_decay^T @ io(-beta dY)

FP16 stages the same operands, so with ``scale > 1`` the dO operand ``io(scale dO)`` overflows
once ``|scale dO|`` exceeds 65504, a documented FP16 range limit that is not checked; with
``scale <= 1`` (the default ``1 / sqrt(K)``) it cannot exceed ``|dO|``.

Using K_restore avoids shrinking dS before a large inverse decay cancels the shrinkage. Its
key-gradient contribution uses the same ``2^(g_last - g)`` factor. With ``"bf16"`` or native
FP16, the pairwise dQ and dK_inv products use the same strictly lower tile of ``scale dA``,
rounded to the decay dtype. The dQ score term reuses the dU columns, so the state term can
use unscaled dO and apply the scale after its product with S. The two BF16-input modes with
TF32 decay instead use unscaled TF32 dA for dQ and scale its accumulator. With a TF32 solve,
rebuild the inverse and Y with TF32 operands and stage dU in TF32 for dY. The gradient of the
state update with respect to K_restore still reads BF16 U, as forward did.

cg1 stages the TMEM operands and forms ``dV = beta dY``, dbeta (``sum_v dY (V - K S)`` plus the
M-term) and the next chunk's ``dS`` scaled by ``2^g_last``; cg2 assembles dQ and dK from the
parts with their per-channel ``2^(+-g)`` scales and the dA diagonal, and dGate per channel
(reverse-cumsummed over the chunk, plus the state term at its last token).
With ``use_dstate_in`` the state gradient starts from ``dstate_in[batch, head]`` when
``compute_end`` is the sequence's last chunk (zero for a split item's warmup); with
``use_dstate0`` the final ``dS`` lands in ``dstate0[dstate_dst, head]``. dq/dk/dv/dgate/dbeta
are stored per output head for the chunks ``[write_start, write_end)``.

Work items are rows of the split-K work table (``work_tables``). The checkpoint entering
chunk ``c`` of item ``(batch b, head)`` is ``checkpoints[cu[b] // 16 + b + c, head]``
(``chunk_row``; ``cu`` is the cu_seqlens the work table was built over, so ``cu[b]`` is
the row's ``batch_start``). CTA ``u`` of the grid (one OneShot item each) starts at row ``u``;
the load warp claims later rows from the zeroed scheduler counter and publishes them.

Ragged TMA views replace upstream's per-sequence descriptor arrays: Q/K/V/gate/dO rows past a
sequence end load as zeros (``ragged_tma.RaggedTma``), and outputs store through views that
clip at each sequence end.

Roles (16 warps, the upstream layout and register split)::

    cg0 (0-3, 144)   gate scan, decay operands, beta load, raw Q/K -> TMEM, state -> TMEM
    cg1 (4-7, 168)   dS seed/capture, Y / dU / -beta dY TMEM operands, U / dY / dV tiles, dbeta
    cg2 (8-11, 144)  dQ / dK / dGate assembly from the TMEM accumulators, staging
    regmma (12)      KK, T (blockwise inverse), dM, the dbeta M-term
    mma (13)         every tcgen05 GEMM
    load (14)        Q, K, Gate, V, dO, checkpoint TMA; claims the next work item
    epilogue (15)    A and dA (mma.sync), the dQ / dK / dGate / dV TMA stores (one behind)

Channels (``n`` stages; Threads arrive per thread, as upstream's barriers count)::

    raw      2  load (TMA Q,K,V,Gate)   -> cg0, cg1, cg2           (cg2 reads the exp2 exchange)
    do       2  load (TMA dO)           -> epilogue                 (mma: raw wait, see mma)
    state    1  load (TMA checkpoint)   -> mma (Umma), cg0
    beta     4  cg0 (warp 0 writes)     -> regmma, cg1
    decay    2  cg0 (K/Q decay, K inv/restore, 2^g_last) -> mma (Umma), epilogue
    qk_raw  3/4 cg0 (raw Q/K TMEM)      -> cg2 (three stages for the TF32 solve, four otherwise)
    state_in 2  cg0 (state TMEM f16)    -> mma (Umma), cg2
    tinv/a/da/dm 1 or 2 stages: regmma/epilogue produce 16 x 16 tiles for mma (Umma)
    da_diag  4  epilogue                -> cg2
    dqk      1  mma (dQ, dK parts TMEM) -> cg2
    dstate   1  cg1 (dS f16 SMEM)       -> mma (Umma), cg2
    dq/dk/dgate 1, dv 2  cg2 / cg1 (staging) -> epilogue (TMA store)  (dv: mma raw wait)
    sched    8  load                    -> every other role

The one-way rings carry the MMA warp <-> cg1 TMEM recurrence (K S, Y, dU, U, dY, -beta dY,
dS), U / dY SMEM tiles, the dbeta M-term and the per-item dS store. Each guarded region is
rewritten only after a later handoff of the same chain, without a dedicated EMPTY wait on the
latency-bound path. ``tsig`` keeps the partial publications and the shifted K restore wait.
"""

from dataclasses import dataclass

import cutlass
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
    Local,
    NamedBarrier,
    OneShot,
    PdlWait,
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
    unchecked,
)
from attn_gym.warpdrive.cache import compile_tvm_ffi, jit_cache, make_fake_strided_tensor
from attn_gym.warpdrive.compat import inline_ptx
from attn_gym.warpdrive.primitives.ragged_tma import (
    RaggedTma,
    make_fake_tma_slots,
    new_tma_slots,
    ragged_load_boxes,
    ragged_store_boxes,
    segment_descriptors,
    tma_slot_rows,
)
from attn_gym.warpdrive.primitives.tma_tiles import (
    boxes_at,
    smem_box,
    swizzled_box,
    tma_load_boxes,
)
from attn_gym.warpdrive.thread_sync import tcgen05_after_thread_sync

from .blockwise_inverse import invert_unit_lower_16x16_fragments
from .common import (
    BATCH,
    BATCH_END,
    BATCH_START,
    COMPUTE_END,
    CUTE_DTYPES,
    DSTATE_DST,
    HEAD,
    RCP_LN2,
    TORCH_NAMES,
    WORK_ITEM_FIELDS,
    WRITE_END,
    WRITE_START,
)
from .common import KDA_B_T as B_T
from .contract import tma_divisibility
from .kda_common import (
    OperandDtypes,
    decay_operands,
    decay_stage_addresses,
    gate_fragment,
    invert_solve,
    lds_f32,
    lds_v4,
    mma_decay_16x16,
    next_tile,
    operand_dtypes,
    precision_suffix,
    segment_gate_offset,
    solve_mma,
    solve_mma_desc,
    solve_tile,
    solve_tile_desc,
    store_solve_operand,
    store_tf32_k_major,
    sts_f32,
    sts_tf32x8,
    swz32,
    tf32_fragment_offsets,
    tf32_k_major_tile,
    tf32_offset,
    umma_commit,
    uncut_work,
    value_residual,
)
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
    opaque_f32_zero,
    shfl_bfly,
    shfl_idx,
    st_global_v,
    st_shared_v4,
    stmatrix,
    swizzle_xor_128b,
    tf32_round,
)
from .ragged import make_ragged_tmas
from .state_rows import as_f32, as_i32
from .tmem_tiles import lane_half, load_accumulator_words, load_tmem, store_operand, store_tmem, tmem_tile, warp_tile
from .umma import (
    SWIZZLE_32B,
    SWIZZLE_128B,
    SWIZZLE_128B_BASE32B,
    SWIZZLE_NONE,
    MmaDesc,
    desc_opaque,
    instr_desc,
    m64_lanes,
    mma_ss_op,
    mma_ss_tf32_op,
    mma_tmem_access,
    mma_ts_all_op,
    smem_desc,
)

DSTATE_RELEASE_HANDS_NO_STATE_IN = (
    "dstate frees only cg1's acquire, which writes s_dstate, dstate and dstate_in; cg2's outstanding loads "
    "are of state_in, written only by cg0 after a state_in acquire, which follows cg2's state_in release "
    "and its tmem_load fence (wait::ld)"
)

RAW_STAGES = 2
BETA_STAGES = 4
DECAY_STAGES = 2
INTER_STAGES = 2
INTER_TILES = 5  # per stage: A, T, dA, dM, -dM (16 x 16 each, 32-byte swizzle)
TILE = B_T * B_T * 2  # bytes of one 16 x 16 16-bit tile
# With TF32 decay, Inter holds the solve tiles. Inter32 holds dA and dM in both orientations:
# the dQ and dK_decay products use one orientation, dK_inv uses the other.
# One stage is safe: the MMA warp releases both tiles before the epilogue and regmma write the
# next chunk's.
TF32_INTER_TILES = 2
TF32_TILE = B_T * B_T * 4  # one K-major tile
TF32_ROWS_TILE = B_T * 128  # one row-major tile
DA, DM = 0, TF32_TILE  # Inter32 byte offsets
DA_ROWS = 2 * TF32_TILE
DIAG_STAGES = 4
QK_RAW_STAGES = 4
DV_STAGES = 2
SCHED_STAGES = 8
# Two-way rings wait with the suspend-time hint: the layer's spin wait peels one try and
# branches over the retry when it succeeds, and on this 16-warp kernel the taken branches cost
# more instruction fetch than the hint (A/B: 1.10x -> 1.05x of the upstream kernel at d 128).
# The recurrence keeps upstream's hint-less loop (suspending it: 1.16x).
CHANNEL_WAIT = "suspend"
RECURRENCE_WAIT = "spin_loop"
# The launch bundles compile every KDA kernel at --opt-level 2, which can move where LLVM
# contracts fp32 multiply-adds; the standalone build uses the same level as the bundled kernel.
OPT_LEVEL = 2

# Early publications inside the dqk (DQ / DKI / DKR) and decay handles.
#   KDI (2)  K decay / K inv of the decay stage -> mma, regmma, cg2 (early ``decay`` commit).
#   SCALE (2) 2^g_last of the decay stage -> cg1 (early ``decay`` commit); rewritten two chunks
#            later, after cg0's ``decay`` acquire, which follows mma's wait for the nbdy_in
#            that cg1 signals after its SCALE wait.
DQ, DKI, DKR, KDI, SCALE = 0, 1, 2, 3, 5
TSIG_COUNTS = (1, 1, 1, 128, 128, 128, 128)
# With TF32 solve, cg0 waits for the prior K restore read only when refilling: no final wait.
KRESTORE_FREE = len(TSIG_COUNTS)


# ---- small PTX helpers ------------------------------------------------------------------------


@cute.jit
def _wait(bar, phase, fence: cutlass.Constexpr[bool] = True):
    """Hint-less parity wait written as upstream's loop (``while not try_wait``): ptxas places
    the retry out of line, so a satisfied wait falls through instead of taking a branch over a
    peeled retry (an instruction-fetch stall on this kernel's 16 warps). Then
    ``tcgen05.fence::after_thread_sync``: the raw ``tsig`` signals hand TMEM between threads;
    ``fence=False`` omits it where a later wait's fence precedes the caller's next tcgen05
    operation (``AFTER_FENCE_COVERED``)."""
    while not cute.arch.mbarrier_try_wait(bar, phase):
        pass
    if cutlass.const_expr(fence):
        tcgen05_after_thread_sync()


@cute.jit
def arrive(bar):
    """One thread's arrival on a raw ``tsig`` signal without a fence: only where an earlier
    before fence already follows its TMEM accesses (``BEFORE_FENCE_COVERED``)."""
    cute.arch.mbarrier_arrive(bar)


@cute.jit
def _lds_u16_pair(addr0, addr1):
    """Two 16-bit SMEM elements packed into one word (``addr0`` in the low half)."""
    return inline_ptx(
        "{ .reg .b16 l, h; ld.shared.b16 l, [$1]; ld.shared.b16 h, [$2]; mov.b32 $0, {l, h}; }",
        write_only_types=[Int32],
        read_only_args=[Int32(addr0), Int32(addr1)],
    )


@cute.jit
def _sts_16(addr, value, dtype: cutlass.Constexpr):
    """Round one fp32 value to ``dtype`` (16-bit) and store it."""
    tag = "bf16" if cutlass.const_expr(dtype is cutlass.BFloat16) else "f16"
    inline_ptx(
        f"{{ .reg .b16 h; cvt.rn.{tag}.f32 h, $1; st.shared.b16 [$0], h; }}",
        read_only_args=[Int32(addr), value],
    )


@cute.jit
def _half(word, n: cutlass.Constexpr[int], dtype: cutlass.Constexpr):
    """16-bit half ``n`` of a packed word, widened to fp32 (exact). Kept as DSL conversions, as
    upstream writes them: LLVM then folds the widening into the consumer (``fma.rn.f32.bf16``,
    half selectors) instead of a separate unpack."""
    return cutlass.Vector.from_elements((word,), Int32).bitcast(dtype)[n].to(Float32)


@cute.jit
def _lds_wide(addr, dtype: cutlass.Constexpr):
    """One 16-bit SMEM element at byte address ``addr``, widened to fp32 (see ``_half``)."""
    return cute.make_ptr(dtype, addr, cute.AddressSpace.smem, assumed_align=2).load().to(Float32)


@dataclass(frozen=True)
class KdaBpropParams:
    q_load: RaggedTma  # (token, dim, head) loads, zero past each sequence end
    k_load: RaggedTma
    v_load: RaggedTma
    g_load: RaggedTma
    do_load: RaggedTma
    dq_store: RaggedTma  # (token, dim, head) stores, dropping rows past each sequence end
    dk_store: RaggedTma
    dv_store: RaggedTma
    dg_store: RaggedTma
    tma_ckpt: cute.CopyAtom
    mCkpt: cute.Tensor  # (d_v, d_k, head, row)
    box_io: cute.ComposedLayout  # one 16 x 64 16-bit swizzled box
    box_g: cute.ComposedLayout  # one 16 x 128-byte gate box
    box_ckpt: cute.ComposedLayout  # one d_v x 64 16-bit swizzled box
    beta: cute.Tensor  # (token, head)
    dbeta: cute.Tensor
    dstate_in: cute.Tensor | None  # (row, head, d_v, d_k) fp32
    dstate0: cute.Tensor | None
    work_items: cute.Tensor  # (rows, WORK_ITEM_FIELDS)
    work_count: cute.Tensor  # (1,)
    scheduler: cute.Tensor  # (>= 1,) zeroed ticket counter
    q_ratio: Int32  # output heads per q / k / v head
    k_ratio: Int32
    v_ratio: Int32
    scale: Float32
    s_state: Int32  # SMEM byte addresses of the buffers (stage 0)
    s_dstate: Int32
    s_kdecay: Int32
    s_kinv: Int32
    s_qdecay: Int32
    s_scale: Int32
    s_inter: Int32
    s_do: Int32
    s_dv: Int32
    s_q: Int32
    s_k: Int32
    s_v: Int32
    s_g: Int32
    s_dy: Int32
    s_u: Int32
    s_u_lo: Int32
    s_dq: Int32
    s_dk: Int32
    s_dg: Int32
    s_beta: Int32
    s_diag: Int32
    s_red: Int32
    s_betam: Int32
    s_kdecay32: Int32  # TF32 decay path: K_decay and Q_decay, 16 x 16 gradient tiles
    s_qdecay32: Int32
    s_krestore: Int32
    s_inter32: Int32


class KdaBprop(WarpSpecialized):
    """Warpdrive KDA backward for ``io`` fp16/bf16 operands and an fp32 or ``io`` gate.

    ``use_initial_state``: the item's first chunk has a checkpoint (else chunk 0 starts from
    zero state). ``use_dstate_in`` / ``use_dstate0``: seed dS from ``dstate_in`` / store the
    final dS to ``dstate0``.
    ``fastmath=False`` exponentiates the gates with the non-flushing ``exp2`` and reciprocal.
    See NOTE [KDA operand precision] in ``kda_common`` for the forward and backward dtypes."""

    def __init__(
        self,
        io: str,
        gate: str,
        d_k: int,
        d_v: int,
        use_initial_state: bool,
        use_dstate_in: bool,
        use_dstate0: bool,
        num_ctas: int,
        fastmath: bool = True,
        *,
        precision: OperandDtypes | None = None,
        beta_dtype: str | None = None,
    ):
        if d_k not in HEAD_DIMS or d_v not in HEAD_DIMS:
            raise ValueError(f"the KDA bprop serves d_k, d_v in {HEAD_DIMS}, got {d_k}, {d_v}")
        if io not in ("fp16", "bf16") or gate not in ("fp32", io):
            raise ValueError(f"io must be fp16/bf16 and the gate fp32 or io, got {io}, {gate}")
        self.io, self.gate, self.d_k, self.d_v = io, gate, d_k, d_v
        # Standalone compiles read these; a bundle's host passes its own tensors (None).
        self.beta_dtype = beta_dtype
        self.use_initial_state = use_initial_state
        self.use_dstate_in, self.use_dstate0 = use_dstate_in, use_dstate0
        self.num_ctas, self.fastmath = num_ctas, fastmath
        self.first_state_chunk = 0 if use_initial_state else 1
        self.io_dtype = io_t = CUTE_DTYPES[io]
        self.gate_dtype = CUTE_DTYPES[gate]
        self.precision = precision if precision is not None else operand_dtypes(io, "bf16")
        self.tf32_decay = self.precision.decay_dtype == "tf32"
        # dQ's and dK inv's score terms read one rounded scale dA tile; dQ's lands in the dU
        # columns (free after du_in) so that the state term keeps unscaled dO. The bf16-io TF32
        # decay paths keep dQ's unscaled dA tile.
        self.scaled_da = io == "fp16" or not self.tf32_decay
        self.tf32_solve = self.precision.solve_dtype == "tf32"
        # TF32 keeps FP16's ten fraction bits, so only a BF16 solve needs beta dM rounded to the
        # io dtype before the TF32 multiply; an FP16 cast would only lose range.
        self.round_dm = self.tf32_decay and not self.tf32_solve and io == "bf16"
        self.decay_t = Float32 if self.tf32_decay else io_t
        self.inter_tiles = TF32_INTER_TILES if self.tf32_decay else INTER_TILES
        self.inter32_rows_bytes = TF32_TILE if self.tf32_solve else TF32_ROWS_TILE
        self.qk_raw_stages = QK_RAW_STAGES - int(self.tf32_solve)
        self.solve_stages = 1 if self.tf32_solve else INTER_STAGES
        self.solve_cols = B_T if self.tf32_solve else B_T // 2
        # Using one Inter32 stage frees enough shared memory to double-buffer dO.
        tf32_stages = 1 if self.tf32_decay else INTER_STAGES
        f32 = Float32
        io_b = io_t.width // 8
        plan = self.smem_plan = SmemPlan()
        sched_buf = plan.buffer("Ticket", Int32)
        # Small fp32 arrays first, then upstream's SharedStorage order.
        buf = {
            "Beta": plan.buffer("Beta", f32, align=64),
            "Diag": plan.buffer("Diag", f32, align=64),
            "Red": plan.buffer("Red", f32, align=64),
            "BetaM": plan.buffer("BetaM", f32, align=64),
        }
        for name in ("State", "Dstate", "Kdecay", "Kinv", "Qdecay"):
            buf[name] = plan.buffer(name, self.decay_t if name == "Kinv" else io_t, align=1024)
        buf["Scale"] = plan.buffer("Scale", f32, align=16)
        for name in ("Inter", "Do", "Dv", "Q", "K", "V"):
            buf[name] = plan.buffer(name, io_t, align=1024)
        buf["Gate"] = plan.buffer("Gate", f32, align=1024)  # a 16-bit gate fills each half
        for name in ("Dy", "U", "Dq", "Dk"):
            buf[name] = plan.buffer(name, io_t, align=1024)
        buf["Dgate"] = plan.buffer("Dgate", self.gate_dtype, align=1024)
        if self.tf32_decay:
            for name in ("Kdecay32", "Qdecay32", "Inter32"):
                buf[name] = plan.buffer(name, f32, align=1024)
        buf["Krestore"] = plan.buffer("Krestore", io_t, align=1024)
        if self.tf32_solve:
            buf["Ulo"] = plan.buffer("Ulo", io_t, align=1024)
        self.buf = buf

        raw_bytes = B_T * (2 * d_k * io_b + d_v * io_b + d_k * (self.gate_dtype.width // 8))
        # The TMA check reports the loads unverified: it cannot follow the per-item views.
        self.raw = Ring(
            RAW_STAGES,
            Tma(raw_bytes),
            {"cg0": Threads, "cg1": Threads, "cg2": Threads},
            buffer={k: buf[k] for k in ("Q", "K", "V", "Gate")},
            wait=CHANNEL_WAIT,
        )
        # The MMA warp also reads dO (three GEMMs) without releasing it, as upstream: the load
        # warp refills a stage after the epilogue's release, which follows u_smem of the same
        # chunk, which cg1 signals after the U GEMM's commit, which covers every earlier GEMM.
        self.do = Ring(RAW_STAGES, Tma(B_T * d_v * io_b), Threads, buffer=buf["Do"], wait=CHANNEL_WAIT)
        self.state = Ring(
            1,
            Tma(d_k * d_v * io_b),
            {"mma": Umma, "cg0": Threads},
            buffer=buf["State"],
            wait=CHANNEL_WAIT,
        )
        # cg0's warp 0 fills beta, and all four of its warps publish it; regmma and cg1 read it.
        self.beta = Ring(
            BETA_STAGES,
            Warps,
            Threads,
            buffer=buf["Beta"],
            wait=CHANNEL_WAIT,
        )
        # One decay stage holds K decay, K inv, Q decay and 2^g_last; cg0 publishes the first
        # two and the last early (tsig KDI / SCALE) and commits after Q decay.
        self.decay = Ring(
            DECAY_STAGES,
            Threads,
            {"mma": Umma, "epilogue": Threads},
            commit_fence="smem_async",
            buffer={
                k: buf[k]
                for k in ("Kdecay", "Kinv", "Qdecay", "Scale", "Kdecay32", "Qdecay32", "Krestore")
                if k in buf and (k != "Krestore" or not self.tf32_solve)
            },
            wait=CHANNEL_WAIT,
        )
        # cg2 only reads these TMEM stages: its releases wait for the loads (tcgen05.wait::ld)
        # before cg0 may store the next chunk over them.
        self.qk_raw = Ring(
            self.qk_raw_stages,
            Threads,
            Threads,
            commit_fence="tmem_store",
            release_fence="tmem_load",
            wait=CHANNEL_WAIT,
        )
        self.state_in = Ring(
            2,
            Threads,
            {"mma": Umma, "cg2": Threads},
            commit_fence="tmem_store",
            release_fence="tmem_load",
            wait=CHANNEL_WAIT,
        )
        # With 16-bit decay the 16 x 16 tiles share upstream's interleaved ``Inter`` stage (A, T, dA,
        # dM, -dM); with TF32 decay, dA and dM move to ``Inter32`` (see TF32_INTER_TILES).
        smem = "smem_async"
        self.tinv = Ring(self.solve_stages, Threads, Umma, commit_fence=smem, wait=CHANNEL_WAIT)
        self.a = Ring(self.solve_stages, Threads, Umma, commit_fence=smem, wait=CHANNEL_WAIT)
        self.da = Ring(tf32_stages, Threads, Umma, commit_fence=smem, wait=CHANNEL_WAIT)
        self.dm = Ring(tf32_stages, Threads, Umma, commit_fence=smem, wait=CHANNEL_WAIT)
        self.da_diag = Ring(DIAG_STAGES, Threads, Threads, buffer=buf["Diag"], wait=CHANNEL_WAIT)
        # Only cg2's dkd load is inside its dqk handle. Its release also drains dq, dki,
        # conditional dkr and (with scaled dA) du, read after raw signals before dqk.wait().
        self.dqk = Ring(1, Umma, Threads, release_fence="tmem_load", wait=CHANNEL_WAIT)
        self.dstate = Ring(
            1,
            Threads,
            {"mma": Umma, "cg2": Threads},
            commit_fence=smem,
            buffer=buf["Dstate"],
            wait=CHANNEL_WAIT,
        )
        # Staging for the epilogue's TMA stores (the async proxy reads them).
        self.dq = Ring(1, Threads, Threads, commit_fence=smem, buffer=buf["Dq"], wait=CHANNEL_WAIT)
        # dK is staged by the same threads right after dQ: dQ's commit fence covers its stores.
        self.dk = Ring(1, Threads, Threads, commit_fence=(), buffer=buf["Dk"], wait=CHANNEL_WAIT)
        self.dgate = Ring(1, Threads, Threads, commit_fence=smem, buffer=buf["Dgate"], wait=CHANNEL_WAIT)
        # The MMA warp reads dV (dK decay part) without releasing it, as upstream: cg1 rewrites
        # a stage after the epilogue's release, two chunks later, after waiting for K S of that
        # chunk, whose commit covers the dK decay GEMM.
        self.dv = Ring(DV_STAGES, Threads, Threads, commit_fence=smem, buffer=buf["Dv"], wait=CHANNEL_WAIT)
        self.sched = Ring(SCHED_STAGES, Warps, Warps, buffer=sched_buf, wait=CHANNEL_WAIT)

        # MMA -> cg1, once per chunk except state_k (only with a checkpoint). K S shares
        # columns with dY, and dU with a dQ term. cg1 completes those reads via the
        # subsequent TMEM stores and wait::st before du_in. The next U and dY follow
        # u_smem and nbdy_in respectively, both after their wait::ld.
        self.state_k = Ring(1, Umma, Threads, empty=False, wait=RECURRENCE_WAIT)
        self.du_acc = Ring(1, Umma, Threads, empty=False, wait=RECURRENCE_WAIT)
        self.u_acc = Ring(1, Umma, Threads, empty=False, release_fence="tmem_load", wait=RECURRENCE_WAIT)
        self.dy_acc = Ring(1, Umma, Threads, empty=False, release_fence="tmem_load", wait=RECURRENCE_WAIT)
        self.dstate_acc = Ring(1, Umma, Threads, empty=False, wait=RECURRENCE_WAIT)
        # cg1 -> MMA. Y (also dO with a TF32 solve) and dU are read before dy_acc;
        # -beta dY and the dS operands before dstate_acc. dstate_in publishes the seed
        # (if present) and each capture, dstate0 closes every nonempty item before reuse.
        self.y_in = Ring(1, Threads, Umma, empty=False, commit_fence="tmem_store", wait=RECURRENCE_WAIT)
        self.du_in = Ring(1, Threads, Umma, empty=False, commit_fence="tmem_store", wait=RECURRENCE_WAIT)
        self.nbdy_in = Ring(1, Threads, Umma, empty=False, commit_fence="tmem_store", wait=RECURRENCE_WAIT)
        # The explicit wait::st completes stores of both dstate_in (read by the dU product) and
        # the scaled accumulator (used later, outside that conditional handle).
        self.dstate_in = Ring(1, Threads, Umma, empty=False, wait=RECURRENCE_WAIT)
        self.dstate0 = Ring(1, Threads, Umma, empty=False, wait=RECURRENCE_WAIT)
        # U -> MMA and epilogue; dY also publishes U to regmma. The next U and dY follow
        # MMA's waits for dA and dM. regmma rewrites the M-term after the next dy_smem.
        self.u_smem = Ring(1, Threads, Threads, empty=False, wait=RECURRENCE_WAIT)
        self.dy_smem = Ring(1, Threads, Threads, empty=False, wait=RECURRENCE_WAIT)
        self.dbeta_m = Ring(1, Threads, Threads, empty=False, wait=RECURRENCE_WAIT)
        signal_counts = (*TSIG_COUNTS, 1) if self.tf32_solve else TSIG_COUNTS
        self.tsig = Barriers(len(signal_counts), counts=list(signal_counts))
        self.cg0_sync = NamedBarrier(threads=128)
        self.cg1_sync = NamedBarrier(threads=128)
        self.tmem_plan = (
            TmemPlan()
            .region("dstate", d_k)
            .region("dstate_in", d_k // 2)
            .region("state_in", d_v // 2, 2)
            .region("kstate", B_T)  # K S, then dY
            .region("u", B_T)
            .region("du", B_T)
            .region("dq", B_T)
            .region("dkd", B_T)
            .region("dki", B_T)
            .region("dkr", B_T)
            .region("yin", self.solve_cols)  # Y, then -beta dY
            .region("duin", self.solve_cols)  # dO, then dU with tf32 solve
            .region("qraw", B_T // 2, self.qk_raw_stages)
            .region("kraw", B_T // 2, self.qk_raw_stages)
        )
        self.work = WorkStream(schedule=OneShot(grid="1d"), ready=PdlWait())

        # ---- GEMM geometry (upstream's MmaDesc set) ----------------------------------------
        def desc(m, n, k, *, at=False, bt=False):
            idesc = instr_desc(f32, io_t, io_t, m=m, n=n, a_mn_major=at, b_mn_major=bt)
            return MmaDesc(M=m, N=n, K=k, bpe_a=io_b, bpe_b=io_b, idesc=idesc, atranspose=at, btranspose=bt)

        self.g_kstate = desc(d_v, B_T, d_k)  # state(S) @ K decay^T; dS input(T) @ K inv
        self.g_do_a = desc(d_v, B_T, B_T, at=True, bt=True)  # dO^T(S) @ A
        self.g_do_qd = desc(d_v, d_k, B_T, at=True, bt=True)  # dO^T(S) @ Q decay
        self.g_solve32 = solve_mma_desc(d_v, Float32)
        self.g_t = desc(d_v, B_T, B_T)  # Y(T) @ T^-1
        self.g_t_trans = desc(d_v, B_T, B_T, bt=True)  # dU(T) @ T^-T
        self.g_dy_kd = desc(d_v, d_k, B_T, bt=True)  # -beta dY(T) @ K decay
        self.g_state_t = desc(d_k, B_T, d_v)  # state(T) @ dO^T / (beta dY)^T
        self.g_dstate_u = desc(d_k, B_T, d_v, at=True)  # dS(S) @ U^T
        self.g_kt_d = desc(d_k, B_T, B_T, at=True)  # K inv^T(S) @ dA^T / dM^T
        self.g_kt_dt = desc(d_k, B_T, B_T, at=True, bt=True)  # Q / K decay^T(S) @ dA / -dM
        # TF32 pairwise gradient products read MN-major decay tiles.
        tf32 = {"m": d_k, "n": B_T, "a_mn_major": True}
        self.tf32_idesc = instr_desc(f32, f32, f32, **tf32)
        # dK_inv needs the transposed dA/dM tiles; select their layout and the sign of dM.
        self.tf32_idesc_rows = instr_desc(f32, f32, f32, **tf32, b_mn_major=not self.tf32_solve)
        self.tf32_idesc_rows_neg = instr_desc(f32, f32, f32, **tf32, b_mn_major=not self.tf32_solve, b_negate=True)

    def tma_slot_rows(self, heads: int) -> int:
        """Rows of the TMA slot buffer: Q, K, V, gate, dO, dQ, dK, dV and dGate, keyed by head."""
        return tma_slot_rows(9, B_T, heads)

    def get_name(self) -> str:
        flags = f"{int(self.use_initial_state)}{int(self.use_dstate_in)}{int(self.use_dstate0)}"
        name = f"wd_kda_bprop_{self.io}_g{self.gate}_k{self.d_k}_v{self.d_v}_f{flags}"
        name += precision_suffix(self.io, self.precision)
        return name if self.fastmath else f"{name}_nofm"

    # ---- work decode -------------------------------------------------------------------

    @cute.jit
    def item(self, params: KdaBpropParams, tile):
        """``(batch, head, batch_start, seqlen, write_start, write_end, compute_end)`` of work
        row ``tile`` (chunk-unit bounds; batch_start and seqlen in tokens)."""
        row = params.work_items
        start = row[tile, BATCH_START]
        return (
            row[tile, BATCH],
            row[tile, HEAD],
            start,
            row[tile, BATCH_END] - start,
            row[tile, WRITE_START],
            row[tile, WRITE_END],
            row[tile, COMPUTE_END],
        )

    @cute.jit
    def has_dstate(self, rev):
        """Whether this chunk starts from a state gradient (TMEM dS)."""
        if cutlass.const_expr(self.use_dstate_in):
            return cutlass.Boolean(True)
        return cutlass.Boolean(rev > 0)

    @cute.jit
    def sig_wait(self, name: cutlass.Constexpr[str], bar, phase, fence: cutlass.Constexpr[bool] = True):
        """A raw (``tsig`` or unbound channel) wait, as a named trace range when tracing
        (``fence`` as for ``_wait``)."""
        with self.trace_region(name + ".wait"):
            _wait(bar, phase, fence)

    def operand_stage(self, tmem, name: str, warp, stage, *, write=False, rows=128):
        """One packed Q, K or state tile, or its low half for ``rows=64``. Trace every slot the
        dynamic index can select."""
        region = self.tmem_plan.regions[name]
        lanes = m64_lanes if rows == 64 else None
        ptr = tmem.view(name, read=not write, write=write, lanes=lanes)
        for slot in range(1, region.slots):
            tmem.access(name, slot, read=not write, write=write, lanes=lanes)
        tiles = warp_tile(ptr, warp, region.cols * region.slots, Int32)
        tile = cute.local_tile(tiles, (region.cols, 32), (stage, 0))
        return lane_half(tile, 0) if rows == 64 else tile

    def load_gradient(self, tmem, name: str, warp) -> list:
        """One token tile of dQ or a dK term, one or two channels per lane."""
        ptr = tmem.view(name, read=True, lanes=m64_lanes if self.d_k == 64 else None)
        tile = warp_tile(ptr, warp, B_T)
        return load_tmem(lane_half(tile, 0) if self.d_k == 64 else tile)

    def load_qk(self, tmem, name: str, warp, stage) -> list:
        return load_accumulator_words(self.operand_stage(tmem, name, warp, stage, rows=self.d_k))

    def read_state_operand(self, tmem):
        for slot in range(self.tmem_plan.regions["state_in"].slots):
            mma_tmem_access(tmem, "state_in", self.d_k, slot=slot, read=True)

    # ---- load (warp 14): Q, K, Gate, V, dO, checkpoints; the next item -----------------

    @role(warps=14, regs=56)
    @cute.jit
    def load(
        self,
        params: KdaBpropParams,
        *,
        raw: Producer,
        do: Producer,
        state: Producer,
        sched: Producer,
        work: WorkCursor,
    ):
        while work.valid:
            unit, _, _ = work.item
            total = params.work_count[0]
            tile = Int32(unit)
            while tile < total:
                fields = self.item(params, tile)
                raw, do, state = self.load_item(params, fields, raw, do, state)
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
        return raw, do, state, sched, work

    @cute.jit
    def load_item(self, params: KdaBpropParams, fields, raw, do, state):
        """Q, K, gate, V, dO and checkpoints of every chunk of one item, last chunk first."""
        io, io_b = self.io_dtype, self.io_dtype.width // 8
        g_cols = 128 // (self.gate_dtype.width // 8)
        box_io = params.box_io
        batch, head, start, seqlen, write_start, _we, compute_end = fields
        head_q = head // params.q_ratio
        head_k = head // params.k_ratio
        head_v = head // params.v_ratio
        loads = (params.q_load, params.k_load, params.g_load, params.v_load, params.do_load)
        moves_rows = compute_end > write_start
        descs = segment_descriptors(loads, start + seqlen, head, moves_rows)
        q_desc, k_desc, g_desc, v_desc, do_desc = descs
        for rev in cutlass.range(compute_end - write_start, unroll=1):
            chunk = compute_end - 1 - rev
            rows = (start + chunk * B_T, cutlass.min(seqlen - chunk * B_T, B_T))
            with raw.produce() as h:
                bar = h.barrier
                qk_stage = h.index * (self.d_k * B_T * io_b)
                q_boxes = boxes_at(io, params.s_q + qk_stage, box_io, self.d_k // 64)
                ragged_load_boxes(params.q_load, q_boxes, rows, (head_q,), bar, q_desc)
                k_boxes = boxes_at(io, params.s_k + qk_stage, box_io, self.d_k // 64)
                ragged_load_boxes(params.k_load, k_boxes, rows, (head_k,), bar, k_desc)
                g_stage = h.index * (self.d_k * B_T * 4)
                g_boxes = boxes_at(self.gate_dtype, params.s_g + g_stage, params.box_g, self.d_k // g_cols)
                ragged_load_boxes(params.g_load, g_boxes, rows, (head,), bar, g_desc)
                v_stage = h.index * (self.d_v * B_T * io_b)
                v_boxes = boxes_at(io, params.s_v + v_stage, box_io, self.d_v // 64)
                ragged_load_boxes(params.v_load, v_boxes, rows, (head_v,), bar, v_desc)
            with do.produce() as h:
                do_stage = h.index * (self.d_v * B_T * io_b)
                do_boxes = boxes_at(io, params.s_do + do_stage, box_io, self.d_v // 64)
                ragged_load_boxes(params.do_load, do_boxes, rows, (head,), h.barrier, do_desc)
            if chunk >= self.first_state_chunk:
                with state.produce() as h:
                    # BT16 checkpoint row: // 16 emits a signed division correction on SM103.
                    row = (start >> 4) + batch + chunk
                    boxes = boxes_at(io, params.s_state, params.box_ckpt, self.d_k // 64)
                    src = params.mCkpt[None, None, head, row]
                    tma_load_boxes(params.tma_ckpt, src, boxes, h.barrier)
        return raw, do, state

    # ---- compute group 0 (warps 0-3): gate scan, decay operands, raw Q/K, state copy --------

    @role(warps=range(4), regs=144)
    @cute.jit
    def cg0(
        self,
        params: KdaBpropParams,
        *,
        raw: Consumer,
        state: Consumer,
        decay: Producer,
        qk_raw: Producer,
        state_in: Producer,
        beta: Producer,
        sched: Consumer,
        work: WorkCursor,
        tsig: Barriers,
        tmem: Tmem,
        me: Local,
    ):
        lane, warp = me.lane, me.warp
        d_k = self.d_k
        channel_rows = d_k // 4
        channel_active = cutlass.Boolean(True)
        channel = warp * 32 + lane
        if cutlass.const_expr(channel_rows < 32):
            channel_active = lane < channel_rows
            channel = warp * channel_rows + (lane & (channel_rows - 1))
        base = Int32(0)
        while work.valid:
            unit, _, _ = work.item
            total = params.work_count[0]
            tile = Int32(unit)
            while tile < total:
                _b, head, start, seqlen, write_start, _we, compute_end = self.item(params, tile)
                n_chunks = compute_end - write_start
                for rev in cutlass.range(n_chunks, unroll=1):
                    n = base + rev
                    chunk = compute_end - 1 - rev
                    chunk_start = chunk * B_T
                    # ---- beta (warp 0): one chunk's scalars, zero past the sequence end --------
                    # Before: the last chunk's state release (without a state, qk_raw's commit)
                    # fences cg0's TMEM stores. After: qk_raw's acquire does.
                    with beta.produce(skip_fence="both", reason=BOTH_FENCES_COVERED) as bh:
                        bh.access(write=True, by="threads")
                        if warp == 0 and lane < B_T:
                            token = chunk_start + lane
                            value = Float32(0.0)
                            if token < seqlen:
                                value = params.beta[start + token, head].to(Float32)
                            sts_f32(params.s_beta + 4 * (bh.index * B_T + lane), value)
                    raw, state, decay, qk_raw, state_in = self.cg0_chunk(
                        params,
                        raw,
                        state,
                        decay,
                        qk_raw,
                        state_in,
                        tsig,
                        n,
                        chunk,
                        lane,
                        warp,
                        channel,
                        channel_active,
                        tmem,
                    )
                base += n_chunks
                sched, tile = next_tile(sched, skip_fence="before")
            work.advance()
        return raw, state, decay, qk_raw, state_in, beta, sched, work

    @cute.jit
    def cg0_chunk(
        self,
        params,
        raw,
        state,
        decay,
        qk_raw,
        state_in,
        tsig,
        n,
        chunk,
        lane,
        warp,
        channel,
        channel_active,
        tmem,
    ):
        io = self.io_dtype
        d_k, d_v = self.d_k, self.d_v
        dk_halves = d_k // 64
        channel_rows = d_k // 4
        rh = raw.wait(skip_fence="after", reason=AFTER_FENCE_COVERED)
        s_q = params.s_q + rh.index * (d_k * B_T * 2)
        s_k = params.s_k + rh.index * (d_k * B_T * 2)
        s_ex = params.s_g + rh.index * (d_k * B_T * 4)  # fp32 exchange over the raw gate stage

        # ---- gate prefix scan: cumulative log2 gate per key channel, exp2 --------------------
        f32_seg = channel >> 5
        f32_dim = channel - f32_seg * 32
        prefix = Float32(0.0)
        exp_g_last = Float32(0.0)
        if cutlass.const_expr(self.gate == "fp32"):
            for pair in cutlass.range(B_T // 2, unroll=1):
                row0 = pair * 2
                row1 = row0 + 1
                g0 = lds_f32(s_ex + 4 * (f32_seg * (B_T * 32) + row0 * 32 + swizzle_xor_128b(row0, f32_dim, 4)))
                g1 = lds_f32(s_ex + 4 * (f32_seg * (B_T * 32) + row1 * 32 + swizzle_xor_128b(row1, f32_dim, 4)))
                g0 = g0 * Float32(RCP_LN2)
                g1 = g1 * Float32(RCP_LN2)
                p0, pair_sum = fadd2(prefix, g0, g0, g1)
                p1 = prefix + pair_sum
                e0 = cute.math.exp2(p0, fastmath=self.fastmath)
                e1 = cute.math.exp2(p1, fastmath=self.fastmath)
                # exp2(g) goes in place over this raw gate pair, into slots that other lanes of
                # this warp read (below 32 channel rows, duplicate lanes store equal values to
                # equal slots): the warp sync orders every lane's reads of the pair first. Later
                # pairs touch other rows. Loading all 16 rows before one sync, as cuDNN Frontend
                # v1.32.1 does with a cg0 barrier (v1.30.0 had none), measured 2-5% slower.
                cute.arch.sync_warp()
                sts_f32(s_ex + segment_gate_offset(row0, channel, f32_seg), e0)
                sts_f32(s_ex + segment_gate_offset(row1, channel, f32_seg), e1)
                prefix = p1
                exp_g_last = e1
        else:
            raw_seg = channel >> 6
            raw_col = channel - raw_seg * 64
            graw = cute.make_rmem_tensor((B_T,), Float32)
            for row in cutlass.range_constexpr(B_T):
                g = _lds_wide(
                    s_ex + 2 * (raw_seg * (B_T * 64) + row * 64 + swizzle_xor_128b(row, raw_col)),
                    self.gate_dtype,
                )
                graw[row] = g * Float32(RCP_LN2)
            # Every raw gate is read before the exchange stores.
            self.cg0_sync.sync(aligned=True, skip_fence="both", reason=BOTH_FENCES_COVERED)
            for pair in cutlass.range_constexpr(B_T // 2):
                row0 = pair * 2
                row1 = row0 + 1
                p0, pair_sum = fadd2(prefix, graw[row0], graw[row0], graw[row1])
                p1 = prefix + pair_sum
                e0 = cute.math.exp2(p0, fastmath=self.fastmath)
                e1 = cute.math.exp2(p1, fastmath=self.fastmath)
                if channel_active:
                    sts_f32(s_ex + segment_gate_offset(row0, channel, f32_seg), e0)
                    sts_f32(s_ex + segment_gate_offset(row1, channel, f32_seg), e1)
                prefix = p1
                exp_g_last = e1

        # ---- the decay stage: 2^g_last first (cg1's dS decay) --------------------------------
        dh = decay.acquire(skip_fence="after", reason=AFTER_FENCE_COVERED)
        stage = dh.index
        if channel_active:
            sts_f32(params.s_scale + 4 * (stage * d_k + channel), exp_g_last)
        arrive(tsig + SCALE + stage)

        # ---- raw Q/K: SMEM -> TMEM ring (channel-major, zero past the sequence end) ---------
        qh = qk_raw.acquire()
        r_seg = channel >> 6
        r_dim = channel - r_seg * 64
        q_words = cute.make_rmem_tensor((B_T // 2,), Int32)
        k_words = cute.make_rmem_tensor((B_T // 2,), Int32)
        for t2 in cutlass.range_constexpr(B_T // 2):
            t0 = 2 * t2
            a0 = 2 * (r_seg * (B_T * 64) + t0 * 64 + swizzle_xor_128b(t0, r_dim))
            a1 = 2 * (r_seg * (B_T * 64) + (t0 + 1) * 64 + swizzle_xor_128b(t0 + 1, r_dim))
            q_words[t2] = _lds_u16_pair(s_q + a0, s_q + a1)
            k_words[t2] = _lds_u16_pair(s_k + a0, s_k + a1)
        for name, words in (("qraw", q_words), ("kraw", k_words)):
            tile = self.operand_stage(tmem, name, warp, qh.index, write=True)
            store_tmem(tile, [words[i] for i in range(B_T // 2)])
        qh.commit()
        # Every exp2 exchange store lands before its reads.
        self.cg0_sync.sync(aligned=True, skip_fence="both", reason=BOTH_FENCES_COVERED)

        # ---- raw Q/K rows, exp2(g) of the row -------------------------------------------------
        decay_row = warp * (B_T // 4) + (lane >> 3)
        lane_in_row = lane & 7
        q_rows = cute.make_rmem_tensor((dk_halves * 4,), Int32)
        k_rows = cute.make_rmem_tensor((dk_halves * 4,), Int32)
        for half in cutlass.range_constexpr(dk_halves):
            idx = half * (B_T * 64) + decay_row * 64 + swizzle_xor_128b(decay_row, lane_in_row * 8)
            qw = lds_v4(s_q + 2 * idx)
            kw = lds_v4(s_k + 2 * idx)
            for i in cutlass.range_constexpr(4):
                q_rows[half * 4 + i] = qw[i]
                k_rows[half * 4 + i] = kw[i]
        raw_q = []
        raw_k = []
        for i in cutlass.range_constexpr(dk_halves * 4):
            lo, hi = f16x2_to_f32(q_rows[i], dtype=io)
            raw_q += [lo, hi]
            lo, hi = f16x2_to_f32(k_rows[i], dtype=io)
            raw_k += [lo, hi]
        cute.arch.fence_view_async_shared()
        exp_g = []
        for half in cutlass.range_constexpr(dk_halves):
            exp_g += gate_fragment(s_ex, decay_row, half * 64 + lane_in_row * 8)
        exp_last = []  # Last-token decay for K_restore.
        s_last = dh.view("Scale", read=True).iterator.toint()
        for half in cutlass.range_constexpr(dk_halves):
            for grp in cutlass.range_constexpr(2):
                exp_last += ld_shared_f32(s_last + 4 * (half * 64 + lane_in_row * 8 + grp * 4), 4)
        rh.release(skip_fence="before", reason=BEFORE_FENCE_COVERED)

        # ---- K decay = K 2^g, K inv = K 2^-g ----------------------------------------------------
        op_stage = stage * (d_k * B_T * 2)
        if cutlass.const_expr(self.tf32_solve) and n > 0:
            self.sig_wait("krestore_empty", tsig + KRESTORE_FREE, (n - 1) & 1, fence=False)
        for half in cutlass.range_constexpr(dk_halves):
            lo, hi = half * 8, (half + 1) * 8
            kd, ki, kr, kd32, ki32 = decay_operands(
                raw_k[lo:hi], exp_g[lo:hi], exp_last[lo:hi], io, self.tf32_decay, self.fastmath
            )
            off = op_stage + 2 * (half * (B_T * 64) + decay_row * 64 + swizzle_xor_128b(decay_row, lane_in_row * 8))
            if cutlass.const_expr(self.tf32_decay):
                for base, vals in ((params.s_kinv, ki32), (params.s_kdecay32, kd32)):
                    sts_tf32x8(
                        base + 2 * op_stage,
                        decay_row,
                        half * 64 + lane_in_row * 8,
                        vals,
                        d_k,
                        umma=True,
                    )
            else:
                st_shared_v4(params.s_kinv + off, ki)
            kr_off = off - op_stage if cutlass.const_expr(self.tf32_solve) else off
            st_shared_v4(params.s_krestore + kr_off, kr)
            st_shared_v4(params.s_kdecay + off, kd)
        cute.arch.fence_view_async_shared()
        arrive(tsig + KDI + stage)

        # Keep the same unscaled Q operand used in forward.
        for half in cutlass.range_constexpr(dk_halves):
            qd = []
            qd32 = []
            for p in cutlass.range_constexpr(4):
                r0 = half * 8 + 2 * p
                qd0, qd1 = fmul2(raw_q[r0], raw_q[r0 + 1], exp_g[r0], exp_g[r0 + 1])
                qd.append(fp32_to_fp16(qd0, qd1, dtype=io))
                qd32 += [qd0, qd1]
            off = op_stage + 2 * (half * (B_T * 64) + decay_row * 64 + swizzle_xor_128b(decay_row, lane_in_row * 8))
            st_shared_v4(params.s_qdecay + off, qd)
            if cutlass.const_expr(self.tf32_decay):
                sts_tf32x8(
                    params.s_qdecay32 + 2 * op_stage,
                    decay_row,
                    half * 64 + lane_in_row * 8,
                    qd32,
                    d_k,
                    umma=True,
                )
        dh.commit(skip_fence="before", reason=BEFORE_FENCE_COVERED)

        # ---- state copy: SMEM -> TMEM f16 (k lanes x v columns) ------------------------------
        sih = state_in.acquire(skip_fence="after", reason=AFTER_FENCE_COVERED)
        if chunk >= self.first_state_chunk:
            sth = state.wait()
            ldm_row = ((lane >> 4) << 3) + (lane & 7)
            ldm_col = ((lane >> 3) & 1) << 3
            k_base = warp * channel_rows
            k_seg_off = (k_base // 64) * (d_v * 64)
            operand = self.operand_stage(tmem, "state_in", warp, sih.index, write=True, rows=d_k)
            for blk in cutlass.range_constexpr(d_v // 16):
                dv_row = blk * 16 + ldm_row
                frag_lo = ldmatrix(
                    params.s_state + 2 * (k_seg_off + dv_row * 64 + swizzle_xor_128b(dv_row, (k_base + ldm_col) & 63)),
                    4,
                    trans=True,
                )
                store_tmem(cute.local_tile(operand, (8, 16), (blk, 0)), frag_lo)
                if cutlass.const_expr(channel_rows == 32):
                    frag_hi = ldmatrix(
                        params.s_state
                        + 2 * (k_seg_off + dv_row * 64 + swizzle_xor_128b(dv_row, (k_base + 16 + ldm_col) & 63)),
                        4,
                        trans=True,
                    )
                    store_tmem(cute.local_tile(operand, (8, 16), (blk, 1)), frag_hi)
            cute.arch.fence_view_async_tmem_store()
            sth.release()
        sih.commit(skip_fence="before", reason=BEFORE_FENCE_COVERED)
        return raw, state, decay, qk_raw, state_in

    # ---- compute group 1 (warps 4-7): dS seed/capture, value-side TMEM operands, dbeta -----

    @role(warps=range(4, 8), regs=168)
    @cute.jit
    def cg1(
        self,
        params: KdaBpropParams,
        *,
        raw: Consumer,
        beta: Consumer,
        dv: Producer,
        dstate: Producer,
        y_in: Producer,
        du_in: Producer,
        nbdy_in: Producer,
        dstate_in: Producer,
        dstate0: Producer,
        u_smem: Producer,
        dy_smem: Producer,
        state_k: Consumer,
        du_acc: Consumer,
        u_acc: Consumer,
        dy_acc: Consumer,
        dstate_acc: Consumer,
        dbeta_m: Consumer,
        sched: Consumer,
        work: WorkCursor,
        tsig: Barriers,
        tmem: Tmem,
        me: Local,
    ):
        lane, warp = me.lane, me.warp
        ov_row = ((lane >> 4) << 3) + (lane & 7)
        ov_col = ((lane >> 3) & 1) << 3
        if cutlass.const_expr(self.d_v == 128):
            value_dim = warp * 32 + lane
            value_base = warp * 32
            row_valid = cutlass.Boolean(True)
        else:
            value_dim = warp * 16 + (lane & 15)
            value_base = warp * 16
            row_valid = lane < 16
        ov_lo = (
            ((value_base + ov_col) >> 6) * (B_T * 64)
            + ov_row * 64
            + swizzle_xor_128b(ov_row, (value_base + ov_col) & 63)
        )
        ov_hi = (
            ((value_base + 16 + ov_col) >> 6) * (B_T * 64)
            + ov_row * 64
            + swizzle_xor_128b(ov_row, (value_base + 16 + ov_col) & 63)
        )
        geo = (lane, me.tid, warp, ov_lo, ov_hi, value_dim, row_valid)
        recurrence = (state_k, y_in, du_acc, du_in, u_acc, u_smem, dy_acc, dy_smem, nbdy_in, dbeta_m, dstate_acc)
        while work.valid:
            unit, _, _ = work.item
            total = params.work_count[0]
            tile = Int32(unit)
            while tile < total:
                batch, head, start, seqlen, write_start, write_end, compute_end = self.item(params, tile)
                n_chunks = compute_end - write_start
                if n_chunks > 0:
                    # Scale, dO and raw all advance once per chunk over the same two stages.
                    # Only seed_dstate uses the first scale; capture waits for subsequent ones.
                    self.sig_wait("scale", tsig + SCALE + raw.index, raw.phase(), fence=False)
                    if cutlass.const_expr(self.use_dstate_in):
                        dstate, dstate_in = self.seed_dstate(
                            params,
                            dstate,
                            dstate_in,
                            geo,
                            tmem,
                            raw.index,
                            batch,
                            head,
                            compute_end == cute.ceil_div(seqlen, B_T),
                        )
                for rev in cutlass.range(n_chunks, unroll=1):
                    raw, beta, dv, dstate, dstate_in, recurrence = self.cg1_chunk(
                        params,
                        raw,
                        beta,
                        dv,
                        dstate,
                        dstate_in,
                        recurrence,
                        tsig,
                        geo,
                        tmem,
                        self.has_dstate(rev),
                        rev + 1 < n_chunks,
                        compute_end - 1 - rev,
                        start,
                        seqlen,
                        head,
                        write_end,
                    )
                if cutlass.const_expr(self.use_dstate0):
                    self.store_dstate0(params, geo, tmem, tile, batch, head, n_chunks)
                if n_chunks > 0:  # Close the item even when no dstate0 store was requested.
                    with dstate0.produce():
                        pass
                sched, tile = next_tile(sched)
            work.advance()
        return raw, beta, dv, dstate, dstate_in, dstate0, *recurrence, sched, work

    @cute.jit
    def seed_dstate(self, params, dstate, dstate_in, geo, tmem, stage, batch, head, seed_true):
        """dS of the item's last chunk: ``dstate_in[batch, head] 2^g_last`` (zero for a split
        item's warmup), as the fp32 accumulator, and ``dstate_in`` itself as the 16-bit MMA operand
        and the SMEM tile."""
        _l, _t, warp, _lo, _hi, value_dim, row_valid = geo
        dh = dstate.acquire()
        input_h = dstate_in.acquire()
        s_scale = params.s_scale + stage * (self.d_k * 4)
        src = params.dstate_in
        addr = (src.iterator + src.layout((batch, head, value_dim, 0))).toint()
        state = warp_tile(tmem.view("dstate", write=True), warp, self.d_k)
        state_in = warp_tile(tmem.view("dstate_in", write=True), warp, self.d_k // 2, Int32)
        for i in cutlass.range(self.d_k // 16, unroll=1):
            block = cute.make_rmem_tensor((16,), Float32)
            for g in cutlass.range_constexpr(4):
                words = ld_global_v(addr + (i * 16 + g * 4) * 4, Int32, 4)
                for t in cutlass.range_constexpr(4):
                    block[g * 4 + t] = as_f32(words[t]) if seed_true else Float32(0.0)
            words = [fp32_to_fp16(block[2 * p], block[2 * p + 1], dtype=self.io_dtype) for p in range(8)]
            for g in cutlass.range_constexpr(4):
                f = ld_shared_f32(s_scale + 4 * (i * 16 + g * 4), 4)
                for t in cutlass.range_constexpr(2):
                    block[g * 4 + 2 * t], block[g * 4 + 2 * t + 1] = fmul2(
                        block[g * 4 + 2 * t], block[g * 4 + 2 * t + 1], f[2 * t], f[2 * t + 1]
                    )
            store_tmem(cute.local_tile(state, (16, 32), (i, 0)), [block[j] for j in range(16)])
            store_tmem(cute.local_tile(state_in, (8, 32), (i, 0)), words)
        cute.arch.fence_view_async_tmem_store()
        input_h.commit()
        tmem.access("dstate_in", read=True)
        for i in cutlass.range_constexpr(self.d_k // 16):
            words = load_tmem(cute.local_tile(state_in, (8, 32), (i, 0)))
            if row_valid:
                dh.access(write=True)
                for half in cutlass.range_constexpr(2):
                    self.store_dstate_words(params, value_dim, i * 16 + half * 8, words[4 * half :])
        cute.arch.fence_view_async_tmem_load()  # dstate_in's loads complete before any later signal
        dh.commit()
        return dstate, dstate_in

    @cute.jit
    def store_dstate_words(self, params, value_dim, d_base, words):
        """Store eight packed 16-bit dS values in the swizzled tile at ``(value_dim, d_base)``."""
        addr = (d_base // 64) * (self.d_v * 64) + value_dim * 64 + swizzle_xor_128b(value_dim, d_base % 64)
        st_shared_v4(params.s_dstate + 2 * addr, [words[0], words[1], words[2], words[3]])

    @cute.jit
    def cg1_chunk(
        self,
        params,
        raw,
        beta,
        dv,
        dstate,
        dstate_in,
        recurrence,
        tsig,
        geo,
        tmem,
        has_dstate,
        capture,
        chunk,
        start,
        seqlen,
        head,
        write_end,
    ):
        lane, tid, warp, ov_lo, ov_hi, value_dim, row_valid = geo
        io = self.io_dtype
        wide = self.d_v == 128
        value_lanes = None if wide else m64_lanes
        solve_t = Float32 if cutlass.const_expr(self.tf32_solve) else io
        yin = solve_tile(tmem, "yin", warp, solve_t)
        duin = solve_tile(tmem, "duin", warp, solve_t)
        ks_tile, du_tile, dki_tile, u_tile = (tmem_tile(tmem, name, warp, B_T) for name in ("kstate", "du", "dki", "u"))
        state_k, y_in, du_acc, du_in, u_acc, u_smem, dy_acc, dy_smem, nbdy_in, dbeta_m, dstate_acc = recurrence
        chunk_start = chunk * B_T
        valid = seqlen - chunk_start

        # ---- Y = beta (V - K S) ---------------------------------------------------------------
        rh = raw.wait(skip_fence="after", reason=AFTER_FENCE_COVERED)
        stage, phase = rh.index, rh.phase
        s_v = params.s_v + stage * (self.d_v * B_T * 2)
        v_lo = ldmatrix(s_v + 2 * ov_lo, 4, trans=True)
        v_hi = [Int32(0)] * 4
        if cutlass.const_expr(wide):
            v_hi = ldmatrix(s_v + 2 * ov_hi, 4, trans=True)
        rh.release()
        bh = beta.wait()
        s_beta = params.s_beta + bh.index * (B_T * 4)
        betas = []
        for half in cutlass.range_constexpr(2):
            token0 = (half * 4 + (lane & 3)) * 2
            betas += [lds_f32(s_beta + 4 * token0), lds_f32(s_beta + 4 * token0 + 4)]
        diff_lo = cute.make_rmem_tensor((8,), Float32)
        diff_hi = cute.make_rmem_tensor((8,), Float32)
        y_lo = cute.make_rmem_tensor((4,), Int32)
        y_hi = cute.make_rmem_tensor((4,), Int32)
        if chunk >= self.first_state_chunk:
            ks_h = state_k.wait()
            tmem.access("kstate", read=True, lanes=value_lanes)
            ks_lo = load_tmem(lane_half(ks_tile, 0))
            for r in cutlass.range_constexpr(4):
                y_lo[r], diff_lo[2 * r], diff_lo[2 * r + 1] = _beta_residual(
                    v_lo[r], betas[2 * (r // 2)], betas[2 * (r // 2) + 1], ks_lo[2 * r],
                    ks_lo[2 * r + 1], io,
                )  # fmt: skip
            if cutlass.const_expr(wide):
                ks_hi = load_tmem(lane_half(ks_tile, 1))
                for r in cutlass.range_constexpr(4):
                    y_hi[r], diff_hi[2 * r], diff_hi[2 * r + 1] = _beta_residual(
                        v_hi[r], betas[2 * (r // 2)], betas[2 * (r // 2) + 1], ks_hi[2 * r],
                        ks_hi[2 * r + 1], io,
                    )  # fmt: skip
            ks_h.release()
        if chunk < self.first_state_chunk:
            for r in cutlass.range_constexpr(4):
                y_lo[r], diff_lo[2 * r], diff_lo[2 * r + 1] = _beta_residual(
                    v_lo[r], betas[2 * (r // 2)], betas[2 * (r // 2) + 1], None, None, io
                )
                if cutlass.const_expr(wide):
                    y_hi[r], diff_hi[2 * r], diff_hi[2 * r + 1] = _beta_residual(
                        v_hi[r], betas[2 * (r // 2)], betas[2 * (r // 2) + 1], None, None, io
                    )
        y_h = y_in.acquire()
        if cutlass.const_expr(self.tf32_solve):
            s_do = params.s_do + stage * (self.d_v * B_T * 2)
            self.sig_wait("do_full", self.barrier_ptr("do") + stage, phase)
            tmem.access("yin", write=True, lanes=value_lanes)
            tmem.access("duin", write=True, lanes=value_lanes)
            self.stage_solve_inputs(diff_lo, betas, s_do + 2 * ov_lo, lane_half(yin, 0), lane_half(duin, 0))
            if cutlass.const_expr(wide):
                self.stage_solve_inputs(diff_hi, betas, s_do + 2 * ov_hi, lane_half(yin, 1), lane_half(duin, 1))
        else:
            tmem.access("yin", write=True, lanes=value_lanes)
            store_tmem(lane_half(yin, 0), [y_lo[i] for i in range(4)])
            if cutlass.const_expr(wide):
                store_tmem(lane_half(yin, 1), [y_hi[i] for i in range(4)])
        y_h.commit(releases=state_k)

        # ---- Round dU to the solve dtype for the dY product. --------------------------------
        du_acc_h = du_acc.wait()
        tmem.access("du", read=True, lanes=value_lanes)
        du_lo = load_tmem(lane_half(du_tile, 0))
        du_hi = [Float32(0.0)] * 8
        if cutlass.const_expr(wide):
            du_hi = load_tmem(lane_half(du_tile, 1))
        if has_dstate:
            tmem.access("dki", read=True, lanes=value_lanes)
        du_lo = scale_du(du_lo, params.scale, lane_half(dki_tile, 0), has_dstate)
        if cutlass.const_expr(wide):
            du_hi = scale_du(du_hi, params.scale, lane_half(dki_tile, 1), has_dstate)
        du_acc_h.release()
        du_h = du_in.acquire()
        # The Q state term reads scaled dO before dy_acc lets us reuse this tile for dY.
        s_do = params.s_do + stage * (self.d_v * B_T * 2)
        stage_scaled_do(s_do, params.s_dy, ov_lo, params.scale, io)
        if cutlass.const_expr(wide):
            stage_scaled_do(s_do, params.s_dy, ov_hi, params.scale, io)
        cute.arch.fence_view_async_shared()
        tmem.access("duin", write=True, lanes=value_lanes)
        store_solve_operand(lane_half(duin, 0), du_lo, solve_t)
        if cutlass.const_expr(wide):
            store_solve_operand(lane_half(duin, 1), du_hi, solve_t)
        du_h.commit(releases=du_acc)

        # ---- U -> sU ---------------------------------------------------------------------------
        u_h = u_acc.wait()
        u_smem_h = u_smem.acquire()
        tmem.access("u", read=True, lanes=value_lanes)
        u_lo = load_tmem(lane_half(u_tile, 0))
        u_hi = [Float32(0.0)] * 8
        if cutlass.const_expr(wide):
            u_hi = load_tmem(lane_half(u_tile, 1))
        self.stage_u_smem(params, ov_lo, u_lo)
        if cutlass.const_expr(wide):
            self.stage_u_smem(params, ov_hi, u_hi)
        cute.arch.fence_view_async_shared()
        u_h.release()
        u_smem_h.commit(releases=u_acc)

        # ---- dY -> sdY -------------------------------------------------------------------------
        dy_h = dy_acc.wait()
        dy_smem_h = dy_smem.acquire()
        tmem.access("kstate", read=True, lanes=value_lanes)
        dy_lo = load_tmem(lane_half(ks_tile, 0))
        dy_hi = [Float32(0.0)] * 8
        if cutlass.const_expr(wide):
            dy_hi = load_tmem(lane_half(ks_tile, 1))
        stmatrix(
            params.s_dy + 2 * ov_lo,
            [fp32_to_fp16(dy_lo[2 * r], dy_lo[2 * r + 1], dtype=io) for r in range(4)],
            trans=True,
        )
        if cutlass.const_expr(wide):
            stmatrix(
                params.s_dy + 2 * ov_hi,
                [fp32_to_fp16(dy_hi[2 * r], dy_hi[2 * r + 1], dtype=io) for r in range(4)],
                trans=True,
            )
        cute.arch.fence_view_async_shared()
        dy_h.release()
        dy_smem_h.commit(releases=dy_acc)

        # ---- beta dY, -beta dY -> TMEM -------------------------------------------------------
        c0 = lds_f32(s_beta + 4 * ((lane & 3) * 2))
        c1 = lds_f32(s_beta + 4 * ((lane & 3) * 2 + 1))
        c8 = lds_f32(s_beta + 4 * ((lane & 3) * 2 + 8))
        c9 = lds_f32(s_beta + 4 * ((lane & 3) * 2 + 9))
        bh.release(skip_fence="before", reason=BEFORE_FENCE_COVERED)
        bdy_lo = cute.make_rmem_tensor((8,), Float32)
        bdy_hi = cute.make_rmem_tensor((8,), Float32)
        for e2 in cutlass.range_constexpr(4):
            e = 2 * e2
            b_lo = c8 if cutlass.const_expr(e >= 4) else c0
            b_hi = c9 if cutlass.const_expr(e >= 4) else c1
            bdy_lo[e], bdy_lo[e + 1] = fmul2(dy_lo[e], dy_lo[e + 1], b_lo, b_hi)
            if cutlass.const_expr(wide):
                bdy_hi[e], bdy_hi[e + 1] = fmul2(dy_hi[e], dy_hi[e + 1], b_lo, b_hi)
        # After the solve, -beta dY always uses the first eight columns as packed IO pairs,
        # even when Y occupied sixteen TF32 columns.
        nbdy = tmem_tile(tmem, "yin", warp, B_T // 2, Int32)
        nbdy_h = nbdy_in.acquire()
        tmem.access("yin", write=True, lanes=value_lanes, cols=range(B_T // 2))
        store_operand(lane_half(nbdy, 0), [-bdy_lo[r] for r in range(8)], io)
        if cutlass.const_expr(wide):
            store_operand(lane_half(nbdy, 1), [-bdy_hi[r] for r in range(8)], io)
        nbdy_h.commit()

        # ---- dbeta v-term: sum_v dY (V - K S) --------------------------------------------------
        token4 = cute.make_rmem_tensor((4,), Float32)
        for s in cutlass.range_constexpr(4):
            token4[s] = Float32(0.0)
        for j in cutlass.range_constexpr(4):
            slot = 2 * (j // 2)
            lo, hi = ffma2(
                dy_lo[2 * j], dy_lo[2 * j + 1], diff_lo[2 * j], diff_lo[2 * j + 1],
                token4[slot], token4[slot + 1],
            )  # fmt: skip
            if cutlass.const_expr(wide):
                lo, hi = ffma2(dy_hi[2 * j], dy_hi[2 * j + 1], diff_hi[2 * j], diff_hi[2 * j + 1], lo, hi)
            token4[slot] = lo
            token4[slot + 1] = hi

        # ---- dV = beta dY -> staging ---------------------------------------------------------------
        vh = dv.acquire(skip_fence="after", reason=AFTER_FENCE_COVERED)
        s_dv = params.s_dv + vh.index * (B_T * self.d_v * 2)
        stmatrix(
            s_dv + 2 * ov_lo,
            [fp32_to_fp16(bdy_lo[2 * r], bdy_lo[2 * r + 1], dtype=io) for r in range(4)],
            trans=True,
        )
        if cutlass.const_expr(wide):
            stmatrix(
                s_dv + 2 * ov_hi,
                [fp32_to_fp16(bdy_hi[2 * r], bdy_hi[2 * r + 1], dtype=io) for r in range(4)],
                trans=True,
            )
        vh.commit(skip_fence="before", reason=BEFORE_FENCE_COVERED)

        # ---- dbeta = v-term + M-term ----------------------------------------------------------------
        self.cg1_sync.sync(aligned=True, skip_fence="both", reason=BOTH_FENCES_COVERED)
        dbeta_h = dbeta_m.wait(skip_fence="after", reason=AFTER_FENCE_COVERED)
        for off in cutlass.range_constexpr(3):
            for s in cutlass.range_constexpr(4):
                token4[s] = token4[s] + shfl_bfly(token4[s], 4 << off)
        if lane < 4:
            for s in cutlass.range_constexpr(4):
                sts_f32(
                    params.s_red + 4 * (warp * B_T + (lane & 3) * 2 + (s % 2) + 8 * (s // 2)),
                    token4[s],
                )
        self.cg1_sync.sync(aligned=True, skip_fence="both", reason=BOTH_FENCES_COVERED)
        if tid < B_T:
            acc = Float32(0.0)
            for w in cutlass.range_constexpr(4):
                acc = acc + lds_f32(params.s_red + 4 * (w * B_T + tid))
            db = acc + lds_f32(params.s_betam + 4 * tid)
            if tid < valid and chunk < write_end:
                params.dbeta[start + chunk_start + tid, head] = db.to(params.dbeta.element_type)
        self.cg1_sync.sync(aligned=True, skip_fence="both", reason=BOTH_FENCES_COVERED)
        dbeta_h.release()

        # ---- dS for the next chunk: 2^g_last(next) dS; the 16-bit operand and tile hold dS ----
        # Fenced only for the dS store after the last chunk (``store_dstate0``) without the
        # scale wait of a capture.
        skip = None if self.use_dstate0 else "after"
        acc_h = dstate_acc.wait(skip_fence=skip, reason=AFTER_FENCE_COVERED)
        if capture:
            dsh = dstate.acquire(skip_fence="after", reason=AFTER_FENCE_COVERED)
            input_h = dstate_in.acquire()
            self.sig_wait("scale", tsig + SCALE + raw.index, raw.phase())
            s_scale = params.s_scale + raw.index * (self.d_k * 4)
            state = warp_tile(tmem.view("dstate", read=True, write=True), warp, self.d_k)
            state_in = warp_tile(tmem.view("dstate_in", write=True), warp, self.d_k // 2, Int32)
            for i in cutlass.range(self.d_k // 32, unroll=1):
                frag = cute.local_tile(state, (32, 32), (i, 0))
                vec = load_tmem(frag)
                scaled = cute.make_rmem_tensor((32,), Float32)
                for g in cutlass.range_constexpr(8):
                    f = ld_shared_f32(s_scale + 4 * (i * 32 + g * 4), 4)
                    for t in cutlass.range_constexpr(2):
                        k = g * 4 + 2 * t
                        scaled[k], scaled[k + 1] = fmul2(vec[k], vec[k + 1], f[2 * t], f[2 * t + 1])
                words = store_operand(cute.local_tile(state_in, (16, 32), (i, 0)), vec, io)
                store_tmem(frag, [scaled[j] for j in range(32)])
                if row_valid:
                    dsh.access(write=True)
                    for q in cutlass.range_constexpr(4):
                        self.store_dstate_words(params, value_dim, i * 32 + q * 8, words[4 * q :])
            cute.arch.fence_view_async_tmem_store()
            input_h.commit()
            dsh.commit()
        acc_h.release()
        recurrence = (state_k, y_in, du_acc, du_in, u_acc, u_smem, dy_acc, dy_smem, nbdy_in, dbeta_m, dstate_acc)
        return raw, beta, dv, dstate, dstate_in, recurrence

    @cute.jit
    def stage_u_smem(self, params, offset, frag):
        io = self.io_dtype
        hi = [fp32_to_fp16(frag[2 * r], frag[2 * r + 1], dtype=io) for r in range(4)]
        stmatrix(params.s_u + 2 * offset, hi, trans=True)
        if cutlass.const_expr(self.tf32_solve):
            # Keep BF16 U for dK_restore. A second BF16 tile holds TF32(U) minus BF16(U)
            # so the score gradients can accumulate both parts of the forward operand.
            lo = []
            for i in cutlass.range_constexpr(4):
                a, b = f16x2_to_f32(hi[i], dtype=io)
                u0 = as_f32(tf32_round(frag[2 * i]) & Int32(-8192))
                u1 = as_f32(tf32_round(frag[2 * i + 1]) & Int32(-8192))
                lo.append(fp32_to_fp16(u0 - a, u1 - b, dtype=io))
            stmatrix(params.s_u_lo + 2 * offset, lo, trans=True)

    @cute.jit
    def stage_solve_inputs(self, diff, betas, s_do, yin, duin):
        """Round Y and dO, one 16-row half of the warp's value rows, to TF32 solve operands."""
        y = []
        do = []
        packed_do = ldmatrix(s_do, 4, trans=True)
        for i in cutlass.range_constexpr(4):
            j = 2 * (i // 2)
            y += list(fmul2(diff[2 * i], diff[2 * i + 1], betas[j], betas[j + 1]))
            do += list(f16x2_to_f32(packed_do[i], dtype=self.io_dtype))
        store_solve_operand(yin, y, Float32)
        store_solve_operand(duin, do, Float32)

    @cute.jit
    def store_dstate0(self, params, geo, tmem, tile, batch, head, n_chunks):
        """The item's dS -> ``dstate0[dstate_dst, head]``; an item with no chunks passes
        ``dstate_in`` (or zeros) through."""
        _l, _t, warp, _lo, _hi, value_dim, row_valid = geo
        out = params.dstate0
        dst = params.work_items[tile, DSTATE_DST]
        if n_chunks > 0:
            if dst >= 0:
                addr = (out.iterator + out.layout((dst, head, value_dim, 0))).toint()
                state = warp_tile(tmem.view("dstate", read=True), warp, self.d_k)
                # Keep one 32-column load live alongside the persistent ring phases. With
                # d_k=128, d_v=64 and dstate0, unrolling all four raised the SM100a stack
                # from 0 to 24 bytes/thread (BF16, 16-bit solve, CuTeDSL 4.8.1).
                for i in cutlass.range(self.d_k // 32, unroll=1):
                    vec = load_tmem(cute.local_tile(state, (32, 32), (i, 0)))
                    if row_valid:
                        for g in cutlass.range_constexpr(8):
                            st_global_v(
                                addr + (i * 32 + g * 4) * 4,
                                [as_i32(vec[g * 4 + t]) for t in range(4)],
                                Int32,
                            )
                # Before dstate0 lets the MMA rewrite dS, or teardown frees TMEM.
                cute.arch.fence_view_async_tmem_load()
        else:
            if row_valid and dst >= 0:
                for kd in cutlass.range(self.d_k, unroll=1):  # cold: empty items
                    if cutlass.const_expr(self.use_dstate_in):
                        out[dst, head, value_dim, kd] = params.dstate_in[batch, head, value_dim, kd]
                    else:
                        out[dst, head, value_dim, kd] = Float32(0.0)

    # ---- compute group 2 (warps 8-11): dQ / dK / dGate assembly -----------------------------

    @role(warps=range(8, 12), regs=144)
    @cute.jit
    def cg2(
        self,
        params: KdaBpropParams,
        *,
        raw: Consumer,
        qk_raw: Consumer,
        state_in: Consumer,
        dstate: Consumer,
        dqk: Consumer,
        da_diag: Consumer,
        dq: Producer,
        dk: Producer,
        dgate: Producer,
        sched: Consumer,
        work: WorkCursor,
        tsig: Barriers,
        tmem: Tmem,
        me: Local,
    ):
        lane, warp = me.lane, me.warp
        n_dkr = Int32(0)  # completed dK restore waits (chunks with a dS)
        base = Int32(0)
        while work.valid:
            unit, _, _ = work.item
            total = params.work_count[0]
            tile = Int32(unit)
            while tile < total:
                _b, _h, _s, _len, write_start, _we, compute_end = self.item(params, tile)
                n_chunks = compute_end - write_start
                for rev in cutlass.range(n_chunks, unroll=1):
                    if cutlass.const_expr(self.d_k == 64):
                        raw, qk_raw, state_in, dstate, dqk, da_diag, dq, dk, dgate, n_dkr = (
                            self.cg2_chunk_split(
                                params, raw, qk_raw, state_in, dstate, dqk, da_diag, dq, dk,
                                dgate, tsig, tmem, lane, warp, base + rev, n_dkr,
                                rev, compute_end - 1 - rev,
                            )
                        )  # fmt: skip
                    else:
                        raw, qk_raw, state_in, dstate, dqk, da_diag, dq, dk, dgate, n_dkr = (
                            self.cg2_chunk(
                                params, raw, qk_raw, state_in, dstate, dqk, da_diag, dq, dk,
                                dgate, tsig, tmem, lane, warp, base + rev, n_dkr,
                                rev, compute_end - 1 - rev,
                            )
                        )  # fmt: skip
                base += n_chunks
                sched, tile = next_tile(sched)
            work.advance()
        return raw, qk_raw, state_in, dstate, dqk, da_diag, dq, dk, dgate, sched, work

    @cute.jit
    def cg2_chunk(
        self,
        params,
        raw,
        qk_raw,
        state_in,
        dstate,
        dqk,
        da_diag,
        dq,
        dk,
        dgate,
        tsig,
        tmem,
        lane,
        warp,
        n,
        n_dkr,
        rev,
        chunk,
    ):
        """One chunk with one key channel per thread (d_k = 128)."""
        io = self.io_dtype
        d_v = self.d_v
        scale = params.scale
        has_dstate = self.has_dstate(rev)
        channel = warp * 32 + lane
        f32_seg = channel >> 5
        f32_dim = channel - f32_seg * 32
        f16_seg = channel >> 6
        f16_dim = channel - f16_seg * 64
        stage = n & 1
        # The exchange is complete.
        self.sig_wait("kdi", tsig + KDI + stage, (n >> 1) & 1, fence=False)

        # ---- per-channel 2^g of every token ---------------------------------------------------
        rh = raw.wait(skip_fence="after", reason=AFTER_FENCE_COVERED)
        s_ex = params.s_g + rh.index * (self.d_k * B_T * 4)
        eg = cute.make_rmem_tensor((B_T,), Float32)
        for t in cutlass.range_constexpr(B_T):
            eg[t] = lds_f32(s_ex + segment_gate_offset(t, channel, f32_seg))
        rh.release()
        qh = qk_raw.wait(skip_fence="after", reason=AFTER_FENCE_COVERED)

        # ---- dGate last: sum_v dS[v, c] S[c, v] ------------------------------------------------
        dgate_last = Float32(0.0)
        sih = state_in.wait(skip_fence="after", reason=AFTER_FENCE_COVERED)
        if has_dstate:
            dsh = dstate.wait()
            operand = self.operand_stage(tmem, "state_in", warp, sih.index)
            for trip in cutlass.range(d_v // 32, unroll=1):
                svec = load_tmem(cute.local_tile(operand, (16, 32), (trip, 0)))
                hacc = cute.make_rmem_tensor((8,), Float32)
                for i in cutlass.range_constexpr(8):
                    hacc[i] = opaque_f32_zero()
                dsh.access(read=True)
                for j in cutlass.range_constexpr(16):
                    v0 = trip * 32 + 2 * j
                    s0 = _half(svec[j], 0, io)
                    s1 = _half(svec[j], 1, io)
                    a0 = f16_seg * (d_v * 64) + v0 * 64 + swizzle_xor_128b(2 * j, f16_dim)
                    a1 = f16_seg * (d_v * 64) + (v0 + 1) * 64 + swizzle_xor_128b(2 * j + 1, f16_dim)
                    h0 = _lds_wide(params.s_dstate + 2 * a0, io)
                    h1 = _lds_wide(params.s_dstate + 2 * a1, io)
                    hacc[(2 * j) % 8] = hacc[(2 * j) % 8] + h0 * s0
                    hacc[(2 * j + 1) % 8] = hacc[(2 * j + 1) % 8] + h1 * s1
                pa0, pb0 = fadd2(hacc[0], hacc[2], hacc[4], hacc[6])
                pa1, pb1 = fadd2(hacc[1], hacc[3], hacc[5], hacc[7])
                part_a, part_b = fadd2(pa0, pb0, pa1, pb1)
                dgate_last = dgate_last + (part_a + part_b)
            dgate_last = _mul_rn(dgate_last, eg[B_T - 1])  # the tile holds dS itself
            with unchecked("tmem-drain", reason=DSTATE_RELEASE_HANDS_NO_STATE_IN):
                dsh.release()
        sih.release(skip_fence="before", reason=BEFORE_FENCE_COVERED)

        dq_n = cute.make_rmem_tensor((B_T,), Float32)
        dk_n = cute.make_rmem_tensor((B_T,), Float32)
        dg = cute.make_rmem_tensor((B_T,), Float32)
        last_acc = cute.make_rmem_tensor((4,), Float32)
        for i in cutlass.range_constexpr(4):
            last_acc[i] = opaque_f32_zero()
        for t in cutlass.range_constexpr(B_T):
            dk_n[t] = Float32(0.0)

        # ---- dK restore part: 2^(g_last - g) (dS U^T), dGate last K-dot --------------------------
        if has_dstate:
            self.sig_wait("dkr", tsig + DKR, n_dkr & 1)
            n_dkr += 1
            dkr = self.load_gradient(tmem, "dkr", warp)
            kr = self.load_qk(tmem, "kraw", warp, qh.index)
            for t in cutlass.range_constexpr(B_T):
                inv = eg[B_T - 1] * cute.math.rcp(eg[t], approx=True, ftz=self.fastmath)
                dk_hat = inv * dkr[t]
                dk_n[t] = dk_hat
                k_v = _half(kr[t // 2], t % 2, io)
                last_acc[t % 4] = last_acc[t % 4] + k_v * dk_hat

        # ---- dQ: combine the state and score contributions before applying 2^g ---------------------
        self.sig_wait("dq", tsig + DQ, n & 1)  # dQ, dK inv and dK restore are early dqk publications
        dqv = self.load_gradient(tmem, "dq", warp)
        if cutlass.const_expr(self.scaled_da):
            dqa = self.load_gradient(tmem, "du", warp)
            for t in cutlass.range_constexpr(B_T):
                state = dqv[t] if chunk >= self.first_state_chunk else Float32(0.0)
                dq_n[t] = eg[t] * _fma_rn(state, scale, dqa[t])
        else:
            for t2 in cutlass.range_constexpr(B_T // 2):
                t = 2 * t2
                lo, hi = fmul2(eg[t], eg[t + 1], scale, scale)
                dq_n[t], dq_n[t + 1] = fmul2(lo, hi, dqv[t], dqv[t + 1])

        # ---- dK inv part: 2^-g (dA - dM) term ---------------------------------------------------
        self.sig_wait("dki", tsig + DKI, n & 1)
        dki = self.load_gradient(tmem, "dki", warp)
        for t in cutlass.range_constexpr(B_T):
            dk_n[t] = dk_n[t] + dki[t] * cute.math.rcp(eg[t], approx=True, ftz=self.fastmath)

        # ---- dK decay part: -2^g term ---------------------------------------------------------------
        dqh = dqk.wait()
        dkd = self.load_gradient(tmem, "dkd", warp)
        for t in cutlass.range_constexpr(B_T):
            dg[t] = _mul_rn(-eg[t], dkd[t])
            dk_n[t] = _add_rn(dk_n[t], dg[t])
        dqh.release()  # tcgen05.wait::ld, then the parts may be overwritten

        # ---- dA diagonal ---------------------------------------------------------------------------
        ddh = da_diag.wait()
        diag = cute.make_rmem_tensor((B_T,), Float32)
        for t in cutlass.range_constexpr(B_T):
            diag[t] = lds_f32(params.s_diag + 4 * (ddh.index * B_T + t)) * scale
        ddh.release(skip_fence="before", reason=BEFORE_FENCE_COVERED)

        # ---- dGate finalize --------------------------------------------------------------------------
        qf = self.load_qk(tmem, "qraw", warp, qh.index)
        kf = self.load_qk(tmem, "kraw", warp, qh.index)
        for t in cutlass.range_constexpr(B_T):
            q_v = _half(qf[t // 2], t % 2, io)
            k_v = _half(kf[t // 2], t % 2, io)
            dq_n[t] = dq_n[t] + diag[t] * k_v
            dk_n[t] = dk_n[t] + diag[t] * q_v
            dg[t] = _dgate_term(q_v, k_v, dq_n[t], dk_n[t], dg[t], False)
        dg[B_T - 1] = dg[B_T - 1] + ((last_acc[0] + last_acc[1]) + (last_acc[2] + last_acc[3]))
        qh.release()

        # ---- stage dQ / dK ---------------------------------------------------------------------------
        qsh = dq.acquire(skip_fence="after", reason=AFTER_FENCE_COVERED)
        ksh = dk.acquire(skip_fence="after", reason=AFTER_FENCE_COVERED)
        for t in cutlass.range_constexpr(B_T):
            out = 2 * (f16_seg * (B_T * 64) + t * 64 + swizzle_xor_128b(t, f16_dim))
            _sts_16(params.s_dq + out, dq_n[t], io)
            _sts_16(params.s_dk + out, dk_n[t], io)
        qsh.commit(skip_fence="before", reason=BEFORE_FENCE_COVERED)
        ksh.commit(skip_fence="before", reason=BEFORE_FENCE_COVERED)

        # ---- dGate: last-chunk state term, reverse cumsum, staging -------------------------------
        if has_dstate:  # noqa: SIM102 (upstream nests the dynamic tests)
            if chunk >= self.first_state_chunk:
                dg[B_T - 1] = dg[B_T - 1] + dgate_last
        suffix = Float32(0.0)
        for rt in cutlass.range_constexpr(B_T):
            t = B_T - 1 - rt
            suffix = suffix + dg[t]
            dg[t] = suffix
        gh = dgate.acquire(skip_fence="after", reason=AFTER_FENCE_COVERED)
        for t in cutlass.range_constexpr(B_T):
            if cutlass.const_expr(self.gate == "fp32"):
                sts_f32(
                    params.s_dg + 4 * (f32_seg * (B_T * 32) + t * 32 + swizzle_xor_128b(t, f32_dim, 4)),
                    dg[t],
                )
            else:
                _sts_16(
                    params.s_dg + 2 * (f16_seg * (B_T * 64) + t * 64 + swizzle_xor_128b(t, f16_dim)),
                    dg[t],
                    self.gate_dtype,
                )
        gh.commit(skip_fence="before", reason=BEFORE_FENCE_COVERED)
        return raw, qk_raw, state_in, dstate, dqk, da_diag, dq, dk, dgate, n_dkr

    @cute.jit
    def cg2_chunk_split(
        self,
        params,
        raw,
        qk_raw,
        state_in,
        dstate,
        dqk,
        da_diag,
        dq,
        dk,
        dgate,
        tsig,
        tmem,
        lane,
        warp,
        n,
        n_dkr,
        rev,
        chunk,
    ):
        """One chunk with two key channels per lane quad (d_k = 64): values ``k = rep * 4 + cs * 2
        + n`` of a lane are channel ``cs`` of the lane's pair, token ``quad * 2 + rep * 8 + n``
        (the 16x256b TMEM fragment)."""
        io = self.io_dtype
        d_v = self.d_v
        scale = params.scale
        has_dstate = self.has_dstate(rev)
        quad = lane & 3
        quad_base = lane - quad
        ch_lo = warp * 16 + (lane >> 2)
        channels = (ch_lo, ch_lo + 8)
        stage = n & 1
        # The exchange is complete.
        self.sig_wait("kdi", tsig + KDI + stage, (n >> 1) & 1, fence=False)

        rh = raw.wait(skip_fence="after", reason=AFTER_FENCE_COVERED)
        s_ex = params.s_g + rh.index * (self.d_k * B_T * 4)
        eg = cute.make_rmem_tensor((8,), Float32)
        for cs in cutlass.range_constexpr(2):
            channel = channels[cs]
            segment = channel >> 5
            for rep in cutlass.range_constexpr(2):
                for m in cutlass.range_constexpr(2):
                    token = quad * 2 + (rep * 8 + m)
                    eg[rep * 4 + cs * 2 + m] = lds_f32(s_ex + segment_gate_offset(token, channel, segment))
        rh.release()
        # Last-token decay per channel (token 15: quad 3, rep 1, m 1).
        exp_last = [shfl_idx(eg[4 + cs * 2 + 1], quad_base + 3) for cs in range(2)]
        qh = qk_raw.wait(skip_fence="after", reason=AFTER_FENCE_COVERED)

        # ---- dGate last: sum_v dS[v, c] S[c, v] ------------------------------------------------
        last_frag = cute.make_rmem_tensor((2,), Float32)
        for cs in cutlass.range_constexpr(2):
            last_frag[cs] = Float32(0.0)
        sih = state_in.wait(skip_fence="after", reason=AFTER_FENCE_COVERED)
        if has_dstate:
            dsh = dstate.wait()
            operand = self.operand_stage(tmem, "state_in", warp, sih.index, rows=64)
            svec = load_accumulator_words(operand)
            hacc = cute.make_rmem_tensor((8,), Float32)
            for i in cutlass.range_constexpr(8):
                hacc[i] = opaque_f32_zero()
            dsh.access(read=True)
            for cs in cutlass.range_constexpr(2):
                for rep in cutlass.range_constexpr(d_v // 16):
                    for m in cutlass.range_constexpr(2):
                        word_col = quad * 2 + (rep * 8 + m)
                        v0 = word_col * 2
                        word = svec[rep * 4 + cs * 2 + m]
                        h0 = _lds_wide(
                            params.s_dstate + 2 * (v0 * 64 + swizzle_xor_128b(v0, channels[cs])),
                            io,
                        )
                        h1 = _lds_wide(
                            params.s_dstate + 2 * ((v0 + 1) * 64 + swizzle_xor_128b(v0 + 1, channels[cs])),
                            io,
                        )
                        b = cs * 4 + (rep % 2) * 2 + m
                        hacc[b] = hacc[b] + h0 * _half(word, 0, io)
                        hacc[b] = hacc[b] + h1 * _half(word, 1, io)
            for cs in cutlass.range_constexpr(2):
                part = (hacc[cs * 4 + 0] + hacc[cs * 4 + 1]) + (hacc[cs * 4 + 2] + hacc[cs * 4 + 3])
                part = part + shfl_bfly(part, 1)
                part = part + shfl_bfly(part, 2)
                part = _mul_rn(part, exp_last[cs])  # the tile holds dS itself
                last_frag[cs] = part
            with unchecked("tmem-drain", reason=DSTATE_RELEASE_HANDS_NO_STATE_IN):
                dsh.release()
        sih.release(skip_fence="before", reason=BEFORE_FENCE_COVERED)

        dq_f = cute.make_rmem_tensor((8,), Float32)
        dk_f = cute.make_rmem_tensor((8,), Float32)
        dg = cute.make_rmem_tensor((8,), Float32)
        kdot = cute.make_rmem_tensor((4,), Float32)
        for i in cutlass.range_constexpr(4):
            kdot[i] = opaque_f32_zero()
        for i in cutlass.range_constexpr(8):
            dk_f[i] = Float32(0.0)

        # ---- dK restore part, dGate last K-dot ------------------------------------------------------
        if has_dstate:
            self.sig_wait("dkr", tsig + DKR, n_dkr & 1)
            n_dkr += 1
            dkr = self.load_gradient(tmem, "dkr", warp)
            kr = self.load_qk(tmem, "kraw", warp, qh.index)
            for cs in cutlass.range_constexpr(2):
                for rep in cutlass.range_constexpr(2):
                    src = quad_base + (quad >> 1) + rep * 2
                    w0 = shfl_idx(kr[cs * 2], src)
                    w1 = shfl_idx(kr[cs * 2 + 1], src)
                    k_word = w1 if (quad & 1) == 1 else w0
                    for m in cutlass.range_constexpr(2):
                        k = rep * 4 + cs * 2 + m
                        inv = exp_last[cs] * cute.math.rcp(eg[k], approx=True, ftz=self.fastmath)
                        dk_hat = inv * dkr[k]
                        dk_f[k] = dk_hat
                        kdot[cs * 2 + m] = kdot[cs * 2 + m] + _half(k_word, m, io) * dk_hat

        # ---- dQ, dK inv part, dK decay part -------------------------------------------------------
        self.sig_wait("dq", tsig + DQ, n & 1)
        dqv = self.load_gradient(tmem, "dq", warp)
        if cutlass.const_expr(self.scaled_da):
            dqa = self.load_gradient(tmem, "du", warp)
            for k in cutlass.range_constexpr(8):
                state = dqv[k] if chunk >= self.first_state_chunk else Float32(0.0)
                dq_f[k] = eg[k] * _fma_rn(state, scale, dqa[k])
        else:
            for k2 in cutlass.range_constexpr(4):
                k = 2 * k2
                lo, hi = fmul2(eg[k], eg[k + 1], scale, scale)
                dq_f[k], dq_f[k + 1] = fmul2(lo, hi, dqv[k], dqv[k + 1])
        self.sig_wait("dki", tsig + DKI, n & 1)
        dki = self.load_gradient(tmem, "dki", warp)
        for k in cutlass.range_constexpr(8):
            dk_f[k] = dk_f[k] + dki[k] * cute.math.rcp(eg[k], approx=True, ftz=self.fastmath)
        dqh = dqk.wait()
        dkd = self.load_gradient(tmem, "dkd", warp)
        for k in cutlass.range_constexpr(8):
            dg[k] = _mul_rn(-eg[k], dkd[k])
            dk_f[k] = _add_rn(dk_f[k], dg[k])
        dqh.release()

        # ---- dA diagonal --------------------------------------------------------------------------
        ddh = da_diag.wait()
        diag = cute.make_rmem_tensor((4,), Float32)
        for rep in cutlass.range_constexpr(2):
            for m in cutlass.range_constexpr(2):
                token = quad * 2 + (rep * 8 + m)
                diag[rep * 2 + m] = lds_f32(params.s_diag + 4 * (ddh.index * B_T + token)) * scale
        ddh.release(skip_fence="before", reason=BEFORE_FENCE_COVERED)

        # ---- dGate finalize --------------------------------------------------------------------------
        qf = self.load_qk(tmem, "qraw", warp, qh.index)
        kf = self.load_qk(tmem, "kraw", warp, qh.index)
        for cs in cutlass.range_constexpr(2):
            for rep in cutlass.range_constexpr(2):
                src = quad_base + (quad >> 1) + rep * 2
                q0 = shfl_idx(qf[cs * 2], src)
                q1 = shfl_idx(qf[cs * 2 + 1], src)
                k0 = shfl_idx(kf[cs * 2], src)
                k1 = shfl_idx(kf[cs * 2 + 1], src)
                q_word = q1 if (quad & 1) == 1 else q0
                k_word = k1 if (quad & 1) == 1 else k0
                for m in cutlass.range_constexpr(2):
                    k = rep * 4 + cs * 2 + m
                    q_v = _half(q_word, m, io)
                    k_v = _half(k_word, m, io)
                    dq_f[k] = dq_f[k] + diag[rep * 2 + m] * k_v
                    dk_f[k] = dk_f[k] + diag[rep * 2 + m] * q_v
                    dg[k] = _dgate_term(q_v, k_v, dq_f[k], dk_f[k], dg[k], True)
        for cs in cutlass.range_constexpr(2):
            kd = kdot[cs * 2] + kdot[cs * 2 + 1]
            kd = kd + shfl_bfly(kd, 1)
            kd = kd + shfl_bfly(kd, 2)
            if quad == 3:
                dg[4 + cs * 2 + 1] = dg[4 + cs * 2 + 1] + kd
        qh.release()

        # ---- stage dQ / dK ---------------------------------------------------------------------------
        qsh = dq.acquire(skip_fence="after", reason=AFTER_FENCE_COVERED)
        ksh = dk.acquire(skip_fence="after", reason=AFTER_FENCE_COVERED)
        for cs in cutlass.range_constexpr(2):
            for rep in cutlass.range_constexpr(2):
                for m in cutlass.range_constexpr(2):
                    k = rep * 4 + cs * 2 + m
                    token = quad * 2 + (rep * 8 + m)
                    out = 2 * (token * 64 + swizzle_xor_128b(token, channels[cs]))
                    _sts_16(params.s_dq + out, dq_f[k], io)
                    _sts_16(params.s_dk + out, dk_f[k], io)
        qsh.commit(skip_fence="before", reason=BEFORE_FENCE_COVERED)
        ksh.commit(skip_fence="before", reason=BEFORE_FENCE_COVERED)

        # ---- dGate: last-chunk state term, reverse cumsum over the quad, staging -----------------
        if has_dstate:  # noqa: SIM102 (upstream nests the dynamic tests)
            if chunk >= self.first_state_chunk:  # noqa: SIM102
                if quad == 3:
                    for cs in cutlass.range_constexpr(2):
                        dg[4 + cs * 2 + 1] = dg[4 + cs * 2 + 1] + last_frag[cs]
        for cs in cutlass.range_constexpr(2):
            pair_sum = cute.make_rmem_tensor((2,), Float32)
            higher = cute.make_rmem_tensor((2,), Float32)
            block_total = cute.make_rmem_tensor((2,), Float32)
            for rep in cutlass.range_constexpr(2):
                pair_sum[rep] = dg[rep * 4 + cs * 2] + dg[rep * 4 + cs * 2 + 1]
                quad_1 = shfl_idx(pair_sum[rep], quad_base + 1)
                quad_2 = shfl_idx(pair_sum[rep], quad_base + 2)
                quad_3 = shfl_idx(pair_sum[rep], quad_base + 3)
                after = quad_1 if quad < 1 else Float32(0.0)
                after = after + (quad_2 if quad < 2 else Float32(0.0))
                after = after + (quad_3 if quad < 3 else Float32(0.0))
                higher[rep] = after
                total = pair_sum[rep] + shfl_bfly(pair_sum[rep], 1)
                total = total + shfl_bfly(total, 2)
                block_total[rep] = total
            tail = dg[4 + cs * 2 + 1] + higher[1]
            dg[4 + cs * 2 + 1] = tail
            dg[4 + cs * 2] = dg[4 + cs * 2] + tail
            head = dg[cs * 2 + 1] + higher[0]
            dg[cs * 2 + 1] = head + block_total[1]
            dg[cs * 2] = (dg[cs * 2] + head) + block_total[1]
        gh = dgate.acquire(skip_fence="after", reason=AFTER_FENCE_COVERED)
        for cs in cutlass.range_constexpr(2):
            for rep in cutlass.range_constexpr(2):
                for m in cutlass.range_constexpr(2):
                    k = rep * 4 + cs * 2 + m
                    token = quad * 2 + (rep * 8 + m)
                    if cutlass.const_expr(self.gate == "fp32"):
                        seg = channels[cs] >> 5
                        dim = channels[cs] & 31
                        sts_f32(
                            params.s_dg + 4 * (seg * (B_T * 32) + token * 32 + swizzle_xor_128b(token, dim, 4)),
                            dg[k],
                        )
                    else:
                        _sts_16(
                            params.s_dg + 2 * (token * 64 + swizzle_xor_128b(token, channels[cs])),
                            dg[k],
                            self.gate_dtype,
                        )
        gh.commit(skip_fence="before", reason=BEFORE_FENCE_COVERED)
        return raw, qk_raw, state_in, dstate, dqk, da_diag, dq, dk, dgate, n_dkr

    # ---- register MMA (warp 12): KK, T, dM, the dbeta M-term ------------------------------

    @role(warps=12, regs=56)
    @cute.jit
    def regmma(
        self,
        params: KdaBpropParams,
        *,
        beta: Consumer,
        tinv: Producer,
        dm: Producer,
        dbeta_m: Producer,
        dy_smem: Consumer,
        sched: Consumer,
        work: WorkCursor,
        tsig: Barriers,
        me: Local,
    ):
        lane = me.lane
        io = self.io_dtype
        frag = _fragment_geometry(lane)
        row_lo = lane >> 2
        row_hi = row_lo + 8
        strict = _tril_mask(lane, strict=True)
        offs = self.decay_offsets(lane)
        base = Int32(0)
        while work.valid:
            unit, _, _ = work.item
            total = params.work_count[0]
            tile = Int32(unit)
            while tile < total:
                _b, _h, _s, _len, write_start, _we, compute_end = self.item(params, tile)
                n_chunks = compute_end - write_start
                for rev in cutlass.range(n_chunks, unroll=1):
                    n = base + rev
                    stage = n & 1
                    th = tinv.acquire()
                    # ---- KK = K decay K inv^T ------------------------------------------------------
                    self.sig_wait("kdi", tsig + KDI + stage, (n >> 1) & 1, fence=False)
                    op = stage * (self.d_k * B_T * self.decay_t.width // 8)
                    s_kd = params.s_kdecay32 if self.tf32_decay else params.s_kdecay
                    kk = self.decay_dot(s_kd + op, params.s_kinv + op, offs, frag)
                    # ---- L = beta strict(KK), T = (I + L)^-1 ---------------------------------------
                    bh = beta.wait()
                    s_beta = params.s_beta + bh.index * (B_T * 4)
                    beta_lo = lds_f32(s_beta + 4 * row_lo)
                    beta_hi = lds_f32(s_beta + 4 * row_hi)
                    bh.release()
                    l_regs = cute.make_rmem_tensor((8,), Float32)
                    for i in cutlass.range_constexpr(8):
                        b = beta_lo if cutlass.const_expr(i % 4 < 2) else beta_hi
                        lower = kk[i] if (strict >> i) & 1 else Float32(0.0)
                        l_regs[i] = lower * b
                    if cutlass.const_expr(self.tf32_solve):
                        t = invert_solve(l_regs, lane, Float32)
                        store_tf32_k_major(_tf32_tile(params.s_inter + TF32_TILE), t, lane)
                        store_tf32_k_major(_tf32_tile(params.s_inter + 2 * TF32_TILE), t, lane, transpose=True)
                    else:
                        t = invert_unit_lower_16x16_fragments(l_regs, lane, io)
                        inter = params.s_inter + th.index * (self.inter_tiles * TILE)
                        _store_tile(inter + TILE, frag, t, io)
                    th.commit()
                    # ---- dM = dY U^T, beta strict(dM), -beta strict(dM) ----------------------------
                    mh = dm.acquire()
                    with dy_smem.consume():
                        dmv = self.dot_u(params.s_dy, params, frag)
                    dms = cute.make_rmem_tensor((8,), Float32)
                    for i in cutlass.range_constexpr(8):
                        b = beta_lo if cutlass.const_expr(i % 4 < 2) else beta_hi
                        dms[i] = dmv[i] * b if (strict >> i) & 1 else Float32(0.0)
                        if cutlass.const_expr(self.round_dm):
                            dms[i] = dms[i].to(io).to(Float32)
                    if cutlass.const_expr(self.tf32_decay):  # -dM is a negated-B GEMM
                        inter32 = params.s_inter32  # one stage (see ``TF32_INTER_TILES``)
                        self.store_pair_tiles(inter32, DM, DA_ROWS + self.inter32_rows_bytes, dms, lane)
                    else:
                        inter = params.s_inter + mh.index * (self.inter_tiles * TILE)
                        _store_tile(inter + 3 * TILE, frag, dms, io)
                        neg = cute.make_rmem_tensor((8,), Float32)
                        for i in cutlass.range_constexpr(8):
                            neg[i] = -dms[i]
                        _store_tile(inter + 4 * TILE, frag, neg, io)
                    mh.commit()
                    # ---- M-term: -sum strict(dM . KK) per row ----------------------------------------
                    bsum_lo = Float32(0.0)
                    bsum_hi = Float32(0.0)
                    for i in cutlass.range_constexpr(8):
                        e = dmv[i] * kk[i] if (strict >> i) & 1 else Float32(0.0)
                        if cutlass.const_expr(i % 4 < 2):
                            bsum_lo = bsum_lo + e
                        else:
                            bsum_hi = bsum_hi + e
                    bsum_lo = bsum_lo + shfl_bfly(bsum_lo, 1)
                    bsum_lo = bsum_lo + shfl_bfly(bsum_lo, 2)
                    bsum_hi = bsum_hi + shfl_bfly(bsum_hi, 1)
                    bsum_hi = bsum_hi + shfl_bfly(bsum_hi, 2)
                    with dbeta_m.produce():
                        if (lane & 3) == 0:
                            sts_f32(params.s_betam + 4 * row_lo, -bsum_lo)
                            sts_f32(params.s_betam + 4 * row_hi, -bsum_hi)
                        cute.arch.fence_view_async_shared()
                base += n_chunks
                sched, tile = next_tile(sched)
            work.advance()
        return beta, tinv, dm, dbeta_m, dy_smem, sched, work

    # ---- epilogue (warp 15): A, dA, the one-behind dQ / dK / dGate / dV stores -------------

    @role(warps=15, regs=56)
    @cute.jit
    def epilogue(
        self,
        params: KdaBpropParams,
        *,
        decay: Consumer,
        do: Consumer,
        a: Producer,
        da: Producer,
        da_diag: Producer,
        dq: Consumer,
        dk: Consumer,
        dgate: Consumer,
        dv: Consumer,
        u_smem: Consumer,
        sched: Consumer,
        work: WorkCursor,
        me: Local,
    ):
        lane = me.lane
        io = self.io_dtype
        frag = _fragment_geometry(lane)
        incl = _tril_mask(lane, strict=False)
        strict = _tril_mask(lane, strict=True)
        row_lo = lane >> 2
        row_hi = row_lo + 8
        offs = self.decay_offsets(lane)
        while work.valid:
            unit, _, _ = work.item
            total = params.work_count[0]
            tile = Int32(unit)
            while tile < total:
                _b, head, start, seqlen, write_start, write_end, compute_end = self.item(params, tile)
                n_chunks = compute_end - write_start
                stores = (params.dq_store, params.dk_store, params.dg_store, params.dv_store)
                descs = segment_descriptors(stores, start + seqlen, head, n_chunks > 0)
                pend_start = Int32(0)
                pend_writes = cutlass.Boolean(False)
                for rev in cutlass.range(n_chunks, unroll=1):
                    chunk = compute_end - 1 - rev
                    # ---- A = lower(Q decay K inv^T) ------------------------------------------
                    ah = a.acquire()
                    dh = decay.wait()
                    s_qd, s_ki, op = decay_stage_addresses(dh, "Qdecay", dh, self.buffer("Qdecay"), self.buffer("Kinv"))
                    acc = self.decay_dot(s_qd + op, s_ki + op, offs, frag)
                    for i in cutlass.range_constexpr(8):
                        acc[i] = acc[i] if (incl >> i) & 1 else Float32(0.0)
                    if cutlass.const_expr(self.tf32_solve):
                        store_tf32_k_major(_tf32_tile(params.s_inter), acc, lane, transpose=True)
                    else:
                        inter = params.s_inter + ah.index * (self.inter_tiles * TILE)
                        _store_tile(inter, frag, acc, io)
                    ah.commit()
                    dh.release()
                    # ---- dA = lower(dO U^T) ----------------------------------------------------
                    with u_smem.consume():
                        oh = do.wait()
                        s_do = params.s_do + oh.index * (self.d_v * B_T * 2)
                        dav = self.dot_u(s_do, params, frag)
                        oh.release()
                    # ---- dA diagonal -> cg2 ----------------------------------------------------
                    gh = da_diag.acquire()
                    for i in cutlass.range_constexpr(8):
                        r = row_hi if cutlass.const_expr(i % 4 >= 2) else row_lo
                        c = (i // 4) * 8 + 2 * (lane & 3) + (i % 2)
                        if r == c:
                            sts_f32(params.s_diag + 4 * (gh.index * B_T + r), dav[i])
                    gh.commit()
                    for i in cutlass.range_constexpr(8):
                        dav[i] = dav[i] if (strict >> i) & 1 else Float32(0.0)
                    if cutlass.const_expr(self.scaled_da):
                        for i in cutlass.range_constexpr(8):
                            dav[i] = dav[i] * params.scale
                    dah = da.acquire()
                    if cutlass.const_expr(self.tf32_decay):
                        inter32 = params.s_inter32  # one stage (see ``TF32_INTER_TILES``)
                        row_scale = None if self.scaled_da else params.scale
                        self.store_pair_tiles(inter32, DA, DA_ROWS, dav, lane, row_scale)
                    else:
                        inter = params.s_inter + dah.index * (self.inter_tiles * TILE)
                        _store_tile(inter + 2 * TILE, frag, dav, io)
                    dah.commit()
                    if rev > 0:
                        dq, dk, dgate, dv = self.store_chunk(
                            params, dq, dk, dgate, dv, pend_writes, pend_start, start, seqlen,
                            head, descs,
                        )  # fmt: skip
                    pend_start = chunk * B_T
                    pend_writes = chunk < write_end
                if n_chunks > 0:  # the last chunk's stores
                    dq, dk, dgate, dv = self.store_chunk(
                        params, dq, dk, dgate, dv, pend_writes, pend_start, start, seqlen,
                        head, descs,
                    )  # fmt: skip
                sched, tile = next_tile(sched)
            work.advance()
        bulk_wait_group(0)
        return decay, do, a, da, da_diag, dq, dk, dgate, dv, u_smem, sched, work

    @cute.jit
    def store_chunk(self, params, dq, dk, dgate, dv, writes, chunk_start, start, seqlen, head, descs):
        """TMA-store one staged chunk of dQ, dK, dGate and dV through the item's ``descs`` (rows
        past the sequence end are clipped); warm-up chunks release their stages unstored."""
        rows = (start + chunk_start, cutlass.min(seqlen - chunk_start, B_T))
        dq_desc, dk_desc, dg_desc, dv_desc = descs
        qh = dq.wait()
        if writes:
            self._tma_store(params.dq_store, params.s_dq, rows, head, self.d_k, params.box_io, dq_desc)
        kh = dk.wait()
        if writes:
            self._tma_store(params.dk_store, params.s_dk, rows, head, self.d_k, params.box_io, dk_desc)
        gh = dgate.wait()
        if writes:
            self._tma_store(
                params.dg_store,
                params.s_dg,
                rows,
                head,
                self.d_k,
                params.box_g,
                dg_desc,
                dtype=self.gate_dtype,
            )
        vh = dv.wait()
        if writes:
            self._tma_store(
                params.dv_store,
                params.s_dv + vh.index * (B_T * self.d_v * 2),
                rows,
                head,
                self.d_v,
                params.box_io,
                dv_desc,
            )
        bulk_wait_group(3, read=True)
        qh.release()
        bulk_wait_group(2, read=True)
        kh.release()
        bulk_wait_group(1, read=True)
        gh.release()
        bulk_wait_group(0, read=True)
        vh.release()
        return dq, dk, dgate, dv

    @cute.jit
    def _tma_store(
        self,
        store,
        addr,
        rows,
        head,
        dim: cutlass.Constexpr,
        layout,
        desc,
        dtype: cutlass.Constexpr = None,
    ):
        dtype = self.io_dtype if cutlass.const_expr(dtype is None) else dtype
        cols = 128 // (dtype.width // 8)
        ragged_store_boxes(store, boxes_at(dtype, addr, layout, dim // cols), rows, (head,), desc)
        bulk_commit_group()

    # ---- tcgen05 MMA (warp 13) ------------------------------------------------------------

    @role(warps=13, regs=56)
    @cute.jit
    def mma(
        self,
        params: KdaBpropParams,
        *,
        state: Consumer,
        decay: Consumer,
        state_in: Consumer,
        a: Consumer,
        tinv: Consumer,
        da: Consumer,
        dm: Consumer,
        dstate: Consumer,
        dqk: Producer,
        state_k: Producer,
        du_acc: Producer,
        u_acc: Producer,
        dy_acc: Producer,
        dstate_acc: Producer,
        y_in: Consumer,
        du_in: Consumer,
        nbdy_in: Consumer,
        dstate_in: Consumer,
        dstate0: Consumer,
        u_smem: Consumer,
        sched: Consumer,
        work: WorkCursor,
        tsig: Barriers,
        tmem: Tmem,
    ):
        elect = elect_sync()
        d_k, d_v = self.d_k, self.d_v
        t0 = tmem.base.toint()
        col = {
            name: t0 + tmem.cols(name) for name in ("dstate", "dstate_in", "state_in", "kstate", "u", "du", "dq", "dkd")
        }
        for name in ("dki", "dkr", "yin", "duin"):
            col[name] = t0 + tmem.cols(name)
        sw128 = SWIZZLE_128B
        d_state0 = smem_desc(params.s_state, 16, 1024, sw128)
        d_kd0 = smem_desc(params.s_kdecay, 16, 1024, sw128)
        d_kr0 = smem_desc(params.s_krestore, 16, 1024, sw128)
        d_do0 = smem_desc(params.s_do, 16, 1024, sw128)
        d_do_t0 = smem_desc(params.s_do, B_T * 128, 1024, sw128)
        d_do_scaled = smem_desc(params.s_dy, B_T * 128, 1024, sw128)
        d_qd_t0 = smem_desc(params.s_qdecay, B_T * 128, 1024, sw128)
        d_kd_t0 = smem_desc(params.s_kdecay, B_T * 128, 1024, sw128)
        d_ki_t0 = smem_desc(params.s_kinv, B_T * 128, 1024, sw128)
        d_int0 = smem_desc(params.s_inter, 16, 256, SWIZZLE_32B)
        if cutlass.const_expr(self.tf32_solve):
            solve_a = solve_tile_desc(_tf32_tile(params.s_inter))
            solve_t = solve_tile_desc(_tf32_tile(params.s_inter + TF32_TILE))
            solve_tt = solve_tile_desc(_tf32_tile(params.s_inter + 2 * TF32_TILE))
        d_dv0 = smem_desc(params.s_dv, 16, 1024, sw128)
        d_dstate_t0 = smem_desc(params.s_dstate, d_v * 128, 1024, sw128)
        d_u0 = smem_desc(params.s_u, 16, 1024, sw128)
        if cutlass.const_expr(self.tf32_decay):
            # The pairwise GEMMs read the tf32 tiles.
            tf32_a = {
                name: smem_desc(addr, 2048, 512, SWIZZLE_128B_BASE32B)
                for name, addr in (
                    ("qd", params.s_qdecay32),
                    ("kd", params.s_kdecay32),
                    ("ki", params.s_kinv),
                )
            }
            d_int32 = smem_desc(params.s_inter32, 128, 512, SWIZZLE_NONE)
            d_rows32 = d_int32
            if cutlass.const_expr(not self.tf32_solve):
                d_rows32 = smem_desc(params.s_inter32, 2048, 512, SWIZZLE_128B_BASE32B)
        do_seg = (B_T * d_v * 2) >> 4
        op_seg = (B_T * d_k * 2) >> 4
        inter_seg = (self.inter_tiles * TILE) >> 4
        slot = TILE >> 4
        do_full = self.barrier_ptr("do")
        dv_full = self.barrier_ptr("dv")
        while work.valid:
            unit, _, _ = work.item
            total = params.work_count[0]
            tile = Int32(unit)
            while tile < total:
                _b, _h, _s, _len, write_start, _we, compute_end = self.item(params, tile)
                n_chunks = compute_end - write_start
                for rev in cutlass.range(n_chunks, unroll=1):
                    chunk = compute_end - 1 - rev
                    # KDI, dO and dV track the same two-stage chunk walk as decay.
                    stage, sphase = decay.index, decay.phase()
                    has_dstate = self.has_dstate(rev)
                    op_off = stage * op_seg
                    d_do_t = d_do_t0 + stage * do_seg
                    d_qd_t = d_qd_t0 + op_off
                    d_kd_t = d_kd_t0 + op_off
                    d_ki_t = d_ki_t0 + op_off
                    d_int = d_int0 + stage * inter_seg

                    # ---- K S = state(S) @ K decay^T --------------------------------------------
                    self.sig_wait("kdi", tsig + KDI + stage, sphase, fence=False)
                    if chunk >= self.first_state_chunk:
                        sh = state.wait()
                        with state_k.produce():
                            mma_tmem_access(tmem, "kstate", d_v, read=True, write=True)  # later K steps accumulate
                            mma_ss_op(
                                self.g_kstate,
                                desc_opaque(d_state0),
                                d_kd0 + op_off,
                                col["kstate"],
                                False,
                                elect,
                            )
                        sh.release()

                    # ---- dQ inter = state(T) @ dO^T ---------------------------------------------
                    qh = dqk.acquire(skip_fence="after", reason=AFTER_FENCE_COVERED)
                    sih = state_in.wait(skip_fence="after", reason=AFTER_FENCE_COVERED)
                    self.sig_wait("do_full", do_full + stage, sphase)  # dO landed (see ``self.do``)
                    state_col = col["state_in"] + sih.index * (d_v // 2)
                    if chunk >= self.first_state_chunk:
                        self.read_state_operand(tmem)
                        mma_ts_all_op(
                            self.g_state_t,
                            state_col,
                            d_do0 + stage * do_seg,
                            col["dq"],
                            False,
                            elect,
                        )

                    # ---- dU = dS(T) @ K restore + scale dO^T(S) @ A (cg1 sums them) -------------
                    du_acc_h = du_acc.acquire()
                    if has_dstate:
                        input_h = dstate_in.wait()
                        mma_tmem_access(tmem, "dstate_in", d_v, read=True)
                        mma_tmem_access(tmem, "dki", d_v, read=True, write=True)
                        mma_ts_all_op(
                            self.g_kstate,
                            col["dstate_in"],
                            d_kr0 if cutlass.const_expr(self.tf32_solve) else d_kr0 + op_off,
                            col["dki"],
                            False,
                            elect,
                        )
                        input_h.release()
                    if cutlass.const_expr(self.tf32_solve):
                        umma_commit(tsig + KRESTORE_FREE, elect)
                    ah = a.wait()
                    if cutlass.const_expr(self.tf32_solve):
                        y_h = y_in.wait()
                        mma_tmem_access(tmem, "duin", d_v, read=True)
                        mma_tmem_access(tmem, "du", d_v, read=True, write=True)
                        solve_mma(self.g_solve32, col["duin"], solve_a, col["du"], False, elect)
                    else:
                        mma_tmem_access(tmem, "du", d_v, write=True)
                        mma_ss_op(self.g_do_a, d_do_t, d_int, col["du"], False, elect)
                    du_acc_h.commit()
                    ah.release()

                    dh = decay.wait()

                    # ---- U = Y(T) @ T^-1, dY = dU(T) @ T^-T ---------------------------------------
                    if cutlass.const_expr(self.tf32_solve):
                        th = tinv.wait()
                    else:
                        th = tinv.wait(skip_fence="after", reason=AFTER_FENCE_COVERED)
                        y_h = y_in.wait()
                    with u_acc.produce():
                        mma_tmem_access(tmem, "yin", d_v, read=True)
                        mma_tmem_access(tmem, "u", d_v, read=self.tf32_solve, write=True)
                        if cutlass.const_expr(self.tf32_solve):
                            solve_mma(self.g_solve32, col["yin"], solve_t, col["u"], False, elect)
                        else:
                            mma_ts_all_op(self.g_t, col["yin"], d_int + slot, col["u"], False, elect)
                    y_h.release()
                    du_h = du_in.wait()
                    # ---- dS Q-term += scale dO^T(S) @ Q decay -----------------------------------
                    acc_h = dstate_acc.acquire()
                    if has_dstate:
                        mma_tmem_access(tmem, "dstate", d_v, read=True)
                    mma_tmem_access(tmem, "dstate", d_v, write=True)
                    mma_ss_op(self.g_do_qd, d_do_scaled, d_qd_t, col["dstate"], has_dstate, elect)
                    with dy_acc.produce():
                        mma_tmem_access(tmem, "duin", d_v, read=True)
                        mma_tmem_access(tmem, "kstate", d_v, read=self.tf32_solve, write=True)
                        if cutlass.const_expr(self.tf32_solve):
                            solve_mma(self.g_solve32, col["duin"], solve_tt, col["kstate"], False, elect)
                        else:
                            mma_ts_all_op(self.g_t_trans, col["duin"], d_int + slot, col["kstate"], False, elect)
                    du_h.release()
                    th.release()

                    # ---- dK restore part = dS(S) @ U^T ------------------------------------------
                    u_smem_h = u_smem.wait(skip_fence="after", reason=AFTER_FENCE_COVERED)
                    if has_dstate:
                        dsh = dstate.wait()
                        dsh.access(read=True, by="umma")  # A descriptor d_dstate_t0 addresses this single stage.
                        mma_ss_op(
                            self.g_dstate_u,
                            desc_opaque(d_dstate_t0),
                            desc_opaque(d_u0),
                            col["dkr"],
                            False,
                            elect,
                        )
                        umma_commit(tsig + DKR, elect)
                        dsh.release()
                    u_smem_h.release()

                    # ---- dS K-term += -beta dY(T) @ K decay ---------------------------------------
                    with nbdy_in.consume():
                        mma_tmem_access(tmem, "yin", d_v, read=True, cols=range(B_T // 2))
                        mma_tmem_access(tmem, "dstate", d_v, read=True, write=True)
                        mma_ts_all_op(self.g_dy_kd, col["yin"], d_kd_t, col["dstate"], True, elect)
                    acc_h.commit()

                    # ---- dK inv part = Q decay^T(S) @ dA, dQ attn += K inv^T(S) @ dA^T ----------
                    dah = da.wait()
                    if cutlass.const_expr(self.tf32_decay):
                        op32 = stage * ((B_T * d_k * 4) >> 4)
                        self.tf32_gemm(
                            tf32_a["qd"] + op32,
                            d_rows32,
                            DA_ROWS,
                            col["dki"],
                            False,
                            elect,
                            rows=True,
                        )
                        if cutlass.const_expr(self.scaled_da):
                            self.tf32_gemm(tf32_a["ki"] + op32, d_int32, DA, col["du"], False, elect)
                        else:
                            if chunk >= self.first_state_chunk:
                                self.tf32_gemm(tf32_a["ki"] + op32, d_int32, DA, col["dq"], True, elect)
                            if chunk < self.first_state_chunk:
                                self.tf32_gemm(tf32_a["ki"] + op32, d_int32, DA, col["dq"], False, elect)
                    else:
                        # dQ's score term lands in the dU columns, which needs the scaled dA tile.
                        assert self.scaled_da
                        mma_ss_op(self.g_kt_dt, d_qd_t, d_int + 2 * slot, col["dki"], False, elect)
                        mma_ss_op(self.g_kt_d, d_ki_t, d_int + 2 * slot, col["du"], False, elect)
                    umma_commit(tsig + DQ, elect)
                    dah.release()

                    # ---- dK decay part = state(T) @ (beta dY)^T -----------------------------------
                    self.sig_wait("dv_full", dv_full + stage, sphase)  # dV staged (see ``self.dv``)
                    if chunk >= self.first_state_chunk:
                        self.read_state_operand(tmem)
                        # The first K step initializes dkd; subsequent steps accumulate into it.
                        mma_tmem_access(tmem, "dkd", d_k, read=True, write=True)
                        mma_ts_all_op(
                            self.g_state_t,
                            state_col,
                            d_dv0 + stage * do_seg,
                            col["dkd"],
                            False,
                            elect,
                        )
                    sih.release()

                    # ---- dK inv += K decay^T(S) @ -dM, dK decay += K inv^T(S) @ dM^T -----------
                    mh = dm.wait()
                    if cutlass.const_expr(self.tf32_decay):
                        self.tf32_gemm(
                            tf32_a["kd"] + op32,
                            d_rows32,
                            DA_ROWS + self.inter32_rows_bytes,
                            col["dki"],
                            True,
                            elect,
                            rows=True,
                            neg=True,
                        )
                        umma_commit(tsig + DKI, elect)
                        # The second TF32 K step accumulates even without a checkpoint.
                        mma_tmem_access(tmem, "dkd", d_k, read=True, write=True)
                        if chunk >= self.first_state_chunk:
                            self.tf32_gemm(tf32_a["ki"] + op32, d_int32, DM, col["dkd"], True, elect)
                        if chunk < self.first_state_chunk:
                            self.tf32_gemm(tf32_a["ki"] + op32, d_int32, DM, col["dkd"], False, elect)
                    else:
                        mma_ss_op(self.g_kt_dt, d_kd_t, d_int + 4 * slot, col["dki"], True, elect)
                        umma_commit(tsig + DKI, elect)
                        if chunk >= self.first_state_chunk:
                            mma_tmem_access(tmem, "dkd", d_k, read=True, write=True)
                            mma_ss_op(self.g_kt_d, d_ki_t, d_int + 3 * slot, col["dkd"], True, elect)
                        if chunk < self.first_state_chunk:
                            mma_tmem_access(tmem, "dkd", d_k, write=True)
                            mma_ss_op(self.g_kt_d, d_ki_t, d_int + 3 * slot, col["dkd"], False, elect)
                    qh.commit()
                    mh.release()
                    dh.release()
                if n_chunks > 0:  # cg1 stored this item's dS before the next item rewrites it
                    with dstate0.consume(skip_fence="after", reason=AFTER_FENCE_COVERED):
                        pass
                sched, tile = next_tile(sched)
            work.advance()
        return (
            state, decay, state_in, a, tinv, da, dm, dstate, dqk,
            state_k, du_acc, u_acc, dy_acc, dstate_acc,
            y_in, du_in, nbdy_in, dstate_in, dstate0, u_smem, sched, work,
        )  # fmt: skip

    def decay_offsets(self, lane):
        """This lane's ``decay_dot`` fragment offsets (tf32 tiles only), hoisted by the caller."""
        if not self.tf32_decay:
            return None
        return tuple(tf32_fragment_offsets(lane, self.d_k, b_operand=b, umma=True) for b in (False, True))

    @cute.jit
    def decay_dot(self, s_rows, s_kinv, offs, frag):
        """Multiply decayed rows (K for KK, Q for A) by K_inv.T. TF32 decay uses the tcgen05
        layout and precomputed lane offsets; the BF16 decay path uses 16-bit fragments."""
        if cutlass.const_expr(self.tf32_decay):
            acc = cute.make_rmem_tensor((8,), Float32)
            for i in cutlass.range_constexpr(8):
                acc[i] = Float32(0.0)
            mma_decay_16x16(acc, s_rows, s_kinv, 0, *offs, self.d_k, Float32, umma=True)
            return acc
        return _mma_tile(s_rows, s_kinv, frag, self.d_k, self.io_dtype)

    @cute.jit
    def dot_u(self, lhs, params, frag):
        acc = _mma_tile(lhs, params.s_u, frag, self.d_v, self.io_dtype)
        if cutlass.const_expr(self.tf32_solve):
            acc = _mma_tile(lhs, params.s_u_lo, frag, self.d_v, self.io_dtype, acc)
        return acc

    @cute.jit
    def store_pair_tiles(self, base, tile: cutlass.Constexpr, transposed: cutlass.Constexpr, acc, lane, scale=None):
        if cutlass.const_expr(self.tf32_solve):
            store_tf32_k_major(_tf32_tile(base + tile), acc, lane)
            adjoint = acc if cutlass.const_expr(scale is None) else [acc[i] * scale for i in range(8)]
            store_tf32_k_major(_tf32_tile(base + transposed), adjoint, lane, transpose=True)
        else:
            _store_tiles_tf32(base, tile, transposed, acc, lane, scale)

    @cute.jit
    def tf32_gemm(
        self,
        desc_a,
        desc_tiles,
        offset: cutlass.Constexpr[int],
        tmem_d,
        acc,
        issue,
        *,
        rows: cutlass.Constexpr[bool] = False,
        neg: cutlass.Constexpr[bool] = False,
    ):
        """Accumulate decay.T @ B in two K=8 TF32 steps. ``rows`` selects the transposed
        Inter32 tile; it is MN-major for a 16-bit solve and K-major for a TF32 solve."""
        idesc = self.tf32_idesc
        if cutlass.const_expr(rows):
            idesc = self.tf32_idesc_rows_neg if cutlass.const_expr(neg) else self.tf32_idesc_rows
        mma_ss_tf32_op(
            idesc,
            desc_a,
            desc_tiles + (offset >> 4),
            8 * 128,  # 8 MN-major rows
            # 8 rows of 128 bytes, or 8 K-major columns (two 16-byte core-matrix columns)
            8 * 128 if cutlass.const_expr(rows and not self.tf32_solve) else 8 * 32,
            B_T // 8,
            tmem_d,
            acc,
            issue,
        )

    # ---- kernel and entry point ---------------------------------------------------------

    @cute.kernel
    def kernel(
        self,
        q_load,
        k_load,
        v_load,
        g_load,
        do_load,
        dq_store,
        dk_store,
        dv_store,
        dg_store,
        tma_ckpt,
        mCkpt,
        box_io,
        box_g,
        box_ckpt,
        beta,
        dbeta,
        dstate_in,
        dstate0,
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
        params = KdaBpropParams(
            q_load=q_load,
            k_load=k_load,
            v_load=v_load,
            g_load=g_load,
            do_load=do_load,
            dq_store=dq_store,
            dk_store=dk_store,
            dv_store=dv_store,
            dg_store=dg_store,
            tma_ckpt=tma_ckpt,
            mCkpt=mCkpt,
            box_io=box_io,
            box_g=box_g,
            box_ckpt=box_ckpt,
            beta=beta,
            dbeta=dbeta,
            dstate_in=dstate_in,
            dstate0=dstate0,
            work_items=work_items,
            work_count=work_count,
            scheduler=scheduler,
            q_ratio=q_ratio,
            k_ratio=k_ratio,
            v_ratio=v_ratio,
            scale=scale,
            s_state=addr["State"],
            s_dstate=addr["Dstate"],
            s_kdecay=addr["Kdecay"],
            s_kinv=addr["Kinv"],
            s_qdecay=addr["Qdecay"],
            s_scale=addr["Scale"],
            s_inter=addr["Inter"],
            s_do=addr["Do"],
            s_dv=addr["Dv"],
            s_q=addr["Q"],
            s_k=addr["K"],
            s_v=addr["V"],
            s_g=addr["Gate"],
            s_dy=addr["Dy"],
            s_u=addr["U"],
            s_u_lo=addr.get("Ulo", addr["U"]),
            s_dq=addr["Dq"],
            s_dk=addr["Dk"],
            s_dg=addr["Dgate"],
            s_beta=addr["Beta"],
            s_diag=addr["Diag"],
            s_red=addr["Red"],
            s_betam=addr["BetaM"],
            s_kdecay32=addr.get("Kdecay32", addr["Kinv"]),
            s_qdecay32=addr.get("Qdecay32", addr["Kinv"]),
            s_krestore=addr["Krestore"],
            s_inter32=addr.get("Inter32", addr["Kinv"]),
        )
        self.run_roles(params, trace_buffer=trace_buffer)

    @cute.jit
    def launch(
        self,
        q: cute.Tensor,  # (tokens, q heads, d_k)
        k: cute.Tensor,  # (tokens, k heads, d_k)
        v: cute.Tensor,  # (tokens, v heads, d_v)
        do: cute.Tensor,  # (tokens, heads, d_v)
        gate: cute.Tensor,  # (tokens, heads, d_k) natural-log decay
        beta: cute.Tensor,  # (tokens, heads)
        checkpoints: cute.Tensor,  # (rows, heads, d_v, d_k), closed-form rows
        dq: cute.Tensor,  # (tokens, heads, d_k): per output head
        dk: cute.Tensor,
        dv: cute.Tensor,  # (tokens, heads, d_v)
        dgate: cute.Tensor,  # like gate
        dbeta: cute.Tensor,  # like beta
        dstate_in: cute.Tensor | None,  # (rows, heads, d_v, d_k) fp32
        dstate0: cute.Tensor | None,
        work_items: cute.Tensor,  # (rows, WORK_ITEM_FIELDS) int32
        work_count: cute.Tensor,  # (1,) int32 rows to run
        scheduler: cute.Tensor,  # (>= 1,) int32, zero
        tma_slots: cute.Tensor,  # (>= self.tma_slot_rows(heads), 16) int64
        scale: Float32,
        stream: cuda.CUstream,
        trace_buffer: cute.Tensor | None = None,
    ):
        """Launch on ``num_ctas`` CTAs (PDL); callable from another ``@cute.jit`` host such as
        a launch bundle, after the kernels that wrote the checkpoints, ``work_items`` and
        ``work_count`` and zeroed ``scheduler``."""
        io, gdt = self.io_dtype, self.gate_dtype
        d_k, d_v = self.d_k, self.d_v
        heads = Int32(gate.shape[1])
        box_io = swizzled_box(io, B_T, 64)
        box_g = swizzled_box(gdt, B_T, 128 // (gdt.width // 8))
        box_ckpt = swizzled_box(io, d_v, 64)
        g2s = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
        s2g = cpasync.CopyBulkTensorTileS2GOp()
        # clipped at each sequence end, keyed by head
        q_load, k_load, v_load = make_ragged_tmas(g2s, (q, k, v), box_io, tma_slots, heads)
        (g_load,) = make_ragged_tmas(g2s, (gate,), box_g, tma_slots, heads, 3)
        (do_load,) = make_ragged_tmas(g2s, (do,), box_io, tma_slots, heads, 4)
        stores = make_ragged_tmas(s2g, (dq, dk, dv), box_io, tma_slots, heads, 5)
        dq_store, dk_store, dv_store = stores
        (dg_store,) = make_ragged_tmas(s2g, (dgate,), box_g, tma_slots, heads, 8)
        ckpt = cute.make_tensor(checkpoints.iterator, cute.select(checkpoints.layout, mode=[2, 3, 1, 0]))
        tma_ckpt, mCkpt = cpasync.make_tiled_tma_atom(g2s, ckpt, box_ckpt, (d_v, 64))
        layouts = {
            "Ticket": cute.make_layout((1, SCHED_STAGES)),
            "Beta": cute.make_layout((B_T, BETA_STAGES)),
            "Diag": cute.make_layout((B_T, DIAG_STAGES)),
            "Red": cute.make_layout((4 * B_T,)),
            "BetaM": cute.make_layout((B_T,)),
            "State": cute.make_layout((d_k * d_v, 1)),
            "Dstate": cute.make_layout((d_k * d_v, 1)),
            "Kdecay": cute.make_layout((d_k * B_T, DECAY_STAGES)),
            "Kinv": cute.make_layout((d_k * B_T, DECAY_STAGES)),
            "Qdecay": cute.make_layout((d_k * B_T, DECAY_STAGES)),
            "Scale": cute.make_layout((d_k, DECAY_STAGES)),
            "Inter": cute.make_layout((self.inter_tiles * B_T * B_T, INTER_STAGES)),
            "Do": cute.make_layout((d_v * B_T, RAW_STAGES)),
            "Dv": cute.make_layout((d_v * B_T, DV_STAGES)),
            "Q": cute.make_layout((d_k * B_T, RAW_STAGES)),
            "K": cute.make_layout((d_k * B_T, RAW_STAGES)),
            "V": cute.make_layout((d_v * B_T, RAW_STAGES)),
            "Gate": cute.make_layout((d_k * B_T, RAW_STAGES)),
            "Dy": cute.make_layout((d_v * B_T,)),
            "U": cute.make_layout((d_v * B_T,)),
            "Dq": cute.make_layout((d_k * B_T, 1)),
            "Dk": cute.make_layout((d_k * B_T, 1)),
            "Dgate": cute.make_layout((d_k * B_T, 1)),
        }
        layouts["Krestore"] = cute.make_layout((d_k * B_T, DECAY_STAGES))
        if cutlass.const_expr(self.tf32_decay):
            for name in ("Kdecay32", "Qdecay32"):
                layouts[name] = cute.make_layout((d_k * B_T, DECAY_STAGES))
            layouts["Inter32"] = cute.make_layout(((DA_ROWS + 2 * self.inter32_rows_bytes) // 4, 1))
        if cutlass.const_expr(self.tf32_solve):
            layouts["Inter"] = cute.make_layout((3 * TF32_TILE // 2, 1))
            layouts["Krestore"] = cute.make_layout((d_k * B_T, 1))
            layouts["Ulo"] = cute.make_layout((d_v * B_T,))
        bound = self.work.bind((self.num_ctas, 1, 1))
        self.kernel.set_name_prefix(self.get_name())
        self.kernel(
            q_load,
            k_load,
            v_load,
            g_load,
            do_load,
            dq_store,
            dk_store,
            dv_store,
            dg_store,
            tma_ckpt,
            mCkpt,
            box_io,
            box_g,
            box_ckpt,
            beta,
            dbeta,
            dstate_in,
            dstate0,
            work_items,
            work_count,
            scheduler,
            heads // Int32(q.shape[1]),
            heads // Int32(k.shape[1]),
            heads // Int32(v.shape[1]),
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
        do: cute.Tensor,
        gate: cute.Tensor,
        beta: cute.Tensor,
        checkpoints: cute.Tensor,
        dq: cute.Tensor,
        dk: cute.Tensor,
        dv: cute.Tensor,
        dgate: cute.Tensor,
        dbeta: cute.Tensor,
        dstate_in: cute.Tensor | None,
        dstate0: cute.Tensor | None,
        work_items: cute.Tensor,
        work_count: cute.Tensor,
        scheduler: cute.Tensor,
        tma_slots: cute.Tensor,
        scale: Float32,
        trace_buffer: cute.Tensor | None,  # int64 globaltimer profile buffer (tracing only)
        stream: cuda.CUstream,
    ):
        self.launch(
            q,
            k,
            v,
            do,
            gate,
            beta,
            checkpoints,
            dq,
            dk,
            dv,
            dgate,
            dbeta,
            dstate_in,
            dstate0,
            work_items,
            work_count,
            scheduler,
            tma_slots,
            scale,
            stream,
            trace_buffer,
        )


# ---- module helpers -------------------------------------------------------------------------


@cute.jit
def _tf32_tile(addr):
    """One K-major view in the shared Inter and Inter32 workspaces."""
    return smem_box(Float32, addr, tf32_k_major_tile(), align=16)


@cute.jit
def _beta_residual(v_word, beta_lo, beta_hi, ks_lo, ks_hi, dtype: cutlass.Constexpr):
    """``(pack(beta (v - ks)), v - ks)`` for one packed V pair (``ks`` None: no state); the
    subtraction and scaling stay fp32, only the MMA operand is rounded."""
    v_lo, v_hi = value_residual(v_word, ks_lo, ks_hi, dtype)
    y_lo, y_hi = fmul2(beta_lo, beta_hi, v_lo, v_hi)
    return fp32_to_fp16(y_lo, y_hi, dtype=dtype), v_lo, v_hi


@cute.jit
def _fragment_geometry(lane):
    """Per-lane ``ldmatrix`` rows/columns of the m16n16k16 A and B operands and the 16 x 16
    32-byte-swizzled ``stmatrix`` offset of an accumulator tile (the upstream lane decode)."""
    b_row = (lane & 7) + (8 if lane >> 4 else 0)
    b_col = 8 if (lane >> 3) & 1 else 0
    a_row = (lane & 7) + (8 if (lane >> 3) & 1 else 0)
    a_col = 8 if lane >> 4 else 0
    t_row = (lane & 7) + (8 if (lane >> 3) & 1 else 0)
    t_col = 8 if lane >> 4 else 0
    return a_row, a_col, b_row, b_col, t_row * B_T + swz32(t_row, t_col)


@cute.jit
def _acc_rc(lane, i: cutlass.Constexpr[int]):
    """``(row, col)`` of value ``i`` of ``lane`` in a 16 x 16 mma.sync fp32 accumulator fragment."""
    return (lane >> 2) + (8 if i % 4 >= 2 else 0), (i // 4) * 8 + 2 * (lane & 3) + (i % 2)


@cute.jit
def _tril_mask(lane, strict: cutlass.Constexpr[bool]):
    """Bit ``i`` set when accumulator value ``i`` of ``lane`` lies (strictly) below the
    diagonal."""
    mask = Int32(0)
    for i in cutlass.range_constexpr(8):
        r, c = _acc_rc(lane, i)
        if cutlass.const_expr(strict):
            mask = mask | (Int32(1 << i) if r > c else Int32(0))
        else:
            mask = mask | (Int32(1 << i) if r >= c else Int32(0))
    return mask


@cute.jit
def _mma_tile(a_base, b_base, frag, depth: cutlass.Constexpr[int], dtype: cutlass.Constexpr, acc=None):
    """``A[16, depth] @ B[16, depth]^T`` with mma.sync from two segment-major 128-byte swizzled
    ``[16 x 64]``-box SMEM tiles; returns the fp32 accumulator fragment."""
    a_row, a_col, b_row, b_col, _t = frag
    if cutlass.const_expr(acc is None):
        acc = cute.make_rmem_tensor((8,), Float32)
        for i in cutlass.range_constexpr(8):
            acc[i] = Float32(0.0)
    for i in cutlass.range_constexpr(depth // 16):
        seg, col = divmod(i * 16, 64)  # a_col, b_col < 16 stay in the 16-column step's box
        af = ldmatrix(a_base + 2 * (seg * (B_T * 64) + a_row * 64 + swizzle_xor_128b(a_row, col + a_col)), 4)
        bf = ldmatrix(b_base + 2 * (seg * (B_T * 64) + b_row * 64 + swizzle_xor_128b(b_row, col + b_col)), 4)
        mma_step(acc, af, bf, k_step=0, M=16, N=16, dtype=dtype)
    return acc


@cute.jit
def _store_tiles_tf32(base, tile: cutlass.Constexpr[int], rows: cutlass.Constexpr[int], acc, lane, row_scale=None):
    """One fp32 accumulator fragment, rounded to tf32, as the K-major ``Inter32`` tile at byte
    ``tile`` (row ``n`` holds ``k``) and the row-major one at ``rows`` (``tf32_offset``'s
    SWIZZLE_128B_BASE32B layout: 128-byte rows, of which the 16 columns fill half); a lane's
    column pairs ``(c, c + 1)`` are adjacent in both, so it stores them with eight 8-byte stores."""
    words = [tf32_round(acc[i]) for i in range(8)]
    for p in cutlass.range_constexpr(4):
        r, c = _acc_rc(lane, 2 * p)
        pair = (words[2 * p], words[2 * p + 1])
        k_major = 4 * cute.crd2idx((r, c), tf32_k_major_tile())
        _st_shared_v2(base + tile + k_major, *pair)
        if cutlass.const_expr(row_scale is not None):
            pair = (tf32_round(acc[2 * p] * row_scale), tf32_round(acc[2 * p + 1] * row_scale))
        _st_shared_v2(base + rows + tf32_offset(r, c, B_T, umma=True), *pair)


@cute.jit
def _st_shared_v2(addr, lo, hi):
    inline_ptx("st.shared.v2.b32 [$0], {$1, $2};", read_only_args=[Int32(addr), lo, hi])


@cute.jit
def _store_tile(addr, frag, acc, dtype: cutlass.Constexpr):
    """``stmatrix`` one fp32 accumulator fragment as a 16-bit 16 x 16 tile at ``addr``."""
    stmatrix(
        addr + 2 * frag[4],
        [fp32_to_fp16(acc[2 * i], acc[2 * i + 1], dtype=dtype) for i in range(4)],
    )


# ---- standalone entry point (tests) ---------------------------------------------------------


@jit_cache
def compile_kda_bprop(op: KdaBprop):
    """Compile for dynamic tokens, heads, sequences, checkpoint rows and work rows."""
    io, i32 = op.io_dtype, cutlass.Int32
    tokens, hq, hk, hv, heads, rows, ckpt_rows = (cute.sym_int() for _ in range(7))

    def packed(dtype, h, d):
        return make_fake_strided_tensor(dtype, (tokens, h, d), stride_divisibility=tma_divisibility(dtype))

    def state():
        return make_fake_strided_tensor(Float32, (cute.sym_int(), heads, op.d_v, op.d_k), stride_divisibility=4)

    beta_t = CUTE_DTYPES[standalone_dtype(op, "beta_dtype")]
    return compile_tvm_ffi(
        op,
        packed(io, hq, op.d_k),
        packed(io, hk, op.d_k),
        packed(io, hv, op.d_v),
        packed(io, heads, op.d_v),
        packed(op.gate_dtype, heads, op.d_k),
        make_fake_strided_tensor(beta_t, (tokens, heads), contiguous_dim=None),
        make_fake_strided_tensor(io, (ckpt_rows, heads, op.d_v, op.d_k), stride_divisibility=8),
        packed(io, heads, op.d_k),
        packed(io, heads, op.d_k),
        packed(io, heads, op.d_v),
        packed(op.gate_dtype, heads, op.d_k),
        make_fake_strided_tensor(beta_t, (tokens, heads), contiguous_dim=None),
        state() if op.use_dstate_in else None,
        state() if op.use_dstate0 else None,
        make_fake_strided_tensor(i32, (rows, WORK_ITEM_FIELDS), contiguous_dim=None),
        make_fake_strided_tensor(i32, (1,)),
        make_fake_strided_tensor(i32, (cute.sym_int(),)),
        make_fake_tma_slots(),
        Float32(1.0),
        None,
        name=op.get_name(),
        opt_level=OPT_LEVEL,
    )


def kda_bprop(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gate: torch.Tensor,
    beta: torch.Tensor,
    do: torch.Tensor,
    checkpoints: torch.Tensor,
    cu_seqlens: torch.Tensor,
    *,
    scale: float,
    use_initial_state: bool,
    d_final_state: torch.Tensor | None = None,
    d_initial_state: torch.Tensor | None = None,
    work: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    intra_chunk_dtypes: str = "bf16",
):
    """Packed ``[T, H, D]`` KDA backward from the checkpoints entering every chunk
    (``checkpoints[cu[b] // 16 + b + c, h]``, ``[rows, H, d_v, d_k]`` in the io dtype;
    chunk 0's row is read only with ``use_initial_state``). Returns per-output-head ``(dq, dk,
    dv, dgate, dbeta)``; ``d_initial_state`` (fp32 ``[N, H, d_v, d_k]``) receives the state
    gradient. ``work`` overrides the uncut work table ``(items, count, zeroed scheduler)``."""
    if q.dtype not in (torch.float16, torch.bfloat16) or any(t.dtype != q.dtype for t in (k, v, do, checkpoints)):
        raise TypeError("q, k, v, do and checkpoints must share a 16-bit dtype")
    heads, d_k, d_v = gate.shape[1], q.shape[-1], v.shape[-1]
    tokens = q.shape[0]

    def per_head(dim, dtype):
        return torch.empty(tokens, heads, dim, dtype=dtype, device=q.device)

    dq, dk, dv = per_head(d_k, q.dtype), per_head(d_k, q.dtype), per_head(d_v, q.dtype)
    dgate, dbeta = torch.empty_like(gate), torch.empty_like(beta)
    op = KdaBprop.get_or_build(
        TORCH_NAMES[q.dtype],
        TORCH_NAMES[gate.dtype],
        d_k,
        d_v,
        use_initial_state,
        d_final_state is not None,
        d_initial_state is not None,
        torch.cuda.get_device_properties(q.device).multi_processor_count,
        precision=operand_dtypes(TORCH_NAMES[q.dtype], intra_chunk_dtypes),
        beta_dtype=TORCH_NAMES[beta.dtype],
    )
    table, count, scheduler = work if work is not None else uncut_work(cu_seqlens, heads)
    fn = compile_kda_bprop(op)
    fn(
        q, k, v, do, gate, beta, checkpoints, dq, dk, dv, dgate, dbeta, d_final_state,
        d_initial_state, table, count, scheduler,
        new_tma_slots(op.tma_slot_rows(heads), q.device), scale, None,
    )  # fmt: skip
    return dq, dk, dv, dgate, dbeta


@cute.jit
def scale_du(out_frag, scale, state_tile, have_state):
    result = cute.make_rmem_tensor((8,), Float32)
    if have_state:
        state = load_tmem(state_tile)
        for i in cutlass.range_constexpr(8):
            result[i] = _fma_rn(out_frag[i], scale, state[i])
    else:
        for i in cutlass.range_constexpr(8):
            result[i] = _mul_rn(out_frag[i], scale)
    return [result[i] for i in range(8)]


@cute.jit
def stage_scaled_do(src, dst, offset, scale, io: cutlass.Constexpr):
    words = ldmatrix(src + 2 * offset, 4, trans=True)
    packed = []
    for i in cutlass.range_constexpr(4):
        lo, hi = f16x2_to_f32(words[i], dtype=io)
        lo, hi = fmul2(lo, hi, scale, scale)
        packed.append(fp32_to_fp16(lo, hi, dtype=io))
    stmatrix(dst + 2 * offset, packed, trans=True)


@cute.jit
def _dgate_term(q_v, k_v, dq, dk, dk_decay, fuse_k: cutlass.Constexpr[bool]):
    """``q dq + k (2 dk_decay - dk)`` with the upstream kernel's rounding. LLVM fuses one of the
    two products into the add: the ``k`` product in the split-channel (d_k = 64) layout, the
    ``q`` product in the one-channel-per-thread layout. Explicit ``.rn`` instructions pin that
    choice rather than leaving it to the contraction heuristics, which follow the register
    dataflow and picked the other product for this kernel's split layout."""
    diff = inline_ptx(
        "{ .reg .f32 t; add.rn.f32 t, $1, $1; sub.rn.f32 $0, t, $2; }",
        write_only_types=[Float32],
        read_only_args=[dk_decay, dk],
    )
    if cutlass.const_expr(fuse_k):
        return _fma_rn(diff, k_v, _mul_rn(dq, q_v))
    return _fma_rn(q_v, dq, _mul_rn(k_v, diff))


@cute.jit
def _mul_rn(a, b):
    return inline_ptx("mul.rn.f32 $0, $1, $2;", write_only_types=[Float32], read_only_args=[a, b])


@cute.jit
def _add_rn(a, b):
    return inline_ptx("add.rn.f32 $0, $1, $2;", write_only_types=[Float32], read_only_args=[a, b])


@cute.jit
def _fma_rn(a, b, c):
    return inline_ptx("fma.rn.f32 $0, $1, $2, $3;", write_only_types=[Float32], read_only_args=[a, b, c])
