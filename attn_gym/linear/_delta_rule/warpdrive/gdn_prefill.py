# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Derived from cudnn-frontend v1.30.0 (python/cudnn/linear_attention/frost/kernel/gdn_prefill_f16.py),
# rewritten by Attention Gym in 2026 on attn_gym.warpdrive roles and channels with CuTeDSL 4.6.2
# APIs: one TMA descriptor per tensor replaces the per-sequence descriptor arrays (a ragged view
# clips the O stores), and the upstream periodic checkpoints, linear gates and final indices are omitted.

"""Chunked scalar-gate GDN prefill (forward) for the SM100 family.

Per chunk ``c`` (64 tokens) of a work item, with ``g`` the in-chunk cumulative log2 gate::

    T[i, j]  = exp2(g[i] - g[j]) (i >= j)            decay between tokens
    KS, QS   = K S, Q S                               S: the d_k x d_v state entering the chunk
    Y        = V - fp16(KS * exp2(g))                 delta-rule residual
    U        = Tinv Y                                 Tinv: the beta-folded chunk inverse
    A        = (Q K^T * T) * scale                    (i >= j)
    O        = QS * exp2(g) * scale + A U
    S       <- S * exp2(g[63]) + K^T (U * exp2(g[63] - g))

``tinv_source="compute"`` (``GdnPrefillCompute``) builds ``Tinv`` in compute group 0 from one
``M = 128`` ``[K; Q] K^T`` GEMM per chunk and a blockwise inverse over chunk pairs (the T pass of
``gdn_tinv`` fused in); ``"gmem"`` (``GdnPrefillGmem``, the chain path) TMA-loads the tiles
``gdn_tinv`` wrote and issues ``Q K^T`` alone.

Work: ``work_tables`` writes the item table (``[batch, head, write_start, write_end,
compute_start, compute_end, batch_start, batch_end, final_dst, dstate_dst]``, chunk units) in
LPT order and zeroes the claim counter. One OneShot item per CTA (``grid = num_sms``); inside it
every role walks the CTA's items in the ticket order upstream uses: the first item is
``blockIdx.x``, and after issuing an item's loads the load warp claims the next
(``num_ctas + atomicAdd``) and publishes it on the ``ticket`` ring, which the eleven other warps
read when they finish the item. Warpdrive's broadcast schedules would need a thirteenth warp,
which the 224/256/24 register split cannot fund.

Q/K/V loads zero-fill rows past a sequence end (``ragged_tma.RaggedTma``), as upstream's
per-sequence descriptors do, so no sequence reads another's tokens; ragged TMA store views clip
O at each sequence end.

Roles (12 warps, registers 224/256/24): compute0 (warps 0-3), compute1 (4-7), gate_load (8),
load (9), mma (10), store (11). Channels (stages; producer -> consumers)::

    ticket    2  Warps load -> compute0, compute1, gate_load, mma, store (11 warp arrivals)
    kq        4  Tma load -> raw mma               [K;Q] / [Q;K] stages by chunk parity
    v         2  Tma load -> compute1
    tinv      3  Tma load (gmem) | compute0 (compute) -> mma
    gate      3  gate_load -> compute0, compute1   cumsum log2 gate and its exp2
    beta      3  gate_load cp.async -> compute0    (compute only)
    cg0       2  Umma mma -> compute0              [KK; QK] or QK accumulators (TMEM)
    a         3  compute0 -> mma                   A tiles
    o         1  compute1 -> store                 staged O (TMA store)

The compute1 <-> MMA ping-pong over TMEM is the critical loop. Its handoffs are one-way, as
upstream: later handoffs order reuse instead of a dedicated EMPTY signal. Each MMA publication
is an elected ``tcgen05.commit``; each compute1 publication counts 128 thread arrivals after
``tcgen05.wait::st``. Only chunks with state exchange KS, QS, rescaled QS and fp16 S::

    state      mma -> compute1   KV GEMM done (S)
    cg1        mma -> compute1   KS (if present), then U done
    qs         mma -> compute1   QS (if present), then O done
    qs_scaled  compute1 -> mma   QS rescaled in place: the O GEMM may accumulate
    state_in   compute1 -> mma   fp16 S staged
    slot0      compute1 -> mma   Y, then U staged (two epochs per chunk)
    slot1      compute1 -> mma   decayed U staged

Explicit releases on these cost 2-10% (every added acquire and arrive sits on the critical
loop).

Raw inputs (NOTE [Raw GDN inputs] in gdn_raw) add ``k_norms`` and ``q_norms``, compute0 -> compute1: the
inverse norms of a KQ stage's rows, which compute1 applies to KS and to O. compute0 then also reads ``kq``
and releases it, gate_load writes beta itself, and ``a`` has 2 stages. Registers are 200/256/48.
"""

from dataclasses import dataclass

import cutlass
import torch
from cuda.bindings import driver as cuda
from cutlass import Float32, Int32, cute
from cutlass.cute.nvgpu import cpasync, tcgen05

from attn_gym.linear._delta_rule.constants import DEFAULT_CHUNK_SIZE
from attn_gym.linear._delta_rule.gate import RawInputs
from attn_gym.linear._delta_rule.wd_support import HEAD_DIMS
from attn_gym.warpdrive import (
    AFTER_FENCE_COVERED,
    BEFORE_FENCE_COVERED,
    BOTH_FENCES_COVERED,
    Barriers,
    Consumer,
    CpAsync,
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
from attn_gym.warpdrive.cache import compile_tvm_ffi, jit_cache, make_fake_strided_tensor
from attn_gym.warpdrive.compat import SmemAllocator
from attn_gym.warpdrive.primitives.ragged_tma import (
    RaggedTma,
    make_fake_tma_slots,
    new_tma_slots,
    ragged_load,
    ragged_load_boxes,
    ragged_store_boxes,
    segment_descriptors,
    tma_slot_rows,
)
from attn_gym.warpdrive.primitives.tma_tiles import (
    smem_box,
    stage_boxes,
    swizzled_box,
    tma_box,
    tma_load_boxes,
    tma_stage_boxes,
)
from attn_gym.warpdrive.thread_sync import tcgen05_after_thread_sync

from . import umma
from .blockwise_inverse import (
    blockwise_8x8_to_16x16,
    blockwise_16x16_to_32x32,
    blockwise_32x32_to_64x64,
    flat_smem_tile,
    invert_diagonal_8x8,
)
from .common import (
    BOX,
    CUTE_DTYPES,
    CUTE_NAMES,
    FINAL_DST,
    TORCH_NAMES,
    WORK_ITEM_FIELDS,
    chunk_row,
    chunk_series_rows,
    resolve_paged_state,
    uncut_work_items,
)
from .common import GDN_B_T as B_T
from .gate_scan import copy_beta, log2_cumsum
from .gdn_raw import diagonal_inverse_norms, gate_params, inverse_norm, natural_log_gate, sigmoid, wait_epoch
from .ptx import (
    f16x2_to_f32,
    fadd2,
    fmul2,
    fp32_to_fp16,
    ldmatrix,
    opaque_f32_zero,
    scale_pairs,
    stmatrix,
    sub_f16x2,
    swizzle_xor_128b,
)
from .ragged import make_ragged_tmas
from .state_checkpoints import CheckpointTensors, chain_commit, commit_position, item_checkpoint_row, store_checkpoint
from .state_rows import state_align_suffix, store_tmem_state
from .state_seed import clear_state, seed_gdn
from .tmem_tiles import lane_half, load_tmem, pack_operand, store_operand, store_tmem, tmem_tile
from .work_item import WorkItem, chunk_rows

BOX_ELEMS = B_T * BOX  # one 64-row x 128-byte swizzled TMA box of 16-bit values
TILE_BYTES = B_T * B_T * 2
KQ_STAGES = 4
V_STAGES = 2
GATE_STAGES = 3
BETA_STAGES = 3
TINV_STAGES = 3
A_STAGES = 3
CG0_STAGES = 2
TICKET_STAGES = 2
TINV_SOURCES = ("compute", "gmem")


@dataclass(frozen=True)
class PrefillParams:
    q_load: RaggedTma  # (token, d_k, q head) loads, zero past each sequence end
    k_load: RaggedTma
    v_load: RaggedTma  # (token, d_v, v head)
    o_store: RaggedTma  # (token, d_v, head) stores, dropping rows past each sequence end
    tma_tinv: object  # gmem: TMA atom of the tinv tiles
    mTinv: object  # gmem: TMA view (i, j, head, row)
    box_layout: cute.ComposedLayout
    gate: cute.Tensor  # (token, gate head) fp32 natural-log gate
    beta: object  # compute: (token, gate head) fp32
    raw_inputs: RawInputs | None  # q, k, gate and beta are raw (NOTE [Raw GDN inputs] in gdn_raw)
    state_in: object  # (d_v, d_k, gate head, sequence or pool slot)
    state_out: object
    checkpoints: CheckpointTensors | None
    # Paged or with checkpoints: per-sequence pool route, which seeds a paged item and selects
    # where checkpoints publish (a null route never publishes).
    routes: cute.Tensor | None
    cu_seqlens: cute.Tensor | None  # locate each piece's sequence for chain checkpoints and commits
    has_initial_state: object  # paged: uint8 per sequence
    work_items: cute.Tensor  # (rows, 10) int32
    work_count: cute.Tensor  # (1,) int32
    scheduler: cute.Tensor  # (2,) int32 claim counter, zeroed by the prologue
    sGate: cute.Tensor  # (64, gate_fields, GATE_STAGES): cumsum log2 gate, exp2 of it, ...
    sBeta: object  # (64, BETA_STAGES)
    sNorm: object  # raw: (128, KQ_STAGES) inverse norms of each KQ stage's K rows, then its Q rows
    sO: cute.Tensor
    sKQ: cute.Tensor
    sTinv: object  # absent without a chunk inverse
    sA: cute.Tensor
    sV: cute.Tensor
    scale: Float32
    q_ratio: Int32
    k_ratio: Int32
    v_ratio: Int32
    units: Int32
    skip: object = None  # Mamba2: (gate head, d_v) fp32 D, added to O before its rounding
    out_gate: object = None  # Mamba2: (token, gate head, d_v) z gating O by silu(z)
    pre_gate_out: object = None  # Mamba2: optional FP32 pre-gate training residual
    gated_out: object = None  # Mamba2: gated 16-bit output written directly by the store role


class GdnPrefill(WarpSpecialized):
    """Shared roles and launch of the two GDN prefill variants (see the module docstring).

    ``d_v`` is one tile's value width: ``tiles_per_head`` 2 runs every head as two 64-column
    tiles (the d_v split). ``state_align`` is the byte alignment of every state row: below 16
    only for a paged pool with unaligned rows (NOTE [Unaligned state rows] in state_rows)."""

    tinv_source = ""
    gate_fields = 2  # per-token fields of a gate stage (a variant may stage more)
    # A variant whose store role gates O itself writes ``o`` from an FP32 O tile, with no TMA.
    stores_gated_output = False

    def __init__(
        self,
        dtype_name: str,
        state_dtype_name: str,
        d_k: int,
        d_v: int,
        tiles_per_head: int,
        use_initial_state: bool,
        store_final_state: bool,
        paged_state: bool,
        state_align: int = 16,
        commit_boundary: bool = False,
        raw_inputs: bool = False,
    ):
        if d_k not in HEAD_DIMS or d_v not in HEAD_DIMS:
            raise ValueError(f"the prefill serves d_k, d_v in {HEAD_DIMS}")
        if tiles_per_head not in (1, 2) or (tiles_per_head == 2 and d_v != 64):
            raise ValueError("the d_v split runs two 64-column tiles per head")
        if paged_state and not (use_initial_state and store_final_state):
            raise ValueError("paged state reads and writes the pool")
        if commit_boundary and not store_final_state:
            raise ValueError("a boundary commit requires a final state")
        self.dtype_name, self.state_dtype_name = dtype_name, state_dtype_name
        self.d_k, self.d_v, self.tiles_per_head = d_k, d_v, tiles_per_head
        self.use_initial_state, self.store_final_state = use_initial_state, store_final_state
        self.paged_state = paged_state
        self.commit_boundary = commit_boundary
        # The drivers reject unpaged commits; only a chain turns a paged commit into a dense store.
        self.chain_commit = commit_boundary and not paged_state
        self.state_align = state_align
        self.raw_inputs = raw_inputs
        self.io_dtype = CUTE_DTYPES[dtype_name]
        self.declare_protocol()

    def declare_protocol(self):
        """SMEM plan, channels, TMEM plan and work stream (see the module docstring)."""
        d_k, d_v, raw_inputs = self.d_k, self.d_v, self.raw_inputs
        compute = self.tinv_source == "compute"
        plan = self.smem_plan = SmemPlan()
        ticket_buf = plan.buffer("Ticket", Int32)
        # SMEM keeps upstream's order: O and KQ first (allocated ahead of begin_roles, see
        # kernel), then the barriers, the gate/beta arrays and the 1024-byte aligned Tinv, A and
        # V tiles, which end at the 227 KB cap with d_v 128. The arrays must sit after KQ:
        # placing them ahead of it (warpdrive allocates plan buffers after its barriers)
        # measured 5% slower with the d_v split (more contended shared loads).
        gate_buf = plan.buffer("Gate", Float32, align=128)
        beta_buf = plan.buffer("Beta", Float32, align=128) if compute else None
        if raw_inputs:
            plan.buffer("Norm", Float32, align=128)
        tinv_buf = plan.buffer("Tinv", self.io_dtype, align=1024)
        a_buf = plan.buffer("A", self.io_dtype, align=1024)
        v_buf = plan.buffer("V", self.io_dtype, align=1024)
        self.ticket = Ring(TICKET_STAGES, Warps, Warps, buffer=ticket_buf)
        # Each KQ stage takes 2 x d_k / 64 boxes, each V stage d_v / 64 and each tinv stage one.
        # The MMA warp drives kq's consumer side raw (waits two
        # chunks ahead of its releases; see GdnPrefill.lookahead).
        self.kq = Ring(
            KQ_STAGES,
            Tma(2 * B_T * d_k * 2),
            external="consumer",
            # With raw inputs compute0 reads the stage too (publish_q_norms).
            override={"empty_counts": 1 + (128 if raw_inputs else 0)},
        )
        if raw_inputs:
            # compute0 -> compute1: the stage's inverse norms are in sNorm. compute0 rewrites them for chunk
            # c + 4: K's after the stage's refill, which follows compute1's reads and then KV(c), and Q's
            # after acquiring A(c + 3), which two A stages allow only once compute1 has staged U(c + 1).
            self.k_norms = Barriers(KQ_STAGES, counts=128)
            self.q_norms = Barriers(KQ_STAGES, counts=128)
        # compute1 reads V with generic ldmatrix and the next TMA fill writes it through the async
        # proxy: the derived release fence (smem_async) orders the two. tcgen05.wait::st completes
        # only TMEM stores, and the EMPTY arrive/wait pair carries no proxy ordering.
        self.v = Ring(V_STAGES, Tma(B_T * d_v * 2), Threads, buffer=v_buf)
        self.gate = Ring(GATE_STAGES, Threads, Threads, buffer=gate_buf)
        if compute:
            if raw_inputs:
                self.beta = Ring(BETA_STAGES, Threads, Threads, buffer=beta_buf)
            else:
                self.beta = Ring(BETA_STAGES, CpAsync, Threads, buffer=beta_buf)
            self.tinv = Ring(TINV_STAGES, Threads, Umma, buffer=tinv_buf)
            self.inverse = NamedBarrier(threads=128)
        else:
            self.tinv = Ring(TINV_STAGES, Tma(TILE_BYTES), Umma, buffer=tinv_buf)
        # compute0 fences once before committing both stages of a pair. Raw inputs use two
        # stages: their norms take the third's space, and q_norms relies on it.
        self.a = Ring(2 if raw_inputs else A_STAGES, Threads, Umma, commit_fence=(), buffer=a_buf)
        self.cg0 = Ring(CG0_STAGES, Umma, Threads, release_fence="tmem_load")
        # compute1 stmatrix-es O, then the store warp's TMA store reads it.
        self.o = Ring(1, Threads, Threads, commit_fence="smem_async")
        # KS, QS and U loads precede the same warp's stores and wait::st on the return path;
        # O and the final state have explicit wait::ld before reuse.
        self.state = Ring(1, Umma, Threads, empty=False)
        self.cg1 = Ring(1, Umma, Threads, empty=False)
        self.qs = Ring(1, Umma, Threads, empty=False)
        self.qs_scaled = Ring(1, Threads, Umma, empty=False, commit_fence="tmem_store")
        self.state_in = Ring(1, Threads, Umma, empty=False, commit_fence="tmem_store")
        self.slot0 = Ring(1, Threads, Umma, empty=False, commit_fence="tmem_store")
        self.slot1 = Ring(1, Threads, Umma, empty=False, commit_fence="tmem_store")
        # Upstream's TMEM map: state, q-state/O, fp16 state, cg0 x 2, cg1, Y/U and decayed U.
        self.tmem_plan = (
            TmemPlan()
            .region("state", d_k)
            .region("qs", B_T)
            .region("state_in", d_k // 2)
            .region("cg0", B_T, CG0_STAGES)
            .region("cg1", B_T)
            .region("slot0", B_T // 2)
            .region("slot1", B_T // 2)
        )
        self.work = WorkStream(schedule=OneShot(grid="1d"))
        if raw_inputs:
            # The gate warp also transforms the gates and betas, and spills at 24 registers.
            one_warp = ("gate_load", "load", "mma", "store")
            self.roles = {
                "compute0": RoleConfig(range(4), regs=200),
                **{name: RoleConfig(8 + i, regs=48) for i, name in enumerate(one_warp)},
            }

    def name_stem(self) -> str:
        return f"gdn_prefill_{self.tinv_source}"

    def get_name(self) -> str:
        flags = "".join(
            c
            for c, on in (
                ("i", self.use_initial_state),
                ("f", self.store_final_state),
                ("p", self.paged_state),
                ("c", self.commit_boundary),
                ("r", self.raw_inputs),
            )
            if on
        )
        return (
            f"wd_{self.name_stem()}_{self.dtype_name}_dk{self.d_k}_dv{self.d_v}"
            f"x{self.tiles_per_head}_{flags or 'n'}{state_align_suffix(self.state_align)}"
        )

    def tma_slot_rows(self, heads: int) -> int:
        """Rows of the TMA slot buffer for ``heads`` gate heads: Q, K, V and O, keyed by tile
        head."""
        return tma_slot_rows(4, B_T, heads * self.tiles_per_head)

    # ---- shared helpers ----------------------------------------------------------------

    @cute.jit
    def head(self, head_idx):
        """``(gate/output head, first value column)`` of tile head ``head_idx``."""
        head_o = head_idx
        v_offset = Int32(0)
        if cutlass.const_expr(self.tiles_per_head > 1):
            head_o = head_idx // self.tiles_per_head
            v_offset = (head_idx - head_o * self.tiles_per_head) * self.d_v
        return head_o, v_offset

    @cute.jit
    def next_tile(self, ticket, skip_fence=None):
        """Read the next item the load warp published; returns ``(tile, ticket)``.
        ``skip_fence`` as for the consume (its reason is ``AFTER_FENCE_COVERED`` or
        ``BEFORE_FENCE_COVERED``)."""
        reason = BEFORE_FENCE_COVERED if skip_fence == "before" else AFTER_FENCE_COVERED
        with ticket.consume(skip_fence=skip_fence, reason=reason) as th:
            tile = th.data[0]
        return tile, ticket

    # ---- load warp ---------------------------------------------------------------------

    @cute.jit
    def load_unit(self, params: PrefillParams, unit, kq, v, tinv, ticket):
        """Every item of this CTA: Q/K, V (and tinv) loads, then the next ticket."""
        total = params.work_count[0]
        tile = unit
        while tile < total:
            item = WorkItem(params.work_items, tile)
            head_o, v_offset = self.head(item.head)
            head_q = item.head // params.q_ratio
            head_k = item.head // params.k_ratio
            head_v = item.head // params.v_ratio
            if item.write_end > item.compute_start:
                loads = (params.k_load, params.q_load, params.v_load)
                k_desc, q_desc, v_desc = segment_descriptors(loads, item.batch_end, item.head)
                kq = self.load_kq(
                    params,
                    kq,
                    item,
                    item.compute_start,
                    head_q,
                    head_k,
                    0,
                    (k_desc, q_desc),
                )
                for chunk in cutlass.range(item.compute_start + 1, item.write_end, unroll=1):
                    member = (chunk - item.compute_start) & 1
                    kq = self.load_kq(
                        params,
                        kq,
                        item,
                        chunk,
                        head_q,
                        head_k,
                        member,
                        (k_desc, q_desc),
                    )
                    v, tinv = self.load_v_tinv(
                        params,
                        v,
                        tinv,
                        item,
                        chunk - 1,
                        head_o,
                        head_v,
                        v_offset,
                        v_desc,
                    )
                v, tinv = self.load_v_tinv(
                    params,
                    v,
                    tinv,
                    item,
                    item.write_end - 1,
                    head_o,
                    head_v,
                    v_offset,
                    v_desc,
                )
            tile, ticket = self.publish(params, ticket)
        return kq, v, tinv, ticket

    @cute.jit
    def load_kq(
        self,
        params: PrefillParams,
        kq,
        item: WorkItem,
        chunk,
        head_q,
        head_k,
        member,
        descs,
    ):
        """K and Q of one chunk into one stage: ``[K; Q]`` per 64-column subtile for ``member``
        0, ``[Q; K]`` for 1 (the cg0 GEMM reads ``K`` rows at the member's block).
        Rows past the sequence end load as zeros; ``descs``: the item's K and Q descriptors."""
        token, valid = item.chunk_rows(chunk, B_T)
        k_desc, q_desc = descs
        with kq.produce() as h:
            stage = params.sKQ.iterator.toint() + h.index * (2 * B_T * self.d_k * 2)
            for kb in cutlass.range_constexpr(self.d_k // BOX):
                k_addr = stage + (2 * kb + member) * (BOX_ELEMS * 2)
                q_addr = stage + (2 * kb + 1 - member) * (BOX_ELEMS * 2)
                for load, head, addr, desc in (
                    (params.k_load, head_k, k_addr, k_desc),
                    (params.q_load, head_q, q_addr, q_desc),
                ):
                    dst = tma_box(smem_box(self.io_dtype, addr, params.box_layout), params.box_layout)
                    ragged_load(load, dst, (token, valid), (kb, head), h.barrier, desc)
        return kq

    @cute.jit
    def load_v_tinv(
        self,
        params: PrefillParams,
        v,
        tinv,
        item: WorkItem,
        chunk,
        head_o,
        head_v,
        v_offset,
        desc,
    ):
        """V (and, from GMEM, the chunk-inverse tile) of ``chunk``: one chunk behind K/Q. Rows
        past the sequence end load as zeros."""
        rows = item.chunk_rows(chunk, B_T)
        with v.produce() as h:
            h.access(write=True, by="tma")
            boxes = tma_stage_boxes(params.sV, h.index, params.box_layout)
            ragged_load_boxes(params.v_load, boxes, rows, (head_v,), h.barrier, desc, v_offset // BOX)
        if cutlass.const_expr(tinv is not None):
            row = chunk_row(item.batch_start, item.batch, chunk, B_T)
            with tinv.produce() as h:
                h.access(write=True, by="tma")
                boxes = tma_stage_boxes(params.sTinv, h.index, params.box_layout)
                tma_load_boxes(params.tma_tinv, params.mTinv[None, None, head_o, row], boxes, h.barrier)
        return v, tinv

    @cute.jit
    def publish(self, params: PrefillParams, ticket):
        """Claim the next item and publish it to the other warps; returns ``(tile, ticket)``."""
        th = ticket.acquire()
        with cute.arch.elect_one():
            fetched = cute.arch.atomic_add(params.scheduler.iterator, Int32(1), sem="relaxed", scope="gpu")
            th.data[0] = params.units + fetched
        cute.arch.sync_warp()
        tile = th.data[0]
        th.commit()
        return tile, ticket

    # ---- gate warp ---------------------------------------------------------------------

    @cute.jit
    def gate_unit(self, params: PrefillParams, unit, gate, beta, ticket, lane):
        total = params.work_count[0]
        tile = unit
        while tile < total:
            item = WorkItem(params.work_items, tile)
            head_o, _v_offset = self.head(item.head)
            # Raw scalars load ahead of the loop, which an item without chunks must not do.
            if cutlass.const_expr(not self.raw_inputs) or item.write_end > item.compute_start:
                raw_params = gate_params(params.raw_inputs, head_o)
                ahead = self.raw_scalars(params, item, item.compute_start, head_o, lane)
                for chunk in cutlass.range(item.compute_start, item.write_end, unroll=1):
                    scalars = ahead
                    ahead = self.raw_scalars(params, item, chunk + 1, head_o, lane)
                    gate, beta = self.gate_chunk(
                        params,
                        gate,
                        beta,
                        lane,
                        head_o,
                        item.batch_start + chunk * B_T,
                        item.batch_end,
                        raw_params,
                        scalars,
                    )
            tile, ticket = self.next_tile(ticket)
        return gate, beta, ticket

    @cute.jit
    def raw_scalars(self, params: PrefillParams, item: WorkItem, chunk, head_o, lane):
        """With raw inputs, this lane's two gates of a chunk, then in compute mode its two betas. They load one
        chunk ahead; otherwise the other warps wait for them."""
        scalars = []
        if cutlass.const_expr(self.raw_inputs):
            for x in (params.gate, params.beta) if self.tinv_source == "compute" else (params.gate,):
                for col in cutlass.range_constexpr(2):
                    token = item.batch_start + chunk * B_T + lane + 32 * col
                    scalars.append(x[cutlass.min(token, item.batch_end - 1), head_o])
        return scalars

    @cute.jit
    def gate_chunk(
        self,
        params: PrefillParams,
        gate,
        beta,
        lane,
        head_o,
        chunk_offset,
        batch_end,
        raw_params=None,
        scalars=None,
    ):
        """One chunk's cumulative log2 gate and its exp2 (and beta, given its ring), with raw inputs from
        the head's ``gate_params`` and the chunk's ``raw_scalars``."""
        toks = [chunk_offset + lane + 32 * col for col in range(2)]
        valid = [t < batch_end for t in toks]
        if cutlass.const_expr(self.raw_inputs):
            g = [natural_log_gate(x, raw_params) if ok else Float32(0.0) for x, ok in zip(scalars[:2], valid)]
        else:
            g = [
                params.gate[cutlass.min(t, batch_end - 1), head_o].to(Float32) if ok else Float32(0.0)
                for t, ok in zip(toks, valid)
            ]
        g = log2_cumsum(g[0], g[1], lane)
        with gate.produce() as gh:
            for col in cutlass.range_constexpr(2):
                pos = lane + 32 * col
                params.sGate[pos, 0, gh.index] = g[col]
                params.sGate[pos, 1, gh.index] = cute.math.exp2(g[col], fastmath=True)
        if cutlass.const_expr(beta is not None):
            if cutlass.const_expr(self.raw_inputs):
                with beta.produce() as bh:
                    for col in cutlass.range_constexpr(2):
                        bh.data[lane + 32 * col] = sigmoid(scalars[2 + col]) if valid[col] else Float32(0.0)
            else:
                with beta.produce() as bh:
                    copy_beta(bh.data, params.beta, head_o, lane, toks, valid)
        return gate, beta

    # ---- raw Q/K (compute0, NOTE [Raw GDN inputs] in gdn_raw) ---------------------------

    @cute.jit
    def norm_row(self, params: PrefillParams, epoch, row, slot):
        """Write the inverse norm of one row of the CTA's ``epoch``-th KQ stage to ``sNorm[slot]``."""
        stage = epoch % KQ_STAGES
        addr = params.sKQ.iterator.toint() + stage * (2 * B_T * self.d_k * 2)
        params.sNorm[slot, stage] = inverse_norm(addr, row, 2 * B_T, self.d_k, self.io_dtype)

    @cute.jit
    def publish_k_norms(self, epoch):
        cute.arch.mbarrier_arrive(self.barrier_ptr("k_norms") + epoch % KQ_STAGES)

    @cute.jit
    def publish_q_norms(self, epoch):
        """Also ends this thread's reads of the KQ stage."""
        stage = epoch % KQ_STAGES
        cute.arch.mbarrier_arrive(self.barrier_ptr("q_norms") + stage)
        cute.arch.mbarrier_arrive(self.barrier_ptr("kq") + KQ_STAGES + stage)

    # ---- MMA warp ----------------------------------------------------------------------

    def _mma_descs(self):
        io, bpe = self.io_dtype, 2
        f32 = Float32

        def desc(m, n, k, **kw):
            mn_major = kw.pop("b_mn_major", False)
            idesc = umma.instr_desc(f32, io, io, m=m, n=n, b_mn_major=mn_major)
            return umma.MmaDesc(M=m, N=n, K=k, bpe_a=bpe, bpe_b=bpe, idesc=idesc, **kw)

        return {
            "kq_k": desc(2 * B_T, B_T, self.d_k),  # [K; Q] K^T (compute)
            "q_k": desc(B_T, B_T, self.d_k),  # Q K^T (gmem)
            "state_k": desc(self.d_v, B_T, self.d_k),  # KS^T, QS^T (A: fp16 S in TMEM)
            "u_a": desc(self.d_v, B_T, B_T),  # U^T = Y^T Tinv^T, O^T += U^T A^T
            "decay_u_k": desc(self.d_v, self.d_k, B_T, btranspose=True, b_mn_major=True),
        }

    @cute.jit
    def cg0_gemm(self, params: PrefillParams, kq_stage, acc_col, member):
        """cg0 GEMM of one KQ stage: ``[first; second] K^T`` at M = 128 (compute) or ``Q K^T`` at
        M = 64 (every variant without the KK epilogue); ``member`` (0/1, dynamic) selects which
        block holds K."""
        descs = self._mma_descs()
        box = (B_T * 64 * 2) >> 4
        seg = (2 * B_T * 64 * 2) >> 4
        steps = descs["kq_k"].steps_per_subtile
        desc_kq = umma.desc_opaque(
            umma.smem_desc(
                params.sKQ.iterator.toint() + kq_stage * (2 * B_T * self.d_k * 2),
                16,
                8 * 128,
                umma.SWIZZLE_128B,
            )
        )
        k_off = member * box
        for subtile in cutlass.range_constexpr(self.d_k // 64):
            if cutlass.const_expr(self.tinv_source == "compute"):
                umma.mma_ss(
                    descs["kq_k"],
                    desc_kq + subtile * seg,
                    desc_kq + (k_off + subtile * seg),
                    acc_col,
                    subtile > 0,
                    k_count=steps,
                )
            else:
                umma.mma_ss(
                    descs["q_k"],
                    desc_kq + (box - k_off + subtile * seg),
                    desc_kq + (k_off + subtile * seg),
                    acc_col,
                    subtile > 0,
                    k_count=steps,
                )

    @cute.jit
    def lookahead(self, params: PrefillParams, cg0, issued, member, tmem):
        """The cg0 GEMM of the ``issued``-th chunk, two chunks ahead of the main GEMMs that read
        the same KQ stage. kq's consumer side is raw: this waits for the TMA fill, and the KV
        GEMM of that chunk releases the stage (protocol §7 items 1-2: one release covers every
        MMA read of the stage, as MMAs complete in order; with raw inputs compute0 also releases
        it, in ``publish_q_norms``). Returns ``(cg0, issued + 1)``."""
        # The raw kq wait below fences the GEMM.
        ch = cg0.acquire(skip_fence="after", reason=AFTER_FENCE_COVERED)
        stage = wait_epoch(self.barrier_ptr("kq"), KQ_STAGES, issued)
        tcgen05_after_thread_sync()
        rows = 2 * B_T if self.tinv_source == "compute" else B_T
        # ch.index selects one of these plan slots at runtime; annotate every reachable slot.
        cg0_col = umma.mma_tmem_view(tmem, "cg0", rows, slot=0, read=True, write=True).toint()
        for slot in cutlass.range_constexpr(1, CG0_STAGES):
            umma.mma_tmem_access(tmem, "cg0", rows, slot=slot, read=True, write=True)
        self.cg0_gemm(params, stage, cg0_col + ch.index * B_T, member)
        ch.commit()
        return cg0, issued + 1

    @cute.jit
    def mma_unit(
        self,
        params: PrefillParams,
        unit,
        cg0,
        tinv,
        a,
        accumulators,
        state_in,
        slot0,
        slot1,
        qs_scaled,
        ticket,
        issued,
        done,
        cols,
        tmem,
    ):
        state, cg1, qs = accumulators
        descs = self._mma_descs()
        state_col, qs_col, state_in_col, _, cg1_col, inp0_col, inp1_col = cols
        box = (B_T * 64 * 2) >> 4
        seg = (2 * B_T * 64 * 2) >> 4
        steps = descs["kq_k"].steps_per_subtile
        a_seg = steps * descs["state_k"].tmem_advance_A
        kq_base = params.sKQ.iterator.toint()
        kq_stage_bytes = 2 * B_T * self.d_k * 2
        kq_empty = self.barrier_ptr("kq") + KQ_STAGES
        total = params.work_count[0]
        tile = unit
        while tile < total:
            item = WorkItem(params.work_items, tile)
            n_local = item.forward_chunks
            if n_local > 0:
                cg0, issued = self.lookahead(params, cg0, issued, 0, tmem)
            if n_local > 1:
                cg0, issued = self.lookahead(params, cg0, issued, 1, tmem)
            for peel in cutlass.range_constexpr(1 if self.use_initial_state else 2):
                have_state = self.use_initial_state or peel == 1
                stop = n_local
                if cutlass.const_expr(not (peel == 1 or self.use_initial_state)):
                    stop = cutlass.min(n_local, 1)
                for local in cutlass.range(peel, stop, 1, unroll=1):
                    member = local & 1
                    kq_idx = done % KQ_STAGES  # filled: its lookahead GEMM waited for it
                    kq_stage = kq_base + kq_idx * kq_stage_bytes
                    k_off = member * box
                    base_desc = umma.smem_desc(kq_stage, 16, 8 * 128, umma.SWIZZLE_128B)
                    desc_k = umma.desc_opaque(base_desc + k_off)
                    desc_q = umma.desc_opaque(base_desc + (box - k_off))
                    desc_k_trans = umma.desc_opaque(
                        umma.smem_desc(kq_stage, 2 * B_T * 128, 8 * 128, umma.SWIZZLE_128B) + k_off
                    )
                    if member == 1 and local + 2 < n_local:
                        cg0, issued = self.lookahead(params, cg0, issued, 1, tmem)
                    if cutlass.const_expr(have_state):
                        sh = state_in.wait()
                        tmem.access("state_in", read=True, by="umma")
                        # KS^T into cg1. Its previous epoch, U(c - 1), was read by compute1
                        # before it staged this chunk's fp16 S (§7 item 4).
                        ksh = cg1.acquire()
                        tmem.access("cg1", write=True, by="umma")
                        for subtile in cutlass.range_constexpr(self.d_k // 64):
                            for k in cutlass.range_constexpr(steps):
                                umma.mma_ts_step(
                                    descs["state_k"],
                                    state_in_col + subtile * a_seg,
                                    desc_k + subtile * seg,
                                    cg1_col,
                                    k,
                                    cutlass.Boolean(subtile > 0 or k > 0),
                                )
                        ksh.commit()
                        # QS^T into qs. O(c - 1) there was read before this chunk's fp16 S
                        # was staged (§7 item 3).
                        qsh = qs.acquire()
                        tmem.access("qs", write=True, by="umma")
                        for subtile in cutlass.range_constexpr(self.d_k // 64):
                            for k in cutlass.range_constexpr(steps):
                                umma.mma_ts_step(
                                    descs["state_k"],
                                    state_in_col + subtile * a_seg,
                                    desc_q + subtile * seg,
                                    qs_col,
                                    k,
                                    cutlass.Boolean(subtile > 0 or k > 0),
                                )
                        qsh.commit()
                        # compute1 restages S only after this chunk's KV GEMM (§7 item 7).
                        sh.release()
                    # U^T = Y^T Tinv^T into cg1: compute1 published Y after reading KS (§7 4).
                    th = tinv.wait(skip_fence="after", reason=AFTER_FENCE_COVERED)
                    th.access(read=True, by="umma")
                    desc_tinv = umma.desc_opaque(
                        umma.smem_desc(
                            params.sTinv.iterator.toint() + th.index * TILE_BYTES,
                            16,
                            8 * 128,
                            umma.SWIZZLE_128B,
                        )
                    )
                    yh = slot0.wait()
                    tmem.access("slot0", read=True, by="umma")
                    uh = cg1.acquire()
                    tmem.access("cg1", write=True, by="umma")
                    for k in cutlass.range_constexpr(B_T // 16):
                        umma.mma_ts_step(descs["u_a"], inp0_col, desc_tinv, cg1_col, k, cutlass.Boolean(k > 0))
                    uh.commit()
                    th.release()
                    # compute1 overwrites Y with U after this GEMM's cg1 signal (§7 item 5).
                    yh.release()
                    if member == 0 and local + 2 < n_local:
                        cg0, issued = self.lookahead(params, cg0, issued, 0, tmem)
                    # O^T (+)= U^T A^T on the rescaled QS^T.
                    ah = a.wait(skip_fence="after", reason=AFTER_FENCE_COVERED)
                    ah.access(read=True, by="umma")
                    desc_a = umma.desc_opaque(
                        umma.smem_desc(
                            params.sA.iterator.toint() + ah.index * TILE_BYTES,
                            16,
                            8 * 128,
                            umma.SWIZZLE_128B,
                        )
                    )
                    if cutlass.const_expr(have_state):
                        qh = qs_scaled.wait(skip_fence="after", reason=AFTER_FENCE_COVERED)
                    ui = slot0.wait()
                    tmem.access("slot0", read=True, by="umma")
                    oh = qs.acquire()
                    tmem.access("qs", read=True, write=True, by="umma")
                    for k in cutlass.range_constexpr(B_T // 16):
                        umma.mma_ts_step(
                            descs["u_a"],
                            inp0_col,
                            desc_a,
                            qs_col,
                            k,
                            cutlass.Boolean(True) if k > 0 else cutlass.Boolean(have_state),
                        )
                    ah.release()
                    oh.commit()
                    if cutlass.const_expr(have_state):
                        qh.release()  # the next QS follows the next fp16 S (§7 3)
                    # The next Y follows this chunk's KV GEMM, hence this O GEMM (§7 item 5).
                    ui.release()
                    # S^T (+)= (decayed U)^T K. compute1 rescaled S before staging the decayed
                    # U (§7 item 8).
                    dh = slot1.wait()
                    tmem.access("slot1", read=True, by="umma")
                    kvh = state.acquire()
                    tmem.access("state", read=True, write=True, by="umma")
                    for k in cutlass.range_constexpr(B_T // 16):
                        umma.mma_ts_step(
                            descs["decay_u_k"],
                            inp1_col,
                            desc_k_trans,
                            state_col,
                            k,
                            cutlass.Boolean(True) if k > 0 else cutlass.Boolean(have_state),
                        )
                    kvh.commit()
                    with cute.arch.elect_one():  # the MMA warp's release of the KQ stage (§7 item 2)
                        cute.nvgpu.tcgen05.commit(kq_empty + kq_idx)
                    done = done + 1
                    # The next decayed U follows this chunk's KV GEMM (§7 item 6).
                    dh.release()
            tile, ticket = self.next_tile(ticket)
        return cg0, tinv, a, (state, cg1, qs), state_in, slot0, slot1, qs_scaled, ticket, issued, done

    @role(warps=10, regs=24)
    @cute.jit
    def mma(
        self,
        params: PrefillParams,
        *,
        cg0: Producer,
        tinv: Consumer,
        a: Consumer,
        state: Producer,
        cg1: Producer,
        qs: Producer,
        state_in: Consumer,
        slot0: Consumer,
        slot1: Consumer,
        qs_scaled: Consumer,
        ticket: Consumer,
        work: WorkCursor,
        tmem: Tmem,
    ):
        cols = tuple(tmem.ptr(name).toint() for name in ("state", "qs", "state_in", "cg0", "cg1", "slot0", "slot1"))
        accumulators = (state, cg1, qs)
        issued = Int32(0)  # cg0 GEMMs issued: the epoch of kq's raw lookahead waits
        done = Int32(0)  # KV GEMMs issued: the epoch of kq's raw releases
        while work.valid:
            unit, _, _ = work.item
            (cg0, tinv, a, accumulators, state_in, slot0, slot1, qs_scaled, ticket, issued, done) = self.mma_unit(
                params,
                unit,
                cg0,
                tinv,
                a,
                accumulators,
                state_in,
                slot0,
                slot1,
                qs_scaled,
                ticket,
                issued,
                done,
                cols,
                tmem,
            )
            work.advance()
        return cg0, tinv, a, *accumulators, state_in, slot0, slot1, qs_scaled, ticket, work

    # ---- compute group 1 ---------------------------------------------------------------

    @role(warps=range(4, 8), regs=256)
    @cute.jit
    def compute1(
        self,
        params: PrefillParams,
        *,
        gate: Consumer,
        v: Consumer,
        state: Consumer,
        qs: Consumer,
        cg1: Consumer,
        state_in: Producer,
        slot0: Producer,
        slot1: Producer,
        qs_scaled: Producer,
        o: Producer,
        ticket: Consumer,
        work: WorkCursor,
        tmem: Tmem,
        me: Local,
    ):
        operands = (state_in, slot0, slot1, qs_scaled)
        epoch = Int32(0)  # chunks finished
        while work.valid:
            unit, _, _ = work.item
            (gate, v, state, qs, cg1, operands, o), ticket, epoch = self.cg1_unit(
                params, unit, (gate, v, state, qs, cg1, operands, o), ticket, tmem, me, epoch
            )
            work.advance()
        return gate, v, state, qs, cg1, *operands, o, ticket, work

    @cute.jit
    def cg1_unit(self, params: PrefillParams, unit, ends, ticket, tmem, me, epoch):
        """Every item of this CTA in compute group 1: seed S, run ``cg1_chunk`` per chunk over
        the channel ends ``ends`` (``gate, v, state, qs``, a variant's own end, ``operands``, ``o``),
        store the final state. Returns ``(ends, ticket, epoch)``."""
        tid = me.tid  # TMEM lane = d_v row of S^T, QS^T, U^T and O^T
        tmem_warp = me.tmem_row // 32
        state_tile = tmem_tile(tmem, "state", tmem_warp, self.d_k)
        if cutlass.const_expr(self.d_v == 128):
            state_gmem_row = tid
            state_row_valid = cutlass.Boolean(True)
        else:
            state_gmem_row = (tid // 32) * 16 + (tid % 32) % 16
            state_row_valid = (tid % 32) < 16
        total = params.work_count[0]
        tile = unit
        while tile < total:
            item = WorkItem(params.work_items, tile)
            head_o, v_offset = self.head(item.head)
            seed_row = item.batch
            state_active = cutlass.Boolean(True)
            load_initial = cutlass.Boolean(True)
            clear_empty = cutlass.Boolean(False)
            if cutlass.const_expr(self.paged_state):
                seed_row, state_active, load_initial, clear_empty = resolve_paged_state(
                    item.batch, params.routes, params.has_initial_state
                )
            n_local = item.forward_chunks
            if n_local > 0:
                if cutlass.const_expr(self.use_initial_state):
                    seed = item.compute_start == 0
                    if cutlass.const_expr(self.paged_state):
                        seed = seed and load_initial
                    value_row = state_gmem_row + v_offset
                    tmem.access("state", write=True)
                    if seed:
                        seed_gdn(
                            params.state_in[None, None, head_o, seed_row],
                            value_row,
                            state_tile,
                            self.d_v,
                            self.state_align,
                        )
                    else:
                        clear_state(state_tile)
                # Chunk 0 (upstream's peel): no state epoch to wait for; with an initial state
                # it restages the seed, without one it has no state at all.
                ends = self.cg1_chunk(
                    params,
                    ends,
                    tmem,
                    me,
                    item,
                    item.compute_start,
                    state_active,
                    epoch,
                    self.use_initial_state,
                    False,
                )
                # NOTE [Checkpoint chunk]: the loop carries only the index of the chunk whose
                # restage holds the request; that chunk and the item end resolve the destination
                # again where they store it. Values carried through this loop stay live in registers
                # across every chunk and slow uncut prefills, so carry nothing beyond the index.
                # Folding the item-end store into the same index measured slower on uncut prefills
                # (benchmarks/paged_gdn_checkpoints.py).
                split = self.checkpoint_chunk(params, item, head_o, state_gmem_row + v_offset, n_local)
                commit, commit_row = self.commit_chunk(params, item, state_active, seed_row, n_local)
                for local in cutlass.range(1, n_local, 1, unroll=1):
                    ends = self.cg1_chunk(
                        params,
                        ends,
                        tmem,
                        me,
                        item,
                        item.compute_start + local,
                        state_active,
                        epoch + local,
                        True,
                        True,
                        state_row_valid,
                        (local == split, item, head_o, state_gmem_row + v_offset, local == commit, commit_row),
                    )
                # The last KV GEMM's state: the final state. The next item's KV GEMMs follow
                # this item's last loads in compute1's order (§7 items 5-7), drained by the
                # tcgen05.wait::ld after the final-state stores below. Paged calls store final
                # state, so checkpoint reads also retain that wait.
                state = ends[2]
                skip = None if self.store_final_state else "after"
                sh = state.wait(skip_fence=skip, reason=AFTER_FENCE_COVERED)
                tmem.access("state", read=True)
                store_checkpoint(
                    self.item_checkpoint(params, item, head_o, state_gmem_row + v_offset),
                    item.write_end * B_T,
                    state_tile,
                    state_row_valid,
                    0,
                    self.d_k,
                )
                if cutlass.const_expr(self.store_final_state):
                    store_final = state_active
                    final_row = commit_row
                    length = item.batch_end - item.batch_start
                    if cutlass.const_expr(self.chain_commit):
                        store_final = commit == n_local
                    elif cutlass.const_expr(not self.paged_state):
                        final_row = params.work_items[tile, FINAL_DST]
                        store_final = final_row >= 0
                    elif cutlass.const_expr(self.commit_boundary):
                        # A boundary inside the sequence was committed at its restage.
                        store_final = state_active and length % DEFAULT_CHUNK_SIZE == 0
                    if store_final:
                        dst = params.state_out[state_gmem_row + v_offset, None, head_o, final_row]
                        store_tmem_state(dst, state_tile, state_row_valid, 0, self.d_k, self.state_align)
                    elif cutlass.const_expr(self.commit_boundary and self.paged_state):
                        if length < DEFAULT_CHUNK_SIZE:  # no complete chunk: zero a fresh slot
                            self.empty_state(
                                params,
                                tile,
                                state_active,
                                clear_empty,
                                state_row_valid,
                                state_gmem_row + v_offset,
                                head_o,
                                seed_row,
                            )
                sh.release()
                epoch += n_local
                # The wait advanced the state end: carry it into the next item.
                ends = (*ends[:2], state, *ends[3:])
            else:
                if cutlass.const_expr(self.store_final_state and not self.chain_commit):
                    self.empty_state(
                        params,
                        tile,
                        state_active,
                        clear_empty,
                        state_row_valid,
                        state_gmem_row + v_offset,
                        head_o,
                        seed_row,
                    )
            if cutlass.const_expr(self.store_final_state):
                # The next item's KV GEMMs rewrite the state after the ticket release. Wait here: inside
                # the guarded stores the wait would split a block.
                cute.arch.fence_view_async_tmem_load()
            tile, ticket = self.next_tile(ticket)
        return ends, ticket, epoch

    @cute.jit
    def checkpoint_chunk(self, params: PrefillParams, item: WorkItem, head_o, row, n_local):
        """The chunk below n_local whose restaged state is the item's requested checkpoint (the loop
        starts at chunk 1, so a smaller one never matches), else n_local (NOTE [Checkpoint chunk])."""
        split = n_local
        if cutlass.const_expr(params.checkpoints is not None):
            position, _ = self.item_checkpoint(params, item, head_o, row)
            if position > 0:  # else -1: no request; checkpoint_row returns only aligned positions
                chunk = position // B_T - item.compute_start
                if chunk < n_local:  # the loop starts at chunk 1, so a smaller one never matches
                    split = chunk
        return split

    @cute.jit
    def commit_chunk(self, params: PrefillParams, item: WorkItem, state_active, seed_row, n_local):
        """Chunk and destination row for the restage store (NOTE [Boundary commit]). A chain
        also matches the item's exit at n_local; an uncut item handles its exit separately."""
        if cutlass.const_expr(self.chain_commit):
            position, sequence = chain_commit(params.cu_seqlens, item.batch_start)
            return position // B_T, sequence
        chunk = n_local
        if cutlass.const_expr(self.commit_boundary):
            boundary = commit_position(state_active, item.batch_end - item.batch_start)
            if boundary > 0:  # else -1: the exit store or an empty-sequence rule applies
                chunk = boundary // B_T - item.compute_start
        return chunk, seed_row

    @cute.jit
    def store_chunk_checkpoint(self, params: PrefillParams, checkpoint, state, row_valid):
        """Store the restaged TMEM state as ``checkpoint = (here, item, head_o, row, commit, slot)``
        says: to the item's request when ``here``, resolving it only then (NOTE [Checkpoint chunk]),
        and to pool or dense chain row ``slot`` when ``commit`` (NOTE [Boundary commit])."""
        if cutlass.const_expr(checkpoint is not None):
            here, item, head_o, row, commit, slot = checkpoint
            if cutlass.const_expr(params.checkpoints is not None):  # noqa: SIM102 (static, then dynamic)
                if here:  # the chunk index already matched the request's position
                    _, dst = self.item_checkpoint(params, item, head_o, row)
                    store_tmem_state(dst, state, row_valid, 0, self.d_k, dst.element_type.width // 8)
            if cutlass.const_expr(self.commit_boundary):  # noqa: SIM102 (static, then dynamic)
                if commit:
                    dst = params.state_out[row, None, head_o, slot]
                    store_tmem_state(dst, state, row_valid, 0, self.d_k, self.state_align)

    @cute.jit
    def item_checkpoint(self, params: PrefillParams, item: WorkItem, head_o, row):
        """Resolve the item's checkpoint request; only an unpaged call chains."""
        return item_checkpoint_row(
            params.checkpoints,
            params.routes,
            params.cu_seqlens,
            not self.paged_state,
            item.batch,
            item.batch_start,
            item.batch_end - item.batch_start,
            head_o,
            row,
        )

    @cute.jit
    def empty_state(
        self,
        params: PrefillParams,
        tile,
        state_active,
        clear_empty,
        row_valid,
        row,
        head_o,
        seq,
    ):
        """An item without chunks (a paged fresh route, or an empty table row): the exit state
        is the entry state (or zero)."""
        write = state_active and clear_empty
        final_row = seq
        if cutlass.const_expr(not self.paged_state):
            final_row = params.work_items[tile, FINAL_DST]
            write = final_row >= 0
        if write:
            g_out = params.state_out[None, None, head_o, final_row]
            out = params.state_out.element_type
            if cutlass.const_expr(self.use_initial_state and not self.paged_state):
                g_in = params.state_in[None, None, head_o, seq]
                for c in cutlass.range(self.d_k, unroll_full=True):
                    if row_valid:
                        g_out[row, c] = g_in[row, c].to(out)
            else:
                for c in cutlass.range(self.d_k, unroll_full=True):
                    if row_valid:
                        g_out[row, c] = Float32(0.0).to(out)

    @cute.jit
    def cg1_chunk(
        self,
        params: PrefillParams,
        ends,
        tmem,
        me,
        item,
        chunk,
        state_active,
        epoch,
        valid_state: cutlass.Constexpr[bool],
        wait_state: cutlass.Constexpr[bool],
        row_valid=True,
        checkpoint=None,
    ):
        """One chunk (index ``chunk`` of ``item``'s sequence) of compute group 1: restage and
        rescale S, Y = V - KS, rescale QS, publish U and decayed U, and stage O. Returns the
        ends. ``checkpoint`` is ``(here, item, head_o, row, commit, slot)``: store the restaged
        state to the item's request when ``here`` and to the pool slot or dense chain row when
        ``commit`` (``store_chunk_checkpoint``)."""
        gate, v, state, qs, cg1, operands, o = ends
        dtype = self.io_dtype
        lane = me.lane
        # Warp-uniform, so the tile addresses stay in uniform registers: me.tmem_row // 32 cost
        # 1.5-2% on paged 8x512 d_v 128 prefill.
        tmem_warp = me.warp % 4
        # Each 16-row half of these 64-token tiles is one ld/st fragment.
        qs_tile = tmem_tile(tmem, "qs", tmem_warp, B_T)
        cg1_tile = tmem_tile(tmem, "cg1", tmem_warp, B_T)
        state_in, slot0, slot1, qs_scaled = operands
        slot0_tile, slot1_tile = (tmem_tile(tmem, n, tmem_warp, B_T // 2, Int32) for n in ("slot0", "slot1"))
        dv_halves = self.d_v // 64
        frag = self.vo_fragment(me)
        sG = params.sGate

        # Only a state restage without its own fenced state wait reads TMEM next.
        skip = None if valid_state and not wait_state else "after"
        gh = gate.wait(skip_fence=skip, reason=AFTER_FENCE_COVERED)
        g_idx = gh.index
        cumprod_total = sG[B_T - 1, 1, g_idx]
        if cutlass.const_expr(valid_state):
            state, state_in = self.restage_state(
                params, state, state_in, tmem, wait_state, tmem_warp, (cumprod_total,), row_valid, checkpoint
            )

        # ---- per-row gate vectors ----------------------------------------------------------
        tokens = [(lane % 4) * 2 + ((k // 4) * 8 + k % 2) for k in range(32)]
        ks_vals = cumprod_vals = [sG[t, 1, g_idx] for t in tokens]
        if cutlass.const_expr(self.raw_inputs):
            stage = wait_epoch(self.barrier_ptr("k_norms"), KQ_STAGES, epoch)
            ks_vals = [c * params.sNorm[t, stage] for c, t in zip(cumprod_vals, tokens)]
        last_cs = sG[B_T - 1, 0, g_idx]
        cs_vals = [sG[t, 0, g_idx] for t in tokens]
        decay_scale = []
        for k in cutlass.range_constexpr(0, 32, 2):
            d0, d1 = fadd2(last_cs, last_cs, -cs_vals[k], -cs_vals[k + 1])
            decay_scale.append(cute.math.exp2(d0, fastmath=True))
            decay_scale.append(cute.math.exp2(d1, fastmath=True))
        gh.release()

        # ---- Y = V - fp16(KS * exp2(g)) ------------------------------------------------------
        # With a state, the restage's wait fenced the TMEM accesses that follow.
        skip = "both" if valid_state else "before"
        reason = BOTH_FENCES_COVERED if valid_state else BEFORE_FENCE_COVERED
        vh = v.wait(skip_fence=skip, reason=reason)
        vh.access(read=True)  # the raw ldmatrix reads below: the fence check rejects a release_fence=() override
        v_frag = self.load_v_fragment(params, vh.index, frag)
        if cutlass.const_expr(valid_state):
            kh = cg1.wait()  # KS
            tmem.access("cg1", read=True)
            for half in cutlass.range_constexpr(dv_halves):
                ks = load_tmem(lane_half(cg1_tile, half))
                for j in cutlass.range_constexpr(16):
                    s0, s1 = fmul2(ks[2 * j], ks[2 * j + 1], ks_vals[2 * j], ks_vals[2 * j + 1])
                    v_frag[half][j] = sub_f16x2(v_frag[half][j], fp32_to_fp16(s0, s1, dtype=dtype), dtype=dtype)
            kh.release()  # U(c) overwrites KS after Y is published (§7 item 4)
        # The U input of c - 1 was read by O(c - 1), done before KV(c - 1) (§7 item 5).
        yh = slot0.acquire()
        tmem.access("slot0", write=True)
        for half in cutlass.range_constexpr(dv_halves):
            store_tmem(lane_half(slot0_tile, half), v_frag[half])
        yh.commit()

        # ---- QS *= exp2(g) * scale, in place ---------------------------------------------
        if cutlass.const_expr(valid_state):
            qh = qs.wait()
            tmem.access("qs", read=True)
            q_vecs = [load_tmem(lane_half(qs_tile, half)) for half in range(dv_halves)]
            scaled_h = qs_scaled.acquire()
            tmem.access("qs", write=True)
            for half in cutlass.range_constexpr(dv_halves):
                scaled = []
                for j in cutlass.range_constexpr(16):
                    p0, p1 = fmul2(
                        q_vecs[half][2 * j],
                        q_vecs[half][2 * j + 1],
                        cumprod_vals[2 * j],
                        cumprod_vals[2 * j + 1],
                    )
                    s0, s1 = fmul2(p0, p1, params.scale, params.scale)
                    scaled += [s0, s1]
                store_tmem(lane_half(qs_tile, half), scaled)
            scaled_h.commit()
            qh.release()  # the O GEMM accumulates after qs_scaled

        # ---- U and decayed U ---------------------------------------------------------------
        uh = cg1.wait()  # U
        tmem.access("cg1", read=True)
        vh.release()
        u_vecs = [load_tmem(lane_half(cg1_tile, half)) for half in range(dv_halves)]
        uh.release()  # KS(c + 1) follows the next fp16 S (§7 item 4)
        ui = slot0.acquire()
        tmem.access("slot0", write=True)  # Y was read: the U GEMM signalled cg1 (§7 item 5)
        for half in cutlass.range_constexpr(dv_halves):
            store_tmem(lane_half(slot0_tile, half), pack_operand(u_vecs[half], dtype))
        ui.commit()
        dh = slot1.acquire()
        tmem.access("slot1", write=True)  # KV(c - 1) read it before signalling state (§7 6)
        for half in cutlass.range_constexpr(dv_halves):
            u = u_vecs[half]
            decayed = []
            for j in cutlass.range_constexpr(16):
                decayed += fmul2(u[2 * j], u[2 * j + 1], decay_scale[2 * j], decay_scale[2 * j + 1])
            store_tmem(lane_half(slot1_tile, half), pack_operand(decayed, dtype))
        dh.commit()

        # ---- O: TMEM -> swizzled SMEM for the TMA store ------------------------------------
        qs, o_regs = self.read_o(qs, tmem, qs_tile)
        if cutlass.const_expr(self.raw_inputs):
            stage = wait_epoch(self.barrier_ptr("q_norms"), KQ_STAGES, epoch)
            nq = [params.sNorm[B_T + t, stage] for t in tokens]
            for regs in o_regs:
                for j in cutlass.range_constexpr(0, 32, 2):
                    regs[j], regs[j + 1] = fmul2(regs[j], regs[j + 1], nq[j], nq[j + 1])
        o = self.write_o(params, o, o_regs, frag, state_active)
        return gate, v, state, qs, cg1, (state_in, slot0, slot1, qs_scaled), o

    @cute.jit
    def vo_fragment(self, me):
        """``(row, column, segment)`` of this thread's ldmatrix/stmatrix fragment in the
        swizzled 64-token V and O tiles (the 16x128b TMEM layout of their transposes)."""
        tid = me.tid
        v_o_row = tid % 8 + (tid // 16 % 2) * 8
        if cutlass.const_expr(self.d_v == 128):
            o_col_base = (tid // 32 % 2) * 32
            v_o_segment = (tid // 64) * (B_T * 64)
        else:
            o_col_base = (tid // 32) * 16
            v_o_segment = 0
        v_o_col = o_col_base + (tid // 8 % 2) * 8
        return v_o_row, v_o_col, v_o_segment

    @cute.jit
    def load_v_fragment(self, params: PrefillParams, v_index, frag):
        """This thread's 16-bit V^T words of V stage ``v_index`` (16 per 64 value columns)."""
        v_o_row, v_o_col, v_o_segment = frag
        v_stage = params.sV.iterator.toint() + v_index * (B_T * self.d_v * 2)
        v_frag = []
        for half in cutlass.range_constexpr(self.d_v // 64):
            words = []
            for block in cutlass.range_constexpr(4):
                row = v_o_row + block * 16
                off = v_o_segment + row * 64 + swizzle_xor_128b(row, v_o_col + half * 16)
                words += ldmatrix(v_stage + off * 2, 4, trans=True)
            v_frag.append(words)
        return v_frag

    @cute.jit
    def restage_state(
        self,
        params: PrefillParams,
        state,
        state_in,
        tmem,
        wait_state: cutlass.Constexpr[bool],
        tmem_warp,
        decays,
        row_valid,
        checkpoint,
    ):
        """Stage the 16-bit S the state GEMMs read, then rescale S in place by the product of the
        scalar factors ``decays`` (``exp2(g[63])``, applied in order), after the previous
        chunk's KV GEMM when ``wait_state``. Returns ``(state, state_in)``."""
        dtype = self.io_dtype
        state_tmem = tmem_tile(tmem, "state", tmem_warp, self.d_k)
        if cutlass.const_expr(wait_state):
            sh = state.wait()
        tmem.access("state", read=True)
        self.store_chunk_checkpoint(params, checkpoint, state_tmem, row_valid)
        # 16 value rows per warp at d_v 64 (16x256b, 64 columns per copy and one operand
        # store), 32 at d_v 128 (32x32b, 32 columns per copy).
        rows, columns = (16, 64) if self.d_v == 64 else (32, 32)
        state_rows = cute.local_tile(state_tmem, (self.d_k, rows), (0, 0))
        operand = tmem_tile(tmem, "state_in", tmem_warp, self.d_k // 2, Int32)
        vals = load_tmem(state_rows, columns)
        si = state_in.acquire()
        tmem.access("state_in", write=True)  # KS/QS(c - 1) read it before KV(c - 1) (§7 7)
        store_operand(cute.local_tile(operand, (self.d_k // 2, rows), (0, 0)), vals, dtype, None if rows == 16 else 32)
        si.commit()
        tmem.access("state", write=True)
        per = columns * rows // 32
        for b in cutlass.range_constexpr(self.d_k // columns):
            scaled = vals[b * per : (b + 1) * per]
            for decay in decays:
                scaled = scale_pairs(scaled, decay)
            store_tmem(cute.local_tile(state_rows, (columns, rows), (b, 0)), scaled)
        # The KV GEMM accumulates S only after the decayed U, published after this (§7 8).
        cute.arch.fence_view_async_tmem_store()
        if cutlass.const_expr(wait_state):
            sh.release()
        return state, state_in

    @cute.jit
    def read_o(self, qs, tmem, qs_tile):
        """Wait for the O GEMM and load this thread's FP32 O^T (``[half][value]``, the 16x256b
        fragments of TMEM ``qs``). Returns ``(qs, o_regs)``."""
        oh = qs.wait()  # O
        tmem.access("qs", read=True)
        o_regs = [load_tmem(lane_half(qs_tile, half)) for half in range(self.d_v // 64)]
        cute.arch.fence_view_async_tmem_load()
        oh.release()  # QS(c + 1) follows the next fp16 S (§7 item 3)
        return qs, o_regs

    @cute.jit
    def write_o(self, params: PrefillParams, o, o_regs, frag, state_active):
        """Stmatrix the FP32 ``o_regs`` (from ``read_o``) as 16-bit O into the swizzled O tile
        for the store warp, zeros on a paged null route. Returns ``o``."""
        dtype = self.io_dtype
        dv_halves = self.d_v // 64
        v_o_row, v_o_col, v_o_segment = frag
        if cutlass.const_expr(self.paged_state):
            # Null-route padding may hold NaNs: select, never multiply, to emit zeros.
            o_regs = [[x if state_active else Float32(0.0) for x in regs] for regs in o_regs]
        ob = o.acquire(skip_fence="after", reason=AFTER_FENCE_COVERED)
        if cutlass.const_expr("O" in self.smem_plan.buffers):
            ob.access(write=True)
        o_stage = params.sO.iterator.toint()
        for half in cutlass.range_constexpr(dv_halves):
            for block in cutlass.range_constexpr(4):
                pack = [
                    fp32_to_fp16(
                        o_regs[half][8 * block + 2 * j],
                        o_regs[half][8 * block + 2 * j + 1],
                        dtype=dtype,
                    )
                    for j in range(4)
                ]
                row = v_o_row + block * 16
                off = v_o_segment + row * 64 + swizzle_xor_128b(row, v_o_col + half * 16)
                stmatrix(o_stage + off * 2, pack, trans=True)
        ob.commit()
        return o

    # ---- store warp --------------------------------------------------------------------

    @role(warps=11, regs=24)
    @cute.jit
    def store(self, params: PrefillParams, *, o: Consumer, ticket: Consumer, work: WorkCursor, me: Local):
        while work.valid:
            unit, _, _ = work.item
            o, ticket = self.store_unit(params, unit, o, ticket, me)
            work.advance()
        bulk_wait_group(0)
        return o, ticket, work

    @cute.jit
    def store_unit(self, params: PrefillParams, unit, o, ticket, me):
        total = params.work_count[0]
        tile = unit
        while tile < total:
            item = WorkItem(params.work_items, tile)
            o = self.store_item(params, o, item, me)
            tile, ticket = self.next_tile(ticket)
        return o, ticket

    @cute.jit
    def store_item(self, params: PrefillParams, o, item, me):
        """TMA-store the staged O chunks of one item from ``write_start`` on."""
        head_o, v_offset = self.head(item.head)
        moves_rows = item.write_end > item.compute_start
        (desc,) = segment_descriptors((params.o_store,), item.batch_end, item.head, moves_rows)
        for chunk in cutlass.range(item.compute_start, item.write_end, unroll=1):
            with o.consume() as h:
                if chunk >= item.write_start:  # warm-up chunks stage O but store nothing
                    boxes = stage_boxes(params.sO, 0, params.box_layout)
                    if cutlass.const_expr("O" in self.smem_plan.buffers):
                        h.access(read=True, by="tma")
                    ragged_store_boxes(
                        params.o_store,
                        boxes,
                        chunk_rows(item.batch_start, item.batch_end, chunk, B_T),
                        (head_o,),
                        desc,
                        v_offset // BOX,
                    )
                    bulk_commit_group()
                    bulk_wait_group(0, read=True)
        return o

    # ---- kernel and entry point --------------------------------------------------------

    @cute.kernel
    def kernel(
        self,
        q_load,
        k_load,
        v_load,
        o_store,
        tma_tinv,
        mTinv,
        box_layout,
        gate,
        beta,
        raw_inputs,
        state_in,
        state_out,
        routes,
        has_initial_state,
        checkpoints,
        cu_seqlens,
        work_items,
        work_count,
        scheduler,
        scale,
        q_ratio,
        k_ratio,
        v_ratio,
        units,
        gate_layout,
        beta_layout,
        o_layout,
        kq_layout,
        tinv_layout,
        a_layout,
        v_layout,
        bound,
        skip,
        out_gate,
        pre_gate_out,
        gated_out,
    ):
        # The prologue that writes the item table and zeroes the claim counter precedes this
        # launch (programmatic dependent launch).
        cute.arch.griddepcontrol_wait()
        # GDN keeps O before KQ and the barriers; Mamba2 binds O to its handoff channel.
        declared = self.smem_plan.buffers
        lead = SmemAllocator()
        sO = None
        if cutlass.const_expr("O" not in declared):
            sO = lead.allocate_tensor(self.io_dtype, o_layout, byte_alignment=1024)
        sKQ = lead.allocate_tensor(self.io_dtype, kq_layout, byte_alignment=1024)
        layouts = {
            name: layout
            for name, layout in (
                ("Ticket", cute.make_layout((1, TICKET_STAGES))),
                ("Gate", gate_layout),
                ("O", o_layout),
                ("Tinv", tinv_layout),
                ("A", a_layout),
                ("V", v_layout),
                ("Beta", beta_layout),
            )
            if name in declared
        }
        if cutlass.const_expr(self.raw_inputs):
            layouts["Norm"] = cute.make_layout((2 * B_T, KQ_STAGES))
        self.begin_roles(work=bound, layouts=layouts)
        if cutlass.const_expr("O" in declared):
            sO = self.buffer("O")
        params = PrefillParams(
            q_load=q_load,
            k_load=k_load,
            v_load=v_load,
            o_store=o_store,
            tma_tinv=tma_tinv,
            mTinv=mTinv,
            box_layout=box_layout,
            gate=gate,
            beta=beta,
            raw_inputs=raw_inputs,
            state_in=state_in,
            state_out=state_out,
            checkpoints=checkpoints,
            routes=routes,
            cu_seqlens=cu_seqlens,
            has_initial_state=has_initial_state,
            work_items=work_items,
            work_count=work_count,
            scheduler=scheduler,
            sGate=self.buffer("Gate"),
            sBeta=self.buffer("Beta") if "Beta" in declared else None,
            sNorm=self.buffer("Norm") if self.raw_inputs else None,
            sO=sO,
            sKQ=sKQ,
            sTinv=self.buffer("Tinv") if "Tinv" in declared else None,
            sA=self.buffer("A"),
            sV=self.buffer("V"),
            scale=scale,
            q_ratio=q_ratio,
            k_ratio=k_ratio,
            v_ratio=v_ratio,
            units=units,
            skip=skip,
            out_gate=out_gate,
            pre_gate_out=pre_gate_out,
            gated_out=gated_out,
        )
        self.run_roles(params)

    @cute.jit
    def __call__(
        self,
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        gate: cute.Tensor,
        beta: cute.Tensor | None,
        o: cute.Tensor,
        state_in: cute.Tensor | None,
        state_out: cute.Tensor | None,
        tinv: cute.Tensor | None,
        work_items: cute.Tensor,
        work_count: cute.Tensor,
        scheduler: cute.Tensor,
        tma_slots: cute.Tensor,
        scale: Float32,
        max_ctas: Int32,
        stream: cuda.CUstream,
    ):
        self.launch(
            q,
            k,
            v,
            gate,
            beta,
            o,
            state_in,
            state_out,
            None,
            None,
            tinv,
            work_items,
            work_count,
            scheduler,
            tma_slots,
            scale,
            max_ctas,
            stream,
        )

    @cute.jit
    def launch(
        self,
        q: cute.Tensor,  # (tokens, q heads, d_k)
        k: cute.Tensor,
        v: cute.Tensor,  # (tokens, v heads, d_v * tiles_per_head)
        gate: cute.Tensor,  # (tokens, heads) fp32, or bf16 with ``raw_inputs``
        beta: cute.Tensor | None,  # compute: (tokens, heads), as gate
        o: cute.Tensor,  # (tokens, heads, d_v * tiles_per_head)
        state_in: cute.Tensor | None,  # (sequences, heads, d_v * tiles_per_head, d_k)
        state_out: cute.Tensor | None,
        routes: cute.Tensor | None,  # per-sequence pool routes: paged seeds and checkpoint publication
        has_initial_state: cute.Tensor | None,
        tinv: cute.Tensor | None,  # gmem: (tinv rows, heads, 64, 64)
        work_items: cute.Tensor,
        work_count: cute.Tensor,
        scheduler: cute.Tensor,
        tma_slots: cute.Tensor,  # (>= op.tma_slot_rows(heads_out), 16) int64
        scale: Float32,
        max_ctas: Int32,
        stream: cuda.CUstream,
        checkpoints: CheckpointTensors | None = None,
        cu_seqlens: cute.Tensor | None = None,
        raw_inputs: RawInputs | None = None,
        skip: cute.Tensor | None = None,  # Mamba2: (heads, d_v * tiles_per_head) fp32
        out_gate: cute.Tensor | None = None,  # Mamba2: (tokens, heads, d_v * tiles_per_head)
        pre_gate_out: cute.Tensor | None = None,  # Mamba2: FP32 residual before the z gate
    ):
        """Launch on ``max_ctas`` CTAs after the item-table prologue; callable from another
        ``@cute.jit`` host, such as a fused launch bundle. Chain checkpoints and boundary commits
        use ``cu_seqlens`` to find each piece's sequence. Checkpoints also read its ``routes`` entry."""
        needs_sequences = self.chain_commit or (checkpoints is not None and not self.paged_state)
        assert not needs_sequences or cu_seqlens is not None, "chain checkpoints and commits require cu_seqlens"
        io = self.io_dtype
        heads_out = Int32(gate.shape[1]) * self.tiles_per_head
        box_layout = swizzled_box(io, B_T, 64)
        load = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)

        q_load, k_load, v_load = make_ragged_tmas(load, (q, k, v), box_layout, tma_slots, heads_out)
        gated_out = o if cutlass.const_expr(self.stores_gated_output) else None
        o_store = None
        if cutlass.const_expr(gated_out is None):
            (o_store,) = make_ragged_tmas(
                cpasync.CopyBulkTensorTileS2GOp(),
                (o,),
                box_layout,
                tma_slots,
                heads_out,
                first_index=3,
            )
        tma_tinv, mTinv = None, None
        if cutlass.const_expr(tinv is not None):
            tinv_view = cute.make_tensor(tinv.iterator, cute.select(tinv.layout, mode=[2, 3, 1, 0]))
            tma_tinv, mTinv = cpasync.make_tiled_tma_atom(load, tinv_view, box_layout, (B_T, B_T))

        def state_view(t):  # (seq, heads, d_v, d_k) -> (d_v, d_k, heads, seq)
            if cutlass.const_expr(t is None):
                return None
            return cute.make_tensor(t.iterator, cute.select(t.layout, mode=[2, 3, 1, 0]))

        units = cutlass.max(max_ctas, 1)
        bound = self.work.bind((units, 1, 1))
        self.kernel.set_name_prefix(self.get_name())
        self.kernel(
            q_load,
            k_load,
            v_load,
            o_store,
            tma_tinv,
            mTinv,
            box_layout,
            gate,
            beta,
            raw_inputs,
            state_view(state_in),
            state_view(state_out),
            routes if cutlass.const_expr(self.paged_state or checkpoints is not None) else None,
            has_initial_state,
            checkpoints,
            cu_seqlens if cutlass.const_expr(needs_sequences) else None,
            work_items,
            work_count,
            scheduler,
            scale,
            heads_out // Int32(q.shape[1]),
            heads_out // Int32(k.shape[1]),
            heads_out // Int32(v.shape[1]),
            units,
            cute.make_layout((B_T, self.gate_fields, GATE_STAGES)),
            cute.make_layout((B_T, BETA_STAGES)),
            cute.make_layout((B_T * self.d_v, 1)),
            cute.make_layout((2 * B_T * self.d_k, KQ_STAGES)),
            cute.make_layout((B_T * B_T, TINV_STAGES)),
            cute.make_layout((B_T * B_T, self.a.n)),
            cute.make_layout((B_T * self.d_v, V_STAGES)),
            bound,
            skip,
            out_gate,
            pre_gate_out,
            gated_out,
        ).launch(**self.launch_config(bound), stream=stream, use_pdl=True)


@cute.jit
def decay_tile(sG, g_idx, rows, lane, mask_zero):
    """``exp2(g[row] - g[col])`` (``row >= col``, else zero) at the 16x256b accumulator
    fragment of 16-row bands ``rows`` (pairs of lo/hi rows) and this lane's columns."""
    cols = []
    for gi in cutlass.range_constexpr(8):
        for bi in cutlass.range_constexpr(2):
            cols.append(sG[(lane % 4) * 2 + gi * 8 + bi, 0, g_idx])
    row_cs = [sG[r, 0, g_idx] for r in rows]
    decay = []
    for u in cutlass.range_constexpr(len(rows) // 2):
        for k in cutlass.range_constexpr(32):
            hi = ((k // 2) % 2) == 1
            row = rows[2 * u + (1 if hi else 0)]
            col = (lane % 4) * 2 + ((k // 4) * 8 + k % 2)
            decay.append(
                cute.math.exp2(row_cs[2 * u + (1 if hi else 0)] - cols[(k // 4) * 2 + k % 2], fastmath=True)
                if row >= col
                else mask_zero
            )
    return decay


@cute.jit
def store_scaled(tile_addr, st_row, col0, vals, decay, factors, dtype: cutlass.Constexpr):
    """``vals * decay * factor`` (factor per value pair) as 16-bit, stmatrix into row ``st_row``
    of a swizzled 64 x 64 tile (the 16 x 64 band of one 16x256b fragment)."""
    pack = []
    for k in cutlass.range_constexpr(16):
        p0, p1 = fmul2(vals[2 * k], vals[2 * k + 1], decay[2 * k], decay[2 * k + 1])
        f = factors[k]
        v0, v1 = fmul2(p0, p1, f, f)
        pack.append(fp32_to_fp16(v0, v1, dtype=dtype))
    for c in cutlass.range_constexpr(B_T // 16):
        off = st_row * B_T + swizzle_xor_128b(st_row, col0 + c * 16)
        stmatrix(tile_addr + off * 2, pack[c * 4 : c * 4 + 4])


class GdnPrefillCompute(GdnPrefill):
    """Warmup/uncut/d_v-split prefill: the chunk inverse is built in compute group 0."""

    tinv_source = "compute"

    @role(warps=9, regs=24)
    @cute.jit
    def load(
        self,
        params: PrefillParams,
        *,
        kq: Producer,
        v: Producer,
        ticket: Producer,
        work: WorkCursor,
    ):
        while work.valid:
            unit, _, _ = work.item
            kq, v, _tinv, ticket = self.load_unit(params, unit, kq, v, None, ticket)
            work.advance()
        kq.tail()
        v.tail()
        cute.arch.griddepcontrol_launch_dependents()
        return kq, v, ticket, work

    @role(warps=8, regs=24)
    @cute.jit
    def gate_load(
        self,
        params: PrefillParams,
        *,
        gate: Producer,
        beta: Producer,
        ticket: Consumer,
        work: WorkCursor,
        me: Local,
    ):
        while work.valid:
            unit, _, _ = work.item
            gate, beta, ticket = self.gate_unit(params, unit, gate, beta, ticket, me.lane)
            work.advance()
        return gate, beta, ticket, work

    @role(warps=range(4), regs=224)
    @cute.jit
    def compute0(
        self,
        params: PrefillParams,
        *,
        gate: Consumer,
        beta: Consumer,
        cg0: Consumer,
        tinv: Producer,
        a: Producer,
        ticket: Consumer,
        work: WorkCursor,
        tmem: Tmem,
        me: Local,
    ):
        epoch = Int32(0)  # chunks finished
        while work.valid:
            unit, _, _ = work.item
            total = params.work_count[0]
            tile = unit
            while tile < total:
                item = WorkItem(params.work_items, tile)
                n_local = item.forward_chunks
                n_pairs = n_local // 2
                for pair in cutlass.range(n_pairs, unroll=1):
                    gate, beta, cg0, tinv, a = self.cg0_pair(
                        params, True, gate, beta, cg0, tinv, a, tmem, me, epoch + 2 * pair
                    )
                if n_local - n_pairs * 2 == 1:
                    gate, beta, cg0, tinv, a = self.cg0_pair(
                        params, False, gate, beta, cg0, tinv, a, tmem, me, epoch + 2 * n_pairs
                    )
                epoch += n_local
                tile, ticket = self.next_tile(ticket, skip_fence="before")
            work.advance()
        return gate, beta, cg0, tinv, a, ticket, work

    @cute.jit
    def cg0_pair(
        self,
        params: PrefillParams,
        have_m1: cutlass.Constexpr[bool],
        gate,
        beta,
        cg0,
        tinv,
        a,
        tmem,
        me,
        epoch,
    ):
        """One chunk pair: both KK epilogues, the pair inverse, the beta scaling and both A
        epilogues. Warp half ``h`` handles the KK rows of member ``h`` and the A rows of member
        ``1 - h`` (the KQ stages put them in the same TMEM lanes). ``have_m1`` False is an odd
        item's last chunk: half 0 does its KK, half 1 its A, warps 0-1 its inverse."""
        dtype = self.io_dtype
        warp, lane, tid = me.warp, me.lane, me.tid
        inverse_local_warp = warp % 2
        pair_half = warp // 2
        half_row_base = inverse_local_warp * 32
        store_row = warp * 16 + lane % 16
        store_col = (lane // 16) * 8
        store_row_frag = lane % 16
        mask_zero = opaque_f32_zero()
        cg0_tile = cg0_stages(tmem, me)
        sG, sB = params.sGate, params.sBeta
        do_a = have_m1 or pair_half == 1
        rows = (
            half_row_base + lane // 4,
            half_row_base + lane // 4 + 8,
            half_row_base + lane // 4 + 16,
            half_row_base + lane // 4 + 24,
        )

        g0 = gate.wait(skip_fence="both", reason=BOTH_FENCES_COVERED)
        g_idx0 = g0.index
        g_idx1 = g_idx0
        if cutlass.const_expr(have_m1):
            g1 = gate.wait(skip_fence="both", reason=BOTH_FENCES_COVERED)
            g_idx1 = g1.index
        kk_g = g_idx1 if pair_half == 1 else g_idx0
        a_g = g_idx0 if pair_half == 1 else g_idx1
        decay_kk = decay_tile(sG, kk_g, rows, lane, mask_zero)
        b0 = beta.wait(skip_fence="both", reason=BOTH_FENCES_COVERED)
        b_idx0 = b0.index
        b_idx1 = b_idx0
        if cutlass.const_expr(have_m1):
            b1 = beta.wait(skip_fence="both", reason=BOTH_FENCES_COVERED)
            b_idx1 = b1.index
        kk_b = b_idx1 if pair_half == 1 else b_idx0

        # ---- KK epilogue: M[i, j] = (K K^T)[i, j] * T[i, j] * beta[i] -----------------
        # Half 0 starts on member 0's accumulator while member 1's GEMM still runs; half 1
        # waits for member 1's (the MMA warp issues them in that order).
        tinv_base = params.sTinv.iterator.toint()
        c0 = cg0.wait(skip_fence="after", reason=AFTER_FENCE_COVERED)
        t0 = tinv.acquire(skip_fence="before", reason=BEFORE_FENCE_COVERED)
        t0.access(write=True, by="threads")
        t0.access(read=True, by="threads")
        t_addr0 = tinv_base + t0.index * TILE_BYTES
        if pair_half == 0:
            self.kk_epilogue(params, cg0_stage(cg0_tile, c0.index), t_addr0, decay_kk, me, tmem, 0, kk_b, epoch)
        c_idx1 = c0.index
        t_addr1 = t_addr0
        if cutlass.const_expr(have_m1):
            c1 = cg0.wait(skip_fence="after", reason=AFTER_FENCE_COVERED)
            t1 = tinv.acquire(skip_fence="before", reason=BEFORE_FENCE_COVERED)
            t1.access(write=True, by="threads")
            t1.access(read=True, by="threads")
            c_idx1 = c1.index
            t_addr1 = tinv_base + t1.index * TILE_BYTES
            if pair_half == 1:
                self.kk_epilogue(params, cg0_stage(cg0_tile, c1.index), t_addr1, decay_kk, me, tmem, 1, kk_b, epoch + 1)
        a_acc = c0.index if pair_half == 1 else c_idx1

        # ---- pair inverse: warps 0-1 own member 0, warps 2-3 member 1 ------------------
        inv_tile = t_addr1 if warp >= 2 else t_addr0
        do_inv = have_m1 or warp < 2
        ti = flat_smem_tile(self.io_dtype, inv_tile, B_T)
        barrier = self.inverse
        barrier.sync(aligned=True, skip_fence="after", reason=AFTER_FENCE_COVERED)
        if cutlass.const_expr(self.raw_inputs):
            for member in cutlass.range_constexpr(2 if have_m1 else 1):
                self.publish_k_norms(epoch + member)
        if do_inv:
            invert_diagonal_8x8(ti, (inverse_local_warp * 32 + lane) // 8, tid, B_T, dtype)
        barrier.sync(aligned=True, skip_fence="both", reason=BOTH_FENCES_COVERED)
        blockwise_8x8_to_16x16(flat_smem_tile(self.io_dtype, t_addr0, B_T), warp * 16, lane, B_T, dtype)
        if cutlass.const_expr(have_m1):
            blockwise_8x8_to_16x16(flat_smem_tile(self.io_dtype, t_addr1, B_T), warp * 16, lane, B_T, dtype)
        barrier.sync(aligned=True, skip_fence="both", reason=BOTH_FENCES_COVERED)
        if do_inv:
            blockwise_16x16_to_32x32(ti, inverse_local_warp * 32, lane, B_T, dtype)
        barrier.sync(aligned=True, skip_fence="both", reason=BOTH_FENCES_COVERED)
        if do_inv:
            blockwise_32x32_to_64x64(
                ti,
                inverse_local_warp,
                lane,
                self.inverse,
                B_T,
                dtype,
                skip_fence="both",
                reason=BOTH_FENCES_COVERED,
                aligned=have_m1,
            )
        else:  # meet the barrier inside the correction; repeating it would race warps 0-1
            self.inverse.sync(skip_fence="both", reason=BOTH_FENCES_COVERED)
        barrier.sync(aligned=True, skip_fence="before", reason=BEFORE_FENCE_COVERED)

        # ---- beta column scaling: Tinv[i, j] *= beta[j], member by member -------------
        self.scale_columns(sB, b_idx0, t_addr0, store_row, store_col, lane)
        t0.commit()  # fence.proxy.async, then the U GEMM may read it
        b0.release()
        if cutlass.const_expr(have_m1):
            self.scale_columns(sB, b_idx1, t_addr1, store_row, store_col, lane)
            t1.commit()
            b1.release()

        # ---- A epilogue (the other member): A = (Q K^T) * T * scale -------------------
        decay_a = decay_tile(sG, a_g, rows, lane, mask_zero)
        g0.release()
        if cutlass.const_expr(have_m1):
            g1.release()
        record_cg0_load(tmem)
        a_lo, a_hi = (load_tmem(lane_half(cg0_stage(cg0_tile, a_acc), h)) for h in range(2))
        c0.release()  # tcgen05.wait::ld first
        if cutlass.const_expr(have_m1):
            c1.release(skip_fence="before", reason=BEFORE_FENCE_COVERED)
        a0 = a.acquire(skip_fence="both", reason=BOTH_FENCES_COVERED)
        a0.access(write=True, by="threads")
        a_base = params.sA.iterator.toint()
        a_addr0 = a_base + a0.index * TILE_BYTES
        a_addr1 = a_addr0
        if cutlass.const_expr(have_m1):
            a1 = a.acquire(skip_fence="both", reason=BOTH_FENCES_COVERED)
            a1.access(write=True, by="threads")
            a_addr1 = a_base + a1.index * TILE_BYTES
        my_a = a_addr0 if pair_half == 1 else a_addr1
        if do_a:
            factors = [params.scale for _ in range(16)]
            for u in cutlass.range_constexpr(2):
                store_scaled(
                    my_a,
                    half_row_base + u * 16 + store_row_frag,
                    store_col,
                    a_hi if u == 1 else a_lo,
                    decay_a[u * 32 : u * 32 + 32],
                    factors,
                    dtype,
                )
        fence_async_shared()  # one fence covers both stages' stmatrix (commit_fence=())
        a0.commit()
        if cutlass.const_expr(have_m1):
            a1.commit()
        if cutlass.const_expr(self.raw_inputs):
            # One Q row per thread. They only scale O, so they follow the tiles the MMA warp waits for.
            member, row = tid // B_T, tid % B_T
            if have_m1 or member == 0:
                self.norm_row(params, epoch + member, (1 - member) * B_T + row, B_T + row)
            for i in cutlass.range_constexpr(2 if have_m1 else 1):
                self.publish_q_norms(epoch + i)
        return gate, beta, cg0, tinv, a

    @cute.jit
    def kk_epilogue(
        self,
        params: PrefillParams,
        kk,
        tile_addr,
        decay_kk,
        me,
        tmem,
        half: cutlass.Constexpr[int],
        b_idx,
        epoch,
    ):
        """This warp's 32 KK rows of one member (``kk``, its cg0 stage): TMEM -> scaled 16-bit ->
        swizzled tile. With raw inputs also writes the norms of the member's keys (its chunk is ``epoch``) and
        scales its beta stage ``b_idx`` by them, for the inverse's columns."""
        lane = me.lane
        half_row_base = (me.warp % 2) * 32
        kk_beta = [params.sBeta[half_row_base + lane // 4 + 8 * w, b_idx] for w in range(4)]
        (consumer,) = self.cg0.bound("consumer")
        record_cg0_load(tmem, warps=consumer[0].warps[2 * half : 2 * half + 2])
        kk_lo = load_tmem(lane_half(kk, 0))
        kk_hi = load_tmem(lane_half(kk, 1))
        cute.arch.fence_view_async_tmem_load()
        if cutlass.const_expr(self.raw_inputs):
            nk, owner = diagonal_inverse_norms(kk_lo, kk_hi, half_row_base, lane)
            cute.arch.sync_warp()  # every lane has read the betas that the owners overwrite
            if owner:
                for w in cutlass.range_constexpr(4):
                    row = half_row_base + lane // 4 + 8 * w
                    params.sBeta[row, b_idx] = kk_beta[w] * nk[w]
                    params.sNorm[row, epoch % KQ_STAGES] = nk[w]
            kk_beta = [b * n * n for b, n in zip(kk_beta, nk)]
        for u in cutlass.range_constexpr(2):
            factors = [kk_beta[2 * u + (k % 2)] for k in range(16)]
            store_scaled(
                tile_addr,
                half_row_base + u * 16 + lane % 16,
                (lane // 16) * 8,
                kk_hi if u == 1 else kk_lo,
                decay_kk[u * 32 : u * 32 + 32],
                factors,
                self.io_dtype,
            )

    @cute.jit
    def scale_columns(self, sB, b_idx, tile_addr, store_row, store_col, lane):
        """Scale column ``j`` of one inverted tile by ``beta[j]`` (ldmatrix -> stmatrix)."""
        dtype = self.io_dtype
        beta_col = [sB[(lane % 4) * 2 + ((k // 4) * 8 + k % 2), b_idx] for k in range(32)]
        frags = []
        for c in cutlass.range_constexpr(B_T // 16):
            off = store_row * B_T + swizzle_xor_128b(store_row, store_col + c * 16)
            frags += ldmatrix(tile_addr + off * 2, 4)
        pack = []
        for j in cutlass.range_constexpr(16):
            lo, hi = f16x2_to_f32(frags[j], dtype=dtype)
            s0, s1 = fmul2(lo, hi, beta_col[2 * j], beta_col[2 * j + 1])
            pack.append(fp32_to_fp16(s0, s1, dtype=dtype))
        for c in cutlass.range_constexpr(B_T // 16):
            off = store_row * B_T + swizzle_xor_128b(store_row, store_col + c * 16)
            stmatrix(tile_addr + off * 2, pack[c * 4 : c * 4 + 4])


@cute.jit
def cg0_stages(tmem, me):
    """This warp's tile of every cg0 stage: the KK and QK accumulators, one 64-token stage each."""
    # Not cg1_chunk's warp-uniform me.warp % 4: it measured 0.5% slower in this role.
    return tmem_tile(tmem, "cg0", me.tmem_row // 32, CG0_STAGES * B_T)


def cg0_stage(tile, index):
    """Stage ``index`` (runtime) of ``cg0_stages``."""
    return cute.local_tile(tile, (B_T, 32), (index, 0))


def record_cg0_load(tmem, *, warps=None, lanes=None):
    # A handle's dynamic ring index can select either plan slot, including across odd-length items.
    for slot in range(CG0_STAGES):
        tmem.access("cg0", slot, read=True, warps=warps, lanes=lanes)


class GdnPrefillGmem(GdnPrefill):
    """Chain prefill: the chunk-inverse tiles come from ``gdn_tinv`` through TMA."""

    tinv_source = "gmem"
    scales_scores = False  # FP16 Mamba2 also writes score scale factors in its gate stage.

    @role(warps=9, regs=24)
    @cute.jit
    def load(
        self,
        params: PrefillParams,
        *,
        kq: Producer,
        v: Producer,
        tinv: Producer,
        ticket: Producer,
        work: WorkCursor,
    ):
        while work.valid:
            unit, _, _ = work.item
            kq, v, tinv, ticket = self.load_unit(params, unit, kq, v, tinv, ticket)
            work.advance()
        kq.tail()
        v.tail()
        tinv.tail()
        cute.arch.griddepcontrol_launch_dependents()
        return kq, v, tinv, ticket, work

    @role(warps=8, regs=24)
    @cute.jit
    def gate_load(
        self,
        params: PrefillParams,
        *,
        gate: Producer,
        ticket: Consumer,
        work: WorkCursor,
        me: Local,
    ):
        while work.valid:
            unit, _, _ = work.item
            gate, _beta, ticket = self.gate_unit(params, unit, gate, None, ticket, me.lane)
            work.advance()
        return gate, ticket, work

    @role(warps=range(4), regs=224)
    @cute.jit
    def compute0(
        self,
        params: PrefillParams,
        *,
        gate: Consumer,
        cg0: Consumer,
        a: Producer,
        ticket: Consumer,
        work: WorkCursor,
        tmem: Tmem,
        me: Local,
    ):
        epoch = Int32(0)  # chunks finished
        while work.valid:
            unit, _, _ = work.item
            total = params.work_count[0]
            tile = unit
            while tile < total:
                item = WorkItem(params.work_items, tile)
                n_local = item.forward_chunks
                n_pairs = n_local // 2
                for pair in cutlass.range(n_pairs, unroll=1):
                    gate, cg0, a = self.a_pair(params, True, gate, cg0, a, tmem, me, epoch + 2 * pair)
                if n_local - n_pairs * 2 == 1:
                    gate, cg0, a = self.a_pair(params, False, gate, cg0, a, tmem, me, epoch + 2 * n_pairs)
                epoch += n_local
                tile, ticket = self.next_tile(ticket, skip_fence="before")
            work.advance()
        return gate, cg0, a, ticket, work

    @cute.jit
    def a_pair(self, params: PrefillParams, have_m1: cutlass.Constexpr[bool], gate, cg0, a, tmem, me, epoch):
        """A epilogues of a chunk pair (or of a lone last chunk): every warp stages 16 rows of
        each member's Q K^T (the M = 64 accumulator fills lanes 0-15 of each subpartition)."""
        warp, lane = me.warp, me.lane
        store_row = warp * 16 + lane % 16
        store_col = (lane // 16) * 8
        row_lo = warp * 16 + lane // 4
        mask_zero = opaque_f32_zero()
        cg0_tile = cg0_stages(tmem, me)
        g0 = gate.wait(skip_fence="both", reason=BOTH_FENCES_COVERED)
        g0.access(read=True, write=self.scales_scores)
        g_idx = [g0.index]
        if cutlass.const_expr(have_m1):
            g1 = gate.wait(skip_fence="both", reason=BOTH_FENCES_COVERED)
            g1.access(read=True, write=self.scales_scores)
            g_idx.append(g1.index)
        factors = [params.scale for _ in range(16)]
        rows = (row_lo, row_lo + 8)
        for member in cutlass.range_constexpr(2 if have_m1 else 1):
            decay = decay_tile(params.sGate, g_idx[member], rows, lane, mask_zero)
            if cutlass.const_expr(self.raw_inputs):
                # No KK GEMM: one row of K or Q per thread.
                wait_epoch(self.barrier_ptr("kq"), KQ_STAGES, epoch + member)
                self.norm_row(params, epoch + member, me.tid, (me.tid + member * B_T) % (2 * B_T))
                self.publish_k_norms(epoch + member)
                self.publish_q_norms(epoch + member)
            ch = cg0.wait()
            record_cg0_load(tmem, lanes=umma.m64_lanes)
            vals = load_tmem(lane_half(cg0_stage(cg0_tile, ch.index), 0))
            ch.release()  # tcgen05.wait::ld first
            ah = a.acquire(skip_fence="both", reason=BOTH_FENCES_COVERED)
            ah.access(write=True, by="threads")
            tile_addr = params.sA.iterator.toint() + ah.index * TILE_BYTES
            self.store_a(
                params,
                g_idx[member],
                rows,
                lane,
                mask_zero,
                tile_addr,
                store_row,
                store_col,
                vals,
                decay,
                factors,
            )
            fence_async_shared()
            ah.commit()
        g0.release()
        if cutlass.const_expr(have_m1):
            g1.release()
        return gate, cg0, a

    @cute.jit
    def store_a(
        self,
        params: PrefillParams,
        g_idx,
        rows,
        lane,
        mask_zero,
        tile_addr,
        store_row,
        store_col,
        vals,
        decay,
        factors,
    ):
        """Store one A tile band: the ``Q K^T`` fragment ``vals`` times its ``decay_tile``
        decays ``decay`` (of gate stage ``g_idx`` at ``rows``) and the per-pair ``factors``."""
        store_scaled(tile_addr, store_row, store_col, vals, decay, factors, self.io_dtype)


def bundle_hook(
    io_dtype,
    state_dtype,
    beta_dtype,
    *,
    num_sm: int,
    use_initial_state: bool,
    store_final_state: bool,
    tinv_source: str,
    d_k: int,
    d_v: int,
    tiles_per_head: int = 1,
    paged_state: bool = False,
    state_align: int = 16,
    commit_boundary: bool = False,
    raw_inputs: bool = False,
) -> tuple[GdnPrefill, int]:
    """``(op, num_sm)`` constexpr for the launch bundles: ``op.launch(..., Int32(num_sm),
    stream)`` inside their ``@cute.jit`` host. The compute variant takes only fp32 beta, unless raw."""
    if tinv_source not in TINV_SOURCES:
        raise ValueError(f"tinv_source must be one of {TINV_SOURCES}, got {tinv_source!r}")
    if tinv_source == "compute" and not raw_inputs and beta_dtype is not cutlass.Float32:
        raise TypeError(f"the GDN prefill takes fp32 beta, got {beta_dtype}")
    cls = GdnPrefillCompute if tinv_source == "compute" else GdnPrefillGmem
    op = cls(
        CUTE_NAMES[io_dtype],
        CUTE_NAMES[state_dtype],
        d_k,
        d_v,
        tiles_per_head,
        use_initial_state,
        store_final_state,
        paged_state,
        state_align,
        commit_boundary,
        raw_inputs,
    )
    return op, num_sm


@jit_cache
def compile_gdn_prefill(op: GdnPrefill):
    """Compile ``op`` for dynamic tokens, heads, sequences, tinv rows and table rows."""
    io = op.io_dtype
    state = CUTE_DTYPES[op.state_dtype_name]
    tokens, q_heads, k_heads, v_heads, heads, rows = (cute.sym_int() for _ in range(6))
    d_v = op.d_v * op.tiles_per_head
    compute = op.tinv_source == "compute"

    def qkv(h, d):  # head slices of fused projections: dynamic token and head strides
        return make_fake_strided_tensor(io, (tokens, h, d), stride_divisibility=8)

    def state_t():
        # Separate row extents: a chain-mode prefill reads piece states and stores sequences.
        return make_fake_strided_tensor(state, (cute.sym_int(), heads, d_v, op.d_k), stride_divisibility=4)

    i32 = cutlass.Int32
    return compile_tvm_ffi(
        op,
        qkv(q_heads, op.d_k),
        qkv(k_heads, op.d_k),
        qkv(v_heads, d_v),
        make_fake_strided_tensor(Float32, (tokens, heads), contiguous_dim=None),
        make_fake_strided_tensor(Float32, (tokens, heads), contiguous_dim=None) if compute else None,
        qkv(heads, d_v),
        state_t() if op.use_initial_state else None,
        state_t() if op.store_final_state else None,
        None if compute else make_fake_strided_tensor(io, (cute.sym_int(), heads, B_T, B_T), stride_divisibility=8),
        make_fake_strided_tensor(i32, (rows, WORK_ITEM_FIELDS), contiguous_dim=None),
        make_fake_strided_tensor(i32, (1,)),
        make_fake_strided_tensor(i32, (2,)),
        make_fake_tma_slots(),
        Float32(1.0),
        Int32(1),
        name=op.get_name(),
    )


def gdn_prefill(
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
    tinv_source: str = "compute",
    tiles_per_head: int = 1,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Uncut GDN prefill of packed ``q/k [T, HK, D]``, ``v [T, H, DV]``, natural-log ``gate``
    and ``beta [T, H]`` (fp32). ``tinv_source="gmem"`` runs ``gdn_tinv`` first and needs an
    initial state (the chain's contract). Builds the work table on the host: for tests and
    standalone use; the launch bundles (``bundles``) launch it after the work-table
    prologue in ``work_tables``."""
    from .gdn_tinv import gdn_tinv

    if q.dtype not in (torch.float16, torch.bfloat16) or k.dtype != q.dtype or v.dtype != q.dtype:
        raise TypeError("q, k and v must share a 16-bit dtype")
    if gate.dtype != torch.float32 or beta.dtype != torch.float32:
        raise TypeError("gate and beta must be fp32")
    if tinv_source == "gmem" and (initial_state is None or tiles_per_head != 1):
        raise ValueError("the gmem prefill takes an initial state and no d_v split")
    tokens, _, d_k = q.shape
    heads, d_v = gate.shape[1], v.shape[2]
    num_seqs = cu_seqlens.shape[0] - 1
    o = torch.empty(tokens, heads, d_v, dtype=q.dtype, device=q.device)
    state_dtype = initial_state.dtype if initial_state is not None else torch.float32
    final = None
    if output_final_state:
        final = (
            initial_state.clone()
            if initial_state is not None
            else torch.zeros(num_seqs, heads, d_v, d_k, dtype=torch.float32, device=q.device)
        )
    tinv = None
    if tinv_source == "gmem":
        rows = chunk_series_rows(tokens, num_seqs, B_T)
        tinv = torch.empty(rows, heads, B_T, B_T, dtype=q.dtype, device=q.device)
        row_table = torch.empty(rows, 4, dtype=torch.int32, device=q.device)
        gdn_tinv(k, gate, beta, cu_seqlens, tinv, row_table, torch.empty_like(cu_seqlens[:1]))
    work_items, work_count = uncut_work_items(cu_seqlens, heads, tiles_per_head, b_t=B_T, dstate_dst=False)
    scheduler = torch.zeros(2, dtype=torch.int32, device=q.device)
    cls = GdnPrefillCompute if tinv_source == "compute" else GdnPrefillGmem
    op = cls(
        TORCH_NAMES[q.dtype],
        TORCH_NAMES[state_dtype],
        d_k,
        d_v // tiles_per_head,
        tiles_per_head,
        initial_state is not None,
        output_final_state,
        False,
    )
    fn = compile_gdn_prefill(op)
    _, sms = op.work.launch_args(q.device)
    fn(
        q,
        k,
        v,
        gate,
        beta if tinv_source == "compute" else None,
        o,
        initial_state,
        final,
        tinv,
        work_items,
        work_count,
        scheduler,
        new_tma_slots(op.tma_slot_rows(heads), q.device),
        scale,
        sms,
    )
    return o, final
