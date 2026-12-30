# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Written by Attention Gym in 2026 on the roles of gdn_prefill (itself derived from cudnn-frontend
# v1.30.0, python/cudnn/linear_attention/frost/kernel/gdn_prefill_f16.py).

"""Chunked Mamba2 (SSD) prefill (forward) for the SM100 family, on the GDN prefill roles.

Per head ``h`` with B/C group ``g``, the ``[P, N]`` state follows
``S <- exp(dt A) S + dt outer(x, B)`` and the output reads ``y = S C``: GDN with ``q = C``,
``k = B``, ``v = x``, the natural-log gate ``dt * A``, scale 1 and no delta correction. Per
chunk ``c`` (64 tokens) of a work item, with ``g`` the in-chunk cumulative log2 gate::

    A   = C B^T * exp2(g[i] - g[j]) * dt[j]       (i >= j), FP32 until the MMA pack
    O   = (C S^T) * exp2(g) + A x                 S: the d_v x d_k state entering the chunk
    y   = (O + D x) * silu(z)                     FP32, then one rounding (D and z optional)
    S  <- S * exp2(g[63]) + (dt * x * exp2(g[63] - g))^T B

As in the Triton kernels, ``dt`` scales the score tile before its 16-bit rounding, so the O
GEMM reads ``x`` unrounded; only the state write scales ``x``, by the FP32 weight
``dt * exp2(g[63] - g)`` (``write_weights``; Triton's non-steep chunks). An FP16 score
band whose maximum does not fit is divided by a power of two before packing. The same factor
scales its QS seed, then the O accumulator is unscaled before the skip, gate and output cast.

Decays apply to FP32 values (the state, QS, the decayed writes and the A accumulator) without
early underflow: the state's ``exp2(g[63])`` always splits into normal factors
(``exp2_factors``, the Triton ``scale_by_exp2`` split), and a steep chunk (``is_steep``:
``g`` and the chunk start span more than 126) splits every in-chunk decay as well; other
chunks keep one ``exp2`` per decay, which is then exact. The guarantees assume finite log2
gate sums: a gate whose log2 overflows to ``-inf`` (a hard reset such as ``dt A = -3e38``)
gives ``-inf - -inf``, NaN, as in the Triton kernels.

Mamba2 drops GDN's KK epilogue, chunk inverse, ``KS`` and ``U = Tinv Y`` GEMMs and their
``cg1`` TMEM region, and the beta ring. The gate warp stages ``dt``, chunk metadata (decay span,
score scales, ``WRITE_SPLIT``), and write weights in ``GATE_DT/META/WRITE``. Everything else is
``GdnPrefill``'s: the item table and ticket claims, ragged Q/K/V loads and O stores, the
``Q K^T`` (M = 64) GEMM and A epilogue of ``GdnPrefillGmem``'s compute group 0, the state
seeding, paged routes and final state of ``GdnPrefill.cg1_unit``. Shapes: ``d_k = N`` and
``d_v = P`` in {64, 128} (``d_v`` 128 optionally as two 64-column tiles per head), grouped B/C
through the Q/K head ratio, FP16/BF16 inputs, FP32 (or BF16 paged) state.

Roles: compute0 (warps 0-3), compute1 (4-7), gate_load (8), load (9), mma (10). The ungated
store uses warp 11; for gated 16-bit stores warp 11 is idle and warps 12-19 store. The gated
constructor reserves registers for those eight stores. Managed channels::

    ticket    2  Warps load -> compute0, compute1, gate_load, mma, store    1 per item
    kq        4  Tma load -> raw mma         [B;C] / [C;B] by chunk parity  1 per chunk
    v         2  Tma load -> compute1        x                              1 per chunk
    gate      3  gate_load -> compute0, compute1   g, exp2(g), dt, span,    1 per chunk
                                                    write weights
    cg0       2  Umma mma -> compute0        C B^T accumulator (TMEM)       1 per chunk
    a         3  compute0 -> mma             A tiles                        1 per chunk
    o         1  compute1 -> store           staged O (TMA store)           1 per chunk

For a gated 16-bit output the same O ring carries ``O + D*x`` in FP32 shared memory.
Eight store warps (12-19) consume that tile, read ``z`` and vector-store the gated result.
Only training also writes the optional FP32 pre-gate residual. The gate warp prefetches
upcoming ``z`` rows into L2; this is a cache hint, not a handoff. No TMEM or asynchronous
copy participates in this epilogue.

One-way TMEM handoffs (``Ring(1, ..., empty=False)``: later handoffs order reuse instead of
a dedicated EMPTY return, as in ``gdn_prefill``)::

    state      mma -> compute1   KV GEMM done (S)     1 per chunk
    qs         mma -> compute1   QS, then O done      2 per chunk with a state, else 1
    qs_scaled  compute1 -> mma   QS rescaled          1 per chunk with a state
    state_in   compute1 -> mma   16-bit S staged      1 per chunk with a state
    slot0      compute1 -> mma   x staged             1 per chunk
    slot1      compute1 -> mma   decayed dt * x       1 per chunk

Reuse proofs (MMAs complete in issue order): compute1 restages ``state_in`` and rewrites
``slot0``/``slot1`` of chunk ``c`` only after waiting ``state`` of ``c - 1``, whose KV GEMM
follows the QS, O and KV GEMMs that read them; for an item's first chunk the previous item's
final-state wait gives the same order. The MMA warp writes ``qs`` (QS of ``c + 1``) only after
``state_in`` of ``c + 1``, which compute1 publishes after reading O of ``c``.

TMEM (columns): state ``d_k``, qs 64, state_in ``d_k / 2``, cg0 2 x 64, slot0 32, slot1 32.
"""

import math

import cutlass
from cuda.bindings import driver as cuda
from cutlass import Float32, Int32, cute

from attn_gym.warpdrive import (
    AFTER_FENCE_COVERED,
    BEFORE_FENCE_COVERED,
    Consumer,
    Local,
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
from attn_gym.warpdrive.primitives.ragged_tma import make_fake_tma_slots

from . import umma
from .common import CUTE_DTYPES, DSTATE_DST, WORK_ITEM_FIELDS, resolve_paged_state
from .gate_scan import chunk_log2_cumsum
from .gdn_prefill import (
    A_STAGES,
    CG0_STAGES,
    GATE_STAGES,
    KQ_STAGES,
    TICKET_STAGES,
    V_STAGES,
    GdnPrefillGmem,
    PrefillParams,
)
from .mamba2_decay import (
    NO_DT_LIMIT,
    SCAN_B_T,
    decay_span,
    exp2_factors,
    exp2_third,
    fp16_tile_scale,
    is_steep,
    raw_gate64,
    step_name_suffix,
    write_weights,
)
from .ptx import (
    f16x2_to_f32,
    ffma2,
    fmul2,
    fp32_to_fp16,
    shfl_idx,
    stmatrix,
    swizzle_xor_128b,
)
from .tmem_tiles import lane_half, load_tmem, store_tmem, tmem_tile, warp_tile
from .work_item import WorkItem

# Extra gate fields: per-token dt and chunk metadata. Its first two words hold the decay
# span and valid row count; the next four pairs hold (down, up) for FP16's 16-row score bands.
# The last field holds each token's state write weight, applied three times where the
# metadata's WRITE_SPLIT flag is set (``write_weights``).
GATE_DT, GATE_META, GATE_WRITE = 2, 3, 4
SCORE_SCALES = 2
WRITE_SPLIT = SCORE_SCALES + 2 * (SCAN_B_T // 16)


class Mamba2Prefill(GdnPrefillGmem):
    """Mamba2 output scan on GDN's load/MMA schedule, without the chunk inverse.

    The gated store reads its gate from global memory; ungated output uses the
    ordinary store schedule. See the module docstring for the role and buffer lifetimes.
    """

    tinv_source = "none"
    gate_fields = 5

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
        *,
        has_skip: bool = False,
        has_out_gate: bool = False,
        save_pre_gate: bool = False,
        raw_dt: bool = False,
        dt_softplus: bool = False,
        dt_limit: tuple[float, float] = NO_DT_LIMIT,
        has_dt_bias: bool = False,
        save_dt: bool = False,
        implicit_first_state: bool = False,
    ):
        if not raw_dt and (dt_softplus or dt_limit != NO_DT_LIMIT or has_dt_bias or save_dt):
            raise ValueError("step transforms and a saved step require raw dt")
        self.raw_dt, self.dt_softplus, self.dt_limit = raw_dt, dt_softplus, dt_limit
        self.has_dt_bias, self.save_dt = has_dt_bias, save_dt
        if save_pre_gate and (not has_out_gate or paged_state):
            raise ValueError("saving the pre-gate residual requires a dense, 16-bit gated output")
        self.save_pre_gate = save_pre_gate
        if implicit_first_state and not use_initial_state:
            # The stateless peel already starts every item without an accumulator; marking
            # later pieces as continuations would accumulate into uninitialized TMEM.
            raise ValueError("implicit_first_state requires use_initial_state")
        self.implicit_first_state = implicit_first_state
        self.stores_gated_output = has_out_gate
        if self.stores_gated_output:
            # Paged stores carry a route predicate. Move eight registers/thread from compute0
            # to keep the BF16 N=128, P=64 store role off the stack at the same CTA residency.
            p64 = (d_k, d_v, tiles_per_head) == (128, 64, 1)
            paged_p64 = paged_state and dtype_name == "bf16" and p64
            self.roles = {
                "compute0": RoleConfig(range(4), 136 if paged_p64 else 144),
                "compute1": RoleConfig(range(4, 8), 208),
                "store": RoleConfig(range(12, 20), 56 if paged_p64 else 48),
            }
            if p64 and not paged_state:
                # The dense N=128, P=64 split leaves 8 registers/thread for the service warps,
                # where the gate warp prepares every write weight (measured faster).
                for name, warp in (("gate_load", 8), ("load", 9), ("mma", 10)):
                    self.roles[name] = RoleConfig(warp, 32)
        self.has_skip = has_skip
        super().__init__(
            dtype_name,
            state_dtype_name,
            d_k,
            d_v,
            tiles_per_head,
            use_initial_state,
            store_final_state,
            paged_state,
            state_align,
        )

    def name_stem(self) -> str:
        return (
            "mamba2_prefill"
            + "_skip" * self.has_skip
            + "_gate" * self.stores_gated_output
            + "_savepre" * self.save_pre_gate
            + "_rawdt" * self.raw_dt
            + step_name_suffix(self.has_dt_bias, self.dt_softplus, self.dt_limit, self.save_dt)
            + "_implicit" * self.implicit_first_state
        )

    @property
    def scales_scores(self) -> bool:
        return self.io_dtype is cutlass.Float16

    def declare_protocol(self):
        d_k, d_v = self.d_k, self.d_v
        plan = self.smem_plan = SmemPlan()
        ticket_buf = plan.buffer("Ticket", Int32)
        # KQ precedes the layer's barriers. Keep the aligned O stage after the A and V tiles.
        gate_buf = plan.buffer("Gate", Float32, align=128)
        a_buf = plan.buffer("A", self.io_dtype, align=1024)
        v_buf = plan.buffer("V", self.io_dtype, align=1024)
        o_buf = plan.buffer("O", Float32 if self.stores_gated_output else self.io_dtype, align=1024)
        self.ticket = Ring(TICKET_STAGES, Warps, Warps, buffer=ticket_buf)
        # The MMA warp drives kq's consumer side raw, as in GdnPrefill (GdnPrefill.lookahead).
        self.kq = Ring(
            KQ_STAGES,
            Tma(2 * SCAN_B_T * d_k * 2),
            external="consumer",
            override={"empty_counts": 1},
        )
        # compute1 releases the stage right after its generic ldmatrix reads, with the
        # default smem_async release fence ordering the next TMA refill.
        self.v = Ring(V_STAGES, Tma(SCAN_B_T * d_v * 2), Threads, buffer=v_buf)
        self.gate = Ring(GATE_STAGES, Threads, Threads, buffer=gate_buf)
        self.a = Ring(A_STAGES, Threads, Umma, commit_fence=(), buffer=a_buf)
        self.cg0 = Ring(CG0_STAGES, Umma, Threads, release_fence="tmem_load")
        # Gated output passes between threads; only the ungated TMA store needs an async-proxy fence.
        self.o = Ring(
            1, Threads, Threads, commit_fence=None if self.stores_gated_output else "smem_async", buffer=o_buf
        )
        self.state = Ring(1, Umma, Threads, empty=False)  # KV GEMM done: S (TMEM)
        self.qs = Ring(1, Umma, Threads, empty=False)  # QS, then O GEMM done (qs TMEM)
        self.qs_scaled = Ring(1, Threads, Umma, empty=False, commit_fence="tmem_store")
        self.state_in = Ring(1, Threads, Umma, empty=False, commit_fence="tmem_store")
        self.slot0 = Ring(1, Threads, Umma, empty=False, commit_fence="tmem_store")
        self.slot1 = Ring(1, Threads, Umma, empty=False, commit_fence="tmem_store")
        self.tmem_plan = (
            TmemPlan()
            .region("state", d_k)
            .region("qs", SCAN_B_T)
            .region("state_in", d_k // 2)
            .region("cg0", SCAN_B_T, CG0_STAGES)
            .region("slot0", SCAN_B_T // 2)
            .region("slot1", SCAN_B_T // 2)
        )
        self.work = WorkStream(schedule=OneShot(grid="1d"))

    @cute.jit
    def __call__(
        self,
        c: cute.Tensor,
        b: cute.Tensor,
        x: cute.Tensor,
        gate: cute.Tensor,
        dt: cute.Tensor,
        y: cute.Tensor,
        state_in: cute.Tensor | None,
        state_out: cute.Tensor | None,
        work_items: cute.Tensor,
        work_count: cute.Tensor,
        scheduler: cute.Tensor,
        tma_slots: cute.Tensor,
        skip: cute.Tensor | None,
        out_gate: cute.Tensor | None,
        pre_gate_out: cute.Tensor | None,
        max_ctas: Int32,
        stream: cuda.CUstream,
    ):
        """Standalone launch (the PTX checks): ``GdnPrefill.launch`` with ``q = c``, ``k = b``,
        ``v = x``, ``beta = dt``, scale 1 and the optional skip and gate."""
        self.launch(
            c,
            b,
            x,
            gate,
            dt,
            y,
            state_in,
            state_out,
            None,
            None,
            None,
            work_items,
            work_count,
            scheduler,
            tma_slots,
            Float32(1.0),
            max_ctas,
            stream,
            skip=skip,
            out_gate=out_gate,
            pre_gate_out=pre_gate_out,
        )

    # ---- load and gate warps -----------------------------------------------------------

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
        ticket: Consumer,
        work: WorkCursor,
        me: Local,
    ):
        while work.valid:
            unit, _, _ = work.item
            if cutlass.const_expr(self.raw_dt):
                gate, ticket = self.raw_gate_unit(params, unit, gate, ticket, me.lane)
            else:
                gate, _, ticket = self.gate_unit(params, unit, gate, None, ticket, me.lane)
            work.advance()
        return gate, ticket, work

    @cute.jit
    def raw_gate_unit(self, params: PrefillParams, unit, gate, ticket, lane):
        # The raw ABI uses the gate slot for raw dt and the beta slot for (A, bias, step out).
        a, dt_bias, _ = params.beta
        total = params.work_count[0]
        tile = unit
        while tile < total:
            item = WorkItem(params.work_items, tile)
            head, v_offset = self.head(item.head)
            rate = a[head]
            bias = dt_bias[head] if cutlass.const_expr(self.has_dt_bias) else Float32(0.0)
            for chunk in cutlass.range(item.compute_start, item.write_end, unroll=1):
                # Only the writing interval and first value tile own the optional step tape.
                write_dt = False
                if cutlass.const_expr(self.save_dt):
                    write_dt = (v_offset == 0) & (chunk >= item.write_start)
                gate, _ = self.gate_chunk(
                    params, gate, None, lane, head, item.batch_start + chunk * SCAN_B_T,
                    item.batch_end, rate, bias, write_dt,
                )  # fmt: skip
            tile, ticket = self.next_tile(ticket)
        return gate, ticket

    @cute.jit
    def gate_chunk(
        self, params: PrefillParams, gate, beta, lane, head_o, chunk_offset, batch_end,
        rate=None, bias=None, write_dt=False,
    ):  # fmt: skip
        """Stage the transformed step, its cumulative log2 gate and exp2, the chunk's decay
        span, and the FP16 valid-row count. Mamba2 does not use the separate beta ring."""
        if cutlass.const_expr(self.stores_gated_output and self.tiles_per_head == 1):
            # One L2 line per 64-channel stripe, a few gate stages ahead of the epilogue.
            for i in cutlass.range_constexpr(SCAN_B_T // 32):
                tok = cutlass.min(chunk_offset + i * 32 + lane, batch_end - 1)
                for stripe in cutlass.range_constexpr(self.d_v // 64):
                    ptr = params.out_gate[tok, head_o, None].iterator + stripe * 64
                    cute.arch.prefetch(ptr.llvm_ptr, cache_level="L2")
        if cutlass.const_expr(self.raw_dt):
            toks, steps, dt, g = raw_gate64(
                params.gate, rate, bias, chunk_offset, batch_end, head_o, lane,
                self.dt_softplus, self.dt_limit,
            )  # fmt: skip
            if cutlass.const_expr(self.save_dt):
                for t, v in zip(toks, steps):
                    if write_dt & (t < batch_end):
                        params.beta[2][t, head_o] = v
        else:
            g = chunk_log2_cumsum(params.gate, head_o, chunk_offset, batch_end, lane)
            # Tokens past the sequence end take dt = 0: their x tiles may hold the next sequence.
            toks = [chunk_offset + lane + 32 * col for col in range(2)]
            dt = [params.beta[cutlass.min(t, batch_end - 1), head_o] if t < batch_end else Float32(0.0) for t in toks]
        span = decay_span(g)
        steep = is_steep(span)
        last = shfl_idx(g[1], 31)
        weights, split = write_weights(dt, [last - v for v in g])
        with gate.produce() as gh:
            stage = gh.view(write=True)
            for col in cutlass.range_constexpr(2):
                pos = lane + 32 * col
                stage[pos, 0] = g[col]
                stage[pos, GATE_DT] = dt[col]
                stage[pos, GATE_WRITE] = weights[col]
                # A steep chunk's QS decays apply as three equal factors (split_exp2).
                cumprod = Float32(0.0)
                if steep:
                    cumprod = exp2_third(g[col])
                else:
                    cumprod = cute.math.exp2(g[col], fastmath=True)
                stage[pos, 1] = cumprod
            if lane == 0:
                stage[0, GATE_META] = span
                stage[WRITE_SPLIT, GATE_META] = split.to(Float32)
                if cutlass.const_expr(self.scales_scores):
                    valid = cutlass.min(SCAN_B_T, batch_end - chunk_offset)
                    stage[1, GATE_META] = valid.to(Float32)
        return gate, beta

    # ---- MMA warp ----------------------------------------------------------------------

    @cute.jit
    def mma_unit(
        self,
        params: PrefillParams,
        unit,
        cg0,
        a,
        accumulators,
        state_in,
        slot0,
        slot1,
        qs_scaled,
        ticket,
        issued,
        done,
        tmem,
    ):
        """Every item of this CTA: per chunk the QS (with a state), O and KV GEMMs, with the
        ``C B^T`` GEMMs two chunks ahead (``GdnPrefill.lookahead``)."""
        state, qs = accumulators
        descs = self._mma_descs()
        box = (SCAN_B_T * 64 * 2) >> 4
        seg = (2 * SCAN_B_T * 64 * 2) >> 4
        steps = descs["q_k"].steps_per_subtile
        a_seg = steps * descs["state_k"].tmem_advance_A
        kq_base = params.sKQ.iterator.toint()
        kq_stage_bytes = 2 * SCAN_B_T * self.d_k * 2
        kq_empty = self.barrier_ptr("kq") + KQ_STAGES
        total = params.work_count[0]
        tile = unit
        while tile < total:
            item = WorkItem(params.work_items, tile)
            n_local = item.forward_chunks
            if cutlass.const_expr(self.implicit_first_state):
                # Only chain-source rows use DSTATE_DST as the first-piece marker.
                first_piece = params.work_items[tile, DSTATE_DST] >= 0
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
                    accumulate = cutlass.Boolean(have_state)
                    if cutlass.const_expr(self.implicit_first_state):
                        # A first piece has no written seed row. Overwrite rather than
                        # accumulate the possibly uninitialized fragment on its first chunk.
                        accumulate = (local > 0) | ~first_piece
                    kq_idx = done % KQ_STAGES  # filled: its lookahead GEMM waited for it
                    kq_stage = kq_base + kq_idx * kq_stage_bytes
                    k_off = member * box
                    base_desc = umma.smem_desc(kq_stage, 16, 8 * 128, umma.SWIZZLE_128B)
                    desc_q = umma.desc_opaque(base_desc + (box - k_off))
                    desc_k_trans = umma.desc_opaque(
                        umma.smem_desc(kq_stage, 2 * SCAN_B_T * 128, 8 * 128, umma.SWIZZLE_128B) + k_off
                    )
                    if member == 1 and local + 2 < n_local:
                        cg0, issued = self.lookahead(params, cg0, issued, 1, tmem)
                    if cutlass.const_expr(have_state):
                        # QS^T into qs. O(c - 1) there was read before this chunk's 16-bit S
                        # was staged.
                        sh = state_in.wait()
                        state_in_col = umma.mma_tmem_view(tmem, "state_in", self.d_v, read=True).toint()
                        qsh = qs.acquire()
                        qs_col = umma.mma_tmem_view(tmem, "qs", self.d_v, read=True, write=True).toint()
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
                        if cutlass.const_expr(self.scales_scores):
                            # QS completion also publishes compute0's score scales to compute1.
                            ah = a.wait()
                        qsh.commit()
                        # compute1 restages S only after this chunk's KV GEMM.
                        sh.release()
                    if member == 0 and local + 2 < n_local:
                        cg0, issued = self.lookahead(params, cg0, issued, 0, tmem)
                    # O^T (+)= U^T A^T on the rescaled QS^T.
                    if cutlass.const_expr(not (have_state and self.scales_scores)):
                        ah = a.wait(skip_fence="after", reason=AFTER_FENCE_COVERED)
                    desc_a = umma.desc_opaque(
                        umma.smem_desc(ah.view(read=True, by="umma").iterator.toint(), 16, 8 * 128, umma.SWIZZLE_128B)
                    )
                    if cutlass.const_expr(have_state):
                        qh = qs_scaled.wait(skip_fence="after", reason=AFTER_FENCE_COVERED)
                    uh = slot0.wait()
                    inp0_col = umma.mma_tmem_view(tmem, "slot0", self.d_v, read=True).toint()
                    oh = qs.acquire()
                    qs_col = umma.mma_tmem_view(tmem, "qs", self.d_v, read=True, write=True).toint()
                    for k in cutlass.range_constexpr(SCAN_B_T // 16):
                        umma.mma_ts_step(
                            descs["u_a"],
                            inp0_col,
                            desc_a,
                            qs_col,
                            k,
                            cutlass.Boolean(True) if k > 0 else accumulate,
                        )
                    ah.release()
                    oh.commit()
                    if cutlass.const_expr(have_state):
                        qh.release()  # the next QS follows the next 16-bit S
                    # The next U follows this chunk's KV GEMM, hence this O GEMM.
                    uh.release()
                    # S^T (+)= (decayed U)^T B. compute1 rescaled S before staging it.
                    dh = slot1.wait()
                    inp1_col = umma.mma_tmem_view(tmem, "slot1", self.d_v, read=True).toint()
                    kvh = state.acquire()
                    state_col = umma.mma_tmem_view(tmem, "state", self.d_v, read=True, write=True).toint()
                    for k in cutlass.range_constexpr(SCAN_B_T // 16):
                        umma.mma_ts_step(
                            descs["decay_u_k"],
                            inp1_col,
                            desc_k_trans,
                            state_col,
                            k,
                            cutlass.Boolean(True) if k > 0 else accumulate,
                        )
                    kvh.commit()
                    with cute.arch.elect_one():  # releases the KQ stage
                        cute.nvgpu.tcgen05.commit(kq_empty + kq_idx)
                    done = done + 1
                    # The next decayed U follows this chunk's KV GEMM.
                    dh.release()
            tile, ticket = self.next_tile(ticket)
        return cg0, a, (state, qs), state_in, slot0, slot1, qs_scaled, ticket, issued, done

    @role(warps=10, regs=24)
    @cute.jit
    def mma(
        self,
        params: PrefillParams,
        *,
        cg0: Producer,
        a: Consumer,
        state: Producer,
        qs: Producer,
        state_in: Consumer,
        slot0: Consumer,
        slot1: Consumer,
        qs_scaled: Consumer,
        ticket: Consumer,
        work: WorkCursor,
        tmem: Tmem,
    ):
        accumulators = (state, qs)
        issued = Int32(0)  # C B^T GEMMs issued: the epoch of kq's raw lookahead waits
        done = Int32(0)  # KV GEMMs issued: the epoch of kq's raw releases
        while work.valid:
            unit, _, _ = work.item
            (cg0, a, accumulators, state_in, slot0, slot1, qs_scaled, ticket, issued, done) = self.mma_unit(
                params,
                unit,
                cg0,
                a,
                accumulators,
                state_in,
                slot0,
                slot1,
                qs_scaled,
                ticket,
                issued,
                done,
                tmem,
            )
            work.advance()
        return cg0, a, *accumulators, state_in, slot0, slot1, qs_scaled, ticket, work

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
        while work.valid:
            unit, _, _ = work.item
            (gate, v, state, qs, _, operands, o), ticket, _ = self.cg1_unit(
                params, unit, (gate, v, state, qs, None, operands, o), ticket, tmem, me, Int32(0)
            )
            work.advance()
        return gate, v, state, qs, *operands, o, ticket, work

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
        rescale S, publish x, rescale QS, publish the decayed ``dt * x`` and stage
        ``O + D x``. For gated output the store role multiplies by ``silu(z)``. Returns the ends."""
        del epoch
        gate, v, state, qs, _, operands, o = ends
        state_in, slot0, slot1, qs_scaled = operands
        dtype = self.io_dtype
        lane = me.lane
        tmem_warp = me.warp % 4
        qs_tile = tmem_tile(tmem, "qs", tmem_warp, SCAN_B_T)
        lanes = umma.m64_lanes if self.d_v == 64 else None
        dv_halves = self.d_v // 64
        frag = self.vo_fragment(me)
        # Token (accumulator column) of value k of a 16x256b fragment; the 16x128b fragments of
        # V^T and the decayed writes pack values 2j and 2j + 1 into word j.
        cols = [(lane % 4) * 2 + ((k // 4) * 8 + k % 2) for k in range(32)]

        out_rows = self.out_rows(item, me)
        # Only a state restage without its own fenced state wait reads TMEM next.
        skip = None if valid_state and not wait_state else "after"
        gh = gate.wait(skip_fence=skip, reason=AFTER_FENCE_COVERED)
        stage = gh.view(read=True)
        last_cs = stage[SCAN_B_T - 1, 0]
        steep = is_steep(stage[0, GATE_META])
        if cutlass.const_expr(valid_state):
            state, state_in = self.restage_state(
                params,
                state,
                state_in,
                tmem,
                wait_state,
                tmem_warp,
                exp2_factors(last_cs),
                row_valid,
                checkpoint,
            )
        cumprod_vals = [stage[col, 1] for col in cols]
        weights = [stage[col, GATE_WRITE] for col in cols]
        split = stage[WRITE_SPLIT, GATE_META] != Float32(0.0)
        if cutlass.const_expr(not self.scales_scores):
            gh.release()

        # ---- x for the O GEMM (dt is in the A tiles), the state writes in FP32 -------------
        # BF16 released the gate already, fencing the restage. FP16 still holds it for O.
        skip = None if self.scales_scores else "before"
        vh = v.wait(skip_fence=skip, reason=BEFORE_FENCE_COVERED)
        vh.access(read=True, by="threads")
        x_words = self.load_v_fragment(params, vh.index, frag)
        vh.release()
        # x of c - 1 was read by O(c - 1), done before KV(c - 1) (module docstring).
        yh = slot0.acquire()
        slot0_tile = warp_tile(tmem.view("slot0", write=True, lanes=lanes), tmem_warp, SCAN_B_T // 2, Int32)
        for half in cutlass.range_constexpr(dv_halves):
            store_tmem(lane_half(slot0_tile, half), x_words[half])
        yh.commit()
        u_regs = [[Float32(0.0) for _ in range(dv_halves)] for _ in range(32)]
        for half in cutlass.range_constexpr(dv_halves):
            for j in cutlass.range_constexpr(16):
                x0, x1 = f16x2_to_f32(x_words[half][j], dtype=dtype)
                u_regs[2 * j][half], u_regs[2 * j + 1][half] = fmul2(x0, x1, weights[2 * j], weights[2 * j + 1])

        if cutlass.const_expr(valid_state):
            qs, qs_scaled = self.decay_qs(qs, qs_scaled, tmem, tmem_warp, cumprod_vals, steep, stage)
        dh = slot1.acquire()
        slot1_tile = warp_tile(tmem.view("slot1", write=True, lanes=lanes), tmem_warp, SCAN_B_T // 2, Int32)
        for half in cutlass.range_constexpr(dv_halves):
            u = [u_regs[k][half] for k in range(32)]
            if split:
                magnitudes = [cute.math.absf(w) for w in weights]
                store_tmem(lane_half(slot1_tile, half), pack_16bit(scaled(u, [magnitudes] * 2), dtype))
            else:
                store_tmem(lane_half(slot1_tile, half), pack_16bit(u, dtype))
        dh.commit()

        qs, o_regs = self.read_o(qs, tmem, qs_tile)
        if cutlass.const_expr(self.scales_scores):
            # O completion follows compute0's A publication even in the stateless peel, which
            # has no QS. Holding the gate stage prevents its metadata being reused until now.
            o_regs = scale_score_bands(o_regs, stage, up=True)
            gh.release()
        if cutlass.const_expr(self.has_skip):
            o_regs = self.add_skip(params, o_regs, x_words, out_rows)
        if cutlass.const_expr(self.stores_gated_output):
            _, rows = out_rows
            with o.produce() as oh:
                residual = oh.view(write=True)
                for half in cutlass.range_constexpr(self.d_v // 64):
                    for k in cutlass.range_constexpr(32):
                        col = rows[half][(k // 2) % 2] % self.d_v
                        residual[residual_offset(cols[k], col, self.d_v)] = o_regs[half][k]
        else:
            o = self.write_o(params, o, o_regs, frag, state_active)
        return gate, v, state, qs, None, (state_in, slot0, slot1, qs_scaled), o

    @cute.jit
    def store_gated(self, params, o, item, me):
        head, base_col = self.head(item.head)
        _, active, _, _ = resolve_paged_state(item.batch, params.routes, None)
        vectors = SCAN_B_T * self.d_v // (me.threads * 8)
        offsets = [(i * me.threads + me.tid) * 8 for i in range(vectors)]
        rows = [offset // self.d_v for offset in offsets]
        cols = [offset % self.d_v for offset in offsets]
        for chunk in cutlass.range(item.compute_start, item.write_end, unroll=1):
            tok0 = item.batch_start + chunk * SCAN_B_T
            z = []
            for row, col in zip(rows, cols):
                tok = cutlass.min(tok0 + row, item.batch_end - 1)
                z_ptr = params.out_gate[tok, head, None].iterator + base_col + col
                z.append(aligned_vec8(z_ptr).load().to(Float32))
            with o.consume() as oh:
                residual = oh.view(read=True)
                for i in cutlass.range_constexpr(vectors):
                    tok = tok0 + rows[i]
                    if (tok < item.batch_end) & (chunk >= item.write_start):
                        col = base_col + cols[i]
                        pre_ptr = residual.iterator + residual_offset(rows[i], cols[i], self.d_v)
                        pre = aligned_vec8(pre_ptr).load()
                        if cutlass.const_expr(self.save_pre_gate):
                            dst = params.pre_gate_out[tok, head, None].iterator + col
                            aligned_vec8(dst).store(pre)
                        y = cute.make_rmem_tensor(8, self.io_dtype)
                        for k in cutlass.range_constexpr(8):
                            value = gated_output(pre[k], z[i][k])
                            if cutlass.const_expr(self.paged_state):
                                # Select after gating: even a NaN gate on a null route emits zero.
                                value = value if active else Float32(0.0)
                            y[k] = value.to(self.io_dtype)
                        aligned_vec8(params.gated_out[tok, head, None].iterator + col).store(y.load())
        return o

    @cute.jit
    def store_item(self, params: PrefillParams, o, item, me):
        if cutlass.const_expr(self.stores_gated_output):
            o = self.store_gated(params, o, item, me)
        else:
            o = GdnPrefillGmem.store_item(self, params, o, item, me)
        return o

    @cute.jit
    def decay_qs(self, qs, qs_scaled, tmem, tmem_warp, cumprod_vals, steep, stage):
        """Wait for QS, rescale it in place by ``exp2(g)`` (``cumprod_vals``, which a steep
        chunk applies three times as ``exp2(g / 3)``) and publish ``qs_scaled``.
        Returns ``(qs, qs_scaled)``."""
        lanes = umma.m64_lanes if self.d_v == 64 else None
        qh = qs.wait()
        qs_read = warp_tile(tmem.view("qs", read=True, lanes=lanes), tmem_warp, SCAN_B_T)
        q_vecs = [load_tmem(lane_half(qs_read, half)) for half in range(self.d_v // 64)]
        scaled_h = qs_scaled.acquire()
        qs_write = warp_tile(tmem.view("qs", write=True, lanes=lanes), tmem_warp, SCAN_B_T)
        if steep:
            q_vecs = [scaled(vec, [cumprod_vals] * 3) for vec in q_vecs]
        else:
            q_vecs = [scaled(vec, [cumprod_vals]) for vec in q_vecs]
        if cutlass.const_expr(self.scales_scores):
            q_vecs = scale_score_bands(q_vecs, stage, up=False)
        for half in cutlass.range_constexpr(self.d_v // 64):
            store_tmem(lane_half(qs_write, half), q_vecs[half])
        scaled_h.commit()
        qh.release()  # the O GEMM accumulates after qs_scaled
        return qs, qs_scaled

    @cute.jit
    def out_rows(self, item, me):
        """``(gate head, [half][hi] value columns)`` of this thread's O^T accumulator values: a
        16x256b value k sits at lane row ``lane // 4 + 8 * ((k // 2) % 2)`` of its 16-row band."""
        head_o, v_offset = self.head(item.head)
        warp = me.tmem_row // 32
        first = v_offset + warp * (self.d_v // 4) + me.lane // 4
        return head_o, [[first + half * 16 + 8 * hi for hi in range(2)] for half in range(2)]

    @cute.jit
    def add_skip(self, params: PrefillParams, o_regs, x_words, out_rows):
        """Add D*x to the FP32 O^T fragment; ``x_words`` holds the packed 16-bit V^T."""
        head_o, rows = out_rows
        out = []
        for half in cutlass.range_constexpr(self.d_v // 64):
            vals = list(o_regs[half])
            skip = [params.skip[head_o, rows[half][hi]] for hi in range(2)]
            for j in cutlass.range_constexpr(16):
                x0, x1 = f16x2_to_f32(x_words[half][j], dtype=self.io_dtype)
                d = skip[j % 2]
                vals[2 * j], vals[2 * j + 1] = ffma2(x0, x1, d, d, vals[2 * j], vals[2 * j + 1])
            out.append(vals)
        return out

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
        """``GdnPrefillGmem.store_a`` times each column's step size ``dt[j]`` before the 16-bit
        rounding (the per-pair ``factors`` hold the scale, one for Mamba2); a steep chunk
        recomputes the decays as split factors. Entries above the diagonal select zero after
        the scaling in place of ``decay_tile``'s zero decays (``decay`` goes unused): those
        would turn an overflowing score into ``inf * 0 = NaN``, which the O GEMM carries into
        every output of its row."""
        sG = params.sGate
        col_dt = [sG[(lane % 4) * 2 + gi * 8 + bi, GATE_DT, g_idx] for gi in range(8) for bi in range(2)]
        dts = [col_dt[(k // 4) * 2 + k % 2] for k in range(32)]
        live = causal_live(rows, lane)
        log2_decays = log2_decay_tile(sG, g_idx, rows, lane)
        dtype = self.io_dtype
        scores = list(vals)
        if is_steep(sG[0, GATE_META, g_idx]):
            scores = scaled(vals, [*split_exp2(log2_decays), dts])
        else:
            decays = [cute.math.exp2(d, fastmath=True) for d in log2_decays]
            scores = scaled(vals, [decays, dts])
        if cutlass.const_expr(self.scales_scores):
            # A padded query can read the next sequence's C and must not set the band's scale.
            valid = sG[1, GATE_META, g_idx].to(Int32)
            live = [keep & (rows[(k // 2) % 2] < valid) for k, keep in enumerate(live)]
        scores = [v if keep else mask_zero for v, keep in zip(scores, live)]
        if cutlass.const_expr(self.scales_scores):
            max_abs = Float32(0.0)
            for v in scores:
                max_abs = cute.arch.fmax(max_abs, cute.math.absf(v))
            max_abs = cute.arch.warp_redux_sync(max_abs, "fmax")
            down, up = Float32(1.0), Float32(1.0)
            if max_abs > Float32(65504.0):
                down, up = fp16_tile_scale(max_abs)
                scores = scaled(scores, [[down] * len(scores)])
            if lane == 0:
                band = store_row // 16
                sG[SCORE_SCALES + 2 * band, GATE_META, g_idx] = down
                sG[SCORE_SCALES + 2 * band + 1, GATE_META, g_idx] = up
        pack = pack_16bit(scores, dtype)
        for c in cutlass.range_constexpr(SCAN_B_T // 16):
            off = store_row * SCAN_B_T + swizzle_xor_128b(store_row, store_col + c * 16)
            stmatrix(tile_addr + off * 2, pack[c * 4 : c * 4 + 4])


@cute.jit
def residual_offset(row, col, d_v: cutlass.Constexpr[int]):
    # compute1's four lane groups own different token pairs and the same eight value
    # channels. XOR the group into the bank so they store without conflicts; eight
    # neighboring channels stay contiguous for the store role's vector reads.
    return row * d_v + (col ^ (((row // 2) % 4) * 8))


@cute.jit
def aligned_vec8(ptr):
    return cute.make_tensor(cute.make_ptr(ptr.dtype, ptr.toint(), ptr.memspace, assumed_align=16), cute.make_layout(8))


@cute.jit
def gated_output(pre, z):
    """FP32 pre * silu(z), with the same normal-range split as triton.chunk_fwd.gated."""
    tail = z < -64.0
    shifted = z + Float32(64.0 * math.log(2.0)) if tail else z
    unscale = Float32(2.0**-64) if tail else Float32(1.0)
    sigmoid = cute.arch.rcp_approx(Float32(1.0) + cute.math.exp(-shifted, fastmath=True))
    return (pre * unscale) * (z * sigmoid)


@cute.jit
def split_exp2(log2_scales):
    """Per-value decays ``2**log2_scales`` for a steep chunk as three factor lists, all
    ``exp2_third``: one ``exp2`` per value, as in an ordinary chunk (three, as in
    ``exp2_factors``, measured slower on steep chunks)."""
    thirds = [exp2_third(e) for e in log2_scales]
    return [thirds, thirds, thirds]


@cute.jit
def causal_live(rows, lane):
    """Per value of this lane's 16x256b fragment of one 16-row band (``rows`` its lo/hi rows):
    whether it lies on or below the diagonal (``row >= col``)."""
    return [rows[(k // 2) % 2] >= (lane % 4) * 2 + (k // 4) * 8 + k % 2 for k in range(32)]


@cute.jit
def log2_decay_tile(sG, g_idx, rows, lane):
    """``decay_tile``'s exponents ``g[row] - g[col]`` of one 16-row band (``rows`` its lo/hi
    rows), unmasked: the store selects zero past the diagonal (``causal_live``)."""
    col_cs = [sG[(lane % 4) * 2 + gi * 8 + bi, 0, g_idx] for gi in range(8) for bi in range(2)]
    row_cs = [sG[row, 0, g_idx] for row in rows]
    return [row_cs[(k // 2) % 2] - col_cs[(k // 4) * 2 + k % 2] for k in range(32)]


@cute.jit
def scale_score_bands(vecs, stage, up: cutlass.Constexpr[bool]):
    """Scale QS down or O up for each 16-token band; eight consecutive values of the
    16x256b transposed fragment lie in one band. Ordinary bands skip the multiplies."""
    for band in cutlass.range_constexpr(SCAN_B_T // 16):
        scale = stage[SCORE_SCALES + 2 * band + int(up), GATE_META]
        if scale != Float32(1.0):
            for half in cutlass.range_constexpr(len(vecs)):
                for j in cutlass.range_constexpr(4):
                    k = 8 * band + 2 * j
                    vecs[half][k], vecs[half][k + 1] = fmul2(vecs[half][k], vecs[half][k + 1], scale, scale)
    return vecs


@cute.jit
def scaled(vals, factor_lists):
    """``vals`` times each per-value factor list of ``factor_lists`` in order (FP32 pairs)."""
    out = list(vals)
    for factors in factor_lists:
        for k in cutlass.range_constexpr(0, len(out), 2):
            out[k], out[k + 1] = fmul2(out[k], out[k + 1], factors[k], factors[k + 1])
    return out


@cute.jit
def pack_16bit(vals, dtype: cutlass.Constexpr):
    """FP32 ``vals`` as packed 16-bit pairs."""
    return [fp32_to_fp16(vals[2 * j], vals[2 * j + 1], dtype=dtype) for j in range(len(vals) // 2)]


@jit_cache
def compile_mamba2_prefill(op: Mamba2Prefill, *, opt_level: int | None = None):
    """Compile the piece scan for dynamic tokens, heads, sequences and table rows.

    The uncut driver instead compiles the scan and its planner in ``bundles.mamba2_forward``.
    """
    io = op.io_dtype
    state = CUTE_DTYPES[op.state_dtype_name]
    tokens, groups, heads, rows = (cute.sym_int() for _ in range(4))
    d_v = op.d_v * op.tiles_per_head

    def bcx(h, d, dtype=io):  # head slices of fused projections: dynamic token and head strides
        return make_fake_strided_tensor(dtype, (tokens, h, d), stride_divisibility=8)

    def state_t():
        return make_fake_strided_tensor(state, (cute.sym_int(), heads, d_v, op.d_k), stride_divisibility=4)

    def per_token():
        return make_fake_strided_tensor(Float32, (tokens, heads), contiguous_dim=None)

    @cute.jit
    def raw_host(
        c, b, x, raw, a, y, state_in, state_out, items, count, counter, slots,
        skip, z, pre, bias, step_out, max_ctas, stream,
    ):  # fmt: skip
        op(c, b, x, raw, (a, bias, step_out), y, state_in, state_out, items, count,
           counter, slots, skip, z, pre, max_ctas, stream)  # fmt: skip

    i32 = cutlass.Int32
    skip = make_fake_strided_tensor(Float32, (heads, d_v), contiguous_dim=None)
    extras = ()
    if op.raw_dt:
        extras = (
            make_fake_strided_tensor(Float32, (heads,)) if op.has_dt_bias else None,
            per_token() if op.save_dt else None,
        )
    return compile_tvm_ffi(
        raw_host if op.raw_dt else op,
        bcx(groups, op.d_k),  # C
        bcx(groups, op.d_k),  # B
        bcx(heads, d_v),  # x
        per_token(),  # dt * A, or raw dt
        make_fake_strided_tensor(Float32, (heads,)) if op.raw_dt else per_token(),  # A or dt
        bcx(heads, d_v),  # y
        state_t() if op.use_initial_state else None,
        state_t() if op.store_final_state else None,
        make_fake_strided_tensor(i32, (rows, WORK_ITEM_FIELDS), contiguous_dim=None),
        make_fake_strided_tensor(i32, (1,)),
        make_fake_strided_tensor(i32, (2,)),
        make_fake_tma_slots(),
        skip if op.has_skip else None,
        bcx(heads, d_v) if op.stores_gated_output else None,  # z
        bcx(heads, d_v, Float32) if op.save_pre_gate else None,
        *extras,
        Int32(1),
        name=op.get_name(),
        gpu_arch=get_compile_target().gpu_arch,
        opt_level=opt_level,
    )
