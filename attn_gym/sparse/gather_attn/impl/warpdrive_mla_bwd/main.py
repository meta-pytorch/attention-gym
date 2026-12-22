"""Native warpdrive 2-CTA sparse MLA backward main kernel (dP, S recompute, dS, dV, fused dK_rope).

Supports both non-deterministic (``ClusterLaunchControl(stages=1)``) and bitwise-deterministic
(``TilePersistent("x")`` + per-CTA private FP32 accumulator slices + ``build_smem_dup_chain`` +
``fence_acq_rel_cta()``) execution, recompute-P and load-P modes, ``D_rope in {0, 64}``,
``H in [1, 128]`` (with automatic Q-head padding and fused ``dK_rope`` for ``H <= 64 & recompute_p
& D_rope=64``), varlen and batched layouts, and arbitrary runtime ``top_k >= 1``.
"""

from __future__ import annotations

from dataclasses import dataclass

import cuda.bindings.driver as cuda
import cutlass
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass import Boolean, Float32, Int32, Int64, Uint32, const_expr, cute
from cutlass.cute.nvgpu import cpasync, tcgen05

from attn_gym.sparse.gather_attn.impl.warpdrive_mla_bwd.gather import (
    LOG2_E,
    CpAsyncGather2Cta,
    live_groups,
    load_index_clamped,
    make_compact_fake,
    make_strided_fake,
    pack_gqa_layout,
    qheads_first_tma_view,
    regroup_padded_qheads,
    reshape_acc_to_mn,
    scatter_fp32x4_2half,
    select_modes,
    sparse_mla_qhead_tile,
    tiled_copy_2d_by_threads,
    tiled_copy_2d_by_width,
    transpose_view,
    umma_gemm,
)
from attn_gym.sparse.gather_attn.impl.warpdrive_mla_fwd import resolve_varlen_kv_span
from attn_gym.warpdrive import (
    Barriers,
    ClusterLaunchControl,
    Consumer,
    CtaPair,
    Local,
    NamedBarrier,
    Producer,
    Raster,
    Ring,
    RoleConfig,
    SmemPlan,
    StageView,
    Threads,
    TilePersistent,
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
from attn_gym.warpdrive.cache import compile_tvm_ffi, get_compile_target, jit_cache
from attn_gym.warpdrive.compat import LayoutEnum
from attn_gym.warpdrive.primitives.gather_copy import (
    build_smem_dup_chain,
)


@dataclass(frozen=True)
class MainBwdParams:
    """Device-side bundle of GMEM/TMA tensors, tiled MMAs, SMEM buffers, scalars, and TMEM layouts."""

    # GMEM / TMA coordinate tensors
    mdO: cute.Tensor
    mV: cute.Tensor
    mdOt: cute.Tensor
    mQvt: cute.Tensor
    mP: cute.Tensor | None
    mdV: cute.Tensor
    mdS: cute.Tensor
    mIndexTopk: cute.Tensor
    mScaleP: cute.Tensor | None
    mdPsum: cute.Tensor
    mQvB: cute.Tensor | None
    mQr: cute.Tensor | None
    mKr: cute.Tensor | None
    mLseLog2: cute.Tensor | None
    mInvSum: cute.Tensor | None
    mQr2: cute.Tensor | None
    mdK: cute.Tensor | None
    mCuSeqlensQ: cute.Tensor | None
    mCuSeqlensK: cute.Tensor | None
    # TMA atoms
    tma_atom_dO: cute.CopyAtom
    tma_atom_dOt: cute.CopyAtom
    tma_atom_Qvt: cute.CopyAtom
    tma_atom_P: cute.CopyAtom | None
    tma_atom_QvB: cute.CopyAtom | None
    tma_atom_Qr: cute.CopyAtom | None
    tma_atom_Qr2: cute.CopyAtom | None
    tma_atom_dS: cute.CopyAtom
    # Tiled MMAs
    tiled_mma_VdO: cute.TiledMma
    tiled_mma_PtdOt: cute.TiledMma
    tiled_mma_dStQvt: cute.TiledMma
    tiled_mma_dKr: cute.TiledMma | None
    # SMEM buffers
    sV: cute.Tensor
    sDoStat: cute.Tensor
    sdO: cute.Tensor
    sdOt: cute.Tensor
    sQvt: cute.Tensor
    sP: cute.Tensor
    sPt: cute.Tensor
    sdS: cute.Tensor
    sdSt: cute.Tensor
    sdPsum: cute.Tensor
    sStats: cute.Tensor
    sBitmask: cute.Tensor | None
    sQr: cute.Tensor | None
    sKr: cute.Tensor | None
    sQr2: cute.Tensor | None
    sdV: cute.Tensor
    sEpiIdx: cute.Tensor | None
    sEpiDupInfo: cute.Tensor | None
    sEpiHasDup: cute.Tensor | None
    # Runtime scalars
    softmax_scale: Float32
    topk_length: Int32
    seqlen_q_static: Int32
    seqlen_k_static: Int32
    dv_worker_stride: Int64
    dk_worker_stride: Int64
    # Fake TMEM fragment layouts
    tdPtdP_layout: cute.Layout
    tdVtdV_layout: cute.Layout
    tdKrtdKr_layout: cute.Layout | None


class SparseMlaBwdMainKernel(WarpSpecialized):
    """2-CTA warp-specialized sparse MLA backward main kernel (dP, S recompute, dS, dV, fused dK_rope).

    Each ``CtaPair`` processes one query token (with ``tile_m`` Q-heads packed into the query
    mode: ``64`` for ``H <= 64``, ``128`` for ``H > 64``; heads ``>= H`` are OOB-zero-padded via
    TMA) across ``top_k // 128`` groups of 128 gathered keys:

    - **Key partitioning (M = 128):** CTA 0 (leader) owns the first 64 keys of each 128-key group
      (``n_block = 2 * g``) and CTA 1 (peer) owns the second 64 keys (``n_block = 2 * g + 1``).
      Each CTA gathers its 64 keys of ``V`` (in two 256-column splits of ``hdimv=512``) and
      optional ``K_rope`` (``hdim=64``) via ``cp.async`` and owns the matching 64-row TMEM slice
      for ``S^T``, ``dP^T``, ``dV``, and optional ``dK_rope``.
    - **Head / feature partitioning (B operands):** 2-CTA TMA-B splits ``dO``/``QvB``/``Q_rope``
      across the pair along head rows (``tile_m // 2`` per CTA) for ``S^T`` and ``dP^T``, and
      splits ``dO^T``/``Qv^T`` across the pair along each 256-column feature half (128 columns
      per CTA) for ``dV``. Only CTA 0 runs the ``mma`` role to issue paired 2-CTA UMMA tiles.
    - **Fused ``dK_rope``:** When ``H <= 64`` (``tile_m == 64``), ``recompute_p=True``, and
      ``hdim == 64`` outside per-occurrence mode, transposed ``Q_rope`` (``Qr2``) is held stationary and
      ``dK_rope = dS^T @ Q_rope`` is fused into the MMA and epilogue loops.
    - **Accumulation modes:** Non-deterministic mode uses ``ClusterLaunchControl(stages=1)`` and
      scatters FP32x4 updates into shared global ``dV``/``dK`` via relaxed GPU-scope ``red.add``.
      Deterministic mode uses ``TilePersistent("x")``, assigns each CTA a private ``dV``/``dK``
      slice (``2 * cluster_idx + cta_rank``), chains duplicate key indices within each 64-key
      tile via ``build_smem_dup_chain``, and orders writes with ``fence_acq_rel_cta()``. The
      alternative ``store_occurrences`` mode uses CLC to write one unmerged FP32 row per
      gather position for deterministic reduction in a later launch.
    """

    cluster = CtaPair()

    def __init__(
        self,
        dtype_cute: type,
        nheads: int,
        hdim: int,
        hdimv: int,
        is_causal: bool,
        recompute_p: bool,
        varlen: bool,
        deterministic: bool,
        has_bwd_stats: bool = False,
        store_occurrences: bool = False,
        index_dtype: type = Int32,
    ):
        assert hdim in (0, 64), f"expected hdim in (0, 64), got {hdim}"
        assert hdimv == 512, f"expected hdimv == 512, got {hdimv}"
        assert dtype_cute.width == 16, f"expected 16-bit dtype, got {dtype_cute}"
        assert index_dtype in (Int32, Int64), f"expected Int32 or Int64 index_dtype, got {index_dtype}"

        self.dtype_cute = dtype_cute
        self.index_dtype = index_dtype
        self.dtype_bits = dtype_cute.width
        self.nheads = nheads
        self.hdim = hdim
        self.hdimv = hdimv
        self.is_causal = is_causal
        self.recompute_p = recompute_p
        self.varlen = varlen
        self.deterministic = deterministic
        if store_occurrences and (deterministic or varlen or is_causal):
            raise ValueError("Per-occurrence dV storage requires fixed-length, noncausal CLC")
        self.store_occurrences = store_occurrences
        self.has_bwd_stats = bool(has_bwd_stats) and self.recompute_p

        self.has_rope = recompute_p and (hdim == 64)
        self.tile_m = sparse_mla_qhead_tile(nheads)
        self.tile_n = 64
        self.cluster_tile_n = 128
        self.num_hdimv_splits = 2
        self.pad_qheads = self.tile_m != nheads
        self.merged_dS = self.has_rope
        self.fuse_dk_rope = self.has_rope and (self.tile_m == 64) and not self.store_occurrences
        # At 128 heads, stream the B operand as 3 x 16 KiB rather than 2 x 32 KiB.
        # The remaining 16 KiB gives dV its own pair of 64x32 FP32 slabs; the loader
        # can refill dO without waiting for scatter. All 512 TMEM columns fit exactly.
        self.num_stages_dV = 3
        self.mux_parts = self.tile_m // 64
        self.mux_stages = 3 if self.tile_m == 128 else 2
        self.num_epi_stages_dV = 4 // self.mux_parts
        self.tile_dV = (self.tile_n, 32)

        # MMA tilers (2-CTA pair: cluster_tile_n = 128 keys)
        self.mma_tiler_VdO = (self.cluster_tile_n, self.tile_m, self.hdimv // self.num_hdimv_splits)
        self.mma_tiler_PtdOt = (self.cluster_tile_n, self.hdimv // self.num_hdimv_splits, self.tile_m)
        self.mma_tiler_dStQvt = (self.cluster_tile_n, self.hdimv // self.num_hdimv_splits, self.tile_m)
        self.mma_tiler_Kr = (self.cluster_tile_n, self.tile_m, self.hdim) if self.has_rope else None
        self.mma_tiler_dKr = (self.cluster_tile_n, self.hdim, self.tile_m) if self.fuse_dk_rope else None

        if self.tile_m == 128:
            # Direct stores need fewer epilogue registers; move that headroom to
            # the control and gather warps to avoid sm_107a spills at -O3.
            if not self.recompute_p:
                compute, epi, control, gather = 160, 136, 136, 80
            elif self.store_occurrences:
                compute, epi, control, gather = 224, 112, 88, 88
            elif self.deterministic and not self.has_rope:
                # The causal no-RoPE path also needs control headroom on sm_107a.
                compute, epi, control, gather = 224, 128, 80, 80
            else:
                compute, epi, control, gather = 224, 144, 64, 80
            self.roles = {
                "compute": RoleConfig(range(4), regs=compute),
                "epilogue": RoleConfig(range(4, 8), regs=epi),
                "load": RoleConfig(8, regs=control),
                "mma": RoleConfig(9, regs=control, cta="leader"),
                "relay": RoleConfig(11, regs=control),
                "cpasync_load": RoleConfig(range(12, 16), regs=gather),
            }

        # CLC can also write per-occurrence partials: each position is single-writer.
        if self.deterministic:
            self.work = WorkStream(mapping=Raster(), schedule=TilePersistent("x"))
        else:
            self.work = WorkStream(
                mapping=Raster(),
                schedule=ClusterLaunchControl(stages=1),
                scheduler_warp=10,
            )

        # Named barriers (IDs allocated automatically >= 3, avoiding TMEM IDs 1 & 2)
        self.compute_bar = NamedBarrier(128)
        self.epi_bar = NamedBarrier(128)
        self.gather_bar = NamedBarrier(128)

        # SMEM plan: keep small buffers at 16/128-B align so tile_m=128 recompute+rope+det fits <= 232448 B
        dt = dtype_cute
        plan = SmemPlan()
        dpsum_buf = plan.buffer("dpsum", Float32, align=128)
        stats_buf = plan.buffer("stats", Float32, align=128)
        bitmask_buf = plan.buffer("bitmask", Uint32, align=16) if self.recompute_p else None
        if self.deterministic:
            plan.buffer("epi_idx", Int32, align=16)
            plan.buffer("epi_dup", Int32, align=16)
            plan.buffer("epi_has_dup", Int32, align=16)

        v_buf = plan.buffer("V", dt, align=1024)
        do_stat_buf = plan.buffer("do_stat", dt, align=1024)
        mux_dot_buf = plan.buffer("mux_dot", dt, align=1024)
        mux_qvt_buf = plan.buffer("mux_qvt", dt, align=1024, overlaps=mux_dot_buf)
        mux_do_buf = plan.buffer("mux_do", dt, align=1024, overlaps=mux_dot_buf) if self.recompute_p else None
        plan.buffer("dv_stage", Float32, align=1024)

        p_buf = plan.buffer("P", dt, align=1024)
        pt_buf = plan.buffer("Pt", dt, align=1024, overlaps=p_buf)
        if self.merged_dS:
            ds_buf = plan.buffer("dS", dt, align=1024, overlaps=p_buf)
            dst_buf = plan.buffer("dSt", dt, align=1024, overlaps=p_buf)
        else:
            ds_buf = plan.buffer("dS", dt, align=1024)
            dst_buf = plan.buffer("dSt", dt, align=1024, overlaps=ds_buf)

        qr_buf = plan.buffer("Qr", dt, align=1024) if self.has_rope else None
        kr_buf = plan.buffer("Kr", dt, align=1024) if self.has_rope else None
        qr2_buf = plan.buffer("Qr2", dt, align=1024) if self.fuse_dk_rope else None
        self.smem_plan = plan

        # TMEM plan: dV ring, dP, optional S, optional fused dKr (all <= 512 cols)
        tmem_plan = (
            TmemPlan()
            .region("dV", (self.hdimv // self.num_hdimv_splits) // 2, self.num_stages_dV)
            .region("dP", self.tile_m // 2, 1)
        )
        if self.recompute_p:
            tmem_plan = tmem_plan.region("S", self.tile_m // 2, 1)
        if self.fuse_dk_rope:
            tmem_plan = tmem_plan.region("dKr", self.hdim // 2, 2)
        self.tmem_plan = tmem_plan

        # Per-CTA TMA transaction bytes (warpdrive multiplies by 2 on pair-scoped Tma->Umma channels)
        per_cta_do_bytes = (self.tile_m // 2) * (self.hdimv // self.num_hdimv_splits) * 2
        per_cta_qr_bytes = (self.tile_m // 2) * self.hdim * 2 * (2 if self.fuse_dk_rope else 1)

        # Channels (conditional TMA channels fall back to Warps when inactive to keep signatures fixed
        # without triggering unverified-TMA warnings)
        # cpasync_load writers wait and proxy-fence their generic SMEM writes before arriving on
        # v_cpasync/kr_cpasync; relay writes no SMEM data and only forwards pair-scoped signals.
        self.v = Ring(2, Warps, Umma, buffer=v_buf, commit_fence=())
        self.v_cpasync = Barriers(2, counts=[128, 128])
        self.do_stat = Ring(2, Tma(per_cta_do_bytes), Umma, buffer=do_stat_buf)
        mux_buffers = (
            {"dO": mux_do_buf, "dOt": mux_dot_buf, "Qvt": mux_qvt_buf}
            if self.recompute_p
            else {"dOt": mux_dot_buf, "Qvt": mux_qvt_buf}
        )
        self.mux = Ring(self.mux_stages, Tma(per_cta_do_bytes // self.mux_parts), Umma, buffer=mux_buffers)
        self.dpsum = Ring(1, Tma(self.tile_m * 4), Warps, buffer=dpsum_buf)
        self.stats = Ring(1, Tma(self.tile_m * 4), Warps, buffer=stats_buf)
        self.dpt = Ring(1, Umma, Threads, release_fence="tmem_load")
        self.pt = Ring(1, Threads, Umma, buffer=pt_buf, commit_fence="smem_async")
        self.dst = Ring(1, Threads, Umma, buffer=dst_buf, commit_fence="smem_async")
        self.dv = Ring(self.num_stages_dV, Umma, Threads, release_fence="tmem_load")

        if not self.recompute_p:
            self.p_in = Ring(1, Tma(self.tile_m * self.tile_n * 2), Warps, buffer=p_buf)
        else:
            self.p_in = Ring(1, Warps, Warps)

        self.st = Ring(1, Umma, Threads, release_fence="tmem_load")
        if self.recompute_p:
            self.bitmask = Ring(2, Threads, Threads, buffer=bitmask_buf)
        else:
            self.bitmask = Ring(1, Threads, Threads)

        if self.has_rope:
            self.kr = Ring(1, Warps, Umma, buffer=kr_buf, commit_fence=())
            qr_buffers = {"Qr": qr_buf, "Qr2": qr2_buf} if self.fuse_dk_rope else qr_buf
            self.qr = Ring(1, Tma(per_cta_qr_bytes), Umma, buffer=qr_buffers)
        else:
            self.kr = Ring(1, Warps, Umma)
            self.qr = Ring(1, Warps, Umma)
        self.kr_cpasync = Barriers(1, counts=[128])
        self.dkr = Ring(2, Umma, Threads, release_fence="tmem_load")

    @cute.jit
    def __call__(
        self,
        mdO: cute.Tensor,  # (b, s_q, h, dv) or (total_q, h, dv)
        mV: cute.Tensor,  # (b, s_k, 1, dv) or (total_k, 1, dv)
        mQv: cute.Tensor,  # == mdO
        mP: cute.Tensor | None,  # (b, s_q, h, padded_k) or (total_q, h, padded_k); load-P only
        mdV: cute.Tensor,  # mV shape, private worker slices, or (1, s_q * topk, 1, dv)
        mdS: cute.Tensor,  # (b, s_q, h, padded_k) or (total_q, h, padded_k)
        mIndexTopk: cute.Tensor,  # (b, s_q, topk) or (total_q, topk)
        softmax_scale: Float32,
        mScaleP: cute.Tensor | None,  # (b, s_q, padded_k//128, tile_m) or (total_q, padded_k//128, tile_m)
        mdPsum: cute.Tensor,  # (b, s_q, tile_m) or (total_q, tile_m)
        mQ: cute.Tensor | None,  # (b, s_q, h, d) or (total_q, h, d); recompute-P + rope
        mK: cute.Tensor | None,  # (b, s_k, 1, d) or (total_k, 1, d); recompute-P + rope
        mLseLog2: cute.Tensor | None,  # (b, s_q, tile_m) or (total_q, tile_m); recompute-P
        mInvSum: cute.Tensor | None,  # (b, s_q, h) or (total_q, h); recompute-P + bwd_stats
        mdK: cute.Tensor | None,  # == mK (or (2*W, ...) when det); fused dK_rope only
        mCuSeqlensQ: cute.Tensor | None,
        mCuSeqlensK: cute.Tensor | None,
        stream: cuda.CUstream,
    ):
        dtype = mdO.element_type
        dtype_dv = mdV.element_type

        num_det_clusters = Int32(1)
        dv_worker_stride = Int64(0)
        dk_worker_stride = Int64(0)
        if const_expr(self.deterministic):
            num_det_clusters = mdV.shape[0] // Int32(2)
            dv_worker_stride = Int64(mdV.stride[0])
            mdV = cute.make_tensor(mdV.iterator, cute.make_layout(mdV.shape[1:], stride=mdV.stride[1:]))
            if const_expr(self.fuse_dk_rope):
                dk_worker_stride = Int64(mdK.stride[0])
                mdK = cute.make_tensor(mdK.iterator, cute.make_layout(mdK.shape[1:], stride=mdK.stride[1:]))

        def _div_stride(mX):
            return (
                *(cute.assume(s, divby=128 // mX.element_type.width) for s in mX.stride[:-1]),
                mX.stride[-1],
            )

        mQv, mV, mdV, mdO, mP, mdS, mScaleP, mdPsum, mQ, mK, mLseLog2, mdK = [
            cute.make_tensor(mX.iterator, cute.make_layout(mX.shape, stride=_div_stride(mX)))
            if mX is not None
            else None
            for mX in (mQv, mV, mdV, mdO, mP, mdS, mScaleP, mdPsum, mQ, mK, mLseLog2, mdK)
        ]

        # Permute to (s, d, h, b) or (total, d, h)
        qo_perm = [0, 2, 1] if const_expr(self.varlen) else [1, 3, 2, 0]
        kv_perm = [0, 2, 1] if const_expr(self.varlen) else [1, 3, 2, 0]
        mQv, mdO, mP, mdS, mQ = [
            select_modes(mX, qo_perm) if mX is not None else None for mX in (mQv, mdO, mP, mdS, mQ)
        ]
        mV, mdV, mK, mdK = [select_modes(mX, kv_perm) if mX is not None else None for mX in (mV, mdV, mK, mdK)]
        if const_expr(mScaleP is not None):
            sp_perm = [0, 1, 2] if const_expr(self.varlen) else [1, 2, 3, 0]
            mScaleP = select_modes(mScaleP, sp_perm)
        dp_perm = [0, 1] if const_expr(self.varlen) else [1, 2, 0]
        mdPsum = select_modes(mdPsum, dp_perm)
        if const_expr(mLseLog2 is not None):
            mLseLog2 = select_modes(mLseLog2, dp_perm)
        topk_perm = [1, 0] if const_expr(self.varlen) else [2, 1, 0]
        mIndexTopk = select_modes(mIndexTopk, topk_perm)

        seqlen_q_static = Int32(mdO.shape[0])
        seqlen_k_static = Int32(mV.shape[0])
        topk_length = Int32(mIndexTopk.shape[0])
        batch_size = Int32(1) if const_expr(self.varlen) else Int32(mdO.shape[3])

        # Pack Q-heads into sequence mode; use finite head extent view for TMA when padded
        if const_expr(self.pad_qheads):
            mQv_valid, mdO_valid, mP_valid, mdS_valid, mQ_valid = [
                qheads_first_tma_view(mX, self.nheads, head_idx=2) if mX is not None else None
                for mX in (mQv, mdO, mP, mdS, mQ)
            ]
        mQv, mdO, mP, mdS, mQ = [
            pack_gqa_layout(mX, self.tile_m, 1, head_idx=2) if mX is not None else None
            for mX in (mQv, mdO, mP, mdS, mQ)
        ]
        if const_expr(mScaleP is not None):
            mScaleP = pack_gqa_layout(mScaleP, self.tile_m, 1, head_idx=2)
        mdPsum = pack_gqa_layout(mdPsum, self.tile_m, 1, head_idx=1)
        if const_expr(mLseLog2 is not None):
            mLseLog2 = pack_gqa_layout(mLseLog2, self.tile_m, 1, head_idx=1)
        if const_expr(not self.pad_qheads):
            mQv_valid, mdO_valid, mP_valid, mdS_valid, mQ_valid = mQv, mdO, mP, mdS, mQ

        t_perm = [1, 0, 2] if const_expr(self.varlen) else [1, 0, 2, 3]
        mQvt_valid = select_modes(mQv_valid, t_perm)
        mdOt_valid = select_modes(mdO_valid, t_perm)

        # Tiled MMAs (2-CTA CtaGroup.TWO)
        cg = tcgen05.CtaGroup.TWO
        K_maj = cute.nvgpu.OperandMajorMode.K
        MN_maj = cute.nvgpu.OperandMajorMode.MN
        smem_src = tcgen05.OperandSource.SMEM

        tiled_mma_VdO = sm100_utils.make_trivial_tiled_mma(
            dtype, dtype, K_maj, K_maj, Float32, cg, self.mma_tiler_VdO[:2], smem_src
        )
        tiled_mma_PtdOt = sm100_utils.make_trivial_tiled_mma(
            dtype, dtype, MN_maj, MN_maj, Float32, cg, self.mma_tiler_PtdOt[:2], smem_src
        )
        tiled_mma_dStQvt = sm100_utils.make_trivial_tiled_mma(
            dtype, dtype, MN_maj, MN_maj, Float32, cg, self.mma_tiler_dStQvt[:2], smem_src
        )
        tiled_mma_dKr = None
        if const_expr(self.fuse_dk_rope):
            tiled_mma_dKr = sm100_utils.make_trivial_tiled_mma(
                dtype, dtype, MN_maj, MN_maj, Float32, cg, self.mma_tiler_dKr[:2], smem_src
            )

        # SMEM layouts
        sV_layout_staged = sm100_utils.make_smem_layout_a(tiled_mma_VdO, self.mma_tiler_VdO, dtype, 2)
        do_tile = (
            (*self.mma_tiler_VdO[:2], self.mma_tiler_VdO[2] // self.mux_parts)
            if const_expr(self.recompute_p)
            else self.mma_tiler_VdO
        )
        do_stages = self.mux_stages if const_expr(self.recompute_p) else 2
        dot_tile = (*self.mma_tiler_PtdOt[:2], self.tile_m // self.mux_parts)
        sdO_layout_staged = sm100_utils.make_smem_layout_b(tiled_mma_VdO, do_tile, dtype, do_stages)
        sPt_layout_staged = sm100_utils.make_smem_layout_a(tiled_mma_PtdOt, self.mma_tiler_PtdOt, dtype, 1)
        sdOt_layout_staged = sm100_utils.make_smem_layout_b(tiled_mma_PtdOt, dot_tile, dtype, self.mux_stages)
        sdSt_layout_staged = sm100_utils.make_smem_layout_a(tiled_mma_dStQvt, self.mma_tiler_dStQvt, dtype, 1)
        sQvt_layout_staged = sm100_utils.make_smem_layout_b(tiled_mma_dStQvt, dot_tile, dtype, self.mux_stages)

        sQvB_layout_staged = (
            sm100_utils.make_smem_layout_b(tiled_mma_VdO, self.mma_tiler_VdO, dtype, 2)
            if const_expr(self.recompute_p)
            else None
        )
        sKr_layout_staged = (
            sm100_utils.make_smem_layout_a(tiled_mma_VdO, self.mma_tiler_Kr, dtype, 1)
            if const_expr(self.has_rope)
            else None
        )
        sQr_layout_staged = (
            sm100_utils.make_smem_layout_b(tiled_mma_VdO, self.mma_tiler_Kr, dtype, 1)
            if const_expr(self.has_rope)
            else None
        )
        sQr2_layout_staged = (
            sm100_utils.make_smem_layout_b(tiled_mma_dKr, self.mma_tiler_dKr, dtype, 1)
            if const_expr(self.fuse_dk_rope)
            else None
        )

        p_major = LayoutEnum.from_tensor(mdS) if const_expr(self.recompute_p) else LayoutEnum.from_tensor(mP)
        sP_layout_staged = sm100_utils.make_smem_layout_epi(dtype, p_major, (self.tile_m, self.tile_n), 1)
        sdS_layout_staged = sm100_utils.make_smem_layout_epi(
            dtype, LayoutEnum.from_tensor(mdS), (self.tile_m, self.tile_n), 1
        )
        sdV_layout_staged = sm100_utils.make_smem_layout_epi(
            dtype_dv, LayoutEnum.from_tensor(mdV), self.tile_dV, self.num_epi_stages_dV
        )
        stats_layout_staged = cute.make_layout((self.tile_m, 1))
        bitmask_layout = cute.make_layout((self.cluster_tile_n // 32, 2))

        # TMA atoms
        tma_load_op = cpasync.CopyBulkTensorTileG2SOp(cg)
        cta_shape = cute.tiled_divide(cute.make_layout((2, 1, 1)), (tiled_mma_VdO.thr_id.shape,)).shape

        def _regroup(tensor, transposed=False):
            if const_expr(self.pad_qheads):
                if const_expr(transposed):
                    tensor = select_modes(tensor, t_perm)
                tensor = regroup_padded_qheads(tensor, self.tile_m, head_idx=2)
                if const_expr(transposed):
                    tensor = select_modes(tensor, t_perm)
            return tensor

        def _make_tma_b(mX, smem_layout_staged, mma_tiler, tiled_mma, transposed):
            smem_one = cute.select(smem_layout_staged, mode=[0, 1, 2])
            atom, t = cute.nvgpu.make_tiled_tma_atom_B(tma_load_op, mX, smem_one, mma_tiler, tiled_mma, cta_shape)
            return atom, _regroup(t, transposed)

        tma_atom_dO, tma_tensor_dO = _make_tma_b(mdO_valid, sdO_layout_staged, do_tile, tiled_mma_VdO, False)
        tma_atom_dOt, tma_tensor_dOt = _make_tma_b(mdOt_valid, sdOt_layout_staged, dot_tile, tiled_mma_PtdOt, True)
        tma_atom_Qvt, tma_tensor_Qvt = _make_tma_b(mQvt_valid, sQvt_layout_staged, dot_tile, tiled_mma_dStQvt, True)

        tma_atom_P = tma_tensor_P = None
        tma_atom_QvB = tma_tensor_QvB = None
        tma_atom_Qr = tma_tensor_Qr = None
        tma_atom_Qr2 = tma_tensor_Qr2 = None
        if const_expr(not self.recompute_p):
            tma_atom_P, tma_tensor_P = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(),
                mP_valid,
                cute.select(sP_layout_staged, mode=[0, 1]),
                (self.tile_m, self.tile_n),
            )
            tma_tensor_P = _regroup(tma_tensor_P)
        else:
            tma_atom_QvB, tma_tensor_QvB = _make_tma_b(
                mQv_valid, sQvB_layout_staged, self.mma_tiler_VdO, tiled_mma_VdO, False
            )
            if const_expr(self.has_rope):
                tma_atom_Qr, tma_tensor_Qr = _make_tma_b(
                    mQ_valid, sQr_layout_staged, self.mma_tiler_Kr, tiled_mma_VdO, False
                )
                if const_expr(self.fuse_dk_rope):
                    mQrt_valid = select_modes(mQ_valid, t_perm)
                    tma_atom_Qr2, tma_tensor_Qr2 = _make_tma_b(
                        mQrt_valid, sQr2_layout_staged, self.mma_tiler_dKr, tiled_mma_dKr, True
                    )

        tma_atom_dS, tma_tensor_dS = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(),
            mdS_valid,
            cute.select(sdS_layout_staged, mode=[0, 1]),
            (self.tile_m, self.tile_n),
        )
        tma_tensor_dS = _regroup(tma_tensor_dS)

        # Bind work stream
        if const_expr(self.deterministic):
            bound = self.work.bind(
                (seqlen_q_static, 1, batch_size),
                max_ctas=num_det_clusters * Int32(2),
            )
        else:
            bound = self.work.bind((seqlen_q_static, 1, batch_size))

        self.kernel(
            tma_tensor_dO,
            mV,
            tma_tensor_dOt,
            tma_tensor_Qvt,
            tma_tensor_P,
            mdV,
            tma_tensor_dS,
            mIndexTopk,
            mScaleP,
            mdPsum,
            tma_tensor_QvB,
            tma_tensor_Qr,
            mK,
            mLseLog2,
            mInvSum,
            tma_tensor_Qr2,
            mdK,
            mCuSeqlensQ,
            mCuSeqlensK,
            tma_atom_dO,
            tma_atom_dOt,
            tma_atom_Qvt,
            tma_atom_P,
            tma_atom_QvB,
            tma_atom_Qr,
            tma_atom_Qr2,
            tma_atom_dS,
            tiled_mma_VdO,
            tiled_mma_PtdOt,
            tiled_mma_dStQvt,
            tiled_mma_dKr,
            sV_layout_staged,
            sdO_layout_staged,
            sQvB_layout_staged,
            sdOt_layout_staged,
            sQvt_layout_staged,
            sP_layout_staged,
            sPt_layout_staged,
            sdS_layout_staged,
            sdSt_layout_staged,
            sdV_layout_staged,
            stats_layout_staged,
            bitmask_layout,
            sQr_layout_staged,
            sKr_layout_staged,
            sQr2_layout_staged,
            Float32(softmax_scale),
            topk_length,
            seqlen_q_static,
            seqlen_k_static,
            dv_worker_stride,
            dk_worker_stride,
            bound,
        ).launch(**self.launch_config(bound), stream=stream)

    @cute.kernel
    def kernel(
        self,
        mdO: cute.Tensor,
        mV: cute.Tensor,
        mdOt: cute.Tensor,
        mQvt: cute.Tensor,
        mP: cute.Tensor | None,
        mdV: cute.Tensor,
        mdS: cute.Tensor,
        mIndexTopk: cute.Tensor,
        mScaleP: cute.Tensor | None,
        mdPsum: cute.Tensor,
        mQvB: cute.Tensor | None,
        mQr: cute.Tensor | None,
        mKr: cute.Tensor | None,
        mLseLog2: cute.Tensor | None,
        mInvSum: cute.Tensor | None,
        mQr2: cute.Tensor | None,
        mdK: cute.Tensor | None,
        mCuSeqlensQ: cute.Tensor | None,
        mCuSeqlensK: cute.Tensor | None,
        tma_atom_dO: cute.CopyAtom,
        tma_atom_dOt: cute.CopyAtom,
        tma_atom_Qvt: cute.CopyAtom,
        tma_atom_P: cute.CopyAtom | None,
        tma_atom_QvB: cute.CopyAtom | None,
        tma_atom_Qr: cute.CopyAtom | None,
        tma_atom_Qr2: cute.CopyAtom | None,
        tma_atom_dS: cute.CopyAtom,
        tiled_mma_VdO: cute.TiledMma,
        tiled_mma_PtdOt: cute.TiledMma,
        tiled_mma_dStQvt: cute.TiledMma,
        tiled_mma_dKr: cute.TiledMma | None,
        sV_layout_staged,
        sdO_layout_staged,
        sQvB_layout_staged,
        sdOt_layout_staged,
        sQvt_layout_staged,
        sP_layout_staged,
        sPt_layout_staged,
        sdS_layout_staged,
        sdSt_layout_staged,
        sdV_layout_staged,
        stats_layout_staged,
        bitmask_layout,
        sQr_layout_staged,
        sKr_layout_staged,
        sQr2_layout_staged,
        softmax_scale: Float32,
        topk_length: Int32,
        seqlen_q_static: Int32,
        seqlen_k_static: Int32,
        dv_worker_stride: Int64,
        dk_worker_stride: Int64,
        bound,
    ):
        layouts = {
            "dpsum": stats_layout_staged,
            "stats": stats_layout_staged,
            "V": sV_layout_staged,
            "do_stat": sQvB_layout_staged if const_expr(self.recompute_p) else sdO_layout_staged,
            "mux_dot": sdOt_layout_staged,
            "mux_qvt": sQvt_layout_staged,
            "P": sP_layout_staged,
            "Pt": sPt_layout_staged,
            "dS": sdS_layout_staged,
            "dSt": sdSt_layout_staged,
        }
        if const_expr(self.recompute_p):
            layouts["bitmask"] = bitmask_layout
            layouts["mux_do"] = sdO_layout_staged
        if const_expr(self.deterministic):
            layouts["epi_idx"] = cute.make_layout((self.tile_n,))
            layouts["epi_dup"] = cute.make_layout((self.tile_n,))
            layouts["epi_has_dup"] = cute.make_layout((4,))  # 4 epilogue warps
        layouts["dv_stage"] = sdV_layout_staged
        if const_expr(self.has_rope):
            layouts["Qr"] = sQr_layout_staged
            layouts["Kr"] = sKr_layout_staged
        if const_expr(self.fuse_dk_rope):
            layouts["Qr2"] = sQr2_layout_staged

        self.begin_roles(work=bound, layouts=layouts)

        sV = self.buffer("V")
        # Resolve SMEM views
        sDoStat = self.buffer("do_stat")
        sdOt = self.buffer("mux_dot")
        sQvt = self.buffer("mux_qvt")
        sdO = self.buffer("mux_do") if const_expr(self.recompute_p) else sDoStat

        # TMEM fragment layouts for this CTA's slice
        rank = self.cluster.rank()
        thr_VdO = tiled_mma_VdO.get_slice(rank)
        thr_PtdOt = tiled_mma_PtdOt.get_slice(rank)
        tdPtdP_layout = thr_VdO.make_fragment_C(thr_VdO.partition_shape_C(self.mma_tiler_VdO[:2])).layout
        tdVtdV_layout = thr_PtdOt.make_fragment_C(
            cute.append(thr_PtdOt.partition_shape_C(self.mma_tiler_PtdOt[:2]), self.num_stages_dV)
        ).layout
        tdKrtdKr_layout = None
        if const_expr(self.fuse_dk_rope):
            thr_dKr = tiled_mma_dKr.get_slice(rank)
            tdKrtdKr_layout = thr_dKr.make_fragment_C(
                cute.append(thr_dKr.partition_shape_C(self.mma_tiler_dKr[:2]), 2)
            ).layout

        params = MainBwdParams(
            mdO=mdO,
            mV=mV,
            mdOt=mdOt,
            mQvt=mQvt,
            mP=mP,
            mdV=mdV,
            mdS=mdS,
            mIndexTopk=mIndexTopk,
            mScaleP=mScaleP,
            mdPsum=mdPsum,
            mQvB=mQvB,
            mQr=mQr,
            mKr=mKr,
            mLseLog2=mLseLog2,
            mInvSum=mInvSum,
            mQr2=mQr2,
            mdK=mdK,
            mCuSeqlensQ=mCuSeqlensQ,
            mCuSeqlensK=mCuSeqlensK,
            tma_atom_dO=tma_atom_dO,
            tma_atom_dOt=tma_atom_dOt,
            tma_atom_Qvt=tma_atom_Qvt,
            tma_atom_P=tma_atom_P,
            tma_atom_QvB=tma_atom_QvB,
            tma_atom_Qr=tma_atom_Qr,
            tma_atom_Qr2=tma_atom_Qr2,
            tma_atom_dS=tma_atom_dS,
            tiled_mma_VdO=tiled_mma_VdO,
            tiled_mma_PtdOt=tiled_mma_PtdOt,
            tiled_mma_dStQvt=tiled_mma_dStQvt,
            tiled_mma_dKr=tiled_mma_dKr,
            sV=sV,
            sDoStat=sDoStat,
            sdO=sdO,
            sdOt=sdOt,
            sQvt=sQvt,
            sP=self.buffer("P"),
            sPt=self.buffer("Pt"),
            sdS=self.buffer("dS"),
            sdSt=self.buffer("dSt"),
            sdPsum=self.buffer("dpsum"),
            sStats=self.buffer("stats"),
            sBitmask=self.buffer("bitmask") if const_expr(self.recompute_p) else None,
            sQr=self.buffer("Qr") if const_expr(self.has_rope) else None,
            sKr=self.buffer("Kr") if const_expr(self.has_rope) else None,
            sQr2=self.buffer("Qr2") if const_expr(self.fuse_dk_rope) else None,
            sdV=self.buffer("dv_stage"),
            sEpiIdx=self.buffer("epi_idx") if const_expr(self.deterministic) else None,
            sEpiDupInfo=self.buffer("epi_dup") if const_expr(self.deterministic) else None,
            sEpiHasDup=self.buffer("epi_has_dup") if const_expr(self.deterministic) else None,
            softmax_scale=softmax_scale,
            topk_length=topk_length,
            seqlen_q_static=seqlen_q_static,
            seqlen_k_static=seqlen_k_static,
            dv_worker_stride=dv_worker_stride,
            dk_worker_stride=dk_worker_stride,
            tdPtdP_layout=tdPtdP_layout,
            tdVtdV_layout=tdVtdV_layout,
            tdKrtdKr_layout=tdKrtdKr_layout,
        )
        self.run_roles(params)

    # ---- Seqlen helper ---------------------------------------------------- #

    @cute.jit
    def _slice_q_3d(self, mX: cute.Tensor, batch_idx: Int32, head_idx: Int32):
        """Slice a query-side tensor ``(s_q, d, h[, b])`` at ``(head_idx[, batch_idx])``."""
        return mX[None, None, head_idx] if const_expr(self.varlen) else mX[None, None, head_idx, batch_idx]

    @cute.jit
    def _slice_q_2d(self, mX: cute.Tensor, batch_idx: Int32, head_idx: Int32):
        """Slice a query-side 1D stats tensor ``(s_q, h[, b])`` at ``(head_idx[, batch_idx])``."""
        return mX[None, head_idx] if const_expr(self.varlen) else mX[None, head_idx, batch_idx]

    @cute.jit
    def _offset_k_3d(self, mX: cute.Tensor, batch_idx: Int32, k_off: Int32, head_idx: Int32):
        """Slice a KV-side tensor ``(s_k, d, h[, b])``, offsetting by ``k_off`` in varlen mode."""
        if const_expr(self.varlen):
            return cute.domain_offset((k_off, 0), mX[None, None, head_idx])
        return mX[None, None, head_idx, batch_idx]

    @cute.jit
    def _group_count(self, params: MainBwdParams, item):
        token, _, batch = item
        ids = params.mIndexTopk[None, token] if const_expr(self.varlen) else params.mIndexTopk[None, token, batch]
        return live_groups(ids, self.is_causal or self.varlen)

    # ---- Roles ------------------------------------------------------------ #

    @role(11)
    @cute.jit
    def relay(
        self,
        params: MainBwdParams,
        *,
        v: Producer,
        v_cpasync: Barriers,
        kr: Producer,
        kr_cpasync: Barriers,
        work: WorkCursor,
    ):
        """Bridge local ``cp.async`` completions to pair-scoped UMMA channels.

        Waits on this CTA's ``v_cpasync`` (and ``kr_cpasync`` when RoPE is enabled) barriers
        and publishes the completed stages to the leader CTA's ``v`` and ``kr`` rings.
        """
        v_stage = Int32(0)
        v_phase = Int32(0)
        kr_phase = Int32(0)
        while work.valid:
            num_groups = self._group_count(params, work.item)
            for _ in cutlass.range(num_groups, unroll=1):
                for _ in cutlass.range_constexpr(self.num_hdimv_splits):
                    cute.arch.mbarrier_wait(v_cpasync + v_stage, v_phase)
                    # cpasync_load already waited v.empty; acquire hits immediately and commit
                    # signals the pair leader's v.full barrier.
                    with v.produce():
                        pass
                    v_stage = v_stage ^ Int32(1)
                    if v_stage == Int32(0):
                        v_phase = v_phase ^ Int32(1)
                if const_expr(self.has_rope):
                    cute.arch.mbarrier_wait(kr_cpasync, kr_phase)
                    with kr.produce():
                        pass
                    kr_phase = kr_phase ^ Int32(1)
            work.advance()
        return v, kr, work

    @role(range(12, 16))
    @cute.jit
    def cpasync_load(
        self,
        params: MainBwdParams,
        *,
        v_cpasync: Barriers,
        kr_cpasync: Barriers,
        bitmask: Producer,
        work: WorkCursor,
        me: Local,
    ):
        """Gather this CTA's 64-key half of ``V`` (and ``K_rope``) via predicated ``cp.async.cg``.

        Signals ``v_cpasync``/``kr_cpasync`` for ``relay`` to publish to UMMA, and emits a
        per-warp validity bitmask over the 128-key group in recompute-P mode.
        """
        cta_rank = self.cluster.rank()
        tidx = me.tid
        warp_idx = me.warp
        lane_idx = me.lane

        # Raw empty barriers of v (stages 0..1 at offset +2) and kr (stage 0 at offset +1)
        v_empty_base = self.barrier_ptr("v") + 2
        v_stage = Int32(0)
        v_empty_phase = Int32(1)
        kr_empty_base = self.barrier_ptr("kr") + 1
        kr_empty_phase = Int32(1)
        while work.valid:
            num_groups = self._group_count(params, work.item)
            m_block, head_idx, batch_idx = work.item
            if const_expr(self.varlen):
                k_off, seqlen_k_limit = resolve_varlen_kv_span(
                    params.mCuSeqlensQ, params.mCuSeqlensK, m_block, lane_idx, causal=self.is_causal
                )
                b = Int32(0)
            else:
                b = batch_idx
                k_off = Int32(0)
                seqlen_k_limit = (
                    m_block + Int32(1) + params.seqlen_k_static - params.seqlen_q_static
                    if const_expr(self.is_causal)
                    else params.seqlen_k_static
                )

            mIndexTopk_cur = (
                params.mIndexTopk[None, m_block] if const_expr(self.varlen) else params.mIndexTopk[None, m_block, b]
            )

            gather = CpAsyncGather2Cta.create(
                mIndexTopk_cur,
                cta_rank,
                tidx,
                seqlen_k_limit,
                self.cluster_tile_n,
                self.hdim if const_expr(self.has_rope) else 64,
                self.hdimv,
                self.num_hdimv_splits,
                128,
                params.mV.element_type,
                2,
                self.recompute_p,
            )
            mV_cur = self._offset_k_3d(params.mV, b, k_off, head_idx)
            mKr_cur = self._offset_k_3d(params.mKr, b, k_off, head_idx) if const_expr(self.has_rope) else None

            for n_block_group in cutlass.range(num_groups, unroll=1):
                gather.load_index_topk(n_block_group)
                for split in cutlass.range_constexpr(self.num_hdimv_splits):
                    cute.arch.mbarrier_wait(v_empty_base + v_stage, v_empty_phase)
                    gather.load_tile(
                        mV_cur,
                        params.sV[None, None, None, v_stage],
                        "V",
                        d_offset=split * (self.hdimv // 2),
                    )
                    cute.arch.cp_async_commit_group()
                    cute.arch.cp_async_wait_group(0)
                    cute.arch.fence_view_async_shared()
                    cute.arch.mbarrier_arrive(v_cpasync + v_stage)
                    v_stage = v_stage ^ Int32(1)
                    if v_stage == Int32(0):
                        v_empty_phase = v_empty_phase ^ Int32(1)

                if const_expr(self.has_rope):
                    cute.arch.mbarrier_wait(kr_empty_base, kr_empty_phase)
                    gather.load_tile(mKr_cur, params.sKr[None, None, None, 0], "K", d_offset=0)
                    cute.arch.cp_async_commit_group()
                    cute.arch.cp_async_wait_group(0)
                    cute.arch.fence_view_async_shared()
                    cute.arch.mbarrier_arrive(kr_cpasync)
                    kr_empty_phase = kr_empty_phase ^ Int32(1)

                if const_expr(self.recompute_p):
                    mask_word = gather.warp_bitmask()
                    with bitmask.produce() as h_bm:
                        if lane_idx == Int32(0):
                            params.sBitmask[warp_idx, h_bm.index] = mask_word
                        self.gather_bar.sync()

            work.advance()
        return bitmask, work

    @role(8)
    @cute.jit
    def load(
        self,
        params: MainBwdParams,
        *,
        do_stat: Producer,
        mux: Producer,
        dpsum: Producer,
        stats: Producer,
        p_in: Producer,
        qr: Producer,
        work: WorkCursor,
    ):
        """Issue TMA loads for stationary token operands and per-group multiplexed B operands.

        Loads stationary ``QvB``/``dO``, ``dPsum``, ``LSE``/``ScaleP``, and optional ``Q_rope``
        once per query token, then streams per-group ``dO`` (recompute-P) or ``mP`` (load-P),
        ``dO^T``, and ``Qv^T`` through the shared ``mux`` ring.
        """
        cta_rank = self.cluster.rank()
        thr_VdO = params.tiled_mma_VdO.get_slice(cta_rank)
        thr_PtdOt = params.tiled_mma_PtdOt.get_slice(cta_rank)
        thr_dStQvt = params.tiled_mma_dStQvt.get_slice(cta_rank)
        thr_dKr = params.tiled_mma_dKr.get_slice(cta_rank) if const_expr(self.fuse_dk_rope) else None
        copy_atom_stats = cute.make_copy_atom(cpasync.CopyBulkG2SOp(), Float32)

        # Load-P mode: sP is overwritten by compute's sPt, so wait pt.empty before TMA-loading mP
        pt_empty_bar = self.barrier_ptr("pt") + 1
        pt_empty_phase = Int32(1)
        while work.valid:
            num_groups = self._group_count(params, work.item)
            m_block, head_idx, batch_idx = work.item

            mdO_cur = self._slice_q_3d(params.mdO, batch_idx, head_idx)
            mdOt_cur = self._slice_q_3d(params.mdOt, batch_idx, head_idx)
            mQvt_cur = self._slice_q_3d(params.mQvt, batch_idx, head_idx)
            mdPsum_cur = self._slice_q_2d(params.mdPsum, batch_idx, head_idx)

            do_parts = self.mux_parts if const_expr(self.recompute_p) else 1
            gdO = cute.local_tile(mdO_cur, (self.tile_m, self.mma_tiler_VdO[2] // do_parts), (m_block, None))
            gdOt = cute.local_tile(mdOt_cur, (self.mma_tiler_PtdOt[1], self.tile_m // self.mux_parts), (None, None))
            gQvt = cute.local_tile(mQvt_cur, (self.mma_tiler_dStQvt[1], self.tile_m // self.mux_parts), (None, None))
            gdPsum = cute.local_tile(mdPsum_cur, (self.tile_m,), (m_block,))

            tdOsdO, tdOgdO = cpasync.tma_partition(
                params.tma_atom_dO,
                0,
                cute.make_layout(1),
                cute.group_modes(params.sdO, 0, 3),
                cute.group_modes(thr_VdO.partition_B(gdO), 0, 3),
            )
            tdOtsdOt, tdOtgdOt = cpasync.tma_partition(
                params.tma_atom_dOt,
                0,
                cute.make_layout(1),
                cute.group_modes(params.sdOt, 0, 3),
                cute.group_modes(thr_PtdOt.partition_B(gdOt), 0, 3),
            )
            tQvtsQvt, tQvtgQvt = cpasync.tma_partition(
                params.tma_atom_Qvt,
                0,
                cute.make_layout(1),
                cute.group_modes(params.sQvt, 0, 3),
                cute.group_modes(thr_dStQvt.partition_B(gQvt), 0, 3),
            )

            # Stationary operands
            if const_expr(not self.recompute_p):
                do_stat = do_stat.views(do_stat=StageView(tdOsdO, axis=1))
                mux = mux.views(dOt=StageView(tdOtsdOt, axis=1), Qvt=StageView(tQvtsQvt, axis=1))
                mP_cur = self._slice_q_3d(params.mP, batch_idx, head_idx)
                gP = cute.local_tile(mP_cur, (self.tile_m, self.tile_n), (m_block, None))
                tPsP, tPgP = cpasync.tma_partition(
                    params.tma_atom_P,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(params.sP, 0, 2),
                    cute.group_modes(gP, 0, 2),
                )
                p_in = p_in.views(P=StageView(tPsP, axis=1))
                mScaleP_cur = self._slice_q_3d(params.mScaleP, batch_idx, head_idx)
                gScaleP = cute.local_tile(mScaleP_cur, (self.tile_m,), (m_block, None))
                for split in cutlass.range_constexpr(self.num_hdimv_splits):
                    with do_stat.produce() as h:
                        cute.copy(
                            params.tma_atom_dO, tdOgdO[None, split], h.view(write=True, by="tma"), tma_bar_ptr=h.barrier
                        )
            else:
                mQvB_cur = self._slice_q_3d(params.mQvB, batch_idx, head_idx)
                gQvB = cute.local_tile(mQvB_cur, (self.mma_tiler_VdO[1], self.mma_tiler_VdO[2]), (m_block, None))
                tQvBsQvB, tQvBgQvB = cpasync.tma_partition(
                    params.tma_atom_QvB,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(params.sDoStat, 0, 3),
                    cute.group_modes(thr_VdO.partition_B(gQvB), 0, 3),
                )
                do_stat = do_stat.views(do_stat=StageView(tQvBsQvB, axis=1))
                mux = mux.views(
                    dO=StageView(tdOsdO, axis=1),
                    dOt=StageView(tdOtsdOt, axis=1),
                    Qvt=StageView(tQvtsQvt, axis=1),
                )
                for split in cutlass.range_constexpr(self.num_hdimv_splits):
                    with do_stat.produce() as h:
                        cute.copy(
                            params.tma_atom_QvB,
                            tQvBgQvB[None, split],
                            h.view(write=True, by="tma"),
                            tma_bar_ptr=h.barrier,
                        )

            with dpsum.produce() as h, cute.arch.elect_one():
                cute.copy(copy_atom_stats, gdPsum, h.data, mbar_ptr=h.barrier)

            if const_expr(self.recompute_p):
                mLse_cur = self._slice_q_2d(params.mLseLog2, batch_idx, head_idx)
                gLse = cute.local_tile(mLse_cur, (self.tile_m,), (m_block,))
                with stats.produce() as h, cute.arch.elect_one():
                    cute.copy(copy_atom_stats, gLse, h.data, mbar_ptr=h.barrier)

                if const_expr(self.has_rope):
                    mQr_cur = self._slice_q_3d(params.mQr, batch_idx, head_idx)
                    gQr = cute.local_tile(mQr_cur, (self.mma_tiler_Kr[1], self.mma_tiler_Kr[2]), (m_block, None))
                    tQrsQr, tQrgQr = cpasync.tma_partition(
                        params.tma_atom_Qr,
                        0,
                        cute.make_layout(1),
                        cute.group_modes(params.sQr, 0, 3),
                        cute.group_modes(thr_VdO.partition_B(gQr), 0, 3),
                    )
                    if const_expr(self.fuse_dk_rope):
                        mQr2_cur = self._slice_q_3d(params.mQr2, batch_idx, head_idx)
                        gQr2 = cute.local_tile(
                            mQr2_cur, (self.mma_tiler_dKr[1], self.mma_tiler_dKr[2]), (None, m_block)
                        )
                        tQr2sQr2, tQr2gQr2 = cpasync.tma_partition(
                            params.tma_atom_Qr2,
                            0,
                            cute.make_layout(1),
                            cute.group_modes(params.sQr2, 0, 3),
                            cute.group_modes(thr_dKr.partition_B(gQr2), 0, 3),
                        )
                        qr = qr.views(Qr=StageView(tQrsQr, axis=1), Qr2=StageView(tQr2sQr2, axis=1))
                        with qr.produce() as h:
                            cute.copy(
                                params.tma_atom_Qr,
                                tQrgQr[None, 0],
                                h.view("Qr", write=True, by="tma"),
                                tma_bar_ptr=h.barrier,
                            )
                            cute.copy(
                                params.tma_atom_Qr2,
                                tQr2gQr2[None, 0],
                                h.view("Qr2", write=True, by="tma"),
                                tma_bar_ptr=h.barrier,
                            )
                    else:
                        qr = qr.views(Qr=StageView(tQrsQr, axis=1))
                        with qr.produce() as h:
                            cute.copy(
                                params.tma_atom_Qr, tQrgQr[None, 0], h.view(write=True, by="tma"), tma_bar_ptr=h.barrier
                            )

            # Per-group mainloop
            for n_block_group in cutlass.range(num_groups, unroll=1):
                n_block = Int32(2) * n_block_group + cta_rank
                if const_expr(not self.recompute_p):
                    with stats.produce() as h, cute.arch.elect_one():
                        cute.copy(copy_atom_stats, gScaleP[None, n_block_group], h.data, mbar_ptr=h.barrier)
                    cute.arch.mbarrier_wait(pt_empty_bar, pt_empty_phase)
                    pt_empty_phase = pt_empty_phase ^ Int32(1)
                    with p_in.produce() as h:
                        cute.copy(
                            params.tma_atom_P, tPgP[None, n_block], h.view(write=True, by="tma"), tma_bar_ptr=h.barrier
                        )
                else:
                    for step in cutlass.range_constexpr(self.num_hdimv_splits * self.mux_parts):
                        with mux.produce() as h:
                            cute.copy(
                                params.tma_atom_dO,
                                tdOgdO[None, step],
                                h.view("dO", write=True, by="tma"),
                                tma_bar_ptr=h.barrier,
                            )

                # Transposed operands are split along heads, not features. Each part
                # stays inside this token's packed head tile, including padded heads.
                for step in cutlass.range_constexpr(self.num_hdimv_splits * self.mux_parts):
                    split, part = divmod(step, self.mux_parts)
                    with mux.produce() as h:
                        cute.copy(
                            params.tma_atom_dOt,
                            tdOtgdOt[None, split, self.mux_parts * m_block + part],
                            h.view("dOt", write=True, by="tma"),
                            tma_bar_ptr=h.barrier,
                        )
                for step in cutlass.range_constexpr(self.num_hdimv_splits * self.mux_parts):
                    split, part = divmod(step, self.mux_parts)
                    with mux.produce() as h:
                        cute.copy(
                            params.tma_atom_Qvt,
                            tQvtgQvt[None, split, self.mux_parts * m_block + part],
                            h.view("Qvt", write=True, by="tma"),
                            tma_bar_ptr=h.barrier,
                        )

            work.advance()
        return do_stat, mux, dpsum, stats, p_in, qr, work

    @cute.jit
    def _mux_gemm(self, mux, mma, acc, a, b, zero_init: cutlass.Constexpr[bool]):
        """Consume B in K order while keeping the full A tile resident."""
        for part in cutlass.range_constexpr(self.mux_parts):
            with mux.consume() as h:
                umma_gemm(
                    mma,
                    acc,
                    a,
                    b[None, None, None, h.index],
                    zero_init=zero_init and part == 0,
                    k_start=part * cute.size(b.shape[2]),
                )
        return mux

    @role(9, cta="leader")
    @cute.jit
    def mma(
        self,
        params: MainBwdParams,
        *,
        tmem: Tmem,
        v: Consumer,
        do_stat: Consumer,
        mux: Consumer,
        pt: Consumer,
        dst: Consumer,
        dpt: Producer,
        dv: Producer,
        st: Producer,
        kr: Consumer,
        qr: Consumer,
        dkr: Producer,
        work: WorkCursor,
    ):
        """Leader-CTA 2-CTA UMMA role driving all tensor-core GEMMs for the pair.

        Per 128-key group, computes optional ``S^T`` (RoPE first, then latent), ``dP^T``,
        ``dV = P^T @ dO^T + dS^T @ Qv^T`` across both 256-col splits, and optional fused
        ``dK_rope = dS^T @ Q_rope``.
        """
        tdVtdV = cute.make_tensor(tmem.ptr("dV"), params.tdVtdV_layout)
        tdPtdP = cute.make_tensor(tmem.ptr("dP"), params.tdPtdP_layout)
        tdStS = cute.make_tensor(tmem.ptr("S"), params.tdPtdP_layout) if const_expr(self.recompute_p) else None
        tdKrtdKr = cute.make_tensor(tmem.ptr("dKr"), params.tdKrtdKr_layout) if const_expr(self.fuse_dk_rope) else None

        tdPrV = params.tiled_mma_VdO.make_fragment_A(params.sV)
        tdPrdO = params.tiled_mma_VdO.make_fragment_B(params.sdO)
        tdVrPt = params.tiled_mma_PtdOt.make_fragment_A(params.sPt)
        tdVrdOt = params.tiled_mma_PtdOt.make_fragment_B(params.sdOt)
        tdVrdSt = params.tiled_mma_dStQvt.make_fragment_A(params.sdSt)
        tdVrQvt = params.tiled_mma_dStQvt.make_fragment_B(params.sQvt)

        tSrQvB = params.tiled_mma_VdO.make_fragment_B(params.sDoStat) if const_expr(self.recompute_p) else None
        tSrKr = params.tiled_mma_VdO.make_fragment_A(params.sKr) if const_expr(self.has_rope) else None
        tSrQr = params.tiled_mma_VdO.make_fragment_B(params.sQr) if const_expr(self.has_rope) else None
        tdKrrdSt = params.tiled_mma_dKr.make_fragment_A(params.sdSt) if const_expr(self.fuse_dk_rope) else None
        tdKrrQr2 = params.tiled_mma_dKr.make_fragment_B(params.sQr2) if const_expr(self.fuse_dk_rope) else None

        while work.valid:
            num_groups = self._group_count(params, work.item)
            # Stationary operands held open across all groups of this token
            do_h0 = do_stat.wait()
            do_h1 = do_stat.wait()
            qr_h = qr.wait() if const_expr(self.has_rope) else None

            for _ in cutlass.range(num_groups, unroll=1):
                if const_expr(not self.recompute_p):
                    # 1. dP^T = V @ dO^T (stationary dO)
                    with dpt.produce():
                        with v.consume() as vh0:
                            umma_gemm(
                                params.tiled_mma_VdO,
                                tdPtdP,
                                tdPrV[None, None, None, vh0.index],
                                tdPrdO[None, None, None, do_h0.index],
                                zero_init=True,
                            )
                        with v.consume() as vh1:
                            umma_gemm(
                                params.tiled_mma_VdO,
                                tdPtdP,
                                tdPrV[None, None, None, vh1.index],
                                tdPrdO[None, None, None, do_h1.index],
                                zero_init=False,
                            )
                else:
                    # 1a. S^T = Kr @ Qr + V @ QvB (RoPE first to match forward's FP32 accumulation order);
                    # wait both V stages before consuming kr so relay never stalls on v.acquire().
                    v_h0 = v.wait()
                    v_h1 = v.wait()
                    with st.produce():
                        if const_expr(self.has_rope):
                            with kr.consume() as kr_h:
                                umma_gemm(
                                    params.tiled_mma_VdO,
                                    tdStS,
                                    tSrKr[None, None, None, kr_h.index],
                                    tSrQr[None, None, None, qr_h.index],
                                    zero_init=True,
                                )
                        umma_gemm(
                            params.tiled_mma_VdO,
                            tdStS,
                            tdPrV[None, None, None, v_h0.index],
                            tSrQvB[None, None, None, do_h0.index],
                            zero_init=not self.has_rope,
                        )
                        umma_gemm(
                            params.tiled_mma_VdO,
                            tdStS,
                            tdPrV[None, None, None, v_h1.index],
                            tSrQvB[None, None, None, do_h1.index],
                            zero_init=False,
                        )

                    # 1b. dP^T = V @ dO^T (dO through mux; release each V stage immediately)
                    with dpt.produce():
                        mux = self._mux_gemm(
                            mux,
                            params.tiled_mma_VdO,
                            tdPtdP,
                            tdPrV[None, None, None, v_h0.index],
                            tdPrdO,
                            zero_init=True,
                        )
                        v_h0.release()
                        mux = self._mux_gemm(
                            mux,
                            params.tiled_mma_VdO,
                            tdPtdP,
                            tdPrV[None, None, None, v_h1.index],
                            tdPrdO,
                            zero_init=False,
                        )
                        v_h1.release()

                # 2. dV leg1: dV = P^T @ dOt (two fresh TMEM ring stages)
                with pt.consume() as pt_h:
                    dv_h0 = dv.acquire()
                    mux = self._mux_gemm(
                        mux,
                        params.tiled_mma_PtdOt,
                        tdVtdV[None, None, None, dv_h0.index],
                        tdVrPt[None, None, None, pt_h.index],
                        tdVrdOt,
                        zero_init=True,
                    )
                    dv_h1 = dv.acquire()
                    mux = self._mux_gemm(
                        mux,
                        params.tiled_mma_PtdOt,
                        tdVtdV[None, None, None, dv_h1.index],
                        tdVrPt[None, None, None, pt_h.index],
                        tdVrdOt,
                        zero_init=True,
                    )

                # 3. dV leg2: dV += dS^T @ Qvt (+ optional fused dK_rope)
                with dst.consume() as dst_h:
                    mux = self._mux_gemm(
                        mux,
                        params.tiled_mma_dStQvt,
                        tdVtdV[None, None, None, dv_h0.index],
                        tdVrdSt[None, None, None, dst_h.index],
                        tdVrQvt,
                        zero_init=False,
                    )
                    dv_h0.commit()
                    mux = self._mux_gemm(
                        mux,
                        params.tiled_mma_dStQvt,
                        tdVtdV[None, None, None, dv_h1.index],
                        tdVrdSt[None, None, None, dst_h.index],
                        tdVrQvt,
                        zero_init=False,
                    )
                    dv_h1.commit()
                    if const_expr(self.fuse_dk_rope):
                        with dkr.produce() as dkr_h:
                            umma_gemm(
                                params.tiled_mma_dKr,
                                tdKrtdKr[None, None, None, dkr_h.index],
                                tdKrrdSt[None, None, None, dst_h.index],
                                tdKrrQr2[None, None, None, qr_h.index],
                                zero_init=True,
                            )

            do_h0.release()
            do_h1.release()
            if const_expr(self.has_rope):
                qr_h.release()
            work.advance()

        return v, do_stat, mux, pt, dst, dpt, dv, st, kr, qr, dkr, work

    @cute.jit
    def _broadcast_nm_view(self, sX: cute.Tensor, thr_mma: cute.ThrMma, thr_copy_t2r: cute.ThrCopy):
        """Broadcast a 1D per-head SMEM vector across keys and partition to match the ``(N, M)`` T2R layout."""
        num_stages = sX.shape[1] if const_expr(cute.rank(sX) > 1) else 1
        sX_2d = cute.make_tensor(
            sX.iterator,
            cute.make_layout((self.tile_m, self.cluster_tile_n, num_stages), stride=(1, 0, self.tile_m)),
        )
        sXt_2d = thr_mma.partition_C(transpose_view(sX_2d))[(None, None), 0, 0, None]
        tXsXt = thr_copy_t2r.partition_D(sXt_2d)[(None, 0), None, None, None]
        return reshape_acc_to_mn(tXsXt)

    @role(range(4))
    @cute.jit
    def compute(
        self,
        params: MainBwdParams,
        *,
        tmem: Tmem,
        dpsum: Consumer,
        stats: Consumer,
        p_in: Consumer,
        st: Consumer,
        bitmask: Consumer,
        dpt: Consumer,
        pt: Producer,
        dst: Producer,
        work: WorkCursor,
        me: Local,
    ):
        """Compute ``P`` and ``dS`` in registers, stage ``P^T``/``dS^T`` to SMEM, and TMA-store ``dS``.

        Rescales loaded ``P`` (load-P mode) or recomputes ``P = exp2((S * scale - lse) * LOG2_E)``
        with validity masking (recompute-P mode), then forms ``dS = P * (dP - dPsum) * scale``.
        """
        tidx = me.tid
        warp_idx = me.warp
        cta_rank = self.cluster.rank()
        leader_warp = warp_idx == Int32(0)
        dtype = params.sP.element_type

        thr_VdO = params.tiled_mma_VdO.get_slice(cta_rank)
        tdPtdP = cute.make_tensor(tmem.ptr("dP"), params.tdPtdP_layout)[(None, None), 0, 0]
        tmem_rep = self.tile_m // 2 // 8
        copy_atom_t2r = cute.make_copy_atom(
            tcgen05.copy.Ld16x256bOp(tcgen05.copy.Repetition(tmem_rep)),
            Float32,
        )
        tiled_copy_t2r = tcgen05.make_tmem_copy(copy_atom_t2r, tdPtdP)
        thr_copy_t2r = tiled_copy_t2r.get_slice(tidx)
        tdPtdP_t2r = thr_copy_t2r.partition_S(tdPtdP)

        cdP = cute.make_identity_tensor(self.mma_tiler_VdO[:2])
        tdPcdP_t2r = thr_copy_t2r.partition_D(thr_VdO.partition_C(cdP)[(None, None), 0, 0])

        tStS_t2r = None
        if const_expr(self.recompute_p):
            tdStS = cute.make_tensor(tmem.ptr("S"), params.tdPtdP_layout)[(None, None), 0, 0]
            tStS_t2r = thr_copy_t2r.partition_S(tdStS)

        smem_load_atom = cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(True, 4), dtype)
        smem_store_atom = cute.make_copy_atom(cute.nvgpu.warp.StMatrix8x8x16bOp(True, 4), dtype)
        tiled_copy_s2r = cute.make_tiled_copy_D(smem_load_atom, tiled_copy_t2r)
        tiled_copy_r2s = cute.make_tiled_copy_D(smem_store_atom, tiled_copy_t2r)
        thr_copy_s2r = tiled_copy_s2r.get_slice(tidx)
        thr_copy_r2s = tiled_copy_r2s.get_slice(tidx)

        sPt_view = cute.composition(params.sP, cute.make_ordered_layout((self.tile_n, self.tile_m, 1), order=(1, 0, 2)))
        sdSt_view = cute.composition(
            params.sdS, cute.make_ordered_layout((self.tile_n, self.tile_m, 1), order=(1, 0, 2))
        )
        tSR_sPt = thr_copy_s2r.partition_S(sPt_view)
        tRS_sdSt = thr_copy_r2s.partition_D(sdSt_view)

        tdPsdPsum_nm = self._broadcast_nm_view(params.sdPsum, thr_VdO, thr_copy_t2r)
        tdPsStats_nm = self._broadcast_nm_view(params.sStats, thr_VdO, thr_copy_t2r)
        cS_nm = reshape_acc_to_mn(tdPcdP_t2r[(None, 0), None, None])
        while work.valid:
            num_groups = self._group_count(params, work.item)
            m_block, head_idx, batch_idx = work.item

            mdS_cur = self._slice_q_3d(params.mdS, batch_idx, head_idx)
            gdS = cute.local_tile(mdS_cur, (self.tile_m, self.tile_n), (m_block, None))
            tS_sdS, tG_gdS = cpasync.tma_partition(
                params.tma_atom_dS,
                0,
                cute.make_layout(1),
                cute.group_modes(params.sdS, 0, 2),
                cute.group_modes(gdS, 0, 2),
            )

            h_dpsum = dpsum.wait()
            tdPsdPsum_cur = tdPsdPsum_nm[0, None, h_dpsum.index]
            tdPrdPsum_f32 = cute.make_rmem_tensor(tdPsdPsum_cur.shape, Float32)
            cute.autovec_copy(tdPsdPsum_cur, tdPrdPsum_f32)

            if const_expr(self.recompute_p):
                h_lse = stats.wait()
                tdPsLse_cur = tdPsStats_nm[0, None, h_lse.index]
                tdPrLse_f32 = cute.make_rmem_tensor(tdPsLse_cur.shape, Float32)
                cute.autovec_copy(tdPsLse_cur, tdPrLse_f32)
                if const_expr(self.has_bwd_stats):
                    tdPrInvSum_f32 = cute.make_rmem_tensor(tdPsLse_cur.shape, Float32)
                    cS_heads = cS_nm[0, None]
                    b64 = Int64(batch_idx)
                    tok64 = Int64(m_block)
                    for j in cutlass.range_constexpr(cute.size(tdPrInvSum_f32)):
                        head_coord = cS_heads[j][1]
                        val = Float32(0.0)
                        if head_coord < Int32(self.nheads):
                            if const_expr(self.varlen):
                                val = Float32(params.mInvSum[tok64, Int64(head_coord)])
                            else:
                                val = Float32(params.mInvSum[b64, tok64, Int64(head_coord)])
                        tdPrInvSum_f32[j] = val

            for n_block_group in cutlass.range(num_groups, unroll=1):
                n_block = Int32(2) * n_block_group + cta_rank
                rPt = cute.make_rmem_tensor(tdPcdP_t2r.shape, dtype)
                rPt_copy = tiled_copy_s2r.retile(rPt)

                if const_expr(not self.recompute_p):
                    with p_in.consume() as h_p, stats.consume() as h_sc:
                        tSR_cur = tSR_sPt[None, None, None, h_p.index]
                        cute.copy(tiled_copy_s2r, tSR_cur, rPt_copy)
                        rPt_f32 = cute.make_rmem_tensor(rPt.shape, Float32)
                        rPt_f32.store(rPt.load().to(Float32))
                        rP_nm = reshape_acc_to_mn(rPt_f32[(None, 0), None, None])

                        tPsSc_cur = tdPsStats_nm[0, None, h_sc.index]
                        tPrSc_f32 = cute.make_rmem_tensor(tPsSc_cur.shape, Float32)
                        cute.autovec_copy(tPsSc_cur, tPrSc_f32)
                        for n in cutlass.range_constexpr(cute.size(rP_nm.shape[0])):
                            rP_nm[n, None].store(rP_nm[n, None].load() * tPrSc_f32.load())
                        rPt.store(rPt_f32.load().to(dtype))
                        cute.arch.sync_warp()

                        # load already waited pt.empty before TMA-loading sP; acquire hits immediately
                        with pt.produce():
                            cute.copy(tiled_copy_r2s, rPt_copy, tSR_cur)
                            self.compute_bar.sync()
                else:
                    # 1. Load S^T from TMEM (st.consume exit emits release_fence="tmem_load")
                    with st.consume():
                        rS_t2r = cute.make_rmem_tensor(tdPcdP_t2r.shape, Float32)
                        cute.copy(tiled_copy_t2r, tStS_t2r, rS_t2r)
                        self.compute_bar.sync()

                    # 2. Center before scaling when bwd_stats are supplied so tied extreme logits
                    #    yield exactly 0 before exp2; otherwise center against natural-log LSE.
                    rS_nm = reshape_acc_to_mn(rS_t2r[(None, 0), None, None])
                    if const_expr(self.has_bwd_stats):
                        scale_log2 = params.softmax_scale * Float32(LOG2_E)
                        for n in cutlass.range_constexpr(cute.size(rS_nm.shape[0])):
                            rS_nm[n, None].store((rS_nm[n, None].load() - tdPrLse_f32.load()) * scale_log2)
                    else:
                        for n in cutlass.range_constexpr(cute.size(rS_nm.shape[0])):
                            rS_nm[n, None].store(
                                (rS_nm[n, None].load() * params.softmax_scale - tdPrLse_f32.load()) * Float32(LOG2_E)
                            )

                    # 3. Apply validity bitmask (force masked rows to -inf -> P = 0) and clamp <= 0.0
                    num_rows = cute.size(rS_nm.shape[0])
                    rRowValid = cute.make_rmem_tensor((num_rows,), Int32)
                    rBitmask = cute.make_rmem_tensor((self.cluster_tile_n // 32,), Uint32)
                    with bitmask.consume() as h_bm:
                        for w in cutlass.range_constexpr(cute.size(rBitmask)):
                            rBitmask[w] = params.sBitmask[w, h_bm.index]
                        self.compute_bar.sync()

                    for n in cutlass.range_constexpr(num_rows):
                        m_coord = cS_nm[n, 0][0]
                        valid = Boolean(False)
                        for w in cutlass.range_constexpr(cute.size(rBitmask)):
                            in_word = Boolean((m_coord >> Int32(5)) == Int32(w))
                            bit_set = Boolean(((rBitmask[w] >> Uint32(m_coord % Int32(32))) & Uint32(1)) != Uint32(0))
                            valid = valid | (in_word & bit_set)
                        rRowValid[n] = Int32(1) if valid else Int32(0)
                        rS_cur = rS_nm[n, None]
                        for i in cutlass.range_constexpr(cute.size(rS_cur)):
                            rS_cur[i] = cutlass.min(rS_cur[i], Float32(0.0)) if valid else -Float32.inf

                    # 4. P^T = exp2(exponent) (* inv_sum when has_bwd_stats)
                    for i in cutlass.range_constexpr(0, cute.size(rS_t2r), 2):
                        rS_t2r[i] = cute.math.exp2(rS_t2r[i], fastmath=True)
                        rS_t2r[i + 1] = cute.math.exp2(rS_t2r[i + 1], fastmath=True)
                    if const_expr(self.has_bwd_stats):
                        for n in cutlass.range_constexpr(cute.size(rS_nm.shape[0])):
                            rS_nm[n, None].store(rS_nm[n, None].load() * tdPrInvSum_f32.load())
                    rPt_f32 = rS_t2r
                    rPt.store(rPt_f32.load().to(dtype))

                    # 5. Stage P^T into sP/sPt
                    if const_expr(self.merged_dS):
                        # P and dS share one 16 KiB buffer: wait prior TMA store + MMA dSt consumption
                        if leader_warp:
                            cute.arch.cp_async_bulk_wait_group(0, read=True)
                        self.compute_bar.sync()
                        h_dst = dst.acquire()
                    with pt.produce():
                        cute.copy(tiled_copy_r2s, rPt_copy, tSR_sPt[None, None, None, 0])
                        self.compute_bar.sync()

                # Load dP^T from TMEM (dpt.consume exit emits release_fence="tmem_load")
                with dpt.consume():
                    tdPrdP_t2r = cute.make_rmem_tensor(tdPcdP_t2r.shape, Float32)
                    cute.copy(tiled_copy_t2r, tdPtdP_t2r, tdPrdP_t2r)
                    self.compute_bar.sync()

                # dS = P * (dP - dPsum) * scale
                rdP_nm = reshape_acc_to_mn(tdPrdP_t2r[(None, 0), None, None])
                for n in cutlass.range_constexpr(cute.size(rdP_nm.shape[0])):
                    rdP_nm[n, None].store(rdP_nm[n, None].load() - tdPrdPsum_f32.load())

                if const_expr(self.recompute_p):
                    for n in cutlass.range_constexpr(cute.size(rdP_nm.shape[0])):
                        valid = Boolean(rRowValid[n] != Int32(0))
                        rdP_cur = rdP_nm[n, None]
                        for i in cutlass.range_constexpr(cute.size(rdP_cur)):
                            rdP_cur[i] = rdP_cur[i] if valid else Float32(0.0)

                rPt.store((rPt_f32.load() * (tdPrdP_t2r.load() * params.softmax_scale)).to(dtype))

                # Stage dS^T and TMA-store dS -> GMEM
                if const_expr(not self.merged_dS):
                    if leader_warp:
                        cute.arch.cp_async_bulk_wait_group(0, read=True)
                    self.compute_bar.sync()
                    h_dst = dst.acquire()
                else:
                    # Wait for MMA to finish reading THIS group's sPt before overwriting shared buffer
                    pt.tail()

                cute.copy(tiled_copy_r2s, rPt_copy, tRS_sdSt[None, None, None, h_dst.index])
                cute.arch.fence_view_async_shared()
                self.compute_bar.sync()
                h_dst.commit()

                if leader_warp:
                    cute.copy(params.tma_atom_dS, tS_sdS[None, h_dst.index], tG_gdS[None, n_block])
                    cute.arch.cp_async_bulk_commit_group()

            h_dpsum.release()
            if const_expr(self.recompute_p):
                h_lse.release()
            work.advance()

        # Drain final dS TMA store before exiting SMEM lifetime (required by check_bulk_copies)
        if leader_warp:
            cute.arch.cp_async_bulk_wait_group(0, read=True)
        self.compute_bar.sync()
        return dpsum, stats, p_in, st, bitmask, dpt, pt, dst, work

    @role(range(4, 8))
    @cute.jit
    def epilogue(
        self,
        params: MainBwdParams,
        *,
        tmem: Tmem,
        dv: Consumer,
        dkr: Consumer,
        work: WorkCursor,
        me: Local,
    ):
        """Drain TMEM ``dV`` (and optional fused ``dK_rope``) through SMEM and scatter to GMEM.

        Uses relaxed GPU-scope FP32x4 ``red.add`` in non-deterministic mode, or chains duplicate
        key indices within the 64-key tile into each CTA's private FP32 slice in deterministic mode.
        With per-occurrence storage, scatter is deferred and this role only stores contiguous rows.
        """
        tidx = me.tid
        warp_idx = me.warp
        cta_rank = self.cluster.rank()
        wg_half = warp_idx // Int32(2)

        thr_PtdOt = params.tiled_mma_PtdOt.get_slice(cta_rank)
        tdVtdV = cute.make_tensor(tmem.ptr("dV"), params.tdVtdV_layout)[(None, None), 0, 0, None]

        copy_atom_t2r = cute.make_copy_atom(
            tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(32)),
            Float32,
        )
        tiled_copy_t2r = tcgen05.make_tmem_copy(copy_atom_t2r, tdVtdV[None, None, 0])
        thr_copy_t2r = tiled_copy_t2r.get_slice(tidx)
        tdVtdV_t2r_all = thr_copy_t2r.partition_S(tdVtdV)

        cdVmma = cute.make_identity_tensor(self.mma_tiler_PtdOt[:2])
        tdVcdVmma_t2r = thr_copy_t2r.partition_D(thr_PtdOt.partition_C(cdVmma)[(None, None), 0, 0])

        tiled_copy_r2s = tiled_copy_2d_by_width(Float32, 4, 64)
        thr_copy_r2s = tiled_copy_r2s.get_slice(tidx % Int32(64))
        tiled_copy_s2r = tiled_copy_2d_by_threads(Float32, 8, 128, 4)
        thr_copy_s2r = tiled_copy_s2r.get_slice(tidx)

        tRS_sdV = thr_copy_r2s.partition_D(params.sdV)
        tSR_sdV = thr_copy_s2r.partition_S(params.sdV)
        cdV = cute.make_identity_tensor(cute.product_each(params.sdV.shape[:2]))
        tdVcdV = thr_copy_s2r.partition_S(cdV)
        rows_per_thread = cute.size(tSR_sdV.shape[1])
        slabs = self.num_epi_stages_dV // 2

        mdV_base = params.mdV
        mdK_base = params.mdK
        if const_expr(self.deterministic):
            cta_global_id = Int32(2) * cute.arch.make_warp_uniform(cute.arch.cluster_idx()[0]) + cta_rank
            mdV_base = cute.make_tensor(
                mdV_base.iterator + Int64(cta_global_id) * params.dv_worker_stride, mdV_base.layout
            )
            if const_expr(self.fuse_dk_rope):
                mdK_base = cute.make_tensor(
                    mdK_base.iterator + Int64(cta_global_id) * params.dk_worker_stride,
                    mdK_base.layout,
                )

        if const_expr(self.fuse_dk_rope):
            thr_dKr = params.tiled_mma_dKr.get_slice(cta_rank)
            tdKrtdKr = cute.make_tensor(tmem.ptr("dKr"), params.tdKrtdKr_layout)[(None, None), 0, 0, None]
            tiled_copy_t2r_dKr = tcgen05.make_tmem_copy(copy_atom_t2r, tdKrtdKr[None, None, 0])
            thr_copy_t2r_dKr = tiled_copy_t2r_dKr.get_slice(tidx)
            tdKrtdKr_t2r_all = thr_copy_t2r_dKr.partition_S(tdKrtdKr)
            cdKmma = cute.make_identity_tensor(self.mma_tiler_dKr[:2])
            tdKcdKmma_t2r = thr_copy_t2r_dKr.partition_D(thr_dKr.partition_C(cdKmma)[(None, None), 0, 0])
            tdKrdK_cur_shape = tdKcdKmma_t2r[None, None, 0].shape
            tRS_rdK_cur_shape = tRS_sdV[None, None, None, 0].shape
            tSR_rdK_shape = tSR_sdV[None, None, None, 0].shape + (2,)

        tdVrdV_cur_shape = tdVcdVmma_t2r[None, None, 0].shape
        tRS_rdV_cur_shape = tRS_sdV[None, None, None, 0].shape
        tdVrdV_out_shape = tSR_sdV[None, None, None, 0].shape + (2,)
        while work.valid:
            num_groups = self._group_count(params, work.item)
            m_block, head_idx, batch_idx = work.item
            if const_expr(self.varlen):
                k_off, seqlen_k = resolve_varlen_kv_span(
                    params.mCuSeqlensQ, params.mCuSeqlensK, m_block, me.lane, causal=self.is_causal
                )
                b = Int32(0)
            else:
                b = batch_idx
                k_off = Int32(0)
                seqlen_k = (
                    m_block + Int32(1) + params.seqlen_k_static - params.seqlen_q_static
                    if const_expr(self.is_causal)
                    else params.seqlen_k_static
                )

            mdV_cur = self._offset_k_3d(mdV_base, b, k_off, head_idx)
            mdK_cur = self._offset_k_3d(mdK_base, b, k_off, head_idx) if const_expr(self.fuse_dk_rope) else None
            mIndexTopk_cur = (
                params.mIndexTopk[None, m_block] if const_expr(self.varlen) else params.mIndexTopk[None, m_block, b]
            )

            for n_block_group in cutlass.range(num_groups, unroll=1):
                n_block = Int32(2) * n_block_group + cta_rank

                if const_expr(not self.store_occurrences):
                    rIdxTopK = cute.make_rmem_tensor((rows_per_thread,), Int32)
                    rDupInfo = cute.make_rmem_tensor((rows_per_thread,), Int32)
                    cta_has_dup = Int32(0)
                    if const_expr(self.deterministic):
                        if tidx < Int32(self.tile_n):
                            params.sEpiIdx[tidx] = load_index_clamped(
                                mIndexTopk_cur, n_block * Int32(self.tile_n) + tidx, seqlen_k
                            )
                        self.epi_bar.sync()
                        cta_has_dup = build_smem_dup_chain(
                            params.sEpiIdx,
                            params.sEpiDupInfo,
                            params.sEpiHasDup,
                            self.tile_n,
                            tidx,
                            self.epi_bar,
                            seqlen_k,
                            sync_after=False,
                        )
                        for j in cutlass.range_constexpr(rows_per_thread):
                            r_self = tdVcdV[0, j, 0][0]
                            rIdxTopK[j] = params.sEpiIdx[r_self]
                            rDupInfo[j] = params.sEpiDupInfo[r_self]
                    else:
                        for j in cutlass.range_constexpr(rows_per_thread):
                            rIdxTopK[j] = load_index_clamped(
                                mIndexTopk_cur, n_block * Int32(self.tile_n) + tdVcdV[0, j, 0][0], seqlen_k
                            )

                for split in cutlass.range_constexpr(self.num_hdimv_splits):
                    with dv.consume() as h_dv:
                        tdVtdV_t2r = tdVtdV_t2r_all[None, None, None, h_dv.index]
                        for i in cutlass.range_constexpr(4):
                            tdVrdV_cur = cute.make_rmem_tensor(tdVrdV_cur_shape, Float32)
                            cute.copy(tiled_copy_t2r, tdVtdV_t2r[None, None, i], tdVrdV_cur)
                            tRS_rdV_cur = cute.make_tensor(tdVrdV_cur.iterator, tRS_rdV_cur_shape)

                            stage = Int32(slabs) * wg_half + Int32(i % slabs)
                            cute.copy(tiled_copy_r2s, tRS_rdV_cur, tRS_sdV[None, None, None, stage])
                            self.epi_bar.sync()

                            tSR_rdV = cute.make_rmem_tensor(tdVrdV_out_shape, Float32)
                            for w in cutlass.range_constexpr(2):
                                cute.copy(
                                    tiled_copy_s2r,
                                    tSR_sdV[None, None, None, slabs * w + (i % slabs)],
                                    tSR_rdV[None, None, None, w],
                                )

                            if const_expr(self.store_occurrences):
                                # The reduction resolves duplicate and invalid positions, not the scatter warp.
                                for j in cutlass.range_constexpr(rows_per_thread):
                                    slot = n_block * self.tile_n + tdVcdV[0, j, 0][0]
                                    if slot < params.topk_length:
                                        row = m_block * params.topk_length + slot
                                        col = tdVcdV[0, j, 0][1] + (self.hdimv // 2) * split + 32 * i
                                        for w in cutlass.range_constexpr(2):
                                            vec = (col + (self.hdimv // 4) * w) // 4
                                            tgt = cute.local_tile(mdV_cur[Int64(row), None], (4,), (vec,))
                                            cute.autovec_copy(tSR_rdV[None, j, 0, w], tgt)
                            else:
                                scatter_fp32x4_2half(
                                    mdV_cur,
                                    params.sdV,
                                    tSR_rdV,
                                    tdVcdV,
                                    rIdxTopK,
                                    rDupInfo,
                                    params.sEpiDupInfo,
                                    cta_has_dup,
                                    seqlen_k,
                                    (self.hdimv // 2) * split + 32 * i,
                                    self.hdimv // 4,
                                    i % slabs,
                                    self.tile_n,
                                    self.deterministic,
                                )

                            # One slab per half: all S2R reads (including duplicate
                            # chains) must finish before the next R2S overwrite.
                            if const_expr(slabs == 1 or i == 3):
                                self.epi_bar.sync()

                if const_expr(self.fuse_dk_rope):
                    with dkr.consume() as h_dkr:
                        tdKrtdKr_t2r = tdKrtdKr_t2r_all[None, None, None, h_dkr.index]
                        tdKrdK_cur = cute.make_rmem_tensor(tdKrdK_cur_shape, Float32)
                        cute.copy(tiled_copy_t2r_dKr, tdKrtdKr_t2r[None, None, 0], tdKrdK_cur)
                        tRS_rdK_cur = cute.make_tensor(tdKrdK_cur.iterator, tRS_rdK_cur_shape)

                        stage = Int32(2) * wg_half
                        cute.copy(tiled_copy_r2s, tRS_rdK_cur, tRS_sdV[None, None, None, stage])
                        cute.arch.fence_view_async_shared()
                        self.epi_bar.sync()

                        tSR_rdK = cute.make_rmem_tensor(tSR_rdK_shape, Float32)
                        for w in cutlass.range_constexpr(2):
                            cute.copy(
                                tiled_copy_s2r,
                                tSR_sdV[None, None, None, 2 * w],
                                tSR_rdK[None, None, None, w],
                            )
                        scatter_fp32x4_2half(
                            mdK_cur,
                            params.sdV,
                            tSR_rdK,
                            tdVcdV,
                            rIdxTopK,
                            rDupInfo,
                            params.sEpiDupInfo,
                            cta_has_dup,
                            seqlen_k,
                            0,
                            self.tile_dV[1],
                            0,
                            self.tile_n,
                            self.deterministic,
                        )
                        self.epi_bar.sync()

                if const_expr(self.deterministic):
                    cute.arch.fence_acq_rel_cta()
                    self.epi_bar.sync()

            work.advance()
        return dv, dkr, work


@jit_cache
def compile_main_bwd(op: SparseMlaBwdMainKernel):
    """Compile ``SparseMlaBwdMainKernel`` with TVM-FFI and fully dynamic sequence/top_k shapes."""
    dtype_cute = op.dtype_cute
    nheads = op.nheads
    hdim = op.hdim
    hdimv = op.hdimv
    recompute_p = op.recompute_p
    varlen = op.varlen
    deterministic = op.deterministic
    has_bwd_stats = op.has_bwd_stats
    tile_m = op.tile_m
    has_rope = op.has_rope
    fuse_dk = op.fuse_dk_rope

    sym = cute.sym_int
    b, b_plus_1, s_q, s_k, padded_k, top_k = sym(), sym(), sym(), sym(), sym(), sym()
    num_groups = sym()
    det_slices = sym()
    q_lead = (sym(),) if varlen else (b, s_q)
    k_lead = (sym(),) if varlen else (b, s_k)

    div16 = 128 // dtype_cute.width  # 8
    div32 = 4  # 16B / 4B

    mdO = make_compact_fake(dtype_cute, (*q_lead, nheads, hdimv), div16)
    mV = make_strided_fake(dtype_cute, (*k_lead, 1, hdimv), div16)
    mQv = make_compact_fake(dtype_cute, (*q_lead, nheads, hdimv), div16)
    mP = make_compact_fake(dtype_cute, (*q_lead, nheads, padded_k), div16) if not recompute_p else None
    dv_shape = (det_slices, *k_lead, 1, hdimv) if deterministic else (*k_lead, 1, hdimv)
    if op.store_occurrences:
        dv_shape = (b, sym(), 1, hdimv)
    mdV = make_strided_fake(Float32, dv_shape, div32)
    mdS = make_compact_fake(dtype_cute, (*q_lead, nheads, padded_k), div16)
    mIndexTopk = make_strided_fake(op.index_dtype, (*q_lead, top_k), 1)
    mScaleP = make_compact_fake(Float32, (*q_lead, num_groups, tile_m), div32) if not recompute_p else None
    mdPsum = make_compact_fake(Float32, (*q_lead, tile_m), div32)
    mQ = make_compact_fake(dtype_cute, (*q_lead, nheads, hdim), div16) if has_rope else None
    mK = make_strided_fake(dtype_cute, (*k_lead, 1, hdim), div16) if has_rope else None
    mLseLog2 = make_compact_fake(Float32, (*q_lead, tile_m), div32) if recompute_p else None
    mInvSum = make_strided_fake(Float32, (*q_lead, nheads), 1) if (recompute_p and has_bwd_stats) else None
    dk_shape = (det_slices, *k_lead, 1, hdim) if deterministic else (*k_lead, 1, hdim)
    mdK = make_strided_fake(Float32, dk_shape, div32) if fuse_dk else None
    mCuQ = make_compact_fake(Int32, (b_plus_1,), 1) if varlen else None
    mCuK = make_compact_fake(Int32, (b_plus_1,), 1) if varlen else None

    return compile_tvm_ffi(
        op,
        mdO,
        mV,
        mQv,
        mP,
        mdV,
        mdS,
        mIndexTopk,
        Float32(1.0),
        mScaleP,
        mdPsum,
        mQ,
        mK,
        mLseLog2,
        mInvSum,
        mdK,
        mCuQ,
        mCuK,
        name="sparse_mla_bwd_main",
        opt_level=2,
        gpu_arch=get_compile_target().gpu_arch,
    )
