"""Unified native warpdrive sparse MLA backward dQ / dQv kernel (``H <= 64`` and ``H > 64``).

A single parameterized ``WarpSpecialized`` kernel covering both regimes:
- ``H <= 64``: ``SingleCta()``, ``tile_m=64``, whole-row 512-dim ``V`` gather, two 256-dim ``dQv``
  N-tiles packed into the lower and upper 16-lane halves of TMEM columns ``[64, 320)``.
- ``H > 64``: ``Cluster(1, 2, pair=False)``, ``tile_m=128``, N-multicast ``dS`` across the 2 CTAs,
  each CTA gathering its own 256-dim half of ``V`` (and CTA 0 also computing ``dQ``).

Both modes share 64-key whole-row ``cp.async`` gather with 2-block-ahead index prefetch,
``ClusterLaunchControl(stages=1)``, arbitrary runtime ``top_k >= 1`` (with 128-padded ``dS``), and ``sdQ`` aliasing
``sdQv`` in SMEM.
"""

from __future__ import annotations

from dataclasses import dataclass

import cuda.bindings.driver as cuda
import cutlass
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass import Float32, Int32, Int64, const_expr, cute
from cutlass.cute.nvgpu import cpasync, tcgen05

from attn_gym.sparse.gather_attn.impl.warpdrive_mla_bwd.gather import (
    CpAsyncGatherWholeRow,
    group_bs_modes,
    live_groups,
    make_compact_fake,
    make_strided_fake,
    select_modes,
    sparse_mla_qhead_tile,
)
from attn_gym.sparse.gather_attn.impl.warpdrive_mla_fwd import resolve_varlen_kv_span
from attn_gym.warpdrive import (
    Cluster,
    ClusterLaunchControl,
    Consumer,
    Local,
    NamedBarrier,
    Producer,
    Raster,
    Ring,
    SingleCta,
    SmemPlan,
    StageView,
    Threads,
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
from attn_gym.warpdrive.primitives.tma_tiles import TiledTma, tma_partition_tiles, wrap_tma


@dataclass(frozen=True)
class DqDqvParams:
    """Kernel-side GEMMs, TMA atoms, SMEM views, and epilogue layouts for ``dQ`` / ``dQv``."""

    tiled_mma_k: cute.TiledMma | None
    tiled_mma_v: cute.TiledMma
    tma_atom_dS: TiledTma
    mdS: cute.Tensor
    mK: cute.Tensor | None
    mV: cute.Tensor
    tma_atom_dQ: cute.CopyAtom | None
    mdQ: cute.Tensor | None
    tma_atom_dQv: cute.CopyAtom
    mdQv: cute.Tensor
    mIdxTopK: cute.Tensor
    mCuSeqlensQ: cute.Tensor | None
    mCuSeqlensK: cute.Tensor | None
    seqlen_q_per_batch: Int32
    seqlen_k_static: Int32
    # SMEM buffers
    sdS: cute.Tensor
    sK: cute.Tensor | None
    sKt: cute.Tensor | None
    sV: cute.Tensor
    sVt0: cute.Tensor
    sVt1: cute.Tensor | None
    sdQ: cute.Tensor | None
    sdQv: cute.Tensor
    # Epilogue tiles and layouts
    epi_tile_dQ: cute.Tile | None
    epi_tile_dQv: cute.Tile
    tdQtAcc_layout: cute.Layout | None
    tdQvtAcc_layout: cute.Layout


class SparseMlaBwdDqDqvKernel(WarpSpecialized):
    """Unified sparse MLA backward ``dQ = dS @ K`` and ``dQv = dS @ V`` kernel.

    Partitioning across the two head-count regimes (one query token per work item):
      - ``H <= 64`` (1-CTA ``SingleCta()``, ``tile_m=64``): the single CTA gathers all 512
        features of ``V`` (plus optional 64-dim ``K``) per 64-key block and accumulates two
        256-dim ``dQv`` N-tiles packed into the lower and upper 16-lane halves of TMEM columns
        ``[64, 320)``, alongside optional ``dQ`` in TMEM columns ``[0, 64)``.
      - ``H > 64`` (2-CTA N-cluster ``Cluster(1, 2, pair=False)``, ``tile_m=128``): ``dS`` is
        N-multicast across both CTAs, each CTA gathers and accumulates its own 256-dim half of
        ``V`` into ``dQv``, and CTA 0 additionally gathers 64-dim ``K`` and computes ``dQ``.

    Both regimes share 64-key whole-row ``cp.async`` gather with 2-block-ahead index prefetch,
    ``ClusterLaunchControl(stages=1)`` scheduling, runtime ``top_k`` (multiples of 128), and
    ``sdQ`` aliasing ``sdQv`` in the 2-stage TMA epilogue ring.
    """

    def __init__(
        self,
        dtype_cute: type,
        nheads: int,
        head_dim_k: int,
        head_dim_v: int,
        varlen: bool,
        is_causal: bool = False,
        index_dtype: type = Int32,
    ):
        assert head_dim_k in (0, 64), f"expected head_dim_k in (0, 64), got {head_dim_k}"
        assert head_dim_v == 512, f"expected head_dim_v == 512, got {head_dim_v}"
        assert dtype_cute.width == 16
        assert index_dtype in (Int32, Int64), f"expected Int32 or Int64 index_dtype, got {index_dtype}"

        self.dtype_cute = dtype_cute
        self.index_dtype = index_dtype
        self.dtype_bits = dtype_cute.width
        self.nheads = nheads
        self.head_dim_k = head_dim_k
        self.head_dim_v = head_dim_v
        self.varlen = varlen
        self.is_causal = is_causal
        self.compute_dq = head_dim_k > 0
        self.is_h64 = nheads <= 64
        self.tile_m = sparse_mla_qhead_tile(nheads)  # 64 or 128
        self.tile_k = 64
        self.hdimv_ntile = 256
        self.gather_hdim_v = 512 if self.is_h64 else 256
        self.num_hdimv_ntiles_per_cta = 2 if self.is_h64 else 1

        self.mma_tiler_dQv = (self.tile_m, self.hdimv_ntile, self.tile_k)
        self.mma_tiler_dQ = (self.tile_m, self.head_dim_k, self.tile_k) if self.compute_dq else None

        self.num_stages_ds = 4 if self.is_h64 else 5
        self.num_stages_kv = 2 if self.is_h64 else 3
        self.num_stages_acc = 1
        self.num_stages_epi = 2

        self.cluster = SingleCta() if self.is_h64 else Cluster(1, 2, pair=False)
        self.work = WorkStream(
            mapping=Raster(),
            schedule=ClusterLaunchControl(stages=1),
            scheduler_warp=6,
        )
        self.epi_bar = NamedBarrier(128)

        # SMEM plan: sdQ aliases sdQv (identical epilogue tile shape in both H<=64 and H>64)
        plan = SmemPlan()
        ds_buf = plan.buffer("dS", dtype_cute, align=1024)
        v_buf = plan.buffer("V", dtype_cute, align=1024)
        k_buf = plan.buffer("K", dtype_cute, align=1024) if self.compute_dq else None
        dqv_buf = plan.buffer("dQv", dtype_cute, align=1024)
        if self.compute_dq:
            plan.buffer("dQ", dtype_cute, align=1024, overlaps=dqv_buf)
        self.smem_plan = plan

        # TMEM plan: dQ [0, 64) + dQv [64, 320). At H<=64, dQv N-tile 1 sits in lanes 16-31 of
        # the same [64, 320) columns (tmem_lane_half_offset = 16 << 16).
        tmem_plan = TmemPlan()
        if self.compute_dq:
            tmem_plan = tmem_plan.region("dQ", self.head_dim_k, self.num_stages_acc)
        tmem_plan = tmem_plan.region("dQv", self.hdimv_ntile, self.num_stages_acc)
        self.tmem_plan = tmem_plan

        ds_bytes = self.tile_m * self.tile_k * 2
        self.ds = Ring(
            self.num_stages_ds,
            Tma(ds_bytes, multicast=() if self.is_h64 else "n"),
            Umma,
            buffer=ds_buf,
        )
        kv_buffers = {"V": v_buf, "K": k_buf} if self.compute_dq else v_buf
        self.kv = Ring(self.num_stages_kv, Threads, Umma, buffer=kv_buffers)
        self.acc = Ring(self.num_stages_acc, Umma, Warps, release_fence="tmem_load")

    @cute.jit
    def __call__(
        self,
        mdS: cute.Tensor,  # (b, s_q, h, topk) or (total_q, h, topk)
        mK: cute.Tensor | None,  # (b, s_k, d) or (total_k, d)
        mV: cute.Tensor,  # (b, s_k, dv) or (total_k, dv)
        mdQ: cute.Tensor | None,  # (b, s_q, h, d) or (total_q, h, d)
        mdQv: cute.Tensor,  # (b, s_q, h, dv) or (total_q, h, dv)
        mIdxTopK: cute.Tensor,  # (b, s_q, topk) or (total_q, topk)
        mCuSeqlensQ: cute.Tensor | None,
        mCuSeqlensK: cute.Tensor | None,
        stream: cuda.CUstream,
    ):
        dtype = mdS.element_type

        if const_expr(not self.varlen):
            seqlen_q_per_batch = Int32(mdS.shape[1])
            seqlen_k_static = Int32(mV.shape[1])
            total_q = Int32(mdS.shape[0] * mdS.shape[1])

            mdS_flat = group_bs_modes(mdS)
            mdQv_flat = group_bs_modes(mdQv)
            mdQ_flat = group_bs_modes(mdQ) if const_expr(self.compute_dq) else None
            mIdx_flat = group_bs_modes(mIdxTopK)
            # (b, s_k, d) -> (s_k, d, b)
            mV_kdb = select_modes(mV, [1, 2, 0])
            mK_kdb = select_modes(mK, [1, 2, 0]) if const_expr(self.compute_dq) else None
        else:
            seqlen_q_per_batch = Int32(0)
            seqlen_k_static = Int32(0)
            total_q = Int32(mdS.shape[0])
            mdS_flat = mdS
            mdQv_flat = mdQv
            mdQ_flat = mdQ
            mIdx_flat = mIdxTopK
            mV_kdb = mV
            mK_kdb = mK

        # Permute to (M, K/N, L) = (h, d/topk, total_q) and (topk, total_q)
        mdS_mkl = select_modes(mdS_flat, [1, 2, 0])
        mdQv_mnl = select_modes(mdQv_flat, [1, 2, 0])
        mdQ_mnl = select_modes(mdQ_flat, [1, 2, 0]) if const_expr(self.compute_dq) else None
        mIdx_kl = select_modes(mIdx_flat, [1, 0])
        dq_layout = LayoutEnum.from_tensor(mdQv_mnl)

        # Tiled MMAs (1-CTA CtaGroup.ONE)
        cg = tcgen05.CtaGroup.ONE
        K_maj = cute.nvgpu.OperandMajorMode.K
        MN_maj = cute.nvgpu.OperandMajorMode.MN

        tiled_mma_v = sm100_utils.make_trivial_tiled_mma(
            dtype, dtype, K_maj, MN_maj, Float32, cg, self.mma_tiler_dQv[:2]
        )
        # Gather view MMA (K-major B for 64 keys x gather_hdim_v SW128 layout)
        tiled_mma_gather = sm100_utils.make_trivial_tiled_mma(
            dtype, dtype, K_maj, K_maj, Float32, cg, (self.tile_m, self.tile_k)
        )
        tiled_mma_k = (
            sm100_utils.make_trivial_tiled_mma(dtype, dtype, K_maj, MN_maj, Float32, cg, self.mma_tiler_dQ[:2])
            if const_expr(self.compute_dq)
            else None
        )

        # Epilogue tile shapes (identical for dQ and dQv -> sdQ aliases sdQv)
        epi_tile_dQv = sm100_utils.compute_epilogue_tile_shape(self.mma_tiler_dQv, False, dq_layout, dtype)
        epi_tile_dQ = (
            sm100_utils.compute_epilogue_tile_shape(self.mma_tiler_dQ, False, dq_layout, dtype)
            if const_expr(self.compute_dq)
            else None
        )

        # SMEM layouts
        sdS_layout = sm100_utils.make_smem_layout_a(tiled_mma_v, self.mma_tiler_dQv, dtype, self.num_stages_ds)
        sV_layout = sm100_utils.make_smem_layout_b(
            tiled_mma_gather,
            (self.tile_m, self.tile_k, self.gather_hdim_v),
            dtype,
            self.num_stages_kv,
        )
        sVt_layout = sm100_utils.make_smem_layout_b(tiled_mma_v, self.mma_tiler_dQv, dtype, self.num_stages_kv)
        sV_stage_elems = cute.cosize(cute.select(sV_layout, mode=[0, 1, 2]))
        if const_expr(self.is_h64):
            sVt_layout_outer = cute.append(
                cute.select(sVt_layout.outer, mode=[0, 1, 2]),
                cute.make_layout(self.num_stages_kv, stride=sV_stage_elems),
            )
        else:
            sVt_layout_outer = sVt_layout.outer

        sdQv_layout = sm100_utils.make_smem_layout_epi(dtype, dq_layout, epi_tile_dQv, self.num_stages_epi)
        sK_layout = sKt_layout = sdQ_layout = None
        if const_expr(self.compute_dq):
            sK_layout = sm100_utils.make_smem_layout_b(
                tiled_mma_gather,
                (self.tile_m, self.tile_k, self.head_dim_k),
                dtype,
                self.num_stages_kv,
            )
            sKt_layout = sm100_utils.make_smem_layout_b(tiled_mma_k, self.mma_tiler_dQ, dtype, self.num_stages_kv)
            sdQ_layout = sm100_utils.make_smem_layout_epi(dtype, dq_layout, epi_tile_dQ, self.num_stages_epi)

        # TMA atoms: dS load (N-multicast when H>64) and dQ / dQv stores
        dS_op = sm100_utils.cluster_shape_to_tma_atom_A(self.cluster.shape, tiled_mma_v.thr_id)
        tma_atom_dS, tma_tensor_dS = cute.nvgpu.make_tiled_tma_atom_A(
            dS_op,
            mdS_mkl,
            cute.slice_(sdS_layout, (None, None, None, 0)),
            self.mma_tiler_dQv,
            tiled_mma_v,
            self.cluster.layout_vmnk().shape,
        )
        tma_atom_dS = wrap_tma(tma_atom_dS, 1 if self.is_h64 else 2)
        tma_atom_dQv, tma_tensor_dQv = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(),
            mdQv_mnl,
            cute.select(sdQv_layout, mode=[0, 1]),
            epi_tile_dQv,
        )
        tma_atom_dQ = tma_tensor_dQ = None
        if const_expr(self.compute_dq):
            tma_atom_dQ, tma_tensor_dQ = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(),
                mdQ_mnl,
                cute.select(sdQ_layout, mode=[0, 1]),
                epi_tile_dQ,
            )

        bound = self.work.bind((total_q, 1, 1))
        self.kernel(
            tiled_mma_k,
            tiled_mma_v,
            tma_atom_dS,
            tma_tensor_dS,
            mK_kdb,
            mV_kdb,
            tma_atom_dQ,
            tma_tensor_dQ,
            tma_atom_dQv,
            tma_tensor_dQv,
            mIdx_kl,
            mCuSeqlensQ,
            mCuSeqlensK,
            seqlen_q_per_batch,
            seqlen_k_static,
            sdS_layout,
            sK_layout,
            sKt_layout,
            sV_layout,
            sVt_layout,
            sVt_layout_outer,
            sdQ_layout,
            sdQv_layout,
            bound,
        ).launch(**self.launch_config(bound), stream=stream)

    @cute.kernel
    def kernel(
        self,
        tiled_mma_k: cute.TiledMma | None,
        tiled_mma_v: cute.TiledMma,
        tma_atom_dS: TiledTma,
        mdS: cute.Tensor,
        mK: cute.Tensor | None,
        mV: cute.Tensor,
        tma_atom_dQ: cute.CopyAtom | None,
        mdQ: cute.Tensor | None,
        tma_atom_dQv: cute.CopyAtom,
        mdQv: cute.Tensor,
        mIdxTopK: cute.Tensor,
        mCuSeqlensQ: cute.Tensor | None,
        mCuSeqlensK: cute.Tensor | None,
        seqlen_q_per_batch: Int32,
        seqlen_k_static: Int32,
        sdS_layout,
        sK_layout,
        sKt_layout,
        sV_layout,
        sVt_layout,
        sVt_layout_outer,
        sdQ_layout,
        sdQv_layout,
        bound,
    ):
        layouts = {"dS": sdS_layout, "V": sV_layout, "dQv": sdQv_layout}
        if const_expr(self.compute_dq):
            layouts["K"] = sK_layout
            layouts["dQ"] = sdQ_layout
        self.begin_roles(work=bound, layouts=layouts)

        sV = self.buffer("V")
        dtype = sV.element_type
        epi_tile_dQv = sm100_utils.compute_epilogue_tile_shape(self.mma_tiler_dQv, False, LayoutEnum.ROW_MAJOR, dtype)
        epi_tile_dQ = (
            sm100_utils.compute_epilogue_tile_shape(self.mma_tiler_dQ, False, LayoutEnum.ROW_MAJOR, dtype)
            if const_expr(self.compute_dq)
            else None
        )
        sVt0 = cute.make_tensor(cute.recast_ptr(sV.iterator, sVt_layout.inner, dtype), sVt_layout_outer)
        sVt1 = (
            cute.make_tensor(
                cute.recast_ptr(sV.iterator + self.hdimv_ntile * self.tile_k, sVt_layout.inner, dtype),
                sVt_layout_outer,
            )
            if const_expr(self.is_h64)
            else None
        )
        sK = self.buffer("K") if const_expr(self.compute_dq) else None
        sKt = (
            cute.make_tensor(cute.recast_ptr(sK.iterator, sKt_layout.inner, dtype), sKt_layout.outer)
            if const_expr(self.compute_dq)
            else None
        )

        tdQvtAcc_layout = tiled_mma_v.make_fragment_C(
            cute.append(tiled_mma_v.partition_shape_C(self.mma_tiler_dQv[:2]), self.num_stages_acc)
        ).layout
        tdQtAcc_layout = (
            tiled_mma_k.make_fragment_C(
                cute.append(tiled_mma_k.partition_shape_C(self.mma_tiler_dQ[:2]), self.num_stages_acc)
            ).layout
            if const_expr(self.compute_dq)
            else None
        )

        params = DqDqvParams(
            tiled_mma_k=tiled_mma_k,
            tiled_mma_v=tiled_mma_v,
            tma_atom_dS=tma_atom_dS,
            mdS=mdS,
            mK=mK,
            mV=mV,
            tma_atom_dQ=tma_atom_dQ,
            mdQ=mdQ,
            tma_atom_dQv=tma_atom_dQv,
            mdQv=mdQv,
            mIdxTopK=mIdxTopK,
            mCuSeqlensQ=mCuSeqlensQ,
            mCuSeqlensK=mCuSeqlensK,
            seqlen_q_per_batch=seqlen_q_per_batch,
            seqlen_k_static=seqlen_k_static,
            sdS=self.buffer("dS"),
            sK=sK,
            sKt=sKt,
            sV=sV,
            sVt0=sVt0,
            sVt1=sVt1,
            sdQ=self.buffer("dQ") if const_expr(self.compute_dq) else None,
            sdQv=self.buffer("dQv"),
            epi_tile_dQ=epi_tile_dQ,
            epi_tile_dQv=epi_tile_dQv,
            tdQtAcc_layout=tdQtAcc_layout,
            tdQvtAcc_layout=tdQvtAcc_layout,
        )
        self.run_roles(params)

    # ---- Roles ------------------------------------------------------------ #

    @role(5)
    @cute.jit
    def tma_load(self, params: DqDqvParams, *, ds: Producer, work: WorkCursor):
        """Stream 64-key ``dS`` tiles into SMEM via TMA (N-multicast across the 2 CTAs when ``H > 64``)."""
        gdS = cute.local_tile(params.mdS, cute.slice_(self.mma_tiler_dQv, (None, 0, None)), (None, None, None))
        thr_v = params.tiled_mma_v.get_slice(0)
        share_ds = self.cluster.multicast("n")
        atom_ds = params.tma_atom_dS.unwrap()
        tdSsdS, tdSgdS = tma_partition_tiles(atom_ds, params.sdS, thr_v.partition_A(gdS), multicast=share_ds)
        ds = ds.views(dS=StageView(tdSsdS, axis=1))
        mcast = {} if const_expr(share_ds.mask is None) else {"mcast_mask": share_ds.mask}

        while work.valid:
            k_tile_cnt = 2 * live_groups(params.mIdxTopK[None, work.item[0]], self.is_causal or self.varlen)
            token, _, _ = work.item
            tdSgdS_tok = tdSgdS[None, 0, None, token]
            for k_tile in cutlass.range(k_tile_cnt, unroll=1):
                with ds.produce() as h:
                    cute.copy(
                        atom_ds,
                        tdSgdS_tok[None, k_tile],
                        h.view(write=True, by="tma"),
                        tma_bar_ptr=h.barrier,
                        **mcast,
                    )
            work.advance()
        return ds, work

    @role(range(7, 11))
    @cute.jit
    def kv_gather(self, params: DqDqvParams, *, kv: Producer, work: WorkCursor, me: Local):
        """Gather 64-key ``V`` (and CTA 0 ``K``) rows into SMEM via ``cp.async.cg`` with 2-block index prefetch."""
        cta_rank = self.cluster.rank()
        is_first_cta = cta_rank == Int32(0)
        kv_tidx = me.tid

        while work.valid:
            k_tile_cnt = 2 * live_groups(params.mIdxTopK[None, work.item[0]], self.is_causal or self.varlen)
            token, _, _ = work.item
            if const_expr(self.varlen):
                k_off, seqlen_k = resolve_varlen_kv_span(
                    params.mCuSeqlensQ, params.mCuSeqlensK, token, me.lane, causal=self.is_causal
                )
                mV_batch = cute.domain_offset((k_off, 0), params.mV)
                mK_cur = cute.domain_offset((k_off, 0), params.mK) if const_expr(self.compute_dq) else None
            else:
                batch_idx = token // params.seqlen_q_per_batch
                q_pos = token - batch_idx * params.seqlen_q_per_batch
                seqlen_k = (
                    q_pos + Int32(1) + params.seqlen_k_static - params.seqlen_q_per_batch
                    if const_expr(self.is_causal)
                    else params.seqlen_k_static
                )
                mV_batch = params.mV[None, None, batch_idx]
                mK_cur = params.mK[None, None, batch_idx] if const_expr(self.compute_dq) else None

            if const_expr(self.is_h64):
                mV_cur = mV_batch
            else:
                mV_cur = cute.domain_offset((0, cta_rank * Int32(self.hdimv_ntile)), mV_batch)

            gather = CpAsyncGatherWholeRow.create(
                params.mIdxTopK[None, token],
                kv_tidx,
                seqlen_k,
                self.tile_k,
                self.head_dim_k if const_expr(self.compute_dq) else 64,
                self.gather_hdim_v,
                128,
                params.mV.element_type,
            )

            # Prefetch 2 blocks ahead (live_groups >= 1 -> k_tile_cnt >= 2 & even)
            gather.load_index_topk(Int32(0), 0)
            gather.load_index_topk(Int32(1), 1)
            for it in cutlass.range(k_tile_cnt // Int32(2), unroll=1):
                h0 = kv.acquire()
                if const_expr(self.compute_dq):  # noqa: SIM102
                    if const_expr(self.is_h64) or is_first_cta:
                        gather.load_tile(mK_cur, params.sK[None, None, None, h0.index], "K", 0)
                gather.load_tile(mV_cur, params.sV[None, None, None, h0.index], "V", 0)
                cute.arch.cp_async_commit_group()
                h1 = kv.acquire()
                if const_expr(self.compute_dq):  # noqa: SIM102
                    if const_expr(self.is_h64) or is_first_cta:
                        gather.load_tile(mK_cur, params.sK[None, None, None, h1.index], "K", 1)
                gather.load_tile(mV_cur, params.sV[None, None, None, h1.index], "V", 1)
                cute.arch.cp_async_commit_group()
                # Launch the next index loads while the paired KV copies are still in flight.
                # Both current tiles have already consumed their register indices.
                for buf in cutlass.range_constexpr(2):
                    n_prefetch = Int32(2) * it + Int32(buf + 2)
                    n_prefetch = n_prefetch if n_prefetch < k_tile_cnt else k_tile_cnt - Int32(1)
                    gather.load_index_topk(n_prefetch, buf)

                cute.arch.cp_async_wait_group(1)
                h0.commit()
                cute.arch.cp_async_wait_group(0)
                h1.commit()
            work.advance()
        return kv, work

    @role(4)
    @cute.jit
    def mma(
        self,
        params: DqDqvParams,
        *,
        tmem: Tmem,
        ds: Consumer,
        kv: Consumer,
        acc: Producer,
        work: WorkCursor,
    ):
        """Issue 1-CTA ``tcgen05.mma`` over all top-k blocks, accumulating ``dQv`` (and ``dQ``) in TMEM."""
        is_first_cta = self.cluster.rank() == Int32(0)

        tdQtAcc_base = cute.make_tensor(tmem.ptr("dQ"), params.tdQtAcc_layout) if const_expr(self.compute_dq) else None
        dqv_ptr = tmem.ptr("dQv")
        tdQvtAcc0_base = cute.make_tensor(dqv_ptr, params.tdQvtAcc_layout)
        # H<=64: second 256-dim N-tile sits in lanes 16-31 of the same TMEM columns
        tdQvtAcc1_base = (
            cute.make_tensor(dqv_ptr + (16 << 16), params.tdQvtAcc_layout) if const_expr(self.is_h64) else None
        )

        tdQvrdS = params.tiled_mma_v.make_fragment_A(params.sdS)
        tdQvrV0 = params.tiled_mma_v.make_fragment_B(params.sVt0)
        tdQvrV1 = params.tiled_mma_v.make_fragment_B(params.sVt1) if const_expr(self.is_h64) else None
        tdQrK = params.tiled_mma_k.make_fragment_B(params.sKt) if const_expr(self.compute_dq) else None

        atom_v = cute.make_mma_atom(params.tiled_mma_v.op)
        atom_k = cute.make_mma_atom(params.tiled_mma_k.op) if const_expr(self.compute_dq) else None
        while work.valid:
            k_tile_cnt = 2 * live_groups(params.mIdxTopK[None, work.item[0]], self.is_causal or self.varlen)
            with acc.produce() as h_acc:
                tdQvtAcc0 = tdQvtAcc0_base[None, None, None, h_acc.index]
                tdQvtAcc1 = tdQvtAcc1_base[None, None, None, h_acc.index] if const_expr(self.is_h64) else None
                tdQtAcc = tdQtAcc_base[None, None, None, h_acc.index] if const_expr(self.compute_dq) else None

                atom_v.set(tcgen05.Field.ACCUMULATE, False)
                if const_expr(self.compute_dq):
                    atom_k.set(tcgen05.Field.ACCUMULATE, False)

                for _ in cutlass.range(k_tile_cnt, unroll=1):
                    with ds.consume() as h_ds, kv.consume() as h_kv:
                        for kblk in cutlass.range_constexpr(cute.size(tdQvrdS.shape[2])):
                            cute.gemm(
                                atom_v,
                                tdQvtAcc0,
                                tdQvrdS[None, None, kblk, h_ds.index],
                                tdQvrV0[None, None, kblk, h_kv.index],
                                tdQvtAcc0,
                            )
                            if const_expr(self.is_h64):
                                cute.gemm(
                                    atom_v,
                                    tdQvtAcc1,
                                    tdQvrdS[None, None, kblk, h_ds.index],
                                    tdQvrV1[None, None, kblk, h_kv.index],
                                    tdQvtAcc1,
                                )
                            atom_v.set(tcgen05.Field.ACCUMULATE, True)

                            if const_expr(self.compute_dq):  # noqa: SIM102
                                if const_expr(self.is_h64) or is_first_cta:
                                    cute.gemm(
                                        atom_k,
                                        tdQtAcc,
                                        tdQvrdS[None, None, kblk, h_ds.index],
                                        tdQrK[None, None, kblk, h_kv.index],
                                        tdQtAcc,
                                    )
                                    atom_k.set(tcgen05.Field.ACCUMULATE, True)

            work.advance()
        return ds, kv, acc, work

    @cute.jit
    def _epi_t2r_setup(self, tidx, tAcc, gC_mnl, epi_tile, mma_tiler, dtype):
        """Partition one TMEM accumulator region and allocate its FP32 register staging fragment."""
        copy_atom_t2r = sm100_utils.get_tmem_load_op(
            mma_tiler, LayoutEnum.ROW_MAJOR, dtype, Float32, epi_tile, use_2cta_instrs=False
        )
        tAcc_epi = cute.flat_divide(tAcc[(None, None), 0, 0, None], epi_tile)
        tiled_copy_t2r = tcgen05.make_tmem_copy(copy_atom_t2r, tAcc_epi[None, None, 0, 0, 0])
        thr_t2r = tiled_copy_t2r.get_slice(tidx)
        tTR_tAcc = thr_t2r.partition_S(tAcc_epi)
        gC_epi = cute.flat_divide(gC_mnl[(None, None), 0, 0, None, None, None], epi_tile)
        tTR_rAcc = cute.make_rmem_tensor(thr_t2r.partition_D(gC_epi)[None, None, None, 0, 0, 0, 0, 0].shape, Float32)
        return tiled_copy_t2r, tTR_tAcc, tTR_rAcc

    @cute.jit
    def _epi_r2s_setup(self, dtype, tiled_copy_t2r, tTR_rC, tidx, sC):
        """Build the register-to-SMEM tiled copy and retiled fragments matching ``tiled_copy_t2r``."""
        copy_atom_r2s = sm100_utils.get_smem_store_op(LayoutEnum.ROW_MAJOR, dtype, Float32, tiled_copy_t2r)
        tiled_copy_r2s = cute.make_tiled_copy_D(copy_atom_r2s, tiled_copy_t2r)
        thr_r2s = tiled_copy_r2s.get_slice(tidx)
        tRS_sC = thr_r2s.partition_D(sC)
        tRS_rC = tiled_copy_r2s.retile(tTR_rC)
        return tiled_copy_r2s, tRS_rC, tRS_sC

    @cute.jit
    def _epi_s2g_setup(self, tma_atom, gC_mnl, epi_tile, sC):
        """Partition the epilogue SMEM staging buffer and global output tensor for TMA S2G stores."""
        gC_epi = cute.flat_divide(gC_mnl[(None, None), 0, 0, None, None, None], epi_tile)
        return cpasync.tma_partition(
            tma_atom,
            0,
            cute.make_layout(1),
            cute.group_modes(sC, 0, 2),
            cute.group_modes(gC_epi, 0, 2),
        )

    @cute.jit
    def _epi_store_subtiles(
        self,
        tTR_base,
        bSG_g_all,
        acc_idx,
        n_coord,
        token,
        tiled_t2r,
        tTR_rAcc,
        tiled_r2s,
        tRS_rC,
        tRS_sC,
        tma_atom,
        bSG_sC,
        dtype,
        leader_warp,
        epi_stage,
    ):
        """Load each epilogue subtile from TMEM, cast to ``dtype``, stage in SMEM, and issue TMA stores.

        Returns the updated 2-stage epilogue ring phase ``epi_stage``.
        """
        tTR_tile = cute.group_modes(tTR_base[None, None, None, None, None, acc_idx], 3, 5)
        bSG_g = cute.group_modes(bSG_g_all[None, None, None, 0, n_coord, token], 1, 3)
        for sub in cutlass.range_constexpr(cute.size(tTR_tile.shape, mode=[3])):
            cute.copy(tiled_t2r, tTR_tile[None, None, None, sub], tTR_rAcc)
            cute.arch.fence_view_async_tmem_load()
            tRS_rC.store(tiled_r2s.retile(tTR_rAcc).load().to(dtype))
            if leader_warp:
                cute.arch.cp_async_bulk_wait_group(self.num_stages_epi - 1, read=True)
            self.epi_bar.sync()
            cute.copy(tiled_r2s, tRS_rC, tRS_sC[None, None, None, epi_stage])
            cute.arch.fence_view_async_shared()
            self.epi_bar.sync()
            if leader_warp:
                cute.copy(tma_atom, bSG_sC[None, epi_stage], bSG_g[None, sub])
                cute.arch.cp_async_bulk_commit_group()
            epi_stage = epi_stage ^ Int32(1)
        return epi_stage

    @role(range(4))
    @cute.jit
    def epilogue(self, params: DqDqvParams, *, tmem: Tmem, acc: Consumer, work: WorkCursor, me: Local):
        """Drain TMEM ``dQ`` and ``dQv`` accumulators through the aliased 2-stage SMEM ring via TMA stores."""
        tidx = me.tid
        warp_idx = me.warp
        leader_warp = warp_idx == Int32(0)
        cta_rank = self.cluster.rank()
        is_first_cta = cta_rank == Int32(0)
        dtype = params.sdQv.element_type

        gdQv = cute.local_tile(params.mdQv, cute.slice_(self.mma_tiler_dQv, (None, None, 0)), (None, None, None))
        tdQvgdQv = params.tiled_mma_v.get_slice(0).partition_C(gdQv)
        dqv_ptr = tmem.ptr("dQv")
        tdQvtAcc0_base = cute.make_tensor(dqv_ptr, params.tdQvtAcc_layout)
        tiled_dQv_t2r, tTR_dQv0_base, tTR_dQvrAcc = self._epi_t2r_setup(
            tidx, tdQvtAcc0_base, tdQvgdQv, params.epi_tile_dQv, self.mma_tiler_dQv, dtype
        )
        tTR_dQv1_base = None
        if const_expr(self.is_h64):
            tdQvtAcc1_base = cute.make_tensor(dqv_ptr + (16 << 16), params.tdQvtAcc_layout)
            _, tTR_dQv1_base, _ = self._epi_t2r_setup(
                tidx, tdQvtAcc1_base, tdQvgdQv, params.epi_tile_dQv, self.mma_tiler_dQv, dtype
            )
        tTR_rdQv = cute.make_rmem_tensor(tTR_dQvrAcc.shape, dtype)
        tiled_dQv_r2s, tRS_rdQv, tRS_sdQv = self._epi_r2s_setup(dtype, tiled_dQv_t2r, tTR_rdQv, tidx, params.sdQv)
        bSG_sdQv, bSG_gdQv_all = self._epi_s2g_setup(params.tma_atom_dQv, tdQvgdQv, params.epi_tile_dQv, params.sdQv)

        if const_expr(self.compute_dq):
            gdQ = cute.local_tile(params.mdQ, cute.slice_(self.mma_tiler_dQ, (None, None, 0)), (None, None, None))
            tdQgdQ = params.tiled_mma_k.get_slice(0).partition_C(gdQ)
            tdQtAcc_base = cute.make_tensor(tmem.ptr("dQ"), params.tdQtAcc_layout)
            tiled_dQ_t2r, tTR_dQ_base, tTR_dQrAcc = self._epi_t2r_setup(
                tidx, tdQtAcc_base, tdQgdQ, params.epi_tile_dQ, self.mma_tiler_dQ, dtype
            )
            tTR_rdQ = cute.make_rmem_tensor(tTR_dQrAcc.shape, dtype)
            tiled_dQ_r2s, tRS_rdQ, tRS_sdQ = self._epi_r2s_setup(dtype, tiled_dQ_t2r, tTR_rdQ, tidx, params.sdQ)
            bSG_sdQ, bSG_gdQ_all = self._epi_s2g_setup(params.tma_atom_dQ, tdQgdQ, params.epi_tile_dQ, params.sdQ)

        epi_stage = Int32(0)

        while work.valid:
            token, _, _ = work.item
            with acc.consume() as h_acc:
                if const_expr(self.compute_dq):  # noqa: SIM102
                    if const_expr(self.is_h64) or is_first_cta:
                        epi_stage = self._epi_store_subtiles(
                            tTR_dQ_base,
                            bSG_gdQ_all,
                            h_acc.index,
                            Int32(0),
                            token,
                            tiled_dQ_t2r,
                            tTR_dQrAcc,
                            tiled_dQ_r2s,
                            tRS_rdQ,
                            tRS_sdQ,
                            params.tma_atom_dQ,
                            bSG_sdQ,
                            dtype,
                            leader_warp,
                            epi_stage,
                        )

                for n_tile in cutlass.range_constexpr(self.num_hdimv_ntiles_per_cta):
                    tTR_base = tTR_dQv0_base if const_expr(n_tile == 0) else tTR_dQv1_base
                    n_coord = Int32(n_tile) if const_expr(self.is_h64) else cta_rank
                    epi_stage = self._epi_store_subtiles(
                        tTR_base,
                        bSG_gdQv_all,
                        h_acc.index,
                        n_coord,
                        token,
                        tiled_dQv_t2r,
                        tTR_dQvrAcc,
                        tiled_dQv_r2s,
                        tRS_rdQv,
                        tRS_sdQv,
                        params.tma_atom_dQv,
                        bSG_sdQv,
                        dtype,
                        leader_warp,
                        epi_stage,
                    )

                self.epi_bar.sync()
            work.advance()

        # Drain all pending TMA stores before SMEM teardown
        if leader_warp:
            cute.arch.cp_async_bulk_wait_group(0, read=True)
        self.epi_bar.sync()
        return acc, work


@jit_cache
def compile_dq_dqv_bwd(op: SparseMlaBwdDqDqvKernel):
    """Compile unified ``SparseMlaBwdDqDqvKernel`` with TVM-FFI and dynamic sequence/top_k shapes."""
    sym = cute.sym_int
    b, b_plus_1, s_q, s_k, padded_k, top_k = sym(), sym(), sym(), sym(), sym(), sym()
    q_lead = (sym(),) if op.varlen else (b, s_q)
    k_lead = (sym(),) if op.varlen else (b, s_k)
    dtype_cute = op.dtype_cute
    div16 = 128 // dtype_cute.width  # 8

    mdS = make_compact_fake(dtype_cute, (*q_lead, op.nheads, padded_k), div16)
    mK = make_strided_fake(dtype_cute, (*k_lead, op.head_dim_k), div16) if op.head_dim_k > 0 else None
    mV = make_strided_fake(dtype_cute, (*k_lead, op.head_dim_v), div16)
    mdQ = make_compact_fake(dtype_cute, (*q_lead, op.nheads, op.head_dim_k), div16) if op.head_dim_k > 0 else None
    mdQv = make_compact_fake(dtype_cute, (*q_lead, op.nheads, op.head_dim_v), div16)
    mIdxTopK = make_strided_fake(op.index_dtype, (*q_lead, top_k), 1)
    mCuQ = make_compact_fake(Int32, (b_plus_1,), 1) if op.varlen else None
    mCuK = make_compact_fake(Int32, (b_plus_1,), 1) if op.varlen else None

    return compile_tvm_ffi(
        op,
        mdS,
        mK,
        mV,
        mdQ,
        mdQv,
        mIdxTopK,
        mCuQ,
        mCuK,
        name="sparse_mla_bwd_dq_dqv",
        opt_level=2,
        gpu_arch=get_compile_target().gpu_arch,
    )
