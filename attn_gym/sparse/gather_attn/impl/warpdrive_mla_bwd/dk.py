"""Native warpdrive sparse MLA backward dK_rope kernel (non-deterministic + bitwise-deterministic).

Computes ``dK_rope += scatter(dS^T @ Q_rope, I)`` in ``SingleCta()`` mode with:
- Vectorized ``LDS.128`` read-back from swizzled FP32 epilogue SMEM + 16-B ``cute.arch.red``.
- Explicit ``(k_idx >= 0) & (k_idx < seqlen_k_limit)`` upper-bound guard.
- ``ClusterLaunchControl(stages=1)`` when ``deterministic=False``.
- ``TilePersistent("x")`` + per-CTA private FP32 worker slices + ``build_smem_dup_chain`` +
  ``fence_acq_rel_cta()`` when ``deterministic=True``.
- Runtime ``top_k`` (multiples of 128) with ``unroll=1`` (zero recompiles across ``top_k``).
"""

from __future__ import annotations

from dataclasses import dataclass

import cuda.bindings.driver as cuda
import cutlass
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass import Float32, Int32, Int64, const_expr, cute
from cutlass.cute.nvgpu import cpasync, tcgen05

from attn_gym.sparse.gather_attn.impl.warpdrive_mla_bwd.gather import (
    elem_pointer,
    group_bs_modes,
    live_groups,
    make_compact_fake,
    make_strided_fake,
    red_add_f32x4,
    select_modes,
    sparse_mla_qhead_tile,
    tiled_copy_2d_by_width,
    transform_partitioned_tensor_layout,
)
from attn_gym.sparse.gather_attn.impl.warpdrive_mla_fwd import resolve_varlen_kv_span
from attn_gym.warpdrive import (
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
    DUP_NEXT_SHIFT,
    DUP_OWNER_MASK,
    build_smem_dup_chain,
)
from attn_gym.warpdrive.primitives.tma_tiles import tma_partition_tiles


@cute.jit
def _scatter_dk_nodup(
    mdK_cur: cute.Tensor,
    tSR_rC: cute.Tensor,
    rIdx: cute.Tensor,
    seqlen_k_limit: Int32,
    col_offset: Int32,
) -> None:
    """Scatter-add each thread's FP32x4 ``dK`` rows into ``mdK_cur`` for in-bounds key indices."""
    rows_per_thread = cute.size(rIdx.shape[0])
    for r in cutlass.range_constexpr(rows_per_thread):
        k_idx = rIdx[r]
        if (k_idx >= Int32(0)) & (k_idx < seqlen_k_limit):
            red_add_f32x4(
                elem_pointer(mdK_cur, (k_idx, col_offset)),
                tSR_rC[0, r, 0],
                tSR_rC[1, r, 0],
                tSR_rC[2, r, 0],
                tSR_rC[3, r, 0],
            )


@dataclass(frozen=True)
class DkParams:
    """Kernel-side GEMM, TMA atoms, SMEM views, and epilogue layouts for ``dK_rope``."""

    tiled_mma_dK: cute.TiledMma
    tma_atom_dS: cute.CopyAtom
    mdS_mkl: cute.Tensor
    tma_atom_Q: cute.CopyAtom
    mQ_nkl: cute.Tensor
    mdK_kdb: cute.Tensor  # (s_k, dim, b) or (total_k, dim)
    mI_ml: cute.Tensor  # (topk, total_q)
    cuSeqlensQ: cute.Tensor | None
    cuSeqlensK: cute.Tensor | None
    seqlen_q_per_batch: Int32
    seqlen_k_static: Int32
    dk_worker_stride: Int64
    # SMEM buffers
    sI: cute.Tensor
    sdS: cute.Tensor
    sQ: cute.Tensor
    sdK: cute.Tensor
    sEpiDupInfo: cute.Tensor | None
    sEpiHasDup: cute.Tensor | None
    # TMEM & epilogue layouts
    epi_tile_dK: cute.Tile
    tCtdK_layout: cute.Layout


class SparseMlaBwdDkKernel(WarpSpecialized):
    """Single-CTA warp-specialized sparse MLA backward ``dK_rope`` scatter-accumulate kernel.

    Partitioning: one CTA per query token computes ``dS^T @ Q`` over the 64-dim RoPE head in
    128-key M-tiles (``tile_m=128``, ``tile_n=64``, ``tile_k=64`` or ``128``), holding ``Q``
    stationary per token and streaming ``dS`` tiles into an 8-stage TMEM accumulator ring.

    Scatter-accumulate modes:
      - Non-deterministic (``deterministic=False``): ``ClusterLaunchControl(stages=1)`` work
        distribution with direct 16-byte relaxed ``red.add.f32x4`` into global ``dK``.
      - Deterministic (``deterministic=True``): ``TilePersistent("x")`` into per-worker private
        FP32 ``dK`` slices, using ``build_smem_dup_chain`` to coalesce duplicate keys within each
        128-key tile before ``red.add.f32x4`` and ``fence_acq_rel_cta()`` between tiles.
      - Per occurrence (``store_occurrences=True``): CLC with contiguous stores; a later
        deterministic reduction handles duplicate and masked positions.
    """

    cluster = SingleCta()

    def __init__(
        self,
        dtype_cute: type,
        nheads: int,
        dim: int,
        varlen: bool,
        deterministic: bool,
        is_causal: bool = False,
        store_occurrences: bool = False,
    ):
        assert dim == 64, f"SparseMlaBwdDkKernel supports dim=64, got {dim}"
        assert dtype_cute.width == 16

        self.dtype_cute = dtype_cute
        self.dtype_bits = dtype_cute.width
        self.nheads = nheads
        self.dim = dim
        self.varlen = varlen
        self.is_causal = is_causal
        self.deterministic = deterministic
        if store_occurrences and (deterministic or varlen or is_causal):
            raise ValueError("Per-occurrence dK storage requires fixed-length, noncausal CLC")
        self.store_occurrences = store_occurrences

        self.tile_m = 128
        self.tile_n = dim  # 64
        self.tile_k = sparse_mla_qhead_tile(nheads)  # 64 or 128
        self.mma_tiler_dK = (self.tile_m, self.tile_n, self.tile_k)
        self.epi_tile_width = 32
        self.num_acc_stages = 8  # 8 * 64 = 512 TMEM cols
        self.num_q_stages = 1
        self.num_i_stages = 2

        # Maximize dS & dK SMEM stages within SM100 227 KiB cap (leaving >= 3 KiB for metadata)
        q_bytes = self.tile_n * self.tile_k * 2
        ds_bytes_per_stage = self.tile_m * self.tile_k * 2
        c_bytes_per_stage = self.tile_m * self.epi_tile_width * 4  # 16 KiB
        i_bytes = self.tile_m * self.num_i_stages * 4  # 1 KiB
        budget = 224 * 1024
        self.num_ds_stages = (budget - 2 * c_bytes_per_stage - q_bytes - i_bytes) // ds_bytes_per_stage
        rem = budget - self.num_ds_stages * ds_bytes_per_stage - 2 * c_bytes_per_stage - q_bytes - i_bytes
        self.num_c_stages = 2 + rem // c_bytes_per_stage

        if self.deterministic:
            self.work = WorkStream(mapping=Raster(), schedule=TilePersistent("x"))
        else:
            self.work = WorkStream(
                mapping=Raster(),
                schedule=ClusterLaunchControl(stages=1),
                scheduler_warp=6,
            )

        self.i_bar = NamedBarrier(128)
        self.epi_bar = NamedBarrier(128)

        plan = SmemPlan()
        plan.buffer("I", Int32, align=128)
        if self.deterministic:
            plan.buffer("epi_dup", Int32, align=16)
            plan.buffer("epi_has_dup", Int32, align=16)
        ds_buf = plan.buffer("dS", dtype_cute, align=1024)
        q_buf = plan.buffer("Q", dtype_cute, align=1024)
        plan.buffer("dK", Float32, align=1024)
        self.smem_plan = plan

        self.tmem_plan = TmemPlan().region("acc", self.tile_n, self.num_acc_stages)

        self.ds = Ring(self.num_ds_stages, Tma(ds_bytes_per_stage), Umma, buffer=ds_buf)
        self.q = Ring(self.num_q_stages, Tma(q_bytes), Umma, buffer=q_buf)
        self.acc = Ring(self.num_acc_stages, Umma, Warps, release_fence="tmem_load")

    @cute.jit
    def __call__(
        self,
        dS: cute.Tensor,  # (b, s_q, h, topk) or (total_q, h, topk)
        I: cute.Tensor,  # (b, s_q, topk) or (total_q, topk)
        Q: cute.Tensor,  # (b, s_q, h, dim) or (total_q, h, dim)
        dKaccum: cute.Tensor,  # (b, s_k, dim) or (total_k, dim), or (W, ...) when deterministic
        cuSeqlensQ: cute.Tensor | None,
        cuSeqlensK: cute.Tensor | None,
        stream: cuda.CUstream,
    ):
        dtype = dS.element_type

        num_det_workers = Int32(1)
        dk_worker_stride = Int64(0)
        if const_expr(self.deterministic):
            num_det_workers = Int32(dKaccum.shape[0])
            dk_worker_stride = Int64(dKaccum.stride[0])
            dKaccum = cute.make_tensor(dKaccum.iterator, cute.make_layout(dKaccum.shape[1:], stride=dKaccum.stride[1:]))

        if const_expr(not self.varlen):
            batch_size_q = Int32(dS.shape[0])
            seqlen_q_per_batch = Int32(dS.shape[1])
            seqlen_k_static = Int32(dKaccum.shape[1])
            total_q = Int32(dS.shape[0] * dS.shape[1])

            dS_flat = group_bs_modes(dS)
            I_flat = group_bs_modes(I)
            Q_flat = group_bs_modes(Q)
            mdK_kdb = select_modes(dKaccum, [1, 2, 0])  # (s_k, dim, b)
        else:
            batch_size_q = Int32(1)
            seqlen_q_per_batch = Int32(dS.shape[0])
            seqlen_k_static = Int32(0)
            total_q = Int32(dS.shape[0])
            dS_flat = dS
            I_flat = I
            Q_flat = Q
            mdK_kdb = dKaccum  # (total_k, dim)

        # Permute to (M/N, K, L) = (topk/dim, heads, total_q) and (topk, total_q)
        dS_mkl = select_modes(dS_flat, [2, 1, 0])
        Q_nkl = select_modes(Q_flat, [2, 1, 0])
        I_ml = select_modes(I_flat, [1, 0])

        cg = tcgen05.CtaGroup.ONE
        MN_maj = cute.nvgpu.OperandMajorMode.MN
        tiled_mma_dK = sm100_utils.make_trivial_tiled_mma(
            dtype, dtype, MN_maj, MN_maj, Float32, cg, self.mma_tiler_dK[:2]
        )

        epi_tile_dK = (cute.make_layout(self.tile_m), cute.make_layout(self.epi_tile_width))
        dS_smem_layout_staged = sm100_utils.make_smem_layout_a(
            tiled_mma_dK, self.mma_tiler_dK, dtype, self.num_ds_stages
        )
        Q_smem_layout_staged = sm100_utils.make_smem_layout_b(tiled_mma_dK, self.mma_tiler_dK, dtype, self.num_q_stages)
        dK_smem_layout_staged = sm100_utils.make_smem_layout_epi(
            Float32, LayoutEnum.ROW_MAJOR, epi_tile_dK, self.num_c_stages
        )
        I_smem_layout_staged = cute.make_layout((self.tile_m, self.num_i_stages))

        tma_op = cpasync.CopyBulkTensorTileG2SOp(cg)
        cta_shape = self.cluster.layout_vmnk().shape
        tma_atom_dS, tma_tensor_dS = cute.nvgpu.make_tiled_tma_atom_A(
            tma_op,
            dS_mkl,
            cute.slice_(dS_smem_layout_staged, (None, None, None, 0)),
            self.mma_tiler_dK,
            tiled_mma_dK,
            cta_shape,
        )
        tma_atom_Q, tma_tensor_Q = cute.nvgpu.make_tiled_tma_atom_B(
            tma_op,
            Q_nkl,
            cute.slice_(Q_smem_layout_staged, (None, None, None, 0)),
            self.mma_tiler_dK,
            tiled_mma_dK,
            cta_shape,
        )

        if const_expr(self.deterministic):
            bound = self.work.bind(
                (seqlen_q_per_batch, 1, batch_size_q),
                max_ctas=num_det_workers,
            )
        else:
            bound = self.work.bind((total_q, 1, 1))

        self.kernel(
            tiled_mma_dK,
            tma_atom_dS,
            tma_tensor_dS,
            tma_atom_Q,
            tma_tensor_Q,
            mdK_kdb,
            I_ml,
            cuSeqlensQ,
            cuSeqlensK,
            seqlen_q_per_batch,
            seqlen_k_static,
            dk_worker_stride,
            dS_smem_layout_staged,
            Q_smem_layout_staged,
            dK_smem_layout_staged,
            I_smem_layout_staged,
            epi_tile_dK,
            bound,
        ).launch(**self.launch_config(bound), stream=stream)

    @cute.kernel
    def kernel(
        self,
        tiled_mma_dK: cute.TiledMma,
        tma_atom_dS: cute.CopyAtom,
        mdS_mkl: cute.Tensor,
        tma_atom_Q: cute.CopyAtom,
        mQ_nkl: cute.Tensor,
        mdK_kdb: cute.Tensor,
        mI_ml: cute.Tensor,
        cuSeqlensQ: cute.Tensor | None,
        cuSeqlensK: cute.Tensor | None,
        seqlen_q_per_batch: Int32,
        seqlen_k_static: Int32,
        dk_worker_stride: Int64,
        dS_smem_layout_staged,
        Q_smem_layout_staged,
        dK_smem_layout_staged,
        I_smem_layout_staged,
        epi_tile_dK,
        bound,
    ):
        layouts = {
            "I": I_smem_layout_staged,
            "dS": dS_smem_layout_staged,
            "Q": Q_smem_layout_staged,
            "dK": dK_smem_layout_staged,
        }
        if const_expr(self.deterministic):
            layouts["epi_dup"] = cute.make_layout((self.tile_m,))
            layouts["epi_has_dup"] = cute.make_layout((4,))  # 4 epilogue warps
        self.begin_roles(work=bound, layouts=layouts)

        tCtdK_layout = tiled_mma_dK.make_fragment_C(
            cute.append(tiled_mma_dK.partition_shape_C(self.mma_tiler_dK[:2]), self.num_acc_stages)
        ).layout

        params = DkParams(
            tiled_mma_dK=tiled_mma_dK,
            tma_atom_dS=tma_atom_dS,
            mdS_mkl=mdS_mkl,
            tma_atom_Q=tma_atom_Q,
            mQ_nkl=mQ_nkl,
            mdK_kdb=mdK_kdb,
            mI_ml=mI_ml,
            cuSeqlensQ=cuSeqlensQ,
            cuSeqlensK=cuSeqlensK,
            seqlen_q_per_batch=seqlen_q_per_batch,
            seqlen_k_static=seqlen_k_static,
            dk_worker_stride=dk_worker_stride,
            sI=self.buffer("I"),
            sdS=self.buffer("dS"),
            sQ=self.buffer("Q"),
            sdK=self.buffer("dK"),
            sEpiDupInfo=self.buffer("epi_dup") if const_expr(self.deterministic) else None,
            sEpiHasDup=self.buffer("epi_has_dup") if const_expr(self.deterministic) else None,
            epi_tile_dK=epi_tile_dK,
            tCtdK_layout=tCtdK_layout,
        )
        self.run_roles(params)

    @cute.jit
    def _token_from_item(self, params: DkParams, item):
        """Map a work-stream ``(m, _, batch)`` coordinate to its flat query-token index."""
        m_coord, _, batch_coord = item
        if const_expr(self.deterministic and not self.varlen):
            return batch_coord * params.seqlen_q_per_batch + m_coord
        return m_coord

    # ---- Roles ------------------------------------------------------------ #

    @role(5)
    @cute.jit
    def tma_load(self, params: DkParams, *, ds: Producer, q: Producer, work: WorkCursor):
        """TMA-load stationary ``Q`` once per token and stream 128-key ``dS`` tiles across ``top_k``."""
        gdS = cute.local_tile(params.mdS_mkl, cute.slice_(self.mma_tiler_dK, (None, 0, None)), (None, None, None))
        gQ = cute.local_tile(params.mQ_nkl, cute.slice_(self.mma_tiler_dK, (0, None, None)), (None, None, None))
        thr = params.tiled_mma_dK.get_slice(0)
        tAsdS, tAgdS = tma_partition_tiles(params.tma_atom_dS, params.sdS, thr.partition_A(gdS))
        tBsQ, tBgQ = tma_partition_tiles(params.tma_atom_Q, params.sQ, thr.partition_B(gQ))
        ds = ds.views(dS=StageView(tAsdS, axis=1))
        q = q.views(Q=StageView(tBsQ, axis=1))

        while work.valid:
            token = self._token_from_item(params, work.item)
            m_tile_cnt = live_groups(params.mI_ml[None, token], self.is_causal or self.varlen)
            tAgdS_tok = tAgdS[None, None, 0, token]
            tBgQ_tok = tBgQ[None, 0, 0, token]

            with q.produce() as h_q:
                cute.copy(params.tma_atom_Q, tBgQ_tok, h_q.view(write=True, by="tma"), tma_bar_ptr=h_q.barrier)

            for m_tile in cutlass.range(m_tile_cnt, unroll=1):
                with ds.produce() as h_ds:
                    cute.copy(
                        params.tma_atom_dS,
                        tAgdS_tok[None, m_tile],
                        h_ds.view(write=True, by="tma"),
                        tma_bar_ptr=h_ds.barrier,
                    )

            work.advance()
        return ds, q, work

    @role(4)
    @cute.jit
    def mma(
        self,
        params: DkParams,
        *,
        tmem: Tmem,
        ds: Consumer,
        q: Consumer,
        acc: Producer,
        work: WorkCursor,
    ):
        """Issue 1-CTA ``tcgen05.mma`` computing ``dK_tile = dS_tile @ Q`` into the 8-stage TMEM ring."""
        tCtdK_base = cute.make_tensor(tmem.ptr("acc"), params.tCtdK_layout)
        tCrdS = params.tiled_mma_dK.make_fragment_A(params.sdS)
        tCrQ = params.tiled_mma_dK.make_fragment_B(params.sQ)

        atom_dK = cute.make_mma_atom(params.tiled_mma_dK.op)
        while work.valid:
            token = self._token_from_item(params, work.item)
            m_tile_cnt = live_groups(params.mI_ml[None, token], self.is_causal or self.varlen)
            with q.consume() as h_q:
                for _ in cutlass.range(m_tile_cnt, unroll=1):
                    with ds.consume() as h_ds, acc.produce() as h_acc:
                        tCtdK = tCtdK_base[None, None, None, h_acc.index]
                        atom_dK.set(tcgen05.Field.ACCUMULATE, False)
                        for kblk in cutlass.range_constexpr(cute.size(tCrdS.shape[2])):
                            cute.gemm(
                                atom_dK,
                                tCtdK,
                                tCrdS[None, None, kblk, h_ds.index],
                                tCrQ[None, None, kblk, h_q.index],
                                tCtdK,
                            )
                            atom_dK.set(tcgen05.Field.ACCUMULATE, True)
            work.advance()
        return ds, q, acc, work

    @role(range(4))
    @cute.jit
    def epilogue(self, params: DkParams, *, tmem: Tmem, acc: Consumer, work: WorkCursor, me: Local):
        """Drain TMEM ``dK`` through swizzled SMEM with ``LDS.128`` and scatter-add via ``red.add.f32x4``.

        In deterministic mode, coalesces duplicate key indices per tile via ``build_smem_dup_chain``
        into the CTA's private worker slice and fences between tiles.
        """
        tidx = me.tid

        # TMEM -> RMEM -> SMEM copy partitions
        tCtdK_base = cute.make_tensor(tmem.ptr("acc"), params.tCtdK_layout)
        tCtAcc = transform_partitioned_tensor_layout(tCtdK_base)
        tAcc_epi = cute.flat_divide(tCtAcc, params.epi_tile_dK)
        copy_atom_t2r = sm100_utils.get_tmem_load_op(
            self.mma_tiler_dK,
            LayoutEnum.ROW_MAJOR,
            Float32,
            Float32,
            params.epi_tile_dK,
            use_2cta_instrs=False,
        )
        tiled_copy_t2r = tcgen05.make_tmem_copy(copy_atom_t2r, tAcc_epi[None, None, 0, 0, 0])
        thr_t2r = tiled_copy_t2r.get_slice(tidx)
        tTR_tAcc_base = thr_t2r.partition_S(tAcc_epi)

        thr_mma = params.tiled_mma_dK.get_slice(0)
        tCg_fake = transform_partitioned_tensor_layout(
            thr_mma.partition_C(
                cute.make_identity_tensor(cute.append(cute.slice_(self.mma_tiler_dK, (None, None, 0)), 1, up_to_rank=5))
            )
        )
        gC_fake_epi = cute.flat_divide(tCg_fake, params.epi_tile_dK)
        tTR_rAcc = cute.make_rmem_tensor(
            thr_t2r.partition_D(gC_fake_epi)[None, None, None, 0, 0, 0, 0, 0].shape, Float32
        )

        copy_atom_r2s = sm100_utils.get_smem_store_op(LayoutEnum.ROW_MAJOR, Float32, Float32, tiled_copy_t2r)
        tiled_copy_r2s = cute.make_tiled_copy_D(copy_atom_r2s, tiled_copy_t2r)
        tRS_sC = tiled_copy_r2s.get_slice(tidx).partition_D(params.sdK)
        tRS_rC = tiled_copy_r2s.retile(tTR_rAcc)

        # Vectorized 128-bit LDS.128 read-back: 8 threads x float4 = 32 fp32 cols per wave, 8 rows/thread
        tiled_copy_s2r = tiled_copy_2d_by_width(Float32, self.epi_tile_width, 128)
        thr_s2r = tiled_copy_s2r.get_slice(tidx)
        tSR_sC = thr_s2r.partition_S(params.sdK)
        tSR_rC = cute.make_fragment_like(tSR_sC[None, None, None, 0])
        cC = cute.make_identity_tensor(cute.product_each(params.sdK.shape[:2]))
        tSR_cC = thr_s2r.partition_S(cC)
        rows_per_thread = cute.size(tSR_sC.shape[1])
        col_in_subtile = tSR_cC[0, 0, 0][1]

        # cp.async index loader: 128 threads x 1 Int32 = 128 keys per tile
        copy_atom_I = cute.make_copy_atom(cpasync.CopyG2SOp(), Int32, num_bits_per_copy=32)
        tiled_copy_I = cute.make_tiled_copy_tv(copy_atom_I, cute.make_layout((128,)), cute.make_layout((1,)))
        thr_copy_I = tiled_copy_I.get_slice(tidx)
        gI_ml = cute.local_tile(params.mI_ml, (self.tile_m,), (None, None))
        tIgI = thr_copy_I.partition_S(gI_ml)
        tIsI = thr_copy_I.partition_D(params.sI)

        mdK_base = params.mdK_kdb
        if const_expr(self.deterministic):
            worker_idx = cute.arch.make_warp_uniform(cute.arch.block_idx()[0])
            mdK_base = cute.make_tensor(
                mdK_base.iterator + Int64(worker_idx) * params.dk_worker_stride, mdK_base.layout
            )

        subtile_cnt = self.tile_n // self.epi_tile_width  # 2
        c_buf_counter = Int32(0)

        while work.valid:
            m_coord, _, batch_coord = work.item
            if const_expr(self.deterministic and not self.varlen):
                batch = batch_coord
                token = batch * params.seqlen_q_per_batch + m_coord
                seqlen_k_off = Int32(0)
                seqlen_k_limit = (
                    m_coord + Int32(1) + params.seqlen_k_static - params.seqlen_q_per_batch
                    if const_expr(self.is_causal)
                    else params.seqlen_k_static
                )
            elif const_expr(self.varlen):
                token = m_coord
                batch = Int32(0)
                seqlen_k_off, seqlen_k_limit = resolve_varlen_kv_span(
                    params.cuSeqlensQ, params.cuSeqlensK, token, me.lane, causal=self.is_causal
                )
            else:
                token = m_coord
                batch = token // params.seqlen_q_per_batch
                q_pos = token - batch * params.seqlen_q_per_batch
                seqlen_k_off = Int32(0)
                seqlen_k_limit = (
                    q_pos + Int32(1) + params.seqlen_k_static - params.seqlen_q_per_batch
                    if const_expr(self.is_causal)
                    else params.seqlen_k_static
                )

            mdK_cur = (
                cute.domain_offset((seqlen_k_off, 0), mdK_base)
                if const_expr(self.varlen)
                else mdK_base[None, None, batch]
            )

            m_tile_cnt = live_groups(params.mI_ml[None, token], self.is_causal or self.varlen)
            if const_expr(not self.store_occurrences):
                # Prefetch m_tile 0 indices via cp.async
                self.i_bar.sync()
                cute.copy(tiled_copy_I, tIgI[None, None, 0, token], tIsI[None, None, 0])
                cute.arch.cp_async_commit_group()
                sI_read = Int32(0)
                sI_write = Int32(1)

            for m_tile in cutlass.range(m_tile_cnt, unroll=1):
                if const_expr(not self.store_occurrences):
                    if m_tile + Int32(1) < m_tile_cnt:
                        cute.copy(
                            tiled_copy_I,
                            tIgI[None, None, m_tile + Int32(1), token],
                            tIsI[None, None, sI_write],
                        )
                    cute.arch.cp_async_commit_group()
                    sI_write = sI_write ^ Int32(1)
                    cute.arch.cp_async_wait_group(self.num_i_stages - 1)
                    self.i_bar.sync()

                    sI_tile = params.sI[None, sI_read]
                    rIdx = cute.make_rmem_tensor((rows_per_thread,), Int32)
                    rDupInfo = cute.make_rmem_tensor((rows_per_thread,), Int32)
                    cta_has_dup = Int32(0)

                    for r in cutlass.range_constexpr(rows_per_thread):
                        rIdx[r] = sI_tile[tSR_cC[0, r, 0][0]]

                    if const_expr(self.deterministic):
                        cta_has_dup = build_smem_dup_chain(
                            sI_tile,
                            params.sEpiDupInfo,
                            params.sEpiHasDup,
                            self.tile_m,
                            tidx,
                            self.epi_bar,
                            seqlen_k_limit,
                            sync_after=False,
                        )
                        for r in cutlass.range_constexpr(rows_per_thread):
                            rDupInfo[r] = params.sEpiDupInfo[tSR_cC[0, r, 0][0]]

                h_acc = acc.wait()
                tTR_tAcc = cute.group_modes(tTR_tAcc_base[None, None, None, None, None, h_acc.index], 3, 5)

                for sub in cutlass.range_constexpr(subtile_cnt):
                    cute.copy(tiled_copy_t2r, tTR_tAcc[None, None, None, sub], tTR_rAcc)
                    cute.arch.fence_view_async_tmem_load()

                    c_buf = c_buf_counter % Int32(self.num_c_stages)
                    c_buf_counter = c_buf_counter + Int32(1)
                    cute.copy(tiled_copy_r2s, tRS_rC, tRS_sC[None, None, None, c_buf])
                    cute.arch.fence_view_async_shared()
                    self.epi_bar.sync()

                    if const_expr(sub == subtile_cnt - 1):
                        h_acc.release()

                    cute.copy(tiled_copy_s2r, tSR_sC[None, None, None, c_buf], tSR_rC)
                    col_offset = Int32(sub * self.epi_tile_width) + col_in_subtile

                    if const_expr(self.store_occurrences):
                        first = token * params.mI_ml.shape[0] + m_tile * self.tile_m
                        for r in cutlass.range_constexpr(rows_per_thread):
                            row = first + tSR_cC[0, r, 0][0]
                            dst = cute.local_tile(mdK_cur[Int64(row), None], (4,), (col_offset // 4,))
                            cute.autovec_copy(tSR_rC[None, r, 0], dst)
                    elif const_expr(self.deterministic):
                        if cta_has_dup != Int32(0):
                            for r in cutlass.range_constexpr(rows_per_thread):
                                k_idx = rIdx[r]
                                r_self = tSR_cC[0, r, 0][0]
                                info = rDupInfo[r]
                                owner = info & Int32(DUP_OWNER_MASK)
                                if (k_idx >= Int32(0)) & (k_idx < seqlen_k_limit) & (owner == r_self):
                                    a = tSR_rC[0, r, 0]
                                    b_v = tSR_rC[1, r, 0]
                                    c_v = tSR_rC[2, r, 0]
                                    d_v = tSR_rC[3, r, 0]
                                    q_idx = info >> Int32(DUP_NEXT_SHIFT)
                                    while q_idx < Int32(self.tile_m):
                                        a = a + params.sdK[q_idx, col_in_subtile, c_buf]
                                        b_v = b_v + params.sdK[q_idx, col_in_subtile + Int32(1), c_buf]
                                        c_v = c_v + params.sdK[q_idx, col_in_subtile + Int32(2), c_buf]
                                        d_v = d_v + params.sdK[q_idx, col_in_subtile + Int32(3), c_buf]
                                        q_idx = params.sEpiDupInfo[q_idx] >> Int32(DUP_NEXT_SHIFT)
                                    red_add_f32x4(
                                        elem_pointer(mdK_cur, (k_idx, col_offset)),
                                        a,
                                        b_v,
                                        c_v,
                                        d_v,
                                    )
                        else:
                            _scatter_dk_nodup(mdK_cur, tSR_rC, rIdx, seqlen_k_limit, col_offset)
                    else:
                        _scatter_dk_nodup(mdK_cur, tSR_rC, rIdx, seqlen_k_limit, col_offset)

                if const_expr(self.deterministic):
                    cute.arch.fence_acq_rel_cta()
                    self.epi_bar.sync()

                if const_expr(not self.store_occurrences):
                    sI_read = sI_read ^ Int32(1)

            if const_expr(not self.store_occurrences):
                cute.arch.cp_async_wait_group(0)
            work.advance()
        return acc, work


@jit_cache
def compile_dk_bwd(op: SparseMlaBwdDkKernel):
    """Compile ``SparseMlaBwdDkKernel`` with TVM-FFI and dynamic sequence/top_k shapes."""
    sym = cute.sym_int
    b, b_plus_1, s_q, s_k, top_k, det_w = sym(), sym(), sym(), sym(), sym(), sym()
    q_lead = (sym(),) if op.varlen else (b, s_q)
    k_lead = (sym(),) if op.varlen else (b, s_k)
    dtype_cute = op.dtype_cute
    div16 = 128 // dtype_cute.width
    div32 = 4

    mdS = make_compact_fake(dtype_cute, (*q_lead, op.nheads, top_k), div16)
    mI = make_compact_fake(Int32, (*q_lead, top_k), div32)
    mQ = make_compact_fake(dtype_cute, (*q_lead, op.nheads, op.dim), div16)
    dk_shape = (det_w, *k_lead, op.dim) if op.deterministic else (*k_lead, op.dim)
    mdK = (
        make_compact_fake(Float32, dk_shape, div32)
        if op.store_occurrences
        else make_strided_fake(Float32, dk_shape, div32)
    )
    mCuQ = make_compact_fake(Int32, (b_plus_1,), 1) if op.varlen else None
    mCuK = make_compact_fake(Int32, (b_plus_1,), 1) if op.varlen else None

    return compile_tvm_ffi(
        op,
        mdS,
        mI,
        mQ,
        mdK,
        mCuQ,
        mCuK,
        name="sparse_mla_bwd_dk",
        opt_level=2,
        gpu_arch=get_compile_target().gpu_arch,
    )
