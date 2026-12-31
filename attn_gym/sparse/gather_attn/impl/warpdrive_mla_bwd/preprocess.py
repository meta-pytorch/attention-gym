"""Native warpdrive preprocess (dPsum + lse_ref / scale_p) and deterministic dSink kernels."""

from __future__ import annotations

import operator
from dataclasses import dataclass

import cuda.bindings.driver as cuda
import cutlass
import torch
from cutlass import Float32, Int32, Int64, const_expr, cute
from cutlass.cute.arch import inline_ptx

from attn_gym._backends.cute.utils import cute_dtype, normalize_compact_tensor
from attn_gym._backends.device import initialized_cuda_device
from attn_gym.sparse.gather_attn.impl.warpdrive_mla_bwd.gather import (
    LOG2_E,
    make_compact_fake,
    sparse_mla_qhead_tile,
    warp_reduce,
)
from attn_gym.warpdrive import (
    Local,
    OneShot,
    Raster,
    SingleCta,
    SmemPlan,
    WarpSpecialized,
    WorkCursor,
    WorkStream,
    role,
)
from attn_gym.warpdrive.cache import compile_tvm_ffi, get_compile_target, jit_cache
from attn_gym.warpdrive.cache.target import compile_target_scope, detect_cuda_compile_target


@dataclass(frozen=True)
class PreprocessParams:
    mO: cute.Tensor
    mdO: cute.Tensor
    mOlo: cute.Tensor | None
    mLse: cute.Tensor
    mDpsum: cute.Tensor
    mLseRef: cute.Tensor | None
    mRowMax: cute.Tensor | None
    mScaleP: cute.Tensor | None
    mLiveCuQ: cute.Tensor | None
    mBwdMax: cute.Tensor | None
    mBwdInvSum: cute.Tensor | None
    softmax_scale: Float32


class SparseMlaBwdPreprocessKernel(WarpSpecialized):
    """Fused ``dPsum = sum(O * dO)`` and ``lse_ref`` / ``scale_p`` preprocess with tile-width padding.

    Each warp processes one ``(token, head)`` row:
    - Real heads ``h < nheads``: 128-bit vectorized dot product over ``head_dim_v`` (adding ``o_lo``
      when provided), plus ``lse_ref`` (recompute-P: natural-log ``LSE`` without ``bwd_stats``, or
      unscaled ``raw_max`` with ``bwd_stats``) or per-group ``scale_p`` (load-P).
    - Padded/inactive rows (``h >= nheads`` or ``tok >= live_end``): zero-fills ``dpsum`` /
      ``scale_p`` and writes ``+inf`` to ``lse_ref`` so padded rows produce ``P = 0``.
    """

    cluster = SingleCta()
    _WARPS_PER_CTA = 4

    def __init__(
        self,
        dtype_cute: type,
        nheads: int,
        head_dim_v: int = 512,
        recompute_p: bool = True,
        has_o_lo: bool = False,
        has_live_cu_q: bool = False,
        has_bwd_stats: bool = False,
    ):
        assert head_dim_v % 32 == 0
        self.dtype_cute = dtype_cute
        self.nheads = nheads
        self.qhead_tile = sparse_mla_qhead_tile(nheads)
        self.head_dim_v = head_dim_v
        self.recompute_p = recompute_p
        self.has_o_lo = has_o_lo
        self.has_live_cu_q = has_live_cu_q
        self.has_bwd_stats = bool(has_bwd_stats)
        self.work = WorkStream(mapping=Raster(), schedule=OneShot(grid="1d"))

    @cute.jit
    def __call__(
        self,
        mO: cute.Tensor,  # (total_tokens, nheads, head_dim_v)
        mdO: cute.Tensor,  # (total_tokens, nheads, head_dim_v)
        mOlo: cute.Tensor | None,  # (total_tokens, nheads, head_dim_v) or None
        mLse: cute.Tensor,  # (total_tokens, nheads)
        mDpsum: cute.Tensor,  # (total_tokens, qhead_tile)
        mLseRef: cute.Tensor | None,  # (total_tokens, qhead_tile) or None
        mRowMax: cute.Tensor | None,  # (total_tokens, num_groups, nheads) or None
        mScaleP: cute.Tensor | None,  # (total_tokens, num_groups, qhead_tile) or None
        mLiveCuQ: cute.Tensor | None,  # (live_num_seqs + 1,) or None
        mBwdMax: cute.Tensor | None,  # (total_tokens, nheads) or None
        mBwdInvSum: cute.Tensor | None,  # (total_tokens, nheads) or None
        softmax_scale: Float32,
        stream: cuda.CUstream,
    ):
        total_tokens = mO.shape[0]
        num_ctas = total_tokens * (self.qhead_tile // self._WARPS_PER_CTA)
        bound = self.work.bind((num_ctas, 1, 1))
        self.kernel(
            mO,
            mdO,
            mOlo,
            mLse,
            mDpsum,
            mLseRef,
            mRowMax,
            mScaleP,
            mLiveCuQ,
            mBwdMax,
            mBwdInvSum,
            softmax_scale,
            bound,
        ).launch(**self.launch_config(bound), stream=stream)

    @cute.kernel
    def kernel(
        self,
        mO: cute.Tensor,
        mdO: cute.Tensor,
        mOlo: cute.Tensor | None,
        mLse: cute.Tensor,
        mDpsum: cute.Tensor,
        mLseRef: cute.Tensor | None,
        mRowMax: cute.Tensor | None,
        mScaleP: cute.Tensor | None,
        mLiveCuQ: cute.Tensor | None,
        mBwdMax: cute.Tensor | None,
        mBwdInvSum: cute.Tensor | None,
        softmax_scale: Float32,
        bound,
    ):
        self.begin_roles(work=bound)
        params = PreprocessParams(
            mO=mO,
            mdO=mdO,
            mOlo=mOlo,
            mLse=mLse,
            mDpsum=mDpsum,
            mLseRef=mLseRef,
            mRowMax=mRowMax,
            mScaleP=mScaleP,
            mLiveCuQ=mLiveCuQ,
            mBwdMax=mBwdMax,
            mBwdInvSum=mBwdInvSum,
            softmax_scale=softmax_scale,
        )
        self.run_roles(params)

    @role(range(4))
    @cute.jit
    def compute(self, params: PreprocessParams, *, work: WorkCursor, me: Local):
        """Reduce ``O * dO`` per ``(token, head)`` warp and write padded ``dpsum`` / ``lse_ref`` / ``scale_p``."""
        warp_idx = me.warp
        lane_idx = me.lane
        vec_elems = 128 // params.mO.element_type.width  # 8 for bf16/fp16
        iters = self.head_dim_v // (cute.arch.WARP_SIZE * vec_elems)
        assert iters * cute.arch.WARP_SIZE * vec_elems == self.head_dim_v
        live_end = (
            Int32(params.mLiveCuQ[params.mLiveCuQ.shape[0] - Int32(1)])
            if const_expr(self.has_live_cu_q)
            else params.mO.shape[0]
        )

        ctas_per_token = self.qhead_tile // self._WARPS_PER_CTA
        while work.valid:
            cta_idx, _, _ = work.item
            # Decode (tok, h) directly from CTA quotient/remainder so cta_idx * 4 cannot wrap int32.
            tok = cta_idx // Int32(ctas_per_token)
            h = (cta_idx % Int32(ctas_per_token)) * Int32(self._WARPS_PER_CTA) + warp_idx
            tok64 = Int64(tok)
            h64 = Int64(h)

            if (tok < live_end) & (h < Int32(self.nheads)):
                acc = Float32(0.0)
                o_row = cute.tiled_divide(params.mO[tok64, h64, None], (vec_elems,))
                do_row = cute.tiled_divide(params.mdO[tok64, h64, None], (vec_elems,))
                if const_expr(self.has_o_lo):
                    olo_row = cute.tiled_divide(params.mOlo[tok64, h64, None], (vec_elems,))
                for it in cutlass.range_constexpr(iters):
                    blk = Int32(it * cute.arch.WARP_SIZE) + lane_idx
                    r_o = cute.make_rmem_tensor((vec_elems,), params.mO.element_type)
                    r_do = cute.make_rmem_tensor((vec_elems,), params.mdO.element_type)
                    cute.autovec_copy(o_row[None, blk], r_o)
                    cute.autovec_copy(do_row[None, blk], r_do)
                    o_f32 = r_o.load().to(Float32)
                    if const_expr(self.has_o_lo):
                        r_olo = cute.make_rmem_tensor((vec_elems,), params.mOlo.element_type)
                        cute.autovec_copy(olo_row[None, blk], r_olo)
                        o_f32 = o_f32 + r_olo.load().to(Float32)
                    prod = o_f32 * r_do.load().to(Float32)
                    r_prod = cute.make_rmem_tensor((vec_elems,), Float32)
                    r_prod.store(prod)
                    for e in cutlass.range_constexpr(vec_elems):
                        acc = acc + r_prod[e]

                acc = warp_reduce(acc, operator.add)

                if const_expr(self.has_bwd_stats):
                    raw_max = Float32(params.mBwdMax[tok64, h64])
                    if lane_idx == Int32(0):
                        params.mDpsum[tok64, h64] = acc
                        if const_expr(self.recompute_p):
                            params.mLseRef[tok64, h64] = raw_max if raw_max != -Float32.inf else Float32(0.0)

                    if const_expr(not self.recompute_p):
                        inv_sum = Float32(params.mBwdInvSum[tok64, h64])
                        scale_log2 = params.softmax_scale * Float32(LOG2_E)
                        num_groups = params.mRowMax.shape[1]
                        g = lane_idx
                        while g < num_groups:
                            g64 = Int64(g)
                            rm = Float32(params.mRowMax[tok64, g64, h64])
                            sc = Float32(0.0)
                            if (rm != -Float32.inf) & (raw_max != -Float32.inf):
                                exp_arg = (rm - raw_max) * scale_log2
                                sc = cute.math.exp2(cutlass.min(exp_arg, Float32(0.0)), fastmath=True) * inv_sum
                            params.mScaleP[tok64, g64, h64] = sc
                            g = g + Int32(cute.arch.WARP_SIZE)
                else:
                    lse_val = Float32(params.mLse[tok64, h64])
                    lse_nat = lse_val if lse_val != -Float32.inf else Float32(0.0)

                    if lane_idx == Int32(0):
                        params.mDpsum[tok64, h64] = acc
                        if const_expr(self.recompute_p):
                            params.mLseRef[tok64, h64] = lse_nat

                    if const_expr(not self.recompute_p):
                        num_groups = params.mRowMax.shape[1]
                        g = lane_idx
                        while g < num_groups:
                            g64 = Int64(g)
                            rm = Float32(params.mRowMax[tok64, g64, h64])
                            sc = Float32(0.0)
                            if (rm != -Float32.inf) & (lse_val != -Float32.inf) & (lse_val != Float32.inf):
                                exp_arg = (params.softmax_scale * rm - lse_val) * Float32(LOG2_E)
                                sc = cute.math.exp2(cutlass.min(exp_arg, Float32(0.0)), fastmath=True)
                            params.mScaleP[tok64, g64, h64] = sc
                            g = g + Int32(cute.arch.WARP_SIZE)
            else:
                if lane_idx == Int32(0):
                    params.mDpsum[tok64, h64] = Float32(0.0)
                    if const_expr(self.recompute_p):
                        params.mLseRef[tok64, h64] = Float32.inf
                if const_expr(not self.recompute_p):
                    num_groups = params.mScaleP.shape[1]
                    g = lane_idx
                    while g < num_groups:
                        params.mScaleP[tok64, Int64(g), h64] = Float32(0.0)
                        g = g + Int32(cute.arch.WARP_SIZE)

            work.advance()
        return work


@jit_cache
def compile_preprocess(op: SparseMlaBwdPreprocessKernel):
    """Compile and cache :class:`SparseMlaBwdPreprocessKernel` via TVM-FFI."""
    sym = cute.sym_int
    total_tokens = sym()
    num_groups = sym()
    live_cu_len = sym()
    div = 128 // op.dtype_cute.width

    mO = make_compact_fake(op.dtype_cute, (total_tokens, op.nheads, op.head_dim_v), div)
    mdO = make_compact_fake(op.dtype_cute, (total_tokens, op.nheads, op.head_dim_v), div)
    mOlo = make_compact_fake(op.dtype_cute, (total_tokens, op.nheads, op.head_dim_v), div) if op.has_o_lo else None
    mLse = make_compact_fake(Float32, (total_tokens, op.nheads), 1)
    mDpsum = make_compact_fake(Float32, (total_tokens, op.qhead_tile), 1)
    mLseRef = make_compact_fake(Float32, (total_tokens, op.qhead_tile), 1) if op.recompute_p else None
    mRowMax = make_compact_fake(Float32, (total_tokens, num_groups, op.nheads), 1) if not op.recompute_p else None
    mScaleP = make_compact_fake(Float32, (total_tokens, num_groups, op.qhead_tile), 1) if not op.recompute_p else None
    mLiveCuQ = make_compact_fake(Int32, (live_cu_len,), 1) if op.has_live_cu_q else None
    mBwdMax = make_compact_fake(Float32, (total_tokens, op.nheads), 1) if op.has_bwd_stats else None
    mBwdInvSum = (
        make_compact_fake(Float32, (total_tokens, op.nheads), 1) if (op.has_bwd_stats and not op.recompute_p) else None
    )

    return compile_tvm_ffi(
        op,
        mO,
        mdO,
        mOlo,
        mLse,
        mDpsum,
        mLseRef,
        mRowMax,
        mScaleP,
        mLiveCuQ,
        mBwdMax,
        mBwdInvSum,
        Float32(1.0),
        name="sparse_mla_bwd_preprocess",
        opt_level=2,
        gpu_arch=get_compile_target().gpu_arch,
    )


def run_bwd_preprocess(
    out: torch.Tensor,
    dout: torch.Tensor,
    lse: torch.Tensor,
    softmax_scale: float,
    *,
    recompute_p: bool,
    row_max: torch.Tensor | None = None,
    o_lo: torch.Tensor | None = None,
    bwd_max: torch.Tensor | None = None,
    bwd_inv_sum: torch.Tensor | None = None,
    live_cu_seqlens_q: torch.Tensor | None = None,
    checked: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Compute tile-padded ``(dpsum, lse_ref, scale_p)`` in one fused warpdrive launch.

    For ``recompute_p=True``, ``lse_ref`` stores natural-log ``LSE`` when ``bwd_max``/``bwd_inv_sum``
    are omitted, unscaled ``bwd_max`` when provided, and ``+inf`` for padded/inactive rows.
    """
    if (bwd_max is None) != (bwd_inv_sum is None):
        raise ValueError("run_bwd_preprocess: bwd_max and bwd_inv_sum must both be provided or both None")
    try:
        dtype_cute = cute_dtype(out.dtype).cute_type
    except TypeError as exc:
        raise ValueError(f"run_bwd_preprocess: unsupported dtype {out.dtype}") from exc
    if o_lo is not None and o_lo.dtype != out.dtype:
        raise ValueError(f"run_bwd_preprocess: o_lo.dtype ({o_lo.dtype}) must match out.dtype ({out.dtype})")
    nheads = out.shape[-2]
    head_dim_v = out.shape[-1]
    qhead_tile = sparse_mla_qhead_tile(nheads)
    lead_shape = out.shape[:-2]
    total_tokens = 1
    for d in lead_shape:
        total_tokens *= d

    out_2d = normalize_compact_tensor(out, alignment_bytes=16).reshape(total_tokens, nheads, head_dim_v)
    dout_2d = normalize_compact_tensor(dout, alignment_bytes=16).reshape(total_tokens, nheads, head_dim_v)
    olo_2d = (
        normalize_compact_tensor(o_lo, alignment_bytes=16).reshape(total_tokens, nheads, head_dim_v)
        if o_lo is not None
        else None
    )
    lse_2d = lse.contiguous().reshape(total_tokens, nheads)
    has_bwd_stats = bwd_max is not None
    bwd_max_2d = bwd_max.contiguous().reshape(total_tokens, nheads) if has_bwd_stats else None
    bwd_inv_sum_2d = (
        bwd_inv_sum.contiguous().reshape(total_tokens, nheads) if (has_bwd_stats and not recompute_p) else None
    )

    dpsum = torch.empty(*lead_shape, qhead_tile, dtype=torch.float32, device=out.device)
    dpsum_2d = dpsum.reshape(total_tokens, qhead_tile)

    if recompute_p:
        lse_ref = torch.empty(*lead_shape, qhead_tile, dtype=torch.float32, device=out.device)
        lse_ref_2d = lse_ref.reshape(total_tokens, qhead_tile)
        row_max_3d = None
        scale_p = None
        scale_p_3d = None
    else:
        assert row_max is not None
        num_groups = row_max.shape[-2]
        lse_ref = None
        lse_ref_2d = None
        row_max_3d = row_max.contiguous().reshape(total_tokens, num_groups, nheads)
        scale_p = torch.empty(*lead_shape, num_groups, qhead_tile, dtype=torch.float32, device=out.device)
        scale_p_3d = scale_p.reshape(total_tokens, num_groups, qhead_tile)

    live_cu_q = None if live_cu_seqlens_q is None else live_cu_seqlens_q.contiguous().to(torch.int32)
    preprocess_kwargs = {
        "nheads": nheads,
        "head_dim_v": head_dim_v,
        "recompute_p": recompute_p,
        "has_o_lo": o_lo is not None,
        "has_live_cu_q": live_cu_q is not None,
        "checked": checked,
    }
    if has_bwd_stats:
        preprocess_kwargs["has_bwd_stats"] = True
    op = SparseMlaBwdPreprocessKernel.get_or_build(dtype_cute, **preprocess_kwargs)
    with compile_target_scope(detect_cuda_compile_target(out.device.index)):
        compiled = compile_preprocess(op)
    with initialized_cuda_device(out):
        compiled(
            out_2d,
            dout_2d,
            olo_2d,
            lse_2d,
            dpsum_2d,
            lse_ref_2d,
            row_max_3d,
            scale_p_3d,
            live_cu_q,
            bwd_max_2d,
            bwd_inv_sum_2d,
            float(softmax_scale),
        )
    return dpsum, lse_ref, scale_p


# --------------------------------------------------------------------------- #
# Deterministic dSink reduction                                               #
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class DsinkParams:
    mDpsum: cute.Tensor
    mLse: cute.Tensor
    mSink: cute.Tensor
    mDSink: cute.Tensor
    mLiveCuQ: cute.Tensor | None
    mBwdMax: cute.Tensor | None
    mBwdInvSum: cute.Tensor | None
    softmax_scale: Float32
    sReduce: cute.Tensor


class SparseMlaBwdDsinkReduceKernel(WarpSpecialized):
    """Bitwise-deterministic per-head reduction ``dsink[h] = -sum_t(dpsum[t, h] * p_sink[t, h])``."""

    cluster = SingleCta()
    _NUM_WARPS = 8

    def __init__(self, sink_dtype_cute: type, has_live_cu_q: bool = False, has_bwd_stats: bool = False):
        self.sink_dtype_cute = sink_dtype_cute
        self.has_live_cu_q = has_live_cu_q
        self.has_bwd_stats = bool(has_bwd_stats)
        self.smem_plan = SmemPlan()
        self.smem_plan.buffer("reduce", Float32, align=16)
        self.work = WorkStream(mapping=Raster(), schedule=OneShot(grid="1d"))

    @cute.jit
    def __call__(
        self,
        mDpsum: cute.Tensor,  # (rows, nheads)
        mLse: cute.Tensor,  # (rows, nheads)
        mSink: cute.Tensor,  # (nheads,)
        mDSink: cute.Tensor,  # (nheads,)
        mLiveCuQ: cute.Tensor | None,  # (live_num_seqs + 1,) or None
        mBwdMax: cute.Tensor | None,  # (rows, nheads) or None
        mBwdInvSum: cute.Tensor | None,  # (rows, nheads) or None
        softmax_scale: Float32,
        stream: cuda.CUstream,
    ):
        bound = self.work.bind((mSink.shape[0], 1, 1))
        self.kernel(
            mDpsum,
            mLse,
            mSink,
            mDSink,
            mLiveCuQ,
            mBwdMax,
            mBwdInvSum,
            softmax_scale,
            bound,
        ).launch(**self.launch_config(bound), stream=stream)

    @cute.kernel
    def kernel(
        self,
        mDpsum: cute.Tensor,
        mLse: cute.Tensor,
        mSink: cute.Tensor,
        mDSink: cute.Tensor,
        mLiveCuQ: cute.Tensor | None,
        mBwdMax: cute.Tensor | None,
        mBwdInvSum: cute.Tensor | None,
        softmax_scale: Float32,
        bound,
    ):
        self.begin_roles(work=bound, layouts={"reduce": cute.make_layout((self._NUM_WARPS,))})
        params = DsinkParams(
            mDpsum=mDpsum,
            mLse=mLse,
            mSink=mSink,
            mDSink=mDSink,
            mLiveCuQ=mLiveCuQ,
            mBwdMax=mBwdMax,
            mBwdInvSum=mBwdInvSum,
            softmax_scale=softmax_scale,
            sReduce=self.buffer("reduce"),
        )
        self.run_roles(params)

    @role(range(8))
    @cute.jit
    def reduce(self, params: DsinkParams, *, work: WorkCursor, me: Local):
        """Accumulate per-head sink gradient deterministically across live rows and reduce across warps."""
        tidx = me.tid
        lane_idx = me.lane
        warp_idx = me.warp
        num_threads = self._NUM_WARPS * cute.arch.WARP_SIZE
        live_rows = (
            Int32(params.mLiveCuQ[params.mLiveCuQ.shape[0] - Int32(1)])
            if const_expr(self.has_live_cu_q)
            else params.mDpsum.shape[0]
        )

        while work.valid:
            head_idx, _, _ = work.item
            sink_val = Float32(params.mSink[head_idx])
            acc = Float32(0.0)
            row = tidx
            head64 = Int64(head_idx)
            while row < live_rows:
                row64 = Int64(row)
                dpsum_val = Float32(params.mDpsum[row64, head64])
                sink_prob = Float32(0.0)
                if const_expr(self.has_bwd_stats):
                    raw_max = Float32(params.mBwdMax[row64, head64])
                    inv_sum = Float32(params.mBwdInvSum[row64, head64])
                    if raw_max == -Float32.inf:
                        sink_prob = Float32(1.0) if sink_val != -Float32.inf else Float32(0.0)
                    elif sink_val == -Float32.inf:
                        sink_prob = Float32(0.0)
                    else:
                        # Match forward's FP32-rounded product so SASS does not contract
                        # sink_val - raw_max * softmax_scale into FFMA on fractional-scale ties.
                        row_max_nat = inline_ptx(
                            "mul.rn.f32 $0, $1, $2;",
                            write_only_types=[Float32],
                            read_only_args=[raw_max, params.softmax_scale],
                        )
                        if (sink_val == Float32.inf) | ((sink_val - row_max_nat) >= Float32(60.0)):
                            sink_prob = Float32(1.0)
                        else:
                            sink_prob = (
                                cute.math.exp2((sink_val - row_max_nat) * Float32(LOG2_E), fastmath=True) * inv_sum
                            )
                else:
                    lse_val = Float32(params.mLse[row64, head64])
                    if lse_val == -Float32.inf:
                        sink_prob = Float32(1.0)
                    elif lse_val != Float32.inf:
                        sink_prob = cute.math.exp2(
                            cutlass.min((sink_val - lse_val) * Float32(LOG2_E), Float32(0.0)), fastmath=True
                        )
                acc = acc - sink_prob * dpsum_val
                row = row + Int32(num_threads)

            acc = warp_reduce(acc, operator.add)
            if lane_idx == Int32(0):
                params.sReduce[warp_idx] = acc
            cute.arch.sync_threads()

            if warp_idx == Int32(0):
                w_val = params.sReduce[lane_idx] if lane_idx < Int32(self._NUM_WARPS) else Float32(0.0)
                total = warp_reduce(w_val, operator.add)
                if lane_idx == Int32(0):
                    params.mDSink[head_idx] = total.to(params.mDSink.element_type)
            cute.arch.sync_threads()
            work.advance()
        return work


@jit_cache
def compile_dsink_reduce(op: SparseMlaBwdDsinkReduceKernel):
    """Compile and cache :class:`SparseMlaBwdDsinkReduceKernel` via TVM-FFI."""
    sym = cute.sym_int
    rows = sym()
    nheads = sym()
    dpsum_stride0 = cute.sym_int64()
    live_cu_len = sym()

    mDpsum = cute.runtime.make_fake_tensor(Float32, (rows, nheads), stride=(dpsum_stride0, 1), assumed_align=4)
    mLse = make_compact_fake(Float32, (rows, nheads), 1)
    mSink = make_compact_fake(op.sink_dtype_cute, (nheads,), 1)
    mDSink = make_compact_fake(op.sink_dtype_cute, (nheads,), 1)
    mLiveCuQ = make_compact_fake(Int32, (live_cu_len,), 1) if op.has_live_cu_q else None
    mBwdMax = make_compact_fake(Float32, (rows, nheads), 1) if op.has_bwd_stats else None
    mBwdInvSum = make_compact_fake(Float32, (rows, nheads), 1) if op.has_bwd_stats else None
    return compile_tvm_ffi(
        op,
        mDpsum,
        mLse,
        mSink,
        mDSink,
        mLiveCuQ,
        mBwdMax,
        mBwdInvSum,
        Float32(1.0),
        name="sparse_mla_bwd_dsink_reduce",
        opt_level=2,
        gpu_arch=get_compile_target().gpu_arch,
    )


def run_bwd_dsink_reduce(
    dpsum_valid: torch.Tensor,
    lse: torch.Tensor,
    attention_sink: torch.Tensor,
    *,
    softmax_scale: float = 1.0,
    bwd_max: torch.Tensor | None = None,
    bwd_inv_sum: torch.Tensor | None = None,
    live_cu_seqlens_q: torch.Tensor | None = None,
    checked: bool = False,
) -> torch.Tensor:
    """Compute ``dsink`` (same dtype/shape as ``attention_sink``) deterministically."""
    if (bwd_max is None) != (bwd_inv_sum is None):
        raise ValueError("run_bwd_dsink_reduce: bwd_max and bwd_inv_sum must both be provided or both None")
    nheads = attention_sink.shape[0]
    rows = lse.numel() // nheads
    dpsum_2d = dpsum_valid.reshape(rows, nheads)
    lse_2d = lse.contiguous().reshape(rows, nheads)
    sink_1d = attention_sink.contiguous()
    has_bwd_stats = bwd_max is not None
    bwd_max_2d = bwd_max.contiguous().reshape(rows, nheads) if has_bwd_stats else None
    bwd_inv_sum_2d = bwd_inv_sum.contiguous().reshape(rows, nheads) if has_bwd_stats else None
    try:
        sink_dtype_cute = cute_dtype(sink_1d.dtype).cute_type
    except TypeError as exc:
        raise ValueError(f"run_bwd_dsink_reduce: unsupported dtype {sink_1d.dtype}") from exc
    live_cu_q = None if live_cu_seqlens_q is None else live_cu_seqlens_q.contiguous().to(torch.int32)
    dsink = torch.empty_like(sink_1d)
    dsink_kwargs = {"has_live_cu_q": live_cu_q is not None, "checked": checked}
    if has_bwd_stats:
        dsink_kwargs["has_bwd_stats"] = True
    op = SparseMlaBwdDsinkReduceKernel.get_or_build(sink_dtype_cute, **dsink_kwargs)
    with compile_target_scope(detect_cuda_compile_target(lse.device.index)):
        compiled = compile_dsink_reduce(op)
    with initialized_cuda_device(lse):
        compiled(dpsum_2d, lse_2d, sink_1d, dsink, live_cu_q, bwd_max_2d, bwd_inv_sum_2d, float(softmax_scale))
    return dsink
