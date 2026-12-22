"""Shared layout, math, TMA, cp.async gather, and FP32x4 scatter helpers for warpdrive sparse MLA backward."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import cutlass
from cutlass import Boolean, Float32, Int32, Int64, Uint32, const_expr, cute
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cutlass_dsl import dsl_user_op

from attn_gym.sparse.gather_attn.impl.warpdrive_mla_fwd import _load_clamped_index as load_index_clamped
from attn_gym.warpdrive.cache import make_fake_compact_tensor, make_fake_strided_tensor
from attn_gym.warpdrive.primitives.gather_copy import (
    DUP_NEXT_SHIFT,
    DUP_OWNER_MASK,
)


@cute.jit
def red_add_f32x4(ptr: cute.Pointer, v0: Float32, v1: Float32, v2: Float32, v3: Float32) -> None:
    """128-bit relaxed GPU-scope FP32 vector atomic add via native ``cute.arch.red``."""
    vec = cute.make_rmem_tensor((4,), Float32)
    vec[0], vec[1], vec[2], vec[3] = v0, v1, v2, v3
    cute.arch.red(ptr, vec.load().ir_value(), op="add", dtype=Float32, sem="relaxed", scope="gpu")


LOG2_E: float = math.log2(math.e)


def make_compact_fake(dt: type, shape: tuple, align_elems: int = 1):
    """Row-major compact fake tensor with 64-bit strides for TVM-FFI compilation."""
    return make_fake_compact_tensor(dt, shape, assumed_align=align_elems * (dt.width // 8))


def make_strided_fake(dt: type, shape: tuple, align_elems: int = 1):
    """Contiguous-last-dim fake tensor with 64-bit symbolic outer strides for sliced views."""
    return make_fake_strided_tensor(dt, shape, assumed_align=align_elems * (dt.width // 8))


def sparse_mla_qhead_tile(nheads: int) -> int:
    """Q-head tile height for sparse MLA backward: 64 for H <= 64, 128 for H > 64."""
    if nheads < 1 or nheads > 128:
        raise ValueError(f"sparse MLA backward supports 1 <= nheads <= 128, got {nheads}")
    return 64 if nheads <= 64 else 128


def group_bs_modes(t: cute.Tensor) -> cute.Tensor:
    """Flatten leading ``(b, s_q, ...)`` into ``(b * s_q, ...)`` in row-major token order."""
    t_sb = cute.make_tensor(
        t.iterator,
        cute.make_layout(
            (t.shape[1], t.shape[0], *t.shape[2:]),
            stride=(t.stride[1], t.stride[0], *t.stride[2:]),
        ),
    )
    return cute.group_modes(t_sb, 0, 2)


def select_modes(t: cute.Tensor, order: list[int]) -> cute.Tensor:
    """Permute modes of tensor ``t`` according to ``order``."""
    return cute.make_tensor(t.iterator, cute.select(t.layout, mode=order))


def pack_gqa_layout(
    t: cute.Tensor,
    qhead_per_kvhead: int,
    nheads_kv: int,
    head_idx: int,
    seqlen_idx: int = 0,
) -> cute.Tensor:
    """Pack ``qhead_per_kvhead`` Q heads into the query sequence mode (mode ``seqlen_idx``)."""
    shape = t.shape
    stride = t.stride
    new_shape = (
        *shape[:seqlen_idx],
        (qhead_per_kvhead, shape[seqlen_idx]),
        *shape[seqlen_idx + 1 : head_idx],
        nheads_kv,
        *shape[head_idx + 1 :],
    )
    new_stride = (
        *stride[:seqlen_idx],
        (stride[head_idx], stride[seqlen_idx]),
        *stride[seqlen_idx + 1 : head_idx],
        stride[head_idx] * qhead_per_kvhead,
        *stride[head_idx + 1 :],
    )
    return cute.make_tensor(t.iterator, cute.make_layout(new_shape, stride=new_stride))


def qheads_first_tma_view(t: cute.Tensor, qhead_per_kvhead_valid: int, head_idx: int) -> cute.Tensor:
    """Re-order ``(seqlen, ..., h, ...)`` to ``(h, ..., seqlen, ...)`` with finite head extent.

    Used when ``nheads < tile_m`` so TMA's OOB zero-fill pads rows ``[nheads, tile_m)`` instead of
    aliasing the next token's heads.
    """
    rank = cute.rank(t)
    assert head_idx != 0 and head_idx < rank
    order = [head_idx, *range(1, head_idx), 0, *range(head_idx + 1, rank)]
    t_view = select_modes(t, order)
    shape = list(t_view.shape)
    shape[0] = qhead_per_kvhead_valid
    return cute.make_tensor(t_view.iterator, cute.make_layout(tuple(shape), stride=t_view.stride))


def regroup_padded_qheads(tma_tensor: cute.Tensor, qhead_per_kvhead: int, head_idx: int) -> cute.Tensor:
    """Restore ``pack_gqa_layout`` mode order on a TMA coordinate tensor built from ``qheads_first_tma_view``."""
    shape = tma_tensor.shape
    stride = tma_tensor.stride
    new_shape = (
        (qhead_per_kvhead, shape[head_idx]),
        *shape[1:head_idx],
        1,
        *shape[head_idx + 1 :],
    )
    new_stride = (
        (stride[0], stride[head_idx]),
        *stride[1:head_idx],
        0,
        *stride[head_idx + 1 :],
    )
    return cute.make_tensor(tma_tensor.iterator, cute.make_layout(new_shape, stride=new_stride))


def transpose_view(a: cute.Tensor) -> cute.Tensor:
    """Transpose the first two modes of ``a``, leaving trailing modes unchanged."""
    shape = (a.shape[1], a.shape[0], *a.shape[2:])
    order = (1, 0, *range(2, cute.rank(a)))
    return cute.composition(a, cute.make_ordered_layout(shape, order=order))


def convert_layout_acc_mn(acc_layout: cute.Layout, transpose: bool = False) -> cute.Layout:
    """Convert ``((2, 2[, V]), MMA_M, MMA_N, ...)`` to ``((2, MMA_M), (2[, V], MMA_N), ...)``."""
    acc_layout_col_major = cute.make_layout(acc_layout.shape)
    shape = (
        (acc_layout_col_major.shape[0][1], acc_layout_col_major.shape[1]),
        (
            acc_layout_col_major.shape[0][0],
            *acc_layout_col_major.shape[0][2:],
            acc_layout_col_major.shape[2],
        ),
        *acc_layout_col_major.shape[3:],
    )
    stride = (
        (acc_layout_col_major.stride[0][1], acc_layout_col_major.stride[1]),
        (
            acc_layout_col_major.stride[0][0],
            *acc_layout_col_major.stride[0][2:],
            acc_layout_col_major.stride[2],
        ),
        *acc_layout_col_major.stride[3:],
    )
    if const_expr(transpose):
        shape = (shape[1], shape[0], *shape[2:])
        stride = (stride[1], stride[0], *stride[2:])
    acc_layout_mn = cute.make_layout(shape, stride=stride)
    return cute.composition(acc_layout, acc_layout_mn)


def reshape_acc_to_mn(acc: cute.Tensor, transpose: bool = False) -> cute.Tensor:
    """Reshape a T2R/MMA fragment tensor to ``(M, N, ...)`` view."""
    return cute.make_tensor(acc.iterator, convert_layout_acc_mn(acc.layout, transpose=transpose))


def transform_partitioned_tensor_layout(tensor: cute.Tensor) -> cute.Tensor:
    """Flatten ``((ATOM_M, ATOM_N), MMA_M, MMA_N, ...)`` into ``((ATOM_M, MMA_M), (ATOM_N, MMA_N), ...)``."""
    return cute.make_tensor(
        tensor.iterator,
        cute.make_layout(
            (
                (tensor.shape[0][0], tensor.shape[1]),
                (tensor.shape[0][1], tensor.shape[2]),
                *tensor.shape[3:],
            ),
            stride=(
                (tensor.stride[0][0], tensor.stride[1]),
                (tensor.stride[0][1], tensor.stride[2]),
                *tensor.stride[3:],
            ),
        ),
    )


def _widen_coord(coord):
    """Recursively widen ``Int32`` coordinate entries to ``Int64`` for 64-bit offset math."""
    if isinstance(coord, tuple):
        return tuple(_widen_coord(c) for c in coord)
    if isinstance(coord, Int32):
        return Int64(coord)
    return coord


@dsl_user_op
def elem_pointer(x: cute.Tensor, coord: cute.Coord, *, loc=None, ip=None) -> cute.Pointer:
    """Return a typed pointer to element ``coord`` of tensor ``x`` using 64-bit coordinate math."""
    return x.iterator + cute.crd2idx(_widen_coord(coord), x.layout, loc=loc, ip=ip)


@dsl_user_op
def shuffle_sync(
    value: cute.Numeric,
    offset: cute.typing.Int,
    width: cutlass.Constexpr[int] = cute.arch.WARP_SIZE,
    *,
    loc=None,
    ip=None,
) -> cute.Numeric:
    """Warp shuffle supporting 32-bit and 64-bit scalars across sub-warp width ``width``."""
    assert value.width % 32 == 0, "shuffle_sync requires a multiple of 32 bits"
    mask_and_clamp = ((cute.arch.WARP_SIZE - width) << 8) | (cute.arch.WARP_SIZE - 1)
    return cute.arch.shuffle_sync(value, offset, mask_and_clamp=mask_and_clamp, loc=loc, ip=ip)


@cute.jit
def warp_reduce(
    val: cute.Numeric,
    op: Callable,
    width: cutlass.Constexpr[int] = cute.arch.WARP_SIZE,
) -> cute.Numeric:
    """Butterfly warp reduction of scalar ``val`` over ``width`` lanes."""
    for i in cutlass.range_constexpr(int(math.log2(width))):
        val = op(val, cute.arch.shuffle_sync_bfly(val, offset=1 << i))
    return val


def tiled_copy_2d_by_threads(
    dtype: type[cutlass.Numeric],
    threads_per_row: int,
    num_threads: int,
    num_copy_elems: int = 1,
    is_async: bool = False,
) -> cute.TiledCopy:
    """Build a row-major 2D TiledCopy with ``threads_per_row`` threads per row and ``num_copy_elems`` each."""
    num_copy_bits = num_copy_elems * dtype.width
    copy_op = cpasync.CopyG2SOp() if is_async else cute.nvgpu.CopyUniversalOp()
    copy_atom = cute.make_copy_atom(copy_op, dtype, num_bits_per_copy=num_copy_bits)
    assert num_threads % threads_per_row == 0
    thr_layout = cute.make_ordered_layout(
        (num_threads // threads_per_row, threads_per_row),
        order=(1, 0),
    )
    val_layout = cute.make_layout((1, num_copy_elems))
    return cute.make_tiled_copy_tv(copy_atom, thr_layout, val_layout)


def tiled_copy_2d_by_width(
    dtype: type[cutlass.Numeric],
    major_mode_size: int,
    num_threads: int,
    is_async: bool = False,
) -> cute.TiledCopy:
    """Build a 128-bit vectorized row-major 2D TiledCopy across a row of ``major_mode_size`` elements."""
    num_copy_bits = math.gcd(major_mode_size, 128 // dtype.width) * dtype.width
    copy_elems = num_copy_bits // dtype.width
    threads_per_row = major_mode_size // copy_elems
    return tiled_copy_2d_by_threads(
        dtype,
        threads_per_row=threads_per_row,
        num_threads=num_threads,
        num_copy_elems=copy_elems,
        is_async=is_async,
    )


@cute.jit
def umma_gemm(
    tiled_mma: cute.TiledMma,
    acc: cute.Tensor,
    tCrA: cute.Tensor,
    tCrB: cute.Tensor,
    zero_init: cutlass.Constexpr[bool] = False,
    k_start: cutlass.Constexpr[int] = 0,
) -> None:
    """Issue B's K-blocks against A starting at ``k_start``, without mutating ``tiled_mma``.

    Grouping into a runtime ``unroll=1`` outer loop keeps MMA descriptor lifetimes local so
    ``ptxas -O3`` avoids hoisting descriptors into stack spills.
    """
    atom = cute.make_mma_atom(tiled_mma.op)
    k_blocks = cute.size(tCrB.shape[2])
    assert k_start + k_blocks <= cute.size(tCrA.shape[2])
    group = 4 if const_expr(k_blocks >= 8 and k_blocks % 4 == 0) else (2 if const_expr(k_blocks % 2 == 0) else 1)
    assert k_blocks % group == 0
    for outer in cutlass.range(k_blocks // group, unroll=1):
        for inn in cutlass.range_constexpr(group):
            kb = outer * group + inn
            atom.set(tcgen05.Field.ACCUMULATE, outer != Int32(0) if const_expr(zero_init and inn == 0) else True)
            cute.gemm(atom, acc, tCrA[None, None, k_start + kb], tCrB[None, None, kb], acc)


def strip_worker_mode(t: cute.Tensor) -> tuple[cute.Tensor, Int64]:
    """Drop a leading deterministic worker mode, returning ``(slice_view, worker_stride)``."""
    return cute.make_tensor(t.iterator, cute.make_layout(t.shape[1:], stride=t.stride[1:])), Int64(t.stride[0])


@cute.jit
def offset_worker_slice(t: cute.Tensor, worker_idx: Int32, worker_stride: Int64) -> cute.Tensor:
    """Advance ``t``'s base pointer to ``worker_idx``'s private FP32 accumulator slice."""
    return cute.make_tensor(t.iterator + Int64(worker_idx) * worker_stride, t.layout)


@cute.jit
def _scatter_fp32x4_nodup(
    md_cur: cute.Tensor,
    tSR_r: cute.Tensor,
    tCoord: cute.Tensor,
    rIdx: cute.Tensor,
    seqlen_k: Int32,
    col_base: cutlass.Constexpr[int],
    col_w_stride: cutlass.Constexpr[int] = 0,
) -> None:
    """Scatter a 1-half or 2-half FP32x4 tile directly via GPU-scope vector atomic adds."""
    rows_per_thread = cute.size(rIdx.shape[0])
    is_2half = cute.rank(tSR_r) == 4
    for j in cutlass.range_constexpr(rows_per_thread):
        gmem_n_idx = rIdx[j]
        if (gmem_n_idx >= Int32(0)) & (gmem_n_idx < seqlen_k):
            col_s = tCoord[0, j, 0][1]
            if const_expr(is_2half):
                for w in cutlass.range_constexpr(2):
                    offset = col_base + col_w_stride * w + col_s
                    red_add_f32x4(
                        elem_pointer(md_cur, (gmem_n_idx, offset)),
                        tSR_r[0, j, 0, w],
                        tSR_r[1, j, 0, w],
                        tSR_r[2, j, 0, w],
                        tSR_r[3, j, 0, w],
                    )
            else:
                red_add_f32x4(
                    elem_pointer(md_cur, (gmem_n_idx, col_base + col_s)),
                    tSR_r[0, j, 0],
                    tSR_r[1, j, 0],
                    tSR_r[2, j, 0],
                    tSR_r[3, j, 0],
                )


@cute.jit
def scatter_fp32x4(
    md_cur: cute.Tensor,
    sBuf: cute.Tensor,
    tSR_r: cute.Tensor,
    tCoord: cute.Tensor,
    rIdx: cute.Tensor,
    rDupInfo: cute.Tensor | None,
    sEpiDupInfo: cute.Tensor | None,
    cta_has_dup: Int32,
    seqlen_k: Int32,
    col_base: cutlass.Constexpr[int],
    stage_base,
    tile_n: cutlass.Constexpr[int],
    deterministic: cutlass.Constexpr[bool],
    col_w_stride: cutlass.Constexpr[int] = 0,
) -> None:
    """Scatter a 1-half or 2-half FP32x4 tile to ``md_cur``, merging in-CTA duplicate keys when deterministic."""
    rows_per_thread = cute.size(rIdx.shape[0])
    is_2half = cute.rank(tSR_r) == 4
    if const_expr(deterministic):
        if cta_has_dup != Int32(0):
            for j in cutlass.range_constexpr(rows_per_thread):
                gmem_n_idx = rIdx[j]
                r_self = tCoord[0, j, 0][0]
                info = rDupInfo[j]
                owner = info & Int32(DUP_OWNER_MASK)
                if (gmem_n_idx >= Int32(0)) & (gmem_n_idx < seqlen_k) & (owner == r_self):
                    col_s = tCoord[0, j, 0][1]
                    num_halves = 2 if const_expr(is_2half) else 1
                    for w in cutlass.range_constexpr(num_halves):
                        if const_expr(is_2half):
                            a, b, c, d = tSR_r[0, j, 0, w], tSR_r[1, j, 0, w], tSR_r[2, j, 0, w], tSR_r[3, j, 0, w]
                            stage_out = (cute.size(sBuf, mode=[2]) // 2) * w + stage_base
                            offset = col_base + col_w_stride * w + col_s
                        else:
                            a, b, c, d = tSR_r[0, j, 0], tSR_r[1, j, 0], tSR_r[2, j, 0], tSR_r[3, j, 0]
                            stage_out = stage_base
                            offset = col_base + col_s
                        q = info >> Int32(DUP_NEXT_SHIFT)
                        while q < Int32(tile_n):
                            a = a + sBuf[q, col_s, stage_out]
                            b = b + sBuf[q, col_s + Int32(1), stage_out]
                            c = c + sBuf[q, col_s + Int32(2), stage_out]
                            d = d + sBuf[q, col_s + Int32(3), stage_out]
                            q = sEpiDupInfo[q] >> Int32(DUP_NEXT_SHIFT)
                        red_add_f32x4(elem_pointer(md_cur, (gmem_n_idx, offset)), a, b, c, d)
        else:
            _scatter_fp32x4_nodup(md_cur, tSR_r, tCoord, rIdx, seqlen_k, col_base, col_w_stride)
    else:
        _scatter_fp32x4_nodup(md_cur, tSR_r, tCoord, rIdx, seqlen_k, col_base, col_w_stride)


def _make_cpasync_row_copy(dtype: type[cutlass.Numeric], num_threads: int) -> tuple[int, int, cute.TiledCopy]:
    """Build a 128-bit ``cp.async.cg`` row-major tiled copy (8 threads per 128-byte chunk)."""
    universal_copy_bits = 128
    async_copy_elems = universal_copy_bits // dtype.width
    gmem_k_block_size = 128 // (dtype.width // 8)
    gmem_threads_per_row = gmem_k_block_size // async_copy_elems
    atom_async_copy = cute.make_copy_atom(
        cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL),
        dtype,
        num_bits_per_copy=universal_copy_bits,
    )
    thr_layout = cute.make_ordered_layout((num_threads // gmem_threads_per_row, gmem_threads_per_row), order=(1, 0))
    val_layout = cute.make_layout((1, async_copy_elems))
    return async_copy_elems, gmem_threads_per_row, cute.make_tiled_copy_tv(atom_async_copy, thr_layout, val_layout)


@cute.jit
def _copy_gathered_row(
    gmem_tiled_copy: cute.TiledCopy,
    elem_type: type[cutlass.Numeric],
    tXsX: cute.Tensor,
    tXcX: cute.Tensor,
    m: cutlass.Constexpr[int],
    x_ptr_i64: Int64,
    row_valid: Int32,
    head_dim: cutlass.Constexpr[int],
    async_copy_elems: cutlass.Constexpr[int],
) -> None:
    """Issue predicated 128-bit ``cp.async`` copies for one gathered row across all K chunks."""
    should_load = cute.make_fragment_like(tXsX[(0, None), m, 0], Boolean)
    should_load.fill(Boolean(row_valid != Int32(0)))
    x_gmem_ptr = cute.make_ptr(elem_type, x_ptr_i64, cute.AddressSpace.gmem, assumed_align=16)
    mX_cur = cute.make_tensor(x_gmem_ptr, cute.make_layout((head_dim,)))
    mX_cur_copy = cute.tiled_divide(mX_cur, (async_copy_elems,))
    for k in cutlass.range_constexpr(cute.size(tXsX, mode=[2])):
        ki = tXcX[0, 0, k][1] // async_copy_elems
        tXsX_k = tXsX[None, m, k]
        mX_cur_copy_ki = cute.make_tensor(mX_cur_copy[None, ki].iterator, tXsX_k.layout)
        cute.copy(gmem_tiled_copy, mX_cur_copy_ki, tXsX_k, pred=should_load)


@dataclass
class CpAsyncGather2Cta:
    """2-CTA cp.async.cg gather producer for ``SparseMlaBwdMainKernel``.

    Each CTA of the 2-CTA pair loads its 64-key half of a 128-key cluster group (``V`` split into
    two 256-dim halves and optional 64-dim ``K_rope``) using 128 threads, 8 threads per 128-B row
    chunk, and computes the 4-word (128-key) validity bitmask in ``sBitmask``.
    """

    mIndexTopk: cute.Tensor
    cta_rank_in_cluster: Int32
    thread_idx: Int32
    seqlen_k_limit: Int32
    tile_n: cutlass.Constexpr[int]
    num_threads: cutlass.Constexpr[int]
    hdim: cutlass.Constexpr[int]
    hdim_v: cutlass.Constexpr[int]
    num_hdimv_splits: cutlass.Constexpr[int]
    cta_group_size: cutlass.Constexpr[int]
    gmem_threads_per_row: cutlass.Constexpr[int]
    topk_indices_per_thread: cutlass.Constexpr[int]
    async_copy_elems: cutlass.Constexpr[int]
    gmem_tiled_copy_KV: cute.TiledCopy
    gmem_thr_copy_KV: cute.TiledCopy
    rTopkHalf: cute.Tensor
    rTopk_NonInterleaved: cute.Tensor
    emit_bitmask: cutlass.Constexpr[bool]

    @staticmethod
    def create(
        mIndexTopk: cute.Tensor,
        cta_rank_in_cluster: Int32,
        thread_idx: Int32,
        seqlen_k_limit: Int32,
        tile_n: cutlass.Constexpr[int],
        hdim: cutlass.Constexpr[int],
        hdim_v: cutlass.Constexpr[int],
        num_hdimv_splits: cutlass.Constexpr[int],
        num_threads: cutlass.Constexpr[int],
        dtype: type[cutlass.Numeric],
        cta_group_size: cutlass.Constexpr[int],
        emit_bitmask: cutlass.Constexpr[bool],
    ) -> CpAsyncGather2Cta:
        """Initialize the 2-CTA cp.async tiled copy and per-thread top-k index registers."""
        async_copy_elems, gmem_threads_per_row, gmem_tiled_copy_KV = _make_cpasync_row_copy(dtype, num_threads)
        gmem_thr_copy_KV = gmem_tiled_copy_KV.get_slice(thread_idx)
        topk_indices_per_thread = tile_n // num_threads
        assert topk_indices_per_thread == 1, f"expected topk_indices_per_thread == 1, got {topk_indices_per_thread}"
        rTopkHalf = cute.make_rmem_tensor((topk_indices_per_thread,), Int32)
        rTopk_NonInterleaved = cute.make_rmem_tensor((topk_indices_per_thread,), Int32)
        return CpAsyncGather2Cta(
            mIndexTopk=mIndexTopk,
            cta_rank_in_cluster=cta_rank_in_cluster,
            thread_idx=thread_idx,
            seqlen_k_limit=seqlen_k_limit,
            tile_n=tile_n,
            num_threads=num_threads,
            hdim=hdim,
            hdim_v=hdim_v,
            num_hdimv_splits=num_hdimv_splits,
            cta_group_size=cta_group_size,
            gmem_threads_per_row=gmem_threads_per_row,
            topk_indices_per_thread=topk_indices_per_thread,
            async_copy_elems=async_copy_elems,
            gmem_tiled_copy_KV=gmem_tiled_copy_KV,
            gmem_thr_copy_KV=gmem_thr_copy_KV,
            rTopkHalf=rTopkHalf,
            rTopk_NonInterleaved=rTopk_NonInterleaved,
            emit_bitmask=emit_bitmask,
        )

    @cute.jit
    def load_index_topk(self, n_block_group: Int32) -> None:
        """Load the interleaved (and optionally non-interleaved) top-k key indices for ``n_block_group``."""
        rows_per_copy = self.num_threads // self.gmem_threads_per_row
        col_thr, row_thr = cute.idx2crd(self.thread_idx, (self.gmem_threads_per_row, rows_per_copy))
        row_base = cute.crd2idx((row_thr, col_thr), (rows_per_copy, self.gmem_threads_per_row))
        for i in cutlass.range_constexpr(self.topk_indices_per_thread):
            row = Int32(i * self.num_threads) + row_base
            self.rTopkHalf[i] = load_index_clamped(
                self.mIndexTopk, n_block_group * self.tile_n + row, self.seqlen_k_limit
            )
            if const_expr(self.emit_bitmask):
                row_ni = i * self.num_threads + self.thread_idx
                self.rTopk_NonInterleaved[i] = load_index_clamped(
                    self.mIndexTopk, n_block_group * self.tile_n + row_ni, self.seqlen_k_limit
                )

    @cute.jit
    def warp_bitmask(self) -> Uint32:
        """Compute this warp's 32-bit validity mask (bit = lane)."""
        topk_idx = self.rTopk_NonInterleaved[0]
        is_valid = (topk_idx >= Int32(0)) & (topk_idx < self.seqlen_k_limit)
        return Uint32(cute.arch.vote_ballot_sync(is_valid))

    @cute.jit
    def load_tile(
        self,
        mX: cute.Tensor,
        sX: cute.Tensor,
        kind: cutlass.Constexpr[str],
        d_offset: int = 0,
    ) -> None:
        """Gather this CTA's half-tile of ``K`` or ``V`` from ``mX`` into ``sX`` at column ``d_offset``."""
        cta_tile_n = self.tile_n // self.cta_group_size
        head_dim = self.hdim if const_expr(kind == "K") else self.hdim_v // self.num_hdimv_splits
        sX_nd = cute.composition(sX, cute.make_ordered_layout((cta_tile_n, head_dim), order=(0, 1)))
        cX = cute.make_identity_tensor((cta_tile_n, head_dim))
        tXsX = self.gmem_thr_copy_KV.partition_D(sX_nd)
        tXcX = self.gmem_thr_copy_KV.partition_S(cX)

        tPrXPtr = cute.make_rmem_tensor((self.topk_indices_per_thread,), Int64)
        tPrRowValid = cute.make_rmem_tensor((self.topk_indices_per_thread,), Int32)
        for i in cutlass.range_constexpr(self.topk_indices_per_thread):
            topk_idx = self.rTopkHalf[i]
            tPrRowValid[i] = Int32(1) if ((topk_idx >= Int32(0)) & (topk_idx < self.seqlen_k_limit)) else Int32(0)
            tPrXPtr[i] = elem_pointer(mX, (topk_idx, d_offset)).toint()

        offset = self.cta_rank_in_cluster * (self.gmem_threads_per_row // self.cta_group_size)
        for m in cutlass.range_constexpr(cute.size(tXsX, mode=[1])):
            src_lane = (m + offset) % self.gmem_threads_per_row
            row_valid = shuffle_sync(
                tPrRowValid[m // self.gmem_threads_per_row],
                src_lane,
                width=self.gmem_threads_per_row,
            )
            x_ptr_i64 = shuffle_sync(
                tPrXPtr[m // self.gmem_threads_per_row],
                src_lane,
                width=self.gmem_threads_per_row,
            )
            _copy_gathered_row(
                self.gmem_tiled_copy_KV,
                mX.element_type,
                tXsX,
                tXcX,
                m,
                x_ptr_i64,
                row_valid,
                head_dim,
                self.async_copy_elems,
            )


@dataclass
class CpAsyncGatherWholeRow:
    """64-key whole-row cp.async.cg gather with 2-block-ahead index prefetch (for ``dQ`` / ``dQv``).

    Works identically for ``H <= 64`` (1-CTA, ``hdim_v=512``) and ``H > 64`` (2-CTA N-cluster,
    each CTA gathering its 256-dim half ``hdim_v=256``).
    """

    mIndexTopk: cute.Tensor
    thread_idx: Int32
    seqlen_k_limit: Int32
    tile_n: cutlass.Constexpr[int]
    num_threads: cutlass.Constexpr[int]
    hdim: cutlass.Constexpr[int]
    hdim_v: cutlass.Constexpr[int]
    gmem_threads_per_row: cutlass.Constexpr[int]
    async_copy_elems: cutlass.Constexpr[int]
    gmem_tiled_copy_KV: cute.TiledCopy
    gmem_thr_copy_KV: cute.TiledCopy
    rTopk: cute.Tensor

    @staticmethod
    def create(
        mIndexTopk: cute.Tensor,
        thread_idx: Int32,
        seqlen_k_limit: Int32,
        tile_n: cutlass.Constexpr[int],
        hdim: cutlass.Constexpr[int],
        hdim_v: cutlass.Constexpr[int],
        num_threads: cutlass.Constexpr[int],
        dtype: type[cutlass.Numeric],
    ) -> CpAsyncGatherWholeRow:
        """Initialize the whole-row cp.async tiled copy and 2-slot top-k prefetch buffer."""
        assert num_threads == 128 and tile_n == 64
        assert hdim % 64 == 0 and hdim_v % 64 == 0
        async_copy_elems, gmem_threads_per_row, gmem_tiled_copy_KV = _make_cpasync_row_copy(dtype, num_threads)
        gmem_thr_copy_KV = gmem_tiled_copy_KV.get_slice(thread_idx)
        rTopk = cute.make_rmem_tensor((2,), Int32)
        return CpAsyncGatherWholeRow(
            mIndexTopk=mIndexTopk,
            thread_idx=thread_idx,
            seqlen_k_limit=seqlen_k_limit,
            tile_n=tile_n,
            num_threads=num_threads,
            hdim=hdim,
            hdim_v=hdim_v,
            gmem_threads_per_row=gmem_threads_per_row,
            async_copy_elems=async_copy_elems,
            gmem_tiled_copy_KV=gmem_tiled_copy_KV,
            gmem_thr_copy_KV=gmem_thr_copy_KV,
            rTopk=rTopk,
        )

    @cute.jit
    def load_index_topk(self, n_block: Int32, buf: cutlass.Constexpr[int]) -> None:
        """Prefetch top-k key indices for ``n_block`` into double-buffer slot ``buf``."""
        rows_per_copy = self.num_threads // self.gmem_threads_per_row
        row_groups = self.tile_n // rows_per_copy
        rg, _, row_in_wave = cute.idx2crd(
            self.thread_idx, (row_groups, self.gmem_threads_per_row // row_groups, rows_per_copy)
        )
        row = cute.crd2idx((row_in_wave, rg), (rows_per_copy, row_groups))
        self.rTopk[buf] = load_index_clamped(self.mIndexTopk, n_block * self.tile_n + row, self.seqlen_k_limit)

    @cute.jit
    def load_tile(
        self,
        mX: cute.Tensor,
        sX: cute.Tensor,
        kind: cutlass.Constexpr[str],
        buf: cutlass.Constexpr[int],
    ) -> None:
        """Gather a 64-key whole-row ``K`` or ``V`` tile from ``mX`` into ``sX`` using prefetch slot ``buf``."""
        head_dim = self.hdim if const_expr(kind == "K") else self.hdim_v
        sX_nd = cute.composition(sX, cute.make_ordered_layout((self.tile_n, head_dim), order=(0, 1)))
        cX = cute.make_identity_tensor((self.tile_n, head_dim))
        tXsX = self.gmem_thr_copy_KV.partition_D(sX_nd)
        tXcX = self.gmem_thr_copy_KV.partition_S(cX)

        tPrXPtr = cute.make_rmem_tensor((1,), Int64)
        tPrRowValid = cute.make_rmem_tensor((1,), Int32)
        topk_idx = self.rTopk[buf]
        tPrXPtr[0] = elem_pointer(mX, (topk_idx, 0)).toint()
        tPrRowValid[0] = Int32(1) if ((topk_idx >= Int32(0)) & (topk_idx < self.seqlen_k_limit)) else Int32(0)

        for m in cutlass.range_constexpr(cute.size(tXsX, mode=[1])):
            row_valid = shuffle_sync(tPrRowValid[0], m, width=self.gmem_threads_per_row)
            x_ptr_i64 = shuffle_sync(tPrXPtr[0], m, width=self.gmem_threads_per_row)
            _copy_gathered_row(
                self.gmem_tiled_copy_KV,
                mX.element_type,
                tXsX,
                tXcX,
                m,
                x_ptr_i64,
                row_valid,
                head_dim,
                self.async_copy_elems,
            )


@cute.jit
def live_groups(ids: cute.Tensor, trim: cutlass.Constexpr[bool]):
    """Trim only proven all-negative suffix groups, keeping at least one for dQ zero initialization.

    All participating warps read the same immutable row, so each producer, relay, and consumer
    agrees on the exact number of epochs. Interior holes and nonnegative masked keys still use
    the usual masking path. dS beyond this prefix is dead in all three kernels.
    """
    top_k = ids.shape[0]
    groups = (top_k + Int32(127)) // Int32(128)
    if const_expr(trim):
        scanning = Boolean(True)
        while (groups > 1) & scanning:
            base = (groups - Int32(1)) * Int32(128) + cute.arch.lane_idx() * Int32(4)
            active = Boolean(False)
            for j in cutlass.range_constexpr(4):
                slot = base + Int32(j)
                if slot < top_k:
                    raw = ids[slot]
                    if const_expr(ids.element_type is Int64):
                        active = active | (raw >= Int64(0))
                    else:
                        active = active | (raw >= Int32(0))
            scanning = cute.arch.vote_ballot_sync(active) == 0
            groups = groups - 1 if scanning else groups
    return groups
