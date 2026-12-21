"""Native warpdrive batch-invariant sparse attention shared by ``gather_attn`` and ``paged_sparse_decode``.

Subclasses :class:`attn_gym.sparse._warpdrive_fwd.SwapABSparseFwdBase` to run one fixed unsplit
9-warp swap-AB ``tcgen05`` forward schedule (``TILE_M = 128`` compacted keys on M,
``N = min(64, max(16, next_pow2(group)))`` query heads on N, ``num_splits = 1``) over each row's
compacted sparse selections followed by its causal local window, including tiles that straddle
the sparse/window boundary. Because tile shape and reduction order depend only on
``(group, head_dim, head_dim_v, rope_dim)``, output and LSE bits are invariant to batch size,
sequence order, varlen packing, ``-1`` selection padding, and whether keys live in contiguous
``gather_attn`` pools or paged ``paged_sparse_decode`` caches.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass

import cutlass
import torch
import triton
import triton.language as tl
from cuda.bindings import driver as cuda
from cutlass import Float32, Int32, Int64, cute

from attn_gym._backends.cute.utils import cute_dtype
from attn_gym._backends.device import initialized_cuda_device
from attn_gym._backends.triton.utils import _document_ids
from attn_gym.sparse._warpdrive_common import ensure_16b_aligned
from attn_gym.sparse._warpdrive_fwd import (
    GATHER_WARPS,
    OFFSET_BUFFERS,
    OFFSET_BUFFERS_SHARED,
    SwapABSparseFwdBase,
    can_share_kv,
    compact_fake,
    is_prefix_alias,
    strided_fake,
)
from attn_gym.sparse._warpdrive_routing import (
    INT32_LIMIT,
    TILE_K,
    TILE_M,
)
from attn_gym.sparse._warpdrive_routing import (
    bi_unsupported_reason as unsupported_reason,
)
from attn_gym.warpdrive import Local, Producer, WorkCursor, role
from attn_gym.warpdrive.cache import compile_tvm_ffi, get_compile_target, jit_cache
from attn_gym.warpdrive.cache.target import compile_target_scope, detect_compile_target
from attn_gym.warpdrive.compat import FastDivmodDivisor
from attn_gym.warpdrive.primitives.gather_copy import cp_async_16b


def _blocks(count: Int64) -> Int32:
    """Ceiling division of ``count`` by ``TILE_M``."""
    return Int32(
        (count >> Int64(TILE_M.bit_length() - 1))
        + cutlass.select_((count & Int64(TILE_M - 1)) != 0, Int64(1), Int64(0))
    )


@cute.jit
def _token_byte_addr(tensor: cute.Tensor, page: Int64, slot: Int64, kv_head: Int64) -> Int64:
    """Return the 64-bit GMEM byte address of ``tensor[page, slot, kv_head, 0]`` for a 2-byte element."""
    return Int64(tensor.iterator.toint()) + Int64(tensor.layout((page, slot, kv_head, 0))) * 2


@dataclass(frozen=True)
class BatchInvariantParams:
    """Device tensors, SMEM rings, page divisors, and softmax scale passed to warpdrive roles."""

    mma_qk: cute.TiledMma
    mma_pv: cute.TiledMma
    query: cute.Tensor  # (R, H, D)
    query_rope: cute.Tensor | None  # (R, H, Dr)
    key: cute.Tensor  # (pages, page_size, KV, D)
    value: cute.Tensor | None  # (pages, page_size, KV, Dv), None when share_kv=True
    key_rope: cute.Tensor | None  # (pages, page_size, KV, Dr)
    wkey: cute.Tensor  # (wpages, wpage_size, KV, D)
    wvalue: cute.Tensor | None  # (wpages, wpage_size, KV, Dv), None when share_kv=True
    wkey_rope: cute.Tensor | None  # (wpages, wpage_size, KV, Dr)
    table: cute.Tensor | None  # (B, max_pages) int32
    wtable: cute.Tensor | None  # (B, max_wpages) int32
    rows_idx: cute.Tensor  # (R, width) int32/int64
    counts: cute.Tensor  # (R,) int32
    meta: cute.Tensor  # (R, 3) int64: (sequence, window_start, window_end)
    sink: cute.Tensor | None  # (H,) f32/bf16
    out: cute.Tensor  # (R, H, Dv) bf16
    lse: cute.Tensor | None  # (R, H) f32
    bwd_max: cute.Tensor | None  # (R, H) f32 unscaled max for general bwd
    bwd_inv_sum: cute.Tensor | None  # (R, H) f32 centered inv-sum for general bwd
    sQ: cute.Tensor
    sK: cute.Tensor
    sV: cute.Tensor
    sR: cute.Tensor | None
    sP: cute.Tensor
    sValid: cute.Tensor
    sKAddr: cute.Tensor
    sVAddr: cute.Tensor | None
    sRAddr: cute.Tensor | None
    sBlockMax: cute.Tensor
    sRowSum: cute.Tensor
    sMax: cute.Tensor
    sMaxSafe: cute.Tensor
    sAlpha: cute.Tensor
    page_div: FastDivmodDivisor
    wpage_div: FastDivmodDivisor
    scale: Float32


@dataclass(frozen=True)
class RowWork:
    """Per-CTA work item decoded from ``(row, kv_head_block)`` and ``meta``."""

    row: Int32
    seq: Int64
    kv_head: Int32
    head0: Int32
    heads: Int32
    count: Int64
    win_start: Int64
    total: Int64
    n_blocks: Int32


class WarpdriveBatchInvariantAttnKernel(SwapABSparseFwdBase):
    """Fixed-schedule single-CTA Swap-AB ``tcgen05`` sparse attention shared across gather and paged decode.

    Partitioning:
        One CTA handles one ``(row, kv_head, head_block)`` tile via a 3D ``OneShot`` grid with
        ``TILE_M = 128`` compacted keys on MMA M and ``N = min(64, max(16, next_pow2(group)))``
        query heads on MMA N.

    Batch invariance:
        Uses an unsplit schedule (``num_splits = 1``) with fixed ``(TILE_M, N)`` tile shapes and
        fixed-order ``TILE_K`` reduction over compacted sparse entries followed by the causal
        window, so output and LSE bits are invariant to batching, ordering, varlen packing, and
        ``-1`` selection padding.

    Addressing modes:
        In ``paged=True`` mode, logical entries map through ``table``/``wtable`` via
        ``FastDivmodDivisor``; in ``paged=False`` (gather) mode, ``(seq, entry)`` indexes
        contiguous pools directly. Tiles may straddle the sparse/window boundary.
    """

    def __init__(
        self,
        group: int,
        head_dim: int,
        head_dim_v: int,
        rope_dim: int,
        paged: bool,
        idx_bits: int,
        sink_dtype: str | None,
        return_lse: bool,
        share_kv: bool = False,
        store_bwd_stats: bool = False,
    ):
        if share_kv and head_dim_v > head_dim:
            raise ValueError(f"share_kv=True requires head_dim_v <= head_dim, got {head_dim_v} > {head_dim}")
        self.head_dim = head_dim
        self.rope_dim = rope_dim
        self.total_k_dim = head_dim + rope_dim
        self.paged = paged
        self.idx_bits = idx_bits
        self.k_tiles_lat = head_dim // TILE_K
        self.k_tiles_rope = rope_dim // TILE_K
        norm_sink_dtype = None if sink_dtype is None else cute_dtype(sink_dtype).name
        addr_arrays = (2 if rope_dim > 0 else 1) if share_kv else (3 if rope_dim > 0 else 2)
        self.init_swapab_9warp(
            group,
            self.total_k_dim,
            head_dim_v,
            addr_arrays=addr_arrays,
            share_kv=share_kv,
            split=False,
            sink_dtype=norm_sink_dtype,
            return_lse=return_lse,
            store_bwd_stats=store_bwd_stats,
        )

    def get_name(self) -> str:
        """Return a unique kernel name encoding schedule shape, mode, and optional features."""
        s0, s1 = self.kv_stages
        mode = "paged" if self.paged else "gather"
        flags = "".join(
            f"_{name}"
            for name, on in (
                ("shkv", self.share_kv),
                ("ovpr", self.overlap_p_rope),
                ("lse", self.return_lse),
                ("bstats", self.store_bwd_stats),
            )
            if on
        )
        sink = f"_sink{self.sink_dtype}" if self.sink_dtype else ""
        stage_tag = f"kv{s0}r{s1}p{self.p_stages}" if self.share_kv else f"k{s0}v{s1}"
        return (
            f"warpdrive_bi_{mode}_g{self.group}_hq{self.n}_d{self.head_dim}_dv{self.head_dim_v}"
            f"_r{self.rope_dim}_i{self.idx_bits}_{stage_tag}{flags}{sink}{self.trace_key()}"
        )

    @cute.jit
    def row_work(self, params: BatchInvariantParams, item, _lane: Int32) -> RowWork:
        """Decode one CTA's ``(row, head_block)`` slice, sparse count, window bounds, and block count."""
        row, y, _ = item
        row64 = Int64(row)
        kv_head = y // self.head_blocks
        head_block = y - kv_head * self.head_blocks
        count = Int64(params.counts[row64])
        seq = params.meta[row64, 0]
        win_start = params.meta[row64, 1]
        win_end = params.meta[row64, 2]
        num_win = cutlass.max(win_end - win_start, Int64(0))
        total = count + num_win
        head0 = head_block * self.n
        return RowWork(
            row=row,
            seq=seq,
            kv_head=kv_head,
            head0=kv_head * self.group + head0,
            heads=cutlass.min(self.group - head0, self.n),
            count=count,
            win_start=win_start,
            total=total,
            n_blocks=_blocks(total),
        )

    @cute.jit
    def resolve_entry(self, params: BatchInvariantParams, w: RowWork, block: Int32, t: Int32):
        """Return exact 64-bit byte addresses ``(k_addr, v_addr, r_addr)``, or 0 when invalid."""
        k_addr = Int64(0)
        v_addr = Int64(0)
        r_addr = Int64(0)
        col = Int64(block) * Int64(TILE_M) + Int64(t)
        kv_head = Int64(w.kv_head)
        if col < w.total:
            if col < w.count:
                entry = Int64(params.rows_idx[Int64(w.row), col])
                if cutlass.const_expr(self.paged):
                    page_idx, page_slot = divmod(Int32(entry), params.page_div)
                    page = Int64(params.table[w.seq, Int64(page_idx)])
                    slot = Int64(page_slot)
                else:
                    page = w.seq
                    slot = entry
                k_addr = _token_byte_addr(params.key, page, slot, kv_head)
                if cutlass.const_expr(not self.share_kv):
                    v_addr = _token_byte_addr(params.value, page, slot, kv_head)
                if cutlass.const_expr(self.rope_dim > 0):
                    r_addr = _token_byte_addr(params.key_rope, page, slot, kv_head)
            else:
                entry = w.win_start + (col - w.count)
                if cutlass.const_expr(self.paged):
                    wpage_idx, wpage_slot = divmod(Int32(entry), params.wpage_div)
                    wpage = Int64(params.wtable[w.seq, Int64(wpage_idx)])
                    wslot = Int64(wpage_slot)
                else:
                    wpage = w.seq
                    wslot = entry
                k_addr = _token_byte_addr(params.wkey, wpage, wslot, kv_head)
                if cutlass.const_expr(not self.share_kv):
                    v_addr = _token_byte_addr(params.wvalue, wpage, wslot, kv_head)
                if cutlass.const_expr(self.rope_dim > 0):
                    r_addr = _token_byte_addr(params.wkey_rope, wpage, wslot, kv_head)
        return k_addr, v_addr, r_addr

    @role(warps=GATHER_WARPS)
    @cute.jit
    def gather(
        self,
        params: BatchInvariantParams,
        *,
        q: Producer,
        k: Producer,
        v: Producer,
        mask: Producer,
        work: WorkCursor,
        me: Local,
    ):
        """Load Q once, then stream ``K``/``V`` (or shared-KV + optional RoPE) cp.async gathers.

        Stages resolved 64-bit token byte addresses in ``sKAddr``/``sVAddr``/``sRAddr`` and publishes
        per-entry validity to the softmax warps via ``mask``.
        """
        t = me.tid
        sub_row = t >> 3
        chunk = t & 7
        swz = (chunk ^ (sub_row & 7)) << 4
        slab_bytes = TILE_M * TILE_K * 2  # 16 KiB
        sK_base = params.sK.iterator.toint()
        sQ_base = params.sQ.iterator.toint()
        dummy_gmem = Int64(params.key.iterator.toint())

        if cutlass.const_expr(self.share_kv):
            kv_stage_bytes = TILE_M * TILE_M * 2  # 32 KiB
            sR_base = params.sR.iterator.toint() if cutlass.const_expr(self.r_tiles > 0) else Int32(0)
            while work.valid:
                w = self.row_work(params, work.item, me.lane)
                if w.n_blocks > 0:
                    qh = q.acquire()
                    self.load_q_slab(params.query, w, t, sQ_base, dim_width=self.head_dim)
                    if cutlass.const_expr(self.rope_dim > 0):
                        self.load_q_slab(
                            params.query_rope,
                            w,
                            t,
                            sQ_base,
                            dim_width=self.rope_dim,
                            k_tiles_offset=self.k_tiles_lat,
                        )
                    self.publish(qh)
                    k_addr, _, r_addr = self.resolve_entry(params, w, Int32(0), t)
                    for s in cutlass.range(w.n_blocks, unroll=1):
                        buf = s % OFFSET_BUFFERS_SHARED
                        with mask.produce() as mh:
                            params.sValid[t, mh.index] = cutlass.select_(k_addr != 0, Int32(1), Int32(0))
                        params.sKAddr[t, buf] = k_addr
                        if cutlass.const_expr(self.rope_dim > 0):
                            params.sRAddr[t, buf] = r_addr
                        self.gather_sync.sync()
                        # Hoist this thread's 8 row addresses once per block; issue 256 B contiguous per token (c2 inner).
                        row_addrs = cute.make_rmem_tensor((8,), Int64)
                        for r_idx in cutlass.range_constexpr(8):
                            row_addrs[r_idx] = params.sKAddr[sub_row + 16 * r_idx, buf]
                        for dt in cutlass.range_constexpr(self.d_tiles):
                            kh = k.acquire()
                            stage = sK_base + kh.index * kv_stage_bytes
                            for r_idx in cutlass.range_constexpr(8):
                                row_addr = row_addrs[r_idx]
                                valid = row_addr != 0
                                base_addr = row_addr + Int64(chunk * 16)
                                row_dst = (sub_row + 16 * r_idx) * 128 + swz
                                for c2 in cutlass.range_constexpr(2):
                                    kt = dt * 2 + c2
                                    dst = stage + c2 * slab_bytes + row_dst
                                    if cutlass.const_expr(kt < self.v_tiles):
                                        src = cutlass.select_(valid, base_addr + Int64(kt * TILE_K * 2), dummy_gmem)
                                        cp_async_16b(dst, src, valid)
                                    else:
                                        cp_async_16b(dst, dummy_gmem, False)
                            kh.access("K", write=True)
                            self.publish(kh)
                        if cutlass.const_expr(self.r_tiles > 0):
                            for rt in cutlass.range_constexpr(self.r_tiles):
                                rh = v.acquire()
                                stage = sR_base + rh.index * slab_bytes
                                kt = self.v_tiles + rt
                                is_lat = cutlass.const_expr(kt < self.k_tiles_lat)
                                col_bytes = Int64(((kt if is_lat else kt - self.k_tiles_lat) * TILE_K + chunk * 8) * 2)
                                addr_buf = params.sKAddr if is_lat else params.sRAddr
                                for r_idx in cutlass.range_constexpr(8):
                                    row_addr = addr_buf[sub_row + 16 * r_idx, buf]
                                    valid = row_addr != 0
                                    src = cutlass.select_(valid, row_addr + col_bytes, dummy_gmem)
                                    dst = stage + (sub_row + 16 * r_idx) * 128 + swz
                                    cp_async_16b(dst, src, valid)
                                rh.access("R", write=True)
                                self.publish(rh)
                        if s + 1 < w.n_blocks:
                            k_addr, _, r_addr = self.resolve_entry(params, w, s + 1, t)
                work.advance()
        else:
            sV_base = params.sV.iterator.toint()
            while work.valid:
                w = self.row_work(params, work.item, me.lane)
                if w.n_blocks > 0:
                    qh = q.acquire()
                    self.load_q_slab(params.query, w, t, sQ_base, dim_width=self.head_dim)
                    if cutlass.const_expr(self.rope_dim > 0):
                        self.load_q_slab(
                            params.query_rope,
                            w,
                            t,
                            sQ_base,
                            dim_width=self.rope_dim,
                            k_tiles_offset=self.k_tiles_lat,
                        )
                    self.publish(qh)
                    k_addr, v_addr, r_addr = self.resolve_entry(params, w, Int32(0), t)
                    for s in cutlass.range(w.n_blocks + 1, unroll=1):
                        if s < w.n_blocks:
                            buf = s % OFFSET_BUFFERS
                            with mask.produce() as mh:
                                params.sValid[t, mh.index] = cutlass.select_(k_addr != 0, Int32(1), Int32(0))
                            params.sKAddr[t, buf] = k_addr
                            params.sVAddr[t, buf] = v_addr
                            if cutlass.const_expr(self.rope_dim > 0):
                                params.sRAddr[t, buf] = r_addr
                            self.gather_sync.sync()
                            for kt in cutlass.range_constexpr(self.k_tiles_lat):
                                kh = k.acquire()
                                stage = sK_base + kh.index * slab_bytes
                                col_bytes = Int64((kt * TILE_K + chunk * 8) * 2)
                                for r in cutlass.range_constexpr(8):
                                    row_addr = params.sKAddr[sub_row + 16 * r, buf]
                                    valid = row_addr != 0
                                    src = cutlass.select_(valid, row_addr + col_bytes, dummy_gmem)
                                    dst = stage + (sub_row + 16 * r) * 128 + swz
                                    cp_async_16b(dst, src, valid)
                                self.publish(kh)
                            if cutlass.const_expr(self.rope_dim > 0):
                                for rt in cutlass.range_constexpr(self.k_tiles_rope):
                                    kh = k.acquire()
                                    stage = sK_base + kh.index * slab_bytes
                                    col_bytes = Int64((rt * TILE_K + chunk * 8) * 2)
                                    for r in cutlass.range_constexpr(8):
                                        row_addr = params.sRAddr[sub_row + 16 * r, buf]
                                        valid = row_addr != 0
                                        src = cutlass.select_(valid, row_addr + col_bytes, dummy_gmem)
                                        dst = stage + (sub_row + 16 * r) * 128 + swz
                                        cp_async_16b(dst, src, valid)
                                    self.publish(kh)
                        if s >= 1:
                            buf = (s - 1) % OFFSET_BUFFERS
                            for dt in cutlass.range_constexpr(self.d_tiles):
                                for half in cutlass.range_constexpr(TILE_M // TILE_K):
                                    vh = v.acquire()
                                    stage = sV_base + vh.index * slab_bytes
                                    for rr in cutlass.range_constexpr(4):
                                        token = sub_row + 16 * rr
                                        row_addr = params.sVAddr[half * TILE_K + token, buf]
                                        valid = row_addr != 0
                                        for c2 in cutlass.range_constexpr(2):
                                            dst = stage + c2 * (TILE_K * 128) + token * 128 + swz
                                            if cutlass.const_expr(dt * TILE_M + c2 * TILE_K < self.head_dim_v):
                                                dim_bytes = Int64((dt * TILE_M + c2 * TILE_K + chunk * 8) * 2)
                                                src = cutlass.select_(valid, row_addr + dim_bytes, dummy_gmem)
                                                cp_async_16b(dst, src, valid)
                                            else:
                                                cp_async_16b(dst, dummy_gmem, False)
                                    self.publish(vh)
                        if s + 1 < w.n_blocks:
                            k_addr, v_addr, r_addr = self.resolve_entry(params, w, s + 1, t)
                work.advance()
        return q, k, v, mask, work

    @cute.kernel
    def kernel(
        self,
        mma_qk: cute.TiledMma,
        mma_pv: cute.TiledMma,
        query: cute.Tensor,
        query_rope: cute.Tensor | None,
        key: cute.Tensor,
        value: cute.Tensor | None,
        key_rope: cute.Tensor | None,
        wkey: cute.Tensor,
        wvalue: cute.Tensor | None,
        wkey_rope: cute.Tensor | None,
        table: cute.Tensor | None,
        wtable: cute.Tensor | None,
        rows_idx: cute.Tensor,
        counts: cute.Tensor,
        meta: cute.Tensor,
        sink: cute.Tensor | None,
        out: cute.Tensor,
        lse: cute.Tensor | None,
        bwd_max: cute.Tensor | None,
        bwd_inv_sum: cute.Tensor | None,
        sQ_layout: cute.ComposedLayout,
        sK_layout: cute.ComposedLayout,
        sV_layout: cute.ComposedLayout,
        sR_layout: cute.ComposedLayout | None,
        sP_layout: cute.ComposedLayout,
        page_div: FastDivmodDivisor,
        wpage_div: FastDivmodDivisor,
        scale: Float32,
        bound,
    ):
        """Allocate shared SMEM rings and address staging buffers, then dispatch the 9-warp roles."""
        smem, shared = self.begin_swapab_smem(bound, sQ_layout, sK_layout, sV_layout, sR_layout, sP_layout)
        addr_bufs = OFFSET_BUFFERS_SHARED if self.share_kv else OFFSET_BUFFERS
        addr_layout = cute.make_layout((TILE_M, addr_bufs))
        sVAddr = None if cutlass.const_expr(self.share_kv) else smem.allocate_tensor(Int64, addr_layout, 16)
        sRAddr = smem.allocate_tensor(Int64, addr_layout, 16) if cutlass.const_expr(self.rope_dim > 0) else None
        params = BatchInvariantParams(
            mma_qk=mma_qk,
            mma_pv=mma_pv,
            query=query,
            query_rope=query_rope,
            key=key,
            value=value,
            key_rope=key_rope,
            wkey=wkey,
            wvalue=wvalue,
            wkey_rope=wkey_rope,
            table=table,
            wtable=wtable,
            rows_idx=rows_idx,
            counts=counts,
            meta=meta,
            sink=sink,
            out=out,
            lse=lse,
            bwd_max=bwd_max,
            bwd_inv_sum=bwd_inv_sum,
            sKAddr=smem.allocate_tensor(Int64, addr_layout, 16),
            sVAddr=sVAddr,
            sRAddr=sRAddr,
            page_div=page_div,
            wpage_div=wpage_div,
            scale=scale,
            **shared,
        )
        self.run_roles(params)

    @cute.jit
    def __call__(
        self,
        query: cute.Tensor,
        query_rope: cute.Tensor | None,
        key: cute.Tensor,
        value: cute.Tensor | None,
        key_rope: cute.Tensor | None,
        wkey: cute.Tensor,
        wvalue: cute.Tensor | None,
        wkey_rope: cute.Tensor | None,
        table: cute.Tensor | None,
        wtable: cute.Tensor | None,
        rows_idx: cute.Tensor,
        counts: cute.Tensor,
        meta: cute.Tensor,
        sink: cute.Tensor | None,
        out: cute.Tensor,
        lse: cute.Tensor | None,
        bwd_max: cute.Tensor | None,
        bwd_inv_sum: cute.Tensor | None,
        scale: Float32,
        stream: cuda.CUstream,
    ):
        """Build MMA/SMEM layouts and page divisors, bind the 3D one-shot grid, and launch ``kernel``."""
        mma_qk, mma_pv, sQ_layout, sK_layout, sV_layout, sR_layout, sP_layout = self.make_mmas_and_layouts()
        page_div = FastDivmodDivisor(key.shape[1] if cutlass.const_expr(self.paged) else Int32(1))
        wpage_div = FastDivmodDivisor(wkey.shape[1] if cutlass.const_expr(self.paged) else Int32(1))
        bound = self.work.bind((query.shape[0], key.shape[2] * self.head_blocks, 1))
        self.kernel.set_name_prefix(self.get_name())
        self.kernel(
            mma_qk,
            mma_pv,
            query,
            query_rope,
            key,
            value,
            key_rope,
            wkey,
            wvalue,
            wkey_rope,
            table,
            wtable,
            rows_idx,
            counts,
            meta,
            sink,
            out,
            lse,
            bwd_max,
            bwd_inv_sum,
            sQ_layout,
            sK_layout,
            sV_layout,
            sR_layout,
            sP_layout,
            page_div,
            wpage_div,
            scale,
            bound,
        ).launch(
            **self.launch_config(bound, min_blocks_per_mp=1 if self.resident_ctas == 1 else None),
            stream=stream,
        )


@jit_cache
def compile_batch_invariant_attn(op: WarpdriveBatchInvariantAttnKernel):
    """Compile with symbolic rows, heads, pages, page sizes, widths, and strides."""
    bf16, i32, i64 = cutlass.BFloat16, Int32, Int64
    rows, heads, kv_heads, seqs, width = (cute.sym_int() for _ in range(5))
    pages, page_size = cute.sym_int64(), cute.sym_int()
    wpages, wpage_size = cute.sym_int64(), cute.sym_int()
    d, dv, dr = op.head_dim, op.head_dim_v, op.rope_dim
    idx_ty = i32 if op.idx_bits == 32 else i64

    def cache(p, ps, dim):
        return strided_fake(bf16, (p, ps, kv_heads, dim), divisibility=8)

    table = strided_fake(i32, (seqs, cute.sym_int()), contiguous=False) if op.paged else None
    wtable = strided_fake(i32, (seqs, cute.sym_int()), contiguous=False) if op.paged else None
    sink = strided_fake(cute_dtype(op.sink_dtype).cute_type, (heads,), contiguous=False) if op.sink_dtype else None
    return compile_tvm_ffi(
        op,
        strided_fake(bf16, (rows, heads, d), divisibility=8),
        strided_fake(bf16, (rows, heads, dr), divisibility=8) if dr > 0 else None,
        cache(pages, page_size, d),
        None if op.share_kv else cache(pages, page_size, dv),
        cache(pages, page_size, dr) if dr > 0 else None,
        cache(wpages, wpage_size, d),
        None if op.share_kv else cache(wpages, wpage_size, dv),
        cache(wpages, wpage_size, dr) if dr > 0 else None,
        table,
        wtable,
        strided_fake(idx_ty, (rows, width), contiguous=False),
        strided_fake(i32, (rows,), contiguous=False),
        compact_fake(i64, (rows, 3)),
        sink,
        compact_fake(bf16, (rows, heads, dv)),
        compact_fake(Float32, (rows, heads)) if op.return_lse else None,
        compact_fake(Float32, (rows, heads)) if op.store_bwd_stats else None,
        compact_fake(Float32, (rows, heads)) if op.store_bwd_stats else None,
        Float32(1.0),
        opt_level=2,
        gpu_arch=get_compile_target().gpu_arch,
    )


@triton.jit(do_not_specialize=["T", "N", "WINDOW"])
def _gather_meta_kernel(CuQ, Meta, T, N, WINDOW, HAS_CU: tl.constexpr):
    """Populate ``Meta[row] = (batch, window_start, window_end)`` for ``gather_attn`` rows."""
    row = tl.program_id(0).to(tl.int64)
    batch = row // T
    query = row - batch * T
    first = tl.full((), 0, tl.int64)
    if HAS_CU:
        doc = _document_ids(CuQ, query, N, True)
        first = tl.load(CuQ + doc, doc < N, 0).to(tl.int64)
    window_start = tl.maximum(first, query + 1 - WINDOW)
    window_end = tl.where(WINDOW > 0, query + 1, window_start)
    if HAS_CU:
        n64 = tl.full((), N, tl.int64)
        limit = tl.load(CuQ + n64).to(tl.int64)
        window_end = tl.where(query < limit, window_end, window_start)
    tl.store(Meta + row * 3, batch)
    tl.store(Meta + row * 3 + 1, window_start)
    tl.store(Meta + row * 3 + 2, window_end)


def _launch_warpdrive(
    query: torch.Tensor,
    query_rope: torch.Tensor | None,
    key: torch.Tensor,
    value: torch.Tensor,
    key_rope: torch.Tensor | None,
    wkey: torch.Tensor,
    wvalue: torch.Tensor,
    wkey_rope: torch.Tensor | None,
    rows_idx: torch.Tensor,
    counts: torch.Tensor,
    meta: torch.Tensor,
    sink: torch.Tensor | None,
    *,
    table: torch.Tensor | None,
    wtable: torch.Tensor | None,
    scale: float,
    return_lse: bool,
    return_bwd_stats: bool = False,
    checked: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Allocate outputs, align 16B-unaligned inputs once per alias, and invoke the compiled kernel."""
    rows, heads, head_dim = query.shape
    head_dim_v = value.shape[-1]
    kv_heads = key.shape[2]
    rope_dim = 0 if query_rope is None else query_rope.shape[-1]
    out = query.new_empty(rows, heads, head_dim_v)
    lse = torch.empty(rows, heads, dtype=torch.float32, device=query.device) if return_lse else None
    bwd_max = torch.empty(rows, heads, dtype=torch.float32, device=query.device) if return_bwd_stats else None
    bwd_inv_sum = torch.empty(rows, heads, dtype=torch.float32, device=query.device) if return_bwd_stats else None
    if rows == 0:
        return out, lse, bwd_max, bwd_inv_sum
    group = heads // kv_heads
    paged = table is not None
    idx_bits = 32 if rows_idx.dtype == torch.int32 else 64
    sink_dtype = None if sink is None else cute_dtype(sink.dtype).name
    share_kv = (
        is_prefix_alias(key, value)
        and is_prefix_alias(wkey, wvalue)
        and can_share_kv(group, head_dim + rope_dim, head_dim_v, addr_arrays=2 if rope_dim > 0 else 1)
    )
    build_kwargs = {"checked": checked}
    if return_bwd_stats:
        build_kwargs["store_bwd_stats"] = True
    op = WarpdriveBatchInvariantAttnKernel.get_or_build(
        group, head_dim, head_dim_v, rope_dim, paged, idx_bits, sink_dtype, return_lse, share_kv, **build_kwargs
    )
    with compile_target_scope(detect_compile_target(query.device.index)):
        fn = compile_batch_invariant_attn(op)
    aligned_cache: dict[tuple[int, tuple[int, ...], tuple[int, ...], torch.dtype], torch.Tensor] = {}

    def _align_once(t: torch.Tensor | None) -> torch.Tensor | None:
        if t is None:
            return None
        key_id = (t.data_ptr(), tuple(t.shape), tuple(t.stride()), t.dtype)
        if (cached := aligned_cache.get(key_id)) is not None:
            return cached
        aligned = ensure_16b_aligned(t)
        aligned_cache[key_id] = aligned
        return aligned

    with initialized_cuda_device(query):
        fn(
            _align_once(query),
            _align_once(query_rope),
            _align_once(key),
            None if share_kv else _align_once(value),
            _align_once(key_rope),
            _align_once(wkey),
            None if share_kv else _align_once(wvalue),
            _align_once(wkey_rope),
            table,
            wtable,
            rows_idx,
            counts,
            meta,
            None if sink is None else sink.detach(),
            out,
            lse,
            bwd_max,
            bwd_inv_sum,
            float(scale),
        )
    return out, lse, bwd_max, bwd_inv_sum


def gather_forward(
    query: torch.Tensor,
    sparse_kv: torch.Tensor,
    local_kv: torch.Tensor | None,
    indices: torch.Tensor,
    sink: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_k: torch.Tensor | None,
    window: int,
    scale: float,
    *,
    kv_heads: int,
    sparse_v: torch.Tensor | None = None,
    local_v: torch.Tensor | None = None,
    query_rope: torch.Tensor | None = None,
    sparse_rope: torch.Tensor | None = None,
    local_rope: torch.Tensor | None = None,
    return_bwd_stats: bool = False,
    checked: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Native warpdrive batch-invariant forward for ``gather_attn``."""
    # Host-only prep kernel: keep Triton gather modules out of the CuTe compile-key closure.
    resolve_selected_rows = importlib.import_module(
        ".gather_attn.impl.triton.primitives", __package__
    ).resolve_selected_rows

    if query_rope is not None and query_rope.shape[-1] == 0:
        query_rope = sparse_rope = local_rope = None
    batch, heads, tokens, head_dim = query.shape
    val_pool = sparse_kv if sparse_v is None else sparse_v
    head_dim_v = val_pool.shape[-1]
    rope_dim = 0 if query_rope is None else query_rope.shape[-1]
    if (reason := unsupported_reason(query, head_dim, head_dim_v, rope_dim, kv_heads)) is not None:
        raise ValueError(f"backend='cute' batch_invariant gather_attn {reason}.")

    if batch == 0 or tokens == 0:
        out = query.new_empty(batch, tokens, heads, head_dim_v).permute(0, 2, 1, 3).detach()
        lse = query.new_empty((batch, tokens, heads), dtype=torch.float32).permute(0, 2, 1).detach()
        if return_bwd_stats:
            return (
                out,
                lse,
                query.new_empty(batch, heads, tokens, dtype=torch.float32),
                query.new_empty(batch, heads, tokens, dtype=torch.float32),
            )
        return out, lse

    if sparse_kv.shape[2] == 0 and (local_kv is None or window == 0):
        out = query.new_zeros(batch, tokens, heads, head_dim_v).permute(0, 2, 1, 3).detach()
        lse = query.new_empty((batch, tokens, heads), dtype=torch.float32).permute(0, 2, 1).detach()
        if sink is None:
            lse.fill_(float("-inf"))
        else:
            lse.copy_(sink.detach()[None, :, None])
        if return_bwd_stats:
            bwd_max = query.new_full((batch, heads, tokens), float("-inf"), dtype=torch.float32)
            bwd_inv_sum = query.new_zeros((batch, heads, tokens), dtype=torch.float32)
            return out, lse, bwd_max, bwd_inv_sum
        return out, lse

    with initialized_cuda_device(query):
        rows_idx, counts, _, _ = resolve_selected_rows(indices, sparse_kv.shape[2], cu_seqlens, cu_seqlens_k)
        total_rows = batch * tokens
        meta = torch.empty((total_rows, 3), device=query.device, dtype=torch.int64)
        cu_arg = cu_seqlens if cu_seqlens is not None else meta.new_empty((1,), dtype=torch.int32)
        _gather_meta_kernel[(total_rows,)](
            cu_arg,
            meta,
            tokens,
            0 if cu_seqlens is None else cu_seqlens.numel() - 1,
            window,
            HAS_CU=cu_seqlens is not None,
        )

        def _pool(tensor: torch.Tensor | None) -> torch.Tensor | None:
            return None if tensor is None else tensor.permute(0, 2, 1, 3)

        q_flat = query.permute(0, 2, 1, 3).contiguous().view(total_rows, heads, head_dim)
        qr_flat = (
            None
            if query_rope is None
            else query_rope.permute(0, 2, 1, 3).contiguous().view(total_rows, heads, rope_dim)
        )

        def _pool_triple(
            k_t: torch.Tensor | None, v_t: torch.Tensor | None, r_t: torch.Tensor | None
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None:
            if k_t is None:
                return None
            kp = _pool(k_t)
            return kp, kp if v_t is None else _pool(v_t), _pool(r_t)

        local_triple = _pool_triple(local_kv, local_v, local_rope)
        sparse_triple = local_triple if sparse_kv.shape[2] == 0 else _pool_triple(sparse_kv, sparse_v, sparse_rope)
        if local_triple is None:
            local_triple = sparse_triple
        sk, sv, skr = sparse_triple
        lk, lv, lkr = local_triple

        out_flat, lse_flat, bwd_max_flat, bwd_inv_sum_flat = _launch_warpdrive(
            q_flat,
            qr_flat,
            sk,
            sv,
            skr,
            lk,
            lv,
            lkr,
            rows_idx.view(total_rows, -1),
            counts.view(total_rows),
            meta,
            sink,
            table=None,
            wtable=None,
            scale=scale,
            return_lse=True,
            return_bwd_stats=return_bwd_stats,
            checked=checked,
        )
    out = out_flat.view(batch, tokens, heads, head_dim_v).permute(0, 2, 1, 3).detach()
    lse = lse_flat.view(batch, tokens, heads).permute(0, 2, 1).detach()
    if return_bwd_stats:

        def _to_bht(flat: torch.Tensor) -> torch.Tensor:
            # Canonical contiguous strides even when heads == 1 or tokens == 1.
            return flat.view(batch, tokens, heads).permute(0, 2, 1).clone(memory_format=torch.contiguous_format)

        return out, lse, _to_bht(bwd_max_flat), _to_bht(bwd_inv_sum_flat)
    return out, lse


def paged_forward(
    query: torch.Tensor,
    kv: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    indices: torch.Tensor,
    cu_q: torch.Tensor,
    used: torch.Tensor,
    topk_length: torch.Tensor | None,
    window_kv: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    sink: torch.Tensor | None,
    index_block_size: int,
    window: int,
    scale: float,
    *,
    shared_window: bool,
    return_lse: bool,
    checked: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Native warpdrive batch-invariant forward for ``paged_sparse_decode``."""
    # Host-only prep kernel: keep Triton batch-invariant module out of the CuTe compile-key closure.
    paged_rows = importlib.import_module("._batch_invariant", __package__)._paged_rows

    key, value, table = kv
    wkey, wvalue, wtable = window_kv
    tokens, heads, head_dim = query.shape
    head_dim_v = value.shape[-1]
    kv_heads = key.shape[2]
    if (reason := unsupported_reason(query, head_dim, head_dim_v, 0, kv_heads)) is not None:
        raise ValueError(f"backend='cute' batch_invariant paged_sparse_decode {reason}.")

    if tokens == 0 or used.numel() == 0:
        out = query.new_empty(tokens, heads, head_dim_v)
        lse = query.new_empty((tokens, heads), dtype=torch.float32) if return_lse else None
        return out, lse

    capacity = table.shape[1] * key.shape[1]
    wcapacity = wtable.shape[1] * wkey.shape[1]
    if capacity > INT32_LIMIT or wcapacity > INT32_LIMIT:
        raise ValueError("backend='cute' batch_invariant paged_sparse_decode needs block-table capacities < 2**31.")
    expanded_width = indices.shape[1] * index_block_size
    if expanded_width > INT32_LIMIT:
        raise ValueError("batch-invariant paged decode: topk * index_block_size must fit in int32.")
    with initialized_cuda_device(query):
        rows_idx = torch.empty((tokens, expanded_width), device=query.device, dtype=torch.int32)
        counts = torch.empty((tokens,), device=query.device, dtype=torch.int32)
        meta = torch.empty((tokens, 3), device=query.device, dtype=torch.int64)
        paged_rows[(tokens,)](
            indices,
            topk_length,
            cu_q,
            used,
            rows_idx,
            counts,
            meta,
            indices.shape[1],
            used.numel(),
            capacity,
            wcapacity,
            indices.stride(0),
            INDEX_BLOCK=index_block_size,
            WINDOW=window,
            SHARED=shared_window,
            num_warps=4,
        )
        out, lse, _, _ = _launch_warpdrive(
            query,
            None,
            key,
            value,
            None,
            wkey,
            wvalue,
            None,
            rows_idx,
            counts,
            meta,
            sink,
            table=table,
            wtable=wtable,
            scale=scale,
            return_lse=return_lse,
            checked=checked,
        )
        return out, lse


__all__ = [
    "WarpdriveBatchInvariantAttnKernel",
    "compile_batch_invariant_attn",
    "gather_forward",
    "paged_forward",
    "unsupported_reason",
]
