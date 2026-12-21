"""Native warpdrive paged sparse decode on SM100-family GPUs (swap-AB ``tcgen05``).

Subclasses :class:`attn_gym.sparse._warpdrive_fwd.SwapABSparseFwdBase` for the shared
MMA, softmax, and epilogue roles, and specializes ``gather`` for paged block tables,
``index_block_size`` expansion, optional separate window caches, and split-K partials merged
by :class:`PagedSplitCombineKernel`.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

import cutlass
import torch
from cuda.bindings import driver as cuda
from cutlass import Float32, Int32, Int64, cute

from attn_gym._backends.arch import get_device_properties
from attn_gym._backends.cute.utils import cute_dtype
from attn_gym.sparse._warpdrive_fwd import (
    GATHER_WARPS,
    LOG2_E,
    OFFSET_BUFFERS,
    OFFSET_BUFFERS_SHARED,
    SwapABSparseFwdBase,
    can_share_kv,
    compact_fake,
    finalize_row_stats,
    is_prefix_alias,
    kv_stage_plan,
    shared_kv_stage_plan,
    strided_fake,
    warp_reduce_max,
)
from attn_gym.sparse._warpdrive_routing import INT32_LIMIT, TILE_K, TILE_M, tile_hq_for
from attn_gym.warpdrive import (
    Local,
    OneShot,
    PdlWait,
    Producer,
    SmemPlan,
    WarpSpecialized,
    WorkCursor,
    WorkStream,
    role,
)
from attn_gym.warpdrive.cache import compile_tvm_ffi, get_compile_target, jit_cache
from attn_gym.warpdrive.cache.target import compile_target_scope, detect_cuda_compile_target
from attn_gym.warpdrive.compat import FastDivmodDivisor
from attn_gym.warpdrive.primitives.gather_copy import (
    cp_async_16b,
    find_sequence_warp,
)

MAX_SPLITS = 64


def _blocks(count: Int32) -> Int32:
    """128-entry blocks covering ``count`` entries, without ``count + 127``, which wraps int32."""
    return (count >> (TILE_M.bit_length() - 1)) + cutlass.select_((count & (TILE_M - 1)) != 0, Int32(1), Int32(0))


@dataclass(frozen=True)
class DecodeParams:
    """Operands, SMEM buffers and runtime sizes shared by the decode roles."""

    mma_qk: cute.TiledMma
    mma_pv: cute.TiledMma
    query: cute.Tensor  # (T, H, D)
    key: cute.Tensor  # (pages, page_size, KV, D)
    value: cute.Tensor | None  # (pages, page_size, KV, Dv), None when share_kv=True
    table: cute.Tensor  # (B, width)
    wkey: cute.Tensor | None
    wvalue: cute.Tensor | None
    wtable: cute.Tensor | None
    indices: cute.Tensor  # (T, topk) or (T, KV, topk)
    topk_length: cute.Tensor | None  # same leading modes as indices
    cu_q: cute.Tensor
    seqused: cute.Tensor
    sink: cute.Tensor | None
    out: cute.Tensor | None  # (T, H, Dv), unsplit
    lse: cute.Tensor | None  # (T, H), unsplit
    partial_out: cute.Tensor | None  # (splits, T, H, Dv) fp32
    partial_stats: cute.Tensor | None  # (splits, T, H, 2) fp32
    sQ: cute.Tensor
    sK: cute.Tensor
    sV: cute.Tensor
    sR: cute.Tensor | None
    sP: cute.Tensor
    sValid: cute.Tensor  # (128, MASK_STAGES)
    sKOff: cute.Tensor  # (128, off_bufs) Int64 element offsets, -1 when invalid
    sVOff: cute.Tensor | None
    sBlockMax: cute.Tensor  # (4, N)
    sRowSum: cute.Tensor  # (4, N)
    sMax: cute.Tensor  # (N,) running max of the scaled (natural-logit) scores
    sMaxSafe: cute.Tensor  # (N,) max with -inf replaced by 0
    sAlpha: cute.Tensor  # (N,) rescale factor of the current block; final 1/L at the end
    page_div: FastDivmodDivisor
    wpage_div: FastDivmodDivisor
    block_div: FastDivmodDivisor
    index_block: Int32
    window_size: Int32
    sparse_cap: Int32
    window_cap: Int32
    num_splits: Int32
    scale: Float32


@dataclass(frozen=True)
class RowWork:
    """One item's row, heads and key blocks ``[first, first + n_blocks)`` of its row."""

    row: Int32
    seq: Int32
    kv_head: Int32
    head0: Int32  # first query head of the item
    heads: Int32  # valid query heads in [head0, head0 + N)
    split: Int32
    first: Int32
    n_blocks: Int32
    n_sparse_blocks: Int32
    num_sparse: Int32
    sparse_limit: Int32
    max_block: Int32
    win_start: Int32
    num_window: Int32


class PagedSparseDecodeKernel(SwapABSparseFwdBase):
    """Paged sparse decode over gathered 128-entry key blocks; see the module docstring.

    Partitioning:
        - **Grid**: 3D ``OneShot`` over ``(rows, kv_heads * head_blocks, num_splits)``; each CTA
          handles one query row, one KV head's block of ``N = tile_hq_for(group)`` query heads,
          and one contiguous split of ``TILE_M = 128``-entry sparse + local-window blocks.
        - **Gather**: 4 warps (128 threads) resolve one block of entry offsets ahead through the
          page table, then ``cp.async``-fill ``Q``, ``K`` subtiles ``(128 x 64)``, and ``V^T``
          subtiles ``(64 x 128)`` into SMEM rings.

    Static choices: ``group`` (query heads per KV head), head dims, whether the item writes
    split partials, a separate window source, per-KV-head routing, ``topk_length``, the sink (and its dtype) and
    LSE output. Batch, rows, sequences, heads, caches, tables, ``page_size``,
    ``index_block_size``, ``topk``, window size and split count are runtime values.
    """

    def __init__(
        self,
        group: int,
        head_dim: int,
        head_dim_v: int,
        split: bool,
        separate_window: bool,
        has_topk_length: bool,
        sink_dtype: str | None,
        return_lse: bool,
        share_kv: bool = False,
        routed: bool = False,
    ):
        if head_dim % TILE_K or not 0 < head_dim <= 576:
            raise ValueError(f"head_dim must be a multiple of {TILE_K} up to 576, got {head_dim}")
        if head_dim_v % TILE_K or not 0 < head_dim_v <= min(head_dim, 512):
            raise ValueError(f"head_dim_v must be a multiple of {TILE_K} up to min(head_dim, 512), got {head_dim_v}")
        if group < 1:
            raise ValueError(f"group must be positive, got {group}")
        self.head_dim = head_dim
        self.separate_window = separate_window
        self.has_topk_length = has_topk_length
        self.routed = routed
        self.init_swapab_9warp(
            group,
            head_dim,
            head_dim_v,
            addr_arrays=1 if share_kv else 2,
            share_kv=share_kv,
            split=split,
            sink_dtype=sink_dtype,
            return_lse=return_lse,
        )

    def get_name(self) -> str:
        """Return the PTX/kernel symbol prefix encoding this build's static specialization."""
        s0, s1 = self.kv_stages
        flags = "".join(
            f"_{name}"
            for name, on in (
                ("shkv", self.share_kv),
                ("ovpr", self.overlap_p_rope),
                ("split", self.split),
                ("sepwin", self.separate_window),
                ("routed", self.routed),
                ("topklen", self.has_topk_length),
                ("lse", self.return_lse),
            )
            if on
        )
        sink = f"_sink{self.sink_dtype}" if self.sink_dtype else ""
        stage_tag = f"kv{s0}r{s1}p{self.p_stages}" if self.share_kv else f"k{s0}v{s1}"
        return (
            f"warpdrive_paged_sparse_decode_g{self.group}_hq{self.n}_d{self.head_dim}_dv{self.head_dim_v}"
            f"_{stage_tag}{flags}{sink}{self.trace_key()}"
        )

    # ------------------------------------------------------------------ work

    @cute.jit
    def row_work(self, params: DecodeParams, item, lane: Int32) -> RowWork:
        """Decode an item into its row's key sets and this split's block range (warp-collective)."""
        row, y, split = item
        kv_head = y // self.head_blocks
        head_block = y - kv_head * self.head_blocks
        num_seqs = cute.size(params.seqused)
        seq, _, q_end = find_sequence_warp(params.cu_q, num_seqs, row, lane)
        position = Int32(-1)
        if seq < num_seqs:
            position = params.seqused[seq] - (q_end - row)
        num_sparse = Int32(0)
        num_window = Int32(0)
        win_start = Int32(0)
        sparse_limit = Int32(0)
        max_block = Int32(0)
        if position >= 0:
            width = Int32(params.indices.shape[-1])
            if cutlass.const_expr(self.has_topk_length):
                if cutlass.const_expr(self.routed):
                    length = params.topk_length[row, kv_head]
                else:
                    length = params.topk_length[row]
                width = cutlass.min(cutlass.max(length, Int32(0)), width)
            num_sparse = width * params.index_block
            win_start = cutlass.max(position + 1 - params.window_size, Int32(0))
            if cutlass.const_expr(self.separate_window):
                sparse_limit = params.sparse_cap
            else:
                _, misalign = divmod(win_start, params.block_div)
                win_start = win_start - misalign
                sparse_limit = cutlass.min(win_start, params.sparse_cap)
            win_end = cutlass.min(position + 1, params.window_cap)
            num_window = cutlass.max(win_end - win_start, Int32(0))
            quotient, remainder = divmod(sparse_limit, params.block_div)
            max_block = cutlass.select_(remainder > 0, quotient + 1, quotient)
        n_sparse_blocks = _blocks(num_sparse)
        n_total = n_sparse_blocks + _blocks(num_window)
        per_split = (n_total + params.num_splits - 1) // params.num_splits
        first = split * per_split
        n_blocks = cutlass.max(cutlass.min(first + per_split, n_total) - first, Int32(0))
        head0 = head_block * self.n
        return RowWork(
            row=row,
            seq=seq,
            kv_head=kv_head,
            head0=kv_head * self.group + head0,
            heads=cutlass.min(self.group - head0, self.n),
            split=split,
            first=first,
            n_blocks=n_blocks,
            n_sparse_blocks=n_sparse_blocks,
            num_sparse=num_sparse,
            sparse_limit=sparse_limit,
            max_block=max_block,
            win_start=win_start,
            num_window=num_window,
        )

    # ------------------------------------------------------------------ gather

    @cute.jit
    def resolve_entry(self, params: DecodeParams, w: RowWork, block: Int32, t: Int32):
        """Return ``(k_offset, v_offset)`` element offsets of entry ``t`` of a block, or -1."""
        k_off = Int64(-1)
        v_off = Int64(-1)
        if block < w.n_sparse_blocks:
            flat = block * TILE_M + t
            if flat < w.num_sparse:
                slot, within = divmod(flat, params.block_div)
                if cutlass.const_expr(self.routed):
                    block_id = params.indices[w.row, w.kv_head, slot]
                else:
                    block_id = params.indices[w.row, slot]
                if block_id >= 0 and block_id < w.max_block:
                    entry = Int64(block_id) * Int64(params.index_block) + Int64(within)
                    if entry < Int64(w.sparse_limit):
                        page_idx, page_slot = divmod(Int32(entry), params.page_div)
                        page = params.table[w.seq, page_idx]
                        k_off = Int64(params.key.layout((page, page_slot, w.kv_head, 0)))
                        if cutlass.const_expr(not self.share_kv):
                            v_off = Int64(params.value.layout((page, page_slot, w.kv_head, 0)))
        else:
            col = (block - w.n_sparse_blocks) * TILE_M + t
            if col < w.num_window:
                entry = w.win_start + col
                div, table, key, value = (
                    (params.wpage_div, params.wtable, params.wkey, params.wvalue)
                    if cutlass.const_expr(self.separate_window)
                    else (params.page_div, params.table, params.key, params.value)
                )
                page_idx, page_slot = divmod(entry, div)
                page = table[w.seq, page_idx]
                k_off = Int64(key.layout((page, page_slot, w.kv_head, 0)))
                if cutlass.const_expr(not self.share_kv):
                    v_off = Int64(value.layout((page, page_slot, w.kv_head, 0)))
        return k_off, v_off

    @cute.jit
    def block_bases(self, params: DecodeParams, w: RowWork, block: Int32):
        """Global byte addresses of the K and V sources of a block (block-uniform)."""
        k_base = params.key.iterator.toint()
        v_base = Int64(0)
        if cutlass.const_expr(not self.share_kv):
            v_base = Int64(params.value.iterator.toint())
        if cutlass.const_expr(self.separate_window):  # noqa: SIM102 (static)
            if block >= w.n_sparse_blocks:
                k_base = params.wkey.iterator.toint()
                if cutlass.const_expr(not self.share_kv):
                    v_base = Int64(params.wvalue.iterator.toint())
        return Int64(k_base), v_base

    @role(warps=GATHER_WARPS)
    @cute.jit
    def gather(
        self,
        params: DecodeParams,
        *,
        q: Producer,
        k: Producer,
        v: Producer,
        mask: Producer,
        work: WorkCursor,
        me: Local,
    ):
        """Resolve paged entry offsets one block ahead and ``cp.async``-fill ``Q``, ``K``, ``V`` rings."""
        t = me.tid
        sub_row = t >> 3  # rows sub_row + 16 * r of a 128-entry block
        chunk = t & 7  # 16-byte column chunk within a 64-dim subtile
        swz = (chunk ^ (sub_row & 7)) << 4
        slab_bytes = TILE_M * TILE_K * 2  # 16 KiB
        sK_base = params.sK.iterator.toint()
        sQ_base = params.sQ.iterator.toint()

        if cutlass.const_expr(self.share_kv):
            kv_stage_bytes = TILE_M * TILE_M * 2  # 32 KiB
            sR_base = params.sR.iterator.toint() if cutlass.const_expr(self.r_tiles > 0) else Int32(0)
            while work.valid:
                w = self.row_work(params, work.item, me.lane)
                if w.n_blocks > 0:
                    qh = q.acquire()
                    self.load_q_slab(params.query, w, t, sQ_base, dim_width=self.head_dim)
                    self.publish(qh)
                    k_off, _ = self.resolve_entry(params, w, w.first, t)
                    for s in cutlass.range(w.n_blocks, unroll=1):
                        buf = s % OFFSET_BUFFERS_SHARED
                        params.sKOff[t, buf] = k_off
                        with mask.produce() as mh:
                            params.sValid[t, mh.index] = cutlass.select_(k_off >= 0, Int32(1), Int32(0))
                        self.gather_sync.sync()
                        k_base, _ = self.block_bases(params, w, w.first + s)
                        # Hoist this thread's 8 row offsets once per block; issue 256 B contiguous per token (c2 inner).
                        row_offs = cute.make_rmem_tensor((8,), Int64)
                        for r_idx in cutlass.range_constexpr(8):
                            row_offs[r_idx] = params.sKOff[sub_row + 16 * r_idx, buf]
                        for dt in cutlass.range_constexpr(self.d_tiles):
                            kh = k.acquire()
                            stage = sK_base + kh.index * kv_stage_bytes
                            for r_idx in cutlass.range_constexpr(8):
                                row_off = row_offs[r_idx]
                                valid = row_off >= 0
                                base_off = cutlass.max(row_off, Int64(0)) + Int64(chunk * 8)
                                row_dst = (sub_row + 16 * r_idx) * 128 + swz
                                for c2 in cutlass.range_constexpr(2):
                                    kt = dt * 2 + c2
                                    dst = stage + c2 * slab_bytes + row_dst
                                    if cutlass.const_expr(kt < self.v_tiles):
                                        off = base_off + Int64(kt * TILE_K)
                                        cp_async_16b(dst, k_base + off * 2, valid)
                                    else:
                                        # Odd v_tiles (e.g. Dv=64, 192): zero-fill upper half of 32 KiB stage.
                                        cp_async_16b(dst, k_base, False)
                            kh.access("K", write=True)
                            self.publish(kh)
                        if cutlass.const_expr(self.r_tiles > 0):
                            for rt in cutlass.range_constexpr(self.r_tiles):
                                rh = v.acquire()
                                stage = sR_base + rh.index * slab_bytes
                                kt = self.v_tiles + rt
                                for r_idx in cutlass.range_constexpr(8):
                                    row_off = row_offs[r_idx]
                                    off = cutlass.max(row_off, Int64(0)) + Int64(kt * TILE_K) + Int64(chunk * 8)
                                    dst = stage + (sub_row + 16 * r_idx) * 128 + swz
                                    cp_async_16b(dst, k_base + off * 2, row_off >= 0)
                                rh.access("R", write=True)
                                self.publish(rh)
                        if s + 1 < w.n_blocks:
                            k_off, _ = self.resolve_entry(params, w, w.first + s + 1, t)
                work.advance()
        else:
            sV_base = params.sV.iterator.toint()
            while work.valid:
                w = self.row_work(params, work.item, me.lane)
                if w.n_blocks > 0:
                    qh = q.acquire()
                    self.load_q_slab(params.query, w, t, sQ_base, dim_width=self.head_dim)
                    self.publish(qh)
                    # Resolve one block ahead: block s + 1's index and page-table loads are in
                    # flight while block s's copies are issued.
                    k_off, v_off = self.resolve_entry(params, w, w.first, t)
                    for s in cutlass.range(w.n_blocks + 1, unroll=1):
                        if s < w.n_blocks:
                            buf = s % OFFSET_BUFFERS
                            params.sKOff[t, buf] = k_off
                            params.sVOff[t, buf] = v_off
                            with mask.produce() as mh:
                                params.sValid[t, mh.index] = cutlass.select_(k_off >= 0, Int32(1), Int32(0))
                            self.gather_sync.sync()
                            k_base, _ = self.block_bases(params, w, w.first + s)
                            for kt in cutlass.range_constexpr(self.k_tiles):
                                kh = k.acquire()
                                stage = sK_base + kh.index * slab_bytes
                                for r in cutlass.range_constexpr(8):
                                    row_off = params.sKOff[sub_row + 16 * r, buf]
                                    off = cutlass.max(row_off, Int64(0)) + Int64(kt * TILE_K) + Int64(chunk * 8)
                                    dst = stage + (sub_row + 16 * r) * 128 + swz
                                    cp_async_16b(dst, k_base + off * 2, row_off >= 0)
                                self.publish(kh)
                        if s >= 1:
                            buf = (s - 1) % OFFSET_BUFFERS
                            _, v_base = self.block_bases(params, w, w.first + s - 1)
                            for dt in cutlass.range_constexpr(self.d_tiles):
                                for half in cutlass.range_constexpr(TILE_M // TILE_K):
                                    vh = v.acquire()
                                    stage = sV_base + vh.index * slab_bytes
                                    for rr in cutlass.range_constexpr(4):
                                        token = sub_row + 16 * rr
                                        row_off = params.sVOff[half * TILE_K + token, buf]
                                        for c2 in cutlass.range_constexpr(2):
                                            if cutlass.const_expr(dt * TILE_M + c2 * TILE_K < self.head_dim_v):
                                                dim = dt * TILE_M + c2 * TILE_K + chunk * 8
                                                off = cutlass.max(row_off, Int64(0)) + Int64(dim)
                                                dst = stage + c2 * (TILE_K * 128) + token * 128 + swz
                                                cp_async_16b(dst, v_base + off * 2, row_off >= 0)
                                            else:  # D_v = 64 pads O's tile with zero V^T rows
                                                dst = stage + c2 * (TILE_K * 128) + token * 128 + swz
                                                cp_async_16b(dst, v_base, False)
                                    self.publish(vh)
                        if s + 1 < w.n_blocks:
                            k_off, v_off = self.resolve_entry(params, w, w.first + s + 1, t)
                work.advance()
        return q, k, v, mask, work

    # ------------------------------------------------------------------ launch

    @cute.kernel
    def kernel(
        self,
        mma_qk: cute.TiledMma,
        mma_pv: cute.TiledMma,
        query: cute.Tensor,
        key: cute.Tensor,
        value: cute.Tensor | None,
        table: cute.Tensor,
        wkey: cute.Tensor | None,
        wvalue: cute.Tensor | None,
        wtable: cute.Tensor | None,
        indices: cute.Tensor,
        topk_length: cute.Tensor | None,
        cu_q: cute.Tensor,
        seqused: cute.Tensor,
        sink: cute.Tensor | None,
        out: cute.Tensor | None,
        lse: cute.Tensor | None,
        partial_out: cute.Tensor | None,
        partial_stats: cute.Tensor | None,
        sQ_layout: cute.ComposedLayout,
        sK_layout: cute.ComposedLayout,
        sV_layout: cute.ComposedLayout,
        sR_layout: cute.ComposedLayout | None,
        sP_layout: cute.ComposedLayout,
        page_div: FastDivmodDivisor,
        wpage_div: FastDivmodDivisor,
        block_div: FastDivmodDivisor,
        index_block: Int32,
        window_size: Int32,
        sparse_cap: Int32,
        window_cap: Int32,
        num_splits: Int32,
        scale: Float32,
        bound,
    ):
        """Initialize SMEM/TMEM/barriers, allocate offset staging buffers, and dispatch decode roles."""
        if cutlass.const_expr(self.split):
            # The combine kernel's griddepcontrol.wait still waits for this grid to finish.
            cute.arch.griddepcontrol_launch_dependents()
        smem, shared = self.begin_swapab_smem(bound, sQ_layout, sK_layout, sV_layout, sR_layout, sP_layout)
        off_bufs = OFFSET_BUFFERS_SHARED if self.share_kv else OFFSET_BUFFERS
        off_layout = cute.make_layout((TILE_M, off_bufs))
        sVOff = None if cutlass.const_expr(self.share_kv) else smem.allocate_tensor(Int64, off_layout, 16)
        params = DecodeParams(
            mma_qk=mma_qk,
            mma_pv=mma_pv,
            query=query,
            key=key,
            value=value,
            table=table,
            wkey=wkey,
            wvalue=wvalue,
            wtable=wtable,
            indices=indices,
            topk_length=topk_length,
            cu_q=cu_q,
            seqused=seqused,
            sink=sink,
            out=out,
            lse=lse,
            partial_out=partial_out,
            partial_stats=partial_stats,
            sKOff=smem.allocate_tensor(Int64, off_layout, 16),
            sVOff=sVOff,
            page_div=page_div,
            wpage_div=wpage_div,
            block_div=block_div,
            index_block=index_block,
            window_size=window_size,
            sparse_cap=sparse_cap,
            window_cap=window_cap,
            num_splits=num_splits,
            scale=scale,
            **shared,
        )
        self.run_roles(params)

    @cute.jit
    def __call__(
        self,
        query: cute.Tensor,
        key: cute.Tensor,
        value: cute.Tensor | None,
        table: cute.Tensor,
        wkey: cute.Tensor | None,
        wvalue: cute.Tensor | None,
        wtable: cute.Tensor | None,
        indices: cute.Tensor,
        topk_length: cute.Tensor | None,
        cu_q: cute.Tensor,
        seqused: cute.Tensor,
        sink: cute.Tensor | None,
        out: cute.Tensor | None,
        lse: cute.Tensor | None,
        partial_out: cute.Tensor | None,
        partial_stats: cute.Tensor | None,
        index_block: Int32,
        window_size: Int32,
        num_splits: Int32,
        scale: Float32,
        stream: cuda.CUstream,
    ):
        """Build MMA atoms, SMEM layouts, fast divmods, and launch the paged decode grid."""
        mma_qk, mma_pv, sQ_layout, sK_layout, sV_layout, sR_layout, sP_layout = self.make_mmas_and_layouts()
        page_size = key.shape[1]
        sparse_cap = table.shape[1] * page_size
        page_div = FastDivmodDivisor(page_size)
        wpage_div = page_div
        window_cap = sparse_cap
        if cutlass.const_expr(self.separate_window):
            wpage_div = FastDivmodDivisor(wkey.shape[1])
            window_cap = wtable.shape[1] * wkey.shape[1]
        block_div = FastDivmodDivisor(index_block)
        bound = self.work.bind((query.shape[0], key.shape[2] * self.head_blocks, num_splits))
        self.kernel.set_name_prefix(self.get_name())
        self.kernel(
            mma_qk,
            mma_pv,
            query,
            key,
            value,
            table,
            wkey,
            wvalue,
            wtable,
            indices,
            topk_length,
            cu_q,
            seqused,
            sink,
            out,
            lse,
            partial_out,
            partial_stats,
            sQ_layout,
            sK_layout,
            sV_layout,
            sR_layout,
            sP_layout,
            page_div,
            wpage_div,
            block_div,
            index_block,
            window_size,
            Int32(sparse_cap),
            Int32(window_cap),
            num_splits,
            scale,
            bound,
        ).launch(
            **self.launch_config(bound, min_blocks_per_mp=1 if self.resident_ctas == 1 else None),
            stream=stream,
        )


@dataclass(frozen=True)
class CombineParams:
    """Operands for :class:`PagedSplitCombineKernel`."""

    partial_out: cute.Tensor  # (splits, T, H, Dv) fp32
    partial_stats: cute.Tensor  # (splits, T, H, 2) fp32
    sink: cute.Tensor | None
    out: cute.Tensor  # (T, H, Dv)
    lse: cute.Tensor | None


class PagedSplitCombineKernel(WarpSpecialized):
    """Merge split partials in ascending split order; one warp per ``(row, head, 128 dims)``.

    Partitioning:
        - **Grid**: 3D ``OneShot`` over ``(rows, heads, ceil(head_dim_v / 128))``, 1 warp
          (32 lanes) per CTA, overlapped with the decode kernel via PDL (``PdlWait``).
        - **Lanes**: each lane owns 4 contiguous value elements (``dim = dtile * 128 + lane * 4``)
          and loads split statistics for splits ``lane`` and ``lane + 32`` (``MAX_SPLITS = 64``).

    Pass 1 takes the maximum over splits; pass 2 rescales and sums the partial sums and outputs,
    then folds in the sink with the same empty-row and ``+inf`` semantics as the unsplit epilogue.
    """

    def __init__(self, head_dim_v: int, sink_dtype: str | None, return_lse: bool):
        self.head_dim_v = head_dim_v
        self.sink_dtype = None if sink_dtype is None else cute_dtype(sink_dtype).name
        self.return_lse = return_lse
        self.smem_plan = SmemPlan()
        self.work = WorkStream(schedule=OneShot(grid="3d"), ready=PdlWait())

    def get_name(self) -> str:
        """Return the PTX/kernel symbol prefix encoding this combine specialization."""
        sink = f"_sink{self.sink_dtype}" if self.sink_dtype else ""
        lse = "_lse" if self.return_lse else ""
        return f"warpdrive_paged_split_combine_dv{self.head_dim_v}{sink}{lse}{self.trace_key()}"

    @role(warps=range(1), raw=True)
    @cute.jit
    def combine(self, params: CombineParams, me: Local):
        """Reduce split maxima/sums across the warp, accumulate 4 ``Dv`` elements/lane, and write ``out``/``lse``."""
        _, (row, head, dtile) = self.work.single_item()
        lane = me.lane
        dim = dtile * TILE_M + lane * 4
        stats = params.partial_stats
        num_splits = stats.shape[0]
        # Lane l holds splits l and l + 32 (MAX_SPLITS = 64): one parallel round of stat loads.
        maxima, sums = [], []
        for i in cutlass.range_constexpr(MAX_SPLITS // 32):
            split = lane + 32 * i
            split_max = -Float32.inf
            split_sum = Float32(0.0)
            if split < num_splits:
                split_max = stats[split, row, head, 0]
                split_sum = stats[split, row, head, 1]
            maxima.append(split_max)
            sums.append(split_sum)
        key_max = warp_reduce_max(cutlass.max(maxima[0], maxima[1]))
        key_safe = key_max
        if key_max == -Float32.inf:
            key_safe = Float32(0.0)
        weights = [cute.math.exp2((maxima[i] - key_safe) * LOG2_E, fastmath=True) for i in range(MAX_SPLITS // 32)]
        # Fixed ascending order: lane-local products, then a butterfly over 32 lanes, then the halves.
        key_total = cute.arch.warp_reduction_sum(weights[0] * sums[0]) + cute.arch.warp_reduction_sum(
            weights[1] * sums[1]
        )
        acc = cute.make_rmem_tensor((4,), Float32)
        acc.fill(Float32(0.0))
        has_dim = dim < self.head_dim_v
        base = Int64(params.partial_out.iterator.toint())
        for split in cutlass.range(num_splits, unroll=4):
            weight = cute.arch.shuffle_sync(weights[0], split % 32)
            upper = cute.arch.shuffle_sync(weights[1], split % 32)
            if split >= 32:
                weight = upper
            if has_dim:
                off = Int64(params.partial_out.layout((split, row, head, dim)))
                part_ptr = cute.make_ptr(Float32, base + off * 4, cute.AddressSpace.gmem, assumed_align=16)
                part = cute.make_tensor(part_ptr, cute.make_layout((4,))).load()
                acc.store(acc.load() + weight * part)
        sink = params.sink[head].to(Float32) if cutlass.const_expr(self.sink_dtype is not None) else Float32(0.0)
        inv, lse = finalize_row_stats(key_max, key_total, sink, has_sink=self.sink_dtype is not None)
        if has_dim:
            for i in cutlass.range_constexpr(4):
                params.out[row, head, dim + i] = (acc[i] * inv).to(params.out.element_type)
        if cutlass.const_expr(self.return_lse):  # noqa: SIM102 (static)
            if dtile == 0 and lane == 0:
                params.lse[row, head] = lse

    @cute.kernel
    def kernel(self, partial_out, partial_stats, sink, out, lse, bound):
        """Wait for PDL readiness and dispatch the single-warp combine role."""
        self.begin_roles(work=bound, layouts={})
        self.run_roles(CombineParams(partial_out, partial_stats, sink, out, lse), entry_sync=False)

    @cute.jit
    def __call__(
        self,
        partial_out: cute.Tensor,
        partial_stats: cute.Tensor,
        sink: cute.Tensor | None,
        out: cute.Tensor,
        lse: cute.Tensor | None,
        stream: cuda.CUstream,
    ):
        """Bind the ``(rows, heads, d_tiles)`` grid and launch the combine kernel with PDL enabled."""
        tiles = (self.head_dim_v + TILE_M - 1) // TILE_M
        bound = self.work.bind((out.shape[0], out.shape[1], tiles))
        self.kernel.set_name_prefix(self.get_name())
        self.kernel(partial_out, partial_stats, sink, out, lse, bound).launch(
            **self.launch_config(bound), stream=stream, use_pdl=True
        )


# ---------------------------------------------------------------------- compile helpers


@jit_cache
def compile_paged_decode(op: PagedSparseDecodeKernel):
    """Compile with symbolic rows, heads, sequences, pages, page sizes, topk and strides."""
    bf16, i32 = cutlass.BFloat16, Int32
    rows, heads, kv_heads, seqs, topk, splits = (cute.sym_int() for _ in range(6))
    pages, page_size, width = cute.sym_int64(), cute.sym_int(), cute.sym_int()
    d, dv = op.head_dim, op.head_dim_v
    selection_rows = (rows, kv_heads) if op.routed else (rows,)

    def cache(dim):
        return strided_fake(bf16, (pages, page_size, kv_heads, dim), divisibility=8)

    window = (None, None, None)
    if op.separate_window:
        wpages, wpage_size, wwidth = cute.sym_int64(), cute.sym_int(), cute.sym_int()
        window = (
            strided_fake(bf16, (wpages, wpage_size, kv_heads, d), divisibility=8),
            None if op.share_kv else strided_fake(bf16, (wpages, wpage_size, kv_heads, dv), divisibility=8),
            strided_fake(i32, (seqs, wwidth), contiguous=False),
        )
    sink = None
    if op.sink_dtype is not None:
        sink = strided_fake(cute_dtype(op.sink_dtype).cute_type, (heads,), contiguous=False)
    outputs = (compact_fake(bf16, (rows, heads, dv)), compact_fake(Float32, (rows, heads)) if op.return_lse else None)
    partials = (None, None)
    if op.split:
        outputs = (None, None)
        partials = (compact_fake(Float32, (splits, rows, heads, dv)), compact_fake(Float32, (splits, rows, heads, 2)))
    return compile_tvm_ffi(
        op,
        strided_fake(bf16, (rows, heads, d), divisibility=8),
        cache(d),
        None if op.share_kv else cache(dv),
        strided_fake(i32, (seqs, width), contiguous=False),
        *window,
        strided_fake(i32, (*selection_rows, topk), contiguous=False),
        strided_fake(i32, selection_rows, contiguous=False) if op.has_topk_length else None,
        strided_fake(i32, (cute.sym_int(),), contiguous=False),
        strided_fake(i32, (seqs,), contiguous=False),
        sink,
        *outputs,
        *partials,
        Int32(1),
        Int32(0),
        Int32(1),
        Float32(1.0),
        opt_level=2,
        gpu_arch=get_compile_target().gpu_arch,
    )


@jit_cache
def compile_split_combine(op: PagedSplitCombineKernel):
    """Compile with symbolic split count, rows and heads."""
    rows, heads, splits = (cute.sym_int() for _ in range(3))
    dv = op.head_dim_v
    sink = None
    if op.sink_dtype is not None:
        sink = strided_fake(cute_dtype(op.sink_dtype).cute_type, (heads,), contiguous=False)
    return compile_tvm_ffi(
        op,
        compact_fake(Float32, (splits, rows, heads, dv)),
        compact_fake(Float32, (splits, rows, heads, 2)),
        sink,
        compact_fake(cutlass.BFloat16, (rows, heads, dv)),
        compact_fake(Float32, (rows, heads)) if op.return_lse else None,
        opt_level=2,
        gpu_arch=get_compile_target().gpu_arch,
    )


# ---------------------------------------------------------------------- host entry


@functools.lru_cache(maxsize=256)
def _choose_splits(programs: int, num_blocks: int, sm_count: int, resident: int) -> int:
    """Split a row's blocks until the grid covers about one wave of CTAs.

    Small grids fill every resident CTA slot: their splits are a few blocks long, so latency
    dominates. Grids of at least half an SM wave target one CTA per SM; when ``programs`` already
    exceeds half the target slots, stay unsplit (``slots // programs == 1``) rather than spilling
    into a partial second wave plus a split-combine pass.
    """
    slots = sm_count * resident if 2 * programs < sm_count else sm_count
    if programs > slots // 2:
        return 1
    return max(1, min(-(-slots // programs), num_blocks, MAX_SPLITS))


def paged_sparse_decode_warpdrive(
    query: torch.Tensor,
    kv: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    indices: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    seqused_k: torch.Tensor,
    topk_length: torch.Tensor | None,
    window_kv: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    attention_sink: torch.Tensor | None,
    index_block_size: int,
    window_size: int,
    scale: float,
    *,
    shared_window: bool,
    return_lse: bool,
    num_splits: int | None = None,
    checked: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Launch the warpdrive decode (and the split combine when splitting).

    Same contract as the Triton ``paged_sparse_decode``; call only when
    :func:`.routing.warpdrive_unsupported_reason` returns None. ``num_splits`` overrides the
    split heuristic. Compiles target the query's device and launch with it current.
    """
    key, value, table = kv
    wkey, wvalue, wtable = window_kv
    rows, heads, head_dim = query.shape
    head_dim_v = value.shape[-1]
    group = heads // key.shape[2]
    out = query.new_empty(rows, heads, head_dim_v)
    lse = torch.empty(rows, heads, dtype=torch.float32, device=query.device) if return_lse else None
    if rows == 0 or seqused_k.shape[0] == 0:
        return out, lse
    separate = not shared_window
    aliased = is_prefix_alias(key, value) and (not separate or is_prefix_alias(wkey, wvalue))
    share_kv = aliased and can_share_kv(group, head_dim, head_dim_v, addr_arrays=1)
    window_cap = wtable.shape[1] * wkey.shape[1]
    window_size = min(window_size, window_cap, INT32_LIMIT)
    max_window = window_size + (index_block_size - 1 if shared_window else 0)
    num_blocks = max(1, -(-(indices.shape[-1] * index_block_size) // TILE_M) + -(-max_window // TILE_M))
    if num_splits is None:
        programs = rows * key.shape[2] * -(-group // tile_hq_for(group))
        resident = (
            shared_kv_stage_plan(group, head_dim, head_dim_v, addr_arrays=1)[4]
            if share_kv
            else kv_stage_plan(group, head_dim, head_dim_v)[2]
        )
        num_splits = _choose_splits(
            programs, num_blocks, get_device_properties(query.device).multi_processor_count, resident
        )
    elif not 1 <= num_splits <= MAX_SPLITS:
        raise ValueError(f"num_splits must be in [1, {MAX_SPLITS}], got {num_splits}")
    split = num_splits > 1
    sink_dtype = None if attention_sink is None else cute_dtype(attention_sink.dtype).name
    build_kwargs = {"checked": checked}
    if indices.ndim == 3:
        build_kwargs["routed"] = True
        if topk_length is not None and topk_length.ndim == 1:
            # Share the routed prefix ABI with [rows, KV] via a zero-stride view.
            topk_length = topk_length[:, None].expand(indices.shape[:-1])
    op = PagedSparseDecodeKernel.get_or_build(
        group,
        head_dim,
        head_dim_v,
        split,
        separate,
        topk_length is not None,
        sink_dtype if not split else None,
        return_lse and not split,
        share_kv,
        **build_kwargs,
    )
    partials = (None, None)
    outputs = (out, lse)
    if split:
        partials = (
            torch.empty(num_splits, rows, heads, head_dim_v, dtype=torch.float32, device=query.device),
            torch.empty(num_splits, rows, heads, 2, dtype=torch.float32, device=query.device),
        )
        outputs = (None, None)
    with compile_target_scope(detect_cuda_compile_target(query.device.index)):
        decode = compile_paged_decode(op)
        if split:
            combine = PagedSplitCombineKernel.get_or_build(head_dim_v, sink_dtype, return_lse, checked=checked)
            combine = compile_split_combine(combine)
    with torch.cuda.device_of(query):
        decode(
            query,
            key,
            None if share_kv else value,
            table,
            *((wkey, None if share_kv else wvalue, wtable) if separate else (None, None, None)),
            indices,
            topk_length,
            cu_seqlens_q,
            seqused_k,
            attention_sink if not split else None,
            *outputs,
            *partials,
            index_block_size,
            window_size,
            num_splits,
            scale,
        )
        if split:
            combine(*partials, attention_sink, out, lse)
    return out, lse


__all__ = [
    "PagedSparseDecodeKernel",
    "PagedSplitCombineKernel",
    "compile_paged_decode",
    "compile_split_combine",
    "paged_sparse_decode_warpdrive",
]
