"""Native query-major general gather attention backward on SM100/SM103.

One work item owns one query, KV head and tile of query heads. The MMA warp computes
S = K Qᵀ and dP = V dOᵀ once per 128 selected keys. Compute recovers P from centered
row stats or LSE, then writes P and scaled dS. The same MMA warp accumulates Kᵀ dS across blocks
in TMEM and streams P dO and dS Q to scatter; shared KV accumulates both into one tile.
RoPE extends the inner dimension of S and the output dimensions of dQ and dK only.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass

import cutlass
import torch
from cuda.bindings import driver as cuda
from cutlass import BFloat16, Boolean, Float32, Int32, Int64, cute
from torch import Tensor

from attn_gym._backends.arch import SM100_KERNELS_REQUIREMENT, get_device_properties, runs_sm100_kernels
from attn_gym._backends.cute.utils import cute_dtype, initialized_cuda_device
from attn_gym.sparse._warpdrive_common import (
    LOG2_E,
    SM100_SMEM_BYTES,
    SWIZZLE_128B,
    SWIZZLE_BYTES_TO_CODE,
    block_token,
    cdiv,
    copy_slab,
    elect_one_lane,
    ensure_16b_aligned,
    instr_desc,
    item_meta,
    load_query,
    next_pow2,
    publish_copy,
    smem_desc,
    tcgen05_mma_ss,
    tmem_row,
    v_is_k,
)
from attn_gym.sparse._warpdrive_det_reduce import (
    choose_det_num_workers,
    reduce_deterministic_accum,
)
from attn_gym.sparse.gather_attn.impl.wd_general_bwd_preprocess import (
    SparseBwdPreprocessKernel,
    compile_sparse_bwd_preprocess,
)
from attn_gym.warpdrive import (
    BoundWork,
    Consumer,
    Local,
    NamedBarrier,
    Producer,
    Ring,
    RoleConfig,
    Sharing,
    SmemPlan,
    StaticPersistent,
    Threads,
    TilePersistent,
    Tmem,
    TmemPlan,
    Umma,
    WarpSpecialized,
    WorkCursor,
    WorkStream,
    role,
)
from attn_gym.warpdrive.cache import compile_tvm_ffi, get_compile_target, jit_cache, make_fake_strided_tensor
from attn_gym.warpdrive.cache.target import compile_target_scope, detect_compile_target
from attn_gym.warpdrive.primitives.gather_copy import (
    DUP_NEXT_SHIFT,
    DUP_OWNER_MASK,
    build_smem_dup_chain,
    make_gather_smem_layout,
)
from attn_gym.warpdrive.thread_sync import tcgen05_after_thread_sync, tcgen05_before_thread_sync

__all__ = [
    "SparseBwdPreprocessKernel",
    "SparseGeneralBwdKernel",
    "compile_sparse_bwd_preprocess",
    "compile_sparse_general_bwd",
    "sparse_general_bwd",
]


@dataclass(frozen=True)
class PoolViews:
    """Forward KV/RoPE inputs and FP32 gradient workspaces for one pool (sparse or local)."""

    k: cute.Tensor
    v: cute.Tensor | None
    r: cute.Tensor | None
    dk: cute.Tensor
    dv: cute.Tensor | None
    dr: cute.Tensor | None


@dataclass(frozen=True)
class GeneralBwdParams:
    """Device tensor ABI and launch-derived metadata for ``SparseGeneralBwdKernel``."""

    q: cute.Tensor
    qr: cute.Tensor | None
    dout: cute.Tensor
    stats: cute.Tensor | tuple[cute.Tensor, cute.Tensor]  # LSE or (raw max, inverse sum)
    delta: cute.Tensor
    dq: cute.Tensor
    dqr: cute.Tensor | None
    sparse: PoolViews
    local: PoolViews
    idx: cute.Tensor
    cuq: cute.Tensor
    cuk: cute.Tensor
    nseq: Int32
    window: Int32
    group: Int32
    head_tiles: Int32
    scale: Float32
    work: BoundWork


@cute.jit
def _dot_slab(tdst, a, b, desc: cutlass.Constexpr[int], accumulate, issue):
    """Accumulate one 64-feature SW128 slab into TMEM ``tdst`` via four ``K=16`` ``tcgen05`` steps."""
    da = smem_desc(a, 16, 1024, SWIZZLE_128B)
    db = smem_desc(b, 16, 1024, SWIZZLE_128B)
    for k in cutlass.range_constexpr(4):
        tcgen05_mma_ss(tdst, da + k * 2, db + k * 2, desc, accumulate if k == 0 else Boolean(True), issue)


def _kv_stages(d: int, dv: int, r: int, n: int, shared: bool) -> tuple[int, int]:
    """Fit one complete key block (reused for dQ), then stream V and prefetch the next K."""
    qslabs, vslabs = cdiv(d, 64) + cdiv(r, 64), cdiv(dv, 64)
    # 4 KiB covers indices, chains, alignment, the TMEM address and mbarriers.
    fixed = (qslabs + vslabs) * n * 128 + 2 * 128 * n * 2 + 32 * 65 * 4 + 4096
    slab = 128 * 64 * 2
    available = SM100_SMEM_BYTES - fixed
    v = 0 if shared else max(0, min(2, (available - slab * qslabs) // slab))
    return min(2, (available - v * slab) // (qslabs * slab)), v


class SparseGeneralBwdKernel(WarpSpecialized):
    """Fused Swap-AB backward for general gather attention on SM100/SM103.

    Partitioning across 16 warps per CTA, one work item per ``(query_pos * head_tiles + tile, kv_head, batch)``:
      - Each item covers ``n`` in ``{16, 32, 64}`` query heads (masking ``h >= valid_heads``)
        and iterates over 128-key blocks (sparse selections first, then causal local window).
      - ``mma`` (warp 0): issues ``S = K Qᵀ``, ``dP = V dOᵀ``, ``dQ += Kᵀ dS``, and ``dKV``
        tiles into TMEM regions ``S``, ``DQ``, and ``DKV``.
      - ``q_load`` (warp 1): stages stationary ``Q``, optional RoPE ``Qr``, and ``dO`` into ``q``.
      - ``gather`` (warps 4..7): resolves 128 key tokens into ``ids``, gathers full key blocks
        into ``keys``, and streams separate 64-col value slabs into ``values``.
      - ``compute`` (warps 8..11): recovers ``P`` and scaled ``dS`` into ``weights``, then drains
        CTA-private ``DQ`` on ``dq_ready``.
      - ``scatter`` (warps 12..15): transposes ``DKV`` through role-local ``epi`` SMEM and
        accumulates into FP32 workspaces (with per-group duplicate chaining when deterministic).
    """

    def __init__(
        self,
        d: int,
        dv: int,
        r: int,
        n: int,
        shared: bool,
        deterministic: bool,
        idx_dtype: type = Int32,
        has_bwd_stats: bool = False,
        routed: bool = False,
    ):
        # Each dKV MMA contracts a full group of 16 query heads, including after SMEM-driven halving.
        assert n in (16, 32, 64), f"unsupported backward MMA head tile: {n}"
        self.d, self.dv, self.r, self.n = d, dv, r, n
        self.shared, self.deterministic = shared, deterministic
        self.idx_dtype = idx_dtype
        self.routed = routed
        self.has_bwd_stats = has_bwd_stats
        self.ks, self.vs, self.rs = (cdiv(w, 64) for w in (d, dv, r))
        if n == 64:
            # At 64 heads, compute holds both S and dP while scatter transposes a 64-wide slab.
            # Transfer registers from the load/MMA warps; smaller head tiles do not benefit.
            self.roles = {
                "mma": RoleConfig(0, regs=56),
                "q_load": RoleConfig(1, regs=56),
                "gather": RoleConfig(range(4, 8), regs=72),
                "compute": RoleConfig(range(8, 12), regs=232),
                "scatter": RoleConfig(range(12, 16), regs=152),
            }
        self.qslabs = self.ks + self.rs
        self.qtiles = cdiv(d, 128) + cdiv(r, 128)
        self.sw = SWIZZLE_BYTES_TO_CODE[n * 2]
        self.idot = instr_desc(Float32, BFloat16, BFloat16, m=128, n=n)
        self.idq = instr_desc(Float32, BFloat16, BFloat16, m=128, n=n, a_mn_major=True, b_mn_major=True)
        self.idkv = instr_desc(Float32, BFloat16, BFloat16, m=128, n=64, b_mn_major=True)
        self.work = WorkStream(schedule=TilePersistent("x") if deterministic else StaticPersistent())
        plan = SmemPlan()
        self.smem_plan = plan
        q = plan.buffer("Q", BFloat16, align=1024)
        k = plan.buffer("K", BFloat16, align=1024)
        v = None if shared else plan.buffer("V", BFloat16, align=1024)
        idx = plan.buffer("Idx", Int32)
        weights = {name: plan.buffer(name, BFloat16, align=1024) for name in ("P", "DS")}
        plan.buffer("gather_idx", Int32)
        plan.buffer("epi", Float32, align=128)
        if deterministic:
            plan.buffer("chain", Int32)
            plan.buffer("flags", Int32)
        self.k_stages, self.v_stages = _kv_stages(d, dv, r, n, shared)
        if self.k_stages < 1 or not shared and self.v_stages < 1:
            raise ValueError("head tile exceeds the SM100 shared-memory capacity")
        self.q = Ring(1, Threads, Umma, buffer=q)
        self.keys = Ring(self.k_stages, Threads, Umma, buffer=k)
        self.values = Ring(max(1, self.v_stages), Threads, Umma, buffer=v)
        self.ids = Ring(2, Threads, Threads, buffer=idx, consumer_sharing=Sharing.JOIN)
        self.scores = Ring(1, Umma, Threads, release_fence="tmem_load")
        self.weights = Ring(1, Threads, Umma, buffer=weights)
        self.dkv = Ring(2, Umma, Threads, release_fence="tmem_load")
        self.dq_ready = Ring(1, Umma, Threads, release_fence="tmem_load")
        self.gather_sync = NamedBarrier(threads=128)
        self.scatter_sync = NamedBarrier(threads=128)
        self.tmem_plan = TmemPlan().region("S", n * 2, 1).region("DQ", n * self.qtiles, 1).region("DKV", 64, 2)

    @cute.jit
    def _item(self, p: GeneralBwdParams, item, lane):
        """Decode a 3-D work coordinate into an ``Item`` with packed document and block bounds."""
        m, kv, b = item
        return item_meta(
            b,
            kv,
            m // p.head_tiles,
            m % p.head_tiles,
            self.n,
            p.group,
            p.cuq,
            p.cuk,
            p.nseq,
            Int32(p.sparse.k.shape[2]),
            p.idx,
            p.window,
            lane,
        )

    @role(1)
    @cute.jit
    def q_load(self, p: GeneralBwdParams, *, q: Producer, work: WorkCursor, me: Local):
        """Query-load role: stage stationary ``Q``, optional RoPE ``Qr``, and ``dO`` per work item."""
        while work.valid:
            it = self._item(p, work.item, me.lane)
            h = q.acquire()
            base = Int32(h.view(write=True).iterator.toint())
            load_query(p.q, it, base, me.lane, self.n, self.d)
            if cutlass.const_expr(self.r > 0):
                load_query(p.qr, it, base + self.ks * self.n * 128, me.lane, self.n, self.r)
            load_query(p.dout, it, base + self.qslabs * self.n * 128, me.lane, self.n, self.dv)
            publish_copy(h)
            work.advance()
        return q, work

    @role(range(4, 8))
    @cute.jit
    def gather(
        self, p: GeneralBwdParams, *, keys: Producer, values: Producer, ids: Producer, work: WorkCursor, me: Local
    ):
        """Gather role: publish 128 key tokens per block, stage full K/RoPE blocks, and stream V slabs."""
        gi = self.buffer("gather_idx")
        while work.valid:
            it = self._item(p, work.item, me.lane)
            for j in cutlass.range(it.blocks, unroll=1):
                self.gather_sync.sync()
                idx = block_token(p.idx, it, j, me.tid)
                gi[me.tid] = idx
                with ids.produce() as ih:
                    ih.view(write=True)[me.tid] = idx
                self.gather_sync.sync()
                kh = keys.acquire()
                kb = Int32(kh.view(write=True).iterator.toint())
                if j < it.sparse_blocks:
                    self._load_keys(p.sparse, it, gi, kb, me.tid)
                else:
                    self._load_keys(p.local, it, gi, kb, me.tid)
                publish_copy(kh)
                if cutlass.const_expr(not self.shared):
                    for slab in cutlass.range_constexpr(self.vs):
                        vh = values.acquire()
                        vb = Int32(vh.view(write=True).iterator.toint())
                        if j < it.sparse_blocks:
                            copy_slab(vb, me.tid, slab, self.dv, gi, p.sparse.v, it)
                        else:
                            copy_slab(vb, me.tid, slab, self.dv, gi, p.local.v, it)
                        publish_copy(vh)
            work.advance()
        return keys, values, ids, work

    @cute.jit
    def _load_keys(self, pool, it, gi, addr, tid):
        """Gather all 64-col latent key slabs and optional RoPE slabs for one 128-key block."""
        for slab in cutlass.range_constexpr(self.ks):
            copy_slab(addr + slab * 16384, tid, slab, self.d, gi, pool.k, it)
        for slab in cutlass.range_constexpr(self.rs):
            copy_slab(addr + (self.ks + slab) * 16384, tid, slab, self.r, gi, pool.r, it)

    @cute.jit
    def _dq_tiles(self, taddr, k, ds, first, issue, width: cutlass.Constexpr[int]):
        """Accumulate ``Kᵀ dS`` into TMEM ``DQ`` across 128-dim tiles (8 key steps of 16 keys)."""
        # K [128 keys, 64 dims] and its MN-major transpose have identical SW128 bytes.
        # LBO spans two slabs for 128 dims. For a lone 64-dim slab LBO=0 replicates it;
        # compute only drains the first 64 rows in that case.
        for dm in cutlass.range_constexpr(cdiv(width, 128)):
            lbo = 16384 if width - dm * 128 > 64 else 0
            a = smem_desc(k + dm * 32768, lbo, 1024, SWIZZLE_128B)
            b = smem_desc(ds, 16, 16 * self.n, self.sw)
            for step in cutlass.range_constexpr(8):
                tcgen05_mma_ss(
                    taddr + dm * self.n,
                    a + step * 128,
                    b + step * self.n * 2,
                    self.idq,
                    Boolean(not first) if step == 0 else Boolean(True),
                    issue,
                )

    @cute.jit
    def _dkv_slab(self, taddr, w, q, accumulate, issue):
        """Compute one ``[128 keys, 64 dims]`` ``dKV`` slab by contracting ``w`` with ``q`` across ``n`` heads."""
        a = smem_desc(w, 16, 16 * self.n, self.sw)
        b = smem_desc(q, self.n * 128, 1024, SWIZZLE_128B)
        for k in cutlass.range_constexpr(self.n // 16):
            tcgen05_mma_ss(taddr, a + k * 2, b + k * 128, self.idkv, accumulate if k == 0 else Boolean(True), issue)

    @role(0)
    @cute.jit
    def mma(
        self,
        p: GeneralBwdParams,
        *,
        q: Consumer,
        keys: Consumer,
        values: Consumer,
        scores: Producer,
        weights: Consumer,
        dkv: Producer,
        dq_ready: Producer,
        tmem: Tmem,
        work: WorkCursor,
        me: Local,
    ):
        """MMA role: issue ``S``/``dP`` scores, accumulate ``dQ`` across blocks, and stream ``dKV`` slabs."""
        issue = elect_one_lane()
        ts = Int32(tmem.ptr("S").toint())
        tdq = Int32(tmem.ptr("DQ").toint())
        tdkv = Int32(tmem.ptr("DKV", 0).toint())
        while work.valid:
            it = self._item(p, work.item, me.lane)
            qh = q.wait()
            sq = Int32(qh.view(read=True, by="umma").iterator.toint())
            sdo = sq + self.qslabs * self.n * 128
            dh = dq_ready.acquire()
            for j in cutlass.range(it.blocks, unroll=1):
                kh = keys.wait()
                sk = Int32(kh.view(read=True, by="umma").iterator.toint())
                with scores.produce():
                    for slab in cutlass.range_constexpr(self.qslabs):
                        _dot_slab(ts, sk + slab * 16384, sq + slab * self.n * 128, self.idot, Boolean(slab > 0), issue)
                    for slab in cutlass.range_constexpr(self.vs):
                        if cutlass.const_expr(self.shared):
                            _dot_slab(
                                ts + self.n,
                                sk + slab * 16384,
                                sdo + slab * self.n * 128,
                                self.idot,
                                Boolean(slab > 0),
                                issue,
                            )
                        else:
                            with values.consume() as vh:
                                sv = Int32(vh.view(read=True, by="umma").iterator.toint())
                                _dot_slab(
                                    ts + self.n, sv, sdo + slab * self.n * 128, self.idot, Boolean(slab > 0), issue
                                )
                wh = weights.wait()
                sp = Int32(wh.view("P", read=True, by="umma").iterator.toint())
                ds = Int32(wh.view("DS", read=True, by="umma").iterator.toint())
                self._dq_tiles(tdq, sk, ds, j == 0, issue, self.d)
                if cutlass.const_expr(self.r > 0):
                    self._dq_tiles(tdq + cdiv(self.d, 128) * self.n, sk + self.ks * 16384, ds, j == 0, issue, self.r)
                kh.release()
                if cutlass.const_expr(not self.shared):
                    for slab in cutlass.range_constexpr(self.vs):
                        with dkv.produce() as dvh:
                            self._dkv_slab(tdkv + dvh.index * 64, sp, sdo + slab * self.n * 128, Boolean(False), issue)
                for slab in cutlass.range_constexpr(self.qslabs):
                    with dkv.produce() as dkh:
                        addr = tdkv + dkh.index * 64
                        if cutlass.const_expr(self.shared and slab < self.ks):
                            self._dkv_slab(addr, sp, sdo + slab * self.n * 128, Boolean(False), issue)
                        self._dkv_slab(
                            addr, ds, sq + slab * self.n * 128, Boolean(self.shared and slab < self.ks), issue
                        )
                wh.release()
            qh.release()
            dh.commit()
            work.advance()
        return q, keys, values, scores, weights, dkv, dq_ready, work

    @cute.jit
    def _store_dq(self, out, addr, it, row, d: cutlass.Constexpr[int]):
        """Drain TMEM ``DQ`` tiles for ``row`` and store BF16 gradients for valid query heads."""
        for dm in cutlass.range(cdiv(d, 128), unroll=1):
            vals = tmem_row(addr + dm * self.n, row, self.n)
            # Unlike scores and dKV, we read dQ's registers before releasing the handle.
            cute.arch.fence_view_async_tmem_load()
            if dm * 128 + row < d:
                for h in cutlass.range_constexpr(self.n):
                    if h < it.heads:
                        out[it.batch, it.head + h, it.pos, dm * 128 + row] = BFloat16(vals[h])

    @cute.jit
    def _row_stats(self, p: GeneralBwdParams, it, head):
        coord = (it.batch, it.head + (head if head < it.heads else 0), it.pos)
        if cutlass.const_expr(self.has_bwd_stats):
            bwd_max, bwd_inv_sum = p.stats
            center, inv_sum = bwd_max[coord], bwd_inv_sum[coord]
        else:
            center, inv_sum = p.stats[coord], Float32(1)
        return center, inv_sum, p.delta[coord]

    @role(range(8, 12))
    @cute.jit
    def compute(
        self,
        p: GeneralBwdParams,
        *,
        ids: Consumer,
        scores: Consumer,
        weights: Producer,
        dq_ready: Consumer,
        tmem: Tmem,
        work: WorkCursor,
        me: Local,
    ):
        """Compute role: recover ``P`` and scaled ``dS`` from TMEM scores, then store ``dQ``/``dQr``."""
        row = me.tmem_row
        while work.valid:
            it = self._item(p, work.item, me.lane)
            stats0 = self._row_stats(p, it, me.lane)
            if cutlass.const_expr(self.n > 32):
                stats1 = self._row_stats(p, it, 32 + me.lane)
            for _ in cutlass.range(it.blocks, unroll=1):
                with ids.consume() as ih:
                    valid = ih.view(read=True)[row] >= 0
                with scores.consume():
                    s = tmem_row(tmem.ptr("S"), row, self.n)
                    dp = tmem_row(tmem.ptr("S") + self.n, row, self.n)
                with weights.produce() as wh:
                    swp = wh.view("P", write=True)
                    swds = wh.view("DS", write=True)
                    for h in cutlass.range_constexpr(self.n):
                        lane_center, lane_inv, lane_delta = stats0 if cutlass.const_expr(h < 32) else stats1
                        center = cute.arch.shuffle_sync(lane_center, h % 32)
                        delta = cute.arch.shuffle_sync(lane_delta, h % 32)
                        if cutlass.const_expr(self.has_bwd_stats):
                            inv_sum = cute.arch.shuffle_sync(lane_inv, h % 32)
                            active = inv_sum > Float32(0)
                            shift = (s[h] - center) * p.scale
                        else:
                            inv_sum = Float32(1)
                            active = (center > -Float32.inf) & (center < Float32.inf)
                            shift = s[h] * p.scale - center
                        prob = Float32(0)
                        grad = Float32(0)
                        if valid and h < it.heads and active:
                            prob = cute.math.exp2(cutlass.min(shift * LOG2_E, Float32(0.0)), fastmath=True) * inv_sum
                            grad = prob * (dp[h] - delta) * p.scale
                        swp[row, h] = BFloat16(prob)
                        swds[row, h] = BFloat16(grad)
            with dq_ready.consume():
                if it.blocks > 0:
                    self._store_dq(p.dq, tmem.ptr("DQ"), it, row, self.d)
                    if cutlass.const_expr(self.r > 0):
                        self._store_dq(p.dqr, tmem.ptr("DQ") + cdiv(self.d, 128) * self.n, it, row, self.r)
                else:
                    for h in cutlass.range_constexpr(self.n):
                        if h < it.heads:
                            for i in cutlass.range_constexpr(cdiv(self.d, 128)):
                                if i * 128 + row < self.d:
                                    p.dq[it.batch, it.head + h, it.pos, i * 128 + row] = BFloat16(0)
                            if cutlass.const_expr(self.r > 0):  # noqa: SIM102 - optional tensor is not traced
                                if row < self.r:
                                    p.dqr[it.batch, it.head + h, it.pos, row] = BFloat16(0)
            work.advance()
        return ids, scores, weights, dq_ready, work

    @cute.jit
    def _scatter_chunk(
        self, vals, base: Int64, dim: cutlass.Constexpr[int], slab: cutlass.Constexpr[int], idx, chain, has_dup, me
    ):
        """Transpose one ``[128 keys, 64 dims]`` ``dKV`` slab via ``epi`` SMEM and add into GMEM."""
        epi = self.buffer("epi")
        for grp in cutlass.range_constexpr(4):
            if me.warp == grp:
                # Adjacent lanes own different padded rows. Scalar column stores avoid
                # the slower register-to-SMEM vector copy across this transpose.
                for c in cutlass.range(64, unroll_full=True):
                    epi[me.lane, c] = vals[c]
            self.scatter_sync.sync()
            col = (me.tid & 15) * 4
            for i in cutlass.range_constexpr(4):
                row = i * 8 + (me.tid >> 4)
                key = idx[grp * 32 + row]
                owner, nxt = row, Int32(DUP_OWNER_MASK)
                if cutlass.const_expr(self.deterministic):  # noqa: SIM102 - no chain in non-det builds
                    if has_dup[grp]:
                        info = chain[grp * 32 + row]
                        owner = info & DUP_OWNER_MASK
                        nxt = info >> DUP_NEXT_SHIFT
                if key >= 0 and owner == row and slab * 64 + col < dim:
                    a, b, c, d = (epi[row, col + k] for k in range(4))
                    if cutlass.const_expr(self.deterministic):
                        while nxt < 32:
                            a += epi[nxt, col]
                            b += epi[nxt, col + 1]
                            c += epi[nxt, col + 2]
                            d += epi[nxt, col + 3]
                            nxt = chain[grp * 32 + nxt] >> DUP_NEXT_SHIFT
                    ptr = cute.make_ptr(
                        Float32,
                        base + (Int64(key) * dim + slab * 64 + col) * 4,
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    )
                    vec = cute.make_rmem_tensor((4,), Float32)
                    vec[0], vec[1], vec[2], vec[3] = a, b, c, d
                    cute.arch.red(ptr, vec.load().ir_value(), op="add", dtype=Float32, sem="relaxed", scope="gpu")
            if cutlass.const_expr(self.deterministic):
                cute.arch.fence_acq_rel_cta()
            self.scatter_sync.sync()

    @cute.jit
    def _accum_base(self, sparse, local, is_sparse, worker, it):
        """Return the 64-bit GMEM byte base of ``[worker, batch, kv]`` for the active pool."""
        # Workspace layouts are [worker,b,kv,t,d]. Only their first three strides vary
        # across pools; (t,d) is contiguous, including at zero sequence length.
        sp = (
            Int64(sparse.iterator.toint())
            + (worker * sparse.stride[0] + Int64(it.batch) * sparse.stride[1] + Int64(it.kv) * sparse.stride[2]) * 4
        )
        lp = (
            Int64(local.iterator.toint())
            + (worker * local.stride[0] + Int64(it.batch) * local.stride[1] + Int64(it.kv) * local.stride[2]) * 4
        )
        return sp if is_sparse else lp

    @role(range(12, 16))
    @cute.jit
    def scatter(self, p: GeneralBwdParams, *, ids: Consumer, dkv: Consumer, tmem: Tmem, work: WorkCursor, me: Local):
        """Scatter role: build optional duplicate chains and accumulate TMEM ``dKV`` slabs into workspaces."""
        worker = Int64(p.work.first_unit()) if cutlass.const_expr(self.deterministic) else Int64(0)
        chain = self.buffer("chain") if cutlass.const_expr(self.deterministic) else None
        flags = self.buffer("flags") if cutlass.const_expr(self.deterministic) else None
        while work.valid:
            it = self._item(p, work.item, me.lane)
            for j in cutlass.range(it.blocks, unroll=1):
                with ids.consume() as ih:
                    idx = ih.view(read=True)
                    sparse = j < it.sparse_blocks
                    dup = cute.make_rmem_tensor((4,), Int32)
                    dup.fill(Int32(0))
                    if cutlass.const_expr(self.deterministic):  # noqa: SIM102 - no chain in non-det builds
                        if sparse:
                            for g in cutlass.range_constexpr(4):
                                si = cute.local_tile(idx, (32,), (g,))
                                # Each warp tests the same 32-key group. The branch is uniform
                                # across the entire role, including the raw chain-builder barrier.
                                key = si[me.lane]
                                matches = cute.arch.match_sync(-1, key)
                                if cute.arch.vote_any_sync((key >= 0) & (cute.arch.popc(matches) > 1)):
                                    sc = cute.local_tile(chain, (32,), (g,))
                                    tcgen05_before_thread_sync()
                                    dup[g] = build_smem_dup_chain(si, sc, flags, 32, me.tid, self.scatter_sync)
                                    tcgen05_after_thread_sync()
                    base_k = self._accum_base(p.sparse.dk, p.local.dk, sparse, worker, it)
                    if cutlass.const_expr(not self.shared):
                        base_v = self._accum_base(p.sparse.dv, p.local.dv, sparse, worker, it)
                        for slab in cutlass.range_constexpr(self.vs):
                            with dkv.consume() as vh:
                                vals = tmem_row(tmem.ptr("DKV", 0) + vh.index * 64, me.tmem_row, 64)
                            self._scatter_chunk(vals, base_v, self.dv, slab, idx, chain, dup, me)
                    for slab in cutlass.range_constexpr(self.ks):
                        with dkv.consume() as kh:
                            vals = tmem_row(tmem.ptr("DKV", 0) + kh.index * 64, me.tmem_row, 64)
                        self._scatter_chunk(vals, base_k, self.d, slab, idx, chain, dup, me)
                    if cutlass.const_expr(self.r > 0):
                        base_r = self._accum_base(p.sparse.dr, p.local.dr, sparse, worker, it)
                        for slab in cutlass.range_constexpr(self.rs):
                            with dkv.consume() as rh:
                                vals = tmem_row(tmem.ptr("DKV", 0) + rh.index * 64, me.tmem_row, 64)
                            self._scatter_chunk(vals, base_r, self.r, slab, idx, chain, dup, me)
            work.advance()
        return ids, dkv, work

    @cute.jit
    def __call__(
        self,
        q,
        qr,
        dout,
        stats,
        delta,
        dq,
        dqr,
        k,
        v,
        r,
        dk,
        dv,
        dr,
        lk,
        lv,
        lr,
        dlk,
        dlv,
        dlr,
        idx,
        cuq,
        cuk,
        nseq: Int32,
        window: Int32,
        scale: Float32,
        max_ctas: Int32,
        stream: cuda.CUstream,
    ):
        """Bind the persistent work stream and launch ``SparseGeneralBwdKernel`` on ``stream``."""
        b, h, s, _ = q.shape
        group = Int32(h) // Int32(k.shape[1])
        nt = cute.ceil_div(group, self.n)
        bound = self.work.bind((Int32(s) * nt, Int32(k.shape[1]), Int32(b)), None, max_ctas)
        self.kernel.set_name_prefix("wd_sparse_general_bwd_det" if self.deterministic else "wd_sparse_general_bwd")
        self.kernel(
            GeneralBwdParams(
                q,
                qr,
                dout,
                stats,
                delta,
                dq,
                dqr,
                PoolViews(k, v, r, dk, dv, dr),
                PoolViews(lk, lv, lr, dlk, dlv, dlr),
                idx,
                cuq,
                cuk,
                nseq,
                window,
                group,
                nt,
                scale,
                bound,
            ),
        ).launch(**self.launch_config(bound), stream=stream)

    @cute.kernel
    def kernel(self, p: GeneralBwdParams):
        """Define SMEM ring and scratch layouts and dispatch the five warp-specialized roles."""
        weights = make_gather_smem_layout(BFloat16, 128, self.n, 1)
        layouts = {
            "Q": cute.make_layout((self.n * 64 * (self.qslabs + self.vs), 1)),
            "K": cute.make_layout((128 * 64 * self.qslabs, self.k_stages)),
            "Idx": cute.make_layout((128, 2)),
            "DS": weights,
            "P": weights,
            "gather_idx": cute.make_layout((128,)),
            # TMEM gives each lane one row. Pitch coprime to 32 spreads warp stores across banks.
            "epi": cute.make_layout((32, 64), stride=(65, 1)),
        }
        if cutlass.const_expr(not self.shared):
            layouts["V"] = cute.make_layout((128 * 64, self.v_stages))
        if cutlass.const_expr(self.deterministic):
            layouts["chain"] = cute.make_layout((128,))
            layouts["flags"] = cute.make_layout((4,))
        self.begin_roles(work=p.work, layouts=layouts)
        self.run_roles(p)


@jit_cache
def compile_sparse_general_bwd(op: SparseGeneralBwdKernel):
    """Compile the fused backward kernel once per static tile/feature/index configuration."""
    d, dv, r, shared = op.d, op.dv, op.r, op.shared

    def feature(width):
        return make_fake_strided_tensor(BFloat16, (*(cute.sym_int() for _ in range(3)), width), stride_divisibility=8)

    def accum(width):
        return make_fake_strided_tensor(Float32, (*(cute.sym_int() for _ in range(4)), width), stride_divisibility=4)

    def pool():
        return (
            feature(d),
            None if shared else feature(dv),
            feature(r) if r else None,
            accum(d),
            None if shared else accum(dv),
            accum(r) if r else None,
        )

    def row():
        return make_fake_strided_tensor(Float32, tuple(cute.sym_int() for _ in range(3)), contiguous_dim=None)

    idx_shape = tuple(cute.sym_int() for _ in range(4 if op.routed else 3))
    idx = make_fake_strided_tensor(op.idx_dtype, idx_shape, contiguous_dim=None)
    cu = make_fake_strided_tensor(Int32, (cute.sym_int(),))
    return compile_tvm_ffi(
        op,
        feature(d),
        feature(r) if r else None,
        feature(dv),
        (row(), row()) if op.has_bwd_stats else row(),
        row(),
        feature(d),
        feature(r) if r else None,
        *pool(),
        *pool(),
        idx,
        cu,
        cu,
        Int32(0),
        Int32(0),
        Float32(1),
        Int32(1),
        name="wd_sparse_general_bwd",
        opt_level=2,
        gpu_arch=get_compile_target().gpu_arch,
    )


def _validate_general_inputs(
    query: Tensor,
    local_kv: Tensor | None,
    sparse_kv: Tensor,
    kv_indices: Tensor,
    attention_sink: Tensor | None,
    sliding_window_size: int,
    cu_seqlens: Tensor | None,
    cu_seqlens_k: Tensor | None,
    query_rope: Tensor | None,
    sparse_rope: Tensor | None,
    local_rope: Tensor | None,
    local_v: Tensor | None,
    sparse_v: Tensor | None,
    scale: float | None,
) -> tuple[float, Tensor]:
    """Validate backward operands and return the effective scale and canonical index rows."""
    # Host-only validation: keep the dispatch layer out of the static compile-key scan.
    validate_inputs = importlib.import_module("..api", __package__)._validate_inputs

    for feature in (query, sparse_kv, local_kv, sparse_v, local_v, query_rope, sparse_rope, local_rope):
        if feature is not None and feature.dtype != torch.bfloat16:
            raise ValueError(f"native general gather_attn requires bfloat16 Q/K/V/RoPE, got {feature.dtype}")
    routes = validate_inputs(
        query,
        local_kv,
        sparse_kv,
        kv_indices,
        attention_sink,
        sliding_window_size,
        cu_seqlens,
        cu_seqlens_k,
        local_v,
        sparse_v,
        allow_empty_work=True,
    )
    d = query.shape[-1]
    dv = d if sparse_v is None else sparse_v.shape[-1]
    r = 0 if query_rope is None else query_rope.shape[-1]
    if not 0 < dv <= d <= 256 or not 0 <= r <= 128 or any(w % 16 for w in (d, dv, r)):
        raise ValueError("native general gather_attn requires 16-aligned widths, 0 < Dv <= D <= 256 and R <= 128")
    for latent, rope in ((query, query_rope), (sparse_kv, sparse_rope), (local_kv, local_rope)):
        if (rope is not None) != (latent is not None and query_rope is not None):
            raise ValueError("RoPE must be present for every supplied key and query, or absent for all")
        if rope is not None and (rope.shape != (*latent.shape[:-1], r) or rope.device != query.device):
            raise ValueError("RoPE features must match their associated tensor's batch, heads, tokens and device")
    if query_rope is not None and scale is None:
        raise ValueError("paired attention inputs require an explicit model scale")
    if scale is not None and not scale > 0:
        raise ValueError("scale must be greater than 0")
    return (d**-0.5 if scale is None else scale), routes.indices


def sparse_general_bwd(
    query: Tensor,
    local_kv: Tensor | None,
    sparse_kv: Tensor,
    kv_indices: Tensor,
    output: Tensor,
    lse: Tensor,
    grad_output: Tensor,
    attention_sink: Tensor | None = None,
    *,
    sliding_window_size: int = 0,
    cu_seqlens: Tensor | None = None,
    cu_seqlens_k: Tensor | None = None,
    scale: float | None = None,
    query_rope: Tensor | None = None,
    sparse_rope: Tensor | None = None,
    local_rope: Tensor | None = None,
    local_v: Tensor | None = None,
    sparse_v: Tensor | None = None,
    bwd_max: Tensor | None = None,
    bwd_inv_sum: Tensor | None = None,
    checked: bool = False,
    deterministic: bool = False,
):
    """Return gradients of (query, local/sparse K, sink, Q/S/L RoPE, local/sparse V) for a saved forward.

    Supply both FP32 ``[B, H, Sq]`` stats to recover probabilities without subtracting a rounded LSE.
    ``bwd_max`` is the unscaled maximum over valid sparse and window keys, excluding the sink.
    ``bwd_inv_sum`` is the reciprocal sum of exponentials centered at that maximum, counting duplicates
    and including the sink relative to the FP32-rounded scaled maximum. Empty rows use ``(-inf, 0)``.
    Without the pair, both kernels use the saved natural-log ``lse`` as before.

    If both values are their keys (or omitted), the key gradients include the value contribution and
    the value gradient slots are ``None``. Distinct tensor views still get separate gradients.
    """
    scale, kv_indices = _validate_general_inputs(
        query,
        local_kv,
        sparse_kv,
        kv_indices,
        attention_sink,
        sliding_window_size,
        cu_seqlens,
        cu_seqlens_k,
        query_rope,
        sparse_rope,
        local_rope,
        local_v,
        sparse_v,
        scale,
    )
    if query.device.type != "cuda" or not runs_sm100_kernels(torch.cuda.get_device_capability(query.device)):
        raise ValueError(f"sparse_general_bwd requires {SM100_KERNELS_REQUIREMENT}")
    b, h, sq, d = query.shape
    kv = sparse_kv.shape[1]
    shared = v_is_k(local_kv, sparse_kv, local_v, sparse_v)
    if shared:
        local_v = sparse_v = None
    dv = d if shared else sparse_v.shape[-1]
    r = query_rope.shape[-1] if query_rope is not None else 0
    for name, tensor in (("output", output), ("grad_output", grad_output)):
        if tensor.dtype != torch.bfloat16 or tensor.shape != (b, h, sq, dv) or tensor.device != query.device:
            raise ValueError(f"{name} must be bfloat16 with shape {(b, h, sq, dv)} on {query.device}")
    has_bwd_stats = bwd_max is not None
    if has_bwd_stats != (bwd_inv_sum is not None):
        raise ValueError("bwd_max and bwd_inv_sum must both be provided or both None")
    rows = (("lse", lse),)
    if has_bwd_stats:
        rows += (("bwd_max", bwd_max), ("bwd_inv_sum", bwd_inv_sum))
    for name, stat in rows:
        if stat is None or stat.dtype != torch.float32 or stat.shape != (b, h, sq) or stat.device != query.device:
            raise ValueError(f"{name} must be float32 with shape {(b, h, sq)} on {query.device}")
    sliding_window_size = min(sliding_window_size, sq)
    if not b * h * sq or not (kv_indices.shape[-1] and sparse_kv.shape[2] or sliding_window_size):
        operands = (query, local_kv, sparse_kv, attention_sink, query_rope, sparse_rope, local_rope, local_v, sparse_v)
        return tuple(x.new_zeros(x.shape) if x is not None else None for x in operands)
    deterministic = deterministic or torch.are_deterministic_algorithms_enabled()
    n = min(64, max(16, next_pow2(h // kv)))
    k_stages, v_stages = _kv_stages(d, dv, r, n, shared)
    if k_stages < 1 or not shared and v_stages < 1:
        n //= 2
    # Fold head tiles into the ascending query axis so two head tiles of one KV head
    # never race on the same worker slice. No private-slice multiplier for batch or KV heads.
    props = get_device_properties(query.device)
    sms = props.multi_processor_count
    kv_inputs = (sparse_kv, sparse_v, sparse_rope, local_kv, local_v, local_rope)
    sparse_inputs = (sparse_kv, sparse_v, sparse_rope if r else None)
    local_inputs = (local_kv, local_v, local_rope if r else None) if sliding_window_size else (None,) * 3
    active_inputs = (*sparse_inputs, *local_inputs)
    workers = (
        choose_det_num_workers(
            sq * cdiv(h // kv, n),
            max(1, sms // (b * kv)),
            sum(x.numel() for x in active_inputs if x is not None),
            workspace_budget_bytes=min(4 << 30, props.total_memory // 32),
        )
        if deterministic
        else 1
    )

    def workspace(x):
        return torch.zeros((workers, *x.shape), dtype=torch.float32, device=query.device) if x is not None else None

    acc = tuple(workspace(x) for x in active_inputs)
    delta = torch.empty((b, h, sq), dtype=torch.float32, device=query.device)
    part = torch.empty_like(delta) if attention_sink is not None else None
    sink_type = cute_dtype(attention_sink.dtype).cute_type if attention_sink is not None else None
    idx_type = Int32 if kv_indices.dtype == torch.int32 else Int64
    cuq = cu_seqlens if cu_seqlens is not None else kv_indices.new_empty(1, dtype=torch.int32)
    cuk = cu_seqlens_k if cu_seqlens_k is not None else cuq
    centered_sink = has_bwd_stats and attention_sink is not None
    preprocess_op = SparseBwdPreprocessKernel.get_or_build(dv, sink_type, has_bwd_stats=centered_sink, checked=checked)
    bwd_op = SparseGeneralBwdKernel.get_or_build(
        d,
        dv,
        r,
        n,
        shared,
        deterministic,
        idx_type,
        has_bwd_stats=has_bwd_stats,
        routed=kv_indices.ndim == 4,
        checked=checked,
    )
    with compile_target_scope(detect_compile_target(query.device.index)):
        preprocess_fn = compile_sparse_bwd_preprocess(preprocess_op)
        fn = compile_sparse_general_bwd(bwd_op)
    with initialized_cuda_device(query):
        sink_stats = (bwd_max, bwd_inv_sum, scale) if centered_sink else lse
        preprocess_fn(output, grad_output, sink_stats, delta, attention_sink, part, cuq)
        dsink = part.sum(dim=(0, 2)).to(attention_sink.dtype) if part is not None else None
        dq = torch.empty_like(query, memory_format=torch.contiguous_format)
        dqr = torch.empty_like(query_rope, memory_format=torch.contiguous_format) if query_rope is not None else None
        sparse_args = (*map(ensure_16b_aligned, sparse_inputs), *acc[:3])
        # W=0 never reads the local pool, but uses the same compiled ABI as W>0.
        local_args = (*map(ensure_16b_aligned, local_inputs), *acc[3:]) if sliding_window_size else sparse_args
        fn(
            ensure_16b_aligned(query),
            ensure_16b_aligned(query_rope) if r else None,
            ensure_16b_aligned(grad_output),
            (bwd_max, bwd_inv_sum) if has_bwd_stats else lse,
            delta,
            dq,
            dqr if r else None,
            *sparse_args,
            *local_args,
            kv_indices,
            cuq,
            cuk,
            0 if cu_seqlens is None else cuq.numel() - 1,
            sliding_window_size,
            scale,
            workers if deterministic else sms,
        )

        def finish(a, original):
            if a is None:
                return original.new_zeros(original.shape) if original is not None else None
            if workers == 1:
                return a[0].to(query.dtype)
            out = torch.empty(a.shape[1:], dtype=query.dtype, device=query.device)
            return reduce_deterministic_accum(a, out, checked=checked)

        dsk, dsv, dsr, dlk, dlv, dlr = map(finish, acc, kv_inputs)
    return dq, dlk, dsk, dsink, dqr, dsr, dlr, dlv, dsv
