"""Shared Swap-AB ``tcgen05`` sparse attention forward base on SM100-family GPUs.

``S^T = K Q^T`` and ``O^T = V^T P^T`` put 128 gathered key entries on MMA M and up to 64 query
heads sharing one KV head on N, so small head groups still fill the 128-row MMA.

Roles (9 warps by default; 12 warps padded to 3 warpgroups with ``setmaxnreg`` at ``N = 64``)::

    warps 0-3         softmax  S -> P (bf16, SMEM), running max/sum, O rescale, epilogue (256 regs at N=64)
    warp 4            mma      QK(j + 1) then PV(j): S^T = K Q^T, O^T += V^T P^T (72 regs at N=64; 5-7 idle)
    warps 5-8 (8-11)  gather   subclass-defined: resolves entries and cp.async-fills Q/K/V subtiles (168 regs at N=64)

Channels (one item per CTA)::

    q      Ring(1)       gather -cp.async-> mma           Q (N heads x total_k_dim) in sQ
    k      Ring(n_k)     gather -cp.async-> mma           (128 entries x 64 dims) K subtiles
    v      Ring(n_v)     gather -cp.async-> mma           (128 dims x 64 entries) V^T subtiles
    mask   Ring(4)       gather -> softmax                one validity word per entry
    s      Ring(2)       mma -UMMA-> softmax              S^T in TMEM
    p      Ring(2)       softmax -> mma                   P^T in SMEM (smem_async fence)
    o      Ring(1)       mma -UMMA-> softmax              O^T in TMEM; softmax rescales O(j - 1)
                                                          before releasing it to PV(j)

The gather issues K(0), then K(j + 1) followed by V(j), the order in which the MMA warp consumes
them, so neither ring can stall the other. Each gather thread's ``cp.async.mbarrier.arrive.noinc``
is its arrival on the 128-thread full barrier (``commit(signal=False)``), and the MMA warp issues
``fence.proxy.async.shared::cta`` after each full wait and before its MMAs read the stage.

Scores, maxima, sinks and split statistics stay in scaled natural-logit units; only a centered
difference such as ``score - max`` is multiplied by ``log2(e)`` before ``exp2``.
"""

from __future__ import annotations

import functools
import math

import cutlass
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass import Float32, Int32, Int64, cute
from cutlass.cute.nvgpu import OperandMajorMode, tcgen05

from attn_gym._backends.cute.utils import cute_dtype
from attn_gym.sparse._warpdrive_routing import TILE_K, TILE_M, tile_hq_for
from attn_gym.warpdrive import (
    Consumer,
    Local,
    NamedBarrier,
    OneShot,
    Producer,
    Ring,
    RoleConfig,
    SmemPlan,
    StageView,
    Threads,
    Tmem,
    TmemPlan,
    Umma,
    WarpSpecialized,
    WorkCursor,
    WorkStream,
    role,
)
from attn_gym.warpdrive.cache import make_fake_strided_tensor
from attn_gym.warpdrive.compat import SmemAllocator
from attn_gym.warpdrive.primitives.gather_copy import cp_async_16b

LOG2_E = math.log2(math.e)
LN2 = math.log(2.0)
MMA_K = 16
S_STAGES = 2
P_STAGES = 2
MASK_STAGES = 4
OFFSET_BUFFERS = 3  # V(j) reads block j's offsets/addresses while block j + 1 resolves
SOFTMAX_WARPS = range(4)
MMA_WARP = 4
GATHER_WARPS = range(5, 9)
GATHER_WARPS_G64 = range(8, 12)  # warpgroup-aligned placement for N=64 setmaxnreg budgets

warp_reduce_max = functools.partial(cute.arch.warp_redux_sync, kind="fmax", nan=True)


@functools.lru_cache(maxsize=64)
def kv_stage_plan(group: int, total_k_dim: int, head_dim_v: int, *, addr_arrays: int = 2) -> tuple[int, int, int]:
    """``(K stages, V stages, resident CTAs per SM)`` of 16 KiB stages filling SMEM.

    When half of SMEM still holds four stages, size for two resident CTAs so one CTA's gather
    overlaps the other's softmax.
    """
    n, stage = tile_hq_for(group), TILE_M * TILE_K * 2
    k_tiles = total_k_dim // TILE_K
    per_block = k_tiles + -(-head_dim_v // TILE_M) * (TILE_M // TILE_K)
    fixed = n * total_k_dim * 2 + P_STAGES * n * TILE_M * 2 + MASK_STAGES * TILE_M * 4
    fixed += addr_arrays * OFFSET_BUFFERS * TILE_M * 8 + 11 * n * 4 + 4096
    capacity = SmemAllocator.capacity_in_bytes("sm_100")
    total, ctas = min((capacity - fixed) // stage, 2 * per_block), 1
    half = (capacity // 2 - 1024 - fixed) // stage
    if half >= 4:
        total, ctas = min(half, 2 * per_block), 2
    if total < 4:
        raise ValueError(f"total_k_dim={total_k_dim} with {n} heads leaves {total} K/V stages")
    n_k = min(max(2, total * k_tiles // per_block), total - 2)
    return n_k, total - n_k, ctas


def strided_fake(dtype, shape, *, contiguous: bool = True, divisibility: int = 1):
    """Fake strided tensor helper for TVM-FFI compilation."""
    return make_fake_strided_tensor(
        dtype, shape, contiguous_dim=-1 if contiguous else None, stride_divisibility=divisibility
    )


def compact_fake(dtype, shape):
    """Fake row-major compact tensor helper for TVM-FFI compilation."""
    return cute.runtime.make_fake_compact_tensor(
        dtype, shape, stride_order=tuple(reversed(range(len(shape)))), assumed_align=16, use_32bit_stride=False
    )


@cute.jit
def finalize_row_stats(
    row_max: Float32, total: Float32, sink: Float32, *, has_sink: cutlass.Constexpr[bool]
) -> tuple[Float32, Float32]:
    """Return ``(inv_denom, lse)`` in natural-logit units, preserving empty-row and ``+inf`` sink bits."""
    inv = Float32(0.0)
    lse = -Float32.inf
    if cutlass.const_expr(has_sink):
        if total == Float32(0.0):
            # Empty row (no blocks or all masked): zero output, preserve exact sink bits (-0.0, +/-inf).
            lse = sink
        elif sink == Float32.inf:
            # +inf sink dominates all finite keys without inf - inf -> NaN.
            lse = Float32.inf
        else:
            final = cutlass.max(row_max, sink)
            alpha = cute.math.exp2((row_max - final) * LOG2_E, fastmath=True)
            denom = total * alpha + cute.math.exp2((sink - final) * LOG2_E, fastmath=True)
            if denom > Float32(0.0):
                inv = alpha * cute.arch.rcp_approx(denom)
                lse = final + cute.math.log2(denom, fastmath=True) * LN2
    elif total > Float32(0.0):
        inv = cute.arch.rcp_approx(total)
        lse = row_max + cute.math.log2(total, fastmath=True) * LN2
    return inv, lse


class SwapABSparseFwdBase(WarpSpecialized):
    """Shared Swap-AB ``tcgen05`` sparse attention forward base (MMA, softmax, epilogue, rings).

    Partitioning:
        - **Grid**: 3D ``OneShot`` over ``(rows, kv_heads * head_blocks, num_splits)``; one CTA
          computes one query row, one KV head's block of ``N = tile_hq_for(group)`` query heads,
          and one split's sequence of ``TILE_M = 128``-entry key blocks.
        - **MMA tiles**: ``S^T = K Q^T`` of ``(128, N)`` over ``k_tiles = total_k_dim // 64``
          subtiles; ``O^T += V^T P^T`` over ``d_tiles = ceil(head_dim_v / 128)`` output tiles.
        - **Roles**: 9 warps by default (``softmax`` 0-3, ``mma`` 4, ``gather`` 5-8); at
          ``N = 64``, pads to 12 warps with warpgroup-aligned ``setmaxnreg`` budgets
          (``256 / 72 / 168`` on warps ``0-3 / 4 / 8-11``) and tiles the ``O`` rescale into
          ``4 x 16`` columns so softmax compiles with zero register spills.

    Subclasses call :meth:`init_swapab_9warp` from ``__init__`` and implement ``row_work`` and
    the ``gather`` role (decorated with ``@role(warps=GATHER_WARPS)``).
    """

    def init_swapab_9warp(
        self,
        group: int,
        total_k_dim: int,
        head_dim_v: int,
        *,
        addr_arrays: int = 2,
        split: bool = False,
        sink_dtype: str | None = None,
        return_lse: bool = False,
    ) -> None:
        """Configure tile geometry, SMEM/TMEM plans, rings, work stream, and N=64 role budgets."""
        self.group = group
        self.head_dim_v = head_dim_v
        self.split = split
        self.sink_dtype = None if sink_dtype is None else cute_dtype(sink_dtype).name
        self.return_lse = return_lse
        self.n = tile_hq_for(group)
        self.head_blocks = -(-group // self.n)
        self.k_tiles = total_k_dim // TILE_K
        self.d_tiles = -(-head_dim_v // TILE_M)  # O tiles; D_v = 64 zero-pads to one tile
        n_k, n_v, _ = kv_stage_plan(group, total_k_dim, head_dim_v, addr_arrays=addr_arrays)
        self.kv_stages = (n_k, n_v)
        if self.n == 64:
            # 12 warps (3 warpgroups, 168 default regs -> 504 warpgroup-regs pool): 256 + 72 + 168 = 496 <= 504.
            self.roles = {
                "softmax": RoleConfig(warps=SOFTMAX_WARPS, regs=256),
                "mma": RoleConfig(warps=MMA_WARP, regs=72),
                "gather": RoleConfig(warps=GATHER_WARPS_G64, regs=168),
            }
        bf16 = cutlass.BFloat16
        self.smem_plan = SmemPlan()
        p_buf = self.smem_plan.buffer("P", bf16, align=1024)
        self.smem_plan.buffer("Q", bf16, align=1024)
        k_buf = self.smem_plan.buffer("K", bf16, align=1024)
        v_buf = self.smem_plan.buffer("V", bf16, align=1024)
        mask_buf = self.smem_plan.buffer("Valid", Int32)
        # Generic cp.async writers drain their copy group and emit warpdrive's smem_async
        # commit fence before arriving on each Q/K/V full barrier.
        self.q = Ring(1, Threads, Umma, commit_fence="smem_async")
        self.k = Ring(n_k, Threads, Umma, buffer=k_buf)
        self.v = Ring(n_v, Threads, Umma, buffer=v_buf)
        self.mask = Ring(MASK_STAGES, Threads, Threads, buffer=mask_buf)
        self.s = Ring(S_STAGES, Umma, Threads, release_fence="tmem_load")
        self.p = Ring(P_STAGES, Threads, Umma, buffer=p_buf)  # derived smem_async commit fence
        self.o = Ring(1, Umma, Threads, release_fence="tmem_store")
        self.gather_sync = NamedBarrier(threads=128)
        self.softmax_sync = NamedBarrier(threads=128)
        self.tmem_plan = TmemPlan().region("S", self.n, S_STAGES).region("O", self.d_tiles * self.n, 1)
        _ = self.tmem_plan.alloc_cols  # raises past 512 columns
        self.work = WorkStream(schedule=OneShot(grid="3d"))

    @cute.jit
    def make_mmas_and_layouts(self):
        """Construct ``(mma_qk, mma_pv, sQ_layout, sK_layout, sV_layout, sP_layout)``."""
        bf16 = cutlass.BFloat16
        n = self.n
        one = tcgen05.CtaGroup.ONE
        major = OperandMajorMode
        # QK: K and Q both K-major (head_dim contiguous). PV reduces over entries, contiguous
        # in neither V nor P: both MN-major.
        mma_qk = sm100_utils.make_trivial_tiled_mma(bf16, bf16, major.K, major.K, Float32, one, (TILE_M, n))
        mma_pv = sm100_utils.make_trivial_tiled_mma(bf16, bf16, major.MN, major.MN, Float32, one, (TILE_M, n))
        tiler = (TILE_M, n, TILE_K)
        n_k, n_v = self.kv_stages
        sQ_layout = sm100_utils.make_smem_layout_b(mma_qk, tiler, bf16, self.k_tiles)
        sK_layout = sm100_utils.make_smem_layout_a(mma_qk, tiler, bf16, n_k)
        sV_layout = sm100_utils.make_smem_layout_a(mma_pv, tiler, bf16, n_v)
        sP_layout = sm100_utils.make_smem_layout_b(mma_pv, (None, n, TILE_M), bf16, P_STAGES)
        return mma_qk, mma_pv, sQ_layout, sK_layout, sV_layout, sP_layout

    @cute.jit
    def begin_swapab_smem(self, bound, sQ_layout, sK_layout, sV_layout, sP_layout):
        """Initialize roles and allocate the shared softmax/stats SMEM buffers."""
        layouts = {
            "P": sP_layout,
            "Q": sQ_layout,
            "K": sK_layout,
            "V": sV_layout,
            "Valid": cute.make_layout((TILE_M, MASK_STAGES)),
        }
        smem = self.begin_roles(work=bound, layouts=layouts)
        n = self.n
        f32_vec = cute.make_layout((n,))
        shared = {
            "sQ": self.buffer("Q"),
            "sK": self.buffer("K"),
            "sV": self.buffer("V"),
            "sP": self.buffer("P"),
            "sValid": self.buffer("Valid"),
            "sBlockMax": smem.allocate_tensor(Float32, cute.make_layout((4, n), stride=(n, 1)), 16),
            "sRowSum": smem.allocate_tensor(Float32, cute.make_layout((4, n), stride=(n, 1)), 16),
            "sMax": smem.allocate_tensor(Float32, f32_vec, 16),
            "sMaxSafe": smem.allocate_tensor(Float32, f32_vec, 16),
            "sAlpha": smem.allocate_tensor(Float32, f32_vec, 16),
        }
        return smem, shared

    # ------------------------------------------------------------------ gather helpers

    @cute.jit
    def load_q_slab(
        self,
        query: cute.Tensor,
        w,
        t: Int32,
        sQ_base: Int32,
        *,
        dim_width: cutlass.Constexpr[int],
        k_tiles_offset: cutlass.Constexpr[int] = 0,
    ):
        """cp.async a query (or query_rope) slab into sQ's K-major SW128 subtiles; zero past ``w.heads``."""
        chunks_per_head = dim_width // 8
        q_base = Int64(query.iterator.toint())
        for i in cutlass.range_constexpr(self.n * chunks_per_head // 128):
            idx = t + 128 * i
            h = idx // chunks_per_head
            c = idx - h * chunks_per_head
            kt = k_tiles_offset + c // 8
            col = c - (c // 8) * 8
            valid = h < w.heads
            head = w.head0
            if valid:
                head = w.head0 + h
            off = Int64(query.layout((w.row, head, c * 8)))
            dst = sQ_base + kt * (self.n * 128) + h * 128 + ((col ^ (h & 7)) << 4)
            cp_async_16b(dst, q_base + off * 2, valid)

    @cute.jit
    def publish(self, handle):
        """Drain this thread's cp.async fills and commit with warpdrive's smem_async fence."""
        cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(0)
        handle.commit()

    # ------------------------------------------------------------------ MMA

    def tmem_tensors(self, params, tmem):
        """(S, O) TMEM tensors: ((128, N), 1, 1, stage) and ((128, N), 1, 1, d tile)."""
        thr_qk = params.mma_qk.get_slice(0)
        acc_shape = thr_qk.partition_shape_C((TILE_M, self.n))
        s_frag = thr_qk.make_fragment_C(cute.append(acc_shape, S_STAGES))
        o_frag = params.mma_pv.get_slice(0).make_fragment_C(cute.append(acc_shape, self.d_tiles))
        return (
            cute.make_tensor(tmem.ptr("S", 0), s_frag.layout),
            cute.make_tensor(tmem.ptr("O", 0), o_frag.layout),
        )

    @role(warps=MMA_WARP)
    @cute.jit
    def mma(
        self,
        params,
        *,
        q: Consumer,
        k: Consumer,
        v: Consumer,
        s: Producer,
        p: Consumer,
        o: Producer,
        work: WorkCursor,
        tmem: Tmem,
        me: Local,
    ):
        """Issue ``QK(j + 1)`` ahead of ``PV(j)`` into TMEM ``S`` and ``O`` for each work item."""
        mma_qk, mma_pv = params.mma_qk, params.mma_pv
        qk_atom = cute.make_mma_atom(mma_qk.op)
        pv_atom = cute.make_mma_atom(mma_pv.op)
        tCrQ = mma_qk.make_fragment_B(params.sQ)
        k = k.views(K=StageView(mma_qk.make_fragment_A(params.sK), axis=3))
        v = v.views(V=StageView(mma_pv.make_fragment_A(params.sV), axis=3))
        p = p.views(P=StageView(mma_pv.make_fragment_B(params.sP), axis=3))
        tStS, tOtO = self.tmem_tensors(params, tmem)
        k_blocks = TILE_K // MMA_K
        while work.valid:
            w = self.row_work(params, work.item, me.lane)
            if w.n_blocks > 0:
                qh = q.wait()
                k, s = self.issue_qk(qk_atom, tCrQ, tStS, k, s, k_blocks)
                for j in cutlass.range(w.n_blocks, unroll=1):
                    if j + 1 < w.n_blocks:
                        k, s = self.issue_qk(qk_atom, tCrQ, tStS, k, s, k_blocks)
                    ph = p.wait()
                    oh = o.acquire()
                    for dt in cutlass.range_constexpr(self.d_tiles):
                        acc = tOtO[None, None, None, dt]
                        for half in cutlass.range_constexpr(TILE_M // TILE_K):
                            vh = v.wait()
                            for i in cutlass.range_constexpr(k_blocks):
                                if cutlass.const_expr(half == 0 and i == 0):
                                    pv_atom.set(tcgen05.Field.ACCUMULATE, j > 0)
                                cute.gemm(
                                    pv_atom,
                                    acc,
                                    vh.view("V", None, None, i),
                                    ph.view("P", None, None, half * k_blocks + i),
                                    acc,
                                )
                                pv_atom.set(tcgen05.Field.ACCUMULATE, True)
                            vh.release()
                    ph.release()
                    oh.commit()
                qh.release()
            else:
                with o.produce():  # the epilogue's O epoch, with no MMA behind it
                    pass
            work.advance()
        return q, k, v, s, p, o, work

    @cute.jit
    def issue_qk(self, atom, tCrQ, tStS, k: Consumer, s: Producer, k_blocks: cutlass.Constexpr[int]):
        """Issue one block's ``S^T = K Q^T`` over the K subtiles."""
        sh = s.acquire()
        acc = tStS[None, None, None, sh.index]
        for kt in cutlass.range_constexpr(self.k_tiles):
            kh = k.wait()
            for i in cutlass.range_constexpr(k_blocks):
                atom.set(tcgen05.Field.ACCUMULATE, kt > 0 or i > 0)
                cute.gemm(atom, acc, kh.view("K", None, None, i), tCrQ[None, None, i, kt], acc)
            kh.release()
        sh.commit()
        return k, s

    # ------------------------------------------------------------------ softmax & epilogue

    @role(warps=SOFTMAX_WARPS)
    @cute.jit
    def softmax(
        self,
        params,
        *,
        s: Consumer,
        mask: Consumer,
        p: Producer,
        o: Consumer,
        work: WorkCursor,
        tmem: Tmem,
        me: Local,
    ):
        """Run online softmax on ``S`` -> ``P``, rescale ``O`` in TMEM, and dispatch the epilogue."""
        n = self.n
        tidx = me.tmem_row
        lane = me.lane
        warp = tidx // 32
        tStS, tOtO = self.tmem_tensors(params, tmem)
        tS_0 = tStS[(None, None), 0, 0, 0]
        rep = tcgen05.Repetition(n)
        t2r = tcgen05.make_tmem_copy(cute.make_copy_atom(tcgen05.Ld32x32bOp(rep, tcgen05.Pack.NONE), Float32), tS_0)
        thr_t2r = t2r.get_slice(tidx)
        vec_layout = thr_t2r.partition_D(tS_0).layout
        vec_size = cute.cosize(vec_layout)
        # At N=64, tile O rescale into 4 x 16-col TMEM ops so acc fits beside the 64 live row_sums.
        o_sub_cols = 16 if n == 64 else n
        o_subs = n // o_sub_cols
        tO_sub0 = cute.local_tile(tOtO[(None, None), 0, 0, 0], (TILE_M, o_sub_cols), (0, 0))
        rep_o = tcgen05.Repetition(o_sub_cols)
        t2r_o = (
            t2r
            if cutlass.const_expr(o_subs == 1)
            else tcgen05.make_tmem_copy(
                cute.make_copy_atom(tcgen05.Ld32x32bOp(rep_o, tcgen05.Pack.NONE), Float32), tO_sub0
            )
        )
        r2t_o = tcgen05.make_tmem_copy(
            cute.make_copy_atom(tcgen05.St32x32bOp(rep_o, tcgen05.Unpack.NONE), Float32),
            tS_0 if cutlass.const_expr(o_subs == 1) else tO_sub0,
        )
        thr_t2r_o = thr_t2r if cutlass.const_expr(o_subs == 1) else t2r_o.get_slice(tidx)
        thr_r2t_o = r2t_o.get_slice(tidx)
        vec_o_layout = vec_layout if cutlass.const_expr(o_subs == 1) else thr_t2r_o.partition_D(tO_sub0).layout
        r2s_p = cute.make_tiled_copy_D(cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), cutlass.BFloat16), t2r)
        thr_r2s_p = r2s_p.get_slice(tidx)
        tSrP_layout = cute.make_layout((*vec_layout.shape, 1), stride=(*vec_layout.stride, vec_size))
        sP_view_layout = cute.make_layout((TILE_M, n, 1), stride=(n, 1, TILE_M * n))
        while work.valid:
            w = self.row_work(params, work.item, lane)
            row_sum = cute.make_rmem_tensor(vec_layout, Float32)
            row_sum.fill(Float32(0.0))
            if tidx < n:
                params.sMax[tidx] = -Float32.inf
            for j in cutlass.range(w.n_blocks, unroll=1):
                scores = cute.make_rmem_tensor(vec_layout, Float32)
                sh = s.wait()
                cute.copy(t2r, thr_t2r.partition_S(tStS[(None, None), 0, 0, sh.index]), scores)
                cute.arch.fence_view_async_tmem_load()
                sh.release()
                mh = mask.wait()
                valid = params.sValid[tidx, mh.index] != 0
                mh.release()
                if valid:
                    for h in cutlass.range_constexpr(n):
                        scores[h] = scores[h] * params.scale
                else:
                    scores.fill(-Float32.inf)
                for h in cutlass.range_constexpr(n):
                    block_max = warp_reduce_max(scores[h])
                    if lane == h % 32:
                        params.sBlockMax[warp, h] = block_max
                self.softmax_sync.sync()
                if tidx < n:
                    sb = params.sBlockMax
                    block_max = cutlass.max(
                        cutlass.max(sb[0, tidx], sb[1, tidx]), cutlass.max(sb[2, tidx], sb[3, tidx])
                    )
                    old = params.sMax[tidx]
                    new = cutlass.max(old, block_max)
                    safe = new
                    if new == -Float32.inf:
                        safe = Float32(0.0)
                    params.sMax[tidx] = new
                    params.sMaxSafe[tidx] = safe
                    params.sAlpha[tidx] = cute.math.exp2((old - safe) * LOG2_E, fastmath=True)
                self.softmax_sync.sync()
                probs = cute.make_rmem_tensor(tSrP_layout, cutlass.BFloat16)
                for h in cutlass.range_constexpr(n):
                    prob = cute.math.exp2((scores[h] - params.sMaxSafe[h]) * LOG2_E, fastmath=True)
                    row_sum[h] = row_sum[h] * params.sAlpha[h] + prob
                    probs[h] = prob.to(cutlass.BFloat16)
                with p.produce() as ph:
                    sP_view = cute.composition(ph.data, sP_view_layout)
                    cute.autovec_copy(probs, thr_r2s_p.partition_D(sP_view))
                if j > 0:
                    oh = o.wait()
                    rescale = cutlass.Boolean(False)
                    for h in cutlass.range_constexpr(n):
                        rescale = rescale | (params.sAlpha[h] != Float32(1.0))
                    if rescale:
                        for dt in cutlass.range_constexpr(self.d_tiles):
                            tO = tOtO[(None, None), 0, 0, dt]
                            for sub in cutlass.range_constexpr(o_subs):
                                acc = cute.make_rmem_tensor(vec_o_layout, Float32)
                                tO_sub = (
                                    tO
                                    if cutlass.const_expr(o_subs == 1)
                                    else cute.local_tile(tO, (TILE_M, o_sub_cols), (0, sub))
                                )
                                cute.copy(t2r_o, thr_t2r_o.partition_S(tO_sub), acc)
                                cute.arch.fence_view_async_tmem_load()
                                for h in cutlass.range_constexpr(o_sub_cols):
                                    acc[h] = acc[h] * params.sAlpha[sub * o_sub_cols + h]
                                cute.copy(r2t_o, acc, thr_r2t_o.partition_D(tO_sub))
                    oh.release()
            o = self.epilogue(params, w, o, tOtO, t2r, thr_t2r, vec_layout, row_sum, tidx, lane, warp)
            work.advance()
        return s, mask, p, o, work

    @cute.jit
    def epilogue(self, params, w, o: Consumer, tOtO, t2r, thr_t2r, vec_layout, row_sum, tidx, lane, warp):
        """Reduce row sums, finalize statistics (preserving sink bits on empty rows / +inf sinks), and store O."""
        n = self.n
        oh = o.wait()  # one epoch per item; an empty item's carries no MMA
        for h in cutlass.range_constexpr(n):
            total = cute.arch.warp_reduction_sum(row_sum[h])
            if lane == h % 32:
                params.sRowSum[warp, h] = total
        self.softmax_sync.sync()
        if tidx < n:
            rs = params.sRowSum
            total = (rs[0, tidx] + rs[1, tidx]) + (rs[2, tidx] + rs[3, tidx])
            row_max = params.sMax[tidx]
            head = w.head0 + tidx
            owns = tidx < w.heads
            if cutlass.const_expr(self.split):
                params.sAlpha[tidx] = Float32(1.0)
                if owns:
                    params.partial_stats[w.split, w.row, head, 0] = row_max
                    params.partial_stats[w.split, w.row, head, 1] = total
            else:
                sink = Float32(0.0)
                if cutlass.const_expr(self.sink_dtype is not None):  # noqa: SIM102 (static)
                    if owns:
                        sink = params.sink[head].to(Float32)
                inv, lse = finalize_row_stats(row_max, total, sink, has_sink=self.sink_dtype is not None)
                params.sAlpha[tidx] = inv
                if cutlass.const_expr(self.return_lse):  # noqa: SIM102 (static)
                    if owns:
                        params.lse[w.row, head] = lse
        self.softmax_sync.sync()
        for dt in cutlass.range_constexpr(self.d_tiles):
            acc = cute.make_rmem_tensor(vec_layout, Float32)
            acc.fill(Float32(0.0))
            if w.n_blocks > 0:
                cute.copy(t2r, thr_t2r.partition_S(tOtO[(None, None), 0, 0, dt]), acc)
                cute.arch.fence_view_async_tmem_load()
            dim = dt * TILE_M + tidx
            if dim < self.head_dim_v:
                for h in cutlass.range_constexpr(n):
                    if h < w.heads:
                        value = acc[h] * params.sAlpha[h]
                        if cutlass.const_expr(self.split):
                            params.partial_out[w.split, w.row, w.head0 + h, dim] = value
                        else:
                            params.out[w.row, w.head0 + h, dim] = value.to(params.out.element_type)
        oh.release()
        return o
