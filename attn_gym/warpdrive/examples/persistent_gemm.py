"""Persistent BF16 ``D = A @ B.T`` (``F.linear`` layout) on SM100.

Warps 0-3 store the output, warp 4 loads A/B, and warp 5 issues MMA. Broadcast schedules use
padding warp 6 for scheduling. Two TMEM accumulator stages let MMA compute tile i+1 while
the epilogue drains tile i through SMEM and TMA. TMA clips ragged output edges.

Choose the schedule, mapping and cluster at construction::

    PersistentGemm(schedule=StaticPersistent())  # or OneShot(), AtomicPersistent()
    PersistentGemm(schedule=ClusterLaunchControl())  # or your own IndexSchedule
    PersistentGemm(mapping=Raster(swizzle=8))  # or your own WorkMap
    PersistentGemm(cluster=CtaPair())  # 2-CTA: 256x256 MMA tiles, CtaGroup.TWO
    PersistentGemm(cluster=Cluster(2, 2, pair=True), tile_n=224)  # two pairs share A tiles

With ``CtaPair``, the MMA tile is 256 x tile_n x 64. Each CTA loads 128 rows of A and
``tile_n / 2`` rows of B. The leader issues MMAs reading both CTAs' SMEM; each CTA stores
its 128 x tile_n output from its own TMEM. ``cta="leader"`` is a no-op for one CTA.
The cluster declaration and tile shapes determine the cross-CTA barriers.

No fixed ``tile_n`` suits every shape: it sets how evenly the tiles divide among the CTAs.
``persistent_gemm`` picks it per call with ``balanced_tile_n``. Keep a choice like it when adapting
this kernel; see docs/warpdrive/examples.md#choose-the-tile-width.

Larger clusters run one MMA tile per pair (per CTA without pairs). Pairs along N share A:
each CTA loads part of the shared tile and multicasts it with ``Tma(..., multicast="n")``.
Pairs along M share B. A work item covers the cluster tile; each pair adds its cluster offset.

M, N, K, tile counts, the grid cap and the atomic counter are runtime values. Schedule,
mapping, cluster and stage counts are compile-time choices.
"""

from dataclasses import dataclass
from typing import NamedTuple

import cutlass
import cutlass.utils.blackwell_helpers as sm100_utils
import torch
from cuda.bindings import driver as cuda
from cutlass import Int32, cute
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.utils.gemm.sm100 import (
    epilogue_smem_copy_and_partition,
    epilogue_tmem_copy_and_partition,
    transform_partitioned_tensor_layout,
)

from attn_gym.warpdrive import (
    Consumer,
    Local,
    NamedBarrier,
    Producer,
    ProtocolError,
    Raster,
    Ring,
    RoleConfig,
    SingleCta,
    SmemPlan,
    StageView,
    StaticPersistent,
    Threads,
    Tma,
    Tmem,
    TmemPlan,
    Umma,
    WarpSpecialized,
    WorkCursor,
    WorkMap,
    WorkStream,
    role,
    unchecked,
)
from attn_gym.warpdrive.cache import compile_tvm_ffi, jit_cache, make_fake_compact_tensor
from attn_gym.warpdrive.compat import LayoutEnum
from attn_gym.warpdrive.examples.gemm import check_gemm_args
from attn_gym.warpdrive.primitives.tma_tiles import tma_partition_tiles, wrap_tma
from attn_gym.warpdrive.scheduling import resident_ctas

CTA_TILE_M, TILE_K = 128, 64  # per-CTA output rows and K step; tile N is a constructor argument
EPI_TILE_NS = (16, 32, 64)  # TMA store box widths: 32 B to 128 B bf16 rows, up to the SW128 atom
TILE_NS = (256, 224, 192, 160, 128)  # widths balanced_tile_n picks from: at most one compile each
TILE_OVERHEAD_N = 16  # a tile's fixed cost in output columns, fitted to this kernel on a GB200
MAX_C_STAGES = 8  # bounds the cp.async.bulk.wait_group immediate and epilogue SMEM
PAST_EDGE = (
    "a ragged last cluster tile's extra MMA tiles fall past the edge, where TMA loads zeros and clips the stores"
)


def balanced_tile_n(m: int, n: int, cluster, max_ctas: int, epi_tile_n: int = 32) -> int:
    """Return the tile width that gives the busiest cluster the least work.

    A persistent launch ends with its busiest cluster, which runs ``ceil(tiles / clusters)`` tiles.
    Ties go to the widest tile.
    """
    clusters = max(1, max_ctas // cluster.size)
    m_tiles = -(-m // (CTA_TILE_M * cluster.m))

    def busiest(tile_n):
        tiles = m_tiles * -(-n // (tile_n * cluster.n))
        return -(-tiles // clusters) * (tile_n + TILE_OVERHEAD_N)

    return min((w for w in TILE_NS if w % epi_tile_n == 0), key=busiest, default=TILE_NS[0])


@cute.jit
def accumulate_tiles(params, *, ab: Consumer, acc: Producer, work: WorkCursor, tmem: Tmem, resident_a=None):
    """The MMA role: accumulate each work item's K tiles into the next accumulator stage.

    ``params`` supplies ``tiled_mma``, ``acc_layout``, ``num_k_tiles`` and the ``tCrA``/``tCrB``
    stage fragments; ``grouped_gemm.py`` shares it.
    """
    tiled_mma = params.tiled_mma
    tCtAcc = cute.make_tensor(tmem.ptr("acc"), params.acc_layout)
    if cutlass.const_expr(resident_a is None):
        ab = ab.views(A=params.tCrA, B=params.tCrB)
    else:
        ab = ab.views(B=params.tCrB)
    while work.valid:
        with acc.produce() as a:
            tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
            for k in cutlass.range(params.num_k_tiles, unroll=1):
                with ab.consume() as s:
                    for kb in cutlass.range_constexpr(cute.size(params.tCrA.tensor, mode=[2])):
                        if cutlass.const_expr(resident_a is None):
                            frag_a = s.view("A", None, None, kb)
                        else:
                            # The first use of k waits here for the stage that carried A[k].
                            index = k if resident_a else s.index
                            frag_a = params.tCrA.tensor[None, None, kb, index]
                        cute.gemm(
                            tiled_mma,
                            tCtAcc[None, None, None, a.index],
                            frag_a,
                            s.view("B", None, None, kb),
                            tCtAcc[None, None, None, a.index],
                        )
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
        work.advance()
    return ab, acc, work


class SubtileStore(NamedTuple):
    """An epilogue thread's TMEM -> registers -> swizzled SMEM -> TMA path per ``epi_tile``."""

    t2r: cute.TiledCopy
    tTR_tAcc: cute.Tensor  # accumulator subtiles: (..., SUB, STAGE)
    tTR_rAcc: cute.Tensor
    r2s: cute.TiledCopy
    tRS_rC: cute.Tensor
    tRS_sC: cute.Tensor  # the c_stages SMEM buffers
    tma_c: cute.CopyAtom
    bSG_sC: cute.Tensor


def partition_subtile_store(op, params, tmem: Tmem, tidx, thr_mma, mC: cute.Tensor):
    """Return this thread's ``SubtileStore`` and the TMA partition of ``mC``'s MMA tiles.

    ``op`` is the kernel: the CUTLASS epilogue helpers read its dtypes, tile and layout.
    The global partition is (TMA, EPI_M, EPI_N, m_tiles, n_tiles).
    """
    tAcc = transform_partitioned_tensor_layout(cute.make_tensor(tmem.ptr("acc"), params.acc_layout))
    # (MMA, MMA_M, MMA_N, m_tiles, n_tiles) -> ((M), (N), m_tiles, n_tiles)
    gC = transform_partitioned_tensor_layout(
        thr_mma.partition_C(cute.local_tile(mC, op.mma_tile, (None, None, None), proj=(1, 1, None)))
    )
    gC_l = cute.make_tensor(gC.iterator, cute.append(gC.layout, cute.make_layout(1)))
    t2r, tTR_tAcc, tTR_rAcc = epilogue_tmem_copy_and_partition(op, tidx, tAcc, gC_l, params.epi_tile, op.cluster.pair)
    tTR_rC = cute.make_rmem_tensor(tTR_rAcc.shape, op.dtype)
    r2s, tRS_rC, tRS_sC = epilogue_smem_copy_and_partition(op, t2r, tTR_rC, tidx, params.sC)
    bSG_sC, bSG_gC = tma_partition_tiles(params.tma_c, params.sC, cute.flat_divide(gC, params.epi_tile), tile_rank=2)
    tTR_tAcc = cute.group_modes(tTR_tAcc, 3, cute.rank(tTR_tAcc) - 1)  # (..., SUB, STAGE)
    store = SubtileStore(t2r, tTR_tAcc, tTR_rAcc, r2s, tRS_rC, tRS_sC, params.tma_c, bSG_sC)
    return store, bSG_gC


@cute.jit
def store_subtiles(
    op,
    store: SubtileStore,
    a,
    dst,
    first,
    warp,
    *,
    early_release: cutlass.Constexpr = False,
    coalesce_fences: cutlass.Constexpr = False,
    desc=None,
):
    """Store and release accumulator stage ``a`` to ``dst`` (TMA, SUB) through the SMEM buffers.

    ``first`` is the buffer of the tile's first subtile; return the next tile's.
    ``desc``: a descriptor pointer to store through (a ``ragged_tma.segment_descriptors``
    entry); None stores through ``store.tma_c``'s own.
    The release follows the last subtile's TMEM load with ``early_release`` (see
    ``PersistentGemm.epilogue``), otherwise the last store issue.
    """
    subtiles = cute.size(store.tTR_tAcc, mode=[3])
    # Continue buffer rotation across tiles when subtiles is not divisible by c_stages
    # (e.g. tile_n=224 has 7 subtiles at epi_tile_n=32).
    rotate = subtiles % op.c_stages != 0
    for i in cutlass.range_constexpr(subtiles):
        buf = (first + i) % op.c_stages if rotate else i % op.c_stages
        cute.copy(store.t2r, store.tTR_tAcc[None, None, None, i, a.index], store.tTR_rAcc)
        if cutlass.const_expr(early_release and i == subtiles - 1):
            a.release()
        store.tRS_rC.store(store.r2s.retile(store.tTR_rAcc).load().to(op.dtype))
        cute.copy(store.r2s, store.tRS_rC, store.tRS_sC[None, None, None, buf])
        cute.arch.fence_view_async_shared()  # st.shared -> TMA store
        # All epilogue threads reach both syncs convergently. Nothing between them touches
        # TMEM, so the persistent GEMM coalesces the pair's fences: the first sync's before
        # fence orders this subtile's loads, and the second's after fence orders the next.
        op.epi_sync.sync(
            aligned=True,
            skip_fence="after" if coalesce_fences else None,
            reason="no tcgen05 op before the next sync, whose after fence covers it",
        )
        if warp == 0:
            cute.copy(store.tma_c, store.bSG_sC[None, buf], dst[None, i], tma_desc_ptr=desc)
            cute.arch.cp_async_bulk_commit_group()
            # Buffer `buf` is rewritten c_stages subtiles later; keep at most
            # c_stages - 1 stores still reading SMEM.
            cute.arch.cp_async_bulk_wait_group(op.c_stages - 1, read=True)
        op.epi_sync.sync(
            aligned=True,
            skip_fence="before" if coalesce_fences else None,
            reason="no tcgen05 op since the previous sync's before fence",
        )
    if cutlass.const_expr(not early_release):
        a.release()
    if cutlass.const_expr(rotate):
        first = (first + subtiles) % op.c_stages
    return first


@dataclass(frozen=True)
class PersistentGemmParams:
    """Layouts, partitions and runtime sizes shared by the persistent GEMM roles."""

    tiled_mma: cute.TiledMma
    tma_a: cute.CopyAtom
    tma_b: cute.CopyAtom
    mcast_a: object  # TMA multicast masks of A and B (None: not multicast)
    mcast_b: object
    tile_m: cutlass.Int32  # this CTA's MMA tile within a work item's cluster tile
    tile_n: cutlass.Int32
    tAsA: StageView  # TMA partitions of the A and B stages: (TMA, stage)
    tAgA: cute.Tensor  # whole-problem A tiles: (TMA, m_tiles, k_tiles)
    tBsB: StageView
    tBgB: cute.Tensor  # whole-problem B tiles: (TMA, n_tiles, k_tiles)
    tCrA: StageView  # MMA fragments over the SMEM stages: (MMA, MMA_M, MMA_K, stage)
    tCrB: StageView
    num_k_tiles: cutlass.Int32
    acc_layout: cute.Layout  # all accumulator stages
    epi_tile: cute.Tile
    tma_c: cute.CopyAtom
    mC_tma: cute.Tensor
    sC: cute.Tensor  # epilogue staging buffers


class PersistentGemm(WarpSpecialized):
    exit_release = False  # the only remote accesses are the channels' own

    def __init__(
        self,
        schedule=None,
        mapping: WorkMap | None = None,
        ab_stages: int | None = None,
        acc_stages: int = 2,
        trace: bool = False,
        cluster=None,
        tile_n: int = 256,
        c_stages: int = 2,
        epi_tile_n: int = 32,
        roles: dict[str, RoleConfig] | None = None,
        early_release: bool = True,
        reuse_a: bool = False,
    ):
        """Configure the persistent tile loop, channels and roles.

        ``ab_stages`` defaults to the depth that fills about 192 KB of SMEM.
        Two ``acc_stages`` overlap a tile's epilogue with the next mainloop.
        ``tile_n`` defaults to the widest tile; ``balanced_tile_n`` picks one for a shape. The
        epilogue uses ``c_stages`` SMEM buffers of ``128 x epi_tile_n``. ``roles`` overrides
        placement and register budgets by role name (defaults: 40/40/160).

        ``early_release`` returns the accumulator after the last subtile reaches registers,
        before its SMEM staging and TMA store. If false, release follows the last store issue.

        ``reuse_a`` keeps A across consecutive items with the same M tile if all K tiles fit.
        Reducing ``ab_stages`` leaves more space for A at the cost of a shallower pipeline.
        """
        if type(early_release) is not bool:
            raise ValueError(f"early_release must be a bool, got {early_release!r}")
        if type(reuse_a) is not bool:
            raise ValueError(f"reuse_a must be a bool, got {reuse_a!r}")
        self.reuse_a = reuse_a
        self.cluster = cluster or SingleCta()
        cs = self.cluster.pair_size  # CTAs per MMA
        if epi_tile_n not in EPI_TILE_NS:
            raise ValueError(f"epi_tile_n must be one of {EPI_TILE_NS}, got {epi_tile_n}")
        if tile_n % epi_tile_n or not 0 < tile_n <= 256:
            raise ValueError(f"tile_n must be a multiple of epi_tile_n={epi_tile_n} in (0, 256], got {tile_n}")
        if not 1 <= c_stages <= MAX_C_STAGES:
            raise ValueError(f"c_stages must be in [1, {MAX_C_STAGES}], got {c_stages}")
        self.tile_n = tile_n
        self.epi_tile = (CTA_TILE_M, epi_tile_n)
        self.c_stages = c_stages
        self.early_release = early_release
        self.roles = roles
        cta_tile = (CTA_TILE_M, tile_n, TILE_K)
        # The MMA tile spans the pair along M. Each CTA holds 128 rows of A and N / cs
        # rows of B; a 2-CTA MMA reads both CTAs' B stages.
        self.mma_tile = (cta_tile[0] * cs, cta_tile[1], cta_tile[2])
        self.dtype = cutlass.BFloat16
        # Attributes read by the CUTLASS epilogue partition helpers.
        self.c_dtype, self.acc_dtype = self.dtype, cutlass.Float32
        self.cta_tile_shape_mnk = cta_tile
        self.c_layout = LayoutEnum.ROW_MAJOR
        self.acc_stages = acc_stages
        a_bytes = CTA_TILE_M * TILE_K * 2
        self.b_bytes = (tile_n // cs) * TILE_K * 2
        stage_bytes = a_bytes + self.b_bytes  # bytes landing in each CTA, including multicast
        budget = 192 * 1024  # leave the rest for the epilogue and barriers
        if ab_stages is None:
            ab_stages = budget // stage_bytes
        self.a_stages = ab_stages
        if reuse_a:
            # Even the streaming fallback needs one A tile per ring stage.
            self.a_stages = max(ab_stages, (budget - ab_stages * self.b_bytes) // a_bytes)
        self.smem_plan = SmemPlan()
        a = self.smem_plan.buffer("A", self.dtype, align=1024)
        b = self.smem_plan.buffer("B", self.dtype, align=1024)
        self.smem_plan.buffer("C", self.dtype, align=128)
        # Pairs (CTAs) side by side along N share A tiles; along M, B tiles.
        self.pairs_mn = (self.cluster.m // cs, self.cluster.n)
        for count, operand in zip(self.pairs_mn, "BA"):
            # Each CTA's 1/count share must divide the tile's power-of-two extents.
            # A non-divisor can compile but faults at runtime.
            if count & (count - 1):
                raise ValueError(
                    f"{self.cluster} multicasts {operand} across {count} CTAs; PersistentGemm "
                    "needs a power-of-two count of MMA tiles along each cluster mode"
                )
        multicast = "n" * (self.pairs_mn[1] > 1) + "m" * (self.pairs_mn[0] > 1)
        buffers = {"B": b} if reuse_a else {"A": a, "B": b}
        self.ab = Ring(ab_stages, Tma(stage_bytes, multicast=multicast), Umma, buffer=buffers)
        # The epilogue's loads complete before the MMA role overwrites the stage for the next tile.
        self.acc = Ring(acc_stages, Umma, Threads, release_fence="tmem_load")
        # The 4 epilogue warps meet before warp 0 stores a staged subtile and before any warp
        # rewrites it.
        self.epi_sync = NamedBarrier(threads=128)
        self.tmem_plan = TmemPlan().region("acc", cta_tile[1], acc_stages)
        self.work = WorkStream(mapping=mapping or Raster(swizzle=8), schedule=schedule or StaticPersistent())
        self.trace_protocol = trace

    def get_name(self) -> str:
        epi = (self.c_stages, self.epi_tile[1])
        epi = "" if epi == (2, 32) else f"c{epi[0]}x{epi[1]}_"
        release = "" if self.early_release else "late_"
        reuse = "reuse_a_" if self.reuse_a else ""
        return (
            f"warpdrive_pgemm_{self.cluster.get_key()}_n{self.tile_n}_ab{self.ab.n}_"
            f"acc{self.acc_stages}_{epi}{release}{reuse}"
            f"{self.work.get_key()}{self.trace_key()}"
        )

    @role(warps=4, regs=40)
    @cute.jit
    def load(self, params: PersistentGemmParams, *, ab: Producer, work: WorkCursor):
        if cutlass.const_expr(self.reuse_a):
            ab = ab.views(B=params.tBsB)
            resident_a = params.num_k_tiles <= self.a_stages
            prev_m = Int32(-1)
        else:
            ab = ab.views(A=params.tAsA, B=params.tBsB)
        mcast_a = {} if params.mcast_a is None else {"mcast_mask": params.mcast_a}
        mcast_b = {} if params.mcast_b is None else {"mcast_mask": params.mcast_b}
        while work.valid:
            m, n = self.mma_tile_mn(params, work.item)
            with unchecked("bounds", reason=PAST_EDGE):
                tAgA = params.tAgA[None, m, None]
                tBgB = params.tBgB[None, n, None]
            if cutlass.const_expr(self.reuse_a):
                # Every CTA sees the same cluster row changes, even with a fixed pair offset.
                load_a = (m != prev_m) | ~resident_a
                tx = cutlass.select_(load_a, self.ab.producer.tx_bytes, self.b_bytes)
                # If a whole ring lap separates reads of A[k], acquire has already waited
                # for its last MMA release by the time we overwrite it. Otherwise drain
                # all readers on a row change, including other multicast destinations.
                if (m != prev_m) & (params.num_k_tiles < self.ab.n):
                    ab.tail()  # returns at once before the first item
                prev_m = m
            else:
                tx = None
            for k in cutlass.range(params.num_k_tiles, unroll=1):
                with ab.produce(bytes=tx) as s:
                    if cutlass.const_expr(self.reuse_a):
                        if load_a:
                            index = k if resident_a else s.index
                            a = params.tAsA.tensor[None, index]
                            cute.copy(params.tma_a, tAgA[None, k], a, tma_bar_ptr=s.barrier, **mcast_a)
                        b = s.view("B")
                    else:
                        a, b = s.view("A"), s.view("B")
                        cute.copy(params.tma_a, tAgA[None, k], a, tma_bar_ptr=s.barrier, **mcast_a)
                    cute.copy(params.tma_b, tBgB[None, k], b, tma_bar_ptr=s.barrier, **mcast_b)
            work.advance()
        return ab, work

    @role(warps=5, regs=40, cta="leader")
    @cute.jit
    def mma(
        self,
        params: PersistentGemmParams,
        *,
        ab: Consumer,
        acc: Producer,
        work: WorkCursor,
        tmem: Tmem,
    ):
        tmem.skip_teardown_drain(reason="the MMA warp issues no tcgen05.ld or tcgen05.st")
        resident_a = params.num_k_tiles <= self.a_stages if cutlass.const_expr(self.reuse_a) else None
        return accumulate_tiles(params, ab=ab, acc=acc, work=work, tmem=tmem, resident_a=resident_a)

    @role(warps=range(4), regs=160)
    @cute.jit
    def epilogue(
        self,
        params: PersistentGemmParams,
        *,
        acc: Consumer,
        work: WorkCursor,
        tmem: Tmem,
        me: Local,
    ):
        """Store output through registers, swizzled SMEM and TMA, which clips ragged edges.

        ``c_stages`` buffers hold one ``epi_tile`` each. Releasing the accumulator completes
        the loads (``tcgen05.wait::ld``). With ``early_release`` that follows the last subtile's
        load, so the next MMA can overlap that subtile's staging and store.
        """
        if cutlass.const_expr(me.warps != 4):
            raise ProtocolError(f"epilogue: the TMEM load covers 128 rows with 4 warps, got {me.warps}")
        tidx = me.tmem_row
        warp = me.warp
        # This CTA's rows of the tile.
        thr_mma = params.tiled_mma.get_slice(self.cluster.coords(self.cluster.rank())[0])
        store, bSG_gC = partition_subtile_store(self, params, tmem, tidx, thr_mma, params.mC_tma)
        first = Int32(0)  # the buffer of this tile's first subtile
        while work.valid:
            m, n = self.mma_tile_mn(params, work.item)
            with unchecked("bounds", reason=PAST_EDGE):
                dst = cute.group_modes(bSG_gC[None, None, None, m, n], 1, 3)  # (TMA, SUB)
            a = acc.wait()
            first = store_subtiles(
                self,
                store,
                a,
                dst,
                first,
                warp,
                early_release=self.early_release,
                coalesce_fences=True,
            )
            work.advance()
        if warp == 0:
            cute.arch.cp_async_bulk_wait_group(0, read=True)
        return acc, work

    def mma_tile_mn(self, params: PersistentGemmParams, item):
        """This CTA's MMA tile of a work item (a cluster tile of ``pairs_mn`` MMA tiles)."""
        m, n, _ = item
        pairs_m, pairs_n = self.pairs_mn
        if cutlass.const_expr(pairs_m > 1):
            m = m * pairs_m + params.tile_m
        if cutlass.const_expr(pairs_n > 1):
            n = n * pairs_n + params.tile_n
        return m, n

    @cute.kernel
    def kernel(self, tiled_mma, tma_a, mA, tma_b, mB, tma_c, mC_tma, a_layout, b_layout, c_layout, bound):
        self.begin_roles(work=bound, layouts={"A": a_layout, "B": b_layout, "C": c_layout})
        sA, sB, sC = self.buffer("A"), self.buffer("B"), self.buffer("C")
        mma_rank, pair_m, pair_n = self.cluster.coords(self.cluster.rank())
        # Whole-problem tile views: (BM, BK, m_tiles, k_tiles) and (BN, BK, n_tiles, k_tiles).
        gA = cute.local_tile(mA, self.mma_tile, (None, None, None), proj=(1, None, 1))
        gB = cute.local_tile(mB, self.mma_tile, (None, None, None), proj=(None, 1, 1))
        loads = self.load_partitions(tiled_mma, mma_rank, tma_a, tma_b, sA, sB, gA, gB)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tile[:2])
        acc_staged = tiled_mma.make_fragment_C(cute.append(acc_shape, self.acc_stages))
        params = PersistentGemmParams(
            tiled_mma=tiled_mma,
            tma_a=tma_a.unwrap(),
            tma_b=tma_b.unwrap(),
            tile_m=pair_m,
            tile_n=pair_n,
            **loads,
            tCrA=StageView(tiled_mma.make_fragment_A(sA), axis=3),
            tCrB=StageView(tiled_mma.make_fragment_B(sB), axis=3),
            num_k_tiles=cute.size(gA, mode=[3]),
            acc_layout=acc_staged.layout,
            epi_tile=self.epi_tile,
            tma_c=tma_c,
            mC_tma=mC_tma,
            sC=sC,
        )
        self.run_roles(params)

    def load_partitions(self, tiled_mma, mma_rank, tma_a, tma_b, sA, sB, gA, gB) -> dict:
        """Return this CTA's A/B TMA partitions and multicast masks.

        Each CTA loads its slice of the MMA tile and its share of A along N or B along M.
        """
        thr_mma = tiled_mma.get_slice(mma_rank)
        share_a, share_b = self.cluster.multicast("n"), self.cluster.multicast("m")
        tAsA, tAgA = tma_partition_tiles(tma_a, sA, thr_mma.partition_A(gA), multicast=share_a)
        tBsB, tBgB = tma_partition_tiles(tma_b, sB, thr_mma.partition_B(gB), multicast=share_b)
        return {
            "mcast_a": share_a.mask,
            "mcast_b": share_b.mask,
            "tAsA": StageView(tAsA, axis=1),
            "tAgA": tAgA,
            "tBsB": StageView(tBsB, axis=1),
            "tBgB": tBgB,
        }

    def load_op(self, sharing_ctas: int):
        """The TMA load op for an operand shared by ``sharing_ctas`` CTAs of the cluster."""
        if sharing_ctas > 1:
            return cpasync.CopyBulkTensorTileG2SMulticastOp(self.cluster.cta_group)
        return cpasync.CopyBulkTensorTileG2SOp(self.cluster.cta_group)

    @cute.jit
    def __call__(
        self,
        a: cute.Tensor,
        b: cute.Tensor,
        c: cute.Tensor,
        workspace: cute.Tensor,
        max_ctas: Int32,
        stream: cuda.CUstream,
    ):
        tile, group = self.mma_tile, self.cluster.cta_group
        op = tcgen05.MmaF16BF16Op(
            self.dtype,
            cutlass.Float32,
            (tile[0], tile[1], 16),
            group,
            tcgen05.OperandSource.SMEM,
            cute.nvgpu.OperandMajorMode.K,
            cute.nvgpu.OperandMajorMode.K,
        )
        tiled_mma = cute.make_tiled_mma(op)
        a_layout = sm100_utils.make_smem_layout_a(tiled_mma, tile, self.dtype, self.a_stages)
        b_layout = sm100_utils.make_smem_layout_b(tiled_mma, tile, self.dtype, self.ab.n)
        # 2-CTA loads (CtaGroup.TWO) signal the leader's full barrier from both CTAs; loads
        # shared along a cluster mode are multicast.
        vmnk = self.cluster.layout_vmnk().shape
        tma_a, mA = cute.nvgpu.make_tiled_tma_atom_A(
            self.load_op(self.pairs_mn[1]),
            a,
            cute.select(a_layout, mode=[0, 1, 2]),
            tile,
            tiled_mma,
            vmnk,
        )
        tma_b, mB = cute.nvgpu.make_tiled_tma_atom_B(
            self.load_op(self.pairs_mn[0]),
            b,
            cute.select(b_layout, mode=[0, 1, 2]),
            tile,
            tiled_mma,
            vmnk,
        )
        tma_a = wrap_tma(tma_a, self.pairs_mn[1])
        tma_b = wrap_tma(tma_b, self.pairs_mn[0])
        c_layout = sm100_utils.make_smem_layout_epi(self.dtype, self.c_layout, self.epi_tile, self.c_stages)
        tma_c, mC_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(), c, cute.select(c_layout, mode=[0, 1]), self.epi_tile
        )
        # One work item per cluster tile; a ragged last cluster tile's extra MMA tiles fall past
        # the edge, where TMA loads zeros and clips the stores.
        cluster_tile = (self.mma_tile[0] * self.pairs_mn[0], self.mma_tile[1] * self.pairs_mn[1])
        m_tiles, n_tiles = cute.ceil_div(c.layout.shape, cluster_tile)
        bound = self.work.bind((m_tiles, n_tiles, 1), workspace, max_ctas)
        self.kernel.set_name_prefix(self.get_name())
        self.kernel(tiled_mma, tma_a, mA, tma_b, mB, tma_c, mC_tma, a_layout, b_layout, c_layout, bound).launch(
            **self.launch_config(bound), stream=stream
        )


@jit_cache(uncached=lambda op: op.trace_protocol)
def compile_persistent_gemm(op: PersistentGemm):
    """Compile for dynamic M, N and K; K and N must be multiples of 8 for 16-byte TMA strides.

    Memory and disk caches use ``op.__cute_cache_key__()``.
    """
    m = cute.sym_int()
    n, k = cute.sym_int(divisibility=8), cute.sym_int(divisibility=8)
    bf16 = cutlass.BFloat16
    return compile_tvm_ffi(
        op,
        make_fake_compact_tensor(bf16, (m, k)),
        make_fake_compact_tensor(bf16, (n, k)),
        make_fake_compact_tensor(bf16, (m, n)),
        make_fake_compact_tensor(cutlass.Int32, (cute.sym_int(),)),
        Int32(1),
        name=op.get_name(),
    )


def persistent_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor | None = None,
    schedule=None,
    mapping: WorkMap | None = None,
    max_ctas: int | None = None,
    cluster=None,
    tile_n: int | None = None,
    **config,
) -> torch.Tensor:
    """Compute ``a @ b.T`` for row-major bf16 ``a: (M, K)`` and ``b: (N, K)``.

    ``schedule`` defaults to ``StaticPersistent()``. ``max_ctas`` caps the grid in CTAs;
    by default it is the resident cluster capacity (the SM count for one CTA or a pair).
    ``CtaPair()`` runs 256 x ``tile_n`` MMA tiles; ``Cluster(2, 2, pair=True)`` runs two
    pairs sharing A. ``tile_n`` defaults to ``balanced_tile_n`` for the shape and grid; each width
    compiles once. Pass it with a large ``ab_stages``, whose SMEM grows with the width.
    ``config`` accepts the other ``PersistentGemm`` options: ``ab_stages``, ``acc_stages``,
    ``c_stages``, ``epi_tile_n``, ``roles``, ``early_release`` and ``reuse_a``.
    """
    out = check_gemm_args(a, b, out)
    if out.numel() == 0:
        return out
    if a.shape[1] == 0:  # no K tiles: the MMA would publish an unwritten accumulator
        return out.zero_()
    if tile_n is None:
        grid = cluster or SingleCta()
        ctas = max_ctas or resident_ctas(a.device.index, grid.size)
        tile_n = balanced_tile_n(*out.shape, grid, ctas, config.get("epi_tile_n", 32))
    op = PersistentGemm.get_or_build(schedule=schedule, mapping=mapping, cluster=cluster, tile_n=tile_n, **config)
    fn = compile_persistent_gemm(op)
    workspace, sms = op.work.launch_args(a.device)
    fn(a, b, out, workspace, max_ctas or sms)
    return out


if __name__ == "__main__":
    from attn_gym.warpdrive import (
        AtomicPersistent,
        Cluster,
        ClusterLaunchControl,
        CtaPair,
        OneShot,
    )

    for cluster in (None, CtaPair(), Cluster(2, 2, pair=True)):
        for schedule in (
            OneShot(),
            StaticPersistent(),
            AtomicPersistent(),
            ClusterLaunchControl(),
        ):
            for m, n, k in [(512, 512, 512), (300, 520, 136), (4097, 2056, 4104)]:
                a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
                b = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
                ref = torch.nn.functional.linear(a.float(), b.float())
                out = persistent_gemm(a, b, schedule=schedule, cluster=cluster)
                err = (out.float() - ref).abs().max().item()
                print(f"{cluster} {schedule.describe():<28} M={m} N={n} K={k}: err {err:.4g}")
    print(PersistentGemm(schedule=ClusterLaunchControl(), cluster=CtaPair()).describe())
    print(PersistentGemm(cluster=Cluster(2, 2, pair=True), tile_n=224).describe())
