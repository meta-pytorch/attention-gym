"""Absorbed sparse MLA forward on Blackwell, with one query token per CTA pair.

The pair holds both 256-column halves of Q stationary. A gather warpgroup in each
CTA supplies 64 of the 128 keys for QK, then gathers V again with the split along
features for PV. Gathering this second view avoids a cross-CTA transpose. The MMA
warp issues QK for block i-1 before PV for block i, overlapping the next dot product
with the current softmax. Each output slot gets rescaled before its next PV.

A CTA pair always computes 128 head rows (64 per CTA), masking out heads >= H.
"""

import math
from dataclasses import dataclass
from typing import NamedTuple

import cutlass
import cutlass.utils.blackwell_helpers as sm100_utils
import torch
from cuda.bindings import driver as cuda
from cutlass import BFloat16, Float32, Int32, Int64, Uint32, const_expr, cute
from cutlass.cute.nvgpu import cpasync, tcgen05

from attn_gym._backends.arch import SM100_KERNELS_REQUIREMENT, device_runs_sm100_kernels
from attn_gym._backends.cute.utils import cute_dtype, tensor_supports_tma, untracked
from attn_gym._backends.device import initialized_cuda_device
from attn_gym._backends.layout import layout_overlaps, overlaps_any, tensors_overlap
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
    Slots,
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
    fence_async_shared,
    role,
)
from attn_gym.warpdrive.cache import (
    compile_tvm_ffi,
    get_compile_target,
    jit_cache,
    make_fake_compact_tensor,
    make_fake_strided_tensor,
)
from attn_gym.warpdrive.cache.target import compile_target_scope, detect_cuda_compile_target
from attn_gym.warpdrive.primitives.gather_copy import (
    cp_async_16b,
    find_sequence_warp,
    swizzled_smem_addr,
)
from attn_gym.warpdrive.primitives.tma_tiles import tma_partition_tiles


def _umma(tiled_mma, acc, a, b, accumulate):
    """Issue all K blocks of one ``tcgen05.mma`` tile; ``accumulate`` applies to the first block."""
    atom = cute.make_mma_atom(tiled_mma.op)
    for k in range(cute.size(a.shape[2])):
        atom.set(tcgen05.Field.ACCUMULATE, accumulate if k == 0 else True)
        cute.gemm(atom, acc, a[None, None, k], b[None, None, k], acc)


def _ensure_unit_inner_stride(kv_indices: torch.Tensor) -> torch.Tensor:
    """Keep caller strides zero-copy whenever index rows have unit inner stride."""
    if kv_indices.stride(-1) == 1:
        return kv_indices
    if kv_indices.shape[-1] == 1:
        return kv_indices.as_strided(kv_indices.shape, (*kv_indices.stride()[:-1], 1))
    return kv_indices.contiguous()


@cute.jit
def _load_clamped_index(ids: cute.Tensor, slot, limit: Int32) -> Int32:
    """Load ``ids[slot]`` as ``Int32``, returning ``-1`` past ``top_k`` or outside ``[0, limit)``."""
    result = Int32(-1)
    bound = Int64(ids.shape[0]) if const_expr(isinstance(slot, Int64)) else ids.shape[0]
    if slot < bound:
        raw = ids[slot]
        if const_expr(ids.element_type is Int64):
            result = cutlass.select_((raw >= Int64(0)) & (raw < Int64(limit)), Int32(raw), Int32(-1))
        else:
            result = cutlass.select_((raw >= Int32(0)) & (raw < limit), raw, Int32(-1))
    return result


@dataclass(frozen=True)
class CpAsyncGather2Cta:
    """Gather a pair's score operands by key, but its PV operand by feature."""

    indices: cute.Tensor
    tid: Int32
    rank: Int32
    limit: Int32

    @cute.jit
    def key(self, block: Int32) -> Int32:
        """Load one coalesced key index per thread (16 consecutive keys per half-warp)."""
        slot = Int64(128) * Int64(block) + Int64(cute.make_layout((16, 2, 4), stride=(1, 64, 16))(self.tid))
        return _load_clamped_index(self.indices, slot, self.limit)

    @cute.jit
    def copy(
        self,
        key: Int32,
        src: cute.Tensor,
        dst: cute.Tensor,
        stage: cutlass.Constexpr[int],
        column: Int32,
        rows: cutlass.Constexpr[int],
        cols: cutlass.Constexpr[int],
        transpose: cutlass.Constexpr[bool],
    ):
        """Gather one 128-byte-swizzled SMEM stage from global KV via ``cp.async``.

        Reindexes ``((B_MN, B_K), MMA_N, MMA_K, stage)`` into logical ``(key, feature, stage)``.
        K-major ``V``/``K`` (``transpose=False``) and MN-major ``Vt`` (``transpose=True``, where
        MMA N is feature and K is key) both place 8 contiguous BF16 features on one 16-byte
        ``cp.async`` vector. SW128 repeats every eight 128-byte rows and successive shuffles are
        4 rows apart (the second quartet of ``Vt`` starts 64 rows later), so only two swizzled
        base addresses stay live and the remaining offsets fold into LDGSTS immediates across
        contiguous 64-column segments and stages.
        """
        order = (1, 0, 2) if const_expr(transpose) else (0, 1, 2)
        tile = cute.composition(dst, cute.make_ordered_layout((rows, cols, cute.size(dst, mode=[3])), order=order))
        group = self.tid % 32 // 8
        lane_offset = 0 if const_expr(transpose) else 16 * self.rank
        first_row = 16 * (self.tid // 32) + group
        col = (self.tid % 8) * 8
        base0 = swizzled_smem_addr(tile, first_row, col, 0)
        base1 = swizzled_smem_addr(tile, first_row + 4, col, 0)
        for m in cutlass.range_constexpr(rows // 16):
            index = cute.arch.shuffle_sync(key, group + 4 * m + lane_offset)
            valid = index >= 0
            # Invalid keys must not read GMEM, even when the backing allocation is empty.
            # src_size=0 still writes all sixteen zero bytes to SMEM.
            ptr = src.iterator + Int64(index) * src.stride[0] + column + col
            for segment in cutlass.range_constexpr(cols // 64):
                base = base1 if const_expr(m % 2) else base0
                addr = base + (8 * ((m % 4) // 2) + 64 * (m // 4) + rows * segment) * 128 + stage * rows * cols * 2
                cp_async_16b(addr, (ptr + 64 * segment).toint(), valid)


@dataclass(frozen=True)
class MLAParams:
    """The two GEMMs, their TMA coordinate views and the token-major launch ABI."""

    qk_mma: cute.TiledMma
    pv_mma: cute.TiledMma
    qv_tma: cute.CopyAtom
    qv_view: cute.Tensor
    q_tma: cute.CopyAtom | None
    q_view: cute.Tensor | None
    v: cute.Tensor
    k: cute.Tensor | None
    indices: cute.Tensor
    cu_q: cute.Tensor | None
    cu_k: cute.Tensor | None
    sink: cute.Tensor | None
    out: cute.Tensor
    lse: cute.Tensor
    saved_p: cute.Tensor | None
    row_max: cute.Tensor | None
    o_lo: cute.Tensor | None
    bwd_max: cute.Tensor | None
    bwd_inv_sum: cute.Tensor | None
    scale: Float32
    s_layout: cute.Layout
    o_layout: cute.Layout


class SparseMlaFwdKernel(WarpSpecialized):
    """2-CTA sparse MLA forward: one query token per CTA pair across 128 head rows.

    Partitioning across the ``CtaPair`` (rows ``>= H`` are zero-filled by TMA and never stored):
      - Leader CTA (rank 0): heads ``0..63``, QK keys ``0..63`` of each 128-key block, and PV
        feature quarters ``0..127`` and ``256..383``.
      - Peer CTA (rank 1): heads ``64..127``, QK keys ``64..127`` of each 128-key block, and PV
        feature quarters ``128..255`` and ``384..511``.

    Both CTAs hold their 64 rows of stationary ``Qv`` (two 256-col halves) and optional 64-col
    RoPE ``Q``. QK runs ``128 x 128`` and PV runs two ``128 x 256`` halves in descending block
    order so QK for block ``i-1`` overlaps softmax and PV of block ``i``.
    """

    def __init__(
        self,
        nheads: int,
        has_rope: bool,
        causal: bool,
        varlen: bool,
        store_p: bool,
        store_o_lo: bool,
        sink_dtype: type | None,
        use_ldred_rowmax: bool = False,
        store_bwd_stats: bool = False,
        index_dtype: type = Int32,
    ):
        if not 1 <= nheads <= 128:
            raise ValueError(f"expected 1 <= H <= 128, got {nheads}")
        if index_dtype not in (Int32, Int64):
            raise ValueError(f"expected Int32 or Int64 index_dtype, got {index_dtype}")
        self.nheads = nheads
        self.has_rope, self.causal, self.varlen = has_rope, causal, varlen
        self.store_p, self.store_o_lo = store_p, store_o_lo
        self.sink_dtype = None if sink_dtype is None else cute_dtype(sink_dtype).cute_type
        self.has_sink = self.sink_dtype is not None
        self.use_ldred_rowmax = bool(use_ldred_rowmax)
        self.store_bwd_stats = bool(store_bwd_stats)
        self.index_dtype = index_dtype
        self.cluster = CtaPair()
        self.work = WorkStream(mapping=Raster(), schedule=ClusterLaunchControl(stages=1), scheduler_warp=10)
        self.softmax_bar = NamedBarrier(128)
        self.smem_plan = SmemPlan()
        buf = self.smem_plan.buffer
        buf("row_reduce", Float32)
        final = buf("final", Float32)
        scale = buf("scale", Float32)
        mask = buf("bitmask", Uint32)
        qv = buf("Qv", BFloat16, align=1024)
        v = buf("V", BFloat16, align=1024)
        vt = buf("Vt", BFloat16, align=1024, overlaps=v)
        prob = buf("P", BFloat16, align=1024)
        if has_rope:
            q = buf("Q", BFloat16, align=1024)
            k = buf("K", BFloat16, align=1024)
            self.q = Ring(1, Tma(64 * 64 * 2), Umma, buffer=q)
            self.k = Ring(1, Warps, Umma, buffer=k, commit_fence=())
        else:
            self.q = Ring(1, Warps, Umma)
            self.k = Ring(1, Warps, Umma)
        self.k_cpasync = Barriers(1, counts=128)
        self.v_cpasync = Barriers(4, counts=128)
        # K and V have no commit fence: the copy warps fence their own cp.async writes
        # (_arrive_completed), and the relay that publishes the stages writes nothing.
        self.v = Ring(4, Warps, Umma, buffer={"V": v, "Vt": vt}, commit_fence=())
        self.qv = Ring(2, Tma(64 * 256 * 2), Umma, buffer=qv)
        self.bitmask = Ring(2, Threads, Threads, buffer=mask)
        self.s = Ring(2, Umma, Threads, release_fence="tmem_load")
        self.p_ready = Ring(1, Threads, Umma, buffer=prob)
        self.o = Slots(2, Umma, Threads, release_fence=("tmem_load", "tmem_store"))
        self.stats = Ring(2, Threads, Threads, buffer=scale)
        self.final_stats = Ring(1, Threads, Threads, buffer=final)
        self.tmem_plan = TmemPlan().region("S", 64, 2).region("O", 128, 2)

    @cute.jit
    def __call__(
        self,
        qv: cute.Tensor,
        v: cute.Tensor,
        indices: cute.Tensor,
        q: cute.Tensor | None,
        k: cute.Tensor | None,
        cu_q: cute.Tensor | None,
        cu_k: cute.Tensor | None,
        sink: cute.Tensor | None,
        out: cute.Tensor,
        lse: cute.Tensor,
        saved_p: cute.Tensor | None,
        row_max: cute.Tensor | None,
        o_lo: cute.Tensor | None,
        bwd_max: cute.Tensor | None,
        bwd_inv_sum: cute.Tensor | None,
        scale: Float32,
        stream: cuda.CUstream,
    ):
        major = cute.nvgpu.OperandMajorMode
        group = self.cluster.cta_group
        qk_mma = sm100_utils.make_trivial_tiled_mma(BFloat16, BFloat16, major.K, major.K, Float32, group, (128, 128))
        pv_mma = sm100_utils.make_trivial_tiled_mma(BFloat16, BFloat16, major.K, major.MN, Float32, group, (128, 256))
        latent_tile, rope_tile, pv_tile = (128, 128, 256), (128, 128, 64), (128, 256, 128)
        qv_l = sm100_utils.make_smem_layout_a(qk_mma, latent_tile, BFloat16, 2)
        v_l = sm100_utils.make_smem_layout_b(qk_mma, latent_tile, BFloat16, 4)
        vt_l = sm100_utils.make_smem_layout_b(pv_mma, pv_tile, BFloat16, 4)
        p_l = sm100_utils.make_smem_layout_a(pv_mma, pv_tile, BFloat16, 1)
        load = cpasync.CopyBulkTensorTileG2SOp(group)
        vmnk = self.cluster.layout_vmnk().shape

        def stationary_tma(x, layout, tile):
            # Keep H and token on distinct descriptor modes. TMA must clip a padded
            # CTA at the end of this token, not read the next token's first heads.
            heads = cute.make_tensor(x.iterator, cute.select(x.layout, mode=[2, 3, 1, 0]))
            return cute.nvgpu.make_tiled_tma_atom_A(
                load,
                heads,
                cute.select(layout, mode=[0, 1, 2]),
                tile,
                qk_mma,
                vmnk,
            )

        qv_tma, qv_view = stationary_tma(qv, qv_l, latent_tile)
        q_l = k_l = q_tma = q_view = None
        if const_expr(self.has_rope):
            q_l = sm100_utils.make_smem_layout_a(qk_mma, rope_tile, BFloat16, 1)
            k_l = sm100_utils.make_smem_layout_b(qk_mma, rope_tile, BFloat16, 1)
            q_tma, q_view = stationary_tma(q, q_l, rope_tile)
        s_layout = qk_mma.make_fragment_C(qk_mma.partition_shape_C((128, 128))).layout
        o_layout = pv_mma.make_fragment_C(pv_mma.partition_shape_C((128, 256))).layout
        params = MLAParams(
            qk_mma,
            pv_mma,
            qv_tma,
            qv_view,
            q_tma,
            q_view,
            v,
            k,
            indices,
            cu_q,
            cu_k,
            sink,
            out,
            lse,
            saved_p,
            row_max,
            o_lo,
            bwd_max,
            bwd_inv_sum,
            scale,
            s_layout,
            o_layout,
        )
        bound = self.work.bind((qv.shape[1], 1, qv.shape[0]))
        self.kernel.set_name_prefix("sparse_mla_fwd")
        self.kernel(params, (qv_l, v_l, vt_l, p_l, q_l, k_l), bound).launch(**self.launch_config(bound), stream=stream)

    @cute.kernel
    def kernel(self, p: MLAParams, operand_layouts, bound):
        qv, v, vt, prob, q, k = operand_layouts
        layouts = {
            "row_reduce": cute.make_layout((64, 2)),
            "final": cute.make_layout((64, 3, 1)),
            "scale": cute.make_layout((64, 2)),
            "bitmask": cute.make_layout((4, 2)),
            "Qv": qv,
            "V": v,
            "Vt": vt,
            "P": prob,
        }
        if const_expr(self.has_rope):
            layouts["Q"], layouts["K"] = q, k
        self.begin_roles(work=bound, layouts=layouts)
        self.run_roles(p)

    @role(9, regs=96, cta="leader")
    @cute.jit
    def mma(
        self,
        p: MLAParams,
        *,
        qv: Consumer,
        q: Consumer,
        k: Consumer,
        v: Consumer,
        p_ready: Consumer,
        s: Producer,
        o: Producer,
        tmem: Tmem,
        work: WorkCursor,
    ):
        """Leader-CTA MMA role: issue 2-CTA QK and PV tiles while holding Q stationary.

        Overlaps QK for block ``i-1`` ahead of PV for block ``i`` so softmax runs
        concurrently with the next score dot product.
        """
        qv = qv.views(Qv=StageView(p.qk_mma.make_fragment_A(self.buffer("Qv")), axis=3))
        if const_expr(self.has_rope):
            q = q.views(Q=StageView(p.qk_mma.make_fragment_A(self.buffer("Q")), axis=3))
            k = k.views(K=StageView(p.qk_mma.make_fragment_B(self.buffer("K")), axis=3))
        v = v.views(
            V=StageView(p.qk_mma.make_fragment_B(self.buffer("V")), axis=3),
            Vt=StageView(p.pv_mma.make_fragment_B(self.buffer("Vt")), axis=3),
        )
        p_ready = p_ready.views(P=StageView(p.pv_mma.make_fragment_A(self.buffer("P")), axis=3))
        blocks = (p.indices.shape[2] + 127) // 128
        while work.valid:
            qh = q.wait() if const_expr(self.has_rope) else None
            h0 = qv.wait()
            h1 = qv.wait()
            qv_tiles = h0.view(read=True, by="umma"), h1.view(read=True, by="umma")
            rope = qh.view(read=True, by="umma") if const_expr(self.has_rope) else None
            s, k, v = self._score(p, s, k, v, tmem, qv_tiles, rope)
            for i in cutlass.range(blocks - 1, unroll=1):
                s, k, v = self._score(p, s, k, v, tmem, qv_tiles, rope)
                o, p_ready, v = self._values(p, o, p_ready, v, tmem, i != 0)
            if const_expr(self.has_rope):
                qh.release()
            h0.release()
            h1.release()
            o, p_ready, v = self._values(p, o, p_ready, v, tmem, blocks != 1)
            work.advance()
        return qv, q, k, v, p_ready, s, o, work

    @cute.jit
    def _access_score_slot(self, tmem, index, by: cutlass.Constexpr[str]):
        """Zero-IR TMEM ownership annotation for warpdrive's ``checked=True`` alias/fence checker.

        Emits no PTX or synchronization (unlike ``Turnstile``): ``Tmem.access`` runs at Python
        trace time and requires a constant ``int`` slot, while the 2-stage ``s`` ring's
        ``sh.index`` is a runtime ``Int32`` whose parity persists across odd-block tokens.
        Branching on ``index == 0`` lets CuTeDSL trace both constant slots statically.
        """
        write = const_expr(by == "umma")
        if index == 0:
            tmem.access("S", 0, read=not write, write=write, by=by)
        else:
            tmem.access("S", 1, read=not write, write=write, by=by)

    def _score(self, p, s, k, v, tmem, qv_tiles, rope):
        """Issue one 128x128 QK block (optional RoPE K plus both 256-col V halves) into TMEM ``S``."""
        with s.produce() as sh:
            self._access_score_slot(tmem, sh.index, "umma")
            acc = cute.make_tensor(tmem.ptr("S") + sh.index * 64, p.s_layout)
            if self.has_rope:
                with k.consume() as kh:
                    _umma(p.qk_mma, acc, rope, kh.view(read=True, by="umma"), False)
            for split in range(2):
                with v.consume() as vh:
                    _umma(
                        p.qk_mma, acc, qv_tiles[split], vh.view("V", read=True, by="umma"), self.has_rope or split != 0
                    )
        return s, k, v

    def _values(self, p, o, p_ready, v, tmem, accumulate):
        """Issue both 128x256 PV halves from SMEM ``P`` and ``Vt`` into TMEM ``O``."""
        with p_ready.consume() as ph:
            prob = ph.view(read=True, by="umma")
            for split in range(2):
                with v.consume() as vh, o.produce(split):
                    acc = cute.make_tensor(tmem.view("O", split, write=True, by="umma"), p.o_layout)
                    _umma(p.pv_mma, acc, prob, vh.view("Vt", read=True, by="umma"), accumulate)
        return o, p_ready, v

    @role(8, regs=96)
    @cute.jit
    def load(self, p: MLAParams, *, qv: Producer, q: Producer, work: WorkCursor):
        """TMA role: load stationary ``Qv`` (two 256-col halves) and optional 64-col RoPE ``Q``."""
        thr = p.qk_mma.get_slice(self.cluster.rank())
        while work.valid:
            token, _, batch = work.item
            if const_expr(self.has_rope):
                gq = cute.local_tile(p.q_view[None, None, token, batch], (128, 64), (0, 0))
                sq, gq = tma_partition_tiles(p.q_tma, self.buffer("Q"), thr.partition_A(gq))
                q = q.views(Q=StageView(sq, axis=1))
                with q.produce() as h:
                    cute.copy(p.q_tma, gq, h.view(write=True, by="tma"), tma_bar_ptr=h.barrier)
            gqv = cute.local_tile(p.qv_view[None, None, token, batch], (128, 256), (0, None))
            sqv, gqv = tma_partition_tiles(p.qv_tma, self.buffer("Qv"), thr.partition_A(gqv))
            qv = qv.views(Qv=StageView(sqv, axis=1))
            for split in cutlass.range_constexpr(2):
                with qv.produce() as h:
                    cute.copy(p.qv_tma, gqv[None, split], h.view(write=True, by="tma"), tma_bar_ptr=h.barrier)
            work.advance()
        return qv, q, work

    @cute.jit
    def _relay_pair(self, v, v_cpasync):
        """Wait on two consecutive local ``v_cpasync`` barriers and publish both stages to ``mma``."""
        for _ in cutlass.range_constexpr(2):
            with v.produce() as h:
                cute.arch.mbarrier_wait(v_cpasync + h.index, h.phase ^ 1)
        return v

    @role(11, regs=96)
    @cute.jit
    def relay(
        self, p: MLAParams, *, k: Producer, v: Producer, k_cpasync: Barriers, v_cpasync: Barriers, work: WorkCursor
    ):
        """Relay role: bridge ``cpasync_load`` local barriers into cluster-leader ``k``/``v`` rings.

        The copy warps already waited on each pair-scoped empty stage and fenced their
        completed ``cp.async`` writes; acquiring the stage here publishes it to ``mma``.
        """
        blocks = (p.indices.shape[2] + 127) // 128
        while work.valid:
            if const_expr(self.has_rope):
                with k.produce() as h:
                    cute.arch.mbarrier_wait(k_cpasync, h.phase ^ 1)
            v = self._relay_pair(v, v_cpasync)
            for _ in cutlass.range(blocks - 1, unroll=1):
                if const_expr(self.has_rope):
                    with k.produce() as h:
                        cute.arch.mbarrier_wait(k_cpasync, h.phase ^ 1)
                v = self._relay_pair(v, v_cpasync)
                v = self._relay_pair(v, v_cpasync)
            v = self._relay_pair(v, v_cpasync)
            work.advance()
        return k, v, work

    @cute.jit
    def _arrive_completed(self, k_cpasync, v_cpasync, pending):
        """Fence completed ``cp.async`` writes into the async proxy and arrive on ``pending`` (4=K, -1=none)."""
        fence_async_shared()
        if pending == 4:
            cute.arch.mbarrier_arrive(k_cpasync)
        elif pending >= 0:
            cute.arch.mbarrier_arrive(v_cpasync + pending)

    @cute.jit
    def _publish(self, k_cpasync, v_cpasync, pending, issued):
        """Commit ``issued`` and signal ``pending`` once at most one ``cp.async`` group remains in flight."""
        # Keeping one copy group in flight lets publication trail empty waits;
        # two groups measured slower and three hung.
        cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(1)
        self._arrive_completed(k_cpasync, v_cpasync, pending)
        return issued

    @cute.jit
    def _gather_v_pair(
        self,
        gather,
        key,
        v,
        empty,
        k_cpasync,
        v_cpasync,
        phase,
        first_stage: cutlass.Constexpr[int],
        transpose: cutlass.Constexpr[bool],
        pending,
    ):
        """Gather two consecutive ``V`` (QK) or ``Vt`` (PV) SMEM halves into stages ``first_stage+{0,1}``."""
        for split in cutlass.range_constexpr(2):
            stage = first_stage + split
            cute.arch.mbarrier_wait(empty + stage, phase)
            if const_expr(transpose):
                gather.copy(key, v, self.buffer("Vt"), stage, 256 * split + 128 * gather.rank, 128, 128, True)
            else:
                gather.copy(key, v, self.buffer("V"), stage, 256 * split, 64, 256, False)
            pending = self._publish(k_cpasync, v_cpasync, pending, Int32(stage))
        return pending

    @cute.jit
    def _gather_score(
        self,
        gather,
        block,
        v,
        k,
        k_empty,
        k_cpasync,
        k_phase,
        v_empty,
        v_cpasync,
        v_phase,
        first_stage: cutlass.Constexpr[int],
        bitmask,
        pending,
    ):
        """Gather one 128-key block's QK operands (optional RoPE ``K`` + two ``V`` halves) and publish its bitmask."""
        key = gather.key(block)
        if const_expr(self.has_rope):
            cute.arch.mbarrier_wait(k_empty, k_phase)
            gather.copy(key, k, self.buffer("K"), 0, 0, 64, 64, False)
            pending = self._publish(k_cpasync, v_cpasync, pending, Int32(4))
        pending = self._gather_v_pair(
            gather, key, v, v_empty, k_cpasync, v_cpasync, v_phase, first_stage, False, pending
        )
        mask = cute.arch.vote_ballot_sync(key >= 0)
        with bitmask.produce() as h:
            # The two half warps loaded keys [16*w,16*w+15] and that range + 64.
            # Store their two disjoint halfwords in natural key order.
            halves = cute.recast_tensor(h.view(write=True), cutlass.Uint16)
            lane = gather.tid % 32
            if lane % 16 == 0:
                halves[gather.tid // 32 + 4 * (lane // 16)] = cutlass.Uint16(mask >> lane)
        return key, bitmask, pending

    @role(range(12, 16), regs=144)
    @cute.jit
    def cpasync_load(
        self,
        p: MLAParams,
        *,
        k_cpasync: Barriers,
        v_cpasync: Barriers,
        bitmask: Producer,
        work: WorkCursor,
        me: Local,
    ):
        """Gather role: copy sparse KV rows via ``cp.async`` and emit key-validity bitmasks.

        Waits directly on the raw ``k``/``v`` empty barriers (rather than holding a ``Ring``
        producer) so one ``cp.async`` group can stay in flight across stages while ``relay``
        publishes completed stages to the cluster leader.
        """
        v_empty = self.barrier_ptr("v") + 4
        k_empty = self.barrier_ptr("k") + 1
        blocks = (p.indices.shape[2] + 127) // 128
        # Raw Ring empty barriers start at phase 0, so waiting on phase 1 succeeds on the first pass.
        # k has 1 stage (k_phase flips every score). v has 4 stages: each block uses (0, 1) then
        # (2, 3), so v_phase flips once per full 4-stage wrap before reusing stages (0, 1).
        k_phase = v_phase = Int32(1)
        pending = Int32(-1)
        while work.valid:
            token, _, batch = work.item
            k_off, limit = resolve_kv_span(
                p.cu_q, p.cu_k, token, me.lane, p.indices.shape[1], p.v.shape[1], varlen=self.varlen, causal=self.causal
            )
            gather = CpAsyncGather2Cta(p.indices[Int64(batch), Int64(token), None], me.tid, self.cluster.rank(), limit)
            v = cute.domain_offset((k_off, 0), p.v[batch, None, 0, None])
            k = cute.domain_offset((k_off, 0), p.k[batch, None, 0, None]) if const_expr(self.has_rope) else None
            # Stage order: score(last); [score(next), PV(previous)]*; PV(0).
            # Four V stages per block means the stage returns to zero at every token,
            # but both barrier parities must survive the work cursor's advances.
            key, bitmask, pending = self._gather_score(
                gather,
                blocks - 1,
                v,
                k,
                k_empty,
                k_cpasync,
                k_phase,
                v_empty,
                v_cpasync,
                v_phase,
                0,
                bitmask,
                pending,
            )
            k_phase ^= 1
            for i in cutlass.range(blocks - 1, unroll=1):
                next_key, bitmask, pending = self._gather_score(
                    gather,
                    blocks - 2 - i,
                    v,
                    k,
                    k_empty,
                    k_cpasync,
                    k_phase,
                    v_empty,
                    v_cpasync,
                    v_phase,
                    2,
                    bitmask,
                    pending,
                )
                k_phase ^= 1
                v_phase ^= 1
                pending = self._gather_v_pair(gather, key, v, v_empty, k_cpasync, v_cpasync, v_phase, 0, True, pending)
                key = next_key
            pending = self._gather_v_pair(gather, key, v, v_empty, k_cpasync, v_cpasync, v_phase, 2, True, pending)
            v_phase ^= 1
            # Publish the last stage before advancing: the next work item waits for the MMA
            # to finish this one, which needs that stage.
            cute.arch.cp_async_wait_group(0)
            self._arrive_completed(k_cpasync, v_cpasync, pending)
            pending = Int32(-1)
            work.advance()
        return bitmask, work

    @role(range(4), regs=160)
    @cute.jit
    def softmax(
        self,
        p: MLAParams,
        *,
        s: Consumer,
        bitmask: Consumer,
        p_ready: Producer,
        stats: Producer,
        final_stats: Producer,
        work: WorkCursor,
        tmem: Tmem,
        me: Local,
    ):
        """Softmax role: mask scores, update online row max/sum, write BF16 ``P`` and forward stats."""
        tid = me.tmem_row
        row, half = tid % 64, tid // 64
        head = self.cluster.rank() * 64 + row
        s_tile = cute.make_tensor(tmem.ptr("S"), p.s_layout)[(None, None), 0, 0]
        ld_op = (
            tcgen05.copy.LdRed32x32bOp(tcgen05.copy.Repetition(32))
            if const_expr(self.use_ldred_rowmax)
            else tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(32))
        )
        atom_ld = cute.make_copy_atom(ld_op, Float32)
        tiled_ld = tcgen05.make_tmem_copy(atom_ld, s_tile)
        ld = tiled_ld.get_slice(tid)
        tS = ld.partition_S(s_tile)
        cS = p.qk_mma.get_slice(self.cluster.rank()).partition_C(cute.make_identity_tensor((128, 128)))
        r_shape = ld.partition_D(cS[(None, None), 0, 0]).shape
        atom_st = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), cutlass.BFloat16, num_bits_per_copy=128)
        st = cute.make_tiled_copy_D(atom_st, tiled_ld).get_slice(tid)
        smem_p = cute.composition(self.buffer("P"), cute.make_ordered_layout((64, 128, 1), order=(0, 1, 2)))
        tP = st.partition_D(smem_p)
        scratch = self.buffer("row_reduce")
        blocks = (p.indices.shape[2] + 127) // 128
        scale_log2 = p.scale * math.log2(math.e)
        tmem.skip_teardown_drain("store", reason="softmax only loads score accumulators")

        while work.valid:
            token, _, batch = work.item
            running_max = Float32(-Float32.inf)
            running_sum = Float32(0)
            for step in cutlass.range(blocks, unroll=1):
                block = blocks - 1 - step
                r = cute.make_rmem_tensor(r_shape, Float32)
                r_max = (
                    cute.make_rmem_tensor(((1, 1), *r_shape[1:]), Float32)
                    if const_expr(self.use_ldred_rowmax)
                    else None
                )
                with s.consume() as sh:
                    self._access_score_slot(tmem, sh.index, "threads")
                    tS_slot = cute.make_tensor(tS.iterator + 64 * sh.index, tS.layout)
                    if const_expr(self.use_ldred_rowmax):
                        cute.copy(ld, tS_slot, (r, r_max))
                    else:
                        cute.copy(ld, tS_slot, r)
                # Across the CTA, two TMEM lanes hold the two 64-column halves of the same row.
                # On SM103 (GB300), LdRed returns each 32-key chunk's hardware max alongside the
                # load; because ``bits`` is shared across all heads, checking all-valid masks is
                # warp-uniform and avoids zero-filled invalid keys polluting negative maxima.
                local_max = running_max
                with bitmask.consume() as bm:
                    bits = bm.view(read=True)
                    if const_expr(self.use_ldred_rowmax):
                        for word in cutlass.range_constexpr(2):
                            mask = bits[half * 2 + word]
                            if mask == Uint32(0xFFFFFFFF):
                                local_max = cute.arch.fmax(local_max, r_max[word])
                            else:
                                for j in cutlass.range_constexpr(32):
                                    i = word * 32 + j
                                    val = r[i] if ((mask >> j) & 1) != 0 else -Float32.inf
                                    r[i] = val
                                    local_max = cute.arch.fmax(local_max, val)
                    else:
                        for word in cutlass.range_constexpr(2):
                            mask = bits[half * 2 + word]
                            for j in cutlass.range_constexpr(32):
                                i = word * 32 + j
                                r[i] = r[i] if ((mask >> j) & 1) != 0 else -Float32.inf
                        local_max = (
                            cute.make_tensor(r.iterator, cute.make_layout(64))
                            .load()
                            .reduce(cute.ReductionOp.MAX, running_max, 0)
                        )
                scratch[row, half] = local_max
                self.softmax_bar.sync()
                running_max, safe_max, acc_scale = _update_running_max(
                    scratch[row, 0], scratch[row, 1], running_max, scale_log2
                )
                with stats.produce() as stat:
                    if half == 0:
                        stat.view(write=True)[row] = acc_scale
                if cutlass.const_expr(self.store_p):  # noqa: SIM102 (static, then dynamic)
                    if (half == 0) & (head < self.nheads):
                        p.row_max[batch, token, block, head] = safe_max

                p_ready = _exp_and_store_p(
                    p,
                    r,
                    safe_max,
                    scale_log2,
                    p_ready,
                    st,
                    tP,
                    batch,
                    token,
                    head,
                    half,
                    block,
                    n=64,
                    nheads=self.nheads,
                    store_p=self.store_p,
                )
                running_sum = _accumulate_row_sum(r, running_sum * acc_scale, 64)
                # Neither warp may overwrite its half of scratch before the other warp has read it.
                self.softmax_bar.sync()

            final_stats = _store_final_stats(final_stats, row, half, running_max, running_sum)
            work.advance()
        return s, bitmask, p_ready, stats, final_stats, work

    @role(range(4, 8), regs=112)
    @cute.jit
    def correction(
        self,
        p: MLAParams,
        *,
        stats: Consumer,
        final_stats: Consumer,
        o: Consumer,
        work: WorkCursor,
        tmem: Tmem,
        me: Local,
    ):
        """Correction/epilogue role: rescale TMEM ``O``, merge sink into ``LSE``, and store BF16 ``O``/``O_lo``."""
        return _run_mla_correction(
            p,
            stats,
            final_stats,
            o,
            work,
            tmem,
            me,
            epochs=(p.indices.shape[2] + 127) // 128,
            head_offset=self.cluster.rank() * 64,
            nheads=self.nheads,
            has_sink=self.has_sink,
            store_o_lo=self.store_o_lo,
            store_bwd_stats=self.store_bwd_stats,
        )


@cute.jit
def resolve_varlen_kv_span(
    cu_q: cute.Tensor,
    cu_k: cute.Tensor,
    token: Int32,
    lane: Int32,
    *,
    causal: cutlass.Constexpr[bool],
) -> tuple[Int32, Int32]:
    """Warp-collective document lookup returning ``(k_off, valid_k_limit)``.

    Packed capacity past the last document (``token >= cu_q[num_docs]``) safely avoids
    reading ``cu_k[num_docs + 1]`` and returns ``valid_k_limit == 0`` even under causal
    masking."""
    docs = cu_q.shape[0] - 1
    doc, start, end = find_sequence_warp(cu_q, docs, token, lane)
    k_off = cu_k[doc]
    sk = Int32(0)
    if doc < docs:
        sk = cu_k[doc + 1] - k_off
    limit = sk - (end - start) + (token - start) + 1 if const_expr(causal) else sk
    limit = cutlass.select_(doc < docs, limit, Int32(0))
    return k_off, limit


@cute.jit
def resolve_kv_span(
    cu_q: cute.Tensor | None,
    cu_k: cute.Tensor | None,
    token: Int32,
    lane: Int32,
    sq: Int32,
    sk: Int32,
    *,
    varlen: cutlass.Constexpr[bool],
    causal: cutlass.Constexpr[bool],
) -> tuple[Int32, Int32]:
    """Return ``(k_off, valid_k_limit)`` for either packed varlen or dense batched queries."""
    if const_expr(varlen):
        return resolve_varlen_kv_span(cu_q, cu_k, token, lane, causal=causal)
    limit = sk - sq + token + 1 if const_expr(causal) else sk
    return Int32(0), limit


@cute.jit
def _accumulate_row_sum(r: cute.Tensor, old: Float32, n: cutlass.Constexpr[int]) -> Float32:
    """Sum ``n`` (multiple of 8) unquantized FP32 probabilities into ``old`` via four ``fp32x2`` chains."""
    sums = [cute.arch.add_packed_f32x2((old, Float32(0.0)), (r[0], r[1]))]
    for j in cutlass.range_constexpr(1, 4):
        sums.append((r[2 * j], r[2 * j + 1]))
    for i in cutlass.range_constexpr(8, n, 8):
        for j in cutlass.range_constexpr(4):
            sums[j] = cute.arch.add_packed_f32x2(sums[j], (r[i + 2 * j], r[i + 2 * j + 1]))
    left = cute.arch.add_packed_f32x2(sums[0], sums[1])
    right = cute.arch.add_packed_f32x2(sums[2], sums[3])
    total = cute.arch.add_packed_f32x2(left, right)
    return total[0] + total[1]


@cute.jit
def _center_scale_exp2(r: cute.Tensor, safe_max: Float32, scale_log2: Float32, n: cutlass.Constexpr[int]) -> None:
    """Center ``n`` scores around ``safe_max`` before scaling so ``score == safe_max`` gives exact ``exp2(0)``.

    An FMA with bias ``-max * scale_log2`` keeps that product's rounding error, which exceeds
    ``2**8`` once logits reach ``~1e11`` (BF16 ``Q = K = 16000`` at ``D = 512``).
    """
    for i in cutlass.range_constexpr(0, n, 2):
        centered = cute.arch.sub_packed_f32x2((r[i], r[i + 1]), (safe_max, safe_max))
        a, b = cute.arch.mul_packed_f32x2(centered, (scale_log2, scale_log2))
        r[i] = cute.math.exp2(a, fastmath=True)
        r[i + 1] = cute.math.exp2(b, fastmath=True)


@cute.jit
def _update_running_max(
    m0: Float32, m1: Float32, running_max: Float32, scale_log2: Float32
) -> tuple[Float32, Float32, Float32]:
    """Merge two half-row maxima and return ``(new_max, safe_max, acc_scale)``."""
    new_max = cute.arch.fmax(m0, m1)
    safe_max = new_max if new_max != -Float32.inf else Float32(0.0)
    acc_scale = cute.math.exp2((running_max - safe_max) * scale_log2)
    return new_max, safe_max, acc_scale


@cute.jit
def _exp_and_store_p(
    p,
    r,
    safe_max: Float32,
    scale_log2: Float32,
    p_ready: Producer,
    st,
    tP,
    batch,
    token,
    head,
    half: Int32,
    block,
    *,
    n: cutlass.Constexpr[int],
    nheads: cutlass.Constexpr[int],
    store_p: cutlass.Constexpr[bool],
    skip_fence: cutlass.Constexpr[str | None] = None,
    reason: cutlass.Constexpr[str | None] = None,
) -> Producer:
    """Exponentiate centered scores, cast to BF16 ``P`` in SMEM, and optionally store ``saved_p``."""
    _center_scale_exp2(r, safe_max, scale_log2, n)
    rP = cute.make_rmem_tensor_like(r, BFloat16)
    rP.store(r.load().to(BFloat16))
    with p_ready.produce(skip_fence=skip_fence, reason=reason) as ph:
        ph.access(write=True)
        cute.copy(st, st.retile(rP), tP[None, None, None, 0])
    if const_expr(store_p):  # noqa: SIM102 (static, then dynamic)
        if head < nheads:
            gP = cute.local_tile(p.saved_p[batch, token, head, None], (n,), (2 * block + half,))
            cute.autovec_copy(cute.make_tensor(rP.iterator, cute.make_layout(n)), gP)
    return p_ready


@cute.jit
def _store_final_stats(
    final_stats: Producer,
    row: Int32,
    half: Int32,
    running_max: Float32,
    running_sum: Float32,
    *,
    skip_fence: cutlass.Constexpr[str | None] = None,
    reason: cutlass.Constexpr[str | None] = None,
) -> Producer:
    """Publish each half-row sum and the row running maximum to correction."""
    with final_stats.produce(skip_fence=skip_fence, reason=reason) as f:
        data = f.view(write=True)
        data[row, half + 1] = running_sum
        if half == 0:
            data[row, 0] = running_max
    return final_stats


@cute.jit
def _finalize_mla_softmax(
    p,
    raw_max: Float32,
    denom: Float32,
    b64: Int64,
    t64: Int64,
    h64: Int64,
    head,
    half: Int32,
    *,
    nheads: cutlass.Constexpr[int],
    has_sink: cutlass.Constexpr[bool],
    store_bwd_stats: cutlass.Constexpr[bool],
    delayed_rescale: cutlass.Constexpr[bool],
) -> tuple[Float32, Float32]:
    """Merge optional sink, store ``LSE`` (and optional backward stats), and return ``(pre_scale, scale)``.

    Empty rows (``denom == 0.0``) and ``+inf`` sinks produce ``scale == 0.0``; ``NaN`` sums keep
    ``scale = NaN`` so nonfinite queries propagate ``NaN`` instead of flushing to zero.
    """
    row_max_nat = raw_max * p.scale
    has_keys = denom > 0.0
    is_empty = denom == 0.0
    # Not ``correction``: a local named like its role fails to compile before CuTeDSL 4.8.
    pre_scale = Float32(1.0)
    sink_factor = Float32(1.0)
    sink_nat = -Float32.inf
    if const_expr(has_sink):
        if head < nheads:
            sink_nat = Float32(p.sink[h64])
        if has_keys:
            if sink_nat == Float32.inf:
                pre_scale = Float32(0.0)
                sink_factor = Float32(0.0)
                denom = Float32(1.0)
                row_max_nat = Float32.inf
            elif sink_nat > row_max_nat:
                shift = (row_max_nat - sink_nat) * math.log2(math.e)
                if const_expr(delayed_rescale):
                    # Split extreme negative shifts so large delayed numerators do not
                    # lose precision or flush to zero when exp2(shift) underflows FP32.
                    half_shift = cute.arch.fmax(shift * Float32(0.5), Float32(-126.0))
                    pre_scale = cute.math.exp2(half_shift, fastmath=False)
                    sink_factor = cute.math.exp2(shift - half_shift, fastmath=False)
                    denom = (denom * pre_scale) * sink_factor + 1.0
                else:
                    sink_factor = cute.math.exp2(shift, fastmath=True)
                    denom = denom * sink_factor + 1.0
                row_max_nat = sink_nat
            elif sink_nat != -Float32.inf:
                denom += cute.math.exp2((sink_nat - row_max_nat) * math.log2(math.e), fastmath=True)
    if const_expr(delayed_rescale):
        # Preserve subnormal reciprocals (e.g. denom >= 2**127 under large thresholds).
        scale = Float32(0.0) if is_empty else (sink_factor / denom)
    else:
        scale = Float32(0.0) if is_empty else cute.arch.rcp_approx(denom) * sink_factor
    if (half == 0) & (head < nheads):
        lse = sink_nat
        if has_keys:
            lse = (
                Float32.inf
                if row_max_nat == Float32.inf
                else row_max_nat + cute.math.log2(denom, fastmath=True) * math.log(2.0)
            )
        p.lse[b64, t64, h64] = lse
        if const_expr(store_bwd_stats):
            p.bwd_max[b64, t64, h64] = raw_max
            p.bwd_inv_sum[b64, t64, h64] = scale
    return pre_scale, scale


@cute.jit
def _run_mla_correction(
    p,
    stats: Consumer,
    final_stats: Consumer,
    o: Consumer,
    work: WorkCursor,
    tmem: Tmem,
    me: Local,
    *,
    epochs: Int32,
    head_offset: Int32,
    nheads: cutlass.Constexpr[int],
    has_sink: cutlass.Constexpr[bool],
    store_o_lo: cutlass.Constexpr[bool],
    store_bwd_stats: cutlass.Constexpr[bool],
    delayed_rescale: cutlass.Constexpr[bool] = False,
):
    """Shared 4-warp correction/epilogue loop for 1-CTA and 2-CTA sparse MLA forward.

    Thread mapping: ``row = tid % 64`` (head within the CTA) and ``half = tid // 64``
    (left/right 128-column half of each 256-column TMEM ``O`` split, 4 x 32-col chunks).

    Per query token:
      1. Drop the initial ``stats`` slot (no prior ``O`` before epoch 0).
      2. For each of the remaining ``epochs - 1`` epochs, read ``factor`` from ``stats``;
         if any lane in the warp has ``factor < 1.0`` (``vote_ballot_sync``), rescale both
         TMEM ``O`` splits in place with packed ``fp32x2`` multiplies.
      3. Consume ``final_stats`` (``[row, 0] = raw_max``, ``[row, 1..2] = half sums``),
         merge the optional learnable sink in natural-logit units, and have ``half == 0``
         write ``LSE`` plus optional ``bwd_max`` / ``bwd_inv_sum``.
      4. Normalize both TMEM ``O`` splits and write BF16 ``O`` (and optional BF16 ``O_lo``).
    """
    tid = me.tmem_row
    row, half = tid % 64, tid // 64
    head = head_offset + row
    tiles = [cute.make_tensor(tmem.ptr("O", k), p.o_layout)[(None, None), 0, 0] for k in range(2)]
    atom_ld = cute.make_copy_atom(tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(32)), Float32)
    atom_st = cute.make_copy_atom(tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(32)), Float32)
    ld = tcgen05.make_tmem_copy(atom_ld, tiles[0]).get_slice(tid)
    st = tcgen05.make_tmem_copy(atom_st, tiles[0]).get_slice(tid)
    src = [ld.partition_S(tile) for tile in tiles]
    dst = [st.partition_D(tile) for tile in tiles]
    r_shape = ld.partition_D(cute.make_identity_tensor(tiles[0].shape))[None, None, 0].shape

    while work.valid:
        token, _, batch = work.item
        b64, t64, h64 = Int64(batch), Int64(token), Int64(head)
        stats.consume_unread()  # Nothing precedes the first PV.
        for _ in cutlass.range(epochs - 1, unroll=1):
            with stats.consume() as sh:
                factor = sh.view(read=True)[row]
            rescale = cute.arch.vote_ballot_sync(factor < 1.0) != 0
            for split in cutlass.range_constexpr(2):
                with o.consume(split):
                    if rescale:
                        tmem.access("O", split, read=True, write=True)
                        for chunk in cutlass.range_constexpr(4):
                            tile = src[split][None, None, chunk]
                            r = cute.make_rmem_tensor(r_shape, Float32)
                            cute.copy(ld, tile, r)
                            for i in cutlass.range_constexpr(0, 32, 2):
                                r[i], r[i + 1] = cute.arch.mul_packed_f32x2((r[i], r[i + 1]), (factor, factor))
                            cute.copy(st, r, dst[split][None, None, chunk])

        with final_stats.consume() as f:
            data = f.view(read=True)
            raw_max = data[row, 0]
            denom = data[row, 1] + data[row, 2]
        pre_scale, scale = _finalize_mla_softmax(
            p,
            raw_max,
            denom,
            b64,
            t64,
            h64,
            head,
            half,
            nheads=nheads,
            has_sink=has_sink,
            store_bwd_stats=store_bwd_stats,
            delayed_rescale=delayed_rescale,
        )
        for split in cutlass.range_constexpr(2):
            with o.consume(split):
                tmem.access("O", split, read=True)
                for chunk in cutlass.range_constexpr(4):
                    tile = src[split][None, None, chunk]
                    r = cute.make_rmem_tensor(r_shape, Float32)
                    cute.copy(ld, tile, r)
                    if head < nheads:
                        col_chunk = split * 8 + half * 4 + chunk
                        out = cute.local_tile(p.out[b64, t64, h64, None], (32,), (col_chunk,))
                        if const_expr(delayed_rescale):
                            if scale == Float32(0.0):
                                zeros = cute.make_rmem_tensor((32,), BFloat16)
                                zeros.fill(BFloat16(0.0))
                                out.store(zeros.load())
                            else:
                                rflat = cute.make_tensor(r.iterator, cute.make_layout(32))
                                rvec = rflat.load()
                                scaled = (rvec * pre_scale) * scale if const_expr(has_sink) else rvec * scale
                                out.store(scaled.to(BFloat16))
                        else:
                            rflat = cute.make_tensor(r.iterator, cute.make_layout(32))
                            scaled = rflat.load() * scale
                            hi = scaled.to(BFloat16)
                            out.store(hi)
                            if const_expr(store_o_lo):
                                lo = cute.local_tile(p.o_lo[b64, t64, h64, None], (32,), (col_chunk,))
                                lo.store((scaled - hi.to(Float32)).to(BFloat16))
        work.advance()
    return stats, final_stats, o, work


def _supports_ldred_rowmax(target) -> bool:
    """Return True when ``target`` is SM103+ and supports ``tcgen05.ld.red`` row-max loads."""
    cap = target.effective_capability
    return cap is not None and cap[0] == 10 and cap[1] >= 3


def _effective_scale(head_dim: int, softmax_scale: float | None) -> float:
    """Return the validated positive finite logit scale (defaulting to ``head_dim**-0.5``)."""
    scale = head_dim**-0.5 if softmax_scale is None else float(softmax_scale)
    if not (math.isfinite(scale) and scale > 0):
        raise ValueError("softmax_scale must be finite and positive")
    return scale


def _as_varlen_batched(tensor: torch.Tensor | None, varlen: bool) -> torch.Tensor | None:
    """Add a leading singleton batch axis to varlen tensors for the 4D/3D kernel ABI."""
    return tensor.unsqueeze(0) if varlen and tensor is not None else tensor


def _saves_o_lo(
    save_o_lo: bool | None,
    save: bool,
    q_latent: torch.Tensor,
    kv_latent: torch.Tensor,
    q_rope: torch.Tensor | None,
    k_rope: torch.Tensor | None,
    attention_sink: torch.Tensor | None,
) -> bool:
    """Return whether forward saves the BF16 output rounding residual O_lo."""
    if save_o_lo is not None:
        return save or bool(save_o_lo)
    if save:
        return True
    if not torch.is_grad_enabled():
        return False
    return (
        q_latent.requires_grad
        or kv_latent.requires_grad
        or (q_rope is not None and q_rope.requires_grad)
        or (k_rope is not None and k_rope.requires_grad)
        or (attention_sink is not None and attention_sink.requires_grad)
    )


MlaFwdOutputs = tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]


class _PreparedMlaFwd(NamedTuple):
    """Validated outputs and launch flags produced by ``_validate_and_allocate_mla_fwd``."""

    outputs: MlaFwdOutputs
    scale: float
    save_p: bool
    save_o_lo: bool
    varlen: bool
    nheads: int
    empty: bool


def _validate_bwd_stat_buffer(
    name: str,
    buf: torch.Tensor,
    device: torch.device,
    expected_shape: tuple[int, ...],
    inputs: tuple[torch.Tensor | None, ...],
) -> None:
    if buf.device != device:
        raise ValueError("all sparse MLA tensors must be on the same CUDA device")
    if buf.dtype != torch.float32:
        raise ValueError(f"{name} must have dtype float32, got {buf.dtype}")
    if buf.shape != expected_shape:
        raise ValueError(f"{name}.shape {tuple(buf.shape)} must match {expected_shape}")
    if buf.stride(-1) != 1:
        raise ValueError(f"{name} must be contiguous along the head dimension")
    if not buf.is_contiguous() and layout_overlaps(buf.shape, buf.stride()):
        raise ValueError(f"{name} must not have internally overlapping elements")
    if overlaps_any(buf, inputs):
        raise ValueError(f"{name} must not overlap input tensors")


def _validate_and_allocate_mla_fwd(
    q_latent: torch.Tensor,
    kv_latent: torch.Tensor,
    kv_indices: torch.Tensor,
    *,
    q_rope: torch.Tensor | None,
    k_rope: torch.Tensor | None,
    softmax_scale: float | None,
    attention_sink: torch.Tensor | None,
    cu_seqlens_q: torch.Tensor | None,
    cu_seqlens_k: torch.Tensor | None,
    return_p: bool,
    bwd_recompute_p: bool,
    save_o_lo: bool | None,
    bwd_max: torch.Tensor | None,
    bwd_inv_sum: torch.Tensor | None,
    max_heads: int,
    fn_name: str,
    min_heads: int = 1,
) -> _PreparedMlaFwd:
    """Validate sparse MLA forward arguments, allocate outputs, and handle empty inputs."""
    if (cu_seqlens_q is None) != (cu_seqlens_k is None):
        raise ValueError("cu_seqlens_q and cu_seqlens_k must be provided together")
    if (q_rope is None) != (k_rope is None):
        raise ValueError("q_rope and k_rope must be provided together")
    if (bwd_max is None) != (bwd_inv_sum is None):
        raise ValueError("bwd_max and bwd_inv_sum must be provided together")
    varlen = cu_seqlens_q is not None
    rank = 3 if varlen else 4
    if q_latent.ndim != rank or kv_latent.ndim != rank or kv_indices.ndim != rank - 1:
        raise ValueError("expected sequence-major Q/KV and a per-query list of indices")
    h, d = q_latent.shape[-2:]
    if not min_heads <= h <= max_heads or d != 512 or kv_latent.shape[-2:] != (1, 512):
        raise ValueError(f"expected {min_heads} <= H <= {max_heads}, latent width 512 and exactly one KV head")
    if kv_indices.shape[:-1] != q_latent.shape[:-2] or (not varlen and q_latent.shape[0] != kv_latent.shape[0]):
        raise ValueError("Q, KV, and indices must have matching batch and query axes")
    rope_dim = 0
    if q_rope is not None:
        if q_rope.shape != (*q_latent.shape[:-1], 64) or k_rope.shape != (*kv_latent.shape[:-1], 64):
            raise ValueError("RoPE tensors must match their latent operand, with width 64")
        rope_dim = q_rope.shape[-1]
    top_k = kv_indices.shape[-1]
    if (
        top_k <= 0
        or top_k > 2**31 - 128
        or kv_indices.dtype not in (torch.int32, torch.int64)
        or kv_indices.stride(-1) != 1
    ):
        raise ValueError("expected contiguous int32/int64 index rows of length in [1, 2**31 - 128]")
    device = q_latent.device
    if device.type != "cuda" or not device_runs_sm100_kernels(device.index):
        raise ValueError(f"{fn_name} requires {SM100_KERNELS_REQUIREMENT}")
    if (
        kv_latent.device != device
        or kv_indices.device != device
        or (q_rope is not None and (q_rope.device != device or k_rope.device != device))
        or (varlen and (cu_seqlens_q.device != device or cu_seqlens_k.device != device))
        or (attention_sink is not None and attention_sink.device != device)
    ):
        raise ValueError("all sparse MLA tensors must be on the same CUDA device")
    for t in (q_latent, kv_latent, q_rope, k_rope):
        if t is not None:
            if t.dtype != torch.bfloat16:
                raise ValueError(f"{fn_name} requires bfloat16 Q and KV operands")
            if not tensor_supports_tma(t):
                raise ValueError("Q/KV rows must be contiguous and 16-byte aligned")
    if varlen and (
        cu_seqlens_q.ndim != 1
        or cu_seqlens_q.shape != cu_seqlens_k.shape
        or cu_seqlens_q.numel() < 1
        or cu_seqlens_q.dtype != torch.int32
        or cu_seqlens_k.dtype != torch.int32
        or cu_seqlens_q.stride(0) != 1
        or cu_seqlens_k.stride(0) != 1
    ):
        raise ValueError("cumulative lengths must be paired contiguous int32 vectors of length B+1")
    if attention_sink is not None and (
        attention_sink.shape != (h,) or attention_sink.dtype not in (torch.float32, torch.bfloat16)
    ):
        raise ValueError("attention_sink must be a float32 or bfloat16 vector of length H")
    prefix = q_latent.shape[:-2]
    lse_shape = (*prefix, h)
    if bwd_max is not None:
        inputs = (q_latent, kv_latent, q_rope, k_rope, kv_indices, cu_seqlens_q, cu_seqlens_k, attention_sink)
        _validate_bwd_stat_buffer("bwd_max", bwd_max, device, lse_shape, inputs)
        _validate_bwd_stat_buffer("bwd_inv_sum", bwd_inv_sum, device, lse_shape, inputs)
        if tensors_overlap(bwd_max, bwd_inv_sum):
            raise ValueError("bwd_max and bwd_inv_sum must not overlap")
    scale = _effective_scale(d + rope_dim, softmax_scale)
    save = return_p or not bwd_recompute_p
    low = _saves_o_lo(save_o_lo, save, q_latent, kv_latent, q_rope, k_rope, attention_sink)
    padded_k = ((top_k + 127) // 128) * 128
    out = q_latent.new_empty(q_latent.shape)
    lse = q_latent.new_empty(lse_shape, dtype=torch.float32)
    p = q_latent.new_empty((*prefix, h, padded_k)) if save else None
    maxima = lse.new_empty((*prefix, padded_k // 128, h)) if save else None
    o_lo = torch.empty_like(out) if low else None
    result = (out, lse, p, maxima, o_lo)
    if not out.numel():
        return _PreparedMlaFwd(result, scale, save, low, varlen, h, True)
    if kv_latent.shape[-3] == 0:
        # A zero-sized KV tensor may have a null data pointer in the FFI ABI.
        for t in (out, p, maxima, o_lo):
            if t is not None:
                t.zero_()
        if attention_sink is None:
            lse.fill_(-math.inf)
        else:
            lse.copy_(untracked(attention_sink))
        if bwd_max is not None:
            bwd_max.fill_(-math.inf)
            bwd_inv_sum.zero_()
        return _PreparedMlaFwd(result, scale, save, low, varlen, h, True)
    return _PreparedMlaFwd(result, scale, save, low, varlen, h, False)


def _compile_mla_fwd_tvm_ffi(op, *, index_dtype, name: str, opt_level: int, target, extra_args: tuple = ()):
    """Build symbolic TVM-FFI fake arguments shared by the sparse MLA forward compilers."""
    b, sq, sk, top_k = cute.sym_int(), cute.sym_int(), cute.sym_int(), cute.sym_int()
    p_width = cute.sym_int(divisibility=128)
    h = op.nheads

    def aligned(shape):
        return make_fake_strided_tensor(BFloat16, shape, stride_divisibility=8)

    qo, kv = (b, sq, h, 512), (b, sk, 1, 512)
    cu = make_fake_compact_tensor(Int32, (cute.sym_int(),), assumed_align=4) if op.varlen else None
    return compile_tvm_ffi(
        op,
        aligned(qo),
        aligned(kv),
        make_fake_strided_tensor(index_dtype, (b, sq, top_k)),
        aligned((b, sq, h, 64)) if op.has_rope else None,
        aligned((b, sk, 1, 64)) if op.has_rope else None,
        cu,
        cu,
        make_fake_strided_tensor(op.sink_dtype, (h,), contiguous_dim=None) if op.has_sink else None,
        aligned(qo),
        make_fake_strided_tensor(Float32, (b, sq, h)),
        aligned((b, sq, h, p_width)) if op.store_p else None,
        make_fake_strided_tensor(Float32, (b, sq, cute.sym_int(), h)) if op.store_p else None,
        aligned(qo) if op.store_o_lo else None,
        make_fake_strided_tensor(Float32, (b, sq, h)) if op.store_bwd_stats else None,
        make_fake_strided_tensor(Float32, (b, sq, h)) if op.store_bwd_stats else None,
        Float32(1.0),
        *extra_args,
        name=name,
        opt_level=opt_level,
        gpu_arch=target.gpu_arch,
    )


def _launch_mla_fwd(
    kernel,
    q_latent: torch.Tensor,
    kv_latent: torch.Tensor,
    kv_indices: torch.Tensor,
    *,
    q_rope: torch.Tensor | None,
    k_rope: torch.Tensor | None,
    cu_seqlens_q: torch.Tensor | None,
    cu_seqlens_k: torch.Tensor | None,
    attention_sink: torch.Tensor | None,
    result: MlaFwdOutputs,
    bwd_max: torch.Tensor | None,
    bwd_inv_sum: torch.Tensor | None,
    scale: float,
    varlen: bool,
    extra_args: tuple = (),
) -> MlaFwdOutputs:
    """Launch a compiled sparse MLA forward kernel on ``q_latent``'s CUDA device."""
    out, lse, p, maxima, o_lo = result
    with initialized_cuda_device(q_latent):
        kernel(
            _as_varlen_batched(q_latent, varlen),
            _as_varlen_batched(kv_latent, varlen),
            _as_varlen_batched(kv_indices, varlen),
            _as_varlen_batched(q_rope, varlen),
            _as_varlen_batched(k_rope, varlen),
            cu_seqlens_q,
            cu_seqlens_k,
            attention_sink,
            _as_varlen_batched(out, varlen),
            _as_varlen_batched(lse, varlen),
            _as_varlen_batched(p, varlen),
            _as_varlen_batched(maxima, varlen),
            _as_varlen_batched(o_lo, varlen),
            _as_varlen_batched(bwd_max, varlen),
            _as_varlen_batched(bwd_inv_sum, varlen),
            scale,
            *extra_args,
        )
    if bwd_max is not None:
        torch.autograd.graph.increment_version(bwd_max)
        torch.autograd.graph.increment_version(bwd_inv_sum)
    return result


@jit_cache
def compile_sparse_mla_fwd(op: SparseMlaFwdKernel):
    """Compile once per protocol, not per batch, sequence length, or gather length."""
    target = get_compile_target()
    if op.use_ldred_rowmax and target.effective_capability is not None and not _supports_ldred_rowmax(target):
        raise ValueError(f"use_ldred_rowmax requires an SM103-family target, got {target.gpu_arch}")
    return _compile_mla_fwd_tvm_ffi(op, index_dtype=op.index_dtype, name="sparse_mla_fwd", opt_level=2, target=target)


def _sparse_mla_fwd_2cta(
    q_latent: torch.Tensor,
    kv_latent: torch.Tensor,
    kv_indices: torch.Tensor,
    *,
    q_rope: torch.Tensor | None = None,
    k_rope: torch.Tensor | None = None,
    softmax_scale: float | None = None,
    causal: bool = False,
    attention_sink: torch.Tensor | None = None,
    cu_seqlens_q: torch.Tensor | None = None,
    cu_seqlens_k: torch.Tensor | None = None,
    return_p: bool = False,
    bwd_recompute_p: bool = True,
    save_o_lo: bool | None = None,
    bwd_max: torch.Tensor | None = None,
    bwd_inv_sum: torch.Tensor | None = None,
    checked: bool = False,
) -> MlaFwdOutputs:
    """Launch the 2-CTA ``SparseMlaFwdKernel`` directly for any ``1 <= H <= 128``."""
    result, scale, save, low, varlen, h, empty = _validate_and_allocate_mla_fwd(
        q_latent,
        kv_latent,
        kv_indices,
        q_rope=q_rope,
        k_rope=k_rope,
        softmax_scale=softmax_scale,
        attention_sink=attention_sink,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        return_p=return_p,
        bwd_recompute_p=bwd_recompute_p,
        save_o_lo=save_o_lo,
        bwd_max=bwd_max,
        bwd_inv_sum=bwd_inv_sum,
        max_heads=128,
        fn_name="sparse_mla_fwd",
    )
    if empty:
        return result
    target = detect_cuda_compile_target(q_latent.device.index)
    sink_type = None if attention_sink is None else cute_dtype(attention_sink.dtype).cute_type
    build_kwargs = {"use_ldred_rowmax": _supports_ldred_rowmax(target), "checked": checked}
    if bwd_max is not None:
        build_kwargs["store_bwd_stats"] = True
    if kv_indices.dtype == torch.int64:
        build_kwargs["index_dtype"] = Int64
    op = SparseMlaFwdKernel.get_or_build(h, q_rope is not None, causal, varlen, save, low, sink_type, **build_kwargs)
    with compile_target_scope(target):
        kernel = compile_sparse_mla_fwd(op)
    return _launch_mla_fwd(
        kernel,
        q_latent,
        kv_latent,
        kv_indices,
        q_rope=q_rope,
        k_rope=k_rope,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        attention_sink=attention_sink,
        result=result,
        bwd_max=bwd_max,
        bwd_inv_sum=bwd_inv_sum,
        scale=scale,
        varlen=varlen,
    )


def sparse_mla_fwd(
    q_latent: torch.Tensor,
    kv_latent: torch.Tensor,
    kv_indices: torch.Tensor,
    *,
    q_rope: torch.Tensor | None = None,
    k_rope: torch.Tensor | None = None,
    softmax_scale: float | None = None,
    causal: bool = False,
    attention_sink: torch.Tensor | None = None,
    cu_seqlens_q: torch.Tensor | None = None,
    cu_seqlens_k: torch.Tensor | None = None,
    return_p: bool = False,
    bwd_recompute_p: bool = True,
    save_o_lo: bool | None = None,
    bwd_max: torch.Tensor | None = None,
    bwd_inv_sum: torch.Tensor | None = None,
    rescale_threshold: float = 6.0,
    checked: bool = False,
) -> MlaFwdOutputs:
    """Return ``(O, LSE, P, row_max, O_lo)`` for shared-KV sparse MLA.

    Uses one CTA for ``1 <= H <= 64`` except in recompute-P training. For
    ``65 <= H <= 128``, saved-P training and delayed-rescale inference with
    unit-stride index rows and uniform KV pitch use a gather4 CTA pair
    (vectorized for 32-byte-aligned int32 multiples of 128, bounded scalar
    otherwise). Set ``rescale_threshold=0.0`` for exact per-block rescaling
    in inference (the 1-CTA kernel for ``1 <= H <= 64``; the sequential pair
    for ``65 <= H <= 128``). Recompute-P training uses the sequential pair
    across all ``1 <= H <= 128``.
    Both single-gather kernels sum two partial dot products, which can round
    differently from the sequential reduction used by recompute-P backward.

    Q is BF16 ``(B,Sq,H,512)``, KV is ``(B,Sk,1,512)``, and indices are int32 or int64
    ``(B,Sq,K)`` (``K >= 1``; saved ``P`` and ``row_max`` are padded to multiples of 128).
    With paired cumulative lengths,
    omit the batch axis and use document-local indices. Invalid indices contribute
    nothing; causal masking is bottom-right aligned per document. The optional
    64-wide RoPE operands contribute only to the scores. LSE is natural-log,
    token-major ``(...,Sq,H)`` and includes the optional per-head sink.

    ``return_p`` or ``not bwd_recompute_p`` saves BF16 unnormalized P and the
    unscaled running row maximum for each descending 128-key block. O_lo saves the
    BF16 residual of O before rounding, both in this mode and for grad inputs.
    Optional preallocated FP32 ``bwd_max`` and ``bwd_inv_sum`` buffers (matching
    ``LSE`` shape) record the exact unscaled running max and final inverse
    normalizer for lossless backward softmax reconstruction under extreme logits.
    This is a forward launcher; it does not register an autograd formula.
    """
    varlen = cu_seqlens_q is not None
    h = q_latent.shape[-2] if q_latent.ndim == (3 if varlen else 4) else 0
    save = return_p or not bwd_recompute_p
    recompute_training = bwd_recompute_p and (
        return_p
        or bwd_max is not None
        or _saves_o_lo(save_o_lo, False, q_latent, kv_latent, q_rope, k_rope, attention_sink)
    )
    if save or recompute_training:
        rescale_threshold = 0.0
    launch = _sparse_mla_fwd_2cta
    launch_options = {}
    if 1 <= h <= 64 and not recompute_training:
        from .warpdrive_mla_fwd_1cta import sparse_mla_fwd_1cta

        launch = sparse_mla_fwd_1cta
        launch_options["rescale_threshold"] = rescale_threshold
    elif not recompute_training and 65 <= h <= 128 and (save or rescale_threshold > 0.0):
        from .warpdrive_mla_fwd_gather4 import sparse_mla_fwd_gather4, supports_gather4_mla_fwd

        if supports_gather4_mla_fwd(kv_latent, k_rope, kv_indices, varlen=varlen):
            launch = sparse_mla_fwd_gather4
            launch_options["rescale_threshold"] = rescale_threshold
            launch_options["_layout_checked"] = True
    return launch(
        q_latent,
        kv_latent,
        kv_indices,
        q_rope=q_rope,
        k_rope=k_rope,
        softmax_scale=softmax_scale,
        causal=causal,
        attention_sink=attention_sink,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        return_p=return_p,
        bwd_recompute_p=bwd_recompute_p,
        save_o_lo=save_o_lo,
        bwd_max=bwd_max,
        bwd_inv_sum=bwd_inv_sum,
        checked=checked,
        **launch_options,
    )
