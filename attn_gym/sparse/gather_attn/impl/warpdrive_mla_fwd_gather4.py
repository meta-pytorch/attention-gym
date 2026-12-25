"""2-CTA sparse MLA forward with stationary TMEM Q and a single gather of KV.

A CTA pair owns one query token. Each rank stages 64 heads of both Q halves
and gathers 64 keys x 256 features per stage. The same bytes are K-major for
QK and MN-major for PV: the 128x128x256 TS MMA produces two partial scores
per key, then two 128x256x64 SS MMAs consume the gathered tile again.

Summing the partials changes the association of the dot product. The public
launcher uses this schedule for delayed-rescale inference and for training
when backward reads saved probabilities instead of recomputing scores.
"""

import math
from dataclasses import dataclass

import cutlass
import cutlass._mlir.dialects.cute as cute_ir
import cutlass._mlir.dialects.cute_nvgpu as nvgpu_ir
import cutlass.utils.blackwell_helpers as sm100
import torch
from cuda.bindings import driver as cuda
from cutlass import BFloat16, Float32, Int32, Int64, Uint32, const_expr, cute, pipeline
from cutlass.cute.arch import inline_ptx
from cutlass.cute.nvgpu import cpasync, tcgen05

from attn_gym._backends.cute.utils import cute_dtype
from attn_gym.sparse.gather_attn.impl.warpdrive_mla_fwd import (
    _accumulate_row_sum,
    _launch_mla_fwd,
    _load_clamped_index,
    _umma,
    _validate_and_allocate_mla_fwd,
    resolve_varlen_kv_span,
)
from attn_gym.sparse.gather_attn.impl.warpdrive_mla_fwd_1cta import (
    Mla1CtaParams,
    _layout_e_tmem,
)
from attn_gym.warpdrive import (
    BOTH_FENCES_COVERED,
    Barriers,
    ClusterLaunchControl,
    Consumer,
    CtaPair,
    Local,
    NamedBarrier,
    NamedBarriers,
    Producer,
    Raster,
    Ring,
    RoleConfig,
    Slots,
    SmemPlan,
    Threads,
    Tma,
    Tmem,
    TmemPlan,
    Umma,
    Warps,
    WarpSpecialized,
    WorkCursor,
    WorkMap,
    WorkStream,
    advance_state,
    bulk_commit_group,
    bulk_wait_group,
    role,
    tcgen05_after_thread_sync,
    unchecked,
)
from attn_gym.warpdrive.cache import (
    compile_tvm_ffi,
    get_compile_target,
    jit_cache,
    make_fake_compact_tensor,
    make_fake_strided_tensor,
)
from attn_gym.warpdrive.cache.target import compile_target_scope, detect_cuda_compile_target
from attn_gym.warpdrive.compat import cutedsl_version_matches
from attn_gym.warpdrive.primitives.tcgen05_desc import (
    Major,
    make_smem_desc_base,
    smem_desc_start,
)
from attn_gym.warpdrive.primitives.tma_tiles import tma_partition_tiles

# CuTeDSL 4.6/4.7 lack CopyBulkTensor2DGather4G2SOp even on supported GPUs.
GATHER4_AVAILABLE = cutedsl_version_matches(">=4.8")


@dataclass(frozen=True)
class MlaGather4Params(Mla1CtaParams):
    """Dual-GEMM operands with TMA coordinates for Q and P, and gather descriptors for V and K."""

    v_atom: cute.CopyAtom
    k_atom: cute.CopyAtom | None
    qv_atom: cute.CopyAtom
    q_atom: cute.CopyAtom | None
    qv_layout: cute.Layout
    qr_layout: cute.Layout | None
    p_atom: cute.CopyAtom | None
    p_view: cute.Tensor | None
    o_atom: cute.CopyAtom | None
    o_view: cute.Tensor | None


@cutlass.dsl_user_op
def _descriptor_addr(atom: cute.CopyAtom, *, loc=None, ip=None) -> Int64:
    """Use the address of the grid-constant gather4 descriptor, not a software copy."""
    executable = nvgpu_ir.atom_make_exec_tma(atom._trait.value, loc=loc, ip=ip)
    ptr_type = cute_ir.PtrType.get(nvgpu_ir.TmaDescriptorTiledType.get(), cute.AddressSpace.generic, 64)
    return nvgpu_ir.get_tma_desc_addr(ptr_type, executable, loc=loc, ip=ip).toint()


def _issue_gather4(desc, bar, dst, col, rows):
    """One elected lane loads four rows into local SMEM, completing against the leader's barrier."""
    # CuTe's gather4 lowering targets shared::cluster. Use shared::cta for the local
    # destination and clear the peer bit only on the completion address.
    inline_ptx(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4.mbarrier::complete_tx::bytes.cta_group::2 "
        "[$0], [$1, {$2, $3, $4, $5, $6}], [$7];",
        read_only_args=[Int32(dst), desc, Int32(col), *rows, bar.toint() & Int32(~(1 << 24))],
    )


def _make_gather_atom(group, src, indices, layout):
    # Each tensor map flattens B and Sk. The device computes a global row
    # only after checking a local index against its document/causal bound.
    shape = (src.shape[3], src.shape[0] * src.shape[1])
    data = cute.make_tensor(src.iterator, cute.make_layout(shape, stride=(1, src.stride[1])))
    idx_ptr = (
        cute.make_ptr(Int32, 0, cute.AddressSpace.gmem)
        if const_expr(indices.element_type is Int64)
        else indices.iterator
    )
    idx = cute.make_tensor(idx_ptr, cute.make_layout((src.shape[3], 64), stride=(0, 1)))
    cols = cute.size(layout, mode=[0, 1]) * cute.size(layout, mode=[2])
    dst = cute.composition(layout, cute.make_ordered_layout((cols, 64, 4), order=(1, 0, 2)))
    atom, _ = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensor2DGather4G2SOp(group), data, dst, (cols, 64), gmem_coord_tensor=idx
    )
    return atom


@cute.jit
def _copy_q(tmem_addr, stage, width: cutlass.Constexpr[int], pairs: cutlass.Constexpr[int]):
    """Adjacent 64-head sectors from opposite Q halves form one UTCCP 128-row tile."""
    base = const_expr(
        make_smem_desc_base(cute.recast_layout(128, 16, stage.layout[0]), stage.iterator.type.swizzle_type, Major.K)
    )
    addr = Int64(base) | Int64(smem_desc_start(stage.iterator))
    with cute.arch.elect_one():
        for pair in cutlass.range_constexpr(pairs):
            for sub in cutlass.range_constexpr(width // 16):
                offset = pair * 128 * width // 8 + sub * 2
                dst = tmem_addr + pair * (width // 2) + sub * 8
                inline_ptx("tcgen05.cp.cta_group::2.128x256b [$0], $1;", read_only_args=[Int32(dst), addr + offset])


def _ts_fragment(mma, tmem, name, layout):
    frag = mma.get_slice(0).make_fragment_A(cute.make_tensor(tmem.base, layout))
    return cute.make_tensor(frag.iterator + tmem.cols(name, 0) * 2, frag.layout)[None, None, None, 0]


@cute.jit
def _prefix_blocks(ids: cute.Tensor, probe: cutlass.Boolean) -> Int32:
    """Count descending 64-key epochs, retaining at least one complete 128-key group."""
    # One CLC warp scans up to eight groups per probe. Keep one group even
    # for an empty row: the first PV initializes O and the epilogue handles it.
    top_k = ids.shape[0]
    groups = (top_k + 127) // 128
    scan = (groups > 1) & probe
    while scan:
        # Four lanes per group. Clamp lanes before the beginning of a short
        # row to slot 0; duplicating low bits cannot change the last live lane.
        base = cutlass.max(groups * 4 - 32 + cute.arch.lane_idx(), 0) * 32
        # Any nonnegative key keeps the group live (slots >= top_k count as -1).
        if const_expr(ids.element_type is Int64):
            any_nonneg = cutlass.Boolean(False)
            for j in cutlass.range_constexpr(32):
                slot = base + j
                if slot < top_k:
                    any_nonneg = any_nonneg | (ids[slot] >= Int64(0))
            live = cute.arch.vote_ballot_sync(any_nonneg)
        else:
            sign = Int32(-1)
            for j in cutlass.range_constexpr(32):
                slot = base + j
                if slot < top_k:
                    sign &= ids[slot]
            live = cute.arch.vote_ballot_sync(sign >= 0)
        groups = cutlass.max(groups - Int32(cute.arch.clz(live)) // 4, 1)
        scan = (live == 0) & (groups > 1)
    return 2 * groups


@dataclass(frozen=True)
class _PrefixWork(WorkMap):
    """The CLC scheduler broadcasts the same trimmed epoch count to every role on both ranks."""

    words = 3

    def count64(self, space):
        indices, _ = space
        return Int64(indices.shape[0]) * indices.shape[1]

    def decode(self, index, space, state):
        indices, cutoff = space
        batch = index // indices.shape[1]
        token = index - batch * indices.shape[1]
        blocks = _prefix_blocks(indices[Int64(batch), Int64(token), None], token < cutoff)
        return True, (token, blocks, batch), state

    def get_key(self) -> str:
        return "prefix"


class SparseMlaFwdGather4Kernel(WarpSpecialized):
    """One query per CTA pair for ``65 <= H <= 128``, scheduled by CLC (warp 10).

    On causal rows warp 10 trims fully negative 128-key suffix groups.
    Warp 8 stages Q once per token. Leader warp 9 copies Q to TMEM, then issues
    QK one block ahead of PV. Warp 11 publishes masks independently of KV reuse.
    Warp 12 arms each KV stage and gathers keys 0-15; warps 13-15 gather keys
    16-63. Only PV releases KV.
    Warps 0-3 exchange and sum partial scores, then publish P for each block.
    In inference they also correct O before publishing P; warps 4-7 consume
    the final O once per token. When saving P, two blocks share a running
    maximum and an async TMA store group. Warps 4-7 then correct each O half
    separately between groups. Without RoPE or a tape, the two Qv slots
    double as the previous token's TMA output tile. Other paths store directly.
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
        store_bwd_stats: bool = False,
        delayed_rescale: bool = False,
        aligned_indices: bool = True,
        index_dtype: type = Int32,
    ):
        if delayed_rescale and (store_p or store_o_lo or store_bwd_stats):
            raise ValueError("delayed rescaling is inference-only")
        self.delayed_rescale = delayed_rescale
        if not 65 <= nheads <= 128:
            raise ValueError(f"expected 65 <= H <= 128, got {nheads}")
        if index_dtype not in (Int32, Int64):
            raise ValueError(f"expected Int32 or Int64 index_dtype, got {index_dtype}")
        self.nheads = nheads
        self.has_rope, self.causal, self.varlen = has_rope, causal, varlen
        self.store_p, self.store_o_lo = store_p, store_o_lo
        self.sink_dtype = None if sink_dtype is None else cute_dtype(sink_dtype).cute_type
        self.has_sink = self.sink_dtype is not None
        self.store_bwd_stats = bool(store_bwd_stats)
        self.index_dtype = index_dtype
        self.aligned_indices = bool(aligned_indices) and index_dtype is Int32
        # Saving a tape requires both halves to stay live through the paired TMA store.
        self.pstages = 2 if store_p else 1
        if store_p:
            self.save_bar = NamedBarrier(128)
        self.cluster = CtaPair()
        mapping = _PrefixWork() if causal else Raster()
        self.work = WorkStream(mapping=mapping, schedule=ClusterLaunchControl(stages=1), scheduler_warp=10)
        self.pair_bar = NamedBarriers(2, threads=64)
        self.smem_plan = SmemPlan()
        buf = self.smem_plan.buffer
        # SmemPlan allocates in declaration order. Keep the 128 KiB gather ring
        # at the lowest aligned address: placing Q first slows gather4 on SM103.
        v = buf("V", BFloat16, align=1024)
        vt = buf("Vt", BFloat16, align=1024, overlaps=v)
        buf("row_max", Float32)
        final = buf("final", Float32)
        scale = buf("scale", Float32)
        mask = buf("bitmask", Uint32)
        self.qstages = 1 if has_rope else 2
        qbytes = buf("Qv", BFloat16, align=1024)
        self.qv = Ring(self.qstages, Tma(64 * 256 * 2), Umma, buffer=qbytes)
        # A 64-head O tile needs both 32 KiB Qv slots. Keep the direct stores
        # when RoPE leaves just one slot, or when training also writes an O residual.
        self.tma_output = not (has_rope or store_p or store_o_lo)
        output = None
        if self.tma_output:
            output = buf("O_write", BFloat16, align=1024, overlaps=qbytes)
            self.write_bar = NamedBarrier(128)
            self.roles = {
                "softmax": RoleConfig(range(4), regs=160),
                "correction": RoleConfig(range(4, 8), regs=160),
                "load_q": RoleConfig(8, regs=96),
                "mma": RoleConfig(9, regs=96, cta="leader"),
                "masks": RoleConfig(11, regs=96),
            }
        self.q_used = Ring(1, Umma, Threads)
        self.reuse = Ring(1, Threads, Threads, buffer=output)
        tiles = {"V": v, "Vt": vt}
        if has_rope:
            tiles["K"] = buf("K", BFloat16, align=1024)
            self.qr = Ring(1, Tma(64 * 64 * 2), Umma, buffer=buf("Qr", BFloat16, align=1024))
        else:
            self.qr = Ring(1, Warps, Umma)
        # Warpdrive doubles the per-rank byte count on the leader. OOB rows still
        # complete a full box, including each rank's optional 32 RoPE columns.
        self.kv = Ring(4, Tma(64 * (256 + 32 * has_rope) * 2), Umma, buffer=tiles)
        prob = buf("P", BFloat16, align=1024)
        buf("exchange", Float32, align=16)
        self.utccp_bar = Barriers(1, counts=[1])
        wait = "suspend" if store_p else "spin"
        self.bitmask = Ring(4, Threads, Threads, buffer=mask, wait=wait)
        self.s = Ring(1, Umma, Threads, release_fence="tmem_load", wait=wait)
        if store_p:
            self.po = Ring(2, Threads, Umma, buffer=prob)
            self.o = Slots(2, Umma, Threads, release_fence=("tmem_load", "tmem_store"))
        else:
            # EMPTY completes both PV halves. FULL publishes new SMEM P and
            # the in-place TMEM correction before either half of the next PV.
            self.po = Ring(
                1, Threads, Umma, buffer=prob, commit_fence=("tmem_load", "tmem_store", "smem_async"), wait=wait
            )
            self.o = Ring(1, Umma, Threads, release_fence="tmem_load")
        self.stats = Ring(2, Threads, Threads, buffer=scale)
        self.final_stats = Ring(1, Threads, Threads, buffer=final)
        self.tmem_plan = TmemPlan().region("O", 128, 2).region("S", 64, 1).region("Qv", 128, 1)
        if has_rope:
            self.tmem_plan.region("Qr", 16, 1)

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
        rescale_threshold: Float32,
        stream: cuda.CUstream,
    ):
        major = cute.nvgpu.OperandMajorMode
        group = self.cluster.cta_group
        sd = sm100.make_trivial_tiled_mma(
            BFloat16, BFloat16, major.K, major.K, Float32, group, (128, 128), tcgen05.OperandSource.TMEM
        )
        pv = sm100.make_trivial_tiled_mma(BFloat16, BFloat16, major.K, major.MN, Float32, group, (128, 256))
        vl = sm100.make_smem_layout_b(sd, (128, 128, 256), BFloat16, 4)
        vt = sm100.make_smem_layout_b(pv, (128, 256, 64), BFloat16, 4)
        # Each PV atom reads one of two adjacent 128-feature slices per rank.
        outer = cute.append(cute.select(vt.outer, mode=[0, 1, 2]), cute.make_layout(4, stride=16384))
        vtl = cute.make_composed_layout(vt.inner, 0, outer)
        pl = sm100.make_smem_layout_a(pv, (128, 256, 64), BFloat16, self.pstages)
        v_atom = _make_gather_atom(group, v, indices, vl)
        vmnk = self.cluster.layout_vmnk().shape

        def stationary(x, width, sectors, stages):
            tile = (128, 128, width)
            box = sm100.make_smem_layout_a(sd, tile, BFloat16, sectors)
            layout = cute.make_composed_layout(
                box.inner, 0, cute.append(box.outer, cute.make_layout(stages, stride=sectors * 64 * width))
            )
            heads = cute.make_tensor(x.iterator, cute.select(x.layout, mode=[2, 3, 1, 0]))
            atom, coords = cute.nvgpu.make_tiled_tma_atom_A(
                cpasync.CopyBulkTensorTileG2SOp(group), heads, cute.select(box, mode=[0, 1, 2]), tile, sd, vmnk
            )
            return atom, coords, layout

        qv_atom, qv_view, qvl = stationary(qv, 64, 4, self.qstages)
        o_atom = o_view = None
        if const_expr(self.tma_output):
            # Keep H independent of Sq so the last 64-head box clips at H.
            o_tile = (64, 64, 8)
            obox = cute.make_composed_layout(qvl.inner, 0, cute.make_layout(o_tile))
            odata = cute.make_tensor(
                out.iterator,
                cute.make_layout(
                    (64, self.nheads, 8, out.shape[1], out.shape[0]),
                    stride=(1, out.stride[2], 64, out.stride[1], out.stride[0]),
                ),
            )
            o_atom, o_view = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileS2GOp(), odata, obox, o_tile)
        qv_ts = sm100.make_smem_layout_a(sd, (128, 128, 256), BFloat16, 1).outer
        qr_atom = qr_view = qrl = qr_ts = kl = k_atom = None
        if const_expr(self.has_rope):
            kl = sm100.make_smem_layout_b(sd, (128, 128, 32), BFloat16, 4)
            k_atom = _make_gather_atom(group, k, indices, kl)
            qr_atom, qr_view, qrl = stationary(q, 32, 2, 1)
            qr_ts = sm100.make_smem_layout_a(sd, (128, 128, 32), BFloat16, 1).outer
        p_atom = p_view = None
        if const_expr(self.store_p):
            # As for Q, keep H separate from token and batch in the descriptor.
            # Rank 1's 64x64 box clips at H, never at the end of a flattened H*Sq.
            dst = cute.make_tensor(saved_p.iterator, cute.select(saved_p.layout, mode=[2, 3, 1, 0]))
            pl_box = cute.composition(pl, cute.make_ordered_layout((64, 64, 2), order=(0, 1, 2)))
            p_atom, p_view = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(), dst, cute.select(pl_box, mode=[0, 1]), (64, 64)
            )
        s_layout = sd.make_fragment_C(sd.partition_shape_C((128, 128))).layout
        o_layout = pv.make_fragment_C(pv.partition_shape_C((128, 256))).layout
        params = MlaGather4Params(
            sd,
            pv,
            qv_view,
            v,
            qr_view,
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
            rescale_threshold,
            v_atom,
            k_atom,
            qv_atom,
            qr_atom,
            qv_ts,
            qr_ts,
            p_atom,
            p_view,
            o_atom,
            o_view,
        )
        if const_expr(self.causal):
            # A dense bottom-right row can fill K slots once Sk - Sq + token + 1 >= K.
            # Probe only earlier rows, or all packed rows. This is a cost heuristic:
            # even in the prefix, only a negative-index ballot permits skipping.
            cutoff = (
                indices.shape[1]
                if const_expr(self.varlen)
                else Int64(indices.shape[1]) - v.shape[1] + indices.shape[2] - 1
            )
            bound = self.work.bind((indices, cutoff))
        else:
            bound = self.work.bind((qv.shape[1], 1, qv.shape[0]))
        self.kernel.set_name_prefix("sparse_mla_fwd_gather4")
        self.kernel(params, (qvl, vl, vtl, pl, qrl, kl), bound).launch(**self.launch_config(bound), stream=stream)

    @cute.kernel
    def kernel(self, p: MlaGather4Params, operand_layouts, bound):
        qvl, vl, vtl, pl, qrl, kl = operand_layouts
        layouts = {
            "row_max": cute.make_layout((64, 2)),
            "final": cute.make_layout((64, 3, 1)),
            "scale": cute.make_layout((64, 2)),
            "bitmask": cute.make_layout((2, 4)),
            "Qv": qvl,
            "V": vl,
            "Vt": vtl,
            "P": pl,
            "exchange": cute.make_layout((4, 128, 8)),
        }
        if const_expr(self.has_rope):
            layouts["Qr"], layouts["K"] = qrl, kl
        if const_expr(self.tma_output):
            layouts["O_write"] = cute.make_composed_layout(qvl.inner, 0, cute.make_layout((64, 64, 8, 1)))
        self.begin_roles(work=bound, layouts=layouts)
        self.run_roles(p)

    @role(8, regs=112)
    @cute.jit
    def load_q(self, p: MlaGather4Params, *, qv: Producer, qr: Producer, reuse: Producer, work: WorkCursor):
        """Interleave matching 64-column sectors of the two Q halves for the TMEM copy."""
        thr = p.sd_mma.get_slice(self.cluster.rank())
        while work.valid:
            token, _, batch = work.item
            if const_expr(self.tma_output):
                credit = reuse.acquire()
            g = cute.local_tile(p.qv[None, None, token, batch], (128, 64), (0, None))
            sq, gq = tma_partition_tiles(p.qv_atom, self.buffer("Qv"), thr.partition_A(g))
            for part in cutlass.range_constexpr(2):
                with qv.produce() as h:
                    h.access(write=True, by="tma")
                    for j in cutlass.range_constexpr(4):
                        src = 2 * part + j // 2 + 4 * (j % 2)
                        cute.copy(p.qv_atom, gq[None, src], sq[None, j, h.index], tma_bar_ptr=h.barrier)
            if const_expr(self.tma_output):
                credit.commit()
            if const_expr(self.has_rope):
                gr = cute.local_tile(p.q[None, None, token, batch], (128, 32), (0, None))
                sr, gr = tma_partition_tiles(p.q_atom, self.buffer("Qr"), thr.partition_A(gr))
                with qr.produce() as rh:
                    rh.access(write=True, by="tma")
                    for j in cutlass.range_constexpr(2):
                        cute.copy(p.q_atom, gr[None, j], sr[None, j, 0], tma_bar_ptr=rh.barrier)
            work.advance()
        return qv, qr, reuse, work

    @cute.jit
    def _span(self, p, token, batch, lane):
        if const_expr(self.varlen):
            base, limit = resolve_varlen_kv_span(p.cu_q, p.cu_k, token, lane, causal=self.causal)
        else:
            sk = p.v.shape[1]
            base = batch * sk
            limit = sk - p.indices.shape[1] + token + 1 if const_expr(self.causal) else sk
        return base, limit

    def _work_item(self, p, item):
        token, blocks, batch = item
        if const_expr(self.causal):
            return token, blocks, batch
        top_k = p.indices.shape[2]
        count = 2 * ((top_k + 127) // 128) if const_expr(self.store_p) else (top_k + 63) // 64
        return token, count, batch

    @cute.jit
    def _load_warp_indices(self, ids: cute.Tensor, tile16: Int32, limit: Int32):
        idx = cute.make_rmem_tensor((16,), Int32)
        if const_expr(self.aligned_indices):
            cute.autovec_copy(cute.local_tile(ids, (16,), (tile16,)), idx)
        else:
            base = Int64(tile16) * Int64(16)
            for i in cutlass.range_constexpr(16):
                idx[i] = _load_clamped_index(ids, base + Int64(i), limit)
        return idx

    @role(11, regs=112)
    @cute.jit
    def masks(self, p: MlaGather4Params, *, bitmask: Producer, work: WorkCursor, me: Local):
        """Publish two validity words per block without waiting for KV reuse."""
        while work.valid:
            token, blocks, batch = self._work_item(p, work.item)
            _, limit = self._span(p, token, batch, me.lane)
            ids = p.indices[Int64(batch), Int64(token), None]
            for step in cutlass.range(blocks, unroll=1):
                block = blocks - 1 - step
                with bitmask.produce() as bm:
                    bits = bm.view(write=True)
                    for word in cutlass.range_constexpr(2):
                        if const_expr(self.aligned_indices):
                            key = ids[block * 64 + word * 32 + me.lane]
                            valid = (key >= Int32(0)) & (key < limit)
                        else:
                            slot = Int64(block * 64 + word * 32 + me.lane)
                            valid = _load_clamped_index(ids, slot, limit) >= Int32(0)
                        ballot = cute.arch.vote_ballot_sync(valid)
                        if me.lane == word:
                            bits[word] = ballot
            work.advance()
        return bitmask, work

    def _gather_setup(self, p: MlaGather4Params):
        kv_bar = self.barrier_ptr("kv")
        with unchecked(
            "raw-buffer", reason="Each gather warp waits for KV empty and completes its bytes on the leader's KV full"
        ):
            v_base = self.buffer("V").iterator.toint()
            k_base = self.buffer("K").iterator.toint() if const_expr(self.has_rope) else None
        desc = _descriptor_addr(p.v_atom)
        kdesc = _descriptor_addr(p.k_atom) if const_expr(self.has_rope) else None
        return kv_bar, v_base, k_base, desc, kdesc

    def _issue_gather_boxes(self, idx, warp_idx, stage, base, limit, rank, kv_bar, v_base, k_base, desc, kdesc):
        with cute.arch.elect_one():
            for i in range(4):
                row = warp_idx * 16 + 4 * i
                rows = []
                for j in range(4):
                    raw = idx[4 * i + j]
                    rows.append(cutlass.select_((raw >= 0) & (raw < limit), base + raw, Int32(-1)))
                if self.has_rope:
                    _issue_gather4(kdesc, kv_bar + stage, k_base + stage * 4096 + row * 64, rank * 32, rows)
                for seg in range(4):
                    dst = v_base + stage * 32768 + (seg * 64 + row) * 128
                    _issue_gather4(desc, kv_bar + stage, dst, rank * 256 + seg * 64, rows)

    # At 80 or 88 registers, packed gather4 with RoPE spills on sm_107a.
    @role(12, regs=96)
    @cute.jit
    def gather_arm(self, p: MlaGather4Params, *, kv: Producer, work: WorkCursor, me: Local):
        """Arm KV on the leader and gather keys 0-15 on both ranks.

        Binding ``kv`` to an actual per-CTA gather issuer guarantees neither rank
        can have its EMPTY phase flipped before its ``kv.produce()`` wait completes,
        because leader FULL cannot complete until both ranks issue their boxes.
        """
        rank = self.cluster.rank()
        kv_bar, v_base, k_base, desc, kdesc = self._gather_setup(p)
        while work.valid:
            token, blocks, batch = self._work_item(p, work.item)
            base, limit = self._span(p, token, batch, me.lane)
            ids = p.indices[Int64(batch), Int64(token), None]
            for step in cutlass.range(blocks, unroll=1):
                block = blocks - 1 - step
                idx = self._load_warp_indices(ids, 4 * block, limit)
                with (
                    unchecked(
                        "tma",
                        reason="Per CTA, 4 gather warps issue 16 x 512 B of V and optionally 4 x 256 B of K each",
                    ),
                    kv.produce() as h,
                ):
                    h.access("V", write=True, by="tma")
                    if const_expr(self.has_rope):
                        h.access("K", write=True, by="tma")
                    self._issue_gather_boxes(idx, 0, h.index, base, limit, rank, kv_bar, v_base, k_base, desc, kdesc)
            work.advance()
        return kv, work

    @role(range(13, 16), regs=96)
    @cute.jit
    def gather(self, p: MlaGather4Params, *, work: WorkCursor, me: Local):
        """Warps 13-15 follow kv's empty parity and gather keys 16-63."""
        rank = self.cluster.rank()
        kv_bar, v_base, k_base, desc, kdesc = self._gather_setup(p)
        # Reassign the cursor explicitly so both dynamic loops carry the epoch.
        epoch = Int32(0)
        while work.valid:
            token, blocks, batch = self._work_item(p, work.item)
            base, limit = self._span(p, token, batch, me.lane)
            ids = p.indices[Int64(batch), Int64(token), None]
            for step in cutlass.range(blocks, unroll=1):
                block = blocks - 1 - step
                idx = self._load_warp_indices(ids, 4 * block + me.warp + 1, limit)
                stage = epoch & 3
                cute.arch.mbarrier_wait(kv_bar + 4 + stage, (epoch >> 2) ^ 1)
                self._issue_gather_boxes(
                    idx, me.warp + 1, stage, base, limit, rank, kv_bar, v_base, k_base, desc, kdesc
                )
                epoch = (epoch + 1) & 7
            work.advance()
        return work

    def _score(self, p, s, kv, cursor, tmem, q, qr, v, k):
        # QK peeks one KV ahead. Only the PV consumer below releases its slot.
        stage = cursor.index
        with s.produce():
            cute.arch.mbarrier_wait(kv.full_barrier(stage), cursor.phase)
            tcgen05_after_thread_sync()
            acc = cute.make_tensor(tmem.view("S", 0, write=True, by="umma"), p.s_layout)
            if self.has_rope:
                tmem.access("Qr", 0, read=True, by="umma")
                _umma(p.sd_mma, acc, qr, k[None, None, None, stage], False)
            tmem.access("Qv", 0, read=True, by="umma")
            _umma(p.sd_mma, acc, q, v[None, None, None, stage], self.has_rope)
        advance_state(cursor, 1)
        return s, cursor

    def _pv(self, p, tmem, prob, vt, stage, split, accumulate):
        acc = cute.make_tensor(tmem.view("O", split, write=True, by="umma"), p.o_layout)
        _umma(p.pv_mma, acc, prob, vt[split][None, None, None, stage], accumulate)

    def _values(self, p, po, kv, tmem, prob, vt, accumulate):
        # QK already observed KV-full. Recheck it before the critical PO wait
        # so PV can issue immediately when the softmax warps publish P.
        with kv.consume() as vh, po.consume() as ph:
            ph.access(read=True, by="umma")
            vh.access("Vt", read=True, by="umma")
            for split in range(2):
                self._pv(p, tmem, prob[None, None, None, ph.index], vt, vh.index, split, accumulate)
        return po, kv

    @role(9, regs=112, cta="leader")
    @cute.jit
    def mma(
        self,
        p: MlaGather4Params,
        *,
        kv: Consumer,
        qv: Consumer,
        q_used: Producer,
        qr: Consumer,
        utccp_bar: Barriers,
        po: Consumer,
        s: Producer,
        o: Producer,
        tmem: Tmem,
        work: WorkCursor,
    ):
        q = _ts_fragment(p.sd_mma, tmem, "Qv", p.qv_layout)
        qr_frag = _ts_fragment(p.sd_mma, tmem, "Qr", p.qr_layout) if const_expr(self.has_rope) else None
        v = p.sd_mma.make_fragment_B(self.buffer("V"))
        k = p.sd_mma.make_fragment_B(self.buffer("K")) if const_expr(self.has_rope) else None
        prob = p.pv_mma.make_fragment_A(self.buffer("P"))
        vt0 = self.buffer("Vt")
        vt = [p.pv_mma.make_fragment_B(cute.make_tensor(vt0.iterator + 8192 * j, vt0.layout)) for j in range(2)]
        cursor = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, stages=4)
        phase = Int32(0)
        while work.valid:
            _, blocks, _ = self._work_item(p, work.item)
            if const_expr(self.tma_output):
                copied = q_used.acquire()
            for part in cutlass.range_constexpr(2):
                with qv.consume() as h:
                    addr = tmem.view("Qv", 0, write=True, by="umma").toint() + part * 64
                    _copy_q(addr, h.view(read=True, by="umma"), 64, 2)
            if const_expr(self.tma_output):
                copied.commit()
            if const_expr(self.has_rope):
                with qr.consume() as rh:
                    addr = tmem.view("Qr", 0, write=True, by="umma").toint()
                    _copy_q(addr, rh.view(read=True, by="umma"), 32, 1)
            with cute.arch.elect_one():
                tcgen05.commit(utccp_bar, cta_group=self.cluster.cta_group)
            cute.arch.mbarrier_wait(utccp_bar, phase)
            tcgen05_after_thread_sync()
            phase ^= 1
            s, cursor = self._score(p, s, kv, cursor, tmem, q, qr_frag, v, k)
            if const_expr(not self.store_p):
                with o.produce():
                    for step in cutlass.range(blocks - 1, unroll=1):
                        s, cursor = self._score(p, s, kv, cursor, tmem, q, qr_frag, v, k)
                        po, kv = self._values(p, po, kv, tmem, prob, vt, step != 0)
                    po, kv = self._values(p, po, kv, tmem, prob, vt, blocks != 1)
            else:
                for g in cutlass.range(blocks // 2, unroll=1):
                    s, cursor = self._score(p, s, kv, cursor, tmem, q, qr_frag, v, k)
                    with kv.consume() as vh, po.consume() as ph:
                        ph.access(read=True, by="umma")
                        vh.access("Vt", read=True, by="umma")
                        hi = prob[None, None, None, ph.index]
                        h0 = o.acquire(0)
                        self._pv(p, tmem, hi, vt, vh.index, 0, g != 0)
                        h1 = o.acquire(1)
                        self._pv(p, tmem, hi, vt, vh.index, 1, g != 0)
                    if g < blocks // 2 - 1:
                        s, cursor = self._score(p, s, kv, cursor, tmem, q, qr_frag, v, k)
                    with kv.consume() as vh, po.consume() as ph:
                        ph.access(read=True, by="umma")
                        vh.access("Vt", read=True, by="umma")
                        lo = prob[None, None, None, ph.index]
                        self._pv(p, tmem, lo, vt, vh.index, 0, True)
                        h0.commit()
                        self._pv(p, tmem, lo, vt, vh.index, 1, True)
                        h1.commit()
            work.advance()
        return kv, qv, qr, q_used, po, s, o, work

    @cute.jit
    def _mask_scores(self, r, mask):
        if mask != Uint32(0xFFFFFFFF):
            for j in cutlass.range_constexpr(32):
                r[j] = r[j] if ((mask >> j) & 1) != 0 else -Float32.inf

    @cute.jit
    def _load_and_mask_scores(self, s, bitmask, tmem, ld, tS0, tS1, r_shape, exchange, pair_idx, tid, half):
        """Load the retained and exchanged 32-column halves in warp-specific order."""
        r = cute.make_rmem_tensor(r_shape, Float32)
        peer = cute.make_rmem_tensor(r_shape, Float32)
        with bitmask.consume(skip_fence="both", reason=BOTH_FENCES_COVERED) as bm:
            bits = bm.view(read=True)
            mask = bits[half]
            peer_mask = bits[1 - half]
        with s.consume():
            tmem.access("S", 0, read=True, by="threads")
            cute.copy(ld, tS0, r)
            cute.copy(ld, tS1, peer)
        # Mask invalid keys in both partials before exchange: a single warp-uniform
        # branch is skipped on all-valid blocks (keeping add -> max straight-line)
        # while neutralizing 0 * nonfinite(Q) = NaN in the exchanged peer partial.
        if const_expr(not self.store_p):  # noqa: SIM102
            if (mask & peer_mask) != Uint32(0xFFFFFFFF):
                for j in cutlass.range_constexpr(32):
                    r[j] = r[j] if ((mask >> j) & 1) != 0 else -Float32.inf
                    peer[j] = peer[j] if ((peer_mask >> j) & 1) != 0 else Float32(0.0)
        peer_vec = cute.make_tensor(peer.iterator, cute.make_layout((4, 8)))
        cute.autovec_copy(peer_vec, exchange[None, tid ^ 64, None])
        self.pair_bar[pair_idx].sync(skip_fence="both", reason=BOTH_FENCES_COVERED)
        cute.autovec_copy(exchange[None, tid, None], peer_vec)
        for j in cutlass.range_constexpr(0, 32, 2):
            r[j], r[j + 1] = cute.arch.add_packed_f32x2((r[j], r[j + 1]), (peer[j], peer[j + 1]))
        if const_expr(self.store_p):
            self._mask_scores(r, mask)
        return s, bitmask, r

    @cute.jit
    def _exp_p(self, r, safe_max, scale_log2):
        for i in cutlass.range_constexpr(0, 32, 2):
            centered = cute.arch.sub_packed_f32x2((r[i], r[i + 1]), (safe_max, safe_max))
            a, b = cute.arch.mul_packed_f32x2(centered, (scale_log2, scale_log2))
            r[i] = cute.math.exp2(a, fastmath=True)
            r[i + 1] = cute.math.exp2(b, fastmath=True)
        rP = cute.make_rmem_tensor_like(r, BFloat16)
        rP.store(r.load().to(BFloat16))
        return rP

    def _store_p(self, ph, st, tP, rP):
        ph.access(write=True)
        cute.copy(st, st.retile(rP), tP[None, None, None, ph.index])

    def _output_copies(self, p, tmem, tid):
        tiles = [cute.make_tensor(tmem.ptr("O", k), p.o_layout)[(None, None), 0, 0] for k in range(2)]
        atom_ld = cute.make_copy_atom(tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(32)), Float32)
        atom_st = cute.make_copy_atom(tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(32)), Float32)
        ld = tcgen05.make_tmem_copy(atom_ld, tiles[0]).get_slice(tid)
        st = tcgen05.make_tmem_copy(atom_st, tiles[0]).get_slice(tid)
        src = [ld.partition_S(tile) for tile in tiles]
        dst = [st.partition_D(tile) for tile in tiles]
        shape = ld.partition_D(cute.make_identity_tensor(tiles[0].shape))[None, None, 0].shape
        return ld, st, src, dst, shape

    def _rescale_half(self, tmem, split, factor, ld, st, src, dst, shape):
        tmem.access("O", split, read=True, write=True)
        for chunk in range(4):
            r = cute.make_rmem_tensor(shape, Float32)
            cute.copy(ld, src[split][None, None, chunk], r)
            for i in range(0, 32, 2):
                r[i], r[i + 1] = cute.arch.mul_packed_f32x2((r[i], r[i + 1]), (factor, factor))
            cute.copy(st, r, dst[split][None, None, chunk])

    @role(range(4), regs=176)
    @cute.jit
    def softmax(
        self,
        p: MlaGather4Params,
        *,
        s: Consumer,
        bitmask: Consumer,
        po: Producer,
        stats: Producer,
        final_stats: Producer,
        work: WorkCursor,
        tmem: Tmem,
        me: Local,
    ):
        """Sum dual-GEMM halves, update the softmax center and sum, then publish BF16 P."""
        tid = me.tmem_row
        row, half = tid % 64, tid // 64
        head = self.cluster.rank() * 64 + row
        pair_idx = me.warp % 2

        # One ld per 32-column half, not the full dual-GEMM 64-column layout.
        half_layout = _layout_e_tmem(64)
        tSAcc0 = cute.make_tensor(tmem.ptr("S") + half * 32, half_layout)[(None, None), 0, 0]
        tSAcc1 = cute.make_tensor(tmem.ptr("S") + (1 - half) * 32, half_layout)[(None, None), 0, 0]
        atom_ld = cute.make_copy_atom(tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(32)), Float32)
        tiled_ld = tcgen05.make_tmem_copy(atom_ld, tSAcc0)
        ld = tiled_ld.get_slice(tid)
        tS0 = ld.partition_S(tSAcc0)
        tS1 = ld.partition_S(tSAcc1)
        r_shape = ld.partition_D(cute.make_identity_tensor(tSAcc0.shape)).shape

        atom_st = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), BFloat16, num_bits_per_copy=128)
        st = cute.make_tiled_copy_D(atom_st, tiled_ld).get_slice(tid)
        smem_p = cute.composition(self.buffer("P"), cute.make_ordered_layout((64, 64, self.pstages), order=(0, 1, 2)))
        tP = st.partition_D(smem_p)

        exchange = self.buffer("exchange")
        row_max_buf = self.buffer("row_max")
        scale_log2 = p.scale * math.log2(math.e)
        if const_expr(self.store_p):
            tmem.skip_teardown_drain("store", reason="saved-P softmax only loads score accumulators")
            o_copies = None
        else:
            o_copies = self._output_copies(p, tmem, tid)

        while work.valid:
            token, blocks, batch = self._work_item(p, work.item)
            b64, t64 = Int64(batch), Int64(token)
            running_max = Float32(-Float32.inf)
            running_sum = Float32(0.0)

            if const_expr(not self.store_p):
                for step in cutlass.range(blocks, unroll=1):
                    s, bitmask, r = self._load_and_mask_scores(
                        s, bitmask, tmem, ld, tS0, tS1, r_shape, exchange, pair_idx, tid, half
                    )
                    local_max = (
                        cute.make_tensor(r.iterator, cute.make_layout(32))
                        .load()
                        .reduce(cute.ReductionOp.MAX, running_max, 0)
                    )
                    row_max_buf[row, half] = local_max
                    self.pair_bar[pair_idx].sync(skip_fence="both", reason=BOTH_FENCES_COVERED)
                    new_max = cute.arch.fmax(local_max, row_max_buf[row, 1 - half])
                    # Both partner warps see the same per-head maxima. If any lane
                    # exceeds the threshold, recenter the entire warp together.
                    if const_expr(self.delayed_rescale):
                        update = (new_max - running_max) * scale_log2 > p.rescale_threshold
                        rescale = cute.arch.vote_ballot_sync(update) != 0
                        new_max = new_max if rescale else running_max
                    else:
                        rescale = cute.arch.vote_ballot_sync(new_max > running_max) != 0
                    safe_max = new_max if new_max != -Float32.inf else Float32(0.0)
                    acc_scale = cute.math.exp2((running_max - safe_max) * scale_log2)
                    running_max = new_max
                    rP = self._exp_p(r, safe_max, scale_log2)
                    running_sum = _accumulate_row_sum(r, running_sum * acc_scale, 32)
                    with po.produce() as ph:
                        self._store_p(ph, st, tP, rP)
                        # The first PV overwrites O; the previous token may still be draining it.
                        if (step != 0) & rescale:
                            for split in cutlass.range_constexpr(2):
                                self._rescale_half(tmem, split, acc_scale, *o_copies)
            else:
                groups = blocks // 2
                for step in cutlass.range(groups, unroll=1):
                    group = groups - 1 - step
                    stat = stats.acquire(skip_fence="both", reason=BOTH_FENCES_COVERED)
                    s, bitmask, r_hi = self._load_and_mask_scores(
                        s, bitmask, tmem, ld, tS0, tS1, r_shape, exchange, pair_idx, tid, half
                    )
                    local_max = (
                        cute.make_tensor(r_hi.iterator, cute.make_layout(32))
                        .load()
                        .reduce(cute.ReductionOp.MAX, running_max, 0)
                    )
                    # Synchronize the pair before loading r_lo so neither partner overwrites
                    # exchange while the other still reads r_hi's lane-half exchange slot.
                    self.pair_bar[pair_idx].sync(skip_fence="both", reason=BOTH_FENCES_COVERED)
                    s, bitmask, r_lo = self._load_and_mask_scores(
                        s, bitmask, tmem, ld, tS0, tS1, r_shape, exchange, pair_idx, tid, half
                    )
                    local_max = (
                        cute.make_tensor(r_lo.iterator, cute.make_layout(32))
                        .load()
                        .reduce(cute.ReductionOp.MAX, local_max, 0)
                    )
                    row_max_buf[row, half] = local_max
                    # The previous pair's TMA store may still read P[0:2].
                    bulk_wait_group(0, read=True)
                    self.save_bar.sync(skip_fence="both", reason=BOTH_FENCES_COVERED)
                    new_max = cute.arch.fmax(row_max_buf[row, 0], row_max_buf[row, 1])
                    safe_max = new_max if new_max != -Float32.inf else Float32(0.0)
                    delta = (running_max - safe_max) * scale_log2
                    acc_scale = cute.math.exp2(delta)
                    running_max = new_max
                    if half == 0:
                        stat.view(write=True)[row] = acc_scale
                    stat.commit()
                    if (half == 0) & (head < self.nheads):
                        p.row_max[b64, t64, Int64(group), Int64(head)] = safe_max
                    rP = self._exp_p(r_hi, safe_max, scale_log2)
                    with po.produce(skip_fence="both", reason=BOTH_FENCES_COVERED) as ph:
                        self._store_p(ph, st, tP, rP)
                    running_sum = _accumulate_row_sum(r_hi, running_sum * acc_scale, 32)
                    rP = self._exp_p(r_lo, safe_max, scale_log2)
                    with po.produce(skip_fence="both", reason=BOTH_FENCES_COVERED) as ph:
                        self._store_p(ph, st, tP, rP)
                    running_sum = _accumulate_row_sum(r_lo, running_sum, 32)
                    # po supplied the per-writer async proxy fence. PV and TMA
                    # can read the same two slots. Refill waits for both readers.
                    self.save_bar.sync(skip_fence="both", reason=BOTH_FENCES_COVERED)
                    if me.warp == 0:
                        gp = cute.local_tile(p.p_view[None, None, token, batch], (64, 64), (self.cluster.rank(), None))
                        sm, gm = tma_partition_tiles(p.p_atom, smem_p, gp, tile_rank=2)
                        cute.copy(p.p_atom, sm[None, 0], gm[None, 2 * group + 1])
                        cute.copy(p.p_atom, sm[None, 1], gm[None, 2 * group])
                    bulk_commit_group()
                bulk_wait_group(0, read=True)

            with final_stats.produce(skip_fence="both", reason=BOTH_FENCES_COVERED) as f:
                data = f.view(write=True)
                data[row, half + 1] = running_sum
                if half == 0:
                    data[row, 0] = running_max
            work.advance()
        return s, bitmask, po, stats, final_stats, work

    # -------------------------------------------------------------------------
    # Correction / epilogue role (warps 4-7): rescale O, merge sink, store O/LSE
    # -------------------------------------------------------------------------

    @cute.jit
    def _clear_skipped_groups(self, p, b64, t64, groups, tid):
        """Skipped groups precede any valid keys in the descending scan: P and safe_max are zero."""
        # Correction warps fill only the skipped suffix; TMA stores the disjoint prefix.
        zeros = cute.make_rmem_tensor((16,), BFloat16)
        zeros.fill(BFloat16(0.0))
        for group in cutlass.range(groups, (p.indices.shape[2] + 127) // 128, unroll=1):
            for i in cutlass.range_constexpr(4):
                head = self.cluster.rank() * 64 + i * 16 + tid // 8
                if head < self.nheads:
                    dst = p.saved_p[b64, t64, Int64(head), None]
                    cute.local_tile(dst, (16,), (group * 8 + tid % 8,)).store(zeros.load())
            head = self.cluster.rank() * 64 + tid
            if (tid < 64) & (head < self.nheads):
                p.row_max[b64, t64, Int64(group), Int64(head)] = Float32(0.0)

    @role(range(4, 8), regs=128)
    @cute.jit
    def correction(
        self,
        p: MlaGather4Params,
        *,
        stats: Consumer,
        final_stats: Consumer,
        q_used: Consumer,
        reuse: Consumer,
        o: Consumer,
        work: WorkCursor,
        tmem: Tmem,
        me: Local,
    ):
        """Correction/epilogue role: rescale TMEM ``O``, merge sink into ``LSE``, store ``O``/``O_lo``."""
        row = me.tmem_row % 64
        copies = self._output_copies(p, tmem, me.tmem_row)
        previous, previous_batch = Int32(-1), Int32(0)
        while work.valid:
            token, blocks, batch = self._work_item(p, work.item)
            if const_expr(self.store_p):
                if const_expr(self.causal):
                    self._clear_skipped_groups(p, Int64(batch), Int64(token), blocks // 2, me.tmem_row)
                with stats.consume():  # Nothing precedes the first PV.
                    pass
                for _ in cutlass.range(blocks // 2 - 1, unroll=1):
                    with stats.consume() as sh:
                        factor = sh.view(read=True)[row]
                    rescale = cute.arch.vote_ballot_sync(factor < 1.0) != 0
                    for split in cutlass.range_constexpr(2):
                        with o.consume(split):
                            if rescale:
                                self._rescale_half(tmem, split, factor, *copies)

            if const_expr(self.tma_output):
                # Q(i) can load while O(i-1) drains from TMEM. Its two slots
                # return to load_q only after the O store finishes reading them.
                with reuse.consume() as credit:
                    if previous >= 0:
                        credit.access(write=True)
                        final_stats, o, q_used = self._write_output(
                            p, previous, previous_batch, final_stats, o, q_used, tmem, me, copies, False
                        )
                    else:
                        with q_used.consume():
                            pass
                previous, previous_batch = token, batch
            else:
                final_stats, o, q_used = self._write_output(
                    p, token, batch, final_stats, o, q_used, tmem, me, copies, True
                )
            work.advance()
        if const_expr(self.tma_output):  # noqa: SIM102
            if previous >= 0:
                # The last output has no successor Q to wait for.
                final_stats, o, q_used = self._write_output(
                    p, previous, previous_batch, final_stats, o, q_used, tmem, me, copies, True
                )
        return stats, final_stats, o, q_used, reuse, work

    @cute.jit
    def _write_output(self, p, token, batch, final_stats, o, q_used, tmem, me, copies, last: cutlass.Constexpr):
        tid = me.tmem_row
        row, half = tid % 64, tid // 64
        head = self.cluster.rank() * 64 + row
        ld, _, src, _, r_shape = copies
        if const_expr(self.tma_output):
            with unchecked(
                "raw-buffer", reason="q_used orders both ranks' Qv reads before O_write; reuse guards the next fill"
            ):
                so = self.buffer("O_write")[None, None, None, 0]
        b64, t64, h64 = Int64(batch), Int64(token), Int64(head)
        with final_stats.consume() as f:
            data = f.view(read=True)
            raw_max = data[row, 0]
            denom = data[row, 1] + data[row, 2]
        row_max_nat = raw_max * p.scale
        has_keys = denom > 0.0
        zero_output = not has_keys
        correction = Float32(1.0)
        sink_nat = -Float32.inf
        if const_expr(self.has_sink):
            if head < self.nheads:
                sink_nat = Float32(p.sink[h64])
            if has_keys:
                if sink_nat == Float32.inf:
                    zero_output = True
                    correction = Float32(0.0)
                    denom = Float32(1.0)
                    row_max_nat = Float32.inf
                elif sink_nat > row_max_nat:
                    # Delayed centers can shift sink_nat - row_max_nat into FP32 subnormals;
                    # disable FTZ on the once-per-query correction when rescaling was delayed.
                    correction = cute.math.exp2(
                        (row_max_nat - sink_nat) * math.log2(math.e),
                        fastmath=const_expr(not self.delayed_rescale),
                    )
                    denom = denom * correction + 1.0
                    row_max_nat = sink_nat
                elif sink_nat != -Float32.inf:
                    denom += cute.math.exp2((sink_nat - row_max_nat) * math.log2(math.e), fastmath=True)
        if const_expr(self.delayed_rescale):
            # Preserve subnormal reciprocals (e.g. denom >= 2**127 under large thresholds).
            scale = (correction / denom) if not zero_output else Float32(0.0)
        else:
            scale = cute.arch.rcp_approx(denom) * correction if has_keys else Float32(0.0)
        if (half == 0) & (head < self.nheads):
            lse = sink_nat
            if has_keys:
                lse = (
                    Float32.inf
                    if row_max_nat == Float32.inf
                    else row_max_nat + cute.math.log2(denom, fastmath=True) * math.log(2.0)
                )
            p.lse[b64, t64, h64] = lse
            if const_expr(self.store_bwd_stats):
                p.bwd_max[b64, t64, h64] = raw_max
                p.bwd_inv_sum[b64, t64, h64] = scale
        for split in cutlass.range_constexpr(2):
            if const_expr(self.store_p):
                oh = o.wait(split)
            elif const_expr(split == 0):
                oh = o.wait()
            tmem.access("O", split, read=True)
            for chunk in cutlass.range_constexpr(4):
                tile = src[split][None, None, chunk]
                r = cute.make_rmem_tensor(r_shape, Float32)
                cute.copy(ld, tile, r)
                if const_expr(self.tma_output):
                    scaled = cute.make_tensor(r.iterator, cute.make_layout(32)).load() * scale
                    hi = scaled.to(BFloat16)
                    if const_expr(split == 0 and chunk == 0 and not last):
                        with q_used.consume():
                            pass
                    vec = cute.make_rmem_tensor((32,), BFloat16)
                    if zero_output:
                        vec.fill(BFloat16(0.0))
                    else:
                        vec.store(hi)
                    line = so[None, row, half * 4 + split * 2 + chunk // 2]
                    cute.autovec_copy(vec, cute.local_tile(line, (32,), (chunk % 2,)))
                elif head < self.nheads:
                    col_chunk = half * 8 + split * 4 + chunk
                    out = cute.local_tile(p.out[b64, t64, h64, None], (32,), (col_chunk,))
                    if zero_output:
                        zeros = cute.make_rmem_tensor((32,), BFloat16)
                        zeros.fill(BFloat16(0.0))
                        out.store(zeros.load())
                        if const_expr(self.store_o_lo):
                            lo = cute.local_tile(p.o_lo[b64, t64, h64, None], (32,), (col_chunk,))
                            lo.store(zeros.load())
                    else:
                        rflat = cute.make_tensor(r.iterator, cute.make_layout(32))
                        scaled = rflat.load() * scale
                        hi = scaled.to(BFloat16)
                        out.store(hi)
                        if const_expr(self.store_o_lo):
                            lo = cute.local_tile(p.o_lo[b64, t64, h64, None], (32,), (col_chunk,))
                            lo.store((scaled - hi.to(Float32)).to(BFloat16))
            if const_expr(self.store_p or split == 1):
                oh.release()
        if const_expr(self.tma_output):
            cute.arch.fence_view_async_shared()
            self.write_bar.sync()
            if me.warp == 0:
                dst = cute.local_tile(
                    p.o_view[None, None, None, token, batch], (64, 64, 8), (0, self.cluster.rank(), 0)
                )
                sm, gm = tma_partition_tiles(p.o_atom, so, dst)
                cute.copy(p.o_atom, sm, gm)
            bulk_commit_group()
            bulk_wait_group(0, read=True)
            self.write_bar.sync()
        return final_stats, o, q_used


@jit_cache
def compile_sparse_mla_fwd_gather4(op: SparseMlaFwdGather4Kernel):
    """Compile once per protocol, not per batch, sequence length, or gather length."""
    target = get_compile_target()
    b, sq, sk = cute.sym_int(), cute.sym_int(), cute.sym_int()
    top_k = cute.sym_int(divisibility=128) if op.aligned_indices else cute.sym_int()
    p_width = top_k if op.aligned_indices else cute.sym_int(divisibility=128)
    h = op.nheads

    def aligned(shape):
        return make_fake_strided_tensor(BFloat16, shape, stride_divisibility=8)

    def output(shape):
        # Fresh contiguous O/O_lo (D=512) and P (K divisible by 128) have 32-byte
        # aligned rows, enabling STG.E.ENL2.256 and satisfying the P TMA store.
        return make_fake_strided_tensor(BFloat16, shape, stride_divisibility=16)

    qo, kv = (b, sq, h, 512), (b, sk, 1, 512)
    cu = make_fake_compact_tensor(Int32, (cute.sym_int(),), assumed_align=4) if op.varlen else None
    return compile_tvm_ffi(
        op,
        aligned(qo),
        aligned(kv),
        make_fake_strided_tensor(op.index_dtype, (b, sq, top_k), stride_divisibility=8 if op.aligned_indices else 1),
        aligned((b, sq, h, 64)) if op.has_rope else None,
        aligned((b, sk, 1, 64)) if op.has_rope else None,
        cu,
        cu,
        make_fake_strided_tensor(op.sink_dtype, (h,), contiguous_dim=None) if op.has_sink else None,
        output(qo),
        make_fake_strided_tensor(Float32, (b, sq, h)),
        output((b, sq, h, p_width)) if op.store_p else None,
        make_fake_strided_tensor(Float32, (b, sq, cute.sym_int(), h)) if op.store_p else None,
        output(qo) if op.store_o_lo else None,
        make_fake_strided_tensor(Float32, (b, sq, h)) if op.store_bwd_stats else None,
        make_fake_strided_tensor(Float32, (b, sq, h)) if op.store_bwd_stats else None,
        Float32(1.0),
        Float32(0.0),
        name="sparse_mla_fwd_gather4",
        opt_level=3,
        gpu_arch=target.gpu_arch,
    )


def supports_gather4_mla_fwd(
    kv_latent: torch.Tensor, k_rope: torch.Tensor | None, kv_indices: torch.Tensor, *, varlen: bool
) -> bool:
    """Check extra gather4 layout requirements without reading device data.

    Aligned multiples-of-128 int32 index rows use 32-byte vector loads; other
    unit-stride int32/int64 index layouts use bounded scalar loads. Both KV maps
    flatten batch and token into a signed int32 row coordinate with a single row
    pitch. The common launcher separately validates the BF16 operands and allocates
    128-padded contiguous P.
    """
    if not GATHER4_AVAILABLE:
        return False
    rank = 3 if varlen else 4
    if kv_indices.ndim != rank - 1 or kv_indices.dtype not in (torch.int32, torch.int64) or kv_indices.stride(-1) != 1:
        return False
    if not 0 < kv_indices.shape[-1] <= 2**31 - 128:
        return False
    if kv_latent.ndim != rank or math.prod(kv_latent.shape[:-2]) > 2**31 - 1:
        return False
    for x in (kv_latent, k_rope):
        if x is None:
            continue
        if x.ndim != rank or not 0 < x.stride(-3) < 2**39:  # TMA byte strides must fit in 40 bits.
            return False
        if not varlen and x.shape[0] > 1 and x.stride(0) != x.shape[1] * x.stride(1):
            return False
    return True


def sparse_mla_fwd_gather4(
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Launch the dual-GEMM gather4 pair directly for ``65 <= H <= 128``.

    See :func:`sparse_mla_fwd` for the result contract and the sequential
    fallback used for recompute-P training and unsupported gather layouts.
    """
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
        fn_name="sparse_mla_fwd_gather4",
    )
    if h < 65:
        raise ValueError(f"expected 65 <= H <= 128, got {h}")
    if empty:
        return result
    if not supports_gather4_mla_fwd(kv_latent, k_rope, kv_indices, varlen=varlen):
        raise ValueError(
            "gather4 requires unit-stride int32/int64 index rows and uniformly pitched int32-addressable KV rows"
        )
    target = detect_cuda_compile_target(q_latent.device.index)
    sink_type = None if attention_sink is None else cute_dtype(attention_sink.dtype).cute_type
    aligned_indices = (
        kv_indices.dtype == torch.int32
        and kv_indices.shape[-1] % 128 == 0
        and kv_indices.data_ptr() % 32 == 0
        and all(s % 8 == 0 for s in kv_indices.stride()[:-1])
    )
    extra_kwargs = {}
    if not aligned_indices:
        extra_kwargs["aligned_indices"] = False
    if kv_indices.dtype == torch.int64:
        extra_kwargs["index_dtype"] = Int64
    op = SparseMlaFwdGather4Kernel.get_or_build(
        h,
        q_rope is not None,
        causal,
        varlen,
        save,
        low,
        sink_type,
        store_bwd_stats=bwd_max is not None,
        delayed_rescale=not low and bwd_max is None and rescale_threshold > 0.0,
        checked=checked,
        **extra_kwargs,
    )
    with compile_target_scope(target):
        kernel = compile_sparse_mla_fwd_gather4(op)
    # A finite Python threshold must stay below +inf in the FP32 ABI:
    # the first nonempty block uses an infinite rise to seed its center.
    threshold = min(float(rescale_threshold), torch.finfo(torch.float32).max)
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
        extra_args=(threshold,),
    )
