# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified by Attention Gym in 2026: Warpdrive roles and native block-scaled scoring.

"""Native block-scaled MXFP8 scoring into the indexer's bounded FP32 slab."""

from collections.abc import Callable
from dataclasses import dataclass

import cutlass
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
import torch
from cuda.bindings import driver as cuda
from cutlass import Float8E8M0FNU, Float32, Uint8, Uint32, cute
from cutlass.cute.nvgpu import cpasync, tcgen05

from attn_gym._backends.cute.utils import cute_dtype
from attn_gym.warpdrive import (
    Consumer,
    Local,
    NamedBarrier,
    Producer,
    ProtocolError,
    Ring,
    RoleConfig,
    StageView,
    Tmem,
    TmemPlan,
    Umma,
    Warps,
    WorkCursor,
    role,
)
from attn_gym.warpdrive.cache import (
    compile_tvm_ffi,
    get_compile_target,
    jit_cache,
    make_fake_strided_tensor,
)

from .cute_kernel_base import ScoreParams
from .cute_score import IndexerScoreKernel
from .cute_score_inputs import fake_score_operands
from .mxfp8_mma import SCALE_GROUP, scale_layouts, scale_tensor, score_tile
from .mxfp8_scale_copy import copy_scales


@dataclass(frozen=True)
class MXScoreParams(ScoreParams):
    q_scale: cute.Tensor
    k_scale: cute.Tensor
    sQsf: cute.Tensor
    sKsf: cute.Tensor


class IndexerMXFP8ScoreKernel(IndexerScoreKernel):
    """One CTA scores a pair of queries against M128 candidate tiles at H=32/64, D=128.

    The TMA loader (warp 9) fills Q once and streams K. Warp 10 packs each operand's
    logical E8M0 scales (four per row) into native scale-factor layout in separate rings.
    Their Warps → Umma handoff proxy-fences the generic stores; TMA completion alone
    would not publish them. Warp 8 copies the scales into TMEM and issues four native
    D32 block-scaled MMAs per tile. Warpgroups 0 and 1 each drain one query's logits
    and reduce its heads. The accumulator's EMPTY waits for both query halves, and
    protects the corresponding K-scale TMEM columns from being overwritten as well.
    """

    name_prefix = "indexer_score_mxfp8"
    k_stages = 4
    acc_stages = 3
    sf_cols = 4

    def __init__(
        self,
        heads: int,
        head_dim: int,
        causal: bool,
        use_int64_offsets: bool = False,
        *,
        compress_ratio: int = 1,
        weight_dtype: type[cutlass.Numeric] = cutlass.BFloat16,
        contiguous_q_scales: bool = False,
        contiguous_k_scales: bool = False,
    ):
        super().__init__(
            heads,
            head_dim,
            causal,
            use_int64_offsets,
            compress_ratio=compress_ratio,
            contiguous_weight_heads=False,  # MX stages one scalar weight per thread.
            dtype=cutlass.Float8E4M3FN,
        )
        self.roles = {"load": RoleConfig(9)}
        if weight_dtype not in (cutlass.BFloat16, Float32):
            raise ValueError("MXFP8 indexer weights must be BF16 or FP32")
        self.weight_dtype = weight_dtype
        self.weights_ready = NamedBarrier(threads=256)
        self.contiguous_q_scales = contiguous_q_scales
        self.contiguous_k_scales = contiguous_k_scales
        self.qsf = Ring(
            self.q_stages,
            Warps,
            Umma,
            buffer=self.smem_plan.buffer("Qsf", Float8E8M0FNU, align=128),
        )
        self.ksf = Ring(
            self.k_stages,
            Warps,
            Umma,
            buffer=self.smem_plan.buffer("Ksf", Float8E8M0FNU, align=128),
        )
        # The handle picks the accumulator slot at runtime. Annotate accesses against the
        # whole (unaliasable) ring rather than attributing them to a static plan slot.
        self.tmem_plan = (
            TmemPlan()
            .region("acc", self.packed_heads * self.acc_stages)
            .region("Ksf", self.sf_cols, self.acc_stages)
            .region("Qsf", self.sf_cols)
        )

    def get_name(self) -> str:
        name = super().get_name()
        return f"{name}_qs{int(self.contiguous_q_scales)}_ks{int(self.contiguous_k_scales)}"

    @cute.jit
    def load_scales(
        self, src: cute.Tensor, first, extent, lane, is_query: cutlass.Constexpr, packed: cutlass.Constexpr
    ):
        """Read the four group bytes of this lane's rows ``lane + 32 * row_group`` of one SF stage.

        Returns (4,) words when ``packed``, else (group, row_group) bytes; ``store_scales`` writes them.
        """
        if cutlass.const_expr(packed):
            values = cute.recast_tensor(src, Uint32)
            fragment = cute.make_rmem_tensor((4,), Uint32)
        else:
            values = cute.recast_tensor(src, Uint8)
            fragment = cute.make_rmem_tensor((4, 4), Uint8)
        for row_group in cutlass.range_constexpr(4):
            row = lane + 32 * row_group
            if cutlass.const_expr(is_query):
                query = first + row // self.heads
                coord = (query, row % self.heads)
                valid = row < self.packed_heads and query < extent
            else:
                coord = (first + row,)
                valid = first + row < extent
            # Invalid rows multiply TMA's zero-filled data by one (E8M0 byte 127).
            if cutlass.const_expr(packed):
                value = Uint32(0x7F7F7F7F)
                if valid:
                    value = values[(*coord, 0)]
                fragment[row_group] = value
            else:
                for group in cutlass.range_constexpr(4):
                    value = Uint8(127)
                    if valid:
                        value = values[(*coord, group)]
                    fragment[group, row_group] = value
        return fragment

    @cute.jit
    def store_scales(self, fragment: cute.Tensor, dst: cute.Tensor, lane, packed: cutlass.Constexpr):
        """Write ``load_scales``'s bytes at ``lane * 16 + row_group * 4`` of one native SF stage."""
        if cutlass.const_expr(packed):
            native = cute.make_tensor(cute.recast_ptr(dst.iterator, dtype=Uint32), (4, 32))
            for row_group in cutlass.range_constexpr(4):
                native[row_group, lane] = fragment[row_group]
        else:
            native = cute.make_tensor(cute.recast_ptr(dst.iterator, dtype=Uint8), (4, 4, 32))
            for row_group in cutlass.range_constexpr(4):
                for group in cutlass.range_constexpr(4):
                    native[group, row_group, lane] = fragment[group, row_group]

    @role(warps=10)
    @cute.jit
    def scales(self, params: MXScoreParams, *, qsf: Producer, ksf: Producer, work: WorkCursor, me: Local):
        """Pack Q's scales once per item, then each K tile's scales.

        Storing each tile's scales right after loading them would expose one global-load round
        trip per tile on this single warp. Tile t + 1's scales are loaded into registers before
        tile t's are stored, so that latency overlaps the stage handoff. The last look-ahead
        reads only rows below the candidate extent and is discarded.
        """
        k_extent = params.scores.shape[2]
        while work.valid:
            batch, _, query0, first, end, _ = self.pair_work(params, work.item[0], work.item[1])
            k_scale = params.k_scale[batch, None, None]
            q_scales = self.load_scales(
                params.q_scale[batch, None, None, None],
                query0,
                params.weights.shape[1],
                me.lane,
                True,
                self.contiguous_q_scales,
            )
            k_scales = self.load_scales(
                k_scale, first * self.tile_candidates, k_extent, me.lane, False, self.contiguous_k_scales
            )
            with qsf.produce() as h:
                self.store_scales(q_scales, h.view("Qsf", write=True, by="threads"), me.lane, self.contiguous_q_scales)
            for tile in cutlass.range(first, end, unroll=0):
                upcoming = self.load_scales(
                    k_scale,
                    (self.upcast_offset(tile) + 1) * self.tile_candidates,
                    k_extent,
                    me.lane,
                    False,
                    self.contiguous_k_scales,
                )
                with ksf.produce() as h:
                    self.store_scales(
                        k_scales, h.view("Ksf", write=True, by="threads"), me.lane, self.contiguous_k_scales
                    )
                k_scales.store(upcoming.load())
            work.advance()
        return qsf, ksf, work

    @role(warps=8)
    @cute.jit
    def mma(
        self,
        params: MXScoreParams,
        *,
        q: Consumer,
        k: Consumer,
        qsf: Consumer,
        ksf: Consumer,
        acc: Producer,
        work: WorkCursor,
        tmem: Tmem,
    ):
        tiled_mma = params.tiled_mma
        accumulator = cute.make_tensor(tmem.ptr("acc"), params.acc_layout)
        fragment_k = tiled_mma.make_fragment_A(params.sK)
        k = k.views(K=StageView(fragment_k, axis=3))
        q = q.views(Q=StageView(tiled_mma.make_fragment_B(params.sQ), axis=3))
        k_layout, q_layout = scale_layouts(tiled_mma, self.mma_tile, params.sKsf, params.sQsf)
        ksf_base = tmem.ptr("Ksf")
        tQsf = scale_tensor(tmem.ptr("Qsf"), q_layout, self.sf_cols)
        while work.valid:
            _, _, _, first, end, _ = self.pair_work(params, work.item[0], work.item[1])
            q_full = q.wait()
            with qsf.consume() as scale:
                # Without an MMA tile, no accumulator wait orders this copy before TMEM free.
                if first < end:
                    copy_scales(scale.view("Qsf", read=True, by="umma"), tQsf)
            for _tile in cutlass.range(first, end, unroll=0):
                acc_empty = acc.acquire()
                k_full = k.wait()
                tKsf = scale_tensor(ksf_base + acc_empty.index * self.sf_cols, k_layout, self.sf_cols)
                with ksf.consume() as scale:
                    copy_scales(scale.view("Ksf", read=True, by="umma"), tKsf)
                tmem.access("acc", write=True, by="umma")
                score_tile(
                    tiled_mma,
                    k_full,
                    q_full,
                    cute.size(fragment_k, mode=[2]),
                    tKsf,
                    tQsf,
                    accumulator[(None, None, None, acc_empty.index)],
                )
                acc_empty.commit()
                k_full.release()
            q_full.release()
            work.advance()
        return q, k, qsf, ksf, acc, work

    @cute.jit
    def reduce_heads(self, logits: cute.Tensor, weights: cute.Tensor):
        """Accumulate four FP32 chains with two packed FMAs per four heads."""
        sum01 = (Float32(0), Float32(0))
        sum23 = (Float32(0), Float32(0))
        for group in cutlass.range_constexpr(self.heads // 4):
            h = 4 * group
            x0, x1, x2, x3 = logits[h], logits[h + 1], logits[h + 2], logits[h + 3]
            x0 = x0 if x0 > 0 else Float32(0)
            x1 = x1 if x1 > 0 else Float32(0)
            x2 = x2 if x2 > 0 else Float32(0)
            x3 = x3 if x3 > 0 else Float32(0)
            sum01 = cute.arch.fma_packed_f32x2((x0, x1), (weights[h], weights[h + 1]), sum01)
            sum23 = cute.arch.fma_packed_f32x2((x2, x3), (weights[h + 2], weights[h + 3]), sum23)
        return (sum01[0] + sum01[1]) + (sum23[0] + sum23[1])

    @role(warps=range(8))
    @cute.jit
    def epilogue(self, params: MXScoreParams, *, acc: Consumer, work: WorkCursor, tmem: Tmem, me: Local):
        if cutlass.const_expr(me.warps != 8):
            raise ProtocolError(f"epilogue: two M128 query halves need 8 warps, got {me.warps}")
        qi = me.warp // 4
        tidx = me.tmem_row % 128
        accumulator = cute.make_tensor(tmem.ptr("acc"), params.acc_layout)
        halves = cute.logical_divide(accumulator, ((None, self.heads), None, None, None))
        acc_tile = cute.group_modes(halves[((None, (None, 0)), None, None, 0)], 0, 2)
        tmem_atom = cute.make_copy_atom(tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(self.heads // 4)), Float32)
        tmem_copy = tcgen05.make_tmem_copy(tmem_atom, acc_tile)
        thread = tmem_copy.get_slice(tidx)
        coord_halves = cute.logical_divide(
            params.tiled_mma.get_slice(tidx).partition_C(cute.make_identity_tensor(self.mma_tile[:2])),
            ((None, self.heads), None, None),
        )
        candidate_lane = thread.partition_D(cute.group_modes(coord_halves[((None, (None, 0)), None, None)], 0, 2))[0][0]
        logits = cute.make_rmem_tensor(thread.partition_D(cute.make_identity_tensor(acc_tile.shape)).shape, Float32)
        assert cute.size(logits) == self.heads
        rW = cute.make_rmem_tensor((self.heads,), Float32)
        while work.valid:
            pair = self.upcast_offset(work.item[0])
            batch, _, query0, first, end, _ = self.pair_work(params, pair, work.item[1])
            if me.tid < self.packed_heads:
                query = query0 + me.tid // self.heads
                value = Float32(0)
                if query < params.weights.shape[1]:
                    value = Float32(params.weights[batch, query, me.tid % self.heads])
                params.sW[me.tid] = value
            self.weights_ready.sync()
            cute.autovec_copy(cute.logical_divide(params.sW, self.heads)[None, qi], rW)
            query = query0 + qi
            for tile in cutlass.range(first, end, unroll=0):
                with acc.consume() as h:
                    tmem.access("acc", read=True)
                    source = cute.group_modes(halves[((None, (None, qi)), None, None, h.index)], 0, 2)
                    cute.copy(tmem_copy, thread.partition_S(source), logits)
                candidate = self.upcast_offset(tile) * self.tile_candidates + candidate_lane
                valid = query < params.weights.shape[1] and candidate < params.scores.shape[2]
                if cutlass.const_expr(self.causal):
                    valid = valid and candidate < self.visible_candidates(query)
                if valid:
                    params.scores[pair, qi, candidate] = self.reduce_heads(logits, rW) * params.score_scale
            work.advance()
        return acc, work

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tma_atom_k: cute.CopyAtom,
        k: cute.Tensor,
        tma_atom_q: cute.CopyAtom,
        q: cute.Tensor,
        weights: cute.Tensor,
        q_scale: cute.Tensor,
        k_scale: cute.Tensor,
        scores: cute.Tensor,
        k_layout: cute.ComposedLayout,
        q_layout: cute.ComposedLayout,
        pair_start,
        score_scale: Float32,
        bound,
    ):
        smem = self.begin_roles(
            work=bound,
            layouts={
                "K": k_layout,
                "Q": q_layout,
                "Ksf": blockscaled_utils.make_smem_layout_sfa(tiled_mma, self.mma_tile, SCALE_GROUP, self.k_stages),
                "Qsf": blockscaled_utils.make_smem_layout_sfb(tiled_mma, self.mma_tile, SCALE_GROUP, self.q_stages),
            },
        )
        self.run_roles(
            MXScoreParams(
                tiled_mma=tiled_mma,
                tma_k=tma_atom_k,
                k=k,
                tma_q=tma_atom_q,
                q=q,
                sK=self.buffer("K"),
                sQ=self.buffer("Q"),
                sW=self.weight_stage(smem),
                acc_layout=tiled_mma.make_fragment_C(
                    cute.append(tiled_mma.partition_shape_C(self.mma_tile[:2]), self.acc_stages)
                ).layout,
                weights=weights,
                scores=scores,
                pair_start=pair_start,
                score_scale=score_scale,
                candidate_bounds=None,
                ctas_per_pair=cutlass.Int32(bound.space[1]),
                q_scale=q_scale,
                k_scale=k_scale,
                sKsf=self.buffer("Ksf"),
                sQsf=self.buffer("Qsf"),
            )
        )

    @cute.jit
    def __call__(
        self,
        q: cute.Tensor,
        k: cute.Tensor,
        weights: cute.Tensor,
        q_scale: cute.Tensor,
        k_scale: cute.Tensor,
        scores: cute.Tensor,
        pair_start,
        score_scale: Float32,
        stream: cuda.CUstream,
    ):
        assert q.element_type == self.dtype and k.element_type == self.dtype
        assert weights.element_type == self.weight_dtype
        assert q_scale.element_type == Float8E8M0FNU and k_scale.element_type == Float8E8M0FNU
        assert scores.element_type == Float32
        tiled_mma = cute.make_tiled_mma(
            tcgen05.MmaMXF8F6F4Op(
                self.dtype,
                self.dtype,
                (*self.mma_tile[:2], SCALE_GROUP),
                tcgen05.CtaGroup.ONE,
                tcgen05.OperandSource.SMEM,
                cute.nvgpu.OperandMajorMode.K,
                cute.nvgpu.OperandMajorMode.K,
            )
        )
        k_layout = sm100_utils.make_smem_layout_a(tiled_mma, self.mma_tile, self.dtype, self.k_stages)
        q_layout = sm100_utils.make_smem_layout_b(tiled_mma, self.mma_tile, self.dtype, self.q_stages)
        tma_load = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
        k_sdb = cute.make_tensor(k.iterator, cute.select(k.layout, mode=[1, 2, 0]))
        tma_atom_k, k_tma = cute.nvgpu.make_tiled_tma_atom_A(
            tma_load, k_sdb, cute.select(k_layout, mode=[0, 1, 2]), self.mma_tile, tiled_mma
        )
        tma_atom_q, q_tma = cute.nvgpu.make_tiled_tma_atom_B(
            tma_load,
            self.q_operand(q),
            cute.select(q_layout, mode=[0, 1, 2]),
            self.mma_tile,
            tiled_mma,
        )
        pair_start = self.upcast_offset(pair_start)
        total_pairs = self.upcast_offset(weights.shape[0]) * cute.ceil_div(self.upcast_offset(weights.shape[1]), 2)
        pairs = cutlass.min(self.upcast_offset(scores.shape[0]), total_pairs - pair_start)
        bound = self.work.bind(self.work_space(cutlass.Int32(pairs), cutlass.Int32(scores.shape[2])))
        self.kernel.set_name_prefix(f"{self.get_name()}_w{weights.element_type.__name__.lower()}")
        self.kernel(
            tiled_mma,
            tma_atom_k,
            k_tma,
            tma_atom_q,
            q_tma,
            weights,
            q_scale,
            k_scale,
            scores,
            k_layout,
            q_layout,
            pair_start,
            score_scale,
            bound,
        ).launch(**self.launch_config(bound), stream=stream)


def _compile_mxfp8_scores(
    weights_dtype: torch.dtype,
    heads: int,
    head_dim: int,
    causal: bool,
    compress_ratio: int,
    use_int64_offsets: bool,
    contiguous_q_scales: bool,
    contiguous_k_scales: bool,
) -> Callable[..., None]:
    """Compile MXFP8 storage with logical E8M0 scales for 32-element groups."""
    operation = IndexerMXFP8ScoreKernel.get_or_build(
        heads,
        head_dim,
        causal,
        use_int64_offsets,
        compress_ratio=compress_ratio,
        contiguous_q_scales=contiguous_q_scales,
        contiguous_k_scales=contiguous_k_scales,
        weight_dtype=cute_dtype(weights_dtype).cute_type,
    )
    return _compile_mxfp8_kernel(operation)


@jit_cache
def _compile_mxfp8_kernel(operation: IndexerMXFP8ScoreKernel) -> Callable[..., None]:
    use_int64_offsets = operation.use_int64_offsets
    integer = cutlass.Int64 if use_int64_offsets else cutlass.Int32
    q, k, weights, scores = fake_score_operands(
        cutlass.Float8E4M3FN,
        operation.weight_dtype,
        operation.heads,
        operation.head_dim,
        use_int64_offsets,
        operation.contiguous_weight_heads,
    )
    q_scale = make_fake_strided_tensor(
        cutlass.Float8E8M0FNU,
        (*q.shape[:-1], operation.head_dim // SCALE_GROUP),
        contiguous_dim=-1 if operation.contiguous_q_scales else None,
        stride_divisibility=4 if operation.contiguous_q_scales else 1,
        use_int64_strides=use_int64_offsets,
    )
    k_scale = make_fake_strided_tensor(
        cutlass.Float8E8M0FNU,
        (*k.shape[:-1], operation.head_dim // SCALE_GROUP),
        contiguous_dim=-1 if operation.contiguous_k_scales else None,
        stride_divisibility=4 if operation.contiguous_k_scales else 1,
        use_int64_strides=use_int64_offsets,
    )
    return compile_tvm_ffi(
        operation,
        q,
        k,
        weights,
        q_scale,
        k_scale,
        scores,
        integer(0),
        cutlass.Float32(1.0),
        gpu_arch=get_compile_target().gpu_arch,
    )
