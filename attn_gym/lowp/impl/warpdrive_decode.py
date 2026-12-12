# Copyright (c) 2025-2026 Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Native warpdrive SM100/SM103 SwapAB MXFP8 decode kernel over LowPrecisionKVCache.

Protocol (one CTA per ``(split, h_kv, b)`` work item, ``OneShot`` schedule):
  - QK GEMM: ``S^T = K @ Q^T`` via native ``tcgen05.MmaMXF8F6F4Op`` (E4M3FN x E4M3FN + UE8M0
    block scales along head_dim, tile M=128 keys x N=mma_n query heads x K=D).
  - Softmax: 4 warps (128 threads, 1 per key row) read ``S^T`` from TMEM, update running row
    max/sum, load 1-byte per-token ``v_scale[key]``, fold ``v_scale`` into ``P``, quantize
    ``P_scaled`` per-(tile, q_head) into E4M3FN in SMEM ``sP``, and send ``(alpha, p_scale)``
    to correction.
  - PV GEMM: ``O_tile^T = V^T @ P^T`` via native ``tcgen05.MmaF8F6F4Op`` (E4M3FN x E4M3FN ->
    FP32, MN x MN, zero BF16 upcast of V!).
  - Correction: 4 warps accumulate ``o_acc = o_acc * alpha + o_tile * p_scale``
    in FP32 registers and write normalized ``o_partial`` and ``lse_partial`` at split end.

Roles (12 warps = 384 threads):
  - warps 0-3  softmax     prologue: inline Q quant -> sQ/sQsf; loop: TMEM S -> online softmax + v_scale fold -> sP/sStats
  - warps 4-7  correction  TMEM O_tile + sStats -> FP32 register accum -> GMEM partials
  - warp 8     mma_qk      copy Qsf/Ksf -> TMEM, issue block-scaled QK MMA
  - warp 9     mma_pv      issue native FP8xFP8 PV MMA
  - warp 10    load        TMA loads for K and V (n_tiles/item, K kept 1 tile ahead of V)
  - warp 11    scales      pack k_scale into BlockScaledBasicChunk SMEM and prefetch v_scale into sVsf
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cutlass
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
import torch
from cuda.bindings import driver as cuda
from cutlass import Float8E4M3FN, Float8E8M0FNU, Float32, Int32, Uint16, Uint32, cute
from cutlass._mlir_helpers.arith import bitcast
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
from cutlass.cutlass_dsl import T
from torch import Tensor

from attn_gym.lowp.types import SF_VEC_SIZE, ScaleRule
from attn_gym.sparse.indexer.impl.mxfp8_scale_copy import copy_scales as _copy_scales_s2t
from attn_gym.warpdrive import (
    Consumer,
    Local,
    NamedBarrier,
    OneShot,
    Producer,
    Ring,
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
    role,
    unchecked,
)
from attn_gym.warpdrive.cache import (
    compile_tvm_ffi,
    detect_compile_target,
    jit_cache,
    make_fake_compact_tensor,
)

TILE_M = 128
LOG2_E = math.log2(math.e)
_NEUTRAL_SCALES = 0x7F7F7F7F
_NEG_INF = float("-inf")


@cute.jit
def _scaled_diff_cold_f32(a: Float32, b: Float32, scale: Float32) -> Float32:
    """Slow-path ``(a - b) * scale`` when ``scale == 0`` or ``b >= 1e30`` can overflow ``a - b``."""
    diff = a - b
    res = diff * scale
    if scale == Float32(0.0):
        res = a - a
    else:
        d_abs = Int32(bitcast(Float32(diff).ir_value(), T.i32())) & Int32(0x7FFFFFFF)
        a_abs = Int32(bitcast(Float32(a).ir_value(), T.i32())) & Int32(0x7FFFFFFF)
        b_abs = Int32(bitcast(Float32(b).ir_value(), T.i32())) & Int32(0x7FFFFFFF)
        if d_abs == Int32(0x7F800000) and a_abs < Int32(0x7F800000) and b_abs < Int32(0x7F800000):
            res = a * scale - b * scale
    return res


@cute.jit
def _ue8m0_byte_to_f32(byte_val: Int32) -> Float32:
    """Exact 2^(byte_val - 127) in FP32 for UE8M0 byte in [0, 254]; byte 255 (0xFF) -> NaN."""
    bits = (
        Int32(0x400000)
        if byte_val == Int32(0)
        else (Int32(0x7FC00000) if byte_val == Int32(255) else (byte_val << Int32(23)))
    )
    return Float32(bitcast(Int32(bits).ir_value(), T.f32()))


@cute.jit
def _mxfp8_scale_and_inv(amax: Float32, scale_ceil: Int32) -> tuple[cutlass.Uint8, Float32]:
    """UE8M0 scale byte and exact power-of-two inverse scale matching ``_mx_exponent``."""
    bits = Int32(bitcast(Float32(amax).ir_value(), T.i32())) & Int32(0x7FFFFFFF)
    bump = (
        Int32(1)
        if (scale_ceil != Int32(0) and (bits & Int32(0x7FFFFF)) > Int32(0x600000))
        else Int32(0)
    )
    e_raw = (bits >> Int32(23)) - Int32(135) + bump
    e_clamped = cutlass.min(cutlass.max(e_raw, Int32(-127)), Int32(127))
    is_nonfinite = (bits >> Int32(23)) == Int32(0xFF)
    e_fin = Int32(127) if is_nonfinite else e_clamped
    e = Int32(0) if amax == Float32(0.0) else e_fin
    sf_u8 = cutlass.Uint8(e + Int32(127))
    inv_bits = Int32(0x400000) if e == Int32(127) else ((Int32(127) - e) << Int32(23))
    inv_sc = Float32(bitcast(Int32(inv_bits).ir_value(), T.f32()))
    return sf_u8, inv_sc


@dataclass(frozen=True)
class MXFP8DecodeParams:
    mma_qk: cute.TiledMma
    mma_pv: cute.TiledMma
    tma_k: cute.CopyAtom
    tma_v: cute.CopyAtom
    q_bf16: (
        cute.Tensor
    )  # (b, h_kv, qpk, D) BFloat16 or Float32 (quantized inline in softmax warps)
    mK: cute.Tensor  # TMA: (max_S, D, (h_kv, b))
    mV: cute.Tensor  # TMA: (D, max_S, (h_kv, b))
    k_scale: cute.Tensor  # (b, max_S, h_kv, sf_k) E8M0
    v_scale: cute.Tensor  # (b, max_S, h_kv) Uint8
    seqused_k: cute.Tensor  # (b,) Int32
    o_partial: cute.Tensor  # (b, h_kv, num_splits, qpk, D) Float32
    m_partial: cute.Tensor  # (b, h_kv, num_splits, qpk) Float32 (unscaled split max)
    l_partial: cute.Tensor  # (b, h_kv, num_splits, qpk) Float32 (split normalizer)
    sQ: cute.Tensor
    sK: cute.Tensor
    sV: cute.Tensor
    sP: cute.Tensor
    sQsf: cute.Tensor
    sKsf: cute.Tensor
    sVsf: cute.Tensor  # (TILE_M, vsf_stages) Uint8: prefetched per-token v_scale bytes
    sStats: cute.Tensor  # (2, mma_n, stats_stages) Float32: [0]=alpha, [1]=p_scale
    sFinal: cute.Tensor  # (2, mma_n) Float32: [0]=m_final, [1]=l_final
    sScratch: (
        cute.Tensor
    )  # (4, mma_n) Float32: [0]=sRowMax, [1]=sTileAmax, [0..3]=end-of-split sum
    s_acc_layout: cute.Layout
    o_acc_layout: cute.Layout
    scale_log2: Float32
    softmax_scale: Float32
    num_splits: Int32
    max_s: Int32
    h_kv: Int32
    qpk: Int32
    scale_ceil: Int32


class MXFP8DecodeKernel(WarpSpecialized):
    """Warpdrive SM100/SM103 SwapAB MXFP8 decode kernel for per-token-V-scale KV caches."""

    def __init__(
        self,
        head_dim: int,
        mma_n: int,
        active_n: int | None = None,
        *,
        checked: bool = False,
        q_is_fp32: bool = False,
    ) -> None:
        if head_dim not in (64, 128, 256):
            raise ValueError(
                f"MXFP8DecodeKernel supports head_dim in (64, 128, 256), got {head_dim}"
            )
        if mma_n not in (16, 32):
            raise ValueError(f"MXFP8DecodeKernel supports mma_n in (16, 32), got {mma_n}")
        resolved_active = mma_n if active_n is None else active_n
        if resolved_active not in (8, 16, 32) or resolved_active > mma_n:
            raise ValueError(
                f"active_n must be in (8, 16, 32) and <= mma_n, got {resolved_active}"
            )
        self.head_dim = head_dim
        self.mma_n = mma_n
        self.active_n = resolved_active
        self.d_tile = min(head_dim, 128)
        self.d_tiles = head_dim // self.d_tile
        self.sf_k = head_dim // SF_VEC_SIZE
        self.sf_chunks = math.ceil(self.sf_k / 4)
        self.sf_cols = 4 * self.sf_chunks
        self.qk_tile = (TILE_M, mma_n, head_dim)
        self.pv_tile = (self.d_tile, mma_n, TILE_M)
        self.checked = checked
        self.q_is_fp32 = q_is_fp32
        # Fit 2 CTAs/SM for D<=128 (<=114 KB/CTA on SM100/SM103) while keeping K ahead of V.
        self.k_stages = 3 if head_dim <= 128 else 2
        self.v_stages = 3
        self.s_stages = 3 if head_dim <= 128 else 2
        self.p_stages = 3 if head_dim <= 128 else 2
        self.o_stages = 2
        self.stats_stages = self.p_stages
        self.vsf_stages = self.k_stages + self.s_stages

        self.smem_plan = SmemPlan()
        self.q = Ring(
            1,
            Warps,
            Umma,
            buffer=self.smem_plan.buffer("Q", Float8E4M3FN, align=1024),
        )
        self.k = Ring(
            self.k_stages,
            Tma(TILE_M * head_dim),
            Umma,
            buffer=self.smem_plan.buffer("K", Float8E4M3FN, align=1024),
        )
        self.v = Ring(
            self.v_stages,
            Tma(TILE_M * self.d_tile),
            Umma,
            buffer=self.smem_plan.buffer("V", Float8E4M3FN, align=1024),
        )
        self.qsf = Ring(
            1,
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
        self.vsf = Ring(
            self.vsf_stages,
            Warps,
            Threads,
            buffer=self.smem_plan.buffer("Vsf", cutlass.Uint8, align=16),
        )
        self.s = Ring(self.s_stages, Umma, Threads, release_fence="tmem_load")
        self.p = Ring(
            self.p_stages,
            Threads,
            Umma,
            buffer=self.smem_plan.buffer("P", Float8E4M3FN, align=1024),
        )
        self.o = Ring(self.o_stages, Umma, Threads, release_fence="tmem_load")
        self.stats = Ring(
            self.stats_stages,
            Warps,
            Warps,
            buffer=self.smem_plan.buffer("Stats", Float32, align=16),
        )
        self.final_stats = Ring(
            1,
            Warps,
            Warps,
            buffer=self.smem_plan.buffer("Final", Float32, align=16),
        )
        self.smem_plan.buffer("Scratch", Float32, align=16)
        self.sm_reduce = NamedBarrier(threads=128)

        self.tmem_plan = (
            TmemPlan()
            .region("S", mma_n * self.s_stages)
            .region("O", mma_n * self.d_tiles * self.o_stages)
            .region("Ksf", self.sf_cols, self.s_stages)
            .region("Qsf", self.sf_cols)
        )
        self.work = WorkStream(schedule=OneShot())

    def _split_bounds(self, params: MXFP8DecodeParams, item):
        # Schedule h_kv fastest within each (b, split) so all h_kv heads of the
        # same (b, tile) execute concurrently and share L2 sectors for k_scale/v_scale.
        h_kv, split, b = item
        seqlen = cutlass.min(cutlass.max(params.seqused_k[b], Int32(0)), params.max_s)
        total_tiles = (seqlen + Int32(TILE_M - 1)) // Int32(TILE_M)
        tiles_per_split = (total_tiles + params.num_splits - Int32(1)) // params.num_splits
        start_tile = cutlass.min(split * tiles_per_split, total_tiles)
        end_tile = cutlass.min(start_tile + tiles_per_split, total_tiles)
        n_tiles = end_tile - start_tile
        return split, h_kv, b, seqlen, start_tile, n_tiles

    @cute.jit
    def _softmax_heads(
        self,
        params: MXFP8DecodeParams,
        s_flat,
        m_run,
        l_thr,
        alpha,
        pv_vec,
        v_sc: Float32,
        valid_key,
        lane: Int32,
        cold: cutlass.Constexpr[bool],
    ) -> Float32:
        lane_amax = Float32(0.0)
        for h in cutlass.range_constexpr(self.active_n):
            mn = params.sScratch[0, h]
            m_old = m_run[h]
            m_run[h] = mn
            a_val = Float32(0.0)
            if m_old != Float32(_NEG_INF) and mn != Float32(_NEG_INF):
                if cutlass.const_expr(cold):
                    a_arg = _scaled_diff_cold_f32(m_old, mn, params.scale_log2)
                else:
                    a_arg = (m_old - mn) * params.scale_log2
                a_val = cute.math.exp2(a_arg, fastmath=True)
            alpha[h] = a_val
            p_val = Float32(0.0)
            if mn != Float32(_NEG_INF):
                if valid_key:
                    if cutlass.const_expr(cold):
                        p_arg = _scaled_diff_cold_f32(s_flat[h], mn, params.scale_log2)
                    else:
                        p_arg = (s_flat[h] - mn) * params.scale_log2
                    p_val = cute.math.exp2(p_arg, fastmath=True)
            else:
                # Uniform cold path when all valid keys in the tile are NaN or -inf.
                s_v = s_flat[h]
                if valid_key and ~((s_v <= Float32(0.0)) | (s_v > Float32(0.0))):
                    p_val = Float32(float("nan"))
            l_thr[h] = l_thr[h] * a_val + p_val
            pv_val = p_val * v_sc
            pv_vec[h] = pv_val
            wamax = cute.arch.warp_redux_sync(pv_val, kind="fmax", mask_and_clamp=0xFFFFFFFF)
            if lane == h:
                lane_amax = wamax
        return lane_amax

    # ------------------------------------------------------------------ load

    @role(warps=10)
    @cute.jit
    def load(
        self,
        params: MXFP8DecodeParams,
        *,
        k: Producer,
        v: Producer,
        work: WorkCursor,
    ):
        cpasync.prefetch_descriptor(params.tma_k)
        cpasync.prefetch_descriptor(params.tma_v)
        mma_qk_0 = params.mma_qk.get_slice(0)
        mma_pv_0 = params.mma_pv.get_slice(0)
        gK0 = cute.local_tile(
            params.mK[None, None, 0, 0], self.qk_tile, (None, 0, 0), proj=(1, None, 1)
        )
        tKsK, _ = cpasync.tma_partition(
            params.tma_k,
            0,
            cute.make_layout(1),
            cute.group_modes(params.sK, 0, 3),
            cute.group_modes(mma_qk_0.partition_A(gK0), 0, 3),
        )
        gV0 = cute.local_tile(
            params.mV[None, None, 0, 0], self.pv_tile, (None, 0, None), proj=(1, None, 1)
        )
        tVsV, _ = cpasync.tma_partition(
            params.tma_v,
            0,
            cute.make_layout(1),
            cute.group_modes(params.sV, 0, 3),
            cute.group_modes(mma_pv_0.partition_A(gV0), 0, 3),
        )
        k = k.views(K=StageView(tKsK, axis=1))
        v = v.views(V=StageView(tVsV, axis=1))
        while work.valid:
            _, h_kv, b, _, start_tile, n_tiles = self._split_bounds(params, work.item)
            if n_tiles > 0:
                gK_all = cute.local_tile(
                    params.mK[None, None, h_kv, b], self.qk_tile, (None, 0, 0), proj=(1, None, 1)
                )
                _, tKgK = cpasync.tma_partition(
                    params.tma_k,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(params.sK, 0, 3),
                    cute.group_modes(mma_qk_0.partition_A(gK_all), 0, 3),
                )

                gV_all = cute.local_tile(
                    params.mV[None, None, h_kv, b],
                    self.pv_tile,
                    (None, 0, None),
                    proj=(1, None, 1),
                )
                _, tVgV = cpasync.tma_partition(
                    params.tma_v,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(params.sV, 0, 3),
                    cute.group_modes(mma_pv_0.partition_A(gV_all), 0, 3),
                )

                # Keep K 1 tile ahead of V, and issue V(i) BEFORE waiting for K(i+1)'s
                # slot so mma_pv is never starved when the K ring is full.
                with k.produce() as kh:
                    cute.copy(
                        params.tma_k,
                        tKgK[None, start_tile],
                        kh.view("K"),
                        tma_bar_ptr=kh.barrier,
                    )
                for i in cutlass.range(n_tiles - 1, unroll=1):
                    for dm in cutlass.range_constexpr(self.d_tiles):
                        with v.produce() as vh:
                            cute.copy(
                                params.tma_v,
                                tVgV[None, dm, start_tile + i],
                                vh.view("V"),
                                tma_bar_ptr=vh.barrier,
                            )
                    with k.produce() as kh:
                        cute.copy(
                            params.tma_k,
                            tKgK[None, start_tile + i + Int32(1)],
                            kh.view("K"),
                            tma_bar_ptr=kh.barrier,
                        )
                for dm in cutlass.range_constexpr(self.d_tiles):
                    with v.produce() as vh:
                        cute.copy(
                            params.tma_v,
                            tVgV[None, dm, start_tile + n_tiles - Int32(1)],
                            vh.view("V"),
                            tma_bar_ptr=vh.barrier,
                        )
            work.advance()
        return k, v, work

    # ------------------------------------------------------------------ scales

    @role(warps=11)
    @cute.jit
    def scales(
        self,
        params: MXFP8DecodeParams,
        *,
        ksf: Producer,
        vsf: Producer,
        work: WorkCursor,
        me: Local,
    ):
        lane = me.lane
        while work.valid:
            _, h_kv, b, seqlen, start_tile, n_tiles = self._split_bounds(params, work.item)
            if n_tiles > 0:
                # Pack each tile's 128-key K scales and prefetch its 128-byte V scales into SMEM.
                k_src = cute.recast_tensor(
                    params.k_scale, Uint16 if cutlass.const_expr(self.head_dim == 64) else Uint32
                )
                v_reg = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Uint8)
                k_reg = cute.make_rmem_tensor(cute.make_layout((4, self.sf_chunks)), Uint32)
                for i in cutlass.range(n_tiles, unroll=1):
                    tile_idx = start_tile + i
                    # Issue all GMEM scale loads before waiting on SMEM rings / storing.
                    for rg in cutlass.range_constexpr(4):
                        key = tile_idx * Int32(TILE_M) + Int32(32 * rg) + lane
                        v_b = cutlass.Uint8(127)
                        if key < seqlen:
                            v_b = params.v_scale[b, key, h_kv]
                        v_reg[rg] = v_b
                        for c in cutlass.range_constexpr(self.sf_chunks):
                            val = Uint32(_NEUTRAL_SCALES)
                            if key < seqlen:
                                if cutlass.const_expr(self.head_dim == 64):
                                    val = Uint32(k_src[b, key, h_kv, 0]) | Uint32(0x7F7F0000)
                                else:
                                    val = k_src[b, key, h_kv, c]
                            k_reg[rg, c] = val
                    with ksf.produce() as h, vsf.produce() as vh:
                        base_ptr = h.view("Ksf", write=True, by="threads").iterator
                        native = cute.make_tensor(
                            cute.recast_ptr(base_ptr, dtype=Uint32),
                            (4, 32, self.sf_chunks),
                        )
                        vsf_buf = vh.view("Vsf", write=True, by="threads")
                        for rg in cutlass.range_constexpr(4):
                            vsf_buf[Int32(32 * rg) + lane] = v_reg[rg]
                            for c in cutlass.range_constexpr(self.sf_chunks):
                                native[rg, lane, c] = k_reg[rg, c]
            work.advance()
        return ksf, vsf, work

    # ------------------------------------------------------------------ mma_qk

    @role(warps=8)
    @cute.jit
    def mma_qk(
        self,
        params: MXFP8DecodeParams,
        *,
        q: Consumer,
        k: Consumer,
        qsf: Consumer,
        ksf: Consumer,
        s: Producer,
        work: WorkCursor,
        tmem: Tmem,
    ):
        tiled_mma = params.mma_qk
        tS = cute.make_tensor(tmem.ptr("S"), params.s_acc_layout)
        frag_k = tiled_mma.make_fragment_A(params.sK)
        k_blocks = cute.size(frag_k, mode=[2])
        k = k.views(K=StageView(frag_k, axis=3))
        q = q.views(Q=StageView(tiled_mma.make_fragment_B(params.sQ), axis=3))
        k_sf_layout = blockscaled_utils.make_tmem_layout_sfa(
            tiled_mma, self.qk_tile, SF_VEC_SIZE, params.sKsf[(None, None, None, 0)].layout
        )
        q_sf_layout = blockscaled_utils.make_tmem_layout_sfb(
            tiled_mma, self.qk_tile, SF_VEC_SIZE, params.sQsf[(None, None, None, 0)].layout
        )
        tQsf = cute.make_tensor(cute.recast_ptr(tmem.ptr("Qsf"), dtype=Float8E8M0FNU), q_sf_layout)
        ksf_base = tmem.ptr("Ksf")
        while work.valid:
            _, _, _, _, _, n_tiles = self._split_bounds(params, work.item)
            if n_tiles > 0:
                q_full = q.wait()
                with (
                    qsf.consume() as sh,
                    unchecked(
                        "copy-drain",
                        reason="A nonempty split publishes Qsf with its first S commit; softmax waits before teardown.",
                    ),
                ):
                    _copy_scales_s2t(sh.view("Qsf", read=True, by="umma"), tQsf)
                for _ in cutlass.range(n_tiles, unroll=1):
                    s_empty = s.acquire()
                    k_full = k.wait()
                    tKsf = cute.make_tensor(
                        cute.recast_ptr(
                            ksf_base + s_empty.index * self.sf_cols, dtype=Float8E8M0FNU
                        ),
                        k_sf_layout,
                    )
                    with (
                        ksf.consume() as kh_sf,
                        unchecked(
                            "copy-drain",
                            reason="Ksf copy completes before the same slot S commit; softmax drains S before release.",
                        ),
                    ):
                        _copy_scales_s2t(kh_sf.view("Ksf", read=True, by="umma"), tKsf)
                    tmem.access("S", write=True, by="umma")
                    dest = tS[(None, None, None, s_empty.index)]
                    for d in cutlass.range_constexpr(k_blocks):
                        issue = tiled_mma.with_()
                        issue.set(tcgen05.Field.ACCUMULATE, d != 0)
                        issue.set(tcgen05.Field.SFA, tKsf[(None, None, d)].iterator)
                        issue.set(tcgen05.Field.SFB, tQsf[(None, None, d)].iterator)
                        cute.gemm(
                            issue,
                            dest,
                            k_full.view("K", None, None, d, read=True, by="umma"),
                            q_full.view("Q", None, None, d, read=True, by="umma"),
                            dest,
                        )
                    s_empty.commit()
                    k_full.release()
                q_full.release()
            work.advance()
        return q, k, qsf, ksf, s, work

    # ------------------------------------------------------------------ mma_pv

    @role(warps=9)
    @cute.jit
    def mma_pv(
        self,
        params: MXFP8DecodeParams,
        *,
        v: Consumer,
        p: Consumer,
        o: Producer,
        work: WorkCursor,
        tmem: Tmem,
        me: Local,
    ):
        lane = me.lane
        tiled_mma = params.mma_pv
        tO = cute.make_tensor(tmem.ptr("O"), params.o_acc_layout)
        frag_v = tiled_mma.make_fragment_A(params.sV)
        k_blocks = cute.size(frag_v, mode=[2])
        sV_view_layout = cute.make_layout((self.d_tile, TILE_M), stride=(1, self.d_tile))
        v = v.views(V=StageView(frag_v, axis=3))
        p = p.views(P=StageView(tiled_mma.make_fragment_B(params.sP), axis=3))
        while work.valid:
            _, _, _, seqlen, start_tile, n_tiles = self._split_bounds(params, work.item)
            if n_tiles > 0:
                for i in cutlass.range(n_tiles, unroll=1):
                    valid_keys = seqlen - (start_tile + i) * Int32(TILE_M)
                    p_full = p.wait()
                    o_empty = o.acquire()
                    tmem.access("O", write=True, by="umma")
                    for dm in cutlass.range_constexpr(self.d_tiles):
                        v_full = v.wait()
                        if valid_keys < Int32(TILE_M):
                            # Mask out-of-range V keys in the ragged tail so 0 * NaN
                            # in unused cache slots cannot poison PV MMA accumulators.
                            sV_stage = cute.composition(
                                params.sV[(None, None, None, v_full.index)],
                                sV_view_layout,
                            )
                            for k_i in cutlass.range(valid_keys, TILE_M, unroll=1):
                                for d_c in cutlass.range_constexpr(self.d_tile // 32):
                                    sV_stage[Int32(d_c * 32) + lane, k_i] = Float8E4M3FN(0.0)
                            cute.arch.fence_proxy("async.shared", space="cta")
                            cute.arch.sync_warp()
                        dest = tO[(None, None, None, dm, o_empty.index)]
                        for kb in cutlass.range_constexpr(k_blocks):
                            issue = tiled_mma.with_()
                            issue.set(tcgen05.Field.ACCUMULATE, kb != 0)
                            cute.gemm(
                                issue,
                                dest,
                                v_full.view("V", None, None, kb, read=True, by="umma"),
                                p_full.view("P", None, None, kb, read=True, by="umma"),
                                dest,
                            )
                        v_full.release()
                    o_empty.commit()
                    p_full.release()
            work.advance()
        return v, p, o, work

    # ------------------------------------------------------------------ softmax

    @role(warps=range(4))
    @cute.jit
    def softmax(
        self,
        params: MXFP8DecodeParams,
        *,
        q: Producer,
        qsf: Producer,
        s: Consumer,
        vsf: Consumer,
        p: Producer,
        stats: Producer,
        final_stats: Producer,
        work: WorkCursor,
        tmem: Tmem,
        me: Local,
    ):
        tidx = me.tid  # 0..127: 1 thread per key row in the 128-key tile
        warp = me.warp  # 0..3
        lane = me.lane  # 0..31
        n = self.mma_n
        an = self.active_n
        tS = cute.make_tensor(tmem.ptr("S"), params.s_acc_layout)
        tS_0 = tS[(None, None), 0, 0, 0]
        rep_s = tcgen05.Repetition(n)
        t2r_s = tcgen05.make_tmem_copy(
            cute.make_copy_atom(tcgen05.Ld32x32bOp(rep_s, tcgen05.Pack.NONE), Float32),
            tS_0,
        )
        thr_t2r_s = t2r_s.get_slice(tidx)
        rS_layout = thr_t2r_s.partition_D(tS_0).layout
        sP_view_layout = cute.make_layout((TILE_M, n), stride=(n, 1))

        while work.valid:
            _, h_kv, b, seqlen, start_tile, n_tiles = self._split_bounds(params, work.item)
            if n_tiles > 0:
                # Quantize Q across all 4 softmax warps in parallel at t=0 while load/scales
                # prefetch K(0), V(0), Ksf(0), Vsf(0). Each warp handles active_n // 4 heads.
                with q.produce() as qh, qsf.produce() as qsfh:
                    sQ_buf = qh.view("Q", write=True, by="threads")
                    qsf_base = qsfh.view("Qsf", write=True, by="threads").iterator
                    native_q = cute.make_tensor(
                        cute.recast_ptr(qsf_base, dtype=Uint32),
                        (4, 32, self.sf_chunks),
                    )
                    for c in cutlass.range_constexpr(self.sf_chunks):
                        native_q[warp, lane, c] = Uint32(_NEUTRAL_SCALES)
                    self.sm_reduce.sync()
                    for head in cutlass.range(self.active_n + warp, self.mma_n, 4, unroll=1):
                        for c in cutlass.range_constexpr(self.sf_chunks):
                            for sub in cutlass.range_constexpr(4):
                                if cutlass.const_expr(c * 4 + sub < self.sf_k):
                                    if cutlass.const_expr(self.head_dim == 256):
                                        sQ_buf[(head, lane), 0, (sub, c)] = Float8E4M3FN(0.0)
                                    else:
                                        sQ_buf[(head, lane), 0, sub] = Float8E4M3FN(0.0)
                    q_blk = cute.make_rmem_tensor(cute.make_layout((self.sf_k,)), Float32)
                    for h_i in cutlass.range_constexpr(self.active_n // 4):
                        head = warp + Int32(h_i * 4)
                        valid_h = head < params.qpk
                        for g in cutlass.range_constexpr(self.sf_k):
                            x = Float32(0.0)
                            if valid_h:
                                x = Float32(params.q_bf16[b, h_kv, head, g * SF_VEC_SIZE + lane])
                            q_blk[g] = x
                        for c in cutlass.range_constexpr(self.sf_chunks):
                            packed_sf = Uint32(_NEUTRAL_SCALES)
                            for sub in cutlass.range_constexpr(4):
                                g = c * 4 + sub
                                if cutlass.const_expr(g < self.sf_k):
                                    x = q_blk[g]
                                    ax = x if x >= Float32(0.0) else -x
                                    amax = cute.arch.warp_redux_sync(
                                        ax, kind="fmax", mask_and_clamp=0xFFFFFFFF
                                    )
                                    sf_u8, inv_sc = _mxfp8_scale_and_inv(amax, params.scale_ceil)
                                    raw_sc = x * inv_sc
                                    is_nan_x = ~((x <= Float32(0.0)) | (x > Float32(0.0)))
                                    x_sc = (
                                        raw_sc
                                        if is_nan_x
                                        else cutlass.min(
                                            cutlass.max(raw_sc, Float32(-448.0)), Float32(448.0)
                                        )
                                    )
                                    q8_v = Float8E4M3FN(x_sc) if valid_h else Float8E4M3FN(0.0)
                                    if cutlass.const_expr(self.head_dim == 256):
                                        sQ_buf[(head, lane), 0, (sub, c)] = q8_v
                                    else:
                                        sQ_buf[(head, lane), 0, sub] = q8_v
                                    if valid_h:
                                        shift = Uint32(sub * 8)
                                        mask = ~(Uint32(0xFF) << shift)
                                        packed_sf = (packed_sf & mask) | (Uint32(sf_u8) << shift)
                            if lane == 0 and valid_h:
                                native_q[0, head, c] = packed_sf

                # sScratch[0, h] = persistent running max (unscaled);
                # sScratch[1 + (i & 1), h] = double-buffered tile amax (ping-ponged by
                # tile parity so warp 0's reset for tile i+1 never races with warps 1..3
                # reading tile i's amax).
                m_run = cute.make_rmem_tensor(cute.make_layout((an,)), Float32)
                l_thr = cute.make_rmem_tensor(cute.make_layout((an,)), Float32)
                m_run.fill(Float32(_NEG_INF))
                l_thr.fill(Float32(0.0))
                if tidx < an:
                    params.sScratch[0, tidx] = Float32(_NEG_INF)
                self.sm_reduce.sync()

                s_rowmax_ptr = params.sScratch.iterator

                for i in cutlass.range(n_tiles, unroll=1):
                    amax_row = Int32(1) + (i & Int32(1))
                    s_amax_ptr = params.sScratch.iterator + amax_row * Int32(n)
                    key_idx = (start_tile + i) * Int32(TILE_M) + tidx
                    valid_key = key_idx < seqlen
                    rS = cute.make_rmem_tensor(rS_layout, Float32)
                    with s.consume() as sh:
                        tmem.access("S", read=True, by="threads")
                        cute.copy(
                            t2r_s, thr_t2r_s.partition_S(tS[(None, None), 0, 0, sh.index]), rS
                        )
                    with vsf.consume() as vh:
                        vsf_buf = vh.view("Vsf", read=True, by="threads")
                        v_byte = Int32(vsf_buf[tidx])
                    v_sc = _ue8m0_byte_to_f32(v_byte) if valid_key else Float32(0.0)
                    s_flat = cute.make_tensor(rS.iterator, cute.make_layout((n,)))
                    for h in cutlass.range_constexpr(an):
                        if not valid_key:
                            s_flat[h] = Float32(_NEG_INF)

                    # 1. Tile max per active head via warp redux + CTA-scope SMEM atomic_fmax.
                    lane_max = Float32(_NEG_INF)
                    for h in cutlass.range_constexpr(an):
                        wmax = cute.arch.warp_redux_sync(
                            s_flat[h], kind="fmax", mask_and_clamp=0xFFFFFFFF
                        )
                        if lane == h:
                            lane_max = wmax
                    if lane < an:
                        cute.arch.atomic_fmax(
                            s_rowmax_ptr + lane, lane_max, sem="relaxed", scope="cta"
                        )
                    if tidx < an:
                        params.sScratch[amax_row, tidx] = Float32(0.0)
                    self.sm_reduce.sync()

                    # 2. P = exp2((S - m_new) * scale_log2); local l_thr + atomic tile amax.
                    # Single CTA-uniform guard outside the unrolled head loop: for any finite
                    # a <= mn, binary32 a - mn can only overflow when mn >= 2^103 (> 1e30).
                    max_mn = params.sScratch[0, 0]
                    for h in cutlass.range_constexpr(1, an):
                        max_mn = cutlass.max(max_mn, params.sScratch[0, h])
                    tile_cold = (params.scale_log2 == Float32(0.0)) | (max_mn >= Float32(1.0e30))
                    alpha = cute.make_rmem_tensor(cute.make_layout((an,)), Float32)
                    pv_vec = cute.make_rmem_tensor(cute.make_layout((an,)), Float32)
                    lane_amax = Float32(0.0)
                    if not tile_cold:
                        lane_amax = self._softmax_heads(
                            params,
                            s_flat,
                            m_run,
                            l_thr,
                            alpha,
                            pv_vec,
                            v_sc,
                            valid_key,
                            lane,
                            False,
                        )
                    else:
                        lane_amax = self._softmax_heads(
                            params,
                            s_flat,
                            m_run,
                            l_thr,
                            alpha,
                            pv_vec,
                            v_sc,
                            valid_key,
                            lane,
                            True,
                        )
                    if lane < an:
                        cute.arch.atomic_fmax(
                            s_amax_ptr + lane, lane_amax, sem="relaxed", scope="cta"
                        )
                    self.sm_reduce.sync()

                    p_scale = cute.make_rmem_tensor(cute.make_layout((an,)), Float32)
                    p8_flat = cute.make_rmem_tensor(cute.make_layout((n,)), Float8E4M3FN)
                    for h in cutlass.range_constexpr(an):
                        tamax = params.sScratch[amax_row, h]
                        sf_p, inv_ps = _mxfp8_scale_and_inv(tamax, Int32(1))
                        has_mass = tamax > Float32(0.0)
                        ps = _ue8m0_byte_to_f32(Int32(sf_p)) if has_mass else Float32(0.0)
                        p_scale[h] = ps
                        pv_sc = (
                            cutlass.min(pv_vec[h] * inv_ps, Float32(448.0))
                            if has_mass
                            else Float32(0.0)
                        )
                        p8_flat[h] = Float8E4M3FN(pv_sc)
                    if v_byte == Int32(255) and valid_key:
                        for h in cutlass.range_constexpr(an):
                            p8_flat[h] = Float8E4M3FN(float("nan"))
                    for h in cutlass.range_constexpr(an, n):
                        p8_flat[h] = Float8E4M3FN(0.0)

                    # 3. Store quantized P into SMEM ring and publish (alpha, p_scale) to correction.
                    with p.produce() as ph:
                        sP_view = cute.composition(
                            ph.view("P", write=True, by="threads"), sP_view_layout
                        )
                        cute.autovec_copy(p8_flat, sP_view[tidx, None])
                    with stats.produce() as sth:
                        s_buf = sth.view("Stats", write=True, by="threads")
                        if tidx == 0:
                            for h in cutlass.range_constexpr(an):
                                s_buf[0, h] = alpha[h]
                                s_buf[1, h] = p_scale[h]

                # Reduce per-thread l_thr once at split end and send final (m_run, l_run).
                self.sm_reduce.sync()
                for h in cutlass.range_constexpr(an):
                    wsum = l_thr[h]
                    for off in cutlass.range_constexpr(5):
                        wsum = wsum + cute.arch.shuffle_sync_bfly(wsum, offset=1 << off)
                    if lane == 0:
                        params.sScratch[warp, h] = wsum
                self.sm_reduce.sync()
                with final_stats.produce() as fh:
                    f_buf = fh.view("Final", write=True, by="threads")
                    if tidx == 0:
                        for h in cutlass.range_constexpr(an):
                            l_tot = (
                                params.sScratch[0, h]
                                + params.sScratch[1, h]
                                + params.sScratch[2, h]
                                + params.sScratch[3, h]
                            )
                            f_buf[0, h] = m_run[h]
                            f_buf[1, h] = l_tot
            work.advance()
        return q, qsf, s, vsf, p, stats, final_stats, work

    # ------------------------------------------------------------------ correction

    @role(warps=range(4, 8))
    @cute.jit
    def correction(
        self,
        params: MXFP8DecodeParams,
        *,
        o: Consumer,
        stats: Consumer,
        final_stats: Consumer,
        work: WorkCursor,
        tmem: Tmem,
        me: Local,
    ):
        tidx = me.tid  # 0..127
        n = self.mma_n
        tO = cute.make_tensor(tmem.ptr("O"), params.o_acc_layout)
        tO_0 = tO[(None, None), 0, 0, 0, 0]
        if cutlass.const_expr(self.d_tile == 64):
            ld_atom = cute.make_copy_atom(
                tcgen05.Ld16x64bOp(tcgen05.Repetition(n // 2), tcgen05.Pack.NONE), Float32
            )
            vals_per_thr = n // 2
        else:
            ld_atom = cute.make_copy_atom(
                tcgen05.Ld32x32bOp(tcgen05.Repetition(n), tcgen05.Pack.NONE), Float32
            )
            vals_per_thr = n
        t2r_o = tcgen05.make_tmem_copy(ld_atom, tO_0)
        thr_t2r_o = t2r_o.get_slice(tidx)
        rO_layout = thr_t2r_o.partition_D(tO_0).layout
        cO = thr_t2r_o.partition_D(cute.make_identity_tensor((self.d_tile, n)))

        while work.valid:
            split, h_kv, b, _, _, n_tiles = self._split_bounds(params, work.item)
            if n_tiles > 0:
                o_acc = cute.make_rmem_tensor(
                    cute.make_layout((self.d_tiles, vals_per_thr)), Float32
                )
                o_acc.fill(Float32(0.0))
                for _ in cutlass.range(n_tiles, unroll=1):
                    alpha = cute.make_rmem_tensor(cute.make_layout((self.active_n,)), Float32)
                    p_scale = cute.make_rmem_tensor(cute.make_layout((self.active_n,)), Float32)
                    with stats.consume() as sth:
                        s_buf = sth.view("Stats", read=True, by="threads")
                        for h in cutlass.range_constexpr(self.active_n):
                            alpha[h] = s_buf[0, h]
                            p_scale[h] = s_buf[1, h]
                    with o.consume() as oh:
                        tmem.access("O", read=True, by="threads")
                        for dm in cutlass.range_constexpr(self.d_tiles):
                            rO = cute.make_rmem_tensor(rO_layout, Float32)
                            cute.copy(
                                t2r_o,
                                thr_t2r_o.partition_S(tO[(None, None), 0, 0, dm, oh.index]),
                                rO,
                            )
                            o_flat = cute.make_tensor(
                                rO.iterator, cute.make_layout((vals_per_thr,))
                            )
                            for j in cutlass.range_constexpr(vals_per_thr):
                                h_idx = cO[j][1]
                                if h_idx < self.active_n:
                                    o_acc[dm, j] = (
                                        o_acc[dm, j] * alpha[h_idx] + o_flat[j] * p_scale[h_idx]
                                    )

                m_fin = cute.make_rmem_tensor(cute.make_layout((self.active_n,)), Float32)
                l_fin = cute.make_rmem_tensor(cute.make_layout((self.active_n,)), Float32)
                with final_stats.consume() as fh:
                    f_buf = fh.view("Final", read=True, by="threads")
                    for h in cutlass.range_constexpr(self.active_n):
                        m_fin[h] = f_buf[0, h]
                        l_fin[h] = f_buf[1, h]

                for dm in cutlass.range_constexpr(self.d_tiles):
                    for j in cutlass.range_constexpr(vals_per_thr):
                        d_idx = Int32(dm * self.d_tile) + cO[j][0]
                        h_idx = cO[j][1]
                        if h_idx < params.qpk:
                            l_val = l_fin[h_idx]
                            m_val = m_fin[h_idx]
                            is_nan = ~((l_val <= Float32(0.0)) | (l_val > Float32(0.0))) or ~(
                                (m_val <= Float32(0.0)) | (m_val > Float32(0.0))
                            )
                            if is_nan:
                                params.o_partial[b, h_kv, split, h_idx, d_idx] = Float32(
                                    float("nan")
                                )
                            else:
                                inv_l = (
                                    Float32(1.0) / l_val if l_val > Float32(0.0) else Float32(0.0)
                                )
                                params.o_partial[b, h_kv, split, h_idx, d_idx] = (
                                    o_acc[dm, j] * inv_l
                                )
                if tidx < params.qpk:
                    l_val = l_fin[tidx]
                    m_val = m_fin[tidx]
                    is_nan = ~((l_val <= Float32(0.0)) | (l_val > Float32(0.0))) or ~(
                        (m_val <= Float32(0.0)) | (m_val > Float32(0.0))
                    )
                    m_out = Float32(float("-inf"))
                    l_out = Float32(0.0)
                    if is_nan:
                        m_out = Float32(float("nan"))
                        l_out = Float32(float("nan"))
                    elif l_val > Float32(0.0) and m_val != Float32(_NEG_INF):
                        m_out = m_val
                        l_out = l_val
                    params.m_partial[b, h_kv, split, tidx] = m_out
                    params.l_partial[b, h_kv, split, tidx] = l_out
            else:
                for dm in cutlass.range_constexpr(self.d_tiles):
                    for j in cutlass.range_constexpr(vals_per_thr):
                        d_idx = Int32(dm * self.d_tile) + cO[j][0]
                        h_idx = cO[j][1]
                        if h_idx < params.qpk:
                            params.o_partial[b, h_kv, split, h_idx, d_idx] = Float32(0.0)
                if tidx < params.qpk:
                    params.m_partial[b, h_kv, split, tidx] = Float32(float("-inf"))
                    params.l_partial[b, h_kv, split, tidx] = Float32(0.0)
            work.advance()
        return o, stats, final_stats, work

    # ------------------------------------------------------------------ kernel & host

    @cute.kernel
    def kernel(
        self,
        mma_qk: cute.TiledMma,
        mma_pv: cute.TiledMma,
        tma_k: cute.CopyAtom,
        mK: cute.Tensor,
        tma_v: cute.CopyAtom,
        mV: cute.Tensor,
        q_layout: cute.ComposedLayout,
        k_layout: cute.ComposedLayout,
        v_layout: cute.ComposedLayout,
        p_layout: cute.ComposedLayout,
        q_bf16: cute.Tensor,
        k_scale: cute.Tensor,
        v_scale: cute.Tensor,
        seqused_k: cute.Tensor,
        o_partial: cute.Tensor,
        m_partial: cute.Tensor,
        l_partial: cute.Tensor,
        scale_log2: Float32,
        softmax_scale: Float32,
        num_splits: Int32,
        max_s: Int32,
        h_kv: Int32,
        qpk: Int32,
        scale_ceil: Int32,
        bound,
    ):
        self.begin_roles(
            work=bound,
            layouts={
                "Q": q_layout,
                "K": k_layout,
                "V": v_layout,
                "P": p_layout,
                "Qsf": blockscaled_utils.make_smem_layout_sfb(
                    mma_qk, self.qk_tile, SF_VEC_SIZE, 1
                ),
                "Ksf": blockscaled_utils.make_smem_layout_sfa(
                    mma_qk, self.qk_tile, SF_VEC_SIZE, self.k_stages
                ),
                "Vsf": cute.make_layout((TILE_M, self.vsf_stages)),
                "Stats": cute.make_layout((2, self.mma_n, self.stats_stages)),
                "Final": cute.make_layout((2, self.mma_n, 1)),
                "Scratch": cute.make_layout((4, self.mma_n), stride=(self.mma_n, 1)),
            },
        )
        s_shape = mma_qk.partition_shape_C(self.qk_tile[:2])
        o_shape = mma_pv.partition_shape_C(self.pv_tile[:2])
        params = MXFP8DecodeParams(
            mma_qk=mma_qk,
            mma_pv=mma_pv,
            tma_k=tma_k,
            tma_v=tma_v,
            q_bf16=q_bf16,
            mK=mK,
            mV=mV,
            k_scale=k_scale,
            v_scale=v_scale,
            seqused_k=seqused_k,
            o_partial=o_partial,
            m_partial=m_partial,
            l_partial=l_partial,
            sQ=self.buffer("Q"),
            sK=self.buffer("K"),
            sV=self.buffer("V"),
            sP=self.buffer("P"),
            sQsf=self.buffer("Qsf"),
            sKsf=self.buffer("Ksf"),
            sVsf=self.buffer("Vsf"),
            sStats=self.buffer("Stats"),
            sFinal=self.buffer("Final"),
            sScratch=self.buffer("Scratch"),
            s_acc_layout=mma_qk.make_fragment_C(cute.append(s_shape, self.s_stages)).layout,
            o_acc_layout=mma_pv.make_fragment_C(
                cute.append(cute.append(o_shape, self.d_tiles), self.o_stages)
            ).layout,
            scale_log2=scale_log2,
            softmax_scale=softmax_scale,
            num_splits=num_splits,
            max_s=max_s,
            h_kv=h_kv,
            qpk=qpk,
            scale_ceil=scale_ceil,
        )
        self.run_roles(params)

    @cute.jit
    def __call__(
        self,
        q_bf16: cute.Tensor,  # (b, h_kv, qpk, D) BFloat16
        k_data: cute.Tensor,  # (b, max_S, h_kv, D) E4M3
        v_data: cute.Tensor,  # (b, max_S, h_kv, D) E4M3
        k_scale: cute.Tensor,  # (b, max_S, h_kv, sf_k) E8M0
        v_scale: cute.Tensor,  # (b, max_S, h_kv) Uint8
        seqused_k: cute.Tensor,  # (b,) Int32
        o_partial: cute.Tensor,  # (b, h_kv, max_splits, qpk, D) Float32
        m_partial: cute.Tensor,  # (b, h_kv, max_splits, qpk) Float32
        l_partial: cute.Tensor,  # (b, h_kv, max_splits, qpk) Float32
        softmax_scale: Float32,
        num_splits: Int32,
        scale_ceil: Int32,
        stream: cuda.CUstream,
    ):
        mma_qk = cute.make_tiled_mma(
            tcgen05.MmaMXF8F6F4Op(
                Float8E4M3FN,
                Float8E4M3FN,
                (TILE_M, self.mma_n, SF_VEC_SIZE),
                tcgen05.CtaGroup.ONE,
                tcgen05.OperandSource.SMEM,
                OperandMajorMode.K,
                OperandMajorMode.K,
            )
        )
        mma_pv = cute.make_tiled_mma(
            tcgen05.MmaF8F6F4Op(
                Float8E4M3FN,
                Float8E4M3FN,
                Float32,
                (self.d_tile, self.mma_n, SF_VEC_SIZE),
                tcgen05.CtaGroup.ONE,
                tcgen05.OperandSource.SMEM,
                OperandMajorMode.MN,
                OperandMajorMode.MN,
            )
        )
        q_layout = sm100_utils.make_smem_layout_b(mma_qk, self.qk_tile, Float8E4M3FN, 1)
        k_layout = sm100_utils.make_smem_layout_a(
            mma_qk, self.qk_tile, Float8E4M3FN, self.k_stages
        )
        v_layout = sm100_utils.make_smem_layout_a(
            mma_pv, self.pv_tile, Float8E4M3FN, self.v_stages
        )
        p_layout = sm100_utils.make_smem_layout_b(
            mma_pv, self.pv_tile, Float8E4M3FN, self.p_stages
        )

        tma_load = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
        # View k_data (b, max_S, h_kv, D) -> (max_S, D, h_kv, b)
        k_tma_src = cute.make_tensor(
            k_data.iterator, cute.select(k_data.layout, mode=[1, 3, 2, 0])
        )
        tma_k, mK = cute.nvgpu.make_tiled_tma_atom_A(
            tma_load,
            k_tma_src,
            cute.select(k_layout, mode=[0, 1, 2]),
            self.qk_tile,
            mma_qk,
            1,
        )
        # View v_data (b, max_S, h_kv, D) -> V^T: (D, max_S, h_kv, b)
        v_tma_src = cute.make_tensor(
            v_data.iterator, cute.select(v_data.layout, mode=[3, 1, 2, 0])
        )
        tma_v, mV = cute.nvgpu.make_tiled_tma_atom_A(
            tma_load,
            v_tma_src,
            cute.select(v_layout, mode=[0, 1, 2]),
            self.pv_tile,
            mma_pv,
            1,
        )

        b = q_bf16.shape[0]
        h_kv = q_bf16.shape[1]
        qpk = q_bf16.shape[2]
        max_s = k_data.shape[1]
        bound = self.work.bind((h_kv, num_splits, b))
        self.kernel(
            mma_qk,
            mma_pv,
            tma_k,
            mK,
            tma_v,
            mV,
            q_layout,
            k_layout,
            v_layout,
            p_layout,
            q_bf16,
            k_scale,
            v_scale,
            seqused_k,
            o_partial,
            m_partial,
            l_partial,
            softmax_scale * Float32(LOG2_E),
            softmax_scale,
            num_splits,
            Int32(max_s),
            Int32(h_kv),
            Int32(qpk),
            scale_ceil,
            bound,
        ).launch(
            **self.launch_config(bound, min_blocks_per_mp=2 if self.head_dim <= 128 else 1),
            stream=stream,
        )


@jit_cache
def _compile_mxfp8_decode(op: MXFP8DecodeKernel, gpu_arch: str | None = None):
    sf_k = op.head_dim // SF_VEC_SIZE
    sym_b = cute.sym_int()
    sym_hkv = cute.sym_int()
    sym_qpk = cute.sym_int()
    sym_s = cute.sym_int()
    sym_splits = cute.sym_int()
    q_bf16 = make_fake_compact_tensor(
        Float32 if op.q_is_fp32 else cutlass.BFloat16,
        (sym_b, sym_hkv, sym_qpk, op.head_dim),
        stride_order=(3, 2, 1, 0),
        assumed_align=4 if op.q_is_fp32 else 2,
    )
    k_data = make_fake_compact_tensor(
        Float8E4M3FN,
        (sym_b, sym_s, sym_hkv, op.head_dim),
        stride_order=(3, 2, 1, 0),
        assumed_align=16,
    )
    v_data = make_fake_compact_tensor(
        Float8E4M3FN,
        (sym_b, sym_s, sym_hkv, op.head_dim),
        stride_order=(3, 2, 1, 0),
        assumed_align=16,
    )
    k_scale = make_fake_compact_tensor(
        Float8E8M0FNU, (sym_b, sym_s, sym_hkv, sf_k), stride_order=(3, 2, 1, 0), assumed_align=4
    )
    v_scale = make_fake_compact_tensor(
        cutlass.Uint8, (sym_b, sym_s, sym_hkv), stride_order=(2, 1, 0), assumed_align=4
    )
    seqused_k = make_fake_compact_tensor(Int32, (sym_b,), stride_order=(0,), assumed_align=4)
    o_partial = make_fake_compact_tensor(
        Float32,
        (sym_b, sym_hkv, sym_splits, sym_qpk, op.head_dim),
        stride_order=(4, 3, 2, 1, 0),
        assumed_align=16,
    )
    m_partial = make_fake_compact_tensor(
        Float32, (sym_b, sym_hkv, sym_splits, sym_qpk), stride_order=(3, 2, 1, 0), assumed_align=4
    )
    l_partial = make_fake_compact_tensor(
        Float32, (sym_b, sym_hkv, sym_splits, sym_qpk), stride_order=(3, 2, 1, 0), assumed_align=4
    )
    return compile_tvm_ffi(
        op,
        q_bf16,
        k_data,
        v_data,
        k_scale,
        v_scale,
        seqused_k,
        o_partial,
        m_partial,
        l_partial,
        Float32(1.0),
        Int32(1),
        Int32(1),
        name=f"mxfp8_decode_d{op.head_dim}_n{op.mma_n}_a{op.active_n}_{int(op.checked)}_{int(op.q_is_fp32)}",
        gpu_arch=gpu_arch,
    )


def _pick_num_splits(
    b: int, h_kv: int, max_s: int, head_dim: int, device: torch.device, requested: int
) -> int:
    if requested > 0:
        return requested
    max_tiles = max(1, math.ceil(max_s / TILE_M))
    if max_tiles <= 2:
        return 1
    # Fill 1 full GPU wave (<= ctas_per_sm * num_sms) without spilling a wave tail.
    num_sms = torch.cuda.get_device_properties(device).multi_processor_count
    ctas_per_sm = 2 if head_dim <= 128 else 1
    target_ctas = ctas_per_sm * num_sms
    splits = max(1, min(max_tiles, target_ctas // max(1, b * h_kv)))
    return min(splits, 32)


def run_warpdrive_mxfp8_decode(
    q_in: Tensor,
    k_data: Tensor,
    v_data: Tensor,
    k_scale: Tensor,
    v_scale: Tensor,
    seqused_k: Tensor,
    *,
    softmax_scale: float,
    num_splits: int = 0,
    scale_rule: ScaleRule = "ceil",
    checked: bool = False,
) -> tuple[Tensor, Tensor, Tensor, int, MXFP8DecodeKernel]:
    """Compile/launch MXFP8DecodeKernel on q_in.device, returning partials and kernel handle."""
    b, h_kv, qpk, d = q_in.shape
    max_s = k_data.shape[1]
    mma_n = 16 if qpk <= 16 else 32
    active_n = 8 if qpk <= 8 else mma_n
    q_is_fp32 = q_in.dtype == torch.float32
    splits = _pick_num_splits(b, h_kv, max_s, d, q_in.device, num_splits)
    o_partial = torch.empty((b, h_kv, splits, qpk, d), dtype=torch.float32, device=q_in.device)
    m_partial = torch.empty((b, h_kv, splits, qpk), dtype=torch.float32, device=q_in.device)
    l_partial = torch.empty((b, h_kv, splits, qpk), dtype=torch.float32, device=q_in.device)
    with torch.cuda.device(q_in.device):
        target = detect_compile_target(q_in.device.index)
        op = MXFP8DecodeKernel.get_or_build(
            d, mma_n, active_n, checked=checked, q_is_fp32=q_is_fp32
        )
        compiled = _compile_mxfp8_decode(op, target.gpu_arch)
        compiled(
            q_in,
            k_data,
            v_data,
            k_scale,
            v_scale.view(torch.uint8),
            seqused_k,
            o_partial,
            m_partial,
            l_partial,
            float(softmax_scale),
            int(splits),
            1 if scale_rule == "ceil" else 0,
        )
    return o_partial, m_partial, l_partial, splits, op


@torch.library.custom_op("attn_gym::lowp_warpdrive_mxfp8_decode", mutates_args=())
def _warpdrive_mxfp8_decode_op(
    q_in: Tensor,
    k_data: Tensor,
    v_data: Tensor,
    k_scale: Tensor,
    v_scale: Tensor,
    seqused_k: Tensor,
    softmax_scale: float,
    num_splits: int,
    scale_rule: str,
) -> tuple[Tensor, Tensor, Tensor]:
    o_p, m_p, l_p, _, _ = run_warpdrive_mxfp8_decode(
        q_in,
        k_data,
        v_data,
        k_scale,
        v_scale,
        seqused_k,
        softmax_scale=softmax_scale,
        num_splits=num_splits,
        scale_rule=scale_rule,  # type: ignore[arg-type]
        checked=False,
    )
    return o_p, m_p, l_p


@_warpdrive_mxfp8_decode_op.register_fake
def _warpdrive_mxfp8_decode_fake(
    q_in: Tensor,
    k_data: Tensor,
    v_data: Tensor,
    k_scale: Tensor,
    v_scale: Tensor,
    seqused_k: Tensor,
    softmax_scale: float,
    num_splits: int,
    scale_rule: str,
) -> tuple[Tensor, Tensor, Tensor]:
    _ = (v_data, k_scale, v_scale, seqused_k, softmax_scale, scale_rule)
    b, h_kv, qpk, d = q_in.shape
    max_s = k_data.shape[1]
    splits = _pick_num_splits(b, h_kv, max_s, d, q_in.device, num_splits)
    return (
        torch.empty((b, h_kv, splits, qpk, d), dtype=torch.float32, device=q_in.device),
        torch.empty((b, h_kv, splits, qpk), dtype=torch.float32, device=q_in.device),
        torch.empty((b, h_kv, splits, qpk), dtype=torch.float32, device=q_in.device),
    )
