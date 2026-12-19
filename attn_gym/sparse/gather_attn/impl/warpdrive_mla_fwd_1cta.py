"""1-CTA absorbed sparse MLA forward on Blackwell for ``1 <= H <= 64``.

One query token runs per CTA across 64 head rows (masking heads ``>= H``) using
64-key blocks, single-gather 3-stage KV SMEM, and stationary ``Q`` in TMEM:

  - Gather warps (12-15): stage the token's ``Qv`` (and optional ``Q_rope``) once
    into the KV/K rings with row-predicated ``cp.async`` (zero-filling heads
    ``>= H``), then gather 64-key blocks in descending order with 2-block-ahead
    index prefetching. Each ``64 x 512`` latent stage lands in 4 column-block
    parts on per-part barriers (each fenced with ``fence_view_async_shared`` after
    writer-side ``cp.async`` completion before barrier arrival) so ``S`` streams
    behind the fill; ``V`` is gathered once and re-viewed as dual K-major ``Vd``
    for ``QK^T`` and MN-major ``Vt`` for ``PV``.
  - MMA warp (9): copies ``Qv`` (128 TMEM cols) and optional ``Q_rope`` (16 cols)
    from SMEM to TMEM via ``tcgen05.cp.128x256b``, then runs ``.ws`` TS dual
    GEMMs for ``S = Qv @ V^T + Q_rope @ K_rope^T`` and ``.ws`` SS GEMMs for
    ``O += P @ V``, overlapping ``S(n)`` ahead of ``PV(n-1)``.
  - Softmax warps (0-3): sum the dual-GEMM lane halves via a 16 KiB SMEM
    exchange buffer using 64-thread pair barriers, apply the validity bitmask,
    maintain exact running row maxima (centering before scaling), and emit BF16
    ``P`` into SMEM. When ``store_p=True``, pairs of 64-key blocks share one
    128-key running maximum so ``saved_p``, ``row_max``, and ``O + O_lo`` match
    the 128-key training tape contract verbatim.
  - Correction/epilogue warps (4-7): rescale TMEM ``O`` splits on max increase,
    merge optional learnable sinks in natural-logit units, and store BF16 ``O``,
    FP32 ``LSE``, and optional BF16 ``O_lo`` residual.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import IntEnum

import cutlass
import cutlass.utils.blackwell_helpers as sm100_utils
import torch
from cuda.bindings import driver as cuda
from cutlass import BFloat16, Boolean, Float32, Int32, Int64, Uint16, Uint32, const_expr, cute, pipeline
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import tcgen05

from attn_gym._backends.cute.utils import cute_dtype, initialized_cuda_device
from attn_gym.sparse.gather_attn.impl.warpdrive_mla_fwd import (
    _as_varlen_batched,
    _validate_and_allocate_mla_fwd,
    resolve_varlen_kv_span,
)
from attn_gym.warpdrive import (
    BOTH_FENCES_COVERED,
    Barriers,
    ClusterLaunchControl,
    Consumer,
    Local,
    NamedBarriers,
    Producer,
    Raster,
    Ring,
    SingleCta,
    Slots,
    SmemPlan,
    Threads,
    Tmem,
    TmemPlan,
    Umma,
    Warps,
    WarpSpecialized,
    WorkCursor,
    WorkStream,
    advance_state,
    fence_async_shared,
    role,
    tcgen05_after_thread_sync,
)
from attn_gym.warpdrive.cache import (
    compile_tvm_ffi,
    get_compile_target,
    jit_cache,
    make_fake_compact_tensor,
    make_fake_strided_tensor,
)
from attn_gym.warpdrive.cache.target import compile_target_scope, detect_compile_target
from attn_gym.warpdrive.primitives.gather_copy import cp_async_16b, swizzled_smem_addr

# -----------------------------------------------------------------------------
# Blackwell SM100/SM103 tcgen05.mma.ws & tcgen05.cp.128x256b PTX helpers
# -----------------------------------------------------------------------------


class _Major(IntEnum):
    K = 0
    MN = 1


class _SmemLayoutType(IntEnum):
    SWIZZLE_NONE = 0
    SWIZZLE_128B_BASE32B = 1
    SWIZZLE_128B = 2
    SWIZZLE_64B = 4
    SWIZZLE_32B = 6


def _i64_to_u32x2(val: int) -> tuple[int, int]:
    """Split a 64-bit integer descriptor into ``(lo32, hi32)``."""
    return val & 0xFFFF_FFFF, (val >> 32) & 0xFFFF_FFFF


def _mma_op_to_idesc(op: tcgen05.mma.MmaOp) -> int:
    """Pack the 32-bit Blackwell UMMA instruction descriptor for BF16/FP32."""
    assert op.a_dtype is BFloat16 and op.b_dtype is BFloat16 and op.acc_dtype is Float32
    m, n = op.shape_mnk[0], op.shape_mnk[1]
    a_major = _Major.K if op.a_major_mode == cute.nvgpu.OperandMajorMode.K else _Major.MN
    b_major = _Major.K if op.b_major_mode == cute.nvgpu.OperandMajorMode.K else _Major.MN
    desc = (1 << 4) | (1 << 7) | (1 << 10)  # C=F32 (1), A=BF16 (1), B=BF16 (1)
    desc |= (int(a_major) & 0x1) << 15
    desc |= (int(b_major) & 0x1) << 16
    desc |= ((n >> 3) & 0x3F) << 17
    desc |= ((m >> 4) & 0x1F) << 24
    return desc & 0xFFFF_FFFF


def _smem_layout_type(swizzle: cute.Swizzle) -> _SmemLayoutType:
    """Map a CuTe SMEM swizzle atom to its Blackwell UMMA descriptor layout code."""
    bits, base, shift = swizzle.num_bits, swizzle.num_base, swizzle.num_shift
    if base == 4 and shift == 3:
        return {
            0: _SmemLayoutType.SWIZZLE_NONE,
            1: _SmemLayoutType.SWIZZLE_32B,
            2: _SmemLayoutType.SWIZZLE_64B,
            3: _SmemLayoutType.SWIZZLE_128B,
        }[bits]
    if (bits, base, shift) == (2, 5, 2):
        return _SmemLayoutType.SWIZZLE_128B_BASE32B
    raise ValueError(f"Unsupported SMEM swizzle for UMMA descriptor: ({bits}, {base}, {shift})")


def _make_smem_desc_base(layout: cute.Layout, swizzle: cute.Swizzle, major: _Major) -> int:
    """Pack the 64-bit Blackwell UMMA shared-memory descriptor (excluding start address)."""
    lt = _smem_layout_type(swizzle)
    atom_mn = {
        _SmemLayoutType.SWIZZLE_NONE: 1,
        _SmemLayoutType.SWIZZLE_32B: 2,
        _SmemLayoutType.SWIZZLE_64B: 4,
        _SmemLayoutType.SWIZZLE_128B: 8,
        _SmemLayoutType.SWIZZLE_128B_BASE32B: 8,
    }[lt]
    if major is _Major.MN:
        atom_k = 4 if lt is _SmemLayoutType.SWIZZLE_128B_BASE32B else 8
        canon = cute.logical_divide(layout, (atom_mn, atom_k))
        sbo = canon.stride[0][1] if lt is _SmemLayoutType.SWIZZLE_NONE else canon.stride[1][1]
        lbo = canon.stride[1][1] if lt is _SmemLayoutType.SWIZZLE_NONE else canon.stride[0][1]
    else:
        canon = cute.logical_divide(layout, (8, 2))
        sbo, lbo = canon.stride[0][1], canon.stride[1][0]
    desc = ((lbo & 0x3FFF) << 16) | ((sbo & 0x3FFF) << 32) | (1 << 46) | ((int(lt) & 0x7) << 61)
    return desc & 0xFFFF_FFFF_FFFF_FFFF


def _smem_desc_start(ptr: cute.Pointer) -> Int32:
    """Encode an SMEM pointer as the 16-byte-shifted descriptor start field."""
    return (ptr.toint() & 0x7FFFF) >> 4


@cute.jit
def _utccp_128x256b(tmem_addr: Int32, tCrB: cute.Tensor, sB: cute.Tensor) -> None:
    """Copy a K-major ``(128, K)`` SMEM view into TMEM via ``tcgen05.cp.cta_group::1.128x256b``."""
    desc_base = const_expr(
        _make_smem_desc_base(
            cute.recast_layout(128, sB.element_type.width, sB.layout[0]),
            sB.iterator.type.swizzle_type,
            _Major.K,
        )
    )
    desc_lo_base, desc_hi = _i64_to_u32x2(desc_base)
    num_k = cute.size(tCrB.shape[2])
    offsets = [cute.crd2idx((0, 0, k), tCrB.layout) for k in range(num_k)]
    start_lo = Int32(cute.arch.make_warp_uniform(Int32(desc_lo_base | _smem_desc_start(sB[None, None, 0].iterator))))
    tmem_u = Int32(cute.arch.make_warp_uniform(tmem_addr))
    with cute.arch.elect_one():
        llvm.inline_asm(
            None,
            [
                start_lo.ir_value(),
                tmem_u.ir_value(),
            ],
            "{\n\t"
            ".reg .b32 lo_start, lo, hi, dst;\n\t"
            ".reg .b64 desc;\n\t"
            "mov.b32 lo_start, $0;\n\t"
            "mov.b32 dst, $1;\n\t"
            f"mov.b32 hi, {hex(desc_hi)};\n\t"
            + "".join(
                f"add.u32 lo, lo_start, {hex(offsets[k])};\n\t"
                "mov.b64 desc, {lo, hi};\n\t"
                f"tcgen05.cp.cta_group::1.128x256b [dst + {hex(8 * k)}], desc;\n\t"
                for k in range(num_k)
            )
            + "}\n",
            "r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )


@cute.jit
def _umma_ws_ts(
    op: tcgen05.mma.MmaOp,
    acc_addr: Int32,
    a_addr: Int32,
    tCrB: cute.Tensor,
    sB: cute.Tensor,
    accumulate: bool | Boolean,
    k_range: tuple[int, int] | None = None,
) -> None:
    """Issue a ``tcgen05.mma.ws.cta_group::1`` TS tile (A in TMEM, B in SMEM)."""
    idesc = const_expr(_mma_op_to_idesc(op))
    b_major = _Major.K if const_expr(op.b_major_mode == cute.nvgpu.OperandMajorMode.K) else _Major.MN
    desc_base = const_expr(
        _make_smem_desc_base(
            cute.recast_layout(128, op.b_dtype.width, sB.layout[0]),
            sB.iterator.type.swizzle_type,
            b_major,
        )
    )
    desc_lo_base, desc_hi = _i64_to_u32x2(desc_base)
    num_k = cute.size(tCrB.shape[2])
    ks = list(range(num_k)) if k_range is None else list(range(k_range[0], k_range[1]))
    offsets = [cute.crd2idx((0, 0, k), tCrB.layout) for k in range(num_k)]
    start_lo = Int32(cute.arch.make_warp_uniform(Int32(desc_lo_base | _smem_desc_start(sB[None, None, 0].iterator))))
    acc_u = Int32(cute.arch.make_warp_uniform(acc_addr))
    a_u = Int32(cute.arch.make_warp_uniform(a_addr))
    acc_flag = Int32(accumulate)
    pred_first = "p" if isinstance(accumulate, Boolean) else ("1" if accumulate else "0")
    with cute.arch.elect_one():
        llvm.inline_asm(
            None,
            [
                start_lo.ir_value(),
                acc_flag.ir_value(),
                acc_u.ir_value(),
                a_u.ir_value(),
            ],
            "{\n\t"
            ".reg .pred p;\n\t"
            ".reg .b32 idesc, tmem_acc, tmem_a, lo_start, lo, hi;\n\t"
            ".reg .b64 desc_b;\n\t"
            f"mov.b32 idesc, {hex(idesc)};\n\t"
            "mov.b32 tmem_acc, $2;\n\t"
            "mov.b32 tmem_a, $3;\n\t"
            "mov.b32 lo_start, $0;\n\t"
            f"mov.b32 hi, {hex(desc_hi)};\n\t"
            "setp.ne.b32 p, $1, 0;\n\t"
            + "".join(
                f"add.u32 lo, lo_start, {hex(offsets[k])};\n\t"
                "mov.b64 desc_b, {lo, hi};\n\t"
                f"tcgen05.mma.ws.cta_group::1.kind::f16 [tmem_acc], [tmem_a + {hex(8 * k)}], desc_b, idesc, {pred_first if i == 0 else '1'}, 0;\n\t"
                for i, k in enumerate(ks)
            )
            + "}\n",
            "r,r,r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )


@cute.jit
def _umma_ws_ss(
    op: tcgen05.mma.MmaOp,
    acc_addr: Int32,
    tCrA: cute.Tensor,
    tCrB: cute.Tensor,
    sA: cute.Tensor,
    sB: cute.Tensor,
    accumulate: bool | Boolean,
) -> None:
    """Issue a ``tcgen05.mma.ws.cta_group::1`` SS tile (A and B in SMEM)."""
    idesc = const_expr(_mma_op_to_idesc(op))
    a_major = _Major.K if const_expr(op.a_major_mode == cute.nvgpu.OperandMajorMode.K) else _Major.MN
    b_major = _Major.K if const_expr(op.b_major_mode == cute.nvgpu.OperandMajorMode.K) else _Major.MN
    base_a = const_expr(
        _make_smem_desc_base(
            cute.recast_layout(128, op.a_dtype.width, sA.layout[0]),
            sA.iterator.type.swizzle_type,
            a_major,
        )
    )
    base_b = const_expr(
        _make_smem_desc_base(
            cute.recast_layout(128, op.b_dtype.width, sB.layout[0]),
            sB.iterator.type.swizzle_type,
            b_major,
        )
    )
    lo_a_base, hi_a = _i64_to_u32x2(base_a)
    lo_b_base, hi_b = _i64_to_u32x2(base_b)
    num_k = cute.size(tCrA.shape[2])
    off_a = [cute.crd2idx((0, 0, k), tCrA.layout) for k in range(num_k)]
    off_b = [cute.crd2idx((0, 0, k), tCrB.layout) for k in range(num_k)]
    start_a = Int32(cute.arch.make_warp_uniform(Int32(lo_a_base | _smem_desc_start(sA[None, None, 0].iterator))))
    start_b = Int32(cute.arch.make_warp_uniform(Int32(lo_b_base | _smem_desc_start(sB[None, None, 0].iterator))))
    acc_u = Int32(cute.arch.make_warp_uniform(acc_addr))
    acc_flag = Int32(accumulate)
    pred_first = "p" if isinstance(accumulate, Boolean) else ("1" if accumulate else "0")
    with cute.arch.elect_one():
        llvm.inline_asm(
            None,
            [
                start_a.ir_value(),
                start_b.ir_value(),
                acc_flag.ir_value(),
                acc_u.ir_value(),
            ],
            "{\n\t"
            ".reg .pred p;\n\t"
            ".reg .b32 idesc, tmem_acc, lo_a_start, lo_b_start, lo_a, lo_b, hi_a, hi_b;\n\t"
            ".reg .b64 desc_a, desc_b;\n\t"
            f"mov.b32 idesc, {hex(idesc)};\n\t"
            "mov.b32 tmem_acc, $3;\n\t"
            "mov.b32 lo_a_start, $0;\n\t"
            "mov.b32 lo_b_start, $1;\n\t"
            f"mov.b32 hi_a, {hex(hi_a)};\n\t"
            f"mov.b32 hi_b, {hex(hi_b)};\n\t"
            "setp.ne.b32 p, $2, 0;\n\t"
            "mov.b64 desc_a, {lo_a_start, hi_a};\n\t"
            "mov.b64 desc_b, {lo_b_start, hi_b};\n\t"
            f"tcgen05.mma.ws.cta_group::1.kind::f16 [tmem_acc], desc_a, desc_b, idesc, {pred_first};\n\t"
            + "".join(
                f"add.u32 lo_a, lo_a_start, {hex(off_a[k])};\n\t"
                f"add.u32 lo_b, lo_b_start, {hex(off_b[k])};\n\t"
                "mov.b64 desc_a, {lo_a, hi_a};\n\t"
                "mov.b64 desc_b, {lo_b, hi_b};\n\t"
                "tcgen05.mma.ws.cta_group::1.kind::f16 [tmem_acc], desc_a, desc_b, idesc, 1;\n\t"
                for k in range(1, num_k)
            )
            + "}\n",
            "r,r,r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )


def _layout_e_tmem(n: int) -> cute.Layout:
    """Layout E packed ``64 x n`` FP32 accumulator: 128 lanes x ``n // 2`` columns."""
    return cute.make_layout(((64, (n // 2, 2)), 1, 1), stride=((1 << 16, (1, 64 << 16)), 0, 0))


# -----------------------------------------------------------------------------
# Single-CTA 64-key cp.async gather helper
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class CpAsyncGather1Cta:
    """Gather 64-key latent (``64 x 512``) and RoPE (``64 x 64``) stages on a single CTA."""

    indices: cute.Tensor
    tid: Int32
    limit: Int32

    @cute.jit
    def key(self, block: Int32) -> Int32:
        """Load one coalesced key index per lane (each warp owns 16 consecutive keys)."""
        slot = Int64(64) * Int64(block) + Int64(16 * (self.tid // 32) + (self.tid % 16))
        raw = self.indices[slot]
        if const_expr(self.indices.element_type is Int64):
            valid = (raw >= Int64(0)) & (raw < Int64(self.limit))
            return cutlass.select_(valid, Int32(raw), Int32(-1))
        return cutlass.select_((raw >= Int32(0)) & (raw < self.limit), raw, Int32(-1))

    @cute.jit
    def copy_v_staged(
        self,
        key: Int32,
        src: cute.Tensor,
        dst: cute.Tensor,
        stage: Int32,
        kv_part: Barriers,
        kv: Producer,
        pending_v: Int32,
        kh=None,
        identity_rows: cutlass.Constexpr[bool] = False,
        valid_rows: cutlass.Constexpr[int] = 64,
        drain_last: cutlass.Constexpr[bool] = False,
    ) -> Int32:
        """Gather ``64 x 512`` into ``dst[..., stage]`` in 4 streamed 128-col parts.

        Hoists the 4 row shuffles and 64-bit GMEM base pointers across all 4 parts.
        Keeps one ``cp.async`` group in flight across ``K``, parts 0..3, and the next
        block, waiting for each prior group's completion and fencing generic SMEM writes
        into the async proxy via ``fence_async_shared()`` before arriving on its barrier.
        """
        tile = cute.composition(dst, cute.make_ordered_layout((64, 512, 3), order=(0, 1, 2)))
        group = (self.tid % 32) // 8
        first_row = 16 * (self.tid // 32) + group
        col = (self.tid % 8) * 8
        base0 = swizzled_smem_addr(tile, first_row, col, 0) + stage * 65536
        base1 = swizzled_smem_addr(tile, first_row + 4, col, 0) + stage * 65536

        ptrs = cute.make_rmem_tensor((4,), Int64)
        valids = cute.make_rmem_tensor((4,), Int32)
        for m in cutlass.range_constexpr(4):
            if const_expr(identity_rows):
                index = first_row + 4 * m
                valid = index < valid_rows
            else:
                index = cute.arch.shuffle_sync(key, group + 4 * m)
                valid = index >= 0
            ptrs[m] = (src.iterator + Int64(index) * src.stride[0] + col).toint()
            valids[m] = Int32(valid)

        for part in cutlass.range_constexpr(4):
            for m in cutlass.range_constexpr(4):
                base = base1 if const_expr(m % 2) else base0
                ptr_m = ptrs[m]
                valid_m = valids[m] != Int32(0)
                for sub in cutlass.range_constexpr(2):
                    seg = 2 * part + sub
                    addr = base + (8 * (m // 2) + 64 * seg) * 128
                    cp_async_16b(addr, ptr_m + Int64(128 * seg), valid_m)
            cute.arch.cp_async_commit_group()
            if const_expr(part == 0):
                if const_expr(kh is not None):
                    cute.arch.cp_async_wait_group(1)
                    kh.commit()
                else:
                    if pending_v >= Int32(0):
                        cute.arch.cp_async_wait_group(1)
                        fence_async_shared()
                        cute.arch.mbarrier_arrive(kv.full_barrier(pending_v))
            else:
                cute.arch.cp_async_wait_group(1)
                fence_async_shared()
                cute.arch.mbarrier_arrive(kv_part + (part - 1) * 3 + stage)
        if const_expr(drain_last):
            cute.arch.cp_async_wait_group(0)
            return Int32(-1)
        return stage

    @cute.jit
    def copy_k(
        self,
        key: Int32,
        src: cute.Tensor,
        dst: cute.Tensor,
        identity_rows: cutlass.Constexpr[bool] = False,
        valid_rows: cutlass.Constexpr[int] = 64,
        drain: cutlass.Constexpr[bool] = False,
    ) -> None:
        """Issue ``cp.async`` gathers for ``64 x 64`` RoPE rows into ``dst`` (two ``64 x 32`` SW64 halves)."""
        tile = cute.composition(dst[None, None, None, None, 0], cute.make_ordered_layout((64, 32, 2), order=(0, 1, 2)))
        group = (self.tid % 32) // 8
        first_row = 16 * (self.tid // 32) + group
        k_half = (self.tid % 8) // 4
        k_col = (self.tid % 4) * 8
        g_col = (self.tid % 8) * 8
        base0 = swizzled_smem_addr(tile, first_row, k_col, k_half)
        base1 = swizzled_smem_addr(tile, first_row + 4, k_col, k_half)
        for m in cutlass.range_constexpr(4):
            if const_expr(identity_rows):
                index = first_row + 4 * m
                valid = index < valid_rows
            else:
                index = cute.arch.shuffle_sync(key, group + 4 * m)
                valid = index >= 0
            ptr = src.iterator + Int64(index) * src.stride[0] + g_col
            base = base1 if const_expr(m % 2) else base0
            addr = base + 8 * (m // 2) * 64
            cp_async_16b(addr, ptr.toint(), valid)
        cute.arch.cp_async_commit_group()
        if const_expr(drain):
            cute.arch.cp_async_wait_group(0)


# -----------------------------------------------------------------------------
# Kernel parameter bundle & 1-CTA warpdrive kernel
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class Mla1CtaParams:
    """The two ``.ws`` MMAs and the token-major launch ABI for 1-CTA sparse MLA forward."""

    sd_mma: cute.TiledMma
    pv_mma: cute.TiledMma
    qv: cute.Tensor
    v: cute.Tensor
    q: cute.Tensor | None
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


class SparseMlaFwd1CtaKernel(WarpSpecialized):
    """1-CTA sparse MLA forward for ``1 <= H <= 64`` using 64-key blocks and TMEM ``Q``.

    Partitioning on ``SingleCta()`` (rows ``>= H`` are zero-filled on Q gather and never stored):
      - Warps 0-3 (softmax): 64 rows x 2 lane halves (32 keys per thread after dual-GEMM
        lane-half exchange via 16 KiB SMEM ``exchange`` and 64-thread pair barriers).
      - Warps 4-7 (correction): rescale TMEM ``O`` splits, merge sink in natural-logit units,
        and stream BF16 ``O`` / ``O_lo`` + FP32 ``LSE``.
      - Warp 9 (MMA): copies Q to TMEM via ``tcgen05.cp.128x256b`` and issues ``.ws`` TS dual
        ``S`` GEMMs and SS ``PV`` GEMMs; warp 10 runs CLC scheduling.
      - Warps 12-15 (cpasync_load): gather Q pseudo-block then 64-key KV blocks in descending
        order with 2-block-ahead index prefetching and fenced per-part ``cp.async`` arrivals.

    The dual GEMM stores partial scores in TMEM, so row maxima are computed in registers
    after summing the two lane halves.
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
        index_dtype: type = Int32,
        store_bwd_stats: bool = False,
    ):
        if not 1 <= nheads <= 64:
            raise ValueError(f"expected 1 <= H <= 64, got {nheads}")
        if index_dtype not in (Int32, Int64):
            raise ValueError(f"expected Int32 or Int64 index_dtype, got {index_dtype}")
        self.nheads = nheads
        self.has_rope, self.causal, self.varlen = has_rope, causal, varlen
        self.store_p, self.store_o_lo = store_p, store_o_lo
        self.sink_dtype = None if sink_dtype is None else cute_dtype(sink_dtype).cute_type
        self.has_sink = self.sink_dtype is not None
        self.index_dtype = index_dtype
        self.store_bwd_stats = bool(store_bwd_stats)
        self.cluster = SingleCta()
        self.work = WorkStream(mapping=Raster(), schedule=ClusterLaunchControl(stages=1), scheduler_warp=10)
        self.pair_bar = NamedBarriers(2, threads=64)

        # Pack small buffers before the 1024-byte aligned operand tiles so total SMEM fits
        # within the 227 KiB (232,448 B) Blackwell per-CTA cap with rope enabled.
        self.smem_plan = SmemPlan()
        buf = self.smem_plan.buffer
        buf("row_max", Float32)
        final = buf("final", Float32)
        scale = buf("scale", Float32)
        mask = buf("bitmask", Uint32)
        v = buf("V", BFloat16, align=1024)
        vd = buf("Vd", BFloat16, align=1024, overlaps=v)
        vt = buf("Vt", BFloat16, align=1024, overlaps=v)
        if has_rope:
            k = buf("K", BFloat16, align=1024)
            kd = buf("Kd", BFloat16, align=1024, overlaps=k)
            self.k = Ring(1, Threads, Umma, buffer={"K": k, "Kd": kd})
        else:
            self.k = Ring(1, Warps, Umma)
        prob = buf("P", BFloat16, align=1024)
        buf("exchange", Float32, align=16)

        # Parts 0..2 of each of the 3 KV stages land on kv_part; part 3 lands on kv.full.
        # KV uses commit_fence=() because cpasync_load keeps one cp.async group in flight
        # across blocks and fences each completed group with fence_async_shared() before arrival.
        self.kv_part = Barriers(3 * 3, counts=[128] * 9)
        self.utccp_bar = Barriers(1, counts=[1])
        self.kv = Ring(3, Threads, Umma, buffer={"V": v, "Vd": vd, "Vt": vt}, commit_fence=())
        self.bitmask = Ring(2, Threads, Threads, buffer=mask)
        self.s = Ring(1, Umma, Threads, release_fence="tmem_load")
        self.p_ready = Ring(1, Threads, Umma, buffer=prob)
        self.o = Slots(2, Umma, Threads, release_fence=("tmem_load", "tmem_store"))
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
        stream: cuda.CUstream,
    ):
        major = cute.nvgpu.OperandMajorMode
        group = self.cluster.cta_group
        mma_64 = sm100_utils.make_trivial_tiled_mma(BFloat16, BFloat16, major.K, major.K, Float32, group, (64, 64))
        sd_mma = sm100_utils.make_trivial_tiled_mma(BFloat16, BFloat16, major.K, major.K, Float32, group, (64, 128))
        pv_mma = sm100_utils.make_trivial_tiled_mma(BFloat16, BFloat16, major.K, major.MN, Float32, group, (64, 256))

        v_l = sm100_utils.make_smem_layout_b(mma_64, (64, 64, 512), BFloat16, 3)
        vd_l = sm100_utils.make_smem_layout_b(sd_mma, (64, 128, 256), BFloat16, 3)
        vt_base = sm100_utils.make_smem_layout_b(pv_mma, (64, 256, 64), BFloat16, 3)
        vt_outer = cute.append(cute.select(vt_base.outer, mode=[0, 1, 2]), cute.make_layout(3, stride=32768))
        vt_l = cute.make_composed_layout(vt_base.inner, 0, vt_outer)
        p_l = sm100_utils.make_smem_layout_a(pv_mma, (64, 256, 64), BFloat16, 1)
        k_l = kd_l = None
        if const_expr(self.has_rope):
            k_base = sm100_utils.make_smem_layout_b(mma_64, (64, 64, 32), BFloat16, 2)
            k_l = cute.make_composed_layout(k_base.inner, 0, cute.append(k_base.outer, cute.make_layout(1, stride=0)))
            kd_l = sm100_utils.make_smem_layout_b(sd_mma, (64, 128, 32), BFloat16, 1)

        s_layout = _layout_e_tmem(64)
        o_layout = _layout_e_tmem(256)
        params = Mla1CtaParams(
            sd_mma,
            pv_mma,
            qv,
            v,
            q,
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
        self.kernel.set_name_prefix("sparse_mla_fwd_1cta")
        self.kernel(params, (v_l, vd_l, vt_l, p_l, k_l, kd_l), bound).launch(**self.launch_config(bound), stream=stream)

    @cute.kernel
    def kernel(self, p: Mla1CtaParams, operand_layouts, bound):
        v_l, vd_l, vt_l, p_l, k_l, kd_l = operand_layouts
        layouts = {
            "row_max": cute.make_layout((64, 4)),
            "final": cute.make_layout((64, 3, 1)),
            "scale": cute.make_layout((64, 2)),
            "bitmask": cute.make_layout((2, 2)),
            "V": v_l,
            "Vd": vd_l,
            "Vt": vt_l,
            "P": p_l,
            "exchange": cute.make_layout((128, 32), stride=(1, 128)),
        }
        if const_expr(self.has_rope):
            layouts["K"], layouts["Kd"] = k_l, kd_l
        self.begin_roles(work=bound, layouts=layouts)
        self.run_roles(p)

    # -------------------------------------------------------------------------
    # Gather role (warps 12-15): stage Q pseudo-block then 64-key KV blocks
    # -------------------------------------------------------------------------

    @cute.jit
    def _stage_q(self, gather, gqv, gq, kv, k, kv_part):
        """Stage the token's ``Qv`` (and optional ``Q_rope``) into one ring slot for ``utccp``."""
        with kv.produce() as h:
            h.access("V", write=True)
            gather.copy_v_staged(
                Int32(0),
                gqv,
                self.buffer("V"),
                h.index,
                kv_part,
                kv,
                Int32(-1),
                identity_rows=True,
                valid_rows=self.nheads,
                drain_last=True,
            )
            fence_async_shared()
        if const_expr(self.has_rope):
            with k.produce() as kh:
                kh.access("K", write=True)
                gather.copy_k(Int32(0), gq, self.buffer("K"), identity_rows=True, valid_rows=self.nheads, drain=True)
        return kv, k

    @cute.jit
    def _gather_block(self, gather, key, v, k_src, kv, k, kv_part, bitmask, lane, pending_v):
        """Gather optional RoPE ``K`` first, then one 64-key ``V`` block in 4 streamed parts and bitmask."""
        kh = None
        if const_expr(self.has_rope):
            kh = k.acquire()
            kh.access("K", write=True)
            gather.copy_k(key, k_src, self.buffer("K"))
            if pending_v >= Int32(0):
                cute.arch.cp_async_wait_group(1)
                fence_async_shared()
                cute.arch.mbarrier_arrive(kv.full_barrier(pending_v))
                pending_v = Int32(-1)
        h = kv.acquire()
        h.access("V", write=True)
        pending_v = gather.copy_v_staged(key, v, self.buffer("V"), h.index, kv_part, kv, pending_v, kh=kh)
        h.commit(signal=False)
        mask = cute.arch.vote_ballot_sync(key >= 0)
        with bitmask.produce() as bm:
            halves = cute.recast_tensor(bm.view(write=True), Uint16)
            if lane == 0:
                halves[gather.tid // 32] = Uint16(mask)
        return kv, k, bitmask, pending_v

    @role(range(12, 16), regs=80)
    @cute.jit
    def cpasync_load(
        self,
        p: Mla1CtaParams,
        *,
        kv: Producer,
        k: Producer,
        kv_part: Barriers,
        bitmask: Producer,
        work: WorkCursor,
        me: Local,
    ):
        """Gather role: stage Q pseudo-block then 64-key KV blocks with 2-block-ahead prefetch."""
        blocks = p.indices.shape[2] // 64
        while work.valid:
            token, _, batch = work.item
            if const_expr(self.varlen):
                k_off, limit = resolve_varlen_kv_span(p.cu_q, p.cu_k, token, me.lane, causal=self.causal)
            else:
                k_off = Int32(0)
                sq = p.indices.shape[1]
                sk = p.v.shape[1]
                limit = sk - sq + token + 1 if const_expr(self.causal) else sk
            b64, t64 = Int64(batch), Int64(token)
            gather = CpAsyncGather1Cta(p.indices[b64, t64, None], me.tid, limit)
            gqv = p.qv[b64, t64, None, None]
            gq = p.q[b64, t64, None, None] if const_expr(self.has_rope) else None
            v = cute.domain_offset((Int64(k_off), 0), p.v[b64, None, 0, None])
            k_src = (
                cute.domain_offset((Int64(k_off), 0), p.k[b64, None, 0, None]) if const_expr(self.has_rope) else None
            )

            kv, k = self._stage_q(gather, gqv, gq, kv, k, kv_part)
            pending_v = Int32(-1)
            n_block = blocks - 1
            key0 = gather.key(n_block)
            key1 = gather.key(n_block - 1)
            for _ in cutlass.range(blocks // 2, unroll=1):
                kv, k, bitmask, pending_v = self._gather_block(
                    gather, key0, v, k_src, kv, k, kv_part, bitmask, me.lane, pending_v
                )
                pref0 = n_block - 2
                key0 = gather.key(pref0 if pref0 >= 0 else Int32(0))
                kv, k, bitmask, pending_v = self._gather_block(
                    gather, key1, v, k_src, kv, k, kv_part, bitmask, me.lane, pending_v
                )
                pref1 = n_block - 3
                key1 = gather.key(pref1 if pref1 >= 0 else Int32(0))
                n_block -= 2
            cute.arch.cp_async_wait_group(0)
            fence_async_shared()
            cute.arch.mbarrier_arrive(kv.full_barrier(pending_v))
            work.advance()
        return kv, k, bitmask, work

    # -------------------------------------------------------------------------
    # MMA role (warp 9): Q -> TMEM, streamed dual-GEMM S, and MN-major PV
    # -------------------------------------------------------------------------

    @cute.jit
    def _score_step(self, p, s, k, kv, kv_part, kv_s, tmem, s_vd, tSrVd, s_kd, tSrKd):
        """Accumulate optional RoPE ``Q_rope @ K_rope^T`` first, then 4 streamed parts of ``Qv @ V^T``.

        Issuing RoPE first releases the 1-stage ``k`` ring early. Unlike 2-CTA forward,
        the dual GEMM accumulates alternating latent slabs independently.
        """
        acc_s = Int32(tmem.ptr("S").toint())
        a_qv = Int32(tmem.ptr("Qv").toint())
        stage = kv_s.index
        phase = kv_s.phase
        with s.produce():
            tmem.access("S", 0, write=True, by="umma")
            if const_expr(self.has_rope):
                a_qr = Int32(tmem.ptr("Qr").toint())
                with k.consume() as kh:
                    tmem.access("Qr", 0, read=True, by="umma")
                    kh.access("Kd", read=True, by="umma")
                    _umma_ws_ts(
                        p.sd_mma.op,
                        acc_s,
                        a_qr,
                        tSrKd[None, None, None, 0],
                        s_kd[None, None, None, 0],
                        False,
                    )
            tmem.access("Qv", 0, read=True, by="umma")
            for part in cutlass.range_constexpr(4):
                if const_expr(part < 3):
                    cute.arch.mbarrier_wait(kv_part + part * 3 + stage, phase)
                else:
                    cute.arch.mbarrier_wait(kv.full_barrier(stage), phase)
                tcgen05_after_thread_sync()
                _umma_ws_ts(
                    p.sd_mma.op,
                    acc_s,
                    a_qv,
                    tSrVd[None, None, None, stage],
                    s_vd[None, None, None, stage],
                    self.has_rope or part != 0,
                    k_range=(part * 4, (part + 1) * 4),
                )
        advance_state(kv_s, 1)
        return s, k, kv_s

    @cute.jit
    def _pv_step(self, p, o, p_ready, kv, tmem, s_p, tOrP, s_vt0, tOrVt0, s_vt1, tOrVt1, accumulate):
        """Issue both 256-dim halves of ``O += P @ V`` and release ``kv`` and ``p_ready``."""
        acc_o0 = Int32(tmem.ptr("O", 0).toint())
        acc_o1 = Int32(tmem.ptr("O", 1).toint())
        with p_ready.consume() as ph, kv.consume() as kvh:
            stage = kvh.index
            ph.access(read=True, by="umma")
            kvh.access("Vt", read=True, by="umma")
            with o.produce(0):
                tmem.access("O", 0, write=True, by="umma")
                _umma_ws_ss(
                    p.pv_mma.op,
                    acc_o0,
                    tOrP[None, None, None, 0],
                    tOrVt0[None, None, None, stage],
                    s_p[None, None, None, 0],
                    s_vt0[None, None, None, stage],
                    accumulate,
                )
            with o.produce(1):
                tmem.access("O", 1, write=True, by="umma")
                _umma_ws_ss(
                    p.pv_mma.op,
                    acc_o1,
                    tOrP[None, None, None, 0],
                    tOrVt1[None, None, None, stage],
                    s_p[None, None, None, 0],
                    s_vt1[None, None, None, stage],
                    accumulate,
                )
        return o, p_ready, kv

    @role(9, regs=112)
    @cute.jit
    def mma(
        self,
        p: Mla1CtaParams,
        *,
        kv: Consumer,
        k: Consumer,
        kv_part: Barriers,
        utccp_bar: Barriers,
        p_ready: Consumer,
        s: Producer,
        o: Producer,
        tmem: Tmem,
        work: WorkCursor,
    ):
        """MMA role: copy Q into TMEM once per token, then overlap ``S(n)`` with ``PV(n-1)``."""
        s_vd = self.buffer("Vd")
        s_vt0 = self.buffer("Vt")
        s_vt1 = cute.make_tensor(s_vt0.iterator + 16384, s_vt0.layout)
        s_p = self.buffer("P")
        s_kd = self.buffer("Kd") if const_expr(self.has_rope) else None

        tSrVd = p.sd_mma.make_fragment_B(s_vd)
        tSrKd = p.sd_mma.make_fragment_B(s_kd) if const_expr(self.has_rope) else None
        tOrP = p.pv_mma.make_fragment_A(s_p)
        tOrVt0 = p.pv_mma.make_fragment_B(s_vt0)
        tOrVt1 = p.pv_mma.make_fragment_B(s_vt1)

        a_qv = Int32(tmem.ptr("Qv").toint())
        a_qr = Int32(tmem.ptr("Qr").toint()) if const_expr(self.has_rope) else Int32(0)
        acc_o0 = Int32(tmem.ptr("O", 0).toint())
        acc_o1 = Int32(tmem.ptr("O", 1).toint())

        kv_s = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, stages=3)
        utccp_phase = Int32(0)
        blocks = p.indices.shape[2] // 64
        groups = blocks // 2

        while work.valid:
            # Copy Q pseudo-block from SMEM into TMEM; release the KV/K slots immediately.
            with kv.consume() as qh:
                stage_q = qh.index
                # Observe each Q part's barrier phase before KV can reuse this ring stage.
                for part in cutlass.range_constexpr(3):
                    cute.arch.mbarrier_wait(kv_part + part * 3 + stage_q, kv_s.phase)
                tcgen05_after_thread_sync()
                qh.access("Vd", read=True, by="umma")
                tmem.access("Qv", 0, write=True, by="umma")
                _utccp_128x256b(a_qv, tSrVd[None, None, None, stage_q], s_vd[None, None, None, stage_q])
            advance_state(kv_s, 1)
            if const_expr(self.has_rope):
                with k.consume() as kh:
                    kh.access("Kd", read=True, by="umma")
                    tmem.access("Qr", 0, write=True, by="umma")
                    _utccp_128x256b(a_qr, tSrKd[None, None, None, 0], s_kd[None, None, None, 0])
            with cute.arch.elect_one():
                tcgen05.commit(utccp_bar)
            cute.arch.mbarrier_wait(utccp_bar, utccp_phase)
            utccp_phase ^= 1
            tcgen05_after_thread_sync()

            if const_expr(not self.store_p):
                # Standard kb64 mainloop: S(0); [S(n), PV(n-1)] for n = 1..blocks-1; PV(blocks-1).
                s, k, kv_s = self._score_step(p, s, k, kv, kv_part, kv_s, tmem, s_vd, tSrVd, s_kd, tSrKd)
                for i in cutlass.range(blocks - 1, unroll=1):
                    s, k, kv_s = self._score_step(p, s, k, kv, kv_part, kv_s, tmem, s_vd, tSrVd, s_kd, tSrKd)
                    o, p_ready, kv = self._pv_step(
                        p, o, p_ready, kv, tmem, s_p, tOrP, s_vt0, tOrVt0, s_vt1, tOrVt1, i != 0
                    )
                o, p_ready, kv = self._pv_step(p, o, p_ready, kv, tmem, s_p, tOrP, s_vt0, tOrVt0, s_vt1, tOrVt1, True)
            else:
                # Paired-64 store_p mainloop: both 64-key halves of a 128-key group share one
                # running max and one O-rescale epoch, holding O0/O1 across PV(hi) and PV(lo).
                s, k, kv_s = self._score_step(p, s, k, kv, kv_part, kv_s, tmem, s_vd, tSrVd, s_kd, tSrKd)
                for g in cutlass.range(groups, unroll=1):
                    s, k, kv_s = self._score_step(p, s, k, kv, kv_part, kv_s, tmem, s_vd, tSrVd, s_kd, tSrKd)
                    with p_ready.consume() as ph, kv.consume() as kvh:
                        stage_hi = kvh.index
                        ph.access(read=True, by="umma")
                        kvh.access("Vt", read=True, by="umma")
                        h0 = o.acquire(0)
                        tmem.access("O", 0, write=True, by="umma")
                        _umma_ws_ss(
                            p.pv_mma.op,
                            acc_o0,
                            tOrP[None, None, None, 0],
                            tOrVt0[None, None, None, stage_hi],
                            s_p[None, None, None, 0],
                            s_vt0[None, None, None, stage_hi],
                            g != 0,
                        )
                        h1 = o.acquire(1)
                        tmem.access("O", 1, write=True, by="umma")
                        _umma_ws_ss(
                            p.pv_mma.op,
                            acc_o1,
                            tOrP[None, None, None, 0],
                            tOrVt1[None, None, None, stage_hi],
                            s_p[None, None, None, 0],
                            s_vt1[None, None, None, stage_hi],
                            g != 0,
                        )
                    if g < groups - 1:
                        s, k, kv_s = self._score_step(p, s, k, kv, kv_part, kv_s, tmem, s_vd, tSrVd, s_kd, tSrKd)
                    with p_ready.consume() as ph, kv.consume() as kvh:
                        stage_lo = kvh.index
                        ph.access(read=True, by="umma")
                        kvh.access("Vt", read=True, by="umma")
                        tmem.access("O", 0, write=True, by="umma")
                        _umma_ws_ss(
                            p.pv_mma.op,
                            acc_o0,
                            tOrP[None, None, None, 0],
                            tOrVt0[None, None, None, stage_lo],
                            s_p[None, None, None, 0],
                            s_vt0[None, None, None, stage_lo],
                            True,
                        )
                        h0.commit()
                        tmem.access("O", 1, write=True, by="umma")
                        _umma_ws_ss(
                            p.pv_mma.op,
                            acc_o1,
                            tOrP[None, None, None, 0],
                            tOrVt1[None, None, None, stage_lo],
                            s_p[None, None, None, 0],
                            s_vt1[None, None, None, stage_lo],
                            True,
                        )
                        h1.commit()
            work.advance()
        return kv, k, p_ready, s, o, work

    # -------------------------------------------------------------------------
    # Softmax role (warps 0-3): dual-GEMM exchange, exact running max, BF16 P
    # -------------------------------------------------------------------------

    @cute.jit
    def _accumulate_row_sum_32(self, r: cute.Tensor, old: Float32) -> Float32:
        """Sum 32 unquantized FP32 probabilities into ``old`` via four ``fp32x2`` chains."""
        sums = [cute.arch.add_packed_f32x2((old, Float32(0.0)), (r[0], r[1]))]
        for j in cutlass.range_constexpr(1, 4):
            sums.append((r[2 * j], r[2 * j + 1]))
        for i in cutlass.range_constexpr(8, 32, 8):
            for j in cutlass.range_constexpr(4):
                sums[j] = cute.arch.add_packed_f32x2(sums[j], (r[i + 2 * j], r[i + 2 * j + 1]))
        left = cute.arch.add_packed_f32x2(sums[0], sums[1])
        right = cute.arch.add_packed_f32x2(sums[2], sums[3])
        total = cute.arch.add_packed_f32x2(left, right)
        return total[0] + total[1]

    @cute.jit
    def _load_and_mask_scores(self, s, bitmask, tmem, ld, tS0, tS1, r_shape, exchange, pair_idx, tid, half):
        """Load TMEM partial scores, sum lane halves via ``exchange``, and apply the bitmask."""
        r_a = cute.make_rmem_tensor(r_shape, Float32)
        r_b = cute.make_rmem_tensor(r_shape, Float32)
        r = cute.make_rmem_tensor(r_shape, Float32)
        with bitmask.consume(skip_fence="both", reason=BOTH_FENCES_COVERED) as bm:
            mask = bm.view(read=True)[half]
        with s.consume():
            tmem.access("S", 0, read=True, by="threads")
            cute.copy(ld, tS0, r_a)
            cute.copy(ld, tS1, r_b)
        partner = tid ^ 64
        keep_lo = half == 0
        for j in cutlass.range_constexpr(32):
            exchange[partner, j] = r_b[j] if keep_lo else r_a[j]
        self.pair_bar[pair_idx].sync(skip_fence="both", reason=BOTH_FENCES_COVERED)
        for j in cutlass.range_constexpr(0, 32, 2):
            m0 = r_a[j] if keep_lo else r_b[j]
            m1 = r_a[j + 1] if keep_lo else r_b[j + 1]
            r[j], r[j + 1] = cute.arch.add_packed_f32x2((m0, m1), (exchange[tid, j], exchange[tid, j + 1]))
        if mask != Uint32(0xFFFFFFFF):
            for j in cutlass.range_constexpr(32):
                r[j] = r[j] if ((mask >> j) & 1) != 0 else -Float32.inf
        return s, bitmask, r

    @cute.jit
    def _exp_and_store_p(self, p, r, safe_max, scale_log2, p_ready, st, tP, b64, t64, head, half, block_64):
        """Center scores around ``safe_max``, exponentiate, emit BF16 ``P`` to SMEM (and GMEM)."""
        for i in cutlass.range_constexpr(0, 32, 2):
            centered = cute.arch.sub_packed_f32x2((r[i], r[i + 1]), (safe_max, safe_max))
            a, b = cute.arch.mul_packed_f32x2(centered, (scale_log2, scale_log2))
            r[i] = cute.math.exp2(a, fastmath=True)
            r[i + 1] = cute.math.exp2(b, fastmath=True)
        rP = cute.make_rmem_tensor_like(r, BFloat16)
        rP.store(r.load().to(BFloat16))
        with p_ready.produce(skip_fence="both", reason=BOTH_FENCES_COVERED) as ph:
            ph.access(write=True)
            cute.copy(st, st.retile(rP), tP[None, None, None, 0])
        if const_expr(self.store_p):  # noqa: SIM102 (static, then dynamic)
            if head < self.nheads:
                gP = cute.local_tile(p.saved_p[b64, t64, Int64(head), None], (32,), (2 * block_64 + half,))
                cute.autovec_copy(cute.make_tensor(rP.iterator, cute.make_layout(32)), gP)
        return p_ready

    @role(range(4), regs=192)
    @cute.jit
    def softmax(
        self,
        p: Mla1CtaParams,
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
        """Softmax role: sum dual-GEMM halves, update exact running max/sum, emit BF16 ``P``."""
        tid = me.tmem_row
        row, half = tid % 64, tid // 64
        head = row
        pair_idx = me.warp % 2

        tSAcc0 = cute.make_tensor(tmem.ptr("S"), p.s_layout)[(None, None), 0, 0]
        tSAcc1 = cute.make_tensor(tmem.ptr("S") + 32, p.s_layout)[(None, None), 0, 0]
        atom_ld = cute.make_copy_atom(tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(32)), Float32)
        tiled_ld = tcgen05.make_tmem_copy(atom_ld, tSAcc0)
        ld = tiled_ld.get_slice(tid)
        tS0 = ld.partition_S(tSAcc0)
        tS1 = ld.partition_S(tSAcc1)
        r_shape = ld.partition_D(cute.make_identity_tensor(tSAcc0.shape)).shape

        atom_st = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), BFloat16, num_bits_per_copy=128)
        st = cute.make_tiled_copy_D(atom_st, tiled_ld).get_slice(tid)
        smem_p = cute.composition(self.buffer("P"), cute.make_ordered_layout((64, 64, 1), order=(0, 1, 2)))
        tP = st.partition_D(smem_p)

        exchange = self.buffer("exchange")
        row_max_buf = self.buffer("row_max")
        blocks = p.indices.shape[2] // 64
        groups = blocks // 2
        scale_log2 = p.scale * math.log2(math.e)
        tmem.skip_teardown_drain("store", reason="softmax only loads score accumulators")

        while work.valid:
            token, _, batch = work.item
            b64, t64 = Int64(batch), Int64(token)
            running_max = Float32(-Float32.inf)
            running_sum = Float32(0.0)

            if const_expr(not self.store_p):
                for step in cutlass.range(blocks // 2, unroll=1):
                    for parity in cutlass.range_constexpr(2):
                        stat = stats.acquire(skip_fence="both", reason=BOTH_FENCES_COVERED)
                        s, bitmask, r = self._load_and_mask_scores(
                            s, bitmask, tmem, ld, tS0, tS1, r_shape, exchange, pair_idx, tid, half
                        )
                        local_max = (
                            cute.make_tensor(r.iterator, cute.make_layout(32))
                            .load()
                            .reduce(cute.ReductionOp.MAX, running_max, 0)
                        )
                        xcol = 2 * parity
                        row_max_buf[row, xcol + half] = local_max
                        self.pair_bar[pair_idx].sync(skip_fence="both", reason=BOTH_FENCES_COVERED)
                        new_max = cute.arch.fmax(row_max_buf[row, xcol], row_max_buf[row, xcol + 1])
                        safe_max = new_max if new_max != -Float32.inf else Float32(0.0)
                        delta = (running_max - safe_max) * scale_log2
                        acc_scale = cute.math.exp2(delta)
                        running_max = new_max
                        if half == 0:
                            stat.view(write=True)[row] = acc_scale
                        stat.commit()
                        block_64 = blocks - 1 - (2 * step + parity)
                        p_ready = self._exp_and_store_p(
                            p, r, safe_max, scale_log2, p_ready, st, tP, b64, t64, head, half, block_64
                        )
                        running_sum = self._accumulate_row_sum_32(r, running_sum * acc_scale)
            else:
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
                    self.pair_bar[pair_idx].sync(skip_fence="both", reason=BOTH_FENCES_COVERED)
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
                    p_ready = self._exp_and_store_p(
                        p, r_hi, safe_max, scale_log2, p_ready, st, tP, b64, t64, head, half, 2 * group + 1
                    )
                    running_sum = self._accumulate_row_sum_32(r_hi, running_sum * acc_scale)
                    p_ready = self._exp_and_store_p(
                        p, r_lo, safe_max, scale_log2, p_ready, st, tP, b64, t64, head, half, 2 * group
                    )
                    running_sum = self._accumulate_row_sum_32(r_lo, running_sum)
                    self.pair_bar[pair_idx].sync(skip_fence="both", reason=BOTH_FENCES_COVERED)

            with final_stats.produce(skip_fence="both", reason=BOTH_FENCES_COVERED) as f:
                data = f.view(write=True)
                data[row, half + 1] = running_sum
                if half == 0:
                    data[row, 0] = running_max
            work.advance()
        return s, bitmask, p_ready, stats, final_stats, work

    # -------------------------------------------------------------------------
    # Correction / epilogue role (warps 4-7): rescale O, merge sink, store O/LSE
    # -------------------------------------------------------------------------

    @role(range(4, 8), regs=128)
    @cute.jit
    def correction(
        self,
        p: Mla1CtaParams,
        *,
        stats: Consumer,
        final_stats: Consumer,
        o: Consumer,
        work: WorkCursor,
        tmem: Tmem,
        me: Local,
    ):
        """Correction/epilogue role: rescale TMEM ``O``, merge sink into ``LSE``, store ``O``/``O_lo``."""
        tid = me.tmem_row
        row, half = tid % 64, tid // 64
        head = row
        tiles = [cute.make_tensor(tmem.ptr("O", k), p.o_layout)[(None, None), 0, 0] for k in range(2)]
        atom_ld = cute.make_copy_atom(tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(32)), Float32)
        atom_st = cute.make_copy_atom(tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(32)), Float32)
        ld = tcgen05.make_tmem_copy(atom_ld, tiles[0]).get_slice(tid)
        st = tcgen05.make_tmem_copy(atom_st, tiles[0]).get_slice(tid)
        src = [ld.partition_S(tile) for tile in tiles]
        dst = [st.partition_D(tile) for tile in tiles]
        r_shape = ld.partition_D(cute.make_identity_tensor(tiles[0].shape))[None, None, 0].shape
        epochs = p.indices.shape[2] // 128 if const_expr(self.store_p) else p.indices.shape[2] // 64

        while work.valid:
            token, _, batch = work.item
            b64, t64, h64 = Int64(batch), Int64(token), Int64(head)
            with stats.consume():  # Nothing precedes the first PV.
                pass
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
            row_max_nat = raw_max * p.scale
            has_keys = denom > 0.0
            correction = Float32(1.0)
            sink_nat = -Float32.inf
            if const_expr(self.has_sink):
                if head < self.nheads:
                    sink_nat = Float32(p.sink[h64])
                if has_keys:
                    if sink_nat == Float32.inf:
                        correction = Float32(0.0)
                        denom = Float32(1.0)
                        row_max_nat = Float32.inf
                    elif sink_nat > row_max_nat:
                        correction = cute.math.exp2((row_max_nat - sink_nat) * math.log2(math.e), fastmath=True)
                        denom = denom * correction + 1.0
                        row_max_nat = sink_nat
                    elif sink_nat != -Float32.inf:
                        denom += cute.math.exp2((sink_nat - row_max_nat) * math.log2(math.e), fastmath=True)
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
                with o.consume(split):
                    tmem.access("O", split, read=True)
                    for chunk in cutlass.range_constexpr(4):
                        tile = src[split][None, None, chunk]
                        r = cute.make_rmem_tensor(r_shape, Float32)
                        cute.copy(ld, tile, r)
                        if head < self.nheads:
                            rflat = cute.make_tensor(r.iterator, cute.make_layout(32))
                            scaled = rflat.load() * scale
                            hi = scaled.to(BFloat16)
                            col_chunk = split * 8 + half * 4 + chunk
                            out = cute.local_tile(p.out[b64, t64, h64, None], (32,), (col_chunk,))
                            out.store(hi)
                            if const_expr(self.store_o_lo):
                                lo = cute.local_tile(p.o_lo[b64, t64, h64, None], (32,), (col_chunk,))
                                lo.store((scaled - hi.to(Float32)).to(BFloat16))
            work.advance()
        return stats, final_stats, o, work


@jit_cache
def compile_sparse_mla_fwd_1cta(op: SparseMlaFwd1CtaKernel):
    """Compile once per protocol, not per batch, sequence length, or gather length."""
    target = get_compile_target()
    b, sq, sk = cute.sym_int(), cute.sym_int(), cute.sym_int()
    top_k = cute.sym_int(divisibility=128)
    h = op.nheads

    def aligned(shape):
        return make_fake_strided_tensor(BFloat16, shape, stride_divisibility=8)

    qo, kv = (b, sq, h, 512), (b, sk, 1, 512)
    cu = make_fake_compact_tensor(Int32, (cute.sym_int(),), assumed_align=4) if op.varlen else None
    return compile_tvm_ffi(
        op,
        aligned(qo),
        aligned(kv),
        make_fake_strided_tensor(op.index_dtype, (b, sq, top_k)),
        aligned((b, sq, h, 64)) if op.has_rope else None,
        aligned((b, sk, 1, 64)) if op.has_rope else None,
        cu,
        cu,
        make_fake_strided_tensor(op.sink_dtype, (h,), contiguous_dim=None) if op.has_sink else None,
        aligned(qo),
        make_fake_strided_tensor(Float32, (b, sq, h)),
        aligned((b, sq, h, top_k)) if op.store_p else None,
        make_fake_strided_tensor(Float32, (b, sq, cute.sym_int(), h)) if op.store_p else None,
        aligned(qo) if op.store_o_lo else None,
        make_fake_strided_tensor(Float32, (b, sq, h)) if op.store_bwd_stats else None,
        make_fake_strided_tensor(Float32, (b, sq, h)) if op.store_bwd_stats else None,
        Float32(1.0),
        name="sparse_mla_fwd_1cta",
        opt_level=3,
        gpu_arch=target.gpu_arch,
    )


def sparse_mla_fwd_1cta(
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Return ``(O, LSE, P, row_max, O_lo)`` for 1-CTA shared-KV sparse MLA (``1 <= H <= 64``).

    Matches the :func:`sparse_mla_fwd` API contract, additionally accepting ``int32`` or ``int64``
    ``kv_indices``. See :class:`SparseMlaFwd1CtaKernel` for the 64-key single-gather protocol.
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
        max_heads=64,
        allow_int64_indices=True,
        fn_name="sparse_mla_fwd_1cta",
    )
    if empty:
        return result
    out, lse, p, maxima, o_lo = result
    target = detect_compile_target(q_latent.device.index)
    sink_type = None if attention_sink is None else cute_dtype(attention_sink.dtype).cute_type
    idx_type = Int32 if kv_indices.dtype == torch.int32 else Int64
    build_kwargs = {"index_dtype": idx_type, "checked": checked}
    if bwd_max is not None:
        build_kwargs["store_bwd_stats"] = True
    op = SparseMlaFwd1CtaKernel.get_or_build(
        h,
        q_rope is not None,
        causal,
        varlen,
        save,
        low,
        sink_type,
        **build_kwargs,
    )
    with compile_target_scope(target):
        kernel = compile_sparse_mla_fwd_1cta(op)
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
        )
    return result
