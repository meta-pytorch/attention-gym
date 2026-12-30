"""Blackwell SM100-family ``tcgen05`` descriptor encoders, TMEM copy, and ``.ws`` MMA helpers.

Pure PTX ISA helpers for kernels that issue inline ``tcgen05.mma`` / ``tcgen05.cp`` instructions
without depending on warpdrive roles, channels, or a model's tensor layout:

- :func:`instr_desc` / :func:`mma_op_to_idesc` pack the 32-bit UMMA instruction descriptor.
- :func:`smem_layout_type`, :func:`make_smem_desc_base`, :func:`smem_desc_start`, and
  :func:`smem_desc` pack the 64-bit shared-memory matrix descriptor (version 1).
- :func:`utccp_128x256b` copies a K-major ``(128, K)`` SMEM view into TMEM via
  ``tcgen05.cp.cta_group::{1,2}.128x256b``.
- :func:`umma_ws_ts` / :func:`umma_ws_ss` issue ``tcgen05.mma.ws.cta_group::1.kind::f16`` tiles
  (CuTeDSL 4.8 ``tcgen05.mma`` does not expose the weight-stationary ``.ws`` qualifier).
"""

from __future__ import annotations

from enum import IntEnum

import cutlass
from cutlass import Boolean, Int32, Int64, const_expr, cute
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import tcgen05


class Major(IntEnum):
    """Operand majorness bit for ``tcgen05`` descriptors (0 = K-major, 1 = MN-major)."""

    K = 0
    MN = 1


class SmemLayoutType(IntEnum):
    """``tcgen05`` shared-memory matrix descriptor swizzle modes (bits ``[61, 64)``)."""

    SWIZZLE_NONE = 0
    SWIZZLE_128B_BASE32B = 1
    SWIZZLE_128B = 2
    SWIZZLE_64B = 4
    SWIZZLE_32B = 6


SWIZZLE_NONE = int(SmemLayoutType.SWIZZLE_NONE)
SWIZZLE_128B_BASE32B = int(SmemLayoutType.SWIZZLE_128B_BASE32B)
SWIZZLE_128B = int(SmemLayoutType.SWIZZLE_128B)
SWIZZLE_64B = int(SmemLayoutType.SWIZZLE_64B)
SWIZZLE_32B = int(SmemLayoutType.SWIZZLE_32B)

_INPUT_FORMAT = {cutlass.Float16: 0, cutlass.BFloat16: 1, cutlass.Float32: 2}
_OUTPUT_FORMAT = {cutlass.Float16: 0, cutlass.Float32: 1}


def i64_to_u32x2(val: int) -> tuple[int, int]:
    """Split a 64-bit integer descriptor into ``(lo32, hi32)``."""
    return val & 0xFFFF_FFFF, (val >> 32) & 0xFFFF_FFFF


def instr_desc(
    c_dtype,
    a_dtype,
    b_dtype,
    *,
    m: int,
    n: int,
    a_mn_major: bool = False,
    b_mn_major: bool = False,
    b_negate: bool = False,
) -> int:
    """Pack the 32-bit ``tcgen05.mma`` instruction descriptor (``.kind::f16`` / ``.kind::tf32``).

    Bits: ``[4, 6)`` D format, ``[7, 10)`` A format, ``[10, 13)`` B format, ``14`` negate B,
    ``15/16`` A/B MN-major, ``[17, 23)`` ``N >> 3``, ``[24, 29)`` ``M >> 4`` (PTX ISA,
    "Instruction descriptor").
    """
    if m % 16 or n % 8 or not (64 <= m <= 256) or not (8 <= n <= 256):
        raise ValueError(f"unsupported tcgen05 tile M={m}, N={n}")
    return (
        _OUTPUT_FORMAT[c_dtype] << 4
        | _INPUT_FORMAT[a_dtype] << 7
        | _INPUT_FORMAT[b_dtype] << 10
        | int(b_negate) << 14
        | int(a_mn_major) << 15
        | int(b_mn_major) << 16
        | (n >> 3) << 17
        | (m >> 4) << 24
    )


def mma_op_to_idesc(op: tcgen05.mma.MmaOp) -> int:
    """Pack the 32-bit Blackwell UMMA instruction descriptor from a CuTeDSL ``MmaOp``."""
    m, n = op.shape_mnk[0], op.shape_mnk[1]
    return instr_desc(
        op.acc_dtype,
        op.a_dtype,
        op.b_dtype,
        m=m,
        n=n,
        a_mn_major=op.a_major_mode != cute.nvgpu.OperandMajorMode.K,
        b_mn_major=op.b_major_mode != cute.nvgpu.OperandMajorMode.K,
    )


def smem_layout_type(swizzle: cute.Swizzle) -> SmemLayoutType:
    """Map a CuTe SMEM swizzle atom to its Blackwell UMMA descriptor layout code."""
    bits, base, shift = swizzle.num_bits, swizzle.num_base, swizzle.num_shift
    if base == 4 and shift == 3:
        return {
            0: SmemLayoutType.SWIZZLE_NONE,
            1: SmemLayoutType.SWIZZLE_32B,
            2: SmemLayoutType.SWIZZLE_64B,
            3: SmemLayoutType.SWIZZLE_128B,
        }[bits]
    if (bits, base, shift) == (2, 5, 2):
        return SmemLayoutType.SWIZZLE_128B_BASE32B
    raise ValueError(f"Unsupported SMEM swizzle for UMMA descriptor: ({bits}, {base}, {shift})")


def make_smem_desc_base(layout: cute.Layout, swizzle: cute.Swizzle, major: Major) -> int:
    """Pack the 64-bit Blackwell UMMA shared-memory descriptor (excluding start address)."""
    lt = smem_layout_type(swizzle)
    atom_mn = {
        SmemLayoutType.SWIZZLE_NONE: 1,
        SmemLayoutType.SWIZZLE_32B: 2,
        SmemLayoutType.SWIZZLE_64B: 4,
        SmemLayoutType.SWIZZLE_128B: 8,
        SmemLayoutType.SWIZZLE_128B_BASE32B: 8,
    }[lt]
    if major is Major.MN:
        atom_k = 4 if lt is SmemLayoutType.SWIZZLE_128B_BASE32B else 8
        canon = cute.logical_divide(layout, (atom_mn, atom_k))
        sbo = canon.stride[0][1] if lt is SmemLayoutType.SWIZZLE_NONE else canon.stride[1][1]
        lbo = canon.stride[1][1] if lt is SmemLayoutType.SWIZZLE_NONE else canon.stride[0][1]
    else:
        canon = cute.logical_divide(layout, (8, 2))
        sbo, lbo = canon.stride[0][1], canon.stride[1][0]
    desc = ((lbo & 0x3FFF) << 16) | ((sbo & 0x3FFF) << 32) | (1 << 46) | ((int(lt) & 0x7) << 61)
    return desc & 0xFFFF_FFFF_FFFF_FFFF


def smem_desc_start(ptr: cute.Pointer) -> Int32:
    """Encode an SMEM pointer as the 16-byte-shifted descriptor start field."""
    return (ptr.toint() & 0x7FFFF) >> 4


@cute.jit
def smem_desc(addr, leading_byte_offset: cutlass.Constexpr[int], stride_byte_offset, swizzle):
    """Shared-memory matrix descriptor (version 1) for 32-bit shared address ``addr``."""
    static = (leading_byte_offset >> 4) << 16 | (stride_byte_offset >> 4) << 32 | 1 << 46 | swizzle << 61
    return Int64(static) | Int64((Int32(addr) >> 4) & 0x3FFF)


@cute.jit
def utccp_128x256b(
    tmem_addr: Int32,
    tCrB: cute.Tensor,
    sB: cute.Tensor,
    *,
    cta_group: cutlass.Constexpr[int] = 1,
) -> None:
    """Copy a K-major ``(128, K)`` SMEM view into TMEM via ``tcgen05.cp.cta_group::{1,2}.128x256b``."""
    if const_expr(cta_group not in (1, 2)):
        raise ValueError(f"expected cta_group in (1, 2), got {cta_group}")
    desc_base = const_expr(
        make_smem_desc_base(
            cute.recast_layout(128, sB.element_type.width, sB.layout[0]),
            sB.iterator.type.swizzle_type,
            Major.K,
        )
    )
    desc_lo_base, desc_hi = i64_to_u32x2(desc_base)
    num_k = cute.size(tCrB.shape[2])
    offsets = [cute.crd2idx((0, 0, k), tCrB.layout) for k in range(num_k)]
    start_lo = Int32(cute.arch.make_warp_uniform(Int32(desc_lo_base | smem_desc_start(sB[None, None, 0].iterator))))
    tmem_u = Int32(cute.arch.make_warp_uniform(tmem_addr))
    cg = f"cta_group::{cta_group}"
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
                f"tcgen05.cp.{cg}.128x256b [dst + {hex(8 * k)}], desc;\n\t"
                for k in range(num_k)
            )
            + "}\n",
            "r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )


@cute.jit
def umma_ws_ts(
    op: tcgen05.mma.MmaOp,
    acc_addr: Int32,
    a_addr: Int32,
    tCrB: cute.Tensor,
    sB: cute.Tensor,
    accumulate: bool | Boolean,
    k_range: tuple[int, int] | None = None,
) -> None:
    """Issue a ``tcgen05.mma.ws.cta_group::1`` TS tile (A in TMEM, B in SMEM)."""
    idesc = const_expr(mma_op_to_idesc(op))
    b_major = Major.K if const_expr(op.b_major_mode == cute.nvgpu.OperandMajorMode.K) else Major.MN
    desc_base = const_expr(
        make_smem_desc_base(
            cute.recast_layout(128, op.b_dtype.width, sB.layout[0]),
            sB.iterator.type.swizzle_type,
            b_major,
        )
    )
    desc_lo_base, desc_hi = i64_to_u32x2(desc_base)
    num_k = cute.size(tCrB.shape[2])
    ks = list(range(num_k)) if k_range is None else list(range(k_range[0], k_range[1]))
    offsets = [cute.crd2idx((0, 0, k), tCrB.layout) for k in range(num_k)]
    start_lo = Int32(cute.arch.make_warp_uniform(Int32(desc_lo_base | smem_desc_start(sB[None, None, 0].iterator))))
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
def umma_ws_ss(
    op: tcgen05.mma.MmaOp,
    acc_addr: Int32,
    tCrA: cute.Tensor,
    tCrB: cute.Tensor,
    sA: cute.Tensor,
    sB: cute.Tensor,
    accumulate: bool | Boolean,
) -> None:
    """Issue a ``tcgen05.mma.ws.cta_group::1`` SS tile (A and B in SMEM)."""
    idesc = const_expr(mma_op_to_idesc(op))
    a_major = Major.K if const_expr(op.a_major_mode == cute.nvgpu.OperandMajorMode.K) else Major.MN
    b_major = Major.K if const_expr(op.b_major_mode == cute.nvgpu.OperandMajorMode.K) else Major.MN
    base_a = const_expr(
        make_smem_desc_base(
            cute.recast_layout(128, op.a_dtype.width, sA.layout[0]),
            sA.iterator.type.swizzle_type,
            a_major,
        )
    )
    base_b = const_expr(
        make_smem_desc_base(
            cute.recast_layout(128, op.b_dtype.width, sB.layout[0]),
            sB.iterator.type.swizzle_type,
            b_major,
        )
    )
    lo_a_base, hi_a = i64_to_u32x2(base_a)
    lo_b_base, hi_b = i64_to_u32x2(base_b)
    num_k = cute.size(tCrA.shape[2])
    off_a = [cute.crd2idx((0, 0, k), tCrA.layout) for k in range(num_k)]
    off_b = [cute.crd2idx((0, 0, k), tCrB.layout) for k in range(num_k)]
    start_a = Int32(cute.arch.make_warp_uniform(Int32(lo_a_base | smem_desc_start(sA[None, None, 0].iterator))))
    start_b = Int32(cute.arch.make_warp_uniform(Int32(lo_b_base | smem_desc_start(sB[None, None, 0].iterator))))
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
