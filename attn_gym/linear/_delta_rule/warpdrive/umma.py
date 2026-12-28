# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
#
# Derived from cudnn-frontend v1.30.0 (python/cudnn/linear_attention/frost/tile_dsl/handles.py and
# mma.py), rewritten by Attention Gym in 2026 on CuTeDSL 4.6.2 APIs: the instruction and shared
# memory descriptors are packed here from the PTX ISA bitfields and tcgen05.mma is inline PTX.

"""Hand-built tcgen05 MMA issue for the warpdrive kernels.

The warpdrive kernels address their SMEM operands as 128-byte (or 32-byte) swizzled boxes and their
TMEM operands as raw column offsets, and step the descriptors per K block themselves. This module
keeps that geometry: ``MmaDesc`` holds one GEMM's static shape and per-K-step descriptor advance,
``smem_desc`` packs a shared-memory matrix descriptor, ``instr_desc`` the 32-bit instruction
descriptor, and ``mma_ss``/``mma_ts_step`` issue the K loop from an elected lane. Completion is
the caller's ``tcgen05.commit`` (a warpdrive ``Umma`` channel signal).
"""

from dataclasses import dataclass

import cutlass
from cutlass import Int32, Int64, cute
from cutlass._mlir.dialects import llvm, nvvm
from cutlass.cutlass_dsl import CuTeDSL

from attn_gym.warpdrive.compat import inline_ptx

from .ptx import elect_sync

# tcgen05 shared-memory descriptor swizzle modes (bits [61, 64)).
SWIZZLE_NONE = 0
SWIZZLE_128B = 2
SWIZZLE_32B = 6
# 128-byte swizzle with 32-byte atomicity (Swizzle<2,5,2>: 4 rows x 128 B atoms), the layout
# MN-major ``.kind::tf32`` operands require.
SWIZZLE_128B_BASE32B = 1

# ``Float32`` stands for a tf32 operand of ``.kind::tf32``.
_INPUT_FORMAT = {cutlass.Float16: 0, cutlass.BFloat16: 1, cutlass.Float32: 2}
_OUTPUT_FORMAT = {cutlass.Float16: 0, cutlass.Float32: 1}


def instr_desc(
    c_dtype,
    a_dtype,
    b_dtype,
    *,
    m: int,
    n: int,
    a_mn_major: bool = False,
    b_mn_major=False,
    b_negate: bool = False,
) -> int:
    """``.kind::f16`` (or, for ``Float32`` operands, ``.kind::tf32``) instruction descriptor:
    dense, no saturation, B optionally negated.

    Bits: [4, 6) D format, [7, 10) A format, [10, 13) B format, 14 negate B, 15/16 A/B
    MN-major, [17, 23) N >> 3, [24, 29) M >> 4 (PTX ISA, "Instruction descriptor")."""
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


@cute.jit
def smem_desc(addr, leading_byte_offset: cutlass.Constexpr[int], stride_byte_offset, swizzle):
    """Shared-memory matrix descriptor (version 1) for 32-bit shared address ``addr``.

    Bits: [0, 14) address >> 4, [16, 30) leading byte offset >> 4, [32, 46) stride byte offset
    >> 4, [46, 49) version 1, [61, 64) swizzle (PTX ISA, "Shared memory descriptor")."""
    static = (leading_byte_offset >> 4) << 16 | (stride_byte_offset >> 4) << 32 | 1 << 46 | swizzle << 61
    return Int64(static) | Int64((Int32(addr) >> 4) & 0x3FFF)


@cute.jit
def desc_opaque(value):
    """Identity ``mov.b64`` so LLVM cannot reassociate a descriptor base into per-K-step
    64-bit literals (the upstream kernels' schedule depends on it)."""
    return inline_ptx("mov.b64 $0, $1;", write_only_types=[Int64], read_only_args=[value])


def _box_offset(k, intra: int, per_box: int, box: int):
    """Descriptor advance (16-byte units) of K step ``k``: ``intra`` bytes per step inside
    a swizzle box of ``per_box`` steps, ``box`` bytes per box. Only K-major operands cross
    boxes, whose 32/64/128-byte rows hold a power of two steps."""
    assert intra % 16 == 0 and box % 16 == 0
    if box == intra * per_box:
        return k * (intra >> 4)
    assert per_box > 0 and per_box & (per_box - 1) == 0
    offset = (k & (per_box - 1)) * (intra >> 4)
    return offset + (k >> (per_box.bit_length() - 1)) * (box >> 4)


@dataclass(frozen=True)
class MmaDesc:
    """Static geometry of one tcgen05 MMA and its per-K-step operand advance.

    ``atranspose``/``btranspose`` select MN-major operands; ``k_subtile`` is the K extent of one
    swizzle box (the whole K for MN-major operands). Strides are in bytes; descriptor offsets
    are in 16-byte units for both static and dynamic K steps."""

    M: int
    N: int
    K: int
    bpe_a: int
    bpe_b: int
    idesc: int
    tile_k_hw: int = 16
    btranspose: bool = False
    atranspose: bool = False
    k_subtile: int = -1

    def __post_init__(self):
        if self.k_subtile < 0:
            if self.btranspose:
                ks = self.K
            elif (self.K * self.bpe_a) % 128 == 0:
                ks = 128 // self.bpe_a
            else:
                ks = 64 // self.bpe_a
            object.__setattr__(self, "k_subtile", ks)

    @property
    def num_k_steps(self) -> int:
        return self.K // self.tile_k_hw

    @property
    def steps_per_subtile(self) -> int:
        return self.k_subtile // self.tile_k_hw

    @property
    def num_subtiles(self) -> int:
        return self.num_k_steps // self.steps_per_subtile

    @staticmethod
    def _swizzle_bytes(inner_bytes: int) -> int:
        if inner_bytes % 128 == 0:
            return 128
        if inner_bytes % 64 == 0:
            return 64
        return 32

    @property
    def swz_a_bytes(self) -> int:
        return self._swizzle_bytes((self.M if self.atranspose else self.K) * self.bpe_a)

    @property
    def swz_b_bytes(self) -> int:
        return self._swizzle_bytes((self.N if self.btranspose else self.K) * self.bpe_b)

    @property
    def smem_advance_A_intra(self) -> int:
        if self.atranspose:
            return self.tile_k_hw * self.swz_a_bytes
        return self.tile_k_hw * self.bpe_a

    @property
    def smem_advance_B_intra(self) -> int:
        if self.btranspose:
            return self.tile_k_hw * self.swz_b_bytes
        return self.tile_k_hw * self.bpe_b

    @property
    def smem_subtile_A(self) -> int:
        return self.K * self.swz_a_bytes if self.atranspose else self.swz_a_bytes * self.M

    @property
    def smem_subtile_B(self) -> int:
        return self.K * self.swz_b_bytes if self.btranspose else self.swz_b_bytes * self.N

    @property
    def sps_A(self) -> int:
        if self.atranspose:
            return self.K // self.tile_k_hw
        return (self.swz_a_bytes // self.bpe_a) // self.tile_k_hw

    @property
    def sps_B(self) -> int:
        if self.btranspose:
            return self.K // self.tile_k_hw
        return (self.swz_b_bytes // self.bpe_b) // self.tile_k_hw

    def smem_offset_A(self, k):
        return _box_offset(k, self.smem_advance_A_intra, self.sps_A, self.smem_subtile_A)

    def smem_offset_B(self, k):
        return _box_offset(k, self.smem_advance_B_intra, self.sps_B, self.smem_subtile_B)

    @property
    def tmem_advance_A(self) -> int:
        """TMEM columns per K step of a 16-bit TMEM A operand (two values per column)."""
        return self.tile_k_hw * self.bpe_a // 4


def m64_lanes(warp: int) -> range:
    """An M=64 MMA uses the low 16 TMEM lanes of each 32-lane subpartition."""
    start = 32 * (warp % 4)
    return range(start, start + 16)


def _mma_lanes(rows: int) -> tuple[range, ...]:
    if rows == 128:
        return (range(128),)
    if rows == 64:
        return tuple(m64_lanes(partition) for partition in range(4))
    raise ValueError(f"unsupported MMA row count {rows}")


def mma_tmem_access(tmem, name: str, rows: int, *, slot: int = 0, **access):
    """Record one dense single-CTA MMA operand, including the disjoint M=64 lane ranges."""
    for lanes in _mma_lanes(rows):
        tmem.access(name, slot, by="umma", lanes=lanes, **access)


def mma_tmem_view(tmem, name: str, rows: int, **access):
    """As mma_tmem_access, but project the operand's pointer at the instruction using it."""
    first, *rest = _mma_lanes(rows)
    for lanes in rest:
        tmem.access(name, by="umma", lanes=lanes, **access)
    return tmem.view(name, by="umma", lanes=first, **access)


@cute.jit
def _mma_ss_ptx(tmem_d, desc_a, desc_b, idesc: cutlass.Constexpr[int], accumulate):
    inline_ptx(
        "{ .reg .pred p; setp.ne.b32 p, $4, 0; tcgen05.mma.cta_group::1.kind::f16 [$0], $1, $2, $3, p; }",
        read_only_args=[Int32(tmem_d), desc_a, desc_b, Int32(idesc), Int32(accumulate)],
    )


@cute.jit
def _mma_ts_ptx(tmem_d, tmem_a, desc_b, idesc: cutlass.Constexpr[int], accumulate):
    inline_ptx(
        "{ .reg .pred p; setp.ne.b32 p, $4, 0; tcgen05.mma.cta_group::1.kind::f16 [$0], [$1], $2, $3, p; }",
        read_only_args=[Int32(tmem_d), Int32(tmem_a), desc_b, Int32(idesc), Int32(accumulate)],
    )


@cute.jit
def mma_ss(
    desc: cutlass.Constexpr,
    desc_a_base,
    desc_b_base,
    tmem_d,
    accumulate,
    k_start: cutlass.Constexpr[int] = 0,
    k_count: cutlass.Constexpr = None,
):
    """Issue ``k_count`` K steps of an SMEM x SMEM MMA into TMEM column address ``tmem_d``.

    ``accumulate`` applies to the first step; later steps always accumulate."""
    k_count = desc.num_k_steps if cutlass.const_expr(k_count is None) else k_count
    for kk in cutlass.range_constexpr(k_count):
        k = k_start + kk
        inc_a = desc.smem_offset_A(k)
        inc_b = desc.smem_offset_B(k)
        acc = accumulate if cutlass.const_expr(kk == 0) else cutlass.Boolean(True)
        if elect_sync():
            _mma_ss_ptx(tmem_d, desc_a_base + inc_a, desc_b_base + inc_b, desc.idesc, acc)


@cute.jit
def mma_ts_step(desc: cutlass.Constexpr, tmem_a, desc_b_base, tmem_d, k: cutlass.Constexpr[int], accumulate):
    """Issue K step ``k`` of a TMEM x SMEM MMA (16-bit A at TMEM column address ``tmem_a``)."""
    inc_b = (desc.smem_advance_B_intra * k) >> 4
    if elect_sync():
        _mma_ts_ptx(tmem_d, tmem_a + k * desc.tmem_advance_A, desc_b_base + inc_b, desc.idesc, accumulate)


@cute.jit
def mma_ts(desc: cutlass.Constexpr, tmem_a, desc_b_base, tmem_d, accumulate):
    """Issue every K step of a TMEM x SMEM MMA (16-bit A at TMEM column address ``tmem_a``),
    stepping the B descriptor across its swizzle boxes. ``accumulate`` applies to the first
    step; later steps always accumulate."""
    for k in cutlass.range_constexpr(desc.num_k_steps):
        inc_b = desc.smem_offset_B(k)
        acc = accumulate if cutlass.const_expr(k == 0) else cutlass.Boolean(True)
        if elect_sync():
            _mma_ts_ptx(tmem_d, tmem_a + k * desc.tmem_advance_A, desc_b_base + inc_b, desc.idesc, acc)


@cute.jit
def _tmem_ptr(addr):
    return llvm.inttoptr(llvm.PointerType.get(6), Int32(addr).ir_value())


@cute.jit
def mma_ts_op(
    desc: cutlass.Constexpr,
    tmem_a,
    desc_b_base,
    tmem_d,
    k: cutlass.Constexpr[int],
    accumulate,
    issue,
):
    """``mma_ts_step`` issued through the NVVM ``tcgen05.mma`` op (the upstream wrapper's
    lowering) from the lanes where ``issue`` holds (an ``elect_sync()`` taken once at role
    entry): a constant ``accumulate`` folds into the instruction's predicate instead of a
    per-MMA ``setp``."""
    inc_b = (desc.smem_advance_B_intra * k) >> 4
    if issue:
        nvvm.tcgen05_mma(
            nvvm.Tcgen05MMAKind.F16,
            nvvm.CTAGroupKind.CTA_1,
            _tmem_ptr(tmem_d),
            _tmem_ptr(tmem_a + k * desc.tmem_advance_A),
            Int64(desc_b_base + inc_b).ir_value(),
            Int32(desc.idesc).ir_value(),
            cutlass.Boolean(accumulate).ir_value(),
        )


def compact_bprop(rows: int, width: int) -> bool:
    """Roll the 128 × 128 state loops on Rubin, not the short chunk products.

    On SM107 with CuTeDSL 4.8, nearly half the warp samples in both backward kernels
    had no instruction ready (BF16, 1 × 2048 × 208 heads, 36c56c4b). KDA's state
    products span one head dimension in M and reduce over the other in K. Keep
    rectangular states unrolled until measured separately.
    """
    if rows != 128 or width != 128:
        return False
    # The compiler target can differ from the device tracing the kernel.
    arch = CuTeDSL._get_dsl().get_arch_enum()
    return (arch.major, arch.minor) == (10, 7)


@cute.jit
def _mma_ss_op_step(desc: cutlass.Constexpr, desc_a, desc_b, tmem_d, acc, issue):
    if issue:
        nvvm.tcgen05_mma(
            nvvm.Tcgen05MMAKind.F16,
            nvvm.CTAGroupKind.CTA_1,
            _tmem_ptr(tmem_d),
            Int64(desc_a).ir_value(),
            Int64(desc_b).ir_value(),
            Int32(desc.idesc).ir_value(),
            cutlass.Boolean(acc).ir_value(),
        )


@cute.jit
def mma_ss_op(desc: cutlass.Constexpr, desc_a_base, desc_b_base, tmem_d, accumulate, issue):
    """``mma_ss`` (every K step) issued through the NVVM ``tcgen05.mma`` op, the upstream
    wrapper's lowering, from the lanes where ``issue`` holds (an ``elect_sync()`` taken once at
    role entry). In the unrolled loop, constant accumulation flags fold into the instruction's
    predicate. The rolled loop computes the flag from the K step instead."""
    if cutlass.const_expr(compact_bprop(desc.M, desc.K)):
        for k in cutlass.range(desc.num_k_steps, unroll=1):
            inc_a = desc.smem_offset_A(k)
            inc_b = desc.smem_offset_B(k)
            acc = cutlass.Boolean(accumulate) or k > 0
            _mma_ss_op_step(desc, desc_a_base + Int64(inc_a), desc_b_base + Int64(inc_b), tmem_d, acc, issue)
        return
    for k in cutlass.range_constexpr(desc.num_k_steps):
        inc_a = desc.smem_offset_A(k)
        inc_b = desc.smem_offset_B(k)
        acc = accumulate if cutlass.const_expr(k == 0) else cutlass.Boolean(True)
        _mma_ss_op_step(desc, desc_a_base + inc_a, desc_b_base + inc_b, tmem_d, acc, issue)


@cute.jit
def mma_ts_all_op(desc: cutlass.Constexpr, tmem_a, desc_b_base, tmem_d, accumulate, issue):
    """Every K step of a TMEM x SMEM MMA through ``mma_ts_op``, stepping the B descriptor
    across its swizzle boxes. Only the first step uses the caller's accumulation flag."""
    if cutlass.const_expr(compact_bprop(desc.M, desc.K)):
        for k in cutlass.range(desc.num_k_steps, unroll=1):
            inc_b = desc.smem_offset_B(k)
            acc = cutlass.Boolean(accumulate) or k > 0
            mma_ts_op(desc, tmem_a + k * desc.tmem_advance_A, desc_b_base + Int64(inc_b), tmem_d, 0, acc, issue)
        return
    for k in cutlass.range_constexpr(desc.num_k_steps):
        acc = accumulate if cutlass.const_expr(k == 0) else cutlass.Boolean(True)
        mma_ts_op(desc, tmem_a + k * desc.tmem_advance_A, desc_b_base + desc.smem_offset_B(k), tmem_d, 0, acc, issue)


@cute.jit
def mma_ss_tf32_op(
    idesc: cutlass.Constexpr[int],
    desc_a_base,
    desc_b_base,
    a_step: cutlass.Constexpr[int],
    b_step: cutlass.Constexpr[int],
    k_steps: cutlass.Constexpr[int],
    tmem_d,
    accumulate,
    issue,
):
    """``k_steps`` K = 8 steps of an SMEM x SMEM ``.kind::tf32`` MMA, advancing the A and B
    descriptors ``a_step`` / ``b_step`` bytes per step, from the lanes where ``issue`` holds.
    ``accumulate`` applies to the first step; later steps always accumulate."""
    for k in cutlass.range_constexpr(k_steps):
        acc = accumulate if cutlass.const_expr(k == 0) else cutlass.Boolean(True)
        if issue:
            nvvm.tcgen05_mma(
                nvvm.Tcgen05MMAKind.TF32,
                nvvm.CTAGroupKind.CTA_1,
                _tmem_ptr(tmem_d),
                Int64(desc_a_base + ((k * a_step) >> 4)).ir_value(),
                Int64(desc_b_base + ((k * b_step) >> 4)).ir_value(),
                Int32(idesc).ir_value(),
                cutlass.Boolean(acc).ir_value(),
            )


@cute.jit
def mma_ts_tf32_op(idesc: cutlass.Constexpr[int], tmem_a, desc_b, tmem_d, accumulate, issue):
    """Issue two K=8 TF32 MMA steps. A occupies one TMEM column per K; B is a 16 x 16
    K-major tile in shared memory, with its second K block 256 bytes after the first.
    ``accumulate`` controls whether the first step adds to D; the second always does."""
    for k in cutlass.range_constexpr(2):
        acc = accumulate if cutlass.const_expr(k == 0) else cutlass.Boolean(True)
        if issue:
            nvvm.tcgen05_mma(
                nvvm.Tcgen05MMAKind.TF32,
                nvvm.CTAGroupKind.CTA_1,
                _tmem_ptr(tmem_d),
                _tmem_ptr(tmem_a + 8 * k),
                Int64(desc_b + ((256 * k) >> 4)).ir_value(),
                Int32(idesc).ir_value(),
                cutlass.Boolean(acc).ir_value(),
            )
