# Copyright (c) 2026 Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Per-warp TMEM tiles and the tcgen05.ld/st that move one whole tile.

A warp's tile of a TMEM region is (column, row): mode 0 walks 32-bit columns and mode 1 the
warp's lanes (``tmem_tile``). A 32-row tile moves with 32x32b, a 16-row tile with 16x256b
(FP32) or 16x128b (packed 16-bit operands). An M=64 MMA fragment fills rows 0-15;
checkpoints, uncoalesced seeds and some restages still move all 32.
Registers follow the instruction's order (``ptx.tmem_ld``).

``load_tmem`` and ``store_tmem`` lower through the inline-PTX wrappers. The seeds store
through CuTe copy atoms instead (``state_seed.seed_store``), choosing the same instruction:
both forms are measured. In the register-capped recurrence roles the atom's intrinsic let LLVM
rematerialize addresses and reorder fragments, which moved ptxas scheduling and cost 0.5% on
long d_v 128 KDA prefill; at the seeds the atom was faster.
"""

import cutlass
from cutlass import Float32, Int32, cute

from .ptx import TMEM_REGS, fp32_to_fp16, tmem_ld, tmem_st


@cute.jit
def tmem_tile(tmem, name: str, warp, columns: cutlass.Constexpr[int], dtype: cutlass.Constexpr = Float32):
    """This warp's (column, row) tile of region ``name`` as ``dtype`` (32-bit) words.

    ``warp`` selects the 32-lane subpartition, the warp's index modulo 4. A warp-uniform value
    (``me.warp % 4``) keeps the address in a uniform register, but equals the subpartition only
    in a warpgroup-aligned role; ``me.tmem_row // 32`` is right in any role.
    """
    ptr = tmem.ptr(name)
    if cutlass.const_expr(dtype is not Float32):
        ptr = cute.recast_ptr(ptr, dtype=dtype)
    region = cute.make_tensor(ptr, cute.make_layout((columns, 128), stride=(1, 1 << 16)))
    return cute.local_tile(region, (columns, 32), (0, warp))


def tmem_instruction(columns: int, rows: int, dtype) -> tuple[str, int]:
    """The tcgen05.ld/st shape and repetition that move a (columns, rows) warp tile of ``dtype``."""
    assert dtype.width == 32, dtype
    if rows == 32:
        shape = "32x32b"
    else:
        assert rows == 16, rows
        assert dtype in (Int32, Float32), dtype
        shape = "16x128b" if dtype is Int32 else "16x256b"
    regs = columns * rows // 32
    assert regs % TMEM_REGS[shape] == 0, (columns, rows, shape)
    return shape, regs // TMEM_REGS[shape]


@cute.jit
def load_tmem(src: cute.Tensor) -> list:
    """Load the warp tile ``src`` in one instruction; returns this lane's registers.

    Reading them needs no wait; complete the load before a signal lets another thread
    overwrite ``src`` (see ``ptx.tmem_ld``).
    """
    shape, num = tmem_instruction(*src.shape, src.element_type)
    return tmem_ld(shape, num, src.iterator.toint(), src.element_type)


@cute.jit
def store_tmem(dst: cute.Tensor, vals: list):
    """Store this lane's registers ``vals`` to the warp tile ``dst`` in one instruction.
    Complete it with ``fence_view_async_tmem_store`` before a reader is signalled."""
    shape, num = tmem_instruction(*dst.shape, dst.element_type)
    assert len(vals) == TMEM_REGS[shape] * num, (len(vals), dst.shape, shape)
    tmem_st(shape, dst.iterator.toint(), vals)


@cute.jit
def pack_operand(vals: list, dtype: cutlass.Constexpr) -> list:
    """FP32 registers packed two per word, each even element in the low half (the 16-bit MMA operand)."""
    assert len(vals) % 2 == 0, len(vals)
    return [fp32_to_fp16(vals[2 * i], vals[2 * i + 1], dtype=dtype) for i in range(len(vals) // 2)]
