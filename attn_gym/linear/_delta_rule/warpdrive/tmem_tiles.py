# Copyright (c) 2026 Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Per-warp TMEM tiles and the tcgen05.ld/st that move one whole tile.

A warp's tile of a TMEM region is (column, row): mode 0 walks 32-bit columns and mode 1 the
warp's lanes (``tmem_tile``). A 32-row tile moves with 32x32b, a 16-row tile with 16x256b
(accumulator order, including packed words) or 16x128b (16-bit MMA operands). An M=64 MMA
fragment fills rows 0-15 (``lane_half``); checkpoints, uncoalesced seeds and some restages still
move all 32. Registers follow the instruction's order (``ptx.tmem_ld``).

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
    return warp_tile(tmem.ptr(name), warp, columns, dtype)


@cute.jit
def warp_tile(ptr: cute.Pointer, warp, columns: cutlass.Constexpr[int], dtype: cutlass.Constexpr = Float32):
    """The same warp tile from an annotated TMEM view or a raw region pointer."""
    if cutlass.const_expr(dtype is not Float32):
        ptr = cute.recast_ptr(ptr, dtype=dtype)
    region = cute.make_tensor(ptr, cute.make_layout((columns, 128), stride=(1, 1 << 16)))
    return cute.local_tile(region, (columns, 32), (0, warp))


def lane_half(tile: cute.Tensor, half: int) -> cute.Tensor:
    """Rows ``16 * half`` to ``16 * half + 15`` of a 32-row warp tile: one 16-row ld/st fragment.

    An M=64 MMA writes only half 0; half 1 holds data only for M=128 (``umma.m64_lanes``)."""
    return cute.local_tile(tile, (tile.shape[0], 16), (0, half))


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


def tile_blocks(tile: cute.Tensor, columns) -> tuple[int, str, int, int]:
    """``tile`` moved one instruction per ``columns`` columns (default: all of them): the block
    width, the instruction shape and repetition, and the block count."""
    width = tile.shape[0] if columns is None else columns
    assert tile.shape[0] % width == 0, (tile.shape, columns)
    shape, num = tmem_instruction(width, tile.shape[1], tile.element_type)
    return width, shape, num, tile.shape[0] // width


@cute.jit
def load_tmem(src: cute.Tensor, columns: cutlass.Constexpr = None) -> list:
    """Load the warp tile ``src``, one instruction per ``columns`` columns (default: all of them).

    Returns this lane's registers, block by block. Reading them needs no wait; complete the load
    before a signal lets another thread overwrite ``src`` (see ``ptx.tmem_ld``).
    """
    width, shape, num, blocks = tile_blocks(src, columns)
    vals = []
    for block in cutlass.range_constexpr(blocks):
        tile = cute.local_tile(src, (width, src.shape[1]), (block, 0))
        vals += tmem_ld(shape, num, tile.iterator.toint(), src.element_type)
    return vals


@cute.jit
def load_accumulator_words(src: cute.Tensor) -> list:
    """Read packed words in accumulator order rather than 16-bit MMA operand order.

    KDA backward packs two tokens or values per word. A 16-row tile needs the same
    four-word lane mapping as an FP32 accumulator (16x256b), not 16x128b.
    """
    assert src.element_type is Int32
    shape, num = tmem_instruction(*src.shape, Float32)
    return tmem_ld(shape, num, src.iterator.toint(), Int32)


@cute.jit
def store_tmem(dst: cute.Tensor, vals: list, columns: cutlass.Constexpr = None):
    """Store this lane's registers ``vals`` to the warp tile ``dst``, one instruction per
    ``columns`` columns (default: all of them). Complete the stores with
    ``fence_view_async_tmem_store`` before a reader is signalled."""
    width, shape, num, blocks = tile_blocks(dst, columns)
    per = TMEM_REGS[shape] * num
    assert len(vals) == per * blocks, (len(vals), dst.shape, shape)
    for block in cutlass.range_constexpr(blocks):
        tile = cute.local_tile(dst, (width, dst.shape[1]), (block, 0))
        tmem_st(shape, tile.iterator.toint(), vals[block * per : (block + 1) * per])


@cute.jit
def pack_operand(vals: list, dtype: cutlass.Constexpr) -> list:
    """FP32 registers packed two per word, each even element in the low half (the 16-bit MMA operand)."""
    assert len(vals) % 2 == 0, len(vals)
    return [fp32_to_fp16(vals[2 * i], vals[2 * i + 1], dtype=dtype) for i in range(len(vals) // 2)]


@cute.jit
def store_operand(
    operand: cute.Tensor, vals: list, dtype: cutlass.Constexpr, columns: cutlass.Constexpr = None
) -> list:
    """Store FP32 registers as a 16-bit MMA operand, two values per word: the restaged copy of a
    state tile, in half its columns.

    Each block of ``columns`` state columns (default: all of them) packs and stores its own
    words, so each instruction follows the values it carries. Returns the packed words.
    """
    width, _, _, blocks = tile_blocks(operand, None if columns is None else columns // 2)
    assert len(vals) % blocks == 0, (len(vals), blocks)
    per = len(vals) // blocks
    packed = []
    for block in cutlass.range_constexpr(blocks):
        words = pack_operand(vals[block * per : (block + 1) * per], dtype)
        store_tmem(cute.local_tile(operand, (width, operand.shape[1]), (block, 0)), words)
        packed += words
    return packed
