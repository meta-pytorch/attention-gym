# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Derived from cudnn-frontend v1.30.0 (python/cudnn/linear_attention/frost/kernel/
# gdn_prefill_f16.py, kda_prefill_f16.py and kda_prep_prefill_f16.py), rewritten by
# Attention Gym in 2026 for the warpdrive GDN and KDA forwards.

"""Per-warp fragments for seeding the GDN and KDA TMEM state.

``seed_gdn`` and ``seed_kda`` coalesce loads from FP32 pools with 16-byte-aligned
rows: four lanes read 32 contiguous bytes, one sector when the row is 32-byte aligned.
Other pools load one state row per lane.

``row`` in both seeds is this lane's value row. Coalesced loads use only its warp
block index ``row // (d_v // 4)``: each warp covers ``d_v // 4`` consecutive rows
starting at ``v_offset + warp * (d_v // 4)``, with ``v_offset`` a multiple of ``d_v``.
For a 64-wide value tile the row indices wrap modulo 16 within each warp. Coalesced
stores leave TMEM lanes 16-31 unwritten: M=64 MMAs read only lanes 0-15 and state
writeback masks out invalid rows.

TMEM tiles are (key column, value row), transposed from the global state. The
store atom's source partition gives the register order for the global loads and
KDA's per-column decay factors.
"""

import cutlass
from cutlass import Float32, Int32, cute
from cutlass.cute.nvgpu import tcgen05

from .kda_common import load_state, warp_arrive
from .ptx import fmul2, fp32_to_fp16, ld_global_v, ld_shared_f32, opaque_f32_zero


def coalesces_seed(dtype, align: int) -> bool:
    """Use paired loads across adjacent lanes for FP32 rows aligned to at least 16 bytes."""
    return align >= 16 and dtype is Float32


@cute.jit
def warp_state(ptr, warp, columns: cutlass.Constexpr[int]):
    """This warp's (column, row) slice of a TMEM region, in 32-bit words."""
    state = cute.make_tensor(ptr, cute.make_layout((columns, 128), stride=(1, 1 << 16)))
    return cute.local_tile(state, (columns, 32), (0, warp))


@cute.jit
def seed_store(
    dst: cute.Tensor, shape: cutlass.Constexpr[tuple[int, int]]
) -> tuple[cute.ThrCopy, cute.Tensor, cute.Tensor]:
    """Partition TMEM and its (column, row) coordinates by the same warp store.

    Both partitions are indexed by (fragment, key tile, value tile). The source
    fragment gives this lane's coordinates in register order.

    Tile the atom over its own 32 threads, not across four warps as ``make_tmem_copy``
    would. The 16-row stores can then target just rows 0-15 for a 64-wide value tile.
    """
    columns, rows = shape
    dtype = dst.element_type
    if cutlass.const_expr(rows == 32):
        op = tcgen05.St32x32bOp(tcgen05.Repetition(columns))
    else:
        assert cutlass.const_expr(rows == 16)
        if cutlass.const_expr(dtype is Int32):
            op = tcgen05.St16x128bOp(tcgen05.Repetition(columns // 4))
        else:
            assert cutlass.const_expr(dtype is Float32)
            op = tcgen05.St16x256bOp(tcgen05.Repetition(columns // 8))
    atom = cute.make_copy_atom(op, dtype)
    st = cute.make_tiled_copy(atom, atom.layout_dst_tv, shape).get_slice(cute.arch.lane_idx())
    coords = st.partition_S(cute.make_identity_tensor(dst.shape))
    return st, st.partition_D(dst), coords


@cute.jit
def load_seed_row(src: cute.Tensor, align: cutlass.Constexpr[int], dst: cute.Tensor):
    """Load this lane's slice of a state row into FP32 registers in key order."""
    for i, value in enumerate(load_state(src, align)):
        dst[i] = value


@cute.jit
def load_seed_fp32(src: cute.Tensor, st: cute.ThrCopy, dst: cute.Tensor):
    """Load a 16-row tile directly in 16x256b register order (see ``ptx.tmem_ld``).

    Each lane reads a pair from each of two rows eight apart. The 16-byte row
    contract guarantees alignment for raw 8-byte ``ld.global.v2`` loads, but the
    compiled signature cannot promise it to CuTe.
    """
    kv = cute.make_tensor(src.iterator, cute.select(src.layout, mode=[1, 0]))
    pairs = cute.zipped_divide(st.partition_S(kv), (2,))
    for i in cutlass.range_constexpr(cute.size(dst) // 2):
        dst[2 * i], dst[2 * i + 1] = ld_global_v(pairs[None, i].iterator.toint(), Float32, 2)


@cute.jit
def seed_gdn(src: cute.Tensor, row, state: cute.Tensor, d_v: cutlass.Constexpr[int], align: cutlass.Constexpr[int]):
    """Seed this warp's rows of S^T in TMEM from the (value, key) ``src``."""
    d_k = state.shape[0]
    if cutlass.const_expr(coalesces_seed(src.element_type, align)):
        st, dst, coords = seed_store(state, (64, 16))
        warp_rows = cute.local_tile(src, (d_v // 4, d_k), (row // (d_v // 4), 0))
        for part in cutlass.range_constexpr(d_v // 64):
            for kb in cutlass.range_constexpr(d_k // 64):
                regs = cute.make_rmem_tensor((coords.shape[0],), Float32)
                load_seed_fp32(cute.local_tile(warp_rows, (16, 64), (part, kb)), st, regs)
                cute.copy(st, regs, dst[None, kb, part])
    else:
        st, dst, coords = seed_store(state, (32, 32))
        for i in cutlass.range_constexpr(d_k // 32):
            regs = cute.make_rmem_tensor((coords.shape[0],), Float32)
            load_seed_row(cute.local_tile(src[row, None], (32,), (i,)), align, regs)
            cute.copy(st, regs, dst[None, i, 0])
    cute.arch.fence_view_async_tmem_store()


@cute.jit
def clear_state(state: cute.Tensor):
    """Zero this warp's rows of a TMEM state."""
    st, dst, coords = seed_store(state, (32, 32))
    regs = cute.make_rmem_tensor((coords.shape[0],), Float32)
    regs.fill(opaque_f32_zero())  # a register: tcgen05.st takes no immediates
    for i in cutlass.range_constexpr(state.shape[0] // 32):
        cute.copy(st, regs, dst[None, i, 0])
    cute.arch.fence_view_async_tmem_store()


@cute.jit
def kda_seed_tiles(tmem, warp, d_k: cutlass.Constexpr[int]):
    """The FP32 accumulator and the input-precision MMA operand (two values per word)."""
    state = warp_state(tmem.ptr("state"), warp, d_k)
    sin = warp_state(cute.recast_ptr(tmem.ptr("sin"), dtype=Int32), warp, d_k // 2)
    return state, sin


@cute.jit
def store_sin(dst: cute.Tensor, vals: cute.Tensor | list[Float32], dtype: cutlass.Constexpr):
    """Store ``sin``, the input-precision state operand, with each even element in the low half of its word."""
    st, operand, coords = seed_store(dst, dst.shape)
    packed = cute.make_rmem_tensor(coords.shape, Int32)
    for i in cutlass.range_constexpr(cute.size(packed)):
        packed[i] = fp32_to_fp16(vals[2 * i], vals[2 * i + 1], dtype=dtype)
    cute.copy(st, packed, operand)


@cute.jit
def seed_kda(
    src: cute.Tensor,
    row,
    load_initial,
    seed_tiles,
    ready,
    factor_addr: cutlass.Constexpr,
    io: cutlass.Constexpr,
    d_v: cutlass.Constexpr[int],
    align: cutlass.Constexpr[int],
):
    """Publish each key half of the input-precision seed before decaying its FP32 state.

    ``factor_addr(col)`` is the shared-memory address of key column ``col``'s first-chunk
    decay factor. Each aligned group of four columns must be contiguous: one vector load
    reads two or four factors.
    """
    state, sin = seed_tiles
    half_k = state.shape[0] // 2
    coalesced = coalesces_seed(src.element_type, align)
    # Split a key half into 16-row stores across V or 16-column stores across K.
    tile_k, tile_v = (half_k, 16) if cutlass.const_expr(coalesced) else (16, 32)
    parts = (d_v // 4) // tile_v if cutlass.const_expr(coalesced) else half_k // tile_k
    st, dst, coords = seed_store(state, (tile_k, tile_v))
    for half in cutlass.range_constexpr(2):
        regs = cute.make_rmem_tensor((coords.shape[0], parts), Float32)
        # A null route may have no backing pool. Zero the operand, not the handshake.
        if load_initial:
            if cutlass.const_expr(coalesced):
                warp_rows = cute.local_tile(src, (d_v // 4, half_k), (row // (d_v // 4), half))
                for part in cutlass.range_constexpr(parts):
                    tile = cute.local_tile(warp_rows, (16, half_k), (part, 0))
                    load_seed_fp32(tile, st, regs[None, part])
            else:
                load_seed_row(cute.local_tile(src[row, None], (half_k,), (half,)), align, regs)
        else:
            regs.fill(0.0)
        tiles = [(half, p) if coalesced else (half * parts + p, 0) for p in range(parts)]
        for part, coord in enumerate(tiles):
            store_sin(cute.local_tile(sin, (tile_k // 2, tile_v), coord), regs[None, part], io)
        cute.arch.fence_view_async_tmem_store()
        warp_arrive(ready[half])
        for part, (kb, vb) in enumerate(tiles):
            fragment = regs[None, part]
            # Four registers hold two rows of one pair, or four columns of one row.
            vec = 2 if cutlass.const_expr(coalesced) else 4
            for block in cutlass.range_constexpr(0, cute.size(fragment), 4):
                col = coords[block, kb, vb][0]
                factors = ld_shared_f32(factor_addr(col), vec)
                for pair in cutlass.range_constexpr(0, 4, 2):
                    i, f = block + pair, pair % vec
                    fragment[i], fragment[i + 1] = fmul2(fragment[i], fragment[i + 1], factors[f], factors[f + 1])
            cute.copy(st, fragment, dst[None, kb, vb])
    cute.arch.fence_view_async_tmem_store()
