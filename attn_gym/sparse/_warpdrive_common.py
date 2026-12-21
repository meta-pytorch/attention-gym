# Copyright (c) 2025 Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Attended rows and Swap-AB tile transfers for native warpdrive sparse attention."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cutlass
import cutlass.utils.blackwell_helpers as sm100
import torch
from cutlass import BFloat16, Boolean, Float32, Int32, Int64, cute
from cutlass._mlir.dialects import llvm, nvvm
from cutlass.cute.nvgpu import OperandMajorMode, tcgen05
from cutlass.cutlass_dsl import dsl_user_op
from torch import Tensor

from attn_gym._backends.cute.utils import TMA_ALIGNMENT_BYTES, tensor_supports_contiguous_dim
from attn_gym.warpdrive.compat import SmemAllocator
from attn_gym.warpdrive.primitives.gather_copy import cp_async_16b, find_sequence_warp, swizzled_smem_addr

SM100_SMEM_BYTES = SmemAllocator.capacity_in_bytes("sm_100")
LOG2_E = math.log2(math.e)
SWIZZLE_128B = 2
# tcgen05 SMEM descriptor swizzle encodings (bits [61, 64)).
SWIZZLE_BYTES_TO_CODE = {16: 0, 32: 6, 64: 4, 128: SWIZZLE_128B}
_INPUT_FORMAT = {cutlass.Float16: 0, BFloat16: 1}
_OUTPUT_FORMAT = {cutlass.Float16: 0, Float32: 1}


def cdiv(a: int, b: int) -> int:
    """Return ceiling integer division ``ceil(a / b)`` for positive ``b``."""
    return (a + b - 1) // b


def next_pow2(n: int) -> int:
    """Return the smallest power of two at least ``n`` (minimum ``1``)."""
    return 1 << (n - 1).bit_length() if n > 1 else 1


def v_is_k(local_kv: Tensor | None, sparse_kv: Tensor, local_v: Tensor | None, sparse_v: Tensor | None) -> bool:
    """Explicitly passing the key tensors themselves is equivalent to omitting values."""
    return sparse_v is None or (sparse_v is sparse_kv and local_v is local_kv)


def ensure_16b_aligned(t: Tensor | None) -> Tensor | None:
    """Return ``t`` unchanged when inner-contiguous with 16-byte aligned outer strides, else copy."""
    if t is None or t.numel() == 0:
        return t
    if not tensor_supports_contiguous_dim(t, alignment_bytes=TMA_ALIGNMENT_BYTES):
        # contiguous() can return a misaligned slice unchanged.
        return t.clone(memory_format=torch.contiguous_format)
    return t


@dataclass(frozen=True)
class Item:
    """One query and head tile. Sparse blocks precede causal local-window blocks."""

    batch: Int32
    kv: Int32
    pos: Int32
    head: Int32  # absolute first query head
    heads: Int32  # valid heads in the tile
    kstart: Int32
    klen: Int32
    wstart: Int32
    sparse_blocks: Int32
    blocks: Int32


@cute.jit
def item_meta(
    batch, kv, pos, tile_id, tile_heads: cutlass.Constexpr[int], group, cuq, cuk, nseq, seqlen_k, idx, window, lane
) -> Item:
    """Resolve one work item's head slice, packed document bounds, and sparse/local block counts."""
    qstart, kstart, klen = Int32(0), Int32(0), seqlen_k
    active = Boolean(True)
    if nseq > 0:
        seq, qstart, _ = find_sequence_warp(cuq, nseq, pos, lane)
        active = seq < nseq
        klen = Int32(0)
        if active:
            kstart = cuk[seq]
            klen = cuk[seq + 1] - kstart
    wstart = cutlass.max(qstart, pos - window + 1)
    local_blocks = cute.ceil_div(pos + 1 - wstart, 128) if active else Int32(0)
    # All roles walk the raw slot capacity, including holes, before the local window.
    sparse_blocks = cute.ceil_div(Int32(idx.shape[-1]), 128) if klen > 0 else Int32(0)
    start_h = tile_id * tile_heads
    return Item(
        batch,
        kv,
        pos,
        kv * group + start_h,
        cutlass.min(group - start_h, tile_heads),
        kstart,
        klen,
        wstart,
        sparse_blocks,
        sparse_blocks + local_blocks,
    )


@cute.jit
def block_token(idx: cute.Tensor, it: Item, block: Int32, tid: Int32) -> Int32:
    """Return a physical token in the block's pool, or -1 for a masked key slot."""
    token = Int32(-1)
    if block < it.sparse_blocks:
        slot = block * 128 + tid
        if slot < idx.shape[-1]:
            if cutlass.const_expr(cute.rank(idx) == 4):
                raw = Int64(idx[Int64(it.batch), Int64(it.kv), Int64(it.pos), Int64(slot)])
            else:
                raw = Int64(idx[it.batch, it.pos, slot])
            # Narrow only after checking the full-width sentinel / document-local index.
            if raw >= 0 and raw < Int64(it.klen):
                token = it.kstart + Int32(raw)
    else:
        pos = it.wstart + (block - it.sparse_blocks) * 128 + tid
        if pos <= it.pos:
            token = pos
    return token


@cute.jit
def row_address(x: cute.Tensor, b: Int32, h: Int32, t: Int32) -> Int64:
    """Return the 64-bit global byte address of row ``(b, h, t)`` using widened ``Int64`` coordinates."""
    return x[Int64(b), Int64(h), Int64(t), None].iterator.toint()


@cute.jit
def _slab_view(dst: Int32, rows: cutlass.Constexpr[int]):
    """Wrap an SMEM byte address as a 128-byte-swizzled ``[rows, 64, 1]`` BF16 view."""
    # The rings pack contiguous BF16 [rows,64] boxes. Attach SW128 to the SMEM
    # pointer so swizzled_smem_addr swizzles the physical SMEM byte address.
    return cute.make_tensor(
        cute.make_ptr(BFloat16, dst, cute.AddressSpace.smem, assumed_align=16, swizzle_=cute.make_swizzle(3, 4, 3)),
        cute.make_layout((rows, 64, 1), stride=(64, 1, rows * 64)),
    )


@cute.jit
def copy_slab(dst, tid, slab: cutlass.Constexpr[int], width: cutlass.Constexpr[int], rows, tensor, it: Item):
    """Gather one SW128 [128,64] slab with four warps from token indices (-1 for padding)."""
    tile = _slab_view(dst, 128)
    col = (tid & 7) * 8
    d = slab * 64 + col
    for i in cutlass.range_constexpr(8):
        row = i * 16 + (tid >> 3)
        token = rows[row]
        valid = token >= 0
        ptr = row_address(tensor, it.batch, it.kv, cutlass.max(token, 0))
        cp_async_16b(swizzled_smem_addr(tile, row, col), ptr + Int64(d * 2), valid & (d < width))


@cute.jit
def load_query(x, it: Item, dst, lane, n: cutlass.Constexpr[int], width: cutlass.Constexpr[int]):
    """Stage a query (or dO) tile with one warp, padding both heads and features with zeros."""
    col = (lane & 7) * 8
    for i in cutlass.range(n // 4, unroll=1):
        h = i * 4 + (lane >> 3)
        ptr = row_address(x, it.batch, it.head + cutlass.select_(h < it.heads, h, Int32(0)), it.pos)
        for slab in cutlass.range_constexpr(cdiv(width, 64)):
            tile = _slab_view(dst + slab * n * 128, n)
            d = slab * 64 + col
            cp_async_16b(swizzled_smem_addr(tile, h, col), ptr + Int64(d * 2), (h < it.heads) & (d < width))


@cute.jit
def publish_copy(handle):
    """Drain the calling threads' ``cp.async`` writes and commit the warpdrive stage handle."""
    # Every issuing thread completes its own non-bulk cp.async writes in the generic
    # proxy; the channel's smem_async commit fence publishes them to the MMA reader.
    cute.arch.cp_async_commit_group()
    cute.arch.cp_async_wait_group(0)
    handle.commit()


def instr_desc(c_dtype, a_dtype, b_dtype, *, m: int, n: int, a_mn_major: bool = False, b_mn_major: bool = False) -> int:
    """Pack a 32-bit tcgen05.mma.kind::f16 instruction descriptor (PTX ISA)."""
    if m % 16 or n % 8 or not (64 <= m <= 256) or not (8 <= n <= 256):
        raise ValueError(f"unsupported tcgen05 tile M={m}, N={n}")
    return (
        _OUTPUT_FORMAT[c_dtype] << 4
        | _INPUT_FORMAT[a_dtype] << 7
        | _INPUT_FORMAT[b_dtype] << 10
        | int(a_mn_major) << 15
        | int(b_mn_major) << 16
        | (n >> 3) << 17
        | (m >> 4) << 24
    )


@cute.jit
def smem_desc(addr: Int32, leading_byte_offset: cutlass.Constexpr[int], stride_byte_offset: int, swizzle: int) -> Int64:
    """Pack a version-1 tcgen05 shared-memory matrix descriptor."""
    static = (leading_byte_offset >> 4) << 16 | (stride_byte_offset >> 4) << 32 | (1 << 46) | (swizzle << 61)
    return Int64(static) | Int64((Int32(addr) >> 4) & 0x3FFF)


@dsl_user_op
def elect_one_lane(*, loc=None, ip=None) -> Boolean:
    """Elect once per warp, reusing the elected lane across the MMA steps."""
    return Boolean(nvvm.elect_sync(loc=loc, ip=ip))


@dsl_user_op
def _tcgen05_mma_ss_raw(
    tmem_d_addr: Int32,
    desc_a: Int64,
    desc_b: Int64,
    idesc: cutlass.Constexpr[int],
    accumulate: Boolean,
    *,
    loc=None,
    ip=None,
):
    """Emit one SMEM-SMEM ``tcgen05.mma.cta_group::1.kind::f16`` instruction into TMEM."""
    tmem_ptr = llvm.inttoptr(
        llvm.PointerType.get(address_space=6), Int32(tmem_d_addr).ir_value(loc=loc, ip=ip), loc=loc, ip=ip
    )
    nvvm.tcgen05_mma(
        nvvm.Tcgen05MMAKind.F16,
        nvvm.CTAGroupKind.CTA_1,
        tmem_ptr,
        Int64(desc_a).ir_value(loc=loc, ip=ip),
        Int64(desc_b).ir_value(loc=loc, ip=ip),
        Int32(idesc).ir_value(loc=loc, ip=ip),
        Boolean(accumulate).ir_value(loc=loc, ip=ip),
        loc=loc,
        ip=ip,
    )


@cute.jit
def tcgen05_mma_ss(tmem_d_addr, desc_a, desc_b, idesc: cutlass.Constexpr[int], accumulate, issue):
    """Issue one ``tcgen05`` SMEM-SMEM MMA from the elected lane when ``issue`` is true."""
    if issue:
        _tcgen05_mma_ss_raw(tmem_d_addr, desc_a, desc_b, idesc, accumulate)


@cute.jit
def _tmem_tile(ptr, cols: cutlass.Constexpr[int]):
    """Build the ``(128, cols)`` FP32 TMEM accumulator view matching ``tcgen05`` CTA-1 layout."""
    mma = sm100.make_trivial_tiled_mma(
        BFloat16, BFloat16, OperandMajorMode.K, OperandMajorMode.K, Float32, tcgen05.CtaGroup.ONE, (128, cols)
    )
    thr = mma.get_slice(0)
    layout = thr.make_fragment_C(thr.partition_shape_C((128, cols))).layout
    return cute.make_tensor(ptr, layout)[(None, None), 0, 0]


@cute.jit
def tmem_row(ptr, row, cols: cutlass.Constexpr[int]):
    """Issue a load of this thread's TMEM accumulator row.

    Wait via the ring's ``tmem_load`` release fence or explicitly before the first
    pre-release register use.
    """
    t = _tmem_tile(ptr, cols)
    copy = tcgen05.make_tmem_copy(cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition(cols)), Float32), t)
    thread = copy.get_slice(row)
    reg = cute.make_rmem_tensor(thread.partition_D(t).layout, Float32)
    cute.copy(copy, thread.partition_S(t), reg)
    return reg
