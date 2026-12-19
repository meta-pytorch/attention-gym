# Copyright (c) 2025 Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Plain CuTeDSL primitives for sparse gather loads and race-free SMEM duplicate-index chaining.

Nothing in this module knows about warpdrive roles, channels, or attention tensor layouts.
Import directly so compile-cache keys only cover the primitives a kernel actually uses.
"""

import cutlass
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass import Boolean, Int32, Int64, Uint32, const_expr, cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op

from attn_gym.warpdrive.compat import LayoutEnum

DUP_OWNER_MASK: int = 255
DUP_NEXT_SHIFT: int = 8


@dsl_user_op
def cp_async_16b(
    smem_addr: Int32 | Uint32,
    gmem_ptr: Int64,
    pred: Boolean | Int32,
    *,
    cache_hint: str = ".L2::128B",
    loc=None,
    ip=None,
) -> None:
    """Predicated 16-byte ``cp.async.cg`` with hardware zero-fill when ``pred`` is false.

    Uses ``src_size = pred ? 16 : 0`` so out-of-bounds or sentinel indices zero-fill the 16-byte
    SMEM destination without warp divergence or dereferencing ``gmem_ptr``, and exposes the
    ``.L2::128B`` prefetch hint not available on ``cpasync.CopyG2SOp``.
    """
    src_size = cutlass.select_(Boolean(pred), Int32(16), Int32(0))
    llvm.inline_asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Int64(gmem_ptr).ir_value(loc=loc, ip=ip),
            Int32(src_size).ir_value(loc=loc, ip=ip),
        ],
        f"cp.async.cg.shared.global{cache_hint} [$0], [$1], 16, $2;",
        "r,l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def make_gather_smem_layout(dtype, rows: int, cols: int, stages: int) -> cute.ComposedLayout:
    """Row-major ``(rows, cols, stages)`` swizzled SMEM layout matching ``tcgen05``/TMA boxes."""
    return sm100_utils.make_smem_layout_epi(dtype, LayoutEnum.ROW_MAJOR, (rows, cols), stages)


@cute.jit
def swizzled_smem_addr(
    s_tile: cute.Tensor,
    row: Int32,
    col_elem: Int32,
    stage: Int32 | int = 0,
) -> Int32:
    """32-bit shared-memory byte address of ``s_tile[row, col_elem, stage]``.

    Evaluates ``s_tile.layout`` via ``cute.crd2idx`` and, when ``s_tile.iterator`` carries a
    pointer-level byte ``Swizzle<B, M, S>`` (attached via ``SmemPlan``/``SmemAllocator`` or
    ``cute.make_ptr(..., swizzle_=...)`` — required for ``make_gather_smem_layout``), applies
    that swizzle directly to the physical byte address ``base + offset``.
    """
    assert const_expr(s_tile.element_type.width >= 8 and s_tile.element_type.width % 8 == 0), (
        f"swizzled_smem_addr requires byte-addressable element types (got width={s_tile.element_type.width})"
    )
    elem_bytes = cutlass.const_expr(s_tile.element_type.width // 8)
    elem_off = cute.crd2idx((row, col_elem, stage), s_tile.layout)
    phys = Int32(s_tile.iterator.toint()) + Int32(elem_off) * Int32(elem_bytes)
    ptr_ty = s_tile.iterator.value.type
    if const_expr(ptr_ty.is_swizzled):
        swz = ptr_ty.swizzle_type
        if const_expr(swz.num_bits > 0):
            mask = ((1 << swz.num_bits) - 1) << swz.num_base
            phys = phys ^ ((phys >> Int32(swz.num_shift)) & Int32(mask))
    return phys


@cute.jit
def find_sequence_warp(
    cu_seqlens: cute.Tensor,
    num_seqs: Int32,
    token_idx: Int32,
    lane: Int32,
) -> tuple[Int32, Int32, Int32]:
    """32-ary warp-collective binary search on ``cu_seqlens[0..num_seqs]``.

    Returns warp-uniform ``(seq_idx, seq_start, seq_end)`` for the first sequence ``s`` with
    ``cu_seqlens[s + 1] > token_idx`` (or ``(num_seqs, total, total)`` when ``token_idx`` is past
    the last sequence). Every lane in the warp must call this together.
    """
    low = Int64(0)
    high = Int64(num_seqs)
    num_seqs_64 = Int64(num_seqs)
    seq_end = Int32(0)
    while high > low:
        width = high - low
        span = (width - Int64(1)) // Int64(32) + Int64(1)
        offset = Int64(lane) * span + (span - Int64(1))
        boundary = Int32(0)
        hit = cutlass.Boolean(False)
        if offset < width:
            boundary = cu_seqlens[low + offset + Int64(1)]
            hit = boundary <= token_idx
        passed = Int64(cute.arch.popc(cute.arch.vote_ballot_sync(hit)))
        low = low + passed * span
        if span == Int64(1):
            seq_end = cute.arch.shuffle_sync(boundary, Int32(passed))
            high = low
        else:
            high = cutlass.min(low + span, high)
    seq_start = cu_seqlens[low]
    if low >= num_seqs_64:
        seq_end = seq_start
    return Int32(low), seq_start, seq_end


@cute.jit
def build_smem_dup_chain(
    s_idx: cute.Tensor,
    s_chain: cute.Tensor,
    s_has_dup: cute.Tensor,
    tile_k: cutlass.Constexpr[int],
    local_tid: Int32,
    barrier,
    seqlen_k_limit: Int32 | None = None,
    *,
    sync_after: cutlass.Constexpr[bool] = True,
) -> Int32:
    """Lockstep 4x-unrolled SMEM duplicate-index chain (zero bank conflicts).

    For every ``0 <= r < tile_k``:
      - ``s_idx[r]`` holds a nonnegative token index or a masked/OOB sentinel (``< 0``, or
        ``>= seqlen_k_limit`` when ``seqlen_k_limit`` is supplied).
      - ``s_chain[r]`` is packed as ``owner | (next_r << DUP_NEXT_SHIFT)`` where:
          * ``owner == r`` marks the deterministic chain head (and masked entries, which
            scatter callers skip via their own valid-key predicate).
          * ``next_r`` is the immediate next strictly larger row ``j > r`` with
            ``s_idx[j] == s_idx[r]``, or ``tile_k`` if ``r`` is the last occurrence.
      - ``s_has_dup`` has at least ``tile_k // 32`` ``Int32`` entries (one per active warp so
        there is no intra-CTA write race when warps report duplicate detections).

    Uses unaligned ``barrier.sync()`` so subset roles in warp-specialized kernels satisfy
    PTX §9.7.15.1. When ``sync_after=True`` (default), a second ``barrier.sync()`` runs after
    all threads read ``s_has_dup`` so back-to-back calls reusing ``s_has_dup`` cannot WAR-race.
    Pass ``sync_after=False`` only when the caller synchronizes all participating warps on a
    barrier before the next call overwrites ``s_has_dup``.

    Returns non-zero iff any valid key appears more than once in ``s_idx[0:tile_k]``.
    All threads participating in ``barrier`` (at least ``tile_k`` threads, with ``tile_k`` a
    positive multiple of 32 and ``< DUP_OWNER_MASK``) must call this collectively.
    """
    assert const_expr(tile_k > 0 and tile_k % 32 == 0 and tile_k < DUP_OWNER_MASK), (
        f"tile_k={tile_k} must be a positive multiple of 32 and < DUP_OWNER_MASK={DUP_OWNER_MASK}"
    )
    num_flag_warps = tile_k // 32
    if local_tid < Int32(tile_k):
        my_key = s_idx[local_tid]
        owner = local_tid
        next_dup = Int32(tile_k)
        is_valid = (
            (my_key >= Int32(0)) & (my_key < seqlen_k_limit)
            if const_expr(seqlen_k_limit is not None)
            else (my_key >= Int32(0))
        )
        if is_valid:
            for g in cutlass.range_constexpr(tile_k // 4):
                j0 = g * 4
                j1 = j0 + 1
                j2 = j0 + 2
                j3 = j0 + 3
                k0 = s_idx[j0]
                k1 = s_idx[j1]
                k2 = s_idx[j2]
                k3 = s_idx[j3]
                if k0 == my_key:
                    if Int32(j0) < owner:
                        owner = Int32(j0)
                    elif Int32(j0) > local_tid and Int32(j0) < next_dup:
                        next_dup = Int32(j0)
                if k1 == my_key:
                    if Int32(j1) < owner:
                        owner = Int32(j1)
                    elif Int32(j1) > local_tid and Int32(j1) < next_dup:
                        next_dup = Int32(j1)
                if k2 == my_key:
                    if Int32(j2) < owner:
                        owner = Int32(j2)
                    elif Int32(j2) > local_tid and Int32(j2) < next_dup:
                        next_dup = Int32(j2)
                if k3 == my_key:
                    if Int32(j3) < owner:
                        owner = Int32(j3)
                    elif Int32(j3) > local_tid and Int32(j3) < next_dup:
                        next_dup = Int32(j3)
        s_chain[local_tid] = owner | (next_dup << Int32(DUP_NEXT_SHIFT))
        warp_dup = cute.arch.vote_any_sync(owner != local_tid)
        if (local_tid & Int32(31)) == Int32(0):
            s_has_dup[local_tid >> Int32(5)] = Int32(1) if warp_dup else Int32(0)
    barrier.sync()
    has_dup = Int32(0)
    for w in cutlass.range_constexpr(num_flag_warps):
        has_dup = has_dup | s_has_dup[w]
    if const_expr(sync_after):
        barrier.sync()
    return has_dup
