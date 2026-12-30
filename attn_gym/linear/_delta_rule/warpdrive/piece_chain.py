# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Derived from cudnn-frontend v1.30.0 (python/cudnn/linear_attention/frost/common/piece_chain.py
# and the table phase of kernel/{gdn,kda}_chain_prologue_f16.py), rewritten by Attention Gym in
# 2026 on CuTeDSL 4.6.2 APIs (cute.arch shuffles and barriers, the raw NVVM cp.async op, inline
# PTX vector loads and stores) as warpdrive kernels with declared SMEM, in place of
# cutlass.experimental. The piece boundaries, work-item fields and 8-row fp32 state chain match
# upstream. A KDA backward that fits in one wave keeps piece/head order instead of sorting work
# items by length. The per-piece TMA-descriptor arrays the upstream chain prologues also built
# are gone. Attention Gym added the 3xTF32 tensor-core walk of 16-row blocks and the paired
# forward/transposed launch.
#
# CuTeDSL traces if-expressions as device selects, which min/max builtins do not reproduce on
# dynamic values, and a nested `if` guards its loads, which a merged `a and b` condition would not.
# ruff: noqa: FURB136, SIM102

"""Exact piece chain of the warpdrive GDN/KDA kernels: the piece rule, the piece table and its work
tables, and the fp32 state chain that seeds every piece with its exact incoming state.

When ``B * HO`` leaves SMs idle the batch is cut into one wave of ``piece_slots = num_seqs *
pieces`` slots that run as independent sequences, every slot spanning the same number of
chunks, so a sequence fills slots in proportion to its length (NOTE [Length-aware pieces] cuts
only the long sequences of larger packs). Their summaries ``H_j`` (state from a zero seed) and
``M_j`` (transition, stored domain ``M_buf = M^T``) chain in fp32::

    X_{j+1} = X_j @ M_j + H_j                       (forward)
    X_j     = X_{j+1} @ M_j^T + G_j                 (transpose: the backward, H playing G)

8-row blocks chain on FMA, 16-row blocks on tensor cores in 3xTF32 (fp32 accurate); a backward
runs its two chains, which share ``M``, in one launch. The split context-parallel summaries reuse
the chain to compose each sequence's piece maps ``[H_j; M_j]`` into one ``[B; A]`` (a map chain
with a ``final`` state, :func:`launch_state_chain`). A scalar-transition chain (Mamba2) holds
each piece's log2 decay ``L_j`` in place of ``M_j`` and walks elementwise::

    X_{j+1} = 2**L_j * X_j + H_j                    (forward)
    X_j     = 2**L_j * X_{j+1} + G_j                (transpose)

Layouts, fp32: ``H``, ``X`` ``[piece_slots, HO, V, K]``, ``M`` ``[piece_slots, HO, K, K]``
(contiguous; a scalar chain's ``L`` is ``[piece_slots, HO]``), ``seed`` ``[num_seqs, HO, V, K]``
(fp32 or bf16). Slots are flat in sequence order: sequence ``b`` owns slots
``main_rows[b] // HO .. main_rows[b + 1] // HO``.

Piece table (``scratch.chain_specs``; packed by ``piece_table_layout`` in a backward): ``main_rows`` / ``summary_rows`` int32 ``[num_seqs + 1]``
(each sequence's first row in the main and summary work tables; entry ``num_seqs`` is the
table's row count) and ``cu_pieces`` int32 ``[piece_slots + 1]`` in real tokens, the flat slot
starts followed by the batch end, padded with the batch end to the table's capacity. The main
table has one row per filled slot and head (slot 0 of an empty sequence included), the summary
table one per filled slot of the sequences with two or more; the rows of a sequence's last
filled slot carry ``final_dst`` and those of its first ``dstate_dst``.
"""

import math
from dataclasses import dataclass
from typing import NamedTuple

import cutlass
import torch
from cuda.bindings import driver as cuda
from cutlass import Float32, Int32, Int64, cute
from cutlass._mlir.dialects import nvvm as mlir_nvvm

from attn_gym.utils import cdiv
from attn_gym.warpdrive import (
    Local,
    OneShot,
    PdlWait,
    RoleConfig,
    SmemPlan,
    WarpSpecialized,
    WorkStream,
    role,
)
from attn_gym.warpdrive.cache import (
    compile_tvm_ffi,
    jit_cache,
    make_fake_compact_tensor,
    make_fake_strided_tensor,
)

from .common import CUTE_DTYPES, STATE_NAMES, WORK_ITEM_FIELDS
from .mamba2_decay import exp2_factors
from .ptx import (
    f16x2_to_f32,
    ld_global_v,
    ld_shared_f32,
    mma_tf32,
    st_global_v,
    st_shared_f32,
    tf32_lo,
)
from .work_tables import (
    INT32_MAX,
    OPT_LEVEL,
    ORDER_THREADS,
    TablePrologue,
    emit_chunk_rows,
    order_body,
)

CHAIN_MIN_PIECES = 3
CHAIN_MIN_PIECES_REVERSE = 2
CHAIN_MAX_PIECES = 16
CHAIN_MIN_CHUNKS_PER_PIECE = 4

PIECE_TABLE_ALIGN = 256
CHAIN_K_WARPS = 4
CHAIN_ROW_GROUPS = 2
CHAIN_WARPS = CHAIN_K_WARPS * CHAIN_ROW_GROUPS
CHAIN_LANES = 32
CHAIN_THREADS = CHAIN_WARPS * CHAIN_LANES
CHAIN_K_TILE = 8
CHAIN_M_BUFFERS = 2
# The tensor-core walk (16-row blocks): four warps, M three buffers deep.
CHAIN_MMA_WARPS = 4
CHAIN_MMA_THREADS = CHAIN_MMA_WARPS * CHAIN_LANES
CHAIN_MMA_M_BUFFERS = 3
# Elements per thread of the scalar walk: whole 8- or 16-byte vectors of one row, at most four.
CHAIN_SCALAR_COLS = (2, 4, 8, 16)

# ---- piece rule ------------------------------------------------------------------------------


def choose_pieces(*, num_seqs, heads_out, num_sm, total_tokens, b_t, reverse=False) -> int:
    """Slot budget per sequence of one plan, 0 when the plan does not chain: the one-wave
    geometry ``num_sm // (num_seqs * heads_out)`` capped at ``CHAIN_MAX_PIECES`` and at
    ``CHAIN_MIN_CHUNKS_PER_PIECE`` chunks per piece, chaining from ``CHAIN_MIN_PIECES``
    (``CHAIN_MIN_PIECES_REVERSE`` for ``reverse``). The piece table gives every slot the same
    span, ``ceil(total_chunks / (num_seqs * pieces))`` chunks."""
    num_seqs = max(1, int(num_seqs))
    tiles = num_seqs * max(1, int(heads_out))
    total_chunks = cdiv(int(total_tokens), int(b_t))
    pieces = min(
        int(num_sm) // tiles,
        CHAIN_MAX_PIECES,
        total_chunks // (num_seqs * CHAIN_MIN_CHUNKS_PER_PIECE),
    )
    return pieces if pieces >= (CHAIN_MIN_PIECES_REVERSE if reverse else CHAIN_MIN_PIECES) else 0


class PieceTableLayout(NamedTuple):
    """Byte offsets of the piece-table workspace regions, the summary work-item capacity and
    the total size."""

    main_rows: int
    summary_rows: int
    cu_pieces: int
    main_count: int
    summary_count: int
    item_rows: int
    nbytes: int


def min_piece_slots(num_seqs: int, span_budget: int = 0) -> int:
    """Slots a piece table needs: one per sequence, plus a length-aware table's
    ``span_budget`` (NOTE [Length-aware pieces]). The shared-wave rule (``span_budget`` 0)
    fits any wave of at least one slot per sequence."""
    return max(1, num_seqs) + span_budget


def piece_table_layout(num_seqs: int, piece_slots: int, heads_out: int) -> PieceTableLayout:
    """``main_rows`` / ``summary_rows`` int32 ``[num_seqs + 1]`` (entry ``num_seqs`` is the
    ``main_count`` / ``summary_count`` cell) and ``cu_pieces`` int32 ``[piece_slots + 1]``,
    each 16-byte aligned; 256-byte aligned total."""
    num_seqs = int(num_seqs)
    rows_bytes = cdiv(4 * (num_seqs + 1), 16) * 16
    cu_pieces = 2 * rows_bytes
    cu_bytes = cdiv(4 * (int(piece_slots) + 1), 16) * 16
    nbytes = cdiv(cu_pieces + cu_bytes, PIECE_TABLE_ALIGN) * PIECE_TABLE_ALIGN
    return PieceTableLayout(
        0,
        rows_bytes,
        cu_pieces,
        4 * num_seqs,
        rows_bytes + 4 * num_seqs,
        int(piece_slots) * int(heads_out),
        nbytes,
    )


def chain_rows_per_cta(dim_v, dim_k, num_seqs, heads_out, num_sm, chains=1, bias_rows=None, scalar=False, first_row=0):
    """State rows per chain CTA of a launch running ``chains`` chains: ``dim_v // 16`` (16
    CTAs per (chain, sequence, head)) when that grid fits the SMs and every FMA walk warp keeps
    whole rows of the state (``rows`` a multiple of ``CHAIN_WARPS``) and of upstream's M
    product (``dim_k * rows // dim_v`` rows, kept so the geometry matches), else ``dim_v // 8``
    (16 rows at ``dim_v = 128``: the tensor-core walk of :class:`StateChain`). A map
    chain's blocks also divide its ``bias_rows``, so ``first_row=bias_rows`` starts a block and
    chains the transition rows with the default blocks of the full map.

    A ``scalar`` chain (:func:`chain_walk_scalar`) starts from its smallest block, at least 8
    rows and ``CHAIN_SCALAR_COLS`` elements per thread, and doubles it while the grid still fills
    the SMs walking the rows from ``first_row`` on, in blocks that start at ``first_row``."""
    if scalar:
        rows = max(8, CHAIN_SCALAR_COLS[0] * CHAIN_THREADS // dim_k)
        while (
            dim_v % (2 * rows) == 0
            and first_row % (2 * rows) == 0
            and 2 * rows * dim_k <= CHAIN_SCALAR_COLS[-1] * CHAIN_THREADS
            and chains * num_seqs * heads_out * (dim_v - first_row) // (2 * rows) >= num_sm
        ):
            rows *= 2
        return rows
    rows = dim_v // 16
    if not (
        chains * num_seqs * heads_out * 16 <= num_sm
        and rows % CHAIN_WARPS == 0
        and (dim_k * rows // dim_v >= CHAIN_WARPS)
    ):
        rows = dim_v // 8
    return rows if bias_rows is None else math.gcd(rows, bias_rows)


# ---- piece table -----------------------------------------------------------------------------


@cute.jit
def chunks_per_slot(total_chunks, slots):
    """``ceil(total_chunks / slots)``, at least one."""
    span = (total_chunks + slots - Int32(1)) // slots
    return span if span > Int32(1) else Int32(1)


@cute.jit
def piece_count(b_t: cutlass.Constexpr[int], length, span_chunks, span_budget: Int32):
    """Slots a sequence of ``length`` tokens takes: ``ceil(chunks / span_chunks)``, or with a
    positive ``span_budget`` ``floor(chunks / span_chunks)`` (NOTE [Length-aware pieces]), at
    least one."""
    chunks = (length + Int32(b_t - 1)) // Int32(b_t)
    bias = Int32(0) if span_budget > Int32(0) else span_chunks - Int32(1)
    count = (chunks + bias) // span_chunks
    return count if count > Int32(1) else Int32(1)


@cute.jit
def piece_span(b_t: cutlass.Constexpr[int], length, span_chunks, span_budget: Int32):
    """``(span_tokens, last)`` of a sequence of ``length`` tokens taking :func:`piece_count`
    slots: the piece span in tokens (Int64; its chunks spread evenly over its slots) and the
    index of its last filled slot (0 when empty)."""
    chunks = (length + Int32(b_t - 1)) // Int32(b_t)
    count = piece_count(b_t, length, span_chunks, span_budget)
    own_span = (chunks + count - Int32(1)) // count
    own_span = own_span if own_span > Int32(1) else Int32(1)
    span_tokens = Int64(own_span) * Int64(b_t)
    span_tokens32 = span_tokens.to(Int32)
    filled = (length + span_tokens32 - Int32(1)) // span_tokens32
    last = filled - Int32(1) if filled > Int32(1) else Int32(0)
    return span_tokens, last


@cute.jit
def sequence_pieces(b_t: cutlass.Constexpr[int], pieces: Int32, mCu: cute.Tensor, b):
    """``(first slot, chunks per piece)`` of sequence ``b`` in :func:`piece_table_body`'s table
    of a ``pieces``-piece chain over ``mCu``, from one thread (the same integer steps, serially).
    Its pieces start every ``span`` chunks; a one-slot sequence's span covers it. Mirrors only
    the shared-wave rule: uncut-forward entry states never meet a length-aware backward (NOTE
    [Chain plans] in ``drivers.plan``)."""
    shared_wave = Int32(0)
    num_seqs = Int32(mCu.shape[0]) - Int32(1)
    total_chunks = (Int32(mCu[num_seqs]) - Int32(mCu[0]) + Int32(b_t - 1)) // Int32(b_t)
    wave = num_seqs * pieces
    span_chunks = chunks_per_slot(total_chunks, wave)
    if num_seqs > Int32(1):
        taken = Int32(0)
        for s in cutlass.range(num_seqs, unroll=1):
            length = Int32(mCu[s + 1]) - Int32(mCu[s])
            taken = taken + piece_count(b_t, length, span_chunks, shared_wave)
        if taken > wave:
            span_chunks = chunks_per_slot(total_chunks, wave - num_seqs + Int32(1))
    slot0 = Int32(0)
    for s in cutlass.range(b, unroll=1):
        length = Int32(mCu[s + 1]) - Int32(mCu[s])
        _span, last = piece_span(b_t, length, span_chunks, shared_wave)
        slot0 = slot0 + last + Int32(1)
    length = Int32(mCu[b + 1]) - Int32(mCu[b])
    span_tokens, _last = piece_span(b_t, length, span_chunks, shared_wave)
    return slot0, span_tokens.to(Int32) // Int32(b_t)


@cute.jit
def piece_table_body(
    slots: Int32,
    span_budget: Int32,
    b_t: cutlass.Constexpr[int],
    heads_out: Int32,
    tidx,
    num_seqs: Int32,
    mCu: cute.Tensor,
    mCuPieces: cute.Tensor,
    mMainRows: cute.Tensor,
    mSummaryRows: cute.Tensor,
    sWarpMain: cute.Tensor,
    sWarpSummary: cute.Tensor,
    prefixes: cutlass.Constexpr[bool] = False,
):
    """Piece table of one ``ORDER_THREADS`` CTA (every thread calls; CTA barriers inside);
    ``sWarpMain`` and ``sWarpSummary`` hold ``ORDER_THREADS // 32`` Int32 each.

    With ``span_budget`` 0 the wave is the table's ``slots`` (``num_seqs * pieces``) of ``span =
    ceil(total_chunks / slots)`` chunks; thread ``b`` owns sequence ``b``, taking ``count_b =
    ceil(nc_b / span)`` slots of ``ceil(nc_b / count_b)`` chunks. When the per-sequence
    ceilings would overflow the wave the span is recomputed against ``slots - (num_seqs - 1)``
    slots, which cannot overflow.
    ``cu_pieces[slot_b + j] = cu[b] + min(j * span_b, len_b)``. Deterministic.

    NOTE [Length-aware pieces]: a positive ``budget = span_budget`` (the per-head SM share,
    ``num_sm // heads_out``) sets ``span = ceil(total_chunks / budget)``, the span one
    sequence of the whole pack's length would get, and gives sequence ``b`` ``count_b = max(1,
    floor(nc_b / span))`` slots: sequences shorter than two spans stay whole, so a balanced pack
    keeps one slot per sequence. The counts sum to at most ``num_seqs + budget``: whole
    sequences take one slot each, and the ``k`` that split take at most ``sum nc_b / span <
    (total_chunks + k) / span <= budget + k`` (each ``nc_b`` rounds up by under a chunk, and
    ``span >= max(1, total_chunks / budget)``). Callers size ``slots`` with
    :func:`min_piece_slots`; they may exceed one wave."""
    num_warps = cutlass.const_expr(ORDER_THREADS // 32)
    lane = tidx % Int32(32)
    warp = tidx // Int32(32)

    # ---- one round trip: this thread's first sequence and the batch total --------------------
    first_read = tidx if tidx < num_seqs else num_seqs - Int32(1)
    first_start = Int32(mCu[first_read])
    first_end = Int32(mCu[first_read + 1])
    total_tokens = Int32(mCu[num_seqs]) - Int32(mCu[0])

    # ---- the slot span: length-aware, or one wave shared by the batch guarded against the
    # ceilings (span_budget is uniform across the CTA, so the barriers stay uniform)
    total_chunks = (total_tokens + Int32(b_t - 1)) // Int32(b_t)
    span_chunks = chunks_per_slot(total_chunks, span_budget if span_budget > Int32(0) else slots)
    if not cutlass.const_expr(prefixes) and num_seqs > Int32(1):
        if span_budget == Int32(0):
            taken = Int32(0)
            probe_start = Int32(0)
            while probe_start < num_seqs:
                b = probe_start + tidx
                valid = b < num_seqs
                length = first_end - first_start
                if probe_start > Int32(0):
                    b_read = b if valid else num_seqs - Int32(1)
                    length = Int32(mCu[b_read + 1]) - Int32(mCu[b_read])
                count = piece_count(b_t, length, span_chunks, span_budget)
                # ---- CTA sum of the counts: warp scan, lane 31 parks the warp total ----------
                inclusive = count if valid else Int32(0)
                for offset in [1, 2, 4, 8, 16]:
                    other = Int32(cute.arch.shuffle_sync_up(inclusive, offset, mask_and_clamp=0))
                    inclusive = inclusive + (other if lane >= Int32(offset) else Int32(0))
                if lane == Int32(31):
                    sWarpMain[warp] = inclusive
                cute.arch.barrier()
                total = Int32(0)
                for i in cutlass.range_constexpr(num_warps):
                    total = total + sWarpMain[i]
                cute.arch.barrier()
                taken = taken + total
                probe_start = probe_start + Int32(ORDER_THREADS)
            if taken > slots:
                span_chunks = chunks_per_slot(total_chunks, slots - num_seqs + Int32(1))

    running_main = Int32(0)
    running_summary = Int32(0)
    block_start = Int32(0)
    while block_start < num_seqs:
        b = block_start + tidx
        valid = b < num_seqs
        start = first_start
        end = first_end
        if block_start > Int32(0):
            b_read = b if valid else num_seqs - Int32(1)
            start = Int32(mCu[b_read])
            end = Int32(mCu[b_read + 1])
        length = end - start
        # A direct prefix replays from the original seed. Cap each sequence's piece count
        # at its own share of the slots, even in a highly skewed pack.
        span = span_chunks
        if cutlass.const_expr(prefixes):
            span = cutlass.max(span, chunks_per_slot(cute.ceil_div(length, b_t), slots // num_seqs))
        span_tokens, last = piece_span(b_t, length, span, span_budget)
        rows = (last + Int32(1)) * Int32(heads_out)
        rows_main = rows if valid else Int32(0)
        rows_summary = rows if (valid and last > Int32(0)) else Int32(0)

        # ---- row bases: warp scan, then the warp totals --------------------------------------
        incl_main = rows_main
        incl_summary = rows_summary
        for off in [1, 2, 4, 8, 16]:
            other_main = Int32(cute.arch.shuffle_sync_up(incl_main, off, mask_and_clamp=0))
            other_summary = Int32(cute.arch.shuffle_sync_up(incl_summary, off, mask_and_clamp=0))
            incl_main = incl_main + (other_main if lane >= Int32(off) else Int32(0))
            incl_summary = incl_summary + (other_summary if lane >= Int32(off) else Int32(0))
        if lane == Int32(31):
            sWarpMain[warp] = incl_main
            sWarpSummary[warp] = incl_summary
        cute.arch.barrier()
        total_main = Int32(0)
        total_summary = Int32(0)
        warp_base_main = Int32(0)
        warp_base_summary = Int32(0)
        for w in cutlass.range_constexpr(num_warps):
            count_main = sWarpMain[w]
            count_summary = sWarpSummary[w]
            total_main = total_main + count_main
            total_summary = total_summary + count_summary
            warp_base_main = warp_base_main + (count_main if Int32(w) < warp else Int32(0))
            warp_base_summary = warp_base_summary + (count_summary if Int32(w) < warp else Int32(0))

        # ---- per sequence: the flat slots and the row bases ----------------------------------
        if valid:
            length64 = Int64(length)
            row_base = running_main + warp_base_main + incl_main - rows_main
            slot_base = row_base // Int32(heads_out)
            j = Int32(0)
            while j <= last:
                offset = Int64(j) * span_tokens
                offset = offset if offset < length64 else length64
                mCuPieces[slot_base + j] = start + offset.to(Int32)
                j = j + Int32(1)
            mMainRows[b] = row_base
            mSummaryRows[b] = running_summary + warp_base_summary + incl_summary - rows_summary
        running_main = running_main + total_main
        running_summary = running_summary + total_summary
        cute.arch.barrier()
        block_start = block_start + Int32(ORDER_THREADS)
    # ---- the batch end, then padding to the capacity: consumers sizing slots from the shape --
    total_slots = running_main // Int32(heads_out)
    batch_end = Int32(mCu[num_seqs])
    tail = total_slots + tidx
    while tail <= slots:
        mCuPieces[tail] = batch_end
        tail = tail + Int32(ORDER_THREADS)
    if tidx == 0:
        mMainRows[num_seqs] = running_main
        mSummaryRows[num_seqs] = running_summary


@dataclass(frozen=True)
class ChainTableArgs:
    piece_slots: Int32
    span_budget: Int32
    heads_out: Int32
    num_seqs: Int32
    tokens: Int32
    cu_seqlens: cute.Tensor
    cu_pieces: cute.Tensor
    main_rows: cute.Tensor
    summary_rows: cute.Tensor
    main_count: cute.Tensor
    summary_count: cute.Tensor
    work_items: cute.Tensor
    work_items_summary: cute.Tensor | None
    scheduler: cute.Tensor
    rows: cute.Tensor | None
    row_count: cute.Tensor | None
    tail_rows: cute.Tensor | None


class ChainTables(TablePrologue):
    """The chain prologue (:func:`launch_chain_tables`): the table blocks build the piece table
    (:func:`piece_table_body`); block 0 then orders the main (and summary) work tables and zeroes
    the scheduler counters, and block 1 (bound ``rows``) builds the pieces' chunk row table on
    its first warp."""

    NAME = "wd_chain_tables"

    def __init__(self, b_t: int, rows_b_t: int, num_ctas: int, main_b_t: int, prefixes: bool):
        self.b_t, self.rows_b_t, self.num_ctas = b_t, rows_b_t, num_ctas
        self.main_b_t, self.prefixes = main_b_t, prefixes
        super().__init__()

    def smem_cells(self) -> dict[str, int]:
        warps = ORDER_THREADS // 32
        return {**super().smem_cells(), "warp_main": warps, "warp_summary": warps}

    @cute.jit
    def tables(self, a: ChainTableArgs, tidx: Int32):
        sKey, sIdx, sSpread = (self.buffer(name) for name in ("key", "idx", "spread"))
        b_t, heads_out = self.b_t, a.heads_out
        # Intentional race: with a chunk row table both CTAs build the piece table, storing
        # identical offsets and row bases (a function of the shared arguments alone) to the same
        # addresses. Each CTA reads them only after its own block barrier below, so any value it
        # sees is its own store or the other CTA's identical one. Serializing the build on one CTA
        # measured about +2 us end to end on chain paths (B300, Hv16 1x16384).
        piece_table_body(
            a.piece_slots, a.span_budget, b_t, heads_out, tidx, a.num_seqs, a.cu_seqlens,
            a.cu_pieces, a.main_rows, a.summary_rows, self.buffer("warp_main"),
            self.buffer("warp_summary"), self.prefixes,
        )  # fmt: skip
        cute.arch.barrier()
        n_tiles = heads_out * a.piece_slots
        if Int32(cute.arch.block_idx()[0]) == Int32(0):
            order_body(
                "chain", self.main_b_t, tidx, heads_out, n_tiles, a.cu_pieces, None, a.main_count,
                a.work_items, a.scheduler, sKey, sIdx, sSpread, num_ctas=self.num_ctas,
                mRowBase=a.main_rows,
            )  # fmt: skip
            if cutlass.const_expr(a.work_items_summary is not None):
                cute.arch.barrier()
                order_body(
                    "prefix" if cutlass.const_expr(self.prefixes) else "chain", b_t, tidx,
                    heads_out, n_tiles, a.cu_pieces, None,
                    a.main_count if cutlass.const_expr(self.prefixes) else a.summary_count,
                    a.work_items_summary, None, sKey, sIdx, sSpread, num_ctas=self.num_ctas,
                    mRowBase=a.main_rows if cutlass.const_expr(self.prefixes) else a.summary_rows,
                    mSlotRows=None if cutlass.const_expr(self.prefixes) else a.main_rows,
                )  # fmt: skip
        else:
            if cutlass.const_expr(a.rows is not None):
                if tidx < Int32(32):
                    emit_chunk_rows(self.rows_b_t, a.cu_pieces, a.rows, a.row_count, tidx)


@cute.jit
def launch_chain_tables(
    b_t: cutlass.Constexpr[int],
    piece_slots: Int32,
    span_budget: Int32,
    heads_out: Int32,
    tokens: Int32,
    cu_seqlens: cute.Tensor,
    cu_pieces: cute.Tensor,
    main_rows: cute.Tensor,
    summary_rows: cute.Tensor,
    main_count: cute.Tensor,
    summary_count: cute.Tensor,
    work_items: cute.Tensor,
    work_items_summary: cute.Tensor | None,
    scheduler: cute.Tensor,
    stream: cuda.CUstream,
    *,
    rows: cute.Tensor | None = None,
    row_count: cute.Tensor | None = None,
    rows_b_t: cutlass.Constexpr[int] = 0,
    main_b_t: cutlass.Constexpr[int] = 0,
    prefixes: cutlass.Constexpr[bool] = False,
    num_ctas: cutlass.Constexpr[int] = 0,
    tail_rows: cute.Tensor | None = None,
    checked: cutlass.Constexpr[bool] = False,
) -> None:
    """The chain prologue: check ``cu_seqlens`` against the ``tokens`` packed tokens
    (:func:`~work_tables.check_packed_offsets`), then the piece table of ``cu_seqlens`` in
    ``piece_slots`` slots under the ``span_budget`` rule (:func:`piece_table_body`) and its
    work tables. The main work table uses ``main_b_t``-token chunks when its consumer differs
    from the summary. With at most one row per consuming CTA (``num_ctas``), keep piece/head
    order rather than sorting by length. ``rows`` optionally
    lists the pieces' ``rows_b_t``-token chunks; ``tail_rows`` zeroes the inactive rows of a
    backward's gate cotangent. Callable from a launch bundle's ``@cute.jit`` host; the next
    launch waits on it through PDL. ``checked`` builds the kernel with index checks."""
    args = ChainTableArgs(
        piece_slots,
        span_budget,
        heads_out,
        Int32(cu_seqlens.shape[0] - 1),
        tokens,
        cu_seqlens,
        cu_pieces,
        main_rows,
        summary_rows,
        main_count,
        summary_count,
        work_items,
        work_items_summary,
        scheduler,
        rows,
        row_count,
        tail_rows,
    )
    ChainTables(b_t, rows_b_t, num_ctas, main_b_t or b_t, prefixes, checked=checked).launch(args, stream)


# ---- state chain -----------------------------------------------------------------------------


@cute.jit
def load_row_f32(mT, addr, cols: cutlass.Constexpr[int]):
    """``cols`` consecutive fp32 values of one state row of ``mT`` (fp32 or bf16) at
    ``addr``, read as the widest vectors the row alignment allows. Strides are only promised
    divisible by four elements (``compile_state_chain``), so an fp32 row starts 16-byte
    aligned but a bf16 one only 8-byte: a padded seed with row stride 132 puts odd rows 8 bytes
    off a 16-byte boundary. bf16 rows read 8-byte vectors at most."""
    if cutlass.const_expr(mT.element_type is Float32):
        if cutlass.const_expr(cols == 2):
            vals = ld_global_v(addr, Float32, 2)
        else:
            vals = [x for q in range(cols // 4) for x in ld_global_v(addr + Int64(16 * q), Float32, 4)]
    else:
        if cutlass.const_expr(cols == 2):
            words = ld_global_v(addr, Int32, 1)
        else:
            words = [w for q in range(cols // 4) for w in ld_global_v(addr + Int64(8 * q), Int32, 2)]
        vals = [x for word in words for x in f16x2_to_f32(word, dtype=mT.element_type)]
    return vals


@cute.jit
def store_row_f32(addr, vals, cols: cutlass.Constexpr[int]):
    """``cols`` fp32 ``vals`` to global address ``addr`` as the widest vectors."""
    if cutlass.const_expr(cols == 2):
        st_global_v(addr, vals, Float32)
    else:
        for q in cutlass.range_constexpr(cols // 4):
            st_global_v(addr + Int64(16 * q), vals[4 * q : 4 * q + 4], Float32)


@cute.jit
def store_row_shared(ptr, vals, cols: cutlass.Constexpr[int]):
    """``cols`` fp32 ``vals`` to SMEM pointer ``ptr`` as the widest vectors."""
    if cutlass.const_expr(cols == 2):
        st_shared_f32(ptr, vals)
    else:
        for q in cutlass.range_constexpr(cols // 4):
            st_shared_f32(ptr + 4 * q, vals[4 * q : 4 * q + 4])


@cute.jit
def load_row_shared(ptr, cols: cutlass.Constexpr[int]):
    """``cols`` fp32 values at SMEM pointer ``ptr`` as the widest vectors."""
    if cutlass.const_expr(cols == 2):
        return ld_shared_f32(ptr, 2)
    return [x for q in range(cols // 4) for x in ld_shared_f32(ptr + 4 * q, 4)]


@cute.jit
def element_addr(mT, i0, i1, i2, col):
    """64-bit global address of ``mT[i0, i1, i2, col]`` (unit last stride)."""
    offset = (
        Int64(i0) * Int64(mT.stride[0]) + Int64(i1) * Int64(mT.stride[1]) + Int64(i2) * Int64(mT.stride[2]) + Int64(col)
    )
    return mT.iterator.toint() + offset * Int64(mT.element_type.width // 8)


@cute.jit
def seed_row(mSeed, seed_seq, h, row, col0, cols: cutlass.Constexpr[int], bias_rows):
    """``cols`` seed values of state ``row`` from column ``col0``: ``mSeed``'s, else zero, and
    in a map chain (``bias_rows`` set) the identity on the transition rows below the bias."""
    if cutlass.const_expr(mSeed is not None):
        return load_row_f32(mSeed, element_addr(mSeed, seed_seq, h, row, col0), cols)
    if cutlass.const_expr(bias_rows is None):
        return [Float32(0.0)] * cols
    diagonal = row - Int32(bias_rows) - col0
    return [Float32(1.0) if diagonal == Int32(c) else Float32(0.0) for c in range(cols)]


@cute.jit
def bias_row(mH, slot, h, row, col0, cols: cutlass.Constexpr[int], bias_rows):
    """``cols`` values of ``H[slot, h, row]`` from column ``col0``; in a map chain the rows from
    ``bias_rows`` on, ``H``'s extent, add zero (they read a valid row and discard it)."""
    if cutlass.const_expr(bias_rows is None):
        return load_row_f32(mH, element_addr(mH, slot, h, row, col0), cols)
    vals = load_row_f32(mH, element_addr(mH, slot, h, row % Int32(bias_rows), col0), cols)
    return [v if row < Int32(bias_rows) else Float32(0.0) for v in vals]


@cute.jit
def prefetch_m(sM, mM, buf_words, slot, heads_out, h, tidx, dim_k: cutlass.Constexpr[int]):
    """``cp.async`` of ``M[slot, h]`` (contiguous ``dim_k x dim_k`` fp32) into the SMEM buffer
    at ``buf_words``, 16-byte chunks XOR-swizzled by row, then commit the group."""
    K = dim_k
    for q in cutlass.range_constexpr(K * K // 4 // CHAIN_THREADS):
        chunk_id = tidx + Int32(q * CHAIN_THREADS)
        m_row = chunk_id // Int32(K // 4)
        m_chunk = chunk_id % Int32(K // 4)
        dst = sM.iterator + (buf_words + (m_row * K + (m_chunk ^ ((m_row // Int32(4)) % Int32(8))) * Int32(4)))
        src = (
            mM.iterator
            + ((Int64(slot) * Int64(heads_out) + Int64(h)) * Int64(K) + Int64(m_row)) * Int64(K)
            + Int64(m_chunk) * Int64(4)
        )
        mlir_nvvm.cp_async_shared_global(dst.llvm_ptr, src.llvm_ptr, 16, mlir_nvvm.LoadCacheModifierKind.CG)
    cute.arch.cp_async_commit_group()


# NOTE [Dead backward summaries]
# A forward walk steps X_{j+1} = X_j @ M_j + H_j; a reverse walk steps DX_{j-1} = DX_j @ M_j^T
# + G_j. In either direction, two products may be skipped:
# - Without a final-state destination the walk only stores the incoming state at its last slot;
#   it takes one fewer step. In reverse, this skips G_0 (bprop computes d_initial_state itself).
# - Without a seed the first product starts from zero. Take H_first + 0 (G_last + 0 in reverse)
#   instead: 0 @ M can otherwise turn an overflowing transition into NaNs in a finite recurrence.
#   Map walks must still multiply: their transition rows start at the identity, not zero.
# The shared walks do this for both GDN and KDA, including the GDN staged split's reverse suffix
# walk in drivers/summary.py. KDA's backward H/M summary takes zero chunk steps at the first
# slot when saved entries replace the forward walk, and at the last without d_final_state. Its
# forward summary takes none at the last slot unless it saves the transitions for a backward.
# Its G summary computes G_0, but the reverse walk never reads it.


@cute.jit
def walk_products(count, mSeed, mFinal, bias_rows: cutlass.Constexpr):
    """Number of steps and index of the first that reads M (NOTE [Dead backward summaries])."""
    products = count - Int32(1 if cutlass.const_expr(mFinal is None) else 0)
    first = Int32(0)
    if cutlass.const_expr(mSeed is None and bias_rows is None):
        first = Int32(1) if products > Int32(0) else Int32(0)
    return products, first


@cute.jit
def chain_walk_fma(
    dim_k: cutlass.Constexpr[int],
    rows: cutlass.Constexpr[int],
    transpose: cutlass.Constexpr[bool],
    heads_out: Int32,
    mH: cute.Tensor,
    mM: cute.Tensor,
    mX: cute.Tensor | None,
    mSeed: cute.Tensor | None,
    seed_seq: Int32,
    mFinal: cute.Tensor | None,
    final_seq: Int32,
    bias_rows: cutlass.Constexpr[int | None],
    h: Int32,
    row0: Int32,
    seq_base: Int32,
    count: Int32,
    tidx: Int32,
    sWalk: cute.Tensor,
    sPart: cute.Tensor,
    sM: cute.Tensor,
):
    """State rows ``[row0, row0 + rows)`` of head ``h`` chained over the ``count`` slots from
    ``seq_base`` (see :class:`StateChain`), the state leaving the walk stored to
    ``mFinal[final_seq]`` when bound and the slots' incoming states to ``mX`` when bound."""
    K = cutlass.const_expr(dim_k)
    cols = cutlass.const_expr(K // CHAIN_LANES)
    k_slice = cutlass.const_expr(K // CHAIN_K_WARPS)
    tiles = cutlass.const_expr(k_slice // CHAIN_K_TILE)
    m_words = cutlass.const_expr(K * K)
    group_rows = cutlass.const_expr(rows // CHAIN_ROW_GROUPS)
    own_rows = cutlass.const_expr(rows // CHAIN_WARPS)
    warp = tidx // Int32(CHAIN_LANES)
    lane = tidx % Int32(CHAIN_LANES)
    k_warp = warp % Int32(CHAIN_K_WARPS)
    row_group = warp // Int32(CHAIN_K_WARPS)
    col0 = lane * Int32(cols)
    # Register tiles, row-major: the lane's ``cols`` columns of each row (k for ``m_tile``).
    acc = cute.make_rmem_tensor(cute.make_layout((group_rows, cols), stride=(cols, 1)), Float32)
    m_tile = cute.make_rmem_tensor(cute.make_layout((CHAIN_K_TILE, cols), stride=(cols, 1)), Float32)
    cur = cute.make_rmem_tensor(cute.make_layout((own_rows, cols), stride=(cols, 1)), Float32)
    piece_h = cute.make_rmem_tensor(cute.make_layout((own_rows, cols), stride=(cols, 1)), Float32)

    # ---- seeds -------------------------------------------------------------------------------
    for rr in cutlass.range_constexpr(own_rows):
        state_row = chain_row(row_group, k_warp, Int32(rr), rows)
        seed_vals = seed_row(mSeed, seed_seq, h, row0 + state_row, col0, cols, bias_rows)
        for c in cutlass.range_constexpr(cols):
            cur[rr, c] = seed_vals[c]

    # ---- walk index 0 from a zero state: H_j alone (NOTE [Dead backward summaries]) ----------
    products, first = walk_products(count, mSeed, mFinal, bias_rows)
    if first > Int32(0):
        slot = seq_base + walk_step(Int32(0), count, transpose)
        for rr in cutlass.range_constexpr(own_rows):
            row = row0 + chain_row(row_group, k_warp, Int32(rr), rows)
            if cutlass.const_expr(mX is not None):
                store_row_f32(element_addr(mX, slot, h, row, col0), [cur[rr, c] for c in range(cols)], cols)
            h_vals = bias_row(mH, slot, h, row, col0, cols, bias_rows)
            for c in cutlass.range_constexpr(cols):
                cur[rr, c] = h_vals[c] + Float32(0.0)  # H = -0 must become +0 as with a finite zero product.

    steps = products - first
    if steps > Int32(0):
        for rr in cutlass.range_constexpr(own_rows):
            state_row = chain_row(row_group, k_warp, Int32(rr), rows)
            store_row_shared(
                sWalk.iterator + walk_offset(Int32(0), state_row, col0, rows, K),
                [cur[rr, c] for c in range(cols)],
                cols,
            )
        prefetch_m(sM, mM, Int32(0), seq_base + walk_step(first, count, transpose), heads_out, h, tidx, K)

        # ---- walk ----------------------------------------------------------------------------
        j = Int32(0)
        while j < steps:
            slot = seq_base + walk_step(first + j, count, transpose)
            for rr in cutlass.range_constexpr(own_rows):
                row = row0 + chain_row(row_group, k_warp, Int32(rr), rows)
                if cutlass.const_expr(mX is not None):
                    store_row_f32(
                        element_addr(mX, slot, h, row, col0),
                        [cur[rr, c] for c in range(cols)],
                        cols,
                    )
                h_vals = bias_row(mH, slot, h, row, col0, cols, bias_rows)
                for c in cutlass.range_constexpr(cols):
                    piece_h[rr, c] = h_vals[c]
            if j + Int32(1) < steps:
                next_slot = seq_base + walk_step(first + j + Int32(1), count, transpose)
                next_buf_words = ((j + Int32(1)) % Int32(CHAIN_M_BUFFERS)) * Int32(m_words)
                prefetch_m(sM, mM, next_buf_words, next_slot, heads_out, h, tidx, K)
                cute.arch.cp_async_wait_group(1)
            else:
                cute.arch.cp_async_wait_group(0)
            cute.arch.barrier()
            buf_words = (j % Int32(CHAIN_M_BUFFERS)) * Int32(m_words)

            # ---- one sweep over the k tiles ------------------------------------------------
            acc.fill(0.0)
            for tile in cutlass.range_constexpr(tiles):
                k0 = k_warp * Int32(k_slice) + Int32(tile * CHAIN_K_TILE)
                if cutlass.const_expr(transpose):
                    for c in cutlass.range_constexpr(cols):
                        m_row = col0 + Int32(c)
                        m_vals = []
                        for v in cutlass.range_constexpr(CHAIN_K_TILE // 4):
                            m_col = k0 + Int32(4 * v)
                            m_chunk = m_col // Int32(4)
                            m_word = (
                                buf_words
                                + (m_row * K + (m_chunk ^ ((m_row // Int32(4)) % Int32(8))) * Int32(4))
                                + m_col % Int32(4)
                            )
                            m_vals += ld_shared_f32(sM.iterator + m_word, 4)
                        for kk in cutlass.range_constexpr(CHAIN_K_TILE):
                            m_tile[kk, c] = m_vals[kk]
                else:
                    for kk in cutlass.range_constexpr(CHAIN_K_TILE):
                        m_row = k0 + Int32(kk)
                        m_vals = []
                        for v in cutlass.range_constexpr(cols // min(4, cols)):
                            m_col = col0 + Int32(min(4, cols) * v)
                            m_chunk = m_col // Int32(4)
                            m_word = (
                                buf_words
                                + (m_row * K + (m_chunk ^ ((m_row // Int32(4)) % Int32(8))) * Int32(4))
                                + m_col % Int32(4)
                            )
                            m_vals += ld_shared_f32(sM.iterator + m_word, min(4, cols))
                        for c in cutlass.range_constexpr(cols):
                            m_tile[kk, c] = m_vals[c]
                for r in cutlass.range_constexpr(group_rows):
                    op_row = chain_row(row_group, Int32(0), Int32(r), rows, group=True)
                    for kq in cutlass.range_constexpr(CHAIN_K_TILE // 4):
                        x4 = ld_shared_f32(
                            sWalk.iterator + walk_offset(Int32(0), op_row, k0 + Int32(4 * kq), rows, K),
                            4,
                        )
                        for e in cutlass.range_constexpr(4):
                            for c in cutlass.range_constexpr(cols):
                                acc[r, c] = cute.math.fma(x4[e], m_tile[4 * kq + e, c], acc[r, c])

            # ---- slice partials ------------------------------------------------------------
            for r in cutlass.range_constexpr(group_rows):
                op_row = chain_row(row_group, Int32(0), Int32(r), rows, group=True)
                store_row_shared(
                    sPart.iterator + walk_offset(k_warp, op_row, col0, rows, K),
                    [acc[r, c] for c in range(cols)],
                    cols,
                )
            cute.arch.barrier()

            # ---- owned rows: H_j plus the four slice partials in slice order ---------------
            for rr in cutlass.range_constexpr(own_rows):
                op_row = chain_row(row_group, k_warp, Int32(rr), rows)
                total = [piece_h[rr, c] for c in range(cols)]
                for w2 in cutlass.range_constexpr(CHAIN_K_WARPS):
                    part = load_row_shared(sPart.iterator + walk_offset(Int32(w2), op_row, col0, rows, K), cols)
                    for c in cutlass.range_constexpr(cols):
                        total[c] = total[c] + part[c]
                for c in cutlass.range_constexpr(cols):
                    cur[rr, c] = total[c]
                store_row_shared(sWalk.iterator + walk_offset(Int32(0), op_row, col0, rows, K), total, cols)
            cute.arch.barrier()
            j = j + Int32(1)

    # ---- the state leaving the walk: the final state, else the last slot's incoming state ----
    exit_slot = seq_base + walk_step(count - Int32(1), count, transpose)
    for rr in cutlass.range_constexpr(own_rows):
        row = row0 + chain_row(row_group, k_warp, Int32(rr), rows)
        vals = [cur[rr, c] for c in range(cols)]
        if cutlass.const_expr(mFinal is not None):
            store_row_f32(element_addr(mFinal, final_seq, h, row, col0), vals, cols)
        elif cutlass.const_expr(mX is not None):
            store_row_f32(element_addr(mX, exit_slot, h, row, col0), vals, cols)


@cute.jit
def chain_row(row_group, k_warp, r, rows: cutlass.Constexpr[int], group: cutlass.Constexpr[bool] = False):
    """State row of the FMA walk: warp (row group, K slice) owns rows ``r`` of its slice, and
    reads rows ``r`` of its whole row group in the sweep (``group``)."""
    group_rows = rows // CHAIN_ROW_GROUPS
    own_rows = rows // CHAIN_WARPS
    if cutlass.const_expr(group):
        layout = cute.make_layout((CHAIN_ROW_GROUPS, group_rows), stride=(group_rows, 1))
        return cute.crd2idx((row_group, r), layout)
    layout = cute.make_layout((CHAIN_ROW_GROUPS, CHAIN_K_WARPS, own_rows), stride=(group_rows, own_rows, 1))
    return cute.crd2idx((row_group, k_warp, r), layout)


@cute.jit
def walk_offset(k_warp, row, col, rows: cutlass.Constexpr[int], dim_k: cutlass.Constexpr[int]):
    """Word offset of ``(row, col)`` of K slice ``k_warp``'s partial (0 for the walk state) in the
    FMA walk's ``[CHAIN_K_WARPS, rows, K]`` fp32 SMEM tiles."""
    layout = cute.make_layout((CHAIN_K_WARPS, rows, dim_k), stride=(rows * dim_k, dim_k, 1))
    return cute.crd2idx((k_warp, row, col), layout)


@cute.jit
def m_swizzle(row, dim_k: cutlass.Constexpr[int], transpose: cutlass.Constexpr[bool]):
    """XOR applied to the 16-byte chunk index of SMEM row ``row`` of ``M`` so each 16-byte
    gather of :func:`chain_operands` hits distinct bank groups: the forward reads rows ``4``
    apart (swizzle ``2 t``), the transposed chain rows :func:`chain_n_tiles` apart."""
    if cutlass.const_expr(transpose):
        return ((row // Int32(chain_n_tiles(dim_k))) % Int32(2)) * Int32(4)
    return ((row // Int32(4)) % Int32(4)) * Int32(2)


def chain_n_tiles(dim_k: int) -> int:
    """8-column mma tiles per warp: the warps split the ``dim_k`` output columns."""
    return dim_k // (8 * CHAIN_MMA_WARPS)


@cute.jit
def prefetch_m_tile(sM, mM, buf_words, slot, heads_out, h, tidx, dst_words, dim_k: cutlass.Constexpr[int]):
    """``cp.async`` of ``M[slot, h]`` (contiguous ``dim_k x dim_k`` fp32) into the SMEM buffer
    at ``buf_words``, then commit the group: thread ``tid`` copies chunks ``tid + q *
    CHAIN_MMA_THREADS`` to the swizzled word offsets ``dst_words[q % P] + (q // P) * P *
    CHAIN_MMA_THREADS * 4`` of the swizzle period ``P = len(dst_words)`` (:func:`m_copy_words`)."""
    K = dim_k
    src = mM.iterator + ((Int64(slot) * Int64(heads_out) + Int64(h)) * Int64(K * K) + Int64(tidx) * Int64(4))
    period = cutlass.const_expr(len(dst_words))
    for q in cutlass.range_constexpr(K * K // 4 // CHAIN_MMA_THREADS):
        dst = sM.iterator + (buf_words + dst_words[q % period] + Int32((q // period) * period * 4 * CHAIN_MMA_THREADS))
        mlir_nvvm.cp_async_shared_global(
            dst.llvm_ptr,
            (src + Int64(q * 4 * CHAIN_MMA_THREADS)).llvm_ptr,
            16,
            mlir_nvvm.LoadCacheModifierKind.CG,
        )
    cute.arch.cp_async_commit_group()


@cute.jit
def m_copy_words(tidx, dim_k: cutlass.Constexpr[int], transpose: cutlass.Constexpr[bool]):
    """Swizzled SMEM word offsets of thread ``tidx``'s :func:`prefetch_m_tile` chunks over one
    period of the swizzle, which repeats every 16 rows."""
    passes = cutlass.const_expr(max(1, 16 * dim_k // 4 // CHAIN_MMA_THREADS))
    words = []
    for q in cutlass.range_constexpr(passes):
        chunk = tidx + Int32(q * CHAIN_MMA_THREADS)
        row = chunk // Int32(dim_k // 4)
        words.append(row * Int32(dim_k) + ((chunk % Int32(dim_k // 4)) ^ m_swizzle(row, dim_k, transpose)) * Int32(4))
    return words


@cute.jit
def walk_step(i, count, transpose: cutlass.Constexpr[bool]):
    """Slot offset of walk index ``i``: forward from the first slot, transposed from the last."""
    return i if cutlass.const_expr(not transpose) else count - Int32(1) - i


@cute.jit
def chain_walk_mma(
    dim_k: cutlass.Constexpr[int],
    rows: cutlass.Constexpr[int],
    transpose: cutlass.Constexpr[bool],
    heads_out: Int32,
    mH: cute.Tensor,
    mM: cute.Tensor,
    mX: cute.Tensor | None,
    mSeed: cute.Tensor | None,
    seed_seq: Int32,
    mFinal: cute.Tensor | None,
    final_seq: Int32,
    bias_rows: cutlass.Constexpr[int | None],
    h: Int32,
    row0: Int32,
    seq_base: Int32,
    count: Int32,
    tidx: Int32,
    sX: cute.Tensor,
    sM: cute.Tensor,
):
    """State rows ``[row0, row0 + rows)`` of head ``h`` chained over the ``count`` slots from
    ``seq_base`` (see :class:`StateChain`) on tensor cores.

    Each step is ``X @ M_j`` (``M_j^T`` transposed) on m16n8k8 tf32 mma.sync in 3xTF32
    (``hi * hi + hi * lo + lo * hi``, fp32 accurate). Warp ``w`` owns output columns
    ``[w * K / W, (w + 1) * K / W)`` over the whole k range, so no partials cross warps; of its
    ``T = K / (8 W)`` n tiles, tile ``nt`` column ``v`` is ``w * K / W + T * v + nt``, which
    gives lane ``(g, t) = (lane // 4, lane % 4)`` the ``T`` contiguous B columns ``T * g + nt``
    and the ``2 T`` contiguous output columns ``2 T t + e``. In k step ``2 kc + s`` the lane
    takes k ``16 kc + 4 t + 2 s`` for the fragment's k slot ``t`` and the next k for slot ``t +
    4``. The state is kept in SMEM in that A fragment order (one 16-byte fragment per lane and
    k step) in two buffers swapped each step; ``M_j`` arrives by ``cp.async``
    ``CHAIN_MMA_M_BUFFERS - 1`` steps ahead; one CTA barrier per step. With ``mFinal`` bound
    the state leaving the walk lands at ``mFinal[final_seq]``; without ``mX`` only it is stored."""
    K = cutlass.const_expr(dim_k)
    n_tiles = cutlass.const_expr(chain_n_tiles(K))
    m_tiles = cutlass.const_expr(rows // 16)
    k_chunks = cutlass.const_expr(K // 16)
    x_words = cutlass.const_expr(rows * K)
    m_words = cutlass.const_expr(K * K)
    frag = cutlass.const_expr(m_tiles * n_tiles * 4)
    row_cols = cutlass.const_expr(2 * n_tiles)
    warp = tidx // Int32(CHAIN_LANES)
    lane = tidx % Int32(CHAIN_LANES)
    g = lane // Int32(4)
    t = lane % Int32(4)
    n_base = warp * Int32(K // CHAIN_MMA_WARPS)
    # A fragment blocks (128 words each) of k chunk kc: per m tile, the two k-step parities.
    a_blocks = [[[(mt * k_chunks + kc) * 2 + s for s in range(2)] for mt in range(m_tiles)] for kc in range(k_chunks)]
    # Per (term, k-step parity) accumulators: hi * hi, hi * lo and lo * hi.
    acc = cute.make_rmem_tensor((6 * frag,), Float32)
    # The lane's state: rows (m tile, half) = mt * 16 + 8 * half + g, columns col0 + e.
    cur = cute.make_rmem_tensor((m_tiles * 2 * row_cols,), Float32)
    state_rows = [Int32(mt * 16 + half * 8) + g for mt in range(m_tiles) for half in range(2)]
    col0 = n_base + t * Int32(row_cols)
    # Its A-order SMEM words, column pair p = (col0 + 2 p, + 1): k chunk, k-step parity and the
    # lane (g, t') holding them as k slots t', t' + 4.
    x_out_words = []
    for p in cutlass.range_constexpr(n_tiles):
        col = col0 + Int32(2 * p)
        x_out_words.append(
            ((col // Int32(16)) * Int32(2) + (col % Int32(4)) // Int32(2)) * Int32(128)
            + (g * Int32(4) + (col % Int32(16)) // Int32(4)) * Int32(4)
        )
    # Swizzled word offsets of the lane's M gathers: transposed, rows n_base + T g + nt from
    # chunk 4 kc + t, at 4 (kc ^ (g % 2)) + t; forward, rows 16 kc + 4 t + e (swizzle 2 t) from
    # column n_base + T g.
    b_col = n_base + Int32(n_tiles) * g
    if cutlass.const_expr(transpose):
        parity = g % Int32(2)
        b_words = [b_col * Int32(K) + Int32(16) * (Int32(p) ^ parity) + t * Int32(4) for p in range(2)]
    else:
        b_words = [t * Int32(4 * K) + ((b_col // Int32(4)) ^ (t * Int32(2))) * Int32(4) + b_col % Int32(4)]
    copy_words = m_copy_words(tidx, K, transpose)

    # ---- seeds -------------------------------------------------------------------------------
    for r in cutlass.range_constexpr(m_tiles * 2):
        vals = seed_row(mSeed, seed_seq, h, row0 + state_rows[r], col0, row_cols, bias_rows)
        for e in cutlass.range_constexpr(row_cols):
            cur[r * row_cols + e] = vals[e]

    # ---- walk index 0 from a zero state: H_j alone (NOTE [Dead backward summaries]) ----------
    products, first = walk_products(count, mSeed, mFinal, bias_rows)
    if first > Int32(0):
        slot = seq_base + walk_step(Int32(0), count, transpose)
        for r in cutlass.range_constexpr(m_tiles * 2):
            row = row0 + state_rows[r]
            if cutlass.const_expr(mX is not None):
                store_row_f32(
                    element_addr(mX, slot, h, row, col0),
                    [cur[r * row_cols + e] for e in range(row_cols)],
                    row_cols,
                )
            h_vals = bias_row(mH, slot, h, row, col0, row_cols, bias_rows)
            for e in cutlass.range_constexpr(row_cols):
                cur[r * row_cols + e] = h_vals[e] + Float32(0.0)  # Preserve the zero product's signed-zero behavior.

    steps = products - first
    if steps > Int32(0):
        # M of step j sits in buffer j % CHAIN_MMA_M_BUFFERS; a step without a prefetch commits
        # an empty group so the wait below always leaves the same groups in flight.
        for j in cutlass.range_constexpr(CHAIN_MMA_M_BUFFERS - 1):
            if Int32(j) < steps:
                prefetch_m_tile(
                    sM,
                    mM,
                    Int32(j * m_words),
                    seq_base + walk_step(first + Int32(j), count, transpose),
                    heads_out,
                    h,
                    tidx,
                    copy_words,
                    K,
                )
            else:
                cute.arch.cp_async_commit_group()
        publish_state(sX, Int32(0), cur, x_out_words, m_tiles, n_tiles, K)

        # ---- walk ----------------------------------------------------------------------------
        i = Int32(0)
        while i < steps:
            slot = seq_base + walk_step(first + i, count, transpose)
            cute.arch.cp_async_wait_group(CHAIN_MMA_M_BUFFERS - 2)
            cute.arch.barrier()
            # After the copy wait (which would also wait for these loads) and ahead of the next
            # copies (which would delay them).
            piece_h = []
            for r in cutlass.range_constexpr(m_tiles * 2):
                row = row0 + state_rows[r]
                if cutlass.const_expr(mX is not None):
                    store_row_f32(
                        element_addr(mX, slot, h, row, col0),
                        [cur[r * row_cols + e] for e in range(row_cols)],
                        row_cols,
                    )
                piece_h += bias_row(mH, slot, h, row, col0, row_cols, bias_rows)
            ahead = i + Int32(CHAIN_MMA_M_BUFFERS - 1)
            if ahead < steps:
                prefetch_m_tile(
                    sM,
                    mM,
                    (ahead % Int32(CHAIN_MMA_M_BUFFERS)) * Int32(m_words),
                    seq_base + walk_step(first + ahead, count, transpose),
                    heads_out,
                    h,
                    tidx,
                    copy_words,
                    K,
                )
            else:
                cute.arch.cp_async_commit_group()
            m_ptr = sM.iterator + (i % Int32(CHAIN_MMA_M_BUFFERS)) * Int32(m_words)
            x_ptr = sX.iterator + (i % Int32(2)) * Int32(x_words) + lane * Int32(4)

            # ---- X @ M over 16-wide k chunks; chunk kc + 1 loads while kc multiplies --------
            acc.fill(0.0)
            operands = chain_operands(x_ptr, m_ptr, a_blocks[0], b_words, 0, n_tiles, K, transpose)
            for kc in cutlass.range_constexpr(k_chunks):
                a_hi, w_vals = operands
                if cutlass.const_expr(kc + 1 < k_chunks):
                    operands = chain_operands(x_ptr, m_ptr, a_blocks[kc + 1], b_words, kc + 1, n_tiles, K, transpose)
                a_lo = [[[tf32_lo(x) for x in a] for a in pair] for pair in a_hi]
                for nt in cutlass.range_constexpr(n_tiles):
                    w_lo = [tf32_lo(w) for w in w_vals[nt]]
                    for mt in cutlass.range_constexpr(m_tiles):
                        f = (mt * n_tiles + nt) * 4
                        for s in cutlass.range_constexpr(2):
                            b_hi = w_vals[nt][2 * s : 2 * s + 2]
                            b_lo = w_lo[2 * s : 2 * s + 2]
                            for term, (a_op, b_op) in enumerate(
                                (
                                    (a_hi[mt][s], b_hi),
                                    (a_hi[mt][s], b_lo),
                                    (a_lo[mt][s], b_hi),
                                )
                            ):
                                base = (term * 2 + s) * frag + f
                                out = mma_tf32([acc[base + q] for q in range(4)], a_op, b_op)
                                for q in cutlass.range_constexpr(4):
                                    acc[base + q] = out[q]

            # ---- H_j plus the products, published for the next step -------------------------
            # Fragment value q of (mt, nt) is row half q // 2, column (q % 2) * T + nt.
            for mt in cutlass.range_constexpr(m_tiles):
                for nt in cutlass.range_constexpr(n_tiles):
                    for q in cutlass.range_constexpr(4):
                        f = (mt * n_tiles + nt) * 4 + q
                        c = ((mt * 2 + q // 2) * row_cols) + (q % 2) * n_tiles + nt
                        small = (acc[2 * frag + f] + acc[3 * frag + f]) + (acc[4 * frag + f] + acc[5 * frag + f])
                        cur[c] = piece_h[c] + ((acc[f] + acc[frag + f]) + small)
            publish_state(
                sX,
                Int32(x_words) - (i % Int32(2)) * Int32(x_words),
                cur,
                x_out_words,
                m_tiles,
                n_tiles,
                K,
            )
            i = i + Int32(1)

    # ---- the state leaving the walk: the final state, else the last slot's incoming state ----
    exit_slot = seq_base + walk_step(count - Int32(1), count, transpose)
    for r in cutlass.range_constexpr(m_tiles * 2):
        row = row0 + state_rows[r]
        vals = [cur[r * row_cols + e] for e in range(row_cols)]
        if cutlass.const_expr(mFinal is not None):
            store_row_f32(element_addr(mFinal, final_seq, h, row, col0), vals, row_cols)
        elif cutlass.const_expr(mX is not None):
            store_row_f32(element_addr(mX, exit_slot, h, row, col0), vals, row_cols)


@cute.jit
def chain_walk_scalar(
    dim_k: cutlass.Constexpr[int],
    rows: cutlass.Constexpr[int],
    transpose: cutlass.Constexpr[bool],
    heads_out: Int32,
    mH: cute.Tensor,
    mL: cute.Tensor,
    mX: cute.Tensor | None,
    mSeed: cute.Tensor | None,
    seed_seq: Int32,
    mFinal: cute.Tensor | None,
    final_seq: Int32,
    bias_rows: cutlass.Constexpr[int | None],
    h: Int32,
    row0: Int32,
    seq_base: Int32,
    count: Int32,
    tidx: Int32,
):
    """State rows ``[row0, row0 + rows)`` of head ``h`` chained over the ``count`` slots from
    ``seq_base`` by scalar transitions: ``X <- 2**L * X + H[slot]`` with ``L = mL[slot, h]``
    applied through ``mamba2_decay.exp2_factors``. The elements are independent, so thread ``tidx``
    keeps its ``rows * dim_k / CHAIN_THREADS`` consecutive elements of one row in registers:
    no SMEM, no barriers. Seeds, ``mX`` and ``mFinal`` as in :func:`chain_walk_fma`; there is
    no map chain (``bias_rows`` None)."""
    cols = cutlass.const_expr(rows * dim_k // CHAIN_THREADS)
    first = tidx * Int32(cols)
    row = row0 + first // Int32(dim_k)
    col0 = first % Int32(dim_k)
    cur = cute.make_rmem_tensor((cols,), Float32)
    seed_vals = seed_row(mSeed, seed_seq, h, row, col0, cols, bias_rows)
    for c in cutlass.range_constexpr(cols):
        cur[c] = seed_vals[c]

    # A one-slot walk only copies its seed, unless the state leaving the slot is wanted.
    if count == Int32(1 if cutlass.const_expr(mFinal is None) else 0):
        if cutlass.const_expr(mX is not None):
            store_row_f32(element_addr(mX, seq_base, h, row, col0), [cur[c] for c in range(cols)], cols)
    else:
        i = Int32(0)
        while i < count:
            slot = seq_base + walk_step(i, count, transpose)
            if cutlass.const_expr(mX is not None):
                store_row_f32(element_addr(mX, slot, h, row, col0), [cur[c] for c in range(cols)], cols)
            factors = exp2_factors(Float32(mL[slot, h]))
            piece_h = load_row_f32(mH, element_addr(mH, slot, h, row, col0), cols)
            for c in cutlass.range_constexpr(cols):
                cur[c] = cur[c] * factors[0] * factors[1] * factors[2] + piece_h[c]
            i = i + Int32(1)
        if cutlass.const_expr(mFinal is not None):
            store_row_f32(element_addr(mFinal, final_seq, h, row, col0), [cur[c] for c in range(cols)], cols)


@cute.jit
def chain_operands(
    x_ptr,
    m_ptr,
    blocks,
    b_words,
    kc: cutlass.Constexpr[int],
    n_tiles: cutlass.Constexpr[int],
    dim_k: cutlass.Constexpr[int],
    transpose: cutlass.Constexpr[bool],
):
    """``(a, w)`` of k chunk ``kc`` (see :func:`chain_walk`): the state's A fragments per (m
    tile, k-step parity) and, per n tile, the M words ``w[nt][e]`` at k ``16 kc + 4 t + e``."""
    a = [[ld_shared_f32(x_ptr + Int32(block * 128), 4) for block in pair] for pair in blocks]
    if cutlass.const_expr(transpose):
        w = [ld_shared_f32(m_ptr + (b_words[kc % 2] + Int32(nt * dim_k + 32 * (kc // 2))), 4) for nt in range(n_tiles)]
    else:
        rows = [ld_shared_f32(m_ptr + (b_words[0] + Int32((16 * kc + e) * dim_k)), n_tiles) for e in range(4)]
        w = [[rows[e][nt] for e in range(4)] for nt in range(n_tiles)]
    return a, w


@cute.jit
def publish_state(
    sX,
    buf_words,
    cur,
    x_out_words,
    m_tiles: cutlass.Constexpr[int],
    n_tiles: cutlass.Constexpr[int],
    dim_k: cutlass.Constexpr[int],
):
    """Store the lane's state ``cur`` into the state buffer at ``buf_words`` in A fragment
    order: rows ``g`` and ``g + 8`` of a column pair, ``(X[g, c], X[g + 8, c], X[g, c + 1],
    X[g + 8, c + 1])``, are one A fragment of the next step."""
    row_cols = cutlass.const_expr(2 * n_tiles)
    for mt in cutlass.range_constexpr(m_tiles):
        lo, hi = (mt * 2) * row_cols, (mt * 2 + 1) * row_cols
        for p in cutlass.range_constexpr(n_tiles):
            vals = [cur[lo + 2 * p], cur[hi + 2 * p], cur[lo + 2 * p + 1], cur[hi + 2 * p + 1]]
            word = buf_words + x_out_words[p] + Int32(mt * dim_k // 16 * 2 * 128)
            st_shared_f32(sX.iterator + word, vals)


@dataclass(frozen=True)
class ChainParams:
    """The tensors one chain launch reads and writes, and the walk's SMEM buffers."""

    heads_out: Int32
    mH: cute.Tensor
    mM: cute.Tensor
    mX: cute.Tensor | None
    mSeed: cute.Tensor | None
    mMainRows: cute.Tensor
    mSeedIndices: cute.Tensor | None
    mG: cute.Tensor | None
    mDX: cute.Tensor | None
    mDSeed: cute.Tensor | None
    mFinal: cute.Tensor | None
    walk: tuple  # (sX, sM) for the tensor-core walk, (sWalk, sPart, sM) for FMA, () scalar


class StateChain(WarpSpecialized):
    """The state chain: CTA ``(seq, h, c)`` chains state rows ``first_row + [c * rows, (c + 1) *
    rows)`` over the sequence's flat slots ``main_rows[seq] // HO .. main_rows[seq + 1] // HO``,
    writing each slot's incoming state to ``X`` (when bound) and, with ``mFinal`` bound, the state
    leaving the walk (past the last slot, the first when transposed) to ``mFinal[seq]``. With
    ``bias_rows`` set the
    chain composes affine maps: ``H`` holds only the state's first ``bias_rows`` rows (a map's
    bias), and the ``dim_k`` rows below them take no bias and, without a seed, start at the
    identity (the map's transition). Blocks of a multiple of 16 rows run on tensor cores
    (:func:``chain_walk_mma``, four warps); 8-row blocks, which give few-head grids twice the
    CTAs, on FMA (:func:``chain_walk_fma``: eight warps, two row groups times four k slices,
    lane ``l`` owning ``K / 32`` columns; each ``M_j`` is staged whole in SMEM by
    double-buffered ``cp.async`` and read as 8-wide k tiles, the four slice partials added to
    ``H_j`` in slice order by the row owner). A one-slot sequence copies its seed into ``X``.
    With ``paired`` the grid's ``c`` extent doubles: its lower half runs this chain forward and
    its upper half the transposed chain of ``(mG, mDX, mDSeed)`` over the same ``M``, the
    backward's two independent chains in one launch. A ``scalar`` chain reads ``M`` as each
    piece's log2 decay ``[slots, HO]`` and walks on FMA without SMEM
    (:func:`chain_walk_scalar`, eight warps); it composes no maps but pairs like the others.

    Not warp-specialized: one role of all the CTA's warps runs the walk. warpdrive supplies the
    kernel structure (the work item from a ``OneShot`` cursor whose ``PdlWait`` readiness is the
    launch's ``griddepcontrol.wait``, and the walk's SMEM declared in ``smem_plan`` and bound in
    ``begin_roles``); the walk itself stays raw. Its buffers belong to no channel, so no
    warpdrive check covers their lifetimes: ``M`` stages arrive by ``cp.async`` groups
    ``CHAIN_MMA_M_BUFFERS - 1`` (FMA: ``CHAIN_M_BUFFERS - 1``) steps ahead, a stage is
    overwritten only after the CTA barrier that follows the wait for its group, and the state
    buffers alternate (tensor cores) or are fenced by the same per-step barriers (FMA)."""

    def __init__(
        self,
        dim_v: int,
        dim_k: int,
        rows: int,
        transpose: bool,
        paired: bool = False,
        bias_rows: int | None = None,
        first_row: int = 0,
        scalar: bool = False,
    ):
        if paired and transpose:
            raise ValueError("the paired launch chains forward and transposed")
        if paired and first_row:
            raise ValueError("the paired launch chains every state row")
        if not 0 <= first_row < dim_v:
            raise ValueError(f"first_row must name one of the {dim_v} state rows, got {first_row}")
        if scalar:
            if bias_rows is not None:
                raise ValueError("a scalar-transition chain composes no maps")
            cols, spare = divmod(rows * dim_k, CHAIN_THREADS)
            if spare or cols not in CHAIN_SCALAR_COLS or dim_k % cols:
                raise ValueError(f"{rows}-row blocks of {dim_k} columns do not split over threads")
        elif rows % 16 and rows % CHAIN_WARPS:
            raise ValueError(f"{rows}-row blocks from row {first_row} do not tile {dim_v} rows")
        if dim_v % rows or first_row % rows:
            raise ValueError(f"{rows}-row blocks from row {first_row} do not tile {dim_v} rows")
        self.dim_v, self.dim_k, self.rows, self.transpose = dim_v, dim_k, rows, transpose
        self.paired, self.bias_rows, self.first_row = paired, bias_rows, first_row
        self.scalar = scalar
        self.mma = rows % 16 == 0 and not scalar
        if not self.mma:
            self.roles = {"walk": RoleConfig(range(CHAIN_WARPS), raw=True)}
        # The scalar walk keeps its state in registers and declares no SMEM.
        self.smem_plan = SmemPlan()
        if self.mma:
            self.smem_plan.buffer("X", Float32)  # the state, two alternating copies
            self.smem_plan.buffer("M", Float32, align=128)  # CHAIN_MMA_M_BUFFERS stages
        elif not scalar:
            self.smem_plan.buffer("Walk", Float32)
            self.smem_plan.buffer("Part", Float32)  # the four k slices' partials
            self.smem_plan.buffer("M", Float32, align=128)  # CHAIN_M_BUFFERS stages
        self.work = WorkStream(schedule=OneShot(grid="3d"), ready=PdlWait())

    def get_name(self) -> str:
        return (
            f"wd_state_chain_k{self.dim_k}_r{self.rows}_t{int(self.transpose)}"
            f"_p{int(self.paired)}_b{self.bias_rows or 0}_f{self.first_row}"
        ) + ("_s1" if self.scalar else "")

    def walk_layouts(self) -> dict:
        """Contiguous buffers with their stage (or slice) mode outermost; the walks address them
        by word offset from the base."""
        K, rows = self.dim_k, self.rows
        if self.scalar:
            return {}
        if self.mma:
            return {
                "X": cute.make_layout((rows * K, 2)),
                "M": cute.make_layout((K * K, CHAIN_MMA_M_BUFFERS)),
            }
        return {
            "Walk": cute.make_layout((rows * K, 1)),
            "Part": cute.make_layout((rows * K, CHAIN_K_WARPS)),
            "M": cute.make_layout((K * K, CHAIN_M_BUFFERS)),
        }

    @role(warps=range(CHAIN_MMA_WARPS), raw=True)
    @cute.jit
    def walk(self, params: ChainParams, me: Local):
        """Every warp: walk the CTA's row block (see the class docstring). A raw role: one item
        per CTA from ``single_item()``, the walk's synchronization its own. The grid is exactly
        the item space, so every CTA's item is valid."""
        K, rows, bias_rows = self.dim_k, self.rows, self.bias_rows
        if cutlass.const_expr(self.scalar):
            walk_fn = chain_walk_scalar
        elif cutlass.const_expr(self.mma):
            walk_fn = chain_walk_mma
        else:
            walk_fn = chain_walk_fma
        _, (seq, h, row_block) = self.work.single_item()
        seed_seq = seq
        if cutlass.const_expr(params.mSeedIndices is not None):
            seed_seq = Int32(params.mSeedIndices[seq])
        row_base = Int32(params.mMainRows[seq])
        seq_base = row_base // params.heads_out
        filled = (Int32(params.mMainRows[seq + 1]) - row_base) // params.heads_out
        count = filled if filled > Int32(0) else Int32(1)
        walk_args = (seq_base, count, me.tid, *params.walk)
        ho, mM = params.heads_out, params.mM
        if cutlass.const_expr(not self.paired):
            walk_fn(
                K, rows, self.transpose, ho, params.mH, mM, params.mX, params.mSeed,
                seed_seq, params.mFinal, seq, bias_rows, h,
                Int32(self.first_row) + row_block * Int32(rows), *walk_args,
            )  # fmt: skip
        else:
            blocks = Int32(self.dim_v // rows)
            if row_block < blocks:
                walk_fn(
                    K, rows, False, ho, params.mH, mM, params.mX, params.mSeed, seed_seq,
                    None, seq, None, h, row_block * Int32(rows), *walk_args,
                )  # fmt: skip
            else:
                walk_fn(
                    K, rows, True, ho, params.mG, mM, params.mDX, params.mDSeed, seed_seq,
                    None, seq, None, h, (row_block - blocks) * Int32(rows), *walk_args,
                )  # fmt: skip

    @cute.kernel
    def kernel(
        self,
        heads_out: Int32,
        mH: cute.Tensor,
        mM: cute.Tensor,
        mX: cute.Tensor | None,
        mSeed: cute.Tensor | None,
        mMainRows: cute.Tensor,
        mSeedIndices: cute.Tensor | None,
        mG: cute.Tensor | None,
        mDX: cute.Tensor | None,
        mDSeed: cute.Tensor | None,
        mFinal: cute.Tensor | None,
        bound,
    ):
        layouts = self.walk_layouts()
        self.begin_roles(work=bound, layouts=layouts)
        params = ChainParams(
            heads_out, mH, mM, mX, mSeed, mMainRows, mSeedIndices, mG, mDX, mDSeed, mFinal,
            tuple(self.buffer(name) for name in layouts),
        )  # fmt: skip
        self.run_roles(params, entry_sync=False)
        cute.arch.griddepcontrol_launch_dependents()

    @cute.jit
    def launch(
        self,
        heads_out: Int32,
        num_seqs: Int32,
        mH: cute.Tensor,
        mM: cute.Tensor,
        mX: cute.Tensor | None,
        mSeed: cute.Tensor | None,
        mMainRows: cute.Tensor,
        mSeedIndices: cute.Tensor | None,
        mG: cute.Tensor | None,
        mDX: cute.Tensor | None,
        mDSeed: cute.Tensor | None,
        mFinal: cute.Tensor | None,
        stream: cuda.CUstream,
    ):
        """Launch the chain with programmatic dependent launch; callable from a launch bundle's
        ``@cute.jit`` host."""
        chains = 2 if cutlass.const_expr(self.paired) else 1
        blocks = (self.dim_v - self.first_row) // self.rows
        bound = self.work.bind((num_seqs, heads_out, chains * blocks))
        config = self.launch_config(bound)
        # The chain has always launched without a cluster attribute; an explicit 1x1x1 cluster
        # measured 0.1-0.35 us slower per small paired chain on GB300.
        del config["cluster"]
        self.kernel.set_name_prefix(self.get_name())
        self.kernel(
            heads_out, mH, mM, mX, mSeed, mMainRows, mSeedIndices, mG, mDX, mDSeed, mFinal,
            bound,
        ).launch(**config, stream=stream, use_pdl=True)  # fmt: skip


@cute.jit
def launch_state_chain(
    dim_v: cutlass.Constexpr[int],
    dim_k: cutlass.Constexpr[int],
    rows: cutlass.Constexpr[int],
    transpose: cutlass.Constexpr[bool],
    heads_out: Int32,
    num_seqs: Int32,
    mH: cute.Tensor,
    mM: cute.Tensor,
    mX: cute.Tensor | None,
    mSeed: cute.Tensor | None,
    mMainRows: cute.Tensor,
    mSeedIndices: cute.Tensor | None,
    stream: cuda.CUstream,
    *,
    reverse: tuple | None = None,
    final: cute.Tensor | None = None,
    bias_rows: cutlass.Constexpr[int | None] = None,
    first_row: cutlass.Constexpr[int] = 0,
    checked: cutlass.Constexpr[bool] = False,
    scalar: cutlass.Constexpr[bool] = False,
) -> None:
    """Chain the pieces' summaries into every slot's incoming state ``X`` (``transpose``: the
    backward recurrence over ``M^T``, last slot first), seeded by ``mSeed`` (zero when None,
    row ``mSeedIndices[seq]`` when bound); ``rows`` from :func:`chain_rows_per_cta`. With
    ``reverse = (mG, mDX, mDSeed)`` the same launch also runs the transposed chain of ``mG``
    over ``mM`` into ``mDX`` (``transpose`` must be False). ``final`` (``[num_seqs, HO, V,
    K]``) receives each sequence's state leaving its walk: the composition of all its slots;
    with ``final``, ``mX`` may be None to store only it.
    ``bias_rows = dim_v - dim_k``, ``mH``'s row extent, makes it a map chain (see
    :class:`StateChain`); from no seed, ``final`` is then each sequence's ``[bias;
    transition]`` composed over its slots. A nonzero ``first_row`` chains only the state rows from
    it on into ``final`` (and ``mX``): their other rows are left unwritten, and each chained row
    has the bits of a full launch. ``scalar`` reads ``mM`` as the pieces' log2 decays
    ``[slots, HO]`` (:func:`chain_walk_scalar`). Callable from a launch bundle's ``@cute.jit``
    host."""
    assert mX is not None or final is not None, "the chain must store some state"
    if cutlass.const_expr(reverse is not None):
        assert not transpose, "the paired launch chains forward and transposed"
        assert final is None and mX is not None, "the paired launch keeps no final state"
    mG, mDX, mDSeed = reverse if cutlass.const_expr(reverse is not None) else (None,) * 3
    if cutlass.const_expr(bias_rows is not None):
        assert bias_rows == dim_v - dim_k and reverse is None, "a map chain runs alone"
    StateChain(
        dim_v, dim_k, rows, transpose, reverse is not None, bias_rows, first_row, scalar, checked=checked
    ).launch(
        heads_out, num_seqs, mH, mM, mX, mSeed, mMainRows, mSeedIndices, mG, mDX, mDSeed, final,
        stream,
    )  # fmt: skip


# ---- standalone entry points -----------------------------------------------------------------


def _int32_vector(sym):
    return make_fake_compact_tensor(cutlass.Int32, (sym(),), assumed_align=4)


@jit_cache
def compile_chain_tables(
    b_t: int,
    summary: bool,
    rows_b_t: int,
    use_int64_offsets: bool,
    checked: bool = False,
):
    """Compile :func:`launch_chain_tables`; every extent is symbolic (int64 with
    ``use_int64_offsets``)."""
    sym = cute.sym_int64 if use_int64_offsets else cute.sym_int

    @cute.jit
    def entry(
        piece_slots,
        span_budget,
        heads_out,
        tokens,
        cu,
        cu_pieces,
        main_rows,
        summary_rows,
        main_count,
        summary_count,
        items,
        items_summary,
        sched,
        rows,
        row_count,
        stream,
    ):
        launch_chain_tables(
            b_t,
            piece_slots,
            span_budget,
            heads_out,
            tokens,
            cu,
            cu_pieces,
            main_rows,
            summary_rows,
            main_count,
            summary_count,
            items,
            items_summary,
            sched,
            stream,
            rows=rows,
            row_count=row_count,
            rows_b_t=rows_b_t,
            checked=checked,
        )

    def table():
        return make_fake_compact_tensor(cutlass.Int32, (sym(), WORK_ITEM_FIELDS), assumed_align=4)

    return compile_tvm_ffi(
        entry,
        *(Int32(0) for _ in range(4)),
        *(_int32_vector(sym) for _ in range(6)),
        table(),
        table() if summary else None,
        _int32_vector(sym),
        make_fake_strided_tensor(cutlass.Int32, (sym(), 4), contiguous_dim=None) if rows_b_t else None,
        _int32_vector(sym) if rows_b_t else None,
        opt_level=OPT_LEVEL,
        name=f"wd_chain_tables_{b_t}_{int(summary)}_{rows_b_t}_i64{int(use_int64_offsets)}"
        + ("_checked" if checked else ""),
    )


def build_chain_tables(
    cu_seqlens: torch.Tensor,
    piece_table: dict,
    *,
    piece_slots: int,
    heads_out: int,
    b_t: int,
    span_budget: int = 0,
    rows: torch.Tensor | None = None,
    row_count: torch.Tensor | None = None,
    rows_b_t: int = 0,
    tokens: int = INT32_MAX,
    use_int64_offsets: bool = False,
    checked: bool = False,
) -> None:
    """Run :func:`launch_chain_tables` standalone over the ``piece_table`` buffers (keys
    ``cu_pieces``, ``main_rows``, ``summary_rows``, ``main_count``, ``summary_count``,
    ``work_items``, optional ``work_items_summary``, ``scheduler``). ``tokens`` bounds
    ``cu_seqlens[-1]``; the default bounds nothing. ``checked`` runs the kernel's
    index-checked build; a positive ``span_budget`` builds the length-aware piece table. Raises
    ``ValueError`` before launching when the slots or work tables cannot hold the rule's
    fullest table (:func:`min_piece_slots`), or when an offset or row-base vector has another
    length: the kernels read their extents from the shapes."""
    num_seqs = cu_seqlens.shape[0] - 1
    if span_budget < 0:
        raise ValueError(f"span_budget must be non-negative, got {span_budget}")
    min_slots = min_piece_slots(num_seqs, span_budget)
    if piece_slots < min_slots:
        raise ValueError(f"{num_seqs} sequences need at least {min_slots} piece slots, got {piece_slots}")
    summary = piece_table.get("work_items_summary")
    capacities = {
        "cu_pieces": piece_slots + 1,
        "main_rows": num_seqs + 1,
        "summary_rows": num_seqs + 1,
        "work_items": piece_slots * heads_out,
        "work_items_summary": piece_slots * heads_out if summary is not None else 0,
    }
    exact = ("cu_pieces", "main_rows", "summary_rows")
    for name, need in capacities.items():
        got = piece_table[name].shape[0] if need else 0
        if got < need or (name in exact and got != need):
            raise ValueError(
                f"{name} needs {'exactly ' if name in exact else ''}{need} rows for "
                f"{piece_slots} piece slots, got {got}"
            )
    fn = compile_chain_tables(b_t, summary is not None, rows_b_t, use_int64_offsets, checked)
    fn(
        piece_slots,
        span_budget,
        heads_out,
        tokens,
        cu_seqlens,
        piece_table["cu_pieces"],
        piece_table["main_rows"],
        piece_table["summary_rows"],
        piece_table["main_count"],
        piece_table["summary_count"],
        piece_table["work_items"],
        summary,
        piece_table["scheduler"],
        rows,
        row_count,
    )


@jit_cache
def compile_state_chain(
    dim_v: int,
    dim_k: int,
    rows: int,
    transpose: bool,
    seed_dtype_name: str | None,
    routed: bool,
    use_int64_offsets: bool,
    paired: bool = False,
    reverse_seed_dtype_name: str | None = None,
    final: bool = False,
    bias_rows: int | None = None,
    slot_states: bool = True,
    first_row: int = 0,
    checked: bool = False,
    scalar: bool = False,
):
    """Compile :func:`launch_state_chain`, ``paired`` with its transposed chain, with a
    ``final`` state, as a map chain over ``bias_rows`` bias rows, or without the
    ``slot_states`` (``X``) when only ``final`` is wanted, from state row ``first_row``, with
    ``scalar`` transitions; every extent but ``V`` / ``K`` is symbolic (int64 with
    ``use_int64_offsets``). ``checked`` builds the index-checked kernel."""
    sym = cute.sym_int64 if use_int64_offsets else cute.sym_int

    @cute.jit
    def entry(
        heads_out,
        num_seqs,
        mH,
        mM,
        mX,
        mSeed,
        mMainRows,
        mSeedIndices,
        mG,
        mDX,
        mDSeed,
        mFinal,
        stream,
    ):
        launch_state_chain(
            dim_v,
            dim_k,
            rows,
            transpose,
            heads_out,
            num_seqs,
            mH,
            mM,
            mX,
            mSeed,
            mMainRows,
            mSeedIndices,
            stream,
            reverse=(mG, mDX, mDSeed) if paired else None,
            final=mFinal,
            bias_rows=bias_rows,
            first_row=first_row,
            checked=checked,
            scalar=scalar,
        )

    def state(dtype, d):
        return make_fake_strided_tensor(
            dtype,
            (sym(), sym(), d, dim_k),
            stride_divisibility=4,
            assumed_align=16,
        )

    def seed_state(dtype_name):
        return None if dtype_name is None else state(getattr(cutlass, dtype_name), dim_v)

    if scalar:
        transition = make_fake_compact_tensor(Float32, (sym(), sym()), assumed_align=4)
    else:
        transition = make_fake_compact_tensor(Float32, (sym(), sym(), dim_k, dim_k), assumed_align=16)

    return compile_tvm_ffi(
        entry,
        Int32(0),
        Int32(0),
        state(Float32, bias_rows or dim_v),
        transition,
        state(Float32, dim_v) if slot_states else None,
        seed_state(seed_dtype_name),
        _int32_vector(sym),
        _int32_vector(sym) if routed else None,
        state(Float32, dim_v) if paired else None,
        state(Float32, dim_v) if paired else None,
        seed_state(reverse_seed_dtype_name),
        state(Float32, dim_v) if final else None,
        opt_level=OPT_LEVEL,
        name=f"wd_state_chain_{dim_v}_{dim_k}_{rows}_{int(transpose)}_"
        f"{(seed_dtype_name or 'none').lower()}_{int(routed)}_i64{int(use_int64_offsets)}_"
        f"p{int(paired)}{(reverse_seed_dtype_name or 'none').lower()}_f{int(final)}"
        f"_b{bias_rows or 0}_x{int(slot_states)}_r{first_row}"
        + ("_s1" if scalar else "")
        + ("_checked" if checked else ""),
    )


def state_chain(
    state_h: torch.Tensor,
    state_m: torch.Tensor,
    state_x: torch.Tensor | None,
    main_rows: torch.Tensor,
    *,
    seed: torch.Tensor | None = None,
    seed_indices: torch.Tensor | None = None,
    transpose: bool = False,
    rows: int | None = None,
    use_int64_offsets: bool = False,
    reverse: tuple | None = None,
    final: torch.Tensor | None = None,
    first_row: int = 0,
    checked: bool = False,
) -> None:
    """Run :func:`launch_state_chain` standalone: ``state_x[slot]`` receives every slot's
    incoming state from ``state_h`` / ``state_m`` and the per-sequence ``seed``; ``reverse =
    (state_g, state_dx, dseed)`` pairs it with the transposed chain of ``state_g``, and
    ``final[seq]`` receives the state leaving each sequence's walk; ``state_x=None`` stores only
    that. Both receive the state rows from ``first_row`` on. A ``state_h`` with ``dim_k`` fewer rows than the states
    runs a map chain (:func:`launch_state_chain`); a ``[slots, HO]`` ``state_m`` of log2 decays a
    scalar-transition chain."""
    _, heads_out, dim_v, dim_k = (final if state_x is None else state_x).shape
    bias_rows = state_h.shape[2] if state_h.shape[2] != dim_v else None
    scalar = state_m.ndim == 2
    num_seqs = main_rows.numel() - 1
    # The scalar walk reads state_m[slot, h] for every slot and head it walks.
    if scalar and tuple(state_m.shape) != (state_h.shape[0], heads_out):
        raise ValueError(
            f"a scalar state_m must hold one log2 decay per slot and head, "
            f"{(state_h.shape[0], heads_out)}, got {tuple(state_m.shape)}"
        )
    # The grid runs one CTA row per sequence of main_rows and stores final[seq].
    if final is not None and tuple(final.shape) != (num_seqs, heads_out, dim_v, dim_k):
        raise ValueError(
            f"final must hold {num_seqs} sequences' {heads_out} x {dim_v} x {dim_k} states, got {tuple(final.shape)}"
        )
    if rows is None:
        rows = chain_rows_per_cta(
            dim_v,
            dim_k,
            num_seqs,
            heads_out,
            torch.cuda.get_device_properties(state_h.device).multi_processor_count,
            chains=1 if reverse is None else 2,
            bias_rows=bias_rows,
            scalar=scalar,
            first_row=first_row if scalar else 0,
        )

    def seed_type(tensor):
        return None if tensor is None else CUTE_DTYPES[STATE_NAMES[tensor.dtype]].__name__

    state_g, state_dx, dseed = (None,) * 3 if reverse is None else reverse
    fn = compile_state_chain(
        dim_v,
        dim_k,
        rows,
        transpose,
        seed_type(seed),
        seed_indices is not None,
        use_int64_offsets,
        reverse is not None,
        seed_type(dseed),
        final is not None,
        bias_rows,
        state_x is not None,
        first_row,
        checked,
        scalar,
    )
    fn(
        heads_out,
        num_seqs,
        state_h,
        state_m,
        state_x,
        seed,
        main_rows,
        seed_indices,
        state_g,
        state_dx,
        dseed,
        final,
    )
