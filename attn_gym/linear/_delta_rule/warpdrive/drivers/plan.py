# SPDX-License-Identifier: BSD-3-Clause

"""Plans, scratch buffers and kernel operands shared by the GDN and KDA drivers.

The plans and scratch buffers are pure functions of one call's shapes and device. The plan
schemes are memoized on the full shape (and SM count); a call's scratch buffers are views of one
allocation (``carve``). The compiled launches are cached by the kernel builders on their static
configuration.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass, replace
from typing import NamedTuple

import cutlass
import torch

from attn_gym._backends.arch import get_device_properties
from attn_gym._backends.cute.utils import align_tensor_base
from attn_gym.utils import cdiv
from attn_gym.warpdrive.cache import module_source_digest
from attn_gym.warpdrive.primitives.ragged_tma import DESCRIPTOR_WORDS, tma_slot_rows

from ..piece_chain import (
    CHAIN_MAX_PIECES,
    CHAIN_MIN_PIECES,
    CHAIN_MIN_PIECES_REVERSE,
    choose_pieces,
    min_piece_slots,
    piece_table_layout,
)
from ..work_tables import (
    WORK_ITEM_FIELDS,
    chunk_scratch_rows,
    compute_ideal_chunks,
    max_work_items,
)
from .entry_states import entry_state_shape

# Value tiles of the unchained d_v split.
DV_SPLIT_TILES = 2

# NOTE [Chain plans]
# A forward or backward either scans each (sequence, head) uncut (the forward as the d_v split,
# the backward as the uncut table) or cuts sequences into pieces and chains their states. The
# host picks the plan from the shape alone (tokens, num_seqs, heads_out, SM count); lengths stay on
# the device. The regime is how many SMs one wave gives each (sequence, head):
#
#   slots = num_sm // (num_seqs * heads_out)
#
#   slots >= 3 | exact chain if it pays (Cost), each direction on its own; else uncut
#   -----------+-------------------------------------------------------------------------------
#   slots == 2 | forward uncut; backward a two-piece exact chain if its two_piece fit pays,
#              |   else uncut
#              | a forward that saves its piece states, and the backward reading them, with a
#              |   mean length >= paired_tokens: both take the length-aware table (Paired)
#   -----------+-------------------------------------------------------------------------------
#   slots < 2  | the length-aware chain for a mean length >= length_aware_tokens when
#              |   num_sm // heads_out >= 2 (Length-aware); else uncut
#
# (3 and 2 are CHAIN_MIN_PIECES and CHAIN_MIN_PIECES_REVERSE.) ``_chain_table`` checks Paired,
# then the exact chain, then Length-aware. Each driver sets its ChainCost per direction and head
# dimension and its two mean-length thresholds (None turns that chain off) beside one another.
#
# Cost. An exact chain of ``pieces`` slots per sequence runs x = tokens / (num_seqs * pieces)
# tokens per slot, but its summaries, state chain and extra launches make each token dearer and
# add fixed work. In tokens of the unchained plan it replaces, which costs x * pieces on the
# critical path, the chain costs
#
#     x * (cost.piece + CHAIN_FILL_COST * fill) + cost.overhead_tokens
#
# where fill = min(1, num_seqs * pieces * heads_out / num_sm) is the share of the SMs the chain
# grid occupies (a full grid slows every piece); the plan chains when that is cheaper. Each
# driver's ChainCost was fitted on a 152-SM GB300 (SM103) to CUDA-graph timings, BF16, no state
# (benchmarks/warpdrive_chain_plans.py, 2026-11-12): at D=128 single sequences 1x{512..16384} at H
# in {2..48} and 2-8 sequence packs up to 64 tiles, at D=64 (GDN) 1x{512..16384} at H in {2..64}
# and 2-8 sequence packs up to 128 tiles. At the geometry's piece count the chosen plan was never
# more than 2% slower than the faster of the two at D=128, and at D=64 never slower. GDN's D=128
# backward fits two pieces separately (``two_piece``, see its driver).
#
# Length-aware. At slots < 2 no sequence gets two slots of a shared wave, so neither direction
# chains exactly and the longest sequence scans serially. The length-aware chain (NOTE
# [Length-aware pieces] in piece_chain) cuts only sequences at least two per-head SM shares long.
# Since the host sees no lengths, a balanced pack pays the chain's fixed cost for one slot per
# sequence; the driver's minimum mean length (``length_aware_tokens``) bounds that. The table holds
# min_piece_slots = num_seqs + num_sm // heads_out slots, the most its pieces fill. Both directions
# take the same plan and build the same table from the lengths, so the forward hands its backward
# its chain's X and M (``saved_states``), never uncut-forward entry states.
#
# Paired. At slots == 2 the backward may chain two pieces but the forward does not, so a training
# step can pair an uncut forward with a backward that rebuilds the summaries and forward state
# chain itself. A driver may pass ``paired_tokens`` for a forward that saves its piece states and
# the backward reading them: both then take the length-aware table, so the forward keeps its X and
# M and the backward runs neither the summary nor the forward state chain. It wins on skewed packs
# (the long sequence no longer scans serially) and, from a minimum mean length, on balanced ones.
# A forward that saves nothing never takes it: lengths stay on the device, and there a balanced
# pack runs the d_v split 1.2-1.6x faster than any chain while a skewed pack of the same shape
# runs the chain several times faster, so no shape rule serves both (NOTE [Device plan rule]).
CHAIN_FILL_COST = 1.5

# NOTE [Device plan rule]
# In the dead zone (two slots per sequence and head, NOTE [Chain plans]) the best forward plan
# depends on the lengths, which only the device knows. So the work table can choose there
# (``work_tables.choose_device_plan``): scan every sequence whole (uncut), or cut the long ones
# into pieces and chain them. Two packs of one shape, on 152 SMs with 32 heads at D=128:
#
#             256 + 0 chunks                               128 + 128 chunks
#     uncut   [==============================] 256         [==============] 128
#                                                          [==============]
#     chain   [======]                                     [======]
#             [======]                                     [======]
#             [======]                                     [======]
#             [======] 64, costs 217                       [======] 64, costs 202
#             217 < 256: chain                             202 > 128: uncut
#
# Pieces follow NOTE [Length-aware pieces] in piece_chain:
#
#     budget = num_sm // heads_out                  SMs per head            152 // 32 = 4
#     span   = max(1, ceil(total_chunks / budget))  shortest piece allowed  256 / 4 = 64
#     count  = max(1, chunks // span)               pieces of one sequence  256 // 64 = 4
#     piece  = ceil(chunks / count)                 chunks in each of them  256 / 4 = 64
#
# Each plan costs its longest serial run, in chunks; the chain also pays NOTE [Chain plans]'s price:
#
#     uncut = longest sequence
#     chain = longest piece * (cost.piece + CHAIN_FILL_COST * fill)
#             + cost.overhead_tokens / b_t + cost.device_margin_chunks
#     fill  = min(1, sum(count) * heads_out / num_sm)      (an upper bound: a sequence may fill fewer)
#
# The chain must be cheaper; a tie stays uncut. ``PlanRule`` compares these exactly, so the host
# and the device always agree.
#
# Host gate (``chain_can_win``). The host knows only the capacity C = ceil(T / b_t): cu_seqlens may
# end earlier (CUDA-graph padding). It settles on uncut when no pack of up to C chunks can chain.
# Say the longest sequence has m chunks in k pieces. The gate tries only the best case for each k:
#
#   - 2 <= k <= min(budget, C). One piece saves nothing (cost.piece >= 1), and m // span
#     never exceeds budget.
#   - Longest piece ceil(m / k) and num_seqs - 1 + k pieces in all. Neither can be smaller, and
#     the chain only costs more as they grow.
#   - m = C or the last multiple of k. The saving climbs with m until ceil(m / k) steps up, and if
#     any peak wins, the last one does:
#
#         saving           /|
#                   /|    / |  /  m = C
#            /|    / |   /  | /
#           / |   /  |  /   |/
#          /  |  /   | /
#         ----k------2k-----3k---- m
#
# The gate can't use C's own span: a shorter pack can have a shorter span and so finer pieces (132
# active chunks have span 33 and cut into four 33s; 133 have span 34 and cut into three 45s).


class ChainCost(NamedTuple):
    """One driver direction's chain cost; see NOTE [Chain plans]."""

    piece: float  # unchained tokens per chain token on an idle grid
    overhead_tokens: int
    two_piece: tuple[float, int] | None = None  # (full-wave fill charge, fixed tokens)
    device_margin_chunks: int = 0  # only for the conditional chain, never the host plan


class PlanRule(NamedTuple):
    """Decides whether the chain beats the uncut plan (NOTE [Device plan rule]). The host gate and
    the work-table kernel, which is compiled for one rule, both run :meth:`chain_wins`."""

    cost: ChainCost
    num_sm: int
    b_t: int  # tokens per chunk

    def chain_wins(self, longest, piece, filled, heads_out):
        """Whether the chain is cheaper: ``longest`` and ``piece`` in chunks, ``filled`` slots per
        head. Python ints on the host, Float64 in the kernel.

        The fill is a share of the SMs. Multiplying both sides by ``num_sm`` avoids that division,
        and the fitted costs are multiples of 1/8, so doubles hold every term exactly and the host
        and the GPU agree even on ties."""
        cost, num_sm = self.cost, self.num_sm
        fixed_tokens = cost.overhead_tokens + self.b_t * cost.device_margin_chunks
        busy_sms = cutlass.min(filled * heads_out, num_sm)
        uncut = longest * self.b_t * num_sm
        chain = piece * self.b_t * (cost.piece * num_sm + CHAIN_FILL_COST * busy_sms) + fixed_tokens * num_sm
        return uncut > chain

    def __cute_cache_key__(self):
        # The work table traces chain_wins from this module, outside its own imports.
        return tuple(self), module_source_digest(__name__)


def chain_can_win(tokens: int, num_seqs: int, heads_out: int, rule: PlanRule) -> bool:
    """Whether a pack of ``num_seqs`` sequences within ``tokens`` tokens (``cu_seqlens`` may end
    before them) might let the device rule pick the chain. False rules that out for every such
    pack and settles the uncut plan on the host; True can be conservative (NOTE [Device plan
    rule])."""
    capacity = cdiv(tokens, rule.b_t)
    for count in range(2, min(rule.num_sm // heads_out, capacity) + 1):
        for longest in (capacity, capacity - capacity % count):
            if rule.chain_wins(longest, cdiv(longest, count), num_seqs - 1 + count, heads_out):
                return True
    return False


# NOTE [Summary split cost]
# One block scans each (sequence, head). With one long sequence and four heads, that's only
# four blocks. Shorter pieces let more blocks work at once, but each extra piece adds a step
# when we combine the results. Split only if the estimated time beats the uncut scan.
#
# We estimate the chunks per sequence (n) from the average length, without reading device
# offsets or gates. Try piece sizes of at least SUMMARY_MIN_TOKENS, with enough SMs to run
# the estimated pieces in one wave. In units of one chunk of the uncut scan, compare:
#
#   uncut: n
#   split: span * (1 + cost.fill * fill) + ceil(n / span) * cost.compose + cost.overhead
#
# Here span is chunks per piece; fill is the estimated fraction of SMs busy scanning pieces.
#
# Each SummaryCost was fitted on a 152-SM GB300 (SM103) to CUDA-graph timings of the summary
# entry points, BF16, 1 and 2 subsequences of 512-16384 tokens at 1-16 heads, spans of 2-152
# pieces (2026-11-13). Over those 240 shapes the chosen span was within 8% of the fastest one
# (or of uncut where that won) except GDN's forward on 2x4096 tokens at 16 heads, left uncut at
# 1.2x the best split. No measured winner had pieces shorter than SUMMARY_MIN_TOKENS. The reverse
# summaries run the forward's plan so that their R is the forward's A transposed bit for bit;
# with their two summaries overlapped, that measured 0.73-1.06x the time of the reverse plans
# fitted before (1x256-8192 and 2x4096 tokens at 4-16 heads).
SUMMARY_MIN_TOKENS = 128


class SummaryCost(NamedTuple):
    """One summary direction's split cost; see NOTE [Summary split cost]."""

    compose: float  # one composition step, in summary chunk steps
    overhead: float  # the planner, scratch clears and the chain's fixed cost, in chunk steps
    fill: float  # slowdown of a piece's chunk steps on a full grid


def summary_span(tokens: int, num_seqs: int, heads: int, device, *, b_t: int, cost: SummaryCost) -> int:
    """Chunks per piece of a split summary, 0 to run every subsequence uncut (see NOTE
    [Summary split cost])."""
    return _summary_span(tokens, num_seqs, heads, _num_sm(device), b_t, cost)


@functools.lru_cache(maxsize=256)
def _summary_span(tokens: int, num_seqs: int, heads: int, num_sm: int, b_t: int, cost: SummaryCost) -> int:
    num_seqs = max(1, num_seqs)
    chunks = -(-tokens // (b_t * num_seqs))
    wave = num_sm // max(1, heads)
    best, best_cost = 0, chunks - cost.overhead
    for pieces in range(2, wave // num_seqs + 1):
        span = -(-chunks // pieces)
        if span * b_t < SUMMARY_MIN_TOKENS:
            break
        fill = min(1.0, num_seqs * pieces * heads / num_sm)
        split = span * (1 + cost.fill * fill) + -(-chunks // span) * cost.compose
        if split < best_cost:
            best, best_cost = span, split
    return best


# A scratch buffer's ``(shape, dtype)``; ``carve`` makes the buffers of one call.
Spec = tuple[tuple[int, ...], torch.dtype]
# Byte alignment of every carved view; the TMA descriptor slots and KDA's prep operands assume 128.
SCRATCH_ALIGN = 128


def carve(device, *specs: Spec | None) -> tuple[torch.Tensor | None, ...]:
    """One uninitialized, compact, ``SCRATCH_ALIGN``-aligned view per spec (None for None), all
    of one allocation. The sizes come from host shapes, never from device contents, so a
    CUDA-graph capture replays the same buffer."""
    nbytes, layout = _scratch_layout(specs)
    buffer = torch.empty(nbytes, dtype=torch.uint8, device=device)
    typed = {}
    views = []
    for part in layout:
        if part is None:
            views.append(None)
            continue
        dtype, shape, strides, offset = part
        if dtype not in typed:
            typed[dtype] = buffer.view(dtype)
        views.append(typed[dtype].as_strided(shape, strides, offset))
    return tuple(views)


@functools.lru_cache(maxsize=256)
def _scratch_layout(specs: tuple[Spec | None, ...]) -> tuple[int, tuple]:
    """``carve``'s allocation size in bytes and ``(dtype, shape, strides, element offset)`` per
    spec, with the strides ``torch.empty`` gives. Memoized for the calls that repeat a shape,
    such as fixed-batch decode steps: a hit costs about 0.2 us and a miss 3-7 us."""
    layout, end = [], 0
    for spec in specs:
        if spec is None:
            layout.append(None)
            continue
        shape, dtype = spec
        start = -(-end // SCRATCH_ALIGN) * SCRATCH_ALIGN
        strides, step = [], 1
        for size in reversed(shape):
            strides.append(step)
            step *= max(size, 1)
        layout.append((dtype, shape, tuple(reversed(strides)), start // dtype.itemsize))
        end = start + math.prod(shape) * dtype.itemsize
    return -(-end // SCRATCH_ALIGN) * SCRATCH_ALIGN, tuple(layout)


def kernel_operands(*tensors: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """The operands as the kernels read them: detached from autograd, which never differentiates
    them (inference operands arrive untracked and skip the alias), on 16-byte aligned bases
    (``align_tensor_base``)."""
    return tuple(align_tensor_base(t.detach() if t.requires_grad else t) for t in tensors)


def int32(n: int, device) -> torch.Tensor:
    return torch.empty(n, dtype=torch.int32, device=device)


def counters(n: int) -> Spec:
    """``n`` int32 counter cells, which their kernels zero before use."""
    return (n,), torch.int32


def work_table(rows: int) -> Spec:
    """A ``[rows, WORK_ITEM_FIELDS]`` work-item table.

    The warpdrive kernels index the table and count its items in int32, so a call that would
    plan ``2**31`` table elements or more is rejected here, before any planner runs.
    """
    limit = torch.iinfo(torch.int32).max // WORK_ITEM_FIELDS
    if rows > limit:
        raise ValueError(
            f"warpdrive needs {rows:,} work items for this call (one per sequence, head and "
            f"piece), but its int32 work table holds at most {limit:,}; split the call into "
            "fewer sequences"
        )
    return (rows, WORK_ITEM_FIELDS), torch.int32


def work_item_table(rows: int, device) -> torch.Tensor:
    """Allocate a ``work_table`` on its own."""
    shape, dtype = work_table(rows)
    return torch.empty(shape, dtype=dtype, device=device)


def _num_sm(device) -> int:
    return get_device_properties(device).multi_processor_count


@functools.lru_cache(maxsize=256)
def _chain_pieces(
    tokens: int,
    num_seqs: int,
    heads_out: int,
    num_sm: int,
    b_t: int,
    cost: ChainCost,
    *,
    reverse: bool = False,
) -> int:
    """Pieces per sequence of the exact chain, 0 when it would not pay for itself (see NOTE
    [Chain plans])."""
    pieces = choose_pieces(
        num_seqs=num_seqs,
        heads_out=heads_out,
        num_sm=num_sm,
        total_tokens=tokens,
        b_t=b_t,
        reverse=reverse,
    )
    if not pieces:
        return 0
    fill = min(1.0, num_seqs * pieces * heads_out / num_sm)
    tokens_per_piece = tokens / (num_seqs * pieces)
    if pieces == 2 and cost.two_piece is not None:
        fill_charge, fixed_tokens = cost.two_piece
        return 2 if tokens_per_piece * (2 - fill_charge * fill) >= fixed_tokens else 0
    saved = tokens_per_piece * (pieces - cost.piece - CHAIN_FILL_COST * fill)
    return pieces if saved >= cost.overhead_tokens else 0


def _mean_reaches(tokens: int, num_seqs: int, min_mean_tokens: int | None) -> bool:
    """Whether the pack's mean length reaches ``min_mean_tokens``; never when it is None."""
    return min_mean_tokens is not None and tokens >= min_mean_tokens * max(1, num_seqs)


def dead_zone(num_seqs: int, heads_out: int, num_sm: int) -> bool:
    """Two slots per sequence and head, where the backward may chain and the forward does not
    (NOTE [Chain plans])."""
    return CHAIN_MIN_PIECES_REVERSE <= num_sm // (max(1, num_seqs) * heads_out) < CHAIN_MIN_PIECES


def length_aware_chain(tokens: int, num_seqs: int, heads_out: int, num_sm: int, min_mean_tokens: int | None) -> bool:
    """Whether the shape takes the length-aware chain (NOTE [Chain plans])."""
    return (
        _mean_reaches(tokens, num_seqs, min_mean_tokens)
        and num_sm // heads_out >= 2
        and num_sm // (max(1, num_seqs) * heads_out) < CHAIN_MIN_PIECES_REVERSE
    )


class PieceTable(NamedTuple):
    """A chain plan's piece table: ``slots`` sizes ``cu_pieces``, the work tables and the piece
    states; ``span_budget`` 0 spreads one shared wave over them, else it is the per-head SM
    budget of the length-aware rule (NOTE [Length-aware pieces] in piece_chain)."""

    slots: int
    span_budget: int = 0


class DeviceChain(NamedTuple):
    """The length-aware chain a device plan may run instead of the uncut table, and the rule the
    work table picks it by, the one the host gate checked (NOTE [Device plan rule])."""

    table: PieceTable
    rule: PlanRule


def _length_aware_table(num_seqs: int, heads_out: int, num_sm: int) -> PieceTable:
    """The length-aware chain's table: an SM budget per head (NOTE [Length-aware pieces])."""
    budget = num_sm // heads_out
    return PieceTable(min_piece_slots(num_seqs, budget), budget)


def _chain_table(
    tokens: int,
    num_seqs: int,
    heads_out: int,
    num_sm: int,
    b_t: int,
    cost: ChainCost,
    length_aware_tokens: int | None,
    paired_tokens: int | None,
    *,
    reverse: bool,
) -> PieceTable | None:
    """The length-aware table for the paired dead-zone chain (NOTE [Chain plans]),
    else the exact chain's table if it pays, else the length-aware chain's for packs of a mean
    length of at least ``length_aware_tokens`` (NOTE [Chain plans]), else None."""
    if _mean_reaches(tokens, num_seqs, paired_tokens) and dead_zone(num_seqs, heads_out, num_sm):
        return _length_aware_table(num_seqs, heads_out, num_sm)
    pieces = _chain_pieces(tokens, num_seqs, heads_out, num_sm, b_t, cost, reverse=reverse)
    if pieces:
        return PieceTable(num_seqs * pieces)
    if length_aware_chain(tokens, num_seqs, heads_out, num_sm, length_aware_tokens):
        return _length_aware_table(num_seqs, heads_out, num_sm)
    return None


@dataclass
class ForwardPlan:
    """Forward scheme for one (shape, device): the exact chain over ``chain``, or an uncut table
    whose tiles optionally split d_v. Plans are shape-dependent by design; bitwise ownership
    invariance holds within a plan. Each driver subclasses this with a ``build`` over its own
    tile size. An uncut plan with a ``device_chain`` leaves the choice between itself and that
    length-aware chain to the work table (NOTE [Device plan rule])."""

    chain: PieceTable | None
    tiles_per_head: int
    num_sm: int
    device_chain: DeviceChain | None = None

    @classmethod
    def for_shape(
        cls,
        tokens: int,
        num_seqs: int,
        heads_out: int,
        dim_v: int,
        device,
        *,
        b_t: int,
        chain_cost: ChainCost,
        length_aware_tokens: int | None = None,
        paired_tokens: int | None = None,
        device_plan: bool = False,
    ):
        """The chain of ``_chain_table``, else uncut. Pass ``paired_tokens`` only for a forward
        that saves its piece states for the backward (NOTE [Chain plans]). With
        ``device_plan``, an uncut plan in the dead zone whose packs might chain carries the
        length-aware chain as its ``device_chain`` (NOTE [Device plan rule])."""
        num_sm = _num_sm(device)
        table = _chain_table(
            tokens,
            num_seqs,
            heads_out,
            num_sm,
            b_t,
            chain_cost,
            length_aware_tokens,
            paired_tokens,
            reverse=False,
        )
        if table:
            return cls(table, 1, num_sm)
        plan = cls.uncut(num_seqs, heads_out, dim_v, num_sm)
        if not (device_plan and dead_zone(num_seqs, heads_out, num_sm)):
            return plan
        rule = PlanRule(chain_cost, num_sm, b_t)
        if not chain_can_win(tokens, num_seqs, heads_out, rule):
            return plan
        return replace(plan, device_chain=DeviceChain(_length_aware_table(num_seqs, heads_out, num_sm), rule))

    @classmethod
    def invariant(cls, num_seqs: int, heads_out: int, dim_v: int, device):
        """Scan each sequence without chaining pieces. Splitting the value dimension is safe:
        the tiles repeat the same key-side math and update independent state rows. KDA's driver
        disables shared prep because it changes how those state updates round."""
        # TODO: To parallelize a long sequence without depending on its neighbors, choose piece
        # boundaries from its own length. The work table must have room for those pieces without
        # charging short sequences the fixed cost of a chain.
        return cls.uncut(num_seqs, heads_out, dim_v, _num_sm(device))

    @classmethod
    def uncut(cls, num_seqs: int, heads_out: int, dim_v: int, num_sm: int):
        """The unchained plan, for shapes the chain does not serve or loses on.

        Upstream splits d_v only at a slot budget of exactly two; any unchained plan whose two
        CTAs per tile fit in one wave gains (GDN 1x2048: 67 -> 58 us, 1x8192: 220 -> 193 us).
        """
        dv = dim_v == 128 and num_sm // (num_seqs * heads_out) >= DV_SPLIT_TILES
        return cls(None, DV_SPLIT_TILES if dv else 1, num_sm)


@dataclass
class BackwardPlan:
    """Uncut or exact-chain backward scheme for one shape; mirrors ``ForwardPlan``."""

    chain: PieceTable | None
    num_sm: int

    @classmethod
    def for_shape(
        cls,
        tokens: int,
        num_seqs: int,
        heads_out: int,
        device,
        *,
        b_t: int,
        chain_cost: ChainCost,
        length_aware_tokens: int | None = None,
        paired_tokens: int | None = None,
    ):
        """See ``ForwardPlan.for_shape``; pass the forward's ``length_aware_tokens``, and its
        ``paired_tokens`` only when reading the piece states that forward saved."""
        num_sm = _num_sm(device)
        table = _chain_table(
            tokens,
            num_seqs,
            heads_out,
            num_sm,
            b_t,
            chain_cost,
            length_aware_tokens,
            paired_tokens,
            reverse=True,
        )
        return cls(table, num_sm)

    @classmethod
    def invariant(cls, device):
        """The uncut plan ``batch_invariant`` runs; see ``ForwardPlan.invariant``."""
        return cls(None, _num_sm(device))


def split_scratch(
    split: bool,
    tokens: int,
    num_seqs: int,
    heads_out: int,
    num_sm: int,
    n_tiles: int,
    b_t: int,
) -> tuple[int | None, int, Spec | None, Spec | None]:
    """``(ideal_chunks, work_item_rows, item_scratch, chunk_scratch)`` of the warmup work table,
    the scratch as specs; without ``split`` one row per tile and no scratch."""
    if not split:
        return None, n_tiles, None, None
    ideal = compute_ideal_chunks(tokens, heads_out, num_sm, b_t)
    rows = max_work_items(tokens, num_seqs, heads_out, ideal, b_t, num_sm)
    chunk_scratch = (chunk_scratch_rows(tokens, num_seqs, b_t), heads_out), torch.float32
    return ideal, rows, work_table(rows), chunk_scratch


def tma_slots(*, tensors: int, b_t: int, keys: int) -> Spec:
    """One TMA descriptor slot buffer shared by the kernels of a forward or backward call. They
    run one after another, or beside a kernel that claims no item and so writes no slot (NOTE
    [Device plan forward] in ``drivers.forward``); each uses at most ``tensors`` ragged tensors and
    ``keys`` item keys (ordering contract: ``ragged_tma.segment_descriptors``). Every slot is
    written before use."""
    return (max(tma_slot_rows(tensors, b_t, keys), 1), DESCRIPTOR_WORDS), torch.int64


def saved_states(forward: ForwardPlan, backward: BackwardPlan, *, entries: bool) -> str | None:
    """The piece states a forward of plan ``forward`` hands a backward of plan ``backward``
    (NOTE [Piece entry states] in ``drivers.kda``):

    - ``"chain"``: both chain the same piece table, shared-wave or length-aware (NOTE
      [Chain plans]), so the forward keeps its ``X`` and ``M`` for exactly the
      pieces the backward recomputes.
    - ``"entries"`` (only with ``entries``, KDA): an uncut forward stores the state entering
      each backward piece; only the shared-wave table has the forward's mirror
      (``piece_chain.sequence_pieces``).
    - None otherwise.
    """
    if not backward.chain:
        return None
    if forward.chain == backward.chain:
        return "chain"
    if entries and not forward.chain and not backward.chain.span_budget:
        return "entries"
    return None


def saved_rows(forward: ForwardPlan, backward: BackwardPlan, *, entries: bool) -> int:
    """Rows of the piece states of ``saved_states``: ``X`` then ``M`` per piece slot of a
    chain forward, one entry state per slot of an uncut one, 0 when the plans do not pair."""
    kind = saved_states(forward, backward, entries=entries)
    if kind is None:
        return 0
    return backward.chain.slots * (2 if kind == "chain" else 1)


def saved_state_views(
    states: torch.Tensor | None,
    forward: ForwardPlan,
    backward: BackwardPlan,
    heads_out: int,
    dim_v: int,
    dim_k: int,
    device,
    *,
    entries: bool,
) -> dict:
    """``chain_buffers`` arguments placing the piece states ``saved_states`` pairs in
    ``states``, the contiguous FP32 buffer a forward saves for its backward (at least
    ``saved_rows`` rows). Chain states are ``X`` then ``M``, each ``[slots, heads_out, dim_v,
    dim_k]``; ``M`` is ``[dim_k, dim_k]`` per head, so the rows hold it only when ``dim_k ==
    dim_v``. Entry states keep ``entry_state_shape`` and land in ``state_x``. No arguments
    without ``states`` or a pairing: the chain then allocates its own."""
    kind = None if states is None else saved_states(forward, backward, entries=entries)
    if kind is None:
        return {}
    slots = backward.chain.slots
    if kind == "entries":
        shape = entry_state_shape(slots, heads_out, dim_v, dim_k)
        layout = states.ndim == len(shape) and tuple(states.shape[1:]) == shape[1:]
        rows, what = slots, f"entry states {shape}"
    else:
        layout = dim_k == dim_v and math.prod(states.shape[1:]) == heads_out * dim_v * dim_k
        rows, what = 2 * slots, f"chain states of {heads_out} x {dim_v} x {dim_k} values (K == V)"
    if (
        not layout
        or states.device != device
        or states.dtype != torch.float32
        or not states.is_contiguous()
        or states.shape[0] < rows
        or states.data_ptr() % 16
    ):
        raise ValueError(f"entry_states must hold {what}: contiguous fp32 on {device}, >= {rows} rows")
    if kind == "entries":
        return {"state_x": states}
    view = states.view(states.shape[0], heads_out, dim_v, dim_k)
    return {"state_x": view[:slots], "state_m": view[slots:rows]}


def saved_rows_bound(
    tokens,
    num_seqs,
    heads_out: int,
    device,
    length_aware_tokens: int | None,
    *,
    entries: bool,
    paired_tokens: int | None = None,
):
    """Rows that hold ``saved_rows`` of every pack of ``tokens`` tokens in ``num_seqs``
    sequences, without reading any plan: both may be symbolic sizes under ``torch.compile``,
    and nothing here guards on them.

    - A shared-wave table is one wave of at most ``CHAIN_MAX_PIECES`` slots per sequence. It
      holds two states per slot where the forward chains (``CHAIN_MIN_PIECES`` slots and up:
      its ``X`` and ``M``). With ``entries`` it holds one where only the backward chains
      (``CHAIN_MIN_PIECES_REVERSE`` slots and up: an uncut forward's entry states).
    - Below that, the length-aware chain's ``X`` and ``M`` in ``num_seqs`` plus the per-head
      SM budget slots (``min_piece_slots``) for packs of a mean length of at least
      ``length_aware_tokens`` (NOTE [Chain plans]). Shorter packs there get two
      sentinel rows: PyTorch's tensor metadata guards on whether a buffer is empty, so an
      empty one would compile them a second graph.
    - At two slots, the paired dead-zone chain's ``X`` and ``M`` for packs of a mean length of
      at least ``paired_tokens`` (NOTE [Chain plans]), two sentinel rows below it.
    """
    num_sm = _num_sm(device)
    slots = num_sm // (num_seqs * heads_out)
    wave = num_seqs * torch.sym_min(CHAIN_MAX_PIECES, slots)
    # Each sym_min(1, ...) is 0 or 1 without a guard.
    backward_chains = torch.sym_min(1, slots // CHAIN_MIN_PIECES_REVERSE)
    forward_chains = torch.sym_min(1, slots // CHAIN_MIN_PIECES)
    rows = wave * (backward_chains + forward_chains if entries else 2 * forward_chains)
    budget = num_sm // heads_out

    def length_aware_rows(eligible, min_mean_tokens: int):
        long_enough = torch.sym_min(1, tokens // (num_seqs * min_mean_tokens)) if min_mean_tokens else 1
        return 2 * eligible * torch.sym_max(1, (num_seqs + budget) * long_enough)

    if paired_tokens is not None:
        # The difference is 1 exactly when the backward chains and the forward does not.
        rows = torch.sym_max(rows, length_aware_rows(backward_chains - forward_chains, paired_tokens))
    if length_aware_tokens is None or budget < 2:
        return rows
    return torch.sym_max(rows, length_aware_rows(1 - backward_chains, length_aware_tokens))


def chain_buffers(
    num_seqs: int,
    piece_slots: int,
    heads_out: int,
    dim_v: int,
    dim_k: int,
    device,
    *,
    backward: bool,
    summary_scheduler: bool = True,
    state_x: torch.Tensor | None = None,
    state_m: torch.Tensor | None = None,
    scratch: dict[str, Spec | None] | None = None,
) -> dict:
    """Piece table, work-item tables, scheduler rings and FP32 piece states of an exact chain
    of ``piece_slots`` slots (``PieceTable.slots``), carved with the caller's other ``scratch``
    (returned under its names). ``state_x`` and ``state_m`` place the piece entry states and
    transitions in buffers the caller keeps (``saved_state_views``): those a forward saves for its
    backward, or the backward reading them, which then builds no ``H`` (NOTE [Piece entry
    states] in ``drivers.kda``)."""
    table = piece_table_layout(num_seqs, piece_slots, heads_out)
    state = (piece_slots, heads_out, dim_v, dim_k), torch.float32
    specs = {
        "piece_table": ((table.nbytes // 4,), torch.int32),
        "work_items": work_table(piece_slots * heads_out),
        "work_items_summary": work_table(table.item_rows),
        "state_h": None if backward and state_x is not None else state,
        "state_m": ((piece_slots, heads_out, dim_k, dim_k), torch.float32) if state_m is None else None,
        "state_x": state if state_x is None else None,
        # KDA's summary claims work from a counter; GDN's is one-shot. The prologue zeroes
        # all counters in one contiguous buffer before their respective kernels launch.
        "scheduler_all": counters(2 * (1 + summary_scheduler + backward)),
        **(scratch or {}),
    }
    if backward:
        specs.update(state_g=state, state_dx_end=state)
    buffers = dict(zip(specs, carve(device, *specs.values()), strict=True))
    # The chain prologue writes every consumed word, including padded piece offsets.
    # A memset here would delay the decision even on replays that skip the chain.
    piece_table = buffers.pop("piece_table")

    def words(offset: int, count: int) -> torch.Tensor:
        return piece_table[offset // 4 : offset // 4 + count]

    buffers.update(
        cu_pieces=words(table.cu_pieces, piece_slots + 1),
        main_rows=words(table.main_rows, num_seqs + 1),
        summary_rows=words(table.summary_rows, num_seqs + 1),
        main_count=words(table.main_count, 1),
        summary_count=words(table.summary_count, 1),
    )
    if state_m is not None:
        buffers["state_m"] = state_m
    if state_x is not None:
        buffers["state_x"] = state_x
    schedulers = buffers["scheduler_all"]
    if summary_scheduler:
        buffers["scheduler_summary"] = schedulers[2:4]
    if backward:
        buffers.update(scheduler_bwd=schedulers[:2], scheduler_series=schedulers[-2:])
    else:
        buffers["scheduler_prefill"] = schedulers[:2]
    return buffers
