# SPDX-License-Identifier: BSD-3-Clause

"""Plans and scratch buffers shared by the GDN and KDA drivers.

Everything here is a pure function of one call's shapes and device. The plan schemes are
memoized on the full shape (and SM count); scratch buffers are allocated per call. The compiled
launches are cached by the kernel builders on their static configuration.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import NamedTuple

import torch

from attn_gym._backends.arch import get_device_properties
from attn_gym.warpdrive.cache import module_source_digest
from attn_gym.warpdrive.primitives.ragged_tma import (
    new_tma_slots,
    tma_slot_rows,
)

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

# NOTE [Chain plan cost]
# An exact chain of ``pieces`` slots per sequence runs x = tokens / (num_seqs * pieces) tokens
# per slot, but its summaries, state chain and extra launches make each token dearer and add
# fixed work. In tokens of the unchained plan it replaces (the uncut table backward, the d_v
# split forward), which costs x * pieces on the critical path, the chain costs
#
#     x * (cost.piece + CHAIN_FILL_COST * fill) + cost.overhead_tokens
#
# where fill = min(1, num_seqs * pieces * heads_out / num_sm) is the share of the SMs the chain
# grid occupies (a full grid slows every piece); the plan chains when that is cheaper. Each
# driver's ChainCost per direction and head dimension was fitted on a 152-SM GB300 (SM103) to
# CUDA-graph timings, BF16, no state (benchmarks/warpdrive_chain_plans.py, 2026-11-12): at D=128
# single sequences 1x{512..16384} at H in {2..48} and 2-8 sequence packs up to 64 tiles, at D=64
# (GDN) 1x{512..16384} at H in {2..64} and 2-8 sequence packs up to 128 tiles. At the geometry's
# piece count the chosen plan was never more than 2% slower than the faster of the two at D=128,
# and at D=64 never slower. GDN's D=128 backward fits two pieces separately (see its driver).
CHAIN_FILL_COST = 1.5

# NOTE [Length-aware chain plan]
# Once num_seqs * heads_out > num_sm / 2 no sequence gets two slots of a shared wave, so neither
# direction chains and the longest sequence scans serially. The length-aware chain (NOTE
# [Length-aware pieces] in piece_chain) cuts only sequences at least two per-head SM shares
# long. Lengths stay on the device, so the host picks the plan from the shape alone and a
# balanced pack pays the chain's fixed cost for one slot per sequence; each driver limits that
# with a minimum mean length (its ``length_aware_tokens``; None keeps these packs uncut) and
# needs at least two SMs per head. The table holds min_piece_slots = num_seqs + num_sm //
# heads_out slots, the most its pieces fill. Both directions take the same plan and build the
# same table from the lengths, so the forward hands its backward its chain's X and M
# (``saved_states``), never uncut-forward entry states.

# NOTE [Paired dead-zone chain]
# At CHAIN_MIN_PIECES_REVERSE <= num_sm // (num_seqs * heads_out) < CHAIN_MIN_PIECES (two slots
# per sequence and head) the backward may chain two pieces but the forward does not, so a training
# step can pair an uncut forward with a backward that rebuilds the summaries and forward state
# chain itself.
# A driver may pass ``paired_tokens`` for a forward that saves its piece states and the
# backward reading them: both then take the length-aware table, so the forward keeps its X and M
# and the backward runs neither the summary nor the forward state chain. It wins on skewed packs
# (the long sequence no longer scans serially) and, from a minimum mean length, on balanced ones.
# A forward that saves nothing never takes it: lengths stay on the device, and there a balanced
# pack runs the d_v split 1.2-1.6x faster than any chain while a skewed pack of the same shape
# runs the chain several times faster, so no shape rule serves both (NOTE [Device plan rule]).

# NOTE [Device plan rule]
# In the dead zone (two slots per sequence and head, NOTE [Paired dead-zone chain]) a forward may
# leave the choice between its uncut plan and the length-aware chain to the work table, which
# decides from cu_seqlens on the device (``work_tables.choose_device_plan``). The table takes the
# length-aware geometry (NOTE [Length-aware pieces] in piece_chain): budget = num_sm // heads_out,
# span = max(1, ceil(total_chunks / budget)), and a sequence of c chunks takes count = max(1,
# c // span) slots of own = ceil(c / count) chunks. The uncut plan costs its longest sequence, the
# chain its longest piece at NOTE [Chain plan cost]'s price, with the fill of every slot the counts
# allow (a sequence may fill fewer, so this overcharges):
#
#     b_t * longest >= b_t * piece * (cost.piece + CHAIN_FILL_COST * fill) + cost.overhead_tokens
#                      + b_t * cost.device_margin_chunks
#     fill = min(1, sum(count) * heads_out / num_sm)
#
# With a measured branch margin the chain must beat it strictly; otherwise ties still chain.
# ``PlanRule`` holds the coefficients in eighths and scales both sides by
# 8 * num_sm, so the host and the device evaluate the same integers exactly (no float rounding or
# contraction to mirror). The longest sequence and piece are rounded to chunks and the maximum over
# sequences, unlike the exact chain's mean (``_chain_pieces``).
#
# The host settles the call where no pack of the shape lets the chain win (``chain_can_win``).
# cu_seqlens may end before T (CUDA-graph capacity padding), so the bound may use only the active
# chunks, at most C = ceil(T / b_t). When the chain wins, its longest sequence (m <= C chunks)
# has a count k with 2 <= k <= min(budget, m): a single slot has piece = m and loses (cost.piece
# >= 1), and k <= m // span <= total_chunks / ceil(total_chunks / budget) <= budget. Its piece is
# at least ceil(m / k) and the counts sum to at least num_seqs - 1 + k, and the rule only gets
# harder as either grows, so the chain wins at (m, ceil(m / k), num_seqs - 1 + k). For a fixed k
# the uncut side minus the chain side rises with m between multiples of k and is linear in q at
# m = q * k, so over k <= m <= C it peaks at m = C or at m = k * (C // k). A span taken from C
# would be unsound: the span steps up at multiples of budget, so a shorter active pack can cut its
# longest sequence finer.


class ChainCost(NamedTuple):
    """One driver direction's chain cost; see NOTE [Chain plan cost]."""

    piece: float  # unchained tokens per chain token on an idle grid
    overhead_tokens: int
    two_piece: tuple[float, int] | None = None  # (full-wave fill charge, fixed tokens)
    device_margin_chunks: int = 0  # only for the conditional chain, never the host plan


class PlanRule(NamedTuple):
    """The chain-versus-uncut rule of a forward's device plan in integers (NOTE [Device plan
    rule]): its ``ChainCost`` and ``CHAIN_FILL_COST`` in eighths of a token, the SM count the
    fill is measured against and the chunk size. The work table takes it as a static choice and
    traces :meth:`chain_wins`."""

    piece_eighths: int
    fill_eighths: int
    fixed_cost: int  # minimum saving in units of 1 / (8 * num_sm) tokens
    num_sm: int
    b_t: int

    @classmethod
    def of(cls, cost: ChainCost, num_sm: int, b_t: int) -> PlanRule:
        piece, fill = 8 * Fraction(cost.piece), 8 * Fraction(CHAIN_FILL_COST)
        if piece.denominator != 1 or fill.denominator != 1 or piece < 8:
            raise ValueError(f"the device plan needs a piece cost of at least 1 in eighths, got {cost.piece}")
        fixed = 8 * num_sm * (cost.overhead_tokens + b_t * cost.device_margin_chunks)
        # One integer unit turns the inclusive comparison into a strict one at the margin.
        return cls(int(piece), int(fill), fixed + int(cost.device_margin_chunks > 0), num_sm, b_t)

    def chain_wins(self, longest, piece, filled, heads_out):
        """Whether the chain beats the uncut plan: ``longest`` and ``piece`` in chunks, ``filled``
        slots per head. Python ints on the host, Int64 values in the work table, which traces
        this as is: plain arithmetic, with ``|`` in place of the fill's min (the chain wins at
        min(a, b) iff it wins at a or at b)."""
        uncut = 8 * self.num_sm * self.b_t * longest
        idle = self.b_t * piece * self.piece_eighths * self.num_sm + self.fixed_cost
        per_sm = self.b_t * piece * self.fill_eighths
        return (uncut >= idle + per_sm * filled * heads_out) | (uncut >= idle + per_sm * self.num_sm)

    def chain_terms(self, lengths, heads_out: int) -> tuple[int, int, int]:
        """``(longest, piece, filled)`` of :meth:`chain_wins` for a pack of sequence ``lengths`` in
        tokens: the length-aware chain's geometry (NOTE [Length-aware pieces]) as the work table
        computes it."""
        chunks = [-(-length // self.b_t) for length in lengths]
        total_chunks = -(-sum(lengths) // self.b_t)
        span = max(1, -(-total_chunks // (self.num_sm // heads_out)))
        counts = [max(1, c // span) for c in chunks]
        piece = max(max(1, -(-c // count)) for c, count in zip(chunks, counts))
        return max(chunks), piece, sum(counts)

    def picks_chain(self, lengths, heads_out: int) -> bool:
        """The device decision on a pack of sequence ``lengths`` in tokens, on the host."""
        return bool(self.chain_wins(*self.chain_terms(lengths, heads_out), heads_out))

    def __cute_cache_key__(self):
        # The work table traces chain_wins from this module, outside its own imports.
        return tuple(self), module_source_digest(__name__)


def chain_can_win(tokens: int, num_seqs: int, heads_out: int, rule: PlanRule) -> bool:
    """Whether a pack of ``num_seqs`` sequences within ``tokens`` tokens (``cu_seqlens`` may end
    before them) might let the device rule pick the chain. False rules that out for every such
    pack and settles the uncut plan on the host; True can be conservative (NOTE [Device plan
    rule])."""
    capacity = -(-tokens // rule.b_t)
    for count in range(2, min(rule.num_sm // heads_out, capacity) + 1):
        for longest in (capacity, capacity - capacity % count):
            if rule.chain_wins(longest, -(-longest // count), num_seqs - 1 + count, heads_out):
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


def int32(n: int, device) -> torch.Tensor:
    return torch.empty(n, dtype=torch.int32, device=device)


def work_item_table(rows: int, device) -> torch.Tensor:
    """Allocate a ``[rows, WORK_ITEM_FIELDS]`` work-item table.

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
    return torch.empty(rows, WORK_ITEM_FIELDS, dtype=torch.int32, device=device)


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
    [Chain plan cost])."""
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
    (NOTE [Paired dead-zone chain])."""
    return CHAIN_MIN_PIECES_REVERSE <= num_sm // (max(1, num_seqs) * heads_out) < CHAIN_MIN_PIECES


def paired_dead_zone_chain(
    tokens: int, num_seqs: int, heads_out: int, num_sm: int, min_mean_tokens: int | None
) -> bool:
    """Whether the shape takes the paired dead-zone chain (NOTE [Paired dead-zone chain])."""
    return _mean_reaches(tokens, num_seqs, min_mean_tokens) and dead_zone(num_seqs, heads_out, num_sm)


def length_aware_chain(tokens: int, num_seqs: int, heads_out: int, num_sm: int, min_mean_tokens: int | None) -> bool:
    """Whether the shape takes the length-aware chain (NOTE [Length-aware chain plan])."""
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
    """The length-aware table for the paired dead-zone chain (NOTE [Paired dead-zone chain]),
    else the exact chain's table if it pays, else the length-aware chain's for packs of a mean
    length of at least ``length_aware_tokens`` (NOTE [Length-aware chain plan]), else None."""
    if paired_dead_zone_chain(tokens, num_seqs, heads_out, num_sm, paired_tokens):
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
        that saves its piece states for the backward (NOTE [Paired dead-zone chain]). With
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
        rule = PlanRule.of(chain_cost, num_sm, b_t)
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
    device,
):
    """``(ideal_chunks, work_item_rows, item_scratch, chunk_scratch)`` of the warmup work table;
    without ``split`` one row per tile and no scratch."""
    if not split:
        return None, n_tiles, None, None
    ideal = compute_ideal_chunks(tokens, heads_out, num_sm, b_t)
    rows = max_work_items(tokens, num_seqs, heads_out, ideal, b_t, num_sm)
    item_scratch = work_item_table(rows, device)
    chunk_scratch = torch.empty(
        chunk_scratch_rows(tokens, num_seqs, b_t), heads_out, dtype=torch.float32, device=device
    )
    return ideal, rows, item_scratch, chunk_scratch


def tma_slots(*, tensors: int, b_t: int, keys: int, device) -> torch.Tensor:
    """One TMA descriptor slot buffer shared by the kernels of a forward or backward call. They
    run one after another, or beside a kernel that claims no item and so writes no slot (NOTE
    [Device plan forward] in the GDN driver); each uses at most ``tensors`` ragged tensors and
    ``keys`` item keys (ordering contract: ``ragged_tma.segment_descriptors``)."""
    return new_tma_slots(tma_slot_rows(tensors, b_t, keys), device)


def saved_states(forward: ForwardPlan, backward: BackwardPlan, *, entries: bool) -> str | None:
    """The piece states a forward of plan ``forward`` hands a backward of plan ``backward``
    (NOTE [Piece entry states] in ``drivers.kda``):

    - ``"chain"``: both chain the same piece table, shared-wave or length-aware (NOTE
      [Length-aware chain plan]), so the forward keeps its ``X`` and ``M`` for exactly the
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
      ``length_aware_tokens`` (NOTE [Length-aware chain plan]). Shorter packs there get two
      sentinel rows: PyTorch's tensor metadata guards on whether a buffer is empty, so an
      empty one would compile them a second graph.
    - At two slots, the paired dead-zone chain's ``X`` and ``M`` for packs of a mean length of
      at least ``paired_tokens`` (NOTE [Paired dead-zone chain]), two sentinel rows below it.
    """
    num_sm = _num_sm(device)
    slots = num_sm // (num_seqs * heads_out)
    wave = num_seqs * torch.sym_min(CHAIN_MAX_PIECES, slots)
    # Each sym_min(1, ...) is 0 or 1 without a guard.
    backward_chains = torch.sym_min(1, slots // CHAIN_MIN_PIECES_REVERSE)
    forward_chains = torch.sym_min(1, slots // CHAIN_MIN_PIECES)
    rows = wave * (backward_chains + forward_chains if entries else 2 * forward_chains)
    budget = num_sm // heads_out
    if paired_tokens is not None:
        # 1 exactly when the backward chains and the forward does not.
        dead_zone = backward_chains - forward_chains
        long_enough = torch.sym_min(1, tokens // (num_seqs * paired_tokens)) if paired_tokens else 1
        rows = torch.sym_max(rows, 2 * dead_zone * torch.sym_max(1, (num_seqs + budget) * long_enough))
    if length_aware_tokens is None or budget < 2:
        return rows
    long_enough = torch.sym_min(1, tokens // (num_seqs * length_aware_tokens)) if length_aware_tokens else 1
    length_aware = 2 * (1 - backward_chains) * torch.sym_max(1, (num_seqs + budget) * long_enough)
    return torch.sym_max(rows, length_aware)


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
) -> dict:
    """Piece table, work-item tables, scheduler rings and FP32 piece states of an exact chain
    of ``piece_slots`` slots (``PieceTable.slots``). ``state_x`` and ``state_m`` place the
    piece entry states and transitions in buffers the caller keeps (``saved_state_views``):
    those a forward saves for its backward, or the backward reading them, which then builds no
    ``H`` (NOTE [Piece entry states] in ``drivers.kda``)."""
    table = piece_table_layout(num_seqs, piece_slots, heads_out)
    # The chain prologue writes every consumed word, including padded piece offsets.
    # A memset here would delay the decision even on replays that skip the chain.
    piece_table = int32(table.nbytes // 4, device)

    def words(offset: int, count: int) -> torch.Tensor:
        return piece_table[offset // 4 : offset // 4 + count]

    def state(dim: int = dim_v) -> torch.Tensor:
        return torch.empty(piece_slots, heads_out, dim, dim_k, dtype=torch.float32, device=device)

    buffers = {
        "cu_pieces": words(table.cu_pieces, piece_slots + 1),
        "main_rows": words(table.main_rows, num_seqs + 1),
        "summary_rows": words(table.summary_rows, num_seqs + 1),
        "main_count": words(table.main_count, 1),
        "summary_count": words(table.summary_count, 1),
        "work_items": work_item_table(piece_slots * heads_out, device),
        "work_items_summary": work_item_table(table.item_rows, device),
        "state_h": None if backward and state_x is not None else state(),
        "state_m": state(dim_k) if state_m is None else state_m,
        "state_x": state() if state_x is None else state_x,
    }
    # KDA's summary claims work from a counter; GDN's is one-shot. The prologue zeroes
    # all counters in one contiguous buffer before their respective kernels launch.
    schedulers = int32(2 * (1 + summary_scheduler + backward), device)
    buffers["scheduler_all"] = schedulers
    if summary_scheduler:
        buffers["scheduler_summary"] = schedulers[2:4]
    if backward:
        buffers.update(
            state_g=state(),
            state_dx_end=state(),
            scheduler_bwd=schedulers[:2],
            scheduler_series=schedulers[-2:],
        )
    else:
        buffers["scheduler_prefill"] = schedulers[:2]
    return buffers
