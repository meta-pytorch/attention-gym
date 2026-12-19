# SPDX-License-Identifier: BSD-3-Clause

"""Torch drivers for the warpdrive KDA kernels (derived from cudnn-frontend v1.30).

The BT16 plans mirror cudnn-frontend's KDA engine: uncut, value-dimension split (with shared
prep), exact piece chain, or opt-in approximate forgetting-horizon split. Builders
cache compiled launches by static config; shape-dependent scratch is rebuilt per call.
"""

from __future__ import annotations

from dataclasses import replace

import torch

from attn_gym._backends.cute.utils import align_tensor_base
from attn_gym.linear._delta_rule.triton.group_sum import group_sum
from attn_gym.linear._delta_rule.wd_support import KDA_QKV_ALIGNMENT
from attn_gym.linear.types import StateCheckpoints

from ..bundles.kda_chain_backward import build_chain_backward, run_chain_backward
from ..bundles.kda_chain_forward import build_chain_forward, run_chain_forward
from ..bundles.kda_warmup_backward import build_warmup_backward, run_warmup_backward
from ..bundles.kda_warmup_forward import build_warmup_forward, run_warmup_forward
from ..common import KDA_B_T as B_T
from ..common import TORCH_NAMES, chunk_series_rows
from ..kda_common import BoundedGate, InputPrep, a_record_words, operand_dtypes
from ..kda_recompute import checkpoint_rows
from ..piece_chain import chain_rows_per_cta, walk_slots
from .plan import BackwardPlan as _BackwardPlan
from .plan import (
    ChainCost,
    PieceTable,
    chain_buffers,
    int32,
    saved_rows,
    saved_rows_bound,
    saved_state_views,
    split_scratch,
    tma_slots,
    work_item_table,
)
from .plan import ForwardPlan as _ForwardPlan

# See NOTE [Chain plan cost] in plan.py; keyed by head dimension as in GDN. The prep d_v split is
# strong enough that three forward pieces on a full grid never beat it.
CHAIN_COST_FWD = {128: ChainCost(piece=1.5, overhead_tokens=2560)}
CHAIN_COST_BWD = {128: ChainCost(piece=1.0, overhead_tokens=256)}
# The unseeded cost above rejects two slots per sequence/head even on long packs. With saved
# entries the backward skips the H summary and forward state chain. A GB300 BF16 sweep found
# two slots profitable from this mean length (4 x 2048, 16 heads: 768 -> 694 us fwd+bwd).
TWO_PIECE_MIN_MEAN_TOKENS = 2048
PREP_TILE_FRACTION = 0.475
# NOTE [Length-aware chain plan] in plan.py. The threshold bounds what a balanced pack pays for
# the chain's fixed cost: 8 sequences of 1024/3072/4096 tokens trained 1.094/1.028/1.017x slower
# than uncut, while skewed 32768-token packs ran 0.25-0.5x (GB200, H16, D=128, BF16 CUDA-graph
# train steps, 5fce404d). A/B with --length-aware-tokens 0 and with off:
#   python benchmarks/chunk_delta.py --op kda --case=packed_8x{1024,3072,4096}_h16
#     --case packed_skewed_h16 --case packed_30k_plus7_h16
LENGTH_AWARE_MIN_MEAN_TOKENS = 3072


def _work_count(device) -> torch.Tensor:
    """The uncut/split work-item count cell the prologue fills.

    Test hook: tests monkeypatch this to keep the cell and read the compacted item count."""
    return int32(1, device)


class ForwardPlan(_ForwardPlan):
    @classmethod
    def build(cls, tokens: int, num_seqs: int, heads_out: int, dim_v: int, device) -> ForwardPlan:
        return cls.for_shape(
            tokens,
            num_seqs,
            heads_out,
            dim_v,
            device,
            b_t=B_T,
            chain_cost=CHAIN_COST_FWD[dim_v],
            length_aware_tokens=LENGTH_AWARE_MIN_MEAN_TOKENS,
        )


def kda_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gate: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.Tensor,
    *,
    scale: float,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    split: bool = False,
    state_indices: torch.Tensor | None = None,
    has_initial_state: torch.Tensor | None = None,
    state_checkpoints: StateCheckpoints | None = None,
    fastmath: bool = True,
    intra_chunk_dtypes: str,
    nonempty: bool = False,
    batch_invariant: bool = False,
    exact_recompute: bool = False,
    entry_states: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    bounded_gate: BoundedGate | None = None,
    beta_sigmoid: bool = False,
    qk_l2norm: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Packed [T,H,D] KDA; gate is a natural-log channel decay, state is [N,H,V,K].
    ``fastmath=False`` selects the non-flushing gate exponentials. ``intra_chunk_dtypes`` is
    the public operand-precision option (NOTE [KDA operand precision] in ``kda_common``).
    ``batch_invariant`` pins the plan (``ForwardPlan``) so a sequence's bits do not depend on
    the rest of the pack. ``exact_recompute`` keeps small packs off the shared prep, whose
    states the backward's per-tile recompute does not reproduce: set it for a forward that
    ``kda_backward`` will differentiate.

    With ``state_indices`` the call is paged: ``initial_state`` is a ``[P,H,V,K]`` pool updated in
    place through the routes (non-positive routes are null; the optional uint8
    ``has_initial_state`` marks resumed slots, zero marks fresh ones) and no final state is
    returned. Paged calls use the uncut or value-dimension split plan when not running a piece
    chain (NOTE [Paged piece chain]). ``out`` holds optional validated ``[T, H, V]`` output
    rows (``paged_output_rows``) written in place of a fresh allocation.

    NOTE [Piece entry states]: a forward differentiated by a chain backward hands it the FP32
    state entering each backward piece, so the backward recomputes every piece from the
    forward's own states rather than re-deriving them, which rounds apart from the forward's
    scan. ``entry_states`` (at least ``saved_state_rows(...)`` rows) receives one of two
    layouts, as ``plan.saved_states`` pairs the plans:

    - An uncut, per-tile forward stores the entry states of the backward's pieces
      (``entry_state_shape``; NOTE [Entry state layout] in ``kda_prefill``) instead of
      composed piece summaries.
    - A chain forward over the backward's piece table keeps its state chain's ``X`` then its
      summary's transitions ``M``, one ``[head, V, K]`` row each per piece slot. The backward
      runs neither the summary nor the forward state chain, whose paired launch may take the
      tensor-core walk where the forward took the FMA walk (``chain_rows_per_cta``).

    ``kda_backward`` pairs the same plans to read them; otherwise the buffer is left untouched.

    The kernels can transform raw inputs as they read them (NOTE [Fused input prep] in
    ``kda_common``): ``bounded_gate=(A_log, dt_bias, lower_bound)`` takes ``gate`` as the bounded
    transform's input, ``beta_sigmoid`` takes ``beta`` as logits and ``qk_l2norm`` normalizes q and
    k. They serve inference forwards: no split schedule, exact recompute or entry states.
    """
    input_prep = InputPrep(bounded_gate is not None, beta_sigmoid, qk_l2norm)
    if any(input_prep) and (split or exact_recompute or entry_states is not None):
        raise ValueError("fused input transforms serve inference forwards without split, recompute or entry states")
    bounded_gate = _bounded_gate(bounded_gate)
    q, k, v = (align_tensor_base(t.detach(), KDA_QKV_ALIGNMENT) for t in (q, k, v))
    gate, cu_seqlens = (align_tensor_base(t.detach()) for t in (gate, cu_seqlens))
    beta = beta.detach()
    if state_indices is not None:
        if initial_state is None or output_final_state or split:
            raise ValueError("paged KDA needs a state pool and no final state or split schedule")
        if entry_states is not None or exact_recompute:
            raise ValueError("only an exact-recompute, unsplit, unpaged forward stores entry states")
        pool = initial_state.detach()
        o = v.new_empty(v.shape) if out is None else out
        launch = PagedForward(
            q,
            k,
            v,
            gate,
            beta,
            o,
            cu_seqlens,
            pool,
            state_indices,
            has_initial_state,
            state_checkpoints,
            intra_chunk_dtypes=intra_chunk_dtypes,
            fastmath=fastmath,
            batch_invariant=batch_invariant,
            bounded_gate=bounded_gate,
            beta_sigmoid=beta_sigmoid,
            qk_l2norm=qk_l2norm,
        )
        args = (q, k, v, gate, beta, o, cu_seqlens, pool, state_indices, has_initial_state, state_checkpoints)
        launch(*args, scale, bounded_gate)
        return o, None
    if state_checkpoints is not None:
        raise ValueError("state_checkpoints requires paged state_indices")
    initial_state = None if initial_state is None else align_tensor_base(initial_state.detach())
    tokens, heads_out, dim_k = q.shape
    dim_v = v.shape[-1]
    num_seqs = cu_seqlens.shape[0] - 1
    device = q.device
    if batch_invariant:
        plan = ForwardPlan.invariant(num_seqs, heads_out, dim_v, device)
    else:
        plan = ForwardPlan.build(tokens, num_seqs, heads_out, dim_v, device)
    if split:
        plan = replace(plan, chain=None, tiles_per_head=1)
    # A fresh output keeps v's layout, which the operator's fake implementation reports.
    o = torch.empty_like(v) if out is None else out
    final_state = None
    if output_final_state:
        shape = (num_seqs, heads_out, dim_v, dim_k)
        if initial_state is None:
            make = torch.empty if nonempty else torch.zeros
            final_state = make(shape, dtype=torch.float32, device=device)
        elif nonempty or plan.chain:
            # Every sequence writes its whole final state, an empty one in the chain too (its
            # last piece stores the seed); keep the entry state's layout.
            final_state = torch.empty_like(initial_state)
        else:
            # Compacted empty sequences emit no work: seed their final state here.
            final_state = initial_state.clone()
    slots = tma_slots(tensors=5, b_t=B_T, keys=gate.shape[1] * plan.tiles_per_head, device=device)
    if entry_states is not None and (split or batch_invariant or not exact_recompute):
        raise ValueError("only an exact-recompute, unsplit, unpaged forward stores entry states")
    backward = None
    saved = {}
    if entry_states is not None:
        # The guard above leaves ``plan`` this shape's built plan.
        backward = BackwardPlan.build(tokens, num_seqs, heads_out, dim_v, device, True)
        saved = saved_state_views(entry_states, plan, backward, heads_out, dim_v, dim_k, device, entries=True)
    if plan.chain:
        piece_slots = plan.chain.slots
        chain = chain_buffers(num_seqs, piece_slots, heads_out, dim_v, dim_k, device, backward=False, **saved)
        launch = build_chain_forward(
            q=q,
            k=k,
            v=v,
            gate=gate,
            beta=beta,
            o=o,
            cu_seqlens=cu_seqlens,
            **chain,
            seed=initial_state,
            final_state=final_state,
            tma_slots=slots,
            piece_slots=piece_slots,
            span_budget=plan.chain.span_budget,
            heads_out=heads_out,
            num_seqs=num_seqs,
            b_t=B_T,
            chain_rows=chain_rows_per_cta(dim_v, dim_k, num_seqs, heads_out, plan.num_sm),
            num_sm=plan.num_sm,
            intra_chunk_dtypes=intra_chunk_dtypes,
            fastmath=fastmath,
            # Only a final-state cotangent makes the backward read the last piece's transition.
            save_transitions="state_m" in saved and output_final_state,
            bounded_gate=bounded_gate,
            input_prep=input_prep,
        )
        run_chain_forward(
            launch,
            q,
            k,
            v,
            gate,
            beta,
            o,
            cu_seqlens,
            chain,
            initial_state,
            final_state,
            slots,
            piece_slots=piece_slots,
            span_budget=plan.chain.span_budget,
            heads_out=heads_out,
            num_seqs=num_seqs,
            scale=scale,
            bounded_gate=bounded_gate,
        )
        return o, final_state

    # The shared prep rounds differently from per-tile prep, and the pack selects it.
    prep = (
        plan.tiles_per_head > 1
        and not batch_invariant
        and not exact_recompute
        and num_seqs * heads_out <= int(PREP_TILE_FRACTION * plan.num_sm)
    )
    n_tiles = num_seqs * heads_out * plan.tiles_per_head
    ideal, rows, item_scratch, chunk_scratch = split_scratch(
        split, tokens, num_seqs, heads_out, plan.num_sm, n_tiles, B_T, device
    )
    # Entry states of the backward's shared-wave pieces, num_seqs * pieces slots.
    entry_states = saved.get("state_x")
    pieces = backward.chain.slots // max(1, num_seqs) if saved else 0
    work_items = work_item_table(rows, device)
    work_count = _work_count(device)
    scheduler = int32(2, device)
    prep_scratch = prep_buffers(tokens, num_seqs, heads_out, dim_k, q.dtype, intra_chunk_dtypes, device) if prep else {}
    compiled, facts = build_warmup_forward(
        q=q,
        k=k,
        v=v,
        gate=gate,
        beta=beta,
        o=o,
        cu_seqlens=cu_seqlens,
        state_in=initial_state,
        state_out=final_state,
        checkpoints=None,
        work_items=work_items,
        work_count=work_count,
        item_scratch=item_scratch,
        chunk_scratch=chunk_scratch,
        scheduler=scheduler,
        tma_slots=slots,
        **prep_scratch,
        entry_states=entry_states,
        split=split,
        tiles_per_head=plan.tiles_per_head,
        prep=prep,
        n_tiles=n_tiles,
        ideal_chunks=ideal,
        num_sm=plan.num_sm,
        b_t=B_T,
        intra_chunk_dtypes=intra_chunk_dtypes,
        fastmath=fastmath,
        bounded_gate=bounded_gate,
        input_prep=input_prep,
    )
    run_warmup_forward(
        compiled,
        facts,
        q,
        k,
        v,
        gate,
        beta,
        o,
        cu_seqlens,
        initial_state,
        final_state,
        work_items,
        work_count,
        item_scratch,
        chunk_scratch,
        scheduler,
        slots,
        scale,
        **prep_scratch,
        entry_states=entry_states,
        pieces=pieces,
        bounded_gate=bounded_gate,
    )
    return o, final_state


def prep_buffers(
    tokens: int, num_seqs: int, heads_out: int, dim_k: int, dtype, intra_chunk_dtypes: str, device
) -> dict:
    """The records of the prep shared across the value tiles of a d_v split."""
    chunks = chunk_series_rows(tokens, num_seqs, B_T)
    shape = (chunks, heads_out, B_T, dim_k)
    a_words = a_record_words(operand_dtypes(TORCH_NAMES[dtype], intra_chunk_dtypes))
    return {
        "prep_k_decay": torch.empty(shape, dtype=dtype, device=device),
        "prep_q_decay": torch.empty(shape, dtype=dtype, device=device),
        "prep_t": torch.empty(shape, dtype=dtype, device=device),
        "prep_a": torch.empty(chunks, heads_out, a_words, dtype=torch.int32, device=device),
        "prep_diag": torch.empty(chunks, heads_out, dim_k, dtype=torch.float32, device=device),
        "prep_rows": torch.empty(chunks, 4, dtype=torch.int32, device=device),
        "prep_row_count": int32(1, device),
    }


def _bounded_gate(bounded_gate) -> BoundedGate | None:
    return None if bounded_gate is None else BoundedGate(bounded_gate[0], bounded_gate[1], float(bounded_gate[2]))


# GB200 at 1x16384, H22-36 and emulated 132/148 SMs (pieces of 171-256 chunks): three turns
# saved 2-9%. Four or more lost to the per-row overhead and the longer walk.
MAX_SUMMARY_TURNS = 3


def summary_turns(num_seqs: int, slots: int, heads: int, num_sm: int) -> int:
    """Turns in which the idle SMs scan one suffix of every live summary, 0 to keep pieces whole.

    The last prefill piece of a single sequence needs no summary, which leaves SMs idle. Over
    ``t`` turns, suffixes of ``1 / (t + 1)`` of each piece end with their ``t / (t + 1)``
    prefixes.
    """
    if num_seqs != 1:
        return 0
    live = (slots - 1) * heads
    turns = -(-live // (num_sm - live))
    return turns if turns <= MAX_SUMMARY_TURNS else 0


class PagedForward:
    """The plan, compiled bundle and scratch of a paged forward of one call layout (shapes,
    strides, dtypes, base alignment and options).

    Construction validates the launch contract and allocates the scratch on the current stream.
    Calling it launches on operands of that layout, reusing the scratch, so the calls of one
    instance must run in order on one stream.
    """

    def __init__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        gate: torch.Tensor,
        beta: torch.Tensor,
        o: torch.Tensor,
        cu_seqlens: torch.Tensor,
        pool: torch.Tensor,
        state_indices: torch.Tensor,
        has_initial_state: torch.Tensor | None,
        checkpoints: StateCheckpoints | None,
        *,
        intra_chunk_dtypes: str,
        fastmath: bool,
        batch_invariant: bool,
        bounded_gate: tuple[torch.Tensor, torch.Tensor, float] | None = None,
        beta_sigmoid: bool = False,
        qk_l2norm: bool = False,
    ) -> None:
        bounded_gate = _bounded_gate(bounded_gate)
        input_prep = InputPrep(bounded_gate is not None, beta_sigmoid, qk_l2norm)
        tokens, heads_out, dim_k = q.shape
        dim_v = v.shape[-1]
        num_seqs = cu_seqlens.shape[0] - 1
        device = q.device
        if batch_invariant:
            plan = ForwardPlan.invariant(num_seqs, heads_out, dim_v, device)
        else:
            plan = ForwardPlan.build(tokens, num_seqs, heads_out, dim_v, device)
        self.plan, self.heads_out, self.num_seqs = plan, heads_out, num_seqs
        self.slots = tma_slots(tensors=5, b_t=B_T, keys=heads_out * plan.tiles_per_head, device=device)
        self.chain = None
        if plan.chain:
            # NOTE [Paged piece chain]: the walk reads each routed seed into dense FP32 piece
            # entries before the prefill writes the last piece's final state back to that slot.
            # Only fused Q/K normalization already departs from chunk_kda's rounded inputs.
            turns = summary_turns(num_seqs, plan.chain.slots, heads_out, plan.num_sm) if input_prep.qk_l2norm else 0
            slots = walk_slots(plan.chain.slots, turns)
            self.chain = chain_buffers(num_seqs, slots, heads_out, dim_v, dim_k, device, backward=False)
            # The table views share one zeroed piece table, whose storage later calls zero again.
            self.piece_table, self.zeroed = self.chain["main_rows"].untyped_storage(), True
            self.compiled = build_chain_forward(
                q=q,
                k=k,
                v=v,
                gate=gate,
                beta=beta,
                o=o,
                cu_seqlens=cu_seqlens,
                **self.chain,
                seed=pool,
                final_state=pool,
                state_indices=state_indices,
                has_initial_state=has_initial_state,
                tma_slots=self.slots,
                piece_slots=plan.chain.slots,
                summary_turns=turns,
                span_budget=plan.chain.span_budget,
                heads_out=heads_out,
                num_seqs=num_seqs,
                b_t=B_T,
                chain_rows=chain_rows_per_cta(dim_v, dim_k, num_seqs, heads_out, plan.num_sm),
                num_sm=plan.num_sm,
                intra_chunk_dtypes=intra_chunk_dtypes,
                fastmath=fastmath,
                checkpoints=checkpoints,
                bounded_gate=bounded_gate,
                input_prep=input_prep,
            )
            return
        # The shared prep rounds differently from per-tile prep, and the pack selects it.
        prep = (
            plan.tiles_per_head > 1
            and not batch_invariant
            and num_seqs * heads_out <= int(PREP_TILE_FRACTION * plan.num_sm)
        )
        n_tiles = num_seqs * heads_out * plan.tiles_per_head
        self.work_items = work_item_table(n_tiles, device)
        self.work_count = _work_count(device)
        self.scheduler = int32(2, device)
        self.prep = (
            prep_buffers(tokens, num_seqs, heads_out, dim_k, q.dtype, intra_chunk_dtypes, device) if prep else {}
        )
        self.compiled, self.facts = build_warmup_forward(
            q=q,
            k=k,
            v=v,
            gate=gate,
            beta=beta,
            o=o,
            cu_seqlens=cu_seqlens,
            state_in=pool,
            state_out=pool,
            checkpoints=checkpoints,
            state_indices=state_indices,
            has_initial_state=has_initial_state,
            work_items=self.work_items,
            work_count=self.work_count,
            item_scratch=None,
            chunk_scratch=None,
            scheduler=self.scheduler,
            tma_slots=self.slots,
            **self.prep,
            split=False,
            tiles_per_head=plan.tiles_per_head,
            prep=prep,
            n_tiles=n_tiles,
            ideal_chunks=None,
            num_sm=plan.num_sm,
            b_t=B_T,
            intra_chunk_dtypes=intra_chunk_dtypes,
            fastmath=fastmath,
            bounded_gate=bounded_gate,
            input_prep=input_prep,
        )

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        gate: torch.Tensor,
        beta: torch.Tensor,
        o: torch.Tensor,
        cu_seqlens: torch.Tensor,
        pool: torch.Tensor,
        state_indices: torch.Tensor,
        has_initial_state: torch.Tensor | None,
        checkpoints: StateCheckpoints | None,
        scale: float,
        bounded_gate: tuple[torch.Tensor, torch.Tensor, float] | None = None,
    ) -> None:
        """Write ``o`` and advance the routed pool slots on the current stream."""
        bounded_gate = _bounded_gate(bounded_gate)
        if self.chain is None:
            run_warmup_forward(
                self.compiled,
                self.facts,
                q,
                k,
                v,
                gate,
                beta,
                o,
                cu_seqlens,
                pool,
                pool,
                self.work_items,
                self.work_count,
                None,
                None,
                self.scheduler,
                self.slots,
                scale,
                **self.prep,
                state_indices=state_indices,
                has_initial_state=has_initial_state,
                checkpoints=checkpoints,
                bounded_gate=bounded_gate,
            )
            return
        if not self.zeroed:
            self.piece_table.fill_(0)
        self.zeroed = False
        run_chain_forward(
            self.compiled,
            q,
            k,
            v,
            gate,
            beta,
            o,
            cu_seqlens,
            self.chain,
            pool,
            pool,
            self.slots,
            piece_slots=self.plan.chain.slots,
            span_budget=self.plan.chain.span_budget,
            heads_out=self.heads_out,
            num_seqs=self.num_seqs,
            scale=scale,
            checkpoints=checkpoints,
            state_indices=state_indices,
            has_initial_state=has_initial_state,
            bounded_gate=bounded_gate,
        )


class BackwardPlan(_BackwardPlan):
    @classmethod
    def build(
        cls,
        tokens: int,
        num_seqs: int,
        heads_out: int,
        dim_v: int,
        device,
        with_entries: bool = False,
    ) -> BackwardPlan:
        plan = cls.for_shape(
            tokens,
            num_seqs,
            heads_out,
            device,
            b_t=B_T,
            chain_cost=CHAIN_COST_BWD[dim_v],
            length_aware_tokens=LENGTH_AWARE_MIN_MEAN_TOKENS,
        )
        tiles = num_seqs * heads_out
        if with_entries and tokens >= TWO_PIECE_MIN_MEAN_TOKENS * num_seqs and 2 * tiles <= plan.num_sm < 3 * tiles:
            return cls(PieceTable(2 * num_seqs), plan.num_sm)
        return plan


def saved_state_rows(tokens: int, num_seqs: int, heads_out: int, dim_v: int, device) -> int:
    """Rows of the piece states a forward of this shape hands its backward (NOTE [Piece entry
    states]; ``plan.saved_rows``), 0 when the plans do not pair. Builds the backward plan
    ``with_entries``, as ``kda_backward`` does when handed the buffer."""
    forward = ForwardPlan.build(tokens, num_seqs, heads_out, dim_v, device)
    backward = BackwardPlan.build(tokens, num_seqs, heads_out, dim_v, device, True)
    return saved_rows(forward, backward, entries=True)


def saved_state_rows_bound(tokens, num_seqs, heads_out: int, device):
    """Rows that hold ``saved_state_rows`` of any pack of ``tokens`` tokens in ``num_seqs``
    sequences, without a guard on either (symbolic sizes under ``torch.compile``); see
    ``plan.saved_rows_bound``. Only packs with a per-head budget under two SMs get an empty
    buffer, and with it their own graph."""
    return saved_rows_bound(tokens, num_seqs, heads_out, device, LENGTH_AWARE_MIN_MEAN_TOKENS, entries=True)


def kda_backward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gate: torch.Tensor,
    beta: torch.Tensor,
    d_output: torch.Tensor,
    cu_seqlens: torch.Tensor,
    *,
    scale: float,
    initial_state: torch.Tensor | None = None,
    d_final_state: torch.Tensor | None = None,
    split: bool = False,
    fastmath: bool = True,
    intra_chunk_dtypes: str,
    batch_invariant: bool = False,
    entry_states: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Recompute checkpoint series and differentiate KDA, with optional state/cotangent.
    ``intra_chunk_dtypes`` is the forward's option, reused by recompute, summaries and
    gradient kernels. ``batch_invariant`` pins the plan as in ``kda_forward``. Pass the
    forward's ``entry_states`` buffer (NOTE [Piece entry states]); the chain plan reads it
    when the forward stored into it.

    Native bprop returns natural-log dgate directly; neither the safe-gate sigmoid
    derivative nor the composed BT64 cumulative-gate reverse scan is needed here. The bprop
    stores dq/dk/dv per output (gate) head; grouped q/k/v heads are summed over their groups.
    """
    q, k, v, gate, beta, d_output, cu_seqlens = (
        align_tensor_base(t.detach()) for t in (q, k, v, gate, beta, d_output, cu_seqlens)
    )
    initial_state = None if initial_state is None else align_tensor_base(initial_state.detach())
    d_final_state = None if d_final_state is None else align_tensor_base(d_final_state.detach())
    tokens, _, dim_k = q.shape
    heads_out = gate.shape[1]
    dim_v = v.shape[-1]
    num_seqs = cu_seqlens.shape[0] - 1
    device = q.device
    if batch_invariant:
        plan = BackwardPlan.invariant(device)
    else:
        plan = BackwardPlan.build(tokens, num_seqs, heads_out, dim_v, device, entry_states is not None)
    if split:
        plan = replace(plan, chain=None)
    num_pieces = plan.chain.slots if plan.chain else num_seqs
    saved = {}
    if entry_states is not None and plan.chain:
        forward = ForwardPlan.build(tokens, num_seqs, heads_out, dim_v, device)
        saved = saved_state_views(entry_states, forward, plan, heads_out, dim_v, dim_k, device, entries=True)

    def empty(*shape, dtype=torch.int32):
        return torch.empty(shape, dtype=dtype, device=device)

    # Per output head; grouped inputs are summed into their own head count at the end.
    dq, dk, dv = (
        torch.empty_like(t) if t.shape[1] == heads_out else empty(tokens, heads_out, t.shape[-1], dtype=t.dtype)
        for t in (q, k, v)
    )
    dgate, dbeta = torch.empty_like(gate), torch.empty_like(beta)
    d_initial_state = None
    if initial_state is not None:
        # Empty sequences have an identity state map.
        d_initial_state = (
            torch.zeros(initial_state.shape, dtype=torch.float32, device=device)
            if d_final_state is None
            else d_final_state.clone(memory_format=torch.contiguous_format)
        )
    # Chunk c of sequence (or chain piece) b checkpoints at row cu[b] // B_T + b + c.
    checkpoints = empty(checkpoint_rows(tokens, num_pieces), heads_out, dim_v, dim_k, dtype=q.dtype)
    slots = tma_slots(tensors=9, b_t=B_T, keys=heads_out, device=device)
    if plan.chain:
        chain = chain_buffers(
            num_seqs,
            num_pieces,
            heads_out,
            dim_v,
            dim_k,
            device,
            backward=True,
            **saved,
        )
        # The forward's states already carry the seed: keep it out of the key.
        seed = None if saved else initial_state
        launch = build_chain_backward(
            q=q,
            k=k,
            v=v,
            do=d_output,
            gate=gate,
            beta=beta,
            cu_seqlens=cu_seqlens,
            checkpoints=checkpoints,
            dq=dq,
            dk=dk,
            dv=dv,
            dgate=dgate,
            dbeta=dbeta,
            **chain,
            seed=seed,
            dseed=d_final_state,
            dstate0=d_initial_state,
            tma_slots=slots,
            b_t=B_T,
            chain_rows=chain_rows_per_cta(dim_v, dim_k, num_seqs, heads_out, plan.num_sm, chains=2),
            num_sm=plan.num_sm,
            intra_chunk_dtypes=intra_chunk_dtypes,
            fastmath=fastmath,
        )
        run_chain_backward(
            launch,
            q,
            k,
            v,
            d_output,
            gate,
            beta,
            cu_seqlens,
            checkpoints,
            dq,
            dk,
            dv,
            dgate,
            dbeta,
            chain,
            seed,
            d_final_state,
            d_initial_state,
            slots,
            piece_slots=num_pieces,
            span_budget=plan.chain.span_budget,
            heads_out=heads_out,
            num_seqs=num_seqs,
            scale=scale,
        )
    else:
        schedulers = empty(4)
        ideal, rows, item_scratch, chunk_scratch = split_scratch(
            split, tokens, num_seqs, heads_out, plan.num_sm, num_seqs * heads_out, B_T, device
        )
        work_items = work_item_table(rows, device)
        work_count = _work_count(device)
        scheduler_recompute = schedulers[0:2]
        scheduler_bwd = schedulers[2:4]
        compiled, facts = build_warmup_backward(
            q=q,
            k=k,
            v=v,
            do=d_output,
            dq=dq,
            dk=dk,
            dv=dv,
            gate=gate,
            beta=beta,
            cu_seqlens=cu_seqlens,
            checkpoints=checkpoints,
            state_in=initial_state,
            dgate=dgate,
            dbeta=dbeta,
            dstate0=d_initial_state,
            dstate_in=d_final_state,
            work_items=work_items,
            work_count=work_count,
            item_scratch=item_scratch,
            chunk_scratch=chunk_scratch,
            scheduler_all=schedulers,
            scheduler_recompute=scheduler_recompute,
            scheduler_bwd=scheduler_bwd,
            tma_slots=slots,
            b_t=B_T,
            split=split,
            n_tiles=num_seqs * heads_out,
            ideal_chunks=ideal,
            num_sm=plan.num_sm,
            intra_chunk_dtypes=intra_chunk_dtypes,
            fastmath=fastmath,
        )
        run_warmup_backward(
            compiled,
            facts,
            q,
            k,
            v,
            d_output,
            dq,
            dk,
            dv,
            gate,
            beta,
            cu_seqlens,
            checkpoints,
            initial_state,
            dgate,
            dbeta,
            d_initial_state,
            d_final_state,
            work_items,
            work_count,
            item_scratch,
            chunk_scratch,
            schedulers,
            scheduler_recompute,
            scheduler_bwd,
            slots,
            scale,
        )
    dq, dk, dv = (
        group_sum(grad, heads_out // t.shape[1], out_dtype=t.dtype) if t.shape[1] < heads_out else grad
        for grad, t in ((dq, q), (dk, k), (dv, v))
    )
    return dq, dk, dv, dgate, dbeta, d_initial_state
