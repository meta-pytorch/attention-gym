# SPDX-License-Identifier: BSD-3-Clause

"""Torch drivers for the warpdrive KDA kernels (derived from cudnn-frontend v1.30).

The BT16 plans mirror cudnn-frontend's KDA engine: uncut, value-dimension split (with shared
prep), exact piece chain, or opt-in approximate forgetting-horizon split. Builders
cache compiled launches by static config; a call carves its shape-dependent scratch out of one
allocation (``scratch.py``).
"""

from __future__ import annotations

from dataclasses import replace
from functools import partial

import torch

from attn_gym._backends.cuda_graph_if import is_capturing
from attn_gym._backends.cute.utils import align_tensor_base, untracked
from attn_gym.linear._delta_rule.gate import RawInputs
from attn_gym.linear._delta_rule.triton.group_sum import group_sum
from attn_gym.linear.types import StateCheckpoints

from ..bundles.kda_chain_backward import build_chain_backward, run_chain_backward
from ..bundles.kda_chain_forward import build_chain_forward, chain_scratch_specs
from ..bundles.kda_warmup_backward import build_warmup_backward, run_warmup_backward
from ..bundles.kda_warmup_forward import PrepStatic, build_warmup_forward, scratch_specs
from ..common import KDA_B_T as B_T
from ..common import TORCH_NAMES
from ..kda_common import a_record_words, operand_dtypes
from ..kda_recompute import checkpoint_rows
from ..piece_chain import CHAIN_MIN_PIECES, chain_rows_per_cta
from ..scratch import carve
from .forward import (
    capture_device_plan,
    chain_launch,
    chain_scratch,
    chain_seeds,
    run_warmup_forward,
    warmup_scratch,
)
from .plan import BackwardPlan as _BackwardPlan
from .plan import (
    ChainCost,
    PieceTable,
    chain_buffers,
    counters,
    kernel_operands,
    saved_rows,
    saved_rows_bound,
    saved_state_views,
    split_scratch,
    tma_slots,
    work_table,
)
from .plan import ForwardPlan as _ForwardPlan

# Chain plan constants (NOTE [Chain plans] in plan.py), costs keyed by head dimension as in GDN.
#
# Exact-chain costs. The prep d_v split is strong enough that three forward pieces on a full grid
# never beat it. Device margin: on B300 (148 SMs, BF16, 2026-12-21, Modal
# kdadp-calibration-20261221-122623-69a8f67546), 259 chunks was the largest modeled saving
# that lost with dispatch: paged H8 8192+7 empty took 256 vs 254 us uncut. The margin drops all
# 34 losing chain picks of that run, up to 96 us at H8 7936+256+6 empty (246 chunks), but also
# 44 winning ones, including every 8K win (49 us at H16 8192+3 empty). No scalar margin
# separates them, since equal modeled savings both won and lost.
CHAIN_COST_FWD = {128: ChainCost(piece=1.5, overhead_tokens=2560, device_margin_chunks=259)}
CHAIN_COST_BWD = {128: ChainCost(piece=1.0, overhead_tokens=256)}
# Two slots: the backward cost above rejects them even on long packs. With saved entries the
# backward skips the H summary and forward state chain. A GB300 BF16 sweep found two slots
# profitable from this mean length (4 x 2048, 16 heads: 768 -> 694 us fwd+bwd).
TWO_PIECE_MIN_MEAN_TOKENS = 2048
# Length-aware chain. The threshold bounds what a balanced pack pays for the chain's fixed cost:
# 8 sequences of 1024/3072/4096 tokens trained 1.094/1.028/1.017x slower than uncut, while skewed
# 32768-token packs ran 0.25-0.5x (GB200, H16, D=128, BF16 CUDA-graph train steps, 5fce404d). A/B
# with --length-aware-tokens 0 and with off:
#   python benchmarks/chunk_delta.py --op kda --case=packed_8x{1024,3072,4096}_h16
#     --case packed_skewed_h16 --case packed_30k_plus7_h16
LENGTH_AWARE_MIN_MEAN_TOKENS = 3072
PREP_TILE_FRACTION = 0.475


class ForwardPlan(_ForwardPlan):
    @classmethod
    def build(
        cls,
        tokens: int,
        num_seqs: int,
        heads_out: int,
        dim_v: int,
        device,
        with_entries: bool = False,
        device_plan: bool = False,
    ) -> ForwardPlan:
        """``with_entries``: the backward recomputes this forward's pieces, so both keep one plan. Any
        other forward runs uncut where the length-aware chain has too few SMs per head to pay (NOTE
        [Chain plans] in plan.py)."""
        plan = cls.for_shape(
            tokens,
            num_seqs,
            heads_out,
            dim_v,
            device,
            b_t=B_T,
            chain_cost=CHAIN_COST_FWD[dim_v],
            device_plan=device_plan,
            length_aware_tokens=LENGTH_AWARE_MIN_MEAN_TOKENS,
        )
        if not with_entries and plan.chain and 0 < plan.chain.span_budget < CHAIN_MIN_PIECES:
            return cls.uncut(num_seqs, heads_out, dim_v, plan.num_sm)
        return plan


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
    commit_boundary: bool = False,
    fastmath: bool = True,
    intra_chunk_dtypes: str,
    nonempty: bool = False,
    batch_invariant: bool = False,
    exact_recompute: bool = False,
    device_plan: bool = False,
    entry_states: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    raw_inputs: RawInputs | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Packed [1,T,H,D] KDA; gate is a natural-log channel decay, state is [N,H,V,K].
    ``fastmath=False`` selects the non-flushing gate exponentials. ``intra_chunk_dtypes`` is
    the public operand-precision option (NOTE [KDA operand precision] in ``kda_common``).
    ``batch_invariant`` pins the plan (``ForwardPlan``) so a sequence's bits do not depend on
    the rest of the pack. ``exact_recompute`` keeps small packs off the shared prep, whose
    states the backward's per-tile recompute does not reproduce: set it for a forward that
    ``kda_backward`` will differentiate. ``device_plan`` leaves exact recomputation on the host
    plan; otherwise a captured call may choose per replay (NOTE [Device plan forward]).

    With ``state_indices`` the call is paged: ``initial_state`` is a ``[P,H,V,K]`` pool updated in
    place through the routes (non-positive routes are null; the optional uint8
    ``has_initial_state`` marks resumed slots, zero marks fresh ones) and no final state is
    returned. Paged calls use the uncut or value-dimension split plan when not running a piece
    chain (NOTE [Paged piece chain]). ``out`` holds an optional validated
    ``[1, T, H, V]`` output (``paged_output_rows``) written in place of a fresh allocation.
    ``raw_inputs``, only for paged calls, marks q, k, gate and beta as raw (NOTE [Raw inputs] in
    ``kda_common``).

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
    """
    paged = state_indices is not None
    q, k, v, gate, cu_seqlens = kernel_operands(q, k, v, gate, cu_seqlens)
    beta = untracked(beta)  # read by element, so any base works
    if paged:
        if initial_state is None or output_final_state or split:
            raise ValueError("paged KDA needs a state pool and no final state or split schedule")
        initial_state = untracked(initial_state)
    else:
        if state_checkpoints is not None:
            raise ValueError("state_checkpoints requires paged state_indices")
        if commit_boundary:
            raise ValueError("commit_boundary requires paged state_indices")
        initial_state = None if initial_state is None else align_tensor_base(untracked(initial_state))
    _, tokens, heads_out, dim_k = q.shape
    dim_v = v.shape[-1]
    num_seqs = cu_seqlens.shape[0] - 1
    device = q.device
    if batch_invariant:
        plan = ForwardPlan.invariant(num_seqs, heads_out, dim_v, device)
    else:
        # Exact recomputation needs the host forward's piece boundaries and saved entry layout.
        decide = device_plan and not exact_recompute and is_capturing(device)
        plan = ForwardPlan.build(tokens, num_seqs, heads_out, dim_v, device, exact_recompute, decide)
    if split:
        plan = replace(plan, chain=None, tiles_per_head=1)
    # A fresh output keeps the layout of v's rows, which the operator's fake implementation reports.
    o = torch.empty_like(v.select(0, 0)).unsqueeze(0) if out is None else out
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
    if entry_states is not None and (paged or split or batch_invariant or not exact_recompute):
        raise ValueError("only an exact-recompute, unsplit, unpaged forward stores entry states")
    backward = None
    saved = {}
    if entry_states is not None:
        # The guard above leaves ``plan`` this shape's built plan.
        backward = BackwardPlan.build(tokens, num_seqs, heads_out, dim_v, device, True)
        saved = saved_state_views(entry_states, plan, backward, heads_out, dim_v, dim_k, device, entries=True)
    table = plan.chain or (plan.device_chain and plan.device_chain.table)
    if table:
        sized = chain_scratch(
            chain_scratch_specs,
            tokens,
            num_seqs,
            table.slots,
            heads_out,
            dim_v,
            dim_k,
            bool(saved),
            paged,
        )
        chain = torch.empty(sized.nbytes, dtype=torch.uint8, device=device)
        seed = chain_seeds(chain, sized) if paged else initial_state
        chain_final = seed if paged else final_state
        launch = build_chain_forward(
            q=q,
            k=k,
            v=v,
            gate=gate,
            beta=beta,
            o=o,
            cu_seqlens=cu_seqlens,
            seed=seed,
            final_state=chain_final,
            chain_rows=chain_rows_per_cta(dim_v, dim_k, num_seqs, heads_out, plan.num_sm),
            num_sm=plan.num_sm,
            int64_scratch=sized.int64,
            intra_chunk_dtypes=intra_chunk_dtypes,
            fastmath=fastmath,
            checkpoints=state_checkpoints,
            saved_states=bool(saved),
            # Only a final-state cotangent makes the backward read the last piece's transition.
            save_transitions=bool(saved) and output_final_state,
            commit_boundary=commit_boundary,
            raw_inputs=raw_inputs,
        )
        run_chain = chain_launch(
            launch,
            table,
            chain,
            q,
            k,
            v,
            gate,
            beta,
            o,
            cu_seqlens,
            seed,
            chain_final,
            scale=scale,
            pool=initial_state if paged else None,
            checkpoints=state_checkpoints,
            state_indices=state_indices,
            has_initial_state=has_initial_state,
            commit_boundary=commit_boundary,
            raw_inputs=raw_inputs,
            **saved,
        )
        if plan.chain:
            run_chain()
            return o, final_state
    # The shared prep rounds differently from per-tile prep, and the pack selects it.
    prep = (
        plan.tiles_per_head > 1
        and not batch_invariant
        and not exact_recompute
        and num_seqs * heads_out <= int(PREP_TILE_FRACTION * plan.num_sm)
    )
    prep_static = None
    if prep:
        a_words = a_record_words(operand_dtypes(TORCH_NAMES[q.dtype], intra_chunk_dtypes))
        prep_static = PrepStatic(q.dtype, dim_k, a_words)
    warmup = warmup_scratch(
        scratch_specs, tokens, num_seqs, heads_out, plan.tiles_per_head, plan.num_sm, B_T, split, prep_static
    )
    scratch = torch.empty(warmup.nbytes, dtype=torch.uint8, device=device)
    # Entry states of the backward's shared-wave pieces, num_seqs * pieces slots.
    entry_states = saved.get("state_x")
    pieces = backward.chain.slots // max(1, num_seqs) if saved else 0
    state_out = initial_state if paged else final_state
    compiled, facts = build_warmup_forward(
        q=q,
        k=k,
        v=v,
        gate=gate,
        beta=beta,
        o=o,
        cu_seqlens=cu_seqlens,
        state_in=initial_state,
        state_out=state_out,
        checkpoints=state_checkpoints,
        state_indices=state_indices,
        has_initial_state=has_initial_state,
        int64_scratch=warmup.int64,
        entry_states=entry_states,
        split=split,
        tiles_per_head=plan.tiles_per_head,
        prep=prep,
        n_tiles=warmup.n_tiles,
        ideal_chunks=warmup.ideal_chunks,
        num_sm=plan.num_sm,
        b_t=B_T,
        intra_chunk_dtypes=intra_chunk_dtypes,
        fastmath=fastmath,
        work_table=plan.device_chain is None,
        commit_boundary=commit_boundary,
        raw_inputs=raw_inputs,
    )
    prefill = (
        compiled,
        facts,
        scale,
        q,
        k,
        v,
        gate,
        beta,
        o,
        cu_seqlens,
        initial_state,
        state_out,
        state_indices,
        has_initial_state,
        scratch,
        warmup.item_rows,
        pieces,
        entry_states,
        state_checkpoints,
        raw_inputs,
    )
    if plan.device_chain is None:
        run_warmup_forward(*prefill)
    else:
        capture_device_plan(
            plan,
            gate.select(0, 0),
            cu_seqlens,
            scratch,
            warmup.specs,
            state_indices,
            has_initial_state,
            partial(run_warmup_forward, *prefill),
            run_chain,
        )
    return o, final_state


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
    states]; ``plan.saved_rows``), 0 when the plans do not pair. Builds both plans
    ``with_entries``, as ``kda_backward`` does when handed the buffer."""
    forward = ForwardPlan.build(tokens, num_seqs, heads_out, dim_v, device, True)
    backward = BackwardPlan.build(tokens, num_seqs, heads_out, dim_v, device, True)
    return saved_rows(forward, backward, entries=True)


def saved_state_rows_bound(tokens, num_seqs, heads_out: int, device):
    """Rows that hold ``saved_state_rows`` of any pack of ``tokens`` tokens in ``num_seqs``
    sequences, without a guard on either (symbolic sizes under ``torch.compile``); see
    ``plan.saved_rows_bound``. Only packs with a per-head budget under two SMs get an empty
    buffer, and with it their own graph."""
    return saved_rows_bound(tokens, num_seqs, heads_out, device, LENGTH_AWARE_MIN_MEAN_TOKENS, entries=True)


def _empty_like_rows(operand: torch.Tensor) -> torch.Tensor:
    """A ``[1, T, ...]`` gradient with the layout of the operand's rows, which the operator's fake
    implementation reports."""
    # Without modes of size zero or one, contiguity fixes every row stride.
    if min(operand.shape[1:]) > 1 and operand.is_contiguous():
        return torch.empty(operand.shape, dtype=operand.dtype, device=operand.device)
    return torch.empty_like(operand.select(0, 0)).unsqueeze(0)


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
    """Recompute checkpoint series and differentiate packed [1,T,H,D] KDA, with optional
    state/cotangent.
    ``intra_chunk_dtypes`` is the forward's option, reused by recompute, summaries and
    gradient kernels. ``batch_invariant`` pins the plan as in ``kda_forward``. Pass the
    forward's ``entry_states`` buffer (NOTE [Piece entry states]); the chain plan reads it
    when the forward stored into it.

    Native bprop returns natural-log dgate directly; neither the safe-gate sigmoid
    derivative nor the composed BT64 cumulative-gate reverse scan is needed here. The bprop
    stores dq/dk/dv per output (gate) head; grouped q/k/v heads are summed over their groups.
    """
    q, k, v, gate, beta, d_output, cu_seqlens = kernel_operands(q, k, v, gate, beta, d_output, cu_seqlens)
    initial_state = None if initial_state is None else align_tensor_base(untracked(initial_state))
    d_final_state = None if d_final_state is None else align_tensor_base(untracked(d_final_state))
    _, tokens, _, dim_k = q.shape
    heads_out = gate.shape[2]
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
        forward = ForwardPlan.build(tokens, num_seqs, heads_out, dim_v, device, True)
        saved = saved_state_views(entry_states, forward, plan, heads_out, dim_v, dim_k, device, entries=True)

    # Per output head; grouped inputs are summed into their own head count at the end.
    dq, dk, dv = (
        _empty_like_rows(t)
        if t.shape[2] == heads_out
        else torch.empty(1, tokens, heads_out, t.shape[-1], dtype=t.dtype, device=device)
        for t in (q, k, v)
    )
    dgate, dbeta = _empty_like_rows(gate), _empty_like_rows(beta)
    d_initial_state = None
    if initial_state is not None:
        # Empty sequences have an identity state map.
        d_initial_state = (
            torch.zeros(initial_state.shape, dtype=torch.float32, device=device)
            if d_final_state is None
            else d_final_state.clone(memory_format=torch.contiguous_format)
        )
    # Chunk c of sequence (or chain piece) b checkpoints at row cu[b] // B_T + b + c.
    checkpoints = (checkpoint_rows(tokens, num_pieces), heads_out, dim_v, dim_k), q.dtype
    slots = tma_slots(tensors=9, b_t=B_T, keys=heads_out)
    if plan.chain:
        chain = chain_buffers(
            num_seqs,
            num_pieces,
            heads_out,
            dim_v,
            dim_k,
            device,
            scratch={"checkpoints": checkpoints, "slots": slots},
            **saved,
        )
        checkpoints, slots = chain.pop("checkpoints"), chain.pop("slots")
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
            state_h=chain["state_h"],
            state_m=chain["state_m"],
            state_x=chain["state_x"],
            seed=seed,
            dseed=d_final_state,
            dstate0=d_initial_state,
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
        ideal, rows, item_scratch, chunk_scratch = split_scratch(
            split, tokens, num_seqs, heads_out, plan.num_sm, num_seqs * heads_out, B_T
        )
        checkpoints, slots, schedulers, work_items, work_count, item_scratch, chunk_scratch = carve(
            device, checkpoints, slots, counters(4), work_table(rows), counters(1), item_scratch, chunk_scratch
        )
        scheduler_recompute = schedulers[0:2]
        scheduler_bwd = schedulers[2:4]
        compiled, facts = build_warmup_backward(
            q=q,
            k=k,
            v=v,
            do=d_output,
            gate=gate,
            beta=beta,
            cu_seqlens=cu_seqlens,
            checkpoints=checkpoints,
            state_in=initial_state,
            dstate0=d_initial_state,
            dstate_in=d_final_state,
            chunk_scratch=chunk_scratch,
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
        group_sum(grad, heads_out // t.shape[2], out_dtype=t.dtype) if t.shape[2] < heads_out else grad
        for grad, t in ((dq, q), (dk, k), (dv, v))
    )
    return dq, dk, dv, dgate, dbeta, d_initial_state
