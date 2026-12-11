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
from attn_gym.linear.types import StateCheckpoints

from ..bundles.kda_chain_backward import build_chain_backward, run_chain_backward
from ..bundles.kda_chain_forward import build_chain_forward, run_chain_forward
from ..bundles.kda_warmup_backward import build_warmup_backward, run_warmup_backward
from ..bundles.kda_warmup_forward import build_warmup_forward, run_warmup_forward
from ..common import KDA_B_T as B_T
from ..common import TORCH_NAMES, chunk_series_rows
from ..kda_common import a_record_words, operand_dtypes
from ..kda_recompute import checkpoint_rows
from ..piece_chain import chain_rows_per_cta
from .entry_states import entry_state_shape
from .plan import BackwardPlan as _BackwardPlan
from .plan import (
    ChainCost,
    chain_buffers,
    chain_state_views,
    int32,
    paired_chain_slots,
    saved_state_rows_bound,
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
# NOTE [Length-aware chain plan] in plan.py. Measured on GB200 (148 SMs, H16, D=128, BF16)
# with CUDA-graph train steps, 2026-12-11, before the backward read the forward's piece states:
# a balanced 8-sequence pack paid 9.4% at 1024 tokens per sequence, 2.8% at 3072 and 1.7% at
# 4096; skewed 32768-token packs ran 0.25-0.5x the uncut plan. Reading them cut the skewed
# packs' steps about 12% more. The current split-versus-uncut A/B: `python benchmarks/chunk_delta.py
# --op kda --case=packed_8x{1024,3072,4096}_h16 --case packed_skewed_h16 --case
# packed_30k_plus7_h16`, once with `--length-aware-tokens 0` and once with `off` (the numbers
# above are from the split-only revision 5fce404d). With reuse (5bbc1adb), a GB300 (152 SMs)
# matched the GB200 ratios within 0.01, but the balanced 8 x 4096 pack at 32 heads, which never
# splits (4 SMs per head), paid 2.8% for the chain's extra launches (1.004x on GB200).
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
    returned. Paged calls use the unchunked plans (uncut or value-dimension split).

    NOTE [Piece entry states]: a forward differentiated by a chain backward hands it the FP32
    state entering each backward piece, so the backward recomputes every piece from the
    forward's own state instead of composing piece summaries again. ``entry_states``
    (``entry_state_shape``, at least ``saved_state_rows(...)`` rows) receives them:

    - An uncut, per-tile forward stores the entry states of the backward's pieces
      (``entry_state_pieces``, NOTE [Entry state layout] in ``kda_prefill``). Composed piece
      summaries would round apart from the forward's uncut scan.
    - A chain forward over the backward's own piece table (``chain_state_slots``) keeps its
      state chain's ``X`` and its summary's transitions ``M`` there, one row per piece slot
      each in the chain layout ``[piece, head, V, K]``, ``X`` first. The backward then runs neither the
      summary nor the forward state chain, whose walk may round apart from the forward's (its
      paired launch can take the tensor-core walk where the forward took the FMA walk,
      ``chain_rows_per_cta``).

    ``kda_backward`` reads whichever the buffer holds; otherwise it is left untouched.
    """
    paged = state_indices is not None
    q, k, v, gate, beta, cu_seqlens = (
        align_tensor_base(t.detach()) for t in (q, k, v, gate, beta, cu_seqlens)
    )
    if paged:
        if initial_state is None or output_final_state or split:
            raise ValueError("paged KDA needs a state pool and no final state or split schedule")
        initial_state = initial_state.detach()
    else:
        if state_checkpoints is not None:
            raise ValueError("state_checkpoints requires paged state_indices")
        initial_state = (
            None if initial_state is None else align_tensor_base(initial_state.detach())
        )
    tokens, heads_out, dim_k = q.shape
    dim_v = v.shape[-1]
    num_seqs = cu_seqlens.shape[0] - 1
    device = q.device
    if batch_invariant:
        plan = ForwardPlan.invariant(num_seqs, heads_out, dim_v, device)
    else:
        plan = ForwardPlan.build(tokens, num_seqs, heads_out, dim_v, device)
    if split:
        plan = replace(plan, pieces=0, tiles_per_head=1)
    if paged and plan.chain:
        # The piece chain has no paged routing; seed and store through the prefill instead, with
        # the unchained plan's own d_v split (and shared prep) rather than a chain plan's tiles.
        plan = ForwardPlan.uncut(num_seqs, heads_out, dim_v, plan.num_sm)
    o = torch.empty_like(v)
    final_state = None
    if output_final_state:
        shape = (num_seqs, heads_out, dim_v, dim_k)
        if initial_state is None:
            make = torch.empty if nonempty else torch.zeros
            final_state = make(shape, dtype=torch.float32, device=device)
        elif nonempty:
            # Every sequence writes its whole final state; keep the entry state's layout.
            final_state = torch.empty_like(initial_state)
        else:
            # Compacted empty sequences emit no work: seed their final state here.
            final_state = initial_state.clone()
    slots = tma_slots(tensors=5, b_t=B_T, keys=gate.shape[1] * plan.tiles_per_head, device=device)
    if entry_states is not None and (paged or split or batch_invariant or not exact_recompute):
        raise ValueError("only an exact-recompute, unsplit, unpaged forward stores entry states")
    if plan.chain:
        piece_slots = plan.piece_slots(num_seqs, heads_out)
        saved = {}
        if entry_states is not None:
            saved_slots = chain_state_slots(tokens, num_seqs, heads_out, dim_v, device)
            saved = chain_state_views(entry_states, saved_slots, heads_out, dim_v, dim_k, device)
        chain = chain_buffers(
            num_seqs, piece_slots, heads_out, dim_v, dim_k, device, backward=False, **saved
        )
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
            heads_out=heads_out,
            num_seqs=num_seqs,
            b_t=B_T,
            chain_rows=chain_rows_per_cta(dim_v, dim_k, num_seqs, heads_out, plan.num_sm),
            num_sm=plan.num_sm,
            intra_chunk_dtypes=intra_chunk_dtypes,
            fastmath=fastmath,
            length_aware_sms=plan.length_aware_sms,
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
            heads_out=heads_out,
            num_seqs=num_seqs,
            scale=scale,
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
    pieces = 0
    if entry_states is not None:
        pieces = entry_state_pieces(tokens, num_seqs, heads_out, dim_v, device)
        if pieces:
            _check_entry_states(entry_states, num_seqs * pieces, heads_out, dim_v, dim_k, device)
        else:
            entry_states = None
    state_out = initial_state if paged else final_state
    work_items = work_item_table(rows, device)
    work_count = _work_count(device)
    scheduler = int32(2, device)
    prep_k_decay = prep_q_decay = prep_t = prep_a = prep_diag = prep_rows = prep_row_count = None
    if prep:
        # Share the decay/factor prep across the two value tiles.
        prep_chunks = chunk_series_rows(tokens, num_seqs, B_T)
        prep_shape = (prep_chunks, heads_out, B_T, dim_k)
        prep_k_decay = torch.empty(prep_shape, dtype=q.dtype, device=device)
        prep_q_decay = torch.empty_like(prep_k_decay)
        prep_t = torch.empty_like(prep_k_decay)
        a_words = a_record_words(operand_dtypes(TORCH_NAMES[q.dtype], intra_chunk_dtypes))
        prep_a = torch.empty(prep_chunks, heads_out, a_words, dtype=torch.int32, device=device)
        prep_diag = torch.empty(prep_chunks, heads_out, dim_k, dtype=torch.float32, device=device)
        prep_rows = torch.empty(prep_chunks, 4, dtype=torch.int32, device=device)
        prep_row_count = int32(1, device)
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
        work_items=work_items,
        work_count=work_count,
        item_scratch=item_scratch,
        chunk_scratch=chunk_scratch,
        scheduler=scheduler,
        tma_slots=slots,
        prep_k_decay=prep_k_decay,
        prep_q_decay=prep_q_decay,
        prep_t=prep_t,
        prep_a=prep_a,
        prep_diag=prep_diag,
        prep_rows=prep_rows,
        prep_row_count=prep_row_count,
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
        state_out,
        work_items,
        work_count,
        item_scratch,
        chunk_scratch,
        scheduler,
        slots,
        scale,
        prep_k_decay,
        prep_q_decay,
        prep_t,
        prep_a,
        prep_diag,
        prep_rows,
        prep_row_count,
        state_indices,
        has_initial_state,
        state_checkpoints,
        entry_states,
        pieces,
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
        if (
            with_entries
            and tokens >= TWO_PIECE_MIN_MEAN_TOKENS * num_seqs
            and 2 * tiles <= plan.num_sm < 3 * tiles
        ):
            return cls(2, plan.num_sm)
        return plan


def entry_state_pieces(tokens: int, num_seqs: int, heads_out: int, dim_v: int, device) -> int:
    """Pieces per sequence of the chain backward an uncut forward of this shape hands its piece
    entry states (NOTE [Piece entry states]), 0 when the plans do not pair that way."""
    if ForwardPlan.build(tokens, num_seqs, heads_out, dim_v, device).chain:
        return 0
    return BackwardPlan.build(tokens, num_seqs, heads_out, dim_v, device, True).pieces


def chain_state_slots(tokens: int, num_seqs: int, heads_out: int, dim_v: int, device) -> int:
    """Piece slots whose ``X`` and ``M`` a chain forward of this shape saves for its backward
    (``paired_chain_slots``; NOTE [Piece entry states]), 0 when the plans do not pair that way.
    The backward handed saved states plans with entries, as ``kda_backward`` does."""
    backward = BackwardPlan.build(tokens, num_seqs, heads_out, dim_v, device, True)
    return paired_chain_slots(ForwardPlan, backward, tokens, num_seqs, heads_out, dim_v, device)


def saved_state_rows(tokens: int, num_seqs: int, heads_out: int, dim_v: int, device) -> int:
    """Rows of the piece states a forward of this shape hands its backward (NOTE [Piece entry
    states]), 0 when the plans do not pair."""
    slots = chain_state_slots(tokens, num_seqs, heads_out, dim_v, device)
    if slots:
        return 2 * slots
    return num_seqs * entry_state_pieces(tokens, num_seqs, heads_out, dim_v, device)


def entry_state_rows_bound(tokens, num_seqs, heads_out: int, device):
    """Rows that hold ``saved_state_rows`` of any pack of ``tokens`` tokens in ``num_seqs``
    sequences, without a guard on either (symbolic sizes under ``torch.compile``): an uncut
    forward's entry states or a chain forward's ``X`` and ``M`` (``saved_state_rows_bound``).
    The buffer is allocated even for token counts whose plans do not pair (the backward runs
    uncut): sizing it from the plans would guard the graph on the token count. PyTorch's tensor
    metadata guards on whether the buffer is empty, so packs that can chain neither way (a
    per-head budget under two SMs) compile their own graph."""
    return saved_state_rows_bound(
        tokens, num_seqs, heads_out, device, LENGTH_AWARE_MIN_MEAN_TOKENS, entry_states=True
    )


def _check_entry_states(entry_states, rows, heads_out, dim_v, dim_k, device) -> None:
    shape = entry_state_shape(rows, heads_out, dim_v, dim_k)
    if (
        entry_states.device != device
        or entry_states.ndim != len(shape)
        or entry_states.dtype != torch.float32
        or entry_states.shape[0] < rows
        or tuple(entry_states.shape[1:]) != shape[1:]
        or not entry_states.is_contiguous()
        or entry_states.data_ptr() % 16
    ):
        raise ValueError(
            f"entry_states must be contiguous fp32 {shape} on {device} with >= {rows} rows"
        )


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
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None
]:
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
        plan = BackwardPlan.build(
            tokens, num_seqs, heads_out, dim_v, device, entry_states is not None
        )
    if split:
        plan = replace(plan, pieces=0)
    num_pieces = plan.piece_slots(num_seqs, heads_out) if plan.chain else num_seqs
    forward_states, saved = None, {}
    if entry_states is not None and plan.chain:
        saved_slots = paired_chain_slots(
            ForwardPlan, plan, tokens, num_seqs, heads_out, dim_v, device
        )
        saved = chain_state_views(entry_states, saved_slots, heads_out, dim_v, dim_k, device)
        if saved:
            forward_states = "chain"
        elif entry_state_pieces(tokens, num_seqs, heads_out, dim_v, device) == plan.pieces:
            _check_entry_states(entry_states, num_pieces, heads_out, dim_v, dim_k, device)
            forward_states, saved = "entries", {"state_x": entry_states}

    def empty(*shape, dtype=torch.int32):
        return torch.empty(shape, dtype=dtype, device=device)

    # Per output head; grouped inputs are summed into their own head count at the end.
    dq, dk, dv = (
        torch.empty_like(t)
        if t.shape[1] == heads_out
        else empty(tokens, heads_out, t.shape[-1], dtype=t.dtype)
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
    checkpoints = empty(
        checkpoint_rows(tokens, num_pieces), heads_out, dim_v, dim_k, dtype=q.dtype
    )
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
            state_h=forward_states is None,
            **saved,
        )
        # The forward's states already carry the seed: keep it out of the key.
        seed = None if forward_states else initial_state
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
            chain_rows=chain_rows_per_cta(
                dim_v, dim_k, num_seqs, heads_out, plan.num_sm, chains=2
            ),
            num_sm=plan.num_sm,
            intra_chunk_dtypes=intra_chunk_dtypes,
            fastmath=fastmath,
            forward_states=forward_states,
            length_aware_sms=plan.length_aware_sms,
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
        group_sum(grad, heads_out // t.shape[1], out_dtype=t.dtype)
        if t.shape[1] < heads_out
        else grad
        for grad, t in ((dq, q), (dk, k), (dv, v))
    )
    return dq, dk, dv, dgate, dbeta, d_initial_state
