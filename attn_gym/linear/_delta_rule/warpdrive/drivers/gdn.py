# SPDX-License-Identifier: BSD-3-Clause

"""Torch drivers for the warpdrive scalar-GDN kernels (derived from cudnn-frontend v1.30).

Ported from cudnn-frontend's GDN engine plans: the forward runs ``uncut`` (one work item
per sequence and value head), the d_v split, or the exact piece ``chain`` when few tiles leave
SMs idle. Workspace regions are ordinary Torch allocations.
"""

from __future__ import annotations

import functools
from dataclasses import replace

import torch

from attn_gym._backends.cuda_graph_if import GraphIf, is_capturing
from attn_gym._backends.cute.utils import align_tensor_base
from attn_gym._cu_seqlens import validate_packed_offsets
from attn_gym.linear._delta_rule.triton.group_sum import group_sum
from attn_gym.linear._delta_rule.triton.paged_state import (
    chain_seed_buffer,
    gather_paged_states,
    scatter_paged_states,
)
from attn_gym.linear.types import StateCheckpoints

from .. import gdn_bprop, work_tables
from ..bundles.gdn_chain_backward import build_chain_backward, run_chain_backward
from ..bundles.gdn_chain_forward import build_chain_forward, run_chain_forward
from ..bundles.gdn_warmup_backward import build_warmup_backward, run_warmup_backward
from ..bundles.gdn_warmup_forward import build_warmup_forward, run_warmup_forward
from ..common import GDN_B_T, chunk_series_rows
from ..contract import STATE_DTYPES, validate_state_series
from ..piece_chain import chain_rows_per_cta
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

B_T = GDN_B_T
# See NOTE [Chain plan cost] in plan.py; keyed by head dimension. With 48 heads (three pieces on a
# full grid) the D=128 forward chain beats the d_v split only past ~5-6k tokens per piece; on GB200
# it lost at 1x16384 (393 vs 370 us) and won at 1x40960 (848 vs 901 us). D=64 has no d_v split
# and a quarter of the summary state, so its chain pays off on shorter pieces: 1x4096 H2 forward
# 45 vs 100 us uncut, backward 1x1024 H16 70 vs 96 us.
CHAIN_COST_FWD = {
    64: ChainCost(piece=1.125, overhead_tokens=768),
    # GB300 BF16 dense graph replay, Hv32, 2026-12-18: uncut took 201 -> 736 us for
    # 8192+0 -> 32768+0 (~46 tokens/us). At 8192+0 the forced plans tied but picking
    # the chain cost another 20 us. Cover dispatch and model error, not just the IF node.
    128: ChainCost(piece=1.25, overhead_tokens=1664, device_margin_chunks=(20 * 46 + B_T - 1) // B_T),
}
# Two long pieces can win where the general D=128 backward fit always predicts a loss.
# Fit: GB200 (152 SMs), 2026-12-13, BF16 stateless CUDA-graph train steps, 52–76 sequence-heads
# and 512–16384 tokens per piece. Compare the automatic, two-piece and uncut backward plans with:
#   python benchmarks/warpdrive_chain_plans.py out.jsonl --family gdn --dim 128 --case 4x8192x16
CHAIN_COST_BWD = {
    64: ChainCost(piece=0.125, overhead_tokens=576),
    128: ChainCost(piece=1.0, overhead_tokens=512, two_piece=(1.85, 800)),
}


# NOTE [Length-aware chain plan] in plan.py; off for GDN. Its chain forward runs T^-1 as its own
# pass and launches the summary and state chain even when no sequence splits, so balanced packs
# lose: 8 x 1024-8192 tokens trained 1.08-1.24x slower than uncut, skewed 32768-token packs ran
# 0.3-0.6x (GB200, H16, D=128, BF16 CUDA-graph train steps, 5fce404d). A/B as is and with
# --length-aware-tokens 0:
#   python benchmarks/chunk_delta.py --op gdn --head-dim 128
#     --case=packed_8x{1024,3072,4096,8192}_h16
#     --case packed_skewed_h16 --case packed_30k_plus7_h16
LENGTH_AWARE_MIN_MEAN_TOKENS = None
# NOTE [Paired dead-zone chain] in plan.py: the minimum mean length at which a training step at two
# slots per sequence takes the length-aware chain in both directions. From this mean, balanced
# packs trained 0.93-0.99x the time of the shipped plans (uncut forward, unpaired backward);
# below it they trained up to 1.03x (D=128, 1536 tokens) and 1.12x (1024 tokens). D=64 already
# gains 1-3% at 1536 tokens; one threshold keeps the compile-time bound free of the head
# dimension. Skewed packs trained 0.31-0.87x (GB300, Hv 4-64, BF16 CUDA-graph train steps as in
# benchmarks/chunk_delta.py, 2026-12-17). A/B against None, which restores the unpaired plans.
PAIRED_MIN_MEAN_TOKENS = 2048


def _work_count(device) -> torch.Tensor:
    """The uncut/split work-item count cell the prologue fills.

    Test hook: tests monkeypatch this to keep the cell and read the compacted item count."""
    return int32(1, device)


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
        """``with_entries``: the forward saves its piece states for the backward. ``device_plan``:
        a dead-zone pack may leave the plan to the work table (``ForwardPlan.device_chain``)."""
        return cls.for_shape(
            tokens,
            num_seqs,
            heads_out,
            dim_v,
            device,
            b_t=B_T,
            chain_cost=CHAIN_COST_FWD[dim_v],
            length_aware_tokens=LENGTH_AWARE_MIN_MEAN_TOKENS,
            paired_tokens=PAIRED_MIN_MEAN_TOKENS if with_entries else None,
            device_plan=device_plan,
        )


def gdn_forward(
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
    batch_invariant: bool = False,
    device_plan: bool = False,
    entry_states: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Packed ``[T, H, D]`` scalar-GDN forward. ``gate`` is the natural-log decay ``[T, HO]``.
    ``batch_invariant`` pins the plan (``ForwardPlan``) so a sequence's bits do not depend on
    the rest of the pack. ``device_plan`` under CUDA-graph capture lets each replay choose
    between the uncut plan and the length-aware chain from its ``cu_seqlens`` where the shape
    cannot decide (NOTE [Device plan forward]); eager calls ignore it.

    A chain forward whose backward chains the same pieces (``plan.saved_states``) keeps its
    piece entry states ``X`` and transitions ``M`` in ``entry_states`` (FP32 ``[rows, HO, V,
    K]``, at least ``saved_state_rows(...)`` rows) for ``gdn_backward``, which then runs neither
    the summary nor the forward state chain (NOTE [Piece entry states] in ``drivers.kda``).
    Otherwise the buffer is left untouched. Passing it also plans the forward as one that saves
    (``ForwardPlan.build(..., with_entries=True)``; NOTE [Paired dead-zone chain] in plan.py).

    ``state_indices`` switches to paged state: ``initial_state`` is a ``[slots, HO, V, K]`` pool
    that sequence ``b`` reads from and writes back to slot ``state_indices[b]`` in place (see
    ``common.resolve_paged_state`` for the null, fresh and resumed route rules and
    the optional uint8 ``has_initial_state`` mask); the call returns no separate final state.
    Paged calls never run the approximate split. They run the uncut or d_v-split table, or the
    unpaged piece chain between a state gather and scatter (NOTE [Paged piece chain]).

    ``out`` holds optional validated ``[T, HO, V]`` output rows in q's dtype (``paged_output_rows``),
    written in place of a fresh allocation and returned.
    """
    # The kernels never differentiate.
    q, k, v, gate, beta, cu_seqlens = (align_tensor_base(t.detach()) for t in (q, k, v, gate, beta, cu_seqlens))
    initial_state = None if initial_state is None else initial_state.detach()
    paged = state_indices is not None
    if paged:
        if initial_state is None or output_final_state or split:
            raise ValueError("paged state needs the pool as initial_state and no final state/split")
    elif has_initial_state is not None:
        raise ValueError("has_initial_state requires state_indices")
    elif state_checkpoints is not None:
        raise ValueError("state_checkpoints requires paged state_indices")
    tokens, _, dim_k = q.shape
    dim_v = v.shape[-1]
    heads_out = gate.shape[1]
    num_seqs = cu_seqlens.shape[0] - 1
    device = q.device
    if batch_invariant:
        plan = ForwardPlan.invariant(num_seqs, heads_out, dim_v, device)
    else:
        plan = ForwardPlan.build(
            tokens,
            num_seqs,
            heads_out,
            dim_v,
            device,
            with_entries=entry_states is not None,
            device_plan=device_plan and is_capturing(device),
        )
    if split:
        # The approximate forgetting-horizon split replaces the exact schemes.
        plan = replace(plan, chain=None, tiles_per_head=1)
    if entry_states is not None and (paged or split or batch_invariant):
        raise ValueError("only an unsplit, unpaged, unpinned forward saves its chain states")
    o = torch.empty(tokens, heads_out, dim_v, dtype=q.dtype, device=device) if out is None else out
    final_state = None
    if output_final_state:
        shape = (num_seqs, heads_out, dim_v, dim_k)
        # A chain emits a final slot even for an empty sequence. Only the compacted uncut
        # table can skip rows, which must then start at the entry state (or zero).
        if plan.chain:
            final_state = torch.empty(shape, dtype=torch.float32, device=device)
        elif initial_state is not None:
            final_state = initial_state.clone(memory_format=torch.contiguous_format)
        else:
            final_state = torch.zeros(shape, dtype=torch.float32, device=device)
    slots = tma_slots(tensors=4, b_t=B_T, keys=heads_out * plan.tiles_per_head, device=device)
    chain_table = plan.chain or (plan.device_chain and plan.device_chain.table)
    if chain_table:
        saved = {}
        if plan.chain and entry_states is not None:
            # The guard above leaves ``plan`` this shape's built plan.
            backward = BackwardPlan.build(tokens, num_seqs, heads_out, dim_v, device, with_entries=True)
            saved = saved_state_views(entry_states, plan, backward, heads_out, dim_v, dim_k, device, entries=False)
        run_chain = _chain_forward(
            chain_table,
            saved,
            initial_state,
            final_state,
            slots,
            q,
            k,
            v,
            gate,
            beta,
            o,
            cu_seqlens,
            scale=scale,
            num_sm=plan.num_sm,
            checkpoints=state_checkpoints,
            state_indices=state_indices,
            has_initial_state=has_initial_state,
        )
    if plan.chain:
        run_chain()
        return o, final_state

    n_tiles = num_seqs * heads_out * plan.tiles_per_head
    ideal, rows, item_scratch, chunk_scratch = split_scratch(
        split, tokens, num_seqs, heads_out, plan.num_sm, n_tiles, B_T, device
    )
    state_out = initial_state if paged else final_state
    work_items = work_item_table(rows, device)
    work_count = _work_count(device)
    scheduler = int32(2, device)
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
        seed_indices=state_indices,
        has_initial_state=has_initial_state,
        checkpoints=state_checkpoints,
        chunk_scratch=chunk_scratch,
        split=split,
        tiles_per_head=plan.tiles_per_head,
        n_tiles=n_tiles,
        ideal_chunks=ideal,
        num_sm=plan.num_sm,
        b_t=B_T,
        paged_state=paged,
        work_table=plan.device_chain is None,
    )
    run_prefill = functools.partial(
        run_warmup_forward,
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
        state_indices,
        has_initial_state,
        work_items,
        work_count,
        item_scratch,
        chunk_scratch,
        scheduler,
        slots,
        state_checkpoints,
        scale=scale,
    )
    if plan.device_chain is None:
        run_prefill()
        return o, final_state

    # NOTE [Device plan forward]
    # Under CUDA-graph capture with ``device_plan``, a dead-zone pack that might chain
    # (``ForwardPlan.device_chain``) captures both plans, and each replay runs one. The work table
    # launches alone: it decides from cu_seqlens (NOTE [Device plan rule] in plan.py), sets the
    # condition of an IF node that depends on it, and on a chain leaves the uncut table empty, so
    # the uncut prefill beside the IF node claims no work (nor descriptor slots, which the chain
    # shares). The IF body holds the ordinary chain launch (``_chain_forward``, with the paged seed
    # gather and scatter), which the graph skips on an uncut pick. Every buffer of both plans is
    # allocated before the work table launches: ``GraphIf.fork`` takes the stream's last node as
    # the decision, and the body may not allocate. Uncut leaves the final state's empty rows at
    # their initial value, and the chain overwrites every row, so both share the buffer above.
    # Eager calls never reach this path, so the first capture compiles both plans and the
    # deciding work table unless the on-disk cache holds them.
    # TODO: revisit if users hit slow or failing first captures; an eager call with
    # device_plan could compile them without launching.
    cond = GraphIf.open(device)
    with cond:
        work_tables.build_work_table(
            cu_seqlens,
            work_items,
            work_count,
            n_heads_out=heads_out * plan.tiles_per_head,
            b_t=B_T,
            # The dead zone fits even the two d_v tiles in one wave. Keep compacted
            # sequence/head order: sorting by length cannot shorten that wave.
            num_ctas=plan.num_sm,
            scheduler=scheduler,
            state_indices=state_indices if has_initial_state is not None else None,
            has_initial_state=has_initial_state,
            tokens=tokens,
            plan=plan.device_chain.rule,
            plan_heads=heads_out,
            cond_handle=cond.handle,
        )
        cond.fork()
        run_prefill()
        with cond.body():
            run_chain()
    return o, final_state


def _chain_forward(
    table: PieceTable,
    saved: dict,
    seed: torch.Tensor | None,
    final_state: torch.Tensor | None,
    slots: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gate: torch.Tensor,
    beta: torch.Tensor,
    o: torch.Tensor,
    cu_seqlens: torch.Tensor,
    *,
    scale: float,
    num_sm: int,
    checkpoints: StateCheckpoints | None,
    state_indices: torch.Tensor | None,
    has_initial_state: torch.Tensor | None,
):
    """Allocate the chain forward's buffers over ``table`` (``saved`` places its ``X`` and ``M``,
    ``saved_state_views``), compile it and return its launch, which allocates nothing. With paged
    ``state_indices``, ``seed`` is the pool: the launch gathers the seeds into a dense buffer that
    doubles as the final state, chains, and scatters them back (NOTE [Paged piece chain]);
    checkpoints publish through the same routes."""
    tokens, _, dim_k = q.shape
    heads_out, dim_v = gate.shape[1], v.shape[-1]
    num_seqs = cu_seqlens.shape[0] - 1
    device = q.device
    chain = chain_buffers(
        num_seqs, table.slots, heads_out, dim_v, dim_k, device, backward=False, summary_scheduler=False, **saved
    )
    chain.update(_tinv_buffers(tokens, table.slots, heads_out, q.dtype, device))
    pool = None
    if state_indices is not None:
        pool = seed
        seed = final_state = chain_seed_buffer(
            pool, state_indices, has_initial_state, cu_seqlens, heads=heads_out, dim_v=dim_v, dim_k=dim_k
        )
    # The builders cache compiled launches by their static configuration; everything
    # shape-dependent is recomputed per call.
    launch = build_chain_forward(
        q=q,
        k=k,
        v=v,
        gate=gate,
        beta=beta,
        o=o,
        tinv=chain["tinv"],
        state_h=chain["state_h"],
        state_m=chain["state_m"],
        state_x=chain["state_x"],
        seed=seed,
        final_state=final_state,
        b_t=B_T,
        chain_rows=chain_rows_per_cta(dim_v, dim_k, num_seqs, heads_out, num_sm),
        num_sm=num_sm,
        checkpoints=checkpoints,
    )
    run = functools.partial(
        run_chain_forward,
        launch,
        q,
        k,
        v,
        gate,
        beta,
        o,
        cu_seqlens,
        chain,
        seed,
        final_state,
        slots,
        piece_slots=table.slots,
        span_budget=table.span_budget,
        heads_out=heads_out,
        num_seqs=num_seqs,
        scale=scale,
        checkpoints=checkpoints,
        checkpoint_routes=state_indices if checkpoints is not None else None,
    )
    if pool is None:
        return run

    def run_paged():
        gather_paged_states(pool, state_indices, has_initial_state, seed)
        run()
        scatter_paged_states(final_state, o, cu_seqlens, state_indices, pool, has_initial_state)

    return run_paged


def _tinv_buffers(tokens: int, num_pieces: int, heads_out: int, dtype, device) -> dict:
    """Chunk-inverse (T^-1) scratch shared by the chain and the backward stages."""
    rows = chunk_series_rows(tokens, num_pieces, B_T)
    return {
        "tinv": torch.empty(rows, heads_out, B_T, B_T, dtype=dtype, device=device),
        "tinv_rows": torch.empty(rows, 4, dtype=torch.int32, device=device),
        "tinv_row_count": int32(1, device),
    }


class BackwardPlan(_BackwardPlan):
    @classmethod
    def build(
        cls, tokens: int, num_seqs: int, heads_out: int, dim_v: int, device, with_entries: bool = False
    ) -> BackwardPlan:
        """``with_entries``: the backward reads the piece states its forward saved."""
        return cls.for_shape(
            tokens,
            num_seqs,
            heads_out,
            device,
            b_t=B_T,
            chain_cost=CHAIN_COST_BWD[dim_v],
            length_aware_tokens=LENGTH_AWARE_MIN_MEAN_TOKENS,
            paired_tokens=PAIRED_MIN_MEAN_TOKENS if with_entries else None,
        )


def saved_state_rows(tokens: int, num_seqs: int, heads_out: int, dim_v: int, device) -> int:
    """Rows of the ``X`` and ``M`` a forward of this shape saves for its backward
    (``plan.saved_rows``), 0 when the plans do not pair. ``saved_state_rows_bound`` bounds
    every token count's."""
    forward = ForwardPlan.build(tokens, num_seqs, heads_out, dim_v, device, with_entries=True)
    backward = BackwardPlan.build(tokens, num_seqs, heads_out, dim_v, device, with_entries=True)
    return saved_rows(forward, backward, entries=False)


def saved_state_rows_bound(tokens, num_seqs, heads_out: int, device):
    """Rows that hold ``saved_state_rows`` of any pack of ``tokens`` tokens in ``num_seqs``
    sequences, without a guard on either (symbolic sizes under ``torch.compile``); see
    ``plan.saved_rows_bound``."""
    return saved_rows_bound(
        tokens,
        num_seqs,
        heads_out,
        device,
        LENGTH_AWARE_MIN_MEAN_TOKENS,
        entries=False,
        paired_tokens=PAIRED_MIN_MEAN_TOKENS,
    )


def gdn_backward(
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
    batch_invariant: bool = False,
    entry_states: torch.Tensor | None = None,
):
    """Packed scalar-GDN backward: recompute the checkpoint series, then bprop.
    ``batch_invariant`` pins the plan as in ``gdn_forward``. Pass the forward's
    ``entry_states``; the chain plan reads the piece states the forward saved there.

    Returns compact ``(dq, dk, dv, dgate, dbeta, d_initial_state)`` with dq/dk at the q/k head count
    (grouped heads are reduced in a fixed order) and fp32 dgate/dbeta.
    """
    # Validate the caller's offsets before the alignment copy, which would hide a strided layout.
    validate_packed_offsets(cu_seqlens, q.device, require_cuda=True)
    q, k, v, gate, beta, d_output, cu_seqlens = (
        align_tensor_base(t.detach()) for t in (q, k, v, gate, beta, d_output, cu_seqlens)
    )
    initial_state = None if initial_state is None else initial_state.detach()
    d_final_state = None if d_final_state is None else d_final_state.detach()
    tokens, key_heads, dim_k = q.shape
    dim_v = v.shape[-1]
    heads_out = gate.shape[1]
    num_seqs = cu_seqlens.shape[0] - 1
    device = q.device
    if batch_invariant:
        plan = BackwardPlan.invariant(device)
    else:
        plan = BackwardPlan.build(tokens, num_seqs, heads_out, dim_v, device, with_entries=entry_states is not None)
    if split:
        plan = replace(plan, chain=None)
    num_pieces = plan.chain.slots if plan.chain else num_seqs

    def empty(*shape, dtype=torch.int32):
        return torch.empty(shape, dtype=dtype, device=device)

    dq_ho = empty(tokens, heads_out, dim_k, dtype=q.dtype)
    dk_ho = empty(tokens, heads_out, dim_k, dtype=q.dtype)
    dv = empty(*v.shape, dtype=v.dtype)
    dgate = torch.empty(tokens, heads_out, dtype=torch.float32, device=device)
    dbeta = torch.empty(tokens, heads_out, dtype=torch.float32, device=device)
    d_initial_state = None
    if initial_state is not None:
        # Empty sequences emit no work item; their state cotangent passes through unchanged.
        d_initial_state = (
            initial_state.new_zeros(initial_state.shape)
            if d_final_state is None
            else d_final_state.clone(memory_format=torch.contiguous_format)
        )
    checkpoints = empty(max(chunk_series_rows(tokens, num_pieces, B_T), 1), heads_out, dim_v, dim_k, dtype=q.dtype)
    slots = tma_slots(tensors=7, b_t=B_T, keys=heads_out, device=device)
    tinv = _tinv_buffers(tokens, num_pieces, heads_out, q.dtype, device)

    if plan.chain:
        saved = {}
        if entry_states is not None:
            forward = ForwardPlan.build(tokens, num_seqs, heads_out, dim_v, device, with_entries=True)
            saved = saved_state_views(entry_states, forward, plan, heads_out, dim_v, dim_k, device, entries=False)
        chain = chain_buffers(
            num_seqs,
            num_pieces,
            heads_out,
            dim_v,
            dim_k,
            device,
            backward=True,
            summary_scheduler=False,
            **saved,
        )
        chain.update(tinv)
        # The forward's states already carry the seed.
        seed = None if saved else initial_state
        launch = build_chain_backward(
            **chain,
            q=q,
            k=k,
            v=v,
            gate=gate,
            beta=beta,
            cu_seqlens=cu_seqlens,
            checkpoints=checkpoints,
            tma_slots=slots,
            do=d_output,
            dq=dq_ho,
            dk=dk_ho,
            dv=dv,
            dgate=dgate,
            dbeta=dbeta,
            summary_q=q,
            summary_do=d_output,
            seed=seed,
            dseed=d_final_state,
            dstate0=d_initial_state,
            piece_slots=num_pieces,
            span_budget=plan.chain.span_budget,
            heads_out=heads_out,
            num_seqs=num_seqs,
            b_t=B_T,
            chain_rows=chain_rows_per_cta(dim_v, dim_k, num_seqs, heads_out, plan.num_sm),
            num_sm=plan.num_sm,
        )
        run_chain_backward(
            launch,
            q,
            k,
            v,
            d_output,
            q,  # summary_q
            d_output,  # summary_do
            gate,
            beta,
            cu_seqlens,
            checkpoints,
            dq_ho,
            dk_ho,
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
        scheduler_recompute = schedulers[:2]
        compiled, facts = build_warmup_backward(
            **tinv,
            k=k,
            v=v,
            gate=gate,
            beta=beta,
            cu_seqlens=cu_seqlens,
            checkpoints=checkpoints,
            tma_slots=slots,
            state_in=initial_state,
            dgate=dgate,
            work_items=work_items,
            work_count=work_count,
            item_scratch=item_scratch,
            chunk_scratch=chunk_scratch,
            scheduler_all=schedulers,
            scheduler_recompute=scheduler_recompute,
            q=q,
            do=d_output,
            dq=dq_ho,
            dk=dk_ho,
            dv=dv,
            b_t=B_T,
            split=split,
            n_tiles=num_seqs * heads_out,
            ideal_chunks=ideal,
            num_sm=plan.num_sm,
        )
        run_warmup_backward(
            compiled,
            facts,
            k,
            v,
            gate,
            beta,
            cu_seqlens,
            tinv["tinv"],
            tinv["tinv_rows"],
            tinv["tinv_row_count"],
            checkpoints,
            initial_state,
            work_items,
            work_count,
            item_scratch,
            chunk_scratch,
            schedulers,
            scheduler_recompute,
            slots,
            dgate,
        )
        # build_warmup_backward checked the shared operands, checkpoints and work table.
        for name, state in (
            ("d_initial_state", d_initial_state),
            ("d_final_state", d_final_state),
        ):
            if state is not None:
                validate_state_series(name, state, num_seqs, heads_out, dim_v, dim_k, STATE_DTYPES)
        gdn_bprop.gdn_bprop(
            q,
            k,
            v,
            gate,
            beta,
            d_output,
            checkpoints,
            work_items,
            work_count,
            dq_ho,
            dk_ho,
            dv,
            dgate,
            dbeta,
            scale=scale,
            use_initial_state=initial_state is not None,
            dstate_in=d_final_state,
            dstate0=d_initial_state,
            scheduler=schedulers[2:4],
            num_sm=plan.num_sm,
            tma_slots=slots,
        )

    groups = heads_out // key_heads
    dq = group_sum(dq_ho, groups, out_dtype=q.dtype) if groups > 1 else dq_ho
    dk = group_sum(dk_ho, groups, out_dtype=k.dtype) if groups > 1 else dk_ho
    return dq, dk, dv, dgate, dbeta, d_initial_state
