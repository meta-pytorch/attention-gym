# SPDX-License-Identifier: BSD-3-Clause

"""Forward launches shared by the warpdrive GDN and KDA drivers."""

from __future__ import annotations

from collections.abc import Callable

import torch

from attn_gym._backends.cuda_graph_if import GraphIf
from attn_gym.linear._delta_rule.triton.paged_state import gather_paged_states, scatter_paged_states
from attn_gym.linear.types import StateCheckpoints

from .. import work_tables
from .plan import ForwardPlan, PieceTable, Spec, counters, split_scratch, work_table


def prefill_scratch(
    plan: ForwardPlan, slots: Spec, tokens: int, num_seqs: int, heads_out: int, b_t: int, split: bool
) -> tuple[int | None, int, dict[str, Spec | None]]:
    """Warmup geometry and scratch to carve beside any chain. Only the descriptor slots are shared.
    The drivers unpack the specs in this order; a chain plan carves only the slots."""
    n_tiles = num_seqs * heads_out * plan.tiles_per_head
    if plan.chain:
        return None, n_tiles, {"slots": slots}
    ideal, rows, item_scratch, chunk_scratch = split_scratch(
        split, tokens, num_seqs, heads_out, plan.num_sm, n_tiles, b_t
    )
    return (
        ideal,
        n_tiles,
        {
            "slots": slots,
            "table_items": work_table(rows),
            "table_count": counters(1),
            "table_scheduler": counters(2),
            "item_scratch": item_scratch,
            "chunk_scratch": chunk_scratch,
        },
    )


def capture_device_plan(
    plan: ForwardPlan,
    gate: torch.Tensor,
    cu_seqlens: torch.Tensor,
    work_items: torch.Tensor,
    work_count: torch.Tensor,
    scheduler: torch.Tensor,
    state_indices: torch.Tensor | None,
    has_initial_state: torch.Tensor | None,
    run_uncut: Callable[[], None],
    run_chain: Callable[[], None],
    *,
    prep_rows: torch.Tensor | None = None,
    prep_row_count: torch.Tensor | None = None,
) -> None:
    """Capture both launches, with the deciding table as their common predecessor.

    NOTE [Device plan forward]
    Under CUDA-graph capture with ``device_plan``, a dead-zone pack that might chain
    (``ForwardPlan.device_chain``) captures both plans, and each replay runs one. The work table
    launches alone: it decides from cu_seqlens (NOTE [Device plan rule] in plan.py), sets the
    condition of an IF node that depends on it, and on a chain leaves the uncut table and KDA's
    prep rows empty, so the uncut prep and prefill beside the IF node claim no work (nor
    descriptor slots, which the chain shares). The IF body holds the ordinary chain launch
    (``chain_launch``, with the paged seed gather and scatter), which the graph skips on an uncut
    pick.

    Every buffer of both plans is allocated before the work table launches: ``GraphIf.fork`` takes
    the stream's last node as the decision, and the body may not allocate. Uncut leaves the final
    state's empty rows at their initial value, and the chain overwrites every row, so both share
    the final-state buffer. Eager calls never reach this path, so the first capture compiles both
    plans and the deciding work table unless the on-disk cache holds them.
    """
    # TODO: revisit if users hit slow or failing first captures; an eager call with
    # device_plan could compile them without launching.
    rule = plan.device_chain.rule
    tokens, heads_out = gate.shape[:2]
    cond = GraphIf.open(gate.device)
    with cond:
        work_tables.build_work_table(
            cu_seqlens,
            work_items,
            work_count,
            n_heads_out=heads_out * plan.tiles_per_head,
            b_t=rule.b_t,
            rows=prep_rows,
            row_count=prep_row_count,
            rows_b_t=rule.b_t if prep_rows is not None else 0,
            # The dead zone fits even the two d_v tiles in one wave. Keep compacted
            # sequence/head order: sorting by length cannot shorten that wave.
            num_ctas=plan.num_sm,
            scheduler=scheduler,
            state_indices=state_indices if has_initial_state is not None else None,
            has_initial_state=has_initial_state,
            tokens=tokens,
            plan=rule,
            plan_heads=heads_out,
            cond_handle=cond.handle,
        )
        cond.fork()
        run_uncut()
        with cond.body():
            run_chain()


def chain_launch(
    run_chain_forward: Callable,
    launch: Callable,
    table: PieceTable,
    chain: dict,
    slots: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gate: torch.Tensor,
    beta: torch.Tensor,
    o: torch.Tensor,
    cu_seqlens: torch.Tensor,
    seed: torch.Tensor | None,
    final_state: torch.Tensor | None,
    *,
    scale: float,
    pool: torch.Tensor | None,
    checkpoints: StateCheckpoints | None,
    state_indices: torch.Tensor | None,
    has_initial_state: torch.Tensor | None,
    commit_boundary: bool,
) -> Callable[[], None]:
    """Bind the allocation-free chain launch, including the paged gather and scatter.

    NOTE [Paged piece chain]: the state chain consumes the gathered dense FP32 seeds before
    the prefill writes final states (or complete boundaries in commit mode) into the same buffer.
    The scatter publishes those states through the routes and zeroes null routes' output rows.
    """
    heads_out = gate.shape[1]
    num_seqs = cu_seqlens.shape[0] - 1

    def run() -> None:
        if pool is not None:
            gather_paged_states(pool, state_indices, has_initial_state, seed)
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
        if pool is not None:
            scatter_paged_states(final_state, o, cu_seqlens, state_indices, pool, has_initial_state, commit_boundary)

    return run
