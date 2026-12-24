# SPDX-License-Identifier: BSD-3-Clause

"""Forward launches shared by the warpdrive GDN and KDA drivers."""

from __future__ import annotations

import functools
import math
from collections.abc import Callable
from typing import NamedTuple

import torch

from attn_gym._backends.cuda_graph_if import GraphIf
from attn_gym.linear._delta_rule.triton.paged_state import gather_paged_states, scatter_paged_states
from attn_gym.linear.types import StateCheckpoints

from .. import work_tables
from ..scratch import Spec, host_layout, torch_views
from .plan import ForwardPlan, PieceTable, split_scratch, work_table


def _allocation(specs: dict[str, Spec | None]) -> tuple[int, bool]:
    """The bytes that hold ``specs``, and whether a buffer's element offsets pass int32."""
    nbytes, _ = host_layout(tuple(specs.values()))
    return nbytes, any(math.prod(spec[0]) > 2**31 for spec in specs.values() if spec)


class WarmupScratch(NamedTuple):
    """A warmup or uncut forward's tile and split geometry, and the allocation behind its scratch."""

    n_tiles: int
    ideal_chunks: int | None
    item_rows: int
    specs: dict[str, Spec | None]
    nbytes: int
    int64: bool  # a buffer's element offsets pass int32


@functools.lru_cache(maxsize=256)
def warmup_scratch(
    scratch_specs: Callable,
    tokens: int,
    num_seqs: int,
    heads_out: int,
    tiles_per_head: int,
    num_sm: int,
    b_t: int,
    split: bool,
    *static,
) -> WarmupScratch:
    """Size the bundle's ``scratch_specs(..., *static)``. Memoized: calls repeat their shapes, and
    deriving this costs as much host time as allocating it."""
    n_tiles = num_seqs * heads_out * tiles_per_head
    ideal, rows, *_ = split_scratch(split, tokens, num_seqs, heads_out, num_sm, n_tiles, b_t)
    work_table(rows)  # rejects a table past int32
    specs = scratch_specs(tokens, num_seqs, heads_out, rows, tiles_per_head, split, *static)
    return WarmupScratch(n_tiles, ideal, rows, specs, *_allocation(specs))


class ChainScratch(NamedTuple):
    """The allocation behind a chain forward's scratch."""

    specs: dict[str, Spec | None]
    nbytes: int
    int64: bool  # a buffer's element offsets pass int32


@functools.lru_cache(maxsize=256)
def chain_scratch(
    scratch_specs: Callable,
    tokens: int,
    num_seqs: int,
    piece_slots: int,
    heads_out: int,
    dim_v: int,
    dim_k: int,
    saved: bool,
    paged: bool,
    *static,
) -> ChainScratch:
    """Size the bundle's ``scratch_specs(..., *static)``, memoized like ``warmup_scratch``. A ``paged``
    chain's seeds follow the launch's own buffers: the driver gathers into them and passes them as
    an operand (NOTE [Paged piece chain])."""
    work_table(piece_slots * heads_out)  # rejects a table past int32
    specs = scratch_specs(tokens, num_seqs, piece_slots, heads_out, dim_v, dim_k, saved, *static)
    if paged:
        specs["seeds"] = (num_seqs, heads_out, dim_v, dim_k), torch.float32
    return ChainScratch(specs, *_allocation(specs))


def chain_seeds(scratch: torch.Tensor, sized: ChainScratch) -> torch.Tensor:
    """The seeds, the last buffer of a paged chain's ``scratch``."""
    shape, dtype = sized.specs["seeds"]
    offset, strides = host_layout(tuple(sized.specs.values()))[1][-1]
    return scratch.view(dtype).as_strided(shape, strides, offset // dtype.itemsize)


def run_warmup_forward(
    compiled,
    facts: work_tables.SplitTableFacts | None,
    scale: float,
    q,
    k,
    v,
    gate,
    beta,
    o,
    cu_seqlens,
    state_in,
    state_out,
    state_indices,
    has_initial_state,
    scratch,
    item_rows: int,
    *family,
) -> None:
    """Launch a bundle's warmup or uncut forward (``build_warmup_forward``) on the current stream.
    ``family`` holds the trailing operands that only that bundle takes."""
    compiled(
        *(facts.scalars() if facts is not None else (0, 0, 0, 0, 0.0, 0, 0, 0)),
        float(scale),
        q,
        k,
        v,
        gate,
        beta,
        o,
        cu_seqlens,
        state_in,
        state_out,
        state_indices,
        has_initial_state,
        scratch,
        item_rows,
        *family,
    )


def capture_device_plan(
    plan: ForwardPlan,
    gate: torch.Tensor,
    cu_seqlens: torch.Tensor,
    scratch: torch.Tensor,
    specs: dict[str, Spec | None],
    state_indices: torch.Tensor | None,
    has_initial_state: torch.Tensor | None,
    run_uncut: Callable[[], None],
    run_chain: Callable[[], None],
) -> None:
    """Capture both launches, with the deciding table as their common predecessor. The table is
    written into the uncut launch's ``scratch``, laid out as ``specs``.

    NOTE [Device plan forward]
    Under CUDA-graph capture with ``device_plan``, a dead-zone pack that might chain
    (``ForwardPlan.device_chain``) captures both plans, and each replay runs one. The work table
    launches alone: it decides from cu_seqlens (NOTE [Device plan rule] in plan.py), sets the
    condition of an IF node that depends on it, and on a chain leaves the uncut table and KDA's
    prep rows empty, so the uncut prep and prefill beside the IF node claim no work. The IF body
    holds the ordinary chain launch (``chain_launch``, with the paged seed gather and scatter), which
    the graph skips on an uncut pick.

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
    views = dict(zip(specs, torch_views(scratch, tuple(specs.values())), strict=True))
    cond = GraphIf.open(gate.device)
    with cond:
        work_tables.build_work_table(
            cu_seqlens,
            views["work_items"],
            views["work_count"],
            n_heads_out=heads_out * plan.tiles_per_head,
            b_t=rule.b_t,
            rows=views.get("prep_rows"),
            row_count=views.get("prep_row_count"),
            rows_b_t=rule.b_t if "prep_rows" in views else 0,
            # The dead zone fits even the two d_v tiles in one wave. Keep compacted
            # sequence/head order: sorting by length cannot shorten that wave.
            num_ctas=plan.num_sm,
            scheduler=views["scheduler"],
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


_UNSET = object()


def chain_launch(
    compiled: Callable,
    table: PieceTable,
    scratch: torch.Tensor,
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
    state_m: torch.Tensor | None = None,
    state_x: torch.Tensor | None = None,
    pool: torch.Tensor | None,
    checkpoints: StateCheckpoints | None,
    state_indices: torch.Tensor | None,
    has_initial_state: torch.Tensor | None,
    commit_boundary: bool,
    raw_inputs: object = _UNSET,
) -> Callable[[], None]:
    """Bind the allocation-free launch of a bundle's ``build_chain_forward``, including the paged gather
    and scatter. ``state_m`` and ``state_x`` are the piece states a caller keeps (``saved_state_views``).

    NOTE [Paged piece chain]: the state chain consumes the gathered dense FP32 seeds before
    the prefill writes final states (or complete boundaries in commit mode) into the same buffer.
    The scatter publishes those states through the routes and zeroes null routes' output rows.
    """

    def run() -> None:
        if pool is not None:
            gather_paged_states(pool, state_indices, has_initial_state, seed)
        compiled(
            table.slots,
            table.span_budget,
            float(scale),
            q,
            k,
            v,
            gate,
            beta,
            o,
            cu_seqlens,
            scratch,
            state_m,
            state_x,
            seed,
            final_state,
            checkpoints,
            state_indices if checkpoints is not None else None,
            *([] if raw_inputs is _UNSET else [raw_inputs]),
        )
        if pool is not None:
            rows = o.select(0, 0)
            scatter_paged_states(final_state, rows, cu_seqlens, state_indices, pool, has_initial_state, commit_boundary)

    return run
