# SPDX-License-Identifier: BSD-3-Clause

"""Forward launches shared by the warpdrive GDN and KDA drivers."""

from __future__ import annotations

import functools
import math
from collections.abc import Callable
from dataclasses import replace
from typing import NamedTuple

import torch

from attn_gym._backends.cuda_graph_if import GraphIf, is_capturing
from attn_gym._backends.cute.utils import untracked
from attn_gym._backends.device import on_tensor_device
from attn_gym.linear._delta_rule.paged_state import PagedState
from attn_gym.linear._delta_rule.triton.paged_state import gather_paged_states, scatter_paged_states
from attn_gym.linear.types import StateCheckpoints

from .. import work_tables
from ..piece_chain import chain_rows_per_cta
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
    the final-state buffer. The first capture can compile the deciding table and, without a
    caller-owned plan, both launches unless the on-disk cache holds them.
    """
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
        )
        if pool is not None:
            rows = o.select(0, 0)
            scatter_paged_states(final_state, rows, cu_seqlens, state_indices, pool, has_initial_state, commit_boundary)

    return run


class ForwardOperands(NamedTuple):
    """The tensors of one packed forward, as its kernels read and write them. A paged call's pool is
    both ``state_in`` and ``state_out``."""

    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    gate: torch.Tensor
    beta: torch.Tensor
    o: torch.Tensor
    cu_seqlens: torch.Tensor
    state_in: torch.Tensor | None
    state_out: torch.Tensor | None
    state_indices: torch.Tensor | None
    has_initial_state: torch.Tensor | None
    checkpoints: StateCheckpoints | None


class ForwardSetup(NamedTuple):
    """One scheduling decision and the geometry used to size both the output and the launch."""

    plan: ForwardPlan
    tokens: int
    num_seqs: int
    heads: int
    dim_v: int
    dim_k: int
    device: torch.device
    batch_invariant: bool
    with_entries: bool
    split: bool


class ForwardLaunch:
    """Compiled bundles and scratch for one packed layout. The GDN and KDA drivers supply their
    builders and static options. Both the one-shot driver and a caller-owned paged plan use the same
    launch; only the latter reuses its scratch, and it retains no operands between calls."""

    plan_type: type[ForwardPlan]

    @classmethod
    def select(
        cls,
        q: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens: torch.Tensor,
        *,
        batch_invariant: bool,
        with_entries: bool = False,
        split: bool = False,
        device_plan: bool = False,
    ) -> ForwardSetup:
        """Select once from the layout. Grouped GDN schedules the value heads, not the key heads."""
        _, tokens, heads, dim_v = v.shape
        num_seqs, device = cu_seqlens.shape[0] - 1, q.device
        if batch_invariant:
            plan = cls.plan_type.invariant(num_seqs, heads, dim_v, device)
        else:
            plan = cls.plan_type.build(tokens, num_seqs, heads, dim_v, device, with_entries, device_plan)
        if split:
            # The approximate forgetting-horizon split replaces the exact schemes.
            plan = replace(plan, chain=None, tiles_per_head=1)
        return ForwardSetup(
            plan, tokens, num_seqs, heads, dim_v, q.shape[-1], device, batch_invariant, with_entries, split
        )

    def __init__(self, setup: ForwardSetup, commit_boundary: bool, saved: dict[str, torch.Tensor] | None):
        self.setup = setup
        plan = setup.plan
        self.commit_boundary = commit_boundary
        self.saved = saved or {}
        self.table = plan.chain or (plan.device_chain and plan.device_chain.table)

    def _build_chain(self, x: ForwardOperands, specs: Callable, build: Callable, *static, **options) -> None:
        """Build the chain when the host chose it or the captured work table may choose it."""
        setup = self.setup
        plan = setup.plan
        paged = x.state_indices is not None
        sized = chain_scratch(
            specs,
            setup.tokens,
            setup.num_seqs,
            self.table.slots,
            setup.heads,
            setup.dim_v,
            setup.dim_k,
            bool(self.saved),
            paged,
            *static,
        )
        self.chain = torch.empty(sized.nbytes, dtype=torch.uint8, device=setup.device)
        # Each paged call gathers its own pool into these seeds (NOTE [Paged piece chain]).
        self.seeds = chain_seeds(self.chain, sized) if paged else None
        self.compiled_chain = build(
            q=x.q,
            k=x.k,
            v=x.v,
            gate=x.gate,
            beta=x.beta,
            o=x.o,
            seed=self.seeds if paged else x.state_in,
            final_state=self.seeds if paged else x.state_out,
            chain_rows=chain_rows_per_cta(setup.dim_v, setup.dim_k, setup.num_seqs, setup.heads, plan.num_sm),
            num_sm=plan.num_sm,
            int64_scratch=sized.int64,
            checkpoints=x.checkpoints,
            saved_states=bool(self.saved),
            commit_boundary=self.commit_boundary,
            **options,
        )

    def _build_warmup(
        self,
        x: ForwardOperands,
        specs: Callable,
        build: Callable,
        b_t: int,
        *static,
        uncut_scratch: torch.Tensor | None,
        extra: tuple = (),
        **options,
    ) -> None:
        """Build the uncut or split bundle. Only KDA has extra launch arguments for saved entries."""
        setup = self.setup
        plan = setup.plan
        self.extra = extra
        self.warmup = warmup_scratch(
            specs,
            setup.tokens,
            setup.num_seqs,
            setup.heads,
            plan.tiles_per_head,
            plan.num_sm,
            b_t,
            setup.split,
            *static,
        )
        self.scratch = (
            torch.empty(self.warmup.nbytes, dtype=torch.uint8, device=setup.device)
            if uncut_scratch is None
            else uncut_scratch
        )
        self.compiled, self.facts = build(
            q=x.q,
            k=x.k,
            v=x.v,
            gate=x.gate,
            beta=x.beta,
            o=x.o,
            cu_seqlens=x.cu_seqlens,
            state_in=x.state_in,
            state_out=x.state_out,
            checkpoints=x.checkpoints,
            has_initial_state=x.has_initial_state,
            int64_scratch=self.warmup.int64,
            split=setup.split,
            tiles_per_head=plan.tiles_per_head,
            n_tiles=self.warmup.n_tiles,
            ideal_chunks=self.warmup.ideal_chunks,
            num_sm=plan.num_sm,
            b_t=b_t,
            work_table=plan.device_chain is None,
            commit_boundary=self.commit_boundary,
            **options,
        )

    @classmethod
    def paged(
        cls,
        q,
        k,
        value,
        gate,
        beta,
        out,
        cu_seqlens,
        state: PagedState,
        *,
        scale: float,
        batch_invariant: bool,
        device_plan: bool,
        **options,
    ) -> Callable[..., None]:
        """Build the launches for one layout, not the contents or addresses of its tensors.
        A plan built eagerly can serve both eager calls and graph captures."""

        def operands(q, k, value, gate, beta, out, cu_seqlens, state: PagedState) -> ForwardOperands:
            # The kernels never differentiate.
            q, k, value, gate, beta, pool = map(untracked, (q, k, value, gate, beta, state.cache))
            return ForwardOperands(
                q, k, value, gate, beta, out, cu_seqlens, pool, pool, state.indices, state.byte_mask, state.checkpoints
            )

        with on_tensor_device(q):
            setup = cls.select(q, value, cu_seqlens, batch_invariant=batch_invariant, device_plan=device_plan)
            inputs = operands(q, k, value, gate, beta, out, cu_seqlens, state)
            forward = cls(setup, inputs, **options)
            # The captured uncut bundle reads a table built by the graph's decision kernel. Eager
            # calls need the ordinary bundle that builds its own table in the same scratch.
            eager = None
            if setup.plan.device_chain is not None:
                host = setup._replace(plan=replace(setup.plan, device_chain=None))
                eager = cls(host, inputs, uncut_scratch=forward.scratch, **options)

        def launch(q, *rest) -> None:
            with on_tensor_device(q):
                run = forward if eager is None or is_capturing(q.device) else eager
                run(operands(q, *rest), scale)

        return launch

    def __call__(self, operands: ForwardOperands, scale: float) -> None:
        """Write the output and final states of ``operands`` on the current stream."""
        q, k, v, gate, beta, o, cu_seqlens, state_in, state_out, state_indices, has_initial_state, checkpoints = (
            operands
        )
        if self.table:
            paged = state_indices is not None
            run_chain = chain_launch(
                self.compiled_chain,
                self.table,
                self.chain,
                q,
                k,
                v,
                gate,
                beta,
                o,
                cu_seqlens,
                self.seeds if paged else state_in,
                self.seeds if paged else state_out,
                scale=scale,
                pool=state_in if paged else None,
                checkpoints=checkpoints,
                state_indices=state_indices,
                has_initial_state=has_initial_state,
                commit_boundary=self.commit_boundary,
                **self.saved,
            )
            if self.setup.plan.chain:
                run_chain()
                return
        prefill = (
            self.compiled,
            self.facts,
            scale,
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
            self.scratch,
            self.warmup.item_rows,
            *self.extra,
            checkpoints,
        )
        if self.setup.plan.device_chain is None:
            run_warmup_forward(*prefill)
            return
        capture_device_plan(
            self.setup.plan,
            gate.select(0, 0),
            cu_seqlens,
            self.scratch,
            self.warmup.specs,
            state_indices,
            has_initial_state,
            functools.partial(run_warmup_forward, *prefill),
            run_chain,
        )
