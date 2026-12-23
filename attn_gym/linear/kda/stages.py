# Copyright (c) 2025 Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Staged fused KDA around a public affine state boundary.

``chunk_kda`` runs the fused core as one autograd function. Schemes that move recurrent state
between devices (context parallelism, pipelined state handoff, ...) need the same core split around
a communication point in both directions::

    prepared = chunk_kda_prepare(q, k, v, gate, beta, cu_seqlens=cu_seqlens)  # WY factors, once
    summaries = prepared.state_summaries(bounds)     # [bias; transition] per range, one launch
    ...exchange summaries, compose each subsequence's entry state...
    output, final_state = prepared.run(initial_state, output_final_state=True)

    grads = chunk_kda_prepare_backward(saved, d_output, initial_state, scale=prepared.scale)
    grad_summaries = grads.state_grad_summaries(bounds)
    ...exchange, compose each subsequence's exit cotangent...
    dq, dk, dv, dgate, dbeta, d_initial_state = grads.run(d_final_state)

The handles keep the factor tensors private, so the contract is the affine summary described in
``attn_gym.linear.context_parallel``: an FP32 ``[HV, V + K, K]`` map packed as ``[bias; transition]``.
The staged tier is eager-only: it is meant to be wrapped by the caller's own autograd function
around a collective, and the summary kernels reject fake tensors rather than trace under
``torch.compile``.
Which tokens a device owns and how summaries travel are the caller's decisions;
``attn_gym.linear.context_parallel`` is one all-gather composition built only on these handles.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, NamedTuple

import torch

from attn_gym._backends.autotune import should_autotune
from attn_gym._backends.cute import normalize_compact_tensor, normalize_tma_tensor
from attn_gym.linear._delta_rule.chunk_ops import _plain_gate_scan_op
from attn_gym.linear._delta_rule.chunk_schedule import RaggedChunkMetadata, ScheduleRequest
from attn_gym.linear._delta_rule.span import (
    CHUNK_SIZE,
    dense_cu_seqlens,
    normalize_backward_span,
    normalize_span,
    prepare_span,
    zero_state,
)
from attn_gym.linear._delta_rule.summaries import build_state_grad_summaries, build_state_summaries
from attn_gym.linear._delta_rule.tape import inherit_option, tape_type
from attn_gym.linear._delta_rule.validation import resolve_chunk_backend, tracks_grad
from attn_gym.linear.kda.impl.chunk import (
    ChunkKDABwdPrepared,
    ChunkKDAFactors,
    _finish_chunk_kda_bwd,
    _finish_chunk_kda_fwd,
    _prepare_chunk_kda_bwd,
    _prepare_chunk_kda_fwd,
)
from attn_gym.linear.kda.impl.fused import _validate_fused_constraints
from attn_gym.linear.kda.impl.warpdrive import entry_state_rows, validate_warpdrive_constraints
from attn_gym.linear.kda.impl.warpdrive_ops import (
    chunk_warpdrive_packed_bwd_with_exit_cotangent_op,
    chunk_warpdrive_packed_bwd_with_state_op,
    chunk_warpdrive_packed_fwd_op,
    validate_warpdrive_available,
)
from attn_gym.linear.kda.validation import (
    kernel_dtype,
    reject_unsupported_options,
    resolve_intra_chunk_dtypes,
    resolve_kernel_options,
    validate_kda_inputs,
)
from attn_gym.linear.types import KDA_STAGED_OPTION_SPEC, KDAStagedOptions

if TYPE_CHECKING:
    from attn_gym.linear._delta_rule.warpdrive.drivers.staged import (
        BackwardPieces,
        ForwardPieces,
    )


class ChunkKDASaved(NamedTuple):
    """Forward tensors an autograd function stores for ``chunk_kda_prepare_backward``.

    Every field is a tensor or ``None`` so the tuple can be splatted into
    ``ctx.save_for_backward`` and rebuilt from ``ctx.saved_tensors``. ``aqk``/``akk`` are
    ``None`` when the forward did not materialize them; backward recomputes them. The forward's
    options are on the tape's type (NOTE [Tape policy] in ``attn_gym.linear._delta_rule.tape``),
    so rebuild it with ``type(saved)._make``.
    """

    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    cumulative_gate: torch.Tensor
    beta: torch.Tensor
    aqk: torch.Tensor | None
    akk: torch.Tensor | None
    cu_seqlens: torch.Tensor | None
    chunk_offsets: torch.Tensor | None

    batch_invariant = False
    policy = MappingProxyType({})


class ChunkKDAInvariantSaved(ChunkKDASaved):
    """Keep the uncut summary plan when autograd rebuilds the tape from its tensors."""

    __slots__ = ()
    batch_invariant = True


class ChunkKDAWarpdriveSaved(NamedTuple):
    """Forward tensors a warpdrive ``chunk_kda_prepare`` stores for ``chunk_kda_prepare_backward``.

    warpdrive recomputes its factors on chip from ``gate`` and ``cu_seqlens``; the tape needs
    neither Triton's scanned gates nor its chunk offsets.
    The ``plan_*`` tables are the forward's split summary plan, ``None`` when its summaries ran
    uncut: the backward runs the same pieces (NOTE [Staged piece plans] in
    ``attn_gym.linear._delta_rule.warpdrive.drivers.staged``). ``entry_states`` holds the piece
    states a chain backward reads (NOTE [Piece entry states] in the warpdrive KDA driver),
    recorded by the handle's ``run``; ``None`` when no such pair of plans runs. A pinned forward
    returns a :class:`ChunkKDAWarpdriveInvariantSaved`, and an ``exact_recompute`` one whose
    ``run`` takes the public op's plan a :class:`ChunkKDAWarpdriveExactSaved`. These flags and the
    forward's options are on the tape's type (NOTE [Tape policy] in
    ``attn_gym.linear._delta_rule.tape``), which context parallelism keeps by rebuilding the tape
    with ``type(saved)._make``.
    """

    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    gate: torch.Tensor
    beta: torch.Tensor
    cu_seqlens: torch.Tensor
    plan_work_items: torch.Tensor | None = None
    plan_work_count: torch.Tensor | None = None
    plan_cu_pieces: torch.Tensor | None = None
    plan_main_rows: torch.Tensor | None = None
    entry_states: torch.Tensor | None = None

    batch_invariant = False
    # Whether ``run`` records piece entry states. The option itself is in ``policy``.
    exact_recompute = False
    policy = MappingProxyType({})


class ChunkKDAWarpdriveInvariantSaved(ChunkKDAWarpdriveSaved):
    """The tape of a ``batch_invariant`` warpdrive forward (:class:`ChunkKDAWarpdriveSaved`)."""

    __slots__ = ()
    batch_invariant = True


class ChunkKDAWarpdriveExactSaved(ChunkKDAWarpdriveSaved):
    """The tape of an unpinned ``exact_recompute`` warpdrive forward whose ``run`` takes the
    public op's plan rather than staged pieces (:class:`ChunkKDAWarpdriveSaved`): its summaries
    ran uncut, or their pieces cannot launch. A backward reads the piece entry states the
    handle's ``run`` recorded, and rejects the tape without them rather than composing them from
    piece summaries (NOTE [Staged entry states])."""

    __slots__ = ()
    exact_recompute = True


def _entry_state_rows(saved: ChunkKDAWarpdriveSaved):
    """Rows of the piece states ``run`` records into ``saved``, None when it records none: only
    an exact-recompute run of the public op's plan runs the forward that stores them.
    The tape's type says whether ``run`` takes that plan; its summary tables do not, since the
    staged pieces fall back to it when they cannot launch."""
    if not saved.exact_recompute:
        return None
    return entry_state_rows(saved.gate, saved.v, saved.cu_seqlens)


# NOTE [Summary ranges are subsequences]
# ``state_summaries(bounds)`` and ``state_grad_summaries(bounds)`` take an ``int32 [R, 2]``
# device tensor of LOCAL span offsets (see NOTE [Terminology] in ``attn_gym.linear.context_parallel``).
# Every nonempty row must be one subsequence, ``(cu_seqlens[i], cu_seqlens[i + 1])``, in any
# order and selection; ``start == stop`` is the identity map. That is what the context-parallel
# routing produces: a rank summarizes its whole piece of a document, never part of it. The fused
# kernels would also sum an interior run of 64-token chunks of one subsequence, but that is not
# part of the contract and warpdrive's kernels cannot do it. The values are not checked: they live
# on the device so the launch replays under CUDA Graph capture, and reading them back would sync; a
# row that matches no subsequence is filled with NaN on warpdrive and returns a plausible but wrong
# map on the fused kernels.


def _normalize_state(state: torch.Tensor | None) -> torch.Tensor | None:
    """FP32 entry state with a unit-stride key mode, as the recurrence kernels read it.

    Only the key mode must be contiguous, so a batch or head slice of a larger state buffer is
    passed through without a copy.
    """
    if state is None:
        return None
    state = state.float()
    return state if state.stride(-1) == 1 else state.contiguous()


def _normalize_warpdrive_state(state: torch.Tensor | None) -> torch.Tensor | None:
    """FP32 state as warpdrive's launchers read it through TMA.

    Unit-stride keys and 16-byte-aligned outer strides suffice, so only other layouts are copied.
    """
    return None if state is None else normalize_tma_tensor(state.float())


@dataclass
class ChunkKDAPrepared:
    """Local forward factors shared by ``state_summaries`` and ``run``.

    The factors are large; release the handle once ``run`` has produced the output.
    """

    saved: ChunkKDASaved
    factors: ChunkKDAFactors
    metadata: RaggedChunkMetadata | None
    scale: float
    # The request; ``run`` applies ``should_autotune`` again because the mode can change.
    autotune: bool
    schedule: ScheduleRequest
    fastmath: bool = True

    def state_summaries(self, bounds: torch.Tensor) -> torch.Tensor:
        """Return one FP32 ``[HV, V + K, K]`` map per row of ``bounds`` in a single launch.

        ``bounds`` is an ``int32 [R, 2]`` device tensor of ``[start, stop)`` span offsets, each
        obeying NOTE [Summary ranges are subsequences]; ``start == stop`` yields the identity. The
        ranges are read on the device, so a CUDA Graph captured around this call replays for any
        layout of the same shape.
        """
        return build_state_summaries(
            self.factors.kg,
            self.factors.w,
            self.factors.u,
            self.saved.cumulative_gate,
            bounds,
            fastmath=self.fastmath,
            batch_invariant=self.saved.batch_invariant,
        )

    def run(
        self,
        initial_state: torch.Tensor | None = None,
        *,
        output_final_state: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Finish the local forward from one FP32 ``[N, HV, V, K]`` entry state per sequence."""
        return _finish_chunk_kda_fwd(
            self.saved.q,
            self.saved.cumulative_gate,
            self.factors,
            _normalize_state(initial_state),
            self.metadata,
            scale=self.scale,
            output_final_state=output_final_state,
            autotune=should_autotune(self.autotune),
            schedule=self.schedule,
            fastmath=self.fastmath,
        )


@dataclass
class ChunkKDAWarpdrivePrepared:
    """Forward handle: ``run`` is the warpdrive with-state kernel and the summaries are warpdrive's
    too.

    warpdrive keeps its WY factors on chip, so each subsequence's ``[B; A]`` map comes from two
    runs of warpdrive's state-only pass over it (from a zero entry state for ``B``, from the
    identity with the value term disabled for ``A``). When the summaries split, ``prepare``
    summarizes every piece once and ``run`` starts all pieces from their maps instead of running
    the public op's plan. Its bits then follow the piece length, and its maps are those of
    ``prepare``'s inputs, which must not change before the handle's last use (NOTE [Staged piece
    plans]). The backward handle is :class:`ChunkKDAWarpdriveBackward`.

    NOTE [Staged entry states]: under ``exact_recompute``, each ``run`` that takes the public
    op's plan (uncut summaries, or pieces that cannot launch) replaces ``saved`` with a tape
    holding that run's piece entry states (NOTE [Piece entry states] in the warpdrive KDA
    driver), which depend on its ``initial_state``. Read ``saved`` after the ``run`` the
    backward differentiates: an earlier tape keeps the earlier run's states, and one read before
    any ``run`` holds none, which ``chunk_kda_prepare_backward`` rejects.
    """

    saved: ChunkKDAWarpdriveSaved
    scale: float
    fastmath: bool
    # ``kernel_options["intra_chunk_dtypes"]`` of every forward launch (summaries and ``run``).
    intra_chunk_dtypes: str
    # ``kernel_options["exact_recompute"]`` of ``run``'s uncut forward, resolved at ``prepare``.
    exact_recompute: bool
    # Set when the summaries split (NOTE [Staged piece plans] in
    # ``attn_gym.linear._delta_rule.warpdrive.drivers.staged``).
    pieces: ForwardPieces | None = None

    @property
    def batch_invariant(self) -> bool:
        """The forward's ``kernel_options["batch_invariant"]``, recorded by its tape's type."""
        return self.saved.batch_invariant

    def state_summaries(self, bounds: torch.Tensor) -> torch.Tensor:
        """Return one FP32 ``[HV, V + K, K]`` map per row of ``bounds`` in a single launch.

        Rows follow NOTE [Summary ranges are subsequences]. The maps carry warpdrive's
        16-token-chunk rounding, which differs from the fused maps and from an unsharded warpdrive
        pass.
        """
        # Lazy imports keep the optional warpdrive backend out of the fused import path.
        from attn_gym.linear._delta_rule.warpdrive.drivers import staged
        from attn_gym.linear._delta_rule.warpdrive.launchers.state_summary import (
            build_warpdrive_state_summaries,
        )

        saved = self.saved
        if self.pieces is not None:
            return staged.gather(self.pieces, saved.cu_seqlens, bounds)
        return build_warpdrive_state_summaries(
            saved.k,
            saved.v,
            saved.gate,
            saved.beta,
            saved.cu_seqlens,
            bounds=bounds,
            fastmath=self.fastmath,
            intra_chunk_dtypes=self.intra_chunk_dtypes,
            batch_invariant=self.batch_invariant,
        )

    def run(
        self,
        initial_state: torch.Tensor | None = None,
        *,
        output_final_state: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Finish the local forward from an FP32 ``[N, HV, V, K]`` entry state per sequence.
        Under ``exact_recompute`` a run without staged pieces rebinds ``saved`` to a tape holding
        its chain backward's piece entry states (NOTE [Staged entry states])."""
        saved = self.saved
        if self.pieces is not None:
            from attn_gym.linear._delta_rule.warpdrive.drivers import staged

            output, final_state = staged.forward_from_pieces(
                *(t.select(0, 0) for t in (saved.q, saved.k, saved.v, saved.gate, saved.beta)),
                saved.cu_seqlens,
                self.pieces,
                scale=self.scale,
                initial_state=_normalize_warpdrive_state(initial_state),
                output_final_state=output_final_state,
                fastmath=self.fastmath,
                intra_chunk_dtypes=self.intra_chunk_dtypes,
            )
            return output.unsqueeze(0), final_state
        if initial_state is None:
            initial_state = zero_state(saved.q, saved.v, saved.cu_seqlens)
        else:
            initial_state = _normalize_warpdrive_state(initial_state)
        rows = _entry_state_rows(saved)
        output, final_state, entry_states = chunk_warpdrive_packed_fwd_op(
            saved.q,
            saved.k,
            saved.v,
            saved.gate,
            saved.beta,
            initial_state,
            saved.cu_seqlens,
            self.scale,
            False,
            self.batch_invariant,
            output_final_state,
            self.fastmath,
            False,
            self.intra_chunk_dtypes,
            self.exact_recompute,
            0 if rows is None else rows,
        )
        if rows is not None:
            self.saved = saved._replace(entry_states=entry_states)
        return output, final_state if output_final_state else None


def chunk_kda_prepare(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gate: torch.Tensor,
    beta: torch.Tensor,
    *,
    cu_seqlens: torch.Tensor | None = None,
    scale: float | None = None,
    fastmath: bool = True,
    kernel_options: KDAStagedOptions | None = None,
) -> ChunkKDAPrepared | ChunkKDAWarpdrivePrepared:
    """Run the factor half of ``chunk_kda`` and return a handle for summaries and output.

    Arguments follow ``chunk_kda`` with two restrictions: ``q``/``k``/``v`` must already share a
    float16 or bfloat16 dtype (no silent cast, because the caller owns autograd), and the batch
    dimension must be one so token offsets index one packed span (NOTE [Terminology] in
    ``attn_gym.linear.context_parallel``).
    ``fastmath`` follows ``chunk_kda`` and applies to preparation, summaries, and ``run``.
    The backward inherits it and ``kernel_options`` from the handle's ``saved``. Backend selection,
    autotuning and operand precision follow ``chunk_kda`` for both the local pass and summaries. The staged API
    does not accept split schedules or ``device_plan``. ``batch_invariant`` keeps
    a sequence's summaries and local ``run`` bitwise independent of its neighbors.
    ``exact_recompute`` is inferred from grad mode here, at ``prepare``. A caller that
    differentiates ``run`` inside its own autograd function, where grad mode is off, passes
    ``"exact_recompute": True`` so the backward's recompute reproduces exactly what ``run`` ran. Only
    warpdrive accepts that option.
    """
    options = resolve_kernel_options(kernel_options, KDA_STAGED_OPTION_SPEC, op_name="chunk_kda_prepare")
    backend = resolve_chunk_backend(options.backend, q)
    reject_unsupported_options(options, backend, op_name="chunk_kda_prepare")
    autotune, schedule = options.autotune, options.schedule
    if options.split_backward or options.split_forward:
        raise ValueError("split schedules are not supported by chunk_kda_prepare")
    validate_kda_inputs(q, k, v, gate, beta, None, cu_seqlens, op_name="chunk_kda_prepare", gate_name="gate")
    exact_recompute = options.exact_recompute
    if exact_recompute is None:
        exact_recompute = tracks_grad((q, k, v, gate, beta))
    intra_chunk_dtypes = resolve_intra_chunk_dtypes(
        options.intra_chunk_dtypes, kernel_dtype(q, k, v), op_name="chunk_kda_prepare"
    )
    _validate_fused_constraints(q, v)
    if q.dtype not in (torch.float16, torch.bfloat16) or k.dtype != q.dtype or v.dtype != q.dtype:
        raise TypeError("chunk_kda_prepare requires q, k, and v to share dtype float16 or bfloat16")
    if backend == "warpdrive":
        validate_warpdrive_available(q)
        if cu_seqlens is None:
            # warpdrive's with-state kernels are packed-only, so it always gets explicit
            # boundaries; arange keeps the launch capture-safe.
            cu_seqlens = dense_cu_seqlens(1, q.shape[1], q.device)
        q, k, v, beta, scale = normalize_span(q, k, v, beta, scale=scale)
        gate = normalize_compact_tensor(gate.float())
        validate_warpdrive_constraints(q, v)
        from attn_gym.linear._delta_rule.warpdrive.drivers import staged

        invariant = options.batch_invariant
        v_rows = v.select(0, 0)
        launch = None if invariant else staged.plan(staged.KDA, v_rows, cu_seqlens)
        pieces = staged.forward_pieces(
            q.select(0, 0), k.select(0, 0), v_rows, gate.select(0, 0), beta.select(0, 0),
            cu_seqlens, launch, fastmath=fastmath, intra_chunk_dtypes=intra_chunk_dtypes,
        )  # fmt: skip
        tape = ChunkKDAWarpdriveSaved
        if invariant:
            tape = ChunkKDAWarpdriveInvariantSaved
        elif exact_recompute and pieces is None:
            tape = ChunkKDAWarpdriveExactSaved
        tape = tape_type(
            tape, fastmath=fastmath, intra_chunk_dtypes=intra_chunk_dtypes, exact_recompute=exact_recompute
        )
        saved = tape(q, k, v, gate, beta, cu_seqlens, *staged.plan_tables(launch))
        return ChunkKDAWarpdrivePrepared(saved, scale, fastmath, intra_chunk_dtypes, exact_recompute, pieces)
    q, k, v, beta, metadata, cu_seqlens, chunk_offsets, scale = prepare_span(
        q,
        k,
        v,
        beta,
        cu_seqlens=cu_seqlens,
        scale=scale,
        packed_only=options.batch_invariant or schedule is ScheduleRequest.PERSISTENT,
    )
    cumulative_gate = _plain_gate_scan_op(gate.float(), cu_seqlens, chunk_offsets, False)
    factors = _prepare_chunk_kda_fwd(
        q,
        k,
        v,
        cumulative_gate,
        beta,
        metadata,
        scale=scale,
        autotune=should_autotune(autotune),
        schedule=schedule,
        fastmath=fastmath,
    )
    tape = tape_type(
        ChunkKDAInvariantSaved if options.batch_invariant else ChunkKDASaved,
        fastmath=fastmath,
        autotune=autotune,
        schedule=schedule.value,
    )
    saved = tape(q, k, v, cumulative_gate, beta, factors.aqk, factors.akk, cu_seqlens, chunk_offsets)
    return ChunkKDAPrepared(saved, factors, metadata, scale, autotune, schedule, fastmath)


@dataclass
class ChunkKDABackward:
    """Recomputed local backward tensors shared by ``state_grad_summaries`` and ``run``.

    ``run`` consumes the recomputed tensors at their last use, so call it once and last.
    """

    saved: ChunkKDASaved
    d_output: torch.Tensor
    initial_state: torch.Tensor | None
    metadata: RaggedChunkMetadata | None
    prepared: ChunkKDABwdPrepared
    scale: float
    autotune: bool  # The request, as in ``ChunkKDAPrepared``.
    fastmath: bool

    def state_grad_summaries(self, bounds: torch.Tensor) -> torch.Tensor:
        """Return one FP32 ``[HV, V + K, K]`` reverse map per row of ``bounds`` in one launch.

        Packed as ``[C; R]`` with ``d_entry_state = d_exit_state @ R + C``, where ``C`` is the
        cotangent the range's own ``d_output`` sends to its entry state. Rows follow the contract
        of ``ChunkKDAPrepared.state_summaries``.
        """
        assert self.prepared.qg is not None and self.prepared.kg is not None
        assert self.prepared.w is not None and self.prepared.aqk is not None
        return build_state_grad_summaries(
            self.prepared.qg,
            self.prepared.kg,
            self.prepared.w,
            self.d_output,
            self.prepared.aqk,
            self.saved.cumulative_gate,
            self.scale,
            bounds,
            fastmath=self.fastmath,
            batch_invariant=self.saved.batch_invariant,
        )

    def run(
        self, d_final_state: torch.Tensor | None = None
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
    ]:
        """Finish the local backward from one FP32 ``[N, HV, V, K]`` exit cotangent per sequence.

        Returns ``(dq, dk, dv, dgate, dbeta, d_initial_state)``; the last is ``None`` when the
        forward ran without an entry state.
        """
        if d_final_state is not None:
            d_final_state = normalize_compact_tensor(d_final_state.float())
        saved = self.saved
        dq, dk, dv, d_cumulative, dbeta, d_initial_state = _finish_chunk_kda_bwd(
            saved.q,
            saved.k,
            saved.v,
            saved.cumulative_gate,
            saved.beta,
            self.d_output,
            d_final_state,
            self.initial_state,
            self.metadata,
            self.prepared,
            scale=self.scale,
            fastmath=self.fastmath,
            autotune=should_autotune(self.autotune),
        )
        dgate = _plain_gate_scan_op(d_cumulative, saved.cu_seqlens, saved.chunk_offsets, True)
        return dq, dk, dv, dgate, dbeta, d_initial_state


@dataclass
class ChunkKDAWarpdriveBackward:
    """Backward handle: ``run`` is the warpdrive stateful backward; the reverse maps are
    warpdrive's.

    Each subsequence's ``[C; R]`` map is the entry cotangent of warpdrive's backward run with a
    zero exit cotangent (``C``) and the forward transition transposed (``R``, the exact adjoint; a
    natively probed adjoint would round differently). When the summaries split, the handle
    holds the pieces' reverse maps and checkpoints, computed by ``prepare_backward``, and
    ``run`` finishes from them (NOTE [Staged piece plans]). Nothing is consumed, so ``run`` and
    ``state_grad_summaries`` may be called in either order.
    """

    saved: ChunkKDAWarpdriveSaved
    d_output: torch.Tensor
    initial_state: torch.Tensor | None
    scale: float
    fastmath: bool
    # Match forward precision in recomputation, gradient kernels and reverse summaries.
    intra_chunk_dtypes: str
    # Set when the summaries split (NOTE [Staged piece plans] in
    # ``attn_gym.linear._delta_rule.warpdrive.drivers.staged``).
    pieces: BackwardPieces | None = None

    @property
    def batch_invariant(self) -> bool:
        """The forward's ``kernel_options["batch_invariant"]``, recorded by its tape's type."""
        return self.saved.batch_invariant

    def state_grad_summaries(self, bounds: torch.Tensor) -> torch.Tensor:
        """Return one FP32 ``[HV, V + K, K]`` reverse map per row of ``bounds`` in one launch.

        Rows follow NOTE [Summary ranges are subsequences].
        """
        from attn_gym.linear._delta_rule.warpdrive.drivers import staged
        from attn_gym.linear._delta_rule.warpdrive.launchers.state_summary import (
            build_warpdrive_state_grad_summaries,
        )

        saved = self.saved
        if self.pieces is not None:
            return staged.gather(self.pieces, saved.cu_seqlens, bounds)
        return build_warpdrive_state_grad_summaries(
            saved.q,
            saved.k,
            saved.v,
            saved.gate,
            saved.beta,
            self.d_output,
            saved.cu_seqlens,
            self.scale,
            transpose_forward_transition=True,
            bounds=bounds,
            fastmath=self.fastmath,
            intra_chunk_dtypes=self.intra_chunk_dtypes,
            # Uncut exactly when the forward's summaries were: its tape has no plan.
            batch_invariant=saved.plan_work_items is None,
        )

    def run(
        self, d_final_state: torch.Tensor | None = None
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
    ]:
        """Run warpdrive's backward from one FP32 ``[N, HV, V, K]`` exit cotangent per sequence.

        Returns ``(dq, dk, dv, dgate, dbeta, d_initial_state)``; the last is ``None`` when the
        forward ran without an entry state. An absent ``d_final_state`` skips the cotangent load
        and gives the token gradients of an explicit zero.
        """
        saved = self.saved
        d_final_state = _normalize_warpdrive_state(d_final_state)
        operands = (saved.q, saved.k, saved.v, saved.gate, saved.beta, self.d_output)
        if self.pieces is not None:
            from attn_gym.linear._delta_rule.warpdrive.drivers import staged

            *grads, d_initial_state = staged.backward_from_pieces(
                *(t.select(0, 0) for t in operands),
                saved.cu_seqlens,
                self.pieces,
                scale=self.scale,
                d_final_state=d_final_state,
                d_initial_state=self.initial_state is not None,
                fastmath=self.fastmath,
                intra_chunk_dtypes=self.intra_chunk_dtypes,
            )
            return (*(grad.unsqueeze(0) for grad in grads), d_initial_state)
        if self.initial_state is None:
            grads = chunk_warpdrive_packed_bwd_with_exit_cotangent_op(
                *operands,
                saved.cu_seqlens,
                d_final_state,
                self.scale,
                self.fastmath,
                self.intra_chunk_dtypes,
                self.batch_invariant,
                saved.entry_states,
            )
            return (*grads, None)
        return chunk_warpdrive_packed_bwd_with_state_op(
            *operands,
            saved.cu_seqlens,
            self.initial_state,
            d_final_state,
            self.scale,
            self.fastmath,
            self.intra_chunk_dtypes,
            self.batch_invariant,
            saved.entry_states,
        )


def chunk_kda_prepare_backward(
    saved: ChunkKDASaved | ChunkKDAWarpdriveSaved,
    d_output: torch.Tensor | None,
    initial_state: torch.Tensor | None,
    *,
    scale: float,
    fastmath: bool | None = None,
    kernel_options: KDAStagedOptions | None = None,
) -> ChunkKDABackward | ChunkKDAWarpdriveBackward:
    """Recompute the local backward tensors before any reverse-summary exchange.

    ``initial_state`` is the entry state the forward ``run`` consumed and ``scale`` is the
    forward handle's resolved ``prepared.scale``; there is no default because a silently
    re-derived scale would corrupt every gradient. Both live outside ``saved`` because the
    caller's autograd function owns them. ``d_output`` must have the saved values' shape and
    device and ``scale`` must be finite and positive. The tape selects the backend: a warpdrive tape
    (:class:`ChunkKDAWarpdriveSaved`) returns :class:`ChunkKDAWarpdriveBackward`.
    Recomputation and gradients run the forward's ``fastmath`` and ``kernel_options``, which
    ``saved`` carries, so both may be omitted. Repeating them is allowed; a value that contradicts
    the forward raises ``ValueError``. ``"auto"``, ``"autotune": True`` and ``"batch_invariant": False``
    pin nothing and inherit. Backward also reuses the forward's summary plan. Pass a
    warpdrive ``exact_recompute`` tape read after the ``run`` being differentiated (NOTE
    [Staged entry states]); one read before any ``run`` raises when that run records piece
    entry states.
    """
    d_output, scale = normalize_backward_span(saved.v, saved.q.shape[-1], d_output, scale)
    warpdrive = isinstance(saved, ChunkKDAWarpdriveSaved)
    options = resolve_kernel_options(
        kernel_options,
        KDA_STAGED_OPTION_SPEC,
        op_name="chunk_kda_prepare_backward",
        saved={
            "backend": "warpdrive" if warpdrive else "fused",
            "batch_invariant": saved.batch_invariant,
            **saved.policy,
        },
    )
    reject_unsupported_options(options, "warpdrive" if warpdrive else "fused", op_name="chunk_kda_prepare_backward")
    if "fastmath" in saved.policy:
        fastmath = inherit_option("fastmath", fastmath, saved.policy["fastmath"], op_name="chunk_kda_prepare_backward")
    elif fastmath is None:
        fastmath = True
    intra_chunk_dtypes = options.intra_chunk_dtypes
    if "intra_chunk_dtypes" not in saved.policy:
        intra_chunk_dtypes = resolve_intra_chunk_dtypes(
            intra_chunk_dtypes, kernel_dtype(saved.q, saved.k, saved.v), op_name="chunk_kda_prepare_backward"
        )
    if options.split_backward or options.split_forward:
        raise ValueError("split schedules are not supported by chunk_kda_prepare_backward")
    if warpdrive:
        from attn_gym.linear._delta_rule.warpdrive.drivers import staged

        launch = staged.restore_plan(saved)
        if saved.entry_states is None and _entry_state_rows(saved) is not None:
            raise ValueError(
                "this exact_recompute tape holds no piece entry states: pass the prepared "
                "handle's `saved` read after the `run` being differentiated (NOTE [Staged "
                "entry states])"
            )
        initial_state = _normalize_warpdrive_state(initial_state)
        pieces = staged.backward_pieces(
            *(t.select(0, 0) for t in (saved.q, saved.k, saved.v, saved.gate, saved.beta, d_output)),
            saved.cu_seqlens,
            launch,
            scale=scale,
            initial_state=initial_state,
            fastmath=fastmath,
            intra_chunk_dtypes=intra_chunk_dtypes,
        )
        return ChunkKDAWarpdriveBackward(
            saved,
            d_output,
            initial_state,
            scale,
            fastmath,
            intra_chunk_dtypes,
            pieces,
        )
    metadata = None
    if saved.cu_seqlens is not None:
        assert saved.chunk_offsets is not None
        metadata = RaggedChunkMetadata.from_offsets(saved.cu_seqlens, saved.chunk_offsets, saved.q.shape[1], CHUNK_SIZE)
    initial_state = _normalize_state(initial_state)  # The backward recomputes the chain from it.
    prepared = _prepare_chunk_kda_bwd(
        saved.q,
        saved.k,
        saved.v,
        saved.cumulative_gate,
        saved.beta,
        saved.aqk,
        saved.akk,
        d_output,
        initial_state,
        metadata,
        scale=scale,
        chunk_size=CHUNK_SIZE,
        autotune=should_autotune(options.autotune),
        schedule=options.schedule,
        fastmath=fastmath,
    )
    return ChunkKDABackward(saved, d_output, initial_state, metadata, prepared, scale, options.autotune, fastmath)


__all__ = [
    "ChunkKDABackward",
    "ChunkKDAInvariantSaved",
    "ChunkKDAPrepared",
    "ChunkKDASaved",
    "ChunkKDAWarpdriveBackward",
    "ChunkKDAWarpdriveExactSaved",
    "ChunkKDAWarpdriveInvariantSaved",
    "ChunkKDAWarpdrivePrepared",
    "ChunkKDAWarpdriveSaved",
    "chunk_kda_prepare",
    "chunk_kda_prepare_backward",
]
