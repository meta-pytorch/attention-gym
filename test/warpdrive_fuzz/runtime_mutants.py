"""Inject layer bugs that the GPU tests must catch.

Each mutant patches one derivation through a ``pytest.MonkeyPatch`` that stays active for the
whole session, through every compile. test_mutants.py runs its listed tests in a child pytest
with ``-p warpdrive_fuzz.runtime_mutants`` and WDFUZZ_MUTANT set. Their kernels compile against
the broken layer. Passing tests mean that failure class is not covered.
"""

from __future__ import annotations

import os

import pytest
from cutlass import cute

from attn_gym.warpdrive import channels, cluster, kernel, scheduling
from attn_gym.warpdrive.channels import (
    Channel,
    ConsumerEnd,
    Handle,
    Span,
    Threads,
    Warps,
    _End,
)
from attn_gym.warpdrive.tracing import wait_range


def join_short(mp):
    """Joins expect one warp fewer: the empty barrier completes before the last consumer."""
    orig = Channel.slot_counts

    def slot_counts(self, side):
        counts = orig(self, side)
        if side == "consumer" and self.consumer is Threads and not self.internal:
            return [c - 32 if c > 32 else c for c in counts]
        return counts

    mp.setattr(Channel, "slot_counts", slot_counts)


def warps_short(mp):
    """``Warps`` sides expect one warp fewer: a stage completes before its last warp arrives."""
    orig = Channel.slot_counts

    def slot_counts(self, side):
        counts = orig(self, side)
        if (self.consumer if side == "consumer" else self.producer) is Warps:
            return [c - 1 if c > 1 else c for c in counts]
        return counts

    mp.setattr(Channel, "slot_counts", slot_counts)


def ring_wait_phase(mp):
    """Ring consumers wait on the wrong parity (a fresh full barrier passes immediately)."""

    def wait(self, slot=None):
        self._check_slot(slot, "wait")
        index, phase, label = self._next(slot)
        if not self._chan.fixed and not self._chan.internal:
            phase = phase ^ 1
        self._trace.record(self._chan.name, "wait", label)
        with wait_range(self._trace, f"{self._chan.name}.wait"):
            cute.arch.mbarrier_wait(self._full(index), phase)
        return Handle(self, index, phase, label, False)

    mp.setattr(ConsumerEnd, "wait", wait)
    mp.setattr(ConsumerEnd, "consume", wait)


def slots_shared_phase(mp):
    """Using one slot flips every slot's phase bit (slots lose their independence)."""
    orig = _End._next

    def _next(self, slot):
        out = orig(self, slot)
        chan = self._chan
        if chan.fixed and not chan.internal and chan.n > 1:
            self._state = self._state ^ (((1 << chan.n) - 1) ^ (1 << slot))
        return out

    mp.setattr(_End, "_next", _next)


def static_stride(mp):
    """StaticPersistent strides one unit too far: items are skipped."""
    mp.setattr(
        scheduling.StaticPersistent,
        "next_index",
        lambda self, index, problem: index + problem.units() + 1,
    )


@cute.jit
def _no_report(workspace, units):
    pass


def atomic_no_reset(mp):
    """AtomicPersistent never reports or resets its counter: the next launch starts dirty."""
    mp.setattr(scheduling, "_report_finished", _no_report)


def turn_no_wait(mp):
    """Turnstile seats enter without waiting for their turn."""

    def __enter__(self):
        e = self._end
        if e._ts.enabled:
            e._trace.record(e._ts.name, "turn", e._seat)

    mp.setattr(channels._TurnScope, "__enter__", __enter__)


def span_no_wait(mp):
    """A span's ``begin()`` does not wait: the consumer reads a stage before it is filled."""

    def begin(self, i):
        self._progress.begin_site = "mutant"
        self._progress.loop = channels.current_block()
        self._open(once="first")

    mp.setattr(Span, "begin", begin)


def span_signal_first(mp):
    """A span signals in its loop's first iteration: the stage is published half filled."""
    mp.setattr(Span, "_trips", lambda self, i, op: 1)


def per_role_join_short(mp):
    """Per-role consumer joins expect one warp fewer: each epoch's surplus arrivals complete
    the next phase early until the producer's parity wait misses a phase and hangs."""
    orig = Channel.slot_counts

    def slot_counts(self, side):
        counts = orig(self, side)
        if side == "consumer" and self.per_role:
            return [c - 32 if c > 32 else c for c in counts]
        return counts

    mp.setattr(Channel, "slot_counts", slot_counts)


def pair_join_short(mp):
    """Pair-scoped Threads joins expect one warp fewer on the leader's barrier."""
    orig = cluster.derive_scope

    def derive_scope(chan, clu):
        scope = orig(chan, clu)
        if scope.pair and not chan.internal:
            for counts, mech in (
                (scope.full_counts, chan.producer),
                (scope.empty_counts, chan.consumer),
            ):
                if mech is Threads:
                    for rank in counts:
                        counts[rank] = [c - 32 if c > 32 else c for c in counts[rank]]
        return scope

    mp.setattr(cluster, "derive_scope", derive_scope)
    mp.setattr(kernel, "derive_scope", derive_scope)


def override_ignored(mp):
    """Count overrides are dropped: barriers keep the derived counts, so per-warp manual
    arrivals (``signal=False`` plus an override) never complete a phase."""
    mp.setattr(kernel, "apply_overrides", lambda chan, scope, clu: scope)


def signal_false_signals(mp):
    """``commit(signal=False)``/``release(signal=False)`` still signal: arrivals double."""
    orig_commit, orig_release = Handle.commit, Handle.release

    def commit(self, signal=True):
        orig_commit(self, signal)
        if not signal:
            self._end._signal(self.index)

    def release(self, signal=True):
        orig_release(self, signal)
        if not signal:
            self._end._signal(self.index)

    mp.setattr(Handle, "commit", commit)
    mp.setattr(Handle, "release", release)


def decode_unguarded(mp):
    """Mapping-decoded streams only: decode any index as if ``decodes_any_index`` were set."""

    def _decode(self, index, problem, state):
        return scheduling._keep_words(problem.stream.mapping, index, problem.space, state)[1:]

    mp.setattr(scheduling.IndexSchedule, "_decode", _decode)


def pdl_no_wait(mp):
    """``PdlWait`` issues no ``griddepcontrol.wait``: a dependent reads the table early."""
    mp.setattr(scheduling.PdlWait, "wait", lambda self: None)


def raw_counts_wrong(mp):
    """``Barriers(counts=...)`` initializes each barrier with twice its count."""
    orig = kernel.WarpSpecialized._barrier_plan

    def _barrier_plan(self):
        plan, off = orig(self)
        out = []
        for name, o, counts in plan:
            if name in self._ws_raw_bars and self._ws_raw_bars[name].counts:
                counts = {c: [2 * x for x in v] for c, v in counts.items()}
            out.append((name, o, counts))
        return out, off

    mp.setattr(kernel.WarpSpecialized, "_barrier_plan", _barrier_plan)


def umma_commit_early(mp):
    """Replace tcgen05.commit with an elected arrive, publishing before MMA completion.

    The epilogue may read the accumulator before MMA writes finish, and TMA may overwrite
    A/B stages before MMA reads finish.
    """
    orig = _End._arrive

    def _arrive(self, mech, bar, fence, mask):
        if mech is channels.Umma:
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive(bar)
            return
        orig(self, mech, bar, fence, mask)

    mp.setattr(_End, "_arrive", _arrive)


def view_endpoint_stage(mp):
    """``h.data``/``h.view`` address the endpoint's next ring stage instead of the handle's
    own: wrong whenever another handle of the end opened in between."""
    data, view = Handle.data.fget, Handle.view

    def at_endpoint(h):
        if h._end._chan.fixed:
            return h
        moved = object.__new__(Handle)
        moved.__dict__.update(h.__dict__)
        moved.index = h._end._state.index
        return moved

    mp.setattr(Handle, "data", property(lambda self: data(at_endpoint(self))))
    mp.setattr(
        Handle, "view", lambda self, *args, **kwargs: view(at_endpoint(self), *args, **kwargs)
    )


def shared_instance_static(mp):
    """A shared body passes ``Instance`` the first instance's static index instead of the
    runtime one (the round-robin turns stay right)."""
    orig = kernel.WarpSpecialized._role_args

    def _role_args(self, unit, instance, ctx, trace):
        args = orig(self, unit, instance, ctx, trace)
        return [
            unit[0].index if ann is kernel.Instance else a
            for (_, ann), a in zip(unit[0].params, args)
        ]

    mp.setattr(kernel.WarpSpecialized, "_role_args", _role_args)


def unread_no_wait(mp):
    """``consume_unread()`` releases without waiting: its arrival lands in the previous
    epoch's phase, so the producer refills a stage the other consumer still reads."""

    def consume_unread(self, slot=None):
        self._check_slot(slot, "wait")
        index, _, _ = self._next(slot)
        self._signal(index, fenced=False)

    mp.setattr(ConsumerEnd, "consume_unread", consume_unread)


def no_after_thread_sync(mp):
    """Managed waits skip ``tcgen05.fence::after_thread_sync``: a tcgen05 role's MMA or TMEM
    access is no longer ordered after the wait it follows (PTX ISA 9.7.18.6.3). No current GPU
    shows it; the PTX check must."""
    mp.setattr(channels, "after_sync", lambda trace, skip=None: None)


def no_before_thread_sync(mp):
    """Managed thread signals skip ``tcgen05.fence::before_thread_sync``: a tcgen05 role's
    completed TMEM loads and stores are no longer ordered before its release."""
    mp.setattr(channels, "before_sync", lambda trace, skip=None: None)


def skip_covers_needed_fence(mp):
    """Every ``skip_fence=`` override drops both thread-sync fences of its call (and every teardown
    skip both waits), so an override on a call with one redundant fence also drops the needed
    one: the persistent GEMM epilogue's syncs around its TMA store."""
    from attn_gym.warpdrive.protocol import FenceSkip

    mp.setattr(FenceSkip, "covers", lambda self, kind: True)


def teardown_no_drain(mp):
    """The TMEM teardown skips tcgen05.wait::ld/st: a role's last loads may still be in flight
    when the allocator warp frees TMEM. No current GPU shows it; the PTX check must."""
    kernel._teardown_drain = lambda trace: None


# mutant -> (patch(mp), test file in test/warpdrive, test that fails or hangs with it applied)
MUTANTS = {
    "join_short": (join_short, "test_warpdrive.py", "test_multi_warp_arrival_counts"),
    "warps_short": (
        warps_short,
        "test_warpdrive_warps.py",
        "test_warps_publish_and_release_whole_warps",
    ),
    "ring_wait_phase": (
        ring_wait_phase,
        "test_warpdrive_barrier_init.py",
        "test_deep_ring_arrival_counts_and_wraparound[1]",
    ),
    "slots_shared_phase": (
        slots_shared_phase,
        "test_warpdrive.py",
        "test_slots_payload_round_trip",
    ),
    "static_stride": (
        static_stride,
        "test_warpdrive_scheduling.py",
        "test_static_assignment_strides_by_the_grid",
    ),
    "atomic_no_reset": (
        atomic_no_reset,
        "test_warpdrive_scheduling.py",
        "test_concurrent_launches_use_one_workspace_per_stream",
    ),
    "turn_no_wait": (turn_no_wait, "test_warpdrive.py", "test_turnstile_alternates_seats"),
    "span_no_wait": (
        span_no_wait,
        "test_warpdrive_spans.py",
        "test_span_waits_in_the_first_iteration_and_signals_in_the_last[producer-2-loop-span]",
    ),
    "span_signal_first": (
        span_signal_first,
        "test_warpdrive_spans.py",
        "test_span_waits_in_the_first_iteration_and_signals_in_the_last[producer-1-loop-handle]",
    ),
    "per_role_join_short": (
        per_role_join_short,
        "test_warpdrive_per_role.py",
        "test_joint_gemm_mma_and_cuda_threads_read_every_stage[300-136-776]",
    ),
    "pair_join_short": (
        pair_join_short,
        "test_warpdrive_cluster.py",
        "test_toy_runs[ClusterToy-pair-ok]",
    ),
    "override_ignored": (
        override_ignored,
        "test_warpdrive_hardening.py",
        "test_raw_interop_consumer_sees_every_epoch[1]",
    ),
    "signal_false_signals": (
        signal_false_signals,
        "test_warpdrive_exclusive.py",
        "test_unequal_owners_with_overridden_counts_and_dynamic_skip",
    ),
    "decode_unguarded": (
        decode_unguarded,
        "test_warpdrive_scheduling.py",
        "test_empty_and_overflowing_spaces[static_checked-single]",
    ),
    "pdl_no_wait": (
        pdl_no_wait,
        "test_warpdrive_scheduler_interface.py",
        "test_device_built_list_under_pdl[atomic-single-packed]",
    ),
    "raw_counts_wrong": (
        raw_counts_wrong,
        "test_warpdrive_hardening.py",
        "test_layer_initialized_barriers_complete_after_their_count",
    ),
    "umma_commit_early": (umma_commit_early, "test_warpdrive.py", "test_gemm[128-256-64]"),
    "view_endpoint_stage": (
        view_endpoint_stage,
        "test_warpdrive_storage.py",
        "test_buffer_views_project_each_handles_stage",
    ),
    "shared_instance_static": (
        shared_instance_static,
        "test_warpdrive_shared_body.py",
        "test_shared_body_matches_static_instances[True-ascending]",
    ),
    "no_after_thread_sync": (
        no_after_thread_sync,
        "test_warpdrive_thread_sync.py",
        "test_tcgen05_roles_alone_take_the_fences",
    ),
    "no_before_thread_sync": (
        no_before_thread_sync,
        "test_warpdrive_thread_sync.py",
        "test_toy_ptx_is_fenced",
    ),
    "skip_covers_needed_fence": (
        skip_covers_needed_fence,
        "test_warpdrive_thread_sync.py",
        "test_persistent_gemm_ptx_is_fenced[cta]",
    ),
    "teardown_no_drain": (
        teardown_no_drain,
        "test_warpdrive_thread_sync.py",
        "test_teardown_completes_tmem_accesses",
    ),
    "unread_no_wait": (
        unread_no_wait,
        "test_warpdrive_consume_unread.py",
        "test_consume_unread_passes_over_epochs[unread]",
    ),
}


def pytest_configure(config) -> None:
    """Apply ``WDFUZZ_MUTANT`` when loaded with ``-p warpdrive_fuzz.runtime_mutants``; the patch
    is undone when the session ends."""
    if name := os.environ.get("WDFUZZ_MUTANT"):
        mp = pytest.MonkeyPatch()
        config.add_cleanup(mp.undo)
        MUTANTS[name][0](mp)
