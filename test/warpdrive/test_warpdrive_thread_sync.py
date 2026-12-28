"""tcgen05 thread-sync fences: the PTX checker, and the fences the layer emits.

PTX orders tcgen05 operations of different threads through a synchronization only with
``tcgen05.fence::before_thread_sync`` before the signal and ``::after_thread_sync`` after the
wait (ISA 9.7.18.6.3). The checker (``ptx_check``) is exercised on hand-written PTX, then run on
the PTX of compiled kernels: the layer fences every managed wait and signal of a role that
issues tcgen05 operations, except where a call skips a fence, and the TMEM teardown.
"""

import re
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("cutlass.cute")

import cutlass
from cuda.bindings import driver as cuda
from cutlass import Int32, cute
from cutlass.cute.arch import inline_ptx
from kernel_ptx import compile_ptx

from attn_gym.warpdrive import (
    ClusterLaunchControl,
    Consumer,
    CtaPair,
    Local,
    NamedBarrier,
    Producer,
    Ring,
    StaticPersistent,
    Threads,
    Tmem,
    TmemPlan,
    Warps,
    WarpSpecialized,
    role,
    unchecked,
)
from attn_gym.warpdrive.cache import compile_tvm_ffi, jit_cache, make_fake_compact_tensor
from attn_gym.warpdrive.named import TMEM_TEARDOWN_BARRIER_ID
from attn_gym.warpdrive.protocol import ProtocolError, fence_skip, teardown_skip
from attn_gym.warpdrive.ptx_check import (
    TMEM_DRAIN_TAG,
    UNCHECKED_COPY_DRAIN_FILE,
    check_all,
    check_cluster_arrivals,
    check_tcgen05_sync,
    check_tmem_handoffs,
)

# ---- the checker on hand-written PTX ----------------------------------------------------


def _entry(body: str) -> str:
    return f".visible .entry k(\n\t.param .u64 p\n)\n{{\n\t.reg .b32 %r<9>;\n{body}\n\tret;\n}}\n"


WAIT = """\t{
\t.reg .pred P1;
\tLAB_WAIT:
\tmbarrier.try_wait.parity.shared.b64 P1, [%r1], %r2, 10000000;
\t@P1 bra.uni DONE;
\tbra.uni LAB_WAIT;
\tDONE:
\t}"""
LD = "\ttcgen05.ld.sync.aligned.32x32b.x2.b32 {%r3, %r4}, [%r5];"
ARRIVE = "\tmbarrier.arrive.shared.b64 %rd1, [%r1];"
AFTER = "\ttcgen05.fence::after_thread_sync;"
BEFORE = "\ttcgen05.fence::before_thread_sync;"
MMA = "\t{ .reg .pred p; setp.ne.b32 p, %r6, 0; tcgen05.mma.cta_group::1.kind::f16 [%r1], %rd2, %rd3, %r4, p; }"
COMMIT = "\ttcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%r1];"


@pytest.mark.parametrize("scope", ["", ".release.cta", ".relaxed.cta"])
@pytest.mark.parametrize("order", ["acquire", "relaxed"])
def test_cluster_arrivals_match_peer_barriers_by_offset(scope, order):
    ptx = _entry(f"""
        add.s32 %r2, %r1, 160;
        mapa.shared::cluster.u32 %r3, %r2, 0;
        mbarrier.arrive{scope}.shared::cluster.b64 _, [%r3], 1;
        mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%r3], 1;
        mbarrier.arrive.expect_tx.shared::cluster.b64 _, [%r3], 16;
        mbarrier.arrive.shared.b64 %rd1, [%r2];
        add.s32 %r4, %r1, 168;
        mapa.shared::cluster.u32 %r5, %r4, 0;
        mbarrier.arrive.shared::cluster.b64 _, [%r5], 1;
        add.s32 %r6, %r1, 160;
        mbarrier.try_wait.parity.{order}.cluster.shared::cta.b64 %p1, [%r6], 0;
        fence.acquire.sync_restrict::shared::cluster.cluster;
    """)
    findings = check_cluster_arrivals(ptx)
    # Only a full cluster acquire permits the local CTA arrival, full release and transaction arm.
    assert len(findings) == (4 if order == "relaxed" else 1)
    assert all(f.rule == "cluster-arrive" and "[%r6]" in f.origin_text for f in findings)
    assert "[%r3]" in findings[0].text


RESTRICTED_RELEASE = "fence.release.sync_restrict::shared::cta.cluster;"
REMOTE = "mbarrier.arrive.shared::cluster.b64 _, [%r2], 1;"
RELAXED = "mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [%r2], 1;"


@pytest.mark.parametrize(
    "setup, arrival",
    [
        ("mapa.u64 %rd2, %rd1, 0;", "mbarrier.arrive.b64 _, [%rd2];"),
        ("", "mbarrier.arrive.release.cta.shared::cluster.multicast::cluster::32b.b64 _, [%rd1], 3;"),
    ],
)
def test_cluster_arrivals_recognize_remote_addressing(setup, arrival):
    wait = "mbarrier.try_wait.parity.acquire.cluster.b64 %p1, [%rd1], 0;"
    (finding,) = check_cluster_arrivals(_entry(setup + arrival + wait))
    assert finding.rule == "cluster-arrive"


@pytest.mark.parametrize(
    "arrival",
    [
        REMOTE.replace("arrive.", "arrive.release.cluster."),
        RESTRICTED_RELEASE + RELAXED,
        RESTRICTED_RELEASE + RELAXED.replace("shared::cluster", "shared::cta"),
    ],
)
def test_cluster_arrival_needs_cluster_wait(arrival):
    (finding,) = check_cluster_arrivals(_entry(arrival + "mbarrier.try_wait.parity.shared.b64 %p1, [%r2], 0;"))
    assert finding.rule == "cluster-arrive"


@pytest.mark.parametrize("boundary", ["@%p1 bra done;", "st.shared.b32 [%r1], 0;", "bar.sync 0;", "target:"])
def test_restricted_release_cannot_cross_boundary(boundary):
    setup = "shl.b32 %r3, %r4, 3; selp.b32 %r5, %r3, 0, %p2;"
    assert not check_cluster_arrivals(_entry(RESTRICTED_RELEASE + setup + RELAXED))
    branch = "@%p1 bra target;" if boundary == "target:" else ""
    ptx = _entry(branch + RESTRICTED_RELEASE + boundary + "\n" + setup + RELAXED + "done:\n")
    assert "cluster-fence" in {f.rule for f in check_cluster_arrivals(ptx)}


def test_relaxed_arrival_is_allowed_only_for_the_pair_dealloc():
    before, after = "tcgen05.fence::before_thread_sync;", "tcgen05.fence::after_thread_sync;"
    peer = "mapa.shared::cluster.u32 %r3, %r2, 1;"
    arrive = "mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [%r3], 1;"
    probe = "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 %p1, [%r2], 0;"
    wait = f"wait:\n {probe} @!%p1 bra wait;"
    # CuTeDSL's loop: a peeled first probe, then a retry on the negated predicate of the second.
    retry = probe.replace("%p1", "%p3") + "not.pred %p4, %p3;"
    peeled = f"{probe} @%p1 bra done; wait:\n {retry} @%p4 bra wait; done:\n"
    free = "tcgen05.dealloc.cta_group::2.sync.aligned.b32 %r4, 32;"

    def rules(*body):  # the store by an earlier role: the handshake does not publish it
        return {f.rule for f in check_cluster_arrivals(_entry("st.shared.b32 [%r1], 1;" + "".join(body)))}

    assert not rules(before, peer, arrive, wait, after, free)
    assert not rules(before, peer, arrive, peeled, after, free)
    # CuTeDSL's spelling for SM107's 576 columns.
    assert not rules(before, peer, arrive, wait, after, free.replace("dealloc.", "dealloc.exclusive."))
    for broken in (
        (peer, arrive, wait, after, free),
        (before, peer, arrive, after, free),
        (before, peer, arrive, wait, free),
        (before, peer, arrive, wait.replace(".acquire.cluster", ""), after, free),
        (before, peer, arrive, wait.replace("[%r2]", "[%r2+8]"), after, free),
        (before, peer, arrive, "ld.shared.b32 %r9, [%r1];", wait, after, free),
        (before, peer, arrive, "bra other;", wait, after, free, "other:\n"),
        (before, peer, arrive, "@%p2 bra skip;", wait, "skip:\n", after, free),
        (before, peer, arrive.replace("%r3", "%r2"), wait, after, free),
        (before, peer, arrive, probe, after, free),  # one probe, never retried
        (before, peer, arrive, probe, "@!%p1 bra skip;", after, "skip:\n", free),  # a miss skips the fence
        (before, peer, arrive, probe, "@!%p1 bra skip;", "skip:\n", after, free),
        (before, peer, arrive, wait.replace("@!%p1", "@%p1"), after, free),  # retries on success
        (before, peer, arrive, peeled.replace("@%p1", "@!%p1"), after, free),
        (before, peer, arrive, peeled.replace("@%p4", "@!%p4"), after, free),
        (before, peer, arrive, wait.replace("@!%p1", "setp.eq.u32 %p1, %r5, 0; @!%p1"), after, free),
        (before, peer, arrive, peeled.replace("not.pred", "@%p2 not.pred"), after, free),
        (before, peer, arrive, wait, "@%p2 " + after, free),
    ):
        assert rules(*broken) >= {"cluster-fence", "cluster-store"}, broken


@pytest.mark.parametrize("between", ["", "bar.warp.sync -1;", "@%p1 membar.cta;", "@%p1 bra skip; membar.cta; skip:\n"])
def test_remote_arrival_needs_lane_fence_on_every_path(between):
    ptx = _entry("st.shared.b32 [%r1], 1;" + between + REMOTE)
    (finding,) = check_cluster_arrivals(ptx)
    assert finding.rule == "cluster-store" and finding.origin_text.startswith("st.shared")


@pytest.mark.parametrize(
    "fence",
    [
        "membar.cta;",
        "fence.proxy.async.shared::cta;",
        "fence.proxy.async::generic.release.sync_restrict::shared::cta.cluster;",
        "fence.acq_rel.cta;",
    ],
)
def test_lane_fence_orders_remote_arrival(fence):
    store = "st.shared.b32 [%r1], 1;"
    assert not check_cluster_arrivals(_entry(store + fence + REMOTE))
    assert not check_cluster_arrivals(_entry(store + REMOTE.replace("arrive.", "arrive.release.cluster.")))


def test_remote_arrival_on_another_lane_does_not_publish_this_lanes_store():
    ptx = _entry(f"setp.eq.u32 %p1, %tid.x, 0; @%p1 st.shared.b32 [%r1], 1; @!%p1 {REMOTE}")
    assert not check_cluster_arrivals(ptx.replace(")\n{", ") .reqntid 32\n{"))


def test_cluster_scheduler_store_does_not_reach_a_different_warps_arrival():
    # Like MLA, the scheduler is selected by both warp and CTA rank, the relay by warp alone.
    ptx = _entry(f"""
        setp.ge.u32 %p1, %tid.x, 32;
        setp.ne.u32 %p2, %cluster_ctarank, 0;
        or.pred %p3, %p1, %p2;
        @%p3 bra skip;
        st.shared.b32 [%r1], 1;
        skip:
        @%p1 {REMOTE}
    """).replace(")\n{", ") .reqntid 64\n{")
    assert not check_cluster_arrivals(ptx)
    (finding,) = check_cluster_arrivals(ptx.replace("@%p1 ", "@!%p1 "))
    assert finding.rule == "cluster-store"


def test_count_only_exemption_does_not_publish_to_other_barriers():
    ptx = _entry("st.shared.b32 [%r1], 1;" + REMOTE.replace("%r2", "%r2+8") + REMOTE)
    (finding,) = check_cluster_arrivals(ptx, count_only_offsets={8})
    assert finding.rule == "cluster-store" and "[%r2]" in finding.text


def _rules(*lines: str, **kwargs) -> list[str]:
    return [f.rule for f in check_tcgen05_sync(_entry("\n".join(lines)), **kwargs)]


@pytest.mark.parametrize(
    "lines, rules",
    [
        ((WAIT, AFTER, LD, "\ttcgen05.wait::ld.sync.aligned;", BEFORE, ARRIVE), []),
        ((WAIT, LD), ["after"]),  # 9.7.18.6.4.4: the waiter fences before its tcgen05.ld
        ((LD, ARRIVE), ["before"]),  # the signaller fences after its tcgen05.ld
        ((LD, "\ttcgen05.wait::ld.sync.aligned;", ARRIVE), ["before"]),  # completion is not order
        ((MMA, COMMIT, ARRIVE), []),  # tcgen05.commit fences the MMAs it tracks
        ((LD, COMMIT, ARRIVE), ["before"]),  # but not tcgen05.ld/st
        ((WAIT, AFTER, MMA), []),
        ((WAIT, MMA), ["after"]),
        ((LD, BEFORE, "\tbar.warp.sync -1;", ARRIVE), []),  # the Warps signal
        ((LD, "\tbarrier.sync 3, 128;"), ["before"]),  # a barrier sync is a signal
        (("\tbar.sync 3, 128;", LD), ["after"]),  # and a wait
        (("\tbar.arrive 3, 128;", LD), []),  # an arrive alone is not a wait
        ((LD, "\tst.release.gpu.global.b32 [%rd1], %r1;"), ["before"]),
        (
            ("\tbarrier.sync 2, 128;", "\ttcgen05.dealloc.cta_group::1.sync.aligned.b32 %r1, 32;"),
            ["after"],
        ),
        # A guarded fence or commit may not run: the path past a false predicate is unfenced.
        ((LD, "\t@%p1 " + BEFORE.strip(), ARRIVE), ["before"]),
        ((WAIT, "\t@%p1 " + AFTER.strip(), LD), ["after"]),
        ((MMA, "\t@%p1 " + COMMIT.strip(), ARRIVE), ["before"]),
        ((WAIT, AFTER, "\t@%p1 " + LD.strip(), BEFORE, ARRIVE), []),
        # An unknown tcgen05 instruction counts as an asynchronous operation, and a commit
        # does not fence it.
        (("\ttcgen05.future.b32 [%r1];", ARRIVE), ["before"]),
        (("\ttcgen05.future.b32 [%r1];", COMMIT, ARRIVE), ["before"]),
        ((WAIT, "\tret.uni;", MMA), []),  # nothing follows a return
        ((WAIT, "\t@ %p1 " + LD.strip()), ["after"]),  # a guard apart from its predicate
    ],
    ids=[
        "fenced-handoff",
        "wait-then-ld",
        "ld-then-arrive",
        "waited-ld-then-arrive",
        "mma-commit",
        "ld-commit-arrive",
        "wait-fence-mma",
        "wait-mma",
        "warps-signal",
        "ld-then-barrier-sync",
        "barrier-sync-then-ld",
        "barrier-arrive-then-ld",
        "ld-then-release-store",
        "barrier-then-dealloc",
        "guarded-before-fence",
        "guarded-after-fence",
        "guarded-commit",
        "guarded-ld-fenced",
        "unknown-tcgen05",
        "unknown-tcgen05-commit",
        "uniform-return",
        "spaced-guard",
    ],
)
def test_checker_rules(lines, rules):
    assert _rules(*lines) == rules


def test_checker_follows_branches_and_loops():
    """A fence on one arm of a branch leaves the other path unfenced; a loop's back edge carries
    the state of its last iteration into the first."""
    branch = ["\t@%p1 bra $L__BB0_1;", AFTER, "$L__BB0_1:", LD]
    assert _rules(WAIT, *branch) == ["after"]
    assert _rules(WAIT, AFTER, *branch) == []
    loop = ["$L__BB0_2:", LD, ARRIVE, "\t@%p1 bra $L__BB0_2;"]
    assert _rules(BEFORE, *loop) == ["before"]
    loop = ["$L__BB0_2:", WAIT, AFTER, LD, BEFORE, ARRIVE, "\t@%p1 bra $L__BB0_2;"]
    assert _rules(*loop) == []


def test_checker_drain_at_the_teardown_barrier():
    teardown = f"\tbarrier.sync {TMEM_TEARDOWN_BARRIER_ID}, 128;"
    st = "\ttcgen05.st.sync.aligned.32x32b.x1.b32 [%r5], {%r3};"
    assert _rules(LD, BEFORE, teardown, teardown_barrier=2) == ["drain"]
    assert _rules(st, BEFORE, teardown, teardown_barrier=2) == ["drain"]
    waits = ("\ttcgen05.wait::ld.sync.aligned;", "\ttcgen05.wait::st.sync.aligned;")
    assert _rules(LD, st, *waits, BEFORE, teardown, teardown_barrier=2) == []
    assert _rules(LD, BEFORE, teardown) == []  # no teardown barrier named: not checked
    guarded = "\t@%p1 tcgen05.wait::ld.sync.aligned;"  # may not run: the load may be in flight
    assert _rules(LD, guarded, BEFORE, teardown, teardown_barrier=2) == ["drain"]


_COPY = "tcgen05.cp.cta_group::1.32x128b.warpx4 [%r7], %rd1;"
_TEARDOWN = "barrier.sync 2, 64;"
_FULL_WAIT = WAIT.replace("%r2, 10000000", "0, 10000000")


@pytest.mark.parametrize(
    "copy_group,commit_group,wait,expected",
    [
        (2, 2, WAIT, []),
        (2, 1, WAIT, ["copy-drain"]),
        (1, 2, WAIT, ["copy-drain"]),
        (2, 2, "", ["copy-drain"]),
    ],
    ids=["matched-pair", "pair-copy-single-commit", "single-copy-pair-commit", "missing-wait"],
)
def test_tmem_copy_needs_same_cta_group_commit_and_wait(copy_group, commit_group, wait, expected):
    copy = f"tcgen05.cp.cta_group::{copy_group}.128x256b [%r7], %rd1;"
    commit = COMMIT.replace("cta_group::1", f"cta_group::{commit_group}")
    assert _rules(copy, commit, wait, BEFORE, _TEARDOWN, teardown_barrier=2) == expected


def test_unchecked_copy_drain_only_waives_its_own_origin():
    mark = ".loc 1 7 1"
    other = _COPY.replace("%r7", "%r8")

    def check(body):
        ptx = f'.file 1 "{UNCHECKED_COPY_DRAIN_FILE}"\n.file 2 "kernel.py"\n' + _entry(body)
        return check_tcgen05_sync(ptx, teardown_barrier=2)

    # Two orphaned copies can share a sink. Waiving its first origin must expose the other.
    for loc in (
        ".loc/* comment */2 42 1 pmevent 0;",
        ".loc 0x2 052 1, function_name .debug_str+16, inlined_at 1 7 1",
    ):
        (finding,) = check(f"{mark} {_COPY}\n{loc} {other}\n{BEFORE}{_TEARDOWN}")
        assert (finding.rule, finding.origin_text, finding.origin_source) == (
            "copy-drain",
            other.rstrip(";"),
            "kernel.py:42",
        )
    # A repeated or inherited .loc is ambiguous, even with another integer spelling.
    # The first copy shares its .loc's physical line; neither copy may disappear.
    for second_loc in (mark, ".loc 1 07 1", ""):
        (finding,) = check(f"{mark} {_COPY}\n{second_loc}\n{other}\n{BEFORE}{_TEARDOWN}")
        assert (finding.rule, finding.origin_text) == ("copy-drain", _COPY.rstrip(";"))
    for tail in (", unknown 1", " is_stmt 0"):
        with pytest.raises(ValueError, match=r"\.loc"):
            check(f"{mark}{tail}\n{_COPY}\n{BEFORE}{_TEARDOWN}")
    # A commented-out .file directive must not turn an ordinary source line into an opt-out.
    bogus_file = f'/*\n.file 2 "{UNCHECKED_COPY_DRAIN_FILE}"\n*/'
    assert [f.rule for f in check(f"{bogus_file}\n.loc 2 7 1\n{_COPY}\n{BEFORE}{_TEARDOWN}")] == ["copy-drain"]
    assert [f.rule for f in check(f"{WAIT}\n{mark}\n{_COPY}\n{BEFORE}{_TEARDOWN}")] == ["after"]


def test_checker_tmem_copy_needs_a_completion_witness_on_the_empty_path():
    # Warp 0 copies; only a nonempty iteration publishes to the barrier warp 1 waits on.
    def kernel(guard: str, reader: str = _FULL_WAIT):
        return f""".entry k() .reqntid 64, 1, 1 {{
            mov.u32 %r0, %tid.x; setp.ge.u32 %p0, %r0, 32; @%p0 bra READER;
            {guard}
            {_COPY}
        AFTER_COPY:
            {COMMIT.replace("%r1", "%r2")}
            @%p1 bra DONE;
            {MMA}
            {COMMIT}
        DONE:
            {BEFORE} {_TEARDOWN} ret;
        READER:
            {reader}
            {AFTER} {LD} tcgen05.wait::ld.sync.aligned; {BEFORE} {_TEARDOWN} ret;
        }}"""

    def orphan_copies(ptx):
        return [f for f in check_tcgen05_sync(ptx, teardown_barrier=2) if f.rule == "copy-drain"]

    # Both paths issue a commit. Only the second commit has a possible observer; the
    # release of the copy's source buffer need not have a waiter before TMEM is freed.
    (finding,) = orphan_copies(kernel(""))
    assert finding.origin_text == _COPY.rstrip(";")
    assert finding.text == _TEARDOWN.rstrip(";")
    guard = "@%p1 bra AFTER_COPY;"
    assert not orphan_copies(kernel(guard))
    # A peer merely probing, waiting on another barrier, or waiting *after* its rendezvous
    # cannot be the completion witness. An MMA on the issuer is not sufficient by itself.
    for not_a_handoff in (
        "mbarrier.try_wait.parity.shared.b64 P1, [%r1], %r2;",
        _FULL_WAIT.replace("[%r1]", "[%r8]"),
        f"{_TEARDOWN}\n{_FULL_WAIT}",
        f"@%p3 bra NO_WAIT;\n{_FULL_WAIT}\nret;\nNO_WAIT:",
        # The producer's acquire of an initially EMPTY stage is not a tail. Even if its
        # parity toggles, it may finish the last item without waiting for the final release.
        (f"mov.u32 %r2, 1;\nLOOP:\n{WAIT}\nmbarrier.arrive.shared.b64 _, [%r8];\nxor.b32 %r2, %r2, 1; @%p8 bra LOOP;"),
        _FULL_WAIT.replace("0, 10000000", "1, 10000000"),
    ):
        assert orphan_copies(kernel(guard, not_a_handoff))


@pytest.mark.parametrize(
    ("handoff", "unwitnessed"),
    [
        (COMMIT + WAIT, False),
        # PTX 9.4: sync_restrict reports only MMA operand A reads, not the preceding copy.
        (COMMIT.replace(".shared::cluster", ".sync_restrict::shared::read::mma::a") + WAIT, True),
        (COMMIT, True),
        (WAIT, True),  # Even a blocking wait needs a commit for this copy.
        (MMA + COMMIT, True),  # Issuing an MMA is not observing completion.
        (COMMIT + "tcgen05.wait::st.sync.aligned;", True),
        (COMMIT + WAIT.replace("[%r1]", "[%r8]"), True),
        (COMMIT + "mbarrier.try_wait.parity.shared.b64 P1, [%r1], %r2;", True),
        (COMMIT + "mov.u32 %r1, %r8;" + WAIT, True),  # Same spelling, new address.
        ("@%p3 " + COMMIT.strip() + WAIT, True),  # Guarded commit can be skipped.
    ],
)
def test_tmem_copy_completion_by_the_issuer(handoff, unwitnessed):
    assert ("copy-drain" in _rules(_COPY, handoff, BEFORE, _TEARDOWN, teardown_barrier=2)) == unwitnessed


@pytest.mark.parametrize(
    "copy_guard,unwitnessed",
    [("", True), ("@%p0", False), ("@!%p0", True)],
    ids=["all-issuers", "elected-issuer", "non-elected-issuers"],
)
def test_elected_commit_only_tracks_its_own_threads_copies(copy_guard, unwitnessed):
    # Each warp elects the same leader at both instructions, not necessarily lane zero.
    # A wait on that leader's commit cannot complete a copy issued by any other lane.
    findings = _rules(
        "elect.sync _|%p0, 0xffffffff;",
        f"{copy_guard} {_COPY}",
        "elect.sync _|%p1, -1;",
        "not.pred %p2, %p1;",
        "@%p2 bra SKIP;",
        COMMIT,
        "SKIP:",
        WAIT,
        BEFORE,
        _TEARDOWN,
        teardown_barrier=2,
    )
    assert ("copy-drain" in findings) == unwitnessed


@pytest.mark.parametrize(
    "dispatch",
    [
        "@%p1 bra DONE; @!%p0 bra WAITER;",  # Lane 0 either issues or waits, never both.
        "@!%p0 bra DONE; @%p1 bra WAITER;",  # No two lanes can both be this warp's leader.
    ],
)
def test_alternative_election_cannot_be_a_peer_wait(dispatch):
    ptx = f""".entry k() .reqntid 32, 1, 1 {{
        elect.sync _|%p0, -1;
        mov.u32 %r0, %tid.x; setp.ne.u32 %p1, %r0, 0;
        {dispatch}
        {_COPY} {COMMIT} bra DONE;
    WAITER:
        {_FULL_WAIT} {AFTER}
    DONE:
        {BEFORE} barrier.sync 2, 32; ret;
    }}"""
    assert "copy-drain" in [f.rule for f in check_tcgen05_sync(ptx, teardown_barrier=2)]


def test_copy_guard_redefinition_does_not_imply_a_completion_wait():
    assert "copy-drain" in _rules(
        "@%p1 bra SKIP;",
        _COPY,
        "SKIP:",
        "setp.ne.s32 %p1, %r0, 0;",
        "@%p1 bra DONE;",
        COMMIT,
        WAIT,
        "DONE:",
        BEFORE,
        _TEARDOWN,
        teardown_barrier=2,
    )


def test_copy_that_skips_the_teardown_rendezvous():
    # The CTA's allocator still runs its teardown, even if the issuer never joins it.
    body = f"mov.u32 %r0, %tid.x; setp.lt.u32 %p0, %r0, 32; @%p0 bra ALLOC;\n{_COPY} ret;\nALLOC:\n{_TEARDOWN} ret;"
    findings = check_tcgen05_sync(f".entry k() .reqntid 64, 1, 1 {{{body}}}", teardown_barrier=2)
    assert [(f.rule, f.text) for f in findings] == [("copy-drain", "ret")]


def test_checker_rejects_calls():
    """Without call summaries a callee's synchronization is invisible: fail, never pass. A
    failed device assert does not return."""
    with pytest.raises(ValueError, match="calls are not supported"):
        _rules(WAIT, "\tcall.uni (%r1), callee, (%r2);", LD)
    with pytest.raises(ValueError, match="calls are not supported"):
        _rules("\tcall.uni;")
    assert _rules(WAIT, "\tcall.uni __assertfail, (%r2);", LD) == []
    assert _rules(WAIT, "\t@%p1 call.uni __assertfail, (%r2);", LD) == ["after"]


def test_conditional_setter_preserves_pending_checks():
    assert _rules(WAIT, "\tcall.uni cudaGraphSetConditional, (%rd1, %r2);", LD) == ["after"]
    with pytest.raises(ValueError, match="calls are not supported"):
        _rules("\tcall.uni cudaGraphSetConditionalOther, (%rd1, %r2);")


def test_checker_names_source_lines():
    """``.loc`` directives (``CUTE_DSL_LINEINFO=1``) name each finding's source lines."""
    body = f"{WAIT}\n\t.loc\t1 42 3\n$L__BB0_3:\n\t.loc\t1 43 3\n{LD}"
    ptx = '\t.file\t1 "/src/kernel.py"\n' + _entry(body)
    (finding,) = check_tcgen05_sync(ptx)
    assert (finding.rule, finding.source) == ("after", "kernel.py:43")


def test_checker_scopes_inline_labels():
    """Inlined spin waits reuse their label names in sibling brace scopes."""
    assert _rules(WAIT, AFTER, LD, BEFORE, WAIT, LD) == ["after"]


@pytest.mark.parametrize(
    "ptx",
    [
        ".visible .entry k(\n\t.param .u64 p\n)\n{\n\tbar.sync 3, 128;\n{LD}\n\tret;\n}\n",
        ".visible .entry k(.param .u64 p) { bar.sync 3, 128;\n{LD}\n\tret; }\n",
        (".visible .entry k\n(\n\t.param .u64 p\n)\n.maxntid 128, 1, 1\n{\n\tbar.sync 3, 128;\n{LD}\n\tret;\n}"),
        (
            '.file 1 "a{b}.py" // }\n.global .b32 g[2] = {0, 1};\n'
            ".visible .entry k(.param .u64 p) {bar.sync 3, 128; {LD} ret;}"
        ),
    ],
    ids=["multi-line", "body-on-brace-lines", "paren-on-next-line", "one-line-after-braces"],
)
def test_checker_reads_kernels_in_any_layout(ptx):
    """Kernel bodies are found wherever lines break, past braces in strings, comments and
    initializers: the same unfenced bar.sync -> tcgen05.ld gives the same finding."""
    found = check_tcgen05_sync(ptx.replace("{LD}", LD))
    assert [(f.kernel, f.rule, f.text, f.origin_text) for f in found] == [
        ("k", "after", LD.strip().rstrip(";"), "bar.sync 3, 128")
    ]


@pytest.mark.parametrize(
    "ptx, match",
    [
        (".version 8.6\n.target sm_100a\n", "no .entry with a body"),
        (".extern .func f(.param .b32 a);\n", "no .entry with a body"),
        (".visible .entry (.param .u64 p)\n{\n\tret;\n}\n", "unparsed function header"),
        (".visible .entry k()\n{\n\tret;\n", "unclosed brace"),
    ],
    ids=["empty", "declaration-only", "unnamed", "unclosed"],
)
def test_checker_rejects_modules_it_cannot_read(ptx, match):
    with pytest.raises(ValueError, match=match):
        check_tcgen05_sync(ptx)


# ---- TMEM completion before a signal, on hand-written PTX ----------------------------------

ST = "\ttcgen05.st.sync.aligned.32x32b.x2.b32 [%r5], {%r3, %r4};"
LD_RED = "\ttcgen05.ld.red.sync.aligned.32x32b.x2.max.f32 {%r3, %r4}, %r6, [%r5];"
WAIT_LD = "\ttcgen05.wait::ld.sync.aligned;"
WAIT_ST = "\ttcgen05.wait::st.sync.aligned;"
# An arrive inside unchecked("tmem-drain"), as the compile emits it.
TAGGED = f"\t{{\n\t.reg .b64 {TMEM_DRAIN_TAG}1;\n\tmbarrier.arrive.shared.b64 {TMEM_DRAIN_TAG}1, [%r1];\n\t}}"


def _handoffs(*lines: str, block: str = "") -> list[tuple[str, str]]:
    ptx = _entry("\n".join(lines)).replace(")\n{", f")\n{block}\n{{", 1)
    return [(f.rule, f.origin_text.split(".")[1]) for f in check_tmem_handoffs(ptx)]


@pytest.mark.parametrize(
    "lines, found",
    [
        ((LD, ARRIVE), [("tmem-drain", "ld")]),
        ((LD, WAIT_LD, ARRIVE), []),
        ((LD, WAIT_ST, ARRIVE), [("tmem-drain", "ld")]),
        ((LD, "\t@%p1 " + WAIT_LD.strip(), ARRIVE), [("tmem-drain", "ld")]),  # may be skipped
        ((LD, "\ttcgen05.wait::ld.future;", ARRIVE), [("tmem-drain", "ld")]),  # an unknown wait completes nothing
        ((ST, ARRIVE), [("tmem-drain", "st")]),
        ((ST, WAIT_ST, ARRIVE), []),
        ((ST, "\tmbarrier.arrive_drop.shared.b64 %rd1, [%r1];"), [("tmem-drain", "st")]),
        ((LD, ST, WAIT_ST, ARRIVE), []),  # assumed: a later store's wait also completes the load
        ((LD, ST, WAIT_LD, ARRIVE), [("tmem-drain", "st")]),
        ((LD_RED, ST, WAIT_ST, ARRIVE), [("tmem-drain", "ld")]),  # the ISA pairs no ld.red with a store
        ((ST, LD, WAIT_LD, ARRIVE), [("tmem-drain", "st")]),
        ((LD, TAGGED), []),
        ((LD, TAGGED, ARRIVE), [("tmem-drain", "ld")]),  # a waiver covers its own arrive
        ((LD, WAIT_LD, TAGGED), [("tmem-waiver", "arrive")]),  # nothing left to waive
        ((TAGGED,), [("tmem-waiver", "arrive")]),
        ((TAGGED, LD, TAGGED), []),  # two copies of one waived arrive, as after unrolling
        ((TAGGED, LD, TAGGED.replace("drain_1", "drain_2")), [("tmem-waiver", "arrive")]),  # two waivers
    ],
)
def test_tmem_handoffs(lines, found):
    assert _handoffs(*lines) == found


@pytest.mark.parametrize(
    "lines",
    [
        (ST, "\tL1: L2: " + ARRIVE.strip()),
        (ST, "\tSCOPE: {" + ARRIVE + " }"),
        (ST, "\tscope : {" + ARRIVE + " }"),
        (ST, "\t{ END: }" + ARRIVE),
        (ST, "\t%L1: " + ARRIVE.strip()),
        ("\tL1: L2: " + ST.strip(), ARRIVE),
        (ST, "\tMbarrier.arrive.shared.b64 _, [%r1];"),
        (ST, "\tmov.b32 %r1, {%r2;" + ARRIVE + " }"),
        (ST, '\t.pragma "nounroll" ' + ARRIVE.strip()),
        (ST, "\t.maxnreg 32;", ARRIVE),
        (ST, "\t.reg %t;", ARRIVE),
        (ST, "\tmov.pred %p01, 0;", ARRIVE),  # ptxas reads %p01 as %p1
        ("\ttcgen05.st.future.sync.aligned.32x32b.x1.b32 [%r5], {%r3};", ARRIVE),
        ("\ttcgen05.ld.sync.aligned.32x32b.x3.b32 {%r3}, [%r5];", ARRIVE),
        (ST, "\tcall helper;", ARRIVE),
        (ST, "\tbrx.idx %r1, TARGETS;", ARRIVE),
    ],
)
def test_tmem_handoffs_raise_on_ptx_they_cannot_read(lines):
    """PTX the reader cannot decide raises; it never hides the store or the arrive after it."""
    with pytest.raises(ValueError):
        _handoffs(*lines)


@pytest.mark.parametrize("before", ['.pragma "nounroll";', ".reqntid 32;"])
def test_tmem_handoffs_raise_on_a_kernel_split_from_its_header(before):
    """The body after such a directive is not skipped as a module-level statement."""
    ptx = f".entry k() {before}\n{{ {ST} {ARRIVE} ret; }}\n.entry other() {{ ret; }}\n"
    with pytest.raises(ValueError, match="header"):
        check_tmem_handoffs(ptx)


@pytest.mark.parametrize(
    "setup, guard, runs",
    [
        ("mov.u32 %r8, %tid.x; setp.lt.u32 %p1, %r8, 32;", "@!%p1", False),
        ("mov.pred %p1, 2;", "@%p1", True),  # a nonzero predicate constant is true
        ("mov.s16 %r8, -1; setp.lt.s32 %p1, %r8, 0;", "@%p1", True),  # sign-extended into the register
        ("mov.u32 %r8, 0; { .reg .b32 %r8; mov.u32 %r8, 1; } setp.ne.u32 %p1, %r8, 0;", "@!%p1", True),
        ("mov.u32 %r8, 1; { .reg .b32 %r<9>; mov.u32 %r8, 0; } setp.ne.u32 %p1, %r8, 0;", "@%p1", True),
        (".reg .b32 %laneid; mov.u32 %laneid, 99; setp.lt.u32 %p1, %laneid, 32;", "@!%p1", True),
        ("{ .reg .v4 .b32 %tid; mov.u32 %r8, %tid.x; } setp.lt.u32 %p1, %r8, 32;", "@!%p1", True),
        (".reg .v4 .b32 %ntid; mov.u32 %r8, %ntid.x; setp.ne.u32 %p1, %r8, 32;", "@%p1", True),
        ("setp.lt.u32 %p1, %r9, 32;", "@%p1", True),  # not decided by the thread ID: both ways
    ],
)
def test_tmem_handoff_guard_drops_an_arrive_only_when_it_never_runs(setup, guard, runs):
    found = _handoffs(ST, setup, f"{guard} {ARRIVE.strip()}", block=".reqntid 32, 1, 1")
    assert found == ([("tmem-drain", "st")] if runs else [])


def test_tmem_handoffs_read_the_whole_block():
    """Threads are told apart only in a one-dimensional block, wherever its lines break."""
    body = ("mov.u32 %r8, %tid.x; setp.lt.u32 %p1, %r8, 32;", "@%p1 " + ST.strip(), "@!%p1 " + ARRIVE.strip())
    assert _handoffs(*body, block=".reqntid 64\n, 1") == []
    assert _handoffs(*body, block=".reqntid 64\n, 2") == [("tmem-drain", "st")]


# ---- a TMEM handoff over every kind of managed synchronization ---------------------------

EPOCHS = 6
THREADS = 128


@cute.jit
def _st(taddr, value):
    inline_ptx("tcgen05.st.sync.aligned.32x32b.x1.b32 [$0], {$1};", read_only_args=[Int32(taddr), value])


@cute.jit
def _ld(taddr):
    return inline_ptx(
        "tcgen05.ld.sync.aligned.32x32b.x1.b32 {$0}, [$1];",
        write_only_types=[Int32],
        read_only_args=[Int32(taddr)],
    )


@cute.jit
def _addr(tmem, name, me):
    """This warp's lane quadrant of TMEM region ``name``, column 0."""
    return tmem.ptr(name).toint() + ((me.warp % 4) * 32 << 16)


class SyncToy(WarpSpecialized):
    """``a`` stores ``1000 * e + tid`` into TMEM and hands it to ``b`` over ``fwd`` (an mbarrier
    ring, ``b`` probing it first); ``b`` loads it, stores it plus 7 and hands it back over
    ``back`` (a named-barrier ring); ``a`` loads that. After the loop each stores a value,
    meets the other at a ``NamedBarrier`` and loads the other's. Only the layer orders these
    TMEM accesses across threads."""

    def __init__(self, skip: str | None = None, *, fwd_release="tmem_load", waive: bool = False):
        self.skip = skip  # b's fwd consume skips this fence (a needed one)
        self.waive = waive  # b's fwd consume is inside unchecked("tmem-drain")
        self.fwd = Ring(2, Threads, Warps, commit_fence="tmem_store", release_fence=fwd_release)
        self.back = Ring(1, Threads, Threads, sync="named", commit_fence="tmem_store", release_fence="tmem_load")
        self.done = NamedBarrier(threads=2 * THREADS)
        self.tmem_plan = TmemPlan().region("x", 32, slots=2).region("y", 32).region("z", 32)

    @role(warps=range(4))
    @cute.jit
    def a(self, ctx, *, fwd: Producer, back: Consumer, tmem: Tmem, me: Local):
        for e in cutlass.range(EPOCHS, unroll=1):
            with fwd.produce() as h:
                _st(_addr(tmem, "x", me) + h.index * 32, e * 1000 + me.tid)
            with back.consume():
                ctx.out[e, me.tid] = _ld(_addr(tmem, "y", me))
        _st(_addr(tmem, "z", me), Int32(-1) - me.tid)
        cute.arch.fence_view_async_tmem_store()
        self.done.sync()
        ctx.out[EPOCHS, me.tid] = _ld(_addr(tmem, "z", me) + 1)
        cute.arch.fence_view_async_tmem_load()
        return fwd, back

    @role(warps=range(4, 8))
    @cute.jit
    def b(self, ctx, *, fwd: Consumer, back: Producer, tmem: Tmem, me: Local):
        for _ in cutlass.range(EPOCHS, unroll=1):
            token = fwd.try_wait()
            skip = self.skip
            reason = None if skip is None else f"test: the {skip} fence is needed"
            waiver = unchecked("tmem-drain", reason="test: a waiver") if self.waive else nullcontext()
            with waiver, fwd.consume(token=token, skip_fence=skip, reason=reason) as h:
                value = _ld(_addr(tmem, "x", me) + h.index * 32)
            with back.produce():
                _st(_addr(tmem, "y", me), value + 7)
        _st(_addr(tmem, "z", me) + 1, Int32(-2) - me.tid)
        cute.arch.fence_view_async_tmem_store()
        self.done.sync()
        ctx.out[EPOCHS + 1, me.tid] = _ld(_addr(tmem, "z", me))
        cute.arch.fence_view_async_tmem_load()
        return fwd, back

    @cute.kernel
    def kernel(self, out):
        self.begin_roles()
        self.run_roles(SimpleNamespace(out=out))

    @cute.jit
    def __call__(self, out: cute.Tensor, stream: cuda.CUstream):
        self.kernel.set_name_prefix("warpdrive_sync_toy")
        self.kernel(out).launch(grid=(1, 1, 1), block=(self.num_threads, 1, 1), stream=stream)


@jit_cache
def compile_toy(op):
    out = make_fake_compact_tensor(Int32, (EPOCHS + 2, THREADS), assumed_align=4)
    return compile_tvm_ffi(op, out, name="sync_toy")


def _ptx_findings(build, op, tmp_path, *, count_only_offsets=()):
    """Checker findings in the PTX of an uncached compile of ``op``."""
    text = compile_ptx(tmp_path, build, op)
    return text, check_all(text, teardown_barrier=TMEM_TEARDOWN_BARRIER_ID, count_only_offsets=count_only_offsets)


def test_describe_checks_supplied_code_only():
    op = SyncToy()
    plain = op.describe()
    text = op.describe(ptx=_entry(LD + ARRIVE), sass="/*0200*/ @P0 BRA.U.ANY .L_loop;")
    assert "mbarrier arrive before this thread's tcgen05.ld/st completed" in text
    assert "Performance warnings" in text and "BRA.U.ANY occurrences: 1" in text
    clean = op.describe(sass="/*0100*/ R2UR.BROADCAST UR4, R5;")
    assert "Performance warnings" not in clean and "BRA.U.ANY occurrences: 0" in clean
    assert op.describe() == plain
    with pytest.raises(ValueError, match="text"):
        op.describe(format="html", sass="BRA.U.ANY .L_loop;")


def test_toy_hands_tmem_back_and_forth(requires_blackwell):
    fn = compile_toy(SyncToy())
    out = torch.zeros(EPOCHS + 2, THREADS, dtype=torch.int32, device="cuda")
    fn(out)
    tid = torch.arange(THREADS, dtype=torch.int32)
    expected = torch.stack([1000 * e + tid + 7 for e in range(EPOCHS)] + [-2 - tid, -1 - tid])
    assert torch.equal(out.cpu(), expected)


def test_toy_ptx_is_fenced(requires_blackwell, tmp_path):
    """Every path of the toy's PTX is fenced, and the fences are the layer's: the toy itself
    emits none."""
    text, found = _ptx_findings(compile_toy, SyncToy(), tmp_path)
    assert not found, "\n".join(f.describe() for f in found)
    assert text.count("tcgen05.fence::after_thread_sync") >= 6
    assert text.count("tcgen05.fence::before_thread_sync") >= 6


def test_tmem_drain_waiver(requires_blackwell, tmp_path):
    """Without the release's wait::ld the check reports b's arrive. A waiver tags it, once per
    unrolled copy, and ``describe()`` names the site; a waiver around the fenced release is
    reported instead, so it cannot outlive the reason for it."""
    _, found = _ptx_findings(compile_toy, SyncToy(fwd_release=()), tmp_path / "dropped")
    assert {f.rule for f in found} == {"tmem-drain"}, [f.describe() for f in found]
    op = SyncToy(fwd_release=(), waive=True)
    text, found = _ptx_findings(compile_toy, op, tmp_path / "waived")
    assert TMEM_DRAIN_TAG in text and not found, [f.describe() for f in found]
    assert re.search(r"unchecked tmem-drain @ test_warpdrive_thread_sync\.py:\d+", op.describe()), op.describe()
    _, found = _ptx_findings(compile_toy, SyncToy(waive=True), tmp_path / "stale")
    assert {f.rule for f in found} == {"tmem-waiver"}, [f.describe() for f in found]


class UnrolledWaiverToy(SyncToy):
    """Four copies of one waived arrive, unrolled: only the first precedes every uncompleted load."""

    def __init__(self):
        super().__init__()
        self.kick = Ring(2, Threads, Threads)

    @role(warps=range(8, 12))
    @cute.jit
    def c(self, ctx, *, kick: Producer, tmem: Tmem, me: Local):
        for e in cutlass.range(4, unroll_full=True):
            with unchecked("tmem-drain", reason="test: kick hands over no TMEM"), kick.produce():
                pass
            ctx.out[e, me.tid] = _ld(_addr(tmem, "w", me))
        cute.arch.fence_view_async_tmem_load()
        return kick

    @role(warps=range(12, 16))
    @cute.jit
    def d(self, ctx, *, kick: Consumer):
        for _ in cutlass.range(4, unroll=1):
            with kick.consume():
                pass
        return kick


def test_tmem_drain_waiver_covers_every_copy_of_its_arrive(requires_blackwell, tmp_path):
    """A waiver is unused only if no copy the compiler made of its arrive needs it."""
    op = UnrolledWaiverToy()
    op.tmem_plan.region("w", 32)
    text, found = _ptx_findings(compile_toy, op, tmp_path)
    assert len(re.findall(rf"mbarrier\.arrive\S* {TMEM_DRAIN_TAG}", text)) == 4
    assert not found, [f.describe() for f in found]


def test_tmem_drain_waiver_without_an_arrive(requires_blackwell, tmp_path):
    """A block that holds no arrive tags nothing, and ``describe()`` calls it stale. Blocks do not nest."""

    class NoArrive(SyncToy):
        @cute.kernel
        def kernel(self, out):
            self.begin_roles()
            with unchecked("tmem-drain", reason="test: no arrive here"):
                cute.arch.fence_view_async_shared()
                with pytest.raises(ProtocolError, match="cannot be nested"):
                    unchecked("tmem-drain", reason="test: nested").__enter__()
            self.run_roles(SimpleNamespace(out=out))

    op = NoArrive()
    text = compile_ptx(tmp_path, compile_toy, op)
    assert TMEM_DRAIN_TAG not in text
    assert re.search(r"unchecked tmem-drain @ .*-> nothing \(stale opt-out\?\)", op.describe()), op.describe()


def test_skips_name_a_fence_the_call_emits_and_a_reason():
    with pytest.raises(ValueError, match="one of"):
        fence_skip("all", "r", "kv.wait")
    with pytest.raises(ValueError, match="one of"):
        fence_skip("after", "r", "kv.release", ("before",))
    with pytest.raises(ValueError, match="non-empty reason"):
        fence_skip("after", " ", "kv.wait")
    with pytest.raises(ValueError, match="one of"):
        teardown_skip("ld", "r")
    assert fence_skip(None, "a reason alone skips nothing", "kv.wait") is None


@pytest.mark.parametrize("skip", ["after", "before"])
def test_skip_on_a_needed_fence_is_caught(requires_blackwell, tmp_path, skip):
    """``b`` loads TMEM right after its fwd wait and releases fwd right after that load
    completes, so both fences of that handle are needed: skipping either leaves a PTX path the
    checker reports, and ``describe()`` names the skip, its reason and what it dropped."""
    op = SyncToy(skip)
    _, found = _ptx_findings(compile_toy, op, tmp_path)
    rule = "after_thread_sync" if skip == "after" else "before_thread_sync"
    assert found and all(rule in f.describe() for f in found), [f.describe() for f in found]
    text = op.describe()
    assert re.search(rf"skip {skip} @ test_warpdrive_thread_sync\.py:\d+ \(fwd\.wait\)", text)
    assert f"b: skipped {skip}\n    'test: the {skip} fence is needed'" in text


def test_tcgen05_roles_alone_take_the_fences(requires_blackwell, tmp_path):
    """A role that issues no tcgen05 operation (the GEMM's TMA producer) waits and signals
    without the fences; the MMA and epilogue roles fence theirs."""
    from attn_gym.warpdrive.examples.gemm import Gemm, compile_gemm

    op = Gemm()
    _, found = _ptx_findings(compile_gemm, op, tmp_path)
    assert not found, "\n".join(f.describe() for f in found)
    assert [op._issues_tcgen05(r) for r in op._ws_roles] == [r.role in ("mma", "epilogue") for r in op._ws_roles]


def test_teardown_completes_tmem_accesses(requires_blackwell, tmp_path):
    """The GEMM epilogue completes its tcgen05.ld before its release and again at the teardown,
    then meets the MMA warp; the allocator warp
    fences again before tcgen05.dealloc. Nothing issues a TMEM store, and the MMA warp no load,
    so the roles skip those teardown waits (``skip_teardown_drain``)."""
    from attn_gym.warpdrive.examples.gemm import Gemm, compile_gemm

    op = Gemm()
    text, found = _ptx_findings(compile_gemm, op, tmp_path)
    assert not found, "\n".join(f.describe() for f in found)
    teardown = rf"barrier\.sync\s+{TMEM_TEARDOWN_BARRIER_ID},"
    assert len(re.findall(teardown, text)) == sum(r.uses_tmem for r in op._ws_roles) == 2
    wait = r"tcgen05\.wait::ld[^;]*;\s*(?:tcgen05\.fence::before_thread_sync;\s*)?"
    assert len(re.findall(wait + teardown, text)) == 1
    assert text.count("tcgen05.wait::ld") == 2  # the release's and the teardown's
    assert "tcgen05.wait::st" not in text
    assert re.search(r"tcgen05\.fence::after_thread_sync;[^;]*;\s*tcgen05\.dealloc", text)


@pytest.mark.parametrize("pair", [False, True], ids=["cta", "pair"])
def test_persistent_gemm_ptx_is_fenced(requires_blackwell, tmp_path, pair):
    """Warps signals, an Umma-signalled accumulator ring, the work ring and, in a pair, the
    allocator warps' dealloc handshake."""
    from attn_gym.warpdrive.examples.persistent_gemm import (
        PersistentGemm,
        compile_persistent_gemm,
    )

    op = PersistentGemm(cluster=CtaPair() if pair else None)
    _, found = _ptx_findings(compile_persistent_gemm, op, tmp_path)
    assert not found, "\n".join(f.describe() for f in found)


@pytest.mark.parametrize("dropped", [False, True], ids=["fenced", "no-wait-ld"])
@pytest.mark.parametrize("kernel", ["gemm", "grouped", "persistent", "persistent_late"])
def test_gemm_epilogue_completes_its_loads_before_releasing_the_accumulator(
    requires_blackwell, tmp_path, kernel, dropped
):
    """The MMA role may overwrite a released accumulator stage for the next tile, so the epilogue's
    release follows ``tcgen05.wait::ld`` (ISA 9.7.18.6.4.4): its registers holding the loaded
    values do not order the memory (9.7.18.6.4.5), and the teardown's wait comes too late."""
    if kernel == "gemm":
        from attn_gym.warpdrive.examples.gemm import Gemm, compile_gemm

        build, op = compile_gemm, Gemm()
    elif kernel == "grouped":
        from attn_gym.warpdrive.examples.grouped_gemm import GroupedGemm, compile_grouped_gemm

        build, op = compile_grouped_gemm, GroupedGemm()
    else:
        from attn_gym.warpdrive.examples.persistent_gemm import (
            PersistentGemm,
            compile_persistent_gemm,
        )

        build, op = compile_persistent_gemm, PersistentGemm(early_release=kernel == "persistent")
    if dropped:
        op.acc.release_fence = ()  # in place, on the built channel
    _, found = _ptx_findings(build, op, tmp_path)
    assert {f.rule for f in found} == ({"tmem-drain"} if dropped else set()), [f.describe() for f in found]


@pytest.mark.parametrize(
    "config, waivers",
    [
        ({}, 1),
        ({"turnstile": True}, 2),
        ({"tile_n": 64, "split_p": True}, 1),
        ({"schedule": StaticPersistent()}, 1),
        ({"use_ldred_rowmax": True}, 0),
        ({"schedule": ClusterLaunchControl(), "cluster": CtaPair()}, 1),
        ({"schedule": ClusterLaunchControl(), "cluster": CtaPair(), "split_p": True}, 1),
    ],
    ids=["default", "turnstile", "split-p", "persistent", "ldred-rowmax", "pair", "pair-split-p"],
)
def test_fa4_fwd_ptx_is_fenced(requires_blackwell, tmp_path, monkeypatch, config, waivers):
    """Correction completes its O_j loads before the release that lets the next item's PV overwrite
    O_j. Softmax waives its stats commit and MUFU turn, which free no S_j. A tcgen05.ld.red (an SM103
    compile) has no later store to complete it, so that configuration waits instead."""
    pytest.importorskip("flash_attn.cute")
    from cutlass.base_dsl import BaseDSL

    from attn_gym.warpdrive.examples.fa4_fwd import FlashAttentionForward, compile_fa4_fwd

    if "use_ldred_rowmax" in config:
        monkeypatch.setattr(BaseDSL._get_dsl().envar, "arch", "sm_103a")  # compile only
    op = FlashAttentionForward(**config)
    # Softmax's s releases and p_last commits hand TMEM to the leader's MMA role. The SMEM it stored
    # before them is Stats, which only its own CTA reads, after the stats channel's FULL wait.
    # Correction's s releases follow its sO stores, which only its own CTA's epilogue reads.
    tmem_only = {
        op.barrier_offset(name, side) + 8 * stage
        for name, side in (("s", "empty"), ("p_last", "full"))
        for stage in range(getattr(op, name).n)
    }
    text, found = _ptx_findings(compile_fa4_fwd, op, tmp_path, count_only_offsets=tmem_only)
    assert not found, "\n".join(f.describe() for f in found)
    assert ("tcgen05.ld.red" in text) == ("use_ldred_rowmax" in config)
    sites = set(re.findall(r"unchecked tmem-drain @ (fa4_fwd\.py:\d+)", op.describe()))
    assert len(sites) == waivers, op.describe()


@pytest.mark.parametrize("pair", [False, True], ids=["cta", "pair"])
def test_fa4_bwd_ptx_is_fenced(requires_blackwell, tmp_path, pair):
    """Compute signals xchg after its tcgen05.ld of S, whose tail dQ overwrites.
    Only the relays publish dS at cluster scope."""
    pytest.importorskip("flash_attn.cute")
    from attn_gym.warpdrive.examples.fa4_bwd import (
        FlashAttentionBackward,
        FlashAttentionBackward2Cta,
        compile_fa4_bwd,
    )

    op = FlashAttentionBackward2Cta() if pair else FlashAttentionBackward()
    # dp EMPTY publishes TMEM dS to dK, not the sdS stores awaiting their proxy fence.
    text, found = _ptx_findings(compile_fa4_bwd, op, tmp_path, count_only_offsets={op.barrier_offset("dp", "empty")})
    assert not found, "\n".join(f.describe() for f in found)
    if pair:
        assert "mbarrier.arrive.relaxed.cluster.shared::cluster" in text
