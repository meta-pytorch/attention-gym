"""tcgen05 thread-sync fences: the PTX checker, and the fences the layer emits.

PTX orders tcgen05 operations of different threads through a synchronization only with
``tcgen05.fence::before_thread_sync`` before the signal and ``::after_thread_sync`` after the
wait (ISA 9.7.18.6.3). The checker (``ptx_check``) is exercised on hand-written PTX, then run on
the PTX of compiled kernels: the layer fences every managed wait and signal of a role that
issues tcgen05 operations, except where a call skips a fence, and the TMEM teardown.
"""

import inspect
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

from attn_gym.testing.warpdrive import code_without_line_info
from attn_gym.warpdrive import (
    Consumer,
    CtaPair,
    Local,
    NamedBarrier,
    Producer,
    Ring,
    Threads,
    Tmem,
    TmemPlan,
    Warps,
    WarpSpecialized,
    ptx_check,
    role,
    unchecked,
)
from attn_gym.warpdrive._ptx_marks import UNCHECKED_COPY_DRAIN_FILE
from attn_gym.warpdrive.cache import compile_tvm_ffi, jit_cache, make_fake_compact_tensor
from attn_gym.warpdrive.named import TMEM_TEARDOWN_BARRIER_ID
from attn_gym.warpdrive.protocol import ProtocolError, fence_skip, teardown_skip
from attn_gym.warpdrive.ptx_check import (
    TMEM_DRAIN_TAG,
    capture_ptx,
    check_bulk_copies,
    check_tcgen05_sync,
    check_tmem_handoffs,
    read_ptx,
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
        ((WAIT, "\tL1 : L2: { " + LD.strip() + " }"), ["after"]),  # the labels of a scope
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
        "labeled-scope",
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
    # A barrier ID in a register: the teardown when it holds 2, or may (unknown).
    for setup, found in [
        ("mov.u32 %r8, 2;", ["drain"]),
        ("mov.u32 %r8, 3;", []),
        ("ld.shared.u32 %r8, [%r1];", ["drain"]),
    ]:
        assert _rules(st, BEFORE, f"\t{setup}", "\tbarrier.sync %r8, 128;", teardown_barrier=2) == found
    # A reduction names its barrier after its result.
    for barrier, found in [(2, ["drain"]), (3, [])]:
        reduction = f"\tbarrier.red.popc.u32 %r8, {barrier}, 128, %p1;"
        assert _rules(st, BEFORE, reduction, teardown_barrier=2) == found


@pytest.mark.parametrize(
    "barrier",
    [
        "bar.sync 2, 128",
        "barrier.sync.aligned 2, 128",
        "barrier.aligned.sync 2, 128",
        "barrier.cta.aligned.sync 2, 128",
        "barrier.red.aligned.popc.u32 %r8, 2, 128, %p1",
    ],
)
def test_cta_barrier_qualifiers_in_any_order(barrier):
    """ptxas reads a CTA barrier's qualifiers in any order (``barrier.aligned.sync`` is
    ``barrier.sync.aligned``): each spelling is a signal, a wait and the teardown alike."""
    st = "\ttcgen05.st.sync.aligned.32x32b.x1.b32 [%r5], {%r3};"
    assert _rules(st, f"\t{barrier};") == ["before"]
    assert _rules(f"\t{barrier};", LD) == ["after"]
    assert _rules(st, BEFORE, f"\t{barrier};", teardown_barrier=2) == ["drain"]


def test_checker_rejects_a_barrier_without_an_operation():
    with pytest.raises(ValueError, match="unrecognized barrier"):
        _rules("\tbarrier.aligned 2, 128;")


_COPY = "tcgen05.cp.cta_group::1.32x128b.warpx4 [%r7], %rd1;"
_TEARDOWN = "barrier.sync 2, 64;"
_FULL_WAIT = WAIT.replace("%r2, 10000000", "0, 10000000")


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
        with pytest.raises(ValueError, match=r"\.loc|unparsed statement"):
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


# ---- TMEM loads and stores completed before a handoff ----------------------------------

_SRC = '.file 1 "/src/kernel.py"\n.file 2 "/elsewhere/src/kernel.py"\n.file 3 "/src/my_kernel.py"\n'
_LOC = ".loc 1 9 1"  # line info, which names a finding's source
# An arrive inside unchecked("tmem-drain"), as the compile emits it (_ptx_marks).
TAGGED = f"\t{{\n\t.reg .b64 {TMEM_DRAIN_TAG};\n\tmbarrier.arrive.shared.b64 {TMEM_DRAIN_TAG}, [%r1], %r2;\n\t}}"
WAIT_LD = "\ttcgen05.wait::ld.sync.aligned;"
WAIT_ST = "\ttcgen05.wait::st.sync.aligned;"
ST = "\ttcgen05.st.sync.aligned.32x32b.x2.b32 [%r5], {%r3, %r4};"
LD_RED = "\ttcgen05.ld.red.sync.aligned.32x32b.x2.max.f32 {%r3, %r4}, %r6, [%r5];"


def _handoffs(*lines: str) -> list[tuple[str, str]]:
    """Findings in kernel ``k`` of ``lines``."""
    found = check_tmem_handoffs(_SRC + _entry("\n".join((_LOC, *lines))))
    return [(f.rule, f.origin_text.split(".")[1]) for f in found]


@pytest.mark.parametrize(
    "lines, found",
    [
        ((LD, BEFORE, ARRIVE), [("tmem-drain", "ld")]),  # a register dependency orders no memory
        ((LD, WAIT_LD, BEFORE, ARRIVE), []),
        ((ST, BEFORE, ARRIVE), [("tmem-drain", "st")]),
        ((ST, WAIT_ST, BEFORE, ARRIVE), []),
        ((LD, ST, WAIT_ST, BEFORE, ARRIVE), []),  # ld -> st of one thread is pipelined (9.7.18.6.2)
        ((LD, ST, WAIT_LD, BEFORE, ARRIVE), [("tmem-drain", "st")]),
        # st -> ld is credited no completion: wait::ld waits for prior loads (a known false alarm)
        ((ST, LD, WAIT_LD, BEFORE, ARRIVE), [("tmem-drain", "st")]),
        ((ST, LD, WAIT_ST, BEFORE, ARRIVE), [("tmem-drain", "ld")]),
        ((LD, WAIT_ST, BEFORE, ARRIVE), [("tmem-drain", "ld")]),  # wait::st alone completes no load
        ((LD_RED, WAIT_LD, BEFORE, ARRIVE), []),
        ((LD_RED, ST, WAIT_ST, BEFORE, ARRIVE), [("tmem-drain", "ld")]),  # 9.7.18.6.2 pairs no ld.red
        ((ST, LD_RED, WAIT_LD, BEFORE, ARRIVE), [("tmem-drain", "st")]),
        (("\tSCOPE: {" + ST, "\t}", BEFORE, ARRIVE), [("tmem-drain", "st")]),  # a labeled scope
        ((ST, BEFORE, "\tSCOPE: {" + ARRIVE + " }"), [("tmem-drain", "st")]),
        ((ST, BEFORE, "\tSCOPE : {" + ARRIVE + " }"), [("tmem-drain", "st")]),  # labels in any spelling
        ((ST, BEFORE, "\tL1: L2: {" + ARRIVE + " }"), [("tmem-drain", "st")]),
        ((ST, BEFORE, "\tL1: L2: " + ARRIVE.strip()), [("tmem-drain", "st")]),
        (("\tL1: L2: " + ST.strip(), BEFORE, ARRIVE), [("tmem-drain", "st")]),
        (("\t%L1: " + ST.strip(), BEFORE, "\t$L2: " + ARRIVE.strip()), [("tmem-drain", "st")]),
        (("\ttcgen05.st.aligned.sync.32x32b.x1.b32 [%r5], {%r3};", BEFORE, ARRIVE), [("tmem-drain", "st")]),
        ((LD, "\ttcgen05.st.32x32b.sync.aligned.x1.b32 [%r5], {%r3};", WAIT_ST, BEFORE, ARRIVE), []),
        ((LD, "\t@%p1 " + WAIT_LD.strip(), BEFORE, ARRIVE), [("tmem-drain", "ld")]),  # may be skipped
        ((LD, BEFORE, TAGGED), []),
        ((LD, BEFORE, TAGGED, ARRIVE), [("tmem-drain", "ld")]),  # a tag covers its own arrive
        ((ST, BEFORE, TAGGED, TAGGED), []),
        # The tag is the state register of the arrive itself, not a register an arrive reads.
        ((LD, BEFORE, f"\tmbarrier.arrive.shared.b64 %rd1, [%r1], {TMEM_DRAIN_TAG};"), [("tmem-drain", "ld")]),
        ((LD, BEFORE, "\tbar.arrive 3, 128;", "\ttcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%r1];"), []),
        ((LD, BEFORE, "\tmbarrier.arrive.expect_tx.shared::cta.b64 %rd1, [%r1], 64;"), [("tmem-drain", "ld")]),
        ((LD, BEFORE, "\tmbarrier.arrive.release.cluster.shared::cluster.b64 _, [%r1];"), [("tmem-drain", "ld")]),
        ((ST, BEFORE, "\tmbarrier.arrive_drop.shared.b64 %rd1, [%r1];"), [("tmem-drain", "st")]),
    ],
    ids=[
        "ld",
        "ld-wait",
        "st",
        "st-wait",
        "ld-st-wait-st",
        "ld-st-wait-ld",
        "st-ld-wait-ld",
        "st-ld-wait-st",
        "ld-wait-st",
        "ld-red-wait-ld",
        "ld-red-st-wait-st",
        "st-ld-red-wait-ld",
        "st-in-labeled-scope",
        "arrive-in-labeled-scope",
        "spaced-label-scope",
        "two-labels-scope",
        "two-labels-arrive",
        "two-labels-st",
        "percent-and-dollar-labels",
        "st-qualifier-order",
        "st-qualifier-order-pipelined",
        "guarded-wait",
        "tagged",
        "tag-then-arrive",
        "two-tags",
        "tag-as-operand",
        "not-mbarrier-arrives",
        "expect-tx",
        "remote-cluster",
        "arrive-drop",
    ],
)
def test_checker_tmem_handoffs(lines, found):
    assert _handoffs(*lines) == found


_ST1 = "tcgen05.st.sync.aligned.32x32b.x1.b32 [%r5], {%r3};"
_ARRIVE1 = "mbarrier.arrive.shared::cta.b64 %rd1, [%r1];"


@pytest.mark.parametrize(
    "body, arrives",
    [
        (f"{{ {_ST1} END: }} {_ARRIVE1}", 1),  # a label right before a closing brace
        (f"{_ST1} {{ {{ END: }} }} {_ARRIVE1}", 1),
        (f"{{ {_ST1} bra END; END: }} {_ARRIVE1}", 1),
        (f"{_ST1} {{ bra END; {_ARRIVE1}\nEND: }} {_ARRIVE1}", 1),  # the first arrive never runs
        (f"{_ST1} {{ {_ARRIVE1} INNER: }} {_ARRIVE1}", 2),
        (f"{_ST1}\n.loc 1 10 1 %L1: {_ARRIVE1}", 1),  # a label after .loc
        (f"{_ST1}\n.loc 1 10 1 L1 : {_ARRIVE1}", 1),
        (f"{_ST1} .loc 1 10 1\n{_ARRIVE1}", 1),
        (f"tcgen05.st .sync .aligned.32x32b.x1.b32 [%r5], {{%r3}}; {_ARRIVE1}", 1),  # spaced qualifiers
        (f"tcgen05.st/* a comment */.sync.aligned.32x32b.x1.b32 [%r5], {{%r3}}; {_ARRIVE1}", 1),
        (f"tcgen05.st.sync.aligned.32x32b.x1.b32[%r5], {{%r3}};{_ARRIVE1}", 1),  # operands at the opcode
        (f"{_ST1} mbarrier.arrive.shared::cta.b64%rd1, [%r1];", 1),
        (f"{_ST1} mbarrier.arrive.shared::cta.b64 %rd1\n, [%r1];", 1),
    ],
    ids=[
        "label-before-close",
        "label-in-nested-empty-scopes",
        "branch-to-label-before-close",
        "branch-past-arrive-to-label-before-close",
        "arrives-around-label-before-close",
        "percent-label-after-loc",
        "spaced-label-after-loc",
        "loc-after-instruction",
        "spaced-qualifiers",
        "comment-in-opcode",
        "compact-opcode",
        "compact-arrive",
        "operands-across-lines",
    ],
)
def test_checker_reads_every_statement_layout(body, arrives):
    """Spellings ptxas accepts: each arrive after the store is read, whatever the layout."""
    ptx = f'.version 8.8\n.target sm_100a\n.file 1 "k.py"\n.visible .entry k() {{\n.loc 1 9 1\n{body}\nret;\n}}\n'
    found = check_tmem_handoffs(ptx)
    assert [(f.rule, f.origin_text.split(".")[1]) for f in found] == [("tmem-drain", "st")] * arrives


@pytest.mark.parametrize(
    "fragment, match",
    [
        (f"{{ {_ARRIVE1}", "unclosed brace"),
        (f"}} {_ARRIVE1}", "unbalanced closing brace"),
        (f"{_ST1} {_ARRIVE1[:-1]}", "unfinished statement"),
        (f"mov.b32 %r1, }} {_ARRIVE1}", "unfinished statement"),
        (f"mov.b32 %r1, {{%r2; {_ARRIVE1} }}", "unfinished statement"),
        (f'.pragma "nounroll" {_ARRIVE1}', "unsupported directive"),  # a directive needs its ;
        (f'.file 2 "t.py" {_ARRIVE1}', "unsupported directive"),
        (f".L0: {_ARRIVE1}", "unsupported directive"),
        (f"$: {_ARRIVE1}", "unparsed statement"),
        (f"tcgen05. st.sync.aligned.32x32b.x1.b32 [%r5], {{%r3}}; {_ARRIVE1}", "unparsed statement"),
        (f".loc 1 10 {_ARRIVE1}", "unparsed .loc"),
        (f".loc 1 10 1 is_stmt\n{_ARRIVE1}", "unparsed statement"),  # no opcode absorbs an instruction
        (f".loc 1 10 1 is_stmt 0\n{_ARRIVE1}", "unparsed statement"),
    ],
    ids=[
        "unclosed",
        "unopened",
        "no-semicolon",
        "brace-in-operands",
        "semicolon-in-vector",
        "pragma-without-semicolon",
        "file-in-body",
        "dotted-label",
        "dollar-label",
        "space-after-dot",
        "short-loc",
        "loc-flag",
        "loc-flag-value",
    ],
)
def test_statements_reject_what_they_cannot_classify(fragment, match):
    with pytest.raises(ValueError, match=match):
        list(ptx_check.statements(fragment))


def test_statements_attach_labels_scopes_and_loc():
    """An instruction after a ``.loc`` on its line is read, and labels and brace scopes attach to
    what follows them."""
    fragment = ".loc 1 10 1 mbarrier.arrive.shared::cta.b64 _, [$0];"
    assert [(s.opcode, s.loc) for s in ptx_check.statements(fragment)] == [
        ("mbarrier.arrive.shared::cta.b64", (1, 10, 1))
    ]
    statements = list(ptx_check.statements(f"L: {{ .reg .pred p; @!p {_ARRIVE1} }}", first=3))
    assert [(s.line, s.labels, s.scopes, s.opcode, s.guard) for s in statements] == [
        (3, ("L",), (0,), "", None),
        (3, (), (0, 1), "", None),
        (3, (), (0, 1), "mbarrier.arrive.shared::cta.b64", ("p", False)),
    ]


@pytest.mark.parametrize(
    "block, decided",
    [(".reqntid 64", True), (".reqntid 64\n, 1", True), (".reqntid 64\n, 2", False), (".reqntid 32 * 2", False)],
    ids=["1d", "1d-split", "2d-split", "expression"],
)
def test_threads_read_the_whole_block(block, decided):
    """Threads are told apart only in a block whose every dimension the ``.reqntid`` gives, read
    wherever its lines break: ``.reqntid 64`` with ``, 2`` on the next line is a 64x2 block, which
    is checked on every path."""
    body = f"""mov.u32 %r0, %tid.x; setp.ge.u32 %p0, %r0, 32; @%p0 bra ARRIVER;
        {LD}
    ARRIVER:
        @!%p0 bra DONE;
        {ARRIVE}
    DONE:
        ret;"""
    ptx = f".entry k() {block}\n{{ {body} }}"
    assert [f.rule for f in check_tmem_handoffs(ptx)] == ([] if decided else ["tmem-drain"])


# CuTeDSL 4.6's warp index: the linear thread ID ((%tid.z * %ntid.y + %tid.y) * %ntid.x + %tid.x),
# shifted down by 5 and broadcast from lane 0.
_LINEAR_WARP = (
    "mad.lo.s32 %r1, %ntid.y, %tid.z, %tid.y; mad.lo.s32 %r2, %r1, %ntid.x, %tid.x; "
    "shr.u32 %r3, %r2, 5; shfl.sync.idx.b32 %r4, %r3, 0, 31, -1;"
)


@pytest.mark.parametrize(
    "block, declared, decided",
    [
        (".reqntid 512, 1, 1", "", True),
        (".reqntid 512, 2, 1", "", False),
        ("", "", False),
        (".reqntid 512, 1, 1", ".reg .v4 .b32 %ntid;", False),
    ],
    ids=["1d", "2d", "no-reqntid", "declared-ntid"],
)
def test_threads_read_the_linear_warp_index(block, declared, decided):
    """In a one-dimensional ``.reqntid N, 1, 1`` block, %tid.y and %tid.z are 0 and %ntid is
    (N, 1, 1), so the warp index computed from the linear thread ID decides a guard (no warp of 16
    is warp 16) and a barrier ID in a register (3 + warp / 4 is 3 to 6, never the teardown's 2). In
    another block, or from a declared variable named %ntid, both stay unknown."""
    head = f".entry k() {block} {{ .reg .pred %p<3>; .reg .b32 %r<9>; .reg .b64 %rd<2>; {declared} {_LINEAR_WARP}"
    st = "tcgen05.st.sync.aligned.32x32b.x1.b32 [%r5], {%r3};"
    guarded = f"{head} setp.ne.s32 %p1, %r4, 16; @%p1 bra DONE; {st} {ARRIVE} DONE: ret; }}"
    assert [f.rule for f in check_tmem_handoffs(guarded)] == ([] if decided else ["tmem-drain"])
    barrier = f"{head} {st} {BEFORE} shr.u32 %r6, %r4, 2; add.s32 %r7, %r6, 3; bar.sync %r7, 128; ret; }}"
    assert [f.rule for f in check_tcgen05_sync(barrier, teardown_barrier=2)] == ([] if decided else ["drain"])


def test_tmem_handoffs_follow_each_thread():
    """Warp 0 loads, warp 1 arrives: no thread arrives with its own load outstanding."""
    body = f"""mov.u32 %r0, %tid.x; setp.ge.u32 %p0, %r0, 32; @%p0 bra ARRIVER;
        {LD}
    ARRIVER:
        @!%p0 bra DONE;
        {ARRIVE}
    DONE:
        ret;"""
    ptx = _SRC + f".entry k() .reqntid 64, 1, 1 {{ {_LOC}\n{body} }}"
    assert check_tmem_handoffs(ptx) == []
    assert [f.rule for f in check_tmem_handoffs(ptx.replace(".reqntid 64, 1, 1", ""))] == ["tmem-drain"]


@pytest.mark.parametrize(
    "setup, guard, runs",
    [
        ("mov.pred %p1, 0;", "@%p1", False),
        ("mov.pred %p1, 2;", "@%p1", True),  # a nonzero predicate constant is true (PTX ISA 4.5.3)
        ("not.pred %p1, 2;", "@!%p1", True),
        ("mov.u32 %r8, 0; setp.ne.u32 %p1, %r8, 0;", "@%p1", False),
        ("mov.u32 %r8, 0; { .reg .b32 %r8; mov.u32 %r8, 1; } setp.ne.u32 %p1, %r8, 0;", "@%p1", False),
        ("mov.u32 %r8, 0; { mov.u32 %r8, 1; } setp.ne.u32 %p1, %r8, 0;", "@%p1", True),
        ("mov.u32 %r8, 1; { .reg .b32 %r8; mov.u32 %r8, 0; } setp.ne.u32 %p1, %r8, 0;", "@%p1", True),
        # A declared variable named like a special register is not the hardware register.
        (".reg .b32 %laneid; mov.u32 %laneid, 99; setp.lt.u32 %p1, %laneid, 32;", "@!%p1", True),
        ("{ .reg .v4 .b32 %tid; mov.u32 %r8, %tid.x; } setp.lt.u32 %p1, %r8, 32;", "@!%p1", True),
        ("mov.u32 %r8, %laneid; setp.lt.u32 %p1, %r8, 32;", "@!%p1", False),
        # As ptxas reads them, %p01 is %p1 of the range %p<2>.
        ("mov.pred %p1, 0; mov.pred %p01, 1;", "@%p1", True),
        # An inner %p1 is not an outer register whatever its name, here a former renaming.
        (
            ".reg .pred %p1$$1; mov.pred %p1$$1, 0; { .reg .pred %p1; mov.pred %p1, 1; } mov.pred %p1, %p1$$1;",
            "@%p1",
            False,
        ),
        # A signed 16-bit result is sign-extended into the wider register.
        ("{ .reg .b32 %h; mov.s16 %h, -1; setp.lt.s32 %p1, %h, 0; }", "@%p1", True),
    ],
    ids=[
        "off",
        "predicate-2",
        "not-predicate-2",
        "zero",
        "inner-register",
        "outer-register",
        "shadowed-register",
        "declared-laneid",
        "declared-tid",
        "laneid",
        "padded-name",
        "former-renaming",
        "negative-16-bit",
    ],
)
def test_tmem_handoff_guards_are_decided_per_thread(setup, guard, runs):
    """The arrive's guard is decided from each thread's ID: an arrive it turns off hands nothing
    off, and one it may run is checked. A declared variable named like a special register holds
    no thread's ID."""
    body = f"{ST.strip()} {BEFORE.strip()} {setup} {guard} {ARRIVE.strip()} ret;"
    ptx = f".entry k() .reqntid 32, 1, 1 {{ .reg .pred %p<2>; .reg .b32 %r<9>; .reg .b64 %rd<2>; {body} }}"
    assert [f.rule for f in check_tmem_handoffs(ptx)] == (["tmem-drain"] if runs else [])


@pytest.mark.parametrize("declaration", [".reg .b32 %t = 1;", ".reg %t;", ".maxnreg 32;"])
def test_checker_rejects_declarations_it_cannot_read(declaration):
    """A declaration whose names are unknown could shadow a register a guard reads."""
    body = f".reg .b32 %r<9>; .reg .b64 %rd<2>; {{ {declaration} }} {ARRIVE.strip()} ret;"
    ptx = f".entry k() .reqntid 32, 1, 1 {{ {body} }}"
    for check in (check_tmem_handoffs, check_bulk_copies, check_tcgen05_sync):
        with pytest.raises(ValueError, match="unsupported directive"):
            check(ptx)


def test_empty_kernel_returns():
    """An empty body still has its implicit return, and the per-thread checks still read its block."""
    for body in ("", ".reg .b32 %r<2>;", "{ }"):
        ptx = f".entry k() .reqntid 64, 1, 1 {{ {body} }}"
        assert check_tcgen05_sync(ptx, teardown_barrier=2) == check_tmem_handoffs(ptx) == check_bulk_copies(ptx) == []


@pytest.mark.parametrize(
    "statement", ["\t1L: " + ARRIVE.strip(), "\tL1: : " + ARRIVE.strip(), "\tL: Mbarrier.arrive.shared.b64 _, [%r1];"]
)
def test_checker_rejects_statements_it_cannot_read(statement):
    """A statement that parses as no instruction raises rather than hiding the arrive it holds."""
    with pytest.raises(ValueError, match="unparsed statement"):
        _handoffs(ST, BEFORE, statement)


def test_line_info_builds_must_hold_the_production_code():
    """Line-info PTX (which the copy-drain audit sites need) stands in for production only if
    they differ in line information alone: a label moved across the wait (which production then
    branches around), a declaration or an entry directive makes them differ."""
    body = "\t@%p1 bra $L;\n{wait}\n$L:\n{arrive}"
    production = _entry(body.format(wait=WAIT_ST, arrive=ARRIVE))
    lined = _SRC + _entry(body.format(wait=f"\t{_LOC}\n{WAIT_ST}", arrive=f"\t.loc 1 10 3 // the arrive\n{ARRIVE}"))
    assert code_without_line_info(lined) == code_without_line_info(production)
    moved = "\t@%p1 bra $L;\n$L:\n{wait}\n{arrive}".format(wait=f"\t{_LOC}\n{WAIT_ST}", arrive=ARRIVE)
    for other in (
        _SRC + _entry(moved),
        production.replace(".reg .b32 %r<9>;", ".reg .b32 %r<10>;"),
        production.replace(")\n{", ")\n.reqntid 64\n{"),
    ):
        assert code_without_line_info(other) != code_without_line_info(production)
    with pytest.raises(ValueError, match="unparsed"):
        code_without_line_info(production.replace("$L:", ".loc 1 is_stmt\n$L:"))
    # CuTeDSL's local memory for a dynamically indexed register tensor is code, not line information.
    local = production.replace(".reg .b32 %r<9>;", ".local .align 32 .b8 \t__local_depot0[128];\n\t.reg .b32 %r<9>;")
    assert ".local .align 32 .b8 __local_depot0[128];" in code_without_line_info(local)
    assert code_without_line_info(local.replace("[128]", "[64]")) != code_without_line_info(local)


@pytest.mark.parametrize(
    "access",
    [
        "tcgen05.ld.sync.aligned.16x64b.x128.pack::16b.b32 {%r3}, [%r5];",
        "tcgen05.ld.sync.aligned.16x32bx2.x1.b32 {%r3}, [%r5], 2;",
        "tcgen05.st.sync.aligned.16x256b.x4.unpack::16b.b32 [%r5], {%r3};",
    ],
    ids=["ld-pack", "ld-split", "st-unpack"],
)
def test_tmem_handoffs_read_the_pipelined_forms(access):
    """Every shape, count and packing of the pipelined loads and stores is one: a load completes
    with a later store's wait, and a store completes the load before it."""
    accesses = ("\t" + access, ST) if ".ld." in access else (LD, "\t" + access)
    assert _handoffs(*accesses, WAIT_ST, BEFORE, ARRIVE) == []


@pytest.mark.parametrize(
    "access, match",
    [
        ("tcgen05.st.future.sync.aligned.32x32b.x1.b32 [%r5], {%r3};", "TMEM store"),
        ("tcgen05.st.sync.aligned.32x32b.x1.pack::16b.b32 [%r5], {%r3};", "TMEM store"),
        ("tcgen05.st.sync.aligned.32x32b.x3.b32 [%r5], {%r3};", "TMEM store"),
        ("tcgen05.st.sync.sync.aligned.32x32b.x1.b32 [%r5], {%r3};", "TMEM store"),
        ("tcgen05.st.sync.32x32b.x1.b32 [%r5], {%r3};", "TMEM store"),
        ("tcgen05.ld.sync.aligned.32x32b.x1.b16 {%r3}, [%r5];", "TMEM load"),
        ("tcgen05.ld.sync.aligned.32x32b.16x64b.x1.b32 {%r3}, [%r5];", "TMEM load"),
    ],
    ids=["unknown-qualifier", "store-pack", "count", "repeated", "unaligned", "type", "two-shapes"],
)
def test_tmem_completion_rejects_unknown_accesses(access, match):
    """A spelling outside the pipelined forms and the ld.red / spcompress loads raises, in the
    handoff check and the teardown drain alike: what completes it, and whether it pipelines, is
    unknown."""
    with pytest.raises(ValueError, match=f"unrecognized {match}"):
        _handoffs("\t" + access, BEFORE, ARRIVE)
    with pytest.raises(ValueError, match=f"unrecognized {match}"):
        _rules("\t" + access, BEFORE, "\tbarrier.sync 2, 128;", teardown_barrier=2)


@pytest.mark.parametrize(
    "accesses, completed",
    [
        ((LD, ST, WAIT_ST), True),  # ld -> st of one thread is pipelined (9.7.18.6.2)
        ((ST, LD, WAIT_LD), False),  # st -> ld is credited no completion (a known false alarm)
        ((LD_RED, ST, WAIT_ST), False),  # that list pairs no ld.red
        ((LD, ST, LD.replace("%r5", "%r6"), WAIT_ST), False),  # the load after the store is in flight
    ],
    ids=["ld-st-wait-st", "st-ld-wait-ld", "ld-red-st-wait-st", "ld-st-ld-wait-st"],
)
def test_teardown_drain_and_handoffs_complete_alike(accesses, completed):
    """The teardown drain counts a TMEM access completed exactly when ``check_tmem_handoffs`` does:
    a load followed by a pipelined store of the same thread completes with the store's wait, and
    a store followed by a load does not complete with the load's."""
    teardown = f"\tbarrier.sync {TMEM_TEARDOWN_BARRIER_ID}, 128;"
    assert _rules(*accesses, BEFORE, teardown, teardown_barrier=2) == ([] if completed else ["drain"])
    assert (_handoffs(*accesses, BEFORE, ARRIVE) == []) == completed


def test_tmem_completion_credits_no_other_thread_s_store():
    """A store and its wait in warp 1 complete nothing of warp 0's load: accesses of different
    warps never pipeline (9.7.18.6.2). The handoff check, which follows each thread's own path,
    tells the warps apart. The drain reports for another reason: it counts a guarded wait as
    completing nothing."""

    def kernel(end: str) -> str:
        body = (
            ".reg .pred %p<3>; .reg .b32 %r<9>; .reg .b64 %rd<2>; mov.u32 %r1, %tid.x; shr.u32 %r2, %r1, 5;"
            f" setp.eq.u32 %p1, %r2, 0; setp.eq.u32 %p2, %r2, 1; @%p1 {LD.strip()} @%p2 {ST.strip()}"
            f" @%p2 {WAIT_ST.strip()} {BEFORE.strip()} {end} ret;"
        )
        return _SRC + f".entry k() .reqntid 64, 1, 1 {{ {_LOC}\n{body} }}"

    teardown = kernel(f"barrier.sync {TMEM_TEARDOWN_BARRIER_ID}, 64;")
    assert [f.rule for f in check_tcgen05_sync(teardown, teardown_barrier=2)] == ["drain"]
    found = check_tmem_handoffs(kernel(ARRIVE.strip()))
    assert [(f.rule, f.origin_text.split(".")[1]) for f in found] == [("tmem-drain", "ld")]


def test_entry_pragma_keeps_the_kernel():
    """A pragma between a kernel's header and its body ends at ";" but still precedes that
    body: the kernel is checked, not skipped as a module-level statement (another kernel would
    hide the gap)."""
    kernel = (
        f'.visible .entry k(.param .u32 t) .reqntid 32, 1, 1 .pragma "nounroll";\n{{ {_LOC}\n{ST}\n{ARRIVE}\nret; }}'
    )
    ptx = f"{_SRC}{kernel}\n.visible .entry plain() {{ ret; }}\n"
    assert [(f.kernel, f.rule) for f in check_tmem_handoffs(ptx)] == [("k", "tmem-drain")]
    assert [f.kernel for f in check_tcgen05_sync(ptx)] == ["k"]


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


TOY_WAIVER = "test: a overwrites x only after its back wait, which b signals after a wait::st"


def _waiver(enabled: bool, reason: str = TOY_WAIVER):
    return unchecked("tmem-drain", reason=reason) if enabled else nullcontext()


class SyncToy(WarpSpecialized):
    """``a`` stores ``1000 * e + tid`` into TMEM and hands it to ``b`` over ``fwd`` (an mbarrier
    ring, ``b`` probing it first); ``b`` loads it, stores it plus 7 and hands it back over
    ``back`` (a named-barrier ring); ``a`` loads that. After the loop each stores a value,
    meets the other at a ``NamedBarrier`` and loads the other's. Only the layer orders these
    TMEM accesses across threads."""

    def __init__(self, skip: str | None = None, fwd_release=("tmem_load",), waive: str | None = None):
        self.skip = skip  # b's fwd consume skips this fence (a needed one)
        self.waive = waive  # wrap b's fwd consume ("consume") or a's last store ("store") in a waiver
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
        with _waiver(self.waive == "store"):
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
            with _waiver(self.waive == "consume"), fwd.consume(token=token, skip_fence=skip, reason=reason) as h:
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


def _ptx_findings(build, op, tmp_path, *, lineinfo=False):
    """The PTX of an uncached compile of ``op`` and its checker findings. ``lineinfo``: compile with
    line information, which names each finding's source."""
    ptx = compile_ptx(tmp_path, build, op, lineinfo=lineinfo)
    found = check_tcgen05_sync(ptx, teardown_barrier=TMEM_TEARDOWN_BARRIER_ID) + check_bulk_copies(ptx)
    return ptx, found + check_tmem_handoffs(ptx)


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


class PipelinedPairToy(WarpSpecialized):
    """One warp accesses the same TMEM cells twice and waits only for the second access before
    teardown. ``"ld-st"``: a load, then a store completed by ``wait::st``, which completes the
    load too (the load pipelines with the store, 9.7.18.6.2). ``"st-ld"``: a store, then a load
    completed by ``wait::ld``, which the checks credit no completion of the store."""

    def __init__(self, order):
        self.order = order
        self.tmem_plan = TmemPlan().region("x", 32)

    @role(warps=0, raw=True)
    @cute.jit
    def a(self, ctx, *, tmem: Tmem, me: Local):
        taddr = _addr(tmem, "x", me)
        if cutlass.const_expr(self.order == "ld-st"):
            loaded = _ld(taddr)
            _st(taddr, me.tid)
            ctx.out[me.tid] = loaded
            cute.arch.fence_view_async_tmem_store()
        else:
            _st(taddr, me.tid)
            ctx.out[me.tid] = _ld(taddr)
            cute.arch.fence_view_async_tmem_load()
        tmem.skip_teardown_drain("both", reason="test: the second access's wait completes the first")

    @cute.kernel
    def kernel(self, out):
        self.begin_roles()
        self.run_roles(SimpleNamespace(out=out))

    @cute.jit
    def __call__(self, out: cute.Tensor, stream: cuda.CUstream):
        self.kernel.set_name_prefix("warpdrive_pipelined_pair_toy")
        self.kernel(out).launch(grid=(1, 1, 1), block=(self.num_threads, 1, 1), stream=stream)


@jit_cache
def compile_pipelined_pair_toy(op):
    out = make_fake_compact_tensor(Int32, (32,), assumed_align=4)
    return compile_tvm_ffi(op, out, name="pipelined_pair_toy")


class AnnotatedReadToy(WarpSpecialized):
    """``a`` loads S, stores Y and hands S over ``r``, whose commit waits for the store;
    ``b`` then writes P over S. The annotations record a read of S and a later write of Y.
    ``sync``: the ring's synchronization; ``store_first``: ``a`` stores Y before it loads S."""

    def __init__(self, sync: str = "mbarrier", store_first: bool = False):
        self.store_first = store_first
        self.r = Ring(1, Threads, Threads, sync=sync, commit_fence="tmem_store", release_fence="tmem_store")
        self.tmem_plan = TmemPlan().region("S", 32).alias("P", of="S", offset=0, cols=32).region("Y", 32)

    @role(warps=0)
    @cute.jit
    def a(self, ctx, *, r: Producer, tmem: Tmem, me: Local):
        for _ in cutlass.range(2, unroll=1):
            with r.produce():
                if cutlass.const_expr(self.store_first):
                    _st(tmem.view("Y", write=True).toint(), me.tid)
                ctx.out[me.tid] = _ld(tmem.view("S", read=True).toint())
                if cutlass.const_expr(not self.store_first):
                    _st(tmem.view("Y", write=True).toint(), me.tid)
        return r

    @role(warps=4)
    @cute.jit
    def b(self, ctx, *, r: Consumer, tmem: Tmem, me: Local):
        for _ in cutlass.range(2, unroll=1):
            with r.consume():
                _st(tmem.view("P", write=True).toint(), me.tid + 17)
        return r

    @cute.kernel
    def kernel(self, out):
        self.begin_roles()
        self.run_roles(SimpleNamespace(out=out))

    @cute.jit
    def __call__(self, out: cute.Tensor, stream: cuda.CUstream):
        self.kernel.set_name_prefix("warpdrive_annotated_read_toy")
        self.kernel(out).launch(grid=(1, 1, 1), block=(self.num_threads, 1, 1), stream=stream)


@jit_cache
def compile_annotated_read_toy(op):
    out = make_fake_compact_tensor(Int32, (32,), assumed_align=4)
    return compile_tvm_ffi(op, out, name="annotated_read_toy")


def test_alias_model_takes_annotated_reads_for_pipelined_loads(requires_blackwell, tmp_path):
    """The alias model credits ``a``'s annotated read of S to its later store's wait (assumption
    H4) whatever load the PTX issues, so the PTX check is the backstop: the compiled pipelined load
    passes both, and respelled as a ``tcgen05.ld.red``, which only its own ``wait::ld`` completes,
    it is reported by the handoff check while the alias verdict, read from the annotations, stays."""
    op = AnnotatedReadToy()
    text, found = _ptx_findings(compile_annotated_read_toy, op, tmp_path)
    assert op.checks().aliases[("P", "S")] == "no hazard found"
    assert not found, [f.describe() for f in found]
    reduced = _load_reduced(text)
    assert [(f.rule, f.origin_text.split(".")[2]) for f in check_tmem_handoffs(reduced)] == [("tmem-drain", "red")]


def _load_reduced(ptx: str) -> str:
    """``ptx`` with its one plain TMEM load respelled as a ``tcgen05.ld.red``."""
    load = r"tcgen05\.ld\.sync\.aligned\.32x32b\.x1\.b32 \{(%r\d+)\}, (\[%r\d+\]);"
    red = r"{ .reg .b32 extra, max; tcgen05.ld.red.sync.aligned.32x32b.x2.max.f32 {\1, extra}, max, \2; }"
    reduced, loads = re.subn(load, red, ptx)
    assert loads == 1
    return reduced


@pytest.mark.parametrize(
    "store_first, reduce, verdict",
    [(False, True, "no hazard found"), (True, False, "unverified")],
    ids=["ld-red", "st-ld"],
)
@pytest.mark.filterwarnings("ignore:warpdrive. alias diagnostic")  # the unverified pair
def test_named_barrier_handoffs_have_no_ptx_backstop(requires_blackwell, tmp_path, store_first, reduce, verdict):
    """The PTX checks read TMEM completion only before thread mbarrier arrivals (assumption K3), so
    they report nothing for loads handed over a named barrier (``barrier.arrive``) that only
    their own ``wait::ld`` completes: the load respelled as a ``tcgen05.ld.red``, which the alias
    model passes (H4), or a compiled store, plain load, ``wait::st`` and named arrival, which it
    leaves unverified. Documents the gap: a check that covers named barriers fails this test."""
    op = AnnotatedReadToy(sync="named", store_first=store_first)
    text, found = _ptx_findings(compile_annotated_read_toy, op, tmp_path)
    assert op.checks().aliases[("P", "S")] == verdict
    assert re.search(r"\bbarrier\.arrive\b", text) and "mbarrier.arrive" not in text
    if reduce:
        text = _load_reduced(text)
        found = check_tcgen05_sync(text, teardown_barrier=TMEM_TEARDOWN_BARRIER_ID) + check_tmem_handoffs(text)
    assert not found, [f.describe() for f in found]


@pytest.mark.parametrize("order", ["ld-st", "st-ld"])
def test_teardown_drain_credits_a_load_to_a_later_store_s_wait(requires_blackwell, tmp_path, order):
    """Compiled, a load, a store of the same cells and ``wait::st`` before teardown pass the drain.
    A store, a load and ``wait::ld`` are reported: ``wait::ld`` waits for prior loads, so the
    drain credits it no completion of the store (a false alarm if the pairing completes it)."""
    text, found = _ptx_findings(compile_pipelined_pair_toy, PipelinedPairToy(order), tmp_path)
    first, second = order.split("-")
    sequence = re.findall(r"tcgen05\.(st|ld|wait::\w+)\.|barrier\.sync\s+2,", text)
    assert sequence == [first, second, f"wait::{second}", ""], sequence
    assert [(f.rule, f.origin_text.split(".")[1]) for f in found] == ([] if order == "ld-st" else [("drain", "st")])


def test_tmem_handoff_without_its_load_completion_is_caught(requires_blackwell, tmp_path):
    """b releases fwd stage x to a, which stores into it: without the release's
    `tcgen05.wait::ld` the TMEM handoff check reports b's arrive. A waiver around that
    consume tags the arrive; `describe()` records it."""
    _, found = _ptx_findings(compile_toy, SyncToy(fwd_release=()), tmp_path / "dropped")
    assert found and {f.rule for f in found} == {"tmem-drain"}, [f.describe() for f in found]
    op = SyncToy(fwd_release=(), waive="consume")
    _, found = _ptx_findings(compile_toy, op, tmp_path / "waived")
    assert not found, "\n".join(f.describe() for f in found)
    text = op.describe()
    assert re.search(r"tmem-drain @ test_warpdrive_thread_sync\.py:\d+", text), text
    assert TOY_WAIVER in text and "mbarrier arrive(s)" in text


def test_tmem_drain_waiver_without_an_arrive_is_stale(requires_blackwell, tmp_path):
    """A waiver around code without a thread arrive changes nothing; ``describe()`` reports it stale."""
    op = SyncToy(waive="store")
    compile_ptx(tmp_path, compile_toy, op)
    assert re.search(r"unchecked tmem-drain @ .*-> nothing \(stale opt-out\?\)", op.describe()), op.describe()


# CuTeDSL 4.6's cute.arch.mbarrier_arrive has no relaxed keyword.
_HAS_RELAXED_ARRIVE = "relaxed" in inspect.signature(cute.arch.mbarrier_arrive).parameters
needs_relaxed_arrive = pytest.mark.skipif(not _HAS_RELAXED_ARRIVE, reason="mbarrier_arrive has no relaxed=")


def _arrive(bar, relaxed=False):
    if relaxed:
        cute.arch.mbarrier_arrive(bar, relaxed=True)
    else:
        cute.arch.mbarrier_arrive(bar)


def _waived_commit(ring, reason):
    with unchecked("tmem-drain", reason=reason), ring.produce():  # one waiver line, however many calls
        pass


def _waived_arrive(bar):
    with unchecked("tmem-drain", reason="test: a tally hands off no TMEM"):
        cute.arch.mbarrier_arrive(bar)


class SidesToy(WarpSpecialized):
    """``a`` stores into TMEM and, without completing the store, commits ``plain`` to ``c``, which
    issues no tcgen05 operations (but could relay the handoff), and ``out`` to raw code (an
    external consumer). ``waive`` names the commit wrapped in ``unchecked("tmem-drain")``
    (``"both"``: each, through one helper's waiver line).
    ``raw`` adds an arrive on ``out``'s barrier inside that commit's waiver: ``"native"`` a
    ``cute.arch.mbarrier_arrive``, ``"relaxed"`` a relaxed one, ``"inline"`` one in inline PTX.
    ``copies`` adds waived arrives that the compiler copies or drops: ``"loop"`` in a three-trip
    loop, ``"unrolled"`` in a fully unrolled two-trip loop, ``"dead"`` under a condition that never
    holds. ``epilogue`` adds kernel code after ``run_roles()``: ``"waived"`` a waived arrive
    (``_waived_arrive``), ``"twice"`` that helper called in ``a`` too.
    """

    def __init__(self, waive=None, raw=None, epilogue=None, copies=None):
        self.waive = waive
        self.raw = raw
        self.epilogue = epilogue
        self.copies = copies
        self.plain = Ring(1, Threads, Threads, commit_fence=())
        self.out = Ring(1, Threads, external="consumer", override={"empty_counts": 1}, commit_fence=())
        self.tmem_plan = TmemPlan().region("x", 32)

    @role(warps=range(4))
    @cute.jit
    def a(self, ctx, *, plain: Producer, out: Producer, tmem: Tmem, me: Local):
        bar = self.barrier_ptr("out")
        _st(_addr(tmem, "x", me), me.tid)
        reason = "test: the waived signal hands x to no tcgen05 operation"
        if cutlass.const_expr(self.waive in ("plain", "both")):
            _waived_commit(plain, reason)
        else:
            with plain.produce():
                pass
        if cutlass.const_expr(self.waive == "both"):
            _waived_commit(out, reason)
        else:
            with _waiver(self.waive == "out", reason), out.produce():
                if cutlass.const_expr(self.raw in ("native", "relaxed")):
                    _arrive(bar, relaxed=self.raw == "relaxed")
                if cutlass.const_expr(self.raw == "inline"):
                    inline_ptx("mbarrier.arrive.shared::cta.b64 _, [$0];", read_only_args=[Int32(bar.toint())])
        if cutlass.const_expr(self.copies == "loop"):
            for _ in cutlass.range(3):
                _waived_arrive(bar)
        if cutlass.const_expr(self.copies == "unrolled"):
            for _ in cutlass.range(2, unroll_full=True):
                _waived_arrive(bar)
        if cutlass.const_expr(self.copies == "dead"):
            if me.tid != me.tid:
                _waived_arrive(bar)
        if cutlass.const_expr(self.epilogue == "twice"):
            _waived_arrive(bar)
        cute.arch.fence_view_async_tmem_store()
        return plain, out

    @role(warps=range(4, 8))
    @cute.jit
    def c(self, ctx, *, plain: Consumer):
        with plain.consume():
            pass
        return plain

    @cute.kernel
    def kernel(self, out):
        self.begin_roles()
        bar = self.barrier_ptr("out")
        self.run_roles(SimpleNamespace(out=out))
        if cutlass.const_expr(self.epilogue is not None):
            _waived_arrive(bar)

    @cute.jit
    def __call__(self, out: cute.Tensor, stream: cuda.CUstream):
        self.kernel.set_name_prefix("warpdrive_sides_toy")
        self.kernel(out).launch(grid=(1, 1, 1), block=(self.num_threads, 1, 1), stream=stream)


@jit_cache
def compile_sides_toy(op):
    out = make_fake_compact_tensor(Int32, (THREADS,), assumed_align=4)
    return compile_tvm_ffi(op, out, name="sides_toy")


def _arrive_findings(op, tmp_path, **kwargs) -> tuple[str, list[tuple[str, str]]]:
    text, found = _ptx_findings(compile_sides_toy, op, tmp_path, **kwargs)
    return text, [(f.rule, f.origin_text.split(".")[1]) for f in found]


def _waivers(op) -> list[str]:
    """The ``describe()`` lines of ``op``'s tmem-drain waivers."""
    return [line for line in op.describe().splitlines() if "unchecked tmem-drain" in line]


_TAG = f"mbarrier.arrive.shared.b64 {TMEM_DRAIN_TAG},"


@pytest.mark.parametrize("waive", [None, "plain"])
def test_tmem_handoff_check_covers_every_arrive(requires_blackwell, tmp_path, waive):
    """Both of a's commits follow its uncompleted tcgen05.st, and both are checked, whoever
    waits: ``c`` issues no tcgen05 operation but could signal a role that does. The check skips a
    waived commit."""
    op = SidesToy(waive)
    _, found = _ptx_findings(compile_sides_toy, op, tmp_path, lineinfo=True)
    assert [(f.rule, f.origin_text.split(".")[1]) for f in found] == [("tmem-drain", "st")] * (1 if waive else 2)
    # A managed signal's finding names the role's call, not the channel layer.
    assert all(f.source.startswith("test_warpdrive_thread_sync.py:") for f in found), [f.source for f in found]


def test_tmem_drain_waiver_line_traced_twice(requires_blackwell, tmp_path):
    """One waiver line traced for two commits (a helper called twice, as a ``range_constexpr``
    loop would) tags each: both are waived."""
    op = SidesToy("both")
    _, found = _arrive_findings(op, tmp_path)
    assert found == []
    assert op.describe().count("-> 1 mbarrier arrive(s)") == 2, op.describe()


def test_tmem_drain_waiver_tags_a_raw_arrive_in_every_build(requires_blackwell, tmp_path):
    """A raw ``cute.arch.mbarrier_arrive`` inside the waiver is tagged like the managed commit,
    in production and line-info builds alike: both hold the same code and the same findings."""
    op = SidesToy("out", raw="native")
    production, found = _arrive_findings(op, tmp_path / "production")
    lined, lined_found = _arrive_findings(op, tmp_path / "lineinfo", lineinfo=True)
    assert code_without_line_info(lined) == code_without_line_info(production)
    assert production.count(_TAG) == 2
    assert found == lined_found == [("tmem-drain", "st")]  # the unwaived plain commit


@pytest.mark.parametrize("copies", ["loop", "unrolled", "dead"])
def test_tmem_drain_waiver_covers_every_copy_of_its_arrive(requires_blackwell, tmp_path, copies):
    """The tag is the waiver: an arrive the compiler copies (each copy carries the tag) or drops
    (nothing is left to check) passes, and the two unwaived commits are still reported."""
    op = SidesToy(copies=copies)
    text, found = _arrive_findings(op, tmp_path)
    tags = text.count(_TAG)
    assert tags == 0 if copies == "dead" else tags > 1, tags  # the compiler did copy or drop it
    assert found == [("tmem-drain", "st")] * 2


@needs_relaxed_arrive
def test_tmem_drain_waiver_respells_only_a_cta_release(requires_blackwell, tmp_path):
    with pytest.raises(ProtocolError, match="waives only a CTA-scope release arrive"):
        compile_ptx(tmp_path, compile_sides_toy, SidesToy("out", raw="relaxed"))


def test_tmem_drain_waiver_leaves_inline_arrives(requires_blackwell, tmp_path):
    """An arrive written as inline PTX inside the waiver keeps its spelling, so the check reads it."""
    _, found = _arrive_findings(SidesToy("out", raw="inline"), tmp_path)
    assert found == [("tmem-drain", "st")] * 2  # the unwaived plain commit and the inline arrive


@pytest.mark.parametrize("epilogue", [None, "waived", "twice"])
def test_tmem_drain_waivers_survive_the_compile_cache(requires_blackwell, tmp_path, monkeypatch, epilogue):
    """A build served from memory or disk restores its trace's waivers for ``describe()``, those
    after ``run_roles()`` included (``"twice"``: one helper's waiver traced in a role and after the
    roles)."""
    monkeypatch.setenv("WARPDRIVE_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("CUTE_DSL_NO_CACHE", raising=False)
    compile_sides_toy.cache_clear()
    cold, memory, disk = (SidesToy("plain", epilogue=epilogue) for _ in range(3))
    compile_sides_toy(cold)
    compile_sides_toy(memory)
    compile_sides_toy.cache_clear()  # keeps the disk entry
    compile_sides_toy(disk)
    assert compile_sides_toy.cache_info().hits == 1
    assert _waivers(memory) == _waivers(disk) == _waivers(cold)
    assert len(_waivers(cold)) == {None: 1, "waived": 2, "twice": 3}[epilogue]


@cute.jit
def _two_kernels(left: cutlass.Constexpr, right: cutlass.Constexpr, out: cute.Tensor, stream: cuda.CUstream):
    left(out, stream)
    right(out, stream)


@jit_cache
def compile_two_kernels(left, right):
    out = make_fake_compact_tensor(Int32, (THREADS,), assumed_align=4)
    return compile_tvm_ffi(_two_kernels, left, right, out, name="two_sides_toys")


def test_tmem_drain_bundle_verdict_is_the_same_from_every_cache(requires_blackwell, tmp_path, monkeypatch):
    """In a module of two kernels, the check reads only the PTX's tags: the waived commit passes in
    its own kernel, and every unwaived one is reported. Each kernel's waivers in ``describe()`` are
    the same cold and from the memory and disk caches, also for a kernel that a standalone
    compile traced first."""
    monkeypatch.setenv("WARPDRIVE_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("CUTE_DSL_NO_CACHE", raising=False)
    compile_two_kernels.cache_clear()
    with capture_ptx(tmp_path / "cold"):
        cold = SidesToy("plain"), SidesToy()
        compile_two_kernels(*cold)
    (path,) = (tmp_path / "cold").glob("*.ptx")
    text = read_ptx(path)
    first, second = re.findall(r"\.entry\s+(\w+)", text)
    assert [f.kernel for f in check_tmem_handoffs(text)] == [first, second, second]
    memory = SidesToy("plain"), SidesToy()
    compile_sides_toy(memory[0])  # a standalone trace first
    compile_two_kernels(*memory)
    compile_two_kernels.cache_clear()  # keeps the disk entry
    disk = SidesToy("plain"), SidesToy()
    compile_two_kernels(*disk)
    assert compile_two_kernels.cache_info().hits == 1
    for left, right in (cold, memory, disk):
        assert len(_waivers(left)) == 1 and _waivers(right) == []


@pytest.mark.parametrize("waived", ["left", "right"])
def test_bundle_epilogue_waivers_belong_to_their_kernel(requires_blackwell, tmp_path, monkeypatch, waived):
    """In a module of two kernels, a waiver after one kernel's ``run_roles()`` is that kernel's in
    ``describe()``: the next kernel's ``begin_roles()`` ends the first one's epilogue, and the end of
    the compile the second one's. Cold, memory and disk builds agree."""
    monkeypatch.setenv("WARPDRIVE_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("CUTE_DSL_NO_CACHE", raising=False)
    compile_two_kernels.cache_clear()

    def kernels():
        return tuple(SidesToy(epilogue="waived" if side == waived else None) for side in ("left", "right"))

    cold, memory = kernels(), kernels()
    compile_two_kernels(*cold)
    compile_two_kernels(*memory)
    compile_two_kernels.cache_clear()  # keeps the disk entry
    disk = kernels()
    compile_two_kernels(*disk)
    assert compile_two_kernels.cache_info().hits == 1
    expected = [1, 0] if waived == "left" else [0, 1]
    for build in (cold, memory, disk):
        assert [len(_waivers(kernel)) for kernel in build] == expected


def test_bundle_memo_hit_restores_a_fresh_second_kernel(requires_blackwell, tmp_path, monkeypatch):
    """A call that passes the first kernel again, whose memo holds the build, with a fresh second
    kernel restores that kernel's waivers: a memo hit restores no record, so a call with a second
    kernel takes the cache lookup."""
    monkeypatch.setenv("WARPDRIVE_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("CUTE_DSL_NO_CACHE", raising=False)
    compile_two_kernels.cache_clear()
    left = SidesToy()
    compile_two_kernels(left, SidesToy(epilogue="waived"))
    right = SidesToy(epilogue="waived")
    compile_two_kernels(left, right)
    assert compile_two_kernels.cache_info().hits == 1
    assert [len(_waivers(kernel)) for kernel in (left, right)] == [0, 1]


@cute.jit
def _launch_then_fail(op: cutlass.Constexpr, out: cute.Tensor, stream: cuda.CUstream):
    op(out, stream)
    raise RuntimeError("the compile fails after tracing the kernel")


@pytest.mark.parametrize("hit", ["memory", "disk"])
@pytest.mark.parametrize("built_by", ["another", "same"])
def test_failed_compile_leaves_the_cached_build_its_waivers(requires_blackwell, tmp_path, monkeypatch, hit, built_by):
    """A compile that fails after tracing a kernel, its code after ``run_roles()`` included, leaves
    that kernel no final reports, so a later cache hit restores the build's waivers, the
    epilogue's among them. That holds when the same kernel built the cached entry (``"same"``):
    the failed trace discards the build's reports, so the kernel's memo no longer serves it."""
    monkeypatch.setenv("WARPDRIVE_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("CUTE_DSL_NO_CACHE", raising=False)
    compile_sides_toy.cache_clear()
    op = SidesToy("plain", epilogue="waived")
    compile_sides_toy(op if built_by == "same" else SidesToy("plain", epilogue="waived"))
    out = make_fake_compact_tensor(Int32, (THREADS,), assumed_align=4)
    with pytest.raises(Exception, match="fails after tracing"):
        compile_tvm_ffi(_launch_then_fail, op, out, name="launch_then_fail")
    if hit == "disk":
        compile_sides_toy.cache_clear()  # keeps the disk entry
    compile_sides_toy(op)
    assert compile_sides_toy.cache_info().hits == 1
    assert len(_waivers(op)) == 2


@pytest.mark.parametrize("hit", ["memory", "disk"])
def test_direct_compile_reports_give_way_to_the_cached_build(requires_blackwell, tmp_path, monkeypatch, hit):
    """A direct ``cute.compile`` lists the waivers up to ``run_roles()`` only, so its reports are
    not final: a later cache hit gives the kernel the build's waivers, the epilogue's included."""
    monkeypatch.setenv("WARPDRIVE_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("CUTE_DSL_NO_CACHE", raising=False)
    compile_sides_toy.cache_clear()
    compile_sides_toy(SidesToy("plain", epilogue="waived"))
    op = SidesToy("plain", epilogue="waived")
    cute.compile(op, make_fake_compact_tensor(Int32, (THREADS,), assumed_align=4), cuda.CUstream(0))
    assert len(_waivers(op)) == 1
    if hit == "disk":
        compile_sides_toy.cache_clear()  # keeps the disk entry
    compile_sides_toy(op)
    assert compile_sides_toy.cache_info().hits == 1
    assert len(_waivers(op)) == 2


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
    """The GEMM epilogue waits for its loads before releasing the accumulator
    (``release_fence="tmem_load"``) and again at role exit, then meets the MMA warp; the
    allocator warp fences again before tcgen05.dealloc. Nothing issues a TMEM store, and the MMA
    warp no load, so the roles skip those teardown waits (``skip_teardown_drain``)."""
    from attn_gym.warpdrive.examples.gemm import Gemm, compile_gemm

    op = Gemm()
    text, found = _ptx_findings(compile_gemm, op, tmp_path)
    assert not found, "\n".join(f.describe() for f in found)
    text = re.sub(r"^\s*\.loc\b.*\n", "", text, flags=re.MULTILINE)  # line information
    teardown = rf"barrier\.sync\s+{TMEM_TEARDOWN_BARRIER_ID},"
    assert len(re.findall(teardown, text)) == sum(r.uses_tmem for r in op._ws_roles) == 2
    wait = r"tcgen05\.wait::ld[^;]*;\s*(?:tcgen05\.fence::before_thread_sync;\s*)?"
    release = wait + r"(?:mov\.b32[^;]*;\s*)?mbarrier\.arrive"
    assert len(re.findall(wait + teardown, text)) == len(re.findall(release, text)) == 1
    assert text.count("tcgen05.wait::ld") == 2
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
    """The MMA role may overwrite a released accumulator stage, so the epilogue's release
    follows ``tcgen05.wait::ld`` (ISA 9.7.18.6.4.4): its registers holding the loaded values do
    not order the memory (9.7.18.6.4.5), and the teardown's wait comes too late. Without the
    release fence the TMEM handoff check reports that release."""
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
    text, found = _ptx_findings(build, op, tmp_path)
    if dropped:
        assert found and {f.rule for f in found} == {"tmem-drain"}, [f.describe() for f in found]
        return
    assert not found, "\n".join(f.describe() for f in found)
    assert re.search(r"tcgen05\.wait::ld[^;]*;(?:[^;]*;){0,3}?[^;]*mbarrier\.arrive", text)


@pytest.mark.parametrize(
    "config",
    [{}, {"turnstile": True}, {"tile_n": 64, "split_p": True}, {"schedule": "static"}, {"use_ldred_rowmax": True}],
    ids=["default", "turnstile", "split-p", "persistent", "ldred-rowmax"],
)
def test_fa4_fwd_ptx_is_fenced(requires_blackwell, tmp_path, monkeypatch, config):
    """Correction loads O_j for the epilogue and then releases S_j/O_j to the MMA, whose next
    item's PV overwrites O_j: that release follows ``tcgen05.wait::ld``. Softmax completes its
    S_j loads before its stats commit and MUFU turn, also its ``tcgen05.ld.red`` row-max loads (an
    SM103 compile), which no later store completes."""
    pytest.importorskip("flash_attn.cute")
    from cutlass.base_dsl import BaseDSL

    from attn_gym.warpdrive import StaticPersistent
    from attn_gym.warpdrive.examples.fa4_fwd import FlashAttentionForward, compile_fa4_fwd

    if config.get("schedule") == "static":
        config = {"schedule": StaticPersistent()}
    if config.get("use_ldred_rowmax"):
        monkeypatch.setattr(BaseDSL._get_dsl().envar, "arch", "sm_103a")  # compile only
    text, found = _ptx_findings(compile_fa4_fwd, FlashAttentionForward(**config), tmp_path, lineinfo=True)
    assert not found, "\n".join(f.describe() for f in found)
    assert ("tcgen05.ld.red" in text) == bool(config.get("use_ldred_rowmax"))
    # Managed signals, turnstile passes and TMA arming name the role's call, as a finding would.
    files = dict(re.findall(r'\.file\s+(\d+)\s+"([^"]+)"', text))
    ranges = re.split(r"^\s*\.loc\s+", text, flags=re.MULTILINE)[1:]
    arriving = {files[r.split()[0]] for r in ranges if re.search(r"^\s*(@\S+\s+)?mbarrier\.arrive", r, re.MULTILINE)}
    assert arriving and all(f.endswith("fa4_fwd.py") for f in arriving), arriving


@pytest.mark.parametrize("pair", [False, True], ids=["cta", "pair"])
def test_fa4_bwd_ptx_is_fenced(requires_blackwell, tmp_path, pair):
    """The pair's raw dS arrival (``signal_ds``) follows the compute role's tcgen05.ld of S,
    whose tail the MMA role's dQ overwrites."""
    pytest.importorskip("flash_attn.cute")
    from attn_gym.warpdrive.examples.fa4_bwd import (
        FlashAttentionBackward,
        FlashAttentionBackward2Cta,
        compile_fa4_bwd,
    )

    op = FlashAttentionBackward2Cta() if pair else FlashAttentionBackward()
    _, found = _ptx_findings(compile_fa4_bwd, op, tmp_path)
    assert not found, "\n".join(f.describe() for f in found)
