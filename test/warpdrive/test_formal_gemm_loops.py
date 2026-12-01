"""CPU-only extraction. The counterfactual PTX strings are never assembled or launched."""

from pathlib import Path

import pytest

from formal.warpdrive.experiments.gemm_loops import COMMIT, MMA, extract_loops

PTX = (
    Path(__file__).resolve().parents[2] / "formal/warpdrive/fixtures/gemm-default.ptx"
).read_text()


def replace_once(text, old, new):
    assert text.count(old) == 1
    return text.replace(old, new)


@pytest.mark.parametrize("slabs", [1, 4, 8], ids=["no-wrap", "one-refill", "two-wraps"])
def test_role_logs_are_observations_at_the_reached_instructions(slabs):
    root = 1024  # Nonzero: a descriptor is encoded for the absolute, not arena-relative, start.
    trace = extract_loops(PTX, slabs, root=root, cta=(1, 1))
    assert len(trace.producer) == 4 * slabs
    assert len(trace.consumer) == 3 + 7 * slabs + 1
    assert {e.warp for e in trace.producer} == {4}
    assert {e.warp for e in trace.consumer} == {5}
    assert [(e.kind, e.args) for e in trace.consumer[:3]] == [
        ("fence", ()),
        ("wait", (56, 1)),
        ("fence", ()),
    ]
    for t in range(slabs):
        stage = t % 3
        full, empty = stage * 8, 24 + stage * 8
        parity = (t // 3) % 2
        a = 1024 + 16384 * stage
        b = 50176 + 32768 * stage
        assert [(e.kind, e.args) for e in trace.producer[t * 4 : (t + 1) * 4]] == [
            ("wait", (empty, 1 - parity)),
            ("arm", (full, 49152)),
            ("tma", (1, a, full, 64 * t, 128)),
            ("tma", (3, b, full, 64 * t, 256)),
        ]
        turn = trace.consumer[3 + 7 * t : 3 + 7 * (t + 1)]
        assert [(e.kind, e.args) for e in turn[:2]] == [("wait", (full, parity)), ("fence", ())]
        assert [e.kind for e in turn[2:]] == ["mma"] * 4 + ["commit"]
        assert turn[-1].args == (empty,)
        for k16, e in enumerate(turn[2:-1]):
            da, db, idesc, accumulate = e.args
            assert (da & 0x3FFF) * 16 == root + a + 32 * k16
            assert (db & 0x3FFF) * 16 == root + b + 32 * k16
            assert da & ~0x3FFF == db & ~0x3FFF == 0x4000404000010000
            assert idesc == 138413200
            assert accumulate == int(t != 0 or k16 != 0)
    last = trace.consumer[-1]
    assert (last.kind, last.args) == ("commit", (48,))  # ACC FULL, not another AB return
    for e in (*trace.producer, *trace.consumer):
        assert e.elected == (e.kind not in {"wait", "fence"})
    assert [b.taken_by for b in trace.branches if b.warp == 4 and b.target == "$L__BB0_547"] == [
        "all"
    ] * (slabs - 1)
    assert [b.taken_by for b in trace.branches if b.warp == 5 and b.target == "$L__BB0_557"] == [
        "all"
    ] * (slabs - 1) + ["none"]


@pytest.mark.parametrize("root", [512, 112 * 1024], ids=["low-bits-dropped", "18-bit-wrap"])
def test_unrepresentable_arena_is_not_a_relocation(root):
    with pytest.raises(ValueError, match="18-bit SMEM address"):
        extract_loops(PTX, root=root)


@pytest.mark.parametrize(
    ("old", "new", "error"),
    [
        ("%r1037|%p810, -1", "%r1037|%p810, 31", "unsupported instruction"),
        ("@%p811 bra", "@%p810 bra", "nonleader predicate"),
        ("%p811, %p810", "%p811, %p807", "nonleader predicate"),
        (f"{COMMIT} \t[%r159]", f"@%p810 {COMMIT} \t[%r159]", "unsupported predication"),
        ("@%p808 bra \t$L__BB0_565", "@%p808 bra \t$L__BB0_567", "side entry/exit"),
        ("%p796, %r6, 4", "%p796, %r6, 6", "unexpected effect on warp"),
        ("@%p826 bra \t$L__BB0_571", "@%p826 bra \t$L__BB0_570", "wrong teardown exit"),
        ("%r159, %r999, 24;", "%r159, %r999, 24;\n\tbar.sync 7;", "unsupported instruction"),
    ],
    ids=[
        "different-election-mask",
        "branch-on-leader",
        "stale-election",
        "predicated-commit",
        "skip-past-join",
        "wrong-physical-warp",
        "wrong-exit",
        "extra-effect",
    ],
)
def test_only_a_full_warp_election_with_a_straight_line_guard_issues(old, new, error):
    with pytest.raises(ValueError, match=error):
        extract_loops(replace_once(PTX, old, new))


@pytest.mark.parametrize(
    ("old", "new"),
    [("@P1 bra.uni DONE;", "@!P1 bra.uni DONE;"), ("bra.uni     LAB_WAIT;", "bra.uni     DONE;")],
)
def test_timeout_cannot_reach_issues(old, new):
    start = PTX.index("mbarrier.try_wait.parity.shared.b64 P1, [%r999]")
    bad = PTX[:start] + PTX[start:].replace(old, new, 1)
    assert bad != PTX
    with pytest.raises(ValueError, match="only true may leave"):
        extract_loops(bad)


def test_tensor_coordinates_are_signed_at_issue():
    text = replace_once(PTX, "shl.b32 \t%r144, %r1051, 7;", "mov.b32 %r144, -128;")
    text = replace_once(text, "%r1053, %r1053, 64;", "%r1053, %r1053, -64;")
    trace = extract_loops(text, slabs=2)
    assert [e.args[3:] for e in trace.producer if e.kind == "tma" and e.args[0] == 1] == [
        (0, -128),
        (-64, -128),
    ]


def test_extraction_uses_the_actual_descriptor_cursor_and_completion_operands():
    # No digest or expected stage formulas in the interpreter. Perturb only the
    # producer wrap test, B completion target, and fourth MMA's A start.
    text = replace_once(PTX, "%p825, %r1049, 3", "%p825, %r1049, 2")
    text = replace_once(text, "%r145}], [%r146]", "%r145}], [%r1043]")
    text = replace_once(text, "%r157, %r154, 6", "%r157, %r154, 4")
    tr = extract_loops(text)
    assert [e.args for e in tr.producer if e.kind == "wait"] == [
        (24, 1),
        (32, 1),
        (24, 0),
        (32, 0),
    ]
    assert [e.args[2] for e in tr.producer if e.kind == "tma" and e.args[0] == 3] == [
        24,
        32,
        24,
        32,
    ]
    issues = [e.args for e in tr.consumer if e.kind == "mma"]
    assert issues[3][0] == issues[2][0] and issues[3][1] == issues[2][1] + 2


def test_same_elected_thread_and_counts_do_not_impose_expected_issue_order():
    # Move the last two *complete* election islands, preserving each branch's
    # skip/rejoin. No naked instruction or count is added or deleted.
    prefix, rest = PTX.split("$L__BB0_563:\n")
    fourth, rest = rest.split("$L__BB0_565:\n")
    commit, suffix = rest.split("$L__BB0_567:\n")
    text = (
        prefix
        + "$L__BB0_563:\n"
        + commit.replace("$L__BB0_567;", "$L__BB0_565;")
        + "$L__BB0_565:\n"
        + fourth.replace("$L__BB0_565;", "$L__BB0_567;")
        + "$L__BB0_567:\n"
        + suffix
    )
    assert text.count(MMA) == PTX.count(MMA) and text.count(COMMIT) == PTX.count(COMMIT)
    before = extract_loops(PTX)
    after = extract_loops(text)
    expected = [(e.kind, e.args) for e in before.consumer]
    for t in range(4):
        i = 3 + 7 * t + 5
        expected[i], expected[i + 1] = expected[i + 1], expected[i]
    assert [(e.kind, e.args) for e in after.consumer] == expected
