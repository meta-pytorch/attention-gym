"""Emitted-code admission, not a check of source annotations or successful numerics."""

import shutil
import subprocess
from pathlib import Path

import pytest

from formal.warpdrive.experiments.reuse import BINDINGS, NotCertified, analyze, lean_instance

FIXTURES = Path(__file__).resolve().parents[2] / "formal/warpdrive/fixtures"


def ptx(name: str) -> str:
    return (FIXTURES / f"{name}.ptx").read_text()


def change(text: str, old: str, new: str) -> str:
    assert text.count(old) == 1
    return text.replace(old, new)


@pytest.mark.parametrize("n", [1, 2, 3, 7])
@pytest.mark.parametrize(
    ("name", "abi", "expected"),
    [("reuse-first", "toy", (0, 4095)), ("reuse-second", "interior", (1093,))],
)
def test_check_independent_readers(name, abi, expected, n):
    assert analyze(ptx(name), BINDINGS[abi], n, 3 if abi == "toy" else n) == expected


def test_retained_view_after_release():
    # Compiled read_after_release=True; the annotation and TMA checks still succeed.
    with pytest.raises(NotCertified, match="shared read outside acquired reader lease"):
        analyze(ptx("reuse-after-release"), BINDINGS["interior"], 7, 7)


@pytest.mark.parametrize(
    ("old", "new", "reason"),
    [
        ("fence.proxy.async.shared::cta;", "", "expected fence"),
        ("[%r29+2314]", "[%r29+10506]", "outside held stage"),
        ("[%r4], %r21;", "[%r4+8], %r21;", "wrong FULL"),
        ("%r32, 1;", "%r32, 2;", "wrong EMPTY"),
        ("%r22, %r37, 13;", "%r22, %r37, 12;", "wrong copy stage"),
    ],
)
def test_missing_or_misdirected_effect(old, new, reason):
    with pytest.raises(NotCertified, match=reason):
        analyze(change(ptx("reuse-second"), old, new), BINDINGS["interior"], 7, 7)


def test_admission_is_for_the_requested_launch():
    # Starting at the third iteration this change skips a necessary reuse wait;
    # a fresh one-tile launch does not exercise the bad path and must not be
    # advertised as an unbounded certificate for the module.
    text = change(ptx("reuse-second"), "or.pred \t%p19, %p13, %p19;", "mov.pred %p19, 0;")
    assert analyze(text, BINDINGS["interior"], 1, 1) == (1093,)
    with pytest.raises(NotCertified, match="unexpected election"):
        analyze(text, BINDINGS["interior"], 3, 3)


def test_footprints_extracted_not_whitelisted():
    text = change(ptx("reuse-second"), "[%r29+2314]", "[%r29+4096]")
    assert analyze(text, BINDINGS["interior"], 3, 3) == (1984,)


def test_descriptor_shape_is_a_real_launch_premise():
    with pytest.raises(NotCertified, match="out-of-domain TMA box"):
        analyze(ptx("reuse-second"), BINDINGS["interior"], 7, 3)


def test_unconstrained_delay_cannot_hide_a_late_read():
    arrive = "mbarrier.arrive.shared.b64 %rd12, [%r7+16], %r37;"
    text = change(
        ptx("reuse-first"),
        arrive,
        arrive + "\n"
        "setp.lt.s64 %p0, %rd4, 1; @%p0 bra DONE_DELAY;\n"
        "ld.shared.b16 %rs1, [%r7]; DONE_DELAY:",
    )
    with pytest.raises(NotCertified, match="outside acquired reader lease"):
        analyze(text, BINDINGS["toy"], 7, 3)


def test_no_successful_elected_arm_is_not_an_admission():
    arm = "mbarrier.arrive.expect_tx.shared.b64"
    text = change(ptx("reuse-second"), arm, "STALL: bra STALL;\n" + arm)
    with pytest.raises(NotCertified, match="no admitted continuation"):
        analyze(text, BINDINGS["interior"], 3, 3)


@pytest.mark.parametrize(("name", "abi"), [("reuse-first", "toy"), ("reuse-second", "interior")])
def test_extracted_instance_typechecks(name, abi):
    """Optional Lean cross-language gate; the normal GPU checkout needs no toolchain."""
    root = FIXTURES.parent
    if (
        not shutil.which("lake")
        or not (root / ".lake/build/lib/lean/Warpdrive/SharedReaderRun.olean").is_file()
    ):
        pytest.skip("requires the pinned Lean toolchain and lake build in formal/warpdrive")
    reads = analyze(ptx(name), BINDINGS[abi], 7, 7)
    instance = lean_instance(reads, 7, "integration test")
    subprocess.run(
        ["lake", "env", "lean", "--stdin"], cwd=root, input=instance, text=True, check=True
    )
