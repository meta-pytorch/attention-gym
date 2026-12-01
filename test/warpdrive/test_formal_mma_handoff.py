"""A wrong return can preserve every barrier count and the complete opcode histogram."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from formal.warpdrive.experiments.gemm_handoff import check_envelope

PACKAGE = Path(__file__).resolve().parents[2] / "formal/warpdrive"
FIX = PACKAGE / "fixtures"
GOOD = FIX / "gemm-default.ptx"
HAS_MODEL = (
    shutil.which("lake")
    and (PACKAGE / ".lake/build/lib/lean/Warpdrive/MmaHandoff.olean").is_file()
)


@pytest.mark.parametrize(
    ("old", "new", "reason"),
    [
        (b"%r191, 1;", b"%r191, 2;", "init counts"),
        (b"%r7, 6;", b"%r7, 5;", "last lane"),
        (b"fence.mbarrier_init.release.cluster;", b"// missing init fence", "envelope"),
    ],
)
def test_reject_changed_barrier_setup(old, new, reason):
    raw = GOOD.read_bytes()
    assert raw.count(old) == 1
    with pytest.raises(ValueError, match=reason):
        check_envelope(raw.replace(old, new))


def run_cli(ptx, *args):
    return subprocess.run(
        [sys.executable, "-m", "formal.warpdrive.experiments.gemm_handoff", ptx, *args],
        cwd=PACKAGE.parents[1],
        check=False,
        capture_output=True,
        text=True,
        timeout=90,
    )


@pytest.mark.skipif(not HAS_MODEL, reason="requires `lake build` with pinned Lean on PATH")
def test_real_wrap_exports_author_proof(tmp_path):
    capture = tmp_path / "GemmCapture.lean"
    run = run_cli(GOOD, "--emit-lean", capture)
    assert run.returncode == 0, run.stderr
    assert json.loads(run.stdout)["handoff"] == "checked_in_model"
    subprocess.run(
        [
            "lake",
            "env",
            "lean",
            "-DwarningAsError=true",
            "-R",
            tmp_path,
            "-o",
            capture.with_suffix(".olean"),
            capture,
        ],
        cwd=PACKAGE,
        check=True,
    )
    lean_path = os.pathsep.join(filter(None, [str(tmp_path), os.getenv("LEAN_PATH")]))
    subprocess.run(
        ["lake", "env", "lean", "-DwarningAsError=true", "clients/LastK16.lean"],
        cwd=PACKAGE,
        env={**os.environ, "LEAN_PATH": lean_path},
        check=True,
    )


@pytest.mark.skipif(not HAS_MODEL, reason="requires `lake build` with pinned Lean on PATH")
def test_actual_early_return_fails_for_issue_after_commit(tmp_path):
    bad = tmp_path / "early.ptx"
    with (FIX / "gemm-early-return.patch").open("rb") as patch:
        subprocess.run(["patch", "--batch", "--fuzz=0", "-o", bad, GOOD], stdin=patch, check=True)
    # The source-level control reaches the same pinned prologue and executes the same
    # TMA and MMA counts. It isn't merely rejected for an unfamiliar module hash.
    assert check_envelope(bad.read_bytes()) == check_envelope(GOOD.read_bytes())
    run = run_cli(bad)
    assert run.returncode == 1, (run.stdout, run.stderr)
    verdict = json.loads(run.stdout)
    assert verdict["handoff"] == "refused"
    assert "after the AB EMPTY commit" in verdict["reason"]
    assert verdict["turns"][0]["issued_before_return"] == 3


@pytest.mark.skipif(not HAS_MODEL, reason="requires `lake build` with pinned Lean on PATH")
@pytest.mark.parametrize(
    ("old", "new", "reason"),
    [
        ("%r159, %r999, 24;", "%r159, %r999, 32;", "wrong barrier"),
        ("%r1055, %r1055, %r1050;", "%r1055, %r1055, 0;", "EMPTY of this stage and phase"),
    ],
    ids=["next-EMPTY-word", "previous-EMPTY-parity-at-wrap"],
)
def test_right_issue_order_does_not_authenticate_the_return(tmp_path, old, new, reason):
    text = GOOD.read_text()
    assert text.count(old) == 1
    ptx = tmp_path / "changed.ptx"
    ptx.write_text(text.replace(old, new))
    verdict = run_cli(ptx)
    assert verdict.returncode == 1, (verdict.stdout, verdict.stderr)
    evidence = json.loads(verdict.stdout)
    assert reason in evidence["reason"]
    assert all(turn["issued_before_return"] == 4 for turn in evidence["turns"])


def test_another_lane_cannot_return_the_mma_warps_work(tmp_path):
    # Still one thread in warp 5, but it is the successor of the actual elected
    # MMA lane modulo 32. This PTX assembles with ptxas 13.4; never launch it.
    text = GOOD.read_text()
    old = "not.pred \t%p811, %p810;"
    assert text.count(old) == 1
    other = (
        "add.u32 %r1030, %r1037, 1;\n\tand.b32 %r1030, %r1030, 31;\n"
        "\tmov.u32 %r1033, %laneid;\n\tsetp.ne.u32 %p811, %r1033, %r1030;"
    )
    changed = tmp_path / "other-issuer.ptx"
    changed.write_text(text.replace(old, other))
    result = run_cli(changed)
    assert result.returncode == 2 and "NOT CERTIFIED" in result.stderr
    assert "unsupported instruction" in result.stderr and not result.stdout


def test_early_return_cannot_export_refill_witness_for_the_wrong_operand(tmp_path):
    # On this double fault the retired-reader check still rejects the order, but there
    # is *no* overlap between its fourth B reader and the stage-0 B refill. Don't
    # export a misleading physical conflict witness just because the first issue is late.
    bad = tmp_path / "early-neighbor.ptx"
    with (FIX / "gemm-early-return.patch").open("rb") as patch:
        subprocess.run(["patch", "--batch", "--fuzz=0", "-o", bad, GOOD], stdin=patch, check=True)
    text = bad.read_text()
    old = "add.s32 \t%r158, %r155, 6;"
    assert text.count(old) == 1
    bad.write_text(text.replace(old, "mov.b32 %r158, 70790;"))
    certificate = tmp_path / "NoAlias.lean"
    result = run_cli(bad, "--emit-lean", certificate)
    assert result.returncode == 2 and "outside its own fill" in result.stderr
    assert not certificate.exists()


def test_fourth_mma_belongs_to_another_b_fill(tmp_path):
    # One descriptor addend changes the fourth B operand by a whole physical B stage;
    # the count, issuing thread, ordering and return word are all still right.
    text = GOOD.read_text()
    before = "%r158, %r155, 6;"
    assert text.count(before) == 1
    bad = tmp_path / "wrong-stage.ptx"
    bad.write_text(text.replace(before, "%r158, %r155, 2054;"))
    result = run_cli(bad)
    assert result.returncode == 2 and "outside its own fill" in result.stderr
    assert not result.stdout
