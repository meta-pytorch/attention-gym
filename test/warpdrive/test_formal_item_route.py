"""Launch and proof boundaries for the author-facing source-route command."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
FORMAL = ROOT / "formal" / "warpdrive"


def run_cli(fixture, expected, *extra, path=None):
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "formal.warpdrive.experiments.item_route",
            FORMAL / "fixtures" / fixture,
            "--abi",
            "interior",
            "--iterations",
            "3",
            "--source-tiles",
            "3",
            "--expect",
            expected,
            *extra,
        ],
        cwd=ROOT,
        env=None if path is None else {**os.environ, "PATH": str(path)},
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )


def test_short_spec_does_not_shorten_launch():
    result = run_cli("reuse-second.ptx", "0")
    assert result.returncode == 2 and "one in-bounds expected source tile" in result.stderr


def test_no_lean_no_verdict(tmp_path):
    artifact = tmp_path / "Capture.lean"
    result = run_cli("reuse-second.ptx", "0,1,2", "--emit-lean", artifact, path=tmp_path)
    assert result.returncode == 2 and "lake" in result.stderr
    assert not result.stdout and not artifact.exists()


@pytest.mark.skipif(
    not shutil.which("lake")
    or not (FORMAL / ".lake/build/lib/lean/Warpdrive/ItemRoute.olean").is_file(),
    reason="requires the pinned lake on PATH and a built formal/warpdrive package",
)
@pytest.mark.parametrize(
    "fixture,rc,first,observed",
    [("reuse-second.ptx", 0, None, [0, 1, 2]), ("reuse-wrong-source.ptx", 1, 1, [0, 0, 0])],
)
def test_concrete_route_checked_by_lean(fixture, rc, first, observed, tmp_path):
    artifact = tmp_path / "Capture.lean"
    result = run_cli(fixture, "0,1,2", "--emit-lean", artifact)
    assert result.returncode == rc, result.stderr
    report = json.loads(result.stdout)
    assert report["verdict"] == ("match" if first is None else "mismatch")
    assert report["lean_checked"] and report["first_mismatch"] == first
    assert report["observed"] == observed and artifact.is_file()
