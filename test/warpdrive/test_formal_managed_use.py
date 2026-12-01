"""Default managed handoff and an independently compiled opt-in kernel-author claim."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
FORMAL = ROOT / "formal/warpdrive"
LEAN_READY = (
    shutil.which("lake") and (FORMAL / ".lake/build/lib/lean/Warpdrive/OutputUse.olean").is_file()
)


def run_check(fixture: str, *args, env=None):
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "formal.warpdrive.experiments.reuse",
            FORMAL / "fixtures" / fixture,
            "--abi",
            "interior",
            "--iterations",
            "3",
            "--source-tiles",
            "3",
            *args,
        ],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=90,
        check=False,
    )


def test_no_lean_no_default_verdict(tmp_path):
    no_lake = {**os.environ, "PATH": str(tmp_path)}
    bare = run_check("reuse-second.ptx", env=no_lake)
    assert bare.returncode != 0 and "lake" in bare.stderr and not bare.stdout
    inspected = run_check("reuse-second.ptx", "--extract-only", env=no_lake)
    assert inspected.returncode == 0 and json.loads(inspected.stdout)["handoff"] == "not_checked"
    path = tmp_path / "Capture.lean"
    no_export = run_check("reuse-second.ptx", "--extract-only", "--emit-lean", path, env=no_lake)
    assert no_export.returncode != 0 and not path.exists()


@pytest.mark.skipif(not LEAN_READY, reason="requires pinned lake on PATH and lake build")
@pytest.mark.parametrize("wrong_output", [False, True], ids=["out_per_turn", "repeated_out_zero"])
def test_optional_client_inherits_handoff_but_can_fail(wrong_output, tmp_path):
    fixture = "reuse-wrong-output.ptx" if wrong_output else "reuse-second.ptx"
    baseline = run_check(fixture)
    assert baseline.returncode == 0, baseline.stderr
    assert json.loads(baseline.stdout)["handoff"] == "checked_in_model"
    capture = tmp_path / "Capture.lean"
    richer = run_check(fixture, "--with-stores", "--emit-lean", capture)
    assert richer.returncode == 0, richer.stderr
    slots = json.loads(richer.stdout)["output_slots"]
    assert slots == ([0, 0, 0] if wrong_output else [0, 1, 2])
    subprocess.run(
        ["lake", "env", "lean", "-R", tmp_path, "-o", capture.with_suffix(".olean"), capture],
        cwd=FORMAL,
        check=True,
    )
    client_env = {
        **os.environ,
        "LEAN_PATH": os.pathsep.join(filter(None, [str(tmp_path), os.getenv("LEAN_PATH")])),
    }

    def client(*args, program=None):
        return subprocess.run(
            ["lake", "env", "lean", "-DwarningAsError=true", *args],
            cwd=FORMAL,
            env=client_env,
            input=program,
            text=True,
            capture_output=True,
            timeout=60,
            check=False,
        )

    # Neither an in-bounds repeated output nor failure of a separate policy removes this proof.
    payload = client(
        "--stdin", program="import Capture\n#check Capture.handoff\n#check Capture.inBounds\n"
    )
    assert payload.returncode == 0, payload.stdout + payload.stderr
    result = client(FORMAL / "clients" / "OwnOutput.lean")
    if wrong_output:
        assert result.returncode != 0 and "is false" in result.stdout, (
            result.stdout + result.stderr
        )
    else:
        assert result.returncode == 0, result.stdout + result.stderr
