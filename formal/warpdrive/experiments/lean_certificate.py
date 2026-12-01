"""Check generated Lean in the pinned package before optionally exporting an importable file."""

import re
import subprocess
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]


def module_name(output: Path | None, default: str) -> str:
    if output is None:
        return default
    if output.suffix != ".lean" or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", output.stem):
        raise ValueError("--emit-lean needs a Lean module filename such as Interior.lean")
    return output.stem


def check_module(source: str, dependencies: tuple[str, ...], output: Path | None) -> None:
    """Refuse stale dependencies and never overwrite an earlier certificate or user file."""
    fresh = subprocess.run(
        ["lake", "build", "--no-build", *(f"+{name}" for name in dependencies)],
        cwd=PACKAGE,
        capture_output=True,
        timeout=60,
        check=False,
    )
    if fresh.returncode:
        raise ValueError(
            "Lean artifacts are missing or stale; run `lake build` in formal/warpdrive"
        )
    lean = subprocess.run(
        ["lake", "env", "lean", "-DwarningAsError=true", "--stdin"],
        cwd=PACKAGE,
        input=source,
        text=True,
        capture_output=True,
        timeout=60,
        check=False,
    )
    if lean.returncode:
        raise ValueError(f"Lean did not check the claim:\n{lean.stdout}{lean.stderr}")
    if output is not None:
        with output.open("x", encoding="utf-8") as file:
            file.write(source)
