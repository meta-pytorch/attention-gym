"""Run a %%lean cell and save the input digest alongside its compiler output.

The offline renderer reconstructs the same Lean file, including the Nat constants
read from the capture. It never executes notebook code or evaluates Python strings.
"""

from __future__ import annotations

import hashlib
import re
import subprocess
from pathlib import Path


def lean_source(body: str, inputs: dict[str, int]) -> str:
    """Replace an explicit declaration site with the cell's concrete Nat inputs."""
    marker = "-- captured inputs"
    lines = body.strip().splitlines()
    if lines.count(marker) != int(bool(inputs)):
        raise ValueError("a Lean cell with named inputs needs one '-- captured inputs' line")
    if inputs:
        definitions = []
        for name, value in inputs.items():
            if (
                not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name)
                or type(value) is not int
                or value < 0
            ):
                raise ValueError(f"expected a named Nat input: {name!r}")
            definitions.append(f"abbrev {name} : Nat := {value}")
        i = lines.index(marker)
        lines[i : i + 1] = definitions
    return "\n".join(lines) + "\n"


def install_lean(package: Path) -> None:
    """Register the notebook magic against this checkout's built Lake package."""
    from IPython import get_ipython
    from IPython.display import display

    shell = get_ipython()

    def run(line: str, body: str) -> None:
        inputs = {name: shell.user_ns[name] for name in line.split()}
        source = lean_source(body, inputs)
        result = subprocess.run(
            ["lake", "env", "lean", "-DwarningAsError=true", "--stdin"],
            input=source,
            check=False,
            cwd=package,
            text=True,
            capture_output=True,
            timeout=60,
        )
        if result.returncode:
            raise RuntimeError(result.stdout + result.stderr)
        display(
            {"text/plain": result.stdout.strip() or "Lean accepted this file."},
            metadata={
                "warpdrive_lean": {
                    "inputs": inputs,
                    "sha256": hashlib.sha256(source.encode()).hexdigest(),
                }
            },
            raw=True,
        )

    shell.register_magic_function(run, magic_kind="cell", magic_name="lean")
