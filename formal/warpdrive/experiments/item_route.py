"""Check which logical source tile each producer turn requests in a bounded PTX launch.

`--expect` comes from the kernel author's algorithm, never from the PTX. Exit 0:
route matches; 1: checked mismatch; 2: unsupported input, invalid spec or tool failure.
The result says nothing about output values or progress. See ../Extend.md for the handoff.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

from .reuse import BINDINGS, NotCertified, analyze_uses


def _items(arg: str) -> tuple[int, ...]:
    try:
        return tuple(int(x) for x in arg.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated integer tile IDs") from exc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ptx", type=Path)
    parser.add_argument("--abi", required=True, choices=BINDINGS)
    parser.add_argument("--iterations", required=True, type=int)
    parser.add_argument("--source-tiles", required=True, type=int)
    parser.add_argument("--expect", required=True, type=_items, metavar="ITEM,ITEM,...")
    parser.add_argument("--emit-lean", type=Path, help="save checked Lean to a new file")
    args = parser.parse_args()
    expected = args.expect
    namespace = "CapturedRoute"
    if args.emit_lean is not None:
        namespace = args.emit_lean.stem
        if args.emit_lean.suffix != ".lean" or not re.fullmatch(
            r"[A-Za-z][A-Za-z0-9_]*", namespace
        ):
            parser.error("--emit-lean needs a Lean module filename such as Interior.lean")
    if len(expected) != args.iterations or not all(0 <= i < args.source_tiles for i in expected):
        parser.error("specify one in-bounds expected source tile per launch iteration")
    try:
        raw = args.ptx.read_bytes()
        uses = analyze_uses(
            raw.decode("ascii"), BINDINGS[args.abi], args.iterations, args.source_tiles
        )
        observed = uses.source_items
        if len(observed) != args.iterations:
            raise NotCertified("incomplete source-route evidence for this launch")
        digest = hashlib.sha256(raw).hexdigest()
        # This comparison selects the proposition to submit, not a successful verdict:
        # Lean must check the concrete match or mismatch before either is reported.
        first = next(
            (i for i, (a, b) in enumerate(zip(expected, observed, strict=True)) if a != b), None
        )
        result = "true" if first is None else "false"
        source = f"""-- PTX SHA-256 {digest}; ABI {args.abi}; iterations {args.iterations}; source tiles {args.source_tiles}.
-- Conditional on the host binding, trusted bounded extraction, and the modeled ring run.
import Warpdrive.ItemRoute
namespace «{namespace}»
open Warpdrive.ItemRoute
def expected : List Nat := {list(expected)}
def observed : List Nat := {list(observed)}
def bf16Reads : List Nat := {list(uses.reads)}
theorem checked : check expected observed = {result} := by decide
"""
        if first is None:
            source += "theorem matched : MatchedReads expected observed := of_check checked\n"
        else:
            source += (
                f"theorem differentAt : expected[{first}]? ≠ observed[{first}]? := by decide\n"
            )
        source += f"end «{namespace}»\n"
        package = Path(__file__).resolve().parents[1]
        fresh = subprocess.run(
            ["lake", "build", "--no-build", "+Warpdrive.ItemRoute"],
            cwd=package,
            capture_output=True,
            timeout=60,
            check=False,
        )
        if fresh.returncode:
            raise NotCertified(
                "Lean artifacts are missing or stale; run `lake build` in formal/warpdrive"
            )
        lean = subprocess.run(
            ["lake", "env", "lean", "--stdin"],
            cwd=package,
            input=source,
            text=True,
            capture_output=True,
            timeout=60,
            check=False,
        )
        if lean.returncode:
            raise NotCertified(f"Lean did not check the claim:\n{lean.stdout}{lean.stderr}")
        if args.emit_lean is not None:
            with args.emit_lean.open("x", encoding="utf-8") as f:
                f.write(source)
    except (
        ValueError,
        OSError,
        KeyError,
        IndexError,
        TypeError,
        subprocess.TimeoutExpired,
    ) as exc:
        parser.exit(2, f"NOT CERTIFIED: {exc}\n")
    print(
        json.dumps(
            {
                "claim": "source tile requested per ring turn",
                "verdict": "match" if first is None else "mismatch",
                "abi": args.abi,
                "iterations": args.iterations,
                "source_tiles": args.source_tiles,
                "expected": expected,
                "observed": observed,
                "first_mismatch": first,
                "bf16_reads": uses.reads,
                "lean_checked": True,
                "ptx_sha256": digest,
            }
        )
    )
    raise SystemExit(int(first is not None))


if __name__ == "__main__":
    main()
