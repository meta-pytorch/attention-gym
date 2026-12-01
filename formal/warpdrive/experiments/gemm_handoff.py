"""Check the default Gemm A/B handoff for one CTA of a concrete wrapped launch.

Only the warp dispatch and its two loops are interpreted. The entry, initialization,
epilogue and teardown are a reviewed PTX envelope, not a general code recognizer.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from subprocess import TimeoutExpired

from .gemm_loops import LoopEvent, LoopTrace, extract_loops
from .gemm_operand import check_turn
from .lean_certificate import check_module, module_name

# The documented binding is the observed corner CTA. This is not a quantifier over
# kernel parameters or all dynamic-shared placements on SM100.
ROOT, CTA = 1024, (1, 1)

# Lines 1–2695 and 2891–end of fixtures/gemm-default.ptx. The three initialization
# literals are read from the actual file; replace them only for the envelope digest.
_START = b"$L__BB0_542:\n"
_STOP = b"$L__BB0_570:\n"
_PREFIX_SHA = "820cecfbbf337b1839ab28aeb9df34d02e346ced68b4085e2c76f675707de0ce"
_SUFFIX_SHA = "20bf8d00b0e23ad20d0afc49aba2f991fb93b2a55ee95f8d914b18c571d19144"


@dataclass(frozen=True)
class Init:
    """Counts in eight contiguous 8-byte mbarriers, offsets relative to dynamic SMEM."""

    counts: tuple[int, ...]  # AB FULL[3], AB EMPTY[3], ACC FULL, ACC EMPTY


def check_envelope(raw: bytes) -> Init:
    """Require the reviewed surrounding code; recover which words warp 0 initializes."""
    if len(raw) > 128 * 1024 or not raw.isascii():
        raise ValueError("outside the bounded sm_100a GEMM PTX profile")
    if raw.count(_START) != 1 or raw.count(_STOP) != 1:
        raise ValueError("ambiguous GEMM dispatch or teardown boundary")
    head, rest = raw.split(_START)
    if _STOP not in rest:
        raise ValueError("GEMM teardown before dispatch")
    _, tail = rest.split(_STOP)
    prefix = head + _START
    actual = []
    for left, canonical in (
        (b"\tsetp.gt.u32 \t%p14, %r7, ", 6),
        (b"\tmov.b32 \t%r191, ", 1),
        (b"\tmov.b32 \t%r192, ", 128),
    ):
        pattern = rb"(?m)^(" + re.escape(left) + rb")(0|[1-9][0-9]{0,9});$"
        values = re.findall(pattern, prefix)
        if len(values) != 1:
            raise ValueError("unknown barrier initialization instructions")
        actual.append(int(values[0][1]))
        prefix = re.sub(pattern, left + str(canonical).encode() + b";", prefix)
    if (
        hashlib.sha256(prefix).hexdigest() != _PREFIX_SHA
        or hashlib.sha256(_STOP + tail).hexdigest() != _SUFFIX_SHA
    ):
        raise ValueError("unsupported GEMM entry, role dispatch, epilogue or teardown envelope")

    # The pinned guard is lane > last -> skip; the word address is root + lane*8.
    # Lane 0 separately initializes the ACC EMPTY word at root + 56.
    last, channel_count, epilogue_count = actual
    if last != 6:
        raise ValueError(
            f"warp 0 must initialize AB and ACC FULL at offsets 0..48; last lane {last}"
        )
    counts = (channel_count,) * (last + 1) + (epilogue_count,)
    if counts != (1, 1, 1, 1, 1, 1, 1, 128):
        raise ValueError(
            f"barrier init counts disagree with one TMA arm / one MMA return: {counts}"
        )
    return Init(counts)


@dataclass(frozen=True)
class Slab:
    """Reached ops of one K64 turn, in program order within each role only."""

    empty: LoopEvent
    arm: LoopEvent
    copies: tuple[LoopEvent, ...]
    full: LoopEvent
    uses: tuple[LoopEvent, ...]  # includes the commit *where it actually occurred*


def _shape(events: tuple[LoopEvent, ...], kinds: tuple[str, ...], warp: int) -> bool:
    return tuple(e.kind for e in events) == kinds and all(
        e.warp == warp and e.elected == (e.kind not in {"fence", "wait"}) for e in events
    )


def ab_slabs(trace: LoopTrace) -> tuple[Slab, ...]:
    """Exclude only the recognized accumulator handoff; never sort a release past an MMA."""
    load, mma = trace.producer, trace.consumer
    if len(load) != 4 * 4 or len(mma) != 3 + 4 * 7 + 1:
        raise ValueError("the two roles must cover exactly four K64 slabs")
    if not (
        _shape(mma[:3], ("fence", "wait", "fence"), 5)
        and mma[1].args == (56, 1)
        and _shape(mma[-1:], ("commit",), 5)
        and mma[-1].args == (48,)
    ):
        raise ValueError("unrecognized accumulator wait or final ACC commit")
    out = []
    for turn in range(4):
        producer = load[4 * turn : 4 * (turn + 1)]
        consumer = mma[3 + 7 * turn : 3 + 7 * (turn + 1)]
        uses = consumer[2:]
        if not _shape(producer, ("wait", "arm", "tma", "tma"), 4):
            raise ValueError(f"turn {turn}: expected a returning EMPTY wait, arm and two copies")
        if not _shape(consumer[:2], ("wait", "fence"), 5):
            raise ValueError(f"turn {turn}: FULL wait must precede after_thread_sync and MMA")
        if any(e.warp != 5 or not e.elected for e in uses) or sorted(e.kind for e in uses) != [
            "commit",
            "mma",
            "mma",
            "mma",
            "mma",
        ]:
            raise ValueError(
                f"turn {turn}: expected four elected MMA issues and one elected EMPTY commit"
            )
        out.append(Slab(producer[0], producer[1], producer[2:], consumer[0], uses))
    return tuple(out)


def operand_bindings(slabs: tuple[Slab, ...]) -> list[tuple[int, int, int, int, int]]:
    """Pair every *actual* descriptor with its map's actual TMA destination.

    Maps 1 and 3 are the host ABI's A/B padded SW128 boxes, including at a ragged edge.
    Their addresses and coordinates are instructions' operands, not values taken from
    the source-level ring. Nothing here reorders a commit in the per-role log.
    """
    bindings = []
    # A true FULL wait must cover the same boxes the descriptors describe, not just
    # two operands with the right combined size. Include the other physical stages.
    fills = [
        tuple((op.args[0], ROOT + op.args[1], ROOT + op.args[2]) for op in s.copies) for s in slabs
    ]
    for turn, slab in enumerate(slabs):
        issues = [op for op in slab.uses if op.kind == "mma"]
        check_turn(
            fills[turn],
            [op.args[:3] for op in issues],
            (fill for k, row in enumerate(fills) if k != turn for fill in row),
        )
        bases = []
        for copy, param, rows, tile in zip(slab.copies, (1, 3), (128, 256), CTA, strict=True):
            map_no, dst, _, k, row = copy.args
            if (map_no, k, row) != (param, 64 * turn, rows * tile):
                raise ValueError(
                    f"PTX line {copy.line}: unexpected tensor map or tile coordinates"
                )
            bases.append(ROOT + dst)
        for k16, issue in enumerate(issues):
            a, b, instruction, _ = issue.args
            bindings.extend(
                (desc, instruction, rows, base, k16)
                for desc, rows, base in zip((a, b), (128, 256), bases, strict=True)
            )
    return bindings


def _lean_record(fields) -> str:
    return "⟨" + ", ".join(map(str, fields)) + "⟩"


def spatial_declarations(slabs: tuple[Slab, ...]) -> str:
    bindings = ",\n  ".join(map(_lean_record, operand_bindings(slabs)))
    return f"""def operands : List Warpdrive.MmaBytes.Binding := [\n  {bindings}]

theorem descriptorsMatch : operands.all Warpdrive.MmaBytes.Binding.check = true := by decide

theorem insideFill {{b : Warpdrive.MmaBytes.Binding}} (seen : b ∈ operands) {{byte : Nat}}
    (read : Warpdrive.MmaBytes.MayRead b.rows b.descriptor byte) :
    b.fillBase ≤ byte ∧ byte < b.fillBase + 128*b.rows :=
  Warpdrive.MmaBytes.boundReads descriptorsMatch seen read
"""


def protocol_difference(slabs: tuple[Slab, ...]) -> str | None:
    """Explain a failed comparison. This Python verdict never substitutes for the Lean check."""
    for k, slab in enumerate(slabs):
        slot, lap = k % 3, k // 3
        full, empty = 8 * slot, 24 + 8 * slot
        if slab.empty.args != (empty, (1 + lap) % 2):
            return f"slab {k}: producer did not wait for EMPTY of this stage and phase"
        if slab.arm.args != (full, 49152):
            return f"slab {k}: FULL arm must count both A and B on word {full}"
        if any(op.args[2] != full for op in slab.copies) or slab.full.args != (full, lap % 2):
            return f"slab {k}: TMA completions and MMA wait do not match the same FULL phase"
        for copy, origin, width in zip(slab.copies, (1024, 50176), (16384, 32768), strict=True):
            if copy.args[1] != origin + width * slot:
                return f"slab {k}: map {copy.args[0]} writes a different physical stage"
        commit = next(op for op in slab.uses if op.kind == "commit")
        if commit.args != (empty,):
            return f"slab {k}: EMPTY commit at PTX line {commit.line} targets the wrong barrier"
        if commit != slab.uses[-1]:
            late = slab.uses[-1]
            return f"slab {k}: MMA at PTX line {late.line} is issued after the AB EMPTY commit at line {commit.line}"
    return None


def declarations(
    slabs: tuple[Slab, ...], name: str, digest: str, init: Init
) -> tuple[str | None, str]:
    """Translate reached operands without repairing an early/mistargeted signal."""
    producers, consumers = [], []
    for slab in slabs:
        copies = []
        for op in slab.copies:
            param, dest, word, _, _ = op.args
            copies.append(_lean_record(({1: ".a", 3: ".b"}[param], dest, word)))
        events = []
        for op in slab.uses:
            if op.kind == "commit":
                events.append(f".commit {op.warp} {op.args[0]}")
            else:
                a, b, _, _ = op.args
                # The full-mask election is checked by the role interpreter. The warp
                # number names its unique but unknown leader, not physical lane zero.
                starts = [16 * (d & 0x3FFF) - ROOT for d in (a, b)]
                if min(starts) < 0:
                    raise ValueError(f"PTX line {op.line}: descriptor below dynamic arena")
                events.append(f".mma {op.warp} {starts[0]} {starts[1]}")
        producers.append(
            _lean_record((*slab.empty.args, *slab.arm.args, "[" + ", ".join(copies) + "]"))
        )
        consumers.append(_lean_record((*slab.full.args, "[" + ", ".join(events) + "]")))
    body = f"""import Warpdrive.MmaWrapReplay
import Warpdrive.MmaBinding
import Warpdrive.MmaObservedPhase

-- sm_100a PTX SHA-256 {digest}; CTA (1,1,0), 160×288×256, dynamic shared root {ROOT}.
namespace {name}
open Warpdrive.MmaHandoff

def manifest : Manifest 3 := ⟨0, 24, {init.counts[0]}, {init.counts[3]},
  ⟨1024, 16384, 16384⟩, ⟨50176, 32768, 32768⟩,
  [{", ".join(producers)}],
  [{", ".join(consumers)}]⟩
"""
    reason = protocol_difference(slabs)
    if reason is not None:
        body += "\ntheorem refused : check manifest = false := by decide\n"
    else:
        body += "\ntheorem checked : check manifest = true := by decide\n"
        body += "theorem handoff : Certified manifest := of_check checked\n"
    # Replay a discriminating *physical* execution only when its preconditions match:
    # production, or the source control's sole change (the return before K16 #3).
    # A failed comparison for some other input need not exhibit this interleaving.
    misplaced = tuple(e.kind for e in slabs[0].uses) == ("mma", "mma", "mma", "commit", "mma")
    if reason is None or misplaced:
        # Even a refused program needs checked spatial evidence before claiming that
        # the pending reader conflicts with this particular refill. Chronology alone
        # cannot distinguish a fourth B descriptor aimed at the neighboring stage.
        body += spatial_declarations(slabs)
        early = "false" if reason is None else "true"
        body += f"""
theorem sameFourthB : operands[7]?.isSome = true ∧ operands[7]? = operands[31]? := by decide

def program : Program 3 := manifest.program
set_option maxRecDepth 8000 in
set_option maxHeartbeats 2000000 in
theorem delayedFourth : WrapReplay.observes program {early} = true := by decide

theorem exampleRun : ∃ held done, Run .ptx program WrapReplay.firstThree held ∧
    Run .ptx program (WrapReplay.firstThree ++ WrapReplay.finishWrap {early}) done ∧
    WrapReplay.Distinguishes program {early} held done := WrapReplay.reached delayedFourth
"""
    if reason is None:
        body += """
open Warpdrive.MmaBinding in
theorem allBindings : ∀ t k : Fin 4, ∀ side : Bool,
    aligned manifest 1024 operands t.val k.val side = true := by decide

open Warpdrive.MmaHandoff Warpdrive.MmaBinding in
theorem protectedRead {es pre post : List (Event 3)} {s : State 3}
    (run : Run .ptx program es s) (t k : Fin 4) (side : Bool) {b : Warpdrive.MmaBytes.Binding}
    (seen : lookup operands t.val k.val side = some b) {byte : Nat}
    (hit : Warpdrive.MmaBytes.MayRead b.rows b.descriptor byte) {later copy : Nat}
    (touch : manifest.MayWrite later copy (byte-1024)) (old : t.val < later)
    (wrote : es = pre ++ .write later copy :: post) : .read t.val k.val (operand side) ∈ pre :=
  handoff.readPrecedesOverwrite run rfl rfl (reads (allBindings t k side) seen hit) touch old wrote

-- The cut is the first actual commit to this EMPTY. For each of its four old
-- MMA occurrences, compute membership from issue order AND issuer identity.
theorem covered : ∀ k : Fin 4, (0,k.val) ∈ program.tracked 0 := by decide

open Warpdrive.MmaObservedPhase in
theorem beforeRefill {t : Timeline} (h : Warpdrive.MmaObservedPhase.Laws t)
    (exclusive : t.extraSignals = 0) (passed : TrueEmpty t)
    (c : Completion t (program.tracked 0)) (k : Fin 4) {issue effect : Nat}
    (copy : issue = t.laterA ∨ issue = t.laterB) (ordered : Prior t issue effect)
    (written : effect < t.stop) : c.lastRead (0,k.val) < effect :=
  readBeforeRefill h exclusive passed c (covered k) copy ordered written

-- The PTX wait/fence orders the use after FULL; completion bounds the use by
-- the last read of this operand. Neither local rule identifies the publishing
-- copies or the generation the later EMPTY poll actually observed.
open Warpdrive.MmaObservedPhase in
theorem orderedUse {t : Timeline} (h : Warpdrive.MmaObservedPhase.Laws t)
    (exclusive : t.extraSignals = 0) (passed : TrueEmpty t) (f : FirstCredits t)
    (c : Completion t (program.tracked 0)) (k : Fin 4) {use issue write : Nat}
    (afterFull : Prior t t.oldFullWait use) (atMostLast : use ≤ c.lastRead (0,k.val))
    (copy : issue = t.laterA ∨ issue = t.laterB) (ordered : Prior t issue write)
    (written : write < t.stop) : f.oldA < use ∧ f.oldB < use ∧ use < write := by
  have published := firstPublished h exclusive passed f
  have retired := beforeRefill h exclusive passed c k copy ordered written
  have consumed := afterFull (by omega)
  omega
"""
    return reason, body + f"\nend {name}\n"


def evidence(slabs: tuple[Slab, ...]) -> list[dict]:
    return [
        {
            "slab": k,
            "empty_wait": list(s.empty.args),
            "arm": list(s.arm.args),
            "full_wait": list(s.full.args),
            "mma_lines": [e.line for e in s.uses if e.kind == "mma"],
            "return": next(
                {"word_offset": e.args[0], "line": e.line} for e in s.uses if e.kind == "commit"
            ),
            "issued_before_return": next(i for i, e in enumerate(s.uses) if e.kind == "commit"),
        }
        for k, s in enumerate(slabs)
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ptx", type=Path)
    parser.add_argument(
        "--emit-lean", type=Path, help="create a new, checked, importable Lean file"
    )
    args = parser.parse_args()
    try:
        # Bound bytes *before* passing input to a text parser or constructing certificates.
        with args.ptx.open("rb") as f:
            raw = f.read(128 * 1024 + 1)
        init = check_envelope(raw)
        slabs = ab_slabs(extract_loops(raw.decode("ascii"), slabs=4, root=ROOT, cta=CTA))
        name = module_name(args.emit_lean, "GemmCapture")
        digest = hashlib.sha256(raw).hexdigest()
        reason, source = declarations(slabs, name, digest, init)
        check_module(
            source,
            ("Warpdrive.MmaWrapReplay", "Warpdrive.MmaBinding", "Warpdrive.MmaObservedPhase"),
            args.emit_lean,
        )
    except (ValueError, OSError, TimeoutExpired) as exc:
        parser.exit(2, f"NOT CERTIFIED: {exc}\n")
    print(
        json.dumps(
            {
                "handoff": "checked_in_model" if reason is None else "refused",
                "reason": reason,
                "ptx_sha256": digest,
                "cta": [*CTA, 0],
                "shape_mnk": [160, 288, 256],
                "dynamic_smem_base": ROOT,
                "init_counts": init.counts,
                "turns": evidence(slabs),
                "scope": "Conditional A/B lifetime on reached operations. Host tensor maps/ABI, initialization and virgin EMPTY, well-defined uniform retries, and PTX completion/ordering laws are premises. No progress or numerical claim.",
            }
        )
    )
    if reason is not None:
        parser.exit(1)


if __name__ == "__main__":
    main()
