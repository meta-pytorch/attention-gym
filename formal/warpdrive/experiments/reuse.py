"""Check the emitted effects of a two-stage CTA-local TMA→Threads ring for a concrete launch.

This is a small translation validator, not a general PTX interpreter. It explores all
per-lane elections and branches compatible with known 32/64-bit register values. A
successful wait has its acquire semantics; any number of failed pure retries stutters.
An unknown value cannot become an address. Offsets and use intervals come from PTX,
not h.view() annotations. The PTX front end and this interpreter are trusted code.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from pathlib import Path

from .lean_certificate import check_module, module_name
from .ptx_program import Instr, Program
from .ptx_types import TMA, check_types


class NotCertified(ValueError):
    """The profile is unsupported or its effect stream violates the handoff contract."""


def require(condition: bool, reason: str) -> None:
    if not condition:
        raise NotCertified(reason)


@dataclass(frozen=True)
class Binding:
    """Host ABI, not a kernel/protocol identity. Descriptor schema/lifetime is external."""

    roles: tuple[str, ...]


# Only the host ABI is manually supplied per user. Pointer/scalar sizes and load
# widths are validated; unused CuTe tensor metadata cannot serve as a pointer.
BINDINGS = {
    "toy": Binding(("descriptor", "coordinates", "src", "out", "n", "tiles", "delay")),
    "interior": Binding(("descriptor", "coordinates", "out", "n")),
}
_LAYOUT = {
    "descriptor": ("b8", 128, 64),
    "coordinates": ("b8", 4, 4),
    "src": ("b8", 16, 8),
    "out": ("b8", 16, 8),
    "n": ("u32", 4, 4),
    "tiles": ("u32", 4, 4),
    "delay": ("u64", 8, 8),
}


@dataclass(frozen=True)
class Pointer:
    space: str
    offset: int = 0


Value = int | Pointer | None  # None is an arbitrary *defined*, non-pointer value.


def signed(x: int, width: int) -> int:
    return (x ^ (1 << (width - 1))) - (1 << (width - 1))


def add(x: Value, y: Value, width: int) -> Value:
    if isinstance(x, Pointer) or isinstance(y, Pointer):
        ptr, off = (x, y) if isinstance(x, Pointer) else (y, x)
        require(isinstance(off, int), "unsupported pointer arithmetic")
        return Pointer(ptr.space, ptr.offset + signed(off, width))
    return None if x is None or y is None else (x + y) % (1 << width)


def arith(op: str, x: Value, y: Value) -> Value:
    w = 64 if op.endswith("64") else 32
    if op.startswith("add."):
        return add(x, y, w)
    require(not isinstance(x, Pointer) and not isinstance(y, Pointer), "pointer used as scalar")
    if x is None or y is None:
        return None
    match op:
        case "shl.b32":
            return (x << y) % 2**32 if y < 32 else 0
        case "shr.u32":
            return x >> y if y < 32 else 0
        case "xor.b32":
            return x ^ y
        case "or.pred":
            return x | y
        case "mul.wide.u32":
            return x * y
        case "sub.s64":
            return (x - y) % 2**64
        case "rem.s32":
            # Only nonnegative source coordinates and positive divisors in the profile.
            require(x < 2**31 and 0 < y < 2**31, "unsupported signed remainder")
            return x % y
        case "setp.eq.b32":
            return int(x == y)
        case "setp.ne.b32":
            return int(x != y)
        case "setp.gt.u32":
            return int(x > y)
        case "setp.lt.s32" | "setp.lt.s64":
            return int(signed(x, w) < signed(y, w))
    raise NotCertified(f"unsupported arithmetic {op}")


@dataclass(frozen=True)
class Cursor:
    """The expected handoff events of a lane; the current tile's reads are discovered."""

    index: int = 0
    reads: tuple[int, ...] = ()


def contract(tid: int, n: int, *, track_stores: bool = False) -> list[tuple[str, int]]:
    events = []
    if tid < 2:
        events += [("initFull", tid), ("initEmpty", tid)]
    events += [("initFence", 0), ("bar", 0)]
    for tile in range(n):
        if tid < 32:
            if tile >= 2:
                events.append(("empty", tile))
            events += [("electArm", tile), ("arm", tile), ("electCopy", tile), ("copy", tile)]
        else:
            events.append(("full", tile))
            if track_stores and tid == 32:
                events.append(("store", tile))
            events += [("fence", tile), ("return", tile)]
    return events + [("exit", n)]


@dataclass
class Explorer:
    program: Program
    args: dict[tuple[str, str], Value]
    descriptor: str
    n: int
    source_tiles: int
    footprints: set[tuple[int, ...]]
    read_prefixes: set[tuple[int, ...]]
    collectives: dict[tuple[str, int], int]
    sources: dict[int, set[int]]  # producer lap -> row // 64 of every admitted TMA issue
    stores: dict[int, int] | None  # optional reader lap -> unique output slot

    def lane(self, tid: int, entry: int, registers: dict[str, Value]) -> None:
        program = self.program
        spec = contract(tid, self.n, track_stores=self.stores is not None)
        work = []
        states = {}
        previous: list[list[int]] = []
        exits: set[int] = set()

        def enqueue(pc: int, regs: dict[str, Value], cur: Cursor) -> int:
            # Only semantically dead registers may be forgotten at a CFG join.
            key = (pc, cur, tuple((r, regs[r]) for r in program.live_in[pc] if r in regs))
            if key not in states:
                require(len(states) < 250_000, "path budget exceeded; not certified")
                states[key] = len(previous)
                work.append((states[key], pc, regs, cur))
                previous.append([])
            return states[key]

        enqueue(entry, registers, Cursor())
        while work:
            state, pc, regs, cur = work.pop()
            ins = program.code[pc]
            try:
                for target, values, next_cur in self.step(pc, regs, cur, tid, spec):
                    if target < 0:
                        exits.add(state)
                    else:
                        previous[enqueue(target, values, next_cur)].append(state)
            except (ValueError, TypeError, KeyError, IndexError) as exc:
                raise NotCertified(
                    f"PTX line {ins.line}, thread {tid}, {spec[cur.index]}: {exc}"
                ) from exc
        # Reject an election winner that can only spin forever even if some
        # other branch reaches ret. A possible continuation is not fairness.
        live = set(exits)
        todo = deque(exits)
        while todo:
            for pred in previous[todo.popleft()]:
                if pred not in live:
                    live.add(pred)
                    todo.append(pred)
        require(len(live) == len(states), f"no admitted continuation on a path of thread {tid}")

    def step(
        self, pc: int, regs: dict[str, Value], cur: Cursor, tid: int, spec: list[tuple[str, int]]
    ) -> Iterator[tuple[int, dict[str, Value], Cursor]]:
        ins = self.program.code[pc]
        if ins.guard:
            g, expected = ins.guard
            require(g in regs, f"undefined guard {g}")
            pred = regs[g]
            require(pred in (None, 0, 1), "non-predicate guard")
            if pred is None or bool(pred) != expected:
                yield pc + 1, regs, cur
            if pred is not None and bool(pred) != expected:
                return
        regs = regs.copy()
        op, a = ins.op, ins.args
        kind, tile = spec[cur.index]
        stage = tile % 2

        def take(name: str) -> None:
            nonlocal cur
            require(kind == name, f"expected {kind} for tile {tile}, saw {name}")
            cur = replace(cur, index=cur.index + 1)

        def value(s: str) -> Value:
            return operand(s, regs, tid, self.program.shared, self.descriptor)

        def pointer(s: str, space: str) -> int:
            ptr = address(s, value)
            require(
                isinstance(ptr, Pointer) and ptr.space == space,
                f"not a {space} address: {s}",
            )
            return ptr.offset

        def site(name: str) -> None:
            prev = self.collectives.setdefault((name, tile), pc)
            require(prev == pc, f"lanes disagree on collective {name} site")

        if op == "ret":
            take("exit")
            yield -1, regs, cur
            return
        if op == "bra":
            yield ins.target, regs, cur
            return
        if op == "elect.sync":
            require(a[1] == "-1" and kind in ("electArm", "electCopy"), "unexpected election")
            site(kind)
            winner, pred = a[0].split("|")
            take(kind)
            # The unselected path must issue nothing; the selected path must
            # execute exactly one arm/copy before the next collective.
            for won in (False, True):
                branch = dict(regs)
                branch[winner] = tid % 32 if won else None
                branch[pred] = int(won)
                yield pc + 1, branch, replace(cur, index=cur.index + int(not won))
            return
        if op == "wait":
            require(
                kind in ("empty", "full"),
                f"unexpected wait during {kind} (first-use or duplicate)",
            )
            require(
                pointer(a[0], "smem") == 8 * stage + (16 if kind == "empty" else 0),
                "wrong wait barrier",
            )
            require(
                value(a[1]) == ((tile // 2) % 2) ^ int(kind == "empty"),
                "wrong wait parity",
            )
            take(kind)
        elif op == "mbarrier.init.shared.b64":
            require(
                kind in ("initFull", "initEmpty")
                and pointer(a[0], "smem") == 8 * tile + (16 if kind == "initEmpty" else 0)
                and value(a[1]) == (32 if kind == "initEmpty" else 1),
                "wrong barrier initialization",
            )
            take(kind)
        elif op == "fence.mbarrier_init.release.cluster":
            take("initFence")
        elif op == "bar.sync":
            require(a[0] == "0", "unexpected barrier id")
            site("bar")
            take("bar")
        elif op == "mbarrier.arrive.expect_tx.shared.b64":
            take("arm")
            require(
                pointer(a[1], "smem") == 8 * stage and value(a[2]) == 8192,
                "wrong FULL arm/address or byte count",
            )
            regs[a[0]] = None
        elif op == TMA:
            take("copy")
            source = re.fullmatch(r"\[(%\w+),\{([^,]+),([^,}]+)\}\]", a[1])
            require(
                source is not None and value(source[1]) == Pointer("map"),
                "undeclared tensor map",
            )
            x, y = value(source[2]), value(source[3])
            require(isinstance(y, int), "unknown TMA source coordinate")
            require(
                x == 0 and 0 <= y < 2**31 and y % 64 == 0 and y // 64 < self.source_tiles,
                "out-of-domain TMA box",
            )
            require(
                pointer(a[0], "smem") == 128 + 8192 * stage and pointer(a[2], "smem") == 8 * stage,
                "wrong copy stage/FULL",
            )
            require(value(a[3]) == 0, "unsupported cache hint")
            self.sources.setdefault(tile, set()).add(y // 64)
        elif op == "ld.shared.b16":
            require(
                tid == 32 and kind in ("store", "fence"),
                "shared read outside acquired reader lease",
            )
            require(self.stores is None or kind == "store", "payload load follows output store")
            offset = pointer(a[1], "smem") - 128 - stage * 8192
            require(
                0 <= offset < 8192 and offset % 2 == 0,
                f"read outside held stage or unaligned: {offset}",
            )
            require(len(cur.reads) < 128, "reader effect budget exceeded")
            cur = replace(cur, reads=cur.reads + (offset // 2,))
            self.read_prefixes.add(cur.reads)
            regs[a[0]] = None
        elif op == "fence.proxy.async.shared::cta":
            take("fence")
            if tid == 32:
                self.footprints.add(cur.reads)
            cur = replace(cur, reads=())
        elif op == "mbarrier.arrive.shared.b64":
            take("return")
            require(
                pointer(a[1], "smem") == 16 + stage * 8 and value(a[2]) == 1,
                "wrong EMPTY ticket/address",
            )
            regs[a[0]] = None
        elif op == "st.global.b32":
            out = pointer(a[0], "out")
            require(
                tid == 32 and 0 <= out < 4 * self.n and out % 4 == 0,
                "store outside private output",
            )
            value(a[1])
            if self.stores is not None:
                take("store")
                require(bool(cur.reads), "output store precedes payload load")
                slot = out // 4
                require(
                    self.stores.setdefault(tile, slot) == slot,
                    f"output slot of lap {tile} depends on the path",
                )
        else:
            scalar(ins, regs, tid, self)
        yield pc + 1, regs, cur


def operand(s: str, regs: dict[str, Value], tid: int, shared: str, descriptor: str) -> Value:
    if s == shared:
        return Pointer("smem")
    if s == descriptor:
        return Pointer("param")
    if s == "%tid.x":
        return tid
    if s == "%laneid":
        return tid % 32
    if s == "%clock64":
        return None
    if s in regs:
        return regs[s]
    if re.fullmatch(r"-?(?:0|[1-9]\d*)", s):
        return int(s)
    if re.fullmatch(r"0f[0-9A-Fa-f]{8}", s):
        return None
    raise NotCertified(f"undefined or unsupported operand {s}")


def address(s: str, value: Callable[[str], Value]) -> Pointer:
    m = re.fullmatch(r"\[(%\w+)(?:\+([0-9]+))?\]", s)
    require(m is not None, f"unsupported address {s}")
    base = value(m[1])
    require(isinstance(base, Pointer), f"address has no provenance: {s}")
    return Pointer(base.space, base.offset + int(m[2] or 0))


def scalar(ins: Instr, regs: dict[str, Value], tid: int, e: Explorer) -> None:
    op, a = ins.op, ins.args

    def val(s: str) -> Value:
        return operand(s, regs, tid, e.program.shared, e.descriptor)

    if op in ("ld.param.b64", "ld.param.b32"):
        require(a[1].startswith("[") and a[1].endswith("]"), "bad parameter address")
        v = e.args[op, a[1][1:-1]]
    elif op == "shfl.sync.idx.b32":
        raise NotCertified("warp shuffle outside converged entry prefix")
    elif op in ("mov.b64", "mov.b32", "mov.u32", "mov.u64", "mov.pred"):
        v = val(a[1])
    elif op == "cvta.param.u64":
        require(val(a[1]) == Pointer("param"), "invalid tensor-map pointer")
        v = Pointer("map")
    elif op in ("cvt.f32.bf16", "sub.rn.f32.bf16", "fma.rn.f32"):
        for operand_text in a[1:]:
            require(
                not isinstance(val(operand_text), Pointer), "address in floating-point arithmetic"
            )
        v = None
    elif op == "neg.s32":
        x = val(a[1])
        v = None if x is None else (-x) % 2**32
    elif op == "not.pred":
        x = val(a[1])
        v = None if x is None else 1 - x
    elif op == "selp.b32":
        x, y, g = map(val, a[1:])
        v = x if g == 1 or x == y else y if g == 0 else None
    else:
        v = arith(op, val(a[1]), val(a[2]))
    regs[a[0]] = v


@dataclass(frozen=True)
class Uses:
    """What the emitted code of one bounded launch uses of the ring, by logical lap.

    ``reads`` is the ordered BF16 index list every reader lap loads from its stage.
    ``source_items[lap]`` is the TMA source row // 64 of producer lap ``lap``, computed
    from the PTX coordinate operand. A declared ``params.src[None, i]`` is never
    consulted: an in-bounds but wrong row is reported as the row it is.

    The explorer runs each lane alone and forks every election both ways, although
    exactly one lane wins a real election. The rows collected for a lap therefore
    over-approximate the rows a reached issue may request under the supported
    semantics. A single collected row covers all explored alternatives. When a
    predicate is unknown, repeated branches may lose their correlation: a path
    need not be feasible even for one lane. We do not prove that a particular
    election, issue, consumer load, or terminating joint execution occurs.

    The claim stops at source selection: box (0, 64 * item) of the caller's opaque
    tensor map is requested into stage ``lap % 2``. It says nothing about what the
    descriptor maps that box to, the bytes delivered, the output address, or the
    values the kernel computes.
    """

    reads: tuple[int, ...]
    source_items: tuple[int, ...]


def analyze(text: str, abi: Binding, n: int, source_tiles: int) -> tuple[int, ...]:
    """Return the ordered static BF16 indices for every reader lap of this launch.

    Synchronization and footprint only: any in-domain TMA box is accepted, even one
    that differs between paths. Use ``analyze_uses`` to learn which rows are loaded.
    """
    return _explore(text, abi, n, source_tiles)[0]


def analyze_uses(text: str, abi: Binding, n: int, source_tiles: int) -> Uses:
    """Admit as ``analyze`` does and require one emitted source row per producer lap."""
    reads, sources = _explore(text, abi, n, source_tiles)
    items = []
    for lap in range(n):
        rows = sorted(sources.get(lap, ()))
        require(bool(rows), f"no TMA issue explored for lap {lap}")
        require(
            len(rows) == 1,
            f"TMA source item of lap {lap} depends on the path or elected lane: {rows}",
        )
        items += rows
    return Uses(reads, tuple(items))


@dataclass(frozen=True)
class StoreUses:
    """Common BF16 load footprint and the FP32 output slot for each logical reader turn."""

    reads: tuple[int, ...]
    output_slots: tuple[int, ...]


def analyze_stores(text: str, abi: Binding, n: int, source_tiles: int) -> StoreUses:
    """Require one lane-32 store per completed turn, after its loads and before its fence.

    The store is an event in the per-path contract, not a count of distinct addresses.
    Every reached store for a turn must agree on its slot. This does not guarantee any
    turn completes, different turns use different slots, or which value a store writes.
    """
    stores: dict[int, int] = {}
    reads, _ = _explore(text, abi, n, source_tiles, stores=stores)
    return StoreUses(reads, tuple(stores[lap] for lap in range(n)))


def _explore(
    text: str, abi: Binding, n: int, source_tiles: int, *, stores: dict[int, int] | None = None
) -> tuple[tuple[int, ...], dict[int, set[int]]]:
    require(
        0 < n <= 32 and 0 < source_tiles < 2**25, "outside supported positive-trip launch range"
    )
    p = Program.parse(text)
    check_types(p)
    require(p.shared_align >= 128, "insufficient shared alignment")
    require(
        tuple((p.kind, p.size, p.align) for p in p.params) == tuple(_LAYOUT[r] for r in abi.roles),
        "PTX parameters do not match the supplied host ABI",
    )
    bound = {role: param.name for role, param in zip(abi.roles, p.params, strict=True)}
    args = {("ld.param.b64", bound["out"]): Pointer("out"), ("ld.param.b32", bound["n"]): n}
    if "tiles" in bound:
        args["ld.param.b32", bound["tiles"]] = source_tiles
    if "delay" in bound:
        args["ld.param.b64", bound["delay"]] = None  # arbitrary defined 64-bit scalar
    e = Explorer(p, args, bound["descriptor"], n, source_tiles, set(), set(), {}, {}, stores)
    lanes: list[dict[str, Value]] = [{} for _ in range(64)]
    # Interpret converged lane-0 broadcasts in lockstep until the first branch.
    pc = 0
    while pc < len(p.code) and not p.code[pc].guard and p.code[pc].op not in ("bra", "ret"):
        ins = p.code[pc]
        if ins.op == "shfl.sync.idx.b32":
            dst, src, *control = ins.args
            require(control == ["0", "31", "-1"], "unsupported shuffle mask/source lane")
            for w in (0, 32):
                x = lanes[w][src]
                for lane in lanes[w : w + 32]:
                    lane[dst] = x
        else:
            require(
                ins.op
                in {
                    "mov.b64",
                    "ld.param.b64",
                    "ld.param.b32",
                    "mov.b32",
                    "mov.u32",
                    "shr.u32",
                    "setp.ne.b32",
                },
                "unsupported entry prologue",
            )
            for tid, regs in enumerate(lanes):
                scalar(ins, regs, tid, e)
        pc += 1
    for tid, regs in enumerate(lanes):
        e.lane(tid, pc, regs)
    require(len(e.footprints) == 1, "reader footprint is absent or path dependent")
    reads = next(iter(e.footprints))
    require(bool(reads), "reader consumed no payload")
    require(
        all(reads[: len(prefix)] == prefix for prefix in e.read_prefixes),
        "partial or stalled reader path has a different footprint",
    )
    return reads, e.sources


def lean_instance(
    reads: tuple[int, ...],
    n: int,
    digest: str,
    *,
    namespace: str = "ManagedUse",
    launch: str = "",
    stores: tuple[int, ...] | None = None,
) -> str:
    """Export the managed handoff separately from any optional client claim.

    Concrete data is the trusted translation of one capture/launch, not a proof of extraction.
    """
    extra_import = "import Warpdrive.OutputUse\n" if stores is not None else ""
    source = f"""-- PTX SHA-256 {digest}; iterations {n}. {launch}
-- Conditional on the supported launch, descriptor, PTX interpretation and extraction.
import Warpdrive.SharedReaderRun
{extra_import}namespace «{namespace}»
open Warpdrive Warpdrive.SharedReader
def iterations : Nat := {n}
def ring := witnessRing 128
def bf16Reads : List Nat := {list(reads)}
theorem handoff {{es t}} (run : Machine.Steps bf16Reads.length Machine.initial es t) :
    OrderedConflicts (scalar ring bf16Reads id)
      (fun a b => Protected bf16Reads true (TmaPhase.slot a.tile) es true (element bf16Reads a) (ring.node a) (ring.node b))
      (fun a => (covers ring bf16Reads a ∧ executed ring es a) ∧ a.tile < iterations) := by
  have all := checkedRun (r := ring) (rd := ⟨bf16Reads, true⟩) (by decide) rfl run
  intro a b ha hb
  exact all a b ha.1 hb.1

-- Non-vacuity of the model, not a progress claim about this launch.
theorem modelWrap : ∃ es state, Machine.Steps bf16Reads.length Machine.initial es state ∧
    .load 0 0 ∈ es ∧ .protocol (.write 2) ∈ es ∧ .load 2 0 ∈ es ∧
    ∀ i, ¬ Protected bf16Reads false 0 es true i ⟨0,.load 0⟩ ⟨1,.write⟩ :=
  mutantAtWrap bf16Reads (by decide)
"""
    if stores is not None:
        source += f"def outputSlots : List Nat := {list(stores)}\n"
        source += "theorem storeCount : outputSlots.length = iterations := by decide\n"
        source += (
            "theorem inBounds : Warpdrive.OutputUse.InBounds iterations outputSlots := by decide\n"
        )
    return source + f"end «{namespace}»\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ptx", type=Path)
    parser.add_argument("--abi", choices=BINDINGS, required=True)
    parser.add_argument("--iterations", type=int, required=True)
    parser.add_argument("--source-tiles", type=int, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check-lean", action="store_true", help="check the primitive theorem (default)"
    )
    mode.add_argument(
        "--extract-only", action="store_true", help="inspect PTX without a Lean verdict"
    )
    parser.add_argument(
        "--with-stores",
        action="store_true",
        help="also extract one FP32 output slot per reader turn for custom claims",
    )
    parser.add_argument(
        "--emit-lean",
        type=Path,
        metavar="FILE.lean",
        help="export a checked, importable certificate to a new file",
    )
    ns = parser.parse_args()
    if ns.extract_only and ns.emit_lean is not None:
        parser.error("--emit-lean requires a checked module; omit --extract-only")
    try:
        namespace = module_name(ns.emit_lean, "ManagedUse")
        raw = ns.ptx.read_bytes()
        text = raw.decode("ascii")
        args = (text, BINDINGS[ns.abi], ns.iterations, ns.source_tiles)
        slots = None
        if ns.with_stores:
            use = analyze_stores(*args)
            reads, slots = use.reads, use.output_slots
        else:
            reads = analyze(*args)
        digest = hashlib.sha256(raw).hexdigest()
        if not ns.extract_only:
            launch = f"ABI {ns.abi}; source tiles {ns.source_tiles}."
            instance = lean_instance(
                reads, ns.iterations, digest, namespace=namespace, launch=launch, stores=slots
            )
            deps = ("Warpdrive.SharedReaderRun",)
            if slots is not None:
                deps += ("Warpdrive.OutputUse",)
            check_module(instance, deps, ns.emit_lean)
    except (
        ValueError,
        OSError,
        KeyError,
        IndexError,
        TypeError,
        subprocess.TimeoutExpired,
    ) as exc:
        parser.exit(1, f"NOT CERTIFIED: {exc}\n")
    report = {
        "iterations": ns.iterations,
        "bf16_reads": reads,
        "scope": "two-stage TMA-to-Threads shared payload for one CTA-local launch",
        "abi": ns.abi,
        "delay": "any" if "delay" in BINDINGS[ns.abi].roles else "not an argument",
        "source_tiles": ns.source_tiles,
        "ptx_sha256": digest,
        "lean_model_checked": not ns.extract_only,
        "handoff": "not_checked" if ns.extract_only else "checked_in_model",
    }
    if slots is not None:
        report["output_slots"] = slots
    print(json.dumps(report))


if __name__ == "__main__":
    main()
