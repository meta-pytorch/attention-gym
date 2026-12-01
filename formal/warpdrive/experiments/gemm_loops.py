"""Replay the AB role slice of the captured default Gemm for one CTA of the 2×2 grid.

This is a closed, line-oriented dialect for BB542 up to (not including) BB570.
The caller must authenticate the module outside that cut, including its only entry,
exit blocks, live-ins and register declarations. The two logs are *program* orders,
not a schedule of the two warps. A logged wait is conditional on a successful poll:
the exact private retry island can stutter on false but cannot exit on false. This
assumes defined PTX execution (in particular, the annotated bra.uni is uniform).
Neither progress nor the generation observed by a successful wait is inferred here.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum, auto

from .ptx_types import TMA
from .reuse import require, signed

START = "$L__BB0_542:\n"
STOP = "$L__BB0_570:\n"
FULL_MASK = (1 << 32) - 1
ARM = "mbarrier.arrive.expect_tx.shared.b64"
MMA = "tcgen05.mma.cta_group::1.kind::f16.collector::a::discard"
COMMIT = "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64"
FENCE = "tcgen05.fence::after_thread_sync"


@dataclass(frozen=True)
class LoopEvent:
    """Concrete operands. `elected` denotes the leader of this warp's full membermask."""

    kind: str
    line: int
    warp: int
    elected: bool
    args: tuple[int, ...]


@dataclass(frozen=True)
class Branch:
    """Reached outer branch; taken by all lanes, no lanes, or just nonleaders."""

    line: int
    warp: int
    target: str
    taken_by: str


@dataclass(frozen=True)
class LoopTrace:
    """Per-role events and control decisions; line numbers refer to the supplied PTX."""

    producer: tuple[LoopEvent, ...]
    consumer: tuple[LoopEvent, ...]
    branches: tuple[Branch, ...]


@dataclass(frozen=True)
class _Instruction:
    op: str
    args: tuple[str, ...]
    line: int


# Each pattern consumes an entire operand list. No generic predication, indirect
# branches, special registers or partial-operand parsing. Vector order is significant.
_R = r"(%r[0-9]{1,4})"
_D = r"(%rd[0-9]{1,3})"
_P = r"(%p[0-9]{1,3})"
_X = r"(%r[0-9]{1,4}|-?[0-9]{1,10})"
_Y = r"(%rd[0-9]{1,3}|[0-9]{1,20})"
_L = r"(\$L__BB0_[0-9]{1,3})"
_V = r"(%r[0-9]{1,4}|_)"
_ARITH = {
    **dict.fromkeys(("add.s32", "shl.b32", "and.b32", "xor.b32", "or.b32"), f"{_R}, {_X}, {_X}"),
    **dict.fromkeys(
        ("setp.ne.b32", "setp.eq.b32", "setp.ge.s32", "setp.lt.s32"), f"{_P}, {_X}, {_X}"
    ),
    "or.pred": f"{_P}, {_P}, {_P}",
    "mad.lo.s32": f"{_R}, {_X}, {_X}, {_X}",
    "neg.s32": f"{_R}, {_X}",
    "selp.b32": f"{_R}, {_X}, {_X}, {_P}",
    "or.b64": f"{_D}, {_Y}, {_Y}",
    "mov.b32": f"{_R}, {_X}",
    "mov.pred": rf"{_P}, (0|-1)",
    "mov.u32": rf"{_R}, (%ctaid\.z)",
    "cvta.param.u64": f"{_D}, {_D}",
    "ld.shared.b32": rf"{_R}, \[{_R}\]",
}
_SIGNATURES = {
    **_ARITH,
    "pack": rf"{_D}, \{{{_R}, {_R}\}}",
    "unpack": rf"\{{{_V}, {_V}\}}, {_D}",
    "mov.b64": f"{_D}, {_Y}",
    "setmaxnreg.dec.sync.aligned.u32": "48",
    "elect.sync": rf"{_R}\|{_P}, -1",
    "not.pred": f"{_P}, {_P}",
    "bra.uni": _L,
    "bra": _L,
    FENCE: "",
    ARM: rf"{_D}, \[{_R}\], {_R}",
    TMA: rf"\[{_R}\+([0-9]{{1,10}})\], \[{_D}, \{{{_R}, {_R}\}}\], \[{_R}\], {_D}",
    MMA: rf"\[{_R}\], {_D}, {_D}, {_R}, \{{{_R}, {_R}, {_R}, {_R}\}}, {_P}",
    COMMIT: rf"\[{_R}\]",
}
_EXITS = {"$L__BB0_570", "$L__BB0_571"}
_ISSUES = {ARM, TMA, MMA, COMMIT}


def _parse(text: str) -> tuple[list[_Instruction], dict[str, int]]:
    require(len(text) <= 256 * 1024 and text.isascii(), "outside bounded ASCII GEMM profile")
    require(text.count(START) == text.count(STOP) == 1, "ambiguous GEMM role cut")
    before, _, tail = text.partition(START)
    body, end, _ = tail.partition(STOP)
    require(before.endswith("\n") and end and body.endswith("\n"), "invalid GEMM role cut")
    # Only spaces/tabs are lexical whitespace inside a line, and only the compiler's
    # two known line comments occur here. In particular do not strip arbitrary suffixes.
    lines = [
        (line, re.sub(r"[ \t]+", " ", raw.strip(" \t")))
        for line, raw in enumerate(body.split("\n"), before.count("\n") + 2)
        if raw.strip(" \t") not in {"", "// begin inline asm", "// end inline asm"}
    ]
    require(len(lines) <= 320, "GEMM role slice exceeds bounded instruction profile")
    code: list[_Instruction] = []
    labels: dict[str, int] = {}
    i = 0
    while i < len(lines):
        line, s = lines[i]
        i += 1
        if s == "{":
            island = [s for _, s in lines[i : i + 7]]
            require(
                len(island) == 7
                and island[:2] == [".reg .pred P1;", "LAB_WAIT:"]
                and island[3:] == ["@P1 bra.uni DONE;", "bra.uni LAB_WAIT;", "DONE:", "}"],
                f"line {line}: false must retry and only true may leave the wait island",
            )
            poll = re.fullmatch(
                rf"mbarrier\.try_wait\.parity\.shared\.b64 P1, \[{_R}\], {_R}, 10000000;",
                island[2],
            )
            require(poll is not None, f"line {line}: unsupported try_wait")
            code.append(_Instruction("wait", poll.groups(), lines[i + 2][0]))
            i += 7
            continue
        if label := re.fullmatch(_L + ":", s):
            name = label[1]
            require(
                name not in labels and 543 <= int(name.rsplit("_", 1)[1]) <= 569,
                f"line {line}: duplicate/reserved label {name}",
            )
            labels[name] = len(code)
            continue
        if s == '.pragma "nounroll";':
            code.append(_Instruction("nounroll", (), line))
            continue
        require(s.endswith(";"), f"line {line}: incomplete PTX instruction")
        op, _, operands = s[:-1].partition(" ")
        require(op not in {"pack", "unpack"}, f"line {line}: expected mov.b64")
        if op == "mov.b64" and "{" in operands:
            op = "unpack" if operands.startswith("{") else "pack"
        if op.startswith("@"):
            guard = re.fullmatch("@" + _P, op)
            target = re.fullmatch("bra " + _L, operands)
            require(
                guard is not None and target is not None, f"line {line}: unsupported predication"
            )
            args = guard[1], target[1]
            op = "branch"
        else:
            pattern = _SIGNATURES.get(op)
            m = re.fullmatch(pattern, operands) if pattern is not None else None
            require(m is not None, f"line {line}: unsupported instruction {s}")
            args = m.groups()
        for arg in args:
            if re.fullmatch(r"-?[0-9]+", arg):
                width = 64 if op in ("mov.b64", "or.b64") else 32
                require(
                    str(int(arg)) == arg and -(1 << (width - 1)) <= int(arg) < 1 << width,
                    f"line {line}: not a supported decimal {width}-bit literal: {arg}",
                )
            if reg := re.fullmatch(r"%(rd|r|p)([0-9]+)", arg):
                number = int(reg[2])
                require(
                    str(number) == reg[2] and number < {"rd": 160, "r": 1060, "p": 828}[reg[1]],
                    f"line {line}: undeclared register {arg}",
                )
        code.append(_Instruction(op, args, line))
    for ins in code:
        if ins.op in ("branch", "bra", "bra.uni"):
            require(ins.args[-1] in labels.keys() | _EXITS, f"line {ins.line}: unknown target")
    return code, labels


class _Opaque(Enum):
    PARAM1 = auto()
    PARAM3 = auto()
    MAP1 = auto()
    MAP3 = auto()
    TMEM = auto()


class _Warp:
    def __init__(self, warp: int, slabs: int, root: int, cta: tuple[int, int]):
        self.warp = warp
        self.root = root
        # Entry bindings from the fixed prologue, with the default host sign flags
        # and output disable masks zero. The encoded roots retain address bits 10..17.
        self.regs: dict[str, int | _Opaque] = {
            "%r1": root,
            "%r2": cta[0],
            "%r3": cta[1],
            "%r6": warp,
            "%r8": root + 64,
            "%r9": root + 48,
            "%r10": slabs,
            "%r163": 2,
            "%r164": 2,
            "%r165": 4,
            "%r1051": cta[0],
            "%r1052": cta[1],
            "%rd1": ((root + 1024) >> 4) & 16320,
            "%rd2": ((root + 50176) >> 4) & 16320,
            "%rd4": _Opaque.PARAM1,
            "%rd5": _Opaque.PARAM3,
            "%rd8": 0,
            "%rd9": 0,
            "%p2": 0,
            "%p3": 0,
            "%ctaid.z": 0,
        }
        self.events: list[LoopEvent] = []
        self.branches: list[Branch] = []
        self.budget_sites: list[int] = []

    def value(self, operand: str) -> int | _Opaque:
        if operand.startswith("%"):
            require(operand in self.regs, f"uninitialized or lane-dependent register {operand}")
            return self.regs[operand]
        return int(operand)

    def number(self, operand: str) -> int:
        value = self.value(operand)
        require(isinstance(value, int), f"opaque {value} used as an integer")
        return value

    def instruction(self, ins: _Instruction, elected: bool) -> tuple[str, ...]:
        op, a = ins.op, ins.args
        require(
            op in _ARITH or op in {"pack", "unpack", "mov.b64"} or (op in _ISSUES) == elected,
            f"line {ins.line}: invalid election scope for {op}",
        )
        n = self.number

        def event(kind: str, *args: int) -> None:
            self.events.append(LoopEvent(kind, ins.line, self.warp, elected, args))

        match op:
            case "nounroll":
                return ()
            case "setmaxnreg.dec.sync.aligned.u32":
                self.budget_sites.append(ins.line)
                return ()
            case "wait":
                addr, phase = map(n, a)
                require(phase in (0, 1), f"line {ins.line}: unsupported wait parity {phase}")
                event("wait", addr - self.root, phase)
                return ()
            case _ if op == FENCE:
                event("fence")
                return ()
            case _ if op == ARM:
                event("arm", n(a[1]) - self.root, n(a[2]))
                # Barrier state token is opaque; this profile does not consume it.
                self.regs.pop(a[0], None)
                return (a[0],)
            case _ if op == TMA:
                param = {_Opaque.MAP1: 1, _Opaque.MAP3: 3}.get(self.value(a[2]))
                require(
                    param is not None and n(a[6]) == 0,
                    f"line {ins.line}: unexpected tensor map or cache hint",
                )
                dest = (n(a[0]) + n(a[1])) & FULL_MASK
                coords = (signed(n(arg), 32) for arg in a[3:5])
                event("tma", param, dest - self.root, n(a[5]) - self.root, *coords)
                return ()
            case _ if op == MMA:
                require(
                    self.value(a[0]) == _Opaque.TMEM and not any(map(n, a[4:8])),
                    f"line {ins.line}: unexpected accumulator destination or disabled lanes",
                )
                event("mma", n(a[1]), n(a[2]), n(a[3]), n(a[8]))
                return ()
            case _ if op == COMMIT:
                event("commit", n(a[0]) - self.root)
                return ()
            case "unpack":
                word = n(a[2])
                require(a[0] != a[1], f"line {ins.line}: duplicate unpack destinations")
                for i, dst in enumerate(a[:2]):
                    if dst != "_":
                        self.regs[dst] = (word >> (32 * i)) & FULL_MASK
                return a[:2]
            case "ld.shared.b32":
                require(
                    n(a[1]) == self.root + 64, f"line {ins.line}: not the TMEM allocation slot"
                )
                value = _Opaque.TMEM
            case "cvta.param.u64":
                value = {_Opaque.PARAM1: _Opaque.MAP1, _Opaque.PARAM3: _Opaque.MAP3}.get(
                    self.value(a[1])
                )
                require(
                    value is not None, f"line {ins.line}: missing tensor-map parameter provenance"
                )
            case "mov.b32" | "mov.b64" | "mov.u32":
                value = self.value(a[1])
            case "mov.pred":
                value = int(n(a[1]) != 0)
            case "pack":
                value = n(a[1]) | (n(a[2]) << 32)
            case "neg.s32":
                value = -n(a[1])
            case "add.s32":
                value = n(a[1]) + n(a[2])
            case "mad.lo.s32":
                value = n(a[1]) * n(a[2]) + n(a[3])
            case "shl.b32":
                shift = n(a[2]) & FULL_MASK
                value = (n(a[1]) << shift) if shift < 32 else 0
            case "and.b32":
                value = n(a[1]) & n(a[2])
            case "or.b32" | "or.b64" | "or.pred":
                value = n(a[1]) | n(a[2])
            case "xor.b32":
                value = n(a[1]) ^ n(a[2])
            case "selp.b32":
                value = self.value(a[1] if n(a[3]) else a[2])
            case "setp.eq.b32" | "setp.ne.b32" | "setp.lt.s32" | "setp.ge.s32":
                x, y = (signed(n(arg) & FULL_MASK, 32) for arg in a[1:])
                value = int(
                    {
                        "setp.eq.b32": x == y,
                        "setp.ne.b32": x != y,
                        "setp.lt.s32": x < y,
                        "setp.ge.s32": x >= y,
                    }[op]
                )
            case _:
                raise ValueError(f"line {ins.line}: unsupported effect {op}")
        width = 64 if a[0].startswith("%rd") else 32
        self.regs[a[0]] = value % (1 << width) if isinstance(value, int) else value
        return (a[0],)

    def run(self, code: list[_Instruction], labels: dict[str, int], seen: set[int]) -> str:
        # Only elections can diverge. The skip must rejoin at the very next label,
        # after straight-line leader-only code. Invalidate *all* lane-dependent
        # results there; a later branch/election cannot depend on mixed lane state.
        pc = 0
        for _ in range(8192):
            require(0 <= pc < len(code), "control fell out of the GEMM role slice")
            ins = code[pc]
            seen.add(pc)
            if ins.op == "elect.sync":
                require(pc + 2 < len(code), f"line {ins.line}: incomplete election")
                negate, skip = code[pc + 1 : pc + 3]
                require(
                    negate.op == "not.pred"
                    and negate.args[1] == ins.args[1]
                    and skip.op == "branch"
                    and skip.args[0] == negate.args[0],
                    f"line {ins.line}: not a branch on this election's nonleader predicate",
                )
                target = skip.args[1]
                stop = labels.get(target, len(code) if target == "$L__BB0_570" else -1)
                require(
                    stop > pc + 3 and not any(pc < loc < stop for loc in labels.values()),
                    f"line {ins.line}: side entry/exit in elected block",
                )
                seen.update(range(pc + 1, stop))
                self.branches.append(Branch(skip.line, self.warp, target, "nonleaders"))
                writes = {*ins.args, negate.args[0]}
                for reg in writes:
                    self.regs.pop(reg, None)
                for sub in code[pc + 3 : stop]:
                    writes.update(self.instruction(sub, True))
                for reg in writes:
                    self.regs.pop(reg, None)
                if target in _EXITS:
                    return target
                pc = stop
            elif ins.op in ("branch", "bra", "bra.uni"):
                taken = ins.op != "branch" or bool(self.number(ins.args[0]))
                target = ins.args[-1]
                self.branches.append(
                    Branch(ins.line, self.warp, target, "all" if taken else "none")
                )
                if taken and target in _EXITS:
                    return target
                pc = labels[target] if taken else pc + 1
            else:
                self.instruction(ins, False)
                pc += 1
        raise ValueError("GEMM loop exceeded bounded instruction budget")


def extract_loops(
    text: str, slabs: int = 4, *, root: int = 0, cta: tuple[int, int] = (0, 0)
) -> LoopTrace:
    """Evaluate 1..8 slabs for one (x, y, 0) CTA. `root` is its dynamic SMEM address.

    SMEM addresses in the log are byte offsets from `root`, **except** the two MMA
    descriptors, which are the actual encoded 64-bit words with absolute starts.

    `wait` = (shared byte address, parity), `arm` = (address, bytes), `tma` =
    (map parameter number, destination, completion address, K coordinate, M/N
    coordinate), `mma` = (A descriptor, B descriptor, instruction descriptor,
    accumulate), `commit` = (address,). ACC and AB use the same commit opcode;
    distinguish them by their actual target and position, not by the mnemonic.
    """
    require(type(slabs) is int and 1 <= slabs <= 8, "requires 1..8 concrete K slabs")
    require(
        type(root) is int and root >= 0 and root % 1024 == 0 and root + 148480 <= 1 << 18,
        "requires aligned GEMM arena in the 18-bit SMEM address field",
    )
    require(
        type(cta) is tuple and len(cta) == 2 and all(type(i) is int and i in (0, 1) for i in cta),
        "requires a CTA from the 2x2 output grid",
    )
    code, labels = _parse(text)
    seen: set[int] = set()
    roles = [_Warp(warp, slabs, root, cta) for warp in range(8)]
    for role in roles:
        exit_label = role.run(code, labels, seen)
        expected = "$L__BB0_570" if role.warp == 5 else "$L__BB0_571"
        require(
            exit_label == expected, f"warp {role.warp} reached wrong teardown exit {exit_label}"
        )
        require(role.warp in (4, 5) or not role.events, f"unexpected effect on warp {role.warp}")
    budget = roles[4].budget_sites
    require(
        len(budget) == 1
        and all(role.budget_sites == (budget if role.warp >= 4 else []) for role in roles),
        "register budget change must run once on its aligned warpgroup",
    )
    # With exactly one trip the producer's taken exit bypasses the following
    # unconditional backedge on every visit. Do not exempt its surrounding block.
    unseen = [(ins.op, ins.args) for i, ins in enumerate(code) if i not in seen]
    require(
        not unseen or (slabs == 1 and unseen == [("bra.uni", ("$L__BB0_547",))]),
        "unreached code in GEMM role slice",
    )
    return LoopTrace(
        tuple(roles[4].events),
        tuple(roles[5].events),
        tuple(b for role in roles for b in role.branches),
    )
