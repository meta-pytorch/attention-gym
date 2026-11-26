"""A closed PTX text frontend for the bounded two-warp launch experiment.

Consume the whole module, not just recognized instructions. The only nested scope in
this dialect is a private try-wait/retry island. ``code`` contracts it to a successful
wait (a safety summary, not a termination claim); ``inventory`` retains both raw PCs.
The executor must validate *every* code PC's opcode, operand types and launch binding
before using ``live_in`` to merge paths. This is not a general PTX assembler.
"""

from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Param:
    name: str
    size: int  # bytes
    align: int  # bytes
    kind: str


@dataclass(frozen=True)
class Instr:
    op: str
    args: tuple[str, ...]
    guard: tuple[str, bool] | None  # (predicate, execute if equal to this value)
    line: int
    target: int | None = None  # PC in this instruction's own listing


@dataclass(frozen=True)
class Program:
    entry: str
    shared: str
    shared_align: int
    params: tuple[Param, ...]
    regs: dict[str, str]
    code: tuple[Instr, ...]
    inventory: tuple[Instr, ...]
    live_in: tuple[frozenset[str], ...]

    @classmethod
    def parse(cls, text: str) -> Program:
        return _Parser(text).module()


# Resource limits apply before allocation/expansion, even for rejected modules. The
# compile fixtures have < 200 instructions and < 100 allocated register names.
_MAX_TEXT = 128 * 1024
_MAX_REGS = 512
_MAX_CODE = 1024
_MAX_PARAM_BYTES = 4096
_NAME = r"[A-Za-z_$][A-Za-z0-9_$]{0,511}"
# Restrict declarations to ordinary NVVM register families: an unknown special
# register (e.g. %envreg0) cannot be reintroduced as mutable storage by declaring it.
_REG_DECL = r"%(?:r[sd]?|p)[0-9]{0,3}"
_REG = r"%[A-Za-z_][A-Za-z0-9_]*"
_OP = r"[a-z][a-z0-9]*(?:(?:\.|::)[a-zA-Z0-9_]+)*"
_UINT = r"(?:0|[1-9][0-9]{0,19})"
_BUILTIN = {"%tid.x", "%laneid", "%clock64"}
_TRY_WAIT = "mbarrier.try_wait.parity.shared.b64"
# A broad word token ensures, e.g., `12xyz` or `.version9.4` is never silently split.
_TOKEN = re.compile(
    r'(?P<skip>[ \t\r\n]+|//[^\r\n]*|/\*[\s\S]*?\*/)|"nounroll"|'
    r"[A-Za-z0-9_%.$]+(?:::[A-Za-z0-9_%.$]+)*|[][;:,(){}<>!@|+\-]"
)


class _Parser:
    def __init__(self, text: str):
        if (
            len(text) > _MAX_TEXT
            or not text.isascii()
            or re.search(r"[\\\x00-\x08\x0b\x0c\x0e-\x1f\x7f]|\r(?!\n)", text)
        ):
            raise ValueError("PTX input outside bounded ASCII text dialect")
        self.tokens: list[tuple[str, int]] = []
        pos, line = 0, 1
        while pos < len(text):
            m = _TOKEN.match(text, pos)
            if not m:
                raise ValueError(f"PTX line {line}: unsupported token at {text[pos : pos + 20]!r}")
            if not m.lastgroup:
                self.tokens.append((m[0], line))
            line += m[0].count("\n")
            pos = m.end()
        self.tokens.append(("", line))
        self.at = 0
        self.symbols: set[str] = set()  # entry, shared symbol, parameters
        self.regs: dict[str, str] = {}
        self.labels: dict[str, tuple[int, int]] = {}  # (code PC, inventory PC)
        self.code: list[Instr] = []
        self.raw: list[Instr] = []
        self.local_names: set[str] = set()

    @property
    def word(self) -> str:
        return self.tokens[self.at][0]

    @property
    def line(self) -> int:
        return self.tokens[self.at][1]

    def error(self, message: str) -> ValueError:
        return ValueError(f"PTX line {self.line}: {message}; found {self.word[:80]!r}")

    def accept(self, value: str) -> bool:
        if self.word == value:
            self.at += 1
            return True
        return False

    def expect(self, *values: str) -> None:
        for value in values:
            if not self.accept(value):
                raise self.error(f"expected {value!r}")

    def match(self, regex: str, what: str) -> str:
        word = self.word
        if not re.fullmatch(regex, word):
            raise self.error(f"expected {what}")
        self.at += 1
        return word

    def count(self, limit: int) -> int:
        n = int(self.match(_UINT, "positive decimal count"))
        if not 0 < n <= limit:
            raise self.error(f"count {n} outside [1, {limit}]")
        return n

    def align(self) -> int:
        n = self.count(1024)
        if n & (n - 1):
            raise self.error(f"alignment {n} is not a power of two")
        return n

    def symbol(self) -> str:
        name = self.match(_NAME, "symbol name")
        if name in self.symbols or name == "_":
            raise self.error(f"invalid or duplicate symbol {name}")
        self.symbols.add(name)
        return name

    def param(self) -> Param:
        self.expect(".param")
        if self.accept(".align"):
            align = self.align()
            self.expect(".b8")
            name = self.symbol()
            self.expect("[")
            size = self.count(_MAX_PARAM_BYTES)
            self.expect("]")
            return Param(name, size, align, "b8")
        kind = self.match(r"\.u(?:32|64)", "scalar .u32/.u64 or aligned .b8 array")[1:]
        size = int(kind[1:]) // 8
        return Param(self.symbol(), size, size, kind)

    def module(self) -> Program:
        self.expect(".version", "9.4", ".target")
        self.match(r"sm_(?:100|103)a", "sm_100a or sm_103a")
        self.expect(".address_size", "64")
        self.expect(".extern", ".shared", ".align")
        align = self.align()
        self.expect(".b8")
        shared = self.symbol()
        self.expect("[", "]", ";")
        self.accept(".visible")
        self.expect(".entry")
        entry = self.symbol()
        self.expect("(")
        params = [self.param()]
        while self.accept(","):
            if len(params) >= 32:
                raise self.error("too many parameters")
            params.append(self.param())
        self.expect(")", ".reqntid", "64", ",", "1", ",", "1", "{")
        while self.accept(".reg"):
            self.declare()
        while not self.accept("}"):
            if len(self.raw) >= _MAX_CODE:
                raise self.error("too many instructions")
            if self.accept(".pragma"):
                self.expect('"nounroll"', ";")
            elif self.accept("{"):
                self.retry()
            elif self.word and self.tokens[self.at + 1][0] == ":":
                name = self.match(_NAME, "label name")
                if name in self.labels or name in self.symbols or name in self.local_names:
                    raise self.error(f"ambiguous label {name}")
                self.expect(":")
                self.labels[name] = len(self.code), len(self.raw)
            else:
                ins = self.instruction()
                self.code.append(ins)
                self.raw.append(ins)
        if self.word:
            raise self.error("text after entry")
        # Do not fabricate an implicit return or allow a branch into the void.
        if not self.code or self.code[-1].op != "ret" or self.code[-1].guard is not None:
            raise self.error("entry must end with unguarded ret")
        if any(pc >= len(self.code) for pc, _ in self.labels.values()):
            raise self.error("trailing label without instruction")
        code = self.resolve(self.code, 0)
        raw = self.resolve(self.raw, 1)
        return Program(
            entry, shared, align, tuple(params), self.regs, code, raw, _live(code, self.regs)
        )

    def declare(self) -> None:
        kind = self.match(r"\.(?:pred|b16|b32|b64)", "register type")[1:]
        name = self.match(_REG_DECL, "ordinary %p/%r/%rs/%rd register")
        if self.accept("<"):
            count = self.count(_MAX_REGS)
            self.expect(">")
            names = [name + str(i) for i in range(count)]
        else:
            names = [name]
        self.expect(";")
        if len(self.regs) + len(names) > _MAX_REGS:
            raise self.error("too many registers")
        for reg in names:
            if reg in self.regs:
                raise self.error(f"duplicate register {reg}")
            self.regs[reg] = kind

    def atom(self) -> str:
        word = self.word
        if word in self.regs or word in self.symbols or word in _BUILTIN:
            self.at += 1
            return word
        negative = self.accept("-")
        if not negative and re.fullmatch(r"0f[0-9a-fA-F]{8}", word):
            self.at += 1
            return word
        digits = self.match(_UINT, "declared operand or decimal/0f literal")
        if int(digits) >= 1 << 64:
            raise self.error("integer operand exceeds 64 bits")
        return "-" + digits if negative else digits

    def operand(self) -> str:
        if not self.accept("["):
            atom = self.atom()
            if self.accept("|"):
                return atom + "|" + self.atom()
            return atom
        base = self.atom()
        if self.accept("+"):
            base += "+" + self.match(_UINT, "constant displacement")
        elif self.accept(","):
            self.expect("{")
            x = self.atom()
            self.expect(",")
            y = self.atom()
            self.expect("}")
            base += ",{" + x + "," + y + "}"
        self.expect("]")
        return "[" + base + "]"

    def instruction(self) -> Instr:
        line = self.line
        guard = None
        if self.accept("@"):
            positive = not self.accept("!")
            if self.regs.get(self.word) != "pred":
                raise self.error("guard requires declared predicate")
            guard = self.word, positive
            self.at += 1
        op = self.match(_OP, "executable opcode")
        if op in ("wait", _TRY_WAIT, "bra.uni"):
            raise self.error(f"unsupported raw {op}")
        args = []
        if op == "bra":
            args.append(self.match(_NAME, "branch label"))
        elif self.word != ";":
            args.append(self.operand())
            while self.accept(","):
                if len(args) == 8:
                    raise self.error("too many instruction operands")
                args.append(self.operand())
        self.expect(";")
        return Instr(op, tuple(args), guard, line)

    def retry(self) -> None:
        """Only the local wait predicate may be overwritten; no side entry or early exit."""
        self.expect(".reg", ".pred")
        pred = self.match(_NAME, "private predicate")
        self.expect(";")
        label = self.match(_NAME, "private retry label")
        if pred == label or {pred, label} & (self.symbols | self.labels.keys() | {"_"}):
            raise self.error("shadowed retry name")
        self.local_names.update((pred, label))
        self.expect(":")
        line = self.line
        self.expect(_TRY_WAIT, pred, ",", "[")
        addr = self.word
        if self.regs.get(addr) != "b32":
            raise self.error("wait address must be a declared b32 register")
        self.expect(addr, "]", ",")
        phase = self.word
        if self.regs.get(phase) != "b32":
            raise self.error("wait parity must be a declared b32 register")
        self.expect(phase)
        args = (f"[{addr}]", phase)
        if self.accept(","):
            hint = self.match(_UINT, "u32 suspend hint")
            if int(hint) >= 1 << 32:
                raise self.error("suspend hint exceeds 32 bits")
            args += (hint,)
        self.expect(";")
        branch_line = self.line
        self.expect("@", "!", pred, "bra", label, ";", "}")
        self.code.append(Instr("wait", args, None, line))
        self.raw.extend(
            (
                Instr(_TRY_WAIT, (pred, *args), None, line),
                Instr("bra", (label,), (pred, False), branch_line, len(self.raw)),
            )
        )

    def resolve(self, listing: list[Instr], column: int) -> tuple[Instr, ...]:
        out = []
        for ins in listing:
            if ins.op == "bra" and ins.target is None:
                label = ins.args[0]
                if label not in self.labels:
                    raise ValueError(f"PTX line {ins.line}: unknown branch label {label}")
                ins = replace(ins, target=self.labels[label][column])
            out.append(ins)
        return tuple(out)


# A known pure first destination can kill an old value, but never if the write is
# guarded. For any opcode not listed, conservatively read all its explicit operands.
_PURE_DEST = {
    "add.s32",
    "add.s64",
    "cvt.f32.bf16",
    "cvta.param.u64",
    "elect.sync",
    "fma.rn.f32",
    "ld.param.b32",
    "ld.param.b64",
    "ld.shared.b16",
    "mbarrier.arrive.expect_tx.shared.b64",
    "mbarrier.arrive.shared.b64",
    "mov.b32",
    "mov.b64",
    "mov.pred",
    "mov.u32",
    "mov.u64",
    "mul.wide.u32",
    "neg.s32",
    "not.pred",
    "or.pred",
    "rem.s32",
    "selp.b32",
    "setp.eq.b32",
    "setp.gt.u32",
    "setp.lt.s32",
    "setp.lt.s64",
    "setp.ne.b32",
    "shfl.sync.idx.b32",
    "shl.b32",
    "shr.u32",
    "sub.rn.f32.bf16",
    "sub.s64",
    "xor.b32",
}


def _live(code: tuple[Instr, ...], regs: dict[str, str]) -> tuple[frozenset[str], ...]:
    # Bitset backward may-liveness. Include the fallthrough of a predicated branch
    # or return and the operands buried in shared addresses / TMA coordinate vectors.
    bits = {name: 1 << i for i, name in enumerate(regs)}
    pred: list[list[int]] = [[] for _ in code]
    succ: list[list[int]] = [[] for _ in code]
    uses, kills = [], []
    for pc, ins in enumerate(code):
        if ins.target is not None:
            succ[pc].append(ins.target)
        if ins.guard or ins.op not in ("bra", "ret"):
            succ[pc].append(pc + 1)
        for after in succ[pc]:
            pred[after].append(pc)
        args = ins.args
        defs = 0
        if ins.op in _PURE_DEST and args and all(r in regs for r in args[0].split("|")):
            for reg in args[0].split("|"):
                defs |= bits[reg]
            args = args[1:]
        mask = bits[ins.guard[0]] if ins.guard else 0
        for arg in args:
            for reg in re.findall(_REG, arg):
                mask |= bits.get(reg, 0)
        uses.append(mask)
        kills.append(0 if ins.guard else defs)
    live = [0] * len(code)
    queue = deque(reversed(range(len(code))))
    pending = set(queue)
    while queue:
        pc = queue.popleft()
        pending.remove(pc)
        out = 0
        for after in succ[pc]:
            out |= live[after]
        before = uses[pc] | (out & ~kills[pc])
        if before != live[pc]:
            live[pc] = before
            for previous in pred[pc]:
                if previous not in pending:
                    queue.append(previous)
                    pending.add(previous)
    return tuple(frozenset(r for r, bit in bits.items() if mask & bit) for mask in live)
