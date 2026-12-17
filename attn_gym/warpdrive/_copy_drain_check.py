"""The ``copy-drain`` rule of ``ptx_check.check_tcgen05_sync``: a possible issuer path from an
S-to-T ``tcgen05.cp`` to teardown (or an exit bypassing it) without a commit with an
identifiable completion handoff. See ``_copy_drains`` for the recognized waits and the limits of
this diagnostic.

The rule keeps the PTX reader it was validated with, apart from the shared lexer
(``_ptx_statements``) that the other checks read kernels through. Its peer credit was written for
the barriers and thread roles this reader resolves: resolving more of them (barrier qualifiers
in any order, a warp index computed with ``mad.lo``) would credit peer waits that do not order
the issuer's teardown. Moving the rule onto the shared lexer needs a sound peer-credit rule
first. A module this reader cannot split raises ``ValueError``.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass

from attn_gym.warpdrive._ptx_marks import UNCHECKED_COPY_DRAIN_FILE

_BARRIER_SYNC = re.compile(r"^(?:bar|barrier)(?:\.cta)?\.(?:sync|red)\b")
_NORETURN = ("__assertfail",)  # a failed device assert traps
_LABEL = re.compile(r"^([A-Za-z_$][\w$]*):(?!:)\s*(.*)$")
_LINE_END = re.compile(r"^(?:[A-Za-z_$][\w$]*:(?!:)\s*$|\.file\b)")
_UINT = r"(?:0[xX][0-9a-fA-F]+|0[bB][01]+|0[0-7]*|[1-9]\d*)"
_POSITION = rf"({_UINT}U?)\s+({_UINT}U?)\s+({_UINT}U?)"
_INLINED_AT = rf"\s*,\s*function_name\s+[\w.$%]+(?:\s*\+\s*{_UINT}U?)?\s*,\s*inlined_at\s+{_POSITION}"
# Also match a bare directive name so unsupported operands raise rather than hiding code.
_LOC = re.compile(rf"(?<![\w$.])\.(loc(?:_intermediate)?)\b(?:\s+{_POSITION}(?:{_INLINED_AT})?(?![\w$]|\s*,))?")

# The next statement may start on this line. Reject unknown operands rather than letting
# them masquerade as an opcode and absorb the instruction that follows them.
_AFTER_LOC = re.compile(r"[ \t]*(?:$|[;{}@.]|[\w$]+[.:]|\w+\s*;|(?:bra|call|pmevent)\s)", re.MULTILINE)


@dataclass
class _Instr:
    line: int
    text: str  # the instruction without its guard predicate
    opcode: str
    operands: tuple[str, ...]
    guard: tuple[str, bool] | None  # the predicate and the value it runs the instruction on
    scopes: tuple[int, ...]  # enclosing brace scopes, innermost last
    source: str = ""  # file:line of the latest .loc directive
    unchecked_copy_drain: bool = False  # this instruction has its own audit .loc


def _statements(lines: list[str], first: int):
    """(line number, kind, text, scope chain) of each label and instruction. A brace opens a
    scope at the start of a statement; inside one (``{%r1, %r2}``) it is an operand vector."""
    scopes, counter = [0], 0
    text, line, depth = "", first, 0  # the statement so far, its first line, vector depth

    def flush():
        stmt = text.strip()
        label = _LABEL.match(stmt)
        if label:
            yield line, "label", label.group(1), tuple(scopes)
            stmt = label.group(2).strip()
        if stmt:
            yield line, "instr", " ".join(stmt.split()), tuple(scopes)

    for number, raw in enumerate(lines, first):
        for ch in raw.split("//", 1)[0] + "\n":
            if not text.strip():
                text, line = text if ch.isspace() else "", number
                if ch == "{":
                    counter += 1
                    scopes.append(counter)
                    continue
                if ch == "}":
                    scopes.pop()
                    continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            if ch == ";" and depth == 0:
                yield from flush()
                text = ""
            elif ch == "\n" and depth == 0 and _LINE_END.match(text.strip() or "-"):
                yield from flush()  # a label or a .file directive ends its line
                text = ""
            else:
                text += ch


_FUNCTION = re.compile(r"(?<![\w$.])\.(?:entry|func)\b")
_HEADER = re.compile(r"\.(entry|func)\s*(?:\([^()]*\)\s*)?([A-Za-z_$%][\w$]*)\s*\(")
_COMMENTS_AND_STRINGS = re.compile(r'("(?:[^"\\\n]|\\.)*")|//[^\n]*|/\*.*?\*/', re.DOTALL)
_BRACES = re.compile(r"[{};]")


def _strip_comments(ptx: str, *, keep_strings: bool) -> str:
    def replace(match):
        if match[1] is not None:
            return match[1] if keep_strings else '""'
        return " " + "\n" * match[0].count("\n")

    return _COMMENTS_AND_STRINGS.sub(replace, ptx)


def _kernels(ptx: str) -> Iterator[tuple[str, int, list[str], str]]:
    """(name, first line number, body lines, directives between the header and the body) of
    each ``.entry``/``.func`` with a body.

    Module-level statements end at ``;`` or a body's closing brace, wherever lines break: a
    header may span lines and a body may share its braces' lines. A function header that does
    not parse, unbalanced braces, or a module without an ``.entry`` body raise."""
    # Drop comments and string contents (.file paths, pragmas), keeping every line break.
    text = _strip_comments(ptx, keep_strings=False)
    start, opened, depth, head, has_entry = 0, 0, 0, None, False
    for token in _BRACES.finditer(text):
        at, char = token.start(), token.group()
        if depth:
            depth += {"{": 1, "}": -1}.get(char, 0)
            if depth == 0 and head:  # a body closes; after an initializer the statement goes on
                has_entry = has_entry or head.group(1) == "entry"
                # .loc has no terminator: split off its operands, not the rest of its line.
                body = _LOC.sub(_end_location, text[opened + 1 : at]).split("\n")
                yield head.group(2), _line(text, opened), body, text[head.end() : opened]
                start = at + 1
        elif char == ";":
            start = at + 1
        elif char == "{":
            depth, opened, head = 1, at, _header(text, start, at)
        else:
            raise ValueError(f"PTX line {_line(text, at)}: unbalanced closing brace")
    if depth:
        raise ValueError(f"PTX line {_line(text, opened)}: unclosed brace")
    if not has_entry:
        raise ValueError("the PTX module has no .entry with a body")


def _header(text: str, start: int, end: int) -> re.Match | None:
    """The ``.entry``/``.func`` header in ``text[start:end]`` (None if it names neither)."""
    keyword = _FUNCTION.search(text, start, end)
    if not keyword:
        return None
    header = _HEADER.match(text, keyword.start(), end)
    if not header:
        raise ValueError(f"PTX line {_line(text, keyword.start())}: unparsed function header")
    return header


def _line(text: str, index: int) -> int:
    return text.count("\n", 0, index) + 1


_GUARD = re.compile(r"@\s*(!?)\s*(\S+)\s+(.*)")
_RETURNS = ("ret", "ret.uni", "exit")
_INTEGER = re.compile(rf"(-?)({_UINT})U?$")


def _integer(text: str) -> int | None:
    """The value of a PTX integer literal (decimal, hexadecimal, octal or binary), else None."""
    literal = _INTEGER.match(text)
    if not literal:
        return None
    digits = literal.group(2)
    prefixed = {"0x": 16, "0b": 2}.get(digits[:2].lower())
    value = int(digits[2:], prefixed) if prefixed else int(digits, 8 if digits[0] == "0" else 10)
    return -value if literal.group(1) else value


def _end_location(match: re.Match[str]) -> str:
    """Terminate a primary location (or discard an intermediate one), preserving PTX lines."""
    intermediate = match[1] == "loc_intermediate"
    if match[2] is None or (intermediate and match[5]) or not _AFTER_LOC.match(match.string, match.end()):
        fragment = match.string[match.start() : match.start() + 80]
        raise ValueError(f"unparsed PTX .{match[1]} directive: {fragment!r}")
    newlines = "\n" * match[0].count("\n")
    if intermediate:
        return newlines + ";"  # The secondary debug table does not change the primary location.
    file, line, column = map(_integer, match.group(2, 3, 4))
    return f".loc {file} {line} {column};{newlines}"


def _operands(text: str) -> tuple[str, ...]:
    """An instruction's operands, split at the commas outside vectors and addresses."""
    out, depth, current = [], 0, ""
    for ch in text.partition(" ")[2]:
        depth += (ch in "{[(") - (ch in "}])")
        if ch == "," and depth == 0:
            out.append(current.strip())
            current = ""
        else:
            current += ch
    return (*out, current.strip()) if current.strip() else tuple(out)


def _parse(body: list[str], first: int, files: dict[str, str]):
    """The instructions and labels of a kernel body. Raises for a call or an indirect branch."""
    instrs, labels, source = [], {}, ""
    unchecked_copy_drain = False
    for number, kind, text, scopes in _statements(body, first):
        if kind == "label":
            labels[(scopes[-1], text)] = len(instrs)
            continue
        if text.startswith(".loc "):
            _, file, line, column = text.split()
            path = files.get(file, file)
            source = f"{path.rsplit('/', 1)[-1]}:{line}"
            unchecked_copy_drain = path == UNCHECKED_COPY_DRAIN_FILE and line != "0" and column == "1"
            continue
        if text.startswith("."):  # a declaration (.reg, .shared, .pragma, ...)
            continue
        guard = None
        if text.startswith("@"):
            negated, predicate, text = _GUARD.match(text + " ").groups()
            guard, text = (predicate, not negated), text.strip()
        opcode = text.split(None, 1)[0] if text else ""
        instrs.append(_Instr(number, text, opcode, _operands(text), guard, scopes, source, unchecked_copy_drain))
        # A waiver needs its own .loc on the copy; ordinary source attribution can carry on.
        unchecked_copy_drain = False
    last = instrs[-1] if instrs else None
    falls = last and (last.guard or last.opcode not in (*_RETURNS, "trap", "bra", "bra.uni"))
    if falls or len(instrs) in labels.values():
        # Control that runs off the end of the body, or branches to a label there, returns.
        line, source = (last.line, last.source) if last else (first, "")
        instrs.append(_Instr(line, "ret", "ret", (), None, (0,), source))
    for i in range(len(instrs)):
        _next(instrs, labels, i, None)
    return instrs, labels


def _next(instrs, labels, i: int, runs: bool | None) -> list[int]:
    """The instructions that can follow instruction ``i``, which runs, is skipped by its guard
    (``runs=False``) or either (``None``)."""
    ins, op = instrs[i], instrs[i].opcode
    nxt = [i + 1] if i + 1 < len(instrs) else []
    if op in ("bra", "bra.uni"):
        target = ins.text.split(None, 1)[1].strip()
        index = next(
            (labels[(s, target)] for s in reversed(ins.scopes) if (s, target) in labels),
            None,
        )
        if index is None:
            raise ValueError(f"PTX line {ins.line}: branch to unknown label {target!r}")
        return nxt if runs is False else [index] if runs else [index, *nxt]
    if op.startswith("call") and _callee(ins) not in _NORETURN:
        raise ValueError(f"PTX line {ins.line}: calls are not supported (no call summaries)")
    if op.startswith("brx"):
        raise ValueError(f"PTX line {ins.line}: indirect branches are not supported")
    if op in (*_RETURNS, "trap") or op.startswith("call"):
        return [] if runs else nxt
    return nxt


def _callee(ins: _Instr) -> str:
    """The function a ``call`` names: its first operand outside parentheses ("" if none)."""
    operands = re.sub(r"\([^)]*\)", "", ins.text.partition(" ")[2])
    return next((name for name in (o.strip() for o in operands.split(",")) if name), "")


def _first_int(ins: _Instr) -> int | None:
    """An instruction's first operand when it is a literal (a barrier ID, a group count)."""
    return _integer(ins.operands[0]) if ins.operands else None


def _files(ptx: str) -> dict[str, str]:
    return {
        str(_integer(index)): path
        for index, path in re.findall(
            rf'^\s*\.file\s+({_UINT}U?)\s+"([^"]+)"',
            _strip_comments(ptx, keep_strings=True),
            flags=re.MULTILINE,
        )
    }


def copy_drains(ptx: str, teardown_barrier: int) -> Iterator[tuple[str, _Instr, _Instr]]:
    """(kernel, teardown or exit, copy) of each ``copy-drain`` finding of the PTX module ``ptx``."""
    files = _files(ptx)
    for name, first, body, directives in _kernels(ptx):
        instrs, labels = _parse(body, first, files)
        if instrs and any(i.opcode.startswith("tcgen05.cp.") for i in instrs):
            for (i, _), origin in sorted(_copy_drains(instrs, labels, directives, teardown_barrier).items()):
                yield name, instrs[i], instrs[origin]


# ---- the paths of one thread -----------------------------------------------------------
#
# A register whose value follows from the thread ID alone (the warp index, a lane test, a
# role's warp range) is a constant of each thread, so a branch or guard on it is decided.

_LANES = range(32)
_BLOCK = re.compile(r"\.reqntid\s+([^\n]*)")
_TYPE = re.compile(r"\.(?:([bus])(8|16|32|64)|pred)$")
_REGISTER = re.compile(r"(?<![\w$.%])[%A-Za-z_$][\w$.]*")
_COMPARE = {
    "eq": lambda a, b: a == b,
    "ne": lambda a, b: a != b,
    "lt": lambda a, b: a < b,
    "le": lambda a, b: a <= b,
    "gt": lambda a, b: a > b,
    "ge": lambda a, b: a >= b,
    "lo": lambda a, b: a < b,
    "ls": lambda a, b: a <= b,
    "hi": lambda a, b: a > b,
    "hs": lambda a, b: a >= b,
}
_BINARY = {
    "add": lambda a, b: a + b,
    "sub": lambda a, b: a - b,
    "mul.lo": lambda a, b: a * b,
    "and": lambda a, b: a & b,
    "or": lambda a, b: a | b,
    "xor": lambda a, b: a ^ b,
    "min": min,
    "max": max,
}


def _results(ins: _Instr) -> list[str]:
    """The registers ``ins`` may write: those of its operands before the first address, or of its
    first operand (a vector's elements, the ``d|p`` pair of a sync op). A component (``%v.x``)
    stands for its vector register. For an instruction that writes none, this only leaves a
    register it reads unknown."""
    address = next((n for n, o in enumerate(ins.operands) if o.startswith("[")), 1)
    names = (r for o in ins.operands[:address] for r in _REGISTER.findall(o))
    return [r.partition(".")[0] for r in names]


def _evaluate(ins: _Instr, values: dict, special: dict) -> tuple[int, ...] | None:
    """The value in each lane that ``ins`` writes, when it follows from the thread ID: integer
    moves, arithmetic, comparisons and selects of such values, and a shuffle of one lane's."""
    typed = _TYPE.search(ins.opcode)

    def operand(o: str) -> tuple[int, ...] | None:
        literal = _integer(o)  # a vector component (a dotted name) is never a known value
        known = None if "." in o else values.get(o)
        return special.get(o) or (known if literal is None else (literal,) * 32)

    args = [operand(o) for o in ins.operands[1:]]
    if not typed or not args or any(a is None for a in args):
        return None
    bits = int(typed.group(2) or 1)
    mask, signed = (1 << bits) - 1, typed.group(1) == "s"

    def number(v: int) -> int:
        v &= mask
        return v - (1 << bits) if signed and v >> (bits - 1) else v

    def lanes(fn) -> tuple[int, ...]:
        return tuple(int(fn(*(number(a[lane]) for a in args))) & mask for lane in _LANES)

    name = ins.opcode[: typed.start()]
    match name.split(".", 1)[0], len(args):
        case "mov", 1:
            return lanes(lambda a: a)
        case "not", 1:
            return lanes(lambda a: ~a)
        case "shl" | "shr", 2:  # the count is unsigned 32-bit whatever the type, and clamped
            counts = [min(bits, b & 0xFFFFFFFF) for b in args[1]]
            shift = int.__lshift__ if name == "shl" else int.__rshift__  # arithmetic if signed
            return tuple(shift(number(a), b) & mask for a, b in zip(args[0], counts, strict=True))
        case "setp", 2 if name[5:] in _COMPARE:
            return lanes(_COMPARE[name[5:]])
        case "selp", 3:
            return tuple((a if p else b) & mask for a, b, p in zip(*args, strict=True))
        case "shfl", 4 if name == "shfl.sync.idx":
            source, index, clamp, members = args
            if len(set(index)) == 1 and 0 <= index[0] < 32 and set(clamp) == {31}:
                if set(members) <= {-1, 0xFFFFFFFF}:  # every lane reads lane ``index``
                    return (source[index[0]],) * 32
        case _, 2 if name in _BINARY:
            return lanes(_BINARY[name])
    return None


def _lane_values(instrs, labels, warp: int) -> dict[str, tuple[int, ...] | None]:
    """The 32 lane values of each register that ``warp`` writes, None where they do not follow
    from the thread ID. A register holds one value if every instruction that the warp can run
    and that writes it gives that value, so the walk repeats until the values, and with them
    the instructions the warp can run, stop changing."""
    special = {"%tid.x": tuple(warp * 32 + lane for lane in _LANES), "%laneid": tuple(_LANES)}
    values: dict[str, tuple[int, ...] | None] = {}

    def runs(ins: _Instr) -> bool | None:
        if ins.guard is None:
            return True
        lanes = values.get(ins.guard[0])
        decisions = {bool(v) == ins.guard[1] for v in lanes} if lanes else {True, False}
        return decisions.pop() if len(decisions) == 1 else None

    while True:
        before = dict(values)
        seen, work = set(), [0]
        while work:
            i = work.pop()
            if i in seen:
                continue
            seen.add(i)
            ins, ran = instrs[i], runs(instrs[i])
            if ran is not False:
                results = _results(ins)
                # A second result (the complement in setp's p|q, shfl's in-range predicate) and
                # a vector's elements hold other values than the one modelled.
                single = results == list(ins.operands[:1])
                value = _evaluate(ins, values, special) if single else None
                for register in results:
                    same = register not in values or values[register] == value
                    values[register] = value if same else None
            work += _next(instrs, labels, i, ran)
        if values == before:
            return values


def _threads(instrs, labels, directives: str) -> Iterator[dict[int, bool]]:
    """Which guarded instructions run, for each thread of the kernel that differs in it: the
    ``decided`` of ``_may_analysis``. ``%tid.x`` gives the warp and lane only in the
    one-dimensional block of a ``.reqntid`` (``.maxntid`` bounds the thread count, not each
    dimension); any other kernel, and a last partial warp, get one thread with nothing decided."""
    block = _BLOCK.search(directives)
    dims = [_integer(d.strip()) for d in block.group(1).split(",")] if block else []
    if not dims or None in dims or any(d != 1 for d in dims[1:]):
        yield {}
        return
    warps, rest = divmod(dims[0], 32)
    if rest:
        yield {}
    seen = set()
    for warp in range(warps):
        values = _lane_values(instrs, labels, warp)
        guards = [
            (i, values[ins.guard[0]], ins.guard[1])
            for i, ins in enumerate(instrs)
            if ins.guard and values.get(ins.guard[0])
        ]
        for lane in _LANES:
            decided = tuple((i, bool(v[lane]) == runs_on) for i, v, runs_on in guards)
            if decided not in seen:
                seen.add(decided)
                yield dict(decided)


# ---- S-to-T copies at TMEM teardown ----------------------------------------------------


def _blocking_wait(instrs, labels, i: int) -> bool:
    """A parity wait/test in a spin that cannot fall through until its predicate is true.

    A probe by itself (or a timed try_wait whose result is discarded) witnesses nothing.
    Recognize `wait; @!ready bra wait` and CuTeDSL's `wait; @ready bra done; bra wait; done:`.
    """
    ins = instrs[i]
    if ins.guard or not ins.opcode.startswith(("mbarrier.try_wait.", "mbarrier.test_wait.")):
        return False
    if i + 1 == len(instrs):
        return False
    branch = instrs[i + 1]
    if not branch.opcode.startswith("bra") or not branch.guard:
        return False
    pred, sense = branch.guard
    if pred != ins.operands[0]:
        return False
    target = _next(instrs, labels, i + 1, True)
    if not sense:
        return target == [i]
    return (
        target == [i + 3]
        and i + 2 < len(instrs)
        and instrs[i + 2].opcode in ("bra", "bra.uni")
        and not instrs[i + 2].guard
        and _next(instrs, labels, i + 2, True) == [i]
    )


@dataclass(frozen=True)
class _BarrierAddress:
    # An issuer's wait must use this pointer unchanged. A peer often constructs its own
    # pointer into the same ring (the SMEM base, literal displacement and indexed mode).
    pointer: str
    offset: int
    family: tuple[str, int, bool] | None


def _barrier_addresses(instrs, accesses: dict[int, str]) -> dict[int, _BarrierAddress]:
    """Match direct addresses and the same SMEM ring base + literal offset + 8*stage.

    A ring family can identify a *possible* peer handoff, not a matching stage or phase.
    Only look through single-definition registers; don't guess an alias for an unknown index.
    """
    definitions = {}
    for ins in instrs:
        for reg in _results(ins):
            definitions[reg] = None if reg in definitions or ins.guard else ins

    def parts(reg, seen):
        op = definitions.get(reg)
        if not op or reg in seen:
            return reg, 0, ""
        if op.opcode in ("add.s32", "add.u32", "add.s64", "add.u64"):
            a, b = op.operands[1:]
            for base, displacement in ((a, b), (b, a)):
                delta = _integer(displacement)
                stage = definitions.get(displacement)
                indexed = stage and stage.opcode == "shl.b32" and stage.operands[-1] == "3"
                if delta is not None or indexed:
                    root, offset, index = parts(base, seen | {reg})
                    if delta is not None:
                        return root, offset + delta, index
                    if not index:
                        return root, offset, stage.operands[1]
        return reg, 0, ""

    addresses = {}
    for i, operand in accesses.items():
        address = re.fullmatch(r"\[(%r(?:d)?\d+|\d+)(?:\s*\+\s*(\d+))?\]", operand)
        if address:
            base, offset, stage = parts(address[1], set())
            displacement = int(address[2] or 0)
            # Without reaching definitions a register assigned in two roles is not a common
            # base. Leave other address spellings (e.g. inline-asm locals) unrecognized.
            stable = base not in definitions or definitions[base] is not None
            family = (base, offset + displacement, bool(stage)) if stable else None
            addresses[i] = _BarrierAddress(address[1], displacement, family)
    return addresses


def _publication_waits(instrs, labels, waits: dict) -> set[int]:
    """Peer waits whose parity starts at zero, the freshly initialized barrier's phase.

    A producer's EMPTY acquire starts at one: it can succeed *before* the first commit
    and need never observe the final release. Don't count that loop as a peer handoff. On
    forward CFG edges (before a loop's back edge), intersect known zero-valued registers;
    only literals and unguarded moves establish zero. Unknown initial parity gets no credit.
    This identifies candidate FULL waits, not the epoch they consume on every iteration.
    """
    incoming = {0: frozenset()}
    publications = set()
    for i, ins in enumerate(instrs):
        if i not in incoming:
            continue
        zeros = incoming.pop(i)
        if i in waits and ".parity." in ins.opcode:
            parity = ins.operands[2]
            if _integer(parity) == 0 or parity in zeros:
                publications.add(i)
        written = _results(ins)
        out = zeros.difference(written)
        if not ins.guard and ins.opcode.startswith("mov.") and len(ins.operands) == 2:
            dst, src = ins.operands
            if _integer(src) == 0 or src in zeros:
                out = out | {dst}
        for j in _next(instrs, labels, i, None if ins.guard else True):
            if j > i:
                incoming[j] = out if j not in incoming else incoming[j] & out
    return publications


def _copy_predicate(ins: _Instr, facts: frozenset, leader: bool) -> tuple[str, bool] | None:
    """A predicate set by this thread's full-warp election or by negating a known predicate."""
    if ins.opcode == "elect.sync" and _integer(ins.operands[-1]) in (-1, 0xFFFFFFFF):
        predicate = ins.operands[0].partition("|")[2]
        if predicate.startswith("%"):
            return predicate, leader
    if ins.opcode == "not.pred":
        dst, src = ins.operands
        if dst.startswith("%"):
            if (src, True) in facts:
                return dst, False
            if (src, False) in facts:
                return dst, True
    return None


def _copy_paths(
    instrs,
    labels,
    decided,
    stops,
    leader: bool,
    *,
    start=0,
    known=frozenset(),
    commits=None,
    waits=None,
    peer_waits=(),
    predecessors=None,
):
    """Reachable instructions and facts true on *every* arriving path. In the walk from an
    issue, stop at a possible completion witness. Remember a branch's predicate until it is
    rewritten, e.g. the same zero-trip test guarding the copy and the consuming loop."""
    states, work, arrivals = {start: known}, [start], set()
    while work:
        i = work.pop()
        ins, facts = instrs[i], states[i]
        runs = (True,)
        if ins.guard:
            pred, value = ins.guard
            if i in decided:
                runs = (decided[i],)
            elif (pred, value) in facts:
                runs = (True,)
            elif (pred, not value) in facts:
                runs = (False,)
            else:
                runs = (False, True)
        for run in runs:
            out = facts
            if ins.guard and ins.guard[0].startswith("%"):
                out = out | {(ins.guard[0], ins.guard[1] == run)}
            if run:
                if i in stops:
                    arrivals.add(i)
                    continue
                # A redefinition (including the next iteration of a loop) invalidates a fact.
                predicate = _copy_predicate(ins, out, leader)
                written = _results(ins)
                out = frozenset(f for f in out if f[0] not in written)
                if predicate is not None:
                    out = out | {predicate}
                if commits is not None and i in commits:
                    addr = commits[i]
                    if addr.family in peer_waits:
                        continue
                    out = out | {(addr.pointer, "barrier", addr.offset)}
                if waits is not None and i in waits:
                    addr = waits[i]
                    if (addr.pointer, "barrier", addr.offset) in out:
                        continue
            for j in _next(instrs, labels, i, run):
                if predecessors is not None:
                    predecessors.setdefault(j, set()).add(i)
                joined = out if j not in states else states[j] & out
                if j not in states or joined != states[j]:
                    states[j] = joined
                    work.append(j)
    return states, arrivals


def _copy_drains(instrs, labels, directives, teardown):
    """Look for a thread path from `tcgen05.cp` to teardown that can bypass every witnessed
    commit. A later MMA, fence, unrelated wait, or wait::ld/st is not a completion witness.

    A commit is a candidate when the issuer subsequently spin-waits on its barrier or another
    participant can wait on its ring before teardown. This is a diagnostic, not proof of a
    matched epoch: peer path feasibility, dynamic slots, parity and indirect handoffs are not
    proved. The check does not depend on a copy atom, scale layout or loop trip count.
    """
    ends = {i for i, ins in enumerate(instrs) if _BARRIER_SYNC.match(ins.opcode) and _first_int(ins) == teardown}
    if not ends:
        return {}
    waits = _barrier_addresses(
        instrs,
        {i: ins.operands[1] for i, ins in enumerate(instrs) if _blocking_wait(instrs, labels, i)},
    )
    commits = _barrier_addresses(
        instrs,
        {
            i: ins.operands[0]
            for i, ins in enumerate(instrs)
            if ins.opcode
            in (
                "tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64",
                "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64",
            )
        },
    )
    publications = _publication_waits(instrs, labels, waits)
    copies = {i for i, ins in enumerate(instrs) if ins.opcode.startswith("tcgen05.cp.")}
    # Exclude a uniquely attributed origin *before* findings at a common sink are merged.
    # Missing or ambiguous attribution leaves the copy checked.
    sites = Counter(instrs[i].source for i in copies)
    copies = {i for i in copies if not instrs[i].unchecked_copy_drain or sites[instrs[i].source] != 1}
    stops = ends.union(i for i, ins in enumerate(instrs) if ins.opcode in _RETURNS)
    # A commit tracks only its issuing thread's operations. Repeated full-mask elect.sync
    # picks the same leader; neither lane zero nor any other lane is specified by PTX.
    leaders = (True, False) if any(ins.opcode == "elect.sync" for ins in instrs) else (False,)
    participants, peer_groups = [], []
    for decided in _threads(instrs, labels, directives):
        possible_issues, possible_waits = set(), []
        for leader in leaders:
            predecessors = {}
            paths, arrivals = _copy_paths(instrs, labels, decided, stops, leader, predecessors=predecessors)
            # A peer which returns without reaching teardown cannot order deallocation.
            toward = ends.intersection(arrivals)
            work = list(toward)
            while work:
                earlier = predecessors.get(work.pop(), set()) - toward
                toward.update(earlier)
                work.extend(earlier)
            possible_issues.update(copies.intersection(paths))
            possible_waits.append({waits[i].family for i in toward & publications if waits[i].family is not None})
            participants.append((decided, leader, paths))
        # The two election alternatives need not represent distinct threads. Require that
        # a peer class cannot issue the copy and can observe the commit in either alternative.
        peer_groups.append((possible_issues, set.intersection(*possible_waits)))
    findings = {}
    for decided, leader, paths in participants:
        for origin in copies.intersection(paths):
            if decided.get(origin) is False:
                continue
            # Only a distinct participant can be the peer witness: a wait by the issuer
            # *before* this copy (e.g. its acquire of an initially empty stage) cannot count.
            peers = {a for issues, observers in peer_groups if origin not in issues for a in observers}
            known = paths[origin]
            if guard := instrs[origin].guard:
                if (guard[0], not guard[1]) in known:
                    continue
                known = known | {guard}
            _, arrivals = _copy_paths(
                instrs,
                labels,
                decided,
                stops,
                leader,
                start=origin + 1,
                known=known,
                commits=commits,
                waits=waits,
                peer_waits=peers,
            )
            for end in arrivals:
                key = end, "copy-drain"
                findings[key] = min(origin, findings.get(key, origin))
    return findings
