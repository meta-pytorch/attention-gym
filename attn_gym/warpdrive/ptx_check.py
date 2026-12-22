"""Static checks of a kernel's PTX: tcgen05 thread-sync fences, teardown, bulk copies and barrier scope.

Besides the standard memory-consistency mechanisms, PTX orders an asynchronous tcgen05
operation (``mma``, ``cp``, ``shift``, ``ld``, ``st``) of one thread against another thread's
through a thread synchronization with ``tcgen05.fence::before_thread_sync`` between the operation
and the signal, and ``tcgen05.fence::after_thread_sync`` between the wait and the operation (PTX
ISA 9.7.18.6.3 and 9.7.18.6.4); warpdrive uses this route. ``check_tcgen05_sync`` follows every
intraprocedural control-flow path of each kernel in a PTX module and reports:

- ``after``: a tcgen05 operation (or ``tcgen05.dealloc``) reachable from a synchronization (an
  mbarrier wait or probe, a barrier sync) without an ``after_thread_sync`` in between;
- ``before``: a signal (an mbarrier or barrier arrive, a barrier sync, a release store) reachable
  from a tcgen05 operation without a ``before_thread_sync`` in between. A ``tcgen05.commit``
  performs the fence for the MMAs, copies and shifts it tracks, not for loads and stores;
- ``drain`` (with ``teardown_barrier``): the TMEM teardown rendezvous reachable from a
  ``tcgen05.ld``/``st`` without its ``tcgen05.wait::ld``/``wait::st``;
- ``copy-drain`` (with ``teardown_barrier``): a possible issuer path from an S-to-T
  ``tcgen05.cp`` to teardown (or an exit bypassing it) without a commit with an identifiable
  completion handoff.
  See ``_copy_drains`` for the recognized waits and the limits of this diagnostic.

The ``after``, ``before`` and ``drain`` checks do not evaluate branch conditions or guards, so a
path through code that never runs on one thread (for example from one role's body into
another's) counts too, and a guarded instruction may or may not run: a guarded fence, commit or
wait completes nothing. A ``tcgen05`` instruction other than the fences, ``commit``, the waits
and allocation counts as an asynchronous operation, one a commit fences only if it is an
``mma``, ``cp`` or ``shift``. Only two calls have summaries: ``__assertfail`` does not return,
and ``cudaGraphSetConditional`` returns without affecting the checked operations. Other calls
and indirect branches raise ``ValueError``.
So does a module it cannot split into kernels: an unparsed function header, unbalanced braces,
or no ``.entry`` with a body. Kernels are found independent of line layout.
Acquire loads (flag spins) are not waits here, and only the teardown's completion of TMEM loads
and stores is checked, not an in-loop handoff's (``check_tmem_handoffs`` does that).
``bar.warp.sync`` (a warp's lanes converge) and ``griddepcontrol.wait`` (an earlier grid
finished) are neither signals nor waits here.

``check_bulk_copies`` checks the bulk copies whose source is the CTA's shared memory (a TMA
store, a ``cp.async.bulk`` or ``cp.reduce.async.bulk`` out of it), which a role body issues by
hand, and reports:

- ``proxy``: such a copy reachable from the same thread's shared-memory store (a shared ``st``,
  ``atom`` or ``red``, ``stmatrix``) without a ``fence.proxy.async`` in between. The copy reads
  through the async proxy, which a generic store is not ordered before. The stored and the
  copied buffers are not compared, and neither a store by another thread nor one through a
  generic address (``st`` with no state space) is seen;
- ``exit``: a return reachable from such a copy that completes through a bulk group, without
  its ``cp.async.bulk.commit_group`` and a later ``cp.async.bulk.wait_group[.read] 0``: the copy
  may still read shared memory when the thread returns, and PTX states no drain there. The
  entry's return is the only boundary seen: a role inlined before it is not one.

These rules leave out the paths that a branch or guard on the thread ID rules out (see
``_threads``): a kernel dispatches its roles on the warp index, and a role tests one condition
twice (a store under ``if warp == 0``, its wait under another), so a path through every branch
crosses roles and pairs a store with a skipped wait. A condition on anything else (data,
``elect.sync``, a predicate register written twice) is taken both ways. A kernel without a
one-dimensional ``.reqntid`` is checked on every path.

``check_cluster_arrivals`` reports ``cluster-arrive`` for mismatched remote scopes or a
mixed restricted handoff (including local arrivals), ``cluster-fence`` for a relaxed cluster arrival or wait missing its
restricted fence (not a pair's TMEM dealloc handshake), and ``cluster-store`` for a remote arrival reachable from this lane's
unfenced SMEM store, even if both sides use CTA scope.

``check_tmem_handoffs`` reports ``tmem-drain``, an mbarrier arrive reachable from the same thread's
``tcgen05.ld``/``st`` without its completing wait, and ``tmem-waiver``, a waived arrive with nothing to waive.

``check_cp_async_handoffs`` reports ``cp-async``, an mbarrier arrive reachable while one of the same
thread's ``cp.async`` copies may be in flight, ``cp-async-exit``, a return with one that nothing can wait for, and
``cp-async-store``, a hardware arrival that would have to publish an ordinary store. It counts copy groups
along every path: a ``cp.async.wait_group N`` leaves the ``N`` newest groups pending, empty ones included, and
completes no copy that is not in a group yet.

``check_sys_comm`` checks the marked signal and payload sites of a serialized SysRing
handoff: system scope, acquire/release patterns, issuer-local bulk completion and the
async and alias proxy fences. Run ``check_bulk_copies`` separately for SMEM stores.

``capture_ptx`` dumps the PTX of the CuTeDSL compiles inside a block.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Collection, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path

from attn_gym.warpdrive._copy_drain import TMEM_DRAIN_TAG, UNCHECKED_COPY_DRAIN_FILE

RULES = (
    "after",
    "before",
    "drain",
    "copy-drain",
    "proxy",
    "exit",
    "cluster-arrive",
    "cluster-fence",
    "cluster-store",
    "tmem-drain",
    "tmem-waiver",
    "cp-async",
    "cp-async-exit",
    "cp-async-store",
    "sys-scope",
    "sys-pattern",
    "sys-drain",
    "sys-proxy",
    "sys-alias",
)

_SYNCHRONOUS = tuple(
    f"tcgen05.{name}"
    for name in (
        "fence::before_thread_sync",
        "fence::after_thread_sync",
        "commit",
        "wait::ld",
        "wait::st",
        "alloc",
        "dealloc",
        "relinquish_alloc_permit",
    )
)
_WAITS = (
    "mbarrier.try_wait",
    "mbarrier.test_wait",
    "barrier.cluster.wait",
)
_SIGNALS = (
    "mbarrier.arrive",
    "cp.async.mbarrier.arrive",
    "barrier.cluster.arrive",
)
_BARRIER_ARRIVE = re.compile(r"^(?:bar|barrier)(?:\.cta)?\.arrive\b")
_BARRIER_SYNC = re.compile(r"^(?:bar|barrier)(?:\.cta)?\.(?:sync|red)\b")
_RELEASE = re.compile(r"^(?:st|red|atom)\.(?:\S*\.)?(?:release|acq_rel)\b")
_COMMITTED = ("tcgen05.mma", "tcgen05.cp", "tcgen05.shift")  # what a tcgen05.commit tracks
_NORETURN = ("__assertfail",)  # a failed device assert traps
_TRANSPARENT_CALLS = ("cudaGraphSetConditional",)  # return without affecting the checked operations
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


@dataclass(frozen=True)
class Finding:
    """``rule`` (one of ``RULES``) reported at PTX line ``line`` (``text``), reached from the
    operation at ``origin`` (``origin_text``), or paired with it for ``cluster-arrive``.
    ``source``/``origin_source``: the ``file:line``
    of each from the PTX ``.loc`` directives (compile with ``CUTE_DSL_LINEINFO=1``), else ""."""

    kernel: str
    rule: str
    line: int
    text: str
    origin: int
    origin_text: str
    source: str = ""
    origin_source: str = ""

    def describe(self) -> str:
        what = {
            "after": "tcgen05 operation after a synchronization without tcgen05.fence::after_thread_sync",
            "before": "signal after a tcgen05 operation without tcgen05.fence::before_thread_sync",
            "drain": "TMEM teardown rendezvous with an uncompleted tcgen05.ld/st",
            "copy-drain": "TMEM teardown or exit reachable from tcgen05.cp without a recognized "
            "completion handoff; check the copy's commit and who waits before deallocation",
            "tmem-drain": "mbarrier arrive before this thread's tcgen05.ld/st completed (tcgen05.wait::ld/st)",
            "tmem-waiver": "unchecked('tmem-drain') on an mbarrier arrive with no uncompleted tcgen05.ld/st; remove it",
            "cp-async": "mbarrier arrive while this thread's cp.async may be in flight (drain its group, or let "
            "cp.async.mbarrier.arrive signal)",
            "cp-async-exit": "return with a cp.async that no commit_group or cp.async.mbarrier.arrive follows",
            "cp-async-store": "cp.async.mbarrier.arrive does not hand over this thread's earlier shared store "
            "(have the storing thread itself arrive for it first)",
            "cluster-arrive": "arrival and wait have incompatible memory scopes or ordering",
            "cluster-store": "remote arrival after this lane's shared store without a lane fence or cluster release",
            "cluster-fence": "relaxed cluster arrival or wait missing its restricted fence",
            "sys-scope": "signal is not a system-scope strong global u64 access",
            "sys-pattern": "incomplete system acquire, payload or release pattern",
            "sys-drain": "handoff or exit before this issuer observed bulk completion",
            "sys-proxy": "bulk access without fence.proxy.async.global after the system acquire",
            "sys-alias": "aliased handoff without its system alias proxy fence",
            "proxy": "bulk copy reads shared memory after this thread's store without fence.proxy.async",
            "exit": "return while a bulk copy may still read shared memory (no commit_group and wait_group 0)",
        }[self.rule]
        here = f" ({self.source})" if self.source else ""
        if self.rule in ("cluster-fence", "tmem-waiver"):
            return f"{self.kernel}: {what}: line {self.line}{here} `{self.text[:80]}`"
        there = f" ({self.origin_source})" if self.origin_source else ""
        relation = "wait at" if self.rule == "cluster-arrive" else "reached from"
        return (
            f"{self.kernel}: {what}: line {self.line}{here} `{self.text[:80]}`, {relation} "
            f"line {self.origin}{there} `{self.origin_text[:80]}`"
        )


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
    if text.strip():
        raise ValueError(f"PTX line {line}: unfinished statement {text.strip()[:80]!r}")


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
            if ".entry" in text[start:at]:  # e.g. a .pragma before the body: do not skip the kernel
                raise ValueError(f"PTX line {_line(text, at)}: an .entry header ends before its body")
            start = at + 1
        elif char == "{":
            depth, opened, head = 1, at, _header(text, start, at)
            if not text[start:at].strip():
                raise ValueError(f"PTX line {_line(text, at)}: a body without a header")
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


# An opcode, then its operands: a second label or an instruction that a label or brace hides fails this.
_OPCODE = re.compile(r"[a-z]\w*(?:\.[\w:]+)*(?=\s+[^\s:]|$)")
_REG = re.compile(r"\.reg (?:\.\w+ )+(.+)")
_DECLARED = re.compile(r"([%A-Za-z_$][\w$]*)(?:<(\d+)>)?")
_DIRECTIVE = re.compile(r'\.pragma ""|\.(?:local|shared|param) (?:\.align \d+ |\.\w+ )*[%\w$]+(?:\[\d*\])*')
_PADDED = re.compile(r"%[A-Za-z_]+0\d+\b")  # ptxas reads %p01 as %p1


def _hidden_registers(number: int, text: str, scopes: tuple[int, ...]) -> list[str]:
    """The registers a declaration hides from the thread evaluator, which knows registers by name
    alone: those of an inner scope, and one named like a special register. Raises for a directive
    it cannot read."""
    if declared := _REG.fullmatch(text):
        names = [_DECLARED.fullmatch(name.strip()) for name in declared[1].split(",")]
        if all(names):
            expanded = [f"{n[1]}{i}" for n in names if n[2] for i in range(int(n[2]))]
            expanded += [n[1] for n in names if not n[2]]
            return [n for n in expanded if len(scopes) > 1 or n in ("%tid", "%ntid", "%laneid")]
    elif _DIRECTIVE.fullmatch(text):
        return []
    raise ValueError(f"PTX line {number}: unsupported directive {text[:80]!r}")


def _parse(body: list[str], first: int, files: dict[str, str]):
    """The instructions and labels of a kernel body. Raises for unknown calls, indirect branches, and
    statements it cannot read. A declaration that hides a register is an instruction that writes it."""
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
            for name in _hidden_registers(number, text, scopes):
                instrs.append(_Instr(number, f".reg {name}", ".reg", (name,), None, scopes, source))
            continue
        guard = None
        if text.startswith("@"):
            negated, predicate, text = _GUARD.match(text + " ").groups()
            guard, text = (predicate, not negated), text.strip()
        if not _OPCODE.match(text) or ";" in text or _PADDED.search(text):
            raise ValueError(f"PTX line {number}: unparsed statement {text[:80]!r}")
        opcode = text.split(None, 1)[0]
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
    if op.startswith("call"):
        callee = _callee(ins)
        if callee in _TRANSPARENT_CALLS:
            return nxt
        if callee not in _NORETURN:
            raise ValueError(f"PTX line {ins.line}: calls are not supported without a call summary")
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


# Flags of the dataflow state, each with the index of the instruction that set it (or None). _PENDING_MMA holds
# the operations a tcgen05.commit fences (_COMMITTED), _PENDING_LDST every other one.
_SYNCED, _PENDING_LDST, _PENDING_MMA, _LOADED, _STORED = range(5)


def _transfer(ins: _Instr, index: int, state: tuple, *, teardown_barrier) -> tuple[tuple, list]:
    """The state after ``ins`` (instruction ``index``), and the (rule, origin index) of each rule
    ``ins`` breaks."""
    state, broken = list(state), []
    op = ins.opcode
    # A tcgen05 instruction outside the synchronous ones counts as an asynchronous operation.
    is_async = op.startswith("tcgen05.") and not op.startswith(_SYNCHRONOUS)
    is_sync = _BARRIER_SYNC.match(op) is not None
    signals = (
        is_sync or op.startswith(_SIGNALS) or _BARRIER_ARRIVE.match(op) is not None or _RELEASE.match(op) is not None
    )
    if (is_async or op.startswith("tcgen05.dealloc")) and state[_SYNCED] is not None:
        broken.append(("after", state[_SYNCED]))
    pending = [i for i in (state[_PENDING_LDST], state[_PENDING_MMA]) if i is not None]
    if signals and pending:
        broken.append(("before", min(pending)))
    outstanding = [i for i in (state[_LOADED], state[_STORED]) if i is not None]
    teardown = teardown_barrier is not None and _first_int(ins) == teardown_barrier
    if is_sync and teardown and outstanding:
        broken.append(("drain", min(outstanding)))
    if op == "tcgen05.fence::after_thread_sync":
        state[_SYNCED] = None
    elif op == "tcgen05.fence::before_thread_sync":
        state[_PENDING_LDST] = state[_PENDING_MMA] = None
    elif op.startswith("tcgen05.commit"):
        state[_PENDING_MMA] = None
    elif op.startswith("tcgen05.wait::ld"):
        state[_LOADED] = None
    elif op.startswith("tcgen05.wait::st"):
        state[_STORED] = None
    if is_async:
        pending = _PENDING_MMA if op.startswith(_COMMITTED) else _PENDING_LDST
        state[pending] = index if state[pending] is None else state[pending]
        if op.startswith(("tcgen05.ld", "tcgen05.st")):
            flag = _LOADED if op.startswith("tcgen05.ld") else _STORED
            state[flag] = index if state[flag] is None else state[flag]
    if is_sync or op.startswith(_WAITS):
        state[_SYNCED] = index if state[_SYNCED] is None else state[_SYNCED]
    return tuple(state), broken


def _join(a: tuple | None, b: tuple) -> tuple:
    if a is None:
        return b
    return tuple(x if y is None else y if x is None else min(x, y) for x, y in zip(a, b, strict=True))


def _may_analysis(instrs, labels, decided: dict[int, bool], transfer, flags: int) -> dict:
    """A forward may-analysis to a fixed point: each of ``flags`` flags holds the earliest
    instruction that set it on some path reaching the instruction. ``decided``: whether each
    guarded instruction runs, where that is known. Returns the earliest origin of each
    (instruction, rule) that ``transfer`` reports broken."""
    states: list[tuple | None] = [None] * len(instrs)
    states[0] = (None,) * flags
    work, found = [0], {}
    while work:
        i = work.pop()
        runs = decided.get(i) if instrs[i].guard else True
        out, broken = (states[i], []) if runs is False else transfer(instrs[i], i, states[i])
        if runs is None:  # its predicate may be false: the state also passes unchanged
            out = _join(out, states[i])
        for rule, origin in broken:
            found[i, rule] = min(origin, found.get((i, rule), origin))
        for j in _next(instrs, labels, i, runs):
            joined = _join(states[j], out)
            if joined != states[j]:
                states[j] = joined
                work.append(j)
    return found


def _findings(name: str, instrs, found: dict) -> list[Finding]:
    findings = []
    for (i, rule), origin in sorted(found.items()):
        ins, src = instrs[i], instrs[origin]
        findings.append(Finding(name, rule, ins.line, ins.text, src.line, src.text, ins.source, src.source))
    return findings


def _files(ptx: str) -> dict[str, str]:
    return {
        str(_integer(index)): path
        for index, path in re.findall(
            rf'^\s*\.file\s+({_UINT}U?)\s+"([^"]+)"',
            _strip_comments(ptx, keep_strings=True),
            flags=re.MULTILINE,
        )
    }


def check_tcgen05_sync(ptx: str, *, teardown_barrier: int | None = None) -> list[Finding]:
    """Thread-sync and drain findings of every kernel in the PTX module ``ptx`` (see the module
    docstring). ``teardown_barrier``: the named-barrier ID of the TMEM teardown rendezvous, to
    check for undrained TMEM loads/stores and possible orphaned S-to-T copies. An empty result
    is not proof of cross-warp copy completion. A module without an ``.entry`` body, or one
    whose functions do not parse, raises ``ValueError``."""
    files, findings = _files(ptx), []
    transfer = partial(_transfer, teardown_barrier=teardown_barrier)
    for name, first, body, directives in _kernels(ptx):
        instrs, labels = _parse(body, first, files)
        if instrs:
            found = _may_analysis(instrs, labels, {}, transfer, 5)
            if teardown_barrier is not None and any(i.opcode.startswith("tcgen05.cp.") for i in instrs):
                found.update(_copy_drains(instrs, labels, directives, teardown_barrier))
            findings += _findings(name, instrs, found)
    return findings


# ---- the paths of one thread -----------------------------------------------------------
#
# A register whose value follows from the thread ID alone (the warp index, a lane test, a
# role's warp range) is a constant of each thread, so a branch or guard on it is decided.

_LANES = range(32)
_BLOCK = re.compile(r"\.reqntid\s+([^.;{]*)")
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
        literal = _integer(o)
        if literal is not None:  # any nonzero predicate constant is true
            return (int(literal != 0) if typed and typed.group(1) is None else literal,) * 32
        if o.partition(".")[0] in values:  # written, or declared with a special register's name
            return values.get(o)  # a vector component (a dotted name) is never a known value
        return special.get(o)

    args = [operand(o) for o in ins.operands[1:]]
    if ins.opcode in ("or.pred", "and.pred"):
        # A warp excluded by its role guard cannot enter even when the CTA rank is unknown.
        decisive = (int(ins.opcode == "or.pred"),) * 32
        if decisive in args:
            return decisive
    if not typed or not args or any(a is None for a in args):
        return None
    bits = int(typed.group(2) or 1)
    mask, signed = (1 << bits) - 1, typed.group(1) == "s"

    def number(v: int) -> int:
        v &= mask
        return v - (1 << bits) if signed and v >> (bits - 1) else v

    def lanes(fn) -> tuple[int, ...]:
        # Keep the sign: a signed result is sign-extended into a wider register.
        return tuple(number(int(fn(*(number(a[lane]) for a in args)))) for lane in _LANES)

    name = ins.opcode[: typed.start()]
    match name.split(".", 1)[0], len(args):
        case "mov", 1:
            return lanes(lambda a: a)
        case "not", 1:
            return lanes(lambda a: ~a)
        case "shl" | "shr", 2:  # the count is unsigned 32-bit whatever the type, and clamped
            counts = [min(bits, b & 0xFFFFFFFF) for b in args[1]]
            shift = int.__lshift__ if name == "shl" else int.__rshift__  # arithmetic if signed
            return tuple(number(shift(number(a), b)) for a, b in zip(args[0], counts, strict=True))
        case "setp", 2 if name[5:] in _COMPARE:
            return lanes(_COMPARE[name[5:]])
        case "mad", 3 if name == "mad.lo":
            return lanes(lambda a, b, c: a * b + c)
        case "selp", 3:
            return tuple(number(a if p else b) for a, b, p in zip(*args, strict=True))
        case "shfl", 4 if name == "shfl.sync.idx":
            source, index, clamp, members = args
            if len(set(index)) == 1 and 0 <= index[0] < 32 and set(clamp) == {31}:
                if set(members) <= {-1, 0xFFFFFFFF}:  # every lane reads lane ``index``
                    return (source[index[0]],) * 32
        case _, 2 if name in _BINARY:
            return lanes(_BINARY[name])
    return None


def _lane_values(instrs, labels, warp: int, threads: int) -> dict[str, tuple[int, ...] | None]:
    """The 32 lane values of each register that ``warp`` of a one-dimensional block of
    ``threads`` writes, None where they do not follow
    from the thread ID. A register holds one value if every instruction that the warp can run
    and that writes it gives that value, so the walk repeats until the values, and with them
    the instructions the warp can run, stop changing."""
    special = {"%tid.x": tuple(warp * 32 + lane for lane in _LANES), "%laneid": tuple(_LANES)}
    # libNVVM in CuTeDSL 4.6 and 4.7 flattens the thread ID without folding these.
    block = {"%tid.y": 0, "%tid.z": 0, "%ntid.x": threads, "%ntid.y": 1, "%ntid.z": 1}
    special |= {name: (value,) * 32 for name, value in block.items()}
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
        values = _lane_values(instrs, labels, warp, dims[0])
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
    mapped: bool


def _sole_definitions(instrs) -> dict[str, _Instr | None]:
    """The one unguarded instruction that writes each register, or None if there is no such one."""
    definitions = {}
    for ins in instrs:
        for reg in _results(ins):
            definitions[reg] = None if reg in definitions or ins.guard else ins
    return definitions


def _barrier_addresses(instrs, accesses: dict[int, str], *, across_ctas: bool = False) -> dict[int, _BarrierAddress]:
    """Match direct addresses and the same SMEM ring base + literal offset + 8*stage.

    A ring family can identify a *possible* peer handoff, not a matching stage or phase.
    Only look through single-definition registers; don't guess an alias for an unknown index.
    """
    definitions = _sole_definitions(instrs)

    def parts(reg, seen):
        op = definitions.get(reg)
        if not op or reg in seen:
            return reg, 0, "", False
        if across_ctas and op.opcode.startswith("mapa."):
            root, offset, index, _ = parts(op.operands[1], seen | {reg})
            return root, offset, index, True
        if op.opcode in ("add.s32", "add.u32", "add.s64", "add.u64"):
            a, b = op.operands[1:]
            for base, displacement in ((a, b), (b, a)):
                delta = _integer(displacement)
                stage = definitions.get(displacement)
                indexed = stage and stage.opcode == "shl.b32" and stage.operands[-1] == "3"
                if delta is not None or indexed:
                    root, offset, index, mapped = parts(base, seen | {reg})
                    if delta is None and (constant := _integer(stage.operands[1])) is not None:
                        delta = 8 * constant
                    if delta is not None:
                        return root, offset + delta, index, mapped
                    if not index:
                        return root, offset, stage.operands[1], mapped
        return reg, 0, "", False

    addresses = {}
    for i, operand in accesses.items():
        address = re.fullmatch(r"\[(%r(?:d)?\d+|\d+)(?:\s*\+\s*(\d+))?\]", operand)
        if address:
            base, offset, stage, mapped = parts(address[1], set())
            displacement = _integer(address[2] or "0")
            # Without reaching definitions a register assigned in two roles is not a common
            # base. Leave other address spellings (e.g. inline-asm locals) unrecognized.
            stable = base not in definitions or definitions[base] is not None
            family = (base, offset + displacement, bool(stage)) if stable else None
            addresses[i] = _BarrierAddress(address[1], displacement, family, mapped)
    return addresses


# Register arithmetic can be scheduled into the release pattern, but control flow,
# memory operations and other synchronizations delimit it.
_RELEASE_BOUNDARY = re.compile(
    r"(?:bra|brx|call|ret|exit|trap|ld\w*|st\w*|atom|red|cp|multimem|prefetch\w*|su(?:ld|st|red)|tex|tld4|"
    r"tcgen05|wgmma|bar|barrier|mbarrier|membar|fence|griddepcontrol)\b"
)


def _fenced_by(instrs, entries: set[int], i: int, fence: str) -> bool:
    """Look past register and peer-address setup, but never across a branch target."""
    while i > 0 and i not in entries:
        i -= 1
        ins = instrs[i]
        if ins.opcode == fence:
            return ins.guard is None
        if _RELEASE_BOUNDARY.match(ins.opcode):
            return False
    return False


def _dealloc_handshake(instrs, labels, i: int, addresses: dict) -> bool:
    """Whether arrival ``i`` is a pair's TMEM free: tcgen05 fence, arrival, cluster wait on the same
    barrier, tcgen05 fence, dealloc. It publishes tcgen05 accesses only, which the fences order.

    Every path from the arrival must see a probe succeed, then fence, before it deallocates. A
    path's state is ``(ready, fenced, facts)``; a fact ``(p, v)`` says that the last probe succeeded
    if and only if predicate ``p`` is ``v``."""
    arrival = addresses.get(i)
    if not (arrival and arrival.mapped and arrival.family):
        return False
    if not _fenced_by(instrs, set(labels.values()), i, "tcgen05.fence::before_thread_sync"):
        return False
    freed = False
    work, seen = [(j, False, False, frozenset()) for j in _next(instrs, labels, i, True)], set()
    while work:
        state = work.pop()
        if state in seen:
            continue
        seen.add(state)
        j, ready, fenced, facts = state
        ins = instrs[j]
        op, guard = ins.opcode, ins.guard
        if op in ("bra", "bra.uni"):
            for taken in (True, False) if guard else (True,):
                hit = guard and (guard[0], guard[1] == taken) in facts
                work += [(k, ready or bool(hit), fenced, facts) for k in _next(instrs, labels, j, taken)]
            continue
        if op.startswith("tcgen05.dealloc.cta_group::2."):
            if not fenced or guard:
                return False
            freed = True
            continue
        known = dict(facts)
        written = _results(ins)
        facts = frozenset(fact for fact in facts if fact[0] not in written)
        if op.startswith("mbarrier.try_wait.") and ".cluster." in op and not guard:
            wait = addresses.get(j)
            if not (wait and wait.family == arrival.family):
                return False
            facts = frozenset({(ins.operands[0], True)})
        elif op == "tcgen05.fence::after_thread_sync" and not guard:
            fenced = ready
        elif _RELEASE_BOUNDARY.match(op):
            return False
        elif op == "not.pred" and not guard and ins.operands[1] in known:
            facts |= {(ins.operands[0], not known[ins.operands[1]])}
        work += [(k, ready, fenced, facts) for k in _next(instrs, labels, j, True)]
    return freed


def _cluster_transfer(ins: _Instr, index: int, state: tuple, *, remote: set[int]) -> tuple[tuple, list]:
    """Track stores by the arriving lane. A warp election or barrier is not a lane fence."""
    op = ins.opcode
    if (
        op.startswith(
            (
                "membar.",
                "fence.acq_rel.",
                "fence.sc.",
                "fence.release.sync_restrict::shared::cta.",
                "fence.proxy.async.shared::",
                "fence.proxy.async::generic.release.sync_restrict::shared::cta.cluster",
                "mbarrier.arrive.release.cluster.",
                "mbarrier.arrive_drop.release.cluster.",
            )
        )
        or op == "fence.proxy.async"
    ):
        return (None,), []
    if _SHARED_STORE.match(op):
        return (index,), []
    if index in remote and state[0] is not None:
        return state, [("cluster-store", state[0])]
    return state, []


def check_cluster_arrivals(ptx: str, *, count_only_offsets: Collection[int] = ()) -> list[Finding]:
    """Check restricted fence pairs, remote arrival scopes and per-lane store ordering.

    ``count_only_offsets`` lists SMEM byte offsets of barriers known not to publish the
    lane's SMEM stores. Each literal offset exempts the store check on any base register
    and indexing mode (including a whole dynamically indexed ring), never scope or fence pairing.
    Like ``check_bulk_copies``, this sees neither other lanes' stores nor generic addresses
    for stores. It does not establish proxy ordering for an MMA or identify payloads.

    A pair's TMEM dealloc handshake is exempt from the fence and store checks: it publishes no SMEM.

    ``.shared::cluster`` selects the address space, not the release scope (default CTA).
    Match barrier families across roles via ``mapa`` and SMEM offsets, not ranks or phases.
    Both addresses must have the same base, literal offset and indexing mode; a fixed stage
    does not match a dynamic stage, and unresolved aliases are not checked.
    """
    files, findings = _files(ptx), []
    for name, first, body, directives in _kernels(ptx):
        instrs, labels = _parse(body, first, files)
        entries = set(labels.values())
        waits, arrivals, found = {}, {}, {}
        for i, ins in enumerate(instrs):
            op = ins.opcode
            if op.startswith(("mbarrier.try_wait.", "mbarrier.test_wait.")):
                waits[i] = ins.operands[1]
                if ".relaxed.cluster." in op and (
                    i + 1 == len(instrs)
                    or instrs[i + 1].guard is not None
                    or instrs[i + 1].opcode != "fence.acquire.sync_restrict::shared::cluster.cluster"
                ):
                    found[i, "cluster-fence"] = i
            elif op.startswith(("mbarrier.arrive.", "mbarrier.arrive_drop.")):
                arrivals[i] = ins.operands[1]
        addresses = _barrier_addresses(instrs, waits | arrivals, across_ctas=True)
        by_family = {}
        for i in waits:
            if (addr := addresses.get(i)) and addr.family is not None:
                by_family.setdefault(addr.family, []).append(i)
        remote = set()
        for i in arrivals:
            op, addr = instrs[i].opcode, addresses.get(i)
            relaxed = ".relaxed.cluster." in op
            handshake = relaxed and _dealloc_handshake(instrs, labels, i, addresses)
            if relaxed and not handshake:
                if not _fenced_by(instrs, entries, i, "fence.release.sync_restrict::shared::cta.cluster"):
                    found[i, "cluster-fence"] = i
            # An expect_tx arm precedes the st.async payload and cannot publish it (PTX §8.8).
            publishes = (
                ".expect_tx." not in op
                and not handshake
                and (".shared::cluster." in op or ".multicast" in op or (addr and addr.mapped))
            )
            if addr and addr.family is not None:
                for j in by_family.get(addr.family, ()):
                    wait = instrs[j].opcode
                    # All RMWs on a restricted handoff must agree, even a local arrival.
                    if (".relaxed.cluster." in wait and not relaxed) or (
                        (publishes or relaxed) and (".cluster." in op) != (".cluster." in wait)
                    ):
                        found[i, "cluster-arrive"] = j
                        break
                if addr.family[1] in count_only_offsets:
                    continue
            if publishes:
                remote.add(i)
        if remote:
            transfer = partial(_cluster_transfer, remote=remote)
            for decided in _threads(instrs, labels, directives):
                found.update(_may_analysis(instrs, labels, decided, transfer, 1))
        findings += _findings(name, instrs, found)
    return findings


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

    A commit in the copy's CTA group is a candidate when the issuer subsequently spin-waits
    on its barrier or another participant can wait on its ring before teardown. This is a
    diagnostic, not proof of a matched epoch: peer path feasibility, dynamic slots, parity
    and indirect handoffs are not proved. The check does not depend on a copy atom, scale
    layout or loop trip count.
    """
    ends = {i for i, ins in enumerate(instrs) if _BARRIER_SYNC.match(ins.opcode) and _first_int(ins) == teardown}
    if not ends:
        return {}
    waits = _barrier_addresses(
        instrs,
        {i: ins.operands[1] for i, ins in enumerate(instrs) if _blocking_wait(instrs, labels, i)},
    )
    # A wait on the right barrier cannot make a commit track the wrong CTA group.
    commits_by_group = {}
    for group in ("cta_group::1", "cta_group::2"):
        commit = f"tcgen05.commit.{group}.mbarrier::arrive::one"
        forms = (f"{commit}.b64", f"{commit}.shared::cluster.b64")
        commits_by_group[group] = _barrier_addresses(
            instrs, {i: ins.operands[0] for i, ins in enumerate(instrs) if ins.opcode in forms}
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
                commits=commits_by_group.get(instrs[origin].opcode.split(".")[2], {}),
                waits=waits,
                peer_waits=peers,
            )
            for end in arrivals:
                key = end, "copy-drain"
                findings[key] = min(origin, findings.get(key, origin))
    return findings


# ---- bulk copies out of shared memory --------------------------------------------------

# The CTA's shared memory is the second, source, state space of the copy.
_READS_SHARED = re.compile(r"cp(?:\.reduce)?\.async\.bulk\..*(?:global|shared::cluster)\.shared::cta")
_SHARED_STORE = re.compile(r"stmatrix\.|(?:st|atom|red)\.(?:(?!async\.)[\w:]+\.)*?shared(?:::\w+)?(?:\.|$)")
# The earliest shared store since a proxy fence, bulk read since a commit, and committed bulk
# read since a wait for every group.
_WRITTEN, _ISSUED, _GROUPED = range(3)


def _bulk_transfer(ins: _Instr, index: int, state: tuple) -> tuple[tuple, list]:
    state, broken = list(state), []
    op = ins.opcode
    if _READS_SHARED.match(op):
        if state[_WRITTEN] is not None:
            broken.append(("proxy", state[_WRITTEN]))
        if "bulk_group" in op and state[_ISSUED] is None:  # else it completes on an mbarrier
            state[_ISSUED] = index
    elif op == "cp.async.bulk.commit_group":
        reading = [i for i in (state[_ISSUED], state[_GROUPED]) if i is not None]
        state[_ISSUED], state[_GROUPED] = None, min(reading, default=None)
    elif op.startswith("cp.async.bulk.wait_group") and _first_int(ins) == 0:
        state[_GROUPED] = None
    elif op == "fence.proxy.async" or op.startswith("fence.proxy.async.shared::"):
        state[_WRITTEN] = None
    elif _SHARED_STORE.match(op):
        state[_WRITTEN] = index if state[_WRITTEN] is None else state[_WRITTEN]
    elif op in _RETURNS:
        reading = [i for i in (state[_ISSUED], state[_GROUPED]) if i is not None]
        if reading:
            broken.append(("exit", min(reading)))
    return tuple(state), broken


def check_bulk_copies(ptx: str) -> list[Finding]:
    """``proxy`` and ``exit`` findings of every kernel in the PTX module ``ptx`` (see the module
    docstring), on the paths each of its threads can take. Raises like ``check_tcgen05_sync``."""
    return _thread_findings(ptx, lambda *_: (_bulk_transfer, 3))


def _thread_findings(
    ptx: str, analysis: Callable[[list[_Instr], dict[str, int]], tuple[Callable, int]]
) -> list[Finding]:
    """The findings on the paths each thread of each kernel can take (``_threads``). ``analysis``
    gives a kernel's transfer function and flag count for ``_may_analysis`` from its instructions and labels."""
    files, findings = _files(ptx), []
    for name, first, body, directives in _kernels(ptx):
        instrs, labels = _parse(body, first, files)
        found: dict = {}
        transfer, flags = analysis(instrs, labels)
        for decided in _threads(instrs, labels, directives) if instrs else ():
            for key, origin in _may_analysis(instrs, labels, decided, transfer, flags).items():
                found[key] = min(origin, found.get(key, origin))
        findings += _findings(name, instrs, found)
    return findings


# ---- TMEM handoffs at thread signals ----

_TMEM_SHAPES = frozenset(("16x64b", "16x128b", "16x256b", "32x32b", "16x32bx2"))
_TMEM_NUMS = frozenset(f"x{2**k}" for k in range(8))
_TMEM_PACK = {"ld": "pack::16b", "st": "unpack::16b"}


def _tmem_access(ins: _Instr) -> str | None:
    """``"ld"`` or ``"st"`` for the ``tcgen05.ld``/``st.sync.aligned.<shape>.<num>[.pack::16b |
    .unpack::16b].b32`` forms (9.7.18.8-9), which PTX ISA 9.7.18.6.2 pipelines with each other, in
    any qualifier order; ``"other-ld"`` for a ``ld.red`` or ``spcompress`` load, which completes only
    with its own wait::ld; None for an instruction that is neither. Another ``tcgen05.ld``/``st``
    spelling raises: what completes it is unknown."""
    base, _, rest = ins.opcode.partition(".")
    kind, _, rest = rest.partition(".")
    if base != "tcgen05" or kind not in ("ld", "st"):
        return None
    qualifiers = rest.split(".")
    if kind == "ld" and {"red", "spcompress"} & set(qualifiers):
        return "other-ld"
    plain = set(qualifiers) - {_TMEM_PACK[kind]}
    if (
        len(set(qualifiers)) == len(qualifiers)
        and len(plain & _TMEM_SHAPES) == len(plain & _TMEM_NUMS) == 1
        and plain - _TMEM_SHAPES - _TMEM_NUMS == {"sync", "aligned", "b32"}
    ):
        return kind
    raise ValueError(f"PTX line {ins.line}: unrecognized TMEM {'load' if kind == 'ld' else 'store'} {ins.opcode!r}")


_COMPLETION_FLAGS = 4
_THREAD_ARRIVE = re.compile(r"mbarrier\.arrive(?:_drop)?\b")


def _tmem_completion(ins: _Instr, index: int, state: tuple) -> tuple:
    """The TMEM accesses of this thread not yet completed after ``ins`` (instruction ``index``), as
    flags: the earliest uncompleted pipelined load (``_tmem_access``), other load and store, and
    the earliest load that either wait completes: one a later store pipelines
    (``tcgen05.ld.sync.aligned`` -> ``tcgen05.st.sync.aligned``, PTX ISA 9.7.18.6.2), so the
    store's ``wait::st`` completes it too. A store followed by a pipelined load still needs its own
    ``wait::st``: ``wait::ld`` waits for prior loads (9.7.18.8.5), and the same-thread example of
    9.7.18.6.4.2 waits for the store before the load. That order is reported though it may be
    complete, a known false alarm."""
    loaded, other_load, stored, pipelined = state
    op = ins.opcode
    if op == "tcgen05.wait::ld.sync.aligned":
        loaded = other_load = pipelined = None
    elif op == "tcgen05.wait::st.sync.aligned":
        stored = pipelined = None
    match _tmem_access(ins):
        case "ld":
            loaded = index if loaded is None else loaded
        case "other-ld":
            other_load = index if other_load is None else other_load
        case "st":
            stored = index if stored is None else stored
            pipelined, loaded = _earliest(pipelined, loaded), None
    return loaded, other_load, stored, pipelined


def _handoff_transfer(ins: _Instr, index: int, state: tuple) -> tuple[tuple, list]:
    """A thread arrive reached with an uncompleted TMEM access (``_tmem_completion``) breaks
    ``tmem-drain``. One that ``unchecked("tmem-drain")`` tagged is recorded as ``tmem-waived`` instead,
    and as ``tmem-waiver`` on a path with nothing to waive."""
    broken = []
    if _THREAD_ARRIVE.match(ins.opcode):
        tagged, origin = ins.operands[0].startswith(TMEM_DRAIN_TAG), _earliest(*state)
        if origin is not None:
            broken.append(("tmem-waived" if tagged else "tmem-drain", origin))
        elif tagged:
            broken.append(("tmem-waiver", index))
    return _tmem_completion(ins, index, state), broken


def _earliest(*flags: int | None) -> int | None:
    return min((i for i in flags if i is not None), default=None)


def check_tmem_handoffs(ptx: str) -> list[Finding]:
    """``tmem-drain`` findings of every kernel in ``ptx``: a thread mbarrier arrive reachable from the
    thread's own ``tcgen05.ld``/``st`` without its completing wait. The PTX does not say who waits, so every
    thread arrive counts except those ``unchecked("tmem-drain")`` tagged. Named barriers, commits and
    copy completions are not checked. A waiver none of whose arrives a path
    reaches with such an access is a ``tmem-waiver`` finding. Paths and errors as for ``check_bulk_copies``."""
    found = _thread_findings(ptx, lambda *_: (_handoff_transfer, _COMPLETION_FLAGS))

    def waiver(f: Finding) -> tuple[str, str]:  # the compiler may copy a waived arrive: judge them together
        return f.kernel, f.text.split()[1]

    used = {waiver(f) for f in found if f.rule == "tmem-waived"}
    stale = [f for f in found if f.rule == "tmem-waiver" and waiver(f) not in used]
    return [f for f in found if f.rule == "tmem-drain"] + stale


# ---- cp.async copies at thread signals ----

# A copy into shared memory, not a bulk (TMA) copy or a group or barrier operation.
_CP_ASYNC = re.compile(r"cp\.async\.(?!bulk\.|mbarrier\.|commit_group\b|wait_group\b|wait_all\b)")


def _shared_symbol(ptx: str) -> str | None:
    """The module's shared-memory symbol, which starts at SMEM offset 0, or None unless it declares
    exactly one: the start of several depends on their layout."""
    declared = re.findall(r"(?<![\w:])\.shared\s([^;]*);", _strip_comments(ptx, keep_strings=False))
    only = re.fullmatch(r"[^,]*?([\w$]+)\s*(?:\[\d*\])?\s*", declared[0]) if len(declared) == 1 else None
    return only and only[1]


def _holds(symbol: str | None, source: str, definitions: dict[str, _Instr | None]) -> bool:
    """Whether ``source`` is ``symbol``'s address, through moves and broadcasts to the warp."""
    seen = set()
    while (ins := definitions.get(source)) and source not in seen and ins.opcode.startswith(("mov.", "shfl.sync.idx.")):
        seen.add(source)
        source = ins.operands[1]
    return source == symbol and source not in definitions  # a register can shadow the symbol


def _warp_releases(instrs, entries: set[int], unordered: set[int]) -> set[int]:
    """The elections of ``Warps`` commits: a full-warp sync directly precedes one, and an arrive outside
    ``unordered`` is the next synchronization after it. The sync orders every lane's memory accesses before
    that arrive (PTX ISA, bar.warp.sync), so it hands over the stores of all 32."""
    if any(_first_int(x) not in (-1, 0xFFFFFFFF) for x in instrs if x.opcode == "bar.warp.sync"):
        return set()
    found = set()
    for i, ins in enumerate(instrs):
        if ins.opcode == "elect.sync" and _fenced_by(instrs, entries, i, "bar.warp.sync"):
            j = i + 1
            while j < len(instrs) and (
                instrs[j].opcode.startswith("fence.")
                or (instrs[j].opcode.startswith("bra") and instrs[j].guard)  # the lanes that are not elected skip
                or not _RELEASE_BOUNDARY.match(instrs[j].opcode)
            ):
                j += 1
            if j < len(instrs) and _THREAD_ARRIVE.match(instrs[j].opcode) and j not in unordered:
                found.add(i)
    return found


def _cp_async_transfer(
    ins: _Instr, index: int, state: tuple, *, allowed: set[int], unordered: set[int], warp_releases: set[int]
) -> tuple[tuple, list]:
    """``state`` is the earliest shared store that no thread signal followed, then the earliest copy that
    may be in flight per age, the number of commits since it was issued: 0 is not in a group yet,
    1 is in the newest group, and the last entry holds every older one. The ages are kept apart
    because a wait completes only the older groups. The ``allowed`` arrives may leave the newest group
    pending, and the ``unordered`` ones signal without releasing the thread's stores. The elections
    in ``warp_releases`` hand over the stores of the lanes that do not arrive."""
    op, stored, copies = ins.opcode, state[0], state[1:]
    landed, broken = (None,) * len(copies), []
    if op == "cp.async.commit_group":
        copies = (None, *copies[:-2], _earliest(*copies[-2:]))
    elif op == "cp.async.wait_group":
        pending = _first_int(ins) + 1
        copies = copies[:pending] + landed[pending:]
    elif op == "cp.async.wait_all":
        copies = landed
    elif op.startswith("cp.async.mbarrier.arrive"):
        if stored is not None:
            broken.append(("cp-async-store", stored))
        copies = landed  # the hardware arrives once every prior copy lands: that barrier hands them over
    elif _CP_ASYNC.match(op):
        copies = (_earliest(copies[0], index), *copies[1:])
    elif index in warp_releases:
        stored = None
    elif _THREAD_ARRIVE.match(op):
        early = _earliest(copies[0], *copies[2 if index in allowed else 1 :])
        if early is not None:
            broken.append(("cp-async", early))
        stored = stored if index in unordered else None
    elif _BARRIER_ARRIVE.match(op) or _BARRIER_SYNC.match(op):
        stored = None
    elif _SHARED_STORE.match(op):
        stored = index if stored is None else stored
    elif op in _RETURNS and copies[0] is not None:
        broken.append(("cp-async-exit", copies[0]))
    return (stored, *copies), broken


def check_cp_async_handoffs(ptx: str, *, in_flight_offsets: Collection[int] = ()) -> list[Finding]:
    """The ``cp.async`` copies of each thread of every kernel in ``ptx``:

    - ``cp-async``: a thread mbarrier arrive reachable while one of the thread's own copies may be in
      flight. Complete them with ``cp.async.wait_all``, or a commit and ``cp.async.wait_group 0``, or let the
      hardware arrive (``cp.async.mbarrier.arrive[.noinc]``), which takes every prior copy of the thread
      off this check;
    - ``cp-async-exit``: a return reachable with a copy in no group and tracked by no hardware arrival, so
      that nothing can have waited for it, such as one issued after its stage was committed. A group
      still pending there is not reported;
    - ``cp-async-store``: a hardware arrival reachable from the thread's own shared store with no arrive or
      named-barrier signal in between to hand it over (a relaxed arrive does so only behind its
      restricted release fence). The arrival waits for the copies only: PTX gives it
      no release semantics for ``st.shared``.

    PTX does not say which copies fill the stage an arrive publishes, so every arrive counts.
    ``in_flight_offsets`` lists the SMEM byte offsets of barriers whose arrives publish older copies, or
    none: the newest group may still be pending there, but no older one and no copy outside a group. An
    offset covers the barrier in this CTA or a peer, and every barrier indexed at run time from it;
    stages addressed one by one need an entry each. An address that does not trace back to the
    module's only shared symbol gets no allowance.

    Any ordinary arrive counts as handing over the stores before it, whatever stage they fill. A ``Warps``
    commit hands over the stores of all its lanes.

    Not checked: copies handed over by a named barrier, other threads' copies, whether the hardware
    arrival names the right barrier, and the proxy fence an MMA reader needs. Paths and errors as for
    ``check_bulk_copies``."""
    symbol = _shared_symbol(ptx)

    def analysis(instrs: list[_Instr], labels: dict[str, int]):
        waits = [_first_int(ins) for ins in instrs if ins.opcode == "cp.async.wait_group"]
        if any(n is None or n < 0 for n in waits):
            raise ValueError("cp.async.wait_group needs a non-negative literal group count")
        arrives = {i: ins.operands[1] for i, ins in enumerate(instrs) if _THREAD_ARRIVE.match(ins.opcode)}
        definitions = _sole_definitions(instrs)
        allowed = {
            i
            for i, address in _barrier_addresses(instrs, arrives, across_ctas=True).items()
            if address.family
            and address.family[1] in in_flight_offsets
            and _holds(symbol, address.family[0], definitions)
        }
        entries, fence = set(labels.values()), "fence.release.sync_restrict::shared::cta.cluster"
        unordered = {
            i for i in arrives if ".relaxed." in instrs[i].opcode and not _fenced_by(instrs, entries, i, fence)
        }
        # Uncommitted, one age per group that a wait or an arrive may leave pending, and all older ones.
        ages = 2 + max([1, *waits])
        warp_releases = _warp_releases(instrs, entries, unordered)
        return partial(_cp_async_transfer, allowed=allowed, unordered=unordered, warp_releases=warp_releases), 1 + ages

    return _thread_findings(ptx, analysis)


def check_all(
    ptx: str,
    *,
    teardown_barrier: int,
    count_only_offsets: Collection[int] = (),
    in_flight_offsets: Collection[int] = (),
) -> list[Finding]:
    """Run the synchronization, TMEM handoff, bulk copy, ``cp.async`` and cluster arrival checks."""
    findings = check_tcgen05_sync(ptx, teardown_barrier=teardown_barrier)
    findings.extend(check_tmem_handoffs(ptx))
    findings.extend(check_bulk_copies(ptx))
    findings.extend(check_cp_async_handoffs(ptx, in_flight_offsets=in_flight_offsets))
    findings.extend(check_cluster_arrivals(ptx, count_only_offsets=count_only_offsets))
    return findings


# ---- system-scope symmetric-memory handoffs --------------------------------------------

_SYS_PAYLOAD = {
    "store": "st.global.u32",
    "load": "ld.global.u32",
    "put": "cp.async.bulk.global.shared::cta.bulk_group",
    "get": "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes",
}
_SYS_SIGNALS = {
    "wait": ("ld.acquire.sys.global.u64", "ld.relaxed.sys.global.u64"),
    "release": ("st.release.sys.global.u64", "st.relaxed.sys.global.u64"),
}


def _sys_markers(ptx: str) -> dict[int, str]:
    """Only lowering annotations identify symmetric accesses; cursor loads are also global u64."""
    markers = {}
    for comment in _COMMENTS_AND_STRINGS.finditer(ptx):
        if comment[0].startswith("// sys_comm:"):
            line = _line(ptx, comment.start())
            site = comment[0].split(":", 1)[1].strip()
            if site not in _SYS_SIGNALS and site not in _SYS_PAYLOAD:
                raise ValueError(f"PTX line {line}: unknown sys_comm site {site!r}")
            markers[line] = site
    if not markers:
        raise ValueError("no sys_comm sites in PTX")
    return markers


@dataclass(frozen=True)
class _SysState:
    """One path of one issuer. Keep the poll's success edge distinct from the retry edge."""

    poll: int | None = None
    matched: bool = False
    acquired: bool = False
    alias_acquired: bool = False
    proxy: bool = False
    last: int | None = None  # last payload access or completion the release must cover
    fenced: bool = False
    alias_released: bool = False
    issued: int | None = None
    grouped: int | None = None
    arm: int | None = None  # arrival producing the current load's phase token
    get: int | None = None


def _sys_success(instrs, labels, sites: dict[int, str]) -> dict[int, bool]:
    """For a poll followed by setp and a branch, which edge observed equality?"""
    entries = set(labels.values())
    success = {}
    for i, site in sites.items():
        if site != "wait" or i + 2 >= len(instrs) or entries.intersection((i + 1, i + 2)):
            continue
        load, compare, branch = instrs[i : i + 3]
        if (
            not compare.guard
            and compare.opcode in ("setp.eq.u64", "setp.ne.u64")
            and len(load.operands) == 2
            and compare.operands[1:].count(load.operands[0]) == 1
            and branch.opcode in ("bra", "bra.uni")
            and branch.guard
            and branch.guard[0] == compare.operands[0]
        ):
            success[i + 2] = branch.guard[1] == (compare.opcode == "setp.eq.u64")
    return success


def _sys_paths(instrs, labels, decided, sites, success, aliased, found):
    """Follow both outcomes of unknown guards. Only the successful edge can start an acquire.
    Keep paths separate at joins: a load's arm, issue and successful wait must all match on
    the same path, including on a back edge. Every state component ranges over static sites.
    """
    seen, work = set(), [(0, _SysState())]

    def report(rule: str, origin: int | None) -> None:
        origin = i if origin is None else origin
        found[i, rule] = min(origin, found.get((i, rule), origin))

    while work:
        i, state = work.pop()
        if (i, state) in seen:
            continue
        seen.add((i, state))
        ins, site = instrs[i], sites.get(i)
        op, args = ins.opcode, ins.operands
        runs = decided.get(i) if ins.guard else True
        if i in success and state.poll == i - 2:
            for taken in (True, False) if runs is None else (runs,):
                out = state
                if taken == success[i]:
                    direct = instrs[state.poll].opcode != "ld.relaxed.sys.global.u64"
                    out = replace(state, matched=True, acquired=direct)
                work.extend((j, out) for j in _next(instrs, labels, i, taken))
            continue
        if runs is not True:
            work.extend((j, state) for j in _next(instrs, labels, i, False))
            if runs is False:
                continue

        if site in _SYS_SIGNALS and op not in _SYS_SIGNALS[site]:
            report("sys-scope", i)
        payload = site in _SYS_PAYLOAD
        end = site == "release" or op in _RETURNS
        if site == "wait" and state.matched:
            report("sys-pattern", state.poll)  # overlapping handoffs cannot be paired
        if site == "release" and state.poll is not None and state.last is None:
            report("sys-pattern", state.poll)  # missing payload site
        if (site == "wait" or op in _RETURNS) and state.last is not None:
            report("sys-pattern", state.last)  # missing release site
        if payload or (end and state.poll is not None and state.last is None):
            if not state.acquired:
                report("sys-pattern", state.poll)
            if aliased and not state.alias_acquired:
                report("sys-alias", state.poll)
        if end:
            for debt in (state.issued, state.grouped, state.get):
                if debt is not None:
                    report("sys-drain", debt)

        if state.arm is not None:
            token, bar, size = instrs[state.arm].operands
            # A redefined register no longer names the same phase, address or byte count.
            if ins.scopes != instrs[state.arm].scopes or set(_results(ins)).intersection(
                (token, bar.strip("[]"), size)
            ):
                state = replace(state, arm=None)
        if site == "wait":
            state = _SysState(poll=i, issued=state.issued, grouped=state.grouped, get=state.get)
        elif site == "release":
            if op == "st.relaxed.sys.global.u64" and not state.fenced:
                report("sys-pattern", state.last)
            if aliased and not state.alias_released:
                report("sys-alias", state.last)
            # Signalling never pays an outstanding debt, even on an invalid path.
            state = _SysState(issued=state.issued, grouped=state.grouped, get=state.get)
        elif op == "fence.acq_rel.sys":
            state = replace(state, acquired=state.matched, fenced=True)
        elif op == "fence.proxy.alias.acquire.sys" and state.matched:
            state = replace(state, alias_acquired=True, proxy=False)
        elif op == "fence.proxy.alias.release.sys":
            state = replace(state, alias_released=True)
        elif op in ("fence.proxy.async.global", "fence.proxy.async") and state.acquired:
            state = replace(state, proxy=True)
        elif payload:
            if site in ("put", "get") and not state.proxy:
                report("sys-proxy", state.poll)
            if site == "put" and state.issued is None:
                state = replace(state, issued=i)
            if site == "get":
                if state.get is not None:
                    report("sys-drain", state.get)
                if state.arm is None or (args[3], args[2]) != instrs[state.arm].operands[1:]:
                    state = replace(state, arm=None)
                state = replace(state, get=i)
            state = replace(state, last=i, fenced=False, alias_released=False)
        elif op == "cp.async.bulk.commit_group" and state.issued is not None:
            state = replace(state, issued=None, grouped=state.issued if state.grouped is None else state.grouped)
        elif op == "cp.async.bulk.wait_group" and _first_int(ins) == 0 and state.grouped is not None:
            state = replace(state, grouped=None, last=i, fenced=False, alias_released=False)
        elif op == "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64" and state.get is None:
            state = replace(state, arm=i)
        elif (
            op == "mbarrier.try_wait.acquire.cta.shared::cta.b64"
            and state.get is not None
            and state.arm is not None
            and args[1:3] == (instrs[state.arm].operands[1], instrs[state.arm].operands[0])
            and _blocking_wait(instrs, labels, i)
        ):
            state = replace(state, get=None, arm=None, last=i, fenced=False, alias_released=False)
        work.extend((j, state) for j in _next(instrs, labels, i, True))


def check_sys_comm(ptx: str, *, aliased: bool = True) -> list[Finding]:
    """Check SysRing's single-issuer PTX templates, not reads-from or peer scheduling.

    Mark exactly one instruction per line with a trailing ``// sys_comm:wait``, ``:release``,
    ``:store``, ``:load``, ``:put`` or ``:get``. Each issuer serializes handoffs; other memory
    accesses (including local cursor updates) are not symmetric sites. A standalone poll
    or release is legal, but a poll followed by a release without a marked payload
    reports ``sys-pattern``. A successful poll cannot start another handoff before release.
    Missing module metadata, ambiguous lines and unsupported payloads raise. As in
    ``check_bulk_copies``, resolving lane guards requires a one-dimensional ``.reqntid``;
    unknown guards can run or skip. Require an equality branch on the polled value and
    a blocking acquire wait on the exact token, barrier and byte count of a bulk get.
    The caller owns marker coverage, pointer identity, epochs and mbarrier initialization.
    """
    markers, files, findings = _sys_markers(ptx), _files(ptx), []
    for name, first, body, directives in _kernels(ptx):
        instrs, labels = _parse(body, first, files)
        sites = {i: markers[ins.line] for i, ins in enumerate(instrs) if ins.line in markers}
        if not sites:
            continue
        for i, site in sites.items():
            ins = instrs[i]
            if markers.pop(ins.line, None) is None or (site in _SYS_PAYLOAD and ins.opcode != _SYS_PAYLOAD[site]):
                raise ValueError(f"PTX line {ins.line}: ambiguous or unsupported sys_comm:{site} site")
        success, found = _sys_success(instrs, labels, sites), {}
        for decided in _threads(instrs, labels, directives):
            _sys_paths(instrs, labels, decided, sites, success, aliased, found)
        findings += _findings(name, instrs, found)
    if markers:
        raise ValueError(f"PTX line {min(markers)}: unbound sys_comm marker")
    return findings


@contextmanager
def capture_ptx(directory: Path | str) -> Iterator[Path]:
    """Dump the PTX of every CuTeDSL compile inside the block into ``directory`` (created),
    as ``<n>.sm_*.ptx``. Compile through ``compile_fn.__wrapped__(...)``: a cached kernel
    produces no PTX."""
    from cutlass.base_dsl.compiler import Compiler

    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    original = Compiler.compile
    count = [0]

    def compile_with_ptx(self, module, pipeline, *args, **kwargs):
        if "cute-to-nvvm{" not in pipeline:
            raise RuntimeError("PTX capture requires the CuTeDSL cute-to-nvvm pipeline")
        option = f"dump-ptx-path='{out.resolve() / str(count[0])}' "
        count[0] += 1
        pipeline = re.sub(r"dump-ptx-path='[^']*'", "", pipeline)
        pipeline = pipeline.replace("cute-to-nvvm{", "cute-to-nvvm{" + option, 1)
        return original(self, module, pipeline, *args, **kwargs)

    Compiler.compile = compile_with_ptx
    try:
        yield out
    finally:
        Compiler.compile = original


def read_ptx(path: Path | str) -> str:
    """A dumped PTX file's text (CuTeDSL pads it with NUL bytes)."""
    return Path(path).read_bytes().rstrip(b"\x00").decode()
