"""Static checks of a kernel's PTX: tcgen05 thread-sync fences, the TMEM drains, bulk copies.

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
  ``tcgen05.ld``/``st`` without its completing ``tcgen05.wait::ld``/``wait::st``, under the
  completion rule of ``check_tmem_handoffs`` (``_tmem_completion``): a load followed by a
  pipelined store of the same thread completes with the store's wait, and a TMEM load or store
  spelling outside that rule raises;
- ``copy-drain`` (with ``teardown_barrier``): a possible issuer path from an S-to-T
  ``tcgen05.cp`` to teardown (or an exit bypassing it) without a commit with an identifiable
  completion handoff.
  See ``_copy_drain_check._copy_drains`` for the recognized waits and the limits of this diagnostic.

For ``drain`` the teardown is a barrier synchronization on ``teardown_barrier``; one whose barrier ID
is in a register counts wherever that register may hold it (see ``_teardowns``). ``copy-drain`` counts
only a ``bar.sync``, ``barrier.sync`` or ``barrier.cta.sync`` (qualifiers in that order)
whose first operand is the literal ID.

The ``after``, ``before`` and ``drain`` checks do not evaluate branch conditions or guards, so a
path through code that never runs on one thread (for example from one role's body into
another's) counts too, and a guarded instruction may or may not run: a guarded fence, commit or
wait completes nothing. A ``tcgen05`` instruction other than the fences, ``commit``, the waits
and allocation counts as an asynchronous operation, one a commit fences only if it is an
``mma``, ``cp`` or ``shift``. Calls (other than to ``__assertfail``, which
does not return) and indirect branches raise ``ValueError``: the check has no call summaries.
So does code that ``statements`` cannot classify, and a module it
cannot split into kernels: an unparsed function header, unbalanced braces,
or no ``.entry`` with a body. Kernels are found independent of line layout.
Acquire loads (flag spins) are not waits here, and only the teardown's completion of TMEM loads
and stores is checked here; ``check_tmem_handoffs`` checks an in-loop handoff's.
``bar.warp.sync`` (a warp's lanes converge) and ``griddepcontrol.wait`` (an earlier grid
finished) are neither signals nor waits here.

``check_bulk_copies`` checks the bulk copies whose source is the CTA's shared memory (a TMA
store, a ``cp.async.bulk`` or ``cp.reduce.async.bulk`` out of it), which a role body issues by
hand, classified by ``bulk_copy`` (a bulk copy it cannot classify raises), and reports:

- ``proxy``: such a copy reachable from the same thread's shared-memory store (a shared ``st``,
  ``atom`` or ``red``, ``stmatrix``, and the weak ``st.async`` that completes on an mbarrier,
  which writes through the generic proxy and may target the thread's own CTA) without a
  ``fence.proxy.async`` in between. The copy reads through the async proxy, which a generic store
  is not ordered before. The stored and the copied buffers are not compared, so an ``st.async``
  into another CTA counts like an unrelated ``st.shared``: a possible finding. A ``red.async``
  and a release ``st.async`` do not count: they write global memory, and a shared ``red.async``
  always another CTA. Neither a store by another thread nor one through a generic address
  (``st`` with no state space) is seen;
- ``exit``: a return reachable from such a copy that completes through a bulk group, without
  its ``cp.async.bulk.commit_group`` and a later ``cp.async.bulk.wait_group[.read] 0``: the copy
  may still read shared memory when the thread returns, and PTX states no drain there. The
  entry's return is the only boundary seen: a role inlined before it is not one.

These rules leave out the paths that a branch or guard on the thread ID rules out (see
``_threads``): a kernel dispatches its roles on the warp index, and a role tests one condition
twice (a store under ``if warp == 0``, its wait under another), so a path through every branch
crosses roles and pairs a store with a skipped wait. Values follow each path, so a register
rewritten later (a loop counter reusing it) keeps its value on the paths before. A condition on
anything else (data, ``elect.sync``, a register that paths reach with different values) is
taken both ways. A kernel without a one-dimensional ``.reqntid`` (its whole dimension list,
which may span lines) is checked on every path. In a block of ``.reqntid N, 1, 1``, %tid.y and
%tid.z are 0 and %ntid is (N, 1, 1), so a warp index computed from the linear thread ID is
decided too.

``check_executes`` answers a question about one kernel's ordering protocol rather than a rule:
for the threads it selects, does an instruction (a wait, a fence) execute on every path from one
point to another? It decides the same branches and guards as ``_threads``, also from the CTA
index and the kernel parameters it is given, so a guard that turns the instruction off for a
thread, or a data-dependent branch around it, leaves a path without it.

``check_tmem_handoffs`` reports ``tmem-drain``: a thread mbarrier arrive reachable from the same
thread's ``tcgen05.ld``/``st`` without its completing wait. It follows the same per-thread paths and
skips the arrives that ``unchecked("tmem-drain")`` respelled with its tag.

Every check but ``copy-drain`` reads kernel bodies through one lexer, ``statements``, which raises for
code it cannot classify rather than skipping it. ``copy-drain`` keeps the PTX reader it was validated
with (``_copy_drain_check``).

``capture_ptx`` dumps the PTX of the CuTeDSL compiles inside a block.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from attn_gym.warpdrive._copy_drain_check import copy_drains
from attn_gym.warpdrive._ptx_marks import TMEM_DRAIN_TAG
from attn_gym.warpdrive._ptx_statements import UINT, Statement, integer, statements, strip_comments

RULES = ("after", "before", "drain", "copy-drain", "tmem-drain", "proxy", "exit", "required")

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
_RELEASE = re.compile(r"^(?:st|red|atom)\.(?:\S*\.)?(?:release|acq_rel)\b")
_COMMITTED = ("tcgen05.mma", "tcgen05.cp", "tcgen05.shift")  # what a tcgen05.commit tracks
_NORETURN = ("__assertfail",)  # a failed device assert traps
# A thread arrive, the signal check_tmem_handoffs checks: mbarrier.arrive or arrive_drop, with
# .expect_tx, .noComplete and remote forms; cp.async.mbarrier.arrive (a copy's completion) is not one.
_THREAD_ARRIVE = re.compile(r"mbarrier\.arrive(?:_drop)?\b")


@dataclass(frozen=True)
class Finding:
    """``rule`` (one of ``RULES``) reported at PTX line ``line`` (``text``), reached from the
    operation at ``origin`` (``origin_text``). ``source``/``origin_source``: the ``file:line``
    of each from the PTX ``.loc`` directives (compile with ``CUTE_DSL_LINEINFO=1``), else "".
    ``thread``: the ``%tid.x`` of a thread that takes the path, where the check names one."""

    kernel: str
    rule: str
    line: int
    text: str
    origin: int
    origin_text: str
    source: str = ""
    origin_source: str = ""
    thread: int | None = None

    def describe(self) -> str:
        what = {
            "after": "tcgen05 operation after a synchronization without tcgen05.fence::after_thread_sync",
            "before": "signal after a tcgen05 operation without tcgen05.fence::before_thread_sync",
            "drain": "TMEM teardown rendezvous with an uncompleted tcgen05.ld/st",
            "copy-drain": "TMEM teardown or exit reachable from tcgen05.cp without a recognized "
            "completion handoff; check the copy's commit and who waits before deallocation",
            "tmem-drain": "mbarrier arrive before this thread's tcgen05.ld/st completed "
            "(tcgen05.wait::ld/st): the waiter, or a role it signals, may write loaded columns or read "
            "stored ones",
            "proxy": "bulk copy reads shared memory after this thread's store without fence.proxy.async",
            "exit": "return while a bulk copy may still read shared memory (no commit_group and wait_group 0)",
            "required": "reachable without the required instruction executing",
        }[self.rule]
        if self.thread is not None:
            what += f" in thread {self.thread}"
        here = f" ({self.source})" if self.source else ""
        there = f" ({self.origin_source})" if self.origin_source else ""
        return (
            f"{self.kernel}: {what}: line {self.line}{here} `{self.text[:80]}`, reached from "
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
    no_tmem_handoff: bool = False  # an arrive unchecked("tmem-drain") tagged


_FUNCTION = re.compile(r"(?<![\w$.])\.(?:entry|func)\b")
_HEADER = re.compile(r"\.(entry|func)\s*(?:\([^()]*\)\s*)?([A-Za-z_$%][\w$]*)\s*\(")
_BRACES = re.compile(r"[{};]")
_ENTRY_PRAGMA = re.compile(r'\.pragma\s*""(?:\s*,\s*"")*\s*\Z')


def _kernels(ptx: str) -> Iterator[tuple[str, int, str, str]]:
    """(name, the line number of the body's opening brace, the body, the directives between
    the header and the body) of each ``.entry``/``.func`` with a body, comments and string
    contents removed.

    Module-level statements end at ``;`` or a body's closing brace, wherever lines break: a
    header may span lines and a body may share its braces' lines. A function header that does
    not parse, unbalanced braces, or a module without an ``.entry`` body raise."""
    # Drop comments and string contents (.file paths, pragmas), keeping every line break.
    text = strip_comments(ptx, keep_strings=False)
    start, opened, depth, head, has_entry = 0, 0, 0, None, False
    for token in _BRACES.finditer(text):
        at, char = token.start(), token.group()
        if depth:
            depth += {"{": 1, "}": -1}.get(char, 0)
            if depth == 0 and head:  # a body closes; after an initializer the statement goes on
                has_entry = has_entry or head.group(1) == "entry"
                yield head.group(2), _line(text, opened), text[opened + 1 : at], text[head.end() : opened]
                start = at + 1
        elif char == ";":
            # A pragma between a function header and its body (``.entry k() .pragma "nounroll";``)
            # ends at ";", but the header still names the body that follows.
            if not (_ENTRY_PRAGMA.search(text, start, at) and _FUNCTION.search(text, start, at)):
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


_RETURNS = ("ret", "ret.uni", "exit")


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


_NUMBERED = re.compile(r"(.*?)(\d+)")
# The special registers' names (PTX ISA 10): a declared variable of one of them is not the
# hardware register.
_SPECIAL = re.compile(
    r"%(?:n?tid|laneid|n?warpid|n?ctaid|n?smid|gridid|n?clusterid|cluster_n?ctaid|cluster_n?ctarank"
    r"|is_explicit_cluster|lanemask_(?:eq|le|lt|ge|gt)|clock(?:64|_hi)?|globaltimer(?:_lo|_hi)?"
    r"|(?:total|aggr|dynamic)_smem_size|reserved_smem_offset_\w+|current_graph_exec|pm\d+(?:_64)?|envreg\d+)"
)


class _Scopes:
    """The variables each brace scope declares, so that a name resolves to its declaration: an
    inner scope's ``.reg .pred p`` is a different register from an outer ``p``, and an inner
    ``.param`` a different variable from a kernel parameter. A name declared in a nested scope is
    renamed ``name@scope``, which no PTX identifier spells, and so is a declared variable named
    like a special register (``.reg .b32 %laneid``), in any scope: the checks read the special
    registers' values from the thread, not what the code writes into such a variable. A
    declaration ``statements`` cannot read raises there: binding its names to an outer variable
    could prove a guard that never holds."""

    def __init__(self):
        # (prefix, count) per scope: a name, or with a count the range prefix0 to prefix<count-1>
        self.declared: dict[int, list[tuple[str, int | None]]] = {}

    def declare(self, statement: Statement) -> None:
        if statement.declares:
            self.declared.setdefault(statement.scopes[-1], []).extend(statement.declares)

    def _lookup(self, name: str, scopes: tuple[int, ...]) -> tuple[int | None, str]:
        """The scope declaring ``name`` (None if none does) and its canonical spelling. As ptxas
        reads a range, p01 and p1 both name p<2>'s p1, and p0<2> declares neither."""
        numbered = _NUMBERED.fullmatch(name)
        for scope in reversed(scopes):
            for prefix, count in self.declared.get(scope, ()):
                if count is None and name == prefix:
                    return scope, name
                if count is not None and numbered and numbered[1] == prefix and int(numbered[2]) < count:
                    return scope, f"{prefix}{int(numbered[2])}"
        return None, name

    def resolve(self, operand: str, scopes: tuple[int, ...]) -> str:
        """``operand`` with each variable spelled canonically and, where a nested scope declares
        it or it is named like a special register, renamed after its scope; the kernel body's
        other registers keep their names."""

        def rename(match: re.Match[str]) -> str:
            name, dot, component = match[0].partition(".")
            scope, name = self._lookup(name, scopes)
            renamed = scope is not None and (scope != scopes[0] or _SPECIAL.fullmatch(name))
            return f"{name}@{scope}{dot}{component}" if renamed else f"{name}{dot}{component}"

        return _REGISTER.sub(rename, operand)


def _parse(body: str, first: int, files: dict[int, str]):
    """The instructions and labels of a kernel body. Raises for a call or an indirect branch.
    A register declared in a nested scope (an inline-asm block) is renamed after its scope in
    operands and guards, so the checks never mistake it for an outer register it shadows."""
    instrs, labels = [], {}
    declared = _Scopes()
    for statement in statements(body, first):
        for label in statement.labels:
            labels[(statement.scopes[-1], label)] = len(instrs)
        declared.declare(statement)
        if not statement.opcode:  # labels before a brace or the end, a declaration, a pragma
            continue
        loc, opcode, text, scopes = statement.loc, statement.opcode, statement.text, statement.scopes
        guard = statement.guard and (declared.resolve(statement.guard[0], scopes), statement.guard[1])
        operands = tuple(declared.resolve(o, scopes) for o in _operands(text))
        source = f"{files.get(loc[0], str(loc[0])).rsplit('/', 1)[-1]}:{loc[1]}" if loc else ""
        tagged = bool(_THREAD_ARRIVE.match(opcode)) and _operands(text)[:1] == (TMEM_DRAIN_TAG,)
        instrs.append(_Instr(statement.line, text, opcode, operands, guard, scopes, source, tagged))
    last = instrs[-1] if instrs else None
    falls = last is None or last.guard or last.opcode not in (*_RETURNS, "trap", "bra", "bra.uni")
    if falls or len(instrs) in labels.values():
        # Control that runs off the end of the body (an empty one too), or branches to a label
        # there, returns.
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


def _cta_barrier(ins: _Instr) -> str | None:
    """``"sync"``, ``"arrive"`` or ``"red"`` for a CTA barrier instruction (``bar`` or ``barrier``,
    whatever the order of its qualifiers: ptxas reads ``barrier.aligned.sync`` as
    ``barrier.sync.aligned``), None for another instruction, ``bar.warp.sync`` and the
    ``barrier.cluster`` ones included. A CTA barrier without one of those operations raises."""
    base, *qualifiers = ins.opcode.split(".")
    if base not in ("bar", "barrier") or {"warp", "cluster"} & set(qualifiers):
        return None
    operations = [q for q in qualifiers if q in ("sync", "arrive", "red")]
    if len(operations) != 1:
        raise ValueError(f"PTX line {ins.line}: unrecognized barrier {ins.opcode!r}")
    return operations[0]


def _first_int(ins: _Instr) -> int | None:
    """An instruction's first operand when it is a literal (a barrier ID, a group count)."""
    return integer(ins.operands[0]) if ins.operands else None


# Flags of the dataflow state, each with the index of the instruction that set it (or None). _PENDING_MMA holds
# the operations a tcgen05.commit fences (_COMMITTED), _PENDING_LDST every other one. The flags from
# _UNCOMPLETED on are the TMEM accesses not yet completed (_tmem_completion).
_SYNCED, _PENDING_LDST, _PENDING_MMA, _UNCOMPLETED = range(4)


def _transfer(ins: _Instr, index: int, state: tuple, *, teardowns: set[int]) -> tuple[tuple, list]:
    """The state after ``ins`` (instruction ``index``), and the (rule, origin index) of each rule
    ``ins`` breaks. ``teardowns``: the instructions that may be the TMEM teardown rendezvous."""
    state, broken = list(state), []
    op = ins.opcode
    # A tcgen05 instruction outside the synchronous ones counts as an asynchronous operation.
    is_async = op.startswith("tcgen05.") and not op.startswith(_SYNCHRONOUS)
    barrier = _cta_barrier(ins)
    is_sync = barrier in ("sync", "red")
    signals = is_sync or barrier == "arrive" or op.startswith(_SIGNALS) or _RELEASE.match(op) is not None
    if (is_async or op.startswith("tcgen05.dealloc")) and state[_SYNCED] is not None:
        broken.append(("after", state[_SYNCED]))
    pending = [i for i in (state[_PENDING_LDST], state[_PENDING_MMA]) if i is not None]
    if signals and pending:
        broken.append(("before", min(pending)))
    if index in teardowns and (outstanding := _earliest(*state[_UNCOMPLETED:])) is not None:
        broken.append(("drain", outstanding))
    if op == "tcgen05.fence::after_thread_sync":
        state[_SYNCED] = None
    elif op == "tcgen05.fence::before_thread_sync":
        state[_PENDING_LDST] = state[_PENDING_MMA] = None
    elif op.startswith("tcgen05.commit"):
        state[_PENDING_MMA] = None
    state[_UNCOMPLETED:] = _tmem_completion(ins, index, tuple(state[_UNCOMPLETED:]))
    if is_async:
        pending = _PENDING_MMA if op.startswith(_COMMITTED) else _PENDING_LDST
        state[pending] = index if state[pending] is None else state[pending]
    if is_sync or op.startswith(_WAITS):
        state[_SYNCED] = index if state[_SYNCED] is None else state[_SYNCED]
    return tuple(state), broken


def _join(a: tuple | None, b: tuple) -> tuple:
    if a is None:
        return b
    return tuple(x if y is None else y if x is None else min(x, y) for x, y in zip(a, b, strict=True))


def _may_analysis(instrs, labels, decided: dict[int, bool], transfer, flags: int, entry: tuple | None = None) -> dict:
    """A forward may-analysis to a fixed point: each of ``flags`` flags holds the earliest
    instruction that set it on some path reaching the instruction (``entry`` at the kernel
    entry, all unset by default). ``decided``: whether each guarded instruction runs, where that
    is known. Returns the earliest origin of each (instruction, rule) that ``transfer`` reports
    broken."""
    states: list[tuple | None] = [None] * len(instrs)
    states[0] = entry or (None,) * flags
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


def _findings(name: str, instrs, found: dict, threads: dict | None = None) -> list[Finding]:
    findings = []
    for (i, rule), origin in sorted(found.items()):
        ins, src = instrs[i], instrs[origin]
        thread = (threads or {}).get((i, rule))
        findings.append(Finding(name, rule, ins.line, ins.text, src.line, src.text, ins.source, src.source, thread))
    return findings


def _files(ptx: str) -> dict[int, str]:
    return {
        integer(index): path
        for index, path in re.findall(
            rf'^\s*\.file\s+({UINT}U?)\s+"([^"]+)"',
            strip_comments(ptx, keep_strings=True),
            flags=re.MULTILINE,
        )
    }


def check_tcgen05_sync(ptx: str, *, teardown_barrier: int | None = None) -> list[Finding]:
    """Thread-sync and drain findings of every kernel in the PTX module ``ptx`` (see the module
    docstring). ``teardown_barrier``: the named-barrier ID of the TMEM teardown rendezvous, to
    check for undrained TMEM loads/stores and possible orphaned S-to-T copies. An empty result
    is not proof of cross-warp copy completion. A module without an ``.entry`` body, or one
    whose functions do not parse, raises ``ValueError``."""
    files, kernels = _files(ptx), {}
    for name, first, body, directives in _kernels(ptx):
        instrs, labels = _parse(body, first, files)
        teardowns = set() if teardown_barrier is None else _teardowns(instrs, labels, directives, teardown_barrier)
        transfer = partial(_transfer, teardowns=teardowns)
        found = _may_analysis(instrs, labels, {}, transfer, _UNCOMPLETED + _COMPLETION_FLAGS)
        kernels[name] = _findings(name, instrs, found)
    if teardown_barrier is not None:  # copy-drain reads the module itself (_copy_drain_check)
        for name, end, copy in copy_drains(ptx, teardown_barrier):
            finding = Finding(name, "copy-drain", end.line, end.text, copy.line, copy.text, end.source, copy.source)
            kernels[name].append(finding)
    return [f for findings in kernels.values() for f in sorted(findings, key=lambda f: f.line)]


# ---- TMEM handoffs at thread signals ---------------------------------------------------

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


def _tmem_completion(ins: _Instr, index: int, state: tuple) -> tuple:
    """The TMEM accesses of this thread not yet completed after ``ins`` (instruction ``index``), as
    flags: the earliest uncompleted pipelined load (``_tmem_access``), other load and store, and
    the earliest load that either wait completes: one a later store pipelines
    (``tcgen05.ld.sync.aligned`` -> ``tcgen05.st.sync.aligned``, PTX ISA 9.7.18.6.2), so the
    store's ``wait::st`` completes it too (assumption H4, docs/warpdrive/guarantees.md#assumptions).
    A store followed by a pipelined load still needs its own ``wait::st``: ``wait::ld`` waits for prior
    loads (9.7.18.8.5), and the same-thread example of 9.7.18.6.4.2 waits for the store before the
    load. That order is reported though it may be complete, a known false alarm. The teardown drain
    and ``check_tmem_handoffs`` share this rule."""
    loaded, other_load, stored, pipelined = state
    op = ins.opcode
    if op.startswith("tcgen05.wait::ld"):
        loaded = other_load = pipelined = None
    elif op.startswith("tcgen05.wait::st"):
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
    ``tmem-drain``, unless ``unchecked("tmem-drain")`` tagged it."""
    broken = []
    if _THREAD_ARRIVE.match(ins.opcode) and not ins.no_tmem_handoff and (origin := _earliest(*state)) is not None:
        broken.append(("tmem-drain", origin))
    return _tmem_completion(ins, index, state), broken


def _earliest(*flags: int | None) -> int | None:
    return min((i for i in flags if i is not None), default=None)


def check_tmem_handoffs(ptx: str) -> list[Finding]:
    """``tmem-drain`` findings of every kernel in the PTX module ``ptx``: a thread's
    ``mbarrier.arrive`` (or ``arrive_drop``) reachable from its own ``tcgen05.ld``/``st``
    without the matching ``tcgen05.wait::ld``/``wait::st`` in between. A ``tcgen05.ld.sync.aligned``
    pipelined by a later ``tcgen05.st.sync.aligned`` completes with it (PTX ISA 9.7.18.6.2,
    ``_tmem_completion``); ``ld.red`` and the ``spcompress`` loads need their own ``wait::ld``. The arrive may
    let another thread's tcgen05 operation, or the deallocation, reach the cells, directly or
    through a signal of its waiter: a write of loaded cells, a read of stored ones. Only that
    completion orders them: a register dependency on the loaded values does not (9.7.18.6.4.4,
    9.7.18.6.4.5). The check does not know who waits, so it checks every thread mbarrier
    arrive, managed and raw.

    The check skips an arrive that ``unchecked("tmem-drain", reason=...)`` respelled: one whose
    state register is ``%warpdrive_tmem_drain``. That tag is the waiver, as the ``unchecked`` block
    is in the source: however many copies of a waived arrive the compiler leaves (unrolled,
    duplicated or none), each is skipped. Production and line-info builds carry the same tags.
    ``%warpdrive_`` names are reserved: inline PTX that spells one opts out by hand.
    Named-barrier arrives and syncs, ``cp.async.mbarrier.arrive``, ``barrier.cluster.arrive``,
    ``mbarrier.complete_tx``, ``st.async``/``red.async`` with ``mbarrier::complete_tx``, release
    stores and ``tcgen05.commit`` are not checked, nor which cells the waiter accesses.
    Paths follow ``check_bulk_copies``: per thread, conditions on anything but the thread ID
    taken both ways. Raises like ``check_tcgen05_sync`` otherwise."""
    return _thread_findings(ptx, _handoff_transfer, _COMPLETION_FLAGS)


def _thread_findings(
    ptx: str,
    transfer,
    flags: int,
    *,
    entry: tuple | None = None,
    threads: list[int] | None = None,
    inputs=None,
    name_threads: bool = False,
) -> list[Finding]:
    """The findings of ``transfer`` (a ``_may_analysis`` with ``flags`` flags, ``entry`` at the
    kernel entry) on the paths that each thread of each kernel in ``ptx`` can take (``_threads``
    of ``threads``, deciding guards also from ``inputs(kernel, instrs, directives)``).
    ``name_threads``: each finding names a thread whose path reaches it."""
    files, findings = _files(ptx), []
    for name, first, body, directives in _kernels(ptx):
        instrs, labels = _parse(body, first, files)
        values = inputs(name, instrs, directives) if inputs else None
        found, who = {}, {}
        for tid, decided in _threads(instrs, labels, directives, values, threads):
            for key, origin in _may_analysis(instrs, labels, decided, transfer, flags, entry).items():
                if key not in found or origin < found[key]:
                    found[key], who[key] = origin, tid
        findings += _findings(name, instrs, found, who if name_threads else None)
    return findings


# ---- the paths of one thread -----------------------------------------------------------
#
# A register whose value follows from the thread ID alone (the warp index, a lane test, a
# role's warp range) is a constant of each thread, so a branch or guard on it is decided.

_LANES = range(32)
_BLOCK = re.compile(r"\.reqntid\b([^.{]*)")  # its dimension list, wherever lines break
_TYPE = re.compile(r"\.(?:([bus])(8|16|32|64)|pred)$")
_REGISTER = re.compile(r"(?<![\w$.%@])[%A-Za-z_$][\w$]*(?:@\d+)?(?:\.[\w$.]*)?")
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
    stands for its vector register. A barrier sync or arrive writes none (its first operand is
    the barrier ID); for another instruction that writes none, this only leaves a register it
    reads unknown."""
    if _cta_barrier(ins) in ("sync", "arrive"):
        return []
    address = next((n for n, o in enumerate(ins.operands) if o.startswith("[")), 1)
    names = (r for o in ins.operands[:address] for r in _REGISTER.findall(o))
    return [r.partition(".")[0] for r in names]


def _evaluate(ins: _Instr, values: dict, special: dict) -> tuple[int, ...] | None:
    """The value in each lane that ``ins`` writes, when it follows from the thread ID: integer
    moves, arithmetic, comparisons and selects of such values, and a shuffle of one lane's.
    A signed result is kept sign-extended, since PTX sign-extends it into a wider destination
    register (an ``ld.param.s16`` into a 32-bit one), and any other result zero-extended; a
    reader takes the bits of its own width."""
    typed = _TYPE.search(ins.opcode)

    def operand(o: str) -> tuple[int, ...] | None:
        literal = integer(o)  # a vector component (a dotted name) is never a known value
        known = None if "." in o else values.get(o)
        return special.get(o) or (known if literal is None else (literal,) * 32)

    args = [operand(o) for o in ins.operands[1:]]
    if not typed or not args or any(a is None for a in args):
        return None
    bits = int(typed.group(2) or 1)
    mask, signed = (1 << bits) - 1, typed.group(1) == "s"

    def number(v: int) -> int:
        if typed.group(1) is None:  # a predicate: any nonzero value is true (PTX ISA 4.5.3)
            return int(v != 0)
        v &= mask
        return v - (1 << bits) if signed and v >> (bits - 1) else v

    def result(v: int) -> int:
        return number(v) if signed else v & mask

    def lanes(fn) -> tuple[int, ...]:
        return tuple(result(int(fn(*(number(a[lane]) for a in args)))) for lane in _LANES)

    name = ins.opcode[: typed.start()]
    match name.split(".", 1)[0], len(args):
        case "mov", 1:
            return lanes(lambda a: a)
        case "ld", 1 if name == "ld.param":  # a parameter given a value (an address operand)
            return lanes(lambda a: a)
        case "not", 1:
            return lanes(lambda a: ~a)
        case "mad", 3 if name == "mad.lo":
            return lanes(lambda a, b, c: a * b + c)
        case "shl" | "shr", 2:  # the count is unsigned 32-bit whatever the type, and clamped
            counts = [min(bits, b & 0xFFFFFFFF) for b in args[1]]
            shift = int.__lshift__ if name == "shl" else int.__rshift__  # arithmetic if signed
            return tuple(result(shift(number(a), b)) for a, b in zip(args[0], counts, strict=True))
        case "setp", 2 if name[5:] in _COMPARE:
            return lanes(_COMPARE[name[5:]])
        case "selp", 3:
            return tuple(result(a if p else b) for a, b, p in zip(*args, strict=True))
        case "shfl", 4 if name == "shfl.sync.idx":
            source, index, clamp, members = args
            if len(set(index)) == 1 and 0 <= index[0] < 32 and set(clamp) == {31}:
                if set(members) <= {-1, 0xFFFFFFFF}:  # every lane reads lane ``index``
                    return (source[index[0]],) * 32
        case _, 2 if name in _BINARY:
            return lanes(_BINARY[name])
    return None


def _guard_inputs(instrs, roots: Iterable[str] = ()) -> set[str]:
    """The registers that guards (branch predicates included) and ``roots`` depend on, through
    the instructions that write them."""
    needed = {ins.guard[0] for ins in instrs if ins.guard}.union(roots)
    writers = [(set(_results(ins)), set(_REGISTER.findall(" ".join(ins.operands)))) for ins in instrs]
    while True:
        more = set().union(*(reads for results, reads in writers if results & needed)) - needed
        if not more:
            return needed
        needed |= more


def _thread_registers(warp: int, width: int) -> dict[str, tuple[int, ...]]:
    """The 32 lane values of the thread-ID special registers in ``warp`` of a one-dimensional
    block of ``width`` threads (``.reqntid width, 1, 1``)."""
    constants = {"%tid.y": 0, "%tid.z": 0, "%ntid.x": width, "%ntid.y": 1, "%ntid.z": 1}
    special = {"%tid.x": tuple(warp * 32 + lane for lane in _LANES), "%laneid": tuple(_LANES)}
    return special | {name: (value,) * 32 for name, value in constants.items()}


def _guard_lanes(
    instrs, labels, needed: set[str], warp: int, width: int, inputs: dict[str, int] | None
) -> dict[int, tuple[int, ...]]:
    """Each guarded instruction that ``warp`` of a one-dimensional block of ``width`` threads can
    reach, with its predicate's 32 lane values where they follow from the thread ID and ``inputs``
    (values of special registers such as ``%ctaid.x``, and of ``ld.param`` addresses such as
    ``[name]``). ``needed``: the ``_guard_inputs``, the only registers tracked."""
    special = _thread_registers(warp, width) | {name: (value,) * 32 for name, value in (inputs or {}).items()}
    states = _lane_states(instrs, labels, needed, special)
    return {i: states[i][instrs[i].guard[0]] for i in states if instrs[i].guard and instrs[i].guard[0] in states[i]}


def _lane_states(instrs, labels, needed: set[str], special: dict) -> dict[int, dict[str, tuple[int, ...]]]:
    """The 32 lane values of the ``needed`` registers on entry to each instruction a warp can
    reach, where they follow from the values of ``special`` registers (and addresses). Values
    flow along the paths the warp can take: where paths with different values of a register
    meet, it is unknown, so a register reused for a loop counter keeps its value on the paths
    before."""
    states: dict[int, dict[str, tuple[int, ...]]] = {0: {}}
    work = [0]
    while work:
        i = work.pop()
        ins, values = instrs[i], states[i]
        lanes = values.get(ins.guard[0]) if ins.guard else None
        decisions = {bool(v) == ins.guard[1] for v in lanes} if lanes else {True, False}
        ran = True if ins.guard is None else decisions.pop() if len(decisions) == 1 else None
        out = values
        results = needed.intersection(_results(ins)) if ran is not False else ()
        if results:
            # A second result (the complement in setp's p|q, shfl's in-range predicate) and a
            # vector's elements hold other values than the one modelled.
            single = _results(ins) == list(ins.operands[:1])
            value = _evaluate(ins, values, special) if single else None
            out = dict(values)
            for register in results:
                if value is not None and (ran or values.get(register) == value):
                    out[register] = value
                else:  # unknown, or it may keep a different value where the guard is false
                    out.pop(register, None)
        for j in _next(instrs, labels, i, ran):
            old = states.get(j)
            new = out if old is None else {r: v for r, v in old.items() if out.get(r) == v}
            if old is None or new != old:
                states[j] = new
                work.append(j)
    return states


def _threads(
    instrs, labels, directives: str, inputs: dict[str, int] | None = None, tids=None
) -> Iterator[tuple[int | None, dict[int, bool]]]:
    """Which guarded instructions run, for each thread of the kernel that differs in it: a
    ``%tid.x`` that takes it (None if nothing is decided) and the ``decided`` of
    ``_may_analysis``. ``inputs``: as for ``_guard_lanes``; ``tids``: the threads to consider
    (every thread by default). The thread-ID registers (``_thread_registers``) give the warp and
    lane only in the one-dimensional block of a ``.reqntid`` (``.maxntid`` bounds the thread count,
    not each dimension); any other kernel, and a last partial warp, get one thread with nothing
    decided. An empty selection, or a selected ``%tid.x`` outside a ``.reqntid`` block, raises
    ``ValueError``."""
    dims = _block(directives)
    width = dims[0] if dims else None  # the block's x extent, where .reqntid gives it
    if tids is not None and not tids:
        raise ValueError("no threads selected")
    if tids is not None and width is not None and any(t >= width for t in tids):
        raise ValueError(f"threads {[t for t in tids if t >= width]} are outside the block of {width}")
    if width is None or None in dims or any(d != 1 for d in dims[1:]):
        yield None, {}
        return
    whole = width - width % 32
    selected = range(width) if tids is None else tids
    if any(t >= whole for t in selected):
        yield None, {}
    seen, guards, needed = set(), {}, _guard_inputs(instrs)
    for tid in (t for t in selected if t < whole):
        warp, lane = divmod(tid, 32)
        if warp not in guards:
            guards[warp] = sorted(_guard_lanes(instrs, labels, needed, warp, width, inputs).items())
        decided = tuple((i, bool(v[lane]) == instrs[i].guard[1]) for i, v in guards[warp])
        if decided not in seen:
            seen.add(decided)
            yield tid, dict(decided)


def _block(directives: str) -> list[int | None]:
    """The block dimensions that a kernel's ``.reqntid`` lists (None for one that is no integer
    literal); [] without one."""
    block = _BLOCK.search(directives)
    return [integer(d.strip()) for d in block[1].split(",")] if block else []


def _teardowns(instrs, labels, directives: str, teardown: int) -> set[int]:
    """The barrier syncs that may be the TMEM teardown rendezvous, named barrier ``teardown``: by
    that literal ID, or an ID register that may hold it in some thread, where its value follows
    from the thread ID as guards' do (``_lane_states``), and wherever it is unknown. A reduction
    (``barrier.red``) names the barrier in its second operand, after its result."""
    syncs = {}
    for i, ins in enumerate(instrs):
        if (barrier := _cta_barrier(ins)) in ("sync", "red"):
            position = 0 if barrier == "sync" else 1
            if len(ins.operands) <= position:
                raise ValueError(f"PTX line {ins.line}: barrier without an ID: {ins.text}")
            syncs[i] = ins.operands[position]
    found = {i for i, barrier in syncs.items() if integer(barrier) == teardown}
    held = {i: barrier for i, barrier in syncs.items() if integer(barrier) is None}
    if not held:
        return found
    dims = _block(directives)
    one_dimensional = dims and None not in dims and all(d == 1 for d in dims[1:])
    warps = range(dims[0] // 32) if one_dimensional else ()
    specials = [_thread_registers(w, dims[0]) for w in warps]
    if not one_dimensional or dims[0] % 32:  # threads whose ID is not known
        specials.append({})
    needed = _guard_inputs(instrs, held.values())
    for special in specials:
        states = _lane_states(instrs, labels, needed, special)
        found |= {i for i, barrier in held.items() if i in states and teardown in states[i].get(barrier, (teardown,))}
    return found


# ---- whether an instruction executes on every path -------------------------------------

_PARAMETER = re.compile(rf"\.param((?:\s*\.align\s+{UINT}|\s*\.[\w:]+)+)\s+([%A-Za-z_$][\w$]*)")


def _parameters(directives: str) -> list[tuple[str, int] | None]:
    """The name and bit width of each formal parameter of a kernel whose header text after the
    opening parenthesis is ``directives``, where it is a scalar integer; None for any other
    parameter, which keeps its slot."""
    items, current, depth = [], "", 0
    for ch in directives:
        if depth == 0 and ch in ",)":
            items.append(current.strip())
            current = ""
            if ch == ")":
                break
            continue
        depth += (ch in "([") - (ch in ")]")
        current += ch
    slots = []
    for item in items if items != [""] else []:
        parameter = _PARAMETER.fullmatch(item)
        types = re.findall(r"\.[bsu](8|16|32|64)\b", parameter[1]) if parameter else []
        slots.append((parameter[2], int(types[0])) if len(types) == 1 else None)
    return slots


def check_executes(
    ptx: str,
    required: str | Callable[[str], bool],
    *,
    end: str | Callable[[str], bool],
    start: str | Callable[[str], bool] | None = None,
    threads: Iterable[int] | None = None,
    ctaid: int | None = None,
    params: dict[int, int] | None = None,
) -> list[Finding]:
    r"""A ``required`` finding for each instruction matching ``end`` that a selected thread can
    reach from one matching ``start`` (the kernel entry by default) on a path where no
    instruction matching ``required`` executes, in every kernel of the PTX module ``ptx``. The
    patterns are regular expressions matched at the start of an instruction's text without its
    guard (``r"griddepcontrol\.wait"``, ``r"ret|exit"``), or predicates on that text
    (``global_bulk_copy``, ``global_async_read`` and ``global_async_access``, which read qualifiers in
    any order).

    ``threads``: the ``%tid.x`` values to check (every thread by default; one outside a kernel's
    ``.reqntid`` block raises ``ValueError``); threads that decide every guard alike are checked
    once, and a finding names one of them. A branch or guard is
    decided for a thread when it follows from its ``%tid.x``, ``%laneid``, ``ctaid`` (as
    ``%ctaid.x``) and ``params`` (a value for each scalar integer kernel parameter by index,
    negative from the end, read with an ``ld.param`` no wider than it), through the integer
    instructions it models; any other branch is taken both ways and any other guarded
    instruction may or may not run. So a required instruction counts only where it surely runs;
    a start or end counts wherever it may. Raises like ``check_tcgen05_sync``, and for a
    parameter index or an empty ``threads`` it cannot apply."""
    matches = [re.compile(p).match if isinstance(p, str) else p for p in (required, end, start)]
    if threads is not None:  # a sorted list, which every kernel of the module reads again
        threads = sorted(set(threads))
        if threads and threads[0] < 0:
            raise ValueError(f"thread {threads[0]} is not a %tid.x")

    def inputs(kernel: str, instrs, directives: str) -> dict[str, int]:
        values = _parameter_inputs(kernel, instrs, _parameters(directives), params or {})
        return values if ctaid is None else values | {"%ctaid.x": ctaid}

    transfer, entry = partial(_required_transfer, *matches), (0,) if start is None else None
    return _thread_findings(ptx, transfer, 1, entry=entry, threads=threads, inputs=inputs, name_threads=True)


def _parameter_inputs(kernel: str, instrs, slots: list, params: dict[int, int]) -> dict[str, int]:
    """The ``ld.param`` address of each parameter in ``params``, with its value. Raises for an index
    that names no scalar integer parameter, and for a load wider than the parameter: it would
    also read bytes no value was given for."""
    inputs = {}
    for index, value in params.items():
        slot = slots[index] if -len(slots) <= index < len(slots) else None
        if slot is None:
            raise ValueError(f"{kernel}: parameter {index} is not a scalar integer parameter")
        address, width = f"[{slot[0]}]", slot[1]
        inputs[address] = value
        for ins in instrs:
            typed = _TYPE.search(ins.opcode)
            if ins.opcode.startswith("ld.param") and address in ins.operands[1:]:
                if not (typed and typed[2] and int(typed[2]) <= width):
                    raise ValueError(f"{kernel}: PTX line {ins.line} loads parameter {index} as {ins.opcode}")
    return inputs


def _required_transfer(required, end, start, ins: _Instr, index: int, state: tuple) -> tuple[tuple, list]:
    """The flag holds the earliest start (or the entry) since the last required instruction on
    some path."""
    broken = [("required", state[0])] if end(ins.text) and state[0] is not None else []
    if start is not None and start(ins.text) and state[0] is None:
        state = (index,)
    if required(ins.text):
        state = (None,)
    return state, broken


# ---- bulk copies out of shared memory --------------------------------------------------

_STATE_SPACES = frozenset(("global", "shared::cta", "shared::cluster"))
_COMPLETIONS = {"mbarrier::complete_tx::bytes": "mbarrier", "bulk_group": "bulk_group"}
_NOT_COPIES = ("commit_group", "wait_group", "prefetch")  # the cp.async.bulk instructions besides copies


@dataclass(frozen=True)
class BulkCopy:
    """A ``cp.async.bulk`` or ``cp.reduce.async.bulk`` copy, tensor or not: its ``destination`` and
    ``source`` state spaces, and the ``completion`` it signals, ``"mbarrier"``
    (``mbarrier::complete_tx::bytes``) or ``"bulk_group"``."""

    destination: str
    source: str
    completion: str


def bulk_copy(opcode: str) -> BulkCopy | None:
    """The bulk copy that ``opcode`` names, read from its qualifiers in any order: the first state
    space it names is the destination, the second the source (PTX ISA 9.7.9.25). None for another
    instruction, and for a bulk prefetch, ``commit_group`` or ``wait_group``. A bulk copy without
    exactly two state spaces and one completion it knows raises ``ValueError``."""
    head, dot, rest = opcode.partition(".async.bulk")
    qualifiers = rest.split(".")[1:]
    if (
        head not in ("cp", "cp.reduce")
        or not dot
        or rest[:1] not in ("", ".")
        or qualifiers[:1] in [[q] for q in _NOT_COPIES]
    ):
        return None
    spaces = [q for q in qualifiers if q in _STATE_SPACES]
    completions = [_COMPLETIONS[q] for q in qualifiers if q in _COMPLETIONS]
    if len(spaces) != 2 or len(completions) != 1:
        raise ValueError(f"unrecognized bulk copy {opcode!r}")
    return BulkCopy(*spaces, *completions)


def global_bulk_copy(text: str) -> bool:
    """Whether the instruction ``text`` is a bulk copy out of global memory (a TMA load, a non-tensor
    ``cp.async.bulk`` or ``cp.reduce.async.bulk``), as ``bulk_copy`` classifies it: a predicate for
    ``check_executes``, for a query that a path reaches a copy."""
    copy = bulk_copy(text.partition(" ")[0])
    return copy is not None and copy.source == "global"


def global_async_read(text: str) -> bool:
    """Whether the instruction ``text`` reads global memory through the async proxy: a bulk copy
    out of global memory (``global_bulk_copy``) or a bulk prefetch, tensor or not, whose source is
    global. A prefetch completes nothing, so it is no copy (``global_bulk_copy``), but PTX treats it
    as a weak memory operation (``cp.async.bulk.prefetch``, ``cp.async.bulk.prefetch.tensor``), so a
    proxy fence after generic writes must precede it too: a predicate for the fence queries of
    ``check_executes``. A bulk prefetch without ``.global`` raises ``ValueError``."""
    opcode = text.partition(" ")[0]
    qualifiers = opcode.split(".")
    if qualifiers[:4] == ["cp", "async", "bulk", "prefetch"]:
        if "global" not in qualifiers:
            raise ValueError(f"unrecognized bulk prefetch {opcode!r}")
        return True
    return global_bulk_copy(text)


def global_async_access(text: str) -> bool:
    """Whether the instruction ``text`` reads or writes global memory through the async proxy: an
    async-proxy read (``global_async_read``), or a bulk copy into global memory (a TMA store, a
    ``cp.async.bulk`` or ``cp.reduce.async.bulk`` out of shared memory), as ``bulk_copy``
    classifies it: a predicate for the fence queries of ``check_executes`` that cover writes as
    well as reads. Raises like ``global_async_read``."""
    copy = bulk_copy(text.partition(" ")[0])
    return global_async_read(text) or (copy is not None and copy.destination == "global")


# A generic-proxy store to shared memory, as a pattern for ``check_executes``. The weak ``st.async``
# that completes on an mbarrier (``.mbarrier::complete_tx::bytes`` anywhere among its qualifiers, which
# ptxas reads in any order) writes through the generic proxy into cluster shared memory, with or
# without ``.shared::cluster``, and may target the thread's own CTA (PTX ISA 9.7.10.12); whatever its
# address, it counts like any ``st.shared``. The release ``st.async`` and ``red.async`` write global
# memory, and the shared ``red.async`` must target another CTA (PTX ISA 9.7.15.7): neither writes a
# buffer of the thread's own CTA.
SHARED_STORE = (
    r"stmatrix\.|st\.async(?:\.(?!release\b|global\b)[\w:]+)*?\.mbarrier::complete_tx::bytes(?:[.\s]|$)"
    r"|(?:st|atom|red)\.(?!async\.)(?:[\w:]+\.)*?shared(?:::\w+)?(?:[.\s]|$)"
)
_SHARED_STORE = re.compile(SHARED_STORE)
# The earliest shared store since a proxy fence, bulk read since a commit, and committed bulk
# read since a wait for every group.
_WRITTEN, _ISSUED, _GROUPED = range(3)


def _bulk_transfer(ins: _Instr, index: int, state: tuple) -> tuple[tuple, list]:
    state, broken = list(state), []
    op = ins.opcode
    try:
        copy = bulk_copy(op)
    except ValueError as error:
        raise ValueError(f"PTX line {ins.line}: {error}") from None
    if copy is not None and copy.source == "shared::cta":
        if state[_WRITTEN] is not None:
            broken.append(("proxy", state[_WRITTEN]))
        if copy.completion == "bulk_group" and state[_ISSUED] is None:  # else it completes on an mbarrier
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
    return _thread_findings(ptx, _bulk_transfer, 3)


@contextmanager
def capture_ptx(directory: Path | str, *, lineinfo: bool = False) -> Iterator[Path]:
    """Dump the PTX of every CuTeDSL compile inside the block into ``directory`` (created),
    as ``<n>.sm_*.ptx``. Compile through ``compile_fn.__wrapped__(...)``: a cached kernel
    produces no PTX. ``lineinfo=True`` compiles with line information (the
    ``unchecked("copy-drain")`` audit sites of ``check_tcgen05_sync`` need it): it adds
    ``cute.GenerateLineInfo(True)`` to ``compat.COMPILE_OPTIONS``, which every ``compile_tvm_ffi``
    compile passes. Both patches are process-global, so compiles in other threads
    must not overlap the block. Wrap only ``__wrapped__`` compiles: a cached ``compile_fn`` call
    that misses would store a line-info build under a key without line information."""
    from cutlass import cute
    from cutlass.base_dsl.compiler import Compiler

    from attn_gym.warpdrive import compat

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

    options = compat.COMPILE_OPTIONS
    if lineinfo:
        compat.COMPILE_OPTIONS = (*options, cute.GenerateLineInfo(True))
    Compiler.compile = compile_with_ptx
    try:
        yield out
    finally:
        Compiler.compile = original
        compat.COMPILE_OPTIONS = options


def read_ptx(path: Path | str) -> str:
    """A dumped PTX file's text (CuTeDSL pads it with NUL bytes)."""
    return Path(path).read_bytes().rstrip(b"\x00").decode()
