"""Trace-time handle lifetimes, state lineage, protocol logs and check opt-outs."""

from __future__ import annotations

import contextlib
import os
import sys
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import cached_property
from types import FrameType

import cutlass
from cutlass._mlir import ir

from attn_gym.warpdrive._copy_drain import mark_copy_drain_site, respell_tmem_drain_arrives

_PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
_CONTEXTLIB = os.path.abspath(contextlib.__file__)  # frames of @contextmanager wrappers
# CuTeDSL calls into this package when it carries a value through a dynamic region.
_CUTEDSL_DIR = os.path.dirname(os.path.abspath(cutlass.__file__)) + os.sep


PTX = "https://docs.nvidia.com/cuda/parallel-thread-execution/index.html"  # rule citations


class ProtocolError(Exception):
    """A role protocol violation detected while declaring or tracing a kernel."""


# Per-site opt-outs: ``with unchecked(check, reason=...)``.
#   tma       copies through barrier pointers obtained inside the block skip atom/byte checks
#   fence     accesses annotated inside the block are left out of the fence check (fences.py)
#   liveness  channel and barrier ops inside the block are invisible to the liveness check,
#             which reports the kernel unverified instead of checking them
#   bounds    tensor indices inside the block are not checked in a checked=True build
#   copy-drain  one native S-to-T copy is identified in line-info PTX for the teardown check
#   raw-buffer  self.buffer() calls inside the block are left off the unbound buffer list
#             (alias.unbound_buffers); describe() marks a site that waived none in any role stale
#   tmem-drain  the thread mbarrier arrives inside the block are tagged in the PTX, and
#             ptx_check.check_tmem_handoffs skips them
# Use a span across a counted loop. ``signal=False`` omits the signal, not the handle close.
# Leave alias accesses unannotated, carry a Token, or use raw barriers.
CHECKS = ("tma", "fence", "liveness", "bounds", "copy-drain", "raw-buffer", "tmem-drain")


@dataclass
class OptOut:
    """A check opt-out with its reason, source site and suppressed findings."""

    check: str
    reason: str
    site: str
    role: str | None = None
    suppressed: list = field(default_factory=list)

    def describe(self) -> str:
        nothing = "nothing (stale opt-out?)"
        if self.check == "bounds":  # a build without the checks has none to suppress
            nothing = "index checks of a checked build"
        what = "; ".join(sorted(set(self.suppressed))) or nothing
        who = f"{self.role}: " if self.role else ""
        return f"unchecked {self.check} @ {self.site}: {who}{self.reason!r} -> {what}"


# What a managed synchronization's ``skip_fence=`` may name: the tcgen05 thread-sync fence before
# its arrival, the one after its wait, or both (thread_sync.py).
FENCE_SKIPS = ("before", "after", "both")


@dataclass
class FenceSkip:
    """A per-call opt-out of automatic tcgen05 thread-sync work, with its reason, site and the
    instructions it suppressed. ``skips`` holds ``"before"``/``"after"`` (thread-sync fences)
    or ``"wait::ld"``/``"wait::st"`` (teardown waits). The synchronization itself, other
    completion waits and every check stay."""

    skips: tuple[str, ...]
    reason: str
    site: str
    op: str
    role: str | None = None
    suppressed: list = field(default_factory=list)

    def covers(self, kind: str) -> bool:
        return kind in self.skips

    def suppress(self, kind: str, role: str):
        self.role = self.role or role
        self.suppressed.append(kind)

    def describe(self) -> str:
        """Two lines: what was skipped where, then the reason (kept apart so neither runs long)."""
        what = ", ".join(sorted(set(self.suppressed))) or "nothing (not a tcgen05 role?)"
        who = f"{self.role}: " if self.role else ""
        skips = "+".join(self.skips)
        return f"skip {skips} @ {self.site} ({self.op}): {who}skipped {what}\n  {self.reason!r}"


_ACTIVE: list[OptOut] = []  # innermost last; tracing is single-threaded
_SEEN: list[OptOut | FenceSkip] = []  # every opt-out entered since the last take_opt_outs()
_ROLE: list = []  # the RoleTrace of the role being traced (alias.py's ordering wrappers)


@contextmanager
def tracing_role(trace):
    """Set the current role trace for the block."""
    _ROLE.append(trace)
    try:
        yield
    finally:
        _ROLE.remove(trace)


def current_trace():
    """The RoleTrace of the role being traced, or None outside a managed role body."""
    return _ROLE[-1] if _ROLE else None


@contextmanager
def unchecked(check: str, *, reason: str):
    """Opt out of one trace check without changing synchronization.

    ``reason`` must be non-empty; ``describe()`` records it with the site and suppressed checks.
    ``CHECKS`` lists accepted kinds. Other checks stay active;
    see ``docs/warpdrive/dropping-down.md``.
    """
    if check not in CHECKS:
        raise ValueError(f"unknown check {check!r}; one of {CHECKS}")
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("unchecked(...) needs a non-empty reason")
    if check in ("copy-drain", "tmem-drain") and active_opt_out(check) is not None:
        raise ProtocolError(f"unchecked({check!r}) sites cannot be nested")
    opt = OptOut(check, reason, user_site())
    _SEEN.append(opt)
    _ACTIVE.append(opt)
    try:
        if check == "copy-drain":
            line = len(_SEEN)
            with mark_copy_drain_site(opt.site, line):
                yield opt
            if trace := current_trace():
                opt.role = trace.role_name
            opt.suppressed.append(f"tcgen05.cp (PTX audit site {line})")
        elif check == "tmem-drain":
            with respell_tmem_drain_arrives(opt.site, len(_SEEN)) as arrives:
                yield opt
            if trace := current_trace():
                opt.role = trace.role_name
            if arrives:  # none: describe() reports a stale opt-out
                opt.suppressed.append(f"{len(arrives)} mbarrier arrive(s)")
        else:
            yield opt
    finally:
        _ACTIVE.remove(opt)


def fence_skip(skip_fence: str | None, reason: str | None, op: str, allowed=FENCE_SKIPS):
    """The ``FenceSkip`` of one managed synchronization's ``skip_fence=..., reason=...``
    keywords, or None for ``skip_fence=None`` (a reason alone is ignored, so a call can skip
    conditionally). ``allowed``: the fences ``op`` emits."""
    if skip_fence is None:
        return None
    if skip_fence not in allowed:
        raise ValueError(f"{op}: skip_fence={skip_fence!r}; one of {allowed}")
    return _skip(("before", "after") if skip_fence == "both" else (skip_fence,), reason, op)


def teardown_skip(waits: str, reason: str) -> FenceSkip:
    """The ``FenceSkip`` of ``TmemView.skip_teardown_drain(waits, reason=...)``."""
    kinds = {"load": ("wait::ld",), "store": ("wait::st",), "both": ("wait::ld", "wait::st")}
    if waits not in kinds:
        raise ValueError(f"skip_teardown_drain({waits!r}); one of {tuple(kinds)}")
    return _skip(kinds[waits], reason, "TMEM teardown drain")


def _skip(skips: tuple[str, ...], reason, op: str) -> FenceSkip:
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError(f"{op}: a skip needs a non-empty reason")
    skip = FenceSkip(skips, reason, user_site(), op)
    _SEEN.append(skip)
    return skip


def active_opt_out(check: str) -> OptOut | None:
    return next((o for o in reversed(_ACTIVE) if o.check == check), None)


def take_opt_outs() -> list[OptOut | FenceSkip]:
    """Opt-outs entered since the last call (the kernel collects them once per trace)."""
    seen = list(_SEEN)
    _SEEN.clear()
    return seen


_compiles = 0  # compile_scope() blocks in progress


@contextmanager
def compile_scope():
    """The opt-outs entered inside belong to the kernel compiled there, including those of its
    launch function, which runs before its roles are traced. An enclosing compile's are set
    aside, the blocks it is inside of too: they are about its code, not this kernel's."""
    global _SEEN, _ACTIVE, _compiles
    outer, active = _SEEN, _ACTIVE
    _SEEN, _ACTIVE = [], []
    _compiles += 1
    try:
        yield
    finally:
        _compiles -= 1
        _SEEN, _ACTIVE = outer, active


def compiling() -> bool:
    """Whether a compile_scope() is open, which restores trace state if the trace fails."""
    return _compiles > 0


def _user_frame(frame: FrameType | None = None) -> FrameType | None:
    """The innermost frame outside this package and CuTeDSL, or None."""
    frame = sys._getframe(1) if frame is None else frame
    while frame is not None:
        path = os.path.abspath(frame.f_code.co_filename)
        if os.path.dirname(path) != _PACKAGE_DIR and path != _CONTEXTLIB and not path.startswith(_CUTEDSL_DIR):
            return frame
        frame = frame.f_back
    return None


def _function(frame) -> str | None:
    """Return the user function containing a generated loop or branch body.

    CuTeDSL names these nested functions like ``fill.<locals>.while_region_0``.
    """
    if frame is None:
        return None
    return frame.f_code.co_qualname.split(".<locals>.")[0].rsplit(".", 1)[-1]


def _frame_site(frame) -> str:
    if frame is None:
        return "?"
    return f"{os.path.basename(frame.f_code.co_filename)}:{frame.f_lineno}"


def user_site() -> str:
    """``file:line`` of the innermost caller outside this package."""
    return _frame_site(_user_frame())


def current_block():
    return ir.InsertionPoint.current.block


def parent_block(block: ir.Block | None, *, stop_at: str | None = None) -> ir.Block | None:
    """The enclosing block, or None if absent, detached, or owned by ``stop_at``."""
    if block is None:
        return None
    try:
        owner = block.owner.operation
        return None if stop_at is not None and owner.name == stop_at else owner.block
    except (AttributeError, ValueError, RuntimeError):
        return None


def _ancestors(block, root) -> list:
    """``block`` and its enclosing blocks up to ``root`` (innermost first)."""
    chain = []
    while block is not None:
        chain.append(block)
        if block == root:
            break
        block = parent_block(block)
    return chain


@dataclass
class _Copy:
    seen: int  # the lineage's advance count when this copy was made or last advanced
    site: str
    function: str | None  # the user function that made it
    callee: str | None  # its bound or standalone spelling, for schematic reassignment advice
    block: object = None  # creation region; a carry creates a copy inside the new region


class Lineage:
    """Track copies of a loop-carried endpoint or cursor and reject stale phases.

    CuTeDSL rebuilds values when tracing a loop or branch body and its result. A copy is
    stale once a later-created copy has advanced further. This catches a caller dropping
    a helper's updated value, including in a loop body that does not carry it. Branches
    trace in order, so creating a copy without advancing it must not stale older copies:
    the else branch, a read-only helper and an unused ``views()`` all rely on this.

    Phase reads, advances and role returns are checked. Barrier-pointer accessors are not;
    saved snapshots may still supply barriers. A snapshot rebuilt by a region gets a new
    copy ID, so the check cannot detect its stale state.
    """

    def __init__(self):
        self._advances = 0  # of any copy
        self._copies: list[_Copy] = []  # in creation order

    def add(self) -> int:
        """Register a new copy; returns its id."""
        frame = _user_frame()
        function = _function(frame)
        callee = function
        caller = frame
        # A generated loop body may omit self; check its enclosing helper, not the outer role.
        while caller is not None and _function(caller) == function:
            if "self" in caller.f_locals:
                callee = f"self.{function}"
                break
            caller = _user_frame(caller.f_back) if caller.f_back is not None else None
        try:
            block = current_block()
        except ValueError:  # made outside a trace
            block = None
        copy = _Copy(self._advances, _frame_site(frame), function, callee, block)
        self._copies.append(copy)
        return len(self._copies) - 1

    def check_carried(self, copy: int, trace: RoleTrace, name: str, kind: str) -> None:
        """Raise if ``copy`` advances inside a loop or branch that did not carry it in.

        CuTeDSL carries a value through a region only when the region reassigns it or calls a
        method on it. A helper that advances an end in place, called without reassigning its
        result, loses the advance when the region ends."""
        made = self._copies[copy]
        if made.block is None or made.block == current_block():
            return
        raise ProtocolError(
            f"{trace.role_name}: the {name} {kind} advances at {user_site()} inside a loop or "
            f"branch that does not carry it (created at {made.site}). Reassign the {kind} "
            f"returned by the helper: `{name} = helper({name}, ...)`."
        )

    def advanced(self, copy: int) -> None:
        """Record an advance, raw-state access or phase assignment by ``copy``."""
        self._advances += 1
        self._copies[copy].seen = self._advances

    def check(self, copy: int, trace: RoleTrace, name: str, kind: str, returned_by: str | None = None) -> None:
        """Raise if ``copy`` of ``name`` is stale.

        ``returned_by`` names the returning role at role exit; otherwise this is a use site.
        """
        seen = self._copies[copy].seen
        hit = next((c for c in self._copies[copy + 1 :] if c.seen > seen), None)
        if hit is None:
            return
        if returned_by is not None:
            where, function = "returned at role exit", returned_by
        else:
            frame = _user_frame()
            where, function = f"used at {_frame_site(frame)}", _function(frame)
        if hit.function is not None and hit.function != function:
            fix = (
                f"assign the helper's returned {kind} to the argument you passed "
                f"(schematically: `{name} = {hit.callee}({name}, ...)`; "
                "use your actual argument or alias)"
            )
        else:
            fix = f"use the {kind} the loop or branch carried, not a copy saved before it"
        raise ProtocolError(
            f"{trace.role_name}: the {name} {kind} {where} is stale: a newer copy made at "
            f"{hit.site} (in {hit.function}) has advanced past it, so its phases are lost; "
            f"{fix}"
        )


@dataclass
class Event:
    """A channel, handle, access or ordering event shared by the trace checks.

    ``where`` lists enclosing dynamic regions outermost first as ``(block key, kind)``:
    ``loop`` for ``scf.for``/``scf.while``, ``if`` or ``other``. ``open`` holds the active
    handle records. ``opted_out`` marks an access inside ``unchecked("fence")``, a channel or
    barrier op inside ``unchecked("liveness")``, or an ``unbound_buffer`` (a ``self.buffer()``
    call outside the buffer's channels) inside ``unchecked("raw-buffer")``.
    """

    kind: str
    data: dict
    site: str
    where: tuple
    open: tuple
    opted_out: bool = False

    @property
    def end(self) -> tuple[str, int | None, bool]:
        """Channel, literal slot (None for a ring), producer for a managed stage operation."""
        d = self.data
        if self.kind != "op":
            h = d["handle"]
            return h.chan.name, h.slot, h.producer
        producer = d["op"] in ("acquire", "commit", "tail", "rendezvous", "tma pointer", "retire")
        return d["chan"], d["slot"] if isinstance(d["slot"], int) else None, producer

    def shared_barrier(self, role: RoleEvents) -> bool:
        return self.kind == "barrier" and self.data["threads"] != 32 * len(role.warps)

    def waits_for_peer(self, role: RoleEvents) -> bool:
        """A possible handoff, not proof of ordering. A span waits at open, not at take."""
        if self.kind == "open":
            h = self.data["handle"]
            return not h.producer or h.chan.empty
        return self.shared_barrier(role) or (
            self.kind == "op" and self.data["op"] in ("peek", "tail", "rendezvous", "turn")
        )

    @property
    def stage_key(self) -> tuple:
        """A take's identity in the trace, not its runtime epoch or its completion time."""
        return (*self.end, self.data["order"] if self.kind == "op" else self.data["handle"].order)


@dataclass(frozen=True, order=True)
class Stage:
    """Event positions in take order. A span opens late; a preview can wait early.
    Close ends the handle but need not signal (e.g. a TMA copy or a retirement).
    """

    take: int
    open: int
    wait: int
    close: int


def _region_kind(block) -> str:
    try:
        name = block.owner.operation.name
    except (AttributeError, ValueError, RuntimeError):
        return "other"
    if name in ("scf.for", "scf.while"):
        return "loop"
    return "if" if name == "scf.if" else "other"


@dataclass
class RoleEvents:
    """One role instance's trace events without MLIR objects."""

    name: str
    warps: tuple[int, ...]
    raw: bool
    events: list[Event]
    item_key: int | None
    opposite_arms: dict[int, int] = field(default_factory=dict)

    @cached_property
    def ops(self) -> list[Event]:
        return [e for e in self.events if e.kind == "op"]

    @cached_property
    def stages(self) -> dict[object, Stage]:
        """Bind each handle once, before any check chooses how to unroll loops."""
        previews, takes, opened, stages = {}, {}, {}, {}
        for i, ev in enumerate(self.events):
            if ev.kind == "op":
                if ev.data["op"] == "peek" and not ev.where:
                    previews.setdefault(ev.end, i)
                elif ev.data["op"] in ("acquire", "wait"):
                    takes[ev.stage_key] = i, previews.pop(ev.end, None)
            elif ev.kind == "open":
                h = ev.data["handle"]
                if not h.chan.internal:
                    take, preview = takes[ev.stage_key]
                    opened[h] = take, i, preview if preview is not None and not ev.where else i
            elif ev.kind == "close":
                h = ev.data["handle"]
                if not h.chan.internal:
                    stages[h] = Stage(*opened.pop(h), i)
        return stages

    def close_after(self, handle, index: int) -> int | None:
        stage = self.stages.get(handle)
        return stage.close if stage and stage.close > index else None

    def mutually_exclusive(self, a: Event, b: Event) -> bool:
        """Different blocks need not be different arms of the same conditional."""
        return any(self.opposite_arms.get(x) == y for (x, _), (y, _) in zip(a.where, b.where))

    @cached_property
    def raw_state_channels(self) -> set[str]:
        # A raw access later in the trace may already have run on a previous loop trip.
        return {e.data["chan"] for e in self.ops if e.data["op"] == "state"}

    def epoch_walk(self, chan, producer: bool) -> tuple[int, int]:
        side = "producer" if producer else "consumer"
        ri = next(ri for ri, _ in chan.bound(side) if ri.name == self.name)
        return chan.epoch_walk(side, ri)

    @classmethod
    def from_trace(cls, trace, ri) -> RoleEvents:
        item = trace.block_key(trace.item_block) if trace.item_block is not None else None
        return cls(ri.name, tuple(ri.warps), ri.raw, list(trace.events), item, trace.opposite_arms)

    def uses_per_item(self) -> dict:
        """``{channel: n}``: acquires/waits per work item, 0 when inside an inner loop."""
        uses: dict = {}
        item = self.item_key
        if item is None:
            return uses
        for ev in self.ops:
            chan, keys = ev.data["chan"], [key for key, _ in ev.where]
            if ev.data["op"] not in ("acquire", "wait") or item not in keys:
                continue
            depth = len(keys) - 1 - keys.index(item)
            if depth == 0 and uses.get(chan) != 0:
                uses[chan] = uses.get(chan, 0) + 1
            elif depth:  # nested inside the item loop: a dynamic count per item
                uses[chan] = 0
        return uses

    def epoch_sequence(self, chan: str) -> tuple[bool | None, list[tuple[str, int]]] | str:
        """Return ``(per_item, [(op, n)])`` for a channel, or why it is not static.

        Acquires, retires, waits and skips must run directly in the role body or work-item
        loop, not both. No other dynamic region or raw ``end.state`` access is allowed.
        ``n`` is a skip's epoch count, a retire's acquire order, or 1. ``per_item`` is True
        inside the work loop, False outside, and None when there are no ops.
        """
        if self.raw:
            return "raw role: its waits are not visible"
        seq, regions = [], set()
        item = self.item_key
        for ev in self.ops:
            d = ev.data
            op, count, order = d["op"], d["count"], d["order"]
            if d["chan"] != chan or op not in ("acquire", "retire", "wait", "skip", "state"):
                continue
            if op == "state":
                return f"{self.name} reads or assigns end.state"
            inner = ev.where  # the enclosing regions below the role body
            in_item = item is not None and len(inner) == 1 and inner[0][0] == item
            if inner and not in_item:
                return f"{self.name}'s {op} runs inside a dynamic loop or branch"
            if count is None:
                return f"{self.name}'s skip count is dynamic"
            regions.add(bool(inner))
            seq.append((op, order if op == "retire" else count))
        if len(regions) > 1:
            return f"{self.name} uses it both inside and outside the work-item loop"
        return (regions.pop() if regions else None), seq


class ProtocolLog:
    """Each role instance's channel-op sequence, read from its events.

    Loops trace once, so their ops appear once. ``depth`` counts dynamic regions below the
    role body: 0 for the body, 1 for one loop or branch.
    """

    def __init__(self):
        self.ops: dict[str, list[tuple]] = {}
        self.tmem: dict[str, set] = {}

    def add(self, trace: RoleTrace):
        """Log ``trace``'s channel ops."""
        for ev in trace.channel_ops():
            d = ev.data
            op = d["op"] if d["count"] == 1 else f"{d['op']} {d['count'] or 'n'}"
            line = (d["chan"], op, d["slot"], len(ev.where), ev.site)
            self.ops.setdefault(trace.role_name, []).append(line)

    def describe(self) -> str:
        lines = []
        for role_name, ops in self.ops.items():
            lines.append(f"role {role_name}:")
            for chan, op, slot, depth, site in ops:
                where = "" if slot is None else f"[{slot}]"
                lines.append(f"  {'  ' * depth}{chan + where:<9} {op:<8} @ {site}")
        if self.tmem:
            lines.append("tmem access:")
            for role_name, regions in self.tmem.items():
                lines.append(f"  {role_name}: {', '.join(sorted(regions))}")
        return "\n".join(lines)


@dataclass(eq=False)
class Lifetime:
    """A handle or span until close, or a preview until its adopting wait.

    ``RoleTrace.finish`` checks for resources left live at role exit. Handles close in their
    opening region because tracing sees each region once and does not carry handle copies.
    Spans may close in their counted loop's last trip. Previews may cross regions: the end's
    next wait adopts the outstanding preview.
    """

    what: str
    site: str
    block: object  # the region that took it
    region_bound: bool = True
    closed_at: str | None = None
    closed_op: str | None = None


class RoleTrace:
    """Live-resource and event bookkeeping for one traced role instance."""

    def __init__(
        self,
        role_name: str,
        log: ProtocolLog | None,
        ranges=None,
        waits: bool = True,
        instance=None,
        instances: int = 1,
    ):
        self.role_name = role_name
        self.log = log
        self.ranges = ranges  # the trace backend's ranges of this role (tracing.py), or None
        self.trace_waits = ranges is not None and waits
        self.item_block = None  # the work-item loop body (set by the WorkCursor's advance())
        self.live: list[Lifetime] = []  # in the order they were taken
        self.checks: list = []  # end-of-role trace checks (e.g. work cursors)
        self.tma_bars: list = []  # TMA-channel full-barrier pointers handed out (tma.py)
        # One record for the trace checks: channel ops, handle lifetimes, accesses and ordering.
        self.events: list[Event] = []
        self.open_turns: set[str] = set()  # turnstiles whose turn this role holds here
        self.instance = instance  # a shared body's runtime instance index (kernel._dispatch)
        self.instances = instances  # the instances this trace stands for
        self.channels: frozenset[str] = frozenset()  # the channels the role binds (kernel._dispatch)
        self.raw = False  # a raw role (kernel._dispatch)
        # The role issues tcgen05 operations (a Tmem or Umma role): its managed waits and
        # signals take the tcgen05 thread-sync fences (thread_sync.before_sync/after_sync).
        self.tcgen05 = False
        self.teardown_skip = None  # TmemView.skip_teardown_drain's FenceSkip
        # Distinguish the two regions of one scf.if from consecutive independent ifs.
        self.opposite_arms: dict[int, int] = {}
        self._blocks: list = []  # (block, key, kind) of every region an event was recorded in
        self.root = current_block()

    def where(self) -> tuple:
        """The enclosing dynamic regions of the current insertion point, outermost first."""
        out = []
        for block in reversed(self.blocks()[:-1]):
            entry = next((e for e in self._blocks if e[0] == block), None)
            if entry is None:
                entry = (block, len(self._blocks), _region_kind(block))
                if entry[2] == "if":
                    for other, key, kind in self._blocks:
                        if kind == "if" and other.owner.operation == block.owner.operation:
                            self.opposite_arms[key] = entry[1]
                            self.opposite_arms[entry[1]] = key
                            break
                self._blocks.append(entry)
            out.append(entry[1:])
        return tuple(out)

    def block_key(self, block) -> int | None:
        """The key ``where()`` gave ``block`` (None if no event was recorded inside it)."""
        return next((key for b, key, _ in self._blocks if b == block), None)

    def event(self, kind: str, /, **data):  # positional: an event may carry a "kind" field
        site = user_site()
        opted_out = False
        if kind == "access":
            opted_out = self.opt_out("fence", f"{data['storage'][1]} access at {site}")
        elif kind in ("op", "barrier", "barrier_arrive"):
            what = data.get("chan") or getattr(data.get("barrier"), "name", "named barrier")
            opted_out = self.opt_out("liveness", f"{what} at {site}")
        elif kind == "unbound_buffer":
            opted_out = self.opt_out("raw-buffer", f"self.buffer({data['buffer']!r}) at {site}")
        ev = Event(kind, data, site, self.where(), tuple(self.open), opted_out)
        self.events.append(ev)
        return ev

    def opt_out(self, check: str, what: str) -> bool:
        """True (and recorded) when an ``unchecked(check)`` block is active here."""
        opt = active_opt_out(check)
        if opt is None:
            return False
        opt.role = opt.role or self.role_name
        opt.suppressed.append(what)
        return True

    def blocks(self) -> list:
        """The current block and its enclosing blocks up to the role body, innermost first."""
        return _ancestors(current_block(), self.root)

    def record(
        self,
        chan,
        op,
        slot,
        count: int | None = 1,
        order: int | None = None,
        span: bool = False,
    ):
        """Record a channel op. ``count``: a skip's epochs (None if dynamic), else 1;
        ``order``: the end's acquires, waits and skips before it (an acquire or wait), or the
        closing handle's (a close); ``span``: an acquire or wait that takes a span's epoch
        without waiting."""
        self.event("op", chan=chan, op=op, slot=slot, count=count, order=order, span=span)

    def channel_ops(self) -> list[Event]:
        return [ev for ev in self.events if ev.kind == "op"]

    @property
    def open(self) -> list:
        """The open handles and spans, in the order they opened."""
        return [r for r in self.live if r.region_bound]

    def opened(self, res: Lifetime):
        self.live.append(res)

    def closed(self, res: Lifetime, op: str, *, last_trip: bool = False, hint: str = ""):
        """Record ``op`` ending ``res``. A region-bound resource ending in another region leaves
        both regions' live sets changed. ``last_trip``: a span signalling in its loop's last
        trip, which ends it once per take (``Span`` checks the loop)."""
        site = user_site()
        if res.closed_at is not None:
            raise ProtocolError(
                f"{self.role_name}: {res.what} closed twice: {res.closed_op} at {res.closed_at}, then {op} at {site}"
            )
        if res.region_bound and not last_trip and current_block() != res.block:
            raise ProtocolError(
                f"{self.role_name}: {res.what} opened at {res.site} but {op} at "
                f"{site} is in a different dynamic region (loop or branch). Close it in the "
                f"region that opened it{hint}"
            )
        res.closed_at, res.closed_op = site, op
        self.live.remove(res)

    def finish(self):
        for check in self.checks:
            check()
        handles = "; ".join(f"{r.what} opened at {r.site}" for r in self.open)
        if handles:
            raise ProtocolError(
                f"{self.role_name}: handles never closed: {handles}. Close each handle in its opening region."
            )
        if self.live:
            items = "; ".join(f"{r.what} at {r.site}" for r in self.live)
            raise ProtocolError(
                f"{self.role_name}: previews no later wait consumes: {items}. Add a wait() "
                "after the peek in trace order and release its handle; peel the last iteration "
                "if the peek reads the next iteration's epoch."
            )
