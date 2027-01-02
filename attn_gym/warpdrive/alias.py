"""Find potential hazards in declared SMEM/TMEM overlaps; never prove safety.

The diagnostic models single-CTA kernels and accesses annotated with ``tmem.view/access``
or ``handle.view/access``. Footprints cover regions or buffer stages, optionally narrowed
by TMEM lanes and columns per warp. A conflict needs overlapping footprints, a write and
two declared names, or one name that no two-way handoff covers: a buffer or TMEM region
reached through different channels (or, for TMEM, outside every handle), or a one-way stage
and its own refill.

Same-channel/slot handles order whole-region handoffs only when accesses complete before
the closing signal. Other pairs use a happens-before graph: channel edges match epochs,
loops unroll twice, and persistent kernels cover two work items (one otherwise).
``RULES`` holds the PTX citations. Raw ordering instructions are legal but invisible.

Reports distinguish:

* ``potential hazard``: a conflicting pair with an established missing edge;
* ``unverified``: an invisible access or edge, a cluster, or unknown epoch correspondence.
  One name reused under one-way channels inside runtime loops or branches is always here.
  Prologues, peeled iterations, raw state, exclusive-ring skips, round-robin instances and
  branches (or unmatched loops) before an exchange can make traced epochs incomparable
  (``_Shift``);
* ``no hazard found``: no hazard among annotated accesses, not a proof.

``alias_check="warn"`` adds the report to ``describe()`` and warns once about findings.
``"strict"`` raises on potential hazards; ``"off"`` skips the diagnostic. Explicit ``commit(releases=...)`` assertions always run.
Leave an access unannotated to exclude it. Annotations emit no IR;
ordering wrappers emit only the wrapped instruction. See ``docs/warpdrive/storage.md``.
"""

from __future__ import annotations

import warnings
from collections import defaultdict, deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, replace
from functools import cache, cached_property
from itertools import chain, combinations
from typing import TYPE_CHECKING

from cutlass import cute

from attn_gym.warpdrive import fences
from attn_gym.warpdrive.protocol import PTX, Event, ProtocolError, RoleEvents, Stage, current_trace, fence_skip
from attn_gym.warpdrive.thread_sync import after_sync, before_sync
from attn_gym.warpdrive.tmem import footprint_span

if TYPE_CHECKING:
    from attn_gym.warpdrive.kernel import WarpSpecialized

MODES = ("warn", "strict", "off")


@dataclass(frozen=True)
class Rule:
    statement: str
    citation: str


# PTX rules used by the diagnostic; keep citations and semantics together.
RULES = {
    "pipelined": Rule(
        "Same-warp tcgen05 pairs execute in issue order only when pipelined: mma A read -> mma D "
        "write (same cta_group), mma D write -> mma D write (same accumulator), st -> ld, "
        "st -> st, ld -> st. mma D write -> mma A read is not pipelined; different warps never "
        "are.",
        f"PTX ISA 9.5 9.7.18.6.2 Pipelined tcgen05 Instructions "
        f"({PTX}#tcgen05-memory-consistency-model-pipelined-instructions)",
    ),
    "commit": Rule(
        "tcgen05.commit tracks the earlier tcgen05.mma/cp/shift of the issuing thread with the "
        "same cta_group, not tcgen05.ld/st, TMA or other threads' operations.",
        f"PTX ISA 9.5 9.7.18.12.1 tcgen05.commit ({PTX}#tcgen-async-sync-operations-commit) and "
        f"9.7.18.6.2.1 ({PTX}#tcgen05-memory-consistency-model-pipelined-instructions-implicit)",
    ),
    "wait_group_read": Rule(
        "cp.async.bulk.wait_group.read N returns once all but the N most recent bulk groups of "
        "the executing thread finished reading their sources; other threads learn it only "
        "through a later synchronization by that thread.",
        f"PTX ISA 9.5 9.7.10.28.6.2 cp.async.bulk.wait_group "
        f"({PTX}#data-movement-and-conversion-instructions-cp-async-bulk-wait-group)",
    ),
    "proxy": Rule(
        "Generic-proxy and async-proxy (TMA, tcgen05.mma operand) accesses to the same SMEM need "
        "fence.proxy.async in the generic thread before the synchronization.",
        f"PTX ISA 9.5 9.7.10.28.2 Async Proxy ({PTX}#async-proxy) and 9.7.18.6.5 "
        f"({PTX}#tcgen05-memory-consistency-model-smem-access)",
    ),
    "tmem_store": Rule(
        "tcgen05.st completes only at tcgen05.wait::st; a thread handing stored columns to "
        "another thread or to tcgen05.mma waits (warpdrive's tmem_store fence) before it "
        "signals.",
        f"PTX ISA 9.5 9.7.18.6.2.1.2 and 9.7.18.6.3 ({PTX}#tcgen05-memory-consistency-model-inter-thread-sync)",
    ),
    "tmem_load": Rule(
        "tcgen05.ld completes only at tcgen05.wait::ld; a thread handing loaded columns to a "
        "later writer waits (warpdrive's tmem_load fence) before it signals, or stores from the "
        "same warp afterwards and waits for that store (ld -> st is pipelined).",
        f"PTX ISA 9.5 9.7.18.6.2 and 9.7.18.6.3 ({PTX}#tcgen05-memory-consistency-model-inter-thread-sync)",
    ),
    "complete_tx": Rule(
        "A TMA load's complete-tx publishes only that copy's bytes on its barrier; it does not "
        "order the issuing thread's other memory operations.",
        f"PTX ISA 9.5 8.9.1.1 Asynchronous Operations ({PTX}#program-order-async-operations)",
    ),
    "cp_async_arrive": Rule(
        "cp.async.mbarrier.arrive publishes the cp.async copies its thread issued before it; it is no "
        "release of the thread's other memory operations, nor of what the thread waited for.",
        f"PTX ISA 9.5 9.7.15.16.18 cp.async.mbarrier.arrive "
        f"({PTX}#parallel-synchronization-and-communication-instructions-cp-async-mbarrier-arrive)",
    ),
    "channel": Rule(
        "A managed signal (commit/release) followed by the matching wait/acquire of the same "
        "channel, slot and epoch orders what the signaller completed before it; the consumers "
        "of one fan-out epoch (and the producers of one fan-in epoch) are mutually unordered.",
        "docs/warpdrive/channels.md (Stages and phases; Counts come from the roles); "
        "PTX ISA 9.5 9.7.15.16.16 mbarrier.arrive "
        f"({PTX}#parallel-synchronization-and-communication-instructions-mbarrier-arrive)",
    ),
    "barrier": Rule(
        "Warps of one role are ordered within a handle only by a barrier over the whole role "
        "between the two accesses (record it with named_barrier). Different warps are never "
        "pipelined; PTX also requires tcgen05.wait::ld/st before that sync (manual waits are "
        "invisible), and tcgen05.fence::before/after_thread_sync "
        "around it, which the recorded barriers of a tcgen05 role emit.",
        f"PTX ISA 9.5 9.7.18.6.2 and 9.7.18.6.3 ({PTX}#tcgen05-memory-consistency-model-inter-thread-sync)",
    ),
    "stages": Rule(
        "A ring hands over one stage at a time: overlapping buffers bound to one channel must "
        "overlap only in the same stage.",
        "docs/warpdrive/channels.md (Stages and phases)",
    ),
}

# Threads signals follow each thread's accesses. Warps signals follow bar.warp.sync,
# which orders the warp's lane accesses.
THREAD_SIGNALS = ("Threads", "Warps")
HAZARD = "potential hazard"
RAW_ONLY = "only a raw signal (signal=False) would order them, and it is not visible"
UNVERIFIED = "unverified"
LATE_COPY = "the trace does not show whether a TMA copy was issued after a wait that follows its acquire"
OUTSIDE_PATHS = "ordering outside channel paths is not modeled"
# Unknown epoch correspondence is a modeling gap, not a hazard finding (_order).
EPOCHS = "epochs"


# Recording wrappers: the same instruction as the cute.arch call, plus a trace event


def _record(kind: str, /, **data):
    trace = current_trace()
    if trace is not None:
        trace.event(kind, **data)


def fence_async_shared():
    """``cute.arch.fence_view_async_shared()`` (fence.proxy.async), visible to the diagnostic."""
    cute.arch.fence_view_async_shared()
    _record("fence", kind="smem_async")


def bulk_commit_group():
    """``cute.arch.cp_async_bulk_commit_group()``, visible to the diagnostic."""
    cute.arch.cp_async_bulk_commit_group()
    _record("bulk_commit")


def bulk_wait_group(n: int, *, read: bool = True):
    """``cute.arch.cp_async_bulk_wait_group(n, read=read)``, visible to the diagnostic."""
    cute.arch.cp_async_bulk_wait_group(n, read=read)
    _record("bulk_wait", n=n, read=read)


def named_barrier(barrier_id: int, number_of_threads: int, *, skip_fence=None, reason=None):
    """Emit ``cute.arch.barrier`` and record it for the alias diagnostic.

    Only a barrier over the whole calling role (``number_of_threads == 32 * warps``)
    orders its warps. A tcgen05 role fences both sides, as ``NamedBarrier.sync()`` does, and
    ``skip_fence``/``reason`` drop them as there. ``NamedBarrier.sync()`` records the same
    event with an allocated ID. A hand-picked ID owned by the layer, a named channel or a
    ``NamedBarrier`` raises.
    """
    trace = current_trace()
    skip = fence_skip(skip_fence, reason, "alias.named_barrier")
    before_sync(trace, skip)
    cute.arch.barrier(barrier_id=barrier_id, number_of_threads=number_of_threads)
    after_sync(trace, skip)
    # Static IDs can be checked for collisions with allocated barriers.
    _record("barrier", threads=number_of_threads, id=barrier_id if type(barrier_id) is int else None)


# Per-role trace data


@dataclass
class Access:
    _kernel: WarpSpecialized = field(repr=False, compare=False)
    role: RoleEvents
    index: int  # event index in role.events
    storage: tuple[str, str]  # ("tmem" | "smem", name)
    slot: int | None
    read: bool
    write: bool
    agent: str
    open_handles: tuple
    site: str
    handle: object = None  # owns the SMEM stage view

    @cached_property
    def parts(self) -> list:
        """The footprint as ``(warp, lanes, span)`` parts."""
        return _parts(self._kernel, self.role.events[self.index], self.role)

    @property
    def owning_handles(self) -> tuple:
        """A SMEM stage view uses its own handle; TMEM uses every open handle."""
        return self.open_handles if self.handle is None else (self.handle,)

    @classmethod
    def from_event(cls, kernel: WarpSpecialized, role: RoleEvents, index: int) -> Access:
        ev = role.events[index]
        d = ev.data
        return cls(
            kernel,
            role,
            index,
            d["storage"],
            d["slot"],
            d["read"],
            d["write"],
            d["agent"],
            ev.open,
            ev.site,
            d.get("handle"),
        )

    def describe(self) -> str:
        mode = "read/write" if self.read and self.write else "write" if self.write else "read"
        slot = "" if self.slot is None else f"[{self.slot}]"
        return f"{self.role.name} {mode} {self.storage[1]}{slot} by {self.agent} @ {self.site}"


class AccessView:
    """One finished trace's accesses in role and event order, with footprints built on demand."""

    def __init__(self, kernel: WarpSpecialized, roles: list[RoleEvents]):
        self.kernel = kernel
        self.roles = roles

    @cached_property
    def declared_pairs(self) -> list[tuple[str, tuple[str, str]]]:
        return declared_pairs(self.kernel)

    @cached_property
    def dynamic(self) -> bool:
        """Whether a channel operation or an annotated access sits in a runtime loop or branch."""
        return any(ev.where for r in self.roles for ev in r.events if ev.kind in ("open", "close", "op", "access"))

    @cached_property
    def dynamic_one_way(self) -> bool:
        return self.dynamic and any(not ch.empty for ch in self.kernel._ws_chans.values())

    @cached_property
    def raw_epochs(self) -> dict[str, str]:
        """Why each channel whose ``end.state`` some role touches has unknown epochs."""
        out: dict[str, str] = {}
        for role in self.roles:
            # Any participant can redirect a counted arrival, even for two untouched ends.
            # Named Slots ignore their phase bits and still use the caller's literal slot.
            for name in role.raw_state_channels:
                chan = self.kernel._ws_chans[name]
                if not (chan.named and chan.fixed):
                    out.setdefault(name, f"{name}: {role.name} reads or assigns end.state")
        return out

    @cached_property
    def _accesses(self) -> list[Access]:
        return [
            Access.from_event(self.kernel, role, i)
            for role in self.roles
            for i, ev in enumerate(role.events)
            if ev.kind == "access"
        ]

    @cached_property
    def _fence_sides(self) -> dict[tuple[int, bool], list[Access]]:
        out: dict[tuple[int, bool], list[Access]] = {}
        for access in self._accesses:
            if access.role.events[access.index].opted_out:
                continue
            for side in {(id(h.chan), h.producer) for h in access.owning_handles}:
                out.setdefault(side, []).append(access)
        return out

    def all_accesses(self) -> list[Access]:
        return self._with_footprints(self._accesses)

    def for_fence_side(self, chan, producer: bool) -> list[Access]:
        return self._with_footprints(self._fence_sides.get((id(chan), producer), []))

    @staticmethod
    def _with_footprints(accesses: list[Access]) -> list[Access]:
        # An out-of-bounds footprint is an error even if no other access touches the region.
        for access in accesses:
            _ = access.parts
        return accesses


@dataclass
class Finding:
    severity: str
    text: str
    rule: str

    def describe(self) -> str:
        return f"{self.severity}: {self.text} [{self.rule}]"


@dataclass
class AliasResult:
    names: tuple[str, str]
    kind: str  # "tmem" | "smem"
    pairs: int = 0  # conflicting annotated access pairs examined
    findings: list = field(default_factory=list)
    unverified: list = field(default_factory=list)  # reasons

    @property
    def status(self) -> str:
        if any(f.severity == HAZARD for f in self.findings):
            return HAZARD
        if self.unverified or self.findings:
            return UNVERIFIED
        return "no hazard found"

    def record(self, found: Finding | str | None) -> None:
        if isinstance(found, str):
            self.unverified.append(found)
        elif found is not None and all(f.text != found.text for f in self.findings):
            self.findings.append(found)

    def describe(self) -> str:
        head = f"  {self.names[0]} ~ {self.names[1]} ({self.kind})  {self.status}"
        if self.status == "no hazard found":
            head += f" among {self.pairs} conflicting annotated access pair(s)"
        lines = [head]
        lines += [f"      {f.describe()}" for f in self.findings]
        lines += [f"      unverified: {r}" for r in dict.fromkeys(self.unverified)]
        return "\n".join(lines)


@dataclass(frozen=True)
class UnboundBuffer:
    """An inspection finding of ``unbound_buffers``: a ``self.buffer()`` call outside the
    channels binding ``buffer``, described by ``text``. It is listed, never warned or raised."""

    buffer: str
    text: str


@dataclass
class AliasReport:
    results: list
    unbound: list[UnboundBuffer] = field(default_factory=list)

    def describe(self) -> str:
        lines = [*(r.describe() for r in self.results), *(f"  unbound buffer: {u.text}" for u in self.unbound)]
        if not lines:
            return ""
        head = "Alias diagnostic (bug finder: reports potential hazards; never proves safety)"
        return "\n".join([head, *lines])

    @property
    def hazards(self) -> list:
        return [r for r in self.results if r.status == HAZARD]

    @property
    def flagged(self) -> list:
        """Aliases named by warnings: potential hazards or edges only raw signals could supply."""
        return [r for r in self.results if r.findings]


# Declared overlaps and footprints


def _overlap(a: range | None, b: range | None) -> bool:
    """Overlap of contiguous spans; even an unknown span cannot overlap an empty one."""
    if a is None or b is None:
        return (a is None or bool(a)) and (b is None or bool(b))
    return max(a.start, b.start) < min(a.stop, b.stop)


def smem_overlap(kernel, xn: str, yn: str) -> bool:
    """SMEM buffers ``xn`` and ``yn`` share a root allocation and may share bytes (a buffer
    overlaps itself). Each extent runs from the root's first byte to the buffer's ``nbytes``,
    which counts a composed layout's offset, so the test may find an overlap the layouts do not
    have but never misses one."""
    buffers, resolved = kernel._ws_smem_buffers, kernel._ws_results.smem
    x, y = resolved[xn].nbytes, resolved[yn].nbytes
    return buffers[xn].root is buffers[yn].root and _overlap(
        range(x) if x is not None else None, range(y) if y is not None else None
    )


def declared_pairs(kernel) -> list[tuple[str, tuple[str, str]]]:
    pairs = []
    plan = kernel.tmem_plan
    if plan is not None:
        for x, y in combinations(plan.regions.values(), 2):
            if x.alias_of is None and y.alias_of is None:
                continue  # non-alias regions are disjoint
            spans = [range(plan.col(r.name, j), plan.col(r.name, j) + r.cols) for r in (x, y) for j in range(r.slots)]
            xs, ys = spans[: x.slots], spans[x.slots :]
            if any(_overlap(p, q) for p in xs for q in ys):
                pairs.append(("tmem", (y.name, x.name)))
    for xn, yn in combinations(kernel._ws_results.smem, 2):
        if smem_overlap(kernel, xn, yn):
            pairs.append(("smem", (yn, xn)))
    # A buffer bound by several channels overlaps itself across them, like a declared overlap.
    pairs += [("smem", (name, name)) for name, res in kernel._ws_results.smem.items() if len(set(res.channels)) > 1]
    return pairs


def _span(value, warp: int) -> range:
    return footprint_span(value(warp) if callable(value) else value)


def _parts(kernel, ev, role: RoleEvents) -> list:
    kind, name = ev.data["storage"]
    if kind == "tmem":
        plan = kernel.tmem_plan
        base, width = plan.col(name, ev.data["slot"]), plan.regions[name].cols
        parts = []
        warps = ev.data["warps"] or role.warps
        if not set(warps) <= set(role.warps):
            raise ProtocolError(
                f"{role.name}: access to {name} @ {ev.site} names warps {warps}, outside the role's warps {role.warps}"
            )
        for w in warps:
            lanes = ev.data["lanes"]
            if lanes is None:
                lanes = range(128) if ev.data["agent"] == "umma" else range(32 * (w % 4), 32 * (w % 4) + 32)
            cols = ev.data["cols"]
            cols = range(width) if cols is None else _span(cols, w)
            lanes = _span(lanes, w)
            if cols.start < 0 or cols.stop > width or lanes.start < 0 or lanes.stop > 128:
                raise ProtocolError(
                    f"{role.name}: access to {name} @ {ev.site}: warp {w}'s footprint (lanes "
                    f"{lanes}, cols {cols}) leaves the region (128 lanes, {width} cols)"
                )
            parts.append((w, lanes, range(base + cols.start, base + cols.stop)))
        return parts
    res = kernel._ws_results.smem[name]
    rec = ev.data.get("handle")
    slot = ev.data["slot"]
    if slot is None and rec is not None:
        return smem_stage_parts(res, role, rec.chan, rec.producer)
    span = res.stage_span(slot) if slot is not None else None
    return [(None, None, range(*span) if span is not None else None)]


def smem_stage_parts(res, role: RoleEvents, chan, producer: bool) -> list:
    """Physical spans a rotating end can address, or an unknown SMEM footprint."""
    if chan.rotates and res.stage_span(0) is not None:
        first, stride = role.epoch_walk(chan, producer)
        # A dynamic trip count changes the ordinal, not its residue. Raw state can change both.
        if stride > 1 and chan.n % stride == 0 and chan.name not in role.raw_state_channels:
            return [(None, None, range(*res.stage_span(s))) for s in range(first, chan.n, stride)]
    return [(None, None, None)]


def _conflicts(a: Access, b: Access) -> list[tuple]:
    """Warp pairs whose footprints overlap (``(None, None)`` for SMEM)."""
    return [(wa, wb) for wa, la, sa in a.parts for wb, lb, sb in b.parts if _overlap(la, lb) and _overlap(sa, sb)]


# Completion of one access at a signal (the first hop of an ordering edge)

# For each fence kind a completion may need: the rule a missing one breaks, and why.
_FENCES = {
    "tmem_store": (
        "tmem_store",
        "tcgen05.st completes only at tcgen05.wait::st (a tmem_store fence)",
    ),
    "tmem_load": (
        "tmem_load",
        (
            "tcgen05.ld completes only at tcgen05.wait::ld (tmem_load), or at tcgen05.wait::st "
            "after a later tcgen05.st of every warp that loaded"
        ),
    ),
    "smem_async": (
        "proxy",
        (
            "no fence.proxy.async between a generic access and a later {agent} access (channel "
            "smem_async fence or fence_async_shared())"
        ),
    ),
}


@cache  # asked for every access pair and signal
def _required(storage: str, mine: tuple, theirs: tuple) -> tuple[str, ...]:
    """``fences.required`` between accesses given as ``(agent, read, write)``."""

    def modes(agent, read, write):
        return [fences.Access(agent, w) for w, used in ((False, read), (True, write)) if used]

    return fences.required(storage, modes(*mine), modes(*theirs))


def mech_name(mech) -> str:
    """A signal mechanism's name: ``"Threads"``, ``"Warps"``, ``"CpAsync"``, ``"Umma"`` or ``"Tma"``."""
    return getattr(mech, "__name__", type(mech).__name__)


def access_warps(parts, role_warps) -> set:
    """The warps making an access: those of its declared footprint, else ``role_warps``."""
    return {w for w, _, _ in parts or () if w is not None} or set(role_warps)


def _on_path(event: Event, first: Event, second: Event) -> bool:
    """Whether the event's enclosing regions also enclose either endpoint.

    This checks region membership; callers establish event order.
    """
    return any(where[: len(event.where)] == event.where for where in (first.where, second.where))


def _between(role: RoleEvents, seq: list[int], lo: int, hi: int):
    """Events of ``role`` at positions ``lo < p < hi`` of ``seq`` (event indices) that run
    whenever the events at ``lo`` and ``hi`` both do: those outside any branch or loop that
    encloses neither. A conditional or possibly zero-trip event completes nothing."""
    ends = role.events[seq[lo]], role.events[seq[hi]]
    events = (role.events[seq[p]] for p in range(lo + 1, hi))
    return [ev for ev in events if _on_path(ev, *ends)]


def _bulk_done(between: list) -> bool:
    """Whether a bulk wait among ``between`` covers a TMA store issued before them."""
    groups = 0  # commits since the store, which joins the first of these groups
    for ev in between:
        if ev.kind == "bulk_commit":
            groups += 1
        elif ev.kind == "bulk_wait" and groups and groups > ev.data["n"]:
            return True
    return False


def _load_waited(a, between: list, signal_fences, role_warps) -> bool:
    """Whether every warp that made TMEM load ``a`` later stored to TMEM and waited for that
    store (a ``tmem_store`` fence after it, standalone or run by a managed signal, or the
    signal's own ``signal_fences``): a same-warp ``ld -> st`` is pipelined, so waiting for the
    store waits for the load. An access that also writes is its own later store."""
    stored = access_warps(a.parts, role_warps) if a.write else set()
    waited: set = set()
    for ev in between:
        d = ev.data
        if ev.kind == "access" and d["write"] and d["agent"] == "threads":
            if d["storage"][0] == "tmem":
                stored |= set(d["warps"] or role_warps)
        elif "tmem_store" in fences.event_fences(ev):
            waited |= stored
    if "tmem_store" in signal_fences:
        waited |= stored
    return access_warps(a.parts, role_warps) <= waited


# What each lane must do before an Umma signal's elected commit can publish its own access.
_UMMA_PUBLISHES = {
    "smem": "each lane runs fence_async_shared() before an async-proxy access",
    "tmem": "each lane waits for its tcgen05.ld/st (tcgen05.wait::ld/st) and runs tcgen05_before_thread_sync()",
}


def completion(
    a,
    other,
    role: RoleEvents,
    seq,
    pos_a: int,
    pos_e: int,
    *,
    mech: str,
    fence,
    own: bool,
    signal: str | None = None,
) -> Finding | None:
    """Why the signal at ``pos_e`` of ``role``'s executed ``seq`` (event indices) does not
    complete access ``a`` at ``pos_a`` for a conflicting later access ``other``; None if it does.

    ``a`` and ``other`` have ``agent``, ``read`` and ``write``, and ``a`` also ``storage`` and
    ``parts``, like ``Access``; a storage kind other than TMEM or SMEM takes the mechanism rules
    only. The signal has mechanism ``mech`` (described as ``signal``, default ``mech``) and runs
    ``fence`` first; ``own``: it is the commit of ``a``'s own TMA handle. TMEM accesses need
    the fences ``fences.RULES`` requires; a generic SMEM access needs ``smem_async`` before any
    async-proxy access (``RULES["proxy"]``), a wider rule than ``fences.RULES``' two SMEM ones.
    """
    signal = signal or mech
    if a.agent == "tma" and a.write:
        if own and mech == "Tma":
            return None
        return Finding(
            HAZARD,
            "a TMA load is published only by the transaction count of the handle whose barrier "
            f"it uses, not by this {signal} signal",
            "complete_tx",
        )
    if a.agent == "tma":
        if mech not in THREAD_SIGNALS:
            return Finding(HAZARD, "nothing waits for the TMA store's source reads", "wait_group_read")
        if _bulk_done(_between(role, seq, pos_a, pos_e)):
            return None
        return Finding(
            UNVERIFIED,
            "no recorded bulk_wait_group(read=True) covers the store before the signal",
            "wait_group_read",
        )
    if a.agent == "umma":
        if mech == "Umma":
            return None
        return Finding(
            HAZARD,
            f"tcgen05.mma completes only through tcgen05.commit, not this {signal} signal",
            "commit",
        )
    if mech == "Umma" and a.storage[0] in _UMMA_PUBLISHES:
        # Valid when each lane completes its access and the warp synchronizes before the elected
        # commit; the trace sees no warp sync (fences.py).
        return Finding(
            UNVERIFIED,
            f"a {signal} signal publishes this thread's access only if {_UMMA_PUBLISHES[a.storage[0]]}, then "
            "the warp synchronizes before the elected commit, which is not checked",
            "commit",
        )
    if mech not in THREAD_SIGNALS:
        return Finding(
            HAZARD,
            f"a {signal} signal does not publish this thread's accesses",
            {"Umma": "commit", "CpAsync": "cp_async_arrive"}.get(mech, "complete_tx"),
        )
    if a.storage[0] == "smem":  # RULES["proxy"]: a generic access before any async-proxy one
        kinds = ("smem_async",) if other.agent in ("tma", "umma") else ()
    else:
        kinds = _required(a.storage[0], (a.agent, a.read, a.write), (other.agent, other.read, other.write))
    if not kinds:
        return None
    between = _between(role, seq, pos_a, pos_e)
    # Managed signals record their fences on their close events, not as fence events.
    ran = set(fence).union(*(fences.event_fences(ev) for ev in between))
    for kind in kinds:
        if kind in ran or (kind == "tmem_load" and _load_waited(a, between, fence, role.warps)):
            continue
        rule, why = _FENCES[kind]
        return Finding(UNVERIFIED, why.format(agent=other.agent), rule)
    return None


def _completion(a: Access, seq: list[int], pos_a: int, pos_e: int, other) -> Finding | None:
    """Return the missing completion edge, or None if ``a`` is published by the signal.

    ``pos_a`` indexes the access and ``pos_e`` its candidate close in ``seq``; ``other`` is the
    conflicting access that would synchronize with that signal.
    """
    close = a.role.events[seq[pos_e]]
    rec = close.data["handle"]
    chan = rec.chan
    side = "producer" if rec.producer else "consumer"
    mech = mech_name(chan.mechanism(side, rec.role))
    where = f"{a.describe()} before {chan.name} {close.site}"
    if not close.data["signal"]:
        return Finding(UNVERIFIED, f"{where}: raw signal (signal=False) is not visible", "channel")
    found = completion(
        a,
        other,
        a.role,
        seq,
        pos_a,
        pos_e,
        mech=mech,
        fence=chan.fences(side, rec.role) if close.data["fenced"] else (),
        own=rec is a.handle and rec.producer,
        signal=f"{mech} {side}",
    )
    return None if found is None else Finding(found.severity, f"{where}: {found.text}", found.rule)


def _release_reads(view: AccessView, role: RoleEvents, pos: int, publish: int, where: str) -> None:
    """A claim must describe real, completed reads of the cited stage, not a region-wide grant."""
    events = role.events
    rec = events[pos].data["handle"]
    close = role.close_after(rec, pos)
    if close is None or close >= publish:
        raise ProtocolError(f"{where}: close the read at {rec.site} before publishing it")
    reads = [a for a in view.for_fence_side(rec.chan, False) if a.role is role and rec in a.owning_handles and a.read]
    if not reads:
        raise ProtocolError(f"{where}: no annotated read in the stage opened at {rec.site}")
    # Traced ordinals are exact only for straight-line exchanges without resets or rotation.
    exact = not rec.chan.owned_epochs and all(
        rec.chan.name not in r.raw_state_channels
        and not any(e.where and e.kind == "open" and e.data["handle"].chan is rec.chan for e in r.events)
        for r in view.roles
    )
    # SMEM views identify their stage. For TMEM, match the physical columns, including aliases,
    # both for the claimed read and for a saved pointer that outlives the handle.
    fill = [
        a
        for a in view.for_fence_side(rec.chan, True)
        if a.storage[0] == "tmem"
        and a.write
        and (not exact or any(h.chan is rec.chan and h.producer and h.order == rec.order for h in a.owning_handles))
    ]

    def reads_fill(access: Access) -> bool:
        return access.storage[0] == "tmem" and any(_conflicts(w, access) for w in fill)

    for read in reads:
        if read.handle is None and not reads_fill(read):
            raise ProtocolError(f"{where}: no matching producer write for {read.describe()}")
        # Require completion even against an async-proxy overwrite.
        writer = replace(read, agent="umma", read=False, write=True)
        # A span close runs on the last trip only. It cannot drain an earlier publication.
        seq = [
            j
            for j in range(read.index, publish + 1)
            if events[j].data.get("once") != "last" or events[j].data["handle"].held_in is None
        ]
        if found := _completion(read, seq, 0, len(seq) - 1, writer):
            raise ProtocolError(f"{where}: {found.text}")

    # Before the publication, a raw use or a read after close invalidates the claim. Another
    # candidate wait (possibly the other arm) is checked separately.
    names = {read.storage for read in reads}
    for j in range(pos + 1, publish):
        event = events[j]
        if event.kind == "open" and event.data["handle"].chan is rec.chan:
            break
        if event.kind == "raw" and event.data["storage"] in names:
            raise ProtocolError(f"{where}: raw or later access to {event.data['storage'][1]} at {event.site}")
        if event.kind == "access" and event.data["read"] and (j > close or event.opted_out):
            late = Access.from_event(view.kernel, role, j)
            if late.storage in names or reads_fill(late):
                raise ProtocolError(f"{where}: raw or later access to {late.storage[1]} at {late.site}")

    # The producer may already overwrite the columns. A later synchronization can hand
    # them back only on paths where it runs. Whether it actually does is an alias question.
    published = events[publish]
    waits = []
    for j in range(publish + 1, len(events)):
        event = events[j]
        if event.waits_for_peer(role):
            if event.data.get("once") == "first":
                # A span waits exactly once. A publication inside its loop can repeat after
                # the wait, but one outside it precedes the whole nonempty counted loop.
                if event.data["span_trips"] > 1 and published.where[: len(event.where)] == event.where:
                    continue
                event = replace(event, where=event.where[:-1])
            if published.where[: len(event.where)] == event.where:
                return
            waits.append(event)
        if event.kind != "access" or not event.data["read"] or event.open:
            continue
        if role.mutually_exclusive(published, event) or any(_on_path(w, published, event) for w in waits):
            continue
        late = Access.from_event(view.kernel, role, j)
        if reads_fill(late):
            raise ProtocolError(f"{where}: later access to {late.storage[1]} at {event.site}, outside every handle")


def check_releases(view: AccessView) -> None:
    """Check every possible latest read on a real publication. This assertion creates no edge.

    An optional wait may not have executed. Scan past it to earlier candidates until
    a wait dominates the commit. Never match a wait from a different loop iteration.
    """
    for role in view.roles:
        for i, ev in enumerate(role.events):
            for source in ev.data.get("releases", ()):
                where = f"{role.name}: {ev.data['handle'].chan.name}.commit(releases={source.name}) at {ev.site}"
                found = False
                for pos in range(i - 1, -1, -1):
                    start = role.events[pos]
                    if start.kind == "op" and start.data["chan"] == source.name and start.data["op"] == "skip":
                        raise ProtocolError(f"{where}: cannot match across a skip")
                    if start.kind != "open":
                        continue
                    rec = start.data["handle"]
                    if rec.chan is not source or rec.producer:
                        continue
                    outer, inner = sorted((start.where, ev.where), key=len)
                    if inner[: len(outer)] != outer or any(kind != "if" for _, kind in inner[len(outer) :]):
                        raise ProtocolError(f"{where}: cannot match {rec.site} across loops or different branches")
                    _release_reads(view, role, pos, i, where)
                    found = True
                    if outer == start.where:
                        break
                if not found:
                    raise ProtocolError(f"{where}: no preceding wait")


# Same-thread ordering inside one handle period


def _pipelined(first: Access, second: Access) -> bool:
    if first.agent == second.agent == "threads":
        return True  # SMEM program order; TMEM st -> ld, st -> st, ld -> st
    # A-operand read -> D write. Annotations do not establish equal accumulator shapes for D -> D.
    return first.storage[0] == "tmem" and first.agent == second.agent == "umma" and not first.write and second.write


def _synced(first: Access, second: Access, path: list, barriers: list[int]) -> bool:
    """Whether recorded waits complete TMEM ``first`` before a whole-role barrier in ``path``."""
    kinds = _required("tmem", *((x.agent, x.read, x.write) for x in (first, second)))
    for i in barriers:
        ran = {kind for ev in path[:i] for kind in fences.event_fences(ev)}
        if all(
            kind in ran or (kind == "tmem_load" and _load_waited(first, path[:i], (), first.role.warps))
            for kind in kinds
        ):
            return True
    return False


def _same_period(first: Access, second: Access, warp_pairs, between=None) -> Finding | None:
    """Check program order within one thread set.

    ``between`` contains the separating events; by default it uses one handle's trace order.
    """
    if between is None:
        between = first.role.events[first.index + 1 : second.index]
    ends = first.role.events[first.index], second.role.events[second.index]
    path = [e for e in between if _on_path(e, *ends)]
    barriers = [
        i for i, e in enumerate(path) if e.kind == "barrier" and e.data["threads"] == 32 * len(first.role.warps)
    ]
    pair = f"{first.describe()} then {second.describe()}"
    for wa, wb in warp_pairs:
        if wa == wb and _pipelined(first, second):  # TMEM warp indices, or (None, None) for SMEM
            continue
        if first.storage[0] == "tmem" and first.agent == "threads":
            if _synced(first, second, path, barriers):
                continue
            return Finding(
                UNVERIFIED,
                f"{pair}: warps {wa} and {wb} touch the same TMEM lanes and columns without a recorded "
                "tcgen05.wait followed by a named_barrier over the role",
                "barrier",
            )
        if wa != wb:
            return Finding(UNVERIFIED, f"{pair}: a barrier between warps cannot complete an MMA", "barrier")
        if (
            first.storage == second.storage
            and first.storage[0] == "tmem"
            and first.agent == second.agent == "umma"
            and first.write
            and second.write
        ):
            return Finding(
                UNVERIFIED, f"{pair}: pipelined only if both accumulators have one address and shape", "pipelined"
            )
        else:
            return Finding(
                HAZARD, f"{pair}: not a pipelined pair in one thread, and no completion wait between them", "pipelined"
            )
    return None


# Whole-region handoff through one channel


def _handoff_handles(acc: Access) -> list:
    """Return handles that hand over all of ``acc``'s storage.

    A stage view uses its own channel's handle. Other accesses can use any open Slots or
    one-stage Ring handle. A deeper Ring orders epochs e and e + n, not consecutive epochs,
    so it can hand over only storage indexed by its stage.
    """
    if acc.handle is not None:
        return [acc.handle]
    # Round-robin epochs interleave roles, so this program-order handoff cannot match them.
    # _Graph._link uses guessed edges instead.
    return [
        h for h in acc.owning_handles if not h.chan.internal and not h.chan.rotates and (h.chan.fixed or h.chan.n == 1)
    ]


def _handle_on(acc: Access, chan, slot):
    return next((h for h in _handoff_handles(acc) if h.chan is chan and h.slot == slot), None)


def _round_trip(ha, hb) -> bool:
    """One-way stages have no return. CpAsync cannot relay one consumer's release to the next."""
    return ha.chan.empty and (ha.producer or hb.producer or mech_name(ha.chan.producer) != "CpAsync")


def _handoff(a: Access, b: Access, ha, hb, warp_pairs) -> list[Finding]:
    """What keeps handles ``ha`` and ``hb`` on the same channel and slot from ordering the pair: one
    finding, or each access's failed completion (empty: ordered)."""
    chan = ha.chan
    if a.role is b.role:
        # Same-role handles separate accesses only when the first closes before the second
        # opens. Overlapping lifetimes share one period.
        first, hf, second, hs = (a, ha, b, hb) if a.index < b.index else (b, hb, a, ha)
        close = first.role.close_after(hf, first.index)
        separated = hf is not hs and close is not None and close < second.role.stages[hs].open
        if not separated:
            found = _same_period(first, second, warp_pairs)
            if found is not None:
                return [found]
    elif ha.producer == hb.producer and not (chan.exclusive and not ha.producer):
        # Distinct rotators do not join the same epoch. _parts already excludes statically
        # disjoint stages; do not diagnose an unordered join from an unknown footprint.
        if chan.rotates and all(x.role.epoch_walk(chan, ha.producer)[1] > 1 for x in (a, b)):
            return [
                Finding(
                    UNVERIFIED,
                    f"{a.describe()} and {b.describe()}: distinct rotating ends of {chan.name}; "
                    "stage footprints are not known to be disjoint",
                    "stages",
                )
            ]
        # Exclusive consumers own separate epochs. Producer reuse orders them once each
        # access completes before its handle closes.
        side = "producers" if ha.producer else "consumers"
        return [
            Finding(
                HAZARD,
                f"{a.describe()} and {b.describe()}: {side} of one {chan.name} epoch are unordered",
                "channel",
            )
        ]
    # Other epochs: each access must complete before its own handle's close signals.
    failed = []
    for x, hx, other in ((a, ha, b), (b, hb, a)):
        seq = list(range(len(x.role.events)))
        close = x.role.close_after(hx, x.index)
        if close is None:
            failed.append(Finding(UNVERIFIED, f"{x.describe()}: its {chan.name} handle never closes", "channel"))
            continue
        found = _completion(x, seq, x.index, close, other)
        if found is not None:
            failed.append(found)
    return failed


# Cross-channel happens-before graph


UNROLL_LIMIT = 100_000  # events per role after unrolling (each loop level doubles it)
SEARCH_LIMIT = 5_000_000  # graph states visited per compile


class _TooLarge(Exception):
    pass


@dataclass
class Region:
    """A dynamic region of a role's program: its ``where`` key and kind, the site of its first
    event, and its body of event indices and nested regions in trace order."""

    key: int
    kind: str
    site: str
    body: list


def program(role: RoleEvents, keep=None) -> list:
    """The role's events (``keep``: only these indices, ascending) as a program: event indices
    and nested ``Region``s in trace order."""
    root: list = []
    stack: list = [(None, root)]
    for i in range(len(role.events)) if keep is None else keep:
        ev = role.events[i]
        keys = [k for k, _ in ev.where]
        depth = 0
        while depth < len(stack) - 1 and depth < len(keys) and stack[depth + 1][0] == keys[depth]:
            depth += 1
        del stack[depth + 1 :]
        for key, kind in ev.where[depth:]:
            node = Region(key, kind, ev.site, [])
            stack[-1][1].append(node)
            stack.append((key, node.body))
        stack[-1][1].append(i)
    return root


@dataclass
class _Scope:
    """End position of one dynamic region invocation, set after emitting its body."""

    stop: int = 0


def _unroll(role: RoleEvents, items: int) -> tuple[list[tuple[int, int]], list[_Scope]]:
    """Return ``(event index, item)`` pairs and their enclosing scopes.

    Dynamic loops repeat twice, the work loop ``items`` times, and branches once.
    Prologue events use item -1; epilogue events use item ``items``. A span's open
    (``once="first"``) and in-loop close (``once="last"``) appear only in their loop's first
    and last repetition.
    """
    out: list = []
    scopes: list[_Scope] = []

    def emit(children, item, scope, outer, first=True, last=True):
        for c in children:
            if len(out) > UNROLL_LIMIT:
                raise _TooLarge(f"role {role.name} unrolls past {UNROLL_LIMIT} events")
            if isinstance(c, int):
                once = role.events[c].data.get("once")
                if once is None or (first if once == "first" else last):
                    out.append((c, item))
                    # Span.begin(i) (once="first") requires a counted loop (n >= 1) directly
                    # inside the span's opening region, so its wait runs whenever outer does.
                    scopes.append(outer if once == "first" else scope)
            else:
                nested = _Scope()
                repetitions = items if c.key == role.item_key else 2 if c.kind == "loop" else 1
                for r in range(repetitions):
                    emit(c.body, r if c.key == role.item_key else item, nested, scope, r == 0, r == repetitions - 1)
                nested.stop = len(out)

    item, root = -1, _Scope()
    for c in program(role):
        emit([c], item, root, root)
        if not isinstance(c, int) and c.key == role.item_key:
            item = items
    root.stop = len(out)
    return out, scopes


class _Shift:
    """Whether an epoch edge between two roles' traced channel ops keeps its ordinal pairing.

    Edges match closes to waits in the order stages were taken, not necessarily closed.
    A region that holds an earlier op of a role without enclosing a later one (a branch, or a loop
    of any trip count) may run a different number of exchanges in each role and so shift that
    later op's runtime epoch: a skipped optional acquire leaves a later one the initial credit.
    So may an op's own branch when a loop repeats it, since the trace unrolls both trips through
    one region. An edge with a shifted end is trusted only when both roles reach the channel
    through the same region shapes and every shifting region is a loop: matching loops are taken
    to run the same trips, the assumption liveness makes, and loop bounds are never read. A
    branch never keeps a shifted edge, since complementary predicates mirror its structure but
    not its runs. Nor does a close in a branch or loop that a later close lies outside, unless
    the edge is mirrored and the region a loop: when the region is skipped, the later close takes
    its epoch (``_trailing``). Other shifted edges are guesses, which leave the pair unverified."""

    def __init__(self, graph, label: str, src, closes: dict, dst, opens: dict, span):
        self.graph, self.src, self.dst = graph, src, dst
        self.why = f"{label}: an earlier branch or unmatched loop may change which epoch this exchange is"
        flat_c = [p for i in span for p in closes.get(i, [])]
        flat_o = [p for i in span for p in opens.get(i, [])]
        self.shape_c, self.shape_o = self._shape(src, flat_c), self._shape(dst, flat_o)
        self.trailing = self._trailing(src, flat_c)
        self.mirrored = self.shape_c == self.shape_o
        self.ordinal_c = {p: k for k, p in enumerate(flat_c)}
        self.ordinal_o = {p: k for k, p in enumerate(flat_o)}

    def _shape(self, role, positions) -> list[tuple[tuple[str, ...], tuple[str, ...]]]:
        """Per position: the kinds of its enclosing regions, and the kinds of the regions that
        may shift it: one that holds an earlier position without enclosing it, and each of its
        own non-loop regions nested in a loop."""
        out, earlier = [], set()
        for p in positions:
            where = role.events[self.graph.seq[id(role)][p][0]].where
            kinds = tuple(kind for _, kind in where)
            repeated = [kind for d, kind in enumerate(kinds) if kind != "loop" and "loop" in kinds[:d]]
            outside = [kind for _, kind in earlier - set(where)]
            out.append((kinds, tuple(sorted(outside + repeated))))
            earlier.update(where)
        return out

    def _trailing(self, role, closes: list[int]) -> dict[int, tuple[str, ...]]:
        """Per close position: the kinds of its regions that some later close of the same key
        lies outside. Skipping such a region hands this close's epoch to that later close, so the
        open paired with this close may follow only the later one; an edge from this close would
        let a path through the region order accesses in runs that skip it."""
        out, enclosing = {}, None  # regions enclosing every later close
        for p in reversed(closes):
            where = role.events[self.graph.seq[id(role)][p][0]].where
            out[p] = tuple(region[1] for region in where if enclosing is not None and region not in enclosing)
            enclosing = set(where) if enclosing is None else enclosing & set(where)
        return out

    def link(self, close: int, open_: int):
        shifts = self.shape_c[self.ordinal_c[close]][1] + self.shape_o[self.ordinal_o[open_]][1]
        shifts += self.trailing[close]
        if not shifts or (self.mirrored and all(kind == "loop" for kind in shifts)):
            self.graph._edge(self.src, close, self.dst, open_)
        else:
            self.graph.guess_edges.setdefault((id(self.src), close), []).append((self.dst, open_, self.why))

    def link_after_last(self, closes: list[int], open_: int):
        """With unequal traced counts, link one work item's ``closes`` to ``open_``, which follows the
        item's last close that runs. When the last traced close always runs, that is every close
        whose epoch no skipped region hands to a later close."""
        if self.graph._always_runs(self.src, closes[-1]):
            for close in closes:
                if not self.trailing[close]:
                    self.graph._edge(self.src, close, self.dst, open_)


class _Graph:
    def __init__(self, roles: list[RoleEvents], items: int, raw_epochs: dict[str, str]):
        self.roles = roles
        self.seq = {}
        self.scopes = {}
        self.pos = {}  # (role id, event index) -> positions
        for r in roles:
            self.seq[id(r)], self.scopes[id(r)] = _unroll(r, items)
            for p, (e, _) in enumerate(self.seq[id(r)]):
                self.pos.setdefault((id(r), e), []).append(p)
        self.edges: dict = {}  # (role id, pos) -> [(destination role, pos, guess reason or None)]
        # signal=False leaves signaling to raw code. Pairs ordered only by these edges
        # are unverified, not potential hazards.
        self.raw_edges: dict = {}
        # Unmatched epochs: try each close against opens in this item and the next, then
        # prune contradictions with established order. Pairs needing these edges have unknown
        # correspondence and remain unverified.
        self.guess_edges: dict = {}  # (role id, pos) -> [(role, pos, reason)]
        self.steps = 0  # search work, bounded by SEARCH_LIMIT
        self.cache: dict = {}  # (access, position, other agent) -> (reachable, failures, any)
        self.copies: dict[tuple[int, int], Stage] = {}  # TMA stages by either end of their issue window
        self.cp_async: list[tuple[int, int]] = []
        self._link(items, raw_epochs)
        self._prune_guesses()
        # CpAsync publishes only its own copies, never an annotated access or an earlier wait.
        # Its waits still follow its commits, so keep those edges until after pruning.
        for key in self.cp_async:
            self.edges.pop(key, None)
            self.guess_edges.pop(key, None)

    def _stages(self, role: RoleEvents) -> Iterator[Stage]:
        """Project each handle's trace positions onto its successive unrolled invocations.

        Each take has one open and close, including spans (once on the first/last trip).
        Only straight-line previews can move a wait ahead of its open.
        """
        for stage in role.stages.values():
            positions = [self.pos[id(role), i] for i in (stage.take, stage.open, stage.wait, stage.close)]
            for invocation in zip(*positions, strict=True):
                yield Stage(*invocation)

    def _index_stages(self) -> tuple[dict, dict, dict]:
        """Group waits and signals by (channel, slot, producer) and work item, in take order."""
        opens, closes, chans = {}, {}, {}
        for role in self.roles:
            rid = id(role)
            opens[rid], closes[rid] = {}, {}
            for stage in sorted(self._stages(role)):
                e, item = self.seq[rid][stage.close]
                d = role.events[e].data
                rec = d["handle"]
                ch = rec.chan
                chans[ch.name] = ch
                key = role.events[e].end
                # A one-way channel has only FULL edges, never release -> acquire.
                if ch.empty or not rec.producer:
                    _, opened_item = self.seq[rid][stage.open]
                    opens[rid].setdefault(key, {}).setdefault(opened_item, []).append(stage.wait)
                if d["retire"] or not (ch.empty or rec.producer):
                    continue
                closes[rid].setdefault(key, {}).setdefault(item, []).append(stage.close)
                if rec.producer and mech_name(ch.producer) == "Tma":
                    self.copies[rid, stage.wait] = self.copies[rid, stage.close] = stage
                elif rec.producer and d["signal"] and mech_name(ch.producer) == "CpAsync":
                    self.cp_async.append((rid, stage.close))
        return opens, closes, chans

    def _link(self, items: int, raw_epochs: dict[str, str]):
        opens, closes, chans = self._index_stages()
        span = range(-1, items + 1)
        for src in self.roles:
            for (name, slot, producer), by_item in closes[id(src)].items():
                chan = chans[name]
                for dst in self.roles:
                    if dst is src:
                        continue
                    waits = opens[id(dst)].get((name, slot, not producer))
                    if not waits:
                        continue
                    label = name if slot is None else f"{name}[{slot}]"
                    if name in raw_epochs:
                        why = raw_epochs[name]
                        if not producer and not chan.named and name not in dst.raw_state_channels:
                            # The untouched producer starts with an empty ring. A consumer
                            # release can order a refill, never its initial acquire of a stage.
                            waits = self._refills(chan, dst, waits)
                    elif chan.exclusive:
                        why = f"{label}: exclusive ring, epoch owners follow runtime skips"
                    elif chan.rotates and (
                        src.epoch_walk(chan, producer)[1] > 1 or dst.epoch_walk(chan, not producer)[1] > 1
                    ):
                        why = f"{label}: round-robin ring, epochs alternate between instances"
                    else:
                        why = None
                    if why is not None:
                        for item in span:
                            self._guess(src, by_item.get(item, []), dst, waits, item, why)
                    elif producer:  # publication: commit k -> wait k of the same item
                        shift = _Shift(self, label, src, by_item, dst, waits, span)
                        for item in span:
                            cs, ws = by_item.get(item, []), waits.get(item, [])
                            if len(cs) == len(ws):
                                for c, w in zip(cs, ws):
                                    shift.link(c, w)
                            elif cs:
                                # Each item's commits and waits are taken to balance at run time, so its
                                # last wait pairs with its last commit that runs. Only when the last
                                # traced commit always runs is that wait known to follow every traced
                                # commit. Other pairings need guesses.
                                why = _mismatch(label, src, by_item, "commits", dst, waits, "waits")
                                self._guess(src, cs, dst, waits, item, why)
                                if ws and cs == sorted(cs) and ws == sorted(ws):  # else the last taken is not the last
                                    shift.link_after_last(cs, ws[-1])
                    else:
                        self._reuse(src, by_item, dst, waits, chan, label, span)

    def _refills(self, chan, producer, acquires):
        stride = producer.epoch_walk(chan, True)[1]
        credits = 1 if chan.fixed else chan.n // stride  # Slots are grouped by literal slot
        refills = {}
        for item, positions in acquires.items():
            refills[item] = []
            for p in positions:
                event = producer.events[self.seq[id(producer)][p][0]]
                # A conditional executes at most once. A loop (or an unmodeled region)
                # may have run enough times to use the initial credits already.
                if any(kind != "if" or key == producer.item_key for key, kind in event.where):
                    credits = 0
                if credits:
                    credits -= 1
                else:
                    refills[item].append(p)
        return refills

    def _reuse(self, src, releases, dst, acquires, chan, label, span):
        """Link release of epoch e to acquire of e + stages (one stage per Slots slot)."""
        equal = all(len(releases.get(i, [])) == len(acquires.get(i, [])) for i in span)
        flat_r = [p for i in span for p in releases.get(i, [])]
        flat_a = [p for i in span for p in acquires.get(i, [])]
        shift = _Shift(self, label, src, releases, dst, acquires, span)
        if equal:
            # A ring is exact only when no channel op sits in an inner loop.
            if not chan.fixed and any(
                len(releases.get(i, [])) != len({self.seq[id(src)][p][0] for p in releases.get(i, [])}) for i in span
            ):
                return
            distance = 1 if chan.fixed else chan.n
            for release, acquire in zip(flat_r, flat_a[distance:]):
                shift.link(release, acquire)
            return
        # Prologues and peeled iterations leave correspondence unknown. For Slots, the next
        # item's first acquire waits for this item's last release that runs (each item's
        # exchanges balance, as for publication), so it follows every release only when the last
        # traced one always runs; other pairings need guesses.
        why = _mismatch(label, src, releases, "releases", dst, acquires, "acquires")
        for i in span:
            rs, nxt = releases.get(i, []), acquires.get(i + 1, [])
            self._guess(src, rs, dst, acquires, i, why)
            if chan.fixed and rs and nxt:
                shift.link_after_last(rs, nxt[0])

    def _always_runs(self, role, p: int) -> bool:
        """Whether position ``p`` runs in every run of its work item: no branch or loop encloses it
        inside the item (in the whole role for prologue and epilogue positions)."""
        where = role.events[self.seq[id(role)][p][0]].where
        keys = [key for key, _ in where]
        return len(where) == (keys.index(role.item_key) + 1 if role.item_key in keys else 0)

    def _edge(self, src, p, dst, q):
        close = src.events[self.seq[id(src)][p][0]]
        edges = self.edges if close.data["signal"] else self.raw_edges
        edges.setdefault((id(src), p), []).append((dst, q, None))

    def _guess(self, src, closes, dst, opens, item, why):
        """Every close of ``item`` may precede any matching open of that item or the next."""
        targets = opens.get(item, []) + opens.get(item + 1, [])
        for p in closes:
            self.guess_edges.setdefault((id(src), p), []).extend((dst, q, why) for q in targets)

    def _prune_guesses(self):
        """Drop guesses that contradict established or raw ordering.

        An open that precedes a close cannot be that close's matching wait.
        """
        after: dict = {}  # (role id, pos) -> what the established order puts after it
        for key, guesses in list(self.guess_edges.items()):
            kept = []
            # A TMA stage can fill as soon as the producer's EMPTY wait finishes.
            filled = (key[0], self.copies[key].wait) if key in self.copies else key
            for dst, q, why in guesses:
                if (id(dst), q) not in after:
                    after[id(dst), q] = self._forward(id(dst), q)
                if filled not in after[id(dst), q]:
                    kept.append((dst, q, why))
            if kept:
                self.guess_edges[key] = kept
            else:
                del self.guess_edges[key]

    def _walk(
        self, source: int, pos: int, *, raw: bool, check: Callable[[int], bool] | None = None, guess: bool = False
    ) -> Iterator[tuple[tuple[int, int], bool, tuple[str, ...]]]:
        """Yield reachable positions, whether a signal was crossed, and any guess reasons.

        After a transfer, the matching wait orders later events only in its enclosing region:
        outside it the wait could have been skipped. This applies to intermediate relays as
        well as to the final access. ``stop`` is that region's end, or None before the first
        hop.
        """
        start = (source, pos, None)
        seen, todo = {start}, deque([(start, ())])
        while todo:
            self.steps += 1
            if self.steps > SEARCH_LIMIT:
                raise _TooLarge(f"the ordering search passed {SEARCH_LIMIT} steps")
            (rid, p, stop), reasons = todo.popleft()
            yield (rid, p), stop is not None, reasons
            nxt = []
            if p + 1 < (len(self.seq[rid]) if stop is None else stop):
                nxt.append(((rid, p + 1, stop), reasons))
            key = rid, p
            # First hop: check completion at close. A TMA relay carries every wait up to
            # and including its EMPTY wait, but only possibly a later one before close.
            relay = stop is not None or (check is None and not guess)
            copy = self.copies.get(key) if relay else None
            if copy is not None:
                key = rid, copy.close
            late = copy is not None and p == copy.close
            edges = self.edges.get(key, [])
            if raw:
                edges = edges + self.raw_edges.get(key, [])
            if guess:
                edges = edges + self.guess_edges.get(key, [])
            elif late:
                edges = []
            if edges and (stop is not None or check is None or check(p)):
                if late and LATE_COPY not in reasons:
                    reasons = (*reasons, LATE_COPY)
                for dst, q, why in edges:
                    drid = id(dst)
                    if guess and drid == source and q <= pos:
                        continue  # a guessed path cannot return to or before its start
                    used = (*reasons, why) if why is not None and why not in reasons else reasons
                    nxt.append(((drid, q, self.scopes[drid][q].stop), used))
            for state, used in nxt:
                if state not in seen:
                    seen.add(state)
                    todo.append((state, used))

    def _forward(self, rid, p) -> set:
        """Return instances ``(role id, position)`` reachable by established or raw ordering."""
        return {target for target, _, _ in self._walk(rid, p, raw=True)}

    def reachable(self, a: Access, pos_a: int, check, raw: bool = False) -> set:
        """Instances reachable after a first signal at which ``check(pos_e)`` holds."""
        return {target for target, left, _ in self._walk(id(a.role), pos_a, raw=raw, check=check) if left}

    def guessed(self, a: Access, pos_a: int):
        """Return a lookup of the guess reasons for a path, ignoring completion."""
        found = {}
        for target, left, reasons in self._walk(id(a.role), pos_a, raw=True, guess=True):
            if left:
                found.setdefault(target, reasons)
        return found.get


def _mismatch(label, src, src_ops, src_what, dst, dst_ops, dst_what) -> str:
    """Describe unmatched channel epochs using the roles' per-item counts."""

    def counts(ops):
        return "/".join(str(len(ops.get(i, []))) for i in sorted(src_ops.keys() | dst_ops.keys()))

    return (
        f"{label}: {src.name} {src_what} {counts(src_ops)} vs {dst.name} {dst_what} "
        f"{counts(dst_ops)} per traced work item"
    )


def _prefer(first: Finding | None, found: Finding) -> Finding:
    """Keep the first unverified finding unless only it has unknown epoch correspondence."""
    if first is None or (first.rule == EPOCHS and found.rule != EPOCHS):
        return found
    return first


def _cross_channel(graph: _Graph, a: Access, b: Access) -> Finding | None:
    """Check that every unrolled instance pair is ordered in either direction.

    Any potential hazard takes precedence over an earlier unverified finding.
    """
    first = None
    for pa in graph.pos.get((id(a.role), a.index), []):
        for pb in graph.pos.get((id(b.role), b.index), []):
            found = None
            for x, px, y, py in ((a, pa, b, pb), (b, pb, a, pa)):
                ordered, failures = _graph_order(graph, x, px, y, py)
                if ordered:
                    break
                # A direction only a raw signal might order makes the pair unverified at worst;
                # an unknown epoch correspondence yields to any other failure.
                if failures and (
                    found is None
                    or (RAW_ONLY in failures[0].text and found.rule != EPOCHS)
                    or (found.rule == EPOCHS and failures[0].rule != EPOCHS)
                ):
                    found = failures[0]
            else:
                items = (graph.seq[id(a.role)][pa][1], graph.seq[id(b.role)][pb][1])
                found = found or Finding(
                    HAZARD,
                    f"{a.describe()} (work item {items[0]}) and {b.describe()} (work item "
                    f"{items[1]}): no channel path orders them",
                    "channel",
                )
                if found.severity == HAZARD:
                    return found
                first = _prefer(first, found)
    return first


def _reach(graph: _Graph, x: Access, px: int, other: Access) -> tuple:
    """Cache reachability from instance ``px`` of ``x`` for a conflicting access ``other``
    (the completion rules read its agent and modes).

    Returns ordered targets, completion failures, targets reachable without completion,
    targets reachable with raw signals, and a function for any further epoch guesses
    (``_Graph.guessed``).
    """
    key = (id(x), px, other.agent, other.read, other.write)
    if key not in graph.cache:
        seq = [e for e, _ in graph.seq[id(x.role)]]
        failures: list = []
        verdicts: dict = {}

        def check(pos_e):
            if pos_e not in verdicts:
                verdicts[pos_e] = _completion(x, seq, px, pos_e, other)
                if verdicts[pos_e] is not None:
                    failures.append(verdicts[pos_e])
            return verdicts[pos_e] is None

        def raw_or_check(pos_e):
            return not x.role.events[seq[pos_e]].data["signal"] or check(pos_e)

        ordered = graph.reachable(x, px, check)
        anyway = graph.reachable(x, px, lambda pos_e: True) if failures else ordered
        raw = graph.reachable(x, px, raw_or_check, raw=True) if graph.raw_edges else ordered
        search: list = []  # the guess search, run on the first target not reached otherwise

        def guessed(target):
            if not search:
                search.append(graph.guessed(x, px) if graph.guess_edges or graph.copies else lambda t: None)
            return search[0](target)

        graph.cache[key] = (ordered, failures, anyway, raw, guessed)
    return graph.cache[key]


def _graph_order(graph: _Graph, x: Access, px: int, y: Access, py: int) -> tuple[bool, list]:
    """Check whether instance ``px`` of ``x`` orders instance ``py`` of ``y``.

    Also return completion failures, a possible raw signal or required epoch guesses.
    """
    ordered, failures, anyway, raw, guessed = _reach(graph, x, px, y)
    target = (id(y.role), py)
    if target in ordered:
        return True, []
    if target in raw:
        return False, [
            Finding(
                UNVERIFIED,
                f"{x.describe()} before {y.describe()}: {RAW_ONLY}",
                "channel",
            )
        ]
    if target in anyway:
        return False, failures
    reasons = guessed(target)
    if reasons is None:
        return False, []
    if not reasons:  # a raw edge plus a failed completion: no guess involved
        return False, failures or [Finding(UNVERIFIED, f"{x.describe()} before {y.describe()}: {RAW_ONLY}", "channel")]
    return False, [
        Finding(
            UNVERIFIED,
            f"{x.describe()} before {y.describe()}: ordered only through channel epochs the "
            f"trace does not match ({'; '.join(reasons)}): unknown epoch correspondence "
            "(prologues, peeled iterations, raw state, exclusive-ring skips or round-robin turns "
            "can change the epochs), not an established missing edge",
            EPOCHS,
        )
    ]


def _same_role(graph: _Graph, a: Access, b: Access, warp_pairs) -> Finding | None:
    """Check all same-role instance pairs, including loop-carried pairs.

    Pipelined same-thread operations use program order; different warps need a recorded
    role barrier. Otherwise, the earlier access must complete before a round trip through
    another role. Any potential hazard takes precedence over an unverified finding.
    """
    seq = graph.seq[id(a.role)]
    first = None
    for pa in graph.pos.get((id(a.role), a.index), []):
        for pb in graph.pos.get((id(b.role), b.index), []):
            x, px, y, py = (a, pa, b, pb) if pa < pb else (b, pb, a, pa)
            between = [a.role.events[e] for e, _ in seq[px + 1 : py]]
            found = _same_period(x, y, warp_pairs, between)
            if found is None:
                continue
            ordered, failures = _graph_order(graph, x, px, y, py)
            if not ordered:
                soft = failures and (RAW_ONLY in failures[0].text or failures[0].rule == EPOCHS)
                found = failures[0] if failures and (found.severity != HAZARD or soft) else found
                if found.severity == HAZARD:
                    return found
                first = _prefer(first, found)
    return first


def _stage_alignment(kernel, x: str, y: str) -> Finding | str | None:
    smem = kernel._ws_results.smem
    rx, ry = smem[x], smem[y]
    # A ring handoff orders the same stage across epochs. Fixed slots instead name
    # their literal stage: _conflicts and _order check the actual slot pairs, including
    # cross-slot overlaps. An unused slot need not be disjoint from a live one.
    if rx.stages == ry.stages == 1:
        return None
    for chan in set(rx.channels) & set(ry.channels):
        if rx.stage_span(0) is None or ry.stage_span(0) is None:
            return f"channel {chan}: stage spans of {x} and {y} are not static and disjoint"
        if kernel._ws_chans[chan].fixed:
            continue
        for s in range(rx.stages):
            for t in range(ry.stages):
                if s != t and _overlap(range(*rx.stage_span(s)), range(*ry.stage_span(t))):
                    return Finding(
                        HAZARD,
                        f"channel {chan}: stage {s} of {x} overlaps stage {t} of {y}",
                        "stages",
                    )
    return None


def unbound_buffers(roles: list[RoleEvents]) -> list[UnboundBuffer]:
    """Each ``self.buffer()`` call in a role body, outside ``unchecked("raw-buffer")``, that takes
    a buffer that may overlap buffers (itself included) bound to channels the role does not
    bind (a raw role may leave out a channel with an external side, which it may drive). Those
    channels' handoffs neither wait for nor count the role; whatever orders its accesses with
    theirs, if anything, is code the trace does not model, and a lookup need not access the
    buffer at all. So each call is an inspection
    finding, never a hazard. Prologue calls and tensors passed through the context are not
    seen; see docs/warpdrive/guarantees.md#unbound-buffers."""
    uses: dict[tuple, list[str]] = {}
    for role in roles:
        for ev in role.events:
            if ev.kind == "unbound_buffer" and not ev.opted_out:
                uses.setdefault((ev.data["buffer"], ev.data["channels"], ev.site), []).append(role.name)
    return [
        UnboundBuffer(
            buffer,
            f"self.buffer({buffer!r}) @ {site} by {', '.join(dict.fromkeys(names))}, not bound to "
            f"{', '.join(channels)}: {'their' if len(channels) > 1 else 'its'} handoffs neither wait for nor "
            "count the role, so any ordering of its accesses with theirs is unchecked",
        )
        for (buffer, channels, site), names in uses.items()
    ]


def _handed_over(view: AccessView, a: Access, b: Access, warp_pairs) -> bool:
    """Whether one two-way handoff keeps both accesses apart, once their fences run (``fences``).

    Two roles must hold opposite ends: a channel does not order its consumers (or producers) with
    each other. One role's different handles on a channel are different epochs, but nothing is handed
    over inside one handle. The channel's signals must be managed and able to complete the accesses."""
    for h in _handoff_handles(a):
        other = _handle_on(b, h.chan, h.slot)
        if other is None or not _round_trip(h, other) or h.chan.name in view.raw_epochs:
            continue
        if h is other or (a.role is not b.role and h.producer == other.producer):
            continue
        failed = _handoff(a, b, h, other, warp_pairs)
        if all(f.severity != HAZARD and f.rule != "channel" for f in failed):
            return True
    return False


def _refills(a: Access, b: Access) -> bool:
    """Whether two roles access the ends of one managed one-way channel."""
    return a.role is not b.role and any(
        not h.chan.empty and not h.chan.external and h.chan is o.chan and h.producer != o.producer
        for h in a.owning_handles
        for o in b.owning_handles
    )


def _reuse_pairs(view: AccessView, accesses: list[Access]) -> Iterator[tuple[Access, Access, list[tuple]]]:
    """Same-name conflicts not already ordered by issue or a single two-way handoff.

    SMEM stage views belong to a specific channel. Different bindings are declared overlaps;
    only one-way refills need this extra check. TMEM has no such binding.
    """
    groups = defaultdict(list)
    for access in accesses:  # unchecked("fence") must not suppress alias checks
        groups[access.storage].append(access)
    for (kind, _), group in groups.items():
        for a, b in combinations(group, 2):
            if not (a.write or b.write):
                continue
            warps = _conflicts(a, b)
            if not warps:
                continue
            if _refills(a, b):
                yield a, b, warps
            elif kind == "tmem":
                # Issue order must suffice in both directions (including the loop backedge).
                if a.role is b.role and a.agent == b.agent == "threads" and all(x == y for x, y in warps):
                    continue
                if not _handed_over(view, a, b, warps):
                    yield a, b, warps


def _other_sync(a: Access, b: Access) -> bool:
    """Whether synchronization outside the graph may order the pair: an external side's signals, a
    shared or native barrier, or a turn, tail or rendezvous before an access."""
    for x in (a, b):
        if any(h.chan.external for h in x.owning_handles):
            return True
        for i, ev in enumerate(x.role.events):
            if ev.shared_barrier(x.role) or ev.kind == "barrier_native":
                return True
            if i < x.index and ev.kind == "op" and ev.data["op"] in ("tail", "rendezvous", "turn"):
                return True
    return False


def _reuse_gap(view: AccessView, a: Access, b: Access) -> str | None:
    """Why the model cannot compare a reuse pair at all, if it cannot."""
    for x in (a, b):
        if x.role.raw:
            return f"raw role {x.role.name}: its synchronization is not visible"
        for h in x.owning_handles:
            if h.chan.owned_epochs and not h.chan.empty:
                return f"one-way channel {h.chan.name}: roles take turns, so its epochs are not matched"
    if view.dynamic_one_way:
        # Without a return edge nothing keeps a loop's trips in step, and liveness checks phase
        # laps only in straight-line protocols, so even a modeled path is not evidence.
        return (
            "reuse under one-way channels with runtime loops or branches is not compared: the trace does not "
            "establish which fill each access belongs to"
        )
    return None


def check(view: AccessView) -> AliasReport:
    """Run the diagnostic over the roles traced in one compile."""
    kernel, roles = view.kernel, view.roles
    results = {}
    unbound = unbound_buffers(roles)
    pairs = view.declared_pairs
    raw_epochs = view.raw_epochs
    streams = getattr(kernel, "_ws_streams", {})
    items = 2 if any(st.schedule.persistent for st in streams.values()) else 1

    @cache
    def get_graph() -> _Graph | str:
        try:
            return _Graph([r for r in roles if not r.raw], items, raw_epochs)
        except _TooLarge as exc:
            return f"{exc}; not modeled"

    accesses = view.all_accesses()
    for a, b, warp_pairs in _reuse_pairs(view, accesses):
        kind, name = a.storage
        key = kind, (name, name)
        if key not in results:
            res = results[key] = AliasResult(key[1], kind)
            if kind == "smem" and key not in pairs:
                res.record(_stage_alignment(kernel, name, name))
        res = results[key]
        if kernel.cluster.size > 1 and not _refills(a, b):
            continue  # Only straight-line one-way refills are checked in clusters, below.
        if gap := _reuse_gap(view, a, b):
            if gap not in res.unverified:
                res.unverified.append(gap)
            continue
        if kind == "smem":
            ch = a.handle.chan
            if ch.name in raw_epochs:
                res.record(raw_epochs[ch.name])
                continue
            if not ch.fixed and a.handle.order % ch.n != b.handle.order % ch.n:
                continue  # Disjoint stages, or _stage_alignment reported the uncertainty.
        res.pairs += 1
        found = _order(a, b, warp_pairs, get_graph, raw_epochs)
        if isinstance(found, Finding) and (view.dynamic or (_other_sync(a, b) and not _refills(a, b))):
            # The graph drops edges it cannot match across loops, and a wait inside one orders nothing after it.
            found = f"{found.text}; {OUTSIDE_PATHS}"
        res.record(found)
    if kernel.cluster.size > 1:
        # Keep one-way hazards, but never certify a path that may cross CTAs.
        for kind, names in pairs:
            results.setdefault((kind, names), AliasResult(names, kind))
        for res in results.values():
            res.unverified.append(f"Paths between CTAs in {type(kernel.cluster).__name__} kernels are not modeled")
        return AliasReport(list(results.values()), unbound)
    for kind, (x, y) in pairs:
        res = results.setdefault((kind, (x, y)), AliasResult((x, y), kind))
        # The overlap's sides: two names, or one buffer through each channel binding it.
        if x == y:
            sides = [(x, c) for c in dict.fromkeys(kernel._ws_results.smem[x].channels)]
        else:
            sides = [(x, None), (y, None)]
        mine = {
            (n, chan): [a for a in accesses if a.storage == (kind, n) and (chan is None or a.handle.chan.name == chan)]
            for n, chan in sides
        }
        for (n, chan), annotated in mine.items():
            label = n if chan is None else f"{n} through {chan}"
            if not annotated:
                res.unverified.append(f"no annotated access to {label}")
            for role in roles:
                raw = [
                    e
                    for e in role.events
                    if e.kind == "raw" and e.data["storage"] == (kind, n) and chan in (None, e.data.get("chan"))
                ]
                own = [a for a in annotated if a.role is role]
                if unannotated := [e for e in raw if not _annotated_by(e, own)]:
                    res.unverified.append(
                        f"{role.name} acquires {label} without annotating its accesses @ {unannotated[0].site}"
                    )
        for a in chain.from_iterable(mine.values()):
            if a.role.raw:
                res.unverified.append(f"raw role {a.role.name}: its synchronization is not visible")
        if kind == "smem":
            res.record(_stage_alignment(kernel, x, y))
        for a, b in _access_pairs(mine):
            if not (a.write or b.write) or a.role.raw or b.role.raw:
                continue
            warp_pairs = _conflicts(a, b)
            if not warp_pairs:
                continue
            res.pairs += 1
            found = _order(a, b, warp_pairs, get_graph, raw_epochs)
            if x == y and isinstance(found, Finding):
                # The graph orders accesses only through channels: barriers, branches or
                # sub-stage footprints may still separate two channels binding one buffer.
                found = f"{found.text}; {OUTSIDE_PATHS}"
            res.record(found)
    return AliasReport(list(results.values()), unbound)


def _annotated_by(raw: Event, accesses: list[Access]) -> bool:
    """Whether the role's annotated ``accesses`` cover raw use ``raw``: a raw stage use is
    covered only by an annotation through the same handle, never by one through another epoch's
    handle or elsewhere in the role. A raw TMEM view has no handle, so any annotation of the region
    by the role covers it."""
    if raw.data["storage"][0] == "tmem":
        return bool(accesses)
    return any(a.handle is raw.data["handle"] for a in accesses)


def _access_pairs(mine: dict[tuple, list[Access]]):
    """Access pairs across the overlap's sides. A buffer overlapping itself (bound by several
    channels) pairs only accesses through different channels; its own channel orders the rest."""
    return ((a, b) for group, other in combinations(mine.values(), 2) for a in group for b in other)


def _order(a: Access, b: Access, warp_pairs, get_graph, raw_epochs: dict[str, str]) -> Finding | str | None:
    """Return a missing edge, an unverified reason (str), or None for ordered accesses.

    One ordering channel shared by both accesses is enough.
    """
    found = []  # each shared handoff's most severe failure
    # The first finding of a shared handoff that only unverified completions stopped: one such
    # handoff orders every epoch on its own, whatever the other shared channels do.
    unverified = None
    ring_stage = a.storage[0] == "smem" and (a.slot is None or b.slot is None)
    # A handle around a loop hides loop-carried pairs on static storage, so same-role
    # accesses need the unrolled graph. Ring stages still use their own handles: each handle
    # covers one epoch.
    for ha in _handoff_handles(a) if a.role is not b.role or ring_stage else ():
        if (hb := _handle_on(b, ha.chan, ha.slot)) is not None:
            if not _round_trip(ha, hb):
                ring_stage = False
                continue
            failed = _handoff(a, b, ha, hb, warp_pairs)
            if not failed:
                why = raw_epochs.get(ha.chan.name)
                if why is None:
                    return None
                if ring_stage:  # SMEM stages use only their own handles
                    return f"{a.describe()} and {b.describe()}: {why}; unknown epoch correspondence"
                continue  # another channel may still order these accesses
            found.append(next((f for f in failed if f.severity == HAZARD), failed[0]))
            if unverified is None and all(f.severity != HAZARD and f.rule != "channel" for f in failed):
                unverified = failed[0]
    if found and ring_stage:
        return next((f for f in found if f.severity == HAZARD), found[0])
    if ring_stage:
        return f"{a.describe()} and {b.describe()}: ring-stage accesses on different channels"
    # A different channel, later signal or round trip may order these instances even when
    # their shared channel does not.
    graph = get_graph()
    if isinstance(graph, str):
        return graph
    try:
        path = _same_role(graph, a, b, warp_pairs) if a.role is b.role else _cross_channel(graph, a, b)
    except _TooLarge as exc:
        return f"{a.describe()} and {b.describe()}: {exc}; not modeled"
    if path is not None and path.rule == EPOCHS:
        return path.text  # a modeling gap, like an unmodeled cluster: not a finding
    # A shared handoff orders every epoch once each access completes: if only unverified
    # completions stopped it, a path the graph misses is not a hazard.
    if path is not None and path.severity == HAZARD and unverified is not None:
        return unverified
    return path


def report(rep: AliasReport, mode: str, kernel_name: str):
    """Warn about findings, or raise on potential hazards in strict mode. Unbound buffer uses
    are only listed in ``describe()``."""
    if mode == "strict" and rep.hazards:
        raise ProtocolError(f"warpdrive alias diagnostic (strict):\n{rep.describe()}")
    flagged = rep.flagged
    if flagged:
        names = ", ".join(f"{r.names[0]}~{r.names[1]}" for r in flagged)
        first = flagged[0].findings[0].describe()
        warnings.warn(
            f"warpdrive: alias diagnostic flagged {names} in {kernel_name} (no error raised; see describe()): {first}",
            stacklevel=3,
        )
