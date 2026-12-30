"""Fence rules for managed channel handoffs.

``RULES`` ties access pairs to fences and PTX requirements. A commit hands storage to
consumers; a release permits the producer to reuse it.

``derived_fences`` supplies two SMEM defaults: a release fence for thread consumers
before a TMA refill, and a commit fence for thread producers before an Umma read.
TMA fills imply SMEM even without ``buffer=``. External sides get no
default fence. Cross-CTA placement does not change these defaults.

``check`` checks explicit overrides against annotations recorded while channel handles
were open, including reuse of a ring's own stage. It examines a side's thread roles; an
Umma role's annotated generic SMEM or TMEM access anywhere in its trace that may overlap the
channel's stages is always ``unverified``, as is any role's TMEM access in a span's loop after
the span's last-trip ``commit(i)``/``release(i)``. It uses ``alias.Access`` footprints and
reports through ``alias_check``. Explicit values replace defaults; the check never changes
emitted fences.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Literal

from attn_gym.warpdrive import alias
from attn_gym.warpdrive.protocol import PTX, Event, ProtocolError, RoleEvents

FENCE_KINDS = ("tmem_store", "tmem_load", "smem_async")
SIDE_FENCES = {"producer": "commit_fence", "consumer": "release_fence"}


@dataclass(frozen=True)
class Access:
    agent: str  # "threads" (generic proxy, tcgen05.ld/st), "tma" or "umma" (async)
    write: bool


@dataclass(frozen=True)
class Rule:
    """Require ``kind`` between ``mine`` and ``theirs`` accesses to ``storage``.

    ``visible=False`` leaves an absent fence unverified because a manual wait may be
    invisible to the trace.
    """

    storage: str  # "smem" | "tmem"
    mine: tuple[Access, ...]
    theirs: tuple[Access, ...]
    kind: str
    reason: str
    citation: str
    visible: bool = True


_READ, _WRITE = Access("threads", False), Access("threads", True)
_ASYNC_PROXY = f"PTX ISA 9.5 9.7.10.28.2 Async Proxy ({PTX}#async-proxy)"
_TCGEN05_SYNC = f"PTX ISA 9.5 9.7.18.6.3 ({PTX}#tcgen05-memory-consistency-model-inter-thread-sync)"

RULES = (
    Rule(
        "smem",
        (_WRITE,),
        (Access("umma", False), Access("tma", False)),
        "smem_async",
        "generic SMEM stores need fence.proxy.async in the writing thread before MMA or TMA reads them",
        f"{_ASYNC_PROXY}; 9.7.18.6.5 ({PTX}#tcgen05-memory-consistency-model-smem-access)",
    ),
    Rule(
        "smem",
        (_READ, _WRITE),
        (Access("tma", True),),
        "smem_async",
        "generic SMEM accesses need fence.proxy.async in the accessing thread before "
        "TMA refills the stage; release/acquire alone does not order the proxies",
        f"{_ASYNC_PROXY}; Memory Consistency Model, proxies and the causality axiom",
    ),
    Rule(
        "tmem",
        (_WRITE,),
        (
            Access("threads", False),
            Access("threads", True),
            Access("umma", False),
            Access("umma", True),
        ),
        "tmem_store",
        "tcgen05.wait::st must complete stores before the handoff; manual waits are invisible to the trace",
        _TCGEN05_SYNC,
        visible=False,
    ),
    Rule(
        "tmem",
        (_READ,),
        (Access("threads", True), Access("umma", True)),
        "tmem_load",
        "tcgen05.wait::ld must complete loads before an overwrite; manual waits are invisible to the trace",
        _TCGEN05_SYNC,
        visible=False,
    ),
)


def default_access(mech, side: str) -> Access:
    """The mechanism's access to channel SMEM, not an MMA's TMEM accumulators."""
    # channels imports derived_fences, so mechanism types must be imported at call time.
    from attn_gym.warpdrive.channels import Tma, Umma

    if isinstance(mech, Tma):
        return Access("tma", True)
    if mech is Umma:
        return Access("umma", False)
    return _WRITE if side == "producer" else _READ


def matching_rules(storage: str, mine: Access, theirs: Access) -> list[Rule]:
    return [r for r in RULES if r.storage == storage and mine in r.mine and theirs in r.theirs]


def required(storage: str, mine, theirs) -> tuple[str, ...]:
    """Fences required before the handoff from ``mine`` to ``theirs``, in ``FENCE_KINDS`` order."""
    kinds = {r.kind for m in mine for t in theirs for r in matching_rules(storage, m, t)}
    return tuple(k for k in FENCE_KINDS if k in kinds)


def derived_fences(chan) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """``(commit_fence, release_fence)`` derived from ``chan``'s mechanisms and storage."""
    producer = [default_access(chan.producer, "producer")]
    if producer[0].agent != "tma" and not chan.buffers:
        return (), ()
    consumers = [default_access(m, "consumer") for m in chan.mechanisms("consumer")]
    commit = () if chan.external == "producer" else required("smem", producer, consumers)
    release = () if chan.external == "consumer" else required("smem", consumers, producer)
    return commit, release


# Trace-time check of explicit overrides

COVERED, UNVERIFIED, MISSING = "covered", "unverified", "missing fence"
FenceStatus = Literal["covered", "unverified", "missing fence"]


@dataclass
class FenceResult:
    channel: str
    key: str  # "commit_fence" | "release_fence"
    fences: tuple[str, ...]
    missing: list[str] = field(default_factory=list)
    unverified: list[str] = field(default_factory=list)
    # An Umma role's generic accesses, each unverified; kept apart from other reasons so an audit
    # of known unverified sides still sees a new one.
    umma_generic: list[str] = field(default_factory=list)

    @property
    def status(self) -> FenceStatus:
        return MISSING if self.missing else UNVERIFIED if self.unverified or self.umma_generic else COVERED

    def describe(self) -> str:
        head = f"  {self.channel} {self.key} {'+'.join(self.fences) or 'none'}  {self.status}"
        lines = [head, *(f"      missing {m}" for m in dict.fromkeys(self.missing))]
        lines += [f"      unverified: {r}" for r in dict.fromkeys(self.unverified + self.umma_generic)]
        return "\n".join(lines)


@dataclass
class FenceReport:
    results: list[FenceResult]

    def describe(self) -> str:
        if not self.results:
            return ""
        head = "Fence check (explicit fences against annotated accesses)"
        return "\n".join([head, *(r.describe() for r in self.results)])

    @property
    def flagged(self) -> list[FenceResult]:
        return [r for r in self.results if r.missing]


def _modes(access: alias.Access) -> list[Access]:
    return [Access(access.agent, w) for w, used in ((False, access.read), (True, access.write)) if used]


def event_fences(ev: Event) -> tuple[str, ...]:
    """A hand fence or the fences on a managed close, including a one-way local release."""
    if ev.kind == "fence":
        return (ev.data["kind"],)
    if ev.kind == "close" and ev.data["fenced"]:
        rec = ev.data["handle"]
        return rec.chan.fences("producer" if rec.producer else "consumer", rec.role)
    return ()


def _other_handoff(s: alias.Access, t: alias.Access | None, chan, kind: str) -> bool:
    if s.handle is not None or t is None:
        return False
    for h in s.open_handles:
        if h.chan is chan or not any(th.chan is h.chan and th.producer != h.producer for th in t.open_handles):
            continue
        if any(ev.data.get("handle") is h and kind in event_fences(ev) for ev in s.role.events[s.index + 1 :]):
            return True
    return False


def _counterparts(kernel, roles, s: alias.Access, rec, other: str, theirs, pairs, res: FenceResult):
    chan = rec.chan
    s_ctas = None
    if chan.local_only and kernel.cluster.size > 1:
        src_ri = next((ri for ri in kernel._ws_roles if ri.name == s.role.name), None)
        if src_ri is not None:
            s_ctas = set(kernel.cluster.ctas(src_ri.cta))
    matches = []
    for ri, slot in chan.bound(other):
        # An end bound to one slot never touches the others; on a CTA-local channel with
        # disjoint-CTA participants, roles that share no CTA never synchronize.
        if ri.raw or (slot is not None and slot != rec.slot):
            continue
        if s_ctas is not None and not (s_ctas & set(kernel.cluster.ctas(ri.cta))):
            continue
        default = default_access(chan.mechanism(other, ri.role), other)
        same_storage = [
            t
            for t in theirs
            if t.role.name == ri.name
            and (
                t.storage == s.storage
                or (s.storage[0], frozenset((s.storage[1], t.storage[1]))) in pairs
                and s.storage[0] == t.storage[0]
            )
        ]
        matches += [(m, t) for t in same_storage if alias._conflicts(s, t) for m in _modes(t)]
        implied = (
            s.storage[0] == "smem"
            and default.agent != "threads"
            and any(s.storage[1] == b.name for b in chan.buffers.values())
        )
        if implied:
            # The default TMA/UMMA access is to the peer's stages of this buffer, not all
            # stages when that peer takes turns. Joined peers still cover the whole ring.
            other_parts = alias.smem_stage_parts(
                kernel._ws_results.smem[s.storage[1]], roles[ri.name], chan, other == "producer"
            )
            if any(alias._overlap(a, b) for _, _, a in s.parts for _, _, b in other_parts):
                matches.append((default, None))
        elif not same_storage and not (s.storage[0] == "tmem" and (default.agent == "tma" or not ri.uses_tmem)):
            # A peer without a Tmem parameter cannot be the reader of unrelated TMEM
            # touched while the signalling role holds, for example, an output SMEM stage.
            res.unverified.append(f"{s.describe()}: no annotated {other} access by {ri.name}")
    return matches


def _check_handoff(s: alias.Access, rec, other: str, matches, res: FenceResult):
    fenced, uncertain = set(), set()
    close = s.role.close_after(rec, s.index)
    if close is None:
        res.unverified.append(f"{s.describe()}: {rec.chan.name} is never closed in this trace")
        return
    where = s.role.events[s.index].where
    for ev in s.role.events[s.index + 1 : close + 1]:
        # Nested regions and another span's last-only signal need not execute here.
        covered = ev.data.get("handle") is rec or (where[: len(ev.where)] == ev.where and ev.data.get("once") != "last")
        (fenced if covered else uncertain).update(event_fences(ev))
    ev = s.role.events[close]
    if ev.data["retire"]:
        return
    managed = ev.data["signal"]
    for m in _modes(s):
        for t, access in matches:
            for rule in matching_rules(s.storage[0], m, t):
                if rule.kind in fenced:
                    continue
                text = (
                    f"{rule.kind}: {s.describe()}, before {other} {t.agent} "
                    f"{'write' if t.write else 'read'}; handoff @ {ev.site}: {rule.reason}"
                )
                if rule.kind in uncertain:
                    text += "; fence may not run on this path"
                alternative = _other_handoff(s, access, rec.chan, rule.kind)
                if alternative:
                    text += "; another open channel may order this access"
                known = rule.visible and managed and rule.kind not in uncertain and not alternative
                (res.missing if known else res.unverified).append(text)


def _check_side(view: alias.AccessView, chan, side: str, pairs) -> FenceResult:
    kernel, roles = view.kernel, view.roles
    key = SIDE_FENCES[side]
    producer = side == "producer"
    other = "consumer" if producer else "producer"
    res = FenceResult(chan.name, key, getattr(chan, key))
    if chan.external == other:
        res.unverified.append(f"external {other}: its accesses are not visible")
        return res
    agents = {ri.name: default_access(chan.mechanism(side, ri.role), side).agent for ri, _ in chan.bound(side)}
    signalling = {name for name, agent in agents.items() if agent == "threads"}
    umma = {name for name, agent in agents.items() if agent == "umma"}
    if not signalling:
        res.unverified.append("no signalling thread role")
    mine = [s for s in view.for_fence_side(chan, producer) if s.role.name in signalling]
    theirs = view.for_fence_side(chan, not producer)
    for name in sorted(signalling):
        if not any(s.role.name == name for s in mine):
            res.unverified.append(f"no recorded access by {name} while holding {chan.name}")
    by_name = {role.name: role for role in roles}
    for s in mine:
        if s.agent != "threads" or s.role.raw:
            continue
        for rec in s.owning_handles:
            if rec.chan is not chan or rec.producer != producer:
                continue
            matches = _counterparts(kernel, by_name, s, rec, other, theirs, pairs, res)
            _check_handoff(s, rec, other, matches, res)
    # An Umma role's generic accesses are judged role-wide by physical overlap with the channel's
    # stages, not by the handle that took them: an aliased name, another channel's handle, or a use
    # after a span's release(i) (which may run on an earlier trip, while the span still holds the
    # stage) all reach the same bytes.
    for role in roles:
        if role.name not in umma:
            continue
        for i, ev in enumerate(role.events):
            if ev.kind == "access" and ev.data["agent"] == "threads" and not ev.opted_out:
                if _may_hold_stage(kernel, chan, ev.data["storage"]):
                    s = alias.Access.from_event(kernel, role, i)
                    res.umma_generic.append(f"{s.describe()}: {_UMMA_SMEM if s.storage[0] == 'smem' else _UMMA_TMEM}")
    involved = signalling | umma | {ri.name for ri, _ in chan.bound(other)}
    for role in roles:
        if role.name not in involved:
            continue
        if role.raw:
            res.unverified.append(f"raw role {role.name}: its accesses are not visible")
        for ev in role.events:
            if ev.kind != "raw":
                continue
            # A raw stage use (h.data) counts by its own channel, not the trace-time open set: one after
            # a span's release(i) may run on an earlier trip, while the span still holds the stage. An
            # Umma role's may be a generic access of any buffer overlapping the stages. A raw TMEM view
            # (tmem.cols) may only address MMA operands, so it counts only while the channel may be held.
            storage = ev.data["storage"]
            umma_stage_use = role.name in umma and storage[0] == "smem" and _may_hold_stage(kernel, chan, storage)
            if umma_stage_use or ev.data.get("chan") == chan.name or any(h.chan is chan for h in ev.open):
                res.unverified.append(f"raw access by {role.name} @ {ev.site}")
    for role in roles:
        res.unverified += _tmem_uses_in_held_spans(role, chan)
    return res


def _tmem_uses_in_held_spans(role: RoleEvents, chan) -> list[str]:
    """A span waits in its counted loop's first trip (``begin(i)``) and signals in the last (an
    in-loop ``commit(i)``/``release(i)``) or after the loop, so it holds the stage across the whole
    loop, though the trace opens and closes it in every trip's body. A TMEM access, annotated or
    raw, in that loop but outside the traced open window (before ``begin(i)`` or after the close)
    may run while the span holds the stage. Its ordering against either side is unknown, so it
    leaves both sides of the channel ``unverified``."""
    loops = [  # (span record, its counted loop's body)
        (ev.data["handle"], ev.where)
        for ev in role.events
        if ev.kind == "open" and ev.data["once"] == "first" and ev.data["handle"].chan is chan
    ]
    return [
        f"TMEM use by {role.name} @ {ev.site} in {chan.name}'s span loop, outside begin(i)..commit(i)/release(i), "
        "may run while the span still holds the stage"
        for ev in role.events
        if ev.kind in ("access", "raw") and ev.data["storage"][0] == "tmem" and not ev.opted_out
        if any(ev.where[: len(where)] == where and rec not in ev.open for rec, where in loops)
    ]


# An Umma role's MMA access is implied. Its generic accesses need these sequences before the next
# fill or overwrite, and the trace sees neither each lane's completion nor the warp sync.
_UMMA_SMEM = (
    "an Umma role's generic access is not checked: each accessing lane must run fence_async_shared(), the "
    "warp synchronize (cute.arch.sync_warp()), then the elected lane commit"
)
_UMMA_TMEM = (
    "an Umma role's TMEM load or store is not checked: its tcgen05.commit does not complete tcgen05.ld/st, so "
    "each accessing lane must wait for it (tcgen05.wait::ld/st) and run tcgen05_before_thread_sync(), and the "
    "warp synchronize before the elected lane commits"
)


def _may_hold_stage(kernel, chan, storage: tuple[str, str]) -> bool:
    """Whether ``storage`` may overlap a stage of ``chan``: an SMEM buffer that may share bytes
    with one the channel binds (``alias.smem_overlap``), or any TMEM region, since no channel
    binds TMEM."""
    kind, name = storage
    return kind == "tmem" or any(alias.smem_overlap(kernel, name, b.name) for b in chan.buffers.values())


def check(view: alias.AccessView) -> FenceReport:
    """Check explicit overrides without changing the fences the channel emits."""
    pairs = {(kind, frozenset(names)) for kind, names in view.declared_pairs}
    return FenceReport(
        [
            _check_side(view, chan, side, pairs)
            for chan in view.kernel._ws_chans.values()
            if not chan.internal
            for side, key in SIDE_FENCES.items()
            # A one-way local close has no peer. Its fences still count at later publications.
            if (side == "producer" or chan.empty) and getattr(chan, f"{key}_overridden") and chan.external != side
        ]
    )


def report(rep: FenceReport, mode: str, kernel_name: str):
    """Warn about missing fences, or raise on them in strict mode."""
    flagged = rep.flagged
    if not flagged:
        return
    if mode == "strict":
        raise ProtocolError(
            f"warpdrive fence check (strict):\n{rep.describe()}\n"
            'Restore the required fence kinds or use unchecked("fence", reason=...) on the '
            'access; alias_check="off" skips analysis.'
        )
    names = ", ".join(f"{r.channel} {r.key}" for r in flagged)
    warnings.warn(
        f"warpdrive: fence check flagged {names} in {kernel_name}: "
        f"missing {flagged[0].missing[0]}. Restore the required fence kinds or use "
        'unchecked("fence", reason=...) on the access; alias_check="off" skips analysis.',
        stacklevel=3,
    )
