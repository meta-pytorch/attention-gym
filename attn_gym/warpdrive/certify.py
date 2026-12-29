"""Lean certificates for a traced kernel's channels.

``certify(kernel)`` translates the trace the other checks use (``protocol.Event``) into data for
``formal/warpdrive/Warpdrive/Cert``, and ``check_kernel(kernel)`` has Lean decide each channel::

    trace events --(this module, trusted to be faithful)--> one View per channel --(Lean)--> verdicts

One theorem, ``Cert.certContract``, covers every view, so nothing is proved by hand per kernel. Each
theorem states the hardware assumptions it uses (``Cert.Policy``), and a channel that uses one is
``conditional``, not ``proved``. A view holds one channel and what its roles do with it, so a channel
that is refused or not covered takes nothing from the others. There is no verdict on a whole kernel: ``Report.boundaries`` names
what no channel's theorem speaks about, and ``formal/warpdrive/CertContract.md`` the premises.

Nothing here runs at compile time or launch. Call it on a kernel whose roles were traced in this
process; a cached build has no trace.
"""

from __future__ import annotations

import bisect
import functools
import json
import re
import shutil
import subprocess
from dataclasses import dataclass, replace
from itertools import combinations
from pathlib import Path
from typing import Literal

from attn_gym.warpdrive import alias, fences, raw_use
from attn_gym.warpdrive.channels import SIDES, CpAsync, Threads, Tma, Umma, Warps
from attn_gym.warpdrive.protocol import ProtocolError

PACKAGE = Path(__file__).resolve().parents[2] / "formal" / "warpdrive"
LEAN_TIMEOUT_S = 60
_END = "end of certificate"

Status = Literal["proved", "conditional", "refused", "uncovered"]


class CertificateError(ProtocolError):
    """The certificate could not be produced or checked; no verdict was reached."""


# Lean data


@dataclass(frozen=True)
class Effect:
    """One kind of access to a stage, as ``Cert.Effect``."""

    storage: str  # "smem" | "tmem"
    agent: str  # "threads" | "tma" | "umma" | "cpAsync"
    write: bool

    def lean(self) -> str:
        return f"⟨.{self.storage}, .{self.agent}, {str(self.write).lower()}⟩"

    def describe(self) -> str:
        return f"{self.storage} {'write' if self.write else 'read'} by {self.agent}"


GENERIC_WRITE, GENERIC_READ = Effect("smem", "threads", True), Effect("smem", "threads", False)
CP_ASYNC_WRITE = Effect("smem", "cpAsync", True)
FILL, BULK_READ = Effect("smem", "tma", True), Effect("smem", "tma", False)
MMA_READ = Effect("smem", "umma", False)
TMEM_STORE, TMEM_LOAD = Effect("tmem", "threads", True), Effect("tmem", "threads", False)
ACC_WRITE, ACC_READ = Effect("tmem", "umma", True), Effect("tmem", "umma", False)

BULK_WAIT = "bulk_wait"
_KIND = {"tmem_store": "tmemStore", "tmem_load": "tmemLoad", "smem_async": "smemAsync"}
FENCES = {kind: f".run .{name}" for kind, name in _KIND.items()}

# Completions a role can run without the trace showing it, by the kind a signal then owes.
HAND_FENCES = {
    "tmem_store": ("tcgen05.wait::st", (FENCES["tmem_store"],)),
    "tmem_load": ("tcgen05.wait::ld", (FENCES["tmem_load"],)),
    "smem_async": ("fence.proxy.async", (FENCES["smem_async"],)),
    BULK_WAIT: ("a wait for its bulk stores' source reads", (".bulkCommit", ".bulkWait 0")),
}

# Flags of ``Cert.Policy``: what each assumes beyond PTX.
ASSUMPTIONS = {
    "asyncRelay": "async_relay: a TMA byte count, tcgen05.commit or cp.async.mbarrier.arrive also carries "
    "what its issuer had observed, which PTX does not give (§8.9.1.1)",
    "electedLane": "elected_lane_sync: bar.warp.sync orders a warp's accesses before its elected lane's signal",
    "mmaReuse": "mma_reuse: MMA completion orders its SMEM reads before a later write, and a fill before an MMA",
    "waitSt": "wait_st: tcgen05.wait::st completes a load that a later store of its lane followed",
}


@dataclass(eq=False)
class Op:
    """One operation of a role body on one channel. A ``fence`` belongs to none (``view`` None): it
    completes what its lane did under any lease."""

    kind: Literal["take", "close", "retire", "use", "fence"]
    site: str
    where: tuple  # enclosing dynamic regions, as protocol.Event.where
    view: int | None = None
    side: str = ""
    handle: object = None  # None for the wait a peek makes
    effect: Effect | None = None
    fence: str = ""  # Lean text of a Cert.Fence
    optional: bool = False  # some lanes of the role skip it
    unseen: bool = False  # what fences it is not in the trace: an unannotated or unchecked use, a raw signal
    lease: int = 0  # position among the lane's open leases, oldest first

    def lean(self) -> str:
        if self.kind == "fence":
            text = f".op (.fence ({self.fence}))"
        else:
            args = [f".{self.side}"]
            if self.kind != "take":
                args.append(str(self.lease))
            if self.kind == "use":
                args.append(self.effect.lean())
            text = f".op (.{self.kind} {' '.join(args)})"
        return f".branch ({text}) .skip" if self.optional else text

    def describe(self) -> str:
        if self.kind == "fence":
            return f"fence {self.fence}"
        what = (
            self.effect.describe()
            if self.kind == "use"
            else {"take": "wait", "close": "signal"}.get(self.kind, "retire")
        )
        return f"{self.side} {what}"


@dataclass
class Role:
    """A role bound to the channel, with its operations on it in trace order."""

    name: str
    ranks: tuple[int, ...]
    lanes: int
    ops: list[Op]

    def lean(self) -> str:
        return f"⟨{list(self.ranks)}, {self.lanes}, {_block(self.ops, 0)}⟩"


@dataclass
class View:
    """One channel, or one slot of a ``Slots`` channel, as ``Cert.View`` data.

    ``premises`` names what ``roles`` are assumed to do beyond the trace, and ``policy`` the flags of
    ``Cert.Policy`` that the theorem assumes.
    """

    channel: str
    slot: int | None
    chan: dict[str, str]  # Cert.Chan fields other than the effects, which follow from the uses
    roles: list[Role]
    storages: tuple[str, ...]
    premises: tuple[str, ...] = ()
    policy: tuple[str, ...] = tuple(ASSUMPTIONS)

    @property
    def assumed(self) -> tuple[str, ...]:
        """Every named premise of the view's theorem."""
        return (*(ASSUMPTIONS[flag] for flag in self.policy), *self.premises)

    @property
    def name(self) -> str:
        slot = "" if self.slot is None else f"'{self.slot}"  # no Python name has a prime
        return "ch_" + re.sub(r"\W", "_", self.channel) + slot

    def effects(self, side: str) -> list[Effect]:
        uses = (op.effect for role in self.roles for op in role.ops if op.kind == "use" and op.side == side)
        return list(dict.fromkeys(uses))

    def lean(self) -> str:
        fields = {
            **self.chan,
            "writes": _list(e.lean() for e in self.effects("producer")),
            "reads": _list(e.lean() for e in self.effects("consumer")),
        }
        chan = ", ".join(f"{k} := {v}" for k, v in fields.items())
        roles = ",\n    ".join(r.lean() for r in self.roles)
        return f"def {self.name}.view : View where\n  chan := {{ {chan} }}\n  roles := [\n    {roles}]\n"

    def theorem(self) -> str:
        policy = f"{{{', '.join(f'{flag} := true' for flag in self.policy)}}}"
        return f"theorem {self.name} : Certified {policy} {self.name}.view := certContract _ _ (by decide +kernel)"


@dataclass
class Certificate:
    """A kernel's channels as Lean data, before any verdict."""

    kernel: str
    views: list[View]
    uncovered: dict[str, str]
    boundaries: list[str]


@dataclass(frozen=True)
class Verdict:
    """One channel's outcome.

    - ``proved``: Lean checked ``Certified`` for the traced channel with no assumption of ``Cert.Policy``.
    - ``conditional``: it did under the premises in ``detail``: hardware assumptions, or facts about the
      roles that the trace cannot show.
    - ``refused``: the checker stopped at the operations in ``detail``, a possible bug.
    - ``uncovered``: the model does not describe the channel, for the reason in ``detail``.

    ``storages`` are the regions whose accesses under this channel's leases the theorem orders.
    """

    channel: str
    status: Status
    detail: tuple[str, ...] = ()
    storages: tuple[str, ...] = ()

    def describe(self) -> str:
        over = f" [{', '.join(self.storages)}]" if self.storages else ""
        return "\n".join([f"  {self.channel}{over}  {self.status}", *(f"      {d}" for d in self.detail)])


@dataclass
class Report:
    kernel: str
    verdicts: dict[str, Verdict]
    boundaries: list[str]
    lean: str  # a module proving exactly the proved and conditional channels

    def channels(self, status: Status) -> list[str]:
        return [name for name, v in self.verdicts.items() if v.status == status]

    def describe(self) -> str:
        lines = [f"{self.kernel}: channel certificates (none covers the whole kernel)"]
        lines += [v.describe() for v in self.verdicts.values()]
        if self.boundaries:
            lines += ["In no channel's theorem:", *(f"  {b}" for b in self.boundaries)]
        return "\n".join(lines)


def _list(items) -> str:
    return f"[{', '.join(items)}]"


def _block(ops: list[Op], depth: int) -> str:
    """Lean text of consecutive operations that share their first ``depth`` dynamic regions."""
    parts, k = [], 0
    while k < len(ops):
        if len(ops[k].where) == depth:
            parts.append(ops[k].lean())
            k += 1
            continue
        end = _region_end(ops, k, depth)
        body = _block(ops[k:end], depth + 1)
        parts.append(f".branch ({body}) .skip" if ops[k].where[depth][1] == "if" else f".loop ({body})")
        k = end
    return f".block {_list(parts)}"


def _region_end(ops: list[Op], k: int, depth: int) -> int:
    """Where the region that encloses ``ops[k]`` at ``depth`` ends."""
    region = ops[k].where[: depth + 1]
    return next((j for j in range(k, len(ops)) if ops[j].where[: depth + 1] != region), len(ops))


# Translation


# Channel ops the views represent, or may drop: a tail only waits, and a TMA pointer is where the
# fill is issued, which the certificate allows anywhere under the lease.
_MODELED_OPS = {"acquire", "wait", "peek", "commit", "release", "retire", "tma pointer", "tail"}
_RAW_SIGNALS = {"commit(raw signal)", "release(raw signal)"}


def _unmodeled(kernel, chan) -> str | None:
    """Why no view describes ``chan``, or None."""
    if chan.external is not None:
        return f"raw code drives its {chan.external} side (external={chan.external!r})"
    if chan.named:
        return "named-barrier channels are not modeled"
    if chan.exclusive:
        return "exclusive consumers skip epochs; only joined and rotating sides are modeled"
    if chan.override:
        return f"override={chan.override!r} replaces derived barrier values"
    if raw := [ri.name for side in SIDES for ri, _ in chan.bound(side) if ri.raw]:
        return f"raw role {raw[0]} drives it"
    if chan.name in kernel._ws_raw_barriers:
        return f"barrier_ptr({chan.name!r}) hands out its barriers at {kernel._ws_raw_barriers[chan.name]}"
    for role in kernel._ws_role_events:
        ops = [ev for ev in role.events if ev.kind == "op" and ev.data["chan"] == chan.name]
        pointers = [ev for ev in ops if ev.data["op"] == "barrier pointer"]
        # One pointer per raw signal is that signal's operand; any other could be a wait.
        if len(pointers) > sum(ev.data["op"] in _RAW_SIGNALS for ev in ops):
            return f"{role.name} takes a barrier pointer at {pointers[-1].site}, perhaps to wait outside a handle"
        for ev in ops:
            if ev.data["op"] not in {*_MODELED_OPS, *_RAW_SIGNALS, "barrier pointer"}:
                return f"{role.name} uses {ev.data['op']} at {ev.site}"
    return None


def certify(kernel) -> Certificate:
    """``kernel``'s channels as Lean data. Raises ``CertificateError`` without a trace."""
    if not getattr(kernel, "_ws_role_events", None):
        raise CertificateError(f"{type(kernel).__name__} was not traced in this process: compile it uncached first")
    return _Translator(kernel).certificate()


class _Translator:
    def __init__(self, kernel):
        self.kernel = kernel
        events = {r.name: r for r in kernel._ws_role_events}
        self.roles = [(ri, events[ri.name]) for ri in kernel._ws_roles]
        self.uncovered = {name: why for name, ch in kernel._ws_chans.items() if (why := _unmodeled(kernel, ch))}
        self.slots = [
            (chan, slot)
            for name, chan in kernel._ws_chans.items()
            if name not in self.uncovered
            for slot in (range(chan.n) if chan.fixed else [None])
        ]
        self.ids = {(chan.name, slot): i for i, (chan, slot) in enumerate(self.slots)}
        self.accesses = {
            (role.name, i): alias.Access.from_event(kernel, role, i)
            for _, role in self.roles
            for i, ev in enumerate(role.events)
            if ev.kind == "access"
        }
        self.work_rings = {st._channel_name(name, "ring") for name, st in kernel._ws_streams.items()}
        self.assumed: dict[int, dict[str, None]] = {v: {} for v in range(len(self.slots))}  # premises, by view
        self.tmem, self.unleased = self._attribute_tmem()
        self.described: set[str] = set()  # channels whose stages an MMA reads through a whole-buffer descriptor
        self.guards: dict[str, dict[tuple, tuple]] = {}  # equivalent branch regions by role
        self.raw_uses, self.loose = self._attribute_raw_uses()

    def certificate(self) -> Certificate:
        bodies = [(ri, [] if ri.raw else self._body(ri, role)) for ri, role in self.roles]
        views = []
        for v, (chan, _) in enumerate(self.slots):
            if why := self._skewed(chan):
                self.uncovered[chan.name] = why
            views.append(self._view(v, bodies))
        views = [view for view in views if view.channel not in self.uncovered]
        return Certificate(type(self.kernel).__name__, views, self.uncovered, self._boundaries(views))

    def _id(self, chan, slot) -> int | None:
        return self.ids.get((chan.name, slot if chan.fixed else None))

    def _attribute_tmem(self) -> tuple[dict, list]:
        """``{(role, event): view ids}`` of the TMEM accesses each channel hands over, and a line for
        each access that no channel orders.

        TMEM belongs to no channel, so a channel carries the columns that both of its sides touch
        while holding it. Its stages must then own separate columns.
        """
        tmem = {k: a for k, a in self.accesses.items() if a.storage[0] == "tmem"}
        held: dict[int, dict[str, list]] = {}
        for key, access in tmem.items():
            for h in access.open_handles:
                if (v := self._id(h.chan, h.slot)) is not None:
                    held.setdefault(v, {s: [] for s in SIDES})[_side(h)].append(key)

        def clash(j, k):
            return (tmem[j].write or tmem[k].write) and alias._conflicts(tmem[j], tmem[k])

        carried = {
            v: {k for j in sides["producer"] for i in sides["consumer"] if clash(j, i) for k in (j, i)}
            for v, sides in held.items()
        }
        handed: dict = {}
        for v, keys in carried.items():
            for k in keys:
                handed.setdefault(k, set()).add(v)
        unleased = []
        for k, a in tmem.items():
            where = f"tmem {a.storage[1]}: {a.role.name} at {a.site}"
            if k not in handed:
                unleased.append(f"{where} is under no channel that hands it over")
            for v, keys in carried.items():
                if k not in (*held[v]["producer"], *held[v]["consumer"]) and any(clash(k, j) for j in keys):
                    unleased.append(f"{where} does not hold {self.slots[v][0].name}")
        for v, (chan, slot) in enumerate(self.slots):
            keys = carried.get(v, set())
            for name in sorted({tmem[k].storage[1] for k in keys}):
                if chan.fixed or chan.n == 1:
                    continue
                self.assumed[v][f"its roles use the slot of TMEM {name} that belongs to the stage they hold"] = None
                if (n := self.kernel.tmem_plan.regions[name].slots) != chan.n:
                    self.uncovered[chan.name] = f"TMEM {name} has {n} slots for its {chan.n} stages"
            for w, others in carried.items():
                if w != v and self.slots[w][0] is chan and any(clash(j, k) for j in keys for k in others):
                    self.uncovered[chan.name] = f"slots {slot} and {self.slots[w][1]} hand over the same TMEM columns"
            if keys or not self._tmem_payload(v):
                continue
            # The columns it hands over are not annotated under it. An access outside it may be to them.
            bound = {ri.name for side in SIDES for ri, _ in chan.bound(side)}
            leased = {k for keys in held.get(v, {}).values() for k in keys}
            stray = (a for k, a in tmem.items() if a.role.name in bound and k not in handed and k not in leased)
            if a := next(stray, None):
                self.uncovered[chan.name] = f"{a.role.name} touches TMEM {a.storage[1]} at {a.site} without holding it"
        return handed, unleased

    def _attribute_raw_uses(self) -> tuple[dict, dict]:
        """Whole-buffer and CpAsync stage accesses over covered channels.

        ``{role: [(event, use)]}`` holds each one that runs, by the kernel's IR, while its role holds the stage it
        addresses, as an operation just before the event at that index. ``{(channel, buffer): [why]}`` says why others
        may be anywhere.
        """
        outside = self.kernel._ws_raw_buffers
        taken = [(channel, name) for name, (channels, _) in outside.items() for channel in channels]
        for _, role in self.roles:
            for ev in role.events:
                if ev.kind == "raw_buffer":
                    taken += [(channel, ev.data["buffer"]) for channel in ev.data["channels"]]
        # CpAsync fills use unannotated stage views. Scan even without self.buffer(): a store through h.data
        # must not be mistaken for a copy just because the channel has a noinc commit.
        taken += [
            (chan.name, b.name)
            for chan in self.kernel._ws_chans.values()
            if chan.producer is CpAsync
            for b in chan.buffers.values()
        ]
        taken = [key for key in dict.fromkeys(taken) if key[0] not in self.uncovered]
        previewers = {
            ri.name for ri, role in self.roles if any(e.kind == "op" and e.data["op"] == "peek" for e in role.events)
        }
        if not taken and not previewers:
            return {}, {}
        uses = raw_use.scan(self.kernel)
        if uses is None:
            return {}, {key: ["the kernel's IR was not kept"] for key in taken}
        traces = [(ri, _Trace(uses, role)) for ri, role in self.roles]
        self.guards = {ri.name: trace.guards() for ri, trace in traces if ri.name in previewers}
        placed: dict[str, list[tuple[int, Op]]] = {}
        loose: dict[tuple[str, str], list[str]] = {}
        for channel, buffer in taken:
            chan = self.kernel._ws_chans[channel]
            why: dict[str, None] = {}
            for site in uses.sites.get(buffer, ()):
                what = f"{'' if site.access else 'unknown '}{site.op.name}"
                running = [(ri, trace) for ri, trace in traces if trace.runs(site)]
                if not running:
                    why[f"{what} outside the roles"] = None
                for ri, trace in running:
                    if any(ri is r for side in SIDES for r, _ in chan.bound(side)):
                        ops, held = self._leased_uses(uses, site, chan, buffer, trace)
                        if ops:
                            placed.setdefault(ri.name, []).extend(ops)
                        else:
                            lease = "at a stage it is not shown to hold" if held else "outside its leases"
                            why[f"{what} in {ri.name} {lease}"] = None
                    elif buffer in outside or not trace.takes(buffer):  # else a boundary
                        why[f"{what} in {ri.name}, which does not bind {channel}"] = None
            if why:
                loose[channel, buffer] = list(why)
        return placed, loose

    def _leased_uses(self, uses, site, chan, buffer: str, trace) -> tuple[list[tuple[int, Op]], bool]:
        """``site`` under each lease of ``chan`` that may cover it, or none; and whether the role holds a stage there."""
        k, where = trace.at(site)
        held = [(h, index) for h, index in trace.held(k, site) if h.chan is chan]
        ops = []
        for h in self._holders(uses, site, held, buffer):
            if (v := self._id(chan, h.slot)) is None:
                return [], True
            effect, text = Effect("smem", *site.access), f"{site.op.name} on {buffer}"
            ops.append((k, Op("use", text, where, view=v, side=_side(h), handle=h, effect=effect)))
        if ops and site.descriptor:
            self.described.add(chan.name)
        return ops, bool(held)

    def _holders(self, uses, site, held: list[tuple], buffer: str) -> list:
        """The handles of one channel that hold what ``site``, a known access, touches through ``buffer``."""
        if site.access is None or not held:
            return []
        chan, smem = held[0][0].chan, self.kernel._ws_results.smem
        # An overlapping buffer has to be split into stages as the channel's own is.
        names = {buffer, *(b.name for b in chan.buffers.values() if alias.smem_overlap(self.kernel, b.name, buffer))}
        strides = {smem[name].stage_stride for name in names}
        if chan.n == 1:  # its stage is the whole buffer
            stride, size = 0, smem[buffer].tensor_bytes
        else:  # the bytes between one stage's end and the next one's start may be another buffer's
            stride, size = strides.pop() if len(strides) == 1 else None, smem[buffer].stage_bytes
        holders = uses.holders(site, held, stride, size)
        if site.access == ("cpAsync", True) and chan.producer is not CpAsync:
            return []  # a separate copy-group wait on an ordinary channel is not modeled
        if site.access == ("tma", True) and not all(uses.completes(site, h, chan.name) for h in holders):
            return []
        return holders

    def _tmem_payload(self, v: int) -> bool:
        """Whether view ``v`` hands over TMEM columns that no access under it names."""
        chan, _ = self.slots[v]
        return not {"tmem_store", "tmem_load"}.isdisjoint({*chan.commit_fence, *chan.release_fence}) or (
            any(Umma in chan.mechanisms(s) for s in SIDES)
            and not chan.buffers
            and "smem_async" not in chan.commit_fence
        )

    def _skewed(self, chan) -> str | None:
        """Two buffers of ``chan`` whose overlap crosses stages, which its leases do not order."""
        smem = self.kernel._ws_results.smem
        for x, y in combinations([b.name for b in chan.buffers.values()], 2):
            if chan.n == 1 or not alias.smem_overlap(self.kernel, x, y):
                continue
            spans = [[smem[name].stage_span(s) for s in range(chan.n)] for name in (x, y)]
            if None in (*spans[0], *spans[1]):
                return f"{x} and {y} overlap by an unknown amount"
            for i, (lo, hi) in enumerate(spans[0]):
                if j := next((j for j, (a, b) in enumerate(spans[1]) if j != i and a < hi and lo < b), None):
                    return f"stage {i} of {x} overlaps stage {j} of {y}"
        return None

    def _payload(self, v: int, side: str, ri) -> list[Effect]:
        """Accesses a role may make until any lease of ``side`` closes, annotated or not.

        A declared fence declares the accesses it orders, so each one is load-bearing in the
        certificate. A channel that names no storage hands over what its mechanisms can: TMEM next
        to an ``Umma`` side, generic SMEM otherwise.
        """
        chan, _ = self.slots[v]
        mech = chan.mechanism(side, ri.role)
        producer = side == "producer"
        annotated = any(v in ids for ids in self.tmem.values())
        tmem = not annotated and self._tmem_payload(v)
        smem = chan.buffers or not (tmem or annotated)
        out = []
        if isinstance(mech, Tma):
            out.append(FILL)
        elif mech is CpAsync:
            out.append(CP_ASYNC_WRITE)
        elif mech is Umma:
            if tmem:
                out.append(ACC_WRITE if producer else ACC_READ)
            if smem and not producer:
                out.append(MMA_READ)
        else:
            if tmem and producer:
                out.append(TMEM_STORE)
            elif tmem:
                out.append(TMEM_LOAD)
                if "tmem_store" in chan.release_fence:
                    out.append(TMEM_STORE)
            if smem:
                out.append(GENERIC_WRITE if producer else GENERIC_READ)
            if not producer and "smem_async" in chan.commit_fence and Umma not in chan.mechanisms(side):
                out.append(BULK_READ)
        return out

    def _body(self, ri, role) -> list[Op]:
        """The role's operations on every modeled channel. A span waits before its loop and
        signals after it; a peek takes the epoch that the next wait then adopts."""
        annotated: dict[int, set[Effect]] = {}
        raw: set[int] = set()
        for ev in role.events:
            if (h := ev.data.get("handle")) is not None:
                if ev.kind == "access":
                    annotated.setdefault(id(h), set()).update(_effects(ev))
                elif ev.kind == "raw":
                    raw.add(id(h))
        ops: list[Op] = []
        stores: dict[int, Op] = {}  # bulk stores annotated but not yet in a committed group, by view
        edges: dict[str, list[tuple[int, list[Op]]]] = {"open": [], "close": []}  # spans' waits and signals, by view
        previewed: set[int] = set()  # views with a peek that no wait has adopted
        raw_uses = sorted(self.raw_uses.get(ri.name, ()), key=lambda use: use[0])
        # A bulk store and the ones after it may be committed on branches whose relation the trace does not show: unless
        # it is annotated, its handle's signal finds it unfinished.
        unfinished = {
            id(op.handle)
            for _, op in raw_uses
            if op.effect == BULK_READ and BULK_READ not in annotated.get(id(op.handle), ())
        }
        raw_uses = [(k, op) for k, op in raw_uses if op.effect != BULK_READ or id(op.handle) not in unfinished]
        for _, op in raw_uses:
            annotated.setdefault(id(op.handle), set()).add(op.effect)

        def place_raw_uses(before: int) -> None:
            while raw_uses and raw_uses[0][0] <= before:
                _, op = raw_uses.pop(0)
                self._check_agent(ri, op.handle, op.effect, op.site)
                ops.append(op)

        for i, ev in enumerate(role.events):
            place_raw_uses(i)
            d, at = ev.data, {"site": ev.site, "where": ev.where}
            if ev.kind == "op" and d["op"] == "peek":
                if (v := self._id(self.kernel._ws_chans[d["chan"]], d["slot"])) is not None:
                    ops.append(Op("take", view=v, side="consumer", **at))
                    previewed.add(v)
            elif ev.kind in ("open", "close"):
                h = d["handle"]
                if (v := self._id(h.chan, h.slot)) is None:
                    continue
                if ev.kind == "open":
                    new, edge = [Op("take", view=v, side=_side(h), handle=h, **at)], d.get("once") == "first"
                    if edge and v in previewed:  # the span may have claimed its epoch before the peek
                        self.uncovered[h.chan.name] = f"{ri.name} peeks before the first wait of its span at {ev.site}"
                    if _side(h) == "consumer":
                        previewed.discard(v)
                else:
                    stores.pop(v, None)
                    seen = annotated.get(id(h), set())
                    new = self._closing(ri, v, ev, seen, id(h) in raw, id(h) in unfinished)
                    edge = d["once"] == "last"
                ops += new
                if edge:
                    edges[ev.kind].append((v, new))
            elif ev.kind == "access":
                access = self.accesses[(role.name, i)]
                handed = self.tmem.get((role.name, i), ())
                for h in access.owning_handles:
                    v = self._id(h.chan, h.slot)
                    if v is None or (access.handle is None and v not in handed):
                        continue
                    for effect in _effects(ev):
                        self._check_agent(ri, h, effect, ev.site)
                        use = Op("use", view=v, side=_side(h), handle=h, effect=effect, **at)
                        use.optional, use.unseen = bool(d.get("warps")), ev.opted_out
                        if effect == BULK_READ:
                            stores[v] = use
                        ops.append(use)
            elif ev.kind == "fence":
                ops.append(Op("fence", fence=FENCES[d["kind"]], **at))
            elif ev.kind == "bulk_commit":
                # The annotation of a store precedes the branch that issues it. Its group is the
                # next one committed: on every path, or in one of several branches.
                for v, use in list(stores.items()):
                    if use in ops:
                        ops.remove(use)
                    ops.append(replace(use, **at))
                    if use.where[: len(ev.where)] == ev.where:
                        del stores[v]
                    else:
                        self.assumed[v][
                            f"{ri.name} issues its bulk store at {use.site} only on paths that commit it"
                        ] = None
                ops.append(Op("fence", fence=".bulkCommit", **at))
            elif ev.kind == "bulk_wait":
                ops.append(Op("fence", fence=f".bulkWait {d['n']}", **at))
        place_raw_uses(len(role.events))
        for _, wait in edges["open"]:
            _hoist_wait(ops, wait)
        last = [op for _, signal in edges["close"] for op in signal]
        for v, signal in reversed(edges["close"]):
            if not _hoist_signal(ops, signal, v, last):
                self.uncovered[self.slots[v][0].name] = (
                    f"{ri.name} goes on in the loop of its span after the last signal at {signal[-1].site}"
                )
        return ops

    def _check_agent(self, ri, handle, effect: Effect, site: str) -> None:
        if effect.agent == "threads" and handle.chan.mechanism(_side(handle), ri.role) is Umma:
            self.uncovered[handle.chan.name] = (
                f"{ri.name} loads or stores at {site} but signals with one elected tcgen05.commit"
            )

    def _closing(self, ri, v: int, ev, annotated: set[Effect], raw: bool, unfinished: bool) -> list[Op]:
        """A close: what the role may still access, the signal's fences, then the signal."""
        chan, _ = self.slots[v]
        h, side = ev.data["handle"], _side(ev.data["handle"])
        at = {"site": ev.site, "where": ev.where, "view": v}
        mech = chan.mechanism(side, ri.role)
        if ev.data["retire"] and not isinstance(mech, Tma):  # a fill completes its armed stage by itself
            return [Op("retire", side=side, handle=h, **at)]
        if raw and mech is Umma:
            self.assumed[v][f"{ri.name} passes the raw views it takes only to MMAs"] = None
        payload = self._payload(v, side, ri)
        generic = GENERIC_WRITE if side == "producer" else GENERIC_READ
        if mech is CpAsync and CP_ASYNC_WRITE in annotated:
            payload = []  # the IR places the copies themselves
        elif not raw and (annotated or unfinished or not ev.data["fenced"]):  # annotated, or consumed unread
            payload = [e for e in payload if e not in (generic, *annotated)]
        if unfinished and BULK_READ not in payload:
            payload.append(BULK_READ)
        owned = chan.internal or chan.name in self.work_rings  # the layer's own loads
        generic_fill = any(m in (Threads, Warps) for m in chan.mechanisms("producer"))
        if GENERIC_READ in payload and BULK_READ not in payload and generic_fill and not owned:
            self.assumed[v][f"{ri.name} only loads from the stages it does not annotate"] = None
        emitted = chan.fences(side, ri.role) if ev.data["signal"] and ev.data["fenced"] else ()
        return [
            *(Op("use", side=side, handle=h, effect=e, unseen=True, **at) for e in payload),
            *(Op("fence", fence=FENCES[k], site=ev.site, where=ev.where) for k in emitted),
            Op("close", side=side, handle=h, unseen=not ev.data["signal"], **at),
        ]

    def _view(self, v: int, bodies: list[tuple]) -> View:
        chan, slot = self.slots[v]
        cluster = self.kernel.cluster
        bound = {id(ri) for side in SIDES for ri, s in chan.bound(side) if s in (None, slot)}
        roles = [
            Role(ri.name, cluster.ctas(ri.cta), ri.num_threads, _project(ops, v, self.guards.get(ri.name, {})))
            for ri, ops in bodies
            if id(ri) in bound
        ]
        index = {r.name: i for i, r in enumerate(roles)}

        def seats(side):
            for ri, s in chan.bound(side):
                if s in (None, slot):
                    first, stride = chan.epoch_walk(side, ri)
                    mech = alias.mech_name(chan.mechanism(side, ri.role)).lower()
                    yield f"⟨{index[ri.name]}, {first}, {stride}, .{mech}⟩"

        def table(targets):
            return str([list(targets.get(r, ())) for r in range(cluster.size)])

        fill, word = _landing(chan, cluster)
        full = {r: tuple(sorted({word[d] for d in ds})) for r, ds in fill.items()}
        data = {
            "depth": str(1 if chan.fixed else chan.n),
            "producers": _list(seats("producer")),
            "consumers": _list(seats("consumer")),
            "fullTo": table(full if isinstance(chan.producer, Tma) else chan.scope.full_targets),
            "emptyTo": table(chan.scope.empty_targets),
            "fill": table(fill),
            "word": str(word),
            "pair": table({r: cluster.group(r) for r in range(cluster.size)}),
            "scope": {"cta": ".cta", "cluster": ".cluster", "cluster_smem": ".clusterSmem"}[chan.remote_scope],
        }
        tmem = {f"tmem {self.accesses[k].storage[1]}" for k, ids in self.tmem.items() if v in ids}
        storages = (*(f"smem {b.name}" for b in chan.buffers.values()), *sorted(tmem))
        if not storages:
            storages = tuple(
                sorted({f"unnamed {op.effect.storage}" for r in roles for op in r.ops if op.kind == "use"})
            )
        premises = (
            *(*self._fills(chan), *self._raw_buffers(chan), *self._descriptors(chan)),
            *(*self._raw_signals(chan, slot), *self.assumed[v]),
        )
        return View(chan.name, slot, data, roles, storages, premises)

    def _fills(self, chan) -> tuple[str, ...]:
        """Fills without named CpAsync storage or without verified TMA byte counts."""
        if chan.producer is CpAsync and not chan.buffers:
            return (f"{chan.name} is filled only by cp.async copies under its producer leases",)
        if not isinstance(chan.producer, Tma):
            return ()
        tma = self.kernel._ws_results.tma.get(chan.name)
        if tma and tma.verdict == "verified" and not tma.opted_out:
            return ()
        found = "not run" if tma is None else "opted out" if tma.opted_out else tma.verdict
        fills = f"a copy fills each stage of {chan.name} and completes its FULL barrier with the declared bytes"
        return (f"tma_fill_unverified: {fills} (TMA check: {found})",)

    def _raw_buffers(self, chan) -> tuple[str, ...]:
        """Accesses via whole buffers or CpAsync views the IR cannot place under the lease of their stage."""
        if chan.producer is CpAsync:
            return tuple(
                f"raw_buffer: {name} is filled only by cp.async under {chan.name}'s producer leases and accessed "
                f"only as its handles say (not shown: {'; '.join(why)})"
                for (channel, name), why in self.loose.items()
                if channel == chan.name
            )
        taken = [
            (role.name, ev.data["buffer"], ev.site)
            for _, role in self.roles
            for ev in role.events
            if ev.kind == "raw_buffer" and chan.name in ev.data["channels"]
        ]
        taken += [
            ("each role", name, site)
            for name, (channels, site) in self.kernel._ws_raw_buffers.items()
            if chan.name in channels
        ]
        return tuple(
            dict.fromkeys(
                f"raw_buffer: {who} touches self.buffer({name!r}), taken at {site}, only as its accesses under "
                f"{chan.name}'s handles say (not shown: {'; '.join(self.loose[chan.name, name])})"
                for who, name, site in taken
                if (chan.name, name) in self.loose
            )
        )

    def _descriptors(self, chan) -> tuple[str, ...]:
        """The premise that an MMA stays in the stage that its descriptor starts in: the IR does not size its tile."""
        if chan.name not in self.described:
            return ()
        return (f"mma_extent: an MMA whose descriptor starts in a stage of {chan.name} reads nothing outside it",)

    def _raw_signals(self, chan, slot) -> tuple[str, ...]:
        """The premise that each signal a role issues itself stands where its handle closes."""
        return tuple(
            dict.fromkeys(
                f"{role.name} signals {chan.name} itself, with the derived count, once its accesses complete at {ev.site}"
                for _, role in self.roles
                for ev in role.events
                if ev.kind == "op" and ev.data["chan"] == chan.name and ev.data["op"] in _RAW_SIGNALS
                if slot is None or ev.data["slot"] == slot
            )
        )

    def _boundaries(self, views: list[View]) -> list[str]:
        """Accesses that no channel's theorem speaks about."""
        out = [f"raw role {ri.name}" for ri, _ in self.roles if ri.raw]
        out += self.unleased
        for kind, (a, b) in alias.declared_pairs(self.kernel):
            if a == b or not any({f"{kind} {a}", f"{kind} {b}"} <= set(v.storages) for v in views):
                out.append(f"{kind} {a} ~ {b}: order between accesses under different channels")
        for ri, role in self.roles:
            annotated = {ev.data["storage"] for ev in role.events if ev.kind == "access"}
            for ev in role.events:
                if ev.kind == "raw" and ev.data["storage"][0] == "tmem" and ev.data["storage"] not in annotated:
                    out.append(f"tmem {ev.data['storage'][1]}: {ri.name} only takes raw views")
                elif ev.kind == "unbound_buffer":
                    out.append(f"smem {ev.data['buffer']}: {ri.name} at {ev.site} does not bind its channel")
        return list(dict.fromkeys(out))


class _Trace:
    """One role's events against the kernel's IR."""

    def __init__(self, uses: raw_use.RawUses, role):
        self.uses = uses
        self.events = role.events
        self.places = [uses.position(ev.place) for ev in role.events]
        if self.places != sorted(self.places):
            raise CertificateError(f"{role.name}: its events are out of order in the kernel's IR")
        # The event-bearing regions; the innermost around a use is the one that starts last.
        self.regions = {uses.region(ev.place): ev.where for ev in role.events}
        start, end = role.span
        self.span = (uses.position(start), uses.position(end))

    def guards(self) -> dict[tuple, tuple]:
        """Sibling branches testing the same SSA value and taking the same arm in one parent block."""
        first, guards = {}, {}
        for ev in self.events:
            if not ev.where or ev.where[-1][1] != "if":
                continue
            block = self.uses.block(ev.place)
            branch = block.parent
            if branch.name == "scf.if":
                key = (branch.block, branch.operands[0], branch.regions.index(block))
                guards[ev.where[-1]] = first.setdefault(key, ev.where[-1])
        return guards

    def runs(self, site: raw_use.Site) -> bool:
        return self.span[0] < site.op.position < self.span[1]

    def takes(self, buffer: str) -> bool:
        return any(ev.kind == "unbound_buffer" and ev.data["buffer"] == buffer for ev in self.events)

    def at(self, site: raw_use.Site) -> tuple[int, tuple]:
        """How many events precede the site, and the innermost regions around it that an event names."""
        at = site.op.position
        holding = [r for r in self.regions if r[0] < at < r[1]]
        return bisect.bisect(self.places, at), self.regions[max(holding)] if holding else ()

    def held(self, k: int, site: raw_use.Site) -> list[tuple]:
        """Candidate stages before event ``k``: open handles and same-trip previews with their peeked indices.
        A sibling branch need not have taken the preview: Lean checks that the use has a lease on every path."""
        out: list[tuple] = []
        peeks: dict[tuple, object] = {}
        for ev in self.events[:k]:
            h = ev.data.get("handle")
            if ev.kind == "open":
                out.append((h, h.index))
                if not h.producer:
                    peeks.pop((h.chan.name, h.slot), None)
            elif ev.kind == "close":
                out = [(other, index) for other, index in out if other is not h]
            elif ev.kind == "op" and ev.data["op"] == "peek":
                slot = ev.data["slot"]
                peeks[ev.data["chan"], slot if isinstance(slot, int) else None] = ev
        for (chan, slot), ev in peeks.items():
            waits = (e.data["handle"] for e in self.events[k:] if e.kind == "open" and not e.data["handle"].producer)
            wait = next((h for h in waits if (h.chan.name, h.slot) == (chan, slot)), None)
            if wait is not None and self.uses.same_trip(site, ev.place):
                out.append((wait, ev.data["index"]))
        return out


def _hoist_wait(ops: list[Op], wait: list[Op]) -> None:
    """Move a span's first wait before its loop. It stays if an access of the span precedes it, and the
    checker refuses that access."""
    (take,) = wait
    loop, k = take.where, ops.index(take)
    start = next(i for i, op in enumerate(ops) if op.where[: len(loop)] == loop)
    if not any(op.kind == "use" and op.handle is take.handle for op in ops[start:k]):
        ops.insert(start, ops.pop(k))
        take.where = loop[:-1]


def _hoist_signal(ops: list[Op], signal: list[Op], v: int, last: list[Op]) -> bool:
    """Move a span's last signal, and what precedes it for the signal's sake, after its loop. False if
    the last trip still did something after it that this order would misplace; its fences then go,
    since they serve every view. ``last`` holds the signals that leave the loop too."""
    loop, k = signal[0].where, ops.index(signal[0])
    end = k + next((i for i, op in enumerate(ops[k:]) if op.where[: len(loop)] != loop), len(ops) - k)
    after = [op for op in ops[k:end] if op not in last]
    clean = not any(op.kind in ("use", "fence") or op.view == v for op in after)
    ops[k:end] = ops[k + len(signal) : end] + [op for op in signal if clean or op.kind != "fence"]
    for op in signal:
        op.where = loop[:-1]
    return clean


def _landing(chan, cluster) -> tuple[dict[int, tuple[int, ...]], list[int]]:
    """``(fill, word)``: the ranks whose copy of a stage a TMA producer in each rank writes, and the
    rank whose FULL word counts the bytes landing in each copy (``cluster._tma_targets``)."""
    ranks, scope = range(cluster.size), chan.scope
    if not isinstance(chan.producer, Tma) or not scope.pair:
        return {r: (r,) for r in ranks}, list(ranks)
    if chan.internal:  # st.async into each peer, completing on that peer's word
        return dict(scope.full_targets), list(ranks)
    fill = {r: cluster.reach(r, chan.producer.multicast) for r in scope.empty_ctas}
    if {d for ds in fill.values() for d in ds} <= set(scope.full_ctas):
        return fill, list(ranks)
    return fill, [r - r % cluster.pair_size for r in ranks]


def _side(handle) -> str:
    return "producer" if handle.producer else "consumer"


def _effects(ev) -> list[Effect]:
    d = ev.data
    return [Effect(d["storage"][0], d["agent"], w) for w, used in ((False, d["read"]), (True, d["write"])) if used]


def _fold_peeks(ops: list[Op]) -> list[Op]:
    """Bind each preview to its next consumer wait, taking the epoch only once.

    Each branch and loop must leave a preview outstanding exactly when one was on entry. A loop
    may adopt one and preview the next. If this invariant fails, keep both takes: the unmatched
    preview has no handle that can return it, so Lean refuses the leak.
    """
    entered: list[tuple[tuple, bool]] = [((), False)]
    preview = None
    pairs: dict[Op, Op] = {}
    for op in [*ops, Op("fence", site="", where=())]:
        while op.where[: len(entered[-1][0])] != entered[-1][0]:
            _, before = entered.pop()
            if before != (preview is not None):
                return ops
        while len(op.where) >= len(entered):
            entered.append((op.where[: len(entered)], preview is not None))
        if op.kind == "take" and op.side == "consumer":
            if op.handle is None:
                if preview is not None:
                    return ops
                preview = op
            elif preview is not None:
                pairs[preview] = op
                preview = None
    if preview is not None:
        return ops
    waits = set(pairs.values())
    return [replace(op, handle=pairs[op].handle) if op in pairs else op for op in ops if op not in waits]


def _project(ops: list[Op], v: int, guards: dict[tuple, tuple]) -> list[Op]:
    """View ``v``'s operations, each handle resolved to its position among the lane's open leases.

    A fence outside every lease completes nothing a signal owes, so it is dropped. An access after
    its lease closed gets the first free position, which the checker refuses.
    """
    ops = [op for op in ops if op.view == v or op.kind == "fence"]
    if any(op.kind == "take" and op.handle is None for op in ops):
        # Only consecutive arms in this projection coalesce; no operation moves across a branch.
        ops = _fold_peeks([replace(op, where=tuple(guards.get(r, r) for r in op.where)) for op in ops])
    held: dict[str, list] = {s: [] for s in SIDES}
    out = []
    for op in ops:
        if op.kind == "fence":
            if any(held.values()):
                out.append(op)
            continue
        leases = held[op.side]
        if op.kind == "take":
            leases.append(op.handle)
        else:
            op.lease = leases.index(op.handle) if op.handle in leases else len(leases)
            if op.kind != "use":
                del leases[op.lease : op.lease + 1]
        same = (
            out
            and out[-1].kind == op.kind == "use"
            and all(f(out[-1]) == f(op) for f in (Op.lean, lambda o: (o.where, o.unseen)))
        )
        if not same:  # the next access of a run of equal ones adds no obligation
            out.append(op)
    return out


def assume_hand_fences(view: View) -> View:
    """``view`` with every completion its signals owe and the trace does not show, each named in
    ``premises``.

    ``tcgen05.wait`` and some bulk-store waits are plain instructions, so their absence from the
    trace proves nothing. A proxy fence is the channel's to emit (``fences.Rule.visible``), so it is
    assumed only where the trace does not show the access or the signal, or ``unchecked("fence")``
    opts the access out.
    """
    everything = {e for side in SIDES for e in view.effects(side)}
    premises: dict[str, None] = {}
    roles = []
    for role in view.roles:
        ops: list[Op] = []
        for op in role.ops:
            if op.kind == "close":
                since = [(k, o) for k, o in enumerate(ops) if o.kind == "use" and o.handle is op.handle]
                for kind in _owed({o.effect for _, o in since}, everything):
                    owing = [(k, o) for k, o in since if kind in _owed({o.effect}, everything)]
                    if kind == "smem_async" and not (op.unseen or all(o.unseen for _, o in owing)):
                        continue
                    last = max(k for k, _ in owing)
                    if not any(_completes(o, kind) for o in ops[last + 1 :]):
                        what, texts = HAND_FENCES[kind]
                        premises[f"{role.name} runs {what} before its signal at {op.site}"] = None
                        ops += [Op("fence", site=op.site, where=op.where, fence=t) for t in texts]
            ops.append(op)
        roles.append(replace(role, ops=ops))
    return replace(view, roles=roles, premises=(*view.premises, *premises))


def _owed(mine: set[Effect], theirs: set[Effect]) -> list[str]:
    """Completions owed before ``mine`` can be followed by ``theirs``, in ``FENCE_KINDS`` order."""

    def on(effects, storage):
        return [fences.Access(e.agent, e.write) for e in effects if e.storage == storage]

    kinds = {
        k for storage in ("smem", "tmem") for k in fences.required(storage, on(mine, storage), on(theirs, storage))
    }
    return [*(k for k in fences.FENCE_KINDS if k in kinds), *([BULK_WAIT] if BULK_READ in mine else [])]


def _completes(op: Op, kind: str) -> bool:
    if op.kind != "fence":
        return False
    if kind == BULK_WAIT:
        return op.fence.startswith(".bulkWait")
    # A wait::st may complete a load that a later store followed; the checker decides.
    return op.fence == FENCES[kind] or (kind == "tmem_load" and op.fence == FENCES["tmem_store"])


# Checking


def check_kernel(kernel) -> Report:
    """Have Lean decide every channel of ``kernel``."""
    return check(certify(kernel))


def check(cert: Certificate) -> Report:
    """Have Lean decide every channel of ``cert``, with the hand fences it misses and the hardware
    assumptions it needs named as premises."""
    final = assume_policies([assume_hand_fences(v) for v in cert.views])
    failed = decide(final)
    faults = explain([v for v in final if v.name in failed])
    verdicts = {}
    for name in dict.fromkeys(v.channel for v in final):
        slots = [v for v in final if v.channel == name]
        premises = [p for v in slots for p in v.assumed]
        status: Status = "conditional" if premises else "proved"
        if any(v.name in failed for v in slots):
            status, premises = "refused", [f for v in slots for f in faults.get(v.name, ())]
        storages = dict.fromkeys(s for v in slots for s in v.storages)
        verdicts[name] = Verdict(name, status, tuple(dict.fromkeys(premises)), tuple(storages))
    kept = [v for v in final if verdicts[v.channel].status != "refused"]
    verdicts |= {name: Verdict(name, "uncovered", (why,)) for name, why in cert.uncovered.items()}
    return Report(cert.kernel, verdicts, cert.boundaries, _emit(cert, kept))


def _emit(cert: Certificate, views: list[View]) -> str:
    notes = [f"`{v.name}` is conditional: {'; '.join(v.assumed)}." for v in views if v.assumed]
    notes += [f"Channel `{name}` is uncovered: {why}." for name, why in cert.uncovered.items()]
    doc = "\n".join(
        [f"/-! Channel certificates of `{cert.kernel}`, emitted by `attn_gym/warpdrive/certify.py`.", *notes]
    )
    return f"import Warpdrive.Cert.Proof\n\n{doc} -/\n{_module(views)}"


def _module(views: list[View]) -> str:
    body = "\n".join(f"{v.lean()}{v.theorem()}\n" for v in views)
    return f"namespace Warpdrive.Cert.Traced\n\n{body}\nend Warpdrive.Cert.Traced\n"


def decide(views: list[View]) -> set[str]:
    """Names of the views whose theorem Lean refused."""
    source = f"import Warpdrive.Cert.Proof\n{_module(views)}"
    theorems = {n: v.name for v in views for n, line in enumerate(source.splitlines(), 1) if line == v.theorem()}
    failed = set()
    for msg in _lean(source):
        if msg["severity"] == "error":
            name = theorems.get(msg["pos"]["line"])
            if name is None or "is false" not in msg["data"]:  # e.g. a resource limit
                raise CertificateError(f"Lean rejected the certificate's data: {msg['data']}")
            failed.add(name)
    return failed


def evaluate(views: list[View], term: str) -> list:
    """The value of ``{view}.view.{term}`` for each view: diagnostics and searches, which prove nothing."""
    if not views:
        return []
    data = "\n".join(v.lean() for v in views)
    evals = "\n".join(f"#eval {v.name}.view.{term}" for v in views)
    messages = _lean(
        f"import Warpdrive.Cert.Explain\nnamespace Warpdrive.Cert.Traced\n{data}{evals}\nend Warpdrive.Cert.Traced\n"
    )
    if [m["severity"] for m in messages] != ["information"] * len(views):
        raise CertificateError(f"Lean did not evaluate every view: {messages}")
    return [json.loads(m["data"]) for m in messages]


def assume_policies(views: list[View]) -> list[View]:
    """``views`` with the fewest hardware assumptions each checks under, or all of them if it never does."""
    found = evaluate(views, "policy.flags")
    return [replace(v, policy=tuple(flags)) for v, flags in zip(views, found, strict=True)]


def explain(views: list[View]) -> dict[str, list[str]]:
    """What the checker refuses in each view under every assumption, for messages only."""
    found = evaluate(views, "explain .all")
    return {v.name: [_fault(v, *line.split("|", 2)) for line in lines] for v, lines in zip(views, found, strict=True)}


def _fault(view: View, role: str, op: str, text: str) -> str:
    if role == "-":
        return text
    r = view.roles[int(role)]
    if op == "-":
        return f"{r.name}: {text}"
    at = r.ops[int(op)]
    owing = f", still owing {text}" if at.kind == "close" and text else ""
    return f"{r.name}: {at.describe()} at {at.site}{owing}"


@functools.cache
def _lake() -> str:
    """The ``lake`` to run, once the contract it will import is known to be built."""
    if not (PACKAGE / "lakefile.toml").is_file():
        raise CertificateError(f"no Lean package at {PACKAGE}: certificates need a source checkout")
    lake = shutil.which("lake") or str(Path.home() / ".elan" / "bin" / "lake")
    if not Path(lake).is_file():
        raise CertificateError("lake is not installed (https://github.com/leanprover/elan)")
    if _run([lake, "build", "--no-build", "+Warpdrive.Cert.Explain"]).returncode:
        raise CertificateError("the Lean contract is missing or stale: run `lake build` in formal/warpdrive")
    return lake


def _run(command: list[str], source: str = "") -> subprocess.CompletedProcess:
    try:
        return subprocess.run(
            command, cwd=PACKAGE, input=source, text=True, capture_output=True, timeout=LEAN_TIMEOUT_S, check=False
        )
    except subprocess.TimeoutExpired as exc:
        raise CertificateError(f"{' '.join(command)} ran for more than {LEAN_TIMEOUT_S} s") from exc


def _lean(source: str) -> list[dict]:
    """Lean's messages about ``source``. Silence means proved, so a last command shows it read it all."""
    lean = _run([_lake(), "env", "lean", "--json", "--stdin"], f'{source}\n#eval "{_END}"\n')
    try:
        messages = [json.loads(line) for line in lean.stdout.splitlines()]
    except json.JSONDecodeError as exc:
        raise CertificateError(f"unexpected Lean output: {lean.stdout[-2000:]}{lean.stderr[-2000:]}") from exc
    if not messages or messages.pop()["data"] != f'"{_END}"':
        raise CertificateError(f"Lean stopped early (status {lean.returncode}): {lean.stderr[-2000:]}")
    return messages
