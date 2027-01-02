"""Channels (rings and fixed slots), turnstiles, and their device-side ends and handles.

By default a channel has a full/empty mbarrier pair per stage or slot. ``empty=False`` keeps
only full. Each signalling side names how it signals, which fixes the arrivals its barrier expects:

* ``Tma(tx_bytes, multicast=...)``: one elected ``arrive.expect_tx``; the TMA engine completes
  the phase.
* ``Umma``: one elected ``tcgen05.commit``, which completes once every prior MMA of the issuing
  thread has finished.
* ``Threads``: every thread of every role instance bound to the slot arrives.
* ``Warps``: every thread of those instances signals, but each warp syncs (``__syncwarp``) and
  one elected lane arrives: one arrival per warp.
* ``CpAsync`` (producer only): every thread of those instances commits, and the hardware arrives for
  it once its ``cp.async`` copies land.

The layer derives each slot's arrival count from the role instances bound to it, so a channel
with several consumer roles (fan-out) has a join barrier that completes only after all of them
release. A ``Tma`` or ``Umma`` side signals once, so it binds to one single-warp role, the warp
that issues the copies or MMAs; round-robin and exclusive sides (below) bind several such roles,
one signalling per epoch. ``Channel(override={...})`` replaces any derived value. ``Barriers``
reserves mbarriers that user code drives directly, and ``external="consumer"`` (or
``"producer"``) leaves one side of a channel to raw code.

A joining consumer side may give each role its own mechanism, ``{"mma": Umma, "cuda": Threads}``:
the dict names the consumer roles, and each role's instances signal and fence with their own
mechanism, so the count sums 1 for the MMA warp and every thread of the ``cuda`` role.

Each side shares the channel's epochs among its role instances through
``producer_sharing=``/``consumer_sharing=``:

* ``JOIN`` (the default): every instance takes every epoch it is bound to, and the counts sum.
* ``ROUND_ROBIN`` (``Ring`` only, either side): the instances take the epochs in turn. With
  ``k`` instances, instance ``j`` takes epochs ``j, j + k, j + 2k, ...``, and each epoch counts
  one instance's contribution. On an mbarrier ring ``k`` must divide the stage count: a parity
  wait is only exact when the waiter itself saw the stage's previous epoch, and with
  ``n % k != 0`` another instance did.
* ``RoundRobin("a", "b", ...)`` (CTA-local mbarrier ``Ring`` only): the named roles take
  epochs in the given order, one role per epoch; every other bound instance joins every epoch.
  Each named role must have one instance, with the same width and arrival contribution as the
  other members. As above, the number of members must divide the stage count.
* ``EXCLUSIVE`` (consumers of a ``Ring`` only): each epoch belongs to exactly one of the
  declared ``consumer_roles``, which waits and releases it; the other consumers ``skip()`` it,
  advancing their end without waiting or arriving. Each epoch counts one consumer's
  contribution. Which consumer owns which epoch is the author's protocol. The layer checks the
  topology (CTA-local, one producer, equal contributions unless ``override`` sets
  ``empty_counts``) and, when every wait and skip is static, that each epoch has one owner. A
  wait is exact only if the waiter's previous wait was at most one ring lap earlier; otherwise
  the author must order it after the stage's previous epoch (FA4's decode uses two named
  barriers; see ``docs/warpdrive/channels.md``). Round-robin sides get the same ownership
  check: instance ``j`` of ``k`` is an owner that skips ``k - 1`` epochs after each of its own.

``sync="named"`` (``Threads`` on both sides) makes each slot a pair of CTA named barriers
(unaligned ``bar.sync``/``bar.arrive``) instead of mbarriers. A named barrier has no phase: it
completes when all producer and consumer threads have arrived, so its count is their sum. Every
consumer instance arrives once on its slots' empty barriers at role start, the equivalent of an
mbarrier ring starting empty. IDs are allocated from 15 down; see
``WarpSpecialized.named_barrier_ids``.

A named barrier cannot tell two instances apart. If round-robin instances share a stage's
barrier (``n % k != 0``, e.g. a one-stage mailbox two warpgroups write in turn), their threads
could complete it together without the other side. Such a channel names a ``Turnstile`` over
those instances (``turnstile="mufu"``) and acquires/waits only while holding the turn, which is
checked at trace time.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import cutlass
from cutlass import Int32, cute, pipeline
from cutlass._mlir import ir
from cutlass._mlir.dialects import nvvm as _nvvm
from cutlass._mlir.dialects import scf
from cutlass.cutlass_dsl import if_generate

from attn_gym.warpdrive.cluster import (
    ALL,
    MULTICAST_MODES,
    SCOPE_OVERRIDES,
    rank_in,
    rank_value,
)
from attn_gym.warpdrive.compat import NATIVE_MULTI_ADVANCE, mbarrier_arrive, mbarrier_try_wait, mbarrier_wait
from attn_gym.warpdrive.fences import FENCE_KINDS, derived_fences
from attn_gym.warpdrive.protocol import (
    FENCE_SKIPS,
    Lifetime,
    Lineage,
    ProtocolError,
    current_block,
    fence_skip,
    parent_block,
    user_site,
)
from attn_gym.warpdrive.storage import SmemBuffer, StageView, project, stage_extent
from attn_gym.warpdrive.thread_sync import after_sync, before_sync
from attn_gym.warpdrive.tma import TmaUse, stage_closed
from attn_gym.warpdrive.tracing import wait_range


@dataclass(frozen=True)
class Tma:
    """Producer side filled by TMA, with at most ``tx_bytes`` per stage: the bytes landing in each
    producing CTA's SMEM. A stage arms all of them unless its ``acquire(bytes=n)`` says fewer.

    ``multicast``: the cluster modes ("m", "n", or both, as a string or tuple) along which the
    copies are multicast (``Cluster.multicast``). A copy multicast along N lands in every CTA
    with this CTA's coordinates except along N, and the consumers there must also release this
    CTA's stage; the layer derives that from the declaration.
    """

    tx_bytes: int
    multicast: tuple[str, ...] | str = ()

    def __post_init__(self):
        if type(self.tx_bytes) is not int or self.tx_bytes <= 0:
            raise ValueError(f"Tma.tx_bytes must be a positive int, got {self.tx_bytes!r}")
        modes = self.multicast
        if not isinstance(modes, (str, tuple, list)) or any(m not in MULTICAST_MODES for m in modes):
            raise ValueError(f"Tma.multicast must name cluster modes from {MULTICAST_MODES}, got {modes!r}")
        object.__setattr__(self, "multicast", tuple(sorted(set(modes))))


class Umma:
    """Side signalled by one elected ``tcgen05.commit``.

    A declared fence acts per thread, so every thread runs it, then the warp's ``bar.warp.sync``
    orders the lanes' fenced accesses before the elected commit, as for ``Warps``.
    """


class Threads:
    """Side signalled by ``mbarrier.arrive`` from every thread of the bound role instances."""


class Warps:
    """Side signalled by one elected ``mbarrier.arrive`` per warp of the bound role instances.

    Every thread still reaches the signal, as with ``Threads``: it runs the side's fence, then
    the warp's ``bar.warp.sync``, which orders the memory accesses of the participating lanes
    before the elected lane's arrive (PTX ISA, ``bar.warp.sync``). The arrival thus publishes
    the whole warp's work. The count is warps, not threads: one shared-memory arrival per
    warp instead of 32; FA4 and CUTLASS pipelines signal this way.
    """


class CpAsync:
    """Producer side filled by non-bulk ``cp.async``: ``commit()`` is one hardware arrival per thread of the
    bound role instances (``cp.async.mbarrier.arrive.noinc``), made once every ``cp.async`` the thread
    issued before it lands.

    The thread does not wait, so the stage must hold nothing else: PTX gives this arrival no release
    semantics for ordinary stores, and leaves no point after the copies land where the thread could
    run a fence. That rules out a commit fence and an ``Umma`` consumer. The instruction reaches only this
    CTA's barriers, so producers and consumers share a CTA.
    """


_NO_ASYNC_READER = (
    "An MMA or a TMA store reads SMEM through the async proxy, which needs a fence.proxy.async after the copies "
    "land, when the copying thread has moved on; whether another thread's fence covers them is an open question "
    "to NVIDIA (P20). Use a Threads or Warps producer that runs cp_async_commit_group() and "
    "cp_async_wait_group(0) in every lane before it commits, with commit_fence='smem_async' (derived for an Umma "
    "consumer when the channel has a buffer=)"
)

# Sides signalled by every thread, or by one lane per warp, of the bound role instances.
THREAD_SIDES = (Threads, Warps, CpAsync)


def arrivals(mech, threads: int) -> int:
    if mech is Threads or mech is CpAsync:
        return threads
    return threads // 32 if mech is Warps else 1


def _fence(kinds: tuple[str, ...]):
    """Emit the side's fences, in declaration order, before its managed signal."""
    for kind in kinds:
        match kind:
            case "tmem_store":  # tcgen05.st -> tcgen05.mma reads TMEM
                cute.arch.fence_view_async_tmem_store()
            case "tmem_load":  # finish tcgen05.ld before MMA overwrites its columns
                cute.arch.fence_view_async_tmem_load()
            case "smem_async":  # st.shared -> TMA store / UMMA reads SMEM (async proxy)
                cute.arch.fence_view_async_shared()
            case _:
                raise ValueError(f"unknown fence kind {kind!r}")


def _fences(side: str, value) -> tuple[str, ...]:
    """Normalize ``commit_fence``/``release_fence``: None -> (), a kind -> (kind,), and an
    ordered tuple of distinct kinds (possibly empty) as is."""
    if value is None:
        return ()
    kinds = (value,) if isinstance(value, str) else value
    if not isinstance(kinds, tuple) or any(k not in FENCE_KINDS for k in kinds) or len(set(kinds)) != len(kinds):
        raise ValueError(
            f"{side} must be None, one of {FENCE_KINDS}, or an ordered tuple of distinct kinds, got {value!r}"
        )
    return kinds


class Sharing(Enum):
    """How the role instances on one side of a ``Ring`` share its epochs.

    ``JOIN``: every instance takes every epoch it is bound to, and an epoch's count sums their
    contributions (a fan-out join). ``ROUND_ROBIN``: instance ``j`` of ``k``, in binding order,
    takes epochs ``j, j + k, ...``; the count is one instance's. ``EXCLUSIVE`` (consumers only):
    one of ``consumer_roles`` owns each epoch and the others ``skip()`` it; the count is one
    consumer's.
    """

    JOIN = "join"
    ROUND_ROBIN = "round_robin"
    EXCLUSIVE = "exclusive"


@dataclass(frozen=True)
class RoundRobin:
    """Ordered roles taking turns on one side of an mbarrier ring; other roles join each epoch."""

    roles: tuple[str, ...]

    def __init__(self, *roles: str):
        if (
            len(roles) < 2
            or any(not isinstance(role, str) or not role for role in roles)
            or len(set(roles)) != len(roles)
        ):
            raise ValueError(f"RoundRobin needs at least two distinct nonempty role names, got {roles!r}")
        object.__setattr__(self, "roles", roles)


SYNC_KINDS = ("mbarrier", "named")
WAIT_KINDS = ("suspend", "spin", "spin_loop")
SIDES = ("producer", "consumer")
SIDE_COUNTS = {"producer": "full_counts", "consumer": "empty_counts"}  # each side's override key


@dataclass
class Channel:
    """Shared declaration for ``Ring`` and ``Slots``.

    ``empty=False``: a one-way channel. Acquire advances without waiting; release runs the
    local fences but sends no signal. The author must order the next write and prevent phase
    laps through another handoff. Requires mbarriers, a managed consumer and no TMA or CpAsync
    producer. Only pair-local Umma -> Threads/Warps publications may cross CTAs. There is no
    producer probe, tail or span on either side.

    ``producer_role``/``consumer_roles``: optional names of the roles allowed on each side,
    checked against the role annotations.

    ``producer`` is ``Threads``, ``Warps``, ``CpAsync``, ``Umma`` or ``Tma(bytes)``.

    ``consumer`` may be a ``{role: mechanism}`` dict (``Threads``, ``Warps`` or ``Umma``) for a
    consumer side whose roles signal differently, e.g. an MMA warp and CUDA threads
    that both read each stage. The keys are the consumer roles (``consumer_roles`` is implied)
    and each must bind a consumer end. Each instance contributes its own role's arrivals and
    signals with its own mechanism; ``release_fence`` (derived or declared) applies to the
    ``Threads``/``Warps`` roles, and ``Umma`` roles, which read through the async proxy, emit
    none. The side must be CTA-local and use mbarriers, with ``Sharing.JOIN`` or a named
    ``RoundRobin`` group. Each ``Umma`` role is a single-warp, single-instance role.

    ``buffer=`` binds one ``SmemBuffer`` or a ``{name: SmemBuffer}`` dict from the kernel's
    ``SmemPlan``. ``handle.data`` selects the local stage and ``handle.view(name)`` a registered
    partition (``storage.py``). Omit it for a synchronization-only channel.

    ``commit_fence``/``release_fence`` order the producer's/consumer's accesses before signalling:
    ``"tmem_store"`` completes TMEM stores; ``"tmem_load"`` completes TMEM loads before the other
    side's MMA overwrites their columns; ``"smem_async"`` orders generic SMEM accesses before
    async-proxy reads or writes. An ordered tuple combines kinds. Each managed arrival emits
    exactly those fences in order.

    ``commit_fence`` defaults to ``"smem_async"`` on a ``Threads``/``Warps`` -> ``Umma`` channel
    with a bound SMEM buffer. Each writing thread must fence its generic stores before arrival:
    tcgen05.mma reads through the async proxy (PTX ISA, tcgen05 "Shared Memory Accesses").
    Use ``commit_fence=()`` only if producers make no generic writes to that storage or
    fence them by hand. Without SMEM storage, no commit fence is derived.

    ``release_fence`` defaults to ``"smem_async"`` on a ``Tma``-filled channel released by
    ``Threads`` or ``Warps``. Those threads may read the stage with generic loads, and the next
    fill writes it through the async proxy, a write the read could otherwise observe (PTX ISA,
    Memory Consistency Model: Proxies and the causality axiom). Each reading thread fences
    before it arrives. ``release_fence=()`` declares that the consumers made no generic access
    to what the producer fills (they only issued TMA stores or MMAs from it, or fenced
    themselves); ``describe()`` prints any value that replaces either default.

    ``remote_scope``: memory scope of cross-CTA arrivals and waits on a pair/cluster-scoped
    channel's barriers. ``"cta"`` only counts arrivals: right for TMEM/TMA/MMA handoffs ordered
    by their own completion mechanisms (such as ``Tma -> Umma``). ``"cluster"`` pairs
    cluster-scope remote releases (``mbarrier.arrive.release.cluster.shared::cluster``; local
    arrivals stay CTA-scoped) with cluster-scope acquire waits
    (``mbarrier.try_wait.parity.acquire.cluster.shared::cta``). Unlike PTX ISA 9.5
    §9.7.15.16.19 Example 4, mixed local/remote arrivals rely on the hardware assumption
    in docs/warpdrive/clusters.md. Multicast ``Tma -> Threads/Warps`` and buffered thread
    producers with both ``Umma`` and thread consumers derive ``"cluster"``. Buffered
    ``Threads/Warps -> Umma`` channels derive ``"cluster_smem"``: relaxed cluster arrivals and
    waits paired with restricted fences (PTX §9.7.15.4) publish only the signalling CTA's shared
    memory on FULL. EMPTY waits for MMA completion at CTA scope. Other channels default to
    ``"cta"``. Use ``"cluster"`` for global memory or peer writes outside the
    signaller's local SMEM. No scope turns a local SMEM view into a peer address.

    ``override``: replace derived values of the channel's ``cluster.Scope``. The user value
    wins, and ``describe()`` prints it next to the derived one, flagging differences. Keys:
    ``full_counts``/``empty_counts`` (an int, a per-slot list, or ``{cta rank: list}``),
    ``tx`` (bytes armed per full barrier), ``full_mask``/``empty_mask`` (``tcgen05.commit``
    multicast masks). For example, a consumer that releases each stage with one raw arrival
    needs ``empty_counts=1`` and closes with ``handle.release(signal=False)``; per-warp
    elected releases are the ``Warps`` mechanism (``docs/warpdrive/dropping-down.md``).

    The module docstring describes ``producer_sharing``/``consumer_sharing`` (a ``Sharing`` or
    ``RoundRobin``) and ``sync``. A named channel takes no override and must stay CTA-local; after
    collection, ``full_barriers``/``empty_barriers`` hold its ``NamedBarrier`` per slot.

    ``wait``: how this channel's blocking acquires, waits, span begins and previews poll their
    mbarrier. ``"suspend"`` (the default) is CuTeDSL's ``mbarrier.try_wait.parity`` with a
    suspend-time hint, which ptxas lowers to a ``NANOSLEEP.SYNCS`` fallback; ``"spin"`` retries
    a hint-less ``try_wait`` with a peeled first probe. ``"spin_loop"`` keeps that same probe
    inside the loop (one static site instead of two). Spinning can shorten a
    serial handoff chain whose waits are usually satisfied quickly, but it competes for issue
    slots with co-resident warps, so measure per channel. Probes and named channels are
    unaffected; producer tails always spin.

    ``external``: ``"producer"`` or ``"consumer"`` when raw code (a raw role, or kernel code)
    drives that side through ``WarpSpecialized.barrier_ptr``. No role binds that side, so
    ``override`` must give its counts (``full_counts`` for an external producer,
    ``empty_counts`` for an external consumer; ``derived_scope`` has 0 there), and it takes no
    role names or fences. The layer checks nothing the external side does. The channel stays
    CTA-local: no TMA multicast, and one placement for the managed side's roles.
    """

    n: int
    producer: object = Threads
    consumer: object = Threads
    producer_role: str | None = None
    consumer_roles: tuple[str, ...] | None = None
    buffer: SmemBuffer | dict | None = None
    commit_fence: str | tuple[str, ...] | None = None
    release_fence: str | tuple[str, ...] | None = None
    remote_scope: str | None = None
    override: dict | None = None
    producer_sharing: Sharing | RoundRobin = Sharing.JOIN
    consumer_sharing: Sharing | RoundRobin = Sharing.JOIN
    sync: str = "mbarrier"
    turnstile: str | None = None
    external: str | None = None
    wait: str = "suspend"
    empty: bool = field(default=True, kw_only=True)
    name: str = field(default="", init=False)
    fixed: bool = field(default=False, init=False)
    producers: list = field(default_factory=list, init=False)  # (RoleInstance, slot | None)
    consumers: list = field(default_factory=list, init=False)
    owner: object = field(default=None, init=False, repr=False, compare=False)
    # Derived by the layer from the kernel's cluster and role placement (cluster.derive_scope);
    # ``scope`` has the overrides applied, ``derived_scope`` does not.
    scope: object = field(default=None, init=False, repr=False)
    derived_scope: object = field(default=None, init=False, repr=False)
    cluster: object = field(default=None, init=False, repr=False)
    derived_remote_scope: str = field(default="cta", init=False, repr=False)
    remote_scope_overridden: bool = field(default=False, init=False, repr=False)
    derived_commit_fence: tuple = field(default=(), init=False, repr=False)
    commit_fence_overridden: bool = field(default=False, init=False, repr=False)
    derived_release_fence: tuple = field(default=(), init=False, repr=False)
    release_fence_overridden: bool = field(default=False, init=False, repr=False)
    # Layer-owned channels (the scheduler's rings) publish without TMA copies.
    internal: bool = field(default=False, init=False, repr=False)
    # Per-CTA local channel whose roles differ by rank (the clustered local work ring).
    local_only: bool = field(default=False, init=False, repr=False)
    # ``buffer`` normalized to {name: SmemBuffer}; a single buffer is keyed by its plan name.
    buffers: dict = field(default_factory=dict, init=False, repr=False)
    # sync="named": a NamedBarrier per slot for each side, allocated by the kernel.
    full_barriers: tuple = field(default=(), init=False, repr=False)
    empty_barriers: tuple = field(default=(), init=False, repr=False)

    def __post_init__(self):
        if type(self.n) is not int:
            raise ValueError(f"channel stages must be a positive int, got {self.n!r}")
        if self.n <= 0:
            raise ValueError("channels need at least one stage")
        if isinstance(self.producer, dict):
            raise ValueError(  # noqa: TRY004 (an invalid channel setting, like the rest)
                "per-role mechanisms are consumer-only: a producer side takes one mechanism"
            )
        for side in SIDES:
            for mech in self.mechanisms(side):
                if mech not in (*THREAD_SIDES, Umma) and not isinstance(mech, Tma):
                    raise ValueError(
                        f"channel {side} mechanism must be Threads, Warps, CpAsync, Umma, or Tma(bytes), got {mech!r}"
                    )
        if any(isinstance(mech, Tma) for mech in self.mechanisms("consumer")):
            raise ValueError("TMA is a producer mechanism")
        if CpAsync in self.mechanisms("consumer"):
            raise ValueError("CpAsync is a producer mechanism")
        if self.producer is CpAsync and Umma in self.mechanisms("consumer"):
            raise ValueError(f"CpAsync -> Umma is not supported. {_NO_ASYNC_READER}")
        self.commit_fence_overridden = self.commit_fence is not None
        self.commit_fence = _fences("commit_fence", self.commit_fence)
        self.release_fence_overridden = self.release_fence is not None
        self.release_fence = _fences("release_fence", self.release_fence)
        if self.per_role and self.release_fence and set(self.consumer.values()) == {Umma}:
            raise ValueError(
                "release_fence applies to the Threads/Warps roles of a per-role consumer, and this one has none"
            )
        if isinstance(self.producer, Tma) and self.commit_fence:
            raise ValueError("TMA producers do not arrive, so they have no commit to fence")
        if self.producer is CpAsync and self.commit_fence:
            raise ValueError("CpAsync commits before its copies land, so a commit fence could not cover them")
        if self.remote_scope not in (None, "cta", "cluster", "cluster_smem"):
            raise ValueError(f"remote_scope must be 'cta', 'cluster' or 'cluster_smem', got {self.remote_scope!r}")
        if self.buffer is not None:
            named = {self.buffer.name: self.buffer} if isinstance(self.buffer, SmemBuffer) else self.buffer
            if (
                not isinstance(named, dict)
                or not named
                or any(not isinstance(k, str) or not isinstance(v, SmemBuffer) for k, v in named.items())
            ):
                raise ValueError(
                    f"channel buffer must be a SmemBuffer or a non-empty {{name: SmemBuffer}} dict, got {self.buffer!r}"
                )
            self.buffers = dict(named)
        for side in SIDES:
            sharing = self.sharing(side)
            if not isinstance(sharing, (Sharing, RoundRobin)):
                raise ValueError(  # noqa: TRY004 (an invalid channel setting, like the rest)
                    f"{side}_sharing must be a Sharing (JOIN, ROUND_ROBIN, EXCLUSIVE) or "
                    f"RoundRobin(...), got {sharing!r}"
                )
            if isinstance(sharing, RoundRobin):
                if self.named:
                    raise ValueError(f"{side}_sharing=RoundRobin(...) needs an mbarrier ring, not sync='named'")
                if isinstance(self.producer, Tma) and self.producer.multicast:
                    raise ValueError(f"{side}_sharing=RoundRobin(...) needs CTA-local TMA without multicast")
                if {"full_mask", "empty_mask"}.intersection(self.override or {}):
                    raise ValueError(
                        f"{side}_sharing=RoundRobin(...) is CTA-local; multicast mask overrides are not supported"
                    )
        if type(self.empty) is not bool:
            raise ValueError(f"empty must be a bool, got {self.empty!r}")
        if not self.empty:
            if self.named or self.external == "consumer" or isinstance(self.producer, Tma) or self.producer is CpAsync:
                raise ValueError("empty=False needs a managed consumer and thread or Umma mbarrier publication")
            if {"empty_counts", "empty_mask"}.intersection(self.override or {}):
                raise ValueError("empty=False has no EMPTY counts or mask to override")
        if self.sync not in SYNC_KINDS:
            raise ValueError(f"channel sync must be one of {SYNC_KINDS}, got {self.sync!r}")
        if self.wait not in WAIT_KINDS:
            raise ValueError(f"channel wait must be one of {WAIT_KINDS}, got {self.wait!r}")
        if self.wait != "suspend" and self.sync == "named":
            raise ValueError(f"wait={self.wait!r} selects an mbarrier wait; named channels have none")
        if self.per_role:
            self._check_per_role()
        if self.turnstile is not None and not (self.named and self.rotates):
            raise ValueError(
                "turnstile= serializes round-robin instances of a named channel: it needs "
                "sync='named' and a Sharing.ROUND_ROBIN side"
            )
        if self.producer_sharing is Sharing.EXCLUSIVE:
            raise ValueError(
                "producer_sharing=Sharing.EXCLUSIVE is not supported: only consumer ends skip() "
                "epochs; producer instances taking turns use Sharing.ROUND_ROBIN"
            )
        if self.exclusive:
            if self.named:
                raise ValueError(
                    "consumer_sharing=Sharing.EXCLUSIVE needs an mbarrier ring: exclusive "
                    "consumers skip epochs by phase, and a named barrier has no phase"
                )
            if self.producer_sharing is not Sharing.JOIN:
                raise ValueError(
                    "consumer_sharing=Sharing.EXCLUSIVE needs one producer filling every epoch "
                    "in order; producer_sharing must be Sharing.JOIN"
                )
            if not self.consumer_roles:
                raise ValueError(
                    "consumer_sharing=Sharing.EXCLUSIVE needs consumer_roles=(...) naming the "
                    "roles that take the epochs"
                )
        if self.external is not None:
            if self.external not in SIDES:
                raise ValueError(f"external must be 'producer' or 'consumer', got {self.external!r}")
            if self.named:
                raise ValueError(
                    f"external={self.external!r} needs an mbarrier channel: raw code drives the "
                    "side through barrier pointers, which a named-barrier channel has none of"
                )
            if self.owned_epochs:
                raise ValueError(
                    f"external={self.external!r} takes Sharing.JOIN on both sides: the layer "
                    "cannot share epochs with raw code"
                )
            if isinstance(self.producer, Tma) and self.producer.multicast:
                raise ValueError(
                    f"external={self.external!r} needs a CTA-local channel: raw code drives the "
                    "external side in each CTA, so its TMA copies take no multicast"
                )
            settings = {
                "producer": ("producer_role", "commit_fence"),
                "consumer": ("consumer_roles", "release_fence"),
            }[self.external]
            unused = [key for key in settings if getattr(self, key)]
            if unused:
                raise ValueError(
                    f"external={self.external!r} takes no {' or '.join(unused)}: no role binds "
                    "that side, and raw code fences and signals it itself"
                )
            if self.external_counts not in (self.override or {}):
                raise ValueError(
                    f"external={self.external!r} needs override={{{self.external_counts!r}: "
                    "...}: no role binds that side, so nothing derives its count"
                )
        if self.named:
            if self.producer is not Threads or self.consumer is not Threads:
                raise ValueError("a named-barrier channel counts threads: both sides must be Threads (not Warps)")
            if self.override:
                raise ValueError(
                    "a named-barrier channel takes no override: its count is the producer and "
                    "consumer threads of each slot"
                )
        unknown = set(self.override or {}) - set(SCOPE_OVERRIDES)
        if unknown:
            raise ValueError(f"unknown override keys {sorted(unknown)}; one of {SCOPE_OVERRIDES}")
        self.derived_commit_fence, self.derived_release_fence = derived_fences(self)
        # Peer writers publish both CTAs' operands to the MMA issuer. The lane-local
        # proxy fence cannot replace a cluster release/acquire across that handoff.
        multicast = isinstance(self.producer, Tma) and self.producer.multicast
        mma_only = self.producer in (Threads, Warps) and set(self.mechanisms("consumer")) == {Umma}
        if self.remote_scope == "cluster_smem" and not mma_only:
            raise ValueError("remote_scope='cluster_smem' requires Threads/Warps -> Umma")
        if self.derived_commit_fence:
            self.derived_remote_scope = "cluster_smem" if mma_only else "cluster"
        elif multicast and self.derived_release_fence:
            self.derived_remote_scope = "cluster"
        self.remote_scope_overridden = self.remote_scope is not None
        if self.remote_scope is None:
            self.remote_scope = self.derived_remote_scope
        if not self.release_fence_overridden:
            self.release_fence = self.derived_release_fence
        if not self.commit_fence_overridden:
            self.commit_fence = self.derived_commit_fence

    def _check_per_role(self):
        """Check a ``{role: mechanism}`` consumer and set ``consumer_roles`` to its keys."""
        roles = self.consumer
        if not roles or any(not isinstance(k, str) for k in roles):
            raise ValueError(f"a per-role consumer must be a non-empty {{role name: mechanism}} dict, got {roles!r}")
        if self.consumer_roles is not None:
            raise ValueError("a per-role consumer dict names the consumer roles itself; drop consumer_roles=")
        if self.consumer_sharing is not Sharing.JOIN and not isinstance(self.consumer_sharing, RoundRobin):
            raise ValueError(
                f"per-role consumer mechanisms need consumer_sharing=Sharing.JOIN or "
                f"RoundRobin(...), got {self.consumer_sharing}"
            )
        if self.sync != "mbarrier":
            raise ValueError(
                "per-role consumer mechanisms need an mbarrier channel: a named barrier counts threads on both sides"
            )
        if self.external == "consumer":
            raise ValueError("external='consumer' takes no consumer mechanisms: raw code signals")
        if isinstance(self.producer, Tma) and self.producer.multicast:
            raise ValueError(
                "per-role consumer mechanisms are CTA-local only: the producer's TMA copies take no multicast"
            )
        self.consumer_roles = tuple(roles)

    @property
    def per_role(self) -> bool:
        """The consumer side gives each role its own mechanism (``{role: mechanism}``)."""
        return isinstance(self.consumer, dict)

    def mechanisms(self, side: str) -> tuple:
        """The distinct mechanisms declared on ``side``."""
        mech = self.producer if side == "producer" else self.consumer
        return tuple(dict.fromkeys(mech.values())) if isinstance(mech, dict) else (mech,)

    def mechanism(self, side: str, role: str):
        """The mechanism instances of ``role`` signal ``side`` with."""
        mech = self.producer if side == "producer" else self.consumer
        return mech[role] if isinstance(mech, dict) else mech

    def fences(self, side: str, role: str) -> tuple[str, ...]:
        """The fences ``role``'s managed signal on ``side`` emits.

        ``Umma`` roles of a per-role consumer read through the async proxy and emit none;
        ``release_fence`` is the thread roles'.
        """
        if side == "producer":
            return self.commit_fence
        if self.per_role and self.consumer[role] is Umma:
            return ()
        return self.release_fence

    @property
    def named(self) -> bool:
        return self.sync == "named"

    @property
    def external_counts(self) -> str | None:
        """The ``override`` key that gives the external side's counts."""
        return SIDE_COUNTS.get(self.external)

    @property
    def checks_tma(self) -> bool:
        """A TMA producer the layer runs and whose copies it checks (``tma.py``)."""
        return isinstance(self.producer, Tma) and not self.internal and self.external != "producer"

    def bound(self, side: str) -> list:
        """Bound ``(role instance, slot)`` pairs on ``side`` ('producer' or 'consumer')."""
        return self.producers if side == "producer" else self.consumers

    def sharing(self, side: str) -> Sharing | RoundRobin:
        return self.producer_sharing if side == "producer" else self.consumer_sharing

    @property
    def exclusive(self) -> bool:
        return self.consumer_sharing is Sharing.EXCLUSIVE

    @property
    def rotates(self) -> bool:
        """Some side rotates among role instances or named roles."""
        return any(
            s is Sharing.ROUND_ROBIN or isinstance(s, RoundRobin)
            for s in (self.producer_sharing, self.consumer_sharing)
        )

    @property
    def owned_epochs(self) -> bool:
        """Some participants take turns or skip; the kernel checks their traced ownership."""
        return (self.producer_sharing, self.consumer_sharing) != (Sharing.JOIN, Sharing.JOIN)

    def counts_overridden(self, side: str) -> bool:
        """The author set ``side``'s barrier counts, so its role bodies must supply them."""
        return SIDE_COUNTS[side] in (self.override or {})

    @property
    def empty_counts_overridden(self) -> bool:
        """The author set the empty counts: exclusive owners then need not contribute equally,
        and their releases must supply the counts."""
        return self.counts_overridden("consumer")

    def turns(self, side: str) -> int:
        """Number of rotating participants on ``side``, or 1 without rotation."""
        sharing = self.sharing(side)
        if isinstance(sharing, RoundRobin):
            return len(sharing.roles)
        return max(1, len(self.bound(side))) if sharing is Sharing.ROUND_ROBIN else 1

    def epoch_walk(self, side: str, ri) -> tuple[int, int]:
        """First epoch and epochs per acquire/wait for a bound role instance. Skips are explicit."""
        sharing = self.sharing(side)
        if sharing is Sharing.ROUND_ROBIN:
            return ri.index, self.turns(side)
        if isinstance(sharing, RoundRobin) and ri.role in sharing.roles:
            return sharing.roles.index(ri.role), len(sharing.roles)
        return 0, 1

    def slot_counts(self, side: str) -> list[int]:
        bound = self.bound(side)

        def contribution(ri):
            return arrivals(self.mechanism(side, ri.role), ri.num_threads)

        if self.sharing(side) is Sharing.EXCLUSIVE and bound:
            return [contribution(bound[0][0])] * self.n
        if self.turns(side) > 1:
            # Rotating instances contribute equally: count epoch 0's owner and all joiners.
            bound = [(ri, slot) for ri, slot in bound if self.epoch_walk(side, ri)[0] == 0]
        return [sum(contribution(ri) for ri, slot in bound if slot in (None, j)) for j in range(self.n)]

    def named_counts(self) -> list[int]:
        """Per-slot thread count of a named channel's barriers: producers plus consumers."""
        return [p + c for p, c in zip(self.slot_counts("producer"), self.slot_counts("consumer"))]


@dataclass
class Ring(Channel):
    """Rotating stages: ``acquire()``/``wait()`` take the next stage in order."""


@dataclass
class Slots(Channel):
    """Fixed slots: the caller names the slot; each slot keeps its own phase bit."""

    def __post_init__(self):
        super().__post_init__()
        for side in SIDES:
            if self.sharing(side) is not Sharing.JOIN:
                raise ValueError(
                    f"{side}_sharing={self.sharing(side)} needs a Ring: a Slots caller names the slot itself"
                )
        self.fixed = True
        if self.n > 31:
            raise ValueError("Slots supports at most 31 slots (phase bits share one Int32)")


@dataclass
class Turnstile:
    """Round-robin critical section between the instances of one role.

    Seat p waits on barrier p and, on leaving, arrives on barrier (p + 1) % n; seat 0 starts
    with the turn. ``enabled=False`` keeps the declaration but emits no synchronization and
    gives no exclusion.
    """

    enabled: bool = True
    name: str = field(default="", init=False)
    parties: list = field(default_factory=list, init=False)
    owner: object = field(default=None, init=False, repr=False, compare=False)


@dataclass
class Barriers:
    """``n`` mbarriers that user code drives directly: an unmanaged channel, with no protocol
    checks.

    The layer allocates them with its own barriers, so they count toward SMEM, and covers them
    with its init fence and CTA/cluster sync. ``counts`` (an int, or a list of ``n``): arrival
    counts the layer initializes them with. ``counts=None``: the user initializes them in the
    kernel between ``begin_roles()`` and ``run_roles()``, for example with
    ``cutlass.pipeline.PipelineUmmaAsync.create(barrier_storage=self.barrier_ptr(name),
    defer_sync=True)``. Roles receive the base pointer through a ``name: Barriers`` parameter.
    Optional single-line ``labels`` name the slots in pointer-offset order for ``describe()``.
    """

    n: int
    counts: int | list[int] | None = None
    labels: tuple[str, ...] | list[str] | None = field(default=None, kw_only=True, compare=False)
    name: str = field(default="", init=False)

    def __post_init__(self):
        if type(self.n) is not int:
            raise ValueError(f"Barriers.n must be a positive int, got {self.n!r}")
        if self.n <= 0:
            raise ValueError("Barriers needs at least one mbarrier")
        if type(self.counts) is int:
            self.counts = [self.counts] * self.n
        if self.counts is not None and (
            not isinstance(self.counts, (list, tuple))
            or len(self.counts) != self.n
            or any(type(c) is not int or c <= 0 for c in self.counts)
        ):
            raise ValueError(f"Barriers counts must be {self.n} positive ints, got {self.counts}")
        if self.labels is not None:
            if (
                not isinstance(self.labels, (list, tuple))
                or len(self.labels) != self.n
                or any(not isinstance(s, str) or not s.strip() or s.splitlines() != [s] for s in self.labels)
            ):
                raise ValueError(f"Barriers needs {self.n} non-empty single-line labels, got {self.labels!r}")
            self.labels = tuple(self.labels)


# --------------------------------------------------------------------------- #
# Device side
# --------------------------------------------------------------------------- #


@dataclass(eq=False)
class HandleRecord(Lifetime):
    chan: object = None  # the Channel
    slot: int | None = None  # the Slots slot; None for a Ring stage (dynamic)
    producer: bool = False
    role: str = ""  # the role whose end opened it: its mechanism and fences close it
    order: int = 0  # how many acquires/waits/skips of its end (and slot) were traced before it
    resets: int = 0  # its end's raw state accesses before it opened
    # (op, site, epochs apart) of the first later wait on its own end (and slot) whose epoch is
    # ready only after this handle closes (``_End._check_hold``), or None.
    held_across: tuple | None = None
    # A span's loop body when commit(i)/release(i) closed it there, signaling in the last trip.
    closed_in: object = None
    # That loop body when it runs more than one trip: the span is held until the loop ends.
    held_in: object = None
    # Closed by a named channel's commit(wait=True), after which its stage stays readable.
    rendezvous: bool = False
    stage_bytes: int | Int32 | None = None  # acquire(bytes=...); None: the channel's Tma.tx_bytes


@dataclass(frozen=True)
class StageBuffer:
    """A channel buffer as an end sees it: the whole staged tensor and its stage mode."""

    tensor: object
    axis: int
    storage: str  # the SmemPlan buffer name


AGENTS = ("threads", "tma", "umma")


class _Stage:
    """One stage or slot of a channel as an end sees it: views of its buffers, and access
    annotations for the alias diagnostic. ``_slot`` and ``_owner()`` give the stage and the
    handle record the annotations belong to."""

    def view(
        self,
        name: str | None = None,
        *coord,
        read: bool = False,
        write: bool = False,
        by="threads",
    ):
        """Buffer ``name`` at this stage: the partition registered with ``end.views(name=...)``,
        else the canonical view. ``name`` may be None when the channel has one buffer.
        ``coord``: indices of the other modes, taken in the same slice as the stage
        (``h.view("A", None, None, kb)`` is ``tCrA[None, None, kb, h.index]``). ``read``/
        ``write`` with ``by`` ("threads", "tma", "umma") annotate the access for the alias
        diagnostic."""
        self._check_live("view()", write)
        key, b = self._buffer(name)
        part = self._end._views.get(key)
        tensor, axis = (part.tensor, part.axis) if part is not None else (b.tensor, b.axis)
        if read or write:
            self._record_access(b, read, write, by)
        else:
            self._record_raw(b)
        return project(tensor, axis, self.index, coord)

    def access(self, name: str | None = None, *, read: bool = False, write: bool = False, by="threads"):
        """Annotate an access to buffer ``name`` at this stage made through a tensor obtained
        elsewhere (for example a TMA copy function that selects the stage itself). No IR."""
        if not (read or write):
            raise ValueError("access() needs read=True and/or write=True")
        self._check_live("access()", write)
        _, b = self._buffer(name)
        self._record_access(b, read, write, by)

    def _check_live(self, op: str, write: bool = False):
        """Raise if ``op`` uses the stage after its handle closed. A span closed by
        ``commit(i)``/``release(i)`` signals only in its loop's last trip: a use after the close
        directly in that loop body runs after the signal there, but one nested in a branch or an
        inner loop of the body may run only on earlier trips (or never, in a one-trip loop), so
        it is not checked.

        A named channel's ``commit(wait=True)`` leaves the stage readable: its next fill waits for
        this producer's next acquire or, when producers share the stage in turn, for the next
        turn, so a read must stay inside the turn. Consumers are assumed to only read it. A write
        annotation still raises; ``h.data`` cannot tell a read from a write and is accepted."""
        rec = self._owner()
        if rec is None or rec.closed_at is None:
            return
        if rec.closed_in is not None and rec.closed_in in self._end._trace.blocks()[1:]:
            return
        chan = self._end._chan
        in_turn = chan.turnstile is None or chan.turns("producer") == 1 or chan.turnstile in self._end._trace.open_turns
        if rec.rendezvous and not write and in_turn:
            return
        raise ProtocolError(
            f"{self._end._trace.role_name}: {self.describe()} {self._origin} is used ({op}) at "
            f"{user_site()} after its handle closed ({rec.closed_op} at {rec.closed_at}). " + self._closed_hint
        )

    def _buffer(self, name):
        buffers, chan = self._end._buffers, self._end._chan
        if name is None:
            if len(buffers) != 1:
                raise ProtocolError(f"channel {chan.name} has buffers {sorted(buffers)}; name the one to view")
            name = next(iter(buffers))
        if name not in buffers:
            raise ProtocolError(f"channel {chan.name} has no buffer {name!r} (have {sorted(buffers)})")
        return name, buffers[name]

    def _record_access(self, b: StageBuffer, read: bool, write: bool, by):
        if by not in AGENTS:
            raise ValueError(f"access agent must be one of {AGENTS}, got {by!r}")
        rec = self._owner()  # None: a consumer's preview
        if self._end._chan.producer is CpAsync:
            where = f"by {by} annotated on {self.describe()} at {user_site()}"
            if write and rec is not None and rec.producer:
                raise ProtocolError(
                    f"{self._end._trace.role_name}: write {where}: a CpAsync commit publishes the thread's cp.async "
                    "copies only, not a store or a TMA copy. Fill that stage through a Threads channel; "
                    "leave the destination of a cp.async unannotated (h.data, or h.view() without write=)"
                )
            if read and by != "threads":
                raise ProtocolError(
                    f"{self._end._trace.role_name}: read {where}: the async proxy would read a CpAsync stage. "
                    f"{_NO_ASYNC_READER}"
                )
        return self._end._trace.event(
            "access",
            storage=("smem", b.storage),
            slot=self._slot,
            read=read,
            write=write,
            agent=by,
            handle=rec,
        )

    def _record_raw(self, b: StageBuffer):
        self._end._trace.event("raw", storage=("smem", b.storage), chan=self._end._chan.name, handle=self._owner())


class Handle(_Stage):
    """One acquired stage or slot. Close it exactly once, in the dynamic region that opened it.

    Raw state: ``index`` (stage or slot), ``phase`` (the parity this handle waited on),
    ``full_barrier``/``barrier`` and ``empty_barrier`` (this CTA's pointers; a pair's peer has
    its barriers at the same offsets). ``commit(signal=False)``/``release(signal=False)`` close
    the handle for the checker while the caller signals the barrier itself.

    Only the ``before`` part of ``skip_fence`` on ``acquire``, ``wait`` or ``span`` carries
    over to the closing signal, which a ``with`` block runs implicitly. An explicit skip on
    ``commit`` or ``release`` replaces it.
    """

    _closed_hint = (
        "Use a stage only before its handle closes (commit, release or retire); with signal=False, close "
        "after the stage's last use, and the raw signal may come later. After a named channel's "
        "commit(wait=True) the stage stays readable, inside the turn when producers take it in turn"
    )
    _carried = False  # a copy that a reassigning loop or branch made; its stage may be another

    def __init__(self, end, index, phase, label, is_producer: bool, opened: bool = True, skip=None):
        self._end = end
        self.index = index
        self.phase = phase
        self._label = label
        self._is_producer = is_producer
        self._skip = skip  # the opening call's FenceSkip
        # Trace-time lifetime record, shared by loop-carried copies of this handle.
        key = index if end._chan.fixed else None
        self.rec = HandleRecord(
            self.describe(),
            user_site(),
            current_block(),
            chan=end._chan,
            slot=key,
            producer=is_producer,
            role=end._role,
            order=end._rec.taken(key) - 1,  # its own acquire/wait already counted
            resets=end._rec.resets,
        )
        if opened:
            self._open()

    def _open(self, once: str | None = None):
        """Register the handle as open. ``once`` ("first"/"last") marks a span's event that
        runs in one iteration of its loop only, here and in ``_close``."""
        self._end._trace.opened(self.rec)
        self._end._trace.event("open", handle=self.rec, once=once)

    # The preprocessor carries every name a loop or branch reassigns, so reusing a handle name
    # across a dynamic region boundary (``with kv.produce() as h`` before and inside a loop)
    # makes the handle a carried value. It carries its index and phase; the trace-time record
    # is shared, so a carried copy still reports double closes and cross-region closes.
    def __extract_mlir_values__(self):
        return [v.ir_value() for v in (self.index, self.phase) if not isinstance(v, int)]

    def __new_from_mlir_values__(self, values):
        new = object.__new__(type(self))
        new.__dict__.update(self.__dict__)
        values = list(values)
        if not isinstance(self.index, int):
            new.index = Int32(values.pop(0))
        if not isinstance(self.phase, int):
            new.phase = Int32(values.pop(0))
        new._carried = True
        return new

    def describe(self) -> str:
        return f"{self._end._chan.name}[{self._label}] {'acquire' if self._is_producer else 'wait'}"

    @property
    def full_barrier(self):
        """This stage's full-barrier pointer. On a TMA producer, pass it as ``tma_bar_ptr``: the
        layer checks the copies that complete on it (``tma.py``)."""
        self._end._mbarriers("full_barrier", self if self._is_producer else None)
        return self._end._handed_full(self.index, self.rec if self._is_producer else None, self._carried)

    barrier = full_barrier

    @property
    def _transaction_ctas(self) -> tuple[int, ...] | None:
        """CTAs whose full barriers complete by transaction bytes, or None for arrivals."""
        chan = self._end._chan
        if not isinstance(chan.producer, Tma):
            return None
        return chan.scope.full_ctas if chan.scope.pair else (0,)

    @property
    def empty_barrier(self):
        """This stage's empty-barrier pointer (escape hatch for raw ``cute.arch`` signalling)."""
        self._end._mbarriers("empty_barrier")
        return self._end._empty(self.index)

    @property
    def data(self):
        """This stage's canonical view, or ``{name: view}`` for multiple buffers. Each view
        keeps every mode but the stage mode. This records an unannotated use; for aliased
        storage prefer ``view(..., read=/write=)``."""
        self._check_live("data")
        buffers = self._end._buffers
        if not buffers:
            raise ProtocolError(f"channel {self._end._chan.name} has no bound buffer")
        for b in buffers.values():
            self._record_raw(b)
        views = {k: project(b.tensor, b.axis, self.index) for k, b in buffers.items()}
        return next(iter(views.values())) if len(views) == 1 else views

    @property
    def _slot(self):
        return self.rec.slot

    def _owner(self):
        return self.rec

    @property
    def _origin(self) -> str:
        return f"opened at {self.rec.site}"

    def _close_skip(self, skip_fence, reason, op: str, allowed=("before",)):
        """The ``FenceSkip`` of a closing call: its own, else the opening call's."""
        skip = fence_skip(skip_fence, reason, f"{self.describe()} {op}", allowed)
        return self._skip if skip is None else skip

    def commit(self, signal: bool = True, wait: bool = False, *, releases=None, skip_fence=None, reason=None):
        """Producer: publish the stage by signalling full. ``signal=False``: the caller signals
        the full barrier itself, with the derived (or overridden) counts.

        ``releases=end`` (or a tuple of consumer ends) checks that this publication completes
        this role's annotated reads of their latest one-way stages. It adds no arrival and
        does not prove a later writer waits. See ``alias.check_releases``.

        ``wait=True`` (named channels only) makes the commit a rendezvous: the producer threads
        also wait on the full barrier. When it returns every producer and consumer thread has
        arrived, and the producer threads see each other's writes made before the commit. The
        stage stays readable afterwards; writing it raises (``_check_live``).
        ``skip_fence="before"`` (``"after"``/``"both"`` with ``wait=True``) and ``reason``
        drop the tcgen05 thread-sync fences this signal emits (``thread_sync.py``)."""
        if not signal and not self.rec.chan.empty and self.rec.chan.scope.pair:
            raise ProtocolError(f"{self.rec.chan.name}: a one-way cross-CTA channel needs a managed Umma commit")
        if wait and not self._end._chan.named:
            raise ProtocolError(
                f"{self._end._trace.role_name}: commit(wait=True) on {self.describe()}: only a "
                "named-barrier channel's producer can wait on its own full barrier"
            )
        if wait and not signal:
            raise ProtocolError("commit(wait=True) signals the full barrier; drop signal=False")
        skip = self._close_skip(skip_fence, reason, "commit", FENCE_SKIPS if wait else ("before",))
        close = self._close(True, "commit" if signal else "commit(raw signal)")
        if releases is not None:
            if not signal or isinstance(self.rec.chan.producer, Tma) or self.rec.chan.producer is CpAsync:
                raise ProtocolError("releases= needs a managed thread or Umma publication")
            if skip is not None and skip.covers("before"):
                raise ProtocolError("releases= cannot skip the publication's before fence")
            ends = releases if isinstance(releases, tuple) else (releases,)
            if not ends:
                raise ProtocolError("releases= needs at least one consumer end")
            for end in ends:
                if not isinstance(end, ConsumerEnd) or end._trace is not self._end._trace or end._chan.empty:
                    raise ProtocolError("releases= needs this role's consumer end of an empty=False channel")
                end._check_current()
                if end._chan.fixed or end._rec.resets or end._rec.previews:
                    raise ProtocolError("releases= needs an ordered ring without raw state or outstanding previews")
            close.data["releases"] = tuple(end._chan for end in ends)
        if wait:
            self.rec.rendezvous = True
            trace = self._end._trace
            trace.record(self._end._chan.name, "rendezvous", self._label, order=self.rec.order)
            _fence(self._end._chan.commit_fence)
            # The opening call's 'after' covered EMPTY, not this FULL rendezvous.
            self._end._named_wait(
                self._end._chan.full_barriers, self.index, "commit", skip, skip if skip_fence else None
            )
        elif signal:
            self._end._signal(self.index, skip=skip)

    def retire(self):
        """Producer: close without publishing, for a final acquire whose stage is never filled
        (e.g. the MMA's last S/P/O acquire, which only waits for P and O)."""
        if self._end._chan.scope is not None and self._end._chan.scope.tail:
            raise ProtocolError(
                f"{self._end._trace.role_name}: retire() on {self.describe()}: producers of this "
                "pair-scoped channel drain every stage before exit (always for a Umma consumer, else "
                "with exit_release = False), and a retired stage is never released; commit "
                "it instead"
            )
        self._close(True, "retire")

    def release(self, signal: bool = True, *, skip_fence=None, reason=None):
        """Consumer: hand the stage back by signalling empty. ``signal=False``: the caller
        signals the empty barrier itself, with the derived (or overridden) counts. With
        ``empty=False``, release only closes the handle and runs its local fences.
        ``skip_fence="before"`` and ``reason`` as for ``commit``."""
        if not self._end._chan.empty and not signal:
            raise ProtocolError("release(signal=False) needs an EMPTY barrier; use release() with empty=False")
        skip = self._close_skip(skip_fence, reason, "release")
        self._close(False, "release" if signal else "release(raw signal)")
        if signal:
            self._end._signal(self.index, skip=skip)

    def _close(
        self,
        producer: bool,
        op: str,
        once: str | None = None,
        hint: str = "",
    ):
        trace = self._end._trace
        if producer != self._is_producer:
            raise ProtocolError(
                f"{trace.role_name}: {op}() on a {self.describe()} handle; producer handles "
                "commit or retire, consumer handles release"
            )
        trace.closed(self.rec, op, last_trip=once == "last", hint=hint)
        signals = op == "commit" or (op == "release" and self.rec.chan.empty)
        if signals and self.rec.held_across is not None:
            self._end._hold_error(self.rec, *self.rec.held_across)
        trace.record(self._end._chan.name, op, self._label, order=self.rec.order)
        close = trace.event(
            "close",
            handle=self.rec,
            signal=signals,
            retire=op == "retire",
            once=once,
            fenced=op in ("commit", "release"),  # consume_unread may elide the release fences
        )
        if producer and isinstance(self._end._chan.producer, Tma):
            stage_closed(trace, self.rec)
        return close

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            self.commit() if self._is_producer else self.release()
        return False


@dataclass(eq=False)
class _SpanProgress:
    """Trace-time progress of a span, shared by its loop-carried copies."""

    begin_site: str | None = None
    loop: object = None  # the loop body ``begin()`` was traced in


class Span(Handle):
    """One stage held across the iterations of a counted loop (``end.span()``).

    ``span()`` takes the stage and advances the end without waiting. ``begin(i)`` waits for
    the stage in the loop's first iteration, and ``commit(i)``/``release(i)`` signal in its
    last; ``commit()``/``release()`` without an index signal after the loop, in the region
    that opened the span. ``i`` is the index of ``for i in cutlass.range(n)`` with a Python
    int ``n``. The stage is this role's only between that wait and the signal.
    """

    def __init__(self, end, index, phase, label, is_producer: bool, skip=None):
        super().__init__(end, index, phase, label, is_producer, opened=False, skip=skip)
        end._rec.spans.append(self.rec)  # held from here, not only from begin()
        self._progress = _SpanProgress()
        end._trace.checks.append(self._check_begun)

    def describe(self) -> str:
        return f"{self._end._chan.name}[{self._label}] span"

    def _where(self, op: str) -> str:
        return f"{self._end._trace.role_name}: {self.describe()} opened at {self.rec.site}: {op} at {user_site()}"

    def _check_begun(self):
        if self._progress.begin_site is None:
            raise ProtocolError(
                f"{self._end._trace.role_name}: {self.describe()} opened at {self.rec.site} took "
                "an epoch but never waited for it; call begin(i) in its loop"
            )

    def _trips(self, i, op: str) -> int:
        """Check that ``op(i)`` runs directly in a counted loop of the span's opening region
        and that ``i`` is the loop's index; returns the trip count."""
        block = current_block()
        loop = _counted_loop(block)
        if loop is None or parent_block(block) != self.rec.block:
            raise ProtocolError(
                f"{self._where(f'{op}(i)')} must run directly in the body of a "
                "`for i in cutlass.range(n)` loop with a Python int n >= 1 (start 0, step 1) "
                "placed in the region that opened the span: not in a branch, a nested loop, a "
                "constexpr loop or a loop with dynamic bounds"
            )
        index, trips = loop
        if not isinstance(i, Int32) or not ir.Value.__eq__(i.ir_value(), index):
            raise ProtocolError(f"{self._where(f'{op}(i)')}: `i` must be that loop's index")
        return trips

    def begin(self, i):
        """Wait for the stage (producer: empty, consumer: full) when ``i == 0``."""
        progress = self._progress
        if progress.begin_site is not None:
            raise ProtocolError(f"{self._where('begin()')} after begin() at {progress.begin_site}; a span waits once")
        self._trips(i, "begin")
        progress.begin_site, progress.loop = user_site(), current_block()
        self._end._check_hold(self.rec.slot, "span begin", self.rec.order)
        self._open(once="first")
        end, op = self._end, "acquire" if self._is_producer else "wait"

        def wait():
            bar = end._empty(self.index) if self._is_producer else end._full(self.index)
            with wait_range(end._trace, f"{end._chan.name}.{op}"):
                _parity_wait(bar, self.phase, end._chan.wait, end._wait_scope())
            after_sync(end._trace, self._skip)

        if_generate(i == 0, wait)

    def commit(self, i=None, *, signal: bool = True, skip_fence=None, reason=None):
        """Producer: publish the stage, in the last iteration of ``begin``'s loop when given
        its index ``i``, else here, after that loop. ``signal=False`` and ``skip_fence`` as for
        ``Handle``."""
        self._finish(True, "commit", i, signal, self._close_skip(skip_fence, reason, "commit"))

    def release(self, i=None, *, signal: bool = True, skip_fence=None, reason=None):
        """Consumer: hand the stage back, in the last iteration of ``begin``'s loop when given
        its index ``i``, else here, after that loop. ``signal=False`` and ``skip_fence`` as for
        ``Handle``."""
        self._finish(False, "release", i, signal, self._close_skip(skip_fence, reason, "release"))

    def retire(self):
        raise ProtocolError(f"{self._where('retire()')}: a span cannot be retired; commit it")

    def _finish(self, producer: bool, op: str, i, signal: bool, skip):
        if isinstance(i, bool):  # Handle's positional `signal`, which Span takes by keyword
            raise ProtocolError(
                f"{self._where(f'{op}({i})')}: a span's {op}() takes the loop index (or "
                f"nothing after the loop); pass signal={i} by keyword"
            )
        progress = self._progress
        if progress.begin_site is None:
            raise ProtocolError(f"{self._where(f'{op}()')} before begin(i) waited for the stage")
        if i is not None:
            trips = self._trips(i, op)
            if current_block() != progress.loop:
                raise ProtocolError(
                    f"{self._where(f'{op}(i)')} is in another loop than begin() at {progress.begin_site}"
                )
            self.rec.closed_in = progress.loop  # signals only in the loop's last trip
            if trips > 1:
                self.rec.held_in = progress.loop
        self._close(
            producer,
            op if signal else f"{op}(raw signal)",
            once=None if i is None else "last",
            hint=f"; inside the loop of begin() pass the loop index, {op}(i)",
        )
        if not signal:
            return
        if i is None:
            self._end._signal(self.index, skip=skip)
        else:
            if_generate(i == trips - 1, lambda: self._end._signal(self.index, skip=skip))


class Preview(_Stage):
    """A read-only borrowed view of the epoch a consumer end's next ``wait()`` takes, returned
    by ``end.peek()`` once that epoch is full.

    It owns nothing: it has no release, adds no arrival and does not advance the end. The end's
    next ``wait()`` on the same stage or slot, in trace order, owns the epoch, and its release
    must cover the preview's accesses; the alias diagnostic records them under that handle. Use
    a preview only in the dynamic region of its ``peek()`` and before that handle closes.

    Raw state: ``index`` (stage or slot) and ``phase`` (the parity it waited on).
    """

    _closed_hint = "Use a preview only before the wait that owns its epoch releases it"

    def __init__(self, end, index, phase, slot):
        self._end = end
        self.index = index
        self.phase = phase
        self._slot = slot if end._chan.fixed else None
        self._key = slot  # the end's advance key: the slot, None for a ring
        self._resets = end._rec.resets  # a later raw state access leaves no known owner
        self._site = user_site()
        self._block = current_block()
        self._owner_rec = None  # the adopting wait's HandleRecord
        self._events = []  # access events recorded before adoption
        self._life = Lifetime(self.describe(), self._site, self._block, region_bound=False)

    def describe(self) -> str:
        label = "i" if self._key is None else self._key
        return f"{self._end._chan.name}[{label}] peek"

    def view(
        self,
        name: str | None = None,
        *coord,
        read: bool = True,
        write: bool = False,
        by="threads",
    ):
        """Buffer ``name`` at the previewed stage (as ``Handle.view``), always a read."""
        if write or not read:
            self._read_only("view(..., write=True)" if write else "view(..., read=False)")
        return super().view(name, *coord, read=True, by=by)

    def access(self, name: str | None = None, *, read: bool = True, write: bool = False, by="threads"):
        """Annotate a read of buffer ``name`` at the previewed stage (as ``Handle.access``)."""
        if write or not read:
            self._read_only("access(..., write=True)" if write else "access(..., read=False)")
        super().access(name, read=True, by=by)

    def commit(self, *args, **kwargs):
        self._read_only("commit()")

    def release(self, *args, **kwargs):
        self._read_only("release()")

    def retire(self, *args, **kwargs):
        self._read_only("retire()")

    def _read_only(self, op: str):
        raise ProtocolError(
            f"{self._end._trace.role_name}: {op} on {self.describe()} (taken at {self._site}) "
            f"at {user_site()}: a preview is a read-only borrow; the end's next wait() owns, "
            "and releases, this epoch"
        )

    def _owner(self):
        return self._owner_rec

    @property
    def _origin(self) -> str:
        return f"taken at {self._site}"

    def _record_access(self, b: StageBuffer, read: bool, write: bool, by):
        if current_block() != self._block:
            raise ProtocolError(
                f"{self._end._trace.role_name}: {self.describe()} taken at {self._site} is used at "
                f"{user_site()} in a different dynamic region (loop or branch); a region running "
                "more often would read an epoch the preview never waited for. Use a preview where "
                "it was taken"
            )
        ev = super()._record_access(b, read, write, by)
        if self._owner_rec is None:
            self._events.append(ev)

    def _adopt(self, rec: HandleRecord):
        """The wait that owns this epoch: earlier access annotations move to its record."""
        self._owner_rec = rec
        for ev in self._events:
            ev.data["handle"] = rec
        self._events.clear()


class Token:
    """Result of one readiness probe (``end.try_wait()``/``try_acquire()``) of one epoch of one
    end; ``ready`` is the probe's dynamic Boolean.

    Pass it as ``token=`` to that end's next ``wait()``/``acquire()``, which then skips its
    blocking wait when ``ready`` holds. A token is readiness, not ownership: it cannot release,
    commit or index a stage. Only the end that probed it can use it, for that epoch, before any
    other acquire/wait on the end (or slot) and before ``end.state`` is read or assigned.

    A token is a DSL value, so a loop may carry it: probe before the loop and again at the end
    of each iteration, and consume it in the next iteration (CUTLASS's mainloop idiom). A
    carried token is checked at both ends of the carry: the value entering the loop and the one
    each iteration passes on must still name the end's next epoch, and the body must consume it
    at its top level before any other acquire/wait on the end. A token merged by a branch is
    unusable after it; probe in the region that consumes it.
    """

    def __init__(self, end, key, ready):
        self.ready = ready
        self._rec = end._rec
        self._what = (
            f"{end._chan.name} {'producer' if isinstance(end, ProducerEnd) else 'consumer'} "
            f"end of {end._trace.role_name}"
        )
        self._key = key  # the slot, None for a ring
        self._epoch = end._epoch(key)
        self._block = current_block()
        self._site = user_site()
        self._minted = False  # set by the end's probe; a token built elsewhere stays False
        self._stale = None  # a carried copy: why a value flowing into it is stale, if one is
        self._bodies = []  # (loop body, why the entering value is stale) of each loop carry
        self._carried_in = None  # a body copy: the loop body it was carried into
        self._crossed = []  # blocks this value left a region from (entering a loop or branch)

    def _why_stale(self) -> str | None:
        if self._stale is not None:
            return self._stale
        current = (self._rec.resets, self._rec.taken(self._key))
        if not self._minted or self._epoch != current:
            return (
                "an acquire/wait on this end (or raw end.state access) follows the probe, or it "
                "was not returned by a probe"
            )
        return None

    def __extract_mlir_values__(self):
        # A region boundary: record whether the value crossing it is still fresh.
        block = current_block()
        self._crossed.append(block)
        self._rec.token_exports.append((block, self._key, self._why_stale(), self._site))
        return [self.ready.ir_value()]

    def __new_from_mlir_values__(self, values):
        """A copy of this token carried into a loop body or branch, or out of either."""
        block = current_block()
        copy = object.__new__(Token)
        copy.__dict__.update(self.__dict__)
        copy.ready = cutlass.Boolean(values[0])
        copy._block = block
        copy._epoch = (self._rec.resets, self._rec.taken(self._key))
        copy._bodies, copy._carried_in, copy._crossed = [], None, []
        loops = [(b, entry) for b, entry in self._bodies if parent_block(b) == block]
        if loops:  # out of a loop: the last iteration's value, or (no trips) the entering one
            for body, entry in loops:
                copy._stale = entry or _stale_back_edge(self._rec, self._key, body)
            return copy
        if block in self._crossed:  # out of a branch, which merges values of unknown freshness
            copy._stale = "a branch merged it"
            return copy
        if self._why_stale() is not None:
            copy._stale = self._stale or (f"the value entering at {user_site()} (probed at {self._site}) is stale")
        if _region_op(block) in ("scf.for", "scf.while"):  # into a loop body: the back-edge
            self._bodies.append((block, copy._stale))  # is checked when the body uses it
            copy._carried_in = block
        return copy


@dataclass
class _EndRecord:
    """Trace-time record shared by loop-carried copies of one end.

    ``taken(slot)`` counts traced acquires, waits and skips per slot (``None`` for a ring).
    Together with ``resets``, the count of raw ``end.state`` accesses, it identifies a token's
    epoch. A fixed-slot tail drains only slots recorded in ``steps``. ``previews``: previews
    no wait has adopted yet. ``lineage``: which copies hold out-of-date phases.
    """

    resets: int = 0
    # Per slot (None for a ring), each traced acquire/wait/skip in order: (epochs it advances
    # the end, 0 if dynamic; the block it ran in). ``HandleRecord.order`` indexes it.
    steps: dict = field(default_factory=dict)
    spans: list = field(default_factory=list)  # HandleRecords of the spans this end took
    previews: list = field(default_factory=list)
    peeked_slots: set = field(default_factory=set)  # anywhere in the role, even after adoption
    # (block, slot, why stale or None, probe site) of each token crossing a region boundary.
    token_exports: list = field(default_factory=list)
    lineage: Lineage = field(default_factory=Lineage)

    def taken(self, key) -> int:
        return len(self.steps.get(key, ()))


class _End:
    """One role instance's end of a channel. A DSL value whose only runtime state is phases:
    a ``PipelineState`` for rings, an Int32 phase-bit mask for slots.

    ``cta``: the owning role's placement. With the channel's derived scope it selects local or
    remote arrivals and which CTA arms transaction barriers. ``role``: the owning role's name,
    which selects its mechanism and fences on a per-role consumer side.
    """

    def __init__(self, chan, bars, buffers, trace, bound_slot, state, cta=ALL, stride=1, role=""):
        self._chan = chan
        self._role = role
        self._stride = stride  # round-robin: epochs between this end's turns
        self._bars = bars  # full barriers at [0, n), empty barriers at [n, 2n)
        self._buffers = buffers  # {name: StageBuffer}: the bound plan buffers
        self._trace = trace
        self._bound = bound_slot
        self._state = state
        self._cta = cta
        self._rec = _EndRecord()
        self._views = {}  # {buffer name: StageView} registered with views()
        self._copy = self._rec.lineage.add()

    def __extract_mlir_values__(self):
        if self._chan.fixed:
            return [self._state.ir_value()]
        return self._state.__extract_mlir_values__()

    def __new_from_mlir_values__(self, values):
        if self._chan.fixed:
            state = Int32(values[0])
        else:
            state = self._state.__new_from_mlir_values__(values)
        return self._rebuilt(state, self._views)

    def _rebuilt(self, state, views):
        """A new copy of this end with ``state`` and ``views``, registered in the shared
        record's lineage."""
        new = object.__new__(type(self))
        new.__dict__.update(self.__dict__)
        new._state = state
        new._views = views or {}
        new._copy = self._rec.lineage.add()
        return new

    def _check_current(self, returned_by: str | None = None):
        """Reject this copy if a newer copy advanced past it (``Lineage``)."""
        self._rec.lineage.check(self._copy, self._trace, self._chan.name, "end", returned_by)

    def views(self, **named: StageView):
        """This end with partitions of its channel's buffers: ``ab = ab.views(A=StageView(tAsA,
        axis=1))`` makes ``h.view("A")`` return ``tAsA`` at ``h.index``. Each name must be one of
        the channel's buffers, and each view's stage mode must have the channel's stage count.
        The returned end shares this end's state; use and return it in place of this one."""
        chan = self._chan
        for name, part in named.items():
            if name not in self._buffers:
                raise ProtocolError(
                    f"{self._trace.role_name}: {chan.name}.views({name}=...): the channel has no "
                    f"buffer {name!r} (have {sorted(self._buffers)})"
                )
            if not isinstance(part, StageView):
                raise ProtocolError(f"{chan.name}.views({name}=...) takes a StageView, got {type(part).__name__}")
            extent = stage_extent(part.tensor, part.axis, f"{chan.name}.views({name}=...)")
            if extent != chan.n:
                raise ProtocolError(
                    f"{self._trace.role_name}: {chan.name}.views({name}=...): the view's stage "
                    f"mode {part.axis} has {extent} stages, but {chan.name} has {chan.n}"
                )
        return self._rebuilt(self._state, {**self._views, **named})

    def _mbarriers(self, what: str, handle=None):
        if self._chan.named:
            raise ProtocolError(
                f"{self._trace.role_name}: {self._chan.name} is a named-barrier channel and has no "
                f"mbarriers ({what}); its barriers are channel.full_barriers/empty_barriers"
            )
        if handle is not None and isinstance(self._chan.producer, Tma):
            # The pointer a TMA copy completes on: where liveness places the stage's fill.
            self._trace.record(self._chan.name, "tma pointer", handle._label, order=handle.rec.order)
        else:
            self._trace.record(self._chan.name, "barrier pointer", None)

    @staticmethod
    def _named(barriers, index):
        """(barrier ID, thread count) of a named channel's slot ``index`` on one side."""
        if isinstance(index, int):
            nb = barriers[index]
            return nb._allocated_id(), nb.threads
        # Ring stages have consecutive IDs and one count.
        return Int32(barriers[0]._allocated_id()) + index, barriers[0].threads

    def _named_wait(self, barriers, index, op, before_skip, after_skip):
        """``bar.sync`` on a named channel's slot: an arrival and a wait, so in a tcgen05 role
        it takes both thread-sync fences."""
        before_sync(self._trace, before_skip)
        with wait_range(self._trace, f"{self._chan.name}.{op}"):
            _named_sync(*self._named(barriers, index))
        after_sync(self._trace, after_skip)

    def _named_arrive(self, barriers, index):
        _named_arrive(*self._named(barriers, index))

    def _check_turn(self, side: str, op: str):
        chan = self._chan
        if chan.turnstile is None or chan.turns(side) == 1:
            return
        if chan.turnstile not in self._trace.open_turns:
            raise ProtocolError(
                f"{self._trace.role_name}: {chan.name}.{op}() at {user_site()} outside "
                f"`with {chan.turnstile}.turn():`; round-robin {side}s of this named channel share "
                "a barrier and must take it in turn"
            )

    def seed(self, slots, when=None):
        """Named channel, consumer: arrive once on the empty barriers of ``slots``. The layer
        emits this at role start, the equivalent of mbarriers starting empty. ``when(j)``: a
        condition on each arrival, a Python bool or a runtime one (a shared body's turns)."""
        for j in slots:
            cond = True if when is None else when(j)
            if isinstance(cond, bool):
                if cond:
                    self._named_arrive(self._chan.empty_barriers, j)
            else:
                _named_arrive_if(cond, *self._named(self._chan.empty_barriers, j))

    def _wait_scope(self) -> str:
        if not self._chan.scope.pair:
            return "cta"
        scope = self._chan.remote_scope
        # Only FULL publishes generic SMEM. EMPTY observes tcgen05.commit's completion
        # signal on this CTA's own barrier (PTX 9.5 §9.7.18.12.1).
        if scope == "cluster_smem" and isinstance(self, ProducerEnd):
            return "cta"
        return scope

    def _full(self, index):
        return self._bars + index

    def _empty(self, index):
        if not self._chan.empty:
            raise ProtocolError(f"{self._chan.name}: empty=False has no EMPTY barrier")
        return self._bars + (self._chan.n + index)

    def _handed_full(self, index, handle_rec=None, carried: bool = False):
        """A full-barrier pointer handed to user code. On a TMA producer the layer records it
        and, at role exit, checks the TMA copies that complete on it (``tma.py``)."""
        ptr = self._full(index)
        chan, trace = self._chan, self._trace
        if isinstance(self, ProducerEnd) and isinstance(chan.producer, Tma) and not chan.internal:
            site = user_site()
            opted_out = trace.opt_out("tma", f"{chan.name} barrier at {site}")
            trace.tma_bars.append(TmaUse(chan, ptr.value, site, handle_rec, opted_out, carried))
        return ptr

    # Escape hatches: everything the layer derived, for a role that drops to raw
    # cute.arch / cutlass.pipeline calls on one edge. A raw signal must keep the derived (or
    # overridden) counts in ``scope``.
    def full_barrier(self, index):
        """This CTA's full barrier of a stage/slot (a pair's peer: same offset)."""
        self._mbarriers("full_barrier")
        return self._handed_full(index)

    def empty_barrier(self, index):
        """This CTA's empty barrier of a stage/slot (a pair's peer: same offset)."""
        self._mbarriers("empty_barrier")
        return self._empty(index)

    @property
    def channel(self):
        """The channel declaration (``n``, mechanisms, ``remote_scope``, ``override``)."""
        return self._chan

    @property
    def scope(self):
        """The ``cluster.Scope`` in effect (overrides applied): barrier CTAs, per-CTA arrival
        counts, multicast masks, armed tx bytes, tail. ``channel.derived_scope`` has the
        layer's own values."""
        return self._chan.scope

    @property
    def state(self):
        """Ring: the ``PipelineState`` (index, phase, count); Slots: the Int32 phase-bit mask.

        Assign a new value to resynchronize after raw waits or signals on this edge. Reading it
        hands out the live state, which raw code may advance in place, so reading invalidates
        the end's outstanding try tokens and unadopted previews, as assigning does.
        """
        self._check_current()
        self._raw_state_access()
        return self._state

    @state.setter
    def state(self, value):
        self._state = value
        self._raw_state_access()

    def _raw_state_access(self):
        self._rec.resets += 1  # outstanding tokens no longer name the end's epoch
        self._rec.lineage.advanced(self._copy)
        # Raw code may advance it: the end's epochs are unknown from here on.
        self._trace.record(self._chan.name, "state", None)

    @property
    def index(self):
        """Ring: the stage the next acquire/wait takes."""
        if self._chan.fixed:
            raise ProtocolError(f"{self._chan.name} is Slots: the caller names the slot")
        self._check_current()
        return self._state.index

    def phase(self, slot=None):
        """The parity the next acquire/wait on the stage (Ring) or ``slot`` (Slots) waits for."""
        self._check_current()
        if not self._chan.fixed:
            return self._state.phase
        if not isinstance(slot, int):
            raise ProtocolError(f"{self._chan.name}.phase(slot) needs a Python int slot")
        return (self._state >> slot) & 1

    @property
    def ctas(self) -> tuple[int, ...]:
        """CTA ranks this end's role runs in."""
        cluster = self._chan.cluster
        return (0,) if cluster is None else cluster.ctas(self._cta)

    @property
    def targets(self) -> dict:
        """For each CTA rank this end runs in, the ranks whose barrier its signal reaches."""
        sc = self._chan.scope
        table = sc.full_targets if isinstance(self, ProducerEnd) else sc.empty_targets
        return {r: table.get(r, ()) for r in self.ctas}

    def _signal(self, index, fenced: bool = True, skip=None):
        """Signal stage ``index``; ``fenced=False`` skips the channel's fences, ``skip`` (a
        ``FenceSkip``) the thread-sync fence."""
        chan = self._chan
        producer = isinstance(self, ProducerEnd)
        side = "producer" if producer else "consumer"
        mech = chan.mechanism(side, self._role)
        if isinstance(mech, Tma):
            return  # completed by the TMA transaction count
        fence = chan.fences(side, self._role) if fenced else ()
        if not producer and not chan.empty:
            # The read may still need completion before a later signal, even without an arrival.
            _fence(fence)
            return
        if chan.named:
            _fence(fence)
            before_sync(self._trace, skip)
            self._named_arrive(chan.full_barriers if producer else chan.empty_barriers, index)
            return
        self._arrive(
            mech,
            self._full(index) if producer else self._empty(index),
            fence,
            chan.scope.full_mask if producer else chan.scope.empty_mask,
            skip,
        )

    def _signal_fences(self, mech, fence, skip):
        _fence(fence)
        if mech is Umma and fence:
            # The elected commit tracks MMAs, not the other lanes' tcgen05.ld/st.
            if "tmem_load" in fence or "tmem_store" in fence:
                before_sync(self._trace, skip)
            cute.arch.sync_warp()

    def _arrive(self, mech, bar, fence, mask, skip=None):
        """Signal ``bar`` in each CTA of ``self.targets``; ``mask``: the ``tcgen05.commit``
        multicast mask (an int, or ``{rank: mask}``)."""
        self._signal_fences(mech, fence, skip)
        cluster, targets = self._chan.cluster, self.targets
        if mech is Umma:
            # A tcgen05.commit performs tcgen05.fence::before_thread_sync for its MMAs itself.
            # Stage reuse assumes tcgen05.commit orders MMA SMEM reads before later generic
            # writes. See docs/warpdrive/guarantees.md, Hardware assumptions.
            #
            # Without pairs a commit to this CTA's own barrier needs no mask. Every tcgen05 op of
            # a pair kernel is cta_group::2; the multicast mask names the CTAs whose barrier
            # (same offset) receives the arrival.
            key = "full_mask" if isinstance(self, ProducerEnd) else "empty_mask"
            multicast = cluster is not None and (
                cluster.pair or any(cs != (r,) for r, cs in targets.items()) or key in (self._chan.override or {})
            )
            if multicast and isinstance(mask, dict):
                mask = rank_value({r: mask[r] for r in self.ctas}, cluster_rank)
            with cute.arch.elect_one():
                if multicast:
                    cute.nvgpu.tcgen05.commit(bar, mask, cluster.cta_group)
                else:
                    cute.nvgpu.tcgen05.commit(bar)
        elif mech is Threads:
            before_sync(self._trace, skip)
            self._thread_arrive(bar)
        elif mech is CpAsync:  # CTA-local (cluster.derive_scope)
            before_sync(self._trace, skip)
            cute.arch.cp_async_mbarrier_arrive_noinc(bar)
        elif mech is Warps:
            before_sync(self._trace, skip)
            cute.arch.sync_warp()
            with cute.arch.elect_one():
                self._thread_arrive(bar)
        else:
            raise AssertionError(mech)

    def _thread_arrive(self, bar):
        """One ``mbarrier.arrive`` from this thread on ``bar`` in each target CTA."""
        targets = self.targets
        if not self._chan.scope.pair:
            cute.arch.mbarrier_arrive(bar)
            return
        scope = self._chan.remote_scope
        # All restricted arrivals, including the leader's, must be mutually strong (§8.7).
        # A mapped address works for either rank; split only to avoid a full local GPU membar.
        local_scope = "cta" if scope == "cluster" else scope
        shared = set(targets.values())
        if len(shared) == 1:  # every CTA of the role signals the same ranks
            for c in shared.pop():
                if self.ctas == (c,):
                    mbarrier_arrive(bar, scope=local_scope)
                elif scope != local_scope and c in self.ctas:
                    _arrive_local_or_remote(bar, c)
                else:
                    mbarrier_arrive(bar, c, scope=scope)
            return
        # Targets relative to the signalling CTA (its MMA pair): pick them by rank.
        widths = {len(cs) for cs in targets.values()}
        assert len(widths) == 1, targets
        rank = cluster_rank()
        for k in range(widths.pop()):
            by_rank = {r: cs[k] for r, cs in targets.items()}
            c = rank_value(by_rank, rank)
            if all(r == t for r, t in by_rank.items()):
                mbarrier_arrive(bar, scope=local_scope)
            elif scope != local_scope and any(r == t for r, t in by_rank.items()):
                _arrive_local_or_remote(bar, c)
            else:
                mbarrier_arrive(bar, c, scope=scope)

    def _next(self, slot: int | None):
        """Advance the end and return (index, phase, label) for the validated slot."""
        index, phase, label = self._current(slot)
        if self._chan.fixed:
            self._state = self._state ^ (1 << slot)
        elif self._stride == self._chan.n > 1 and not self._rec.resets:
            # A full lap keeps the stage. After raw state access, preserve in-place advance.
            self._state = pipeline.PipelineState(self._stride, self._state.count + self._stride, index, phase ^ 1)
        else:
            advance_state(self._state, self._stride)
        self._advanced(slot, 1 if self._chan.fixed else self._stride)
        return index, phase, label

    def _advanced(self, key, epochs: int):
        """Count this copy's move ``epochs`` (0 if dynamic) past the next epoch of ``key`` (a
        slot, None for a ring)."""
        self._rec.lineage.check_carried(self._copy, self._trace, self._chan.name, "end")
        self._rec.steps.setdefault(key, []).append((epochs, current_block()))
        self._rec.lineage.advanced(self._copy)

    def _check_hold(self, key, op: str, step: int | None = None):
        """Note each open handle of this end that the wait for step ``step`` of ``key`` (default:
        the next) needs back. An epoch is ready only after every epoch a ring lap (on a slot,
        one epoch) or more before it was handed back, so a wait that far past a handle its own
        role holds never returns. The handle's close raises if it signals; a raw signal or a
        TMA fill (complete without the commit) may hand the stage back earlier, so those pass.

        Distances count only the steps that run before every run of the wait: those in its own
        block or an enclosing one, at their static epoch counts."""
        chan, trace = self._chan, self._trace
        producer = isinstance(self, ProducerEnd)
        # Raw code drives the other side of an external channel, so it may not wait for the
        # hand-back at all.
        if (producer and isinstance(chan.producer, Tma)) or (chan.empty and chan.external is not None):
            return
        steps = self._rec.steps.get(key, [])
        step = len(steps) if step is None else step
        enclosing = trace.blocks()
        lap = 1 if chan.fixed else chan.n
        for held in dict.fromkeys([*trace.open, *self._rec.spans]):
            same_end = held.chan is chan and held.producer == producer and held.slot == key
            if not same_end or held.order >= step or held.resets != self._rec.resets:
                continue
            # A handle opened in a branch arm or loop that does not enclose the wait is not held
            # when the wait runs. A span closed in its loop's last trip is held until then.
            if held.block not in enclosing:
                continue
            # Only a wait that runs in every trip of the span's loop provably runs before its
            # last-trip signal.
            if held.closed_at is not None and (held.held_in is None or current_block() != held.held_in):
                continue
            apart = sum(n for n, block in steps[held.order : step] if block in enclosing)
            if apart < lap:
                continue
            if not chan.empty:
                raise ProtocolError(
                    f"{trace.role_name}: {chan.name}.{op}() at {user_site()} reuses a one-way stage "
                    f"still held by {held.what} at {held.site}; close it first"
                )
            where = (op, user_site(), apart)
            if held.closed_at is not None:  # it signals in a later trip of this loop
                if not held.closed_op.endswith("(raw signal)"):
                    self._hold_error(held, *where, close=f"{held.closed_op} in the last trip")
            elif held.held_across is None:
                held.held_across = where

    def _hold_error(self, held, op: str, site: str, apart: int, close: str | None = None):
        chan = self._chan
        lap = "slot" if chan.fixed else f"{chan.n}-stage ring"
        stages = -(-(apart + 1) // self._stride) * self._stride  # round-robin: a multiple of k
        fix = "" if chan.fixed or close else f", or give {chan.name} at least {stages} stages"
        close = close or f"{held.closed_op} at {held.closed_at}"
        raise ProtocolError(
            f"{self._trace.role_name}: {chan.name}.{op}() at {site} takes an epoch at least "
            f"{apart} after {held.what} opened at {held.site}, which this role holds until "
            f"{close}. On a {lap} that epoch is ready only after the held one is handed back, "
            f"so the wait never returns (deadlock). Hand it back first{fix}"
        )

    def _current(self, slot: int | None):
        """(index, phase, label) for the validated slot, without advancing."""
        self._check_current()
        if not self._chan.fixed:
            return self._state.index, self._state.phase, "i"
        return slot, (self._state >> slot) & 1, slot

    def _check_slot(self, slot, op):
        chan, who = self._chan, self._trace.role_name
        if not chan.fixed:
            if slot is not None:
                raise ProtocolError(f"{who}: ring {chan.name}.{op}() takes no slot")
            return
        if not isinstance(slot, int):
            raise ProtocolError(
                f"{who}: {chan.name}.{op}(slot) needs a Python int slot (use "
                f"cutlass.range_constexpr), got {type(slot).__name__}"
            )
        if not 0 <= slot < chan.n:
            raise ProtocolError(f"{who}: {chan.name} has {chan.n} slots, got {slot}")
        if self._bound is not None and slot != self._bound:
            raise ProtocolError(
                f"{who}: this {chan.name} end is bound to slot {self._bound}, but {op}({slot}) "
                f"was called at {user_site()}"
            )

    def _epoch(self, key):
        """Trace-time identity of the epoch the end's next use of ``key`` (a slot, None for a
        ring) takes, within one dynamic region."""
        return self._rec.resets, self._rec.taken(key)

    def _probeable(self, op: str):
        if self._chan.named:
            raise ProtocolError(
                f"{self._trace.role_name}: {self._chan.name}.{op}() at {user_site()}: a "
                "named-barrier channel cannot be probed or previewed; waiting on a named "
                "barrier (bar.sync) is an arrival that joins the handoff"
            )

    def _probe(self, slot, op: str, bar) -> Token:
        """One ``mbarrier.try_wait.parity`` on ``bar(index)`` for the end's next use."""
        self._probeable(op)
        self._check_slot(slot, op)
        index, phase, label = self._current(slot)
        self._trace.record(self._chan.name, op, label)
        token = Token(self, slot, mbarrier_try_wait(bar(index), phase, scope=self._wait_scope()))
        token._minted = True
        return token

    def _take_token(self, token, slot, op: str):
        """Check that ``token`` is this end's probe of the epoch ``op`` is about to take, and
        return its readiness."""
        chan, who, site = self._chan, self._trace.role_name, user_site()
        probe = "try_acquire" if isinstance(self, ProducerEnd) else "try_wait"
        where = f"{who}: {chan.name}.{op}(token=...) at {site}"
        if chan.named:
            raise ProtocolError(f"{where}: a named-barrier channel has no tokens")
        if not isinstance(token, Token):
            raise ProtocolError(
                f"{where} takes the Token returned by {chan.name}.{probe}(), got "
                f"{type(token).__name__}. Carry the Token through the loop, or wait on "
                "the end's barrier with raw code."
            )
        if token._rec is not self._rec:
            raise ProtocolError(
                f"{where} got a token of the {token._what} (probed at {token._site}); a token "
                "serves only the end that probed it"
            )
        if not token._minted:
            raise ProtocolError(f"{where}: this token was not returned by {chan.name}.{probe}()")
        self._check_slot(slot, op)
        if token._key != slot:
            raise ProtocolError(f"{where}: the token probed slot {token._key} (at {token._site}), not {slot}")
        if token._stale is not None:
            raise ProtocolError(
                f"{where}: the token probed at {token._site} was carried through a loop or "
                f"branch, and {token._stale}; carry a token only from a probe after the "
                "end's last acquire/wait, or probe in the region that consumes it"
            )
        if token._epoch != self._epoch(slot):
            raise ProtocolError(
                f"{where}: stale token probed at {token._site}; an acquire/wait on this end (or "
                "raw end.state access) since the probe may have moved it to another epoch"
            )
        if token._block != current_block():
            raise ProtocolError(
                f"{where}: the token probed at {token._site} is used in a different dynamic "
                "region (loop or branch), where it may not name the epoch this wait takes; "
                "probe in the region that consumes it"
            )
        body = token._carried_in
        if body is not None:  # the next iteration's value is traced after this use
            rec, key = self._rec, slot

            def check_back_edge():
                stale = _stale_back_edge(rec, key, body)
                if stale is not None:
                    raise ProtocolError(f"{where}: the token carried by the loop: {stale}")

            self._trace.checks.append(check_back_edge)
        return token.ready

    def _span(self, slot, op: str, skip) -> Span:
        """Take the next stage for ``span``, without waiting for it."""
        chan, producer = self._chan, isinstance(self, ProducerEnd)
        if not chan.empty:
            raise ProtocolError(f"{chan.name}.span() is not supported with empty=False")
        if chan.named or (producer and isinstance(chan.producer, Tma)):
            kind = "a named-barrier channel" if chan.named else "a Tma producer"
            raise ProtocolError(
                f"{self._trace.role_name}: {chan.name}.span() at {user_site()}: {kind} cannot "
                "hold a span (a named wait is an arrival, and a Tma producer arms its stage "
                "when it acquires); use an ordinary handle"
            )
        self._check_slot(slot, op)
        index, phase, label = self._next(slot)
        self._trace.record(chan.name, op, label, order=self._rec.taken(slot) - 1, span=True)
        return Span(self, index, phase, label, producer, skip)

    def _take(self, slot, token, op: str, skip):
        """Take the next stage for ``acquire``/``wait``: check ``token`` before advancing, then
        wait for empty (producer) or full (consumer). Only an mbarrier wait may be skipped when
        the token's probe found it ready. Returns (index, phase, label)."""
        if token is None:
            self._check_slot(slot, op)
            ready = None
        else:
            ready = self._take_token(token, slot, op)
        self._check_hold(slot, op)
        index, phase, label = self._next(slot)
        chan, producer = self._chan, isinstance(self, ProducerEnd)
        self._trace.record(chan.name, op, label, order=self._rec.taken(slot) - 1)
        if producer and not chan.empty:
            return index, phase, label
        if chan.named:
            self._check_turn("producer" if producer else "consumer", op)
            barriers = chan.empty_barriers if producer else chan.full_barriers
            self._named_wait(barriers, index, op, skip, skip)
        else:
            with wait_range(self._trace, f"{chan.name}.{op}"):
                bar = self._empty(index) if producer else self._full(index)
                _wait(bar, phase, ready, chan.wait, self._wait_scope())
            after_sync(self._trace, skip)
        return index, phase, label


class ProducerEnd(_End):
    def try_acquire(self, slot=None) -> Token:
        """Probe once whether the stage the next ``acquire`` takes is empty, without advancing
        or arming. The probe (``mbarrier.try_wait``) may suspend the thread for a
        hardware-dependent time: it is one probe, not a latency bound."""
        return self._probe(slot, "try_acquire", self._empty)

    def acquire(
        self, slot=None, *, bytes: int | Int32 | None = None, token=None, skip_fence=None, reason=None
    ) -> Handle:
        """Wait until the stage is empty; returns a handle to commit or retire. ``token``: this
        end's ``try_acquire()`` of the same stage; the wait runs only if that probe failed. A
        ``Tma`` producer arms the stage's bytes here either way, once. With ``empty=False``,
        acquire advances without waiting and takes no probe token.

        ``bytes`` (``Tma`` producers): what this stage's copies land in each producing CTA's SMEM, at
        most ``Tma.tx_bytes`` (the default); half the pair's total when both CTAs of a pair complete one
        barrier. A Python int is checked against the copies; an ``Int32``, which every lane must agree
        on, leaves the stage unverified (``tma.py``).

        ``skip_fence="after"`` drops the tcgen05 thread-sync fence after the wait,
        ``"before"`` the ones before the handle's arrivals (TMA arming, a named wait, the
        closing commit), ``"both"`` all of them; ``reason`` says why the role needs none there
        (``docs/warpdrive/guarantees.md``, thread-sync)."""
        if bytes is not None:
            bytes = self._stage_bytes(bytes)
        skip = fence_skip(skip_fence, reason, f"{self._chan.name}.acquire")
        index, phase, label = self._take(slot, token, "acquire", skip)
        if isinstance(self._chan.producer, Tma):  # never a named channel (Threads only)
            scope = self._chan.scope
            self._arm(self._full(index), scope.tx if bytes is None else bytes * scope.tx_ctas, skip)
        handle = Handle(self, index, phase, label, True, skip=skip)
        handle.rec.stage_bytes = bytes
        return handle

    produce = acquire  # ``with end.produce(...) as h:`` reads better for nested scopes

    def span(self, slot=None, *, skip_fence=None, reason=None) -> Span:
        """Take the next stage without waiting, to fill it across the iterations of a counted
        loop: ``begin(i)`` waits until it is empty in the first iteration, ``commit(i)``
        publishes it in the last (``commit()`` after the loop). ``skip_fence`` as for
        ``acquire``."""
        return self._span(slot, "acquire", fence_skip(skip_fence, reason, f"{self._chan.name}.span"))

    def _stage_bytes(self, nbytes) -> int | Int32:
        """Validate ``acquire(bytes=...)`` before it changes the end."""
        chan, where = self._chan, f"{self._trace.role_name}: {self._chan.name}.acquire(bytes=...) at {user_site()}"
        if not isinstance(chan.producer, Tma):
            raise ProtocolError(f"{where} needs a Tma producer: no other mechanism counts bytes")
        if "tx" in (chan.override or {}):
            raise ProtocolError(f"{where}: the channel's tx override already sets the bytes of every stage")
        if type(nbytes) is int:
            if not 0 < nbytes <= chan.producer.tx_bytes:
                raise ProtocolError(f"{where}: {nbytes} is outside 1..{chan.producer.tx_bytes}, the Tma maximum")
            return nbytes
        if isinstance(nbytes, ir.Value) and nbytes.type == Int32.mlir_type:
            return Int32(nbytes)  # cutlass.select_ returns the bare IR value
        if not isinstance(nbytes, Int32):
            raise ProtocolError(f"{where} takes a Python int or an Int32, got {type(nbytes).__name__}")
        return nbytes

    def _arm(self, full, tx: int | Int32, skip=None):
        """Expect ``tx`` bytes on every waited full barrier. In a cross-CTA channel one CTA arms each
        barrier, once, with the bytes of every CTA's copies that complete there, as CUTLASS's
        ``PipelineTmaUmma`` does."""
        scope = self._chan.scope
        before_sync(self._trace, skip)  # arming is an arrival
        if not scope.pair:
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(full, tx)
            return
        arms = {r: cs for r, cs in self.targets.items() if cs}
        if all(cs == (r,) for r, cs in arms.items()):
            targets = (None,)  # each arming CTA arms its own barrier
        else:  # one CTA arms the barriers of its targets (rank 0's work-ring publication)
            ((rank, targets),) = arms.items()
            targets = tuple(None if c == rank else c for c in targets)
        if len(arms) == len(self.ctas):
            _arm_targets(full, tx, targets)
        else:
            _arm_if(full, tx, targets, tuple(arms), self._chan.cluster.size)

    def tail(self, *, skip_fence=None, reason=None):
        """Wait until every stage this end filled has been released. The layer emits this at
        role exit when the channel's ``scope.tail`` is set.
        ``skip_fence="after"`` and ``reason`` as for ``acquire``."""
        if not self._chan.empty:
            raise ProtocolError(f"{self._chan.name}.tail() has no EMPTY to wait for with empty=False")
        if self._chan.named:
            raise ProtocolError(f"{self._chan.name}.tail() needs empty mbarriers, not sync='named'")
        skip = fence_skip(skip_fence, reason, f"{self._chan.name}.tail", ("after",))
        self._check_current()
        self._trace.record(self._chan.name, "tail", None)
        n = self._chan.n
        scope = self._wait_scope()
        # Spin whatever the channel's wait mode: ptxas can otherwise take the phase left by the role's
        # loop as lane-varying, and wrap other roles' TMA and MMA instructions in loops over lanes.
        with wait_range(self._trace, f"{self._chan.name}.tail"):
            if self._chan.fixed:
                # Only slots this end acquired: another instance's slot keeps its own parity.
                for j in sorted(self._rec.steps):
                    _spin_wait(self._empty(j), (self._state >> j) & 1, scope)
            else:
                st = self._state.clone()
                # Only drain this producer's stages, even when another producer ends earlier.
                for _ in range(n // self._stride):
                    _spin_wait(self._empty(st.index), st.phase, scope)
                    advance_state(st, self._stride)
        after_sync(self._trace, skip)


class ConsumerEnd(_End):
    def try_wait(self, slot=None) -> Token:
        """Probe once whether the stage the next ``wait`` takes is full, without advancing. The
        probe (``mbarrier.try_wait``) may suspend the thread for a hardware-dependent time: it
        is one probe, not a latency bound."""
        return self._probe(slot, "try_wait", self._full)

    def wait(self, slot=None, *, token=None, skip_fence=None, reason=None) -> Handle:
        """Wait until the stage is full; returns a handle to release. ``token``: this end's
        ``try_wait()`` of the same stage; the wait runs only if that probe failed.
        ``skip_fence`` as for ``acquire`` (``"before"``: the release's fence)."""
        skip = fence_skip(skip_fence, reason, f"{self._chan.name}.wait")
        index, phase, label = self._take(slot, token, "wait", skip)
        handle = Handle(self, index, phase, label, False, skip=skip)
        if self._rec.previews:  # never on a named channel, which cannot peek
            self._adopt(slot, handle.rec)
        return handle

    consume = wait

    def consume_unread(self, slot=None, *, skip_fence=None, reason=None):
        """Wait for the next epoch and release it at once, without accessing it: a joining
        consumer passing over an epoch another role or instance processes. If this end never
        peeks at this ring (or fixed slot), the pass omits the channel's release fences. If it
        can peek, every pass keeps them: a different trip or branch may have read this epoch.
        ``skip_fence`` as for ``wait``."""
        handle = self.wait(slot, skip_fence=skip_fence, reason=reason)
        close = handle._close(False, "release")
        # A peek traced *later* may reach this release across a loop backedge. Start fenced;
        # elide only once the entire role proves this end/slot preview-free. Keep the
        # per-lane fences and their Umma warp sync together, outside the EMPTY arrival.
        kinds = self._chan.fences("consumer", self._role)
        region = None
        if kinds:
            region = scf.ExecuteRegionOp([])
            with ir.InsertionPoint(region.region.blocks.append()):
                self._signal_fences(self._chan.mechanism("consumer", self._role), kinds, handle._skip)
                scf.YieldOp([])

        def elide_if_never_peeked():
            if slot not in self._rec.peeked_slots:
                if region is not None:
                    region.erase()
                close.data["fenced"] = False

        self._trace.checks.append(elide_if_never_peeked)
        self._signal(handle.index, fenced=False, skip=handle._skip)

    def span(self, slot=None, *, skip_fence=None, reason=None) -> Span:
        """Take the next stage without waiting, to read it across the iterations of a counted
        loop: ``begin(i)`` waits until it is full in the first iteration, ``release(i)`` hands
        it back in the last (``release()`` after the loop). ``skip_fence`` as for ``wait``."""
        span = self._span(slot, "wait", fence_skip(skip_fence, reason, f"{self._chan.name}.span"))
        if self._rec.previews:
            self._adopt(slot, span.rec)
        return span

    def skip(self, n: int | Int32 = 1):
        """Exclusive ring: advance past ``n`` epochs other consumers own, without waiting or
        arriving (``advance_state(state, n)``). Outstanding try tokens of this end go stale,
        and an unadopted preview raises. ``n`` is a positive Python int or a dynamic ``Int32``
        (at least 0); a dynamic count leaves the ring's ownership check unverified."""
        chan, who, site = self._chan, self._trace.role_name, user_site()
        if not chan.exclusive:
            mode = "round-robin" if self._stride > 1 else "joining"
            raise ProtocolError(
                f"{who}: {chan.name}.skip() at {site}: only consumers of an exclusive ring "
                f"(consumer_sharing=Sharing.EXCLUSIVE) skip epochs; {mode} consumers take every "
                "epoch they are bound to"
            )
        dynamic = isinstance(n, Int32)
        if not dynamic and (type(n) is not int or n < 1):
            raise ProtocolError(
                f"{who}: {chan.name}.skip({n!r}) at {site}: the skip count must be a positive "
                "Python int or a dynamic Int32"
            )
        if self._rec.previews:
            raise ProtocolError(
                f"{who}: {chan.name}.skip() at {site} with an unconsumed preview "
                f"({self._rec.previews[0].describe()} at {self._rec.previews[0]._site}): the "
                "next wait would take another epoch than the one previewed"
            )
        self._check_current()
        self._trace.record(chan.name, "skip", None, count=None if dynamic else n)
        advance_state(self._state, n)
        self._advanced(None, 0 if dynamic else n)

    def peek(self, slot=None, *, skip_fence=None, reason=None) -> Preview:
        """Wait until the stage the next ``wait`` takes is full and return a read-only
        ``Preview`` of it, without advancing, arriving or opening a handle.
        ``skip_fence="after"`` and ``reason`` as for ``wait``."""
        skip = fence_skip(skip_fence, reason, f"{self._chan.name}.peek", ("after",))
        self._probeable("peek")
        self._check_slot(slot, "peek")
        index, phase, label = self._current(slot)
        self._check_hold(slot, "peek")
        self._trace.record(self._chan.name, "peek", label)
        with wait_range(self._trace, f"{self._chan.name}.peek"):
            _parity_wait(self._full(index), phase, self._chan.wait, self._wait_scope())
        after_sync(self._trace, skip)
        preview = Preview(self, index, phase, slot)
        self._rec.previews.append(preview)
        self._rec.peeked_slots.add(slot)
        self._trace.opened(preview._life)
        return preview

    def _adopt(self, slot, rec: HandleRecord):
        """The wait taking ``slot``'s next epoch owns the previews of that epoch."""
        for preview in [p for p in self._rec.previews if p._key == slot]:
            if preview._resets != self._rec.resets:
                raise ProtocolError(
                    f"{self._trace.role_name}: {preview.describe()} taken at {preview._site}: "
                    f"end.state was read or assigned before the wait at {rec.site}, so that "
                    "wait may take another epoch than the one previewed"
                )
            preview._adopt(rec)
            self._rec.previews.remove(preview)
            self._trace.closed(preview._life, "adopted")


def _region_op(block) -> str | None:
    try:
        return block.owner.operation.name
    except (AttributeError, ValueError, RuntimeError):
        return None


def _counted_loop(block) -> tuple[ir.Value, int] | None:
    """``(index, trips)`` if ``block`` is the body of an ``scf.for`` over the constants
    ``0, 1, ..., trips - 1`` with at least one trip; None for any other region or bounds."""
    try:
        loop = block.owner.operation
        if loop.name != "scf.for":
            return None
        bounds = []
        for bound in list(loop.operands)[:3]:  # lower, upper, step; then carried values
            constant = bound.owner  # the defining op, or the block of a block argument
            if isinstance(constant, ir.Block) or constant.name != "arith.constant":
                return None
            bounds.append(constant.attributes["value"].value)
    except (AttributeError, ValueError, RuntimeError):
        return None
    lower, upper, step = bounds
    return (block.arguments[0], upper) if lower == 0 and step == 1 and upper >= 1 else None


def _stale_back_edge(rec: _EndRecord, key, body) -> str | None:
    """Why a token a loop ``body`` passes to its next iteration (or out of the loop) may not
    name the end's next epoch: an acquire/wait on the end after its probe. None if fresh."""
    for block, k, why, site in rec.token_exports:
        if block == body and k == key and why is not None:
            return f"the value one iteration passes to the next (probed at {site}) is stale: {why}"
    return None


def advance_state(state: pipeline.PipelineState, count: int | Int32) -> pipeline.PipelineState:
    """Advance ``state`` in place by ``count`` epochs and return it. ``count`` is a positive
    Python int or a dynamic ``Int32`` (at least 0). On CuTeDSL 4.8 this is
    ``state.advance(count)``; 4.6 and 4.7 advance one epoch per call, so there it applies 4.8's
    index, phase and count arithmetic.

    A dynamic loop carries a state only if its body reassigns it or calls a method on it, so
    reassign the result there: ``st = advance_state(st, 2)``."""
    if not isinstance(count, Int32) and count < 1:
        raise ValueError(f"advance_state: a Python int count must be at least 1, got {count!r}")
    if not isinstance(count, Int32) and count == 1:
        state.advance()
        return state
    if NATIVE_MULTI_ADVANCE:
        state.advance(count)
        return state
    state._count += count
    state._index += count
    phase_flips = state._index // state.stages
    state._index = state._index % state.stages
    state._phase ^= phase_flips % 2
    return state


@cute.jit
def _arrive_local_or_remote(bar, target):
    if cluster_rank() == Int32(target):
        mbarrier_arrive(bar)
    else:
        mbarrier_arrive(bar, target, scope="cluster")


def _wait(bar, phase, ready, mode: str, scope: str):
    """Blocking parity wait on ``bar``; with a probe's ``ready``, only if the probe failed."""
    if ready is None:
        _parity_wait(bar, phase, mode, scope)
    else:
        if_generate(ready == 0, lambda: _parity_wait(bar, phase, mode, scope))


def _parity_wait(bar, phase, mode: str, scope: str):
    """Wait for ``bar`` to complete phase ``phase``: ``"suspend"`` with the suspend-time hint,
    ``"spin"`` by retrying a hint-less ``try_wait`` (``Channel.wait``)."""
    if mode == "spin":
        _spin_wait(bar, phase, scope)
    elif mode == "spin_loop":
        _spin_loop(bar, phase, scope)
    else:
        mbarrier_wait(bar, phase, scope=scope)


@cute.jit
def _spin_loop(bar, phase, scope: cutlass.Constexpr):
    # Keep one probe site on the KDA recurrence paths.
    while not mbarrier_try_wait(bar, phase, scope=scope):
        pass


@cute.jit
def _spin_wait(bar, phase, scope: cutlass.Constexpr):
    # The peeled first probe is the fast path of a satisfied wait: a single-site loop is smaller
    # but made the GDN backward summary 4% slower (229.0 vs 220.9 us at 1x131072 H2).
    ready = mbarrier_try_wait(bar, phase, scope=scope)
    while not ready:
        ready = mbarrier_try_wait(bar, phase, scope=scope)


def _named_sync(barrier_id, threads: int):
    """Unaligned ``barrier.cta.sync``: roles reach a named barrier (a channel's, a
    ``NamedBarrier``, TMEM teardown) from different code sites, and lanes of one warp may
    arrive from divergent paths."""
    _nvvm.barrier_cta_sync(Int32(barrier_id).ir_value(), thread_count=Int32(threads).ir_value(), aligned=False)


def _named_arrive(barrier_id, threads: int):
    cute.arch.barrier_arrive(barrier_id=barrier_id, number_of_threads=threads, aligned=False)


@cute.jit
def _named_arrive_if(cond, barrier_id: cutlass.Constexpr, threads: cutlass.Constexpr):
    if cond:
        _named_arrive(barrier_id, threads)


def cluster_rank():
    """This CTA's cluster rank without the warp-uniform hint (safe in divergent code)."""
    return cute.arch.block_idx_in_cluster()


def _arm_targets(full, tx: int | Int32, targets):
    """Arm each target: None (this CTA) or a rank."""
    with cute.arch.elect_one():
        for cta in targets:
            if cta is None:
                cute.arch.mbarrier_arrive_and_expect_tx(full, tx)
            else:
                cute.arch.mbarrier_arrive_and_expect_tx(full, tx, cta)


@cute.jit
def _arm_if(
    full,
    tx: int | Int32,
    targets: cutlass.Constexpr,
    ctas: cutlass.Constexpr,
    size: cutlass.Constexpr,
):
    """Arm ``targets`` only from the CTAs in ``ctas`` (a pair's leader)."""
    if rank_in(cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster()), ctas, size):
        _arm_targets(full, tx, targets)


class TurnEnd:
    """One role instance's seat at a turnstile. The phase bit is loop-carried."""

    def __init__(self, ts: Turnstile, bars, seat: int, trace, phase):
        self._ts, self._bars, self._seat, self._trace, self._phase = ts, bars, seat, trace, phase

    def __extract_mlir_values__(self):
        return [self._phase.ir_value()]

    def __new_from_mlir_values__(self, values):
        return TurnEnd(self._ts, self._bars, self._seat, self._trace, Int32(values[0]))

    def turn(self, *, skip_fence=None, reason=None):
        """``with seat.turn():`` runs the body when it is this seat's turn, then passes it on.
        ``skip_fence`` drops the thread-sync fence after the turn's wait (``"after"``), before
        its pass (``"before"``) or both, as for ``acquire``."""
        return _TurnScope(self, fence_skip(skip_fence, reason, f"{self._ts.name}.turn"))


class _TurnScope:
    def __init__(self, end: TurnEnd, skip=None):
        self._end, self._skip = end, skip

    def __enter__(self):
        e = self._end
        e._trace.open_turns.add(e._ts.name)
        if e._ts.enabled:
            e._trace.record(e._ts.name, "turn", e._seat)
            with wait_range(e._trace, f"{e._ts.name}.turn"):
                cute.arch.mbarrier_wait(e._bars + e._seat, e._phase)
            after_sync(e._trace, self._skip)

    def __exit__(self, exc_type, exc, tb):
        e = self._end
        e._trace.open_turns.discard(e._ts.name)
        if exc_type is None and e._ts.enabled:
            nxt = (e._seat + 1) % len(e._ts.parties)
            before_sync(e._trace, self._skip)
            cute.arch.mbarrier_arrive(e._bars + nxt)
            e._phase = e._phase ^ 1
            e._trace.record(e._ts.name, "pass", nxt)
        return False
