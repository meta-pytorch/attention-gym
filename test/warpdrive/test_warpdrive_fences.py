"""Fence defaults and explicit overrides must cover the annotated access pairs."""

import itertools
import warnings
from types import SimpleNamespace

import pytest

pytest.importorskip("cutlass.cute")

import cutlass
from cutlass import cute
from cutlass._mlir import ir
from kernel_ptx import compile_ptx
from protocol_probe import compile_probe

from attn_gym.testing.warpdrive import alias_section
from attn_gym.warpdrive import (
    Consumer,
    Instance,
    Producer,
    ProtocolError,
    Ring,
    Slots,
    SmemPlan,
    Threads,
    Tma,
    Tmem,
    TmemPlan,
    Umma,
    Warps,
    WarpSpecialized,
    channels,
    fence_async_shared,
    protocol,
    role,
    thread_sync,
    unchecked,
)
from attn_gym.warpdrive.fences import RULES, Access, required

AGENT_ACCESSES = [Access(a, w) for a in ("threads", "tma", "umma") for w in (False, True)]
THREAD_MECHS = (Threads, Warps)


# Host-only: the table and every channel's derived fences


# (storage, signalling access, next access) -> required fence.
# Other pairs need none of the fence kinds modeled here.
NEEDS = {
    ("smem", Access("threads", True), Access("umma", False)): "smem_async",
    ("smem", Access("threads", True), Access("tma", False)): "smem_async",
    ("smem", Access("threads", False), Access("tma", True)): "smem_async",
    ("smem", Access("threads", True), Access("tma", True)): "smem_async",
    ("tmem", Access("threads", True), Access("threads", False)): "tmem_store",
    ("tmem", Access("threads", True), Access("threads", True)): "tmem_store",
    ("tmem", Access("threads", True), Access("umma", False)): "tmem_store",
    ("tmem", Access("threads", True), Access("umma", True)): "tmem_store",
    ("tmem", Access("threads", False), Access("threads", True)): "tmem_load",
    ("tmem", Access("threads", False), Access("umma", True)): "tmem_load",
}


def test_rule_table_matches_the_reviewed_pairs():
    for storage, mine, other in itertools.product(("smem", "tmem"), AGENT_ACCESSES, AGENT_ACCESSES):
        expected = NEEDS.get((storage, mine, other))
        got = required(storage, [mine], [other])
        assert got == ((expected,) if expected else ()), (storage, mine, other)


def test_every_rule_cites_a_reason():
    assert all(rule.reason and rule.citation for rule in RULES)


def _external(side):
    if side is None:
        return {}
    return {
        "external": side,
        "override": {"full_counts" if side == "producer" else "empty_counts": 1},
    }


class CustomTma(Tma):
    pass


LOCAL_PRODUCERS = [Tma(128), CustomTma(128), Umma, Threads, Warps]
CONSUMERS = [Umma, Threads, Warps]
PER_ROLE_CONSUMERS = [
    {"mma": Umma, "cuda": Threads},
    {"mma": Umma, "cuda": Warps},
    {"a": Threads, "b": Warps},
]


def _expected(producer, consumer, storage, external):
    """The configuration view of the table, stated by hand."""
    consumers = consumer.values() if isinstance(consumer, dict) else [consumer]
    tma = isinstance(producer, Tma)
    release = tma and any(m in THREAD_MECHS for m in consumers) and external != "consumer"
    commit = producer in THREAD_MECHS and Umma in consumers and storage is not None and external != "producer"
    return ("smem_async",) if commit else (), ("smem_async",) if release else ()


@pytest.mark.parametrize(
    "producers, consumers, external_sides",
    [
        (LOCAL_PRODUCERS, CONSUMERS, (None, "producer", "consumer")),
        (LOCAL_PRODUCERS, PER_ROLE_CONSUMERS, (None, "producer")),
        ([Tma(128, multicast="n")], CONSUMERS, (None,)),
    ],
    ids=["uniform", "per_role", "multicast"],
)
def test_derived_fences_for_every_channel_configuration(producers, consumers, external_sides):
    """Accepted mechanisms, storage and external sides preserve defaults and replacements."""
    x = SmemPlan().buffer("X", cutlass.Int32, align=128)
    for producer, consumer, storage, external in itertools.product(producers, consumers, (None, x), external_sides):
        ring = Ring(2, producer, consumer, buffer=storage, **_external(external))
        want = _expected(producer, consumer, storage, external)
        assert (ring.derived_commit_fence, ring.derived_release_fence) == want, ring
        assert (ring.commit_fence, ring.release_fence) == want
        if not isinstance(producer, Tma) and external is None:
            replaced = Ring(2, producer, consumer, buffer=storage, commit_fence=())
            assert replaced.derived_commit_fence == want[0] and replaced.commit_fence == ()


def test_named_barrier_needs_no_channel_fences():
    x = SmemPlan().buffer("X", cutlass.Int32)
    named = Ring(2, Threads, Threads, sync="named", buffer=x)
    assert (named.commit_fence, named.release_fence) == ((), ())


@pytest.mark.parametrize("opening", ["after", "both"])
@pytest.mark.parametrize("closing", [None, "after"])
def test_named_commit_wait_has_its_own_after_fence(monkeypatch, opening, closing):
    """Skipping the acquire wait's fence must not weaken a later FULL rendezvous."""
    events = []
    monkeypatch.setattr(protocol, "_SEEN", [])
    monkeypatch.setattr(thread_sync, "tcgen05_before_thread_sync", lambda: events.append("before"))
    monkeypatch.setattr(thread_sync, "tcgen05_after_thread_sync", lambda: events.append("after"))
    monkeypatch.setattr(channels, "_named_sync", lambda barrier, count: events.append(barrier))
    chan = Slots(1, Threads, Threads, sync="named")
    chan.empty_barriers = (SimpleNamespace(_allocated_id=lambda: "empty", threads=64),)
    chan.full_barriers = (SimpleNamespace(_allocated_id=lambda: "full", threads=64),)
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.create()
        with ir.InsertionPoint(module.body):
            trace = protocol.RoleTrace("producer", None)
            trace.tcgen05 = True
            end = channels.ProducerEnd(chan, None, {}, trace, None, 0)
            handle = end.acquire(0, skip_fence=opening, reason="another fence after EMPTY")
            handle.commit(wait=True, skip_fence=closing, reason="another fence after FULL")
    assert events[events.index("full") + 1 :] == (["after"] if closing is None else [])
    assert "after" not in events[: events.index("full")]


# Trace-time check of explicit fences


def trace(op: WarpSpecialized) -> list[str]:
    """Compile ``op`` uncached, returning the fence-check warnings."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        compile_probe.__wrapped__(op)
    return [str(w.message) for w in caught if "fence check" in str(w.message)]


def verdict(op, chan: str, key: str) -> str | None:
    return op.checks().fences.get((chan, key))


class Model(WarpSpecialized):
    # The models are access patterns, not complete protocols, so their epochs need not balance.
    liveness_check = "off"

    def layouts(self):
        return {"X": cute.make_layout((32, 2))}

    @cute.kernel
    def kernel(self, n: cutlass.Int32):
        self.begin_roles(layouts=self.layouts())
        self.run_roles(SimpleNamespace(n=n))

    @cute.jit
    def __call__(self, unused: cute.Tensor, n: cutlass.Int32, stream):
        self.kernel.set_name_prefix("warpdrive_fence_model")
        self.kernel(n).launch(grid=(1, 1, 1), block=(self.num_threads, 1, 1), stream=stream)


class RefilledRing(Model):
    """TMA refill needs a proxy fence after generic reads of the same stage.

    With no declared overlap, only the fence check catches ``release_fence=()``.
    """

    def __init__(self, release_fence, mode: str = "annotated", alias_check: str = "warn", renamed=False):
        self.mode = mode
        self.alias_check = alias_check
        self.smem_plan = SmemPlan()
        x = self.smem_plan.buffer("X", cutlass.Int32, align=128)
        self.ring = Ring(2, Tma(128), Warps, buffer={"tile": x} if renamed else x, release_fence=release_fence)

    @role(warps=0)
    @cute.jit
    def load(self, ctx, *, ring: Producer):
        for _ in cutlass.range(ctx.n, unroll=1):
            with ring.produce():
                pass
        return ring

    @role(warps=1)
    @cute.jit
    def compute(self, ctx, *, ring: Consumer):
        for _ in cutlass.range(ctx.n, unroll=1):
            if cutlass.const_expr(self.mode == "span"):
                h = ring.span()
                for i in cutlass.range(2):
                    h.begin(i)
                    h.access(read=True)
                    h.release(i)
            elif cutlass.const_expr(self.mode == "raw_release"):
                h = ring.wait()
                h.access(read=True)
                h.release(signal=False)
                cute.arch.mbarrier_arrive(h.empty_barrier)
            else:
                with ring.consume() as h:
                    if cutlass.const_expr(self.mode == "unannotated"):
                        h.data[cute.arch.lane_idx()] += 1
                    elif cutlass.const_expr(self.mode == "opted_out"):
                        with unchecked("fence", reason="test: fenced by a raw protocol"):
                            h.access(read=True)
                    elif cutlass.const_expr(self.mode == "fenced_in_branch"):
                        if ctx.n > 1:
                            h.access(read=True)
                            fence_async_shared()
                    else:
                        h.access(read=True)
                    if cutlass.const_expr(self.mode == "hand_fenced"):
                        fence_async_shared()
                    elif cutlass.const_expr(self.mode == "conditional_fence"):
                        if ctx.n > 1:
                            fence_async_shared()
                    elif cutlass.const_expr(self.mode == "loop_fence"):
                        for _ in cutlass.range(ctx.n, unroll=1):
                            fence_async_shared()
        return ring


@pytest.mark.parametrize("renamed", [False, True])
def test_release_fence_opt_out_before_a_tma_refill_is_a_missing_fence(renamed):
    op = RefilledRing((), renamed=renamed)
    warned = trace(op)
    assert verdict(op, "ring", "release_fence") == "missing fence"
    assert len(warned) == 1 and "ring release_fence" in warned[0], warned
    text = op.describe()
    assert "ring release_fence none  missing fence" in text, text
    assert "missing smem_async: compute read X by threads" in text, text
    assert "tma write" in text, text


def test_strict_mode_raises_on_a_missing_fence():
    with pytest.raises(ProtocolError, match="fence check"):
        trace(RefilledRing((), alias_check="strict"))


@pytest.mark.parametrize(
    "fence, mode, expected",
    [
        (None, "annotated", None),  # derived: nothing to check
        ("smem_async", "annotated", "covered"),
        ((), "hand_fenced", "covered"),
        ((), "unannotated", "unverified"),
        ((), "opted_out", "unverified"),
        ((), "raw_release", "unverified"),
        ((), "conditional_fence", "unverified"),
        ((), "loop_fence", "unverified"),
        ("smem_async", "span", "covered"),
        ((), "fenced_in_branch", "covered"),
    ],
    ids=[
        "derived",
        "explicit",
        "hand_fenced",
        "unannotated",
        "opted_out",
        "raw_release",
        "conditional_fence",
        "loop_fence",
        "span_own_fence",
        "fenced_in_branch",
    ],
)
def test_refilled_ring_verdicts(fence, mode, expected):
    op = RefilledRing(fence, mode)
    assert trace(op) == []
    assert verdict(op, "ring", "release_fence") == expected, op.describe()
    if mode == "opted_out":
        assert "unchecked fence @" in op.describe()


def test_alias_check_off_skips_the_fence_check():
    op = RefilledRing((), alias_check="off")
    assert trace(op) == []
    assert op.checks().fences == {}


class StoresForAsyncReader(Model):
    """Threads write the stage for an async reader: an MMA consumer (implied by its
    mechanism) or a thread role that TMA-stores the stage (declared with ``by="tma"``)."""

    def __init__(self, consumer, commit_fence, renamed=False, annotation="read"):
        self.smem_plan = SmemPlan()
        x = self.smem_plan.buffer("X", cutlass.Int32, align=128)
        self.ring = Ring(2, Threads, consumer, buffer={"tile": x} if renamed else x, commit_fence=commit_fence)
        self.tma_store = consumer is Threads
        self.annotation = annotation

    @role(warps=0)
    @cute.jit
    def write(self, ctx, *, ring: Producer):
        for _ in cutlass.range(ctx.n, unroll=1):
            with ring.produce() as h:
                h.access(write=True)
        return ring

    @role(warps=1)
    @cute.jit
    def read(self, ctx, *, ring: Consumer):
        for _ in cutlass.range(ctx.n, unroll=1):
            with ring.consume() as h:
                if cutlass.const_expr(self.tma_store):
                    if cutlass.const_expr(self.annotation == "read"):
                        h.access(read=True, by="tma")
                    elif cutlass.const_expr(self.annotation == "raw"):
                        h.view()
        return ring


@pytest.mark.parametrize(
    "consumer, fence, expected",
    [
        (Umma, (), "missing fence"),
        (Threads, (), "missing fence"),
        (Threads, "smem_async", "covered"),
    ],
    ids=["umma_opt_out", "tma_store_reader", "tma_store_reader_fenced"],
)
@pytest.mark.parametrize("renamed", [False, True])
def test_commit_fence_against_an_async_reader(consumer, fence, expected, renamed):
    op = StoresForAsyncReader(consumer, fence, renamed=renamed)
    trace(op)
    assert verdict(op, "ring", "commit_fence") == expected, op.describe()


class IndependentStore(StoresForAsyncReader):
    """Publish a shared tile, with an unrelated TMEM write while holding the handle."""

    def __init__(self):
        super().__init__(Threads, "smem_async")
        self.tmem_plan = TmemPlan().region("P", 64)

    @role(warps=0)
    @cute.jit
    def write(self, ctx, *, ring: Producer, tmem: Tmem):
        with ring.produce() as h:
            h.access(write=True)
            tmem.access("P", write=True)
        return ring


class PossibleTmemPeer(IndependentStore):
    @role(warps=1)
    @cute.jit
    def read(self, ctx, *, ring: Consumer, tmem: Tmem):
        with ring.consume() as h:
            h.access(read=True, by="tma")
        return ring


@pytest.mark.parametrize("model, expected", [(IndependentStore, "covered"), (PossibleTmemPeer, "unverified")])
def test_only_tmem_peers_need_a_tmem_access_annotation(model, expected):
    op = model()
    trace(op)
    assert verdict(op, "ring", "commit_fence") == expected, op.describe()


class StoresOverAccumulator(Model):
    """Threads load S and overwrite it with P before MMA reads P and overwrites S.

    Both TMEM waits are required; missing either is unverified because manual waits are invisible.
    """

    def __init__(self, release_fence, *, opt_out_store: bool = False):
        self.opt_out_store = opt_out_store
        self.ring = Ring(1, Umma, Threads, release_fence=release_fence)
        self.tmem_plan = TmemPlan().region("S", 128).alias("P", of="S", offset=64, cols=64)

    def layouts(self):
        return {}

    @role(warps=0)
    @cute.jit
    def mma(self, ctx, *, ring: Producer, tmem: Tmem):
        for _ in cutlass.range(ctx.n, unroll=1):
            with ring.produce():
                tmem.access("P", read=True, by="umma")
                tmem.access("S", write=True, by="umma")
        return ring

    @role(warps=range(1, 5))
    @cute.jit
    def softmax(self, ctx, *, ring: Consumer, tmem: Tmem):
        for _ in cutlass.range(ctx.n, unroll=1):
            with ring.consume():
                tmem.access("S", read=True)
                if cutlass.const_expr(self.opt_out_store):
                    with unchecked("fence", reason="test: fenced by a raw wait"):
                        tmem.access("P", write=True)
                else:
                    tmem.access("P", write=True)
        return ring


@pytest.mark.parametrize(
    "fence, expected, text",
    [
        ("tmem_load", "unverified", "unverified: tmem_store: softmax write P[0] by threads"),
        ("tmem_store", "unverified", "unverified: tmem_load: softmax read S[0] by threads"),
        (("tmem_store", "tmem_load"), "covered", None),
    ],
    ids=["no_store_wait", "no_load_wait", "both"],
)
def test_tmem_release_fence_against_annotated_accesses(fence, expected, text):
    op = StoresOverAccumulator(fence)
    trace(op)
    assert verdict(op, "ring", "release_fence") == expected, op.describe()
    if text:
        assert text in op.describe()


def test_fence_opt_out_still_counts_the_store_for_alias_checks():
    op = StoresOverAccumulator("tmem_load", opt_out_store=True)
    assert trace(op) == []
    assert verdict(op, "ring", "release_fence") == "covered"
    assert op.checks().aliases[("P", "S")] == "potential hazard"
    assert "softmax write P[0] by threads @" in alias_section(op)


class SlotBoundReaders(Model):
    """Threads fill two slots. The one MMA consumer is bound to slot 0; thread consumers read
    both. Only slot 0 has an async reader, so only its commit needs ``smem_async``."""

    def __init__(self, fence_slot_0: bool):
        self.fence_slot_0 = fence_slot_0
        self.smem_plan = SmemPlan()
        x = self.smem_plan.buffer("X", cutlass.Int32, align=128)
        self.ds = Slots(2, Threads, {"mma": Umma, "cuda": Threads}, buffer=x, commit_fence=())

    @role(warps=0)
    @cute.jit
    def write(self, ctx, *, ds: Producer):
        with ds.produce(0) as h:
            h.access(write=True)
            if cutlass.const_expr(self.fence_slot_0):
                fence_async_shared()
        with ds.produce(1) as h:
            h.access(write=True)
        return ds

    @role(warps=1)
    @cute.jit
    def mma(self, ctx, *, slot: Instance, ds: Consumer[Instance]):
        with ds.consume(slot) as h:
            h.access(read=True, by="umma")
        return ds

    @role(warps=[range(2, 3), range(3, 4)])
    @cute.jit
    def cuda(self, ctx, *, slot: Instance, ds: Consumer[Instance]):
        with ds.consume(slot) as h:
            h.access(read=True)
        return ds


@pytest.mark.parametrize("fence_slot_0, expected", [(True, "covered"), (False, "missing fence")])
def test_implied_async_reader_applies_only_to_its_bound_slot(fence_slot_0, expected):
    op = SlotBoundReaders(fence_slot_0)
    trace(op)
    assert verdict(op, "ds", "commit_fence") == expected, op.describe()


class FencedUmmaCommit(Model):
    """An MMA role's commit with a declared fence: the fence orders only its own lane's accesses."""

    def __init__(self):
        self.smem_plan = SmemPlan()
        x = self.smem_plan.buffer("X", cutlass.Int32, align=128)
        self.ring = Ring(2, Umma, Threads, buffer=x, commit_fence="smem_async")

    @role(warps=0)
    @cute.jit
    def mma(self, ctx, *, ring: Producer):
        for _ in cutlass.range(ctx.n, unroll=1):
            with ring.produce():
                pass
        return ring

    @role(warps=1)
    @cute.jit
    def read(self, ctx, *, ring: Consumer):
        for _ in cutlass.range(ctx.n, unroll=1):
            with ring.consume() as h:
                h.access(read=True, by="tma")
        return ring


def test_fenced_umma_commit_syncs_the_warp_after_the_fence(tmp_path):
    """A proxy fence acts per thread. bar.warp.sync orders the other lanes' fenced accesses before
    the elected lane's tcgen05.commit (PTX ISA, bar.warp.sync); elect.sync is documented only to
    converge the warp."""
    lines = compile_ptx(tmp_path, compile_probe, FencedUmmaCommit()).splitlines()
    commits = [i for i, line in enumerate(lines) if "tcgen05.commit" in line]
    assert commits
    for commit in commits:
        fence = max(i for i in range(commit) if "fence.proxy.async" in lines[i])
        assert any("bar.warp.sync" in line for line in lines[fence:commit]), "\n".join(lines[fence : commit + 1])


class FencedUmmaRelease(Model):
    def __init__(self, fence, preview):
        self.preview = preview
        self.smem_plan = SmemPlan()
        x = self.smem_plan.buffer("X", cutlass.Int32, align=128)
        self.ring = Ring(2, Tma(128), Umma, buffer=x, release_fence=fence)

    @role(warps=0)
    @cute.jit
    def load(self, ctx, *, ring: Producer):
        ring.acquire().commit()
        return ring

    @role(warps=1)
    @cute.jit
    def mma(self, ctx, *, ring: Consumer):
        if cutlass.const_expr(self.preview):
            ring.peek().view()
            ring.consume_unread()
        else:
            ring.wait().release()
        return ring


@pytest.mark.parametrize("kind", ["smem_async", "tmem_load", "tmem_store"])
@pytest.mark.parametrize("preview", [False, True])
def test_umma_release_orders_all_lanes_before_election(tmp_path, kind, preview):
    lines = compile_ptx(tmp_path, compile_probe, FencedUmmaRelease(kind, preview)).splitlines()
    commit = next(i for i, line in enumerate(lines) if "tcgen05.commit" in line)
    wait = {"smem_async": "fence.proxy.async", "tmem_load": "tcgen05.wait::ld", "tmem_store": "tcgen05.wait::st"}[kind]
    fence = max(i for i in range(commit) if wait in lines[i])
    sync = next(i for i in range(fence, commit) if "bar.warp.sync" in lines[i])
    if kind != "smem_async":
        assert any("tcgen05.fence::before_thread_sync" in line for line in lines[fence:sync])


class UmmaSmemRead(Model):
    """Per-role TMA ring with Umma and Threads consumers; ``mma`` may read the stage generically,
    through ``h.data``, or through another channel bound to an ``overlaps=`` alias."""

    alias_check = "strict"

    def __init__(self, mode):
        self.mode = mode
        self.smem_plan = SmemPlan()
        x = self.smem_plan.buffer("X", cutlass.Int32, align=128)
        y = self.smem_plan.buffer("Y", cutlass.Int32, align=128, overlaps=x)
        self.ring = Ring(2, Tma(128), {"mma": Umma, "cuda": Threads}, buffer=x, release_fence="smem_async")
        self.b = Ring(2, Threads, Threads, buffer=y)

    def layouts(self):
        return {"X": cute.make_layout((32, 2)), "Y": cute.make_layout((32, 2))}

    @role(warps=0)
    @cute.jit
    def load(self, ctx, *, ring: Producer, b: Producer):
        for _ in cutlass.range(ctx.n, unroll=1):
            with ring.produce():
                pass
            with b.produce():
                pass
        return ring, b

    @role(warps=1)
    @cute.jit
    def mma(self, ctx, *, ring: Consumer, b: Consumer):
        for _ in cutlass.range(ctx.n, unroll=1):
            with ring.consume() as h:
                if cutlass.const_expr(self.mode == "generic"):
                    h.access(read=True)
                elif cutlass.const_expr(self.mode == "raw"):
                    _ = h.data
                h.access(read=True, by="umma")
            with b.consume() as hb:
                if cutlass.const_expr(self.mode == "overlap"):
                    hb.access(read=True)
                elif cutlass.const_expr(self.mode == "raw_overlap"):
                    _ = hb.data
        return ring, b

    @role(warps=2)
    @cute.jit
    def cuda(self, ctx, *, ring: Consumer):
        for _ in cutlass.range(ctx.n, unroll=1):
            with ring.consume() as h:
                h.access(read=True)
        return ring


UMMA_GENERIC = "an Umma role's generic access is not checked"
UMMA_TMEM = "an Umma role's TMEM load or store is not checked"
SPAN_HELD = "may run while the span still holds the stage"


@pytest.mark.parametrize(
    "mode, expected, reason",
    [
        pytest.param("generic", "unverified", UMMA_GENERIC, id="generic"),
        pytest.param("raw", "unverified", "raw access by mma", id="raw"),
        pytest.param("overlap", "unverified", UMMA_GENERIC, id="overlap"),
        pytest.param("raw_overlap", "unverified", "raw access by mma", id="raw_overlap"),
        pytest.param("umma_only", "covered", None, id="umma_only"),
    ],
)
def test_umma_role_generic_smem_accesses(mode, expected, reason):
    op = UmmaSmemRead(mode)
    assert trace(op) == []
    assert verdict(op, "ring", "release_fence") == expected, op.describe()
    assert reason is None or reason in op.describe(), op.describe()


class TmemExplicitFence(Model):
    """Explicit TMEM release fences: an Umma role's ``tcgen05.ld`` and a Threads role's TMEM read
    in a span loop outside ``begin(i)..release(i)`` must not report ``covered``."""

    alias_check = "warn"

    def __init__(self, mode, release_fence):
        self.mode = mode
        self.tmem_plan = TmemPlan().region("P", 64).region("Q", 64)
        self.ring = Ring(2, Umma, {"mma": Umma, "cuda": Threads}, release_fence=release_fence)

    def layouts(self):
        return {}

    @role(warps=0)
    @cute.jit
    def prod(self, ctx, *, ring: Producer, tmem: Tmem):
        for _ in cutlass.range(ctx.n, unroll=1):
            with ring.produce():
                tmem.access("P", write=True, by="umma")
                tmem.access("Q", read=True, by="umma")
        return ring

    @role(warps=1)
    @cute.jit
    def mma(self, ctx, *, ring: Consumer, tmem: Tmem):
        for _ in cutlass.range(ctx.n, unroll=1):
            with ring.consume():
                if cutlass.const_expr(self.mode == "umma_load"):
                    tmem.access("P", read=True)
        return ring

    @role(warps=range(4, 8))
    @cute.jit
    def cuda(self, ctx, *, ring: Consumer, tmem: Tmem):
        for _ in cutlass.range(ctx.n, unroll=1):
            sp = ring.span()
            for i in cutlass.range(2):
                if cutlass.const_expr(self.mode == "span_outside"):
                    if i == 1:
                        tmem.access("P", read=True)
                elif cutlass.const_expr(self.mode == "span_outside_raw"):
                    if i == 1:
                        _ = tmem.cols("P")
                sp.begin(i)
                tmem.access("Q", write=True)
                if cutlass.const_expr(self.mode not in ("span_outside", "span_outside_raw")):
                    tmem.access("P", read=True)
                sp.release(i)
        return ring


@pytest.mark.parametrize(
    "mode, fence, expected, reason",
    [
        pytest.param("umma_load", ("tmem_store", "tmem_load"), "unverified", UMMA_TMEM, id="umma_load"),
        pytest.param("span_outside", "tmem_store", "unverified", SPAN_HELD, id="span_outside"),
        pytest.param("span_outside_raw", "tmem_store", "unverified", SPAN_HELD, id="span_outside_raw"),
        pytest.param("covered", ("tmem_store", "tmem_load"), "covered", None, id="covered"),
    ],
)
def test_umma_and_span_tmem_explicit_fences(mode, fence, expected, reason):
    op = TmemExplicitFence(mode, fence)
    assert trace(op) == []
    assert verdict(op, "ring", "release_fence") == expected, op.describe()
    assert reason is None or reason in op.describe(), op.describe()


class PeerSpanHidesTmemStore(Model):
    """The Threads producer loads P with no ``tmem_load`` fence; the consumer overwrites P in its
    span after ``release(i)`` (still holding the stage in trip 0), so the producer's side must be
    ``unverified`` rather than ``covered``."""

    alias_check = "warn"

    def __init__(self):
        self.tmem_plan = TmemPlan().region("P", 64)
        self.ring = Ring(1, Threads, Threads, commit_fence=(), release_fence="tmem_store")

    def layouts(self):
        return {}

    @role(warps=range(4))
    @cute.jit
    def prod(self, ctx, *, ring: Producer, tmem: Tmem):
        for _ in cutlass.range(ctx.n, unroll=1):
            with ring.produce():
                tmem.access("P", read=True)
        return ring

    @role(warps=range(4, 8))
    @cute.jit
    def cons(self, ctx, *, ring: Consumer, tmem: Tmem):
        for _ in cutlass.range(ctx.n, unroll=1):
            sp = ring.span()
            for i in cutlass.range(2):
                sp.begin(i)
                tmem.access("P", read=True)
                sp.release(i)
                if i == 0:
                    tmem.access("P", write=True)
        return ring


def test_peer_span_tmem_use_leaves_the_other_side_unverified():
    op = PeerSpanHidesTmemStore()
    assert trace(op) == []
    assert verdict(op, "ring", "commit_fence") == "unverified", op.describe()
    assert SPAN_HELD in op.describe(), op.describe()


@pytest.mark.parametrize("annotation", ["raw", "missing"])
def test_missing_opposite_smem_annotation_is_unverified(annotation):
    op = StoresForAsyncReader(Threads, (), annotation=annotation)
    assert trace(op) == []
    assert verdict(op, "ring", "commit_fence") == "unverified", op.describe()


class TmemFootprints(Model):
    def __init__(self, separation):
        self.separation = separation
        self.ring = Ring(1, Umma, Threads, release_fence=())
        self.tmem_plan = TmemPlan().region("X", 64, 2)
        self.alias_check = "strict" if separation != "overlap" else "warn"

    def layouts(self):
        return {}

    @role(warps=0)
    @cute.jit
    def mma(self, ctx, *, ring: Producer, tmem: Tmem):
        with ring.produce():
            if cutlass.const_expr(self.separation == "raw"):
                tmem.ptr("X")
            elif cutlass.const_expr(self.separation != "missing"):
                tmem.access("X", read=True, by="umma", cols=range(32), lanes=range(32))
        return ring

    @role(warps=range(4, 6))
    @cute.jit
    def store(self, ctx, *, ring: Consumer, tmem: Tmem):
        with ring.consume():
            tmem.access(
                "X",
                1 if self.separation == "slot" else 0,
                write=True,
                cols=range(32, 64) if self.separation == "cols" else range(32),
                lanes=range(32, 64) if self.separation == "lanes" else None,
                warps=(5,) if self.separation == "warp" else (4,),
            )
        return ring


@pytest.mark.parametrize("separation", ["cols", "lanes", "slot", "warp", "overlap", "raw", "missing"])
def test_tmem_fences_respect_footprints(separation):
    op = TmemFootprints(separation)
    warned = trace(op)
    expected = "unverified" if separation in ("overlap", "raw", "missing") else "covered"
    assert verdict(op, "ring", "release_fence") == expected, op.describe()
    # Only overlapping footprints need the store wait; a manual one is invisible to the trace.
    assert ("unverified: tmem_store" in op.describe()) == (separation == "overlap")
    assert warned == []


@pytest.mark.parametrize("producer, consumer", [(Threads, Umma), (Umma, Threads), (Tma(128), Warps)])
def test_explicit_overrides_always_replace_defaults(producer, consumer):
    overrides = {"release_fence": ("tmem_load", "smem_async")}
    if not isinstance(producer, Tma):
        overrides["commit_fence"] = ("tmem_store", "smem_async")
    x = SmemPlan().buffer("X", cutlass.Int32, align=128)
    ring = Ring(2, producer, consumer, buffer=x, **overrides)
    for key, value in overrides.items():
        assert getattr(ring, key) == value
    empty = Ring(2, producer, consumer, buffer=x, **dict.fromkeys(overrides, ()))
    for key in overrides:
        assert getattr(empty, key) == ()


class ExternalConsumer(Model):
    def __init__(self, consumer, fence):
        self.smem_plan = SmemPlan()
        x = self.smem_plan.buffer("X", cutlass.Int32, align=128)
        self.ring = Ring(
            2,
            Threads,
            consumer,
            buffer=x,
            external="consumer",
            override={"empty_counts": 1},
            commit_fence=fence,
        )

    @role(warps=0)
    @cute.jit
    def write(self, ctx, *, ring: Producer):
        with ring.produce() as h:
            h.access(write=True)
        return ring


@pytest.mark.parametrize("consumer", [Umma, Threads])
@pytest.mark.parametrize("fence", [(), "smem_async"])
def test_external_counterpart_is_unverified(consumer, fence):
    op = ExternalConsumer(consumer, fence)
    assert trace(op) == []
    assert verdict(op, "ring", "commit_fence") == "unverified"


class OtherChannelFence(Model):
    def __init__(self, placement):
        self.placement = placement
        self.smem_plan = SmemPlan()
        x = self.smem_plan.buffer("X", cutlass.Int32, align=128)
        self.ring = Ring(2, Tma(128), Warps, buffer=x, release_fence=())
        self.other = Ring(2, Tma(128), Warps)

    @role(warps=0)
    @cute.jit
    def load(self, ctx, *, ring: Producer, other: Producer):
        with ring.produce():
            pass
        with other.produce():
            pass
        return ring, other

    @role(warps=1)
    @cute.jit
    def compute(self, ctx, *, ring: Consumer, other: Consumer):
        with ring.consume() as h:
            if cutlass.const_expr(self.placement == "before"):
                with other.consume():
                    pass
            h.access(read=True)
            if cutlass.const_expr(self.placement == "after"):
                with other.consume():
                    pass
            elif cutlass.const_expr(self.placement == "conditional"):
                if ctx.n > 1:
                    with other.consume():
                        pass
        return ring, other


@pytest.mark.parametrize(
    "placement, expected",
    [("before", "missing fence"), ("after", "covered"), ("conditional", "unverified")],
)
def test_other_channel_fences_obey_access_order_and_coverage(placement, expected):
    op = OtherChannelFence(placement)
    warned = trace(op)
    assert verdict(op, "ring", "release_fence") == expected, op.describe()
    assert bool(warned) == (expected == "missing fence")


class SharedTmemHandoff(Model):
    def __init__(self, first, fence):
        self.first = first
        self.a = Ring(1, Umma, Threads, release_fence=fence)
        self.b = Ring(1, Umma, Threads, release_fence=())
        self.tmem_plan = TmemPlan().region("P", 64)

    def layouts(self):
        return {}

    @role(warps=0)
    @cute.jit
    def mma(self, ctx, *, a: Producer, b: Producer, tmem: Tmem):
        ha = a.acquire()
        hb = b.acquire()
        tmem.access("P", read=True, by="umma")
        hb.commit()
        ha.commit()
        return a, b

    @role(warps=range(1, 5))
    @cute.jit
    def store(self, ctx, *, a: Consumer, b: Consumer, tmem: Tmem):
        ha = a.wait()
        hb = b.wait()
        tmem.access("P", write=True)
        if cutlass.const_expr(self.first == "a"):
            ha.release()
            hb.release()
        else:
            hb.release()
            ha.release()
        return a, b


@pytest.mark.parametrize(
    "first, fence, expected",
    [
        ("a", "tmem_store", "covered"),
        ("b", "tmem_store", "unverified"),
        ("b", (), "unverified"),
    ],
)
def test_tmem_access_shared_by_two_handoffs(first, fence, expected):
    op = SharedTmemHandoff(first, fence)
    trace(op)
    assert verdict(op, "b", "release_fence") == expected, op.describe()
    if not fence:  # no fence at all: the requirement itself is reported, not only the ambiguity
        assert "unverified: tmem_store" in op.describe()
        assert "another open channel" not in op.describe()


def test_fence_warning_and_verdict_restore_from_disk(tmp_path, monkeypatch):
    monkeypatch.setenv("WARPDRIVE_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("CUTE_DSL_NO_CACHE", raising=False)
    cold, warm = RefilledRing(()), RefilledRing(())
    recorded = []
    for op in (cold, warm):
        compile_probe.cache_clear()
        with pytest.warns(UserWarning, match="fence check") as caught:
            compile_probe(op)
        recorded.append([str(w.message) for w in caught if "fence check" in str(w.message)])
    info = compile_probe.cache_info()
    assert (info.hits, info.misses, info.currsize) == (1, 0, 1)
    assert recorded[0] == recorded[1]
    assert cold.checks() == warm.checks()
    assert verdict(warm, "ring", "release_fence") == "missing fence"


class RetiredProducer(StoresForAsyncReader):
    @role(warps=0)
    @cute.jit
    def write(self, ctx, *, ring: Producer):
        h = ring.acquire()
        h.access(write=True)
        h.retire()
        return ring


def test_retired_handle_publishes_no_access():
    op = RetiredProducer(Umma, ())
    assert trace(op) == []
    assert verdict(op, "ring", "commit_fence") == "covered"


class SharedStage(Model):
    def __init__(self, release_fence, mode="annotated", threaded=False):
        self.mode = mode
        self.threaded = threaded
        self.smem_plan = SmemPlan()
        x = self.smem_plan.buffer("X", cutlass.Int32, align=128)
        y = self.smem_plan.buffer("Y", cutlass.Int32, align=128)
        self.ring = Ring(
            2,
            Threads if threaded else Tma(256),
            {"reader": Warps, "peeker": Warps},
            buffer={"x": x, "y": y},
            release_fence=release_fence,
            commit_fence=() if threaded else None,
        )

    def layouts(self):
        return {"X": cute.make_layout((32, 2)), "Y": cute.make_layout((32, 2))}

    @role(warps=0)
    @cute.jit
    def load(self, ctx, *, ring: Producer):
        with ring.produce() as h:
            if cutlass.const_expr(self.threaded):
                h.access("x", write=True)
                h.access("y", write=True)
        return ring

    @role(warps=[range(1, 2), range(2, 3)])
    @cute.jit
    def reader(self, ctx, *, ring: Consumer):
        with ring.consume() as h:
            h.access("x", read=True)
            if cutlass.const_expr(self.mode == "raw_buffer"):
                h.view("y")
            else:
                h.access("y", read=True)
        return ring

    @role(warps=3)
    @cute.jit
    def peeker(self, ctx, *, ring: Consumer):
        with ring.consume() as h:
            if cutlass.const_expr(self.mode == "raw_role"):
                h.view("x")
            else:
                h.access("x", read=True)
                h.access("y", read=True)
        return ring


@pytest.mark.parametrize(
    "fence, mode, threaded, key, expected",
    [
        ((), "annotated", False, "release_fence", "missing fence"),
        ("smem_async", "annotated", False, "release_fence", "covered"),
        ("smem_async", "raw_buffer", False, "release_fence", "unverified"),
        ("smem_async", "raw_role", False, "release_fence", "unverified"),
        (None, "annotated", True, "commit_fence", "covered"),
    ],
)
def test_per_role_fences_check_each_instance_and_storage(fence, mode, threaded, key, expected):
    op = SharedStage(fence, mode, threaded)
    trace(op)
    assert verdict(op, "ring", key) == expected, op.describe()
