"""Trace small single-CTA kernels to test alias-ordering verdicts; never launch them.

FA4 mutants are in test_warpdrive_alias.py.
"""

import re
import warnings
from types import SimpleNamespace

import pytest

pytest.importorskip("cutlass.cute")

import cutlass
from cutlass import cute
from protocol_probe import compile_probe, compile_quietly, trace_probe
from test_warpdrive_thread_sync import _ld, _st

from attn_gym.testing.warpdrive import alias_section, raises_protocol, status
from attn_gym.warpdrive import (
    Consumer,
    CpAsync,
    Producer,
    Ring,
    RoundRobin,
    Sharing,
    Slots,
    SmemPlan,
    Threads,
    Tma,
    Tmem,
    TmemPlan,
    Umma,
    Warps,
    WarpSpecialized,
    advance_state,
    fence_async_shared,
    named_barrier,
    role,
    unchecked,
)
from attn_gym.warpdrive.alias import completion
from attn_gym.warpdrive.protocol import Event, RoleEvents


def record_arch_calls(monkeypatch, labels: dict[str, str]) -> list[str]:
    """Record ``labels[name]`` each time tracing calls ``cute.arch.<name>``, outside the TMEM
    teardown (its drain waits are not channel fences)."""
    emitted = []
    for name, label in labels.items():
        original = getattr(cute.arch, name)

        def record(*args, _label=label, _original=original, **kwargs):
            emitted.append(_label)
            return _original(*args, **kwargs)

        monkeypatch.setattr(cute.arch, name, record)
    teardown = WarpSpecialized._tmem_teardown

    def quiet_teardown(self, unit, *args):
        start = len(emitted)
        teardown(self, unit, *args)
        del emitted[start:]

    monkeypatch.setattr(WarpSpecialized, "_tmem_teardown", quiet_teardown)
    return emitted


class Model(WarpSpecialized):
    """Roles loop ``n`` times; ``layouts()`` gives the SMEM plan's layouts, if any. The models
    are access orderings, not complete protocols, so their epochs need not balance."""

    liveness_check = "off"

    def layouts(self):
        return {}

    @cute.kernel
    def kernel(self, n: cutlass.Int32):
        self.begin_roles(layouts=self.layouts())
        self.run_roles(SimpleNamespace(n=n))

    @cute.jit
    def __call__(self, unused: cute.Tensor, n: cutlass.Int32, stream):
        self.kernel.set_name_prefix("warpdrive_alias_model")
        self.kernel(n).launch(grid=(1, 1, 1), block=(self.num_threads, 1, 1), stream=stream)


# FA4-backward-style cross-warp case: eight warps share an S region's lanes in two warpgroups;
# each warpgroup overwrites its half of the P columns (an alias inside S) while the other
# warpgroup's warp on the same lanes may still be loading S.


class CrossWarpPOverS(Model):
    def __init__(self, barrier: str):
        self.barrier = barrier
        self.done = Ring(1, Threads, Threads, commit_fence="tmem_load")
        self.s = Slots(1, Umma, Threads, release_fence="tmem_store")
        self.tmem_plan = TmemPlan().region("S", 128).alias("P", of="S", offset=64, cols=64)

    @role(warps=8)
    @cute.jit
    def mma(self, ctx, *, s: Producer, done: Consumer, tmem: Tmem):
        for _ in cutlass.range(ctx.n, unroll=1):
            with s.produce(0):
                tmem.view("S", write=True, by="umma")  # the pointer an S = Q K^T MMA writes
            done.wait().release()
        return s, done

    @role(warps=range(8))
    @cute.jit
    def softmax(self, ctx, *, s: Consumer, done: Producer, tmem: Tmem):
        for _ in cutlass.range(ctx.n, unroll=1):
            with s.consume(0):
                if cutlass.const_expr(self.barrier == "access_branch"):
                    if ctx.n > 1:
                        done = self.softmax_accesses(ctx, tmem, done)
                else:
                    done = self.softmax_accesses(ctx, tmem, done)
        return s, done

    @cute.jit
    def softmax_accesses(self, ctx, tmem, done):
        tmem.access("S", read=True)  # every warp loads S on its 32 lanes
        done.acquire().commit()  # completes the loads; still needs a sync before the stores
        if cutlass.const_expr(self.barrier == "branch"):
            if ctx.n > 1:
                named_barrier(3, 256)
        elif cutlass.const_expr(self.barrier == "loop"):
            for _ in cutlass.range(ctx.n - 1, unroll=1):
                named_barrier(3, 256)
        elif cutlass.const_expr(self.barrier != "none"):
            named_barrier(3, 256)
        # Warpgroup g writes P columns [32 g, 32 g + 32): the other warpgroup's warp on
        # the same lanes reads those S columns.
        tmem.access("P", write=True, cols=lambda w: range(32 * (w // 4), 32 * (w // 4) + 32))
        return done


def test_cross_warp_p_over_s_needs_a_barrier():
    op = CrossWarpPOverS(barrier="none")
    _, alias = compile_quietly(op)
    assert len(alias) == 1 and "P~S" in alias[0]
    text = alias_section(op)
    assert status(op, "P ~ S") == "unverified"
    found = re.search(
        r"softmax read S.*then softmax write P.*: warps (\d) and (\d) touch the same TMEM lanes and columns",
        text,
    )
    assert found and abs(int(found[1]) - int(found[2])) == 4, text  # same lanes, other group

    fixed = CrossWarpPOverS(barrier="always")
    _, alias = compile_quietly(fixed)
    assert alias == []
    assert status(fixed, "P ~ S") == "no hazard found"


@pytest.mark.parametrize(
    "barrier, expected",
    [("branch", "unverified"), ("loop", "unverified"), ("access_branch", "no hazard found")],
)
def test_cross_warp_barrier_must_run_when_the_accesses_do(barrier, expected):
    op = CrossWarpPOverS(barrier=barrier)
    _, alias = compile_quietly(op)
    assert status(op, "P ~ S") == expected
    if expected == "unverified":
        assert len(alias) == 1 and "P~S" in alias[0], alias
    else:
        assert alias == []


def test_diagnostic_emits_no_device_code():
    """The same kernel lowers to identical IR with the diagnostic on and off."""
    ir = []
    for mode in ("warn", "off"):
        op = CrossWarpPOverS(barrier="always", alias_check=mode)
        fn = compile_probe.__wrapped__(op)  # the compiled IR, not a cached artifact
        ir.append(str(fn.ir_module))
    assert ir[0] == ir[1]


# A Ring hands storage over stage by stage: with two stages the MMA may rewrite one S region
# while the epilogue still reads the previous epoch's P from it.


class RingTmemHandoff(Model):
    """The MMA writes S on ``acc``; the epilogue reads P (in S) and releases, waiting for its
    loads first (``tmem_load``) unless ``waited=False``."""

    def __init__(self, stages: int, waited: bool = True):
        self.acc = Ring(stages, Umma, Threads, release_fence="tmem_load" if waited else ())
        self.tmem_plan = TmemPlan().region("S", 128).alias("P", of="S", offset=64, cols=64)

    @role(warps=4)
    @cute.jit
    def mma(self, ctx, *, acc: Producer, tmem: Tmem):
        for _ in cutlass.range(ctx.n, unroll=1):
            with acc.produce():
                tmem.access("S", write=True, by="umma")
        return acc

    @role(warps=range(4))
    @cute.jit
    def epilogue(self, ctx, *, acc: Consumer, tmem: Tmem):
        for _ in cutlass.range(ctx.n, unroll=1):
            with acc.consume():
                tmem.access("P", read=True)
        return acc


class RingTmemHandoffBesideControl(RingTmemHandoff):
    """``RingTmemHandoff(1, waited=False)`` with a second one-stage ring held around both
    accesses. Its thread arrivals cannot complete the MMA write, so that handoff fails with a
    hazard; ``acc`` alone still orders the pair up to the unrecorded load wait."""

    def __init__(self):
        super().__init__(1, waited=False)
        self.ctl = Ring(1, Threads, Threads)

    @role(warps=4)
    @cute.jit
    def mma(self, ctx, *, acc: Producer, ctl: Producer, tmem: Tmem):
        for _ in cutlass.range(ctx.n, unroll=1):
            with ctl.produce(), acc.produce():
                tmem.access("S", write=True, by="umma")
        return acc, ctl

    @role(warps=range(4))
    @cute.jit
    def epilogue(self, ctx, *, acc: Consumer, ctl: Consumer, tmem: Tmem):
        for _ in cutlass.range(ctx.n, unroll=1):
            with ctl.consume(), acc.consume():
                tmem.access("P", read=True)
        return acc, ctl


class UmmaReadReleasedByThreads(Model):
    """``prod`` writes TMEM S without waiting for its stores and hands it over on ``s``; the
    consumer's MMA reads P (in S) and releases ``s`` with a thread arrival, which does not
    complete the MMA read before ``prod`` rewrites S."""

    def __init__(self):
        self.s = Slots(1, Threads, Threads)
        self.tmem_plan = TmemPlan().region("S", 128).alias("P", of="S", offset=64, cols=64)

    @role(warps=0)
    @cute.jit
    def prod(self, ctx, *, s: Producer, tmem: Tmem):
        for _ in cutlass.range(ctx.n, unroll=1):
            with s.produce(0):
                tmem.access("S", write=True)
        return s

    @role(warps=1)
    @cute.jit
    def cons(self, ctx, *, s: Consumer, tmem: Tmem):
        for _ in cutlass.range(ctx.n, unroll=1):
            with s.consume(0):
                tmem.access("P", read=True, by="umma")
        return s


# One role, no synchronization between iterations: an MMA's D write to S in iteration i and the
# A read of P in iteration i + 1 are not a pipelined pair (the trace order alone, A read then
# D write, is).


class LoopCarriedMma(Model):
    def __init__(self):
        self.tmem_plan = TmemPlan().region("S", 128).alias("P", of="S", offset=64, cols=64)

    @role(warps=0)
    @cute.jit
    def mma(self, ctx, *, tmem: Tmem):
        for _ in cutlass.range(ctx.n, unroll=1):
            tmem.access("P", read=True, by="umma")  # PV
            tmem.access("S", write=True, by="umma")  # next QK


# Unknown epoch correspondence: the MMA peels its last tile out of the loop (as FA4 backward
# does), so its traced per-item channel counts (two unrolled iterations plus one) differ from
# the softmax's (two). The round trip through ``s`` orders the loop-carried S write -> P read
# pair in reality, but the trace cannot match the epochs: unverified, not a potential hazard.
# A pair no epoch correspondence could order (S written before P is read in one handle) stays
# a potential hazard.


class PeeledRoundTrip(Model):
    def __init__(self, peel: bool, swap: bool = False):
        self.peel, self.swap = peel, swap
        self.s = Slots(1, Umma, Threads, release_fence="tmem_store")
        self.tmem_plan = TmemPlan().region("S", 128).alias("P", of="S", offset=64, cols=64)

    @cute.jit
    def tile(self, s, tmem):
        with s.produce(0):
            if cutlass.const_expr(self.swap):
                tmem.access("S", write=True, by="umma")  # QK overwrites P before PV reads it
                tmem.access("P", read=True, by="umma")
            else:
                tmem.access("P", read=True, by="umma")  # PV of the previous tile
                tmem.access("S", write=True, by="umma")  # QK of this tile
        return s

    @role(warps=0)
    @cute.jit
    def mma(self, ctx, *, s: Producer, tmem: Tmem):
        for _ in cutlass.range(ctx.n - 1 if self.peel else ctx.n, unroll=1):
            s = self.tile(s, tmem)
        if cutlass.const_expr(self.peel):
            s = self.tile(s, tmem)
        return s

    @role(warps=1)
    @cute.jit
    def softmax(self, ctx, *, s: Consumer, tmem: Tmem):
        for _ in cutlass.range(ctx.n, unroll=1):
            with s.consume(0):
                tmem.access("S", read=True)
                tmem.access("P", write=True)
        return s


@pytest.mark.parametrize(
    "peel, swap, expected",
    [
        (False, False, "no hazard found"),
        (True, False, "unverified"),
        (True, True, "potential hazard"),
    ],
    ids=["balanced", "peeled", "peeled_real_hazard"],
)
def test_unknown_epoch_correspondence_is_unverified_not_a_hazard(peel, swap, expected):
    op = PeeledRoundTrip(peel, swap)
    _, alias = compile_quietly(op)
    text = alias_section(op)
    assert status(op, "P ~ S") == expected, text
    if expected == "unverified":
        assert alias == []  # a modeling gap, not a finding
        assert re.search(
            r"unverified: mma write S\[0\] by umma @ .* before mma read P\[0\] by umma @ .*: "
            r"ordered only through channel epochs the trace does not match \(s\[0\]: mma "
            r"commits 3 vs softmax waits 2 per traced work item.*unknown epoch correspondence",
            text,
        ), text
    elif expected == "potential hazard":
        assert len(alias) == 1 and "not a pipelined pair" in text


# A TMA load is published only by its own handle's transaction count: a reader that waits on
# another TMA channel the loader fills is not ordered after it.


class TmaThroughOtherChannel(Model):
    def __init__(self):
        self.smem_plan = SmemPlan()
        x = self.smem_plan.buffer("X", cutlass.Int32, align=128)
        y = self.smem_plan.buffer("Y", cutlass.Int32, overlaps=x)
        self.a = Slots(1, Tma(128), Threads, buffer=x)
        self.b = Slots(1, Tma(128), Threads, buffer=y)  # another TMA transaction count

    def layouts(self):
        return {"X": cute.make_layout((32, 1)), "Y": cute.make_layout((32, 1))}

    @role(warps=0)
    @cute.jit
    def load(self, ctx, *, a: Producer, b: Producer):
        for _ in cutlass.range(ctx.n, unroll=1):
            with a.produce(0) as h:
                h.access(write=True, by="tma")
            with b.produce(0):
                pass
        return a, b

    @role(warps=1)
    @cute.jit
    def sink(self, ctx, *, a: Consumer):
        for _ in cutlass.range(ctx.n, unroll=1):
            with a.consume(0):
                pass
        return a

    @role(warps=2)
    @cute.jit
    def user(self, ctx, *, b: Consumer):
        for _ in cutlass.range(ctx.n, unroll=1):
            with b.consume(0) as h:
                h.access(read=True)
        return b


class ThreadsWriteForUmma(Model):
    """Threads write X; an MMA reads its overlap Y through the async proxy.

    ``fence="derived"`` uses the channel's commit fence. ``"hand"`` opts out and calls
    ``fence_async_shared()`` in the writer; None opts out without fencing.
    """

    def __init__(self, fence: str | None):
        self.fence = fence
        self.smem_plan = SmemPlan()
        x = self.smem_plan.buffer("X", cutlass.Int32, align=128)
        y = self.smem_plan.buffer("Y", cutlass.Int32, overlaps=x)
        commit_fence = None if fence == "derived" else ()
        self.a = Ring(2, Threads, Umma, buffer={"X": x, "Y": y}, commit_fence=commit_fence)

    def layouts(self):
        return {"X": cute.make_layout((32, 2)), "Y": cute.make_layout((32, 2))}

    @role(warps=0)
    @cute.jit
    def writer(self, ctx, *, a: Producer):
        for _ in cutlass.range(ctx.n, unroll=1):
            with a.produce() as h:
                h.access("X", write=True)
                if cutlass.const_expr(self.fence == "hand"):
                    fence_async_shared()
        return a

    @role(warps=1)
    @cute.jit
    def mma(self, ctx, *, a: Consumer):
        for _ in cutlass.range(ctx.n, unroll=1):
            with a.consume() as h:
                h.access("Y", read=True, by="umma")
        return a


class StoresToTmemAndSmemForUmma(Model):
    """One commit publishes TMEM dS over dP and SMEM X under Y to an MMA.

    Like FA4 backward's dS commit, it needs both fence kinds in order.
    """

    def __init__(self, fences):
        self.fences = fences
        self.smem_plan = SmemPlan()
        x = self.smem_plan.buffer("X", cutlass.Int32, align=128)
        y = self.smem_plan.buffer("Y", cutlass.Int32, overlaps=x)
        self.tmem_plan = TmemPlan().region("dP", 64).alias("dS", of="dP", offset=0, cols=64)
        # Two slots so the buffers have static stage spans; only slot 0 is used.
        self.ds = Slots(2, Threads, Umma, buffer={"X": x, "Y": y}, commit_fence=fences)

    def layouts(self):
        return {"X": cute.make_layout((32, 2)), "Y": cute.make_layout((32, 2))}

    @role(warps=range(4))
    @cute.jit
    def compute(self, ctx, *, ds: Producer, tmem: Tmem):
        for _ in cutlass.range(ctx.n, unroll=1):
            with ds.produce(0) as h:
                tmem.access("dS", write=True)  # tcgen05.st
                h.access("X", write=True)  # st.shared
        return ds

    @role(warps=4)
    @cute.jit
    def mma(self, ctx, *, ds: Consumer, tmem: Tmem):
        for _ in cutlass.range(ctx.n, unroll=1):
            with ds.consume(0) as h:
                tmem.access("dP", read=True, by="umma")  # the dS columns as an A operand
                h.access("Y", read=True, by="umma")
        return ds


FENCE_CALLS = {
    "fence_view_async_tmem_store": "tmem_store",
    "fence_view_async_tmem_load": "tmem_load",
    "fence_view_async_shared": "smem_async",
}


@pytest.mark.parametrize(
    "fences, tmem_ok, smem_ok",
    [
        (("tmem_store", "smem_async"), True, True),
        (("smem_async", "tmem_store"), True, True),
        ("smem_async", False, True),
        ("tmem_store", True, False),
        (None, False, True),
        ((), False, False),
    ],
    ids=["both", "both_reversed", "smem_only", "tmem_only", "derived", "none"],
)
def test_commit_fence_tuple_covers_both_stores(monkeypatch, fences, tmem_ok, smem_ok):
    """Each fence covers its store kind and runs once per commit, in declaration order.

    None derives smem_async. This model has no fences outside the commit.
    """
    emitted = record_arch_calls(monkeypatch, FENCE_CALLS)
    op = StoresToTmemAndSmemForUmma(fences)
    if fences is None:
        declared = ("smem_async",)
    else:
        declared = (fences,) if isinstance(fences, str) else fences
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        trace_probe(op)  # traced, not cached
    assert emitted == list(declared)
    text = alias_section(op)
    assert status(op, "dS ~ dP") == ("no hazard found" if tmem_ok else "unverified"), text
    assert status(op, "Y ~ X") == ("no hazard found" if smem_ok else "unverified"), text
    assert ("[tmem_store]" in text) != tmem_ok and ("[proxy]" in text) != smem_ok


def test_raw_commit_emits_no_commit_fences(monkeypatch):
    """``commit(signal=False)`` leaves the declared commit fences to the raw code."""
    emitted = record_arch_calls(monkeypatch, FENCE_CALLS)

    class Op(StoresToTmemAndSmemForUmma):
        @role(warps=range(4))
        @cute.jit
        def compute(self, ctx, *, ds: Producer, tmem: Tmem):
            for _ in cutlass.range(ctx.n, unroll=1):
                h = ds.acquire(0)
                tmem.access("dS", write=True)
                h.access("X", write=True)
                h.commit(signal=False)
            return ds

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the raw variant is unverified
        trace_probe(Op(("tmem_store", "smem_async")))
    assert emitted == []


class ReadsTmaFilledStage(Model):
    """Consumers read each stage of a ring with generic loads, then the producer refills it:
    without a proxy fence a TMA refill may land in a stage still being read."""

    def __init__(self, producer, consumer, **fence):
        self.smem_plan = SmemPlan()
        x = self.smem_plan.buffer("X", cutlass.Int32)
        self.ring = Ring(2, producer, consumer, buffer=x, **fence)

    def layouts(self):
        return {"X": cute.make_layout((32, 2))}

    @role(warps=0)
    @cute.jit
    def prod(self, ctx, *, ring: Producer):
        for _ in cutlass.range(ctx.n, unroll=1):
            with ring.produce():
                pass
        return ring

    @role(warps=1)
    @cute.jit
    def cons(self, ctx, *, ring: Consumer):
        for _ in cutlass.range(ctx.n, unroll=1):
            with ring.consume() as h:
                h.data[cute.arch.lane_idx()] += 1  # generic ld/st.shared of the stage
        return ring


@pytest.mark.parametrize(
    "producer, consumer, fence, fenced",
    [
        (Tma(128), Threads, {}, True),
        (Tma(128), Warps, {}, True),
        (Tma(128), Warps, {"release_fence": ()}, False),
        (Tma(128), Umma, {}, False),
        (Threads, Threads, {}, False),
    ],
    ids=["tma_threads", "tma_warps", "tma_warps_opt_out", "tma_umma", "threads_threads"],
)
def test_tma_refilled_stage_is_proxy_fenced_before_release(monkeypatch, producer, consumer, fence, fenced):
    """A generic stage read needs fence.proxy.async before release to order the next TMA fill.

    Every reading thread must fence. Tma-ring consumers emit it unless the channel declares
    ``release_fence=()``.
    """
    names = ("fence_view_async_shared", "mbarrier_arrive")
    emitted = record_arch_calls(monkeypatch, {name: name for name in names})
    op = ReadsTmaFilledStage(producer, consumer, **fence)
    trace_probe(op)  # traced, not cached
    assert emitted.count("fence_view_async_shared") == fenced
    if fenced:  # the fence precedes the consumer's arrival on the empty barrier
        assert emitted[emitted.index("fence_view_async_shared") + 1] == "mbarrier_arrive"


@pytest.mark.parametrize(
    "fence, shown",
    [
        (None, None),
        ("smem_async", "release_fence smem_async -> smem_async\n"),
        ((), "release_fence smem_async -> none  (differs from derived)"),
        ("tmem_store", "release_fence smem_async -> tmem_store  (differs from derived)"),
    ],
    ids=["derived", "explicit_default", "opt_out", "replaced"],
)
def test_describe_shows_a_replaced_release_fence(fence, shown):
    """An explicit release_fence replaces the derived one (it does not add to it), and
    describe() shows what it replaced."""
    op = ReadsTmaFilledStage(Tma(128), Warps, release_fence=fence)
    text = op.describe()
    assert ("release_fence smem_async ->" in text) == (shown is not None), text
    if shown is not None:
        assert shown in text, text
    assert ("Review the override" in op.describe(format="html")) == (fence not in (None, "smem_async"))


def test_external_consumer_of_a_tma_ring_derives_no_release_fence():
    """External consumers supply their own fences; the layer must derive none for them."""
    ring = Ring(2, Tma(128), Threads, external="consumer", override={"empty_counts": 1})
    assert ring.release_fence == ()


class WritesStageForUmma(Model):
    """Generic-store producer with configurable consumer and storage.

    MMA reads through the async proxy; each writer needs a proxy fence to avoid stale reads.
    Use no SMEM buffer for a TMEM handoff.
    """

    def __init__(self, producer, consumer, smem: bool, **fence):
        x = None
        if smem:
            self.smem_plan = SmemPlan()
            x = self.smem_plan.buffer("X", cutlass.Int32, align=128)
        self.ring = Ring(2, producer, consumer, buffer=x, **fence)

    def layouts(self):
        return {"X": cute.make_layout((32, 2))} if self.smem_plan is not None else {}

    @role(warps=0)
    @cute.jit
    def prod(self, ctx, *, ring: Producer):
        for _ in cutlass.range(ctx.n, unroll=1):
            with ring.produce() as h:
                if cutlass.const_expr(self.smem_plan is not None):
                    h.data[cute.arch.lane_idx()] = 1
        return ring

    @role(warps=1)
    @cute.jit
    def cons(self, ctx, *, ring: Consumer):
        for _ in cutlass.range(ctx.n, unroll=1):
            with ring.consume():
                pass
        return ring


@pytest.mark.parametrize(
    "producer, consumer, smem, fence, fenced",
    [
        (Threads, Umma, True, {}, True),
        (Warps, Umma, True, {}, True),
        (Threads, Umma, True, {"commit_fence": ()}, False),
        (Threads, Umma, False, {}, False),
        (Threads, Threads, True, {}, False),
    ],
    ids=["threads_buffer", "warps_buffer", "opt_out", "tmem_handoff", "threads_consumer"],
)
def test_thread_written_smem_for_umma_is_proxy_fenced_before_commit(
    monkeypatch, producer, consumer, smem, fence, fenced
):
    """Every SMEM writer fences before committing to an MMA consumer.

    Threads/Warps -> Umma derives fence.proxy.async unless ``commit_fence=()`` opts out.
    Without SMEM storage, no fence is derived.
    """
    names = ("fence_view_async_shared", "mbarrier_arrive")
    emitted = record_arch_calls(monkeypatch, {name: name for name in names})
    op = WritesStageForUmma(producer, consumer, smem, **fence)
    trace_probe(op)  # traced, not cached
    assert emitted.count("fence_view_async_shared") == fenced
    if fenced:  # the full-barrier arrival must follow the fence
        assert emitted[emitted.index("fence_view_async_shared") + 1] == "mbarrier_arrive"


@pytest.mark.parametrize(
    "fence, shown",
    [
        (None, None),
        ("smem_async", "commit_fence smem_async -> smem_async\n"),
        ((), "commit_fence smem_async -> none  (differs from derived)"),
        (
            ("tmem_store", "smem_async"),
            "commit_fence smem_async -> tmem_store+smem_async  (differs from derived)",
        ),
    ],
    ids=["derived", "explicit_default", "opt_out", "replaced"],
)
def test_describe_shows_a_replaced_commit_fence(fence, shown):
    op = WritesStageForUmma(Threads, Umma, True, commit_fence=fence)
    text = op.describe()
    assert ("commit_fence smem_async ->" in text) == (shown is not None), text
    if shown is not None:
        assert shown in text, text


def test_external_producer_of_an_umma_channel_derives_no_commit_fence():
    """External producers supply their own fences."""
    x = SmemPlan().buffer("X", cutlass.Int32)
    ring = Ring(
        2,
        Threads,
        Umma,
        buffer=x,
        external="producer",
        override={"full_counts": 1},
    )
    assert ring.commit_fence == ()


class LoadsUmmaStage(Model):
    """MMA-to-thread handoff model for TMEM stage reuse.

    Consumers must finish TMEM loads with tcgen05.wait::ld before release lets the next MMA
    overwrite those columns.
    """

    def __init__(self, consumer, **fence):
        self.ring = Ring(2, Umma, consumer, **fence)

    @role(warps=0)
    @cute.jit
    def mma(self, ctx, *, ring: Producer):
        for _ in cutlass.range(ctx.n, unroll=1):
            with ring.produce():
                pass
        return ring

    @role(warps=1)
    @cute.jit
    def cons(self, ctx, *, ring: Consumer):
        for _ in cutlass.range(ctx.n, unroll=1):
            with ring.consume():
                pass
        return ring


@pytest.mark.parametrize("consumer", [Threads, Warps])
@pytest.mark.parametrize("fence", ["tmem_load", ("tmem_load", "tmem_store"), None])
def test_tmem_load_release_fence_waits_for_loads_before_the_release(monkeypatch, consumer, fence):
    """Every consumer runs tcgen05.wait::ld before its empty-barrier arrival.

    Fences run in declaration order; no release fence is derived for this channel.
    """
    emitted = record_arch_calls(monkeypatch, {**FENCE_CALLS, "mbarrier_arrive": "arrive"})
    op = LoadsUmmaStage(consumer, release_fence=fence)
    kinds = (fence,) if isinstance(fence, str) else fence or ()
    trace_probe(op)
    assert emitted == [*kinds, "arrive"]


class LoopInsideHandle(LoopCarriedMma):
    """The same loop inside one handle: the handle must not hide the loop-carried pair."""

    def __init__(self):
        super().__init__()
        self.s = Slots(1, Umma, Threads)

    @role(warps=0)
    @cute.jit
    def mma(self, ctx, *, s: Producer, tmem: Tmem):
        with s.produce(0):
            for _ in cutlass.range(ctx.n, unroll=1):
                tmem.access("P", read=True, by="umma")
                tmem.access("S", write=True, by="umma")
        return s

    @role(warps=1)
    @cute.jit
    def sink(self, ctx, *, s: Consumer):
        with s.consume(0):
            pass
        return s


# A consumer that releases with signal=False and arrives itself.
# The reader -> next writer order exists only through that raw signal, which the diagnostic
# cannot see: unverified (its documented answer for raw signals), not a potential hazard.


class RawReleaseOverlap(Model):
    """The producer writes Q, the consumer reads P (Q overlaps P) in both slots of one
    channel; ``raw``: the consumer releases with ``signal=False`` plus one elected arrival."""

    def __init__(self, raw: bool):
        self.raw = raw
        self.smem_plan = SmemPlan()
        p = self.smem_plan.buffer("P", cutlass.Int32)
        q = self.smem_plan.buffer("Q", cutlass.Int32, overlaps=p)
        override = {"empty_counts": 1} if raw else None
        self.c = Slots(2, Threads, Threads, buffer={"P": p, "Q": q}, override=override)

    def layouts(self):
        return {"P": cute.make_layout((32, 2)), "Q": cute.make_layout((32, 2))}

    @role(warps=0)
    @cute.jit
    def prod(self, ctx, *, c: Producer):
        for _ in cutlass.range(ctx.n, unroll=1):
            for s in cutlass.range_constexpr(2):
                with c.produce(s) as h:
                    h.access("Q", write=True)
        return c

    @role(warps=1)
    @cute.jit
    def cons(self, ctx, *, c: Consumer):
        for _ in cutlass.range(ctx.n, unroll=1):
            for s in cutlass.range_constexpr(2):
                h = c.wait(s)
                h.access("P", read=True)
                if cutlass.const_expr(self.raw):
                    cute.arch.sync_warp()
                    if cute.arch.lane_idx() == 0:
                        cute.arch.mbarrier_arrive(h.empty_barrier)
                    h.release(signal=False)
                else:
                    h.release()
        return c


class RawCommitBesideTma(Model):
    """The producer writes Q and publishes it with ``commit(signal=False)`` plus an arrival,
    after committing a TMA channel the consumer also waits on. The TMA commit does not publish
    the write (complete_tx), but the raw signal might: unverified, not a potential hazard."""

    def __init__(self):
        self.smem_plan = SmemPlan()
        p = self.smem_plan.buffer("P", cutlass.Int32)
        q = self.smem_plan.buffer("Q", cutlass.Int32, overlaps=p)
        self.c = Slots(1, Threads, Threads, buffer={"P": p, "Q": q}, override={"full_counts": 1})
        self.t = Slots(1, Tma(128), Threads)

    def layouts(self):
        return {"P": cute.make_layout((32, 1)), "Q": cute.make_layout((32, 1))}

    @role(warps=0)
    @cute.jit
    def prod(self, ctx, *, c: Producer, t: Producer):
        for _ in cutlass.range(ctx.n, unroll=1):
            ht = t.acquire(0)
            h = c.acquire(0)
            h.access("Q", write=True)
            ht.commit()
            cute.arch.sync_warp()
            if cute.arch.lane_idx() == 0:
                cute.arch.mbarrier_arrive(h.full_barrier)
            h.commit(signal=False)
        return c, t

    @role(warps=1)
    @cute.jit
    def cons(self, ctx, *, c: Consumer, t: Consumer):
        for _ in cutlass.range(ctx.n, unroll=1):
            with t.consume(0):
                pass
            with c.consume(0) as h:
                h.access("P", read=True)
        return c, t


class RawReleaseBesideUmma(RawReleaseOverlap):
    """A raw-signaled release leaves read publication unverified.

    The consumer closes with ``release(signal=False)`` and arrives on the empty barrier itself.
    Around the read it also holds ``d``, a single-warp Umma-consumer channel. Releasing ``d``
    cannot publish the thread read, but that failed edge must not override the raw signal
    that might.
    """

    def __init__(self):
        super().__init__(raw=False)
        self.d = Slots(1, Threads, Umma)

    @role(warps=0)
    @cute.jit
    def prod(self, ctx, *, c: Producer, d: Producer):
        for _ in cutlass.range(ctx.n, unroll=1):
            with d.produce(0):
                pass
            for s in cutlass.range_constexpr(2):
                with c.produce(s) as h:
                    h.access("Q", write=True)
        return c, d

    @role(warps=1)
    @cute.jit
    def cons(self, ctx, *, c: Consumer, d: Consumer):
        for _ in cutlass.range(ctx.n, unroll=1):
            g = d.wait(0)
            for s in cutlass.range_constexpr(2):
                h = c.wait(s)
                h.access("P", read=True)
                h.release(signal=False)
                cute.arch.mbarrier_arrive(h.empty_barrier)
            g.release()
        return c, d


class SameRoleRawRoundTrip(Model):
    """One role TMA-writes Q in one handle of ``t`` and reads P (Q overlaps P) in the next;
    ``sink`` releases both stages, with ``signal=False`` when ``raw``. The write -> read order
    is a round trip through that release; the read -> next write order has no edge at all."""

    def __init__(self, raw: bool):
        self.raw = raw
        self.smem_plan = SmemPlan()
        p = self.smem_plan.buffer("P", cutlass.Int32, align=128)
        q = self.smem_plan.buffer("Q", cutlass.Int32, overlaps=p)
        override = {"empty_counts": 1} if raw else None
        self.t = Slots(1, Tma(128), Threads, buffer={"P": p, "Q": q}, override=override)

    def layouts(self):
        return {"P": cute.make_layout((32, 1)), "Q": cute.make_layout((32, 1))}

    @role(warps=0)
    @cute.jit
    def load(self, ctx, *, t: Producer):
        for _ in cutlass.range(ctx.n, unroll=1):
            with t.produce(0) as h:
                h.access("Q", write=True, by="tma")
            with t.produce(0) as h:
                h.access("P", read=True)
        return t

    @role(warps=1)
    @cute.jit
    def sink(self, ctx, *, t: Consumer):
        for _ in cutlass.range(ctx.n, unroll=1):
            for _k in cutlass.range_constexpr(2):
                h = t.wait(0)
                if cutlass.const_expr(self.raw):
                    if cute.arch.lane_idx() == 0:
                        cute.arch.mbarrier_arrive(h.empty_barrier)
                    h.release(signal=False)
                else:
                    h.release()
        return t


# A round-robin ring: its epochs alternate between the instances, which the model's epoch
# matching does not follow, so an ordering through it is unverified, as through an exclusive
# ring, never a potential hazard.


class RoundRobinRoundTrip(Model):
    """``prod`` writes S and publishes it on round-robin ``s``; instance j of ``soft`` reads its
    warp's lanes of P (an alias in S) in epochs j, j + 2, ..., then hands the epoch back on
    round-robin ``back``, which prod waits for before its next write: a valid ordering.
    ``early``: soft reads P before waiting for it, which no path orders after the write."""

    def __init__(self, early: bool):
        self.early = early
        rr = Sharing.ROUND_ROBIN
        self.s = Ring(2, Threads, Threads, consumer_sharing=rr, commit_fence="tmem_store")
        self.back = Ring(2, Threads, Threads, producer_sharing=rr)
        self.tmem_plan = TmemPlan().region("S", 128).alias("P", of="S", offset=64, cols=64)

    @role(warps=0)
    @cute.jit
    def prod(self, ctx, *, s: Producer, back: Consumer, tmem: Tmem):
        for _ in cutlass.range(ctx.n, unroll=1):
            tmem.access("S", write=True, lanes=range(32, 96))
            with s.produce():
                pass
            with back.consume():
                pass
        return s, back

    @role(warps=[range(1, 2), range(2, 3)])
    @cute.jit
    def soft(self, ctx, *, s: Consumer, back: Producer, tmem: Tmem):
        for _ in cutlass.range(ctx.n, unroll=1):
            if cutlass.const_expr(self.early):
                tmem.access("P", read=True)
            with s.consume():
                if cutlass.const_expr(not self.early):
                    tmem.access("P", read=True)
            with back.produce():
                pass
        return s, back


class JoinedRawEpoch(Model):
    """Three epochs on a two-stage ring. The joiner's first wait follows the producer's
    first commit (publish); its first release precedes the producer's third acquire (reuse).
    X/Y/Z alias one stage. The consumer writing Z is unordered against the joiner reading Y;
    raw state cannot hide this conflict. The TMEM pairs rely on the channel edges alone.
    """

    def __init__(self, raw: str):
        self.raw = raw
        self.smem_plan = SmemPlan()
        x = self.smem_plan.buffer("X", cutlass.Int32)
        y = self.smem_plan.buffer("Y", cutlass.Int32, overlaps=x)
        z = self.smem_plan.buffer("Z", cutlass.Int32, overlaps=x)
        self.ch = Ring(
            2,
            consumer_sharing=RoundRobin("even", "odd"),
            buffer={"X": x, "Y": y, "Z": z},
            commit_fence="tmem_store",
            release_fence="tmem_load",
        )
        self.other = Ring(1)
        self.tmem_plan = (
            TmemPlan()
            .region("sent", 32)
            .alias("received", of="sent", offset=0, cols=32)
            .region("released", 32)
            .alias("reused", of="released", offset=0, cols=32)
        )

    def layouts(self):
        return {name: cute.make_layout((32, 2)) for name in ("X", "Y", "Z")}

    @role(warps=0)
    @cute.jit
    def prod(self, ctx, *, ch: Producer, other: Producer, tmem: Tmem):
        if cutlass.const_expr(self.raw == "prod"):
            advance_state(ch.state, 2)  # same stage, opposite phase
        if cutlass.const_expr(self.raw == "other"):
            other.state.advance()
        with ch.produce() as h:
            tmem.access("sent", write=True)
            h.access("X", write=True)
        ch.acquire().commit()
        with ch.produce():
            tmem.access("reused", write=True)
        return ch, other

    @role(warps=4)  # same TMEM lanes as warp 0
    @cute.jit
    def tap(self, ctx, *, ch: Consumer, tmem: Tmem):
        if cutlass.const_expr(self.raw == "tap"):
            advance_state(ch.state, 2)
        with ch.consume() as h:
            tmem.access("received", read=True)
            tmem.access("released", read=True)
            h.access("Y", read=True)
        for _ in cutlass.range_constexpr(2):
            ch.wait().release()
        return ch

    @role(warps=2)
    @cute.jit
    def even(self, ctx, *, ch: Consumer, other: Consumer):
        for _ in cutlass.range_constexpr(2):
            with ch.consume() as h:
                h.access("Z", write=True)
        return ch, other

    @role(warps=3)
    @cute.jit
    def odd(self, ctx, *, ch: Consumer):
        if cutlass.const_expr(self.raw == "odd"):
            ch.state.advance()  # redirect this rotator's arrival to an even stage
        ch.wait().release()
        return ch


@pytest.mark.parametrize("raw", ["prod", "tap", "odd", "other"])
def test_joined_handoffs_require_known_channel_epochs(raw):
    op = JoinedRawEpoch(raw)
    compile_quietly(op)
    expected = "no hazard found" if raw == "other" else "unverified"
    assert op.checks().aliases == {
        ("received", "sent"): expected,
        ("reused", "released"): expected,
        ("Y", "X"): expected,
        ("Z", "X"): expected,
        ("Z", "Y"): "potential hazard",
    }, alias_section(op)


class InitialCredit(Model):
    """Two consumers write the same TMEM lanes under a single publication. The initial
    producer acquire doesn't wait for either reader, even if a third consumer moves its end."""

    def __init__(self, guarded: bool):
        self.guarded = guarded
        self.ch = Ring(1)
        self.tmem_plan = TmemPlan().region("S", 32).alias("P", of="S", offset=0, cols=32)

    @role(warps=0)
    @cute.jit
    def prod(self, ctx, *, ch: Producer):
        if cutlass.const_expr(not self.guarded) or ctx.n > 0:
            ch.acquire().commit()
        return ch

    @role(warps=1)
    @cute.jit
    def left(self, ctx, *, ch: Consumer, tmem: Tmem):
        if cutlass.const_expr(not self.guarded) or ctx.n > 0:
            with ch.consume():
                tmem.access("S", write=True)
        return ch

    @role(warps=5)  # Same TMEM lanes as warp 1.
    @cute.jit
    def right(self, ctx, *, ch: Consumer, tmem: Tmem):
        if cutlass.const_expr(not self.guarded) or ctx.n > 0:
            with ch.consume():
                tmem.access("P", write=True)
        return ch

    @role(warps=2)
    @cute.jit
    def third(self, ctx, *, ch: Consumer):
        if cutlass.const_expr(not self.guarded) or ctx.n > 0:
            ch.state.advance()
            ch.wait().release()
        return ch


@pytest.mark.parametrize("guarded", [False, True])
def test_initial_empty_stage_does_not_order_two_readers(guarded):
    op = InitialCredit(guarded)
    compile_quietly(op)
    assert op.checks().aliases[("P", "S")] == "potential hazard", alias_section(op)


# Two channels binding one buffer overlap themselves (X ~ X).

ACROSS_CHANNELS = r"no channel path orders them; ordering outside channel paths"
SHIFTED = r"a\[0\]: an earlier branch or unmatched loop may change which epoch"


class PitchedSlots(Model):
    """Y[1] aliases the second half of X[0]. Publishing slot 1 first leaves them unordered."""

    def __init__(self, read_slot: int, *, annotate: bool = True):
        self.read_slot = read_slot
        self.annotate = annotate
        self.smem_plan = SmemPlan()
        x = self.smem_plan.buffer("X", cutlass.Int32)
        y = self.smem_plan.buffer("Y", cutlass.Int32, overlaps=x)
        self.ch = Slots(2, Threads, Threads, buffer={"X": x, "Y": y})

    def layouts(self):
        return {"X": cute.make_layout((64, 2)), "Y": cute.make_layout((32, 2))}

    @role(warps=0)
    @cute.jit
    def prod(self, ctx, *, ch: Producer):
        with ch.produce(1):
            pass
        with ch.produce(0) as h:
            h.access("X", write=True)
        return ch

    @role(warps=1)
    @cute.jit
    def cons(self, ctx, *, ch: Consumer):
        with ch.consume(self.read_slot) as h:
            if cutlass.const_expr(self.annotate):
                h.access("Y", read=True)
            else:
                h.data["Y"][cute.arch.lane_idx()]
        with ch.consume(1 - self.read_slot):
            pass
        return ch


class SlotsSharingOneBuffer(Model):
    """Two Slots channels bind X: ``prod`` writes slot 0 through ``a`` then ``b``. With ``overlap``, ``a`` also
    binds Y over X, and ``cons`` reads Y through ``a``."""

    # - unordered: base path; no channel path orders b's write after cons's read of a.
    # - ordered: second a.produce(0) waits for cons to release the first exchange before b writes.
    # - raw_later: ordered, but cons reads slot 0 through the second a exchange's unannotated h.data.
    # - raw_other_slot: cons annotates slot 1 of a, then reads slot 0 via unannotated h.data.
    # - shifted_if: conditional extra a exchange before the main one may shift which epoch pairs.
    # - unequal_pub: 2 commits (last conditional) vs 3 consumes (2 conditional) leaves last commit unlinked.

    def __init__(self, mode: str, slots: int = 2, overlap: bool = False):
        self.mode, self.slots = mode, slots
        self.read = "Y" if overlap else "X"
        self.smem_plan = SmemPlan()
        x = self.smem_plan.buffer("X", cutlass.Int32, align=128)
        buffers = {"X": x, "Y": self.smem_plan.buffer("Y", cutlass.Int32, overlaps=x)} if overlap else x
        self.a = Slots(slots, Threads, Threads, buffer=buffers)
        self.b = Slots(slots, Threads, Threads, buffer=x)

    def layouts(self):
        return dict.fromkeys(self.smem_plan.buffers, cute.make_layout((64, self.slots)))

    @role(warps=0)
    @cute.jit
    def prod(self, ctx, *, a: Producer, b: Producer):
        lane = cute.arch.lane_idx()
        m = self.mode
        if cutlass.const_expr(m == "raw_other_slot"):
            with a.produce(1) as h:
                h.view(write=True)[lane] = ctx.n
        if cutlass.const_expr(m == "shifted_if"):
            if ctx.n > 0:
                with a.produce(0) as h0:
                    h0.view(write=True)[lane] = ctx.n
        with a.produce(0) as h:
            h.view("X", write=True)[lane] = ctx.n
        if cutlass.const_expr(m in ("ordered", "raw_later")):
            with a.produce(0):  # waits for cons to release the first exchange
                pass
        with b.produce(0) as h:
            h.view(write=True)[lane] = ctx.n + 1
        if cutlass.const_expr(m == "unequal_pub"):
            if ctx.n > 0:
                with a.produce(0):
                    pass
        return a, b

    @role(warps=1)
    @cute.jit
    def cons(self, ctx, *, a: Consumer, b: Consumer):
        lane = cute.arch.lane_idx()
        m = self.mode
        if cutlass.const_expr(m == "raw_other_slot"):
            with a.consume(1) as h:
                h.view(read=True)[lane]
        if cutlass.const_expr(m == "unequal_pub"):
            if ctx.n == 1:
                with a.consume(0):
                    pass
            if ctx.n > 1:
                with a.consume(0):
                    pass
        with a.consume(0) as h:
            if cutlass.const_expr(m == "raw_other_slot"):
                h.data[lane]
            else:
                h.view(self.read, read=True)[lane]
        if cutlass.const_expr(m == "ordered"):
            with a.consume(0):
                pass
        elif cutlass.const_expr(m == "raw_later"):
            with a.consume(0) as h:
                h.data[lane]
        elif cutlass.const_expr(m == "shifted_if"):
            if ctx.n > 0:
                with a.consume(0):
                    pass
        with b.consume(0) as h:
            h.view(read=True)[lane]
        return a, b


class ConditionalRelay(Model):
    """X's slot 0 goes from writer through a to relay, then through b to reader; relay's exchange
    with writer and its first b commit sit in a branch, or with ``loop`` in a loop of ``n`` trips.
    Skipping it (``n == 0``), relay's unconditional b commit takes reader's first epoch without
    waiting on a, so reader's read races writer's write. With ``unequal``, reader's later,
    optional b waits are gone."""

    def __init__(self, loop: bool = False, unequal: bool = False):
        self.loop, self.unequal = loop, unequal
        self.smem_plan = SmemPlan()
        x = self.smem_plan.buffer("X", cutlass.Int32, align=128)
        self.a = Slots(2, Threads, Threads, buffer=x)
        self.b = Slots(2, Threads, Threads, buffer=x)

    def layouts(self):
        return {"X": cute.make_layout((64, 2))}

    @role(warps=0)
    @cute.jit
    def writer(self, ctx, *, a: Producer):
        with a.produce(0) as h:
            h.view(write=True)[cute.arch.lane_idx()] = ctx.n
        if cutlass.const_expr(self.loop):
            for _ in cutlass.range(ctx.n, unroll=1):
                with a.produce(0):
                    pass
        elif ctx.n > 0:
            with a.produce(0):
                pass
        return a

    @role(warps=1)
    @cute.jit
    def relay(self, ctx, *, a: Consumer, b: Producer):
        if cutlass.const_expr(self.loop):
            for _ in cutlass.range(ctx.n, unroll=1):
                with a.consume(0):
                    pass
                with b.produce(0):
                    pass
        elif ctx.n > 0:
            with a.consume(0):
                pass
            with b.produce(0):
                pass
        with b.produce(0):
            pass
        with a.consume(0):
            pass
        return a, b

    @role(warps=2)
    @cute.jit
    def reader(self, ctx, *, b: Consumer):
        with b.consume(0) as h:
            h.view(read=True)[cute.arch.lane_idx()]
        if cutlass.const_expr(self.unequal):
            pass
        elif cutlass.const_expr(self.loop):
            for _ in cutlass.range(ctx.n, unroll=1):
                with b.consume(0):
                    pass
        elif ctx.n > 0:
            with b.consume(0):
                pass
        return b


HAZARD, UNVERIFIED, SAFE = "potential hazard", "unverified", "no hazard found"


class SameRegion(Model):
    """The MMA warp issues two products. Neither nesting their handles nor committing the
    first product completes it before an operand read. Its two readers also need their own sync."""

    def __init__(self):
        self.tmem_plan = (
            TmemPlan()
            .region("nested", 32)
            .region("operand", 32)
            .region("acc", 32)
            .region("shared", 32)
            .region("store", 32)
        )
        self.a = Ring(1, Umma, Threads, release_fence=("tmem_load", "tmem_store"))
        self.c = Ring(2, Umma, Threads)

    @role(warps=0)
    @cute.jit
    def mma(self, ctx, *, a: Producer, c: Producer, tmem: Tmem):
        with a.produce():
            tmem.access("nested", write=True, by="umma")
            with c.produce():
                tmem.access("nested", read=True, by="umma")
            tmem.access("operand", write=True, by="umma")
            tmem.access("acc", write=True, by="umma")
            tmem.access("shared", write=True, by="umma")
            tmem.access("store", write=True, by="umma")
            tmem.access("store", write=True)
        with c.produce():
            tmem.access("operand", read=True, by="umma")
            tmem.access("acc", read=True, write=True, by="umma")
        return a, c

    @role(warps=1)
    @cute.jit
    def reader(self, ctx, *, a: Consumer, c: Consumer, tmem: Tmem):
        with a.consume():
            tmem.access("shared", read=True, lanes=range(32))
        c.wait().release()
        c.wait().release()
        return a, c

    @role(warps=2)
    @cute.jit
    def writer(self, ctx, *, a: Consumer, tmem: Tmem):
        with a.consume():
            tmem.access("shared", write=True, lanes=range(32))
        return a


def test_same_region_needs_completion():
    op = SameRegion()
    compile_quietly(op)
    assert op.checks().aliases == {
        ("nested", "nested"): HAZARD,
        ("operand", "operand"): HAZARD,
        ("store", "store"): HAZARD,
        ("acc", "acc"): UNVERIFIED,  # the trace doesn't give the accumulator shapes
        ("shared", "shared"): HAZARD,  # fan-out readers do not order each other
    }, alias_section(op)


class RoleBarrier(Model):
    """Read each region just before or after the sync. Only stores completed before it are ordered."""

    def __init__(self):
        self.tmem_plan = (
            TmemPlan().region("early", 32).region("late", 32).region("ready", 32).region("mma", 32).region("load", 32)
        )
        self.a = Ring(1, Threads, Threads, commit_fence="tmem_store")

    @role(warps=range(2))
    @cute.jit
    def mma(self, ctx, *, a: Producer, tmem: Tmem):
        with a.produce():
            tmem.access("early", write=True, warps=(0,))
            tmem.access("load", write=True, warps=(0,))
            named_barrier(3, 64)  # before the store wait
            tmem.access("load", read=True, warps=(1,), lanes=range(32))
            tmem.access("late", write=True, warps=(0,))
            tmem.access("ready", write=True, warps=(0,))
        tmem.access("early", read=True, by="umma", warps=(1,))
        tmem.access("late", read=True, by="umma", warps=(0,))
        tmem.access("mma", write=True, by="umma", warps=(0,))
        named_barrier(3, 64)  # after the store wait, but cannot complete the MMA
        tmem.access("ready", read=True, by="umma", warps=(0, 1))
        tmem.access("mma", read=True, warps=(1,))
        return a

    @role(warps=2)
    @cute.jit
    def drain(self, ctx, *, a: Consumer):
        a.wait().release()
        return a


def test_role_barrier_orders_only_completed_stores():
    op = RoleBarrier(alias_check="strict")
    compile_quietly(op)
    assert op.checks().aliases == {
        ("early", "early"): UNVERIFIED,
        ("late", "late"): UNVERIFIED,
        ("load", "load"): UNVERIFIED,
        ("ready", "ready"): SAFE,
        ("mma", "mma"): UNVERIFIED,
    }, alias_section(op)


class SignalBeforeCompletion(Model):
    """a's thread arrivals cannot complete the MMA write. q replies on a before waiting for c,
    so its reply cannot order the write before the next MMA reads X as an operand."""

    def __init__(self):
        self.tmem_plan = TmemPlan().region("X", 32)
        self.a = Ring(1, Threads, Threads)
        self.c = Ring(2, Umma, Threads)

    @role(warps=0)
    @cute.jit
    def p(self, ctx, *, a: Producer, c: Producer, tmem: Tmem):
        with a.produce(), c.produce():
            tmem.access("X", write=True, by="umma")
        with a.produce(), c.produce():
            tmem.access("X", read=True, by="umma")
        return a, c

    @role(warps=1)
    @cute.jit
    def q(self, ctx, *, a: Consumer, c: Consumer):
        for _ in cutlass.range_constexpr(2):
            a.wait().release()
        for _ in cutlass.range_constexpr(2):
            c.wait().release()
        return a, c


class SharedBarrier(Model):
    """A barrier that both roles join orders the store and the load; the graph has no such edge."""

    def __init__(self):
        self.tmem_plan = TmemPlan().region("X", 32)
        self.a = Ring(1, Threads, Threads, commit_fence="tmem_store")

    @role(warps=0)
    @cute.jit
    def p(self, ctx, *, a: Producer, tmem: Tmem):
        with a.produce():
            tmem.access("X", write=True)
        named_barrier(3, 64)
        return a

    @role(warps=4)
    @cute.jit
    def q(self, ctx, *, a: Consumer, tmem: Tmem):
        named_barrier(3, 64)
        tmem.access("X", read=True)
        a.wait().release()
        return a


class ConsumerRoundTrip(Model):
    """Changing only the name of the load must not change what the refill can relay."""

    def __init__(self, producer):
        self.a = Ring(1, producer, Threads, release_fence="tmem_store")
        self.tmem_plan = TmemPlan().region("X", 32).alias("Y", of="X", offset=0, cols=32)

    @role(warps=0)
    @cute.jit
    def p(self, ctx, *, a: Producer):
        a.acquire().commit()
        a.acquire().commit()
        return a

    @role(warps=range(1, 3))
    @cute.jit
    def q(self, ctx, *, a: Consumer, tmem: Tmem):
        with a.consume():
            tmem.access("X", write=True, warps=(1,))
        with a.consume():
            tmem.access("X", read=True, warps=(2,), lanes=range(32, 64))
            tmem.access("Y", read=True, warps=(2,), lanes=range(32, 64))
        return a


def test_only_thread_publication_relays_a_consumers_release():
    for producer, expected in [(Threads, SAFE), (CpAsync, UNVERIFIED)]:
        op = ConsumerRoundTrip(producer)
        compile_quietly(op)
        assert op.checks().aliases["Y", "X"] == expected
        if producer is CpAsync:
            assert op.checks().aliases["X", "X"] == expected


class CopyRelay(Model):
    """``load`` waits for X on ``a`` and fills a TMA stage, whose arrival is all that ``q`` waits for before
    it reads Y. The commit signals nothing, so what counts is that the copy follows the wait: it does if
    the wait comes ``"before"`` the acquire, may if ``"inside"`` the handle, and does not ``"after"`` the
    commit. With "refill", the acquire itself waits for the reader's release."""

    def __init__(self, wait: str):
        self.wait = wait
        self.tmem_plan = TmemPlan().region("X", 32).alias("Y", of="X", offset=0, cols=32)
        self.a = Ring(1, Umma, Threads)
        self.ld = Ring(1, Tma(128), Threads, release_fence="tmem_load")

    @role(warps=0)
    @cute.jit
    def p(self, ctx, *, a: Producer, ld: Consumer, tmem: Tmem):
        if cutlass.const_expr(self.wait == "refill"):
            with ld.consume():
                tmem.access("X", read=True)
        else:
            with a.produce():
                tmem.access("X", write=True, by="umma")
        ld.wait().release()
        return a, ld

    @role(warps=1)
    @cute.jit
    def load(self, ctx, *, a: Consumer, ld: Producer):
        if cutlass.const_expr(self.wait == "refill"):
            ld.acquire().commit()
        elif cutlass.const_expr(self.wait == "before"):
            a.wait().release()
        stage = ld.acquire()
        if cutlass.const_expr(self.wait == "inside"):
            a.wait().release()
        stage.commit()
        if cutlass.const_expr(self.wait == "after"):
            a.wait().release()
        return a, ld

    @role(warps=2)
    @cute.jit
    def q(self, ctx, *, ld: Consumer, tmem: Tmem):
        if cutlass.const_expr(self.wait == "refill"):
            ld.wait().release()
            ld.wait().release()
            tmem.access("Y", write=True, by="umma")
        elif cutlass.const_expr(self.wait == "inside"):
            ld.peek()
            tmem.access("Y", read=True)
            ld.wait().release()
        else:
            with ld.consume():
                tmem.access("Y", read=True)
        return ld


class ReorderedCopies(Model):
    """Every trip, ``load`` takes stage 0, waits for X, fills stage 1 and only then commits stage 0, whose
    copy may be older than the wait. ``q`` reads X after stage 0 alone."""

    def __init__(self):
        self.tmem_plan = TmemPlan().region("X", 32)
        self.a = Ring(1, Umma, Threads)
        self.ld = Ring(2, Tma(128), Threads)
        self.b = Ring(1, Threads, Umma, commit_fence="tmem_load")

    @role(warps=0)
    @cute.jit
    def p(self, ctx, *, a: Producer, b: Consumer, tmem: Tmem):
        for _ in cutlass.range(ctx.n, unroll=1):
            with a.produce():
                tmem.access("X", write=True, by="umma")
            b.wait().release()
        return a, b

    @role(warps=1)
    @cute.jit
    def load(self, ctx, *, a: Consumer, ld: Producer):
        for _ in cutlass.range(ctx.n, unroll=1):
            first = ld.acquire()
            a.wait().release()
            ld.acquire().commit()
            first.commit()
        return a, ld

    @role(warps=2)
    @cute.jit
    def q(self, ctx, *, ld: Consumer, b: Producer, tmem: Tmem):
        for _ in cutlass.range(ctx.n, unroll=1):
            ld.wait().release()
            tmem.access("X", read=True)
            ld.wait().release()
            b.acquire().commit()
        return ld, b


class StageOrder(Model):
    """q reads after stage 0 alone. That orders X exactly when p writes before committing stage 0.
    Test both ways the second stage can overtake the first: commit first, or wait first (span)."""

    def __init__(self, span: bool = False):
        self.span = span
        self.tmem_plan = TmemPlan().region("X", 32)
        if span:
            self.tmem_plan.alias("Y", of="X", offset=0, cols=32)
        self.a = Ring(2, Umma, Threads, release_fence="tmem_load")

    @role(warps=0)
    @cute.jit
    def p(self, ctx, *, a: Producer, tmem: Tmem):
        if cutlass.const_expr(self.span):
            span = a.span()
            second = a.acquire()
            for i in cutlass.range(2):
                span.begin(i)
            span.commit()
            tmem.access("X", write=True, by="umma")
            second.commit()
        else:
            first = a.acquire()
            a.acquire().commit()
            tmem.access("X", write=True, by="umma")
            first.commit()
        return a

    @role(warps=1)
    @cute.jit
    def q(self, ctx, *, a: Consumer, tmem: Tmem):
        with a.consume():
            tmem.access("Y" if self.span else "X", read=True)
        a.wait().release()
        return a


class OvertakenSpanUnequalCounts(StageOrder):
    """As above on ``q``'s side, after a loop whose two traced trips leave ``p`` more commits than ``q`` waits. The
    last stage ``q`` takes is neither its last wait nor ``p``'s last commit, which follows the write."""

    @role(warps=0)
    @cute.jit
    def p(self, ctx, *, a: Producer, tmem: Tmem):
        for _ in cutlass.range(1):
            a.acquire().commit()
        first = a.acquire()
        a.acquire().commit()
        tmem.access("X", write=True, by="umma")
        first.commit()
        return a

    @role(warps=1)
    @cute.jit
    def q(self, ctx, *, a: Consumer, tmem: Tmem):
        a.wait().release()
        span = a.span()
        second = a.wait()
        tmem.access("Y", read=True)
        for i in cutlass.range(2):
            span.begin(i)
        span.release()
        second.release()
        return a


class TwoWayReuse(Model):
    """``p`` writes X under ``a`` and ``q`` reads it there. With ``raw``, ``p`` signals ``a`` by hand. Otherwise
    ``p`` drains ``a`` with ``tail()`` and writes X again under ``b``."""

    def __init__(self, raw: bool):
        self.raw = raw
        self.tmem_plan = TmemPlan().region("X", 32)
        self.a = Ring(1, Umma, Threads, release_fence="tmem_load")
        self.b = Ring(1, Umma, Threads)

    @role(warps=0)
    @cute.jit
    def p(self, ctx, *, a: Producer, b: Producer, tmem: Tmem):
        first = a.acquire()
        tmem.access("X", write=True, by="umma")
        first.commit(signal=not self.raw)
        if cutlass.const_expr(not self.raw):
            a.tail()
        with b.produce():
            if cutlass.const_expr(not self.raw):
                tmem.access("X", write=True, by="umma")
        return a, b

    @role(warps=1)
    @cute.jit
    def q(self, ctx, *, a: Consumer, b: Consumer, tmem: Tmem):
        with a.consume():
            tmem.access("X", read=True)
        b.wait().release()
        return a, b


CHANNEL = r"no channel path orders them \[channel\]"
VERDICTS = {  # id: (model, pair, status, evidence regex in the alias section)
    "pitched_slots_ordered": (lambda: PitchedSlots(0), "Y ~ X", SAFE, ""),
    "pitched_slots_race": (lambda: PitchedSlots(1), "Y ~ X", HAZARD, CHANNEL),
    "pitched_slots_unannotated": (
        lambda: PitchedSlots(1, annotate=False),
        "Y ~ X",
        UNVERIFIED,
        r"cons acquires Y .*without annotating its accesses",
    ),
    "ring1": (lambda: RingTmemHandoff(1), "P ~ S", SAFE, ""),
    # tcgen05.ld completes only at tcgen05.wait::ld: a release without it may let the next MMA
    # overwrite columns a load still reads.
    "ring1_unwaited_load": (
        lambda: RingTmemHandoff(1, waited=False),
        "P ~ S",
        UNVERIFIED,
        r"tcgen05\.ld completes only at .*\[tmem_load\]",
    ),
    # One shared handoff stopped only by an unverified completion orders the pair on its own:
    # another shared channel that cannot complete the accesses must not turn it into a hazard.
    "ring1_unwaited_load_beside_control": (
        RingTmemHandoffBesideControl,
        "P ~ S",
        UNVERIFIED,
        r"tcgen05\.ld completes only at .*\[tmem_load\]",
    ),
    "ring2": (lambda: RingTmemHandoff(2), "P ~ S", HAZARD, CHANNEL),
    # One handoff fails twice: an unverified store and an MMA read a thread arrival cannot
    # complete. The hazard must not hide behind the unverified finding.
    "umma_read_thread_release": (UmmaReadReleasedByThreads, "P ~ S", HAZARD, r"\[commit\]"),
    "loop_carried": (
        LoopCarriedMma,
        "P ~ S",
        HAZARD,
        r"mma write S\[0\] by umma @ .* then mma read P\[0\] by umma @ .*not a pipelined pair",
    ),
    "loop_in_handle": (LoopInsideHandle, "P ~ S", HAZARD, ""),  # the handle must not hide it
    "tma_other_channel": (TmaThroughOtherChannel, "Y ~ X", HAZARD, r"\[complete_tx\]"),
    "no_proxy_fence": (lambda: ThreadsWriteForUmma(None), "Y ~ X", UNVERIFIED, r"\[proxy\]"),
    "proxy_fence": (lambda: ThreadsWriteForUmma("hand"), "Y ~ X", SAFE, ""),
    "derived_proxy_fence": (lambda: ThreadsWriteForUmma("derived"), "Y ~ X", SAFE, ""),
    # Keep signal=False closes in the graph: raw signaling leaves ordering unverified,
    # not a potential hazard, even under strict mode.
    "release": (lambda: RawReleaseOverlap(False), "Q ~ P", SAFE, ""),
    "raw_release": (
        lambda: RawReleaseOverlap(True),
        "Q ~ P",
        UNVERIFIED,
        r"only a raw signal \(signal=False\) would order them",
    ),
    "raw_commit_beside_tma": (RawCommitBesideTma, "Q ~ P", UNVERIFIED, ""),
    "raw_release_beside_umma": (RawReleaseBesideUmma, "Q ~ P", UNVERIFIED, "only a raw signal"),
    # The write -> read pair, ordered only through the raw release, is unverified. Reporting it
    # must not end the scan before the read -> next-write pair, a potential hazard.
    "unverified_then_hazard": (
        lambda: SameRoleRawRoundTrip(raw=True),
        "Q ~ P",
        HAZARD,
        r"\[pipelined\]",
    ),
    # Keep round-robin edges in the graph: unknown epoch matching is unverified,
    # not a potential hazard, even under strict mode.
    "round_robin": (
        lambda: RoundRobinRoundTrip(early=False),
        "P ~ S",
        UNVERIFIED,
        "s: round-robin ring, epochs alternate between instances",
    ),
    "round_robin_early_read": (lambda: RoundRobinRoundTrip(early=True), "P ~ S", HAZARD, CHANNEL),
    # One buffer bound by two channels (X ~ X): channel-ordered is safe; unordered,
    # raw-on-other-slot, shifted-epoch, and conditional-last-commit cases are unverified.
    "buffer_across_slots_ordered": (lambda: SlotsSharingOneBuffer("ordered"), "X ~ X", SAFE, ""),
    "buffer_across_slots_unordered": (lambda: SlotsSharingOneBuffer("unordered"), "X ~ X", UNVERIFIED, ACROSS_CHANNELS),
    "buffer_raw_annotated_on_another_slot": (
        lambda: SlotsSharingOneBuffer("raw_other_slot"),
        "X ~ X",
        UNVERIFIED,
        r"cons acquires X through a without annotating its accesses",
    ),
    "buffer_shifted_if_before_reuse": (lambda: SlotsSharingOneBuffer("shifted_if"), "X ~ X", UNVERIFIED, SHIFTED),
    "buffer_unequal_count_publication": (
        lambda: SlotsSharingOneBuffer("unequal_pub"),
        "X ~ X",
        UNVERIFIED,
        r"a\[0\]: \w+ \w+ [23] vs \w+ \w+ [23] per traced work item",
    ),
    # A commit in a branch or loop that a later unconditional one may replace orders no wait.
    "buffer_conditional_relay": (ConditionalRelay, "X ~ X", UNVERIFIED, r"b\[0\]: an earlier branch"),
    "buffer_conditional_relay_unequal": (
        lambda: ConditionalRelay(unequal=True),
        "X ~ X",
        UNVERIFIED,
        r"b\[0\]: \w+ \w+ 2 vs \w+ \w+ 1 per traced work item",
    ),
    "buffer_loop_relay": (lambda: ConditionalRelay(loop=True), "X ~ X", UNVERIFIED, r"b\[0\]: an earlier branch"),
    "buffer_loop_relay_unequal": (
        lambda: ConditionalRelay(loop=True, unequal=True),
        "X ~ X",
        UNVERIFIED,
        r"b\[0\]: \w+ \w+ 3 vs \w+ \w+ 1 per traced work item",
    ),
    # Raw h.data is covered only by an annotation through its own handle, not the slot's earlier one.
    "buffer_raw_through_later_handle": (
        lambda: SlotsSharingOneBuffer("raw_later"),
        "X ~ X",
        UNVERIFIED,
        r"cons acquires X through a without annotating its accesses",
    ),
    # One-stage channels have no distinct stages to overlap; ordering still decides.
    "buffer_one_slot_ordered": (lambda: SlotsSharingOneBuffer("ordered", slots=1), "X ~ X", SAFE, ""),
    "buffer_one_slot_unordered": (
        lambda: SlotsSharingOneBuffer("unordered", slots=1),
        "X ~ X",
        UNVERIFIED,
        ACROSS_CHANNELS,
    ),
    # One TMEM region outside any single two-way handoff is examined like a declared alias.
    "region_signal_before_completion": (SignalBeforeCompletion, "X ~ X", HAZARD, r"\[pipelined\]"),
    "region_shared_barrier": (SharedBarrier, "X ~ X", UNVERIFIED, "ordering outside channel paths"),
    "region_reordered_commits": (StageOrder, "X ~ X", SAFE, ""),
    "region_raw_signal": (lambda: TwoWayReuse(raw=True), "X ~ X", UNVERIFIED, "only a raw signal"),
    "region_reused_after_tail": (lambda: TwoWayReuse(raw=False), "X ~ X", UNVERIFIED, "ordering outside channel paths"),
    "copy_refill": (lambda: CopyRelay("refill"), "Y ~ X", SAFE, ""),
    "copy_after_wait": (lambda: CopyRelay("before"), "Y ~ X", SAFE, ""),
    "copy_maybe_after_wait": (lambda: CopyRelay("inside"), "Y ~ X", UNVERIFIED, "whether a TMA copy was issued"),
    "copy_before_wait": (lambda: CopyRelay("after"), "Y ~ X", HAZARD, CHANNEL),
    "span_overtaken": (lambda: StageOrder(span=True), "Y ~ X", HAZARD, CHANNEL),
    "span_overtaken_unequal": (
        lambda: OvertakenSpanUnequalCounts(span=True),
        "Y ~ X",
        UNVERIFIED,
        "per traced work item",
    ),
    "copies_reordered_in_loop": (ReorderedCopies, "X ~ X", UNVERIFIED, ""),
    # Y over X, both bound to one-stage a: ordering decides, as for one buffer.
    "overlap_one_slot_ordered": (lambda: SlotsSharingOneBuffer("ordered", 1, overlap=True), "Y ~ X", SAFE, ""),
    "overlap_one_slot_unordered": (
        lambda: SlotsSharingOneBuffer("unordered", 1, overlap=True),
        "Y ~ X",
        HAZARD,
        CHANNEL,
    ),
}


@pytest.mark.parametrize("case", VERDICTS)
def test_alias_verdicts(case):
    """Each model's pair gets its verdict; only a potential hazard raises under ``strict``."""
    make, pair, expected, evidence = VERDICTS[case]
    op = make()
    # no_proxy_fence also has a missing fence, which raises in strict mode.
    if expected != HAZARD and case != "no_proxy_fence":
        op = op.with_settings(alias_check="strict")
    compile_quietly(op)
    text = alias_section(op)
    assert status(op, pair) == expected, text
    assert re.search(evidence, text), text


def _event(kind: str, where: tuple = (), /, **data) -> Event:
    return Event(kind, data, "toy.py:1", where, ())


IF, LOOP = ((7, "if"),), ((7, "loop"),)


@pytest.mark.parametrize(
    "load, store, wait, signal, completed",
    [
        ((), None, (), (), False),  # nothing completes the load
        ((), (), (), (), True),  # a later same-warp store, waited: ld -> st is pipelined
        ((), IF, (), (), False),  # the store may be skipped
        ((), LOOP, (), (), False),  # in a loop that may run zero times
        ((), (), IF, (), False),  # the wait::st may be skipped
        ((), IF, IF, IF, True),  # the signal runs only where the store and its wait ran
        (IF, IF, IF, (), True),  # and the load only there
    ],
    ids=[
        "no_store",
        "store",
        "store_in_if",
        "store_in_loop",
        "wait_in_if",
        "signal_in_if",
        "load_in_if",
    ],
)
def test_load_completes_only_through_a_store_on_every_path(load, store, wait, signal, completed):
    """A tcgen05.ld handed to a later writer completes through a later tcgen05.st of the same
    warp and its wait::st only if both run whenever the load and the signal do. The wait::st is
    another channel's fenced release, as managed signals record it: on the close event."""
    loaded = SimpleNamespace(agent="threads", read=True, write=False, storage=("tmem", "x"), parts=None)
    writer = SimpleNamespace(agent="umma", read=False, write=True)
    events = [_event("access", load)]
    if store is not None:
        events.append(_event("access", store, write=True, agent="threads", storage=("tmem", "y"), warps=None))
    other = Slots(1, Umma, Threads, release_fence="tmem_store")
    release = SimpleNamespace(chan=other, producer=False, role="r")
    events += [
        _event("close", wait, handle=release, signal=True, fenced=True),
        _event("close", signal),
    ]
    role = RoleEvents("r", (0,), False, events, None)
    seq = list(range(len(events)))
    found = completion(loaded, writer, role, seq, 0, len(events) - 1, mech="Threads", fence=(), own=False)
    assert (found is None) == completed, found
    if not completed:
        assert (found.severity, found.rule) == (UNVERIFIED, "tmem_load")


class Handoff(Model):
    """Warps 0 and 4 share TMEM lanes. Only a handoff between the store and load can order them."""

    def __init__(self, handoff: str, columns: range = range(32)):
        self.handoff = handoff
        self.columns = columns
        self.ch = Ring(1, commit_fence="tmem_store")
        self.tmem_plan = TmemPlan().region("X", 32).alias("Y", of="X", offset=0, cols=1)

    @cute.jit
    def store(self, tmem):
        ptr = tmem.view("X", write=True, cols=self.columns)
        if cutlass.const_expr(bool(self.columns)):
            _st(ptr.toint(), cute.arch.lane_idx())

    @role(warps=0)
    @cute.jit
    def sender(self, ctx, *, ch: Producer, tmem: Tmem):
        if cutlass.const_expr(self.handoff != "same_branch"):
            self.store(tmem)
        if cutlass.const_expr(self.handoff == "always"):
            ch.acquire().commit()
        elif cutlass.const_expr(self.handoff == "loop"):
            for _ in cutlass.range(ctx.n):
                ch.acquire().commit()
        elif cutlass.const_expr(self.handoff != "none"):
            if ctx.n > 0:
                if cutlass.const_expr(self.handoff == "same_branch"):
                    self.store(tmem)
                ch.acquire().commit()
        return ch

    @role(warps=4)
    @cute.jit
    def receiver(self, ctx, *, ch: Consumer, tmem: Tmem):
        if cutlass.const_expr(self.handoff == "always"):
            ch.wait().release()
        elif cutlass.const_expr(self.handoff == "loop"):
            for _ in cutlass.range(ctx.n):
                ch.wait().release()
        elif cutlass.const_expr(self.handoff != "none"):
            if ctx.n > 0:
                ch.wait().release()
                if cutlass.const_expr(self.handoff == "same_branch"):
                    _ld(tmem.view("Y", read=True).toint())
        if cutlass.const_expr(self.handoff != "same_branch"):
            _ld(tmem.view("Y", read=True).toint())
        return ch


@pytest.mark.parametrize("handoff", ["branch", "loop"])
def test_skippable_handoff_does_not_order_unconditional_tmem(handoff):
    raises_protocol("no channel path orders them", lambda: trace_probe(Handoff(handoff, alias_check="strict")))


@pytest.mark.parametrize("handoff", ["always", "same_branch"])
def test_handoff_on_the_access_path_orders_tmem(handoff):
    op = Handoff(handoff, alias_check="strict")
    trace_probe(op)
    assert op.checks().aliases == {("Y", "X"): "no hazard found"}


class RelayedHandoff(Handoff):
    """The final wait is unconditional, but the relay can send without waiting for the writer."""

    def __init__(self):
        super().__init__("always")
        self.done = Ring(1)

    @role(warps=2)
    @cute.jit
    def relay(self, ctx, *, ch: Consumer, done: Producer):
        if ctx.n > 0:
            ch.wait().release()
        done.acquire().commit()
        return ch, done

    @role(warps=4)
    @cute.jit
    def receiver(self, ctx, *, done: Consumer, tmem: Tmem):
        done.wait().release()
        _ld(tmem.view("Y", read=True).toint())
        return done


def test_skippable_wait_does_not_publish_an_access_through_a_relay():
    raises_protocol("no channel path orders them", lambda: trace_probe(RelayedHandoff(alias_check="strict")))


def test_descending_columns_conflict_at_column_zero():
    op = Handoff("none", range(31, -1, -1), alias_check="strict")
    raises_protocol("no channel path orders them", lambda: trace_probe(op))


def test_empty_footprint_does_not_conflict():
    op = Handoff("none", range(0, 8, -1), alias_check="strict")
    trace_probe(op)
    assert op.checks().aliases == {("Y", "X"): "no hazard found"}


def test_non_range_footprint_callback_raises():
    op = Handoff("none", {4: range(32)}.get, alias_check="strict")
    with pytest.raises(TypeError, match="TMEM lanes/cols footprint must be a range"):
        trace_probe(op)


class HoistedStore(Handoff):
    """Unconditional store ordered by a conditional publish whose matching wait encloses the load."""

    def __init__(self):
        super().__init__("same_branch")

    @role(warps=0)
    @cute.jit
    def sender(self, ctx, *, ch: Producer, tmem: Tmem):
        self.store(tmem)
        if ctx.n > 0:
            ch.acquire().commit()
        return ch


def test_write_before_conditional_publish_orders_guarded_read():
    op = HoistedStore(alias_check="strict")
    trace_probe(op)
    assert op.checks().aliases == {("Y", "X"): "no hazard found"}


class SpanReadAfterLoop(Handoff):
    """A span's counted loop (n >= 1) runs begin(0) before post-loop reads inside the span."""

    def __init__(self, guarded: bool = False):
        super().__init__("always")
        self.guarded = guarded

    @role(warps=4)
    @cute.jit
    def receiver(self, ctx, *, ch: Consumer, tmem: Tmem):
        if cutlass.const_expr(self.guarded):
            if ctx.n > 0:
                s = ch.span()
                for v in cutlass.range(2):
                    s.begin(v)
                s.release()
            _ld(tmem.view("Y", read=True).toint())
        else:
            s = ch.span()
            for v in cutlass.range(2):
                s.begin(v)
            _ld(tmem.view("Y", read=True).toint())
            s.release()
        return ch


def test_span_read_after_counted_loop_is_ordered():
    op = SpanReadAfterLoop(alias_check="strict")
    trace_probe(op)
    assert op.checks().aliases == {("Y", "X"): "no hazard found"}
    raises_protocol("no channel path orders them", lambda: trace_probe(SpanReadAfterLoop(True, alias_check="strict")))


# Role-body self.buffer() calls outside a buffer's binding channels are listed as inspection findings.

RAW_BUFFER_REASON = "test: a raw barrier orders this read"


class UnboundBufferReader(Model):
    """``prep`` publishes X to ``softmax`` through ``meta``; ``mode`` controls whether the unbound
    ``mma`` role or the bound ``softmax`` role calls ``self.buffer()``. In ``partial`` mode ``side``
    (prep -> mma) binds X too, so ``softmax`` binds only one of its owners."""

    def __init__(self, mode: str, alias_check: str = "strict"):
        self.mode = mode
        self.alias_check = alias_check
        self.smem_plan = SmemPlan()
        x = self.smem_plan.buffer("X", cutlass.Int32, align=128)
        if mode == "overlap":
            self.smem_plan.buffer("Y", cutlass.Int32, align=128, overlaps=x)
        self.meta = Ring(2, Threads, Threads, buffer=x)
        self.side = Ring(2, Threads, Threads, buffer=x if mode == "partial" else None)

    def layouts(self):
        layout = cute.make_layout((32, 2))
        return {"X": layout, "Y": layout} if self.mode == "overlap" else {"X": layout}

    @role(warps=0)
    @cute.jit
    def prep(self, ctx, *, meta: Producer, side: Producer):
        for _ in cutlass.range(ctx.n, unroll=1):
            with meta.produce() as h:
                h.access(write=True)
            with side.produce():
                pass
        return meta, side

    @role(warps=1)
    @cute.jit
    def softmax(self, ctx, *, meta: Consumer):
        for _ in cutlass.range(ctx.n, unroll=1):
            with meta.consume() as h:
                h.access(read=True)
        if cutlass.const_expr(self.mode in ("bound", "partial")):
            self.buffer("X")[1, 1] = cutlass.Int32(0)
        elif cutlass.const_expr(self.mode in ("opted_out_shared", "opted_out_bound")):
            self.read_raw()
        return meta

    @role(warps=2)
    @cute.jit
    def mma(self, ctx, *, side: Consumer):
        for _ in cutlass.range(ctx.n, unroll=1):
            with side.consume():
                pass
        if cutlass.const_expr(self.mode in ("opted_out", "opted_out_shared")):
            self.read_raw()
        elif cutlass.const_expr(self.mode in ("unbound", "overlap")):
            x = self.buffer("Y" if self.mode == "overlap" else "X")
            x[0, 1] = x[0, 0]
        return side

    def read_raw(self):
        """One opt-out site, traced by every role that calls it."""
        with unchecked("raw-buffer", reason=RAW_BUFFER_REASON):
            x = self.buffer("X")
        x[0, 1] = x[0, 0]


WAIVED = rf"mma: '{RAW_BUFFER_REASON}' -> self\.buffer\('X'\) at "
STALE = rf"'{RAW_BUFFER_REASON}' -> nothing \(stale opt-out\?\)"


@pytest.mark.parametrize(
    "mode, alias_check, expected, opt_out",
    [
        pytest.param("unbound", "strict", ("X", "mma", "meta"), None, id="unbound"),
        pytest.param("unbound", "off", (), None, id="unbound_off"),
        pytest.param("overlap", "strict", ("Y", "mma", "meta"), None, id="overlap"),
        pytest.param("partial", "strict", ("X", "softmax", "side"), None, id="partial"),
        pytest.param("bound", "strict", (), None, id="bound"),
        pytest.param("opted_out", "strict", (), WAIVED, id="opted_out"),
        # A site traced by a role it waives for and one it does not is one line, not stale.
        pytest.param("opted_out_shared", "strict", (), WAIVED, id="opted_out_shared"),
        pytest.param("opted_out_bound", "strict", (), STALE, id="opted_out_bound"),
    ],
)
def test_unbound_buffer_listing(mode, alias_check, expected, opt_out):
    op = UnboundBufferReader(mode, alias_check)
    _, warned = compile_quietly(op)
    assert warned == [], warned
    assert op.checks().unbound_buffers == expected[:1], op.describe()
    text = op.describe()
    if expected:
        name, role_name, channel = expected
        assert re.search(
            rf"unbound buffer: self\.buffer\('{name}'\).* by {role_name}, not bound to {channel}:", text
        ), text
    else:
        assert "unbound buffer" not in text, text
    assert len(re.findall("unchecked raw-buffer @", text)) == int(opt_out is not None), text
    if opt_out is not None:
        assert re.search(rf"unchecked raw-buffer @ [^\n]*: {opt_out}", text), text
