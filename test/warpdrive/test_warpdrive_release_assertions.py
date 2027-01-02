"""``commit(releases=end)`` and alias ordering on one-way (``empty=False``) rings.

Compile-only: no test launches a kernel.
"""

import pytest

pytest.importorskip("cutlass.cute")

import cutlass
from cutlass import cute
from protocol_probe import compile_probe
from test_warpdrive_alias_models import Model

from attn_gym.testing.warpdrive import raises_protocol
from attn_gym.warpdrive import (
    Cluster,
    Consumer,
    Producer,
    Ring,
    SmemPlan,
    Threads,
    Tmem,
    TmemPlan,
    Umma,
    fence_async_shared,
    role,
    unchecked,
)


class Reuse(Model):
    """``p`` fills X on ``a``, waits for ``b`` and refills X; ``q`` reads X and publishes ``b``.

    ``a`` is one-way, so only that publication keeps the refill behind the read. ``mode`` selects how
    ``q`` reads and publishes. ``fence`` selects what completes the read: ``"channel"`` is ``a``'s release
    fence and ``"none"`` is nothing; ``"if"``, ``"else"`` and ``"both"`` call ``fence_async_shared()`` in those
    arms of ``"arms"``. Subclasses choose where X lives and bind the roles.
    """

    smem: bool

    def __init__(self, mode: str, fence: str = "channel"):
        self.mode, self.fence = mode, fence
        x = None
        if self.smem:
            self.smem_plan = SmemPlan()
            x = self.smem_plan.buffer("X", cutlass.Int32)
        else:
            self.tmem_plan = TmemPlan().region("X", 32).region("Z", 32)
        writer = Threads if self.smem else Umma
        release_fence = ("smem_async" if self.smem else "tmem_load") if fence == "channel" else ()
        self.a = Ring(1, writer, Threads, buffer=x, empty=mode == "two_way_end", release_fence=release_fence)
        self.b = Ring(1, Threads, writer, empty=False, buffer=x if mode == "shared" else None)

    def layouts(self):
        return {"X": cute.make_layout((16, 1))} if self.smem else {}

    def access(self, stage, tmem, region: str = "X", **how):
        """Annotate an access to ``region``: of ``stage`` in SMEM, else in TMEM."""
        if self.smem:
            stage.access(region, **how)
        else:
            tmem.access(region, **how)

    def read(self, stage, tmem, region: str = "X", fenced: bool = False):
        """Read ``stage``, just waited for, and close it, after a hand fence if ``fenced``."""
        self.access(stage, tmem, region, read=True)
        if fenced:
            fence_async_shared()
        stage.release()

    @cute.jit
    def fill(self, a, b, tmem):
        for refill in cutlass.range_constexpr(2):
            if cutlass.const_expr(refill == 1):
                with b.consume():
                    pass
            with a.produce() as stage:
                if cutlass.const_expr(self.mode != "blind_fill"):
                    region = "Z" if self.mode == "future" and refill else "X"
                    self.access(stage, tmem, region, write=True, by="threads" if self.smem else "umma")
        return a, b

    @cute.jit
    def drain(self, ctx, a, b, tmem):
        if cutlass.const_expr(self.mode in ("arms", "arms_after_close")):
            if ctx.n > 0:
                self.read(a.wait(), tmem, fenced=self.fence in ("if", "both"))
                if cutlass.const_expr(self.mode == "arms_after_close"):
                    tmem.access("X", read=True)
            else:
                self.read(a.wait(), tmem, fenced=self.fence in ("else", "both"))
            b.acquire().commit(releases=a)
        elif cutlass.const_expr(self.mode == "optional_read"):
            if ctx.n > 0:
                self.read(a.wait(), tmem)
            b.acquire().commit(releases=a)
        elif cutlass.const_expr(self.mode == "looped_read"):
            for _ in cutlass.range(ctx.n, unroll=1):
                self.read(a.wait(), tmem)
            b.acquire().commit(releases=a)
        else:
            self.straight_line(a, b, tmem)
        if cutlass.const_expr(self.mode != "hold"):
            self.read(a.wait(), tmem)  # what p refilled
        return a, b

    def straight_line(self, a, b, tmem):
        """``q``'s first read and its publication in the modes without a runtime region."""
        claims = {
            "no_signal": {"signal": False, "releases": a},
            "no_end": {"releases": ()},
            "producer_end": {"releases": b},
            "tuple": {"releases": (a,)},
        }
        match self.mode:
            case "early" | "hold" | "waived" | "shared":
                held = a.wait()
                b.acquire().commit()  # p may refill X from here on
                if self.mode == "hold":
                    self.read(a.wait(), tmem)
                if self.mode == "waived":
                    with unchecked("fence", reason="test: waive fence only, not alias ordering"):
                        self.access(held, tmem, read=True)
                else:
                    self.access(held, tmem, read=True)
                held.release()
            case "late_wait":
                b.acquire().commit(releases=a)
            case "raw_close":
                a.consume_unread()
                b.acquire().commit(releases=a)
            case _:
                self.read(a.wait(), tmem, "Z" if self.mode in ("other_region", "future") else "X")
                if self.mode == "after_close":
                    tmem.access("X", read=True)
                b.acquire().commit(**claims.get(self.mode, {"releases": a}))


class TmemReuse(Reuse):
    smem = False

    @role(warps=0)
    @cute.jit
    def p(self, ctx, *, a: Producer, b: Consumer, tmem: Tmem):
        return self.fill(a, b, tmem)

    @role(warps=1)
    @cute.jit
    def q(self, ctx, *, a: Consumer, b: Producer, tmem: Tmem):
        return self.drain(ctx, a, b, tmem)


class SmemReuse(Reuse):
    smem = True

    @role(warps=0)
    @cute.jit
    def p(self, ctx, *, a: Producer, b: Consumer):
        return self.fill(a, b, None)

    @role(warps=1)
    @cute.jit
    def q(self, ctx, *, a: Consumer, b: Producer):
        return self.drain(ctx, a, b, None)


def reuse(case: str, **settings) -> Reuse:
    """The model for a case such as ``"smem-arms-else"``: storage, mode and optionally fence."""
    storage, *args = case.split("-")
    return {"tmem": TmemReuse, "smem": SmemReuse}[storage](*args, **settings)


SHAPES = [f"{storage}-{shape}" for storage in ("tmem", "smem") for shape in ("line", "arms", "optional_read")]


@pytest.mark.parametrize("case", [*SHAPES, "smem-arms-both", "smem-tuple", "smem-blind_fill"])
def test_completed_read_may_be_published(case):
    compile_probe(reuse(case, alias_check="strict"))


UNFENCED = [*(f"{case}-none" for case in SHAPES), "smem-arms-if", "smem-arms-else"]
UNMATCHED = ["tmem-after_close", "tmem-arms_after_close", "tmem-other_region", "tmem-future", "tmem-blind_fill"]
UNSUPPORTED = ["smem-late_wait", "smem-raw_close", "smem-looped_read", "smem-no_signal"]
MALFORMED = ["smem-no_end", "smem-producer_end", "smem-two_way_end"]


@pytest.mark.parametrize("case", UNFENCED + UNMATCHED + UNSUPPORTED + MALFORMED)
def test_unproven_claim_is_rejected(case):
    raises_protocol("releases=", lambda: compile_probe(reuse(case)))


@pytest.mark.parametrize("case", ["tmem-early", "smem-early", "smem-waived"])
def test_read_after_the_publication_is_a_strict_hazard(case):
    op = reuse(case, alias_check="strict")
    raises_protocol("no channel path orders them", lambda: compile_probe(op))


@pytest.mark.parametrize("storage", ["tmem", "smem"])
def test_cluster_keeps_the_hazard_but_never_reports_a_clean_alias(storage):
    """The path that orders a refill may cross CTAs, which the diagnostic does not model."""
    line = reuse(f"{storage}-line", cluster=Cluster(1, 2), alias_check="strict")
    compile_probe(line)
    assert line.checks().aliases["X", "X"] == "unverified"
    early = reuse(f"{storage}-early", cluster=Cluster(1, 2), alias_check="strict")
    raises_protocol("no channel path orders them", lambda: compile_probe(early))
    unfenced = reuse(f"{storage}-line-none", cluster=Cluster(1, 2))
    raises_protocol("releases=", lambda: compile_probe(unfenced))


@pytest.mark.parametrize("storage", ["tmem", "smem"])
def test_stage_held_across_the_publication_is_rejected(storage):
    raises_protocol("still held", lambda: compile_probe(reuse(f"{storage}-hold")))


def test_shared_buffer_diagnostic_keeps_the_one_way_hazard():
    op = reuse("smem-shared", alias_check="warn")
    with pytest.warns(UserWarning, match="alias diagnostic flagged"):
        compile_probe(op)
    assert op.checks().aliases["X", "X"] == "potential hazard"


class LastOnly(TmemReuse):
    def __init__(self, trips):
        self.trips = trips
        super().__init__("line", "none")
        self.outer = Ring(1, Umma, Threads, release_fence="tmem_load")

    @role(warps=0)
    @cute.jit
    def p(self, ctx, *, a: Producer, b: Consumer, outer: Producer, tmem: Tmem):
        outer.acquire().commit()
        for _ in cutlass.range(self.trips):
            with a.produce():
                tmem.access("X", write=True, by="umma")
            with b.consume():
                pass
        return a, b, outer

    @role(warps=1)
    @cute.jit
    def q(self, ctx, *, a: Consumer, b: Producer, outer: Consumer, tmem: Tmem):
        span = outer.span()
        for i in cutlass.range(self.trips):
            span.begin(i)
            with a.consume():
                tmem.access("X", read=True)
            span.release(i)
            b.acquire().commit(releases=a)
        return a, b, outer


def test_last_trip_drain_cannot_publish_earlier_reads():
    compile_probe(LastOnly(1, alias_check="off"))
    raises_protocol("releases=a.*tmem_load", lambda: compile_probe(LastOnly(2, alias_check="off")))


class TwoStages(Model):
    def __init__(self, *, overlap=False, raw=False):
        self.raw = raw
        self.overlap = overlap
        self.smem_plan = SmemPlan()
        self.a = Ring(2, Threads, Threads, buffer=self.smem_plan.buffer("X", cutlass.Int32), empty=False)

    def layouts(self):
        return {"X": cute.make_layout((32, 2), stride=(1, 0 if self.overlap else 32))}

    @role(warps=0)
    @cute.jit
    def p(self, ctx, *, a: Producer):
        first = a.acquire()
        with a.produce() as second:
            second.access(write=True)
        if cutlass.const_expr(not self.raw):
            first.access(write=True)
        first.commit()
        return a

    @role(warps=1)
    @cute.jit
    def q(self, ctx, *, a: Consumer):
        if cutlass.const_expr(self.raw):
            a.state.advance()
        else:
            a.peek().access()
            a.consume_unread()
        with a.consume() as second:
            second.access(read=True)
        return a


def test_raw_state_invalidates_the_stage_ordinal():
    op = TwoStages(raw=True, alias_check="strict")
    compile_probe(op)
    assert op.checks().aliases["X", "X"] == "unverified"


@pytest.mark.parametrize("overlap", [True, False])
def test_preview_and_reordered_commits_use_the_stage_taken(overlap):
    op = TwoStages(overlap=overlap, alias_check="strict")
    compile_probe(op)
    assert op.checks().aliases["X", "X"] == ("unverified" if overlap else "no hazard found")
