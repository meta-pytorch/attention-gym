"""``commit(releases=end)`` and alias ordering on one-way (``empty=False``) rings.

Trace only: no test lowers or launches a kernel.
"""

import pytest

pytest.importorskip("cutlass.cute")

import cutlass
from cutlass import cute
from protocol_probe import compile_quietly, trace_probe
from test_warpdrive_alias_models import HAZARD, SAFE, UNVERIFIED, Model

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
            if mode == "alias":
                self.tmem_plan.alias("Y", of="X", offset=0, cols=32)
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
                    region = "Z" if self.mode in ("future", "other_fill") and refill else "X"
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
        elif cutlass.const_expr(self.mode in ("read_in_other_arm", "separate_ifs")):
            if ctx.n > 0:
                self.read(a.wait(), tmem)
                b.acquire().commit(releases=a)
            else:
                if cutlass.const_expr(self.mode == "read_in_other_arm"):
                    tmem.access("X", read=True)
            if cutlass.const_expr(self.mode == "separate_ifs"):
                if ctx.n > 0:
                    tmem.access("X", read=True)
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
                region = {"other_region": "Z", "future": "Z", "alias": "Y"}.get(self.mode, "X")
                self.read(a.wait(), tmem, region)
                b.acquire().commit(**claims.get(self.mode, {"releases": a}))
                if self.mode == "other_fill":
                    tmem.access("Z", read=True)  # not the claimed epoch
                if self.mode == "preview":
                    a.peek()
                    tmem.access("X", read=True)  # the second epoch on a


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


@pytest.mark.parametrize("case", [*SHAPES, "tmem-alias", "smem-arms-both", "smem-tuple", "smem-blind_fill"])
def test_completed_read_may_be_published(case):
    trace_probe(reuse(case, alias_check="strict"))


UNFENCED = [*(f"{case}-none" for case in SHAPES), "smem-arms-if", "smem-arms-else"]
UNMATCHED = ["tmem-arms_after_close", "tmem-other_region", "tmem-future", "tmem-blind_fill"]
UNSUPPORTED = ["smem-late_wait", "smem-raw_close", "smem-looped_read", "smem-no_signal"]
MALFORMED = ["smem-no_end", "smem-producer_end", "smem-two_way_end"]


@pytest.mark.parametrize("case", UNFENCED + UNMATCHED + UNSUPPORTED + MALFORMED)
def test_unproven_claim_is_rejected(case):
    raises_protocol("releases=", lambda: trace_probe(reuse(case)))


@pytest.mark.parametrize("mode, expected", [("read_in_other_arm", UNVERIFIED), ("preview", SAFE)])
def test_claim_leaves_other_paths_and_epochs_to_the_alias_check(mode, expected):
    op = TmemReuse(mode, alias_check="strict")
    trace_probe(op)
    assert op.checks().aliases["X", "X"] == expected


def test_claim_does_not_cover_a_future_fill():
    op = TmemReuse("other_fill")  # the claim is valid, but Z races the next fill
    compile_quietly(op)
    assert op.checks().aliases["Z", "Z"] == HAZARD


@pytest.mark.parametrize("case", ["tmem-early", "smem-early", "smem-waived"])
def test_read_after_the_publication_is_a_strict_hazard(case):
    op = reuse(case, alias_check="strict")
    raises_protocol("no channel path orders them", lambda: trace_probe(op))


@pytest.mark.parametrize("storage", ["tmem", "smem"])
def test_cluster_keeps_the_hazard_but_never_reports_a_clean_alias(storage):
    """The path that orders a refill may cross CTAs, which the diagnostic does not model."""
    line = reuse(f"{storage}-line", cluster=Cluster(1, 2), alias_check="strict")
    trace_probe(line)
    assert line.checks().aliases["X", "X"] == "unverified"
    early = reuse(f"{storage}-early", cluster=Cluster(1, 2), alias_check="strict")
    raises_protocol("no channel path orders them", lambda: trace_probe(early))
    unfenced = reuse(f"{storage}-line-none", cluster=Cluster(1, 2))
    raises_protocol("releases=", lambda: trace_probe(unfenced))


@pytest.mark.parametrize("storage", ["tmem", "smem"])
def test_stage_held_across_the_publication_is_rejected(storage):
    raises_protocol("still held", lambda: trace_probe(reuse(f"{storage}-hold")))


class RegionReuse(Model):
    """p writes X through a, then through c. q replies on b and d respectively.

    Move the first wait past the overwrite, or add a saved-pointer read around the first reply.
    A preview waits for the refill on c before reading it. Neither reply creates an implicit wait.
    """

    def __init__(self, mode: str, *, one_way=True, loop=False, claim=False, region="X"):
        self.loop, self.mode, self.claim, self.region = loop, mode, claim, region
        self.tmem_plan = TmemPlan().region("X", 32).region("Z", 32)
        if region == "Y":
            self.tmem_plan.alias("Y", of="X", offset=0, cols=32)
        self.a = Ring(1, Umma, Threads, empty=not one_way, release_fence="tmem_load")
        self.c = Ring(1, Umma, Threads, empty=not one_way or mode == "span", release_fence="tmem_load")
        self.b = Ring(1, Threads, Umma, empty=not one_way)
        self.d = Ring(1, Threads, Umma, empty=not one_way)

    @cute.jit
    def fills(self, a, b, c, d, tmem):
        with a.produce():
            tmem.access("X", write=True, by="umma")
        if cutlass.const_expr(self.mode != "late_wait"):
            b.wait().release()
        with c.produce():
            tmem.access("X", write=True, by="umma")
        if cutlass.const_expr(self.mode == "late_wait"):
            b.wait().release()
        d.wait().release()
        return a, b, c, d

    @cute.jit
    def reads(self, ctx, a, b, c, d, tmem):
        with a.consume():
            tmem.access("X", read=True)
        if cutlass.const_expr(self.mode == "after_close"):
            tmem.access(self.region, read=True)
        b.acquire().commit(releases=a if self.claim else None)
        if cutlass.const_expr(self.mode == "preview"):
            c.peek()
        elif cutlass.const_expr(self.mode == "optional"):
            if ctx.n > 0:
                c.peek()
        if cutlass.const_expr(self.mode in ("after_publish", "preview", "optional")):
            tmem.access(self.region, read=True)
        if cutlass.const_expr(self.mode == "span"):
            stage = c.span()
            tmem.access("X", read=True)  # before the wait, despite taking the stage
            for i in cutlass.range(2):
                stage.begin(i)
            stage.release()
        else:
            with c.consume():
                tmem.access("X", read=True)
        d.acquire().commit()
        return a, b, c, d

    @role(warps=0)
    @cute.jit
    def p(self, ctx, *, a: Producer, b: Consumer, c: Producer, d: Consumer, tmem: Tmem):
        if cutlass.const_expr(self.loop):
            for _ in cutlass.range(ctx.n, unroll=1):
                a, b, c, d = self.fills(a, b, c, d, tmem)
        else:
            a, b, c, d = self.fills(a, b, c, d, tmem)
        return a, b, c, d

    @role(warps=1)
    @cute.jit
    def q(self, ctx, *, a: Consumer, b: Producer, c: Consumer, d: Producer, tmem: Tmem):
        if cutlass.const_expr(self.loop):
            for _ in cutlass.range(ctx.n, unroll=1):
                a, b, c, d = self.reads(ctx, a, b, c, d, tmem)
        else:
            a, b, c, d = self.reads(ctx, a, b, c, d, tmem)
        return a, b, c, d


# Moving the wait must never pass, even with a valid claim. A one-way loop has no
# known epoch correspondence, so even the ordered control must remain unverified.
@pytest.mark.parametrize("one_way", [True, False], ids=["one_way", "two_way"])
@pytest.mark.parametrize("loop", [False, True], ids=["line", "loop"])
@pytest.mark.parametrize("mode", ["ordered", "late_wait"])
def test_region_refilled_through_another_channel_needs_the_reply(one_way, loop, mode):
    op = RegionReuse(mode, one_way=one_way, loop=loop, claim=one_way)
    compile_quietly(op)
    expected = SAFE if mode == "ordered" else HAZARD
    if loop and (one_way or mode == "late_wait"):
        expected = UNVERIFIED
    assert op.checks().aliases == {("X", "X"): expected}, op.describe()


@pytest.mark.parametrize("mode, expected", [("after_publish", HAZARD), ("preview", SAFE), ("optional", UNVERIFIED)])
def test_only_an_unconditional_preview_orders_the_saved_pointer_read(mode, expected):
    op = RegionReuse(mode, one_way=False)
    compile_quietly(op)
    assert op.checks().aliases["X", "X"] == expected, op.describe()


@pytest.mark.parametrize(
    "when, region", [("after_close", "Y"), ("after_publish", "Y"), ("after_publish", "X"), ("after_publish", "Z")]
)
def test_claim_covers_the_columns_not_the_name(when, region):
    op = RegionReuse(when, region=region, claim=True, alias_check="off")
    if region == "Z":  # disjoint
        trace_probe(op)
    else:  # X or its alias Y
        failure = "raw or later access" if when == "after_close" else "outside every handle"
        raises_protocol(f"releases=a.*{failure}", lambda: trace_probe(op))


@pytest.mark.parametrize("mode", ["loop", "optional", "separate_ifs", "span"])
def test_claim_needs_a_wait_on_the_path_to_the_later_read(mode):
    if mode == "separate_ifs":
        op = TmemReuse(mode, alias_check="off")
    else:
        op = RegionReuse(
            "after_publish" if mode == "loop" else mode, loop=mode == "loop", claim=True, alias_check="off"
        )
    raises_protocol("releases=a.*later access to X.*outside every handle", lambda: trace_probe(op))


def test_shared_buffer_diagnostic_keeps_the_one_way_hazard():
    op = reuse("smem-shared", alias_check="warn")
    with pytest.warns(UserWarning, match="alias diagnostic flagged"):
        trace_probe(op)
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
    trace_probe(LastOnly(1, alias_check="off"))
    raises_protocol("releases=a.*tmem_load", lambda: trace_probe(LastOnly(2, alias_check="off")))


class FirstOnly(LastOnly):
    """The span can hand X back after the first publication, not after a later one."""

    def __init__(self, trips):
        super().__init__(trips)
        self.a.release_fence = ("tmem_load",)

    @role(warps=1)
    @cute.jit
    def q(self, ctx, *, a: Consumer, b: Producer, outer: Consumer, tmem: Tmem):
        span = outer.span()
        for i in cutlass.range(self.trips):
            with a.consume():
                tmem.access("X", read=True)
            b.acquire().commit(releases=a)
            span.begin(i)
        span.release()
        tmem.access("X", read=True)
        return a, b, outer


def test_first_trip_wait_cannot_cover_later_publications():
    trace_probe(FirstOnly(1, alias_check="off"))
    raises_protocol("releases=a.*outside every handle", lambda: trace_probe(FirstOnly(2, alias_check="off")))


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
    trace_probe(op)
    assert op.checks().aliases["X", "X"] == "unverified"


@pytest.mark.parametrize("overlap", [True, False])
def test_preview_and_reordered_commits_use_the_stage_taken(overlap):
    op = TwoStages(overlap=overlap, alias_check="strict")
    trace_probe(op)
    assert op.checks().aliases["X", "X"] == ("unverified" if overlap else "no hazard found")
