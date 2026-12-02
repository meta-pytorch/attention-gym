"""Test round-robin turns across distinct named roles (``RoundRobin("regmma", "load")``).

The named roles take a side's epochs in the order given, one role per epoch; every other role
on that side joins every epoch. Each epoch's barrier counts one rotating role plus all joiners.
Roles are bound in definition order, which these kernels make differ from the given order.
``Sharing.ROUND_ROBIN`` (instances of one role) keeps its own tests in
``test_warpdrive_sharing.py`` and ``test_warpdrive_decode.py``.
"""

import warnings
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("cutlass.cute")

import cutlass
from cutlass import cute
from probe_kernels import probe_kernel

from attn_gym.testing.warpdrive import alias_section, status
from attn_gym.testing.warpdrive import raises_protocol as _raises_protocol
from attn_gym.warpdrive import (
    Consumer,
    CtaPair,
    OneShot,
    Producer,
    Ring,
    RoundRobin,
    Sharing,
    Slots,
    SmemPlan,
    Threads,
    Umma,
    Warps,
    WarpSpecialized,
    WorkCursor,
    WorkStream,
    fence_async_shared,
    plan_from_warpdrive,
    role,
)
from attn_gym.warpdrive.cache import compile_tvm_ffi, jit_cache, make_fake_compact_tensor

ORDERS = {"given": ("regmma", "load"), "swapped": ("load", "regmma")}

# Declarations


@pytest.mark.parametrize(
    "roles", [(), ("load",), ("load", "load"), ("load", ""), ("load", 1)], ids=repr
)
def test_round_robin_needs_two_distinct_role_names(roles):
    with pytest.raises(ValueError, match="RoundRobin"):
        RoundRobin(*roles)


def test_round_robin_keeps_the_given_order():
    assert RoundRobin("regmma", "load").roles == ("regmma", "load")
    assert RoundRobin("regmma", "load") != RoundRobin("load", "regmma")


@pytest.mark.parametrize(
    "make",
    [
        lambda rr: Slots(2, consumer_sharing=rr),
        lambda rr: Ring(2, sync="named", producer_sharing=rr),
        lambda rr: Ring(2, external="consumer", override={"empty_counts": 1}, producer_sharing=rr),
    ],
    ids=["slots", "named", "external"],
)
def test_round_robin_needs_a_managed_mbarrier_ring(make):
    with pytest.raises(ValueError):
        make(RoundRobin("a", "b"))


# Topology: counts and per-role epoch walks, checked at collection (describe()).


def _stub(warps, end):
    """A role on ``warps`` that binds ``ch``'s ``end`` (Producer or Consumer) and does nothing."""
    if end is Producer:

        def body(self, ctx, *, ch: Producer):
            return ch
    else:

        def body(self, ctx, *, ch: Consumer):
            return ch

    return role(warps=warps)(cute.jit(body))


_one_warp_producer = _stub(0, Producer)
_load, _regmma, _tap = _stub(1, Consumer), _stub(2, Consumer), _stub(range(3, 5), Consumer)
_load_p, _regmma_p, _tap_p = _stub(0, Producer), _stub(1, Producer), _stub(range(2, 4), Producer)
_one_warp_consumer = _stub(4, Consumer)


CONSUMER_ROLES = {"prod": _one_warp_producer, "load": _load, "regmma": _regmma, "tap": _tap}
PRODUCER_ROLES = {"load": _load_p, "regmma": _regmma_p, "tap": _tap_p, "cons": _one_warp_consumer}


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("side", ["consumer", "producer"])
def test_counts_and_walks_follow_the_given_order(side, order):
    """Warps signal once per warp: the rotating side counts one 1-warp member plus the 2-warp
    joiner (3), the other side its one warp (1). Members start at their position in the
    given order, whatever the binding order; the joiner takes every epoch."""
    rr = RoundRobin(*ORDERS[order])
    roles = CONSUMER_ROLES if side == "consumer" else PRODUCER_ROLES
    op = probe_kernel({"ch": lambda: Ring(2, Warps, Warps, **{f"{side}_sharing": rr})}, roles)
    op.describe()
    ch = op.ch
    rotating = {0: [3, 3]}
    assert (ch.scope.full_counts, ch.scope.empty_counts) == (
        ({0: [1, 1]}, rotating) if side == "consumer" else (rotating, {0: [1, 1]})
    )
    assert ch.turns(side) == 2
    walks = {ri.role: ch.epoch_walk(side, ri) for ri, _ in ch.bound(side)}
    first = ORDERS[order]
    assert walks == {first[0]: (0, 2), first[1]: (1, 2), "tap": (0, 1)}


_third = _stub(3, Consumer)


@pytest.mark.parametrize(
    "stages, members, ok",
    [(2, ("regmma", "load"), True), (4, ("regmma", "load"), True), (3, ("regmma", "load"), False)]
    + [(3, ("regmma", "load", "third"), True), (2, ("regmma", "load", "third"), False)],
    ids=["2of2", "4of2", "3of2", "3of3", "2of3"],
)
def test_member_count_must_divide_the_stages(stages, members, ok):
    roles = {"prod": _one_warp_producer, "load": _load, "regmma": _regmma, "third": _third}
    rr = RoundRobin(*members)
    op = probe_kernel({"ch": lambda: Ring(stages, consumer_sharing=rr)}, roles)
    if ok:
        op.describe()
        joiners = sum(name not in members for name in roles if name != "prod")
        assert op.ch.scope.empty_counts == {0: [32 * (1 + joiners)] * stages}
    else:
        _raises_protocol(rf"{len(members)}.*{stages}", op.describe)


_two_instances = _stub([range(2, 3), range(3, 4)], Consumer)
_wide_regmma = _stub(range(2, 4), Consumer)


@pytest.mark.parametrize(
    "roles, members, error",
    [
        # A named member must take an end on this side.
        ({"prod": _one_warp_producer, "load": _load}, ("regmma", "load"), "'regmma'"),
        ({"prod": _one_warp_producer, "load": _load, "regmma": _regmma}, ("prod", "load"), "prod"),
        # Each member is one instance, so its turn is unambiguous.
        (
            {"prod": _one_warp_producer, "load": _load, "two": _two_instances},
            ("two", "load"),
            "two",
        ),
        # Each epoch counts one member: their widths must match.
        (
            {"prod": _one_warp_producer, "load": _load, "regmma": _wide_regmma},
            ("regmma", "load"),
            "width",
        ),
    ],
    ids=["unbound", "other_side", "two_instances", "width"],
)
def test_invalid_members_raise(roles, members, error):
    rr = RoundRobin(*members)
    op = probe_kernel({"ch": lambda: Ring(2, consumer_sharing=rr)}, roles)
    _raises_protocol(error, op.describe)


def test_round_robin_roles_stay_in_one_cta():
    @role(warps=2, cta="leader")
    @cute.jit
    def regmma(self, ctx, *, ch: Consumer):
        return ch

    roles = {"prod": _one_warp_producer, "load": _load, "regmma": regmma}
    op = probe_kernel(
        {"ch": lambda: Ring(2, consumer_sharing=RoundRobin("regmma", "load"))},
        roles,
        cluster=CtaPair(),
    )
    _raises_protocol("CTA", op.describe)


def test_instance_round_robin_still_rejects_distinct_roles():
    op = probe_kernel(
        {"ch": lambda: Ring(2, consumer_sharing=Sharing.ROUND_ROBIN)},
        {"prod": _one_warp_producer, "load": _load, "regmma": _regmma},
    )
    _raises_protocol("must be instances of one role", op.describe)


# Static epoch ownership (compiled, not launched)


class OwnershipProbe(WarpSpecialized):
    """Per work item, each role acquires or waits ``trips[role]`` epochs of ``ch`` in a static
    loop (``dynamic``: that role's in a runtime one). The rotating side is ``regmma`` then
    ``load``, joined by ``tap``; the other side is ``end``."""

    def __init__(self, trips, dynamic=None):
        self.trips, self.dynamic = trips, dynamic
        rr = RoundRobin("regmma", "load")
        self.ch = Ring(2, Threads, Threads, **{f"{self.side}_sharing": rr})
        self.work = WorkStream(schedule=OneShot())

    @cute.jit
    def take(self, ch, work, who: str, produce: bool):
        count = self.trips[who]
        while work.valid:
            if cutlass.const_expr(who == self.dynamic):
                for _ in cutlass.range(count, unroll=1):
                    ch = self.step(ch, produce)
            else:
                for _ in cutlass.range_constexpr(count):
                    ch = self.step(ch, produce)
            work.advance()
        return ch, work

    @cute.jit
    def step(self, ch, produce: bool):
        if cutlass.const_expr(produce):
            with ch.produce():
                pass
        else:
            ch.wait().release()
        return ch

    @cute.kernel
    def kernel(self, bound):
        self.begin_roles(work=bound)
        self.run_roles(SimpleNamespace())

    @cute.jit
    def __call__(self, unused: cute.Tensor, n: cutlass.Int32, stream):
        bound = self.work.bind((n, 1, 1), max_ctas=cutlass.Int32(1))
        self.kernel.set_name_prefix("warpdrive_named_rr_ownership")
        self.kernel(bound).launch(**self.launch_config(bound), stream=stream)


class RotatingConsumers(OwnershipProbe):
    side = "consumer"

    @role(warps=0)
    @cute.jit
    def end(self, ctx, *, ch: Producer, work: WorkCursor):
        return self.take(ch, work, "end", True)

    @role(warps=1)
    @cute.jit
    def load(self, ctx, *, ch: Consumer, work: WorkCursor):
        return self.take(ch, work, "load", False)

    @role(warps=2)
    @cute.jit
    def regmma(self, ctx, *, ch: Consumer, work: WorkCursor):
        return self.take(ch, work, "regmma", False)

    @role(warps=3)
    @cute.jit
    def tap(self, ctx, *, ch: Consumer, work: WorkCursor):
        return self.take(ch, work, "tap", False)


class RotatingProducers(OwnershipProbe):
    side = "producer"

    @role(warps=0)
    @cute.jit
    def end(self, ctx, *, ch: Consumer, work: WorkCursor):
        return self.take(ch, work, "end", False)

    @role(warps=1)
    @cute.jit
    def load(self, ctx, *, ch: Producer, work: WorkCursor):
        return self.take(ch, work, "load", True)

    @role(warps=2)
    @cute.jit
    def regmma(self, ctx, *, ch: Producer, work: WorkCursor):
        return self.take(ch, work, "regmma", True)

    @role(warps=3)
    @cute.jit
    def tap(self, ctx, *, ch: Producer, work: WorkCursor):
        return self.take(ch, work, "tap", True)


@jit_cache
def compile_ownership(op):
    unused = make_fake_compact_tensor(cutlass.Int32, (1,), assumed_align=4)
    return compile_tvm_ffi(op, unused, cutlass.Int32(1), name="warpdrive_named_rr_ownership")


def _epochs_line(op) -> str:
    compile_ownership(op)
    return next(line.strip() for line in op.describe().splitlines() if "epochs  " in line)


@pytest.mark.parametrize(
    "probe, trips",
    [
        # regmma takes epochs 0, 2; load 1, 3; the joiner and the other side all four.
        (RotatingConsumers, {"end": 4, "regmma": 2, "load": 2, "tap": 4}),
        # An odd count: the first member in the given order takes the extra epoch.
        (RotatingConsumers, {"end": 3, "regmma": 2, "load": 1, "tap": 3}),
        (RotatingProducers, {"end": 4, "regmma": 2, "load": 2, "tap": 4}),
        (RotatingProducers, {"end": 3, "regmma": 2, "load": 1, "tap": 3}),
    ],
    ids=["consumers", "consumers_odd", "producers", "producers_odd"],
)
def test_static_mixed_ownership_is_verified(probe, trips):
    assert _epochs_line(probe(trips)).startswith("epochs    verified"), probe(trips).describe()


@pytest.mark.parametrize(
    "probe, trips",
    [
        # The joiner misses an epoch (or every epoch) the producer fills.
        (RotatingConsumers, {"end": 4, "regmma": 2, "load": 2, "tap": 3}),
        (RotatingConsumers, {"end": 4, "regmma": 2, "load": 2, "tap": 0}),
        # The second member's turn (epoch 3) goes unwaited.
        (RotatingConsumers, {"end": 4, "regmma": 2, "load": 1, "tap": 4}),
        # Swapping the trips of an odd count gives load the epoch regmma owns in the given order.
        (RotatingConsumers, {"end": 3, "regmma": 1, "load": 2, "tap": 3}),
        # A joined producer must fill every epoch the rotating producers fill.
        (RotatingProducers, {"end": 4, "regmma": 2, "load": 2, "tap": 3}),
        (RotatingProducers, {"end": 3, "regmma": 1, "load": 2, "tap": 3}),
    ],
    ids=["joiner_short", "joiner_absent", "member_short", "order", "producer_joiner", "p_order"],
)
def test_static_mixed_ownership_errors(probe, trips):
    _raises_protocol("channel ch", lambda: compile_ownership(probe(trips)))


@pytest.mark.parametrize("dynamic", ["load", "tap"])
def test_dynamic_mixed_ownership_is_unverified(dynamic):
    op = RotatingConsumers({"end": 4, "regmma": 2, "load": 2, "tap": 4}, dynamic=dynamic)
    assert _epochs_line(op).startswith("epochs    unverified")


# A CUDA round trip: src -> a (rotating consumers, joined by tap) -> b (rotating producers,
# joined by tap) -> sink.

MEMBER_IDS = {"regmma": 0, "load": 1}


class NamedRoundTrip(WarpSpecialized):
    """Epoch e carries ``e * 32 + lane``. The member whose turn it is (``order[e % 2]``)
    records its id in ``who[e]`` and its value in column 0, then writes row 0 of ``b``'s
    stage; ``tap`` sees every epoch of ``a`` (column 1) and writes row 1 of every ``b``
    stage. ``sink`` stores both rows (columns 2 and 3). Members drain ``b`` with
    ``tail()``, also when a one-epoch launch gives the second member no turn."""

    def __init__(self, order: tuple[str, str], stages: int):
        self.order, self.stages = order, stages
        rr = RoundRobin(*order)
        self.a = Ring(stages, consumer_sharing=rr, payload=(cutlass.Int32, (32,)))
        self.b = Ring(stages, producer_sharing=rr, payload=(cutlass.Int32, (2, 32)))

    @role(warps=0)
    @cute.jit
    def src(self, ctx, *, a: Producer):
        lane = cute.arch.lane_idx()
        for e in cutlass.range(ctx.n, unroll=1):
            with a.produce() as h:
                h.data[lane] = e * 32 + lane
        return a

    @cute.jit
    def member(self, ctx, a, b, name: str):
        lane = cute.arch.lane_idx()
        for e in cutlass.range(self.order.index(name), ctx.n, 2, unroll=1):
            value = cutlass.Int32(0)
            with a.consume() as h:
                value = h.data[lane]
            ctx.out[e * 32 + lane, 0] = value
            if lane == 0:
                ctx.who[e] = MEMBER_IDS[name]
            with b.produce() as h:
                h.data[0, lane] = value
        b.tail()
        return a, b

    # Bound in definition order (load first), unlike the given order of the "given" case.
    @role(warps=1)
    @cute.jit
    def load(self, ctx, *, a: Consumer, b: Producer):
        return self.member(ctx, a, b, "load")

    @role(warps=2)
    @cute.jit
    def regmma(self, ctx, *, a: Consumer, b: Producer):
        return self.member(ctx, a, b, "regmma")

    @role(warps=3)
    @cute.jit
    def tap(self, ctx, *, a: Consumer, b: Producer):
        lane = cute.arch.lane_idx()
        for e in cutlass.range(ctx.n, unroll=1):
            value = cutlass.Int32(0)
            with a.consume() as h:
                value = h.data[lane]
            ctx.out[e * 32 + lane, 1] = value
            with b.produce() as h:
                h.data[1, lane] = value
        return a, b

    @role(warps=4)
    @cute.jit
    def sink(self, ctx, *, b: Consumer):
        lane = cute.arch.lane_idx()
        for e in cutlass.range(ctx.n, unroll=1):
            with b.consume() as h:
                ctx.out[e * 32 + lane, 2] = h.data[0, lane]
                ctx.out[e * 32 + lane, 3] = h.data[1, lane]
        return b

    @cute.kernel
    def kernel(self, out, who, n: cutlass.Int32):
        self.begin_roles()
        self.run_roles(SimpleNamespace(out=out, who=who, n=n))

    @cute.jit
    def __call__(self, out: cute.Tensor, who: cute.Tensor, n: cutlass.Int32, stream):
        self.kernel.set_name_prefix("warpdrive_named_round_trip")
        self.kernel(out, who, n).launch(
            grid=(1, 1, 1), block=(self.num_threads, 1, 1), stream=stream
        )


def test_profiler_records_epoch_walks_without_scheduling_them_as_work_items():
    plan = plan_from_warpdrive(NamedRoundTrip(("regmma", "load"), 2))
    assert set(plan.resources["a"].epoch_walks) == {
        ("producer", "src", 0, 1),
        ("consumer", "regmma", 0, 2),
        ("consumer", "load", 1, 2),
        ("consumer", "tap", 0, 1),
    }
    assert {(d.source, d.target) for d in plan.dependencies if d.kind == "data"} == {
        ("src", "tap"),
        ("tap", "sink"),
    }
    with pytest.raises(ValueError, match="round-robin epoch ownership"):
        plan.schedule(4)


@jit_cache
def compile_round_trip(op):
    out = make_fake_compact_tensor(cutlass.Int32, (cute.sym_int(), 4), assumed_align=4)
    who = make_fake_compact_tensor(cutlass.Int32, (cute.sym_int(),), assumed_align=4)
    return compile_tvm_ffi(op, out, who, cutlass.Int32(1), name="warpdrive_named_round_trip")


@pytest.mark.parametrize("stages", [2, 4])
@pytest.mark.parametrize("order", ORDERS)
def test_named_round_trip_delivers_every_epoch(requires_blackwell, order, stages):
    """One epoch (the second member never takes a turn), one lap, and odd counts that wrap the
    ring, from one compiled kernel."""
    op = NamedRoundTrip(ORDERS[order], stages)
    fn = compile_round_trip(op)
    assert op.a.scope.empty_counts == {0: [64] * stages}  # one member + tap
    assert op.b.scope.full_counts == {0: [64] * stages}
    for n in (1, 2, 5, 13):
        out = torch.full((n * 32, 4), -1, device="cuda", dtype=torch.int32)
        who = torch.full((n,), -1, device="cuda", dtype=torch.int32)
        fn(out, who, n)
        expected = torch.arange(n * 32, device="cuda", dtype=torch.int32)
        for column in range(4):
            torch.testing.assert_close(out[:, column], expected, msg=f"n={n} column {column}")
        turns = [MEMBER_IDS[ORDERS[order][e % 2]] for e in range(n)]
        assert who.tolist() == turns, f"n={n}"


# SMEM stage footprints: a rotating end touches only its own stages (stride 2 of 2 stages).


class AccessModel(WarpSpecialized):
    """Roles loop ``n`` times on ring ``a`` over SMEM buffer X (and Y, overlapping X); these
    are access orderings, compiled but not launched."""

    liveness_check = "off"

    def layouts(self):
        return {"X": cute.make_layout((32, 2)), "Y": cute.make_layout((32, 2))}

    @cute.kernel
    def kernel(self, n: cutlass.Int32):
        self.begin_roles(layouts=self.layouts())
        self.run_roles(SimpleNamespace(n=n))

    @cute.jit
    def __call__(self, unused: cute.Tensor, n: cutlass.Int32, stream):
        self.kernel.set_name_prefix("warpdrive_named_rr_access")
        self.kernel(n).launch(grid=(1, 1, 1), block=(self.num_threads, 1, 1), stream=stream)


@jit_cache
def compile_access(op):
    unused = make_fake_compact_tensor(cutlass.Int32, (1,), assumed_align=4)
    return compile_tvm_ffi(op, unused, cutlass.Int32(1), name="warpdrive_named_rr_access")


class RotatingWriters(AccessModel):
    """Rotating consumers ``regmma`` (writes X) and ``load`` (writes Y) hold different
    stages, so they never overlap. A joiner ``tap`` holds every stage; ``tap_writes`` makes
    it write X there, unordered against ``load``'s Y in the same stage."""

    def __init__(self, tap_writes: bool, layout: str):
        self.tap_writes = tap_writes
        self.layout = layout
        self.smem_plan = SmemPlan()
        x = self.smem_plan.buffer(
            "X", cutlass.Boolean if layout == "boolean" else cutlass.Uint8, align=128
        )
        y = self.smem_plan.buffer("Y", cutlass.Uint8, overlaps=x)
        rr = RoundRobin("regmma", "load")
        self.a = Ring(2, Threads, Threads, consumer_sharing=rr, buffer={"X": x, "Y": y})

    def layouts(self):
        outer = cute.make_layout((32, 2))
        if self.layout == "swizzled":
            # Y(16, 1) hits byte 16, also written through X(16, 0).
            y = cute.make_composed_layout(cute.make_swizzle(1, 4, -1), 0, outer)
        elif self.layout == "boolean":
            # X has 32 bytes per Boolean stage, not four. Y's odd stage hits X's even stage.
            y = cute.make_layout((4, 2))
        else:
            y = outer
        return {"X": outer, "Y": y}

    @role(warps=0)
    @cute.jit
    def prod(self, ctx, *, a: Producer):
        for _ in cutlass.range(ctx.n, unroll=1):
            with a.produce():
                pass
        return a

    @cute.jit
    def write(self, ctx, a, name: str, enabled: bool):
        for _ in cutlass.range(ctx.n, unroll=1):
            with a.consume() as h:
                if cutlass.const_expr(enabled):
                    h.access(name, write=True)
        return a

    @role(warps=1)
    @cute.jit
    def regmma(self, ctx, *, a: Consumer):
        return self.write(ctx, a, "X", True)

    @role(warps=2)
    @cute.jit
    def load(self, ctx, *, a: Consumer):
        return self.write(ctx, a, "Y", True)

    @role(warps=3)
    @cute.jit
    def tap(self, ctx, *, a: Consumer):
        return self.write(ctx, a, "X", self.tap_writes)


@pytest.mark.parametrize(
    "tap_writes, layout, expected",
    [
        (False, "plain", "no hazard found"),
        (True, "plain", "potential hazard"),
        (False, "swizzled", "unverified"),
        (False, "boolean", "potential hazard"),
    ],
)
def test_rotating_stage_footprints(tap_writes, layout, expected):
    op = RotatingWriters(tap_writes, layout)
    if expected == "no hazard found":
        op = op.with_settings(alias_check="strict")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        compile_access(op)
    assert status(op, "Y ~ X") == expected, alias_section(op)


class RotatingFence(AccessModel):
    """Rotating thread writers ``w0``/``w1`` fill stage 0/1 of X without a commit fence;
    rotating readers take stage 0 by MMA (``mma``, async proxy) and stage 1 by threads
    (``cuda``). Only ``w0``'s write, to the MMA's stage, needs a proxy fence; ``w0_fenced``
    adds it by hand."""

    def __init__(self, w0_fenced: bool):
        self.w0_fenced = w0_fenced
        self.smem_plan = SmemPlan()
        x = self.smem_plan.buffer("X", cutlass.Int32, align=128)
        self.a = Ring(
            2,
            Threads,
            {"mma": Umma, "cuda": Warps},
            producer_sharing=RoundRobin("w0", "w1"),
            consumer_sharing=RoundRobin("mma", "cuda"),
            buffer=x,
            commit_fence=(),
        )

    def layouts(self):
        return {"X": cute.make_layout((32, 2))}

    @cute.jit
    def fill(self, ctx, a, name: str):
        for _ in cutlass.range(ctx.n, unroll=1):
            with a.produce() as h:
                h.access("X", write=True)
                if cutlass.const_expr(name == "w0" and self.w0_fenced):
                    fence_async_shared()
        return a

    @role(warps=0)
    @cute.jit
    def w0(self, ctx, *, a: Producer):
        return self.fill(ctx, a, "w0")

    @role(warps=1)
    @cute.jit
    def w1(self, ctx, *, a: Producer):
        return self.fill(ctx, a, "w1")

    @role(warps=2)
    @cute.jit
    def mma(self, ctx, *, a: Consumer):
        for _ in cutlass.range(ctx.n, unroll=1):
            with a.consume() as h:
                h.access("X", read=True, by="umma")
        return a

    @role(warps=3)
    @cute.jit
    def cuda(self, ctx, *, a: Consumer):
        for _ in cutlass.range(ctx.n, unroll=1):
            with a.consume() as h:
                h.access("X", read=True)
        return a


@pytest.mark.parametrize("w0_fenced, expected", [(False, "missing fence"), (True, "covered")])
def test_proxy_fence_follows_the_reader_of_each_stage(w0_fenced, expected):
    op = RotatingFence(w0_fenced)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        compile_access(op)
    text = op.describe()
    assert op.checks().fences[("a", "commit_fence")] == expected, text
    missing = [line for line in text.splitlines() if "missing smem_async" in line]
    assert [("w0 write" in line, "w1 write" in line) for line in missing] == (
        [] if w0_fenced else [(True, False)]
    ), text
