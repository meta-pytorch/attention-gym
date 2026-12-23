"""Offline lowering and phase mutants for Rings without EMPTY mbarriers."""

import re
from types import SimpleNamespace

import pytest

pytest.importorskip("cutlass.cute")

import cutlass
from cutlass import cute
from kernel_ptx import compile_ptx
from protocol_probe import compile_probe

from attn_gym.linear._delta_rule.warpdrive.gdn_recompute import GdnRecompute, compile_gdn_recompute
from attn_gym.testing.warpdrive import raises_protocol
from attn_gym.warpdrive import (
    Consumer,
    Producer,
    ProtocolError,
    Ring,
    Threads,
    Tma,
    Tmem,
    TmemPlan,
    Umma,
    WarpSpecialized,
    compat,
    role,
)
from attn_gym.warpdrive.cache import compile_tvm_ffi, jit_cache, make_fake_compact_tensor
from attn_gym.warpdrive.named import TMEM_TEARDOWN_BARRIER_ID
from attn_gym.warpdrive.ptx_check import check_bulk_copies, check_cluster_arrivals, check_tcgen05_sync


@pytest.fixture(autouse=True)
def _offline_target(monkeypatch):
    monkeypatch.setattr(compat, "COMPILE_OPTIONS", (*compat.COMPILE_OPTIONS, cute.GPUArch("sm_100a")))


class Probe(WarpSpecialized):
    raw = None  # a channel whose barrier pointer the kernel takes
    raw_after = False  # take it after the roles, whose checks have then run

    @cute.kernel
    def kernel(self, n: cutlass.Int32):
        self.begin_roles()
        if cutlass.const_expr(self.raw is not None and not self.raw_after):
            self.barrier_ptr(self.raw)
        self.run_roles(SimpleNamespace(n=n))
        if cutlass.const_expr(self.raw is not None and self.raw_after):
            self.barrier_ptr(self.raw)

    @cute.jit
    def __call__(self, unused: cute.Tensor, n: cutlass.Int32, stream):
        self.kernel(n).launch(**self.launch_config(grid=(1, 1, 1)), stream=stream)


class TableProbe(WarpSpecialized):
    """A probe whose predicates read two kernel-argument tables."""

    @cute.kernel
    def kernel(self, p: cute.Tensor, q: cute.Tensor, n: cutlass.Int32):
        self.begin_roles()
        self.run_roles(SimpleNamespace(p=p, q=q, n=n))

    @cute.jit
    def __call__(self, p: cute.Tensor, q: cute.Tensor, n: cutlass.Int32, stream):
        self.kernel(p, q, n).launch(**self.launch_config(grid=(1, 1, 1)), stream=stream)


@jit_cache
def compile_tables(op: TableProbe):
    p, q = (make_fake_compact_tensor(cutlass.Int32, (4,), assumed_align=4) for _ in range(2))
    return compile_tvm_ffi(op, p, q, cutlass.Int32(1), name=f"warpdrive_{type(op).__name__.lower()}")


class Window(Probe):
    """Three epochs, with ``window`` requests in flight before the first reply is read."""

    def __init__(self, depth=1, window=1, released_by="reply"):
        self.window = window
        self.request = Ring(depth, Threads, released_by=released_by)
        self.reply = Ring(3, Threads, Threads)

    @role(warps=0)
    @cute.jit
    def send(self, ctx, *, request: Producer, reply: Consumer):
        for e in cutlass.range_constexpr(3):
            if cutlass.const_expr(e >= self.window):
                reply.consume_unread()
            request.acquire().commit()
        for _ in cutlass.range_constexpr(self.window):
            reply.consume_unread()
        return request, reply

    @role(warps=1)
    @cute.jit
    def receive(self, ctx, *, request: Consumer, reply: Producer):
        for _ in cutlass.range_constexpr(3):
            request.consume_unread()
            reply.acquire().commit()
        return request, reply


@pytest.mark.parametrize("depth", [1, 2])
def test_reuse_distance_is_the_ring_depth(depth):
    op = Window(depth, window=depth)
    compile_probe.__wrapped__(op)
    assert op.checks().liveness == "verified"
    raises_protocol(
        f"before send reuses epoch {depth}", lambda: compile_probe.__wrapped__(Window(depth, window=depth + 1))
    )


def test_drops_the_empty_barrier_and_its_operations(tmp_path):
    ptx, slots = {}, {}
    for released_by in (None, "reply"):
        op = Window(released_by=released_by)
        ptx[released_by] = compile_ptx(tmp_path / str(released_by), compile_probe, op)
        slots[released_by] = op._barrier_plan()[1]
    assert slots["reply"] == slots[None] - 1
    for operation in ("mbarrier.try_wait", "mbarrier.arrive"):
        assert 0 < ptx["reply"].count(operation) < ptx[None].count(operation)


class Exchange(Probe):
    """The reply may be consumed immediately or one trip later, with a drain."""

    def __init__(self, mode="direct", carrier="reply", raw=None, raw_after=False):
        self.mode, self.raw, self.raw_after = mode, raw, raw_after
        self.request = Ring(1, Threads, released_by=carrier)
        self.reply = Ring(1, Threads, Threads)

    @role(warps=0)
    @cute.jit
    def send(self, ctx, *, request: Producer, reply: Consumer):
        for i in cutlass.range(ctx.n, unroll=1):
            if cutlass.const_expr(self.mode in ("lagged", "no drain", "bad drain")):
                if i > 0:
                    reply.consume_unread()
            if cutlass.const_expr(self.mode in ("selected", "different predicate")):
                if i > 0:
                    request.acquire().commit()
            else:
                request.acquire().commit()
            if cutlass.const_expr(self.mode not in ("lagged", "no drain", "bad drain", "no return")):
                reply.consume_unread()
        if cutlass.const_expr(self.mode == "lagged"):
            if ctx.n > 0:
                reply.consume_unread()
        if cutlass.const_expr(self.mode == "bad drain"):
            if ctx.n > 1:
                reply.consume_unread()
        return request, reply

    @role(warps=1)
    @cute.jit
    def receive(self, ctx, *, request: Consumer, reply: Producer):
        snapshot = request
        n = ctx.n + 1 if cutlass.const_expr(self.mode == "different loop") else ctx.n
        for i in cutlass.range(n, unroll=1):
            if cutlass.const_expr(self.mode == "late"):
                h = request.wait()
                reply.acquire().commit()
                h.release()
            else:
                if cutlass.const_expr(self.mode == "selected"):
                    if i > 0:
                        request.consume_unread()
                elif cutlass.const_expr(self.mode == "different predicate"):
                    if i > 1:
                        request.consume_unread()
                elif cutlass.const_expr(self.mode == "skip"):
                    request.skip()
                elif cutlass.const_expr(self.mode == "lane"):
                    if cute.arch.thread_idx()[0] == 0:
                        request.consume_unread()
                elif cutlass.const_expr(self.mode == "snapshot"):
                    request.consume_unread()
                    request = snapshot
                elif cutlass.const_expr(self.mode != "no wait"):
                    request.consume_unread()
                reply.acquire().commit()
        return request, reply


@pytest.mark.parametrize("mode", ["direct", "selected", "lagged"])
def test_accepted_exchange(mode):
    op = Exchange(mode)
    compile_probe.__wrapped__(op)
    assert op.request.scope.full_counts == {0: [32]}
    assert op.request.scope.empty_counts == {0: []}
    assert op.barrier_offset("reply", "full") == 8
    assert op.barrier_offset("reply", "empty") == 16
    with pytest.raises(ValueError, match="no EMPTY"):
        op.barrier_offset("request", "empty")
    for fmt in ("text", "html", "mermaid"):
        assert "released_by" in op.describe(format=fmt) or "Released by" in op.describe(format=fmt)
    assert "no annotated TMEM region matched" in op.describe()


@pytest.mark.parametrize(
    ("carrier", "reason"),
    [
        ("typo", "names no channel"),
        ("request", "does not commit request"),
        ("reply.empty", "EMPTY barrier are not supported"),
        ("reply.full", "name one channel"),
        (("reply",), "several channels"),
        ((), "name one channel"),
        ("", "name one channel"),
    ],
)
def test_invalid_carrier(carrier, reason):
    with pytest.raises(ProtocolError, match=reason):
        Exchange(carrier=carrier).describe()


@pytest.mark.parametrize(
    "declaration",
    [{"consumer": Umma}, {"release_fence": "tmem_load"}, {"producer": Tma(4)}, {"override": {"full_counts": 1}}],
    ids=lambda d: next(iter(d)),
)
def test_unsupported_declaration(declaration):
    with pytest.raises(ProtocolError, match="released_by"):
        Ring(1, **declaration, released_by="reply")


@pytest.mark.parametrize(
    ("mode", "reason"),
    [
        ("late", "last access"),
        ("no wait", "missing wait"),
        ("no return", "missing wait"),
        ("no drain", "drain"),
        ("bad drain", "drain"),
        ("different predicate", "unbalanced predicate"),
        ("different loop", "unbalanced predicate"),
        ("snapshot", "cursor"),
        ("lane", "nonuniform"),
        ("skip", "exclusive ring"),
    ],
)
def test_broken_exchange(mode, reason):
    op = Exchange(mode, alias_check="off", liveness_check="off")
    raises_protocol(reason, lambda: compile_probe.__wrapped__(op))


class FanOut(Probe):
    """Two roles read each request, and both arrive on the reply that returns it.

    The second reader closes its request before its reply, or after it if ``second="late"``.
    """

    def __init__(self, second="direct"):
        self.second = second
        self.request = Ring(1, Threads, released_by="reply")
        self.reply = Ring(1, Threads, Threads)

    @role(warps=0)
    @cute.jit
    def send(self, ctx, *, request: Producer, reply: Consumer):
        for _ in cutlass.range(ctx.n, unroll=1):
            request.acquire().commit()
            reply.consume_unread()
        return request, reply

    @role(warps=1)
    @cute.jit
    def receive(self, ctx, *, request: Consumer, reply: Producer):
        for _ in cutlass.range(ctx.n, unroll=1):
            request.consume_unread()
            reply.acquire().commit()
        return request, reply

    @role(warps=2)
    @cute.jit
    def receive_second(self, ctx, *, request: Consumer, reply: Producer):
        for _ in cutlass.range(ctx.n, unroll=1):
            h = request.wait()
            if cutlass.const_expr(self.second == "late"):
                reply.acquire().commit()
                h.release()
            else:
                h.release()
                reply.acquire().commit()
        return request, reply


class FanOutUnbound(FanOut):
    """The second reader takes the request but has no reply end."""

    @role(warps=2)
    @cute.jit
    def receive_second(self, ctx, *, request: Consumer):
        for _ in cutlass.range(ctx.n, unroll=1):
            request.consume_unread()
        return request


def test_every_fan_out_reader_must_return_the_stage():
    op = FanOut()
    compile_probe.__wrapped__(op)
    assert op.request.scope.full_counts == {0: [32]}
    assert op.reply.scope.full_counts == {0: [64]}  # one arrival per thread of both readers
    raises_protocol(
        "does not order receive_second's last access at epoch 0 before send reuses epoch 1",
        lambda: compile_probe.__wrapped__(FanOut("late", alias_check="off", liveness_check="off")),
    )
    raises_protocol(
        r"consumer \['receive_second'\] does not commit reply",
        lambda: compile_probe.__wrapped__(FanOutUnbound(alias_check="off", liveness_check="off")),
    )


class RawUse(Probe):
    """One exchange in which the producer also calls ``op`` on the released_by ring."""

    def __init__(self, op):
        self.op = op
        self.request = Ring(1, Threads, released_by="reply")
        self.reply = Ring(1, Threads, Threads)

    @role(warps=0)
    @cute.jit
    def send(self, ctx, *, request: Producer, reply: Consumer):
        if cutlass.const_expr(self.op in ("try_acquire", "span", "tail")):
            getattr(request, self.op)()
        elif cutlass.const_expr(self.op == "state"):
            request.state = request.state
        skip = {"skip_fence": "after", "reason": "test"} if cutlass.const_expr(self.op == "acquire") else {}
        h = request.acquire(**skip)
        if cutlass.const_expr(self.op in ("full_barrier", "empty_barrier")):
            getattr(h, self.op)
        if cutlass.const_expr(self.op == "retire"):
            h.retire()
        else:
            h.commit(signal=self.op != "commit")
        reply.consume_unread()
        return request, reply

    @role(warps=1)
    @cute.jit
    def receive(self, ctx, *, request: Consumer, reply: Producer):
        if cutlass.const_expr(self.op == "peek"):
            request.peek()
        skip = {"skip_fence": "before", "reason": "test"}
        h = request.wait(**(skip if cutlass.const_expr(self.op == "wait") else {}))
        h.release(signal=self.op != "release", **(skip if cutlass.const_expr(self.op == "release(skip") else {}))
        reply.acquire().commit()
        return request, reply


@pytest.mark.parametrize(
    "op",
    ["try_acquire", "span", "tail", "state", "full_barrier", "empty_barrier", "retire", "commit", "peek", "release"]
    + ["acquire", "wait", "release(skip"],
)
def test_raw_use_names_its_site_and_an_alternative(op):
    raises_protocol(
        rf"request\.{re.escape(op)}.* at test_warpdrive_released_by\.py:\d+ .*released_by='reply'; use acquire\(\)/commit\(\)",
        lambda: compile_probe.__wrapped__(RawUse(op)),
    )


@pytest.mark.parametrize("raw_after", [False, True], ids=["before roles", "after roles"])
@pytest.mark.parametrize("raw", ["request", "reply"])
def test_raw_barrier_pointer(raw, raw_after):
    op = Exchange(raw=raw, raw_after=raw_after, liveness_check="off")
    raises_protocol(
        rf"channel {raw}: barrier_ptr\(\) at test_warpdrive_released_by\.py:\d+ .*released_by check of request",
        lambda: compile_probe.__wrapped__(op),
    )


class TableGuards(TableProbe):
    """Two exchanges guarded by ``p[0]`` and ``q[0]``, read directly or through loop-carried names."""

    def __init__(self, swapped=False, carried=False):
        self.swapped, self.carried = swapped, carried
        self.request = Ring(1, Threads, released_by="reply")
        self.reply = Ring(1, Threads, Threads)
        self.request2 = Ring(1, Threads, released_by="reply2")
        self.reply2 = Ring(1, Threads, Threads)

    @cute.jit
    def ask(self, table, request, reply):
        if table[0] > 0:
            request.acquire().commit()
            reply.consume_unread()
        return request, reply

    @cute.jit
    def answer(self, table, request, reply):
        if table[0] > 0:
            request.consume_unread()
            reply.acquire().commit()
        return request, reply

    @cute.jit
    def exchange(self, step, first, second, n, a, b, a2, b2):
        if cutlass.const_expr(self.carried):
            for _ in cutlass.range(n, unroll=1):
                a, b = step(first, a, b)
                a2, b2 = step(second, a2, b2)
                first, second = second, first
        else:
            for _ in cutlass.range(n, unroll=1):
                a, b = step(first, a, b)
                a2, b2 = step(second, a2, b2)
        return a, b, a2, b2

    @role(warps=0)
    @cute.jit
    def send(self, ctx, *, request: Producer, reply: Consumer, request2: Producer, reply2: Consumer):
        return self.exchange(self.ask, ctx.p, ctx.q, ctx.n, request, reply, request2, reply2)

    @role(warps=1)
    @cute.jit
    def receive(self, ctx, *, request: Consumer, reply: Producer, request2: Consumer, reply2: Producer):
        first, second = (ctx.q, ctx.p) if cutlass.const_expr(self.swapped) else (ctx.p, ctx.q)
        return self.exchange(self.answer, first, second, ctx.n, request, reply, request2, reply2)


def test_predicate_tables_are_compared_by_identity():
    compile_tables.__wrapped__(TableGuards())
    raises_protocol("unbalanced predicate", lambda: compile_tables.__wrapped__(TableGuards(swapped=True)))
    # Loop-carried tensors print the same %argN in both roles' loops, whichever table they hold.
    raises_protocol(
        "not directly from a kernel argument",
        lambda: compile_tables.__wrapped__(TableGuards(swapped=True, carried=True)),
    )


class Accumulator(Probe):
    def __init__(self, mode):
        self.mode = mode
        self.acc = Ring(1, Umma, released_by="operand")
        self.operand = Ring(
            1, Threads, released_by="acc", commit_fence=None if mode == "no completion" else "tmem_store"
        )
        self.tmem_plan = TmemPlan().region("acc", 32).region("operand", 32)

    @role(warps=0)
    @cute.jit
    def mma(self, ctx, *, acc: Producer, operand: Consumer, tmem: Tmem):
        for _ in cutlass.range(ctx.n, unroll=1):
            with operand.consume():
                if cutlass.const_expr(self.mode not in ("operand reader", "unannotated")):
                    tmem.access("operand", read=True, by="umma")
            with acc.produce():
                if cutlass.const_expr(self.mode != "unannotated"):
                    tmem.access("acc", write=True, by="umma")
        return acc, operand

    @role(warps=1)
    @cute.jit
    def compute(self, ctx, *, acc: Consumer, operand: Producer, tmem: Tmem):
        for _ in cutlass.range(ctx.n, unroll=1):
            with operand.produce():
                if cutlass.const_expr(self.mode != "unannotated"):
                    tmem.access("operand", write=True)
            with acc.consume():
                if cutlass.const_expr(self.mode not in ("acc reader", "unannotated")):
                    tmem.access("acc", read=True)
            if cutlass.const_expr(self.mode == "late read"):
                tmem.access("acc", read=True)
        return acc, operand


def test_last_access_and_completion():
    op = Accumulator("good")
    compile_probe.__wrapped__(op)
    assert "checked for TMEM acc" in op.describe() and "checked for TMEM operand" in op.describe()
    raises_protocol("last access", lambda: compile_probe.__wrapped__(Accumulator("late read")))
    raises_protocol("completion", lambda: compile_probe.__wrapped__(Accumulator("no completion")))


@pytest.mark.parametrize(
    ("mode", "ring"), [("acc reader", "acc"), ("operand reader", "operand"), ("unannotated", "acc")]
)
def test_tmem_ring_needs_a_checked_region(mode, ring):
    raises_protocol(
        f"released_by {ring}: no TMEM region is annotated on both sides",
        lambda: compile_probe.__wrapped__(Accumulator(mode)),
    )


class DoubleBuffer(Probe):
    """Each round fills two stages, then reads both replies.

    Epoch ``e`` uses the TMEM slot ``slots[e]``, or with ``halves`` half ``e`` of that slot.
    """

    def __init__(self, slots, rounds="loop", halves=False):
        self.slots, self.rounds, self.halves = slots, rounds, halves
        self.request = Ring(2, Threads, released_by="reply", commit_fence="tmem_store")
        self.reply = Ring(2, Umma, Threads)
        self.tmem_plan = TmemPlan().region("request", 32, slots=2)

    def columns(self, e):
        return range(16 * e, 16 * e + 16) if self.halves else None

    @cute.jit
    def fill(self, request, reply, tmem):
        for e, slot in enumerate(self.slots):
            with request.produce():
                tmem.access("request", slot, write=True, cols=self.columns(e))
        for _ in self.slots:
            reply.consume_unread()
        return request, reply

    @cute.jit
    def drain(self, request, reply, tmem):
        for e, slot in enumerate(self.slots):
            with request.consume():
                tmem.access("request", slot, read=True, by="umma", cols=self.columns(e))
            reply.acquire().commit()
        return request, reply

    @role(warps=0)
    @cute.jit
    def send(self, ctx, *, request: Producer, reply: Consumer, tmem: Tmem):
        if cutlass.const_expr(self.rounds == "loop"):
            for _ in cutlass.range(ctx.n, unroll=1):
                request, reply = self.fill(request, reply, tmem)
        else:
            request, reply = self.fill(request, reply, tmem)
        return request, reply

    @role(warps=1)
    @cute.jit
    def receive(self, ctx, *, request: Consumer, reply: Producer, tmem: Tmem):
        if cutlass.const_expr(self.rounds == "loop"):
            for _ in cutlass.range(ctx.n, unroll=1):
                request, reply = self.drain(request, reply, tmem)
        else:
            request, reply = self.drain(request, reply, tmem)
        return request, reply


@pytest.mark.parametrize("rounds", ["loop", "once"])
def test_stages_that_share_a_tmem_slot_are_reused_sooner(rounds):
    compile_probe.__wrapped__(DoubleBuffer((0, 1), rounds))
    compile_probe.__wrapped__(DoubleBuffer((0, 0), rounds, halves=True))
    raises_protocol(
        r"released_by request: send reuses TMEM request\[0\] before its wait for reply",
        lambda: compile_probe.__wrapped__(DoubleBuffer((0, 0), rounds, alias_check="off", liveness_check="off")),
    )


class Recurrence(TableProbe):
    """The GDN recompute's handoffs: work items of ``p[row]`` chunks, seeded when ``q[row] == 0``."""

    def __init__(self, fault=None):
        self.fault = fault
        self.state_in = Ring(1, Threads, released_by="state", commit_fence="tmem_store")
        self.y = Ring(1, Threads, released_by="state", commit_fence=None if fault == "unfenced y" else "tmem_store")
        self.du = Ring(1, Threads, released_by="state", commit_fence="tmem_store")
        self.ks = Ring(1, Umma, released_by="state_in")
        self.u = Ring(1, Umma, released_by="y")
        self.state = Ring(1, Umma, released_by="du")
        self.tmem_plan = TmemPlan()
        for name in ("state", "state_in", "ks", "u", "y", "du"):
            self.tmem_plan.region(name, 32)

    @role(warps=0)
    @cute.jit
    def compute(
        self,
        ctx,
        *,
        state_in: Producer,
        y: Producer,
        du: Producer,
        ks: Consumer,
        u: Consumer,
        state: Consumer,
        tmem: Tmem,
    ):
        for row in cutlass.range(ctx.n, unroll=1):
            chunks, seed = ctx.p[row], ctx.q[row] == 0
            if chunks > 0 and seed:
                tmem.access("state", write=True)
                if cutlass.const_expr(self.fault != "unfenced seed"):
                    tmem.wait_store()
            for i in cutlass.range(chunks, unroll=1):
                if i > (1 if cutlass.const_expr(self.fault == "lead guard") else 0):
                    state.wait().release()
                if i > 0 or seed:
                    tmem.access("state", read=True)
                    with state_in.produce():
                        tmem.access("state_in", write=True)
                    tmem.access("state", write=True)
                    tmem.wait_store()
                    with ks.consume():
                        tmem.access("ks", read=True)
                with y.produce():
                    tmem.access("y", write=True)
                with u.consume():
                    tmem.access("u", read=True)
                with du.produce():
                    tmem.access("du", write=True)
                if cutlass.const_expr(self.fault == "late state read"):
                    tmem.access("state", read=True)
            if cutlass.const_expr(self.fault != "no drain"):
                if chunks > (1 if cutlass.const_expr(self.fault == "drain guard") else 0):
                    state.consume_unread()
        return state_in, y, du, ks, u, state

    @role(warps=1)
    @cute.jit
    def mma(
        self,
        ctx,
        *,
        state_in: Consumer,
        y: Consumer,
        du: Consumer,
        ks: Producer,
        u: Producer,
        state: Producer,
        tmem: Tmem,
    ):
        for row in cutlass.range(ctx.n, unroll=1):
            chunks, seed = ctx.p[row], ctx.q[row] == 0
            if cutlass.const_expr(self.fault == "loop bounds"):
                chunks = chunks + 1
            if cutlass.const_expr(self.fault == "unseeded mma"):
                seed = cutlass.Boolean(False)
            for i in cutlass.range(chunks, unroll=1):
                if i > 0 or seed:
                    operand, result = state_in.wait(), ks.acquire()
                    tmem.access("state_in", read=True, by="umma")
                    tmem.access("ks", write=True, by="umma")
                    operand.release()
                    result.commit()
                operand, result = y.wait(), u.acquire()
                tmem.access("y", read=True, by="umma")
                tmem.access("u", write=True, by="umma")
                operand.release()
                result.commit()
                operand, result = du.wait(), state.acquire()
                tmem.access("du", read=True, by="umma")
                tmem.access("state", read=True, write=True, by="umma")
                operand.release()
                result.commit()
        return state_in, y, du, ks, u, state


def test_recurrence_across_work_items():
    op = Recurrence(alias_check="strict")
    compile_tables.__wrapped__(op)
    text = op.describe()
    for name in op.tmem_plan.regions:
        assert f"checked for TMEM {name}\n" in text


@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        ("no drain", "released_by state: unbalanced predicate.*final drain"),
        ("drain guard", "released_by state: expected a leading i > 0 wait and a matching n > 0 drain"),
        ("lead guard", "released_by state: expected a leading i > 0 wait and a matching n > 0 drain"),
        ("unseeded mma", "unbalanced predicate"),
        ("loop bounds", "unbalanced predicate, loop"),
        ("unfenced seed", "released_by state: missing seed completion"),
        ("unfenced y", "released_by y: missing completion"),
        ("late state read", "released_by state: last access after du.commit"),
    ],
)
def test_broken_recurrence(fault, reason):
    op = Recurrence(fault, alias_check="off", liveness_check="off")
    raises_protocol(reason, lambda: compile_tables.__wrapped__(op))


class SpanFence(Probe):
    """Two rounds in which ``send`` stores TMEM and only an unrelated span's fence follows."""

    def __init__(self, every_round):
        self.every_round = every_round
        self.request = Ring(1, Threads, released_by="reply", commit_fence=())
        self.reply = Ring(1, Umma, Threads)
        self.side = Ring(1, Threads, Threads, commit_fence="tmem_store")
        self.tmem_plan = TmemPlan().region("request", 32)

    @role(warps=0)
    @cute.jit
    def send(self, ctx, *, request: Producer, reply: Consumer, side: Producer, tmem: Tmem):
        span = side.span()
        for i in cutlass.range(2, unroll=1):
            span.begin(i)
            with request.produce():
                tmem.access("request", write=True)
                if cutlass.const_expr(self.every_round):
                    tmem.wait_store()
                span.commit(i)
            reply.consume_unread()
        return request, reply, side

    @role(warps=1)
    @cute.jit
    def receive(self, ctx, *, request: Consumer, reply: Producer, tmem: Tmem):
        for _ in cutlass.range(2, unroll=1):
            with request.consume():
                tmem.access("request", read=True, by="umma")
            reply.acquire().commit()
        return request, reply

    @role(warps=2)
    @cute.jit
    def observe(self, ctx, *, side: Consumer):
        side.consume_unread()
        return side


class LateSpanFence(Probe):
    """Two rounds in which ``receive`` loads TMEM and the next round's reply returns the stage."""

    def __init__(self, every_round):
        self.every_round = every_round
        self.request = Ring(1, Threads, released_by="reply", commit_fence="tmem_store")
        self.reply = Ring(1, Threads, Threads, commit_fence="tmem_load" if every_round else ())
        self.side = Ring(1, Threads, Threads, commit_fence="tmem_load")
        self.tmem_plan = TmemPlan().region("request", 32)

    @role(warps=0)
    @cute.jit
    def send(self, ctx, *, request: Producer, reply: Consumer, tmem: Tmem):
        for _ in cutlass.range(2, unroll=1):
            reply.consume_unread()
            with request.produce():
                tmem.access("request", write=True)
        return request, reply

    @role(warps=1)
    @cute.jit
    def receive(self, ctx, *, request: Consumer, reply: Producer, side: Producer, tmem: Tmem):
        span = side.span()
        for i in cutlass.range(2, unroll=1):
            span.begin(i)
            reply.acquire().commit()
            with request.consume():
                tmem.access("request", read=True)
            span.commit(i)
        return request, reply, side

    @role(warps=2)
    @cute.jit
    def observe(self, ctx, *, side: Consumer):
        side.consume_unread()
        return side


@pytest.mark.parametrize("probe", [SpanFence, LateSpanFence])
def test_last_trip_span_fence_does_not_complete_every_round(probe):
    compile_probe.__wrapped__(probe(every_round=True))
    op = probe(every_round=False, alias_check="off", liveness_check="off")
    raises_protocol("released_by request: missing completion", lambda: compile_probe.__wrapped__(op))


class EarlyReply(Probe):
    """The reply that returns ``request`` is committed before the round reads ``request``.

    Only the next round's reply can complete that read, so the final read needs ``result``.
    """

    def __init__(self, repeat, agent="umma", result_last=False):
        self.repeat, self.agent, self.result_last = repeat, agent, result_last
        self.request = Ring(1, Threads, released_by="reply", commit_fence="tmem_store")
        self.reply = Ring(1, Umma, Threads)
        self.result = Ring(1, Umma, released_by="request")
        self.tmem_plan = TmemPlan().region("request", 32).region("result", 32)

    @cute.jit
    def ask(self, request, reply, result, tmem):
        reply.consume_unread()
        with request.produce():
            tmem.access("request", write=True)
        with result.consume():
            tmem.access("result", read=True)
        return request, reply, result

    @cute.jit
    def answer(self, request, reply, result, tmem):
        reply.acquire().commit()
        operand, accumulator = request.wait(), result.acquire()
        tmem.access("result", write=True, by="umma")
        if cutlass.const_expr(not self.result_last):
            accumulator.commit()
        tmem.access("request", read=True, by=self.agent)
        operand.release()
        if cutlass.const_expr(self.result_last):
            accumulator.commit()
        return request, reply, result

    @role(warps=0)
    @cute.jit
    def send(self, ctx, *, request: Producer, reply: Consumer, result: Consumer, tmem: Tmem):
        if cutlass.const_expr(self.repeat):
            for _ in cutlass.range(ctx.n, unroll=1):
                request, reply, result = self.ask(request, reply, result, tmem)
        else:
            request, reply, result = self.ask(request, reply, result, tmem)
        return request, reply, result

    @role(warps=1)
    @cute.jit
    def receive(self, ctx, *, request: Consumer, reply: Producer, result: Producer, tmem: Tmem):
        if cutlass.const_expr(self.repeat):
            for _ in cutlass.range(ctx.n, unroll=1):
                request, reply, result = self.answer(request, reply, result, tmem)
        else:
            request, reply, result = self.answer(request, reply, result, tmem)
        return request, reply, result


@pytest.mark.parametrize("repeat", [False, True], ids=["straight", "loop"])
def test_final_mma_needs_a_later_commit(repeat):
    compile_probe.__wrapped__(EarlyReply(repeat, result_last=True))
    raises_protocol(
        "released_by request: no later tcgen05.commit completes the final MMA",
        lambda: compile_probe.__wrapped__(EarlyReply(repeat)),
    )


def test_teardown_completes_a_final_thread_load():
    compile_probe.__wrapped__(EarlyReply(repeat=False, agent="threads"))
    # In a loop the next reply returns the stage, and its Umma commit doesn't complete a load.
    raises_protocol("missing completion", lambda: compile_probe.__wrapped__(EarlyReply(repeat=True, agent="threads")))


class ReadOnly(Probe):
    """Both sides only read ``request``, so no conflict asks for the MMA's completion."""

    def __init__(self, carrier):
        self.request = Ring(1, Threads, released_by="reply", commit_fence="tmem_load")
        self.reply = Ring(1, carrier, Threads)
        self.tmem_plan = TmemPlan().region("request", 32)

    @role(warps=0)
    @cute.jit
    def send(self, ctx, *, request: Producer, reply: Consumer, tmem: Tmem):
        for _ in cutlass.range(ctx.n, unroll=1):
            with request.produce():
                tmem.access("request", read=True)
            reply.consume_unread()
        return request, reply

    @role(warps=1)
    @cute.jit
    def receive(self, ctx, *, request: Consumer, reply: Producer, tmem: Tmem):
        for _ in cutlass.range(ctx.n, unroll=1):
            with request.consume():
                tmem.access("request", read=True, by="umma")
            reply.acquire().commit()
        return request, reply


def test_mma_that_only_shares_reads_needs_a_later_commit():
    compile_probe.__wrapped__(ReadOnly(Umma))
    raises_protocol(
        "released_by request: no later tcgen05.commit completes the final MMA",
        lambda: compile_probe.__wrapped__(ReadOnly(Threads, alias_check="off", liveness_check="off")),
    )


class Seeded(Probe):
    """``compute`` touches ``state`` around its lagged wait; ``go`` returns each stage.

    ``touch``: seed it before the loop or on the first trip, or only read it after each wait.
    ``early``: ``mma`` does its "acquire", or also its "access", before it waits for ``go``.
    """

    def __init__(self, touch="before loop", agent="threads", go=Threads, depth=1, early=None):
        self.touch, self.agent, self.early = touch, agent, early
        self.state = Ring(depth, Umma, released_by="go")
        self.go = Ring(1, go, Threads, commit_fence="tmem_load" if touch == "after wait" else None)
        self.tmem_plan = TmemPlan().region("state", 32)

    @role(warps=0)
    @cute.jit
    def compute(self, ctx, *, state: Consumer, go: Producer, tmem: Tmem):
        if cutlass.const_expr(self.touch == "before loop"):
            tmem.access("state", write=True, by=self.agent)
            tmem.wait_store()
        for i in cutlass.range(ctx.n, unroll=1):
            if i > 0:
                state.consume_unread()
                if cutlass.const_expr(self.touch == "after wait"):
                    tmem.access("state", read=True)
            if cutlass.const_expr(self.touch == "first trip"):
                if i == 0:
                    tmem.access("state", write=True, by=self.agent)
                    tmem.wait_store()
            go.acquire().commit()
        if ctx.n > 0:
            state.consume_unread()
        return state, go

    @role(warps=1)
    @cute.jit
    def mma(self, ctx, *, state: Producer, go: Consumer, tmem: Tmem):
        for _ in cutlass.range(ctx.n, unroll=1):
            if cutlass.const_expr(self.early is None):
                go.consume_unread()
            h = state.acquire()
            if cutlass.const_expr(self.early == "acquire"):
                go.consume_unread()
            tmem.access("state", read=True, write=True, by="umma")
            if cutlass.const_expr(self.early == "access"):
                go.consume_unread()
            h.commit()
        return state, go


@pytest.mark.parametrize("touch", ["before loop", "first trip"])
@pytest.mark.parametrize("depth", [1, 2])
def test_seed_before_the_first_wait(depth, touch):
    compile_probe.__wrapped__(Seeded(touch, depth=depth))


@pytest.mark.parametrize("touch", ["before loop", "first trip", "after wait"])
def test_producer_may_acquire_but_not_access_before_the_carrier_wait(touch):
    """An acquire doesn't wait, so only the access must follow the carrier's wait."""
    compile_probe.__wrapped__(Seeded(touch, depth=2, early="acquire"))
    raises_protocol(
        r"released_by state: mma reuses TMEM state\[0\] before its wait for go",
        lambda: compile_probe.__wrapped__(
            Seeded(touch, depth=2, early="access", alias_check="off", liveness_check="off")
        ),
    )


@pytest.mark.parametrize(
    ("config", "reason"),
    [
        ({"agent": "umma"}, "wait_store.. does not complete an MMA seed"),
        ({"agent": "umma", "go": Umma}, "wait_store.. does not complete an MMA seed"),
        ({"go": Umma}, "missing completion"),
    ],
    ids=["mma seed", "mma seed, mma carrier", "mma carrier"],
)
def test_broken_seed(config, reason):
    op = Seeded(**config, alias_check="off", liveness_check="off")
    raises_protocol(f"released_by state: .*{reason}", lambda: compile_probe.__wrapped__(op))


@pytest.mark.parametrize("seed", [False, True])
def test_gdn_recompute_rings(seed, tmp_path):
    op = GdnRecompute("bf16", 128, 128, seed, state_dtype="fp32" if seed else None, alias_check="strict")
    ptx = compile_ptx(tmp_path, compile_gdn_recompute, op)
    text = op.describe()
    assert "Raw barriers" not in text
    for name in op.tmem_plan.regions:
        assert f"checked for TMEM {name}\n" in text
        with pytest.raises(ValueError, match="no EMPTY"):
            op.barrier_offset(name, "empty")
    # One 8-byte FULL barrier per handoff, as raw one-way barriers would take.
    assert op._barrier_plan()[1] * 8 == 272
    assert op.barrier_offset("ckpt", "full") - op.barrier_offset("state_in", "full") == 48
    assert not check_tcgen05_sync(ptx, teardown_barrier=TMEM_TEARDOWN_BARRIER_ID)
    assert not check_bulk_copies(ptx)
    assert not check_cluster_arrivals(ptx)
