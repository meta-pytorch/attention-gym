"""One-way rings (``empty=False``): other handoffs must keep two uses of a phase bit apart.

Compile-only: no test launches a kernel.
"""

import random
from collections import Counter
from types import SimpleNamespace

import pytest

pytest.importorskip("cutlass.cute")

import cutlass
from cutlass import cute
from test_warpdrive_deadlock import Toy, compile_toy
from test_warpdrive_liveness import DRAIN, TMA, close, fixture_trace, on, take

from attn_gym.testing.warpdrive import raises_protocol
from attn_gym.warpdrive import Consumer, Producer, Ring, Threads, role
from attn_gym.warpdrive.liveness import Channel, Op, analyze, check


def ring(producers="p", consumers="q", stages=1, empty=False, walks=None):
    """A ring between one-letter roles; one-way unless ``empty``."""
    sides = tuple(tuple((name, None) for name in side) for side in (consumers, producers))
    return Channel(stages, sides, walks or {}, empty=empty)


def ops(role, *steps):
    """``role``'s ops in order, from steps like ``"commit a1"``. ``put`` is acquire and commit,
    ``get`` is wait and release."""
    both = {"put": ("acquire", "commit"), "get": ("wait", "release")}
    out = []
    for step in steps:
        verb, where = step.split()
        for kind in both.get(verb, (verb,)):
            out.append(Op(role, kind, where[0], None, int(where[1:]), f"{role}.py:{len(out) + 1}"))
    return out


def finding(result):
    assert result.verdict == "error", result
    return result.findings[0]


def test_reuse_without_a_way_back_is_a_phase_lap():
    fill, drain = ops("p", "put a0", "put a1"), ops("q", "get a0", "get a1")
    lap = finding(analyze({"a": ring()}, fill + drain))
    assert lap.startswith("phase lap: p: a.commit() of epoch 1 at p.py:4")
    assert "q: a.wait() of epoch 0 at q.py:1" in lap
    # The same ops with EMPTY barriers, or with a barrier for each epoch, are fine.
    assert analyze({"a": ring(empty=True)}, fill + drain).verdict == "verified"
    assert analyze({"a": ring(stages=2)}, fill + drain).verdict == "verified"


@pytest.mark.parametrize("stages", [1, 2, 3])
def test_reuse_is_one_ring_depth_later(stages):
    fill = [f"put a{e}" for e in range(stages + 1)]
    drain = ops("q", *(f"get a{e}" for e in range(stages + 1)))
    assert "phase lap" in finding(analyze({"a": ring(stages=stages)}, ops("p", *fill) + drain))
    # Only epoch 0 needs a way back before the last fill.
    fill.insert(stages, "get b0")
    back = {"a": ring(stages=stages), "b": ring("q", "p")}
    drain[2:2] = ops("q", "put b0")
    assert analyze(back, ops("p", *fill) + drain).verdict == "verified"


@pytest.mark.parametrize("empty", [True, False], ids=["ring", "one_way"])
def test_the_way_back_may_be_any_managed_ring(empty):
    """Two one-way rings can prove each other's reuse: each is the other's way back."""
    chans = {"a": ring(), "b": ring("q", "p", empty=empty)}
    fill = ops("p", *(step for e in range(4) for step in (f"put a{e}", f"get b{e}")))
    drain = ops("q", *(step for e in range(4) for step in (f"get a{e}", f"put b{e}")))
    assert analyze(chans, fill + drain).verdict == "verified"


def test_only_the_wait_counts_not_the_release():
    chans = {"a": ring(), "b": ring("q", "p")}
    fill = ops("p", "put a0", "get b0", "put a1")
    # The wait has read the phase, so the stage may be reused before the local close.
    assert analyze(chans, fill + ops("q", "wait a0", "put b0", "release a0", "get a1")).verdict == "verified"
    assert "phase lap" in finding(analyze(chans, fill + ops("q", "put b0", "get a0", "get a1")))


def test_every_consumer_needs_a_way_back():
    chans = {"a": ring(consumers="qr"), "b": ring("q", "p"), "c": ring("r", "p")}
    q, r = ops("q", "get a0", "put b0", "get a1"), ops("r", "get a0", "put c0", "get a1")
    assert analyze(chans, ops("p", "put a0", "get b0", "get c0", "put a1") + q + r).verdict == "verified"
    lap = finding(analyze(chans, ops("p", "put a0", "get b0", "put a1", "get c0") + q + r))
    assert "phase lap" in lap and "r: a.wait() of epoch 0" in lap


def test_every_producer_needs_a_way_back():
    chans = {"a": ring("ps"), "b": ring("q", "ps")}
    p, q = ops("p", "put a0", "get b0", "put a1"), ops("q", "get a0", "put b0", "get a1")
    assert analyze(chans, p + q + ops("s", "put a0", "get b0", "put a1")).verdict == "verified"
    lap = finding(analyze(chans, p + q + ops("s", "put a0", "put a1", "get b0")))
    assert "phase lap: s: a.commit() of epoch 1" in lap


def test_a_rotating_consumer_must_not_start_a_lap_early():
    """``r`` first waits for epoch 1. Before epoch 0 lands, the bit still reads as epoch 1 done."""
    chans = {
        "a": ring(consumers="qr", walks={"q": (0, 2), "r": (1, 2)}),
        "b": ring("q", "p"),
        "c": ring("q", "r"),
    }
    others = ops("p", "put a0", "get b0", "put a1") + ops("q", "get a0", "put b0", "put c0")
    lap = finding(analyze(chans, others + ops("r", "get a1", "get c0")))
    assert "phase lap: r: a.wait() of epoch 1" in lap and "older phase" in lap
    assert analyze(chans, others + ops("r", "get c0", "get a1")).verdict == "verified"


def test_a_cycle_is_a_deadlock_even_where_a_phase_also_laps():
    chans = {"a": ring(), "b": ring("q", "p")}
    fill, drain = ops("p", "get b0", "put a0", "put a1"), ops("q", "get a0", "get a1", "put b0")
    assert finding(analyze(chans, fill + drain)).startswith("deadlock: ")


def test_a_dropped_wait_is_an_imbalance():
    fill = ops("p", "put a0", "put a1")
    assert "unbalanced epochs" in finding(analyze({"a": ring()}, fill + ops("q", "get a0")))


@pytest.mark.parametrize("balanced", [True, False])
def test_assumed_tma_placement_only_warns(balanced):
    """Where a TMA copy is issued is assumed, so the finding warns rather than raises."""
    copy = [on("t", ev) for ev in (take(), take("tma pointer"), close())]
    fill = [take(), close(), take(order=1), close(order=1)]
    drain = [*DRAIN, take("wait", order=1), close(False, order=1)] if balanced else DRAIN
    kernel, roles = fixture_trace(fill + copy, drain + [on("t", ev) for ev in DRAIN], n=1, empty=False)
    kernel._ws_chans["t"] = SimpleNamespace(**{**vars(kernel._ws_chans["a"]), **TMA, "empty": True})
    kernel._ws_results.tma["t"] = SimpleNamespace(verdict="verified")
    result = check(kernel, roles)
    assert result.verdict == ("possible phase lap" if balanced else "possible deadlock")
    assert result.findings[0].startswith("phase lap: " if balanced else "unbalanced epochs: ")


# --- Against every interleaving of a small machine with real parity barriers ---


def runs_cleanly(chans, programs):
    """Whether every interleaving finishes with every wait passing on its own epoch.

    A commit lands at any later time. A barrier counts its completions and a wait sees only the
    count's parity, as ``mbarrier.try_wait.parity`` does. One producer per ring.
    """
    start = (tuple(0 for _ in programs), frozenset(), frozenset())
    seen, todo = {start}, [start]
    while todo:
        pcs, flying, done = todo.pop()
        moves = [(pcs, flying - {hit}, done | {hit}) for hit in flying]
        for i, program in enumerate(programs):
            if pcs[i] == len(program):
                continue
            op, ch = program[pcs[i]], chans[program[pcs[i]].channel]
            stage, use = op.epoch % ch.stages, op.epoch // ch.stages
            lands = flying
            if op.kind == "commit":
                lands = flying | {("full", op.channel, op.epoch, op.role)}
            elif op.kind == "release" and ch.empty:
                lands = flying | {("empty", op.channel, op.epoch, op.role)}
            elif op.kind == "wait" or (op.kind == "acquire" and ch.empty):
                side = "full" if op.kind == "wait" else "empty"
                needed = use + (op.kind == "wait")
                landed = sum(hit[:2] == (side, op.channel) and hit[2] % ch.stages == stage for hit in done)
                completions = landed // (len(ch.owners(side == "full", None, op.epoch)))
                if completions % 2 != needed % 2:
                    continue
                if completions != needed:
                    return False
            moves.append((pcs[:i] + (pcs[i] + 1,) + pcs[i + 1 :], lands, done))
        if not moves and any(pc < len(program) for pc, program in zip(pcs, programs)):
            return False
        for state in moves:
            if state not in seen:
                seen.add(state)
                todo.append(state)
    return True


def random_protocol(rng):
    """``p`` fills one-way ``a`` for ``q`` and ``r``, joined or rotating; ``b``, ``c`` and ``d`` lead back
    or across. Each role merges its rings' ops in a random order, mostly one round at a time."""
    epochs = rng.randint(2, 3)
    walks = {"q": (0, 2), "r": (1, 2)} if rng.random() < 0.4 else {}
    chans = {
        "a": ring(consumers="qr", stages=rng.randint(1, 2), walks=walks),
        "b": ring("q", "p", empty=rng.random() < 0.5),
        "c": ring("r", "p", empty=rng.random() < 0.5),
        "d": ring("q", "r", empty=rng.random() < 0.5),
    }
    used = ["a", *(name for name in "bcd" if rng.random() < 0.7)]
    programs = []
    for role_name in "pqr":
        steps = []
        for name in used:
            for producer in (True, False):
                for epoch in range(epochs):
                    if role_name in chans[name].owners(producer, None, epoch):
                        when = epoch + (0 if producer == (role_name == "p") else 0.5) + rng.uniform(0, 0.8)
                        steps.append((when, name, epoch, "put" if producer else "get"))
        ordered = sorted(steps)
        # Keep each end's epochs in order whatever the merge drew.
        ends = {}
        for _, name, epoch, verb in sorted(steps, key=lambda step: step[2]):
            ends.setdefault((name, verb), []).append(epoch)
        programs.append(ops(role_name, *(f"{verb} {name}{ends[name, verb].pop(0)}" for _, name, _, verb in ordered)))
    return chans, programs


def test_verified_means_every_interleaving_keeps_its_phases():
    rng, verdicts = random.Random(0), Counter()
    for case in range(400):
        chans, programs = random_protocol(rng)
        result = analyze(chans, [op for program in programs for op in program])
        assert (result.verdict == "verified") == runs_cleanly(chans, programs), (case, chans, programs, result)
        verdicts[result.verdict if not result.findings else result.findings[0].split(":")[0]] += 1
    assert set(verdicts) == {"verified", "phase lap", "deadlock"} and min(verdicts.values()) >= 20, verdicts


# --- Traced kernels ---


class OneWay(Toy):
    """``p`` fills one-way ``a`` twice; ``mode`` selects how, if at all, ``q`` leads back through ``b``."""

    def __init__(self, mode: str):
        self.mode = mode
        self.a = Ring(2 if mode == "deep" else 1, Threads, Threads, empty=False)
        self.b = Ring(1, Threads, Threads, empty=mode == "ring")

    @role(warps=0)
    @cute.jit
    def p(self, ctx, *, a: Producer, b: Consumer):
        mode = self.mode
        if cutlass.const_expr(mode == "loop"):
            for _ in cutlass.range(ctx.n, unroll=1):
                with a.produce():
                    pass
                with b.consume():
                    pass
        elif cutlass.const_expr(mode == "cross"):
            with b.consume():
                pass
            with a.produce():
                pass
        elif cutlass.const_expr(mode == "probe"):
            with a.produce():
                pass
            token = b.try_wait()
            with b.consume(token=token):
                pass
        else:
            with a.produce():
                pass
            if cutlass.const_expr(mode in ("lap", "deep")):
                with a.produce():
                    pass
                with b.consume():
                    pass
            else:
                with b.consume():
                    pass
                with a.produce():
                    pass
        return a, b

    @role(warps=1)
    @cute.jit
    def q(self, ctx, *, a: Consumer, b: Producer):
        mode = self.mode
        if cutlass.const_expr(mode == "loop"):
            for _ in cutlass.range(ctx.n, unroll=1):
                with a.consume():
                    pass
                with b.produce():
                    pass
        elif cutlass.const_expr(mode == "branch"):
            if ctx.n > 0:
                a.consume_unread()
            with b.produce():
                pass
        else:
            a.consume_unread()
            with b.produce():
                pass
            if cutlass.const_expr(mode not in ("cross", "probe")):
                with a.consume():
                    pass
        return a, b


@pytest.mark.parametrize(
    "mode, expected",
    [
        ("one_way", "liveness: verified"),
        ("ring", "liveness: verified"),
        ("deep", "liveness: verified"),
        ("loop", "liveness: unverified (runtime loop with one-way ring a, b: p at test_"),
        ("branch", "liveness: unverified (runtime branch or unknown region: q at test_"),
        ("probe", "liveness: unverified (b.try_wait on a one-way ring: p at test_"),
    ],
)
def test_traced_one_way_rings(mode, expected):
    op = OneWay(mode)
    compile_toy(op, f"one_way_{mode}")
    assert expected in op.describe()


@pytest.mark.parametrize("mode, error", [("lap", "phase lap: p: a.commit"), ("cross", "deadlock: ")])
def test_strict_mode_tells_a_lap_from_a_deadlock(mode, error):
    raises_protocol(
        error + r".*test_warpdrive_one_way.*Override with unchecked",
        lambda: compile_toy(OneWay(mode), f"one_way_{mode}"),
    )
