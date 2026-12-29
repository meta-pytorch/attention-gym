"""Layer and PTX tests for one-way channels: ``Ring(..., empty=False)`` and ``Slots(..., empty=False)``.

Covers declaration validation, FULL-only barrier allocation and offsets, trace-time misuse
rejection and valid operations, and offline PTX comparisons against normal channels (no return
wait or arrival, consumer ``release_fence`` still emitted). Liveness, alias ordering and
``releases=`` are tested separately.
"""

import re
from types import SimpleNamespace

import pytest

pytest.importorskip("cutlass.cute")

import cutlass
from cutlass import Int32, cute
from kernel_ptx import compile_ptx
from probe_kernels import probe_kernel

from attn_gym.testing.warpdrive import raises_protocol
from attn_gym.warpdrive import (
    Cluster,
    Consumer,
    CpAsync,
    CtaPair,
    Instance,
    Producer,
    ProtocolError,
    Ring,
    SingleCta,
    Slots,
    SmemPlan,
    Threads,
    Tma,
    Umma,
    Warps,
    WarpSpecialized,
    role,
)
from attn_gym.warpdrive.cache import compile_tvm_ffi, jit_cache, make_fake_compact_tensor
from attn_gym.warpdrive.kernel import TMEM_TEARDOWN_BARRIER_ID
from attn_gym.warpdrive.ptx_check import check_tcgen05_sync

ARCH = "sm_100a"


def _fake_out():
    return make_fake_compact_tensor(Int32, (1,), assumed_align=4)


def _trace(op: WarpSpecialized) -> None:
    """Run the CuTeDSL frontend and warpdrive protocol checks offline without a GPU."""
    cute.compile[cute.GPUArch(ARCH)].to_precompiled_mlir(op, _fake_out(), Int32(1), cute.runtime.make_fake_stream())


@jit_cache
def _compile_op(op: WarpSpecialized):
    return compile_tvm_ffi(op, _fake_out(), Int32(1), name=f"wd_one_way_{type(op).__name__.lower()}", gpu_arch=ARCH)


def _ptx_counts(ptx: str) -> dict[str, int]:
    return {
        "init": len(re.findall(r"\bmbarrier\.init\b", ptx)),
        "arrive": len(re.findall(r"\bmbarrier\.arrive\b", ptx)),
        "wait": len(re.findall(r"\bmbarrier\.try_wait\b", ptx)),
        "commit": len(re.findall(r"\btcgen05\.commit\b", ptx)),
        "tmem_load": len(re.findall(r"\btcgen05\.wait::ld\b", ptx)),
        "tmem_store": len(re.findall(r"\btcgen05\.wait::st\b", ptx)),
        "smem_async": len(re.findall(r"\bfence\.proxy\.async\b", ptx)),
    }


def _two_roles():
    @role(warps=0)
    @cute.jit
    def prod(self, ctx, *, ch: Producer):
        return ch

    @role(warps=1)
    @cute.jit
    def cons(self, ctx, *, ch: Consumer):
        return ch

    return {"prod": prod, "cons": cons}


# --------------------------------------------------------------------------- #
# Declaration and host metadata
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("cls", [Ring, Slots], ids=["ring", "slots"])
def test_empty_defaults_to_true(cls):
    assert cls(2, Threads, Threads).empty is True
    assert cls(2, Threads, Threads, empty=False).empty is False


@pytest.mark.parametrize("cls", [Ring, Slots], ids=["ring", "slots"])
@pytest.mark.parametrize("bad", [0, 1, None, "false"], ids=["zero", "one", "none", "str"])
def test_non_bool_empty_rejected(cls, bad):
    with pytest.raises(ValueError, match="empty must be a bool"):
        cls(2, Threads, Threads, empty=bad)


@pytest.mark.parametrize("cls", [Ring, Slots], ids=["ring", "slots"])
@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"producer": Tma(128), "consumer": Threads}, "empty=False needs"),
        ({"producer": CpAsync, "consumer": Threads}, "empty=False needs"),
        ({"producer": Threads, "consumer": Threads, "sync": "named"}, "empty=False needs"),
        (
            {"producer": Threads, "consumer": Threads, "external": "consumer", "override": {"empty_counts": 1}},
            "empty=False needs",
        ),
        ({"producer": Threads, "consumer": Threads, "override": {"empty_counts": 1}}, "no EMPTY counts or mask"),
        ({"producer": Threads, "consumer": Threads, "override": {"empty_mask": 1}}, "no EMPTY counts or mask"),
    ],
    ids=["tma", "cp_async", "named", "external_consumer", "empty_counts", "empty_mask"],
)
def test_invalid_one_way_declarations_rejected(cls, kwargs, match):
    with pytest.raises(ValueError, match=match):
        cls(2, empty=False, **kwargs)


@pytest.mark.parametrize("cls", [Ring, Slots], ids=["ring", "slots"])
@pytest.mark.parametrize("cluster", [CtaPair(), Cluster(2, 1)], ids=["cta_pair", "cluster_2x1"])
def test_one_way_rejects_multi_cta_clusters(cls, cluster):
    op = probe_kernel({"ch": lambda: cls(2, Threads, Threads, empty=False)}, _two_roles(), cluster=cluster)
    with pytest.raises(ProtocolError, match="single CTA"):
        op.describe()


@pytest.mark.parametrize("cls", [Ring, Slots], ids=["ring", "slots"])
def test_one_way_accepts_single_cta_and_allocates_only_full_barriers(cls):
    stages = 3

    def make(empty: bool):
        @role(warps=0)
        @cute.jit
        def prod(self, ctx, *, ch: Producer, after: Producer):
            return ch, after

        @role(warps=1)
        @cute.jit
        def cons(self, ctx, *, ch: Consumer, after: Consumer):
            return ch, after

        return probe_kernel(
            {
                "ch": lambda: cls(stages, Umma, Threads, empty=empty),
                "after": lambda: Ring(1, Threads, Threads),
            },
            {"prod": prod, "cons": cons},
            cluster=SingleCta(),
        )

    normal, one_way = make(True), make(False)
    normal_desc = normal.describe()
    one_way_desc = one_way.describe()

    normal_plan, normal_total = normal._barrier_plan()
    one_way_plan, one_way_total = one_way._barrier_plan()
    assert normal_total - one_way_total == stages
    assert normal_plan[0] == ("ch", 0, {0: [1, 1, 1, 32, 32, 32]})
    assert one_way_plan[0] == ("ch", 0, {0: [1, 1, 1]})

    assert one_way.ch.scope.full_counts == normal.ch.scope.full_counts == {0: [1, 1, 1]}
    assert one_way.ch.scope.empty_counts == {0: []}
    assert one_way.ch.scope.empty_targets == {}
    assert one_way.ch.scope.tail is False

    assert normal.barrier_offset("ch", "full") == one_way.barrier_offset("ch", "full") == 0
    assert normal.barrier_offset("ch", "empty") == stages * 8
    assert normal.barrier_offset("after", "full") == 2 * stages * 8
    assert one_way.barrier_offset("after", "full") == stages * 8
    with pytest.raises(ValueError, match="no EMPTY barrier"):
        one_way.barrier_offset("ch", "empty")

    assert "empty     32 x3" in normal_desc
    assert "empty     none (one-way)" in one_way_desc
    assert "full      1 x3" in one_way_desc
    assert "one-way" in one_way.describe(format="html")


# --------------------------------------------------------------------------- #
# Trace-time misuse and valid operations
# --------------------------------------------------------------------------- #


class _OneWayBase(WarpSpecialized):
    @cute.kernel
    def kernel(self, out: cute.Tensor, n: Int32):
        layouts = {"X": cute.make_layout((32, self.ch.n))} if self.smem_plan is not None else {}
        self.begin_roles(layouts=layouts)
        self.run_roles(SimpleNamespace(out=out, n=n))

    @cute.jit
    def __call__(self, out: cute.Tensor, n: Int32, stream):
        self.kernel(out, n).launch(**self.launch_config(grid=(1, 1, 1)), stream=stream)


class _Misuse(_OneWayBase):
    """Exercise one invalid operation on a one-way Ring or Slots channel."""

    def __init__(self, kind: str, mode: str):
        self.kind, self.mode = kind, mode
        self.smem_plan = SmemPlan()
        buf = self.smem_plan.buffer("X", Int32, align=128)
        cls = Ring if kind == "ring" else Slots
        self.ch = cls(2, Threads, Threads, buffer=buf, empty=False)
        self.other = cls(2, Threads, Threads)

    @role(warps=0)
    @cute.jit
    def prod(self, ctx, *, ch: Producer, other: Producer):
        mode = self.mode
        slot = cutlass.const_expr(None if self.kind == "ring" else 0)
        if cutlass.const_expr(mode == "prod_end_empty_barrier"):
            _ = ch.empty_barrier(0)
        elif cutlass.const_expr(mode == "try_acquire"):
            _ = ch.try_acquire(slot)
        elif cutlass.const_expr(mode == "acquire_token"):
            tok = other.try_acquire(slot)
            with other.produce(slot, token=tok):
                pass
            ch.acquire(slot, token=tok)
        elif cutlass.const_expr(mode == "tail"):
            ch.tail()
        elif cutlass.const_expr(mode == "prod_span"):
            ch.span(slot)
        elif cutlass.const_expr(mode == "prod_reuse_held_stage"):
            h0 = ch.acquire(slot)
            if cutlass.const_expr(self.kind == "ring"):
                h1 = ch.acquire()
                h2 = ch.acquire()
                h2.commit()
                h1.commit()
            else:
                h1 = ch.acquire(slot)
                h1.commit()
            h0.commit()
            return ch, other
        with ch.produce(slot) as h:
            if cutlass.const_expr(mode == "prod_handle_empty_barrier"):
                _ = h.empty_barrier
            elif cutlass.const_expr(mode == "prod_release"):
                h.release()
        with other.produce(slot):
            pass
        return ch, other

    @role(warps=1)
    @cute.jit
    def cons(self, ctx, *, ch: Consumer, other: Consumer):
        mode = self.mode
        slot = cutlass.const_expr(None if self.kind == "ring" else 0)
        if cutlass.const_expr(mode == "cons_end_empty_barrier"):
            _ = ch.empty_barrier(0)
        elif cutlass.const_expr(mode == "cons_span"):
            ch.span(slot)
        elif cutlass.const_expr(mode == "cons_reuse_held_stage"):
            h0 = ch.wait(slot)
            if cutlass.const_expr(self.kind == "ring"):
                h1 = ch.wait()
                h2 = ch.wait()
                h2.release()
                h1.release()
            else:
                h1 = ch.wait(slot)
                h1.release()
            h0.release()
            return ch, other
        h = ch.wait(slot)
        if cutlass.const_expr(mode == "cons_handle_empty_barrier"):
            _ = h.empty_barrier
            h.release()
        elif cutlass.const_expr(mode == "release_signal_false"):
            h.release(signal=False)
        elif cutlass.const_expr(mode == "unclosed_consumer"):
            pass
        elif cutlass.const_expr(mode == "double_release"):
            h.release()
            h.release()
        elif cutlass.const_expr(mode == "use_after_release"):
            h.release()
            _ = h.data
        elif cutlass.const_expr(mode == "cons_commit"):
            h.commit()
        else:
            h.release()
        with other.consume(slot):
            pass
        return ch, other


@pytest.mark.parametrize("kind", ["ring", "slots"])
@pytest.mark.parametrize(
    "mode, match",
    [
        ("prod_end_empty_barrier", "no EMPTY barrier"),
        ("cons_end_empty_barrier", "no EMPTY barrier"),
        ("prod_handle_empty_barrier", "no EMPTY barrier"),
        ("cons_handle_empty_barrier", "no EMPTY barrier"),
        ("try_acquire", "no EMPTY barrier"),
        ("acquire_token", "got a token of the other"),
        ("tail", "no EMPTY to wait for"),
        ("prod_span", r"span\(\) is not supported with empty=False"),
        ("cons_span", r"span\(\) is not supported with empty=False"),
        ("release_signal_false", r"release\(signal=False\) needs an EMPTY barrier"),
        ("unclosed_consumer", "never closed"),
        ("double_release", "closed twice"),
        ("use_after_release", "after its handle closed"),
        ("prod_reuse_held_stage", "reuses a one-way stage still held"),
        ("cons_reuse_held_stage", "reuses a one-way stage still held"),
        ("prod_release", "producer handles commit or retire"),
        ("cons_commit", "consumer handles release"),
    ],
)
def test_one_way_misuse_rejected(kind, mode, match):
    raises_protocol(match, lambda: _trace(_Misuse(kind, mode)))


class _ValidOps(_OneWayBase):
    """Positive controls: operations that remain valid on a one-way Ring or Slots."""

    def __init__(self, kind: str, mode: str):
        self.kind, self.mode = kind, mode
        self.smem_plan = SmemPlan()
        buf = self.smem_plan.buffer("X", Int32, align=128)
        cls = Ring if kind == "ring" else Slots
        self.ch = cls(2, Threads, Threads, buffer=buf, empty=False, release_fence="smem_async")

    @role(warps=0)
    @cute.jit
    def prod(self, ctx, *, ch: Producer):
        slot = cutlass.const_expr(None if self.kind == "ring" else 0)
        h = ch.acquire(slot)
        if cutlass.const_expr(self.mode == "commit_signal_false"):
            cute.arch.mbarrier_arrive(h.full_barrier)
            h.commit(signal=False)
        elif cutlass.const_expr(self.mode == "retire"):
            h.retire()
        else:
            h.commit()
        return ch

    @role(warps=1)
    @cute.jit
    def cons(self, ctx, *, ch: Consumer):
        slot = cutlass.const_expr(None if self.kind == "ring" else 0)
        if cutlass.const_expr(self.mode == "retire"):
            return ch
        if cutlass.const_expr(self.mode == "try_wait"):
            tok = ch.try_wait(slot)
            with ch.consume(slot, token=tok):
                pass
        elif cutlass.const_expr(self.mode == "peek"):
            _ = ch.peek(slot).view()
            with ch.consume(slot):
                pass
        elif cutlass.const_expr(self.mode == "consume_unread"):
            ch.consume_unread(slot)
        else:
            with ch.consume(slot) as h:
                _ = h.full_barrier
        return ch


@pytest.mark.parametrize("kind", ["ring", "slots"])
@pytest.mark.parametrize("mode", ["commit_signal_false", "retire", "try_wait", "peek", "consume_unread"])
def test_one_way_valid_operations_trace(kind, mode):
    _trace(_ValidOps(kind, mode))


class _PerSlotOneWay(_OneWayBase):
    """Per-instance bound Slots(..., empty=False) matching multi-instance chains."""

    def __init__(self):
        self.ch = Slots(2, Umma, Threads, empty=False, release_fence="tmem_load")

    @role(warps=0)
    @cute.jit
    def prod(self, ctx, *, ch: Producer):
        for s in cutlass.range_constexpr(2):
            with ch.produce(s):
                pass
        return ch

    @role(warps=[range(1, 2), range(2, 3)])
    @cute.jit
    def cons(self, ctx, *, ch: Consumer[Instance], inst: Instance):
        with ch.consume(inst):
            pass
        return ch


def test_per_slot_bound_one_way_slots_ptx(tmp_path):
    op = _PerSlotOneWay()
    assert "empty     none (one-way)" in op.describe()
    assert op._barrier_plan() == ([("ch", 0, {0: [1, 1]})], 2)
    ptx = compile_ptx(tmp_path, _compile_op, op)
    counts = _ptx_counts(ptx)
    assert counts["init"] == 1
    assert counts["commit"] == 2
    assert counts["wait"] == 2
    assert counts["arrive"] == 0
    assert counts["tmem_load"] == 2
    assert not check_tcgen05_sync(ptx, teardown_barrier=TMEM_TEARDOWN_BARRIER_ID)


class _ExternalProducerOneWay(_OneWayBase):
    """external='producer' + override={'full_counts': 1} with empty=False."""

    def __init__(self, kind: str):
        self.kind = kind
        cls = Ring if kind == "ring" else Slots
        self.ch = cls(2, Threads, Threads, external="producer", override={"full_counts": 1}, empty=False)

    @role(warps=0, raw=True)
    @cute.jit
    def raw_prod(self, ctx):
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive(self.barrier_ptr("ch"))

    @role(warps=1)
    @cute.jit
    def cons(self, ctx, *, ch: Consumer):
        slot = cutlass.const_expr(None if self.kind == "ring" else 0)
        with ch.consume(slot):
            pass
        return ch


@pytest.mark.parametrize("kind", ["ring", "slots"])
def test_external_producer_one_way(tmp_path, kind):
    op = _ExternalProducerOneWay(kind)
    assert "empty     none (one-way)" in op.describe()
    assert op._barrier_plan() == ([("ch", 0, {0: [1, 1]})], 2)
    with pytest.raises(ValueError, match="no EMPTY barrier"):
        op.barrier_offset("ch", "empty")
    ptx = compile_ptx(tmp_path, _compile_op, op)
    counts = _ptx_counts(ptx)
    # Only the raw producer's single arrive and the managed consumer's FULL wait remain.
    assert counts["init"] == 1
    assert counts["arrive"] == 1
    assert counts["wait"] == 1


# --------------------------------------------------------------------------- #
# Generated PTX comparisons: normal vs empty=False
# --------------------------------------------------------------------------- #


class _PairToy(_OneWayBase):
    """Minimal producer/consumer loop to compare normal and empty=False PTX directly."""

    def __init__(
        self,
        *,
        kind: str = "ring",
        stages: int = 3,
        prod=Umma,
        cons=Threads,
        empty: bool = True,
        release_fence=None,
        wait: str = "suspend",
        buffered: bool = False,
    ):
        self.kind = kind
        buf = None
        if buffered:
            self.smem_plan = SmemPlan()
            buf = self.smem_plan.buffer("X", Int32, align=128)
        cls = Ring if kind == "ring" else Slots
        self.ch = cls(stages, prod, cons, buffer=buf, empty=empty, release_fence=release_fence, wait=wait)

    @role(warps=0)
    @cute.jit
    def prod(self, ctx, *, ch: Producer):
        slot = cutlass.const_expr(None if self.kind == "ring" else 0)
        for _ in cutlass.range(ctx.n, unroll=1):
            with ch.produce(slot) as h:
                if cutlass.const_expr(self.smem_plan is not None):
                    h.data[cute.arch.lane_idx()] = Int32(1)
        return ch

    @role(warps=1)
    @cute.jit
    def cons(self, ctx, *, ch: Consumer):
        slot = cutlass.const_expr(None if self.kind == "ring" else 0)
        for _ in cutlass.range(ctx.n, unroll=1):
            with ch.consume(slot):
                pass
        return ch


@pytest.mark.parametrize(
    "kind, prod, cons",
    [
        ("ring", Threads, Threads),
        ("ring", Warps, Warps),
        ("ring", Umma, Threads),
        ("ring", Threads, Umma),
        ("slots", Umma, Threads),
        ("slots", Threads, Threads),
    ],
)
def test_ptx_normal_vs_one_way_drops_return_instructions(tmp_path, kind, prod, cons):
    normal_op = _PairToy(kind=kind, prod=prod, cons=cons, empty=True)
    one_way_op = _PairToy(kind=kind, prod=prod, cons=cons, empty=False)
    normal_ptx = compile_ptx(tmp_path / "normal", _compile_op, normal_op)
    one_way_ptx = compile_ptx(tmp_path / "one_way", _compile_op, one_way_op)

    assert normal_op._barrier_plan()[1] == 6
    assert one_way_op._barrier_plan()[1] == 3
    normal, one_way = _ptx_counts(normal_ptx), _ptx_counts(one_way_ptx)
    assert (normal["wait"], one_way["wait"]) == (2, 1)
    # Equal counts share one initialization loop; Umma contributes a single arrival.
    assert normal["init"] == (2 if Umma in (prod, cons) else 1)
    assert one_way["init"] == 1
    assert one_way["commit"] == int(prod is Umma)
    assert one_way["arrive"] == int(prod is not Umma)
    assert normal["commit"] - one_way["commit"] == int(cons is Umma)
    assert normal["arrive"] - one_way["arrive"] == int(cons is not Umma)
    assert not check_tcgen05_sync(one_way_ptx, teardown_barrier=TMEM_TEARDOWN_BARRIER_ID)


class _PerRoleConsumerToy(_OneWayBase):
    def __init__(self, *, empty: bool):
        self.ch = Ring(2, Umma, {"c0": Threads, "c1": Warps}, empty=empty)

    @role(warps=0)
    @cute.jit
    def prod(self, ctx, *, ch: Producer):
        for _ in cutlass.range(ctx.n, unroll=1):
            with ch.produce():
                pass
        return ch

    @role(warps=1)
    @cute.jit
    def c0(self, ctx, *, ch: Consumer):
        for _ in cutlass.range(ctx.n, unroll=1):
            with ch.consume():
                pass
        return ch

    @role(warps=2)
    @cute.jit
    def c1(self, ctx, *, ch: Consumer):
        for _ in cutlass.range(ctx.n, unroll=1):
            with ch.consume():
                pass
        return ch


def test_ptx_per_role_consumer_one_way_drops_all_returns(tmp_path):
    normal = _ptx_counts(compile_ptx(tmp_path / "normal", _compile_op, _PerRoleConsumerToy(empty=True)))
    one_way = _ptx_counts(compile_ptx(tmp_path / "one_way", _compile_op, _PerRoleConsumerToy(empty=False)))

    assert normal["init"] == 2 and normal["wait"] == 3 and normal["arrive"] == 2 and normal["commit"] == 1
    assert one_way["init"] == 1 and one_way["wait"] == 2 and one_way["arrive"] == 0 and one_way["commit"] == 1


@pytest.mark.parametrize(
    "kind, cons, fence",
    [
        ("ring", Threads, "tmem_load"),
        ("ring", Warps, "tmem_load"),
        ("slots", Threads, "tmem_load"),
        ("ring", Threads, "tmem_store"),
        ("ring", Threads, "smem_async"),
    ],
    ids=["ring_threads_tmem_load", "ring_warps_tmem_load", "slots_tmem_load", "ring_tmem_store", "ring_smem_async"],
)
def test_ptx_consumer_release_fence_still_emitted_without_return(tmp_path, kind, cons, fence):
    fenced_ptx = compile_ptx(
        tmp_path / "fenced", _compile_op, _PairToy(kind=kind, prod=Umma, cons=cons, empty=False, release_fence=fence)
    )
    unfenced_ptx = compile_ptx(
        tmp_path / "unfenced", _compile_op, _PairToy(kind=kind, prod=Umma, cons=cons, empty=False, release_fence=())
    )

    fenced = _ptx_counts(fenced_ptx)
    unfenced = _ptx_counts(unfenced_ptx)
    assert fenced[fence] == 1
    assert unfenced[fence] == 0
    for counts in (fenced, unfenced):
        assert counts["init"] == 1
        assert counts["commit"] == 1
        assert counts["wait"] == 1
        assert counts["arrive"] == 0
    assert not check_tcgen05_sync(fenced_ptx, teardown_barrier=TMEM_TEARDOWN_BARRIER_ID)


class _ConsumeUnreadOneWay(_OneWayBase):
    def __init__(self, *, peek: bool):
        self.peek = peek
        self.smem_plan = SmemPlan()
        buf = self.smem_plan.buffer("X", Int32, align=128)
        self.ch = Ring(2, Umma, Threads, buffer=buf, empty=False, release_fence="tmem_load")

    @role(warps=0)
    @cute.jit
    def prod(self, ctx, *, ch: Producer):
        for _ in cutlass.range(ctx.n, unroll=1):
            with ch.produce():
                pass
        return ch

    @role(warps=1)
    @cute.jit
    def cons(self, ctx, *, ch: Consumer):
        for _ in cutlass.range(ctx.n, unroll=1):
            if cutlass.const_expr(self.peek):
                _ = ch.peek().view()
            ch.consume_unread()
        return ch


def test_ptx_consume_unread_fence_elision_without_return(tmp_path):
    plain = _ptx_counts(compile_ptx(tmp_path / "plain", _compile_op, _ConsumeUnreadOneWay(peek=False)))
    peeked = _ptx_counts(compile_ptx(tmp_path / "peeked", _compile_op, _ConsumeUnreadOneWay(peek=True)))

    assert plain["tmem_load"] == 0 and plain["arrive"] == 0 and plain["wait"] == 1
    assert peeked["tmem_load"] == 1 and peeked["arrive"] == 0 and peeked["wait"] == 2


def test_ptx_derived_commit_fence_preserved_on_one_way(tmp_path):
    ptx = compile_ptx(tmp_path, _compile_op, _PairToy(prod=Threads, cons=Umma, empty=False, buffered=True))
    counts = _ptx_counts(ptx)
    assert counts["init"] == 1
    assert counts["smem_async"] == 1
    assert counts["arrive"] == 1
    assert counts["wait"] == 1
    assert counts["commit"] == 0
    assert not check_tcgen05_sync(ptx, teardown_barrier=TMEM_TEARDOWN_BARRIER_ID)


@pytest.mark.parametrize(
    "mode, expected_waits, has_timeout",
    [
        ("suspend", 1, True),
        ("spin", 2, False),
        ("spin_loop", 1, False),
    ],
)
def test_ptx_one_way_wait_modes(tmp_path, mode, expected_waits, has_timeout):
    ptx = compile_ptx(tmp_path, _compile_op, _PairToy(prod=Umma, cons=Threads, empty=False, wait=mode))
    counts = _ptx_counts(ptx)
    assert counts["init"] == 1
    assert counts["commit"] == 1
    assert counts["arrive"] == 0
    assert counts["wait"] == expected_waits
    wait_lines = [line for line in ptx.splitlines() if "mbarrier.try_wait" in line]
    assert all(("10000000" in line) is has_timeout for line in wait_lines)
