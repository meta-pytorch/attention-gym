"""Layer and PTX tests for one-way channels: ``Ring(..., empty=False)`` and ``Slots(..., empty=False)``.

Covers declarations, FULL-only barrier allocation, trace-time protocol checks and clustered
GPU runs with CTA-local and pair-multicast handoffs. Offline PTX comparisons check that removing
EMPTY drops the return wait and arrival but preserves the consumer's ``release_fence``.
Liveness, alias ordering and ``releases=`` have separate tests.
"""

import re
from types import SimpleNamespace

import pytest
import torch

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
    RoleConfig,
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
from attn_gym.warpdrive.ptx_check import check_cluster_arrivals, check_tcgen05_sync

ARCH = "sm_100a"


def _fake_out():
    return make_fake_compact_tensor(Int32, (1,), assumed_align=4)


def _trace(op: WarpSpecialized) -> None:
    """Run the CuTeDSL frontend and warpdrive protocol checks offline without a GPU."""
    cute.compile[cute.GPUArch(ARCH)].to_precompiled_mlir(op, _fake_out(), Int32(1), cute.runtime.make_fake_stream())


@jit_cache
def _compile_op(op: WarpSpecialized):
    return compile_tvm_ffi(op, _fake_out(), Int32(1), name=f"wd_one_way_{type(op).__name__.lower()}", gpu_arch=ARCH)


def _ptx_counts(directory, op: WarpSpecialized) -> dict[str, int]:
    """Compile fresh PTX and check thread synchronization before counting instructions."""
    ptx = compile_ptx(directory, _compile_op, op)
    assert not check_tcgen05_sync(ptx, teardown_barrier=TMEM_TEARDOWN_BARRIER_ID)
    return {
        "init": len(re.findall(r"\bmbarrier\.init\b", ptx)),
        "arrive": len(re.findall(r"\bmbarrier\.arrive\b", ptx)),
        "wait": len(re.findall(r"\bmbarrier\.try_wait\b", ptx)),
        "suspend": sum("mbarrier.try_wait" in line and "10000000" in line for line in ptx.splitlines()),
        "commit": len(re.findall(r"\btcgen05\.commit\b", ptx)),
        "tmem_load": len(re.findall(r"\btcgen05\.wait::ld\b", ptx)),
        "tmem_store": len(re.findall(r"\btcgen05\.wait::st\b", ptx)),
        "smem_async": len(re.findall(r"\bfence\.proxy\.async\b", ptx)),
    }


def _declaration(cls, producer, *, cluster, consumer=Threads, empty=False, prod_cta="all", cons_cta="all", **channel):
    """Use a second channel to check where the next barrier allocation starts."""

    @role(warps=0, cta=prod_cta)
    @cute.jit
    def prod(self, ctx, *, ch: Producer, after: Producer):
        return ch, after

    @role(warps=1, cta=cons_cta)
    @cute.jit
    def cons(self, ctx, *, ch: Consumer, after: Consumer):
        return ch, after

    return probe_kernel(
        {"ch": lambda: cls(3, producer, consumer, empty=empty, **channel), "after": lambda: Ring(1, Threads, Threads)},
        {"prod": prod, "cons": cons},
        cluster=cluster,
    )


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
        ({"producer": Tma(128)}, "empty=False needs"),
        ({"producer": CpAsync}, "empty=False needs"),
        ({"sync": "named"}, "empty=False needs"),
        ({"external": "consumer", "override": {"empty_counts": 1}}, "empty=False needs"),
        ({"override": {"empty_counts": 1}}, "no EMPTY counts or mask"),
        ({"override": {"empty_mask": 1}}, "no EMPTY counts or mask"),
    ],
    ids=["tma", "cp_async", "named", "external_consumer", "empty_counts", "empty_mask"],
)
def test_invalid_one_way_declarations_rejected(cls, kwargs, match):
    with pytest.raises(ValueError, match=match):
        cls(2, empty=False, **kwargs)


@pytest.mark.parametrize("cls", [Ring, Slots], ids=["ring", "slots"])
@pytest.mark.parametrize(
    "producer, consumer, prod_cta, cons_cta",
    [(Threads, Threads, "all", "leader"), (Threads, Warps, "leader", "all"), (Warps, Umma, "all", "leader")],
    ids=["join", "fan_out", "mma_reader"],
)
def test_one_way_rejects_cross_cta_thread_publications(cls, producer, consumer, prod_cta, cons_cta):
    placement = {"cluster": CtaPair(), "consumer": consumer, "prod_cta": prod_cta, "cons_cta": cons_cta}
    _declaration(cls, producer, empty=True, **placement).describe()
    with pytest.raises(ProtocolError, match="crosses CTAs.*empty=False"):
        _declaration(cls, producer, **placement).describe()


@pytest.mark.parametrize("cls, consumer", [(Ring, Threads), (Slots, Warps)])
@pytest.mark.parametrize("cluster", [CtaPair(), Cluster(2, 2, pair=True)], ids=lambda c: c.get_key())
def test_one_way_mma_publishes_to_each_pair_without_a_return(cls, consumer, cluster):
    op = _declaration(cls, Umma, cluster=cluster, prod_cta="leader", consumer=consumer)
    assert "empty     none (one-way)" in op.describe()
    scope = op.ch.scope
    assert scope.full_targets == {r: (r, r + 1) for r in range(0, cluster.size, 2)}
    assert scope.full_mask == (0b11 if cluster.size == 2 else {0: 0b0011, 2: 0b1100})
    assert not scope.empty_ctas and not scope.empty_targets and not scope.tail
    assert op.barrier_offset("after") == 3 * 8
    plan, total = op._barrier_plan()
    assert plan[0][2] == {r: [1] * 3 for r in range(cluster.size)}
    assert sum(count for _, count, _ in op._barrier_init_runs(plan)) == total
    with pytest.raises(ValueError, match="no EMPTY barrier"):
        op.barrier_offset("ch", "empty")


@pytest.mark.parametrize("override", [{"full_counts": 2}, {"full_mask": 1}])
def test_one_way_mma_requires_the_derived_multicast(override):
    with pytest.raises(ProtocolError, match="empty=False.*override"):
        _declaration(Ring, Umma, cluster=CtaPair(), prod_cta="leader", override=override).describe()


@pytest.mark.parametrize("cls", [Ring, Slots], ids=["ring", "slots"])
def test_clustered_one_way_rejects_a_commit_mask_override(cls):
    """The mask could reach a peer where nothing waits. One CTA has no peer."""
    override = {"full_mask": 0b11}
    leaders = {"prod_cta": "leader", "cons_cta": "leader"}
    with pytest.raises(ProtocolError, match="no full_mask override in a cluster"):
        _declaration(cls, Umma, cluster=CtaPair(), override=override, **leaders).describe()
    _declaration(cls, Umma, cluster=SingleCta(), override={"full_mask": 1}).describe()


@pytest.mark.parametrize("cls", [Ring, Slots], ids=["ring", "slots"])
@pytest.mark.parametrize(
    "producer, cluster, cta",
    [
        (Umma, SingleCta(), "all"),
        (Threads, CtaPair(), "all"),
        (Threads, CtaPair(), "leader"),
        (Umma, CtaPair(), "leader"),
        (Umma, Cluster(1, 2), "all"),
        (Umma, Cluster(2, 2, pair=True), "leader"),
    ],
    ids=["single", "threads", "leader_threads", "leader_umma", "umma_no_pair", "umma_pairs"],
)
def test_one_way_allocates_only_full_barriers(cls, producer, cluster, cta):
    """The next ring must start just after FULL on every rank, including idle peers."""
    placement = {"cluster": cluster, "prod_cta": cta, "cons_cta": cta}
    normal, one_way = (_declaration(cls, producer, empty=empty, **placement) for empty in (True, False))
    normal_desc, one_way_desc = normal.describe(), one_way.describe()
    stages = one_way.ch.n
    ranks = range(cluster.size)
    full = [1 if producer is Umma else 32] * stages
    scope = one_way.ch.scope
    assert not scope.pair and not scope.tail and not scope.empty_targets
    assert scope.full_mask == normal.ch.scope.full_mask
    assert scope.full_counts == normal.ch.scope.full_counts == {r: full for r in ranks}
    assert scope.empty_counts == {r: [] for r in ranks}

    normal_plan, normal_total = normal._barrier_plan()
    plan, total = one_way._barrier_plan()
    assert normal_plan[0] == ("ch", 0, {r: full + [32] * stages for r in ranks})
    assert plan[0] == ("ch", 0, scope.full_counts)
    assert sum(count for _, count, _ in one_way._barrier_init_runs(plan)) == total == normal_total - stages
    assert normal.barrier_offset("ch") == one_way.barrier_offset("ch") == 0
    assert normal.barrier_offset("ch", "empty") == one_way.barrier_offset("after") == stages * 8
    assert normal.barrier_offset("after") == 2 * stages * 8
    with pytest.raises(ValueError, match="no EMPTY barrier"):
        one_way.barrier_offset("ch", "empty")

    assert "empty     32 x3" in normal_desc
    assert "empty     none (one-way)" in one_way_desc
    assert f"full      {full[0]} x3" in one_way_desc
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


class _Operation(_OneWayBase):
    """Trace one operation. The second channel supplies a real, but foreign, acquire token."""

    def __init__(self, kind: str, mode: str):
        self.mode = mode
        self.smem_plan = SmemPlan()
        buf = self.smem_plan.buffer("X", Int32, align=128)
        cls = Ring if kind == "ring" else Slots
        self.slot = None if cls is Ring else 0
        self.ch = cls(2, Threads, Threads, buffer=buf, empty=False, release_fence="smem_async")
        self.lap = self.ch.n if cls is Ring else 1
        self.other = cls(2, Threads, Threads)

    @role(warps=0)
    @cute.jit
    def prod(self, ctx, *, ch: Producer, other: Producer):
        slot = self.slot
        match self.mode:
            case "prod_end_empty_barrier":
                _ = ch.empty_barrier(0)
            case "try_acquire":
                ch.try_acquire(slot)
            case "acquire_token":
                tok = other.try_acquire(slot)
                other.acquire(slot, token=tok).commit()
                ch.acquire(slot, token=tok)
            case "tail":
                ch.tail()
            case "prod_span":
                ch.span(slot)
            case "prod_reuse_held_stage":
                with ch.produce(slot):
                    for _ in cutlass.range_constexpr(self.lap):
                        ch.acquire(slot).commit()
            case "prod_handle_empty_barrier":
                _ = ch.acquire(slot).empty_barrier
            case "prod_release":
                ch.acquire(slot).release()
            case "commit_signal_false":
                h = ch.acquire(slot)
                cute.arch.mbarrier_arrive(h.full_barrier)
                h.commit(signal=False)
            case "retire":
                ch.acquire(slot).retire()
            case _:
                ch.acquire(slot).commit()
        other.acquire(slot).commit()
        return ch, other

    @role(warps=1)
    @cute.jit
    def cons(self, ctx, *, ch: Consumer, other: Consumer):
        slot = self.slot
        match self.mode:
            case "cons_end_empty_barrier":
                _ = ch.empty_barrier(0)
            case "cons_span":
                ch.span(slot)
            case "cons_reuse_held_stage":
                with ch.consume(slot):
                    for _ in cutlass.range_constexpr(self.lap):
                        ch.wait(slot).release()
            case "cons_handle_empty_barrier":
                _ = ch.wait(slot).empty_barrier
            case "release_signal_false":
                ch.wait(slot).release(signal=False)
            case "unclosed_consumer":
                ch.wait(slot)
            case "double_release":
                h = ch.wait(slot)
                h.release()
                h.release()
            case "use_after_release":
                h = ch.wait(slot)
                h.release()
                _ = h.data
            case "cons_commit":
                ch.wait(slot).commit()
            case "try_wait":
                ch.wait(slot, token=ch.try_wait(slot)).release()
            case "peek":
                _ = ch.peek(slot).view()
                ch.wait(slot).release()
            case "consume_unread":
                ch.consume_unread(slot)
            case "commit_signal_false":
                with ch.consume(slot) as h:
                    _ = h.full_barrier
            case "retire":
                pass
            case _:
                raise AssertionError(self.mode)
        other.wait(slot).release()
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
    raises_protocol(match, lambda: _trace(_Operation(kind, mode)))


@pytest.mark.parametrize("kind", ["ring", "slots"])
@pytest.mark.parametrize("mode", ["commit_signal_false", "retire", "try_wait", "peek", "consume_unread"])
def test_one_way_valid_operations_trace(kind, mode):
    _trace(_Operation(kind, mode))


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
    counts = _ptx_counts(tmp_path, op)
    assert counts["init"] == 1
    assert counts["commit"] == counts["wait"] == counts["tmem_load"] == 2
    assert counts["arrive"] == 0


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
    counts = _ptx_counts(tmp_path, op)
    # Only the raw producer's single arrive and the managed consumer's FULL wait remain.
    assert counts["init"] == counts["arrive"] == counts["wait"] == 1


class _PairToy(_OneWayBase):
    """Minimal producer/consumer loop to compare normal and empty=False PTX directly."""

    def __init__(
        self,
        *,
        kind: str = "ring",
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
        self.ch = cls(3, prod, cons, buffer=buf, empty=empty, release_fence=release_fence, wait=wait)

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
    normal = _ptx_counts(tmp_path / "normal", normal_op)
    one_way = _ptx_counts(tmp_path / "one_way", one_way_op)
    assert normal_op._barrier_plan()[1] == 6
    assert one_way_op._barrier_plan()[1] == 3
    assert (normal["wait"], one_way["wait"]) == (2, 1)
    # Equal counts share one initialization loop; Umma contributes a single arrival.
    assert normal["init"] == (2 if Umma in (prod, cons) else 1)
    assert one_way["init"] == 1
    assert one_way["commit"] == int(prod is Umma)
    assert one_way["arrive"] == int(prod is not Umma)
    assert normal["commit"] - one_way["commit"] == int(cons is Umma)
    assert normal["arrive"] - one_way["arrive"] == int(cons is not Umma)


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
    normal = _ptx_counts(tmp_path / "normal", _PerRoleConsumerToy(empty=True))
    one_way = _ptx_counts(tmp_path / "one_way", _PerRoleConsumerToy(empty=False))

    assert (normal["init"], one_way["init"]) == (2, 1)
    assert (normal["wait"], one_way["wait"]) == (3, 2)
    assert (normal["arrive"], one_way["arrive"]) == (2, 0)
    assert normal["commit"] == one_way["commit"] == 1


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
    for name, release, expected in (("unfenced", (), 0), ("fenced", fence, 1)):
        op = _PairToy(kind=kind, cons=cons, empty=False, release_fence=release)
        counts = _ptx_counts(tmp_path / name, op)
        assert counts[fence] == expected
        assert counts["init"] == counts["commit"] == counts["wait"] == 1
        assert counts["arrive"] == 0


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
    plain = _ptx_counts(tmp_path / "plain", _ConsumeUnreadOneWay(peek=False))
    peeked = _ptx_counts(tmp_path / "peeked", _ConsumeUnreadOneWay(peek=True))

    assert plain["tmem_load"] == 0 and plain["arrive"] == 0 and plain["wait"] == 1
    assert peeked["tmem_load"] == 1 and peeked["arrive"] == 0 and peeked["wait"] == 2


def test_ptx_derived_commit_fence_preserved_on_one_way(tmp_path):
    counts = _ptx_counts(tmp_path, _PairToy(prod=Threads, cons=Umma, empty=False, buffered=True))
    assert counts["init"] == counts["smem_async"] == counts["arrive"] == counts["wait"] == 1
    assert counts["commit"] == 0


@pytest.mark.parametrize(
    "mode, expected_waits, has_timeout",
    [
        ("suspend", 1, True),
        ("spin", 2, False),
        ("spin_loop", 1, False),
    ],
)
def test_ptx_one_way_wait_modes(tmp_path, mode, expected_waits, has_timeout):
    counts = _ptx_counts(tmp_path, _PairToy(empty=False, wait=mode))
    assert counts["init"] == counts["commit"] == 1
    assert counts["arrive"] == 0
    assert counts["wait"] == expected_waits
    assert counts["suspend"] == (expected_waits if has_timeout else 0)


# --------------------------------------------------------------------------- #
# One-way channels in a cluster
# --------------------------------------------------------------------------- #


class _ClusterReplies(WarpSpecialized):
    """In each CTA, ``fill`` writes a stage and ``drain`` sums it; ``reply`` orders the refill.

    With a leader-only counter, ``note`` stays local and ``join`` crosses CTAs. With a counter
    in each CTA, ``note`` multicasts, ``note_free`` joins both replies, and ``join`` stays local.
    """

    exit_release = False

    def __init__(self, cls, cluster, *, multicast=False, raw_note=False):
        self.cluster = cluster
        self.raw_note = raw_note
        if multicast:
            self.roles = {"count": RoleConfig(3)}
        self.smem_plan = SmemPlan()
        x = self.smem_plan.buffer("X", Int32)
        self.slot = None if cls is Ring else 0
        self.data = cls(1, Threads, Threads, buffer=x, empty=False, release_fence="smem_async")
        self.reply = cls(1, Threads, Threads, empty=False)
        self.note = cls(1, Umma, Threads, empty=False)
        self.note_free = cls(1, Threads, Umma, empty=multicast)
        self.join = Ring(2, Threads, Threads)

    @role(warps=0)
    @cute.jit
    def fill(self, ctx, *, data: Producer, reply: Consumer):
        rank = self.cluster.rank()
        for i in cutlass.range(ctx.n, unroll=1):
            with data.produce(self.slot) as h:
                h.view(write=True)[cute.arch.lane_idx()] = i + 1 + rank
            with reply.consume(self.slot):
                pass
        return data, reply

    @role(warps=1)
    @cute.jit
    def drain(self, ctx, *, data: Consumer, reply: Producer, join: Producer):
        total = Int32(0)
        for _ in cutlass.range(ctx.n, unroll=1):
            with data.consume(self.slot) as h:
                x = h.view(read=True)
                for lane in cutlass.range_constexpr(32):
                    total += x[lane]
            if cutlass.const_expr(self.slot is None):
                reply.acquire().commit(releases=data)
            else:
                reply.acquire(self.slot).commit()
            join.acquire().commit()
        self._write(ctx, 0, total)
        return data, reply, join

    @role(warps=2, cta="leader")
    @cute.jit
    def mma(self, ctx, *, note: Producer, note_free: Consumer):
        for _ in cutlass.range(ctx.n, unroll=1):
            note.acquire(self.slot).commit(signal=not self.raw_note)
            note_free.wait(self.slot).release()
        return note, note_free

    @role(warps=3, cta="leader")
    @cute.jit
    def count(self, ctx, *, note: Consumer, note_free: Producer, join: Consumer):
        seen = Int32(0)
        for _ in cutlass.range(ctx.n, unroll=1):
            note.wait(self.slot).release()
            note_free.acquire(self.slot).commit()
            with join.consume():
                seen += 1
        self._write(ctx, 1, seen)
        return note, note_free, join

    @cute.jit
    def _write(self, ctx, row, value):
        index = 2 * cute.arch.block_idx()[0] + row
        if cute.arch.lane_idx() == 0:
            ctx.out[index] = value

    @cute.kernel
    def kernel(self, out: cute.Tensor, n: Int32):
        self.begin_roles(layouts={"X": cute.make_layout((32, 1))})
        self.run_roles(SimpleNamespace(out=out, n=n))

    @cute.jit
    def __call__(self, out: cute.Tensor, n: Int32, stream):
        self.kernel(out, n).launch(**self.launch_config(grid=(3 * self.cluster.size, 1, 1)), stream=stream)


@jit_cache
def _compile_replies(op: WarpSpecialized):
    out = make_fake_compact_tensor(Int32, (cute.sym_int(),), assumed_align=4)
    return compile_tvm_ffi(op, out, Int32(1), name=f"warpdrive_replies_{op.cluster.get_key()}")


def test_one_way_mma_rejects_raw_multicast():
    op = _ClusterReplies(Ring, CtaPair(), multicast=True, raw_note=True)
    raises_protocol("managed Umma commit", lambda: _compile_replies(op))


@pytest.mark.parametrize("cls", [Ring, Slots], ids=["ring", "slots"])
def test_clustered_one_way_signals_only_its_own_cta(tmp_path, cls):
    op = _ClusterReplies(cls, CtaPair())
    ptx = compile_ptx(tmp_path, _compile_replies, op)
    assert not check_tcgen05_sync(ptx, teardown_barrier=TMEM_TEARDOWN_BARRIER_ID)
    assert not check_cluster_arrivals(ptx)
    assert op.checks().liveness == "unverified"
    # data, reply, note_free and half of join's release arrive in this CTA; join's commit and the
    # other half of its release may arrive in the peer.
    assert len(re.findall(r"\bmbarrier\.arrive\.shared\.b64", ptx)) == 4
    assert len(re.findall(r"\bmbarrier\.arrive\.shared::cluster\.b64", ptx)) == 2
    assert op.note.scope.full_mask == 0b1  # note's commit reaches only the leader


@pytest.mark.parametrize("cls", [Ring, Slots], ids=["ring", "slots"])
@pytest.mark.parametrize(
    "cluster, multicast",
    [
        (CtaPair(), False),
        (Cluster(1, 2), False),
        (Cluster(2, 2, pair=True), False),
        (CtaPair(), True),
        (Cluster(2, 2, pair=True), True),
    ],
    ids=["pair", "independent", "two_pairs", "multicast", "two_multicasts"],
)
def test_clustered_one_way_runs(requires_blackwell, cls, cluster, multicast):
    """Back-to-back launches with even, odd and zero trip counts, so both final phases occur."""
    op = _ClusterReplies(cls, cluster, multicast=multicast)
    fn = _compile_replies(op)
    assert not op.note.scope.tail and op.note_free.scope.tail == multicast
    trips = [0, 1, 2, 3, 64, 257] * 10
    outs = torch.full((len(trips), 3 * cluster.size * 2), -1, device="cuda", dtype=torch.int32)
    for out, n in zip(outs, trips):
        fn(out, n)
    got = outs.cpu().view(len(trips), 3, cluster.size, 2)
    n = torch.tensor(trips)[:, None, None]
    want = 32 * (n * (n + 1) // 2 + n * torch.arange(cluster.size))
    assert (got[..., 0] == want).all()
    counters = cluster.ctas("all" if multicast else "leader")
    assert (got[:, :, list(counters), 1] == n).all()
