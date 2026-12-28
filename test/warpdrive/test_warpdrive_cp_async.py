"""``CpAsync`` producers: one hardware arrival per thread once its ``cp.async`` copies land."""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("cutlass.cute")

import cutlass
from cuda.bindings import driver as cuda
from cutlass import cute
from kernel_ptx import compile_ptx
from protocol_probe import compile_probe

from attn_gym.warpdrive import (
    Consumer,
    CpAsync,
    CtaPair,
    Instance,
    Local,
    Producer,
    Ring,
    RoleConfig,
    Sharing,
    Slots,
    SmemPlan,
    Threads,
    Umma,
    Warps,
    WarpSpecialized,
    role,
)
from attn_gym.warpdrive.cache import compile_tvm_ffi, jit_cache, make_fake_compact_tensor
from attn_gym.warpdrive.protocol import ProtocolError
from attn_gym.warpdrive.ptx_check import check_cp_async_handoffs

WORDS = 1024  # per stage: 16 copies by each of 64 threads
STAGES = 2


class CopyToy(WarpSpecialized):
    """Two producer warps copy one row of ``src`` into each stage; two consumer warps compare it.

    Only the hardware arrival orders the copies before the readers. The rows differ, so a stage
    published before its last copy landed shows the row two epochs back.
    """

    def __init__(
        self,
        producer=CpAsync,
        *,
        annotate=False,
        reader="threads",
        sharing=Sharing.JOIN,
        cluster=None,
        consumer_cta="all",
    ):
        if cluster is not None:
            self.cluster = cluster
        self.annotate, self.reader = annotate, reader
        rotates = sharing is Sharing.ROUND_ROBIN
        self.roles = {
            "load": RoleConfig(warps=[range(1), range(1, 2)] if rotates else range(2)),
            "check": RoleConfig(warps=range(2, 4), cta=consumer_cta),
        }
        self.smem_plan = SmemPlan()
        self.ring = Ring(
            STAGES, producer, Warps, buffer=self.smem_plan.buffer("Rows", cutlass.Int32), producer_sharing=sharing
        )

    @cute.jit
    def fill(self, ctx, h, epoch, tid, threads: cutlass.Constexpr[int]):
        atom = cute.make_copy_atom(cute.nvgpu.cpasync.CopyG2SOp(), cutlass.Int32, num_bits_per_copy=32)
        dst = h.view(write=True) if cutlass.const_expr(self.annotate) else h.data
        if cutlass.const_expr(self.reader == "producer"):
            h.access(read=True, by="tma")
        for i in cutlass.range_constexpr(WORDS // threads):
            at = (tid + threads * i,)
            cute.copy(atom, cute.local_tile(ctx.src[epoch, None], (1,), at), cute.local_tile(dst, (1,), at))

    @role(warps=range(2))
    @cute.jit
    def load(self, ctx, *, ring: Producer, turn: Instance, me: Local):
        members = cutlass.const_expr(2 if self.ring.producer_sharing is Sharing.ROUND_ROBIN else 1)
        for epoch in cutlass.range(turn, ctx.n, members, unroll=1):
            with ring.produce() as h:
                self.fill(ctx, h, epoch, me.tid, 64 // members)
        return ring

    @role(warps=range(2, 4))
    @cute.jit
    def check(self, ctx, *, ring: Consumer, me: Local):
        bad = cutlass.Int32(0)
        if cutlass.const_expr(self.reader == "preview"):
            ring.peek().access(read=True, by="umma")
        for epoch in cutlass.range(ctx.n, unroll=1):
            with ring.consume() as h:
                if cutlass.const_expr(self.reader in ("umma", "tma")):
                    h.access(read=True, by=self.reader)
                for i in cutlass.range_constexpr(WORDS // 64):
                    if h.data[me.tid + 64 * i] != ctx.src[epoch, me.tid + 64 * i]:
                        bad += 1
        ctx.bad[me.tid] = bad
        return ring

    @cute.jit
    def __call__(self, src: cute.Tensor, bad: cute.Tensor, n: cutlass.Int32, stream: cuda.CUstream):
        self.kernel(src, bad, n).launch(**self.launch_config(grid=(1, 1, 1)), stream=stream)

    @cute.kernel
    def kernel(self, src: cute.Tensor, bad: cute.Tensor, n: cutlass.Int32):
        self.begin_roles(layouts={"Rows": cute.make_layout((WORDS, STAGES))})
        self.run_roles(SimpleNamespace(src=src, bad=bad, n=n))


@jit_cache
def compile_toy(op):
    ints = [make_fake_compact_tensor(cutlass.Int32, shape) for shape in ((cute.sym_int(), WORDS), (64,))]
    return compile_tvm_ffi(op, *ints, cutlass.Int32(1), name="wd_cp_async_toy")


@pytest.mark.parametrize("sharing, arrivals", [(Sharing.JOIN, 64), (Sharing.ROUND_ROBIN, 32)])
def test_copies_land_before_the_stage_is_read(requires_blackwell, tmp_path, sharing, arrivals):
    op = CopyToy(sharing=sharing)
    assert "signal    CpAsync -> Warps" in op.describe()
    assert op.ring.scope.full_counts == {0: [arrivals] * STAGES}
    ptx = compile_ptx(tmp_path, compile_toy, op)
    assert not check_cp_async_handoffs(ptx)
    assert "cp.async.mbarrier.arrive.noinc" in ptx and "cp.async.wait" not in ptx  # the producers never wait
    kernel = compile_toy(op)
    for n in (0, 1, 2, 3, 64):
        src = torch.randint(1 << 30, (max(n, 1), WORDS), device="cuda", dtype=torch.int32)
        bad = torch.full((64,), -1, device="cuda", dtype=torch.int32)
        kernel(src, bad, n)
        torch.cuda.synchronize()
        assert bad.tolist() == [0] * 64, n


@pytest.mark.parametrize(
    "channel, match",
    [
        ({"producer": CpAsync, "consumer": Umma}, r"CpAsync -> Umma is not supported.*P20"),
        ({"producer": CpAsync, "consumer": {"mma": Umma, "cuda": Threads}}, r"CpAsync -> Umma is not supported"),
        ({"producer": Threads, "consumer": CpAsync}, "CpAsync is a producer mechanism"),
        ({"producer": CpAsync, "consumer": {"a": Threads, "b": CpAsync}}, "CpAsync is a producer mechanism"),
        ({"producer": CpAsync, "commit_fence": "smem_async"}, "a commit fence could not cover them"),
        ({"producer": CpAsync, "sync": "named"}, "both sides must be Threads"),
    ],
    ids=["umma", "per-role-umma", "consumer", "per-role-consumer", "commit-fence", "named"],
)
def test_rejected_channels(channel, match):
    with pytest.raises(ValueError, match=match):
        Ring(2, **channel)


def test_readers_share_the_producers_cta():
    """A pair's lanes signal their own CTA only, so a leader reading both would start on half the copies."""
    with pytest.raises(ProtocolError, match="must run in the same CTAs"):
        CopyToy(cluster=CtaPair(), consumer_cta="leader").describe()
    counts = CopyToy(cluster=CtaPair())
    counts.describe()
    assert counts.ring.scope.full_counts == {0: [64] * STAGES, 1: [64] * STAGES}


def test_an_ordinary_commit_does_not_wait_for_the_copies(tmp_path):
    ptx = compile_ptx(tmp_path, compile_toy, CopyToy(producer=Threads))
    assert "cp-async" in {f.rule for f in check_cp_async_handoffs(ptx)}


@pytest.mark.parametrize("producer", [Threads, Warps])
def test_a_stored_stage_may_precede_a_copied_one(tmp_path, producer):
    """GDN's gate warp in small: a role commits stores, then copies. Either ordinary commit hands them over."""
    assert not check_cp_async_handoffs(compile_ptx(tmp_path, compile_probe, StoreThenCopy(producer)))


def test_stage_takes_no_annotated_store():
    with pytest.raises(ProtocolError, match="write by threads annotated on ring.*cp.async copies only"):
        compile_toy.__wrapped__(CopyToy(annotate=True))


@pytest.mark.parametrize("reader", ["umma", "tma", "preview", "producer"])
def test_stage_has_no_async_proxy_reader(reader):
    """Declared readers are threads, but an annotation shows that the data goes to an MMA or a TMA store."""
    with pytest.raises(ProtocolError, match="read by (umma|tma) annotated on .*ring.*P20"):
        compile_toy.__wrapped__(CopyToy(reader=reader))


class Relay(WarpSpecialized):
    """``writer`` stores X; ``relay`` waits for it, then hands Z to ``sink``, which stores Y over X."""

    def __init__(self, producer):
        self.smem_plan = SmemPlan()
        x = self.smem_plan.buffer("X", cutlass.Int32)
        self.x = Slots(1, Threads, Threads, buffer=x)
        self.z = Ring(1, producer, Threads)
        self.y = Slots(1, Threads, Threads, buffer=self.smem_plan.buffer("Y", cutlass.Int32, overlaps=x))

    @role(warps=0)
    @cute.jit
    def writer(self, ctx, *, x: Producer):
        with x.produce(0) as h:
            h.access(write=True)
        return x

    @role(warps=1)
    @cute.jit
    def relay(self, ctx, *, x: Consumer, z: Producer):
        with x.consume(0):
            pass
        with z.produce():
            pass
        return x, z

    @role(warps=2)
    @cute.jit
    def sink(self, ctx, *, z: Consumer, y: Producer):
        with z.consume():
            pass
        with y.produce(0) as h:
            h.access(write=True)
        return z, y

    @role(warps=3)
    @cute.jit
    def last(self, ctx, *, y: Consumer):
        with y.consume(0) as h:
            h.access(read=True)
        return y

    @cute.jit
    def __call__(self, unused: cute.Tensor, n: cutlass.Int32, stream: cuda.CUstream):
        self.kernel().launch(**self.launch_config(grid=(1, 1, 1)), stream=stream)

    @cute.kernel
    def kernel(self):
        self.begin_roles(layouts={name: cute.make_layout((32, 1)) for name in "XY"})
        self.run_roles(SimpleNamespace())


@pytest.mark.parametrize("producer", [Threads, Warps])
def test_ordinary_commit_relays_what_the_thread_waited_for(producer):
    compile_probe(Relay(producer, alias_check="strict"))


def test_hardware_arrival_relays_nothing():
    """It waits for the thread's own copies only, so it cannot order Y after X."""
    with pytest.raises(ProtocolError, match="no channel path orders them"):
        compile_probe(Relay(CpAsync, alias_check="strict"))


class ReusedStage(WarpSpecialized):
    """``first`` writes X in epoch 0 and ``second`` reads the overlapping Y in epoch 1. Only the producer's
    commit between the epochs connects them, unless ``first`` tells ``second`` through ``go``."""

    def __init__(self, producer, rendezvous=False):
        self.rendezvous = rendezvous
        self.go = Ring(1, Threads, Threads)
        self.smem_plan = SmemPlan()
        x = self.smem_plan.buffer("X", cutlass.Int32)
        self.ring = Ring(
            1,
            producer,
            Threads,
            consumer_roles=("first", "second"),
            consumer_sharing=Sharing.EXCLUSIVE,
            buffer={"X": x, "Y": self.smem_plan.buffer("Y", cutlass.Int32, overlaps=x)},
        )

    @role(warps=0)
    @cute.jit
    def fill(self, ctx, *, ring: Producer):
        for _ in cutlass.range_constexpr(2):
            with ring.produce():
                pass
        return ring

    @role(warps=1)
    @cute.jit
    def first(self, ctx, *, ring: Consumer, go: Producer):
        if cutlass.const_expr(not self.rendezvous):
            with go.produce():
                pass
        with ring.consume() as h:
            h.access("X", write=True)
        if cutlass.const_expr(self.rendezvous):
            with go.produce():
                pass
        ring.skip(1)
        return ring, go

    @role(warps=2)
    @cute.jit
    def second(self, ctx, *, ring: Consumer, go: Consumer):
        with go.consume():
            pass
        ring.skip(1)
        with ring.consume() as h:
            h.access("Y", read=True)
        return ring, go

    @cute.jit
    def __call__(self, unused: cute.Tensor, n: cutlass.Int32, stream: cuda.CUstream):
        self.kernel().launch(**self.launch_config(grid=(1, 1, 1)), stream=stream)

    @cute.kernel
    def kernel(self):
        self.begin_roles(layouts={name: cute.make_layout((32, 1)) for name in "XY"})
        self.run_roles(SimpleNamespace())


def test_stage_reuse_does_not_order_exclusive_consumers():
    compile_probe(ReusedStage(Threads, alias_check="strict"))
    compile_probe(ReusedStage(CpAsync, rendezvous=True, alias_check="strict"))
    with pytest.raises(ProtocolError, match="no channel path orders them"):
        compile_probe(ReusedStage(CpAsync, alias_check="strict"))


class LateOverwrite(WarpSpecialized):
    """``early`` writes Y, then ``late`` waits for its commit and writes X over Y. The unrelated ring
    ``other`` has commits and waits that the trace cannot pair."""

    def __init__(self, producer):
        self.smem_plan = SmemPlan()
        x = self.smem_plan.buffer("X", cutlass.Int32)
        self.x = Slots(1, Threads, Threads, buffer=x)
        self.y = Slots(1, Threads, Threads, buffer=self.smem_plan.buffer("Y", cutlass.Int32, overlaps=x))
        self.z = Ring(1, producer, Threads)
        self.other = Ring(2, Threads, Threads)
        self.start = Ring(1, Threads, Threads)

    @role(warps=0)
    @cute.jit
    def late(self, ctx, *, x: Producer, z: Consumer, other: Producer, start: Producer):
        with other.produce():
            pass
        with start.produce():
            pass
        with z.consume():
            pass
        with x.produce(0) as h:
            h.access(write=True)
        for _ in cutlass.range(ctx.n, unroll=1):
            with other.produce():
                pass
        return x, z, other, start

    @role(warps=1)
    @cute.jit
    def early(self, ctx, *, y: Producer, z: Producer, other: Consumer, start: Consumer):
        with other.consume():
            pass
        with start.consume():
            pass
        with y.produce(0) as h:
            h.access(write=True)
        with z.produce():
            pass
        with other.consume():
            pass
        return y, z, other, start

    @role(warps=2)
    @cute.jit
    def sink(self, ctx, *, x: Consumer, y: Consumer):
        with x.consume(0):
            pass
        with y.consume(0):
            pass
        return x, y

    @cute.jit
    def __call__(self, unused: cute.Tensor, n: cutlass.Int32, stream: cuda.CUstream):
        self.kernel(n).launch(**self.launch_config(grid=(1, 1, 1)), stream=stream)

    @cute.kernel
    def kernel(self, n: cutlass.Int32):
        self.begin_roles(layouts={name: cute.make_layout((32, 1)) for name in "XY"})
        self.run_roles(SimpleNamespace(n=n))


def test_hardware_arrival_still_rules_out_the_reverse_order():
    """It publishes nothing but its waiter runs later, so no guessed epoch of ``other`` can put X before Y
    and turn the hazard into an unverified pair."""
    compile_probe(LateOverwrite(Threads, alias_check="strict"))
    with pytest.raises(ProtocolError, match="no channel path orders them"):
        compile_probe(LateOverwrite(CpAsync, alias_check="strict"))


class StoreThenCopy(WarpSpecialized):
    def __init__(self, producer):
        self.smem_plan = SmemPlan()
        self.stored = Ring(2, producer, Threads, buffer=self.smem_plan.buffer("Stored", cutlass.Int32))
        self.copied = Ring(2, CpAsync, Threads, buffer=self.smem_plan.buffer("Copied", cutlass.Int32))

    @role(warps=0)
    @cute.jit
    def load(self, ctx, *, stored: Producer, copied: Producer, me: Local):
        atom = cute.make_copy_atom(cute.nvgpu.cpasync.CopyG2SOp(), cutlass.Int32, num_bits_per_copy=32)
        for _ in cutlass.range(ctx.n, unroll=1):
            with stored.produce() as h:
                h.view(write=True)[me.lane] = me.lane
            with copied.produce() as h:
                cute.copy(atom, cute.local_tile(ctx.src, (1,), (0,)), cute.local_tile(h.data, (1,), (me.lane,)))
        return stored, copied

    @role(warps=1)
    @cute.jit
    def read(self, ctx, *, stored: Consumer, copied: Consumer):
        for _ in cutlass.range(ctx.n, unroll=1):
            with stored.consume():
                pass
            with copied.consume():
                pass
        return stored, copied

    @cute.jit
    def __call__(self, src: cute.Tensor, n: cutlass.Int32, stream: cuda.CUstream):
        self.kernel(src, n).launch(**self.launch_config(grid=(1, 1, 1)), stream=stream)

    @cute.kernel
    def kernel(self, src: cute.Tensor, n: cutlass.Int32):
        self.begin_roles(layouts={name: cute.make_layout((32, 2)) for name in ("Stored", "Copied")})
        self.run_roles(SimpleNamespace(src=src, n=n))
