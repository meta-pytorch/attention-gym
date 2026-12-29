"""CPU replay of managed signal sites against barrier initialization and Lean."""

import inspect
import shutil
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager

import pytest

pytest.importorskip("cutlass.cute")

from cutlass import cute
from probe_kernels import probe_kernel
from test_warpdrive_per_role import JointGemm

from attn_gym.warpdrive import (
    Cluster,
    ClusterLaunchControl,
    Consumer,
    CpAsync,
    Instance,
    Producer,
    Ring,
    Sharing,
    Slots,
    Threads,
    Tma,
    Warps,
    WarpSpecialized,
    channels,
    role,
)
from attn_gym.warpdrive.examples.persistent_gemm import PersistentGemm
from attn_gym.warpdrive.kernel import RoleInstance
from formal.warpdrive.experiments.lean_certificate import PACKAGE, check_module

MODEL = "Warpdrive.Arrival.Proof"


@role(warps=0, regs=32)
@cute.jit
def _producer(self, ch: Producer):
    return ch


@role(warps=[range(6, 8), range(3, 4)], regs=32)
@cute.jit
def _bound(self, ch: Consumer[Instance]):
    return ch


@role(warps=[range(5, 7), range(1, 3)], regs=32)
@cute.jit
def _owners(self, ch: Consumer):
    return ch


def kernels() -> Iterator[WarpSpecialized]:
    yield JointGemm()
    for cluster in (Cluster(), Cluster(2, 2), Cluster(4, 2, pair=True)):
        yield PersistentGemm(cluster=cluster, schedule=ClusterLaunchControl())
    for producer in (Threads, CpAsync):
        yield probe_kernel({"ch": lambda producer=producer: Slots(2, producer, Warps)}, {"p": _producer, "c": _bound})
    yield probe_kernel(
        {"ch": lambda: Ring(1, Tma(96, multicast="n"), Warps)},
        {"p": _producer, "c": _owners},
        cluster=Cluster(2, 3),
    )
    for sharing in (Sharing.ROUND_ROBIN, Sharing.EXCLUSIVE):
        yield probe_kernel(
            {"ch": lambda sharing=sharing: Ring(2, Threads, Warps, consumer_roles=("c",), consumer_sharing=sharing)},
            {"p": _producer, "c": _owners},
        )


class Host:
    """Run one Python invocation per warp. Only device instructions and fences are stubbed."""

    rank = 0
    lanes = 32

    def __init__(self, patch: pytest.MonkeyPatch):
        self.paid: Counter[tuple[int, int]] = Counter()
        patch.setattr(channels, "cluster_rank", lambda: self.rank)
        patch.setattr(cute.arch, "block_idx_in_cluster", lambda: self.rank)
        patch.setattr(cute.arch, "make_warp_uniform", lambda x: x)
        patch.setattr(cute.arch, "sync_warp", lambda: None)
        patch.setattr(channels, "before_sync", lambda *_: None)
        patch.setattr(channels, "_arm_if", inspect.unwrap(channels._arm_if))
        patch.setattr(cute.arch, "elect_one", self.elect_one)
        patch.setattr(cute.arch, "mbarrier_arrive", self.arrive)
        patch.setattr(cute.arch, "cp_async_mbarrier_arrive_noinc", self.arrive)
        patch.setattr(channels, "mbarrier_arrive", self.arrive)
        patch.setattr(channels, "_arrive_local_or_remote", self.arrive)
        patch.setattr(cute.arch, "mbarrier_arrive_and_expect_tx", lambda bar, tx, dst=None: self.arrive(bar, dst))
        patch.setattr(cute.nvgpu.tcgen05, "commit", self.commit)

    @contextmanager
    def elect_one(self) -> Iterator[None]:
        self.lanes = 1
        try:
            yield
        finally:
            self.lanes = 32

    def arrive(self, bar: int, dst: int | None = None, *, scope=None) -> None:
        self.paid[self.rank if dst is None else dst, bar] += self.lanes

    def commit(self, bar: int, mask: int | None = None, group=None) -> None:
        if mask is None:
            self.arrive(bar)
        else:
            for dst in range(mask.bit_length()):
                if mask & (1 << dst):
                    self.arrive(bar, dst)


def owners(ch: channels.Channel, side: str, j: int) -> Iterator[tuple[RoleInstance, RoleInstance]]:
    """Pair the count representative with the owner of epoch j, keeping JOIN seats fixed."""
    bound = [r for r, slot in ch.bound(side) if slot in (None, j)]
    if ch.sharing(side) is Sharing.EXCLUSIVE:
        yield bound[0], bound[j % len(bound)]  # one legal exclusive schedule
        return
    turns = {}
    for r in bound:
        start, stride = ch.epoch_walk(side, r)
        if stride == 1:
            yield r, r
        else:
            turns[start] = r
    if turns:
        yield turns[0], turns[j % len(turns)]


def lean_role(ch: channels.Channel, side: str, r: RoleInstance) -> str:
    mech = ch.mechanism(side, r.role)
    kind = "tma" if isinstance(mech, Tma) else mech.__name__.lower()
    return f"⟨.{kind}, ⟨{r.first_warp}, {r.num_warps}⟩⟩"


def replay(op: WarpSpecialized, host: Host) -> Iterator[str]:
    op._collect()
    plan, _ = op._barrier_plan()
    init = {
        (rank, addr): count
        for begin, length, counts in op._barrier_init_runs(plan)
        for rank, count in counts.items()
        for addr in range(begin, begin + length)
    }
    for name, base, _ in plan:
        ch = op._ws_chans[name]
        for side, cls, offset in (("producer", channels.ProducerEnd, 0), ("consumer", channels.ConsumerEnd, ch.n)):
            waiters = ch.consumers if side == "producer" else ch.producers
            for j in range(ch.n):
                bar = base + offset + j
                paid = Counter()
                sites = []
                for initial, r in owners(ch, side, j):
                    end = cls(ch, base, {}, None, None, None, r.cta, role=r.role)
                    mech = ch.mechanism(side, r.role)
                    for src, targets in end.targets.items():
                        host.rank = src
                        host.paid.clear()
                        for _ in r.warps:
                            if isinstance(mech, Tma):
                                end._arm(end._full(j), ch.scope.tx)
                            end._signal(j, fenced=False)  # TMA commit must not pay a second ticket
                        assert set(host.paid) == {(d, bar) for d in targets}, (name, side, src, j)
                        paid.update(host.paid)
                        sites.append(f"⟨{lean_role(ch, side, initial)}, {lean_role(ch, side, r)}, {list(targets)}⟩")
                active = sorted({d for r, slot in waiters if slot in (None, j) for d in op.cluster.ctas(r.cta)})
                assert paid == {(d, bar): init[d, bar] for d in active}, (name, side, j)
                counts = [init[d, bar] for d in active]
                roster = f"[{', '.join(sites)}]"
                yield f"""
                    example : ∀ s ∈ {roster}, Admitted {op.cluster.size} s := by
                      simp [List.forall_mem_cons]
                      repeat' first | apply And.intro | constructor <;> decide
                    #guard let xs : List Site := {roster};
                      {active}.map (programmed xs) == {counts} &&
                      {active}.map (arrivals {op.cluster.size} xs).count == {counts}
                """


def test_managed_arrival_sites(monkeypatch):
    host = Host(monkeypatch)
    for op in kernels():
        list(replay(op, host))


@pytest.mark.skipif(
    not shutil.which("lake") or not (PACKAGE / ".lake/build/lib/lean/Warpdrive/Arrival/Proof.olean").is_file(),
    reason="requires the pinned Lake and a built Warpdrive",
)
def test_arrival_spec(monkeypatch):
    host = Host(monkeypatch)
    claims = dict.fromkeys(row for op in kernels() for row in replay(op, host))
    check_module("\n".join([f"import {MODEL}", "open Warpdrive.Arrival", *claims]), (MODEL,), None)
