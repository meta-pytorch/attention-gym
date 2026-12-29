"""Test ``produce(bytes=n)``: the bytes a stage arms, what the TMA check says about them, and GPU runs."""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("cutlass.cute")

import cutlass
from cutlass import Int32, cute
from cutlass.cute.nvgpu import cpasync

from attn_gym.testing.warpdrive import raises_protocol
from attn_gym.warpdrive import (
    Cluster,
    Consumer,
    Producer,
    Ring,
    SingleCta,
    Slots,
    Threads,
    Tma,
    WarpSpecialized,
    role,
)
from attn_gym.warpdrive.cache import compile_tvm_ffi, jit_cache, make_fake_compact_tensor

BOX = 1024  # bytes of one bulk copy
WORDS = BOX // 4
BOXES = 4  # boxes one stage holds
RESIDENT = 3  # boxes loaded once, outside the ring
STEPS = 7  # a two-stage ring wraps


class Boxes(WarpSpecialized):
    """``load`` fills one stage per step from the boxes of ``src``, as ``step`` says. ``read`` writes the
    last word of each box of the stage, then of the step's resident box, to ``out[rank, step]``.

    ``n`` is the step count and ``flags`` an array of runtime values the trace knows nothing about.
    """

    cluster = SingleCta()
    tx = BOXES * BOX

    def __init__(self):
        self.cluster = type(self).cluster
        self.multicast = self.cluster.size > 1
        self.ld = Ring(2, Tma(self.tx, multicast="m" if self.multicast else ()), Threads)

    @role(warps=0)
    @cute.jit
    def load(self, ld: Producer, ctx):
        for i in cutlass.range(ctx.n, unroll=1):
            ld = self.step(ld, ctx, i)
        return ld

    @cute.jit
    def box(self, ctx, h, box, place):
        """Copy box ``box`` of ``src`` to box ``place`` of the shared memory."""
        flat = cute.make_layout(WORDS)
        src = cute.make_tensor(ctx.src.iterator + box * WORDS, flat)
        dst = cute.make_tensor(ctx.x.iterator + place * WORDS, flat)
        with cute.arch.elect_one():
            if cutlass.const_expr(self.multicast):
                cute.copy(ctx.bulk, src, dst, mbar_ptr=h.barrier, mcast_mask=ctx.mask)
            else:
                cute.copy(ctx.bulk, src, dst, mbar_ptr=h.barrier)

    @cute.jit
    def put(self, ctx, h, i, j):
        self.box(ctx, h, i * BOXES + j, h.index * BOXES + j)

    @cute.jit
    def put_resident(self, ctx, h, k):
        self.box(ctx, h, STEPS * BOXES + k, 2 * BOXES + k)

    @role(warps=1)
    @cute.jit
    def read(self, ld: Consumer, ctx):
        for i in cutlass.range(ctx.n, unroll=1):
            with ld.consume() as h:
                lane = cute.arch.lane_idx()
                if lane < BOXES:
                    ctx.out[ctx.rank, i, lane] = ctx.x[(h.index * BOXES + lane + 1) * WORDS - 1]
                if lane == BOXES:
                    ctx.out[ctx.rank, i, lane] = ctx.x[(2 * BOXES + i % RESIDENT + 1) * WORDS - 1]
        return ld

    @cute.kernel
    def kernel(self, src, flags, out, n: Int32):
        smem = self.begin_roles()
        x = smem.allocate_tensor(Int32, cute.make_layout((2 * BOXES + RESIDENT) * WORDS), 128)
        rank = self.cluster.rank()
        mask = self.cluster.multicast("m").mask if cutlass.const_expr(self.multicast) else None
        atom = cpasync.CopyBulkG2SMulticastOp() if cutlass.const_expr(self.multicast) else cpasync.CopyBulkG2SOp()
        bulk = cute.make_copy_atom(atom, Int32)
        self.run_roles(SimpleNamespace(src=src, flags=flags, out=out, n=n, x=x, rank=rank, mask=mask, bulk=bulk))

    @cute.jit
    def __call__(self, src, flags, out, n: Int32, stream):
        self.kernel(src, flags, out, n).launch(**self.launch_config(grid=(self.cluster.size, 1, 1)), stream=stream)


def boxes_args(op):
    fake = make_fake_compact_tensor
    src = fake(Int32, (cute.sym_int(),), assumed_align=16)
    return src, fake(Int32, (cute.sym_int(),)), fake(Int32, (op.cluster.size, STEPS, BOXES + 1)), Int32(1)


@jit_cache
def compile_boxes(op):
    return compile_tvm_ffi(op, *boxes_args(op), name=f"stage_bytes_{type(op).__name__.lower()}")


def trace(op):
    """Run the frontend and the trace checks only: no device and no executable."""
    cute.compile[cute.GPUArch("sm_100a")].to_precompiled_mlir(op, *boxes_args(op), cute.runtime.make_fake_stream())
    return op._ws_results.tma["ld"]


class PartialLoad(Boxes):
    """Each stage holds what is left of ``flags[0]`` boxes, clamped to the stage: from all to none."""

    @cute.jit
    def step(self, ld, ctx, i):
        left = cutlass.max(0, cutlass.min(ctx.flags[0] - i * BOXES, BOXES))
        with ld.produce(bytes=left * BOX) as h:
            for j in cutlass.range_constexpr(BOXES):
                if j < left:
                    self.put(ctx, h, i, j)
        return ld


class Resident(Boxes):
    """The first steps' stages also carry an operand that later steps read without a barrier of its own."""

    @cute.jit
    def step(self, ld, ctx, i):
        nbytes = 2 * BOX if i < RESIDENT else BOX
        with ld.produce(bytes=nbytes) as h:
            self.put(ctx, h, i, 0)
            if i < RESIDENT:
                self.put_resident(ctx, h, i)
        return ld


class MulticastPartial(Boxes):
    """Rank r sends boxes r and r + 2, if they are among the first ``count``, to both CTAs."""

    cluster = Cluster(2, 1)

    @cute.jit
    def step(self, ld, ctx, i):
        count = cutlass.max(0, cutlass.min(ctx.flags[0] - i * BOXES, BOXES))
        with ld.produce(bytes=count * BOX) as h:
            for j in cutlass.range_constexpr(0, BOXES, 2):
                if j + ctx.rank < count:
                    self.put(ctx, h, i, j + ctx.rank)
        return ld


class MulticastStatic(Boxes):
    """Rank r sends box r of the stage to both CTAs: each barrier receives two boxes."""

    cluster = Cluster(2, 1)

    @cute.jit
    def step(self, ld, ctx, i):
        with ld.produce(bytes=2 * BOX) as h:
            self.put(ctx, h, i, ctx.rank)
        return ld


class SlotBytes(Boxes):
    """Fixed slots take ``bytes=`` too, and mix with stages that hold the maximum."""

    def __init__(self):
        super().__init__()
        self.ld = Slots(2, Tma(self.tx), Threads)

    @role(warps=0)
    @cute.jit
    def load(self, ld: Producer, ctx):
        with ld.produce(0) as h:
            for j in cutlass.range_constexpr(BOXES):
                self.put(ctx, h, 0, j)
        with ld.produce(1, bytes=2 * BOX) as h:
            self.put(ctx, h, 1, 0)
            self.put(ctx, h, 1, 1)
        return ld

    @role(warps=1)
    @cute.jit
    def read(self, ld: Consumer, ctx):
        for i in cutlass.range_constexpr(2):
            with ld.consume(i):
                lane = cute.arch.lane_idx()
                if lane < BOXES:
                    ctx.out[0, i, lane] = ctx.x[(i * BOXES + lane + 1) * WORDS - 1]
        return ld


def left(i, total):
    return max(0, min(total - i * BOXES, BOXES))


RUNS = [
    (PartialLoad, "unverified", lambda i, total: range(left(i, total))),
    (Resident, "unverified", lambda i, total: (0, BOXES)),
    (MulticastPartial, "unverified", lambda i, total: range(left(i, total))),
    (MulticastStatic, "verified cp.async.bulk, 2048 B/stage per CTA", lambda i, total: range(2)),
    (SlotBytes, "verified cp.async.bulk, 2048, 4096 B/stage per CTA", lambda i, total: [range(4), range(2)][i]),
]


@pytest.mark.parametrize("kernel, status, landed", RUNS, ids=[run[0].__name__ for run in RUNS])
def test_readers_see_every_box_a_stage_loads(requires_blackwell, kernel, status, landed):
    op = kernel()
    report = trace(op)
    assert report.status().startswith(status)
    if report.verdict == "unverified":
        assert "bytes= is known only at run time" in report.status()
    src = torch.arange((STEPS * BOXES + RESIDENT) * WORDS, dtype=torch.int32, device="cuda")
    steps = 2 if kernel is SlotBytes else STEPS
    for total in (0, 1, 9, 12, 14, STEPS * BOXES, 100):
        flags = torch.tensor([total], dtype=torch.int32, device="cuda")
        out = torch.full((op.cluster.size, STEPS, BOXES + 1), -1, dtype=torch.int32, device="cuda")
        compile_boxes(op)(src, flags, out, steps)
        out = out.tolist()
        for rank in range(op.cluster.size):
            for i in range(steps):
                for j in landed(i, total):
                    box = STEPS * BOXES + i % RESIDENT if j == BOXES else i * BOXES + j
                    assert out[rank][i][j] == (box + 1) * WORDS - 1, (total, rank, i, j)


# ---- wrong or uncountable kernels: traced only ---------------------------------- #


class TwoBoxes(Boxes):
    """Two boxes per stage; ``nbytes`` is what the stage arms."""

    def __init__(self, nbytes):
        super().__init__()
        self.nbytes = nbytes

    @cute.jit
    def step(self, ld, ctx, i):
        with ld.produce(bytes=self.nbytes) as h:
            self.put(ctx, h, i, 0)
            self.put(ctx, h, i, 1)
        return ld


@pytest.mark.parametrize("nbytes, effect", [(3 * BOX, "never completes"), (BOX, "completes before every copy")])
def test_static_mismatch_is_rejected(nbytes, effect):
    raises_protocol(
        rf"deliver 2048 bytes, but the layer arms {nbytes} .*{effect}.*pass bytes=2048", lambda: trace(TwoBoxes(nbytes))
    )


def test_mismatch_beyond_the_maximum_names_both_changes():
    class TwoBoxesInOne(TwoBoxes):
        tx = BOX

    raises_protocol(r"declare Tma\(2048\) and pass bytes=2048", lambda: trace(TwoBoxesInOne(BOX)))


class BranchedCopy(Boxes):
    """A static count whose second box depends on a branch."""

    @cute.jit
    def step(self, ld, ctx, i):
        with ld.produce(bytes=2 * BOX) as h:
            self.put(ctx, h, i, 0)
            if ctx.flags[0] > i:
                self.put(ctx, h, i, 1)
        return ld


class HandleReassigned(Boxes):
    """When the branch runs, both copies land in the second stage, not the one the trace credits."""

    @cute.jit
    def step(self, ld, ctx, i):
        a, b = ld.acquire(bytes=BOX), ld.acquire(bytes=BOX)
        h = a
        if ctx.flags[0] > i:
            h = b
        self.put(ctx, h, i, 0)
        self.put(ctx, b, i, 1)
        a.commit()
        b.commit()
        return ld


class HandleReassignedAtMaximum(HandleReassigned):
    tx = BOX


class LanesSplitStages(Boxes):
    """Half the lanes fill each stage, through one handle: no stage gets every lane's copy."""

    @cute.jit
    def step(self, ld, ctx, i):
        nbytes, words = 256, 4  # 16 lanes of 16 bytes
        a, b = ld.acquire(bytes=nbytes), ld.acquire(bytes=nbytes)
        lane = cute.arch.lane_idx()
        h = a
        if lane >= 16:
            h = b
        flat = cute.make_layout(words)
        src = cute.make_tensor(ctx.src.iterator + lane * words, flat)
        dst = cute.make_tensor(ctx.x.iterator + h.index * BOXES * WORDS + (lane % 16) * words, flat)
        cute.copy(ctx.bulk, src, dst, mbar_ptr=h.barrier)
        a.commit()
        b.commit()
        return ld


class ExtraStageInOneRank(Boxes):
    """One rank fills an extra stage for itself first, so the ranks then multicast into different stages.
    Neither that stage nor the size, which is the maximum, hints at it."""

    cluster = Cluster(2, 1)
    tx = 2 * BOX

    @cute.jit
    def step(self, ld, ctx, i):
        if ctx.rank == 0:
            flat = cute.make_layout(2 * WORDS)
            with ld.produce() as h, cute.arch.elect_one():
                src = cute.make_tensor(ctx.src.iterator, flat)
                dst = cute.make_tensor(ctx.x.iterator + h.index * BOXES * WORDS, flat)
                cute.copy(cute.make_copy_atom(cpasync.CopyBulkG2SOp(), Int32), src, dst, mbar_ptr=h.barrier)
        with ld.produce(bytes=2 * BOX) as h:
            self.put(ctx, h, i, ctx.rank)
        return ld


class ReceivesInOneRank(Boxes):
    """Correct: rank 0 sends one box to both ranks, and rank 1 adds one of its own in the same stage."""

    cluster = Cluster(2, 1)

    @cute.jit
    def step(self, ld, ctx, i):
        if ctx.rank == 0:
            with ld.produce(bytes=BOX) as h:
                self.put(ctx, h, i, 0)
        else:
            flat = cute.make_layout(WORDS)
            with ld.produce(bytes=2 * BOX) as h, cute.arch.elect_one():
                src = cute.make_tensor(ctx.src.iterator, flat)
                dst = cute.make_tensor(ctx.x.iterator + (h.index * BOXES + 1) * WORDS, flat)
                cute.copy(cute.make_copy_atom(cpasync.CopyBulkG2SOp(), Int32), src, dst, mbar_ptr=h.barrier)
        return ld


class ArmsByHand(Boxes):
    """The copy matches ``bytes=``, but the role expects another box on the same barrier."""

    @cute.jit
    def step(self, ld, ctx, i):
        with ld.produce(bytes=BOX) as h:
            self.put(ctx, h, i, 0)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(h.barrier, BOX)
        return ld


class LoweredCopy(Boxes):
    """``unroll_factor`` lowers the second copy to another operation; ``nbytes`` counts only the first."""

    def __init__(self, nbytes):
        super().__init__()
        self.nbytes = nbytes
        self.ld = Ring(2, Tma(nbytes or BOX), Threads)

    @cute.jit
    def step(self, ld, ctx, i):
        flat = cute.make_layout(WORDS)
        with ld.produce(bytes=self.nbytes) as h:
            bar = h.barrier
            src = cute.make_tensor(ctx.src.iterator, flat)
            dst = cute.make_tensor(ctx.x.iterator + h.index * BOXES * WORDS, flat)
            with cute.arch.elect_one():
                cute.copy(ctx.bulk, src, dst, mbar_ptr=bar)
                cute.copy(ctx.bulk, src, dst, mbar_ptr=bar, unroll_factor=1)
        return ld


@pytest.mark.parametrize(
    "make, reason",
    [
        (BranchedCopy, "nested loop/branch"),
        (HandleReassigned, "handle that a loop or branch reassigned"),
        (HandleReassignedAtMaximum, "handle that a loop or branch reassigned"),
        (LanesSplitStages, "handle that a loop or branch reassigned"),
        (ExtraStageInOneRank, "conditional acquire may omit CTAs"),
        (ReceivesInOneRank, "conditional acquire may omit CTAs"),
        (ArmsByHand, "is also used by"),
        (lambda: LoweredCopy(BOX), "is also used by cute.copy_atom_call"),
        (lambda: LoweredCopy(None), "is also used by cute.copy_atom_call"),
    ],
    ids=[
        "branch",
        "handle",
        "handle_at_maximum",
        "handle_by_lane",
        "rank",
        "receives",
        "arms_by_hand",
        "lowered",
        "lowered_default_bytes",
    ],
)
def test_uncountable_static_stages_are_unverified(make, reason):
    report = trace(make())
    assert report.verdict == "unverified" and reason in report.status()


class Argument(Boxes):
    def __init__(self, value, producer=None, override=None):
        super().__init__()
        self.value = value
        self.ld = Ring(2, producer or Tma(self.tx), Threads, override=override)

    @cute.jit
    def step(self, ld, ctx, i):
        with ld.produce(bytes=self.value):
            pass
        return ld


@pytest.mark.parametrize(
    "make, message",
    [
        (lambda: Argument(BOXES * BOX + 1), r"4097 is outside 1\.\.4096"),
        (lambda: Argument(0), r"0 is outside 1\.\.4096"),
        (lambda: Argument(1.0), "takes a Python int or an Int32, got float"),
        (lambda: Argument(True), "takes a Python int or an Int32, got bool"),
        (lambda: Argument(BOX, producer=Threads), "needs a Tma producer"),
        (lambda: Argument(BOX, override={"tx": BOX}), "tx override already sets"),
    ],
    ids=["above", "zero", "float", "bool", "threads", "override"],
)
def test_invalid_bytes_argument(make, message):
    raises_protocol(rf"load: ld\.acquire\(bytes=\.\.\.\).*{message}", lambda: trace(make()))
