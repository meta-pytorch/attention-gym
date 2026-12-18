"""Ragged TMA clips each box at its segment's end, through the shared descriptor or a slot."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("cutlass.cute")

import cutlass
from cutlass import cute
from cutlass.cute.nvgpu import cpasync

from attn_gym.warpdrive import Cluster, Local, SmemPlan, WarpSpecialized, role
from attn_gym.warpdrive.cache import compile_tvm_ffi, jit_cache, make_fake_compact_tensor
from attn_gym.warpdrive.primitives.ragged_tma import (
    DESCRIPTOR_WORDS,
    make_fake_tma_slots,
    make_ragged_tma,
    new_tma_slots,
    ragged_load,
    ragged_store,
    segment_descriptors,
    tma_slot_rows,
)
from attn_gym.warpdrive.primitives.tma_tiles import swizzled_box

EDGE = 64  # rows of one box: segments ending before row 64 clip through a slot
COLS = 64  # columns of one box
COL_BOXES = 2
HEADS = 2
KEYS = HEADS * COL_BOXES  # one slot key per (head, column box) item of a segment
SENTINEL = -3.0


def _token_major(tensor):
    """``(tokens, heads, d)`` as the ``(token, d, head)`` view the boxes tile."""
    return cute.make_tensor(tensor.iterator, cute.select(tensor.layout, mode=[0, 2, 1]))


class RaggedCopy(WarpSpecialized):
    """One CTA per (segment of at most ``EDGE`` rows, head, column box): one warp loads the box
    through ragged TMA, writes the SMEM box to ``boxes`` and stores it back through ragged TMA.
    The mbarrier orders the load before both readers; the bulk wait keeps SMEM alive until the
    store has read it."""

    def __init__(self):
        self.smem_plan = SmemPlan()
        self.smem_plan.buffer("box", cutlass.BFloat16, align=1024)
        self.smem_plan.buffer("bar", cutlass.Int64, align=8)

    @role(warps=0, raw=True)
    @cute.jit
    def copy(self, ctx, me: Local):
        seg, head, col = cute.arch.block_idx()
        start = ctx.offsets[seg]
        end = ctx.offsets[seg + 1]
        rows = (start, end - start)
        bar = ctx.bar.iterator
        key = head * COL_BOXES + col
        desc_in, desc_out = segment_descriptors((ctx.src, ctx.dst), end, key, end > start)
        if end > start:
            if me.tid == 0:
                cute.arch.mbarrier_init(bar, 1)
            cute.arch.mbarrier_init_fence()
            cute.arch.sync_warp()
            if me.tid == 0:
                cute.arch.mbarrier_arrive_and_expect_tx(bar, EDGE * COLS * 2)
            ragged_load(ctx.src, ctx.box, rows, (col, head), bar, desc_in)
            cute.arch.mbarrier_wait(bar, 0)
            for i in cutlass.range(me.tid, EDGE * COLS, 32, unroll=1):
                r, c = i // COLS, i % COLS
                ctx.boxes[seg, head, col, r, c] = ctx.box[r, c]
            ragged_store(ctx.dst, ctx.box, rows, (col, head), desc_out)
            cute.arch.cp_async_bulk_commit_group()
            cute.arch.cp_async_bulk_wait_group(0, read=True)

    @cute.kernel
    def kernel(self, src_rt, dst_rt, boxes, offsets, box_layout):
        self.begin_roles(layouts={"box": box_layout, "bar": cute.make_layout(1)})
        ctx = SimpleNamespace(
            src=src_rt,
            dst=dst_rt,
            boxes=boxes,
            offsets=offsets,
            box=self.buffer("box"),
            bar=self.buffer("bar"),
        )
        self.run_roles(ctx, entry_sync=False)

    @cute.jit
    def __call__(self, src, dst, boxes, offsets, slots, stream):
        box = swizzled_box(src.element_type, EDGE, COLS)
        load, store = cpasync.CopyBulkTensorTileG2SOp(), cpasync.CopyBulkTensorTileS2GOp()
        src_rt = make_ragged_tma(load, _token_major(src), box, slots, KEYS)
        dst_rt = make_ragged_tma(store, _token_major(dst), box, slots, KEYS, index=1)
        segments = cute.size(offsets) - 1
        self.kernel.set_name_prefix("warpdrive_ragged_copy")
        self.kernel(src_rt, dst_rt, boxes, offsets, box).launch(
            **self.launch_config(grid=(segments, HEADS, COL_BOXES)), stream=stream
        )


@jit_cache
def compile_ragged_copy(op: RaggedCopy):
    shape = (cute.sym_int(), HEADS, COL_BOXES * COLS)
    tensor = make_fake_compact_tensor(cutlass.BFloat16, shape, assumed_align=16)
    boxes = make_fake_compact_tensor(cutlass.BFloat16, (cute.sym_int(), HEADS, COL_BOXES, EDGE, COLS))
    offsets = make_fake_compact_tensor(cutlass.Int32, (cute.sym_int(),), assumed_align=4)
    return compile_tvm_ffi(op, tensor, tensor, boxes, offsets, make_fake_tma_slots(), name="warpdrive_ragged_copy")


@pytest.mark.parametrize(
    "sizes, rows_after",
    [
        ([5, 0, 64, 30, 1, 64, 17], 20),  # ends before row 64 (slot) and past it (shared)
        ([0, 3], 0),  # a leading empty segment; the tensor's own edge also clips
        ([10], 16),  # slack after a segment ending early: only its slot clips the store
        ([40, 24], 7),  # the second segment starts inside the first box and ends at row 64
    ],
)
def test_ragged_boxes_clip_at_segment_ends(requires_blackwell, sizes, rows_after):
    """Loads zero-fill and stores drop every row past the segment's end, whether the segment ends
    before the first box edge (a slot descriptor) or after it (the shared descriptor), in every
    head and column box, and leave other segments' rows and the slack after the last segment
    untouched. Only items moving rows of a segment ending before the edge write slots."""
    offsets = torch.tensor([0, *sizes], dtype=torch.int32).cumsum(0).to(torch.int32)
    rows = int(offsets[-1]) + rows_after
    src = torch.randn(rows, HEADS, COL_BOXES * COLS, device="cuda", dtype=torch.bfloat16)
    dst = torch.full_like(src, SENTINEL)
    boxes = torch.full((len(sizes), HEADS, COL_BOXES, EDGE, COLS), SENTINEL, device="cuda", dtype=torch.bfloat16)
    slots = new_tma_slots(tma_slot_rows(2, EDGE, KEYS), src.device).fill_(-1)
    compile_ragged_copy(RaggedCopy())(src, dst, boxes, offsets.cuda(), slots)

    expected_dst = torch.full_like(src, SENTINEL)
    expected_boxes = torch.zeros_like(boxes)
    written = torch.zeros(EDGE, dtype=torch.bool)
    for seg, (start, end) in enumerate(zip(offsets[:-1].tolist(), offsets[1:].tolist())):
        if start == end:  # an empty segment issues no TMA
            expected_boxes[seg] = SENTINEL
            continue
        expected_dst[start:end] = src[start:end]
        segment = src[start:end].unflatten(-1, (COL_BOXES, COLS)).permute(1, 2, 0, 3)
        expected_boxes[seg, :, :, : end - start] = segment
        if end < EDGE:
            written[end] = True
    torch.testing.assert_close(dst, expected_dst, rtol=0, atol=0)
    torch.testing.assert_close(boxes, expected_boxes, rtol=0, atol=0)
    slot_rows = (slots.view(2, EDGE, KEYS, DESCRIPTOR_WORDS) != -1).any(-1).cpu()
    torch.testing.assert_close(slot_rows, written[None, :, None].expand(2, EDGE, KEYS))


class RaggedMulticastLoad(WarpSpecialized):
    """One ``1 x ctas`` cluster per segment: every CTA loads its slice through ``ragged_load`` with
    ``multicast=``, delivering the full clipped box into each CTA's SMEM."""

    def __init__(self, ctas: int):
        self.ctas = ctas
        self.cluster = Cluster(1, ctas)
        self.smem_plan = SmemPlan()
        self.smem_plan.buffer("box", cutlass.BFloat16, align=1024)
        self.smem_plan.buffer("bar", cutlass.Int64, align=8)

    @role(warps=0, raw=True)
    @cute.jit
    def load(self, ctx, me: Local):
        seg = cute.arch.block_idx()[0] // self.ctas
        rank = self.cluster.rank()
        share = self.cluster.multicast("n")
        start, end = ctx.offsets[seg], ctx.offsets[seg + 1]
        bar = ctx.bar.iterator
        if me.tid == 0:
            cute.arch.mbarrier_init(bar, 1)
        cute.arch.mbarrier_init_fence()
        cute.arch.sync_warp()
        if cutlass.const_expr(self.ctas > 1):
            cute.arch.cluster_arrive_relaxed()
            cute.arch.cluster_wait()
        (desc,) = segment_descriptors((ctx.src,), end, rank, end > start)
        if end > start:
            if me.tid == 0:
                cute.arch.mbarrier_arrive_and_expect_tx(bar, EDGE * COLS * 2)
            ragged_load(ctx.src, ctx.box, (start, end - start), (0,), bar, desc, multicast=share)
            cute.arch.mbarrier_wait(bar, 0)
            for i in cutlass.range(me.tid, EDGE * COLS, 32, unroll=1):
                r, c = i // COLS, i % COLS
                ctx.boxes[seg, rank, r, c] = ctx.box[r, c]

    @cute.kernel
    def kernel(self, src_rt, boxes, offsets, box_layout):
        self.begin_roles(layouts={"box": box_layout, "bar": cute.make_layout(1)})
        ctx = SimpleNamespace(
            src=src_rt,
            boxes=boxes,
            offsets=offsets,
            box=self.buffer("box"),
            bar=self.buffer("bar"),
        )
        self.run_roles(ctx, entry_sync=False)

    @cute.jit
    def __call__(self, src, boxes, offsets, slots, stream):
        box = swizzled_box(src.element_type, EDGE, COLS)
        op = (
            cpasync.CopyBulkTensorTileG2SMulticastOp()
            if cutlass.const_expr(self.ctas > 1)
            else cpasync.CopyBulkTensorTileG2SOp()
        )
        src_rt = make_ragged_tma(op, src, box, slots, self.ctas, num_multicast=self.ctas)
        segments = cute.size(offsets) - 1
        self.kernel.set_name_prefix(f"warpdrive_ragged_mcast_{self.ctas}")
        self.kernel(src_rt, boxes, offsets, box).launch(
            **self.launch_config(grid=(segments * self.ctas, 1, 1)), stream=stream
        )


@jit_cache
def compile_ragged_mcast(op: RaggedMulticastLoad):
    src = make_fake_compact_tensor(cutlass.BFloat16, (cute.sym_int(), COLS), assumed_align=16)
    boxes = make_fake_compact_tensor(cutlass.BFloat16, (cute.sym_int(), op.ctas, EDGE, COLS))
    offsets = make_fake_compact_tensor(cutlass.Int32, (cute.sym_int(),), assumed_align=4)
    return compile_tvm_ffi(op, src, boxes, offsets, make_fake_tma_slots(), name=f"warpdrive_ragged_mcast_{op.ctas}")


@pytest.mark.parametrize("checked", [False, True])
@pytest.mark.parametrize("ctas", [1, 2, 4])
def test_ragged_multicast_load(requires_blackwell, ctas, checked):
    """Multicast ragged loads deliver the same clipped box to every CTA in the cluster for both
    slot-clipped (end < EDGE) and shared-descriptor (end >= EDGE, one ending exactly at EDGE)
    segments, with the same result from the bounds-checked build. A segment ending at EDGE writes
    no slot: the descriptors after the buffer, where its slot would fall, stay untouched."""
    sizes = [0, 17, 40, 7, 35, 64, 29]
    offsets = torch.tensor([0, *sizes], dtype=torch.int32).cumsum(0).to(torch.int32)
    src = torch.randn(int(offsets[-1]) + 13, COLS, device="cuda", dtype=torch.bfloat16)
    boxes = torch.full((len(sizes), ctas, EDGE, COLS), SENTINEL, device="cuda", dtype=torch.bfloat16)
    slot_rows = tma_slot_rows(1, EDGE, ctas)
    guarded = new_tma_slots(slot_rows + ctas, src.device).fill_(-1)
    slots = guarded[:slot_rows]
    compile_ragged_mcast(RaggedMulticastLoad(ctas, checked=checked))(src, boxes, offsets.cuda(), slots)

    expected = torch.zeros_like(boxes)
    written = torch.zeros(EDGE, dtype=torch.bool)
    for seg, (start, end) in enumerate(zip(offsets[:-1].tolist(), offsets[1:].tolist())):
        if start == end:
            expected[seg] = SENTINEL
            continue
        expected[seg, :, : end - start] = src[start:end]
        if end < EDGE:
            written[end] = True
    torch.testing.assert_close(boxes, expected, rtol=0, atol=0)
    slot_written = (slots.view(1, EDGE, ctas, DESCRIPTOR_WORDS) != -1).any(-1).cpu()
    torch.testing.assert_close(slot_written, written[None, :, None].expand(1, EDGE, ctas))
    assert (guarded[slot_rows:] == -1).all(), "a segment ending at the edge wrote a slot"


GROUPS = 2  # 4-D tensor: (tokens, groups, BOX_HEADS, d)
BOX_HEADS = 3
HEAD_BOX = 2  # heads in one 3-D box; the last box's second head lies past the tensor
HEAD_BOXES = -(-BOX_HEADS // HEAD_BOX)
BOX_ITEMS = HEAD_BOXES * COL_BOXES  # (head box, column box) items of one (segment, group)
BOX_KEYS = GROUPS * BOX_ITEMS


class RaggedBoxCopy(WarpSpecialized):
    """``RaggedCopy`` with a 3-D box of a 4-D tensor: one CTA per (segment, head box, column
    box, group) of a ``(tokens, groups, BOX_HEADS, d)`` tensor, viewed ``(token, d, head, group)``,
    moves the box of ``(EDGE, COLS, HEAD_BOX)`` rows, columns and heads at ``coord = (col_box,
    head_box, group)`` through a 5-D descriptor."""

    def __init__(self):
        self.smem_plan = SmemPlan()
        self.smem_plan.buffer("box", cutlass.BFloat16, align=1024)
        self.smem_plan.buffer("bar", cutlass.Int64, align=8)

    @role(warps=0, raw=True)
    @cute.jit
    def copy(self, ctx, me: Local):
        seg, item, group = cute.arch.block_idx()
        head_box, col = item // COL_BOXES, item % COL_BOXES
        start, end = ctx.offsets[seg], ctx.offsets[seg + 1]
        rows = (start, end - start)
        coord = (col, head_box, group)
        bar = ctx.bar.iterator
        key = group * BOX_ITEMS + item
        desc_in, desc_out = segment_descriptors((ctx.src, ctx.dst), end, key, end > start)
        if end > start:
            if me.tid == 0:
                cute.arch.mbarrier_init(bar, 1)
            cute.arch.mbarrier_init_fence()
            cute.arch.sync_warp()
            if me.tid == 0:
                cute.arch.mbarrier_arrive_and_expect_tx(bar, EDGE * COLS * HEAD_BOX * 2)
            ragged_load(ctx.src, ctx.box, rows, coord, bar, desc_in)
            cute.arch.mbarrier_wait(bar, 0)
            for i in cutlass.range(me.tid, EDGE * COLS * HEAD_BOX, 32, unroll=1):
                h, r, c = i // (EDGE * COLS), i // COLS % EDGE, i % COLS
                ctx.boxes[seg, group, head_box, col, h, r, c] = ctx.box[r, c, h]
            ragged_store(ctx.dst, ctx.box, rows, coord, desc_out)
            cute.arch.cp_async_bulk_commit_group()
            cute.arch.cp_async_bulk_wait_group(0, read=True)

    @cute.kernel
    def kernel(self, src_rt, dst_rt, boxes, offsets, box_layout):
        self.begin_roles(layouts={"box": box_layout, "bar": cute.make_layout(1)})
        ctx = SimpleNamespace(
            src=src_rt,
            dst=dst_rt,
            boxes=boxes,
            offsets=offsets,
            box=self.buffer("box"),
            bar=self.buffer("bar"),
        )
        self.run_roles(ctx, entry_sync=False)

    @cute.jit
    def __call__(self, src, dst, boxes, offsets, slots, stream):
        box = cute.make_layout((EDGE, COLS, HEAD_BOX), stride=(COLS, 1, EDGE * COLS))
        load, store = cpasync.CopyBulkTensorTileG2SOp(), cpasync.CopyBulkTensorTileS2GOp()

        def token_major(tensor):  # (tokens, groups, heads, d) -> (token, d, head, group)
            return cute.make_tensor(tensor.iterator, cute.select(tensor.layout, mode=[0, 3, 2, 1]))

        src_rt = make_ragged_tma(load, token_major(src), box, slots, BOX_KEYS)
        dst_rt = make_ragged_tma(store, token_major(dst), box, slots, BOX_KEYS, index=1)
        segments = cute.size(offsets) - 1
        self.kernel.set_name_prefix("warpdrive_ragged_box_copy")
        self.kernel(src_rt, dst_rt, boxes, offsets, box).launch(
            **self.launch_config(grid=(segments, BOX_ITEMS, GROUPS)), stream=stream
        )


@jit_cache
def compile_ragged_box_copy(op: RaggedBoxCopy):
    shape = (cute.sym_int(), GROUPS, BOX_HEADS, COL_BOXES * COLS)
    tensor = make_fake_compact_tensor(cutlass.BFloat16, shape, assumed_align=16)
    boxes_shape = (cute.sym_int(), GROUPS, HEAD_BOXES, COL_BOXES, HEAD_BOX, EDGE, COLS)
    boxes = make_fake_compact_tensor(cutlass.BFloat16, boxes_shape)
    offsets = make_fake_compact_tensor(cutlass.Int32, (cute.sym_int(),), assumed_align=4)
    return compile_tvm_ffi(op, tensor, tensor, boxes, offsets, make_fake_tma_slots(), name="warpdrive_ragged_box_copy")


def test_ragged_3d_boxes_of_4d_tensor(requires_blackwell):
    """A 3-D box of a 4-D tensor clips at segment ends like a 2-D box, and its ``coord`` selects
    the column box, head box and group: loads zero-fill and stores drop rows past each end, heads
    past the tensor's last zero-fill and drop at the tensor edge, and only items of segments
    ending before the edge write slots."""
    sizes = [5, 0, 64, 30, 1, 64, 17]
    offsets = torch.tensor([0, *sizes], dtype=torch.int32).cumsum(0).to(torch.int32)
    rows = int(offsets[-1]) + 20
    src = torch.randn(rows, GROUPS, BOX_HEADS, COL_BOXES * COLS, device="cuda", dtype=torch.bfloat16)
    dst = torch.full_like(src, SENTINEL)
    boxes_shape = (len(sizes), GROUPS, HEAD_BOXES, COL_BOXES, HEAD_BOX, EDGE, COLS)
    boxes = torch.full(boxes_shape, SENTINEL, device="cuda", dtype=torch.bfloat16)
    slots = new_tma_slots(tma_slot_rows(2, EDGE, BOX_KEYS), src.device).fill_(-1)
    compile_ragged_box_copy(RaggedBoxCopy())(src, dst, boxes, offsets.cuda(), slots)

    expected_dst = torch.full_like(src, SENTINEL)
    expected_boxes = torch.zeros_like(boxes)
    written = torch.zeros(EDGE, dtype=torch.bool)
    padded_heads = HEAD_BOXES * HEAD_BOX
    for seg, (start, end) in enumerate(zip(offsets[:-1].tolist(), offsets[1:].tolist())):
        if start == end:
            expected_boxes[seg] = SENTINEL
            continue
        expected_dst[start:end] = src[start:end]
        segment = torch.zeros(end - start, GROUPS, padded_heads, COL_BOXES * COLS, dtype=src.dtype, device="cuda")
        segment[:, :, :BOX_HEADS] = src[start:end]
        segment = segment.unflatten(2, (HEAD_BOXES, HEAD_BOX)).unflatten(-1, (COL_BOXES, COLS))
        expected_boxes[seg, ..., : end - start, :] = segment.permute(1, 2, 4, 3, 0, 5)
        if end < EDGE:
            written[end] = True
    torch.testing.assert_close(dst, expected_dst, rtol=0, atol=0)
    torch.testing.assert_close(boxes, expected_boxes, rtol=0, atol=0)
    slot_rows = (slots.view(2, EDGE, BOX_KEYS, DESCRIPTOR_WORDS) != -1).any(-1).cpu()
    torch.testing.assert_close(slot_rows, written[None, :, None].expand(2, EDGE, BOX_KEYS))


def test_ragged_checked_build_traps_undersized_slots(requires_blackwell):
    """Under ``checked=True``, writing a per-segment descriptor past the caller's ``slots``
    buffer triggers a device bounds trap rather than silently corrupting adjacent memory."""
    import subprocess
    import sys

    code = (
        "import torch\n"
        "from test_ragged_tma import COLS, EDGE, RaggedMulticastLoad, compile_ragged_mcast\n"
        "from attn_gym.warpdrive.primitives.ragged_tma import new_tma_slots, tma_slot_rows\n"
        "offsets = torch.tensor([0, 5], dtype=torch.int32, device='cuda')\n"
        "src = torch.randn(16, COLS, device='cuda', dtype=torch.bfloat16)\n"
        "boxes = torch.zeros(1, 1, EDGE, COLS, device='cuda', dtype=torch.bfloat16)\n"
        "guarded = new_tma_slots(tma_slot_rows(1, EDGE, 1), src.device).fill_(-1)\n"
        "compile_ragged_mcast(RaggedMulticastLoad(1, checked=True))(src, boxes, offsets, guarded[:1])\n"
        "torch.cuda.synchronize()\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], cwd=Path(__file__).parent, check=False, capture_output=True, text=True
    )
    assert proc.returncode != 0, "expected device-side bounds assertion on undersized slots buffer"
    assert "assert" in (proc.stderr + proc.stdout).lower()


class _OobKeyKernel(WarpSpecialized):
    """Module-level kernel so Python 3.10–3.12 can recover source in a subprocess."""

    def __init__(self):
        self.smem_plan = SmemPlan()

    @role(warps=0, raw=True)
    @cute.jit
    def body(self, ctx):
        segment_descriptors((ctx.rt,), cutlass.Int32(4), ctx.key)

    @cute.kernel
    def kernel(self, rt, key: cutlass.Int32):
        self.begin_roles()
        self.run_roles(SimpleNamespace(rt=rt, key=key), entry_sync=False)

    @cute.jit
    def __call__(self, src, slots, key: cutlass.Int32, stream):
        box = cute.make_layout((EDGE, COLS), stride=(COLS, 1))
        rt = make_ragged_tma(cpasync.CopyBulkTensorTileG2SOp(), src, box, slots, keys=1, index=0)
        self.kernel(rt, key).launch(**self.launch_config(grid=(1, 1, 1)), stream=stream)


def test_ragged_checked_build_traps_oob_key_inside_multi_tensor_slots(requires_blackwell):
    """Under ``checked=True``, ``key >= keys`` traps even when ``slots`` holds later tensors."""
    import subprocess
    import sys

    code = (
        "import torch, cutlass\n"
        "from cutlass import cute\n"
        "from attn_gym.warpdrive.cache import compile_tvm_ffi, make_fake_compact_tensor\n"
        "from attn_gym.warpdrive.primitives.ragged_tma import (\n"
        "    make_fake_tma_slots, new_tma_slots, tma_slot_rows\n"
        ")\n"
        "from test_ragged_tma import COLS, EDGE, _OobKeyKernel\n"
        "src = torch.randn(16, COLS, device='cuda', dtype=torch.bfloat16)\n"
        "slots = new_tma_slots(tma_slot_rows(2, EDGE, 1), src.device).fill_(-1)\n"
        "fake = make_fake_compact_tensor(cutlass.BFloat16, (cute.sym_int(), COLS), assumed_align=16)\n"
        "fn = compile_tvm_ffi(_OobKeyKernel(checked=True), fake, make_fake_tma_slots(), cutlass.Int32(0), name='wd_rag_oob_key')\n"
        "fn(src, slots, 0)\n"
        "torch.cuda.synchronize()\n"
        "print('legal key passed', flush=True)\n"
        "fn(src, slots, 1)\n"
        "torch.cuda.synchronize()\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], cwd=Path(__file__).parent, check=False, capture_output=True, text=True
    )
    assert proc.returncode != 0 and "legal key passed" in proc.stdout, (proc.stdout, proc.stderr)
    assert "ragged TMA slot key" in (proc.stderr + proc.stdout), (proc.stdout, proc.stderr)
