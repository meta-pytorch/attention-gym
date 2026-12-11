"""Ragged TMA clips each box at its segment's end, through the shared descriptor or a slot."""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("cutlass.cute")

import cutlass
from cutlass import cute
from cutlass.cute.nvgpu import cpasync

from attn_gym.warpdrive import Local, SmemPlan, WarpSpecialized, role
from attn_gym.warpdrive.cache import compile_tvm_ffi, jit_cache, make_fake_compact_tensor
from attn_gym.warpdrive.primitives.ragged_tma import (
    DESCRIPTOR_WORDS,
    fake_tma_slots,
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
            ragged_load(ctx.src, ctx.box, rows, (head,), col, bar, desc_in)
            cute.arch.mbarrier_wait(bar, 0)
            for i in cutlass.range(me.tid, EDGE * COLS, 32, unroll=1):
                r, c = i // COLS, i % COLS
                ctx.boxes[seg, head, col, r, c] = ctx.box[r, c]
            ragged_store(ctx.dst, ctx.box, rows, (head,), col, desc_out)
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
        src_rt = make_ragged_tma(load, _token_major(src), box, slots, 0, KEYS)
        dst_rt = make_ragged_tma(store, _token_major(dst), box, slots, 1, KEYS)
        segments = cute.size(offsets) - 1
        self.kernel.set_name_prefix("warpdrive_ragged_copy")
        self.kernel(src_rt, dst_rt, boxes, offsets, box).launch(
            **self.launch_config(grid=(segments, HEADS, COL_BOXES)), stream=stream
        )


@jit_cache
def compile_ragged_copy(op: RaggedCopy):
    shape = (cute.sym_int(), HEADS, COL_BOXES * COLS)
    tensor = make_fake_compact_tensor(cutlass.BFloat16, shape, assumed_align=16)
    boxes = make_fake_compact_tensor(
        cutlass.BFloat16, (cute.sym_int(), HEADS, COL_BOXES, EDGE, COLS)
    )
    offsets = make_fake_compact_tensor(cutlass.Int32, (cute.sym_int(),), assumed_align=4)
    return compile_tvm_ffi(
        op, tensor, tensor, boxes, offsets, fake_tma_slots(), name="warpdrive_ragged_copy"
    )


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
    boxes = torch.full(
        (len(sizes), HEADS, COL_BOXES, EDGE, COLS), SENTINEL, device="cuda", dtype=torch.bfloat16
    )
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
