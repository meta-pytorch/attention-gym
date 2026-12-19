"""Host-only checks of physical storage, independent of GPU execution or a Lean installation."""

from itertools import combinations
from random import Random
from types import SimpleNamespace

import pytest

pytest.importorskip("cutlass.cute")

import cutlass
from cutlass import cute
from cutlass._mlir import ir

from attn_gym.warpdrive import ProtocolError, Ring, SmemPlan, StageView, TmemPlan, alias
from attn_gym.warpdrive.compat import SmemAllocator
from attn_gym.warpdrive.examples.gemm import Gemm
from attn_gym.warpdrive.storage import allocate, project, stage_extent


def test_nested_tmem_aliases_and_capacity():
    rng = Random(503)
    for used in range(1, 514):
        slots = rng.randint(1, min(used, 8))
        width, remainder = divmod(used, slots)
        plan = TmemPlan().region("X", width, slots)
        if remainder:
            plan.region("tail", remainder)
        if used > 512:
            with pytest.raises(ValueError, match="513 > 512"):
                _ = plan.alloc_cols
            continue
        assert plan.alloc_cols == next(n for n in (32, 64, 128, 256, 512) if n >= used)
        cells = {"X": [list(range(i, i + width)) for i in range(0, slots * width, width)]}
        if remainder:
            cells["tail"] = [list(range(used - remainder, used))]
        for name, parent in (("A", "X"), ("B", "A"), ("C", "X")):
            lo, hi = sorted(rng.sample(range(len(cells[parent][0]) + 1), 2))
            plan.alias(name, parent, lo, hi - lo)
            cells[name] = [row[lo:hi] for row in cells[parent]]
        assert plan.used_cols == used
        for name, rows in cells.items():
            for i, row in enumerate(rows):
                start = plan.col(name, i)
                assert list(range(start, start + plan.regions[name].cols)) == row
        kernel = SimpleNamespace(tmem_plan=plan, _ws_results=SimpleNamespace(smem={}))
        occupied = {k: set().union(*rows) for k, rows in cells.items()}
        assert {frozenset(pair) for _, pair in alias.declared_pairs(kernel)} == {
            frozenset((x, y)) for x, y in combinations(cells, 2) if occupied[x] & occupied[y]
        }


def test_gemm_barrier_words_across_warp_boundaries():
    for depth in range(1, 67):
        op = Gemm(ab_stages=depth, acc_stages=2)
        op._collect()
        plan, total = op._barrier_plan()
        assert total == 2 * (depth + 2)
        words = [(offset + i, count) for _, offset, ranks in plan for i, count in enumerate(ranks[0])]
        assert [i for i, _ in words] == list(range(total))
        runs = op._barrier_init_runs(plan)
        assert all(0 < length <= 32 for _, length, _ in runs)
        assert [(offset + lane, ranks[0]) for offset, length, ranks in runs for lane in range(length)] == words


@pytest.mark.parametrize(
    "align, stride, offset, aligned",
    [
        (128, 4, 0, True),  # byte offsets 0, 4, 16, 20 swap the last two elements
        (128, 2, 0, False),  # byte 8 becomes byte 10
        (128, 3, 0, False),  # byte 12 is unsafe even though the final byte offset, 16, is safe
        (128, 4, 1, False),  # offset and first stride together reach byte 8
        (8, 4, 0, False),  # the base address itself can have bit 3 set
    ],
)
def test_swizzle_alignment_accounts_for_padding_and_base(align, stride, offset, aligned):
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.create()
        with ir.InsertionPoint(module.body):
            buf = SmemPlan().buffer("X", cutlass.Int32, align=align)
            outer = cute.make_layout((2, 2), stride=(1, stride))
            layout = cute.make_composed_layout(cute.make_swizzle(2, 1, 2), offset, outer)
            if aligned:
                assert allocate(SmemAllocator(), buf, layout, {}).nbytes == 24
            else:
                with pytest.raises(ProtocolError, match="can misalign 4-byte elements"):
                    allocate(SmemAllocator(), buf, layout, {})


def test_smem_stage_footprints_and_cross_stage_diagnostic():
    rng = Random(173)
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.create()
        with ir.InsertionPoint(module.body):
            for _ in range(96):
                depth = rng.randint(2, 8)
                plan = SmemPlan()
                root = plan.buffer("X", cutlass.Uint8, align=rng.choice((128, 256, 512, 1024)))
                small = plan.buffer("A", cutlass.Uint8, align=1, overlaps=root)
                dtype = rng.choice((cutlass.Uint8, cutlass.BFloat16, cutlass.Float32, cutlass.Int64))
                plan.buffer("Y", dtype, align=128, stage_axis=0, overlaps=small)
                pitch = rng.randint(1, 4) * 128
                elem = dtype.width // 8
                layouts = {
                    "X": cute.make_layout((512, depth)),
                    "A": cute.make_layout((1, depth)),
                    "Y": cute.make_layout((depth, 128 // elem), stride=(pitch // elem, 1)),
                }
                if rng.getrandbits(1):
                    layouts["Y"] = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, layouts["Y"])
                smem, resolved = SmemAllocator(), {}
                for name, buf in plan.buffers.items():
                    resolved[name] = allocate(smem, buf, layouts[name], resolved)
                x, y = resolved["X"], resolved["Y"]
                assert x.stage_span(-1) is None and x.stage_span(depth) is None
                x.channels.append("ring")
                y.channels.append("ring")
                view = StageView(y.tensor, axis=0)
                assert stage_extent(view.tensor, view.axis, "Y") == depth
                collision = False
                for i in range(depth):
                    tile = project(view.tensor, view.axis, i)
                    assert cute.size(tile) * elem == 128
                    lo, hi = y.stage_span(i)
                    assert 0 <= lo < hi <= x.nbytes and lo % 128 == 0
                    assert (lo, hi) == (i * pitch, i * pitch + 128)
                    assert x.stage_span(i) == (i * 512, (i + 1) * 512)
                    collision |= lo // 512 != i
                kernel = SimpleNamespace(_ws_results=SimpleNamespace(smem=resolved), _ws_chans={"ring": Ring(depth)})
                assert (alias._stage_alignment(kernel, "X", "Y") is not None) == collision
