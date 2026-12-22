"""warpdrive GDN/KDA scratch: ``scratch.carve`` hands out disjoint, 128-byte aligned, compact views
of one allocation, the layout the kernels' fakes assume (``assumed_align=128``), and a compiled launch
places the same views."""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("cutlass.cute", reason="the warpdrive backend requires CuTeDSL")

import cutlass
from cutlass import Int64, cute

from attn_gym._backends.arch import cuda_runs_sm100_kernels
from attn_gym.linear._delta_rule.warpdrive import scratch
from attn_gym.linear._delta_rule.warpdrive.bundles.kda_warmup_forward import PrepStatic, scratch_specs
from attn_gym.linear._delta_rule.warpdrive.bundles.tvm_ffi import scratch_signature
from attn_gym.linear._delta_rule.warpdrive.drivers.forward import warmup_scratch
from attn_gym.warpdrive.cache import compile_tvm_ffi, jit_cache


def test_carve_gives_disjoint_aligned_compact_views_of_one_allocation():
    specs = (
        ((3, 5), torch.int32),
        None,
        ((7,), torch.bfloat16),
        ((0, 4), torch.float32),
        ((2, 0, 4), torch.float32),
        ((2, 3, 3), torch.int64),
        ((1,), torch.uint8),
        ((5, 1, 3), torch.float32),
    )
    views = scratch.carve("cpu", *specs)
    assert len(views) == len(specs)
    carved = [(view, spec) for view, spec in zip(views, specs, strict=True) if spec is not None]
    assert all(view is None for view, spec in zip(views, specs, strict=True) if spec is None)
    base = carved[0][0].untyped_storage().data_ptr()
    for view, (shape, dtype) in carved:
        assert view.untyped_storage().data_ptr() == base
        # The offset, not data_ptr(): PyTorch reports 0 for an empty view's address.
        assert view.storage_offset() * view.element_size() % scratch.SCRATCH_ALIGN == 0
        assert view.shape == shape and view.dtype == dtype
        assert view.stride() == torch.empty(shape).stride()
    for value, (view, _) in enumerate(carved, start=1):
        view.fill_(value)
    for value, (view, _) in enumerate(carved, start=1):
        assert bool((view == value).all())


def launch_specs(rows, cols):
    return {
        "counter": ((1,), torch.int32),
        "skipped": None,
        "large": ((rows, cols), torch.int32),
        "wide": ((rows, 2), torch.int64),
        "half": ((cols, 5), torch.bfloat16),
    }


@cute.kernel
def mark_views(views):
    """Write each view's index to its first element, its last, and its last row's first, which
    another dimension order would place elsewhere."""
    for value, view in enumerate(views, start=1):
        last = tuple(size - 1 for size in view.shape)
        for coord in ((0,) * len(last), last, (last[0], *(0,) * (len(last) - 1))):
            view[coord] = view.element_type(value)


@cute.jit
def mark_host(buffer: cute.Tensor, rows: Int64, cols: Int64, wide: cutlass.Constexpr[bool], stream):
    views = scratch.cute_views(buffer, launch_specs(rows, cols), wide)
    mark_views(tuple(view for view in views.values() if view is not None)).launch(
        grid=(1, 1, 1), block=(1, 1, 1), stream=stream
    )


@jit_cache
def compile_mark(wide: bool):
    return compile_tvm_ffi(mark_host, scratch_signature(), Int64(0), Int64(0), wide, name=f"scratch_mark_{int(wide)}")


@pytest.mark.skipif(not cuda_runs_sm100_kernels(), reason="warpdrive requires an SM100-family GPU")
@pytest.mark.parametrize("wide", [False, True])
@pytest.mark.parametrize(("rows", "cols"), [(3, 7), (1, 1), (2**20 + 1, 600)], ids=["small", "one", "past-2GiB"])
def test_a_launch_places_the_same_views(rows, cols, wide):
    specs = launch_specs(rows, cols)
    nbytes, _ = scratch.host_layout(tuple(specs.values()))
    buffer = torch.empty(nbytes, dtype=torch.uint8, device="cuda")
    views = [view for view in scratch.torch_views(buffer, tuple(specs.values())) if view is not None]
    for view in views:
        view.flatten()[[0, -1]] = 0
        view[-1].flatten()[0] = 0
    compile_mark(wide)(buffer, rows, cols)
    for value, view in enumerate(views, start=1):
        assert view.flatten()[[0, -1]].tolist() == [value, value]
        assert view[-1].flatten()[0] == value


@pytest.mark.parametrize(("tokens", "int64"), [(2**21 - 16, False), (2**21, True)])
def test_shared_prep_past_int32_selects_the_int64_launch(tokens, int64):
    """One sequence's prep holds a chunk more than its gate, so it can pass int32 first."""
    prep = PrepStatic(torch.bfloat16, 128, 256)
    assert tokens * 8 * 128 <= 2**31
    sized = warmup_scratch(scratch_specs, tokens, 1, 8, 2, 152, 16, False, prep)
    assert sized.int64 is int64
    assert next(iter(sized.specs)) == "work_count"  # testing.warpdrive.record_work_counts reads it first
