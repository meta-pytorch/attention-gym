"""warpdrive GDN/KDA driver scratch: ``plan.carve`` hands out disjoint, 128-byte aligned,
compact views of one allocation, the layout the kernels' fakes assume (``assumed_align=128``)."""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("cutlass.cute", reason="the warpdrive backend requires CuTeDSL")

from attn_gym.linear._delta_rule.warpdrive.drivers import plan


def test_carve_gives_disjoint_aligned_compact_views_of_one_allocation():
    specs = (
        ((3, 5), torch.int32),
        None,
        ((7,), torch.bfloat16),
        ((0, 4), torch.float32),
        ((2, 3, 3), torch.int64),
        ((1,), torch.uint8),
        ((5, 1, 3), torch.float32),
    )
    views = plan.carve("cpu", *specs)
    assert len(views) == len(specs)
    carved = [(view, spec) for view, spec in zip(views, specs, strict=True) if spec is not None]
    assert all(view is None for view, spec in zip(views, specs, strict=True) if spec is None)
    base = carved[0][0].untyped_storage().data_ptr()
    for view, (shape, dtype) in carved:
        assert view.untyped_storage().data_ptr() == base
        # The offset, not data_ptr(): PyTorch reports 0 for an empty view's address.
        assert view.storage_offset() * view.element_size() % plan.SCRATCH_ALIGN == 0
        assert view.shape == shape and view.dtype == dtype
        assert view.stride() == torch.empty(shape).stride()
    for value, (view, _) in enumerate(carved, start=1):
        view.fill_(value)
    for value, (view, _) in enumerate(carved, start=1):
        assert bool((view == value).all())
