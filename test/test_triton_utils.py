# Copyright (c) 2025 Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for utilities shared by hand-written Triton kernels."""

from types import SimpleNamespace

import pytest
import torch

from attn_gym._backends.layout import storage_cosize
from attn_gym.linear._delta_rule.state_checkpoints import CheckpointWrites

triton = pytest.importorskip("triton")
tl = pytest.importorskip("triton.language")
triton_utils = pytest.importorskip("attn_gym._backends.triton.utils")
fixed_tree_sum = triton_utils.fixed_tree_sum
grid_limit_violation = triton_utils.grid_limit_violation
ptr_offset = triton_utils.ptr_offset
requires_int64_offsets = triton_utils.requires_int64_offsets


@triton.jit
def _store_ptr_offset(output, index, stride: tl.constexpr, use_int64_offsets: tl.constexpr):
    if use_int64_offsets:
        index = tl.cast(index, tl.int64)
    tl.store(output, ptr_offset((index,), (stride,)))


def test_storage_cosize():
    """Match CuTe co-size semantics for common nonnegative-strided layouts."""
    assert storage_cosize((), ()) == 1
    assert storage_cosize((0, 3), (3, 1)) == 0
    assert storage_cosize((2, 3), (3, 1)) == 6
    assert storage_cosize((2, 3), (8, 2)) == 13
    assert storage_cosize((4, 5), (0, 1)) == 5

    with pytest.raises(ValueError, match="equal length"):
        storage_cosize((2, 3), (1,))
    with pytest.raises(ValueError, match="nonnegative"):
        storage_cosize((-1,), (1,))
    with pytest.raises(ValueError, match="nonnegative"):
        storage_cosize((1,), (-1,))


def test_requires_int64_offsets_uses_relative_storage_cosize():
    """A layout whose extent reaches 2**31 elements needs int64, read from its metadata."""
    below = torch.empty_strided((2,), (2**31 - 2,), device="meta")
    at_limit = torch.empty_strided((2,), (2**31 - 1,), device="meta")

    assert storage_cosize(below.shape, below.stride()) == 2**31 - 1
    assert storage_cosize(at_limit.shape, at_limit.stride()) == 2**31
    assert not requires_int64_offsets()
    assert not requires_int64_offsets(None, below, 7, (below,))
    assert requires_int64_offsets(below, None, at_limit)
    assert requires_int64_offsets(((at_limit,),))
    # A large storage alone does not widen: only the view's own extent counts.
    pool = torch.empty(2**31, dtype=torch.int8, device="meta")
    assert requires_int64_offsets(pool)
    assert not requires_int64_offsets(pool[:16], pool[2**31 - 16 :])
    # Bundles are found by type, so a NamedTuple of tensors counts like a plain tuple.
    writes = CheckpointWrites(pool, pool[:16], pool[:16], 1)
    assert requires_int64_offsets(writes)


def test_requires_int64_offsets_in_compiled_backward():
    """Metadata stride inspection must survive Dynamo's backward tracing retries."""

    class OffsetCheckedIdentity(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, metadata):
            ctx.save_for_backward(metadata)
            return x.clone()

        @staticmethod
        def backward(ctx, grad):
            (metadata,) = ctx.saved_tensors
            assert not requires_int64_offsets(metadata)
            return grad, None

    x = torch.arange(4.0, requires_grad=True)
    metadata = torch.tensor([0, 4], dtype=torch.int32)
    compiled = torch.compile(OffsetCheckedIdentity.apply, fullgraph=True, backend="eager")
    output = compiled(x, metadata)
    (grad,) = torch.autograd.grad(output.sum(), (x,))
    torch.testing.assert_close(output, x)
    torch.testing.assert_close(grad, torch.ones_like(x))


@pytest.mark.parametrize("index", [700_001, -700_001])
def test_ptr_offset_preserves_caller_selected_integer_width(index):
    """Let callers retain int32 offsets or conditionally promote them to int64."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for Triton kernels")

    stride = 4096
    output = torch.empty((), device="cuda", dtype=torch.int64)

    _store_ptr_offset[(1,)](output, index, stride=stride, use_int64_offsets=False)
    wrapped_int32 = ((index * stride + 2**31) % 2**32) - 2**31
    assert output.item() == wrapped_int32

    _store_ptr_offset[(1,)](output, index, stride=stride, use_int64_offsets=True)
    assert output.item() == index * stride


@triton.jit
def _store_runtime_stride_offset(output, index, stride):
    tl.store(output, ptr_offset((index,), (stride,)))


def test_ptr_offset_accepts_runtime_strides():
    """Stride values may be runtime scalars; only the tuple arity is static."""
    output = torch.empty(1, device="cuda", dtype=torch.int64)
    for stride in (3, 12288):
        _store_runtime_stride_offset[(1,)](output, 7, stride)
        assert output.item() == 7 * stride


@triton.jit
def _store_fixed_tree_sum(x, output, M: tl.constexpr, N: tl.constexpr, W: tl.constexpr):
    o_m = tl.arange(0, M)[:, None, None]
    o_n = tl.arange(0, N)[None, :, None]
    o_w = tl.arange(0, W)[None, None, :]
    block = tl.load(x + (o_m * N + o_n) * W + o_w)
    tl.store(output + tl.arange(0, M)[:, None] * N + tl.arange(0, N)[None, :], fixed_tree_sum(block))


def _adjacent_pair_sum(x: torch.Tensor) -> torch.Tensor:
    while x.shape[-1] > 1:
        x = x.unflatten(-1, (-1, 2)).sum(-1)
    return x.squeeze(-1)


@pytest.mark.parametrize("width", [1, 2, 64, 128, 512])
def test_fixed_tree_sum_matches_adjacent_pairs_across_layouts(width):
    """Sum adjacent pairs to the same bits for each tile shape and warp count, skipping layouts
    whose values per thread only add register spills."""
    torch.manual_seed(0)
    # Spread magnitudes so a different association order would change the rounded sum.
    x = torch.randn(16, 16, width, device="cuda") * torch.logspace(-8, 8, width, device="cuda")
    expected = _adjacent_pair_sum(x)
    for m, n in ((16, 16), (4, 16), (1, 16), (1, 1)):
        for num_warps in (1, 4, 8):
            # Past 512 values per thread a layout only spills registers (and compiles for up to
            # 25 s); narrower widths keep each tile shape and wider tiles keep each warp count.
            if m * n * width > 512 * 32 * num_warps:
                continue
            output = torch.empty(16, 16, device="cuda")
            for i in range(0, 16, m):
                for j in range(0, 16, n):
                    _store_fixed_tree_sum[(1,)](
                        x[i : i + m, j : j + n].contiguous(),
                        output[i : i + m, j : j + n],
                        M=m,
                        N=n,
                        W=width,
                        num_warps=num_warps,
                    )
            assert torch.equal(output, expected), (m, n, num_warps)


def test_grid_limit_violation_reports_the_first_limit_a_grid_passes(monkeypatch):
    """CUDA caps each grid axis and Triton's NVIDIA launcher the block product; HIP also caps the
    threads along axis 0."""
    device = torch.device("cuda", 0)
    monkeypatch.setattr(torch.version, "hip", None)
    for grid in ((2**31 - 1,), (1, 65535, 32767), (2**15, 2**16 - 1), (2**10, 2**10, 2**11 - 1)):
        assert grid_limit_violation(grid, device, num_warps=4) is None, grid
    assert "2147483648 thread blocks on grid axis 0" in grid_limit_violation((2**31,), device, 1)
    assert "65536 thread blocks on grid axis 1" in grid_limit_violation((1, 65536), device, 1)
    assert "65536 thread blocks on grid axis 2" in grid_limit_violation((1, 1, 65536), device, 1)
    assert "2147483648 thread blocks in total" in grid_limit_violation((2**16, 2**15), device, 1)
    assert "2147483648 thread blocks in total" in grid_limit_violation((2**10, 2**10, 2**11), device, 1)
    monkeypatch.setattr(torch.version, "hip", "7.0")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(warp_size=64))
    assert grid_limit_violation((2**26 - 1,), device, 1) is None
    assert "4294967296 threads on grid axis 0" in grid_limit_violation((2**24,), device, 4)
