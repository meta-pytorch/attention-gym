"""Shared CuTeDSL tensor-layout utility tests."""

from __future__ import annotations

import pytest
import torch

from attn_gym._backends.cute.utils import (
    align_tensor_base,
    cute_dtype,
    normalize_compact_tensor,
    requires_int64_abi,
    tensor_supports_contiguous_dim,
)
from attn_gym._backends.layout import layout_overlaps
from attn_gym.warpdrive.cache import make_fake_strided_tensor


@pytest.mark.parametrize(
    ("dtype", "name"), [(torch.float16, "fp16"), (torch.bfloat16, "bf16"), (torch.float32, "fp32")]
)
def test_cute_dtype_names_identify_the_same_storage_type(dtype, name):
    expected = cute_dtype(dtype)
    assert expected.name == name
    for spelling in (name, str(dtype).removeprefix("torch."), expected.cute_type):
        assert cute_dtype(spelling) == expected


def test_tensor_supports_contiguous_dim_tracks_slice_alignment():
    """Separate logical contiguity from the alignment promised to codegen."""
    compact = torch.empty(2, 3, 128)
    assert tensor_supports_contiguous_dim(compact, alignment_bytes=16)

    misaligned_storage = torch.empty(compact.numel() + 1)
    misaligned = misaligned_storage[1:].view_as(compact)
    assert misaligned.is_contiguous()
    assert tensor_supports_contiguous_dim(misaligned, alignment_bytes=4)
    assert not tensor_supports_contiguous_dim(misaligned, alignment_bytes=16)

    outer_strided = torch.empty(2, 3, 2, 128)[:, :, 0, :]
    assert not outer_strided.is_contiguous()
    assert tensor_supports_contiguous_dim(outer_strided, alignment_bytes=16)

    last_dim_strided = torch.empty(2, 3, 256)[..., ::2]
    assert not tensor_supports_contiguous_dim(last_dim_strided, alignment_bytes=4)


def test_align_tensor_base_only_copies_a_misaligned_origin():
    storage = torch.arange(30, dtype=torch.int32)
    aligned = storage[:25].view(5, 5)[:, :3]
    assert align_tensor_base(aligned) is aligned  # outer stride is 20 bytes
    shifted = storage[1:]
    copied = align_tensor_base(shifted)
    assert copied.data_ptr() % 16 == 0
    torch.testing.assert_close(copied, shifted)


def test_normalize_compact_tensor_copies_only_when_the_copy_changes_the_layout():
    """A copy is dense with an aligned base; inputs already in that layout come back unchanged."""
    allocation = torch.arange(4 * 1024 + 32, dtype=torch.float32)
    storage = allocation[(-allocation.data_ptr() % 128) // 4 :]  # 128-byte aligned origin
    four_heads = storage[:2048].view(1, 512, 4)  # 16-byte rows no copy can realign
    assert normalize_compact_tensor(four_heads) is four_heads
    aligned_rows = storage[:4096].as_strided((1, 32, 128), (32, 128, 1))  # aligned slices, odd size-one stride
    assert normalize_compact_tensor(aligned_rows) is aligned_rows

    shifted = storage[1:2049].view(1, 512, 4)  # misaligned base
    odd_unit_stride = storage[:2048].as_strided((1, 512, 4), (7, 4, 1))  # contiguous, size-one stride differs
    transposed = storage[:2048].view(4, 512).t()
    for tensor in (shifted, odd_unit_stride, transposed):
        copied = normalize_compact_tensor(tensor)
        assert copied.data_ptr() != tensor.data_ptr()
        assert copied.stride() == torch.empty_like(tensor, memory_format=torch.contiguous_format).stride()
        assert torch.equal(copied, tensor)


def test_make_fake_strided_tensor_keeps_only_one_static_stride():
    """Encode the common dynamic-outer-stride, contiguous-inner-mode ABI."""
    from cutlass import Float16, cute

    fake = make_fake_strided_tensor(
        Float16,
        (cute.sym_int(), 3, 128),
        stride_divisibility=8,
        use_int64_strides=False,
    )
    assert fake.stride[-1] == 1
    assert fake._assumed_align == 16
    assert "div=8" in str(fake)


@pytest.mark.parametrize("use_int64_strides", [False, True])
def test_make_fake_strided_tensor_all_dynamic(use_int64_strides):
    """Scalar-load tensors need no unit stride or stronger-than-element base alignment."""
    from cutlass import Float16, cute

    fake = make_fake_strided_tensor(
        Float16,
        (cute.sym_int(), 3, 128),
        contiguous_dim=None,
        use_int64_strides=use_int64_strides,
    )
    assert fake._assumed_align == 2
    assert all(stride.width == (64 if use_int64_strides else 32) for stride in fake.stride)
    assert all(stride.divisibility == 1 for stride in fake.stride)


@pytest.mark.parametrize(
    ("shape", "strides", "overlaps"),
    [
        ((2, 3), (3, 1), False),  # contiguous
        ((4, 5), (0, 1), True),  # an expanded dimension
        ((3, 4), (2, 1), True),  # rows step less than they span
        ((2, 3), (1, 2), False),  # column-major
        ((1, 4), (0, 1), False),  # size-1 dimensions never step
        ((0, 4), (0, 1), False),  # empty
        ((), (), False),
        # Sufficient, not necessary: injective (0, 2, 4, 3, 5, 7) but nested-reach fails.
        ((3, 2), (2, 3), True),
    ],
)
def test_layout_overlaps(shape, strides, overlaps):
    assert layout_overlaps(shape, strides) is overlaps


def test_views_into_a_packed_map_do_not_overlap():
    """Either half of a packed [C; R] map, and a head slice of it, writes each element once."""
    packed = torch.empty(5, 3, 128 + 64, 64)
    for view in (packed[:, :, :128], packed[:, :, 128:], packed[:, 1:, 128:]):
        assert not layout_overlaps(view.shape, view.stride())
    broadcast = packed[:, :1].expand(5, 3, -1, -1)
    assert layout_overlaps(broadcast.shape, broadcast.stride())


@pytest.mark.parametrize(
    ("shape", "strides", "wide"),
    [
        ((2, 2**30), (2**30, 1), False),  # cosize 2**31, the int32 ABI's last fit
        ((2**31 - 1,), (1,), False),
        ((2**31,), (1,), False),
        ((2**31 + 1,), (1,), True),
        ((3, 4), (2**30, 1), True),  # a reachable offset past it
        ((1, 4), (2**31, 1), True),  # an unreachable stride TVM-FFI still exposes
        ((0, 2**31), (2**31, 1), True),
        ((0, 3), (1, 2**31 - 1), False),  # empty: no offset is reachable
    ],
)
def test_requires_int64_abi_bounds_cosize_and_every_stride(shape, strides, wide):
    tensor = torch.empty_strided(shape, strides, device="meta")
    assert requires_int64_abi(None, torch.empty(4, device="meta"), tensor) is wide
