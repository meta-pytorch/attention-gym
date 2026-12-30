"""Storage extents and overlap checks for nonnegative-strided tensor layouts."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

import torch


def storage_cosize(shape: Sequence[int], strides: Sequence[int]) -> int:
    """Return the storage extent of a nonnegative-strided logical layout.

    Analogous to CuTe's ``cosize``: a layout with a zero-sized dimension has
    extent zero; otherwise the result is one plus the largest offset from the
    logical origin.
    """
    if len(shape) != len(strides):
        raise ValueError("shape and strides must have equal length")

    cosize = 1
    is_empty = False
    for size, stride in zip(shape, strides):
        if size < 0:
            raise ValueError("shape dimensions must be nonnegative")
        if stride < 0:
            raise ValueError("strides must be nonnegative")
        is_empty |= size == 0
        if size > 0:
            cosize += (size - 1) * stride
    return 0 if is_empty else cosize


def layout_overlaps(shape: Sequence[int], strides: Sequence[int]) -> bool:
    """Whether two indices of a nonnegative-strided layout may address one element.

    Ordered by stride, a layout is injective when each dimension of size > 1 steps past the
    ``storage_cosize`` of the dimensions inside it. This is sufficient, not necessary: an
    interleaving such as strides ``(2, 3)`` over sizes ``(3, 2)`` is injective but reported as
    overlapping. Writes through views of one buffer need no more than this.
    """
    inner_shape: list[int] = []
    inner_strides: list[int] = []
    for stride, size in sorted(zip(strides, shape)):
        if size > 1 and stride < storage_cosize(inner_shape, inner_strides):
            return True
        inner_shape.append(size)
        inner_strides.append(stride)
    return False


def _byte_rows(tensor: torch.Tensor) -> tuple[int, int, int, int]:
    """Return ``(first byte address, row stride, rows, row span)`` in bytes. Rows run along the
    first axis left after dropping leading size-one axes and merging leading axes that step over
    whole rows of the next; a row spans from its first to its last byte."""
    sizes, strides = list(tensor.shape), list(tensor.stride())
    while len(sizes) > 1 and (sizes[0] == 1 or strides[0] == sizes[1] * strides[1]):
        sizes[1] *= sizes[0]
        del sizes[0], strides[0]
    rows, row_stride = (sizes[0], strides[0]) if sizes else (1, 0)
    span = 1 + sum((size - 1) * stride for size, stride in zip(sizes[1:], strides[1:], strict=True))
    element_size = tensor.element_size()
    return tensor.data_ptr(), row_stride * element_size, rows, span * element_size


def tensors_overlap(left: torch.Tensor, right: torch.Tensor) -> bool:
    """Whether two tensors may share a byte. Compares absolute byte ranges on one device, so
    separately wrapped views of one allocation (``torch.from_dlpack``) count, not only views of
    one storage. Intersecting ranges are disjoint when both are row views and, at a common divisor of
    their row strides, each row's span (first to last byte, gaps between heads included) sits in the
    other's gaps, as the padded token rows of one buffer do. Reads data pointers: call it on real tensors, eagerly or
    inside an operator."""
    if left.device != right.device or not left.numel() or not right.numel():
        return False
    # Disjoint allocations, the common case, need no layout.
    left_storage, right_storage = left.untyped_storage(), right.untyped_storage()
    if (
        left_storage.data_ptr() + left_storage.nbytes() <= right_storage.data_ptr()
        or right_storage.data_ptr() + right_storage.nbytes() <= left_storage.data_ptr()
    ):
        return False
    left_start, left_stride, left_rows, left_span = _byte_rows(left)
    right_start, right_stride, right_rows, right_span = _byte_rows(right)
    left_end = left_start + (left_rows - 1) * left_stride + left_span
    right_end = right_start + (right_rows - 1) * right_stride + right_span
    if left_end <= right_start or right_end <= left_start:
        return False
    # Rows at a stride are a subset of rows at any divisor of it (a single row fits any stride), so
    # one common divisor tests both row sets.
    strides = [stride for stride, rows in ((left_stride, left_rows), (right_stride, right_rows)) if rows > 1]
    if not strides or min(strides) <= 0:
        return True
    stride = math.gcd(*strides)
    if max(left_span, right_span) > stride:
        return True
    offset = (right_start - left_start) % stride
    return offset < left_span or stride - offset < right_span


def overlaps_any(tensor: torch.Tensor, others: Iterable[torch.Tensor | None]) -> bool:
    """Whether ``tensor`` may share a byte with any of ``others`` (``tensors_overlap``). Reads
    ``tensor``'s allocation once and skips every operand in a disjoint allocation, the common case."""
    if not tensor.numel():
        return False
    device, storage = tensor.device, tensor.untyped_storage()
    start = storage.data_ptr()
    end = start + storage.nbytes()
    for other in others:
        if other is None or other.device != device:
            continue
        other_storage = other.untyped_storage()
        other_start = other_storage.data_ptr()
        if other_start < end and start < other_start + other_storage.nbytes() and tensors_overlap(tensor, other):
            return True
    return False
