"""Conservative storage-overlap checks for preallocated sparse-attention output buffers."""

from __future__ import annotations

import torch

from attn_gym._backends.layout import layout_overlaps, storage_cosize


def has_internal_overlap(t: torch.Tensor) -> bool:
    """Return whether two distinct indices in ``t`` may address the same storage element."""
    if t.numel() <= 1:
        return False
    return layout_overlaps(t.shape, [abs(s) for s in t.stride()])


def tensor_byte_span(t: torch.Tensor, nbytes: int | None = None) -> tuple[int, int] | None:
    """Return the conservative reachable ``[lo, hi)`` device byte span of ``t``."""
    if nbytes is not None:
        if nbytes <= 0:
            return None
        start = t.data_ptr()
        return start, start + nbytes
    if t.numel() == 0:
        return None
    itemsize = t.element_size()
    base = t.data_ptr()
    strides = t.stride()
    if all(s >= 0 for s in strides):
        return base, base + storage_cosize(t.shape, strides) * itemsize
    lo_off = 0
    hi_off = 0
    for size, stride in zip(t.shape, strides, strict=True):
        if size > 1:
            delta = (size - 1) * stride
            if delta < 0:
                lo_off += delta
            else:
                hi_off += delta
    return base + lo_off * itemsize, base + (hi_off + 1) * itemsize


def tensors_overlap(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    a_nbytes: int | None = None,
    b_nbytes: int | None = None,
) -> bool:
    """Return whether the conservative byte spans of ``a`` and ``b`` intersect on one device."""
    if a.device != b.device:
        return False
    span_a = tensor_byte_span(a, a_nbytes)
    span_b = tensor_byte_span(b, b_nbytes)
    if span_a is None or span_b is None:
        return False
    return span_a[0] < span_b[1] and span_b[0] < span_a[1]
