# SPDX-License-Identifier: BSD-3-Clause

"""A call's scratch buffers: typed views of one allocation.

One rule (``_layout``) places the views for Torch (``carve``, ``torch_views``) and inside a
compiled launch (``cute_views``). A launch that makes its own views takes the allocation as one
operand, which saves the host time of building and passing a tensor per buffer."""

from __future__ import annotations

import functools

import cutlass
import cutlass.torch
import torch
from cutlass import Int32, Int64, cute

from attn_gym.warpdrive.primitives.ragged_tma import DESCRIPTOR_WORDS, tma_slot_rows

from .common import WORK_ITEM_FIELDS
from .work_tables import chunk_scratch_rows

# A scratch buffer's ``(shape, dtype)``.
Spec = tuple[tuple[int, ...], torch.dtype]
# Byte alignment of every view; the TMA descriptor slots and KDA's prep operands assume 128.
SCRATCH_ALIGN = 128
CUTE_TYPES = {cutlass.torch.dtype(ty): ty for ty in (Int32, Int64, cutlass.Float16, cutlass.BFloat16, cutlass.Float32)}


def _layout(specs):
    """The allocation's bytes, and per spec its byte offset and compact strides (None for None).
    Sizes are host ints, or Int64 values inside a compiled launch."""
    layout, end = [], 0
    for spec in specs:
        if spec is None:
            layout.append(None)
            continue
        shape, dtype = spec
        strides, step, count = [], 1, 1
        for size in reversed(shape):
            strides.append(step)
            step = step * (max(size, 1) if isinstance(size, int) else size)
            count = count * size
        layout.append((end, tuple(reversed(strides))))
        end = end + (count * dtype.itemsize + SCRATCH_ALIGN - 1) // SCRATCH_ALIGN * SCRATCH_ALIGN
    return end, layout


# For the calls that repeat a shape, such as fixed-batch decode steps.
host_layout = functools.lru_cache(maxsize=256)(_layout)


def carve(device, *specs: Spec | None) -> tuple[torch.Tensor | None, ...]:
    """``torch_views`` of a new, uninitialized allocation. The sizes come from host shapes, never
    from device contents, so a CUDA-graph capture replays the same buffer."""
    nbytes, _ = host_layout(specs)
    return torch_views(torch.empty(nbytes, dtype=torch.uint8, device=device), specs)


def torch_views(buffer: torch.Tensor, specs: tuple[Spec | None, ...]) -> tuple[torch.Tensor | None, ...]:
    """One compact, ``SCRATCH_ALIGN``-aligned view of the byte tensor ``buffer`` per spec."""
    typed, views = {}, []
    for spec, part in zip(specs, host_layout(specs)[1], strict=True):
        if spec is None:
            views.append(None)
            continue
        (shape, dtype), (offset, strides) = spec, part
        if dtype not in typed:
            typed[dtype] = buffer.view(dtype)
        views.append(typed[dtype].as_strided(shape, strides, offset // dtype.itemsize))
    return tuple(views)


def cute_views(buffer: cute.Tensor, specs: dict[str, Spec | None], use_int64_offsets: bool) -> dict:
    """``torch_views`` by name inside a ``@cute.jit`` host. Runtime sizes are Int64, so offsets into
    the allocation and strides never wrap; the views' extents take the launch's extent width."""
    extent = Int64 if use_int64_offsets else Int32
    base = buffer.iterator.toint()
    views = {}
    for (name, spec), part in zip(specs.items(), _layout(specs.values())[1], strict=True):
        if spec is None:
            views[name] = None
            continue
        (shape, dtype), (offset, strides) = spec, part
        ptr = cute.make_ptr(CUTE_TYPES[dtype], base + offset, cute.AddressSpace.gmem, assumed_align=SCRATCH_ALIGN)
        shape = tuple(size if isinstance(size, int) else extent(size) for size in shape)
        views[name] = cute.make_tensor(ptr, cute.make_layout(shape, stride=strides))
    return views


def warmup_specs(
    tokens, num_seqs, heads_out, item_rows, *, b_t: int, tiles_per_head: int, slot_tensors: int, split: bool
) -> dict[str, Spec | None]:
    """The scratch every warmup or uncut forward uses, for host or launch sizes. ``work_count`` comes
    first: ``testing.warpdrive.record_work_counts`` reads it there."""
    items = (item_rows, WORK_ITEM_FIELDS), torch.int32
    chunks = (chunk_scratch_rows(tokens, num_seqs, b_t), heads_out), torch.float32
    return {
        "work_count": ((1,), torch.int32),
        "scheduler": ((2,), torch.int32),
        "work_items": items,
        "item_scratch": items if split else None,
        "chunk_scratch": chunks if split else None,
        "tma_slots": ((tma_slot_rows(slot_tensors, b_t, heads_out * tiles_per_head), DESCRIPTOR_WORDS), torch.int64),
    }
