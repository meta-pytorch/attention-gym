# Copyright (c) 2025 Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause AND Apache-2.0
#
# Ragged box loads and stores: BSD-3-Clause (repository LICENSE). The TMA box helpers below are
# adapted from the Apache-2.0 cudnn-frontend v1.30.0 GDN kernels; see LICENSING.md, LICENSE.txt
# and NOTICE.

"""TMA boxes of packed token/head/channel tensors for the linear attention kernels.

Ragged boxes clip at each sequence's end through ``attn_gym.warpdrive.ragged_tma``, whose
docstring gives the descriptor scheme, its measured alternatives and why every base stays at
its tensor.
"""

import cutlass
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass import cute
from cutlass.cute.nvgpu import cpasync

from attn_gym.warpdrive.compat import LayoutEnum
from attn_gym.warpdrive.ragged_tma import RaggedTma, make_ragged_tma, slot_region, tail_rows


def swizzled_box(dtype, rows: int, cols: int) -> cute.ComposedLayout:
    """The row-major, 128-byte swizzled ``(rows, cols)`` SMEM layout of one TMA box."""
    box = sm100_utils.make_smem_layout_epi(dtype, LayoutEnum.ROW_MAJOR, (rows, cols), 1)
    return cute.select(box, mode=[0, 1])


def token_major(tensor: cute.Tensor) -> cute.Tensor:
    """A packed ``(tokens, heads, d)`` tensor as the ``(token, d, head)`` view its boxes tile."""
    return cute.make_tensor(tensor.iterator, cute.select(tensor.layout, mode=[0, 2, 1]))


def _box_shape(box):
    return cute.size(box, mode=[0]), cute.size(box, mode=[1])


def make_ragged_tmas(op, tensors, box, slots, keys, first_index=0):
    """Descriptors for packed token/head/channel tensors in consecutive slot regions."""
    rows, cols = _box_shape(box)
    return tuple(
        make_ragged_tma(op, token_major(t), box, rows, cols, slot_region(slots, i, rows, keys))
        for i, t in enumerate(tensors, first_index)
    )


@cute.jit
def smem_box(dtype: cutlass.Constexpr, addr, layout) -> cute.Tensor:
    """The ``layout`` SMEM tensor of ``dtype`` at 1024-byte aligned 32-bit shared ``addr``."""
    ptr = cute.make_ptr(dtype, addr, cute.AddressSpace.smem, assumed_align=1024)
    return cute.make_tensor(ptr, layout)


def flat_smem_tile(dtype, addr, edge):
    """Flat view of a square SMEM tile for the inverse's explicitly swizzled accesses."""
    return smem_box(dtype, addr, cute.make_layout(edge * edge))


def stage_boxes(ring, stage, box):
    """Column boxes laid end-to-end in one stage of a compact (elements, stages) ring."""
    dtype = ring.element_type
    box_elems = cute.size(box)
    stage_elems = ring.shape[0]
    base = ring.iterator.toint() + stage * (stage_elems * dtype.width // 8)
    return (
        smem_box(dtype, base + col * (box_elems * dtype.width // 8), box)
        for col in range(stage_elems // box_elems)
    )


def ragged_load_boxes(rt, rows, head, boxes, barrier, desc):
    """Load the head's (start, valid) rows into consecutive boxes; zero-fill invalid rows."""
    for col, dst in enumerate(boxes):
        ragged_load(rt, dst, *rows, head, col, barrier, *_box_shape(dst), desc)


def ragged_store_boxes(rt, rows, head, boxes, desc):
    """Store consecutive column boxes, dropping rows past the sequence end."""
    for col, src in enumerate(boxes):
        ragged_store(rt, src, *rows, head, col, *_box_shape(src), desc)


def load_boxes(atom, src, boxes, barrier):
    """Load consecutive column boxes from an unclipped TMA coordinate view."""
    for col, dst in enumerate(boxes):
        tma_box_load(atom, cute.local_tile(src, _box_shape(dst), (0, col)), dst, barrier)


@cute.jit
def _box_partition(atom, smem: cute.Tensor, gmem: cute.Tensor):
    return cpasync.tma_partition(
        atom, 0, cute.make_layout(1), cute.group_modes(smem, 0, 2), cute.group_modes(gmem, 0, 2)
    )


@cute.jit
def tma_box_load(atom, gmem: cute.Tensor, smem: cute.Tensor, barrier):
    """TMA the box ``gmem`` (a tile of ``atom``'s coordinate view) into ``smem``, completing
    on ``barrier``."""
    s, g = _box_partition(atom, smem, gmem)
    cute.copy(atom, g, s, tma_bar_ptr=barrier)


@cute.jit
def tma_box_store(atom, smem: cute.Tensor, gmem: cute.Tensor):
    """TMA-store the SMEM box ``smem`` to the tile ``gmem`` of ``atom``'s coordinate view."""
    s, g = _box_partition(atom, smem, gmem)
    cute.copy(atom, s, g)


@cute.jit
def _partition(rt: RaggedTma, smem: cute.Tensor, start, valid, head, col_box, edge, cols):
    rows = tail_rows(rt.view, start, start + valid, edge)[None, None, head]
    return _box_partition(rt.atom, smem, cute.local_tile(rows, (edge, cols), (0, col_box)))


@cute.jit
def ragged_load(
    rt: RaggedTma,
    dst: cute.Tensor,
    start,
    valid,
    head,
    col_box,
    barrier,
    edge: cutlass.Constexpr[int],
    cols: cutlass.Constexpr[int],
    desc=None,
):
    """TMA column box ``col_box`` of the tokens ``[start, start + valid)`` of head ``head`` into
    the ``(edge, cols)`` SMEM box ``dst``, completing on ``barrier``; rows ``>= valid`` load as
    zeros. ``desc``: the item's ``segment_descriptors`` entry for ``rt``; None issues through
    the shared descriptor, which clips a box ending before token ``edge`` only there."""
    s, g = _partition(rt, dst, start, valid, head, col_box, edge, cols)
    cute.copy(rt.atom, g, s, tma_bar_ptr=barrier, tma_desc_ptr=desc)


@cute.jit
def ragged_store(
    rt: RaggedTma,
    src: cute.Tensor,
    start,
    valid,
    head,
    col_box,
    edge: cutlass.Constexpr[int],
    cols: cutlass.Constexpr[int],
    desc=None,
):
    """TMA-store the ``(edge, cols)`` SMEM box ``src`` to column box ``col_box`` of the tokens
    ``[start, start + valid)`` of head ``head``; rows ``>= valid`` drop. ``desc`` as in
    ``ragged_load``."""
    s, g = _partition(rt, src, start, valid, head, col_box, edge, cols)
    cute.copy(rt.atom, s, g, tma_desc_ptr=desc)
