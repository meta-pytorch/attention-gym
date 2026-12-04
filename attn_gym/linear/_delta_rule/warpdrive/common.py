# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Storage and routing vocabulary shared by GDN/KDA planners and kernels.

Keep this module independent of the kernels and the planner: its source enters each
consumer's compile key, even when only a column index is imported.
"""

from itertools import pairwise

import cutlass
import cutlass.torch
import torch
from cutlass import Int32, cute

from attn_gym.linear._delta_rule.wd_support import IO_DTYPE_NAMES

GDN_B_T = 64
KDA_B_T = 16
BOX = 64  # 16-bit elements per 128-byte swizzle row
RCP_LN2 = 1.4426950408889634  # natural-log gates -> the scan's log2 domain

TORCH_NAMES = {**IO_DTYPE_NAMES, torch.float32: "fp32"}
CUTE_DTYPES = {
    TORCH_NAMES[cutlass.torch.dtype(dtype)]: dtype
    for dtype in (cutlass.Float16, cutlass.BFloat16, cutlass.Float32)
}
IO_CUTE_DTYPES = {name: CUTE_DTYPES[name] for name in IO_DTYPE_NAMES.values()}
IO_NAMES = {dtype: name for name, dtype in IO_CUTE_DTYPES.items()}
CUTE_NAMES = {dtype: name for name, dtype in CUTE_DTYPES.items()}
STATE_NAMES = {dtype: TORCH_NAMES[dtype] for dtype in (torch.float32, torch.bfloat16)}

WORK_ITEM_FIELDS = 10
(
    BATCH,
    HEAD,
    WRITE_START,
    WRITE_END,
    COMPUTE_START,
    COMPUTE_END,
    BATCH_START,
    BATCH_END,
    FINAL_DST,
    DSTATE_DST,
) = range(WORK_ITEM_FIELDS)


def chunk_series_rows(tokens: int, seqs: int, b_t: int) -> int:
    """Padded capacity, or the base row of sequence ``seqs`` starting at ``tokens``."""
    return tokens // b_t + seqs


@cute.jit
def chunk_row(start, batch, chunk, b_t: cutlass.Constexpr[int]):
    """Device address of a chunk in a padded series of inverse tiles or checkpoints."""
    return chunk_series_rows(start, batch, b_t) + chunk


def uncut_work_items(
    cu_seqlens: torch.Tensor, heads: int, tiles_per_head: int = 1, *, b_t: int, dstate_dst: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """Host oracle: uncut items in longest-first order and their count.

    Each nonempty sequence owns one item per tiled head. ``dstate_dst`` routes its initial
    state gradient back to that sequence; otherwise the destination is disabled (-1).
    """
    offsets = cu_seqlens.tolist()
    rows = []
    for batch, (start, end) in enumerate(pairwise(offsets)):
        chunks = (end - start + b_t - 1) // b_t
        if chunks:
            dest = batch if dstate_dst else -1
            for head in range(heads * tiles_per_head):
                rows.append([batch, head, 0, chunks, 0, chunks, start, end, batch, dest])
    rows.sort(key=lambda row: row[WRITE_END], reverse=True)
    device = cu_seqlens.device
    items = torch.tensor(rows or [[0] * WORK_ITEM_FIELDS], dtype=torch.int32, device=device)
    return items, torch.tensor([len(rows)], dtype=torch.int32, device=device)


@cute.jit
def resolve_paged_state(batch, state_indices, has_initial_state):
    """Return (slot, active, load_initial, clear_empty). Non-positive routes are null. A fresh
    slot starts at zero and, for an empty sequence, must be cleared. Without routes each
    sequence owns its batch slot.
    """
    slot = batch
    active = cutlass.Boolean(True)
    load_initial = cutlass.Boolean(True)
    clear_empty = cutlass.Boolean(False)
    if cutlass.const_expr(state_indices is not None):
        route = state_indices[batch]
        active = route > 0
        slot = route if active else Int32(0)
        load_initial = active
        if cutlass.const_expr(has_initial_state is not None):
            load_initial = active and has_initial_state[batch] != 0
            clear_empty = active and has_initial_state[batch] == 0
    return slot, active, load_initial, clear_empty
