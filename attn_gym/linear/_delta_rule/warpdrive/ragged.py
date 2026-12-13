# Copyright (c) 2025 Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Ragged TMA of packed ``(tokens, heads, d)`` tensors for the linear attention kernels.

Boxes clip at each sequence's end through ``attn_gym.warpdrive.primitives.ragged_tma``, whose
docstring gives the descriptor scheme, its measured alternatives and why every base stays at its
tensor; the generic box layouts and copies live in ``attn_gym.warpdrive.primitives.tma_tiles``.
"""

from cutlass import cute

from attn_gym.warpdrive.primitives.ragged_tma import make_ragged_tma


def token_major(tensor: cute.Tensor) -> cute.Tensor:
    """A packed ``(tokens, heads, d)`` tensor as the ``(token, d, head)`` view its boxes tile."""
    return cute.make_tensor(tensor.iterator, cute.select(tensor.layout, mode=[0, 2, 1]))


def make_ragged_tmas(op, tensors, box, slots, keys, first_index=0):
    """``RaggedTma``s of packed token/head/channel tensors, ragged tensors ``first_index``,
    ``first_index + 1``, ... of the slot buffer ``slots``."""
    return tuple(
        make_ragged_tma(op, token_major(t), box, slots, keys, index=i)
        for i, t in enumerate(tensors, first_index)
    )
