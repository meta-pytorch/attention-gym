# Copyright (c) 2026 Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Host-only layout checks for KDA solve operands."""

import pytest

pytest.importorskip("cutlass.cute")

from cutlass import BFloat16, Float16, Float32
from cutlass._mlir import ir

from attn_gym.linear._delta_rule.warpdrive.kda_common import B_T, solve_smem_layout


def _solve_offset(rows, cols, tf32):
    """Element offset in the prep record: K-major TF32 or 32-byte swizzled IO."""
    if tf32:
        return 4 * (rows % 8) + 128 * (rows // 8) + cols % 4 + 32 * (cols // 4)
    return rows * B_T + ((cols // 8) ^ ((rows >> 2) & 1)) * 8 + cols % 8


def test_solve_ring_offsets():
    """The layout shared by T^-1 and A must match the prep record's layout formula."""
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.create()
        with ir.InsertionPoint(module.body):
            for dtype in (BFloat16, Float16, Float32):
                tf32 = dtype is Float32
                layout = solve_smem_layout(dtype, 2)
                if not tf32:
                    # Warpdrive puts the swizzle on the pointer, in bytes rather than elements.
                    swizzle = layout.inner
                    mask = ((1 << swizzle.num_bits) - 1) << swizzle.num_base
                    assert layout.offset == 0
                for stage in range(2):
                    for row in range(B_T):
                        for col in range(B_T):
                            coord = (row, col, stage)
                            if tf32:
                                byte = 4 * layout(coord)
                            else:
                                byte = 2 * layout.outer(coord)
                                byte ^= (byte >> swizzle.num_shift) & mask
                            expected = stage * B_T * B_T + _solve_offset(row, col, tf32)
                            assert byte == expected * (dtype.width // 8), (dtype, coord)
