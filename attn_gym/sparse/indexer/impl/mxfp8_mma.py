# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Block-scaled K @ Q tile shared by the dense and paged MXFP8 indexers."""

import cutlass
import cutlass.utils.blockscaled_layout as blockscaled_utils
from cutlass import Float8E8M0FNU, cute
from cutlass.cute.nvgpu import tcgen05

SCALE_GROUP = 32


@cute.jit
def scale_layouts(tiled_mma, mma_tile, sKsf: cute.Tensor, sQsf: cute.Tensor):
    k_layout = blockscaled_utils.make_tmem_layout_sfa(
        tiled_mma, mma_tile, SCALE_GROUP, sKsf[(None, None, None, 0)].layout
    )
    q_layout = blockscaled_utils.make_tmem_layout_sfb(
        tiled_mma, mma_tile, SCALE_GROUP, sQsf[(None, None, None, 0)].layout
    )
    return k_layout, q_layout


@cute.jit
def scale_tensor(ptr, layout, cols: cutlass.Constexpr):
    tensor = cute.make_tensor(cute.recast_ptr(ptr, dtype=Float8E8M0FNU), layout)
    assert tcgen05.find_tmem_tensor_col_offset(tensor) == cols
    return tensor


@cute.jit
def score_tile(
    tiled_mma,
    k_full,
    q_full,
    blocks: cutlass.Constexpr,
    ksf: cute.Tensor,
    qsf: cute.Tensor,
    dest: cute.Tensor,
):
    for d in cutlass.range_constexpr(blocks):
        issue = tiled_mma.with_()
        issue.set(tcgen05.Field.ACCUMULATE, d != 0)
        issue.set(tcgen05.Field.SFA, ksf[(None, None, d)].iterator)
        issue.set(tcgen05.Field.SFB, qsf[(None, None, d)].iterator)
        cute.gemm(
            issue,
            dest,
            k_full.view("K", None, None, d, read=True, by="umma"),
            q_full.view("Q", None, None, d, read=True, by="umma"),
            dest,
        )
