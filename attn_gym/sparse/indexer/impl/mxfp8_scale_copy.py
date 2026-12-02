# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Native MX scale-factor transfer from CUTLASS's dense_blockscaled_gemm_persistent.py."""

from cutlass import Float8E8M0FNU, cute
from cutlass.cute.nvgpu import tcgen05


@cute.jit
def copy_scales(source: cute.Tensor, destination: cute.Tensor):
    """Partition one native SF stage for a warp's SMEM-to-TMEM copy."""
    atom = cute.make_copy_atom(tcgen05.Cp4x32x128bOp(tcgen05.CtaGroup.ONE), Float8E8M0FNU)
    dest = cute.filter_zeros(destination)
    tiled_copy = tcgen05.make_s2t_copy(atom, dest)
    thread = tiled_copy.get_slice(0)
    source_desc = tcgen05.get_s2t_smem_desc_tensor(
        tiled_copy, thread.partition_S(cute.filter_zeros(source))
    )
    cute.copy(tiled_copy, source_desc, thread.partition_D(dest))
