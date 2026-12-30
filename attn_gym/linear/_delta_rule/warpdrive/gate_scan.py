# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Derived from cudnn-frontend v1.30.0 (python/cudnn/linear_attention/frost/kernel/gdn_*_f16.py
# gate loads), moved by Attention Gym in 2026 out of the warpdrive GDN kernels into one helper.

"""The GDN kernels' 64-token gate scan and zero-filling beta copy, each over one warp.

Each lane owns tokens ``lane`` and ``lane + 32`` of the chunk. The natural-log gates move to the
log2 domain through one packed multiply (the opaque zero keeps ``RCP_LN2`` a register operand
of the packed asm), each 32-token column runs an inclusive ``shfl_up`` scan, and the second
column then adds the first column's total.
"""

import cutlass
from cutlass import Float32, cute

from .common import RCP_LN2
from .gdn_raw import natural_log_gate
from .ptx import fmul2, opaque_f32_zero, shfl_idx, shfl_up


@cute.jit
def log2_cumsum(g0, g1, lane):
    """Inclusive 64-token cumsum of the log2 gate from this lane's fp32 natural-log gates of
    tokens ``lane`` (``g0``) and ``lane + 32`` (``g1``); returns the lane's two prefix sums."""
    rcp_ln2 = opaque_f32_zero() + Float32(RCP_LN2)
    g = list(fmul2(g0, g1, rcp_ln2, rcp_ln2))
    for offset in [1, 2, 4, 8, 16]:
        for col in cutlass.range_constexpr(2):
            n = shfl_up(g[col], offset)
            if lane >= offset:
                g[col] = g[col] + n
    g[1] += shfl_idx(g[0], 31)
    return g[0], g[1]


@cute.jit
def chunk_log2_cumsum(gate: cute.Tensor, head, start, end, lane, raw_params=None):
    """``log2_cumsum`` of the chunk of ``(token, head)`` natural-log ``gate`` (raw with the head's
    ``gdn_raw.gate_params``) starting at token ``start``; tokens at or past ``end`` add nothing (their loads
    clamp to token ``end - 1``)."""
    toks = [start + lane + 32 * col for col in range(2)]
    valid = [t < end for t in toks]
    raw = [gate[cutlass.min(t, end - 1), head] for t in toks]
    zero = Float32(0.0)
    g = [natural_log_gate(raw[i], raw_params) if valid[i] else zero for i in range(2)]
    return log2_cumsum(g[0], g[1], lane)


@cute.jit
def copy_beta(stage: cute.Tensor, beta: cute.Tensor, head, lane, tokens, valid):
    """Copy this lane's two FP32 beta scalars, zero-filling the tail of the stage.
    The caller completes the copies, for example through a ``CpAsync`` channel's commit."""
    atom = cute.make_copy_atom(cute.nvgpu.cpasync.CopyG2SOp(), Float32, num_bits_per_copy=32)
    pred = cute.make_rmem_tensor((1,), cutlass.Boolean)
    for col in cutlass.range_constexpr(2):
        src = cute.local_tile(beta[None, head], (1,), (tokens[col],))
        dst = cute.local_tile(stage, (1,), (lane + 32 * col,))
        pred[0] = valid[col]
        cute.copy(atom, src, dst, pred=pred)
