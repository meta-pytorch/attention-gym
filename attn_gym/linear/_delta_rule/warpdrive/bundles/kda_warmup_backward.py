# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# This kernel is derived from cuDNN, NVIDIA Corporation.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Modified by Attention Gym in 2026: derived from cudnn-frontend v1.30.0
# (python/cudnn/linear_attention/frost/kernel/kda_warmup_backward_f16.py); the host compiles
# through a @jit_cache function over fake TVM-FFI signatures, launching on the current Torch
# stream; upstream-only constexpr knobs pruned (safe_gate, A_log/dt_bias, beta sigmoid,
# allow_neg_eigval, Q/K L2 norm, expand_num, the log2_threshold override); Ruff formatting. Every
# launch is a warpdrive (CuTeDSL 4.6.2) kernel addressing each sequence through
# ragged descriptors: no per-batch descriptor workspaces, no checkpoint-seeded coarse series, no
# stage switches the drivers never vary.

"""One compiled launch for the KDA warmup and uncut backward at ``--opt-level 2``, the level of
every KDA module: the split-K table (warmup only), the work-table prologue (``work_tables``:
LPT order, zeroed scheduler counters), the checkpoint-series recompute (``kda_recompute``)
and the bprop (``kda_bprop``)."""

from functools import partial

import cuda.bindings.driver as cuda
import cutlass
from cutlass import cute

from attn_gym._backends.cute.utils import requires_int64_abi
from attn_gym.warpdrive.cache import compile_tvm_ffi, jit_cache
from attn_gym.warpdrive.primitives.ragged_tma import make_fake_tma_slots

from .. import kda_bprop, kda_recompute, work_tables
from ..common import KDA_B_T as B_T
from ..common import TORCH_NAMES
from ..contract import floating_tensor_dtype, get_dtype, offsets_dtype, op_dtype_name
from ..kda_common import OperandDtypes, operand_dtypes
from .tvm_ffi import (
    make_dynamic_signature_tensor,
    make_packed_operand_signature,
    token_rows,
    work_items_signature,
)


@cute.jit
def warmup_backward_host(
    split: cutlass.Constexpr,
    recompute_op: cutlass.Constexpr,
    bprop_op: cutlass.Constexpr,
    n_heads_out: cutlass.Int32,
    n_tiles: cutlass.Int32,
    ideal_chunks: cutlass.Int32,
    batch_size: cutlass.Int32,
    log2_thresh: cutlass.Float32,
    n_scan_ctas: cutlass.Int32,
    n_scan_blocks: cutlass.Int32,
    n_walk_ctas: cutlass.Int32,
    scale: cutlass.Float32,
    q: cute.Tensor,
    k: cute.Tensor,
    v: cute.Tensor,
    do: cute.Tensor,
    dq: cute.Tensor,
    dk: cute.Tensor,
    dv: cute.Tensor,
    gate: cute.Tensor,
    beta: cute.Tensor,
    cu_seqlens: cute.Tensor,
    checkpoints: cute.Tensor,
    state_in: cute.Tensor | None,
    dgate: cute.Tensor,
    dbeta: cute.Tensor,
    dstate0: cute.Tensor | None,
    dstate_in: cute.Tensor | None,
    work_items: cute.Tensor,
    work_count: cute.Tensor,
    item_scratch: cute.Tensor | None,
    chunk_scratch: cute.Tensor | None,
    scheduler_all: cute.Tensor,
    scheduler_recompute: cute.Tensor,
    scheduler_bwd: cute.Tensor,
    tma_slots: cute.Tensor,
    stream: cuda.CUstream,
) -> None:
    """``split`` is the split table's :class:`~work_tables.SplitStatic` (None: the uncut
    table); the eight scalars after the ops are its runtime values (zeros when uncut). The token
    operands and gradients arrive as ``[1, T, ...]``."""
    q, k, v, do, dq, dk, dv, gate, beta, dgate, dbeta = (
        token_rows(operand) for operand in (q, k, v, do, dq, dk, dv, gate, beta, dgate, dbeta)
    )
    heads_out = cutlass.Int32(gate.shape[1])
    if cutlass.const_expr(split is not None):
        work_tables.launch_split_table(
            split,
            n_heads_out,
            n_tiles,
            ideal_chunks,
            batch_size,
            log2_thresh,
            n_scan_ctas,
            n_scan_blocks,
            n_walk_ctas,
            gate,
            cu_seqlens,
            chunk_scratch,
            item_scratch,
            work_count,
            stream,
        )
    work_tables.launch_work_table(
        B_T,
        heads_out,
        cutlass.Int32(gate.shape[0]),
        cu_seqlens,
        item_scratch,
        work_count,
        work_items,
        scheduler_all,
        stream,
        tail_rows=dgate,
    )
    recompute_op.launch(
        k,
        v,
        gate,
        beta,
        state_in,
        checkpoints,
        work_items,
        work_count,
        scheduler_recompute,
        tma_slots,
        stream,
    )
    bprop_op.launch(
        q,
        k,
        v,
        do,
        gate,
        beta,
        checkpoints,
        dq,
        dk,
        dv,
        dgate,
        dbeta,
        dstate_in,
        dstate0,
        work_items,
        work_count,
        scheduler_bwd,
        tma_slots,
        scale,
        stream,
    )


@jit_cache
def _compile_warmup_backward(
    split: work_tables.SplitStatic | None,
    num_sms: int,
    io_dtype,
    gate_dtype,
    beta_dtype,
    state_dtype: type | None,
    cu_seqlens_dtype,
    d_k: int,
    d_v: int,
    has_dstate0: bool,
    has_dstate_in: bool,
    use_int64_offsets: bool,
    precision: OperandDtypes,
    fastmath: bool = True,
):
    """Compile the warmup / uncut backward host with symbolic extents, int64 outer strides and a
    contiguous last mode. ``use_int64_offsets`` widens the strided tensors' extents. Use the
    forward's operand dtypes for checkpoint recomputation and gradient kernels."""
    io, gate_name = op_dtype_name(io_dtype), op_dtype_name(gate_dtype)
    has_state_in = state_dtype is not None
    recompute_op = kda_recompute.KdaRecompute(
        io,
        gate_name,
        d_k,
        d_v,
        has_state_in,
        num_sms,
        fastmath,
        precision=precision,
    )
    bprop_op = kda_bprop.KdaBprop(
        io,
        gate_name,
        d_k,
        d_v,
        has_state_in,
        has_dstate_in,
        has_dstate0,
        num_sms,
        fastmath,
        precision=precision,
    )
    static = (
        num_sms,
        d_k,
        d_v,
        has_dstate0,
        has_dstate_in,
        use_int64_offsets,
    )
    dtype_names = "_".join(
        "none" if dtype is None else dtype.__name__.lower()
        for dtype in (io_dtype, gate_dtype, beta_dtype, state_dtype, cu_seqlens_dtype)
    )
    split_tag = "none" if split is None else "_".join(str(v) for v in split)
    name = (
        "kda_warmup_backward_"
        + "_".join(str(int(flag)) for flag in static)
        + f"_{dtype_names}_split_{split_tag}"
        + ("" if fastmath else "_nofm")
    )
    tensor = partial(make_dynamic_signature_tensor, use_int64_offsets=use_int64_offsets)
    operand = partial(make_packed_operand_signature, use_int64_offsets=use_int64_offsets)
    counter = partial(tensor, cutlass.Int32, 1, assumed_align=4)
    # Backward compact tables keep int32 extents even when strided operands use the wide ABI.
    table_extent = cute.sym_int
    return compile_tvm_ffi(
        warmup_backward_host,
        split,
        recompute_op,
        bprop_op,
        *(cutlass.Int32(0) for _ in range(4)),
        cutlass.Float32(0),
        *(cutlass.Int32(0) for _ in range(3)),
        cutlass.Float32(0),
        *(operand(io_dtype, 4) for _ in range(7)),  # q, k, v, do, dq, dk, dv
        operand(gate_dtype, 4),
        operand(beta_dtype, 3, assumed_align=4),
        tensor(cu_seqlens_dtype, 1, assumed_align=cu_seqlens_dtype.width // 8),
        tensor(io_dtype, 4),  # checkpoints
        tensor(state_dtype, 4),  # state_in
        operand(gate_dtype, 4),  # dgate
        operand(beta_dtype, 3, assumed_align=4),  # dbeta
        tensor(cutlass.Float32, 4) if has_dstate0 else None,
        tensor(cutlass.Float32, 4) if has_dstate_in else None,
        work_items_signature(table_extent()),
        counter(),  # work_count
        work_items_signature(table_extent()) if split else None,
        tensor(cutlass.Float32, 2, assumed_align=4) if split else None,  # chunk_scratch
        *(counter() for _ in range(3)),  # all, recompute, bwd schedulers
        make_fake_tma_slots(table_extent()),
        name=name,
        opt_level=2,
    )


def build_warmup_backward(
    *,
    q,
    k,
    v,
    do,
    dq,
    dk,
    dv,
    gate,
    beta,
    cu_seqlens,
    checkpoints,
    state_in,
    dgate,
    dbeta,
    dstate0,
    dstate_in,
    chunk_scratch,
    split,
    n_tiles,
    ideal_chunks,
    num_sm,
    b_t,
    intra_chunk_dtypes,
    fastmath=True,
):
    """Compile (persisted per static config) the warmup or uncut backward launch over the buffers
    of one plan; return ``(compiled, facts)`` with ``facts`` the split table's
    :class:`~work_tables.SplitTableFacts` (None for the uncut table). ``fastmath=False``
    selects the non-flushing gate exponentials. Pass the forward's ``intra_chunk_dtypes``."""
    if b_t != B_T:
        raise ValueError("the warpdrive KDA backward serves 16-token chunks of natural-log gates")
    facts = None
    if split:
        facts = work_tables.split_table_facts(
            gate.select(0, 0), cu_seqlens, n_tiles=n_tiles, ideal_chunks=ideal_chunks, num_sms=num_sm, b_t=b_t
        )
    # Every tensor the launch addresses except the int32 offsets, routes, counters, prep rows and
    # work tables: their fakes are compact with a static unit stride, and they hold a few entries
    # per sequence or chunk, or a work table that ``drivers.plan.work_table`` bounds.
    tensors = (
        q,
        k,
        v,
        do,
        dq,
        dk,
        dv,
        gate,
        beta,
        checkpoints,
        state_in,
        dgate,
        dbeta,
        dstate0,
        dstate_in,
        chunk_scratch,
    )
    compiled = _compile_warmup_backward.by_args(
        None if facts is None else facts.static,
        int(num_sm),
        get_dtype(q.dtype),
        get_dtype(gate.dtype),
        get_dtype(beta.dtype),
        floating_tensor_dtype(state_in),
        offsets_dtype(cu_seqlens),
        int(q.shape[3]),
        int(v.shape[3]),
        dstate0 is not None,
        dstate_in is not None,
        requires_int64_abi(*tensors),
        operand_dtypes(TORCH_NAMES[q.dtype], intra_chunk_dtypes),
        bool(fastmath),
    )
    return compiled, facts


def run_warmup_backward(
    compiled,
    facts: work_tables.SplitTableFacts | None,
    q,
    k,
    v,
    do,
    dq,
    dk,
    dv,
    gate,
    beta,
    cu_seqlens,
    checkpoints,
    state_in,
    dgate,
    dbeta,
    dstate0,
    dstate_in,
    work_items,
    work_count,
    item_scratch,
    chunk_scratch,
    scheduler_all,
    scheduler_recompute,
    scheduler_bwd,
    tma_slots,
    scale: float,
) -> None:
    """Replay the warmup or uncut backward on the current Torch stream."""
    split = facts is not None
    (
        _,
        n_heads_out,
        n_tiles,
        ideal_chunks,
        batch_size,
        log2_threshold,
        n_scan_ctas,
        n_scan_blocks,
        n_walk_ctas,
    ) = facts if split else (None, 0, 0, 0, 0, 0.0, 0, 0, 0)
    compiled(
        n_heads_out,
        n_tiles,
        ideal_chunks,
        batch_size,
        log2_threshold,
        n_scan_ctas,
        n_scan_blocks,
        n_walk_ctas,
        float(scale),
        q,
        k,
        v,
        do,
        dq,
        dk,
        dv,
        gate,
        beta,
        cu_seqlens,
        checkpoints,
        state_in,
        dgate,
        dbeta,
        dstate0,
        dstate_in,
        work_items,
        work_count,
        item_scratch if split else None,
        chunk_scratch if split else None,
        scheduler_all,
        scheduler_recompute,
        scheduler_bwd,
        tma_slots,
    )
