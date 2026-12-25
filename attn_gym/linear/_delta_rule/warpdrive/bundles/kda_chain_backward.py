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
# (python/cudnn/linear_attention/frost/kernel/kda_chain_backward_f16.py); the host compiles through
# a @jit_cache function over fake TVM-FFI signatures, launching on the current Torch stream;
# upstream-only constexpr knobs pruned (safe_gate, A_log/dt_bias, beta sigmoid, allow_neg_eigval,
# Q/K L2 norm); Ruff formatting. Every launch is a warpdrive (CuTeDSL 4.6.2) kernel
# addressing each piece through ragged descriptors: no per-piece descriptor arrays; the
# M-only transition recompute, the checkpoint-seeded coarse series, the length rule and the piece
# cadence the drivers never compile are gone.

"""One compiled launch for the KDA chain backward at ``--opt-level 2``, the level of every KDA
module: the chain tables (``piece_chain``), the fused H and M summary (``kda_summary``), the G
summary (``kda_bprop_summary``), the forward and reverse state chains in one launch, the seeded
series recompute (``kda_recompute``) and the bprop (``kda_bprop``). A launch given the forward's
piece states (no ``state_h``) runs only the reverse chain: with an uncut forward's entry
states (a 5-d ``state_x``) its H and M summary computes only M, and with a chain forward's
``X`` and ``M`` that summary does not run. See NOTE [Dead backward summaries] in ``piece_chain``."""

from functools import partial

import cuda.bindings.driver as cuda
import cutlass
from cutlass import cute
from torch import Tensor

from attn_gym._backends.cute.utils import requires_int64_abi
from attn_gym.warpdrive.cache import compile_tvm_ffi, jit_cache
from attn_gym.warpdrive.primitives.ragged_tma import make_fake_tma_slots

from .. import kda_bprop, kda_bprop_summary, kda_recompute, kda_summary, piece_chain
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

# The rank of a backward's ``state_x`` holding the forward's piece states: an uncut forward's
# entry states (NOTE [Entry state layout] in ``kda_prefill``) or a chain forward's ``X``.
_SAVED_X_MODES = {5: "entries", 4: "chain"}


@cute.jit
def chain_backward_host(
    summary_op: cutlass.Constexpr,
    bwd_summary_op: cutlass.Constexpr,
    series_op: cutlass.Constexpr,
    bprop_op: cutlass.Constexpr,
    dim_v: cutlass.Constexpr[int],
    dim_k: cutlass.Constexpr[int],
    chain_rows: cutlass.Constexpr[int],
    num_sm: cutlass.Constexpr[int],
    piece_slots: cutlass.Int32,
    span_budget: cutlass.Int32,
    heads_out: cutlass.Int32,
    num_seqs: cutlass.Int32,
    scale: cutlass.Float32,
    q: cute.Tensor,
    k: cute.Tensor,
    v: cute.Tensor,
    do: cute.Tensor,
    gate: cute.Tensor,
    beta: cute.Tensor,
    cu_seqlens: cute.Tensor,
    cu_pieces: cute.Tensor,
    main_rows: cute.Tensor,
    summary_rows: cute.Tensor,
    main_count: cute.Tensor,
    summary_count: cute.Tensor,
    work_items: cute.Tensor,
    work_items_summary: cute.Tensor,
    scheduler_all: cute.Tensor,
    scheduler_summary: cute.Tensor,
    scheduler_series: cute.Tensor,
    scheduler_bwd: cute.Tensor,
    checkpoints: cute.Tensor,
    dq: cute.Tensor,
    dk: cute.Tensor,
    dv: cute.Tensor,
    dgate: cute.Tensor,
    dbeta: cute.Tensor,
    state_h: cute.Tensor | None,
    state_m: cute.Tensor,
    state_x: cute.Tensor,
    seed: cute.Tensor | None,
    state_g: cute.Tensor,
    state_dx_end: cute.Tensor,
    dseed: cute.Tensor | None,
    dstate0: cute.Tensor | None,
    tma_slots: cute.Tensor,
    stream: cuda.CUstream,
) -> None:
    q, k, v, do, dq, dk, dv, gate, beta, dgate, dbeta = (
        token_rows(operand) for operand in (q, k, v, do, dq, dk, dv, gate, beta, dgate, dbeta)
    )
    piece_chain.launch_chain_tables(
        B_T,
        piece_slots,
        span_budget,
        heads_out,
        cutlass.Int32(gate.shape[0]),
        cu_seqlens,
        cu_pieces,
        main_rows,
        summary_rows,
        main_count,
        summary_count,
        work_items,
        work_items_summary,
        scheduler_all,
        stream,
        num_ctas=num_sm,
        tail_rows=dgate,
    )
    if cutlass.const_expr(summary_op is not None):
        summary_op.launch(
            k,
            v,
            gate,
            beta,
            state_h,
            state_m,
            work_items_summary,
            summary_count,
            scheduler_summary,
            tma_slots,
            stream,
        )
    bwd_summary_op.launch(
        q,
        k,
        gate,
        do,
        beta,
        state_g,
        None,
        work_items_summary,
        summary_count,
        tma_slots,
        scale,
        stream,
    )
    if cutlass.const_expr(state_h is None):
        # The forward's piece states replace the forward chain: the reverse half of the paired
        # launch below, with the same blocks and bits.
        piece_chain.launch_state_chain(
            dim_v,
            dim_k,
            chain_rows,
            True,
            heads_out,
            num_seqs,
            state_g,
            state_m,
            state_dx_end,
            dseed,
            main_rows,
            None,
            stream,
        )
    else:
        piece_chain.launch_state_chain(
            dim_v,
            dim_k,
            chain_rows,
            False,
            heads_out,
            num_seqs,
            state_h,
            state_m,
            state_x,
            seed,
            main_rows,
            None,
            stream,
            reverse=(state_g, state_dx_end, dseed),
        )
    series_op.launch(
        k,
        v,
        gate,
        beta,
        state_x,
        checkpoints,
        work_items,
        main_count,
        scheduler_series,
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
        state_dx_end,
        dstate0,
        work_items,
        main_count,
        scheduler_bwd,
        tma_slots,
        scale,
        stream,
    )


@jit_cache
def _compile_chain_backward(
    io_dtype,
    gate_dtype,
    beta_dtype,
    cu_seqlens_dtype,
    seed_dtype: type | None,
    dseed_dtype: type | None,
    has_dstate0: bool,
    d_k: int,
    d_v: int,
    d_o: int,
    chain_rows: int,
    num_sm: int,
    use_int64_offsets: bool,
    precision: OperandDtypes,
    fastmath: bool = True,
    saved_x_rank: int | None = None,
):
    """Compile the chain backward host with symbolic extents, int64 outer strides and a contiguous
    last mode. ``use_int64_offsets`` widens the strided tensors' extents. Use the forward's dtypes
    for piece summaries, checkpoint recomputation and gradient kernels. ``saved_x_rank`` is the
    rank of a ``state_x`` holding the forward's piece states, which the launch reads instead of
    chaining them (NOTE [Piece entry states] in ``drivers.kda``): 5, an uncut forward's entry
    states, or 4, a chain forward's ``X`` (with its ``M`` in ``state_m``); None rebuilds them."""
    forward_states = _SAVED_X_MODES[saved_x_rank] if saved_x_rank else None
    entries = forward_states == "entries"
    io, gate_name = op_dtype_name(io_dtype), op_dtype_name(gate_dtype)
    summary_op = None
    if forward_states != "chain":
        summary_op = kda_summary.KdaSummary(
            io,
            gate_name,
            d_k,
            d_v,
            num_sm,
            fastmath,
            precision=precision,
            transition_only=entries,
            skip_edges=(entries, dseed_dtype is None),
        )
    bwd_summary_op = kda_bprop_summary.bundle_hook(
        io_dtype, gate_dtype, d_k, d_o, fastmath=fastmath, precision=precision
    )
    series_op = kda_recompute.KdaRecompute(
        io, gate_name, d_k, d_v, True, num_sm, fastmath, precision=precision, entry_states=entries
    )
    bprop_op = kda_bprop.KdaBprop(
        io, gate_name, d_k, d_v, True, True, has_dstate0, num_sm, fastmath, precision=precision
    )
    static = (
        has_dstate0,
        d_k,
        d_v,
        d_o,
        chain_rows,
        num_sm,
        use_int64_offsets,
    )
    dtype_names = "_".join(
        "none" if dtype is None else dtype.__name__.lower()
        for dtype in (io_dtype, gate_dtype, beta_dtype, cu_seqlens_dtype, seed_dtype, dseed_dtype)
    )
    name = (
        "kda_chain_backward_"
        + "_".join(str(int(flag)) for flag in static)
        + f"_{dtype_names}"
        + ("" if fastmath else "_nofm")
        + (f"_{forward_states}" if forward_states else "")
    )
    tensor = partial(make_dynamic_signature_tensor, use_int64_offsets=use_int64_offsets)
    operand = partial(make_packed_operand_signature, use_int64_offsets=use_int64_offsets)
    counter = partial(tensor, cutlass.Int32, 1, assumed_align=4)
    state = partial(tensor, cutlass.Float32, 4)
    # Backward compact tables keep int32 extents even when strided operands use the wide ABI.
    table_extent = cute.sym_int
    return compile_tvm_ffi(
        chain_backward_host,
        summary_op,
        bwd_summary_op,
        series_op,
        bprop_op,
        d_v,
        d_k,
        chain_rows,
        num_sm,
        *(cutlass.Int32(0) for _ in range(4)),
        cutlass.Float32(0),
        *(operand(io_dtype, 4) for _ in range(4)),  # q, k, v, do
        operand(gate_dtype, 4),
        operand(beta_dtype, 3, assumed_align=4),
        tensor(cu_seqlens_dtype, 1, assumed_align=cu_seqlens_dtype.width // 8),
        counter(),  # cu_pieces
        tensor(cutlass.Int32, 1),  # main_rows
        tensor(cutlass.Int32, 1),  # summary_rows
        counter(),  # main_count
        counter(),  # summary_count
        work_items_signature(table_extent()),
        work_items_signature(table_extent()),  # work_items_summary
        *(counter() for _ in range(4)),  # all, summary, series, bwd schedulers
        tensor(io_dtype, 4),  # checkpoints
        *(operand(io_dtype, 4) for _ in range(3)),  # dq, dk, dv
        operand(gate_dtype, 4),  # dgate
        operand(beta_dtype, 3, assumed_align=4),  # dbeta
        None if forward_states else state(),  # state_h
        state(),  # state_m
        tensor(cutlass.Float32, saved_x_rank or 4),  # state_x
        tensor(seed_dtype, 4, assumed_align=4),
        state(),  # state_g
        state(),  # state_dx_end
        tensor(dseed_dtype, 4, assumed_align=4),
        state() if has_dstate0 else None,
        make_fake_tma_slots(table_extent()),
        name=name,
        opt_level=2,
    )


def build_chain_backward(
    *,
    q,
    k,
    v,
    do,
    gate,
    beta,
    cu_seqlens,
    checkpoints,
    dq,
    dk,
    dv,
    dgate,
    dbeta,
    state_h,
    state_m,
    state_x,
    seed,
    state_g,
    state_dx_end,
    dseed,
    dstate0,
    b_t,
    chain_rows,
    num_sm,
    intra_chunk_dtypes,
    fastmath=True,
):
    """Compile (persisted per static config) the chain backward launch over the buffers of one
    plan; ``piece_slots``, ``span_budget``, ``heads_out`` and ``num_seqs`` are launch arguments.
    ``fastmath=False`` selects the non-flushing gate exponentials. Pass the forward's
    ``intra_chunk_dtypes``. Without ``state_h``, ``state_x`` holds the forward's piece states
    (``_compile_chain_backward``): its entry states (5-d) or its chain's ``X`` (4-d)."""
    if b_t != B_T:
        raise ValueError("the warpdrive KDA chain backward serves 16-token chunks of natural-log gates")
    saved_x_rank = None if state_h is not None else state_x.ndim
    if state_x.ndim not in (_SAVED_X_MODES if saved_x_rank else (4,)) or (state_m.dtype != state_x.dtype):
        raise ValueError("the piece states are fp32, 5-d only as the forward's entry states")
    if saved_x_rank and seed is not None:
        raise ValueError("a chain backward reading the forward's piece states takes no seed")
    # Every tensor the launch addresses except the int32 offsets, routes, counters, prep rows and
    # work tables: their fakes are compact with a static unit stride, and they hold a few entries
    # per sequence or chunk, or a work table that ``drivers.plan.work_table`` bounds.
    tensors = (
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
        state_h,
        state_m,
        state_x,
        seed,
        state_g,
        state_dx_end,
        dseed,
        dstate0,
    )
    return _compile_chain_backward.by_args(
        get_dtype(q.dtype),
        get_dtype(gate.dtype),
        get_dtype(beta.dtype),
        offsets_dtype(cu_seqlens),
        floating_tensor_dtype(seed),
        floating_tensor_dtype(dseed),
        dstate0 is not None,
        int(q.shape[3]),
        int(v.shape[3]),
        int(do.shape[3]),
        int(chain_rows),
        int(num_sm),
        requires_int64_abi(*tensors),
        operand_dtypes(TORCH_NAMES[q.dtype], intra_chunk_dtypes),
        bool(fastmath),
        saved_x_rank,
    )


def run_chain_backward(
    compiled,
    q,
    k,
    v,
    do,
    gate,
    beta,
    cu_seqlens,
    checkpoints,
    dq,
    dk,
    dv,
    dgate,
    dbeta,
    chain: dict[str, Tensor | None],
    seed,
    dseed,
    dstate0,
    tma_slots,
    *,
    piece_slots: int,
    span_budget: int,
    heads_out: int,
    num_seqs: int,
    scale: float,
) -> None:
    """Replay the chain backward's launches (six, five with a chain forward's states) on the
    current Torch stream."""
    compiled(
        piece_slots,
        span_budget,
        heads_out,
        num_seqs,
        scale,
        q,
        k,
        v,
        do,
        gate,
        beta,
        cu_seqlens,
        chain["cu_pieces"],
        chain["main_rows"],
        chain["summary_rows"],
        chain["main_count"],
        chain["summary_count"],
        chain["work_items"],
        chain["work_items_summary"],
        chain["scheduler_all"],
        chain["scheduler_summary"],
        chain["scheduler_series"],
        chain["scheduler_bwd"],
        checkpoints,
        dq,
        dk,
        dv,
        dgate,
        dbeta,
        chain["state_h"],
        chain["state_m"],
        chain["state_x"],
        seed,
        chain["state_g"],
        chain["state_dx_end"],
        dseed,
        dstate0,
        tma_slots,
    )
