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
# (python/cudnn/linear_attention/frost/kernel/gdn_chain_backward_f16.py); the head and tail
# launches compile through jit_cache on fake-tensor TVM-FFI signatures
# with an int64-shape variant, after launch-contract validation; the unused device/stream and
# bprop_module arguments and the GDP d_v=64 bprop fork dropped; the upstream-only GDP
# expand_num/summary_q_step, safe_gate/A_log/dt_bias, beta-sigmoid, negative-eigenvalue,
# fused-l2norm (inv_q/inv_k), and compact_qdo host paths removed at their pinned values; Ruff
# formatting. Every launch is a warpdrive (CuTeDSL 4.6.2) kernel and the chain prologue
# builds only tables (no per-piece descriptor arrays); the M-only transition recompute, the
# series-free and checkpoint-seeded coarse paths, the batch-invariant length rule and the piece
# cadence the drivers never compile are gone.

"""Two compiled launches for the GDN chain backward, both at ``--opt-level 2``. The head runs the
chain tables (``piece_chain``), the T pass, the fused H and M summary, the forward state chain
and the seeded series recompute (``gdn_recompute``); the tail runs the G summary
(``gdn_bprop_summary``), the reverse state chain and the bprop (``gdn_bprop``). The
series recompute moves ahead of the G summary (it depends only on the forward chain). Every kernel
addresses every piece through ``ragged_tma`` descriptors (one per tensor; sequences ending in
the first box get per-item slots). A buffer two kernels read through
different placeholder types is passed twice, once per type (H, M and X: the summary's and
recompute's mode-3 compact views against the state chain's device views). Given a chain
forward's piece entry states ``X`` and transitions ``M`` (no H), the head runs neither the
H and M summary nor the forward state chain."""

from functools import partial

import cuda.bindings.driver as cuda
import cutlass
from cutlass import cute

from attn_gym._backends.cute.utils import requires_int64_abi
from attn_gym.warpdrive.cache import compile_tvm_ffi, jit_cache, make_fake_strided_tensor
from attn_gym.warpdrive.primitives.ragged_tma import make_fake_tma_slots

from .. import (
    gdn_bprop,
    gdn_bprop_summary,
    gdn_recompute,
    gdn_summary,
    gdn_tinv,
    piece_chain,
)
from ..common import GDN_B_T as B_T
from ..common import WORK_ITEM_FIELDS
from ..contract import (
    STATE_DTYPES,
    dtype_name,
    floating_tensor_dtype,
    offsets_dtype,
    validate_cuda_tensors,
    validate_gdn_bwd_bundle,
    validate_gdn_tinv,
    validate_seqlens,
    validate_tensor,
)
from .tvm_ffi import (
    make_dynamic_signature_tensor,
    make_packed_operand_signature,
    token_rows,
    work_items_signature,
)


@cute.jit
def chain_backward_head_host(
    tinv_cfg: cutlass.Constexpr,
    summary_cfg: cutlass.Constexpr,
    series_cfg: cutlass.Constexpr,
    dim_v: cutlass.Constexpr[int],
    dim_k: cutlass.Constexpr[int],
    chain_rows: cutlass.Constexpr[int],
    piece_slots: cutlass.Int32,
    span_budget: cutlass.Int32,
    heads_out: cutlass.Int32,
    num_seqs: cutlass.Int32,
    k: cute.Tensor,
    v: cute.Tensor,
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
    scheduler_series: cute.Tensor,
    tinv_rows: cute.Tensor,
    tinv_row_count: cute.Tensor,
    checkpoints: cute.Tensor,
    tinv: cute.Tensor,
    state_h_summary: cute.Tensor | None,
    state_m_main: cute.Tensor,
    state_h_chain: cute.Tensor | None,
    state_m_chain: cute.Tensor,
    state_x_chain: cute.Tensor,
    seed: cute.Tensor | None,
    state_x_series: cute.Tensor,
    tma_slots: cute.Tensor,
    dgate: cute.Tensor,
    stream: cuda.CUstream,
) -> None:
    k, v, gate, beta, dgate = (token_rows(operand) for operand in (k, v, gate, beta, dgate))
    series_op, series_sms = series_cfg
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
        rows=tinv_rows,
        row_count=tinv_row_count,
        rows_b_t=B_T,
        # With at most one row per CTA, sorting cannot shorten the critical path.
        num_ctas=series_sms,
        tail_rows=dgate,
    )
    tinv_op, tinv_sms = tinv_cfg
    tinv_op.launch(
        k,
        gate,
        beta,
        cu_pieces,
        tinv,
        tinv_rows,
        tinv_row_count,
        tma_slots,
        cutlass.Int32(tinv_sms),
        stream,
        emit_row_table=False,
    )
    if cutlass.const_expr(summary_cfg is not None):
        summary_cfg.launch(
            k,
            v,
            gate,
            tinv,
            state_h_summary,
            state_m_main,
            work_items_summary,
            summary_count,
            tma_slots,
            stream,
        )
        piece_chain.launch_state_chain(
            dim_v,
            dim_k,
            chain_rows,
            False,
            heads_out,
            num_seqs,
            state_h_chain,
            state_m_chain,
            state_x_chain,
            seed,
            main_rows,
            None,
            stream,
        )
    series_op.launch(
        k,
        v,
        gate,
        tinv,
        work_items,
        main_count,
        scheduler_series,
        tma_slots,
        state_x_series,
        checkpoints,
        cutlass.Int32(series_sms),
        stream,
    )


@cute.jit
def chain_backward_tail_host(
    summary_cfg: cutlass.Constexpr,
    bprop_cfg: cutlass.Constexpr,
    dim_v: cutlass.Constexpr[int],
    dim_k: cutlass.Constexpr[int],
    chain_rows: cutlass.Constexpr[int],
    heads_out: cutlass.Int32,
    num_seqs: cutlass.Int32,
    scale: cutlass.Float32,
    summary_q: cute.Tensor,
    k: cute.Tensor,
    gate: cute.Tensor,
    summary_do: cute.Tensor,
    main_rows: cute.Tensor,
    state_g: cute.Tensor,
    state_m_chain: cute.Tensor,
    state_dx_end: cute.Tensor,
    seed: cute.Tensor | None,
    q: cute.Tensor,
    v: cute.Tensor,
    beta: cute.Tensor,
    do: cute.Tensor,
    dq: cute.Tensor,
    dk: cute.Tensor,
    dv: cute.Tensor,
    dgate: cute.Tensor,
    dbeta: cute.Tensor,
    dstate0: cute.Tensor | None,
    tinv: cute.Tensor,
    work_items_summary: cute.Tensor,
    summary_count: cute.Tensor,
    work_items: cute.Tensor,
    main_count: cute.Tensor,
    scheduler_bwd: cute.Tensor,
    checkpoints: cute.Tensor,
    tma_slots: cute.Tensor,
    stream: cuda.CUstream,
) -> None:
    q, k, v, do, summary_q, summary_do, dq, dk, dv, gate, beta, dgate, dbeta = (
        token_rows(operand) for operand in (q, k, v, do, summary_q, summary_do, dq, dk, dv, gate, beta, dgate, dbeta)
    )
    summary_cfg.launch(
        summary_q,
        k,
        gate,
        summary_do,
        tinv,
        state_g,
        work_items_summary,
        summary_count,
        tma_slots,
        scale,
        stream,
    )
    piece_chain.launch_state_chain(
        dim_v,
        dim_k,
        chain_rows,
        True,
        heads_out,
        num_seqs,
        state_g,
        state_m_chain,
        state_dx_end,
        seed,
        main_rows,
        None,
        stream,
    )
    bprop_op, bprop_sms = bprop_cfg
    bprop_op.launch(
        q,
        k,
        v,
        gate,
        beta,
        do,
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
        cutlass.Int32(bprop_sms),
        stream,
    )


def _name(phase, d_v, d_k, chain_rows, use_int64_offsets, *dtypes):
    suffix = "_".join(map(dtype_name, dtypes))
    width = f"i64{int(use_int64_offsets)}"
    return f"gdn_wd_chain_backward_{phase}_{d_v}_{d_k}_{chain_rows}_{width}_{suffix}"


@jit_cache
def _compile_chain_backward_head(
    io_dtype,
    gate_dtype,
    beta_dtype,
    cu_seqlens_dtype,
    h_dtype,
    m_dtype,
    x_dtype,
    seed_dtype,
    num_sm: int,
    d_k: int,
    d_v: int,
    chain_rows: int,
    use_int64_offsets: bool,
):
    """Compile the chain-backward head over the upstream dynamic-layout tensor ABI. Without an H
    (``h_dtype`` None), ``X`` and ``M`` hold a chain forward's piece states and the head runs
    no summary or state chain, so ``chain_rows`` goes unread."""
    forward_states = h_dtype is None
    tensor = partial(make_dynamic_signature_tensor, use_int64_offsets=use_int64_offsets)
    operand = partial(make_packed_operand_signature, use_int64_offsets=use_int64_offsets)
    counter = partial(tensor, cutlass.Int32, 1, assumed_align=4)
    extent = cute.sym_int64 if use_int64_offsets else cute.sym_int

    def series_state(dtype):
        # Summary and recompute access vectors along K; the state chain uses a separate FP32 view.
        return make_fake_strided_tensor(
            dtype,
            (extent(), extent(), extent(), extent(divisibility=d_k)),
            assumed_align=16,
            stride_divisibility=d_k,
        )

    return compile_tvm_ffi(
        chain_backward_head_host,
        gdn_tinv.bundle_hook(io_dtype, d_k, num_sm),
        None if forward_states else gdn_summary.bundle_hook(io_dtype, h_dtype, d_k, d_v),
        gdn_recompute.bundle_hook(io_dtype, d_k, d_v, True, num_sm),
        d_v,
        d_k,
        chain_rows,
        *(cutlass.Int32(0) for _ in range(4)),
        operand(io_dtype, 4),  # k
        operand(io_dtype, 4),  # v
        operand(gate_dtype, 3),
        operand(beta_dtype, 3),
        tensor(cu_seqlens_dtype, 1, assumed_align=cu_seqlens_dtype.width // 8),
        counter(),  # cu_pieces
        tensor(cutlass.Int32, 1),  # main_rows
        tensor(cutlass.Int32, 1),  # summary_rows
        counter(),  # main_count
        counter(),  # summary_count
        work_items_signature(extent()),
        work_items_signature(extent()),  # work_items_summary
        counter(),  # scheduler_all
        counter(),  # scheduler_series
        tensor(cutlass.Int32, 2),  # tinv_rows
        counter(),  # tinv_row_count
        tensor(io_dtype, 4),  # checkpoints
        tensor(io_dtype, 4, assumed_align=128),  # tinv
        None if forward_states else series_state(h_dtype),
        series_state(m_dtype),
        None if forward_states else tensor(cutlass.Float32, 4),  # H state-chain view
        *(tensor(cutlass.Float32, 4) for _ in range(2)),  # M, X state-chain views
        tensor(seed_dtype, 4, assumed_align=4),
        series_state(x_dtype),
        make_fake_tma_slots(extent()),
        operand(cutlass.Float32, 3),  # dgate
        name=_name(
            "head",
            d_v,
            d_k,
            chain_rows,
            use_int64_offsets,
            *(dtype for dtype in (io_dtype, h_dtype, m_dtype, x_dtype) if dtype is not None),
        )
        + ("_forward_states" if forward_states else ""),
        opt_level=2,
    )


@jit_cache
def _compile_chain_backward_tail(
    io_dtype,
    gate_dtype,
    beta_dtype,
    g_dtype,
    dx_dtype,
    dseed_dtype,
    dstate0_dtype,
    num_sm: int,
    d_k: int,
    d_v: int,
    chain_rows: int,
    use_int64_offsets: bool,
):
    """Compile the chain-backward tail over the upstream dynamic-layout tensor ABI."""
    tensor = partial(make_dynamic_signature_tensor, use_int64_offsets=use_int64_offsets)
    operand = partial(make_packed_operand_signature, use_int64_offsets=use_int64_offsets)
    counter = partial(tensor, cutlass.Int32, 1, assumed_align=4)
    extent = cute.sym_int64 if use_int64_offsets else cute.sym_int
    return compile_tvm_ffi(
        chain_backward_tail_host,
        gdn_bprop_summary.bundle_hook(io_dtype, d_k, d_v),
        gdn_bprop.bundle_hook(io_dtype, d_k, d_v, True, True, dstate0_dtype is not None, num_sm),
        d_v,
        d_k,
        chain_rows,
        *(cutlass.Int32(0) for _ in range(2)),
        cutlass.Float32(1.0),
        operand(io_dtype, 4),  # summary_q
        operand(io_dtype, 4),  # k
        operand(gate_dtype, 3),
        operand(io_dtype, 4),  # summary_do
        tensor(cutlass.Int32, 1),  # main_rows
        tensor(g_dtype, 4),
        tensor(cutlass.Float32, 4),  # M state-chain view
        tensor(dx_dtype, 4),
        tensor(dseed_dtype, 4, assumed_align=4),
        operand(io_dtype, 4),  # q
        operand(io_dtype, 4),  # v
        operand(beta_dtype, 3),
        *(operand(io_dtype, 4) for _ in range(4)),  # do, dq, dk, dv
        operand(cutlass.Float32, 3),  # dgate
        operand(beta_dtype, 3),  # dbeta
        tensor(dstate0_dtype, 4),
        tensor(io_dtype, 4, assumed_align=128),  # tinv
        work_items_signature(extent()),  # work_items_summary
        counter(),  # summary_count
        work_items_signature(extent()),
        counter(),  # main_count
        counter(),  # scheduler_bwd
        tensor(io_dtype, 4),  # checkpoints
        make_fake_tma_slots(extent()),
        name=_name("tail", d_v, d_k, chain_rows, use_int64_offsets, io_dtype, g_dtype, dx_dtype),
        opt_level=2,
    )


def _validate_launch(
    *,
    q,
    k,
    v,
    do,
    gate,
    beta,
    cu_seqlens,
    cu_pieces,
    main_rows,
    summary_rows,
    main_count,
    summary_count,
    work_items,
    work_items_summary,
    scheduler_all,
    scheduler_series,
    scheduler_bwd,
    tinv_rows,
    tinv_row_count,
    checkpoints,
    dq,
    dk,
    dv,
    dgate,
    dbeta,
    summary_q,
    summary_do,
    tinv,
    state_h,
    state_m,
    state_x,
    state_g,
    state_dx_end,
    seed,
    dseed,
    dstate0,
    tma_slots,
    piece_slots,
    span_budget,
    heads_out,
    num_seqs,
    b_t,
    chain_rows,
    num_sm,
):
    """Check the chain backward buffers of one plan: ``piece_slots`` piece series and piece
    tables."""
    if validate_seqlens(cu_seqlens) != num_seqs or gate.ndim != 3 or gate.shape[2] != heads_out:
        raise ValueError("num_seqs and heads_out must match cu_seqlens and gate")
    if piece_slots < piece_chain.min_piece_slots(num_seqs, span_budget) or num_sm < 1:
        raise ValueError("piece_slots must hold the piece table and num_sm must be positive")
    if b_t != B_T:
        raise ValueError(f"the GDN chain backward runs b_t={B_T} chunks, got {b_t}")
    tokens, _heads_out, _num_seqs = validate_gdn_bwd_bundle(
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
        tma_slots,
        num_pieces=piece_slots,
        b_t=b_t,
        dgate=dgate,
        dbeta=dbeta,
    )
    tables = {
        "cu_pieces": cu_pieces,
        "main_rows": main_rows,
        "summary_rows": summary_rows,
        "main_count": main_count,
        "summary_count": summary_count,
        "work_items": work_items,
        "work_items_summary": work_items_summary,
        "scheduler_all": scheduler_all,
        "scheduler_series": scheduler_series,
        "scheduler_bwd": scheduler_bwd,
    }
    states = {
        "state_h": state_h,
        "state_m": state_m,
        "state_x": state_x,
        "state_g": state_g,
        "state_dx_end": state_dx_end,
    }
    operands = {
        "tinv": tinv,
        "tinv_rows": tinv_rows,
        "tinv_row_count": tinv_row_count,
        "summary_q": summary_q,
        "summary_do": summary_do,
    }
    validate_cuda_tensors(q, **tables, **states, **operands, seed=seed, dseed=dseed, dstate0=dstate0)
    dim_v, dim_k = v.shape[3], q.shape[3]
    warps = piece_chain.CHAIN_WARPS
    if chain_rows < warps or dim_v % chain_rows or chain_rows % warps:
        raise ValueError("chain_rows must divide d_v and contain whole chain warp groups")
    for name, entries in (
        ("cu_pieces", piece_slots + 1),
        ("main_rows", num_seqs + 1),
        ("summary_rows", num_seqs + 1),
    ):
        validate_tensor(name, tables[name], (entries,), ("int32",), align=4 if name == "cu_pieces" else 16)
    for name in ("main_count", "summary_count", *(n for n in tables if n.startswith("sched"))):
        validate_tensor(name, tables[name], (None,), ("int32",), align=4, min_rows=1)
    for name in ("work_items", "work_items_summary"):
        validate_tensor(
            name,
            tables[name],
            (None, WORK_ITEM_FIELDS),
            ("int32",),
            compact=True,
            min_rows=piece_slots * heads_out,
        )
    if state_h is None and seed is not None:
        raise ValueError("a chain backward reading the forward's piece states takes no seed")
    for name, tensor in states.items():
        if tensor is None and name == "state_h":
            continue  # the forward's X and M replace the summary
        width = dim_k if name == "state_m" else dim_v
        validate_tensor(
            name,
            tensor,
            (None, heads_out, width, dim_k),
            STATE_DTYPES,
            min_rows=piece_slots,
        )
    for name, tensor in (("seed", seed), ("dseed", dseed), ("dstate0", dstate0)):
        if tensor is not None:
            validate_tensor(
                name,
                tensor,
                (None, heads_out, dim_v, dim_k),
                STATE_DTYPES,
                align=16 if name == "dstate0" else 4,
                min_rows=num_seqs,
            )
    io = (dtype_name(q.dtype),)
    validate_tensor("summary_q", summary_q, (1, None, None, dim_k), io, tma=True)
    validate_tensor("summary_do", summary_do, (1, None, heads_out, dim_v), io, tma=True)
    validate_gdn_tinv(tinv, tinv_rows, tinv_row_count, tokens, piece_slots, heads_out, io[0])


def build_chain_backward(*, piece_slots, span_budget, heads_out, num_seqs, b_t, chain_rows, num_sm, **buffers):
    """Compile (cached per static config) the head and tail launches of the chain backward over
    the buffers of one plan; ``span_budget`` is the piece rule (NOTE [Length-aware pieces] in
    ``piece_chain``), here only to check ``piece_slots``."""
    _validate_launch(
        **buffers,
        piece_slots=piece_slots,
        span_budget=span_budget,
        heads_out=heads_out,
        num_seqs=num_seqs,
        b_t=b_t,
        chain_rows=chain_rows,
        num_sm=num_sm,
    )
    q, v, cu_seqlens = buffers["q"], buffers["v"], buffers["cu_seqlens"]
    operand_dtypes = (
        floating_tensor_dtype(q),
        floating_tensor_dtype(buffers["gate"]),
        floating_tensor_dtype(buffers["beta"]),
    )
    # Tables and scheduler counters are bounded by construction.
    wide = requires_int64_abi(
        q,
        buffers["k"],
        v,
        buffers["do"],
        buffers["gate"],
        buffers["beta"],
        cu_seqlens,
        buffers["checkpoints"],
        buffers["dq"],
        buffers["dk"],
        buffers["dv"],
        buffers["dgate"],
        buffers["dbeta"],
        buffers["summary_q"],
        buffers["summary_do"],
        buffers["tinv"],
        buffers["state_h"],
        buffers["state_m"],
        buffers["state_x"],
        buffers["state_g"],
        buffers["state_dx_end"],
        buffers["seed"],
        buffers["dseed"],
        buffers["dstate0"],
    )
    dims = (int(num_sm), q.shape[3], v.shape[3])
    # Only the forward state chain reads the head's chain_rows; reading the forward's X and M
    # (no H) skips it, so those heads share one compile across chain_rows.
    head_rows = 0 if buffers["state_h"] is None else int(chain_rows)
    head = _compile_chain_backward_head.by_args(
        *operand_dtypes,
        offsets_dtype(cu_seqlens),
        floating_tensor_dtype(buffers["state_h"]),
        floating_tensor_dtype(buffers["state_m"]),
        floating_tensor_dtype(buffers["state_x"]),
        floating_tensor_dtype(buffers["seed"]),
        *dims,
        head_rows,
        wide,
    )
    tail = _compile_chain_backward_tail.by_args(
        *operand_dtypes,
        floating_tensor_dtype(buffers["state_g"]),
        floating_tensor_dtype(buffers["state_dx_end"]),
        floating_tensor_dtype(buffers["dseed"]),
        floating_tensor_dtype(buffers["dstate0"]),
        *dims,
        int(chain_rows),
        wide,
    )
    return head, tail


def run_chain_backward(
    compiled,
    q,
    k,
    v,
    do,
    summary_q,
    summary_do,
    gate,
    beta,
    cu_seqlens,
    checkpoints,
    dq,
    dk,
    dv,
    dgate,
    dbeta,
    chain,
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
    """Replay the chain backward in two calls on the current stream."""
    head, tail = compiled
    state_h, state_m, state_x = chain["state_h"], chain["state_m"], chain["state_x"]
    head(
        piece_slots,
        span_budget,
        heads_out,
        num_seqs,
        k,
        v,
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
        chain["scheduler_series"],
        chain["tinv_rows"],
        chain["tinv_row_count"],
        checkpoints,
        chain["tinv"],
        state_h,
        state_m,  # summary views
        state_h,
        state_m,
        state_x,  # state-chain views
        seed,
        state_x,
        tma_slots,
        dgate,
    )
    tail(
        heads_out,
        num_seqs,
        scale,
        summary_q,
        k,
        gate,
        summary_do,
        chain["main_rows"],
        chain["state_g"],
        state_m,
        chain["state_dx_end"],
        dseed,
        q,
        v,
        beta,
        do,
        dq,
        dk,
        dv,
        dgate,
        dbeta,
        dstate0,
        chain["tinv"],
        chain["work_items_summary"],
        chain["summary_count"],
        chain["work_items"],
        chain["main_count"],
        chain["scheduler_bwd"],
        checkpoints,
        tma_slots,
    )
