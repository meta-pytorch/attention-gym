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
# (python/cudnn/linear_attention/frost/kernel/kda_chain_forward_f16.py); the host nests the chain
# prologue and the summary/prefill Ops and compiles through a @jit_cache function over fake TVM-FFI
# signatures (+int64 variants), launching live tensors on the current Torch stream (unused
# device/stream arguments dropped); launch-contract validation of the plan buffers; the bounded
# gate (safe_gate, A_log/dt_bias), beta sigmoid and Q/K L2 norm as optional fused input
# transforms, allow_neg_eigval pruned; Ruff formatting. Every launch is a warpdrive (CuTeDSL 4.6.2) kernel and the chain
# prologue builds only tables (no per-piece descriptor arrays); the batch-invariant length rule and
# piece cadence are gone.

"""One compiled launch for the KDA chain forward: chain tables, fused summary, fp32 state chain
and prefill issued from a single host, so the Python side crosses into the DSL once per call
instead of four times. Every kernel is a warpdrive kernel (``piece_chain``,
``kda_summary``, ``kda_prefill``) addressing every piece through ``ragged_tma``
descriptors. A buffer that two kernels read through different signature types is passed twice,
once per type: H, M and X (the summary's and prefill's views and the state chain's device views).
Compiled at ``--opt-level 2``, the level of every KDA module."""

from functools import partial

import cuda.bindings.driver as cuda
import cutlass
from cutlass import cute
from torch import Tensor

from attn_gym._backends.cute.utils import requires_int64_abi
from attn_gym.warpdrive.cache import compile_tvm_ffi, jit_cache
from attn_gym.warpdrive.primitives.ragged_tma import make_fake_tma_slots

from .. import kda_prefill, kda_summary, piece_chain
from ..common import KDA_B_T as B_T
from ..common import TORCH_NAMES, WORK_ITEM_FIELDS
from ..contract import (
    floating_tensor_dtype,
    get_dtype,
    memoize_launch_check,
    offsets_dtype,
    op_dtype_name,
    validate_cuda_tensors,
    validate_input_prep,
    validate_kda_forward_operands,
    validate_kda_forward_states,
    validate_seqlens,
    validate_tensor,
)
from ..kda_common import (
    NO_INPUT_PREP,
    BoundedGate,
    InputPrep,
    OperandDtypes,
    make_bounded_gate_signature,
    operand_dtypes,
)
from ..kda_projection import Projection
from ..state_checkpoints import CheckpointTensors, make_checkpoint_signature
from .tvm_ffi import make_counter_signature, make_dynamic_signature_tensor, work_items_signature


@cute.jit
def chain_forward_host(
    summary_op: cutlass.Constexpr,
    prefill_op: cutlass.Constexpr,
    dim_v: cutlass.Constexpr[int],
    dim_k: cutlass.Constexpr[int],
    chain_rows: cutlass.Constexpr[int],
    piece_slots: cutlass.Int32,
    span_budget: cutlass.Int32,
    heads_out: cutlass.Int32,
    num_seqs: cutlass.Int32,
    scale: cutlass.Float32,
    q: cute.Tensor,
    k: cute.Tensor,
    v: cute.Tensor,
    gate: cute.Tensor,
    beta: cute.Tensor,
    o: cute.Tensor,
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
    scheduler_prefill: cute.Tensor,
    state_h_summary: cute.Tensor,
    state_m_summary: cute.Tensor,
    state_h_chain: cute.Tensor,
    state_m_chain: cute.Tensor,
    state_x_chain: cute.Tensor,
    seed: cute.Tensor | None,
    state_x_prefill: cute.Tensor,
    final_state: cute.Tensor | None,
    tma_slots: cute.Tensor,
    checkpoints: CheckpointTensors | None,
    checkpoint_routes: cute.Tensor | None,
    bounded_gate: BoundedGate | None,
    stream: cuda.CUstream,
) -> None:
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
        # The summary and prefill each run a CTA per SM: up to one row per SM, order cannot
        # shorten the critical path, so the tables skip the sort.
        num_ctas=prefill_op.num_ctas,
    )
    summary_op.launch(
        k,
        v,
        gate,
        beta,
        state_h_summary,
        state_m_summary,
        work_items_summary,
        summary_count,
        scheduler_summary,
        tma_slots,
        stream,
        bounded_gate=bounded_gate,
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
    prefill_op.launch(
        q,
        k,
        v,
        gate,
        beta,
        state_x_prefill,
        o,
        final_state,
        checkpoint_routes,
        None,
        work_items,
        main_count,
        scheduler_prefill,
        tma_slots,
        scale,
        stream,
        checkpoints=checkpoints,
        cu_seqlens=cu_seqlens,
        bounded_gate=bounded_gate,
    )


@jit_cache
def _compile_chain_forward(
    io_dtype,
    gate_dtype,
    beta_dtype,
    cu_seqlens_dtype,
    state_dtype,
    final_state_dtype,
    seed_dtype,
    d_k: int,
    d_v: int,
    chain_rows: int,
    num_sm: int,
    use_int64_offsets: bool,
    precision: OperandDtypes,
    fastmath: bool = True,
    checkpoint_dtype=None,
    save_transitions: bool = False,
    input_prep: InputPrep = NO_INPUT_PREP,
    projection: Projection = Projection.TMA,
):
    """Compile the chain forward host for one static config over fake tensors that repeat the
    standalone builds' placeholders.  Absent tensors have a None dtype. ``precision`` holds the
    resolved operand dtypes (``kda_common.operand_dtypes``); ``checkpoint_dtype`` is the dtype of
    the optional checkpoint pool. Without ``save_transitions`` the summary skips each sequence's
    last piece, which the state chain never reads (NOTE [Dead backward summaries] in
    ``piece_chain``). ``input_prep`` selects the fused input transforms (NOTE [Fused input prep] in
    kda_common)."""
    i64 = use_int64_offsets
    io, gate_name = op_dtype_name(io_dtype), op_dtype_name(gate_dtype)
    summary_op = kda_summary.KdaSummary(
        io,
        gate_name,
        d_k,
        d_v,
        num_sm,
        fastmath,
        precision=precision,
        skip_edges=(False, not save_transitions),
        input_prep=input_prep,
        projection=projection,
    )
    prefill_op = kda_prefill.KdaPrefill(
        io,
        gate_name,
        d_k,
        d_v,
        1,
        True,
        final_state_dtype is not None,
        0,
        num_sm,
        fastmath,
        precision=precision,
        input_prep=input_prep,
        projection=projection,
    )
    static = (
        final_state_dtype is not None,
        seed_dtype is not None,
        d_k,
        d_v,
        chain_rows,
        num_sm,
        i64,
    )
    dtype_names = "_".join(
        "none" if dtype is None else dtype.__name__.lower()
        for dtype in (
            io_dtype,
            gate_dtype,
            beta_dtype,
            cu_seqlens_dtype,
            state_dtype,
            final_state_dtype,
            seed_dtype,
        )
    )
    name = "kda_chain_forward_" + "_".join(str(int(flag)) for flag in static) + f"_{dtype_names}"
    name += f"_{precision.decay_dtype}_{precision.solve_dtype}" + ("" if fastmath else "_nofm")
    if checkpoint_dtype is not None:
        name += f"_ckpt_{checkpoint_dtype.__name__.lower()}"
    if save_transitions:
        name += "_save_m"
    name += input_prep.suffix() + projection.suffix

    extent = cute.sym_int64 if i64 else cute.sym_int
    tensor = partial(make_dynamic_signature_tensor, use_int64_offsets=i64)
    counter = partial(tensor, cutlass.Int32, 1, assumed_align=4)
    return compile_tvm_ffi(
        chain_forward_host,
        summary_op,
        prefill_op,
        d_v,
        d_k,
        chain_rows,
        *(cutlass.Int32(0) for _ in range(4)),  # piece_slots, span_budget, heads_out, num_seqs
        cutlass.Float32(0),  # scale
        *(tensor(io_dtype, 3, assumed_align=projection.value) for _ in range(3)),  # q, k, v
        tensor(gate_dtype, 3),
        tensor(beta_dtype, 2, assumed_align=beta_dtype.width // 8),
        tensor(io_dtype, 3),  # o
        tensor(cu_seqlens_dtype, 1, assumed_align=cu_seqlens_dtype.width // 8),
        counter(),  # cu_pieces
        tensor(cutlass.Int32, 1),  # main_rows
        tensor(cutlass.Int32, 1),  # summary_rows
        counter(),  # main_count
        counter(),  # summary_count
        work_items_signature(extent()),
        work_items_signature(extent()),  # work_items_summary
        *(counter() for _ in range(3)),  # all, summary, prefill schedulers
        *(tensor(cutlass.Float32, 4) for _ in range(5)),  # summary H/M, chain H/M/X
        tensor(seed_dtype, 4, assumed_align=4),
        tensor(state_dtype, 4),  # state_x_prefill
        tensor(final_state_dtype, 4),
        make_fake_tma_slots(extent()),
        make_checkpoint_signature(checkpoint_dtype, i64),
        make_counter_signature(cute.sym_int()) if checkpoint_dtype is not None else None,
        make_bounded_gate_signature(input_prep),
        name=name,
        opt_level=2,
    )


@memoize_launch_check
def _validate_launch(
    *,
    q,
    k,
    v,
    gate,
    beta,
    o,
    cu_seqlens,
    cu_pieces,
    main_rows,
    summary_rows,
    main_count,
    summary_count,
    work_items,
    work_items_summary,
    scheduler_all,
    scheduler_summary,
    scheduler_prefill,
    state_h,
    state_m,
    state_x,
    seed,
    final_state,
    piece_slots,
    span_budget,
    heads_out,
    num_seqs,
    b_t,
    chain_rows,
    num_sm,
):
    """Check the chain forward buffers of one plan: ``piece_slots`` piece states and the piece
    tables."""
    if validate_seqlens(cu_seqlens) != num_seqs or gate.ndim != 3 or gate.shape[1] != heads_out:
        raise ValueError("num_seqs and heads_out must match cu_seqlens and gate")
    if piece_slots < piece_chain.min_piece_slots(num_seqs, span_budget) or num_sm < 1:
        raise ValueError("piece_slots must hold the piece table and num_sm must be positive")
    if b_t != B_T:
        raise ValueError(f"the KDA chain runs b_t={B_T} chunks, got {b_t}")
    validate_kda_forward_operands(q, k, v, gate, beta, o, cu_seqlens)
    validate_kda_forward_states(
        q,
        v,
        heads_out,
        num_seqs,
        seed=(seed, False),
        final_state=(final_state, False),
    )
    dim_v, dim_k = v.shape[2], q.shape[2]
    tables = {
        "cu_pieces": cu_pieces,
        "main_rows": main_rows,
        "summary_rows": summary_rows,
        "main_count": main_count,
        "summary_count": summary_count,
        "work_items": work_items,
        "work_items_summary": work_items_summary,
        "scheduler_all": scheduler_all,
        "scheduler_summary": scheduler_summary,
        "scheduler_prefill": scheduler_prefill,
    }
    states = {"state_h": state_h, "state_m": state_m, "state_x": state_x}
    validate_cuda_tensors(q, **tables, **states)
    warps = piece_chain.CHAIN_WARPS
    if chain_rows < warps or dim_v % chain_rows or chain_rows % warps:
        raise ValueError("chain_rows must divide d_v and contain whole chain warp groups")
    for name, entries in (
        ("cu_pieces", piece_slots + 1),
        ("main_rows", num_seqs + 1),
        ("summary_rows", num_seqs + 1),
    ):
        validate_tensor(name, tables[name], (entries,), ("int32",), align=4 if name == "cu_pieces" else 16)
    for name in (
        "main_count",
        "summary_count",
        "scheduler_all",
        "scheduler_summary",
        "scheduler_prefill",
    ):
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
    for name, tensor in states.items():
        width = dim_k if name == "state_m" else dim_v
        validate_tensor(name, tensor, (None, heads_out, width, dim_k), ("float32",), min_rows=piece_slots)


def build_chain_forward(
    *,
    q,
    k,
    v,
    gate,
    beta,
    o,
    cu_seqlens,
    cu_pieces,
    main_rows,
    summary_rows,
    main_count,
    summary_count,
    work_items,
    work_items_summary,
    scheduler_all,
    scheduler_summary,
    scheduler_prefill,
    state_h,
    state_m,
    state_x,
    seed,
    final_state,
    tma_slots,
    piece_slots,
    span_budget,
    heads_out,
    num_seqs,
    b_t,
    chain_rows,
    num_sm,
    intra_chunk_dtypes,
    fastmath=True,
    checkpoints=None,
    save_transitions=False,
    bounded_gate=None,
    input_prep=NO_INPUT_PREP,
):
    """Validate the buffers and return the compiled bundle used by ``run_chain_forward``.
    Dtypes, feature dimensions, state options, chain rows, SM count, offset width, operand
    precision, fastmath, the checkpoint pool's dtype and ``save_transitions`` (``state_m`` is
    saved for a backward that may read the last piece's transition) select the build. Slot, head and sequence
    counts and the piece rule (``span_budget``, NOTE [Length-aware pieces] in ``piece_chain``) are runtime
    values. With validated ``checkpoints``, the piece that reaches an active route's selected prefix publishes it.
    ``input_prep`` selects the fused input transforms and ``bounded_gate`` holds the bounded gate's
    parameters (NOTE [Fused input prep] in kda_common)."""
    validate_input_prep(input_prep, bounded_gate, gate)
    # The prefill fences its final TMEM state loads only when it stores the final state.
    if checkpoints is not None and final_state is None:
        raise ValueError("chain checkpoints require a final state")
    pool = None if checkpoints is None else checkpoints.state_pool
    _validate_launch(
        q=q,
        k=k,
        v=v,
        gate=gate,
        beta=beta,
        o=o,
        cu_seqlens=cu_seqlens,
        cu_pieces=cu_pieces,
        main_rows=main_rows,
        summary_rows=summary_rows,
        main_count=main_count,
        summary_count=summary_count,
        work_items=work_items,
        work_items_summary=work_items_summary,
        scheduler_all=scheduler_all,
        scheduler_summary=scheduler_summary,
        scheduler_prefill=scheduler_prefill,
        state_h=state_h,
        state_m=state_m,
        state_x=state_x,
        seed=seed,
        final_state=final_state,
        piece_slots=piece_slots,
        span_budget=span_budget,
        heads_out=heads_out,
        num_seqs=num_seqs,
        b_t=b_t,
        chain_rows=chain_rows,
        num_sm=num_sm,
    )
    tensors = (
        q,
        k,
        v,
        gate,
        beta,
        o,
        cu_seqlens,
        cu_pieces,
        main_rows,
        summary_rows,
        main_count,
        summary_count,
        work_items,
        work_items_summary,
        scheduler_all,
        scheduler_summary,
        scheduler_prefill,
        state_h,
        state_m,
        state_x,
        seed,
        final_state,
        pool,
    )
    return _compile_chain_forward.by_args(
        get_dtype(q.dtype),
        get_dtype(gate.dtype),
        get_dtype(beta.dtype),
        offsets_dtype(cu_seqlens),
        get_dtype(state_x.dtype),
        floating_tensor_dtype(final_state),
        floating_tensor_dtype(seed),
        int(q.shape[2]),
        int(v.shape[2]),
        int(chain_rows),
        int(num_sm),
        requires_int64_abi(*tensors),
        operand_dtypes(TORCH_NAMES[q.dtype], intra_chunk_dtypes),
        bool(fastmath),
        floating_tensor_dtype(pool),
        bool(save_transitions),
        input_prep,
        Projection.for_tensors(q, k, v),
    )


def run_chain_forward(
    compiled,
    q,
    k,
    v,
    gate,
    beta,
    o,
    cu_seqlens,
    chain: dict[str, Tensor | None],
    seed,
    final_state,
    tma_slots,
    *,
    piece_slots: int,
    span_budget: int,
    heads_out: int,
    num_seqs: int,
    scale: float,
    checkpoints=None,
    checkpoint_routes=None,
    bounded_gate=None,
) -> None:
    """Replay the four launches on the current Torch stream, using the build's buffers."""
    compiled(
        piece_slots,
        span_budget,
        heads_out,
        num_seqs,
        scale,
        q,
        k,
        v,
        gate,
        beta,
        o,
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
        chain["scheduler_prefill"],
        chain["state_h"],
        chain["state_m"],
        chain["state_h"],
        chain["state_m"],
        chain["state_x"],
        seed,
        chain["state_x"],
        final_state,
        tma_slots,
        checkpoints,
        checkpoint_routes,
        bounded_gate,
    )
