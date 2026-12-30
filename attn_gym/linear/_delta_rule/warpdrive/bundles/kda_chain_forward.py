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
# device/stream arguments dropped); upstream's constexpr knobs pruned (allow_neg_eigval) or
# merged into the raw inputs (safe_gate, A_log/dt_bias, beta sigmoid, Q/K L2 norm); Ruff
# formatting. Every launch is a warpdrive (CuTeDSL 4.6.2) kernel and the chain
# prologue builds only tables (no per-piece descriptor arrays); the batch-invariant length rule and
# piece cadence are gone.

"""One compiled launch for the KDA chain forward: chain tables, fused summary, fp32 state chain
and prefill issued from a single host, so the Python side crosses into the DSL once per call
instead of four times. Every kernel is a warpdrive kernel (``piece_chain``, ``kda_summary``,
``kda_prefill``) addressing every piece through ``ragged_tma`` descriptors. The host views its scratch
in one allocation (``chain_scratch_specs``).
Compiled at ``--opt-level 2``, the level of every KDA module."""

from functools import partial

import cuda.bindings.driver as cuda
import cutlass
from cutlass import cute

from attn_gym._backends.cute.utils import requires_int64_abi
from attn_gym.linear._delta_rule.gate import RawInputs
from attn_gym.warpdrive.cache import compile_tvm_ffi, jit_cache

from .. import kda_prefill, kda_summary, piece_chain
from ..common import KDA_B_T as B_T
from ..common import TORCH_NAMES
from ..contract import floating_tensor_dtype, get_dtype, offsets_dtype, op_dtype_name
from ..kda_common import OperandDtypes, operand_dtypes
from ..scratch import cells, chain_specs, cute_views, dynamic_rows
from ..state_checkpoints import CheckpointTensors, make_checkpoint_signature
from .tvm_ffi import (
    make_counter_signature,
    make_dynamic_signature_tensor,
    make_packed_operand_signature,
    make_raw_inputs_signature,
    scratch_signature,
    token_rows,
)


def chain_scratch_specs(tokens, num_seqs, piece_slots, heads_out, dim_v: int, dim_k: int, saved: bool):
    """The launch's scratch: the driver allocates it, the launch views it."""
    return chain_specs(
        num_seqs, piece_slots, heads_out, dim_v, dim_k, b_t=B_T, slot_tensors=5, schedulers=2, saved=saved
    )


@cute.jit
def chain_forward_host(
    summary_op: cutlass.Constexpr,
    prefill_op: cutlass.Constexpr,
    dim_v: cutlass.Constexpr[int],
    dim_k: cutlass.Constexpr[int],
    chain_rows: cutlass.Constexpr[int],
    saved_states: cutlass.Constexpr[bool],
    use_int64_offsets: cutlass.Constexpr[bool],
    piece_slots: cutlass.Int32,
    span_budget: cutlass.Int32,
    scale: cutlass.Float32,
    q: cute.Tensor,
    k: cute.Tensor,
    v: cute.Tensor,
    gate: cute.Tensor,
    beta: cute.Tensor,
    o: cute.Tensor,
    cu_seqlens: cute.Tensor,
    scratch: cute.Tensor,
    state_m: cute.Tensor | None,
    state_x: cute.Tensor | None,
    seed: cute.Tensor | None,
    final_state: cute.Tensor | None,
    checkpoints: CheckpointTensors | None,
    checkpoint_routes: cute.Tensor | None,
    raw_inputs: RawInputs | None,
    stream: cuda.CUstream,
) -> None:
    """``scratch`` holds the ``chain_scratch_specs`` buffers. With ``saved_states`` the piece states M and X
    are the caller's ``state_m`` and ``state_x`` instead."""
    q, k, v, gate, beta, o = (token_rows(operand) for operand in (q, k, v, gate, beta, o))
    heads_out = cutlass.Int32(gate.shape[1])
    num_seqs = cutlass.Int32(cu_seqlens.shape[0]) - 1
    specs = chain_scratch_specs(
        cutlass.Int64(gate.shape[0]),
        cutlass.Int64(num_seqs),
        cutlass.Int64(piece_slots),
        cutlass.Int64(heads_out),
        dim_v,
        dim_k,
        saved_states,
    )
    views = cute_views(scratch, specs, use_int64_offsets)
    main_rows, summary_rows, schedulers = views["main_rows"], views["summary_rows"], views["schedulers"]
    # The last entry of each row table is its work table's row count.
    main_count, summary_count = cells(main_rows, num_seqs, 1), cells(summary_rows, num_seqs, 1)
    state_h = dynamic_rows(views["state_h"])
    if cutlass.const_expr(not saved_states):
        state_m, state_x = dynamic_rows(views["state_m"]), dynamic_rows(views["state_x"])
    piece_chain.launch_chain_tables(
        B_T,
        piece_slots,
        span_budget,
        heads_out,
        cutlass.Int32(gate.shape[0]),
        cu_seqlens,
        views["cu_pieces"],
        main_rows,
        summary_rows,
        main_count,
        summary_count,
        views["work_items"],
        views["work_items_summary"],
        schedulers,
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
        state_h,
        state_m,
        views["work_items_summary"],
        summary_count,
        cells(schedulers, 2, 2),
        views["tma_slots"],
        stream,
        raw_inputs=raw_inputs,
    )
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
    )
    prefill_op.launch(
        q,
        k,
        v,
        gate,
        beta,
        state_x,
        o,
        final_state,
        checkpoint_routes,
        None,
        views["work_items"],
        main_count,
        cells(schedulers, 0, 2),
        views["tma_slots"],
        scale,
        stream,
        checkpoints=checkpoints,
        cu_seqlens=cu_seqlens,
        raw_inputs=raw_inputs,
    )


@jit_cache
def _compile_chain_forward(
    io_dtype,
    gate_dtype,
    beta_dtype,
    cu_seqlens_dtype,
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
    saved_states: bool = False,
    save_transitions: bool = False,
    commit_boundary: bool = False,
    raw_inputs: bool = False,
):
    """Compile the chain forward host for one static config over fake tensors that repeat the
    standalone builds' placeholders.  Absent tensors have a None dtype. ``precision`` holds the
    resolved operand dtypes (``kda_common.operand_dtypes``); ``checkpoint_dtype`` is the dtype of
    the optional checkpoint pool. ``saved_states`` takes the piece states M and X from the caller, which
    keeps them for a backward. Without ``save_transitions`` the summary skips each sequence's
    last piece, which the state chain never reads (NOTE [Dead backward summaries] in
    ``piece_chain``)."""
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
        commit_boundary=commit_boundary,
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
            final_state_dtype,
            seed_dtype,
        )
    )
    name = "kda_chain_forward_" + "_".join(str(int(flag)) for flag in static) + f"_{dtype_names}"
    name += f"_{precision.decay_dtype}_{precision.solve_dtype}" + ("" if fastmath else "_nofm")
    if checkpoint_dtype is not None:
        name += f"_ckpt_{checkpoint_dtype.__name__.lower()}"
    if saved_states:
        name += "_states"
    if save_transitions:
        name += "_save_m"
    if commit_boundary:
        name += "_commit"
    if raw_inputs:
        name += "_raw"

    tensor = partial(make_dynamic_signature_tensor, use_int64_offsets=i64)
    operand = partial(make_packed_operand_signature, use_int64_offsets=i64)
    return compile_tvm_ffi(
        chain_forward_host,
        summary_op,
        prefill_op,
        d_v,
        d_k,
        chain_rows,
        saved_states,
        i64,
        *(cutlass.Int32(0) for _ in range(2)),  # piece_slots, span_budget
        cutlass.Float32(0),  # scale
        *(operand(io_dtype, 4) for _ in range(3)),  # q, k, v
        operand(gate_dtype, 4),
        operand(beta_dtype, 3, assumed_align=beta_dtype.width // 8),
        operand(io_dtype, 4),  # o
        tensor(cu_seqlens_dtype, 1, assumed_align=cu_seqlens_dtype.width // 8),
        scratch_signature(),
        *(tensor(cutlass.Float32 if saved_states else None, 4) for _ in range(2)),  # state_m, state_x
        tensor(seed_dtype, 4, assumed_align=4),
        tensor(final_state_dtype, 4),
        make_checkpoint_signature(checkpoint_dtype, i64),
        make_counter_signature(cute.sym_int()) if checkpoint_dtype is not None else None,
        make_raw_inputs_signature(2) if raw_inputs else None,
        name=name,
        opt_level=2,
    )


def build_chain_forward(
    *,
    q,
    k,
    v,
    gate,
    beta,
    o,
    cu_seqlens,
    seed,
    final_state,
    chain_rows,
    num_sm,
    int64_scratch,
    intra_chunk_dtypes,
    fastmath=True,
    checkpoints=None,
    saved_states=False,
    save_transitions=False,
    commit_boundary=False,
    raw_inputs=None,
):
    """Return the compiled bundle over ``[1, T, ...]`` operands, compiled once per static configuration.
    Dtypes, feature dimensions, state options, chain rows, SM count, offset width, operand
    precision, fastmath, the checkpoint pool's dtype, ``commit_boundary``, ``saved_states``,
    ``save_transitions`` (the saved ``M`` is for a backward that may read the last piece's transition)
    and the presence of ``raw_inputs`` (NOTE [Raw inputs] in ``kda_common``) select the build. Slot,
    head and sequence counts and the piece rule (``span_budget``, NOTE [Length-aware pieces] in
    ``piece_chain``) are runtime values. ``int64_scratch`` marks scratch past the int32 ABI. With
    validated ``checkpoints``, the piece that reaches an active route's selected prefix publishes
    it."""
    # The prefill fences its final TMEM state loads only when it stores the final state.
    if checkpoints is not None and final_state is None:
        raise ValueError("chain checkpoints require a final state")
    pool = None if checkpoints is None else checkpoints.state_pool
    return _compile_chain_forward.by_args(
        get_dtype(q.dtype),
        get_dtype(gate.dtype),
        get_dtype(beta.dtype),
        offsets_dtype(cu_seqlens),
        floating_tensor_dtype(final_state),
        floating_tensor_dtype(seed),
        int(q.shape[3]),
        int(v.shape[3]),
        int(chain_rows),
        int(num_sm),
        # Every tensor the launch addresses except the int32 offsets and routes, which hold one entry
        # per sequence.
        int64_scratch or requires_int64_abi(q, k, v, gate, beta, o, seed, final_state, pool),
        operand_dtypes(TORCH_NAMES[q.dtype], intra_chunk_dtypes),
        bool(fastmath),
        floating_tensor_dtype(pool),
        bool(saved_states),
        bool(save_transitions),
        bool(commit_boundary),
        raw_inputs is not None,
    )
