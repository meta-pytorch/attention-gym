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
# (python/cudnn/linear_attention/frost/kernel/gdn_chain_forward_f16.py); the launch compiles once
# per static configuration through jit_cache over fake TVM-FFI tensor signatures, with an
# int64-extent variant for oversized tensors, and runs on the environment stream; the upstream-only
# expand_num, safe_gate/A_log/dt_bias, beta-sigmoid, and negative-eigenvalue host paths removed at
# their pinned values; Ruff formatting. Every launch is a warpdrive (CuTeDSL 4.6.2) kernel
# and the chain prologue builds only tables (no per-piece descriptor arrays); the batch-invariant
# length rule and checkpoint-cadence piece units the drivers never compile are gone.

"""One compiled launch for the GDN chain forward: chain tables, T pass, fused summary, fp32 state
chain and prefill issued from a single host, so the Python side crosses into the DSL once per call
instead of five times. Every kernel is a warpdrive kernel (``piece_chain``, ``gdn_tinv``,
``gdn_summary``, ``gdn_prefill``) addressing every piece through ``ragged_tma``
descriptors. A buffer that two kernels read through different signature types (the summary's
``state_out`` is the state chain's ``H``) is passed twice, once per type."""

from functools import partial

import cuda.bindings.driver as cuda
import cutlass
from cutlass import cute

from attn_gym._backends.cute.utils import requires_int64_abi
from attn_gym.linear.types import RawInputs
from attn_gym.warpdrive.cache import compile_tvm_ffi, jit_cache, make_fake_compact_tensor
from attn_gym.warpdrive.primitives.ragged_tma import make_fake_tma_slots

from .. import gdn_prefill, gdn_summary, gdn_tinv, piece_chain
from ..common import GDN_B_T as B_T
from ..contract import floating_tensor_dtype, get_dtype
from ..state_checkpoints import CheckpointTensors, make_checkpoint_signature
from .tvm_ffi import (
    make_counter_signature,
    make_dynamic_signature_tensor,
    make_raw_inputs_signature,
    work_items_signature,
)

OPT_LEVEL = 2


@cute.jit
def chain_forward_host(
    tinv_cfg: cutlass.Constexpr,
    summary_cfg: cutlass.Constexpr,
    prefill_cfg: cutlass.Constexpr,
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
    scheduler_prefill: cute.Tensor,
    tinv_rows: cute.Tensor,
    tinv_row_count: cute.Tensor,
    tinv: cute.Tensor,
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
    raw_inputs: RawInputs | None,
    stream: cuda.CUstream,
) -> None:
    prefill_op, prefill_sms = prefill_cfg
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
        # The prefill runs a CTA per SM and each summary a CTA per row: up to one row per SM,
        # order cannot shorten the critical path, so the tables skip the sort.
        num_ctas=prefill_sms,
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
        raw_inputs=raw_inputs,
    )
    summary_cfg.launch(
        k,
        v,
        gate,
        tinv,
        state_h_summary,
        state_m_summary,
        work_items_summary,
        summary_count,
        tma_slots,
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
        None,
        o,
        state_x_prefill,
        final_state,
        checkpoint_routes,
        None,
        tinv,
        work_items,
        main_count,
        scheduler_prefill,
        tma_slots,
        scale,
        cutlass.Int32(prefill_sms),
        stream,
        checkpoints=checkpoints,
        cu_seqlens=cu_seqlens,
        raw_inputs=raw_inputs,
    )


@jit_cache
def _compile_chain_forward(
    io_dtype,
    state_dtype,
    final_dtype,
    gate_dtype,
    beta_dtype,
    seed_dtype,
    num_sm,
    d_k,
    d_v,
    chain_rows,
    use_int64_offsets,
    checkpoint_dtype=None,
    commit_boundary: bool = False,
    raw_inputs: bool = False,
):
    """Compile the chain forward launch for one static configuration (dtypes, heads-independent
    state presence, dims, chain rows, ``commit_boundary``, device target); every extent is symbolic.
    ``use_int64_offsets`` widens the extents for tensors past the int32 ABI (strides are always
    int64, as upstream traced them). ``checkpoint_dtype`` is the dtype of the optional checkpoint
    pool."""
    extent = cute.sym_int64 if use_int64_offsets else cute.sym_int
    tensor = partial(make_dynamic_signature_tensor, use_int64_offsets=use_int64_offsets)

    def int_vector(align: int = 4):
        return make_fake_compact_tensor(cutlass.Int32, (extent(),), assumed_align=align)

    def summary_state():
        # The summary and prefill vector accesses need a compact, divisible inner mode.
        return make_fake_compact_tensor(state_dtype, (extent(), extent(), extent(), extent(divisibility=d_k)))

    tinv_cfg = gdn_tinv.bundle_hook(io_dtype, d_k, num_sm, raw_inputs)
    summary_cfg = gdn_summary.bundle_hook(io_dtype, state_dtype, d_k, d_v, raw_inputs)
    prefill_cfg = gdn_prefill.bundle_hook(
        io_dtype,
        state_dtype,
        beta_dtype,
        num_sm=num_sm,
        use_initial_state=True,
        store_final_state=final_dtype is not None,
        tinv_source="gmem",
        commit_boundary=commit_boundary,
        d_k=d_k,
        d_v=d_v,
        raw_inputs=raw_inputs,
    )
    flags = (num_sm, d_k, d_v, chain_rows, use_int64_offsets)
    dtypes = (io_dtype, state_dtype, final_dtype, gate_dtype, beta_dtype, seed_dtype)
    name = "gdn_chain_forward_" + "_".join(str(int(flag)) for flag in flags)
    name += "_" + "_".join("none" if dtype is None else dtype.__name__.lower() for dtype in dtypes)
    if checkpoint_dtype is not None:
        name += f"_ckpt_{checkpoint_dtype.__name__.lower()}"
    if commit_boundary:
        name += "_commit"
    if raw_inputs:
        name += "_raw"
    return compile_tvm_ffi(
        chain_forward_host,
        tinv_cfg,
        summary_cfg,
        prefill_cfg,
        d_v,
        d_k,
        chain_rows,
        *(cutlass.Int32(0) for _ in range(4)),
        cutlass.Float32(0),
        *(tensor(io_dtype, 3) for _ in range(3)),  # q, k, v
        *(tensor(dtype, 2, assumed_align=dtype.width // 8) for dtype in (gate_dtype, beta_dtype)),
        tensor(io_dtype, 3),  # o
        int_vector(),  # cu_seqlens
        int_vector(),  # cu_pieces
        int_vector(align=16),  # main_rows
        int_vector(align=16),  # summary_rows
        int_vector(),  # main_count
        int_vector(),  # summary_count
        work_items_signature(extent()),
        work_items_signature(extent()),  # work_items_summary
        int_vector(),  # scheduler_all
        int_vector(),  # scheduler_prefill
        tensor(cutlass.Int32, 2),  # tinv_rows
        int_vector(),  # tinv_row_count
        tensor(io_dtype, 4, assumed_align=128),  # tinv
        summary_state(),  # state_h_summary
        summary_state(),  # state_m_summary
        *(tensor(state_dtype, 4) for _ in range(3)),  # state_h/m/x_chain
        tensor(seed_dtype, 4, assumed_align=4),
        summary_state(),  # state_x_prefill
        tensor(final_dtype, 4),
        make_fake_tma_slots(extent()),
        make_checkpoint_signature(checkpoint_dtype, use_int64_offsets),
        make_counter_signature(cute.sym_int()) if checkpoint_dtype is not None else None,
        make_raw_inputs_signature(1) if raw_inputs else None,
        name=name,
        opt_level=OPT_LEVEL,
    )


def build_chain_forward(
    *,
    q,
    k,
    v,
    gate,
    beta,
    o,
    tinv,
    state_h,
    state_m,
    state_x,
    seed,
    final_state,
    b_t,
    chain_rows,
    num_sm,
    checkpoints=None,
    commit_boundary=False,
    raw_inputs=None,
):
    """Return the compiled chain forward launch over the buffers of one plan: compiled (and
    persisted) once per static configuration (dtypes, dims, seed and final-state presence,
    chain rows, device, the checkpoint pool's dtype, ``commit_boundary`` and the presence of
    ``raw_inputs``, NOTE [Raw GDN inputs] in ``gdn_raw``). With validated
    ``checkpoints``, the piece that reaches an active route's selected prefix publishes it."""
    # The prefill fences its final TMEM state loads only when it stores the final state.
    if checkpoints is not None and final_state is None:
        raise ValueError("chain checkpoints require a final state")
    pool = None if checkpoints is None else checkpoints.state_pool
    if b_t != B_T:
        raise ValueError(f"the GDN chain runs b_t={B_T} chunks, got {b_t}")
    if state_h.dtype != state_x.dtype or state_h.dtype != state_m.dtype:
        raise TypeError("the chain states must share one dtype")
    # Every tensor the launch addresses; bounded int32 tables and counters excepted.
    use_int64_offsets = requires_int64_abi(
        q,
        k,
        v,
        gate,
        beta,
        o,
        tinv,
        state_h,
        state_m,
        state_x,
        seed,
        final_state,
        pool,
    )
    return _compile_chain_forward.by_args(
        get_dtype(q.dtype),
        get_dtype(state_x.dtype),
        floating_tensor_dtype(final_state),
        get_dtype(gate.dtype),
        get_dtype(beta.dtype),
        floating_tensor_dtype(seed),
        int(num_sm),
        int(q.shape[2]),
        int(v.shape[2]),
        int(chain_rows),
        use_int64_offsets,
        floating_tensor_dtype(pool),
        commit_boundary,
        raw_inputs is not None,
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
    chain,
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
    raw_inputs=None,
) -> None:
    """Replay the five chain-forward launches in one call on the current stream. Pass the
    build's ``checkpoints`` with the per-sequence ``checkpoint_routes`` (null routes never publish)."""
    state_h, state_m, state_x = chain["state_h"], chain["state_m"], chain["state_x"]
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
        chain["scheduler_prefill"],
        chain["tinv_rows"],
        chain["tinv_row_count"],
        chain["tinv"],
        state_h,
        state_m,
        state_h,
        state_m,
        state_x,
        seed,
        state_x,
        final_state,
        tma_slots,
        checkpoints,
        checkpoint_routes,
        raw_inputs,
    )
