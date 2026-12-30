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
descriptors. The host views its scratch in one allocation (``chain_scratch_specs``)."""

from functools import partial

import cuda.bindings.driver as cuda
import cutlass
import cutlass.torch
import torch
from cutlass import cute

from attn_gym._backends.cute.utils import requires_int64_abi
from attn_gym.linear._delta_rule.gate import RawInputs
from attn_gym.warpdrive.cache import compile_tvm_ffi, jit_cache, make_fake_compact_tensor

from .. import gdn_prefill, gdn_summary, gdn_tinv, piece_chain
from ..common import GDN_B_T as B_T
from ..contract import floating_tensor_dtype, get_dtype
from ..scratch import cells, chain_specs, cute_views, dynamic_rows, tinv_specs
from ..state_checkpoints import CheckpointTensors, make_checkpoint_signature
from .tvm_ffi import (
    make_counter_signature,
    make_dynamic_signature_tensor,
    make_packed_operand_signature,
    make_raw_inputs_signature,
    scratch_signature,
    token_rows,
)

OPT_LEVEL = 2


def chain_scratch_specs(
    tokens, num_seqs, piece_slots, heads_out, dim_v: int, dim_k: int, saved: bool, io_dtype: torch.dtype
):
    """The launch's scratch: the driver allocates it, the launch views it. Adds the T^-1 tiles, one per
    chunk of a piece, and their row table."""
    specs = chain_specs(
        num_seqs, piece_slots, heads_out, dim_v, dim_k, b_t=B_T, slot_tensors=4, schedulers=1, saved=saved
    )
    specs.update(tinv_specs(tokens, piece_slots, heads_out, io_dtype))
    return specs


@cute.jit
def chain_forward_host(
    tinv_cfg: cutlass.Constexpr,
    summary_cfg: cutlass.Constexpr,
    prefill_cfg: cutlass.Constexpr,
    dim_v: cutlass.Constexpr[int],
    dim_k: cutlass.Constexpr[int],
    chain_rows: cutlass.Constexpr[int],
    saved_states: cutlass.Constexpr[bool],
    use_int64_offsets: cutlass.Constexpr[bool],
    io_dtype: cutlass.Constexpr,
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
        io_dtype,
    )
    views = cute_views(scratch, specs, use_int64_offsets)
    main_rows, summary_rows = views["main_rows"], views["summary_rows"]
    # The last entry of each row table is its work table's row count.
    main_count, summary_count = cells(main_rows, num_seqs, 1), cells(summary_rows, num_seqs, 1)
    state_h = views["state_h"]
    if cutlass.const_expr(not saved_states):
        state_m, state_x = views["state_m"], views["state_x"]
    prefill_op, prefill_sms = prefill_cfg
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
        views["schedulers"],
        stream,
        rows=views["tinv_rows"],
        row_count=views["tinv_row_count"],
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
        views["cu_pieces"],
        views["tinv"],
        views["tinv_rows"],
        views["tinv_row_count"],
        views["tma_slots"],
        cutlass.Int32(tinv_sms),
        stream,
        emit_row_table=False,
        raw_inputs=raw_inputs,
    )
    summary_cfg.launch(
        k,
        v,
        gate,
        views["tinv"],
        state_h,
        state_m,
        views["work_items_summary"],
        summary_count,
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
        *map(dynamic_rows, (state_h, state_m, state_x)),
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
        state_x,
        final_state,
        checkpoint_routes,
        None,
        views["tinv"],
        views["work_items"],
        main_count,
        views["schedulers"],
        views["tma_slots"],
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
    saved_states: bool = False,
    commit_boundary: bool = False,
    raw_inputs: bool = False,
):
    """Compile the chain forward launch for one static configuration (dtypes, heads-independent
    state presence, dims, chain rows, ``commit_boundary``, device target); every extent is symbolic.
    ``use_int64_offsets`` widens the extents for tensors past the int32 ABI (strides are always
    int64, as upstream traced them). ``checkpoint_dtype`` is the dtype of the optional checkpoint
    pool. ``saved_states`` takes the piece states M and X from the caller, which keeps them for a backward."""
    extent = cute.sym_int64 if use_int64_offsets else cute.sym_int
    tensor = partial(make_dynamic_signature_tensor, use_int64_offsets=use_int64_offsets)
    operand = partial(make_packed_operand_signature, use_int64_offsets=use_int64_offsets)
    state_dtype = cutlass.Float32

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
    dtypes = (io_dtype, final_dtype, gate_dtype, beta_dtype, seed_dtype)
    name = "gdn_chain_forward_" + "_".join(str(int(flag)) for flag in flags)
    name += "_" + "_".join("none" if dtype is None else dtype.__name__.lower() for dtype in dtypes)
    if checkpoint_dtype is not None:
        name += f"_ckpt_{checkpoint_dtype.__name__.lower()}"
    if saved_states:
        name += "_states"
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
        saved_states,
        use_int64_offsets,
        cutlass.torch.dtype(io_dtype),
        *(cutlass.Int32(0) for _ in range(2)),  # piece_slots, span_budget
        cutlass.Float32(0),  # scale
        *(operand(io_dtype, 4) for _ in range(3)),  # q, k, v
        *(operand(dtype, 3, assumed_align=dtype.width // 8) for dtype in (gate_dtype, beta_dtype)),
        operand(io_dtype, 4),  # o
        make_counter_signature(extent()),  # cu_seqlens
        scratch_signature(),
        *(summary_state() if saved_states else None for _ in range(2)),  # state_m, state_x
        tensor(seed_dtype, 4, assumed_align=4),
        tensor(final_dtype, 4),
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
    seed,
    final_state,
    chain_rows,
    num_sm,
    int64_scratch,
    checkpoints=None,
    saved_states=False,
    commit_boundary=False,
    raw_inputs=None,
):
    """Return the compiled chain forward launch over ``[1, T, ...]`` operands: compiled (and
    persisted) once per static configuration (dtypes, dims, seed and final-state presence,
    chain rows, device, the checkpoint pool's dtype, ``saved_states``, ``commit_boundary`` and the
    presence of ``raw_inputs`` (NOTE [Raw GDN inputs] in ``gdn_raw``). ``int64_scratch`` marks
    scratch past the int32 ABI. With validated
    ``checkpoints``, the piece that reaches an active route's selected prefix publishes it."""
    # The prefill fences its final TMEM state loads only when it stores the final state.
    if checkpoints is not None and final_state is None:
        raise ValueError("chain checkpoints require a final state")
    pool = None if checkpoints is None else checkpoints.state_pool
    return _compile_chain_forward.by_args(
        get_dtype(q.dtype),
        floating_tensor_dtype(final_state),
        get_dtype(gate.dtype),
        get_dtype(beta.dtype),
        floating_tensor_dtype(seed),
        int(num_sm),
        int(q.shape[3]),
        int(v.shape[3]),
        int(chain_rows),
        # Every tensor the launch addresses; bounded int32 offsets and routes excepted.
        int64_scratch or requires_int64_abi(q, k, v, gate, beta, o, seed, final_state, pool),
        floating_tensor_dtype(pool),
        saved_states,
        commit_boundary,
        raw_inputs is not None,
    )
