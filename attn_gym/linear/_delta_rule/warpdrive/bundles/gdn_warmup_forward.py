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
# (python/cudnn/linear_attention/frost/kernel/gdn_warmup_forward_f16.py); the launch compiles once
# per static configuration through jit_cache over fake TVM-FFI tensor signatures (independent
# state_in/state_out extents), with an int64-extent variant for oversized tensors, and runs on the
# environment stream; the paged-state prefill flag is threaded through; the upstream-only
# expand_num, safe_gate/A_log/dt_bias, beta-sigmoid, negative-eigenvalue, and
# log2_threshold-override host paths removed at their pinned values; Ruff formatting.

"""One compiled launch for the GDN warmup, uncut and dv_split forwards: the split-K table (plan,
scan and walk, warmup only), the work-table prologue and the prefill, issued from a single host so
the Python side crosses into the DSL once per call. A device plan launches its work table on its
own (``work_tables.build_work_table``) and this bundle with the prefill alone. All three are warpdrive kernels
(``work_tables`` and ``gdn_prefill``); they address every sequence through
``ragged_tma`` descriptors, so the launch needs only the small early-end slot buffer. It views its
scratch buffers in one allocation (``scratch_specs``)."""

from functools import partial

import cuda.bindings.driver as cuda
import cutlass
from cutlass import cute

from attn_gym._backends.cute.utils import requires_int64_abi
from attn_gym.linear._delta_rule.gate import RawInputs
from attn_gym.warpdrive.cache import compile_tvm_ffi, jit_cache, make_fake_compact_tensor

from .. import gdn_prefill, work_tables
from ..common import GDN_B_T as B_T
from ..contract import floating_tensor_dtype, get_dtype, paged_state_align
from ..scratch import cute_views, warmup_specs
from ..state_checkpoints import CheckpointTensors, make_checkpoint_signature
from ..state_rows import state_align_suffix
from .tvm_ffi import (
    make_counter_signature,
    make_dynamic_signature_tensor,
    make_packed_operand_signature,
    make_raw_inputs_signature,
    paged_pool_signature,
    scratch_signature,
    token_rows,
)

OPT_LEVEL = 2


def scratch_specs(tokens, num_seqs, heads_out, item_rows, tiles_per_head: int, split: bool):
    """The launch's scratch (``scratch.warmup_specs``): the driver allocates it, the launch views it."""
    return warmup_specs(
        tokens, num_seqs, heads_out, item_rows, b_t=B_T, tiles_per_head=tiles_per_head, slot_tensors=4, split=split
    )


@cute.jit
def warmup_forward_host(
    split: cutlass.Constexpr,
    work_table: cutlass.Constexpr[bool],
    prefill_cfg: cutlass.Constexpr,
    tiles_per_head: cutlass.Constexpr[int],
    use_int64_offsets: cutlass.Constexpr[bool],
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
    gate: cute.Tensor,
    beta: cute.Tensor | None,
    o: cute.Tensor,
    cu_seqlens: cute.Tensor,
    state_in: cute.Tensor | None,
    state_out: cute.Tensor | None,
    seed_indices: cute.Tensor | None,
    has_initial_state: cute.Tensor | None,
    scratch: cute.Tensor,
    item_rows: cutlass.Int64,
    checkpoints: CheckpointTensors | None,
    raw_inputs: RawInputs | None,
    stream: cuda.CUstream,
) -> None:
    """``split`` is the split table's :class:`~work_tables.SplitStatic` (None: the uncut
    table); the eight scalars after it are its runtime values (zeros when uncut). Without
    ``work_table`` the prefill reads a table an earlier launch built. ``scratch`` holds the
    ``scratch_specs`` buffers."""
    q, k, v, gate, beta, o = (token_rows(operand) for operand in (q, k, v, gate, beta, o))
    specs = scratch_specs(
        cutlass.Int64(gate.shape[0]),
        cutlass.Int64(cu_seqlens.shape[0]) - 1,
        cutlass.Int64(gate.shape[1]),
        item_rows,
        tiles_per_head,
        split is not None,
    )
    views = cute_views(scratch, specs, use_int64_offsets)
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
            views["chunk_scratch"],
            views["item_scratch"],
            views["work_count"],
            stream,
        )
    if cutlass.const_expr(work_table):
        work_tables.launch_work_table(
            B_T,
            cutlass.Int32(gate.shape[1]) * cutlass.Int32(tiles_per_head),
            cutlass.Int32(gate.shape[0]),
            cu_seqlens,
            views["item_scratch"],
            views["work_count"],
            views["work_items"],
            views["scheduler"],
            stream,
            state_indices=seed_indices if cutlass.const_expr(has_initial_state is not None) else None,
            has_initial_state=has_initial_state,
        )
    prefill_op, prefill_sms = prefill_cfg
    prefill_op.launch(
        q,
        k,
        v,
        gate,
        beta,
        o,
        state_in,
        state_out,
        seed_indices,
        has_initial_state,
        None,
        views["work_items"],
        views["work_count"],
        views["scheduler"],
        views["tma_slots"],
        scale,
        cutlass.Int32(prefill_sms),
        stream,
        checkpoints=checkpoints,
        raw_inputs=raw_inputs,
    )


@jit_cache
def _compile_warmup_forward(
    io_dtype,
    state_dtype,
    gate_dtype,
    beta_dtype,
    split,
    num_sms,
    use_initial_state,
    store_final_state,
    has_seed_indices,
    paged_state,
    has_initial_state,
    d_k,
    d_v,
    tiles_per_head,
    use_int64_offsets,
    state_align=16,
    checkpoint_dtype=None,
    work_table=True,
    commit_boundary=False,
    raw_inputs=False,
):
    """Compile the warmup or uncut forward launch for one static configuration (dtypes, gate and
    state flags, split-table geometry, d_v split, device target); every extent is symbolic.
    ``use_int64_offsets`` widens the extents for tensors past the int32 ABI (strides are always
    int64, as upstream traced them). ``state_align`` is the state rows' byte alignment
    (``paged_state_align``). Without ``work_table`` the launch runs the prefill alone."""
    extent = cute.sym_int64 if use_int64_offsets else cute.sym_int
    tensor = partial(make_dynamic_signature_tensor, use_int64_offsets=use_int64_offsets)
    operand = partial(make_packed_operand_signature, use_int64_offsets=use_int64_offsets)

    def state():
        if paged_state:
            return paged_pool_signature(state_dtype, extent, state_align)
        return tensor(state_dtype, 4, assumed_align=state_align)

    prefill_cfg = gdn_prefill.bundle_hook(
        io_dtype,
        state_dtype,
        beta_dtype,
        num_sm=num_sms,
        use_initial_state=use_initial_state,
        store_final_state=store_final_state,
        tinv_source="compute",
        d_k=d_k,
        d_v=d_v // tiles_per_head,
        tiles_per_head=tiles_per_head,
        paged_state=paged_state,
        state_align=state_align,
        commit_boundary=commit_boundary,
        raw_inputs=raw_inputs,
    )
    flags = (
        num_sms,
        use_initial_state,
        store_final_state,
        has_seed_indices,
        paged_state,
        has_initial_state,
        d_k,
        d_v,
        tiles_per_head,
        use_int64_offsets,
    )
    dtypes = (io_dtype, state_dtype, gate_dtype, beta_dtype)
    name = "gdn_warmup_forward_" + "_".join(str(int(flag)) for flag in flags)
    name += "_split_" + ("none" if split is None else "_".join(str(v) for v in split))
    name += "_" + "_".join("none" if dtype is None else dtype.__name__.lower() for dtype in dtypes)
    name += state_align_suffix(state_align)
    if checkpoint_dtype is not None:
        name += f"_ckpt_{checkpoint_dtype.__name__.lower()}"
    if not work_table:
        name += "_prefill_only"
    if commit_boundary:
        name += "_commit"
    if raw_inputs:
        name += "_raw"
    return compile_tvm_ffi(
        warmup_forward_host,
        split,
        work_table,
        prefill_cfg,
        tiles_per_head,
        use_int64_offsets,
        *(cutlass.Int32(0) for _ in range(4)),
        cutlass.Float32(0),
        *(cutlass.Int32(0) for _ in range(3)),
        cutlass.Float32(0),
        *(operand(io_dtype, 4) for _ in range(3)),  # q, k, v
        *(operand(dtype, 3, assumed_align=dtype.width // 8) for dtype in (gate_dtype, beta_dtype)),
        operand(io_dtype, 4),  # o
        make_counter_signature(extent()),  # cu_seqlens
        state() if use_initial_state else None,
        state() if store_final_state else None,
        make_counter_signature(extent()) if has_seed_indices else None,
        make_fake_compact_tensor(cutlass.Uint8, (extent(),), assumed_align=1) if has_initial_state else None,
        scratch_signature(),
        cutlass.Int64(0),  # item_rows
        make_checkpoint_signature(checkpoint_dtype, use_int64_offsets),
        make_raw_inputs_signature(1) if raw_inputs else None,
        name=name,
        opt_level=OPT_LEVEL,
    )


def build_warmup_forward(
    *,
    q,
    k,
    v,
    gate,
    beta,
    o,
    cu_seqlens,
    state_in,
    state_out,
    seed_indices,
    checkpoints,
    int64_scratch,
    split,
    n_tiles,
    ideal_chunks,
    num_sm,
    b_t,
    tiles_per_head=1,
    has_initial_state=None,
    paged_state=False,
    work_table=True,
    commit_boundary=False,
    raw_inputs=None,
):
    """Return ``(compiled, facts)`` for the warmup or uncut forward over the buffers of one plan:
    the launch is compiled (and persisted) once per static configuration, so every shape-dependent
    value is a launch argument. ``facts`` is the split table's
    :class:`~work_tables.SplitTableFacts`, None for the uncut table. Without ``work_table`` the
    launch runs the uncut prefill alone over a table built beforehand. ``int64_scratch`` marks scratch
    past the int32 ABI. The presence of ``raw_inputs`` selects the kernels that take them
    (NOTE [Raw GDN inputs] in ``gdn_raw``)."""
    if b_t != B_T:
        raise ValueError(f"the GDN forward runs b_t={B_T} chunks, got {b_t}")
    facts = None
    if split:
        facts = work_tables.split_table_facts(
            gate.select(0, 0), cu_seqlens, n_tiles=n_tiles, ideal_chunks=ideal_chunks, num_sms=num_sm, b_t=b_t
        )
    state_src = state_in if state_in is not None else state_out
    state_dtype = get_dtype(state_src.dtype) if state_src is not None else cutlass.Float32
    # Every tensor the launch addresses; bounded int32 routing arrays and counters excepted.
    pool = None if checkpoints is None else checkpoints.state_pool
    use_int64_offsets = int64_scratch or requires_int64_abi(
        q, k, v, gate, beta, o, state_in, None if state_out is state_in else state_out, pool
    )
    compiled = _compile_warmup_forward.by_args(
        get_dtype(q.dtype),
        state_dtype,
        get_dtype(gate.dtype),
        get_dtype(beta.dtype),
        None if facts is None else facts.static,
        int(num_sm),
        state_in is not None,
        state_out is not None,
        seed_indices is not None,
        bool(paged_state),
        has_initial_state is not None,
        int(q.shape[3]),
        int(v.shape[3]),
        int(tiles_per_head),
        use_int64_offsets,
        paged_state_align(state_in) if paged_state else 16,
        floating_tensor_dtype(pool),
        work_table,
        commit_boundary,
        raw_inputs is not None,
    )
    return compiled, facts
