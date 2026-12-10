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
# (python/cudnn/linear_attention/frost/kernel/kda_warmup_forward_f16.py); the host nests the prep,
# prefill, and prep-prefill Ops and compiles through a @jit_cache function over fake TVM-FFI
# signatures (+int64 variants), launching live tensors on the current Torch stream (unused
# device/stream arguments dropped); optional
# paged-state routes through the prologue compaction and the prefill; upstream's constexpr knobs
# pruned (allow_neg_eigval, expand_num, the log2_threshold override) or merged into the raw inputs
# (safe_gate, A_log/dt_bias, beta sigmoid, Q/K L2 norm); Ruff formatting. The split table, the
# work-table prologue (with the prep's row table), the prep and the prefills run as CuTeDSL 4.6.2
# kernels, so no descriptor workspace is built.

"""One compiled launch for the KDA warmup and uncut forwards: the split-K table (plan, scan and
walk, warmup only), the work-table prologue (with the prep's chunk row table), the shared prep and
the prefill issued from a single host, so the Python side crosses into the DSL once per call. A
device plan launches its work table on its own (``work_tables.build_work_table``) and this bundle
with the prep and prefill alone.
Every kernel is a warpdrive kernel (``work_tables``, ``kda_prep``, ``kda_prefill`` /
``kda_prep_prefill``) addressing every sequence through ``ragged_tma`` descriptors."""

from functools import partial
from typing import NamedTuple

import cuda.bindings.driver as cuda
import cutlass
import cutlass.torch
import torch
from cutlass import cute

from attn_gym._backends.cute.utils import requires_int64_abi
from attn_gym.linear._delta_rule.gate import RawInputs
from attn_gym.warpdrive.cache import compile_tvm_ffi, jit_cache

from .. import kda_prefill, kda_prep, kda_prep_prefill, work_tables
from ..common import KDA_B_T as B_T
from ..common import TORCH_NAMES, chunk_series_rows
from ..contract import (
    floating_tensor_dtype,
    get_dtype,
    offsets_dtype,
    op_dtype_name,
    paged_state_align,
)
from ..kda_common import OperandDtypes, a_record_words, operand_dtypes
from ..scratch import cute_views, warmup_specs
from ..state_checkpoints import CheckpointTensors, make_checkpoint_signature
from ..state_rows import state_align_suffix
from .tvm_ffi import (
    make_dynamic_signature_tensor,
    make_packed_operand_signature,
    make_paged_route_signatures,
    make_raw_inputs_signature,
    paged_pool_signature,
    scratch_signature,
    token_rows,
)


class PrepStatic(NamedTuple):
    """The static part of the shared prep's record shapes."""

    io_dtype: torch.dtype
    dim_k: int
    a_words: int


def scratch_specs(
    tokens, num_seqs, heads_out, item_rows, tiles_per_head: int, split: bool, prep: PrepStatic | None = None
):
    """The launch's scratch: the driver allocates it, the launch views it. ``prep`` adds the K/Q
    decay, T, A, diagonal and row table that the value tiles share."""
    specs = warmup_specs(
        tokens, num_seqs, heads_out, item_rows, b_t=B_T, tiles_per_head=tiles_per_head, slot_tensors=5, split=split
    )
    if prep is not None:
        rows = chunk_series_rows(tokens, num_seqs, B_T)
        operand = (rows, heads_out, B_T, prep.dim_k), prep.io_dtype
        specs.update(
            prep_k_decay=operand,
            prep_q_decay=operand,
            prep_t=operand,
            prep_a=((rows, heads_out, prep.a_words), torch.int32),
            prep_diag=((rows, heads_out, prep.dim_k), torch.float32),
            prep_rows=((rows, 4), torch.int32),
            prep_row_count=((1,), torch.int32),
        )
    return specs


@cute.jit
def warmup_forward_host(
    split: cutlass.Constexpr,
    work_table: cutlass.Constexpr[bool],
    prefill_op: cutlass.Constexpr,
    prep_op: cutlass.Constexpr,
    prep_static: cutlass.Constexpr,
    tiles_per_head: cutlass.Constexpr[int],
    num_sms: cutlass.Constexpr[int],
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
    beta: cute.Tensor,
    o: cute.Tensor,
    cu_seqlens: cute.Tensor,
    state_in: cute.Tensor | None,
    state_out: cute.Tensor | None,
    state_indices: cute.Tensor | None,
    has_initial_state: cute.Tensor | None,
    scratch: cute.Tensor,
    item_rows: cutlass.Int64,
    pieces: cutlass.Int32,
    entry_states: cute.Tensor | None,
    checkpoints: CheckpointTensors | None,
    raw_inputs: RawInputs | None,
    stream: cuda.CUstream,
) -> None:
    """``split`` is the split table's :class:`~work_tables.SplitStatic` (None: the uncut
    table); the eight scalars after the constexprs are its runtime values (zeros when uncut).
    Without ``work_table``, the device plan already built both tables.
    ``prep_op`` (None without the shared prep) runs the prep ahead of the prep-fed prefill.
    With ``entry_states`` the prefill stores the state entering each piece of a
    ``pieces``-piece chain backward. ``scratch`` holds the ``scratch_specs`` buffers."""
    q, k, v, gate, beta, o = (token_rows(operand) for operand in (q, k, v, gate, beta, o))
    specs = scratch_specs(
        cutlass.Int64(gate.shape[0]),
        cutlass.Int64(cu_seqlens.shape[0]) - 1,
        cutlass.Int64(gate.shape[1]),
        item_rows,
        tiles_per_head,
        split is not None,
        prep_static,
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
        # Up to one item per CTA runs unsorted (num_ctas): the prefills claim one item per CTA there.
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
            num_ctas=num_sms,
            state_indices=state_indices,
            has_initial_state=has_initial_state,
            rows=views.get("prep_rows"),
            row_count=views.get("prep_row_count"),
            rows_b_t=B_T if cutlass.const_expr(prep_op is not None) else 0,
        )
    if cutlass.const_expr(prep_op is not None):
        prep_op.launch(
            q,
            k,
            gate,
            beta,
            views["prep_k_decay"],
            views["prep_q_decay"],
            views["prep_t"],
            views["prep_a"],
            views["prep_diag"],
            views["prep_rows"],
            views["prep_row_count"],
            views["tma_slots"],
            stream,
            raw_inputs=raw_inputs,
        )
        prefill_op.launch(
            v,
            views["prep_k_decay"],
            views["prep_q_decay"],
            views["prep_t"],
            views["prep_a"],
            views["prep_diag"],
            state_in,
            o,
            state_out,
            state_indices,
            has_initial_state,
            views["work_items"],
            views["work_count"],
            views["scheduler"],
            views["tma_slots"],
            scale,
            stream,
            checkpoints=checkpoints,
        )
    else:
        prefill_op.launch(
            q,
            k,
            v,
            gate,
            beta,
            state_in,
            o,
            state_out,
            state_indices,
            has_initial_state,
            views["work_items"],
            views["work_count"],
            views["scheduler"],
            views["tma_slots"],
            scale,
            stream,
            entry_states=entry_states,
            cu_seqlens=cu_seqlens,
            pieces=pieces,
            checkpoints=checkpoints,
            raw_inputs=raw_inputs,
        )


@jit_cache
def _compile_warmup_forward(
    split: work_tables.SplitStatic | None,
    num_sms: int,
    io_dtype,
    gate_dtype,
    beta_dtype,
    cu_seqlens_dtype,
    state_in_dtype,
    state_out_dtype,
    d_k: int,
    d_v: int,
    tiles_per_head: int,
    prep: bool,
    use_int64_offsets: bool,
    precision: OperandDtypes,
    paged_state: int = 0,
    fastmath: bool = True,
    state_align: int = 16,
    entry_states: bool = False,
    checkpoint_dtype=None,
    work_table=True,
    commit_boundary: bool = False,
    raw_inputs: bool = False,
):
    """Compile the warmup / uncut forward host for one static config over fake tensors that repeat
    the standalone builds' placeholders; absent tensors have a None dtype. ``paged_state`` is 0
    without paged routing, 1 with per-sequence routes and 2 with routes plus the fresh-slot byte
    mask; ``state_align`` is the state rows' byte alignment (``paged_state_align``).
    ``precision`` holds the resolved operand dtypes (``kda_common.operand_dtypes``).
    ``entry_states`` stores a chain backward's piece entry states (per-tile prefill only).
    Without ``work_table`` the launch runs only the prep and prefill."""
    if entry_states and (prep or split is not None or paged_state):
        raise ValueError("only the uncut per-tile prefill stores piece entry states")
    i64 = use_int64_offsets
    io, gate_name = op_dtype_name(io_dtype), op_dtype_name(gate_dtype)
    states = (state_in_dtype is not None, state_out_dtype is not None, paged_state, num_sms)
    prep_op = None
    if prep:
        if d_v // tiles_per_head != kda_prep_prefill.D_V:
            raise ValueError("the KDA prep prefill runs 64-column value tiles")
        prefill_op = kda_prep_prefill.KdaPrepPrefill(
            io,
            d_k,
            tiles_per_head,
            *states,
            state_align=state_align,
            solve_dtype=precision.solve_dtype,
            commit_boundary=commit_boundary,
        )
        prep_op = kda_prep.KdaPrep(
            io,
            gate_name,
            d_k,
            num_sms,
            fastmath,
            precision=precision,
        )
    else:
        prefill_cls = kda_prefill.prefill_for_tiles(tiles_per_head)
        prefill_op = prefill_cls(
            io,
            gate_name,
            d_k,
            d_v // tiles_per_head,
            tiles_per_head,
            *states,
            fastmath,
            state_align=state_align,
            precision=precision,
            entry_states=entry_states,
            commit_boundary=commit_boundary,
        )
    static = (
        num_sms,
        d_k,
        d_v,
        tiles_per_head,
        state_in_dtype is not None,
        state_out_dtype is not None,
        prep,
        i64,
        paged_state,
    )
    dtype_names = "_".join(
        "none" if dtype is None else dtype.__name__.lower()
        for dtype in (
            io_dtype,
            gate_dtype,
            beta_dtype,
            cu_seqlens_dtype,
            state_in_dtype,
            state_out_dtype,
        )
    )
    split_tag = "none" if split is None else "_".join(str(v) for v in split)

    extent = cute.sym_int64 if i64 else cute.sym_int
    tensor = partial(make_dynamic_signature_tensor, use_int64_offsets=i64)
    operand = partial(make_packed_operand_signature, use_int64_offsets=i64)

    def state_signature(dtype):
        if dtype is not None and paged_state:
            return paged_pool_signature(dtype, extent, state_align)
        return tensor(dtype, 4)

    routes, mask = (
        make_paged_route_signatures(cute.sym_int(), has_initial_state=paged_state == 2) if paged_state else (None, None)
    )

    name = (
        "kda_warmup_forward_"
        + "_".join(str(int(flag)) for flag in static)
        + f"_split_{split_tag}_{dtype_names}{state_align_suffix(state_align)}"
        + f"_{precision.decay_dtype}_{precision.solve_dtype}"
        + ("" if fastmath else "_nofm")
        + ("_entry" if entry_states else "")
    )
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
        prefill_op,
        prep_op,
        PrepStatic(cutlass.torch.dtype(io_dtype), d_k, a_record_words(precision)) if prep else None,
        tiles_per_head,
        num_sms,
        use_int64_offsets,
        *(cutlass.Int32(0) for _ in range(4)),  # n_heads_out, n_tiles, ideal_chunks, batch_size
        cutlass.Float32(0),  # log2_thresh
        *(cutlass.Int32(0) for _ in range(3)),  # n_scan_ctas, n_scan_blocks, n_walk_ctas
        cutlass.Float32(0),  # scale
        *(operand(io_dtype, 4) for _ in range(3)),  # q, k, v
        operand(gate_dtype, 4),
        operand(beta_dtype, 3, assumed_align=beta_dtype.width // 8),
        operand(io_dtype, 4),  # o
        tensor(cu_seqlens_dtype, 1, assumed_align=cu_seqlens_dtype.width // 8),
        state_signature(state_in_dtype),
        state_signature(state_out_dtype),
        routes,
        mask,
        scratch_signature(),
        cutlass.Int64(0),  # item_rows
        cutlass.Int32(0),  # pieces
        tensor(cutlass.Float32, 5) if entry_states else None,
        make_checkpoint_signature(checkpoint_dtype, i64),
        make_raw_inputs_signature(2) if raw_inputs else None,
        name=name,
        opt_level=2,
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
    checkpoints,
    int64_scratch,
    split,
    n_tiles,
    ideal_chunks,
    num_sm,
    b_t,
    tiles_per_head=1,
    prep=False,
    state_indices=None,
    has_initial_state=None,
    intra_chunk_dtypes,
    fastmath=True,
    entry_states=None,
    work_table=True,
    commit_boundary=False,
    raw_inputs=None,
):
    """Compile (persisted per static config: dtypes, dims, the split-K
    geometry, the d_v split, state presence, the int64 ABI) the warmup or uncut forward launch over
    the buffers of one plan; return ``(compiled, facts)`` with ``facts`` the split table's
    :class:`~work_tables.SplitTableFacts` (None for the uncut table). It launches on the
    current Torch stream. ``state_indices`` (int32 per sequence) and the optional uint8
    ``has_initial_state`` select paged state: ``state_in`` and ``state_out`` are then one pool
    routed per sequence (null, fresh and resumed slots). ``checkpoints`` optionally publishes
    the state at one selected prefix per sequence. ``fastmath=False`` selects the non-flushing
    gate exponentials. The requested operand precision selects the kernel variant.
    ``entry_states`` stores the state entering each piece of a chain backward. ``int64_scratch`` marks scratch past the
    int32 ABI. The presence of ``raw_inputs`` selects the kernels that transform them (NOTE [Raw inputs] in
    ``kda_common``)."""
    facts = None
    if split:
        facts = work_tables.split_table_facts(
            gate.select(0, 0), cu_seqlens, n_tiles=n_tiles, ideal_chunks=ideal_chunks, num_sms=num_sm, b_t=b_t
        )
    if state_indices is not None:
        if state_in is None or state_in is not state_out:
            raise ValueError("paged state routes one aliased state pool")
        if has_initial_state is not None and (
            has_initial_state.dtype != torch.uint8 or not has_initial_state.is_contiguous()
        ):
            raise ValueError("has_initial_state must be a contiguous uint8 mask")
    elif has_initial_state is not None:
        raise ValueError("has_initial_state requires state_indices")
    paged_state = 0 if state_indices is None else 1 + (has_initial_state is not None)
    state_align = 16 if state_indices is None else paged_state_align(state_in)
    pool = None if checkpoints is None else checkpoints.state_pool
    # Every tensor the launch addresses except the int32 offsets and routes: their fakes are compact
    # with a static unit stride, and they hold one entry per sequence.
    use_int64_offsets = int64_scratch or requires_int64_abi(
        q, k, v, gate, beta, o, state_in, None if state_out is state_in else state_out, entry_states, pool
    )
    compiled = _compile_warmup_forward.by_args(
        None if facts is None else facts.static,
        int(num_sm),
        get_dtype(q.dtype),
        get_dtype(gate.dtype),
        get_dtype(beta.dtype),
        offsets_dtype(cu_seqlens),
        floating_tensor_dtype(state_in),
        floating_tensor_dtype(state_out),
        int(q.shape[3]),
        int(v.shape[3]),
        int(tiles_per_head),
        bool(prep),
        use_int64_offsets,
        operand_dtypes(TORCH_NAMES[q.dtype], intra_chunk_dtypes),
        paged_state,
        bool(fastmath),
        state_align,
        entry_states is not None,
        floating_tensor_dtype(pool),
        work_table,
        commit_boundary,
        raw_inputs is not None,
    )
    return compiled, facts
