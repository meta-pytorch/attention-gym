# Copyright (c) 2026 Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Portable Triton forward affine summaries for delta-rule context parallelism.

One local shard of a delta-rule sequence acts on the recurrent state as an affine
map ``H_out = H_in @ A + B``. This kernel computes that summary directly from the
shared per-chunk WY factors (``kg``, ``w``, ``u``, ``cumulative_gate`` as produced
by ``chunk_kda_fwd_intra``) instead of running the full recurrence twice with
zero/identity probe states (see ``examples/linear/delta_rule_context_parallel.py``).

Math (K-first augmented state ``X`` of shape ``[K, V + K]``, fp32):

    X = [0 | I]
    per 64-token chunk c:
        Tmp        = W[c] @ X                 # [BT, V + K]
        Tmp[:, :V] = U[c] - Tmp[:, :V]
        Tmp[:, V:] =      - Tmp[:, V:]
        X          = diag(exp2(gk_last[c])) @ X + Kg[c]^T @ Tmp

The output is the V-first packed transpose ``X^T`` of shape ``[H, V + K, K]``:
rows ``[0:V]`` hold the state bias and rows ``[V:V+K]`` the state transition.
These are distinct from KDA's token-token query/key matrix ``A``.

Terms (see also NOTE [Terminology] in ``attn_gym.linear.context_parallel``):

    chunk         64 tokens (``BT``). The factor kernels lay chunks from each subsequence's
                  first token, so every subsequence has its own chunk grid.
    range         one row of ``bounds``: ``[start, stop)`` of whole chunks inside one
                  subsequence of the span (the staged contract only promises whole
                  subsequences, NOTE [Summary ranges are subsequences] in
                  ``attn_gym.linear.kda.stages``), which gets its own
                  ``[bias; transition]`` summary. ``R`` = number of rows. A range never spans
                  two documents; a row with ``start == stop`` scans nothing and yields the
                  identity.
    column tile   a ``BN``-wide slice of the ``V + K = 256`` augmented-state columns. One
                  program owns the ``[K, BN]`` state tile ``X[:, cols]`` for one head and one
                  work item; tiles ``< V / BN`` hold bias columns, the rest transition
                  columns.

The context-parallel routing passes exactly one range per fragment a rank owns: that
fragment's *last* subsequence, or an empty range when it ends its document. A fragment is one
contiguous global token range, so only its last subsequence can continue on another rank and
only its first can be continued; interior subsequences are whole documents that start from
zero. ``R`` therefore equals the rank's fragment count, while each row is one subsequence's
range (NOTE [Terminology], "Summary work is bounded by fragments").

Each program scans one work item (row layout and *partial* in ``work_items.py``), keeping one
FP32 ``[128, BN]`` augmented-state tile resident while scanning BT64 chunks. Raw
compact-layout pointers avoid host tensor descriptors, allocations, and synchronization in the
launch path, so a warmed specialization can be captured directly by a CUDA Graph.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from attn_gym._backends.triton.utils import exp2, launch_addressed, offset_strides, ptr_offset
from attn_gym.linear._delta_rule.triton.work_items import load_work_item

_CHUNK_SIZE = 64
_KEY_DIM = 128
_VALUE_DIM = 128
_SUMMARY_DIM = _VALUE_DIM + _KEY_DIM


def _select_block_columns(heads: int, capability: tuple[int, int]) -> int:
    """Select the measured Hopper column tile or a conservative portable default."""
    if capability != (9, 0):
        return 16
    if heads <= 8:
        return 8
    if heads <= 24:
        return 16
    return 32


@triton.jit
def affine_summary_fwd_kernel(
    kg,
    w,
    u,
    cumulative_gate,
    work,
    out,
    H: tl.constexpr,
    K: tl.constexpr,
    GATE_K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BN: tl.constexpr,
    WHOLE_RANGES: tl.constexpr,
    USE_INT64_OFFSETS: tl.constexpr,
    FASTMATH: tl.constexpr,
):
    """Scan one work item, head, and augmented-state column tile through its BT64 chunks.

    ``work_items.py`` defines the work-row layout. The partial last chunk is masked so
    tokens past the range's end contribute nothing; unused rows store the identity.
    ``FASTMATH`` selects the flushing ``tl.exp2`` or libdevice ``exp2`` for the state decay.
    """
    key_strides = offset_strides((H * K, K, 1), USE_INT64_OFFSETS)
    gate_strides = offset_strides((H * GATE_K, GATE_K, 1), USE_INT64_OFFSETS)
    value_strides = offset_strides((H * V, V, 1), USE_INT64_OFFSETS)
    out_strides = offset_strides((H * (V + K) * K, (V + K) * K, K, 1), USE_INT64_OFFSETS)
    head = tl.program_id(0)
    column_tile = tl.program_id(1)
    work_index = tl.program_id(2)
    if USE_INT64_OFFSETS:
        head = head.to(tl.int64)
        column_tile = column_tile.to(tl.int64)
        work_index = work_index.to(tl.int64)
    start, stop, chunk_begin, chunk_end = load_work_item(
        work, work_index, BT, WHOLE_RANGES, USE_INT64_OFFSETS
    )

    key = tl.arange(0, K)
    row = tl.arange(0, BT)
    column = column_tile * BN + tl.arange(0, BN)
    state = tl.where(column[None, :] == V + key[:, None], 1.0, 0.0).to(tl.float32)

    for chunk in tl.range(chunk_begin, chunk_end):
        token_start = start + chunk * BT
        token = token_start + row
        valid = token[:, None] < stop

        token_key_offset = ptr_offset(
            (token[:, None], head, key[None, :]),
            key_strides,
        )
        w_tile = tl.load(w + token_key_offset, mask=valid, other=0.0)
        u_tile = tl.load(
            u
            + ptr_offset(
                (token[:, None], head, column[None, :]),
                value_strides,
            ),
            mask=valid & (column[None, :] < V),
            other=0.0,
        )
        state_hi = state.to(w_tile.dtype)
        state_lo = (state - state_hi.to(tl.float32)).to(w_tile.dtype)
        tmp = u_tile.to(tl.float32) - tl.dot(w_tile, state_hi)
        tmp -= tl.dot(w_tile, state_lo)

        gate_offset = ptr_offset(
            (tl.minimum(token_start + BT - 1, stop - 1), head, tl.arange(0, GATE_K)),
            gate_strides,
        )
        decay = tl.load(cumulative_gate + gate_offset)
        state *= exp2(decay, FASTMATH)[:, None]

        kg_tile = tl.load(kg + token_key_offset, mask=valid, other=0.0)
        tmp_hi = tmp.to(kg_tile.dtype)
        tmp_lo = (tmp - tmp_hi.to(tl.float32)).to(kg_tile.dtype)
        state = tl.dot(tl.trans(kg_tile), tmp_hi, acc=state)
        state = tl.dot(tl.trans(kg_tile), tmp_lo, acc=state)

    out_offset = ptr_offset(
        (work_index, head, column[None, :], key[:, None]),
        out_strides,
    )
    tl.store(out + out_offset, state)


def launch_affine_summary_fwd(
    kg: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    cumulative_gate: torch.Tensor,
    work: torch.Tensor,
    partials: torch.Tensor,
    capability: tuple[int, int],
    *,
    whole_ranges: bool,
    fastmath: bool,
) -> None:
    """Scan one item per work row into ``partials[W, H, V + K, K]``."""
    heads = kg.shape[2]
    block_columns = _select_block_columns(heads, capability)
    launch_addressed(
        affine_summary_fwd_kernel[(heads, _SUMMARY_DIM // block_columns, work.shape[0])],
        kg,
        w,
        u,
        cumulative_gate,
        work,
        partials,
        H=heads,
        K=_KEY_DIM,
        GATE_K=1 if cumulative_gate.ndim == 3 else _KEY_DIM,
        V=_VALUE_DIM,
        BT=_CHUNK_SIZE,
        BN=block_columns,
        WHOLE_RANGES=whole_ranges,
        FASTMATH=fastmath,
        enable_reflect_ftz=fastmath,
        num_warps=8 if block_columns == 32 else 4,
        num_stages=2,
    )
