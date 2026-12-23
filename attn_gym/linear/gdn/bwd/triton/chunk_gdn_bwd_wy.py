# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
# Copyright (c) 2026 Meta Platforms, Inc. and affiliates.
#
# Portions are derived from flash-linear-attention and licensed under the MIT license;
# see https://github.com/fla-org/flash-linear-attention/graphs/contributors.
# The remaining portions use the BSD-style license in the repository root.
"""Triton backward kernels for the scalar-GDN WY representation.

``cumulative_gate`` contains per-chunk cumulative gates in log2 space.  The
intermediate gate derivatives below intentionally omit ln(2): after the local
reverse cumulative sum, they are gradients for the original natural-log gate.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from attn_gym._backends.triton.tune import TritonTuner, tuning_key
from attn_gym._backends.triton.utils import launch_addressed, offset_strides, ptr_offset
from attn_gym.linear._delta_rule.triton.chunk_scheduler import (
    RaggedChunkMetadata,
    load_ragged_chunk_count,
    load_ragged_chunk_work,
)
from attn_gym.linear._delta_rule.triton.group_sum import group_sum
from attn_gym.linear._delta_rule.validation import validate_chunk_grid_y
from attn_gym.utils import cdiv


@triton.jit
def _load_chunk_work(
    chunk,
    cu_seqlens,
    chunk_offsets,
    num_sequences,
    BT: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    if IS_VARLEN:
        if chunk >= load_ragged_chunk_count(chunk_offsets, num_sequences):
            return tl.cast(-1, chunk.dtype), tl.cast(0, chunk.dtype)
        _, _, token_start, valid_tokens = load_ragged_chunk_work(
            cu_seqlens,
            chunk_offsets,
            chunk,
            num_sequences,
            BT,
        )
        return token_start, valid_tokens
    else:
        return chunk * BT, BT


@triton.jit
def _load_last_gate(gate, valid_tokens, stride, BT: tl.constexpr):
    rows = tl.arange(0, BT)
    return tl.sum(
        tl.load(gate + ptr_offset((rows,), (stride,)), mask=rows == valid_tokens - 1, other=0.0),
        axis=0,
    )


@triton.jit(do_not_specialize=["T", "num_sequences"])
def chunk_gdn_bwd_dqkwg_kernel(
    q,
    k,
    q_stride_t,
    k_stride_t,
    v_new,
    d_w,
    cumulative_gate,
    h,
    d_output,
    dh,
    d_v_in,
    d_q,
    d_k,
    d_gate_direct,
    cu_seqlens,
    chunk_offsets,
    T,
    num_sequences,
    H: tl.constexpr,
    HK: tl.constexpr,
    GROUPS: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    SCALE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_INT64_OFFSETS: tl.constexpr,
):
    key_tile = tl.program_id(0)
    chunk = tl.program_id(1)
    head = tl.program_id(2)
    if USE_INT64_OFFSETS:
        chunk = chunk.to(tl.int64)
        key_tile = key_tile.to(tl.int64)
    q_strides = offset_strides((q_stride_t, K, 1), USE_INT64_OFFSETS)
    k_strides = offset_strides((k_stride_t, K, 1), USE_INT64_OFFSETS)
    value_strides = offset_strides((H * V, V), USE_INT64_OFFSETS)
    state_strides = offset_strides((H * K * V, K * V), USE_INT64_OFFSETS)
    scalar_strides = offset_strides((H, 1), USE_INT64_OFFSETS)
    dq_strides = offset_strides((H * K, K, 1), USE_INT64_OFFSETS)
    direct_strides = (T * scalar_strides[0],) + scalar_strides

    token_start, valid_tokens = _load_chunk_work(
        chunk,
        cu_seqlens,
        chunk_offsets,
        num_sequences,
        BT,
        IS_VARLEN,
    )
    if token_start < 0:
        return

    rows = tl.arange(0, BT)
    keys = key_tile * BK + tl.arange(0, BK)
    token = token_start + rows
    token_mask = rows < valid_tokens
    key_head = head // GROUPS

    q_offset = ptr_offset((token[:, None], key_head, keys[None, :]), q_strides)
    k_offset = ptr_offset((token[:, None], key_head, keys[None, :]), k_strides)
    v_offset = ptr_offset((token[:, None], head), value_strides)
    h_offset = ptr_offset((chunk, head), state_strides)

    b_dq = tl.zeros((BT, BK), tl.float32)
    b_dk = tl.zeros((BT, BK), tl.float32)
    b_dw = tl.zeros((BT, BK), tl.float32)
    b_ds = tl.zeros((BT, BT), tl.float32)
    b_dg_last = tl.zeros((1,), tl.float32)

    for value_start in range(0, V, BV):
        values = value_start + tl.arange(0, BV)
        value_mask = values < V
        value_offsets = v_offset + values[None, :]
        h_values = h_offset + ptr_offset((keys[None, :], values[:, None]), (V, 1))

        b_h = tl.load(
            h + h_values,
            mask=value_mask[:, None] & (keys[None, :] < K),
            other=0.0,
        )
        b_dh = tl.load(
            dh + h_values,
            mask=value_mask[:, None] & (keys[None, :] < K),
            other=0.0,
        )
        b_do = tl.load(
            d_output + value_offsets,
            mask=token_mask[:, None] & value_mask[None, :],
            other=0.0,
        )
        b_v_new = tl.load(
            v_new + value_offsets,
            mask=token_mask[:, None] & value_mask[None, :],
            other=0.0,
        )
        b_du = tl.load(
            d_v_in + value_offsets,
            mask=token_mask[:, None] & value_mask[None, :],
            other=0.0,
        )

        # Accumulate the state term of dGate in FP32 rather than the source dtype.
        b_dg_last += tl.sum(b_h.to(tl.float32) * b_dh.to(tl.float32))
        b_ds += tl.dot(b_do, tl.trans(b_v_new))
        b_dq += tl.dot(b_do, b_h)
        b_dk += tl.dot(b_v_new.to(b_dh.dtype), b_dh)
        b_dw -= tl.dot(b_du, b_h)

    gate_offsets = ptr_offset((token, head), scalar_strides)
    b_gate = tl.load(cumulative_gate + gate_offsets, mask=token_mask, other=0.0).to(tl.float32)
    b_gate_last = _load_last_gate(
        cumulative_gate + ptr_offset((token_start, head), scalar_strides),
        valid_tokens,
        scalar_strides[0],
        BT,
    ).to(tl.float32)
    key_mask = keys < K
    tile_mask = token_mask[:, None] & key_mask[None, :]
    b_q = tl.load(q + q_offset, mask=tile_mask, other=0.0)
    b_k = tl.load(k + k_offset, mask=tile_mask, other=0.0)

    b_dq *= tl.exp2(b_gate)[:, None] * SCALE
    b_dk *= tl.where(token_mask, tl.exp2(b_gate_last - b_gate), 0.0)[:, None]
    b_dg_last *= tl.exp2(b_gate_last)
    b_dg_last += tl.sum(b_dk * b_k)

    causal = rows[:, None] >= rows[None, :]
    active = token_mask[:, None] & token_mask[None, :]
    gate_delta = tl.where(active, b_gate[:, None] - b_gate[None, :], 0.0)
    b_ds = tl.where(causal & active, b_ds * tl.exp2(gate_delta), 0.0) * SCALE
    b_dq += tl.dot(b_ds.to(b_k.dtype), b_k)
    b_dk += tl.dot(tl.trans(b_ds).to(b_q.dtype), b_q)

    b_dg = tl.sum(b_dq * b_q, axis=1) - tl.sum(b_dk * b_k, axis=1)
    b_dg += tl.where(rows == valid_tokens - 1, b_dg_last, 0.0)

    d_q_offset = ptr_offset((token[:, None], head, keys[None, :]), dq_strides)
    d_gate_offset = ptr_offset((key_tile, token, head), direct_strides)
    tl.store(d_q + d_q_offset, b_dq, mask=tile_mask)
    tl.store(d_k + d_q_offset, b_dk, mask=tile_mask)
    tl.store(d_w + d_q_offset, b_dw, mask=tile_mask)
    tl.store(d_gate_direct + d_gate_offset, b_dg, mask=token_mask)


@triton.jit(do_not_specialize=["num_sequences"])
def chunk_gdn_bwd_wy_kernel(
    k,
    v,
    k_stride_t,
    v_stride_t,
    d_w,
    cumulative_gate,
    beta,
    inverse,
    d_v_in,
    d_k,
    d_v,
    d_gate,
    d_beta,
    cu_seqlens,
    chunk_offsets,
    num_sequences,
    H: tl.constexpr,
    HK: tl.constexpr,
    GROUPS: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_INT64_OFFSETS: tl.constexpr,
):
    chunk = tl.program_id(0)
    head = tl.program_id(1)
    if USE_INT64_OFFSETS:
        chunk = chunk.to(tl.int64)
    scalar_strides = offset_strides((H, 1), USE_INT64_OFFSETS)
    inverse_strides = offset_strides((H * BT, BT, 1), USE_INT64_OFFSETS)
    k_strides = offset_strides((k_stride_t, K, 1), USE_INT64_OFFSETS)
    dk_strides = offset_strides((H * K, K, 1), USE_INT64_OFFSETS)
    v_strides = offset_strides((v_stride_t, V, 1), USE_INT64_OFFSETS)
    dv_strides = offset_strides((H * V, V, 1), USE_INT64_OFFSETS)

    token_start, valid_tokens = _load_chunk_work(
        chunk,
        cu_seqlens,
        chunk_offsets,
        num_sequences,
        BT,
        IS_VARLEN,
    )
    if token_start < 0:
        return

    rows = tl.arange(0, BT)
    columns = tl.arange(0, BT)
    token = token_start + rows
    token_mask = rows < valid_tokens
    matrix_mask = token_mask[:, None] & token_mask[None, :]
    key_head = head // GROUPS

    scalar_offsets = ptr_offset((token, head), scalar_strides)
    b_gate = tl.load(cumulative_gate + scalar_offsets, mask=token_mask, other=0.0).to(tl.float32)
    b_beta = tl.load(beta + scalar_offsets, mask=token_mask, other=0.0).to(tl.float32)
    b_inverse = tl.load(
        inverse + ptr_offset((token[None, :], head, rows[:, None]), inverse_strides),
        mask=matrix_mask,
        other=0.0,
    )

    b_dinverse = tl.zeros((BT, BT), tl.float32)
    b_dbeta = tl.zeros((BT,), tl.float32)
    b_dgate = tl.zeros((BT,), tl.float32)
    b_gate_exp = tl.exp2(b_gate)

    for key_start in range(0, K, BK):
        keys = key_start + tl.arange(0, BK)
        key_mask = keys < K
        k_offsets = ptr_offset((token[:, None], key_head, keys[None, :]), k_strides)
        w_offsets = ptr_offset((token[:, None], head, keys[None, :]), dk_strides)
        b_k = tl.load(k + k_offsets, mask=token_mask[:, None] & key_mask[None, :], other=0.0)
        b_dw = tl.load(
            d_w + w_offsets,
            mask=token_mask[:, None] & key_mask[None, :],
            other=0.0,
        )
        b_kbg = b_k * (b_beta * b_gate_exp)[:, None]
        b_dinverse += tl.dot(b_dw, tl.trans(b_kbg).to(b_dw.dtype))

        b_dkbg = tl.dot(b_inverse, b_dw)
        b_dk = b_dkbg * (b_beta * b_gate_exp)[:, None]
        b_dbeta += tl.sum(b_dkbg * b_k * b_gate_exp[:, None], axis=1)
        b_dgate += tl.sum(b_dkbg * b_kbg, axis=1)
        tl.store(d_k + w_offsets, b_dk, mask=token_mask[:, None] & key_mask[None, :])

    for value_start in range(0, V, BV):
        values = value_start + tl.arange(0, BV)
        value_mask = values < V
        v_offsets = ptr_offset((token[:, None], head, values[None, :]), v_strides)
        gradient_offsets = ptr_offset((token[:, None], head, values[None, :]), dv_strides)
        b_v = tl.load(v + v_offsets, mask=token_mask[:, None] & value_mask[None, :], other=0.0)
        b_du = tl.load(
            d_v_in + gradient_offsets,
            mask=token_mask[:, None] & value_mask[None, :],
            other=0.0,
        )
        b_vb = b_v * b_beta[:, None]
        b_dinverse += tl.dot(b_du, tl.trans(b_vb).to(b_du.dtype))

        b_dvb = tl.dot(b_inverse, b_du)
        b_dbeta += tl.sum(b_dvb * b_v, axis=1)
        tl.store(
            d_v + gradient_offsets,
            b_dvb * b_beta[:, None],
            mask=token_mask[:, None] & value_mask[None, :],
        )

    strict_lower = (rows[:, None] > columns[None, :]) & matrix_mask
    b_dinverse = tl.where(strict_lower, b_dinverse, 0.0)
    b_dinverse = tl.dot(b_dinverse.to(b_inverse.dtype), b_inverse)
    b_dinverse = tl.dot(b_inverse, b_dinverse.to(b_inverse.dtype))
    inverse_gate_delta = tl.where(
        strict_lower,
        b_gate[:, None] - b_gate[None, :],
        0.0,
    )
    b_dinverse = tl.where(
        strict_lower,
        -b_dinverse * tl.exp2(inverse_gate_delta),
        0.0,
    ).to(b_inverse.dtype)

    for key_start in range(0, K, BK):
        keys = key_start + tl.arange(0, BK)
        key_mask = keys < K
        k_offsets = ptr_offset((token[:, None], key_head, keys[None, :]), k_strides)
        dk_offsets = ptr_offset((token[:, None], head, keys[None, :]), dk_strides)
        b_k = tl.load(k + k_offsets, mask=token_mask[:, None] & key_mask[None, :], other=0.0)
        b_kb = b_k * b_beta[:, None]
        b_dkb = tl.dot(b_dinverse, b_k)
        b_dbeta += tl.sum(b_dkb * b_k, axis=1)
        b_dk = b_dkb * b_beta[:, None]
        b_dk += tl.trans(tl.dot(tl.trans(b_kb).to(b_dinverse.dtype), b_dinverse))
        b_dk += tl.load(d_k + dk_offsets, mask=token_mask[:, None] & key_mask[None, :], other=0.0)
        tl.store(d_k + dk_offsets, b_dk, mask=token_mask[:, None] & key_mask[None, :])

        b_kkt = tl.dot(b_k, tl.trans(b_k)) * b_beta[:, None]
        b_adin = b_dinverse.to(tl.float32) * b_kkt
        b_dgate += tl.sum(b_adin, axis=1) - tl.sum(b_adin, axis=0)

    tl.store(d_beta + scalar_offsets, b_dbeta, mask=token_mask)
    tl.store(d_gate + scalar_offsets, b_dgate, mask=token_mask)


@triton.jit(do_not_specialize=["T", "num_sequences"])
def chunk_gdn_bwd_gate_cumsum_kernel(
    d_gate_direct,
    d_gate_wy,
    d_gate,
    cu_seqlens,
    chunk_offsets,
    T,
    num_sequences,
    H: tl.constexpr,
    KEY_TILES: tl.constexpr,
    BT: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_INT64_OFFSETS: tl.constexpr,
):
    chunk = tl.program_id(0)
    head = tl.program_id(1)
    if USE_INT64_OFFSETS:
        chunk = chunk.to(tl.int64)
    scalar_strides = offset_strides((H, 1), USE_INT64_OFFSETS)

    token_start, valid_tokens = _load_chunk_work(
        chunk,
        cu_seqlens,
        chunk_offsets,
        num_sequences,
        BT,
        IS_VARLEN,
    )
    if token_start < 0:
        return

    rows = tl.arange(0, BT)
    token = token_start + rows
    token_mask = rows < valid_tokens
    scalar_offsets = ptr_offset((token, head), scalar_strides)
    direct_stride = T * scalar_strides[0]
    b_dgate = tl.zeros((BT,), dtype=tl.float32)
    for key_tile in range(KEY_TILES):
        b_dgate += tl.load(
            d_gate_direct + key_tile * direct_stride + scalar_offsets,
            mask=token_mask,
            other=0.0,
        )
    b_dgate += tl.load(d_gate_wy + scalar_offsets, mask=token_mask, other=0.0)
    b_dgate = tl.where(token_mask, b_dgate, 0.0)
    b_dgate = tl.cumsum(b_dgate, axis=0, reverse=True)
    tl.store(d_gate + scalar_offsets, b_dgate, mask=token_mask)


_dqkwg = TritonTuner(
    chunk_gdn_bwd_dqkwg_kernel,
    [
        triton.Config({"BV": 64}, num_warps=4, num_stages=2),
        triton.Config({"BV": 64}, num_warps=8, num_stages=2),
    ],
    key=tuning_key("q", "H", "HK", "K", "V", "IS_VARLEN"),
    prune=lambda configs, a: [config for config in configs if config.kwargs["BV"] <= a["V"]],
)

_wy = TritonTuner(
    chunk_gdn_bwd_wy_kernel,
    [
        triton.Config({"BK": 64, "BV": 64}, num_warps=4, num_stages=2),
        triton.Config({"BK": 32, "BV": 32}, num_warps=2, num_stages=2),
        triton.Config({"BK": 64, "BV": 64}, num_warps=8, num_stages=2),
    ],
    key=tuning_key("k", "H", "HK", "K", "V", "IS_VARLEN"),
    prune=lambda configs, a: [
        config for config in configs if config.kwargs["BK"] <= a["K"] and config.kwargs["BV"] <= a["V"]
    ],
)


def chunk_gdn_bwd_wy(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    v_new: torch.Tensor,
    w: torch.Tensor,
    cumulative_gate: torch.Tensor,
    beta: torch.Tensor,
    inverse: torch.Tensor,
    h: torch.Tensor,
    d_output: torch.Tensor,
    dh: torch.Tensor,
    dv: torch.Tensor,
    metadata: RaggedChunkMetadata | None,
    scale: float,
    *,
    autotune: bool,
    batch_invariant: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiate scalar-GDN's chunk output and WY representation.

    ``w`` supplies the forward WY layout; its values are not reread because
    this routine produces the internal ``dW`` staging tensor. ``dv`` is the
    cotangent of WY's ``U`` representation (including the recurrence/output
    contributions assembled by the caller). The returned value gradient is
    with respect to the original ``v``. Packed token gradients other than ``d_gate`` are
    unspecified outside the active prefix.
    """
    bt = 64
    block_key = 64

    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("q, k, and v must have shape [B, T, H, D]")
    key_dim = q.shape[-1]
    value_dim = v.shape[-1]
    batch, tokens, key_heads, qk_dim = q.shape
    value_heads = v.shape[2]
    if (
        batch != 1
        or k.shape != (batch, tokens, key_heads, key_dim)
        or qk_dim != key_dim
        or v.shape != (batch, tokens, value_heads, value_dim)
        or v_new.shape != v.shape
        or d_output.shape != v.shape
        or dv.shape != v.shape
        or w.shape != (batch, tokens, value_heads, key_dim)
        or cumulative_gate.shape != (batch, tokens, value_heads)
        or beta.shape != (batch, tokens, value_heads)
        or inverse.shape != (batch, tokens, value_heads, bt)
        or (key_dim, value_dim) not in ((64, 64), (128, 128))
    ):
        raise ValueError("scalar GDN requires B=1, BT=64, and K=V in {64, 128}")
    if value_heads % key_heads:
        raise ValueError("the number of value heads must be divisible by the number of q/k heads")
    if not all(
        tensor.is_contiguous()
        for tensor in (
            v_new,
            w,
            cumulative_gate,
            beta,
            inverse,
            h,
            d_output,
            dh,
            dv,
        )
    ):
        raise ValueError("chunk_gdn_bwd_wy requires contiguous intermediate tensors")

    if metadata is None:
        if tokens % bt:
            raise ValueError("dense scalar GDN requires a sequence length divisible by 64")
        chunk_slots = tokens // bt
        cu_seqlens = chunk_offsets = None
    else:
        metadata.validate_chunk_size(bt)
        chunk_slots = metadata.capacity
        cu_seqlens = metadata.cu_seqlens
        chunk_offsets = metadata.chunk_offsets

    validate_chunk_grid_y(chunk_slots, "chunk_gdn")
    state_shape = (batch, chunk_slots, value_heads, key_dim, value_dim)
    compact_state_shape = state_shape[1:]
    if h.shape not in (state_shape, compact_state_shape) or dh.shape not in (
        state_shape,
        compact_state_shape,
    ):
        raise ValueError("h and dh must have layout [chunk, H, K, V] (optionally prefixed by B=1)")

    groups = value_heads // key_heads
    key_tiles = cdiv(key_dim, block_key)
    device = q.device
    d_q_expanded = torch.empty((batch, tokens, value_heads, key_dim), dtype=torch.float32, device=device)
    d_k_direct = torch.empty_like(d_q_expanded)
    d_k_wy = torch.empty_like(d_q_expanded)
    d_w = torch.empty(w.shape, dtype=w.dtype, device=device)
    d_value = torch.empty(v.shape, dtype=v.dtype, device=device)
    d_gate_direct = torch.empty((key_tiles, batch, tokens, value_heads), dtype=cumulative_gate.dtype, device=device)
    d_gate_wy = torch.empty(cumulative_gate.shape, dtype=cumulative_gate.dtype, device=device)
    # Gate parameter reductions include the physical suffix, which the reverse scan never writes.
    allocate_gate = torch.empty if metadata is None else torch.zeros
    d_gate = allocate_gate(cumulative_gate.shape, dtype=cumulative_gate.dtype, device=device)
    d_beta = torch.empty(beta.shape, dtype=beta.dtype, device=device)

    compact_value_strides = (
        tokens * value_heads * value_dim,
        value_heads * value_dim,
        value_dim,
        1,
    )
    assert dv.stride() == d_value.stride() == compact_value_strides, (
        "dV buffers must match the compact [B,T,H,V] kernel ABI"
    )

    if chunk_slots:
        direct_grid = (key_tiles, chunk_slots, value_heads)
        launch_addressed(
            _dqkwg[direct_grid],
            q,
            k,
            q.stride(1),
            k.stride(1),
            v_new,
            d_w,
            cumulative_gate,
            h,
            d_output,
            dh,
            dv,
            d_q_expanded,
            d_k_direct,
            d_gate_direct,
            cu_seqlens,
            chunk_offsets,
            tokens,
            0 if metadata is None else metadata.cu_seqlens.shape[0] - 1,
            H=value_heads,
            HK=key_heads,
            GROUPS=groups,
            K=key_dim,
            V=value_dim,
            BT=bt,
            BK=block_key,
            SCALE=scale,
            IS_VARLEN=metadata is not None,
            autotune=autotune,
        )
        launch_addressed(
            _wy[(chunk_slots, value_heads)],
            k,
            v,
            k.stride(1),
            v.stride(1),
            d_w,
            cumulative_gate,
            beta,
            inverse,
            dv,
            d_k_wy,
            d_value,
            d_gate_wy,
            d_beta,
            cu_seqlens,
            chunk_offsets,
            0 if metadata is None else metadata.cu_seqlens.shape[0] - 1,
            H=value_heads,
            HK=key_heads,
            GROUPS=groups,
            K=key_dim,
            V=value_dim,
            BT=bt,
            IS_VARLEN=metadata is not None,
            autotune=autotune,
        )
        launch_addressed(
            chunk_gdn_bwd_gate_cumsum_kernel[(chunk_slots, value_heads)],
            d_gate_direct,
            d_gate_wy,
            d_gate,
            cu_seqlens,
            chunk_offsets,
            tokens,
            0 if metadata is None else metadata.cu_seqlens.shape[0] - 1,
            H=value_heads,
            KEY_TILES=key_tiles,
            BT=bt,
            IS_VARLEN=metadata is not None,
            num_warps=2,
            num_stages=2,
        )

    d_k_expanded = d_k_direct + d_k_wy
    if groups == 1:
        return d_q_expanded.to(q.dtype), d_k_expanded.to(k.dtype), d_value, d_gate, d_beta
    if batch_invariant:
        # ATen's reduction tree over value heads can change with the number of token rows.
        dq = group_sum(d_q_expanded, groups, out_dtype=q.dtype)
        dk = group_sum(d_k_expanded, groups, out_dtype=k.dtype)
    else:
        dq = d_q_expanded.view(batch, tokens, key_heads, groups, key_dim).sum(dim=3).to(q.dtype)
        dk = d_k_expanded.view(batch, tokens, key_heads, groups, key_dim).sum(dim=3).to(k.dtype)
    return dq, dk, d_value, d_gate, d_beta


__all__ = ["chunk_gdn_bwd_wy"]
