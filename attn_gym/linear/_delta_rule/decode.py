# Copyright (c) 2025 Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Fused one-token paged decode shared by scalar- and vector-gated delta rules.

One kernel advances each sequence by a single token: it slices q/k/v out of the packed
post-convolution QKV buffer, applies the gate transform to the raw projections, L2-normalizes
q and k, runs one delta-rule step against the selected cache slot, and writes the slot back —
so serving callers launch no separate elementwise kernels. The recurrence matches the shared
scan in :mod:`attn_gym.linear._delta_rule.recurrent`, with the cache storing the transpose
``[V, K]`` of the scan's logical ``[K, V]`` state:

    state  = exp(gate) * state       # GateKind.SCALAR: one decay per value head
                                     # GateKind.VECTOR: one decay per key channel
    delta  = sigmoid(raw_beta) * (v - k @ state)
    state += outer(k, delta)
    out    = scale * l2norm(q) @ state

Ordinary and speculative decode both choose their launch configuration from the batch shape.
``batch_invariant`` fixes the reduction order over K for normalization, update and readout,
and disables implicit FMA fusion (using an explicit FMA only for the rank-1 state
update) so those configuration changes cannot change the rounding.

Gate transforms (`USE_LOWER_BOUND` selects the first):

    bounded:  lower_bound * sigmoid(exp(A_log) * (raw_gate + dt_bias))
    softplus: -exp(A_log) * softplus(raw_gate + dt_bias)

Callers may pass fewer q/k heads than value heads (multi-value attention): each block of
``H // HK`` consecutive value heads shares one q/k head inside the packed buffer, while the
gate stays per value head.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
import triton
import triton.language as tl

from attn_gym._backends.arch import get_device_properties
from attn_gym._backends.triton.utils import fixed_tree_sum, launch_addressed, offset_strides, ptr_offset
from attn_gym.linear._delta_rule.recurrent import GateKind
from attn_gym.linear._delta_rule.triton.paged_state import resolve_paged_state

# The in-kernel transform shares its definition with the standalone ``gate_transform`` op.
from attn_gym.linear.types import GateTransform


class DecodeLaunch(NamedTuple):
    """One-token decode launch: value tile rows, warps, Q read after the state store, register cap, and
    value tiles per program."""

    block_v: int
    num_warps: int
    late_query: bool = False
    maxnreg: int | None = None
    value_tiles: int = 1


def _decode_launch_config(
    batch: int,
    heads: int,
    key_dim: int,
    value_dim: int,
    qkv_dtype: torch.dtype,
    state_dtype: torch.dtype,
    capability: tuple[int, int],
    gate_kind: GateKind,
    *,
    supports_maxnreg: bool,
) -> DecodeLaunch:
    """Select the launch for one-token decode."""
    if value_dim <= 32:
        return DecodeLaunch(min(triton.next_power_of_2(value_dim), 8), 4)

    measured_shape = qkv_dtype is torch.bfloat16 and key_dim == value_dim == 128
    tuned_major = capability[0] if measured_shape else None
    sequence_heads = batch * heads
    if tuned_major == 10:
        bf16_gdn = gate_kind is GateKind.SCALAR and state_dtype is torch.bfloat16
        if bf16_gdn and capability == (10, 0) and sequence_heads > 128:
            # Four pipelined 8-row tiles per program keep enough state loads in flight to reach
            # HBM bandwidth on B200/GB200.
            return DecodeLaunch(16, 2) if sequence_heads < 512 else DecodeLaunch(8, 1, value_tiles=4)
        bf16_kda = gate_kind is GateKind.VECTOR and state_dtype is torch.bfloat16
        if bf16_kda and capability in ((10, 3), (10, 7)):
            # Measured crossovers: value_tiles=4 wins from 4096 on GB300 (10, 3) and 512 on VR200 (10, 7).
            tile_floor = 4096 if capability == (10, 3) else 512
            if sequence_heads >= tile_floor:
                return DecodeLaunch(8, 1, value_tiles=4)
            if sequence_heads >= 64 and supports_maxnreg:
                # Register cap raises occupancy from 64 sequence-heads on both GB300 and VR200.
                return DecodeLaunch(16, 1, maxnreg=128)
        # Other SM10x decode: BV8 wins up to 1024 sequence-heads and for these smaller GDN head counts.
        if sequence_heads <= 1024 or (gate_kind is GateKind.SCALAR and heads in (2, 4, 8, 16) and batch <= 256):
            if sequence_heads <= 32:
                return DecodeLaunch(8, 4)
            if sequence_heads <= 128:
                return DecodeLaunch(8, 2)
            return DecodeLaunch(8, 1)
        if state_dtype is torch.bfloat16 and capability in ((10, 0), (10, 3)):
            if gate_kind is GateKind.SCALAR:
                # Only GB300 GDN reaches this tile; delaying Q on it was measured there.
                return DecodeLaunch(16, 1, late_query=True)
            # B200 benefits even when the uncapped KDA binary already uses 128 registers.
            if supports_maxnreg:
                return DecodeLaunch(16, 1, maxnreg=128)
        return DecodeLaunch(16, 1)

    if tuned_major == 9 and gate_kind is GateKind.SCALAR:
        # The H100 scalar-gate crossover is between 96 and 104 sequence-heads.
        block_v = 8 if sequence_heads < 104 else 16
        num_warps = 2 if sequence_heads <= 8 else 1
    elif tuned_major == 9 and gate_kind is GateKind.VECTOR:
        # Vector gates move the H100 crossover between 224 and 232 sequence-heads.
        block_v = 8 if sequence_heads < 232 else 16
        num_warps = 1
    else:
        block_v = 16
        num_warps = 2 if sequence_heads <= 8 else 1
    return DecodeLaunch(min(triton.next_power_of_2(value_dim), block_v), num_warps)


def _spec_decode_launch_config(
    sequences: int,
    heads: int,
    key_dim: int,
    value_dim: int,
    speculative_width: int,
    qkv_dtype: torch.dtype,
    capability: tuple[int, int],
) -> tuple[int, int]:
    """Select (value tile, warps) for speculative decode."""
    if value_dim <= 32:
        return min(triton.next_power_of_2(value_dim), 8), 4
    measured_shape = qkv_dtype is torch.bfloat16 and key_dim == value_dim == 128
    sequence_heads = sequences * heads
    if not measured_shape or capability != (10, 0):
        return min(triton.next_power_of_2(value_dim), 16), 2 if sequence_heads <= 8 else 1
    # B200, L2-cold state, FP32 pool: BV8 once the grid is full, BV4 below that, BV2 for a
    # handful of multi-token sequence-heads. Crossovers follow sequence_heads and
    # sequence_heads * speculative_width identically across measured H/HK (32/16, 16/8, 8/4).
    # BF16 pools keep this table: on H/HK = 32/16 it beats the BV16 fallback (geomean 1.055x).
    if sequence_heads <= 16 and speculative_width >= 2:
        block_v = 2
    elif sequence_heads * speculative_width < 1024:
        block_v = 4
    else:
        block_v = 8
    return block_v, 1


@triton.jit
def _sum_k(x, BATCH_INVARIANT: tl.constexpr):
    if BATCH_INVARIANT:
        return fixed_tree_sum(x)
    return tl.sum(x, axis=-1)


@triton.jit
def _inv_l2_norm(x, BATCH_INVARIANT: tl.constexpr):
    return tl.rsqrt(_sum_k(x * x, BATCH_INVARIANT) + 1e-6)


@triton.jit
def _log_decay(b_gate_input, b_a, lower_bound, USE_LOWER_BOUND: tl.constexpr):
    """Transformed gate (log decay) from ``raw_gate + dt_bias`` and ``exp(A_log)``."""
    if USE_LOWER_BOUND:
        return lower_bound * tl.sigmoid(b_a * b_gate_input)
    b_softplus = tl.where(
        b_gate_input > 20.0,
        b_gate_input,
        tl.where(
            b_gate_input < -10.0,
            tl.exp(b_gate_input),
            tl.log(1.0 + tl.exp(b_gate_input)),
        ),
    )
    return -b_a * b_softplus


@triton.jit
def _delta_rule_update(b_state, b_k, b_v, raw_beta, token, beta_token_stride, i_h, BATCH_INVARIANT: tl.constexpr):
    """Apply a ``sigmoid(raw_beta[token, i_h])``-gated delta-rule write to a decayed tile."""
    b_delta = b_v - _sum_k(b_state * b_k[None, :], BATCH_INVARIANT)
    b_delta *= tl.sigmoid(tl.load(raw_beta + token * beta_token_stride + i_h).to(tl.float32))
    if BATCH_INVARIANT:
        # Explicit FMA keeps the rank-1 update fused under enable_fp_fusion=False (and Triton 3.10+)
        # without reintroducing layout-dependent implicit fusion or spilling wide-K state tiles.
        return tl.fma(
            tl.broadcast_to(b_delta[:, None], b_state.shape),
            tl.broadcast_to(b_k[None, :], b_state.shape),
            b_state,
        )
    return b_state + b_delta[:, None] * b_k[None, :]


@triton.jit
def _load_query_key(p_qkv, i_hk, o_k, m_k, HK: tl.constexpr, K: tl.constexpr, LATE_QUERY: tl.constexpr):
    """Load this head's raw q (unless delayed by LATE_QUERY) and k in FP32."""
    b_q = tl.zeros(o_k.shape, dtype=tl.float32)
    if not LATE_QUERY:
        b_q = tl.load(p_qkv + ptr_offset((i_hk, o_k), (K, 1)), mask=m_k, other=0.0).to(tl.float32)
    b_k = tl.load(p_qkv + HK * K + ptr_offset((i_hk, o_k), (K, 1)), mask=m_k, other=0.0).to(tl.float32)
    return b_q, b_k


@triton.jit
def _normalize_and_decay(
    b_q,
    b_k,
    raw_gate,
    A_log,
    dt_bias,
    lower_bound,
    scale,
    i_n,
    i_h,
    o_k,
    m_k,
    gate_token_stride,
    K: tl.constexpr,
    USE_LOWER_BOUND: tl.constexpr,
    SCALAR_GATE: tl.constexpr,
    LATE_QUERY: tl.constexpr,
    BATCH_INVARIANT: tl.constexpr,
):
    """L2-normalize q (scaled) and k, and return the state decay for this token and value head."""
    if not LATE_QUERY:
        b_q *= _inv_l2_norm(b_q, BATCH_INVARIANT) * scale
    b_k *= _inv_l2_norm(b_k, BATCH_INVARIANT)
    if SCALAR_GATE:
        b_gate_input = tl.load(raw_gate + i_n * gate_token_stride + i_h).to(tl.float32)
        b_gate_input += tl.load(dt_bias + i_h).to(tl.float32)
    else:
        # The gate decays each value head's own state; only q/k are shared across a group.
        p_gate = raw_gate + i_n * gate_token_stride + ptr_offset((i_h, o_k), (K, 1))
        b_gate_input = tl.load(p_gate, mask=m_k, other=0.0).to(tl.float32)
        b_gate_input += tl.load(dt_bias + ptr_offset((i_h, o_k), (K, 1)), mask=m_k, other=0.0).to(tl.float32)
    b_a = tl.exp(tl.load(A_log + i_h).to(tl.float32))
    b_decay = tl.exp(_log_decay(b_gate_input, b_a, lower_bound, USE_LOWER_BOUND))
    if not SCALAR_GATE:
        b_decay = b_decay[None, :]
    return b_q, b_k, b_decay


# Use a flat 1D grid of B * H * ceil(V / (V_TILES * BV)) programs. Each program owns one
# (batch row, value head) and V_TILES consecutive BV-row tiles, processes all K channels for
# each tile, and gets contiguous K-dimension accesses from the [V, K] state layout. Looping over
# several tiles shares the q/k/gate preprocessing and lets the compiler prefetch the next tile.
@triton.jit
def _recurrent_delta_rule_decode_kernel(
    packed_qkv,
    raw_gate,
    raw_beta,
    A_log,
    dt_bias,
    output,
    state_cache,
    state_indices,
    has_initial_state,
    lower_bound,
    scale,
    state_batch_stride: tl.constexpr,
    qkv_token_stride: tl.constexpr,
    gate_token_stride: tl.constexpr,
    beta_token_stride: tl.constexpr,
    H: tl.constexpr,
    HK: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_LOWER_BOUND: tl.constexpr,
    SCALAR_GATE: tl.constexpr,
    USE_HAS_INITIAL_STATE: tl.constexpr,
    LATE_QUERY: tl.constexpr,
    BATCH_INVARIANT: tl.constexpr,
    V_TILES: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    NV = tl.cdiv(V, V_TILES * BV)
    i_c = pid % NV
    i_nh = pid // NV
    i_n, i_h = i_nh // H, i_nh % H
    i_hk = i_h // (H // HK)

    o_k = tl.arange(0, BK)
    o_v = i_c * V_TILES * BV + tl.arange(0, BV)
    m_k = o_k < K

    state_slot, state_active, load_initial = resolve_paged_state(
        i_n,
        state_indices,
        has_initial_state,
        True,
        USE_HAS_INITIAL_STATE,
    )
    row = i_n * H + i_h
    if not state_active:
        for i_v in tl.static_range(V_TILES):
            tl.store(output + ptr_offset((row, o_v + i_v * BV), (V, 1)), 0.0, mask=o_v + i_v * BV < V)
        return

    p_qkv = packed_qkv + i_n * qkv_token_stride
    decay_args = (raw_gate, A_log, dt_bias, lower_bound, scale, i_n, i_h, o_k, m_k, gate_token_stride)
    if V_TILES > 1:
        b_q, b_k = _load_query_key(p_qkv, i_hk, o_k, m_k, HK, K, LATE_QUERY)
        b_q, b_k, b_decay = _normalize_and_decay(
            b_q, b_k, *decay_args, K, USE_LOWER_BOUND, SCALAR_GATE, LATE_QUERY, BATCH_INVARIANT
        )
    # Later tiles' state loads are pipelined behind the current tile's update. A single tile keeps
    # its q/k work between the state and value loads.
    for i_v in tl.range(0, V_TILES, num_stages=3):
        o_v_tile = o_v + i_v * BV
        m_v = o_v_tile < V
        m_vk = m_v[:, None] & m_k[None, :]
        p_state = ptr_offset(
            (state_slot, i_h, o_v_tile[:, None], o_k[None, :]),
            (state_batch_stride, V * K, K, 1),
        )
        b_state = tl.load(state_cache + p_state, mask=m_vk & load_initial, other=0.0).to(tl.float32)
        if V_TILES == 1:
            b_q, b_k = _load_query_key(p_qkv, i_hk, o_k, m_k, HK, K, LATE_QUERY)
        b_v = tl.load(p_qkv + 2 * HK * K + ptr_offset((i_h, o_v_tile), (V, 1)), mask=m_v, other=0.0).to(tl.float32)
        if V_TILES == 1:
            b_q, b_k, b_decay = _normalize_and_decay(
                b_q, b_k, *decay_args, K, USE_LOWER_BOUND, SCALAR_GATE, LATE_QUERY, BATCH_INVARIANT
            )
        b_state *= b_decay
        b_state = _delta_rule_update(b_state, b_k, b_v, raw_beta, i_n, beta_token_stride, i_h, BATCH_INVARIANT)
        if LATE_QUERY:
            # Store before loading Q so state loads can issue earlier. The readout still uses FP32.
            tl.store(state_cache + p_state, b_state, mask=m_vk)
            b_q = tl.load(p_qkv + ptr_offset((i_hk, o_k), (K, 1)), mask=m_k, other=0.0).to(tl.float32)
            b_q *= _inv_l2_norm(b_q, BATCH_INVARIANT) * scale
        b_o = _sum_k(b_state * b_q[None, :], BATCH_INVARIANT)
        tl.store(output + ptr_offset((row, o_v_tile), (V, 1)), b_o.to(output.dtype.element_ty), mask=m_v)
        if not LATE_QUERY:
            tl.store(state_cache + p_state, b_state, mask=m_vk)


@triton.jit
def _zero_padding_rows(
    output,
    cu_seqlens,
    i_n,
    i_h,
    o_v,
    m_v,
    num_tokens,
    num_sequences,
    H: tl.constexpr,
    V: tl.constexpr,
    USE_INT64_OFFSETS: tl.constexpr,
):
    """Zero output rows outside ``[cu_seqlens[0], cu_seqlens[-1])``, strided over sequences.

    Called after the sequence's own work so the boundary loads stay off its critical path.
    """
    first = tl.load(cu_seqlens)
    last = tl.load(cu_seqlens + num_sequences)
    if USE_INT64_OFFSETS:
        first = first.to(tl.int64)
        last = last.to(tl.int64)
    for token in range(i_n, first, num_sequences):
        tl.store(output + ptr_offset((token * H + i_h, o_v), (V, 1)), 0.0, mask=m_v)
    for token in range(last + i_n, num_tokens, num_sequences):
        tl.store(output + ptr_offset((token * H + i_h, o_v), (V, 1)), 0.0, mask=m_v)


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "num_sequences",
        "table_width",
        "checkpoint_slots_stride_n",
        "checkpoint_slots_stride_t",
    ]
)
def _recurrent_delta_rule_spec_decode_kernel(
    packed_qkv,
    raw_gate,
    raw_beta,
    A_log,
    dt_bias,
    output,
    state_cache,
    state_indices,
    cu_seqlens,
    checkpoint_slots,
    scale,
    num_tokens,
    num_sequences,
    table_width,
    checkpoint_slots_stride_n,
    checkpoint_slots_stride_t,
    state_batch_stride: tl.constexpr,
    qkv_token_stride: tl.constexpr,
    gate_token_stride: tl.constexpr,
    beta_token_stride: tl.constexpr,
    H: tl.constexpr,
    HK: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    BATCH_INVARIANT: tl.constexpr,
    USE_INT64_OFFSETS: tl.constexpr,
):
    """Advance ragged speculative sequences and checkpoint every candidate prefix.

    Each program also zeroes its share of the padding rows (``_zero_padding_rows``), so padded
    tokens need no separate fill launch.
    """
    pid = tl.program_id(0)
    if USE_INT64_OFFSETS:
        pid = pid.to(tl.int64)
    NV = tl.cdiv(V, BV)
    i_v = pid % NV
    i_nh = pid // NV
    i_n, i_h = i_nh // H, i_nh % H
    i_hk = i_h // (H // HK)
    table_strides = offset_strides((checkpoint_slots_stride_n, checkpoint_slots_stride_t), USE_INT64_OFFSETS)
    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    m_k = o_k < K
    m_v = o_v < V
    m_vk = m_v[:, None] & m_k[None, :]

    bos = tl.load(cu_seqlens + i_n)
    eos = tl.minimum(tl.load(cu_seqlens + i_n + 1), num_tokens)
    if USE_INT64_OFFSETS:
        bos = bos.to(tl.int64)
        eos = eos.to(tl.int64)

    state_slot = tl.load(state_indices + i_n)
    if USE_INT64_OFFSETS:
        state_slot = state_slot.to(tl.int64)
    if state_slot <= 0:
        for token in range(bos, eos):
            tl.store(output + ptr_offset((token * H + i_h, o_v), (V, 1)), 0.0, mask=m_v)
    elif bos < eos:
        p_state = ptr_offset(
            (state_slot, i_h, o_v[:, None], o_k[None, :]),
            (state_batch_stride, V * K, K, 1),
        )
        b_state = tl.load(state_cache + p_state, mask=m_vk, other=0.0).to(tl.float32)
        b_a = tl.exp(tl.load(A_log + i_h).to(tl.float32))
        b_dt_bias = tl.load(dt_bias + i_h).to(tl.float32)
        for token_offset in range(eos - bos):
            token = bos + token_offset
            p_qkv = packed_qkv + token * qkv_token_stride
            b_q = tl.load(p_qkv + ptr_offset((i_hk, o_k), (K, 1)), mask=m_k, other=0.0).to(tl.float32)
            b_k = tl.load(
                p_qkv + HK * K + ptr_offset((i_hk, o_k), (K, 1)),
                mask=m_k,
                other=0.0,
            ).to(tl.float32)
            b_v = tl.load(
                p_qkv + 2 * HK * K + ptr_offset((i_h, o_v), (V, 1)),
                mask=m_v,
                other=0.0,
            ).to(tl.float32)
            b_q *= _inv_l2_norm(b_q, BATCH_INVARIANT) * scale
            b_k *= _inv_l2_norm(b_k, BATCH_INVARIANT)
            b_gate_input = tl.load(raw_gate + token * gate_token_stride + i_h).to(tl.float32)
            b_state *= tl.exp(_log_decay(b_gate_input + b_dt_bias, b_a, 0.0, False))
            b_state = _delta_rule_update(b_state, b_k, b_v, raw_beta, token, beta_token_stride, i_h, BATCH_INVARIANT)
            b_o = _sum_k(b_state * b_q[None, :], BATCH_INVARIANT)
            tl.store(
                output + ptr_offset((token * H + i_h, o_v), (V, 1)),
                b_o.to(output.dtype.element_ty),
                mask=m_v,
            )
            # Rows longer than the checkpoint table keep computing outputs but save nothing
            # past it, so they never write another sequence's slots.
            final_slot = tl.load(
                checkpoint_slots + ptr_offset((i_n, token_offset), table_strides),
                mask=token_offset < table_width,
                other=0,
            )
            if USE_INT64_OFFSETS:
                final_slot = final_slot.to(tl.int64)
            if final_slot > 0:
                p_final = ptr_offset(
                    (final_slot, i_h, o_v[:, None], o_k[None, :]),
                    (state_batch_stride, V * K, K, 1),
                )
                tl.store(state_cache + p_final, b_state, mask=m_vk)
    _zero_padding_rows(output, cu_seqlens, i_n, i_h, o_v, m_v, num_tokens, num_sequences, H, V, USE_INT64_OFFSETS)


def launch_recurrent_delta_rule_decode(
    packed_qkv: torch.Tensor,
    raw_gate: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state_cache: torch.Tensor,
    state_indices: torch.Tensor,
    output: torch.Tensor,
    *,
    gate_kind: GateKind,
    gate_transform: GateTransform,
    key_heads: int,
    lower_bound: float,
    scale: float,
    batch_invariant: bool,
    has_initial_state: torch.Tensor | None,
    op_name: str,
) -> None:
    """Launch a scalar- or vector-gated fused decode specialization.

    Args:
        packed_qkv: ``[B, HK*K | HK*K | H*V]`` per-token buffer; within each section head
            rows are contiguous. ``HK == key_heads`` may divide ``H``.
        raw_gate: Unactivated token-major gate per value head, ``[B, H]`` for
            ``GateKind.SCALAR`` or ``[B, H, K]`` for ``GateKind.VECTOR``.
        raw_beta: Unactivated token-major write gate shaped ``[B, H]``, activated in-kernel
            as ``sigmoid``.
        A_log: FP32 per-head log decay parameter shaped ``[H]``.
        dt_bias: FP32 gate bias, ``[H]`` for scalar or ``[H, K]`` for vector gates.
        state_cache: Mutable FP32 or BF16 pool shaped ``[num_slots, H, V, K]``; selected slots
            are advanced in place using FP32 recurrence math. Slots may have padding between
            them but each ``[H, V, K]`` row must be dense.
        state_indices: Contiguous int32 slot indices shaped ``[B]``; nonpositive entries
            are padding that produce zero output and leave the pool untouched.
        output: Preallocated output written in place, one row of ``H * V`` per sequence.
        gate_kind: Gate layout; selects the transform input shapes above.
        gate_transform: Pointwise transform applied to the raw gate projection.
        key_heads: Number of q/k heads packed into ``packed_qkv``.
        lower_bound: Finite nonpositive bound used only by ``GateTransform.BOUNDED``.
        scale: Query scale folded into the in-kernel L2 normalization.
        batch_invariant: Use fixed-order reductions and disable implicit FMA fusion across launch
            configurations (keeping an explicit FMA for the rank-1 state update).
        has_initial_state: Optional per-sequence booleans; False marks freshly assigned
            slots whose bytes are garbage, so the step starts from the zero state and
            overwrites the slot.
    """
    read_only_inputs = (packed_qkv, raw_gate, raw_beta, A_log, dt_bias, state_indices)
    if has_initial_state is not None:
        read_only_inputs += (has_initial_state,)
    if any(torch._C._overlaps(output, tensor) for tensor in (*read_only_inputs, state_cache)):
        raise ValueError(f"out must not alias any {op_name} input")
    if any(torch._C._overlaps(state_cache, tensor) for tensor in read_only_inputs):
        raise ValueError(f"state_cache must not alias {op_name} read-only inputs")

    batch = packed_qkv.shape[0]
    heads, value_dim, key_dim = state_cache.shape[1:]
    assert key_heads > 0 and heads % key_heads == 0
    device = get_device_properties(packed_qkv.device)
    block_v, num_warps, late_query, maxnreg, value_tiles = _decode_launch_config(
        batch,
        heads,
        key_dim,
        value_dim,
        packed_qkv.dtype,
        state_cache.dtype,
        (device.major, device.minor),
        gate_kind,
        supports_maxnreg=torch.version.hip is None,
    )
    grid = (triton.cdiv(value_dim, block_v * value_tiles) * batch * heads,)
    _recurrent_delta_rule_decode_kernel[grid](
        packed_qkv,
        raw_gate,
        raw_beta,
        A_log,
        dt_bias,
        output,
        state_cache,
        state_indices,
        has_initial_state,
        lower_bound,
        scale=scale,
        state_batch_stride=state_cache.stride(0),
        qkv_token_stride=packed_qkv.stride(0),
        gate_token_stride=raw_gate.stride(0),
        beta_token_stride=raw_beta.stride(0),
        H=heads,
        HK=key_heads,
        K=key_dim,
        V=value_dim,
        BK=triton.next_power_of_2(key_dim),
        BV=block_v,
        USE_LOWER_BOUND=gate_transform is GateTransform.BOUNDED,
        SCALAR_GATE=gate_kind is GateKind.SCALAR,
        USE_HAS_INITIAL_STATE=has_initial_state is not None,
        LATE_QUERY=late_query,
        BATCH_INVARIANT=batch_invariant,
        V_TILES=value_tiles,
        num_warps=num_warps,
        **({"enable_fp_fusion": False} if batch_invariant else {}),
        **({"maxnreg": maxnreg} if maxnreg is not None else {}),
    )


def launch_recurrent_delta_rule_spec_decode(
    packed_qkv: torch.Tensor,
    raw_gate: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state_cache: torch.Tensor,
    state_indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
    checkpoint_slots: torch.Tensor,
    output: torch.Tensor,
    *,
    key_heads: int,
    scale: float,
    batch_invariant: bool,
    op_name: str,
) -> None:
    """Launch scalar-gated speculative decode with one state checkpoint per token.

    Uses the softplus gate transform (GDN); output rows outside the ``cu_seqlens`` span are
    zeroed in-kernel.
    """
    read_only_inputs = (
        packed_qkv,
        raw_gate,
        raw_beta,
        A_log,
        dt_bias,
        state_indices,
        cu_seqlens,
        checkpoint_slots,
    )
    if any(torch._C._overlaps(output, tensor) for tensor in (*read_only_inputs, state_cache)):
        raise ValueError(f"out must not alias any {op_name} input")
    if any(torch._C._overlaps(state_cache, tensor) for tensor in read_only_inputs):
        raise ValueError(f"state_cache must not alias {op_name} read-only inputs")

    num_sequences, table_width = checkpoint_slots.shape
    heads, value_dim, key_dim = state_cache.shape[1:]
    assert key_heads > 0 and heads % key_heads == 0
    device = get_device_properties(packed_qkv.device)
    block_v, num_warps = _spec_decode_launch_config(
        num_sequences,
        heads,
        key_dim,
        value_dim,
        table_width,
        packed_qkv.dtype,
        (device.major, device.minor),
    )
    grid = (triton.cdiv(value_dim, block_v) * num_sequences * heads,)
    launch_addressed(
        _recurrent_delta_rule_spec_decode_kernel[grid],
        packed_qkv,
        raw_gate,
        raw_beta,
        A_log,
        dt_bias,
        output,
        state_cache,
        state_indices,
        cu_seqlens,
        checkpoint_slots,
        scale,
        packed_qkv.shape[0],
        num_sequences,
        table_width,
        checkpoint_slots.stride(0),
        checkpoint_slots.stride(1),
        state_batch_stride=state_cache.stride(0),
        qkv_token_stride=packed_qkv.stride(0),
        gate_token_stride=raw_gate.stride(0),
        beta_token_stride=raw_beta.stride(0),
        H=heads,
        HK=key_heads,
        K=key_dim,
        V=value_dim,
        BK=triton.next_power_of_2(key_dim),
        BV=block_v,
        BATCH_INVARIANT=batch_invariant,
        num_warps=num_warps,
        **({"enable_fp_fusion": False} if batch_invariant else {}),
    )


__all__ = [
    "GateTransform",
    "launch_recurrent_delta_rule_decode",
    "launch_recurrent_delta_rule_spec_decode",
]
