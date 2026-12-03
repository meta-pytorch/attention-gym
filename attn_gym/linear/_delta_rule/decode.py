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

It has no ``batch_invariant`` mode: it picks its launch config from the batch size and sums with
``tl.sum``, FMA fusion on, so a sequence's bits can change with the batch. For batch-invariant
decode, apply ``gate_transform``, the beta sigmoid and ``l2norm`` outside, then run the scan with
one token per sequence, an FP32 state pool and ``kernel_options={"batch_invariant": True}``.
TODO: add the scan's ``batch_invariant`` mode here.

Gate transforms (`USE_LOWER_BOUND` selects the first):

    bounded:  lower_bound * sigmoid(exp(A_log) * (raw_gate + dt_bias))
    softplus: -exp(A_log) * softplus(raw_gate + dt_bias)

Callers may pass fewer q/k heads than value heads (multi-value attention): each block of
``H // HK`` consecutive value heads shares one q/k head inside the packed buffer, while the
gate stays per value head.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from attn_gym._backends.cute.utils import get_device_properties
from attn_gym._backends.triton.utils import ptr_offset, requires_int64_offsets
from attn_gym.linear._delta_rule.recurrent import GateKind
from attn_gym.linear._delta_rule.triton.paged_state import resolve_paged_state

# The in-kernel transform shares its definition with the standalone ``gate_transform`` op.
from attn_gym.linear.types import GateTransform


def _decode_launch_config(
    batch: int,
    heads: int,
    key_dim: int,
    value_dim: int,
    qkv_dtype: torch.dtype,
    state_dtype: torch.dtype,
    capability: tuple[int, int],
    gate_kind: GateKind,
) -> tuple[int, int, bool]:
    """Select the value tile, warp count and whether Q is read after the state store."""
    if value_dim <= 32:
        return min(triton.next_power_of_2(value_dim), 8), 4, False

    measured_shape = qkv_dtype is torch.bfloat16 and key_dim == value_dim == 128
    sequence_heads = batch * heads
    if measured_shape and capability[0] == 10:
        # GB200: BV8 wins up to 1024 sequence-heads and for these smaller GDN head counts.
        if sequence_heads <= 1024 or (
            gate_kind is GateKind.SCALAR and heads in (2, 4, 8, 16) and batch <= 256
        ):
            if sequence_heads <= 32:
                return 8, 4, False
            if sequence_heads <= 128:
                return 8, 2, False
            return 8, 1, False
        # GB300: delaying Q helps the large BF16 GDN tile but can slow down smaller tiles.
        late_query = (
            capability == (10, 3)
            and gate_kind is GateKind.SCALAR
            and state_dtype is torch.bfloat16
        )
        return 16, 1, late_query

    if measured_shape and capability[0] == 9 and gate_kind is GateKind.SCALAR:
        # The H100 scalar-gate crossover is between 96 and 104 sequence-heads.
        block_v = 8 if sequence_heads < 104 else 16
        num_warps = 2 if sequence_heads <= 8 else 1
    elif measured_shape and capability[0] == 9 and gate_kind is GateKind.VECTOR:
        # Vector gates move the H100 crossover between 224 and 232 sequence-heads.
        block_v = 8 if sequence_heads < 232 else 16
        num_warps = 1
    else:
        block_v = 16
        num_warps = 2 if sequence_heads <= 8 else 1
    return min(triton.next_power_of_2(value_dim), block_v), num_warps, False


def _spec_decode_launch_config(
    value_dim: int,
    sequence_heads: int,
    speculative_width: int,
    tuned_major: int | None,
) -> tuple[int, int]:
    """Select the value tile and warp count for speculative decode."""
    if tuned_major != 10 or value_dim != 128:
        return _decode_launch_config(value_dim, sequence_heads, None, GateKind.SCALAR)
    if sequence_heads >= 256:
        block_v = 16
    elif sequence_heads >= 128:
        block_v = 8 if speculative_width <= 2 else 4
    elif sequence_heads >= 64:
        if speculative_width == 1:
            block_v = 8
        elif speculative_width <= 8:
            block_v = 4
        else:
            block_v = 2
    elif sequence_heads >= 32:
        if speculative_width <= 4:
            block_v = 4
        elif speculative_width <= 8:
            block_v = 2
        else:
            block_v = 1
    else:
        if speculative_width == 1:
            block_v = 4
        elif speculative_width <= 4:
            block_v = 2
        else:
            block_v = 1
    return block_v, 1


# Use a flat 1D grid of B * H * ceil(V / BV) programs. Each program owns one
# (batch row, value head, V tile), processes all K channels for that tile, and gets
# contiguous K-dimension accesses from the [V, K] state layout.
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
):
    pid = tl.program_id(0).to(tl.int64)
    NV = tl.cdiv(V, BV)
    i_v = pid % NV
    i_nh = pid // NV
    i_n, i_h = i_nh // H, i_nh % H
    i_hk = i_h // (H // HK)

    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    m_k = o_k < K
    m_v = o_v < V
    m_vk = m_v[:, None] & m_k[None, :]

    state_slot, state_active, load_initial = resolve_paged_state(
        i_n,
        state_indices,
        has_initial_state,
        True,
        USE_HAS_INITIAL_STATE,
    )
    row = i_n * H + i_h
    if not state_active:
        tl.store(output + ptr_offset((row, o_v), (V, 1)), 0.0, mask=m_v)
        return

    p_state = ptr_offset(
        (state_slot, i_h, o_v[:, None], o_k[None, :]),
        (state_batch_stride, V * K, K, 1),
    )
    b_state = tl.load(state_cache + p_state, mask=m_vk & load_initial, other=0.0).to(tl.float32)

    p_qkv = packed_qkv + i_n * qkv_token_stride
    p_q = p_qkv + ptr_offset((i_hk, o_k), (K, 1))
    if not LATE_QUERY:
        b_q = tl.load(p_q, mask=m_k, other=0.0).to(tl.float32)
    b_k = tl.load(p_qkv + HK * K + ptr_offset((i_hk, o_k), (K, 1)), mask=m_k, other=0.0).to(
        tl.float32
    )
    b_v = tl.load(p_qkv + 2 * HK * K + ptr_offset((i_h, o_v), (V, 1)), mask=m_v, other=0.0).to(
        tl.float32
    )
    if not LATE_QUERY:
        b_q *= tl.rsqrt(tl.sum(b_q * b_q) + 1e-6) * scale
    b_k *= tl.rsqrt(tl.sum(b_k * b_k) + 1e-6)

    if SCALAR_GATE:
        b_gate_input = tl.load(raw_gate + i_n * gate_token_stride + i_h).to(tl.float32)
        b_gate_input += tl.load(dt_bias + i_h).to(tl.float32)
    else:
        # The gate decays each value head's own state; only q/k are shared across a group.
        p_gate = raw_gate + i_n * gate_token_stride + ptr_offset((i_h, o_k), (K, 1))
        b_gate_input = tl.load(p_gate, mask=m_k, other=0.0).to(tl.float32)
        b_gate_input += tl.load(dt_bias + ptr_offset((i_h, o_k), (K, 1)), mask=m_k, other=0.0).to(
            tl.float32
        )
    b_a = tl.exp(tl.load(A_log + i_h).to(tl.float32))
    if USE_LOWER_BOUND:
        b_gate = lower_bound * tl.sigmoid(b_a * b_gate_input)
    else:
        b_softplus = tl.where(
            b_gate_input > 20.0,
            b_gate_input,
            tl.where(
                b_gate_input < -10.0,
                tl.exp(b_gate_input),
                tl.log(1.0 + tl.exp(b_gate_input)),
            ),
        )
        b_gate = -b_a * b_softplus

    if SCALAR_GATE:
        b_state *= tl.exp(b_gate)
    else:
        b_state *= tl.exp(b_gate)[None, :]
    b_delta = b_v - tl.sum(b_state * b_k[None, :], axis=1)
    b_beta = tl.sigmoid(tl.load(raw_beta + i_n * beta_token_stride + i_h).to(tl.float32))
    b_delta *= b_beta
    b_state += b_delta[:, None] * b_k[None, :]
    if LATE_QUERY:
        # Store before loading Q so state loads can issue earlier. The readout still uses FP32.
        tl.store(state_cache + p_state, b_state, mask=m_vk)
        b_q = tl.load(p_q, mask=m_k, other=0.0).to(tl.float32)
        b_q *= tl.rsqrt(tl.sum(b_q * b_q) + 1e-6) * scale
    b_o = tl.sum(b_state * b_q[None, :], axis=1)
    tl.store(output + ptr_offset((row, o_v), (V, 1)), b_o.to(output.dtype.element_ty), mask=m_v)
    if not LATE_QUERY:
        tl.store(state_cache + p_state, b_state, mask=m_vk)


@triton.jit
def _recurrent_delta_rule_spec_decode_kernel(
    packed_qkv,
    raw_gate,
    raw_beta,
    A_log,
    dt_bias,
    output,
    state_cache,
    state_indices,
    num_accepted_tokens,
    cu_seqlens,
    scale,
    state_batch_stride: tl.constexpr,
    state_indices_stride_n: tl.constexpr,
    state_indices_stride_t: tl.constexpr,
    qkv_token_stride: tl.constexpr,
    gate_token_stride: tl.constexpr,
    beta_token_stride: tl.constexpr,
    H: tl.constexpr,
    HK: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_INT64_OFFSETS: tl.constexpr,
):
    """Advance ragged speculative sequences and checkpoint every candidate prefix."""
    pid = tl.program_id(0)
    if USE_INT64_OFFSETS:
        pid = pid.to(tl.int64)
    NV = tl.cdiv(V, BV)
    i_v = pid % NV
    i_nh = pid // NV
    i_n, i_h = i_nh // H, i_nh % H
    i_hk = i_h // (H // HK)

    bos = tl.load(cu_seqlens + i_n)
    eos = tl.load(cu_seqlens + i_n + 1)
    if USE_INT64_OFFSETS:
        bos = bos.to(tl.int64)
        eos = eos.to(tl.int64)
    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    m_k = o_k < K
    m_v = o_v < V
    m_vk = m_v[:, None] & m_k[None, :]

    accepted_offset = tl.load(num_accepted_tokens + i_n) - 1
    state_slot = tl.load(
        state_indices + i_n * state_indices_stride_n + accepted_offset * state_indices_stride_t
    )
    if USE_INT64_OFFSETS:
        state_slot = state_slot.to(tl.int64)
    if state_slot <= 0:
        for token in range(bos, eos):
            row = token * H + i_h
            tl.store(output + ptr_offset((row, o_v), (V, 1)), 0.0, mask=m_v)
        return

    p_state = ptr_offset(
        (state_slot, i_h, o_v[:, None], o_k[None, :]),
        (state_batch_stride, V * K, K, 1),
    )
    b_state = tl.load(state_cache + p_state, mask=m_vk, other=0.0).to(tl.float32)
    b_a = tl.exp(tl.load(A_log + i_h).to(tl.float32))
    b_dt_bias = tl.load(dt_bias + i_h).to(tl.float32)

    for token_offset in range(eos - bos):
        token = bos + token_offset
        row = token * H + i_h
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
        b_q *= tl.rsqrt(tl.sum(b_q * b_q) + 1e-6) * scale
        b_k *= tl.rsqrt(tl.sum(b_k * b_k) + 1e-6)

        b_gate_input = tl.load(raw_gate + token * gate_token_stride + i_h).to(tl.float32)
        b_gate_input += b_dt_bias
        b_softplus = tl.where(
            b_gate_input > 20.0,
            b_gate_input,
            tl.where(
                b_gate_input < -10.0,
                tl.exp(b_gate_input),
                tl.log(1.0 + tl.exp(b_gate_input)),
            ),
        )
        b_state *= tl.exp(-b_a * b_softplus)
        b_delta = b_v - tl.sum(b_state * b_k[None, :], axis=1)
        b_beta = tl.sigmoid(tl.load(raw_beta + token * beta_token_stride + i_h).to(tl.float32))
        b_state += (b_delta * b_beta)[:, None] * b_k[None, :]
        b_o = tl.sum(b_state * b_q[None, :], axis=1)
        tl.store(
            output + ptr_offset((row, o_v), (V, 1)),
            b_o.to(output.dtype.element_ty),
            mask=m_v,
        )

        final_slot = tl.load(
            state_indices + i_n * state_indices_stride_n + token_offset * state_indices_stride_t
        )
        if USE_INT64_OFFSETS:
            final_slot = final_slot.to(tl.int64)
        if final_slot > 0:
            p_final = ptr_offset(
                (final_slot, i_h, o_v[:, None], o_k[None, :]),
                (state_batch_stride, V * K, K, 1),
            )
            tl.store(state_cache + p_final, b_state, mask=m_vk)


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
    block_v, num_warps, late_query = _decode_launch_config(
        batch,
        heads,
        key_dim,
        value_dim,
        packed_qkv.dtype,
        state_cache.dtype,
        (device.major, device.minor),
        gate_kind,
    )
    grid = (triton.cdiv(value_dim, block_v) * batch * heads,)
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
        num_warps=num_warps,
    )


def launch_recurrent_delta_rule_spec_decode(
    packed_qkv: torch.Tensor,
    raw_gate: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state_cache: torch.Tensor,
    state_indices: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
    cu_seqlens: torch.Tensor,
    output: torch.Tensor,
    *,
    key_heads: int,
    scale: float,
    op_name: str,
) -> None:
    """Launch scalar-gated speculative decode with one state checkpoint per token."""
    read_only_inputs = (
        packed_qkv,
        raw_gate,
        raw_beta,
        A_log,
        dt_bias,
        state_indices,
        num_accepted_tokens,
        cu_seqlens,
    )
    if any(torch._C._overlaps(output, tensor) for tensor in (*read_only_inputs, state_cache)):
        raise ValueError(f"out must not alias any {op_name} input")
    if any(torch._C._overlaps(state_cache, tensor) for tensor in read_only_inputs):
        raise ValueError(f"state_cache must not alias {op_name} read-only inputs")

    num_sequences = state_indices.shape[0]
    heads, value_dim, key_dim = state_cache.shape[1:]
    assert key_heads > 0 and heads % key_heads == 0
    major = get_device_properties(packed_qkv.device).major
    measured_shape = (
        packed_qkv.dtype is torch.bfloat16 and key_heads == heads and key_dim == value_dim == 128
    )
    block_v, num_warps = _spec_decode_launch_config(
        value_dim,
        num_sequences * heads,
        state_indices.shape[1],
        major if measured_shape else None,
    )
    grid = (triton.cdiv(value_dim, block_v) * num_sequences * heads,)
    _recurrent_delta_rule_spec_decode_kernel[grid](
        packed_qkv,
        raw_gate,
        raw_beta,
        A_log,
        dt_bias,
        output,
        state_cache,
        state_indices,
        num_accepted_tokens,
        cu_seqlens,
        scale,
        state_batch_stride=state_cache.stride(0),
        state_indices_stride_n=state_indices.stride(0),
        state_indices_stride_t=state_indices.stride(1),
        qkv_token_stride=packed_qkv.stride(0),
        gate_token_stride=raw_gate.stride(0),
        beta_token_stride=raw_beta.stride(0),
        H=heads,
        HK=key_heads,
        K=key_dim,
        V=value_dim,
        BK=triton.next_power_of_2(key_dim),
        BV=block_v,
        USE_INT64_OFFSETS=requires_int64_offsets(*read_only_inputs, state_cache, output),
        num_warps=num_warps,
    )


__all__ = [
    "GateTransform",
    "launch_recurrent_delta_rule_decode",
    "launch_recurrent_delta_rule_spec_decode",
]
