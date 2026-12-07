# Copyright (c) 2025 Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Portable fused gate transforms ``lower_bound * sigmoid(exp(A_log) * z)`` and
``-exp(A_log) * softplus(z)`` with ``z = raw_gate + dt_bias``.

The transform kind is a compile-time specialization of one pointwise kernel pair. Each kernel
serves per-head gates ``[B, T, H]`` and per-channel gates ``[B, T, H, D]``:
the launcher views a per-head gate as ``D=1`` and the kernel tiles ``rows = B*T`` by
``channels = H*D``. Compact and uniformly interleaved (element stride two) operands use native
row/channel indexing, so their batch stride cannot specialize the binary on ``T``. Other
layouts retain a runtime-stride path without copies. Fully runtime indexing previously measured
8-20% slower on this instruction-bound kernel; the native paths avoid that tradeoff for ordinary
training. The backward is not purely pointwise: ``d_dt_bias`` and ``d_A_log`` reduce over rows,
so each program writes one FP32 partial per
channel into a shared ``[2, row_blocks, C]`` buffer and the launcher finishes with one row
``sum``, keeping the reduction deterministic without atomics. (Accumulating several row tiles per
program to shrink the partials was measured: it costs 24 registers, helps only the largest
shapes, and doubles the small-shape backward.)
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from attn_gym._backends.triton.utils import LN_2, LOG2_E, ptr_offset, reflect_ftz_option
from attn_gym.linear.types import GateTransform

# Matches ``torch.nn.functional.softplus``: above this input the identity is exact in FP32.
SOFTPLUS_THRESHOLD = tl.constexpr(20.0)
# (elements per program, warps): 16 elements per thread in both kernels, but the forward wants
# many one-warp CTAs while the backward's per-program partial reductions want four warps. Swept
# 256-16K elements x 1-8 warps on GB200 over per-head (H=32, 64) and per-channel (H*128) gates;
# the channel block is capped so narrow gates still get several rows per program.
FWD_PROGRAM = (512, 1)
BWD_PROGRAM = (2048, 4)
MAX_BLOCK_CHANNELS = 256

# NOTE [Fastmath Softplus]
# The accurate path (libdevice ``exp`` + ``log1p``, agreeing with ``F.softplus`` within FP32
# rounding) issues ~60 instructions per element and caps this kernel at about half of HBM
# bandwidth. The fastmath path uses the MUFU ``ex2.approx``/``lg2.approx`` intrinsics through the
# overflow-free form ``max(s, 0) + log(1 + exp(-|s|))``, which needs no threshold branch and
# reaches the memory roofline. ``log2(1 + e)`` loses the tail once ``1 + e`` rounds to 1, and
# ``exp(A_log)`` can be large enough to make that tail matter (``raw=-20, A_log=20`` gives a gate
# of -1, not 0), so below ``SMALL_TAIL`` the tail uses its series ``e - e^2/2`` (relative error
# ``e^2/3 < 1e-5``). With that branch the absolute error matches FP32 eager (~6e-7 on N(0, 4)
# inputs). ``tl.log2`` is not a shortcut here: Triton lowers it to a polynomial, not
# ``lg2.approx``. HIP's libdevice has no ``fast_log2f``; there ``tl.log2`` lowers to the hardware
# ``v_log_f32``.
SMALL_TAIL = tl.constexpr(2.0**-8)
IS_HIP = tl.constexpr(torch.version.hip is not None)


@triton.jit
def _softplus(s, FASTMATH: tl.constexpr):
    if FASTMATH:  # See NOTE [Fastmath Softplus]
        e = tl.exp2(-tl.abs(s) * LOG2_E)
        if IS_HIP:
            log2_one_plus_e = tl.log2(1.0 + e)
        else:
            log2_one_plus_e = libdevice.fast_log2f(1.0 + e)
        tail = tl.where(e < SMALL_TAIL, e - 0.5 * e * e, log2_one_plus_e * LN_2)
        return tl.maximum(s, 0.0) + tail
    return tl.where(s > SOFTPLUS_THRESHOLD, s, libdevice.log1p(libdevice.exp(s)))


@triton.jit
def _sigmoid_terms(x, FASTMATH: tl.constexpr):
    """Return ``(sigmoid(x), sigmoid'(x))`` from the one bounded exponential ``e = exp(-|x|)``.

    ``sigmoid'(x) = e / (1 + e)^2`` keeps the saturated tails that ``s * (1 - s)`` cancels to zero
    once ``sigmoid(x)`` rounds to one.
    """
    if FASTMATH:
        e = tl.exp2(-tl.abs(x) * LOG2_E)
        reciprocal = libdevice.fast_dividef(1.0, 1.0 + e)
    else:
        e = libdevice.exp(-tl.abs(x))
        reciprocal = 1.0 / (1.0 + e)
    return tl.where(x >= 0, reciprocal, e * reciprocal), e * reciprocal * reciprocal


@triton.jit
def _load_gate_operands(
    raw_gate,
    A_log,
    dt_bias,
    o_row,
    o_c,
    m_row,
    m_c,
    T,
    RAW_STRIDES,
    A_LOG_STRIDE: tl.constexpr,
    DT_STRIDES: tl.constexpr,
    D: tl.constexpr,
    C: tl.constexpr,
    RAW_ELEMENT_STRIDE: tl.constexpr,
    FASTMATH: tl.constexpr,
):
    """Return ``(s, amplitude)`` with ``s = raw + dt_bias`` in FP32 and ``amplitude = exp(A_log)``."""
    o_h = o_c // D
    o_d = o_c % D
    if RAW_ELEMENT_STRIDE:
        raw_offsets = (o_row[:, None] * C + o_c[None, :]) * RAW_ELEMENT_STRIDE
    else:
        raw_offsets = ptr_offset(
            ((o_row // T)[:, None], (o_row % T)[:, None], o_h[None, :], o_d[None, :]),
            RAW_STRIDES,
        )
    raw = tl.load(raw_gate + raw_offsets, mask=m_row[:, None] & m_c[None, :], other=0.0).to(
        tl.float32
    )
    bias = tl.load(dt_bias + ptr_offset((o_h, o_d), DT_STRIDES), mask=m_c, other=0.0)
    log_amplitude = tl.load(A_log + o_h * A_LOG_STRIDE, mask=m_c, other=0.0)
    amplitude = tl.exp(log_amplitude) if FASTMATH else libdevice.exp(log_amplitude)
    return raw + bias[None, :], amplitude


@triton.jit(do_not_specialize=["ROWS", "T", "RAW_STRIDES"])
def gate_transform_fwd_kernel(
    raw_gate,
    A_log,
    dt_bias,
    gate,
    lower_bound,
    ROWS,
    T,
    RAW_STRIDES,
    A_LOG_STRIDE: tl.constexpr,
    DT_STRIDES: tl.constexpr,
    C: tl.constexpr,
    D: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_C: tl.constexpr,
    FASTMATH: tl.constexpr,
    RAW_ELEMENT_STRIDE: tl.constexpr,
    BOUNDED: tl.constexpr,
):
    o_row = tl.program_id(0).to(tl.int64) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    o_c = (tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)).to(tl.int64)
    m_row = o_row < ROWS
    m_c = o_c < C
    s, amplitude = _load_gate_operands(
        raw_gate,
        A_log,
        dt_bias,
        o_row,
        o_c,
        m_row,
        m_c,
        T,
        RAW_STRIDES,
        A_LOG_STRIDE,
        DT_STRIDES,
        D,
        C,
        RAW_ELEMENT_STRIDE,
        FASTMATH,
    )
    if BOUNDED:
        sigmoid, _ = _sigmoid_terms(amplitude[None, :] * s, FASTMATH)
        value = lower_bound * sigmoid
    else:
        value = -amplitude[None, :] * _softplus(s, FASTMATH)
    tl.store(
        gate + o_row[:, None] * C + o_c[None, :],
        value,
        mask=m_row[:, None] & m_c[None, :],
    )


@triton.jit(do_not_specialize=["ROWS", "T", "RAW_STRIDES", "D_GATE_STRIDES"])
def gate_transform_bwd_kernel(
    raw_gate,
    A_log,
    dt_bias,
    d_gate,
    d_raw_gate,
    d_A_log_partial,
    d_dt_bias_partial,
    lower_bound,
    ROWS,
    T,
    RAW_STRIDES,
    A_LOG_STRIDE: tl.constexpr,
    DT_STRIDES: tl.constexpr,
    D_GATE_STRIDES,
    C: tl.constexpr,
    D: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_C: tl.constexpr,
    FASTMATH: tl.constexpr,
    RAW_ELEMENT_STRIDE: tl.constexpr,
    D_GATE_ELEMENT_STRIDE: tl.constexpr,
    BOUNDED: tl.constexpr,
):
    i_row_block = tl.program_id(0).to(tl.int64)
    o_row = i_row_block * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    o_c = (tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)).to(tl.int64)
    m_row = o_row < ROWS
    m_c = o_c < C
    mask = m_row[:, None] & m_c[None, :]
    s, amplitude = _load_gate_operands(
        raw_gate,
        A_log,
        dt_bias,
        o_row,
        o_c,
        m_row,
        m_c,
        T,
        RAW_STRIDES,
        A_LOG_STRIDE,
        DT_STRIDES,
        D,
        C,
        RAW_ELEMENT_STRIDE,
        FASTMATH,
    )
    if D_GATE_ELEMENT_STRIDE:
        grad_offsets = (o_row[:, None] * C + o_c[None, :]) * D_GATE_ELEMENT_STRIDE
    else:
        grad_offsets = ptr_offset(
            (
                (o_row // T)[:, None],
                (o_row % T)[:, None],
                (o_c // D)[None, :],
                (o_c % D)[None, :],
            ),
            D_GATE_STRIDES,
        )
    grad = tl.load(d_gate + grad_offsets, mask=mask, other=0.0)
    grad = grad.to(tl.float32)

    # Each gradient multiplies the cotangent into a value of the forward's scale (the logit x or
    # the gate) rather than into one of its factors, so a large cotangent times a large factor
    # cannot overflow, nor a small one times a tiny factor underflow, where the product is
    # representable.
    if BOUNDED:
        # gate = lower_bound * sigmoid(x), x = amplitude * s: d/ds = amplitude * d/dx and
        # d/dA_log = x * d/dx. The slope (<= 1/4) is applied before the amplitude, as in the
        # reference's autograd, so lower_bound * amplitude cannot overflow a finite gradient.
        x = amplitude[None, :] * s
        _, slope = _sigmoid_terms(x, FASTMATH)
        d_x = lower_bound * slope * grad
        d_s = d_x * amplitude[None, :]
        # A saturated (even infinite) logit has a zero slope, whose product must stay zero.
        d_amplitude_log = tl.where(d_x == 0.0, 0.0, d_x * x)
    else:
        # gate = -amplitude * softplus(s): d/ds = -amplitude * sigmoid(s); d/dA_log = gate.
        # The sigmoid comes from exp(-|s|), which cannot overflow for very negative s.
        sigmoid, _ = _sigmoid_terms(s, FASTMATH)
        d_s = -amplitude[None, :] * sigmoid * grad
        d_amplitude_log = -amplitude[None, :] * _softplus(s, FASTMATH) * grad
    tl.store(
        d_raw_gate + o_row[:, None] * C + o_c[None, :],
        d_s.to(d_raw_gate.dtype.element_ty),
        mask=mask,
    )
    # Padded rows evaluate s = dt_bias, where the gate can overflow; drop them explicitly
    # rather than relying on their zero cotangent (inf * 0 is NaN).
    d_s = tl.where(mask, d_s, 0.0)
    d_amplitude_log = tl.where(mask, d_amplitude_log, 0.0)
    tl.store(d_dt_bias_partial + i_row_block * C + o_c, tl.sum(d_s, 0), mask=m_c)
    tl.store(d_A_log_partial + i_row_block * C + o_c, tl.sum(d_amplitude_log, 0), mask=m_c)


def _element_stride(tensor: torch.Tensor) -> int:
    """Select bounded compact/interleaved layouts; zero keeps arbitrary runtime strides."""
    if tensor.is_contiguous():
        return 1
    expected_stride = 2
    for size, stride in zip(reversed(tensor.shape), reversed(tensor.stride()), strict=True):
        if size > 1 and stride != expected_stride:
            return 0
        expected_stride *= size
    return 2


def _launch_config(channels: int, elements_per_program: int) -> tuple[int, int]:
    """Pick ``(BLOCK_ROWS, BLOCK_C)`` so one program covers ``elements_per_program`` elements."""
    block_channels = min(triton.next_power_of_2(channels), MAX_BLOCK_CHANNELS)
    return max(1, elements_per_program // block_channels), block_channels


def _gate_transform_fwd_cuda(
    raw_gate: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float,
    fastmath: bool,
    transform: GateTransform,
) -> torch.Tensor:
    """Launch the forward over any input layout and return a compact FP32 gate."""
    shape = raw_gate.shape
    raw_element_stride = _element_stride(raw_gate)
    if raw_gate.ndim == 3:  # Per-head gate: view as per-channel with D=1.
        raw_gate, dt_bias = raw_gate.unsqueeze(-1), dt_bias.unsqueeze(-1)
    batch, tokens, heads, head_dim = raw_gate.shape
    rows, channels = batch * tokens, heads * head_dim
    gate = torch.empty(raw_gate.shape, device=raw_gate.device, dtype=torch.float32)
    elements_per_program, num_warps = FWD_PROGRAM
    block_rows, block_channels = _launch_config(channels, elements_per_program)
    gate_transform_fwd_kernel[
        (triton.cdiv(rows, block_rows), triton.cdiv(channels, block_channels))
    ](
        raw_gate,
        A_log,
        dt_bias,
        gate,
        lower_bound,
        rows,
        tokens,
        RAW_STRIDES=(0, 0, 0, 0) if raw_element_stride else raw_gate.stride(),
        RAW_ELEMENT_STRIDE=raw_element_stride,
        A_LOG_STRIDE=A_log.stride(0),
        DT_STRIDES=dt_bias.stride(),
        C=channels,
        D=head_dim,
        BLOCK_ROWS=block_rows,
        BLOCK_C=block_channels,
        FASTMATH=fastmath,
        BOUNDED=transform is GateTransform.BOUNDED,
        **reflect_ftz_option(fastmath),
        num_warps=num_warps,
    )
    return gate.view(shape)


def _gate_transform_bwd_cuda(
    raw_gate: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    d_gate: torch.Tensor,
    lower_bound: float,
    fastmath: bool,
    transform: GateTransform,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Launch the backward; returns ``(d_raw_gate, d_A_log, d_dt_bias)`` with reduced params."""
    shape = raw_gate.shape
    raw_element_stride = _element_stride(raw_gate)
    if raw_gate.ndim == 3:  # Per-head gate: view as per-channel with D=1.
        raw_gate, dt_bias, d_gate = (t.unsqueeze(-1) for t in (raw_gate, dt_bias, d_gate))
    batch, tokens, heads, head_dim = raw_gate.shape
    rows, channels = batch * tokens, heads * head_dim
    d_raw_gate = torch.empty_like(raw_gate, memory_format=torch.contiguous_format)
    elements_per_program, num_warps = BWD_PROGRAM
    block_rows, block_channels = _launch_config(channels, elements_per_program)
    row_blocks = triton.cdiv(rows, block_rows)
    d_gate_element_stride = _element_stride(d_gate)
    # Both parameter partials share one buffer so a single row reduction finishes them; the
    # separate `view(rb, H, D).sum((0, 2))` pattern was a slow strided reduce (2x the time).
    # d_dt_bias occupies row 0 so the returned view has the compact, zero-offset metadata the
    # fake implementation describes.
    partials = torch.empty(2, row_blocks, channels, device=raw_gate.device, dtype=torch.float32)
    d_dt_bias_partial, d_A_log_partial = partials[0], partials[1]
    gate_transform_bwd_kernel[(row_blocks, triton.cdiv(channels, block_channels))](
        raw_gate,
        A_log,
        dt_bias,
        d_gate,
        d_raw_gate,
        d_A_log_partial,
        d_dt_bias_partial,
        lower_bound,
        rows,
        tokens,
        RAW_STRIDES=(0, 0, 0, 0) if raw_element_stride else raw_gate.stride(),
        RAW_ELEMENT_STRIDE=raw_element_stride,
        A_LOG_STRIDE=A_log.stride(0),
        DT_STRIDES=dt_bias.stride(),
        D_GATE_STRIDES=(0, 0, 0, 0) if d_gate_element_stride else d_gate.stride(),
        D_GATE_ELEMENT_STRIDE=d_gate_element_stride,
        C=channels,
        D=head_dim,
        BLOCK_ROWS=block_rows,
        BLOCK_C=block_channels,
        FASTMATH=fastmath,
        BOUNDED=transform is GateTransform.BOUNDED,
        **reflect_ftz_option(fastmath),
        num_warps=num_warps,
    )
    d_dt_bias, d_A_log_channels = partials.sum(1)
    d_A_log = d_A_log_channels.view(heads, head_dim).sum(1)
    return d_raw_gate.view(shape), d_A_log, d_dt_bias.view(shape[2:])
