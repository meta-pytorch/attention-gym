# Copyright (c) 2025 Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton short convolution for speculative-decoding verify rows over a sliding history."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from attn_gym.linear.short_conv.ops import short_conv_spec_decode_op


@triton.jit
def _silu(value):
    half = value * 0.5
    tanh_half = tl.inline_asm_elementwise(
        "tanh.approx.f32 $0, $1;", "=f,f", [half], dtype=tl.float32, is_pure=True, pack=1
    )
    return half * tanh_half + half


@triton.jit(do_not_specialize=["x_row_stride", "state_slot_stride", "state_indices_stride"])
def _short_conv_spec_decode_kernel(
    x,
    weight,
    state,
    state_indices,
    num_accepted_tokens,
    cu_seqlens,
    output,
    x_row_stride,
    state_slot_stride,
    state_indices_stride,
    C: tl.constexpr,
    W: tl.constexpr,
    BLOCK_C: tl.constexpr,
    SILU: tl.constexpr,
):
    sequence = tl.program_id(0)
    channels = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    in_bounds = channels < C
    bos = tl.load(cu_seqlens + sequence).to(tl.int64)
    eos = tl.load(cu_seqlens + sequence + 1).to(tl.int64)
    slot = tl.load(state_indices + sequence * state_indices_stride).to(tl.int64)

    if slot <= 0:
        zeros = tl.zeros((BLOCK_C,), dtype=output.dtype.element_ty)
        for token in range(bos, eos):
            tl.store(output + token * C + channels, zeros, mask=in_bounds)
        return
    if eos == bos:
        return

    offset = tl.load(num_accepted_tokens + sequence).to(tl.int64) - 1
    history = state + slot * state_slot_stride + channels

    for token in range(bos, eos):
        position = token - bos
        acc = tl.load(x + token * x_row_stride + channels, mask=in_bounds, other=0.0).to(
            tl.float32
        ) * tl.load(weight + channels * W + (W - 1), mask=in_bounds, other=0.0).to(tl.float32)
        for step in tl.static_range(W - 1):
            tap = W - 2 - step
            source = position + tap - (W - 1)
            from_history = tl.load(
                history + (offset + W - 1 + source) * C,
                mask=in_bounds & (source < 0),
                other=0.0,
            )
            from_input = tl.load(
                x + (bos + source) * x_row_stride + channels,
                mask=in_bounds & (source >= 0),
                other=0.0,
            )
            value = tl.where(source < 0, from_history, from_input).to(tl.float32)
            tap_weight = tl.load(weight + channels * W + tap, mask=in_bounds, other=0.0)
            acc = tl.fma(value, tap_weight.to(tl.float32), acc)
        if SILU:
            acc = _silu(acc)
        tl.store(output + token * C + channels, acc.to(output.dtype.element_ty), mask=in_bounds)

    for row in tl.static_range(W - 2):
        kept = tl.load(history + (offset + 1 + row) * C, mask=in_bounds)
        tl.store(history + row * C, kept, mask=in_bounds)
    for token in range(bos, eos):
        newest = tl.load(x + token * x_row_stride + channels, mask=in_bounds)
        tl.store(history + (W - 2 + token - bos) * C, newest, mask=in_bounds)


def _launch(
    x: torch.Tensor,
    weight: torch.Tensor,
    state: torch.Tensor,
    state_indices: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
    cu_seqlens: torch.Tensor,
    output: torch.Tensor,
    activation: str | None,
) -> None:
    channels, width = weight.shape
    sequences = cu_seqlens.shape[0] - 1
    block_c = min(triton.next_power_of_2(channels), 256)
    grid = (sequences, triton.cdiv(channels, block_c))
    _short_conv_spec_decode_kernel[grid](
        x,
        weight,
        state,
        state_indices,
        num_accepted_tokens,
        cu_seqlens,
        output,
        x.stride(0),
        state.stride(0),
        state_indices.stride(0),
        C=channels,
        W=width,
        BLOCK_C=block_c,
        SILU=activation == "silu",
        num_warps=4 if block_c >= 128 else 1,
    )


def _triton_short_conv_spec_decode_cuda(
    x: torch.Tensor,
    weight: torch.Tensor,
    state: torch.Tensor,
    state_indices: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
    cu_seqlens: torch.Tensor,
    *,
    activation: str | None = None,
) -> torch.Tensor:
    """Allocate the output and launch on ``x``'s device."""
    output = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    if cu_seqlens.shape[0] < 2:
        return output
    if x.device.index == torch.cuda.current_device():
        _launch(
            x, weight, state, state_indices, num_accepted_tokens, cu_seqlens, output, activation
        )
    else:
        with torch.cuda.device(x.device):
            _launch(
                x,
                weight,
                state,
                state_indices,
                num_accepted_tokens,
                cu_seqlens,
                output,
                activation,
            )
    return output


torch.library.impl(
    "attn_gym::_triton_short_conv_spec_decode", "CUDA", _triton_short_conv_spec_decode_cuda
)


@torch.library.register_fake("attn_gym::_triton_short_conv_spec_decode")
def _spec_decode_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    state: torch.Tensor,
    state_indices: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
    cu_seqlens: torch.Tensor,
    *,
    activation: str | None = None,
) -> torch.Tensor:
    del weight, state, state_indices, num_accepted_tokens, cu_seqlens, activation
    return torch.empty(x.shape, dtype=x.dtype, device=x.device)


__all__ = ["short_conv_spec_decode_op"]
