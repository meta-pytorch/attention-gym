# Copyright (c) 2025 Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""PyTorch implementation of the short-convolution operations.

Inputs arrive validated by :mod:`attn_gym.linear.short_conv.api`. Every tap is accumulated in
FP32, newest first, and the activation is applied to the FP32 sum. Paged prefill and decode read
routing and freshness on the device, so CUDA Graphs capture them. Only the built-in activations
are available.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

_ACTIVATIONS = {None: lambda value: value, "silu": F.silu}


def _activation(name: str | None):
    if name not in _ACTIVATIONS:
        raise ValueError(f"unknown activation {name!r}: the PyTorch implementation has None and 'silu'")
    return _ACTIVATIONS[name]


def _packed_positions(cu_seqlens, tokens):
    """Each token's sequence, its offset in that sequence, and whether it is before the end."""
    positions = torch.arange(tokens, device=cu_seqlens.device, dtype=cu_seqlens.dtype)
    sequence = torch.searchsorted(cu_seqlens[1:], positions, right=True)
    sequence = sequence.clamp_(max=cu_seqlens.shape[0] - 2)
    offset = positions.long() - cu_seqlens[sequence].long()
    return sequence, offset, positions < cu_seqlens[-1]


def _convolve(x, weight, cu_seqlens, history, positions=None):
    """FP32 causal convolution of ``x`` ``[B, T, C]`` by ``weight`` ``[C, W]``.

    ``history`` ``[N, W - 1, C]``, zeros when None, precedes each batch row, or each
    ``cu_seqlens`` interval of the single packed row.
    """
    tokens, width = x.shape[1], weight.shape[1]
    taps = weight.float()
    if cu_seqlens is None:
        if history is None:
            history = x.new_zeros(x.shape[0], width - 1, x.shape[2])
        window = torch.cat((history, x), dim=1).float()
        output = window[:, width - 1 :] * taps[:, width - 1]
        for tap in range(width - 2, -1, -1):
            output = output + window[:, tap : tap + tokens] * taps[:, tap]
        return output
    sequence, offset, active = positions or _packed_positions(cu_seqlens, tokens)
    # Zeroing suffix inputs and suffix output cotangents keeps NaNs in either out of the outputs
    # and gradients.
    active = active[:, None]
    padded = F.pad(torch.where(active, x[0].float(), 0.0), (0, 0, width - 1, 0))
    # Gather from an FP32 copy so the history gradient also accumulates in FP32.
    history = None if history is None else history.float()
    output = padded[width - 1 :] * taps[:, width - 1]
    for tap in range(width - 2, -1, -1):
        earlier = 0.0
        if history is not None:
            row = (offset + tap).clamp(max=width - 2)
            earlier = history[sequence, row]
        inside = (offset >= width - 1 - tap)[:, None]
        output = output + torch.where(inside, padded[tap : tap + tokens], earlier) * taps[:, tap]
    return torch.where(active, output, 0.0).unsqueeze(0)


def with_empty_state_grad(values: torch.Tensor, empty_state: torch.Tensor) -> torch.Tensor:
    """Keep a shaped zero gradient for unused history; subtracting the empty sum's +0.0 keeps -0.0."""
    return values - empty_state.sum()


def dense_final_conv_state(
    x: torch.Tensor,
    initial_state: torch.Tensor | None,
    state_length: int,
) -> torch.Tensor:
    """Return the contiguous final dense history for a positive state length.

    It is contiguous whatever the layout of ``x``, so it can be the next call's ``initial_state``.
    """
    if x.shape[1] >= state_length:
        final_state = x[:, -state_length:].clone(memory_format=torch.contiguous_format)
        if initial_state is None:
            return final_state
        return with_empty_state_grad(final_state, initial_state[:, :0])
    prefix = (
        x.new_zeros(x.shape[0], state_length - x.shape[1], x.shape[2])
        if initial_state is None
        else initial_state[:, x.shape[1] :]
    )
    return torch.cat((prefix, x), dim=1)


def packed_final_conv_state(
    x: torch.Tensor,
    initial_state: torch.Tensor | None,
    state_length: int,
    cu_seqlens: torch.Tensor,
) -> torch.Tensor:
    """Gather final histories from packed sequences without host reads."""
    starts = cu_seqlens[:-1].to(torch.int64)
    ends = cu_seqlens[1:].to(torch.int64)
    offsets = torch.arange(state_length, device=x.device)
    positions = ends[:, None] - state_length + offsets
    from_input = positions >= starts[:, None]
    input_values = x[0, positions.clamp(0, x.shape[1] - 1)]
    if initial_state is None:
        state_values = torch.zeros_like(input_values)
    else:
        state_positions = (offsets + (ends - starts)[:, None]).clamp(0, state_length - 1)
        state_values = initial_state.gather(
            1,
            state_positions[:, :, None].expand(-1, -1, x.shape[2]),
        )
    return torch.where(from_input[:, :, None], input_values, state_values)


def final_conv_state(
    x: torch.Tensor,
    initial_state: torch.Tensor | None,
    state_length: int,
    cu_seqlens: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return each sequence's final short history without copying the complete input."""
    if state_length == 0:
        num_sequences = x.shape[0] if cu_seqlens is None else cu_seqlens.shape[0] - 1
        final_state = x[:, :0].expand(num_sequences, -1, -1).clone()
        return final_state if initial_state is None else final_state + initial_state
    if cu_seqlens is None:
        return dense_final_conv_state(x, initial_state, state_length)
    return packed_final_conv_state(x, initial_state, state_length, cu_seqlens)


def causal_conv1d(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    activation: str | None,
    cu_seqlens: torch.Tensor | None,
    initial_state: torch.Tensor | None,
) -> torch.Tensor:
    """Convolve with autograd to every input; ``initial_state`` is None for width one."""
    return _activation(activation)(_convolve(x, weight, cu_seqlens, initial_state)).to(x.dtype)


def paged_causal_conv1d(
    x: torch.Tensor,
    weight: torch.Tensor,
    state_cache: torch.Tensor,
    state_indices: torch.Tensor,
    *,
    activation: str | None,
    cu_seqlens: torch.Tensor | None,
    has_initial_state: torch.Tensor | None,
) -> torch.Tensor:
    """Convolve from the selected pool slots and advance them in place."""
    epilogue = _activation(activation)
    live = state_indices > 0
    # Null routes read slot zero and write back what they read, so the pool keeps its bits.
    slots = torch.where(live, state_indices, 0).long()
    stored = state_cache[slots]
    resumed = live if has_initial_state is None else live & has_initial_state
    history = torch.where(resumed[:, None, None], stored, 0)
    if cu_seqlens is None:
        positions, owned = None, live[:, None, None]
    else:
        positions = _packed_positions(cu_seqlens, x.shape[1])
        owned = live[positions[0]][None, :, None]
    output = epilogue(_convolve(x, weight, cu_seqlens, history, positions))
    final = final_conv_state(x, history, weight.shape[1] - 1, cu_seqlens)
    state_cache[slots] = torch.where(live[:, None, None], final, stored)
    return torch.where(owned, output, 0.0).to(x.dtype)


def causal_conv1d_decode(
    x: torch.Tensor,
    weight: torch.Tensor,
    state: torch.Tensor,
    *,
    activation: str | None,
    state_indices: torch.Tensor | None,
    has_initial_state: torch.Tensor | None,
) -> torch.Tensor:
    """Convolve one token per sequence and shift it into its history slot."""
    if state_indices is not None:
        output = paged_causal_conv1d(
            x[:, None],
            weight,
            state,
            state_indices,
            activation=activation,
            cu_seqlens=None,
            has_initial_state=has_initial_state,
        )
        return output[:, 0]
    history = state
    if has_initial_state is not None:
        history = torch.where(has_initial_state[:, None, None], state, 0)
    output = causal_conv1d(x[:, None], weight, activation=activation, cu_seqlens=None, initial_state=history)
    state.copy_(final_conv_state(x[:, None], history, weight.shape[1] - 1))
    return output[:, 0]


def causal_conv1d_spec_decode(
    x: torch.Tensor,
    weight: torch.Tensor,
    state: torch.Tensor,
    state_indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
    checkpoint_slots: torch.Tensor,
    *,
    activation: str | None,
) -> torch.Tensor:
    """Convolve ragged verify rows and save each token's history; see ``causal_conv1d_decode``."""
    tokens, channels = x.shape
    width, table_width = weight.shape[1], checkpoint_slots.shape[1]
    sequence, offset, before_end = _packed_positions(cu_seqlens, tokens)
    live = state_indices > 0
    # Every history is read before anything is written, as in the kernel.
    history = state[torch.where(live, state_indices, 0).long()]
    # Tokens before cu_seqlens[0] have negative offsets; clamping keeps their history reads in
    # range, and ``owned`` zeroes their outputs.
    owned = before_end & (offset >= 0) & live[sequence]
    positions = sequence, offset.clamp(min=0), owned
    output = _convolve(x[None], weight, cu_seqlens, history, positions)[0]
    output = torch.where(owned[:, None], _activation(activation)(output), 0.0).to(x.dtype)

    # Column t of ``stream`` holds the row's input t after its W - 1 history rows, so the
    # history after token t is ``stream[:, t + 1 : t + W]``.
    begin, length = cu_seqlens[:-1].long(), cu_seqlens.diff().long()
    steps = torch.arange(table_width, device=x.device)
    stream = torch.cat((history, x[(begin[:, None] + steps).clamp(0, tokens - 1)]), dim=1)
    # Write through a flat view of the pool in token order, so where the slots of an overlapping
    # pool share rows the later checkpoint wins, as in the kernel. Skipped writes land on one
    # scratch element past the pool.
    span = 1 + sum((size - 1) * stride for size, stride in zip(state.shape, state.stride(), strict=True))
    flat = state.as_strided((span,), (1,))
    pool = torch.cat((flat, flat.new_zeros(1)))
    slot_stride, row_stride, channel_stride = state.stride()
    element = (
        torch.arange(width - 1, device=x.device)[:, None] * row_stride
        + torch.arange(channels, device=x.device) * channel_stride
    )
    for step in range(table_width):
        slot = checkpoint_slots[:, step].long()
        written = (live & (step < length) & (slot > 0))[:, None, None]
        target = torch.where(written, slot[:, None, None] * slot_stride + element, span)
        pool.index_put_((target.flatten(),), stream[:, step + 1 : step + width].flatten())
    flat.copy_(pool[:span])
    return output


__all__ = [
    "causal_conv1d",
    "causal_conv1d_decode",
    "causal_conv1d_spec_decode",
    "final_conv_state",
    "paged_causal_conv1d",
]
