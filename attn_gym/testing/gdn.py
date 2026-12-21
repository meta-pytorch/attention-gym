"""Deterministic inputs and eager numerical oracles for scalar-GDN tests."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

import torch
import torch.nn.functional as F

from attn_gym.linear._delta_rule.gate import gate_transform
from attn_gym.linear.gdn import chunk_gdn

from .kda import cumulative_sequence_offsets

GatePattern = Literal[
    "model_range",
    "mild",
    "softplus",
    "uniform_negative_twenty",
    "isolated_negative_twenty",
    "periodic_negative_twenty",
    "near_zero",
    "model_softplus",
]


def make_gdn_test_inputs(
    lengths: int | Sequence[int],
    *,
    batch: int = 1,
    key_heads: int = 1,
    value_heads: int = 2,
    key_dim: int = 128,
    value_dim: int | None = None,
    gate_pattern: GatePattern = "model_range",
    dtype: torch.dtype = torch.bfloat16,
    seed: int = 31,
    value_scale: float = 0.125,
    state_scale: float = 0.01,
    sigmoid_beta: bool = False,
    requires_grad: bool = False,
) -> tuple[torch.Tensor | None, ...]:
    """Create deterministic dense or packed grouped-head GDN operands and FP32 state.

    An integer ``lengths`` creates a dense ``[batch, lengths, ...]`` input and returns no
    sequence offsets. A sequence creates a batch-one packed input and returns its offsets.
    """
    generator = torch.Generator(device="cuda").manual_seed(seed)
    if isinstance(lengths, int):
        tokens = lengths
        state_batch = batch
        cu_seqlens = None
    else:
        if batch != 1:
            raise ValueError("packed GDN test inputs require batch=1")
        tokens = sum(lengths)
        state_batch = len(lengths)
        cu_seqlens = cumulative_sequence_offsets(lengths)

    value_dim = key_dim if value_dim is None else value_dim
    q_shape = (batch, tokens, key_heads, key_dim)
    value_shape = (batch, tokens, value_heads, value_dim)
    gate_shape = value_shape[:-1]
    q = F.normalize(torch.randn(q_shape, device="cuda", generator=generator), dim=-1).to(dtype)
    k = F.normalize(torch.randn(q_shape, device="cuda", generator=generator), dim=-1).to(dtype)
    value = torch.randn(value_shape, device="cuda", dtype=dtype, generator=generator).mul_(value_scale)

    match gate_pattern:
        case "model_range":
            gate = torch.empty(gate_shape, device="cuda").uniform_(math.exp(-5.0), 1.0, generator=generator).log_()
        case "mild":
            gate = torch.empty(gate_shape, device="cuda").uniform_(0.5, 1.0, generator=generator).log_()
        case "softplus":
            gate = -F.softplus(torch.randn(gate_shape, device="cuda", generator=generator))
        case "uniform_negative_twenty":
            gate = torch.full(gate_shape, -20.0, device="cuda")
        case "isolated_negative_twenty":
            gate = torch.empty(gate_shape, device="cuda").uniform_(0.5, 1.0, generator=generator).log_()
            gate[:, tokens // 2] = -20.0
        case "periodic_negative_twenty":
            gate = torch.full(gate_shape, -0.1, device="cuda")
            gate[:, 7::16] = -20.0
        case "near_zero":
            gate = torch.empty(gate_shape, device="cuda").uniform_(-1e-4, 0.0, generator=generator)
        case "model_softplus":
            raw_gate = torch.randn(gate_shape, device="cuda", generator=generator)
            a_log = torch.linspace(-0.5, 0.5, value_heads, device="cuda")
            dt_bias = torch.linspace(-0.25, 0.25, value_heads, device="cuda")
            gate = gate_transform(raw_gate, a_log, dt_bias, kind="softplus", impl="reference")
        case _:
            raise ValueError(f"Unsupported gate pattern: {gate_pattern}")

    beta = (
        torch.randn(gate_shape, device="cuda", generator=generator).sigmoid_()
        if sigmoid_beta
        else torch.rand(gate_shape, device="cuda", generator=generator)
    )
    initial_state = torch.randn(
        state_batch,
        value_heads,
        value_dim,
        key_dim,
        device="cuda",
        dtype=torch.float32,
        generator=generator,
    ).mul_(state_scale)
    tensors = (q, k, value, gate, beta, initial_state)
    return (
        *(tensor.requires_grad_(requires_grad) for tensor in tensors),
        cu_seqlens,
    )


def gdn_reference_vjp(
    operands: Sequence[torch.Tensor],
    d_output: torch.Tensor,
    *,
    precision: torch.dtype | None,
    d_final_state: torch.Tensor | None = None,
    cu_seqlens: torch.Tensor | None = None,
    scale: float | None = None,
) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
    """Run eager GDN and differentiate its output(s) against independent leaves.

    Include the entry state in ``operands`` to differentiate it. ``d_final_state`` requests
    the final state's contribution to the VJP. ``precision=None`` keeps the source dtypes.
    """
    leaves = tuple(t.detach().to(dtype=precision).requires_grad_() for t in operands)
    output, final = chunk_gdn(
        *leaves,
        cu_seqlens=cu_seqlens,
        scale=scale,
        output_final_state=d_final_state is not None,
        impl="reference",
    )
    outputs = (output,) if final is None else (output, final)
    cotangents = (d_output,) if d_final_state is None else (d_output, d_final_state)
    grads = torch.autograd.grad(outputs, leaves, tuple(d.to(t.dtype) for d, t in zip(cotangents, outputs, strict=True)))
    return outputs, grads


def device_plan_terms(rule, lengths: Sequence[int], heads_out: int) -> tuple[int, int, int]:
    """``(longest, piece, filled)`` of ``PlanRule.chain_wins`` (``drivers.plan``) for a pack of
    sequence ``lengths`` in tokens: the length-aware chain's geometry (NOTE [Length-aware pieces])
    as the device plan's work table computes it."""
    chunks = [math.ceil(length / rule.b_t) for length in lengths]
    total_chunks = math.ceil(sum(lengths) / rule.b_t)
    span = max(1, math.ceil(total_chunks / (rule.num_sm // heads_out)))
    counts = [max(1, c // span) for c in chunks]
    piece = max(math.ceil(c / count) for c, count in zip(chunks, counts))
    return max(chunks), piece, sum(counts)


def device_plan_picks_chain(rule, lengths: Sequence[int], heads_out: int) -> bool:
    """The device plan's decision on a pack of sequence ``lengths`` in tokens, on the host."""
    return bool(rule.chain_wins(*device_plan_terms(rule, lengths, heads_out), heads_out))


__all__ = ["device_plan_picks_chain", "device_plan_terms", "gdn_reference_vjp", "make_gdn_test_inputs"]
