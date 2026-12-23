"""Fused gated delta rule implementations."""

from __future__ import annotations

from functools import partial

import torch

from attn_gym.linear._delta_rule.decode import (
    GateTransform,
    launch_recurrent_delta_rule_decode,
    launch_recurrent_delta_rule_spec_decode,
)
from attn_gym.linear._delta_rule.recurrent import (
    GateKind,
    recurrent_fwd_cuda,
    recurrent_fwd_no_state_cuda,
    recurrent_fwd_paged_cuda,
)

# Recurrent GDN is the scalar-gate specialization of the shared log2-space scan.
_gdn_recurrent_fwd_cuda = partial(recurrent_fwd_cuda, gate_kind=GateKind.SCALAR)
_gdn_recurrent_fwd_no_state_cuda = partial(recurrent_fwd_no_state_cuda, gate_kind=GateKind.SCALAR)
_gdn_recurrent_fwd_paged_cuda = partial(recurrent_fwd_paged_cuda, gate_kind=GateKind.SCALAR)


def _gdn_recurrent_decode_cuda(
    packed_qkv: torch.Tensor,
    raw_gate: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state_cache: torch.Tensor,
    state_indices: torch.Tensor,
    has_initial_state: torch.Tensor | None,
    output: torch.Tensor,
    scale: float,
    batch_invariant: bool = False,
) -> None:
    """Advance one token per sequence with GDN preprocessing fused into the step."""
    heads, value_dim, key_dim = state_cache.shape[1:]
    key_heads = (packed_qkv.shape[1] - heads * value_dim) // (2 * key_dim)
    launch_recurrent_delta_rule_decode(
        packed_qkv,
        # The shared boundary takes token-major gates; drop the vLLM-style unit token dim.
        raw_gate.select(0, 0),
        raw_beta.select(0, 0),
        A_log,
        dt_bias,
        state_cache,
        state_indices,
        output,
        gate_kind=GateKind.SCALAR,
        gate_transform=GateTransform.SOFTPLUS,
        key_heads=key_heads,
        lower_bound=0.0,
        scale=scale,
        batch_invariant=batch_invariant,
        has_initial_state=has_initial_state,
        op_name="recurrent_gdn_decode",
    )


def _gdn_recurrent_spec_decode_cuda(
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
    scale: float,
    batch_invariant: bool = False,
) -> None:
    """Verify speculative tokens and checkpoint every resulting GDN state."""
    heads, value_dim, key_dim = state_cache.shape[1:]
    key_heads = (packed_qkv.shape[1] - heads * value_dim) // (2 * key_dim)
    launch_recurrent_delta_rule_spec_decode(
        packed_qkv,
        raw_gate.select(0, 0),
        raw_beta.select(0, 0),
        A_log,
        dt_bias,
        state_cache,
        state_indices,
        cu_seqlens,
        checkpoint_slots,
        output,
        key_heads=key_heads,
        scale=scale,
        batch_invariant=batch_invariant,
        op_name="recurrent_gdn_decode",
    )


__all__ = []
