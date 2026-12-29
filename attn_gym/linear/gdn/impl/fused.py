"""Fused gated delta rule implementations."""

from __future__ import annotations

from functools import partial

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


__all__ = []
