"""Dispatch GDN decode on real tensors inside the mutable operator boundary."""

import torch

from attn_gym.linear._delta_rule.decode_dispatch import dispatch_decode_cuda


def decode_cuda(
    packed_qkv: torch.Tensor,
    raw_gate: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state_cache: torch.Tensor,
    state_indices: torch.Tensor,
    has_initial_state: torch.Tensor | None,
    out: torch.Tensor,
    scale: float,
    batch_invariant: bool = False,
    backend: str = "auto",
    cu_seqlens: torch.Tensor | None = None,
    checkpoint_slots: torch.Tensor | None = None,
) -> None:
    dispatch_decode_cuda(
        packed_qkv,
        raw_gate,
        raw_beta,
        A_log,
        dt_bias,
        state_cache,
        state_indices,
        has_initial_state,
        out,
        scalar_gate=True,
        use_lower_bound=False,
        lower_bound=0.0,
        scale=scale,
        batch_invariant=batch_invariant,
        backend=backend,
        cu_seqlens=cu_seqlens,
        checkpoint_slots=checkpoint_slots,
        op_name="recurrent_gdn_decode",
    )
