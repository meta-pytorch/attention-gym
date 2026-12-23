# SPDX-License-Identifier: BSD-3-Clause

"""Torch launcher for the scalar-GDN warpdrive backward."""

from __future__ import annotations

import torch

from attn_gym._backends.device import initialized_cuda_device
from attn_gym.linear._delta_rule.validation import resolve_scale
from attn_gym.linear._delta_rule.warpdrive.drivers.gdn import gdn_backward


def chunk_gdn_bwd_warpdrive_packed(
    q: torch.Tensor,
    k: torch.Tensor,
    value: torch.Tensor,
    gate: torch.Tensor,
    beta: torch.Tensor,
    d_output: torch.Tensor,
    cu_seqlens: torch.Tensor,
    initial_state: torch.Tensor | None = None,
    d_final_state: torch.Tensor | None = None,
    *,
    scale: float | None = None,
    split: bool = False,
    batch_invariant: bool = False,
    entry_states: torch.Tensor | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
]:
    """Run checkpoint recompute followed by scalar-GDN backward.

    Few (sequence, head) tiles run as an exact piece chain when it pays. ``split`` enables
    the approximate forgetting-horizon work table instead and requires a no-state call.
    ``batch_invariant`` instead scans whole sequences regardless of the other sequences packed.
    ``entry_states`` is the buffer the forward was given (``gdn_forward``).
    ``dgate`` is zero past ``cu_seqlens[-1]``; the other token gradients are unspecified there.
    """
    if split and (initial_state is not None or d_final_state is not None):
        raise ValueError("the split backward schedule requires a no-state call")
    if split and batch_invariant:
        raise ValueError("batch_invariant excludes the split schedules")
    scale = resolve_scale(scale, q.shape[-1])
    if d_output.dtype != q.dtype:
        raise TypeError(f"d_output must use q.dtype ({q.dtype}), got {d_output.dtype}")
    if not q.is_cuda:
        raise ValueError("q must be a CUDA tensor")
    with initialized_cuda_device(q):
        key_heads, heads = q.shape[2], value.shape[2]
        if k.shape != q.shape or heads % key_heads:
            raise ValueError("k must match q and value heads must be divisible by query heads")
        *gradients, d_initial_state = gdn_backward(
            q.select(0, 0),
            k.select(0, 0),
            value.select(0, 0),
            gate.select(0, 0),
            beta.select(0, 0),
            d_output.select(0, 0),
            cu_seqlens,
            scale=scale,
            initial_state=initial_state,
            d_final_state=d_final_state,
            split=split,
            batch_invariant=batch_invariant,
            entry_states=entry_states,
        )
        return (*(gradient.unsqueeze(0) for gradient in gradients), d_initial_state)


__all__ = ["chunk_gdn_bwd_warpdrive_packed"]
