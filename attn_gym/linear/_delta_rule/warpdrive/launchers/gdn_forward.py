# SPDX-License-Identifier: BSD-3-Clause

"""Torch launcher for the scalar-GDN warpdrive forward."""

from __future__ import annotations

import torch

from attn_gym.linear._delta_rule.paged_state import PagedState
from attn_gym.linear._delta_rule.warpdrive.drivers.gdn import gdn_forward
from attn_gym.linear._delta_rule.wd_support import validate_warpdrive_device


def validate_available(q: torch.Tensor) -> None:
    """Validate the scalar-GDN device contract without launching work."""
    validate_warpdrive_device(q, "GDN")


def run_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    value: torch.Tensor,
    gate: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.Tensor,
    state: torch.Tensor | PagedState | None,
    *,
    scale: float | None,
    output_final_state: bool,
    split: bool = False,
    batch_invariant: bool = False,
    entry_states: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Launch one packed ``[1, T, H, D]`` scalar-GDN forward under q's CUDA device guard.

    The operands meet the checked ABI of the registered operator (``check_packed_forward``) and
    its normalized layouts; this launcher checks nothing. A ``PagedState`` is advanced in place
    and produces no separate final state. ``split`` enables the approximate forgetting-horizon
    work table (see ``work_tables.py``) and is available only without recurrent state.
    ``batch_invariant`` instead scans whole sequences; value tiles may split without changing a
    sequence's bits. ``entry_states`` receives the piece states a chain backward reads
    (``gdn_forward``). ``out`` holds optional validated ``[T, H, V]`` output rows
    (``paged_output_rows``).
    """
    paged_state = state if isinstance(state, PagedState) else None
    with torch.cuda.device(q.device):
        output, final_state = gdn_forward(
            q.squeeze(0),
            k.squeeze(0),
            value.squeeze(0),
            gate.squeeze(0),
            beta.squeeze(0),
            cu_seqlens,
            scale=q.shape[-1] ** -0.5 if scale is None else scale,
            initial_state=state if paged_state is None else paged_state.cache,
            output_final_state=output_final_state,
            split=split,
            state_indices=None if paged_state is None else paged_state.indices,
            has_initial_state=None if paged_state is None else paged_state.byte_mask,
            state_checkpoints=None if paged_state is None else paged_state.checkpoints,
            batch_invariant=batch_invariant,
            entry_states=entry_states,
            out=out,
        )
    return output.unsqueeze(0), final_state


__all__ = ["run_forward", "validate_available"]
