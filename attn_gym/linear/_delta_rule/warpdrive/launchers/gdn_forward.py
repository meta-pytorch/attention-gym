# SPDX-License-Identifier: BSD-3-Clause

"""Torch launcher for the scalar-GDN warpdrive forward."""

from __future__ import annotations

import torch

from attn_gym._backends.arch import (
    SM100_KERNELS_REQUIREMENT,
    device_runs_sm100_kernels,
)
from attn_gym.linear._delta_rule.paged_state import PagedState
from attn_gym.linear._delta_rule.warpdrive.drivers.gdn import gdn_forward


def validate_available(q: torch.Tensor) -> None:
    """Validate the scalar-GDN device contract without launching work."""
    if not q.is_cuda:
        raise ValueError("the warpdrive GDN backend requires CUDA tensors")
    if not device_runs_sm100_kernels(q.device):
        raise ValueError(f"the warpdrive GDN backend requires {SM100_KERNELS_REQUIREMENT}")


def run_forward_on_current_device(
    q: torch.Tensor,
    k: torch.Tensor,
    value: torch.Tensor,
    gate: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.Tensor,
    state: torch.Tensor | PagedState | None,
    *,
    scale: float,
    output_final_state: bool,
    split: bool = False,
    batch_invariant: bool = False,
    device_plan: bool = False,
    entry_states: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Launch one packed scalar-GDN forward of operands the registered operator checked
    (``check_packed_forward``) and normalized.

    A ``PagedState`` is advanced in place and produces no separate final state. ``split``
    enables the approximate forgetting-horizon work table (see ``work_tables.py``)
    and is available only without recurrent state. ``batch_invariant`` instead scans whole
    sequences; value tiles may split without changing a sequence's bits. ``device_plan`` lets a
    CUDA-graph capture choose the plan from the replayed lengths. ``entry_states``
    receives the piece states a chain backward reads (``gdn_forward``). ``out`` holds optional
    validated ``[T, H, V]`` output rows (``paged_output_rows``).
    """
    paged_state = state if isinstance(state, PagedState) else None
    initial_state = paged_state.cache if paged_state is not None else state
    output, final_state = gdn_forward(
        q[0],
        k[0],
        value[0],
        gate[0],
        beta[0],
        cu_seqlens,
        scale=scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
        split=split,
        state_indices=None if paged_state is None else paged_state.indices,
        has_initial_state=None if paged_state is None else paged_state.byte_mask,
        state_checkpoints=None if paged_state is None else paged_state.checkpoints,
        commit_boundary=paged_state is not None and paged_state.commit_boundary,
        batch_invariant=batch_invariant,
        device_plan=device_plan,
        entry_states=entry_states,
        out=out,
    )
    return output.unsqueeze(0), final_state


def run_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    value: torch.Tensor,
    gate: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.Tensor,
    state: torch.Tensor | PagedState | None,
    *,
    scale: float,
    output_final_state: bool,
    split: bool = False,
    batch_invariant: bool = False,
    device_plan: bool = False,
    entry_states: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Launch under the input tensor's CUDA device guard."""
    with torch.cuda.device(q.device):
        return run_forward_on_current_device(
            q,
            k,
            value,
            gate,
            beta,
            cu_seqlens,
            state,
            scale=scale,
            output_final_state=output_final_state,
            split=split,
            batch_invariant=batch_invariant,
            device_plan=device_plan,
            entry_states=entry_states,
            out=out,
        )


__all__ = ["run_forward", "validate_available"]
