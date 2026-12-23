# SPDX-License-Identifier: BSD-3-Clause

"""Torch launcher for the KDA warpdrive forward, including paged recurrent state."""

from __future__ import annotations

import torch

from attn_gym._backends.arch import (
    SM100_KERNELS_REQUIREMENT,
    device_runs_sm100_kernels,
)
from attn_gym._backends.device import on_tensor_device
from attn_gym.linear._delta_rule.paged_state import PagedState

from ..drivers.kda import kda_forward


def validate_available(q: torch.Tensor) -> None:
    """Validate the device contract without launching asynchronous work."""
    if not q.is_cuda:
        raise ValueError("the warpdrive KDA backend requires CUDA tensors")
    if not device_runs_sm100_kernels(q.device):
        raise ValueError(f"the warpdrive KDA backend requires {SM100_KERNELS_REQUIREMENT}")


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
    fastmath: bool = True,
    intra_chunk_dtypes: str,
    nonempty: bool = False,
    batch_invariant: bool = False,
    exact_recompute: bool = False,
    device_plan: bool = False,
    entry_states: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Launch one packed forward of operands the registered operator checked
    (``check_packed_forward``) and normalized.

    ``split`` enables the forgetting-horizon work table: long sequences are cut where the gate has
    saturated and each cut item rebuilds its entry state from zero over a warmup window, so it is
    approximate and only offered for calls without recurrent state. ``fastmath=False`` selects
    the non-flushing gate exponentials. ``intra_chunk_dtypes`` selects the operand precision
    (``KernelOptions``). ``nonempty`` promises that every sequence holds a token (dense
    batches), so the final state needs no seeding for empty sequences. ``batch_invariant`` skips
    piece chains and shared KDA prep; it does not forbid splitting the value dimension.
    ``exact_recompute`` keeps the plan to the kernels the backward recomputes (``kda_forward``).
    ``device_plan`` lets a captured forward choose from replayed lengths unless recomputing exactly.
    ``entry_states`` receives the piece entry states a chain backward reads (NOTE [Piece entry
    states] in ``drivers.kda``). ``out`` holds optional validated ``[T, H, V]`` output rows
    (``paged_output_rows``), returned as given instead of the ``[1, T, H, V]`` output.
    """
    paged_state = state if isinstance(state, PagedState) else None
    initial_state = paged_state.cache if paged_state is not None else state
    with on_tensor_device(q):
        output, final_state = kda_forward(
            q.select(0, 0),
            k.select(0, 0),
            value.select(0, 0),
            gate.select(0, 0),
            beta.select(0, 0),
            cu_seqlens,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            split=split,
            state_indices=None if paged_state is None else paged_state.indices,
            has_initial_state=None if paged_state is None else paged_state.byte_mask,
            state_checkpoints=None if paged_state is None else paged_state.checkpoints,
            commit_boundary=paged_state is not None and paged_state.commit_boundary,
            fastmath=fastmath,
            intra_chunk_dtypes=intra_chunk_dtypes,
            nonempty=nonempty,
            batch_invariant=batch_invariant,
            exact_recompute=exact_recompute,
            device_plan=device_plan,
            entry_states=entry_states,
            out=out,
        )
    return (output.unsqueeze(0) if out is None else out), final_state


__all__ = ["run_forward", "validate_available"]
