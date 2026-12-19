# SPDX-License-Identifier: BSD-3-Clause

"""KDA launchers over the v1.30 kernels, including paged recurrent state."""

from __future__ import annotations

import torch

from attn_gym.linear._delta_rule.paged_state import PagedState
from attn_gym.linear._delta_rule.wd_support import validate_warpdrive_device

from ..drivers.kda import kda_forward


def validate_available(q: torch.Tensor) -> None:
    """Validate the device contract without launching asynchronous work."""
    validate_warpdrive_device(q, "KDA")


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
    fastmath: bool = True,
    intra_chunk_dtypes: str,
    nonempty: bool = False,
    batch_invariant: bool = False,
    exact_recompute: bool = False,
    entry_states: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Launch one packed ``[1, T, H, 128]`` forward under q's CUDA device guard.

    The operands meet the checked ABI of the registered operator (``check_packed_forward``) and
    its normalized layouts; this launcher checks nothing. A final state is seeded from the
    ``state`` buffer, so ``output_final_state`` needs one.

    ``split`` enables the forgetting-horizon work table: long sequences are cut where the gate has
    saturated and each cut item rebuilds its entry state from zero over a warmup window, so it is
    approximate and only offered for calls without recurrent state. ``fastmath=False`` selects
    the non-flushing gate exponentials. ``intra_chunk_dtypes`` selects the operand precision
    (``KernelOptions``). ``nonempty`` promises that every sequence holds a token (dense
    batches), so the final state needs no seeding for empty sequences. ``batch_invariant`` skips
    piece chains and shared KDA prep; it does not forbid splitting the value dimension.
    ``exact_recompute`` keeps the plan to the kernels the backward recomputes (``kda_forward``).
    ``entry_states`` receives the piece entry states a chain backward reads (NOTE [Piece entry
    states] in ``drivers.kda``). ``out`` holds optional validated ``[T, H, V]`` output rows
    (``paged_output_rows``).
    """
    paged_state = state if isinstance(state, PagedState) else None
    with torch.cuda.device(q.device):
        output, final_state = kda_forward(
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
            fastmath=fastmath,
            intra_chunk_dtypes=intra_chunk_dtypes,
            nonempty=nonempty,
            batch_invariant=batch_invariant,
            exact_recompute=exact_recompute,
            entry_states=entry_states,
            out=out,
        )
    return output.unsqueeze(0), final_state


__all__ = ["run_forward", "validate_available"]
