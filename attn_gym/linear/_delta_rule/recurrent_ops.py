"""Torch-only contracts shared by the KDA and GDN recurrent scan operators.

Each family defines its own ``attn_gym::<family>_recurrent_fwd{,_no_state,_paged}`` schemas and
registers these fakes for them; the CUDA adapters live beside the Triton scan in
:mod:`attn_gym.linear._delta_rule.recurrent`.
"""

from __future__ import annotations

import torch

from attn_gym.linear._delta_rule.validation import validate_paged_state
from attn_gym.linear.types import Impl


def validate_recurrent_state_mode(
    q: torch.Tensor,
    v: torch.Tensor,
    initial_state: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    state_indices: torch.Tensor | None,
    has_initial_state: torch.Tensor | None,
    *,
    output_final_state: bool,
    impl: Impl,
) -> None:
    """Validate the paged mode of a recurrent call, which ``state_indices`` selects.

    Paged mode reads ``initial_state`` as the mutable ``[slots, H, V, K]`` pool that only the
    fused scan advances in place, so it returns no final state.
    """
    if state_indices is None:
        if has_initial_state is not None:
            raise ValueError("has_initial_state requires state_indices")
        return
    if initial_state is None:
        raise ValueError("state_indices requires initial_state as the paged state pool")
    if output_final_state:
        raise ValueError("state_indices advances the pool in place; drop output_final_state")
    validate_paged_state(q, v, initial_state, cu_seqlens, state_indices, has_initial_state)
    if impl is not Impl.FUSED:
        raise ValueError("state_indices requires impl='fused'")


def recurrent_fwd_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gate: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    scale: float,
    autotune: bool,
    batch_invariant: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    del k, gate, beta, initial_state, scale, autotune, batch_invariant
    num_sequences = q.shape[0] if cu_seqlens is None else cu_seqlens.shape[0] - 1
    # The state carries one [V, K] slab per value head; grouped callers have v.shape[2] > HK.
    final_state = q.new_empty(
        num_sequences, v.shape[2], v.shape[-1], q.shape[3], dtype=torch.float32
    )
    return torch.empty_like(v, dtype=q.dtype), final_state


def recurrent_fwd_no_state_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gate: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    scale: float,
    autotune: bool,
    batch_invariant: bool,
) -> torch.Tensor:
    del k, gate, beta, initial_state, cu_seqlens, scale, autotune, batch_invariant
    return torch.empty_like(v, dtype=q.dtype)


def recurrent_fwd_paged_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gate: torch.Tensor,
    beta: torch.Tensor,
    state_cache: torch.Tensor,
    state_indices: torch.Tensor,
    has_initial_state: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    scale: float,
    batch_invariant: bool,
    checkpoint_states: torch.Tensor | None = None,
    checkpoint_positions: torch.Tensor | None = None,
    checkpoint_slots: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fake a paged scan; a schema may omit the trailing flattened checkpoints."""
    del k, gate, beta, state_cache, state_indices, has_initial_state, cu_seqlens, scale
    del batch_invariant, checkpoint_states, checkpoint_positions, checkpoint_slots
    return torch.empty_like(v, dtype=q.dtype)


__all__ = [
    "recurrent_fwd_fake",
    "recurrent_fwd_no_state_fake",
    "recurrent_fwd_paged_fake",
    "validate_recurrent_state_mode",
]
