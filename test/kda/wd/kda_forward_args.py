"""Positional arguments of the KDA warpdrive forward op, shared by the tests here."""

from __future__ import annotations

import torch

from attn_gym.linear.kda.validation import DEFAULT_INTRA_CHUNK_DTYPES


def warpdrive_forward_args(
    q: torch.Tensor,
    k: torch.Tensor,
    value: torch.Tensor,
    gate: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.Tensor,
    *,
    scale: float,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    split: bool = False,
    batch_invariant: bool = False,
    fastmath: bool = True,
    nonempty: bool = False,
    intra_chunk_dtypes: str = DEFAULT_INTRA_CHUNK_DTYPES,
    exact_recompute: bool = False,
    entry_rows: int = 0,
) -> tuple:
    """Positional arguments of ``attn_gym::kda_chunk_warpdrive_packed_fwd`` up to
    ``entry_rows``, which have no defaults there; these follow the launcher's (``run_forward``)."""
    return (
        q,
        k,
        value,
        gate,
        beta,
        initial_state,
        cu_seqlens,
        scale,
        split,
        batch_invariant,
        output_final_state,
        fastmath,
        nonempty,
        intra_chunk_dtypes,
        exact_recompute,
        entry_rows,
    )
