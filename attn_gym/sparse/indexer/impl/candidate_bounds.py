"""Visibility bounds shared by the reference indexer launchers."""

import torch


def visible_bounds(q, k, causal, compress_ratio, cu_seqlens, cu_seqlens_k, seqused_k):
    """Return visible candidate start and end offsets for each query, [T, 1]."""
    device = q.device
    positions = torch.arange(q.shape[1], device=device, dtype=torch.int32)
    if cu_seqlens is None:
        starts = torch.zeros_like(positions)
        counts = (positions + 1) // compress_ratio if causal else torch.full_like(positions, k.shape[1])
        counts = counts.clamp_max(k.shape[1])
        return starts[:, None], (starts + counts)[:, None]
    documents = torch.searchsorted(cu_seqlens[1:], positions, right=True)
    starts = cu_seqlens_k.index_select(0, documents)
    ends = cu_seqlens_k.index_select(0, (documents + 1).clamp_max(cu_seqlens_k.shape[0] - 1))
    capacity = (ends.clamp_max(k.shape[1]) - starts).clamp_min(0)
    local = positions - cu_seqlens.index_select(0, documents)
    if seqused_k is not None:
        documents = documents.clamp_max(cu_seqlens.shape[0] - 2)
        used = seqused_k.index_select(0, documents)
        local += used - (cu_seqlens.index_select(0, documents + 1) - cu_seqlens.index_select(0, documents))
        capacity = torch.minimum(capacity, (used // compress_ratio).clamp_min(0))
    counts = torch.minimum((local + 1) // compress_ratio, capacity).clamp_min(0) if causal else capacity
    return starts[:, None], (starts + counts)[:, None]
