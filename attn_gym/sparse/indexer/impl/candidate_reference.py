"""Private PyTorch launcher for :func:`attn_gym.sparse.sparse_lightning_indexer`."""

import torch
import torch.nn.functional as F

from .common import score_and_select, visible_bounds


def _candidate_mask(candidate_indices, starts, ends, candidates):
    """Expand document-local candidate indices into a [B, T, S] mask."""
    batch, queries, capacity = candidate_indices.shape
    device = candidate_indices.device
    if capacity == 0 or candidates == 0:
        return torch.zeros((batch, queries, candidates), dtype=torch.bool, device=device)
    indices = candidate_indices.to(torch.int64)
    valid = (indices >= 0) & (indices < ends - starts)
    global_positions = (indices + starts).clamp(0, candidates - 1)
    counts = torch.zeros((batch, queries, candidates), dtype=torch.int32, device=device)
    counts.scatter_add_(-1, global_positions.flatten(2), valid.flatten(2).to(torch.int32))
    return counts > 0


def _sort_and_pad(indices, topk, candidates):
    """Sort selected document-local indices ascending and move -1 padding to the end."""
    if indices.shape[-1] < topk:
        indices = F.pad(indices, (0, topk - indices.shape[-1]), value=-1)
    ordered = indices.masked_fill(indices < 0, candidates).sort(dim=-1).values
    return ordered.masked_fill(ordered >= candidates, -1).to(torch.int32)


def launch(q, k, weights, candidate_indices, topk, cu_seqlens, cu_seqlens_k):
    """Score explicit candidate positions and return document-local Top-K indices."""
    starts, ends = visible_bounds(
        q, k, causal=False, compress_ratio=1, cu_seqlens=cu_seqlens, cu_seqlens_k=cu_seqlens_k
    )
    eligible = _candidate_mask(candidate_indices, starts, ends, k.shape[1])
    selected = score_and_select(
        q, k, weights, topk, eligible, starts, deterministic=torch.are_deterministic_algorithms_enabled()
    )
    return _sort_and_pad(selected, topk, k.shape[1])
