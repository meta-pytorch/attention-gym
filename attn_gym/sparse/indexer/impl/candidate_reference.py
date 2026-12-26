"""Private PyTorch launcher for :func:`attn_gym.sparse.sparse_lightning_indexer`."""

import torch
import torch.nn.functional as F

from .reference import _visible_bounds, score_and_select


def _candidate_mask(candidate_indices, starts, ends, candidates):
    """Expand document-local candidate indices into a [B, T, S] mask."""
    b, t, c = candidate_indices.shape
    if c == 0 or candidates == 0:
        return torch.zeros((b, t, candidates), dtype=torch.bool, device=candidate_indices.device)
    idx = candidate_indices.to(torch.int64)
    valid = (idx >= 0) & (idx < ends - starts)
    mask = torch.zeros((b, t, candidates + 1), dtype=torch.bool, device=idx.device)
    mask.scatter_(-1, torch.where(valid, idx + starts, candidates).flatten(2), True)
    return mask[..., :candidates]


def launch(q, k, weights, candidate_indices, topk, cu_seqlens, cu_seqlens_k):
    """Score explicit candidate positions and return document-local Top-K indices."""
    starts, visible = _visible_bounds(q, k, False, 1, cu_seqlens, cu_seqlens_k, None)
    eligible = _candidate_mask(candidate_indices, starts, starts + visible, k.shape[1])
    indices = score_and_select(q, k, weights, topk, eligible, starts)
    if indices.shape[-1] < topk:
        indices = F.pad(indices, (0, topk - indices.shape[-1]), value=-1)
    ordered = indices.masked_fill(indices < 0, k.shape[1]).sort(dim=-1).values
    return ordered.masked_fill(ordered >= k.shape[1], -1).to(torch.int32)
