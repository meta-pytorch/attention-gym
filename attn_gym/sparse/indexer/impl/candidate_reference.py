"""Private PyTorch launcher for :func:`attn_gym.sparse.sparse_lightning_indexer`."""

import torch
import torch.nn.functional as F

from .reference import score_and_select


def _document_bounds(q, k, cu_seqlens, cu_seqlens_k):
    """Return each query row's candidate-pool interval (start, end), [B, T, 1]."""
    batch, queries = q.shape[:2]
    starts = torch.zeros((batch, queries, 1), dtype=torch.int32, device=q.device)
    ends = starts + k.shape[1]
    if cu_seqlens is not None:
        positions = torch.arange(queries, device=q.device)
        num_documents = cu_seqlens.shape[0] - 1
        documents = torch.searchsorted(cu_seqlens[1:], positions, right=True)
        active = documents < num_documents
        documents = documents.clamp_max(num_documents - 1)
        starts = torch.where(active, cu_seqlens_k.index_select(0, documents), 0)
        ends = torch.where(active, cu_seqlens_k.index_select(0, documents + 1), 0)
        starts, ends = starts.view(1, queries, 1), ends.view(1, queries, 1)
    return starts, ends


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
    candidates = k.shape[1]
    starts, ends = _document_bounds(q, k, cu_seqlens, cu_seqlens_k)
    eligible = _candidate_mask(candidate_indices, starts, ends, candidates)
    return _sort_and_pad(score_and_select(q, k, weights, topk, eligible, starts), topk, candidates)
