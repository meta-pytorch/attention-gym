"""Private PyTorch launcher for the public ``lightning_indexer`` API."""

import math

import torch
from torch import Tensor


def score_rows(
    q: Tensor,
    k: Tensor,
    weights: Tensor,
    q_scale: Tensor | None = None,
    k_scale: Tensor | None = None,
) -> Tensor:
    """Score a tile of queries with Q/K/weights already in their accumulation dtype."""
    # Autocast would narrow the einsum result before the scales and head weights apply.
    with torch.autocast(q.device.type, enabled=False):
        if q_scale is None:
            dots = torch.einsum("...thd,...sd->...ths", q, k)
        else:
            # Native MX scales a 32-element dot, not each FP8 operand separately. The
            # product of the E8M0 factors can itself exceed FP32 before scaling the dot.
            assert k_scale is not None
            dots = q.new_zeros((*q.shape[:-1], k.shape[-2]))
            for group in range(q.shape[-1] // 32):
                channels = slice(32 * group, 32 * (group + 1))
                block = torch.einsum("...thd,...sd->...ths", q[..., channels], k[..., channels])
                factor = q_scale[..., group, None].double() * k_scale[..., None, None, :, group].double()
                dots = (block * factor + dots).float()
        dots = dots.relu_()
        weighted = dots * weights.unsqueeze(-1) if torch.is_grad_enabled() else dots.mul_(weights.unsqueeze(-1))
        return weighted.sum(-2) * (1.0 / math.sqrt(q.shape[-2] * q.shape[-1]))


@torch.no_grad()
def score_and_select(
    q: Tensor,
    k: Tensor,
    weights: Tensor,
    topk: int,
    valid: Tensor,
    start: Tensor | int = 0,
    *,
    deterministic: bool = False,
    q_scale: Tensor | None = None,
    k_scale: Tensor | None = None,
) -> Tensor:
    """Rank visible keys for each query, returning indices relative to its document start."""
    dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    q, k, weights = q.to(dtype), k.to(dtype), weights.to(dtype)
    if q_scale is None:
        scores = score_rows(q, k, weights)
    else:
        scores = q.new_empty((*q.shape[:-2], k.shape[-2]))
        # Bound the FP64 group-scale temporaries for long multi-query suffixes.
        for offset in range(0, q.shape[-3], 128):
            rows = slice(offset, offset + 128)
            scores[..., rows, :] = score_rows(
                q[..., rows, :, :], k, weights[..., rows, :], q_scale[..., rows, :, :], k_scale
            )
    scores.masked_fill_(~valid, -torch.inf)
    width = min(topk, k.shape[-2])
    if deterministic:
        ranked = scores.argsort(dim=-1, descending=True, stable=True)
        indices = ranked[..., :width].sort(dim=-1).values
    else:
        indices = scores.topk(width, dim=-1).indices
    selected = valid.expand_as(scores).gather(-1, indices)
    return torch.where(selected, indices.int() - start, -1)


def _visible_bounds(q, k, causal, compress_ratio, cu_seqlens, cu_seqlens_k, seqused_k):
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


def launch(
    q: Tensor,
    k: Tensor,
    weights: Tensor,
    topk: int,
    causal: bool,
    compress_ratio: int,
    cu_seqlens: Tensor | None = None,
    cu_seqlens_k: Tensor | None = None,
    q_scale: Tensor | None = None,
    k_scale: Tensor | None = None,
    seqused_k: Tensor | None = None,
) -> Tensor:
    """Multi-head weighted ReLU Top-K, reference implementation.

    Computes:
        Attention matrix between q and k, reduces across heads (sum of scaled relu),
        then takes topk q_i* k_j attention score positions for each q_i


    Args:
        q: [B, T, H, D]
        k: [B, S, D]
        weights: [B, T, H]
        topk: number of candidates to select per query
        causal: keep only the ``(t + 1) // compress_ratio`` leading candidates of query t
        compress_ratio: tokens summarized per candidate; ``S == T // compress_ratio``
            for nonpacked calls.
        cu_seqlens: Packed query offsets, [N + 1]; supplied together with cu_seqlens_k.
        cu_seqlens_k: Packed candidate offsets, [N + 1].
        q_scale: Optional E8M0 per-32-element scales, [B, T, H, D/32].
        k_scale: Optional E8M0 per-32-element scales, [B, S, D/32].
        seqused_k: Optional raw token counts including the current queries.

    Returns:
        [B, T, topk] INT32 tensor of selected candidate indices.
    """
    batch, queries = q.shape[:2]
    candidates = k.shape[1]
    if topk == 0 or candidates == 0:
        return torch.full((batch, queries, topk), -1, dtype=torch.int32, device=q.device)
    starts, ends = _visible_bounds(q, k, causal, compress_ratio, cu_seqlens, cu_seqlens_k, seqused_k)
    key_positions = torch.arange(candidates, device=q.device)[None, :]
    # Budget 64 MiB for the score tile, allowing one row when it exceeds the target.
    dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    k = k.to(dtype)
    bytes_per_query = max(1, batch * (q.shape[-2] + 1) * candidates * dtype.itemsize)
    if q_scale is not None:
        # Block-scaled scoring also holds per-head FP64 factors and products.
        bytes_per_query += batch * q.shape[-2] * candidates * 32
    tile_queries = max(1, (64 * 1024 * 1024) // bytes_per_query)
    output = torch.full((batch, queries, topk), -1, dtype=torch.int32, device=q.device)
    for begin in range(0, queries, tile_queries):
        rows = slice(begin, begin + tile_queries)
        valid = (key_positions >= starts[rows]) & (key_positions < ends[rows])
        indices = score_and_select(
            q[:, rows],
            k,
            weights[:, rows],
            topk,
            valid,
            starts[rows],
            q_scale=None if q_scale is None else q_scale[:, rows],
            k_scale=k_scale,
        )
        output[:, rows, : indices.shape[-1]] = indices
    return output
