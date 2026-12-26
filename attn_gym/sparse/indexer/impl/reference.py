"""Private PyTorch launcher for the public ``lightning_indexer`` API."""

import math

import torch
import torch.nn.functional as F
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
    return_scores: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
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
    indices = torch.where(selected, indices.int() - start, -1)
    return (indices, scores) if return_scores else indices


def _visible_bounds(q, k, causal, compress_ratio, cu_seqlens, cu_seqlens_k, seqused_k):
    """Return visible candidate start and count for each query, [B, T, 1]."""
    batch, queries = q.shape[:2]
    device = q.device
    if cu_seqlens is None:
        starts = torch.zeros((batch, queries, 1), dtype=torch.int32, device=device)
        if seqused_k is not None:
            raise ValueError("seqused_k requires packed cu_seqlens and cu_seqlens_k.")
        if causal:
            counts = (torch.arange(1, queries + 1, device=device) // compress_ratio).clamp_max(k.shape[1])
        else:
            counts = torch.full((queries,), k.shape[1], device=device)
        return starts, counts.view(1, queries, 1).expand(batch, -1, -1)
    positions = torch.arange(queries, device=device)
    num_documents = cu_seqlens.shape[0] - 1
    documents = torch.searchsorted(cu_seqlens[1:], positions, right=True)
    active = documents < num_documents
    documents = documents.clamp_max(num_documents - 1)
    starts = cu_seqlens_k.index_select(0, documents)
    capacity = (cu_seqlens_k.index_select(0, documents + 1) - starts).clamp_min(0).to(torch.int64)
    capacity = torch.minimum(capacity, (k.shape[1] - starts).clamp_min(0).to(torch.int64))
    local = positions - cu_seqlens.index_select(0, documents)
    if seqused_k is not None:
        used = seqused_k.index_select(0, documents)
        lengths = cu_seqlens.index_select(0, documents + 1) - cu_seqlens.index_select(0, documents)
        local = local + used - lengths
        capacity = torch.minimum(capacity, (used // compress_ratio).clamp_min(0))
    starts = torch.where(active, starts, 0)
    capacity = torch.where(active, capacity, 0)
    counts = torch.minimum((local + 1) // compress_ratio, capacity).clamp_min(0) if causal else capacity
    return starts.view(1, queries, 1), counts.view(1, queries, 1)


def _candidate_indices(masked_scores, starts, visible_counts, candidate_topk_blocks, index_block_size, causal):
    """Return visible positions of the selected candidate blocks, padded to capacity."""
    batch, queries, candidates = masked_scores.shape
    device = masked_scores.device
    bs = index_block_size
    num_blocks = (candidates + bs - 1) // bs
    block_ids = ((torch.arange(candidates, device=device).view(1, 1, candidates) - starts) // bs).clamp(
        0, num_blocks - 1
    )
    block_scores = masked_scores.new_full((batch, queries, num_blocks), float("-inf"))
    block_scores.scatter_reduce_(-1, block_ids, masked_scores, reduce="amax", include_self=True)
    if causal:
        last_block = ((visible_counts - 1).clamp_min(0) // bs).clamp(max=num_blocks - 1)
        pinned = torch.zeros((batch, queries, num_blocks), dtype=torch.bool, device=device).scatter_(
            -1, last_block, visible_counts > 0
        )
        block_scores = block_scores.masked_fill(pinned, float("inf"))
    top_values, top_indices = block_scores.topk(min(candidate_topk_blocks, num_blocks), dim=-1)
    sort_key = torch.where(top_values > float("-inf"), top_indices, torch.full_like(top_indices, num_blocks))
    ordered = sort_key.sort(dim=-1).values
    blocks = torch.where(ordered < num_blocks, ordered, torch.full_like(ordered, -1))
    blocks = F.pad(blocks, (0, candidate_topk_blocks - ordered.shape[-1]), value=-1)
    offsets = torch.arange(bs, device=device)
    local = blocks.unsqueeze(-1) * bs + offsets
    valid = (blocks.unsqueeze(-1) >= 0) & (local < visible_counts.unsqueeze(-1))
    return torch.where(valid, local, torch.full_like(local, -1)).to(torch.int32).flatten(-2)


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
    candidate_topk_blocks: int | None = None,
    index_block_size: int = 8,
) -> Tensor | tuple[Tensor, Tensor]:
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
        candidate_topk_blocks: Optional candidate-block capacity.
        index_block_size: Candidate positions covered by one candidate block.

    Returns:
        [B, T, topk] INT32 tensor, or a plain tuple ``(indices, candidate_indices)``.
    """
    batch, queries = q.shape[:2]
    candidates = k.shape[1]
    candidate_width = None if candidate_topk_blocks is None else candidate_topk_blocks * index_block_size
    if topk == 0 and candidate_width is None or candidates == 0:
        output = torch.full((batch, queries, topk), -1, dtype=torch.int32, device=q.device)
        if candidate_width is None:
            return output
        return output, torch.full((batch, queries, candidate_width), -1, dtype=torch.int32, device=q.device)
    starts, visible_counts = _visible_bounds(q, k, causal, compress_ratio, cu_seqlens, cu_seqlens_k, seqused_k)
    ends = starts + visible_counts
    key_positions = torch.arange(candidates, device=q.device)[None, :]
    # Budget 64 MiB for the score tile, allowing one row when it exceeds the target.
    dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    k = k.to(dtype)
    bytes_per_query = max(1, batch * (q.shape[-2] + 1) * candidates * dtype.itemsize)
    if q_scale is not None:
        bytes_per_query += batch * q.shape[-2] * candidates * 32
    tile_queries = max(1, (64 * 1024 * 1024) // bytes_per_query)
    output = torch.full((batch, queries, topk), -1, dtype=torch.int32, device=q.device)
    candidate_output = None
    if candidate_width is not None:
        candidate_output = torch.full((batch, queries, candidate_width), -1, dtype=torch.int32, device=q.device)
    for begin in range(0, queries, tile_queries):
        rows = slice(begin, begin + tile_queries)
        tile_starts = starts[:, rows]
        tile_valid = (key_positions >= tile_starts) & (key_positions < ends[:, rows])
        tile_scale = None if q_scale is None else q_scale[:, rows]
        result = score_and_select(
            q[:, rows],
            k,
            weights[:, rows],
            topk,
            tile_valid,
            tile_starts,
            q_scale=tile_scale,
            k_scale=k_scale,
            return_scores=candidate_output is not None,
        )
        if candidate_output is None:
            indices = result
        else:
            indices, masked_scores = result
            candidate_output[:, rows, :] = _candidate_indices(
                masked_scores, tile_starts, visible_counts[:, rows], candidate_topk_blocks, index_block_size, causal
            )
        output[:, rows, : indices.shape[-1]] = indices
    return output if candidate_output is None else (output, candidate_output)
