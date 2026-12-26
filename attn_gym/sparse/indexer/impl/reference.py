"""Private PyTorch launcher for the public ``lightning_indexer`` API."""

import math

import torch
from torch import Tensor

from .candidate_bounds import visible_bounds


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


def _candidate_indices(masked_scores, starts, ends, candidate_topk_blocks, index_block_size, causal):
    """Return visible positions of the selected candidate blocks, padded to capacity."""
    device, candidates = masked_scores.device, masked_scores.shape[-1]
    starts = starts.unsqueeze(0).expand(masked_scores.shape[0], -1, -1)
    ends = ends.unsqueeze(0).expand(masked_scores.shape[0], -1, -1)
    visible_counts = ends - starts
    num_blocks = (candidates + index_block_size - 1) // index_block_size
    block_ids = ((torch.arange(candidates, device=device) - starts) // index_block_size).clamp(0, num_blocks - 1)
    width = max(num_blocks, candidate_topk_blocks)
    block_scores = masked_scores.new_full((*masked_scores.shape[:-1], width), float("-inf"))
    block_scores.scatter_reduce_(-1, block_ids, masked_scores, reduce="amax", include_self=True)
    if causal:
        last_block = ((visible_counts - 1).clamp_min(0) // index_block_size).clamp(max=num_blocks - 1)
        block_scores.scatter_(-1, last_block, float("inf"))
    top_values, blocks = block_scores.topk(candidate_topk_blocks, dim=-1)
    blocks = torch.where(top_values > float("-inf"), blocks, num_blocks).sort(dim=-1).values
    local = blocks.unsqueeze(-1) * index_block_size + torch.arange(index_block_size, device=device)
    valid = (blocks.unsqueeze(-1) < num_blocks) & (local < visible_counts.unsqueeze(-1))
    return torch.where(valid, local, -1).to(torch.int32).flatten(-2)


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
    output = torch.full((batch, queries, topk), -1, dtype=torch.int32, device=q.device)
    candidate_output = None
    if candidate_width is not None:
        candidate_output = output.new_full((batch, queries, candidate_width), -1)
    if candidates == 0 or (topk == 0 and candidate_output is None):
        return (output, candidate_output) if candidate_output is not None else output
    starts, ends = visible_bounds(q, k, causal, compress_ratio, cu_seqlens, cu_seqlens_k, seqused_k)
    key_positions = torch.arange(candidates, device=q.device)[None, :]
    # Budget 64 MiB for the score tile, allowing one row when it exceeds the target.
    dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    k = k.to(dtype)
    bytes_per_query = max(1, batch * (q.shape[-2] + 1) * candidates * dtype.itemsize)
    if q_scale is not None:
        # Block-scaled scoring also holds per-head FP64 factors and products.
        bytes_per_query += batch * q.shape[-2] * candidates * 32
    tile_queries = max(1, (64 * 1024 * 1024) // bytes_per_query)
    for begin in range(0, queries, tile_queries):
        rows = slice(begin, begin + tile_queries)
        valid = (key_positions >= starts[rows]) & (key_positions < ends[rows])
        indices, masked_scores = score_and_select(
            q[:, rows],
            k,
            weights[:, rows],
            topk,
            valid,
            starts[rows],
            q_scale=None if q_scale is None else q_scale[:, rows],
            k_scale=k_scale,
            return_scores=True,
        )
        if candidate_output is not None:
            candidate_output[:, rows, :] = _candidate_indices(
                masked_scores, starts[rows], ends[rows], candidate_topk_blocks, index_block_size, causal
            )
        output[:, rows, : indices.shape[-1]] = indices
    return output if candidate_output is None else (output, candidate_output)
