"""Independent eager oracle for paged completed-block selection."""

import torch

from .reference import score_and_select, score_tile_size


def launch(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    weights: torch.Tensor,
    block_table: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    seqused_k: torch.Tensor,
    topk: int,
    compress_ratio: int,
    query_positions: torch.Tensor | None,
    scales: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Score visible candidates in logical block order, independently of physical pages."""
    output = torch.full((query.shape[0], topk), -1, device=query.device, dtype=torch.int32)
    if topk == 0:
        return output
    offsets = cu_seqlens_q.tolist()
    page_size = key_cache.shape[1]
    for sequence, length in enumerate(seqused_k.tolist()):
        start, end = offsets[sequence], offsets[sequence + 1]
        candidates = length // compress_ratio
        if start == end or candidates == 0:
            continue
        logical = torch.arange(candidates, device=query.device)
        pages = block_table[sequence, logical // page_size].long()
        physical = (pages, logical % page_size)
        positions = (
            torch.arange(length - (end - start), length, device=query.device)
            if query_positions is None
            else query_positions[start:end].clamp_max(length - 1)
        )
        visible = ((positions + 1) // compress_ratio).clamp(min=0, max=candidates)
        keys = key_cache[physical].to(torch.float64 if query.dtype == torch.float64 else torch.float32)
        k_scale = None if scales is None else scales[1][physical]
        tile_queries = score_tile_size(keys, query.shape[1], scaled=scales is not None)
        for begin in range(start, end, tile_queries):
            rows = slice(begin, min(begin + tile_queries, end))
            valid = logical[None, :] < visible[begin - start : rows.stop - start, None]
            selected = score_and_select(
                query[rows],
                keys,
                weights[rows],
                topk,
                valid,
                deterministic=torch.are_deterministic_algorithms_enabled(),
                q_scale=None if scales is None else scales[0][rows],
                k_scale=k_scale,
            )
            output[rows, : selected.shape[1]] = selected
        del keys, k_scale  # Release gathered pages before materializing the next sequence.
    return output
