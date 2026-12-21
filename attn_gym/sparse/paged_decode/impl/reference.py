"""Eager PyTorch oracle that materializes each query's sparse and window entries."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor

if TYPE_CHECKING:
    from ..api import PagedKV


def _rows(source: PagedKV, sequence: int, positions: Tensor, heads: slice) -> tuple[Tensor, Tensor]:
    """Map sequence-local entries to physical pages and slots; retain order and duplicates."""
    page_size = source.key_cache.shape[1]
    pages = source.block_table[sequence, positions // page_size].long()
    slots = positions % page_size
    return source.key_cache[pages, slots, heads], source.value_cache[pages, slots, heads]


def paged_sparse_decode(
    query: Tensor,
    kv: PagedKV,
    indices: Tensor,
    cu_seqlens_q: Tensor,
    seqused_k: Tensor,
    topk_length: Tensor | None,
    window_kv: PagedKV | None,
    attention_sink: Tensor | None,
    *,
    index_block_size: int,
    window_size: int,
    scale: float,
) -> tuple[Tensor, Tensor]:
    """Evaluate the API's key sets in float32, or float64 for float64 inputs.

    Host reads and explicit gathers favor inspectable semantics over capture or performance.
    """
    compute_dtype = torch.promote_types(query.dtype, torch.float32)
    num_tokens, num_heads, _ = query.shape
    group = num_heads // kv.key_cache.shape[2]
    shared_window = window_kv is None
    window_source = kv if shared_window else window_kv
    out = query.new_zeros(num_tokens, num_heads, kv.value_cache.shape[-1])
    lse = torch.full((num_tokens, num_heads), float("-inf"), dtype=torch.float32, device=query.device)
    sink = None if attention_sink is None else attention_sink.to(compute_dtype)
    sparse_capacity = kv.block_table.shape[1] * kv.key_cache.shape[1]
    window_capacity = window_source.block_table.shape[1] * window_source.key_cache.shape[1]
    block_offsets = torch.arange(index_block_size, device=query.device)
    offsets = cu_seqlens_q.tolist()
    # Shared rows gather all KV heads at once. Routed rows use one physical head each.
    if indices.ndim == 2:
        indices = indices.unsqueeze(1)
    routes = indices.shape[1]
    heads_per_route = num_heads // routes
    kv_per_route = heads_per_route // group
    if topk_length is not None:
        slots = torch.arange(indices.shape[-1], device=query.device)
        if topk_length.ndim == 1:
            topk_length = topk_length[:, None].expand(-1, routes)

    for sequence, num_keys in enumerate(seqused_k.tolist()):
        start, end = offsets[sequence], offsets[sequence + 1]
        for row in range(start, end):
            position = num_keys - (end - row)
            if position < 0:
                if sink is not None:
                    lse[row] = sink
                continue
            window_start = max(position + 1 - window_size, 0)
            if shared_window:
                window_start -= window_start % index_block_size
            window_end = min(position + 1, window_capacity)
            window_positions = torch.arange(window_start, window_end, device=query.device)
            # Shared sources exclude sparse/window overlap, not duplicate sparse entries.
            limit = min(window_start, sparse_capacity) if shared_window else sparse_capacity
            block_limit = (limit + index_block_size - 1) // index_block_size
            for route in range(routes):
                heads = slice(route * heads_per_route, (route + 1) * heads_per_route)
                kv_heads = slice(route * kv_per_route, (route + 1) * kv_per_route)
                blocks = indices[row, route]
                if topk_length is not None:
                    blocks = blocks[slots < topk_length[row, route]]
                blocks = blocks.long()
                blocks = blocks[(blocks >= 0) & (blocks < block_limit)]
                entries = (blocks[:, None] * index_block_size + block_offsets).flatten()
                entries = entries[entries < limit]
                sparse_keys, sparse_values = _rows(kv, sequence, entries, kv_heads)
                window_keys, window_values = _rows(window_source, sequence, window_positions, kv_heads)
                keys = torch.cat((sparse_keys, window_keys)).to(compute_dtype)
                values = torch.cat((sparse_values, window_values)).to(compute_dtype)
                q = query[row, heads].to(compute_dtype).unflatten(0, (kv_per_route, group))
                logits = torch.einsum("jgd,njd->jgn", q, keys).flatten(0, 1) * scale
                if sink is not None:
                    logits = torch.cat((logits, sink[heads, None]), dim=1)
                if logits.shape[1] == 0:
                    continue
                row_lse = logits.logsumexp(dim=1)
                probabilities = torch.exp(logits - row_lse[:, None])[:, : keys.shape[0]]
                probs = probabilities.unflatten(0, (kv_per_route, group))
                out[row, heads] = torch.einsum("jgn,njd->jgd", probs, values).flatten(0, 1).to(out.dtype)
                lse[row, heads] = row_lse
    return out, lse
