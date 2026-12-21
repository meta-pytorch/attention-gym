"""Metadata-only sparse routing shared by gather attention and paged decode."""

from typing import NamedTuple

import torch
from torch import Tensor


class RoutingSpec(NamedTuple):
    """Canonical index rows and optional paged budgets. A single route omits the head axis."""

    indices: Tensor
    topk_length: Tensor | None
    num_routes: int


def paged_bi_sizes(
    indices: Tensor,
    index_block_size: int,
    kv: tuple[Tensor, Tensor, Tensor],
    window_kv: tuple[Tensor, Tensor, Tensor],
    *,
    allow_wide_entries: bool,
) -> tuple[int, int, int]:
    """Bound logical IDs and per-list counts independently of the number of routes."""
    capacity = kv[2].shape[1] * kv[0].shape[1]
    window_capacity = window_kv[2].shape[1] * window_kv[0].shape[1]
    if not allow_wide_entries and max(capacity, window_capacity) >= 2**31:
        raise ValueError("backend='cute' batch_invariant paged_sparse_decode needs block-table capacities < 2**31.")
    # Repeated blocks count separately, even for a small cache.
    expanded_width = indices.shape[-1] * index_block_size
    if expanded_width >= 2**31:
        raise ValueError("batch-invariant paged decode: topk * index_block_size must fit in int32.")
    return capacity, window_capacity, expanded_width


def routing_spec(query: Tensor, kv_heads: int, indices: Tensor, topk_length: Tensor | None = None) -> RoutingSpec:
    """Infer the routing axis from rank, never from the contents or strides of a list."""
    if query.ndim == 4:
        name = "kv_indices"
        layout = "[B, T, K] or [B, Hkv, T, K]"
        shared = (query.shape[0], query.shape[2])
    else:
        name = "indices"
        layout = "[N, K] or [N, Hkv, K]"
        shared = (query.shape[0],)
    if not isinstance(indices, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor.")
    if indices.shape[:-1] == shared:
        num_routes = 1
    elif indices.shape[:-1] == (shared[0], kv_heads, *shared[1:]):
        num_routes = kv_heads
    else:
        raise ValueError(
            f"{name} must have shape {layout} with Hkv={kv_heads} and shared row shape {list(shared)}, "
            f"got {list(indices.shape)}. Independent query-head routes within a KV group are not supported."
        )
    if topk_length is not None:
        if not isinstance(topk_length, Tensor):
            raise TypeError("topk_length must be a torch.Tensor.")
        if topk_length.dtype != torch.int32:
            raise TypeError(f"topk_length must be int32, got {topk_length.dtype}.")
        if topk_length.device != query.device:
            raise ValueError("topk_length must be on the same device as query.")
        if not topk_length.is_contiguous():
            raise ValueError("topk_length must be contiguous.")
        if topk_length.shape != shared and topk_length.shape != indices.shape[:-1]:
            raise ValueError(f"topk_length must have shape {list(shared)} or match {name}.shape[:-1].")
    if num_routes == 1 and indices.ndim == query.ndim:
        indices = indices.squeeze(1)
        if topk_length is not None and topk_length.ndim == query.ndim - 1:
            topk_length = topk_length.squeeze(1)
    return RoutingSpec(indices, topk_length, num_routes)
