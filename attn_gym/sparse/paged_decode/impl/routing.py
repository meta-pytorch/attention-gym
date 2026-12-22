"""Fused ``paged_sparse_decode`` backend selection from tensor metadata.

Importing this module never imports CuTeDSL: ``ops.py`` loads :mod:`.warpdrive`, which needs
``cutlass``, only after these checks choose it, so installs without CuTeDSL run Triton.
"""

from __future__ import annotations

import importlib

import torch

from attn_gym._backends.arch import device_runs_sm100_kernels
from attn_gym.sparse._warpdrive_routing import INT32_LIMIT, TILE_K, TILE_M, tile_hq_for

TRITON_TILE_ELEMENTS = 64 * 256
# Automatic-selection thresholds where Triton can also run, from GB300 measurements; see
# auto_selects_warpdrive.
MIN_D512_KEYS = 64  # selected entries plus window per row
MIN_D512_WORK = 8192  # query rows x keys per row
MIN_D128_TILE_ENTRIES = 2048  # selected entries per row on Triton's query-tile path


def triton_unsupported_reason(
    query: torch.Tensor, value_cache: torch.Tensor, kv_heads: int, *, register_tile: bool = True
) -> str | None:
    """Return why the Triton kernel cannot run these inputs, or None when it can.

    The kernel keeps ``padded_group x max(head_dim, head_dim_v)`` query elements per KV head in
    registers, where ``padded_group`` is the head group rounded up to a power of two of at
    least 16. ``register_tile=False`` skips that limit for the batch-invariant kernel.
    """
    if query.dtype not in (torch.float16, torch.bfloat16):
        return f"needs float16 or bfloat16 inputs, got {query.dtype}"
    head_dim, head_dim_v = query.shape[-1], value_cache.shape[-1]
    for name, dim in (("head_dim", head_dim), ("head_dim_v", head_dim_v)):
        if dim < 16 or dim & (dim - 1):
            return f"needs {name} to be a power of two of at least 16, got {dim}"
    if kv_heads > 65535:
        return f"requires kv_heads <= 65535 for CUDA grid Y/Z limits, got {kv_heads}"
    group = query.shape[1] // kv_heads
    width = max(head_dim, head_dim_v)
    if register_tile and max(16, 1 << (group - 1).bit_length()) * width > TRITON_TILE_ELEMENTS:
        return (
            f"keeps {group} query heads per KV head of width {width} in registers, which exceeds its 16K-element tile"
        )
    if not register_tile and kv_heads * ((group + 15) // 16) > 65535:
        return (
            f"requires at most 65535 batch-invariant head tiles for CUDA grid Z, got {kv_heads * ((group + 15) // 16)}"
        )
    return None


def _aligned(tensor: torch.Tensor) -> bool:
    """16-byte rows: a 16-byte base and outer strides in multiples of 8 bf16 elements."""
    return (
        tensor.data_ptr() % 16 == 0
        and tensor.stride(-1) == 1
        and all(stride % 8 == 0 for size, stride in zip(tensor.shape[:-1], tensor.stride()[:-1]) if size > 1)
    )


def warpdrive_unsupported_reason(
    query: torch.Tensor,
    kv: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    indices: torch.Tensor,
    window_kv: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
    index_block_size: int,
) -> str | None:
    """Return why the warpdrive kernel cannot run these inputs, or None when it can.

    ``window_kv`` is the separate window source, or None when shared.
    """
    key, value, _ = kv
    if not query.is_cuda or not device_runs_sm100_kernels(query.device):
        return "needs an SM100-family GPU"
    if query.dtype != torch.bfloat16:
        return f"needs bfloat16 inputs, got {query.dtype}"
    head_dim, head_dim_v = query.shape[-1], value.shape[-1]
    if head_dim % TILE_K or head_dim > 576 or head_dim_v % TILE_K or head_dim_v > min(head_dim, 512):
        return f"needs head_dim a multiple of 64 up to 576 and head_dim_v <= min(head_dim, 512), got {head_dim}/{head_dim_v}"
    group = query.shape[1] // key.shape[2]
    if key.shape[2] * -(-group // tile_hq_for(group)) > 65535:
        return "needs at most 65535 KV head tiles"
    sources = [kv] if window_kv is None else [kv, window_kv]
    if not all(_aligned(t) for t in (query, *(c for source in sources for c in source[:2]))):
        return "needs 16-byte aligned query and cache rows"
    for source in sources:
        if source[2].shape[1] * source[0].shape[1] + index_block_size > INT32_LIMIT:
            return "needs block-table capacities below 2**31 entries"
    if indices.shape[1] * index_block_size + TILE_M > INT32_LIMIT:
        return "needs the expanded selection width to fit int32"
    return None


def auto_selects_warpdrive(
    query: torch.Tensor,
    kv: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    indices: torch.Tensor,
    index_block_size: int,
    window_size: int,
    shared_window: bool,
) -> bool:
    """Whether automatic selection runs warpdrive on inputs it supports.

    Always where Triton cannot run: head dims that are not powers of two (D576/Dv512) or a head
    group too wide for Triton's register tile (H64/KV1 at D512). Where both run, only where
    warpdrive measured faster on GB300 (warm CUDA-graph medians, Triton/warpdrive; keys per row
    are ``topk * index_block_size + window_size``):

    - ``head_dim = 512`` with more than one query row, at least ``MIN_D512_KEYS`` keys per row
      and ``MIN_D512_WORK`` row-keys in total: 1.19-2.34x at H32 (2 rows x 4096 keys through 64
      rows x 2048 keys, and 64-128 rows x 64-128 keys) and 1.14-1.28x at H16. Below that
      Triton mostly won: 0.70-0.93x at two rows up to 2048 keys, 0.87x at 16 rows x 256 keys,
      0.92x for one row of 8192 keys, and 0.50-0.86x at 1-32 keys per row (2-16 rows).
    - ``head_dim = 128`` where ``triton_tiles.supported`` holds over at least
      ``MIN_D128_TILE_ENTRIES`` selected entries (prefill with index blocks above one): 1.54-4.70x
      at 256-2048 rows. Note ``triton_tiles.supported`` is checked independently of Triton's
      ``num_splits == 1`` gate; smaller grids that do not match it stay on standard Triton.

    Triton was also faster for D256 decode and prefill (0.76-0.98x) and D128 decode
    (0.56-0.91x). The gather issues every K/V row as 16-byte ``cp.async`` through the LSU,
    which sustained about 45 GB/s per CTA, so small grids stay latency-bound.
    """
    key, value, table = kv
    if triton_unsupported_reason(query, value, key.shape[2]) is not None:
        return True
    head_dim, head_dim_v, rows = query.shape[-1], value.shape[-1], query.shape[0]
    selected = indices.shape[1] * index_block_size
    keys = selected + window_size
    if head_dim == 512:
        return rows > 1 and keys >= MIN_D512_KEYS and rows * keys >= MIN_D512_WORK
    if head_dim == head_dim_v == 128 and selected >= MIN_D128_TILE_ENTRIES:
        triton_tiles = importlib.import_module(".triton_tiles", __package__)

        return triton_tiles.supported(query, value, table, shared_window, indices.shape[1], index_block_size)
    return False


__all__ = [
    "INT32_LIMIT",
    "MIN_D128_TILE_ENTRIES",
    "MIN_D512_KEYS",
    "MIN_D512_WORK",
    "TILE_K",
    "TILE_M",
    "auto_selects_warpdrive",
    "tile_hq_for",
    "triton_unsupported_reason",
    "warpdrive_unsupported_reason",
]
