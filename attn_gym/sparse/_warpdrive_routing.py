"""Tile geometry and metadata-only eligibility checks for warpdrive sparse attention.

Importing this module never imports CuTeDSL or Triton, so routing paths stay lightweight
and CuTeDSL compile-key closures stay free of Triton modules.
"""

from __future__ import annotations

import torch

from attn_gym._backends.arch import device_runs_sm100_kernels

TILE_M = 128  # warpdrive MMA M: cache entries of one S block, value dims of one O tile
TILE_K = 64  # one 128-byte swizzle atom of bf16: the warpdrive K/V subtile width
INT32_LIMIT = 2**31 - 1


def tile_hq_for(group: int) -> int:
    """Warpdrive MMA N: query heads of one KV head, at least 16 (M128 UMMA) and at most 64 (TMEM)."""
    return min(64, max(16, 1 << (group - 1).bit_length()))


def bi_unsupported_reason(
    query: torch.Tensor,
    head_dim: int,
    head_dim_v: int,
    rope_dim: int,
    kv_heads: int,
) -> str | None:
    """Metadata-only check for native warpdrive batch-invariant forward eligibility."""
    if not query.is_cuda or not device_runs_sm100_kernels(query.device):
        return "needs an SM100-family GPU"
    if query.dtype != torch.bfloat16:
        return f"needs bfloat16 inputs, got {query.dtype}"
    if head_dim % TILE_K or head_dim > 576 or head_dim <= 0:
        return f"needs head_dim a positive multiple of 64 up to 576, got {head_dim}"
    if head_dim_v % TILE_K or head_dim_v > min(head_dim, 512) or head_dim_v <= 0:
        return f"needs head_dim_v a positive multiple of 64 <= min(head_dim, 512), got {head_dim_v}"
    if rope_dim not in (0, 64, 128) or head_dim + rope_dim > 640:
        return f"needs rope_dim in {{0, 64, 128}} with head_dim + rope_dim <= 640, got {head_dim}+{rope_dim}"
    group = query.shape[1] // kv_heads
    if kv_heads * -(-group // tile_hq_for(group)) > 65535:
        return "needs at most 65535 KV head tiles"
    return None


__all__ = ["INT32_LIMIT", "TILE_K", "TILE_M", "bi_unsupported_reason", "tile_hq_for"]
