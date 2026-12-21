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
MLA_VALUE_DIM = 512
MLA_ROPE_DIMS = (0, 64)
MLA_MAX_HEADS = 128


def per_kv_head_backend(backend: str | None) -> str:
    """Only warpdrive consumes multiple selection lists, independent of KV strides."""
    if backend not in (None, "cute"):
        raise ValueError(
            "Per-KV-head routing is not yet supported by Triton; "
            "use backend='cute' on an SM100-family GPU or impl='reference'."
        )
    return "cute"


def tile_hq_for(group: int) -> int:
    """Warpdrive MMA N: query heads of one KV head, at least 16 (M128 UMMA) and at most 64 (TMEM)."""
    return min(64, max(16, 1 << (group - 1).bit_length()))


@torch.compiler.assume_constant_result
def _device_runs_sm100(device: torch.device) -> bool:
    return device_runs_sm100_kernels(device)


def _warpdrive_unsupported_reason(
    query: torch.Tensor,
    head_dim: int,
    head_dim_v: int,
    rope_dim: int,
    kv_heads: int,
    *,
    max_dim: int,
    max_val_dim: int,
) -> str | None:
    if not query.is_cuda or not _device_runs_sm100(query.device):
        return "needs an SM100-family GPU"
    if query.dtype != torch.bfloat16:
        return f"needs bfloat16 inputs, got {query.dtype}"
    if head_dim % TILE_K or head_dim > max_dim or head_dim <= 0:
        return f"needs head_dim a positive multiple of 64 up to {max_dim}, got {head_dim}"
    val_cap = min(head_dim, max_val_dim)
    if head_dim_v % TILE_K or head_dim_v > val_cap or head_dim_v <= 0:
        return f"needs head_dim_v a positive multiple of 64 <= min(head_dim, {max_val_dim}), got {head_dim_v}"
    if rope_dim not in (0, 64, 128) or head_dim + rope_dim > 640:
        return f"needs rope_dim in {{0, 64, 128}} with head_dim + rope_dim <= 640, got {head_dim}+{rope_dim}"
    if kv_heads <= 0 or query.shape[1] % kv_heads:
        return f"needs kv_heads dividing query heads ({query.shape[1]}), got {kv_heads}"
    group = query.shape[1] // kv_heads
    if kv_heads * -(-group // tile_hq_for(group)) > 65535:
        return "needs at most 65535 KV head tiles"
    return None


def bi_unsupported_reason(
    query: torch.Tensor,
    head_dim: int,
    head_dim_v: int,
    rope_dim: int,
    kv_heads: int,
) -> str | None:
    """Metadata-only check for native warpdrive batch-invariant forward eligibility."""
    return _warpdrive_unsupported_reason(query, head_dim, head_dim_v, rope_dim, kv_heads, max_dim=576, max_val_dim=512)


def general_unsupported_reason(
    query: torch.Tensor,
    head_dim: int,
    head_dim_v: int,
    rope_dim: int,
    kv_heads: int,
) -> str | None:
    """Metadata-only eligibility check for native warpdrive general gather_attn (fwd + bwd)."""
    return _warpdrive_unsupported_reason(query, head_dim, head_dim_v, rope_dim, kv_heads, max_dim=256, max_val_dim=256)


def is_mla_cute_shape(
    query: torch.Tensor,
    kv_heads: int,
    sparse_v: torch.Tensor | None,
    query_rope: torch.Tensor | None,
) -> bool:
    """Whether a gather_attn call matches the dedicated absorbed-MLA CuTe kernels."""
    rope_dim = 0 if query_rope is None else query_rope.shape[-1]
    return (
        kv_heads == 1
        and sparse_v is None
        and query.shape[-1] == MLA_VALUE_DIM
        and rope_dim in MLA_ROPE_DIMS
        and 0 < query.shape[1] <= MLA_MAX_HEADS
    )


__all__ = [
    "INT32_LIMIT",
    "MLA_MAX_HEADS",
    "MLA_ROPE_DIMS",
    "MLA_VALUE_DIM",
    "TILE_K",
    "TILE_M",
    "bi_unsupported_reason",
    "general_unsupported_reason",
    "is_mla_cute_shape",
    "per_kv_head_backend",
    "tile_hq_for",
]
