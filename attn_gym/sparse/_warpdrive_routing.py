"""Tile geometry constants shared by warpdrive sparse routing and kernels.

Importing this module never imports CuTeDSL or Triton, so routing paths stay lightweight
and CuTeDSL compile-key closures stay free of Triton modules.
"""

from __future__ import annotations

TILE_M = 128  # warpdrive MMA M: cache entries of one S block, value dims of one O tile
TILE_K = 64  # one 128-byte swizzle atom of bf16: the warpdrive K/V subtile width
INT32_LIMIT = 2**31 - 1


def tile_hq_for(group: int) -> int:
    """Warpdrive MMA N: query heads of one KV head, at least 16 (M128 UMMA) and at most 64 (TMEM)."""
    return min(64, max(16, 1 << (group - 1).bit_length()))


__all__ = ["INT32_LIMIT", "TILE_K", "TILE_M", "tile_hq_for"]
