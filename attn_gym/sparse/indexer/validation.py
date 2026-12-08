"""Metadata checks shared by the indexer API and fused backends."""

import torch
from torch import Tensor


def validate_dense_candidate_count(tokens: int, candidates: int, compress_ratio: int) -> None:
    expected = tokens // compress_ratio
    if candidates != expected:
        raise ValueError(
            f"k must hold S = T // compress_ratio = {expected} candidates, "
            f"got S={candidates} (T={tokens}, compress_ratio={compress_ratio})."
        )


def unpack_block_scales(
    scales: tuple[Tensor, Tensor] | None,
) -> tuple[Tensor | None, Tensor | None]:
    if scales is None:
        return None, None
    if not (
        isinstance(scales, tuple)
        and len(scales) == 2
        and all(isinstance(s, Tensor) for s in scales)
    ):
        raise TypeError("scales must be a (q_scale, k_scale) tuple of tensors.")
    return scales


def validate_precision(
    q: Tensor,
    k: Tensor,
    weights: Tensor,
    q_scale: Tensor | None,
    k_scale: Tensor | None,
    *,
    batch_invariant: bool = False,
    paged: bool = False,
) -> None:
    """Check storage/scaling contracts without reading device-resident values."""
    q_name, k_name = ("query", "key_cache") if paged else ("q", "k")
    if not q.is_floating_point():
        raise TypeError(f"{q_name} must have a floating-point dtype, got {q.dtype}.")
    unscaled = q_scale is None and k_scale is None
    if k.dtype != q.dtype or (unscaled and weights.dtype != q.dtype):
        name, dtype = (k_name, k.dtype) if k.dtype != q.dtype else ("weights", weights.dtype)
        error = TypeError if paged and unscaled else ValueError
        raise error(f"{name} must have the same dtype as {q_name}, but got {dtype} and {q.dtype}.")
    if unscaled:
        if batch_invariant and q.dtype not in (torch.float16, torch.bfloat16):
            raise TypeError("Fused batch-invariant indexing requires FP16 or BF16 inputs.")
        return

    if q.dtype != torch.float8_e4m3fn:
        raise ValueError("q_scale and k_scale are only supported for MXFP8 E4M3FN Q/K.")
    if batch_invariant:
        raise ValueError(
            "Fused MXFP8 scoring requires batch_invariant=False; use FP16/BF16 inputs "
            "for batch-invariant indexing."
        )
    if weights.dtype not in (torch.bfloat16, torch.float32):
        raise TypeError("MXFP8 Q/K require BF16 or FP32 weights.")
    if q.shape[-1] % 32:
        raise ValueError("MXFP8 requires a head dimension divisible by 32.")
    if q_scale is None or k_scale is None:
        raise ValueError("MXFP8 Q/K require both q_scale and k_scale.")
    groups = q.shape[-1] // 32
    for name, scale, shape in (
        ("q_scale", q_scale, (*q.shape[:-1], groups)),
        ("k_scale", k_scale, (*k.shape[:-1], groups)),
    ):
        if not isinstance(scale, Tensor):
            raise TypeError(f"{name} must be a torch.Tensor, got {type(scale).__name__}.")
        if scale.dtype != torch.float8_e8m0fnu:
            raise TypeError(f"{name} must have dtype float8_e8m0fnu, got {scale.dtype}.")
        if tuple(scale.shape) != tuple(shape):
            raise ValueError(f"{name} must have shape {tuple(shape)}, got {tuple(scale.shape)}.")
        if scale.device != q.device:
            raise ValueError(f"{name} must be on the same device as {q_name}.")
