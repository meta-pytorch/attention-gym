"""Storage-dtype checks shared by the whole-document API and fused indexer."""

import torch
from torch import Tensor


def validate_precision(
    q: Tensor, k: Tensor, weights: Tensor, *, batch_invariant: bool = False
) -> None:
    if not q.is_floating_point():
        raise TypeError(f"q must have a floating-point dtype, got {q.dtype}.")
    if k.dtype != q.dtype:
        raise ValueError(f"k must have the same dtype as q, but got {k.dtype} and {q.dtype}.")
    if batch_invariant and q.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError("Fused batch-invariant indexing requires FP16 or BF16 inputs.")
    if weights.dtype != q.dtype:
        raise ValueError(
            f"weights must have the same dtype as q, but got {weights.dtype} and {q.dtype}."
        )
