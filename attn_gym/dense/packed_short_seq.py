"""Batch-packed materialized softmax attention for short sequences (Tq, Tk <= 16).

Flash-style kernels stream K/V in blocks and keep a running max and sum so the score matrix
never has to fit on chip. For very short sequences that machinery only costs time: the whole
``[Tq, Tk]`` score tile for one (batch, head) is a few dozen values, but a flash kernel still
pads each sequence to a full block (typically 64 or 128 rows).

These kernels instead pack ``PACK`` (batch, head) pairs into one ``PACK * Tq`` by ``PACK * Tk``
tile, so a single program computes several independent attentions with tensor-core matmuls.
A block-diagonal mask keeps the packed pairs from attending to each other. Each program computes
the full score tile, one numerically stable softmax (max-subtract, exp, sum, divide) and
``O = P @ V``, and stores the row log-sum-exp for the backward pass. The backward recomputes ``P``
from the saved log-sum-exp and keeps ``S``, ``P``, ``dP``, ``dS`` and the gradient accumulators in
fp32; fp16/bf16 is used as the operand dtype of ``tl.dot``, which accumulates in fp32.
``delta = rowsum(dO * O)`` is taken on the stored fp16/bf16 output.
"""

import math

import torch

__all__ = ["packed_short_seq_sdpa"]

_MAX_SEQ_LEN = 16
_MIN_BLOCK = 16


def _is_pow2(x: int) -> bool:
    return x > 0 and (x & (x - 1)) == 0


def _pack_factor(tq: int) -> int:
    """(batch, head) pairs per program: the query side of the packed tile is 16 rows."""
    return max(1, _MIN_BLOCK // tq)


def _validate(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> None:
    if q.dim() != 4 or k.dim() != 4 or v.dim() != 4:
        raise ValueError("q, k and v must be 4-D [B, H, T, D] tensors")
    if not (q.is_cuda and k.device == q.device and v.device == q.device):
        raise ValueError("q, k and v must be CUDA tensors on the same device")
    if q.dtype not in (torch.float16, torch.bfloat16) or k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError("q, k and v must share one dtype: torch.float16 or torch.bfloat16")
    batch, heads, tq, head_dim = q.shape
    if k.shape != v.shape or k.shape[:2] != (batch, heads) or k.shape[3] != head_dim:
        raise ValueError(
            f"expected k and v of shape [{batch}, {heads}, Tk, {head_dim}], "
            f"got {tuple(k.shape)} and {tuple(v.shape)}"
        )
    tk = k.shape[2]
    for name, length in (("Tq", tq), ("Tk", tk)):
        if not (_is_pow2(length) and length <= _MAX_SEQ_LEN):
            raise ValueError(f"{name}={length} must be a power of two <= {_MAX_SEQ_LEN}")
    if tq > tk:
        # The packed key tile would have fewer than 16 rows, below tl.dot's minimum.
        raise ValueError(f"Tq={tq} must not exceed Tk={tk}")
    if not (_is_pow2(head_dim) and 16 <= head_dim <= 256):
        raise ValueError(f"head_dim={head_dim} must be a power of two in [16, 256]")


def packed_short_seq_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    is_causal: bool = False,
    scale: float | None = None,
) -> torch.Tensor:
    """Scaled dot-product attention for very short sequences, with batch packing.

    Computes ``softmax(q @ k^T * scale) @ v`` like
    ``torch.nn.functional.scaled_dot_product_attention`` (no attention mask, no dropout),
    with forward and backward Triton kernels that pack several (batch, head) pairs into each
    tensor-core tile.

    Args:
        q: Queries of shape ``[B, H, Tq, D]``.
        k: Keys of shape ``[B, H, Tk, D]``.
        v: Values of shape ``[B, H, Tk, D]``.
        is_causal: Apply a causal mask aligned to the top-left corner (query ``i`` attends to
            keys ``j <= i``), as ``scaled_dot_product_attention`` does.
        scale: Softmax scale. Defaults to ``1 / sqrt(D)``.

    Returns:
        Attention output of shape ``[B, H, Tq, D]`` and the dtype of ``q``.

    Raises:
        ValueError: For unsupported inputs. Requirements: CUDA tensors sharing one dtype
            (float16 or bfloat16); ``Tq <= Tk``, both powers of two no larger than 16; ``D`` a
            power of two in ``[16, 256]``; equal batch and head counts for ``q``, ``k`` and ``v``
            (no grouped-query attention).

    Note:
        Inputs are copied to contiguous ``[B * H, T, D]`` buffers when they are not already in
        that layout. The backward pass saves ``q``, ``k``, ``v``, the output and an fp32
        log-sum-exp of shape ``[B * H, Tq]``.
    """
    _validate(q, k, v)
    from attn_gym.dense._packed_short_seq_triton import _PackedSDPA

    if scale is None:
        scale = 1.0 / math.sqrt(q.shape[-1])
    pack = _pack_factor(q.shape[2])
    return _PackedSDPA.apply(q, k, v, is_causal, scale, pack)
