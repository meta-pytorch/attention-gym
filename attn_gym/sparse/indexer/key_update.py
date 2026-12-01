"""Maintain the completed-block and partial-block key caches of a paged QSA indexer."""

import torch
from torch import Tensor

from attn_gym.types import Impl, resolve_impl

from .impl.key_update_reference import update_reference
from .ops import _paged_indexer_key_update_op


def paged_indexer_key_update(
    raw_keys: Tensor,
    key_cache: Tensor,
    raw_cache: Tensor,
    block_table: Tensor,
    raw_block_table: Tensor,
    cu_seqlens_q: Tensor,
    seqused_k: Tensor,
    norm_weight: Tensor,
    rope_cache: Tensor,
    *,
    compress_ratio: int = 4,
    eps: float = 1e-6,
    impl: Impl | str = Impl.FUSED,
) -> None:
    """Append a packed suffix of raw keys, writing both caches in place (inference only).

    For each newly completed block of ``compress_ratio`` tokens, mean-pool in FP32, round
    to the key dtype, apply offset RMSNorm in FP32, and round again. Rotate the leading
    features with rotate-half RoPE at the block's first absolute position. Cosine, sine,
    both products and their sum are rounded to the key dtype. Only new keys in the final
    incomplete block are written to the raw ring. FP32 reductions can associate differently
    from eager PyTorch. Empty requests and padding do not write.

    Args:
        raw_keys: This step's packed FP16/BF16 keys, ``[tokens, D]``.
        key_cache: Candidate keys, ``[pages, page_size, D]`` in the key dtype.
        raw_cache: Raw keys, ``[ring_pages, ring_capacity, D]`` in the key dtype;
            absolute position ``p`` uses slot ``p % ring_capacity``.
        block_table: Int32 candidate page IDs, ``[requests, max_pages]``. Candidate ``b``
            uses page column ``b // page_size`` and slot ``b % page_size``.
        raw_block_table: Int32 ring page IDs, ``[requests, columns]``; only column 0 is read.
        cu_seqlens_q: Contiguous int32 packed offsets ``[requests + 1]``, starting at zero
            and ending at or before ``tokens``.
        seqused_k: Contiguous int32 raw-token lengths ``[requests]`` including the new keys.
        norm_weight: Offset RMSNorm weight ``[D]``; the multiplier is ``1 + norm_weight``.
        rope_cache: FP32 ``[positions, 2 * rotary_dim]``, with rows ``[cos | sin]``.
        compress_ratio: Positive block length, no greater than the ring capacity.
        eps: RMSNorm epsilon.
        impl: ``"reference"`` for eager PyTorch; ``"fused"`` for Triton on CUDA.

    The caller supplies valid suffix lengths, positions, and page mappings. Each live request
    owns its ring and destination candidate slots. Writable entries must not overlap each
    other or the inputs. The fused path never reads metadata back to the host or autotunes.
    """
    selected_impl = resolve_impl(impl)
    if type(compress_ratio) is not int or compress_ratio < 1:
        raise ValueError("compress_ratio must be a positive Python int.")
    if type(eps) not in (int, float):
        raise TypeError("eps must be a Python scalar, not a tensor.")
    if (
        raw_keys.ndim != 2
        or raw_keys.shape[1] == 0
        or raw_keys.dtype not in (torch.float16, torch.bfloat16)
    ):
        raise ValueError("raw_keys must be FP16/BF16 with shape [tokens, D > 0].")
    dim = raw_keys.shape[1]
    for name, cache in (("key_cache", key_cache), ("raw_cache", raw_cache)):
        if (
            cache.ndim != 3
            or cache.shape[1] == 0
            or cache.shape[2] != dim
            or cache.dtype != raw_keys.dtype
        ):
            raise ValueError(f"{name} must have shape [pages, slots > 0, D] in the key dtype.")
    if raw_cache.shape[1] < compress_ratio:
        raise ValueError("raw_cache must hold at least compress_ratio slots per page.")
    if norm_weight.shape != (dim,) or norm_weight.dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ):
        raise ValueError("norm_weight must be FP16, BF16 or FP32 with shape [D].")
    if (
        rope_cache.ndim != 2
        or rope_cache.dtype != torch.float32
        or rope_cache.shape[1] % 4
        or rope_cache.shape[1] > 2 * dim
    ):
        raise ValueError(
            "rope_cache must be FP32 [positions, 2 * rotary_dim] with even rotary_dim <= D."
        )
    if seqused_k.ndim != 1 or cu_seqlens_q.shape != (seqused_k.numel() + 1,):
        raise ValueError(
            "cu_seqlens_q and seqused_k must have shapes [requests + 1] and [requests]."
        )
    for table in (block_table, raw_block_table):
        if table.ndim != 2 or table.shape[0] != seqused_k.numel():
            raise ValueError("page tables must have shape [requests, columns].")
    if raw_block_table.shape[1] == 0:
        raise ValueError("raw_block_table must have a ring page column.")
    metadata = (block_table, raw_block_table, cu_seqlens_q, seqused_k)
    if any(t.dtype != torch.int32 for t in metadata):
        raise TypeError("page tables, cu_seqlens_q and seqused_k must be int32.")
    if not cu_seqlens_q.is_contiguous() or not seqused_k.is_contiguous():
        raise ValueError("cu_seqlens_q and seqused_k must be contiguous.")
    operands = (raw_keys, key_cache, raw_cache, *metadata, norm_weight, rope_cache)
    if any(t.device != raw_keys.device for t in operands):
        raise ValueError("all tensors must be on the same device as raw_keys.")
    if torch.is_grad_enabled() and any(t.requires_grad for t in operands):
        raise ValueError("paged_indexer_key_update is inference-only; use torch.no_grad().")
    if selected_impl == Impl.REFERENCE:
        update_reference(*operands, compress_ratio, eps)
    elif raw_keys.is_cuda:
        _paged_indexer_key_update_op(*operands, compress_ratio, eps)
    else:
        raise ValueError("the fused paged_indexer_key_update requires CUDA tensors.")
