"""Opaque CUDA operators keep Triton launch setup out of ``torch.compile`` tracing.

Schemas and fake implementations register at import time. Tracing uses output metadata only;
execution passes real tensors to the Triton launcher, which chooses the grid and scratch sizes.
"""

from __future__ import annotations

import torch
from torch import Tensor

_SCHEMA_ARGS = (
    "(Tensor query, Tensor key_cache, Tensor value_cache, Tensor block_table, Tensor indices,"
    " Tensor cu_seqlens_q, Tensor seqused_k, Tensor? topk_length, Tensor? window_key_cache,"
    " Tensor? window_value_cache, Tensor? window_block_table, Tensor? attention_sink,"
    " int index_block_size, int window_size, float scale,"
    " *, bool batch_invariant=False)"
)
# Separate schemas let tracing know the output structure without an optional Tensor result.
torch.library.define("attn_gym::paged_sparse_decode", _SCHEMA_ARGS + " -> Tensor")
torch.library.define(
    "attn_gym::paged_sparse_decode_with_lse", _SCHEMA_ARGS + " -> (Tensor, Tensor)"
)


def _decode_cuda(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    table: Tensor,
    indices: Tensor,
    cu_q: Tensor,
    used: Tensor,
    topk_length: Tensor | None,
    window_key: Tensor | None,
    window_value: Tensor | None,
    window_table: Tensor | None,
    sink: Tensor | None,
    index_block_size: int,
    window_size: int,
    scale: float,
    *,
    return_lse: bool,
    batch_invariant: bool = False,
) -> tuple[Tensor, Tensor | None]:
    if query.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(
            f"The fused paged_sparse_decode needs float16 or bfloat16 inputs, got {query.dtype}."
        )
    for name, dim in (("head_dim", query.shape[-1]), ("head_dim_v", value.shape[-1])):
        if dim < 16 or dim & (dim - 1):
            raise ValueError(
                f"The fused paged_sparse_decode needs {name} to be a power of two of at least "
                f"16, got {dim}; use impl='reference'."
            )
    kv = key, value, table
    # An explicitly supplied window is a distinct source even when its tensors alias KV.
    shared_window = window_key is None
    # An unused separate cache must not force wide addressing or a new specialization.
    window_kv = (
        kv if shared_window or window_size == 0 else (window_key, window_value, window_table)
    )
    if batch_invariant:
        from .._batch_invariant import paged_forward
    else:
        from .impl.triton import paged_sparse_decode as paged_forward

    with torch.cuda.device(query.get_device()):
        return paged_forward(
            query,
            kv,
            indices,
            cu_q,
            used,
            topk_length,
            window_kv,
            sink,
            index_block_size,
            window_size,
            scale,
            shared_window=shared_window,
            return_lse=return_lse,
        )


torch.library.impl(
    "attn_gym::paged_sparse_decode",
    "CUDA",
    lambda *args, **kwargs: _decode_cuda(*args, return_lse=False, **kwargs)[0],
)
torch.library.impl(
    "attn_gym::paged_sparse_decode_with_lse",
    "CUDA",
    lambda *args, **kwargs: _decode_cuda(*args, return_lse=True, **kwargs),
)


@torch.library.register_fake("attn_gym::paged_sparse_decode")
def _decode_fake(query, key_cache, value_cache, *args, batch_invariant=False) -> torch.Tensor:
    return query.new_empty(*query.shape[:2], value_cache.shape[-1])


@torch.library.register_fake("attn_gym::paged_sparse_decode_with_lse")
def _decode_with_lse_fake(
    query, *args, batch_invariant=False
) -> tuple[torch.Tensor, torch.Tensor]:
    return _decode_fake(query, *args), query.new_empty(query.shape[:2], dtype=torch.float32)


decode_op = torch.ops.attn_gym.paged_sparse_decode.default
decode_with_lse_op = torch.ops.attn_gym.paged_sparse_decode_with_lse.default
