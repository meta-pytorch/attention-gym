"""Adapt whole-document pools to the fixed paged scorer without copying keys."""

import torch

from .paged_triton import launch as paged_launch


def _dense_query_offsets(batch: int, tokens: int, device: torch.device) -> torch.Tensor:
    end = batch * tokens
    dtype = torch.int64 if end >= 2**31 else torch.int32
    return torch.arange(0, end + 1, tokens, device=device, dtype=dtype)


def launch(q, k, weights, topk, causal, compress_ratio, cu_q, cu_k, *, backend):
    batch, tokens = q.shape[:2]
    if tokens == 0 or topk == 0:
        return q.new_empty((batch, tokens, topk), dtype=torch.int32)
    if cu_q is None:
        if tokens >= 2**31:
            raise ValueError("batch-invariant indexer document length must fit in int32.")
        cu_q = _dense_query_offsets(batch, tokens, q.device)
        lengths = torch.full((batch,), tokens, device=q.device, dtype=torch.int32)
    else:
        lengths = cu_q[1:] - cu_q[:-1]
    result = paged_launch(
        q,
        k,
        weights,
        None,
        cu_q,
        lengths,
        topk,
        compress_ratio,
        None,
        backend,
        batch_invariant=True,
        key_offsets=cu_k,
        causal=causal,
    )
    return result.view(batch, tokens, topk)
