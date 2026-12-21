"""Torch-only gather attention reference implementation."""

import torch
from torch import Tensor


def _softmax_with_sink(logits: Tensor, attention_sink: Tensor) -> tuple[Tensor, Tensor]:
    """Return real-key probabilities and sink-inclusive LSE, including empty rows."""
    sink = attention_sink.to(logits.dtype)[None, :, None, None]
    logits = torch.cat((logits, sink.expand(*logits.shape[:-1], 1)), dim=-1)
    empty = torch.isneginf(logits).all(dim=-1, keepdim=True)
    dom_sink = torch.isposinf(sink).expand(*logits.shape[:-1], 1)
    # Avoid undefined derivatives of logsumexp(all -inf) and inf - inf for dominating +inf sinks.
    special = empty | dom_sink
    safe_logits = torch.where(special, 0, logits)
    probabilities = torch.where(special, 0, torch.softmax(safe_logits, dim=-1)[..., :-1])
    lse = torch.where(
        dom_sink.squeeze(-1),
        float("inf"),
        torch.where(empty.squeeze(-1), float("-inf"), torch.logsumexp(safe_logits, dim=-1)),
    )
    return probabilities, lse


def gather_attn(
    query: Tensor,
    local_kv: Tensor | None,
    sparse_kv: Tensor,
    kv_indices: Tensor,
    attention_sink: Tensor,
    cu_seqlens: Tensor | None,
    cu_seqlens_k: Tensor | None,
    sliding_window_size: int,
    share_kv: bool,
    *,
    scale: float,
    query_rope: Tensor | None = None,
    sparse_rope: Tensor | None = None,
    local_rope: Tensor | None = None,
    local_v: Tensor | None = None,
    sparse_v: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Gather actual slots, masking before dots so invalid NaNs cannot propagate.

    Query head h reads KV head h // (heads // kv_heads). ``local_v``/``sparse_v`` supply
    separate values for the same slots; without them the keys are also the values.
    """
    batch, heads, tokens, _ = query.shape
    if kv_indices.ndim == 3:
        kv_indices = kv_indices.unsqueeze(1)
    routes = kv_indices.shape[1]
    positions = torch.arange(tokens, device=query.device)
    window = min(sliding_window_size, tokens)
    local_indices = positions[:, None] - window + 1 + torch.arange(window, device=query.device)
    local_valid = (local_indices >= 0).expand(batch, routes, -1, -1)
    local_indices = local_indices.expand(batch, routes, -1, -1)
    live = None
    offset = 0 if local_kv is None else tokens
    sparse_length = sparse_kv.shape[2]
    if cu_seqlens is not None:
        documents = torch.searchsorted(cu_seqlens[1:], positions, right=True)
        starts = cu_seqlens[documents]
        live = (documents < cu_seqlens.shape[0] - 1)[None, None, :, None]
        local_valid = live & (local_indices >= starts[:, None])
        sparse_starts = cu_seqlens_k[documents][:, None]
        sparse_ends = cu_seqlens_k[(documents + 1).clamp(max=cu_seqlens_k.shape[0] - 1)][:, None]
        sparse_length = sparse_ends - sparse_starts
    sparse_valid = (kv_indices >= 0) & (kv_indices < sparse_length)
    # Discard full-width sentinels before adding a document or pool offset.
    sparse_indices = torch.where(sparse_valid, kv_indices, 0).long() + offset
    if cu_seqlens is not None:
        sparse_indices = sparse_indices + sparse_starts
    indices = torch.cat((local_indices, sparse_indices), dim=-1)
    valid = torch.cat((local_valid, sparse_valid), dim=-1)
    safe_indices = torch.where(valid, indices, offset + sparse_kv.shape[2])
    kv_heads = sparse_kv.shape[1]
    accumulation_dtype = torch.promote_types(query.dtype, torch.float32)

    def gather_slots(local: Tensor | None, sparse: Tensor) -> Tensor:
        kv = sparse if local is None else torch.cat((local, sparse), dim=2)
        # A sentinel row keeps even a zero-capacity pool indexable without reading invalid KV.
        kv = torch.cat((kv, kv.new_zeros((batch, kv_heads, 1, kv.shape[-1]))), dim=2)
        slots = kv[
            torch.arange(batch, device=query.device)[:, None, None, None],
            torch.arange(kv_heads, device=query.device)[None, :, None, None],
            safe_indices,
        ]
        return slots.to(accumulation_dtype)

    def grouped_q(tensor: Tensor) -> Tensor:
        # Inactive packed inputs and upstream gradients may be nonfinite. Keep them out
        # of both matrix products and the shared sink reduction.
        if live is not None:
            tensor = torch.where(live, tensor, 0)
        return (
            tensor.reshape(batch, kv_heads, heads // kv_heads, tokens, tensor.shape[-1])
            .permute(0, 1, 3, 2, 4)
            .to(accumulation_dtype)
        )

    slots = gather_slots(local_kv, sparse_kv)
    logits = torch.matmul(grouped_q(query), slots.transpose(-2, -1))
    if query_rope is not None:
        rope_slots = gather_slots(local_rope, sparse_rope)
        logits = logits + torch.matmul(grouped_q(query_rope), rope_slots.transpose(-2, -1))
    logits = (logits * scale).masked_fill(~valid.unsqueeze(-2), float("-inf"))
    logits = logits.permute(0, 1, 3, 2, 4).reshape(batch, heads, tokens, indices.shape[-1])
    probabilities, lse = _softmax_with_sink(logits, attention_sink)
    grouped_probabilities = (
        probabilities.to(query.dtype)
        .reshape(batch, kv_heads, heads // kv_heads, tokens, indices.shape[-1])
        .permute(0, 1, 3, 2, 4)
    )
    values = slots if sparse_v is None else gather_slots(local_v, sparse_v)
    output = torch.matmul(grouped_probabilities.to(accumulation_dtype), values)
    output = output.permute(0, 1, 3, 2, 4).reshape(batch, heads, tokens, values.shape[-1])
    if live is not None:
        output = torch.where(live, output, 0)
        lse = torch.where(live.squeeze(-1), lse, float("-inf"))
    return output.to(query.dtype), lse
