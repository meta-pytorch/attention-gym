"""Append keys one request at a time, as ordinary tensor operations on the logical sequence."""

import torch
from torch import Tensor


def update_reference(
    raw_keys: Tensor,
    key_cache: Tensor,
    raw_cache: Tensor,
    block_table: Tensor,
    raw_block_table: Tensor,
    cu_seqlens_q: Tensor,
    seqused_k: Tensor,
    norm_weight: Tensor,
    rope_cache: Tensor,
    ratio: int,
    eps: float,
) -> None:
    offsets = cu_seqlens_q.tolist()
    page_size, ring_size = key_cache.shape[1], raw_cache.shape[1]
    rotary = rope_cache.shape[1] // 2
    device, dtype = raw_keys.device, raw_keys.dtype
    for seq, length in enumerate(seqused_k.tolist()):
        start, end = offsets[seq : seq + 2]
        if start == end:
            continue
        first = length - (end - start)
        ring = raw_cache[raw_block_table[seq, 0].long()]
        first_block, end_block = first // ratio, length // ratio
        if first_block < end_block:
            history = torch.arange(first_block * ratio, first, device=device)
            new = raw_keys[start : end - length % ratio]
            keys = torch.cat((ring[history % ring_size], new)).reshape(-1, ratio, new.shape[1])
            pooled = keys.float().mean(1).to(dtype).float()
            inv_rms = torch.rsqrt(pooled.square().mean(-1, keepdim=True) + eps)
            normalized = ((1 + norm_weight.float()) * (pooled * inv_rms)).to(dtype)
            blocks = torch.arange(first_block, end_block, device=device)
            if rotary:
                cos, sin = rope_cache[blocks * ratio].to(dtype).chunk(2, dim=-1)
                head = normalized[:, :rotary]
                x, y = head.chunk(2, dim=-1)
                normalized[:, :rotary] = head * cos + torch.cat((-y, x), dim=-1) * sin
            pages = block_table[seq, blocks // page_size].long()
            key_cache[pages, blocks % page_size] = normalized
        tail = torch.arange(max(first, end_block * ratio), length, device=device)
        ring[tail % ring_size] = raw_keys[end - tail.numel() : end]
