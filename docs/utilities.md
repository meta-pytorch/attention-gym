# Utilities

Helper functions for visualization, benchmarking, and profiling.

## Visualization

::: attn_gym.utils.visualize_attention_scores

::: attn_gym.utils.create_score_mod

## Benchmarking

::: attn_gym.utils.benchmark_cuda_function_in_microseconds

::: attn_gym.utils.calculate_tflops

## Profiling

::: attn_gym.utils.cuda_kernel_profiler

## Distributed

Copy-engine transfers into symmetric memory, for groups inside one NVLink domain (one node or
an NVL72 rack). Payload copies do not occupy SMs, so they overlap attention kernels well; they
still share memory and NVLink bandwidth.

::: attn_gym.distributed.CopyEngineAllGather

::: attn_gym.distributed.CopyEngineChannel

::: attn_gym.distributed.same_nvlink_domain

::: attn_gym.distributed.nvlink_domain

### Selective block exchange

Instead of gathering the whole sequence, each context-parallel (CP) rank lists the K/V
blocks its queries need. For causal sliding windows, pass each rank's global token fragments
in local order to `build_sliding_window_plan`. It returns the plan and the global block IDs
in assembled order for the mask.

For a different mask, change the selection policy, not the exchange. Here two ranks own
four 128-token blocks in zigzag order. Each query attends causally within its block and to
block 0. Only block 0 crosses ranks.

```python
import torch
from torch.nn.attention.flex_attention import create_block_mask

from attn_gym.distributed.selective_gather import (
    BlockExchangePlan, BlockLocation, CopyEngineBlockExchange,
)

# One block per fragment, in local Q/K/V order.
fragments = [[(0, 128), (384, 512)], [(128, 256), (256, 384)]]
owned = [[start // 128 for start, _ in span] for span in fragments]
location = {
    block: BlockLocation(owner, local)
    for owner, blocks in enumerate(owned)
    for local, block in enumerate(blocks)
}
layout = [sorted({0, *blocks}) for blocks in owned]  # [[0, 3], [0, 1, 2]]
plan = BlockExchangePlan.from_assembled_blocks(
    [[location[b] for b in blocks] for blocks in layout],
    rank=rank, blocks_per_rank=2, block_tokens=128,
)
exchange = CopyEngineBlockExchange(
    group, plan, k_token_shape=k.shape[1:], v_token_shape=v.shape[1:],
    dtype=k.dtype, device=k.device,
)
assembled_k, assembled_v = exchange.exchange_and_assemble(k, v)

# Rank 0 uses only two of the three allocated blocks.
n = len(layout[rank]) * 128
assembled_k, assembled_v = assembled_k[:n], assembled_v[:n]
q_blocks = torch.tensor(owned[rank], device=k.device)
kv_blocks = torch.tensor(layout[rank], device=k.device)


def mask_mod(b, h, q_idx, kv_idx):
    q_block = q_blocks[q_idx // 128]
    kv_block = kv_blocks[kv_idx // 128]
    prefix = (kv_block == 0) & (q_block != 0)
    return prefix | ((q_block == kv_block) & (kv_idx % 128 <= q_idx % 128))


block_mask = create_block_mask(mask_mod, 1, 1, 256, n, device=k.device)
```

Every rank builds the same lists, including all its own blocks, but passes its own `rank`.
Unlike updateable CP device routing, the host plan is fixed. Changing the selected blocks
requires rebuilding the exchange and recapturing any CUDA graph that uses it. A different
transport needs its own executor for the plan.

For activation checkpointing, run `exchange.exchange` once outside the checkpoint. Checkpoint
`exchange.assemble` **together with attention** so backward recomputes local assembly without
repeating the forward transfer.

::: attn_gym.distributed.selective_gather.BlockLocation

::: attn_gym.distributed.selective_gather.BlockExchangePlan

::: attn_gym.distributed.selective_gather.build_sliding_window_plan

::: attn_gym.distributed.selective_gather.CopyEngineBlockExchange

## Misc

::: attn_gym.utils.get_flash_block_size
