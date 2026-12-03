"""Qwen MoE decode cases and the per-sequence oracle shared by single and batched launches."""

import torch

from attn_gym.warpdrive.examples.qwen_megakernel.ref import (
    QwenConfig,
    QwenWeights,
    compare_logits,
    decode_step_ref,
)

# Qwen3-30B-A3B's heads, expert count and top-k at a small size.
SMALL_MOE = QwenConfig(
    hidden_size=1024, num_layers=2, num_q_heads=32, num_kv_heads=4, intermediate_size=1024,
    vocab_size=4096, num_experts=128, experts_per_token=8, moe_intermediate_size=256,
)  # fmt: skip


def forced_expert_metrics(
    logits: torch.Tensor,
    weights: QwenWeights,
    token: torch.Tensor,
    pos: int,
    caches: tuple[torch.Tensor, torch.Tensor],
    experts: torch.Tensor,
    *,
    error_factor: float = 2.0,
) -> dict[str, float | bool]:
    """Compare logits independent of near-ties in the router. Both reference steps take the
    launch's experts and start with the same K/V prefix; neither writes into the caller's cache."""
    k, v = caches

    def reference(dtype: torch.dtype) -> torch.Tensor:
        return decode_step_ref(
            weights, token, pos, k.clone(), v.clone(), dtype=dtype, experts=experts
        )

    return compare_logits(
        logits, reference(torch.bfloat16), reference(torch.float32), error_factor=error_factor
    )
