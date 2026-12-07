"""CUDA-graph capturable Qwen4 decode: device-position cache reads and grouped expert GEMMs."""

import torch
import torch.nn.functional as F

from attn_gym.warpdrive.examples.qwen4_megakernel import ref


def grouped_moe(config: ref.Qwen4Config, w: ref.Moe, x: torch.Tensor) -> torch.Tensor:
    """Run only the routed experts, with static-size buffers and no host routing decisions."""
    weights, experts = ref.route(config, w, x)
    tokens, k = experts.shape
    sorted_experts, order = experts.flatten().sort()
    # The end row of each expert's group (empty groups repeat the preceding offset).
    offsets = torch.searchsorted(
        sorted_experts,
        torch.arange(config.num_experts, device=x.device),
        right=True,
        out_int32=True,
    )
    token = order // k
    rows = x[token]
    gate, up = F.grouped_mm(rows, w.gate_up.transpose(1, 2), offs=offsets).chunk(2, dim=-1)
    down = F.grouped_mm(F.silu(gate) * up, w.down.transpose(1, 2), offs=offsets)
    weighted = down * weights.flatten()[order, None]
    # HF adds one expert at a time in ascending order, rounding each sum to bf16.
    # A decode step has one token, so its rows are already in that order.
    if tokens > 1:
        weighted = weighted[token.argsort(stable=True)]
    first, *rest = weighted.view(tokens, k, -1).unbind(1)
    routed = first
    for contribution in rest:
        routed = routed + contribution
    return routed + ref.shared_expert(w, x)


FAST = ref.Kernels(moe=grouped_moe)


def decode_step(
    weights: ref.Qwen4Weights, token: torch.Tensor, pos: torch.Tensor, cache: ref.Qwen4Cache
) -> torch.Tensor:
    """Feed one token at the one-element device position ``pos``; returns fp32 logits
    ``(vocab,)``."""
    return ref.forward_tokens(weights, token, pos, cache, kernels=FAST)
