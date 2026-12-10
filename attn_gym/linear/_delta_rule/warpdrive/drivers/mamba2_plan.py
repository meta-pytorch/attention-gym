# SPDX-License-Identifier: BSD-3-Clause

"""Shape-only exact-chain policy for Mamba2 training and inference (P=64, N=128)."""

import torch

from ..mamba2_chunk128 import TRAIN_B_T, P
from .plan import BackwardPlan, ChainCost, ForwardPlan

# NOTE [Chain plan cost] in plan.py. Fitted on GB200 to uncut vs parallel affine summaries
# for BF16 training, 1–2 sequences of 1K–16K tokens and H=8..64. Training keeps parallel
# summaries: unlike inference's two pieces, its wider cuts would replay each prefix up to
# fifteen times. A 128-token affine update can lose a representable 64-token write or
# overflow before cancellation; see the training boundary cases in test_mamba2_wd_prefill.
FORWARD_COST = ChainCost(piece=0.375, overhead_tokens=640)
BACKWARD_COST = ChainCost(piece=0.375, overhead_tokens=512)


def mamba2_chain_plan(
    tokens: int,
    num_seqs: int,
    heads: int,
    device: torch.device,
    *,
    backward: bool,
    inference: bool = False,
) -> ForwardPlan | BackwardPlan:
    """Choose uncut or one wave of chunk-aligned pieces without reading packed offsets."""
    if backward:
        return BackwardPlan.for_shape(
            tokens, num_seqs, heads, device, b_t=TRAIN_B_T, chain_cost=BACKWARD_COST
        )
    if inference:
        uncut = ForwardPlan.invariant(num_seqs, heads, P, device)
        # Unlike affine summaries, each inference prefix starts from the original seed.
        # On GB200 at H64/G8 the extra launch lost at 2K/4K and won at 8K/32K.
        # Limit each sequence to two pieces: the longest prefix costs half a serial scan.
        if 2 * num_seqs * heads <= uncut.num_sm and tokens >= 8192 * num_seqs:
            return ForwardPlan(2, 1, uncut.num_sm)
        return uncut
    return ForwardPlan.for_shape(
        tokens, num_seqs, heads, P, device, b_t=TRAIN_B_T, chain_cost=FORWARD_COST
    )
