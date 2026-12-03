"""The Inkling 2 Mini decode step's head launch (``megakernel.InklingHeadMegakernel``: final
block residual, norm, LM head, softcap) against the oracle on random weights at the real
shapes."""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("cutlass.cute")

from test_warpdrive_inkling_megakernel_visit import CONFIG

from attn_gym.testing.kda import assert_relative_rms_within
from attn_gym.warpdrive.examples.inkling_megakernel import ref
from attn_gym.warpdrive.examples.inkling_megakernel.megakernel import InklingHeadMegakernel

pytestmark = pytest.mark.usefixtures(
    "requires_sm100_or_sm121", "fp32_bf16_matmul_reductions", "release_cuda_memory"
)

# Logits differ from the oracle's where a bf16 rounding of an LM-head output or of the
# normalized final state flips: one bf16 ulp of a logit (2 ** -3 at |logit| in [16, 32)), at
# most, compressed by the softcap.
HEAD_ATOL = 0.13


@pytest.mark.parametrize(
    ("tokens", "block_counts"), [(1, (4, 1, 3)), (4, (3,))], ids=["one-token", "verify-block"]
)
@torch.no_grad()
def test_head_random_weights(tokens, block_counts):
    """The head launch against ``ref.hidden_states``' last block residual and norm and
    ``ref.logits_of`` on a random LM head at the real vocabulary (its last tile partial), with
    logits spread over the softcap's range. A verify block must also match one-token launches
    up to a bf16 rounding from the tensor cores' different summation order."""
    config, h = CONFIG, CONFIG.hidden_size
    gen = torch.Generator(device="cuda").manual_seed(0)

    def randn(*shape, scale=1.0):
        return torch.randn(*shape, device="cuda", generator=gen) * scale

    weights = SimpleNamespace(
        config=config,
        lm_head=randn(config.vocab_size, h, scale=20 * h**-0.5).bfloat16(),
        final_query=randn(h),
        final_norm=(1 + randn(h, scale=0.1)).bfloat16(),
    )
    runner = InklingHeadMegakernel(weights, tokens=tokens)
    for count in block_counts:
        states = [(randn(tokens, h) * 2).bfloat16() for _ in range(count + 1)]
        blocks, partial = states[:-1], states[-1]
        logits = runner(blocks, partial)
        x = ref.block_residual(weights.final_query[None], blocks, partial)[:, 0]
        x = ref.rms_norm(x, weights.final_norm, config.rms_eps).to(torch.bfloat16)
        expected = ref.logits_of(weights, x)
        if tokens == 1:
            expected = expected[0]
            assert logits.argmax() == expected.argmax()
        else:
            single = InklingHeadMegakernel(weights)
            for t in range(tokens):
                separate = single([block[t] for block in blocks], partial[t])
                assert (logits[t] - separate).abs().max() <= HEAD_ATOL, t
        assert logits.shape == expected.shape
        assert (logits - expected).abs().max() <= HEAD_ATOL
        assert_relative_rms_within(logits, expected, "head logits", max_eps=1)
