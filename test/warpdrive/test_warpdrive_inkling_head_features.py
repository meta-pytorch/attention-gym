"""The verify head exports the same final states that feed its logits on every replay."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("cutlass.cute")

from attn_gym.warpdrive.examples.inkling_megakernel import ref
from attn_gym.warpdrive.examples.inkling_megakernel.megakernel import InklingHeadMegakernel


@pytest.mark.usefixtures("requires_sm100_or_sm121", "fp32_bf16_matmul_reductions")
@torch.no_grad()
def test_verify_features_and_logits_replay_with_changed_states():
    # Only three projection tiles for eight tokens, including one partial vocabulary tile.
    config = replace(ref.InklingConfig(), hidden_size=768, vocab_size=65)
    tokens, hidden = 8, config.hidden_size
    gen = torch.Generator(device="cuda").manual_seed(23)
    columns = torch.randperm(hidden, generator=gen, device="cuda")[: config.vocab_size]
    head = torch.zeros(config.vocab_size, hidden, device="cuda", dtype=torch.bfloat16)
    head.scatter_(1, columns[:, None], 1.0)
    weights = SimpleNamespace(
        config=config,
        lm_head=head,
        final_query=torch.randn(hidden, generator=gen, device="cuda"),
        final_norm=(0.5 + torch.rand(hidden, generator=gen, device="cuda")).bfloat16(),
    )
    # Common signs avoid cancellation in the residual; its fp32 reductions can still flip
    # one bf16 rounding. Each one-hot head row selects a feature without further rounding.
    signs = torch.randint(2, (tokens, hidden), generator=gen, device="cuda") * 2 - 1
    states = [
        (signs * (0.5 + torch.rand(tokens, hidden, generator=gen, device="cuda"))).bfloat16()
        for _ in range(3)
    ]
    blocks, partial = states[:-1], states[-1]
    runner = InklingHeadMegakernel(weights, tokens=tokens)
    runner(blocks, partial)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        logits = runner(blocks, partial)
    for _ in range(2):
        for state in states:
            state.neg_()
        logits.fill_(float("nan"))
        runner.normed.fill_(float("nan"))
        graph.replay()
        residual = ref.block_residual(weights.final_query[None], blocks, partial)[:, 0]
        expected = ref.rms_norm(residual, weights.final_norm, config.rms_eps).bfloat16()
        torch.testing.assert_close(runner.normed, expected, rtol=2**-7, atol=0)
        cap = config.logit_softcap
        selected = runner.normed[:, columns].float()
        torch.testing.assert_close(logits, torch.tanh(selected / cap) * cap, rtol=1e-5, atol=1e-6)
