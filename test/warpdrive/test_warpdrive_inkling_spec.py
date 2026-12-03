"""Inkling 2 Mini's device-side speculative step (``examples.megakernel.spec.SpecStep``): the
random tiny target and drafter check that the step, eager and replayed from a CUDA graph, decodes
what ``dspark.speculative_generate``'s host loop decodes with the same components.
``test_warpdrive_megakernel_spec`` tests the step's acceptance on scripted components.
"""

import pytest
import torch

# The tiny drafter and the tiny target of the oracle's HF parity tests (only tests that take
# tiny_target need transformers' Inkling2Loop).
from test_warpdrive_inkling_dspark import (  # noqa: F401
    PROMPT,
    TINY_VISITS,
    tiny_drafter_dir,
    tiny_target,
)
from test_warpdrive_megakernel_spec import step_runner

from attn_gym.warpdrive.examples.inkling_megakernel.chat import (
    SPEC_TOKENS,
)
from attn_gym.warpdrive.examples.inkling_megakernel.dspark import (
    DSparkDrafter,
    load_dspark_weights,
    spec_max_len,
    speculative_generate,
    target_forward,
)
from attn_gym.warpdrive.examples.inkling_megakernel.fast import FAST
from attn_gym.warpdrive.examples.inkling_megakernel.ref import InklingCache
from attn_gym.warpdrive.examples.inkling_megakernel.spec import (
    TorchTargetBlock,
)
from attn_gym.warpdrive.examples.megakernel.spec import SpecStep

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"),
    pytest.mark.usefixtures("release_cuda_memory"),
]


@torch.no_grad()
def device_decode(weights, prompt, drafter, max_len: int, tokens: int, max_new: int, graph):
    """Speculative greedy decode with ``SpecStep`` (``spec.TorchTargetBlock`` of ``tokens``) after
    the oracle's prefill of ``prompt``, one step per run, eager or replayed from a CUDA graph,
    until ``max_new`` tokens are out: the tokens, each step's accepted drafts and the cache."""
    cache = InklingCache.empty(weights.config, max_len)
    logits, features = target_forward(weights, prompt, 0, cache, TINY_VISITS, False)
    drafter.commit(features, torch.arange(prompt.numel(), device="cuda"))
    step = SpecStep(TorchTargetBlock(weights, cache, tokens, TINY_VISITS), drafter)
    token = logits.argmax().reshape(1)
    pos = torch.tensor([prompt.numel() - 1], device="cuda", dtype=torch.int32)
    row = torch.zeros(1, 1 + tokens, device="cuda", dtype=torch.long)
    live = (token, pos, *vars(cache).values(), drafter.cache.k, drafter.cache.v, drafter.f_rnn)
    saved = [t.clone() for t in live]

    def reset():
        for tensor, value in zip(live, saved):
            tensor.copy_(value)

    run = step_runner(step, token, pos, row, graph, reset)
    out, accepted = [token.item()], []
    while len(out) < max_new:  # a step starts only while fewer than max_new tokens are out
        run()
        count, *committed = row[0].tolist()
        out += committed[:count]
        accepted.append(count - 1)
    return out[:max_new], accepted, cache


@torch.no_grad()
def test_spec_step_decodes_the_host_loop(tiny_target, tiny_drafter_dir):  # noqa: F811
    """On the random tiny target and drafter, the device step at the chat's default ``k``, eager
    and replayed from a CUDA graph, commits the tokens and accepted counts of
    ``speculative_generate``'s host loop with the same verify forward (``TorchTargetBlock``'s:
    ``target_forward`` at a device position on ``fast.FAST``) and drafter, and writes the same
    caches."""
    weights, prompt = tiny_target
    tokens = SPEC_TOKENS
    max_new = 24
    max_len = spec_max_len(PROMPT, max_new, tokens)  # attention reads whole caches
    draft = load_dspark_weights(weights, tiny_drafter_dir)
    draft_len = spec_max_len(PROMPT, max_new, draft.config.block_size)

    def drafter():
        return DSparkDrafter(draft, draft_len, tokens - 1, static=True)

    def verify(block, pos, cache):
        pos = torch.tensor([pos], device="cuda")
        return target_forward(weights, block, pos, cache, TINY_VISITS, True, FAST)

    expected = speculative_generate(
        weights, drafter(), prompt, max_new, visits=TINY_VISITS, verify=verify
    )
    eager = device_decode(weights, prompt, drafter(), max_len, tokens, max_new, graph=False)
    graph = device_decode(weights, prompt, drafter(), max_len, tokens, max_new, graph=True)
    assert eager[:2] == (expected.tokens, expected.accepted)
    assert graph[:2] == eager[:2]
    for name, tensor in vars(eager[2]).items():
        assert torch.equal(getattr(graph[2], name), tensor), name
