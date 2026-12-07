"""Staged, fused-half and visit decode from an oracle prefill through ring wrap and rollback."""

import sys
from dataclasses import fields, is_dataclass, replace

import pytest
import torch

from attn_gym.warpdrive.examples.bench_support import capture
from attn_gym.warpdrive.examples.megakernel.chat import SYNC_EVERY
from attn_gym.warpdrive.examples.qwen4_megakernel import chat, fast, geometry, ref
from attn_gym.warpdrive.examples.qwen4_megakernel.runner import Qwen4Megakernel
from attn_gym.warpdrive.examples.qwen_megakernel.ref import compare_logits

pytestmark = pytest.mark.skipif(
    not geometry.runs_on(torch.device("cuda")), reason="Qwen4 megakernel requires SM100"
)


def fp32_copy(value):
    """Promote the oracle's quantized inputs, keeping integer IDs and independent cache storage."""
    if isinstance(value, torch.Tensor):
        return value.to(torch.float32 if value.is_floating_point() else value.dtype, copy=True)
    if isinstance(value, tuple):
        return tuple(fp32_copy(x) for x in value)
    if is_dataclass(value):
        return replace(value, **{f.name: fp32_copy(getattr(value, f.name)) for f in fields(value)})
    return value


@torch.no_grad()
@pytest.mark.parametrize(
    ("layer_mode", "kernel_stages"),
    [
        (None, None),
        ("staged", None),
        (None, frozenset()),
        ("halves", None),
        ("visit", None),
        (("attention", "mlp", "visit", "staged"), None),
    ],
    ids=["default", "staged", "torch-stages", "halves", "visit", "mixed-layers"],
)
def test_step_matches_greedy_and_rewinds(layer_mode, kernel_stages, record_compiles):
    config = ref.KERNEL_TEST_CONFIG
    weights = ref.random_weights(config, seed=0)
    baseline, eager, graphed = (ref.Qwen4Cache.empty(config, 64) for _ in range(3))
    decoder, replay_decoder = (
        Qwen4Megakernel(weights, cache, layer_mode=layer_mode, kernel_stages=kernel_stages)
        for cache in (eager, graphed)
    )
    pos = torch.zeros(1, device="cuda", dtype=torch.int32)
    token = torch.zeros(1, device="cuda", dtype=torch.int64)
    graph_pos, graph_token = pos.clone(), token.clone()

    weights_fp32 = fp32_copy(weights)

    def check_step_logits(actual: torch.Tensor) -> torch.Tensor:
        # Start both oracles on the same history; only the BF16 oracle advances the baseline.
        # Max and RMS errors against FP32 must each be within 2x eager BF16's + roundoff.
        high = ref.forward_tokens(weights_fp32, token, pos, fp32_copy(baseline))
        expected = ref.forward_tokens(weights, token, pos, baseline)
        metrics = compare_logits(actual, expected, high)
        assert metrics["passed"], metrics
        return expected

    declared = set(decoder.kernels())
    modules = {sys.modules[type(stage).__module__] for stage in decoder.stage_runners}
    modules.update(sys.modules[fn.__module__] for fn, *_ in declared)
    calls = record_compiles(*modules)
    first_logits = decoder.step(token, pos)
    assert calls == declared
    assert first_logits.argmax() == check_step_logits(first_logits).argmax()

    def graph_step():
        scores = replay_decoder.step(graph_token, graph_pos)
        graph_token.copy_(scores.argmax())
        graph_pos.add_(1)

    graph = capture(graph_step, reps=1)
    prompt = torch.tensor([2, 17, 8, 51, 13], device="cuda")
    for cache in (baseline, eager, graphed):
        first = ref.forward_tokens(weights, prompt, 0, cache)
    token.copy_(first.argmax())
    graph_token.copy_(token)
    graph_pos.fill_(prompt.numel())
    rewind = ref.CONV_RING + 1  # inside an index group, across both ring wraps
    original = []
    for step in range(prompt.numel(), rewind + SYNC_EVERY):
        pos.fill_(step)
        logits = decoder.step(token, pos)
        expected = (
            check_step_logits(logits)
            if step == prompt.numel()
            else fast.decode_step(weights, token, pos, baseline)
        )
        graph.graph.replay()
        torch.testing.assert_close(replay_decoder.logits, logits, atol=0, rtol=0)
        if step == rewind:
            rewind_token = token.clone()
        if step >= rewind:
            original.append(logits.clone())
        token.copy_(expected.argmax())
        assert graph_token.item() == token.item(), (
            f"position {step}: expected {token.item()}, got {graph_token.item()}; "
            f"oracle top two: {expected.topk(2)}; max logit error: {(logits - expected).abs().max()}"
        )

    # Overwrite eight discarded positions with a different branch. Its future cache rows
    # must not affect the original branch when the chat rewinds inside a group.
    graph_pos.fill_(rewind)
    graph_token.copy_((rewind_token + 1) % config.vocab_size)
    for _ in original:
        graph.graph.replay()
    graph_pos.fill_(rewind)
    graph_token.copy_(rewind_token)
    for scores in original:
        graph.graph.replay()
        torch.testing.assert_close(replay_decoder.logits, scores, atol=0, rtol=0)


@torch.no_grad()
def test_cache_capacity_changes_neither_logits_nor_compiles():
    """The default schedule on a 524288-token cache decodes the bits of a cache that ends at
    the stepped positions, with the same compiled kernels: capacity only sizes the indexed
    half's row table (past 32768 groups, another front and a deeper merge tree) and scratch."""
    config = ref.KERNEL_TEST_CONFIG
    weights = ref.random_weights(config, seed=0)
    used = 8200  # 2050 groups: both sides of the 2048 that one CTA selects from
    rng = torch.Generator(device="cuda").manual_seed(3)
    small, large = ref.Qwen4Cache.empty(config, used), ref.Qwen4Cache.empty(config, 524288)
    small.tokens.random_(config.vocab_size, generator=rng)
    large.tokens[:used] = small.tokens
    for name in ("conv", "state", "ple_conv"):
        getattr(large, name).copy_(getattr(small, name).normal_(generator=rng))
    by_position = ("k", "v", "index_k", "index_groups")  # (..., positions or groups, dim)
    for name in by_position:
        history, longer = getattr(small, name).normal_(generator=rng), getattr(large, name)
        longer.fill_(float("nan"))  # rows past the shorter cache must never be read
        longer[..., : history.shape[-2], :] = history

    token = torch.zeros(1, device="cuda", dtype=torch.int64)
    pos = torch.zeros(1, device="cuda", dtype=torch.int32)
    logits, kernels, compiled = [], [], []
    for cache in (small, large):
        decoder = Qwen4Megakernel(weights, cache)
        steps = []
        # Dense, 513 groups, 2048 groups, then a merge of 2049 and (at the last row) 2050.
        for step in (1, 2051, 8191, 8195, 8196, used - 1):
            pos.fill_(step)
            token.fill_(step % config.vocab_size)
            steps.append(decoder.step(token, pos).clone())
        logits.append(torch.stack(steps))
        kernels.append(decoder.kernels())
        compiled.append([fn.cache_info() for fn, *_ in kernels[-1]])
    assert kernels[0] == kernels[1]
    for shorter, longer in zip(*compiled):  # the longer cache's launches hit, none compiled
        assert longer.currsize == shorter.currsize and longer.hits > shorter.hits
    torch.testing.assert_close(logits[1], logits[0], rtol=0, atol=0)
    for name in by_position:
        history, longer = getattr(small, name), getattr(large, name)
        rows = history.shape[-2]
        torch.testing.assert_close(longer[..., :rows, :], history, rtol=0, atol=0)
        assert longer[..., rows:, :].isnan().all()


@torch.no_grad()
def test_megakernel_chat_prefills_short_prompts_through_the_step(monkeypatch):
    """Short prompts replay the captured decode step per token: their logits and caches equal
    eager steps', for a first turn and a continuation; longer ones take the oracle."""
    config = ref.KERNEL_TEST_CONFIG
    weights = ref.random_weights(config, seed=0)
    caches = [ref.Qwen4Cache.empty(config, 64) for _ in range(2)]
    backend = chat.Megakernel(weights, caches[0])
    stepped = Qwen4Megakernel(weights, caches[1])
    pos = torch.zeros(1, device="cuda", dtype=torch.int32)
    turns = ([2, 17, 8, 51, 13], [7, 1, 30])
    start = 0
    for ids in turns:
        logits = backend.prefill(ids, start)
        for i, token in enumerate(ids):
            pos.fill_(start + i)
            expected = stepped.step(torch.tensor([token], device="cuda"), pos)
        torch.testing.assert_close(logits, expected, atol=0, rtol=0)
        start += len(ids)
    torch.testing.assert_close(caches[0].state, caches[1].state, atol=0, rtol=0)
    torch.testing.assert_close(caches[0].k, caches[1].k, atol=0, rtol=0)

    monkeypatch.setattr(chat, "ORACLE_PREFILL", 2)
    oracle = ref.forward_tokens(weights, torch.tensor(turns[1], device="cuda"), 5, caches[1])
    torch.testing.assert_close(backend.prefill(turns[1], 5), oracle, atol=0, rtol=0)
