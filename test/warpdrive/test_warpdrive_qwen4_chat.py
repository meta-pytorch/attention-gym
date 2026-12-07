"""Qwen4 chat selection and the torch step on a tiny, checkpoint-free hybrid decoder."""

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from typer.testing import CliRunner

from attn_gym.warpdrive.examples.megakernel.chat import SYNC_EVERY, ChatOptions, app, family_module
from attn_gym.warpdrive.examples.qwen4_megakernel import chat, fast, ref


@pytest.fixture
def checkpoint(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}))
    return tmp_path


def test_cli_loads_qwen4_on_the_megakernel_backend(checkpoint, monkeypatch):
    assert family_module(str(checkpoint)) is chat
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (10, 0))
    loaded = []

    class Loaded(Exception):
        pass

    def load_model(path, options):
        loaded.append((path, options))
        raise Loaded

    monkeypatch.setattr(chat, "load_chat_model", load_model)
    result = CliRunner().invoke(app, ["--model", str(checkpoint), "--thinking"])
    assert isinstance(result.exception, Loaded), result.output
    assert loaded == [(checkpoint, ChatOptions("megakernel", thinking=True))]


@pytest.mark.parametrize(
    ("args", "capability", "error"),
    [
        (["--backend", "unknown"], (10, 0), "Qwen4 backends"),
        (["--max-len", "33"], (10, 0), "multiple of 4"),
        (["--max-len", "1048580"], (10, 0), "1048576"),
        (["--backend", "visit"], (9, 0), "SM100"),
    ],
)
def test_cli_rejects_qwen4_options_before_loading(
    checkpoint, args, capability, error, monkeypatch
):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)
    monkeypatch.setattr(chat, "load_chat_model", lambda *_: pytest.fail("loaded invalid model"))
    result = CliRunner().invoke(app, ["--model", str(checkpoint), *args])
    assert result.exit_code == 2 and error in result.output, result.output


@pytest.mark.parametrize(
    ("text", "thinking", "expected"),
    [
        ("plain", False, {"content": "plain"}),
        ("why</think>answer", True, {"reasoning_content": "why", "content": "answer"}),
        ("still thinking", True, {"reasoning_content": "still thinking", "content": ""}),
    ],
)
def test_reply_history_separates_reasoning_from_the_answer(text, thinking, expected):
    assert chat.assistant_message(text, thinking) == {"role": "assistant", **expected}


@pytest.mark.parametrize("start,count", [(13, 4103), (524000, 277)])
def test_long_prefill_respects_oracle_workspace_and_cached_prefix(monkeypatch, start, count):
    # A bounded stand-in for the oracle: writes from the supplied position just as its KV
    # cache does, and returns a result over the full prefix (not just the final chunk).
    heads = 16
    ids = list(range(count))
    cache = torch.full((start + len(ids),), -1)

    def forward(weights, tokens, pos, cache):
        assert len(tokens) <= 2048
        size = heads * len(tokens) * (pos + len(tokens)) * 4
        assert size <= 2 << 30, "oracle fp32 attention scores exceed the workspace budget"
        cache[pos : pos + len(tokens)] = tokens
        return cache[: pos + len(tokens)].sum()

    monkeypatch.setattr(ref, "forward_tokens", forward)
    config = SimpleNamespace(num_q_heads=heads, index_group=4)
    backend = chat.Reference(SimpleNamespace(embed=cache, config=config), cache)
    assert backend.prefill(ids, start).item() == sum(ids) - start
    assert cache.tolist() == [-1] * start + ids


@pytest.fixture(scope="module")
def weights():
    if not torch.cuda.is_available() or not 9 <= torch.cuda.get_device_capability()[0] <= 11:
        pytest.skip("grouped_mm is capturable on SM90-SM110 only")
    return tiny_weights()


def tiny_weights() -> ref.Qwen4Weights:
    """Two layers: PLE + GDN, then indexed attention. No HF modeling or checkpoint needed."""
    config = ref.Qwen4Config(
        hidden_size=64, vocab_size=96, eos_token_id=1, layer_types=(ref.LINEAR, ref.INDEXED),
        hc_count=2, hc_lowrank=8, num_q_heads=4, num_kv_heads=2, head_dim=16, rotary_dim=8,
        linear_k_heads=1, linear_v_heads=2, linear_k_dim=16, linear_v_dim=16,
        index_heads=2, index_head_dim=8, index_budget=8, num_experts=4, experts_per_token=2,
        moe_intermediate_size=32, shared_intermediate_size=32, ple_layers=(0,),
        ple_embed_dim=64, heads_per_ngram=1,
    )  # fmt: skip
    return ref.random_weights(config, seed=123)


@torch.no_grad()
def test_grouped_experts_keep_bf16_additions_in_expert_order(weights):
    """Small contributions between two large, cancelling experts round away in bf16."""
    h = weights.config.hidden_size
    config = replace(weights.config, experts_per_token=4, moe_intermediate_size=h)
    w = weights.layers[0].moe
    eye = torch.eye(h, device=w.down.device, dtype=w.down.dtype)
    scales = eye.new_tensor([512, 1, 1, -512])
    w = replace(
        w,
        router=torch.zeros_like(w.router),  # uniform weights over all four experts
        gate_up=torch.cat([eye, eye]).repeat(4, 1, 1),
        down=scales[:, None, None] * eye,
    )
    x = eye.new_tensor([1, 2, 3])[:, None].expand(-1, h)
    torch.testing.assert_close(
        fast.grouped_moe(config, w, x), ref.moe(config, w, x), atol=0, rtol=0
    )


@torch.no_grad()
def test_fast_greedy_decode_matches_oracle_and_graph_replay(weights):
    """Replay two steps at changing positions across a wrap of both persistent rings."""
    config = weights.config
    oracle, eager, captured = (ref.Qwen4Cache.empty(config, 64) for _ in range(3))
    prompt = torch.tensor([2, 17, 8, 1, 51], device="cuda")
    graph_token = torch.zeros(1, device="cuda", dtype=torch.long)
    pos = torch.zeros(1, device="cuda", dtype=torch.int32)

    def two_steps():
        logits = []
        for _ in range(2):
            out = fast.decode_step(weights, graph_token, pos, captured)
            graph_token.copy_(out.argmax())
            pos.add_(1)
            logits.append(out)
        return torch.stack(logits)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        two_steps()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graphed = two_steps()

    for cache in (oracle, eager, captured):
        prefill = ref.forward_tokens(weights, prompt, 0, cache)
    token = prefill.argmax().reshape(1)
    graph_token.copy_(token)
    pos.fill_(prompt.numel())
    for i in range(0, ref.CONV_RING + 2, 2):
        graph.replay()
        for j in range(2):
            t = prompt.numel() + i + j
            expected = ref.forward_tokens(weights, token, t, oracle)
            logits = fast.decode_step(weights, token, pos.new_tensor([t]), eager)
            torch.testing.assert_close(graphed[j], logits, atol=0, rtol=0)
            # Both return bf16 LM-head products cast to fp32; allow a few ulps of the
            # row's scale for different reduction orders in grouped GEMM and masked attention.
            atol = 4 * torch.finfo(torch.bfloat16).eps * expected.abs().max().item()
            torch.testing.assert_close(logits, expected, atol=atol, rtol=0)
            token = expected.argmax().reshape(1)
            assert logits.argmax() == token[0], f"greedy token at position {t}"


@torch.no_grad()
def test_prefill_rewinds_after_eight_discarded_steps(weights):
    config = weights.config
    clean, overrun = (ref.Qwen4Cache.empty(config, 64) for _ in range(2))
    length = ref.CONV_RING + 1  # wrapped rings and an unfinished indexer group
    rng = torch.Generator().manual_seed(2)
    prefix, discarded, suffix = (
        torch.randint(config.vocab_size, (length + SYNC_EVERY + 5,), generator=rng)
        .cuda()
        .split([length, SYNC_EVERY, 5])
    )
    for cache in (clean, overrun):
        ref.forward_tokens(weights, prefix, 0, cache)
    for i, token in enumerate(discarded):
        pos = torch.tensor([length + i], device="cuda", dtype=torch.int32)
        fast.decode_step(weights, token.reshape(1), pos, overrun)
    expected = ref.forward_tokens(weights, suffix, length, clean, all_logits=True)
    actual = ref.forward_tokens(weights, suffix, length, overrun, all_logits=True)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
