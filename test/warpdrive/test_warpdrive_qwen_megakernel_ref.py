"""Check the bf16 PyTorch reference against an independent Hugging Face Qwen3 model."""

from pathlib import Path

import pytest
import torch

from attn_gym.warpdrive.examples.qwen_megakernel.ref import compare_logits, decode_step_ref, load_qwen3_weights


@torch.no_grad()
def test_reference_prefill_and_decode_match_hf(tmp_path: Path) -> None:
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("safetensors")
    torch.manual_seed(0)
    config = transformers.Qwen3Config(
        hidden_size=1024, num_hidden_layers=1, num_attention_heads=16, num_key_value_heads=8,
        head_dim=128, intermediate_size=3072, vocab_size=512, tie_word_embeddings=True, rope_theta=1e6,
    )  # fmt: skip
    transformers.Qwen3ForCausalLM(config).save_pretrained(tmp_path)
    # Loading in bf16 (rather than calling .bfloat16()) preserves HF's fp32 rotary frequencies.
    model = transformers.Qwen3ForCausalLM.from_pretrained(tmp_path, dtype=torch.bfloat16, attn_implementation="eager")
    weights = load_qwen3_weights(tmp_path, device="cpu")
    tokens = torch.tensor([17, 23, 105, 29, 14])
    shape = (config.num_hidden_layers, config.num_key_value_heads, len(tokens) + 2, config.head_dim)
    caches = [torch.full(shape, float("nan"), dtype=torch.bfloat16) for _ in range(2)]
    pos = 0
    past = None
    for _ in range(3):  # prefill, then decode two tokens
        logits = decode_step_ref(weights, tokens, pos, *caches)
        output = model(tokens[None], past_key_values=past, use_cache=True)
        expected = output.logits[0, -1].float()
        torch.testing.assert_close(logits, expected, atol=0.02, rtol=0.02)
        pos += tokens.numel()
        past, tokens = output.past_key_values, expected.argmax().view(1)


def test_error_budget_accepts_either_token_of_a_near_tie() -> None:
    high = torch.tensor([8.0, 7.99, 2.0, 1.0])
    eager = torch.tensor([7.97, 8.0, 2.05, 0.95])
    test = torch.tensor([8.01, 7.98, 2.0, 1.04])
    metrics = compare_logits(test, eager, high)
    assert not metrics["argmax_match"] and metrics["passed"], metrics
    assert not compare_logits(high.flip(0), eager, high)["passed"]
    assert not compare_logits(torch.full_like(high, float("nan")), eager, high)["passed"]
