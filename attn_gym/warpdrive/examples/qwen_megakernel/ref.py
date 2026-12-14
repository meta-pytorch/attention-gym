"""PyTorch prefill and decode reference for dense Qwen3-0.6B, with HF's bf16 rounding boundaries.

Caches are (layer, kv_head, position, head_dim); keys are stored after head RMSNorm and
rotate-half RoPE. The LM head uses the embedding weights.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import torch
import torch.nn.functional as F

CHECKPOINT = "Qwen/Qwen3-0.6B"
ROPE_THETA = 1e6


@dataclass(frozen=True)
class QwenConfig:
    """Qwen3-0.6B geometry. Tests can use a smaller layer count and vocabulary."""

    num_layers: int = 28
    vocab_size: int = 151936
    hidden_size: ClassVar[int] = 1024
    num_q_heads: ClassVar[int] = 16
    num_kv_heads: ClassVar[int] = 8
    head_dim: ClassVar[int] = 128
    intermediate_size: ClassVar[int] = 3072
    rms_eps: ClassVar[float] = 1e-6


@dataclass(frozen=True)
class QwenWeights:
    """bf16 checkpoint tensors. Layer weights are stacked along their first dimension."""

    config: QwenConfig
    embed: torch.Tensor
    input_ln: torch.Tensor
    q_proj: torch.Tensor
    k_proj: torch.Tensor
    v_proj: torch.Tensor
    q_norm: torch.Tensor
    k_norm: torch.Tensor
    o_proj: torch.Tensor
    post_ln: torch.Tensor
    gate: torch.Tensor
    up: torch.Tensor
    down: torch.Tensor
    final_norm: torch.Tensor


LAYER_TENSORS = {
    "input_ln": "input_layernorm",
    "q_proj": "self_attn.q_proj",
    "k_proj": "self_attn.k_proj",
    "v_proj": "self_attn.v_proj",
    "q_norm": "self_attn.q_norm",
    "k_norm": "self_attn.k_norm",
    "o_proj": "self_attn.o_proj",
    "post_ln": "post_attention_layernorm",
    "gate": "mlp.gate_proj",
    "up": "mlp.up_proj",
    "down": "mlp.down_proj",
}


def load_qwen3_weights(checkpoint: str | Path | None = None, device: str | torch.device = "cuda") -> QwenWeights:
    """Load Qwen3-0.6B from the Hub or a local copy of its single-file safetensors checkpoint."""
    from safetensors import safe_open  # optional: the reference itself needs only torch

    if checkpoint is None:
        from huggingface_hub import snapshot_download

        checkpoint = snapshot_download(CHECKPOINT, allow_patterns=["config.json", "model.safetensors"])
    directory = Path(checkpoint)
    if directory.is_file():
        directory = directory.parent
    cfg = json.loads((directory / "config.json").read_text())
    config = QwenConfig(num_layers=cfg["num_hidden_layers"], vocab_size=cfg["vocab_size"])
    expected = {
        "model_type": "qwen3", "tie_word_embeddings": True, "hidden_act": "silu",
        "hidden_size": config.hidden_size, "intermediate_size": config.intermediate_size,
        "num_attention_heads": config.num_q_heads, "num_key_value_heads": config.num_kv_heads,
        "head_dim": config.head_dim, "rms_norm_eps": config.rms_eps,
    }  # fmt: skip
    for key, value in expected.items():
        if cfg.get(key) != value:
            raise ValueError(f"expected Qwen3-0.6B {key}={value!r}, got {cfg.get(key)!r}")
    if (
        cfg.get("attention_bias")
        or cfg.get("use_sliding_window")
        or "sliding_attention" in (cfg.get("layer_types") or [])
    ):
        raise ValueError("expected Qwen3-0.6B full attention without a projection bias")
    rope = cfg.get("rope_scaling") or cfg.get("rope_parameters") or {}
    if (
        rope.get("rope_type", rope.get("type", "default")) != "default"
        or rope.get("rope_theta", cfg.get("rope_theta")) != ROPE_THETA
    ):
        raise ValueError(f"expected Qwen3-0.6B unscaled RoPE with base {ROPE_THETA:g}")
    device = torch.device(device)
    with safe_open(str(directory / "model.safetensors"), framework="pt", device="cpu") as source:

        def load(name: str) -> torch.Tensor:
            value = source.get_tensor(name + ".weight")
            # Direct CUDA copies from the file mapping are slow on GB10. Stage just this tensor.
            if device.type == "cuda":
                value = value.pin_memory()
            return value.to(device=device, dtype=torch.bfloat16)

        return QwenWeights(
            config=config,
            embed=load("model.embed_tokens"),
            final_norm=load("model.norm"),
            **{
                name: torch.stack([load(f"model.layers.{i}.{suffix}") for i in range(config.num_layers)])
                for name, suffix in LAYER_TENSORS.items()
            },
        )


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    # HF rounds the normalized activation to x.dtype before the weight multiply.
    acc = x.to(torch.float64 if x.dtype == torch.float64 else torch.float32)
    normalized = acc * torch.rsqrt(acc.square().mean(-1, keepdim=True) + eps)
    return weight * normalized.to(x.dtype)


def rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    rotated = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return x * cos + rotated * sin


def rope_cos_sin(config: QwenConfig, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate-half RoPE cos and sin in fp32, each (len(positions), head_dim)."""
    dim = config.head_dim
    pos_freqs = ROPE_THETA ** (torch.arange(0, dim, 2, device=positions.device).float() / dim)
    inv_freq = 1.0 / pos_freqs
    freqs = positions[:, None] * inv_freq[None, :]
    angles = torch.cat((freqs, freqs), dim=-1)
    return angles.cos(), angles.sin()


@torch.no_grad()
def decode_step_ref(
    weights: QwenWeights,
    tokens: torch.Tensor,
    pos: int,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Decode a token or prefill a prefix starting at ``pos``; return the last token's fp32 logits.

    Weights are upcast exactly, a layer at a time. An fp32 step on the same bf16 caches as a
    bf16 step measures just the error of that step, not accumulated error in the KV prefix.
    """
    config = weights.config
    count = tokens.numel()
    x = F.embedding(tokens.reshape(-1), weights.embed).to(dtype)
    positions = torch.arange(pos, pos + count, device=x.device, dtype=torch.float32)
    cos, sin = (t.to(dtype)[:, None, :] for t in rope_cos_sin(config, positions))
    group = config.num_q_heads // config.num_kv_heads
    for layer in range(config.num_layers):
        w = {name: getattr(weights, name)[layer].to(dtype) for name in LAYER_TENSORS}
        norm = rms_norm(x, w["input_ln"], config.rms_eps)
        q = F.linear(norm, w["q_proj"]).view(count, config.num_q_heads, config.head_dim)
        k = F.linear(norm, w["k_proj"]).view(count, config.num_kv_heads, config.head_dim)
        v = F.linear(norm, w["v_proj"]).view(count, config.num_kv_heads, config.head_dim)
        q = rope(rms_norm(q, w["q_norm"], config.rms_eps), cos, sin).transpose(0, 1)
        k = rope(rms_norm(k, w["k_norm"], config.rms_eps), cos, sin).transpose(0, 1)
        k_cache[layer, :, pos : pos + count].copy_(k)
        v_cache[layer, :, pos : pos + count].copy_(v.transpose(0, 1))
        keys = k_cache[layer, :, : pos + count].to(dtype).repeat_interleave(group, dim=0)
        values = v_cache[layer, :, : pos + count].to(dtype).repeat_interleave(group, dim=0)
        outputs = []
        # Bound the prefill score matrix without changing the softmax over keys.
        for start in range(0, count, 256):
            end = min(start + 256, count)
            scores = (q[:, start:end] @ keys.transpose(-1, -2)) * config.head_dim**-0.5
            if count > 1:
                key_positions = torch.arange(pos + count, device=x.device)
                mask = key_positions[None, :] > positions[start:end, None]
                scores = scores.masked_fill(mask[None, :, :], torch.finfo(dtype).min)
            softmax_dtype = torch.float64 if dtype == torch.float64 else torch.float32
            probs = F.softmax(scores, dim=-1, dtype=softmax_dtype).to(dtype)
            outputs.append(probs @ values)
        attention = torch.cat(outputs, dim=1).transpose(0, 1).reshape(count, -1)
        x = x + F.linear(attention, w["o_proj"])
        norm = rms_norm(x, w["post_ln"], config.rms_eps)
        x = x + F.linear(F.silu(F.linear(norm, w["gate"])) * F.linear(norm, w["up"]), w["down"])
    x = rms_norm(x[-1:], weights.final_norm.to(dtype), config.rms_eps)
    return F.linear(x, weights.embed.to(dtype)).reshape(-1).float()


def make_decode_state(
    weights: QwenWeights, ctx_len: int, max_len: int, seed: int = 0
) -> tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor, int]:
    """Prefill a seeded prompt. Return its caches, greedy next token and next position."""
    if not 0 < ctx_len < max_len:
        raise ValueError("require 0 < ctx_len < max_len (space for at least one decode token)")
    config = weights.config
    device = weights.embed.device
    shape = (config.num_layers, config.num_kv_heads, max_len, config.head_dim)
    k_cache = torch.empty(shape, device=device, dtype=torch.bfloat16)
    v_cache = torch.empty_like(k_cache)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    tokens = torch.randint(config.vocab_size, (ctx_len,), generator=generator, device="cpu").to(device)
    logits = decode_step_ref(weights, tokens, 0, k_cache, v_cache)
    return (k_cache, v_cache), logits.argmax(), ctx_len


def compare_logits(
    test_logits: torch.Tensor,
    ref_bf16_logits: torch.Tensor,
    ref_fp32_logits: torch.Tensor,
    *,
    error_factor: float = 2.0,
) -> dict[str, float | bool]:
    """Against the same fp32 oracle, require max and RMS error within ``error_factor`` times
    eager bf16's, plus fp32 roundoff. At a near-tie either greedy token can win: the oracle
    must score the test's choice within that max-error budget of eager's choice.
    """
    test, bf16, high = (x.double() for x in (test_logits, ref_bf16_logits, ref_fp32_logits))
    allowance = torch.finfo(torch.float32).eps * max(1.0, high.abs().max().item())
    test_error, eager_error = test - high, bf16 - high
    test_max, eager_max = test_error.abs().max().item(), eager_error.abs().max().item()
    test_rms, eager_rms = (x.square().mean().sqrt().item() for x in (test_error, eager_error))
    argmax_match = bool(test.argmax() == bf16.argmax())
    argmax_ok = bool(high[test.argmax()] >= high[bf16.argmax()] - error_factor * eager_max)
    return {
        "argmax_match": argmax_match,
        "argmax_ok": argmax_ok,
        "test_fp32_max_err": test_max,
        "bf16_fp32_max_err": eager_max,
        "test_fp32_rms_err": test_rms,
        "bf16_fp32_rms_err": eager_rms,
        "max_error_ratio": test_max / max(eager_max, allowance),
        "rms_error_ratio": test_rms / max(eager_rms, allowance),
        "passed": bool(torch.isfinite(test).all())
        and argmax_ok
        and test_max <= error_factor * eager_max + allowance
        and test_rms <= error_factor * eager_rms + allowance,
    }
