"""Random Qwen4-35B-A3B analogue for checkpoint and HF eager-decoder parity tests."""

import inspect
import json
from pathlib import Path
from types import ModuleType

import pytest
import torch

from attn_gym.warpdrive.examples.qwen4_megakernel.ref import weights_from_hf


def transformers_qwen4() -> ModuleType:
    return pytest.importorskip(
        "transformers.models.qwen4_moe.modeling_qwen4_moe",
        reason="needs transformers main with Qwen4MoeForCausalLM",
    )


def tiny_hf_model():
    modeling = transformers_qwen4()
    from transformers import AutoModelForCausalLM

    config = modeling.Qwen4MoeTextConfig(
        hidden_size=256, num_hidden_layers=8,
        layer_types=(["linear_attention"] * 3 + ["indexed_attention"]) * 2,
        hc_count=4, hc_lowrank=32,
        num_attention_heads=4, num_key_value_heads=2, head_dim=64,
        rope_parameters={"rope_type": "default", "rope_theta": 10_000_000,
                         "partial_rotary_factor": 0.25, "mrope_section": [3, 3, 2]},
        indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=32,
        indexer_budget=8, indexer_compress_ratio=4,
        linear_num_key_heads=2, linear_num_value_heads=4,
        linear_key_head_dim=32, linear_value_head_dim=32,
        num_experts=8, num_experts_per_tok=2, moe_intermediate_size=64,
        shared_expert_intermediate_size=64, output_gate_type="sigmoid",
        ple_layer_ids=[2], ple_embed_dim=256, heads_per_ngram=8,
        ngram_vocab_size_base=128, split_ngram_parts=16,
        vocab_size=512, eos_token_id=1,
    )  # fmt: skip
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(0)
        model = AutoModelForCausalLM.from_config(
            config,
            dtype=torch.bfloat16,
            attn_implementation="eager",
            experts_implementation="eager",
        )
        # HF initializes the RMSNorm offsets and the PLE convolution to zero.
        for param in model.parameters():
            if param.abs().max() == 0:
                param.normal_(0, 0.5)
    return model.cuda().eval()


def force_torch_gdn(monkeypatch: pytest.MonkeyPatch) -> None:
    """Bypass HF's dispatch to installed FLA/causal-conv1d for the duration of the test."""
    modeling = transformers_qwen4()
    for name in (
        "torch_chunk_gated_delta_rule",
        "torch_recurrent_gated_delta_rule",
        "causal_conv1d_fn",
        "causal_conv1d_update",
    ):
        monkeypatch.setattr(modeling, name, inspect.unwrap(getattr(modeling, name)))


def tiny_models(monkeypatch: pytest.MonkeyPatch):
    """The same bf16 weights as HF's eager text decoder and as the torch oracle."""
    force_torch_gdn(monkeypatch)
    hf = tiny_hf_model()
    return hf, weights_from_hf(hf)


def save_tiny_checkpoint(hf, path: Path) -> Path:
    """Save in the published multimodal checkpoint's naming, including row-sharded PLE."""
    from safetensors.torch import load_file, save_file

    # HF's default save splits both PLE and the experts; the released experts stay packed.
    hf.save_pretrained(path, save_original_format=False)
    filename = path / "model.safetensors"
    state = {}
    for name, tensor in load_file(filename).items():
        if name.startswith("model."):
            name = "model.language_model." + name.removeprefix("model.")
        if name.endswith("ngram_embedding.weight"):
            for part, shard in enumerate(tensor.chunk(hf.config.split_ngram_parts)):
                state[f"{name.removesuffix('.weight')}.shard_{part}.weight"] = shard
        else:
            state[name] = tensor
    save_file(state, filename, metadata={"format": "pt"})
    text_config = hf.config.to_dict()
    text_config["layer_types"] = [
        "full_attention" if kind == "indexed_attention" else kind for kind in hf.config.layer_types
    ]
    (path / "config.json").write_text(
        json.dumps({"model_type": "qwen4_moe", "text_config": text_config})
    )
    return path
