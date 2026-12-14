"""Dense Qwen3 decode on a small random model and the locally cached 0.6B checkpoint."""

from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("cutlass.cute")

from attn_gym._backends.arch import cuda_runs_sm100_kernels
from attn_gym.warpdrive.examples.qwen_megakernel.core import compile_megakernel
from attn_gym.warpdrive.examples.qwen_megakernel.ref import (
    CHECKPOINT,
    QwenConfig,
    QwenWeights,
    compare_logits,
    decode_step_ref,
    load_qwen3_weights,
    make_decode_state,
)
from attn_gym.warpdrive.examples.qwen_megakernel.runner import QwenMegakernel

pytestmark = pytest.mark.usefixtures("release_cuda_memory")


@pytest.fixture(autouse=True)
def require_decode_gpu() -> None:
    if not cuda_runs_sm100_kernels() and not (
        torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 1)
    ):
        pytest.skip("requires an SM100-family GPU or SM121")


def tiny_weights() -> QwenWeights:
    config = QwenConfig(num_layers=3, vocab_size=4096)
    layers, h, d = config.num_layers, config.hidden_size, config.head_dim
    q, kv, inter = config.num_q_heads * d, config.num_kv_heads * d, config.intermediate_size
    generator = torch.Generator(device="cuda").manual_seed(0)

    def randn(*shape: int) -> torch.Tensor:
        return torch.randn(shape, device="cuda", generator=generator)

    def norm(*shape: int) -> torch.Tensor:
        return (1 + 0.1 * randn(*shape)).bfloat16()

    def proj(out_features: int, in_features: int) -> torch.Tensor:
        return (randn(layers, out_features, in_features) * in_features**-0.5).bfloat16()

    return QwenWeights(
        config=config,
        embed=randn(config.vocab_size, h).bfloat16(), final_norm=norm(h),
        input_ln=norm(layers, h), post_ln=norm(layers, h), q_norm=norm(layers, d), k_norm=norm(layers, d),
        q_proj=proj(q, h), k_proj=proj(kv, h), v_proj=proj(kv, h), o_proj=proj(h, q),
        gate=proj(inter, h), up=proj(inter, h), down=proj(h, inter),
    )  # fmt: skip


def test_decode_steps_random_weights() -> None:
    """Across the KV block boundary at position 128, check logits and new cache rows against
    bf16 and fp32 PyTorch. Extra cache capacity must reuse the compile and change no bit.
    """
    weights = tiny_weights()
    max_len = 256
    caches, token, start = make_decode_state(weights, 127, max_len, seed=127)
    for cache in caches:
        cache[:, :, start:] = float("nan")
    compile_megakernel.cache_clear()
    runner = QwenMegakernel(weights, max_len)
    larger = QwenMegakernel(weights, 2 * max_len)
    errors, ref_errors = [], []
    for pos in range(start, start + 3):
        # Teacher forcing: both oracles and both runners start with the same cache prefix.
        ours, eager, high = ([c.clone() for c in caches] for _ in range(3))
        padded = [F.pad(c, (0, 0, 0, max_len), value=float("nan")) for c in caches]
        logits = runner.decode(token, pos, *ours)
        assert logits.shape == (weights.config.vocab_size,) and logits.dtype == torch.float32
        assert torch.equal(logits, larger.decode(token, pos, *padded))
        bf16 = decode_step_ref(weights, token, pos, *eager)
        fp32 = decode_step_ref(weights, token, pos, *high, dtype=torch.float32)
        metrics = compare_logits(logits, bf16, fp32)
        # Bound max error per step, and RMS error accumulated over steps, relative to eager.
        assert metrics["test_fp32_max_err"] <= 3 * metrics["bf16_fp32_max_err"], metrics
        top2 = fp32.topk(2).values
        if top2[0] - top2[1] > 0.5:
            assert logits.argmax() == fp32.argmax(), metrics
        errors.append(metrics["test_fp32_rms_err"])
        ref_errors.append(metrics["bf16_fp32_rms_err"])
        for cache, old, low, exact in zip(ours, caches, eager, high):
            assert torch.equal(cache[:, :, :pos], old[:, :, :pos])
            assert cache[:, :, pos + 1 :].isnan().all()
            row, ref_row, exact_row = (c[:, :, pos].float() for c in (cache, low, exact))
            assert (row - exact_row).norm() <= 2 * (ref_row - exact_row).norm()
        caches, token = high, fp32.argmax()
    assert sum(errors) <= 2 * sum(ref_errors), (errors, ref_errors)
    info = compile_megakernel.cache_info()
    assert info.currsize == 1 and info.hits + info.misses == 6  # three positions, two capacities


def test_graph_replays_across_multiple_kv_blocks() -> None:
    """Two KV blocks per split, a partial tail, and empty splits. Replays advance both device inputs."""
    weights = tiny_weights()
    max_len = 1152
    caches, token, start = make_decode_state(weights, 1089, max_len)
    for cache in caches:
        cache[:, :, start:] = float("nan")
    replay_caches = [c.clone() for c in caches]
    eager = QwenMegakernel(weights, max_len)
    captured = QwenMegakernel(weights, max_len)
    captured.decode(token, start, *[c.clone() for c in caches])  # warm; sets step_info and completes epoch 1
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured.launch(*replay_caches)
        captured.step_info[0].copy_(captured.logits.argmax())
        captured.step_info[1].add_(1)

    for step in range(2):
        pos = start + step
        low = decode_step_ref(weights, token, pos, *[c.clone() for c in caches])
        high = decode_step_ref(weights, token, pos, *[c.clone() for c in caches], dtype=torch.float32)
        expected = eager.decode(token, pos, *caches)
        graph.replay()
        assert torch.equal(captured.logits, expected)
        metrics = compare_logits(captured.logits, low, high)
        assert metrics["passed"], metrics
        for replay, cache in zip(replay_caches, caches):
            assert torch.equal(replay[:, :, : pos + 1], cache[:, :, : pos + 1])
            assert replay[:, :, pos + 1 :].isnan().all()
        assert captured.state.tolist() == [2 + step, *([0] * len(captured.tables))]
        token = expected.argmax()
        assert captured.step_info.tolist() == [token.item(), pos + 1]


def test_decode_real_checkpoint() -> None:
    """All 28 layers and the full vocabulary; never download in the test suite."""
    hub = pytest.importorskip("huggingface_hub")
    pytest.importorskip("safetensors")
    checkpoint = hub.try_to_load_from_cache(CHECKPOINT, "model.safetensors")
    if not isinstance(checkpoint, str) or not Path(checkpoint).with_name("config.json").is_file():
        pytest.skip(f"{CHECKPOINT} weights and config are not in the local HF cache")
    weights = load_qwen3_weights(checkpoint)
    caches, token, pos = make_decode_state(weights, 1024, 1088)
    ref = decode_step_ref(weights, token, pos, *caches)
    high = decode_step_ref(weights, token, pos, *caches, dtype=torch.float32)
    for cache in caches:
        cache[:, :, pos:] = float("nan")
    logits = QwenMegakernel(weights, 1088).decode(token, pos, *caches)
    metrics = compare_logits(logits, ref, high)
    assert metrics["passed"], metrics
