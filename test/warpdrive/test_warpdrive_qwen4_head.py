"""Qwen4 row scheduling, four-stream rounding boundaries and one-time shape checks."""

from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F

from attn_gym.warpdrive.examples.qwen4_megakernel import geometry, ref
from attn_gym.warpdrive.examples.qwen4_megakernel.head_kernel import Head, compile_rows
from attn_gym.warpdrive.examples.qwen4_megakernel.mixer_kernel import Embed, Mixer, compile_embed
from attn_gym.warpdrive.examples.qwen_megakernel.ref import compare_logits

requires_sm100 = pytest.mark.skipif(
    not geometry.runs_on(torch.device("cuda")), reason="Qwen4 GEMVs require SM100"
)


@pytest.fixture(scope="module")
def weights():
    return ref.random_weights(ref.KERNEL_TEST_CONFIG, seed=11)


def budget(actual, eager, high):
    metrics = compare_logits(actual.flatten(), eager.flatten(), high.flatten())
    assert metrics["passed"], metrics


@requires_sm100
@pytest.mark.parametrize("checked", [False, True], ids=["production", "checked"])
def test_mixer_stages_against_oracle(weights, checked):
    c = weights.config
    generator = torch.Generator(device="cuda").manual_seed(81)
    streams = torch.randn(c.hc_count, c.hidden_size, generator=generator, device="cuda")
    # A single normalization over hc_size is not a grouped normalization.
    h = (streams * streams.new_tensor([0.01, 0.2, 2.0, 10.0])[:, None]).bfloat16().flatten()
    out = torch.randn(c.hidden_size, generator=generator, device="cuda").bfloat16()
    mixed, inject, restored = torch.empty_like(out), h.new_empty(c.hc_count), torch.empty_like(h)
    mixer = Mixer(c, checked=checked)
    for hc in (weights.layers[0].attn_hc, weights.final_mixer):
        scale = inject if hc.inject is not None else None
        mixer.pre(hc, h, mixed, scale)
        expected, expected_scale = ref.hyper_connection(c, hc, h)
        high_hc = replace(
            hc,
            norm=hc.norm.float(),
            down=hc.down.float(),
            up=hc.up.float(),
            inject=None if hc.inject is None else hc.inject.float(),
        )
        high, high_scale = ref.hyper_connection(c, high_hc, h.float())
        budget(mixed, expected, high)
        if scale is not None:
            budget(scale, expected_scale, high_scale)
            mixer.inject(h, out, scale, restored)
            assert torch.equal(restored, ref.inject(h, out, scale))
        # Pin each projection's actual input so drift through the mixer can't mask a bad stage.
        norm = ref.rms_norm(h, hc.norm, c.rms_eps, c.hidden_size)
        norm32 = ref.rms_norm(h.float(), hc.norm.float(), c.rms_eps, c.hidden_size)
        budget(mixer.normed, norm, norm32)
        eager_down = F.silu(F.linear(mixer.normed, hc.down) / c.hc_count)
        down32 = F.silu(F.linear(mixer.normed.float(), hc.down.float()) / c.hc_count)
        budget(mixer.down_act, eager_down, down32)
        eager_up = F.linear(mixer.down_act, hc.up)
        budget(mixer.up_logits, eager_up, F.linear(mixer.down_act.float(), hc.up.float()))
        weighted = mixer.normed * mixer.up_logits.sigmoid()
        assert torch.equal(mixed, weighted.view(c.hc_count, -1).mean(0))


@requires_sm100
@pytest.mark.parametrize("checked", [False, True], ids=["production", "checked"])
def test_embed_reuses_compile_across_tokens_and_capacities(weights, checked):
    c = weights.config
    stage = Embed(c, checked=checked)
    h = weights.embed.new_empty(c.hc_size)
    token = torch.tensor([c.vocab_size - 1], device="cuda")
    pos = torch.tensor([0], device="cuda", dtype=torch.int32)
    stage(weights.embed, token, h)
    assert torch.equal(h.view(c.hc_count, -1), weights.embed[-1].expand(c.hc_count, -1))
    stats = compile_embed.cache_info()
    for capacity in (4, 32):
        tokens = torch.full((capacity,), -1, device="cuda", dtype=torch.int64)
        for t in (0, capacity - 1):
            token.fill_(t + 1)
            pos.fill_(t)
            stage.step(weights.embed, token, h, tokens, pos)
            assert torch.equal(h.view(c.hc_count, -1), weights.embed[t + 1].expand(c.hc_count, -1))
            assert tokens[t].item() == t + 1
        assert (tokens[1:-1] == -1).all()
    assert compile_embed.cache_info().currsize == stats.currsize
    assert compile_embed.cache_info().hits == stats.hits + 4


@requires_sm100
@pytest.mark.parametrize("checked", [False, True], ids=["production", "checked"])
def test_head_single_ragged_and_full_row_grids(weights, checked):
    head = Head(weights.config, checked=checked)
    x = weights.embed[17]
    for rows in (32, 16, 35, weights.config.vocab_size):
        matrix = weights.lm_head[:rows]
        logits = x.new_full((rows,), float("nan"), dtype=torch.float32)
        head(matrix, x, logits)
        eager = F.linear(x, matrix)
        budget(logits, eager, F.linear(x.float(), matrix.float()))
        assert torch.equal(logits, logits.bfloat16().float())
        if rows == 32:
            stats = compile_rows.cache_info()
    assert compile_rows.cache_info().currsize == stats.currsize
    assert compile_rows.cache_info().hits == stats.hits + 3


@requires_sm100
def test_checkpoint_vocab_first_and_final_tiles():
    c = ref.Qwen4Config()
    head = Head(c)
    # Only the endpoint tiles need random numbers. Every intermediate row is a known zero.
    weight = torch.zeros(c.vocab_size, c.hidden_size, device="cuda", dtype=torch.bfloat16)
    generator = torch.Generator(device="cuda").manual_seed(42)
    x = torch.randn(c.hidden_size, generator=generator, device="cuda").bfloat16()
    for tile in (weight[:32], weight[-32:]):
        tile.normal_(generator=generator)
    logits = x.new_full((c.vocab_size,), float("nan"), dtype=torch.float32)
    head(weight, x, logits)
    assert (logits[32:-32] == 0).all()
    for rows in (slice(0, 32), slice(-32, None)):
        budget(logits[rows], F.linear(x, weight[rows]), F.linear(x.float(), weight[rows].float()))


@requires_sm100
def test_model_geometry_rejects_unsafe_cache_or_layout(weights):
    c = weights.config
    cache = ref.Qwen4Cache.empty(c, 4)
    geometry.check_model(weights, cache)
    for bad, field in (
        (replace(cache, state=cache.state.bfloat16()), "cache.state"),
        (replace(cache, state=cache.state.transpose(-1, -2)), "cache.state"),
        (replace(cache, conv=cache.conv[:, :8]), "cache.conv"),
    ):
        with pytest.raises(ValueError, match=field):
            geometry.check_model(weights, bad)
    storage = weights.lm_head.new_empty(weights.lm_head.numel() + 1)
    with pytest.raises(ValueError, match="16-byte aligned"):
        geometry.check_model(replace(weights, lm_head=storage[1:].view_as(weights.lm_head)), cache)


@pytest.mark.parametrize(
    "field,value", [("hc_lowrank", 32), ("rotary_dim", 128), ("num_kv_heads", 3)]
)
def test_config_rejects_unsupported_projection_geometry(field, value):
    with pytest.raises(ValueError):
        geometry.check_config(replace(ref.KERNEL_TEST_CONFIG, **{field: value}))
