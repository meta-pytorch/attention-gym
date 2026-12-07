"""A cooperative GDN layer versus the stream-ordered kernels, including rollback."""

from dataclasses import replace
from functools import partial

import pytest
import torch

pytest.importorskip("cutlass.cute")

from attn_gym.warpdrive.examples.qwen4_megakernel import ref
from attn_gym.warpdrive.examples.qwen4_megakernel.gdn_half import GdnHalf
from attn_gym.warpdrive.examples.qwen4_megakernel.gdn_kernel import GdnBack, GdnFront
from attn_gym.warpdrive.examples.qwen4_megakernel.gdn_state_kernel import GdnState
from attn_gym.warpdrive.examples.qwen4_megakernel.mixer_kernel import Mixer
from attn_gym.warpdrive.examples.qwen4_megakernel.visit_kernel import Visit

CONFIG = ref.KERNEL_TEST_CONFIG


class StagedGdn:
    def __init__(self, config, w, *, checked=False):
        self.mix = Mixer(config, checked=checked)
        self.front = GdnFront(config, device="cuda", checked=checked)
        self.state = GdnState(config, device="cuda", checked=checked)
        self.back = GdnBack(config, device="cuda", checked=checked)
        self.qkv, self.z, self.a, self.b = (
            weight.new_empty(weight.shape[0]) for weight in (w.qkv, w.z, w.a, w.b)
        )
        self.y = torch.empty_like(self.z)
        self.x, self.scale = (
            self.y.new_empty(config.hidden_size),
            self.y.new_empty(config.hc_count),
        )
        self.out = torch.empty_like(self.x)

    def __call__(self, hc, w, conv, state, h, pos, h_out):
        self.mix.pre(hc, h, self.x, self.scale)
        self.front(w, self.x, conv, pos, self.qkv, self.z, self.a, self.b)
        self.state(w, self.qkv, self.a, self.b, state, pos, self.y)
        self.back(w, self.y, self.z, self.out)
        self.mix.inject(h, self.out, self.scale, h_out)


@pytest.mark.parametrize(
    "build", [GdnHalf, partial(Visit, linear=True, max_len=4)], ids=["half", "visit"]
)
def test_gdn_rejects_short_gemv_input(build):
    with pytest.raises(ValueError, match="at least 4096 elements in the GEMV input buffer"):
        build(replace(CONFIG, hidden_size=512), device="cpu")


@pytest.mark.parametrize("checked", [False, True], ids=["production", "checked"])
@pytest.mark.usefixtures("requires_blackwell", "release_cuda_memory")
def test_gdn_layer_matches_stages_across_graph_replay_and_rollback(checked):
    c = CONFIG
    layer = ref.random_weights(c, seed=13).layers[0]
    hc, w = layer.attn_hc, layer.mixer
    fused = GdnHalf(c, device="cuda", checked=checked)
    # Bounds instrumentation can change the compiler's FP32 contraction in both state kernels.
    staged = StagedGdn(c, w, checked=checked)
    rng = torch.Generator(device="cuda").manual_seed(347)
    cache = ref.Qwen4Cache.empty(c, 36)
    conv, state = cache.conv[0].fill_(torch.nan), cache.state[0].fill_(torch.nan)
    expected_conv, expected_state = conv.clone(), state.clone()
    pos = torch.zeros(1, dtype=torch.int32, device="cuda")
    h = hc.norm.new_empty(c.hc_size).normal_(generator=rng)
    actual, expected = torch.empty_like(h), torch.empty_like(h)
    run_args = hc, w, conv, state, h, pos, actual
    [(compile_half, op)] = fused.kernels()
    fused(*run_args)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fused(*run_args)
    entries = compile_half.cache_info().currsize
    # Rewind past both ring wraps; different h ensures a stale matching tag cannot pass.
    for now in (*range(34), *range(27, 34), 0):
        h.normal_(generator=rng)
        pos.fill_(now)
        if now % 2:
            fused(*run_args)
        else:
            graph.replay()
        staged(hc, w, expected_conv, expected_state, h, pos, expected)
        assert torch.equal(actual, expected), now
        assert torch.equal(conv[now % ref.CONV_RING], expected_conv[now % ref.CONV_RING]), now
        assert torch.equal(state[now % ref.STATE_RING], expected_state[now % ref.STATE_RING]), now
        if now in (0, 1, 15, 16, 17, 31, 32, 33):
            # Compare all bits, including poison in slots not written by either path.
            assert torch.equal(conv.view(torch.int16), expected_conv.view(torch.int16)), now
            assert torch.equal(state.view(torch.int32), expected_state.view(torch.int32)), now
    # A different context capacity and layer slot both use the same compiled function.
    longer = ref.Qwen4Cache.empty(c, 64)
    before = compile_half.cache_info()
    fused(hc, w, longer.conv[1], longer.state[1], h, pos, actual)
    assert torch.equal(actual, expected)
    after = compile_half.cache_info()
    assert after.currsize == entries and after.hits == before.hits + 1
    assert op.checks().channels["w"].tma == "verified"
