"""The cooperative MLP launch composes mixer → routed and shared MoE → mixer injection."""

import subprocess
import sys
from dataclasses import replace

import pytest
import torch
from cutlass.base_dsl.common import DSLCudaRuntimeError

from attn_gym.warpdrive.examples.megakernel.launch import deal, table_of
from attn_gym.warpdrive.examples.qwen4_megakernel import common, ref
from attn_gym.warpdrive.examples.qwen4_megakernel.mixer_kernel import Mixer
from attn_gym.warpdrive.examples.qwen4_megakernel.mlp_half import MlpHalf, compile_mlp_half
from attn_gym.warpdrive.examples.qwen4_megakernel.moe_kernel import Moe


@pytest.mark.parametrize("experts,checked", [(16, True), (17, True), (256, False)])
def test_mlp_half_matches_stages_on_changing_routes(requires_blackwell, experts, checked):
    c = ref.KERNEL_TEST_CONFIG
    if experts != c.num_experts:
        c = replace(c, num_experts=experts, layer_types=(ref.LINEAR,), ple_layers=())
    layer = ref.random_weights(c, seed=2).layers[0]
    stage, mixer, moe = MlpHalf(c, checked=checked), Mixer(c), Moe(c)
    generator = torch.Generator(device="cuda").manual_seed(17)
    h = torch.randn(c.hc_size, generator=generator, device="cuda").bfloat16()
    # Independent normalizations matter to a mixer of streams with very different norms.
    h.view(4, -1).mul_(h.new_tensor([0.01, 0.125, 2.0, 10.0])[:, None])
    out, expected = torch.empty_like(h), torch.empty_like(h)
    x, inject, y = (h.new_empty(n) for n in (c.hidden_size, c.hc_count, c.hidden_size))
    hc, weights = layer.mlp_hc, layer.moe

    def oracle():
        mixer.pre(hc, h, x, inject)
        moe(weights, x, y)
        mixer.inject(h, y, inject, expected)

    def compare():
        # Since the GEMV, routing and mixer accumulation orders are unchanged, require bits.
        torch.testing.assert_close(stage.launch.values("mixed"), x.float(), rtol=0, atol=0)
        torch.testing.assert_close(stage.launch.values("inject"), inject.float(), rtol=0, atol=0)
        torch.testing.assert_close(
            stage.launch.values("router_logits"), moe.logits.float(), rtol=0, atol=0
        )
        torch.testing.assert_close(
            stage.launch.values("expert_ids").int(), moe.ids, rtol=0, atol=0
        )
        torch.testing.assert_close(
            stage.launch.values("route_weights"), moe.weights.float(), rtol=0, atol=0
        )
        torch.testing.assert_close(stage.launch.values("y"), y.float(), rtol=0, atol=0)
        torch.testing.assert_close(out, expected, rtol=0, atol=0)

    oracle()
    stage(hc, weights, h, out)
    compare()
    ids = moe.ids.clone()
    previous = compile_mlp_half.cache_info()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        stage(hc, weights, h, out)
    h.neg_()
    oracle()
    assert not torch.equal(ids, moe.ids)
    # No other expert may contribute, even if its unselected payload is a NaN.
    unused = torch.ones(experts, device="cuda", dtype=torch.bool)
    unused[moe.ids.long()] = False
    weights.gate_up.masked_fill_(unused[:, None, None], float("nan"))
    weights.down.masked_fill_(unused[:, None, None], float("nan"))
    for _ in range(2):
        out.fill_(float("nan"))
        graph.replay()
        compare()
    after = compile_mlp_half.cache_info()
    assert after.currsize == previous.currsize and after.hits == previous.hits + 1
    if checked:
        op = stage.launch.op
        checks = op.checks()
        assert checks.channels["w"].tma == "verified", op.describe()
        assert checks.liveness not in (None, "error", "possible deadlock"), op.describe()
        # The cooperative launch must reject a nonresident grid. Only pad rows: even a
        # broken, noncooperative implementation could finish this test without spinning.
        launch = stage.launch
        launch.max_ctas *= 128
        launch.table = launch.table.new_full((launch.max_ctas, launch.table.shape[1]), -1)
        # A disk-loaded TVM-FFI artifact returns the driver code via RuntimeError.
        with pytest.raises((DSLCudaRuntimeError, RuntimeError), match=r"\b720\b"):
            stage(hc, weights, h, out)


def test_mlp_half_routes_on_small_grids(requires_blackwell):
    # A dependency on a later tile of the same CTA would hang the CUDA context, so bound
    # the whole subprocess rather than relying on Python to interrupt a device synchronize.
    subprocess.run([sys.executable, __file__], timeout=120, check=True)


if __name__ == "__main__":
    c = replace(ref.KERNEL_TEST_CONFIG, num_experts=256, layer_types=(ref.LINEAR,), ple_layers=())
    layer = ref.random_weights(c, seed=2).layers[0]
    stage = MlpHalf(c)
    launch = stage.launch
    rows = common.half_rows(launch.op, launch.op.body_rows())
    h = layer.mlp_hc.norm.new_empty(c.hc_size).normal_(generator=torch.Generator(device="cuda"))
    out, expected = torch.empty_like(h), torch.empty_like(h)
    stage(layer.mlp_hc, layer.moe, h, expected)
    torch.cuda.synchronize()
    # 64 router tiles: even the largest of these grids deals >1 tile to their first CTA.
    for ctas in (1, 7, 32):
        launch.max_ctas = ctas
        launch.table = table_of(deal(rows, ctas), common.WORDS).to(h.device)
        out.fill_(torch.nan)
        print(f"Running MLP half with {ctas} CTAs", flush=True)
        stage(layer.mlp_hc, layer.moe, h, out)
        assert torch.equal(out.view(torch.int16), expected.view(torch.int16)), ctas
