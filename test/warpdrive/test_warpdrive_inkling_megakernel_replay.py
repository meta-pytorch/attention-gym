"""Eight-token Inkling visits across loop passes and native expert scratch epochs."""

from dataclasses import replace

import pytest
import torch

pytest.importorskip("cutlass.cute")

from test_warpdrive_inkling_megakernel_visit import (
    CONFIG,
    MLP_MAX_CHANGED,
    MLP_ULPS,
    activation_format,
    assert_caches_equal,
    capture,
    check_activations,
    check_visit,
    clone,
    oracle_messages,
    random_cache,
    random_core_layer,
    random_inputs,
    random_layer,
    random_pass,
    restore,
    scale_ulps,
    ulps,
    with_quantized_experts,
)

from attn_gym.warpdrive.examples.inkling_megakernel import act_quant, ref
from attn_gym.warpdrive.examples.inkling_megakernel.common import GATES, MLP_GATE
from attn_gym.warpdrive.examples.inkling_megakernel.dynamic_moe import (
    InklingDynamicTcVisitKernel,
)
from attn_gym.warpdrive.examples.inkling_megakernel.megakernel import (
    InklingVisitMegakernel,
    MessageGates,
)
from attn_gym.warpdrive.examples.inkling_megakernel.multi_tc_kernel import (
    InklingMultiTcVisitKernel,
)

pytestmark = pytest.mark.usefixtures(
    "requires_sm100_or_sm121", "fp32_bf16_matmul_reductions", "release_cuda_memory"
)

TOKENS = 8
NATIVE_SCHEDULES = [
    pytest.param(1, InklingDynamicTcVisitKernel, id="nvfp4-dynamic"),
    pytest.param(23, InklingMultiTcVisitKernel, id="mxfp8-static"),
]
# Keep the full gated visit small enough to run on GB10 too.
REPLAY_CONFIG = replace(
    CONFIG, hidden_size=768, num_q_heads=8, num_kv_heads=8, num_experts=32,
    moe_intermediate_size=384, rel_extent=128, sliding_window=128,
)  # fmt: skip


@torch.no_grad()
def test_folded_passes_replay_with_new_previous_states():
    """The two gated passes must read their own state pair, even after another replay."""
    c, layer = REPLAY_CONFIG, 11
    w = random_core_layer(c, layer, seed=layer)
    runner = InklingVisitMegakernel(c, (w,), tokens=TOKENS)
    queries, _, _ = random_pass(c, 1, seed=layer)
    queries[0, 0].fill_(1e28)
    gates = MessageGates((w,), queries, tokens=TOKENS)
    h, blocks = random_inputs(c, 2, seed=0, tokens=TOKENS)
    pairs = []
    for seed in (1, 2):
        partial, (block,) = random_inputs(c, 1, seed=seed, tokens=TOKENS)
        pairs.append((block, partial))
    initial = random_cache(c, visits=len(pairs), max_len=64, seed=layer)
    cache = clone(initial)
    pos = torch.tensor([12], device=h.device, dtype=torch.int32)
    launch = runner.launch_of(w, layer, messages=True)
    folded = (
        launch.scratch.narrow(0, launch.offsets["msg_raw"], launch.op.scratch_shapes["msg_raw"])
        .view(torch.float32)
        .view(GATES, TOKENS, c.hidden_size)
        .transpose(0, 1)
    )

    def passes(target: ref.InklingCache) -> list[tuple[torch.Tensor, torch.Tensor]]:
        results = []
        for visit, (block, partial) in enumerate(pairs):
            gate = gates.layer(0, block, partial)
            out = runner(w, layer, visit, h, blocks, target, pos, gates=gate)
            # The next visit overwrites this pass's folded messages in the same scratch.
            results.append((out, folded.clone()))
        return results

    graph, captured = capture(lambda: passes(cache))
    for replay in range(2):
        if replay:
            for block, partial in pairs:
                block.neg_()
                partial.neg_()
            # The unnormalized dot overflows fp32, but the query of the normalized block is
            # finite. Only one gate and token need the extreme values to expose the regression.
            block, partial = pairs[1]
            block[0].fill_(1e10)
            partial[0].zero_()
        expected_cache = clone(initial)
        eager = passes(expected_cache)
        restore(cache, initial)
        graph.replay()
        for (block, partial), (out, message), (eager_out, _) in zip(pairs, captured, eager):
            expected = oracle_messages(queries, block, partial)[0]
            torch.testing.assert_close(message, expected, atol=1e-5, rtol=1e-5)
            assert torch.equal(out, eager_out)
        assert_caches_equal(cache, expected_cache, replay)


@pytest.mark.usefixtures("requires_blackwell")
@torch.no_grad()
def test_underfilled_dynamic_expert_queue():
    """A checked visit matches the oracle when some CTAs start past the last ticket."""
    c = replace(REPLAY_CONFIG, experts_per_token=1, moe_intermediate_size=128)
    layer = 1
    w, dense = with_quantized_experts(
        random_layer(c, layer, seed=1), activation_format(layer), seed=10, unsigned_nvfp4=True
    )
    w.router_bias.zero_()
    w.router_bias[0] = 2  # All tokens select expert 0: sigmoid scores lie in [0, 1].
    runner = InklingVisitMegakernel(c, (w,), tokens=TOKENS, checked=True)
    launch = runner.launch_of(w, layer, messages=False)
    assert type(launch.op) is InklingDynamicTcVisitKernel
    assert launch.op.queue_size(1) < launch.max_ctas
    cache = random_cache(c, visits=1, max_len=64, seed=1)
    h, blocks = random_inputs(c, 1, seed=1, tokens=TOKENS)
    check_visit(runner, dense, layer, 0, h, blocks, cache, 12, launch_w=w)
    assert runner.routed_rows() == [(0, TOKENS)]


@pytest.mark.usefixtures("requires_blackwell")
@torch.no_grad()
def test_dynamic_expert_queue_restarts_after_full_union():
    """Use the last slot and the last lane of the row-count scan in consecutive visits."""
    c = replace(REPLAY_CONFIG, experts_per_token=REPLAY_CONFIG.num_experts)
    layer = 1
    w, dense = with_quantized_experts(
        random_layer(c, layer, seed=1), activation_format(layer), seed=10, unsigned_nvfp4=True
    )
    runner = InklingVisitMegakernel(c, (w,), tokens=TOKENS)
    op = runner.launch_of(w, layer, messages=False).op
    assert type(op) is InklingDynamicTcVisitKernel
    cache = random_cache(c, visits=1, max_len=64, seed=1)
    for pos in (0, TOKENS):
        h, blocks = random_inputs(c, 1, seed=pos, tokens=TOKENS)
        check_visit(runner, dense, layer, 0, h, blocks, cache, pos, launch_w=w)
        assert runner.union_size().item() == op.slots


@pytest.mark.usefixtures("requires_blackwell")
@pytest.mark.parametrize("layer,engine", NATIVE_SCHEDULES)
@torch.no_grad()
def test_native_down_reuses_scratch_after_union_shrinks(layer, engine):
    """The NVFP4 queue and static MXFP8 spans reuse scratch with zero and sub-unit W13 rows."""
    w, dense = with_quantized_experts(
        random_layer(CONFIG, layer, seed=layer),
        activation_format(layer),
        seed=10,
        unsigned_nvfp4=True,
    )
    w.w13.weight[0].zero_()
    dense.w13[0].zero_()
    runner = InklingVisitMegakernel(CONFIG, (w,), tokens=TOKENS)
    launch = runner.launch_of(w, layer, messages=False)
    assert type(launch.op) is engine
    cache = random_cache(CONFIG, visits=1, max_len=64, seed=layer)
    h, blocks = random_inputs(CONFIG, 1, seed=layer, tokens=TOKENS)
    pos = ref.CONV_RING - TOKENS // 2
    # Seed normal-scale activations and DOWN results in slots that the next epoch skips.
    runner(w, layer, 0, h, blocks, cache, torch.tensor([pos - TOKENS], device=h.device))
    top_k = CONFIG.experts_per_token
    assert runner.union_size().item() > top_k
    w.router_bias[:top_k].add_(2)  # sigmoid scores in [0, 1]: every token takes the same experts
    w.post_norm.mul_(2**-10)
    check_visit(runner, dense, layer, 0, h, blocks, cache, pos, launch_w=w)
    assert runner.routed_rows() == [(expert, TOKENS) for expert in range(top_k)]
    acts = runner.activations()
    amax = acts.view(top_k, TOKENS, -1).abs().amax(-1)
    assert (amax[0] == 0).all()
    assert ((0 < amax[1:]) & (amax[1:] < 1)).all()

    # DOWN sees native bytes, not dequantized values: a zero block can hide a wrong scale.
    # Every active slot has TOKENS rows here, so their packed codes and scales are contiguous.
    def scratch(name):
        return launch.scratch.narrow(0, launch.offsets[name], launch.op.scratch_shapes[name])

    if launch.op.is_nvfp4:
        quantized = act_quant.nvfp4_quantize(acts)
        codes, scales = quantized.values, quantized.scales
        actual = scratch("act_amax").view(torch.int32).view(launch.op.slots, -1)
        assert torch.equal(actual[:top_k, :TOKENS], quantized.amax.view(torch.int32).view_as(amax))
    else:
        codes, scales = act_quant.mxfp8_quantize(acts)
    for name, expected in (("act_q", codes), ("act_s", scales)):
        expected = expected.view(torch.uint8).flatten()
        assert torch.equal(scratch(name).view(torch.uint8)[: expected.numel()], expected)

    # Zero is a valid expert-input amax, not an unpublished row. All router logits now tie;
    # bias the last expert so the sorted union must include it and the lowest other IDs.
    w.post_norm.zero_()
    w.router_bias.zero_()
    w.router_bias[-1] = 1
    runner(w, layer, 0, h, blocks, cache, torch.tensor([pos + TOKENS], device=h.device))
    expected = [*range(top_k - 1), CONFIG.num_experts - 1]
    assert runner.routed_rows() == [(expert, TOKENS) for expert in expected]
    assert not runner.activations().count_nonzero().item()


@pytest.mark.usefixtures("requires_blackwell")
@pytest.mark.parametrize("layer,engine", NATIVE_SCHEDULES)
@torch.no_grad()
def test_gated_native_down_after_union_regrows(layer, engine):
    """Reuse a captured T=8 scratch across many -> few -> many expert slots. Compare the
    *individual* W2 rows, before REDUCE can hide an error in a reactivated high slot."""
    c, k = CONFIG, CONFIG.experts_per_token
    w, dense = with_quantized_experts(
        random_core_layer(c, layer, layer), activation_format(layer), seed=10, unsigned_nvfp4=True
    )
    # A single nonzero coefficient makes this gate depend on the new message without a
    # near-cancelling bf16 projection obscuring which input the router should have read.
    mlp_gate = w.gates[MLP_GATE]
    mlp_gate.down.zero_()
    mlp_gate.down[0, 0] = 1
    mlp_gate.forget.zero_()
    mlp_gate.gain.zero_()
    mlp_gate.gain[:, 0] = 1
    runner = InklingVisitMegakernel(c, (w,), tokens=TOKENS)
    launch = runner.launch_of(w, layer, messages=True)
    assert type(launch.op) is engine
    queries, _, _ = random_pass(c, 1, seed=layer)
    partial, (block,) = random_inputs(c, 1, seed=17, tokens=TOKENS)
    gates = MessageGates((w,), queries, tokens=TOKENS).layer(0, block, partial)
    h, blocks = random_inputs(c, 1, seed=layer, tokens=TOKENS)
    initial = random_cache(c, visits=1, max_len=64, seed=layer)
    cache = clone(initial)
    positions = torch.arange(12, 12 + TOKENS, device=h.device, dtype=torch.int32)
    graph, out = capture(lambda: runner(w, layer, 0, h, blocks, cache, positions[:1], gates=gates))
    bias, norm = w.router_bias.clone(), w.post_norm.clone()
    for step, scale in enumerate((1.0, 2**-10, 0.5)):
        if step:
            new_partial, (new_block,) = random_inputs(c, 1, seed=17 + step, tokens=TOKENS)
            partial.copy_(new_partial)
            block.copy_(new_block)
        w.post_norm.copy_(norm * scale)
        w.router_bias.copy_(bias)
        if step == 1:
            w.router_bias[:k].add_(2)  # sigmoid scores are in [0, 1]
        restore(cache, initial)
        graph.replay()
        rows = runner.routed_rows()
        if step == 1:
            assert rows == [(e, TOKENS) for e in range(k)]
            continue
        assert len(rows) > k

        residual = runner.residual()
        x = ref.block_residual(w.mlp_query[None], blocks, residual)[:, 0]
        message = oracle_messages(queries, block, partial)[0, :, MLP_GATE]
        expected_gated = ref.message_gate(mlp_gate, x, message, c.rms_eps)
        gated = launch.values("gated").view(TOKENS, GATES, -1)[:, MLP_GATE]
        torch.testing.assert_close(gated, expected_gated, atol=1e-5, rtol=1e-5)
        x = ref.rms_norm(gated, w.post_norm, c.rms_eps).bfloat16()
        experts, weights = ref.route(c, dense, x)
        routed, acts = check_activations(runner, c, dense, x, experts, weights)
        assert rows == [(e, ts.numel()) for e, ts, _ in routed]
        # The launch tags DOWN in token x ascending-expert rank order, not union slot order.
        ranks = experts.argsort(dim=-1).argsort(dim=-1)
        down = launch.values("down").view(TOKENS, k, -1)
        values, amax = ref.quantize_dequantize(dense.w2_quant.activation, acts)
        total = torch.zeros_like(residual)
        start = 0
        for e, ts, slots in routed:
            active = slice(start, start + ts.numel())
            start = active.stop
            row_amax = None if amax is None else amax[active]
            expected = ref.scaled_mm(values[active], row_amax, dense.w2[e], dense.w2_quant, e)
            actual = down[ts, ranks[ts, slots]]
            assert ulps(actual, expected).max() <= 1, (step, e)
            total[ts] += expected.float()
        y = ref.short_conv(
            initial.conv_mlp[0].clone(), total.bfloat16(), w.mlp_conv, positions, c.conv_kernel
        )
        errors = scale_ulps(out, (residual + y.float()).bfloat16())
        assert errors.max() <= MLP_ULPS and (errors > 0).float().mean() <= MLP_MAX_CHANGED
