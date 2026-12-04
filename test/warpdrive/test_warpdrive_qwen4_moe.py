"""Qwen4 one-token routing, selected (unpacked) expert projections and eager bf16 reduction."""

from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F

from attn_gym.warpdrive.examples.qwen4_megakernel import ref
from attn_gym.warpdrive.examples.qwen4_megakernel.moe_kernel import Moe, compile_experts


def assert_budget(actual, eager, high):
    """Both max and RMS FP32-oracle errors within 2x eager BF16's, plus FP32 roundoff."""
    allowance = torch.finfo(torch.float32).eps * high.abs().max().clamp_min(1)
    for measure in (lambda d: d.abs().amax(), lambda d: d.square().mean().sqrt()):
        err, baseline = (measure(value.float() - high) for value in (actual, eager))
        assert err <= 2 * baseline + allowance, (err.item(), baseline.item())


def assert_projections(stage, w, x):
    """On the selected path check the SwiGLU, unweighted down and their composition.

    FP32 evaluates just the eight selected experts (not a float copy of every expert in a
    production-sized layer). Discrete routing is checked separately against torch.topk.
    """
    xf = x.float()
    probs = (w.router.float() @ xf).softmax(0)[stage.ids.long()]
    weights = torch.cat((probs / probs.sum(), (w.shared_expert_gate.float() @ xf).sigmoid()))
    high = torch.zeros_like(xf)
    for slot, expert in enumerate([*stage.ids.tolist(), None]):
        if expert is None:
            wg, wu, wd = w.shared_gate, w.shared_up, w.shared_down
        else:
            wg, wu = w.gate_up[expert].chunk(2)
            wd = w.down[expert]
        act = F.silu(wg @ x) * (wu @ x)
        act32 = F.silu(wg.float() @ xf) * (wu.float() @ xf)
        assert_budget(stage.act[slot], act, act32)
        # Isolate the down GEMV from any differing upstream BF16 roundings.
        actual_act = stage.act[slot]
        assert_budget(stage.projected[slot], wd @ actual_act, wd.float() @ actual_act.float())
        high += weights[slot] * (wd.float() @ act32)
    return high


@pytest.mark.parametrize("experts,checked", [(16, True), (256, False)])
def test_moe_matches_eager_on_selected_experts(requires_blackwell, experts, checked):
    config = ref.KERNEL_TEST_CONFIG
    if experts != config.num_experts:
        config = replace(config, layer_types=(ref.LINEAR,), num_experts=experts, ple_layers=())
    w = ref.random_weights(config, seed=0).layers[0].moe
    stage = Moe(config, checked=checked)
    generator = torch.Generator(device="cuda").manual_seed(1)
    x = torch.randn(config.hidden_size, device="cuda", generator=generator).bfloat16()
    out = torch.empty_like(x)
    previous = None
    for token in (x, -x):
        stage(w, token, out)
        weights, ids = ref.route(config, w, token)
        logits = (w.router @ token).float().sort(descending=True).values
        k = config.experts_per_token
        assert logits[k - 1] > logits[k], "fixture must have an unambiguous cutoff"
        ids, perm = ids.sort()
        torch.testing.assert_close(stage.ids, ids.int(), rtol=0, atol=0)
        torch.testing.assert_close(stage.weights[:k], weights[perm], rtol=0, atol=0)
        torch.testing.assert_close(
            stage.weights[k:], (w.shared_expert_gate @ token).sigmoid(), rtol=0, atol=0
        )
        high = assert_projections(stage, w, token)
        assert_budget(out, ref.moe(config, w, token[None])[0], high)
        counts = {fn: fn.cache_info() for fn, op in stage.kernels()}
        if previous is not None:
            for fn, info in counts.items():
                assert info.currsize == previous[fn].currsize
                assert info.hits > previous[fn].hits
        previous = counts
    if checked:
        for op in (stage.gate_up, stage.down):
            checks = op.checks()
            assert checks.channels["w"].tma == "verified", op.describe()
            assert checks.liveness not in (None, "error", "possible deadlock"), op.describe()


def test_one_tile_checked_experts_reuse_compile_across_bank_sizes(requires_blackwell):
    """A single K stage, changing the two routed TMA descriptors (including the largest ID)."""
    config = replace(
        ref.KERNEL_TEST_CONFIG,
        layer_types=(ref.LINEAR,),
        ple_layers=(),
        hidden_size=256,
        moe_intermediate_size=256,
        shared_intermediate_size=256,
        num_experts=256,
    )
    full = ref.random_weights(config).layers[0].moe
    full.router.zero_()
    full.router[:, 0] = torch.arange(256, device="cuda") / 32
    x = torch.ones(config.hidden_size, device="cuda", dtype=torch.bfloat16)
    out = torch.empty_like(x)
    for n in (16, 256):
        config = replace(config, num_experts=n)
        w = replace(full, router=full.router[:n], gate_up=full.gate_up[:n], down=full.down[:n])
        stage = Moe(config, checked=True)
        before = compile_experts.cache_info()
        stage(w, x, out)
        assert stage.ids.tolist() == list(range(n - config.experts_per_token, n))
        assert_budget(out, ref.moe(config, w, x[None])[0], assert_projections(stage, w, x))
        if n == 256:
            after = compile_experts.cache_info()
            assert after.currsize == before.currsize and after.hits == before.hits + 2


def test_moe_rounds_adds_in_expert_id_order(requires_blackwell):
    """Expert 0's 1024 absorbs experts 1 and 2's +2; expert 3 cancels it. An FP32 sum
    or summing in probability order (0, 3, ...) leaves +4 instead of zero."""
    config = ref.KERNEL_TEST_CONFIG
    stage = Moe(config)
    h, i, k = config.hidden_size, config.moe_intermediate_size, config.experts_per_token
    w = ref.random_weights(config).layers[0].moe
    w.router.zero_()
    w.router[:, 0] = -1
    w.router[:k, 0] = w.router.new_tensor([7, 1, 2, 6, 5, 4, 3, 0]) / 4096
    w.gate_up.fill_(float("nan"))
    w.down.fill_(float("nan"))
    w.gate_up[:k].zero_()
    w.gate_up[:k, 0, 0] = 16  # silu(16) rounds to exactly 16
    w.gate_up[:k, i, 0] = 1
    w.down[:k].zero_()
    w.down[:k, :, 0] = w.down.new_tensor([512, 1, 1, -512, 0, 0, 0, 0])[:, None]
    w.shared_down.zero_()
    x = torch.ones(h, device="cuda", dtype=torch.bfloat16)
    out = torch.empty_like(x)
    stage(w, x, out)
    eager = ref.moe(config, w, x[None])[0]
    assert not eager.any()
    torch.testing.assert_close(out, eager, rtol=0, atol=0)
    assert torch.all(stage.weights[:k] == 1 / k)
    assert (stage.projected[:k].float() * stage.weights[:k, None]).sum(0).eq(4).all()

    # Explicit cutoff tie, unlike the unambiguous case above. torch.topk has unspecified
    # tie order; our documented rule takes the lowest IDs, ignoring all the poisoned experts.
    w.router.zero_()
    # Different bf16 logits still have exactly tied FP32 softmax probabilities.
    w.router[:, 0] = torch.arange(config.num_experts, device=x.device) * 1e-10
    stage(w, x, out)
    assert stage.ids.tolist() == list(range(k))
    torch.testing.assert_close(out, eager, rtol=0, atol=0)

    # Only expert zero is in the maximum's probability window; the others underflow.
    w.router[0, 0] = 1000
    stage(w, x, out)
    assert stage.ids.tolist() == list(range(k))
    assert stage.weights[:k].tolist() == [1.0] + [0.0] * (k - 1)
