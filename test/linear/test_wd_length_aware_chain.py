"""The warpdrive length-aware piece chain (NOTE [Length-aware chain plan] in
``attn_gym/linear/_delta_rule/warpdrive/drivers/plan.py``).

A pack of more (sequence, head) tiles than half the SMs gives no sequence two slots of one wave,
so the exact chain does not run there; the length-aware chain cuts only its long sequences. Its
pieces start from FP32 states composed from piece summaries, which round apart from one scan,
so it must match the FP64 recurrence as closely as the uncut plan it replaces.
"""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("cutlass.cute", reason="the warpdrive backend requires CuTeDSL")

from attn_gym._backends.arch import cuda_runs_sm100_kernels
from attn_gym.linear import chunk_gdn, chunk_kda
from attn_gym.testing import cumulative_sequence_offsets
from attn_gym.testing.gdn import gdn_reference_vjp, make_gdn_test_inputs
from attn_gym.testing.kda import (
    assert_matches_low_precision_reference,
    kda_reference_vjp,
    make_gaussian_kda_inputs,
    relative_rms_error,
)

pytestmark = pytest.mark.skipif(
    not cuda_runs_sm100_kernels(), reason="the warpdrive chain requires an SM100-family GPU"
)

WARPDRIVE = {"backend": "warpdrive"}
# The recurrences are independent per head; the FP64 oracle runs on these.
REFERENCE_HEADS = slice(0, 2)
# A long sequence that splits, short ones and an empty one that stay whole.
SKEWED = (2000, 300, 0, 77)


def _driver(op):
    from attn_gym.linear._delta_rule.warpdrive.drivers import gdn, kda

    return kda if op == "kda" else gdn


def _heads() -> int:
    """Four SMs per head: four sequences fill more than half the SMs, so neither direction's
    exact chain runs, and the per-head budget of four slots splits the long sequence."""
    return torch.cuda.get_device_properties("cuda").multi_processor_count // 4


def _inputs(op, gate_scale):
    heads, tokens = _heads(), sum(SKEWED)
    if op == "kda":
        operands = make_gaussian_kda_inputs(tokens, heads, gate_scale=gate_scale, seed=5)
    else:
        pattern = "model_range" if gate_scale > 1 else "near_zero"
        operands = make_gdn_test_inputs(
            list(SKEWED), key_heads=heads, value_heads=heads, gate_pattern=pattern, seed=5
        )[:5]
    gen = torch.Generator(device="cuda").manual_seed(9)
    state = torch.randn(len(SKEWED), heads, 128, 128, device="cuda", generator=gen)
    return (*operands, state), cumulative_sequence_offsets(SKEWED)


def _run(op, inputs, cu_seqlens, cotangents):
    leaves = tuple(t.detach().clone().requires_grad_() for t in inputs)
    fn = chunk_kda if op == "kda" else chunk_gdn
    output, final = fn(
        *leaves, cu_seqlens=cu_seqlens, output_final_state=True, kernel_options=WARPDRIVE
    )
    return (output, final, *torch.autograd.grad((output, final), leaves, cotangents))


def _reference(op, inputs, cu_seqlens, cotangents, dtype):
    """Output, final state and gradients of the ``REFERENCE_HEADS`` in ``dtype``."""
    heads = REFERENCE_HEADS
    operands = [t[:, :, heads] for t in inputs[:5]] + [inputs[5][:, heads]]
    d_output, d_final = cotangents[0][:, :, heads], cotangents[1][:, heads]
    if op == "kda":
        outputs, grads = kda_reference_vjp(
            operands, (d_output, d_final), dtype=dtype, cu_seqlens=cu_seqlens
        )
    else:
        outputs, grads = gdn_reference_vjp(
            operands,
            d_output,
            precision=dtype,
            d_final_state=d_final,
            cu_seqlens=cu_seqlens,
        )
    return (*outputs, *grads)


@pytest.mark.parametrize("gate_scale", [5.0, 0.01], ids=["strong_gates", "weak_gates"])
@pytest.mark.parametrize("op", ["kda", "gdn"])
def test_length_aware_chain_matches_fp64_like_the_uncut_plan(monkeypatch, op, gate_scale) -> None:
    """Output, final state and every gradient, the entry state's included, through a seeded
    pack with an empty sequence. Both directions take the same length-aware plan. On GB200 the
    two plans' relative errors agreed to 1% (3e-3 for BF16 tokens; weak gates carry the
    composed states furthest). The pointwise budget against FP64 catches one wrong token, at a
    piece boundary for instance, that the pack's aggregate error would dilute; the empty
    sequence passes its entry state and final-state cotangent through unchanged."""
    driver = _driver(op)
    inputs, cu_seqlens = _inputs(op, gate_scale)
    tokens, heads, num_seqs = cu_seqlens[-1].item(), _heads(), len(SKEWED)
    gen = torch.Generator(device="cuda").manual_seed(11)
    cotangents = (
        torch.randn(inputs[2].shape, device="cuda", generator=gen).to(inputs[2].dtype),
        torch.randn(inputs[5].shape, device="cuda", generator=gen),
    )

    monkeypatch.setattr(driver, "LENGTH_AWARE_MIN_MEAN_TOKENS", None)
    plans = (driver.ForwardPlan, driver.BackwardPlan)
    assert not any(p.build(tokens, num_seqs, heads, 128, "cuda").chain for p in plans)
    uncut = _run(op, inputs, cu_seqlens, cotangents)

    monkeypatch.setattr(driver, "LENGTH_AWARE_MIN_MEAN_TOKENS", 0)
    forward, backward = (p.build(tokens, num_seqs, heads, 128, "cuda") for p in plans)
    assert forward.chain.span_budget and forward.chain == backward.chain
    chain = _run(op, inputs, cu_seqlens, cotangents)

    reference, low = (
        _reference(op, inputs, cu_seqlens, cotangents, dtype)
        for dtype in (torch.float64, torch.float32)
    )
    names = ("o", "final", "dq", "dk", "dv", "dgate", "dbeta", "dstate")
    for name, got, base, want, want_low in zip(names, chain, uncut, reference, low, strict=True):
        heads = (slice(None),) * (1 if name in ("final", "dstate") else 2) + (REFERENCE_HEADS,)
        got, base = got[heads], base[heads]
        errors = relative_rms_error(got, want), relative_rms_error(base, want)
        assert errors[0] <= 1.05 * errors[1] + 1e-6, (name, *errors)
        assert_matches_low_precision_reference(
            got, want, want_low, name, source_dtype=inputs[2].dtype
        )

    empty = SKEWED.index(0)
    assert torch.equal(chain[1][empty], inputs[5][empty])
    assert torch.equal(chain[7][empty], cotangents[1][empty])


def test_length_aware_chain_hands_no_entry_states() -> None:
    """The forward chains too, so no uncut forward stores piece entry states for the length-aware
    backward, whose pieces the shared-wave mirror (``piece_chain.sequence_pieces``) would not
    match."""
    from attn_gym.linear._delta_rule.warpdrive.drivers import kda, plan

    heads, num_seqs = 16, 8
    tokens = num_seqs * kda.LENGTH_AWARE_MIN_MEAN_TOKENS
    backward = kda.BackwardPlan.build(tokens, num_seqs, heads, 128, "cuda", True)
    if not backward.chain or not backward.chain.span_budget:
        pytest.skip("this GPU leaves 8 x 16 tiles two slots each")
    forward = kda.ForwardPlan.build(tokens, num_seqs, heads, 128, "cuda")
    assert forward.chain.span_budget
    assert plan.saved_states(forward, backward, entries=True) == "chain"
    # Even an uncut forward would not hand the length-aware backward entry states.
    uncut = kda.ForwardPlan.uncut(num_seqs, heads, 128, forward.num_sm)
    assert plan.saved_states(uncut, backward, entries=True) is None
