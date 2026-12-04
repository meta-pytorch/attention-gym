"""Independent max/RMS guards and the full-precision KDA measuring stick."""

import pytest
import torch

from attn_gym.testing.kda import (
    assert_matches_low_precision_reference,
    assert_rms_matches_low_precision_reference,
    bwd_intra_reference,
    kda_reference,
)


def test_max_guard_rejects_an_outlier_hidden_by_rms():
    high = torch.ones(1024, dtype=torch.float64)
    actual = high.clone()
    actual[0] += 0.1
    assert_rms_matches_low_precision_reference(actual, high, high, "outlier")
    with pytest.raises(AssertionError):
        assert_matches_low_precision_reference(actual, high, high, "outlier")


def test_rms_guard_rejects_widespread_error_hidden_by_max():
    high = torch.ones(1024, dtype=torch.float64)
    high[0] = 1024
    actual = high.clone()
    actual[1:] += 1
    assert_matches_low_precision_reference(actual, high, high, "widespread error")
    with pytest.raises(AssertionError):
        assert_rms_matches_low_precision_reference(actual, high, high, "widespread error")


def test_rms_envelope_accounts_for_reference_error():
    high = torch.tensor([1.0, 2.0], dtype=torch.float64)
    actual = high + 0.4
    assert_rms_matches_low_precision_reference(actual, high, high + 0.25, "rounded reference")
    with pytest.raises(AssertionError, match="RMS error"):
        assert_rms_matches_low_precision_reference(actual, high, high, "exact reference")


@pytest.mark.parametrize(
    "check",
    [assert_matches_low_precision_reference, assert_rms_matches_low_precision_reference],
)
@pytest.mark.parametrize("corruption", [1e-30, float("inf"), float("nan")])
def test_accuracy_envelopes_keep_zero_and_finite_contracts(check, corruption):
    zero = torch.zeros(4, dtype=torch.float64)
    check(zero, zero, zero, "zero")
    actual = zero.clone()
    actual[0] = corruption
    with pytest.raises(AssertionError):
        check(actual, zero, zero, "corrupt zero")


def test_bwd_intra_reference_default_routing_covers_partial_tail():
    one = torch.ones(1, 65, 1, 1, dtype=torch.float64)
    dA = torch.ones(1, 65, 1, 64, dtype=torch.float64)
    grads = bwd_intra_reference(one, one, torch.zeros_like(one), one[..., 0], dA, dA)
    # The one-token chunk has only its diagonal: Aqk = q*k and Akk = beta*k*k.
    # Neither depends on g because the query and key gates are the same token's.
    assert tuple(grad[0, -1].item() for grad in grads) == (1, 3, 1, 0)


def test_recurrent_reference_preserves_fp64_gate_bits():
    """A one-token carried state exposes a hidden FP32 gate cast in a supposed FP64 oracle."""
    one = torch.ones(1, 1, 1, 1, dtype=torch.float64)
    zero = torch.zeros_like(one)
    beta = torch.zeros(1, 1, 1, dtype=torch.float64)
    gate = torch.full_like(one, -5 + 2**-30, requires_grad=True)
    output, state = kda_reference(one, zero, zero, gate, beta, one, scale=1.0)
    assert state is not None
    expected = gate.exp()
    torch.testing.assert_close(output, expected, rtol=1e-14, atol=0)
    torch.testing.assert_close(state, expected, rtol=1e-14, atol=0)
    (gradient,) = torch.autograd.grad((output, state), gate, (one, one))
    torch.testing.assert_close(gradient, 2 * expected, rtol=1e-14, atol=0)
    rounded, _ = kda_reference(
        one, zero, zero, gate.detach().float().double(), beta, one, scale=1.0
    )
    assert not torch.equal(output, rounded)
