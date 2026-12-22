"""warpdrive KDA with ``fastmath=False``: gate exponentials keep subnormal decays.

test_wd_sync.py checks the gate instructions in each kernel's PTX.
"""

from __future__ import annotations

import math
from dataclasses import replace

import pytest
import torch

pytest.importorskip("cutlass.cute", reason="the warpdrive backend requires CuTeDSL")

from attn_gym._backends.arch import cuda_runs_sm100_kernels
from attn_gym.linear import chunk_kda
from attn_gym.linear.kda.stages import chunk_kda_prepare, chunk_kda_prepare_backward
from attn_gym.testing.kda import cumulative_sequence_offsets, make_kda_test_inputs

pytestmark = pytest.mark.skipif(
    not cuda_runs_sm100_kernels(),
    reason="the warpdrive KDA path requires an SM100-family GPU",
)

WARPDRIVE = {"backend": "warpdrive"}
D = 128
# One 16-token chunk whose channel-0 decay is 2^-127: subnormal, so the flushing exp2 of
# fastmath=True returns zero there, and its reciprocal is +inf (K_inv = 0 * inf = NaN).
SUBNORMAL_LOG2_DECAY = -127


@pytest.fixture(params=["uncut", "dv_split", "chain"])
def plan(request, monkeypatch) -> str:
    """Pin the forward and backward plans: one item per sequence and head, the shared-prep d_v
    split (prep and prep-prefill kernels), or a four-piece chain (summary, bprop summary).

    With one sequence and one head the chain composes its pieces on the 8-row FP32 walk; the
    16-row tensor-core walk flushes subnormal carried states (docs/linear.md, fast math)."""
    from attn_gym.linear._delta_rule.warpdrive.drivers import kda
    from attn_gym.linear._delta_rule.warpdrive.drivers.plan import PieceTable

    pieces, tiles = {"uncut": (0, 1), "dv_split": (0, 2), "chain": (4, 1)}[request.param]
    forward, backward = kda.ForwardPlan.build, kda.BackwardPlan.build

    def chain(num_seqs):
        return PieceTable(pieces * num_seqs) if pieces else None

    monkeypatch.setattr(
        kda.ForwardPlan,
        "build",
        lambda *args: replace(forward(*args), chain=chain(args[1]), tiles_per_head=tiles),
    )
    monkeypatch.setattr(kda.BackwardPlan, "build", lambda *args: replace(backward(*args), chain=chain(args[1])))
    return request.param


def _decay_probe(tokens: int = 64) -> tuple[torch.Tensor, ...]:
    """Zero Q/K/V, so the final state is the entry state decayed per key channel: channel 0 by
    2^-127 within the first chunk, channel 1 by 2^-60, the others not at all."""
    zeros = torch.zeros(1, tokens, 1, D, device="cuda", dtype=torch.bfloat16)
    gate = torch.zeros(zeros.shape, device="cuda")
    gate[0, :16, 0, 0] = SUBNORMAL_LOG2_DECAY / 16 * math.log(2)
    gate[0, :16, 0, 1] = -60 / 16 * math.log(2)
    beta = torch.zeros(zeros.shape[:3], device="cuda")
    state = torch.randn(1, 1, D, D, device="cuda", generator=torch.Generator("cuda").manual_seed(3))
    return zeros, gate, beta, state


def _decayed(state: torch.Tensor) -> torch.Tensor:
    decay = torch.ones(D, dtype=torch.float64, device=state.device)
    decay[0], decay[1] = 2.0**SUBNORMAL_LOG2_DECAY, 2.0**-60
    return (state.double() * decay).float()


def test_fastmath_false_keeps_a_subnormal_state_decay(plan: str) -> None:
    """Forward, backward and no-state backward: a 2^-127 chunk decay survives as a subnormal.

    The flushing exp2 zeroes it, so fastmath=True turns the zero key into 0 * inf = NaN.
    """
    zeros, gate, beta, state = _decay_probe()
    leaves = [t.clone().requires_grad_() for t in (zeros, zeros, zeros, gate, beta, state)]
    output, final_state = chunk_kda(
        *leaves[:5],
        initial_state=leaves[5],
        cu_seqlens=cumulative_sequence_offsets([zeros.shape[1]]),
        output_final_state=True,
        fastmath=False,
        kernel_options=WARPDRIVE,
    )
    assert torch.equal(output, torch.zeros_like(output))
    expected = _decayed(state)
    torch.testing.assert_close(final_state, expected, rtol=1e-5, atol=0)
    assert final_state[..., 0].abs().min() > 0
    d_final_state = torch.randn_like(final_state)
    grads = torch.autograd.grad(final_state, leaves, d_final_state)
    torch.testing.assert_close(grads[5], _decayed(d_final_state), rtol=1e-5, atol=0)
    for grad in (*grads[:3], grads[4]):
        assert torch.equal(grad, torch.zeros_like(grad))
    # final = state * exp(sum_t gate_t) per key channel: every token shares one gate gradient.
    # Its 128-term sum carries 16-bit rounding (measured up to 9e-4 of the channel's absolute
    # sum); a flushed channel would be off by about 128^-0.5.
    terms = (d_final_state.double() * expected.double())[0, 0]
    d_gate = grads[3][0, :, 0].double()
    error = (d_gate - terms.sum(0)).abs().amax(0) / terms.abs().sum(0)
    assert error.max() < 1e-2, error.max()

    leaves = [t.clone().requires_grad_() for t in (zeros, zeros, zeros, gate, beta)]
    output, _ = chunk_kda(*leaves, fastmath=False, kernel_options=WARPDRIVE)
    grads = torch.autograd.grad(output, leaves, torch.ones_like(output))
    for tensor in (output, *grads):
        assert torch.equal(tensor, torch.zeros_like(tensor))


@pytest.mark.parametrize("tokens", [64, 256, 512])
def test_fastmath_false_summaries_keep_a_subnormal_decay(tokens: int) -> None:
    """The context-parallel summaries: A = diag(decay), B = C = 0 and R = A^T, also over the
    pieces of a split span (256 and 512 tokens), whose composition must not flush either."""
    zeros, gate, beta, _ = _decay_probe(tokens)
    bounds = torch.tensor([[0, zeros.shape[1]]], dtype=torch.int32, device="cuda")
    prepared = chunk_kda_prepare(zeros, zeros, zeros, gate, beta, fastmath=False, kernel_options=WARPDRIVE)
    identity = torch.eye(D, device="cuda").expand(1, 1, D, D)
    expected = torch.cat((torch.zeros_like(identity), _decayed(identity)), dim=2)
    torch.testing.assert_close(prepared.state_summaries(bounds), expected, rtol=1e-5, atol=0)
    backward = chunk_kda_prepare_backward(
        prepared.saved,
        torch.ones_like(zeros),
        None,
        scale=prepared.scale,
        fastmath=False,
        kernel_options=WARPDRIVE,
    )
    torch.testing.assert_close(backward.state_grad_summaries(bounds), expected, rtol=1e-5, atol=0)


def test_fastmath_false_matches_fastmath_true_bitwise_in_the_gate_range(plan: str) -> None:
    """Gates in [-5, 0] keep every decay normal, where both exponentials agree bit for bit."""
    lengths = [200, 65, 1, 127]
    q, k, value, gate, beta = make_kda_test_inputs(sum(lengths), heads=2, seed=5, normalize_qk=True, sigmoid_beta=True)
    generator = torch.Generator(device="cuda").manual_seed(6)
    state = torch.randn(len(lengths), 2, D, D, device="cuda", generator=generator) / 8
    d_output = torch.randn(value.shape, device="cuda", generator=generator).to(value.dtype)
    d_final_state = torch.randn_like(state)
    results = []
    for fastmath in (True, False):
        leaves = [t.clone().requires_grad_() for t in (q, k, value, gate, beta, state)]
        output, final_state = chunk_kda(
            *leaves[:5],
            initial_state=leaves[5],
            cu_seqlens=cumulative_sequence_offsets(lengths),
            output_final_state=True,
            fastmath=fastmath,
            kernel_options=WARPDRIVE,
        )
        grads = torch.autograd.grad((output, final_state), leaves, (d_output, d_final_state))
        leaves = [t.clone().requires_grad_() for t in (q, k, value, gate, beta)]
        local, _ = chunk_kda(
            *leaves,
            cu_seqlens=cumulative_sequence_offsets(lengths),
            fastmath=fastmath,
            kernel_options=WARPDRIVE,
        )
        local_grads = torch.autograd.grad(local, leaves, d_output)
        results.append((output, final_state, *grads, local, *local_grads))
    for index, (fast, exact) in enumerate(zip(*results, strict=True)):
        torch.testing.assert_close(exact, fast, rtol=0, atol=0, msg=f"result {index}")


def test_unsplit_summaries_match_across_fastmath_bitwise(monkeypatch) -> None:
    """Unsplit summaries share their arithmetic in both modes within the gate range; split ones
    compose on different walks (3xTF32 or FP32 FMA), so docs/linear.md excludes them."""
    from attn_gym.linear._delta_rule.warpdrive.drivers import summary

    monkeypatch.setattr(summary, "summary_span", lambda *args, **kwargs: 0)
    lengths = [200, 65, 1, 127]
    q, k, value, gate, beta = make_kda_test_inputs(sum(lengths), heads=2, seed=5, normalize_qk=True, sigmoid_beta=True)
    d_output = torch.randn_like(value)
    cu = cumulative_sequence_offsets(lengths)
    bounds = torch.stack((cu[:-1], cu[1:]), dim=1).contiguous()
    results = []
    for fastmath in (True, False):
        prepared = chunk_kda_prepare(
            q, k, value, gate, beta,
            cu_seqlens=cu,
            fastmath=fastmath,
            kernel_options=WARPDRIVE,
        )  # fmt: skip
        backward = chunk_kda_prepare_backward(
            prepared.saved, d_output, None, scale=prepared.scale, fastmath=fastmath,
            kernel_options=WARPDRIVE,
        )  # fmt: skip
        results.append((prepared.state_summaries(bounds), backward.state_grad_summaries(bounds)))
    for fast, exact in zip(*results, strict=True):
        torch.testing.assert_close(exact, fast, rtol=0, atol=0)
