"""Private backward validation for the warpdrive scalar-GDN kernels."""

from __future__ import annotations

from random import Random
from typing import Literal

import pytest
import torch

pytest.importorskip("cutlass.cute", reason="the warpdrive backend requires CuTeDSL")

from gdn_forward_oracle import check_forward

from attn_gym._backends.arch import cuda_runs_sm100_kernels
from attn_gym.linear._delta_rule.warpdrive.launchers.gdn_backward import (
    chunk_gdn_bwd_warpdrive_packed,
)
from attn_gym.testing.gdn import (
    GatePattern,
    gdn_reference_vjp,
    make_gdn_test_inputs,
)
from attn_gym.testing.kda import (
    assert_low_precision_accuracy,
    assert_matches_low_precision_reference,
)

pytestmark = pytest.mark.skipif(
    not cuda_runs_sm100_kernels(),
    reason="the warpdrive GDN path requires an SM100-family GPU",
)

BackwardStateMode = Literal["none", "initial", "cotangent"]


_BACKWARD_CASES = (
    pytest.param(
        (65,),
        torch.bfloat16,
        1,
        "isolated_negative_twenty",
        "none",
        id="t65-bf16-grouped-isolated-spike",
    ),
    pytest.param(
        (128,),
        torch.float16,
        2,
        "model_softplus",
        "initial",
        id="t128-fp16-equal-model-gate-initial",
    ),
    pytest.param(
        (63, 65, 0),
        torch.bfloat16,
        1,
        "near_zero",
        "cotangent",
        id="packed-bf16-grouped-near-zero-state-cotangent",
    ),
)

_FUZZ_CASES = (
    pytest.param(7, torch.bfloat16, 1, "mild", id="seed7-bf16-grouped-mild"),
    pytest.param(29, torch.float16, 2, "model_softplus", id="seed29-fp16-equal-model-gate"),
)


def reference_gradients(
    inputs: tuple[torch.Tensor, ...],
    d_output: torch.Tensor,
    precision: torch.dtype | None,
    initial_state: torch.Tensor | None,
    d_final_state: torch.Tensor | None,
    *,
    scale: float | None = None,
) -> tuple[torch.Tensor, ...]:
    """Differentiate public eager GDN at source precision or independently in FP64."""
    operands = inputs[:5] if initial_state is None else (*inputs[:5], initial_state)
    _, gradients = gdn_reference_vjp(
        operands,
        d_output,
        precision=precision,
        d_final_state=d_final_state,
        cu_seqlens=inputs[6],
        scale=scale,
    )
    return gradients


def make_cotangents(
    value: torch.Tensor,
    initial_state: torch.Tensor | None,
    *,
    seed: int,
    state_cotangent: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Create deterministic output and optional final-state cotangents."""
    generator = torch.Generator(device="cuda").manual_seed(seed)
    d_output = torch.randn(value.shape, dtype=value.dtype, device=value.device, generator=generator)
    if not state_cotangent:
        return d_output, None
    assert initial_state is not None
    d_final_state = torch.randn(
        initial_state.shape,
        dtype=initial_state.dtype,
        device=initial_state.device,
        generator=generator,
    )
    return d_output, d_final_state


def assert_gradients_match_references(
    inputs: tuple[torch.Tensor, ...],
    d_output: torch.Tensor,
    initial_state: torch.Tensor | None,
    d_final_state: torch.Tensor | None,
    *,
    absolute_dgate_floor: bool = False,
) -> tuple[torch.Tensor, ...]:
    """Compare every private backward result with source-precision and FP64 eager GDN."""
    source_gradients = reference_gradients(inputs, d_output, None, initial_state, d_final_state)
    high_gradients = reference_gradients(inputs, d_output, torch.float64, initial_state, d_final_state)
    actual_gradients = chunk_gdn_bwd_warpdrive_packed(
        *inputs[:5],
        d_output,
        inputs[6],
        initial_state,
        d_final_state,
    )
    names = ("dq", "dk", "dv", "dgate", "dbeta")
    if initial_state is not None:
        names += ("d_initial_state",)

    for name, actual, high, source in zip(
        names, actual_gradients[: len(names)], high_gradients, source_gradients, strict=True
    ):
        assert actual is not None
        if name == "dgate" and absolute_dgate_floor:
            # Uniform exp(-20) decay suppresses the carried state's contribution to dgate.
            # Bound its absolute error by one source epsilon at the other gradients' scale.
            dq, dk, dv, _, dbeta = high_gradients[:5]
            scale = max(g.abs().max().item() for g in (dq, dk, dv, dbeta))
            atol = torch.finfo(inputs[0].dtype).eps * scale
            torch.testing.assert_close(actual.double(), high, atol=atol, rtol=0)
            continue
        assert_low_precision_accuracy(actual, high, source, name, source_dtype=inputs[0].dtype)
    if initial_state is None:
        assert actual_gradients[-1] is None
    return actual_gradients


@pytest.mark.parametrize(("lengths", "dtype", "key_heads", "gate_pattern", "state_mode"), _BACKWARD_CASES)
def test_gdn_wd_backward_matches_curated_matrix(
    lengths: tuple[int, ...],
    dtype: torch.dtype,
    key_heads: int,
    gate_pattern: GatePattern,
    state_mode: BackwardStateMode,
) -> None:
    """Check grouped/equal heads, BT64 boundaries, gates, and all state-gradient modes."""
    inputs = make_gdn_test_inputs(
        lengths,
        key_heads=key_heads,
        value_heads=2,
        gate_pattern=gate_pattern,
        dtype=dtype,
        seed=sum(lengths) + key_heads,
    )
    initial_state = None if state_mode == "none" else inputs[5]
    d_output, d_final_state = make_cotangents(
        inputs[2],
        initial_state,
        seed=sum(lengths) + 47,
        state_cotangent=state_mode == "cotangent",
    )
    assert_gradients_match_references(inputs, d_output, initial_state, d_final_state)


@pytest.mark.parametrize(
    ("dtype", "key_heads"),
    (
        pytest.param(torch.bfloat16, 1, id="bf16-grouped"),
        pytest.param(torch.float16, 2, id="fp16-equal"),
    ),
)
def test_gdn_wd_backward_uniform_negative_twenty_matches_reference(dtype: torch.dtype, key_heads: int) -> None:
    """At uniform -20 gates, dq, dk, dv and dbeta meet the usual budgets; dgate, whose carried-state
    terms the decay suppresses, is only bounded in absolute terms."""
    inputs = make_gdn_test_inputs(
        (129,),
        key_heads=key_heads,
        value_heads=2,
        gate_pattern="uniform_negative_twenty",
        dtype=dtype,
        seed=131 + key_heads,
    )
    d_output, _ = make_cotangents(inputs[2], None, seed=137 + key_heads, state_cotangent=False)
    assert_gradients_match_references(inputs, d_output, None, None, absolute_dgate_floor=True)


@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float16))
@pytest.mark.parametrize("beta_value", (0.0, 1e-12, 1e-10, 1e-8))
def test_gdn_wd_backward_preserves_small_beta_gradient(dtype: torch.dtype, beta_value: float) -> None:
    """dBeta must remain defined when the write gate is zero or very small."""
    shape = (1, 2, 1, 128)
    q = torch.zeros(shape, device="cuda", dtype=dtype)
    k = torch.zeros_like(q)
    value = torch.zeros_like(q)
    q[..., 0] = 1
    k[..., 0] = 1
    value[0, 0, 0, 0] = 1
    value[0, 1, 0, 0] = 2  # Makes both the residual and strict-lower dBeta terms nonzero.
    gate = torch.zeros(shape[:-1], device="cuda")
    beta = torch.tensor([[[1.0], [beta_value]]], device="cuda")
    d_output = torch.zeros_like(value)
    d_output[0, 1, 0, 0] = 1
    cu_seqlens = torch.tensor([0, 2], device="cuda", dtype=torch.int32)
    inputs = (q, k, value, gate, beta, None, cu_seqlens)

    gradients = chunk_gdn_bwd_warpdrive_packed(*inputs[:5], d_output, cu_seqlens, scale=1.0)
    expected_gradients = reference_gradients(inputs, d_output, torch.float64, None, None, scale=1.0)

    for actual, expected in zip(gradients[:5], expected_gradients, strict=True):
        assert torch.equal(actual, expected.to(actual.dtype))
    assert gradients[4][0, 1, 0].item() == 1.0


def test_gdn_wd_backward_fp16_beta_free_z_stays_in_range() -> None:
    """The beta-free Z = -130560 here exceeds FP16 range; staging it must not overflow."""
    shape = (1, 2, 1, 128)
    q = torch.zeros(shape, device="cuda", dtype=torch.float16)
    k = torch.zeros_like(q)
    value = torch.zeros_like(q)
    q[..., 0] = 1
    k[..., 0] = 16
    value[..., 0] = 1
    gate = torch.zeros(shape[:-1], device="cuda")
    beta = torch.tensor([[[2.0**-12], [1.0]]], device="cuda")
    d_output = torch.zeros_like(value)
    d_output[0, 1, 0, 0] = 32
    cu_seqlens = torch.tensor([0, 2], device="cuda", dtype=torch.int32)
    inputs = (q, k, value, gate, beta, None, cu_seqlens)

    gradients = chunk_gdn_bwd_warpdrive_packed(*inputs[:5], d_output, cu_seqlens, scale=1.0)
    expected_gradients = reference_gradients(inputs, d_output, torch.float64, None, None, scale=1.0)

    names = ("dq", "dk", "dv", "dgate", "dbeta")
    # With one active coordinate and dyadic operands, allow only FP16 rounding against FP64.
    for name, actual, expected in zip(names, gradients[:5], expected_gradients, strict=True):
        assert_low_precision_accuracy(actual, expected, expected, name, source_dtype=torch.float16)


def test_gdn_wd_backward_mixed_small_beta_matches_reference() -> None:
    """Direct dBeta must survive zero and small beta across persistent chunks."""
    inputs = make_gdn_test_inputs(
        (64, 65, 0),
        key_heads=1,
        value_heads=2,
        dtype=torch.bfloat16,
        seed=151,
    )
    beta = inputs[4]
    beta[:, ::4] = 0.0
    beta[:, 1::4] = 1e-12
    beta[:, 2::4] = 1e-8
    d_output, d_final_state = make_cotangents(inputs[2], inputs[5], seed=157, state_cotangent=True)

    assert_gradients_match_references(inputs, d_output, inputs[5], d_final_state)


def test_gdn_wd_chain_backward_mixed_small_beta_matches_reference(monkeypatch) -> None:
    """The piece-chain backward runs its own bprop launch; dBeta must stay exact there too."""
    from attn_gym.linear._delta_rule.warpdrive.drivers import gdn as gdn_driver

    cost = gdn_driver.CHAIN_COST_BWD[128]
    monkeypatch.setitem(gdn_driver.CHAIN_COST_BWD, 128, cost._replace(overhead_tokens=0))
    inputs = make_gdn_test_inputs((2048,), key_heads=1, value_heads=2, dtype=torch.bfloat16, seed=163)
    assert gdn_driver.BackwardPlan.build(2048, 1, 2, 128, inputs[0].device).chain.slots > 1
    beta = inputs[4]
    beta[:, ::4] = 0.0
    beta[:, 1::4] = 1e-12
    d_output, d_final_state = make_cotangents(inputs[2], inputs[5], seed=167, state_cotangent=True)

    assert_gradients_match_references(inputs, d_output, inputs[5], d_final_state)


@pytest.mark.parametrize("unstable", ["first", "last"])
def test_gdn_wd_seedless_chain_ignores_overflowed_end_transition(unstable, monkeypatch) -> None:
    """The transition overflows along e0, but the only live state and cotangent use e1."""
    from attn_gym.linear import chunk_gdn
    from attn_gym.linear._delta_rule.warpdrive.drivers import gdn, plan

    length, heads, dim = 8192, 64, 128
    args = (length, 1, heads, dim, torch.device("cuda"))
    if gdn.ForwardPlan.build(*args).chain is not None or gdn.BackwardPlan.build(*args).chain != plan.PieceTable(2):
        # Exercise the same dead end transitions even when the cost model would not choose this plan.
        monkeypatch.setattr(plan, "_chain_pieces", lambda *args, reverse: 2 if reverse else 0)
    q = torch.zeros((1, length, heads, dim), dtype=torch.bfloat16, device="cuda")
    k, v, d_output = (torch.zeros_like(q) for _ in range(3))
    gate = torch.zeros(q.shape[:-1], device="cuda")
    beta = torch.zeros_like(gate)
    block = slice(0, 256) if unstable == "first" else slice(-256, None)
    k[:, block, :, 0], beta[:, block] = 1, 3  # M[e0, e0] = (-2)**256, even with zero incoming state.

    # Write 1/2 into S[2, 1] just before the cut; read it and send its cotangent back across the cut.
    write, read = length // 2 - 1, length // 2
    k[:, write, :, 1], v[:, write, :, 2], beta[:, write] = 1, 1, 0.5
    q[:, read, :, 1], d_output[:, read, :, 2] = 1, 1
    leaves = [t.requires_grad_() for t in (q, k, v, gate, beta)]

    def run(*, invariant: bool) -> tuple[torch.Tensor, ...]:
        output, _ = chunk_gdn(
            *leaves, scale=1.0, kernel_options={"backend": "warpdrive", "batch_invariant": invariant, "autotune": False}
        )
        return (output.detach(), *torch.autograd.grad(output, leaves, d_output))

    uncut = run(invariant=True)
    chained = run(invariant=False)
    for name, got, want in zip(("output", "dq", "dk", "dv", "dgate", "dbeta"), chained, uncut, strict=True):
        assert torch.isfinite(want).all(), name
        assert torch.equal(got, want), name
    output, dq, dk, dv, dgate, dbeta = chained
    for half in (output[:, read, :, 2], dq[:, read, :, 1], dk[:, write, :, 1], dv[:, write, :, 2], dgate[:, read]):
        assert (half == 0.5).all()
    assert (dbeta[:, write] == 1).all()


def test_gdn_wd_backward_rejects_mismatched_output_gradient_dtype() -> None:
    q, k, value, gate, beta, _state, cu_seqlens = make_gdn_test_inputs(
        (64,), key_heads=1, value_heads=1, dtype=torch.bfloat16, seed=143
    )
    with pytest.raises(TypeError, match="d_output must use q.dtype"):
        chunk_gdn_bwd_warpdrive_packed(
            q,
            k,
            value,
            gate,
            beta,
            torch.randn_like(value, dtype=torch.float32),
            cu_seqlens,
        )


def test_gdn_wd_backward_checkpoint_uses_v_by_k_state_at_token_64() -> None:
    """Regression for loading the BT64 entering-state checkpoint with transposed V/K axes."""
    inputs = make_gdn_test_inputs((65,), key_heads=2, value_heads=2, dtype=torch.float16, seed=149)
    q, k, value, gate, beta, _state, cu_seqlens = inputs
    key_index, value_index = 11, 17
    q.zero_()
    k.zero_()
    value.zero_()
    gate.zero_()
    beta.zero_()
    k[0, 0, 0, key_index] = 1
    value[0, 0, 0, value_index] = 1
    beta[0, 0, 0] = 1
    q[0, 64, 0, key_index] = 1
    d_output = torch.zeros_like(value)
    d_output[0, 64, 0, value_index] = 1

    source_gradients = reference_gradients(inputs, d_output, None, None, None)
    high_gradients = reference_gradients(inputs, d_output, torch.float64, None, None)
    actual_gradients = chunk_gdn_bwd_warpdrive_packed(q, k, value, gate, beta, d_output, cu_seqlens)

    # The checkpoint entering token 64 has S[V=17, K=11] != S[K=11, V=17].
    assert_matches_low_precision_reference(
        actual_gradients[0][0, 64, 0],
        high_gradients[0][0, 64, 0],
        source_gradients[0][0, 64, 0],
        "dQ at the first token after the BT64 checkpoint",
        source_dtype=q.dtype,
    )


def random_packed_lengths(seed: int) -> tuple[int, ...]:
    """Generate a bounded deterministic multi-sequence shape with one empty sequence."""
    random = Random(seed)
    lengths = [random.randrange(1, 130) for _ in range(3)]
    lengths.insert(random.randrange(4), 0)
    return tuple(lengths)


@pytest.mark.parametrize(("seed", "dtype", "key_heads", "gate_pattern"), _FUZZ_CASES)
def test_gdn_wd_packed_differential_fuzz(
    seed: int, dtype: torch.dtype, key_heads: int, gate_pattern: GatePattern
) -> None:
    """Differentially fuzz packed launcher paths against source-precision and FP64 eager GDN."""
    inputs = make_gdn_test_inputs(
        random_packed_lengths(seed),
        key_heads=key_heads,
        value_heads=2,
        gate_pattern=gate_pattern,
        dtype=dtype,
        seed=seed,
    )
    d_output, d_final_state = make_cotangents(inputs[2], inputs[5], seed=seed + 1, state_cotangent=True)
    check_forward(inputs, inputs[5], output_final_state=True)
    assert_gradients_match_references(inputs, d_output, inputs[5], d_final_state)


def test_gdn_backward_rejects_more_query_than_value_heads(monkeypatch):
    """Grouped value heads (HQ > HV) are rejected before dispatch; the kernel stores dV per value
    head and would otherwise let several query heads overwrite one dV head."""
    from attn_gym.linear._delta_rule.warpdrive.launchers import gdn_backward as adapter

    q = torch.zeros(1, 16, 2, 128, dtype=torch.bfloat16, device="cuda")
    value = q[:, :, :1].contiguous()
    gate = torch.zeros(1, 16, 1, device="cuda")
    cu = torch.tensor([0, 16], dtype=torch.int32, device="cuda")

    def invalid_dispatch(*args, **kwargs):
        pytest.fail("unsupported grouped-value heads reached the driver")

    monkeypatch.setattr(adapter, "gdn_backward", invalid_dispatch)
    with pytest.raises(ValueError, match="value heads must be divisible by query heads"):
        adapter.chunk_gdn_bwd_warpdrive_packed(q, q, value, gate, gate, value, cu)
