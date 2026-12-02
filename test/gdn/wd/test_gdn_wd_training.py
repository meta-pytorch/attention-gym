"""Public autograd and framework integration for scalar-GDN warpdrive."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest
import torch

pytest.importorskip("cutlass.cute", reason="the warpdrive backend requires CuTeDSL")

from attn_gym._backends.arch import cuda_runs_sm100_kernels
from attn_gym.linear import chunk_gdn as public_chunk_gdn
from attn_gym.linear.gdn.impl.warpdrive_ops import (
    chunk_gdn_warpdrive_packed_bwd_op,
    chunk_gdn_warpdrive_packed_bwd_with_state_op,
    chunk_gdn_warpdrive_packed_fwd_op,
    chunk_gdn_warpdrive_packed_fwd_with_initial_state_op,
    chunk_gdn_warpdrive_packed_fwd_with_state_op,
)
from attn_gym.testing import make_gdn_test_inputs
from attn_gym.testing.kda import (
    assert_matches_low_precision_reference,
    clone_kda_inputs,
    cumulative_sequence_offsets,
    relative_rms_error,
)

pytestmark = pytest.mark.skipif(
    not cuda_runs_sm100_kernels(),
    reason="the warpdrive GDN path requires an SM100-family GPU",
)

_WARPDRIVE_KERNEL_OPTIONS = {"backend": "warpdrive"}
_FUSED_KERNEL_OPTIONS = {"backend": "fused"}


def chunk_gdn(*args, **kwargs):
    """Route fused calls in this module through the warpdrive backend."""
    if kwargs.get("impl") == "fused":
        kwargs.setdefault("kernel_options", _WARPDRIVE_KERNEL_OPTIONS)
    return public_chunk_gdn(*args, **kwargs)


def reference_results(
    inputs: tuple[torch.Tensor, ...], precision: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the packed eager GDN oracle with final state in one precision."""
    q, k, value, gate, beta, state, cu_seqlens = inputs
    output, final_state = chunk_gdn(
        q.to(precision),
        k.to(precision),
        value.to(precision),
        gate.to(precision),
        beta.to(precision),
        state.to(precision),
        cu_seqlens=cu_seqlens,
        output_final_state=True,
        impl="reference",
    )
    assert final_state is not None
    return output, final_state


@pytest.mark.parametrize("final_state_only", [False, True], ids=["both", "final-state-only"])
def test_public_gdn_warpdrive_packed_forward_and_six_gradients(final_state_only: bool) -> None:
    """Public fused execution must match eager output, state, and every gradient."""
    inputs = make_gdn_test_inputs(
        (65, 0, 63),
        key_heads=1,
        value_heads=2,
        gate_pattern="isolated_negative_twenty",
        requires_grad=True,
        seed=307,
    )
    low = reference_results(inputs, torch.float32)
    high = reference_results(inputs, torch.float64)
    actual = chunk_gdn(
        *inputs[:6],
        cu_seqlens=inputs[6],
        output_final_state=True,
        impl="fused",
    )
    assert actual[1] is not None
    for name, actual_tensor, high_tensor, low_tensor in zip(
        ("output", "state"), actual, high, low, strict=True
    ):
        assert_matches_low_precision_reference(
            actual_tensor,
            high_tensor,
            low_tensor,
            name,
            source_dtype=inputs[0].dtype,
        )

    torch.manual_seed(311)
    cotangents = (torch.randn_like(actual[0]), torch.randn_like(actual[1]))
    if final_state_only:
        cotangents[0].zero_()
        actual_gradients = torch.autograd.grad(actual[1], inputs[:6], cotangents[1])
    else:
        actual_gradients = torch.autograd.grad(actual, inputs[:6], cotangents)
    low_targets = tuple(tensor.detach().float().requires_grad_() for tensor in inputs[:6])
    high_targets = tuple(tensor.detach().double().requires_grad_() for tensor in inputs[:6])
    low_result = chunk_gdn(
        *low_targets,
        cu_seqlens=inputs[6],
        output_final_state=True,
        impl="reference",
    )
    high_result = chunk_gdn(
        *high_targets,
        cu_seqlens=inputs[6],
        output_final_state=True,
        impl="reference",
    )
    low_gradients = torch.autograd.grad(
        low_result,
        low_targets,
        tuple(cotangent.float() for cotangent in cotangents),
    )
    high_gradients = torch.autograd.grad(
        high_result,
        high_targets,
        tuple(cotangent.double() for cotangent in cotangents),
    )
    for name, actual_gradient, high_gradient, low_gradient in zip(
        ("dq", "dk", "dv", "dgate", "dbeta", "dstate"),
        actual_gradients,
        high_gradients,
        low_gradients,
        strict=True,
    ):
        assert_matches_low_precision_reference(
            actual_gradient,
            high_gradient,
            low_gradient,
            name,
            source_dtype=inputs[0].dtype,
        )


def test_public_gdn_warpdrive_grouped_h4_h12_forward_backward() -> None:
    """A non-power-of-two Q/K sharing group must reduce gradients correctly."""
    inputs = make_gdn_test_inputs(
        (65,), key_heads=4, value_heads=12, dtype=torch.bfloat16, requires_grad=True, seed=310
    )
    actual = chunk_gdn(*inputs[:5], impl="fused")[0]
    low_targets = tuple(tensor.detach().float().requires_grad_() for tensor in inputs[:5])
    high_targets = tuple(tensor.detach().double().requires_grad_() for tensor in inputs[:5])
    low = chunk_gdn(*low_targets, impl="reference")[0]
    high = chunk_gdn(*high_targets, impl="reference")[0]
    assert_matches_low_precision_reference(
        actual, high, low, "H4/H12 output", source_dtype=inputs[0].dtype
    )
    d_output = torch.randn_like(actual)
    actual_gradients = torch.autograd.grad(actual, inputs[:5], d_output)
    low_gradients = torch.autograd.grad(low, low_targets, d_output.float())
    high_gradients = torch.autograd.grad(high, high_targets, d_output.double())
    for name, actual_gradient, high_gradient, low_gradient in zip(
        ("dq", "dk", "dv", "dgate", "dbeta"),
        actual_gradients,
        high_gradients,
        low_gradients,
        strict=True,
    ):
        assert_matches_low_precision_reference(
            actual_gradient,
            high_gradient,
            low_gradient,
            f"H4/H12 {name}",
            source_dtype=inputs[0].dtype,
        )


def test_public_gdn_warpdrive_h64_custom_scale_forward_backward() -> None:
    """Production head count and a non-default scale must match the eager oracle."""
    inputs = make_gdn_test_inputs(
        (64,), key_heads=64, value_heads=64, dtype=torch.bfloat16, requires_grad=True, seed=312
    )
    scale = 0.125
    actual = chunk_gdn(*inputs[:5], scale=scale, impl="fused")[0]
    low_targets = tuple(tensor.detach().float().requires_grad_() for tensor in inputs[:5])
    high_targets = tuple(tensor.detach().double().requires_grad_() for tensor in inputs[:5])
    low = chunk_gdn(*low_targets, scale=scale, impl="reference")[0]
    high = chunk_gdn(*high_targets, scale=scale, impl="reference")[0]
    assert_matches_low_precision_reference(
        actual, high, low, "H64 custom-scale output", source_dtype=inputs[0].dtype
    )
    d_output = torch.randn_like(actual)
    actual_gradients = torch.autograd.grad(actual, inputs[:5], d_output)
    low_gradients = torch.autograd.grad(low, low_targets, d_output.float())
    high_gradients = torch.autograd.grad(high, high_targets, d_output.double())
    for name, actual_gradient, high_gradient, low_gradient in zip(
        ("dq", "dk", "dv", "dgate", "dbeta"),
        actual_gradients,
        high_gradients,
        low_gradients,
        strict=True,
    ):
        assert_matches_low_precision_reference(
            actual_gradient,
            high_gradient,
            low_gradient,
            f"H64 custom-scale {name}",
            source_dtype=inputs[0].dtype,
        )


@pytest.mark.parametrize("permuted", [False, True], ids=["compact", "batch-token-permuted"])
def test_public_gdn_warpdrive_dense_batch_lowers_to_packed(permuted: bool) -> None:
    """Dense B>1 calls must preserve reference outputs, states, and gradients."""
    packed = make_gdn_test_inputs(
        (65, 65), key_heads=1, value_heads=2, dtype=torch.float16, requires_grad=True, seed=313
    )
    dense = tuple(tensor.reshape(2, 65, *tensor.shape[2:]) for tensor in packed[:5])
    if permuted:
        dense = tuple(t.transpose(0, 1).contiguous().transpose(0, 1) for t in dense)
    state = packed[5]
    expected = chunk_gdn(*dense, state, output_final_state=True, impl="reference")
    actual = chunk_gdn(*dense, state, output_final_state=True, impl="fused")
    assert actual[1] is not None and expected[1] is not None
    torch.testing.assert_close(actual[0], expected[0], rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(actual[1], expected[1], rtol=2e-2, atol=2e-2)

    d_output = torch.randn_like(actual[0])
    d_state = torch.randn_like(actual[1])
    actual_gradients = torch.autograd.grad(actual, (*dense, state), (d_output, d_state))
    expected_gradients = torch.autograd.grad(expected, (*dense, state), (d_output, d_state))
    for actual_gradient, expected_gradient in zip(
        actual_gradients, expected_gradients, strict=True
    ):
        torch.testing.assert_close(actual_gradient, expected_gradient, rtol=5e-2, atol=5e-2)


def _poisoned_final_state(inputs, options):
    """An unwritten row can look zero until its actual output allocation is poisoned."""
    graph = torch.cuda.CUDAGraph()
    with torch.no_grad(), torch.cuda.graph(graph):
        _, final_state = public_chunk_gdn(*inputs, **options)
    final_state.fill_(torch.nan)
    graph.replay()
    return final_state


@pytest.mark.parametrize(
    ("packed", "invariant"),
    [(False, True), (True, False)],
    ids=["dense-invariant", "packed-with-empties"],
)
def test_final_state_from_implicit_zero(packed: bool, invariant: bool) -> None:
    """The final state and its VJP match an explicit zero seed, including empty documents."""
    inputs = make_gdn_test_inputs(
        (0, 65, 0, 63) if packed else 65, batch=1 if packed else 3, seed=341, requires_grad=True
    )
    *operands, state, cu_seqlens = inputs
    options = {
        "cu_seqlens": cu_seqlens,
        "output_final_state": True,
        "kernel_options": {**_WARPDRIVE_KERNEL_OPTIONS, "batch_invariant": invariant},
    }
    expected = public_chunk_gdn(*operands, torch.zeros_like(state), **options)
    compiled = torch.compile(public_chunk_gdn, fullgraph=True, dynamic=True)
    actual = compiled(*operands, **options)
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want, rtol=0, atol=0)
    final_state, zero_seed_final = actual[1], expected[1]
    assert final_state is not None and zero_seed_final is not None
    for seed in (None, state):
        _, reference = public_chunk_gdn(*operands, seed, **options)
        replayed = _poisoned_final_state((*operands, seed), options)
        torch.testing.assert_close(replayed, reference, rtol=0, atol=0)
        if packed:
            empty = cu_seqlens[1:] == cu_seqlens[:-1]
            entry = torch.zeros_like(state[empty]) if seed is None else seed[empty]
            torch.testing.assert_close(replayed[empty], entry, rtol=0, atol=0)

    # No output cotangent: all nonzero gradients must come from the final state alone.
    d_state = state.detach()  # Nonuniform across documents, heads and state coordinates.
    got = torch.autograd.grad(final_state, operands, d_state)
    want = torch.autograd.grad(zero_seed_final, operands, d_state)
    for gradient, reference in zip(got, want, strict=True):
        torch.testing.assert_close(gradient, reference, rtol=0, atol=0)


def test_gdn_wd_raw_operator_registration() -> None:
    """Every fixed-arity raw schema must agree with runtime and fake metadata."""
    q, k, value, gate, beta, state, cu_seqlens = make_gdn_test_inputs(
        (65, 63), key_heads=1, value_heads=2, dtype=torch.bfloat16, seed=317
    )
    d_output = torch.randn_like(value)
    d_state = torch.randn_like(state)
    scale = 128**-0.5
    test_utils = ("test_schema", "test_faketensor", "test_aot_dispatch_dynamic")
    # The split flag does not change schemas or fake layouts; True also routes the split scheduler.
    torch.library.opcheck(
        chunk_gdn_warpdrive_packed_fwd_op,
        (q, k, value, gate, beta, cu_seqlens, True, scale),
        test_utils=test_utils,
    )
    torch.library.opcheck(
        chunk_gdn_warpdrive_packed_bwd_op,
        (q, k, value, gate, beta, d_output, cu_seqlens, True, scale),
        test_utils=test_utils,
    )
    torch.library.opcheck(
        chunk_gdn_warpdrive_packed_fwd_with_initial_state_op,
        (q, k, value, gate, beta, state, cu_seqlens, scale),
        test_utils=test_utils,
    )
    operands = (q, k, value, gate, beta)
    permuted = tuple(t.movedim(1, -1).contiguous().movedim(-1, 1) for t in operands)
    for entry_state in (None, state.transpose(-2, -1)):
        torch.library.opcheck(
            chunk_gdn_warpdrive_packed_fwd_with_state_op,
            (*permuted, entry_state, cu_seqlens, scale),
            test_utils=test_utils,
        )
    # A final state without an entry state routes its cotangent through the no-state backward.
    torch.library.opcheck(
        chunk_gdn_warpdrive_packed_bwd_op,
        (*permuted, d_output, cu_seqlens, False, scale, False, d_state.transpose(-2, -1)),
        test_utils=test_utils,
    )
    for state_cotangent in (None, d_state):
        torch.library.opcheck(
            chunk_gdn_warpdrive_packed_bwd_with_state_op,
            (
                q,
                k,
                value,
                gate,
                beta,
                d_output,
                state.transpose(-2, -1),
                state_cotangent,
                cu_seqlens,
                scale,
            ),
            test_utils=test_utils,
        )


def test_gdn_wd_backward_fake_preserves_leading_strides() -> None:
    """Backward fakes must expose the exact layouts returned by the CUDA wrapper."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    q, k, value, gate, beta, _state, cu_seqlens = make_gdn_test_inputs(
        (65,), key_heads=2, value_heads=2, dtype=torch.bfloat16, seed=319
    )
    inputs = tuple(
        torch.as_strided(
            tensor,
            tensor.shape,
            (tensor.stride(0) + 16 // tensor.element_size(), *tensor.stride()[1:]),
        )
        for tensor in (q, k, value, gate, beta)
    )
    d_output = torch.randn_like(value)
    arguments = (*inputs, d_output, cu_seqlens)
    actual = chunk_gdn_warpdrive_packed_bwd_op(*arguments, False, 128**-0.5)
    with FakeTensorMode() as mode:
        fake_arguments = tuple(mode.from_tensor(tensor) for tensor in arguments)
        fake = chunk_gdn_warpdrive_packed_bwd_op(*fake_arguments, False, 128**-0.5)

    expected_strides = tuple(tensor.stride() for tensor in inputs)
    assert tuple(tensor.stride() for tensor in actual) == expected_strides
    assert tuple(tensor.stride() for tensor in fake) == expected_strides


# Each case is a fresh subprocess (a device assert poisons the CUDA context). Every state mode
# runs eager and compiled, and every invalid-offset class (nonzero start, decreasing, past the
# end) reaches both; test_wd_invalid_offsets.py covers the other warpdrive schedules.
@pytest.mark.parametrize(
    ("mode", "compiled", "offsets"),
    [
        pytest.param("no_state", False, [1, 3], id="no_state-eager-nonzero-start"),
        pytest.param("no_state", True, [0, 4, 3], id="no_state-compiled-decreasing"),
        pytest.param("initial_only", False, [0, 9], id="initial_only-eager-past-end"),
        pytest.param("initial_only", True, [1, 3], id="initial_only-compiled-nonzero-start"),
        pytest.param("with_state", False, [0, 4, 3], id="with_state-eager-decreasing"),
        pytest.param("with_state", True, [0, 9], id="with_state-compiled-past-end"),
    ],
)
def test_public_gdn_warpdrive_rejects_invalid_packed_offset_values(
    mode: str, compiled: bool, offsets: list[int]
) -> None:
    """Device-side boundary validation must fail before invalid TMA descriptors execute."""
    code = f"""
import torch
from attn_gym.linear import chunk_gdn
shape = (1, 8, 2, 128)
q = torch.randn(shape, device='cuda', dtype=torch.bfloat16)
k = torch.randn_like(q)
v = torch.randn_like(q)
gate = -torch.rand(shape[:3], device='cuda')
beta = torch.rand(shape[:3], device='cuda')
cu = torch.tensor({[0] + [3] * (len(offsets) - 1)!r}, dtype=torch.int32, device='cuda')
state = torch.zeros(({len(offsets) - 1}, 2, 128, 128), device='cuda')
call = torch.compile(chunk_gdn, fullgraph=True) if {compiled!r} else chunk_gdn
kwargs = dict(
    initial_state=state if {mode!r} != 'no_state' else None,
    output_final_state={mode!r} == 'with_state',
    cu_seqlens=cu,
    impl='fused',
    kernel_options={{"backend": "warpdrive"}},
)
call(q, k, v, gate, beta, **kwargs)
torch.cuda.synchronize()
print('valid offsets completed', flush=True)
cu.copy_(torch.tensor({offsets!r}, dtype=torch.int32, device='cuda'))
call(q, k, v, gate, beta, **kwargs)
torch.cuda.synchronize()
"""
    try:
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
            env={**os.environ, "CUDA_LAUNCH_BLOCKING": "1"},
        )
    except subprocess.TimeoutExpired:
        pytest.fail("invalid packed offsets hung instead of failing validation")
    assert "valid offsets completed" in result.stdout, result.stdout + result.stderr
    assert result.returncode != 0, "invalid packed offsets reached the warpdrive kernel"
    assert "invalid packed cu_seqlens" in result.stderr, result.stdout + result.stderr


def test_public_gdn_warpdrive_casts_low_precision_gate_and_beta_with_gradients() -> None:
    """FP32 gate normalization must preserve low-precision output and gradient accuracy."""
    q, k, value, gate, beta, _state, _cu_seqlens = make_gdn_test_inputs(
        (65,), key_heads=2, value_heads=2, dtype=torch.bfloat16, seed=327
    )
    quantized = tuple(
        tensor.detach().to(torch.bfloat16).requires_grad_() for tensor in (q, k, value, gate, beta)
    )
    actual_inputs = clone_kda_inputs(quantized)
    source_inputs = clone_kda_inputs(quantized)
    high_inputs = clone_kda_inputs(quantized, dtype=torch.float64)
    actual_output = chunk_gdn(*actual_inputs, impl="fused")[0]
    source_output = chunk_gdn(*source_inputs, impl="reference")[0]
    high_output = chunk_gdn(*high_inputs, impl="reference")[0]
    d_output = torch.randn_like(actual_output)
    actual_gradients = torch.autograd.grad(actual_output, actual_inputs, d_output)
    source_gradients = torch.autograd.grad(source_output, source_inputs, d_output)
    high_gradients = torch.autograd.grad(high_output, high_inputs, d_output.double())

    assert_matches_low_precision_reference(
        actual_output,
        high_output,
        source_output,
        "low-precision gate output",
        source_dtype=torch.bfloat16,
    )
    for name, actual, high, source in zip(
        ("dq", "dk", "dv", "dgate", "dbeta"),
        actual_gradients,
        high_gradients,
        source_gradients,
        strict=True,
    ):
        assert actual.dtype == torch.bfloat16
        assert_matches_low_precision_reference(
            actual,
            high,
            source,
            f"low-precision gate {name}",
            source_dtype=torch.bfloat16,
        )


def test_public_gdn_warpdrive_broadcast_gate_and_beta_backward() -> None:
    """Stride-0 FP32 gate/beta reach the warpdrive ops unchanged; backward must still run."""
    q, k, value, gate, beta, _state, cu_seqlens = make_gdn_test_inputs(
        (65, 63), key_heads=2, value_heads=2, seed=331
    )
    heads = gate.shape[-1]
    d_output = torch.randn_like(value)
    gradients = []
    for impl in ("fused", "reference"):
        leaves = tuple(
            tensor[..., :1].detach().float().requires_grad_() for tensor in (gate, beta)
        )
        broadcast = tuple(leaf.expand(*leaf.shape[:-1], heads) for leaf in leaves)
        output = chunk_gdn(q, k, value, *broadcast, cu_seqlens=cu_seqlens, impl=impl)[0]
        gradients.append(torch.autograd.grad(output, leaves, d_output))
    for actual, expected in zip(*gradients, strict=True):
        assert relative_rms_error(actual, expected) < 2e-2


def test_public_gdn_warpdrive_no_state_backward_initializes_cuda_device() -> None:
    """The custom-autograd callback must restore a distinct caller CUDA device."""
    if torch.cuda.device_count() < 2:
        pytest.skip("CUDA device restoration requires at least two visible GPUs")
    inputs = make_gdn_test_inputs((65,), key_heads=2, value_heads=2, requires_grad=True, seed=329)
    output, final_state = chunk_gdn(*inputs[:5], impl="fused")
    assert final_state is None
    input_device = inputs[0].device.index
    assert input_device is not None
    caller_device = 1 if input_device == 0 else 0
    with torch.cuda.device(caller_device):
        gradients = torch.autograd.grad(output, inputs[:5], torch.randn_like(output))
        assert torch.cuda.current_device() == caller_device
    assert all(torch.isfinite(gradient).all() for gradient in gradients)


@pytest.mark.parametrize("layout", ["misaligned", "inner_stride"])
def test_public_compiled_gdn_normalizes_unsupported_q_layout(layout: str) -> None:
    """Compiled public execution must match eager normalization for supported tensor values."""
    q, k, value, gate, beta, _state, _cu_seqlens = make_gdn_test_inputs(
        (65,), key_heads=2, value_heads=2, dtype=torch.bfloat16, seed=330
    )
    if layout == "misaligned":
        storage = torch.empty(q.numel() + 1, dtype=q.dtype, device=q.device)
        candidate_q = storage[1:].view_as(q).copy_(q)
    else:
        storage = torch.empty(q.numel() * 2, dtype=q.dtype, device=q.device)
        candidate_q = torch.as_strided(
            storage,
            q.shape,
            (q.stride(0) * 2, q.stride(1) * 2, q.stride(2) * 2, 2),
        ).copy_(q)

    @torch.compile(fullgraph=True)
    def compiled(query, key, values, gates, betas):
        return chunk_gdn(query, key, values, gates, betas, impl="fused")[0]

    expected = chunk_gdn(candidate_q, k, value, gate, beta, impl="fused")[0]
    actual = compiled(candidate_q, k, value, gate, beta)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_public_gdn_warpdrive_fullgraph_forward_backward() -> None:
    """Strict compilation must retain the public stateful autograd contract."""
    inputs = make_gdn_test_inputs(
        (65, 0, 63), key_heads=1, value_heads=2, requires_grad=True, seed=331
    )

    @torch.compile(fullgraph=True)
    def compiled(q, k, value, gate, beta, state, cu_seqlens):
        return chunk_gdn(
            q,
            k,
            value,
            gate,
            beta,
            state,
            cu_seqlens=cu_seqlens,
            output_final_state=True,
            impl="fused",
        )

    actual_inputs = (*clone_kda_inputs(inputs[:-1]), inputs[-1])
    expected = chunk_gdn(*inputs[:6], cu_seqlens=inputs[6], output_final_state=True, impl="fused")
    actual = compiled(*actual_inputs)
    assert expected[1] is not None and actual[1] is not None
    for actual_tensor, expected_tensor in zip(actual, expected, strict=True):
        torch.testing.assert_close(actual_tensor, expected_tensor, rtol=0, atol=0)
    cotangents = (torch.randn_like(actual[0]), torch.randn_like(actual[1]))
    expected_gradients = torch.autograd.grad(expected, inputs[:6], cotangents)
    actual_gradients = torch.autograd.grad(actual, actual_inputs[:6], cotangents)
    for actual_gradient, expected_gradient in zip(
        actual_gradients, expected_gradients, strict=True
    ):
        torch.testing.assert_close(actual_gradient, expected_gradient, rtol=0, atol=0)


@pytest.mark.parametrize("mode", ["no_state", "initial_only", "final_from_zero"])
def test_public_gdn_warpdrive_fullgraph_output_arities(mode: str) -> None:
    """Strict compilation must support every fixed-arity forward operator route."""
    inputs = make_gdn_test_inputs((65,), key_heads=2, value_heads=2, seed=333)

    @torch.compile(fullgraph=True)
    def compiled(q, k, value, gate, beta, state):
        if mode == "no_state":
            return chunk_gdn(q, k, value, gate, beta, impl="fused")[0]
        if mode == "initial_only":
            return chunk_gdn(q, k, value, gate, beta, state, impl="fused")[0]
        return chunk_gdn(q, k, value, gate, beta, output_final_state=True, impl="fused")

    state = inputs[5]
    if mode == "no_state":
        expected = chunk_gdn(*inputs[:5], impl="fused")[0]
    elif mode == "initial_only":
        expected = chunk_gdn(*inputs[:5], state, impl="fused")[0]
    else:
        expected = chunk_gdn(*inputs[:5], output_final_state=True, impl="fused")
    actual = compiled(*inputs[:5], state)
    if isinstance(actual, tuple):
        for actual_tensor, expected_tensor in zip(actual, expected, strict=True):
            torch.testing.assert_close(actual_tensor, expected_tensor, rtol=0, atol=0)
    else:
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_public_gdn_warpdrive_dense_batch_fullgraph() -> None:
    """Reuse one graph across dense shapes, even when only the partition changes."""
    from torch._dynamo.testing import CompileCounterWithBackend

    counter = CompileCounterWithBackend("inductor")
    compiled = torch.compile(public_chunk_gdn, backend=counter, fullgraph=True, dynamic=True)
    for batch, tokens in ((3, 65), (5, 39), (2, 64)):
        *operands, state, _ = make_gdn_test_inputs(
            tokens, batch=batch, key_heads=1, value_heads=2, seed=335, requires_grad=True
        )
        options = {"output_final_state": True, "kernel_options": _WARPDRIVE_KERNEL_OPTIONS}
        inputs = (*operands, state)
        expected = public_chunk_gdn(*inputs, **options)
        actual = compiled(*inputs, **options)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        cotangents = tuple(torch.randn_like(t) for t in expected)
        actual_grads = torch.autograd.grad(actual, inputs, cotangents)
        expected_grads = torch.autograd.grad(expected, inputs, cotangents)
        torch.testing.assert_close(actual_grads, expected_grads, rtol=0, atol=0)
    assert counter.frame_count == 1


@pytest.mark.parametrize("return_state", [False, True])
def test_public_gdn_warpdrive_dynamic_packed_sequence_count(return_state: bool) -> None:
    """One dynamic strict graph must accept changing packed sequence counts."""
    from torch._dynamo.testing import CompileCounterWithBackend

    inputs = make_gdn_test_inputs((128,), key_heads=2, value_heads=2, seed=336)
    counter = CompileCounterWithBackend("inductor")
    compiled = torch.compile(public_chunk_gdn, backend=counter, fullgraph=True, dynamic=True)
    for lengths in ((64, 64), (31, 0, 33, 64)):
        offsets = cumulative_sequence_offsets(lengths)
        options = {
            "cu_seqlens": offsets,
            "output_final_state": return_state,
            "kernel_options": _WARPDRIVE_KERNEL_OPTIONS,
        }
        expected = public_chunk_gdn(*inputs[:5], **options)
        actual = compiled(*inputs[:5], **options)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        if return_state:
            assert actual[1].shape[0] == len(lengths)
    assert counter.frame_count == 1


def test_public_gdn_warpdrive_dynamic_dense_tokens() -> None:
    """One dynamic fullgraph callable must reuse the dense lowering across BT64 boundaries."""

    @torch.compile(fullgraph=True, dynamic=True)
    def compiled(q, k, value, gate, beta):
        return chunk_gdn(q, k, value, gate, beta, impl="fused")[0]

    for tokens in (63, 65, 129):
        inputs = make_gdn_test_inputs(
            (tokens,), key_heads=2, value_heads=2, dtype=torch.bfloat16, seed=337 + tokens
        )
        expected = chunk_gdn(*inputs[:5], impl="fused")[0]
        actual = compiled(*inputs[:5])
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(
    os.environ.get("ATTN_GYM_RUN_STRESS_TESTS") != "1",
    reason="set ATTN_GYM_RUN_STRESS_TESTS=1 to run repeated-launch stress tests",
)
def test_public_gdn_warpdrive_repeated_stateful_launches_cross_wave_boundary() -> None:
    """Persistent CTAs must preserve barrier phases across their fourth logical item."""
    inputs = make_gdn_test_inputs(
        (128,) * 29,
        key_heads=8,
        value_heads=16,
        requires_grad=False,
        seed=353,
    )
    q, k, value, gate, beta, state, cu_seqlens = inputs
    with torch.no_grad():
        for _ in range(1000):
            chunk_gdn(
                q,
                k,
                value,
                gate,
                beta,
                state,
                cu_seqlens=cu_seqlens,
                output_final_state=True,
                impl="fused",
            )
            torch.cuda.synchronize()


@pytest.mark.skipif(
    os.environ.get("ATTN_GYM_RUN_STRESS_TESTS") != "1",
    reason="set ATTN_GYM_RUN_STRESS_TESTS=1 to run repeated-launch stress tests",
)
def test_public_gdn_warpdrive_repeated_backward_crosses_wave_boundary() -> None:
    """Recompute and backward barriers must survive persistent CTA reuse."""
    inputs = make_gdn_test_inputs(
        (128,) * 29,
        key_heads=8,
        value_heads=16,
        requires_grad=True,
        seed=419,
    )
    q, k, value, gate, beta, state, cu_seqlens = inputs
    d_output = torch.randn_like(value)
    d_state = torch.randn_like(state)
    for _ in range(500):
        output, final_state = chunk_gdn(
            q,
            k,
            value,
            gate,
            beta,
            state,
            cu_seqlens=cu_seqlens,
            output_final_state=True,
            impl="fused",
        )
        assert final_state is not None
        torch.autograd.grad(
            (output, final_state),
            (q, k, value, gate, beta, state),
            (d_output, d_state),
        )
        torch.cuda.synchronize()


def test_public_gdn_warpdrive_cuda_graph_replay() -> None:
    """Compiled packed stateful forward/backward must capture and replay bitwise."""
    inputs = make_gdn_test_inputs(
        (65, 0, 63), key_heads=2, value_heads=2, requires_grad=True, seed=347
    )

    @torch.compile(fullgraph=True)
    def compiled_forward(q, k, value, gate, beta, state, cu_seqlens):
        return chunk_gdn(
            q,
            k,
            value,
            gate,
            beta,
            state,
            cu_seqlens=cu_seqlens,
            output_final_state=True,
            impl="fused",
        )

    def step(q, k, value, gate, beta, state, cu_seqlens, d_output, d_state):
        output, final_state = compiled_forward(q, k, value, gate, beta, state, cu_seqlens)
        assert final_state is not None
        return torch.autograd.grad(
            (output, final_state),
            (q, k, value, gate, beta, state),
            (d_output, d_state),
        )

    d_output = torch.randn_like(inputs[2])
    d_state = torch.randn_like(inputs[5])
    expected = step(*inputs, d_output, d_state)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    torch.autograd.graph.set_override_stale_capture_stream(True)
    try:
        with torch.cuda.graph(graph):
            captured = step(*inputs, d_output, d_state)
    finally:
        torch.autograd.graph.set_override_stale_capture_stream(False)
    graph.replay()
    torch.cuda.synchronize()
    for actual_gradient, expected_gradient in zip(captured, expected, strict=True):
        torch.testing.assert_close(actual_gradient, expected_gradient, rtol=0, atol=0)


@pytest.mark.parametrize("option", ["split_backward", "split_forward"])
def test_gdn_wd_split_schedules_reject_stateful_calls(option: str) -> None:
    q, k, value, gate, beta, state, cu_seqlens = make_gdn_test_inputs((65,), seed=331)
    with pytest.raises(ValueError, match=f"{option} currently requires a no-state call"):
        public_chunk_gdn(
            q,
            k,
            value,
            gate,
            beta,
            state,
            cu_seqlens=cu_seqlens,
            output_final_state=True,
            kernel_options={"backend": "warpdrive", option: True},
        )


def _split_work_items(monkeypatch, gate_pattern: str) -> tuple[tuple, list[int]]:
    """Run exact and split warpdrive GDN fwd+bwd on one long stream; record split work items.

    The exact run keeps the uncut table the split cuts: the piece chain this stream would take
    rounds differently, which elementwise bf16 tolerances on tiny gradients do not absorb."""
    from attn_gym.linear._delta_rule.warpdrive.drivers import gdn as gdn_driver

    for costs in (gdn_driver.CHAIN_COST_FWD, gdn_driver.CHAIN_COST_BWD):
        monkeypatch.setitem(costs, 128, costs[128]._replace(overhead_tokens=1 << 40))

    q, k, value, gate, beta, _state, _ = make_gdn_test_inputs(
        8192, gate_pattern=gate_pattern, seed=337
    )
    inputs = tuple(tensor.requires_grad_() for tensor in (q, k, value, gate, beta))
    d_output = torch.randn_like(value)
    work_counts = []

    def recording_work_count(device):
        work_counts.append(torch.empty(1, dtype=torch.int32, device=device))
        return work_counts[-1]

    def run(options):
        output, _ = public_chunk_gdn(*inputs, kernel_options=options)
        return (output, *torch.autograd.grad(output, inputs, d_output))

    exact = run({"backend": "warpdrive"})
    monkeypatch.setattr(gdn_driver, "_work_count", recording_work_count)
    split = run({"backend": "warpdrive", "split_forward": True, "split_backward": True})
    return (exact, split), [int(count.item()) for count in work_counts]


def test_gdn_wd_split_cuts_a_forgetting_stream_and_matches_exact(monkeypatch) -> None:
    """A fast-decaying gate is cut in both passes and stays within bf16 tolerance of exact."""
    (exact, split), work_counts = _split_work_items(monkeypatch, "softplus")
    heads = exact[0].shape[2]
    assert len(work_counts) == 2 and all(count > heads for count in work_counts)
    for actual, expected in zip(split, exact, strict=True):
        torch.testing.assert_close(actual, expected)


def test_gdn_wd_split_places_no_cuts_when_the_gate_never_forgets(monkeypatch) -> None:
    """A gate that never forgets is not cut, so the split matches the exact uncut table."""
    (exact, split), work_counts = _split_work_items(monkeypatch, "near_zero")
    assert work_counts == [exact[0].shape[2]] * 2
    for actual, expected in zip(split, exact, strict=True):
        torch.testing.assert_close(actual, expected)


def test_gdn_wd_padding_is_bitwise_and_emits_no_empty_work(monkeypatch) -> None:
    """Empty cu_seqlens intervals change neither gradients nor the number of work items."""
    from attn_gym.linear._delta_rule.warpdrive.drivers import gdn as gdn_driver

    q, k, value, gate, beta, _, compact = make_gdn_test_inputs(
        (65, 63), key_heads=1, value_heads=2, dtype=torch.bfloat16, seed=433
    )
    # Leading, interior, and trailing empty intervals. The long interior pad moves the second
    # sequence to id 1061 (scan round 1, warp 1), so kept ids are neither the identity nor in one
    # warp.
    padded = torch.cat(
        [compact[:1], compact[:2], compact[1:2].expand(1058), compact[1:], compact[-1:].expand(5)]
    ).contiguous()
    d_output = torch.randn_like(value)
    work_counts = []

    def recording_work_count(device):
        work_counts.append(torch.empty(1, dtype=torch.int32, device=device))
        return work_counts[-1]

    monkeypatch.setattr(gdn_driver, "_work_count", recording_work_count)
    results = []
    for cu_seqlens in (compact, padded):
        inputs = tuple(t.detach().clone().requires_grad_() for t in (q, k, value, gate, beta))
        output, _ = public_chunk_gdn(
            *inputs, cu_seqlens=cu_seqlens, kernel_options=_WARPDRIVE_KERNEL_OPTIONS
        )
        results.append((output, *torch.autograd.grad(output, inputs, d_output)))
    for actual, expected in zip(results[1], results[0], strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    # Forward items are (sequence, head, d_v tile) triples; the d_v split depends on the interval
    # count, so the compact and padded plans may differ, but neither emits empty-sequence work.
    real_items = 2 * value.shape[2]
    forward_tiles = [
        gdn_driver.ForwardPlan.build(
            q.shape[1], cu_seqlens.numel() - 1, value.shape[2], value.shape[3], q.device
        ).tiles_per_head
        for cu_seqlens in (compact, padded)
    ]
    expected = [
        real_items * forward_tiles[0],
        real_items,
        real_items * forward_tiles[1],
        real_items,
    ]
    assert [int(count.item()) for count in work_counts] == expected


@pytest.mark.parametrize("split", [False, True])
def test_gdn_wd_changing_batch_shape_in_one_process_matches_fused(split: bool) -> None:
    """Launch plans depend on the batch shape: a later call with a new shape must not replay the
    previous plan (a stale split table once left the second sequence unwritten)."""
    options = {"backend": "warpdrive", "split_forward": split, "split_backward": split}
    for lengths in ((65,), (65, 65), (130, 1, 64)):
        q, k, value, gate, beta, _, cu_seqlens = make_gdn_test_inputs(
            lengths, key_heads=1, value_heads=2, seed=714
        )
        inputs = tuple(t.requires_grad_() for t in (q, k, value, gate, beta))
        d_output = torch.randn_like(value)
        results = []
        for kernel_options in (_FUSED_KERNEL_OPTIONS, options):
            output, _ = public_chunk_gdn(
                *inputs, cu_seqlens=cu_seqlens, kernel_options=kernel_options
            )
            results.append((output, *torch.autograd.grad(output, inputs, d_output)))
        for actual, expected in zip(results[1], results[0], strict=True):
            torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("return_state", [False, True])
def test_gdn_wd_token_count_across_scan_buckets_reuses_uncut_compiles(
    monkeypatch, return_state: bool
) -> None:
    """The uncut (``split=False``) hosts never launch the split-table scan, so the scan's
    per-warp row bucket, which grows with the token count, must not key their compiles."""
    from attn_gym.linear._delta_rule.warpdrive.bundles import (
        gdn_warmup_backward,
        gdn_warmup_forward,
    )
    from attn_gym.linear._delta_rule.warpdrive.drivers import gdn as gdn_driver
    from attn_gym.linear._delta_rule.warpdrive.drivers import plan
    from attn_gym.linear._delta_rule.warpdrive.work_tables import (
        chunk_scratch_rows,
        scan_rows_per_warp,
    )

    # A small SM count makes tiny totals cross the scan thresholds (the split scan shrinks its
    # rows per warp until the grid covers the SMs); the scalar-gate scan grid has one head row.
    num_sm, lengths_by_total = 2, ([65, 63], [257, 191], [513, 447])
    monkeypatch.setattr(plan, "_num_sm", lambda device: num_sm)
    buckets = {
        scan_rows_per_warp(
            chunk_scratch_rows(sum(lengths), len(lengths), gdn_driver.B_T), 1, num_sm
        )
        for lengths in lengths_by_total
    }
    assert buckets == {1, 2, 4}, buckets
    compile_fns = (
        gdn_warmup_forward._compile_warmup_forward,
        gdn_warmup_backward._compile_warmup_backward,
    )

    for fn in compile_fns:
        fn.cache_clear()
    before = [fn.cache_info() for fn in compile_fns]
    for lengths in lengths_by_total:
        q, k, value, gate, beta, state, cu_seqlens = make_gdn_test_inputs(
            lengths, key_heads=2, value_heads=2, seed=715
        )
        inputs = tuple(t.requires_grad_() for t in (q, k, value, gate, beta))
        d_output = torch.randn_like(value)
        cotangents = (d_output, state) if return_state else (d_output,)
        results = []
        for kernel_options in (_FUSED_KERNEL_OPTIONS, _WARPDRIVE_KERNEL_OPTIONS):
            output, final = public_chunk_gdn(
                *inputs,
                cu_seqlens=cu_seqlens,
                output_final_state=return_state,
                kernel_options=kernel_options,
            )
            outputs = (output, final) if return_state else (output,)
            results.append((*outputs, *torch.autograd.grad(outputs, inputs, cotangents)))
        for actual, expected in zip(results[1], results[0], strict=True):
            torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)
    after = [fn.cache_info() for fn in compile_fns]
    launches = [
        a.hits + a.misses - (b.hits + b.misses) for a, b in zip(after, before, strict=True)
    ]
    assert launches == [len(lengths_by_total)] * len(compile_fns)
    # One specialization per host serves all three token buckets.
    assert [a.currsize - b.currsize for a, b in zip(after, before, strict=True)] == [1, 1]


@pytest.mark.parametrize(
    ("lengths", "key_heads", "value_heads", "dim", "seeded"),
    [
        pytest.param(24576, 16, 48, 128, True, id="dense-grouped"),
        pytest.param((0, 4095, 0, 4097, 0), 1, 2, 64, True, id="empty-seeded"),
        pytest.param((0, 4095, 0, 4097, 0), 1, 2, 64, False, id="empty-implicit"),
    ],
)
def test_gdn_wd_exact_chain_matches_uncut_with_state(
    monkeypatch, lengths, key_heads, value_heads, dim, seeded
) -> None:
    """A long stream on few tiles runs as an exact piece chain in both directions; it must agree
    with the uncut plan on output, final state, and every gradient, including the state ones."""
    from attn_gym.linear._delta_rule.warpdrive.drivers import gdn as gdn_driver

    q, k, value, gate, beta, state, cu_seqlens = make_gdn_test_inputs(
        lengths, key_heads=key_heads, value_heads=value_heads, key_dim=dim, seed=449
    )
    if cu_seqlens is not None:
        from attn_gym.linear._delta_rule.warpdrive.drivers import plan

        # Test empty slots in the chain even on devices that would choose the uncut schedule.
        monkeypatch.setattr(plan, "_chain_pieces", lambda *args, **kwargs: 2)
    plan_args = (q.shape[1], state.shape[0], value_heads, dim, q.device)
    if not gdn_driver.ForwardPlan.build(*plan_args).chain:
        pytest.skip("this device has too many (sequence, head) tiles per SM to chain")
    assert gdn_driver.BackwardPlan.build(*plan_args).chain
    inputs = (q, k, value, gate, beta, state) if seeded else (q, k, value, gate, beta)
    cotangents = (torch.randn_like(value), torch.randn_like(state))

    options = {"cu_seqlens": cu_seqlens, "output_final_state": True}

    def run(*, invariant: bool = False) -> tuple[torch.Tensor, ...]:
        leaves = tuple(t.detach().clone().requires_grad_() for t in inputs)
        output = public_chunk_gdn(
            *leaves,
            **options,
            kernel_options={**_WARPDRIVE_KERNEL_OPTIONS, "batch_invariant": invariant},
        )
        return (*output, *torch.autograd.grad(output, leaves, cotangents))

    chain = run()
    if cu_seqlens is not None:
        final_state = _poisoned_final_state(
            inputs, {**options, "kernel_options": _WARPDRIVE_KERNEL_OPTIONS}
        )
        empty = cu_seqlens[1:] == cu_seqlens[:-1]
        torch.testing.assert_close(final_state, chain[1], rtol=0, atol=0)
        expected = state[empty] if seeded else torch.zeros_like(state[empty])
        torch.testing.assert_close(final_state[empty], expected, rtol=0, atol=0)
        if seeded:
            torch.testing.assert_close(chain[-1][empty], cotangents[1][empty], rtol=0, atol=0)
    uncut = run(invariant=True)
    for actual, expected in zip(chain, uncut, strict=True):
        assert actual.isfinite().all()
        error = (actual.float() - expected.float()).norm() / expected.float().norm()
        assert error < 1e-2
