"""Tests for the PyTorch short convolution and the runtime dispatch of the public operations.

The numerical tests call the public operations with ``impl="reference"`` and run on any device.
References convolve every sequence independently in FP64 from its explicit history.
"""

import sys
from itertools import pairwise
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensorMode

from attn_gym.linear import short_conv
from attn_gym.linear.short_conv import (
    ShortConvConfig,
    api,
    causal_conv1d,
    causal_conv1d_decode,
    paged_causal_conv1d,
)
from attn_gym.testing.kda import assert_low_precision_accuracy

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA graphs")


def _assert_close(actual, expected, dtype, name, low=None):
    """Bound pointwise and RMS error by the error of ``low`` (default ``expected``) rounded to ``dtype``."""
    actual, expected = actual.cpu(), expected.cpu()
    low = expected if low is None else low.cpu()
    assert_low_precision_accuracy(actual, expected, low.to(dtype), name, source_dtype=dtype)


def _convolve(extended, weight, activation):
    """Convolve one ``[L + W - 1, C]`` sequence that starts with its ``W - 1`` history."""
    output = F.conv1d(extended.t()[None], weight[:, None], groups=extended.shape[1])[0].t()
    return F.silu(output) if activation == "silu" else output


def _reference(x, weight, cu_seqlens, initial_state):
    """Per-sequence outputs and final histories for dense or packed input, in ``x.dtype``."""
    width = weight.shape[1]
    if cu_seqlens is None:
        spans = [(batch, 0, x.shape[1]) for batch in range(x.shape[0])]
    else:
        spans = [(0, start, end) for start, end in pairwise(cu_seqlens.tolist())]
    output = torch.zeros_like(x)
    final_states = []
    for sequence, (batch, start, end) in enumerate(spans):
        if initial_state is None:
            history = x.new_zeros(width - 1, x.shape[2])
        else:
            history = initial_state[sequence]
        extended = torch.cat((history, x[batch, start:end]))
        if end > start:
            output[batch, start:end] = _convolve(extended, weight, "silu")
        final_states.append(extended[extended.shape[0] - (width - 1) :])
    return output, torch.stack(final_states)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("width", [1, 4])
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("with_history", [False, True])
def test_forward_backward_and_final_state_match_reference(with_history, packed, width, dtype):
    """Packed input holds empty and length-1 documents and a NaN suffix past the endpoint.

    Width one has an empty history, which still receives its (empty) gradient.
    """
    torch.manual_seed(0)
    channels = 12
    if packed:
        boundaries = [0, 1, 9, 9, 30, 31, 45]
        cu_seqlens = torch.tensor(boundaries, device=DEVICE, dtype=torch.int32)
        x = torch.randn(1, 50, channels, device=DEVICE, dtype=dtype)
        x[:, boundaries[-1] :] = float("nan")
        sequences, active = len(boundaries) - 1, boundaries[-1]
    else:
        cu_seqlens, sequences, active = None, 3, 2
        x = torch.randn(3, 2, channels, device=DEVICE, dtype=dtype)
    weight = torch.randn(channels, width, device=DEVICE, dtype=dtype)
    history = torch.randn(sequences, width - 1, channels, device=DEVICE, dtype=dtype)
    inputs = (x, weight, history) if with_history else (x, weight)
    for tensor in inputs:
        tensor.requires_grad_()
    output, final_state = causal_conv1d(
        x,
        weight,
        activation="silu",
        cu_seqlens=cu_seqlens,
        initial_state=history if with_history else None,
        return_final_state=True,
        impl="reference",
    )
    assert output.shape == x.shape and output.dtype == dtype and output.is_contiguous()
    references = [tensor.detach().double().requires_grad_() for tensor in inputs]
    expected, expected_final = _reference(*references[:2], cu_seqlens, references[2] if with_history else None)
    # The reference evaluated in FP32 sets the error budget: the FP64 reference rounded to FP32
    # leaves no room for FP32 arithmetic. It runs on the CPU because CUDA convolutions may use TF32.
    lows = [tensor.detach().cpu().float().requires_grad_() for tensor in inputs]
    low, low_final = _reference(*lows[:2], cu_seqlens, lows[2] if with_history else None)
    _assert_close(output[:, :active], expected[:, :active], dtype, "output", low[:, :active])
    torch.testing.assert_close(final_state.double(), expected_final, rtol=0, atol=0)

    # Gradients see only active positions, even from a NaN cotangent past the endpoint.
    grad_output, grad_final = torch.randn_like(output), torch.randn_like(final_state)
    grad_output[:, active:] = float("nan")
    grads = torch.autograd.grad((output, final_state), inputs, (grad_output, grad_final))
    expected_grads = torch.autograd.grad(
        (expected, expected_final), references, (grad_output.double(), grad_final.double())
    )
    low_grads = torch.autograd.grad((low, low_final), lows, (grad_output.cpu().float(), grad_final.cpu().float()))
    for index, (grad, expected_grad, low_grad) in enumerate(zip(grads, expected_grads, low_grads, strict=True)):
        assert grad.shape == expected_grad.shape and grad.dtype == dtype
        if expected_grad.numel() == 0:
            continue
        if index == 0:
            grad, expected_grad, low_grad = grad[:, :active], expected_grad[:, :active], low_grad[:, :active]
        _assert_close(grad, expected_grad, dtype, f"gradient {index}", low_grad)


def test_width_one_preserves_empty_state_gradients():
    """Without the final state, the empty width-one history still receives its shaped zero gradient."""
    x = torch.randn(2, 7, 12, device=DEVICE)
    weight = torch.randn(12, 1, device=DEVICE)
    initial_state = torch.empty(2, 0, 12, device=DEVICE, requires_grad=True)
    output = causal_conv1d(x, weight, activation="silu", initial_state=initial_state, impl="reference")
    (grad,) = torch.autograd.grad(output.sum(), initial_state)
    assert grad.shape == initial_state.shape


def _paged_reference(x, weight, state, state_indices, has_initial_state, cu_seqlens):
    """Gather each live slot's history, convolve in FP64, and scatter final histories."""
    slots = state_indices.tolist()
    resumed = [True] * len(slots) if has_initial_state is None else has_initial_state.tolist()
    width = weight.shape[1]
    initial_state = torch.stack(
        [
            state[slot].double() if slot > 0 and resumed[n] else state.new_zeros(width - 1, state.shape[2]).double()
            for n, slot in enumerate(slots)
        ]
    )
    output, final_state = _reference(x.double(), weight.double(), cu_seqlens, initial_state)
    expected_state = state.clone()
    if cu_seqlens is None:
        spans = [(n, 0, x.shape[1]) for n in range(x.shape[0])]
    else:
        spans = [(0, start, end) for start, end in pairwise(cu_seqlens.tolist())]
    for n, (slot, (batch, start, end)) in enumerate(zip(slots, spans, strict=True)):
        if slot > 0:
            expected_state[slot] = final_state[n].to(state.dtype)
        else:
            output[batch, start:end] = 0
    return output, expected_state


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("packed", [False, True])
def test_paged_prefill_fresh_resumed_empty_and_null_sequences(packed, dtype):
    """Fresh slots ignore NaN history, null routes write nothing, page padding stays intact.

    An empty fresh sequence clears its slot, and an empty resumed one preserves it.
    """
    torch.manual_seed(1)
    channels, width = 12, 4
    if packed:
        boundaries = (0, 5, 6, 6, 21, 23, 23, 40)
        cu_seqlens = torch.tensor(boundaries, device=DEVICE, dtype=torch.int32)
        x = torch.randn(1, 44, channels, device=DEVICE, dtype=dtype)
        x[:, boundaries[-1] :] = float("nan")
        routes = (4, 2, 6, 0, 5, 7, -1)
        resumed = (False, True, False, True, True, True, False)
    else:
        cu_seqlens = None
        x = torch.randn(4, 2, channels, device=DEVICE, dtype=dtype)
        routes, resumed = (4, 0, 5, 2), (False, True, True, True)
    state_indices = torch.tensor(routes, device=DEVICE, dtype=torch.int32)
    has_initial_state = torch.tensor(resumed, device=DEVICE)
    weight = torch.randn(channels, width, device=DEVICE, dtype=dtype)
    elements = (width - 1) * channels
    storage = torch.randn(9, elements + 5, device=DEVICE, dtype=dtype)
    state = storage[:, :elements].view(9, width - 1, channels)
    state[0] = float("nan")
    state[4] = float("nan")
    state[6] = float("nan")
    expected_output, expected_state = _paged_reference(
        x.cpu(),
        weight.cpu(),
        state.cpu(),
        state_indices.cpu(),
        has_initial_state.cpu(),
        None if cu_seqlens is None else cu_seqlens.cpu(),
    )
    expected_storage = storage.cpu().clone()
    expected_storage[:, :elements].view_as(expected_state).copy_(expected_state)
    with torch.no_grad():
        output = paged_causal_conv1d(
            x,
            weight,
            state,
            state_indices,
            activation="silu",
            cu_seqlens=cu_seqlens,
            has_initial_state=has_initial_state,
            impl="reference",
        )
    active = x.shape[1] if cu_seqlens is None else boundaries[-1]
    assert output.shape == x.shape and output.dtype == dtype and output.is_contiguous()
    _assert_close(output[:, :active], expected_output[:, :active], dtype, "output")
    null = expected_output[:, :active] == 0
    assert (output[:, :active].cpu()[null] == 0).all()
    torch.testing.assert_close(storage.cpu(), expected_storage, rtol=0, atol=0, equal_nan=True)


def _decode_reference(x, weight, state, state_indices, has_initial_state, activation):
    slots = list(range(x.shape[0])) if state_indices is None else state_indices.tolist()
    resumed = [True] * x.shape[0] if has_initial_state is None else has_initial_state.tolist()
    output = torch.zeros(x.shape, dtype=torch.float64)
    expected_state = state.clone()
    for n, slot in enumerate(slots):
        if state_indices is not None and slot <= 0:
            continue
        history = state[slot] if resumed[n] else torch.zeros_like(state[slot])
        window = torch.cat((history, x[n : n + 1]))
        output[n] = _convolve(window.double(), weight.double(), activation)[-1]
        expected_state[slot] = window[1:]
    return output, expected_state


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("activation", [None, "silu"])
@pytest.mark.parametrize("width", [2, 4])
def test_decode_null_fresh_and_implicit_rows(width, activation, dtype):
    torch.manual_seed(2)
    channels = 20
    x = torch.randn(6, channels, device=DEVICE, dtype=dtype)
    x[3:5] = float("nan")
    weight = torch.randn(channels, width, device=DEVICE, dtype=dtype)
    state_indices = torch.tensor((4, 2, 5, 0, -1, 1), device=DEVICE, dtype=torch.int32)
    has_initial_state = torch.tensor((False, True, True, False, True, True), device=DEVICE)
    elements = (width - 1) * channels
    storage = torch.randn(7, elements + 3, device=DEVICE, dtype=dtype)
    state = storage[:, :elements].view(7, width - 1, channels)
    state[0] = float("nan")
    state[4] = float("nan")
    for mask in (has_initial_state, None):
        if mask is None:
            state[4] = 3.0
        expected, expected_state = _decode_reference(
            x.cpu(),
            weight.cpu(),
            state.cpu(),
            state_indices.cpu(),
            None if mask is None else mask.cpu(),
            activation,
        )
        expected_storage = storage.cpu().clone()
        expected_storage[:, :elements].view_as(expected_state).copy_(expected_state)
        with torch.no_grad():
            output = causal_conv1d_decode(
                x,
                weight,
                state,
                activation=activation,
                state_indices=state_indices,
                has_initial_state=mask,
                impl="reference",
            )
        assert output.dtype == dtype and output.is_contiguous()
        assert (output[3:5] == 0).all()
        _assert_close(output, expected, dtype, "output")
        torch.testing.assert_close(storage.cpu(), expected_storage, rtol=0, atol=0, equal_nan=True)

    # Without state_indices, row i reads and advances slot i; slot zero is an ordinary slot.
    x, state = x[:3], state[:3].clone()
    state[0] = float("nan")
    expected, expected_state = _decode_reference(
        x.cpu(), weight.cpu(), state.cpu(), None, has_initial_state[:3].cpu(), activation
    )
    output = causal_conv1d_decode(
        x, weight, state, activation=activation, has_initial_state=has_initial_state[:3], impl="reference"
    )
    _assert_close(output, expected, dtype, "implicit-slot output")
    torch.testing.assert_close(state.cpu(), expected_state, rtol=0, atol=0)


@requires_cuda
def test_decode_cuda_graph_replay_is_bitwise_eager():
    """Capture one decode step, then replay changed rows, routes, freshness, and history."""
    torch.manual_seed(4)
    dtype, channels, width, rows = torch.bfloat16, 64, 4, 8
    weight = torch.randn(channels, width, device="cuda", dtype=dtype)
    x = torch.randn(rows, channels, device="cuda", dtype=dtype)
    state = torch.randn(12, width - 1, channels, device="cuda", dtype=dtype)
    state_indices = torch.tensor((3, 1, 0, 7, 9, -1, 4, 11), device="cuda", dtype=torch.int32)
    mask = torch.ones(rows, device="cuda", dtype=torch.bool)

    def step(pool):
        return causal_conv1d_decode(
            x,
            weight,
            pool,
            activation="silu",
            state_indices=state_indices,
            has_initial_state=mask,
            impl="reference",
        )

    with torch.no_grad():
        step(state.clone())
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = step(state)
        for replay in range(3):
            x.copy_(torch.randn_like(x))
            state.copy_(torch.randn_like(state))
            state_indices.copy_(torch.randperm(11, device="cuda")[:rows].to(torch.int32) + 1)
            state_indices[replay] = 0
            mask.copy_(torch.rand(rows, device="cuda") < 0.5)
            eager_state = state.clone()
            eager = step(eager_state)
            graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(output, eager, rtol=0, atol=0)
            torch.testing.assert_close(state, eager_state, rtol=0, atol=0)
            assert (output[replay] == 0).all()


@requires_cuda
def test_paged_prefill_cuda_graph_replays_boundaries_and_routing():
    torch.manual_seed(5)
    dtype, channels, width = torch.bfloat16, 12, 4
    x = torch.randn(1, 16, channels, device="cuda", dtype=dtype)
    weight = torch.randn(channels, width, device="cuda", dtype=dtype)
    state = torch.randn(7, width - 1, channels, device="cuda", dtype=dtype)
    state_indices = torch.tensor((4, 2, 0), device="cuda", dtype=torch.int32)
    has_initial_state = torch.tensor((True, False, True), device="cuda")
    cu_seqlens = torch.tensor((0, 3, 8, 16), device="cuda", dtype=torch.int32)

    def run(pool):
        return paged_causal_conv1d(
            x,
            weight,
            pool,
            state_indices,
            activation="silu",
            cu_seqlens=cu_seqlens,
            has_initial_state=has_initial_state,
            impl="reference",
        )

    with torch.no_grad():
        run(state.clone())
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = run(state)
        x.add_(0.25)
        state.normal_()
        state_indices.copy_(torch.tensor((5, -1, 1), device="cuda", dtype=torch.int32))
        has_initial_state.copy_(torch.tensor((False, True, True), device="cuda"))
        cu_seqlens.copy_(torch.tensor((0, 1, 1, 11), device="cuda", dtype=torch.int32))
        eager_state = state.clone()
        eager = run(eager_state)
        graph.replay()
        torch.cuda.synchronize()
    torch.testing.assert_close(output[:, :11], eager[:, :11], rtol=0, atol=0)
    torch.testing.assert_close(state, eager_state, rtol=0, atol=0)


def test_reference_enforces_the_shared_contract():
    x = torch.randn(1, 4, 12, device=DEVICE, requires_grad=True)
    weight = torch.randn(12, 4, device=DEVICE)
    state = torch.randn(4, 3, 12, device=DEVICE)
    state_indices = torch.tensor((2,), device=DEVICE, dtype=torch.int32)
    with pytest.raises(RuntimeError, match="inference-only"):
        paged_causal_conv1d(x, weight, state, state_indices, impl="reference")
    with pytest.raises(RuntimeError, match="inference-only"):
        causal_conv1d_decode(x[:, 0], weight, state[:1], impl="reference")
    x = x.detach()
    with pytest.raises(ValueError, match="positive B, T, and C"):
        causal_conv1d(x[:, :0], weight, impl="reference")
    with pytest.raises(ValueError, match="FP16, BF16, or FP32"):
        causal_conv1d(x.double(), weight.double(), impl="reference")
    with pytest.raises(ValueError, match="weight must match x dtype and be contiguous on x.device"):
        causal_conv1d(x, weight.to("meta"), impl="reference")
    with pytest.raises(ValueError, match="cu_seqlens must be contiguous int32"):
        causal_conv1d(x, weight, cu_seqlens=torch.tensor((0, 4), device=DEVICE), impl="reference")
    with pytest.raises(ValueError, match="batch size 1"):
        causal_conv1d(x.expand(2, -1, -1), weight, cu_seqlens=torch.tensor((0, 4), device=DEVICE), impl="reference")
    with pytest.raises(ValueError, match="initial_state must have shape"):
        causal_conv1d(x, weight, initial_state=torch.zeros(1, 4, 12, device=DEVICE), impl="reference")
    with pytest.raises(ValueError, match="W >= 2"):
        paged_causal_conv1d(x, weight[:, :1].contiguous(), state[:, :0], state_indices, impl="reference")
    with pytest.raises(ValueError, match="state must have shape"):
        causal_conv1d_decode(x[:, 0], weight, state, impl="reference")
    with pytest.raises(ValueError, match="has_initial_state must be contiguous bool"):
        paged_causal_conv1d(
            x,
            weight,
            state,
            state_indices,
            has_initial_state=torch.ones(2, device=DEVICE, dtype=torch.bool),
            impl="reference",
        )
    with pytest.raises(ValueError, match="unknown activation"):
        causal_conv1d(x, weight, activation="tanh", impl="reference")
    with pytest.raises(ValueError, match="unsupported causal_conv1d kernel options: autotune"):
        causal_conv1d(x, weight, kernel_options={"autotune": True}, impl="reference")
    with pytest.raises(TypeError, match="must be a ShortConvConfig"):
        causal_conv1d_decode(x[:, 0], weight, state[:1], kernel_options={"forward_config": 128}, impl="reference")
    with pytest.raises(ValueError, match="threads must be a warp multiple"):
        causal_conv1d(x, weight, kernel_options={"forward_config": ShortConvConfig(48, 4, 16)}, impl="reference")
    with pytest.raises(ValueError, match="persistent TMA input gradients require packed cu_seqlens"):
        causal_conv1d(x, weight, kernel_options={"persistent_tma_input_gradient": True}, impl="reference")
    with pytest.raises(ValueError, match="C must be divisible"):
        causal_conv1d_decode(
            x[:, 0], weight, state[:1], kernel_options={"forward_config": ShortConvConfig(128, 5, 1)}, impl="reference"
        )
    with pytest.raises(ValueError, match="unsupported paged_causal_conv1d kernel options: forward_config"):
        paged_causal_conv1d(x, weight, state, state_indices, kernel_options={"forward_config": None}, impl="reference")
    with pytest.raises(ValueError, match="unknown impl"):
        causal_conv1d(x, weight, impl="triton")


def test_reference_validates_and_ignores_cutedsl_kernel_options():
    x = torch.randn(1, 6, 12, device=DEVICE)
    weight = torch.randn(12, 4, device=DEVICE)
    cu_seqlens = torch.tensor((0, 2, 6), device=DEVICE, dtype=torch.int32)
    options = {
        "batch_invariant": True,
        "forward_config": ShortConvConfig(128, 4, 16),
        "persistent_tma_input_gradient": True,
    }
    assert torch.equal(
        causal_conv1d(x, weight, cu_seqlens=cu_seqlens, kernel_options=options, impl="reference"),
        causal_conv1d(x, weight, cu_seqlens=cu_seqlens, impl="reference"),
    )


def test_reference_validates_batch_invariance_for_all_operations():
    x = torch.randn(1, 3, 12, device=DEVICE)
    weight = torch.randn(12, 4, device=DEVICE)
    pool = torch.randn(2, 3, 12, device=DEVICE)
    slots = torch.tensor([1], dtype=torch.int32, device=DEVICE)
    for op, args in (
        (causal_conv1d, (x, weight)),
        (paged_causal_conv1d, (x, weight, pool, slots)),
        (causal_conv1d_decode, (x[:, 0], weight, pool[:1])),
    ):
        with pytest.raises(TypeError, match="batch_invariant.*must be a bool"):
            op(*args, impl="reference", kernel_options={"batch_invariant": 1})
        saved = pool.clone()
        expected = op(*args, impl="reference")
        expected_pool = pool.clone()
        pool.copy_(saved)
        actual = op(*args, impl="reference", kernel_options={"batch_invariant": True})
        assert torch.equal(actual, expected)
        assert torch.equal(pool, expected_pool)


def test_compiled_operations_match_eager():
    """Training, paged prefill and decode compile with ``fullgraph=True``; FP32 keeps the
    compiler's rounding within the default tolerances."""
    torch.manual_seed(6)
    channels, width = 16, 4
    cu_seqlens = torch.tensor((0, 3, 3, 11), device=DEVICE, dtype=torch.int32)
    x = torch.randn(1, 12, channels, device=DEVICE, requires_grad=True)
    weight = torch.randn(channels, width, device=DEVICE, requires_grad=True)
    history = torch.randn(3, width - 1, channels, device=DEVICE, requires_grad=True)
    pool = torch.randn(5, width - 1, channels, device=DEVICE)
    state_indices = torch.tensor((4, 0, 2), device=DEVICE, dtype=torch.int32)
    has_initial_state = torch.tensor((True, True, False), device=DEVICE)

    def train(x, weight, history):
        dense = causal_conv1d(x, weight, activation="silu", impl="reference")
        packed, final_state = causal_conv1d(
            x, weight, cu_seqlens=cu_seqlens, initial_state=history, return_final_state=True, impl="reference"
        )
        return dense.sum() + packed[:, :11].square().sum() + final_state.sum()

    def serve(x, weight, pool):
        prefill = paged_causal_conv1d(
            x,
            weight,
            pool,
            state_indices,
            activation="silu",
            cu_seqlens=cu_seqlens,
            has_initial_state=has_initial_state,
            impl="reference",
        )
        decode = causal_conv1d_decode(x[0, 8:11], weight, pool, state_indices=state_indices, impl="reference")
        return prefill, decode

    results = []
    for compiled in (False, True):
        run_train, run_serve = (torch.compile(f, fullgraph=True) if compiled else f for f in (train, serve))
        loss = run_train(x, weight, history)
        served_pool = pool.clone()
        with torch.no_grad():
            served = run_serve(x, weight, served_pool)
        results.append((loss, *torch.autograd.grad(loss, (x, weight, history)), *served, served_pool))
    torch.testing.assert_close(results[1], results[0])


def _fake_cuda_operations(kernel_options=None):
    """Run each operation on CUDA metadata; tensors are built at their final shapes because a
    CPU-only PyTorch cannot take views of fake CUDA tensors."""

    def empty(*shape, dtype=torch.bfloat16):
        return torch.empty(*shape, device="cuda", dtype=dtype)

    x, weight, pool = empty(1, 8, 12), empty(12, 4), empty(3, 3, 12)
    token, state, slots = empty(1, 12), empty(1, 3, 12), empty(1, dtype=torch.int32)
    return [
        lambda impl: causal_conv1d(x, weight, impl=impl, kernel_options=kernel_options),
        lambda impl: paged_causal_conv1d(x, weight, pool, slots, impl=impl, kernel_options=kernel_options),
        lambda impl: causal_conv1d_decode(token, weight, state, impl=impl, kernel_options=kernel_options),
    ]


@pytest.mark.parametrize(
    ("impl", "hip", "backend"),
    [("fused", None, "cutedsl"), ("fused", "7.0", "pytorch"), ("reference", None, "pytorch")],
    ids=["nvidia", "rocm", "reference"],
)
def test_fused_runs_cutedsl_on_nvidia_and_pytorch_on_rocm(monkeypatch, impl, hip, backend):
    calls = []

    def probe(name):
        def run(x, *args, **kwargs):
            calls.append(name)
            return x

        return run

    names = ("causal_conv1d", "paged_causal_conv1d", "causal_conv1d_decode")
    cutedsl = SimpleNamespace(**{f"{name}_cuda": probe("cutedsl") for name in names})
    monkeypatch.setattr(short_conv, "cute", cutedsl, raising=False)
    for name in names:
        monkeypatch.setattr(api.reference, name, probe("pytorch"))
    monkeypatch.setattr(torch.version, "hip", hip)
    with FakeTensorMode():
        for run in _fake_cuda_operations():
            run(impl)
    assert calls == [backend] * 3


def test_fused_rocm_rejects_batch_invariance(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", "7.0")
    with FakeTensorMode():
        for run in _fake_cuda_operations({"batch_invariant": True}):
            with pytest.raises(ValueError, match="ROCm does not support batch_invariant"):
                run("fused")


def test_fused_on_nvidia_without_cutedsl_raises_instead_of_falling_back(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setitem(sys.modules, "attn_gym.linear.short_conv.cute", None)
    monkeypatch.delattr(short_conv, "cute", raising=False)
    with FakeTensorMode():
        for run in _fake_cuda_operations():
            with pytest.raises(ImportError, match=r"attn-gym\[linear\]"):
                run("fused")


def test_fused_rejects_devices_without_a_fused_backend():
    x, weight, state = torch.randn(1, 8, 12), torch.randn(12, 4), torch.randn(3, 3, 12)
    slots = torch.ones(1, dtype=torch.int32)
    with pytest.raises(ValueError, match="impl='reference'"):
        causal_conv1d(x, weight)
    with pytest.raises(ValueError, match="impl='reference'"):
        paged_causal_conv1d(x, weight, state, slots)
    with pytest.raises(ValueError, match="impl='reference'"):
        causal_conv1d_decode(x[:, 0], weight, state[:1])
