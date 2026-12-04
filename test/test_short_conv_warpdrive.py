"""Checked builds of the warpdrive short-convolution kernels.

A ``checked=True`` build compares every tensor index with its extent and aborts the launch on
an out-of-range access. Its math is the production kernel's, so each case must reproduce the
production outputs bit for bit; the rest of the suite compares those with the oracles.
"""

import functools

import pytest
import torch

pytest.importorskip("cutlass")

import attn_gym.linear.short_conv.cute as cute_backend
from attn_gym.linear.short_conv import backward, forward
from attn_gym.linear.short_conv.cute import (
    ShortConvConfig,
    causal_conv1d,
    causal_conv1d_decode,
    paged_causal_conv1d,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 0),
    reason="the CuTeDSL short convolution requires CUDA capability 8.0 or newer",
)

_COMPILE_FUNCTIONS = {
    forward: (
        "_compile_forward",
        "_compile_paged_forward",
        "_compile_decode",
        "_compile_paged_state_update",
    ),
    backward: (
        "_compile_input_gradient",
        "_compile_weight_gradient",
        "_compile_initial_state_gradient",
    ),
}


def _use_checked_builds(monkeypatch) -> list:
    """Compile every kernel of ``_COMPILE_FUNCTIONS`` as a checked build, outside the compile
    caches, and return the list the built kernels are appended to."""
    built = []
    for module, names in _COMPILE_FUNCTIONS.items():
        compile_tvm_ffi = module.compile_tvm_ffi

        def compile_checked(op, *args, _compile=compile_tvm_ffi, **kwargs):
            op = op.with_settings(checked=True)
            built.append(op)
            return _compile(op, *args, **kwargs)

        monkeypatch.setattr(module, "compile_tvm_ffi", compile_checked)
        for name in names:
            fn = getattr(cute_backend, name)
            monkeypatch.setattr(cute_backend, name, functools.cache(fn.__wrapped__))
    return built


def _offsets(lengths):
    return torch.tensor(
        [0, *torch.tensor(lengths).cumsum(0).tolist()], device="cuda", dtype=torch.int32
    )


def _run_forward_cases():
    """Dense ragged and full tiles with history, and packed sequences that are empty, shorter
    than the width, span tiles, or end before the physical capacity."""
    torch.manual_seed(0)
    results = []
    with torch.no_grad():
        for dtype in (torch.bfloat16, torch.float32):
            x = torch.randn(2, 37, 256, device="cuda", dtype=dtype)
            weight = torch.randn(256, 4, device="cuda", dtype=dtype)
            state = torch.randn(2, 3, 256, device="cuda", dtype=dtype)
            results.append(causal_conv1d(x, weight, activation="silu", initial_state=state))
            results.append(causal_conv1d(x[:, :32], weight))
            packed = torch.randn(1, 128, 512, device="cuda", dtype=dtype)
            offsets = _offsets([5, 0, 2, 60])
            out = causal_conv1d(
                packed,
                torch.randn(512, 4, device="cuda", dtype=dtype),
                activation="silu",
                cu_seqlens=offsets,
                initial_state=torch.randn(4, 3, 512, device="cuda", dtype=dtype),
            )
            results.append(out[:, : int(offsets[-1])])
    return results


def _run_backward_cases(kernel_options):
    """Gradients of dense ragged batches and of packed sequences that are empty, shorter than
    the width or span several time tiles, with and without history."""
    torch.manual_seed(2)
    results = []
    for dtype in (torch.bfloat16, torch.float32):
        for lengths, state in (([5, 0, 2, 60, 33], True), (None, False), (None, True)):
            if lengths is None:
                x = torch.randn(2, 37, 512, device="cuda", dtype=dtype)
                offsets, sequences, active = None, 2, None
            else:
                x = torch.randn(1, 128, 512, device="cuda", dtype=dtype)
                offsets = _offsets(lengths)
                sequences, active = len(lengths), int(offsets[-1])
            weight = torch.randn(512, 4, device="cuda", dtype=dtype)
            inputs = [x.requires_grad_(), weight.requires_grad_()]
            history = None
            if state:
                history = torch.randn(sequences, 3, 512, device="cuda", dtype=dtype)
                inputs.append(history.requires_grad_())
            out = causal_conv1d(
                x,
                weight,
                activation="silu",
                cu_seqlens=offsets,
                initial_state=history,
                kernel_options=kernel_options,
            )
            grads = torch.autograd.grad(out, inputs, torch.randn_like(out))
            results += [grads[0][:, :active], *grads[1:]]
    return results


_PORTABLE = ShortConvConfig(64, 2, 8)


def _run_portable_backward_cases():
    return _run_backward_cases({"input_grad_config": _PORTABLE, "weight_grad_config": _PORTABLE})


def _run_inference_cases():
    torch.manual_seed(1)
    results = []
    channels, width = 512, 4
    with torch.no_grad():
        for dtype in (torch.bfloat16, torch.float32):
            weight = torch.randn(channels, width, device="cuda", dtype=dtype)
            state = torch.randn(12, width - 1, channels, device="cuda", dtype=dtype)
            slots = torch.tensor([3, -1, 7, 1, 0, 9], device="cuda", dtype=torch.int32)
            mask = torch.tensor([True, True, False, True, False, False], device="cuda")
            x = torch.randn(6, channels, device="cuda", dtype=dtype)
            results.append(
                causal_conv1d_decode(
                    x, weight, state, activation="silu", state_indices=slots,
                    has_initial_state=mask,
                )
            )  # fmt: skip
            results.append(causal_conv1d_decode(x, weight, state[:6].clone()))
            offsets = _offsets([5, 0, 1, 40, 2, 9])
            prefill = torch.randn(1, 64, channels, device="cuda", dtype=dtype)
            out = paged_causal_conv1d(
                prefill, weight, state, slots, activation="silu", cu_seqlens=offsets,
                has_initial_state=mask,
            )  # fmt: skip
            results += [out[:, : int(offsets[-1])], state.clone()]
            dense = torch.randn(6, 3, channels, device="cuda", dtype=dtype)
            results += [paged_causal_conv1d(dense, weight, state, slots), state.clone()]
    return results


@pytest.mark.parametrize(
    "cases", [_run_forward_cases, _run_inference_cases, _run_portable_backward_cases]
)
def test_short_conv_checked_builds_match_production(monkeypatch, cases):
    """Checked builds run every case in bounds and reproduce the production bits."""
    expected = cases()
    built = _use_checked_builds(monkeypatch)
    actual = cases()
    torch.cuda.synchronize()
    assert built, "no checked kernel was compiled"
    for production, checked in zip(expected, actual, strict=True):
        assert torch.equal(production, checked)
    for op in built:
        checks = op.checks()
        assert not checks.channels and not checks.aliases and not checks.fences, op.describe()
