"""Checked builds of the warpdrive short-convolution kernels.

A ``checked=True`` build compares every tensor index with its extent and aborts the launch on
an out-of-range access. Its math is the production kernel's, so each case must reproduce the
production outputs bit for bit; the rest of the suite compares those with the oracles.
"""

import pytest
import torch

pytest.importorskip("cutlass")

import attn_gym.linear.short_conv.cute as cute_backend
from attn_gym.linear.short_conv import (
    ShortConvConfig,
    backward,
    causal_conv1d,
    causal_conv1d_decode,
    forward,
    paged_causal_conv1d,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 0),
    reason="the CuTeDSL short convolution requires CUDA capability 8.0 or newer",
)
TMA = torch.cuda.is_available() and torch.cuda.get_device_capability() >= (9, 0)
requires_tma = pytest.mark.skipif(not TMA, reason="the TMA gradients need SM90 or newer")

_COMPILE_FUNCTIONS = (
    "_compile_forward",
    "_compile_paged_forward",
    "_compile_decode",
    "_compile_input_gradient",
    "_compile_weight_gradient",
    "_compile_initial_state_gradient",
)


def _use_checked_builds(monkeypatch) -> dict:
    """Launch the checked build of every kernel through its own compile function, and return
    the ``{production kernel: checked kernel}`` map it fills."""
    checked = {}
    for name in _COMPILE_FUNCTIONS:
        compile_fn = getattr(cute_backend, name)

        def compile_checked(op, _compile_fn=compile_fn):
            if op not in checked:
                checked[op] = op.with_settings(checked=True)
            return _compile_fn(checked[op])

        monkeypatch.setattr(cute_backend, name, compile_checked)
    return checked


def _offsets(lengths):
    return torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], device="cuda", dtype=torch.int32)


_DTYPES = (torch.bfloat16, torch.float32)


def _run_forward_cases(dtypes=_DTYPES):
    """Dense partial and full final tiles with history, and packed sequences that are empty,
    shorter than the width, span tiles, or end before the physical capacity."""
    torch.manual_seed(0)
    results = []
    with torch.no_grad():
        for dtype in dtypes:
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


_BACKWARD_CASES = ((([5, 0, 2, 60, 33], 128), True), (None, False), (None, True))


def _run_backward_cases(kernel_options, cases=_BACKWARD_CASES, dtypes=_DTYPES):
    """Gradients of dense batches whose final time tile is partial and of packed sequences
    that are empty, shorter than the width or span several time tiles, with and without
    history."""
    torch.manual_seed(2)
    results = []
    for dtype in dtypes:
        for packed, state in cases:
            if packed is None:
                x = torch.randn(2, 37, 512, device="cuda", dtype=dtype)
                offsets, sequences, active = None, 2, None
            else:
                lengths, capacity = packed
                x = torch.randn(1, capacity, 512, device="cuda", dtype=dtype)
                offsets = _offsets(lengths)
                sequences, active = len(lengths), sum(lengths)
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


def _run_portable_backward_cases(dtypes=_DTYPES):
    return _run_backward_cases(
        {"backend": "warpdrive", "input_grad_config": _PORTABLE, "weight_grad_config": _PORTABLE}, dtypes=dtypes
    )


def _run_staged_backward_cases(dtypes=_DTYPES):
    """The default schedules, which stage tiles through TMA on SM90 and newer."""
    return _run_backward_cases(None, dtypes=dtypes)


def _run_persistent_backward_cases():
    """Persistent TMA input gradients on two workers of 16-token tiles: 65 active tokens of 96
    give them 3 and 2 tiles, one active token leaves the second idle. The full packed sequence
    also takes the boundary-free fast path of the nonpersistent kernel."""
    cases = (
        (([7, 0, 40, 1, 17], 96), True),
        (([1], 96), False),
        (([24], 24), False),
    )
    persistent = _run_backward_cases(
        {"backend": "warpdrive", "persistent_tma_input_gradient": True}, cases, dtypes=(torch.bfloat16,)
    )
    return persistent + _run_backward_cases(None, cases[2:], dtypes=(torch.bfloat16,))


def _run_inference_cases(dtypes=_DTYPES):
    torch.manual_seed(1)
    results = []
    channels, width = 512, 4
    with torch.no_grad():
        for dtype in dtypes:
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
            # Past the small-prefill capacity, the 16-bit default takes 8-token tiles: sequences
            # shorter than W - 1, early outputs spilling into the next tile, a 4K-token sequence,
            # and empty sequences at an aligned and a ragged active endpoint.
            many_slots = torch.tensor([3, -1, 7, 1, 0, 9, 2, 5, 11], device="cuda", dtype=torch.int32)
            many_mask = torch.arange(9, device="cuda") % 3 != 1
            large = torch.randn(1, 4113, channels, device="cuda", dtype=dtype)
            for tail in (3, 5):
                offsets = _offsets([0, 2, 1, 7, 9, 4066, tail, 0, 0])
                out = paged_causal_conv1d(
                    large, weight, state, many_slots, activation="silu", cu_seqlens=offsets,
                    has_initial_state=many_mask,
                )  # fmt: skip
                results += [out[:, : int(offsets[-1])], state.clone()]
    return results


_FORWARD_TYPES = {forward.CausalConv1dSiluForward}
_INFERENCE_TYPES = {
    forward.CausalConv1dSiluDecode,
    forward.CausalConv1dPagedForward,
}
_PORTABLE_BACKWARD_TYPES = {
    forward.CausalConv1dSiluForward,
    backward.CausalConv1dSiluInputGradient,
    backward.CausalConv1dSiluWeightGradientPartials,
    backward.CausalConv1dSiluInitialStateGradient,
}
_TMA_BACKWARD_TYPES = {
    forward.CausalConv1dSiluForward,
    backward.CausalConv1dSiluInputGradientTma,
    backward.CausalConv1dSiluWeightGradientPartialsTma,
    backward.CausalConv1dSiluInitialStateGradient,
}
_STAGED_BACKWARD_TYPES = _TMA_BACKWARD_TYPES if TMA else _PORTABLE_BACKWARD_TYPES
_COMMON_CASES = [
    (_run_forward_cases, _FORWARD_TYPES),
    (_run_inference_cases, _INFERENCE_TYPES),
    (_run_portable_backward_cases, _PORTABLE_BACKWARD_TYPES),
]
# Dense FP32 has no staged input-gradient schedule, so it keeps the portable dX.
_CASES = [
    *_COMMON_CASES,
    (_run_staged_backward_cases, _STAGED_BACKWARD_TYPES | {backward.CausalConv1dSiluInputGradient}),
]
_BF16_CASES = [*_COMMON_CASES, (_run_staged_backward_cases, _STAGED_BACKWARD_TYPES)]


@pytest.mark.parametrize(("cases", "types"), _CASES)
def test_short_conv_checked_builds_match_production(monkeypatch, cases, types):
    """Checked builds of exactly the kernel classes ``types`` run every case in bounds and
    reproduce the production bits."""
    _check_builds(monkeypatch, cases, types)


@pytest.mark.parametrize(("cases", "types"), _BF16_CASES)
def test_short_conv_checked_folded_grid_builds_match_production(monkeypatch, cases, types):
    """The folded grid a dense batch past 65535 rows launches, forced on the BF16 cases: the work
    stream recovers the batch the same way for every dtype."""
    monkeypatch.setattr(cute_backend, "_time_grid", lambda *args: "2d")
    built = _check_builds(monkeypatch, lambda: cases(dtypes=(torch.bfloat16,)), types)
    assert all(op.work.schedule.grid == "2d" for op in built if op.time_tiled), built


@requires_tma
def test_short_conv_checked_persistent_input_gradient_matches_production(monkeypatch):
    """Checked persistent TMA input gradients, with a worker that runs more tiles than the
    other and one that stays idle, reproduce the production bits."""
    monkeypatch.setattr(cute_backend, "_persistent_tma_dx_workers", lambda *args: 2)
    built = _check_builds(monkeypatch, _run_persistent_backward_cases, _TMA_BACKWARD_TYPES)
    assert any(type(op) is backward.CausalConv1dSiluInputGradientTma and op.time_workers == 2 for op in built), built


def _check_builds(monkeypatch, cases, types) -> list:
    """Run ``cases`` on production and then checked builds; return the checked kernels."""
    expected = cases()
    checked = _use_checked_builds(monkeypatch)
    actual = cases()
    torch.cuda.synchronize()
    built = list(checked.values())
    assert {type(op) for op in built} == types, built
    assert all(op.checked for op in built)
    for production, checked_output in zip(expected, actual, strict=True):
        assert torch.equal(production, checked_output)
    for op in built:
        # No channels: the TMA kernels drive raw barriers (ShortConvTmaKernel).
        checks = op.checks()
        assert not checks.channels and not checks.aliases and not checks.fences, op.describe()
    return built
