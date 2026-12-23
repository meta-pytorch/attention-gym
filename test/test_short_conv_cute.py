"""Correctness and integration tests for the CuTeDSL short convolution."""

import functools
import itertools
import math
import sys
from dataclasses import astuple, replace
from itertools import pairwise
from types import FunctionType

import pytest
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch._subclasses.fake_tensor import FakeTensorMode

pytest.importorskip("cutlass")

from cutlass import Int32, cute

import attn_gym.linear.short_conv.cute as cute_backend
from attn_gym.linear import SpecDecodeCheckpoints
from attn_gym.linear.short_conv import (
    activations,
    backward,
    causal_conv1d,
    causal_conv1d_decode,
    forward,
    paged_causal_conv1d,
)
from attn_gym.linear.short_conv.cute import (
    ShortConvConfig,
    ShortConvDecodeKernelOptions,
    ShortConvKernelOptions,
    ShortConvTunedConfig,
    _candidate_configs,
    tune_causal_conv1d,
)
from attn_gym.linear.short_conv.forward import EMPTY_SEQUENCES_PER_ITEM, CausalConv1dPagedForward
from attn_gym.linear.short_conv.ops import (
    short_conv_backward_op as _backward_op,
)
from attn_gym.linear.short_conv.ops import (
    short_conv_backward_with_state_grad_op as _backward_with_state_grad_op,
)
from attn_gym.linear.short_conv.ops import (
    short_conv_decode_op as _decode_op,
)
from attn_gym.linear.short_conv.ops import (
    short_conv_forward_op as _forward_op,
)
from attn_gym.linear.short_conv.ops import (
    short_conv_paged_forward_op as _paged_forward_op,
)
from attn_gym.linear.short_conv.ops import (
    short_conv_spec_decode_op as _spec_decode_op,
)
from attn_gym.testing import assert_bitwise
from attn_gym.testing.compile_cache import assert_runtime_keys_consistent, forbid_canonical_keys
from attn_gym.testing.kda import assert_relative_rms_within, relative_rms_error


def test_kda_backward_compatibility_exports():
    """The moved names stay importable from attn_gym.linear.kda and stay identical."""
    from attn_gym.linear import kda, short_conv

    for name in ("causal_conv1d", "causal_conv1d_decode", "register_activation"):
        assert getattr(kda, name) is getattr(short_conv, name)
        # Wildcard imports resolved these names before the move and must keep doing so.
        assert name in kda.__all__


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 0),
    reason="the CuTeDSL short convolution requires CUDA capability 8.0 or newer",
)


def _inputs(
    tokens: int = 17,
    channels: int = 12,
    width: int = 4,
    batch: int = 1,
    dtype: torch.dtype = torch.bfloat16,
):
    x = torch.randn(batch, tokens, channels, device="cuda", dtype=dtype)
    weight = torch.randn(channels, width, device="cuda", dtype=dtype)
    return x.requires_grad_(), weight.requires_grad_()


def _depthwise_conv(channels_first: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return F.conv1d(channels_first, weight[:, None], groups=weight.shape[0]).transpose(1, 2)


def _plain_conv_reference(
    x: torch.Tensor, weight: torch.Tensor, initial_state: torch.Tensor | None = None
) -> torch.Tensor:
    if initial_state is None:
        padded = F.pad(x.transpose(1, 2), (weight.shape[1] - 1, 0))
    else:
        padded = torch.cat((initial_state, x), dim=1).transpose(1, 2)
    return _depthwise_conv(padded, weight)


def _reference(x: torch.Tensor, weight: torch.Tensor, initial_state: torch.Tensor | None = None) -> torch.Tensor:
    return F.silu(_plain_conv_reference(x, weight, initial_state))


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("channels", [12, 512])
def test_short_conv_forced_int64_matches_default(monkeypatch, packed, channels):
    """Widen forward and every training gradient without changing bits."""

    def run():
        torch.manual_seed(43)
        x, weight = _inputs(tokens=64, channels=channels, batch=1 if packed else 2)
        offsets = torch.tensor([0, 0, 7, 64], device="cuda", dtype=torch.int32) if packed else None
        initial_state = torch.randn(
            3 if packed else 2,
            weight.shape[1] - 1,
            x.shape[2],
            device="cuda",
            dtype=x.dtype,
            requires_grad=True,
        )
        output = causal_conv1d(
            x,
            weight,
            activation="silu",
            initial_state=initial_state,
            cu_seqlens=offsets,
        )
        gradients = torch.autograd.grad(output.square().sum(), (x, weight, initial_state))
        return output, *gradients

    baseline = run()
    monkeypatch.setattr(cute_backend, "requires_int64_abi", lambda *tensors: True)
    widened = []
    for compile_fn in (
        cute_backend._compile_forward,
        cute_backend._compile_input_gradient,
        cute_backend._compile_weight_gradient,
    ):

        def record(op, _compile_fn=compile_fn):
            widened.append(op.use_int64_offsets)
            return _compile_fn(op)

        monkeypatch.setattr(cute_backend, compile_fn.__name__, record)
    forced = run()
    assert len(widened) == 3 and all(widened), widened
    for expected, actual in zip(baseline, forced, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def _packed_reference(
    x: torch.Tensor,
    weight: torch.Tensor,
    cu_seqlens: torch.Tensor,
) -> torch.Tensor:
    """Concatenate independent convolutions for every nonempty packed sequence."""
    offsets = cu_seqlens.cpu().tolist()
    return torch.cat(
        [_reference(x[:, start:end], weight) for start, end in pairwise(offsets) if start != end],
        dim=1,
    )


def _packed_state_reference(
    x: torch.Tensor,
    weight: torch.Tensor,
    cu_seqlens: torch.Tensor,
    initial_state: torch.Tensor,
    *,
    activation: str | None = "silu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply stateful convolution independently to each packed sequence."""
    width = weight.shape[1]
    outputs = []
    final_states = []
    for sequence, (start, end) in enumerate(pairwise(cu_seqlens.cpu().tolist())):
        extended = torch.cat((initial_state[sequence : sequence + 1], x[:, start:end]), dim=1)
        if start != end:
            output = _depthwise_conv(extended.transpose(1, 2), weight)
            outputs.append(F.silu(output) if activation == "silu" else output)
        final_states.append(extended[:, -(width - 1) :] if width > 1 else extended[:, :0])
    output = torch.cat(outputs, dim=1) if outputs else x[:, :0]
    return output, torch.cat(final_states, dim=0)


def _misaligned_inputs(tokens: int = 17, channels: int = 12, width: int = 4):
    """Build contiguous views whose storage starts off a 16-byte boundary."""
    x_storage = torch.randn(tokens * channels + 1, device="cuda", dtype=torch.bfloat16)
    weight_storage = torch.randn(channels * width + 1, device="cuda", dtype=torch.bfloat16)
    x = x_storage[1:].view(1, tokens, channels).requires_grad_()
    weight = weight_storage[1:].view(channels, width).requires_grad_()
    assert x.is_contiguous() and x.data_ptr() % 16 != 0
    assert weight.is_contiguous() and weight.data_ptr() % 16 != 0
    return x, weight


def _strided_input(
    layout: str,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    *,
    requires_grad: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build a channel-contiguous view of ``shape`` and the leaf tensor owning its storage.

    ``row_pitch`` pads each row to the next 16-byte multiple, like a column slice of a fused
    projection, and keeps every fast signature. ``odd_row_pitch`` pads rows by one element and
    ``misaligned`` starts compact storage one element in, so neither meets a vector alignment.
    ``batch_gap`` pads between batches, ``permuted`` stores tokens outermost, and
    ``expanded_batch``/``expanded_tokens`` repeat read-only rows with stride zero.
    """
    *outer, channels = shape
    randn = functools.partial(torch.randn, device="cuda", dtype=dtype)
    match layout:
        case "row_pitch":
            padding = 16 // (torch.finfo(dtype).bits // 8)
            base, view = randn(*outer, channels + padding), lambda t: t[..., :channels]
        case "odd_row_pitch":
            base, view = randn(*outer, channels + 1), lambda t: t[..., :channels]
        case "misaligned":
            base, view = randn(math.prod(shape) + 1), lambda t: t[1:].view(shape)
        case "batch_gap":
            batch, tokens = outer
            base, view = randn(batch, tokens + 1, channels), lambda t: t[:, :tokens]
        case "permuted":
            batch, tokens = outer
            base, view = randn(tokens, batch, channels), lambda t: t.transpose(0, 1)
        case "expanded_batch":
            base, view = randn(1, *shape[1:]), lambda t: t.expand(shape)
        case "expanded_tokens":
            base, view = randn(*outer[:-1], 1, channels), lambda t: t.expand(shape)
        case _:
            raise AssertionError(f"unknown layout {layout!r}")
    x = view(base.requires_grad_(requires_grad))
    assert x.shape == shape and x.stride(-1) == 1
    assert not x.is_contiguous() or x.data_ptr() % 16 != 0
    return base, x


def _record_input_launches(monkeypatch, *compile_fns):
    """Record, by compile function name, each launch's alignment key and input storage."""
    launches = {compile_fn.__name__: [] for compile_fn in compile_fns}
    for compile_fn in compile_fns:

        @functools.wraps(compile_fn)
        def compile_and_record(op, _compile_fn=compile_fn):
            compiled = _compile_fn(op)

            def launch(x, *launch_args):
                launches[_compile_fn.__name__].append((op.input_alignment, x.data_ptr(), x.stride()))
                return compiled(x, *launch_args)

            return launch

        monkeypatch.setattr(cute_backend, compile_fn.__name__, compile_and_record)
    return launches


def _assert_input_launches(launches, x: torch.Tensor, *, general: bool) -> None:
    """Every kernel read ``x`` in place, through the general signature exactly when unaligned."""
    assert any(launches.values())
    for name, records in launches.items():
        for alignment, data_ptr, stride in records:
            assert (data_ptr, stride) == (x.data_ptr(), x.stride()), name
            assert (alignment == x.element_size()) == general, name


def _gather_history(
    state: torch.Tensor,
    state_indices: torch.Tensor | None,
    has_initial_state: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gather compact history, returning its writeback slots and live-row mask.

    Slot zero is a real history in implicit routing and a null slot in explicit routing.
    Fresh and null rows must start at zero even when their stored histories are NaN.
    """
    if state_indices is None:
        slots = torch.arange(state.shape[0], device=state.device)
        live = torch.ones_like(slots, dtype=torch.bool)
    else:
        slots = state_indices.long()
        live = slots > 0
    resumed = live if has_initial_state is None else live & has_initial_state
    history = state.new_zeros(slots.numel(), *state.shape[1:])
    history[resumed] = state[slots[resumed]]
    return history, slots, live


def _paged_prefill_reference(
    x: torch.Tensor,
    weight: torch.Tensor,
    state: torch.Tensor,
    state_indices: torch.Tensor,
    has_initial_state: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    forward_config: ShortConvConfig | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply the existing compact-state path around explicit gather and scatter."""
    initial_state, slots, live = _gather_history(state, state_indices, has_initial_state)
    output, final_state = causal_conv1d(
        x,
        weight,
        activation="silu",
        cu_seqlens=cu_seqlens,
        initial_state=initial_state,
        return_final_state=True,
        kernel_options=None if forward_config is None else {"backend": "warpdrive", "forward_config": forward_config},
    )
    expected_state = state.clone()
    expected_state[slots[live]] = final_state[live]
    if cu_seqlens is None:
        output[~live] = 0
    else:
        start = int(cu_seqlens[0])
        null_tokens = (~live).repeat_interleave(cu_seqlens.diff())
        output[:, start : start + null_tokens.numel()].masked_fill_(null_tokens[None, :, None], 0)
    return output, expected_state


def _decode_conv(x, weight, activation="silu"):
    """Walk the same sequence through the one-token step, one slot per batch row.

    Repeated decode steps from a zero history equal a single dense call, so both
    entry points share every reference below. The update is inference-only, hence
    the detach.
    """
    x, weight = x.detach(), weight.detach()
    state = x.new_zeros(x.shape[0], weight.shape[1] - 1, x.shape[2])
    return torch.stack(
        [causal_conv1d_decode(x[:, t].contiguous(), weight, state, activation=activation) for t in range(x.shape[1])],
        dim=1,
    )


def _decode_history_reference(
    x: torch.Tensor,
    state: torch.Tensor,
    state_indices: torch.Tensor | None,
    has_initial_state: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build clean convolution windows and advance only live slots independently."""
    history, slots, live = _gather_history(state, state_indices, has_initial_state)
    windows = torch.cat((history, x.unsqueeze(1)), dim=1)
    windows[~live] = 0
    expected_state = state.clone()
    expected_state[slots[live]] = windows[live, 1:]
    return windows, expected_state


def _one_token_relative_budget(weight: torch.Tensor, activation: str | None) -> float:
    # FP32 accumulation, output rounding, and the approximate-tanh SiLU epilogue.
    return (
        weight.shape[1] * torch.finfo(torch.float32).eps
        + torch.finfo(weight.dtype).eps
        + (2e-5 if activation == "silu" else 0)
    )


def _assert_one_token_accuracy(
    actual: torch.Tensor,
    history: torch.Tensor,
    weight: torch.Tensor,
    activation: str | None,
) -> None:
    convolve = _reference if activation == "silu" else _plain_conv_reference
    eager = convolve(history, weight)[:, -1]
    fp64 = convolve(history.double(), weight.double())[:, -1]
    budget = _one_token_relative_budget(weight, activation)
    error = (actual.double() - fp64).abs()
    eager_error = (eager.double() - fp64).abs()
    assert torch.all(error <= eager_error + budget * (1 + fp64.abs()))
    # The same budget bounds aggregate relative error, without the pointwise absolute floor.
    assert_relative_rms_within(
        actual,
        fp64,
        "one-token short convolution",
        max_eps=budget / torch.finfo(weight.dtype).eps,
        source_dtype=weight.dtype,
    )


def _assert_conv_matches(run, x, weight, activation="silu", rtol=2e-2, atol=2e-2):
    """Compare an entry point against the reference and return both tensors."""
    actual = run(x, weight, activation=activation)
    convolve = _reference if activation == "silu" else _plain_conv_reference
    expected = convolve(x, weight)
    torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
    return actual, expected


def _assert_grad_match(
    actual: torch.Tensor | tuple[torch.Tensor, ...],
    expected: torch.Tensor | tuple[torch.Tensor, ...],
    inputs: tuple[torch.Tensor, ...],
    grad_output: torch.Tensor | tuple[torch.Tensor, ...],
    *,
    atol: float = 3e-2,
    weight_atol: float = 3e-1,
) -> tuple[torch.Tensor, ...]:
    """Compare gradients of ``actual`` and ``expected``; index 1 (the weight) uses its own atol."""
    actual_gradients = torch.autograd.grad(actual, inputs, grad_output)
    expected_gradients = torch.autograd.grad(expected, inputs, grad_output)
    for index, (actual_gradient, expected_gradient) in enumerate(
        zip(actual_gradients, expected_gradients, strict=True)
    ):
        torch.testing.assert_close(
            actual_gradient,
            expected_gradient,
            rtol=3e-2,
            atol=weight_atol if index == 1 else atol,
        )
    return actual_gradients


def test_short_conv_supports_more_than_65535_time_tiles():
    """Place the unbounded time grid on CUDA's large x dimension."""
    torch.manual_seed(0)
    tokens = 65_536
    x, weight = _inputs(tokens=tokens, channels=4, width=4)
    grad_output = torch.randn_like(x)
    cu_seqlens = torch.tensor([0, tokens], device="cuda", dtype=torch.int32)
    config = ShortConvConfig(32, 1, 1)

    actual = causal_conv1d(
        x,
        weight,
        activation="silu",
        cu_seqlens=cu_seqlens,
        kernel_options=ShortConvTunedConfig(config, config, config).kernel_options(),
    )
    expected = _reference(x, weight)

    torch.testing.assert_close(actual, expected, rtol=3e-2, atol=3e-2)
    _assert_grad_match(actual, expected, (x, weight), grad_output, weight_atol=2e-1)


def test_short_conv_time_grid_folds_a_batch_past_grid_z():
    """A dense batch past grid.z's 65535 rows takes the folded grid; a space past what one launch
    can index as one Int32 raises on the host instead of failing the launch."""
    config = ShortConvConfig(32, 1, 1)
    assert cute_backend._time_grid(65_535, False, 3, 4, config) == "3d"
    assert cute_backend._time_grid(65_536, False, 3, 4, config) == "2d"
    assert cute_backend._time_grid(70_000, True, 3, 4, config) == "3d"  # packed: one row
    assert cute_backend._time_grid(32_767, False, 65_536, 4, config) == "3d"  # 2**31 - 2**16
    for rows, tokens in ((32_768, 65_536), (70_000, 40_000)):  # 2**31 CTAs and more
        with pytest.raises(ValueError, match="split the batch"):
            cute_backend._time_grid(rows, False, tokens, 4, config)


@pytest.mark.parametrize("channels", [4, 512], ids=["portable", "staged"])
def test_short_conv_folded_batch_grid_matches_pytorch(monkeypatch, channels):
    """The folded grid a batch past 65535 rows launches, forced on a small batch: forward,
    both gradients (TMA-staged at 512 channels on SM90+) and the paged prefill."""
    monkeypatch.setattr(cute_backend, "_time_grid", lambda *args: "2d")
    torch.manual_seed(0)
    batch, tokens = 5, 37
    x, weight = _inputs(tokens=tokens, channels=channels, width=4, batch=batch)
    config = ShortConvConfig(32, 1, 1)
    kernel_options = ShortConvTunedConfig(config, config, config).kernel_options() if channels == 4 else None
    actual = causal_conv1d(x, weight, activation="silu", kernel_options=kernel_options)
    expected = _reference(x, weight)
    torch.testing.assert_close(actual, expected, rtol=3e-2, atol=3e-2)
    _assert_grad_match(actual, expected, (x, weight), torch.randn_like(x))

    with torch.no_grad():
        state = torch.randn(batch + 1, 3, channels, device="cuda", dtype=x.dtype)
        # Slot 0 is the null slot; reversed slots make the batch row and slot disagree.
        slots = torch.arange(1, batch + 1, device="cuda", dtype=torch.int32).flip(0)
        history = state[slots.long()]
        out = paged_causal_conv1d(x, weight, state, slots, activation="silu")
        torch.testing.assert_close(out, _reference(x, weight, history), rtol=3e-2, atol=3e-2)
        advanced = torch.cat((history, x), dim=1)[:, -3:]
        assert torch.equal(state[slots.long()], advanced)


@pytest.mark.parametrize(
    ("width", "batch", "tokens", "activation", "kernel_options"),
    [
        (1, 1, 17, "silu", None),
        (4, 1, 17, "silu", None),
        (5, 1, 17, "silu", None),
        (4, 3, 19, "silu", {"backend": "warpdrive", "weight_grad_config": ShortConvConfig(128, 4, 8)}),
        (4, 1, 17, None, None),
    ],
)
def test_short_conv_forward_and_backward_match_pytorch(
    width: int,
    batch: int,
    tokens: int,
    activation: str | None,
    kernel_options: ShortConvKernelOptions | None,
):
    """Check generic widths, independent batches, partial time tiles, and no activation."""
    torch.manual_seed(0)
    x, weight = _inputs(tokens=tokens, width=width, batch=batch)
    grad_output = torch.randn_like(x)
    run = functools.partial(causal_conv1d, kernel_options=kernel_options)

    actual, expected = _assert_conv_matches(run, x, weight, activation)

    _assert_grad_match(actual, expected, (x, weight), grad_output, weight_atol=2e-1)


@pytest.mark.parametrize(
    ("major", "sequences", "channels", "width", "activation", "channels_per_thread"),
    [
        (9, 8, 6144, 4, "silu", 1),
        (9, 9, 6144, 4, "silu", 2),
        (9, 8, 6144, 5, "silu", 4),
        (9, 8, 6144, 4, None, 4),
        (10, 64, 768, 4, "silu", 1),
        (10, 65, 768, 4, "silu", 2),
        (10, 256, 6144, 4, "silu", 2),
        (10, 257, 6144, 4, "silu", 4),
        (10, 64, 384, 4, "silu", 4),
        (10, 64, 768, 5, "silu", 4),
    ],
)
def test_short_conv_tuned_decode_defaults(
    major: int,
    sequences: int,
    channels: int,
    width: int,
    activation: str | None,
    channels_per_thread: int,
):
    if torch.cuda.get_device_capability()[0] != major:
        pytest.skip(f"SM{major} decode schedule")
    x = torch.empty(sequences, channels, device="cuda", dtype=torch.bfloat16)
    config = cute_backend._default_decode_config(x, width, activation)
    assert config == ShortConvConfig(128, channels_per_thread, 16)


def test_short_conv_dtype_defaults_follow_measured_storage_traffic():
    """Use the measured dtype- and layout-specific gradient schedules."""
    fp16 = ShortConvTunedConfig.default(torch.float16)
    bf16 = ShortConvTunedConfig.default()
    fp32 = ShortConvTunedConfig.default(torch.float32)

    assert fp16.forward == ShortConvConfig(128, 4, 16)
    assert fp16.input_gradient == ShortConvConfig(128, 2, 32)
    assert fp16.weight_gradient == ShortConvConfig(128, 2, 64)
    assert bf16.input_gradient == ShortConvConfig(128, 2, 32)
    assert bf16.weight_gradient == ShortConvConfig(128, 2, 64)
    packed_fp16 = ShortConvTunedConfig.default(torch.float16, packed=True)
    packed = ShortConvTunedConfig.default(packed=True)
    packed_fp32 = ShortConvTunedConfig.default(torch.float32, packed=True)
    assert packed_fp16.input_gradient == ShortConvConfig(128, 4, 16)
    assert packed_fp16.weight_gradient == ShortConvConfig(128, 2, 32)
    assert packed.input_gradient == ShortConvConfig(128, 4, 16)
    assert packed.weight_gradient == ShortConvConfig(128, 2, 32)
    assert packed_fp32.input_gradient == ShortConvConfig(128, 2, 16)
    assert packed_fp32.weight_gradient == ShortConvConfig(128, 4, 32)
    assert fp32.forward == ShortConvConfig(128, 4, 4)
    assert fp32.input_gradient == ShortConvConfig(128, 2, 12)
    assert fp32.weight_gradient == ShortConvConfig(128, 2, 160)

    for dtype in (torch.float16, torch.bfloat16, torch.float32):
        defaults = ShortConvTunedConfig.default(dtype, packed=True)
        assert defaults.input_gradient in _candidate_configs("input_gradient", 512, dtype, packed=True)
        assert defaults.weight_gradient in _candidate_configs("weight_gradient", 512, dtype, packed=True)


def test_short_conv_tma_rejects_partial_channel_tiles():
    """Make full channel tiles an explicit invariant of direct TMA construction."""
    config = ShortConvTunedConfig.default(torch.bfloat16, packed=True).input_gradient
    with pytest.raises(AssertionError, match="must be divisible by the channel tile"):
        backward.CausalConv1dSiluInputGradientTma(
            513,
            4,
            config,
            cute_backend.SHORT_CONV_DTYPES[torch.bfloat16],
            cute_backend.TMA_ALIGNMENT_BYTES,
            activations.resolve_activation("silu"),
            packed=True,
            has_initial_state=False,
        )


@pytest.mark.parametrize(
    ("dtype", "rounding_allowance", "rtol", "atol"),
    [
        (torch.float16, 1e-3, 3e-3, 4e-3),
        (torch.bfloat16, 8e-3, 3e-2, 3e-2),
        (torch.float32, 5e-6, 2e-5, 2e-5),
    ],
)
def test_short_conv_supported_dtypes_match_high_precision_reference(
    dtype: torch.dtype,
    rounding_allowance: float,
    rtol: float,
    atol: float,
):
    """Specialize storage while retaining FP32 convolution accumulation."""
    torch.manual_seed(5)
    x, weight = _inputs(tokens=17, channels=12, width=4, batch=2, dtype=dtype)
    initial_state = torch.randn(2, 3, 12, device="cuda", dtype=dtype)
    grad_output = torch.randn_like(x)

    def run(conv, compute_dtype: torch.dtype):
        inputs = tuple(t.detach().to(compute_dtype).requires_grad_() for t in (x, weight, initial_state))
        output = conv(inputs[0], inputs[1], initial_state=inputs[2])
        return output, *torch.autograd.grad(output, inputs, grad_output.to(compute_dtype))

    actual = run(functools.partial(causal_conv1d, activation="silu"), dtype)
    eager = run(_reference, dtype)
    high_precision = run(_reference, torch.float64)
    for value, expected, high in zip(actual, eager, high_precision, strict=True):
        assert relative_rms_error(value, high) <= relative_rms_error(expected, high) + rounding_allowance
        torch.testing.assert_close(value, expected, rtol=rtol, atol=atol)


@pytest.mark.parametrize("channels", [5, 6])
def test_short_conv_defaults_support_any_positive_channel_count(channels: int):
    """Select a compatible packed channel width without requiring an explicit config."""
    torch.manual_seed(1)
    x, weight = _inputs(tokens=19, channels=channels)
    grad_output = torch.randn_like(x)

    actual, expected = _assert_conv_matches(causal_conv1d, x, weight)

    _assert_grad_match(actual, expected, (x, weight), grad_output)

    compiled = torch.compile(causal_conv1d, fullgraph=True)
    torch.testing.assert_close(compiled(x, weight, activation="silu"), expected, rtol=2e-2, atol=2e-2)

    for kind in ("forward", "input_gradient", "weight_gradient"):
        candidates = _candidate_configs(kind, channels)
        assert candidates
        assert all(channels % config.channels_per_thread == 0 for config in candidates)


@pytest.mark.parametrize(
    ("width", "dtype"),
    [(3, torch.bfloat16), (4, torch.float32), (5, torch.float16)],
)
@pytest.mark.parametrize("tokens", [384, 379])
def test_short_conv_tma_backward_matches_batched_reference(
    width: int,
    dtype: torch.dtype,
    tokens: int,
):
    """Exercise dense batches, including partial trailing TMA boxes, through TMA schedules."""
    torch.manual_seed(7)
    x, weight = _inputs(tokens=tokens, channels=256, width=width, batch=2, dtype=dtype)
    grad_output = torch.randn_like(x)

    actual = causal_conv1d(x, weight, activation="silu")
    expected = _reference(x, weight)
    actual_gradients = torch.autograd.grad(actual, (x, weight), grad_output)
    expected_gradients = torch.autograd.grad(expected, (x, weight), grad_output)
    # The fallbacks pack two channels per thread like the TMA defaults: CuTeDSL 4.9 lowers
    # two-lane FP32 math to non-contracting ``.rn.f32x2`` instructions while scalar math still
    # contracts into FMAs, so another packing width rounds the SiLU derivative differently.
    match dtype:
        case torch.float16 | torch.bfloat16:
            fallback_input = ShortConvConfig(128, 2, 28)
            fallback_weight = ShortConvConfig(128, 4, 128)
        case torch.float32:
            fallback_input = ShortConvConfig(128, 2, 12)
            fallback_weight = ShortConvConfig(128, 4, 32)
        case _:
            raise AssertionError(f"unexpected dtype {dtype}")
    fallback_gradients = cute_backend._launch_backward(
        x,
        weight,
        grad_output,
        fallback_input,
        fallback_weight,
        activation="silu",
    )

    tolerance = 1e-4 if dtype == torch.float32 else 3e-2
    weight_atol = 2e-4 if dtype == torch.float32 else 2e-1
    torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)
    torch.testing.assert_close(
        actual_gradients[0],
        expected_gradients[0],
        rtol=tolerance,
        atol=tolerance,
    )
    torch.testing.assert_close(
        actual_gradients[1],
        expected_gradients[1],
        rtol=tolerance,
        atol=weight_atol,
    )
    # dx keeps the same per-token reduction tree and packing. dw changes partial boundaries and
    # therefore follows the dtype tolerance rather than a bitwise contract.
    assert torch.equal(actual_gradients[0], fallback_gradients[0])
    torch.testing.assert_close(
        actual_gradients[1],
        fallback_gradients[1],
        rtol=tolerance,
        atol=weight_atol,
    )


def test_short_conv_tma_input_gradient_wider_than_time_tile():
    """Keep each CTA's tail writes inside its owned tile when width exceeds that tile."""
    torch.manual_seed(11)
    x, weight = _inputs(tokens=64, channels=256, width=40, batch=2)
    grad_output = torch.randn_like(x)
    expected = _reference(x, weight)
    (expected_dx,) = torch.autograd.grad(expected, (x,), grad_output)

    defaults = ShortConvTunedConfig.default()
    actual_dx = cute_backend._launch_backward(
        x,
        weight,
        grad_output,
        defaults.input_gradient,
        ShortConvConfig(128, 4, 128),
        activation="silu",
    )[0]

    torch.testing.assert_close(actual_dx, expected_dx, rtol=3e-2, atol=3e-2)


@pytest.mark.parametrize("tokens", [384, 379])
def test_short_conv_packed_tma_backward_matches_fallback(tokens: int):
    """Stage physical tiles while resetting both gradients at arbitrary boundaries."""
    torch.manual_seed(8)
    x, weight = _inputs(tokens=tokens, channels=512, width=4)
    grad_output = torch.randn_like(x)
    cu_seqlens = torch.tensor(
        [0, 0, 3, 17, 18, 129, 257, tokens],
        device="cuda",
        dtype=torch.int32,
    )

    actual = causal_conv1d(x, weight, activation="silu", cu_seqlens=cu_seqlens)
    expected = _packed_reference(x, weight, cu_seqlens)
    torch.testing.assert_close(actual, expected, rtol=3e-2, atol=3e-2)
    actual_gradients = _assert_grad_match(actual, expected, (x, weight), grad_output, weight_atol=2e-1)
    fallback_gradients = cute_backend._launch_backward(
        x,
        weight,
        grad_output,
        ShortConvConfig(128, 4, 10),
        ShortConvConfig(64, 4, 128),
        cu_seqlens,
        activation="silu",
    )

    # One BF16 ULP of headroom: partial trailing time blocks change dw's
    # FP32 partial-reduction boundaries between the TMA and fallback trees.
    torch.testing.assert_close(actual_gradients[0], fallback_gradients[0], rtol=1e-2, atol=1e-4)
    torch.testing.assert_close(actual_gradients[1], fallback_gradients[1], rtol=1e-2, atol=1e-4)


def test_short_conv_dense_stateful_tma_backward_matches_reference():
    """Use caller history in aligned dense TMA input- and weight-gradient tiles."""
    torch.manual_seed(12)
    x, weight = _inputs(tokens=384, channels=256, width=4, batch=2)
    initial_state = torch.randn(2, 3, 256, device="cuda", dtype=x.dtype, requires_grad=True)
    grad_output = torch.randn_like(x)

    expected = _reference(x, weight, initial_state)
    actual = causal_conv1d(x, weight, activation="silu", initial_state=initial_state)
    torch.testing.assert_close(actual, expected, rtol=3e-2, atol=3e-2)
    _assert_grad_match(
        actual,
        expected,
        (x, weight, initial_state),
        grad_output,
        weight_atol=2e-1,
    )


def test_short_conv_packed_stateful_tma_backward_matches_reference_and_fallback():
    """Seed every packed TMA convolution window from caller-owned sequence history."""
    torch.manual_seed(9)
    x, weight = _inputs(tokens=384, channels=512, width=4)
    grad_output = torch.randn_like(x)
    cu_seqlens = torch.tensor(
        [0, 0, 3, 17, 18, 129, 257, 384],
        device="cuda",
        dtype=torch.int32,
    )
    initial_state = torch.randn(
        cu_seqlens.shape[0] - 1,
        weight.shape[1] - 1,
        x.shape[2],
        device="cuda",
        dtype=x.dtype,
        requires_grad=True,
    )

    expected, _ = _packed_state_reference(x, weight, cu_seqlens, initial_state)
    actual = causal_conv1d(
        x,
        weight,
        activation="silu",
        cu_seqlens=cu_seqlens,
        initial_state=initial_state,
    )
    torch.testing.assert_close(actual, expected, rtol=3e-2, atol=3e-2)
    actual_gradients = _assert_grad_match(actual, expected, (x, weight, initial_state), grad_output, weight_atol=2e-1)
    fallback_gradients = cute_backend._launch_backward(
        x,
        weight,
        grad_output,
        ShortConvConfig(128, 4, 10),
        ShortConvConfig(64, 4, 128),
        cu_seqlens,
        initial_state,
        activation="silu",
    )

    for index, (actual_gradient, fallback_gradient) in enumerate(
        zip(actual_gradients, fallback_gradients, strict=True)
    ):
        atol = 2e-1 if index == 1 else 3e-2
        torch.testing.assert_close(actual_gradient, fallback_gradient, rtol=3e-2, atol=atol)


def test_short_conv_packed_forward_active_endpoint_is_bitwise_exact():
    """Skip inactive capacity without changing any active forward value."""
    tokens, active_tokens = 257, 63
    x, weight = _inputs(tokens=tokens, channels=512, width=4)
    cu_seqlens = torch.tensor(
        [0, 7, active_tokens, active_tokens],
        device="cuda",
        dtype=torch.int32,
    )
    expected = causal_conv1d(
        x[:, :active_tokens].detach().clone(),
        weight,
        activation="silu",
        cu_seqlens=cu_seqlens,
    )
    with torch.no_grad():
        x[:, active_tokens:].fill_(float("nan"))
    actual = causal_conv1d(x, weight, activation="silu", cu_seqlens=cu_seqlens)
    torch.testing.assert_close(actual[:, :active_tokens], expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("stateful", "tokens", "channels", "width", "boundaries"),
    [
        (False, 67, 12, 5, [0, 0, 3, 17, 53]),
        (True, 67, 12, 5, [0, 0, 3, 17, 53]),
        (False, 384, 512, 4, [0, 0, 3, 17, 301]),
        (False, 384, 512, 4, [0, 0, 3, 17, 256]),
        (True, 67, 12, 5, [0, 0, 0, 0, 0]),
        (False, 384, 512, 4, [0, 301]),
        (False, 384, 512, 4, [0, 384]),
        (True, 384, 512, 4, [0, 384]),
    ],
    ids=[
        "generic-stateless",
        "generic-stateful",
        "tma",
        "tma-boundary",
        "all-inactive-stateful",
        "tma-single-sequence",
        "tma-single-sequence-full-stateless",
        "tma-single-sequence-full-stateful",
    ],
)
def test_short_conv_dynamic_active_endpoint_ignores_nan_suffix(
    stateful: bool,
    tokens: int,
    channels: int,
    width: int,
    boundaries: list[int],
):
    """Exclude inactive physical capacity from every defined value and gradient."""
    torch.manual_seed(23)
    active_tokens = boundaries[-1]
    x, weight = _inputs(tokens=tokens, channels=channels, width=width)
    with torch.no_grad():
        x[:, active_tokens:].fill_(float("nan"))
    cu_seqlens = torch.tensor(boundaries, device="cuda", dtype=torch.int32)
    initial_state = None
    if stateful:
        initial_state = torch.randn(
            cu_seqlens.shape[0] - 1,
            width - 1,
            channels,
            device="cuda",
            dtype=x.dtype,
            requires_grad=True,
        )

    expected_x = x[:, :active_tokens].detach().clone().requires_grad_()
    expected_weight = weight.detach().clone().requires_grad_()
    expected_state = (
        torch.zeros(
            cu_seqlens.shape[0] - 1,
            width - 1,
            channels,
            device="cuda",
            dtype=x.dtype,
        )
        if initial_state is None
        else initial_state.detach().clone().requires_grad_()
    )
    expected_output, expected_final = _packed_state_reference(
        expected_x,
        expected_weight,
        cu_seqlens,
        expected_state,
    )
    actual_output, actual_final = causal_conv1d(
        x,
        weight,
        activation="silu",
        cu_seqlens=cu_seqlens,
        initial_state=initial_state,
        return_final_state=True,
    )
    torch.testing.assert_close(actual_output[:, :active_tokens], expected_output, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(actual_final, expected_final)

    grad_output = torch.randn_like(x)
    grad_output[:, active_tokens:].fill_(float("nan"))
    grad_final = torch.randn_like(actual_final)
    actual_inputs = (x, weight) if initial_state is None else (x, weight, initial_state)
    expected_inputs = (
        (expected_x, expected_weight) if initial_state is None else (expected_x, expected_weight, expected_state)
    )
    actual_gradients = torch.autograd.grad(
        (actual_output, actual_final),
        actual_inputs,
        (grad_output, grad_final),
    )
    expected_gradients = torch.autograd.grad(
        (expected_output, expected_final),
        expected_inputs,
        (grad_output[:, :active_tokens], grad_final),
        allow_unused=True,
    )
    expected_gradients = tuple(
        torch.zeros_like(value) if gradient is None else gradient
        for value, gradient in zip(expected_inputs, expected_gradients, strict=True)
    )
    torch.testing.assert_close(
        actual_gradients[0][:, :active_tokens],
        expected_gradients[0],
        rtol=3e-2,
        atol=3e-2,
    )
    torch.testing.assert_close(
        actual_gradients[1],
        expected_gradients[1],
        rtol=3e-2,
        atol=2e-1,
    )
    if stateful:
        torch.testing.assert_close(
            actual_gradients[2],
            expected_gradients[2],
            rtol=3e-2,
            atol=3e-2,
        )


@pytest.mark.parametrize("width", [1, 5])
def test_short_conv_packed_forward_and_backward_match_independent_sequences(width: int):
    """Reset convolution and gradient dependencies at every packed boundary."""
    torch.manual_seed(2)
    x, weight = _inputs(tokens=67, channels=12, width=width)
    cu_seqlens = torch.tensor(
        [0, 1, 3, 8, 8, 17, 31, 67],
        device="cuda",
        dtype=torch.int32,
    )
    grad_output = torch.randn_like(x)

    actual = causal_conv1d(x, weight, activation="silu", cu_seqlens=cu_seqlens)
    expected = _packed_reference(x, weight, cu_seqlens)
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)

    _assert_grad_match(actual, expected, (x, weight), grad_output)


def test_short_conv_packed_final_state_uses_implicit_zero_history():
    """Return packed history for empty and short sequences without an initial state."""
    x, weight = _inputs(tokens=7, channels=12, width=5)
    cu_seqlens = torch.tensor([0, 0, 1, 3, 7], device="cuda", dtype=torch.int32)
    actual, actual_final = causal_conv1d(
        x,
        weight,
        activation="silu",
        cu_seqlens=cu_seqlens,
        return_final_state=True,
    )
    zero_state = x.new_zeros(cu_seqlens.shape[0] - 1, weight.shape[1] - 1, x.shape[2])
    expected, expected_final = _packed_state_reference(x, weight, cu_seqlens, zero_state)
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(actual_final, expected_final)


@pytest.mark.parametrize("width", [1, 5])
def test_short_conv_packed_state_forward_and_backward(width: int):
    """Compose packed boundaries with differentiable per-sequence history."""
    torch.manual_seed(4)
    x, weight = _inputs(tokens=17, channels=12, width=width)
    cu_seqlens = torch.tensor([0, 0, 1, 4, 4, 17], device="cuda", dtype=torch.int32)
    initial_state = torch.randn(
        cu_seqlens.shape[0] - 1,
        width - 1,
        x.shape[2],
        device="cuda",
        dtype=torch.bfloat16,
        requires_grad=True,
    )

    expected, expected_final = _packed_state_reference(x, weight, cu_seqlens, initial_state)
    actual, actual_final = causal_conv1d(
        x,
        weight,
        activation="silu",
        cu_seqlens=cu_seqlens,
        initial_state=initial_state,
        return_final_state=True,
    )
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(actual_final, expected_final)

    grad_output = torch.randn_like(actual)
    grad_final = torch.randn_like(actual_final)
    _assert_grad_match(
        (actual, actual_final),
        (expected, expected_final),
        (x, weight, initial_state),
        (grad_output, grad_final),
        atol=3e-1,
    )


def test_short_conv_accepts_misaligned_contiguous_storage():
    """Read a view that starts off a 16-byte boundary through the general signature."""
    x, weight = _misaligned_inputs()

    _assert_conv_matches(causal_conv1d, x, weight)


@pytest.mark.parametrize("route", ["portable", "tma"])
@pytest.mark.parametrize(
    ("layout", "dtype", "packed"),
    [
        ("row_pitch", torch.bfloat16, False),
        ("row_pitch", torch.bfloat16, True),
        ("batch_gap", torch.bfloat16, False),
        ("permuted", torch.bfloat16, False),
        ("expanded_batch", torch.bfloat16, False),
        ("expanded_tokens", torch.bfloat16, True),
        ("odd_row_pitch", torch.float16, False),
        ("odd_row_pitch", torch.bfloat16, True),
        ("odd_row_pitch", torch.float32, False),
        ("misaligned", torch.float16, True),
        ("misaligned", torch.bfloat16, False),
        ("misaligned", torch.float32, True),
    ],
)
def test_short_conv_training_reads_strided_input_in_place(
    monkeypatch, route: str, layout: str, dtype: torch.dtype, packed: bool
):
    """Train through channel-contiguous views without copying the input.

    Every forward and gradient kernel receives the view's own storage and strides. Aligned
    layouts keep the vector and TMA signatures, while odd row pitches and misaligned storage
    take the element-aligned general one. The fresh contiguous input gradient flows back
    through the view into the storage owner.
    """
    if route == "tma" and torch.cuda.get_device_capability() < (9, 0):
        pytest.skip("TMA training routes require SM90+")
    torch.manual_seed(131)
    channels, width = (12 if route == "portable" else 512), 4
    batch, tokens = (1, 65) if packed else (3, 65)
    boundaries = [0, 0, 7, 40, 65] if packed else None
    base, x = _strided_input(layout, (batch, tokens, channels), dtype, requires_grad=True)
    weight = torch.randn(channels, width, device="cuda", dtype=dtype, requires_grad=True)
    initial = torch.randn(
        batch if boundaries is None else len(boundaries) - 1,
        width - 1,
        channels,
        device="cuda",
        dtype=dtype,
        requires_grad=True,
    )
    offsets = None if boundaries is None else torch.tensor(boundaries, device="cuda", dtype=torch.int32)
    incoming = torch.randn(x.shape, device="cuda", dtype=dtype)
    launches = _record_input_launches(
        monkeypatch,
        cute_backend._compile_forward,
        cute_backend._compile_input_gradient,
        cute_backend._compile_weight_gradient,
        cute_backend._compile_initial_state_gradient,
    )

    actual = causal_conv1d(x, weight, activation="silu", cu_seqlens=offsets, initial_state=initial)
    gradients = torch.autograd.grad(actual, (x, weight, initial, base), incoming, retain_graph=True)

    assert actual.is_contiguous() and gradients[0].is_contiguous()
    _assert_training_reference(actual, gradients[:3], x, weight, initial, incoming, boundaries)
    (base_gradient,) = torch.autograd.grad(x, base, gradients[0])
    torch.testing.assert_close(gradients[3], base_gradient, rtol=0, atol=0)
    general = layout in ("odd_row_pitch", "misaligned")
    _assert_input_launches(launches, x, general=general)
    if route == "tma" and not general:
        weight_launches = launches["_compile_weight_gradient"]
        assert all(alignment == 16 for alignment, *_ in weight_launches)


def test_short_conv_tuning_reads_strided_input_in_place(monkeypatch):
    """Tune on a permuted input without copying it, keying each candidate on its alignment."""
    torch.manual_seed(133)
    _, x = _strided_input("permuted", (2, 33, 12), torch.bfloat16)
    weight = torch.randn(12, 3, device="cuda", dtype=x.dtype)
    launches = _record_input_launches(
        monkeypatch,
        cute_backend._compile_forward,
        cute_backend._compile_input_gradient,
        cute_backend._compile_weight_gradient,
    )
    config = ShortConvConfig(128, 2, 8)
    tuned = tune_causal_conv1d(
        x,
        weight,
        torch.randn(x.shape, device="cuda", dtype=x.dtype),
        activation="silu",
        forward_configs=(config,),
        input_grad_configs=(config,),
        weight_grad_configs=(config,),
        parallel_compile=False,
    )

    assert tuned == ShortConvTunedConfig(config, config, config)
    _assert_input_launches(launches, x, general=False)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("major", [8, 9])
def test_short_conv_tuning_selects_target_gradient_implementation(monkeypatch, dtype, major):
    """Even TMA-compatible packed schedules must compile portable kernels on Ampere."""
    from types import SimpleNamespace

    operations = {}

    def fake_tune(configs, compile_fn, launch, *, compile_call, parallel_compile):
        config = next(iter(configs))
        (operations[compile_fn],) = compile_call(config)
        return config

    monkeypatch.setattr(cute_backend, "get_device_properties", lambda device: SimpleNamespace(major=major))
    monkeypatch.setattr(cute_backend, "tune", fake_tune)
    x, weight = _inputs(channels=512, width=4, dtype=dtype)
    defaults = ShortConvTunedConfig.default(dtype, packed=True)
    tune_causal_conv1d(
        x,
        weight,
        torch.randn_like(x),
        cu_seqlens=torch.tensor([0, x.shape[1]], device=x.device, dtype=torch.int32),
        forward_configs=(defaults.forward,),
        input_grad_configs=(defaults.input_gradient,),
        weight_grad_configs=(defaults.weight_gradient,),
    )
    assert type(operations[backward._compile_input_gradient]) is (
        backward.CausalConv1dSiluInputGradientTma if major >= 9 else backward.CausalConv1dSiluInputGradient
    )
    assert type(operations[backward._compile_weight_gradient]) is (
        backward.CausalConv1dSiluWeightGradientPartialsTma
        if major >= 9
        else backward.CausalConv1dSiluWeightGradientPartials
    )


def test_short_conv_explicit_config_and_tuning_flow():
    """Route stateful schedules through the shared compile-and-benchmark tuner."""
    width = 3
    x, weight = _inputs(channels=6, width=width)
    grad_output = torch.randn_like(x)
    initial_state = torch.randn(
        1,
        weight.shape[1] - 1,
        x.shape[2],
        device="cuda",
        dtype=torch.bfloat16,
        requires_grad=True,
    )
    forward = ShortConvConfig(128, 2, 8)
    input_gradient = ShortConvConfig(128, 2, 10)
    weight_gradient = ShortConvConfig(128, 2, 128)
    selected = tune_causal_conv1d(
        x,
        weight,
        grad_output,
        activation="silu",
        initial_state=initial_state,
        forward_configs=(forward,),
        input_grad_configs=(input_gradient,),
        weight_grad_configs=(weight_gradient,),
        parallel_compile=False,
    )
    assert selected.forward == forward
    assert selected.input_gradient == input_gradient
    assert selected.weight_gradient == weight_gradient
    actual = causal_conv1d(
        x,
        weight,
        activation="silu",
        initial_state=initial_state,
        kernel_options=selected.kernel_options(),
    )
    expected = _reference(x, weight, initial_state)
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)

    compiled = torch.compile(
        lambda x, weight, initial_state: causal_conv1d(
            x,
            weight,
            activation="silu",
            initial_state=initial_state,
            kernel_options=selected.kernel_options(),
        ),
        fullgraph=True,
    )
    compiled_output = compiled(x, weight, initial_state)
    torch.testing.assert_close(compiled_output, actual, rtol=0, atol=0)

    actual_gradients = torch.autograd.grad(actual, (x, weight, initial_state), grad_output)
    expected_gradients = torch.autograd.grad(expected, (x, weight, initial_state), grad_output)
    compiled_gradients = torch.autograd.grad(
        compiled_output,
        (x, weight, initial_state),
        grad_output,
    )
    for gradients in (actual_gradients, compiled_gradients):
        for gradient, expected_gradient in zip(gradients, expected_gradients, strict=True):
            torch.testing.assert_close(gradient, expected_gradient, rtol=3e-2, atol=3e-1)


@pytest.mark.parametrize("packed", [False, True])
def test_short_conv_custom_op_registration(packed: bool):
    """Exercise dense and packed schemas, fake implementations, and autograd."""
    # The raw ops have no autograd kernel; differentiable use goes through the
    # autograd.Function wrappers, so opcheck runs on detached inputs.
    x, weight = _inputs(batch=1 if packed else 2)
    x, weight = x.detach(), weight.detach()
    grad_output = torch.randn_like(x)
    cu_seqlens = torch.tensor([0, 2, 7, 17], device="cuda", dtype=torch.int32) if packed else None
    defaults = ShortConvTunedConfig.default(x.dtype, packed=packed)
    fwd = defaults.forward.as_tuple()
    grads = defaults.input_gradient.as_tuple(), defaults.weight_gradient.as_tuple(), False
    _, strided_x = _strided_input("odd_row_pitch" if packed else "permuted", tuple(x.shape), x.dtype)
    for view in (x, strided_x):
        torch.library.opcheck(_forward_op, (view, weight, cu_seqlens, None, fwd))
        if packed:
            torch.library.opcheck(_forward_op, (view, weight, cu_seqlens, None, fwd), {"batch_invariant": True})
        torch.library.opcheck(
            _backward_op,
            (view, weight, grad_output, cu_seqlens, None, *grads),
            test_utils=("test_schema", "test_faketensor"),
        )


def test_short_conv_stateful_custom_op_registration():
    """Exercise packed schemas, fake tensors, and autograd with caller-provided history."""
    x, weight = _inputs()
    x, weight = x.detach(), weight.detach()
    cu_seqlens = torch.tensor([0, 2, 7, 17], device="cuda", dtype=torch.int32)
    num_sequences = cu_seqlens.shape[0] - 1
    initial_state = torch.randn(
        num_sequences,
        weight.shape[1] - 1,
        x.shape[2],
        device="cuda",
        dtype=torch.bfloat16,
    )
    grad_output = torch.randn_like(x)
    torch.library.opcheck(_forward_op, (x, weight, cu_seqlens, initial_state, (128, 4, 8)))
    config = ((128, 4, 10), (128, 4, 128), False)
    torch.library.opcheck(
        _backward_op,
        (x, weight, grad_output, cu_seqlens, initial_state, *config),
        test_utils=("test_schema", "test_faketensor"),
    )
    torch.library.opcheck(
        _backward_with_state_grad_op,
        (x, weight, grad_output, cu_seqlens, initial_state, *config),
        test_utils=("test_schema", "test_faketensor"),
    )


def test_short_conv_constant_history_skips_its_gradient_kernel(monkeypatch):
    """Avoid launching the history-gradient kernel for nondifferentiable state."""
    x, weight = _inputs()
    initial_state = torch.randn(
        x.shape[0],
        weight.shape[1] - 1,
        x.shape[2],
        device="cuda",
        dtype=torch.bfloat16,
    )

    def fail_compile(*args, **kwargs):
        raise AssertionError("initial-state-gradient kernel should not be compiled")

    monkeypatch.setattr(cute_backend, "_compile_initial_state_gradient", fail_compile)
    output = causal_conv1d(x, weight, activation="silu", initial_state=initial_state)
    torch.autograd.grad(output, (x, weight), torch.randn_like(output))


@pytest.mark.parametrize("packed", [False, True])
def test_short_conv_fullgraph_forward_and_backward(packed):
    """Compile the dense default and batch-invariant packed forward with implicit history."""
    x, weight = _inputs(batch=1 if packed else 2)
    grad_output = torch.randn_like(x)
    kwargs = {"activation": "silu"}
    if packed:
        kwargs.update(
            cu_seqlens=torch.tensor([0, 5, 17], device="cuda", dtype=torch.int32),
            kernel_options={"batch_invariant": True},
        )
    expected_output = causal_conv1d(x, weight, **kwargs)
    compiled = torch.compile(causal_conv1d, fullgraph=True)
    actual_output = compiled(x, weight, **kwargs)
    torch.testing.assert_close(actual_output, expected_output, rtol=0, atol=0)
    _assert_grad_match(actual_output, expected_output, (x, weight), grad_output, weight_atol=2e-1)


@pytest.mark.parametrize("layout", ["permuted", "odd_row_pitch"])
def test_short_conv_strided_input_fullgraph_forward_and_backward(monkeypatch, layout: str, fresh_compile_cache):
    """Compile strided-input training while every kernel still reads the input in place."""
    torch.manual_seed(137)
    _, x = _strided_input(layout, (2, 33, 512), torch.bfloat16, requires_grad=True)
    weight = torch.randn(512, 4, device="cuda", dtype=x.dtype, requires_grad=True)
    incoming = torch.randn(x.shape, device="cuda", dtype=x.dtype)
    launches = _record_input_launches(
        monkeypatch,
        cute_backend._compile_forward,
        cute_backend._compile_input_gradient,
        cute_backend._compile_weight_gradient,
    )

    compiled = torch.compile(causal_conv1d, fullgraph=True)
    actual = compiled(x, weight, activation="silu")
    gradients = torch.autograd.grad(actual, (x, weight), incoming)

    assert actual.is_contiguous()
    _assert_training_reference(actual, gradients, x, weight, None, incoming, None)
    _assert_input_launches(launches, x, general=layout == "odd_row_pitch")


def test_short_conv_packed_stateful_fullgraph_forward_and_backward():
    """Compile packed initial and final state through the public operation."""
    x, weight = _inputs(tokens=17, width=5)
    cu_seqlens = torch.tensor([0, 0, 2, 7, 17], device="cuda", dtype=torch.int32)
    initial_state = torch.randn(
        cu_seqlens.shape[0] - 1,
        weight.shape[1] - 1,
        x.shape[2],
        device="cuda",
        dtype=torch.bfloat16,
        requires_grad=True,
    )
    grad_output = torch.randn_like(x)
    grad_final = torch.randn_like(initial_state)

    def operation(x, weight, initial_state, cu_seqlens):
        return causal_conv1d(
            x,
            weight,
            activation="silu",
            cu_seqlens=cu_seqlens,
            initial_state=initial_state,
            return_final_state=True,
        )

    expected_output, expected_final = operation(x, weight, initial_state, cu_seqlens)
    expected = torch.autograd.grad(
        (expected_output, expected_final),
        (x, weight, initial_state),
        (grad_output, grad_final),
    )
    actual_output, actual_final = torch.compile(operation, fullgraph=True)(
        x,
        weight,
        initial_state,
        cu_seqlens,
    )
    actual = torch.autograd.grad(
        (actual_output, actual_final),
        (x, weight, initial_state),
        (grad_output, grad_final),
    )
    torch.testing.assert_close(actual_output, expected_output)
    torch.testing.assert_close(actual_final, expected_final)
    for actual_gradient, expected_gradient in zip(actual, expected, strict=True):
        torch.testing.assert_close(actual_gradient, expected_gradient)


def test_short_conv_width_one_preserves_empty_state_gradients():
    """Return shaped zero gradients for explicit empty convolution state."""
    x, weight = _inputs(tokens=7, width=1, batch=2)
    initial_state = torch.empty(
        2,
        0,
        x.shape[2],
        device="cuda",
        dtype=torch.bfloat16,
        requires_grad=True,
    )
    output = causal_conv1d(x, weight, activation="silu", initial_state=initial_state)
    (grad_initial_state,) = torch.autograd.grad(output.sum(), (initial_state,))
    assert grad_initial_state.shape == initial_state.shape

    packed_x, packed_weight = _inputs(tokens=7, width=1)
    cu_seqlens = torch.tensor([0, 0, 2, 7], device="cuda", dtype=torch.int32)
    _, final_state = causal_conv1d(
        packed_x,
        packed_weight,
        activation="silu",
        cu_seqlens=cu_seqlens,
        return_final_state=True,
    )
    (grad_x,) = torch.autograd.grad(final_state, (packed_x,), torch.empty_like(final_state))
    torch.testing.assert_close(grad_x, torch.zeros_like(packed_x), rtol=0, atol=0)


@pytest.mark.parametrize("batch_invariant", [False, True])
def test_short_conv_final_state_preserves_unused_initial_state_gradient(batch_invariant):
    """Return a shaped zero state gradient when new input fully replaces history."""
    x, weight = _inputs(tokens=7, width=3)
    initial_state = torch.randn(
        1,
        2,
        x.shape[2],
        device="cuda",
        dtype=torch.bfloat16,
        requires_grad=True,
    )
    _, final_state = causal_conv1d(
        x,
        weight,
        activation="silu",
        initial_state=initial_state,
        return_final_state=True,
        kernel_options={"batch_invariant": batch_invariant},
    )
    (grad_initial_state,) = torch.autograd.grad(
        final_state,
        (initial_state,),
        torch.randn_like(final_state),
    )
    torch.testing.assert_close(
        grad_initial_state,
        torch.zeros_like(initial_state),
        rtol=0,
        atol=0,
    )


def test_short_conv_initial_state_obeys_autograd_versioning():
    """Reject dense-history mutation between forward and backward."""
    x, weight = _inputs()
    initial_state = torch.randn(
        1,
        weight.shape[1] - 1,
        x.shape[2],
        device="cuda",
        dtype=torch.bfloat16,
    )
    output = causal_conv1d(x, weight, activation="silu", initial_state=initial_state)

    with torch.no_grad():
        initial_state.add_(0.25)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        torch.autograd.grad(output, (x, weight), torch.randn_like(output))


def test_short_conv_packed_offsets_obey_autograd_versioning():
    """Reject sequence-boundary mutation between forward and backward."""
    x, weight = _inputs(tokens=31)
    cu_seqlens = torch.tensor([0, 3, 11, 31], device="cuda", dtype=torch.int32)
    output = causal_conv1d(x, weight, activation="silu", cu_seqlens=cu_seqlens)

    with torch.no_grad():
        cu_seqlens[1] = 4
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        torch.autograd.grad(output, (x, weight), torch.randn_like(output))


def test_short_conv_cuda_graph_replay():
    """Capture the compiled launchers and replay with changed input values."""
    x, weight = _inputs()
    grad_output = torch.randn_like(x)
    defaults = ShortConvTunedConfig.default(x.dtype)
    fwd = defaults.forward.as_tuple()
    grads = defaults.input_gradient.as_tuple(), defaults.weight_gradient.as_tuple(), False
    _forward_op(x, weight, None, None, fwd, activation="silu")
    _backward_op(x, weight, grad_output, None, None, *grads, activation="silu")
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured_output = _forward_op(x, weight, None, None, fwd, activation="silu")
        captured_gradients = _backward_op(x, weight, grad_output, None, None, *grads, activation="silu")

    graph.replay()
    first_output = captured_output.clone()
    first_gradients = tuple(gradient.clone() for gradient in captured_gradients)
    with torch.no_grad():
        x.add_(0.25)
    graph.replay()
    torch.cuda.synchronize()

    assert not torch.equal(captured_output, first_output)
    assert not torch.equal(captured_gradients[0], first_gradients[0])
    expected_output = _forward_op(x, weight, None, None, fwd, activation="silu")
    expected_gradients = _backward_op(x, weight, grad_output, None, None, *grads, activation="silu")
    torch.testing.assert_close(captured_output, expected_output, rtol=0, atol=0)
    torch.testing.assert_close(captured_gradients[0], expected_gradients[0], rtol=0, atol=0)
    torch.testing.assert_close(captured_gradients[1], expected_gradients[1], rtol=0, atol=0)


def test_short_conv_persistent_tma_input_gradient_replays_phase_wrap():
    """Carry TMA pipeline phases across worker tiles and changing graph endpoints."""
    defaults = ShortConvTunedConfig.default(torch.bfloat16, packed=True)
    input_config = defaults.input_gradient
    weight_config = defaults.weight_gradient
    device = torch.device("cuda", torch.cuda.current_device())
    channels = input_config.threads * input_config.channels_per_thread
    workers = cute_backend._persistent_tma_dx_workers(
        channels,
        input_config,
        device,
    )
    tokens = (workers + 3) * input_config.times_per_block
    x, weight = _inputs(tokens=tokens, channels=channels, width=4)
    grad_output = torch.randn_like(x)
    cu_seqlens = torch.tensor(
        [0, tokens // 4, tokens // 2, tokens, tokens],
        device="cuda",
        dtype=torch.int32,
    )
    grad_configs = (astuple(input_config), astuple(weight_config))

    def backward(*, persistent: bool):
        return _backward_op(x, weight, grad_output, cu_seqlens, None, *grad_configs, persistent, activation="silu")

    backward(persistent=True)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        persistent_dx, persistent_dw = backward(persistent=True)

    second_worker_tile = workers * input_config.times_per_block
    replay_cases = (
        (
            (workers + 1) * input_config.times_per_block - 3,
            [0, 7, second_worker_tile - 1, second_worker_tile + 5],
        ),
        (7, [0, 0, 3, 7]),
    )
    for active_tokens, prefix in replay_cases:
        with torch.no_grad():
            cu_seqlens.copy_(torch.tensor([*prefix, active_tokens], device="cuda", dtype=torch.int32))
            x[:, active_tokens:].fill_(float("nan"))
            grad_output[:, active_tokens:].zero_()
        graph.replay()
        torch.cuda.synchronize()
        static_dx, static_dw = backward(persistent=False)
        torch.testing.assert_close(
            persistent_dx[:, :active_tokens],
            static_dx[:, :active_tokens],
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(persistent_dw, static_dw, rtol=0, atol=0)


def test_short_conv_public_persistent_tma_input_gradient_matches_static():
    """Compile stateful persistent TMA dx without changing any defined result."""
    tokens, channels = 1024, 1536
    static_x, static_weight = _inputs(tokens=tokens, channels=channels, width=4)
    persistent_x = static_x.detach().clone().requires_grad_()
    persistent_weight = static_weight.detach().clone().requires_grad_()
    grad_output = torch.randn_like(static_x)
    cu_seqlens = torch.arange(0, tokens + 1, tokens // 16, device="cuda", dtype=torch.int32)
    static_state = torch.randn(
        cu_seqlens.shape[0] - 1,
        static_weight.shape[1] - 1,
        channels,
        device="cuda",
        dtype=static_x.dtype,
        requires_grad=True,
    )
    persistent_state = static_state.detach().clone().requires_grad_()

    static_output = causal_conv1d(
        static_x,
        static_weight,
        activation="silu",
        cu_seqlens=cu_seqlens,
        initial_state=static_state,
    )
    compiled = torch.compile(
        lambda x, weight, state: causal_conv1d(
            x,
            weight,
            activation="silu",
            cu_seqlens=cu_seqlens,
            initial_state=state,
            kernel_options={"backend": "warpdrive", "persistent_tma_input_gradient": True},
        ),
        fullgraph=True,
    )
    persistent_output = compiled(persistent_x, persistent_weight, persistent_state)
    static_gradients = torch.autograd.grad(
        static_output,
        (static_x, static_weight, static_state),
        grad_output,
    )
    persistent_gradients = torch.autograd.grad(
        persistent_output,
        (persistent_x, persistent_weight, persistent_state),
        grad_output,
    )
    torch.testing.assert_close(persistent_output, static_output, rtol=0, atol=0)
    for actual, expected in zip(persistent_gradients, static_gradients, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_short_conv_persistent_tma_input_gradient_validates_route():
    """Reject the explicit option when no packed TMA input-gradient route exists."""
    x, weight = _inputs(tokens=32, channels=12)
    with pytest.raises(ValueError, match="require packed cu_seqlens"):
        causal_conv1d(x, weight, kernel_options={"backend": "warpdrive", "persistent_tma_input_gradient": True})

    cu_seqlens = torch.tensor([0, 32], device="cuda", dtype=torch.int32)
    with pytest.raises(ValueError, match="require the staged input-gradient"):
        causal_conv1d(
            x,
            weight,
            cu_seqlens=cu_seqlens,
            kernel_options={"backend": "warpdrive", "persistent_tma_input_gradient": True},
        )

    if torch.cuda.get_device_capability() >= (9, 0):
        x, weight = _inputs(tokens=32, channels=512)
        options = {"backend": "warpdrive", "batch_invariant": True, "persistent_tma_input_gradient": True}
        with pytest.raises(ValueError, match="batch_invariant training does not support persistent_tma_input_gradient"):
            causal_conv1d(x, weight, cu_seqlens=cu_seqlens, kernel_options=options)
        with torch.no_grad():
            causal_conv1d(x, weight, cu_seqlens=cu_seqlens, kernel_options=options)

        # The staged route exists, but an odd row pitch cannot feed TMA in place.
        _, x = _strided_input("odd_row_pitch", (1, 32, 512), torch.bfloat16, requires_grad=True)
        weight = torch.randn(512, 4, device="cuda", dtype=x.dtype, requires_grad=True)
        output = causal_conv1d(
            x,
            weight,
            cu_seqlens=cu_seqlens,
            kernel_options={"backend": "warpdrive", "persistent_tma_input_gradient": True},
        )
        with pytest.raises(ValueError, match="16-byte aligned"):
            output.sum().backward()


@pytest.mark.parametrize(
    "tokens,channels,before,after,grad_configs",
    [
        pytest.param(
            31,
            12,
            [0, 0, 11, 27, 27],
            [0, 0, 8, 23, 23],
            ((128, 4, 10), (128, 4, 128)),
            id="portable",
        ),
        pytest.param(
            384,
            512,
            [0, 0, 3, 17, 129, 257, 301],
            [0, 1, 8, 31, 130, 250, 279],
            None,
            id="packed-default",
        ),
    ],
)
def test_short_conv_packed_stateful_cuda_graph_replays_boundaries_and_history(
    tokens, channels, before, after, grad_configs
):
    """Replay portable and staged schedules after boundary, length and history changes."""
    x, weight = _inputs(tokens=tokens, channels=channels)
    grad_output = torch.randn_like(x)
    cu_seqlens = torch.tensor(before, device="cuda", dtype=torch.int32)
    initial_state = torch.randn(len(before) - 1, weight.shape[1] - 1, channels, device="cuda", dtype=x.dtype)
    if grad_configs is None:
        defaults = ShortConvTunedConfig.default(x.dtype, packed=True)
        grad_configs = (astuple(defaults.input_gradient), astuple(defaults.weight_gradient))
    active_tokens = after[-1]

    def run():
        output = _forward_op(x, weight, cu_seqlens, initial_state, (128, 4, 16), activation="silu")
        dx, dw, dh = _backward_with_state_grad_op(
            x,
            weight,
            grad_output,
            cu_seqlens,
            initial_state,
            *grad_configs,
            False,
            activation="silu",
        )
        # Only the active prefix of output and dx is defined after replay.
        return output[:, :active_tokens], dx[:, :active_tokens], dw, dh

    run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run()
    graph.replay()
    first_dx, first_dw = captured[1].clone(), captured[2].clone()

    with torch.no_grad():
        initial_state.add_(0.25)
        cu_seqlens.copy_(cu_seqlens.new_tensor(after))
        x[:, active_tokens:].fill_(float("nan"))
        grad_output[:, active_tokens:].fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()

    assert not torch.equal(captured[1], first_dx)
    assert not torch.equal(captured[2], first_dw)
    for replayed, eager in zip(captured, run(), strict=True):
        torch.testing.assert_close(replayed, eager, rtol=0, atol=0)


def test_short_conv_identity_activation_packed_stateful():
    """Check the identity derivative through the packed stateful gradient kernels."""
    torch.manual_seed(6)
    x, weight = _inputs(width=4)
    cu_seqlens = torch.tensor([0, 2, 7, 17], device="cuda", dtype=torch.int32)
    initial_state = torch.randn(
        3, weight.shape[1] - 1, x.shape[2], device="cuda", dtype=torch.bfloat16
    ).requires_grad_()
    grad_output = torch.randn_like(x)

    actual = causal_conv1d(x, weight, cu_seqlens=cu_seqlens, initial_state=initial_state)
    expected, _ = _packed_state_reference(x, weight, cu_seqlens, initial_state, activation=None)
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)

    _assert_grad_match(actual, expected, (x, weight, initial_state), grad_output, atol=3e-1)


_ACTIVATION_GLOBAL_SCALE = 2.0


def _globally_scaled_activation(value):
    return value * _ACTIVATION_GLOBAL_SCALE


def _globally_scaled_derivative(value):
    return _ACTIVATION_GLOBAL_SCALE


def _tanh_activation(value):
    from cutlass import cute

    return cute.math.tanh(value, fastmath=True)


def _tanh_activation_derivative(value):
    from cutlass import cute

    tanh_value = cute.math.tanh(value, fastmath=True)
    return 1.0 - tanh_value * tanh_value


def test_short_conv_registered_custom_activation():
    """Fuse a user-registered CuTeDSL activation and validate both gradients."""
    activations.register_activation("tanh", _tanh_activation, _tanh_activation_derivative)
    torch.manual_seed(7)
    x, weight = _inputs()
    grad_output = torch.randn_like(x)

    actual = causal_conv1d(x, weight, activation="tanh")
    expected = torch.tanh(_plain_conv_reference(x, weight))
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)

    _assert_grad_match(actual, expected, (x, weight), grad_output)


def test_short_conv_batch_invariant_rejects_custom_activations(paged_short_conv_inputs):
    activations.register_activation("tanh", _tanh_activation, _tanh_activation_derivative)
    x, weight, state, slots = paged_short_conv_inputs()
    kwargs = {"activation": "tanh", "kernel_options": {"batch_invariant": True}}
    with pytest.raises(ValueError, match="batch_invariant requires a built-in activation"):
        causal_conv1d(x[None], weight, **kwargs)
    with pytest.raises(ValueError, match="batch_invariant requires a built-in activation"):
        paged_causal_conv1d(x[:, None], weight, state, slots, **kwargs)
    with pytest.raises(ValueError, match="batch_invariant requires a built-in activation"):
        causal_conv1d_decode(x, weight, state, state_indices=slots, **kwargs)
    offsets = torch.arange(x.shape[0] + 1, device="cuda", dtype=torch.int32)
    spec_decode = SpecDecodeCheckpoints(offsets, slots[:, None])
    with pytest.raises(ValueError, match="batch_invariant requires a built-in activation"):
        causal_conv1d_decode(x, weight, state, state_indices=slots, spec_decode=spec_decode, **kwargs)


def _make_scaled(scale: float):
    def scaled_activation(value):
        return value * scale

    def scaled_derivative(value):
        return scale

    return scaled_activation, scaled_derivative


def test_short_conv_activation_registration_contract():
    """Reject unknown names, invalid names, and silent re-registration."""
    x, weight = _inputs()
    with pytest.raises(ValueError, match="unknown activation"):
        causal_conv1d(x, weight, activation="missing")
    with pytest.raises(ValueError, match="nonempty string"):
        activations.register_activation("", _tanh_activation, _tanh_activation_derivative)
    # Distinct function objects with identical sources may reuse a name; different
    # sources must not, so a stale cached kernel can never be served silently.
    equivalent_forward = FunctionType(_tanh_activation.__code__, _tanh_activation.__globals__)
    equivalent_derivative = FunctionType(_tanh_activation_derivative.__code__, _tanh_activation_derivative.__globals__)
    activations.register_activation("tanh-contract", _tanh_activation, _tanh_activation_derivative)
    activations.register_activation("tanh-contract", equivalent_forward, equivalent_derivative)
    # The no-op keeps the original, importable callables in the registry.
    assert activations._ACTIVATIONS["tanh-contract"].forward is _tanh_activation
    # Closure re-registration is a no-op only for equal captured values.
    activations.register_activation("scaled-contract", *_make_scaled(2.0))
    activations.register_activation("scaled-contract", *_make_scaled(2.0))
    with pytest.raises(ValueError, match="different implementation"):
        activations.register_activation("scaled-contract", *_make_scaled(3.0))
    # Functions without retrievable source have no stable cache identity.
    namespace: dict = {}
    exec("def sourceless(value):\n    return value", namespace)  # noqa: S102 -- sourceless fixture
    with pytest.raises(ValueError, match="no stable cache identity"):
        activations.register_activation("sourceless", namespace["sourceless"], namespace["sourceless"])
    with pytest.raises(ValueError, match="different implementation"):
        activations.register_activation("tanh-contract", activations._silu, activations._silu_derivative)


def test_short_conv_runtime_keys_distinguish_static_choices():
    config = ShortConvConfig(128, 4, 1)
    dtype = cute_backend.SHORT_CONV_DTYPES[torch.bfloat16]
    choices = (
        config,
        replace(config, times_per_block=True),
        dtype,
        dtype._replace(name="other"),
        dtype._replace(cute_type=cute_backend.SHORT_CONV_DTYPES[torch.float16].cute_type),
        activations.resolve_activation("silu"),
        activations.resolve_activation(None),
    )
    assert_runtime_keys_consistent(choices)


@torch.inference_mode()
def test_warm_short_conv_skips_canonical_keys(monkeypatch):
    x, weight = _inputs(tokens=4, channels=512)
    state = x.new_zeros(4, 3, 512)
    slots = torch.arange(4, dtype=torch.int32, device=x.device)
    offsets = torch.arange(5, dtype=torch.int32, device=x.device)
    options = {"backend": "warpdrive"}

    def launch():
        causal_conv1d_decode(x[0], weight, state, state_indices=slots, activation="silu", kernel_options=options)
        paged_causal_conv1d(x, weight, state, slots, cu_seqlens=offsets, activation="silu", kernel_options=options)
        causal_conv1d(x, weight, cu_seqlens=offsets, activation="silu", kernel_options=options | {"autotune": False})

    launch()
    forbid_canonical_keys(monkeypatch)
    launch()


def test_short_conv_closure_activations_key_on_captured_values():
    """Two factory instances with different captures compile different kernels."""
    activations.register_activation("scaled-two", *_make_scaled(2.0))
    activations.register_activation("scaled-three", *_make_scaled(3.0))
    torch.manual_seed(9)
    x, weight = _inputs(channels=6, width=3)
    grad_output = torch.randn_like(x)

    doubled = causal_conv1d(x, weight, activation="scaled-two")
    tripled = causal_conv1d(x, weight, activation="scaled-three")
    expected = _plain_conv_reference(x, weight)
    torch.testing.assert_close(doubled, expected * 2.0, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(tripled, expected * 3.0, rtol=2e-2, atol=2e-2)

    _assert_grad_match(doubled, expected * 2.0, (x, weight), grad_output)


def test_short_conv_global_mutation_recompiles():
    """Mutating a referenced module global must recompile, not reuse stale kernels."""
    module = sys.modules[__name__]
    activations.register_activation("global-scaled", _globally_scaled_activation, _globally_scaled_derivative)
    torch.manual_seed(10)
    x, weight = _inputs(channels=6, width=3)
    expected = _plain_conv_reference(x, weight)

    original = module._ACTIVATION_GLOBAL_SCALE
    try:
        doubled = causal_conv1d(x, weight, activation="global-scaled")
        torch.testing.assert_close(doubled, expected * original, rtol=2e-2, atol=2e-2)
        module._ACTIVATION_GLOBAL_SCALE = original + 1.0
        rescaled = causal_conv1d(x, weight, activation="global-scaled")
        torch.testing.assert_close(rescaled, expected * (original + 1.0), rtol=2e-2, atol=2e-2)
    finally:
        module._ACTIVATION_GLOBAL_SCALE = original


def test_tune_compiles_serially_for_script_defined_activations(monkeypatch):
    """__main__ and closure callables cannot cross the compiler-process boundary."""
    captured = []

    def fake_tune(configs, compile_fn, launch, *, compile_call=None, parallel_compile=True):
        captured.append(parallel_compile)
        return next(iter(configs))

    monkeypatch.setattr(cute_backend, "tune", fake_tune)
    script_forward = FunctionType(_tanh_activation.__code__, _tanh_activation.__globals__)
    script_derivative = FunctionType(_tanh_activation_derivative.__code__, _tanh_activation_derivative.__globals__)
    script_forward.__module__ = script_derivative.__module__ = "__main__"
    activations.register_activation("script-scoped", script_forward, script_derivative)

    x, weight = _inputs(channels=6, width=3)
    config = ShortConvConfig(128, 2, 8)
    selected = tune_causal_conv1d(
        x,
        weight,
        torch.randn_like(x),
        activation="script-scoped",
        forward_configs=(config,),
        input_grad_configs=(config,),
        weight_grad_configs=(config,),
    )
    assert selected == ShortConvTunedConfig(config, config, config)
    assert captured == [False, False, False]

    captured.clear()
    activations.register_activation("closure-scoped", *_make_scaled(4.0))
    tune_causal_conv1d(
        x,
        weight,
        torch.randn_like(x),
        activation="closure-scoped",
        forward_configs=(config,),
        input_grad_configs=(config,),
        weight_grad_configs=(config,),
    )
    assert captured == [False, False, False]


def _defaulted_activation(value, options={"scale": 2.0}):  # noqa: B006 -- mutable default fixture
    return value * options["scale"]


def test_function_cache_key_covers_defaults_and_nested_functions():
    """Pin the key surface: mutable defaults change keys; nested fns stay serial."""
    from attn_gym.warpdrive.cache import function_cache_key

    before = function_cache_key(_defaulted_activation)
    _defaulted_activation.__defaults__[0]["scale"] = 3.0
    try:
        assert function_cache_key(_defaulted_activation) != before
    finally:
        _defaulted_activation.__defaults__[0]["scale"] = 2.0

    def nested_activation(value, scale=2.0):
        return value * scale

    # No closure, real module, but <locals>: must not claim process crossing.
    activation = activations.Activation("nested", nested_activation, nested_activation)
    assert not activation.crosses_process_boundary


@pytest.mark.parametrize(
    ("dtype", "rtol", "atol"),
    [(torch.float16, 2e-2, 2e-2), (torch.bfloat16, 2e-2, 2e-2), (torch.float32, 2e-5, 2e-5)],
)
def test_short_conv_decode_supported_dtypes(dtype: torch.dtype, rtol: float, atol: float):
    """Specialize storage while retaining FP32 convolution accumulation."""
    torch.manual_seed(5)
    x, weight = _inputs(tokens=9, channels=12, width=4, batch=2, dtype=dtype)
    _assert_conv_matches(_decode_conv, x, weight, rtol=rtol, atol=atol)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    ("channels", "width", "options", "activation"),
    [
        (132, 4, None, None),  # Preserve the default four-channel ownership too.
        (133, 4, None, None),
        (134, 5, {"backend": "warpdrive", "forward_config": ShortConvConfig(64, 2, 8)}, "silu"),
    ],
)
def test_short_conv_decode_fresh_history(dtype, channels, width, options, activation):
    """Fresh rows must not read finite or NaN history, even beside resumed/null rows."""
    torch.manual_seed(109)
    x = torch.randn(5, channels, device="cuda", dtype=dtype)
    weight = torch.randn(channels, width, device="cuda", dtype=dtype)
    slots = torch.tensor((4, 2, 5, 0, -1), device="cuda", dtype=torch.int32)
    mask = torch.tensor((False, True, False, False, True), device="cuda")
    elements = (width - 1) * channels
    storage = torch.randn(7, elements + 3, device="cuda", dtype=dtype)
    state = storage[:, :elements].view(7, width - 1, channels)
    storage[:, elements:].fill_(123)
    kwargs = {"state_indices": slots, "kernel_options": options, "activation": activation}

    for poison in (91.0, float("nan")):
        state[0] = poison
        state[4] = poison
        state[5] = poison
        history, expected_state = _decode_history_reference(x, state, slots, mask)
        expected_storage = storage.clone()
        expected_storage[:, :elements].view_as(state).copy_(expected_state)
        clean_state = state.clone()
        clean_state[4].zero_()
        clean_state[5].zero_()
        expected = causal_conv1d_decode(x, weight, clean_state, **kwargs)
        actual = causal_conv1d_decode(x, weight, state, has_initial_state=mask, **kwargs)

        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(storage, expected_storage, rtol=0, atol=0, equal_nan=True)
        _assert_one_token_accuracy(actual, history, weight, activation)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_short_conv_decode_fresh_implicit_slot_zero(dtype):
    """Implicit slot zero is live, unlike the paged null slot, even when fresh."""
    torch.manual_seed(110)
    x = torch.randn(2, 5, device="cuda", dtype=dtype)
    weight = torch.randn(5, 2, device="cuda", dtype=dtype)
    state = torch.randn(2, 1, 5, device="cuda", dtype=dtype)
    state[0].fill_(float("nan"))
    mask = torch.tensor((False, True), device="cuda")
    history, expected_state = _decode_history_reference(x, state, None, mask)
    options: ShortConvDecodeKernelOptions = {"backend": "warpdrive", "forward_config": ShortConvConfig(32, 1, 1)}
    actual = causal_conv1d_decode(x, weight, state, has_initial_state=mask, kernel_options=options)
    expected = _plain_conv_reference(history.double(), weight.double())[:, -1]
    torch.testing.assert_close(actual.double(), expected, rtol=torch.finfo(dtype).eps, atol=2e-6)
    torch.testing.assert_close(state, expected_state, rtol=0, atol=0)

    # An all-true mask is exactly the default None behavior, including slot zero.
    default_state = state.clone()
    expected = causal_conv1d_decode(x, weight, default_state, kernel_options=options)
    mask.fill_(True)
    actual = causal_conv1d_decode(x, weight, state, has_initial_state=mask, kernel_options=options)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(state, default_state, rtol=0, atol=0)


@pytest.mark.parametrize("channels", [5, 6])
def test_short_conv_decode_supports_any_positive_channel_count(channels: int):
    """Select a compatible channel width without requiring an explicit config."""
    torch.manual_seed(1)
    x, weight = _inputs(tokens=19, channels=channels)
    _assert_conv_matches(_decode_conv, x, weight)


def test_short_conv_decode_accepts_misaligned_contiguous_storage():
    """Read off-boundary views through the general signature."""
    x, weight = _misaligned_inputs()
    _assert_conv_matches(_decode_conv, x, weight)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("layout", ["row_pitch", "odd_row_pitch", "misaligned", "expanded_tokens"])
def test_short_conv_decode_reads_strided_input_in_place(
    monkeypatch, paged_short_conv_inputs, dtype: torch.dtype, layout: str
):
    """Decode channel-contiguous rows in place, bitwise equal to their contiguous copy.

    Row-pitched and expanded rows keep the vector signature; odd pitches and misaligned
    storage take the general one.
    """
    _, weight, state, slots = paged_short_conv_inputs(channels=64, dtype=dtype)
    _, x = _strided_input(layout, (slots.shape[0], 64), dtype)
    expected_state = state.clone()
    expected = causal_conv1d_decode(
        x.clone(memory_format=torch.contiguous_format),
        weight,
        expected_state,
        state_indices=slots,
    )
    launches = _record_input_launches(monkeypatch, cute_backend._compile_decode)
    actual = causal_conv1d_decode(x, weight, state, state_indices=slots)

    assert actual.is_contiguous()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(state, expected_state, rtol=0, atol=0)
    _assert_input_launches(launches, x, general=layout in ("odd_row_pitch", "misaligned"))


def test_short_conv_decode_registered_custom_activation():
    """Fuse a user-registered CuTeDSL activation into the one-token step."""
    activations.register_activation("tanh", _tanh_activation, _tanh_activation_derivative)
    torch.manual_seed(7)
    x, weight = _inputs()
    actual = _decode_conv(x, weight, "tanh")
    expected = torch.tanh(_plain_conv_reference(x, weight))
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("packed", [False, True])
def test_paged_short_conv_prefill_matches_gather_scatter(
    packed: bool,
    dtype: torch.dtype,
):
    """Read and advance selected slots without compact caller-side state copies."""
    torch.manual_seed(101)
    channels, width = 12, 4
    if packed:
        lengths = (5, 16, 19)
        offsets = torch.tensor((0, 5, 21, 40), device="cuda", dtype=torch.int32)
        x = torch.randn(1, sum(lengths), channels, device="cuda", dtype=dtype)
        state_indices = torch.tensor((4, 2, 5), device="cuda", dtype=torch.int32)
    else:
        offsets = None
        x = torch.randn(3, 5, channels, device="cuda", dtype=dtype)
        state_indices = torch.tensor((4, 0, 5), device="cuda", dtype=torch.int32)
    weight = torch.randn(channels, width, device="cuda", dtype=x.dtype)
    has_initial_state = torch.tensor((False, True, False), device="cuda")
    state = torch.randn(7, width - 1, channels, device="cuda", dtype=x.dtype)
    expected_output, expected_state = _paged_prefill_reference(
        x,
        weight,
        state,
        state_indices,
        has_initial_state,
        offsets,
    )

    with torch.no_grad():
        actual = paged_causal_conv1d(
            x,
            weight,
            state,
            state_indices,
            activation="silu",
            cu_seqlens=offsets,
            has_initial_state=has_initial_state,
        )

    torch.testing.assert_close(actual, expected_output, rtol=0, atol=0)
    torch.testing.assert_close(state, expected_state, rtol=0, atol=0)


def _check_paged_prefill_layout(lengths: list[int], width: int, times_per_block: int, dtype: torch.dtype):
    """Run the fused paged prefill over packed ``lengths`` with dead, padding and fresh slots,
    at a capacity equal to the active endpoint and one past a further tile, and require the
    compact path's bits for the active outputs and every slot."""
    channels = 24
    config = ShortConvConfig(32, 4, times_per_block)
    sequences = len(lengths)
    offsets = F.pad(torch.tensor(lengths, device="cuda").cumsum(0), (1, 0)).to(torch.int32)
    active = int(offsets[-1])
    order = torch.arange(sequences, device="cuda")
    state_indices = ((torch.randperm(sequences, device="cuda") + 1) * (order % 7 != 5)).to(torch.int32)
    state_indices[order % 11 == 4] = -1
    has_initial_state = order % 3 != 1
    weight = torch.randn(channels, width, device="cuda", dtype=dtype)
    for capacity in (max(active, 1), active + times_per_block + 1):
        x = torch.randn(1, capacity, channels, device="cuda", dtype=dtype)
        state = torch.randn(sequences + 2, width - 1, channels, device="cuda", dtype=dtype)
        expected_output, expected_state = _paged_prefill_reference(
            x, weight, state, state_indices, has_initial_state, offsets, config
        )
        with torch.no_grad():
            actual = cute_backend._launch_paged_forward(
                x, weight, state, state_indices, has_initial_state, offsets, config, activation="silu"
            )
        torch.testing.assert_close(actual[:, :active], expected_output[:, :active], rtol=0, atol=0)
        torch.testing.assert_close(state, expected_state, rtol=0, atol=0)


# Tile ownership does not depend on the dtype: alternate it so that every tile size and width runs both.
@pytest.mark.parametrize(
    ("times_per_block", "width", "dtype"),
    [
        (times_per_block, width, (torch.bfloat16, torch.float32)[(row + column) % 2])
        for row, times_per_block in enumerate((1, 4, 8, 16))
        for column, width in enumerate((2, 4, 5))
    ],
)
def test_paged_short_conv_prefill_owns_sequences_at_every_tile_offset(times_per_block: int, width: int, dtype):
    """Start sequences at every offset of a time tile, so early outputs of sequences starting in
    the last W - 2 positions spill into the next tile, and end with empty sequences at a tile
    boundary both before and at the capacity (NOTE [Fused paged history advance])."""
    torch.manual_seed(141)
    period = times_per_block + width + 1
    lengths = [(7 * index + 3) % period for index in range(4 * period)]
    lengths[-1] += -sum(lengths) % times_per_block  # The active endpoint is a tile boundary.
    lengths += [1] * (2 * times_per_block)  # Reach the offsets the pattern above misses.
    _check_paged_prefill_layout([*lengths, 0, 0], width, times_per_block, dtype)


class _SlowOddTiles(CausalConv1dPagedForward):
    """Paged prefill whose odd time tiles start long after the even ones finish."""

    @cute.jit
    def run_item(self, params, thread_idx: Int32, item):
        time_block, channel_block, batch = item
        zero = Int32(0)
        if time_block % 2 == 1:
            for _ in range(20000):
                zero = Int32(params.cu_seqlens[zero])  # cu_seqlens[0] is 0; each load waits for the last
        CausalConv1dPagedForward.run_item(self, params, thread_idx, (time_block + zero, channel_block, batch))


def test_paged_short_conv_prefill_does_not_race_the_history_advance(monkeypatch):
    """A tile that computed another tile's early outputs would read history that tile overwrites.
    At normal speed it reads first and gets the right bits, so delay the odd tiles."""
    # Skip the disk cache: its key does not cover edits to a kernel class defined in a test.
    compile_slow = functools.cache(cute_backend._compile_paged_forward.__wrapped__)
    monkeypatch.setattr(cute_backend, "CausalConv1dPagedForward", _SlowOddTiles)
    monkeypatch.setattr(cute_backend, "_compile_paged_forward", compile_slow)
    torch.manual_seed(163)
    # The third sequence resumes a history and starts on the last token of an even tile.
    _check_paged_prefill_layout([6, 1, 5], 4, 4, torch.bfloat16)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("times_per_block", [1, 4, 8])
def test_paged_short_conv_prefill_advances_padded_empty_sequences(times_per_block: int, dtype: torch.dtype):
    """Runs of empty sequences longer than two empty-sequence items, at the start, inside a tile,
    at a tile boundary, at a ragged active endpoint and at the capacity, plus an all-empty
    prefill: each slot advances exactly once, a fresh one to zeros (NOTE [Fused paged history
    advance])."""
    torch.manual_seed(157)
    padding = [0] * (2 * EMPTY_SEQUENCES_PER_ITEM + 3)
    # Starts at 0, a mid-tile empty run at token 1, the tile boundary times_per_block, then the endpoint.
    _check_paged_prefill_layout(
        padding + [1] + padding + [times_per_block - 1] + padding + [3] + padding, 4, times_per_block, dtype
    )
    _check_paged_prefill_layout(padding, 4, times_per_block, dtype)


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("tokens", [64, 8256])
def test_paged_short_conv_prefill_default_schedules_match_gather_scatter(tokens: int, packed: bool):
    """Both default 16-bit schedules, chosen by capacity, including the register-capped large
    one, match the compact path running the same schedule."""
    torch.manual_seed(151)
    channels, width = 256, 4
    if packed:
        lengths = (1, tokens // 2 - 1, tokens // 2 - 3, 0, 3)
        offsets = F.pad(torch.tensor(lengths, device="cuda").cumsum(0), (1, 0)).to(torch.int32)
        x = torch.randn(1, tokens, channels, device="cuda", dtype=torch.bfloat16)
    else:
        offsets = None
        x = torch.randn(5, tokens // 5 + 1, channels, device="cuda", dtype=torch.bfloat16)
    state_indices = torch.tensor((3, 0, 6, 2, 5), device="cuda", dtype=torch.int32)
    has_initial_state = torch.tensor((True, True, False, True, False), device="cuda")
    weight = torch.randn(channels, width, device="cuda", dtype=x.dtype)
    state = torch.randn(8, width - 1, channels, device="cuda", dtype=x.dtype)
    config = cute_backend._default_paged_config(x, packed=packed)
    assert (config.times_per_block == 8) == (x.numel() > 1 << 21)
    expected_output, expected_state = _paged_prefill_reference(
        x, weight, state, state_indices, has_initial_state, offsets, config
    )

    with torch.no_grad():
        actual = paged_causal_conv1d(
            x,
            weight,
            state,
            state_indices,
            activation="silu",
            cu_seqlens=offsets,
            has_initial_state=has_initial_state,
        )

    torch.testing.assert_close(actual, expected_output, rtol=0, atol=0)
    torch.testing.assert_close(state, expected_state, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("activation", [None, "silu"])
def test_paged_short_conv_one_token_matches_decode(dtype: torch.dtype, activation: str | None):
    """Match decode numerically, not bitwise, while advancing exactly the same slots."""
    torch.manual_seed(111)
    channels, width = 12, 4
    x = torch.randn(5, channels, device="cuda", dtype=dtype)
    weight = torch.randn(channels, width, device="cuda", dtype=dtype)
    slots = torch.tensor((4, 2, 5, 0, -1), device="cuda", dtype=torch.int32)
    fresh_mask = torch.tensor((False, True, False, False, True), device="cuda")
    offsets = torch.arange(x.shape[0] + 1, device="cuda", dtype=torch.int32)
    # Both paths accumulate in FP32 but may use different reduction/FMA ordering.
    relative_budget = _one_token_relative_budget(weight, activation)

    with torch.no_grad():
        for mask in (None, fresh_mask):
            state = torch.randn(7, width - 1, channels, device="cuda", dtype=dtype)
            state[0].fill_(float("nan"))
            x[3:].fill_(float("nan"))
            if mask is not None:
                state[4].fill_(float("nan"))
                state[5].fill_(91)
            history, expected_state = _decode_history_reference(x, state, slots, mask)
            decode_state = state.clone()
            decoded = causal_conv1d_decode(
                x,
                weight,
                decode_state,
                activation=activation,
                state_indices=slots,
                has_initial_state=mask,
            )
            torch.testing.assert_close(decode_state, expected_state, rtol=0, atol=0, equal_nan=True)

            for packed in (False, True):
                paged_state = state.clone()
                actual = paged_causal_conv1d(
                    x.unsqueeze(0) if packed else x.unsqueeze(1),
                    weight,
                    paged_state,
                    slots,
                    activation=activation,
                    cu_seqlens=offsets if packed else None,
                    has_initial_state=mask,
                ).reshape_as(x)
                torch.testing.assert_close(actual, decoded, rtol=2 * relative_budget, atol=2 * relative_budget)
                _assert_one_token_accuracy(actual, history, weight, activation)
                torch.testing.assert_close(actual[3:], torch.zeros_like(actual[3:]), rtol=0, atol=0)
                torch.testing.assert_close(paged_state, expected_state, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize(
    "batches,tokens,channels,expected",
    [(32767, 65536, 1, False), (32768, 65536, 1, True), (32767, 65536, 2, True)],
)
def test_paged_short_conv_flattened_row_extent_abi(batches, tokens, channels, expected):
    """The dynamic row count must fit even when its last valid offset still fits int32."""
    x = torch.empty(batches, tokens, channels, device="meta", dtype=torch.bfloat16)
    assert cute_backend._needs_int64(x, torch.empty_like(x)) is expected


@pytest.mark.parametrize("packed", [False, True])
def test_paged_short_conv_prefill_forced_int64_matches_default(monkeypatch, packed):
    """Widen paged input addresses without changing output or state mutation."""
    torch.manual_seed(107)
    channels, width = 12, 4
    offsets = torch.tensor((0, 2, 7), device="cuda", dtype=torch.int32) if packed else None
    x = torch.randn(1 if packed else 2, 7, channels, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(channels, width, device="cuda", dtype=x.dtype)
    state_indices = torch.tensor((4, 2), device="cuda", dtype=torch.int32)
    initial_state = torch.randn(6, width - 1, channels, device="cuda", dtype=x.dtype)

    expected_state = initial_state.clone()
    actual_state = initial_state.clone()
    with torch.no_grad():
        expected = paged_causal_conv1d(
            x,
            weight,
            expected_state,
            state_indices,
            activation="silu",
            cu_seqlens=offsets,
        )
        monkeypatch.setattr(cute_backend, "requires_int64_abi", lambda *tensors: True)
        actual = paged_causal_conv1d(
            x,
            weight,
            actual_state,
            state_indices,
            activation="silu",
            cu_seqlens=offsets,
        )

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(actual_state, expected_state, rtol=0, atol=0)


@pytest.mark.parametrize("force_int64", [False, True])
@pytest.mark.parametrize(
    ("layout", "packed"),
    [
        ("row_pitch", True),
        ("odd_row_pitch", True),
        ("misaligned", True),
        ("expanded_tokens", True),
        ("row_pitch", False),
        ("odd_row_pitch", False),
        ("batch_gap", False),
        ("permuted", False),
        ("expanded_batch", False),
        ("expanded_tokens", False),
    ],
)
def test_paged_short_conv_prefill_reads_strided_input_in_place(
    monkeypatch, layout: str, packed: bool, force_int64: bool
):
    """Prefill channel-contiguous views in place, bitwise equal to their contiguous copy.

    The fused kernel receives the view's storage and batch/token strides; odd row pitches and
    misaligned storage take the general signature.
    """
    torch.manual_seed(108)
    channels, width = 12, 4
    offsets = torch.tensor((0, 5, 21, 40), device="cuda", dtype=torch.int32) if packed else None
    batches, tokens = (1, 40) if packed else (3, 5)
    _, x = _strided_input(layout, (batches, tokens, channels), torch.bfloat16)
    weight = torch.randn(channels, width, device="cuda", dtype=x.dtype)
    state_indices = torch.tensor((4, 2, 5), device="cuda", dtype=torch.int32)
    has_initial_state = torch.tensor((False, True, False), device="cuda")
    initial_state = torch.randn(7, width - 1, channels, device="cuda", dtype=x.dtype)
    if force_int64:
        monkeypatch.setattr(cute_backend, "requires_int64_abi", lambda *tensors: True)

    def run(x, state):
        return paged_causal_conv1d(
            x,
            weight,
            state,
            state_indices,
            activation="silu",
            cu_seqlens=offsets,
            has_initial_state=has_initial_state,
        )

    expected_state = initial_state.clone()
    actual_state = initial_state.clone()
    with torch.no_grad():
        expected = run(x.clone(memory_format=torch.contiguous_format), expected_state)
        launches = _record_input_launches(monkeypatch, cute_backend._compile_paged_forward)
        actual = run(x, actual_state)

    assert actual.is_contiguous()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(actual_state, expected_state, rtol=0, atol=0)
    _assert_input_launches(launches, x, general=layout in ("odd_row_pitch", "misaligned"))


def test_paged_short_conv_prefill_handles_null_routes_and_strided_slots():
    """Leave null routes and page padding untouched while advancing live slots."""
    torch.manual_seed(102)
    channels, width = 12, 4
    offsets = torch.tensor((0, 2, 5, 6), device="cuda", dtype=torch.int32)
    x = torch.randn(1, 6, channels, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(channels, width, device="cuda", dtype=x.dtype)
    state_indices = torch.tensor((3, 0, -1), device="cuda", dtype=torch.int32)
    has_initial_state = torch.tensor((True, False, False), device="cuda")
    state_elements = (width - 1) * channels
    storage = torch.randn(6, state_elements + 8, device="cuda", dtype=x.dtype)
    state = storage[:, :state_elements].view(6, width - 1, channels)
    expected_output, expected_state = _paged_prefill_reference(
        x,
        weight,
        state,
        state_indices,
        has_initial_state,
        offsets,
    )
    expected_storage = storage.clone()
    expected_storage[:, :state_elements].view_as(state).copy_(expected_state)

    with torch.no_grad():
        actual = paged_causal_conv1d(
            x,
            weight,
            state,
            state_indices,
            activation="silu",
            cu_seqlens=offsets,
            has_initial_state=has_initial_state,
        )

    torch.testing.assert_close(actual, expected_output, rtol=0, atol=0)
    torch.testing.assert_close(storage, expected_storage, rtol=0, atol=0)


def test_paged_short_conv_prefill_all_empty_fresh_and_resumed_slots():
    """Clear fresh empty slots while preserving resumed empty histories."""
    torch.manual_seed(106)
    channels, width = 12, 4
    x = torch.randn(1, 4, channels, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(channels, width, device="cuda", dtype=x.dtype)
    state = torch.randn(6, width - 1, channels, device="cuda", dtype=x.dtype)
    original = state.clone()
    state_indices = torch.tensor((4, 2), device="cuda", dtype=torch.int32)
    has_initial_state = torch.tensor((False, True), device="cuda")
    offsets = torch.tensor((0, 0, 0), device="cuda", dtype=torch.int32)

    with torch.no_grad():
        paged_causal_conv1d(
            x,
            weight,
            state,
            state_indices,
            activation="silu",
            cu_seqlens=offsets,
            has_initial_state=has_initial_state,
        )

    torch.testing.assert_close(state[4], torch.zeros_like(state[4]), rtol=0, atol=0)
    torch.testing.assert_close(state[2], original[2], rtol=0, atol=0)
    torch.testing.assert_close(state[[0, 1, 3, 5]], original[[0, 1, 3, 5]], rtol=0, atol=0)


def test_paged_short_conv_prefill_continues_in_decode():
    """Share one paged history pool directly between prefill and one-token decode."""
    torch.manual_seed(103)
    channels, width = 12, 4
    offsets = torch.tensor((0, 2, 7), device="cuda", dtype=torch.int32)
    x = torch.randn(1, 7, channels, device="cuda", dtype=torch.bfloat16)
    next_token = torch.randn(2, channels, device="cuda", dtype=x.dtype)
    weight = torch.randn(channels, width, device="cuda", dtype=x.dtype)
    state_indices = torch.tensor((4, 2), device="cuda", dtype=torch.int32)
    has_initial_state = torch.tensor((False, True), device="cuda")
    state = torch.randn(6, width - 1, channels, device="cuda", dtype=x.dtype)
    _expected_prefill, expected_state = _paged_prefill_reference(
        x,
        weight,
        state,
        state_indices,
        has_initial_state,
        offsets,
    )

    with torch.no_grad():
        expected_decode = causal_conv1d_decode(
            next_token,
            weight,
            expected_state,
            activation="silu",
            state_indices=state_indices,
        )
        paged_causal_conv1d(
            x,
            weight,
            state,
            state_indices,
            activation="silu",
            cu_seqlens=offsets,
            has_initial_state=has_initial_state,
        )
        actual_decode = causal_conv1d_decode(
            next_token,
            weight,
            state,
            activation="silu",
            state_indices=state_indices,
        )

    torch.testing.assert_close(actual_decode, expected_decode, rtol=0, atol=0)
    torch.testing.assert_close(state, expected_state, rtol=0, atol=0)


def test_paged_short_conv_prefill_fullgraph_and_registration():
    """Keep paged mutation opaque under opcheck and strict graph capture."""
    torch.manual_seed(104)
    channels, width = 6, 4
    offsets = torch.tensor((0, 2, 7), device="cuda", dtype=torch.int32)
    x = torch.randn(1, 7, channels, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(channels, width, device="cuda", dtype=x.dtype)
    state_indices = torch.tensor((4, 2), device="cuda", dtype=torch.int32)
    has_initial_state = torch.tensor((True, False), device="cuda")
    initial_state = torch.randn(6, width - 1, channels, device="cuda", dtype=x.dtype)
    torch.library.opcheck(
        _paged_forward_op,
        (x, weight, initial_state.clone(), state_indices, has_initial_state, offsets),
    )
    dense_x = torch.randn(2, 5, channels, device="cuda", dtype=x.dtype)
    torch.library.opcheck(
        _paged_forward_op,
        (dense_x, weight, initial_state.clone(), state_indices, None, None),
    )
    strided_x = torch.randn(2, 5, channels + 2, device="cuda", dtype=x.dtype)[..., :channels]
    torch.library.opcheck(
        _paged_forward_op,
        (strided_x, weight, initial_state.clone(), state_indices, None, None),
    )

    def run(state):
        return paged_causal_conv1d(
            x,
            weight,
            state,
            state_indices,
            activation="silu",
            cu_seqlens=offsets,
            has_initial_state=has_initial_state,
        )

    expected_state = initial_state.clone()
    actual_state = initial_state.clone()
    with torch.no_grad():
        expected = run(expected_state)
        actual = torch.compile(run, fullgraph=True)(actual_state)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(actual_state, expected_state, rtol=0, atol=0)


def test_paged_short_conv_prefill_dynamic_dense_tokens():
    """Reuse one strict graph across dense token counts without recompilation."""
    torch.manual_seed(108)
    channels, width = 12, 4
    weight = torch.randn(channels, width, device="cuda", dtype=torch.bfloat16)
    state_indices = torch.tensor((4, 2), device="cuda", dtype=torch.int32)

    def run(x, state):
        return paged_causal_conv1d(x, weight, state, state_indices, activation="silu")

    compiled = torch.compile(run, fullgraph=True, dynamic=True)
    with torch._dynamo.config.patch(error_on_recompile=True), torch.no_grad():
        for tokens in (5, 9):
            x = torch.randn(2, tokens, channels, device="cuda", dtype=weight.dtype)
            initial_state = torch.randn(6, width - 1, channels, device="cuda", dtype=weight.dtype)
            expected_state = initial_state.clone()
            actual_state = initial_state.clone()
            expected_output, expected_state = _paged_prefill_reference(
                x,
                weight,
                expected_state,
                state_indices,
                None,
                None,
            )
            actual_output = compiled(x, actual_state)
            torch.testing.assert_close(actual_output, expected_output, rtol=0, atol=0)
            torch.testing.assert_close(actual_state, expected_state, rtol=0, atol=0)


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("with_mask", [False, True])
def test_paged_short_conv_prefill_reuses_jit_cache(packed: bool, with_mask: bool):
    """Bind B/T/N and routing at launch without creating another compiled specialization."""
    torch.manual_seed(112)
    channels, width = 12, 4
    weight = torch.randn(channels, width, device="cuda", dtype=torch.bfloat16)
    compile_fn = cute_backend._compile_paged_forward
    compile_fn.cache_clear()

    if packed:
        cases = (
            (1, 9, (0, 7)),
            (1, 15, (0, 7)),
            (1, 15, (0, 0, 3, 12)),
            (1, 15, (0, 5, 5, 8)),
            (1, 33, (0, 5, 5, 33)),
            (1, 33, (0, 0, 0, 0)),
        )
    else:
        cases = (
            (2, 5, None),
            (3, 5, None),
            (3, 9, None),
            (5, 3, None),
            (3, 33, None),
            (2, 5, None),
        )

    with torch.no_grad():
        for call, (batch, tokens, boundaries) in enumerate(cases):
            sequences = batch if boundaries is None else len(boundaries) - 1
            active_tokens = tokens if boundaries is None else boundaries[-1]
            offsets = None if boundaries is None else torch.tensor(boundaries, device="cuda", dtype=torch.int32)
            routes = (4, 2, 0, -1, 5) if call % 2 == 0 else (5, 1, -1, 0, 4)
            state_indices = torch.tensor(routes[:sequences], device="cuda", dtype=torch.int32)
            mask = torch.arange(sequences, device="cuda") % 2 == 1 if with_mask else None
            x = torch.randn(batch, tokens, channels, device="cuda", dtype=weight.dtype)
            x[:, active_tokens:].fill_(float("nan") if call % 2 == 0 else 91)
            state = torch.randn(7, width - 1, channels, device="cuda", dtype=weight.dtype)
            expected_output, expected_state = _paged_prefill_reference(x, weight, state, state_indices, mask, offsets)
            actual = paged_causal_conv1d(
                x,
                weight,
                state,
                state_indices,
                activation="silu",
                cu_seqlens=offsets,
                has_initial_state=mask,
            )
            # Packed output beyond the active endpoint is deliberately undefined.
            torch.testing.assert_close(actual[:, :active_tokens], expected_output[:, :active_tokens], rtol=0, atol=0)
            torch.testing.assert_close(state, expected_state, rtol=0, atol=0)
            _assert_specializations(compile_fn, calls=call + 1, specializations=1)


def test_paged_short_conv_prefill_cuda_graph_replays_routing():
    """Replay changed boundaries, freshness, slot routing, and input values."""
    torch.manual_seed(105)
    channels, width = 12, 4
    x = torch.randn(1, 8, channels, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(channels, width, device="cuda", dtype=x.dtype)
    state = torch.randn(7, width - 1, channels, device="cuda", dtype=x.dtype)
    state_indices = torch.tensor((4, 2), device="cuda", dtype=torch.int32)
    has_initial_state = torch.tensor((True, False), device="cuda")
    offsets = torch.tensor((0, 3, 8), device="cuda", dtype=torch.int32)

    with torch.no_grad():
        paged_causal_conv1d(
            x,
            weight,
            state,
            state_indices,
            activation="silu",
            cu_seqlens=offsets,
            has_initial_state=has_initial_state,
        )
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.no_grad(), torch.cuda.graph(graph):
        output = paged_causal_conv1d(
            x,
            weight,
            state,
            state_indices,
            activation="silu",
            cu_seqlens=offsets,
            has_initial_state=has_initial_state,
        )

    with torch.no_grad():
        x.add_(0.25)
        state.normal_()
        state_indices.copy_(torch.tensor((5, 1), device="cuda", dtype=torch.int32))
        has_initial_state.copy_(torch.tensor((False, True), device="cuda"))
        offsets.copy_(torch.tensor((0, 5, 8), device="cuda", dtype=torch.int32))
        expected_output, expected_state = _paged_prefill_reference(
            x,
            weight,
            state,
            state_indices,
            has_initial_state,
            offsets,
        )

    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(output, expected_output, rtol=0, atol=0)
    torch.testing.assert_close(state, expected_state, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("offset_dtype", "offset_rank", "requirement"),
    [(torch.int64, 1, "must be contiguous int32"), (torch.int32, 2, "must have shape")],
    ids=["int64", "2d"],
)
def test_short_conv_packed_apis_reject_malformed_offsets(
    paged_short_conv_inputs, offset_dtype, offset_rank, requirement
):
    x, weight, state, slots = paged_short_conv_inputs()
    offsets = torch.tensor([0, x.shape[0]], device=x.device, dtype=offset_dtype)
    offsets = offsets.reshape((1,) * (offset_rank - 1) + offsets.shape)
    with pytest.raises(ValueError, match=f"cu_seqlens {requirement}"):
        causal_conv1d(x[None], weight, cu_seqlens=offsets)
    with pytest.raises(ValueError, match=f"cu_seqlens {requirement}"):
        paged_causal_conv1d(x[None], weight, state, slots[:1], cu_seqlens=offsets)


def test_paged_short_conv_prefill_rejects_autograd_and_malformed_state():
    x, weight = _inputs(tokens=4, channels=12, width=4)
    state = torch.randn(4, 3, 12, device="cuda", dtype=x.dtype)
    state_indices = torch.tensor((2,), device="cuda", dtype=torch.int32)
    with pytest.raises(RuntimeError, match="inference-only"):
        paged_causal_conv1d(x, weight, state, state_indices)
    with pytest.raises(ValueError, match="contiguous channels"):
        paged_causal_conv1d(
            x.detach().transpose(1, 2).contiguous().transpose(1, 2),
            weight.detach(),
            state,
            state_indices,
        )
    with pytest.raises(ValueError, match="W >= 2"):
        paged_causal_conv1d(
            x.detach(),
            weight[:, :1].detach().contiguous(),
            state[:, :0],
            state_indices,
        )
    with pytest.raises(ValueError, match="has_initial_state"):
        paged_causal_conv1d(
            x.detach(),
            weight.detach(),
            state,
            state_indices,
            has_initial_state=torch.ones(2, device="cuda", dtype=torch.bool),
        )


def test_short_conv_decode_activation_registration_contract():
    """Reject unknown activation names on the one-token path."""
    x, weight = (tensor.detach() for tensor in _inputs())
    with pytest.raises(ValueError, match="unknown activation"):
        causal_conv1d_decode(x[:, 0], weight, x.new_zeros(1, 3, x.shape[2]), activation="missing")


@pytest.mark.parametrize(
    "config,channels,sequence_counts",
    [
        pytest.param(None, 12, (3,), id="default"),
        pytest.param(ShortConvConfig(64, 2, 8), 6, (3,), id="configured"),
        pytest.param(None, 6, (2, 4), id="dynamic-default"),
        pytest.param(ShortConvConfig(64, 2, 8), 6, (2, 4), id="dynamic-configured"),
    ],
)
@pytest.mark.parametrize("with_mask", [False, True], ids=["no-mask", "mask"])
def test_short_conv_decode_fullgraph_forward(
    paged_short_conv_inputs, fresh_compile_cache, config, channels, sequence_counts, with_mask
):
    """Match eager output and history bitwise, reusing dynamic graphs across sequence counts."""
    torch.manual_seed(4)
    options = None if config is None else {"backend": "warpdrive", "forward_config": config}
    dynamic = True if len(sequence_counts) > 1 else None
    compiled = torch.compile(causal_conv1d_decode, fullgraph=True, dynamic=dynamic)
    with torch._dynamo.config.patch(error_on_recompile=True):
        for sequences in sequence_counts:
            x, weight, state, slots = paged_short_conv_inputs(sequences=sequences, channels=channels)
            mask = torch.arange(sequences, device="cuda") % 2 == 0 if with_mask else None
            kwargs = {"state_indices": slots, "has_initial_state": mask, "kernel_options": options}
            expected_state = state.clone()
            expected = causal_conv1d_decode(x, weight, expected_state, **kwargs)
            actual = compiled(x, weight, state, **kwargs)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            torch.testing.assert_close(state, expected_state, rtol=0, atol=0)


@pytest.mark.parametrize(
    "major,sequences,channels,pool_depth",
    [
        pytest.param(None, 3, 12, 7, id="partially-routed"),
        pytest.param(9, 64, 3072, 65, id="hopper-schedule"),
        pytest.param(10, 65, 768, 66, id="blackwell-schedule"),
    ],
)
def test_short_conv_decode_advances_only_the_named_slots(
    paged_short_conv_inputs, major, sequences, channels, pool_depth
):
    """Address a paged pool by slot and leave the other rows untouched."""
    if major is not None and torch.cuda.get_device_capability()[0] != major:
        pytest.skip(f"SM{major} decode schedule")
    x, weight, state, slots = paged_short_conv_inputs(sequences=sequences, channels=channels, slots=pool_depth)
    history, expected_final = _decode_history_reference(x, state, slots, None)

    actual = causal_conv1d_decode(x, weight, state, activation="silu", state_indices=slots)

    torch.testing.assert_close(actual, _reference(history, weight)[:, -1], rtol=2e-2, atol=2e-2)
    # Absence of a write, not a numeric claim: unnamed rows must be bitwise intact.
    torch.testing.assert_close(state, expected_final, rtol=0, atol=0)


def test_short_conv_decode_advances_strided_state_slots(paged_short_conv_inputs):
    """Address slots in a padded state pool without touching the padding, bitwise equal to a
    compact pool. A pitch that keeps every slot's channel-group vector aligned reuses the vector
    kernel; one that misaligns it takes the element-wise kernel."""
    compile_fn = cute_backend._compile_decode
    compile_fn.cache_clear()
    torch.manual_seed(5)
    x, weight, compact, slots = paged_short_conv_inputs(sequences=5, channels=1024)
    initial = compact.clone()
    # Pin the four-channel schedule: architecture defaults may own one channel per thread,
    # which no slot stride misaligns.
    decode = functools.partial(
        causal_conv1d_decode,
        activation="silu",
        state_indices=slots,
        kernel_options={"backend": "warpdrive", "forward_config": ShortConvConfig(128, 4, 1)},
    )
    expected = decode(x, weight, compact)
    elements = compact[0].numel()
    # Four padding elements keep every slot aligned for the 8-byte channel-group vector; one
    # keeps the storage 16-byte aligned but misaligns three of every four slots.
    for padding, kernels in ((4, 1), (1, 2)):
        storage = torch.randn(compact.shape[0], elements + padding, device="cuda", dtype=x.dtype)
        state = storage[:, :elements].view(compact.shape)
        state.copy_(initial)
        expected_padding = storage[:, elements:].clone()

        actual = decode(x, weight, state)

        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(state, compact, rtol=0, atol=0)
        torch.testing.assert_close(storage[:, elements:], expected_padding, rtol=0, atol=0)
        assert compile_fn.cache_info().currsize == kernels, padding


@triton.jit
def _release_then_copy(source, destination, delay_ns, BLOCK: tl.constexpr):
    """Release dependent launches, wait ``delay_ns``, then copy one ``BLOCK``-element row."""
    tl.extra.cuda.gdc_launch_dependents()
    start = tl.extra.cuda.globaltimer()
    while tl.extra.cuda.globaltimer() - start < delay_ns:
        pass
    offsets = tl.arange(0, BLOCK)
    tl.store(destination + offsets, tl.load(source + offsets))


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() < (9, 0),
    reason="programmatic launches need SM90",
)
def test_short_conv_decode_waits_for_a_producer_that_releases_it_early():
    """A producer releases its dependents 20 us before writing the decode's input, so a
    programmatic decode that skipped its wait would read the stale input. A second decode reads
    the first's output, as the next layer does, and the first releases its dependents before
    storing. Graph replay reliably launches each decode inside that window; eager launches,
    paying host launch latency, may not."""
    torch.manual_seed(19)
    channels, width = 2048, 4
    source = torch.randn(1, channels, device="cuda", dtype=torch.bfloat16)
    x = torch.zeros_like(source)
    weights = torch.randn(2, channels, width, device="cuda", dtype=x.dtype)
    states = torch.randn(2, 2, width - 1, channels, device="cuda", dtype=x.dtype)
    slots = torch.ones(1, device="cuda", dtype=torch.int32)
    initial_states = states.clone()
    assert cute_backend._programmatic_decode(x, cute_backend._default_decode_config(x, width, "silu"))

    def step():
        _release_then_copy[(1,)](source, x, 20_000, BLOCK=channels)
        first = causal_conv1d_decode(x, weights[0], states[0], activation="silu", state_indices=slots)
        return first, causal_conv1d_decode(first, weights[1], states[1], activation="silu", state_indices=slots)

    step()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = step()
    for _ in range(3):
        source.normal_()
        x.zero_()
        states.copy_(initial_states)
        graph.replay()
        torch.cuda.synchronize()

        # Each decode's advanced state holds the input it read: its producer's finished output.
        layer_input = source
        for weight, state, initial_state, output in zip(weights, states, initial_states, captured, strict=True):
            history, expected_state = _decode_history_reference(layer_input, initial_state, slots, None)
            torch.testing.assert_close(state, expected_state, rtol=0, atol=0)
            torch.testing.assert_close(output, _reference(history, weight)[:, -1], rtol=2e-2, atol=2e-2)
            layer_input = output


def test_short_conv_decode_ignores_padding_slots(paged_short_conv_inputs):
    x, weight, state, slots = paged_short_conv_inputs()
    slots.copy_(torch.tensor([3, 0, -1], device="cuda", dtype=torch.int32))
    initial_state = state.clone()

    output = causal_conv1d_decode(x, weight, state, activation="silu", state_indices=slots)

    history = torch.cat([initial_state[3:4], x[:1].unsqueeze(1)], dim=1)
    torch.testing.assert_close(output[:1], _reference(history, weight)[:, -1], rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(output[1:], torch.zeros_like(output[1:]), rtol=0, atol=0)
    torch.testing.assert_close(state[0], initial_state[0], rtol=0, atol=0)


@pytest.mark.parametrize("dtype,with_mask", [(torch.float16, False), (torch.bfloat16, True), (torch.float32, False)])
def test_short_conv_decode_custom_op_registration(paged_short_conv_inputs, dtype, with_mask):
    """Exercise default and configured mutation schemas with fake and dynamic tensors."""
    x, weight, state, slots = paged_short_conv_inputs(channels=6, dtype=dtype)
    kwargs = {"has_initial_state": torch.tensor((False, True, False), device="cuda")} if with_mask else {}
    torch.library.opcheck(_decode_op, (x, weight, state.clone(), slots), kwargs)
    strided_x = torch.randn(x.shape[0], x.shape[1] + 2, device="cuda", dtype=dtype)[:, :6]
    torch.library.opcheck(_decode_op, (strided_x, weight, state.clone(), slots), kwargs)
    torch.library.opcheck(
        _decode_op,
        (x, weight, state.clone(), slots, (64, 2, 8)),
        kwargs,
    )


@pytest.mark.parametrize("operation", ["paged_causal_conv1d", "causal_conv1d_decode"])
def test_pool_updates_reject_slots_the_kernels_cannot_advance_in_place(operation):
    """The CuTeDSL pool updates store each slot as one compact ``[W - 1, C]`` tile through
    16-byte vectors, and their launchers cannot copy the pool without losing the update."""
    x = torch.randn(2, 16, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(16, 4, device="cuda", dtype=x.dtype)
    routes = torch.tensor((1, 2), device="cuda", dtype=torch.int32)
    options = {"backend": "warpdrive"}

    def run(state):
        if operation == "causal_conv1d_decode":
            return causal_conv1d_decode(x, weight, state, state_indices=routes, kernel_options=options)
        return paged_causal_conv1d(x[:, None], weight, state, routes, kernel_options=options)

    with pytest.raises(ValueError, match="contiguous within each"):
        run(torch.randn(3, 16, 3, device="cuda", dtype=x.dtype).transpose(1, 2))
    with pytest.raises(ValueError, match="16-byte aligned"):
        run(torch.randn(3 * 3 * 16 + 1, device="cuda", dtype=x.dtype)[1:].view(3, 3, 16))


def test_short_conv_decode_validates_inputs_and_config(paged_short_conv_inputs):
    """Reject malformed tensor contracts and channel-incompatible schedules."""
    x, weight, state, slots = paged_short_conv_inputs(channels=6)
    with pytest.raises(ValueError, match="positive row and channel"):
        causal_conv1d_decode(x[:0], weight, state, state_indices=slots[:0])
    with pytest.raises(ValueError, match="weight must have shape"):
        causal_conv1d_decode(x, weight[:-1], state, state_indices=slots)
    with pytest.raises(ValueError, match="FP16, BF16, or FP32 tensor with contiguous channels"):
        causal_conv1d_decode(x.double(), weight, state, state_indices=slots)
    with pytest.raises(ValueError, match="contiguous channels"):
        causal_conv1d_decode(x.t().contiguous().t(), weight, state, state_indices=slots)
    with pytest.raises(ValueError, match="weight must match x dtype"):
        causal_conv1d_decode(x, weight.cpu(), state, state_indices=slots)
    with pytest.raises(ValueError, match="state must match x dtype"):
        causal_conv1d_decode(x, weight, state.cpu(), state_indices=slots)
    with pytest.raises(ValueError, match="contiguous within each"):
        causal_conv1d_decode(x, weight, state.transpose(1, 2).contiguous().transpose(1, 2), state_indices=slots)
    with pytest.raises(ValueError, match="C must be divisible"):
        causal_conv1d_decode(
            x,
            weight,
            state,
            state_indices=slots,
            kernel_options={"backend": "warpdrive", "forward_config": ShortConvConfig(64, 4, 8)},
        )
    for mask in (
        torch.ones(2, device="cuda", dtype=torch.bool),
        torch.ones(3, device="cuda", dtype=torch.int32),
        torch.ones(3, device="cpu", dtype=torch.bool),
        torch.ones(6, device="cuda", dtype=torch.bool)[::2],
    ):
        with pytest.raises(ValueError, match="has_initial_state must be a contiguous torch.bool"):
            causal_conv1d_decode(x, weight, state, state_indices=slots, has_initial_state=mask)
        with pytest.raises(ValueError, match="has_initial_state must be a contiguous torch.bool"):
            _decode_op(x, weight, state, slots, has_initial_state=mask)
        with pytest.raises(ValueError, match="has_initial_state must be a contiguous torch.bool"):
            _decode_op(x, weight, state, slots, (64, 2, 8), has_initial_state=mask)


@pytest.mark.parametrize(
    ("options", "error", "message"),
    [
        ({"tune": False}, ValueError, "unsupported {op} kernel options: tune"),
        ({"forward_config": None}, TypeError, "'forward_config'. must be a ShortConvConfig"),
        ({"forward_config": (64, 2, 8)}, TypeError, "'forward_config'. must be a ShortConvConfig"),
    ],
)
def test_short_conv_kernel_options_reject_unknown_keys_and_wrong_types(
    paged_short_conv_inputs, options, error, message
):
    x, weight, state, slots = paged_short_conv_inputs(channels=6)
    with pytest.raises(error, match=message.format(op="causal_conv1d")):
        causal_conv1d(x[None], weight, kernel_options=options)
    with pytest.raises(error, match=message.format(op="causal_conv1d_decode")):
        causal_conv1d_decode(x, weight, state, state_indices=slots, kernel_options=options)


@pytest.mark.parametrize("option", ["input_grad_config", "weight_grad_config"])
def test_short_conv_forward_rejects_non_integer_gradient_schedule(paged_short_conv_inputs, option):
    x, weight, _, _ = paged_short_conv_inputs()
    with pytest.raises(TypeError, match=f"{option}.*int"):
        causal_conv1d(x[None], weight, kernel_options={"backend": "warpdrive", option: ShortConvConfig(128, 2, 8.5)})


def test_short_conv_kernel_options_are_specific_to_each_operation(paged_short_conv_inputs):
    x, weight, state, _ = paged_short_conv_inputs(channels=6)
    config = ShortConvConfig(64, 2, 8)
    with pytest.raises(ValueError, match="causal_conv1d_decode kernel options: input_grad_config"):
        causal_conv1d_decode(x, weight, state, kernel_options={"input_grad_config": config})
    with pytest.raises(TypeError, match="'weight_grad_config'. must be a ShortConvConfig"):
        causal_conv1d(x[None], weight, kernel_options={"weight_grad_config": "default"})
    with pytest.raises(TypeError, match="'persistent_tma_input_gradient'. must be a bool"):
        causal_conv1d(x[None], weight, kernel_options={"persistent_tma_input_gradient": 1})


@pytest.mark.parametrize(
    "keyword",
    ["forward_config", "input_grad_config", "weight_grad_config", "persistent_tma_input_gradient", "batch_invariant"],
)
def test_short_conv_kernel_knobs_are_not_keyword_arguments(paged_short_conv_inputs, keyword):
    x, weight, state, slots = paged_short_conv_inputs(channels=6)
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        causal_conv1d(x[None], weight, **{keyword: None})
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        paged_causal_conv1d(x[:, None], weight, state, slots, **{keyword: None})
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        causal_conv1d_decode(x, weight, state, **{keyword: None})


@pytest.mark.parametrize("options", [None, {"backend": "warpdrive", "forward_config": ShortConvConfig(64, 1, 8)}])
def test_short_conv_decode_cuda_graph_replays_fresh_routing(options, tmp_path):
    """Replay changing masks and indices on dirty reused slots with one fused kernel."""
    torch.manual_seed(111)
    channels, width = 133, 4
    x = torch.randn(4, channels, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(channels, width, device="cuda", dtype=x.dtype)
    elements = (width - 1) * channels
    storage = torch.randn(6, elements + 3, device="cuda", dtype=x.dtype)
    storage[:, elements:].fill_(123)
    state = storage[:, :elements].view(6, width - 1, channels)
    slots = torch.tensor((2, 1, 0, -1), device="cuda", dtype=torch.int32)
    mask = torch.tensor((False, True, False, True), device="cuda")
    kwargs = {"state_indices": slots, "kernel_options": options, "activation": "silu"}
    causal_conv1d_decode(x, weight, state, has_initial_state=mask, **kwargs)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph(keep_graph=True)
    graph.enable_debug_mode()
    with torch.cuda.graph(graph):
        output = causal_conv1d_decode(x, weight, state, has_initial_state=mask, **kwargs)
    graph_path = tmp_path / "decode.dot"
    graph.debug_dump(str(graph_path))
    graph_description = graph_path.read_text()
    assert graph_description.count('label="{KERNEL') == 1
    assert graph_description.count("short_conv_decode_") == 1

    for indices, resumed in (
        ((2, 1, 0, -1), (False, True, False, True)),
        ((1, 2, -1, 0), (True, False, True, False)),
        ((2, 1, 3, 0), (False, True, False, True)),
    ):
        x.normal_()
        slots.copy_(torch.tensor(indices, device="cuda", dtype=torch.int32))
        mask.copy_(torch.tensor(resumed, device="cuda"))
        state[0].fill_(float("nan"))
        for slot, has_history in zip(indices, resumed, strict=True):
            if slot > 0 and not has_history:
                state[slot].fill_(float("nan"))
        _, expected_state = _decode_history_reference(x, state, slots, mask)
        expected_storage = storage.clone()
        expected_storage[:, :elements].view_as(state).copy_(expected_state)
        clean_state = state.clone()
        for slot, has_history in zip(indices, resumed, strict=True):
            if slot > 0 and not has_history:
                clean_state[slot].zero_()
        expected = causal_conv1d_decode(x, weight, clean_state, **kwargs)

        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
        torch.testing.assert_close(storage, expected_storage, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize(
    "input_kwargs",
    [
        pytest.param({}, id="generic"),
        pytest.param(
            {"sequences": 8, "channels": 1536, "slots": 9},
            id="blackwell",
        ),
    ],
)
def test_short_conv_decode_cuda_graph_replay(paged_short_conv_inputs, input_kwargs):
    """Capture the one-token step and replay it from a reset history."""
    torch.manual_seed(8)
    if input_kwargs and torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("Blackwell-specific decode schedule")
    x, weight, state, slots = paged_short_conv_inputs(**input_kwargs)
    initial_state = state.clone()
    causal_conv1d_decode(x, weight, state, activation="silu", state_indices=slots)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    state.copy_(initial_state)
    with torch.cuda.graph(graph):
        captured = causal_conv1d_decode(x, weight, state, activation="silu", state_indices=slots)

    # Replay advances the pool in place, so both runs must start from the same history.
    x.add_(0.25)
    state.copy_(initial_state)
    graph.replay()
    torch.cuda.synchronize()
    replayed, replayed_state = captured.clone(), state.clone()

    state.copy_(initial_state)
    expected = causal_conv1d_decode(x, weight, state, activation="silu", state_indices=slots)
    torch.testing.assert_close(replayed, expected, rtol=0, atol=0)
    torch.testing.assert_close(replayed_state, state, rtol=0, atol=0)


@pytest.mark.parametrize(
    "packed,route",
    [(False, "portable"), (False, "tma"), (True, "portable"), (True, "tma"), (True, "persistent")],
)
@pytest.mark.parametrize("with_state", [False, True])
def test_short_conv_training_reuses_jit_cache(
    monkeypatch: pytest.MonkeyPatch, packed: bool, route: str, with_state: bool
):
    """Reuse real compiled entrypoints across independent B/T/N and small-grid changes."""
    if route != "portable" and torch.cuda.get_device_capability() < (9, 0):
        pytest.skip("TMA and persistent training routes require SM90+")
    torch.manual_seed(129)
    channels, width = (12 if route == "portable" else 512), 4
    compile_functions = [
        cute_backend._compile_forward,
        cute_backend._compile_input_gradient,
        cute_backend._compile_weight_gradient,
    ]
    if with_state:
        compile_functions.append(cute_backend._compile_initial_state_gradient)
    for compile_fn in compile_functions:
        compile_fn.cache_clear()
    kernels = {}
    for compile_fn in compile_functions[1:3]:

        def record(op, _compile_fn=compile_fn):
            kernels[_compile_fn] = op
            return _compile_fn(op)

        monkeypatch.setattr(cute_backend, compile_fn.__name__, record)
    cases = (
        [
            (1, 9, [0, 9]),
            (1, 33, [0, 33]),
            (1, 33, [0, 0, 3, 27]),
            (1, 33, [0, 5, 5, 19]),
            (1, 65, [0, 5, 5, 61]),
            (1, 65, [0, 0, 0, 0]),
        ]
        if packed
        else [(1, 9, None), (3, 9, None), (3, 33, None), (2, 65, None)]
    )
    for call, (batch, tokens, boundaries) in enumerate(cases):
        x, weight = _inputs(tokens=tokens, channels=channels, batch=batch)
        count = batch if boundaries is None else len(boundaries) - 1
        active = tokens if boundaries is None else boundaries[-1]
        offsets = None if boundaries is None else torch.tensor(boundaries, device="cuda", dtype=torch.int32)
        initial = (
            torch.randn(count, width - 1, channels, device="cuda", dtype=x.dtype, requires_grad=True)
            if with_state
            else None
        )
        incoming = torch.randn_like(x)
        with torch.no_grad():
            x[:, active:].fill_(float("nan") if call % 2 else 91)
            incoming[:, active:].fill_(float("nan"))
        actual = causal_conv1d(
            x,
            weight,
            activation="silu",
            cu_seqlens=offsets,
            initial_state=initial,
            kernel_options={"backend": "warpdrive", "persistent_tma_input_gradient": route == "persistent"},
        )
        inputs = (x, weight, initial) if with_state else (x, weight)
        gradients = torch.autograd.grad(actual, inputs, incoming)
        _assert_training_reference(actual, gradients, x, weight, initial, incoming, boundaries)
        for compile_fn in compile_functions:
            _assert_specializations(compile_fn, calls=call + 1, specializations=1)
    dx, dw = (kernels[compile_fn] for compile_fn in compile_functions[1:3])
    assert isinstance(dx, backward.CausalConv1dSiluInputGradientTma) == (route != "portable")
    assert isinstance(dw, backward.CausalConv1dSiluWeightGradientPartialsTma) == (route != "portable")
    if route == "persistent":
        assert dx.time_workers > 0


def _assert_specializations(compile_fn, *, calls: int, specializations: int) -> None:
    """Every launch reached ``compile_fn``, which holds only ``specializations`` entries.

    Memory entries count distinct keys whether they were compiled or loaded from disk, so the
    persistent cache can stay enabled.
    """
    info = compile_fn.cache_info()
    assert info.currsize == specializations
    assert info.hits + info.misses == calls


def _training_reference(
    x: torch.Tensor,
    weight: torch.Tensor,
    initial: torch.Tensor | None,
    boundaries: list[int] | None,
) -> torch.Tensor:
    """Independent tap-wise convolution; never read padded physical storage."""
    outputs = []
    if boundaries is None:
        segments = [(b, 0, x.shape[1]) for b in range(x.shape[0])]
    else:
        segments = [(0, start, end) for start, end in pairwise(boundaries)]
    width = weight.shape[1]
    for sequence, (batch, start, end) in enumerate(segments):
        history = x.new_zeros(1, width - 1, x.shape[2]) if initial is None else initial[sequence : sequence + 1]
        extended = torch.cat((history, x[batch : batch + 1, start:end]), dim=1)
        value = sum(extended[:, tap : tap + end - start] * weight[:, tap] for tap in range(width))
        outputs.append(F.silu(value))
    return torch.cat(outputs, dim=0 if boundaries is None else 1)


def _assert_training_reference(
    actual: torch.Tensor,
    gradients: tuple[torch.Tensor, ...],
    x: torch.Tensor,
    weight: torch.Tensor,
    initial: torch.Tensor | None,
    incoming: torch.Tensor,
    boundaries: list[int] | None,
) -> None:
    """Check every training result against FP64 and the eager rounding baseline."""
    active = x.shape[1] if boundaries is None else boundaries[-1]
    tensors = (x, weight) if initial is None else (x, weight, initial)
    results = []
    for dtype in (x.dtype, torch.float64):
        refs = tuple(t.detach().to(dtype).requires_grad_() for t in tensors)
        output = _training_reference(refs[0], refs[1], None if initial is None else refs[2], boundaries)
        grads = torch.autograd.grad(output, refs, incoming[:, :active].to(dtype))
        results.append((output, grads[0][:, :active], *grads[1:]))
    observed = (actual[:, :active], gradients[0][:, :active], *gradients[1:])
    # FP32 accumulation plus final storage rounding; eager can round every tap.
    allowance = {torch.float16: 1e-3, torch.bfloat16: 8e-3, torch.float32: 5e-6}[x.dtype]
    for value, eager, high in zip(observed, *results, strict=True):
        assert torch.isfinite(value).all()
        if value.numel():
            scale = high.norm().clamp_min(1e-30)
            assert (value.double() - high).norm() / scale <= (eager.double() - high).norm() / scale + allowance
            torch.testing.assert_close(value.double(), high, rtol=3e-2, atol=3e-2)


@pytest.mark.parametrize("packed,batch_invariant", [(False, False), (True, False), (False, True)])
def test_short_conv_training_public_dynamic_fullgraph(packed: bool, batch_invariant: bool, fresh_compile_cache):
    compiled = torch.compile(causal_conv1d, fullgraph=True, dynamic=True)
    for batch, tokens, boundaries in (
        [(1, 16, [0, 16]), (1, 33, [0, 0, 7, 33])] if packed else [(2, 16, None), (3, 33, None)]
    ):
        x, weight = _inputs(tokens=tokens, channels=512, batch=batch)
        initial = torch.randn(
            batch if boundaries is None else len(boundaries) - 1,
            3,
            512,
            device="cuda",
            dtype=x.dtype,
            requires_grad=True,
        )
        offsets = None if boundaries is None else torch.tensor(boundaries, device="cuda", dtype=torch.int32)
        incoming = torch.randn_like(x)
        actual = compiled(
            x,
            weight,
            activation="silu",
            cu_seqlens=offsets,
            initial_state=initial,
            kernel_options={"batch_invariant": batch_invariant},
        )
        gradients = torch.autograd.grad(actual, (x, weight, initial), incoming)
        _assert_training_reference(actual, gradients, x, weight, initial, incoming, boundaries)


@pytest.mark.parametrize("route", ["portable", "tma", "persistent"])
@pytest.mark.parametrize("tokens", [64, 65])
def test_short_conv_training_graph_replays_boundaries(route: str, tokens: int):
    """Capture fwd/all backwards, then change boundaries including empty/poisoned suffixes."""
    if route != "portable" and torch.cuda.get_device_capability() < (9, 0):
        pytest.skip("TMA and persistent training routes require SM90+")
    channels = 12 if route == "portable" else 512
    x, weight = _inputs(tokens=tokens, channels=channels)
    initial = torch.randn(4, 3, channels, device="cuda", dtype=x.dtype, requires_grad=True)
    incoming = torch.randn_like(x)
    offsets = torch.tensor([0, 0, 7, 33, tokens], device="cuda", dtype=torch.int32)

    def run():
        output = causal_conv1d(
            x,
            weight,
            activation="silu",
            cu_seqlens=offsets,
            initial_state=initial,
            kernel_options={"backend": "warpdrive", "persistent_tma_input_gradient": route == "persistent"},
        )
        return output, torch.autograd.grad(output, (x, weight, initial), incoming)

    for _ in range(3):
        run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output, gradients = run()
    for boundaries in (
        [0, 3, 3, 17, 61],
        [0, 3, 3, 17, 64],  # Complete active tiles even when physical T=65 has a tail.
        [0, 0, 0, 0, 0],
        [0, 9, 9, 33, tokens],
    ):
        with torch.no_grad():
            offsets.copy_(torch.tensor(boundaries, device="cuda", dtype=torch.int32))
            x.normal_()
            initial.normal_()
            weight.normal_()
            incoming.normal_()
            x[:, boundaries[-1] :].fill_(float("nan"))
            incoming[:, boundaries[-1] :].fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        _assert_training_reference(output, gradients, x, weight, initial, incoming, boundaries)


@pytest.mark.parametrize(
    "packed,with_state,batch_invariant",
    [(False, False, False), (False, True, False), (True, False, False), (True, True, False), (True, False, True)],
)
def test_short_conv_training_forward_reuses_tail_classes(packed, with_state, batch_invariant):
    """Dense full physical tiles are one bounded class; packed launches never key on T."""
    compile_fn = cute_backend._compile_forward
    compile_fn.cache_clear()
    for call, (batch, tokens) in enumerate([(2, 17), (3, 33), (3, 16), (2, 48), (2, 32)]):
        x, weight = _inputs(tokens=tokens, batch=1 if packed else batch)
        active = tokens - 3 if packed and call == 3 else tokens
        if packed and call == 4:
            active = 0
        boundaries = [0, 0, active // 2, active] if packed else None
        offsets = None if boundaries is None else torch.tensor(boundaries, device="cuda", dtype=torch.int32)
        initial = (
            torch.randn(3 if packed else batch, 3, 12, device="cuda", dtype=x.dtype, requires_grad=True)
            if with_state
            else None
        )
        incoming = torch.randn_like(x)
        with torch.no_grad():
            x[:, active:].fill_(float("nan"))
            incoming[:, active:].fill_(float("nan"))
        actual = causal_conv1d(
            x,
            weight,
            activation="silu",
            cu_seqlens=offsets,
            initial_state=initial,
            kernel_options={"batch_invariant": batch_invariant},
        )
        gradients = torch.autograd.grad(actual, (x, weight) if initial is None else (x, weight, initial), incoming)
        _assert_training_reference(actual, gradients, x, weight, initial, incoming, boundaries)
        specializations = 2 if call >= 2 and not packed else 1
        _assert_specializations(compile_fn, calls=call + 1, specializations=specializations)


# NOTE [Sequence-count grid classes]
# Decode, the paged state update and the initial-state gradient use NOTE [Sequence launch grids]
# in short_conv/_common.py: counts up to 65535 share the tile grid; larger counts use the
# folded-grid kernel. These cases cover plain-int specialization classes (1, multiples of 16,
# others) and both sides of the grid switch. Each count is paired with the expected cumulative
# kernel count.
# The tests use 1032 channels: three channel blocks at the default schedules, the last partial.
_SEQUENCE_COUNT_CLASSES = ((1, 1), (16, 1), (17, 1), (65535, 1), (65536, 2), (3, 2), (65537, 2))


def _many_packed_sequences(sequences: int, channels: int = 1032, width: int = 5):
    """Pack ``sequences`` sequences of 0 to 3 tokens: empty ones and ones shorter than history.

    The defaults give four history positions and, at the default schedules, three channel
    blocks, so a folded grid decoded with the wrong extent misses items.
    """
    lengths = (torch.arange(sequences, device="cuda") + 1) % 4
    offsets = F.pad(lengths.cumsum(0), (1, 0)).to(torch.int32)
    x = torch.randn(1, int(offsets[-1]), channels, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(channels, width, device="cuda", dtype=x.dtype)
    state = torch.randn(sequences, width - 1, channels, device="cuda", dtype=x.dtype)
    return x, weight, state, offsets


def _routed_slots(sequences: int):
    """Route sequences to distinct positive slots, with padding and fresh sequences mixed in.

    Returns the int32 slots (zero for padding), the live-sequence mask and the resumed mask.
    """
    order = torch.arange(sequences, device="cuda")
    live, resumed = order % 5 != 3, order % 3 != 1
    slots = (torch.randperm(sequences, device="cuda") + 1) * live
    return slots.to(torch.int32), live, resumed


def test_short_conv_decode_folds_sequences_past_grid_limit():
    """One decode kernel serves sequence counts up to 65535; a second serves larger counts.

    On SM90+ the small counts that launch programmatically (NOTE [Programmatic decode
    launches]) add one more kernel, shared by every count up to the CTA bound.
    """
    compile_fn = cute_backend._compile_decode
    compile_fn.cache_clear()
    torch.manual_seed(131)
    channels, width = 1032, 4
    weight = torch.randn(channels, width, device="cuda", dtype=torch.bfloat16)
    # Pinned: architecture defaults change channel ownership with the sequence count.
    config = ShortConvConfig(128, 4, 1)
    properties = torch.cuda.get_device_properties(weight.device)
    channel_blocks = math.ceil(channels / (config.threads * config.channels_per_thread))
    programmatic_bound = cute_backend._PROGRAMMATIC_DECODE_CTAS_PER_SM * properties.multi_processor_count
    programmatic_bound //= channel_blocks
    programmatic = properties.major >= 9
    # One kernel per class seen so far: programmatic or not, and a 1d or folded grid.
    launch_classes = set()
    for sequences in (1, 16, 17, programmatic_bound, programmatic_bound + 1, 65535, 65536, 3, 65537):
        launch_classes.add((programmatic and sequences <= programmatic_bound, sequences > 65535))
        x = torch.randn(sequences, channels, device="cuda", dtype=weight.dtype)
        state = torch.randn(sequences + 1, width - 1, channels, device="cuda", dtype=x.dtype)
        slots, _, resumed = _routed_slots(sequences)
        history, expected_state = _decode_history_reference(x, state, slots, resumed)

        actual = causal_conv1d_decode(
            x,
            weight,
            state,
            activation="silu",
            state_indices=slots,
            has_initial_state=resumed,
            kernel_options={"backend": "warpdrive", "forward_config": config},
        )

        expected = _reference(history, weight)[:, -1]
        torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(state, expected_state, rtol=0, atol=0)
        assert compile_fn.cache_info().currsize == len(launch_classes), sequences


def test_short_conv_decode_compile_ignores_the_time_tile():
    """Decode has no time axis, so ``forward_config.times_per_block`` must not specialize it."""
    compile_fn = cute_backend._compile_decode
    compile_fn.cache_clear()
    torch.manual_seed(139)
    x = torch.randn(3, 64, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(64, 4, device="cuda", dtype=x.dtype)
    state = torch.randn(3, 3, 64, device="cuda", dtype=x.dtype)
    outputs = [
        causal_conv1d_decode(
            x,
            weight,
            state.clone(),
            kernel_options={"backend": "warpdrive", "forward_config": ShortConvConfig(64, 2, times_per_block)},
        )
        for times_per_block in (1, 16, 17)
    ]
    assert all(torch.equal(output, outputs[0]) for output in outputs)
    assert compile_fn.cache_info().currsize == 1
    compile_fn.cache_clear()


def test_paged_short_conv_prefill_reuses_one_kernel_past_sequence_grid_limit(monkeypatch):
    """The fused packed prefill tiles time only, so one kernel serves every sequence count, with
    many empty and short sequences sharing each tile (NOTE [Fused paged history advance])."""
    compile_fn = cute_backend._compile_paged_forward
    compile_fn.cache_clear()
    torch.manual_seed(137)
    schedules = set()

    def run(sequences: int):
        x, weight, initial_state, offsets = _many_packed_sequences(sequences)
        schedule = cute_backend._default_paged_config(x, packed=True)
        schedules.add(schedule)
        slots, live, resumed = _routed_slots(sequences)
        state = torch.randn(sequences + 1, *initial_state.shape[1:], device="cuda", dtype=x.dtype)
        state[slots[live].long()] = initial_state[live]
        expected_state = state.clone()
        with torch.no_grad():
            # The training forward uses a time-tiled grid and returns the final history.
            expected, final_state = causal_conv1d(
                x,
                weight,
                activation="silu",
                cu_seqlens=offsets,
                initial_state=initial_state * resumed[:, None, None],
                return_final_state=True,
                kernel_options={"backend": "warpdrive", "forward_config": schedule},
            )
            expected[:, (~live).repeat_interleave(offsets.diff())] = 0
            expected_state[slots[live].long()] = final_state[live]

            def paged():
                advanced = state.clone()
                output = paged_causal_conv1d(
                    x,
                    weight,
                    advanced,
                    slots,
                    activation="silu",
                    cu_seqlens=offsets,
                    has_initial_state=resumed,
                )
                return output, advanced

            actual = paged()
            for value, reference in zip(actual, (expected, expected_state), strict=True):
                torch.testing.assert_close(value, reference, rtol=0, atol=0)
        return paged, actual

    for sequences, _ in _SEQUENCE_COUNT_CLASSES:
        paged, actual = run(sequences)
        # The capacity selects the schedule; the sequence count never specializes.
        assert compile_fn.cache_info().currsize == len(schedules), sequences
    # Rerun the last sequence count through the 64-bit ABI.
    monkeypatch.setattr(cute_backend, "requires_int64_abi", lambda *tensors: True)
    for value, reference in zip(paged(), actual, strict=True):
        torch.testing.assert_close(value, reference, rtol=0, atol=0)
    assert compile_fn.cache_info().currsize == len(schedules) + 1


def test_short_conv_initial_state_gradient_folds_sequences_past_grid_limit(monkeypatch):
    """Packed initial-state gradients reuse one kernel per sequence-count grid class.

    Folded-grid gradients match two halves launched separately on the tile grid.
    """
    compile_fn = cute_backend._compile_initial_state_gradient
    compile_fn.cache_clear()
    torch.manual_seed(139)

    def gradient(x, weight, offsets, initial_state, incoming):
        initial_state = initial_state.clone().requires_grad_()
        output = causal_conv1d(x, weight, activation="silu", cu_seqlens=offsets, initial_state=initial_state)
        return torch.autograd.grad(output, initial_state, incoming)[0]

    for sequences, specializations in _SEQUENCE_COUNT_CLASSES:
        x, weight, initial_state, offsets = _many_packed_sequences(sequences)
        incoming = torch.randn_like(x)
        actual = gradient(x, weight, offsets, initial_state, incoming)
        assert compile_fn.cache_info().currsize == specializations, sequences
        if sequences <= 65535:
            continue  # test_short_conv_training_reuses_jit_cache checks the tile grid's values
        cut = sequences // 2
        token = int(offsets[cut])
        halves = [
            gradient(x[:, tokens], weight, offsets[rows] - offsets[rows][0], state, dy[:, tokens])
            for tokens, rows, state, dy in (
                (slice(None, token), slice(None, cut + 1), initial_state[:cut], incoming),
                (slice(token, None), slice(cut, None), initial_state[cut:], incoming),
            )
        ]
        torch.testing.assert_close(actual, torch.cat(halves), rtol=0, atol=0)
        assert compile_fn.cache_info().currsize == specializations
    # Rerun the last sequence count on the folded grid through the 64-bit ABI.
    monkeypatch.setattr(cute_backend, "requires_int64_abi", lambda *tensors: True)
    forced = gradient(x, weight, offsets, initial_state, incoming)
    torch.testing.assert_close(forced, actual, rtol=0, atol=0)
    assert compile_fn.cache_info().currsize == specializations + 1


# Speculative-decoding verify rows: ragged rows of a token and its drafts, one checkpoint slot per token.


def _spec_inputs(
    *,
    dtype: torch.dtype,
    width: int,
    num_drafts: int,
    sequences: int = 9,
    channels: int = 80,
    slot_padding: int = 8,
    seed: int = 0,
):
    """Ragged verify rows over a padded ``[slots, W - 1, C]`` pool with every edge row.

    Row 2 has a null read slot, row 3 a null checkpoint slot for its second token, row 5 two
    tokens more than its table holds, row 6 checkpoints its first token to its read slot, and the
    last row is empty. One padding token precedes the first row and two follow the last. Slots are
    ``slot_padding`` elements apart, and read and checkpoint slots are strided views of one table.
    """
    generator = torch.Generator(device="cpu").manual_seed(seed)
    table_width = num_drafts + 1
    lengths = torch.randint(1, table_width + 1, (sequences,), generator=generator)
    lengths[0], lengths[3], lengths[5], lengths[-1] = table_width, table_width, table_width + 2, 0
    cu_seqlens = torch.ones(sequences + 1, dtype=torch.int32)
    cu_seqlens[1:] += lengths.cumsum(0).int()
    slots = sequences * (table_width + 1) + 3
    table = torch.zeros(sequences, table_width + 2, dtype=torch.int32)
    table[:, : table_width + 1] = (
        (torch.randperm(slots - 1, generator=generator) + 1)[: table.shape[0] * (table_width + 1)]
        .view(sequences, table_width + 1)
        .int()
    )
    table[2, 0] = 0
    table[3, 2] = 0
    table[6, 1] = table[6, 0]
    tokens = int(cu_seqlens[-1]) + 2
    x = torch.randn(tokens, channels, generator=generator).to("cuda", dtype)
    weight = (torch.randn(channels, width, generator=generator) * 0.5).to("cuda", dtype)
    storage = torch.randn(slots, (width - 1) * channels + slot_padding, generator=generator).to("cuda", dtype)
    state = storage[:, : (width - 1) * channels].view(slots, width - 1, channels)
    table = table.cuda()
    spec_decode = SpecDecodeCheckpoints(cu_seqlens.cuda(), table[:, 1 : table_width + 1])
    return x, weight, state, storage, table[:, 0], spec_decode


def _spec_reference(x, weight, state, state_indices, spec_decode, activation):
    """Convolve each row in float64 from its read slot and save each token's history.

    Every history is read from ``state`` before any write. Null read slots and padding rows
    produce zeros; null checkpoint slots and tokens past the table save nothing.
    """
    width = weight.shape[1]
    output = torch.zeros(x.shape, dtype=torch.float64, device=x.device)
    expected_state = state.clone()
    taps = weight.double()
    bounds, table = spec_decode.cu_seqlens.tolist(), spec_decode.checkpoint_slots.tolist()
    for sequence, slot in enumerate(state_indices.tolist()):
        start, end = bounds[sequence], bounds[sequence + 1]
        if slot <= 0:
            continue
        window = torch.cat([state[slot], x[start:end]])
        for step in range(end - start):
            output[start + step] = (window[step : step + width].double().T * taps).sum(-1)
            if step < len(table[sequence]) and table[sequence][step] > 0:
                expected_state[table[sequence][step]] = window[step + 1 : step + width]
    if activation == "silu":
        output = F.silu(output)
    return output, expected_state


def _sliding_inputs(
    *,
    dtype: torch.dtype,
    width: int,
    num_drafts: int,
    sequences: int = 8,
    channels: int = 80,
    seed: int = 0,
    page_padding: int = 0,
):
    """Verify rows over a vLLM-style ``[num_blocks, L, C]`` buffer and its sliding slot view.

    Row 1 has the null block, rows take every accepted count, row 4 holds two tokens more than
    a block saves, and the last row is empty. Returns the buffer, the blocks and accepted counts
    for ``_sliding_reference``, and the view and index tensors ``causal_conv1d_decode`` takes,
    built as in the ``SpecDecodeCheckpoints`` docstring. ``page_padding`` elements after each
    block make its page not a whole number of rows, as vLLM's padded hybrid pages are.
    """
    generator = torch.Generator(device="cpu").manual_seed(seed)
    rows = width - 1 + num_drafts
    blocks = torch.randperm(sequences + 3, generator=generator)[:sequences].int() + 1
    blocks[1] = 0
    accepted = torch.randint(1, num_drafts + 2, (sequences,), generator=generator, dtype=torch.int32)
    accepted[0], accepted[2] = num_drafts + 1, 1
    lengths = torch.randint(1, num_drafts + 2, (sequences,), generator=generator)
    lengths[4], lengths[-1] = num_drafts + 3, 0
    cu_seqlens = torch.ones(sequences + 1, dtype=torch.int32)
    cu_seqlens[1:] += lengths.cumsum(0).int()
    x = torch.randn(int(cu_seqlens[-1]) + 2, channels, generator=generator).to("cuda", dtype)
    weight = (torch.randn(channels, width, generator=generator) * 0.5).to("cuda", dtype)
    num_blocks = sequences + 4
    page = rows * channels + page_padding
    pages = torch.randn(num_blocks, page, generator=generator).to("cuda", dtype)
    buffer = pages[:, : rows * channels].unflatten(1, (rows, channels))
    blocks, accepted, cu_seqlens = blocks.cuda(), accepted.cuda(), cu_seqlens.cuda()
    slot = math.gcd(page, channels)
    num_slots = ((num_blocks - 1) * page + (rows - width + 1) * channels) // slot + 1
    state = buffer.as_strided((num_slots, width - 1, channels), (slot, channels, 1))
    live = (blocks > 0)[:, None]
    first = blocks * (page // slot)
    state_indices = torch.where(live[:, 0], first + (accepted - 1) * (channels // slot), 0)
    steps = torch.arange(num_drafts + 1, device="cuda", dtype=torch.int32) * (channels // slot)
    checkpoint_slots = torch.where(live, first[:, None] + steps, 0)
    return (
        x,
        weight,
        buffer,
        blocks,
        accepted,
        state,
        state_indices,
        SpecDecodeCheckpoints(cu_seqlens, checkpoint_slots),
    )


def _clone_pool(state, base):
    """Copy the storage behind ``base`` and return both views of it; cloning a view would drop its
    overlaps or page padding."""
    storage = base.as_strided((base.untyped_storage().nbytes() // base.element_size(),), (1,), 0).clone()
    return storage.as_strided(state.shape, state.stride()), storage.as_strided(base.shape, base.stride())


def _sliding_reference(x, weight, buffer, blocks, accepted, cu_seqlens, activation):
    """vLLM's sliding-history semantics in float64, independent of checkpoint slots.

    A row reads ``W - 1`` rows of its block from ``accepted - 1`` and rewrites the block from row
    zero as the last ``W - 2`` history rows followed by its inputs; inputs past the block are not
    saved. Null blocks and padding rows produce zeros.
    """
    width, rows = weight.shape[1], buffer.shape[1]
    output = torch.zeros(x.shape, dtype=torch.float64, device=x.device)
    expected = buffer.clone()
    taps = weight.double()
    bounds = cu_seqlens.tolist()
    for sequence, block in enumerate(blocks.tolist()):
        start, end = bounds[sequence], bounds[sequence + 1]
        offset = int(accepted[sequence]) - 1
        if block <= 0:
            continue
        window = torch.cat([buffer[block, offset : offset + width - 1], x[start:end]])
        for step in range(end - start):
            output[start + step] = (window[step : step + width].double().T * taps).sum(-1)
        saved = window[1:][:rows] if end > start else window[:0]
        expected[block, : saved.shape[0]] = saved
    if activation == "silu":
        output = F.silu(output)
    return output, expected


def _assert_spec_output(actual, expected, activation):
    """Rows the reference zeroes (padding and null read slots) are exactly zero; the rest match
    within one rounding step of the storage dtype. FP32 SiLU uses the registry's fast tanh."""
    zero_rows = (expected == 0).all(-1)
    assert zero_rows.any()
    assert not actual[zero_rows].any()
    tolerance = {torch.bfloat16: 1e-2, torch.float16: 1e-3}.get(actual.dtype, 2e-5 if activation == "silu" else 1e-6)
    torch.testing.assert_close(actual[~zero_rows].double(), expected[~zero_rows], rtol=tolerance, atol=tolerance)


def _spec_cases(dtypes):
    """Every dtype, width and activation at 1 and 3 drafts, then the other chunk sizes: a one-token
    chunk (0 drafts), a full 8-token chunk whose longest row spills into a second one (7), and a
    checkpoint table that itself spans two chunks (9)."""
    return [
        *itertools.product(dtypes, (2, 3, 4), (1, 3), ("silu", None)),
        *itertools.product((torch.bfloat16,), (2, 4), (0, 7, 9), ("silu",)),
    ]


@pytest.mark.parametrize(
    ("dtype", "width", "num_drafts", "activation"), _spec_cases((torch.bfloat16, torch.float16, torch.float32))
)
def test_short_conv_spec_decode_matches_reference(
    deterministic_algorithms, monkeypatch, dtype, width, num_drafts, activation
):
    """Each token's history lands in its checkpoint slot; edge rows zero their output or save
    nothing, and no write leaves the named slots."""
    # The output starts as NaN, so a row the kernel leaves unwritten cannot match the zeros.
    monkeypatch.setattr(torch.utils.deterministic, "fill_uninitialized_memory", True)
    x, weight, state, storage, state_indices, spec_decode = _spec_inputs(
        dtype=dtype, width=width, num_drafts=num_drafts
    )
    expected, expected_state = _spec_reference(x, weight, state, state_indices, spec_decode, activation)
    initial_storage = storage.clone()

    actual = causal_conv1d_decode(
        x, weight, state, activation=activation, state_indices=state_indices, spec_decode=spec_decode
    )

    _assert_spec_output(actual, expected, activation)
    torch.testing.assert_close(state, expected_state, rtol=0, atol=0)
    state_elements = state.shape[1] * state.shape[2]
    torch.testing.assert_close(storage[:, state_elements:], initial_storage[:, state_elements:], rtol=0, atol=0)


@pytest.mark.parametrize("page_padding", [0, 40])
@pytest.mark.parametrize(("dtype", "width", "num_drafts", "activation"), _spec_cases((torch.bfloat16, torch.float32)))
def test_short_conv_spec_decode_sliding_view_matches_vllm_layout(dtype, width, num_drafts, activation, page_padding):
    """Over a sliding view of a vLLM-style buffer, rows resume after any accepted prefix and
    leave every block exactly as vLLM's sliding-history update does, also with pages that are
    not a whole number of rows (slots half a row apart)."""
    x, weight, buffer, blocks, accepted, state, state_indices, spec_decode = _sliding_inputs(
        dtype=dtype, width=width, num_drafts=num_drafts, page_padding=page_padding
    )
    expected, expected_buffer = _sliding_reference(
        x, weight, buffer, blocks, accepted, spec_decode.cu_seqlens, activation
    )

    actual = causal_conv1d_decode(
        x, weight, state, activation=activation, state_indices=state_indices, spec_decode=spec_decode
    )

    _assert_spec_output(actual, expected, activation)
    torch.testing.assert_close(buffer, expected_buffer, rtol=0, atol=0)


def test_short_conv_spec_decode_zeroes_padding_longer_than_the_batch(deterministic_algorithms, monkeypatch):
    """A CUDA Graph captured at a large capacity leaves more padding rows than sequences, so each
    CTA zeroes several of them on both sides of the packed rows."""
    # The output starts as NaN, so a padding row the kernel skips cannot match the zeros.
    monkeypatch.setattr(torch.utils.deterministic, "fill_uninitialized_memory", True)
    channels, leading, trailing = 80, 8, 11
    cu_seqlens = torch.tensor([0, 2, 3, 6], device="cuda", dtype=torch.int32) + leading
    x = torch.randn(leading + 6 + trailing, channels, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(channels, 4, device="cuda", dtype=x.dtype) * 0.5
    state = torch.randn(13, 3, channels, device="cuda", dtype=x.dtype)
    slots = torch.arange(1, 13, device="cuda", dtype=torch.int32).view(3, 4)
    spec_decode = SpecDecodeCheckpoints(cu_seqlens, slots[:, 1:])
    expected, expected_state = _spec_reference(x, weight, state, slots[:, 0], spec_decode, "silu")
    actual = causal_conv1d_decode(
        x, weight, state, activation="silu", state_indices=slots[:, 0], spec_decode=spec_decode
    )
    _assert_spec_output(actual, expected, "silu")
    torch.testing.assert_close(state, expected_state, rtol=0, atol=0)


@pytest.mark.parametrize("page_padding", [0, 40])
def test_short_conv_spec_decode_sliding_view_writes_tokens_in_order(page_padding):
    """Non-consecutive checkpoints of a sliding view take full writes, and where they overlap the
    later token wins, bitwise as the reference: a null slot between slots two apart and between
    consecutive ones (``[s, 0, s + 1]``, whose third token must not assume the second wrote the
    rows they share), a slot two rows on, and a slot before the previous one."""
    width, channels = 4, 64
    x, weight, buffer, _, _, state, state_indices, spec_decode = _sliding_inputs(
        dtype=torch.bfloat16, width=width, num_drafts=3, channels=channels, page_padding=page_padding
    )
    row = channels // state.stride(0)
    table = spec_decode.checkpoint_slots.clone()
    table[0, 1] = 0
    table[2, 2] = table[2, 1] + 2 * row
    table[3, 3] = table[3, 2] - row
    table[4, 1], table[4, 2] = 0, table[4, 0] + row
    spec_decode = SpecDecodeCheckpoints(spec_decode.cu_seqlens, table)
    reference_state, reference_buffer = _clone_pool(state, buffer)
    kwargs = {"activation": "silu", "state_indices": state_indices, "spec_decode": spec_decode}
    expected = causal_conv1d_decode(x, weight, reference_state, impl="reference", **kwargs)
    actual = causal_conv1d_decode(x, weight, state, **kwargs)
    torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)
    # The slots also cover any page padding.
    assert_bitwise((buffer, state), (reference_buffer, reference_state), "pool")


@pytest.mark.parametrize(
    ("dtype", "channels", "config", "slot_padding"),
    [
        pytest.param(torch.bfloat16, 4096, None, 8, id="default-channel-pairs"),
        pytest.param(torch.bfloat16, 8192, None, 8, id="default-16B-groups"),
        pytest.param(torch.bfloat16, 4096, ShortConvConfig(128, 8, 1), 1, id="16B-odd-slot-stride"),
        pytest.param(torch.float32, 4096, ShortConvConfig(128, 4, 1), 8, id="fp32-16B"),
        pytest.param(torch.bfloat16, 96, ShortConvConfig(64, 8, 1), 8, id="partial-block"),
        pytest.param(torch.bfloat16, 8192, None, None, id="sliding-default-16B-groups"),
    ],
)
def test_short_conv_spec_decode_channel_groups(dtype, channels, config, slot_padding):
    """Vector channel groups over many channel blocks, including the default schedules once
    ``N * C > 65536`` and ``> 262144``, and 16-byte groups over slots whose stride is not a vector
    multiple. ``slot_padding=None`` is a sliding view."""
    sequences = 24 if channels == 4096 else 40
    if config is None:
        expected = 2 if sequences * channels <= 262144 else 8
        assert cute_backend._spec_decode_config(channels, sequences, 2).channels_per_thread == expected
    if slot_padding is None:
        x, weight, storage, blocks, accepted, state, state_indices, spec_decode = _sliding_inputs(
            dtype=dtype, width=4, num_drafts=3, sequences=sequences, channels=channels
        )
        expected, expected_storage = _sliding_reference(
            x, weight, storage, blocks, accepted, spec_decode.cu_seqlens, "silu"
        )
    else:
        x, weight, state, storage, state_indices, spec_decode = _spec_inputs(
            dtype=dtype, width=4, num_drafts=3, sequences=sequences, channels=channels, slot_padding=slot_padding
        )
        expected, expected_state = _spec_reference(x, weight, state, state_indices, spec_decode, "silu")
        expected_storage = storage.clone()
        expected_storage[:, : 3 * channels] = expected_state.flatten(1)
    actual = causal_conv1d_decode(
        x,
        weight,
        state,
        activation="silu",
        state_indices=state_indices,
        spec_decode=spec_decode,
        kernel_options=None if config is None else {"backend": "warpdrive", "forward_config": config},
    )
    _assert_spec_output(actual, expected, "silu")
    torch.testing.assert_close(storage, expected_storage, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("layout", ["row_pitch", "odd_row_pitch", "misaligned", "expanded_tokens"])
def test_short_conv_spec_decode_reads_strided_input_in_place(monkeypatch, dtype, layout):
    """Verify channel-contiguous rows in place, bitwise equal to their contiguous copy.

    Row-pitched and expanded rows keep the vector signature; odd pitches and misaligned
    storage take the element-aligned one.
    """
    _, weight, state, _, state_indices, spec_decode = _spec_inputs(dtype=dtype, width=4, num_drafts=3)
    _, x = _strided_input(layout, (int(spec_decode.cu_seqlens[-1]) + 2, weight.shape[0]), dtype)
    kwargs = {
        "activation": "silu",
        "state_indices": state_indices,
        "spec_decode": spec_decode,
        "kernel_options": {"backend": "warpdrive", "forward_config": ShortConvConfig(64, 4, 1)},
    }
    expected_state = state.clone()
    expected = causal_conv1d_decode(x.clone(memory_format=torch.contiguous_format), weight, expected_state, **kwargs)
    launches = _record_input_launches(monkeypatch, cute_backend._compile_spec_decode)
    actual = causal_conv1d_decode(x, weight, state, **kwargs)

    assert actual.is_contiguous()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(state, expected_state, rtol=0, atol=0)
    _assert_input_launches(launches, x, general=layout in ("odd_row_pitch", "misaligned"))


def test_short_conv_spec_decode_forced_int64_matches_default(monkeypatch):
    """Widen row-pitched input, output and strided slot-table addresses without changing bits."""
    compile_fn = forward._compile_spec_decode
    compile_fn.cache_clear()
    _, weight, state, _, state_indices, spec_decode = _spec_inputs(dtype=torch.bfloat16, width=4, num_drafts=3)
    _, x = _strided_input("row_pitch", (int(spec_decode.cu_seqlens[-1]) + 2, weight.shape[0]), torch.bfloat16)
    kwargs = {"activation": "silu", "state_indices": state_indices, "spec_decode": spec_decode}
    expected_state = state.clone()
    expected = causal_conv1d_decode(x, weight, expected_state, **kwargs)
    monkeypatch.setattr(cute_backend, "requires_int64_abi", lambda *tensors: True)
    actual = causal_conv1d_decode(x, weight, state, **kwargs)

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(state, expected_state, rtol=0, atol=0)
    assert compile_fn.cache_info().currsize == 2


def test_short_conv_spec_decode_reuses_compile_across_counts():
    """Token, row and slot counts, draft counts within one chunk bucket, and the slot stride are
    runtime values: one compile per grid variant, correct on both sides of the 65535-row grid
    limit, for padded and sliding pools alike."""
    compile_fn = forward._compile_spec_decode
    compile_fn.cache_clear()
    width, channels = 4, 32
    weight = torch.randn(channels, width, device="cuda", dtype=torch.bfloat16) * 0.5
    options = {"backend": "warpdrive", "forward_config": ShortConvConfig(32, 1, 1)}
    for index, (sequences, specializations) in enumerate(_SEQUENCE_COUNT_CLASSES):
        num_drafts = 2 + index % 2  # 3- and 4-column tables share the 4-token chunk
        row_tokens = num_drafts + 1
        if index % 2:
            # Sliding view of a [blocks, L, C] buffer: each row's checkpoints are consecutive.
            rows = width - 1 + num_drafts
            buffer = torch.randn(sequences + 1, rows, channels, device="cuda").bfloat16()
            state = buffer.as_strided(
                ((sequences + 1) * rows - (width - 2), width - 1, channels), (channels, channels, 1)
            )
            blocks = (torch.randperm(sequences, device="cuda") + 1).int()
            accepted = torch.randint(1, row_tokens + 1, (sequences,), device="cuda").int()
            read = blocks * rows + accepted - 1
            table = blocks[:, None] * rows + torch.arange(row_tokens, device="cuda", dtype=torch.int32)
        else:
            slots = sequences * (row_tokens + 1) + 1 + sequences % 5
            state = torch.randn(slots, width - 1, channels, device="cuda").bfloat16()
            ids = (torch.randperm(slots - 1, device="cuda")[: sequences * (row_tokens + 1)] + 1).int()
            read, table = ids[:sequences], ids[sequences:].view(sequences, row_tokens)
        cu_seqlens = torch.arange(sequences + 1, device="cuda", dtype=torch.int32) * row_tokens
        tokens = sequences * row_tokens
        x = torch.randn(tokens + sequences % 3, channels, device="cuda").bfloat16()
        reference_base = (buffer if index % 2 else state).clone()
        reference_state = reference_base.as_strided(state.shape, state.stride()) if index % 2 else reference_base
        kwargs = {"activation": "silu", "state_indices": read, "spec_decode": SpecDecodeCheckpoints(cu_seqlens, table)}
        expected = causal_conv1d_decode(x, weight, reference_state, impl="reference", **kwargs)
        actual = causal_conv1d_decode(x, weight, state, kernel_options=options, **kwargs)
        torch.testing.assert_close(actual[:tokens], expected[:tokens], rtol=2e-2, atol=2e-2)
        assert not actual[tokens:].any(), sequences
        assert_bitwise((buffer if index % 2 else state,), (reference_base,), "state")
        assert compile_fn.cache_info().currsize == specializations, sequences


def _spec_pool(page_padding: int | None, *, sequences: int = 8, seed: int = 0):
    """Verify rows over a sliding view, or a padded pool for ``page_padding=None``, plus the buffer
    that owns the pool."""
    sizes = {"dtype": torch.bfloat16, "width": 4, "num_drafts": 3, "sequences": sequences, "seed": seed}
    if page_padding is None:
        x, weight, state, base, state_indices, spec_decode = _spec_inputs(**sizes)
    else:
        x, weight, base, _, _, state, state_indices, spec_decode = _sliding_inputs(**sizes, page_padding=page_padding)
    return x, weight, state, base, state_indices, spec_decode


@pytest.mark.parametrize("page_padding", [None, 0, 40], ids=["padded", "sliding", "sliding-pages"])
def test_short_conv_spec_decode_fullgraph(fresh_compile_cache, page_padding):
    """The speculative path traces into one dynamic graph that matches eager bitwise, also when the
    mutated pool's slots overlap."""
    compiled = torch.compile(causal_conv1d_decode, fullgraph=True, dynamic=True)
    with torch._dynamo.config.patch(error_on_recompile=True):
        for sequences in (7, 11):  # neither equals W - 1 or the table width, which duck sizing would tie
            x, weight, state, base, state_indices, spec_decode = _spec_pool(
                page_padding, sequences=sequences, seed=sequences
            )
            kwargs = {"activation": "silu", "state_indices": state_indices, "spec_decode": spec_decode}
            expected_state, expected_base = _clone_pool(state, base)
            expected = causal_conv1d_decode(x, weight, expected_state, **kwargs)
            actual = compiled(x, weight, state, **kwargs)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            assert_bitwise((base, state), (expected_base, expected_state), "pool")


@pytest.mark.parametrize("width", [2, 4])
def test_short_conv_spec_decode_checked_build(monkeypatch, width):
    """A bounds-checked build (warpdrive ``checked=True``) matches the references on rows with no,
    one, partial, full and past-the-table token counts, plus padding rows, over a padded pool
    and a sliding view."""
    build = forward.CausalConv1dSpecDecode.get_or_build
    built = []

    def build_checked(*args, **kwargs):
        built.append(build(*args, checked=True, **kwargs))
        return built[-1]

    monkeypatch.setattr(forward.CausalConv1dSpecDecode, "get_or_build", build_checked)
    x, weight, state, _, state_indices, spec_decode = _spec_inputs(dtype=torch.bfloat16, width=width, num_drafts=3)
    expected, expected_state = _spec_reference(x, weight, state, state_indices, spec_decode, "silu")
    actual = causal_conv1d_decode(
        x, weight, state, activation="silu", state_indices=state_indices, spec_decode=spec_decode
    )
    _assert_spec_output(actual, expected, "silu")
    torch.testing.assert_close(state, expected_state, rtol=0, atol=0)

    x, weight, buffer, blocks, accepted, state, state_indices, spec_decode = _sliding_inputs(
        dtype=torch.bfloat16, width=width, num_drafts=3
    )
    expected, expected_buffer = _sliding_reference(x, weight, buffer, blocks, accepted, spec_decode.cu_seqlens, "silu")
    actual = causal_conv1d_decode(
        x, weight, state, activation="silu", state_indices=state_indices, spec_decode=spec_decode
    )
    _assert_spec_output(actual, expected, "silu")
    torch.testing.assert_close(buffer, expected_buffer, rtol=0, atol=0)
    assert built
    for op in built:
        assert op.checked
        checks = op.checks()
        assert not checks.channels and not checks.aliases and not checks.fences, op.describe()


def test_short_conv_spec_decode_steps_equal_dense_conv_over_accepted_tokens():
    """Chained verify steps over a sliding view reproduce one dense convolution over the
    accepted stream, including after rows shorter than ``num_drafts + 1`` leave stale rows at the
    end of the block."""
    torch.manual_seed(3)
    width, num_drafts, channels = 4, 3, 64
    rows = width - 1 + num_drafts
    lengths = (4, 2, 1, 3, 4, 1, 2, 4, 3)
    keeps = (2, 2, 1, 3, 1, 1, 2, 4, 2)
    weight = torch.randn(channels, width, device="cuda", dtype=torch.float32) * 0.5
    buffer = torch.zeros(2, rows, channels, device="cuda")
    state = buffer.as_strided((2 * rows - (width - 2), width - 1, channels), (channels, channels, 1))
    checkpoint_slots = rows + torch.arange(num_drafts + 1, device="cuda", dtype=torch.int32)[None]
    cu_seqlens = torch.zeros(2, device="cuda", dtype=torch.int32)
    state_indices = torch.tensor([rows + width - 2], device="cuda", dtype=torch.int32)
    stream, outputs = [], []
    for length, keep in zip(lengths, keeps, strict=True):
        x = torch.randn(length, channels, device="cuda")
        cu_seqlens[1] = length
        out = causal_conv1d_decode(
            x,
            weight,
            state,
            activation="silu",
            state_indices=state_indices,
            spec_decode=SpecDecodeCheckpoints(cu_seqlens, checkpoint_slots),
        )
        stream.append(x[:keep])
        outputs.append(out[:keep])
        state_indices.fill_(rows + keep - 1)

    dense = causal_conv1d(torch.cat(stream).unsqueeze(0), weight, activation="silu")[0]
    torch.testing.assert_close(torch.cat(outputs), dense, rtol=2e-5, atol=2e-5)


def test_short_conv_spec_decode_cuda_graph_replays_new_routing():
    """Read slots, checkpoint slots, and row offsets are read on device at replay.

    The replay reverses the row lengths and starts the rows at token zero, so the leading
    padding token joins a row, every row moves, and a trailing token becomes padding.
    """
    x, weight, state, _, state_indices, spec_decode = _spec_inputs(dtype=torch.bfloat16, width=4, num_drafts=3)
    cu_seqlens, table = spec_decode
    state_indices = state_indices.clone()
    kwargs = {"activation": "silu", "state_indices": state_indices, "spec_decode": spec_decode}
    causal_conv1d_decode(x, weight, state.clone(), **kwargs)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = causal_conv1d_decode(x, weight, state, **kwargs)

    lengths = cu_seqlens.diff().flip(0)
    cu_seqlens[0] = 0
    cu_seqlens[1:] = lengths.cumsum(0)
    state_indices.copy_(state_indices.flip(0))
    table.copy_(table.flip(0, 1))
    initial_state = state.clone()
    graph.replay()

    expected, expected_state = _spec_reference(x, weight, initial_state, state_indices, spec_decode, "silu")
    _assert_spec_output(captured, expected, "silu")
    torch.testing.assert_close(state, expected_state, rtol=0, atol=0)


# opcheck's functionalization clones the pool, and cloning slots less than a row apart reorders its
# strides, which the operator rejects. The fullgraph test covers that layout through Inductor.
@pytest.mark.parametrize("page_padding", [None, 0], ids=["padded", "sliding"])
def test_short_conv_spec_decode_custom_op_registration(page_padding):
    x, weight, state, base, state_indices, (cu_seqlens, table) = _spec_pool(page_padding)
    checked_state, _ = _clone_pool(state, base)
    torch.library.opcheck(
        _spec_decode_op, (x, weight, checked_state, state_indices, cu_seqlens, table), {"activation": "silu"}
    )
    # Like the other in-place operators, the op bumps the pool's autograd version.
    version = state._version
    _spec_decode_op(x, weight, state, state_indices, cu_seqlens, table, activation="silu")
    assert state._version == version + 1


def test_short_conv_spec_decode_validates_inputs():
    x, weight, state, storage, state_indices, spec_decode = _spec_inputs(dtype=torch.bfloat16, width=4, num_drafts=3)
    cu_seqlens, table = spec_decode
    kwargs = {"state_indices": state_indices, "spec_decode": spec_decode}
    with pytest.raises(ValueError, match="has_initial_state"):
        causal_conv1d_decode(
            x, weight, state, has_initial_state=torch.ones_like(state_indices, dtype=torch.bool), **kwargs
        )
    with pytest.raises(ValueError, match="state_indices"):
        causal_conv1d_decode(x, weight, state, spec_decode=spec_decode)
    # The custom op validates on its own, including one read slot per row and a 2-D table.
    with pytest.raises(ValueError, match="state_indices must be int32"):
        causal_conv1d_decode(x, weight, state, state_indices=table, spec_decode=spec_decode)
    with pytest.raises(ValueError, match="checkpoint_slots must be int32"):
        causal_conv1d_decode(
            x, weight, state, state_indices=state_indices, spec_decode=SpecDecodeCheckpoints(cu_seqlens, table[:, 0])
        )
    with pytest.raises(ValueError, match="forward_config"):
        _spec_decode_op(x, weight, state, state_indices, cu_seqlens, table, [48, 1, 1])
    with pytest.raises(ValueError, match="state must have shape"):
        causal_conv1d_decode(x, weight, state[:, :2], **kwargs)
    # Overlapping slots must be a divisor of a row (80 channels) apart.
    for slot_stride in (160, 48):
        overlapping = storage.flatten()[: 10 * 2 * 80 + 80].as_strided((10, 3, 80), (slot_stride, 80, 1))
        with pytest.raises(ValueError, match="must not overlap"):
            causal_conv1d_decode(x, weight, overlapping, **kwargs)
    with pytest.raises(ValueError, match="must not alias"):
        causal_conv1d_decode(storage.flatten()[: x.numel()].view_as(x), weight, state, **kwargs)
    with pytest.raises(ValueError, match="activation"):
        causal_conv1d_decode(x, weight, state, activation="relu", **kwargs)
    # A fake or traced call fails like the kernel launch.
    with FakeTensorMode() as mode:
        fakes = [mode.from_tensor(tensor) for tensor in (x, weight, state, state_indices, cu_seqlens, table)]
        with pytest.raises(ValueError, match="unknown activation 'relu'"):
            _spec_decode_op(*fakes, activation="relu")
    # No other fused backend runs speculative decode, so the error must not suggest one.
    strided_weight = weight.t().contiguous().t()
    with pytest.raises(ValueError, match="requires a contiguous weight") as error:
        causal_conv1d_decode(x, strided_weight, state, **kwargs)
    assert "fused" not in str(error.value)
