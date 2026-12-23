"""Tests for the short-convolution contract and the runtime dispatch of the public operations.

The numerical tests call the public operations with ``impl="reference"`` and run on any device;
the training contract also runs on CUDA through each fused backend. References convolve every
sequence independently in FP64 from its explicit history.
"""

import contextlib
import functools
import importlib.util
import sys
from itertools import pairwise
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from short_conv_testing import KERNEL_BACKENDS
from torch._subclasses.fake_tensor import FakeTensorMode

from attn_gym.linear import short_conv
from attn_gym.linear.short_conv import (
    ShortConvConfig,
    api,
    causal_conv1d,
    causal_conv1d_decode,
    paged_causal_conv1d,
)
from attn_gym.linear.short_conv import ops as short_conv_ops
from attn_gym.linear.types import Impl, SpecDecodeCheckpoints
from attn_gym.testing import assert_bitwise
from attn_gym.testing.kda import assert_low_precision_accuracy, cumulative_sequence_offsets

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
requires_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

# ``causal_conv1d`` arguments selecting each implementation held to the training contract's FP32
# error budget. CuTeDSL's fast-math SiLU is tested against its own budget in test_short_conv_cute.py.
TRAINING_BACKENDS = {
    "reference": {"impl": "reference"},
    "triton": pytest.param({"kernel_options": {"backend": "fused"}}, marks=requires_gpu),
}


def _assert_close(actual, expected, dtype, name, low=None):
    """Bound pointwise and RMS error by the error of ``low`` (default ``expected``) rounded to ``dtype``."""
    actual, expected = actual.cpu(), expected.cpu()
    low = expected if low is None else low.cpu()
    assert_low_precision_accuracy(actual, expected, low.to(dtype), name, source_dtype=dtype)


def _convolve(extended, weight, activation):
    """Convolve one ``[L + W - 1, C]`` sequence that starts with its ``W - 1`` history."""
    output = F.conv1d(extended.t()[None], weight[:, None], groups=extended.shape[1])[0].t()
    return F.silu(output) if activation == "silu" else output


def _reference(x, weight, cu_seqlens, initial_state, activation="silu"):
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
            output[batch, start:end] = _convolve(extended, weight, activation)
        final_states.append(extended[extended.shape[0] - (width - 1) :])
    return output, torch.stack(final_states)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("width", [1, 4])
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("with_history", [False, True])
@pytest.mark.parametrize("backend", TRAINING_BACKENDS.values(), ids=TRAINING_BACKENDS)
def test_forward_backward_and_final_state_match_reference(backend, with_history, packed, width, dtype):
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
    _check_against_fp64(backend, x, weight, cu_seqlens, history if with_history else None, "silu", active)


def _check_against_fp64(backend, x, weight, cu_seqlens, history, activation, active):
    """Check output, final state and every gradient against the FP64 reference.

    Rows past ``active`` get a NaN cotangent, which must not reach any gradient.
    """
    dtype = x.dtype
    inputs = [tensor.detach().requires_grad_() for tensor in (x, weight, history) if tensor is not None]

    def history_of(tensors):
        return tensors[2] if history is not None else None

    output, final_state = causal_conv1d(
        *inputs[:2],
        activation=activation,
        cu_seqlens=cu_seqlens,
        initial_state=history_of(inputs),
        return_final_state=True,
        **backend,
    )
    assert output.shape == x.shape and output.dtype == dtype and output.is_contiguous()
    references = [tensor.detach().double().requires_grad_() for tensor in inputs]
    expected, expected_final = _reference(*references[:2], cu_seqlens, history_of(references), activation)
    # The reference evaluated in FP32 sets the error budget: the FP64 reference rounded to FP32
    # leaves no room for FP32 arithmetic. It runs on the CPU because CUDA convolutions may use TF32.
    lows = [tensor.detach().cpu().float().requires_grad_() for tensor in inputs]
    low, low_final = _reference(*lows[:2], cu_seqlens, history_of(lows), activation)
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


# Shapes that cross the Triton backward's 64-row weight-gradient chunks and its channel tiles.
DENSE = {"batch": 2, "tokens": 150, "channels": 300, "width": 4}
PACKED = {"tokens": 160, "channels": 260, "width": 3, "lengths": [0, 1, 3, 64, 0, 70]}


@requires_gpu
@pytest.mark.parametrize(
    ("shape", "dtype", "activation"),
    [
        (DENSE, torch.bfloat16, "silu"),
        (DENSE, torch.float32, "silu"),
        (PACKED, torch.float16, "silu"),
        # The backward without an activation is a separate kernel specialization.
        (PACKED, torch.bfloat16, None),
    ],
    ids=["dense-bf16", "dense-fp32", "packed-fp16", "packed-bf16-no-activation"],
)
def test_chunked_and_channel_tiled_inputs_match_reference(shape, dtype, activation):
    lengths = shape.get("lengths")
    cu_seqlens = None
    if lengths is None:
        x = torch.randn(shape["batch"], shape["tokens"], shape["channels"], device=DEVICE, dtype=dtype)
        sequences, active = shape["batch"], shape["tokens"]
    else:
        cu_seqlens = cumulative_sequence_offsets(lengths, device=DEVICE)
        x = torch.randn(1, shape["tokens"], shape["channels"], device=DEVICE, dtype=dtype)
        sequences, active = len(lengths), sum(lengths)
        x[:, active:] = float("nan")
    weight = torch.randn(shape["channels"], shape["width"], device=DEVICE, dtype=dtype)
    history = torch.randn(sequences, shape["width"] - 1, shape["channels"], device=DEVICE, dtype=dtype)
    _check_against_fp64({"kernel_options": {"backend": "fused"}}, x, weight, cu_seqlens, history, activation, active)


@pytest.mark.parametrize("backend", TRAINING_BACKENDS.values(), ids=TRAINING_BACKENDS)
def test_token_major_input_split_across_calls_matches_one_call(backend):
    """The final state of a token-major view, here rows of the input itself, is contiguous, so it
    resumes the next call directly."""
    x = torch.randn(10, 2, 16, device=DEVICE).transpose(0, 1)
    weight = torch.randn(16, 4, device=DEVICE)

    def convolve(part, state):
        return causal_conv1d(part, weight, activation="silu", initial_state=state, return_final_state=True, **backend)

    whole, whole_state = convolve(x, None)
    head, carried = convolve(x[:, :4], None)
    assert carried.is_contiguous()
    tail, tail_state = convolve(x[:, 4:], carried)
    assert_bitwise((torch.cat((head, tail), dim=1), tail_state), (whole, whole_state))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("backend", TRAINING_BACKENDS.values(), ids=TRAINING_BACKENDS)
def test_negative_zeros_keep_their_sign(backend, dtype):
    """The gradient dependencies on a replaced or empty history never turn -0.0 into +0.0."""
    x = torch.full((2, 5, 16), -0.0, device=DEVICE, dtype=dtype)
    # Width one: an empty history equals none.
    weight = torch.ones(16, 1, device=DEVICE, dtype=dtype)
    with_empty = causal_conv1d(x, weight, initial_state=x[:, :0].clone(), **backend)
    assert_bitwise([with_empty], [causal_conv1d(x, weight, **backend)])
    assert with_empty.signbit().all()
    # Width two: a carried -0.0 history resumes with the bits of one call.
    weight = torch.ones(16, 2, device=DEVICE, dtype=dtype)
    history = torch.full((2, 1, 16), -0.0, device=DEVICE, dtype=dtype)
    whole = causal_conv1d(x, weight, initial_state=history, **backend)
    head, carried = causal_conv1d(x[:, :2], weight, initial_state=history, return_final_state=True, **backend)
    assert carried.signbit().all()
    tail = causal_conv1d(x[:, 2:], weight, initial_state=carried, **backend)
    assert_bitwise([torch.cat((head, tail), dim=1)], [whole])
    assert whole.signbit().all()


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


def _spec_decode_inputs(dtype, width, num_drafts, device=DEVICE):
    """Ragged verify rows over a padded pool and a strided slot table with every edge row.

    Row 2 has a null read slot, row 3 a null checkpoint slot for its second token, row 5 two
    tokens more than its table holds, row 6 checkpoints its first token to its read slot, and the
    last row is empty. One padding token precedes the rows and two follow them; slot padding must
    stay untouched.
    """
    generator = torch.Generator().manual_seed(width * 10 + num_drafts)
    sequences, channels, table_width = 8, 20, num_drafts + 1
    slots = sequences * (table_width + 1) + 3
    lengths = torch.randint(1, table_width + 1, (sequences,), generator=generator)
    lengths[0], lengths[3], lengths[5], lengths[-1] = table_width, table_width, table_width + 2, 0
    cu_seqlens = torch.ones(sequences + 1, dtype=torch.int32)
    cu_seqlens[1:] += lengths.cumsum(0).int()
    table = torch.zeros(sequences, table_width + 2, dtype=torch.int32)
    ids = torch.randperm(slots - 1, generator=generator)[: sequences * (table_width + 1)] + 1
    table[:, : table_width + 1] = ids.view(sequences, table_width + 1).int()
    table[2, 0], table[3, 2], table[6, 1] = 0, 0, table[6, 0]
    x = torch.randn(int(cu_seqlens[-1]) + 2, channels, generator=generator, dtype=dtype)
    weight = torch.randn(channels, width, generator=generator, dtype=dtype)
    storage = torch.randn(slots, (width - 1) * channels + 3, generator=generator, dtype=dtype)
    x, weight, storage, table, cu_seqlens = (tensor.to(device) for tensor in (x, weight, storage, table, cu_seqlens))
    state = storage[:, : (width - 1) * channels].view(slots, width - 1, channels)
    return x, weight, storage, state, table[:, 0], SpecDecodeCheckpoints(cu_seqlens, table[:, 1 : table_width + 1])


def _spec_decode_reference(x, weight, state, state_indices, spec_decode, activation):
    """Per-row FP64 outputs and checkpoints, every history read before any write; null read
    slots output zeros and save nothing, and tokens past the table save nothing."""
    width = weight.shape[1]
    output = torch.zeros(x.shape, dtype=torch.float64)
    expected_state = state.clone()
    bounds, table = spec_decode.cu_seqlens.tolist(), spec_decode.checkpoint_slots.tolist()
    for row, slot in enumerate(state_indices.tolist()):
        start, end = bounds[row], bounds[row + 1]
        if slot <= 0 or start == end:
            continue
        window = torch.cat((state[slot], x[start:end]))
        output[start:end] = _convolve(window.double(), weight.double(), activation)
        for step, checkpoint in enumerate(table[row][: end - start]):
            if checkpoint > 0:
                expected_state[checkpoint] = window[step + 1 : step + width]
    return output, expected_state


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("activation", [None, "silu"])
@pytest.mark.parametrize(("width", "num_drafts"), [(2, 1), (4, 3)])
def test_spec_decode_saves_each_token_checkpoint(width, num_drafts, activation, dtype):
    x, weight, storage, state, slots, spec_decode = _spec_decode_inputs(dtype, width, num_drafts)
    expected, expected_state = _spec_decode_reference(
        x.cpu(),
        weight.cpu(),
        state.cpu(),
        slots.cpu(),
        SpecDecodeCheckpoints(*(t.cpu() for t in spec_decode)),
        activation,
    )
    expected_storage = storage.cpu().clone()
    expected_storage[:, : state[0].numel()].view_as(expected_state).copy_(expected_state)
    output = causal_conv1d_decode(
        x, weight, state, activation=activation, state_indices=slots, spec_decode=spec_decode, impl="reference"
    )
    assert output.dtype == dtype and output.shape == x.shape
    zero_rows = (expected == 0).all(-1)
    assert zero_rows.any() and not output.cpu()[zero_rows].any()
    _assert_close(output, expected.to(dtype), dtype, "output", low=expected)
    torch.testing.assert_close(storage.cpu(), expected_storage, rtol=0, atol=0)


def _sliding_view(buffer, width):
    """View a ``[num_blocks, L, C]`` buffer as ``[W - 1, C]`` slots one row apart."""
    blocks, rows, channels = buffer.shape
    return buffer.as_strided((blocks * rows - (width - 2), width - 1, channels), (channels, channels, 1))


def test_spec_decode_sliding_view_steps_equal_one_convolution_over_accepted_tokens():
    """Chained verify steps over a sliding view of a vLLM-style buffer reproduce one convolution
    over the accepted stream, including after rows shorter than ``num_drafts + 1`` leave stale rows
    at the end of the block, and checkpoint over the read slot."""
    torch.manual_seed(3)
    width, num_drafts, channels = 4, 3, 16
    rows = width - 1 + num_drafts
    weight = torch.randn(channels, width, device=DEVICE)
    buffer = torch.zeros(2, rows, channels, device=DEVICE)
    checkpoint_slots = rows + torch.arange(num_drafts + 1, device=DEVICE, dtype=torch.int32)[None]
    cu_seqlens = torch.zeros(2, device=DEVICE, dtype=torch.int32)
    state_indices = torch.tensor([rows + width - 2], device=DEVICE, dtype=torch.int32)
    stream, outputs = [], []
    for length, keep in ((4, 2), (2, 2), (1, 1), (3, 3), (4, 1), (2, 2), (4, 4), (3, 2)):
        x = torch.randn(length, channels, device=DEVICE)
        cu_seqlens[1] = length
        output = causal_conv1d_decode(
            x,
            weight,
            _sliding_view(buffer, width),
            activation="silu",
            state_indices=state_indices,
            spec_decode=SpecDecodeCheckpoints(cu_seqlens, checkpoint_slots),
            impl="reference",
        )
        stream.append(x[:keep])
        outputs.append(output[:keep])
        state_indices.fill_(rows + keep - 1)
    dense = causal_conv1d(torch.cat(stream)[None], weight, activation="silu", impl="reference")[0]
    torch.testing.assert_close(torch.cat(outputs), dense, rtol=1e-5, atol=1e-5)


@requires_gpu
@pytest.mark.skipif(importlib.util.find_spec("cutlass") is None, reason="needs CuTeDSL")
@pytest.mark.parametrize("sliding", [False, True])
def test_spec_decode_reference_matches_cutedsl(sliding):
    """Both implementations write the pool bitwise alike; outputs agree to FP32 rounding."""
    x, weight, base, state, slots, spec_decode = _spec_decode_inputs(torch.float32, 4, 3)
    if sliding:
        # Each row's checkpoints start in a fresh block at a gap of L = 6 rows: consecutive slots
        # overlap, and a block's last checkpoint ends at the block's last row.
        rows, sequences = 6, slots.shape[0]
        base = torch.randn(sequences + 1, rows, x.shape[1], device=x.device)
        state = _sliding_view(base, 4)
        blocks = torch.arange(1, sequences + 1, device=x.device, dtype=torch.int32)
        slots = torch.where(slots > 0, blocks * rows + 1, 0)
        steps = torch.arange(4, device=x.device, dtype=torch.int32)
        spec_decode = SpecDecodeCheckpoints(spec_decode.cu_seqlens, blocks[:, None] * rows + steps)
    reference_base = base.clone()
    reference_state = reference_base.as_strided(state.shape, state.stride(), state.storage_offset())
    kwargs = {"activation": None, "state_indices": slots, "spec_decode": spec_decode}
    expected = causal_conv1d_decode(x, weight, reference_state, impl="reference", **kwargs)
    actual = causal_conv1d_decode(x, weight, state, kernel_options={"backend": "warpdrive"}, **kwargs)
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
    assert_bitwise((base,), (reference_base,), "state")


def test_spec_decode_rejects_unsupported_modes():
    x, weight, _, state, slots, spec_decode = _spec_decode_inputs(torch.float32, 4, 3)
    with pytest.raises(ValueError, match="has_initial_state"):
        causal_conv1d_decode(
            x,
            weight,
            state,
            state_indices=slots,
            has_initial_state=torch.ones_like(slots, dtype=torch.bool),
            spec_decode=spec_decode,
            impl="reference",
        )
    with pytest.raises(ValueError, match="state_indices"):
        causal_conv1d_decode(x, weight, state, spec_decode=spec_decode, impl="reference")
    with pytest.raises(ValueError, match="state must have shape"):
        causal_conv1d_decode(x, weight, state[:, :2], state_indices=slots, spec_decode=spec_decode, impl="reference")
    with pytest.raises(ValueError, match="checkpoint_slots must be int32"):
        flat = SpecDecodeCheckpoints(spec_decode.cu_seqlens, spec_decode.checkpoint_slots[:, 0])
        causal_conv1d_decode(x, weight, state, state_indices=slots, spec_decode=flat, impl="reference")


@requires_gpu
def test_spec_decode_has_no_triton_kernel(monkeypatch):
    x, weight, _, state, slots, spec_decode = _spec_decode_inputs(torch.float32, 4, 3)
    kwargs = {"state_indices": slots, "spec_decode": spec_decode}
    with pytest.raises(ValueError, match="no Triton kernel"):
        causal_conv1d_decode(x, weight, state, kernel_options={"backend": "fused"}, **kwargs)
    monkeypatch.setattr(torch.version, "hip", "7.0")
    with pytest.raises(ValueError, match="no Triton kernel"):
        causal_conv1d_decode(x, weight, state, **kwargs)


@requires_gpu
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


@requires_gpu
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
    with pytest.raises(ValueError, match="weight must match x dtype and be on x.device"):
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
    with pytest.raises(ValueError, match="state slots must not overlap"):
        paged_causal_conv1d(x, weight, state[:1].expand(4, -1, -1), state_indices, impl="reference")
    with pytest.raises(ValueError, match="has_initial_state must be a contiguous torch.bool"):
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
    with pytest.raises(ValueError, match="unsupported causal_conv1d kernel options: tune"):
        causal_conv1d(x, weight, kernel_options={"tune": True}, impl="reference")
    with pytest.raises(ValueError, match="kernel_options\\['backend'\\] must be"):
        causal_conv1d(x, weight, kernel_options={"backend": "triton"}, impl="reference")
    with pytest.raises(TypeError, match="must be a ShortConvConfig"):
        causal_conv1d_decode(x[:, 0], weight, state[:1], kernel_options={"forward_config": 128}, impl="reference")
    with pytest.raises(ValueError, match="threads must be a warp multiple"):
        causal_conv1d(
            x,
            weight,
            kernel_options={"backend": "warpdrive", "forward_config": ShortConvConfig(48, 4, 16)},
            impl="reference",
        )
    with pytest.raises(ValueError, match="persistent TMA input gradients require packed cu_seqlens"):
        causal_conv1d(
            x,
            weight,
            kernel_options={"backend": "warpdrive", "persistent_tma_input_gradient": True},
            impl="reference",
        )
    with pytest.raises(ValueError, match="C must be divisible"):
        causal_conv1d_decode(
            x[:, 0],
            weight,
            state[:1],
            kernel_options={"backend": "warpdrive", "forward_config": ShortConvConfig(128, 5, 1)},
            impl="reference",
        )
    with pytest.raises(ValueError, match="unsupported paged_causal_conv1d kernel options: forward_config"):
        paged_causal_conv1d(x, weight, state, state_indices, kernel_options={"forward_config": None}, impl="reference")
    with pytest.raises(ValueError, match="unknown impl"):
        causal_conv1d(x, weight, impl="triton")


_SCHEDULE = ShortConvConfig(128, 4, 16)


@pytest.mark.parametrize(
    ("option", "backend"),
    [
        ({"forward_config": _SCHEDULE}, None),
        ({"forward_config": _SCHEDULE}, "fused"),
        ({"input_grad_config": _SCHEDULE}, "auto"),
        ({"weight_grad_config": _SCHEDULE}, "fused"),
        ({"persistent_tma_input_gradient": True}, "auto"),
        # An explicit default is a CuTeDSL request too.
        ({"persistent_tma_input_gradient": False}, None),
    ],
    ids=lambda value: next(iter(value), None) if isinstance(value, dict) else str(value),
)
def test_cutedsl_schedules_require_the_warpdrive_backend(option, backend):
    """Every implementation rejects a CuTeDSL schedule unless warpdrive is requested explicitly,
    including decode's ``forward_config``."""
    x = torch.randn(1, 6, 12, device=DEVICE)
    weight = torch.randn(12, 4, device=DEVICE)
    state = torch.randn(1, 3, 12, device=DEVICE)
    name = next(iter(option))
    options = option if backend is None else {**option, "backend": backend}
    for impl in ("reference", "fused"):
        with pytest.raises(ValueError, match=rf"{name} requires kernel_options\['backend'\]='warpdrive'"):
            causal_conv1d(x, weight, kernel_options=options, impl=impl)
        if name == "forward_config":
            with pytest.raises(ValueError, match=rf"{name} requires kernel_options\['backend'\]='warpdrive'"):
                causal_conv1d_decode(x[:, 0], weight, state, kernel_options=options, impl=impl)


def test_reference_validates_and_ignores_kernel_options():
    x = torch.randn(1, 6, 12, device=DEVICE)
    weight = torch.randn(12, 4, device=DEVICE)
    cu_seqlens = torch.tensor((0, 2, 6), device=DEVICE, dtype=torch.int32)
    options = {
        "batch_invariant": True,
        "backend": "warpdrive",
        "autotune": False,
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
    offsets = torch.tensor([0, 3], dtype=torch.int32, device=DEVICE)
    checkpoints = SpecDecodeCheckpoints(offsets, torch.tensor([[1, 0, 1]], dtype=torch.int32, device=DEVICE))
    spec_decode = functools.partial(causal_conv1d_decode, state_indices=slots, spec_decode=checkpoints)
    for op, args in (
        (causal_conv1d, (x, weight)),
        (paged_causal_conv1d, (x, weight, pool, slots)),
        (causal_conv1d_decode, (x[:, 0], weight, pool[:1])),
        (spec_decode, (x[0], weight, pool)),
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


@requires_gpu
@pytest.mark.parametrize("implementation", KERNEL_BACKENDS)
@pytest.mark.parametrize("operand", ["x", "weight", "state_indices", "has_initial_state", "cu_seqlens"])
def test_kernels_reject_a_pool_aliasing_a_read_only_input(operand, implementation):
    """A slot write could change an input another program has yet to read, so the kernels reject
    an operand overlapping the pool. Every pool update shares this check; each one's wiring is
    tested below."""
    state = torch.randn(9, 1, 16, device="cuda")
    flat = state.view(-1)
    arguments = {
        "x": torch.randn(1, 8, 16, device="cuda"),
        "weight": torch.randn(16, 2, device="cuda"),
        "state_indices": torch.arange(1, 3, device="cuda", dtype=torch.int32),
        "has_initial_state": None,
        "cu_seqlens": torch.tensor((0, 4, 8), device="cuda", dtype=torch.int32),
    }
    views = {
        "x": lambda: flat[16:144].view(1, 8, 16),
        "weight": lambda: flat[:32].view(16, 2),
        "state_indices": lambda: flat.view(torch.int32)[:2],
        "has_initial_state": lambda: flat.view(torch.bool)[:2],
        "cu_seqlens": lambda: flat.view(torch.int32)[:3],
    }
    arguments[operand] = views[operand]()
    x, weight, routes = (arguments.pop(name) for name in ("x", "weight", "state_indices"))
    with pytest.raises(ValueError, match="the state pool must not alias read-only inputs"):
        paged_causal_conv1d(x, weight, state, routes, **arguments, **implementation)


@requires_gpu
@pytest.mark.parametrize("implementation", KERNEL_BACKENDS)
def test_read_only_inputs_may_share_memory_with_each_other(implementation):
    """Only the pool must stay apart: ``x`` and ``weight`` in one allocation run like separate tensors."""
    buffer = torch.randn(8 * 16 + 16 * 2, device="cuda")
    x = buffer[: 8 * 16].view(1, 8, 16)
    weight = buffer[8 * 16 :].view(16, 2)
    state = torch.randn(9, 1, 16, device="cuda")
    routes = torch.tensor((3, 1), device="cuda", dtype=torch.int32)
    cu_seqlens = torch.tensor((0, 4, 8), device="cuda", dtype=torch.int32)
    run = functools.partial(paged_causal_conv1d, state_indices=routes, cu_seqlens=cu_seqlens, **implementation)
    expected_state = state.clone()
    expected = run(x.clone(), weight.clone(), state_cache=expected_state)
    assert_bitwise((run(x, weight, state_cache=state), state), (expected, expected_state))


@requires_gpu
@pytest.mark.parametrize("fake", [False, True], ids=["cuda", "fake"])
@pytest.mark.parametrize(
    ("backend", "changes", "match"),
    [
        ("cute", {"initial_state": "short"}, "initial_state must have shape"),
        ("cute", {"schedule": [32, 4, 1]}, "C must be divisible"),
        ("cute", {"weight": "strided"}, "contiguous"),
        ("triton", {"initial_state": "short"}, "initial_state must have shape"),
        ("triton", {"activation": "not-an-activation"}, "activation"),
    ],
)
def test_raw_training_forward_operators_check_their_inputs(backend, changes, match, fake):
    """The registered forward operators check raw callers, eager or traced: a short history would
    be read out of bounds."""
    if backend == "cute":
        pytest.importorskip("cutlass")
        import attn_gym.linear.short_conv.cute  # noqa: F401  registers the CUDA kernel
    x = torch.randn(1, 8, 66, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(66, 4, device="cuda", dtype=x.dtype)
    if changes.get("weight") == "strided":
        weight = torch.randn(4, 66, device="cuda", dtype=x.dtype).T
    history = torch.randn(1, 2, 66, device="cuda", dtype=x.dtype) if "initial_state" in changes else None
    mode = FakeTensorMode() if fake else contextlib.nullcontext()
    if fake:
        x, weight = mode.from_tensor(x), mode.from_tensor(weight)
        history = None if history is None else mode.from_tensor(history)
    with mode, pytest.raises((TypeError, ValueError), match=match):
        if backend == "cute":
            short_conv_ops.short_conv_forward_op(x, weight, None, history, changes.get("schedule", [128, 2, 1]))
        else:
            activation = changes.get("activation")
            short_conv_ops.triton_short_conv_forward_op(x, weight, None, history, False, activation=activation)


# Each in-place pool update, advancing slot ``routes`` of ``state`` by one ``[1, C]`` token.
POOL_UPDATES = {
    "paged_causal_conv1d": lambda token, weight, state, routes, **kwargs: paged_causal_conv1d(
        token[None], weight, state, routes, **kwargs
    ),
    "causal_conv1d_decode": lambda token, weight, state, routes, **kwargs: causal_conv1d_decode(
        token, weight, state, state_indices=routes, **kwargs
    ),
}


@requires_gpu
@pytest.mark.parametrize("implementation", KERNEL_BACKENDS)
@pytest.mark.parametrize("operation", POOL_UPDATES)
def test_only_an_accepted_update_bumps_the_pool_version(operation, implementation):
    """``causal_conv1d`` saves its ``initial_state`` for the weight gradient. A call rejected for
    an input inside that pool leaves its autograd version, so backward still runs; advancing a slot
    bumps it, so backward raises instead of reading the new history."""
    x = torch.ones(2, 1, 1, device="cuda")
    weight = torch.ones(1, 2, device="cuda", requires_grad=True)
    state = torch.ones(2, 1, 1, device="cuda")
    output = causal_conv1d(x, weight, initial_state=state, kernel_options={"backend": "fused", "autotune": False})
    version = state._version
    routes = torch.ones(1, device="cuda", dtype=torch.int32)
    update = functools.partial(POOL_UPDATES[operation], weight=weight.detach(), state=state, routes=routes)
    with torch.no_grad(), pytest.raises(ValueError, match="the state pool must not alias read-only inputs"):
        update(state[1], **implementation)
    assert state._version == version
    (grad,) = torch.autograd.grad(output.sum(), weight, retain_graph=True)
    assert torch.equal(grad, torch.tensor([[2.0, 2.0]], device="cuda"))
    with torch.no_grad():
        update(torch.zeros(1, 1, device="cuda"), **implementation)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        output.sum().backward()


def _fake_cuda_operations(kernel_options=None, backend=None):
    """Run each operation on CUDA metadata; tensors are built at their final shapes because a
    CPU-only PyTorch cannot take views of fake CUDA tensors."""

    def empty(*shape, dtype=torch.bfloat16):
        return torch.empty(*shape, device="cuda", dtype=dtype)

    x, weight, pool = empty(1, 8, 12), empty(12, 4), empty(3, 3, 12)
    token, state, slots = empty(1, 12), empty(1, 3, 12), empty(1, dtype=torch.int32)
    options = kernel_options if backend is None else {**(kernel_options or {}), "backend": backend}
    return [
        lambda impl: causal_conv1d(x, weight, impl=impl, kernel_options=options),
        lambda impl: paged_causal_conv1d(x, weight, pool, slots, impl=impl, kernel_options=options),
        lambda impl: causal_conv1d_decode(token, weight, state, impl=impl, kernel_options=options),
    ]


OPERATIONS = ("causal_conv1d", "paged_causal_conv1d", "causal_conv1d_decode")


def _probe_backends(monkeypatch, calls):
    """Replace every backend with a probe recording its name."""

    def probe(name):
        def run(x, *args, **kwargs):
            calls.append(name)
            return x

        return run

    cute = SimpleNamespace(**{f"{name}_cuda": probe("cutedsl") for name in OPERATIONS})
    monkeypatch.setattr(short_conv, "cute", cute, raising=False)
    monkeypatch.setattr(short_conv_ops, "TritonShortConv", SimpleNamespace(apply=probe("triton")))
    # The pool updates call their operators.
    for name in ("triton_short_conv_paged_forward_op", "triton_short_conv_decode_op"):
        monkeypatch.setattr(short_conv_ops, name, probe("triton"))
    for name in ("short_conv_paged_forward_op", "short_conv_decode_op"):
        monkeypatch.setattr(short_conv_ops, name, probe("cutedsl"))
    for name in OPERATIONS:
        monkeypatch.setattr(api.reference, name, probe("pytorch"))


@pytest.mark.parametrize(
    ("hip", "backend", "batch_invariant", "expected"),
    [
        (None, "auto", False, "cutedsl"),
        (None, "auto", True, "cutedsl"),
        (None, "warpdrive", False, "cutedsl"),
        (None, "fused", False, "triton"),
        ("7.0", "auto", False, "triton"),
    ],
    ids=["nvidia", "nvidia-batch-invariant", "nvidia-warpdrive", "nvidia-fused", "rocm"],
)
def test_backend_policy(monkeypatch, hip, backend, batch_invariant, expected):
    """``"auto"`` runs CuTeDSL on NVIDIA and Triton on ROCm, and explicit requests are never
    rerouted. ``batch_invariant`` is a CuTeDSL mode, so NVIDIA's default keeps it there."""
    monkeypatch.setattr(torch.version, "hip", hip)
    with FakeTensorMode():
        x = torch.empty(1, device="cuda")
    for op in OPERATIONS:
        assert api._select_backend(Impl.FUSED, backend, x, op, batch_invariant=batch_invariant) == expected, op
        assert api._select_backend(Impl.REFERENCE, backend, x, op, batch_invariant=batch_invariant) == "reference"


@pytest.mark.parametrize(
    ("hip", "expected"),
    [(None, ["cutedsl", "pytorch"] * 3), ("7.0", ["triton", "pytorch"] * 3)],
    ids=["nvidia", "rocm"],
)
def test_each_operation_runs_its_default_backend(monkeypatch, hip, expected):
    """Every operation defaults to CuTeDSL on NVIDIA and Triton on ROCm; ``impl="reference"`` runs PyTorch."""
    calls = []
    _probe_backends(monkeypatch, calls)
    monkeypatch.setattr(torch.version, "hip", hip)
    with FakeTensorMode():
        for run in _fake_cuda_operations():
            run("fused")
            run("reference")
    assert calls == expected


def test_warpdrive_backend_on_rocm_raises_instead_of_rerouting(monkeypatch):
    _probe_backends(monkeypatch, [])
    monkeypatch.setattr(torch.version, "hip", "7.0")
    with FakeTensorMode():
        for run in _fake_cuda_operations(backend="warpdrive"):
            with pytest.raises(ValueError, match="backend='warpdrive'.*requires an NVIDIA GPU"):
                run("fused")


def test_fused_rocm_rejects_batch_invariance(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", "7.0")
    with FakeTensorMode():
        for run in _fake_cuda_operations({"batch_invariant": True}):
            with pytest.raises(ValueError, match="ROCm does not support batch_invariant"):
                run("fused")


def test_the_triton_backend_rejects_batch_invariance():
    """An explicit Triton request rejects the CuTeDSL batch-invariant mode with every implementation."""
    x = torch.randn(1, 6, 12, device=DEVICE)
    weight = torch.randn(12, 4, device=DEVICE)
    pool = torch.randn(2, 3, 12, device=DEVICE)
    slots = torch.tensor([1], dtype=torch.int32, device=DEVICE)
    options = {"backend": "fused", "batch_invariant": True}
    for impl in ("reference", "fused"):
        with pytest.raises(ValueError, match=r"batch_invariant=True requires CuTeDSL; .*'fused' runs Triton"):
            causal_conv1d(x, weight, impl=impl, kernel_options=options)
        with pytest.raises(ValueError, match=r"batch_invariant=True requires CuTeDSL; .*'fused' runs Triton"):
            paged_causal_conv1d(x, weight, pool, slots, impl=impl, kernel_options=options)
        with pytest.raises(ValueError, match=r"batch_invariant=True requires CuTeDSL; .*'fused' runs Triton"):
            causal_conv1d_decode(x[:, 0], weight, pool[:1], impl=impl, kernel_options=options)


def test_fused_on_nvidia_without_cutedsl_raises_instead_of_falling_back(monkeypatch):
    calls = []
    _probe_backends(monkeypatch, calls)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setitem(sys.modules, "attn_gym.linear.short_conv.cute", None)
    monkeypatch.delattr(short_conv, "cute", raising=False)
    with FakeTensorMode():
        for run in _fake_cuda_operations():
            with pytest.raises(ImportError, match=r"attn-gym\[linear\]"):
                run("fused")
        # Only an explicit request runs Triton.
        for run in _fake_cuda_operations(backend="fused"):
            run("fused")
    assert calls == ["triton"] * 3


def test_fused_rejects_devices_without_a_fused_backend():
    x, weight, state = torch.randn(1, 8, 12), torch.randn(12, 4), torch.randn(3, 3, 12)
    slots = torch.ones(1, dtype=torch.int32)
    with pytest.raises(ValueError, match="impl='reference'"):
        causal_conv1d(x, weight)
    with pytest.raises(ValueError, match="impl='reference'"):
        paged_causal_conv1d(x, weight, state, slots)
    with pytest.raises(ValueError, match="impl='reference'"):
        causal_conv1d_decode(x[:, 0], weight, state[:1])
