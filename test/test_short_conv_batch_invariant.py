"""A short convolution's per-sequence outputs, history and gradients must survive rebatching bit for bit."""

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

pytest.importorskip("cutlass")

from attn_gym.linear import SpecDecodeCheckpoints
from attn_gym.linear.short_conv import causal_conv1d, causal_conv1d_decode, paged_causal_conv1d

pytestmark = pytest.mark.skipif(
    torch.version.hip is not None or not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 0),
    reason="the CuTeDSL short convolution requires CUDA capability 8.0 or newer",
)
INVARIANT = {"batch_invariant": True}


def _assert_bits(actual: torch.Tensor, expected: torch.Tensor) -> None:
    torch.testing.assert_close(actual.view(torch.uint8), expected.view(torch.uint8), rtol=0, atol=0)


@pytest.mark.parametrize(
    "dtype,with_history,activation",
    [(torch.float32, False, None), (torch.bfloat16, False, "silu"), (torch.float16, True, "silu")],
)
def test_forward_repacking_preserves_output_and_history(dtype, with_history, activation):
    """Move a dense sequence across a tile boundary, past an empty sequence, with a poisoned suffix."""
    torch.manual_seed(171)
    x = torch.randn(1, 37, 32, device="cuda", dtype=dtype)
    weight = torch.randn(32, 4, device="cuda", dtype=dtype)
    history = torch.randn(4, 3, 32, device="cuda", dtype=dtype) if with_history else None
    # Skipping zero taps leaves -0 at the first output. Adding an empty sum erases -0 in history.
    x[0, 15, 0] = x[0, 31, 0] = -0.0
    weight[0] = 1
    x[:, 36:] = torch.nan
    options = {"activation": activation, "return_final_state": True, "kernel_options": INVARIANT}
    expected, expected_state = causal_conv1d(
        x[:, 15:32], weight, initial_state=history[2:3] if with_history else None, **options
    )
    offsets = torch.tensor([0, 15, 15, 32, 36], device="cuda", dtype=torch.int32)
    actual, state = causal_conv1d(x, weight, cu_seqlens=offsets, initial_state=history, **options)
    _assert_bits(actual[:, 15:32], expected)
    _assert_bits(state[2], expected_state[0])


def test_width_one_still_requires_an_int32_token_count():
    with FakeTensorMode():
        x = torch.empty(1, 2**31, 1, device="cuda", dtype=torch.float16)
        weight = torch.empty(1, 1, device="cuda", dtype=x.dtype)
        with pytest.raises(ValueError, match="fit int32"):
            causal_conv1d(x, weight, kernel_options=INVARIANT)


def test_dense_training_checks_packed_gradient_halo():
    with FakeTensorMode():
        x = torch.empty(2, 2**30 - 1, 1, device="cuda", requires_grad=True)
        weight = torch.empty(1, 4, device="cuda")
        with pytest.raises(ValueError, match="tile and halo to fit int32"):
            causal_conv1d(x, weight, kernel_options=INVARIANT)


def test_dense_training_checks_the_layout_packing_would_hide():
    """Packing copies strided channels into a contiguous tensor the operator would accept."""
    with FakeTensorMode():
        x = torch.empty(2, 8, 4, device="cuda").transpose(1, 2)
        weight = torch.empty(8, 4, device="cuda", requires_grad=True)
        with pytest.raises(ValueError, match="contiguous channels"):
            causal_conv1d(x, weight, kernel_options=INVARIANT)


@pytest.mark.parametrize(
    "fields,error,match",
    [((32, 2, 0), ValueError, "times_per_block must be positive"), ((32, 2.0, 1), TypeError, "must be integers")],
)
def test_forward_schedule_is_checked_before_use(fields, error, match):
    """The batch-invariant tile check divides by the forward schedule, and the operator schema
    would convert a non-integer field."""
    from attn_gym.linear.short_conv import ShortConvConfig

    with FakeTensorMode():
        x = torch.empty(1, 8, 4, device="cuda")
        weight = torch.empty(4, 4, device="cuda")
        options = {"backend": "warpdrive", "forward_config": ShortConvConfig(*fields), **INVARIANT}
        with pytest.raises(error, match=match):
            causal_conv1d(x, weight, kernel_options=options)


@pytest.mark.parametrize(
    "channels,with_history,activation,dtype",
    [
        (32, False, None, torch.float32),
        (512, True, "silu", torch.float32),
        (32, False, "silu", torch.float16),
        (512, False, "silu", torch.bfloat16),
    ],
)
def test_backward_repacking_preserves_request_gradients(channels, with_history, activation, dtype):
    """Move a request from a strided dense batch to an aligned packed row with unrelated cotangents."""
    torch.manual_seed(174)
    weight = torch.randn(channels, 4, device="cuda", dtype=dtype)
    x = torch.randn(1, 37, channels, device="cuda", dtype=dtype)
    dy = torch.randn_like(x)
    x[:, 36:] = dy[:, 36:] = torch.nan
    history = torch.randn(4, 3, channels, device="cuda", dtype=dtype, requires_grad=True) if with_history else None
    dfinal = torch.randn(4, 3, channels, device="cuda", dtype=dtype)
    offsets = torch.tensor([0, 15, 15, 32, 36], device="cuda", dtype=torch.int32)

    def dense(tensor):
        result = torch.randn(2, 17, channels + 1, device="cuda", dtype=dtype)[:, :, 1:]
        result[1] = tensor[0, 15:32]
        return result

    def gradients(tokens, initial, boundaries, upstream, final_grad):
        tokens.requires_grad_()
        inputs = (tokens,) if initial is None else (tokens, initial)
        outputs = causal_conv1d(
            tokens,
            weight,
            activation=activation,
            initial_state=initial,
            cu_seqlens=boundaries,
            return_final_state=True,
            kernel_options=INVARIANT,
        )
        # The weight is shared across requests: its gradient is a batch sum, not a per-request result.
        return torch.autograd.grad(outputs, inputs, (upstream, final_grad))

    expected = gradients(dense(x), history[1:3] if with_history else None, None, dense(dy), dfinal[1:3])
    actual = gradients(x, history, offsets, dy, dfinal)
    _assert_bits(actual[0][0, 15:32], expected[0][1])
    if with_history:
        _assert_bits(actual[1][2], expected[1][1])


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fresh_sequence_input_gradient_matches_beside_resumed_neighbor(dtype):
    """A fresh sequence's dX must keep its bits when packed with a resumed neighbor's history."""
    torch.manual_seed(0)
    channels, width, length = 32, 4, 64
    opts = {"activation": "silu", "kernel_options": INVARIANT}
    weight = torch.randn(channels, width, device="cuda", dtype=dtype)
    fresh = torch.randn(1, length, channels, device="cuda", dtype=dtype)
    resumed = torch.randn(1, length, channels, device="cuda", dtype=dtype)
    dy = torch.randn(1, 2 * length, channels, device="cuda", dtype=dtype)

    x_alone = fresh.clone().requires_grad_()
    (alone,) = torch.autograd.grad(causal_conv1d(x_alone, weight, **opts), x_alone, dy[:, :length])

    x_mixed = torch.cat((fresh, resumed), dim=1).requires_grad_()
    history = torch.stack(
        (
            torch.zeros(width - 1, channels, device="cuda", dtype=dtype),
            torch.randn(width - 1, channels, device="cuda", dtype=dtype),
        )
    )
    offsets = torch.tensor([0, length, 2 * length], device="cuda", dtype=torch.int32)
    out = causal_conv1d(x_mixed, weight, cu_seqlens=offsets, initial_state=history, **opts)
    (mixed,) = torch.autograd.grad(out, x_mixed, dy)

    _assert_bits(mixed[:, :length], alone)


def test_final_history_backward_preserves_zero_sign_across_layouts():
    """For a short sequence, the final history sends cotangents to both x and the initial history."""
    x = torch.ones(1, 1, 4, device="cuda", requires_grad=True)
    weight = torch.ones(4, 4, device="cuda")
    history = torch.ones(1, 3, 4, device="cuda", requires_grad=True)

    def gradients(offsets):
        _, final = causal_conv1d(
            x, weight, cu_seqlens=offsets, initial_state=history, return_final_state=True, kernel_options=INVARIANT
        )
        return torch.autograd.grad(final, (x, history), torch.full_like(final, -0.0))

    packed = gradients(torch.tensor([0, 1], device="cuda", dtype=torch.int32))
    for actual, expected in zip(packed, gradients(None), strict=True):
        _assert_bits(actual, expected)


def test_width_one_empty_history_preserves_signed_zeros_and_gradient():
    x = torch.full((1, 8, 4), -0.0, device="cuda")
    weight = torch.ones(4, 1, device="cuda")
    history = x.new_empty(3, 0, 4, requires_grad=True)
    offsets = torch.tensor([0, 3, 3, 8], device="cuda", dtype=torch.int32)
    alone = causal_conv1d(x[:, 3:], weight, kernel_options=INVARIANT)
    packed = causal_conv1d(x, weight, cu_seqlens=offsets, initial_state=history, kernel_options=INVARIANT)
    _assert_bits(packed[:, 3:], alone)
    assert torch.autograd.grad(packed.sum(), history)[0].shape == history.shape


@pytest.mark.parametrize("resumed", [False, True])
def test_paged_prefill_repacking_across_schedule_cutoff(resumed):
    """Cross 2**21 capacity elements and spill a short sequence's second output past its owner's tile."""
    torch.manual_seed(172)
    x = torch.randn(1, 8201, 256, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(256, 4, device="cuda", dtype=x.dtype)
    state = torch.randn(6, 3, 256, device="cuda", dtype=x.dtype)
    if not resumed:
        state[4] = torch.nan
    alone = state[3:5].clone()
    opts = {"activation": "silu", "kernel_options": INVARIANT}
    expected = paged_causal_conv1d(
        x[:, 7:9],
        weight,
        alone,
        torch.tensor([1], device="cuda", dtype=torch.int32),
        has_initial_state=torch.tensor([resumed], device="cuda"),
        **opts,
    )
    actual = paged_causal_conv1d(
        x,
        weight,
        state,
        torch.tensor([3, 0, 4, 1], device="cuda", dtype=torch.int32),
        cu_seqlens=torch.tensor([0, 7, 7, 9, 8201], device="cuda", dtype=torch.int32),
        has_initial_state=torch.tensor([True, False, resumed, True], device="cuda"),
        **opts,
    )
    _assert_bits(actual[:, 7:9], expected)
    _assert_bits(state[4], alone[1])


def test_decode_rebatching_across_channel_groups_and_launch_modes():
    """On Blackwell these batches assign 1, 2 and 4 channels per thread and cross the PDL cutoff."""
    torch.manual_seed(173)
    x = torch.randn(513, 768, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(768, 4, device="cuda", dtype=x.dtype)
    initial = torch.randn(514, 3, 768, device="cuda", dtype=x.dtype)
    opts = {"activation": "silu", "kernel_options": INVARIANT}
    alone = initial[1:2].clone()
    expected = causal_conv1d_decode(x[-1:], weight, alone, **opts)
    for batch in (65, 513):
        state = initial.clone()
        slots = torch.arange(batch, 0, -1, device="cuda", dtype=torch.int32)
        actual = causal_conv1d_decode(x[-batch:], weight, state, state_indices=slots, **opts)
        _assert_bits(actual[-1], expected[0])
        _assert_bits(state[1], alone[0])


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_spec_decode_rebatching_across_schedules_and_chunk_sizes(dtype):
    """These batches assign 1, 2 and 8 BF16 or 1, 1 and 4 FP32 channels per thread; the wider table
    changes the chunk size. FP32 products are inexact, so only FP32 detects a changed contraction."""
    torch.manual_seed(174)
    channels, tokens, batches = 768, 3, (1, 129, 513)
    x = torch.randn(batches[-1] * tokens, channels, device="cuda", dtype=dtype)
    weight = torch.randn(channels, 4, device="cuda", dtype=x.dtype)
    initial = torch.randn(4 * batches[-1] + 1, 3, channels, device="cuda", dtype=x.dtype)

    def verify(batch, columns):
        """The last row always verifies the same tokens from slot 1 into slots 2, 3 and 4."""
        slots = torch.arange(4 * batch, 0, -1, device="cuda", dtype=torch.int32).view(batch, 4).flip(1)
        table = torch.zeros(batch, columns, device="cuda", dtype=torch.int32)
        table[:, :tokens] = slots[:, 1:]
        offsets = torch.arange(batch + 1, device="cuda", dtype=torch.int32) * tokens
        state = initial.clone()
        output = causal_conv1d_decode(
            x[-batch * tokens :],
            weight,
            state,
            activation="silu",
            state_indices=slots[:, 0],
            spec_decode=SpecDecodeCheckpoints(offsets, table),
            kernel_options=INVARIANT,
        )
        return output[-tokens:], state[:5]

    expected, expected_state = verify(1, tokens)
    for batch in batches[1:]:
        for columns in (tokens, 8):
            actual, state = verify(batch, columns)
            _assert_bits(actual, expected)
            _assert_bits(state, expected_state)


def test_decode_schedule_fields_are_checked_before_dispatch():
    """The decode operator schema would convert a non-integer schedule field."""
    from attn_gym.linear.short_conv import ShortConvConfig

    with FakeTensorMode():
        x = torch.empty(2, 64, device="cuda")
        weight = torch.empty(64, 4, device="cuda")
        state = torch.empty(2, 3, 64, device="cuda")
        options = {"backend": "warpdrive", "forward_config": ShortConvConfig(64, 2.0, 8)}
        with pytest.raises(TypeError, match="must be integers"):
            causal_conv1d_decode(x, weight, state, kernel_options=options)
