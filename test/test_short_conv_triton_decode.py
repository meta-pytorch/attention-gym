"""Tests for the portable Triton ``causal_conv1d_decode`` (``kernel_options={"backend": "fused"}``).

The oracle is the PyTorch implementation (``impl="reference"``), which sums the taps in FP32 in
the same order as the kernel: without an activation every dtype gives identical bits, and with SiLU
the outputs differ by at most 4 FP32 ulps (relative to ``max(1, |y|)``) before the store rounds.
History updates are copies and must match bitwise. Consecutive steps continuing a prefill are checked
in ``test_short_conv_triton.py``; the pool aliasing and autograd-version contract shared with paged
prefill runs in ``test_short_conv_reference.py``.
"""

import functools

import pytest
import torch
from short_conv_testing import KERNEL_BACKENDS, assert_bitwise, clone_pool, padded_pool
from torch._subclasses.fake_tensor import FakeTensorMode

from attn_gym.linear.short_conv import causal_conv1d_decode, fused_decode
from attn_gym.linear.short_conv.ops import triton_short_conv_decode_op

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="the Triton decode needs a GPU")

FUSED = {"backend": "fused"}


def _rows(sequences, channels, dtype):
    """Rows read in place from a column slice of a wider projection."""
    return torch.randn(sequences, channels + 5, device="cuda", dtype=dtype)[:, 2 : 2 + channels]


def _assert_output(actual, expected, activation):
    """Identical bits without an activation. With SiLU the FP32 sums are identical and the two
    SiLU implementations each stay within about 1.25 FP32 ulps of the exact value (relative to
    max(1, |y|)), so the outputs differ by at most 4 such ulps plus one rounding step of the dtype."""
    if activation is None:
        assert_bitwise([actual], [expected])
        return
    rounding = 0.0 if actual.dtype is torch.float32 else torch.finfo(actual.dtype).eps
    actual, expected = actual.double(), expected.double()
    bound = rounding * expected.abs() + 4 * torch.finfo(torch.float32).eps * expected.abs().clamp(min=1)
    assert ((actual - expected).abs() <= bound).all()


@pytest.mark.parametrize(
    ("dtype", "width", "activation", "routed"),
    [
        (torch.float32, 4, None, True),
        (torch.bfloat16, 5, None, False),
        (torch.float16, 2, None, True),
        (torch.bfloat16, 4, "silu", True),
        (torch.float32, 2, "silu", False),
        (torch.float16, 5, "silu", False),
    ],
    ids=lambda value: str(value).removeprefix("torch."),
)
def test_decode_matches_reference(dtype, width, activation, routed):
    """Null, fresh and resumed rows over a padded pool with NaN in every slot it must not read.

    300 channels span two channel blocks with a partial tail.
    """
    channels = 300
    x = _rows(5, channels, dtype)
    weight = torch.randn(channels, width, device="cuda", dtype=dtype)
    mask = torch.tensor((True, False, True, False, True), device="cuda")
    if routed:
        slots = torch.tensor((3, 6, 0, 1, -2), device="cuda", dtype=torch.int32)
        state, storage = padded_pool(8, width, channels, dtype)
        state[0] = float("nan")  # The null slot.
        state[6] = float("nan")  # Fresh.
    else:
        slots = None
        state, storage = padded_pool(5, width, channels, dtype)
        state[1] = float("nan")
        state[3] = float("nan")
    kwargs = {"activation": activation, "state_indices": slots, "has_initial_state": mask}
    expected_state, expected_storage = clone_pool(state, storage)
    expected = causal_conv1d_decode(x, weight, expected_state, impl="reference", **kwargs)

    actual = causal_conv1d_decode(x, weight, state, kernel_options=FUSED, **kwargs)

    assert actual.is_contiguous() and actual.dtype == dtype
    _assert_output(actual, expected, activation)
    if routed:
        null_routes = actual[[2, 4]]
        assert_bitwise([null_routes], [torch.zeros_like(null_routes)])
    assert not actual.isnan().any()
    assert_bitwise([storage], [expected_storage])


def test_zero_history_equals_a_fresh_slot():
    x = torch.randn(4, 24, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(24, 4, device="cuda", dtype=x.dtype)
    zeros = x.new_zeros(4, 3, 24)
    fresh = torch.full_like(zeros, float("nan"))
    decode = functools.partial(causal_conv1d_decode, activation="silu", kernel_options=FUSED)

    expected = decode(x, weight, zeros)
    actual = decode(x, weight, fresh, has_initial_state=torch.zeros(4, device="cuda", dtype=torch.bool))

    assert_bitwise((actual, fresh), (expected, zeros))


def test_channel_major_pool_advances_in_place():
    """The pool is read and advanced through its own strides."""
    channels, width = 300, 4
    x = _rows(3, channels, torch.bfloat16)
    weight = torch.randn(channels, width, device="cuda", dtype=x.dtype)
    state = torch.randn(4, channels, width - 1, device="cuda", dtype=x.dtype).transpose(1, 2)
    decode = functools.partial(
        causal_conv1d_decode,
        state_indices=torch.tensor((3, 1, 2), device="cuda", dtype=torch.int32),
        activation="silu",
        kernel_options=FUSED,
    )
    expected_state = state.clone(memory_format=torch.contiguous_format)
    expected = decode(x, weight, expected_state)
    assert_bitwise((decode(x, weight, state), state), (expected, expected_state))


@pytest.mark.parametrize("backend", KERNEL_BACKENDS)
def test_strided_weight_matches_a_contiguous_one(backend):
    """Triton reads a channel-strided weight in place; the CuTeDSL kernel requires it contiguous."""
    x = _rows(3, 300, torch.bfloat16)
    weight = torch.randn(300, 4, device="cuda", dtype=x.dtype)
    strided_weight = weight.t().contiguous().t()
    state = torch.randn(3, 3, 300, device="cuda", dtype=x.dtype)
    expected_state = state.clone()
    if backend["kernel_options"]["backend"] == "warpdrive":
        with pytest.raises(ValueError, match="CuTeDSL backend requires a contiguous weight"):
            causal_conv1d_decode(x, strided_weight, state, **backend)
        return
    decode = functools.partial(causal_conv1d_decode, activation="silu", kernel_options=FUSED)
    expected = decode(x, weight, expected_state)
    assert_bitwise((decode(x, strided_weight, state), state), (expected, expected_state))


def test_cuda_graph_replay_matches_eager_with_changing_routing():
    """Replay one captured kernel while indices, freshness and inputs change on the device."""
    channels, width = 133, 4
    x = torch.randn(4, channels, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(channels, width, device="cuda", dtype=x.dtype)
    state, storage = padded_pool(6, width, channels, x.dtype)
    slots = torch.tensor((2, 1, 0, -1), device="cuda", dtype=torch.int32)
    mask = torch.tensor((False, True, False, True), device="cuda")
    kwargs = {"state_indices": slots, "has_initial_state": mask, "activation": "silu", "kernel_options": FUSED}
    causal_conv1d_decode(x, weight, state, **kwargs)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = causal_conv1d_decode(x, weight, state, **kwargs)

    for indices, resumed in (((1, 2, -1, 0), (True, False, True, False)), ((2, 1, 3, 5), (False, True, True, True))):
        x.normal_()
        slots.copy_(torch.tensor(indices, device="cuda", dtype=torch.int32))
        mask.copy_(torch.tensor(resumed, device="cuda"))
        expected_state, expected_storage = clone_pool(state, storage)
        expected = causal_conv1d_decode(x, weight, expected_state, **kwargs)

        graph.replay()
        torch.cuda.synchronize()
        assert_bitwise((output, storage), (expected, expected_storage))


def test_sequence_counts_reuse_one_kernel(triton_compiles):
    """The sequence count reaches the kernel only through the grid, past the 65535 limit of
    grid axes 1 and 2 too."""
    channels = 16
    weight = torch.randn(channels, 4, device="cuda", dtype=torch.bfloat16)
    for sequences in (1, 16, 17, 70001):
        x = torch.randn(sequences, channels, device="cuda", dtype=weight.dtype)
        state = torch.randn(sequences + 1, 3, channels, device="cuda", dtype=x.dtype)
        slots = (torch.randperm(sequences, device="cuda") + 1).to(torch.int32)
        expected_state = state.clone()
        expected = causal_conv1d_decode(x, weight, expected_state, state_indices=slots, impl="reference")
        actual = causal_conv1d_decode(x, weight, state, state_indices=slots, kernel_options=FUSED)
        assert_bitwise((actual, state), (expected, expected_state))
    assert triton_compiles["short_conv_decode_kernel"] == 1


def test_fullgraph_compile_matches_eager(fresh_compile_cache):
    """The public function compiles without graph breaks and reuses its graph across counts."""
    channels = 24
    weight = torch.randn(channels, 4, device="cuda", dtype=torch.bfloat16)
    compiled = torch.compile(causal_conv1d_decode, fullgraph=True, dynamic=True)
    with torch._dynamo.config.patch(error_on_recompile=True):
        for sequences in (5, 9):
            x = torch.randn(sequences, channels, device="cuda", dtype=weight.dtype)
            state = torch.randn(sequences + 2, 3, channels, device="cuda", dtype=x.dtype)
            slots = torch.arange(sequences, device="cuda", dtype=torch.int32) - 1
            mask = torch.arange(sequences, device="cuda") % 2 == 0
            kwargs = {"state_indices": slots, "has_initial_state": mask, "activation": "silu", "kernel_options": FUSED}
            expected_state = state.clone()
            expected = causal_conv1d_decode(x, weight, expected_state, **kwargs)
            actual = compiled(x, weight, state, **kwargs)
            assert_bitwise((actual, state), (expected, expected_state))


def test_custom_op_registration():
    """opcheck covers a routed step on strided rows and an implicit step with a freshness mask."""
    x = _rows(3, 12, torch.bfloat16)
    weight = torch.randn(12, 4, device="cuda", dtype=x.dtype)
    pool, _ = padded_pool(5, 4, 12, x.dtype)
    slots = torch.tensor((4, -1, 2), device="cuda", dtype=torch.int32)
    mask = torch.tensor((True, False, True), device="cuda")
    for args in ((x, weight, pool, slots, None), (x.contiguous(), weight, pool[:3], None, mask)):
        torch.library.opcheck(triton_short_conv_decode_op, args, {"activation": "silu"})


def test_stride_classes_bound_the_compiles(triton_compiles):
    """Each stride compiles at most three variants (one, a multiple of 16, or neither), never one
    per pitch; C = 1 and W = 2 reach all three for both."""
    weight = torch.randn(1, 2, device="cuda")
    for pitch in (1, 16, 17, 32, 33):
        x = torch.randn(4, pitch, device="cuda")[:, :1]
        state = torch.randn(4, pitch, device="cuda")[:, :1].view(4, 1, 1)
        expected_state = state.clone()
        expected = causal_conv1d_decode(x, weight, expected_state, impl="reference")
        _assert_output(causal_conv1d_decode(x, weight, state, kernel_options=FUSED), expected, None)
        assert_bitwise([state], [expected_state])
    assert triton_compiles["short_conv_decode_kernel"] <= 3


def test_grids_past_the_launch_limits_raise():
    """The step checks its grid before allocating the output: Triton can skip an oversized launch
    silently. Sequences times channel blocks fill grid axis 0, which holds at most ``2**31 - 1``."""
    with FakeTensorMode():
        x = torch.empty(2**31, 16, device="cuda")
        state = torch.empty(2**31, 1, 16, device="cuda")
        with pytest.raises(ValueError, match=r"causal_conv1d_decode\(backend='fused'\) needs .*; split the call"):
            fused_decode.triton_short_conv_decode_cuda(x, torch.empty(16, 2, device="cuda"), state, None, None)
