"""Tests for the portable Triton paged short-convolution prefill (`backend="fused"`).

The PyTorch implementation (`impl="reference"`) on FP32 copies of the inputs is the oracle;
its rounding to the input dtype sets the low-precision budget. The Triton kernels accumulate
taps in the reference's order without FMA contraction, so output without activation in every
dtype and every pool update match it bitwise. The pool aliasing and autograd-version contract
shared with decode runs in ``test_short_conv_reference.py``.
"""

import pytest
import torch
from short_conv_testing import KERNEL_BACKENDS, clone_pool, padded_pool

from attn_gym.linear.short_conv import causal_conv1d_decode, paged_causal_conv1d
from attn_gym.linear.short_conv.ops import triton_short_conv_paged_forward_op
from attn_gym.testing import assert_bitwise
from attn_gym.testing.kda import assert_low_precision_accuracy

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="the Triton kernels need a GPU")

FUSED = {"backend": "fused"}


def _run(x, weight, state, state_indices, *, impl="fused", **kwargs):
    with torch.no_grad():
        return paged_causal_conv1d(
            x, weight, state, state_indices, impl=impl, kernel_options=FUSED if impl == "fused" else None, **kwargs
        )


def _packed_case(dtype, channels, tokens=150):
    """Empty, length-one, shorter-than-history, and multi-tile sequences, with a NaN suffix."""
    boundaries = (0, 5, 6, 6, 8, 75, 77, 77, 140)
    x = torch.randn(1, tokens, channels, device="cuda", dtype=dtype)
    x[:, boundaries[-1] :] = float("nan")
    cu_seqlens = torch.tensor(boundaries, device="cuda", dtype=torch.int32)
    routes = torch.tensor((4, 2, 6, 9, 0, 5, 7, -1), device="cuda", dtype=torch.int32)
    resumed = torch.tensor((False, True, False, True, True, True, True, False), device="cuda")
    return x, cu_seqlens, routes, resumed, boundaries[-1]


@pytest.mark.parametrize(
    ("packed", "width", "activation", "dtype"),
    [
        (True, 4, None, torch.float32),
        (True, 3, None, torch.bfloat16),
        (True, 4, "silu", torch.bfloat16),
        (True, 2, "silu", torch.float16),
        (False, 3, None, torch.float32),
        (False, 4, None, torch.float16),
        (False, 4, "silu", torch.float32),
        (False, 2, "silu", torch.bfloat16),
    ],
    ids=lambda value: str(value).removeprefix("torch."),
)
def test_matches_reference(packed, width, activation, dtype):
    """Fresh slots ignore NaN history, null routes write zeros and nothing else, padding survives.

    An empty fresh sequence clears its slot and an empty resumed one keeps it. 200 channels span
    a full and a partial channel block.
    """
    channels = 200
    if packed:
        x, cu_seqlens, routes, resumed, active = _packed_case(dtype, channels)
    else:
        x = torch.randn(4, 70, channels, device="cuda", dtype=dtype)
        cu_seqlens, active = None, x.shape[1]
        routes = torch.tensor((4, 0, 5, 2), device="cuda", dtype=torch.int32)
        resumed = torch.tensor((False, True, True, True), device="cuda")
    weight = torch.randn(channels, width, device="cuda", dtype=dtype)
    state, storage = padded_pool(10, width, channels, dtype)
    # Slots that must stay unread (fresh or null routes) hold NaNs.
    state[[0, 4, 6]] = float("nan")
    kwargs = {"activation": activation, "cu_seqlens": cu_seqlens, "has_initial_state": resumed}

    expected_state, expected_storage = clone_pool(state, storage)
    low = _run(x, weight, expected_state, routes, impl="reference", **kwargs)
    high = _run(x.float(), weight.float(), state.float().clone(), routes, impl="reference", **kwargs)
    actual = _run(x, weight, state, routes, **kwargs)

    assert actual.shape == x.shape and actual.dtype == dtype and actual.is_contiguous()
    actual, high, low = actual[:, :active], high[:, :active], low[:, :active]
    if activation is None:
        assert_bitwise([actual], [low])
    elif dtype == torch.float32:
        torch.testing.assert_close(actual, high)
    else:
        assert_low_precision_accuracy(actual, high, low, "output", source_dtype=dtype)
    assert (actual[low == 0] == 0).all()
    assert_bitwise([storage], [expected_storage])


@pytest.mark.parametrize(("prefix", "packed"), [(2, False), (33, True)], ids=["short-dense", "tile-crossing-packed"])
def test_split_prefill_matches_one_pass_bitwise(prefix, packed):
    """A fresh call then a resumed call reproduce one call's bits, and a zero history is no history.

    A prefix shorter than the history (W - 1 = 3) shifts old history rows into the new one; a
    33-token prefix ends one token into the second 32-token tile.
    """
    dtype, channels, width, tokens = torch.bfloat16, 160, 4, 96
    weight = torch.randn(channels, width, device="cuda", dtype=dtype)
    sequences = torch.randn(2, tokens, channels, device="cuda", dtype=dtype)
    routes = torch.tensor((3, 1), device="cuda", dtype=torch.int32)
    fresh = torch.zeros(2, device="cuda", dtype=torch.bool)

    def call(segment, state, has_initial_state):
        """Run each sequence's segment, packed back to back or as a dense batch."""
        if not packed:
            return _run(segment, weight, state, routes, activation="silu", has_initial_state=has_initial_state)
        lengths = segment.shape[1]
        cu_seqlens = torch.tensor((0, lengths, 2 * lengths), device="cuda", dtype=torch.int32)
        output = _run(
            segment.reshape(1, -1, channels),
            weight,
            state,
            routes,
            activation="silu",
            cu_seqlens=cu_seqlens,
            has_initial_state=has_initial_state,
        )
        return output.view(2, lengths, channels)

    one_pass_state = torch.randn(4, width - 1, channels, device="cuda", dtype=dtype)
    split_state = one_pass_state.clone()
    zero_state = one_pass_state.clone()
    zero_state[routes.long()] = 0
    one_pass = call(sequences, one_pass_state, fresh)
    zero_history = call(sequences, zero_state, ~fresh)
    head = call(sequences[:, :prefix], split_state, fresh)
    tail = call(sequences[:, prefix:], split_state, ~fresh)
    assert_bitwise(
        (torch.cat((head, tail), dim=1), split_state, zero_history, zero_state),
        (one_pass, one_pass_state, one_pass, one_pass_state),
    )


@pytest.mark.parametrize("layout", ["column_slice", "batch_inner", "channel_major_pool"])
def test_reads_strided_operands_in_place(layout):
    """``x`` is read, and the pool read and advanced, through their own strides."""
    dtype, channels, width = torch.bfloat16, 96, 4
    x = torch.randn(3, 41, channels, device="cuda", dtype=dtype)
    state = torch.randn(5, width - 1, channels, device="cuda", dtype=dtype)
    if layout == "column_slice":
        x = torch.randn(3, 41, 3 * channels, device="cuda", dtype=dtype)[..., channels : 2 * channels]
    elif layout == "batch_inner":
        x = torch.randn(41, 3, channels, device="cuda", dtype=dtype).transpose(0, 1)
    else:
        state = torch.randn(5, channels, width - 1, device="cuda", dtype=dtype).transpose(1, 2)
    weight = torch.randn(channels, width, device="cuda", dtype=dtype)
    routes = torch.tensor((4, 1, 2), device="cuda", dtype=torch.int32)
    expected_state = state.clone(memory_format=torch.contiguous_format)
    expected = _run(x.contiguous(), weight, expected_state, routes, activation="silu")
    actual = _run(x, weight, state, routes, activation="silu")
    assert_bitwise((actual, state), (expected, expected_state))


@pytest.mark.parametrize("operation", ["paged", "decode"])
@pytest.mark.parametrize("backend", KERNEL_BACKENDS)
def test_strided_weight_matches_a_contiguous_one(operation, backend):
    """Triton reads strided weights in place; CuTeDSL requires contiguous weights."""
    channels = 96 if operation == "paged" else 300
    weight = torch.randn(channels, 4, device="cuda", dtype=torch.bfloat16)
    if operation == "paged":
        x, offsets, routes, resumed, end = _packed_case(weight.dtype, channels)
        state = torch.randn(10, 3, channels, device="cuda", dtype=weight.dtype)

        def run(weight, state):
            return paged_causal_conv1d(
                x, weight, state, routes, activation="silu", cu_seqlens=offsets, has_initial_state=resumed, **backend
            )[:, :end]
    else:
        x = torch.randn(3, channels + 5, device="cuda", dtype=weight.dtype)[:, 2 : 2 + channels]
        state = torch.randn(3, 3, channels, device="cuda", dtype=weight.dtype)

        def run(weight, state):
            return causal_conv1d_decode(x, weight, state, activation="silu", **backend)

    strided_weight = weight.t().contiguous().t()
    if backend["kernel_options"]["backend"] == "warpdrive":
        with pytest.raises(ValueError, match="CuTeDSL backend requires a contiguous weight"):
            run(strided_weight, state)
        return
    expected_state = state.clone()
    expected = run(weight, expected_state)
    assert_bitwise((run(strided_weight, state), state), (expected, expected_state))


def test_all_empty_sequences_clear_or_keep_their_slots():
    dtype, channels, width = torch.float16, 64, 4
    x = torch.full((1, 8, channels), float("nan"), device="cuda", dtype=dtype)
    weight = torch.randn(channels, width, device="cuda", dtype=dtype)
    state = torch.randn(6, width - 1, channels, device="cuda", dtype=dtype)
    expected = state.clone()
    expected[3] = 0
    routes = torch.tensor((3, 5, -2), device="cuda", dtype=torch.int32)
    resumed = torch.tensor((False, True, False), device="cuda")
    cu_seqlens = torch.zeros(4, device="cuda", dtype=torch.int32)
    _run(x, weight, state, routes, cu_seqlens=cu_seqlens, has_initial_state=resumed)
    assert_bitwise([state], [expected])


def test_cuda_graph_replay_is_bitwise_eager():
    """Replay changed boundaries, freshness, routing, and values, including null routes."""
    dtype, channels, width = torch.bfloat16, 136, 4
    x, cu_seqlens, routes, resumed, _ = _packed_case(dtype, channels)
    x.nan_to_num_(0.0)
    weight = torch.randn(channels, width, device="cuda", dtype=dtype)
    state = torch.randn(10, width - 1, channels, device="cuda", dtype=dtype)

    def run(pool):
        return _run(x, weight, pool, routes, activation="silu", cu_seqlens=cu_seqlens, has_initial_state=resumed)

    run(state.clone())
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.no_grad(), torch.cuda.graph(graph):
        output = run(state)
    x.add_(0.25)
    state.normal_()
    routes.copy_(torch.tensor((5, -1, 1, 3, 7, 9, 0, 2), device="cuda", dtype=torch.int32))
    resumed.copy_(torch.tensor((True, False, True, False, True, False, True, True), device="cuda"))
    cu_seqlens.copy_(torch.tensor((0, 0, 40, 41, 43, 43, 90, 120, 150), device="cuda", dtype=torch.int32))
    eager_state = state.clone()
    eager = run(eager_state)
    graph.replay()
    torch.cuda.synchronize()
    assert_bitwise((output, state), (eager, eager_state))


@pytest.mark.parametrize("packed", [False, True])
def test_sizes_bind_at_launch(triton_compiles, packed):
    """Batch, token count, and sequence count across 1, multiples of 16, odd, and large values
    reuse one binary per kernel. A dense batch stride adds only whether it is a multiple of 16:
    a batch of one and aligned and unaligned strides build two output binaries."""
    channels, width = 64, 4
    weight = torch.randn(channels, width, device="cuda")
    # (batch or sequence count, tokens, padding that unaligns the dense batch stride)
    cases = ((1, 1, 0), (16, 16, 0), (7, 33, 0), (64, 1000, 0))
    if not packed:
        cases = ((1, 1, 0), (16, 16, 0), (3, 33, 0), (2, 4099, 0), (3, 33, 1), (2, 16, 3))
    for count, tokens, padding in cases:
        if packed:
            lengths = torch.linspace(0, tokens, count + 1, device="cuda").round().to(torch.int32)
            cu_seqlens, batch, sequences = lengths, 1, count
        else:
            cu_seqlens, batch, sequences = None, count, count
        x = torch.randn(batch, tokens * channels + padding, device="cuda")[:, : tokens * channels]
        x = x.unflatten(1, (tokens, channels))
        state = torch.randn(sequences + 1, width - 1, channels, device="cuda")
        routes = torch.arange(1, sequences + 1, device="cuda", dtype=torch.int32)
        kwargs = {"cu_seqlens": cu_seqlens, "has_initial_state": torch.arange(sequences, device="cuda") % 2 == 0}
        expected_state = state.clone()
        expected = _run(x, weight, expected_state, routes, impl="reference", **kwargs)
        assert_bitwise((_run(x, weight, state, routes, **kwargs), state), (expected, expected_state))
    output_binaries = 1 if packed else 2
    assert triton_compiles == {"short_conv_paged_output_kernel": output_binaries, "short_conv_paged_history_kernel": 1}


def test_null_routes_write_exact_zeros_whatever_the_weights():
    """Zero and negative routes write +0.0 and leave the pool alone, even when non-finite weights
    would turn any computed value into NaN."""
    x = torch.randn(1, 40, 16, device="cuda")
    weight = torch.full((16, 4), float("nan"), device="cuda")
    weight[::2] = float("inf")
    state = torch.randn(4, 3, 16, device="cuda")
    expected_state = state.clone()
    routes = torch.tensor((0, -3, 0), device="cuda", dtype=torch.int32)
    cu_seqlens = torch.tensor((0, 10, 10, 40), device="cuda", dtype=torch.int32)
    output = _run(x, weight, state, routes, activation="silu", cu_seqlens=cu_seqlens)
    assert_bitwise((output, state), (torch.zeros_like(output), expected_state))


def test_grids_past_the_launch_limits_raise():
    """Both launches check their grids first: Triton can skip an oversized launch silently, which
    would leave the pool stale. Channel blocks fill grid axis 1, which holds at most 65535."""
    channels = 65535 * 128 + 1
    x = torch.zeros(1, 1, channels, device="cuda", dtype=torch.bfloat16)
    weight = torch.zeros(channels, 2, device="cuda", dtype=x.dtype)
    state = torch.zeros(2, 1, channels, device="cuda", dtype=x.dtype)
    routes = torch.ones(1, device="cuda", dtype=torch.int32)
    with pytest.raises(ValueError, match=r"paged_causal_conv1d\(backend='fused'\) needs .*; split the call"):
        _run(x, weight, state, routes)


def test_registration_and_fullgraph_compile():
    """opcheck covers packed and dense permuted inputs; strict compiles match eager bits."""
    dtype, channels, width = torch.bfloat16, 24, 4
    offsets = torch.tensor((0, 2, 7), device="cuda", dtype=torch.int32)
    x = torch.randn(1, 7, channels, device="cuda", dtype=dtype)
    weight = torch.randn(channels, width, device="cuda", dtype=dtype)
    routes = torch.tensor((4, 2), device="cuda", dtype=torch.int32)
    resumed = torch.tensor((True, False), device="cuda")
    pool = torch.randn(6, width - 1, channels, device="cuda", dtype=dtype)
    dense = torch.randn(5, 2, channels, device="cuda", dtype=dtype).transpose(0, 1)
    for args in (
        (x, weight, pool.clone(), routes, resumed, offsets),
        (dense, weight, pool.clone(), routes, None, None),
    ):
        torch.library.opcheck(triton_short_conv_paged_forward_op, args, {"activation": "silu"})

    def run(x, state):
        return paged_causal_conv1d(
            x,
            weight,
            state,
            routes,
            activation="silu",
            cu_seqlens=offsets,
            has_initial_state=resumed,
            kernel_options=FUSED,
        )

    expected_state, actual_state = pool.clone(), pool.clone()
    with torch.no_grad():
        expected = run(x, expected_state)
        actual = torch.compile(run, fullgraph=True)(x, actual_state)
    assert_bitwise((actual, actual_state), (expected, expected_state))

    def run_dense(x, state):
        return paged_causal_conv1d(x, weight, state, routes, activation="silu", kernel_options=FUSED)

    compiled = torch.compile(run_dense, fullgraph=True, dynamic=True)
    with torch._dynamo.config.patch(error_on_recompile=True), torch.no_grad():
        for tokens in (5, 9):
            x = torch.randn(2, tokens, channels, device="cuda", dtype=dtype)
            expected_state, actual_state = pool.clone(), pool.clone()
            actual = compiled(x, actual_state)
            assert_bitwise((actual, actual_state), (run_dense(x, expected_state), expected_state))
