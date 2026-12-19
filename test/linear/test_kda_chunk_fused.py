"""Public chunk KDA coverage for the fused Triton chunk pipeline.

Also covers paged replay, which runs on both chunk backends.
"""

from __future__ import annotations

import gc
import importlib
import importlib.util
import math

import pytest
import torch
import torch.nn.functional as F

from attn_gym._backends.arch import cuda_runs_sm100_kernels
from attn_gym.linear import ReplayState, chunk_kda, paged_chunk_kda
from attn_gym.linear._delta_rule.replay_ops import chunk_replay_pack_op, chunk_replay_unpack_op
from attn_gym.linear._delta_rule.triton.chunk_scheduler import prepare_ragged_chunk_metadata
from attn_gym.linear.kda.constants import LOG2_E, MAX_GATE_LOWER_BOUND_MAGNITUDE
from attn_gym.linear.kda.naive import chunk_cumsum_ref, naive_chunk_kda
from attn_gym.linear.kda.ops import (
    chunk_bwd_op,
    chunk_bwd_with_state_grad_op,
    chunk_fwd_op,
    chunk_fwd_ragged_paged_op,
    chunk_fwd_with_state_op,
)
from attn_gym.testing.kda import (
    assert_low_precision_accuracy,
    clone_kda_inputs,
    strided_state_pool,
)

# Exercise the Triton kernels even where auto would select warpdrive.
pytestmark = [
    pytest.mark.skipif(
        not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 0),
        reason="fused chunk KDA requires CUDA capability 8.0 or newer",
    ),
    pytest.mark.usefixtures("fused_chunk_default"),
]

_DEFAULT_SCALE = 128**-0.5

_requires_warpdrive = pytest.mark.skipif(
    not cuda_runs_sm100_kernels() or importlib.util.find_spec("cutlass") is None,
    reason="the warpdrive backend requires CuTeDSL on an SM100-family GPU",
)
# Replay-backed paged KDA runs on either chunk backend and must reproduce that backend's own
# unsplit chunk execution bit for bit.
_replay_backends = pytest.mark.parametrize("backend", ["fused", pytest.param("warpdrive", marks=_requires_warpdrive)])


def _inputs(
    *,
    batch: int = 1,
    tokens: int = 128,
    heads: int = 1,
    initial_state: bool = False,
    dtype: torch.dtype = torch.bfloat16,
    requires_grad: bool = True,
) -> tuple[torch.Tensor, ...]:
    head_dim = 128
    shape = (batch, tokens, heads, head_dim)
    q = F.normalize(torch.randn(shape, device="cuda"), dim=-1).to(dtype)
    k = F.normalize(torch.randn(shape, device="cuda"), dim=-1).to(dtype)
    v = torch.randn(shape, device="cuda", dtype=dtype)
    gate = -torch.rand(shape, device="cuda") * math.log(2.0)
    beta = torch.rand(batch, tokens, heads, device="cuda")
    tensors = [q, k, v, gate, beta]
    if initial_state:
        tensors.append(torch.randn(batch, heads, head_dim, head_dim, device="cuda") * 0.01)
    return tuple(tensor.requires_grad_(requires_grad) for tensor in tensors)


def _packed_qkv_tensor(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Place Q, K, and V in one packed projection tensor."""
    batch, tokens, heads, head_dim = q.shape
    qkv = q.new_empty(batch, tokens, 3, heads, head_dim)
    for index, tensor in enumerate((q, k, v)):
        qkv[:, :, index].copy_(tensor.detach())
    qkv.requires_grad_(q.requires_grad or k.requires_grad or v.requires_grad)
    return qkv


def _strided_qkv_views(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return sibling Q/K/V views of one packed projection."""
    return _packed_qkv_tensor(q, k, v).unbind(2)


def _unaligned_view(tensor: torch.Tensor) -> torch.Tensor:
    """Preserve compact logical strides while shifting the base by one element."""
    storage = tensor.new_empty(tensor.numel() + 1)
    view = storage[1:].view(tensor.shape)
    view.copy_(tensor.detach())
    storage.requires_grad_(tensor.requires_grad)
    return view


def _head_major_view(tensor: torch.Tensor) -> torch.Tensor:
    """Create a dense head-major view whose generated outputs must not inherit its strides."""
    storage = tensor.detach().permute(0, 2, 1, 3).contiguous()
    storage.requires_grad_(tensor.requires_grad)
    return storage.permute(0, 2, 1, 3)


def _assert_outputs_and_gradients_match(
    actual: tuple[torch.Tensor, ...],
    expected: tuple[torch.Tensor, ...],
    actual_inputs: tuple[torch.Tensor, ...],
    expected_inputs: tuple[torch.Tensor, ...],
    *,
    exact: bool = False,
) -> None:
    """Compare outputs and their input gradients under identical random cotangents."""
    tolerance = {"rtol": 0, "atol": 0} if exact else {}
    torch.testing.assert_close(actual, expected, **tolerance)
    cotangents = tuple(torch.randn_like(tensor) for tensor in expected)
    expected_grads = torch.autograd.grad(expected, expected_inputs, cotangents)
    actual_grads = torch.autograd.grad(actual, actual_inputs, cotangents)
    torch.testing.assert_close(actual_grads, expected_grads, **tolerance)


def _packed_reference(
    inputs: tuple[torch.Tensor, ...],
    spans: tuple[tuple[int, int], ...],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate packed sequences independently with the naive implementation."""
    q, k, v, gate, beta, initial_state = inputs
    outputs = []
    states = []
    for sequence, (start, end) in enumerate(spans):
        output, state = naive_chunk_kda(
            q[:, start:end],
            k[:, start:end],
            v[:, start:end],
            gate[:, start:end] * LOG2_E,
            beta[:, start:end],
            initial_state=initial_state[sequence : sequence + 1],
            output_final_state=True,
            chunk_size=64,
        )
        outputs.append(output)
        assert state is not None
        states.append(state)
    return torch.cat(outputs, dim=1), torch.cat(states)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_private_chunk_kda_forward_matches_reference(dtype: torch.dtype):
    """Exercise native 16-bit forward factors without the public dtype normalization."""
    torch.manual_seed(2)
    q, k, v, gate, beta = _inputs(tokens=64, dtype=dtype)
    cumulative_gate = chunk_cumsum_ref(gate * LOG2_E, 64)
    actual, aqk, akk = chunk_fwd_op(q, k, v, cumulative_gate, beta, None, _DEFAULT_SCALE, False, "auto")
    golden, _ = naive_chunk_kda(
        q.double(),
        k.double(),
        v.double(),
        (gate * LOG2_E).double(),
        beta.double(),
        chunk_size=64,
    )
    reference, _ = naive_chunk_kda(q, k, v, gate * LOG2_E, beta, chunk_size=64)

    assert actual.dtype == aqk.dtype == akk.dtype == dtype
    assert_low_precision_accuracy(actual, golden, reference, f"private forward {dtype}", source_dtype=dtype)


def test_private_fp16_forward_factors_are_finite_at_gate_limit():
    """Keep the diagonal gate factorization within FP16 range at the public bound."""
    torch.manual_seed(37)
    q, k, v, _gate, beta = _inputs(tokens=64, dtype=torch.float16)
    gate = torch.full_like(q, -MAX_GATE_LOWER_BOUND_MAGNITUDE, dtype=torch.float32)
    cumulative_gate = chunk_cumsum_ref(gate * LOG2_E, 64)

    output, aqk, akk = chunk_fwd_op(q, k, v, cumulative_gate, beta, None, _DEFAULT_SCALE, False, "auto")

    for tensor in (output, aqk, akk):
        assert tensor.dtype == torch.float16
        assert torch.isfinite(tensor).all()


def test_optimized_chunk_kda_matches_reference():
    """Check forward values and the isolated final-state cotangent path."""
    torch.manual_seed(3)
    inputs = _inputs(initial_state=True)
    q, k, v, gate, beta, initial_state = inputs

    output, state = chunk_kda(*inputs, output_final_state=True)
    assert state is not None
    assert output.dtype == torch.bfloat16
    assert state.dtype == torch.float32
    expected, expected_state = naive_chunk_kda(
        q.float(),
        k.float(),
        v.float(),
        gate * LOG2_E,
        beta,
        initial_state=initial_state,
        output_final_state=True,
        chunk_size=64,
    )
    assert expected_state is not None
    torch.testing.assert_close(output.float(), expected, rtol=2e-2, atol=2e-3)
    torch.testing.assert_close(state, expected_state, rtol=2e-2, atol=2e-3)

    d_state = torch.randn_like(state)
    state_inputs = (k, v, gate, beta, initial_state)
    actual_gradients = torch.autograd.grad(state, state_inputs, d_state)
    expected_gradients = torch.autograd.grad(expected_state, state_inputs, d_state)
    for actual_gradient, expected_gradient in zip(
        actual_gradients,
        expected_gradients,
        strict=True,
    ):
        # One rounding step of the gradient's own dtype on top of the FP32 comparison budget.
        scale = expected_gradient.float().abs().max()
        error = (actual_gradient.float() - expected_gradient.float()).abs().max()
        tolerance = 5e-3 + (5e-3 + torch.finfo(actual_gradient.dtype).eps) * scale
        assert error <= tolerance


@pytest.mark.parametrize(("tokens", "packed"), [(128, False), (65, True)])
def test_optimized_chunk_kda_fp16_training_matches_reference(tokens, packed):
    """Exercise native FP16 dense and packed training with state gradients."""
    torch.manual_seed(101)
    actual_inputs = _inputs(tokens=tokens, initial_state=True, dtype=torch.float16)
    expected_inputs = clone_kda_inputs(actual_inputs)
    cu_seqlens = torch.tensor([0, tokens], device="cuda", dtype=torch.int32) if packed else None

    actual, actual_state = chunk_kda(
        *actual_inputs,
        cu_seqlens=cu_seqlens,
        output_final_state=True,
        kernel_options={"autotune": False},
    )
    expected, expected_state = chunk_kda(
        *expected_inputs,
        cu_seqlens=cu_seqlens,
        output_final_state=True,
        impl="reference",
    )
    assert actual_state is not None and expected_state is not None
    actual_loss = actual.float().square().mean() + actual_state.square().mean()
    expected_loss = expected.float().square().mean() + expected_state.square().mean()
    actual_gradients = torch.autograd.grad(actual_loss, actual_inputs)
    expected_gradients = torch.autograd.grad(expected_loss, expected_inputs)

    assert actual.dtype == torch.float16
    assert actual_state.dtype == torch.float32
    torch.testing.assert_close(actual, expected, rtol=3e-2, atol=1e-3)
    torch.testing.assert_close(actual_state, expected_state, rtol=3e-2, atol=1e-3)
    for actual_gradient, expected_gradient in zip(
        actual_gradients,
        expected_gradients,
        strict=True,
    ):
        assert torch.isfinite(actual_gradient).all()
        torch.testing.assert_close(actual_gradient, expected_gradient, rtol=3e-2, atol=1e-3)


def test_optimized_chunk_kda_accepts_strided_packed_qkv_views():
    """Read Q/K/V directly from one packed projection in forward and backward."""
    torch.manual_seed(29)
    q, k, v, gate, beta = _inputs(tokens=128, heads=2)
    q, k, v = _strided_qkv_views(q, k, v)
    expected_stride = (128 * 3 * 2 * 128, 3 * 2 * 128, 128, 1)
    assert all(tensor.stride() == expected_stride for tensor in (q, k, v))
    assert not any(tensor.is_contiguous() for tensor in (q, k, v))
    actual_inputs = (q, k, v, gate, beta)
    expected_inputs = clone_kda_inputs(actual_inputs)
    cu_seqlens = torch.tensor([0, 64, 128], device="cuda", dtype=torch.int32)

    actual_output, actual_state = chunk_kda(
        *actual_inputs,
        cu_seqlens=cu_seqlens,
        output_final_state=True,
    )
    expected_output, expected_state = chunk_kda(
        *expected_inputs,
        cu_seqlens=cu_seqlens,
        output_final_state=True,
    )
    assert actual_state is not None and expected_state is not None
    _assert_outputs_and_gradients_match(
        (actual_output, actual_state),
        (expected_output, expected_state),
        actual_inputs,
        expected_inputs,
    )


def test_optimized_chunk_kda_accumulates_into_packed_qkv_backing():
    """Map compact kernel gradients back through the packed QKV views."""
    torch.manual_seed(41)
    q, k, v, gate, beta = _inputs(tokens=128, heads=2)
    actual_qkv = _packed_qkv_tensor(q, k, v)
    expected_qkv = actual_qkv.detach().clone().requires_grad_()
    actual_q, actual_k, actual_v = actual_qkv.unbind(2)
    expected_q, expected_k, expected_v = (tensor.contiguous() for tensor in expected_qkv.unbind(2))
    cu_seqlens = torch.tensor([0, 64, 128], device="cuda", dtype=torch.int32)

    actual, _ = chunk_kda(
        actual_q,
        actual_k,
        actual_v,
        gate,
        beta,
        cu_seqlens=cu_seqlens,
    )
    expected, _ = chunk_kda(
        expected_q,
        expected_k,
        expected_v,
        gate,
        beta,
        cu_seqlens=cu_seqlens,
    )
    torch.testing.assert_close(actual, expected)
    d_output = torch.randn_like(actual)
    actual_gradient = torch.autograd.grad(actual, actual_qkv, d_output)[0]
    expected_gradient = torch.autograd.grad(expected, expected_qkv, d_output)[0]
    assert actual_gradient.is_contiguous()
    torch.testing.assert_close(actual_gradient, expected_gradient)


def test_optimized_chunk_kda_compacts_unsupported_head_major_qkv_views():
    """Keep compact internal output ABIs when inputs use a head-major layout."""
    torch.manual_seed(37)
    expected_inputs = _inputs(tokens=128, heads=2)
    actual_inputs = list(clone_kda_inputs(expected_inputs))
    actual_inputs[:3] = tuple(_head_major_view(tensor) for tensor in actual_inputs[:3])
    actual_inputs = tuple(actual_inputs)
    assert all(tensor.stride(-1) == 1 for tensor in actual_inputs[:3])
    assert all(tensor.stride(-2) != tensor.shape[-1] for tensor in actual_inputs[:3])

    expected, _ = chunk_kda(*expected_inputs)
    actual, _ = chunk_kda(*actual_inputs)
    torch.testing.assert_close(actual, expected)
    d_output = torch.randn_like(expected)
    expected_gradients = torch.autograd.grad(expected, expected_inputs, d_output)
    actual_gradients = torch.autograd.grad(actual, actual_inputs, d_output)
    for actual_gradient, expected_gradient in zip(actual_gradients, expected_gradients, strict=True):
        torch.testing.assert_close(actual_gradient, expected_gradient)


def test_optimized_chunk_kda_packed_matches_independent_sequences():
    """Keep packed sequence boundaries first-class through forward and backward."""
    torch.manual_seed(13)
    inputs = _inputs(tokens=192, heads=2, initial_state=True)
    q, k, v, gate, beta, _initial_state = inputs
    initial_state = torch.randn(2, 2, 128, 128, device="cuda", requires_grad=True) * 0.01
    inputs = (q, k, v, gate, beta, initial_state)
    cu_seqlens = torch.tensor([0, 64, 192], device="cuda", dtype=torch.int32)

    output, state = chunk_kda(
        *inputs,
        cu_seqlens=cu_seqlens,
        output_final_state=True,
    )
    assert state is not None and state.shape == (2, 2, 128, 128)

    spans = ((0, 64), (64, 192))
    reference_inputs = (q.float(), k.float(), v.float(), gate, beta, initial_state)
    expected_output, expected_state = _packed_reference(reference_inputs, spans)
    golden_inputs = tuple(tensor.detach().double().requires_grad_() for tensor in inputs)
    golden_output, golden_state = _packed_reference(golden_inputs, spans)

    assert_low_precision_accuracy(output, golden_output, expected_output, "packed output")
    assert_low_precision_accuracy(state, golden_state, expected_state, "packed state")
    d_output = torch.randn_like(output)
    d_state = torch.randn_like(state)
    actual_gradients = torch.autograd.grad((output, state), inputs, (d_output, d_state))
    expected_gradients = torch.autograd.grad(
        (expected_output, expected_state),
        inputs,
        (d_output.float(), d_state),
    )
    golden_gradients = torch.autograd.grad(
        (golden_output, golden_state),
        golden_inputs,
        (d_output.double(), d_state.double()),
    )
    for index, (actual_gradient, golden_gradient, expected_gradient) in enumerate(
        zip(actual_gradients, golden_gradients, expected_gradients, strict=True)
    ):
        assert_low_precision_accuracy(
            actual_gradient, golden_gradient, expected_gradient, f"packed input gradient {index}"
        )


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_paged_chunk_kda_updates_strided_pool(state_dtype: torch.dtype):
    """Read and advance routed cache slots without touching page padding."""
    torch.manual_seed(29)
    inputs = _inputs(tokens=192, heads=2, requires_grad=False)
    q, k, v, cumulative_gate, beta = inputs
    cu_seqlens = torch.tensor([0, 64, 192], device="cuda", dtype=torch.int32)
    slots = torch.tensor([4, 2], device="cuda", dtype=torch.int32)
    storage, pool = strided_state_pool(6, q.shape[2], 128, 128, prefix=0, dtype=state_dtype)
    expected_storage = storage.clone()
    state_elements = pool[0].numel()
    expected_pool = expected_storage[:, :state_elements].view_as(pool)

    expected_output, expected_state = chunk_kda(
        q,
        k,
        v,
        cumulative_gate,
        beta,
        expected_pool[slots.long()].float(),
        cu_seqlens=cu_seqlens,
        output_final_state=True,
    )
    assert expected_state is not None
    expected_pool[slots.long()] = expected_state.to(state_dtype)

    output = paged_chunk_kda(
        q,
        k,
        v,
        cumulative_gate,
        beta,
        pool,
        slots,
        cu_seqlens=cu_seqlens,
    )

    torch.testing.assert_close(output, expected_output, rtol=0, atol=0)
    torch.testing.assert_close(storage, expected_storage, rtol=0, atol=0)


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_paged_chunk_kda_matches_pytorch(state_dtype: torch.dtype):
    torch.manual_seed(30)
    q, k, v, cumulative_gate, beta = _inputs(batch=2, tokens=64, requires_grad=False)
    state_indices = torch.tensor([3, 1], device="cuda", dtype=torch.int32)
    state_cache = torch.randn(4, 1, 128, 128, device="cuda", dtype=state_dtype)
    expected_cache = state_cache.clone()
    initial_state = expected_cache[state_indices.long()].float()

    expected_output, expected_state = naive_chunk_kda(
        q.float(),
        k.float(),
        v.float(),
        cumulative_gate.float() * LOG2_E,
        beta,
        initial_state=initial_state,
        output_final_state=True,
    )
    output = paged_chunk_kda(q, k, v, cumulative_gate, beta, state_cache, state_indices)
    assert expected_state is not None
    expected_cache[state_indices.long()] = expected_state.to(state_dtype)

    torch.testing.assert_close(output.float(), expected_output, rtol=2e-2, atol=2e-3)
    torch.testing.assert_close(state_cache, expected_cache, rtol=2e-2, atol=2e-3)


@pytest.mark.parametrize("decode_replay", [False, True], ids=["packed-prefill", "replay-decode"])
def test_paged_chunk_grid_limit_preserves_caches(decode_replay):
    sequences = 65536
    batch, tokens = (sequences, 1) if decode_replay else (1, sequences)
    inputs = _inputs(batch=batch, tokens=tokens, requires_grad=False)
    slots = torch.zeros(sequences, device="cuda", dtype=torch.int32)
    slots[0] = 1
    pool = torch.ones(2, 1, 128, 128, device="cuda")
    offsets = None if decode_replay else torch.arange(sequences + 1, device="cuda", dtype=torch.int32)
    replay = None
    if decode_replay:
        replay = ReplayState(*(x.new_zeros((2, 64, *x.shape[2:])) for x in inputs), slots.new_zeros(2))

    with pytest.raises(ValueError, match="grid-y limit"):
        paged_chunk_kda(*inputs, pool, slots, cu_seqlens=offsets, replay_state=replay)

    assert torch.all(pool == 1)
    if replay is not None:
        assert all(torch.count_nonzero(field) == 0 for field in replay)


def test_paged_chunk_kda_ignores_padding_slots():
    """Zero padding outputs and leave non-positive cache routes untouched."""
    torch.manual_seed(31)
    inputs = _inputs(tokens=128, heads=2, requires_grad=False)
    q, k, v, cumulative_gate, beta = inputs
    cu_seqlens = torch.tensor([0, 64, 128], device="cuda", dtype=torch.int32)
    slots = torch.tensor([3, 0], device="cuda", dtype=torch.int32)
    storage, pool = strided_state_pool(5, q.shape[2], 128, 128, prefix=0)
    before = storage.clone()

    output = paged_chunk_kda(
        q,
        k,
        v,
        cumulative_gate,
        beta,
        pool,
        slots,
        cu_seqlens=cu_seqlens,
    )

    expected, expected_state = chunk_kda(
        q[:, :64],
        k[:, :64],
        v[:, :64],
        cumulative_gate[:, :64],
        beta[:, :64],
        before[3:4, : pool[0].numel()].view(1, q.shape[2], 128, 128),
        output_final_state=True,
    )
    assert expected_state is not None
    torch.testing.assert_close(output[:, :64], expected, rtol=0, atol=0)
    torch.testing.assert_close(output[:, 64:], torch.zeros_like(output[:, 64:]), rtol=0, atol=0)
    torch.testing.assert_close(pool[3], expected_state[0], rtol=0, atol=0)
    torch.testing.assert_close(storage[0], before[0], rtol=0, atol=0)


def test_paged_chunk_kda_initializes_empty_new_slots():
    """An empty fresh sequence still clears the newly assigned cache slot."""
    torch.manual_seed(46)
    inputs = _inputs(tokens=128, heads=2, requires_grad=False)
    q, k, v, cumulative_gate, beta = inputs
    cu_seqlens = torch.tensor([0, 0, 128, 128], device="cuda", dtype=torch.int32)
    slots = torch.tensor([4, 2, 3], device="cuda", dtype=torch.int32)
    has_initial_state = torch.tensor([False, False, True], device="cuda")
    storage, pool = strided_state_pool(5, q.shape[2], 128, 128, prefix=0)
    before = storage.clone()

    paged_chunk_kda(
        q,
        k,
        v,
        cumulative_gate,
        beta,
        pool,
        slots,
        cu_seqlens=cu_seqlens,
        has_initial_state=has_initial_state,
    )

    state_elements = pool[0].numel()
    before_pool = before[:, :state_elements].view_as(pool)
    torch.testing.assert_close(pool[4], torch.zeros_like(pool[4]), rtol=0, atol=0)
    torch.testing.assert_close(pool[3], before_pool[3], rtol=0, atol=0)


def test_paged_chunk_kda_zero_initializes_new_slots():
    torch.manual_seed(47)
    inputs = _inputs(tokens=128, heads=2, requires_grad=False)
    q, k, v, cumulative_gate, beta = inputs
    cu_seqlens = torch.tensor([0, 64, 128], device="cuda", dtype=torch.int32)
    slots = torch.tensor([4, 2], device="cuda", dtype=torch.int32)
    has_initial_state = torch.tensor([True, False], device="cuda")
    storage, pool = strided_state_pool(5, q.shape[2], 128, 128, prefix=0)
    before = storage.clone()

    output = paged_chunk_kda(
        q,
        k,
        v,
        cumulative_gate,
        beta,
        pool,
        slots,
        cu_seqlens=cu_seqlens,
        has_initial_state=has_initial_state,
    )
    state_elements = pool[0].numel()
    original_slot = before[4, :state_elements].view_as(pool[4])
    expected_initial = torch.stack((original_slot, torch.zeros_like(pool[2])))
    expected_output, expected_state = chunk_kda(
        q,
        k,
        v,
        cumulative_gate,
        beta,
        expected_initial,
        cu_seqlens=cu_seqlens,
        output_final_state=True,
    )

    assert expected_state is not None
    torch.testing.assert_close(output, expected_output, rtol=0, atol=0)
    torch.testing.assert_close(pool[2], expected_state[1], rtol=0, atol=0)
    torch.testing.assert_close(storage[0], before[0], rtol=0, atol=0)


@pytest.mark.parametrize(
    ("batch", "tokens", "explicit_offsets", "expected_route"),
    [
        (1, 128, None, "dense"),
        (2, 128, None, "ragged"),
        (1, 65, None, "ragged"),
        (1, 128, [0, 64, 128], "ragged"),
    ],
)
def test_chunk_kda_selects_direct_dense_or_ragged_route(monkeypatch, batch, tokens, explicit_offsets, expected_route):
    """Keep complete single sequences on the direct launcher without a mode object."""
    module = importlib.import_module("attn_gym.linear.kda.impl.fused")
    routes = []

    def dense_forward(q, _k, v, _gate, _beta, _state, _scale, _tune, _schedule, _fastmath):
        assert _fastmath is False
        routes.append("dense")
        factors = q.new_empty((*q.shape[:3], 64))
        return torch.empty_like(v), factors, factors

    def ragged_forward(
        q,
        _k,
        v,
        _gate,
        _beta,
        _state,
        _cu_seqlens,
        _chunk_offsets,
        _scale,
        _tune,
        _schedule,
        _fastmath,
    ):
        assert _fastmath is False
        routes.append("ragged")
        factors = q.new_empty((*q.shape[:3], 64))
        return torch.empty_like(v), factors, factors

    monkeypatch.setattr(module, "chunk_fwd_op", dense_forward)
    monkeypatch.setattr(module, "chunk_fwd_ragged_op", ragged_forward)
    inputs = _inputs(batch=batch, tokens=tokens, requires_grad=False)
    cu_seqlens = None if explicit_offsets is None else torch.tensor(explicit_offsets, device="cuda", dtype=torch.int32)

    output, state = chunk_kda(*inputs, cu_seqlens=cu_seqlens, fastmath=False)

    assert output.shape == inputs[0].shape
    assert state is None
    assert routes == [expected_route]


def test_optimized_chunk_kda_dense_batch_matches_equal_length_packing():
    """Lower a dense batch to independent equal-length packed sequences."""
    torch.manual_seed(43)
    dense_inputs = _inputs(batch=2, tokens=128, heads=2, initial_state=True)
    packed_inputs = clone_kda_inputs(dense_inputs)
    q, k, v, gate, beta, initial_state = packed_inputs
    packed_shape = (1, 256, 2, 128)
    packed_inputs = (
        q.reshape(packed_shape),
        k.reshape(packed_shape),
        v.reshape(packed_shape),
        gate.reshape(packed_shape),
        beta.reshape(1, 256, 2),
        initial_state,
    )
    cu_seqlens = torch.tensor([0, 128, 256], device="cuda", dtype=torch.int32)

    dense_output, dense_state = chunk_kda(*dense_inputs, output_final_state=True)
    packed_output, packed_state = chunk_kda(
        *packed_inputs,
        cu_seqlens=cu_seqlens,
        output_final_state=True,
    )
    assert dense_state is not None and packed_state is not None
    torch.testing.assert_close(dense_output.reshape_as(packed_output), packed_output, rtol=0, atol=0)
    torch.testing.assert_close(dense_state, packed_state, rtol=0, atol=0)

    d_output = torch.randn_like(dense_output)
    d_state = torch.randn_like(dense_state)
    dense_gradients = torch.autograd.grad((dense_output, dense_state), dense_inputs, (d_output, d_state))
    packed_gradients = torch.autograd.grad(
        (packed_output, packed_state),
        packed_inputs,
        (d_output.reshape_as(packed_output), d_state),
    )
    for dense_gradient, packed_gradient in zip(dense_gradients, packed_gradients, strict=True):
        torch.testing.assert_close(dense_gradient.reshape_as(packed_gradient), packed_gradient, rtol=0, atol=0)


def test_chunk_kda_single_sequence_metadata_matches_dense_path():
    """Treat caller-provided ``[0, T]`` metadata as the dense degenerate case."""
    torch.manual_seed(17)
    dense_inputs = _inputs(tokens=128, heads=2, initial_state=True)
    explicit_inputs = clone_kda_inputs(dense_inputs)
    # Pinned: the dense and ragged lowerings have different tuning keys, so timing noise could
    # pick different backward tiles for each and change gradient bits.
    pinned = {"autotune": False}

    dense_output, dense_state = chunk_kda(*dense_inputs, output_final_state=True, kernel_options=pinned)
    explicit_output, explicit_state = chunk_kda(
        *explicit_inputs,
        cu_seqlens=torch.tensor([0, 128], device="cuda", dtype=torch.int32),
        output_final_state=True,
        kernel_options=pinned,
    )
    assert dense_state is not None and explicit_state is not None
    torch.testing.assert_close(explicit_output, dense_output, rtol=0, atol=0)
    torch.testing.assert_close(explicit_state, dense_state, rtol=0, atol=0)

    d_output = torch.randn_like(dense_output)
    d_state = torch.randn_like(dense_state)
    dense_gradients = torch.autograd.grad((dense_output, dense_state), dense_inputs, (d_output, d_state))
    explicit_gradients = torch.autograd.grad((explicit_output, explicit_state), explicit_inputs, (d_output, d_state))
    # Forward values and most gradients stay bitwise across the two lowerings.
    # The exception is the FP32 gradient at the internal chunk-scan boundary:
    # it is the only output assembled by software FP32 reduction chains (dq/dk/dv come
    # from MMA accumulators with hardware-fixed order), and the dense versus ragged
    # constexpr specializations of the wy/dqkg backward kernel schedule those
    # chains differently, so it accumulates a few rounding steps near zero and
    # gets an absolute bound instead of bit equality.
    gate_index = 3
    for index, (explicit_gradient, dense_gradient) in enumerate(zip(explicit_gradients, dense_gradients, strict=True)):
        atol = 1e-8 if index == gate_index else 0.0
        torch.testing.assert_close(explicit_gradient, dense_gradient, rtol=0, atol=atol)


def test_optimized_chunk_kda_autograd_without_initial_state():
    """Exercise the isolated output cotangent path with identical BF16-rounded values."""
    torch.manual_seed(4)
    inputs = _inputs(heads=2)
    q, k, v, gate, beta = inputs
    d_output = torch.randn_like(q)

    output, state = chunk_kda(*inputs)
    assert state is None
    actual_gradients = torch.autograd.grad(output, inputs, d_output)
    reference_output, _ = naive_chunk_kda(
        q.float(),
        k.float(),
        v.float(),
        gate * LOG2_E,
        beta,
        chunk_size=64,
    )
    expected_gradients = torch.autograd.grad(reference_output, inputs, d_output.float())
    for actual_gradient, expected_gradient in zip(
        actual_gradients,
        expected_gradients,
        strict=True,
    ):
        # One rounding step of the gradient's own dtype on top of the FP32 comparison budget.
        scale = expected_gradient.float().abs().max()
        error = (actual_gradient.float() - expected_gradient.float()).abs().max()
        tolerance = 5e-3 + (5e-3 + torch.finfo(actual_gradient.dtype).eps) * scale
        assert error <= tolerance


def test_kda_tensor_descriptor_and_pointer_paths_match(monkeypatch):
    """Keep the Triton tensor-descriptor (TMA) path bitwise equivalent to its pointer fallback."""
    torch.manual_seed(41)
    descriptor_inputs = _inputs(heads=2)
    d_output = torch.randn_like(descriptor_inputs[0])

    descriptor_output, state = chunk_kda(*descriptor_inputs)
    assert state is None
    descriptor_gradients = torch.autograd.grad(descriptor_output, descriptor_inputs, d_output)

    for module_name, attribute in (
        ("attn_gym.linear.kda.fwd.triton.chunk_gla_fwd_o", "can_use_tensor_descriptors"),
        ("attn_gym.linear.kda.bwd.triton.chunk_kda_bwd_daqk", "can_use_tensor_descriptors"),
    ):
        module = importlib.import_module(module_name)
        monkeypatch.setattr(module, attribute, lambda *_tensors: False)

    pointer_inputs = clone_kda_inputs(descriptor_inputs)
    pointer_output, state = chunk_kda(*pointer_inputs)
    assert state is None
    pointer_gradients = torch.autograd.grad(pointer_output, pointer_inputs, d_output)

    torch.testing.assert_close(pointer_output, descriptor_output, rtol=0, atol=0)
    for pointer_gradient, descriptor_gradient in zip(
        pointer_gradients,
        descriptor_gradients,
        strict=True,
    ):
        torch.testing.assert_close(pointer_gradient, descriptor_gradient, rtol=0, atol=0)


def test_kda_offset_width_specializations_match(monkeypatch):
    """Keep the normal int32 and large-storage int64 specializations equivalent."""
    torch.manual_seed(40)
    inputs = _inputs(heads=2)
    d_output = torch.randn_like(inputs[0])

    for module_name, attribute in (
        ("attn_gym.linear.kda.fwd.triton.chunk_gla_fwd_o", "can_use_tensor_descriptors"),
        ("attn_gym.linear.kda.bwd.triton.chunk_kda_bwd_daqk", "can_use_tensor_descriptors"),
    ):
        module = importlib.import_module(module_name)
        monkeypatch.setattr(module, attribute, lambda *_tensors: False)

    # Pinned: a tuned run may pick different winners for the two widths.
    pinned = {"autotune": False}
    output32, state = chunk_kda(*inputs, kernel_options=pinned)
    assert state is None
    gradients32 = torch.autograd.grad(output32, inputs, d_output)

    monkeypatch.setattr("attn_gym._backends.triton.utils.force_int64_offsets", True)

    inputs64 = clone_kda_inputs(inputs)
    output64, state = chunk_kda(*inputs64, kernel_options=pinned)
    assert state is None
    gradients64 = torch.autograd.grad(output64, inputs64, d_output)

    torch.testing.assert_close(output64, output32, rtol=0, atol=0)
    for gradient64, gradient32 in zip(gradients64, gradients32, strict=True):
        torch.testing.assert_close(gradient64, gradient32, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_chunk_kda_op_registration(dtype):
    """Validate schema, fake tensors, and AOT dispatch for both raw forward operators."""
    torch.manual_seed(5)
    q, k, v, gate, beta, initial_state = _inputs(initial_state=True, dtype=dtype, requires_grad=False)
    cumulative_gate = chunk_cumsum_ref(gate * LOG2_E, 64)
    q, k, v = _strided_qkv_views(q, k, v)
    # The raw operators are intentionally not differentiable; autograd lives in the
    # _ChunkKDA autograd.Function, covered by the gradient tests above.
    args = (q, k, v, cumulative_gate, beta, initial_state, _DEFAULT_SCALE, True, "auto")
    torch.library.opcheck(chunk_fwd_op, args, rtol=2e-2, atol=2e-3)
    torch.library.opcheck(chunk_fwd_with_state_op, args, rtol=2e-2, atol=2e-3)


def test_raw_chunk_rejects_key_width_without_aligned_rows():
    q, k, v, cumulative_gate, beta = _inputs(tokens=64, requires_grad=False)
    # Even a compact copy has a 254-byte row, unsuitable for TMA.
    q = q[..., :127]
    with pytest.raises(ValueError, match="16-byte-aligned token rows"):
        chunk_fwd_op(q, k, v, cumulative_gate, beta, None, _DEFAULT_SCALE, False, "auto")


def test_raw_paged_chunk_rejects_grouped_value_heads():
    q, k, v, cumulative_gate, beta = _inputs(tokens=64, requires_grad=False)
    v = v.repeat(1, 1, 2, 1)
    pool = torch.zeros(2, v.size(2), 128, 128, device=q.device)
    cu = torch.tensor([0, 64], dtype=torch.int32, device=q.device)
    offsets = prepare_ragged_chunk_metadata(cu, 64, 64).chunk_offsets
    slots = torch.ones(1, dtype=torch.int32, device=q.device)
    # A pool that matches V alone is valid for GDN, not chunk KDA.
    with pytest.raises(ValueError, match="matching q and v head counts"):
        chunk_fwd_ragged_paged_op(q, k, v, cumulative_gate, beta, pool, slots, None, cu, offsets, False, "auto")


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_chunk_kda_paged_op_registration(state_dtype: torch.dtype):
    """Validate the mutating paged schema, fake tensor, and AOT behavior."""
    torch.manual_seed(37)
    q, k, v, cumulative_gate, beta = _inputs(tokens=128, heads=2, requires_grad=False)
    cu_seqlens = torch.tensor([0, 64, 128], device="cuda", dtype=torch.int32)
    metadata = prepare_ragged_chunk_metadata(cu_seqlens, q.shape[1], 64)
    _storage, pool = strided_state_pool(5, q.shape[2], 128, 128, prefix=0, dtype=state_dtype)
    slots = torch.tensor([4, 2], device="cuda", dtype=torch.int32)
    has_initial_state = torch.tensor([True, False], device="cuda")

    torch.library.opcheck(
        chunk_fwd_ragged_paged_op,
        (
            q,
            k,
            v,
            cumulative_gate,
            beta,
            pool,
            slots,
            has_initial_state,
            cu_seqlens,
            metadata.chunk_offsets,
            True,
            "auto",
        ),
        rtol=2e-2,
        atol=2e-3,
    )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_chunk_kda_backward_op_registration(dtype):
    """Validate the intentionally first-order backward operator registrations."""
    torch.manual_seed(6)
    q, k, v, gate, beta, initial_state = _inputs(initial_state=True, dtype=dtype, requires_grad=False)
    cumulative_gate = chunk_cumsum_ref(gate * LOG2_E, 64)
    operands = (q, k, v, cumulative_gate, beta)
    _, state, Aqk, Akk = chunk_fwd_with_state_op(*operands, initial_state, _DEFAULT_SCALE, True, "auto")
    for op, entry in ((chunk_bwd_op, None), (chunk_bwd_with_state_grad_op, initial_state)):
        torch.library.opcheck(
            op,
            (
                *operands,
                Aqk,
                Akk,
                None,
                None,
                None,
                torch.randn_like(state),
                entry,
                _DEFAULT_SCALE,
                False,
                True,
                "auto",
            ),
            test_utils=("test_schema", "test_faketensor", "test_aot_dispatch_dynamic"),
            rtol=2e-2,
            atol=2e-3,
        )


@pytest.mark.parametrize(
    "dtype,initial_state,output_final_state",
    [
        (torch.float32, False, False),
        (torch.bfloat16, False, True),
        (torch.bfloat16, True, False),
        (torch.bfloat16, True, True),
        (torch.float16, True, True),
    ],
    ids=["fp32-output", "no-initial", "no-final", "initial-and-final", "fp16"],
)
def test_chunk_kda_fullgraph_forward_and_backward(dtype, initial_state, output_final_state):
    """Capture the public operation and its registered backward as one strict graph."""
    torch.manual_seed(7)
    eager_inputs = _inputs(initial_state=initial_state, dtype=dtype)
    compiled_inputs = clone_kda_inputs(eager_inputs)

    def operation(*args):
        return chunk_kda(*args, output_final_state=output_final_state)

    expected = operation(*eager_inputs)
    actual = torch.compile(operation, fullgraph=True)(*compiled_inputs)
    if output_final_state:
        assert actual[1] is not None and expected[1] is not None
    else:
        assert actual[1] is None and expected[1] is None
        actual, expected = actual[:1], expected[:1]
    _assert_outputs_and_gradients_match(actual, expected, compiled_inputs, eager_inputs)


def test_chunk_kda_shape_packed_batch_fullgraph_forward_and_backward():
    """Compile generated dense-batch boundaries through graph-safe packed scheduling."""
    torch.manual_seed(47)
    eager_inputs = _inputs(batch=2, tokens=128)
    compiled_inputs = clone_kda_inputs(eager_inputs)

    def operation(*args):
        return chunk_kda(*args)[0]

    expected = operation(*eager_inputs)
    actual = torch.compile(operation, fullgraph=True)(*compiled_inputs)
    _assert_outputs_and_gradients_match((actual,), (expected,), compiled_inputs, eager_inputs, exact=True)


def test_chunk_kda_packed_fullgraph_forward_and_backward():
    """Keep packed metadata inside the strict compiled forward and backward graph."""
    torch.manual_seed(17)
    eager_inputs = _inputs(tokens=128, heads=2)
    compiled_inputs = list(clone_kda_inputs(eager_inputs))
    compiled_inputs[:3] = _strided_qkv_views(*eager_inputs[:3])
    compiled_inputs = tuple(compiled_inputs)
    assert not any(tensor.is_contiguous() for tensor in compiled_inputs[:3])
    cu_seqlens = torch.tensor([0, 64, 128], device="cuda", dtype=torch.int32)

    def operation(*args):
        return chunk_kda(*args, cu_seqlens=cu_seqlens)[0]

    expected = operation(*eager_inputs)
    actual = torch.compile(operation, fullgraph=True)(*compiled_inputs)
    _assert_outputs_and_gradients_match((actual,), (expected,), compiled_inputs, eager_inputs)


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_paged_chunk_kda_fullgraph_compile(state_dtype: torch.dtype):
    """Compile the public paged path while preserving in-place cache updates."""
    torch.manual_seed(41)
    inputs = _inputs(tokens=192, heads=2, requires_grad=False)
    cu_seqlens = torch.tensor([0, 64, 192], device="cuda", dtype=torch.int32)
    slots = torch.tensor([5, 2], device="cuda", dtype=torch.int32)
    eager_storage, eager_pool = strided_state_pool(6, inputs[0].shape[2], 128, 128, prefix=0, dtype=state_dtype)
    compiled_storage, compiled_pool = strided_state_pool(6, inputs[0].shape[2], 128, 128, prefix=0, dtype=state_dtype)
    compiled_storage.copy_(eager_storage)

    def operation(state_pool):
        return paged_chunk_kda(
            *inputs,
            state_pool,
            slots,
            cu_seqlens=cu_seqlens,
        )

    expected = operation(eager_pool)
    output = torch.compile(operation, fullgraph=True)(compiled_pool)

    torch.testing.assert_close(output, expected, rtol=0, atol=0)
    torch.testing.assert_close(compiled_storage, eager_storage, rtol=0, atol=0)


def test_chunk_kda_fullgraph_unaligned_qkv_fallback():
    """Apply the same runtime alignment fallback in eager and compiled execution."""
    torch.manual_seed(31)
    expected_inputs = _inputs(heads=2)
    actual_inputs = list(clone_kda_inputs(expected_inputs))
    actual_inputs[:3] = tuple(_unaligned_view(tensor) for tensor in actual_inputs[:3])
    actual_inputs = tuple(actual_inputs)
    assert all(tensor.data_ptr() % 16 == 2 for tensor in actual_inputs[:3])

    def operation(*args):
        return chunk_kda(*args)[0]

    expected = operation(*expected_inputs)
    actual = torch.compile(operation, fullgraph=True)(*actual_inputs)
    _assert_outputs_and_gradients_match((actual,), (expected,), actual_inputs, expected_inputs)


def test_chunk_kda_reduce_overhead_backward():
    """Keep CUDA Graph warmup allocations local to the compiled invocation."""
    inputs = _inputs(heads=2)

    def operation(*args):
        output, _ = chunk_kda(*args)
        return output.float().square().mean()

    loss = torch.compile(operation, fullgraph=True, mode="reduce-overhead")(*inputs)
    gradients = torch.autograd.grad(loss, inputs)
    assert all(gradient.isfinite().all() for gradient in gradients)


def test_chunk_kda_rejects_higher_order_autograd():
    """Keep the composed backward explicitly first-order."""
    q, k, v, gate, beta = _inputs()
    output, _ = chunk_kda(q, k, v, gate, beta)
    gradient = torch.autograd.grad(output.float().sum(), q, create_graph=True)[0]
    with pytest.raises(RuntimeError, match="does not require grad"):
        torch.autograd.grad(gradient.float().sum(), q)


def test_chunk_kda_cuda_graph_replay():
    """Capture and replay the composed forward and backward after warmup."""
    torch.manual_seed(7)
    inputs = _inputs(initial_state=True)
    warm_output, warm_state = chunk_kda(*inputs, output_final_state=True)
    assert warm_state is not None
    warm_gradients = torch.autograd.grad(warm_output.float().sum() + warm_state.sum(), inputs)
    del warm_output, warm_state, warm_gradients
    gc.collect()
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output, state = chunk_kda(*inputs, output_final_state=True)
        assert state is not None
        gradients = torch.autograd.grad(output.float().sum() + state.sum(), inputs)
    captured_state = state.clone()

    with torch.no_grad():
        inputs[2].mul_(0.5)
    expected_inputs = clone_kda_inputs(inputs)
    expected_output, expected_state = chunk_kda(*expected_inputs, output_final_state=True)
    assert expected_state is not None
    expected_gradients = torch.autograd.grad(expected_output.float().sum() + expected_state.sum(), expected_inputs)
    graph.replay()
    torch.cuda.synchronize()

    assert not torch.equal(state, captured_state)
    torch.testing.assert_close(output, expected_output)
    torch.testing.assert_close(state, expected_state)
    for actual_gradient, expected_gradient in zip(gradients, expected_gradients, strict=True):
        torch.testing.assert_close(actual_gradient, expected_gradient)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_chunk_kda_packed_cuda_graph_replays_boundaries_and_backward(dtype):
    """Replay packed metadata and gradients without capture-time host transfers."""
    torch.manual_seed(23)
    inputs = _inputs(tokens=192, heads=2, dtype=dtype)
    cu_seqlens = torch.tensor([0, 64, 192], device="cuda", dtype=torch.int32)
    warm_output, _ = chunk_kda(*inputs, cu_seqlens=cu_seqlens)
    warm_gradients = torch.autograd.grad(warm_output.float().sum(), inputs)
    del warm_output, warm_gradients
    gc.collect()
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output, _ = chunk_kda(*inputs, cu_seqlens=cu_seqlens)
        gradients = torch.autograd.grad(output.float().sum(), inputs)

    with torch.no_grad():
        inputs[2].mul_(0.5)
        cu_seqlens.copy_(torch.tensor([0, 128, 192], device="cuda", dtype=torch.int32))
    expected_inputs = clone_kda_inputs(inputs)
    expected_output, _ = chunk_kda(*expected_inputs, cu_seqlens=cu_seqlens)
    expected_gradients = torch.autograd.grad(expected_output.float().sum(), expected_inputs)
    graph.replay()
    torch.cuda.synchronize()

    torch.testing.assert_close(output, expected_output)
    for actual_gradient, expected_gradient in zip(gradients, expected_gradients, strict=True):
        torch.testing.assert_close(actual_gradient, expected_gradient)


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_paged_chunk_kda_cuda_graph_replay(state_dtype: torch.dtype):
    """Replay changed cache routing, values, and packed boundaries."""
    torch.manual_seed(43)
    inputs = _inputs(tokens=192, heads=2, requires_grad=False)
    q, k, v, cumulative_gate, beta = inputs
    cu_seqlens = torch.tensor([0, 64, 192], device="cuda", dtype=torch.int32)
    slots = torch.tensor([5, 2], device="cuda", dtype=torch.int32)
    storage, pool = strided_state_pool(7, q.shape[2], 128, 128, prefix=0, dtype=state_dtype)
    paged_chunk_kda(
        q,
        k,
        v,
        cumulative_gate,
        beta,
        pool,
        slots,
        cu_seqlens=cu_seqlens,
    )
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = paged_chunk_kda(
            q,
            k,
            v,
            cumulative_gate,
            beta,
            pool,
            slots,
            cu_seqlens=cu_seqlens,
        )

    with torch.no_grad():
        storage.add_(0.25)
        slots.copy_(torch.tensor([6, 1], device="cuda", dtype=torch.int32))
        cu_seqlens.copy_(torch.tensor([0, 128, 192], device="cuda", dtype=torch.int32))
        v.mul_(0.9)
    expected_storage = storage.clone()
    state_elements = pool[0].numel()
    expected_pool = expected_storage[:, :state_elements].view_as(pool)
    expected = paged_chunk_kda(
        q,
        k,
        v,
        cumulative_gate,
        beta,
        expected_pool,
        slots,
        cu_seqlens=cu_seqlens,
    )

    graph.replay()
    torch.cuda.synchronize()

    torch.testing.assert_close(output, expected, rtol=0, atol=0)
    torch.testing.assert_close(storage, expected_storage, rtol=0, atol=0)


@pytest.mark.parametrize("cut", [5, 8, 37])
def test_chunk_kda_forward_prefix_ignores_future_tokens(cut):
    """Perturbing only future tokens must leave causal-prefix output bitwise unchanged.

    The intra-chunk rebase splits ``2^{g_i - g_j}`` into two separately rounded factors,
    so a reference row drawn from the future lets a later token perturb an earlier
    result even though the reference cancels in exact arithmetic. The cuts land inside a
    16-row subchunk, where a midpoint reference moves as the suffix changes. See
    NOTE [Causal gate reference].
    """
    torch.manual_seed(11)
    tokens, heads = 128, 2
    shape = (1, tokens, heads, 128)
    query = F.normalize(torch.randn(shape, device="cuda"), dim=-1).to(torch.bfloat16)
    key = F.normalize(torch.randn(shape, device="cuda"), dim=-1).to(torch.bfloat16)
    value = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
    beta = torch.rand(1, tokens, heads, device="cuda")
    increments = -torch.rand(shape, device="cuda")

    def forward(tensors, gate_increments):
        """Run the public core from per-token gate increments."""
        output, _ = chunk_kda(*tensors, gate_increments, beta)
        return output

    baseline = forward((query, key, value), increments)

    # Rebuild the suffix of every operand, including the gate the reference is drawn from.
    variant = [tensor.clone() for tensor in (query, key, value)]
    for tensor in variant:
        tensor[:, cut:] = torch.randn_like(tensor[:, cut:])
    variant_increments = increments.clone()
    variant_increments[:, cut:] = -torch.rand_like(variant_increments[:, cut:])
    perturbed = forward(tuple(variant), variant_increments)

    assert not torch.equal(baseline[:, cut:], perturbed[:, cut:]), (
        "the suffix perturbation did not take effect, so the test proves nothing"
    )
    torch.testing.assert_close(perturbed[:, :cut], baseline[:, :cut], rtol=0, atol=0)


def test_chunk_kda_validates_public_contract():
    """Reject malformed inputs at the opaque boundary before a kernel launch."""
    q, k, v, gate, beta = _inputs(requires_grad=False)

    with pytest.raises(ValueError, match="k must have shape"):
        chunk_kda(q, k[:, :-1], v, gate, beta)
    with pytest.raises(ValueError, match="beta must have shape"):
        chunk_kda(q, k, v, gate, beta[:, :-1])
    with pytest.raises(ValueError, match="initial_state must have shape"):
        chunk_kda(q, k, v, gate, beta, q.new_empty(1, 1, 64, 128))
    with pytest.raises(ValueError, match="nonempty"):
        chunk_kda(q[:, :0], k[:, :0], v[:, :0], gate[:, :0], beta[:, :0])
    with pytest.raises(ValueError, match="same device"):
        chunk_kda(q, k, v, gate, beta.cpu())
    with pytest.raises(TypeError, match="inputs must use one of"):
        chunk_kda(q.double(), k, v, gate, beta)


def test_paged_chunk_kda_validates_public_contract():
    q, k, v, gate, beta = _inputs(requires_grad=False)
    _storage, pool = strided_state_pool(3, q.shape[2], 128, 128, prefix=0)
    slots = torch.tensor([2], device="cuda", dtype=torch.int32)

    with pytest.raises(ValueError, match="paged state pool must have shape"):
        paged_chunk_kda(q, k, v, gate, beta, pool[:, :, :-1], slots)
    with pytest.raises(ValueError, match="state pool must be on q.device"):
        paged_chunk_kda(q, k, v, gate, beta, pool.cpu(), slots)
    with pytest.raises(ValueError, match="state_indices must be"):
        paged_chunk_kda(q, k, v, gate, beta, pool, slots.long())
    with pytest.raises(RuntimeError, match="inference-only"):
        paged_chunk_kda(q.requires_grad_(), k, v, gate, beta, pool, slots)


@_replay_backends
@pytest.mark.parametrize(
    "num_sequences,tokens,heads,active",
    [
        pytest.param(1, 4096, 32, False, id="large-tile-dimension"),
        pytest.param(256, 32, 2, True, id="many-short-sequences"),
    ],
)
def test_paged_chunk_kda_replay_prefill_scaling(
    num_sequences: int,
    tokens: int,
    heads: int,
    active: bool,
    backend: str,
):
    """Replay prefill supports large feature grids and many short requests."""
    if active:
        inputs = _inputs(batch=num_sequences, tokens=tokens, heads=heads, requires_grad=False)
        expected, _ = chunk_kda(
            *inputs,
            kernel_options={"backend": backend, "schedule": "static", "autotune": False},
        )
        state_indices = torch.arange(1, num_sequences + 1, device="cuda", dtype=torch.int32)
        num_slots = num_sequences + 1
    else:
        shape = (num_sequences, tokens, heads, 128)
        inputs = (
            torch.zeros(shape, device="cuda", dtype=torch.bfloat16),
            torch.zeros(shape, device="cuda", dtype=torch.bfloat16),
            torch.zeros(shape, device="cuda", dtype=torch.bfloat16),
            torch.zeros(shape, device="cuda"),
            torch.zeros(shape[:-1], device="cuda"),
        )
        expected = torch.zeros_like(inputs[2])
        state_indices = torch.zeros(num_sequences, device="cuda", dtype=torch.int32)
        num_slots = 1

    packed_inputs = tuple(tensor.view(1, num_sequences * tokens, *tensor.shape[2:]) for tensor in inputs)
    state_cache = torch.zeros((num_slots, heads, 128, 128), device="cuda")
    replay_state = ReplayState(
        *(tensor.new_zeros((num_slots, 64, *tensor.shape[2:])) for tensor in packed_inputs),
        torch.zeros(num_slots, device="cuda", dtype=torch.int32),
    )
    cu_seqlens = torch.arange(num_sequences + 1, device="cuda", dtype=torch.int32) * tokens

    output = paged_chunk_kda(
        *packed_inputs,
        state_cache,
        state_indices,
        cu_seqlens=cu_seqlens,
        kernel_options={"backend": backend, "schedule": "persistent", "autotune": False},
        replay_state=replay_state,
    )

    assert torch.equal(output.view_as(expected), expected)
    expected_count = tokens % 64 if active else 0
    assert torch.equal(
        replay_state.count[state_indices[state_indices > 0].long()],
        replay_state.count.new_full((num_sequences if active else 0,), expected_count),
    )


@_replay_backends
@pytest.mark.parametrize(
    "prefill_tokens,total_tokens,slots",
    [
        (1, 7, (2,)),
        (63, 75, (2,)),
        (64, 75, (2,)),
        (70, 75, (3, 1)),
        (130, 139, (2,)),
        (70, 75, (2, 0)),
    ],
    ids=[
        "decode_from_fresh_slot",
        "prefill_before_boundary",
        "prefill_on_boundary",
        "multiple_active_slots",
        "multiple_chunks",
        "padding_slot",
    ],
)
def test_paged_chunk_kda_replay_matches_unsplit_chunk_execution(
    prefill_tokens: int,
    total_tokens: int,
    slots: tuple[int, ...],
    backend: str,
):
    """Execution partitioning and cache routing preserve canonical chunk results."""
    torch.manual_seed(48)
    q, k, v, gate, beta = _inputs(batch=len(slots), tokens=total_tokens, heads=2, requires_grad=False)
    expected, _ = chunk_kda(
        q,
        k,
        v,
        gate,
        beta,
        kernel_options={"backend": backend, "schedule": "static", "autotune": False},
    )
    state_indices = torch.tensor(slots, device="cuda", dtype=torch.int32)
    padding = state_indices <= 0
    expected[padding] = 0
    num_slots = max(slots) + 1
    state_cache = torch.randn(num_slots, 2, 128, 128, device="cuda")
    layout = ReplayState.slot_layout(q.shape[2], q.shape[3])
    replay_state = ReplayState(
        *(torch.zeros((num_slots, *shape), device=q.device, dtype=dtype) for shape, dtype in layout)
    )
    for cache in replay_state[1:3]:
        cache.normal_()
    replay_state[3].uniform_(-1.0, 0.0)
    replay_state[4].uniform_(0.0, 1.0)
    replay_state[-1].fill_(7)
    padding_slots = state_indices[padding].long()
    state_before = state_cache[padding_slots].clone()
    replay_before = tuple(cache[padding_slots].clone() for cache in replay_state)

    outputs = [
        paged_chunk_kda(
            q[:, :prefill_tokens],
            k[:, :prefill_tokens],
            v[:, :prefill_tokens],
            gate[:, :prefill_tokens],
            beta[:, :prefill_tokens],
            state_cache,
            state_indices,
            has_initial_state=padding,
            kernel_options={"backend": backend, "schedule": "static", "autotune": False},
            replay_state=replay_state,
        )
    ]
    for position in range(prefill_tokens, total_tokens):
        outputs.append(
            paged_chunk_kda(
                q[:, position : position + 1],
                k[:, position : position + 1],
                v[:, position : position + 1],
                gate[:, position : position + 1],
                beta[:, position : position + 1],
                state_cache,
                state_indices,
                kernel_options={"backend": backend, "schedule": "static", "autotune": False},
                replay_state=replay_state,
            )
        )

    assert torch.equal(torch.cat(outputs, dim=1), expected)
    completed_tokens = total_tokens // 64 * 64
    active_slots = state_indices[state_indices > 0].long()
    assert torch.equal(
        replay_state.count[active_slots, 0],
        replay_state[-1].new_full((active_slots.numel(),), total_tokens % 64),
    )
    if completed_tokens:
        _, expected_boundary = chunk_kda(
            q[:, :completed_tokens],
            k[:, :completed_tokens],
            v[:, :completed_tokens],
            gate[:, :completed_tokens],
            beta[:, :completed_tokens],
            output_final_state=True,
            kernel_options={"backend": backend, "schedule": "static", "autotune": False},
        )
        assert expected_boundary is not None
        expected_state = expected_boundary[state_indices > 0]
    else:
        expected_state = torch.zeros_like(state_cache[active_slots])
    assert torch.equal(state_cache[active_slots], expected_state)

    assert torch.equal(state_cache[padding_slots], state_before)
    assert all(
        torch.equal(cache[padding_slots], expected) for cache, expected in zip(replay_state, replay_before, strict=True)
    )


@_replay_backends
@pytest.mark.parametrize(
    "slots,has_initial_state,pending_slot",
    [
        ((2, 3), (False, True), 3),
        ((0, 1), (True, False), None),
    ],
    ids=["distinct_state", "leading_padding"],
)
def test_paged_chunk_kda_packed_replay_matches_independent_sequences(
    slots: tuple[int, int],
    has_initial_state: tuple[bool, bool],
    pending_slot: int | None,
    backend: str,
):
    """Packed replay uses logical sequence metadata while reading batch row zero."""
    torch.manual_seed(51)
    q, k, v, gate, beta = _inputs(tokens=64, heads=2, requires_grad=False)
    cu_seqlens = torch.tensor([0, 32, 64], device="cuda", dtype=torch.int32)
    state_indices = torch.tensor(slots, device="cuda", dtype=torch.int32)
    initial_flags = torch.tensor(has_initial_state, device="cuda")
    num_slots = max(slots) + 2
    state_cache = torch.randn(num_slots, 2, 128, 128, device="cuda")
    replay_state = tuple(tensor.new_zeros((num_slots, 64, *tensor.shape[2:])) for tensor in (q, k, v, gate, beta)) + (
        torch.zeros(num_slots, device=q.device, dtype=torch.int32),
    )
    replay_state[1].copy_(F.normalize(torch.randn_like(replay_state[1]), dim=-1))
    replay_state[2].normal_()
    replay_state[3].uniform_(-1.0, 0.0)
    replay_state[4].uniform_(0.0, 1.0)
    if pending_slot is not None:
        replay_state[-1][pending_slot] = 48

    expected_state = state_cache.clone()
    expected_replay = tuple(cache.clone() for cache in replay_state)
    expected_output = torch.zeros_like(v)
    for sequence in range(2):
        token_slice = slice(sequence * 32, (sequence + 1) * 32)
        expected_output[:, token_slice] = paged_chunk_kda(
            q[:, token_slice],
            k[:, token_slice],
            v[:, token_slice],
            gate[:, token_slice],
            beta[:, token_slice],
            expected_state,
            state_indices[sequence : sequence + 1],
            has_initial_state=initial_flags[sequence : sequence + 1],
            kernel_options={"backend": backend, "schedule": "static", "autotune": False},
            replay_state=expected_replay,
        )

    output = paged_chunk_kda(
        q,
        k,
        v,
        gate,
        beta,
        state_cache,
        state_indices,
        cu_seqlens=cu_seqlens,
        has_initial_state=initial_flags,
        kernel_options={"backend": backend, "schedule": "static", "autotune": False},
        replay_state=replay_state,
    )

    assert torch.equal(output, expected_output)
    assert torch.equal(state_cache, expected_state)
    assert all(torch.equal(actual, expected) for actual, expected in zip(replay_state, expected_replay, strict=True))


@_replay_backends
@pytest.mark.parametrize("mode", ["decode", "prefill"])
@pytest.mark.parametrize(
    "options",
    [
        pytest.param({"schedule": "static", "autotune": False}, id="pinned"),
        pytest.param({"batch_invariant": True}, id="batch-invariant"),
    ],
)
def test_paged_chunk_kda_replay_compile_and_cuda_graph(mode: str, backend: str, options: dict[str, object]):
    """Compile and CUDA-graph replay the public decode and packed-prefill routes."""
    torch.manual_seed(49 if mode == "decode" else 52)
    q, k, v, gate, beta = _inputs(
        batch=2 if mode == "decode" else 1,
        tokens=1 if mode == "decode" else 64,
        heads=2,
        requires_grad=False,
    )
    state_indices = torch.tensor(
        [3, 1] if mode == "decode" else [2, 3],
        device="cuda",
        dtype=torch.int32,
    )
    cu_seqlens = None if mode == "decode" else torch.tensor([0, 32, 64], device="cuda", dtype=torch.int32)
    has_initial_state = None if mode == "decode" else torch.ones(2, device="cuda", dtype=torch.bool)
    initial_state = (
        torch.zeros(5, 2, 128, 128, device="cuda") if mode == "decode" else torch.randn(5, 2, 128, 128, device="cuda")
    )
    initial_replay = tuple(tensor.new_zeros((5, 64, *tensor.shape[2:])) for tensor in (q, k, v, gate, beta)) + (
        torch.zeros(5, device=q.device, dtype=torch.int32),
    )
    if mode == "prefill":
        initial_replay[1].copy_(F.normalize(torch.randn_like(initial_replay[1]), dim=-1))
        initial_replay[2].normal_()
        initial_replay[3].uniform_(-1.0, 0.0)
        initial_replay[4].uniform_(0.0, 1.0)
        initial_replay[-1][3] = 48

    def operation(state_cache, replay_state):
        return paged_chunk_kda(
            q,
            k,
            v,
            gate,
            beta,
            state_cache,
            state_indices,
            cu_seqlens=cu_seqlens,
            has_initial_state=has_initial_state,
            kernel_options={"backend": backend, **options},
            replay_state=replay_state,
        )

    compiled_operation = torch.compile(operation, fullgraph=True)
    compiled_operation(initial_state.clone(), tuple(tensor.clone() for tensor in initial_replay))
    torch.cuda.synchronize()

    graph_state = initial_state.clone()
    graph_replay = tuple(tensor.clone() for tensor in initial_replay)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_output = operation(graph_state, graph_replay)

    graph_state.copy_(initial_state)
    for destination, source in zip(graph_replay, initial_replay, strict=True):
        destination.copy_(source)
    if mode == "decode":
        state_indices.copy_(torch.tensor([4, 2], device="cuda", dtype=torch.int32))
        v.mul_(0.75)
    else:
        assert cu_seqlens is not None
        state_indices.copy_(torch.tensor([3, 2], device="cuda", dtype=torch.int32))
        cu_seqlens.copy_(torch.tensor([0, 16, 64], device="cuda", dtype=torch.int32))
        graph_replay[-1][2] = 32
        graph_replay[-1][3] = 16

    eager_state = graph_state.clone()
    compiled_state = graph_state.clone()
    eager_replay = tuple(tensor.clone() for tensor in graph_replay)
    compiled_replay = tuple(tensor.clone() for tensor in graph_replay)
    expected = operation(eager_state, eager_replay)
    actual = compiled_operation(compiled_state, compiled_replay)
    graph.replay()
    torch.cuda.synchronize()

    assert torch.equal(actual, expected)
    assert torch.equal(compiled_state, eager_state)
    assert all(torch.equal(actual, expected) for actual, expected in zip(compiled_replay, eager_replay, strict=True))
    assert torch.equal(graph_output, expected)
    assert torch.equal(graph_state, eager_state)
    assert all(torch.equal(actual, expected) for actual, expected in zip(graph_replay, eager_replay, strict=True))


@_replay_backends
@pytest.mark.parametrize(
    "mode,shapes",
    [
        # (batch, tokens per request, request count): one of each integer specialization
        # class (1, a multiple of 16, other) after the warm-up shape.
        pytest.param("decode", [(3, 1, 3), (1, 1, 1), (16, 1, 16), (5, 1, 5)], id="decode"),
        # Packed prefill: new total lengths, including a multiple of 16, and a different
        # request count within the same power-of-two search bucket.
        pytest.param("prefill", [(1, 37, 3), (1, 80, 3), (1, 17, 4), (1, 3, 3)], id="packed-prefill"),
        # Dense prefill: the batch stride of the input grows with the token count.
        pytest.param("prefill", [(2, 40, 2), (2, 72, 2), (2, 17, 2)], id="dense-prefill"),
    ],
)
def test_paged_chunk_kda_replay_shapes_reuse_compiled_kernels(
    mode: str, shapes: list[tuple[int, int, int]], triton_compiles, backend: str
):
    """New batch sizes and prefill lengths reuse the compiled replay-cache kernels."""
    from triton.runtime.jit import KernelInterface

    from attn_gym.linear._delta_rule.triton import paged_replay

    replay_kernels = {name for name, value in vars(paged_replay).items() if isinstance(value, KernelInterface)}
    num_slots = 1 + max(requests for _, _, requests in shapes)
    state_cache = torch.zeros(num_slots, 2, 128, 128, device="cuda")
    replay_state = ReplayState(
        torch.zeros(num_slots, 64, 2, 128, device="cuda", dtype=torch.bfloat16),
        torch.zeros(num_slots, 64, 2, 128, device="cuda", dtype=torch.bfloat16),
        torch.zeros(num_slots, 64, 2, 128, device="cuda", dtype=torch.bfloat16),
        torch.zeros(num_slots, 64, 2, 128, device="cuda"),
        torch.zeros(num_slots, 64, 2, device="cuda"),
        torch.zeros(num_slots, device="cuda", dtype=torch.int32),
    )
    for index, (batch, tokens, requests) in enumerate(shapes):
        torch.manual_seed(index)
        inputs = _inputs(batch=batch, tokens=tokens, heads=2, requires_grad=False)
        cu_seqlens = None
        if mode == "prefill" and batch == 1:
            cu_seqlens = torch.linspace(0, tokens, requests + 1, device="cuda").round().int()
        if index == 1:
            triton_compiles.clear()
        paged_chunk_kda(
            *inputs,
            state_cache,
            torch.arange(1, requests + 1, device="cuda", dtype=torch.int32),
            cu_seqlens=cu_seqlens,
            kernel_options={"backend": backend, "schedule": "static", "autotune": False},
            replay_state=replay_state,
        )
    assert replay_kernels
    assert {name: triton_compiles[name] for name in replay_kernels & triton_compiles.keys()} == {}


@_replay_backends
def test_paged_chunk_kda_replay_rejects_routes_aliasing_the_state_pool(backend: str):
    """Replay writes the pool while it still reads the routes, so routes stored inside the pool
    are rejected before anything is mutated."""
    q, k, v, gate, beta = _inputs(batch=2, tokens=1, heads=2, requires_grad=False)
    state_cache = torch.zeros(4, 2, 128, 128, device="cuda")
    state_indices = state_cache.view(torch.int32).view(-1)[-2:]
    state_indices.copy_(torch.tensor([3, 1], dtype=torch.int32))
    replay_state = ReplayState(
        *(tensor.new_zeros((4, 64, *tensor.shape[2:])) for tensor in (q, k, v, gate, beta)),
        torch.full((4,), 5, device="cuda", dtype=torch.int32),
    )
    before = [tensor.clone() for tensor in (state_cache, *replay_state)]
    with pytest.raises(ValueError, match="state_cache must not alias state_indices"):
        paged_chunk_kda(
            q,
            k,
            v,
            gate,
            beta,
            state_cache,
            state_indices,
            kernel_options={"backend": backend},
            replay_state=replay_state,
        )
    for tensor, original in zip((state_cache, *replay_state), before, strict=True):
        assert torch.equal(tensor, original)


def test_raw_replay_pack_rejects_offsets_for_dense_batch_before_mutation():
    """Explicit offsets index a batch-one pack: on a dense batch, offsets [0, 0, 2] would make
    the second request read past its row."""
    inputs = _inputs(batch=2, tokens=1, requires_grad=False)
    routes = torch.ones(2, device="cuda", dtype=torch.int32)
    buffers = (torch.zeros(2, 1, 128, 128, device="cuda"), *(t.new_zeros((2, 64, *t.shape[2:])) for t in inputs))
    buffers = (*buffers, routes.new_zeros(2))
    before = [t.clone() for t in buffers]
    offsets = torch.tensor([0, 0, 2], device="cuda", dtype=torch.int32)
    with pytest.raises(ValueError, match="batch size one"):
        chunk_replay_pack_op(*inputs, *buffers, routes, None, offsets)
    for actual, original in zip(buffers, before, strict=True):
        assert torch.equal(actual, original)


def test_raw_replay_pack_rejects_routes_in_pool_storage_before_mutation():
    """Routes inside the pool's bytes fail before counts advance, as the paged forward would
    reject them (``tensors_overlap``)."""
    inputs = _inputs(batch=1, tokens=1, requires_grad=False)
    pool = torch.zeros(2, 1, 128, 128, device="cuda")
    routes = pool.view(torch.int32).view(-1)[-1:]
    routes.fill_(1)
    count = routes.new_full((2,), 5)
    replay = [t.new_zeros((2, 64, *t.shape[2:])) for t in inputs]
    with pytest.raises(ValueError, match="must not alias"):
        chunk_replay_pack_op(
            *inputs, pool, *replay, count, routes, None, torch.tensor([0, 1], device="cuda", dtype=torch.int32)
        )
    assert count.tolist() == [5, 5]


def test_raw_replay_pack_rejects_mismatched_heads_before_mutation():
    """The pack copies replay-cache-wide rows from each input token, so a two-head replay cache
    with one-head inputs fails before counts advance rather than reading past the inputs."""
    inputs = _inputs(batch=1, tokens=1, heads=1, requires_grad=False)
    wide = _inputs(batch=1, tokens=1, heads=2, requires_grad=False)
    routes = torch.ones(1, device="cuda", dtype=torch.int32)
    replay = [t.new_zeros((2, 64, *t.shape[2:])) for t in wide]
    count = routes.new_full((2,), 5)
    with pytest.raises(ValueError, match="token rows must match"):
        chunk_replay_pack_op(
            *inputs, torch.zeros(2, 1, 128, 128, device="cuda"), *replay, count, routes, None,
            torch.tensor([0, 1], device="cuda", dtype=torch.int32),
        )  # fmt: skip
    assert count.tolist() == [5, 5]


def test_raw_replay_pack_rejects_strided_replay_rows_before_mutation():
    """The pack copies whole replay rows, so a raw caller's strided cache fails before counts advance."""
    inputs = _inputs(batch=1, tokens=1, requires_grad=False)
    routes = torch.ones(1, device="cuda", dtype=torch.int32)
    replay = [t.new_zeros((2, 64, *t.shape[2:])) for t in inputs]
    replay[0] = inputs[0].new_zeros((2, 64, inputs[0].shape[2], 2 * inputs[0].shape[3]))[..., ::2]
    count = routes.new_full((2,), 5)
    with pytest.raises(ValueError, match="dense per-token rows"):
        chunk_replay_pack_op(
            *inputs, torch.zeros(2, 1, 128, 128, device="cuda"), *replay, count, routes, None,
            torch.tensor([0, 1], device="cuda", dtype=torch.int32),
        )  # fmt: skip
    assert count.tolist() == [5, 5]


@pytest.mark.parametrize("extra", ["state_indices", "has_initial_state"])
def test_raw_replay_pack_rejects_extra_route_metadata_before_mutation(extra):
    inputs = _inputs(batch=1, tokens=1, requires_grad=False)
    pool = torch.zeros(2, 1, 128, 128, device="cuda")
    routes = torch.ones(2 if extra == "state_indices" else 1, device="cuda", dtype=torch.int32)
    mask = torch.ones(2 if extra == "has_initial_state" else 1, device="cuda", dtype=torch.bool)
    replay = tuple(t.new_zeros((2, 64, *t.shape[2:])) for t in inputs) + (routes.new_zeros(2),)
    buffers = (pool, *replay)
    before = [t.clone() for t in buffers]
    # An extra route or mask entry would make the plan kernel read past the request offsets.
    with pytest.raises(ValueError, match=extra):
        chunk_replay_pack_op(*inputs, *buffers, routes, mask, torch.arange(2, device="cuda", dtype=torch.int32))
    for actual, original in zip(buffers, before, strict=True):
        assert torch.equal(actual, original)


def test_paged_chunk_kda_replay_custom_op_registration():
    """Validate mutation schemas and fake metadata for replay cache operations."""
    q, k, v, gate, beta = _inputs(batch=2, tokens=1, heads=2, requires_grad=False)
    state_cache = torch.zeros(4, 2, 128, 128, device="cuda")
    replay_state = tuple(tensor.new_zeros((4, 64, *tensor.shape[2:])) for tensor in (q, k, v, gate, beta)) + (
        torch.zeros(4, device=q.device, dtype=torch.int32),
    )
    state_indices = torch.tensor([3, 1], device="cuda", dtype=torch.int32)
    # Full replay rows fill the pack capacity, so no output holds unwritten rows.
    replay_state[-1][state_indices] = 63
    pack_args = (
        q,
        k,
        v,
        gate,
        beta,
        state_cache,
        *replay_state,
        state_indices,
        None,
        None,  # one request per dense batch row; the plan kernel writes the offsets
    )
    torch.library.opcheck(chunk_replay_pack_op, pack_args)
    torch.library.opcheck(chunk_replay_pack_op, (*pack_args, torch.ones_like(state_indices)))
    packed_inputs = tuple(t.reshape(1, 2, *t.shape[2:]) for t in (q, k, v, gate, beta))
    offsets = torch.arange(3, device="cuda", dtype=torch.int32)
    torch.library.opcheck(chunk_replay_pack_op, (*packed_inputs, *pack_args[5:-1], offsets))
    packed = chunk_replay_pack_op(*pack_args)
    torch.library.opcheck(
        chunk_replay_unpack_op,
        (torch.randn_like(packed[2]), packed[6], packed[7], *packed[:5], *replay_state[:-1], v.new_empty(2, 2 * 128)),
    )
