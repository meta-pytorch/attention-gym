"""Numerical, registration, and compilation coverage for fused chunk GDN."""

from __future__ import annotations

from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from attn_gym._backends import tune as tune_module
from attn_gym._backends.cute import normalize_tma_rows
from attn_gym.linear import (
    active_token_mask,
    chunk_gdn,
    mask_inactive_token_gradients,
    paged_chunk_gdn,
    recurrent_gdn,
)
from attn_gym.linear._delta_rule.chunk_ops import _plain_gate_scan_op
from attn_gym.linear._delta_rule.chunk_schedule import prepare_ragged_chunk_metadata
from attn_gym.linear.gdn import ops as gdn_ops
from attn_gym.linear.gdn.ops import (
    chunk_bwd_op,
    chunk_bwd_with_state_grad_op,
    chunk_fwd_op,
    chunk_fwd_packed_op,
    chunk_fwd_packed_paged_op,
    chunk_fwd_packed_with_state_op,
    chunk_fwd_with_state_op,
)
from attn_gym.testing import make_gdn_test_inputs
from attn_gym.testing.kda import (
    assert_matches_low_precision_reference,
    assert_relative_rms_within,
    cumulative_sequence_offsets,
)

# Exercise the Triton kernels even where auto would select warpdrive.
pytestmark = [
    pytest.mark.skipif(
        not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 0),
        reason="fused chunk GDN requires CUDA capability 8.0 or newer",
    ),
    pytest.mark.usefixtures("fused_chunk_default"),
]


def make_inputs(
    *,
    batch: int = 1,
    tokens: int = 64,
    key_heads: int = 2,
    value_heads: int = 2,
    head_dim: int = 128,
    gate_kind: str = "mild",
    dtype: torch.dtype = torch.bfloat16,
    requires_grad: bool = False,
) -> tuple[torch.Tensor, ...]:
    """Adapt the shared GDN fixture to this file's dense-input shorthand."""
    gate_pattern = {
        "mild": "softplus",
        "spikes": "periodic_negative_twenty",
        "unbounded": "uniform_negative_twenty",
    }[gate_kind]
    *inputs, cu_seqlens = make_gdn_test_inputs(
        tokens,
        batch=batch,
        key_heads=key_heads,
        value_heads=value_heads,
        key_dim=head_dim,
        value_dim=head_dim,
        gate_pattern=gate_pattern,
        dtype=dtype,
        seed=23,
        value_scale=1.0,
        state_scale=1.0,
        sigmoid_beta=True,
        requires_grad=requires_grad,
    )
    assert cu_seqlens is None
    return tuple(inputs)


def misaligned_like(tensor: torch.Tensor) -> torch.Tensor:
    """Copy into contiguous storage beginning one element past an aligned allocation."""
    storage = torch.empty(tensor.numel() + 1, dtype=tensor.dtype, device=tensor.device)
    result = storage[1:].view(tensor.shape)
    result.copy_(tensor)
    assert result.is_contiguous() and result.data_ptr() % 16 != 0
    return result


def token_strided_like(tensor: torch.Tensor) -> torch.Tensor:
    """Copy into aligned storage with padding between otherwise compact token rows."""
    batch, tokens, heads, dim = tensor.shape
    storage = torch.empty(batch, tokens, heads * dim + 8, dtype=tensor.dtype, device=tensor.device)
    result = storage[..., : heads * dim].view(tensor.shape)
    result.copy_(tensor)
    assert result.stride() == (tokens * (heads * dim + 8), heads * dim + 8, dim, 1)
    return result


def token_innermost_like(tensor: torch.Tensor) -> torch.Tensor:
    """Copy into the token-innermost layout of ``F.conv1d(x_BCT).transpose(1, 2)``."""
    result = tensor.movedim(1, -1).contiguous().movedim(-1, 1)
    assert result.stride(1) == 1 and not result.is_contiguous()
    return result


def run_with_gradients(
    inputs: tuple[torch.Tensor, ...],
    impl: str,
    cu_seqlens: torch.Tensor | None = None,
    *,
    batch_invariant: bool = False,
) -> tuple[torch.Tensor, ...]:
    """Run output/state and all input gradients under one shared scalar loss."""
    output, state = chunk_gdn(
        *inputs[:5],
        inputs[5],
        cu_seqlens=cu_seqlens,
        output_final_state=True,
        impl=impl,
        kernel_options={"batch_invariant": batch_invariant},
    )
    assert state is not None
    gradients = torch.autograd.grad(output.float().square().mean() + state.float().square().mean(), inputs)
    return output, state, *gradients


def run_final_state_gradients(
    inputs: tuple[torch.Tensor, ...],
    impl: str,
) -> tuple[torch.Tensor, ...]:
    """Run a no-initial-state final-state loss and return its five input gradients."""
    _output, state = chunk_gdn(*inputs, output_final_state=True, impl=impl)
    assert state is not None
    gradients = torch.autograd.grad(state.float().square().mean(), inputs, allow_unused=True)
    return state, *(
        torch.zeros_like(value) if gradient is None else gradient
        for value, gradient in zip(inputs, gradients, strict=True)
    )


@pytest.mark.parametrize(
    (
        "batch",
        "tokens",
        "key_heads",
        "value_heads",
        "head_dim",
        "dtype",
        "gate_kind",
        "lengths",
    ),
    [
        (1, 64, 2, 2, 128, torch.bfloat16, "mild", None),
        (1, 65, 1, 4, 128, torch.bfloat16, "spikes", None),
        (2, 65, 1, 4, 128, torch.bfloat16, "mild", None),
        (1, 128, 2, 6, 128, torch.bfloat16, "spikes", None),
        (1, 64, 1, 16, 128, torch.bfloat16, "mild", None),
        (1, 192, 2, 4, 128, torch.bfloat16, "spikes", [65, 0, 127]),
        (1, 64, 1, 1, 128, torch.bfloat16, "unbounded", None),
        (1, 64, 1, 64, 128, torch.bfloat16, "mild", None),
        (1, 192, 1, 4, 128, torch.bfloat16, "spikes", [65, 0, 127]),
        (1, 192, 2, 6, 128, torch.bfloat16, "spikes", [65, 0, 127]),
        (1, 64, 1, 2, 64, torch.bfloat16, "mild", None),
        (1, 64, 1, 2, 64, torch.float16, "mild", None),
        (1, 16, 1, 2, 64, torch.bfloat16, "mild", [7, 9]),
        (1, 16, 1, 2, 64, torch.float16, "mild", [7, 9]),
        (1, 192, 1, 4, 64, torch.bfloat16, "spikes", [65, 0, 127]),
    ],
)
def test_fused_chunk_matches_low_precision_reference(
    batch: int,
    tokens: int,
    key_heads: int,
    value_heads: int,
    head_dim: int,
    dtype: torch.dtype,
    gate_kind: str,
    lengths: list[int] | None,
):
    """Bound forward values and gradients by the eager low-precision error."""
    inputs = make_inputs(
        batch=batch,
        tokens=tokens,
        key_heads=key_heads,
        value_heads=value_heads,
        head_dim=head_dim,
        gate_kind=gate_kind,
        dtype=dtype,
        requires_grad=True,
    )
    if lengths is not None:
        cu_seqlens = cumulative_sequence_offsets(lengths)
        generator = torch.Generator(device="cuda").manual_seed(29)
        inputs = (
            *inputs[:5],
            torch.randn(
                len(lengths),
                value_heads,
                head_dim,
                head_dim,
                device="cuda",
                generator=generator,
                requires_grad=True,
            ),
        )
    else:
        cu_seqlens = None

    fused_inputs = tuple(tensor.detach().clone().requires_grad_() for tensor in inputs)
    reference_inputs = tuple(tensor.detach().clone().requires_grad_() for tensor in inputs)
    golden_inputs = tuple(tensor.detach().double().requires_grad_() for tensor in inputs)
    actual = run_with_gradients(fused_inputs, "fused", cu_seqlens)
    expected = run_with_gradients(reference_inputs, "reference", cu_seqlens)
    golden = run_with_gradients(golden_inputs, "reference", cu_seqlens)

    for name, result, high_precision, reference in zip(
        ("output", "state", "dq", "dk", "dv", "dgate", "dbeta", "dstate"),
        actual,
        golden,
        expected,
        strict=True,
    ):
        if high_precision.abs().max().item() < 1e-12:
            assert torch.isfinite(result).all()
            # The gate VJP subtracts two independently reduced FP32 terms. Uniform -20 gates
            # underflow the true result to zero, leaving a sub-nanounit cancellation residue
            # that is still far below low-precision significance.
            zero_atol = 1e-9 if name == "dgate" else 1e-12
            assert (result.double() - high_precision).abs().max().item() <= zero_atol
        else:
            assert_matches_low_precision_reference(result, high_precision, reference, name, source_dtype=dtype)

    if lengths is not None:
        for sequence, length in enumerate(lengths):
            if length == 0:
                torch.testing.assert_close(actual[1][sequence], inputs[5][sequence], rtol=0, atol=0)


@pytest.mark.parametrize("with_state", [False, True])
def test_batch_invariant_grouped_head_gradients(with_state: bool):
    """Changing the row count can change ATen's reduction tree over shared Q/K heads."""
    q, k, v, gate, beta, state = make_inputs(batch=2, tokens=1, key_heads=1, value_heads=64, head_dim=64)
    for x in (q, k, v, gate, state):
        x.zero_()
    beta.fill_(1)
    # With zero keys, dQ sums the entry states and dK sums the values. The small
    # middle term survives only if the two unit contributions cancel first.
    state[:, :3, 0, 0] = torch.tensor([1.0, 2**-25, -1.0], device=q.device)
    v[:, 0, :, 0] = state[:, :, 0, 0]
    state[:, 0, 0, 1] = 2
    v[:, 0, 0, 1] = 3

    def run(batch: int):
        query, key = q[:batch].requires_grad_(), k[:batch].requires_grad_()
        output, final = chunk_gdn(
            query,
            key,
            v[:batch],
            gate[:batch],
            beta[:batch],
            state[:batch] if with_state else None,
            scale=1.0,
            output_final_state=True,
            kernel_options={"batch_invariant": True},
        )
        assert final is not None
        dq, dk = torch.autograd.grad(
            output[..., 0].sum() + final[..., 0, 0].sum() + final[..., 1, 1].sum(), (query, key)
        )
        assert dq[0, 0, 0, 1] == (2 if with_state else 0)
        assert dk[0, 0, 0, 1] == 3
        return dq, dk

    for alone, batched in zip(run(1), run(2), strict=True):
        assert torch.equal(alone.view(torch.uint8), batched[:1].view(torch.uint8))


def test_fp16_fused_chunk_matches_reference():
    """Validate FP16 forward and gradients."""
    inputs = make_inputs(tokens=64, dtype=torch.float16, requires_grad=True)
    fused_inputs = tuple(tensor.detach().clone().requires_grad_() for tensor in inputs)
    reference_inputs = tuple(tensor.detach().clone().requires_grad_() for tensor in inputs)
    golden_inputs = tuple(tensor.detach().double().requires_grad_() for tensor in inputs)
    actual = run_with_gradients(fused_inputs, "fused")
    expected = run_with_gradients(reference_inputs, "reference")
    golden = run_with_gradients(golden_inputs, "reference")
    for name, result, high_precision, reference in zip(
        ("output", "state", "dq", "dk", "dv", "dgate", "dbeta", "dstate"),
        actual,
        golden,
        expected,
        strict=True,
    ):
        if name == "dstate":
            # dstate crosses both the forward state restage and reverse-state recurrence;
            # account for both low-precision boundaries while retaining a normalized guard.
            high = high_precision.double()
            actual_error = (result.double() - high).abs().max().item()
            reference_error = (reference.double() - high).abs().max().item()
            rounding = torch.finfo(torch.float16).eps * high.abs().max().item()
            assert actual_error <= 4 * (reference_error + rounding)
            relative_rms = torch.linalg.vector_norm(result.double() - high) / torch.linalg.vector_norm(high).clamp_min(
                1e-30
            )
            assert relative_rms.item() <= 5e-2
        else:
            assert_matches_low_precision_reference(
                result,
                high_precision,
                reference,
                name,
                source_dtype=torch.float16,
            )


def test_packed_tail_ignores_nan_capacity_slack():
    """Never evaluate or consume storage beyond the terminal packed offset."""
    q, k, v, gate, beta, _state = make_inputs(tokens=192)
    state = torch.randn(2, v.shape[2], 128, 128, device="cuda")
    active_tokens = 127
    for tensor in (q, k, v, gate, beta):
        tensor[:, active_tokens:] = torch.nan
    cu_seqlens = torch.tensor([0, 65, active_tokens], device="cuda", dtype=torch.int32)
    actual_output, actual_state = chunk_gdn(
        q,
        k,
        v,
        gate,
        beta,
        state,
        cu_seqlens=cu_seqlens,
        output_final_state=True,
        impl="fused",
    )
    expected_output, expected_state = chunk_gdn(
        q,
        k,
        v,
        gate,
        beta,
        state,
        cu_seqlens=cu_seqlens,
        output_final_state=True,
        impl="reference",
    )
    assert actual_state is not None and expected_state is not None
    assert torch.isfinite(actual_output[:, :active_tokens]).all()
    torch.testing.assert_close(
        actual_output[:, :active_tokens],
        expected_output[:, :active_tokens],
        rtol=2e-2,
        atol=2e-3,
    )
    torch.testing.assert_close(actual_state, expected_state, rtol=2e-2, atol=2e-3)


@pytest.mark.parametrize("head_dim", [64, 128])
def test_chunk_state_continues_in_recurrent_decode(head_dim: int):
    """Carry the fused training/prefill state directly into Hopper decode."""
    q, k, v, gate, beta, initial_state = make_inputs(
        tokens=65,
        key_heads=1,
        value_heads=4,
        head_dim=head_dim,
    )
    with torch.no_grad():
        _prefill_output, prefill_state = chunk_gdn(
            q[:, :64],
            k[:, :64],
            v[:, :64],
            gate[:, :64],
            beta[:, :64],
            initial_state,
            output_final_state=True,
            impl="fused",
        )
        assert prefill_state is not None
        expected_output, expected_state = recurrent_gdn(
            q[:, 64:],
            k[:, 64:],
            v[:, 64:],
            gate[:, 64:],
            beta[:, 64:],
            prefill_state,
            output_final_state=True,
            impl="reference",
        )
        actual_output, actual_state = recurrent_gdn(
            q[:, 64:],
            k[:, 64:],
            v[:, 64:],
            gate[:, 64:],
            beta[:, 64:],
            prefill_state,
            output_final_state=True,
            kernel_options={"autotune": False},
            impl="fused",
        )

    torch.testing.assert_close(actual_output, expected_output, rtol=2e-2, atol=2e-3)
    torch.testing.assert_close(actual_state, expected_state, rtol=2e-2, atol=2e-3)


def test_paged_chunk_rejects_pre_ampere(monkeypatch):
    """Keep the minimum device capability guard at the public boundary."""
    import attn_gym.linear.gdn.ops as gdn_ops

    monkeypatch.setattr(
        gdn_ops,
        "get_device_properties",
        lambda device: SimpleNamespace(major=7),
    )
    q, k, v, gate, beta, _state = make_inputs(tokens=64, key_heads=1, value_heads=2)
    state_cache = torch.randn(3, 2, 128, 128, device="cuda")
    state_indices = torch.tensor([1], device="cuda", dtype=torch.int32)
    with torch.no_grad(), pytest.raises(ValueError, match="CUDA capability 8.0"):
        paged_chunk_gdn(q, k, v, gate, beta, state_cache, state_indices)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_paged_chunk_rejects_unsupported_qkv_dtype(dtype: torch.dtype):
    q, k, v, gate, beta, _state = make_inputs(tokens=64, key_heads=1, value_heads=2)
    state_cache = torch.randn(3, 2, 128, 128, device="cuda")
    state_indices = torch.tensor([1], device="cuda", dtype=torch.int32)

    with torch.no_grad(), pytest.raises(TypeError, match="matching float16 or bfloat16 QKV"):
        paged_chunk_gdn(
            q.to(dtype),
            k.to(dtype),
            v.to(dtype),
            gate,
            beta,
            state_cache,
            state_indices,
        )


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_paged_chunk_raw_operator_registration(state_dtype: torch.dtype):
    """Validate mutation, fake output layout, and dynamic AOT dispatch."""
    q, k, v, gate, beta, _state = make_inputs(tokens=128, key_heads=1, value_heads=2)
    v = token_strided_like(v)
    cu_seqlens = torch.tensor([0, 64, 128], device="cuda", dtype=torch.int32)
    metadata = prepare_ragged_chunk_metadata(cu_seqlens, q.shape[1], 64)
    cumulative = _plain_gate_scan_op(gate.unsqueeze(-1), cu_seqlens, metadata.chunk_offsets, False).squeeze(-1)
    state_cache = torch.randn(4, 2, 128, 128, device="cuda", dtype=state_dtype)
    state_indices = torch.tensor([3, 1], device="cuda", dtype=torch.int32)
    has_initial_state = torch.tensor([True, False], device="cuda")

    torch.library.opcheck(
        chunk_fwd_packed_paged_op,
        (
            q,
            k,
            v,
            cumulative,
            beta,
            state_cache,
            state_indices,
            has_initial_state,
            cu_seqlens,
            metadata.chunk_offsets,
            metadata.capacity,
            128**-0.5,
            True,
        ),
    )


def test_paged_chunk_grid_limit_rejects_before_advancing_state():
    """A rejected call must leave the cache as it was, so the caller can retry it."""
    q, k, v, gate, beta, _state = make_inputs(tokens=64, key_heads=1, value_heads=2)
    cu_seqlens = torch.tensor([0, 64], device="cuda", dtype=torch.int32)
    metadata = prepare_ragged_chunk_metadata(cu_seqlens, q.shape[1], 64)
    cumulative = _plain_gate_scan_op(gate.unsqueeze(-1), cu_seqlens, metadata.chunk_offsets, False).squeeze(-1)
    state_cache = torch.randn(2, 2, 128, 128, device="cuda")
    expected = state_cache.clone()
    state_indices = torch.tensor([1], device="cuda", dtype=torch.int32)

    with pytest.raises(ValueError, match="grid-y limit"):
        chunk_fwd_packed_paged_op(
            q,
            k,
            v,
            cumulative,
            beta,
            state_cache,
            state_indices,
            None,
            cu_seqlens,
            metadata.chunk_offsets,
            65536,
            128**-0.5,
            False,
        )
    assert torch.equal(state_cache, expected)


@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_paged_chunk_matches_gather_scatter(state_dtype: torch.dtype, head_dim: int):
    """Advance selected slots directly without copying state through the caller."""
    q, k, v, gate, beta, _state = make_inputs(
        tokens=192,
        key_heads=1,
        value_heads=4,
        head_dim=head_dim,
    )
    q, k, v = (token_strided_like(tensor) for tensor in (q, k, v))
    assert all(normalize_tma_rows(tensor).data_ptr() == tensor.data_ptr() for tensor in (q, k, v))
    cu_seqlens = torch.tensor([0, 65, 192], device="cuda", dtype=torch.int32)
    state_indices = torch.tensor([4, 2], device="cuda", dtype=torch.int32)
    has_initial_state = torch.tensor([True, False], device="cuda")
    state_elements = 4 * head_dim * head_dim
    storage = torch.randn(6, state_elements + 17, device="cuda", dtype=state_dtype)
    state_cache = storage[:, :state_elements].view(6, 4, head_dim, head_dim)
    expected_storage = storage.clone()
    expected_cache = expected_storage[:, :state_elements].view_as(state_cache)
    expected_initial_state = torch.stack((expected_cache[4], torch.zeros_like(expected_cache[2]))).float()

    expected_output, expected_state = chunk_gdn(
        q,
        k,
        v,
        gate,
        beta,
        expected_initial_state,
        cu_seqlens=cu_seqlens,
        output_final_state=True,
        impl="fused",
    )
    assert expected_state is not None
    expected_cache[state_indices.long()] = expected_state.to(state_dtype)

    with torch.no_grad():
        actual_output = paged_chunk_gdn(
            q,
            k,
            v,
            gate,
            beta,
            state_cache,
            state_indices,
            cu_seqlens=cu_seqlens,
            has_initial_state=has_initial_state,
        )

    torch.testing.assert_close(actual_output, expected_output, rtol=0, atol=0)
    torch.testing.assert_close(storage, expected_storage, rtol=0, atol=0)


def test_paged_chunk_dense_batch_matches_gather_scatter():
    q, k, v, gate, beta, _state = make_inputs(
        batch=2,
        tokens=65,
        key_heads=1,
        value_heads=2,
    )
    state_indices = torch.tensor([3, 1], device="cuda", dtype=torch.int32)
    state_cache = torch.randn(5, 2, 128, 128, device="cuda")
    expected_cache = state_cache.clone()

    expected_output, expected_state = chunk_gdn(
        q,
        k,
        v,
        gate,
        beta,
        expected_cache[state_indices.long()].clone(),
        output_final_state=True,
        impl="fused",
    )
    assert expected_state is not None
    expected_cache[state_indices.long()] = expected_state

    with torch.no_grad():
        actual_output = paged_chunk_gdn(
            q,
            k,
            v,
            gate,
            beta,
            state_cache,
            state_indices,
        )

    torch.testing.assert_close(actual_output, expected_output, rtol=0, atol=0)
    torch.testing.assert_close(state_cache, expected_cache, rtol=0, atol=0)


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_paged_chunk_state_continues_in_recurrent_decode(state_dtype: torch.dtype):
    """Use one paged pool directly across chunk prefill and recurrent decode."""
    q, k, v, gate, beta, _state = make_inputs(tokens=65, key_heads=1, value_heads=2)
    state_indices = torch.tensor([3], device="cuda", dtype=torch.int32)
    prefill_offsets = torch.tensor([0, 64], device="cuda", dtype=torch.int32)
    decode_offsets = torch.tensor([0, 1], device="cuda", dtype=torch.int32)
    initial_cache = torch.randn(5, 2, 128, 128, device="cuda", dtype=state_dtype)
    expected_cache = initial_cache.clone()
    actual_cache = initial_cache.clone()

    with torch.no_grad():
        _expected_prefill, expected_state = chunk_gdn(
            q[:, :64],
            k[:, :64],
            v[:, :64],
            gate[:, :64],
            beta[:, :64],
            expected_cache[state_indices.long()].float(),
            cu_seqlens=prefill_offsets,
            output_final_state=True,
            impl="fused",
        )
        assert expected_state is not None
        expected_cache[state_indices.long()] = expected_state.to(state_dtype)
        expected_decode, _ = recurrent_gdn(
            q[:, 64:],
            k[:, 64:],
            v[:, 64:],
            gate[:, 64:],
            beta[:, 64:],
            expected_cache,
            cu_seqlens=decode_offsets,
            state_indices=state_indices,
        )

        paged_chunk_gdn(
            q[:, :64],
            k[:, :64],
            v[:, :64],
            gate[:, :64],
            beta[:, :64],
            actual_cache,
            state_indices,
            cu_seqlens=prefill_offsets,
        )
        actual_decode, _ = recurrent_gdn(
            q[:, 64:],
            k[:, 64:],
            v[:, 64:],
            gate[:, 64:],
            beta[:, 64:],
            actual_cache,
            cu_seqlens=decode_offsets,
            state_indices=state_indices,
        )

    torch.testing.assert_close(actual_decode, expected_decode, rtol=0, atol=0)
    torch.testing.assert_close(actual_cache, expected_cache, rtol=0, atol=0)


def test_paged_chunk_handles_padding_and_empty_fresh_slots():
    """Null routes stay untouched while an empty newly assigned slot is cleared."""
    q, k, v, gate, beta, _state = make_inputs(tokens=64, key_heads=1, value_heads=2)
    cu_seqlens = torch.tensor([0, 0, 64], device="cuda", dtype=torch.int32)
    state_indices = torch.tensor([3, 0], device="cuda", dtype=torch.int32)
    has_initial_state = torch.tensor([False, True], device="cuda")
    state_cache = torch.randn(5, 2, 128, 128, device="cuda")
    original_cache = state_cache.clone()

    with torch.no_grad():
        output = paged_chunk_gdn(
            q,
            k,
            v,
            gate,
            beta,
            state_cache,
            state_indices,
            cu_seqlens=cu_seqlens,
            has_initial_state=has_initial_state,
        )

    torch.testing.assert_close(output, torch.zeros_like(output), rtol=0, atol=0)
    torch.testing.assert_close(state_cache[3], torch.zeros_like(state_cache[3]), rtol=0, atol=0)
    torch.testing.assert_close(state_cache[[0, 1, 2, 4]], original_cache[[0, 1, 2, 4]], rtol=0, atol=0)


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_paged_chunk_fullgraph_compile(state_dtype: torch.dtype):
    """Keep paged mutation opaque and correctly aliased under fullgraph compilation."""
    q, k, v, gate, beta, _state = make_inputs(tokens=65, key_heads=1, value_heads=2)
    cu_seqlens = torch.tensor([0, 31, 65], device="cuda", dtype=torch.int32)
    state_indices = torch.tensor([3, 1], device="cuda", dtype=torch.int32)
    has_initial_state = torch.tensor([True, False], device="cuda")
    initial_cache = torch.randn(5, 2, 128, 128, device="cuda", dtype=state_dtype)
    expected_cache = initial_cache.clone()
    actual_cache = initial_cache.clone()

    def run(state_cache):
        return paged_chunk_gdn(
            q,
            k,
            v,
            gate,
            beta,
            state_cache,
            state_indices,
            cu_seqlens=cu_seqlens,
            has_initial_state=has_initial_state,
        )

    with torch.no_grad():
        expected = run(expected_cache)
        actual = torch.compile(run, fullgraph=True)(actual_cache)

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(actual_cache, expected_cache, rtol=0, atol=0)


@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_paged_chunk_cuda_graph_replay(state_dtype: torch.dtype, head_dim: int):
    """Replay changed cache routing, values, and packed boundaries."""
    q, k, v, gate, beta, _state = make_inputs(
        tokens=192,
        key_heads=1,
        value_heads=2,
        head_dim=head_dim,
    )
    cu_seqlens = torch.tensor([0, 64, 192], device="cuda", dtype=torch.int32)
    state_indices = torch.tensor([5, 2], device="cuda", dtype=torch.int32)
    state_elements = 2 * head_dim * head_dim
    storage = torch.randn(7, state_elements + 17, device="cuda", dtype=state_dtype)
    state_cache = storage[:, :state_elements].view(7, 2, head_dim, head_dim)
    with torch.no_grad():
        paged_chunk_gdn(
            q,
            k,
            v,
            gate,
            beta,
            state_cache,
            state_indices,
            cu_seqlens=cu_seqlens,
        )
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.no_grad(), torch.cuda.graph(graph):
        output = paged_chunk_gdn(
            q,
            k,
            v,
            gate,
            beta,
            state_cache,
            state_indices,
            cu_seqlens=cu_seqlens,
        )

    with torch.no_grad():
        storage.add_(0.25)
        state_indices.copy_(torch.tensor([6, 1], device="cuda", dtype=torch.int32))
        cu_seqlens.copy_(torch.tensor([0, 128, 192], device="cuda", dtype=torch.int32))
        v.mul_(0.9)
        expected_storage = storage.clone()
        expected_cache = expected_storage[:, :state_elements].view_as(state_cache)
        expected = paged_chunk_gdn(
            q,
            k,
            v,
            gate,
            beta,
            expected_cache,
            state_indices,
            cu_seqlens=cu_seqlens,
        )

    graph.replay()
    torch.cuda.synchronize()

    torch.testing.assert_close(output, expected, rtol=0, atol=0)
    torch.testing.assert_close(storage, expected_storage, rtol=0, atol=0)


def test_packed_caller_masks_inactive_capacity_gradients():
    """Block unspecified inactive gradients at the caller-to-ragged boundary."""
    inputs = make_inputs(tokens=192, requires_grad=True)
    state = torch.randn(2, inputs[2].shape[2], 128, 128, device="cuda", requires_grad=True)
    leaves = (*inputs[:5], state)
    active_tokens = 127
    cu_seqlens = torch.tensor([0, 65, active_tokens], device="cuda", dtype=torch.int32)
    active_mask = active_token_mask(inputs[0], cu_seqlens)
    masked_inputs = tuple(mask_inactive_token_gradients(tensor, active_mask) for tensor in inputs[:5])
    output, final_state = chunk_gdn(
        *masked_inputs,
        state,
        cu_seqlens=cu_seqlens,
        output_final_state=True,
        impl="fused",
    )
    assert final_state is not None
    gradients = torch.autograd.grad(
        output[:, :active_tokens].float().square().mean() + final_state.float().square().mean(),
        leaves,
    )
    for gradient in gradients[:5]:
        torch.testing.assert_close(
            gradient[:, active_tokens:],
            torch.zeros_like(gradient[:, active_tokens:]),
            rtol=0,
            atol=0,
        )


@pytest.mark.usefixtures("nan_filled_empty", "no_benchmarking")
def test_packed_backward_ignores_nan_slack_on_graph_replay():
    """Only active rows affect gradients, and dgate is zero in the replay's inactive suffix."""
    inputs = make_inputs(tokens=192, key_heads=1, value_heads=4, requires_grad=True)
    generator = torch.Generator(device="cuda").manual_seed(29)
    state = torch.randn(3, 4, 128, 128, device="cuda", generator=generator, requires_grad=True)
    d_output = torch.randn(inputs[2].shape, dtype=inputs[2].dtype, device="cuda", generator=generator)
    d_state = torch.randn(state.shape, device="cuda", generator=generator)
    boundaries = ([0, 65, 65, 151], [0, 0, 63, 119])
    offsets = torch.tensor(boundaries, device="cuda", dtype=torch.int32)
    cu_seqlens = offsets[0].clone()
    leaves = (*inputs[:5], state)

    def backward(leaves, d_output):
        output, final_state = chunk_gdn(
            *leaves,
            cu_seqlens=cu_seqlens,
            output_final_state=True,
            impl="fused",
            kernel_options={"autotune": False},
        )
        assert final_state is not None
        return torch.autograd.grad((output, final_state), leaves, (d_output, d_state))

    with torch.autograd.set_multithreading_enabled(False):
        backward(leaves, d_output)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = backward(leaves, d_output)

    for bounds, next_offsets in zip(boundaries, offsets, strict=True):
        active = bounds[-1]
        cu_seqlens.copy_(next_offsets)
        with torch.no_grad():
            for tensor in (*leaves[:5], d_output):
                tensor[:, active:].fill_(torch.nan)
        graph.replay()
        compact = tuple(t[:, :active].detach().contiguous().requires_grad_() for t in leaves[:5])
        expected = backward((*compact, state), d_output[:, :active].contiguous())
        for actual, reference in zip(captured[:5], expected[:5], strict=True):
            assert torch.isfinite(actual[:, :active]).all()
            torch.testing.assert_close(actual[:, :active], reference, rtol=0, atol=0)
        torch.testing.assert_close(captured[5], expected[5], rtol=0, atol=0)
        assert not captured[3][:, active:].any()


@pytest.mark.parametrize("packed", [False, True], ids=["dense", "packed"])
@pytest.mark.usefixtures("no_benchmarking")
def test_backward_reuses_forward_w_u_specialization(packed, triton_compiles):
    """Ordinary backward does not need the staged gated-query kernel specialization."""
    q, k, v, gate, beta, _state = make_inputs(tokens=128, key_heads=1, value_heads=2, head_dim=64, requires_grad=True)
    cu_seqlens = cumulative_sequence_offsets((65, 63)) if packed else None
    output, _ = chunk_gdn(
        q,
        k,
        v,
        gate,
        beta,
        cu_seqlens=cu_seqlens,
        impl="fused",
        kernel_options={"autotune": False},
    )
    kernel = "scalar_recompute_w_u_kg_kernel"
    assert triton_compiles[kernel] == 1
    torch.autograd.grad(output, (q, k, v, gate, beta), torch.ones_like(output))
    assert triton_compiles[kernel] == 1


@pytest.mark.parametrize("tokens", [64, 65])
def test_aligned_outer_strided_qkv_matches_compact(tokens: int):
    """Preserve aligned token-strided QKV without changing forward or backward results."""
    inputs = make_inputs(tokens=tokens, key_heads=1, value_heads=4, requires_grad=True)
    expected_inputs = tuple(tensor.detach().clone().requires_grad_() for tensor in inputs)
    strided_inputs = (
        *(token_strided_like(tensor).requires_grad_() for tensor in inputs[:3]),
        *(tensor.detach().clone().requires_grad_() for tensor in inputs[3:]),
    )
    assert all(normalize_tma_rows(tensor).data_ptr() == tensor.data_ptr() for tensor in strided_inputs[:3])

    expected = run_with_gradients(expected_inputs, "fused")
    actual = run_with_gradients(strided_inputs, "fused")
    for result, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(result, reference, rtol=2e-2, atol=2e-3)


def test_misaligned_contiguous_inputs_and_cotangent():
    """Normalize valid storage-offset views at the opaque kernel boundary."""
    q, k, v, gate, beta, state = make_inputs(tokens=64)
    misaligned_inputs = (
        misaligned_like(q).requires_grad_(),
        k.requires_grad_(),
        v.requires_grad_(),
        gate.requires_grad_(),
        misaligned_like(beta).requires_grad_(),
        misaligned_like(state).requires_grad_(),
    )
    output, final_state = chunk_gdn(
        *misaligned_inputs[:5],
        misaligned_inputs[5],
        output_final_state=True,
        impl="fused",
    )
    assert final_state is not None
    gradients = torch.autograd.grad(
        output.float().square().mean() + final_state.float().square().mean(),
        misaligned_inputs,
    )
    assert torch.isfinite(output).all()
    assert all(torch.isfinite(gradient).all() for gradient in gradients)

    args, _output, state_output, inverse = raw_args()
    misaligned_d_output = misaligned_like(torch.randn_like(args[2]))
    backward_args = (
        *args[:5],
        inverse,
        misaligned_d_output,
        torch.randn_like(state_output),
        args[5],
        None,
        None,
        *args[6:],
    )
    outputs = chunk_bwd_with_state_grad_op(*backward_args)
    assert all(torch.isfinite(result).all() for result in outputs)


@pytest.mark.parametrize("has_initial_state", [False, True])
@pytest.mark.parametrize("state_loss", [False, True], ids=["output-only", "state-only"])
def test_eager_backward_uses_registered_operator(has_initial_state: bool, state_loss: bool):
    """Use the registered backward for both state arities, including either missing cotangent."""
    inputs = make_inputs(tokens=65, key_heads=1, value_heads=4)
    if not has_initial_state:
        inputs = inputs[:5]
    backward_op = chunk_bwd_with_state_grad_op if has_initial_state else chunk_bwd_op
    backward_name = "chunk_bwd_with_state_grad_op" if has_initial_state else "chunk_bwd_op"
    results = []
    with patch.object(gdn_ops, backward_name, wraps=backward_op) as backward:
        for impl, dtype in (("fused", None), ("reference", None), ("reference", torch.float64)):
            leaves = tuple(tensor.to(dtype=dtype).detach().clone().requires_grad_() for tensor in inputs)
            output, final_state = chunk_gdn(
                *leaves[:5],
                leaves[5] if has_initial_state else None,
                output_final_state=state_loss,
                impl=impl,
            )
            loss_output = final_state if state_loss else output
            assert loss_output is not None
            gradients = torch.autograd.grad(loss_output.square().mean(), leaves, allow_unused=True)
            results.append(
                tuple(
                    torch.zeros_like(tensor) if gradient is None else gradient
                    for tensor, gradient in zip(leaves, gradients, strict=True)
                )
            )
        backward.assert_called_once()

    names = ("dq", "dk", "dv", "dgate", "dbeta", "dstate")[: len(inputs)]
    for name, actual, reference, golden in zip(names, *results, strict=True):
        if golden.abs().max().item() < 1e-12:
            torch.testing.assert_close(actual.double(), golden, rtol=0, atol=1e-12)
        else:
            assert_matches_low_precision_reference(actual, golden, reference, name)


@pytest.mark.parametrize("packed", [False, True])
def test_offset_width_specializations_match(monkeypatch, packed: bool):
    """Dense and packed forward/backward produce the same bits at either address width."""
    *inputs, cu_seqlens = make_gdn_test_inputs(
        [61, 69] if packed else 128,
        key_heads=1,
        value_heads=2,
        key_dim=128,
        value_dim=128,
        seed=29,
        state_scale=1.0,
        sigmoid_beta=True,
    )
    v = inputs[2]
    cotangent = torch.randn_like(v)

    def run() -> tuple[torch.Tensor, ...]:
        leaves = tuple(tensor.detach().clone().requires_grad_() for tensor in inputs)
        output, final_state = chunk_gdn(
            *leaves,
            cu_seqlens=cu_seqlens,
            output_final_state=True,
            kernel_options={"autotune": False},
        )
        loss = (output * cotangent).sum() + final_state.square().sum()
        return output, final_state, *torch.autograd.grad(loss, leaves)

    width_flag = "attn_gym._backends.triton.utils.force_int64_offsets"
    monkeypatch.setattr(width_flag, False)
    narrow = run()
    monkeypatch.setattr(width_flag, True)
    wide = run()
    for expected, actual in zip(narrow, wide, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize(("batch", "tokens"), [(1, 65), (2, 129)])
def test_fp16_no_initial_state_final_state_gradients(batch: int, tokens: int):
    """Preserve small FP32 state cotangents across a partial FP16 chunk."""
    inputs = make_inputs(
        batch=batch,
        tokens=tokens,
        key_heads=1,
        value_heads=1,
        dtype=torch.float16,
        requires_grad=True,
    )[:5]

    fused_inputs = tuple(tensor.detach().clone().requires_grad_() for tensor in inputs)
    reference_inputs = tuple(tensor.detach().clone().requires_grad_() for tensor in inputs)
    golden_inputs = tuple(tensor.detach().double().requires_grad_() for tensor in inputs)
    actual = run_final_state_gradients(fused_inputs, "fused")
    expected = run_final_state_gradients(reference_inputs, "reference")
    golden = run_final_state_gradients(golden_inputs, "reference")
    for name, result, high_precision, reference in zip(
        ("state", "dq", "dk", "dv", "dgate", "dbeta"),
        actual,
        golden,
        expected,
        strict=True,
    ):
        if high_precision.abs().max().item() < 1e-12:
            torch.testing.assert_close(result.double(), high_precision, rtol=0, atol=1e-12)
        else:
            assert_matches_low_precision_reference(
                result,
                high_precision,
                reference,
                name,
                source_dtype=torch.float16,
            )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_state_gate_term_contracts_in_fp32(dtype: torch.dtype):
    """The <state, state cotangent> gate term must not round to source-dtype precision.

    Zero Q/K/V leave the gate gradient with only the per-chunk state term. Positive operands
    avoid cancellation, so tape rounding averages out and any remaining error comes from
    contracting the tapes in low precision.
    """
    tokens = 64
    generator = torch.Generator(device="cuda").manual_seed(2)
    shape = (1, tokens, 1, 128)
    q, k, v = (torch.zeros(shape, device="cuda", dtype=dtype) for _ in range(3))
    gate = -torch.rand((1, tokens, 1), device="cuda", generator=generator) * 0.02
    beta = torch.full((1, tokens, 1), 0.5, device="cuda")
    initial_state = torch.rand((1, 1, 128, 128), device="cuda", generator=generator) * 0.1
    d_state = torch.rand((1, 1, 128, 128), device="cuda", generator=generator) * 0.01

    def d_gate(impl: str, qkv_dtype: torch.dtype, state_dtype: torch.dtype) -> torch.Tensor:
        gate_leaf = gate.to(state_dtype).requires_grad_(True)
        args = (q.to(qkv_dtype), k.to(qkv_dtype), v.to(qkv_dtype), gate_leaf, beta.to(state_dtype))
        state = initial_state.to(state_dtype)
        if impl == "fused":
            _, final_state = chunk_gdn(*args, state, impl=impl, output_final_state=True)
        else:
            _, final_state = recurrent_gdn(*args, state, impl=impl, output_final_state=True)
        return torch.autograd.grad((final_state,), (gate_leaf,), (d_state.to(state_dtype),))[0]

    actual = d_gate("fused", dtype, torch.float32)
    expected = d_gate("reference", torch.float64, torch.float64)
    low_precision = d_gate("reference", torch.float32, torch.float32)
    # Measured for this seed: below 0.01 eps with FP32 accumulation versus 0.21 (BF16) and
    # 0.22 (FP16) eps when the kernel accumulated in the source dtype.
    assert_matches_low_precision_reference(actual, expected, low_precision, "dgate", source_dtype=dtype)
    assert_relative_rms_within(actual, expected, "dgate", max_eps=0.05, source_dtype=dtype)


@pytest.mark.parametrize("op", [chunk_bwd_op, chunk_bwd_with_state_grad_op])
def test_raw_backward_rejects_short_chunk_offsets_before_launch(op):
    q = torch.empty(1, 64, 1, 64, device="cuda", dtype=torch.bfloat16)
    gate = q.new_empty(q.shape[:3], dtype=torch.float32)
    state = gate.new_empty(2, 1, 64, 64)
    cu_seqlens = cumulative_sequence_offsets([32, 32])
    chunk_offsets = torch.tensor([0, 1, 2], device="cuda", dtype=torch.int32)[:-1]
    with (
        patch("triton.runtime.jit.JITFunction.run", side_effect=AssertionError("Triton launch")),
        pytest.raises(ValueError, match="matching .*shapes"),
    ):
        op(q, q, q, gate, gate, q, q, None, state, cu_seqlens, chunk_offsets, 64**-0.5, False)


def test_raw_ops_reject_pre_ampere_devices(monkeypatch):
    """Keep capability validation inside the real registered CUDA launcher."""
    import attn_gym.linear.gdn.impl.chunk as chunk_impl

    args, _output, _state, _inverse = raw_args()
    monkeypatch.setattr(
        chunk_impl,
        "get_device_properties",
        lambda device: SimpleNamespace(major=7),
    )
    with pytest.raises(ValueError, match="capability 8.0"):
        chunk_fwd_with_state_op(*args)


@pytest.mark.parametrize("argument", [3, 4, 5], ids=["gate", "beta", "initial_state"])
def test_raw_ops_reject_non_fp32_gate_beta_and_state(argument: int):
    """The fakes advertise FP32 state and gate/beta gradients, so the kernels must not see BF16."""
    q, k, v, gate, beta, state = make_inputs()
    cumulative = _plain_gate_scan_op(gate.unsqueeze(-1), None, None, False).squeeze(-1)
    args = [q, k, v, cumulative, beta, state, q.shape[-1] ** -0.5, True]
    args[argument] = args[argument].bfloat16()
    with pytest.raises(TypeError, match="requires float32"):
        chunk_fwd_with_state_op(*args)


def raw_args(head_dim: int = 128, token_innermost: bool = False):
    """Construct detached grouped-head raw-op arguments and their forward tapes."""
    q, k, v, gate, beta, state = make_inputs(key_heads=1, value_heads=4, head_dim=head_dim)
    if token_innermost:
        q, k, v, beta = (token_innermost_like(tensor) for tensor in (q, k, v, beta))
    cumulative = _plain_gate_scan_op(gate.unsqueeze(-1), None, None, False).squeeze(-1)
    args = (q, k, v, cumulative, beta, state, head_dim**-0.5, True)
    with torch.no_grad():
        output, final_state, inverse = chunk_fwd_with_state_op(*args)
    return args, output, final_state, inverse


@pytest.mark.parametrize(
    ("head_dim", "token_innermost"),
    [(64, False), (128, False), (128, True)],
    ids=["64-compact", "128-compact", "128-token-innermost"],
)
def test_dense_raw_operator_registration(head_dim: int, token_innermost: bool):
    """Validate dense forward/backward schemas, fakes, and AOT dispatch."""
    args, output, final_state, inverse = raw_args(head_dim=head_dim, token_innermost=token_innermost)
    torch.library.opcheck(chunk_fwd_op, args)
    torch.library.opcheck(chunk_fwd_with_state_op, args)
    backward_args = (
        *args[:5],
        inverse,
        torch.randn_like(output),
        torch.randn_like(final_state),
        args[5],
        None,
        None,
        *args[6:],
    )
    utilities = ("test_schema", "test_faketensor", "test_aot_dispatch_dynamic")
    torch.library.opcheck(chunk_bwd_op, backward_args, test_utils=utilities)
    torch.library.opcheck(chunk_bwd_with_state_grad_op, backward_args, test_utils=utilities)


@pytest.mark.parametrize(
    ("head_dim", "token_innermost"),
    [(64, False), (128, False), (128, True)],
    ids=["64-compact", "128-compact", "128-token-innermost"],
)
def test_packed_raw_operator_registration(head_dim: int, token_innermost: bool):
    """Validate fixed-capacity packed forward/backward registrations with grouped heads."""
    q, k, v, gate, beta, _state = make_inputs(tokens=128, key_heads=1, value_heads=4, head_dim=head_dim)
    if token_innermost:
        q, k, v, beta = (token_innermost_like(tensor) for tensor in (q, k, v, beta))
    state = torch.randn(2, v.shape[2], head_dim, head_dim, device="cuda")
    cu_seqlens = torch.tensor([0, 65, 128], device="cuda", dtype=torch.int32)
    metadata = prepare_ragged_chunk_metadata(cu_seqlens, q.shape[1], 64)
    cumulative = _plain_gate_scan_op(gate.unsqueeze(-1), cu_seqlens, metadata.chunk_offsets, False).squeeze(-1)
    args = (
        q,
        k,
        v,
        cumulative,
        beta,
        state,
        cu_seqlens,
        metadata.chunk_offsets,
        metadata.capacity,
        head_dim**-0.5,
        True,
    )
    torch.library.opcheck(chunk_fwd_packed_op, args)
    torch.library.opcheck(chunk_fwd_packed_with_state_op, args)
    with torch.no_grad():
        output, final_state, inverse = chunk_fwd_packed_with_state_op(*args)
    backward_args = (
        *args[:5],
        inverse,
        torch.randn_like(output),
        torch.randn_like(final_state),
        state,
        cu_seqlens,
        metadata.chunk_offsets,
        head_dim**-0.5,
        True,
    )
    utilities = ("test_schema", "test_faketensor", "test_aot_dispatch_dynamic")
    torch.library.opcheck(chunk_bwd_op, backward_args, test_utils=utilities)
    torch.library.opcheck(
        chunk_bwd_with_state_grad_op,
        backward_args,
        test_utils=utilities,
    )


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize(
    ("head_dim", "dtype"),
    [(128, torch.bfloat16), (64, torch.float16)],
)
def test_public_fullgraph_forward_backward(packed: bool, head_dim: int, dtype: torch.dtype):
    """Compile the forward and backward with strict capture.

    Capture runs through the same fakes for every dtype, so FP16 runs on one row only; the
    numerical tests cover the FP16 kernels.
    """
    tokens = 128 if packed else 64
    inputs = make_inputs(
        tokens=tokens,
        key_heads=1,
        value_heads=4,
        head_dim=head_dim,
        dtype=dtype,
        requires_grad=True,
    )
    cu_seqlens = torch.tensor([0, 65, 128], device="cuda", dtype=torch.int32) if packed else None
    if packed:
        inputs = (
            *inputs[:5],
            torch.randn(2, 4, head_dim, head_dim, device="cuda", requires_grad=True),
        )
    expected_inputs = tuple(tensor.detach().clone().requires_grad_() for tensor in inputs)
    expected = run_with_gradients(expected_inputs, "fused", cu_seqlens)
    compiled = torch.compile(
        partial(
            chunk_gdn,
            impl="fused",
            output_final_state=True,
        ),
        fullgraph=True,
    )
    output, state = compiled(*inputs[:5], inputs[5], cu_seqlens=cu_seqlens)
    assert state is not None
    gradients = torch.autograd.grad(output.float().square().mean() + state.float().square().mean(), inputs)
    actual = output, state, *gradients
    for result, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(result, reference, rtol=0, atol=0)


@pytest.mark.parametrize("head_dim", [64, 128])
def test_public_dynamic_tokens_forward_backward(head_dim: int):
    """Reuse one dynamic callable across the packed-tail and complete-chunk routes."""
    compiled = torch.compile(
        partial(
            chunk_gdn,
            impl="fused",
            output_final_state=True,
        ),
        fullgraph=True,
        dynamic=True,
    )
    for tokens in (63, 64, 65):
        inputs = make_inputs(
            tokens=tokens,
            key_heads=1,
            value_heads=4,
            head_dim=head_dim,
            requires_grad=True,
        )
        reference_inputs = tuple(tensor.detach().clone().requires_grad_() for tensor in inputs)
        expected = run_with_gradients(reference_inputs, "reference")
        output, state = compiled(*inputs[:5], inputs[5])
        assert state is not None
        gradients = torch.autograd.grad(output.float().square().mean() + state.float().square().mean(), inputs)
        for result, reference in zip((output, state, *gradients), expected, strict=True):
            torch.testing.assert_close(result, reference, rtol=2e-2, atol=2e-3)


@pytest.mark.parametrize("head_dim", [128, 64])
def test_backward_cuda_graph_replay(head_dim: int):
    """Capture and replay the training backward."""
    inputs = make_inputs(
        tokens=64,
        key_heads=1,
        value_heads=4,
        head_dim=head_dim,
        requires_grad=True,
    )
    output, state = chunk_gdn(
        *inputs[:5],
        inputs[5],
        output_final_state=True,
        impl="fused",
    )
    assert state is not None
    d_output = torch.randn_like(output)
    d_state = torch.randn_like(state)

    def backward():
        return torch.autograd.grad(
            (output, state),
            inputs,
            grad_outputs=(d_output, d_state),
            retain_graph=True,
        )

    backward()
    torch.cuda.synchronize()
    torch.autograd.graph.set_override_stale_capture_stream(True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = backward()
    graph.replay()
    torch.cuda.synchronize()
    actual = tuple(gradient.clone() for gradient in captured)
    expected = backward()
    torch.cuda.synchronize()
    for result, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(result, reference, rtol=0, atol=0)


@pytest.mark.parametrize("batch_invariant", [False, True])
def test_backward_reuses_kernels_across_packed_shapes(triton_compiles, batch_invariant):
    """New token and sequence counts launch the Triton backward compiled for an earlier shape."""
    kernels = (
        "chunk_gdn_bwd_dqkwg_kernel",
        "chunk_gdn_bwd_wy_kernel",
        "chunk_gdn_bwd_gate_cumsum_kernel",
    )
    if batch_invariant:
        kernels += ("group_sum_kernel",)
    # The first shape may compile every candidate config while tuning; nothing compiles after.
    first_shape: dict[str, int] = {}
    # Sequence and token counts cover Triton's integer classes: one, a multiple of 16, other.
    for lengths in ((70, 58), (64,), (1,), (37, 43, 65), (9,) * 16, (16,) * 16):
        *inputs, cu_seqlens = make_gdn_test_inputs(lengths, key_heads=1, value_heads=2, key_dim=64, requires_grad=True)
        run_with_gradients(tuple(inputs), "fused", cu_seqlens, batch_invariant=batch_invariant)
        torch.cuda.synchronize()
        first_shape = first_shape or {name: triton_compiles[name] for name in kernels}
    assert all(first_shape.values()), first_shape
    assert {name: triton_compiles[name] for name in kernels} == first_shape


def test_backward_reuses_tuning_across_packed_shapes(monkeypatch, isolated_winners):
    """New token counts and a sequence count in the same bucket reuse an earlier tuning."""
    tune = tune_module.tune
    tunes_per_shape: list[int] = []

    def count_tune(*args, **kwargs):
        tunes_per_shape[-1] += 1
        return tune(*args, **kwargs)

    monkeypatch.setattr(tune_module, "tune", count_tune)
    # New token counts, aligned and unaligned to 16, then four sequences instead of three.
    for lengths in ((37, 43, 65), (64, 64, 64), (100, 20, 57), (30, 40, 50, 60)):
        *inputs, cu_seqlens = make_gdn_test_inputs(lengths, key_heads=1, value_heads=2, key_dim=64, requires_grad=True)
        tunes_per_shape.append(0)
        run_with_gradients(tuple(inputs), "fused", cu_seqlens)
    torch.cuda.synchronize()
    # The backward alone tunes four kernels.
    assert tunes_per_shape[0] >= 4
    assert tunes_per_shape[1:] == [0, 0, 0]


def test_packed_cuda_graph_replays_boundaries():
    """Reread packed boundaries and chunk offsets on CUDA Graph replay."""
    q, k, v, gate, beta, _state = make_inputs(tokens=128)
    state = torch.randn(2, v.shape[2], 128, 128, device="cuda")
    cu_seqlens = torch.tensor([0, 64, 128], device="cuda", dtype=torch.int32)

    def run():
        return chunk_gdn(
            q,
            k,
            v,
            gate,
            beta,
            state,
            cu_seqlens=cu_seqlens,
            output_final_state=True,
            impl="fused",
        )

    for _ in range(2):
        run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run()

    cu_seqlens.copy_(torch.tensor([0, 65, 128], device="cuda", dtype=torch.int32))
    graph.replay()
    torch.cuda.synchronize()
    actual = captured[0].clone(), captured[1].clone()
    expected = run()
    torch.cuda.synchronize()
    torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)
    torch.testing.assert_close(actual[1], expected[1], rtol=0, atol=0)


def test_packed_no_state_forward_ignores_empty_padding_intervals():
    """Zero-length cu_seqlens padding must not change output or allocate per-interval states.

    Serving stacks pad cu_seqlens to a fixed capacity. A no-state call used to materialize an FP32
    [N, H, V, K] zero state and final state for every interval (64 KiB per head per interval).
    """
    q, k, v, gate, beta, _state = make_inputs(tokens=512, key_heads=2, value_heads=4)
    lengths = [300, 212]
    padding = 1024
    compact = cumulative_sequence_offsets(lengths)
    padded = torch.cat([compact, compact[-1:].expand(padding)]).contiguous()

    with torch.no_grad():
        expected, _ = chunk_gdn(q, k, v, gate, beta, cu_seqlens=compact)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
        actual, _ = chunk_gdn(q, k, v, gate, beta, cu_seqlens=padded)
        torch.cuda.synchronize()
        peak_growth = torch.cuda.max_memory_allocated() - baseline

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    per_interval_state = 4 * v.shape[2] * v.shape[3] * q.shape[3]
    assert peak_growth < padding * per_interval_state
