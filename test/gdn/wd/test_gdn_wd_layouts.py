"""Layout, alignment, and address-width coverage for private GDN warpdrive launchers."""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("cutlass.cute", reason="the warpdrive backend requires CuTeDSL")

from attn_gym._backends.arch import cuda_runs_sm100_kernels
from attn_gym._backends.cute.utils import requires_int64_abi
from attn_gym.linear._delta_rule.warpdrive.launchers.gdn_backward import (
    chunk_gdn_bwd_warpdrive_packed,
)
from attn_gym.linear._delta_rule.warpdrive.launchers.gdn_forward import run_forward
from attn_gym.linear.gdn.impl.warpdrive_ops import chunk_gdn_warpdrive_packed_fwd_op
from attn_gym.testing import make_gdn_test_inputs

pytestmark = pytest.mark.skipif(
    not cuda_runs_sm100_kernels(),
    reason="the warpdrive GDN path requires an SM100-family GPU",
)


def pad_last_mode(tensor: torch.Tensor, padding: int = 8) -> torch.Tensor:
    """Copy a tensor into aligned rows with padding after the contiguous mode."""
    storage = torch.empty(*tensor.shape[:-1], tensor.shape[-1] + padding, dtype=tensor.dtype, device=tensor.device)
    return storage[..., : tensor.shape[-1]].copy_(tensor)


def pad_scalar_rows(tensor: torch.Tensor, padding: int = 2) -> torch.Tensor:
    """Copy `[B,T,H]` scalars into padded token rows while keeping H contiguous."""
    storage = torch.empty(
        tensor.shape[0],
        tensor.shape[1],
        tensor.shape[2] + padding,
        dtype=tensor.dtype,
        device=tensor.device,
    )
    return storage[..., : tensor.shape[2]].copy_(tensor)


def pad_state_sequences(tensor: torch.Tensor, padding: int = 16) -> torch.Tensor:
    """Copy `[N,H,V,K]` state into padded sequence slots with dense inner slabs."""
    sequences, heads, value_dim, key_dim = tensor.shape
    sequence_stride = heads * value_dim * key_dim + padding
    storage = torch.empty(sequences * sequence_stride, dtype=tensor.dtype, device=tensor.device)
    return torch.as_strided(
        storage,
        tensor.shape,
        (sequence_stride, value_dim * key_dim, key_dim, 1),
    ).copy_(tensor)


def pad_state_rows(tensor: torch.Tensor, padding: int = 4) -> torch.Tensor:
    """Copy `[N,H,V,K]` state into rows padded by `padding` elements (16 bytes for fp32)."""
    return pad_last_mode(tensor, padding)


@pytest.mark.parametrize("pad_state", [pad_state_sequences, pad_state_rows])
def test_gdn_wd_outer_strides_match_compact_forward_and_backward(pad_state) -> None:
    """Dynamic outer strides must preserve all forward and backward values. State rows padded
    to a 16-byte (not 32-byte) multiple are legal: the host checks 16-byte alignment."""
    inputs = make_gdn_test_inputs((65, 63), key_heads=2, value_heads=2, dtype=torch.bfloat16, seed=211)
    q, k, value, gate, beta, state, cu_seqlens = inputs
    torch.manual_seed(223)
    d_output = torch.randn_like(value)
    d_final_state = torch.randn_like(state)
    expected_forward = run_forward(q, k, value, gate, beta, cu_seqlens, state, scale=None, output_final_state=True)
    expected_backward = chunk_gdn_bwd_warpdrive_packed(
        q,
        k,
        value,
        gate,
        beta,
        d_output,
        cu_seqlens,
        state,
        d_final_state,
    )

    strided = (
        pad_last_mode(q),
        pad_last_mode(k),
        pad_last_mode(value),
        pad_scalar_rows(gate),
        pad_scalar_rows(beta),
        pad_state(state),
        cu_seqlens,
    )
    strided_d_output = pad_last_mode(d_output)
    strided_d_final_state = pad_state(d_final_state)
    actual_forward = run_forward(
        *strided[:5],
        strided[6],
        strided[5],
        scale=None,
        output_final_state=True,
    )
    actual_backward = chunk_gdn_bwd_warpdrive_packed(
        *strided[:5],
        strided_d_output,
        strided[6],
        strided[5],
        strided_d_final_state,
    )

    for actual, expected in zip(actual_forward, expected_forward, strict=True):
        assert actual is not None and expected is not None
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for actual, expected in zip(actual_backward, expected_backward, strict=True):
        assert actual is not None and expected is not None
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_gdn_wd_forward_operator_copies_misaligned_and_noncontiguous_inner_modes() -> None:
    """The launcher checks no layout: the registered operator copies the operands (and offsets)
    whose layout the kernels cannot address, so the result matches compact operands bit for bit."""
    q, k, value, gate, beta, state, cu_seqlens = make_gdn_test_inputs(
        (64,), key_heads=2, value_heads=2, dtype=torch.bfloat16, seed=227
    )
    args = (k, value, gate, beta, state, cu_seqlens, q.shape[-1] ** -0.5, False, False, True, 0)
    expected = chunk_gdn_warpdrive_packed_fwd_op(q, *args)
    storage = torch.empty(q.numel() + 1, dtype=q.dtype, device=q.device)
    misaligned_q = storage[1:].view_as(q).copy_(q)
    inner_storage = torch.empty(q.numel() * 2, dtype=q.dtype, device=q.device)
    noncontiguous_inner_q = torch.as_strided(
        inner_storage,
        q.shape,
        (q.stride(0) * 2, q.stride(1) * 2, q.stride(2) * 2, 2),
    ).copy_(q)
    for strided_q in (misaligned_q, noncontiguous_inner_q):
        actual = chunk_gdn_warpdrive_packed_fwd_op(strided_q, *args)
        for got, want in zip(actual[:2], expected[:2], strict=True):
            torch.testing.assert_close(got, want, rtol=0, atol=0)
    strided_offsets = torch.stack((cu_seqlens, cu_seqlens), dim=1)[:, 0]
    assert not strided_offsets.is_contiguous()
    actual = chunk_gdn_warpdrive_packed_fwd_op(q, *args[:5], strided_offsets, *args[6:])
    for got, want in zip(actual[:2], expected[:2], strict=True):
        torch.testing.assert_close(got, want, rtol=0, atol=0)


def test_gdn_wd_forced_int64_forward_backward_matches_int32(monkeypatch) -> None:
    """Public forward and backward must actually exercise their forced-wide launch ABIs."""
    # The bprop runs as gdn_bprop, which has no int64 launch variant to force.
    from attn_gym.linear._delta_rule.warpdrive.bundles import (
        gdn_chain_backward,
        gdn_chain_forward,
        gdn_warmup_backward,
        gdn_warmup_forward,
    )

    q, k, value, gate, beta, state, cu_seqlens = make_gdn_test_inputs(
        (65, 63), key_heads=2, value_heads=2, dtype=torch.float16, seed=229
    )
    torch.manual_seed(233)
    d_output = torch.randn_like(value)
    d_final_state = torch.randn_like(state)
    expected_forward = run_forward(q, k, value, gate, beta, cu_seqlens, state, scale=None, output_final_state=True)
    expected_backward = chunk_gdn_bwd_warpdrive_packed(
        q, k, value, gate, beta, d_output, cu_seqlens, state, d_final_state
    )
    forced_calls = []
    for module in (
        gdn_warmup_forward,
        gdn_chain_forward,
        gdn_warmup_backward,
        gdn_chain_backward,
    ):

        def force_wide(*tensors, name=module.__name__):
            forced_calls.append(name)
            return True

        monkeypatch.setattr(module, "requires_int64_abi", force_wide)
    actual_forward = run_forward(q, k, value, gate, beta, cu_seqlens, state, scale=None, output_final_state=True)
    assert forced_calls, "forward did not invoke a forced int64 selector"
    forced_calls.clear()
    actual_backward = chunk_gdn_bwd_warpdrive_packed(
        q, k, value, gate, beta, d_output, cu_seqlens, state, d_final_state
    )
    assert forced_calls, "backward did not invoke a forced int64 selector"
    for actual, expected in zip(actual_forward, expected_forward, strict=True):
        assert actual is not None and expected is not None
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for actual, expected in zip(actual_backward, expected_backward, strict=True):
        assert actual is not None and expected is not None
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_gdn_wd_accepts_four_byte_aligned_gate_and_beta() -> None:
    """Gate/beta sliced from a shared fp32 projection may start 4 bytes past a 16-byte boundary."""
    q, k, value, gate, beta, state, cu_seqlens = make_gdn_test_inputs(
        (100, 300), key_heads=1, value_heads=2, dtype=torch.bfloat16, seed=241
    )
    d_output = torch.randn_like(value)

    def offset_by_one_word(tensor: torch.Tensor) -> torch.Tensor:
        storage = torch.empty(tensor.numel() + 4, dtype=tensor.dtype, device=tensor.device)
        return storage[1 : 1 + tensor.numel()].view_as(tensor).copy_(tensor)

    shifted_gate, shifted_beta = offset_by_one_word(gate), offset_by_one_word(beta)
    assert shifted_gate.data_ptr() % 16 and shifted_beta.data_ptr() % 16
    results = []
    for gate_input, beta_input in ((gate, beta), (shifted_gate, shifted_beta)):
        forward = run_forward(
            q,
            k,
            value,
            gate_input,
            beta_input,
            cu_seqlens,
            state,
            scale=None,
            output_final_state=True,
        )
        backward = chunk_gdn_bwd_warpdrive_packed(q, k, value, gate_input, beta_input, d_output, cu_seqlens, state)
        results.append((*forward, *(g for g in backward if g is not None)))
    for actual, expected in zip(results[1], results[0], strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_gdn_wd_active_offsets_past_int32_match_compact() -> None:
    """Execute forward and backward with active Q/K addresses beyond signed int32."""
    free_bytes, _ = torch.cuda.mem_get_info()
    if free_bytes < 24 * 1024**3:
        pytest.skip("active int64 GDN coverage requires at least 24 GiB free")

    q, k, value, gate, beta, _state, cu_seqlens = make_gdn_test_inputs(
        (2,), key_heads=1, value_heads=1, dtype=torch.bfloat16, seed=237
    )
    d_output = torch.randn_like(value)
    expected_forward = run_forward(q, k, value, gate, beta, cu_seqlens, None, scale=None, output_final_state=False)
    expected_backward = chunk_gdn_bwd_warpdrive_packed(q, k, value, gate, beta, d_output, cu_seqlens)

    active_stride = 2**31 + 128

    def wide_tokens(tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        storage = torch.empty(active_stride + tensor.shape[-1], dtype=tensor.dtype, device=tensor.device)
        view = torch.as_strided(
            storage,
            tensor.shape,
            (active_stride + tensor.shape[-1], active_stride, tensor.shape[-1], 1),
        ).copy_(tensor)
        return storage, view

    q_storage, wide_q = wide_tokens(q)
    k_storage, wide_k = wide_tokens(k)
    assert requires_int64_abi(wide_q, wide_k)
    actual_forward = run_forward(
        wide_q,
        wide_k,
        value,
        gate,
        beta,
        cu_seqlens,
        None,
        scale=None,
        output_final_state=False,
    )
    actual_backward = chunk_gdn_bwd_warpdrive_packed(wide_q, wide_k, value, gate, beta, d_output, cu_seqlens)
    torch.testing.assert_close(actual_forward[0], expected_forward[0], rtol=0, atol=0)
    for actual, expected in zip(actual_backward, expected_backward, strict=True):
        if actual is None:
            assert expected is None
        else:
            assert expected is not None
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    del q_storage, k_storage


def test_gdn_wd_oversized_singleton_stride_executes_int64_path() -> None:
    """An ABI-visible oversized singleton stride must route wide without huge storage."""
    q, k, value, gate, beta, state, cu_seqlens = make_gdn_test_inputs(
        (1,), key_heads=2, value_heads=2, dtype=torch.bfloat16, seed=239
    )
    wide_gate = torch.empty_strided(
        gate.shape,
        (2**31 + 32, 2**31 + 16, 1),
        dtype=gate.dtype,
        device=gate.device,
    ).copy_(gate)
    assert requires_int64_abi(wide_gate)
    expected = run_forward(q, k, value, gate, beta, cu_seqlens, state, scale=None, output_final_state=True)
    actual = run_forward(
        q,
        k,
        value,
        wide_gate,
        beta,
        cu_seqlens,
        state,
        scale=None,
        output_final_state=True,
    )
    for actual_tensor, expected_tensor in zip(actual, expected, strict=True):
        assert actual_tensor is not None and expected_tensor is not None
        torch.testing.assert_close(actual_tensor, expected_tensor, rtol=0, atol=0)


def test_gdn_wd_terminal_capacity_slack_is_not_read() -> None:
    """Poisoned physical rows beyond the terminal packed offset must not affect active work."""
    q, k, value, gate, beta, state, cu_seqlens = make_gdn_test_inputs(
        (65, 0, 63), key_heads=1, value_heads=2, dtype=torch.bfloat16, seed=241
    )
    torch.manual_seed(251)
    d_output = torch.randn_like(value)
    d_final_state = torch.randn_like(state)
    expected_forward = run_forward(q, k, value, gate, beta, cu_seqlens, state, scale=None, output_final_state=True)
    expected_backward = chunk_gdn_bwd_warpdrive_packed(
        q,
        k,
        value,
        gate,
        beta,
        d_output,
        cu_seqlens,
        state,
        d_final_state,
    )

    slack = 7

    def poison_rows(tensor: torch.Tensor) -> torch.Tensor:
        shape = (tensor.shape[0], slack, *tensor.shape[2:])
        poison = torch.full(shape, torch.inf, dtype=tensor.dtype, device=tensor.device)
        return torch.cat((tensor, poison), dim=1)

    q_slack, k_slack, value_slack = (poison_rows(tensor) for tensor in (q, k, value))
    gate_slack = torch.cat((gate, torch.full((1, slack, gate.shape[2]), 20.0, device=gate.device)), dim=1)
    beta_slack = torch.cat((beta, torch.full((1, slack, beta.shape[2]), torch.inf, device=beta.device)), dim=1)
    d_output_slack = poison_rows(d_output)
    actual_forward = run_forward(
        q_slack,
        k_slack,
        value_slack,
        gate_slack,
        beta_slack,
        cu_seqlens,
        state,
        scale=None,
        output_final_state=True,
    )
    actual_backward = chunk_gdn_bwd_warpdrive_packed(
        q_slack,
        k_slack,
        value_slack,
        gate_slack,
        beta_slack,
        d_output_slack,
        cu_seqlens,
        state,
        d_final_state,
    )
    active_tokens = q.shape[1]
    torch.testing.assert_close(actual_forward[0][:, :active_tokens], expected_forward[0], rtol=0, atol=0)
    assert actual_forward[1] is not None and expected_forward[1] is not None
    torch.testing.assert_close(actual_forward[1], expected_forward[1], rtol=0, atol=0)
    for index, (actual, expected) in enumerate(zip(actual_backward, expected_backward, strict=True)):
        assert actual is not None and expected is not None
        if index < 5:
            torch.testing.assert_close(actual[:, :active_tokens], expected, rtol=0, atol=0)
        else:
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
