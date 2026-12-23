# Copyright (c) 2025 Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Correctness and integration tests for fused serving-oriented KDA decode."""

import math

import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("triton")

from attn_gym.linear import SpecDecodeCheckpoints, recurrent_kda_decode
from attn_gym.linear._delta_rule import decode as decode_mod
from attn_gym.linear._delta_rule.decode_dispatch import device_runs_decode_warpdrive
from attn_gym.linear._delta_rule.recurrent import GateKind
from attn_gym.linear._delta_rule.validation import warpdrive_installed
from attn_gym.linear.kda.naive import naive_recurrent_kda
from attn_gym.linear.kda.ops import recurrent_decode_op
from attn_gym.testing import strided_state_pool
from attn_gym.testing.compile_cache import forbid_canonical_keys
from attn_gym.testing.kda import assert_relative_rms_within

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="recurrent_kda_decode requires CUDA")


def _decode_inputs(
    *,
    batch: int = 3,
    heads: int = 2,
    key_dim: int = 64,
    value_dim: int = 64,
    dtype: torch.dtype = torch.bfloat16,
    state_dtype: torch.dtype = torch.float32,
    seed: int = 0,
):
    torch.manual_seed(seed)
    q = torch.randn(batch, heads, key_dim, device="cuda", dtype=dtype)
    k = torch.randn_like(q)
    v = torch.randn(batch, heads, value_dim, device="cuda", dtype=dtype)
    packed_qkv = torch.cat((q.flatten(1), k.flatten(1), v.flatten(1)), dim=1)
    raw_gate = torch.randn(1, batch, heads, key_dim, device="cuda", dtype=dtype)
    raw_beta = torch.randn(1, batch, heads, device="cuda", dtype=dtype)
    A_log = 0.1 * torch.randn(heads, device="cuda", dtype=torch.float32)
    dt_bias = 0.1 * torch.randn(heads, key_dim, device="cuda", dtype=torch.float32)
    num_slots = max(7, batch + 1)
    storage, state_cache = strided_state_pool(num_slots, heads, key_dim, value_dim, dtype=state_dtype)
    slots = (5, 1, 3)[:batch] if batch <= 3 else range(1, batch + 1)
    state_indices = torch.tensor(slots, device="cuda", dtype=torch.int32)
    return (
        packed_qkv,
        raw_gate,
        raw_beta,
        A_log,
        dt_bias,
        storage,
        state_cache,
        state_indices,
    )


def _reference_decode(
    packed_qkv: torch.Tensor,
    raw_gate: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state_cache: torch.Tensor,
    state_indices: torch.Tensor,
    gate_transform: str = "bounded",
    lower_bound: float = -5.0,
    scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch = packed_qkv.shape[0]
    heads, value_dim, key_dim = state_cache.shape[1:]
    q_flat, k_flat, v_flat = packed_qkv.split((heads * key_dim, heads * key_dim, heads * value_dim), dim=1)
    q = q_flat.view(batch, heads, key_dim).unsqueeze(1).float()
    k = k_flat.view(batch, heads, key_dim).unsqueeze(1).float()
    v = v_flat.view(batch, heads, value_dim).unsqueeze(1)
    q = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6)
    k = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)

    gate_input = raw_gate.float() + dt_bias[None, None]
    decay = A_log.exp()[None, None, :, None]
    if gate_transform == "bounded":
        gate = lower_bound * torch.sigmoid(decay * gate_input)
    else:
        assert gate_transform == "softplus"
        gate = -decay * F.softplus(gate_input)
    gate *= math.log2(math.e)
    beta = raw_beta.float().sigmoid()

    active = state_indices > 0
    output = packed_qkv.new_zeros(1, batch, heads, value_dim)
    expected_cache = state_cache.clone()
    if active.any():
        active_indices = state_indices[active].long()
        active_output, active_state = naive_recurrent_kda(
            q[active],
            k[active],
            v[active],
            gate[:, active].transpose(0, 1),
            beta[:, active].transpose(0, 1),
            scale=scale,
            initial_state=state_cache[active_indices].float(),
            output_final_state=True,
        )
        output[:, active] = active_output.transpose(0, 1).to(output.dtype)
        expected_cache[active_indices] = active_state.to(expected_cache.dtype)
    return output, expected_cache


@pytest.mark.parametrize(
    ("dtype", "gate_transform", "lower_bound", "key_dim", "value_dim"),
    [
        (torch.float16, "bounded", -5.0, 64, 64),
        (torch.float16, "softplus", 1.0, 80, 48),
        (torch.bfloat16, "bounded", -5.0, 80, 48),
        (torch.bfloat16, "softplus", float("nan"), 64, 64),
        (torch.float32, "bounded", 0.0, 64, 64),
        (torch.float32, "softplus", -5.0, 80, 48),
    ],
)
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("batch_invariant", [False, True])
def test_recurrent_decode_matches_reference(
    batch_invariant: bool,
    dtype: torch.dtype,
    gate_transform: str,
    lower_bound: float,
    key_dim: int,
    value_dim: int,
    state_dtype: torch.dtype,
):
    inputs = _decode_inputs(
        dtype=dtype,
        key_dim=key_dim,
        value_dim=value_dim,
        state_dtype=state_dtype,
    )
    packed_qkv, raw_gate, raw_beta, A_log, dt_bias, _, state_cache, state_indices = inputs
    before = state_cache.clone()

    output = recurrent_kda_decode(
        packed_qkv,
        raw_gate,
        raw_beta,
        A_log,
        dt_bias,
        state_cache,
        state_indices,
        gate_transform=gate_transform,
        lower_bound=lower_bound,
        kernel_options={"batch_invariant": batch_invariant},
    )
    expected, expected_cache = _reference_decode(
        packed_qkv,
        raw_gate,
        raw_beta,
        A_log,
        dt_bias,
        before,
        state_indices,
        gate_transform,
        lower_bound,
    )

    tolerance = 1e-5 if dtype == torch.float32 else 3e-2
    assert output.shape == expected.shape and output.dtype == dtype
    torch.testing.assert_close(output.float(), expected.float(), rtol=tolerance, atol=tolerance)
    torch.testing.assert_close(state_cache, expected_cache, rtol=tolerance, atol=tolerance)


def test_hopper_vector_gate_schedule_matches_reference():
    if torch.cuda.get_device_capability()[0] != 9:
        pytest.skip("Hopper-specific decode schedule")
    inputs = _decode_inputs(batch=1, heads=16, key_dim=128, value_dim=128)
    packed_qkv, raw_gate, raw_beta, A_log, dt_bias, _, state_cache, state_indices = inputs
    before = state_cache.clone()

    output = recurrent_kda_decode(
        packed_qkv,
        raw_gate,
        raw_beta,
        A_log,
        dt_bias,
        state_cache,
        state_indices,
        kernel_options={"backend": "fused"},
    )
    expected, expected_cache = _reference_decode(
        packed_qkv,
        raw_gate,
        raw_beta,
        A_log,
        dt_bias,
        before,
        state_indices,
    )

    torch.testing.assert_close(output.float(), expected.float(), rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(state_cache, expected_cache, rtol=3e-2, atol=3e-2)


@pytest.fixture
def blackwell_capability():
    capability = torch.cuda.get_device_capability()
    if torch.version.hip is not None or capability not in ((10, 0), (10, 3), (10, 7)):
        pytest.skip("Blackwell-specific KDA decode schedules")
    return capability


def test_blackwell_kda_reuses_kernels_across_batches(blackwell_capability, triton_compiles):
    batches = (1, 2, 4, 5, 15, 16, 32, 33, 127, 128, 129)
    qkv, gate, beta, a, bias, _, pool, slots = _decode_inputs(
        batch=max(batches), heads=32, key_dim=128, value_dim=128, state_dtype=torch.bfloat16
    )
    configs = set()
    for batch in batches:
        configs.add(
            decode_mod._decode_launch_config(
                batch, 32, 128, 128, qkv.dtype, pool.dtype, blackwell_capability, GateKind.VECTOR, supports_maxnreg=True
            )
        )
        recurrent_kda_decode(
            qkv[:batch],
            gate[:, :batch],
            beta[:, :batch],
            a,
            bias,
            pool,
            slots[:batch],
            kernel_options={"backend": "fused"},
        )
    torch.compile(recurrent_kda_decode, fullgraph=True)(
        qkv, gate, beta, a, bias, pool, slots, kernel_options={"backend": "fused"}
    )
    assert triton_compiles["_recurrent_delta_rule_decode_kernel"] == len(configs)


@pytest.mark.parametrize("value_dim", [128, 96, 48, 24])
def test_kda_decode_value_tiles_4_matches_reference(monkeypatch, value_dim):
    """Exercise BV=8, V_TILES=4 (32 value rows/program) on full and masked tail dims for KDA."""
    packed_qkv, raw_gate, raw_beta, A_log, dt_bias, _, pool, state_indices = _decode_inputs(
        batch=8,
        heads=16,
        key_dim=128,
        value_dim=value_dim,
        state_dtype=torch.bfloat16,
    )
    expected, expected_pool = _reference_decode(packed_qkv, raw_gate, raw_beta, A_log, dt_bias, pool, state_indices)
    calls = []

    def forced_launch(*args, **kwargs):
        calls.append(1)
        return decode_mod.DecodeLaunch(8, 1, value_tiles=4)

    monkeypatch.setattr(decode_mod, "_decode_launch_config", forced_launch)
    output = recurrent_kda_decode(
        packed_qkv, raw_gate, raw_beta, A_log, dt_bias, pool, state_indices, kernel_options={"backend": "fused"}
    )
    assert calls
    # _decode_inputs assigns active slots 1..batch; unused slot 0 must stay untouched bit-for-bit.
    torch.testing.assert_close(pool[0], expected_pool[0], rtol=0, atol=0)
    torch.testing.assert_close(output.float(), expected.float(), rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(pool[1:], expected_pool[1:], rtol=3e-2, atol=3e-2)
    assert_relative_rms_within(output, expected, "output", max_eps=1.0)
    assert_relative_rms_within(pool[1:], expected_pool[1:], "updated state", max_eps=1.0)


@pytest.mark.parametrize("gate_transform", ["bounded", "softplus"])
def test_kda_register_cap_preserves_bits(blackwell_capability, gate_transform, monkeypatch):
    # VR200 switches from the capped tile to four uncapped tiles at 512 sequence-heads.
    batch = 8 if blackwell_capability == (10, 7) else 48
    qkv, gate, beta, a, bias, storage, pool, slots = _decode_inputs(
        batch=batch, heads=32, key_dim=128, value_dim=128, state_dtype=torch.bfloat16
    )
    slots[-1] = 0
    args = qkv, gate, beta, a, bias, pool, slots
    initial = storage.clone()
    capped = recurrent_kda_decode(*args, gate_transform=gate_transform, kernel_options={"backend": "fused"})
    capped_storage = storage.clone()

    # Keep the production launch identical apart from the register cap.
    run = decode_mod._recurrent_delta_rule_decode_kernel.run

    def without_cap(*args, maxnreg, **kwargs):
        assert maxnreg == 128
        return run(*args, **kwargs)

    monkeypatch.setattr(decode_mod._recurrent_delta_rule_decode_kernel, "run", without_cap)
    storage.copy_(initial)
    uncapped = recurrent_kda_decode(*args, gate_transform=gate_transform, kernel_options={"backend": "fused"})
    assert torch.equal(capped.view(torch.int16), uncapped.view(torch.int16))
    assert torch.equal(capped_storage.view(torch.int16), storage.view(torch.int16))


def test_decode_launcher_grouped_vector_gate_matches_expanded():
    """Grouped vector-gate decode shares only q/k; the gate stays per value head.

    The public KDA decode pins equal head counts, so this pins the shared launcher's
    multi-value attention addressing directly against explicit q/k expansion.
    """
    from attn_gym.linear._delta_rule.decode import (
        GateTransform,
        launch_recurrent_delta_rule_decode,
    )

    torch.manual_seed(0)
    batch, key_heads, heads, dim = 3, 2, 6, 32
    groups = heads // key_heads
    q = torch.randn(batch, key_heads, dim, device="cuda", dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn(batch, heads, dim, device="cuda", dtype=torch.bfloat16)
    # Independent per-value-head decays: grouping must not collapse state capacity.
    raw_gate = torch.randn(1, batch, heads, dim, device="cuda", dtype=torch.bfloat16)
    raw_beta = torch.randn(1, batch, heads, device="cuda", dtype=torch.bfloat16)
    A_log = 0.1 * torch.randn(heads, device="cuda")
    dt_bias = 0.1 * torch.randn(heads, dim, device="cuda")
    state_indices = torch.tensor([1, 2, 3], device="cuda", dtype=torch.int32)

    def run(query: torch.Tensor, key: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        packed = torch.cat((query.flatten(1), key.flatten(1), v.flatten(1)), dim=1)
        pool = torch.randn(4, heads, dim, dim, device="cuda", dtype=torch.float32)
        torch.manual_seed(7)
        pool.normal_()
        output = packed.new_empty(batch, heads, dim)
        launch_recurrent_delta_rule_decode(
            packed,
            raw_gate[0],
            raw_beta[0],
            A_log,
            dt_bias,
            pool,
            state_indices,
            output,
            gate_kind=GateKind.VECTOR,
            gate_transform=GateTransform.SOFTPLUS,
            key_heads=query.shape[1],
            lower_bound=0.0,
            scale=dim**-0.5,
            batch_invariant=False,
            has_initial_state=None,
            op_name="test",
        )
        return output, pool

    grouped_output, grouped_pool = run(q, k)
    expanded_output, expanded_pool = run(q.repeat_interleave(groups, dim=1), k.repeat_interleave(groups, dim=1))

    torch.testing.assert_close(grouped_output, expanded_output, rtol=0, atol=0)
    torch.testing.assert_close(grouped_pool, expanded_pool, rtol=0, atol=0)


def test_recurrent_decode_fresh_slots_start_from_zero():
    """has_initial_state=False treats slot contents as garbage and overwrites them."""
    inputs = _decode_inputs()
    packed_qkv, raw_gate, raw_beta, A_log, dt_bias, _, state_cache, state_indices = inputs
    has_initial_state = torch.tensor([True, False, True], device="cuda")
    zeroed = state_cache.clone()
    zeroed[state_indices[1].long()] = 0.0

    output = recurrent_kda_decode(
        packed_qkv,
        raw_gate,
        raw_beta,
        A_log,
        dt_bias,
        state_cache,
        state_indices,
        has_initial_state=has_initial_state,
    )
    expected, expected_cache = _reference_decode(
        packed_qkv,
        raw_gate,
        raw_beta,
        A_log,
        dt_bias,
        zeroed,
        state_indices,
    )

    torch.testing.assert_close(output.float(), expected.float(), rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(state_cache, expected_cache, rtol=1e-5, atol=1e-5)


def test_recurrent_decode_softplus_matches_negative_tail_reference():
    inputs = _decode_inputs(batch=1, heads=1, key_dim=16, value_dim=8, dtype=torch.float32)
    packed_qkv, raw_gate, raw_beta, A_log, dt_bias, _, state_cache, state_indices = inputs
    raw_gate.fill_(-18.0)
    raw_beta.fill_(-100.0)
    A_log.fill_(18.0)
    dt_bias.zero_()
    before = state_cache.clone()
    expected, expected_cache = _reference_decode(
        packed_qkv,
        raw_gate,
        raw_beta,
        A_log,
        dt_bias,
        before,
        state_indices,
        "softplus",
    )

    output = recurrent_kda_decode(
        packed_qkv,
        raw_gate,
        raw_beta,
        A_log,
        dt_bias,
        state_cache,
        state_indices,
        gate_transform="softplus",
    )

    torch.testing.assert_close(output, expected, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(state_cache, expected_cache, rtol=1e-5, atol=1e-5)


def test_recurrent_decode_padding_slots_are_ignored():
    inputs = list(_decode_inputs())
    inputs[-1] = torch.tensor([5, 0, -1], device="cuda", dtype=torch.int32)
    packed_qkv, raw_gate, raw_beta, A_log, dt_bias, _, state_cache, state_indices = inputs
    before = state_cache.clone()

    output = recurrent_kda_decode(packed_qkv, raw_gate, raw_beta, A_log, dt_bias, state_cache, state_indices)

    torch.testing.assert_close(output[:, 1:], torch.zeros_like(output[:, 1:]), rtol=0, atol=0)
    torch.testing.assert_close(state_cache[0], before[0], rtol=0, atol=0)


@pytest.mark.parametrize("batch_invariant", [False, True])
def test_recurrent_decode_key_dim_boundary(batch_invariant: bool):
    inputs = _decode_inputs(batch=1, heads=1, key_dim=256, value_dim=16, dtype=torch.float32)
    packed_qkv, raw_gate, raw_beta, A_log, dt_bias, _, state_cache, state_indices = inputs
    before = state_cache.clone()
    expected, expected_cache = _reference_decode(packed_qkv, raw_gate, raw_beta, A_log, dt_bias, before, state_indices)

    output = recurrent_kda_decode(
        packed_qkv,
        raw_gate,
        raw_beta,
        A_log,
        dt_bias,
        state_cache,
        state_indices,
        kernel_options={"batch_invariant": batch_invariant},
    )
    torch.testing.assert_close(output, expected, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(state_cache, expected_cache, rtol=1e-5, atol=1e-5)

    too_large = _decode_inputs(batch=1, heads=1, key_dim=257, value_dim=16)
    with pytest.raises(ValueError, match=r"K in \[1, 256\]"):
        recurrent_kda_decode(
            too_large[0],
            too_large[1],
            too_large[2],
            too_large[3],
            too_large[4],
            too_large[6],
            too_large[7],
        )


def test_recurrent_decode_validates_contract():
    inputs = list(_decode_inputs(batch=1, heads=1, key_dim=16, value_dim=8))
    packed_qkv, raw_gate, raw_beta, A_log, dt_bias, _, state_cache, state_indices = inputs
    with pytest.raises(ValueError, match="packed_qkv must have shape"):
        recurrent_kda_decode(
            packed_qkv[:, :-1],
            raw_gate,
            raw_beta,
            A_log,
            dt_bias,
            state_cache,
            state_indices,
        )
    with pytest.raises(ValueError, match="raw_gate must have shape"):
        recurrent_kda_decode(
            packed_qkv,
            raw_gate[..., :-1],
            raw_beta,
            A_log,
            dt_bias,
            state_cache,
            state_indices,
        )
    with pytest.raises(TypeError, match="state_cache must use float32 or bfloat16"):
        recurrent_kda_decode(
            packed_qkv,
            raw_gate,
            raw_beta,
            A_log,
            dt_bias,
            state_cache.half(),
            state_indices,
        )
    with pytest.raises(ValueError, match="finite and nonpositive"):
        recurrent_kda_decode(
            packed_qkv,
            raw_gate,
            raw_beta,
            A_log,
            dt_bias,
            state_cache,
            state_indices,
            lower_bound=1.0,
        )
    for name, invalid_A_log, invalid_dt_bias in (
        ("A_log", A_log.bfloat16(), dt_bias),
        ("dt_bias", A_log, dt_bias.bfloat16()),
    ):
        with pytest.raises(ValueError, match=rf"{name} must be contiguous float32"):
            recurrent_kda_decode(
                packed_qkv,
                raw_gate,
                raw_beta,
                invalid_A_log,
                invalid_dt_bias,
                state_cache,
                state_indices,
            )
    with pytest.raises(ValueError, match="gate_transform must be one of"):
        recurrent_kda_decode(
            packed_qkv,
            raw_gate,
            raw_beta,
            A_log,
            dt_bias,
            state_cache,
            state_indices,
            gate_transform="unknown",
        )
    with pytest.raises(ValueError, match="out must have shape"):
        recurrent_kda_decode(
            packed_qkv,
            raw_gate,
            raw_beta,
            A_log,
            dt_bias,
            state_cache,
            state_indices,
            out=packed_qkv.new_empty(1, 1, state_cache.shape[1], state_cache.shape[2] - 1),
        )
    with pytest.raises(TypeError, match="out must use packed_qkv.dtype"):
        recurrent_kda_decode(
            packed_qkv,
            raw_gate,
            raw_beta,
            A_log,
            dt_bias,
            state_cache,
            state_indices,
            out=torch.empty(
                1,
                1,
                state_cache.shape[1],
                state_cache.shape[2],
                device="cuda",
                dtype=torch.float32,
            ),
        )


def test_recurrent_decode_rejects_gradient_tracking():
    inputs = list(_decode_inputs(batch=1, heads=1, key_dim=16, value_dim=8))
    inputs[0] = inputs[0].requires_grad_()
    with pytest.raises(RuntimeError, match="inference-only"):
        recurrent_kda_decode(inputs[0], inputs[1], inputs[2], inputs[3], inputs[4], inputs[6], inputs[7])


@pytest.mark.parametrize("compiled", [False, True])
def test_recurrent_decode_rejects_aliasing_out(compiled: bool):
    inputs = _decode_inputs(batch=2, heads=2, key_dim=16, value_dim=8, dtype=torch.float32)
    packed_qkv, raw_gate, raw_beta, A_log, dt_bias, _, state_cache, state_indices = inputs
    out = packed_qkv.flatten()[: 2 * 2 * 8].view(1, 2, 2, 8)
    function = torch.compile(recurrent_kda_decode, fullgraph=True) if compiled else recurrent_kda_decode

    with pytest.raises(ValueError, match="out must not alias"):
        function(
            packed_qkv,
            raw_gate,
            raw_beta,
            A_log,
            dt_bias,
            state_cache,
            state_indices,
            out=out,
        )

    if compiled:
        # Inductor rejects dtype-view input mutations before our alias check can run.
        return
    fresh_out = packed_qkv.new_empty(1, 2, 2, 8)
    has_initial_state = fresh_out.view(torch.bool).flatten()[:2]
    with pytest.raises(ValueError, match="out must not alias"):
        function(
            packed_qkv,
            raw_gate,
            raw_beta,
            A_log,
            dt_bias,
            state_cache,
            state_indices,
            has_initial_state=has_initial_state,
            out=fresh_out,
        )


def test_recurrent_decode_rejects_state_aliasing_read_only_input():
    batch, heads, key_dim, value_dim, slots = 1, 1, 16, 8, 7
    state_elements = heads * value_dim * key_dim
    storage = torch.randn(slots * state_elements, device="cuda", dtype=torch.float32)
    state_cache = storage.view(slots, heads, value_dim, key_dim)
    channels = heads * (2 * key_dim + value_dim)
    packed_qkv = storage[5 * state_elements : 5 * state_elements + channels].view(batch, channels)
    raw_gate = torch.randn(1, batch, heads, key_dim, device="cuda")
    raw_beta = torch.randn(1, batch, heads, device="cuda")
    A_log = torch.randn(heads, device="cuda")
    dt_bias = torch.randn(heads, key_dim, device="cuda")
    state_indices = torch.tensor([5], device="cuda", dtype=torch.int32)

    with pytest.raises(ValueError, match="state_cache must not alias"):
        recurrent_kda_decode(
            packed_qkv,
            raw_gate,
            raw_beta,
            A_log,
            dt_bias,
            state_cache,
            state_indices,
        )


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_recurrent_decode_custom_op_registration(state_dtype: torch.dtype):
    inputs = _decode_inputs(batch=1, heads=1, key_dim=16, value_dim=8, state_dtype=state_dtype)
    packed_qkv, raw_gate, raw_beta, A_log, dt_bias, _, state_cache, state_indices = inputs
    out = packed_qkv.new_empty(1, 1, state_cache.shape[1], state_cache.shape[2])
    torch.library.opcheck(
        recurrent_decode_op,
        (
            packed_qkv,
            raw_gate,
            raw_beta,
            A_log,
            dt_bias,
            state_cache,
            state_indices,
            None,
            out,
            -5.0,
            True,
            state_cache.shape[3] ** -0.5,
        ),
    )


@pytest.mark.parametrize(("gate_transform", "use_out"), [("bounded", False), ("softplus", True)])
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_recurrent_decode_fullgraph_compile(gate_transform: str, use_out: bool, state_dtype: torch.dtype):
    inputs = _decode_inputs(batch=1, heads=1, key_dim=16, value_dim=8, state_dtype=state_dtype)
    packed_qkv, raw_gate, raw_beta, A_log, dt_bias, _, eager_cache, state_indices = inputs
    lower_bound = 0.0 if gate_transform == "bounded" else float("nan")
    _, compiled_cache = strided_state_pool(
        eager_cache.shape[0],
        eager_cache.shape[1],
        eager_cache.shape[3],
        eager_cache.shape[2],
        dtype=state_dtype,
    )
    compiled_cache.copy_(eager_cache)
    output_shape = (1, 1, eager_cache.shape[1], eager_cache.shape[2])
    eager_out = packed_qkv.new_full(output_shape, torch.nan) if use_out else None
    compiled_out = torch.full_like(eager_out, torch.nan) if eager_out is not None else None
    # Exercises the optional-tensor plumbing and USE_HAS_INITIAL_STATE under compilation.
    has_initial_state = torch.ones(1, device="cuda", dtype=torch.bool)

    expected = recurrent_kda_decode(
        packed_qkv,
        raw_gate,
        raw_beta,
        A_log,
        dt_bias,
        eager_cache,
        state_indices,
        has_initial_state=has_initial_state,
        gate_transform=gate_transform,
        lower_bound=lower_bound,
        out=eager_out,
    )
    compiled = torch.compile(recurrent_kda_decode, fullgraph=True)
    output = compiled(
        packed_qkv,
        raw_gate,
        raw_beta,
        A_log,
        dt_bias,
        compiled_cache,
        state_indices,
        has_initial_state=has_initial_state,
        gate_transform=gate_transform,
        lower_bound=lower_bound,
        out=compiled_out,
    )

    if compiled_out is not None:
        assert expected is eager_out
        assert output is compiled_out
        assert not torch.isnan(output).any()
    torch.testing.assert_close(output, expected, rtol=0, atol=0)
    torch.testing.assert_close(compiled_cache, eager_cache, rtol=0, atol=0)


def test_recurrent_decode_fullgraph_dynamic_batch():
    torch.compiler.reset()
    with torch._dynamo.config.patch(error_on_recompile=True):
        compiled = torch.compile(recurrent_kda_decode, fullgraph=True, dynamic=True)
        for batch in (2, 3):
            inputs = _decode_inputs(
                batch=batch,
                heads=4,
                key_dim=16,
                value_dim=8,
                dtype=torch.float32,
            )
            packed_qkv, raw_gate, raw_beta, A_log, dt_bias, _, state_cache, state_indices = inputs
            eager_cache = state_cache.clone()
            compiled_cache = state_cache.clone()
            expected = recurrent_kda_decode(
                packed_qkv,
                raw_gate,
                raw_beta,
                A_log,
                dt_bias,
                eager_cache,
                state_indices,
                scale=0.25,
            )
            actual = compiled(
                packed_qkv,
                raw_gate,
                raw_beta,
                A_log,
                dt_bias,
                compiled_cache,
                state_indices,
                scale=0.25,
            )

            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            torch.testing.assert_close(compiled_cache, eager_cache, rtol=0, atol=0)


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_recurrent_decode_cuda_graph_replay(state_dtype: torch.dtype):
    inputs = _decode_inputs(batch=3, seed=4, state_dtype=state_dtype)
    packed_qkv, raw_gate, raw_beta, A_log, dt_bias, storage, state_cache, state_indices = inputs
    out = packed_qkv.new_empty(1, 3, state_cache.shape[1], state_cache.shape[2])
    recurrent_kda_decode(packed_qkv, raw_gate, raw_beta, A_log, dt_bias, state_cache, state_indices, out=out)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured_output = recurrent_kda_decode(
            packed_qkv,
            raw_gate,
            raw_beta,
            A_log,
            dt_bias,
            state_cache,
            state_indices,
            out=out,
        )
    assert captured_output is out

    with torch.no_grad():
        state_cache.add_(0.25)
        state_indices.copy_(torch.tensor([6, 0, 2], device="cuda", dtype=torch.int32))
        packed_qkv.add_(0.1)
        raw_gate.mul_(0.9)
        raw_beta.add_(0.2)
    expected_storage = storage.clone()
    state_elements = state_cache[0].numel()
    expected_cache = expected_storage[:, 11 : 11 + state_elements].view_as(state_cache)
    expected = recurrent_kda_decode(
        packed_qkv,
        raw_gate,
        raw_beta,
        A_log,
        dt_bias,
        expected_cache,
        state_indices,
    )

    graph.replay()
    torch.cuda.synchronize()

    torch.testing.assert_close(captured_output, expected, rtol=0, atol=0)
    torch.testing.assert_close(storage, expected_storage, rtol=0, atol=0)


requires_warpdrive = pytest.mark.skipif(
    not (torch.cuda.is_available() and device_runs_decode_warpdrive(0) and warpdrive_installed()),
    reason="warpdrive decode requires an NVIDIA SM80+ GPU with CuTeDSL and TVM-FFI",
)


def _int32(values) -> torch.Tensor:
    return torch.tensor(values, device="cuda", dtype=torch.int32)


def _reference_spec_decode(
    packed_qkv: torch.Tensor,
    raw_gate: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state_cache: torch.Tensor,
    read_slots: torch.Tensor,
    cu_seqlens: torch.Tensor,
    checkpoint_slots: torch.Tensor,
    gate_transform: str = "bounded",
    lower_bound: float = -5.0,
    scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sequential FP64 reference for ragged KDA speculative decode with per-token checkpoints."""
    num_tokens = packed_qkv.shape[0]
    heads, value_dim, key_dim = state_cache.shape[1:]
    scale = (key_dim**-0.5) if scale is None else scale
    pool = state_cache.double().clone()
    out = torch.zeros(1, num_tokens, heads, value_dim, device=packed_qkv.device, dtype=torch.float64)
    q_end = heads * key_dim
    k_end = 2 * q_end
    q_all = packed_qkv[:, :q_end].view(num_tokens, heads, key_dim).double()
    k_all = packed_qkv[:, q_end:k_end].view(num_tokens, heads, key_dim).double()
    v_all = packed_qkv[:, k_end:].view(num_tokens, heads, value_dim).double()
    a = torch.exp(A_log.double()).view(heads, 1)
    bias = dt_bias.double()
    cu = cu_seqlens.tolist()
    reads = read_slots.tolist()
    ckpts = checkpoint_slots.tolist()
    for seq, read_slot in enumerate(reads):
        bos, eos = cu[seq], min(cu[seq + 1], num_tokens)
        if read_slot <= 0 or bos >= eos:
            continue
        state = pool[read_slot].clone()
        for offset, token in enumerate(range(bos, eos)):
            q = q_all[token] * torch.rsqrt((q_all[token] * q_all[token]).sum(dim=-1, keepdim=True) + 1e-6) * scale
            k = k_all[token] * torch.rsqrt((k_all[token] * k_all[token]).sum(dim=-1, keepdim=True) + 1e-6)
            v = v_all[token]
            x = raw_gate[0, token].double() + bias
            if gate_transform == "bounded":
                log_decay = lower_bound * torch.sigmoid(a * x)
            else:
                log_decay = -a * F.softplus(x)
            decay = torch.exp(log_decay)
            beta = torch.sigmoid(raw_beta[0, token].double()).view(heads, 1)
            state = state * decay.unsqueeze(1)
            kv = (state * k.unsqueeze(1)).sum(dim=-1)
            delta = (v - kv) * beta
            state = state + delta.unsqueeze(-1) * k.unsqueeze(1)
            if offset < len(ckpts[seq]) and ckpts[seq][offset] > 0:
                pool[ckpts[seq][offset]] = state
            out[0, token] = (state * q.unsqueeze(1)).sum(dim=-1)
    return out, pool


@pytest.mark.parametrize("backend", ["fused", pytest.param("warpdrive", marks=requires_warpdrive)])
@pytest.mark.parametrize("gate_transform", ["bounded", "softplus"])
@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float32])
def test_kda_spec_decode_matches_reference(backend: str, gate_transform: str, state_dtype: torch.dtype):
    """Verify ragged KDA speculative decode (including >4-token wrap, padding tokens, null slots and skipped checkpoints)."""
    lengths = [1, 5, 3, 4, 2, 0, 4]
    lead_pad, tail_pad = 1, 2
    num_tokens = lead_pad + sum(lengths) + tail_pad
    heads, dim = 8, 128
    qkv, gate, beta, a_log, dt_bias, _, _, _ = _decode_inputs(
        batch=num_tokens, heads=heads, key_dim=dim, value_dim=dim, state_dtype=state_dtype, seed=7
    )
    num_seqs = len(lengths)
    pool = torch.randn(num_seqs + sum(lengths) + 2, heads, dim, dim, device="cuda", dtype=state_dtype) * 0.1
    cu = _int32([lead_pad] + [lead_pad + sum(lengths[: i + 1]) for i in range(num_seqs)])
    read_slots = _int32([1, 2, 0, 4, 5, 6, 7])
    ckpt = torch.zeros(num_seqs, max(lengths), device="cuda", dtype=torch.int32)
    nxt = num_seqs + 1
    for i, length in enumerate(lengths):
        for t in range(length):
            ckpt[i, t] = nxt
            nxt += 1
    ckpt[1, 2] = 0

    expected_out, expected_pool = _reference_spec_decode(
        qkv, gate, beta, a_log, dt_bias, pool, read_slots, cu, ckpt, gate_transform=gate_transform
    )
    actual_pool = pool.clone()
    actual_out = recurrent_kda_decode(
        qkv,
        gate,
        beta,
        a_log,
        dt_bias,
        actual_pool,
        read_slots,
        spec_decode=SpecDecodeCheckpoints(cu, ckpt),
        gate_transform=gate_transform,
        kernel_options={"backend": backend},
    )
    assert torch.all(actual_out[:, :lead_pad] == 0)
    assert torch.all(actual_out[:, cu[-1] :] == 0)
    assert torch.all(actual_out[:, cu[2] : cu[3]] == 0)
    torch.testing.assert_close(actual_pool[0], pool[0], rtol=0, atol=0)
    assert_relative_rms_within(actual_out, expected_out.to(actual_out.dtype), "spec output", max_eps=1.0)
    if state_dtype == torch.float32:
        torch.testing.assert_close(actual_pool.double(), expected_pool, rtol=1e-4, atol=1e-4)
    else:
        expected_bf16 = expected_pool.to(state_dtype)
        assert_relative_rms_within(actual_pool, expected_bf16, "spec checkpoints", max_eps=1.0)
        torch.testing.assert_close(actual_pool, expected_bf16, rtol=2e-2, atol=1e-2)


@requires_warpdrive
def test_kda_warpdrive_softplus_negative_tail_matches_reference():
    """Warpdrive softplus uses a 4-term Taylor series for x < -3 so the negative tail stays accurate in FP32."""
    packed_qkv, raw_gate, raw_beta, A_log, dt_bias, _, state_cache, state_indices = _decode_inputs(
        batch=1, heads=1, key_dim=128, value_dim=128, dtype=torch.float32, state_dtype=torch.float32
    )
    raw_gate.fill_(-18.0)
    raw_beta.fill_(-100.0)
    A_log.fill_(18.0)
    dt_bias.zero_()
    expected, expected_cache = _reference_decode(
        packed_qkv, raw_gate, raw_beta, A_log, dt_bias, state_cache.clone(), state_indices, "softplus"
    )
    output = recurrent_kda_decode(
        packed_qkv,
        raw_gate,
        raw_beta,
        A_log,
        dt_bias,
        state_cache,
        state_indices,
        gate_transform="softplus",
        kernel_options={"backend": "warpdrive"},
    )
    torch.testing.assert_close(output, expected, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(state_cache, expected_cache, rtol=1e-5, atol=1e-5)


@requires_warpdrive
@pytest.mark.parametrize("speculative", [False, True])
@pytest.mark.parametrize("wide_pool", [False, True], ids=["wide-index-stride", "wide-pool"])
def test_kda_warpdrive_wide_slots(monkeypatch, speculative: bool, wide_pool: bool):
    """Index strides and pool offsets can each require 64-bit addressing independently."""
    from attn_gym.linear._delta_rule.warpdrive import decode as warpdrive_decode

    qkv, gate, beta, a_log, dt_bias, _, pool, slots = _decode_inputs(batch=1, heads=2, key_dim=128, value_dim=128)
    initial = pool.clone()
    spec = SpecDecodeCheckpoints(_int32([0, 1]), _int32([[2]])) if speculative else None
    options = {"backend": "warpdrive"}
    expected = recurrent_kda_decode(
        qkv, gate, beta, a_log, dt_bias, pool, slots, spec_decode=spec, kernel_options=options
    )
    expected_pool = pool.clone()
    pool.copy_(initial)
    if wide_pool:
        monkeypatch.setattr(warpdrive_decode, "requires_int64_abi", lambda *xs: xs[0] is pool)
    else:
        slots = slots.as_strided((1,), (2**32,))
    actual = recurrent_kda_decode(
        qkv, gate, beta, a_log, dt_bias, pool, slots, spec_decode=spec, kernel_options=options
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(pool, expected_pool, rtol=0, atol=0)


@requires_warpdrive
def test_kda_warm_warpdrive_decode_skips_canonical_keys(monkeypatch):
    qkv, gate, beta, a_log, dt_bias, _, pool, slots = _decode_inputs(batch=2, heads=2, key_dim=128, value_dim=128)
    spec = SpecDecodeCheckpoints(_int32([0, 2]), _int32([[1, 2]]))

    def launch():
        recurrent_kda_decode(qkv, gate, beta, a_log, dt_bias, pool, slots, kernel_options={"backend": "warpdrive"})
        recurrent_kda_decode(
            qkv, gate, beta, a_log, dt_bias, pool, slots[:1], spec_decode=spec, kernel_options={"backend": "warpdrive"}
        )

    launch()
    forbid_canonical_keys(monkeypatch)
    launch()


def test_kda_spec_decode_validates_options_public_and_raw_op():
    """Option conflicts fail identically through both the public function and raw torch.ops."""
    qkv, gate, beta, a_log, dt_bias, _, pool, slots = _decode_inputs(batch=2, heads=1, key_dim=16, value_dim=8)
    out = qkv.new_empty(1, 2, 1, 8)
    cu = _int32([0, 2])
    ckpt = _int32([[1, 2]])
    has_init = torch.ones(1, device="cuda", dtype=torch.bool)
    raw = torch.ops.attn_gym.kda_recurrent_decode_v2

    with pytest.raises(ValueError, match="has_initial_state"):
        recurrent_kda_decode(
            qkv,
            gate,
            beta,
            a_log,
            dt_bias,
            pool,
            slots[:1],
            has_initial_state=has_init,
            spec_decode=SpecDecodeCheckpoints(cu, ckpt),
        )
    with pytest.raises(ValueError, match="has_initial_state"):
        raw(qkv, gate, beta, a_log, dt_bias, pool, slots[:1], has_init, out, -5.0, True, 0.25, False, "auto", cu, ckpt)
    with pytest.raises(ValueError, match="supplied together"):
        raw(qkv, gate, beta, a_log, dt_bias, pool, slots[:1], None, out, -5.0, True, 0.25, False, "auto", cu, None)
    with pytest.raises(ValueError, match="backend must be one of"):
        raw(qkv, gate, beta, a_log, dt_bias, pool, slots, None, out, -5.0, True, 0.25, False, "triton", None, None)


@pytest.mark.parametrize("backend", ["fused", pytest.param("warpdrive", marks=requires_warpdrive)])
def test_kda_spec_decode_opcheck_and_compile(backend: str):
    """Speculative KDA decode passes opcheck and fullgraph torch.compile on both backends."""
    qkv, gate, beta, a_log, dt_bias, _, _, _ = _decode_inputs(batch=4, heads=2, key_dim=128, value_dim=128)
    pool = torch.randn(8, 2, 128, 128, device="cuda", dtype=torch.bfloat16) * 0.1
    cu = _int32([0, 2, 4])
    reads = _int32([1, 2])
    ckpt = _int32([[3, 4], [5, 6]])
    out = qkv.new_empty(1, 4, 2, 128)
    torch.library.opcheck(
        torch.ops.attn_gym.kda_recurrent_decode_v2,
        (
            qkv,
            gate,
            beta,
            a_log,
            dt_bias,
            pool.clone(),
            reads,
            None,
            out.clone(),
            -5.0,
            True,
            128**-0.5,
            False,
            backend,
            cu,
            ckpt,
        ),
    )

    spec = SpecDecodeCheckpoints(cu, ckpt)
    eager_pool = pool.clone()
    compiled_pool = pool.clone()
    expected = recurrent_kda_decode(
        qkv, gate, beta, a_log, dt_bias, eager_pool, reads, spec_decode=spec, kernel_options={"backend": backend}
    )

    def run(qkv_, gate_, beta_, a_log_, dt_bias_, pool_, reads_, cu_, ckpt_):
        return recurrent_kda_decode(
            qkv_,
            gate_,
            beta_,
            a_log_,
            dt_bias_,
            pool_,
            reads_,
            spec_decode=SpecDecodeCheckpoints(cu_, ckpt_),
            kernel_options={"backend": backend},
        )

    actual = torch.compile(run, fullgraph=True)(qkv, gate, beta, a_log, dt_bias, compiled_pool, reads, cu, ckpt)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(compiled_pool, eager_pool, rtol=0, atol=0)


@pytest.mark.parametrize("speculative", [False, True])
def test_kda_bounded_padded_k_extreme_a_log_does_not_nan(speculative: bool):
    """Padded K lanes must not produce 0 * sigmoid(inf * 0) = NaN on bounded KDA decode."""
    qkv, gate, beta, a_log, dt_bias, _, pool, slots = _decode_inputs(
        batch=1, heads=2, key_dim=80, value_dim=48, dtype=torch.float32, state_dtype=torch.float32
    )
    gate.fill_(1.0)
    dt_bias.zero_()
    a_log.fill_(89.0)
    cu, ckpt = _int32([0, 1]), _int32([[2]])
    if speculative:
        expected_out, expected_pool = _reference_spec_decode(
            qkv, gate, beta, a_log, dt_bias, pool, slots, cu, ckpt, gate_transform="bounded"
        )
        spec = SpecDecodeCheckpoints(cu, ckpt)
    else:
        expected_out, expected_pool = _reference_decode(qkv, gate, beta, a_log, dt_bias, pool, slots, "bounded")
        expected_out, expected_pool = expected_out.double(), expected_pool.double()
        spec = None
    out = recurrent_kda_decode(
        qkv,
        gate,
        beta,
        a_log,
        dt_bias,
        pool,
        slots,
        spec_decode=spec,
        gate_transform="bounded",
        kernel_options={"backend": "fused"},
    )
    assert torch.isfinite(out).all()
    assert torch.isfinite(pool).all()
    torch.testing.assert_close(out.double(), expected_out, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(pool.double(), expected_pool, rtol=1e-4, atol=1e-4)


def test_kda_triton_spec_decode_padded_k_and_softplus_tail():
    """Non-power-of-two K/V and softplus negative tail x = -10, A_log = 10 stay accurate in Triton spec decode."""
    qkv, gate, beta, a_log, dt_bias, _, _, _ = _decode_inputs(
        batch=3, heads=2, key_dim=80, value_dim=48, dtype=torch.float32, state_dtype=torch.float32, seed=11
    )
    gate.fill_(-10.0)
    beta.fill_(-100.0)
    a_log.fill_(10.0)
    dt_bias.zero_()
    pool = torch.randn(6, 2, 48, 80, device="cuda", dtype=torch.float32) * 0.2
    cu = _int32([0, 3])
    reads = _int32([1])
    ckpt = _int32([[2, 3, 4]])
    expected_out, expected_pool = _reference_spec_decode(
        qkv, gate, beta, a_log, dt_bias, pool, reads, cu, ckpt, gate_transform="softplus"
    )
    actual_out = recurrent_kda_decode(
        qkv,
        gate,
        beta,
        a_log,
        dt_bias,
        pool,
        reads,
        spec_decode=SpecDecodeCheckpoints(cu, ckpt),
        gate_transform="softplus",
        kernel_options={"backend": "fused"},
    )
    torch.testing.assert_close(actual_out.double(), expected_out, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(pool.double(), expected_pool, rtol=1e-4, atol=1e-4)


@requires_warpdrive
@pytest.mark.parametrize("speculative", [False, True])
def test_kda_warpdrive_mixed_dtypes_and_unaligned_gate(speculative: bool):
    """Warpdrive handles mixed gate/beta dtypes and misaligned vector gate/bias buffers."""
    qkv, _, _, a_log, _, _, _, _ = _decode_inputs(batch=2, heads=2, key_dim=128, value_dim=128, seed=13)
    # Deliberately offset by 1 element so gate/bias break 16-byte alignment (aligned=False).
    gate_storage = torch.randn(1, 2, 2 * 128 + 1, device="cuda", dtype=torch.float32)
    raw_gate = gate_storage[:, :, 1:].view(1, 2, 2, 128)
    raw_beta = torch.randn(1, 2, 2, device="cuda", dtype=torch.float32)
    bias_storage = torch.randn(2 * 128 + 1, device="cuda", dtype=torch.float32) * 0.1
    dt_bias = bias_storage[1:].view(2, 128)
    pool = torch.randn(6, 2, 128, 128, device="cuda", dtype=torch.float32) * 0.1
    if speculative:
        cu, ckpt, reads = _int32([0, 2]), _int32([[2, 3]]), _int32([1])
        expected_out, expected_pool = _reference_spec_decode(
            qkv, raw_gate, raw_beta, a_log, dt_bias, pool, reads, cu, ckpt, gate_transform="bounded"
        )
        spec = SpecDecodeCheckpoints(cu, ckpt)
    else:
        reads, spec = _int32([1, 2]), None
        expected_out, expected_pool = _reference_decode(qkv, raw_gate, raw_beta, a_log, dt_bias, pool, reads, "bounded")
        expected_out, expected_pool = expected_out.double(), expected_pool.double()
    out = recurrent_kda_decode(
        qkv, raw_gate, raw_beta, a_log, dt_bias, pool, reads, spec_decode=spec, kernel_options={"backend": "warpdrive"}
    )
    assert_relative_rms_within(out, expected_out.to(out.dtype), "mixed-dtype output", max_eps=1.0)
    torch.testing.assert_close(pool.double(), expected_pool, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize(
    ("backend", "gate_transform", "state_dtype"),
    [
        pytest.param("warpdrive", "bounded", torch.bfloat16, marks=requires_warpdrive, id="wd-bounded-bf16"),
        pytest.param("warpdrive", "softplus", torch.bfloat16, marks=requires_warpdrive, id="wd-softplus-bf16"),
        pytest.param("fused", "bounded", torch.bfloat16, id="fused-bounded-bf16"),
    ],
)
def test_kda_warpdrive_spec_batch_invariant_across_slabs(backend: str, gate_transform: str, state_dtype: torch.dtype):
    """Speculative KDA output and checkpoint bits stay invariant across slab/schedule thresholds."""
    torch.manual_seed(17)
    heads, dim, width = 8, 128, 5
    big_n = 32  # 32 * 8 = 256 > num_sms -> rows=32 for bf16 warpdrive; singleton uses rows=16
    qkv, gate, beta, a_log, dt_bias, _, _, _ = _decode_inputs(
        batch=big_n * width, heads=heads, key_dim=dim, value_dim=dim, state_dtype=state_dtype, seed=17
    )
    pool_base = torch.randn(big_n * (width + 1) + 2, heads, dim, dim, device="cuda", dtype=state_dtype) * 0.1
    row = big_n // 2
    cu_one = _int32([0, width])
    reads_one = _int32([row + 1])
    ckpt_one = torch.arange(
        big_n + 1 + row * width, big_n + 1 + (row + 1) * width, device="cuda", dtype=torch.int32
    ).view(1, width)
    pool_one = pool_base.clone()
    out_one = recurrent_kda_decode(
        qkv[row * width : (row + 1) * width],
        gate[:, row * width : (row + 1) * width],
        beta[:, row * width : (row + 1) * width],
        a_log,
        dt_bias,
        pool_one,
        reads_one,
        spec_decode=SpecDecodeCheckpoints(cu_one, ckpt_one),
        gate_transform=gate_transform,
        kernel_options={"backend": backend, "batch_invariant": True},
    )

    cu_all = torch.arange(0, big_n * width + 1, width, device="cuda", dtype=torch.int32)
    reads_all = torch.arange(1, big_n + 1, device="cuda", dtype=torch.int32)
    ckpt_all = torch.arange(big_n + 1, big_n + 1 + big_n * width, device="cuda", dtype=torch.int32).view(big_n, width)
    pool_all = pool_base.clone()
    out_all = recurrent_kda_decode(
        qkv,
        gate,
        beta,
        a_log,
        dt_bias,
        pool_all,
        reads_all,
        spec_decode=SpecDecodeCheckpoints(cu_all, ckpt_all),
        gate_transform=gate_transform,
        kernel_options={"backend": backend, "batch_invariant": True},
    )
    assert torch.equal(out_all[:, row * width : (row + 1) * width].view(torch.uint8), out_one.view(torch.uint8))
    for slot in ckpt_one[0].tolist():
        assert torch.equal(pool_all[slot].view(torch.uint8), pool_one[slot].view(torch.uint8))


def test_kda_decode_validates_malformed_operands_raw_and_fake():
    """Malformed operands fail identically through public calls, raw torch.ops, and FakeTensorMode."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    qkv, gate, beta, a_log, dt_bias, _, pool, slots = _decode_inputs(batch=2, heads=1, key_dim=16, value_dim=8)
    out = qkv.new_empty(1, 2, 1, 8)
    bad_out = qkv.new_empty(1, 1, 1, 8)
    cu = _int32([0, 2])
    bad_ckpt = _int32([[1, 2], [3, 4]])  # 2 rows while cu describes 1 sequence
    raw = torch.ops.attn_gym.kda_recurrent_decode_v2

    with pytest.raises(ValueError, match="checkpoint_slots must be int32"):
        raw(qkv, gate, beta, a_log, dt_bias, pool, slots[:1], None, out, -5.0, True, 0.25, False, "fused", cu, bad_ckpt)
    with pytest.raises(ValueError, match="out must have shape"):
        raw(qkv, gate, beta, a_log, dt_bias, pool, slots, None, bad_out, -5.0, True, 0.25, False, "fused", None, None)

    with FakeTensorMode() as mode:
        fqkv, fgate, fbeta, fa, fb, fpool, fslots, fout, fbad_out, fcu, fbad_ckpt = (
            mode.from_tensor(t) for t in (qkv, gate, beta, a_log, dt_bias, pool, slots, out, bad_out, cu, bad_ckpt)
        )
        with pytest.raises(ValueError, match="checkpoint_slots must be int32"):
            raw(
                fqkv,
                fgate,
                fbeta,
                fa,
                fb,
                fpool,
                fslots[:1],
                None,
                fout,
                -5.0,
                True,
                0.25,
                False,
                "fused",
                fcu,
                fbad_ckpt,
            )
        with pytest.raises(ValueError, match="out must have shape"):
            raw(fqkv, fgate, fbeta, fa, fb, fpool, fslots, None, fbad_out, -5.0, True, 0.25, False, "fused", None, None)
        with pytest.raises(ValueError, match="backend"):
            raw(fqkv, fgate, fbeta, fa, fb, fpool, fslots, None, fout, -5.0, True, 0.25, False, "triton", None, None)

    # Malformed spec_decode containers must raise without falling back to ordinary mutation.
    before = pool.clone()
    for bad_spec in ((), SpecDecodeCheckpoints(None, None)):  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="spec_decode"):
            recurrent_kda_decode(qkv, gate, beta, a_log, dt_bias, pool, slots, spec_decode=bad_spec)
    torch.testing.assert_close(pool, before, rtol=0, atol=0)


@requires_warpdrive
@pytest.mark.parametrize(
    ("key_dim", "value_dim", "gate_transform"),
    [
        # Covers k_pad in {64, 128, 256}, masked_k, k_vec_aligned T/F, masked_v, V < 128 / > 128,
        # and both gate transforms without Cartesian duplication.
        (1, 1, "bounded"),
        (64, 300, "softplus"),
        (96, 48, "bounded"),
        (97, 97, "softplus"),
        (192, 96, "bounded"),
        (256, 256, "softplus"),
    ],
)
def test_kda_warpdrive_general_kv_matches_fused(key_dim, value_dim, gate_transform):
    """Warpdrive KDA plain and ragged speculative decode match Triton across general (K, V)."""
    torch.manual_seed(0)
    H = 4
    B = 4
    qkv = torch.randn(B, H * (2 * key_dim + value_dim), device="cuda", dtype=torch.bfloat16)
    gate = torch.randn(1, B, H, key_dim, device="cuda", dtype=torch.bfloat16)
    beta = torch.randn(1, B, H, device="cuda", dtype=torch.bfloat16)
    a_log = torch.empty(H, device="cuda", dtype=torch.float32).uniform_(-1, 1)
    bias = torch.randn(H, key_dim, device="cuda", dtype=torch.float32) * 0.3
    slots = _int32([2, 0, 3, 1])
    has_init = torch.tensor([True, True, False, True], device="cuda", dtype=torch.bool)
    pool_wd = (torch.randn(5, H, value_dim, key_dim, device="cuda") * 0.2).to(torch.bfloat16)
    pool_ref = pool_wd.clone()
    out_wd = recurrent_kda_decode(
        qkv,
        gate,
        beta,
        a_log,
        bias,
        pool_wd,
        slots,
        has_initial_state=has_init,
        gate_transform=gate_transform,
        kernel_options={"backend": "warpdrive"},
    )
    out_ref = recurrent_kda_decode(
        qkv,
        gate,
        beta,
        a_log,
        bias,
        pool_ref,
        slots,
        has_initial_state=has_init,
        gate_transform=gate_transform,
        kernel_options={"backend": "fused"},
    )
    assert_relative_rms_within(out_wd, out_ref, "plain output", max_eps=1.0)
    assert_relative_rms_within(pool_wd, pool_ref, "plain state", max_eps=1.0)
    torch.testing.assert_close(out_wd.float(), out_ref.float(), rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(pool_wd.float(), pool_ref.float(), rtol=3e-2, atol=3e-2)

    cu = _int32([1, 1, 2, 7, 9])
    T = 11
    qkv_s = torch.randn(T, H * (2 * key_dim + value_dim), device="cuda", dtype=torch.bfloat16)
    gate_s = torch.randn(1, T, H, key_dim, device="cuda", dtype=torch.bfloat16)
    beta_s = torch.randn(1, T, H, device="cuda", dtype=torch.bfloat16)
    table = _int32([[4, 5, 6, 7, 8], [9, 10, 11, 12, 13], [14, 15, 0, 16, 17], [18, 19, 0, 0, 0]])
    spec = SpecDecodeCheckpoints(cu, table)
    pool_wd = (torch.randn(22, H, value_dim, key_dim, device="cuda") * 0.2).to(torch.bfloat16)
    pool_ref = pool_wd.clone()
    out_wd = recurrent_kda_decode(
        qkv_s,
        gate_s,
        beta_s,
        a_log,
        bias,
        pool_wd,
        slots,
        spec_decode=spec,
        gate_transform=gate_transform,
        kernel_options={"backend": "warpdrive"},
    )
    out_ref = recurrent_kda_decode(
        qkv_s,
        gate_s,
        beta_s,
        a_log,
        bias,
        pool_ref,
        slots,
        spec_decode=spec,
        gate_transform=gate_transform,
        kernel_options={"backend": "fused"},
    )
    assert_relative_rms_within(out_wd, out_ref, "spec output", max_eps=1.0)
    assert_relative_rms_within(pool_wd, pool_ref, "spec state", max_eps=1.0)
    torch.testing.assert_close(out_wd.float(), out_ref.float(), rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(pool_wd.float(), pool_ref.float(), rtol=3e-2, atol=3e-2)
    assert torch.count_nonzero(out_wd[0, 0]) == 0
    assert torch.count_nonzero(out_wd[0, 9:]) == 0


@requires_warpdrive
@pytest.mark.parametrize(("key_dim", "speculative"), [(96, True), (97, False), (192, False)])
def test_kda_warpdrive_padded_k_extreme_a_log_does_not_nan(key_dim: int, speculative: bool):
    """Warpdrive padded-K vector gate matches reference without NaNs when exp(A_log) overflows."""
    torch.manual_seed(0)
    H, V = 4, 64
    qkv = torch.randn(2, H * (2 * key_dim + V), device="cuda", dtype=torch.bfloat16)
    gate = torch.full((1, 2, H, key_dim), -10.0, device="cuda", dtype=torch.bfloat16)
    beta = torch.zeros(1, 2, H, device="cuda", dtype=torch.bfloat16)
    a_log = torch.full((H,), 89.0, device="cuda", dtype=torch.float32)
    bias = torch.zeros(H, key_dim, device="cuda", dtype=torch.float32)
    pool = torch.randn(4, H, V, key_dim, device="cuda", dtype=torch.float32)
    pool_ref = pool.clone()
    slots = _int32([1]) if speculative else _int32([1, 2])
    spec = SpecDecodeCheckpoints(_int32([0, 2]), _int32([[2, 3]])) if speculative else None
    out = recurrent_kda_decode(
        qkv,
        gate,
        beta,
        a_log,
        bias,
        pool,
        slots,
        spec_decode=spec,
        gate_transform="bounded",
        kernel_options={"backend": "warpdrive"},
    )
    out_ref = recurrent_kda_decode(
        qkv,
        gate,
        beta,
        a_log,
        bias,
        pool_ref,
        slots,
        spec_decode=spec,
        gate_transform="bounded",
        kernel_options={"backend": "fused"},
    )
    assert torch.isfinite(out).all() and torch.isfinite(pool).all()
    torch.testing.assert_close(out.float(), out_ref.float(), rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(pool, pool_ref, rtol=1e-2, atol=1e-2)
