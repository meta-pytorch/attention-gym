"""Correctness, registration, and capture tests for fused raw-ABI GDN decode."""

import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("triton")

from attn_gym.linear import recurrent_gdn, recurrent_gdn_decode
from attn_gym.linear._delta_rule.decode import _decode_launch_config
from attn_gym.linear._delta_rule.recurrent import GateKind
from attn_gym.linear.gdn.ops import recurrent_decode_op
from attn_gym.testing import strided_state_pool

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="recurrent_gdn_decode requires CUDA"
)


@pytest.mark.parametrize(
    ("value_dim", "sequence_heads", "major", "gate_kind", "expected"),
    [
        (32, 128, 8, GateKind.SCALAR, (8, 4)),
        (128, 8, 9, GateKind.SCALAR, (8, 2)),
        (128, 96, 9, GateKind.SCALAR, (8, 1)),
        (128, 104, 9, GateKind.SCALAR, (16, 1)),
        (128, 224, 9, GateKind.VECTOR, (8, 1)),
        (128, 232, 9, GateKind.VECTOR, (16, 1)),
        (128, 32, 10, GateKind.SCALAR, (8, 4)),
        (128, 34, 10, GateKind.SCALAR, (8, 2)),
        (128, 128, 10, GateKind.SCALAR, (8, 2)),
        (128, 130, 10, GateKind.SCALAR, (8, 1)),
        (128, 96, 8, GateKind.SCALAR, (16, 1)),
    ],
)
def test_decode_launch_config(
    value_dim: int,
    sequence_heads: int,
    major: int,
    gate_kind: GateKind,
    expected: tuple[int, int],
):
    assert _decode_launch_config(
        sequence_heads, 1, 128, value_dim, torch.bfloat16, torch.float32, (major, 0), gate_kind
    ) == (*expected, False)


@pytest.mark.parametrize(
    ("batch", "heads", "minor", "qkv_dtype", "state_dtype", "gate_kind", "expected"),
    [
        (32, 32, 3, torch.bfloat16, torch.bfloat16, GateKind.SCALAR, (8, 1, False)),
        (33, 32, 3, torch.bfloat16, torch.bfloat16, GateKind.SCALAR, (16, 1, True)),
        (33, 32, 0, torch.bfloat16, torch.bfloat16, GateKind.SCALAR, (16, 1, False)),
        (33, 32, 3, torch.bfloat16, torch.float32, GateKind.SCALAR, (16, 1, False)),
        (33, 32, 3, torch.float16, torch.bfloat16, GateKind.SCALAR, (16, 1, False)),
        (33, 32, 3, torch.bfloat16, torch.bfloat16, GateKind.VECTOR, (16, 1, False)),
        (256, 8, 3, torch.bfloat16, torch.bfloat16, GateKind.SCALAR, (8, 1, False)),
        (257, 8, 3, torch.bfloat16, torch.bfloat16, GateKind.SCALAR, (16, 1, True)),
    ],
)
def test_blackwell_late_query_dispatch(
    batch: int,
    heads: int,
    minor: int,
    qkv_dtype: torch.dtype,
    state_dtype: torch.dtype,
    gate_kind: GateKind,
    expected: tuple[int, int, bool],
):
    assert (
        _decode_launch_config(
            batch, heads, 128, 128, qkv_dtype, state_dtype, (10, minor), gate_kind
        )
        == expected
    )


def make_decode_inputs(
    *,
    batch: int = 3,
    heads: int = 4,
    key_heads: int | None = None,
    key_dim: int = 32,
    value_dim: int = 24,
    num_slots: int = 6,
    dtype: torch.dtype = torch.float32,
    state_dtype: torch.dtype = torch.float32,
    seed: int = 0,
) -> dict[str, torch.Tensor]:
    """Create raw decode operands; ``key_heads`` enables grouped heads."""
    torch.manual_seed(seed)
    key_heads = key_heads or heads
    q = torch.randn(batch, key_heads, key_dim, device="cuda", dtype=dtype)
    k = torch.randn_like(q)
    v = torch.randn(batch, heads, value_dim, device="cuda", dtype=dtype)
    _storage, pool = strided_state_pool(num_slots, heads, key_dim, value_dim, dtype=state_dtype)
    return {
        "packed_qkv": torch.cat((q.flatten(1), k.flatten(1), v.flatten(1)), dim=1),
        "raw_gate": torch.randn(1, batch, heads, device="cuda", dtype=dtype),
        "raw_beta": torch.randn(1, batch, heads, device="cuda", dtype=dtype),
        "A_log": 0.1 * torch.randn(heads, device="cuda", dtype=torch.float32),
        "dt_bias": 0.1 * torch.randn(heads, device="cuda", dtype=torch.float32),
        "state_cache": pool,
        "state_indices": torch.tensor([5, 1, 3], device="cuda", dtype=torch.int32)[:batch],
        "_storage": _storage,
    }


def cooked_operands(inputs: dict[str, torch.Tensor]) -> tuple[torch.Tensor, ...]:
    """Recover token-major operands with the decode preprocessing applied in FP32."""
    pool = inputs["state_cache"]
    heads, value_dim, key_dim = pool.shape[1:]
    packed = inputs["packed_qkv"].float()
    qk_channels = packed.shape[1] - heads * value_dim
    key_heads = qk_channels // (2 * key_dim)
    q, k, v = packed.split((key_heads * key_dim, key_heads * key_dim, heads * value_dim), dim=1)
    q = q.view(-1, key_heads, key_dim)
    k = k.view(-1, key_heads, key_dim)
    v = v.view(-1, heads, value_dim)
    q = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6)
    k = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)
    gate = -inputs["A_log"].exp() * F.softplus(inputs["raw_gate"][0].float() + inputs["dt_bias"])
    beta = torch.sigmoid(inputs["raw_beta"][0].float())
    return q, k, v, gate, beta


def reference_decode(
    inputs: dict[str, torch.Tensor], scale: float | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Advance a cloned pool through the eager reference, gathering active slots."""
    q, k, v, gate, beta = cooked_operands(inputs)
    pool = inputs["state_cache"].clone()
    slots = inputs["state_indices"]
    heads = pool.shape[1]
    key_heads = q.shape[1]
    if key_heads != heads:
        q, k = (t.repeat_interleave(heads // key_heads, dim=1) for t in (q, k))
    output = torch.zeros(v.shape, device="cuda", dtype=torch.float32)
    for row, slot in enumerate(slots.tolist()):
        if slot <= 0:
            continue
        state = pool[slot].unsqueeze(0).float()
        row_output, final_state = recurrent_gdn(
            q[row : row + 1, None],
            k[row : row + 1, None],
            v[row : row + 1, None],
            gate[row : row + 1, None],
            beta[row : row + 1, None],
            state,
            output_final_state=True,
            scale=pool.shape[-1] ** -0.5 if scale is None else scale,
            impl="reference",
        )
        output[row] = row_output[0, 0]
        pool[slot] = final_state[0]
    return output, pool


@pytest.mark.parametrize("scale", [None, 0.25])
@pytest.mark.parametrize("key_heads", [None, 2])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    ("state_dtype", "steps"),
    [(torch.float32, 1), (torch.bfloat16, 4)],
)
def test_decode_matches_reference(
    key_heads: int | None,
    dtype: torch.dtype,
    state_dtype: torch.dtype,
    steps: int,
    scale: float | None,
):
    inputs = make_decode_inputs(key_heads=key_heads, dtype=dtype, state_dtype=state_dtype)
    expected_inputs = dict(inputs)
    expected_inputs["state_cache"] = inputs["state_cache"].clone()

    for _ in range(steps):
        expected_output, expected_pool = reference_decode(expected_inputs, scale)
        output = recurrent_gdn_decode(
            inputs["packed_qkv"],
            inputs["raw_gate"],
            inputs["raw_beta"],
            inputs["A_log"],
            inputs["dt_bias"],
            inputs["state_cache"],
            inputs["state_indices"],
            scale=scale,
        )
        tolerance = 1e-5 if dtype is torch.float32 else 3e-2
        assert output.dtype == dtype and output.shape[0] == 1
        torch.testing.assert_close(
            output[0].float(), expected_output, rtol=tolerance, atol=tolerance
        )
        state_tolerance = 1e-5 if state_dtype is torch.float32 else 3e-2
        torch.testing.assert_close(
            inputs["state_cache"],
            expected_pool,
            rtol=state_tolerance,
            atol=state_tolerance,
        )
        expected_inputs["state_cache"] = expected_pool


@pytest.mark.parametrize(("major", "heads"), [(9, 8), (10, 16)])
def test_tuned_decode_schedule_matches_reference(major: int, heads: int):
    if torch.cuda.get_device_capability()[0] != major:
        pytest.skip(f"SM{major} decode schedule")
    inputs = make_decode_inputs(
        batch=1,
        heads=heads,
        key_dim=128,
        value_dim=128,
        dtype=torch.bfloat16,
    )
    inputs["state_indices"] = torch.tensor([1], device="cuda", dtype=torch.int32)
    expected_output, expected_pool = reference_decode(inputs)

    output = recurrent_gdn_decode(
        inputs["packed_qkv"],
        inputs["raw_gate"],
        inputs["raw_beta"],
        inputs["A_log"],
        inputs["dt_bias"],
        inputs["state_cache"],
        inputs["state_indices"],
    )

    torch.testing.assert_close(output[0].float(), expected_output, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(inputs["state_cache"], expected_pool, rtol=1e-5, atol=1e-5)


def test_blackwell_bf16_decode_reuses_kernels_across_batches(triton_compiles):
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("Blackwell-specific decode schedule")
    inputs = make_decode_inputs(
        batch=48,
        heads=32,
        key_heads=16,
        key_dim=128,
        value_dim=128,
        num_slots=49,
        dtype=torch.bfloat16,
        state_dtype=torch.bfloat16,
    )
    inputs["state_indices"] = torch.arange(1, 49, device="cuda", dtype=torch.int32)
    pool = inputs["state_cache"]
    initial = pool.clone()
    expected, expected_pool = reference_decode(inputs)
    for batch in (1, 16, 31, 32, 33, 47, 48):
        pool.copy_(initial)
        output = recurrent_gdn_decode(
            inputs["packed_qkv"][:batch],
            inputs["raw_gate"][:, :batch],
            inputs["raw_beta"][:, :batch],
            inputs["A_log"],
            inputs["dt_bias"],
            pool,
            inputs["state_indices"][:batch],
        )
        torch.testing.assert_close(output[0].float(), expected[:batch], rtol=3e-2, atol=3e-2)
        torch.testing.assert_close(
            pool[1 : batch + 1], expected_pool[1 : batch + 1], rtol=3e-2, atol=3e-2
        )

    # One binary for each existing (BV, warps): (8, 4), (8, 1), and (16, 1), not per batch.
    assert triton_compiles["_recurrent_delta_rule_decode_kernel"] == 3


def test_decode_readout_uses_unrounded_state():
    inputs = make_decode_inputs(
        batch=33,
        heads=32,
        key_heads=16,
        key_dim=128,
        value_dim=128,
        num_slots=3,
        dtype=torch.bfloat16,
        state_dtype=torch.bfloat16,
    )
    # One fresh slot, all other rows padding. Each head's Q, K and V is the first basis vector.
    slots = torch.zeros(33, dtype=torch.int32, device="cuda")
    slots[0] = 1
    inputs["packed_qkv"][0].zero_()
    inputs["packed_qkv"][0, ::128] = 1
    inputs["raw_beta"][:, 0] = 3
    pool = inputs["state_cache"]
    expected_pool = pool.clone()
    expected_pool[1].zero_()
    expected_pool[1, :, 0, 0] = 0.953125  # BF16(sigmoid(3) / sqrt(1 + 1e-6))
    pool[1].fill_(float("nan"))

    output = recurrent_gdn_decode(
        inputs["packed_qkv"],
        inputs["raw_gate"],
        inputs["raw_beta"],
        inputs["A_log"],
        inputs["dt_bias"],
        pool,
        slots,
        has_initial_state=torch.zeros_like(slots, dtype=torch.bool),
    )
    expected = torch.zeros_like(output)
    # BF16(sigmoid(3) / ((1 + 1e-6) * sqrt(128))); using the rounded cache gives 0.08447265625.
    expected[0, 0, :, 0] = 0.083984375
    torch.testing.assert_close(output, expected, rtol=0, atol=0)
    torch.testing.assert_close(pool, expected_pool, rtol=0, atol=0)


def test_decode_padding_and_fresh_slots():
    """Nonpositive slots produce zero output; fresh slots start from zero and overwrite."""
    inputs = make_decode_inputs()
    inputs["state_indices"] = torch.tensor([0, 2, 4], device="cuda", dtype=torch.int32)
    has_initial_state = torch.tensor([True, False, True], device="cuda")
    original_pool = inputs["state_cache"].clone()
    zeroed = dict(inputs)
    zeroed["state_cache"] = inputs["state_cache"].clone()
    zeroed["state_cache"][2] = 0.0
    expected_output, expected_pool = reference_decode(zeroed)

    output = recurrent_gdn_decode(
        inputs["packed_qkv"],
        inputs["raw_gate"],
        inputs["raw_beta"],
        inputs["A_log"],
        inputs["dt_bias"],
        inputs["state_cache"],
        inputs["state_indices"],
        has_initial_state=has_initial_state,
    )

    torch.testing.assert_close(output[0, 0], torch.zeros_like(output[0, 0]), rtol=0, atol=0)
    torch.testing.assert_close(output[0].float(), expected_output, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(inputs["state_cache"][2], expected_pool[2], rtol=1e-5, atol=1e-5)
    preserved = [0, 1, 3, 5]
    torch.testing.assert_close(
        inputs["state_cache"][preserved], original_pool[preserved], rtol=0, atol=0
    )


def test_decode_out_buffer_contract():
    inputs = make_decode_inputs()
    heads, value_dim = inputs["state_cache"].shape[1:3]
    out = torch.empty(1, 3, heads, value_dim, device="cuda")
    returned = recurrent_gdn_decode(
        inputs["packed_qkv"],
        inputs["raw_gate"],
        inputs["raw_beta"],
        inputs["A_log"],
        inputs["dt_bias"],
        inputs["state_cache"],
        inputs["state_indices"],
        out=out,
    )
    assert returned is out

    with pytest.raises(ValueError, match="must not alias"):
        recurrent_gdn_decode(
            inputs["packed_qkv"],
            inputs["raw_gate"],
            inputs["raw_beta"],
            inputs["A_log"],
            inputs["dt_bias"],
            inputs["state_cache"],
            inputs["state_indices"],
            # Slice the pool's backing storage; flattening the strided view would copy.
            out=inputs["_storage"].flatten()[: out.numel()].view_as(out),
        )


def test_decode_rejects_bad_inputs():
    inputs = make_decode_inputs()
    with pytest.raises(ValueError, match="positive divisor"):
        recurrent_gdn_decode(
            inputs["packed_qkv"][:, :-1],
            inputs["raw_gate"],
            inputs["raw_beta"],
            inputs["A_log"],
            inputs["dt_bias"],
            inputs["state_cache"],
            inputs["state_indices"],
        )
    with pytest.raises(RuntimeError, match="inference-only"):
        recurrent_gdn_decode(
            inputs["packed_qkv"].clone().requires_grad_(),
            inputs["raw_gate"],
            inputs["raw_beta"],
            inputs["A_log"],
            inputs["dt_bias"],
            inputs["state_cache"],
            inputs["state_indices"],
        )


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_decode_custom_op_registration(state_dtype: torch.dtype):
    inputs = make_decode_inputs(
        batch=1,
        heads=1,
        key_dim=16,
        value_dim=8,
        num_slots=3,
        state_dtype=state_dtype,
    )
    inputs["state_indices"] = torch.tensor([1], device="cuda", dtype=torch.int32)
    out = inputs["packed_qkv"].new_empty(1, 1, 1, 8)
    torch.library.opcheck(
        recurrent_decode_op,
        (
            inputs["packed_qkv"],
            inputs["raw_gate"],
            inputs["raw_beta"],
            inputs["A_log"],
            inputs["dt_bias"],
            inputs["state_cache"],
            inputs["state_indices"],
            None,
            out,
            0.25,
        ),
    )


@pytest.mark.parametrize(
    "decode_kwargs",
    [
        pytest.param({}, id="generic"),
        pytest.param(
            {
                "batch": 1,
                "heads": 16,
                "key_dim": 128,
                "value_dim": 128,
                "dtype": torch.bfloat16,
            },
            id="blackwell",
        ),
    ],
)
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_decode_fullgraph_and_cuda_graph(
    decode_kwargs: dict[str, object], state_dtype: torch.dtype
):
    """The decode op compiles fullgraph and replays under CUDA graph capture."""
    if decode_kwargs and torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("Blackwell-specific decode schedule")
    inputs = make_decode_inputs(**decode_kwargs, state_dtype=state_dtype)
    initial_pool = inputs["state_cache"].clone()
    args = (
        inputs["packed_qkv"],
        inputs["raw_gate"],
        inputs["raw_beta"],
        inputs["A_log"],
        inputs["dt_bias"],
    )
    slots = inputs["state_indices"]

    def run(pool: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
        return recurrent_gdn_decode(*args, pool, slots, out=out)

    with torch.no_grad():
        eager_pool = inputs["state_cache"]
        expected = run(eager_pool)

        heads, value_dim, key_dim = inputs["state_cache"].shape[1:]
        _compiled_storage, compiled_pool = strided_state_pool(
            6, heads, key_dim, value_dim, dtype=state_dtype
        )
        compiled_pool.copy_(initial_pool)
        compiled = torch.compile(recurrent_gdn_decode, fullgraph=True)
        compiled_out = torch.empty_like(expected)
        actual = compiled(*args, compiled_pool, slots, out=compiled_out)
        assert actual is compiled_out
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(compiled_pool, eager_pool, rtol=0, atol=0)

        _graph_storage, graph_pool = strided_state_pool(
            6, heads, key_dim, value_dim, dtype=state_dtype
        )
        graph_pool.copy_(initial_pool)
        out = torch.empty_like(expected)
        run(graph_pool, out=out)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run(graph_pool, out=out)
        # Reset to the pre-decode snapshot so replay reproduces the eager call.
        graph_pool.copy_(initial_pool)
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
        torch.testing.assert_close(graph_pool, eager_pool, rtol=0, atol=0)
