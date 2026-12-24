"""Correctness, registration, and capture tests for fused raw-ABI GDN decode."""

from itertools import pairwise

import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("triton")

from attn_gym.linear import SpecDecodeCheckpoints, recurrent_gdn, recurrent_gdn_decode
from attn_gym.linear._delta_rule import decode as decode_mod
from attn_gym.linear._delta_rule.decode import DecodeLaunch, _decode_launch_config, _spec_decode_launch_config
from attn_gym.linear._delta_rule.recurrent import GateKind
from attn_gym.linear.gdn.ops import recurrent_decode_op, recurrent_spec_decode_op
from attn_gym.testing import strided_state_pool
from attn_gym.testing.kda import assert_relative_rms_within

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="recurrent_gdn_decode requires CUDA")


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


def reference_decode(inputs: dict[str, torch.Tensor], scale: float | None = None) -> tuple[torch.Tensor, torch.Tensor]:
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
@pytest.mark.parametrize("batch_invariant", [False, True])
def test_decode_matches_reference(
    batch_invariant: bool,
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
            kernel_options={"batch_invariant": batch_invariant},
        )
        tolerance = 1e-5 if dtype is torch.float32 else 3e-2
        assert output.dtype == dtype and output.shape[0] == 1
        torch.testing.assert_close(output[0].float(), expected_output, rtol=tolerance, atol=tolerance)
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
    capability = torch.cuda.get_device_capability()
    configs = set()
    for batch in (1, 16, 31, 32, 33, 47, 48):
        configs.add(
            _decode_launch_config(
                batch, 32, 128, 128, torch.bfloat16, torch.bfloat16, capability, GateKind.SCALAR, supports_maxnreg=True
            )
        )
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
        torch.testing.assert_close(pool[1 : batch + 1], expected_pool[1 : batch + 1], rtol=3e-2, atol=3e-2)

    # One binary per launch configuration, not per batch.
    assert triton_compiles["_recurrent_delta_rule_decode_kernel"] == len(configs)


@pytest.mark.parametrize("value_dim", [128, 96, 48])
def test_decode_bv16_value_tiles_4_matches_reference(monkeypatch, value_dim):
    """Exercise BV=16, V_TILES=4 (64 value rows/program) on full and masked tail dims."""
    inputs = make_decode_inputs(
        batch=8,
        heads=16,
        key_heads=8,
        key_dim=128,
        value_dim=value_dim,
        num_slots=9,
        dtype=torch.bfloat16,
        state_dtype=torch.bfloat16,
    )
    inputs["state_indices"] = torch.arange(1, 9, device="cuda", dtype=torch.int32)
    expected, expected_pool = reference_decode(inputs)
    calls = []

    def forced_launch(*args, **kwargs):
        calls.append(1)
        return DecodeLaunch(16, 1, value_tiles=4)

    monkeypatch.setattr(decode_mod, "_decode_launch_config", forced_launch)
    pool = inputs["state_cache"]
    output = recurrent_gdn_decode(
        inputs["packed_qkv"],
        inputs["raw_gate"],
        inputs["raw_beta"],
        inputs["A_log"],
        inputs["dt_bias"],
        pool,
        inputs["state_indices"],
    )
    assert calls
    torch.testing.assert_close(pool[0], expected_pool[0], rtol=0, atol=0)
    torch.testing.assert_close(output[0].float(), expected, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(pool[1:], expected_pool[1:], rtol=3e-2, atol=3e-2)
    # Allow one BF16 epsilon for rounding the FP32 readout and state update.
    assert_relative_rms_within(output[0], expected, "output", max_eps=1.0)
    assert_relative_rms_within(pool[1:], expected_pool[1:], "updated state", max_eps=1.0)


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


@pytest.mark.parametrize(
    "decode_kwargs",
    [
        pytest.param({}, id="generic"),
        # Pipelined value tiles on B200/GB200.
        pytest.param(
            {
                "heads": 192,
                "key_heads": 96,
                "key_dim": 128,
                "value_dim": 128,
                "dtype": torch.bfloat16,
                "state_dtype": torch.bfloat16,
            },
            id="bf16-128",
        ),
    ],
)
@pytest.mark.parametrize("batch_invariant", [False, True])
def test_decode_padding_and_fresh_slots(batch_invariant: bool, decode_kwargs: dict[str, object]):
    """Nonpositive slots produce zero output; fresh slots start from zero and overwrite."""
    inputs = make_decode_inputs(**decode_kwargs)
    tolerance = 1e-5 if inputs["state_cache"].dtype is torch.float32 else 2e-2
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
        kernel_options={"batch_invariant": batch_invariant},
    )

    torch.testing.assert_close(output[0, 0], torch.zeros_like(output[0, 0]), rtol=0, atol=0)
    torch.testing.assert_close(output[0].float(), expected_output, rtol=tolerance, atol=tolerance)
    torch.testing.assert_close(inputs["state_cache"][2], expected_pool[2], rtol=tolerance, atol=tolerance)
    torch.testing.assert_close(inputs["state_cache"][4], expected_pool[4], rtol=tolerance, atol=tolerance)
    preserved = [0, 1, 3, 5]
    torch.testing.assert_close(inputs["state_cache"][preserved], original_pool[preserved], rtol=0, atol=0)


def test_decode_accepts_out_beside_a_padded_state_pool_in_one_buffer():
    """Only shared bytes alias: a pool with padded slots and the output may come from one allocation."""
    inputs = make_decode_inputs()
    del inputs["_storage"]
    state = inputs["state_cache"]
    slots, heads, value_dim, key_dim = state.shape
    batch, stride = inputs["packed_qkv"].shape[0], heads * value_dim * key_dim + 16
    expected_pool = state.clone()
    expected = recurrent_gdn_decode(**{**inputs, "state_cache": expected_pool})

    buffer = state.new_zeros(slots * stride + expected.numel())
    pool = buffer.as_strided(state.shape, (stride, value_dim * key_dim, key_dim, 1)).copy_(state)
    out = buffer[slots * stride :].view(1, batch, heads, value_dim)
    recurrent_gdn_decode(**{**inputs, "state_cache": pool}, out=out)
    assert torch.equal(out, expected)
    assert torch.equal(pool, expected_pool)

    last_state = slots * stride - 17  # The pool's last element: 16 elements of padding follow it.
    crossing = buffer[last_state : last_state + out.numel()].view_as(out)
    with pytest.raises(ValueError, match="out must not alias"):
        recurrent_gdn_decode(**{**inputs, "state_cache": pool}, out=crossing)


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
        pytest.param(
            {
                "batch": 3,
                "heads": 192,
                "key_heads": 96,
                "key_dim": 128,
                "value_dim": 128,
                "dtype": torch.bfloat16,
            },
            id="blackwell-pipelined",
        ),
    ],
)
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_decode_fullgraph_and_cuda_graph(decode_kwargs: dict[str, object], state_dtype: torch.dtype):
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
        _compiled_storage, compiled_pool = strided_state_pool(6, heads, key_dim, value_dim, dtype=state_dtype)
        compiled_pool.copy_(initial_pool)
        compiled = torch.compile(recurrent_gdn_decode, fullgraph=True)
        compiled_out = torch.empty_like(expected)
        actual = compiled(*args, compiled_pool, slots, out=compiled_out)
        assert actual is compiled_out
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(compiled_pool, eager_pool, rtol=0, atol=0)

        _graph_storage, graph_pool = strided_state_pool(6, heads, key_dim, value_dim, dtype=state_dtype)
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


def int32(values) -> torch.Tensor:
    return torch.tensor(values, device="cuda", dtype=torch.int32)


def read_slots(table: torch.Tensor, accepted: torch.Tensor) -> torch.Tensor:
    """Gather each row's read slot as a vLLM-style caller does once per step.

    An accepted count outside the table selects no slot, so that row is padding.
    """
    column = (accepted.long() - 1).clamp(0, table.shape[1] - 1)
    slots = table.gather(1, column[:, None])[:, 0]
    return torch.where((accepted >= 1) & (accepted <= table.shape[1]), slots, 0).int()


def run_spec_decode(inputs, slots, table, cu_seqlens, **kwargs) -> torch.Tensor:
    return recurrent_gdn_decode(
        inputs["packed_qkv"],
        inputs["raw_gate"],
        inputs["raw_beta"],
        inputs["A_log"],
        inputs["dt_bias"],
        inputs["state_cache"],
        slots,
        spec_decode=SpecDecodeCheckpoints(cu_seqlens, table),
        **kwargs,
    )


def reference_spec_decode(inputs, slots, table, cu_seqlens, *, batch_invariant):
    """Run ordinary decode per token in FP32 and save each prefix state to its table column.

    Null read slots make the row padding, and tokens past the table's last column save nothing.
    """
    pool = inputs["state_cache"].clone()
    heads, value_dim = pool.shape[1:3]
    output = inputs["packed_qkv"].new_zeros(inputs["packed_qkv"].shape[0], heads, value_dim)
    width = table.shape[1]
    for sequence, (start, end) in enumerate(pairwise(cu_seqlens.tolist())):
        slot = int(slots[sequence])
        if slot <= 0:
            continue
        working = pool.new_zeros((2, *pool.shape[1:]), dtype=torch.float32)
        working[1] = pool[slot]
        for column, token in enumerate(range(start, end)):
            output[token] = recurrent_gdn_decode(
                inputs["packed_qkv"][token : token + 1],
                inputs["raw_gate"][:, token : token + 1],
                inputs["raw_beta"][:, token : token + 1],
                inputs["A_log"],
                inputs["dt_bias"],
                working,
                int32([1]),
                kernel_options={"batch_invariant": batch_invariant},
            )[0, 0]
            if column < width and table[sequence, column] > 0:
                pool[table[sequence, column]] = working[1]
    return output, pool


@pytest.mark.parametrize(
    ("value_dim", "sequence_heads", "width", "qkv_dtype", "capability", "expected"),
    [
        (128, 1, 1, torch.bfloat16, (10, 0), (4, 1)),
        (128, 16, 1, torch.bfloat16, (10, 0), (4, 1)),
        (128, 16, 2, torch.bfloat16, (10, 0), (2, 1)),
        (128, 16, 8, torch.bfloat16, (10, 0), (2, 1)),
        (128, 17, 2, torch.bfloat16, (10, 0), (4, 1)),
        (128, 127, 8, torch.bfloat16, (10, 0), (4, 1)),
        (128, 128, 8, torch.bfloat16, (10, 0), (8, 1)),
        (128, 512, 1, torch.bfloat16, (10, 0), (4, 1)),
        (128, 1024, 1, torch.bfloat16, (10, 0), (8, 1)),
        # Only B200 (SM100) BF16 K = V = 128 was measured; the rest keeps the generic tiles.
        (128, 1024, 4, torch.bfloat16, (10, 3), (16, 1)),
        (128, 16, 32, torch.float16, (10, 0), (16, 1)),
        (24, 8, 32, torch.bfloat16, (10, 0), (8, 4)),
    ],
)
def test_spec_decode_launch_config(value_dim, sequence_heads, width, qkv_dtype, capability, expected):
    config = _spec_decode_launch_config(sequence_heads, 1, value_dim, value_dim, width, qkv_dtype, capability)
    assert config == expected


@pytest.mark.parametrize(
    ("key_heads", "offsets", "accepted"),
    [
        pytest.param(None, (0, 4, 7), (1, 1), id="first-column"),
        pytest.param(None, (0, 4, 7), (3, 2), id="accepted-prefix"),
        pytest.param(2, (1, 4, 6), (4, 2), id="grouped-heads-padded"),
        pytest.param(None, (2, 2, 2), (1, 1), id="all-padding"),
        # Sequence 0 runs past the table: column 4 would be sequence 1's first slot.
        pytest.param(None, (0, 6, 8), (2, 1), id="past-table"),
        pytest.param(None, (0, 4, 7), (0, 5), id="accepted-out-of-range"),
    ],
)
@pytest.mark.parametrize(
    ("dtype", "state_dtype"),
    [
        (torch.float32, torch.float32),
        (torch.bfloat16, torch.float32),
        (torch.float16, torch.float32),
        (torch.bfloat16, torch.bfloat16),
    ],
)
@pytest.mark.parametrize("batch_invariant", [False, True])
def test_spec_decode_matches_token_reference(key_heads, offsets, accepted, dtype, state_dtype, batch_invariant):
    """Each sequence resumes its read slot and saves every prefix; others are zero."""
    inputs = make_decode_inputs(
        batch=8, key_heads=key_heads, num_slots=10, dtype=dtype, state_dtype=state_dtype, seed=11
    )
    # Strided table whose row stride is twice its width, so reading past a row hits the next.
    table = int32([[9, 0, 8, 0, 7, 0, 6, 0], [5, 0, 4, 0, 3, 0, 2, 0]])[:, ::2]
    cu_seqlens = int32(offsets)
    slots = read_slots(table, int32(accepted))
    expected_output, expected_pool = reference_spec_decode(
        inputs, slots, table, cu_seqlens, batch_invariant=batch_invariant
    )
    out = torch.full_like(expected_output[None], float("nan"))

    options = {"batch_invariant": batch_invariant}
    assert run_spec_decode(inputs, slots, table, cu_seqlens, out=out, kernel_options=options) is out

    # The kernel keeps state in registers across tokens while the oracle launches once per
    # token, so FP32 checkpoints can differ by a few ULPs; BF16 checkpoints round once each.
    torch.testing.assert_close(out[0], expected_output, rtol=1e-5, atol=1e-6)
    pool_tolerance = {"rtol": 1e-5, "atol": 5e-7} if state_dtype is torch.float32 else {}
    torch.testing.assert_close(inputs["state_cache"], expected_pool, **pool_tolerance)


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_spec_decode_batch_invariant(state_dtype: torch.dtype):
    """Verify every prefix alone and with ragged neighbors, padding and a wider slot table."""
    inputs = make_decode_inputs(
        batch=9, key_heads=2, key_dim=128, value_dim=128, num_slots=9, state_dtype=state_dtype, seed=17
    )
    single = {
        **inputs,
        "packed_qkv": inputs["packed_qkv"][3:6],
        "raw_gate": inputs["raw_gate"][:, 3:6],
        "raw_beta": inputs["raw_beta"][:, 3:6],
        "state_cache": inputs["state_cache"].clone(),
    }
    options = {"batch_invariant": True}
    alone = run_spec_decode(single, int32([1]), int32([[2, 3, 4]]), int32([0, 3]), kernel_options=options)
    table = int32([[5, 6, 0, 0, 0], [2, 3, 4, 0, 0], [7, 0, 0, 0, 0], [8, 0, 0, 0, 0]])
    batched = run_spec_decode(inputs, int32([5, 1, 7, 0]), table, int32([1, 3, 6, 7, 8]), kernel_options=options)
    assert torch.equal(batched[:, 3:6].view(torch.uint8), alone.view(torch.uint8))
    assert torch.equal(inputs["state_cache"][2:5].view(torch.uint8), single["state_cache"][2:5].view(torch.uint8))


@pytest.mark.parametrize("batch_invariant", [False, True])
def test_spec_decode_branches_from_slot_outside_table(batch_invariant: bool):
    """The read slot need not be in the checkpoint table, and the pool slot it names is kept."""
    inputs = make_decode_inputs(batch=5, num_slots=10, seed=13)
    table = int32([[2, 3, 4], [6, 7, 8]])
    cu_seqlens, slots = int32([0, 3, 5]), int32([9, 6])
    expected_output, expected_pool = reference_spec_decode(
        inputs, slots, table, cu_seqlens, batch_invariant=batch_invariant
    )
    original_branch = inputs["state_cache"][9].clone()

    out = run_spec_decode(inputs, slots, table, cu_seqlens, kernel_options={"batch_invariant": batch_invariant})

    torch.testing.assert_close(out[0], expected_output, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(inputs["state_cache"], expected_pool, rtol=1e-5, atol=5e-7)
    torch.testing.assert_close(inputs["state_cache"][9], original_branch, rtol=0, atol=0)


def test_spec_decode_reuses_kernels_across_batches_and_widths(triton_compiles):
    """Token, sequence and table-width counts and table strides stay runtime values."""
    inputs = make_decode_inputs(
        batch=514,
        heads=4,
        key_heads=2,
        key_dim=128,
        value_dim=128,
        num_slots=513,
        dtype=torch.bfloat16,
    )
    storage = torch.arange(1, 513, device="cuda", dtype=torch.int32)
    strided_2 = torch.zeros(512, 2, device="cuda", dtype=torch.int32)
    strided_2[:, 0] = storage
    strided_16 = torch.zeros(512, 16, device="cuda", dtype=torch.int32)
    strided_16[:, 0] = storage
    capability = torch.cuda.get_device_capability()
    configs = set()
    for sequences, width, padding in (
        (1, 1, 0),
        (16, 1, 3),
        (17, 2, 0),
        (16, 4, 5),
        (33, 3, 0),
        (32, 8, 0),
        (64, 8, 2),
        (31, 8, 0),
    ):
        tokens = sequences * width + padding
        rows = {name: inputs[name][..., :tokens, :] for name in ("raw_gate", "raw_beta")}
        sliced = {**inputs, **rows, "packed_qkv": inputs["packed_qkv"][:tokens]}
        cu_seqlens = torch.arange(sequences + 1, device="cuda", dtype=torch.int32) * width
        for table in (
            storage[: sequences * width].view(sequences, width),
            storage.view(64, 8)[:sequences, :width],
            strided_2.view(64, 8, 2)[:sequences, :width, 0],
            strided_16.view(64, 8, 16)[:sequences, :width, 0],
        ):
            run_spec_decode(sliced, table[:, 0].contiguous(), table, cu_seqlens)
        configs.add(_spec_decode_launch_config(sequences, 4, 128, 128, width, torch.bfloat16, capability))

    # One binary per (BV, warps) the heuristic picked, not per batch, width or table stride.
    assert triton_compiles["_recurrent_delta_rule_spec_decode_kernel"] == len(configs)


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_spec_decode_custom_op_registration(state_dtype):
    inputs = make_decode_inputs(batch=3, heads=1, key_dim=16, value_dim=8, num_slots=5, state_dtype=state_dtype)
    torch.library.opcheck(
        recurrent_spec_decode_op,
        (
            inputs["packed_qkv"],
            inputs["raw_gate"],
            inputs["raw_beta"],
            inputs["A_log"],
            inputs["dt_bias"],
            inputs["state_cache"],
            int32([3]),
            int32([0, 3]),
            int32([[4, 0, 3, 0, 2]])[:, ::2],
            inputs["packed_qkv"].new_empty(1, 3, 1, 8),
            0.25,
        ),
    )


@pytest.mark.parametrize("shared", ["packed_qkv", "table", "cu_seqlens"])
def test_spec_decode_rejects_a_state_cache_that_overlaps_an_input(shared):
    inputs = make_decode_inputs(batch=2)
    operands = {
        "packed_qkv": inputs["packed_qkv"],
        "table": torch.tensor([[3], [4]], device="cuda", dtype=torch.int32),
        "cu_seqlens": torch.tensor([0, 1, 2], device="cuda", dtype=torch.int32),
    }
    operand = operands[shared]
    slot = inputs["state_cache"][5].flatten().view(operand.dtype)
    operands[shared] = slot[: operand.numel()].view_as(operand).copy_(operand)
    inputs["packed_qkv"] = operands.pop("packed_qkv")
    before = inputs["state_cache"].clone()
    with pytest.raises(ValueError, match="state_cache must not alias"):
        run_spec_decode(inputs, inputs["state_indices"], **operands)
    assert torch.equal(inputs["state_cache"], before)


def test_spec_decode_validates_inputs():
    inputs = make_decode_inputs(batch=5, num_slots=8)
    table, cu_seqlens = int32([[7, 6, 5], [4, 3, 2]]), int32([0, 3, 5])
    with pytest.raises(ValueError, match="state_indices must be contiguous int32"):
        run_spec_decode(inputs, table, table, cu_seqlens)
    with pytest.raises(ValueError, match="checkpoint_slots must be int32"):
        run_spec_decode(inputs, table[:, 0].contiguous(), table[:1], cu_seqlens)
    with pytest.raises(ValueError, match="has_initial_state"):
        run_spec_decode(
            inputs,
            table[:, 0].contiguous(),
            table,
            cu_seqlens,
            has_initial_state=torch.ones(2, device="cuda", dtype=torch.bool),
        )


def test_spec_decode_fullgraph_and_cuda_graph():
    """Speculative metadata stays dynamic across torch.compile and CUDA graph replay."""
    inputs = make_decode_inputs(
        batch=5, heads=16, key_dim=128, value_dim=128, num_slots=8, dtype=torch.bfloat16, seed=12
    )
    table = int32([[7, 0, 6, 0, 5, 0, 0], [4, 0, 3, 0, 2, 0, 0]])[:, ::2][:, :3]
    cu_seqlens, slots = int32([0, 3, 5]), int32([7, 3])
    initial_pool = inputs["state_cache"].clone()

    def run(pool: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
        return run_spec_decode({**inputs, "state_cache": pool}, slots, table, cu_seqlens, out=out)

    def fresh_pool() -> torch.Tensor:
        _storage, pool = strided_state_pool(8, 16, 128, 128)
        return pool.copy_(initial_pool)

    with torch.no_grad():
        compiled = torch.compile(run, fullgraph=True)
        compiled(fresh_pool())
        graph_pool = fresh_pool()
        graph_out = inputs["packed_qkv"].new_empty(1, 5, 16, 128)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run(graph_pool, out=graph_out)

        # Change device-resident metadata and inputs after capture and compilation.
        graph_pool.copy_(initial_pool)
        slots.copy_(int32([6, 4]))
        inputs["packed_qkv"].mul_(0.9)
        eager_pool, compiled_pool = fresh_pool(), fresh_pool()
        expected = run(eager_pool)
        actual = compiled(compiled_pool)
        graph.replay()
        torch.cuda.synchronize()

        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(compiled_pool, eager_pool, rtol=0, atol=0)
        torch.testing.assert_close(graph_out, expected, rtol=0, atol=0)
        torch.testing.assert_close(graph_pool, eager_pool, rtol=0, atol=0)
