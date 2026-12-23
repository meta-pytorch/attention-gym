"""GDN decode carries FP32 state, reads it before rounding, and rounds once per pool store."""

import contextlib
from itertools import pairwise

import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("triton")

from attn_gym._backends.arch import cuda_runs_sm100_kernels
from attn_gym.linear import SpecDecodeCheckpoints, recurrent_gdn, recurrent_gdn_decode
from attn_gym.linear._delta_rule import decode as decode_mod
from attn_gym.linear._delta_rule.decode import DecodeLaunch, _decode_launch_config, _spec_decode_launch_config
from attn_gym.linear._delta_rule.decode_dispatch import device_runs_decode_warpdrive
from attn_gym.linear._delta_rule.recurrent import GateKind
from attn_gym.linear._delta_rule.validation import warpdrive_installed
from attn_gym.linear.gdn.ops import recurrent_decode_op
from attn_gym.testing import strided_state_pool
from attn_gym.testing.compile_cache import forbid_canonical_keys
from attn_gym.testing.kda import assert_low_precision_accuracy, assert_relative_rms_within

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="recurrent_gdn_decode requires CUDA")
requires_warpdrive = pytest.mark.skipif(
    not warpdrive_installed() or not cuda_runs_sm100_kernels(),
    reason="warpdrive auto default requires CuTeDSL and TVM-FFI on an SM100-family GPU",
)
requires_decode_warpdrive = pytest.mark.skipif(
    not (torch.cuda.is_available() and warpdrive_installed() and device_runs_decode_warpdrive(0)),
    reason="warpdrive decode requires CuTeDSL and TVM-FFI on an NVIDIA SM80+ GPU",
)
DECODE_BACKENDS = ["fused", pytest.param("warpdrive", marks=requires_decode_warpdrive)]
# Three sequences fill the pipelined BF16 schedule on SM100 and SM103.
PIPELINED = {"heads": 192, "key_heads": 96, "key_dim": 128, "value_dim": 128, "dtype": torch.bfloat16}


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


def cooked_operands(inputs: dict[str, torch.Tensor], dtype: torch.dtype = torch.float32) -> tuple[torch.Tensor, ...]:
    """Recover token-major operands, including decode preprocessing, at the oracle precision."""
    pool = inputs["state_cache"]
    heads, value_dim, key_dim = pool.shape[1:]
    packed = inputs["packed_qkv"].to(dtype)
    qk_channels = packed.shape[1] - heads * value_dim
    key_heads = qk_channels // (2 * key_dim)
    q, k, v = packed.split((key_heads * key_dim, key_heads * key_dim, heads * value_dim), dim=1)
    q = q.view(-1, key_heads, key_dim)
    k = k.view(-1, key_heads, key_dim)
    v = v.view(-1, heads, value_dim)
    q = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6)
    k = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)
    gate = -inputs["A_log"].to(dtype).exp() * F.softplus(inputs["raw_gate"][0].to(dtype) + inputs["dt_bias"])
    beta = torch.sigmoid(inputs["raw_beta"][0].to(dtype))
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
        kernel_options={"backend": "fused"},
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
            kernel_options={"backend": "fused"},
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
        kernel_options={"backend": "fused"},
    )
    assert calls
    torch.testing.assert_close(pool[0], expected_pool[0], rtol=0, atol=0)
    torch.testing.assert_close(output[0].float(), expected, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(pool[1:], expected_pool[1:], rtol=3e-2, atol=3e-2)
    # Allow one BF16 epsilon for rounding the FP32 readout and state update.
    assert_relative_rms_within(output[0], expected, "output", max_eps=1.0)
    assert_relative_rms_within(pool[1:], expected_pool[1:], "updated state", max_eps=1.0)


@pytest.mark.parametrize("backend", DECODE_BACKENDS)
def test_decode_readout_uses_unrounded_state(backend):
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
        kernel_options={"backend": backend},
    )
    expected = torch.zeros_like(output)
    # BF16(sigmoid(3) / ((1 + 1e-6) * sqrt(128))); using the rounded cache gives 0.08447265625.
    expected[0, 0, :, 0] = 0.083984375
    torch.testing.assert_close(output, expected, rtol=0, atol=0)
    torch.testing.assert_close(pool, expected_pool, rtol=0, atol=0)


@pytest.mark.parametrize(
    "decode_kwargs,backend",
    [
        pytest.param({}, "fused", id="generic"),
        pytest.param({**PIPELINED, "state_dtype": torch.bfloat16}, "fused", id="bf16-128"),
        pytest.param({**PIPELINED, "state_dtype": torch.bfloat16}, "warpdrive", marks=requires_warpdrive),
    ],
)
@pytest.mark.parametrize("batch_invariant", [False, True])
def test_decode_padding_and_fresh_slots(batch_invariant: bool, decode_kwargs: dict[str, object], backend):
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
        kernel_options={"batch_invariant": batch_invariant, "backend": backend},
    )

    torch.testing.assert_close(output[0, 0], torch.zeros_like(output[0, 0]), rtol=0, atol=0)
    torch.testing.assert_close(output[0].float(), expected_output, rtol=tolerance, atol=tolerance)
    torch.testing.assert_close(inputs["state_cache"][2], expected_pool[2], rtol=tolerance, atol=tolerance)
    torch.testing.assert_close(inputs["state_cache"][4], expected_pool[4], rtol=tolerance, atol=tolerance)
    preserved = [0, 1, 3, 5]
    torch.testing.assert_close(inputs["state_cache"][preserved], original_pool[preserved], rtol=0, atol=0)


@pytest.mark.parametrize("backend", DECODE_BACKENDS)
def test_decode_accepts_out_beside_a_padded_state_pool_in_one_buffer(backend):
    """Only shared bytes alias: a pool with padded slots and the output may come from one allocation."""
    inputs = make_decode_inputs(key_dim=128, value_dim=128)
    del inputs["_storage"]
    options = {"backend": backend}
    state = inputs["state_cache"]
    slots, heads, value_dim, key_dim = state.shape
    batch, stride = inputs["packed_qkv"].shape[0], heads * value_dim * key_dim + 16
    expected_pool = state.clone()
    expected = recurrent_gdn_decode(**{**inputs, "state_cache": expected_pool}, kernel_options=options)

    buffer = state.new_zeros(slots * stride + expected.numel())
    pool = buffer.as_strided(state.shape, (stride, value_dim * key_dim, key_dim, 1)).copy_(state)
    out = buffer[slots * stride :].view(1, batch, heads, value_dim)
    recurrent_gdn_decode(**{**inputs, "state_cache": pool}, out=out, kernel_options=options)
    assert torch.equal(out, expected)
    assert torch.equal(pool, expected_pool)

    last_state = slots * stride - 17  # The pool's last element: 16 elements of padding follow it.
    crossing = buffer[last_state : last_state + out.numel()].view_as(out)
    with pytest.raises(ValueError, match="out must not alias"):
        recurrent_gdn_decode(**{**inputs, "state_cache": pool}, out=crossing, kernel_options=options)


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
@pytest.mark.parametrize("dim", [16, 128])
def test_decode_custom_op_registration(state_dtype: torch.dtype, dim: int):
    inputs = make_decode_inputs(
        batch=1,
        heads=1,
        key_dim=dim,
        value_dim=dim,
        num_slots=3,
        state_dtype=state_dtype,
    )
    inputs["state_indices"] = torch.tensor([1], device="cuda", dtype=torch.int32)
    out = inputs["packed_qkv"].new_empty(1, 1, 1, dim)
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
    "decode_kwargs,backend",
    [
        pytest.param({}, "auto", id="generic"),
        pytest.param(
            {"batch": 1, "heads": 16, "key_dim": 128, "value_dim": 128, "dtype": torch.bfloat16},
            "fused",
            id="blackwell",
        ),
        pytest.param(PIPELINED, "fused", id="blackwell-pipelined"),
        pytest.param(PIPELINED, "warpdrive", marks=requires_warpdrive, id="warpdrive"),
    ],
)
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_decode_fullgraph_and_cuda_graph(decode_kwargs: dict[str, object], state_dtype: torch.dtype, backend: str):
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
    options = {"backend": backend}

    def run(pool: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
        return recurrent_gdn_decode(*args, pool, slots, out=out, kernel_options=options)

    with torch.no_grad():
        eager_pool = inputs["state_cache"]
        expected = run(eager_pool)

        heads, value_dim, key_dim = inputs["state_cache"].shape[1:]
        _compiled_storage, compiled_pool = strided_state_pool(6, heads, key_dim, value_dim, dtype=state_dtype)
        compiled_pool.copy_(initial_pool)
        compiled = torch.compile(recurrent_gdn_decode, fullgraph=True)
        compiled_out = torch.empty_like(expected)
        actual = compiled(*args, compiled_pool, slots, out=compiled_out, kernel_options=options)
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
                kernel_options={"batch_invariant": batch_invariant, "backend": "fused"},
            )[0, 0]
            if column < width and table[sequence, column] > 0:
                pool[table[sequence, column]] = working[1]
    return output, pool


@pytest.mark.parametrize(
    ("key_heads", "offsets", "accepted", "dtype", "state_dtype", "batch_invariant"),
    [
        # Every routing/padding/boundary scenario on BF16 pool.
        pytest.param(None, (0, 4, 7), (1, 1), torch.bfloat16, torch.bfloat16, False, id="first-column"),
        pytest.param(None, (0, 4, 7), (3, 2), torch.bfloat16, torch.bfloat16, False, id="accepted-prefix"),
        pytest.param(2, (1, 4, 6), (4, 2), torch.bfloat16, torch.bfloat16, False, id="grouped-heads-padded-bf16"),
        pytest.param(None, (2, 2, 2), (1, 1), torch.bfloat16, torch.bfloat16, False, id="all-padding"),
        # Sequence 0 runs past the table: column 4 would be sequence 1's first slot.
        pytest.param(None, (0, 6, 8), (2, 1), torch.bfloat16, torch.bfloat16, False, id="past-table"),
        pytest.param(None, (0, 4, 7), (0, 5), torch.bfloat16, torch.bfloat16, False, id="accepted-out-of-range"),
        # Remaining activation/pool dtype combinations on grouped-heads-padded.
        pytest.param(2, (1, 4, 6), (4, 2), torch.float32, torch.float32, False, id="grouped-heads-padded-fp32"),
        pytest.param(2, (1, 4, 6), (4, 2), torch.bfloat16, torch.float32, False, id="grouped-heads-padded-bf16-fp32"),
        pytest.param(2, (1, 4, 6), (4, 2), torch.float16, torch.float32, False, id="grouped-heads-padded-fp16-fp32"),
        # Batch-invariant schedule parity on both pool dtypes.
        pytest.param(2, (1, 4, 6), (4, 2), torch.bfloat16, torch.bfloat16, True, id="batch-invariant-bf16"),
        pytest.param(2, (1, 4, 6), (4, 2), torch.float32, torch.float32, True, id="batch-invariant-fp32"),
    ],
)
# 128 is the pipelined SM10x shape.
@pytest.mark.parametrize(
    "dim,backend", [(24, "fused"), (128, "fused"), pytest.param(128, "warpdrive", marks=requires_decode_warpdrive)]
)
def test_spec_decode_matches_token_reference(
    key_heads, offsets, accepted, dtype, state_dtype, batch_invariant, dim, backend
):
    """Each sequence resumes its read slot and saves every prefix; others are zero."""
    inputs = make_decode_inputs(
        batch=8,
        key_heads=key_heads,
        key_dim=dim,
        value_dim=dim,
        num_slots=10,
        dtype=dtype,
        state_dtype=state_dtype,
        seed=11,
    )
    # Strided table whose row stride is twice its width, so reading past a row hits the next.
    table = int32([[9, 0, 8, 0, 7, 0, 6, 0], [5, 0, 4, 0, 3, 0, 2, 0]])[:, ::2]
    cu_seqlens = int32(offsets)
    slots = read_slots(table, int32(accepted))
    expected_output, expected_pool = reference_spec_decode(
        inputs, slots, table, cu_seqlens, batch_invariant=batch_invariant
    )
    out = torch.full_like(expected_output[None], float("nan"))

    options = {"batch_invariant": batch_invariant, "backend": backend}
    assert run_spec_decode(inputs, slots, table, cu_seqlens, out=out, kernel_options=options) is out

    # The kernel keeps state in registers across tokens while the oracle launches once per
    # token, so FP32 results can differ by a few ULPs; 16-bit results round once each.
    output_tolerance = {"rtol": 1e-5, "atol": 1e-6} if dtype is torch.float32 else {}
    torch.testing.assert_close(out[0], expected_output, **output_tolerance)
    pool_tolerance = {"rtol": 1e-5, "atol": 5e-7} if state_dtype is torch.float32 else {}
    torch.testing.assert_close(inputs["state_cache"], expected_pool, **pool_tolerance)


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("backend", DECODE_BACKENDS)
def test_spec_decode_batch_invariant(state_dtype: torch.dtype, backend):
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
    options = {"batch_invariant": True, "backend": backend}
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


@pytest.mark.parametrize("capability", [(10, 0), (10, 3), (10, 7)])
def test_pipelined_verify_resource_budget(capability):
    """Both one-warp tiles must fit without TMEM or oversized SMEM."""
    from attn_gym.testing.triton_budget import compile_only_for_target

    budget = 227 * 1024
    with compile_only_for_target(capability, budget) as launches:
        for state_dtype in (torch.bfloat16, torch.float32):
            inputs = make_decode_inputs(
                batch=32,
                heads=8,
                key_dim=128,
                value_dim=128,
                num_slots=33,
                dtype=torch.bfloat16,
                state_dtype=state_dtype,
            )
            for sequences in (1, 16):
                table = torch.arange(1, 33, dtype=torch.int32, device="cuda").view(sequences, -1)
                cu = torch.arange(sequences + 1, dtype=torch.int32, device="cuda") * table.shape[1]
                for invariant in (False, True):
                    options = {"backend": "fused", "batch_invariant": invariant}
                    run_spec_decode(inputs, table[:, 0], table, cu, kernel_options=options)
    assert len(launches) == 8
    assert all(launch.fits(budget, 0) for launch in launches)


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
    num_sms = torch.cuda.get_device_properties().multi_processor_count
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
            run_spec_decode(sliced, table[:, 0].contiguous(), table, cu_seqlens, kernel_options={"backend": "fused"})
        configs.add(_spec_decode_launch_config(sequences, 4, 128, 128, torch.bfloat16, capability, num_sms))

    # One binary per (BV, warps) the heuristic picked, not per batch, width or table stride.
    assert triton_compiles["_recurrent_delta_rule_spec_decode_kernel"] == len(configs)


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("dim", [16, 128])
def test_spec_decode_custom_op_registration(state_dtype, dim):
    inputs = make_decode_inputs(batch=3, heads=1, key_dim=dim, value_dim=dim, num_slots=5, state_dtype=state_dtype)
    torch.library.opcheck(
        recurrent_decode_op,
        (
            inputs["packed_qkv"],
            inputs["raw_gate"],
            inputs["raw_beta"],
            inputs["A_log"],
            inputs["dt_bias"],
            inputs["state_cache"],
            int32([3, 1]),
            None,
            inputs["packed_qkv"].new_empty(1, 3, 1, dim),
            0.25,
            False,
            "auto",
            int32([0, 2, 3]),
            int32([[4, 1], [3, 0]]).T,
        ),
    )


@pytest.mark.parametrize("backend", DECODE_BACKENDS)
@pytest.mark.parametrize("shared", ["packed_qkv", "table", "cu_seqlens"])
def test_spec_decode_rejects_a_state_cache_that_overlaps_an_input(shared, backend):
    inputs = make_decode_inputs(batch=2, key_dim=128, value_dim=128)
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
        run_spec_decode(inputs, inputs["state_indices"], **operands, kernel_options={"backend": backend})
    assert torch.equal(inputs["state_cache"], before)


def test_spec_decode_validates_inputs():
    inputs = make_decode_inputs(batch=5, num_slots=8)
    table, cu_seqlens = int32([[7, 6, 5], [4, 3, 2]]), int32([0, 3, 5])
    with pytest.raises(ValueError, match="state_indices must be int32"):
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


@pytest.mark.parametrize("fake", [False, True], ids=["cuda", "fake"])
def test_raw_decode_op_rejects_option_conflicts(fake: bool):
    """Raw and traced callers get the errors before the pool changes."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    mode = FakeTensorMode() if fake else contextlib.nullcontext()
    with mode:
        qkv = torch.zeros(2, 3 * 128, device="cuda", dtype=torch.bfloat16)
        gate = torch.zeros(1, 2, 1, device="cuda", dtype=torch.bfloat16)
        bias = torch.zeros(1, device="cuda")
        pool = torch.ones(3, 1, 128, 128, device="cuda")
        slots = torch.ones(2, device="cuda", dtype=torch.int32)
        out = torch.zeros(1, 2, 1, 128, device="cuda", dtype=torch.bfloat16)
        cu, table = slots.new_ones(3), slots.new_ones(2, 1)
        active = slots.bool()

        def launch(initial=None, **options):
            recurrent_decode_op(qkv, gate, gate, bias, bias, pool, slots, initial, out, 0.1, **options)

        with pytest.raises(ValueError, match="backend must be one of"):
            launch(backend="triton")
        with pytest.raises(ValueError, match="supplied together"):
            launch(cu_seqlens=cu)
        with pytest.raises(ValueError, match="supplied together"):
            launch(checkpoint_slots=table)
        with pytest.raises(ValueError, match="has_initial_state"):
            launch(active, cu_seqlens=cu, checkpoint_slots=table)
        if not fake:
            assert pool.eq(1).all()


@requires_warpdrive
def test_warpdrive_softplus_tails():
    """A large exp(A_log) makes even subnormal steps visible in the stored state."""
    inputs = make_decode_inputs(batch=1, key_dim=128, value_dim=128)
    inputs.pop("_storage")
    inputs["packed_qkv"].zero_()
    inputs["state_cache"].fill_(1)
    inputs["dt_bias"].zero_()
    gate = inputs["raw_gate"].view(-1)
    gate.copy_(gate.new_tensor([-88, -20, -10, 100]))
    a_log = inputs["A_log"]
    a_log.copy_(a_log.new_tensor([88, 20, 10, -4]))
    recurrent_gdn_decode(**inputs, kernel_options={"backend": "warpdrive"})
    expected = torch.exp(-a_log.double().exp() * F.softplus(gate.double()))
    actual = inputs["state_cache"][5, :, 0, 0]
    # At |x|=88, rounding x*log2(e) in each of two exponents costs up to ~5e-6 relative.
    torch.testing.assert_close(actual.double(), expected, rtol=1e-5, atol=0)


@requires_decode_warpdrive
@pytest.mark.parametrize(
    ("width", "state_dtype", "dtype"),
    [
        pytest.param(0, torch.bfloat16, torch.float16, id="plain-bf16-fp16"),
        pytest.param(0, torch.float32, torch.bfloat16, id="plain-fp32-bf16"),
        pytest.param(1, torch.bfloat16, torch.float32, id="verify-one-bf16-fp32"),
        pytest.param(1, torch.float32, torch.float16, id="verify-one-fp32-fp16"),
        pytest.param(9, torch.bfloat16, torch.bfloat16, id="verify-wrap-bf16-bf16"),
        pytest.param(9, torch.float32, torch.float32, id="verify-wrap-fp32-fp32"),
    ],
)
def test_warpdrive_decode_numerics(width, state_dtype, dtype):
    """Compare every unrounded readout and stored checkpoint to the FP64 token recurrence."""
    tokens = max(1, width)
    inputs = make_decode_inputs(
        batch=tokens,
        heads=3,
        key_heads=1,
        key_dim=128,
        value_dim=128,
        num_slots=tokens + 1,
        dtype=dtype,
        state_dtype=state_dtype,
    )
    inputs.pop("_storage")
    inputs["state_indices"] = int32([1])
    pool = inputs.pop("state_cache")

    def oracle(dtype):
        q, k, v, gate, beta = cooked_operands({**inputs, "state_cache": pool}, dtype)
        operands = q.expand_as(v), k.expand_as(v), v, gate, beta
        state = pool[1:2].to(dtype)
        outputs, checkpoints = [], []
        for token in range(tokens):
            output, state = recurrent_gdn(
                *(x[None, token : token + 1] for x in operands),
                initial_state=state,
                output_final_state=True,
                impl="reference",
            )
            outputs.append(output)
            checkpoints.append(state)
        return torch.cat(outputs, dim=1), torch.cat(checkpoints)

    high, low = oracle(torch.float64), oracle(torch.float32)
    spec = SpecDecodeCheckpoints(int32([0, tokens]), int32([list(range(1, tokens + 1))])) if width else None
    for backend in ("fused", "warpdrive"):
        cache = pool.clone()
        output = recurrent_gdn_decode(
            **inputs, state_cache=cache, spec_decode=spec, kernel_options={"backend": backend}
        )
        torch.testing.assert_close(cache[0], pool[0], rtol=0, atol=0)
        for name, actual, expected, fp32 in zip(("output", "state"), (output, cache[1:]), high, low, strict=True):
            assert_low_precision_accuracy(actual, expected, fp32, name, source_dtype=actual.dtype)
            # GB200 maxima across both backends and these widths: 1.28 FP32 eps, 0.23 for 16-bit stores.
            assert_relative_rms_within(
                actual,
                expected,
                name,
                source_dtype=actual.dtype,
                max_eps=2.5 if actual.dtype == torch.float32 else 0.45,
            )


@pytest.mark.parametrize("backend", DECODE_BACKENDS)
@pytest.mark.parametrize("speculative", [False, True])
def test_decode_strided_slots(backend, speculative):
    """Neither a sliced state-table column nor a misaligned activation/pool needs a copy."""
    inputs = make_decode_inputs(key_dim=128, value_dim=128, dtype=torch.bfloat16)
    inputs.pop("_storage")
    pool = inputs.pop("state_cache")
    inputs["state_indices"] = int32([5, 3, 0, 4, 1])[::2]
    spec = SpecDecodeCheckpoints(int32([0, 1, 2, 3]), int32([[3, 2, 4]]).T) if speculative else None
    options = {"backend": backend, "batch_invariant": True}
    expected_pool = pool.clone()
    expected = recurrent_gdn_decode(
        **{**inputs, "state_indices": inputs["state_indices"].contiguous()},
        state_cache=expected_pool,
        spec_decode=spec,
        kernel_options=options,
    )
    inputs["packed_qkv"] = F.pad(inputs["packed_qkv"], (1, 0))[:, 1:]
    cache = F.pad(pool.flatten(), (1, 0))[1:].view_as(pool)
    actual = recurrent_gdn_decode(**inputs, state_cache=cache, spec_decode=spec, kernel_options=options)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(cache, expected_pool, rtol=0, atol=0)
    assert not actual[:, 1].count_nonzero()


@requires_warpdrive
@pytest.mark.parametrize("speculative", [False, True])
@pytest.mark.parametrize("wide_pool", [False, True], ids=["wide-index-stride", "wide-pool"])
def test_warpdrive_wide_slots(monkeypatch, speculative, wide_pool):
    """The index ABI and the pool base can each require 64 bits independently."""
    from attn_gym.linear._delta_rule.warpdrive import decode as warpdrive_decode

    inputs = make_decode_inputs(batch=1, key_dim=128, value_dim=128)
    inputs.pop("_storage")
    pool = inputs["state_cache"]
    initial = pool.clone()
    spec = SpecDecodeCheckpoints(int32([0, 1]), int32([[4]])) if speculative else None
    options = {"backend": "warpdrive"}
    expected = recurrent_gdn_decode(**inputs, spec_decode=spec, kernel_options=options)
    expected_pool = pool.clone()
    pool.copy_(initial)
    if wide_pool:
        monkeypatch.setattr(warpdrive_decode, "requires_int64_abi", lambda *xs: xs[0] is pool)
    else:
        # Even an unused stride on a singleton dimension has to fit the launch ABI.
        inputs["state_indices"] = inputs["state_indices"].as_strided((1,), (2**32,))
    actual = recurrent_gdn_decode(**inputs, spec_decode=spec, kernel_options=options)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(pool, expected_pool, rtol=0, atol=0)


@requires_warpdrive
@pytest.mark.parametrize(
    ("work", "pool_dtype", "speculative"),
    [
        (48, torch.bfloat16, False),
        (96, torch.float32, False),
        (152, torch.bfloat16, True),
        (300, torch.bfloat16, False),
        (520, torch.bfloat16, False),
    ],
)
def test_warpdrive_decode_grid_fill(work, pool_dtype, speculative):
    """At each crossover, a larger GPU should split the same grid into more CTAs."""
    from attn_gym.linear._delta_rule.warpdrive.decode import _decode_rows

    rows = [_decode_rows(work, pool_dtype, speculative, sms) for sms in (132, 148, 152, 160, 212)]
    assert rows == sorted(rows, reverse=True)
    assert rows[0] == 2 * rows[-1]


@requires_decode_warpdrive
@pytest.mark.parametrize(
    ("capability", "dims", "state_dtypes"),
    [
        # Full slab & k_pad coverage on SM100; representative verify+plain slabs on every other SM80+ target.
        ((10, 0), ((64, 64), (128, 128), (256, 128)), (torch.bfloat16, torch.float32)),
        ((10, 3), ((128, 128),), (torch.bfloat16, torch.float32)),
        ((10, 7), ((128, 128),), (torch.bfloat16, torch.float32)),
        ((8, 0), ((128, 128),), (torch.bfloat16,)),
        ((8, 9), ((128, 128),), (torch.bfloat16,)),
        ((9, 0), ((128, 128),), (torch.bfloat16, torch.float32)),
        ((12, 0), ((128, 128),), (torch.bfloat16,)),
    ],
    ids=["sm100", "sm103", "sm107", "sm80", "sm89", "sm90", "sm120"],
)
@pytest.mark.parametrize("scalar_gate", [True, False], ids=["gdn", "kda"])
def test_warpdrive_decode_resource_budget(capability, dims, state_dtypes, scalar_gate):
    """Compile slab sizes across SM80+ and k_pad buckets; none should exceed SMEM budget."""
    from attn_gym.linear._delta_rule.decode_dispatch import runs_decode_warpdrive
    from attn_gym.linear._delta_rule.warpdrive.decode import DeltaRuleDecode, _decode_rows, compile_decode
    from attn_gym.warpdrive.cache.target import CompileTarget, compile_target_scope

    if not runs_decode_warpdrive(capability):
        pytest.skip("CuTeDSL cannot target SM107 before 4.8")
    bf16 = torch.bfloat16
    work_points = range(13) if capability == (10, 0) else (0, 12)
    with compile_target_scope(CompileTarget("cuda", capability=capability)):
        for state_dtype in state_dtypes:
            for k, v in dims:
                for spec in (False, True):
                    rows = {_decode_rows(2**i, state_dtype, spec, 152, k, v) for i in work_points}
                    for slab in rows:
                        op = DeltaRuleDecode(
                            32,
                            16 if scalar_gate else 32,
                            k,
                            v,
                            bf16,
                            bf16,
                            bf16,
                            state_dtype,
                            scalar_gate,
                            not scalar_gate,
                            spec,
                            False,
                            slab,
                            True,
                            False,
                            False,
                        )
                        compile_decode(op)
                        assert op.tmem_plan is None
                        assert sum(buf.nbytes for buf in op._ws_results.smem.values()) <= 48 * 1024


@requires_decode_warpdrive
@pytest.mark.parametrize(
    ("key_dim", "value_dim", "key_heads", "state_dtype"),
    [
        # Covers k_pad in {64, 128, 256}, masked_k, k_vec_aligned T/F, masked_v, V < 128 / == 128 / > 128,
        # v_vec_aligned=F (2*HK*K not divisible by ilp), and BF16/FP32 pools without full Cartesian bloat.
        (1, 1, 2, torch.bfloat16),
        (64, 64, 2, torch.bfloat16),
        (64, 300, 2, torch.float32),
        (96, 48, 2, torch.bfloat16),
        (97, 128, 1, torch.float32),  # 2*HK*K = 194 is not divisible by ilp=4/8 while V=128 is aligned.
        (128, 256, 2, torch.bfloat16),
        (192, 96, 2, torch.bfloat16),
        (256, 128, 2, torch.float32),
        (256, 256, 2, torch.bfloat16),
    ],
)
def test_warpdrive_gdn_decode_general_kv_matches_fused(key_dim, value_dim, key_heads, state_dtype):
    """Warpdrive GDN plain and ragged speculative decode match Triton across general (K, V)."""
    torch.manual_seed(0)
    tol = 3e-2 if state_dtype == torch.bfloat16 else 1e-2
    H, HK = 4, key_heads
    B = 4
    qkv = torch.randn(B, 2 * HK * key_dim + H * value_dim, device="cuda", dtype=torch.bfloat16)
    gate = torch.randn(1, B, H, device="cuda", dtype=torch.bfloat16)
    beta = torch.randn(1, B, H, device="cuda", dtype=torch.bfloat16)
    a_log = torch.empty(H, device="cuda", dtype=torch.float32).uniform_(-1, 1)
    bias = torch.randn(H, device="cuda", dtype=torch.float32) * 0.3
    slots = torch.tensor([2, 0, 3, 1], device="cuda", dtype=torch.int32)
    has_init = torch.tensor([True, True, False, True], device="cuda", dtype=torch.bool)
    pool_wd = (torch.randn(5, H, value_dim, key_dim, device="cuda") * 0.2).to(state_dtype)
    pool_ref = pool_wd.clone()
    out_wd = recurrent_gdn_decode(
        qkv,
        gate,
        beta,
        a_log,
        bias,
        pool_wd,
        slots,
        has_initial_state=has_init,
        kernel_options={"backend": "warpdrive"},
    )
    out_ref = recurrent_gdn_decode(
        qkv,
        gate,
        beta,
        a_log,
        bias,
        pool_ref,
        slots,
        has_initial_state=has_init,
        kernel_options={"backend": "fused"},
    )
    assert_relative_rms_within(out_wd, out_ref, "plain output", max_eps=1.0)
    assert_relative_rms_within(pool_wd, pool_ref, "plain state", max_eps=1.0)
    torch.testing.assert_close(out_wd.float(), out_ref.float(), rtol=tol, atol=tol)
    torch.testing.assert_close(pool_wd.float(), pool_ref.float(), rtol=tol, atol=tol)

    cu = torch.tensor([1, 1, 2, 7, 9], device="cuda", dtype=torch.int32)
    T = 11
    qkv_s = torch.randn(T, 2 * HK * key_dim + H * value_dim, device="cuda", dtype=torch.bfloat16)
    gate_s = torch.randn(1, T, H, device="cuda", dtype=torch.bfloat16)
    beta_s = torch.randn(1, T, H, device="cuda", dtype=torch.bfloat16)
    table = torch.tensor(
        [[4, 5, 6, 7, 8], [9, 10, 11, 12, 13], [14, 15, 0, 16, 17], [18, 19, 0, 0, 0]],
        device="cuda",
        dtype=torch.int32,
    )
    spec = SpecDecodeCheckpoints(cu, table)
    pool_wd = (torch.randn(22, H, value_dim, key_dim, device="cuda") * 0.2).to(state_dtype)
    pool_ref = pool_wd.clone()
    out_wd = recurrent_gdn_decode(
        qkv_s,
        gate_s,
        beta_s,
        a_log,
        bias,
        pool_wd,
        slots,
        spec_decode=spec,
        kernel_options={"backend": "warpdrive"},
    )
    out_ref = recurrent_gdn_decode(
        qkv_s,
        gate_s,
        beta_s,
        a_log,
        bias,
        pool_ref,
        slots,
        spec_decode=spec,
        kernel_options={"backend": "fused"},
    )
    assert_relative_rms_within(out_wd, out_ref, "spec output", max_eps=1.0)
    assert_relative_rms_within(pool_wd, pool_ref, "spec state", max_eps=1.0)
    torch.testing.assert_close(out_wd.float(), out_ref.float(), rtol=tol, atol=tol)
    torch.testing.assert_close(pool_wd.float(), pool_ref.float(), rtol=tol, atol=tol)
    assert torch.count_nonzero(out_wd[0, 0]) == 0
    assert torch.count_nonzero(out_wd[0, 9:]) == 0


@requires_decode_warpdrive
def test_warpdrive_compiles_for_operand_device(monkeypatch, tmp_path):
    """An older ordinal zero must not select the architecture of a Blackwell launch."""
    from cutlass.cutlass_dsl import CuTeDSL

    from attn_gym.linear._delta_rule.warpdrive.decode import compile_decode
    from attn_gym.warpdrive.cache.target import CompileTarget, compile_target_scope

    envar = CuTeDSL._get_dsl().envar
    monkeypatch.setattr(envar, "arch", "sm_80")
    monkeypatch.setattr(envar, "keep_ptx", True)
    monkeypatch.setattr(envar, "dump_dir", str(tmp_path))
    monkeypatch.delenv("CUTE_DSL_ARCH", raising=False)
    monkeypatch.setenv("CUTE_DSL_NO_CACHE", "1")
    compile_decode.cache_clear()
    try:
        inputs = make_decode_inputs(batch=1, heads=1, key_dim=128, value_dim=128)
        inputs.pop("_storage")
        with compile_target_scope(CompileTarget("cuda", configured_arch="sm_80")):
            recurrent_gdn_decode(**inputs, kernel_options={"backend": "warpdrive"})
        expected_arch = CompileTarget(
            "cuda", capability=torch.cuda.get_device_capability(inputs["packed_qkv"].device)
        ).gpu_arch
        (ptx,) = tmp_path.glob("delta_rule_decode*.ptx")
        assert f".target {expected_arch}" in ptx.read_text()
    finally:
        compile_decode.cache_clear()


@requires_warpdrive
def test_warpdrive_reuses_verify_kernel():
    """Batch, packed lengths and checkpoint strides stay dynamic for a fixed tile."""
    from attn_gym.linear._delta_rule.warpdrive.decode import compile_decode

    compiled = torch.compile(run_spec_decode, fullgraph=True, dynamic=True)
    compile_decode.cache_clear()
    for count, width in ((1, 1), (3, 4), (16, 3)):
        inputs = make_decode_inputs(
            batch=count * width, heads=1, key_dim=128, value_dim=128, num_slots=count * width + 1
        )
        slots = torch.arange(1, count * width + 1, device="cuda", dtype=torch.int32).view(count, width)
        cu = torch.arange(0, count * width + 1, width, device="cuda", dtype=torch.int32)
        compiled(inputs, slots[:, 0], slots, cu)
        assert compile_decode.cache_info().currsize == 1


@requires_warpdrive
def test_warm_warpdrive_decode_skips_canonical_keys(monkeypatch):
    inputs = make_decode_inputs(batch=2, heads=1, key_dim=128, value_dim=128)
    del inputs["_storage"]
    table, cu = int32([[2, 4]]), int32([0, 2])

    def launch():
        recurrent_gdn_decode(**inputs, kernel_options={"backend": "warpdrive"})
        run_spec_decode(inputs, table[:, 0], table, cu, kernel_options={"backend": "warpdrive"})

    launch()
    forbid_canonical_keys(monkeypatch)
    launch()


@requires_warpdrive
@pytest.mark.parametrize("tokens", [1, 5], ids=["plain", "verify-wrap"])
@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float32])
def test_warpdrive_batch_invariant_across_tiles(tokens, state_dtype):
    """Move a fixed request through every decode and verify schedule with live neighbors."""
    options = {"backend": "warpdrive", "batch_invariant": True}
    shape = {"heads": 8, "key_heads": 4, "key_dim": 128, "value_dim": 128, "state_dtype": state_dtype}
    fixed = make_decode_inputs(batch=tokens, **shape)
    # Cover every slab size, including on a 212-SM device. Only one request has drafts.
    for batch, pos in ((1, 0), (8, 7), (17, 8), (33, 1), (65, 64), (97, 96)):
        inputs = make_decode_inputs(batch=batch + tokens - 1, num_slots=tokens + batch + 1, seed=batch, **shape)
        inputs.pop("_storage")
        inputs["packed_qkv"][pos : pos + tokens] = fixed["packed_qkv"]
        for name in ("raw_gate", "raw_beta"):
            inputs[name][:, pos : pos + tokens] = fixed[name]
        inputs["A_log"], inputs["dt_bias"] = fixed["A_log"], fixed["dt_bias"]
        inputs["state_cache"][1] = fixed["state_cache"][1]
        slots = torch.arange(tokens + 1, tokens + batch + 1, device="cuda", dtype=torch.int32)
        slots[pos] = 1
        inputs["state_indices"] = slots
        spec = None
        if tokens > 1:
            cu = torch.arange(batch + 1, device="cuda", dtype=torch.int32)
            cu[pos + 1 :] += tokens - 1
            table = slots.new_zeros((batch, tokens + batch % 3))
            table[:, 0] = slots
            table[pos, :tokens] = torch.arange(1, tokens + 1, device="cuda", dtype=torch.int32)
            spec = SpecDecodeCheckpoints(cu, table)
        out = recurrent_gdn_decode(**inputs, spec_decode=spec, kernel_options=options)
        result = out[0, pos : pos + tokens].view(torch.uint8)
        checkpoints = inputs["state_cache"][1 : tokens + 1].view(torch.uint8)
        if batch == 1:
            expected, expected_states = result, checkpoints
        else:
            assert torch.equal(result, expected)
            assert torch.equal(checkpoints, expected_states)


@pytest.mark.parametrize("backend", DECODE_BACKENDS)
@pytest.mark.parametrize("speculative", [False, True])
def test_decode_large_grid(backend, speculative):
    """A single live sequence beyond the CUDA grid Y/Z limit must still run."""
    inputs = make_decode_inputs(batch=1, heads=1, key_dim=128, value_dim=128)
    inputs.pop("_storage")
    expected, pool = reference_decode(inputs)
    batch = 65536
    slots = torch.zeros(batch, dtype=torch.int32, device="cuda")
    slots[-1] = 5
    inputs["state_indices"] = slots
    spec = None
    if speculative:
        cu = slots.new_zeros(batch + 1)
        cu[-1] = 1
        spec = SpecDecodeCheckpoints(cu, slots[:, None])
    else:
        inputs["packed_qkv"] = inputs["packed_qkv"].expand(batch, -1)
        for name in ("raw_gate", "raw_beta"):
            inputs[name] = inputs[name].expand(1, batch, -1)
    result = recurrent_gdn_decode(**inputs, spec_decode=spec, kernel_options={"backend": backend})
    assert not result[0, :-1].count_nonzero()
    torch.testing.assert_close(result[0, -1:], expected, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(inputs["state_cache"], pool, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("backend", DECODE_BACKENDS)
def test_spec_decode_fullgraph_and_cuda_graph(backend):
    """Speculative metadata stays dynamic across torch.compile and CUDA graph replay."""
    inputs = make_decode_inputs(
        batch=5, heads=16, key_dim=128, value_dim=128, num_slots=8, dtype=torch.bfloat16, seed=12
    )
    table = int32([[7, 0, 6, 0, 5, 0, 0], [4, 0, 3, 0, 2, 0, 0]])[:, ::2][:, :3]
    cu_seqlens, slots = int32([0, 3, 5]), int32([7, 0, 3])[::2]
    initial_pool = inputs["state_cache"].clone()

    def run(pool: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
        return run_spec_decode(
            {**inputs, "state_cache": pool}, slots, table, cu_seqlens, out=out, kernel_options={"backend": backend}
        )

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
