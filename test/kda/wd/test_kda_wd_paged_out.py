"""``paged_chunk_kda(out=...)`` and token-strided views of a fused QKV projection."""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("cutlass.cute", reason="the warpdrive backend requires CuTeDSL")

from attn_gym._backends.arch import cuda_runs_sm100_kernels
from attn_gym.linear import paged_chunk_kda
from attn_gym.linear._delta_rule.warpdrive.drivers import kda
from attn_gym.linear.kda import api
from attn_gym.testing import cumulative_sequence_offsets
from attn_gym.testing.kda import make_kda_test_inputs

pytestmark = pytest.mark.skipif(not cuda_runs_sm100_kernels(), reason="warpdrive requires an SM100-family GPU")
HEADS = 4
LENGTHS = (300, 0, 129, 64, 211)
TOKENS = sum(LENGTHS)
ROUTES = (3, 0, 1, 4, 6)  # slot 0 is the null slot


def _inputs(seed: int = 0) -> tuple[torch.Tensor, ...]:
    """Q, K and V as column blocks of one ``[T, 3 * H * 128]`` projection, as vLLM's fused QKV
    projection produces them, then gate and beta."""
    q, k, value, gate, beta = make_kda_test_inputs(TOKENS, heads=HEADS, seed=seed)
    projection = torch.cat([t.reshape(TOKENS, -1) for t in (q, k, value)], dim=-1)
    blocks = projection.split(HEADS * 128, dim=-1)
    return (*(block.view(1, TOKENS, HEADS, 128) for block in blocks), gate, beta)


def _call(inputs, pool, out=None, backend="warpdrive"):
    return paged_chunk_kda(
        *inputs,
        pool,
        torch.tensor(ROUTES, dtype=torch.int32, device="cuda"),
        cu_seqlens=cumulative_sequence_offsets(LENGTHS),
        has_initial_state=torch.tensor([True, True, False, True, True], device="cuda"),
        kernel_options={"backend": backend},
        out=out,
    )


def _layer_rows() -> torch.Tensor:
    """``[1, T, H, V]`` output rows inside a wider per-token layer buffer."""
    buffer = torch.full((TOKENS, HEADS * 128 + 64), float("nan"), dtype=torch.bfloat16, device="cuda")
    return buffer[:, : HEADS * 128].view(1, TOKENS, HEADS, 128)


def _assert_bitwise(actual: torch.Tensor, expected: torch.Tensor, name: str) -> None:
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8)), name


@pytest.mark.parametrize("route", ["uncut", "dv_prep", "chain"])
@torch.inference_mode()
def test_out_receives_fused_projection_results(route, monkeypatch) -> None:
    """Strided Q/K/V and a caller's output rows match contiguous operands bitwise, and the layout
    replays (NOTE [Paged fast path]), so no operand was copied."""
    sm = torch.cuda.get_device_properties().multi_processor_count
    tiles = 1 if route == "uncut" else 2
    plan = kda.ForwardPlan(kda.PieceTable(16) if route == "chain" else None, 1 if route == "chain" else tiles, sm)
    monkeypatch.setattr(kda.ForwardPlan, "build", lambda *_: plan)
    monkeypatch.setattr(kda, "PREP_TILE_FRACTION", 1.0)
    inputs = _inputs()
    assert not inputs[0].is_contiguous()
    pool = torch.randn(8, HEADS, 128, 128, device="cuda") * 0.05
    expected_pool = pool.clone()
    expected = _call(tuple(t.contiguous() for t in inputs), expected_pool)
    calls = []
    forward = api._warpdrive_paged_chunk_forward
    monkeypatch.setattr(api, "_warpdrive_paged_chunk_forward", lambda *a, **k: calls.append(None) or forward(*a, **k))
    for step in range(2):
        out, actual_pool = _layer_rows(), pool.clone()
        assert _call(inputs, actual_pool, out) is out
        _assert_bitwise(out, expected, f"output {step}")
        _assert_bitwise(actual_pool, expected_pool, f"pool {step}")
    assert len(calls) == 1


@torch.inference_mode()
def test_out_receives_a_copy_in_misaligned_rows() -> None:
    inputs = _inputs()
    pool = torch.randn(8, HEADS, 128, 128, device="cuda") * 0.05
    expected_pool = pool.clone()
    expected = _call(inputs, expected_pool)
    for _ in range(2):
        out = torch.empty(TOKENS * HEADS * 128 + 1, dtype=torch.bfloat16, device="cuda")[1:]
        actual_pool = pool.clone()
        _call(inputs, actual_pool, out.view(1, TOKENS, HEADS, 128))
        _assert_bitwise(out.view_as(expected), expected, "output")
        _assert_bitwise(actual_pool, expected_pool, "pool")


@pytest.mark.parametrize("backend", ["warpdrive", "fused"])
@pytest.mark.parametrize("bad", ["overlapping", "input", "pool"])
@torch.inference_mode()
def test_out_rejects_overlapping_and_aliased_buffers(backend, bad) -> None:
    """Even after a replayed layout, before the pool advances."""
    inputs = _inputs()
    pool = torch.randn(8, HEADS, 128, 128, device="cuda") * 0.05
    separate = torch.empty(TOKENS, 3 * HEADS * 128, dtype=torch.bfloat16, device="cuda")
    for _ in range(2):
        _call(inputs, pool, separate[:, 2 * HEADS * 128 :].view(1, TOKENS, HEADS, 128), backend)
    expected_pool = pool.clone()
    out = {
        "overlapping": torch.empty(1, 1, HEADS, 128, dtype=torch.bfloat16, device="cuda").expand(1, TOKENS, -1, -1),
        "input": inputs[2],
        "pool": pool.view(torch.bfloat16).view(-1)[: TOKENS * HEADS * 128].view(1, TOKENS, HEADS, 128),
    }[bad]
    with pytest.raises(ValueError, match="twice" if bad == "overlapping" else "must not alias"):
        _call(inputs, pool, out, backend)
    _assert_bitwise(pool, expected_pool, "pool")


@torch.inference_mode()
def test_out_under_fullgraph_compile() -> None:
    inputs = _inputs()
    pool = torch.randn(8, HEADS, 128, 128, device="cuda") * 0.05
    expected_pool = pool.clone()
    expected = _call(inputs, expected_pool)
    compiled = torch.compile(_call, fullgraph=True)
    out = _layer_rows()
    compiled(inputs, pool, out)
    _assert_bitwise(out, expected, "output")
    _assert_bitwise(pool, expected_pool, "pool")


@torch.inference_mode()
def test_out_on_the_triton_backend() -> None:
    inputs = _inputs()
    pool = torch.randn(8, HEADS, 128, 128, device="cuda") * 0.05
    expected_pool = pool.clone()
    expected = _call(inputs, expected_pool, backend="fused")
    out = _layer_rows()
    assert _call(inputs, pool, out, backend="fused") is out
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    torch.testing.assert_close(pool, expected_pool, rtol=0, atol=0)
