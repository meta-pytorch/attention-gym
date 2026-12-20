"""Paged prefill through the KDA warpdrive backend."""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("cutlass.cute", reason="the warpdrive backend requires CuTeDSL")

from attn_gym._backends.arch import cuda_runs_sm100_kernels
from attn_gym.linear import chunk_kda, paged_chunk_kda
from attn_gym.linear._delta_rule.warpdrive.drivers.kda import kda_forward
from attn_gym.linear.kda.impl.warpdrive_ops import chunk_warpdrive_packed_fwd_paged_op
from attn_gym.linear.kda.validation import DEFAULT_INTRA_CHUNK_DTYPES
from attn_gym.testing import assert_bitwise, cumulative_sequence_offsets, strided_state_pool
from attn_gym.testing.kda import make_kda_prefill_inputs, make_kda_test_inputs

# Direct kernel calls use the same precision as public calls with BF16 Q/K/V.
PRECISION = {"intra_chunk_dtypes": DEFAULT_INTRA_CHUNK_DTYPES}

pytestmark = pytest.mark.skipif(
    not cuda_runs_sm100_kernels(),
    reason="the warpdrive KDA path requires an SM100-family GPU",
)

_WARPDRIVE = {"backend": "warpdrive"}


@pytest.mark.parametrize("value_dim", [64, 128], ids=["prefill", "prep-prefill"])
def test_d64_fp32_seed_matches_unaligned_pool(value_dim: int) -> None:
    """The internal driver supports 64-wide keys; the public paged KDA API requires 128."""
    inputs = make_kda_prefill_inputs((17,), 1, 1, 64, torch.bfloat16, value_dim=value_dim)
    routes = torch.tensor([1], device="cuda", dtype=torch.int32)
    _, unaligned = strided_state_pool(2, 1, 64, value_dim)
    aligned = unaligned.clone()

    def run(pool: torch.Tensor) -> torch.Tensor:
        output, _ = kda_forward(
            *inputs,
            scale=64**-0.5,
            initial_state=pool,
            state_indices=routes,
            batch_invariant=value_dim == 64,
            **PRECISION,
        )
        return output

    assert_bitwise(run(aligned), run(unaligned), "output")
    assert_bitwise(aligned, unaligned, "state pool")


@pytest.mark.parametrize("pool_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("io_dtype", [torch.bfloat16, torch.float16])
def test_warpdrive_paged_matches_gather_scatter(pool_dtype: torch.dtype, io_dtype: torch.dtype) -> None:
    """Resumed, fresh, empty, and null routes match ordinary warpdrive execution bitwise."""
    q, k, value, gate, beta = make_kda_test_inputs(
        256,
        heads=2,
        seed=9,
        dtype=io_dtype,
        gate_value=-0.01 if io_dtype == torch.float16 else None,
    )
    cu_seqlens = cumulative_sequence_offsets((65, 0, 0, 0, 127, 64))
    state_indices = torch.tensor([4, 2, 5, 0, 0, 1], device="cuda", dtype=torch.int32)
    has_initial_state = torch.tensor([True, False, True, True, True, False], device="cuda")
    for tensor in (q, k, value, gate, beta):
        tensor[:, 65:192] = torch.nan

    storage, pool = strided_state_pool(6, 2, 128, 128, prefix=0, suffix=32, dtype=pool_dtype)
    expected_storage = storage.clone()
    expected_pool = expected_storage[:, : pool[0].numel()].view_as(pool)
    initial_state = torch.zeros(6, 2, 128, 128, device="cuda")
    initial_state[0] = expected_pool[4]
    initial_state[2] = expected_pool[5]
    expected_output, final_state = chunk_kda(
        q,
        k,
        value,
        gate,
        beta,
        initial_state,
        cu_seqlens=cu_seqlens,
        output_final_state=True,
        kernel_options=_WARPDRIVE,
    )
    assert final_state is not None
    expected_output = expected_output.clone()
    expected_output[:, 65:192] = 0
    expected_pool[4] = final_state[0]
    expected_pool[2] = final_state[1]
    expected_pool[5] = final_state[2]
    expected_pool[1] = final_state[5]

    with torch.no_grad():
        output = paged_chunk_kda(
            q,
            k,
            value,
            gate,
            beta,
            pool,
            state_indices,
            cu_seqlens=cu_seqlens,
            has_initial_state=has_initial_state,
            kernel_options=_WARPDRIVE,
        )

    torch.testing.assert_close(output, expected_output, rtol=0, atol=0)
    torch.testing.assert_close(storage, expected_storage, rtol=0, atol=0)


@pytest.mark.parametrize("pool_dtype", [torch.float32, torch.bfloat16])
def test_warpdrive_paged_dense_batch_resumes_every_slot(pool_dtype: torch.dtype) -> None:
    """Dense batches use the same packed routing contract without a seed mask."""
    q, k, value, gate, beta = make_kda_test_inputs(64, batch=3, heads=2, seed=17)
    state_indices = torch.tensor([3, 1, 2], device="cuda", dtype=torch.int32)
    pool = torch.randn(4, 2, 128, 128, device="cuda", dtype=pool_dtype)
    expected_pool = pool.clone()
    packed = tuple(tensor.reshape(1, -1, *tensor.shape[2:]) for tensor in (q, k, value, gate, beta))
    cu_seqlens = torch.arange(4, device="cuda", dtype=torch.int32) * 64
    expected_output, final_state = chunk_kda(
        *packed,
        pool[state_indices.long()].float().clone(),
        cu_seqlens=cu_seqlens,
        output_final_state=True,
        kernel_options=_WARPDRIVE,
    )
    assert final_state is not None
    expected_pool[state_indices.long()] = final_state.to(pool_dtype)

    with torch.no_grad():
        output = paged_chunk_kda(q, k, value, gate, beta, pool, state_indices, kernel_options=_WARPDRIVE)

    torch.testing.assert_close(output, expected_output.view_as(output), rtol=0, atol=0)
    torch.testing.assert_close(pool, expected_pool, rtol=0, atol=0)


@pytest.mark.parametrize("pool_dtype", [torch.float32, torch.bfloat16])
def test_warpdrive_paged_raw_operator_registration(pool_dtype: torch.dtype) -> None:
    q, k, value, gate, beta = make_kda_test_inputs(96, heads=2, seed=21)
    cu_seqlens = cumulative_sequence_offsets((64, 32))
    pool = torch.zeros(3, 2, 128, 128, device="cuda", dtype=pool_dtype)
    state_indices = torch.tensor([1, 2], device="cuda", dtype=torch.int32)
    torch.library.opcheck(
        chunk_warpdrive_packed_fwd_paged_op,
        (
            q,
            k,
            value,
            gate,
            beta,
            pool,
            state_indices,
            None,
            cu_seqlens,
            128**-0.5,
            torch.empty(1, 96, 2, 128, dtype=q.dtype, device="cuda"),
            *PRECISION.values(),
        ),
    )


@pytest.mark.parametrize("pool_dtype", [torch.float32, torch.bfloat16])
def test_warpdrive_paged_fullgraph_and_cuda_graph_replay(pool_dtype: torch.dtype) -> None:
    q, k, value, gate, beta = make_kda_test_inputs(128, heads=2, seed=27)
    cu_seqlens = cumulative_sequence_offsets((65, 63))
    state_indices = torch.tensor([2, 1], device="cuda", dtype=torch.int32)
    has_initial_state = torch.tensor([True, False], device="cuda")
    seed_pool = torch.randn(3, 2, 128, 128, device="cuda", dtype=pool_dtype) * 0.01

    @torch.compile(fullgraph=True)
    def compiled(q, k, value, gate, beta, pool, state_indices, has_initial_state, cu_seqlens):
        return paged_chunk_kda(
            q,
            k,
            value,
            gate,
            beta,
            pool,
            state_indices,
            cu_seqlens=cu_seqlens,
            has_initial_state=has_initial_state,
            kernel_options=_WARPDRIVE,
        )

    with torch.no_grad():
        eager_pool = seed_pool.clone()
        expected = paged_chunk_kda(
            q,
            k,
            value,
            gate,
            beta,
            eager_pool,
            state_indices,
            cu_seqlens=cu_seqlens,
            has_initial_state=has_initial_state,
            kernel_options=_WARPDRIVE,
        )
        graph_pool = seed_pool.clone()
        actual = compiled(q, k, value, gate, beta, graph_pool, state_indices, has_initial_state, cu_seqlens)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(graph_pool, eager_pool, rtol=0, atol=0)

        graph_pool.copy_(seed_pool)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = compiled(q, k, value, gate, beta, graph_pool, state_indices, has_initial_state, cu_seqlens)
        graph_pool.copy_(seed_pool)
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(captured, expected, rtol=0, atol=0)
        torch.testing.assert_close(graph_pool, eager_pool, rtol=0, atol=0)


def _dense_reference(q, k, value, gate, beta, cu_seqlens, pool, routes, fresh):
    """Ordinary warpdrive execution over the gathered seeds, scattered back like the paged
    contract."""
    active = [route > 0 for route in routes]
    initial_state = torch.zeros(len(routes), *pool.shape[1:], device="cuda")
    for b, route in enumerate(routes):
        if active[b] and not fresh[b]:
            initial_state[b] = pool[route]
    output, final_state = chunk_kda(
        q,
        k,
        value,
        gate,
        beta,
        initial_state,
        cu_seqlens=cu_seqlens,
        output_final_state=True,
        kernel_options=_WARPDRIVE,
    )
    assert final_state is not None
    expected_pool = pool.clone()
    lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
    output = output.clone()
    for b, route in enumerate(routes):
        start, end = int(cu_seqlens[b]), int(cu_seqlens[b + 1])
        if not active[b]:
            output[:, start:end] = 0
        elif lengths[b] > 0 or fresh[b]:
            expected_pool[route] = final_state[b]
    return output, expected_pool


@pytest.mark.parametrize(
    "extra_empty",
    (0, 40),
    ids=("value-split-plan", "uncut-plan"),
)
@pytest.mark.parametrize("pool_dtype", [torch.float32, torch.bfloat16])
def test_warpdrive_paged_negative_and_zero_routes_never_touch_the_pool(
    pool_dtype: torch.dtype, extra_empty: int
) -> None:
    """Negative and zero routes emit zeros and never read or write any slot, in both plans.

    Slot 0 and the unused slot hold NaN: any read would poison an output or state, any write
    would clear the NaN. Forty trailing null empties push ``sequences * heads`` past the
    value-split threshold so the uncut plan runs too.
    """
    lengths = (33, 0, 70, 0, 17, 0) + (0,) * extra_empty
    routes = [3, 4, -2, 2, 0, 1] + [0] * extra_empty
    fresh = [False, True, False, False, False, True] + [False] * extra_empty
    q, k, value, gate, beta = make_kda_test_inputs(sum(lengths), heads=2, seed=31)
    cu_seqlens = cumulative_sequence_offsets(lengths)
    q[:, 33:103] = torch.nan  # the negative route's tokens
    pool = torch.randn(6, 2, 128, 128, device="cuda", dtype=pool_dtype) * 0.1
    pool[0] = torch.nan
    pool[5] = torch.nan
    expected_output, expected_pool = _dense_reference(q, k, value, gate, beta, cu_seqlens, pool, routes, fresh)
    has_initial_state = torch.tensor([not f for f in fresh], device="cuda")
    state_indices = torch.tensor(routes, device="cuda", dtype=torch.int32)

    with torch.no_grad():
        output = paged_chunk_kda(
            q,
            k,
            value,
            gate,
            beta,
            pool,
            state_indices,
            cu_seqlens=cu_seqlens,
            has_initial_state=has_initial_state,
            kernel_options=_WARPDRIVE,
        )

    torch.testing.assert_close(output, expected_output, rtol=0, atol=0)
    torch.testing.assert_close(pool, expected_pool, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("pool_dtype", [torch.float32, torch.bfloat16])
def test_warpdrive_paged_empty_routes_past_compaction_capacity(pool_dtype: torch.dtype) -> None:
    """Fresh empties clear and resumed empties persist on the uncompacted fallback table."""
    num_sequences = 4200  # more sequences than the order pass can compact
    lengths = [64, 48] + [0] * (num_sequences - 2)
    routes = [0] * num_sequences
    fresh = [False] * num_sequences
    routes[:2] = [1, 2]
    routes[2100], routes[-1] = 3, 4
    fresh[-1] = True
    q, k, value, gate, beta = make_kda_test_inputs(sum(lengths), heads=1, seed=37)
    cu_seqlens = cumulative_sequence_offsets(lengths)
    pool = torch.randn(5, 1, 128, 128, device="cuda", dtype=pool_dtype)
    pool[0] = torch.nan
    expected_output, expected_pool = _dense_reference(q, k, value, gate, beta, cu_seqlens, pool, routes, fresh)
    assert expected_pool[4].abs().sum() == 0 and expected_pool[3].equal(pool[3])

    with torch.no_grad():
        output = paged_chunk_kda(
            q,
            k,
            value,
            gate,
            beta,
            pool,
            torch.tensor(routes, device="cuda", dtype=torch.int32),
            cu_seqlens=cu_seqlens,
            has_initial_state=torch.tensor([not f for f in fresh], device="cuda"),
            kernel_options=_WARPDRIVE,
        )

    torch.testing.assert_close(output, expected_output, rtol=0, atol=0)
    torch.testing.assert_close(pool, expected_pool, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("pool_dtype", [torch.float32, torch.bfloat16])
def test_warpdrive_paged_runs_the_native_driver(pool_dtype: torch.dtype, monkeypatch) -> None:
    """Paged calls launch the v1.30 driver in place and reject final-state and split requests."""
    from attn_gym.linear._delta_rule.warpdrive.drivers import kda
    from attn_gym.linear._delta_rule.warpdrive.launchers import forward

    calls = []

    def spy(*args, **kwargs):
        calls.append(kwargs.get("state_indices"))
        return kda.kda_forward(*args, **kwargs)

    monkeypatch.setattr(forward, "kda_forward", spy)
    q, k, value, gate, beta = make_kda_test_inputs(96, heads=2, seed=41)
    cu_seqlens = cumulative_sequence_offsets((64, 32))
    pool = torch.zeros(3, 2, 128, 128, device="cuda", dtype=pool_dtype)
    state_indices = torch.tensor([2, 1], device="cuda", dtype=torch.int32)
    with torch.no_grad():
        paged_chunk_kda(
            q,
            k,
            value,
            gate,
            beta,
            pool,
            state_indices,
            cu_seqlens=cu_seqlens,
            kernel_options=_WARPDRIVE,
        )
    assert len(calls) == 1 and calls[0] is state_indices
    assert pool[1:].abs().sum() > 0 and pool[0].abs().sum() == 0

    packed = (q[0], k[0], value[0], gate[0], beta[0], cu_seqlens)
    for options in ({"output_final_state": True}, {"split": True}):
        with pytest.raises(ValueError, match="paged KDA"):
            kda.kda_forward(
                *packed,
                scale=1.0,
                initial_state=pool,
                state_indices=state_indices,
                **options,
                **PRECISION,
            )


@pytest.mark.parametrize("pool_dtype", [torch.float32, torch.bfloat16])
def test_warpdrive_paged_writes_every_token_up_to_the_last_interval(
    pool_dtype: torch.dtype,
) -> None:
    """Every token in ``[0, cu_seqlens[-1])`` is written: sequence tokens with their output and
    null-route tokens with zeros. Rows past ``cu_seqlens[-1]`` are unspecified (not written)."""
    q, k, value, gate, beta = make_kda_test_inputs(128, heads=2, seed=3)
    cu_seqlens = torch.tensor([0, 32, 96], device="cuda", dtype=torch.int32)
    pool = torch.zeros(2, 2, 128, 128, device="cuda", dtype=pool_dtype)
    state_indices = torch.tensor([0, 1], device="cuda", dtype=torch.int32)
    expected, _final = chunk_kda(
        *(t[:, 32:96] for t in (q, k, value, gate, beta)),
        pool[1:2].float().clone(),
        cu_seqlens=torch.tensor([0, 64], device="cuda", dtype=torch.int32),
        output_final_state=True,
        kernel_options=_WARPDRIVE,
    )

    def paged(pool):
        with torch.no_grad():
            return paged_chunk_kda(
                q,
                k,
                value,
                gate,
                beta,
                pool,
                state_indices,
                cu_seqlens=cu_seqlens,
                kernel_options=_WARPDRIVE,
            )

    paged(pool.clone())
    # Leave NaN-filled output-sized blocks in the caching allocator so an unwritten token shows.
    poison = [torch.full_like(value, torch.nan) for _ in range(4)]
    del poison

    output = paged(pool)

    torch.testing.assert_close(output[:, :32], torch.zeros_like(output[:, :32]), rtol=0, atol=0)
    torch.testing.assert_close(output[:, 32:96], expected, rtol=0, atol=0)
