"""Storage contracts for Warpdrive paged state pools.

Serving engines carve recurrent state out of packed byte pages (``strided_state_pool``), so a
pool base or slot stride may be aligned only to its element size. Strided pools must preserve
the contiguous pool's bits and leave page padding untouched. With the same seed, a
BF16 pool must give the FP32 pool's output and round its state to nearest even on writeback.
"""

from __future__ import annotations

import importlib
import inspect

import pytest
import torch

pytest.importorskip("cutlass.cute")

from attn_gym._backends.arch import cuda_runs_sm100_kernels
from attn_gym.linear import StateCheckpoints
from attn_gym.linear._delta_rule.warpdrive.contract import paged_state_align
from attn_gym.linear._delta_rule.warpdrive.drivers.kda import PREP_TILE_FRACTION, kda_forward
from attn_gym.linear.kda.validation import DEFAULT_INTRA_CHUNK_DTYPES
from attn_gym.testing import (
    CHECKPOINT_SENTINEL,
    assert_bitwise,
    cumulative_sequence_offsets,
    int32_tensor,
    make_gdn_test_inputs,
    paged_operations,
    sentinel_state_checkpoints,
    strided_state_pool,
    uncut_sequence_count,
)
from attn_gym.testing.kda import make_kda_prefill_inputs, make_kda_test_inputs

pytestmark = pytest.mark.skipif(
    not cuda_runs_sm100_kernels(),
    reason="warpdrive requires an SM100-family GPU",
)

PAGED = {family: paged_operations(family)[0] for family in ("gdn", "kda")}
# Both prefills run with and without the d_v split; KDA also has a prep-fed split plan.
PLANS = [
    ("gdn", "split"),
    ("gdn", "uncut"),
    ("kda", "prep"),
    ("kda", "split"),
    ("kda", "uncut"),
]
# (prefix, suffix) padding of each slot in elements. "slot_stride" walks the rows of slots 0-7
# through every offset from a 16-byte boundary (FP32: 4, 0, 12, 8, ...; BF16: 2, 8, 14, 4, 10, 0,
# 6, 12; slot 10: FP32 12, BF16 14), including a vLLM page's (FP32 rows at 12 bytes, BF16 rows at 6
# or 14). "half_sector" aligns every FP32 row to 16 bytes but not 32.
LAYOUTS = {"slot_stride": (1, 2), "half_sector": (4, 4)}


def _inputs(variant: str, tokens: int, *, dim: int = 128, seed: int = 73) -> tuple[torch.Tensor, ...]:
    if variant == "gdn":
        return make_gdn_test_inputs(tokens, key_heads=1, value_heads=2, key_dim=dim, seed=seed)[:5]
    return make_kda_test_inputs(tokens, heads=2, seed=seed)


def _sequence_count(variant: str, plan: str, minimum: int) -> int:
    if plan == "split" and variant == "kda":
        return int(PREP_TILE_FRACTION * torch.cuda.get_device_properties(0).multi_processor_count / 2) + 1
    if plan == "uncut":
        return uncut_sequence_count()
    return minimum


def _paged(variant, inputs, pool, routes, cu_seqlens, mask):
    with torch.no_grad():
        return PAGED[variant](
            *inputs,
            pool,
            routes,
            cu_seqlens=cu_seqlens,
            has_initial_state=mask,
            kernel_options={"backend": "warpdrive"},
        )


@pytest.mark.parametrize(
    ("pool_dtype", "layout"),
    [(torch.float32, "slot_stride"), (torch.bfloat16, "slot_stride"), (torch.float32, "half_sector")],
)
# The alignment contract also covers GDN at K=V=64.
@pytest.mark.parametrize(("variant", "plan"), [*PLANS, ("gdn", "d64")])
def test_strided_pool_matches_contiguous_pool(variant: str, plan: str, pool_dtype: torch.dtype, layout: str) -> None:
    """Resumed, fresh, empty and null routes give the contiguous pool's outputs and slot bits, and
    the page padding around each slot stays untouched."""
    num_sequences = _sequence_count(variant, plan, 10)
    lengths = (17, 0, 0, 19, 40, 0, 33, 21, 64, 23) + (0,) * (num_sequences - 10)
    dim = 64 if plan == "d64" else 128
    inputs = _inputs(variant, sum(lengths), dim=dim)
    cu_seqlens = cumulative_sequence_offsets(lengths)
    # Nonempty routes read and write rows at BF16 offsets 4, 0, 8, 6, 12 and 14.
    routes = int32_tensor([3, 2, 4, 0, 5, -1, 1, 6, 7, 10] + [0] * (num_sequences - 10))
    mask = torch.ones(num_sequences, device="cuda", dtype=torch.bool)
    mask[1] = mask[6] = False
    prefix, suffix = LAYOUTS[layout]
    storage, pool = strided_state_pool(11, 2, dim, dim, prefix=prefix, suffix=suffix, dtype=pool_dtype)
    storage.mul_(0.01)
    if layout == "half_sector":
        assert paged_state_align(pool) == 16
        assert pool.data_ptr() % 32 == 16
        assert pool.stride(0) * pool.element_size() % 32 == 0
    else:
        assert paged_state_align(pool) < 16
    expected_storage = storage.clone()
    contiguous = pool.clone()
    expected = _paged(variant, inputs, contiguous, routes, cu_seqlens, mask)
    expected_storage[:, prefix : storage.shape[1] - suffix].copy_(contiguous.flatten(1))

    actual = _paged(variant, inputs, pool, routes, cu_seqlens, mask)
    assert_bitwise(actual, expected, "output")
    assert_bitwise(storage, expected_storage, "state pool including padding")


@pytest.mark.parametrize("value_dim", [64, 128], ids=["prefill", "prep-prefill"])
def test_kda_d64_fp32_seed_matches_unaligned_pool(value_dim: int) -> None:
    """The internal driver supports 64-wide keys; the public paged KDA API requires 128."""
    *operands, cu_seqlens = make_kda_prefill_inputs((17,), 1, 1, 64, torch.bfloat16, value_dim=value_dim)
    routes = int32_tensor([1])
    _, unaligned = strided_state_pool(2, 1, 64, value_dim)
    aligned = unaligned.clone()

    def run(pool: torch.Tensor) -> torch.Tensor:
        output, _ = kda_forward(
            *(operand.unsqueeze(0) for operand in operands),
            cu_seqlens,
            scale=64**-0.5,
            initial_state=pool,
            state_indices=routes,
            batch_invariant=value_dim == 64,
            intra_chunk_dtypes=DEFAULT_INTRA_CHUNK_DTYPES,
        )
        return output

    assert_bitwise(run(aligned), run(unaligned), "output")
    assert_bitwise(aligned, unaligned, "state pool")


@pytest.mark.parametrize("pool_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(("variant", "invariant"), [("gdn", False), ("kda", False), ("kda", True)])
@torch.no_grad()
def test_checkpoint_and_seed_access_only_their_slots(variant: str, invariant: bool, pool_dtype: torch.dtype) -> None:
    # A one-element gap cycles through every possible row alignment. The final seeded slot
    # ends exactly at the allocation boundary (run under memcheck with the allocator disabled).
    storage, pool = strided_state_pool(11, 2, 128, 128, prefix=1, suffix=0, dtype=pool_dtype)
    pool.mul_(0.01)
    padding = storage[:, 0].clone()
    aligned = pool.clone()
    routes = int32_tensor([1, 2, 3, 4, 5, 6, 7, 8, 10])
    lengths = (64,) * len(routes)
    inputs = _inputs(variant, sum(lengths))
    cu_seqlens = cumulative_sequence_offsets(lengths)
    # Slot 9 is a legal checkpoint destination adjacent to two concurrently resumed slots.
    positions = torch.full_like(routes, 64)
    destinations = torch.full_like(routes, -1)
    destinations[0] = 9

    def run(cache: torch.Tensor) -> torch.Tensor:
        return PAGED[variant](
            *inputs,
            cache,
            routes,
            cu_seqlens=cu_seqlens,
            state_checkpoints=StateCheckpoints(cache, positions, destinations),
            kernel_options={"backend": "warpdrive", "batch_invariant": invariant},
        )

    expected = run(aligned)
    assert torch.equal(run(pool), expected)
    assert torch.equal(pool, aligned)
    assert torch.equal(pool[9], aligned[1])
    assert torch.equal(storage[:, 0], padding)


@pytest.mark.parametrize("pool_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(("variant", "invariant"), [("gdn", False), ("kda", False), ("kda", True)])
@torch.no_grad()
def test_null_routes_need_no_running_pool(variant: str, invariant: bool, pool_dtype: torch.dtype) -> None:
    lengths = (65, 64)
    inputs = _inputs(variant, sum(lengths))
    empty = torch.empty((0, 2, 128, 128), dtype=pool_dtype, device="cuda")
    routes = int32_tensor([0, -1])
    saved = sentinel_state_checkpoints([64, 64], (2, 128, 128))
    output = PAGED[variant](
        *inputs,
        empty,
        routes,
        cu_seqlens=cumulative_sequence_offsets(lengths),
        state_checkpoints=saved,
        kernel_options={"backend": "warpdrive", "batch_invariant": invariant},
    )
    assert torch.count_nonzero(output) == 0
    assert torch.all(saved.state_pool == CHECKPOINT_SENTINEL)


@pytest.mark.parametrize(("variant", "plan"), PLANS)
@torch.no_grad()
def test_bf16_pool_replays_changed_routes_without_copying(
    variant: str, plan: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """All prefill plans use the original pool at the compiled launch boundary.

    Compare each replay to the same FP32-pool recurrence seeded with the exact BF16 values,
    then round its writeback once. Changing routes and the fresh mask also exercises fresh,
    resumed, empty and null work without recapturing or resetting the BF16 history.
    """
    num_sequences = _sequence_count(variant, plan, 7)
    lengths = (17, 0, 0, 19, 23, 0, 0) + (0,) * (num_sequences - 7)
    inputs = _inputs(variant, sum(lengths), seed=71)
    cu_seqlens = cumulative_sequence_offsets(lengths)
    routes = int32_tensor([3, 2, 4, 0, -1, 1, 0] + [0] * (num_sequences - 7))
    mask = torch.ones(num_sequences, device="cuda", dtype=torch.bool)
    mask[1] = False
    storage, pool = strided_state_pool(6, 2, 128, 128, prefix=8, suffix=8, dtype=torch.bfloat16)
    original_storage = storage.clone()
    driver = importlib.import_module(f"attn_gym.linear._delta_rule.warpdrive.drivers.{variant}")
    run = driver.run_warmup_forward
    signature = inspect.signature(run)
    launches = []

    def check_pool(*args, **kwargs):
        buffers = signature.bind(*args, **kwargs).arguments
        state_in, state_out = buffers["state_in"], buffers["state_out"]
        assert state_in is state_out
        if state_in.dtype == torch.bfloat16:
            assert state_in.data_ptr() == pool.data_ptr()
            assert state_in.stride() == pool.stride()
            launches.append(state_in.data_ptr())
        return run(*args, **kwargs)

    monkeypatch.setattr(driver, "run_warmup_forward", check_pool)

    def paged(state_pool: torch.Tensor) -> torch.Tensor:
        return _paged(variant, inputs, state_pool, routes, cu_seqlens, mask)

    # Compile/warm both dtype specializations before capture.
    paged(pool.float())
    paged(pool)
    storage.copy_(original_storage)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = paged(pool)
    storage.copy_(original_storage)
    for resumed in (True, False, True):
        mask[0] = resumed
        mask[1] = not resumed
        routes[3], routes[4] = (5, 0) if resumed else (-2, 5)
        fp32_pool = pool.float()
        expected_output = paged(fp32_pool)
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(captured, expected_output, rtol=0, atol=0)
        torch.testing.assert_close(pool, fp32_pool.bfloat16(), rtol=0, atol=0)
        torch.testing.assert_close(storage[:, :8], original_storage[:, :8], rtol=0, atol=0)
        torch.testing.assert_close(storage[:, -8:], original_storage[:, -8:], rtol=0, atol=0)
    assert len(launches) == 2  # warmup and capture; replay issues no host-side pool operations


@pytest.mark.parametrize(("variant", "plan"), PLANS)
@torch.no_grad()
def test_bf16_pool_writeback_rounds_ties_like_fused(variant: str, plan: str) -> None:
    """A one-token update produces BF16 halfway cases in column zero.

    K=2**-7 in column zero, V=1+2**-7, beta=1/2, no decay. The rounded residual is 1/2,
    so the FP32 state adds 2**-8: ties round down in even rows and up in odd rows.
    """
    num_sequences = _sequence_count(variant, plan, 1)
    q = torch.zeros(1, 1, 2, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.zeros_like(q)
    k[..., 0] = 2**-7
    value = torch.full_like(q, 1 + 2**-7)
    gate_shape = q.shape if variant == "kda" else q.shape[:-1]
    gate = torch.zeros(gate_shape, device="cuda", dtype=torch.float32)
    beta = torch.full((1, 1, 2), 0.5, device="cuda")
    cu_seqlens = cumulative_sequence_offsets((1,) + (0,) * (num_sequences - 1))
    routes = torch.zeros(num_sequences, device="cuda", dtype=torch.int32)
    routes[0] = 1
    seed = torch.ones(2, 2, 128, 128, device="cuda", dtype=torch.bfloat16)
    seed[1, :, 1::2, 0] = 1 + 2**-7
    expected = seed.clone()
    expected[1, :, 1::2, 0] = 1 + 2**-6
    for backend in ("fused", "warpdrive"):
        pool = seed.clone()
        output = PAGED[variant](
            q,
            k,
            value,
            gate,
            beta,
            pool,
            routes,
            cu_seqlens=cu_seqlens,
            kernel_options={"backend": backend, "autotune": False},
        )
        torch.testing.assert_close(output, torch.zeros_like(value), rtol=0, atol=0)
        torch.testing.assert_close(pool, expected, rtol=0, atol=0)


@pytest.mark.parametrize("variant", ["gdn", "kda"])
@torch.no_grad()
def test_bf16_pool_all_empty_matches_fused(variant: str) -> None:
    """Empty intervals clear fresh routes and preserve resumed/null routes.

    The public API requires nonempty input capacity; rows past the zero terminal offset are
    unspecified and are deliberately not compared.
    """
    inputs = _inputs(variant, 1, seed=71)
    routes = int32_tensor([1, 2, 0, -1])
    mask = torch.tensor([False, True, False, False], device="cuda")
    pool = torch.randn(3, 2, 128, 128, device="cuda", dtype=torch.bfloat16)
    pool[1] = torch.nan
    expected = pool.clone()
    expected[1] = 0.0
    for backend in ("fused", "warpdrive"):
        actual = pool.clone()
        output = PAGED[variant](
            *inputs,
            actual,
            routes,
            cu_seqlens=cumulative_sequence_offsets((0, 0, 0, 0)),
            has_initial_state=mask,
            kernel_options={"backend": backend, "autotune": False},
        )
        assert output.shape == inputs[2].shape
        assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


@pytest.mark.parametrize("variant", ["gdn", "kda"])
def test_pool_dtype_and_alignment_select_the_compiled_abi(variant: str) -> None:
    """Pool dtype and row alignment specialize; address, slot stride, and token count do not."""
    bundle = importlib.import_module(f"attn_gym.linear._delta_rule.warpdrive.bundles.{variant}_warmup_forward")
    compile_fn = bundle._compile_warmup_forward
    compile_fn.cache_clear()
    routes = int32_tensor([1, 2])
    aligned = torch.zeros(3, 2, 128, 128, device="cuda")
    strided = [
        strided_state_pool(3, 2, 128, 128, prefix=prefix, suffix=suffix)[1]
        for prefix, suffix in ((0, 32), (11, 17), (0, 1))
    ]
    assert [paged_state_align(pool) for pool in strided] == [16, 4, 4]
    # The aligned strided FP32 pool shares the contiguous FP32 ABI. An unaligned base
    # and an aligned base with an odd slot stride share one additional ABI.
    pools = [aligned, aligned.bfloat16(), *strided]
    lengths = (1, 16, 17, 65)
    for pool, compiled in zip(pools, (1, 2, 2, 3, 3), strict=True):
        for tokens in lengths:
            _paged(
                variant,
                _inputs(variant, tokens),
                pool,
                routes,
                cumulative_sequence_offsets((tokens, 0)),
                None,
            )
        assert compile_fn.cache_info().currsize == compiled
    info = compile_fn.cache_info()
    assert info.hits + info.misses == len(lengths) * len(pools)
