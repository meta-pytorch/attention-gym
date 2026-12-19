"""Routing contract of the paged chunk GDN and KDA prefill on every backend.

Each call matches the unpaged chunk call on gathered seeds bit for bit (``paged_chunk_reference``):
resumed routes seed from their slot, fresh routes from zeros without reading their stale slot,
empty fresh routes clear their slot, empty resumed routes keep it, and null (non-positive) routes
zero their output rows and never read or write any slot. Caller-owned outputs live in
``test_paged_out.py``, checkpoints in ``test_state_checkpoints.py``, chained plans in
``test_wd_paged_chain.py`` and pool storage layouts in ``test_wd_paged_pools.py``.
"""

from __future__ import annotations

import pytest
import torch

from attn_gym.testing import (
    assert_bitwise,
    cumulative_sequence_offsets,
    make_paged_test_inputs,
    paged_chunk_reference,
    paged_operations,
    strided_state_pool,
    token_strided_like,
)

FAMILIES = ["gdn", "kda"]
HEADS = 2
pytestmark = pytest.mark.usefixtures("cuda")


def _options(family: str, backend: str) -> dict[str, object]:
    if backend == "warpdrive":
        return {"backend": backend}
    return {"backend": backend, "autotune": False, **({"schedule": "static"} if family == "kda" else {})}


def _io_dtype(family: str, backend: str, dtype: torch.dtype) -> torch.dtype:
    # Fused paged KDA casts Q/K/V to BF16 while fused chunk KDA keeps FP16.
    return torch.bfloat16 if (family, backend) == ("kda", "fused") else dtype


def _inputs(family: str, tokens: int, dtype: torch.dtype, *, dim: int = 128, batch: int = 1):
    # GDN groups its two value heads over one key head.
    key_heads = 1 if family == "gdn" else None
    return make_paged_test_inputs(family, tokens, batch=batch, heads=HEADS, dtype=dtype, key_heads=key_heads, dim=dim)


# Sequence kinds: resumed, empty fresh (clears slot 2), empty resumed (keeps slot 5), null 0,
# null -1, fresh over a NaN slot, resumed. Slot 0 holds a finite sentinel and unused slot 6 NaN, so a
# read poisons an output and a write (even of NaN) changes the slot. Without a seed mask every route
# resumes, so slot 2 is kept and slot 1 must be finite. Token rows past the last sequence are spare
# capacity whose output is unspecified.
LENGTHS = (65, 0, 0, 33, 47, 64, 17)
ROUTES = (4, 2, 5, 0, -1, 1, 3)
FRESH = (False, True, False, False, False, True, False)
SPARE_TOKENS = 37


def _uncut_sequences() -> int:
    """A sequence count whose trailing null empties fill the SM100 grid, so warpdrive drops the
    value-dimension split (the split plan runs on the short pack)."""
    return torch.cuda.get_device_properties().multi_processor_count // 2 + 1


# (pool dtype, I/O dtype, head width, seed mask). The short pack runs warpdrive's d_v split (KDA: the
# prep-fed split), the padded one the uncut plan. BF16 pools on the split plans are compared against
# an FP32 pool in ``test_bf16_pool_replays_changed_routes_without_copying``.
ROUTE_CASES = {
    "split": (torch.float32, torch.bfloat16, 128, True),
    "split-fp16": (torch.float32, torch.float16, 128, True),
    "uncut": (torch.bfloat16, torch.float16, 128, True),
    "d64-maskless": (torch.float32, torch.bfloat16, 64, False),
    "dense": (torch.bfloat16, torch.bfloat16, 128, False),
}


@pytest.mark.parametrize(
    ("family", "case"),
    [(family, case) for family in FAMILIES for case in ROUTE_CASES if (family, case) != ("kda", "d64-maskless")],
)
@torch.no_grad()
def test_paged_routes_match_unpaged_chunk(family, checkpoint_backend, case, request) -> None:
    pool_dtype, io_dtype, dim, masked = ROUTE_CASES[case]
    paged, chunk = paged_operations(family)
    opts = _options(family, checkpoint_backend)
    io_dtype = _io_dtype(family, checkpoint_backend, io_dtype)
    if case == "dense":
        # Dense batches lower to packed sequences; no seed mask resumes every route.
        batch, tokens = 3, 65
        inputs = _inputs(family, tokens, io_dtype, batch=batch)
        routes = torch.tensor([3, 1, 2], dtype=torch.int32, device="cuda")
        packed = tuple(x.reshape(1, batch * tokens, *x.shape[2:]) for x in inputs)
        cu = cumulative_sequence_offsets([tokens] * batch)
        end = batch * tokens
        storage = pool = torch.randn(4, HEADS, dim, dim, device="cuda", dtype=pool_dtype) * 0.1
        has_initial = None
        kwargs = {}
    else:
        padding = _uncut_sequences() - len(LENGTHS) if case == "uncut" else 0
        lengths = LENGTHS + (0,) * padding
        end = sum(lengths)
        inputs = _inputs(family, end + SPARE_TOKENS, io_dtype, dim=dim)
        packed = tuple(x[:, :end] for x in inputs)
        if checkpoint_backend == "warpdrive":
            # Warpdrive zeroes null-route rows whatever their tokens hold; the fused path masks
            # them by multiplication, so NaN tokens give NaN rows there.
            for x in inputs:
                x[:, sum(LENGTHS[:3]) : sum(LENGTHS[:5])] = torch.nan
        cu = cumulative_sequence_offsets(lengths)
        routes = torch.tensor(ROUTES + (0,) * padding, dtype=torch.int32, device="cuda")
        has_initial = torch.tensor([not fresh for fresh in FRESH] + [True] * padding, device="cuda")
        storage, pool = strided_state_pool(7, HEADS, dim, dim, prefix=0, suffix=32, dtype=pool_dtype)
        storage.mul_(0.1)
        pool[0] = 7.0
        pool[[1, 6] if masked else [6]] = torch.nan
        if not masked:
            has_initial = None
        kwargs = {"cu_seqlens": cu, "has_initial_state": has_initial}
    expected_storage = storage.clone()
    expected_pool = expected_storage.as_strided(pool.shape, pool.stride(), pool.storage_offset())
    expected, _ = paged_chunk_reference(chunk, packed, cu, expected_pool, routes, has_initial, opts)
    # Padded Q/K/V token rows give the bits of compact ones; NaN-filled allocations show any
    # unwritten row up to the last sequence's end.
    q, k, v, gate, beta = inputs
    q, k, v = map(token_strided_like, (q, k, v))
    request.getfixturevalue("nan_filled_empty")
    output = paged(q, k, v, gate, beta, pool, routes, kernel_options=opts, **kwargs)
    assert output.dtype == io_dtype and output.shape == v.shape
    assert_bitwise(output.flatten(0, 1)[:end], expected.flatten(0, 1), "output")
    assert torch.equal(storage.isnan(), expected_storage.isnan())
    assert_bitwise(storage.nan_to_num(), expected_storage.nan_to_num(), "pool and page padding")


@pytest.mark.parametrize("family", FAMILIES)
@torch.no_grad()
def test_paged_routes_past_compaction_capacity(family, requires_blackwell) -> None:
    """More sequences than the warpdrive order pass compacts fall back to the full work table,
    which still clears fresh empties and keeps resumed ones."""
    pytest.importorskip("cutlass.cute")
    from attn_gym.linear._delta_rule.warpdrive.work_tables import ORDER_CAPACITY

    paged, chunk = paged_operations(family)
    count = ORDER_CAPACITY + 3
    lengths = [64, 48] + [0] * (count - 2)
    routes = torch.zeros(count, dtype=torch.int32, device="cuda")
    routes[:2] = torch.tensor([1, 2])
    routes[count // 2], routes[-1] = 3, 4  # empty resumed, empty fresh
    fresh = torch.zeros(count, dtype=torch.bool, device="cuda")
    fresh[1] = fresh[-1] = True
    inputs = _inputs(family, sum(lengths), torch.bfloat16)
    cu = cumulative_sequence_offsets(lengths)
    pool = torch.randn(5, HEADS, 128, 128, device="cuda")
    pool[0] = torch.nan
    expected_pool = pool.clone()
    opts = _options(family, "warpdrive")
    expected, _ = paged_chunk_reference(chunk, inputs, cu, expected_pool, routes, ~fresh, opts)
    assert torch.count_nonzero(expected_pool[4]) == 0 and torch.equal(expected_pool[3], pool[3])
    output = paged(*inputs, pool, routes, cu_seqlens=cu, has_initial_state=~fresh, kernel_options=opts)
    assert_bitwise(output, expected, "output")
    torch.testing.assert_close(pool, expected_pool, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("family", FAMILIES)
@torch.no_grad()
def test_paged_compiled_graph_replays_new_routes(family, checkpoint_backend) -> None:
    """A fullgraph-compiled call into a strided BF16 pool (GDN at K=V=64) matches eager, then
    replays a CUDA graph with new routes, seed flags, offsets, values and pool contents."""
    paged, _ = paged_operations(family)
    opts = _options(family, checkpoint_backend)
    dim = 64 if family == "gdn" else 128
    q, k, v, gate, beta = _inputs(family, 192, torch.bfloat16, dim=dim)
    cu = cumulative_sequence_offsets([65, 127])
    routes = torch.tensor([2, 1], dtype=torch.int32, device="cuda")
    resumed = torch.tensor([True, False], device="cuda")
    storage, pool = strided_state_pool(4, HEADS, dim, dim, prefix=0, dtype=torch.bfloat16)
    storage.mul_(0.01)

    @torch.compile(fullgraph=True)
    def compiled(pool, routes, resumed, cu):
        return paged(q, k, v, gate, beta, pool, routes, cu_seqlens=cu, has_initial_state=resumed, kernel_options=opts)

    def eager(initial):
        expected = initial.clone()
        expected_pool = expected.as_strided(pool.shape, pool.stride(), pool.storage_offset())
        output = paged(
            q, k, v, gate, beta, expected_pool, routes, cu_seqlens=cu, has_initial_state=resumed, kernel_options=opts
        )
        return output, expected

    initial = storage.clone()
    assert_bitwise((compiled(pool, routes, resumed, cu), storage), eager(initial), "compiled output and pool")
    storage.copy_(initial)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = compiled(pool, routes, resumed, cu)
    routes.copy_(routes.new_tensor([3, 2]))
    resumed.copy_(resumed.new_tensor([False, True]))
    cu.copy_(cumulative_sequence_offsets([128, 64]))
    v.mul_(0.75)
    storage.copy_(initial).add_(0.01)
    initial = storage.clone()
    graph.replay()
    assert_bitwise((captured, storage), eager(initial), "replayed output and pool")


@pytest.mark.parametrize("family", FAMILIES)
def test_paged_rejects_autograd_and_unsupported_pools(family, checkpoint_backend) -> None:
    paged, _ = paged_operations(family)
    opts = _options(family, checkpoint_backend)
    q, k, v, gate, beta = _inputs(family, 64, torch.bfloat16)
    routes = torch.ones(1, dtype=torch.int32, device="cuda")
    pool = torch.zeros(2, HEADS, 128, 128, device="cuda")
    with pytest.raises(RuntimeError, match="inference-only"):
        paged(q.requires_grad_(), k, v, gate, beta, pool, routes, kernel_options=opts)
    q = q.detach()
    with torch.no_grad():
        with pytest.raises(TypeError, match="float32 or bfloat16"):
            paged(q, k, v, gate, beta, pool.half(), routes, kernel_options=opts)
        with pytest.raises(ValueError, match="paged state pool must have shape"):
            paged(q, k, v, gate, beta, pool[:, :, :-1], routes, kernel_options=opts)
        with pytest.raises(ValueError, match="state pool must be on q.device"):
            paged(q, k, v, gate, beta, pool.cpu(), routes, kernel_options=opts)
        with pytest.raises(ValueError, match="state_indices must be"):
            paged(q, k, v, gate, beta, pool, routes.long(), kernel_options=opts)
    assert torch.count_nonzero(pool) == 0


@pytest.mark.parametrize("family", FAMILIES)
def test_warpdrive_driver_rejects_paged_split_and_final_state(family, requires_blackwell) -> None:
    """The driver's paged mode advances slots in place: it has no split or final-state output.
    GDN's driver also rejects a seed mask without routes."""
    pytest.importorskip("cutlass.cute")
    from attn_gym.linear._delta_rule.warpdrive.drivers import gdn, kda
    from attn_gym.linear.kda.validation import DEFAULT_INTRA_CHUNK_DTYPES

    q, k, v, gate, beta = (x[0] for x in _inputs(family, 64, torch.bfloat16))
    gate, beta = gate.float(), beta.float()
    args = (q, k, v, gate, beta, cumulative_sequence_offsets([64]))
    if family == "kda":
        forward, extra = kda.kda_forward, {"intra_chunk_dtypes": DEFAULT_INTRA_CHUNK_DTYPES}
    else:
        forward, extra = gdn.gdn_forward, {}
    pool = torch.zeros(2, HEADS, 128, 128, device="cuda")
    routes = torch.ones(1, dtype=torch.int32, device="cuda")
    for options in ({"output_final_state": True}, {"split": True}):
        with pytest.raises(ValueError, match="paged"):
            forward(*args, scale=1.0, initial_state=pool, state_indices=routes, **options, **extra)
    if family == "gdn":
        with pytest.raises(ValueError, match="requires state_indices"):
            forward(*args, scale=1.0, initial_state=pool[:1], has_initial_state=routes.bool())
