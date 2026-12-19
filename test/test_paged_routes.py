"""Routing contract of the paged chunk GDN and KDA prefill on every backend.

Each call matches the unpaged chunk call on gathered seeds bit for bit (``paged_chunk_reference``):
resumed routes seed from their slot, fresh routes from zeros without reading their stale slot,
empty fresh routes clear their slot, empty resumed routes keep it, and null (non-positive) routes
zero their output rows and never read or write any slot. Caller-owned outputs live in
``test_paged_out.py``, checkpoints in ``test_state_checkpoints.py``, chained plans in
``test_wd_paged_chain.py`` and pool storage layouts in ``test_wd_paged_pools.py``.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

import pytest
import torch

from attn_gym.testing import (
    assert_bitwise,
    cumulative_sequence_offsets,
    int32_tensor,
    make_gdn_test_inputs,
    make_paged_test_inputs,
    paged_chunk_reference,
    paged_operations,
    sentinel_state_checkpoints,
    strided_state_pool,
    token_strided_like,
    uncut_sequence_count,
)
from attn_gym.testing.kda import make_kda_test_inputs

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


# (pool dtype, I/O dtype, head width, seed mask). The short pack runs warpdrive's d_v split (KDA: the
# prep-fed split), the padded one the uncut plan; trailing null empties pad it. Pool and I/O dtypes
# run on a diagonal, plus FP16 I/O on KDA's prep-fed split kernel. BF16 pools on the split plans are
# compared against an FP32 pool in ``test_bf16_pool_replays_changed_routes_without_copying``.
ROUTE_CASES = {
    "split": (torch.float32, torch.bfloat16, 128, True),
    "split-fp16": (torch.float32, torch.float16, 128, True),
    "uncut": (torch.bfloat16, torch.float16, 128, True),
    "d64-maskless": (torch.float32, torch.bfloat16, 64, False),
    "dense": (torch.bfloat16, torch.bfloat16, 128, False),
}


@pytest.mark.parametrize(
    ("family", "case"),
    [
        (family, case)
        for family in FAMILIES
        for case in ROUTE_CASES
        if (family, case) not in {("kda", "d64-maskless"), ("gdn", "split-fp16")}
    ],
)
@torch.no_grad()
def test_paged_routes_match_unpaged_chunk(family, checkpoint_backend, case, request) -> None:
    pool_dtype, io_dtype, dim, masked = ROUTE_CASES[case]
    if case == "split-fp16" and checkpoint_backend == "fused":
        pytest.skip("the prep-fed split kernel is warpdrive's")
    paged, chunk = paged_operations(family)
    opts = _options(family, checkpoint_backend)
    io_dtype = _io_dtype(family, checkpoint_backend, io_dtype)
    if case == "dense":
        # Dense batches lower to packed sequences; no seed mask resumes every route.
        batch, tokens = 3, 65
        inputs = _inputs(family, tokens, io_dtype, batch=batch)
        routes = int32_tensor([3, 1, 2])
        packed = tuple(x.reshape(1, batch * tokens, *x.shape[2:]) for x in inputs)
        cu = cumulative_sequence_offsets([tokens] * batch)
        end = batch * tokens
        storage = pool = torch.randn(4, HEADS, dim, dim, device="cuda", dtype=pool_dtype) * 0.1
        has_initial = None
        kwargs = {}
    else:
        padding = uncut_sequence_count() - len(LENGTHS) if case == "uncut" else 0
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
        routes = int32_tensor(ROUTES + (0,) * padding)
        has_initial = torch.tensor([not fresh for fresh in FRESH] + [True] * padding, device="cuda") if masked else None
        storage, pool = strided_state_pool(7, HEADS, dim, dim, prefix=0, suffix=32, dtype=pool_dtype)
        storage.mul_(0.1)
        pool[0] = 7.0
        pool[[1, 6] if masked else [6]] = torch.nan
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
    assert output.shape == v.shape
    assert_bitwise(output.flatten(0, 1)[:end], expected.flatten(0, 1), "output")
    assert_bitwise(storage, expected_storage, "pool and page padding")


def _paged_forward(family: str, backend: str, *, batch_invariant: bool) -> Callable[..., torch.Tensor]:
    """The internal forward exposes commit_boundary, unlike the public paged operation."""
    if backend == "warpdrive":
        from attn_gym.linear.gdn.impl import warpdrive as gdn
        from attn_gym.linear.kda.impl import warpdrive as kda

        if family == "gdn":
            return partial(gdn._paged_chunk_state_forward, scale=128**-0.5, batch_invariant=batch_invariant)
        return partial(
            kda._paged_chunk_state_forward,
            scale=128**-0.5,
            intra_chunk_dtypes="tf32+bf16",
            batch_invariant=batch_invariant,
        )

    from attn_gym.linear.gdn import ops
    from attn_gym.linear.kda.impl import fused

    if family == "gdn":
        return partial(ops._paged_chunk_state_forward, scale=128**-0.5, autotune=False)
    return partial(fused._paged_chunk_state_forward, schedule=fused.ScheduleRequest.AUTO, autotune=False)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("layout", ["dense", "packed", "busy"])
@pytest.mark.parametrize("pool_dtype", [torch.float32, torch.bfloat16])
@torch.no_grad()
def test_paged_commit_boundary_contract(family, checkpoint_backend, layout, pool_dtype) -> None:
    """Commit the last complete chunk, not the exit state. Without a complete chunk a resumed
    slot stays untouched and a fresh slot clears. Outputs and checkpoints still match chunk."""
    packed = layout != "dense"
    heads = 4 if family == "gdn" else 1
    checkpoints = None
    if layout == "busy":
        # 64 x 8 heads selects unsplit V on warpdrive. Put both boundaries past Triton's
        # first wave so the persistent workers, not the primary grid, commit them.
        heads = 8
        lengths = [17] * 62 + [65, 64]
        routes = list(range(1, len(lengths) + 1))
        resumed = [True] * len(lengths)
    elif packed:
        lengths = [64, 96, 128, 32, 32, 0, 0, 64, 160]
        routes = [1, 2, 3, 4, 5, 6, 7, 0, 8]
        resumed = [True, False, True, False, True, False, True, True, True]
        # Slot 2 checkpoints at its commit boundary; slot 3 ends on a boundary; slot 8
        # checkpoints at 64 and commits 128, two interior boundaries of one sequence.
        checkpoints = sentinel_state_checkpoints([0, 64, 64, 0, 0, 0, 0, 0, 64], (heads, 128, 128))
    else:
        lengths = [96] * 3
        routes = [1, 2, 0]
        resumed = [True, False, True]

    tokens, batch = (sum(lengths), 1) if packed else (lengths[0], len(lengths))
    if family == "gdn":
        inputs = make_gdn_test_inputs(tokens, batch=batch, key_heads=2, value_heads=heads, seed=123)[:5]
    else:
        inputs = make_kda_test_inputs(tokens, batch=batch, heads=heads, seed=127)
    pool = torch.randn(max(routes) + 2, heads, 128, 128, device="cuda", dtype=pool_dtype) * 0.05
    for slot, resume in zip(routes, resumed, strict=True):
        if slot > 0 and not resume:
            pool[slot].fill_(torch.nan)
    initial = pool.clone()
    forward = _paged_forward(family, checkpoint_backend, batch_invariant=True)
    actual = forward(
        *inputs,
        pool,
        int32_tensor(routes),
        cu_seqlens=cumulative_sequence_offsets(lengths) if packed else None,
        has_initial_state=torch.tensor(resumed, device="cuda"),
        state_checkpoints=checkpoints,
        commit_boundary=True,
    )

    _, chunk = paged_operations(family)
    opts = {"backend": checkpoint_backend, "batch_invariant": True}
    # Compare each request independently, including requests past the first wave.
    streams = [x.flatten(0, 1).split(lengths) for x in (*inputs, actual)]
    for idx, (length, slot, resume) in enumerate(zip(lengths, routes, resumed, strict=True)):
        *sequence, output = [stream[idx].unsqueeze(0) for stream in streams]
        if slot <= 0:
            assert torch.all(output == 0)
            continue
        seed = initial[slot : slot + 1].float() if resume else None
        if length:
            expected, _ = chunk(*sequence, initial_state=seed, kernel_options=opts)
            assert_bitwise(output, expected, f"slot {slot} output")
        boundary = length // 64 * 64
        if boundary:
            _, state = chunk(
                *(x[:, :boundary] for x in sequence), initial_state=seed, output_final_state=True, kernel_options=opts
            )
            assert_bitwise(pool[slot], state[0].to(pool_dtype), f"slot {slot} boundary")
        elif resume:
            assert_bitwise(pool[slot], initial[slot], f"slot {slot} resumed")
        else:
            assert torch.all(pool[slot] == 0)
        position = 0 if checkpoints is None else int(checkpoints.checkpoint_positions[idx])
        if position:
            _, state = chunk(
                *(x[:, :position] for x in sequence), initial_state=seed, output_final_state=True, kernel_options=opts
            )
            saved = checkpoints.state_pool[int(checkpoints.checkpoint_slots[idx])]
            assert_bitwise(saved, state[0], f"slot {slot} checkpoint")
    assert_bitwise(pool[[0, -1]], initial[[0, -1]], "guard slots")


@pytest.mark.parametrize(
    ("family", "lengths", "heads", "shared_prep"),
    [("gdn", [2048 + 33], 1, False), ("kda", [4096 + 33], 1, False), ("kda", [96, 160], 2, True)],
    ids=["gdn-chain-shape", "kda-chain-shape", "kda-shared-prep"],
)
@torch.no_grad()
def test_warpdrive_commit_boundary_without_batch_invariance(
    family, lengths, heads, shared_prep, requires_blackwell, monkeypatch
) -> None:
    """Unpinned warpdrive commits the state a checkpoint would save under the same plan:
    shared prep for a small KDA pack, or a piece chain for a long sequence."""
    pytest.importorskip("cutlass.cute")
    from attn_gym.linear._delta_rule.warpdrive.drivers import gdn, kda

    if family == "gdn":
        driver = gdn
        inputs = make_gdn_test_inputs(lengths, key_heads=1, value_heads=heads, seed=141)[:5]
    else:
        driver = kda
        inputs = make_kda_test_inputs(sum(lengths), heads=heads, seed=141, gate_scale=0.1, normalize_qk=True)
    plan = driver.ForwardPlan.build(sum(lengths), len(lengths), heads, 128, inputs[0].device)
    assert (plan.chain is None) == shared_prep
    routes = int32_tensor(list(range(1, len(lengths) + 1)))
    pool = torch.randn(len(lengths) + 1, heads, 128, 128, device="cuda") * 0.05
    common = {"cu_seqlens": cumulative_sequence_offsets(lengths), "has_initial_state": None}
    committed = pool.clone()
    forward = _paged_forward(family, "warpdrive", batch_invariant=False)
    with monkeypatch.context() as patch:
        if shared_prep:
            prep_calls = []
            build = driver.build_warmup_forward
            patch.setattr(driver, "build_warmup_forward", lambda **kw: prep_calls.append(kw["prep"]) or build(**kw))
        else:
            patch.setattr(driver, "build_warmup_forward", lambda **kw: pytest.fail("commit_boundary dropped the chain"))
        output = forward(*inputs, committed, routes, commit_boundary=True, **common)
    if shared_prep:
        assert prep_calls == [True]
    checkpoints = sentinel_state_checkpoints([n // 64 * 64 for n in lengths], (heads, 128, 128))
    expected = forward(*inputs, pool.clone(), routes, state_checkpoints=checkpoints, **common)
    assert_bitwise(output, expected, "output")
    assert_bitwise(committed[1:], checkpoints.state_pool[1 : len(lengths) + 1], "boundary states")


@pytest.mark.parametrize("num_sequences", [5, 300, 2100])
@torch.no_grad()
def test_warpdrive_gdn_commit_uniform_pack_matches_ordered_table(
    requires_blackwell, deterministic_algorithms, monkeypatch, num_sequences
) -> None:
    """Whole 64-token sequences commit their exit state, so the uniform commit table spread
    over several CTAs (past 512 and 4096 items here) must match the plain ordered table."""
    pytest.importorskip("cutlass.cute")
    forward = _paged_forward("gdn", "warpdrive", batch_invariant=True)
    inputs = make_gdn_test_inputs(64 * num_sequences, key_heads=1, value_heads=2, seed=131)[:5]
    cu = torch.arange(0, 64 * num_sequences + 1, 64, device="cuda", dtype=torch.int32)
    routes = torch.arange(1, num_sequences + 1, device="cuda", dtype=torch.int32)
    pool = torch.randn(num_sequences + 1, 2, 128, 128, device="cuda") * 0.05
    has_init = torch.arange(num_sequences, device="cuda") % 3 != 0
    # Fill fresh allocations so a table row the spread build skips cannot reuse the plain run's.
    monkeypatch.setattr(torch.utils.deterministic, "fill_uninitialized_memory", True)
    expected_pool = pool.clone()
    expected = forward(*inputs, expected_pool, routes, cu_seqlens=cu, has_initial_state=has_init)
    actual = forward(*inputs, pool, routes, cu_seqlens=cu, has_initial_state=has_init, commit_boundary=True)
    assert_bitwise((actual, pool), (expected, expected_pool), "output and pool")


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
    routes[:2] = int32_tensor([1, 2])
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
    output = paged(*inputs, pool, routes, cu_seqlens=cu, has_initial_state=~fresh, kernel_options=opts)
    assert_bitwise(output, expected, "output")
    assert_bitwise(pool, expected_pool, "pool")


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
    routes = int32_tensor([2, 1])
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
        with pytest.raises(ValueError, match="state pool must be on the inputs' device"):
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
        with pytest.raises(ValueError, match="no final state"):
            forward(*args, scale=1.0, initial_state=pool, state_indices=routes, **options, **extra)
    if family == "gdn":
        with pytest.raises(ValueError, match="requires state_indices"):
            forward(*args, scale=1.0, initial_state=pool[:1], has_initial_state=routes.bool())
