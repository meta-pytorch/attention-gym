"""Replay-backed paged chunk GDN and KDA: contracts both families share.

A slot carries its unfinished chunk's tokens in ``ReplayState``, so streamed prefill and decode
round exactly like one unsplit chunk call. Family-specific replay cases live in
``test_gdn_replay.py``, ``test_kda_replay_checkpoints.py`` and ``linear/test_kda_chunk_fused.py``.
"""

from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace

import pytest
import torch
from torch._dynamo.testing import CompileCounterWithBackend

from attn_gym._backends.triton import utils as triton_utils
from attn_gym.linear import ReplayState, StateCheckpoints, copy_replay_tails
from attn_gym.linear.kda import validation as kda_validation
from attn_gym.testing import (
    assert_bitwise,
    clone_replay_state,
    cumulative_sequence_offsets,
    int32_tensor,
    make_gdn_test_inputs,
    make_paged_test_inputs,
    paged_operations,
    zero_replay_state,
)
from attn_gym.testing.kda import make_kda_test_inputs

FAMILIES = ["gdn", "kda"]
HEADS = 2
pytestmark = pytest.mark.usefixtures("cuda")


def _key_heads(family: str) -> int | None:
    # GDN groups its two value heads over one key head, so its replay Q/K and V buffers differ in width.
    return 1 if family == "gdn" else None


def _inputs(family: str, tokens: int, batch: int = 1) -> tuple[torch.Tensor, ...]:
    return make_paged_test_inputs(family, tokens, batch=batch, heads=HEADS, key_heads=_key_heads(family))


def _replay(family: str, slots: int) -> ReplayState:
    return zero_replay_state(family, slots, HEADS, key_heads=_key_heads(family))


# Pinned plans: GDN's batch-invariant one, and KDA's default non-invariant one (shared prep included).
PINNED = {"gdn": {"batch_invariant": True}, "kda": {"schedule": "static", "autotune": False}}


def _assert_stream_matches_chunk(
    chunk: Callable,
    opts: dict[str, object],
    inputs: tuple[torch.Tensor, ...],
    pieces: list[torch.Tensor],
    pool: torch.Tensor,
    replay: ReplayState,
    slot: int,
) -> None:
    expected, _ = chunk(*inputs, kernel_options=opts)
    assert_bitwise(torch.cat(pieces, dim=1), expected, f"slot {slot} output")
    boundary = inputs[0].shape[1] // 64 * 64
    tail = inputs[0].shape[1] - boundary
    _, state = chunk(*(x[:, :boundary] for x in inputs), output_final_state=True, kernel_options=opts)
    assert_bitwise(pool[slot], state[0], f"slot {slot} state")
    assert replay.count[slot].item() == tail
    for cache, x in zip(replay[:-1], inputs, strict=True):
        assert_bitwise(cache[slot, :tail], x[0, boundary:].to(cache.dtype), f"slot {slot} replay tail")


@pytest.mark.parametrize("family", FAMILIES)
@torch.no_grad()
def test_replay_matches_full_chunk_across_batch_changes(family, checkpoint_backend, no_benchmarking) -> None:
    """A decodes across a chunk boundary while B waits, then both resume in reverse order."""
    paged, chunk = paged_operations(family)
    opts = {"backend": checkpoint_backend, "batch_invariant": True}
    a = _inputs(family, 131)
    b = _inputs(family, 70)
    pool = torch.zeros(3, HEADS, 128, 128, device="cuda")
    replay = _replay(family, 3)

    def advance(inputs, slots, lengths=None):
        cu = None if lengths is None else cumulative_sequence_offsets(lengths)
        return paged(*inputs, pool, int32_tensor(slots), cu_seqlens=cu, replay_state=replay, kernel_options=opts)

    first = [torch.cat((y[:, :29], x[:, :62]), dim=1) for x, y in zip(a, b, strict=True)]
    b_start, a_start = advance(first, [2, 1], [29, 62]).split([29, 62], dim=1)
    steps = [advance([x[:, t : t + 1] for x in a], [1]) for t in (62, 63)]
    last = [torch.cat((x[:, 64:], y[:, 29:]), dim=1) for x, y in zip(a, b, strict=True)]
    a_end, b_end = advance(last, [1, 2], [67, 41]).split([67, 41], dim=1)

    for slot, inputs, pieces in ((1, a, [a_start, *steps, a_end]), (2, b, [b_start, b_end])):
        _assert_stream_matches_chunk(chunk, opts, inputs, pieces, pool, replay, slot)


@pytest.mark.parametrize("failure", ["forward", "output"])
@torch.no_grad()
def test_replay_retry_after_failure(monkeypatch: pytest.MonkeyPatch, failure: str) -> None:
    """Failure to allocate the result or launch the forward must leave a retry undisturbed."""
    from attn_gym.linear.gdn import ops

    paged, _ = paged_operations("gdn")
    inputs = _inputs("gdn", 7)
    routes = int32_tensor([1, 2, 3, 4, 0, -1])
    offsets = cumulative_sequence_offsets([3, 0, 0, 2, 1, 1])
    resumed = torch.tensor([True, False, True, False, True, True], device="cuda")
    pool = torch.randn(6, HEADS, 128, 128, device="cuda")
    replay = _replay("gdn", 6)
    replay.count.fill_(62)

    def step(state: torch.Tensor, cache: ReplayState) -> torch.Tensor:
        return paged(
            *inputs,
            state,
            routes,
            cu_seqlens=offsets,
            has_initial_state=resumed,
            replay_state=cache,
            kernel_options={"backend": "fused", "batch_invariant": True},
        )

    empty = torch.empty

    def fail(*args, **kwargs):
        if failure == "output" and args != (inputs[2].shape,):
            return empty(*args, **kwargs)
        raise torch.OutOfMemoryError(failure)

    expected_pool, expected_replay = pool.clone(), clone_replay_state(replay)
    expected = step(expected_pool, expected_replay)
    with monkeypatch.context() as patch:
        if failure == "output":
            patch.setattr(torch, "empty", fail)
        else:
            patch.setattr(ops, "_paged_chunk_state_forward", fail)
        with pytest.raises(torch.OutOfMemoryError, match=failure):
            step(pool, replay)
    actual = step(pool, replay)
    assert_bitwise((actual, pool, *replay), (expected, expected_pool, *expected_replay), "retry")
    # Slot zero and the unused slot stay put. Empty fresh and resumed requests differ.
    assert replay.count.flatten().tolist() == [62, 1, 0, 62, 2, 62]


@torch.no_grad()
def test_gdn_replay_ragged_multi_token_steps_match_chunk(checkpoint_backend) -> None:
    """Ragged speculative verification steps (0-5 tokens per request) cross chunk boundaries."""
    paged, chunk = paged_operations("gdn")
    steps = [[3, 1, 0], [5, 4, 2], [1, 5, 5], [4, 1, 3]] * 7
    totals = [sum(lengths) for lengths in zip(*steps, strict=True)]
    streams = [
        make_gdn_test_inputs(total, key_heads=1, value_heads=HEADS, seed=70 + i)[:5] for i, total in enumerate(totals)
    ]
    opts = {"backend": checkpoint_backend, "batch_invariant": True}
    pool = torch.zeros(4, HEADS, 128, 128, device="cuda")
    replay = _replay("gdn", 4)
    slots = [2, 3, 1]
    routes = int32_tensor(slots)
    offsets = [0, 0, 0]
    outputs: list[list[torch.Tensor]] = [[], [], []]
    for step in steps:
        pieces = [[x[:, offsets[i] : offsets[i] + step[i]] for x in stream] for i, stream in enumerate(streams)]
        out = paged(
            *(torch.cat(rows, dim=1) for rows in zip(*pieces, strict=True)),
            pool,
            routes,
            cu_seqlens=cumulative_sequence_offsets(step),
            replay_state=replay,
            kernel_options=opts,
        )
        for i, piece in enumerate(out.split(step, dim=1)):
            outputs[i].append(piece)
            offsets[i] += step[i]
    for slot, inputs, pieces in zip(slots, streams, outputs, strict=True):
        _assert_stream_matches_chunk(chunk, opts, inputs, pieces, pool, replay, slot)


@torch.no_grad()
def test_warpdrive_kda_replay_without_batch_invariance_matches_chunk(requires_blackwell) -> None:
    """Unpinned warpdrive replay (shared KDA prep may run) matches one whole-stream chunk call."""
    pytest.importorskip("cutlass.cute")
    paged, chunk = paged_operations("kda")
    opts = {"backend": "warpdrive", "batch_invariant": False}
    inputs = make_kda_test_inputs(300, heads=HEADS, seed=131, gate_scale=0.1, normalize_qk=True)
    pool = torch.zeros(3, HEADS, 128, 128, device="cuda")
    replay = _replay("kda", 3)
    routes = int32_tensor([2])
    steps = ((0, 150), (150, 151), (151, 200), (200, 203), (203, 300))
    outputs = [
        paged(*(x[:, start:end] for x in inputs), pool, routes, kernel_options=opts, replay_state=replay)
        for start, end in steps
    ]
    _assert_stream_matches_chunk(chunk, opts, inputs, outputs, pool, replay, 2)


@pytest.mark.parametrize(
    ("family", "prefill", "total", "slots", "key_heads", "heads", "dim", "scale"),
    [
        ("gdn", 125, 132, (3, 1), 2, 4, 128, 0.2),
        ("gdn", 61, 68, (0, 2, -1), 2, 2, 64, None),
        ("kda", 1, 7, (2,), None, 2, 128, None),
        ("kda", 63, 75, (2,), None, 2, 128, None),
        ("kda", 125, 131, (3, 0, 1), None, 2, 128, None),
        ("kda", 128, 139, (2,), None, 2, 128, None),
    ],
    ids=[
        "gdn-grouped-multi-chunk-scale",
        "gdn-d64-null-routes",
        "kda-decode-from-fresh-slot",
        "kda-decode-across-boundary",
        "kda-prefill-tail-null-route",
        "kda-multiple-chunks-on-boundary",
    ],
)
@torch.no_grad()
def test_replay_matches_unsplit_chunk(
    family: str,
    checkpoint_backend: str,
    prefill: int,
    total: int,
    slots: tuple[int, ...],
    key_heads: int | None,
    heads: int,
    dim: int,
    scale: float | None,
) -> None:
    """A fresh prefill, then token-by-token decode, matches one unsplit chunk call bit for bit. Fresh
    routes read neither their stale slot nor its replay tail; null routes zero their rows, and the
    other slots keep their state and replay buffers."""
    paged, chunk = paged_operations(family)
    opts = {"backend": checkpoint_backend, **PINNED[family]}
    scaled = {} if scale is None else {"scale": scale}
    inputs = make_paged_test_inputs(family, total, batch=len(slots), heads=heads, key_heads=key_heads, dim=dim)
    expected, _ = chunk(*inputs, kernel_options=opts, **scaled)
    routes = int32_tensor(slots)
    null = routes <= 0
    expected[null] = 0
    num_slots = max(slots) + 1
    pool = torch.randn(num_slots, heads, dim, dim, device="cuda")
    replay = zero_replay_state(family, num_slots, heads, dim, key_heads=key_heads)
    for cache in replay[:-1]:
        cache.fill_(float("nan"))
    replay.count.fill_(7)
    active_slots = [slot for slot in slots if slot > 0]
    active = torch.tensor(active_slots, device="cuda", dtype=torch.long)
    untouched = torch.tensor([s for s in range(num_slots) if s not in active_slots], device="cuda", dtype=torch.long)
    pool[active] = float("nan")
    before = [tensor[untouched].clone() for tensor in (pool, *replay)]

    windows = [(0, prefill, null)] + [(t, t + 1, None) for t in range(prefill, total)]
    outputs = [
        paged(
            *(x[:, start:stop] for x in inputs),
            pool,
            routes,
            has_initial_state=has_state,
            kernel_options=opts,
            replay_state=replay,
            **scaled,
        )
        for start, stop, has_state in windows
    ]
    assert_bitwise(torch.cat(outputs, dim=1), expected, "output")
    assert replay.count[active, 0].tolist() == [total % 64] * active.numel()
    boundary = total // 64 * 64
    if boundary:
        _, state = chunk(*(x[:, :boundary] for x in inputs), output_final_state=True, kernel_options=opts, **scaled)
        expected_state = state[~null]
    else:
        expected_state = torch.zeros_like(pool[active])
    assert_bitwise(pool[active], expected_state, "active slots")
    assert_bitwise([tensor[untouched] for tensor in (pool, *replay)], before, "untouched slots")


@pytest.mark.parametrize("mode", ["decode", "prefill"])
@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.usefixtures("fresh_compile_cache")
@torch.no_grad()
def test_replay_compile_and_cuda_graph(family, checkpoint_backend, mode) -> None:
    """A dynamic fullgraph compile and a CUDA graph match eager after the routes, offsets and replay
    counts change, and a second shape matches too. KDA runs its default, non-invariant plan (shared
    prep included), which may pick another plan, and so another frame, for the second shape; GDN runs
    the batch-invariant plan, which reuses the one frame."""
    paged, _ = paged_operations(family)
    decode = mode == "decode"
    q, k, v, gate, beta = _inputs(family, 1 if decode else 70, batch=3 if decode else 1)
    routes = int32_tensor([3, 1, 4] if decode else [2, 3])
    cu = None if decode else int32_tensor([0, 30, 70])
    resumed = None if decode else torch.ones(2, device="cuda", dtype=torch.bool)
    shape = (6, HEADS, 128, 128)
    initial_state = torch.zeros(shape, device="cuda") if decode else torch.randn(shape, device="cuda") * 0.01
    initial_replay = _replay(family, 6)
    if not decode:
        for cache, tokens in zip(initial_replay[:-1], _inputs(family, 64, batch=6), strict=True):
            cache.copy_(tokens)
        initial_replay.count[3] = 48
    opts = {"backend": checkpoint_backend, **PINNED[family]}

    def run(q, k, v, gate, beta, state_cache, routes, replay, cu, resumed):
        return paged(
            q,
            k,
            v,
            gate,
            beta,
            state_cache,
            routes,
            cu_seqlens=cu,
            has_initial_state=resumed,
            kernel_options=opts,
            replay_state=replay,
        )

    counter = CompileCounterWithBackend("inductor")
    compiled = torch.compile(run, backend=counter, fullgraph=True, dynamic=True)
    compiled(q, k, v, gate, beta, initial_state.clone(), routes, clone_replay_state(initial_replay), cu, resumed)
    torch.cuda.synchronize()
    graph_state, graph_replay = initial_state.clone(), clone_replay_state(initial_replay)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_output = run(q, k, v, gate, beta, graph_state, routes, graph_replay, cu, resumed)

    graph_state.copy_(initial_state)
    for destination, source in zip(graph_replay, initial_replay, strict=True):
        destination.copy_(source)
    if decode:
        routes.copy_(int32_tensor([4, 2, 5]))
        v.mul_(0.75)
    else:
        routes.copy_(int32_tensor([3, 2]))
        cu.copy_(int32_tensor([0, 16, 70]))
        graph_replay.count[2] = 32
        graph_replay.count[3] = 16
    eager_state, compiled_state = graph_state.clone(), graph_state.clone()
    eager_replay, compiled_replay = clone_replay_state(graph_replay), clone_replay_state(graph_replay)
    expected = run(q, k, v, gate, beta, eager_state, routes, eager_replay, cu, resumed)
    actual = compiled(q, k, v, gate, beta, compiled_state, routes, compiled_replay, cu, resumed)
    graph.replay()
    eager = (expected, eager_state, *eager_replay)
    assert_bitwise((actual, compiled_state, *compiled_replay), eager, "compiled")
    assert_bitwise((graph_output, graph_state, *graph_replay), eager, "graph")

    if decode:
        inputs = _inputs(family, 1, batch=5)
        routes = int32_tensor([1, 2, 3, 4, 5])
        cu = resumed = None
        slots = 7
    else:
        inputs = _inputs(family, 140)
        routes = int32_tensor([1, 2])
        cu = int32_tensor([0, 64, 140])
        resumed = torch.ones(2, device="cuda", dtype=torch.bool)
        slots = 4
    eager_state, compiled_state = (torch.zeros(slots, HEADS, 128, 128, device="cuda") for _ in range(2))
    eager_replay, compiled_replay = _replay(family, slots), _replay(family, slots)
    expected = run(*inputs, eager_state, routes, eager_replay, cu, resumed)
    actual = compiled(*inputs, compiled_state, routes, compiled_replay, cu, resumed)
    assert_bitwise((actual, compiled_state, *compiled_replay), (expected, eager_state, *eager_replay), "second shape")
    if family == "gdn":
        assert counter.frame_count == 1


@pytest.mark.parametrize("family", FAMILIES)
@torch.no_grad()
def test_replay_rejects_routes_aliasing_the_state_pool(family) -> None:
    """Replay writes the pool while it still reads the routes, so routes stored inside the pool
    are rejected before anything is mutated. Both backends share the replay pack step that
    checks this."""
    paged, _ = paged_operations(family)
    inputs = _inputs(family, 1, batch=2)
    pool = torch.zeros(4, HEADS, 128, 128, device="cuda")
    routes = pool.view(torch.int32).view(-1)[-2:]
    routes.copy_(int32_tensor([3, 1]))
    replay = _replay(family, 4)
    replay.count.fill_(5)
    before = [tensor.clone() for tensor in (pool, *replay)]
    with pytest.raises(ValueError, match="state_cache must not alias state_indices"):
        paged(*inputs, pool, routes, replay_state=replay)
    assert_bitwise((pool, *replay), before, "state")


@pytest.fixture
def ampere_device(monkeypatch: pytest.MonkeyPatch) -> None:
    """Report SM80 to the KDA checks and the TMA gate; Triton still compiles for the real GPU."""
    for module in (triton_utils, kda_validation):
        monkeypatch.setattr(module, "get_device_properties", lambda device: SimpleNamespace(major=8, minor=0))


@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
@pytest.mark.parametrize("with_replay", [False, True], ids=["plain", "replay"])
@torch.no_grad()
def test_unsupported_persistent_schedule_leaves_paged_state_unchanged(
    ampere_device, fresh_compile_cache, with_replay, compiled
) -> None:
    """SM80 has no persistent output kernel. The call must say so before its recurrence advances
    the pool and the checkpoint slots, or a retry would start from the wrong state."""
    paged, _ = paged_operations("kda")
    inputs = _inputs("kda", 200)
    pool = torch.randn(5, HEADS, 128, 128, device="cuda")
    replay = _replay("kda", 5) if with_replay else None

    def run(schedule):
        return paged(
            *inputs,
            pool,
            int32_tensor([1, 2]),
            cu_seqlens=cumulative_sequence_offsets([70, 130]),
            replay_state=replay,
            state_checkpoints=StateCheckpoints(pool, int32_tensor([64, 64]), int32_tensor([3, 4])),
            kernel_options={"backend": "fused", "autotune": False, "schedule": schedule},
        )

    if compiled:
        run = torch.compile(run, fullgraph=True)
    state = (pool, *(replay or ()))
    before = [tensor.clone() for tensor in state]
    with pytest.raises(Exception, match="persistent") as error:
        run("persistent")
    assert_bitwise(state, before, "state")
    assert "'fused' backend requires CUDA capability 9.0" in str(error.value)
    run("static")
    assert all(not torch.equal(slot, old) for slot, old in zip(pool[1:], before[0][1:], strict=True))


@pytest.mark.parametrize("family", FAMILIES)
def test_copy_replay_tails_reuses_binary_across_packed_shapes(family, triton_compiles) -> None:
    """One binary copies exact tail rows for 1, a multiple of 16 and an odd count of sequences and
    of slots, with a token-innermost feature stride that scales with the packed length."""
    for lengths, capacity in (([1], 3), ([2] * 16, 48), ([2] * 16 + [3], 35)):
        sequences = len(lengths)
        inputs = tuple(t.movedim(1, -1).contiguous().movedim(-1, 1) for t in _inputs(family, sum(lengths)))
        replay = _replay(family, capacity)
        replay.count.view(-1).copy_(int32_tensor([0] + [63] * sequences + [37] * (capacity - sequences - 1)))
        sources = torch.arange(1, sequences + 1, device="cuda", dtype=torch.int32)
        destinations = sources + sequences
        copy_replay_tails(
            replay,
            inputs,
            cu_seqlens=cumulative_sequence_offsets(lengths),
            state_indices=sources,
            checkpoint_positions=int32_tensor(lengths),
            checkpoint_slots=destinations,
        )
        assert replay.count.view(-1)[destinations.long()].tolist() == [n - 1 for n in lengths]
        start = 0
        for destination, length in zip(destinations.tolist(), lengths, strict=True):
            for cache, source in zip(replay[:-1], inputs, strict=True):
                expected = source[0, start + 1 : start + length].to(cache.dtype)
                assert_bitwise(cache[destination, : length - 1], expected, "replay tail")
            start += length
    assert triton_compiles.total() == 1
