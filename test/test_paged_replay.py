"""Replay-backed paged chunk GDN and KDA: contracts both families share.

A slot carries its unfinished chunk's tokens in ``ReplayState``, so streamed prefill and decode
round exactly like one unsplit chunk call. Family-specific replay cases live in
``test_gdn_replay.py``, ``test_kda_replay_checkpoints.py`` and ``linear/test_kda_chunk_fused.py``.
"""

from __future__ import annotations

import pytest
import torch
from torch._dynamo.testing import CompileCounterWithBackend

from attn_gym.linear import copy_replay_tails
from attn_gym.testing import (
    assert_bitwise,
    clone_replay_state,
    cumulative_sequence_offsets,
    make_paged_test_inputs,
    paged_operations,
    zero_replay_state,
)

FAMILIES = ["gdn", "kda"]
HEADS = 2
pytestmark = pytest.mark.usefixtures("cuda")


def _int32(values: list[int]) -> torch.Tensor:
    return torch.tensor(values, device="cuda", dtype=torch.int32)


def _key_heads(family: str) -> int | None:
    # GDN groups its two value heads over one key head, so its replay Q/K and V buffers differ in width.
    return 1 if family == "gdn" else None


def _inputs(family: str, tokens: int, batch: int = 1) -> tuple[torch.Tensor, ...]:
    return make_paged_test_inputs(family, tokens, batch=batch, heads=HEADS, key_heads=_key_heads(family))


def _replay(family: str, slots: int):
    return zero_replay_state(family, slots, HEADS, key_heads=_key_heads(family))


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
        return paged(*inputs, pool, _int32(slots), cu_seqlens=cu, replay_state=replay, kernel_options=opts)

    first = [torch.cat((y[:, :29], x[:, :62]), dim=1) for x, y in zip(a, b, strict=True)]
    b_start, a_start = advance(first, [2, 1], [29, 62]).split([29, 62], dim=1)
    steps = [advance([x[:, t : t + 1] for x in a], [1]) for t in (62, 63)]
    last = [torch.cat((x[:, 64:], y[:, 29:]), dim=1) for x, y in zip(a, b, strict=True)]
    a_end, b_end = advance(last, [1, 2], [67, 41]).split([67, 41], dim=1)

    for slot, inputs, pieces in ((1, a, [a_start, *steps, a_end]), (2, b, [b_start, b_end])):
        expected, _ = chunk(*inputs, kernel_options=opts)
        assert_bitwise(torch.cat(pieces, dim=1), expected, f"slot {slot} output")
        boundary = inputs[0].shape[1] // 64 * 64
        tail = inputs[0].shape[1] - boundary
        _, state = chunk(*(x[:, :boundary] for x in inputs), output_final_state=True, kernel_options=opts)
        assert_bitwise(pool[slot], state[0], f"slot {slot} state")
        assert replay.count[slot].item() == tail
        for cache, x in zip(replay[:-1], inputs, strict=True):
            assert_bitwise(cache[slot, :tail], x[0, boundary:].to(cache.dtype), f"slot {slot} replay tail")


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
    routes = _int32([3, 1, 4] if decode else [2, 3])
    cu = None if decode else _int32([0, 30, 70])
    resumed = None if decode else torch.ones(2, device="cuda", dtype=torch.bool)
    initial_state = torch.randn(6, HEADS, 128, 128, device="cuda") * (0.0 if decode else 0.01)
    initial_replay = _replay(family, 6)
    if not decode:
        for cache, tokens in zip(initial_replay[:-1], _inputs(family, 64, batch=6), strict=True):
            cache.copy_(tokens)
        initial_replay.count[3] = 48
    pinned = {"batch_invariant": True} if family == "gdn" else {"schedule": "static", "autotune": False}
    opts = {"backend": checkpoint_backend, **pinned}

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
        routes.copy_(_int32([4, 2, 5]))
        v.mul_(0.75)
    else:
        routes.copy_(_int32([3, 2]))
        cu.copy_(_int32([0, 16, 70]))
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
        inputs, routes, cu, resumed, slots = (
            _inputs(family, 1, batch=5),
            _int32([1, 2, 3, 4, 5]),
            None,
            None,
            7,
        )
    else:
        inputs, routes, cu, slots = _inputs(family, 140), _int32([1, 2]), _int32([0, 64, 140]), 4
        resumed = torch.ones(2, device="cuda", dtype=torch.bool)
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
    are rejected before anything is mutated. Both backends share the replay prepare step that
    checks this."""
    paged, _ = paged_operations(family)
    inputs = _inputs(family, 1, batch=2)
    pool = torch.zeros(4, HEADS, 128, 128, device="cuda")
    routes = pool.view(torch.int32).view(-1)[-2:]
    routes.copy_(_int32([3, 1]))
    replay = _replay(family, 4)
    replay.count.fill_(5)
    before = [tensor.clone() for tensor in (pool, *replay)]
    with pytest.raises(ValueError, match="state_cache must not alias state_indices"):
        paged(*inputs, pool, routes, replay_state=replay)
    assert_bitwise((pool, *replay), before, "state")


@pytest.mark.parametrize("family", FAMILIES)
def test_copy_replay_tails_reuses_binary_across_packed_shapes(family, triton_compiles) -> None:
    """One binary copies exact tail rows for 1, a multiple of 16 and an odd count of sequences and
    of slots, with a token-innermost feature stride that scales with the packed length."""
    for lengths, capacity in (([1], 3), ([2] * 16, 48), ([2] * 16 + [3], 35)):
        sequences = len(lengths)
        inputs = tuple(t.movedim(1, -1).contiguous().movedim(-1, 1) for t in _inputs(family, sum(lengths)))
        replay = _replay(family, capacity)
        replay.count.view(-1).copy_(_int32([0] + [63] * sequences + [37] * (capacity - sequences - 1)))
        sources = torch.arange(1, sequences + 1, device="cuda", dtype=torch.int32)
        destinations = sources + sequences
        copy_replay_tails(
            replay,
            inputs,
            cu_seqlens=cumulative_sequence_offsets(lengths),
            state_indices=sources,
            checkpoint_positions=_int32(lengths),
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
