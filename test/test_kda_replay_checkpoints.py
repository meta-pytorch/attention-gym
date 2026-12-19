"""Selected positions retain KDA's canonical 64-token replay boundaries."""

from __future__ import annotations

import math
import subprocess
import sys

import pytest
import torch

from attn_gym.linear import (
    ReplayState,
    StateCheckpoints,
    chunk_kda,
    copy_replay_tails,
    paged_chunk_kda,
)
from attn_gym.testing import (
    CHECKPOINT_SENTINEL,
    assert_bitwise,
    assert_checkpoints_into_cache_match,
    clone_replay_state,
    int32_tensor,
    sentinel_state_checkpoints,
)
from attn_gym.testing.kda import cumulative_sequence_offsets, make_kda_test_inputs


def options(backend: str) -> dict[str, object]:
    return {"backend": backend, "batch_invariant": True}


def replay_buffers(counts: list[int]) -> ReplayState:
    return ReplayState(*make_kda_test_inputs(64, batch=len(counts), seed=73, gate_scale=0.1), int32_tensor(counts))


def expected_checkpoints(
    tensors: tuple[torch.Tensor, ...],
    initial_cache: torch.Tensor,
    initial_replay: ReplayState,
    saved: StateCheckpoints,
    lengths: list[int],
    routes: list[int],
    flags: list[bool],
    counts: list[int],
    boundaries: list[int],
    *,
    packed: bool,
    backend: str,
) -> torch.Tensor:
    """Stop independent, replay-prepended chunk calls at the expected boundaries."""
    expected = torch.full_like(saved.state_pool, CHECKPOINT_SENTINEL)
    token_start = 0
    for sequence, (length, slot, has_state, stop) in enumerate(zip(lengths, routes, flags, boundaries, strict=True)):
        if stop:
            replayed = counts[slot] if has_state else 0
            new_tokens = tuple(
                tensor[:, token_start : token_start + length] if packed else tensor[sequence : sequence + 1, :length]
                for tensor in tensors
            )
            logical_tokens = tuple(
                torch.cat((cache[slot : slot + 1, :replayed], new), dim=1)[:, :stop]
                for cache, new in zip(initial_replay[:-1], new_tokens, strict=True)
            )
            initial = initial_cache[slot : slot + 1].float()
            _, state = chunk_kda(
                *logical_tokens,
                initial if has_state else torch.zeros_like(initial),
                cu_seqlens=cumulative_sequence_offsets([stop]),
                output_final_state=True,
                kernel_options=options(backend),
            )
            assert state is not None
            expected[saved.checkpoint_slots[sequence]].copy_(state[0])
        token_start += length
    return expected


@pytest.mark.parametrize(
    "mode,state_dtype",
    [
        ("packed", torch.float32),
        ("dense", torch.float32),
        ("decode", torch.float32),
        ("decode", torch.bfloat16),
    ],
)
@torch.no_grad()
def test_replay_checkpoints_match_chunk_boundaries(
    cuda: None, mode: str, state_dtype: torch.dtype, no_benchmarking: None, checkpoint_backend: str
) -> None:
    packed = mode == "packed"
    if mode != "decode":
        lengths = [0, 1, 180, 155, 70, 64, 64] if packed else [180] * 7
        routes = [5, 2, 4, 1, 3, 0, -1]
        flags = [True, True, True, False, True, True, False]
        counts = [0, 63, 63, 25, 19, 11]
        # 19 replayed + 118 new selects boundary 128 (not the final boundary 192).
        # One past the input must skip instead of rounding down to an existing boundary.
        positions = [3, 1, 118, 73, lengths[4] + 1, 64, 64]
        boundaries = [0, 64, 128, 64, 0, 0, 0]
    else:
        lengths = [1] * 7
        routes = [4, 2, 1, 0, 5, -1, 3]
        flags = [True, True, False, True, True, False, True]
        counts = [0, 63, 63, 63, 62, 63]
        positions = [1, 1, 1, 1, 2, 1, 0]
        boundaries = [0, 64, 0, 0, 0, 0, 0]
    tensors = make_kda_test_inputs(
        sum(lengths) if packed else lengths[0], batch=1 if packed else len(lengths), gate_scale=0.1
    )
    cache = torch.randn(len(counts), 1, 128, 128, device="cuda", dtype=state_dtype) * 0.01
    replay = replay_buffers(counts)
    # A fresh slot must not consume its stale state or replay tail.
    cache[1].fill_(float("nan"))
    for tensor in replay[:-1]:
        tensor[1].fill_(float("nan"))
    saved = sentinel_state_checkpoints(positions, (1, 128, 128))
    expected_states = expected_checkpoints(
        tensors,
        cache,
        replay,
        saved,
        lengths,
        routes,
        flags,
        counts,
        boundaries,
        packed=packed,
        backend=checkpoint_backend,
    )
    kwargs = {
        "cu_seqlens": cumulative_sequence_offsets(lengths) if packed else None,
        "has_initial_state": torch.tensor(flags, device="cuda"),
        "kernel_options": options(checkpoint_backend),
    }
    slots = int32_tensor(routes)
    expected_cache, expected_replay = cache.clone(), clone_replay_state(replay)
    expected_output = paged_chunk_kda(*tensors, expected_cache, slots, replay_state=expected_replay, **kwargs)
    output = paged_chunk_kda(*tensors, cache, slots, replay_state=replay, state_checkpoints=saved, **kwargs)
    torch.testing.assert_close(output, expected_output, rtol=0, atol=0)
    torch.testing.assert_close(cache, expected_cache, rtol=0, atol=0, equal_nan=True)
    assert_bitwise(replay, expected_replay, "replay state")
    torch.testing.assert_close(saved.state_pool, expected_states, rtol=0, atol=0)


@pytest.mark.parametrize("mode", ["packed", "decode"])
@torch.no_grad()
def test_replay_checkpoints_written_into_the_state_cache_match_a_separate_pool(
    cuda: None, mode: str, no_benchmarking: None, checkpoint_backend: str
) -> None:
    decode = mode == "decode"
    lengths = [1, 1, 1] if decode else [45, 173, 70]
    positions = [1, 1, 1] if decode else [2, 129, 69]
    tensors = make_kda_test_inputs(1 if decode else sum(lengths), batch=3 if decode else 1, gate_scale=0.1)
    initial_replay = replay_buffers([0, 63, 19, 63, 0, 0, 0])
    slots = int32_tensor([1, 2, 3])
    cu_seqlens = None if decode else cumulative_sequence_offsets(lengths)
    cache = torch.randn(7, 1, 128, 128, device="cuda") * 0.01

    def run(cache: torch.Tensor, saved: StateCheckpoints) -> torch.Tensor:
        return paged_chunk_kda(
            *tensors,
            cache,
            slots,
            cu_seqlens=cu_seqlens,
            replay_state=clone_replay_state(initial_replay),
            state_checkpoints=saved,
            kernel_options=options(checkpoint_backend),
        )

    reference = sentinel_state_checkpoints(positions, (1, 128, 128))
    assert_checkpoints_into_cache_match(run, cache, reference, [6, 4, -1], [0, 2] if decode else [0, 1, 2])


@pytest.mark.parametrize("mode", ["decode", "prefill"])
@pytest.mark.parametrize("execution", ["fullgraph", "cuda_graph"])
@torch.no_grad()
def test_replay_checkpoints_read_changed_graph_metadata(
    cuda: None, mode: str, execution: str, no_benchmarking: None, checkpoint_backend: str
) -> None:
    from torch._dynamo.testing import CompileCounterWithBackend

    decode = mode == "decode"
    tensors = make_kda_test_inputs(1 if decode else 384, batch=3 if decode else 1, gate_scale=0.1)
    initial_cache = torch.randn(6, 1, 128, 128, device="cuda") * 0.01
    initial_replay = replay_buffers([0, 63, 19, 0, 17, 63])
    state_cache = initial_cache.clone()
    replay_state = clone_replay_state(initial_replay)
    slots = int32_tensor([1, 2, 3])
    has_initial = torch.ones(3, device="cuda", dtype=torch.bool)
    cu_seqlens = None if decode else cumulative_sequence_offsets([45, 173, 166])
    saved = sentinel_state_checkpoints([1, 1, 1] if decode else [40, 140, 72], (1, 128, 128))

    def run(cache, replay, pool):
        return paged_chunk_kda(
            *tensors,
            cache,
            slots,
            cu_seqlens=cu_seqlens,
            has_initial_state=has_initial,
            replay_state=replay,
            state_checkpoints=StateCheckpoints(pool, saved.checkpoint_positions, saved.checkpoint_slots),
            kernel_options=options(checkpoint_backend),
        )

    run(state_cache, replay_state, saved.state_pool)
    if execution == "fullgraph":
        counter = CompileCounterWithBackend("inductor")
        compiled = torch.compile(run, fullgraph=True, backend=counter)
        compiled(state_cache, replay_state, saved.state_pool)
    else:
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = run(state_cache, replay_state, saved.state_pool)

    for lengths, routes, flags, counts, positions, destinations, boundaries in (
        (
            [1, 1, 1] if decode else [45, 173, 166],
            [2, 4, 5],
            [True, False, True],
            [0, 0, 63, 0, 63, 19],
            [1, 1, 1] if decode else [44, 77, 111],
            [4, 3, 2],
            [64, 0, 0] if decode else [64, 64, 128],
        ),
        (
            [1, 1, 1] if decode else [0, 129, 255],
            [0, 4, 2],
            [True, False, True],
            [0, 0, 63, 0, 17, 0],
            [1, 1, 2] if decode else [1, 128, 12],
            [3, 2, 1],
            [0, 0, 0] if decode else [0, 128, 64],
        ),
    ):
        slots.copy_(int32_tensor(routes))
        has_initial.copy_(torch.tensor(flags, device="cuda"))
        if cu_seqlens is not None:
            cu_seqlens.copy_(cumulative_sequence_offsets(lengths))
        saved.checkpoint_positions.copy_(int32_tensor(positions))
        saved.checkpoint_slots.copy_(int32_tensor(destinations))
        saved.state_pool.fill_(CHECKPOINT_SENTINEL)
        state_cache.copy_(initial_cache)
        for destination, source in zip(replay_state, initial_replay, strict=True):
            destination.copy_(source)
        replay_state.count.copy_(int32_tensor(counts))
        expected_cache, expected_replay = state_cache.clone(), clone_replay_state(replay_state)
        expected_states = expected_checkpoints(
            tensors,
            initial_cache,
            initial_replay,
            saved,
            lengths,
            routes,
            flags,
            counts,
            boundaries,
            packed=not decode,
            backend=checkpoint_backend,
        )
        expected_output = run(expected_cache, expected_replay, torch.empty_like(saved.state_pool))
        if execution == "fullgraph":
            output = compiled(state_cache, replay_state, saved.state_pool)
        else:
            graph.replay()
        torch.testing.assert_close(output, expected_output, rtol=0, atol=0)
        torch.testing.assert_close(state_cache, expected_cache, rtol=0, atol=0)
        assert_bitwise(replay_state, expected_replay, "replay state")
        torch.testing.assert_close(saved.state_pool, expected_states, rtol=0, atol=0)
    if execution == "fullgraph":
        assert counter.frame_count == 1


@pytest.mark.parametrize("execution", ["cuda_graph", "fullgraph"])
def test_batched_copy_replay_tails_reads_new_graph_metadata(cuda: None, execution: str) -> None:
    from torch._dynamo.testing import CompileCounterWithBackend

    lengths = [70, 90, 4, 9]
    offsets = cumulative_sequence_offsets(lengths)
    layout = ReplayState.slot_layout(2, 96, value_dim=40)
    # Head-major projections: one sequence's token features need not be flattenable as a row.
    inputs = tuple(
        torch.randn(1, shape[1], sum(lengths), *shape[2:], device="cuda", dtype=dtype).transpose(1, 2)
        for shape, dtype in layout[:-1]
    )
    # Token-innermost FP32 K exercises the feature stride and the BF16 replay-storage cast.
    k = torch.randn(1, 2, 96, sum(lengths), device="cuda").movedim(-1, 1)
    inputs = (inputs[0], k, *inputs[2:])
    # Include a guard row at each end of every slot. Comparing the entire allocation catches
    # padding writes, writes to unselected slots, and writes past a short tail.
    pages = tuple(torch.full((8, 66, *shape[1:]), -7, device="cuda", dtype=dtype) for shape, dtype in layout[:-1])
    counts = torch.full((8, 2), 37, device="cuda", dtype=torch.int32)
    replay = ReplayState(*(p[:, 1:65] for p in pages), counts[:, :1])
    positions, slots, sources = (int32_tensor([0] * 4) for _ in range(3))
    has_initial = torch.ones(4, device="cuda", dtype=torch.bool)

    def copy() -> None:
        copy_replay_tails(
            replay,
            inputs,
            cu_seqlens=offsets,
            state_indices=sources,
            has_initial_state=has_initial,
            checkpoint_positions=positions,
            checkpoint_slots=slots,
        )

    if execution == "fullgraph":
        counter = CompileCounterWithBackend("inductor")
        run = torch.compile(copy, fullgraph=True, backend=counter)
        run()
    else:
        copy()  # compile before capture
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            copy()
        run = graph.replay

    for seq_lengths, pos, dest, routes, flags, source_counts, writes in (
        # Mid-chunk, fresh (stale count) exactly on a boundary, unselected, no boundary.
        (
            lengths,
            [50, 64, 4, 9],
            [3, 1, -1, 2],
            [6, 5, 7, 4],
            [True, False, True, False],
            [0, 17, 41, 37, 63, 37, 19, 63],
            [(3, 45, 5), (1, 134, 0)],
        ),
        # Changed offsets: past-end, long tail spanning several tiles, one token after 63, null.
        (
            [67, 92, 4, 10],
            [68, 90, 1, 9],
            [1, 2, 3, 0],
            [5, 6, 4, 7],
            [True] * 4,
            [0, 17, 41, 37, 63, 0, 37, 63],
            [(2, 94, 63), (3, 160, 0)],
        ),
        # Neither a nonpositive source nor a nonpositive position publishes a checkpoint.
        (
            [67, 92, 4, 10],
            [65, 70, 0, 9],
            [1, 3, 2, 5],
            [0, -1, 4, 6],
            [True] * 4,
            [0, 17, 41, 37, 63, 0, 60, 63],
            [(5, 167, 5)],
        ),
    ):
        offsets.copy_(cumulative_sequence_offsets(seq_lengths))
        positions.copy_(int32_tensor(pos))
        slots.copy_(int32_tensor(dest))
        sources.copy_(int32_tensor(routes))
        has_initial.copy_(torch.tensor(flags, device="cuda"))
        counts[:, 0].copy_(int32_tensor(source_counts))
        expected = [page.clone() for page in pages]
        expected_counts = counts.clone()
        for slot, first, tail in writes:
            expected_counts[slot, 0] = tail
            for page, source in zip(expected, inputs, strict=True):
                page[slot, 1 : 1 + tail].copy_(source[0, first : first + tail])
        run()
        for actual, reference in zip((*pages, counts), (*expected, expected_counts), strict=True):
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    if execution == "fullgraph":
        assert counter.frame_count == 1


@pytest.mark.parametrize("layout_kind", ["interleaved", "slabs"])
def test_copy_replay_tails_into_mixed_dtype_pages(cuda: None, layout_kind: str) -> None:
    # Serving engines can carve all five buffers and the count out of the same slot page.
    # Exercise actual shared storage under CUDA capture (fullgraph uses separate allocations).
    layout = ReplayState.slot_layout(1, 128)
    sizes = [math.prod(shape) * dtype.itemsize for shape, dtype in layout]
    storage = torch.zeros(4, sum(sizes) + 12, device="cuda", dtype=torch.uint8)

    def views(pages):
        fields = []
        start = 0
        for (shape, dtype), size in zip(layout, sizes, strict=True):
            if layout_kind == "slabs":
                field = pages.view(-1)[4 * start : 4 * (start + size)]
            else:
                field = pages[:, start : start + size]
            fields.append(field.view(dtype).view(4, *shape))
            start += size
        return ReplayState(*fields)

    replay = views(storage)
    replay.count[1] = 63
    inputs = make_kda_test_inputs(3)
    metadata = {
        "cu_seqlens": int32_tensor([0, 3]),
        "state_indices": int32_tensor([1]),
        "checkpoint_positions": int32_tensor([3]),
        "checkpoint_slots": int32_tensor([2]),
    }
    expected = storage.clone()
    reference = views(expected)
    reference.count[2] = 2
    for cache, tokens in zip(reference[:-1], inputs, strict=True):
        cache[2, :2].copy_(tokens[0, 1:3])
    copy_replay_tails(replay, inputs, **metadata)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        copy_replay_tails(replay, inputs, **metadata)
    for field in replay:
        field[2].zero_()
    graph.replay()
    torch.testing.assert_close(storage, expected, rtol=0, atol=0)


def test_copy_replay_tails_rejects_nonzero_first_offset(cuda: None) -> None:
    # A device assert poisons the CUDA context, so run the malformed call in its own process.
    code = """
import torch
from attn_gym.linear import ReplayState, copy_replay_tails
from attn_gym.testing.kda import make_kda_test_inputs

def ints(values):
    return torch.tensor(values, device="cuda", dtype=torch.int32)

replay = ReplayState(*make_kda_test_inputs(64, batch=3), ints([0, 0, 0]))
copy_replay_tails(replay, make_kda_test_inputs(66), cu_seqlens=ints([1, 66]),
                  state_indices=ints([1]), checkpoint_positions=ints([65]),
                  checkpoint_slots=ints([2]))
torch.cuda.synchronize()
"""
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False, timeout=60)
    assert run.returncode != 0 and "invalid packed cu_seqlens" in run.stderr, run.stderr


def test_copy_replay_tails_operator_registration(cuda: None) -> None:
    """Compact inputs; ``test_gdn_replay_and_copy_tails_opcheck`` covers token-innermost ones."""
    inputs = make_kda_test_inputs(5)
    replay = replay_buffers([0, 61, 62, 0, 0])
    torch.library.opcheck(
        torch.ops.attn_gym.kda_copy_replay_tails.default,
        (
            *inputs,
            *replay,
            int32_tensor([0, 3, 5]),
            int32_tensor([2, 1]),
            None,
            int32_tensor([3, 2]),
            int32_tensor([4, 3]),
        ),
    )


def test_copy_replay_tails_requires_inference_before_compilation(cuda: None) -> None:
    inputs = make_kda_test_inputs(3, requires_grad=True)
    replay = replay_buffers([0, 63, 0])
    metadata = {
        "cu_seqlens": int32_tensor([0, 3]),
        "state_indices": int32_tensor([1]),
        "checkpoint_positions": int32_tensor([3]),
        "checkpoint_slots": int32_tensor([2]),
    }

    def copy():
        copy_replay_tails(replay, inputs, **metadata)

    compiled = torch.compile(copy, backend="aot_eager", fullgraph=True)
    with pytest.raises(RuntimeError, match="inference-only"):
        copy()
    with pytest.raises(torch._dynamo.exc.Unsupported, match="[Ee]xception"):
        compiled()
    assert replay.count[2].item() == 0
    with torch.no_grad():
        compiled()
    assert replay.count[2].item() == 2


def test_copy_replay_tails_rejects_positions_aliasing_mutated_count(cuda: None) -> None:
    replay = replay_buffers([0, 63, 2])
    with pytest.raises(ValueError, match="alias|overlap"):
        copy_replay_tails(
            replay,
            make_kda_test_inputs(2),
            cu_seqlens=int32_tensor([0, 2]),
            state_indices=int32_tensor([1]),
            checkpoint_positions=replay.count[2:],
            checkpoint_slots=int32_tensor([2]),
        )


@pytest.mark.parametrize("prefix", [150, 128], ids=["mid-chunk", "chunk-boundary"])
@torch.no_grad()
def test_prefix_cache_example_restores_checkpoint_and_replay_tail(
    cuda: None, prefix: int, monkeypatch, checkpoint_backend: str
) -> None:
    from examples.linear import kda_prefix_cache_checkpoints as example

    monkeypatch.setitem(example.OPTIONS, "backend", checkpoint_backend)
    assert example.restore_shared_prefix(prefix) == 128
