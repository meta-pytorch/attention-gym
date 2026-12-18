"""Replay-backed paged chunk GDN: parity with chunk_gdn, checkpoints, compile, and graphs."""

from __future__ import annotations

import pytest
import torch

from attn_gym.linear import (
    ReplayState,
    StateCheckpoints,
    chunk_gdn,
    copy_replay_tails,
    paged_chunk_gdn,
)
from attn_gym.linear._delta_rule.replay_ops import (
    chunk_replay_prefill_prepare_op,
    chunk_replay_prepare_op,
    chunk_replay_state_gather_op,
    copy_replay_tails_op,
)
from attn_gym.testing import cumulative_sequence_offsets, sentinel_state_checkpoints
from attn_gym.testing.gdn import make_gdn_test_inputs


@pytest.fixture
def cuda() -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("paged chunk GDN replay requires CUDA capability 8.0 or newer")


def _int32(values: list[int] | tuple[int, ...]) -> torch.Tensor:
    return torch.tensor(values, device="cuda", dtype=torch.int32)


def _make_replay(
    num_slots: int,
    *,
    key_heads: int,
    value_heads: int,
    head_dim: int = 128,
    counts: list[int] | None = None,
) -> ReplayState:
    layout = ReplayState.slot_layout(value_heads, head_dim, key_heads=key_heads, scalar_gate=True)
    replay = ReplayState(*(torch.zeros((num_slots, *shape), device="cuda", dtype=dtype) for shape, dtype in layout))
    if counts is not None:
        replay.count[:, 0].copy_(_int32(counts))
    return replay


def _clone_replay(replay: ReplayState) -> ReplayState:
    return ReplayState(*(t.clone() for t in replay))


def _assert_replay_equal(actual: ReplayState, expected: ReplayState) -> None:
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want, rtol=0, atol=0, equal_nan=True)


def test_replay_slot_layout_supports_scalar_gate_and_grouped_heads() -> None:
    """slot_layout computes GDN scalar-gate and grouped-head shapes and rejects invalid heads."""
    layout = ReplayState.slot_layout(4, 128, value_dim=64, key_heads=2, scalar_gate=True)
    assert layout == (
        ((64, 2, 128), torch.bfloat16),
        ((64, 2, 128), torch.bfloat16),
        ((64, 4, 64), torch.bfloat16),
        ((64, 4), torch.float32),
        ((64, 4), torch.float32),
        ((1,), torch.int32),
    )
    with pytest.raises(ValueError, match="divisible"):
        ReplayState.slot_layout(3, 128, key_heads=2, scalar_gate=True)
    with pytest.raises(ValueError, match="positive"):
        ReplayState.slot_layout(2, 128, key_heads=0, scalar_gate=True)


@pytest.mark.parametrize(
    "prefill_tokens,total_tokens,slots,key_heads,value_heads,head_dim,scale",
    [
        (125, 132, (3, 1), 2, 4, 128, 0.2),
        (61, 68, (0, 2, -1), 2, 2, 64, None),
    ],
    ids=["grouped_multi_chunk_scale", "d64_with_padding"],
)
@torch.no_grad()
def test_paged_chunk_gdn_replay_matches_unsplit_chunk_gdn(
    cuda: None,
    checkpoint_backend: str,
    prefill_tokens: int,
    total_tokens: int,
    slots: tuple[int, ...],
    key_heads: int,
    value_heads: int,
    head_dim: int,
    scale: float | None,
) -> None:
    """Mid-chunk prefill plus token-by-token decode matches chunk_gdn bit for bit."""
    inputs = make_gdn_test_inputs(
        total_tokens,
        batch=len(slots),
        key_heads=key_heads,
        value_heads=value_heads,
        key_dim=head_dim,
        seed=48,
    )[:5]
    options = {"backend": checkpoint_backend, "batch_invariant": True}
    expected, _ = chunk_gdn(*inputs, scale=scale, kernel_options=options)
    state_indices = _int32(slots)
    padding = state_indices <= 0
    expected = expected.clone()
    expected[padding] = 0

    num_slots = max(slots) + 1
    state_cache = torch.randn(num_slots, value_heads, head_dim, head_dim, device="cuda")
    replay = _make_replay(num_slots, key_heads=key_heads, value_heads=value_heads, head_dim=head_dim)
    for cache in replay[:-1]:
        cache.fill_(float("nan"))
    replay.count.fill_(7)
    active = [s for s in slots if s > 0]
    active_slots = torch.tensor(active, device="cuda", dtype=torch.long)
    untouched_slots = torch.tensor([s for s in range(num_slots) if s not in active], device="cuda", dtype=torch.long)
    state_cache[active_slots] = float("nan")
    state_before = state_cache[untouched_slots].clone()
    replay_before = tuple(cache[untouched_slots].clone() for cache in replay)

    windows = [(0, prefill_tokens, padding)] + [(t, t + 1, None) for t in range(prefill_tokens, total_tokens)]
    outputs = [
        paged_chunk_gdn(
            *(x[:, start:stop] for x in inputs),
            state_cache,
            state_indices,
            has_initial_state=has_state,
            scale=scale,
            kernel_options=options,
            replay_state=replay,
        )
        for start, stop, has_state in windows
    ]

    assert torch.equal(torch.cat(outputs, dim=1).view(torch.uint8), expected.view(torch.uint8))
    completed = total_tokens // 64 * 64
    assert torch.equal(replay.count[active_slots, 0], _int32([total_tokens % 64] * active_slots.numel()))
    _, expected_boundary = chunk_gdn(
        *(x[:, :completed] for x in inputs),
        scale=scale,
        output_final_state=True,
        kernel_options=options,
    )
    assert expected_boundary is not None
    expected_state = expected_boundary[state_indices > 0]
    assert torch.equal(state_cache[active_slots].view(torch.uint8), expected_state.view(torch.uint8))
    torch.testing.assert_close(state_cache[untouched_slots], state_before, rtol=0, atol=0, equal_nan=True)
    for cache, before in zip(replay, replay_before, strict=True):
        torch.testing.assert_close(cache[untouched_slots], before, rtol=0, atol=0, equal_nan=True)


@torch.no_grad()
def test_paged_chunk_gdn_replay_dtypes_and_all_empty_prefix(cuda: None, checkpoint_backend: str) -> None:
    """Short prefill (<64) clears fresh slots and FP16 inputs with a BF16 pool match BF16 chunk_gdn."""
    io_dtype, pool_dtype = torch.float16, torch.bfloat16
    inputs = make_gdn_test_inputs(70, batch=1, key_heads=1, value_heads=2, key_dim=128, dtype=io_dtype, seed=19)[:5]
    options = {"backend": checkpoint_backend, "batch_invariant": True}
    state_cache = torch.full((2, 2, 128, 128), float("nan"), device="cuda", dtype=pool_dtype)
    replay = _make_replay(2, key_heads=1, value_heads=2)
    slots = _int32([1])
    fresh = torch.tensor([False], device="cuda")

    # Prefill 30 tokens (< 64 -> empty prefix), advance to 63, then decode across boundary 64.
    out1 = paged_chunk_gdn(
        *(x[:, :30] for x in inputs),
        state_cache,
        slots,
        has_initial_state=fresh,
        kernel_options=options,
        replay_state=replay,
    )
    assert out1.dtype == io_dtype
    torch.testing.assert_close(state_cache[1], torch.zeros_like(state_cache[1]), rtol=0, atol=0)
    out2 = paged_chunk_gdn(
        *(x[:, 30:63] for x in inputs), state_cache, slots, kernel_options=options, replay_state=replay
    )
    decode_outs = [
        paged_chunk_gdn(
            *(x[:, t : t + 1] for x in inputs), state_cache, slots, kernel_options=options, replay_state=replay
        )
        for t in range(63, 70)
    ]
    assert all(out.dtype == io_dtype for out in decode_outs)
    actual = torch.cat([out1, out2, *decode_outs], dim=1)

    bf16_inputs = (*(x.bfloat16() for x in inputs[:3]), *inputs[3:])
    prefix_out, boundary = chunk_gdn(*(x[:, :64] for x in bf16_inputs), output_final_state=True, kernel_options=options)
    assert boundary is not None
    tail_out, _ = chunk_gdn(*(x[:, 64:] for x in bf16_inputs), boundary.to(pool_dtype), kernel_options=options)
    expected = torch.cat([prefix_out, tail_out], dim=1).to(io_dtype)
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


@torch.no_grad()
def test_paged_chunk_gdn_replay_matches_full_chunk_across_batch_changes(cuda: None, checkpoint_backend: str) -> None:
    """A decodes across a chunk boundary while B waits, then both resume in reverse order."""
    a = make_gdn_test_inputs(131, key_heads=1, value_heads=2, seed=41)[:5]
    b = make_gdn_test_inputs(70, key_heads=1, value_heads=2, seed=42)[:5]
    opts = {"backend": checkpoint_backend, "batch_invariant": True}
    pool = torch.zeros(3, 2, 128, 128, device="cuda")
    replay = _make_replay(3, key_heads=1, value_heads=2)

    def advance(inputs, slots, lengths=None):
        return paged_chunk_gdn(
            *inputs,
            pool,
            _int32(slots),
            cu_seqlens=None if lengths is None else cumulative_sequence_offsets(lengths),
            replay_state=replay,
            kernel_options=opts,
        )

    first = [torch.cat((y[:, :29], x[:, :62]), dim=1) for x, y in zip(a, b, strict=True)]
    b_start, a_start = advance(first, [2, 1], [29, 62]).split([29, 62], dim=1)
    steps = [advance([x[:, t : t + 1] for x in a], [1]) for t in (62, 63)]
    last = [torch.cat((x[:, 64:], y[:, 29:]), dim=1) for x, y in zip(a, b, strict=True)]
    a_end, b_end = advance(last, [1, 2], [67, 41]).split([67, 41], dim=1)

    for slot, inputs, pieces in ((1, a, [a_start, *steps, a_end]), (2, b, [b_start, b_end])):
        expected, _ = chunk_gdn(*inputs, kernel_options=opts)
        assert torch.equal(torch.cat(pieces, dim=1).view(torch.uint8), expected.view(torch.uint8))
        boundary = inputs[0].shape[1] // 64 * 64
        tail = inputs[0].shape[1] - boundary
        _, state = chunk_gdn(*(x[:, :boundary] for x in inputs), output_final_state=True, kernel_options=opts)
        assert state is not None
        assert torch.equal(pool[slot].view(torch.uint8), state[0].view(torch.uint8))
        assert replay.count[slot, 0].item() == tail
        for cache, x in zip(replay[:-1], inputs, strict=True):
            assert torch.equal(cache[slot, :tail].view(torch.uint8), x[0, boundary:].view(torch.uint8))


@pytest.mark.parametrize("mode", ["decode", "prefill"])
@torch.no_grad()
def test_paged_chunk_gdn_replay_compile_and_cuda_graph(cuda: None, mode: str, checkpoint_backend: str) -> None:
    """Dynamic fullgraph compile (reusing one graph across shapes) and CUDA-graph replay match eager."""
    from torch._dynamo.testing import CompileCounterWithBackend

    q, k, v, gate, beta = make_gdn_test_inputs(
        1 if mode == "decode" else 70,
        batch=3 if mode == "decode" else 1,
        key_heads=1,
        value_heads=2,
        seed=49 if mode == "decode" else 52,
    )[:5]
    state_indices = _int32([3, 1, 4] if mode == "decode" else [2, 3])
    cu_seqlens = None if mode == "decode" else _int32([0, 30, 70])
    has_initial_state = None if mode == "decode" else torch.ones(2, device="cuda", dtype=torch.bool)
    initial_state = torch.randn(6, 2, 128, 128, device="cuda") * (0.0 if mode == "decode" else 0.01)
    initial_replay = _make_replay(6, key_heads=1, value_heads=2)
    if mode == "prefill":
        seed_t = make_gdn_test_inputs(64, batch=6, key_heads=1, value_heads=2, seed=77)[:5]
        for cache, src in zip(initial_replay[:-1], seed_t, strict=True):
            cache.copy_(src)
        initial_replay.count[3, 0] = 48

    options = {"backend": checkpoint_backend, "batch_invariant": True}

    def run(q_in, k_in, v_in, gate_in, beta_in, state_cache, slots, replay_state, cu, has_init):
        return paged_chunk_gdn(
            q_in,
            k_in,
            v_in,
            gate_in,
            beta_in,
            state_cache,
            slots,
            cu_seqlens=cu,
            has_initial_state=has_init,
            kernel_options=options,
            replay_state=replay_state,
        )

    counter = CompileCounterWithBackend("inductor")
    compiled_run = torch.compile(run, backend=counter, fullgraph=True, dynamic=True)
    compiled_run(
        q,
        k,
        v,
        gate,
        beta,
        initial_state.clone(),
        state_indices,
        _clone_replay(initial_replay),
        cu_seqlens,
        has_initial_state,
    )
    torch.cuda.synchronize()

    graph_state = initial_state.clone()
    graph_replay = _clone_replay(initial_replay)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_output = run(q, k, v, gate, beta, graph_state, state_indices, graph_replay, cu_seqlens, has_initial_state)

    graph_state.copy_(initial_state)
    for dst, src in zip(graph_replay, initial_replay, strict=True):
        dst.copy_(src)
    if mode == "decode":
        state_indices.copy_(_int32([4, 2, 5]))
        v.mul_(0.75)
    else:
        assert cu_seqlens is not None
        state_indices.copy_(_int32([3, 2]))
        cu_seqlens.copy_(_int32([0, 16, 70]))
        graph_replay.count[2, 0] = 32
        graph_replay.count[3, 0] = 16

    eager_state, compiled_state = graph_state.clone(), graph_state.clone()
    eager_replay, compiled_replay = _clone_replay(graph_replay), _clone_replay(graph_replay)
    expected = run(q, k, v, gate, beta, eager_state, state_indices, eager_replay, cu_seqlens, has_initial_state)
    actual = compiled_run(
        q, k, v, gate, beta, compiled_state, state_indices, compiled_replay, cu_seqlens, has_initial_state
    )
    graph.replay()
    torch.cuda.synchronize()

    assert torch.equal(actual, expected)
    assert torch.equal(compiled_state, eager_state)
    _assert_replay_equal(compiled_replay, eager_replay)
    assert torch.equal(graph_output, expected)
    assert torch.equal(graph_state, eager_state)
    _assert_replay_equal(graph_replay, eager_replay)

    # A second shape reuses the single dynamic fullgraph compiled above.
    if mode == "decode":
        second_inputs = make_gdn_test_inputs(1, batch=5, key_heads=1, value_heads=2, seed=91)[:5]
        second_slots = torch.arange(1, 6, device="cuda", dtype=torch.int32)
        second_cu, second_init = None, None
        second_pool = torch.zeros(7, 2, 128, 128, device="cuda")
        second_replay = _make_replay(7, key_heads=1, value_heads=2)
    else:
        second_inputs = make_gdn_test_inputs(140, batch=1, key_heads=1, value_heads=2, seed=92)[:5]
        second_slots = _int32([1, 2])
        second_cu = _int32([0, 64, 140])
        second_init = torch.ones(2, device="cuda", dtype=torch.bool)
        second_pool = torch.zeros(4, 2, 128, 128, device="cuda")
        second_replay = _make_replay(4, key_heads=1, value_heads=2)
    eager_pool2, comp_pool2 = second_pool.clone(), second_pool.clone()
    eager_rep2, comp_rep2 = _clone_replay(second_replay), _clone_replay(second_replay)
    expected2 = run(*second_inputs, eager_pool2, second_slots, eager_rep2, second_cu, second_init)
    actual2 = compiled_run(*second_inputs, comp_pool2, second_slots, comp_rep2, second_cu, second_init)
    assert torch.equal(actual2, expected2)
    assert torch.equal(comp_pool2, eager_pool2)
    _assert_replay_equal(comp_rep2, eager_rep2)
    assert counter.frame_count == 1


def _assert_restore_prefix_matches(backend: str, prefix: int, gate_dtype: torch.dtype) -> None:
    total = 200
    q, k, v, gate, beta = make_gdn_test_inputs(total, key_heads=1, value_heads=2, seed=81)[:5]
    inputs = (q, k, v, gate.to(gate_dtype), beta.to(gate_dtype))
    options = {"backend": backend, "batch_invariant": True}
    full_out, _ = chunk_gdn(*inputs, kernel_options=options)

    pool = torch.zeros(4, 2, 128, 128, device="cuda")
    # Seed destination slot 2 count nonzero so an exact-boundary reset to 0 is discriminating.
    replay = _make_replay(4, key_heads=1, value_heads=2, counts=[0, 0, 7, 0])
    cu = _int32([0, prefix])
    src_slot = _int32([1])
    ckpt_pos = _int32([prefix])
    ckpt_slot = _int32([2])
    prefix_inputs = tuple(x[:, :prefix] for x in inputs)
    copy_replay_tails(
        replay,
        prefix_inputs,
        cu_seqlens=cu,
        state_indices=src_slot,
        checkpoint_positions=ckpt_pos,
        checkpoint_slots=ckpt_slot,
        has_initial_state=torch.tensor([False], device="cuda"),
    )
    saved = StateCheckpoints(pool, ckpt_pos, ckpt_slot)
    out_prefix = paged_chunk_gdn(
        *prefix_inputs,
        pool,
        src_slot,
        cu_seqlens=cu,
        has_initial_state=torch.tensor([False], device="cuda"),
        replay_state=replay,
        state_checkpoints=saved,
        kernel_options=options,
    )
    assert replay.count[2, 0].item() == prefix % 64

    rest_mid = prefix + 17
    out_mid = paged_chunk_gdn(
        *(x[:, prefix:rest_mid] for x in inputs),
        pool,
        ckpt_slot,
        replay_state=replay,
        kernel_options=options,
    )
    out_dec = [
        paged_chunk_gdn(
            *(x[:, t : t + 1] for x in inputs),
            pool,
            ckpt_slot,
            replay_state=replay,
            kernel_options=options,
        )
        for t in range(rest_mid, total)
    ]
    resumed = torch.cat([out_prefix, out_mid, *out_dec], dim=1)
    assert torch.equal(resumed.view(torch.uint8), full_out.view(torch.uint8))


@torch.no_grad()
def test_gdn_replay_checkpoints_and_copy_replay_tails_restore_prefix(cuda: None, checkpoint_backend: str) -> None:
    """copy_replay_tails + StateCheckpoints restore a grouped-head GDN prefix (with FP64 gate/beta) bit for bit."""
    _assert_restore_prefix_matches(checkpoint_backend, prefix=150, gate_dtype=torch.float64)
    if checkpoint_backend == "fused":
        _assert_restore_prefix_matches("fused", prefix=128, gate_dtype=torch.float32)


def test_gdn_replay_and_copy_tails_opcheck(cuda: None) -> None:
    """Grouped-head scalar-gate copy_replay_tails and prepare ops pass opcheck on token-innermost inputs."""
    inputs = tuple(
        t.movedim(1, -1).contiguous().movedim(-1, 1)
        for t in make_gdn_test_inputs(5, key_heads=1, value_heads=2, seed=11)[:5]
    )
    replay = _make_replay(5, key_heads=1, value_heads=2, counts=[0, 61, 62, 0, 0])
    torch.library.opcheck(
        copy_replay_tails_op,
        (*inputs, *replay, _int32([0, 3, 5]), _int32([2, 1]), None, _int32([3, 2]), _int32([4, 3])),
    )

    dense = tuple(
        t.movedim(1, -1).contiguous().movedim(-1, 1)
        for t in make_gdn_test_inputs(2, batch=2, key_heads=1, value_heads=2, seed=12)[:5]
    )
    q_d, k_d, v_d, g_d, b_d = (t[:, :1] for t in dense)
    # BF16 state pool checks the FP32 fake/real output dtype of both gather paths.
    state_cache = torch.zeros(4, 2, 128, 128, device="cuda", dtype=torch.bfloat16)
    replay1 = _make_replay(4, key_heads=1, value_heads=2, counts=[0, 0, 0, 63])
    indices = _int32([3, 1])
    prep_args = (q_d, k_d, v_d, g_d, b_d, state_cache, *replay1, indices, None)
    torch.library.opcheck(chunk_replay_prepare_op, prep_args)
    assert chunk_replay_prepare_op(*prep_args)[-2].dtype == torch.float32
    torch.library.opcheck(chunk_replay_state_gather_op, (state_cache, indices))
    assert chunk_replay_state_gather_op(state_cache, indices).dtype == torch.float32
    torch.library.opcheck(
        chunk_replay_prefill_prepare_op,
        (*dense, state_cache, *replay1, indices, None, _int32([0, 2, 4]), _int32([1, 1])),
    )


def test_gdn_copy_replay_tails_reuses_binary_across_packed_shapes(cuda: None, triton_compiles) -> None:
    """Scalar-gate grouped-head copy_replay_tails compiles one binary and copies exact tail rows."""
    for lengths, capacity in (([1], 3), ([2] * 16, 48), ([2] * 16 + [3], 35)):
        sequences = len(lengths)
        inputs = tuple(
            t.movedim(1, -1).contiguous().movedim(-1, 1)
            for t in make_gdn_test_inputs(sum(lengths), key_heads=1, value_heads=2, seed=23)[:5]
        )
        replay = _make_replay(
            capacity,
            key_heads=1,
            value_heads=2,
            counts=[0] + [63] * sequences + [37] * (capacity - sequences - 1),
        )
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
        torch.testing.assert_close(replay.count[destinations, 0], _int32([n - 1 for n in lengths]))
        start = 0
        for seq, length in enumerate(lengths):
            tail = length - 1
            if tail:
                dst = int(destinations[seq].item())
                for cache, src in zip(replay[:-1], inputs, strict=True):
                    expected_tail = src[0, start + 1 : start + length].to(cache.dtype)
                    torch.testing.assert_close(cache[dst, :tail], expected_tail, rtol=0, atol=0)
            start += length
    assert triton_compiles.total() == 1


@torch.no_grad()
def test_gdn_replay_validation_rejects_bad_gate_aliasing_and_grad(cuda: None) -> None:
    """Wrong replay gate shape, route/pool aliasing, and requires_grad reject without mutating state."""
    q, k, v, gate, beta = make_gdn_test_inputs(1, batch=2, key_heads=1, value_heads=2, seed=9)[:5]
    pool = torch.zeros(4, 2, 128, 128, device="cuda")
    slots = _int32([3, 1])

    kda_replay = ReplayState(
        *(torch.zeros((4, *s), device="cuda", dtype=d) for s, d in ReplayState.slot_layout(2, 128, key_heads=1))
    )
    with pytest.raises(ValueError, match="replay_state gate tensor must have shape"):
        paged_chunk_gdn(q, k, v, gate, beta, pool, slots, replay_state=kda_replay)

    aliased_slots = pool.view(torch.int32).view(-1)[-2:]
    aliased_slots.copy_(slots)
    replay = _make_replay(4, key_heads=1, value_heads=2, counts=[0, 5, 0, 7])
    pool_before = pool.clone()
    replay_before = _clone_replay(replay)
    with pytest.raises(ValueError, match="state_cache must not alias state_indices"):
        paged_chunk_gdn(q, k, v, gate, beta, pool, aliased_slots, replay_state=replay)
    assert torch.equal(pool, pool_before)
    _assert_replay_equal(replay, replay_before)

    with torch.enable_grad(), pytest.raises(RuntimeError, match="inference-only"):
        paged_chunk_gdn(q.requires_grad_(), k, v, gate, beta, pool, slots, replay_state=replay)


@torch.no_grad()
def test_gdn_replay_fused_grid_limit_preserves_caches(cuda: None) -> None:
    """The first invalid fused replay request count (33,027 -> capacity 65,537) rejects before mutation."""
    sequences = 33027
    q_big = torch.zeros(sequences, 1, 1, 128, device="cuda", dtype=torch.bfloat16)
    v_big = torch.zeros(sequences, 1, 1, 128, device="cuda", dtype=torch.bfloat16)
    g_big = torch.zeros(sequences, 1, 1, device="cuda", dtype=torch.float32)
    pool_big = torch.ones(2, 1, 128, 128, device="cuda")
    slots_big = torch.zeros(sequences, device="cuda", dtype=torch.int32)
    slots_big[0] = 1
    replay_big = _make_replay(2, key_heads=1, value_heads=1)
    with pytest.raises(ValueError, match="grid-y limit"):
        paged_chunk_gdn(
            q_big,
            q_big,
            v_big,
            g_big,
            g_big,
            pool_big,
            slots_big,
            replay_state=replay_big,
            kernel_options={"backend": "fused"},
        )
    assert torch.all(pool_big == 1)
    assert all(torch.count_nonzero(field) == 0 for field in replay_big)


@torch.no_grad()
def test_paged_chunk_gdn_replay_autotune_pinning(
    cuda: None, no_benchmarking: None, request: pytest.FixtureRequest
) -> None:
    """Replay-backed fused GDN prefill (prefix + tail) pins identically under autotune=False and deterministic mode."""
    inputs = make_gdn_test_inputs(70, batch=1, key_heads=1, value_heads=2, seed=31)[:5]
    initial_pool = torch.randn(4, 2, 128, 128, device="cuda") * 0.01
    initial_replay = _make_replay(4, key_heads=1, value_heads=2, counts=[0, 63, 15, 0])
    slots = _int32([1, 2])
    cu_seqlens = _int32([0, 35, 70])

    opt_pool, opt_replay = initial_pool.clone(), _clone_replay(initial_replay)
    opt_out = paged_chunk_gdn(
        *inputs,
        opt_pool,
        slots,
        cu_seqlens=cu_seqlens,
        replay_state=opt_replay,
        kernel_options={"backend": "fused", "autotune": False},
    )

    request.getfixturevalue("deterministic_algorithms")
    det_pool, det_replay = initial_pool.clone(), _clone_replay(initial_replay)
    det_out = paged_chunk_gdn(
        *inputs,
        det_pool,
        slots,
        cu_seqlens=cu_seqlens,
        replay_state=det_replay,
        kernel_options={"backend": "fused", "autotune": True},
    )
    assert torch.equal(det_out.view(torch.uint8), opt_out.view(torch.uint8))
    assert torch.equal(det_pool.view(torch.uint8), opt_pool.view(torch.uint8))
    _assert_replay_equal(det_replay, opt_replay)


@torch.no_grad()
def test_gdn_replay_prefill_transposed_reuses_pack_kernel(cuda: None, triton_compiles) -> None:
    """Token-innermost conv views whose inner strides scale with T reuse _pack_prefill_kernel."""
    pool = torch.zeros(2, 2, 128, 128, device="cuda")
    replay = _make_replay(2, key_heads=1, value_heads=2)
    slots = _int32([1])
    opts = {"backend": "fused", "batch_invariant": True}
    for index, tokens in enumerate((70, 71, 80, 72)):
        contig = make_gdn_test_inputs(tokens, key_heads=1, value_heads=2, seed=50 + index)[:5]
        transposed = tuple(t.movedim(1, -1).contiguous().movedim(-1, 1) for t in contig)
        replay.count.zero_()
        pool.zero_()
        if index == 1:
            triton_compiles.clear()
        out = paged_chunk_gdn(
            *transposed,
            pool,
            slots,
            cu_seqlens=_int32([0, tokens]),
            replay_state=replay,
            kernel_options=opts,
        )
        if index == 2:
            ref_pool = torch.zeros_like(pool)
            ref_replay = _make_replay(2, key_heads=1, value_heads=2)
            expected = paged_chunk_gdn(
                *contig,
                ref_pool,
                slots,
                cu_seqlens=_int32([0, tokens]),
                replay_state=ref_replay,
                kernel_options=opts,
            )
            assert torch.equal(out.view(torch.uint8), expected.view(torch.uint8))
            assert torch.equal(pool.view(torch.uint8), ref_pool.view(torch.uint8))
            _assert_replay_equal(replay, ref_replay)
    assert triton_compiles.get("_pack_prefill_kernel", 0) == 0


@pytest.mark.parametrize("packed", [False, True], ids=["dense", "packed"])
@pytest.mark.parametrize("pool_dtype", [torch.float32, torch.bfloat16])
@torch.no_grad()
def test_gdn_paged_write_state_mask_contract(
    cuda: None, checkpoint_backend: str, packed: bool, pool_dtype: torch.dtype
) -> None:
    """Per-sequence write_state commits True slots, preserves resumed False slots, and zeroes fresh False slots."""
    from attn_gym.linear.gdn.impl.warpdrive import _paged_chunk_state_forward as wd_paged
    from attn_gym.linear.gdn.ops import _paged_chunk_state_forward as fused_paged

    # Dense: (write, has_init) = (T,T), (T,F), (F,T), (F,F), null slot 0.
    # Packed adds empty fresh (F,F), empty resumed (F,T), and 128-token (F,T) with a boundary-64 checkpoint.
    if not packed:
        lengths = [64, 64, 64, 64, 64]
        routes = [1, 2, 3, 4, 0]
        has_init = torch.tensor([True, False, True, False, True], device="cuda")
        write_state = torch.tensor([True, True, False, False, True], device="cuda")
        checkpoints = None
    else:
        lengths = [64, 96, 128, 32, 0, 0, 64]
        routes = [1, 2, 3, 4, 5, 6, 0]
        has_init = torch.tensor([True, False, True, False, False, True, True], device="cuda")
        write_state = torch.tensor([True, True, False, False, False, False, True], device="cuda")
        checkpoints = sentinel_state_checkpoints([0, 0, 64, 0, 0, 0, 0], (4, 128, 128))
    cu = _int32([0, *torch.tensor(lengths).cumsum(0).tolist()]) if packed else None
    inputs = make_gdn_test_inputs(
        sum(lengths) if packed else 64,
        batch=1 if packed else len(lengths),
        key_heads=2,
        value_heads=4,
        seed=123,
    )[:5]
    q, k, v, gate, beta = inputs
    num_slots = max(routes) + 2
    pool = torch.randn(num_slots, 4, 128, 128, device="cuda", dtype=pool_dtype) * 0.05
    for idx, slot in enumerate(routes):
        if slot > 0 and not bool(has_init[idx]):
            pool[slot].fill_(float("nan"))
    initial_pool = pool.clone()
    slots = _int32(routes)
    opts = {"backend": checkpoint_backend, "batch_invariant": True}

    scale = q.shape[-1] ** -0.5
    if checkpoint_backend == "warpdrive":
        actual = wd_paged(
            q,
            k,
            v,
            gate,
            beta,
            pool,
            slots,
            cu_seqlens=cu,
            has_initial_state=has_init,
            scale=scale,
            batch_invariant=True,
            state_checkpoints=checkpoints,
            write_state=write_state,
        )
    else:
        actual = fused_paged(
            q,
            k,
            v,
            gate,
            beta,
            pool,
            slots,
            cu_seqlens=cu,
            has_initial_state=has_init,
            scale=scale,
            autotune=False,
            state_checkpoints=checkpoints,
            write_state=write_state,
        )

    token_start = 0
    for idx, (length, slot) in enumerate(zip(lengths, routes, strict=True)):
        seq_in = [x[:, token_start : token_start + length] if packed else x[idx : idx + 1] for x in inputs]
        token_start += length
        if slot <= 0:
            continue
        if length == 0:
            if bool(has_init[idx]):
                assert torch.equal(pool[slot].view(torch.uint8), initial_pool[slot].view(torch.uint8))
            else:
                assert torch.equal(pool[slot], torch.zeros_like(pool[slot]))
            continue
        init_s = initial_pool[slot : slot + 1].float() if bool(has_init[idx]) else None
        ref_out, ref_state = chunk_gdn(*seq_in, initial_state=init_s, output_final_state=True, kernel_options=opts)
        assert ref_state is not None
        actual_seq = actual[:, token_start - length : token_start] if packed else actual[idx : idx + 1]
        assert torch.equal(actual_seq.view(torch.uint8), ref_out.view(torch.uint8))
        if bool(write_state[idx]):
            assert torch.equal(pool[slot].view(torch.uint8), ref_state[0].to(pool_dtype).view(torch.uint8))
        elif bool(has_init[idx]):
            assert torch.equal(pool[slot].view(torch.uint8), initial_pool[slot].view(torch.uint8))
        else:
            assert torch.equal(pool[slot], torch.zeros_like(pool[slot]))
        if checkpoints is not None and int(checkpoints.checkpoint_positions[idx].item()) == 64:
            _, ckpt_ref = chunk_gdn(
                *(x[:, :64] for x in seq_in), initial_state=init_s, output_final_state=True, kernel_options=opts
            )
            assert ckpt_ref is not None
            ckpt_slot = int(checkpoints.checkpoint_slots[idx].item())
            assert torch.equal(checkpoints.state_pool[ckpt_slot].view(torch.uint8), ckpt_ref[0].view(torch.uint8))
    assert torch.equal(pool[0].view(torch.uint8), initial_pool[0].view(torch.uint8))
    assert torch.equal(pool[-1].view(torch.uint8), initial_pool[-1].view(torch.uint8))


@pytest.mark.parametrize("token_innermost", [False, True])
@pytest.mark.parametrize("with_checkpoints", [False, True])
@torch.no_grad()
def test_gdn_chunk_replay_decode_prepare_opcheck(cuda: None, token_innermost: bool, with_checkpoints: bool) -> None:
    """chunk_replay_decode_prepare_op passes torch.library.opcheck for GDN grouped scalar-gate layout."""
    from attn_gym.linear._delta_rule.replay_ops import chunk_replay_decode_prepare_op

    inputs = make_gdn_test_inputs(1, batch=4, key_heads=2, value_heads=4, seed=131)[:5]
    q, k, v = (x.to(torch.bfloat16) for x in inputs[:3])
    gate, beta = inputs[3].float(), inputs[4].float()
    pool = torch.zeros(6, 4, 128, 128, device="cuda")
    replay = _make_replay(6, key_heads=2, value_heads=4, counts=[0, 5, 63, 0, 62, 0])
    if token_innermost:
        replay = ReplayState(
            *(buf.transpose(1, 2).contiguous().transpose(1, 2) for buf in replay[:-1]),
            replay.count,
        )
    slots = _int32([1, 2, 3, 4])
    has_init = torch.tensor([True, True, False, True], device="cuda")
    ckpt_args = (None, None, None)
    if with_checkpoints:
        saved = sentinel_state_checkpoints([1, 1, 1, 0], (4, 128, 128))
        ckpt_args = (saved.state_pool, saved.checkpoint_positions, saved.checkpoint_slots)
    torch.library.opcheck(
        chunk_replay_decode_prepare_op,
        (q, k, v, gate, beta, pool, *replay, slots, has_init, *ckpt_args),
    )


@torch.no_grad()
def test_gdn_replay_decode_kernels_reuse_compiles_across_batch_sizes(cuda: None, triton_compiles) -> None:
    """Decode prepare kernels reuse one binary across batch sizes 1, 16, and 17."""
    pool = torch.zeros(19, 2, 128, 128, device="cuda")
    replay = _make_replay(19, key_heads=1, value_heads=2)
    opts = {"backend": "fused", "batch_invariant": True}
    for index, batch in enumerate((1, 16, 17)):
        inputs = make_gdn_test_inputs(1, batch=batch, key_heads=1, value_heads=2, seed=140 + index)[:5]
        slots = torch.arange(1, batch + 1, device="cuda", dtype=torch.int32)
        if index == 1:
            triton_compiles.clear()
        paged_chunk_gdn(*inputs, pool, slots, replay_state=replay, kernel_options=opts)
    assert triton_compiles.get("_prepare_decode_counts_kernel", 0) == 0
    assert triton_compiles.get("_update_and_gather_kernel", 0) == 0
