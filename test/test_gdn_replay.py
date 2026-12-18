"""Replay-backed paged chunk GDN: parity with chunk_gdn, checkpoints, compile, and graphs."""

from __future__ import annotations

import pytest
import torch

from attn_gym._backends.arch import cuda_runs_sm100_kernels
from attn_gym.linear import (
    ReplayState,
    StateCheckpoints,
    chunk_gdn,
    copy_replay_tails,
    paged_chunk_gdn,
)
from attn_gym.linear._delta_rule.replay_ops import (
    chunk_replay_commit_op,
    chunk_replay_prefill_commit_op,
    chunk_replay_prefill_prepare_op,
    chunk_replay_prepare_op,
    chunk_replay_state_gather_op,
    copy_replay_tails_op,
)
from attn_gym.testing import (
    CHECKPOINT_SENTINEL,
    assert_checkpoints_into_cache_match,
    cumulative_sequence_offsets,
    sentinel_state_checkpoints,
)
from attn_gym.testing.gdn import make_gdn_test_inputs

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 0),
    reason="paged chunk GDN replay requires CUDA capability 8.0 or newer",
)

_REPLAY_BACKENDS = pytest.mark.parametrize(
    "backend",
    [
        "fused",
        pytest.param(
            "warpdrive",
            marks=pytest.mark.skipif(
                not cuda_runs_sm100_kernels(),
                reason="warpdrive GDN requires an SM100-family GPU with CuTeDSL",
            ),
        ),
    ],
)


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


@_REPLAY_BACKENDS
@pytest.mark.parametrize(
    "prefill_tokens,total_tokens,slots,key_heads,value_heads,head_dim,scale",
    [
        (37, 72, (2,), 1, 2, 128, None),
        (61, 140, (3, 1), 2, 4, 128, 0.2),
        (29, 70, (0, 2, -1), 2, 2, 64, None),
    ],
    ids=["grouped_single_slot", "grouped_multi_chunk_scale", "d64_with_padding"],
)
@torch.no_grad()
def test_paged_chunk_gdn_replay_matches_unsplit_chunk_gdn(
    prefill_tokens: int,
    total_tokens: int,
    slots: tuple[int, ...],
    key_heads: int,
    value_heads: int,
    head_dim: int,
    scale: float | None,
    backend: str,
) -> None:
    """Mid-chunk prefill plus token-by-token decode matches chunk_gdn bit for bit."""
    q, k, v, gate, beta, _state, _cu = make_gdn_test_inputs(
        total_tokens,
        batch=len(slots),
        key_heads=key_heads,
        value_heads=value_heads,
        key_dim=head_dim,
        seed=48,
    )
    options = {"backend": backend, "batch_invariant": True}
    expected, _ = chunk_gdn(q, k, v, gate, beta, scale=scale, kernel_options=options)
    state_indices = _int32(slots)
    padding = state_indices <= 0
    expected = expected.clone()
    expected[padding] = 0

    num_slots = max(slots) + 1
    state_cache = torch.randn(num_slots, value_heads, head_dim, head_dim, device="cuda")
    replay = _make_replay(num_slots, key_heads=key_heads, value_heads=value_heads, head_dim=head_dim)
    # Seed stale contents that must be ignored on fresh routes and preserved on padding routes.
    for cache in replay[:-1]:
        cache.fill_(float("nan"))
    replay.count.fill_(7)
    active_slots = state_indices[state_indices > 0].long()
    state_cache[active_slots] = float("nan")
    untouched_slots = torch.tensor(
        [s for s in range(num_slots) if s not in set(active_slots.tolist())],
        device="cuda",
        dtype=torch.long,
    )
    state_before = state_cache[untouched_slots].clone()
    replay_before = tuple(cache[untouched_slots].clone() for cache in replay)

    outputs = [
        paged_chunk_gdn(
            q[:, :prefill_tokens],
            k[:, :prefill_tokens],
            v[:, :prefill_tokens],
            gate[:, :prefill_tokens],
            beta[:, :prefill_tokens],
            state_cache,
            state_indices,
            has_initial_state=padding,
            scale=scale,
            kernel_options=options,
            replay_state=replay,
        )
    ]
    for position in range(prefill_tokens, total_tokens):
        outputs.append(
            paged_chunk_gdn(
                q[:, position : position + 1],
                k[:, position : position + 1],
                v[:, position : position + 1],
                gate[:, position : position + 1],
                beta[:, position : position + 1],
                state_cache,
                state_indices,
                scale=scale,
                kernel_options=options,
                replay_state=replay,
            )
        )

    assert torch.equal(torch.cat(outputs, dim=1).view(torch.uint8), expected.view(torch.uint8))
    completed = total_tokens // 64 * 64
    assert torch.equal(replay.count[active_slots, 0], _int32([total_tokens % 64] * active_slots.numel()))
    if completed:
        _, expected_boundary = chunk_gdn(
            q[:, :completed],
            k[:, :completed],
            v[:, :completed],
            gate[:, :completed],
            beta[:, :completed],
            scale=scale,
            output_final_state=True,
            kernel_options=options,
        )
        assert expected_boundary is not None
        expected_state = expected_boundary[state_indices > 0]
    else:
        expected_state = torch.zeros_like(state_cache[active_slots])
    assert torch.equal(state_cache[active_slots].view(torch.uint8), expected_state.view(torch.uint8))
    torch.testing.assert_close(state_cache[untouched_slots], state_before, rtol=0, atol=0, equal_nan=True)
    for cache, before in zip(replay, replay_before, strict=True):
        torch.testing.assert_close(cache[untouched_slots], before, rtol=0, atol=0, equal_nan=True)


@_REPLAY_BACKENDS
@pytest.mark.parametrize("io_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("pool_dtype", [torch.float32, torch.bfloat16])
@torch.no_grad()
def test_paged_chunk_gdn_replay_dtypes_and_all_empty_prefix(
    backend: str, io_dtype: torch.dtype, pool_dtype: torch.dtype
) -> None:
    """Short prefill (<64) clears fresh slots and FP16/BF16 pool contracts match BF16 chunk_gdn."""
    q, k, v, gate, beta, _state, _cu = make_gdn_test_inputs(
        70, batch=1, key_heads=1, value_heads=2, key_dim=128, dtype=io_dtype, seed=19
    )
    options = {"backend": backend, "batch_invariant": True}
    state_cache = torch.full((2, 2, 128, 128), float("nan"), device="cuda", dtype=pool_dtype)
    replay = _make_replay(2, key_heads=1, value_heads=2)
    slots = _int32([1])
    fresh = torch.tensor([False], device="cuda")

    # Prefill 30 tokens (< 64 -> empty prefix), advance to 63, then decode across boundary 64.
    out1 = paged_chunk_gdn(
        q[:, :30],
        k[:, :30],
        v[:, :30],
        gate[:, :30],
        beta[:, :30],
        state_cache,
        slots,
        has_initial_state=fresh,
        kernel_options=options,
        replay_state=replay,
    )
    assert out1.dtype == io_dtype
    torch.testing.assert_close(state_cache[1], torch.zeros_like(state_cache[1]), rtol=0, atol=0)
    out2 = paged_chunk_gdn(
        q[:, 30:63],
        k[:, 30:63],
        v[:, 30:63],
        gate[:, 30:63],
        beta[:, 30:63],
        state_cache,
        slots,
        kernel_options=options,
        replay_state=replay,
    )
    decode_outs = [
        paged_chunk_gdn(
            q[:, t : t + 1],
            k[:, t : t + 1],
            v[:, t : t + 1],
            gate[:, t : t + 1],
            beta[:, t : t + 1],
            state_cache,
            slots,
            kernel_options=options,
            replay_state=replay,
        )
        for t in range(63, 70)
    ]
    assert all(out.dtype == io_dtype for out in decode_outs)
    actual = torch.cat([out1, out2, *decode_outs], dim=1)
    if pool_dtype == torch.float32:
        expected, _ = chunk_gdn(q.bfloat16(), k.bfloat16(), v.bfloat16(), gate, beta, kernel_options=options)
        assert torch.equal(actual.view(torch.uint8), expected.to(io_dtype).view(torch.uint8))
    else:
        # BF16 pool rounds the 64-token boundary state between chunks.
        prefix_out, boundary = chunk_gdn(
            q[:, :64].bfloat16(),
            k[:, :64].bfloat16(),
            v[:, :64].bfloat16(),
            gate[:, :64],
            beta[:, :64],
            output_final_state=True,
            kernel_options=options,
        )
        assert boundary is not None
        tail_out, _ = chunk_gdn(
            q[:, 64:].bfloat16(),
            k[:, 64:].bfloat16(),
            v[:, 64:].bfloat16(),
            gate[:, 64:],
            beta[:, 64:],
            boundary.to(torch.bfloat16),
            kernel_options=options,
        )
        expected = torch.cat([prefix_out, tail_out], dim=1).to(io_dtype)
        assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


@_REPLAY_BACKENDS
@torch.no_grad()
def test_paged_chunk_gdn_replay_matches_full_chunk_across_batch_changes(backend: str) -> None:
    """A decodes across a chunk boundary while B waits, then both resume in reverse order."""
    a = make_gdn_test_inputs(131, key_heads=1, value_heads=2, seed=41)[:5]
    b = make_gdn_test_inputs(70, key_heads=1, value_heads=2, seed=42)[:5]
    opts = {"backend": backend, "batch_invariant": True}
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


@_REPLAY_BACKENDS
@pytest.mark.parametrize("mode", ["decode", "prefill"])
@torch.no_grad()
def test_paged_chunk_gdn_replay_compile_and_cuda_graph(mode: str, backend: str) -> None:
    """Compile fullgraph and CUDA-graph replay GDN decode and packed prefill with grouped heads."""
    q, k, v, gate, beta, _state, _cu = make_gdn_test_inputs(
        1 if mode == "decode" else 64,
        batch=2 if mode == "decode" else 1,
        key_heads=1,
        value_heads=2,
        seed=49 if mode == "decode" else 52,
    )
    state_indices = _int32([3, 1] if mode == "decode" else [2, 3])
    cu_seqlens = None if mode == "decode" else _int32([0, 32, 64])
    has_initial_state = None if mode == "decode" else torch.ones(2, device="cuda", dtype=torch.bool)
    initial_state = torch.randn(5, 2, 128, 128, device="cuda") * (0.0 if mode == "decode" else 0.01)
    initial_replay = _make_replay(5, key_heads=1, value_heads=2)
    if mode == "prefill":
        seed_t = make_gdn_test_inputs(64, batch=5, key_heads=1, value_heads=2, seed=77)[:5]
        for cache, src in zip(initial_replay[:-1], seed_t, strict=True):
            cache.copy_(src)
        initial_replay.count[3, 0] = 48

    options = {"backend": backend, "batch_invariant": True}

    def operation(state_cache, replay_state):
        return paged_chunk_gdn(
            q,
            k,
            v,
            gate,
            beta,
            state_cache,
            state_indices,
            cu_seqlens=cu_seqlens,
            has_initial_state=has_initial_state,
            kernel_options=options,
            replay_state=replay_state,
        )

    compiled_operation = torch.compile(operation, fullgraph=True)
    compiled_operation(initial_state.clone(), _clone_replay(initial_replay))
    torch.cuda.synchronize()

    graph_state = initial_state.clone()
    graph_replay = _clone_replay(initial_replay)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_output = operation(graph_state, graph_replay)

    graph_state.copy_(initial_state)
    for dst, src in zip(graph_replay, initial_replay, strict=True):
        dst.copy_(src)
    if mode == "decode":
        state_indices.copy_(_int32([4, 2]))
        v.mul_(0.75)
    else:
        assert cu_seqlens is not None
        state_indices.copy_(_int32([3, 2]))
        cu_seqlens.copy_(_int32([0, 16, 64]))
        graph_replay.count[2, 0] = 32
        graph_replay.count[3, 0] = 16

    eager_state, compiled_state = graph_state.clone(), graph_state.clone()
    eager_replay, compiled_replay = _clone_replay(graph_replay), _clone_replay(graph_replay)
    expected = operation(eager_state, eager_replay)
    actual = compiled_operation(compiled_state, compiled_replay)
    graph.replay()
    torch.cuda.synchronize()

    assert torch.equal(actual, expected)
    assert torch.equal(compiled_state, eager_state)
    _assert_replay_equal(compiled_replay, eager_replay)
    assert torch.equal(graph_output, expected)
    assert torch.equal(graph_state, eager_state)
    _assert_replay_equal(graph_replay, eager_replay)


@_REPLAY_BACKENDS
@pytest.mark.parametrize("prefix", [150, 128], ids=["mid-chunk", "chunk-boundary"])
@torch.no_grad()
def test_gdn_replay_checkpoints_and_copy_replay_tails_restore_prefix(backend: str, prefix: int) -> None:
    """copy_replay_tails + StateCheckpoints restore a grouped-head GDN prefix bit for bit."""
    total = 200
    inputs = make_gdn_test_inputs(total, key_heads=1, value_heads=2, seed=81)[:5]
    options = {"backend": backend, "batch_invariant": True}
    full_out, _ = chunk_gdn(*inputs, kernel_options=options)

    # Save prefix checkpoint (boundary state + replay tail) from slot 1 into slot 2.
    pool = torch.zeros(4, 2, 128, 128, device="cuda")
    replay = _make_replay(4, key_heads=1, value_heads=2)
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

    # Resume from saved slot 2 for the remaining tokens via mixed prefill + decode.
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


@_REPLAY_BACKENDS
@pytest.mark.parametrize("mode,state_dtype", [("packed", torch.float32), ("decode", torch.bfloat16)])
@torch.no_grad()
def test_gdn_replay_checkpoints_match_chunk_boundaries(backend: str, mode: str, state_dtype: torch.dtype) -> None:
    """StateCheckpoints during GDN replay publish the exact completed 64-token boundaries."""
    packed = mode == "packed"
    if packed:
        lengths = [0, 1, 180, 155, 70]
        routes = [5, 2, 4, 1, 3]
        flags = [True, True, True, False, True]
        counts = [0, 63, 63, 25, 19, 11]
        positions = [3, 1, 118, 73, 71]
        boundaries = [0, 64, 128, 64, 0]
    else:
        lengths = [1] * 5
        routes = [4, 2, 1, 5, 3]
        flags = [True, True, False, True, True]
        counts = [0, 63, 63, 63, 62, 63]
        positions = [1, 1, 1, 2, 0]
        boundaries = [0, 64, 0, 0, 0]

    tensors = make_gdn_test_inputs(
        sum(lengths) if packed else 1,
        batch=1 if packed else len(lengths),
        key_heads=1,
        value_heads=2,
        seed=63,
    )[:5]
    # Extra slots past routes hold in-cache checkpoints in the shared-pool check below.
    num_slots = len(counts) + len(routes)
    cache = torch.randn(num_slots, 2, 128, 128, device="cuda", dtype=state_dtype) * 0.01
    replay = _make_replay(num_slots, key_heads=1, value_heads=2, counts=counts + [0] * len(routes))
    seed_t = make_gdn_test_inputs(64, batch=num_slots, key_heads=1, value_heads=2, seed=73)[:5]
    for buf, src in zip(replay[:-1], seed_t, strict=True):
        buf.copy_(src)
    cache[1].fill_(float("nan"))
    for buf in replay[:-1]:
        buf[1].fill_(float("nan"))

    saved = sentinel_state_checkpoints(positions, (2, 128, 128))
    opts = {"backend": backend, "batch_invariant": True}
    expected_states = torch.full_like(saved.state_pool, CHECKPOINT_SENTINEL)
    token_start = 0
    for seq, (length, slot, has_state, stop) in enumerate(zip(lengths, routes, flags, boundaries, strict=True)):
        if stop:
            replayed = counts[slot] if has_state else 0
            new_tokens = tuple(
                t[:, token_start : token_start + length] if packed else t[seq : seq + 1, :length] for t in tensors
            )
            logical = tuple(
                torch.cat((buf[slot : slot + 1, :replayed], new), dim=1)[:, :stop]
                for buf, new in zip(replay[:-1], new_tokens, strict=True)
            )
            init = cache[slot : slot + 1].float()
            _, state = chunk_gdn(
                *logical,
                init if has_state else torch.zeros_like(init),
                cu_seqlens=cumulative_sequence_offsets([stop]),
                output_final_state=True,
                kernel_options=opts,
            )
            assert state is not None
            expected_states[saved.checkpoint_slots[seq]].copy_(state[0])
        token_start += length

    kwargs = {
        "cu_seqlens": cumulative_sequence_offsets(lengths) if packed else None,
        "has_initial_state": torch.tensor(flags, device="cuda"),
        "kernel_options": opts,
    }
    slots = _int32(routes)
    initial_cache, initial_replay = cache.clone(), _clone_replay(replay)
    base_cache, base_replay = cache.clone(), _clone_replay(replay)
    expected_out = paged_chunk_gdn(*tensors, base_cache, slots, replay_state=base_replay, **kwargs)
    out = paged_chunk_gdn(*tensors, cache, slots, replay_state=replay, state_checkpoints=saved, **kwargs)
    torch.testing.assert_close(out, expected_out, rtol=0, atol=0)
    torch.testing.assert_close(cache, base_cache, rtol=0, atol=0, equal_nan=True)
    _assert_replay_equal(replay, base_replay)
    torch.testing.assert_close(saved.state_pool, expected_states, rtol=0, atol=0)
    assert_checkpoints_into_cache_match(
        lambda pool, ckpt: paged_chunk_gdn(
            *tensors, pool, slots, replay_state=_clone_replay(initial_replay), state_checkpoints=ckpt, **kwargs
        ),
        initial_cache,
        saved,
        list(range(len(counts), num_slots)),
        [i for i, boundary in enumerate(boundaries) if boundary],
    )


@pytest.mark.parametrize("token_innermost", [False, True])
def test_gdn_replay_and_copy_tails_opcheck(token_innermost: bool) -> None:
    """Shared replay custom ops and copy_replay_tails pass opcheck on grouped-head scalar-gate GDN."""
    q, k, v, gate, beta, _state, _cu = make_gdn_test_inputs(5, key_heads=1, value_heads=2, seed=11)
    inputs = (q, k, v, gate, beta)
    if token_innermost:
        inputs = tuple(t.movedim(1, -1).contiguous().movedim(-1, 1) for t in inputs)
    replay = _make_replay(5, key_heads=1, value_heads=2, counts=[0, 61, 62, 0, 0])
    torch.library.opcheck(
        copy_replay_tails_op,
        (*inputs, *replay, _int32([0, 3, 5]), _int32([2, 1]), None, _int32([3, 2]), _int32([4, 3])),
    )

    dense = make_gdn_test_inputs(2 if token_innermost else 1, batch=2, key_heads=1, value_heads=2, seed=12)[:5]
    if token_innermost:
        dense = tuple(t.movedim(1, -1).contiguous().movedim(-1, 1) for t in dense)
    q_d, k_d, v_d, g_d, b_d = (t[:, :1] for t in dense)
    state_cache = torch.zeros(4, 2, 128, 128, device="cuda")
    replay1 = _make_replay(4, key_heads=1, value_heads=2)
    indices = _int32([3, 1])
    prep_args = (q_d, k_d, v_d, g_d, b_d, state_cache, *replay1, indices, None)
    torch.library.opcheck(chunk_replay_prepare_op, prep_args)
    prepared = chunk_replay_prepare_op(*prep_args)
    ckpt = sentinel_state_checkpoints([1, 0], (2, 128, 128))
    torch.library.opcheck(
        chunk_replay_commit_op,
        (
            torch.randn_like(prepared[-2]),
            indices,
            None,
            prepared[-1],
            state_cache,
            replay1.count,
            ckpt.state_pool,
            ckpt.checkpoint_positions,
            ckpt.checkpoint_slots,
        ),
    )
    prefill_cu = _int32([0, 2, 4]) if token_innermost else _int32([0, 1, 2])
    prefill_args = (*dense, state_cache, *replay1, indices, None, prefill_cu)
    torch.library.opcheck(chunk_replay_prefill_prepare_op, prefill_args)
    torch.library.opcheck(chunk_replay_prefill_prepare_op, (*prefill_args, _int32([1, 1])))
    prefill_prepared = chunk_replay_prefill_prepare_op(*prefill_args)
    torch.library.opcheck(chunk_replay_state_gather_op, (state_cache, indices))
    torch.library.opcheck(
        chunk_replay_prefill_commit_op,
        (
            prefill_prepared[2],
            prefill_prepared[9],
            prefill_prepared[6],
            *prefill_prepared[7:12],
            prefill_prepared[12],
            indices,
            *replay1,
            dense[2],
        ),
    )


def test_gdn_copy_replay_tails_reuses_binary_across_packed_shapes(triton_compiles) -> None:
    """Scalar-gate grouped-head copy_replay_tails compiles one binary across packed shapes."""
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
    assert triton_compiles.total() == 1


@torch.no_grad()
def test_gdn_replay_validation_and_grid_limit_preserve_caches() -> None:
    """Wrong replay gate shape, aliasing, grad, and grid-y overflow reject without mutating state."""
    q, k, v, gate, beta = make_gdn_test_inputs(1, batch=2, key_heads=1, value_heads=2, seed=9)[:5]
    pool = torch.zeros(4, 2, 128, 128, device="cuda")
    slots = _int32([3, 1])

    # 4D KDA replay_gate rejected by GDN.
    kda_replay = ReplayState(
        *(torch.zeros((4, *s), device="cuda", dtype=d) for s, d in ReplayState.slot_layout(2, 128, key_heads=1))
    )
    with pytest.raises(ValueError, match="replay_state gate tensor must have shape"):
        paged_chunk_gdn(q, k, v, gate, beta, pool, slots, replay_state=kda_replay)

    # Aliasing between routes and state_cache rejected before any mutation.
    aliased_slots = pool.view(torch.int32).view(-1)[-2:]
    aliased_slots.copy_(slots)
    replay = _make_replay(4, key_heads=1, value_heads=2, counts=[0, 5, 0, 7])
    pool_before = pool.clone()
    replay_before = _clone_replay(replay)
    with pytest.raises(ValueError, match="state_cache must not alias state_indices"):
        paged_chunk_gdn(q, k, v, gate, beta, pool, aliased_slots, replay_state=replay)
    assert torch.equal(pool, pool_before)
    _assert_replay_equal(replay, replay_before)

    # Grad rejected.
    with torch.enable_grad(), pytest.raises(RuntimeError, match="inference-only"):
        paged_chunk_gdn(q.requires_grad_(), k, v, gate, beta, pool, slots, replay_state=replay)

    # Grid-y limit on fused backend preserves caches before mutation.
    sequences = 65536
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


@pytest.mark.parametrize("pin", ["option", "deterministic"])
@pytest.mark.parametrize("mode", ["decode", "prefill"])
@torch.no_grad()
def test_paged_chunk_gdn_replay_autotune_pinning(pin: str, mode: str, no_benchmarking: None) -> None:
    """Replay-backed fused GDN pins without benchmarking under autotune=False or deterministic mode."""
    decode = mode == "decode"
    inputs = make_gdn_test_inputs(1 if decode else 70, batch=2 if decode else 1, key_heads=1, value_heads=2, seed=31)[
        :5
    ]
    pool = torch.zeros(4, 2, 128, 128, device="cuda")
    replay = _make_replay(4, key_heads=1, value_heads=2, counts=[0, 63, 15, 0])
    slots = _int32([1, 2])
    cu_seqlens = None if decode else _int32([0, 35, 70])
    options = {"backend": "fused", "autotune": pin == "deterministic"}
    previous = torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(pin == "deterministic")
        out = paged_chunk_gdn(
            *inputs,
            pool,
            slots,
            cu_seqlens=cu_seqlens,
            replay_state=replay,
            kernel_options=options,
        )
    finally:
        torch.use_deterministic_algorithms(previous)
    assert out.shape == inputs[2].shape


@_REPLAY_BACKENDS
@pytest.mark.parametrize(
    "mode,shapes",
    [
        ("decode", [(1, 1, 1), (16, 1, 16), (17, 1, 17)]),
        ("prefill", [(1, 70, 2), (1, 128, 2), (1, 95, 2)]),
    ],
    ids=["decode", "prefill"],
)
@torch.no_grad()
def test_paged_chunk_gdn_replay_shapes_reuse_compiled_kernels(
    mode: str, shapes: list[tuple[int, int, int]], triton_compiles, backend: str
) -> None:
    """Grouped-head scalar-gate GDN replay reuses compiled paged_replay kernels across shapes."""
    from triton.runtime.jit import KernelInterface

    from attn_gym.linear._delta_rule.triton import paged_replay

    replay_kernels = {name for name, value in vars(paged_replay).items() if isinstance(value, KernelInterface)}
    num_slots = 1 + max(requests for _, _, requests in shapes)
    pool = torch.zeros(num_slots, 2, 128, 128, device="cuda")
    replay = _make_replay(num_slots, key_heads=1, value_heads=2)
    for index, (batch, tokens, requests) in enumerate(shapes):
        inputs = make_gdn_test_inputs(tokens, batch=batch, key_heads=1, value_heads=2, seed=50 + index)[:5]
        cu_seqlens = None
        if mode == "prefill" and batch == 1:
            cu_seqlens = torch.linspace(0, tokens, requests + 1, device="cuda").round().int()
        if index == 1:
            triton_compiles.clear()
        paged_chunk_gdn(
            *inputs,
            pool,
            torch.arange(1, requests + 1, device="cuda", dtype=torch.int32),
            cu_seqlens=cu_seqlens,
            kernel_options={"backend": backend, "autotune": False},
            replay_state=replay,
        )
    assert replay_kernels
    assert {name: triton_compiles[name] for name in replay_kernels & triton_compiles.keys()} == {}


@_REPLAY_BACKENDS
@torch.no_grad()
def test_paged_chunk_gdn_replay_dynamic_compile(backend: str) -> None:
    """Dynamic fullgraph torch.compile executes replay-backed GDN across changing batch/token shapes."""
    opts = {"backend": backend, "batch_invariant": True}

    def run(q, k, v, gate, beta, pool, slots, replay, cu_seqlens):
        return paged_chunk_gdn(
            q,
            k,
            v,
            gate,
            beta,
            pool,
            slots,
            cu_seqlens=cu_seqlens,
            replay_state=replay,
            kernel_options=opts,
        )

    compiled = torch.compile(run, fullgraph=True, dynamic=True)
    for batch, tokens, cu in ((2, 1, None), (3, 1, None), (1, 70, [0, 30, 70]), (1, 140, [0, 64, 140])):
        requests = batch if cu is None else len(cu) - 1
        inputs = make_gdn_test_inputs(tokens, batch=batch, key_heads=1, value_heads=2, seed=90 + tokens)[:5]
        slots = torch.arange(1, requests + 1, device="cuda", dtype=torch.int32)
        cu_t = None if cu is None else _int32(cu)
        eager_pool = torch.zeros(requests + 2, 2, 128, 128, device="cuda")
        comp_pool = eager_pool.clone()
        eager_replay = _make_replay(requests + 2, key_heads=1, value_heads=2)
        comp_replay = _clone_replay(eager_replay)
        expected = run(*inputs, eager_pool, slots, eager_replay, cu_t)
        actual = compiled(*inputs, comp_pool, slots, comp_replay, cu_t)
        assert torch.equal(actual, expected)
        assert torch.equal(comp_pool, eager_pool)
        _assert_replay_equal(comp_replay, eager_replay)
