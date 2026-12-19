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
from attn_gym.testing import assert_bitwise, clone_replay_state
from attn_gym.testing.gdn import make_gdn_test_inputs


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


@torch.no_grad()
def test_gdn_replay_validation_rejects_bad_gate_and_grad(cuda: None) -> None:
    """A KDA-shaped replay gate and requires_grad reject. Route/pool aliasing is in
    ``test_paged_replay.py``."""
    q, k, v, gate, beta = make_gdn_test_inputs(1, batch=2, key_heads=1, value_heads=2, seed=9)[:5]
    pool = torch.zeros(4, 2, 128, 128, device="cuda")
    slots = _int32([3, 1])

    kda_replay = ReplayState(
        *(torch.zeros((4, *s), device="cuda", dtype=d) for s, d in ReplayState.slot_layout(2, 128, key_heads=1))
    )
    with pytest.raises(ValueError, match="replay_state gate tensor must have shape"):
        paged_chunk_gdn(q, k, v, gate, beta, pool, slots, replay_state=kda_replay)

    replay = _make_replay(4, key_heads=1, value_heads=2, counts=[0, 5, 0, 7])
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

    opt_pool, opt_replay = initial_pool.clone(), clone_replay_state(initial_replay)
    opt_out = paged_chunk_gdn(
        *inputs,
        opt_pool,
        slots,
        cu_seqlens=cu_seqlens,
        replay_state=opt_replay,
        kernel_options={"backend": "fused", "autotune": False},
    )

    request.getfixturevalue("deterministic_algorithms")
    det_pool, det_replay = initial_pool.clone(), clone_replay_state(initial_replay)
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
    assert_bitwise(det_replay, opt_replay, "replay state")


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
            assert_bitwise(replay, ref_replay, "replay state")
    assert triton_compiles.get("_pack_prefill_kernel", 0) == 0
