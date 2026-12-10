# SPDX-License-Identifier: BSD-3-Clause
"""The 128-token recompute writes chunk-entry states, final states and log2 transitions."""

from __future__ import annotations

import math
from itertools import accumulate, pairwise

import pytest
import torch

from attn_gym.linear._delta_rule.wd_support import NO_DT_LIMIT
from attn_gym.testing.kda import (
    assert_low_precision_accuracy,
    cumulative_sequence_offsets,
)
from attn_gym.testing.mamba2 import make_mamba2_inputs, runs_warpdrive

pytestmark = pytest.mark.skipif(not runs_warpdrive(), reason="requires warpdrive on SM100")

CHUNK = 128


def _launch(
    lengths,
    b,
    x,
    dt,
    a,
    bias=None,
    seed=None,
    *,
    softplus=False,
    limits=NO_DT_LIMIT,
    op=None,
    max_ctas=None,
    represent_empty=False,
    checkpoints=True,
):
    from attn_gym.linear._delta_rule.warpdrive.common import chunk_series_rows, uncut_work_items
    from attn_gym.linear._delta_rule.warpdrive.mamba2_recompute import (
        mamba2_recompute,
    )

    tokens, heads, p = x.shape
    cu = cumulative_sequence_offsets(lengths)
    items, count = uncut_work_items(cu, heads, b_t=CHUNK, dstate_dst=False)
    if represent_empty:
        # The regular uncut planner omits empty docs. A zero-trip item is also legal (e.g.
        # an empty piece): it must retire the ticket and produce its identity summary.
        empty = [
            [seq, h, 0, 0, 0, 0, start, start, seq, -1]
            for seq, (start, end) in enumerate(pairwise(accumulate(lengths, initial=0)))
            if start == end
            for h in range(heads)
        ]
        if empty:
            items = torch.cat((items[: int(count[0])], items.new_tensor(empty)))
            count.fill_(len(items))
    counter = torch.zeros(2, dtype=torch.int32, device=x.device)
    layout = (heads, p, b.shape[-1])
    series = (
        x.new_full((chunk_series_rows(tokens, len(lengths), CHUNK), *layout), torch.nan)
        if checkpoints
        else None
    )
    final = dt.new_full((len(lengths), *layout), torch.nan)
    transition = dt.new_full((len(lengths), heads), torch.nan)
    mamba2_recompute(
        b,
        x,
        dt,
        a,
        bias,
        items,
        count,
        counter,
        series,
        state_in=seed,
        final_state=final,
        transition_out=transition,
        dt_softplus=softplus,
        dt_limit=limits,
        op=op,
        max_ctas=max_ctas,
    )
    return series, final, transition


def _states(lengths, b, x, dt, a, bias, seed, softplus, limits, precision):
    """Token recurrence, independent of the block scan, tensor core math and padded row ABI."""
    heads, p = x.shape[1:]
    b = b.to(precision).repeat_interleave(heads // b.shape[1], dim=1)
    x, dt, a = x.to(precision), dt.to(precision), a.to(precision)
    if bias is not None:
        dt = dt + bias.to(precision)
    if softplus:
        dt = torch.nn.functional.softplus(dt)
    if limits != NO_DT_LIMIT:
        dt = dt.clamp(*limits)
    log_decay = dt * a
    carry = log_decay.exp()
    series, final, transition = [], [], []
    for seq, (start, end) in enumerate(pairwise(accumulate(lengths, initial=0))):
        state = (
            seed[seq].to(precision) if seed is not None else x.new_zeros((heads, p, b.shape[2]))
        )
        for t in range(start, end):
            if (t - start) % CHUNK == 0:
                series.append(state)
            update = (x[t] * dt[t, :, None])[:, :, None] * b[t, :, None, :]
            state = state * carry[t, :, None, None] + update
        final.append(state)
        transition.append(log_decay[start:end].sum(0) / math.log(2))
    return series, final, torch.stack(transition)


def _check_ragged(lengths, *, dtype=torch.bfloat16, seed_dtype=None, checked=False, clamp=False):
    from attn_gym.linear._delta_rule.warpdrive.mamba2_recompute import Mamba2Recompute

    heads, groups = 4, 2
    inp = make_mamba2_inputs(
        1, sum(lengths), heads=heads, groups=groups, state_dim=128, dtype=dtype
    )
    b, x, dt, a = inp["B"][0], inp["x"][0], inp["dt"][0], inp["A"]
    bias = inp["dt_bias"] if seed_dtype is not None else None
    seed = None
    if seed_dtype is not None:
        gen = torch.Generator(device=x.device).manual_seed(17)
        seed = torch.randn(len(lengths), heads, 64, 128, device=x.device, generator=gen).to(
            seed_dtype
        )
    limits = (0.08, 0.3) if clamp else NO_DT_LIMIT
    op = None
    if checked:
        op = Mamba2Recompute(
            "bf16",
            state_dtype="fp32",
            has_bias=True,
            final_state=True,
            transition_out=True,
            dt_softplus=True,
            dt_limit=limits,
            checked=True,
            alias_check="strict",
            liveness_check="strict",
        )
    operands = (lengths, b, x, dt, a, bias, seed)
    series, final, transition = _launch(
        *operands,
        softplus=True,
        limits=limits,
        op=op,
        max_ctas=1 if checked else None,
        represent_empty=True,
    )
    high, low = [
        _states(*operands, True, limits, precision) for precision in (torch.float64, torch.float32)
    ]
    live_rows = [
        start // CHUNK + seq + c
        for seq, (start, end) in enumerate(pairwise(accumulate(lengths, initial=0)))
        for c in range(math.ceil((end - start) / CHUNK))
    ]
    for row, expected, eager in zip(live_rows, high[0], low[0], strict=True):
        assert_low_precision_accuracy(
            series[row], expected, eager.to(dtype), f"entry row {row}", source_dtype=dtype
        )
    slack = sorted(set(range(len(series))) - set(live_rows))
    assert series[slack].isnan().all(), "a checkpoint store reached an unowned row"
    for seq, (expected, eager) in enumerate(zip(high[1], low[1], strict=True)):
        assert_low_precision_accuracy(
            final[seq], expected, eager, f"final {seq}", source_dtype=dtype
        )
        if lengths[seq] == 0:
            assert torch.equal(final[seq], expected.float())
    torch.testing.assert_close(transition.double(), high[2], rtol=2e-6, atol=0)
    if op is not None:
        from attn_gym.testing.warpdrive import assert_checked_pipeline

        assert_checked_pipeline(op)


@pytest.mark.parametrize(
    ("dtype", "seed_dtype", "clamp"),
    [
        (torch.bfloat16, torch.float32, False),
        (torch.float16, None, False),
        (torch.bfloat16, torch.bfloat16, True),
    ],
    ids=["fp32-seed", "fp16-zero-seed", "bf16-seed-clamp"],
)
def test_grouped_ragged_entry_series_and_summary(dtype, seed_dtype, clamp):
    _check_ragged((0, 1, 127, 128, 129, 641), dtype=dtype, seed_dtype=seed_dtype, clamp=clamp)


def test_checked_zero_one_and_wrapping_trips_on_one_cta():
    _check_ragged((0, 128, 641), seed_dtype=torch.float32, checked=True)


def test_summary_without_series_matches_fp64_and_checkpointed_kernel():
    """Independent pieces include an explicit zero-trip item and a ragged pipeline wrap."""
    from attn_gym.linear._delta_rule.warpdrive.mamba2_recompute import Mamba2Recompute

    lengths = (128, 641, 0, 1)
    inp = make_mamba2_inputs(1, sum(lengths), heads=4, groups=2, state_dim=128)
    operands = (lengths, inp["B"][0], inp["x"][0], inp["dt"][0], inp["A"], inp["dt_bias"], None)
    params = {"softplus": True, "represent_empty": True, "max_ctas": 1}
    _, full, full_transition = _launch(*operands, **params)
    op = Mamba2Recompute(
        "bf16",
        checkpoints=False,
        final_state=True,
        transition_out=True,
        dt_softplus=True,
        has_bias=True,
        checked=True,
        alias_check="strict",
        liveness_check="strict",
    )
    _, summary, transition = _launch(*operands, **params, checkpoints=False, op=op)
    assert torch.equal(summary, full)
    assert torch.equal(transition, full_transition)
    _, high, expected_transition = _states(*operands, True, NO_DT_LIMIT, torch.float64)
    _, low, _ = _states(*operands, True, NO_DT_LIMIT, torch.float32)
    for piece, (expected, eager) in enumerate(zip(high, low, strict=True)):
        assert_low_precision_accuracy(summary[piece], expected, eager, f"piece {piece}")
    torch.testing.assert_close(transition.double(), expected_transition, rtol=2e-6, atol=0)


@pytest.mark.parametrize("seeded", [False, True])
def test_direct_prefix_matches_prefill_final_state(seeded):
    from attn_gym.linear._delta_rule.warpdrive.drivers.mamba2 import mamba2_forward
    from attn_gym.linear._delta_rule.warpdrive.mamba2_recompute import (
        Mamba2Recompute,
        mamba2_recompute,
    )

    lengths = (0, 1, 257)
    cu = cumulative_sequence_offsets(lengths)
    inp = make_mamba2_inputs(1, sum(lengths), heads=2, groups=1, state_dim=128)
    c, b, x, dt = (inp[key][0] for key in ("C", "B", "x", "dt"))
    # Force a split in the first head and signed growth in the second, without overflowing state.
    dt[:, 0] = 4.0
    dt[:, 1] = -0.025
    a = dt.new_full((2,), -1.0)
    shape = (len(lengths), 2, 64, 128)
    seed = dt.new_full(shape, 0.125) if seeded else None
    _, expected = mamba2_forward(
        c, b, x, None, dt, cu, a=a, initial_state=seed, output_final_state=True
    )
    rows = []
    for seq, (start, end) in enumerate(pairwise(accumulate(lengths, initial=0))):
        chunks = math.ceil((end - start) / 64)
        rows.extend([seq, h, 0, chunks, 0, chunks, start, end, seq, -1] for h in range(2))
    items = cu.new_tensor(rows)
    final = dt.new_full(shape, torch.nan)
    op = Mamba2Recompute(
        "bf16",
        checkpoints=False,
        final_state=True,
        chunk_size=64,
        state_dtype="fp32" if seeded else None,
        checked=True,
        alias_check="strict",
        liveness_check="strict",
    )
    mamba2_recompute(
        b,
        x,
        dt,
        a,
        None,
        items,
        cu.new_tensor([len(rows)]),
        cu.new_zeros(2),
        None,
        state_in=seed,
        final_state=final,
        op=op,
        max_ctas=1,
    )
    assert torch.equal(final, expected)
    from attn_gym.testing.warpdrive import assert_checked_pipeline

    assert_checked_pipeline(op)


def test_direct_prefix_skips_disabled_final_destination():
    from attn_gym.linear._delta_rule.warpdrive.mamba2_recompute import (
        Mamba2Recompute,
        mamba2_recompute,
    )

    inp = make_mamba2_inputs(1, 1, heads=1, groups=1, state_dim=128)
    b, x, dt = (inp[key][0] for key in ("B", "x", "dt"))
    # The unguarded store to row -1 lands in a real guard row, not an unrelated allocation.
    slab = dt.new_full((2, 1, 64, 128), 42.0)
    items = torch.tensor([[0, 0, 0, 1, 0, 1, 0, 1, -1, -1]], dtype=torch.int32, device=x.device)
    op = Mamba2Recompute("bf16", checkpoints=False, final_state=True, chunk_size=64)
    mamba2_recompute(
        b,
        x,
        dt,
        inp["A"],
        None,
        items,
        items.new_ones(1),
        items.new_zeros(2),
        None,
        final_state=slab[1:],
        op=op,
    )
    assert torch.all(slab == 42.0)


def test_shape_classes_reuse_one_compiled_kernel():
    from attn_gym.linear._delta_rule.warpdrive.mamba2_recompute import (
        compile_mamba2_recompute,
    )

    compile_mamba2_recompute.cache_clear()
    classes = ((1,), (16,) * 16, (129, 3, 253))
    for lengths in classes:
        _check_ragged(lengths)
    info = compile_mamba2_recompute.cache_info()
    assert (info.currsize, info.hits + info.misses) == (1, len(classes)), info


@pytest.mark.parametrize("table", ["planned", "compacted", "overallocated"])
def test_unseeded_checkpoint_capacity_includes_empty_sequences(table):
    from attn_gym.linear._delta_rule.warpdrive.drivers.plan import work_item_table
    from attn_gym.linear._delta_rule.warpdrive.mamba2_recompute import (
        mamba2_recompute,
    )
    from attn_gym.linear._delta_rule.warpdrive.work_tables import build_work_table

    # Only sequence 2 is live. Its last chunk enters at padded row 3, regardless of
    # how many work-table rows the caller reserved or the planner actually filled.
    lengths, heads = (0, 0, 129), 2
    tokens = sum(lengths)
    cu = cumulative_sequence_offsets(lengths)
    items = work_item_table((len(lengths) + (table == "overallocated")) * heads, cu.device)
    count = cu.new_empty(1)
    counter = cu.new_empty(2)
    build_work_table(
        cu, items, count, n_heads_out=heads, b_t=CHUNK, scheduler=counter, tokens=tokens
    )
    if table == "compacted":
        items = items[:heads]
    kwargs = {} if table == "planned" else {"num_sequences": len(lengths)}
    x = torch.ones(tokens, heads, 64, dtype=torch.bfloat16, device=cu.device)
    b = x.new_ones((tokens, 1, 128))
    dt = x.new_ones((tokens, heads), dtype=torch.float32)
    args = (b, x, dt, dt.new_zeros(heads), None, items, count, counter)
    series = x.new_full((4, heads, 64, 128), torch.nan)
    with pytest.raises(ValueError, match="checkpoints requires at least 4 rows"):
        mamba2_recompute(*args, series[:-1], **kwargs)
    mamba2_recompute(*args, series, **kwargs)
    assert series[:2].isnan().all()
    assert torch.all(series[2] == 0)
    assert torch.all(series[3] == CHUNK)


def test_zero_token_storage_copies_each_explicit_empty_piece_seed():
    _check_ragged((0, 0), seed_dtype=torch.float32)


@pytest.mark.parametrize("invalid", ["aliased_state", "reversed_dt_limit", "wide_dt_stride"])
def test_recompute_rejects_invalid_inputs_before_launch(invalid):
    from attn_gym.linear._delta_rule.warpdrive.mamba2_recompute import (
        mamba2_recompute,
    )

    x = torch.ones(1, 1, 64, device="cuda", dtype=torch.bfloat16)
    b = x.new_ones((1, 1, 128))
    dt = torch.ones(1, 1, device=x.device)
    state = dt.new_zeros(1, 1, 64, 128)
    kwargs = {}
    if invalid == "aliased_state":
        kwargs = {"state_in": state, "final_state": state}
        match = "final_state may not alias"
    elif invalid == "reversed_dt_limit":
        kwargs = {"dt_limit": (2.0, 1.0)}
        match = "dt_limit"
    else:
        dt = dt.as_strided(dt.shape, (2**31, 1))
        match = "strides and offsets must fit int32"
    items = torch.zeros(1, 10, dtype=torch.int32, device=x.device)
    count, counter = items.new_zeros(1), items.new_zeros(1)
    with pytest.raises(ValueError, match=match):
        mamba2_recompute(
            b, x, dt, dt.new_zeros(1), None, items, count, counter, state.to(x.dtype), **kwargs
        )


def test_zero_active_items_leave_every_output_untouched():
    # Positive storage capacity but no active tokens or work items.
    inp = make_mamba2_inputs(1, 16, state_dim=128)
    results = _launch((0, 0), inp["B"][0], inp["x"][0], inp["dt"][0], inp["A"])
    assert all(t.isnan().all() for t in results)


@pytest.mark.parametrize(
    "options",
    [
        {"state_dtype": "fp32"},
        {"checkpoints": False, "final_state": True, "transition_out": True},
        {"checkpoints": False, "final_state": True, "chunk_size": 64, "state_dtype": "fp32"},
    ],
    ids=["entry-checkpoints", "affine-summary", "direct-prefix"],
)
def test_production_ptx(tmp_path, options):
    from attn_gym.linear._delta_rule.warpdrive.mamba2_recompute import (
        Mamba2Recompute,
        compile_mamba2_recompute,
    )
    from attn_gym.testing.warpdrive import assert_state_pipeline_ptx

    assert_state_pipeline_ptx(
        tmp_path, compile_mamba2_recompute, Mamba2Recompute("bf16", **options)
    )


def test_range_safe_carries_and_writes():
    """Observe the previous chunk through both its entry checkpoint and the FP32 final.

    Heads isolate steep carry, a write whose dt*x overflows, an underflowing exp2(delta),
    a subnormal step, and two negative linear steps (no-clamp sentinel), one growing
    normal, subnormal and zero carry values by a factor too large for FP32.
    """
    heads, tokens = 6, CHUNK + 1
    x = torch.zeros(tokens, heads, 64, dtype=torch.bfloat16, device="cuda")
    b = x.new_zeros((tokens, 1, 128))
    b[0] = 1
    x[0, :, :] = x.new_tensor([0, 2**70, 1, 2**60, 1.5, 0])[:, None]
    dt = torch.zeros(tokens, heads, dtype=torch.float32, device="cuda")
    ln2 = math.log(2)
    dt[0] = dt.new_tensor([155 * ln2, 2.0**60, 2.0**120, 2.0**-127, -0.5, 0])
    dt[1] = dt.new_tensor([0, 64 * ln2 * 2.0**60, 155 * ln2 * 2.0**120, 0, 0, -150 * ln2])
    a = dt.new_tensor([-1, -(2.0**-60), -(2.0**-120), -1, -1, -1])
    seed = dt.new_zeros((1, heads, 64, 128))
    seed[:, 0] = 2.0**79
    seed[:, 5, :, :2] = dt.new_tensor([2.0**-120, 2.0**-127])
    series, final, _ = _launch((tokens,), b, x, dt, a, seed=seed)
    expected = dt.new_tensor([2.0**-76, 2.0**66, 2.0**-35, 2.0**-67, -0.75, 0.0])
    expected = expected[:, None, None].expand_as(final[0]).clone()
    expected[5, :, :2] = dt.new_tensor([2.0**30, 2.0**23])
    for actual in (series[1], final[0]):
        torch.testing.assert_close(actual.float(), expected, atol=0, rtol=torch.finfo(x.dtype).eps)
