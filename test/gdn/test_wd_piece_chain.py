"""warpdrive piece chain (``piece_chain``): the chain prologue's piece table, work tables and
chunk row table, and the fp32 state chain.

The tables are compared exactly with a Python model (bitonic network included) and the state
chain with an fp64 recurrence; both run on the ``[linear]`` CuTeDSL floor.
"""

from __future__ import annotations

import itertools
import math

import pytest
import torch
from test_wd_work_tables import (
    FIELDS,
    SENTINEL,
    chunk_rows_reference,
    cu_of,
    lpt,
)

from attn_gym._backends.arch import cuda_runs_sm100_kernels
from attn_gym.testing.gdn import device_plan_terms
from attn_gym.testing.kda import relative_rms_error

pytestmark = pytest.mark.skipif(
    not cuda_runs_sm100_kernels(),
    reason="the warpdrive piece chain targets an SM100-family GPU",
)


def pc():
    from attn_gym.linear._delta_rule.warpdrive import piece_chain

    return piece_chain


# ---- Python model of the piece table and its work tables ---------------------------------------


def piece_table_reference(cu, slots, heads, b_t, span_budget=0):
    """``(cu_pieces, main_rows, summary_rows)`` of the chain prologue over ``slots`` slots."""
    cu = cu.tolist()
    seqs = len(cu) - 1
    total_chunks = math.ceil((cu[-1] - cu[0]) / b_t)
    lens = [cu[b + 1] - cu[b] for b in range(seqs)]
    if span_budget:
        # NOTE [Length-aware pieces]: one sequence's span of the per-head SM budget, floors.
        span = max(math.ceil(total_chunks / span_budget), 1)

        def count(length, span):
            return max(math.ceil(length / b_t) // span, 1)

    else:
        span = max(math.ceil(total_chunks / slots), 1)

        def count(length, span):
            return max(math.ceil(math.ceil(length / b_t) / span), 1)

        if seqs > 1 and sum(count(n, span) for n in lens) > slots:
            span = max(math.ceil(total_chunks / (slots - seqs + 1)), 1)
    cu_pieces = [None] * (slots + 1)
    main, summary = [], []
    running_main = running_summary = 0
    for b, length in enumerate(lens):
        chunks = math.ceil(length / b_t)
        own = max(math.ceil(chunks / count(length, span)), 1)
        span_tokens = own * b_t
        filled = math.ceil(length / span_tokens)
        last = filled - 1 if filled > 1 else 0
        main.append(running_main)
        summary.append(running_summary)
        for j in range(last + 1):
            cu_pieces[running_main // heads + j] = cu[b] + min(j * span_tokens, length)
        running_main += (last + 1) * heads
        running_summary += (last + 1) * heads if last > 0 else 0
    for slot in range(running_main // heads, slots + 1):
        cu_pieces[slot] = cu[-1]
    return cu_pieces, main + [running_main], summary + [running_summary]


def chain_items_reference(cu_pieces, row_base, slot_rows, heads, b_t):
    """Work rows of a piece table: ``row_base`` numbers this table's rows, ``slot_rows`` (the
    main table's bases) the flat slots."""
    rows = []
    for item in range(row_base[-1]):
        seq = max(b for b in range(len(row_base) - 1) if row_base[b] <= item)
        slot_in_seq, head = divmod(item - row_base[seq], heads)
        last = (row_base[seq + 1] - row_base[seq]) // heads - 1
        slot = slot_rows[seq] // heads + slot_in_seq
        start, end = cu_pieces[slot], cu_pieces[slot + 1]
        nc = math.ceil((end - start) / b_t)
        final = seq if slot_in_seq == last else -1
        dstate = seq if slot_in_seq == 0 else -1
        rows.append([slot, head, 0, nc, 0, nc, start, end, final, dstate])
    return [rows[p] for p in lpt([r[5] for r in rows])]


def chain_buffers(seqs, slots, heads):
    """The driver's piece-table workspace (``drivers.plan.chain_buffers`` layout)."""
    layout = pc().piece_table_layout(seqs, slots, heads)
    table = torch.full((layout.nbytes // 4,), SENTINEL, dtype=torch.int32, device="cuda")

    def words(offset, count):
        return table[offset // 4 : offset // 4 + count]

    items = slots * heads
    return table, {
        "cu_pieces": words(layout.cu_pieces, slots + 1),
        "main_rows": words(layout.main_rows, seqs + 1),
        "summary_rows": words(layout.summary_rows, seqs + 1),
        "main_count": words(layout.main_count, 1),
        "summary_count": words(layout.summary_count, 1),
        "work_items": torch.full((items, FIELDS), SENTINEL, dtype=torch.int32, device="cuda"),
        "work_items_summary": torch.full((layout.item_rows, FIELDS), SENTINEL, dtype=torch.int32, device="cuda"),
        "scheduler": torch.full((6,), SENTINEL, dtype=torch.int32, device="cuda"),
    }


def run_chain(
    lens,
    slots,
    heads,
    b_t,
    rows_b_t=0,
    *,
    summary=True,
    use_int64_offsets=False,
    checked=False,
    span_budget=0,
):
    """The chain prologue's tables of ``lens`` in ``slots`` slots."""
    cu = cu_of(lens)
    table, buf = chain_buffers(len(lens), slots, heads)
    if not summary:
        buf["work_items_summary"] = None
    rows = row_count = None
    if rows_b_t:
        rows = torch.full((sum(lens) // rows_b_t + slots + 2, 4), SENTINEL)
        rows = rows.to(torch.int32).cuda()
        row_count = torch.zeros(1, dtype=torch.int32, device="cuda")
    pc().build_chain_tables(
        cu,
        buf,
        piece_slots=slots,
        heads_out=heads,
        b_t=b_t,
        rows=rows,
        row_count=row_count,
        rows_b_t=rows_b_t,
        use_int64_offsets=use_int64_offsets,
        checked=checked,
        span_budget=span_budget,
    )
    return cu, table, buf, rows, row_count


def assert_tables_match_model(lens, slots, heads, b_t, span_budget=0):
    """Build the chain prologue's tables of ``lens`` in ``slots`` slots, check each against the
    model and that the pieces fit the slots; return ``(cu, buf)``."""
    cu, _, buf, rows, row_count = run_chain(lens, slots, heads, b_t, rows_b_t=b_t, span_budget=span_budget)
    cu_pieces, main, summary = piece_table_reference(cu, slots, heads, b_t, span_budget)
    assert main[-1] // heads <= slots
    assert buf["cu_pieces"].tolist() == cu_pieces
    assert buf["main_rows"].tolist() == main
    assert buf["summary_rows"].tolist() == summary
    main_items = chain_items_reference(cu_pieces, main, main, heads, b_t)
    summary_items = chain_items_reference(cu_pieces, summary, main, heads, b_t)
    assert buf["work_items"][: main[-1]].tolist() == main_items
    assert buf["work_items_summary"][: summary[-1]].tolist() == summary_items
    assert buf["scheduler"].tolist() == [0] * 6
    expect_rows = chunk_rows_reference(torch.tensor(cu_pieces), b_t)
    assert row_count.item() == len(expect_rows)
    assert rows[: len(expect_rows)].tolist() == expect_rows
    return cu, buf


# (lens, slots, heads, b_t, span_budget). A span budget of 0 spreads one shared wave of
# ``slots``; a nonzero one is the length-aware rule over the planner's slots
# (``min_piece_slots``), the per-head SM share of packs of more tiles than half the SMs.
CHAIN_CASES = [
    ([32768], 4, 32, 64, 0),
    ([1, 63, 64, 65], 32, 4, 64, 0),
    ([20000, 0, 3000, 70, 0, 9000], 18, 8, 64, 0),
    ([5000] * 9, 144, 1, 16, 0),
    ([(i * 911) % 3001 for i in range(40)], 120, 2, 16, 0),
    ([(i * 53) % 700 for i in range(1100)], 2200, 1, 64, 0),  # more sequences than threads
    ([30000, 300, 500, 400, 256, 600, 300, 412], None, 16, 16, 152 // 16),
    ([0, 20000, 0, 63, 64, 65, 9000, 1], None, 32, 16, 148 // 32),
    ([(i * 911) % 3001 for i in range(40)] + [60000], None, 8, 64, 132 // 8),
    ([(i * 53) % 700 for i in range(1100)] + [400000], None, 2, 64, 148 // 2),
    # One SM per head: the planner never chains it (it needs two), but the budget bounds the span.
    ([5000, 5000, 5000], None, 100, 64, 1),
]


@pytest.mark.parametrize(("lens", "slots", "heads", "b_t", "span_budget"), CHAIN_CASES)
def test_chain_tables_match_model(lens, slots, heads, b_t, span_budget):
    """Both piece rules (NOTE [Length-aware pieces] for the nonzero span budget)."""
    slots = slots or pc().min_piece_slots(len(lens), span_budget)
    assert_tables_match_model(lens, slots, heads, b_t, span_budget)


def test_length_aware_chain_tables_split_only_long_sequences():
    """Hand-derived: 512 chunks of 64 tokens over 148 // 16 = 9 SMs per head span 57 chunks,
    so the 256- and 128-chunk sequences take 4 and 2 slots and the rest one; a balanced pack
    keeps one slot per sequence (its pieces are its sequences). Both fit 8 + 9 slots."""
    slots = 17
    assert pc().min_piece_slots(8, 148 // 16) == slots
    skewed = [16384, 8192, 4096, 2048, 1024, 512, 256, 256]
    _, buf = assert_tables_match_model(skewed, slots, 16, 64, span_budget=9)
    starts = [0, 4096, 8192, 12288, 16384, 20480, 24576, 28672, 30720, 31744, 32256, 32512]
    assert buf["cu_pieces"].tolist() == starts + [32768] * 6
    assert buf["main_rows"].tolist() == [16 * s for s in (0, 4, 6, 7, 8, 9, 10, 11, 12)]

    balanced = [3001, 5003, 4097, 2999, 4111, 3989, 4507, 5061]
    cu, buf = assert_tables_match_model(balanced, slots, 16, 64, span_budget=9)
    assert buf["cu_pieces"].tolist() == cu.tolist() + [cu[-1].item()] * 9
    assert buf["summary_rows"].tolist() == [0] * 9


def test_device_plan_rule_prices_the_length_aware_table():
    """The device plan's rule (``device_plan_terms``, which the work table mirrors) prices the
    pieces the length-aware chain builds: its longest piece, and at least the slots they fill."""
    from attn_gym.linear._delta_rule.warpdrive.drivers import gdn
    from attn_gym.linear._delta_rule.warpdrive.drivers.plan import PlanRule

    sms = torch.cuda.get_device_properties(0).multi_processor_count
    rule = PlanRule(gdn.CHAIN_COST_FWD[128], sms, gdn.B_T)
    cases = [([32768, 0], 32), ([16384, 16384], 32), ([4096, *[100] * 14], 4), ([3712, 0, *[64] * 6], 8)]
    gen = torch.Generator().manual_seed(0)
    for _ in range(40):
        num_seqs = int(torch.randint(2, 5, (1,), generator=gen))
        cases.append((torch.randint(1, 12000, (num_seqs,), generator=gen).tolist(), sms // (2 * num_seqs)))
    for lens, heads in cases:
        budget = sms // heads
        _, buf = assert_tables_match_model(lens, pc().min_piece_slots(len(lens), budget), heads, gdn.B_T, budget)
        pieces = buf["main_rows"][-1].item() // heads
        starts = buf["cu_pieces"][: pieces + 1].tolist()
        longest, piece, filled = device_plan_terms(rule, lens, heads)
        assert longest == max(math.ceil(n / gdn.B_T) for n in lens), lens
        assert piece == max(math.ceil((b - a) / gdn.B_T) for a, b in itertools.pairwise(starts)), lens
        assert filled >= pieces, lens


@pytest.mark.parametrize(
    ("slots", "span_budget", "change"),
    [
        (16, 9, None),
        (7, 0, None),
        (17, 9, "short_cu_pieces"),
        (17, 9, "short_work_items"),
        (17, 9, "long_cu_pieces"),
        (17, 9, "long_main_rows"),
        (17, 9, "long_summary_rows"),
    ],
    ids=lambda value: value if isinstance(value, str) else None,
)
def test_chain_tables_reject_too_little_capacity(slots, span_budget, change):
    """The standalone launch rejects, before dispatch, fewer slots than its piece rule declares
    (one per sequence, plus the length-aware span budget: 8 + 148 // 16 here) or work-item
    storage short of them, and offset or row-base vectors of other than their logical
    extents."""
    lens = [16384, 8192, 4096, 2048, 1024, 512, 256, 256]
    _, buf = chain_buffers(len(lens), slots, 16)
    if change is not None:
        extent, key = change.split("_", 1)
        if extent == "short":
            buf[key] = buf[key][:-1]
        else:
            # A reused workspace: the kernels read these extents, so a spare tail would add
            # pieces or sequences.
            buf[key] = torch.cat([buf[key], buf[key][-1:]])
    with pytest.raises(ValueError, match="slots|rows"):
        pc().build_chain_tables(
            cu_of(lens),
            buf,
            piece_slots=slots,
            heads_out=16,
            b_t=64,
            span_budget=span_budget,
        )


def test_chain_tables_without_summary_leave_its_table_alone():
    _, _, buf, _, _ = run_chain([20000, 3000], 8, 2, 64, summary=False)
    assert buf["main_rows"][-1].item() > 0
    assert (buf["work_items"][buf["main_rows"][-1].item() :] == SENTINEL).all()


def test_chain_tables_int64_extents_agree():
    """The int64-extent ABI (for oversized tensors) builds the same tables."""
    a = run_chain([20000, 0, 3000], 12, 2, 64, rows_b_t=64)
    b = run_chain([20000, 0, 3000], 12, 2, 64, rows_b_t=64, use_int64_offsets=True)
    assert torch.equal(a[1], b[1]) and torch.equal(a[3], b[3]) and torch.equal(a[4], b[4])
    for key in ("work_items", "work_items_summary", "scheduler"):
        assert torch.equal(a[2][key], b[2][key]), key


@pytest.mark.parametrize(
    ("lens", "slots", "heads", "span_budget"),
    [
        ([0, 0], 4, 1, 0),
        ([1], 3, 1, 0),
        ([(i * 53) % 700 for i in range(1100)], 2200, 1, 0),
        ([(i * 53) % 700 for i in range(1100)] + [400000], None, 2, 148 // 2),
    ],
    ids=["no-tokens", "one-chunk", "many-sequences", "many-sequences-length-aware"],
)
def test_checked_chain_tables_agree(lens, slots, heads, span_budget):
    """The index-checked build of the chain prologue (no tokens, one chunk, more sequences
    than threads, under both piece rules) builds the unchecked tables."""
    slots = slots or pc().min_piece_slots(len(lens), span_budget)
    a = run_chain(lens, slots, heads, 64, rows_b_t=64, span_budget=span_budget)
    b = run_chain(lens, slots, heads, 64, rows_b_t=64, span_budget=span_budget, checked=True)
    assert torch.equal(a[1], b[1]) and torch.equal(a[3], b[3]) and torch.equal(a[4], b[4])
    for key in ("work_items", "work_items_summary", "scheduler"):
        assert torch.equal(a[2][key], b[2][key]), key


def _table_compiles():
    from attn_gym.linear._delta_rule.warpdrive import work_tables as w

    def split(*static, dtype):
        return w.compile_split_table, (w.SplitStatic(*static), dtype, False)

    return {
        "split_scalar": split(64, 4, 0, 4, w.warmup_cap_chunks(0), 148, dtype="Float32"),
        "split_channel": split(16, 2, 128, 16, w.warmup_cap_chunks(128), 148, dtype="BFloat16"),
        "work_table": (w.compile_work_table, (False, 64, 0, True, True, 64, False)),
        "chain_tables": (pc().compile_chain_tables, (64, True, 64, False)),
    }


@pytest.mark.parametrize("build", ["split_scalar", "split_channel", "work_table", "chain_tables"])
def test_checked_table_builds_carry_their_index_checks(tmp_path, build):
    """``checked=True`` reaches every table kernel of a compile: its fresh PTX holds more
    asserts than the production build's (the offset check's)."""
    from attn_gym.warpdrive.ptx_check import capture_ptx, read_ptx

    fn, args = _table_compiles()[build]

    def asserts(checked: bool) -> int:
        with capture_ptx(tmp_path / str(checked)) as out:
            fn.__wrapped__(*args, checked=checked)
        return sum(read_ptx(p).count("__assertfail") for p in out.glob("*.ptx"))

    plain, checked = asserts(False), asserts(True)
    assert checked > plain, (plain, checked)


def test_chain_tables_reuse_one_compile_across_runtime_shapes():
    """Sequences, slots, heads, tokens and the piece rule (the span budget, shared wave or
    length-aware) are runtime values; each table still matches the model."""
    pc().compile_chain_tables.cache_clear()
    skewed = [16384, 8192, 4096, 2048, 1024, 512, 256, 256]
    cases = [
        ([32768], 4, 32, 0),
        (skewed, 17, 16, 9),
        ([1, 2, 3], 48, 1, 0),
        ([700] * 300, 600, 3, 0),
        ([700] * 300 + [90000], 350, 3, 49),
        ([193, 1023, 2501, 4475], 8, 16, 0),  # the shared wave respans
    ]
    for lens, slots, heads, budget in cases:
        cu, _, buf, _, _ = run_chain(lens, slots, heads, 64, rows_b_t=64, span_budget=budget)
        cu_pieces, main, _ = piece_table_reference(cu, slots, heads, 64, budget)
        assert buf["cu_pieces"].tolist() == cu_pieces, (lens[:3], budget)
        assert buf["main_rows"].tolist() == main, (lens[:3], budget)
    info = pc().compile_chain_tables.cache_info()
    assert info.currsize == 1, info
    assert info.hits + info.misses == len(cases), info


# ---- state chain -------------------------------------------------------------------------------


def state_case(lens, pieces, heads, dim_v, dim_k, seed_dtype, routed, seed=0):
    cu = cu_of(lens)
    slots = len(lens) * pieces
    _, buf = chain_buffers(len(lens), slots, heads)
    pc().build_chain_tables(cu, buf, piece_slots=slots, heads_out=heads, b_t=64)
    gen = torch.Generator(device="cuda").manual_seed(seed)
    h = torch.randn(slots, heads, dim_v, dim_k, device="cuda", generator=gen)
    # Transitions near a contraction keep the chained states bounded.
    eye = torch.eye(dim_k, device="cuda")
    m = 0.7 * eye + 0.3 * torch.randn(slots, heads, dim_k, dim_k, device="cuda", generator=gen) / (dim_k**0.5)
    seed_state = indices = None
    if seed_dtype is not None:
        rows = len(lens) + 2 if routed else len(lens)
        seed_state = torch.randn(rows, heads, dim_v, dim_k, device="cuda", generator=gen)
        seed_state = seed_state.to(seed_dtype)
        if routed:
            indices = torch.randperm(rows, device="cuda", generator=gen)[: len(lens)]
            indices = indices.to(torch.int32)
    return buf["main_rows"], h, m, seed_state, indices


def state_chain_reference(main_rows, h, m, seed_state, indices, transpose):
    heads = h.shape[1]
    main_rows = main_rows.tolist()
    x = torch.full_like(h, float("nan"), dtype=torch.float64)
    for seq in range(len(main_rows) - 1):
        base = main_rows[seq] // heads
        count = max((main_rows[seq + 1] - main_rows[seq]) // heads, 1)
        if seed_state is None:
            cur = torch.zeros_like(h[0], dtype=torch.float64)
        else:
            cur = seed_state[seq if indices is None else indices[seq].item()].double()
        order = range(count) if not transpose else reversed(range(count))
        for step in order:
            slot = base + step
            x[slot] = cur
            if count > 1:
                mj = m[slot].double()
                cur = cur @ (mj.transpose(-1, -2) if transpose else mj) + h[slot].double()
    return x


def run_state_chain(main_rows, h, m, seed_state, indices, transpose, rows=None):
    x = torch.full_like(h, float("nan"))
    pc().state_chain(h, m, x, main_rows, seed=seed_state, seed_indices=indices, transpose=transpose, rows=rows)
    return x


# (lens, pieces, heads, dim_v, dim_k)
# Relative RMS against the FP64 reference: 4x the worst measured (5.0e-7, the 3xTF32 tensor-core
# walk; 1.0e-7 on FMA); a single-pass TF32 product would sit near 1e-3.
STATE_CHAIN_RMS_BUDGET = 2e-6
STATE_CASES = [
    ([32768], 4, 2, 128, 128),
    ([20000, 0, 3000, 70, 9000], 3, 3, 64, 128),
    ([4096, 4096], 6, 2, 128, 64),
    ([100, 5000, 64], 5, 1, 64, 64),
]


@pytest.mark.parametrize(("lens", "pieces", "heads", "dim_v", "dim_k"), STATE_CASES)
@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize(
    ("seed_dtype", "routed"),
    [(None, False), (torch.float32, False), (torch.bfloat16, True)],
)
def test_state_chain_matches_fp64(lens, pieces, heads, dim_v, dim_k, transpose, seed_dtype, routed):
    main_rows, h, m, seed_state, indices = state_case(lens, pieces, heads, dim_v, dim_k, seed_dtype, routed)
    ref = state_chain_reference(main_rows, h, m, seed_state, indices, transpose)
    filled = ~torch.isnan(ref[:, 0, 0, 0])
    for rows in {r for r in (dim_v // 16, dim_v // 8) if r >= pc().CHAIN_WARPS}:
        x = run_state_chain(main_rows, h, m, seed_state, indices, transpose, rows)
        torch.testing.assert_close(x[filled].double(), ref[filled], atol=1e-4, rtol=1e-4)
        assert relative_rms_error(x[filled], ref[filled]) < STATE_CHAIN_RMS_BUDGET
        assert torch.isnan(x[~filled]).all()


@pytest.mark.parametrize(("lens", "pieces", "heads", "dim_v", "dim_k"), STATE_CASES)
@pytest.mark.parametrize(
    ("seed_dtype", "routed"),
    [(None, False), (torch.float32, False), (torch.bfloat16, True)],
)
def test_paired_state_chains_match_fp64(lens, pieces, heads, dim_v, dim_k, seed_dtype, routed):
    """One launch running the forward chain of ``h`` and the transposed chain of ``g`` over the
    same ``m`` (the backward's pair) matches both references, on both row-block widths."""
    main_rows, h, m, seed_state, indices = state_case(lens, pieces, heads, dim_v, dim_k, seed_dtype, routed)
    _, g, _, dseed, _ = state_case(lens, pieces, heads, dim_v, dim_k, seed_dtype, routed, seed=1)
    ref = state_chain_reference(main_rows, h, m, seed_state, indices, False)
    ref_t = state_chain_reference(main_rows, g, m, dseed, indices, True)
    filled = ~torch.isnan(ref[:, 0, 0, 0])
    for rows in {r for r in (dim_v // 16, dim_v // 8) if r >= pc().CHAIN_WARPS}:
        x, dx = torch.full_like(h, float("nan")), torch.full_like(g, float("nan"))
        pc().state_chain(
            h,
            m,
            x,
            main_rows,
            seed=seed_state,
            seed_indices=indices,
            rows=rows,
            reverse=(g, dx, dseed),
        )
        for out, expected in ((x, ref), (dx, ref_t)):
            torch.testing.assert_close(out[filled].double(), expected[filled], atol=1e-4, rtol=1e-4)
            assert relative_rms_error(out[filled], expected[filled]) < STATE_CHAIN_RMS_BUDGET
            assert torch.isnan(out[~filled]).all()


@pytest.mark.parametrize("rows", [8, 16], ids=["fma", "mma"])
def test_state_chains_skip_dead_products(rows):
    """A singleton followed by three slots: only the middle transition contributes in either direction."""
    main_rows = cu_of([1, 3])
    h = torch.ones(4, 1, 128, 128, device="cuda")
    g = h.clone()
    h[..., 0] = g[..., 0] = -0.0  # the seedless first bias still adds +0
    h[[0, 3]], g[[0, 1]] = torch.nan, torch.nan  # no bias leaving the last visited slot
    m = torch.full_like(h, torch.nan)
    m[2] = torch.eye(128, device="cuda")
    x, dx = torch.full_like(h, torch.nan), torch.full_like(g, torch.nan)
    pc().state_chain(h, m, x, main_rows, rows=rows, reverse=(g, dx, None), checked=True)
    for state, expected in ((x, [0, 0, 1, 2]), (dx, [0, 2, 1, 0])):
        assert (state[..., 1:] == state.new_tensor(expected)[:, None, None, None]).all()
        assert (state[..., 0].view(torch.int32) == 0).all()


@pytest.mark.parametrize("paired", [False, True], ids=["forward", "paired"])
def test_state_chain_reads_a_padded_bf16_seed(paired):
    """BF16 seeds padded to row stride 132, which the compile signature allows (strides divisible
    by four elements) but which starts odd rows 8 bytes off a 16-byte boundary, give bitwise the
    result of compact seeds on the tensor-core walk at K = 128 (8-column row segments)."""
    lens, pieces, heads, dim_v, dim_k = [4096, 4096], 6, 2, 128, 128
    main_rows, h, m, seed_state, indices = state_case(lens, pieces, heads, dim_v, dim_k, torch.bfloat16, True)
    _, g, _, dseed, _ = state_case(lens, pieces, heads, dim_v, dim_k, torch.bfloat16, True, seed=1)

    def padded(state):
        rows = torch.full((*state.shape[:-1], dim_k + 4), float("nan"), dtype=state.dtype)
        view = rows.to(state.device)[..., :dim_k]
        assert view.stride(-2) == dim_k + 4 and view.data_ptr() % 16 == 0
        return view.copy_(state)

    def run(seed, reverse_seed):
        x, dx = torch.full_like(h, float("nan")), torch.full_like(g, float("nan"))
        pc().state_chain(
            h,
            m,
            x,
            main_rows,
            seed=seed,
            seed_indices=indices,
            rows=16,
            reverse=(g, dx, reverse_seed) if paired else None,
        )
        return x, dx

    for got, want in zip(run(padded(seed_state), padded(dseed)), run(seed_state, dseed)):
        torch.testing.assert_close(got, want, atol=0, rtol=0, equal_nan=True)


def final_reference(main_rows, h, m, seed_state, transpose):
    """The state leaving each sequence's walk: its seed chained through every one of its slots,
    a one-slot sequence included."""
    heads = h.shape[1]
    main_rows = main_rows.tolist()
    finals = []
    for seq in range(len(main_rows) - 1):
        base = main_rows[seq] // heads
        count = max((main_rows[seq + 1] - main_rows[seq]) // heads, 1)
        cur = seed_state[seq].double()
        for step in reversed(range(count)) if transpose else range(count):
            mj = m[base + step].double()
            cur = cur @ (mj.transpose(-1, -2) if transpose else mj) + h[base + step].double()
        finals.append(cur)
    return torch.stack(finals)


@pytest.mark.parametrize(
    ("lens", "pieces", "heads", "dim_v", "dim_k"),
    # One sequence and head: the default blocks of a 64 + 128-row map chain must give every FMA
    # walk warp whole rows and start a block at the bias boundary.
    [*STATE_CASES, ([300, 64, 0, 5000], 6, 2, 128, 128), ([5000], 4, 1, 64, 128)],
)
@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize("maps", [False, True], ids=["states", "maps"])
def test_state_chain_final_matches_fp64(lens, pieces, heads, dim_v, dim_k, transpose, maps):
    """``final`` receives each sequence's seed composed through all its slots, one-slot
    sequences included, while every slot's incoming state still lands in ``X``. A map chain
    (``H`` with only the bias rows of a ``[bias; transition]`` state) seeds ``[0; I]`` itself
    and adds no bias to the transition rows; chained alone from the bias boundary, the
    transition rows of ``final`` and ``X`` keep the full map's bits."""
    main_rows, h, m, seed_state, _ = state_case(lens, pieces, heads, dim_v, dim_k, torch.float32, False)
    if maps:
        rows = dim_v + dim_k
        identity = torch.zeros(len(lens), heads, rows, dim_k, device="cuda")
        identity[:, :, dim_v:] = torch.eye(dim_k, device="cuda")
        state_h = torch.cat((h, h.new_zeros(*h.shape[:2], dim_k, dim_k)), dim=2)
        ref = state_chain_reference(main_rows, state_h, m, identity, None, transpose)
        ref_final = final_reference(main_rows, state_h, m, identity, transpose)
        seed_state = None
    else:
        rows, state_h = dim_v, h
        ref = state_chain_reference(main_rows, h, m, seed_state, None, transpose)
        ref_final = final_reference(main_rows, h, m, seed_state, transpose)
    filled = ~torch.isnan(ref[:, 0, 0, 0])
    # 8-row blocks walk on FMA, 16 and 32 on tensor cores; None takes the default block.
    for walk_rows in (None, *(r for r in (8, 16, 32) if dim_v % r == 0 and dim_k % r == 0)):
        x = torch.full_like(ref, float("nan"), dtype=torch.float32)
        final = torch.full_like(ref_final, float("nan"), dtype=torch.float32)
        pc().state_chain(h, m, x, main_rows, seed=seed_state, transpose=transpose, rows=walk_rows, final=final)
        torch.testing.assert_close(x[filled].double(), ref[filled], atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(final.double(), ref_final, atol=1e-4, rtol=1e-4)
        # Without X the chain stores only the final state, bit for bit the same.
        final_only = torch.full_like(final, float("nan"))
        pc().state_chain(
            h, m, None, main_rows, seed=seed_state, transpose=transpose, rows=walk_rows,
            final=final_only,
        )  # fmt: skip
        assert torch.equal(final_only.view(torch.int32), final.view(torch.int32))
        if maps:
            transition = torch.full_like(final, float("nan"))
            pc().state_chain(
                h, m, None, main_rows, transpose=transpose, rows=walk_rows, final=transition,
                first_row=dim_v,
            )  # fmt: skip
            got, want = transition[:, :, dim_v:], final[:, :, dim_v:]
            assert torch.equal(got.view(torch.int32), want.view(torch.int32))
            x_transition = torch.full_like(x, float("nan"))
            pc().state_chain(
                h, m, x_transition, main_rows, transpose=transpose, rows=walk_rows,
                final=transition, first_row=dim_v,
            )  # fmt: skip
            got, want = x_transition[filled][:, :, dim_v:], x[filled][:, :, dim_v:]
            assert torch.equal(got.view(torch.int32), want.view(torch.int32))


def test_state_chain_rejects_a_final_buffer_short_of_the_sequences():
    """The grid runs one CTA row per sequence of ``main_rows`` and stores ``final[seq]``, so a
    ``final`` with fewer rows would take stores past its end."""
    main_rows, h, m, _, _ = state_case([4096, 4096], 4, 2, 128, 128, None, False)
    final = torch.empty(1, 2, 128, 128, device="cuda")
    with pytest.raises(ValueError, match="final must hold 2"):
        pc().state_chain(h, m, None, main_rows, final=final)


def test_state_chain_rejects_a_final_buffer_of_other_states():
    """``final`` must hold the states ``X`` holds: fewer heads would take stores past its end."""
    main_rows, h, m, _, _ = state_case([4096, 4096], 4, 2, 128, 128, None, False)
    x = torch.empty(8, 2, 128, 128, device="cuda")
    for shape in ((2, 1, 128, 128), (2, 2, 64, 128)):
        with pytest.raises(ValueError, match="final must hold 2"):
            pc().state_chain(h, m, x, main_rows, final=torch.empty(shape, device="cuda"))


def test_state_chain_reuses_one_compile_across_runtime_shapes():
    pc().compile_state_chain.cache_clear()
    cases = [([32768], 4, 2), ([1, 2, 3, 4], 3, 5), ([900] * 20, 2, 1)]
    for lens, pieces, heads in cases:
        args = state_case(lens, pieces, heads, 128, 128, torch.float32, False)
        run_state_chain(*args, transpose=False, rows=8)
    info = pc().compile_state_chain.cache_info()
    assert info.currsize == 1, info
    assert info.hits + info.misses == len(cases), info


@pytest.mark.parametrize(
    ("first_row", "paired", "match"),
    [(64, False, "first_row must name"), (64, True, "every state row")],
    ids=["past-the-state", "paired"],
)
def test_state_chain_rejects_row_starts_it_cannot_honor(first_row, paired, match):
    """A start past the state would launch one block that copies its seed past the output, and a
    paired launch from a nonzero row would hand every block to the forward chain."""
    from attn_gym.linear._delta_rule.warpdrive.piece_chain import StateChain

    with pytest.raises(ValueError, match=match):
        StateChain(64 if not paired else 128, 64, 8 if not paired else 16, False, paired,
                   first_row=first_row)  # fmt: skip
