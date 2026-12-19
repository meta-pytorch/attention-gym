"""warpdrive GDN/KDA plan choice: the exact piece chain runs when idle SMs make it pay.

One persistent work item per (sequence, head) leaves most SMs idle on few tiles; the planner
must cut such sequences into chain pieces even when the pieces are short, and keep the
unchained plans where the chain's summaries and state chain cost more than they save. The
expectations follow NOTE [Chain plan cost] on a 152-SM GB300.
"""

from __future__ import annotations

import itertools

import pytest

pytest.importorskip("cutlass.cute", reason="the warpdrive backend requires CuTeDSL")

from attn_gym.linear._delta_rule.warpdrive import piece_chain
from attn_gym.linear._delta_rule.warpdrive.drivers import gdn, kda, plan

NUM_SM = 152
SM_COUNTS = (132, 148, 152, 160, 212)
DRIVERS = {"gdn": gdn, "kda": kda}


@pytest.fixture(autouse=True)
def gb300(monkeypatch):
    monkeypatch.setattr(plan, "_num_sm", lambda device: NUM_SM)


def chain(built, num_seqs: int) -> int | str:
    """An exact chain's pieces per sequence, or ``"length-aware"`` (NOTE [Length-aware chain
    plan]): KDA's packs of more tiles than half the SMs with a long mean length."""
    if not built.chain:
        return 0
    return "length-aware" if built.chain.span_budget else built.chain.slots // num_seqs


@pytest.mark.parametrize("family", DRIVERS)
@pytest.mark.parametrize(
    ("lengths", "heads", "pieces"),
    [
        pytest.param((2048,), 8, {"gdn": 8, "kda": 16}, id="1x2048-h8"),
        pytest.param((1024,), 4, {"gdn": 4, "kda": 16}, id="1x1024-h4"),
        pytest.param((4096,) * 2, 16, {"gdn": 4, "kda": 4}, id="2x4096-h16"),
        # Two pieces of 1024 tokens on a full grid cost more than they save.
        pytest.param((2048,) * 4, 16, {"gdn": 0, "kda": 0}, id="4x2048-h16"),
        pytest.param((8192,) * 4, 16, {"gdn": 2, "kda": 0}, id="4x8192-h16"),
        pytest.param((8192,) * 4, 19, {"gdn": 0, "kda": 0}, id="4x8192-h19"),
        pytest.param((16384,) * 4, 19, {"gdn": 2, "kda": 0}, id="4x16384-h19"),
        # The exact chain needs at least two pieces; 128 tiles leave no room for them.
        pytest.param((8192,) * 2, 64, {"gdn": 0, "kda": "length-aware"}, id="2x8192-h64"),
    ],
)
def test_backward_chains_low_occupancy_shapes(family, lengths, heads, pieces):
    built = DRIVERS[family].BackwardPlan.build(sum(lengths), len(lengths), heads, 128, "cuda")
    assert chain(built, len(lengths)) == pieces[family]


@pytest.mark.parametrize("family", DRIVERS)
@pytest.mark.parametrize(
    ("lengths", "heads", "pieces", "tiles_per_head"),
    [
        # Short pieces: the d_v split is as fast and has no chain overhead.
        pytest.param((2048,), 8, {"gdn": 0, "kda": 0}, 2, id="1x2048-h8"),
        pytest.param((8192,), 2, {"gdn": 16, "kda": 16}, 1, id="1x8192-h2"),
        pytest.param((131072,), 2, {"gdn": 16, "kda": 16}, 1, id="1x131072-h2"),
        pytest.param((4096,) * 8, 32, {"gdn": 0, "kda": "length-aware"}, 1, id="8x4096-h32"),
    ],
)
def test_forward_chains_long_pieces_on_few_tiles(family, lengths, heads, pieces, tiles_per_head):
    built = DRIVERS[family].ForwardPlan.build(sum(lengths), len(lengths), heads, 128, "cuda")
    assert (chain(built, len(lengths)), built.tiles_per_head) == (pieces[family], tiles_per_head)


@pytest.mark.parametrize("num_sm", SM_COUNTS)
def test_kda_chain_walk_fills_one_wave(monkeypatch, num_sm):
    monkeypatch.setattr(plan, "_num_sm", lambda device: num_sm)
    # The eight-row FMA walk needs 16 CTAs per head. One more head takes the MMA walk.
    for heads, rows in ((num_sm // 16, 8), (num_sm // 16 + 1, 16)):
        built = kda.ForwardPlan.build(32768, 1, heads, 128, "cuda")
        assert built.chain is not None
        assert piece_chain.chain_rows_per_cta(128, 128, 1, heads, built.num_sm) == rows


@pytest.mark.parametrize(
    ("lengths", "heads", "forward", "backward"),
    [
        # Short pieces chain at D=64 (no d_v split, a quarter of the D=128 summary state).
        pytest.param((4096,), 2, 16, 16, id="1x4096-h2"),
        pytest.param((2048,), 16, 8, 8, id="1x2048-h16"),
        pytest.param((1024,), 16, 0, 4, id="1x1024-h16"),
        # Three forward pieces on a nearly full grid lose to the uncut table; the backward wins.
        pytest.param((2048,), 48, 0, 3, id="1x2048-h48"),
        # Two backward pieces pay off only on long pieces.
        pytest.param((512,) * 4, 16, 0, 0, id="4x512-h16"),
        pytest.param((16384,), 64, 0, 2, id="1x16384-h64"),
    ],
)
def test_gdn_d64_plans(lengths, heads, forward, backward):
    tokens, num_seqs = sum(lengths), len(lengths)
    built = gdn.ForwardPlan.build(tokens, num_seqs, heads, 64, "cuda")
    assert (chain(built, num_seqs), built.tiles_per_head) == (forward, 1)
    assert chain(gdn.BackwardPlan.build(tokens, num_seqs, heads, 64, "cuda"), num_seqs) == backward


@pytest.mark.parametrize(
    ("num_sm", "heads", "turns"),
    [
        # 1x16384 at H32 has four pieces up to 159 SMs, five on 160 and six on 212.
        (132, 32, 3),
        (148, 32, 2),
        (152, 32, 2),
        (160, 32, 0),
        (212, 32, 0),
        (152, 8, 0),  # sixteen pieces leave 32 idle SMs for 120 suffixes
        (152, 22, 3),
        (152, 24, 0),
        (152, 33, 2),
        (152, 34, 3),
        (132, 28, 2),
    ],
)
def test_paged_kda_summary_turns(num_sm, heads, turns, monkeypatch):
    monkeypatch.setattr(plan, "_num_sm", lambda device: num_sm)
    table = kda.ForwardPlan.build(16384, 1, heads, 128, "cuda").chain
    assert table is not None
    assert kda.summary_turns(1, table.slots, heads, num_sm) == turns


@pytest.mark.parametrize("num_sm", SM_COUNTS)
def test_paged_kda_summary_split_fits_one_wave(num_sm, monkeypatch):
    """Every split the planner picks fits the chain launch and ends its suffixes within the
    turns it budgets; packs never split."""
    monkeypatch.setattr(plan, "_num_sm", lambda device: num_sm)
    for heads, tokens in itertools.product(range(1, 65), (4096, 16384, 65536)):
        table = kda.ForwardPlan.build(tokens, 1, heads, 128, "cuda").chain
        assert kda.summary_turns(2, 2 * num_sm // heads, heads, num_sm) == 0
        if table is None:
            continue
        turns = kda.summary_turns(1, table.slots, heads, num_sm)
        live = (table.slots - 1) * heads
        assert table.slots * heads <= num_sm
        assert turns == 0 or (turns - 1) * (num_sm - live) < live <= turns * (num_sm - live)
        assert turns <= kda.MAX_SUMMARY_TURNS


# ---- NOTE [Length-aware chain plan] -----------------------------------------------------------


@pytest.mark.parametrize(
    ("tokens", "num_seqs", "heads", "min_mean_tokens", "expected"),
    [
        pytest.param(8 * 3072, 8, 16, 3072, True, id="mean-at-threshold"),
        pytest.param(8 * 3072 - 1, 8, 16, 3072, False, id="mean-below-threshold"),
        pytest.param(8 * 3072, 8, 16, None, False, id="disabled"),
        # Two slots per tile are the exact chain's geometry, whatever its cost model decides.
        pytest.param(4 * 8192, 4, 16, 0, False, id="two-slots-per-tile"),
        pytest.param(5 * 8192, 5, 16, 0, True, id="one-slot-per-tile"),
        # One SM per head leaves no second slot to split into.
        pytest.param(8192, 1, 96, 0, False, id="budget-one"),
        pytest.param(2 * 8192, 2, 76, 0, True, id="budget-two"),
    ],
)
def test_length_aware_chain_gating(tokens, num_seqs, heads, min_mean_tokens, expected):
    assert plan.length_aware_chain(tokens, num_seqs, heads, NUM_SM, min_mean_tokens) == expected


@pytest.mark.parametrize("family", DRIVERS)
def test_length_aware_chain_keeps_every_other_plan(family, monkeypatch):
    """Turning the mode on (at any mean length) changes only shapes that neither exact chain
    takes and the gating admits; there both directions take it, with one slot per sequence plus
    each head's share of the SMs as the span budget."""
    driver = DRIVERS[family]

    def plans(shape, length_aware_tokens):
        monkeypatch.setattr(driver, "LENGTH_AWARE_MIN_MEAN_TOKENS", length_aware_tokens)
        return driver.ForwardPlan.build(*shape, 128, "cuda"), driver.BackwardPlan.build(*shape, 128, "cuda")

    grid = itertools.product((1, 2, 3, 4, 5, 8, 16, 64), (2, 4, 8, 16, 32, 64, 76, 96))
    for (num_seqs, heads), mean in itertools.product(grid, (256, 2048, 3072, 16384)):
        shape = (num_seqs * mean, num_seqs, heads)
        takes = plan.length_aware_chain(*shape, NUM_SM, 0)
        old, new = plans(shape, None), plans(shape, 0)
        for before, after in zip(old, new, strict=True):
            assert not (before.chain and takes), shape
            if not takes:
                assert after == before, shape
                continue
            budget = NUM_SM // heads
            assert after.chain == plan.PieceTable(num_seqs + budget, budget), shape


@pytest.mark.parametrize("num_sm", [120, *SM_COUNTS])
@pytest.mark.parametrize("length_aware", [False, True], ids=["default", "forced_on"])
@pytest.mark.parametrize("family", DRIVERS)
def test_symbolic_saved_state_rows_hold_every_eager_tape(family, length_aware, num_sm, monkeypatch):
    """Under ``torch.compile`` the saved-state rows come from the token and sequence counts
    (symbolic there, so no guard on either): enough for the piece states any pack's plans save.
    Where no shared-wave backward fits, the bound is exact: the length-aware chain's ``X`` and
    ``M`` once the mean length takes that chain, two sentinel rows below it (1024 x 4 tokens at
    16 heads held 2,066 states, 2 GiB, before), and none with a per-head budget under two SMs
    or the mode off. GDN keeps none at two slots, where only KDA hands entries."""
    driver = DRIVERS[family]
    monkeypatch.setattr(plan, "_num_sm", lambda device: num_sm)
    if length_aware:
        monkeypatch.setattr(driver, "LENGTH_AWARE_MIN_MEAN_TOKENS", 0)
    mean = driver.LENGTH_AWARE_MIN_MEAN_TOKENS
    edges = (mean - 16, mean) if mean else ()
    lengths = (4, 64, 96, 512, 1040, 2048, *edges, 8192, 32768, 262144)
    shapes = itertools.product((1, 2, 3, 4, 8, 16, 1024), (1, 2, 4, 8, 16, 32, 64, 128))
    for (num_seqs, heads), length in itertools.product(shapes, lengths):
        tokens, case = num_seqs * length, (num_seqs, heads, length)
        bound = driver.saved_state_rows_bound(tokens, num_seqs, heads, "cuda")
        assert driver.saved_state_rows(tokens, num_seqs, heads, 128, "cuda") <= bound, case
        slots = num_sm // (num_seqs * heads)
        if family == "gdn" and slots < piece_chain.CHAIN_MIN_PIECES:
            # No GDN forward chains below three slots and GDN hands no uncut entries, so a
            # two-slot pack keeps no tape (an unread one cost 8 MiB at 4 x 16 heads).
            assert slots < piece_chain.CHAIN_MIN_PIECES_REVERSE or bound == 0, case
        if slots >= piece_chain.CHAIN_MIN_PIECES_REVERSE:
            continue
        if mean is None or num_sm // heads < 2:
            expected = 0
        elif length >= mean:
            expected = 2 * piece_chain.min_piece_slots(num_seqs, num_sm // heads)
        else:
            expected = 2
        assert bound == expected, case
