"""The device plan rule on the host (NOTE [Device plan rule] in ``drivers.plan``): the gate that
settles a dead-zone call uncut from its shape never settles one whose pack the device rule would
chain, ``cu_seqlens`` that end before the call's tokens included (CUDA-graph capacity padding).
CPU only; ``test_wd_work_tables.py`` checks the device's decision against the same rule."""

from __future__ import annotations

import itertools
import random

import pytest

pytest.importorskip("cutlass.cute", reason="the warpdrive drivers require CuTeDSL")

from attn_gym.linear._delta_rule.warpdrive.drivers import gdn, kda
from attn_gym.linear._delta_rule.warpdrive.drivers.plan import ChainCost, PlanRule, chain_can_win, dead_zone

# (forward chain cost, chunk size) per family.
COSTS = {
    "gdn64": (gdn.CHAIN_COST_FWD[64], gdn.B_T),
    "gdn128": (gdn.CHAIN_COST_FWD[128], gdn.B_T),
    "kda128": (kda.CHAIN_COST_FWD[128], kda.B_T),
}
TOP = 40_000  # tokens: past every dead-zone threshold, across several span steps


def packs(num_seqs: int, rng: random.Random):
    """Packs of at most ``TOP`` tokens: one long sequence alone or beside short ones, on and off
    chunk boundaries, and random splits."""
    for long in range(64, TOP + 1, 64):
        for tail in (0, 1):
            for short in (0, 64, 200):
                yield [long + tail, *[short] * (num_seqs - 1)]
    for _ in range(500):
        total = rng.randrange(TOP + 1)
        bounds = [0, *sorted(rng.randrange(total + 1) for _ in range(num_seqs - 1)), total]
        yield [end - start for start, end in itertools.pairwise(bounds)]


@pytest.mark.parametrize("num_sm", [148, 152])
@pytest.mark.parametrize("family", COSTS)
def test_gate_leaves_every_chained_pack_to_the_device(family, num_sm):
    """From the smallest chained total on, every capacity must leave the call to the device; the
    device never chains one sequence, so the gate settles every single-sequence call."""
    cost, b_t = COSTS[family]
    rule = PlanRule.of(cost, num_sm, b_t)
    rng = random.Random(0)
    for num_seqs in range(1, 5):
        for heads in range(1, num_sm):
            if not dead_zone(num_seqs, heads, num_sm):
                continue
            chained = [sum(p) for p in packs(num_seqs, rng) if rule.picks_chain(p, heads)]
            if num_seqs == 1:
                assert not chained
                assert not any(chain_can_win(t, 1, heads, rule) for t in range(64, 1 << 20, 4099))
                continue
            first = min(chained)
            for tokens in range(first, TOP, 64):
                for capacity in (tokens, tokens + 1):
                    assert chain_can_win(capacity, num_seqs, heads, rule), (num_seqs, heads, first, capacity)


def test_gate_across_branch_cost_boundary():
    """Exhaust every two-sequence split in chunks, including all shorter padded packs.
    At H32 even 8192+0 saves only 896 modeled tokens, less than a chain pick costs."""
    rule = PlanRule.of(gdn.CHAIN_COST_FWD[128], 152, 64)
    assert not chain_can_win(8192, 2, 32, rule)
    can_chain = False
    for chunks in range(161):
        for first in range(chunks + 1):
            can_chain |= rule.picks_chain([first * 64, (chunks - first) * 64], 32)
        if can_chain:
            assert chain_can_win(chunks * 64, 2, 32, rule)
    assert can_chain


def test_padded_pack_past_a_span_step_is_left_to_the_device():
    """The 132 active chunks cut into four pieces of 33 and win by 16 tokens after the
    branch cost, though the capacity's 133 chunks would give spans of 34."""
    rule = PlanRule.of(gdn.CHAIN_COST_FWD[128], 152, 64)
    assert rule.picks_chain([8448, 0], 32)
    assert not rule.picks_chain([8512, 0], 32)
    assert chain_can_win(8512, 2, 32, rule)


def test_unpriced_rule_still_chains_on_ties_and_padded_packs():
    rule = PlanRule.of(ChainCost(piece=1.25, overhead_tokens=1664), 152, 64)
    assert rule.chain_wins(81, 20, 5, 32)
    assert not rule.chain_wins(80, 20, 5, 32)
    assert rule.picks_chain([5376, 0], 32)
    assert chain_can_win(5440, 2, 32, rule)


def test_rule_requires_more_than_the_branch_cost():
    """On a full grid, 96 chunks tie pieces of 20 after charging for the branch:
    96 * 64 = 20 * 64 * (1.25 + 1.5) + 1664 + 15 * 64."""
    rule = PlanRule.of(gdn.CHAIN_COST_FWD[128], 152, 64)
    assert not rule.chain_wins(96, 20, 5, 32)
    assert rule.chain_wins(97, 20, 5, 32)


@pytest.mark.parametrize("piece", [0.875, 1.1])
def test_rule_rejects_piece_costs_it_cannot_hold_exactly(piece):
    with pytest.raises(ValueError, match="piece cost"):
        PlanRule.of(ChainCost(piece=piece, overhead_tokens=0), 152, 64)
