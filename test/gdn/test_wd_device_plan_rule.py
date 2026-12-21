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
from attn_gym.testing.gdn import device_plan_picks_chain

TOP = 40_000  # tokens: past every dead-zone threshold, across several span steps


def packs(num_seqs: int, rng: random.Random):
    """Packs of at most ``TOP`` tokens: one long sequence alone or beside short ones, on and off
    chunk boundaries, and random splits."""
    for long in range(64, TOP + 1, 64):
        for tail in (0, 1):
            for short in (0, 64, 200) if num_seqs > 1 else (0,):
                yield [long + tail, *[short] * (num_seqs - 1)]
    for _ in range(500):
        total = rng.randrange(TOP + 1)
        bounds = [0, *sorted(rng.randrange(total + 1) for _ in range(num_seqs - 1)), total]
        yield [end - start for start, end in itertools.pairwise(bounds)]


@pytest.mark.parametrize("num_sm", [148, 152])
@pytest.mark.parametrize("dim", [64, 128])
def test_gate_leaves_every_chained_pack_to_the_device(dim, num_sm):
    """From the smallest chained total on, every capacity must leave the call to the device; the
    device never chains one sequence, so the gate settles every single-sequence call."""
    rule = PlanRule(gdn.CHAIN_COST_FWD[dim], num_sm, gdn.B_T)
    rng = random.Random(0)
    for num_seqs in range(1, 5):
        for heads in range(1, num_sm):
            if not dead_zone(num_seqs, heads, num_sm):
                continue
            chained = [sum(p) for p in packs(num_seqs, rng) if device_plan_picks_chain(rule, p, heads)]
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
    rule = PlanRule(gdn.CHAIN_COST_FWD[128], 152, 64)
    assert not chain_can_win(8192, 2, 32, rule)
    can_chain = False
    for chunks in range(161):
        for first in range(chunks + 1):
            can_chain |= device_plan_picks_chain(rule, [first * 64, (chunks - first) * 64], 32)
        if can_chain:
            assert chain_can_win(chunks * 64, 2, 32, rule)
    assert can_chain


def test_kda_dispatch_margin():
    """The B300 calibration's marginal 8K chain loses after dispatch: its saving equals the
    margin, and one more chunk chains. 32K still wins."""
    rule = PlanRule(kda.CHAIN_COST_FWD[128], 148, kda.B_T)
    assert not device_plan_picks_chain(rule, [8192] + [0] * 7, 8)
    assert device_plan_picks_chain(rule, [8192 + kda.B_T] + [0] * 7, 8)
    assert device_plan_picks_chain(rule, [32768] + [0] * 7, 8)
    assert chain_can_win(32768, 8, 8, rule)


def test_padded_pack_past_a_span_step_is_left_to_the_device():
    """The 132 active chunks cut into four pieces of 33 and win by 16 tokens after the
    branch cost, though the capacity's 133 chunks would give spans of 34."""
    rule = PlanRule(gdn.CHAIN_COST_FWD[128], 152, 64)
    assert device_plan_picks_chain(rule, [8448, 0], 32)
    assert not device_plan_picks_chain(rule, [8512, 0], 32)
    assert chain_can_win(8512, 2, 32, rule)


def test_rule_without_a_margin_keeps_ties_uncut_and_chains_padded_packs():
    rule = PlanRule(ChainCost(piece=1.25, overhead_tokens=1664), 152, 64)
    assert rule.chain_wins(82, 20, 5, 32)
    assert not rule.chain_wins(81, 20, 5, 32)
    assert device_plan_picks_chain(rule, [5376, 0], 32)
    assert chain_can_win(5440, 2, 32, rule)


def test_rule_requires_more_than_the_branch_cost():
    """On a full grid, 96 chunks tie pieces of 20 after charging for the branch:
    96 * 64 = 20 * 64 * (1.25 + 1.5) + 1664 + 15 * 64."""
    rule = PlanRule(gdn.CHAIN_COST_FWD[128], 152, 64)
    assert not rule.chain_wins(96, 20, 5, 32)
    assert rule.chain_wins(97, 20, 5, 32)
