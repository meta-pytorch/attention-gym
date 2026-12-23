"""Check block exchange plans on the host."""

import random

import pytest

from attn_gym.distributed.selective_gather import BlockExchangePlan, build_sliding_window_plan
from attn_gym.distributed.selective_gather import BlockLocation as L
from attn_gym.testing.selective_gather import local_ranges


def _plan(assembled_blocks, *, rank, blocks_per_rank):
    return BlockExchangePlan.from_assembled_blocks(
        assembled_blocks, rank=rank, blocks_per_rank=blocks_per_rank, block_tokens=1
    )


def _check_routes(plans, layouts):
    """Each remote read must have exactly one matching gradient return, and vice versa."""
    capacity = max(map(len, layouts))
    sends = max(len(p._forward) for p in plans)
    for rank, (plan, layout) in enumerate(zip(plans, layouts, strict=True)):
        assert plan.num_assembled_blocks == capacity
        assert plan._max_send_blocks == sends
        assert plan._max_recv_blocks == capacity - plan.blocks_per_rank
        local = [layout[i] for i in plan.local_destination_blocks]
        assert local == [L(rank, b) for b in range(plan.blocks_per_rank)]
        remote = [layout[i] for i in plan.remote_destination_blocks]
        assert remote == sorted(loc for loc in layout if loc.owner_rank != rank)

        # Check both directions against logical block IDs, not planner offsets.
        sent = [(push.peer, push.source) for push in plan._forward]
        assert sent == sorted(
            (peer, b)
            for peer, row in enumerate(layouts)
            if peer != rank
            for owner, b in row
            if owner == rank
        )
        for slot, (peer, block, dest) in enumerate(plan._forward):
            assert 0 <= dest < len(plans[peer]._backward)
            owner, pos, back = plans[peer]._backward[dest]
            assert (owner, back) == (rank, slot)
            assert layouts[peer][pos] == L(rank, block)


@pytest.mark.parametrize("seed", range(5))
def test_plans_agree_across_ranks(seed: int) -> None:
    rng = random.Random(seed)
    world_size, blocks_per_rank = 4, 5
    # Each rank reads a random set of remote blocks, in a shuffled assembled order.
    assembled_blocks = []
    for rank in range(world_size):
        locations = [
            L(owner, block)
            for owner in range(world_size)
            for block in range(blocks_per_rank)
            if owner == rank or rng.random() < 0.4
        ]
        rng.shuffle(locations)
        assembled_blocks.append(locations)
    plans = [
        _plan(assembled_blocks, rank=rank, blocks_per_rank=blocks_per_rank)
        for rank in range(world_size)
    ]
    _check_routes(plans, assembled_blocks)


@pytest.mark.parametrize(
    ("rank_0_blocks", "message"),
    (
        ([L(0, 0), L(0, 1), L(1, 0), L(1, 0)], "twice"),
        ([L(0, 0), L(0, 1), L(2, 0)], "invalid block"),
        ([L(0, 0), L(0, 1), L(1, 2)], "invalid block"),
        ([L(0, 0), L(1, 0)], "all of its own blocks"),
    ),
)
def test_rejects_invalid_assembled_blocks(rank_0_blocks, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _plan([rank_0_blocks, [L(1, 0), L(1, 1)]], rank=0, blocks_per_rank=2)


@pytest.mark.parametrize(
    ("world_size", "rank", "blocks_per_rank", "message"),
    ((1, 0, 2, "multi-rank"), (2, 2, 2, "multi-rank"), (2, 0, 0, "positive")),
)
def test_rejects_invalid_group(
    world_size: int, rank: int, blocks_per_rank: int, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _plan([[]] * world_size, rank=rank, blocks_per_rank=blocks_per_rank)


# (global_tokens, world_size, block_tokens, sliding_window_size, zigzag)
SLIDING_WINDOW_CASES = (
    (16, 2, 2, 3, False),  # contiguous shards
    (32, 4, 2, 3, True),  # zigzag; ranks receive different counts
    (16, 2, 2, 1, False),  # window 1: no remote blocks
    (32, 4, 2, 1, True),
    (32, 2, 4, 3, False),  # window smaller than a block
    (32, 2, 4, 5, False),  # the first visible key starts a block
    (32, 4, 2, 12, False),  # the window crosses two owners
    (32, 4, 2, 9, True),  # head and tail halos overlap the rank's own blocks
    (16, 2, 2, 40, False),  # window longer than the sequence
    (32, 4, 2, 100, True),
)


@pytest.mark.parametrize("case", SLIDING_WINDOW_CASES)
def test_sliding_window_plan(case) -> None:
    global_tokens, world_size, block_tokens, window, zigzag = case
    fragments_global = local_ranges(global_tokens, world_size, head_tail=zigzag)
    results = [
        build_sliding_window_plan(
            fragments_global, rank=rank, block_tokens=block_tokens, sliding_window_size=window
        )
        for rank in range(world_size)
    ]
    # Enumerate visible keys token by token, independently of block rounding.
    locations = {}
    layouts = []
    for owner, fragments in enumerate(fragments_global):
        tokens = [t for start, end in fragments for t in range(start, end)]
        for block, token in enumerate(tokens[::block_tokens]):
            locations[token // block_tokens] = L(owner, block)
        visible = {
            key // block_tokens
            for query in tokens
            for key in range(max(0, query - window + 1), query + 1)
        }
        layouts.append(tuple(sorted(visible)))
    assert all(layout == tuple(layouts) for _, layout in results)
    _check_routes([plan for plan, _ in results], [[locations[b] for b in row] for row in layouts])


def test_sliding_window_preserves_local_span_order() -> None:
    # Rank 0 stores global block 3 before block 0. Its query at token 6 also needs block 2.
    plan, layout = build_sliding_window_plan(
        fragments_global=[[(6, 8), (0, 2)], [(2, 6)]],
        rank=0,
        block_tokens=2,
        sliding_window_size=3,
    )
    assert layout == ((0, 2, 3), (0, 1, 2))
    assert plan.local_destination_blocks == (2, 0)
    assert plan.remote_destination_blocks == (1,)


@pytest.mark.parametrize(
    ("fragments_global", "rank", "block_tokens", "window", "message"),
    (
        ([[(0, 8)]], 0, 2, 3, "multi-rank"),
        ([[(0, 8)], [(8, 16)]], 2, 2, 3, "multi-rank"),
        ([[(0, 8)], [(8, 16)]], 0, 0, 3, "positive"),
        ([[(0, 8)], [(8, 16)]], 0, 2, 0, "positive"),
        ([[(0, 7)], [(7, 16)]], 0, 2, 3, "whole blocks"),
        ([[(0, 8)], [(6, 14)]], 0, 2, 3, "more than one fragment"),
        ([[(0, 8)], [(10, 18)]], 0, 2, 3, "tile"),
        ([[(0, 4)], [(4, 16)]], 0, 2, 3, "same number"),
    ),
)
def test_sliding_window_plan_rejects_invalid_inputs(
    fragments_global, rank, block_tokens, window, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        build_sliding_window_plan(
            fragments_global, rank=rank, block_tokens=block_tokens, sliding_window_size=window
        )
