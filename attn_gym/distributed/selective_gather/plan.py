# Copyright (c) 2025 Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Plan for selective block exchange and assembly.

Each rank lists the blocks of its assembled K/V, the K/V that attention reads. Every rank
builds its plan from the same lists, so all ranks derive the same buffer slots without
communication.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import NamedTuple


class BlockLocation(NamedTuple):
    """Where a K/V block is stored: the owning CP rank and block index in its local span."""

    owner_rank: int
    block_number: int


class _Push(NamedTuple):
    """Copy a source block to a slot in a peer's landing zone."""

    peer: int
    source: int
    slot: int


@dataclass(frozen=True)
class BlockExchangePlan:
    """One rank's exchange and assembly layout.

    Use BlockExchangePlan.from_assembled_blocks rather than constructing this directly.
    All ranks hold blocks_per_rank local blocks of block_tokens tokens each. Assembly
    places local block i at local_destination_blocks[i] and received block j at
    remote_destination_blocks[j]. Only the prefix filled by these blocks is valid;
    num_assembled_blocks is the padded capacity shared by every rank.
    """

    rank: int
    world_size: int
    block_tokens: int
    blocks_per_rank: int
    num_assembled_blocks: int
    local_destination_blocks: tuple[int, ...]
    _forward: tuple[_Push, ...]
    _backward: tuple[_Push, ...]
    _max_send_blocks: int

    @property
    def _max_recv_blocks(self) -> int:
        return self.num_assembled_blocks - self.blocks_per_rank

    @property
    def remote_destination_blocks(self) -> tuple[int, ...]:
        """Assembled positions in receive order, also the sources of gradient pushes."""
        return tuple(push.source for push in self._backward)

    @classmethod
    def from_assembled_blocks(
        cls,
        assembled_blocks: Sequence[Sequence[BlockLocation]],
        *,
        rank: int,
        blocks_per_rank: int,
        block_tokens: int,
    ) -> "BlockExchangePlan":
        """Build this rank's plan.

        Every rank passes the same arguments except ``rank``, so all ranks derive matching
        buffer slots without communication.

        Args:
            assembled_blocks (Sequence[Sequence[BlockLocation]]): ``assembled_blocks[r][i]``
                is the location of block ``i`` in rank ``r``'s assembled K/V. Each rank lists all
                of its own blocks. Lists may have different lengths: every rank's assembled K/V
                has the length of the longest list, and blocks past the end of a shorter list
                are unused.
            rank (int): This rank.
            blocks_per_rank (int): Local K/V blocks on every rank.
            block_tokens (int): Tokens per block.

        Example:
            Three ranks with two blocks each. Each rank reads its own blocks and the last block
            of the rank before it::

                L = BlockLocation
                assembled_blocks = [
                    [L(0, 0), L(0, 1)],  # rank 0
                    [L(0, 1), L(1, 0), L(1, 1)],  # rank 1
                    [L(1, 1), L(2, 0), L(2, 1)],  # rank 2
                ]

            Rank 1 receives block 1 of rank 0 into assembled block 0, and copies its own blocks
            into assembled blocks 1 and 2. Every assembled K/V has 3 blocks; block 2 is unused
            on rank 0.
        """
        world_size = len(assembled_blocks)
        if world_size <= 1 or not 0 <= rank < world_size:
            raise ValueError("Block exchange needs a valid rank in a multi-rank group.")
        if block_tokens <= 0 or blocks_per_rank <= 0:
            raise ValueError("Block size and blocks per rank must be positive.")

        # Assign both slots when visiting an edge. The owner sends K/V to the
        # consumer's next receive slot; the gradient returns to the owner's send slot.
        # Visiting consumers in order and sorting by owner groups both lists by peer.
        sent = [0] * world_size
        forward, backward = [], []
        position = {loc: i for i, loc in enumerate(assembled_blocks[rank])}
        for consumer, locations in enumerate(assembled_blocks):
            if len(set(locations)) != len(locations):
                raise ValueError(f"Rank {consumer} lists a block twice.")
            received = 0
            for owner, block in sorted(locations):
                if not (0 <= owner < world_size and 0 <= block < blocks_per_rank):
                    raise ValueError(f"Rank {consumer} lists an invalid block {(owner, block)}.")
                if owner == consumer:
                    continue
                if owner == rank:
                    forward.append(_Push(consumer, block, received))
                if consumer == rank:
                    backward.append(_Push(owner, position[owner, block], sent[owner]))
                sent[owner] += 1
                received += 1
            if len(locations) - received != blocks_per_rank:
                raise ValueError(f"Rank {consumer} must list all of its own blocks.")

        return cls(
            rank=rank,
            world_size=world_size,
            block_tokens=block_tokens,
            blocks_per_rank=blocks_per_rank,
            num_assembled_blocks=max(map(len, assembled_blocks)),
            local_destination_blocks=tuple(position[rank, b] for b in range(blocks_per_rank)),
            _forward=tuple(forward),
            _backward=tuple(backward),
            _max_send_blocks=max(sent),
        )


def build_sliding_window_plan(
    fragments_global: Sequence[Sequence[tuple[int, int]]],
    *,
    rank: int,
    block_tokens: int,
    sliding_window_size: int,
) -> tuple[BlockExchangePlan, tuple[tuple[int, ...], ...]]:
    """Build one rank's plan for causal sliding-window attention, and every rank's layout.

    Each rank assembles the blocks its queries can see: its own blocks plus the earlier blocks
    inside the window, sorted by global block ID. Blocks are selected for the causal window
    only, so document boundaries never change the layout; the attention mask drops those
    edges.

    Args:
        fragments_global: As in ``ContextParallelPlan.from_fragments``, entry ``cp_rank`` lists
            that rank's global ``[start, end)`` token fragments in local Q/K/V span order.
            Together they must tile the global stream from token 0 exactly once. This
            transport also requires block-aligned endpoints and equal span lengths.
        rank: CP rank whose plan is returned.
        block_tokens: Tokens per transport block.
        sliding_window_size: Maximum visible tokens per query, including the query
            itself. A value of 4 means three earlier tokens plus the current token.

    Returns:
        The plan for ``rank`` and the global block IDs in each rank's assembled K/V.
        Entry ``global_blocks_by_rank[r][i]`` identifies assembled block ``i`` on rank ``r``.

    Raises:
        ValueError: If a count is invalid, or the fragments do not tile the stream in whole
            blocks with the same number of blocks per rank.

    Example:
        Sixteen tokens on two contiguous shards, two tokens per block, window 3::

            plan, global_blocks_by_rank = build_sliding_window_plan(
                [[(0, 8)], [(8, 16)]], rank=1, block_tokens=2, sliding_window_size=3
            )
            # global_blocks_by_rank == ((0, 1, 2, 3), (3, 4, 5, 6, 7))

        Rank 1's first query is token 8, which sees tokens 6 to 8, so rank 1 receives
        global block 3. Both assembled K/V have five blocks; rank 0's last block is unused.
        With zigzag sharding, each rank lists its two fragments in local span order.
    """
    world_size = len(fragments_global)
    if world_size <= 1 or not 0 <= rank < world_size:
        raise ValueError("Block exchange needs a valid rank in a multi-rank group.")
    if block_tokens <= 0 or sliding_window_size <= 0:
        raise ValueError("Block size and window size must be positive.")

    location: dict[int, BlockLocation] = {}
    block_counts = []
    for cp_rank, fragments in enumerate(fragments_global):
        local_block = 0
        for start, end in fragments:
            if not 0 <= start < end or start % block_tokens or end % block_tokens:
                raise ValueError(
                    f"Rank {cp_rank} fragment {(start, end)} is not made of whole blocks."
                )
            for block in range(start // block_tokens, end // block_tokens):
                if block in location:
                    raise ValueError(f"Global block {block} is in more than one fragment.")
                location[block] = BlockLocation(cp_rank, local_block)
                local_block += 1
        block_counts.append(local_block)

    # Unique, nonnegative block IDs tile the stream iff the last ID is count - 1.
    if max(location, default=-1) + 1 != len(location):
        raise ValueError("The fragments must tile the global stream from token 0.")
    if len(set(block_counts)) != 1:
        raise ValueError("Every rank must hold the same number of blocks.")

    global_blocks_by_rank: list[tuple[int, ...]] = []
    for fragments in fragments_global:
        needed: set[int] = set()
        for start, end in fragments:
            first_key = max(0, start - sliding_window_size + 1)
            needed.update(range(first_key // block_tokens, end // block_tokens))
        global_blocks_by_rank.append(tuple(sorted(needed)))

    plan = BlockExchangePlan.from_assembled_blocks(
        [[location[block] for block in blocks] for blocks in global_blocks_by_rank],
        rank=rank,
        blocks_per_rank=block_counts[0],
        block_tokens=block_tokens,
    )
    return plan, tuple(global_blocks_by_rank)
