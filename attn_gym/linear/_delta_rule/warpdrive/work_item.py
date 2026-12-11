# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Device readers for the delta-rule work table."""

from dataclasses import dataclass

import cutlass
from cutlass import Int64

from attn_gym.warpdrive import WorkMap

from .common import (
    BATCH,
    BATCH_END,
    BATCH_START,
    COMPUTE_END,
    COMPUTE_START,
    HEAD,
    WRITE_END,
    WRITE_START,
)


def chunk_rows(start, end, chunk, b_t):
    """First packed token and valid row count of chunk ``chunk`` of the sequence packed at
    tokens ``[start, end)``."""
    first = start + chunk * b_t
    return first, cutlass.min(end - first, b_t)


class WorkItem:
    """Chunk and token bounds of a compute item; unused fields fold away at compile time."""

    def __init__(self, table, row):
        self.batch, self.head = table[row, BATCH], table[row, HEAD]
        self.write_start, self.write_end = table[row, WRITE_START], table[row, WRITE_END]
        self.compute_start, self.compute_end = table[row, COMPUTE_START], table[row, COMPUTE_END]
        self.batch_start, self.batch_end = table[row, BATCH_START], table[row, BATCH_END]

    def chunk_rows(self, chunk, b_t):
        """First packed token and valid row count in the sequence's chunk."""
        return chunk_rows(self.batch_start, self.batch_end, chunk, b_t)

    @property
    def forward_chunks(self):
        return self.write_end - self.compute_start

    @property
    def backward_chunks(self):
        return self.compute_end - self.write_start


@dataclass(frozen=True)
class SummaryRows(WorkMap):
    """Decode (piece, head, chunk begin/end, token begin/end) for a summary pass.

    The two column indices select the chunk interval: forward starts at the left warmup;
    backward ends at the right warmup.
    """

    begin: int
    end: int
    words = 6

    def count64(self, space):
        table, _ = space
        return Int64(table.shape[0])

    def decode(self, index, space, state):
        table, _ = space
        fields = (BATCH, HEAD, self.begin, self.end, BATCH_START, BATCH_END)
        return True, tuple(table[index, field] for field in fields), state

    def get_key(self) -> str:
        return f"summary_rows_{self.begin}_{self.end}"
