"""Lower a decode step to one static instruction table per transformer layer and one for the LM head."""

import math
from collections.abc import Iterator
from itertools import zip_longest

import torch

from .core import ATTN, BLOCK, DOWN, DOWN_SPLITS, GATEUP, HEAD_DIM, LMHEAD, O_SPLITS, OPROJ, QKV, QwenDecodeMegakernel

# Instruction: (op, layer, tile, split), groups it reads, group it writes. A group is ready
# once all its tiles have finished. The groups only guide placement; the kernel polls the data.
Words = tuple[int, int, int, int]
Group = tuple[int, ...]
Instruction = tuple[Words, tuple[Group, ...], Group]


def instructions(op: QwenDecodeMegakernel, layer: int) -> Iterator[Instruction]:
    """One launch's tiles in dependency order, starting at the previous layer's residual."""
    residual = ((DOWN, layer - 1),) if layer else ()
    if layer == op.layers:
        for tile in range(op.vocab // op.rows):
            yield (LMHEAD, layer, tile, 0), residual, (LMHEAD, layer)
        return

    for tile in range(op.qkv_rows // op.rows):
        head = tile * op.rows // HEAD_DIM
        kv = head // op.per_row if head < op.q_heads else (head - op.q_heads) % op.kv_heads
        yield (QKV, layer, tile, 0), residual, (QKV, layer, kv)
    for kv in range(op.kv_heads):
        for split in range(op.splits):
            yield (ATTN, layer, kv, split), ((QKV, layer, kv),), (ATTN, layer, kv)
    for split in range(O_SPLITS):
        first = split * op.heads_per_split // op.per_row
        last = ((split + 1) * op.heads_per_split - 1) // op.per_row
        deps = tuple((ATTN, layer, group) for group in range(first, last + 1))
        for tile in range(op.hidden // op.rows):
            yield (OPROJ, layer, tile, split), deps, (OPROJ, layer)
    mlp_tiles = 2 * op.inter // op.rows
    for tile in range(mlp_tiles):
        yield (GATEUP, layer, tile, 0), ((OPROJ, layer),), (GATEUP, layer, tile // (mlp_tiles // DOWN_SPLITS))
    for split in range(DOWN_SPLITS):
        for tile in range(op.hidden // op.rows):
            yield (DOWN, layer, tile, split), ((GATEUP, layer, split),), (DOWN, layer)


def build_tables(op: QwenDecodeMegakernel, ctas: int) -> list[torch.Tensor]:
    """Assign each tile to the CTA predicted to finish it first. The earliest unfinished tile
    on the resident grid can always run: its producers appear earlier in dependency order, and
    each CTA runs its assigned tiles in that order. This needs every CTA resident at once
    (assumption E1, docs/warpdrive/guarantees.md#assumptions). StaticPersistent reads
    slot-major tables.
    """
    # Approximate row costs in microseconds, fit to GB200 compute-warp timings at 1024 tokens.
    # The table serves all positions; only the attention kernel needs the real context length.
    # (input prologue, number of 16 KiB weight stages); a CTA can reuse its last GEMV input.
    gemv = {
        QKV: (1.09, op.hidden_k_tiles),
        OPROJ: (1.10, op.oproj_k_tiles),
        GATEUP: (0.57, op.hidden_k_tiles),
        DOWN: (0.34, op.down_k_tiles),
        LMHEAD: (1.98, op.hidden_k_tiles),
    }
    cost = {kind: prologue + 0.27 * n for kind, (prologue, n) in gemv.items()}
    reused_cost = {kind: 0.20 + 0.27 * n for kind, (_, n) in gemv.items()}
    cost[ATTN] = 1.53 + 1.47 * math.ceil(1024 / (BLOCK * op.splits))

    free = [0.0] * ctas
    held: list[tuple[int, int, int] | None] = [None] * ctas
    finished: dict[Group, float] = {}
    tables = []
    for layer in range(op.layers + 1):
        rows: list[list[Words]] = [[] for _ in range(ctas)]
        first = [math.inf] * ctas
        for words, deps, group in instructions(op, layer):
            kind, _, tile, split = words
            ready = max(finished[d] for d in deps) + 1.0 if deps else 0.0  # inter-CTA propagation
            key = (kind, layer, split if kind in (OPROJ, DOWN) else 0)
            # Tile zero publishes the residual, even if its input is already in shared memory.
            publishes = tile == 0 and ((kind == QKV and layer == 0) or kind == GATEUP)
            ends = [
                max(when, ready) + (reused_cost[kind] if held[c] == key and not publishes else cost[kind])
                for c, when in enumerate(free)
            ]
            cta = min(range(ctas), key=ends.__getitem__)
            if not rows[cta]:
                first[cta] = max(free[cta], ready)
            rows[cta].append(words)
            free[cta] = ends[cta]
            finished[group] = max(finished.get(group, 0.0), ends[cta])
            if kind != ATTN:
                held[cta] = key

        # As the preceding launch retires, the lowest block indices take SMs first. Give them
        # the earliest starting rows; a negative opcode tells either role to skip a padding slot.
        ordered = [rows[c] for c in sorted(range(ctas), key=first.__getitem__)]
        slots = zip_longest(*ordered, fillvalue=(-1, -1, -1, -1))
        tables.append(torch.tensor([row for slot in slots for row in slot], dtype=torch.int32))
    return tables
