"""Shared-memory bytes the default Gemm's tcgen05.mma operands read, against its TMA fills.

The consumer issues four K16 MMAs per ring stage and commits once. Whether the last issue
reads the stage that commit releases is a fact about its descriptor operand, not about its
place in the loop. ``check_turn`` decodes each actual A/B descriptor into physical bytes and
requires them inside the fills armed on the same FULL word, apart from every other stage's
fill, and partitioning the stage.

Restriction, enforced bit by bit: PTX ISA 9.4 ``.kind::f16``, ``cta_group::1``, dense BF16 A
and B into F32, both K-major (Table 51), so each issue reads K = 16 elements = 32 bytes per
row; a 128-byte-swizzled shared memory descriptor in relative stride mode with base offset 0,
a stride offset that is a multiple of 1024 and a start in row 0 of a 1024-aligned swizzle atom
(Tables 49 and 50, canonical layout in 9.7.18.3.3). Row r of an operand is the 32 bytes at
``start + r // 8 * SBO + r % 8 * 128``, whose 16-byte chunks move by the swizzle of the absolute
address: bits [4, 7) xor bits [7, 10). CUTracer 911dba6 ``check/tmem.py`` measured that form on
hardware. The result is the may-read set of the source matrix, not a bus transaction log.

Premise, not derived: a copy's size lives in the launch's tensor map, not in PTX. Parameter 1
(A) is a 128 x 64 and parameter 3 (B) a 256 x 64 BF16 box, 128-byte swizzled, so a fill is the
contiguous ``rows * 128`` bytes at its 128-aligned destination. All addresses are absolute
shared-memory bytes of one CTA below 2**18, the range a descriptor can encode.
"""

import itertools
from collections.abc import Iterable, Sequence
from typing import NamedTuple

CHUNK = 16  # bytes: the unit the swizzle moves and descriptors address
ROW = 128  # bytes of a swizzled K-major row
ATOM = 8 * ROW  # the swizzle pattern repeats on this boundary when the base offset is 0
WINDOW = 1 << 18  # matrix-descriptor-encode(x) = (x & 0x3FFFF) >> 4
K_BYTES = 32  # sixteen BF16 elements
BOX_ROWS = {1: 128, 3: 256}  # tensor map parameter -> M (A) or N (B) rows of ROW bytes
OPERANDS = (("A", 1), ("B", 3))  # operand name, the tensor map parameter that fills it

Fill = tuple[int, int, int]  # tensor map parameter, absolute destination, absolute FULL word
Issue = tuple[int, int, int]  # A descriptor, B descriptor, instruction descriptor


def decode_idesc(idesc: int) -> tuple[int, int]:
    """(M, N) of a dense BF16 x BF16 -> F32 K-major K16 instruction descriptor (Table 51)."""
    m, n = (idesc >> 24 & 31) << 4, (idesc >> 17 & 63) << 3
    negate = idesc & 3 << 13  # the only bits that leave the operand footprint unchanged
    # Dense, no saturate, D = F32 (1), A = B = BF16 (1), no transpose, K bit 0, no .ws shift.
    if idesc != (m << 20 | n << 14 | negate | 1 << 10 | 1 << 7 | 1 << 4):
        raise ValueError(f"instruction descriptor {idesc:#010x} is not dense K-major BF16 f16")
    if m not in (64, 128) or not 8 <= n <= 256:
        raise ValueError(f"instruction descriptor shape {m}x{n} is not a cta_group::1 shape")
    return m, n


def operand_chunks(descriptor: int, rows: int) -> frozenset[int]:
    """Absolute starts of the 16-byte chunks one K16 operand of ``rows`` rows may read."""
    start, sbo = (descriptor & 0x3FFF) << 4, (descriptor >> 32 & 0x3FFF) << 4
    # Bits 14-15 clear, the unused relative LBO as 1, fixed 0b001, base offset 0, relative
    # mode, no lut::b segment, swizzling mode 2 (128-byte with 16-byte atomicity).
    if descriptor != (start >> 4 | 1 << 16 | sbo << 28 | 1 << 46 | 2 << 61):
        raise ValueError(f"shared memory descriptor {descriptor:#018x} is not relative SW128")
    if not sbo or sbo % ATOM:
        raise ValueError(f"stride offset {sbo} is not a positive multiple of {ATOM}")
    if start % ATOM + K_BYTES > ROW:
        raise ValueError(f"K slice at {start} leaves row 0 of its swizzle atom")
    chunks = set()
    for r, k in itertools.product(range(rows), range(0, K_BYTES, CHUNK)):
        address = start + r // 8 * sbo + r % 8 * ROW + k
        chunks.add(address ^ (address >> 7 & 7) << 4)
    if max(chunks) + CHUNK > WINDOW:
        raise ValueError(f"operand at {start} leaves the {WINDOW}-byte descriptor range")
    return frozenset(chunks)


def fill_chunks(param: int, start: int) -> frozenset[int]:
    """Chunks a completed copy through tensor map ``param`` writes at absolute ``start``."""
    if param not in BOX_ROWS:
        raise ValueError(f"parameter {param} is not the A or B tensor map")
    end = start + BOX_ROWS[param] * ROW
    if start < 0 or start % ROW or end > WINDOW:
        raise ValueError(f"fill [{start}, {end}) is misaligned or outside shared memory")
    return frozenset(range(start, end, CHUNK))


class Reads(NamedTuple):
    """Per issue, the chunk starts its A and its B operand may read."""

    a: tuple[frozenset[int], ...]
    b: tuple[frozenset[int], ...]


def check_turn(fills: Sequence[Fill], mmas: Sequence[Issue], others: Iterable[Fill] = ()) -> Reads:
    """Check one stage use: every operand inside its own fill, the issues partitioning it.

    ``fills`` are the A and B copies armed on this turn's FULL word in either order, ``mmas``
    the issues in order and ``others`` the fills of any other turns. A fill on another FULL
    word must be disjoint from this turn's; one on the same word must be this turn's slot.
    """
    if sorted(param for param, _, _ in fills) != sorted(BOX_ROWS):
        raise ValueError("a turn needs exactly one A fill and one B fill")
    full = fills[0][2]
    if fills[1][2] != full:
        raise ValueError("the A and B fills complete on different FULL words")
    own = {param: fill_chunks(param, start) for param, start, _ in fills}
    if own[1] & own[3]:
        raise ValueError("the A and B fills overlap")
    for other in others:
        param, start, barrier = other
        if barrier == full:
            if tuple(other) not in map(tuple, fills):
                raise ValueError(f"FULL word {full} is armed for two different slots")
        elif fill_chunks(param, start) & (own[1] | own[3]):
            raise ValueError(f"stage {full} overlaps the fill at {start} of stage {barrier}")
    read: dict[int, list[frozenset[int]]] = {1: [], 3: []}
    for issue, (a, b, idesc) in enumerate(mmas):
        try:
            shape = decode_idesc(idesc)
        except ValueError as exc:
            raise ValueError(f"issue {issue}: {exc}") from None
        for (name, param), descriptor, rows in zip(OPERANDS, (a, b), shape):
            where = f"issue {issue} operand {name}"
            try:
                chunks = operand_chunks(descriptor, rows)
            except ValueError as exc:
                raise ValueError(f"{where}: {exc}") from None
            if not chunks <= own[param]:
                stray = min(chunks - own[param])
                raise ValueError(f"{where} reads byte {stray} outside its own fill")
            if any(chunks & earlier for earlier in read[param]):
                raise ValueError(f"{where} rereads an earlier K slice")
            read[param].append(chunks)
    for name, param in OPERANDS:
        if frozenset().union(*read[param]) != own[param]:
            raise ValueError(f"the issues do not read all of the {name} fill")
    return Reads(tuple(read[1]), tuple(read[3]))
