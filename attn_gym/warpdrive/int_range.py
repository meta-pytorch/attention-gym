"""Exact ranges of the integers that index a buffer, for ``raw_use.py``.

A range ``(lo, hi)`` holds an operation's result as a signed integer of its width. A result that wraps the same number of
times over its whole range is wrapped here too; one that may wrap differently has the full range of its width.
"""

from __future__ import annotations

import math
import re

Range = tuple[float, float]  # ints, or infinite where nothing is known

UNBOUNDED: Range = (-math.inf, math.inf)
_UNSIGNED = {"divui", "remui", "shrui", "minui", "maxui"}
_NEGATED = {0: 1, 1: 0, 2: 5, 3: 4, 4: 3, 5: 2, 6: 9, 7: 8, 8: 7, 9: 6}
_SWAPPED = {0: 0, 1: 1, 2: 4, 3: 5, 4: 2, 5: 3, 6: 8, 7: 9, 8: 6, 9: 7}


def width(kind: str) -> int | None:
    """Bits of an integer type; None for any other, i1 included."""
    if kind == "index":
        return 64
    found = re.fullmatch(r"(?:!cute\.)?i(\d+)(?:<.*>)?", kind)
    return int(found[1]) if found and found[1] != "1" else None


def full(bits: int) -> Range:
    return -(1 << bits - 1), (1 << bits - 1) - 1


def wrap(x: Range, bits: int) -> Range:
    """Range of the signed ``bits``-bit integers that are the numbers of ``x`` modulo ``2**bits``."""
    if math.inf in (-x[0], x[1]):
        return full(bits)
    laps = [end - full(bits)[0] >> bits for end in x]
    return (x[0] - (laps[0] << bits), x[1] - (laps[0] << bits)) if laps[0] == laps[1] else full(bits)


def unsigned(x: Range, bits: int) -> Range:
    """Range of the signed ``bits``-bit integers of ``x``, read as unsigned."""
    if x[0] >= 0:
        return x
    return (x[0] + (1 << bits), x[1] + (1 << bits)) if x[1] < 0 else (0, (1 << bits) - 1)


def cast(name: str, source: int, target: int, x: Range) -> Range:
    """Range of a ``source``-bit integer in ``x`` once the operation ``name`` makes it ``target`` bits wide."""
    if name == "arith.extui":
        return wrap(unsigned(x, source), target)
    if target > source and x[0] < 0 and name not in ("arith.extsi", "arith.index_cast"):
        return full(target)  # it does not say how it extends the sign
    return wrap(x, target)


def within(inner: Range, outer: Range) -> bool:
    return outer[0] <= inner[0] and inner[1] <= outer[1]


def hull(x: Range, y: Range) -> Range:
    return min(x[0], y[0]), max(x[1], y[1])


def blocks(x: Range, block: int) -> Range:
    """Range of the aligned blocks of ``block`` numbers that ``x`` reaches into."""
    lo, hi = x
    return lo if lo == -math.inf else lo // block * block, hi if hi == math.inf else (hi // block + 1) * block - 1


def narrower(x: Range, y: Range) -> Range:
    return y if y[1] - y[0] < x[1] - x[0] else x


def negate(predicate: int) -> int:
    """The ``arith.cmpi`` predicate of the opposite outcome."""
    return _NEGATED[predicate]


def swap(predicate: int) -> int:
    """The ``arith.cmpi`` predicate with its operands exchanged."""
    return _SWAPPED[predicate]


def satisfying(predicate: int, y: Range) -> Range:
    """What ``x`` can be when ``arith.cmpi predicate, x, y`` holds, as far as one range says."""
    lo, hi = y
    if predicate >= 6:  # unsigned: below a number that is not negative, x is not negative either
        return (0, hi - (predicate == 6)) if predicate <= 7 and lo >= 0 else UNBOUNDED
    return {
        0: (lo, hi),
        1: UNBOUNDED,
        2: (-math.inf, hi - 1),
        3: (-math.inf, hi),
        4: (lo + 1, math.inf),
        5: (lo, math.inf),
    }[predicate]


def compute(name: str, bits: int, x: Range, y: Range) -> Range:
    """Range of ``arith.name x, y`` at ``bits`` bits, from finite ranges of its operands."""
    if name in _UNSIGNED:
        x, y = unsigned(x, bits), unsigned(y, bits)
    out = _compute(name, bits, x, y)
    return full(bits) if out is None else wrap(out, bits)


def _compute(name: str, bits: int, x: Range, y: Range) -> Range | None:
    constant = y[0] if y[0] == y[1] else None
    if name == "addi":
        return x[0] + y[0], x[1] + y[1]
    if name == "subi":
        return x[0] - y[1], x[1] - y[0]
    if name == "muli":
        products = [a * b for a in x for b in y]
        return min(products), max(products)
    if name in ("minsi", "minui"):
        return min(x[0], y[0]), min(x[1], y[1])
    if name in ("maxsi", "maxui"):
        return max(x[0], y[0]), max(x[1], y[1])
    if name in ("shli", "shrsi", "shrui"):
        if constant is None or not 0 <= constant < bits:
            return None
        return (x[0] << constant, x[1] << constant) if name == "shli" else (x[0] >> constant, x[1] >> constant)
    if name in ("divui", "floordivsi", "divsi"):
        if constant is None or constant <= 0:
            return None
        lo, hi = (v // constant if v >= 0 or name == "floordivsi" else -(-v // constant) for v in x)
        return lo, hi
    if name in ("remui", "remsi"):  # the sign of a remainder is the dividend's
        if y[0] <= 0:
            return None
        return max(min(x[0], 0), 1 - y[1]), min(max(x[1], 0), y[1] - 1)
    if name == "andi" and max(x[0], y[0]) >= 0:  # a mask that is not negative bounds the result
        return 0, min(r[1] for r in (x, y) if r[0] >= 0)
    if name in ("ori", "xori") and min(x[0], y[0]) >= 0:
        small, large = sorted((x, y), key=lambda r: r[1])
        return 0, large[1] | (1 << small[1].bit_length()) - 1  # the bits above the smaller one's stay
    return None
