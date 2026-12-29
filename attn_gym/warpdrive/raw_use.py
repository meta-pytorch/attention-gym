"""What a traced kernel does with its whole-buffer tensors and CpAsync stages, read off its IR.

``self.buffer(name)`` hands out a tensor over every stage of a buffer, and its accesses leave no trace event.
``scan(kernel)`` follows each buffer's address through the kernel's IR (``kernel_ir.py``) to every instruction that
takes it and reports what the instruction does and which stage the address selects. ``certify`` places an access
whose stage a held handle selects among that handle's accesses, where Lean checks it like an annotated one, and keeps
the ``raw_buffer`` premise for the rest.

Everything unknown fails closed: an operation outside the tables below is a use that proves nothing, and so is an
address it returns. An address is the buffer's first byte plus a constant plus terms ``coefficient * value``. It is in
stage ``i`` when it holds ``i * stride`` and the ranges of its other terms (``int_range.py``) keep every byte of the
access inside one stage. A coordinate is not assumed to be in range: its own operations have to bound it.

Sums and products are taken modulo 2**32, the size of an SMEM address: a ``Linear`` says nothing about a value's higher
bits or its sign. A range is of the value itself, a signed integer of its type's width, wrapped as the hardware wraps
it. A division, a shift, a comparison or a digit of a coordinate depends on the value itself, so it uses ranges, and a
``Linear`` only where both are known to be the same number.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field, replace

from attn_gym.warpdrive import int_range, kernel_ir
from attn_gym.warpdrive.int_range import UNBOUNDED, Range
from attn_gym.warpdrive.kernel_ir import MARK, Place, ValueRef

# The IR, parsed

_OP = re.compile(r'(?:(%[^"]*?) = )?"([\w.$-]+)"\(([^()]*)\)(.*)$')
_ELEMENT_BYTES = {"i8": 1, "bf16": 2, "f16": 2, "i16": 2, "f32": 4, "i32": 4, "f64": 8, "i64": 8}
_DESCRIPTOR_BYTES = 16  # an MMA's SMEM descriptor counts addresses in these
_BARRIER_BYTES = 8
_WIDE = "?{i64"  # a dynamic leaf of a CuTe tuple with 64 bits: its ``Linear`` does not bound it


@dataclass(eq=False)
class Block:
    args: list[str]
    parent: Op | None
    kinds: list[str] = field(default_factory=list)  # types of the arguments
    ops: list[Op] = field(default_factory=list)


@dataclass(eq=False)
class Op:
    position: int  # in program text: an operation precedes the ones in its regions
    name: str
    operands: list[str]
    results: list[str]
    block: Block | None
    text: str  # attributes and type
    regions: list[Block] = field(default_factory=list)

    @property
    def types(self) -> tuple[list[str], list[str]]:
        """Operand and result types."""
        operands, _, results = self.text[self.text.rindex(" : (") + 3 :].partition(") -> ")
        return _split(operands[1:]), _split(
            results.removeprefix("(").removesuffix(")") if results[:1] == "(" else results
        )

    def attribute(self, name: str) -> str | None:
        found = re.search(rf'\b{name} = ("(?:[^"\\]|\\.)*"|[^,}}>]*)', self.text)
        return found and (found[1].strip('"') if found[1][:1] == '"' else found[1].split(" : ")[0].strip())


class ParseError(ValueError):
    pass


def _split(text: str) -> list[str]:
    """``text`` at its top-level commas."""
    out, depth, quoted, start = [], 0, False, 0
    for i, ch in enumerate(text):
        if ch == '"':
            quoted = not quoted
        elif ch in "<([{" and not quoted:
            depth += 1
        elif ch in ">)]}" and not quoted:
            depth -= 1
        elif ch == "," and not (depth or quoted):
            out.append(text[start:i].strip())
            start = i + 1
    return [*out, last] if (last := text[start:].strip()) else out


def parse(text: str) -> tuple[Op, dict[int, Op]]:
    """The function of a generic-form dump, and its operations by mark."""
    ops: list[Op] = []
    enclosing: list[Op] = []
    block: Block | None = None
    for line in map(str.strip, text.splitlines()):
        if line.startswith("})"):
            op = enclosing.pop()
            op.text += line[2:]
            block = op.block
        elif line == "}, {":
            enclosing[-1].regions.append(block := Block([], enclosing[-1]))
        elif line.startswith("^"):
            if not enclosing or block.ops or block.args:
                raise ParseError(f"a region with several blocks: {line[:80]}")
            arguments = [arg.partition(": ") for arg in _split(line[line.find("(") + 1 : line.rfind(")")])]
            block.args, block.kinds = [name for name, _, _ in arguments], [kind for _, _, kind in arguments]
        elif match := _OP.match(line):
            names, name, operands, rest = match.groups()
            results = []
            for value in (names or "").split(", "):
                value, _, count = value.partition(":")
                results += [f"{value}#{i}" for i in range(int(count))] if count else [value] if value else []
            op = Op(len(ops), name, operands.split(", ") if operands else [], results, block, rest)
            ops.append(op)
            if block is not None:
                block.ops.append(op)
            if rest.endswith("({"):
                op.text = rest[:-2]
                enclosing.append(op)
                op.regions.append(block := Block([], op))
        else:
            raise ParseError(line[:80])
    if enclosing or not ops:
        raise ParseError("the function does not end")
    marks = {int(op.attribute(MARK)): op for op in ops if MARK in op.text}
    return ops[0], marks


# Addresses


@dataclass(frozen=True)
class Linear:
    """``const + sum(coefficient * value)``, in bytes from the first byte of ``root`` when it is an address."""

    const: int = 0
    terms: tuple[tuple[str, int], ...] = ()
    root: str | None = None
    shift: int = 0  # the value is the address shifted right by this
    block: int = 1  # a swizzle may move the address within its aligned block of this many bytes

    def plus(self, other: Linear, scale: int = 1) -> Linear | None:
        """Sum; None if both are addresses, or if a swizzle makes the sum unknown."""
        if other.root is not None:
            if self.root is not None or scale != 1:
                return None
            return other.plus(self)
        scale <<= self.shift
        if any(k * scale % self.block for k in (other.const, *(k for _, k in other.terms))):
            return None  # it may leave the block from where the swizzle put it
        terms = dict(self.terms)
        for name, k in other.terms:
            terms[name] = terms.get(name, 0) + k * scale
        return replace(
            self, const=self.const + other.const * scale, terms=tuple((name, k) for name, k in terms.items() if k)
        )

    def offset(self) -> Linear:
        """The bytes past ``root``."""
        return Linear(self.const, self.terms)


@dataclass(frozen=True)
class Lost:
    """An address over one of ``roots`` that the scan could not follow."""

    roots: frozenset[str]


Value = Linear | Lost


@dataclass(frozen=True)
class Address:
    """Where an address may be when an instruction takes it.

    ``cases`` has one entry for each way the branches before it went. Its ``None`` is the range of the bytes past
    ``root``, and its ``(index, k)`` the range of what is left of them without the term ``k * index``, for a stage index.
    Each covers wherever a swizzle has moved the address, if ``block`` divides ``k`` and the alignment of ``root``. ``block``
    also counts a swizzle that the instruction applies to each address it touches.
    """

    root: str
    shift: int
    block: int
    cases: tuple[dict[tuple[str, int] | None, Range], ...]


@dataclass(frozen=True)
class Site:
    """An instruction that takes an address over a buffer. ``access`` is ``(agent, write)``; None is unknown."""

    op: Op
    access: tuple[str, bool] | None
    address: Address | None
    extent: int | None  # bytes from the address to the last one the instruction touches; None if unknown
    barrier: Address | None = None  # where a TMA fill completes
    descriptor: bool = False  # the address is in an MMA's descriptor, which says what is read; ``extent`` does not


@dataclass(frozen=True)
class End:
    """A value where a branch or a loop's trip starts or ends, with its range there; an address has its offset's."""

    value: Value
    range: Range


@dataclass(frozen=True)
class Quotient:
    """``number // divisor``, rounded down. Each of ``forms`` is a number, modulo 2**32, and a divisor that also give it.
    One that is the same wherever it is computed has no ``number``: its forms are not modulo anything."""

    number: str | None
    bits: int
    divisor: int
    forms: tuple[tuple[Linear, int], ...]


# Operations that return their first operand's address, or number, unchanged.
_SAME = {
    *("cute.get_iter", "cute.recast_iter", "cute.make_view", "cute.assume"),
    *("cute.group_modes", "cute.coalesce", "cute.composition", "cute.logical_divide", "cute.zipped_divide"),
    *("cute.ptrtoint", "cute.inttoptr", "llvm.inttoptr", "llvm.ptrtoint", "llvm.addrspacecast"),
    *("cute_nvgpu.arch.make_warp_uniform", "builtin.unrealized_conversion_cast"),
    *("arith.extsi", "arith.extui", "arith.trunci", "arith.index_cast"),
}
# Operations whose result says nothing about where the operand points.
_FACTS = {"cute.get_layout", "cute.get_shape", "cute.get_stride", "cute.size", "cute.cosize", "arith.cmpi", "cute.rank"}
_ARITHMETIC = {
    *("arith.addi", "arith.subi", "arith.muli", "arith.shli", "arith.shrsi", "arith.shrui", "arith.andi", "arith.ori"),
    *("arith.xori", "arith.minsi", "arith.minui", "arith.maxsi", "arith.maxui", "arith.divsi", "arith.divui"),
    *("arith.floordivsi", "arith.remsi", "arith.remui"),
}
# A thread's part of a tile: an unknown coordinate inside it.
_PARTITIONS = {
    "cute.tiled.copy.partition_D",
    "cute.tiled.copy.partition_S",
    "cute.tiled.mma.partition",
    "cute.partition",
}

_READ, _WRITE, _MMA = ("threads", False), ("threads", True), ("umma", False)
_CP_ASYNC = ("cpAsync", True)
_BULK_COPIES = ("atom.tma_store", "atom.bulk_copy_s2g"), ("atom.tma_load", "atom.bulk_copy_g2s")  # out of SMEM, into it
# Instructions of inline PTX that access SMEM: which bracketed operand is the address, how, and the bytes they touch:
# a number, the groups that multiply to it in bits, or the operand that holds it.
_ASM_ACCESS = (
    (re.compile(r"ld\.shared(?:::cta)?(?:\.v([248]))?\.[busf](8|16|32|64|128)"), 0, _READ, None),
    (re.compile(r"st\.shared(?:::cta)?(?:\.v([248]))?\.[busf](8|16|32|64|128)"), 0, _WRITE, None),
    (re.compile(r"ldmatrix\.sync\.aligned\.m8n8\.x[124](?:\.trans)?\.shared\.b16"), 0, _READ, 16),
    (re.compile(r"stmatrix\.sync\.aligned\.m8n8\.x[124](?:\.trans)?\.shared\.b16"), 0, _WRITE, 16),
    # The size, not the optional source size, includes bytes zero-filled on a predicated tail.
    (re.compile(r"cp\.async\.(?:ca|cg)\.shared(?:::cta)?\.global(?:\.L2::(?:64|128|256)B)?"), 0, _CP_ASYNC, 2),
    # Bulk copies out of this CTA's SMEM. Copies into it complete elsewhere: unknown.
    (
        re.compile(
            r"cp\.(?:async\.bulk\.(?:global|shared::cluster)|reduce\.async\.bulk\.global)\.shared(?:::cta)?(?:[.:][\w.:]+)?"
        ),
        1,
        ("tma", False),
        2,
    ),
)
_STATEMENT = re.compile(r"(@!?[\w$%]+\s+)?([a-z][\w.:]*)\s*(.*)", re.DOTALL)
_REGISTER = re.compile(r"[$%]?\w+")
_MOVE = re.compile(r"mov\.[bus](32|64)|add\.[us](32|64)")


class _Scan:
    """One pass over a function in program order: every value as a ``Linear``, a ``Lost`` address, or, absent here, a
    number of its own.

    A loop carries values back to its start, which one pass has not seen yet. ``lost`` and ``carried`` are what the
    passes before found out about them; ``_scan`` repeats until nothing is new.
    """

    def __init__(
        self,
        roots: dict[str, str],
        indices: set[str],
        aligned: dict[str, int],
        sizes: dict[str, int],
        lost: dict[str, frozenset[str]],
        carried: dict[str, Range],
    ):
        self.values: dict[str, Value] = {name: Linear(root=root) for name, root in roots.items()}
        self.fixed = {*roots, *indices}  # a stage index is a value of its own, however it is computed
        self.indices = indices
        self.aligned = aligned
        self.sizes = sizes  # the launch: ranges of the hardware's ids, and constants
        self.leaves: dict[str, list[Value]] = {}  # dynamic leaves of a CuTe tuple
        self.barriers: dict[str, Address | None] = {}  # by the TMA atom that completes there
        self.either: dict[str, list[Linear]] = {}  # what a value is on each branch
        self.quotients: dict[str, Quotient] = {}
        self.grains: dict[str, int] = {}  # powers of two that divide values, where more is known than 1
        # What no thread sees change: the ids, and their quotients. Each has one name wherever it is computed, so a range
        # that holds in one role is not kept for it.
        self.steady = {*sizes}
        self.ranges: dict[str, Range] = {}  # of values, and of the offsets ``+name`` of joined and carried addresses
        self.conditions: dict[str, tuple] = {}  # how an i1 was made
        self.lost = dict(lost)  # carried values that hold addresses the scan does not follow, with their roots
        self.carried = carried
        self.trips: dict[str, Range] = {}  # ``carried`` for the next pass
        self.sites: dict[str, list[Site]] = {}

    def number(self, name: str) -> Value:
        return self.values.get(name) or Linear(terms=((name, 1),))

    def set(self, name: str, value: Value | None) -> None:
        if name not in self.fixed and value is not None:
            self.values[name] = value

    def use(self, op: Op, value: Value, access=None, extent: int | None = None, kind: str = "", **more) -> None:
        """Record that ``op`` takes ``value``, through an operand of type ``kind``."""
        address = None
        if isinstance(value, Linear) and value.root is not None:
            descriptor = more.get("descriptor", False) and "smem_desc" not in kind
            if value.shift == (4 if descriptor else 0):
                address = self.locate(value, _pointer_swizzle(kind)[0])
        for root in _roots(value):
            self.sites.setdefault(root, []).append(Site(op, access, address, extent, **more))

    # Ranges

    def bounds(self, value: Linear, seen: frozenset[str] = frozenset()) -> Range:
        """Range of an integer that is ``value`` modulo 2**32."""
        lo = hi = value.const
        for name, k in value.terms:
            ends = self.known(name)
            lo, hi = lo + min(k * v for v in ends), hi + max(k * v for v in ends)
        best = lo, hi
        names = {name for name, _ in value.terms}
        for name, k in value.terms:
            for x, n in self.quotients[name].forms if name in self.quotients and name not in seen else ():
                if k % n or names.isdisjoint(t for t, _ in x.terms):
                    continue
                # ``x - n * (x // n)`` is in [0, n).
                c = -k // n
                lo, hi = self.bounds(value.plus(x, -c).plus(Linear(terms=((name, 1),)), -k), seen | {name})
                ends = 0, c * (n - 1)
                best = int_range.narrower(best, (lo + min(ends), hi + max(ends)))
        return best

    def known(self, name: str) -> Range:
        lo, hi = self.ranges.get(name, UNBOUNDED)
        if name in self.steady and name in self.quotients:
            x, n = self.quotients[name].forms[-1]
            least, most = self.bounds(x)  # finite: the ids are, and ``x`` is the number itself
            lo, hi = max(lo, least // n), min(hi, most // n)
        return lo, hi

    def grain(self, value: Linear) -> int:
        """A power of two, at most 2**32, that divides ``value``."""
        parts = value.const, *(k * self.grains.get(name, 1) for name, k in value.terms)
        return min(part & -part or 1 << 32 for part in (*parts, 1 << 32))

    def divisible(self, name: str, grain: int) -> None:
        self.grains[name] = grain
        lo, hi = self.ranges.get(name, UNBOUNDED)
        if math.inf not in (-lo, hi):
            self.ranges[name] = -(-lo // grain) * grain, hi // grain * grain

    def exact(self, name: str, bits: int) -> Range:
        """Range of ``name`` as a signed integer of ``bits`` bits."""
        limits = int_range.full(bits)
        known = self.known(name)
        out = max(known[0], limits[0]), min(known[1], limits[1])
        value = self.values.get(name)
        if isinstance(value, Linear) and value.root is None and int_range.within(out, int_range.full(32)):
            linear = int_range.wrap(self.bounds(value), 32)
            out = max(out[0], linear[0]), min(out[1], linear[1])
        return out

    def fixed_at(self, name: str, bits: int) -> int | None:
        """The only number that ``name`` can be as a signed integer of ``bits`` bits."""
        lo, hi = self.exact(name, bits)
        return lo if lo == hi else None

    def equals(self, name: str, bits: int, value: Linear) -> bool:
        """Whether ``name`` is ``value``, given that it is modulo 2**32."""
        return all(int_range.within(x, int_range.full(32)) for x in (self.exact(name, bits), self.bounds(value)))

    def end(self, name: str, kind: str) -> End:
        value, bits = self.number(name), int_range.width(kind)
        if isinstance(value, Lost):
            return End(value, UNBOUNDED)
        if value.root is not None:
            return End(value, self.bounds(value.offset()))
        return End(value, self.bounds(value) if bits is None else self.exact(name, bits))

    @contextmanager
    def given(self, condition: str, truth: bool):
        """Narrow the ranges to where ``condition`` is ``truth``."""
        before: dict[str, Range | None] = {}
        self.suppose(condition, truth, before)
        try:
            yield
        finally:
            for name, known in before.items():
                if known is None:
                    del self.ranges[name]
                else:
                    self.ranges[name] = known

    def suppose(self, condition: str, truth: bool, before: dict[str, Range | None]) -> None:
        how, *parts = self.conditions.get(condition, ("unknown",))
        if how == "not":
            self.suppose(parts[0], not truth, before)
        elif how == ("and" if truth else "or"):
            for part in parts:
                self.suppose(part, truth, before)
        elif how == "compare":
            predicate, x, y, bits = parts
            predicate = predicate if truth else int_range.negate(predicate)
            self.narrow(x, bits, int_range.satisfying(predicate, self.exact(y, bits)), before)
            self.narrow(y, bits, int_range.satisfying(int_range.swap(predicate), self.exact(x, bits)), before)

    def narrow(self, name: str, bits: int, limits: Range, before: dict[str, Range | None]) -> None:
        """Take ``name`` to be within ``limits``, and what it is computed from accordingly."""
        lo, hi = self.exact(name, bits)
        lo, hi = max(lo, limits[0]), min(hi, limits[1])
        if lo > hi or (lo, hi) == self.ranges.get(name):  # never here, or nothing new
            return
        before.setdefault(name, self.ranges.get(name))
        self.ranges[name] = lo, hi
        if (q := self.quotients.get(name)) is not None:
            limits = lo * q.divisor, hi * q.divisor + q.divisor - 1
            if q.number is None:
                self.solve(q.forms[-1][0], limits, before)
            else:
                self.narrow(q.number, q.bits, limits, before)
        value = self.values.get(name)
        if isinstance(value, Linear) and value.root is None and self.equals(name, bits, value):
            self.solve(value, (lo, hi), before)

    def solve(self, value: Linear, limits: Range, before: dict[str, Range | None]) -> None:
        """Take ``value`` to be within ``limits``, if it depends on one name."""
        if len(value.terms) == 1:
            ((name, k),) = value.terms
            lo, hi = sorted((end - value.const) * (1 if k > 0 else -1) for end in limits)
            self.narrow(name, 64, (-(-lo // abs(k)), hi // abs(k)), before)

    def indexed(self, name: str) -> bool:
        """Whether a branch makes ``name`` depend on a stage index."""
        return any(t in self.indices or self.indexed(t) for v in self.either.get(name, ()) for t, _ in v.terms)

    def locate(self, value: Linear, block: int = 1) -> Address | None:
        todo, cases = [value.offset()], []
        while todo:
            case = todo.pop()
            if branch := next(((n, k) for n, k in case.terms if n not in self.indices and self.indexed(n)), None):
                name, k = branch
                rest = case.plus(Linear(terms=((name, 1),)), -k)
                todo += [rest.plus(v, k) for v in self.either[name]]
                if len(todo) + len(cases) > 64:
                    return None
                continue
            left: dict[tuple[str, int] | None, Linear] = {None: case}
            for name, k in case.terms:
                if name in self.indices:
                    left[name, k] = case.plus(Linear(terms=((name, 1),)), -k)
            cases.append({key: int_range.blocks(self.bounds(rest), value.block) for key, rest in left.items()})
        return Address(value.root, value.shift, max(value.block, block), tuple(cases))

    # Regions

    def block(self, block: Block) -> None:
        for op in block.ops:
            if op.name in ("scf.yield", "scf.condition"):
                continue  # what they pass on, their loop or branch binds
            if op.name == "scf.while":
                self.loop(op)
            elif op.name == "scf.for":
                self.count(op)
            elif op.name == "scf.if":
                kinds = op.types[1] if op.results else []
                ends = []
                for region, truth in zip(op.regions, (True, False), strict=True):
                    with self.given(op.operands[0], truth):
                        self.block(region)
                        if op.results:
                            ends.append([self.end(*x) for x in zip(region.ops[-1].operands, kinds, strict=True)])
                if op.results:
                    self.join(op.results, *ends)
            elif op.regions:
                raise ParseError(f"{op.name} has regions")
            else:
                self.op(op)

    def loop(self, op: Op) -> None:
        before, after = op.regions
        first = self.enter(before, before.args, op.operands)
        self.block(before)
        condition, *passed = before.ops[-1].operands
        with self.given(condition, True):
            self.bind(after.args, passed)
            self.block(after)
            self.close(before, before.args, first, after.ops[-1].operands)
        self.bind(op.results, passed)

    def count(self, op: Op) -> None:
        (body,) = op.regions
        index, *args = body.args
        bits = int_range.width(body.kinds[0])
        most = None  # trips
        if bits is not None and "unsignedCmp" not in op.text:
            start, stop, step = (self.exact(name, bits) for name in op.operands[:3])
            # The index after the last must not wrap: it would be below ``stop`` again.
            if step[0] > 0 and stop[1] - 1 + step[1] <= int_range.full(bits)[1]:
                most = max(0, -((start[0] - stop[1]) // step[0]))
                if start[0] < stop[1]:
                    self.ranges[index] = start[0], stop[1] - 1
        first = self.enter(body, args, op.operands[3:])
        self.block(body)
        self.close(body, args, first, body.ops[-1].operands, most)
        self.bind(op.results, args)

    def bind(self, args: list[str], values: list[str]) -> None:
        for arg, name in zip(args, values, strict=True):
            if name in self.leaves:
                self.leaves[arg] = self.leaves[name]
            self.set(arg, self.number(name))

    def enter(self, block: Block, args: list[str], values: list[str]) -> list[End]:
        """Bind what a loop carries to its value on any trip: an address it starts as moves by ``+arg``."""
        first = [
            self.end(name, kind) for name, kind in zip(values, block.kinds[-len(args) :] if args else [], strict=True)
        ]
        for arg, start in zip(args, first, strict=True):
            if arg in self.lost:
                self.set(arg, Lost(self.lost[arg] | _roots(start.value)))
            elif isinstance(start.value, Lost):
                self.set(arg, start.value)
            elif start.value.root is not None:
                moved = start.value.plus(Linear(terms=((f"+{arg}", 1),)))
                self.set(arg, moved or Lost(_roots(start.value)))
                self.ranges[f"+{arg}"] = self.carried.get(arg, UNBOUNDED)
            elif arg in self.carried:
                self.ranges[arg] = self.carried[arg]
        return first

    def close(self, block: Block, args: list[str], first: list[End], again: list[str], most: int | None = None) -> None:
        """Compare what a trip passes on with what it began with. ``most`` is how many trips there can be."""
        for arg, kind, start, name in zip(args, block.kinds[-len(args) :] if args else [], first, again, strict=True):
            held, end = self.number(arg), self.end(name, kind)
            roots = _roots(start.value, held, end.value)
            if arg in self.fixed and roots:
                raise ParseError(f"a stage index carries an address: {arg}")
            if roots and (
                isinstance(held, Lost) or isinstance(end.value, Lost) or _difference(end.value, held) is None
            ):  # an address of another buffer, or one that is not followed
                self.lost[arg] = self.lost.get(arg, frozenset()) | roots
                continue
            bits = int_range.width(kind)
            if roots:
                key, held = f"+{arg}", held.offset()
                moved = _difference(end.value, start.value)
                reached, step = int_range.hull((0, 0), self.bounds(moved)), _difference(end.value, self.number(arg))
                begin: Range = 0, 0
            else:
                key, step, begin = arg, end.value.plus(held, -1), start.range
                reached = int_range.hull(start.range, end.range)
            by = self.bounds(step)
            trips = 0 if by == (0, 0) else most
            during = after = reached
            modular = not roots and bits not in (None, 32)  # a wider number's sums are only known modulo 2**32
            if trips is not None and not modular and math.inf not in (*map(abs, by), *map(abs, begin)):
                limits = int_range.full(32) if bits == 32 and not roots else UNBOUNDED
                spans = [_summed(begin, by, n) for n in (max(trips - 1, 0), trips)]
                during, after = (
                    int_range.narrower(reached, x) if int_range.within(x, limits) else reached for x in spans
                )
            self.trips[arg] = during
            self.ranges[key] = after  # what follows the loop

    def join(self, results: list[str], left: list[End], right: list[End]) -> None:
        for name, x, y in zip(results, left, right, strict=True):
            a, b, span = x.value, y.value, int_range.hull(x.range, y.range)
            roots = _roots(a, b)
            if not roots:
                self.ranges[name] = span
                if a == b:
                    self.set(name, a)
                else:
                    self.either[name] = [a, b]
                    self.divisible(name, min(self.grain(a), self.grain(b)))
            elif a == b:
                self.set(name, a)
            elif isinstance(a, Linear) and isinstance(b, Linear) and _difference(a, b) is not None:
                self.either[f"+{name}"] = [a.offset(), b.offset()]
                self.ranges[f"+{name}"] = span
                self.set(name, replace(a, const=0, terms=((f"+{name}", 1),)))
            else:
                self.set(name, Lost(roots))

    # Operations

    def op(self, op: Op) -> None:
        inputs = [self.number(name) for name in op.operands]
        roots = _roots(*inputs)
        name = op.name
        if name == "arith.constant":
            self.constant(op)
        elif name.startswith("nvvm.read.ptx.sreg."):
            self.launched(op, name.removeprefix("nvvm.read.ptx.sreg."))
        elif name == "arith.cmpi":
            self.compare(op)
        elif name in _FACTS:
            pass
        elif name in _ARITHMETIC:
            self.arithmetic(op, *inputs)
        elif name == "arith.select":
            condition, *sides = op.operands
            ends = []
            for side, truth in zip(sides, (True, False), strict=True):
                with self.given(condition, truth):
                    ends.append([self.end(side, op.types[1][0])])
            self.join(op.results, *ends)
        elif name in ("cute.make_coord", "cute.make_int_tuple"):
            self.leaves[op.results[0]] = [leaf for x in op.operands for leaf in self.leaves.get(x, [self.number(x)])]
            if roots and len(op.operands) == 1:
                self.set(op.results[0], inputs[0])
            elif roots:
                self.lose(op, roots)
        elif name in ("cute.get_scalars", "cute.get_leaves", "cute.to_int_tuple", "cute.deref_arith_tuple_iter"):
            self.components(op, inputs, roots)
        elif name in ("cute.tuple_add", "cute.tuple_mul"):
            x, y = (self.leaf(x, t) for x, t in zip(op.operands, op.types[0], strict=True))
            if x is not None and y is not None:
                (self.sum if name == "cute.tuple_add" else self.product)(op, x, y)
                self.leaves[op.results[0]] = [self.number(op.results[0])]
            elif roots:
                self.lose(op, roots)
        elif name == "cute.crd2idx" and not roots:
            self.index(op)
        elif name in _SAME and len(op.results) == 1 and not _roots(*inputs[1:]):
            self.convert(op, inputs[0])
        elif not roots:
            self.unrooted(op, inputs)
        elif name in _PARTITIONS and not _roots(inputs[0], *inputs[2:]) and isinstance(inputs[1], Linear):
            self.partition(op, inputs[1])
        elif name == "cute.mma.make_fragment" and not _roots(inputs[0], *inputs[2:]):
            self.set(op.results[0], inputs[1])
        elif name == "cute_nvgpu.atom.tma_partition" and op.types[0][1] == '!cute.coord<"0">':
            self.set(op.results[0], inputs[3])
            if _roots(*inputs[:3], *inputs[4:]):
                self.unknown(op)
        elif name == "cute.add_offset" and not _roots(inputs[1]):
            offset, unit = self.leaf(op.operands[1], op.types[0][1]), _element_bytes(op.types[0][0])
            known = isinstance(inputs[0], Linear) and offset is not None and unit is not None
            self.set(op.results[0], known and inputs[0].plus(offset, unit) or Lost(roots))
        elif (
            name == "cute.local_tile"
            and len(inputs) == 3
            and not _roots(*inputs[1:])
            and op.types[0][1] == '!cute.tile<"[1:0]">'
            and re.fullmatch(r"\(\d+\):\(\d+\)", _quoted(op.types[0][0]) or "")
        ):
            # A one-element tile of a vector starts at its coordinate, just like a slice.
            self.set(op.results[0], self.moved_in(op.types[0][0], inputs[0], self.offset(op, coord=2)))
        elif name == "cute.slice" and not _roots(inputs[1]):
            self.set(op.results[0], self.moved_in(op.types[0][0], inputs[0], self.offset(op)))
        else:
            self.instruction(op, inputs, roots)

    def constant(self, op: Op) -> None:
        text = op.attribute("value") or ""
        if text in ("true", "false"):
            self.conditions[op.results[0]] = ("constant", text == "true")
        elif (bits := int_range.width(op.types[1][0])) is not None and re.fullmatch(r"-?\d+", text):
            self.ranges[op.results[0]] = number, _ = int_range.wrap((int(text), int(text)), bits)
            self.set(op.results[0], Linear(number))

    def launched(self, op: Op, register: str) -> None:
        """A hardware id, below what the kernel is launched with. Every read of it is the same value."""
        out = op.results[0]
        if (size := self.sizes.get(register)) is not None:
            self.ranges.setdefault(register, (0, size - 1))
            self.set(out, Linear(terms=((register, 1),)) if size > 1 else Linear())
        elif (size := self.sizes.get(register.removeprefix("n"))) is not None:
            self.set(out, Linear(size))
        if out not in self.fixed and size is not None:
            self.ranges[out] = self.bounds(self.number(out))

    def compare(self, op: Op) -> None:
        x, y = op.operands
        predicate, bits = int(op.attribute("predicate")), int_range.width(op.types[0][0])
        if bits is not None:
            self.conditions[op.results[0]] = ("compare", predicate, x, y, bits)
        elif predicate in (0, 1) and self.conditions.get(y, ("",))[0] == "constant":  # an i1 against a constant
            same = self.conditions[y][1] == (predicate == 0)
            self.conditions[op.results[0]] = ("and", x) if same else ("not", x)

    def arithmetic(self, op: Op, x: Value, y: Value) -> None:
        out, name, bits = op.results[0], op.name.removeprefix("arith."), int_range.width(op.types[1][0])
        roots = _roots(x, y)
        if bits is None:
            if op.types[1][0] == "i1" and name in ("andi", "ori"):
                self.conditions[out] = (name.removesuffix("i"), *op.operands)
            elif (
                op.types[1][0] == "i1" and name == "xori" and self.conditions.get(op.operands[1]) == ("constant", True)
            ):
                self.conditions[out] = ("not", op.operands[0])
            return self.lose(op, roots) if roots else None  # a vector
        if not roots or name == "andi":
            self.ranges[out] = int_range.compute(name, bits, *(self.exact(v, bits) for v in op.operands))
        if bits < 32:  # it wraps at its own width
            return self.lose(op, roots) if roots else None
        if name in ("andi", "ori", "xori", "remsi", "remui") and not roots:
            self.divisible(out, (max if name == "andi" else min)(self.grain(x), self.grain(y)))
        if name in ("addi", "subi"):
            self.sum(op, x, y, 1 if name == "addi" else -1)
        elif name == "muli":
            self.product(op, x, y)
        elif name == "shli" and (n := self.shift(op.operands[1], bits)) is not None:
            self.product(op, x, Linear(1 << n))
        elif roots and name in ("shrsi", "shrui", "andi", "ori", "xori"):
            self.bits(op, x, y, bits)
        elif roots:
            self.unknown(op)
        elif (divisor := self.divisor(name, op.operands[1], bits)) is not None:
            # Rounded down as a signed number, or as any other when it is not negative.
            if name in ("floordivsi", "shrsi") or self.exact(op.operands[0], bits)[0] >= 0:
                self.divide(out, op.operands[0], bits, x, divisor)
        lo, hi = self.ranges.get(out, UNBOUNDED)
        if lo == hi and not roots:
            self.set(out, Linear(lo))

    def divide(self, out: str, number: str, bits: int, x: Linear, divisor: int) -> None:
        forms = [(x, divisor)]
        if len(x.terms) == 1 and x == Linear(terms=((x.terms[0][0], 1),)) and x.terms[0][0] in self.quotients:
            # x // m // n is x // (m * n)
            forms += [(y, m * divisor) for y, m in self.quotients[x.terms[0][0]].forms]
        self.quotients[out] = Quotient(number, bits, divisor, tuple(forms))
        if self.steady.issuperset(t for t, _ in x.terms) and self.equals(number, bits, x):
            y, n = forms[-1]
            shared = f"{y} // {n}"
            self.quotients[shared] = Quotient(None, bits, n, tuple(forms))
            self.steady.add(shared)
            self.set(out, self.number(shared))

    def shift(self, y: str, bits: int) -> int | None:
        """The constant that a shift by ``y`` is by."""
        n = self.fixed_at(y, bits)
        return n if n is not None and 0 <= n < bits else None

    def divisor(self, name: str, y: str, bits: int) -> int | None:
        if name in ("shrsi", "shrui"):
            return None if (n := self.shift(y, bits)) is None else 1 << n
        if name in ("floordivsi", "divsi", "divui"):
            return n if (n := self.fixed_at(y, bits)) is not None and n > 0 else None
        return None

    def convert(self, op: Op, value: Value) -> None:
        """``op`` returns its first operand, perhaps at another width."""
        (source, *_), (target,) = op.types
        name, out = op.operands[0], op.results[0]
        bits, wide = int_range.width(source), int_range.width(target)
        if op.name.startswith("arith.") and bits is None and wide is not None:  # of an i1
            self.ranges[out] = (0, 1) if op.name == "arith.extui" else (-1, 0)
        elif bits is not None and wide is not None:
            self.ranges[out] = int_range.cast(op.name, bits, wide, self.exact(name, bits))
        if any(b is not None and b < 32 for b in (bits, wide)) or "i1" in (source, target):  # not equal modulo 2**32
            return self.lose(op, _roots(value)) if _roots(value) else None
        swizzle = _pointer_swizzle(source)
        # A pointer that loses its swizzle may apply it here.
        self.set(out, value if swizzle == _pointer_swizzle(target) else self.swizzled(value, swizzle))

    def on_block(self, address: Linear, block: int) -> bool:
        """Whether ``address`` is a multiple of ``block``."""
        parts = address.const, *(k for _, k in address.terms), self.aligned[address.root]
        return address.block == 1 and not any(k % block for k in parts)

    def swizzled(self, address: Value, swizzle: tuple[int, int]) -> Value:
        block, period = swizzle
        if not isinstance(address, Linear) or address.root is None or block <= address.block:
            return address
        return address if self.on_block(address, period) else replace(address, block=block)

    def moved_in(self, kind: str, address: Value, offset: Linear | None) -> Value:
        """``address`` moved by a coordinate's ``offset`` in the layout of the tensor type ``kind``."""
        block, period = _layout_swizzle(kind)
        moved = address.plus(offset) if isinstance(address, Linear) and offset is not None else None
        # A layout's swizzle applies to the offset: it leaves multiples of the period alone, wherever the tensor starts.
        if moved is not None and any(k % period for k in (offset.const, *(k for _, k in offset.terms))):
            moved = replace(moved, block=block) if self.on_block(address, block) else None
        return Lost(_roots(address)) if moved is None else moved

    def unrooted(self, op: Op, inputs: list[Value]) -> None:
        """An operation that takes no address."""
        if op.name == "cute_nvgpu.atom.set_value":
            if "tma_bar>" not in op.text and op.operands[0] in self.barriers:
                self.barriers[op.results[0]] = self.barriers[op.operands[0]]
        elif op.name == "nvvm.inline_ptx" and re.fullmatch(
            r"\s*mov\.[bus]32\s+\$0,\s*\$1;\s*", op.attribute("ptxCode")
        ):
            if op.types == (["i32"], ["i32"]):
                self.convert(op, inputs[0])

    def partition(self, op: Op, whole: Linear) -> None:
        """A thread's part of a tensor is inside the tensor if the thread is one of those that the copy or the MMA names,
        and whole tiles fill the tensor. CuTe rounds their number up, so otherwise a part may end past the tensor."""
        out, (_, kind, *_), (part,) = op.results[0], *op.types
        ends = _extent_of(kind), _extent_of(part)
        tiled = _tile(op)
        if (
            None not in ends
            and ends[0] >= ends[1]
            and _layout_swizzle(part)[0] == 1
            and tiled is not None
            and _inside(*tiled, _layout(kind)[0])
            and len(op.operands) == 3
        ):
            thread = self.leaf(op.operands[2], op.types[0][2])
            bounded = thread is not None and _tree(_quoted(op.types[0][2])) != _WIDE
            _, ((threads, _), _) = tiled
            last = math.prod(n for n, _ in _modes(threads, None)) - 1
            if bounded and int_range.within(self.bounds(thread), (0, last)):
                self.ranges[f"+{out}"] = 0, ends[0] - ends[1]
        self.set(out, self.moved_in(kind, whole, Linear(terms=((f"+{out}", 1),))))

    def lose(self, op: Op, roots: frozenset[str]) -> None:
        for name in op.results:
            self.set(name, Lost(roots))

    def unknown(self, op: Op) -> None:
        inputs = [self.number(name) for name in op.operands]
        for value in inputs:
            if _roots(value):
                self.use(op, value)
        if roots := _roots(*inputs):
            self.lose(op, roots)

    def index(self, op: Op) -> None:
        """A coordinate's index in a layout: linear in the coordinate, or, swizzled, only known to be in the layout."""
        out, (coordinate, kind) = op.results[0], op.types[0]
        layout, leaves = _layout(kind), self.leaves.get(op.operands[0], [])
        tree = _quoted(coordinate)
        if layout is None or tree is None:
            return
        if " o " not in kind and (index := _index(_tree(tree), *layout, 1, leaves)) is not None:
            return self.set(out, index)
        if (inside := self.inside(_tree(tree), *layout, iter(leaves))) is not None:
            most, grain = inside
            block, _ = _swizzles(_quoted(kind))
            self.ranges[out] = 0, (most // block + 1) * block - 1
            untouched = [1 << int(base) for base in re.findall(r"\bS<\d+,(\d+),-?\d+>", kind)]  # bits below a swizzle's
            self.divisible(out, min(grain, *untouched) if " o " in kind else grain)

    def inside(self, coordinate, shape, stride, leaves: Iterator[Value]) -> tuple[int, int] | None:
        """A bound of a coordinate's index in a static layout, and a power of two that divides it, or None if a mode may
        not hold the coordinate."""
        if isinstance(coordinate, tuple):
            if not isinstance(shape, tuple) or not isinstance(stride, tuple) or len(coordinate) != len(shape):
                return None
            parts = [self.inside(*mode, leaves) for mode in zip(coordinate, shape, stride, strict=True)]
            return None if None in parts else (sum(m for m, _ in parts), min((g for _, g in parts), default=1 << 32))
        value = Linear(coordinate) if isinstance(coordinate, int) else next(leaves, None)
        modes = list(_modes(shape, stride))
        if not isinstance(value, Linear) or coordinate == _WIDE:
            return None
        if any(type(n) is not int or type(d) is not int or d < 0 for n, d in modes):
            return None
        lo, hi = int_range.wrap(self.bounds(value), 32)
        if lo < 0 or hi >= math.prod(n for n, _ in modes):
            return None
        most, out, grain = 0, 1 << 32, self.grain(value)
        for n, d in modes:  # a digit in base n, times d
            most += min(hi, n - 1) * d
            if grain % n:  # else the digit is 0
                out = min(out, self.grain(Linear((grain if hi < n else math.gcd(grain, n)) * d)))
            grain = max(grain // n, 1) if n & (n - 1) == 0 else 1
            hi //= n
        return most, out

    def sum(self, op: Op, x: Value, y: Value, sign: int = 1) -> None:
        total = x.plus(y, sign) if isinstance(x, Linear) and isinstance(y, Linear) else None
        self.set(op.results[0], Lost(_roots(x, y)) if total is None and _roots(x, y) else total)

    def product(self, op: Op, x: Value, y: Value) -> None:
        if roots := _roots(x, y):
            return self.lose(op, roots)
        if not y.terms:
            self.set(op.results[0], Linear().plus(x, y.const))
        elif not x.terms:
            self.set(op.results[0], Linear().plus(y, x.const))

    def bits(self, op: Op, x: Value, y: Value, bits: int) -> None:
        """An address through the bit operations that build an MMA descriptor or a swizzle."""
        out, name = op.results[0], op.name
        roots, other = _roots(x, y), op.operands[1]
        if isinstance(y, Linear) and y.root is not None and name in ("arith.ori", "arith.xori"):
            x, y, other = y, x, op.operands[0]
        if isinstance(x, Lost) or isinstance(y, Lost) or y.root is not None:
            return self.lose(op, roots)
        if name in ("arith.shrsi", "arith.shrui"):
            if x.shift == 0 and (n := self.shift(other, bits)) is not None:
                dropped = 1 if self.on_block(x, 1 << n) else 1 << n  # the low bits, unless they are 0
                return self.set(out, replace(x, shift=n, block=max(x.block, dropped)))
            return self.lose(op, roots)
        constant = self.fixed_at(other, bits)
        if name == "arith.andi" and constant is not None:
            if constant >= (1 << 18 >> x.shift) - 1 and constant & (constant + 1) == 0:
                return self.set(out, x)  # an SMEM address has at most 18 bits
        if name == "arith.ori" and x.shift == 4 and constant is not None and constant % (1 << 14) == 0:
            return self.set(out, x)  # the descriptor's other fields
        if name == "arith.xori" and x.shift == 0:
            lo, hi = self.exact(other, bits)
            if lo >= 0:
                return self.set(out, replace(x, block=max(x.block, 1 << hi.bit_length())))
        self.lose(op, roots)

    def leaf(self, name: str, kind: str) -> Linear | None:
        """The only leaf of a CuTe tuple."""
        tree = _quoted(kind)
        if tree is None or isinstance(tree := _tree(tree), tuple):
            return None
        if isinstance(tree, int):
            return Linear(tree)
        leaves = self.leaves.get(name)
        if leaves is None:
            return value if isinstance(value := self.number(name), Linear) else None
        return leaves[0] if len(leaves) == 1 else None

    def components(self, op: Op, inputs: list[Value], roots: frozenset[str]) -> None:
        """A tuple's leaves, each a result of its own, or the tuple itself as another type."""
        leaves, out = self.leaves.get(op.operands[0]), op.results[0]
        kinds = op.types[1]
        dynamic = [r for r, t in zip(op.results, kinds, strict=True) if "?" in t or "cute." not in t]
        if len(op.results) == 1 and "cute." in kinds[0]:
            if leaves is not None:
                self.leaves[out] = leaves
            if leaves is not None and len(leaves) == 1:
                self.set(out, leaves[0])
            elif roots:
                self.set(out, inputs[0])
            elif leaves is None and (leaf := self.leaf(op.operands[0], op.types[0][0])) is not None:
                self.set(out, leaf)
        elif leaves is not None and len(dynamic) == len(leaves):
            for name, leaf in zip(dynamic, leaves, strict=True):
                self.leaves[name] = [leaf]
                self.set(name, leaf)
        elif roots:
            self.lose(op, roots)
        elif len(op.results) == 1 and (leaf := self.leaf(op.operands[0], op.types[0][0])) is not None:
            self.set(out, leaf)

    def offset(self, op: Op, coord: int = 1) -> Linear | None:
        """Byte offset that ``op``'s coordinate adds to its first operand."""
        kinds = op.types[0]
        layout, unit = _layout(kinds[0]), _element_bytes(kinds[0])
        coordinate = _quoted(kinds[coord])
        if layout is None or unit is None or coordinate is None:
            return None
        return _index(_tree(coordinate), *layout, unit, self.leaves.get(op.operands[coord], []))

    def instruction(self, op: Op, inputs: list[Value], roots: frozenset[str]) -> None:
        name = op.name
        if name == "cute_nvgpu.atom.set_value" and "tma_bar>" in op.text and isinstance(inputs[1], Linear):
            self.barriers[op.results[0]] = self.locate(inputs[1])
        elif name in ("cute.memref.load", "cute.memref.load_vec", "cute.memref.store") and not _roots(*inputs[1:]):
            kind = op.types[0][0]
            address = self.moved_in(kind, inputs[0], self.offset(op))
            touched = _type_bytes(op.types[1][0]) if name == "cute.memref.load_vec" else _element_bytes(kind)
            self.use(op, address, _WRITE if name == "cute.memref.store" else _READ, _last_byte(touched), kind)
        elif name == "llvm.load":
            self.use(op, inputs[0], _READ, _last_byte(_type_bytes(op.types[1][0])))
        elif name == "llvm.store" and not _roots(inputs[0]):
            self.use(op, inputs[1], _WRITE, _last_byte(_type_bytes(op.types[0][0])))
        elif name == "cute.copy" and not _roots(inputs[0], *inputs[3:]):
            atom, *tensors = op.types[0]
            for k, write in ((1, False), (2, True)):
                if _roots(inputs[k]):
                    if any(name in atom for name in _BULK_COPIES[write]):
                        access = "tma", write
                    elif write and atom.startswith("!cute_nvgpu.atom.simt_async_copy<") and ", gmem" in tensors[0]:
                        access = _CP_ASYNC
                    else:  # through registers
                        access = ("threads", write) if ", rmem" in tensors[2 - k] else None
                    kind = tensors[k - 1]
                    self.use(op, inputs[k], access, _extent_of(kind), kind, barrier=self.barriers.get(op.operands[0]))
        elif name == "cute.gemm" and not _roots(*inputs[:2], *inputs[4:]):
            for k in (2, 3):
                if _roots(inputs[k]):
                    kind = op.types[0][k]
                    self.use(op, inputs[k], _MMA, _extent_of(kind), kind, descriptor="smem_desc" in kind)
        elif name == "nvvm.tcgen05.mma":
            for value in filter(_roots, inputs):
                self.use(op, value, _MMA if _is_descriptor(value) else None, 0, descriptor=True)
        elif name in ("nvvm.inline_ptx", "llvm.inline_asm"):
            self.assembly(op, inputs)
        else:
            self.unknown(op)

    def assembly(self, op: Op, inputs: list[Value]) -> None:
        """Inline PTX: the instructions that take an address, after straight-line moves and additions of it."""
        statements = _statements(op)
        if statements is None:
            return self.unknown(op)
        first = len(op.results)
        registers = {f"${k}": value for k, value in enumerate(inputs, first) if _roots(value)}  # those with an address
        for statement in statements:
            taken = {r: registers[r] for r in _REGISTER.findall(statement) if r in registers}
            if not taken:
                continue
            parsed = _STATEMENT.fullmatch(statement)
            predicate, instruction, rest = parsed.groups() if parsed else (None, "", "")
            operands = _split(rest)
            if _MOVE.fullmatch(instruction) and _REGISTER.fullmatch(operands[0]):
                target = operands[0]
                sources = {r: taken[r] for r in _REGISTER.findall(", ".join(operands[1:])) if r in taken}
                moved = self.moved(instruction, operands[1:], sources) if sources else None
                if predicate and moved != registers.get(target, moved):  # it may still hold what it did
                    moved = Lost(_roots(*taken.values()))
                if moved is not None:
                    registers[target] = moved
                elif not predicate:
                    registers.pop(target, None)
                continue
            access, extent, descriptor = self.accessed(op, instruction, operands, taken)
            for value in taken.values():
                self.use(op, value, access, extent, descriptor=descriptor)
        for k, name in enumerate(op.results):
            self.set(name, registers.get(f"${k}"))

    @staticmethod
    def moved(instruction: str, sources: list[str], taken: dict[str, Value]) -> Value:
        """An address after ``mov d, a``, ``mov d, {a, high}`` (a descriptor's low word) or ``add d, a, constant``."""
        low, *other = sources
        packed = instruction.startswith("mov") and low.startswith("{") and low.endswith("}")
        if packed:
            low, *other = _split(low[1:-1])
        value = taken.get(low)
        if isinstance(value, Linear) and len(taken) == 1 and not taken.keys() & {*other}:
            if packed:
                return value if len(other) == 1 and _is_descriptor(value) else Lost(_roots(value))
            if instruction.startswith("mov") and not other:
                return value
            if len(other) == 1 and re.fullmatch(r"0x[\da-fA-F]+|0|[1-9]\d*", other[0]):
                return value.plus(Linear(int(other[0], 0))) or Lost(_roots(value))
        return Lost(_roots(*taken.values()))

    def accessed(
        self, op: Op, instruction: str, operands: list[str], taken: dict[str, Value]
    ) -> tuple[tuple[str, bool] | None, int | None, bool]:
        """How an instruction accesses the addresses it takes, if every one is an operand that it accesses so; how far
        past them, and whether they are in descriptors."""
        unknown = None, None, False
        if instruction.startswith("tcgen05.mma."):
            known = all(r in operands[1:] and _is_descriptor(value) for r, value in taken.items())
            return (_MMA, 0, True) if known else unknown
        if len(taken) != 1:
            return unknown
        (register,) = taken
        text = ", ".join(operands)
        named = [r for r in _REGISTER.findall(text) if r == register]
        for pattern, k, access, size in _ASM_ACCESS:
            if (match := pattern.fullmatch(instruction)) is None:
                continue
            if len(named) != 1 or [x.strip() for x in re.findall(r"\[(.*?)\]", text)[k : k + 1]] != named:
                return unknown
            if size is None:
                size = int(match[1] or 1) * int(match[2]) // 8
            elif size == 2:  # a copy's own operand
                size = self.amount(op, operands[size]) if len(operands) > size else None
            return access, _last_byte(size), False
        return unknown

    def amount(self, op: Op, operand: str) -> int | None:
        """The most that an operand of inline PTX can be."""
        if re.fullmatch(r"\d+", operand):
            return int(operand)
        found = re.fullmatch(r"\$(\d+)", operand)
        k = int(found[1]) - len(op.results) if found else -1
        if k < 0 or (bits := int_range.width(op.types[0][k])) is None:
            return None
        lo, hi = self.exact(op.operands[k], bits)
        return hi if lo > 0 else None


def _statements(op: Op) -> list[str] | None:
    """The statements of inline PTX that runs from top to bottom and numbers its results, then its operands; else None."""
    text = op.attribute("ptxCode") or op.attribute("asm_string") or ""
    code = re.sub(r"\\([\dA-Fa-f]{2}|.)", lambda m: chr(int(m[1], 16)) if len(m[1]) == 2 else m[1], text)
    code = re.sub(r"/\*.*?\*/|//[^\n]*", " ", code, flags=re.DOTALL)
    if op.name == "nvvm.inline_ptx":  # no operand that is also written, and no predicate
        segments = re.search(r"operandSegmentSizes = array<i32: (\d+), 0, 0>", op.text)
        plain = segments is not None and int(segments[1]) == len(op.operands)
    else:
        constraints = [c for c in (op.attribute("constraints") or "").split(",") if not c.startswith("~")]
        shape = ["="] * len(op.results) + [""] * len(op.operands)
        plain = len(constraints) == len(shape) and all(
            re.fullmatch(rf"{prefix}[a-z]", c) for prefix, c in zip(shape, constraints, strict=True)
        )
    names = {int(n) for n in re.findall(r"(?<![\w$%])\$(\d+)(?![\w$%])", code)}
    if (
        not plain
        or '"' in code
        or code.count("$") != len(re.findall(r"(?<![\w$%])\$\d+(?![\w$%])", code))
        or max(names, default=-1) >= len(op.results) + len(op.operands)
        or re.search(r"\b(bra|brx|call|jmp|jmpx|ret|exit)\b", code)
    ):
        return None
    statements = [re.sub(r"^[\s{}]+", "", statement).rstrip() for statement in code.split(";")]
    declared = [
        name
        for statement in statements
        if statement.startswith(".reg")
        for name in _split(re.sub(r"^\.reg(\s*\.\w+)+", "", statement))
    ]
    return None if len(declared) != len(set(declared)) else statements  # a scope of its own hides the outer name


def _summed(begin: Range, step: Range, trips: int) -> Range:
    """Range of a value that ``trips`` steps or fewer move from ``begin``."""
    return begin[0] + trips * min(step[0], 0), begin[1] + trips * max(step[1], 0)


def _is_descriptor(value: Value) -> bool:
    return isinstance(value, Linear) and value.shift == 4


def _roots(*values: Value) -> frozenset[str]:
    out: set[str] = set()
    for value in values:
        out |= value.roots if isinstance(value, Lost) else {value.root} - {None}
    return frozenset(out)


def _difference(x: Linear, y: Linear) -> Linear | None:
    """``x - y`` for two addresses in one buffer, in bytes."""
    if (x.root, x.shift, x.block) != (y.root, y.shift, y.block):
        return None
    return Linear(x.const, x.terms).plus(Linear(y.const, y.terms), -1)


def _quoted(kind: str) -> str | None:
    found = re.findall(r'"([^"]*)"', kind)
    return found[-1] if found else None


def _tree(text: str):
    """A CuTe tuple such as ``((8,_),?{div=2})``: ints, None for ``_``, and ``_WIDE`` or ``"?"``."""
    text = text.strip()
    if text.startswith("(") and text.endswith(")"):
        return tuple(_tree(part) for part in _split(text[1:-1]))
    if text == "_":
        return None
    if re.fullmatch(r"-?\d+", text):
        return int(text)
    return _WIDE if text.startswith(_WIDE) else "?"


def _element_bytes(kind: str) -> int | None:
    if "smem_desc_view" in kind:
        return _DESCRIPTOR_BYTES
    found = re.match(r"!cute\.(?:memref|ptr)<(\w+), smem", kind)
    return found and _ELEMENT_BYTES.get(found[1].removeprefix("u"))


def _type_bytes(kind: str) -> int | None:
    """Bytes of a scalar or a vector in registers."""
    found = re.fullmatch(r"(?:vector<(\d+)x)?(\w+)>?", kind)
    size = found and _ELEMENT_BYTES.get(found[2])
    return size and size * int(found[1] or 1)


def _last_byte(size: int | None) -> int | None:
    return None if size is None else size - 1


def _swizzles(text: str, unit: int = 1) -> tuple[int, int]:
    """The aligned bytes that the swizzles in ``text`` move an address within, and an alignment they leave alone."""
    block = period = 1
    for bits, base, shift in re.findall(r"\bS<(\d+),(\d+),(-?\d+)>", text):
        bits, base, shift = int(bits), int(base), int(shift)
        if bits:
            block = max(block, unit << base + bits + max(0, -shift))
            period = max(period, unit << base + bits + abs(shift))
    return block, period


def _pointer_swizzle(kind: str) -> tuple[int, int]:
    """The swizzle of a pointer, of byte addresses, applied where it is dereferenced."""
    return _swizzles(re.sub('"[^"]*"', "", kind))


def _layout_swizzle(kind: str) -> tuple[int, int]:
    """The swizzle of a tensor's layout, of elements, applied to its coordinates."""
    return _swizzles(_quoted(kind) or "", _element_bytes(kind) or 1)


def _tile(op: Op) -> tuple[list[list[tuple]], tuple] | None:
    """The tile that a tiled copy or an MMA partitions a tensor by, and where the threads' or CTAs' values are in it. The
    tile has the ``(size, stride)`` pairs of the coordinates it takes in each mode of the tensor. The values have a layout
    over ``(thread, value)`` into the tile, whose first coordinate runs fastest."""
    tiler = op.types[0][0]
    if op.name == "cute.tiled.mma.partition":  # one atom, whose values are in their own order
        found = re.search(
            r"\bmma<(\d+)x(\d+)x(\d+), num_cta = \d+.*"
            r'atom_layout_MNK = <"\(1,1,1\):\(0,0,0\)">, permutation_MNK = <"\[_;_;_\]">',
            tiler,
        )
        if found is None:
            return None
        m, n, k = map(int, found.groups())
        side, sizes = {"0": ("a", (m, k)), "1": ("b", (n, k)), "2": ("c", (m, n))}.get(
            op.attribute("operand_id"), ("", ())
        )
        tile = [[(size, 1)] for size in sizes]
    else:
        side = {"cute.tiled.copy.partition_S": "src", "cute.tiled.copy.partition_D": "dst"}.get(op.name)
        found = re.search(r'tiler_mn = <"\[([^"]*)\]">', tiler)
        modes = [mode.split(":") for mode in found[1].split(";")] if found else []
        if any(len(mode) != 2 for mode in modes):
            return None
        tile = [list(_modes(_tree(shape), _tree(stride))) for shape, stride in modes]
        if any(n == 1 and d != 0 for mode in tile for n, d in mode):
            return None  # threads past the tile's end move by ``d``, and the layout below says they do not move
    # Not ``layout_copy_tv``, the layout asked for: an atom with more threads or values than that has a larger one.
    values = _layout(kernel_ir.tiled_layout(tiler, side) or "") if side else None
    return (tile, values) if tile and values else None


def _inside(tile: list[list[tuple]], values: tuple, shape) -> bool:
    """Whether every value of every thread is inside a tensor of ``shape``, in each of the copies of ``tile`` that cover it.

    CuTe splits a coordinate over modes and multiplies each part by the stride of its mode. So parts that add up past a
    mode do not carry into the next, and every mode is bounded by itself, also one inside a mode of the tensor."""
    shape = shape if isinstance(shape, tuple) else (shape,)
    values = list(_modes(*values))
    if len(tile) > len(shape) or not _static(values):
        return False
    taken = []  # how many coordinates the tile takes, for each mode of the tensor that each of its own modes is split over
    for pairs, mode in zip(tile, shape, strict=False):  # the tile has one element in the tensor's other modes
        sizes = [n for n, _ in _modes(mode, None)]
        if not _static([*pairs, *((n, 0) for n in sizes)]):
            return False
        split = [_split_over(n, d, sizes) for n, d in pairs]
        if None in split or not all(_fills(parts, size) for size, *parts in zip(sizes, *split, strict=True)):
            return False
        taken += [n for parts in split for n, _ in parts]
    split = [_split_over(n, d, taken) for n, d in values]
    return None not in split and all(
        sum((n - 1) * d for n, d in parts) < size for size, *parts in zip(taken, *split, strict=True)
    )


def _static(pairs: list[tuple]) -> bool:
    return all(type(n) is int and type(d) is int and n > 0 and d >= 0 for n, d in pairs)


def _split_over(n: int, d: int, sizes: list[int]) -> list[tuple[int, int]] | None:
    """``n`` steps of ``d`` over modes of ``sizes``, as CuTe composes them: the steps in each mode. None if a mode does not
    divide them exactly, or if they go on past the last mode."""
    out = [(1, 0)] * len(sizes)
    for i, size in enumerate(sizes):
        if (n - 1) * d < size:
            out[i] = n, d
            return out
        if d % size == 0:
            d //= size
        elif size % d == 0 and n % (size // d) == 0:
            out[i] = size // d, d
            n, d = n // (size // d), 1
        else:
            return None
    return None


def _fills(taken: list[tuple[int, int]], size: int) -> bool:
    """Whether copies of the ``taken`` coordinates of a tile fill a mode of ``size`` and end where it does."""
    span = 1  # how many coordinates the tile takes so far, with the copies that fill its gaps
    for d, n in sorted((d, n) for n, d in taken if n != 1):
        if d == 0 or d % span:
            return False
        span = d * n
    return size % span == 0


def _layout(kind: str) -> tuple | None:
    """``(shape, stride)`` of a tensor type."""
    text = _quoted(kind)
    if text is None or "@" in text:
        return None
    *composed, text = text.split(" o ")
    if composed and composed[-1] != "0":
        return None
    parts = text.split(":")
    if len(parts) != 2:
        return None
    return _tree(parts[0]), _tree(parts[1])


def _modes(shape, stride) -> Iterator[tuple]:
    if isinstance(shape, tuple):
        strides = stride if isinstance(stride, tuple) else (None,) * len(shape)
        for n, d in zip(shape, strides, strict=True):
            yield from _modes(n, d)
    else:
        yield shape, stride


def _extent_of(kind: str) -> int | None:
    """Bytes from a tensor's first element to its last byte; None if its type does not say."""
    layout, unit = _layout(kind), _element_bytes(kind)
    extent = None if layout is None or unit is None else _extent(*layout, unit)
    if extent is None:
        return None
    block, _ = _layout_swizzle(kind)
    return extent + unit - 1 if block == 1 else (extent // block + 1) * block - 1


def _extent(shape, stride, unit: int) -> int | None:
    total = 0
    for n, d in _modes(shape, stride):
        if n == 1:
            continue
        if type(n) is not int or type(d) is not int or d < 0:
            return None
        total += (n - 1) * d * unit
    return total


def _index(coordinate, shape, stride, unit: int, leaves: list[Value]) -> Linear | None:
    """Byte offset of a coordinate; ``leaves`` are its dynamic parts, in order."""
    dynamic = iter(leaves)
    index = _mode_index(coordinate, shape, stride, unit, dynamic)
    return index if next(dynamic, None) is None else None


def _mode_index(coordinate, shape, stride, unit: int, leaves: Iterator[Value]) -> Linear | None:
    if coordinate is None:
        return Linear()
    if isinstance(coordinate, tuple):
        if not isinstance(shape, tuple) or not isinstance(stride, tuple) or len(coordinate) != len(shape):
            return None
        total = Linear()
        for c, n, d in zip(coordinate, shape, stride, strict=True):
            part = _mode_index(c, n, d, unit, leaves)
            if part is None or (total := total.plus(part)) is None:
                return None
        return total
    value = Linear(coordinate) if isinstance(coordinate, int) else next(leaves, None)
    if not isinstance(value, Linear) or value == Linear():
        return value if isinstance(value, Linear) else None
    *inner, (_, last) = _modes(shape, stride)
    if any(type(n) is not int or type(d) is not int for n, d in inner) or type(last) is not int:
        return None
    inner = [(n, d) for n, d in inner if n != 1]
    if not inner:
        return Linear().plus(value, last * unit)
    rest, _ = int_range.wrap((value.const, value.const), 32)
    if value.terms or rest < 0 or coordinate == _WIDE:
        return None  # one number over several modes: not linear in it
    total = 0
    for n, d in inner:
        rest, digit = divmod(rest, n)
        total += digit * d
    return Linear((total + rest * last) * unit)


# Results


@dataclass
class RawUses:
    """Every use of each buffer's address in a finished kernel."""

    sites: dict[str, list[Site]]  # by buffer
    aligned: dict[str, int]  # each buffer's alignment, in bytes
    indices: dict[ValueRef, str]  # the value each stage index is
    marks: dict[int, Op]

    def position(self, place: Place) -> float:
        """``place``, comparable with an operation's position."""
        op = self.marks[place.mark]
        return _last(op) + 0.5 if place.region is None else self.region(place)[0]

    def block(self, place: Place) -> Block:
        op = self.marks[place.mark]
        return op.block if place.region is None else op.regions[place.region]

    def runs_once_in(self, site: Site, place: Place) -> bool:
        """Whether ``site`` is in the block of ``place`` or under branches in it, not in a loop."""
        block, home = site.op.block, self.block(place)
        while block is not home:
            if block.parent is None or block.parent.name != "scf.if":
                return False
            block = block.parent.block
        return True

    def region(self, place: Place) -> tuple[float, float]:
        """Where the region that holds ``place`` starts and ends."""
        if not (block := self.block(place)).ops:
            at = self.marks[place.mark].position + 0.5
            return at, at
        return block.ops[0].position - 0.5, _last(block.ops[-1]) + 0.5

    def holders(self, site: Site, held: list[tuple], stride: int | None, size: int | None) -> list:
        """The handles of ``held``, pairs of a handle and its stage's index, that between them hold the stage ``site``
        addresses in a buffer whose stages have ``size`` bytes, ``stride`` apart; none if that is not shown."""
        address = site.address
        if address is None or site.extent is None or stride is None or size is None:
            return []
        if any(n % address.block for n in (stride, size, self.aligned[address.root])):
            return []
        return self._holders(address, held, stride, size, site.extent)

    def completes(self, site: Site, handle, channel: str) -> bool:
        """Whether a TMA fill completes on the FULL barrier of ``handle``'s stage of ``channel``."""
        bar = site.barrier
        if bar is None or (bar.root, bar.shift, bar.block) != (f"full {channel}", 0, 1):
            return False
        return bool(self._holders(bar, [(handle, handle.index)], _BARRIER_BYTES, _BARRIER_BYTES, _BARRIER_BYTES - 1))

    def _holders(self, address: Address, held: list[tuple], stride: int, size: int, extent: int) -> list:
        """A handle for each case of ``address``, or none if a case has none."""
        found = []
        for ranges in address.cases:
            handle = next((h for h, index in held if self._selects(ranges, h, index, stride, size, extent)), None)
            if handle is None:
                return []
            found.append(handle)
        return list(dict.fromkeys(found))

    def _selects(self, ranges: dict, handle, index: int | ValueRef | None, stride: int, size: int, extent: int) -> bool:
        """Whether an access is within ``handle``'s stage from its first byte to its last."""
        start = 0
        name = self.indices.get(index) if isinstance(index, ValueRef) else None
        slot = handle.slot if handle.slot is not None else index
        if type(slot) is int and 0 <= slot < handle.chan.n:
            inside, start = ranges[None], slot * stride
        elif handle.chan.n == 1:  # its index is 0
            inside = next((span for key, span in ranges.items() if key is not None and key[0] == name), ranges[None])
        else:
            inside = ranges.get((name, stride), UNBOUNDED)
        return start <= inside[0] and inside[1] + extent < start + size


def scan(kernel) -> RawUses | None:
    """The uses of every SMEM buffer of ``kernel``, or None if its IR was not kept or cannot be read."""
    if getattr(kernel, "_ws_ir", None) is None:
        return None
    try:
        function, marks = parse(kernel._ws_ir.text)
        return _scan(kernel, function, marks)
    except (ParseError, LookupError, ValueError):
        return None


def _scan(kernel, function: Op, marks: dict[int, Op]) -> RawUses:
    def value(ref: ValueRef) -> str:
        op = marks[ref.mark]
        return op.results[ref.number] if ref.region is None else op.regions[ref.region].args[ref.number]

    roots = {value(ref): " ".join(key) if key[0] == "full" else key[1] for key, ref in kernel._ws_ir_values.items()}
    events = [ev for role in kernel._ws_role_events for ev in role.events]
    places = {ev.place for ev in events} | {p for role in kernel._ws_role_events for p in role.span}
    if any(p is None or p.mark not in marks for p in places):
        raise ParseError("an event has no place in the IR")
    refs = {ev.data["handle"].index for ev in events if ev.kind == "open"}
    refs |= {ev.data["index"] for ev in events if ev.kind == "op"}
    indices = {ref: value(ref) for ref in refs if isinstance(ref, ValueRef)}
    aligned = {}
    for key, ref in kernel._ws_ir_values.items():
        found = re.search(r"smem, align<(\d+)>", marks[ref.mark].types[1][ref.number])
        aligned[key[1]] = int(found[1]) if found and key[0] == "smem" else 1
    # ``launch_config`` launches one row of threads, in clusters of the declared size.
    sizes = {"tid.x": kernel.num_threads, "tid.y": 1, "tid.z": 1, "laneid": 32, "cluster.ctarank": kernel.cluster.size}
    (body,) = function.regions
    lost: dict[str, frozenset[str]] = {}
    carried: dict[str, Range] = {}
    narrowed = 0
    while True:
        # First until no loop carries an address to a value not known to hold one: ``lost`` only grows. Then twice more
        # for the ranges of what loops carry, which start unknown and so hold after any number of passes.
        run = _Scan(roots, set(indices.values()), aligned, sizes, lost, carried)
        run.block(body)
        if run.lost != lost:
            lost = run.lost
        elif narrowed < 2 and run.trips != carried:
            carried, narrowed = run.trips, narrowed + 1
        else:
            break
    return RawUses(run.sites, aligned, indices, marks)


def _last(op: Op) -> int:
    """Position of the last operation nested in ``op``."""
    while inner := [region for region in op.regions if region.ops]:
        op = inner[-1].ops[-1]
    return op.position
