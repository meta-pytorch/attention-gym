"""What a traced kernel does with its whole-buffer tensors, read off its IR.

``self.buffer(name)`` hands out a tensor over every stage of a buffer, and its accesses leave no trace event.
``scan(kernel)`` follows each buffer's address through the kernel's IR (``kernel_ir.py``) to every instruction that
takes it and reports what the instruction does and which stage the address selects. ``certify`` places an access
whose stage a held handle selects among that handle's accesses, where Lean checks it like an annotated one, and keeps
the ``raw_buffer`` premise for the rest.

Everything unknown fails closed: an operation outside the tables below is a use that proves nothing, and so is an
address it returns. An address is the buffer's first byte plus a constant plus terms ``coefficient * value``. It is in
stage ``i`` when it holds ``i * stride`` and every other part is smaller than a stage: a coordinate inside the stage,
which is assumed in range, as it is when it indexes a handle's view.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterator
from dataclasses import dataclass, field, replace

from attn_gym.warpdrive.kernel_ir import MARK, Place, ValueRef

# The IR, parsed

_OP = re.compile(r'(?:(%[^"]*?) = )?"([\w.$-]+)"\(([^()]*)\)(.*)$')
_ELEMENT_BYTES = {"i8": 1, "bf16": 2, "f16": 2, "i16": 2, "f32": 4, "i32": 4, "f64": 8, "i64": 8}
_DESCRIPTOR_BYTES = 16  # an MMA's SMEM descriptor counts addresses in these
_BARRIER_BYTES = 8


@dataclass(eq=False)
class Block:
    args: list[str]
    parent: Op | None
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
            block.args = re.findall(r"(%\w+): ", line)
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
        """Sum; None if both are addresses."""
        if other.root is not None:
            if self.root is not None or scale != 1:
                return None
            return other.plus(self)
        scale <<= self.shift
        terms = dict(self.terms)
        for name, k in other.terms:
            terms[name] = terms.get(name, 0) + k * scale
        return replace(
            self, const=self.const + other.const * scale, terms=tuple((name, k) for name, k in terms.items() if k)
        )


@dataclass(frozen=True)
class Lost:
    """An address over one of ``roots`` that the scan could not follow."""

    roots: frozenset[str]


Value = Linear | Lost


@dataclass(frozen=True)
class Site:
    """An instruction that takes an address over a buffer. ``access`` is ``(agent, write)``; None is unknown."""

    op: Op
    access: tuple[str, bool] | None
    address: Linear | None
    extent: int | None = 0  # bytes past the address that the operand's layout covers; None if unknown
    barrier: Linear | None = None  # where a TMA fill completes


# Operations that return their first operand's address, or number, unchanged.
_SAME = {
    *("arith.extsi", "arith.extui", "arith.trunci", "arith.index_cast", "builtin.unrealized_conversion_cast"),
    *("cute.assume", "cute.get_iter", "cute.ptrtoint", "cute.inttoptr", "cute.recast_iter", "cute.make_view"),
    *("cute.group_modes", "cute.coalesce", "cute.composition", "cute.logical_divide", "cute.zipped_divide"),
    *("llvm.inttoptr", "llvm.ptrtoint", "llvm.addrspacecast", "cute_nvgpu.arch.make_warp_uniform"),
}
# Operations whose result says nothing about where the operand points.
_FACTS = {"cute.get_layout", "cute.get_shape", "cute.get_stride", "cute.size", "cute.cosize", "arith.cmpi", "cute.rank"}
# A thread's part of a tile: an unknown coordinate inside it.
_PARTITIONS = {
    "cute.tiled.copy.partition_D",
    "cute.tiled.copy.partition_S",
    "cute.tiled.mma.partition",
    "cute.partition",
}

_READ, _WRITE, _MMA = ("threads", False), ("threads", True), ("umma", False)
_BULK_COPIES = ("atom.tma_store", "atom.bulk_copy_s2g"), ("atom.tma_load", "atom.bulk_copy_g2s")  # out of SMEM, into it
_ASM_ACCESS = (
    (re.compile(r"ld\.shared\b|ldmatrix\."), 0, _READ),
    (re.compile(r"st\.shared\b|stmatrix\."), 0, _WRITE),
    # Bulk copies out of this CTA's SMEM. Copies into it complete elsewhere: unknown.
    (
        re.compile(r"cp\.async\.bulk\.(global|shared::cluster)\.shared|cp\.reduce\.async\.bulk\.global\.shared"),
        1,
        ("tma", False),
    ),
)


class _Scan:
    """One pass over a function in program order: every value as a ``Linear``, a ``Lost`` address, or, absent here, a
    number of its own."""

    def __init__(self, roots: dict[str, str], indices: set[str]):
        self.values: dict[str, Value] = {name: Linear(root=root) for name, root in roots.items()}
        self.fixed = {*roots, *indices}  # a stage index is a value of its own, however it is computed
        self.leaves: dict[str, list[Linear]] = {}  # dynamic leaves of a CuTe tuple
        self.masks: dict[str, int] = {}  # values in [0, mask]
        self.barriers: dict[str, Linear] = {}  # by the TMA atom that completes there
        self.steps: dict[str, list[Linear]] = {}  # what a value a loop carries starts as, and adds on each trip
        self.either: dict[str, list[Linear]] = {}  # what a value is on each branch
        self.quotients: dict[str, tuple[Linear, int]] = {}  # number, constant divisor
        self.limits: dict[str, float] = {}  # the largest value, where the operation that makes it says
        self.broken: set[str] = set()  # carried values that do not keep their address
        self.sites: dict[str, list[Site]] = {}

    def number(self, name: str) -> Value:
        return self.values.get(name) or Linear(terms=((name, 1),))

    def set(self, name: str, value: Value | None) -> None:
        if name not in self.fixed and value is not None:
            self.values[name] = value

    def use(self, op: Op, value: Value, access=None, extent: int | None = 0, barrier=None) -> None:
        linear = value if isinstance(value, Linear) else None
        for root in _roots(value):
            self.sites.setdefault(root, []).append(Site(op, access, linear, extent, barrier))

    # Regions

    def block(self, block: Block) -> None:
        for op in block.ops:
            if op.name in ("scf.yield", "scf.condition"):
                continue  # what they pass on, their loop or branch binds
            if op.name == "scf.while":
                before, after = op.regions
                self.enter(before.args, op.operands)
                self.block(before)
                passed = before.ops[-1].operands[1:]
                self.enter(after.args, passed, carried=False)
                self.block(after)
                self.close(before.args, op.operands, after.ops[-1].operands)
                self.enter(op.results, passed, carried=False)
            elif op.name == "scf.for":
                (body,) = op.regions
                self.enter(body.args[1:], op.operands[3:])
                self.block(body)
                self.close(body.args[1:], op.operands[3:], body.ops[-1].operands)
                self.enter(op.results, body.args[1:], carried=False)
            elif op.name == "scf.if":
                for region in op.regions:
                    self.block(region)
                if op.results:
                    self.join(op.results, *(region.ops[-1].operands for region in op.regions))
            elif op.regions:
                raise ParseError(f"{op.name} has regions")
            else:
                self.op(op)

    def enter(self, args: list[str], values: list[str], carried: bool = True) -> None:
        """Bind region arguments or results. A ``carried`` one also holds what later trips add."""
        for arg, name in zip(args, values, strict=True):
            value = self.number(name)
            if name in self.leaves:
                self.leaves[arg] = self.leaves[name]
            if carried and isinstance(value, Linear):
                if value.root is None:  # a number of its own
                    self.steps[arg] = [value]
                    continue
                value = Lost(frozenset([value.root])) if arg in self.broken else value.plus(self.number(f"+{arg}"))
            self.set(arg, value)

    def close(self, args: list[str], first: list[str], again: list[str]) -> None:
        for arg, start, name in zip(args, first, again, strict=True):
            held, value = self.values.get(arg), self.number(name)
            if arg in self.fixed:
                continue
            if held is None:  # it entered as a number
                if _roots(value):
                    raise ParseError(f"{arg} enters a loop as a number and carries an address")
                self.steps[arg].append(value.plus(Linear(terms=((arg, 1),)), -1))
                continue
            step = isinstance(held, Linear) and isinstance(value, Linear) and _difference(value, held)
            if not isinstance(step, Linear):
                self.broken.add(arg)
            else:
                self.steps.setdefault(f"+{arg}", []).append(step)

    def join(self, results: list[str], left: list[str], right: list[str]) -> None:
        for name, x, y in zip(results, left, right, strict=True):
            a, b = self.number(x), self.number(y)
            if a == b:
                self.set(name, a)
            elif not (roots := _roots(a, b)):
                self.either[name] = [a, b]
            elif isinstance(a, Linear) and isinstance(b, Linear) and _difference(a, b) is not None:
                self.either[f"+{name}"] = [Linear(a.const, a.terms), Linear(b.const, b.terms)]
                self.set(name, replace(a, const=0, terms=((f"+{name}", 1),)))
            else:
                self.set(name, Lost(roots))

    # Operations

    def op(self, op: Op) -> None:
        inputs = [self.number(name) for name in op.operands]
        roots = _roots(*inputs)
        name = op.name
        if name == "arith.constant":
            if (value := re.match(r"-?\d+$", op.attribute("value") or "")) is not None:
                self.set(op.results[0], Linear(int(value[0])))
        elif name in _FACTS:
            pass
        elif name in ("arith.addi", "arith.subi"):
            self.sum(op, inputs[0], inputs[1], 1 if name == "arith.addi" else -1)
        elif name in ("arith.muli", "arith.shli"):
            self.product(op, *inputs, shift=name == "arith.shli")
        elif name in ("arith.shrsi", "arith.shrui", "arith.andi", "arith.ori", "arith.xori") and op.types[0][0] != "i1":
            self.bits(op, *inputs)
        elif name in ("arith.divsi", "arith.divui", "arith.floordivsi") and not roots:
            if not inputs[1].terms and inputs[1].const > 0:
                self.quotients[op.results[0]] = inputs[0], inputs[1].const
        elif name == "arith.select":
            self.join(op.results, [op.operands[1]], [op.operands[2]])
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
        elif name in _SAME and not _roots(*inputs[1:]):
            self.set(op.results[0], inputs[0])
        elif not roots:
            if name == "cute_nvgpu.atom.set_value" and op.operands[0] in self.barriers:
                self.barriers[op.results[0]] = self.barriers[op.operands[0]]
        elif name in _PARTITIONS and not _roots(inputs[0], *inputs[2:]) and isinstance(inputs[1], Linear):
            self.set(op.results[0], inputs[1].plus(self.number(op.results[0])))
            whole, part = _extent_of(op.types[0][1]), _extent_of(op.types[1][0])
            self.limits[op.results[0]] = math.inf if whole is None or part is None else whole - part
        elif name == "cute.mma.make_fragment":
            self.set(op.results[0], inputs[1])
        elif name == "cute_nvgpu.atom.tma_partition":
            self.set(op.results[0], inputs[3])
            if _roots(*inputs[:3], *inputs[4:]):
                self.unknown(op)
        elif name == "cute.add_offset" and not _roots(inputs[1]):
            offset = self.leaf(op.operands[1], op.types[0][1])
            self.move(op, inputs[0], offset, _element_bytes(op.types[0][0]))
        elif name == "cute.slice" and not _roots(inputs[1]):
            self.move(op, inputs[0], self.offset(op, 0), 1)
        else:
            self.instruction(op, inputs, roots)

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
        layout, index = _layout(kind), None
        if layout is not None and " o " not in kind:
            index = _index(_tree(_quoted(coordinate)), *layout, 1, iter(self.leaves.get(op.operands[0], [])))
        if index is None:
            extent = None if layout is None else _extent(*layout, 1)
            self.limits[out] = math.inf if extent is None else extent
        self.set(out, index)

    def sum(self, op: Op, x: Value, y: Value, sign: int = 1) -> None:
        total = x.plus(y, sign) if isinstance(x, Linear) and isinstance(y, Linear) else None
        self.set(op.results[0], Lost(_roots(x, y)) if total is None and _roots(x, y) else total)

    def product(self, op: Op, x: Value, y: Value, shift: bool = False) -> None:
        if roots := _roots(x, y):
            return self.lose(op, roots)
        if not y.terms and (not shift or 0 <= y.const < 64):
            self.set(op.results[0], Linear().plus(x, 1 << y.const if shift else y.const))
        elif not x.terms and not shift:
            self.set(op.results[0], Linear().plus(y, x.const))

    def bits(self, op: Op, x: Value, y: Value) -> None:
        """An address through the bit operations that build an MMA descriptor or a swizzle."""
        out, name = op.results[0], op.name
        constant = isinstance(y, Linear) and y.root is None and not y.terms
        if name == "arith.andi" and constant and y.const >= 0:
            self.masks[out] = y.const
        roots = _roots(x, y)
        if not roots and name in ("arith.shrsi", "arith.shrui") and constant and 0 <= y.const < 64:
            self.quotients[out] = x, 1 << y.const
        if not roots:
            return
        if isinstance(x, Lost) or isinstance(y, Lost):
            return self.lose(op, roots)
        if y.root is not None and name in ("arith.ori", "arith.xori"):
            x, y, constant = y, x, not x.terms and x.root is None
        if name in ("arith.shrsi", "arith.shrui") and constant and x.shift == 0:
            return self.set(out, replace(x, shift=y.const))
        if name == "arith.andi" and constant and y.const & (y.const + 1) == 0 and (y.const + 1) << x.shift >= 1 << 18:
            return self.set(out, x)  # an SMEM address has at most 18 bits
        if name == "arith.ori" and x.shift == 4 and constant and y.const % (1 << 14) == 0:
            return self.set(out, x)  # the descriptor's other fields
        if name == "arith.xori" and x.shift == 0 and (mask := y.const if constant else self.mask(y)) is not None:
            return self.set(out, replace(x, block=max(x.block, 1 << mask.bit_length())))
        self.lose(op, roots)

    def mask(self, value: Linear) -> int | None:
        if value.root is None and value.const == 0 and len(value.terms) == 1 and value.terms[0][1] == 1:
            return self.masks.get(value.terms[0][0])
        return None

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
        """A tuple's leaves, each a result of its own."""
        leaves = self.leaves.get(op.operands[0])
        kinds = op.types[1]
        dynamic = [r for r, t in zip(op.results, kinds, strict=True) if "?" in t or "cute." not in t]
        if leaves is not None and (len(op.results) == 1 or len(dynamic) == len(leaves)):
            if len(op.results) == 1 and "cute." in kinds[0]:
                self.leaves[op.results[0]] = leaves
            for name, leaf in zip(dynamic, leaves):
                self.leaves[name] = self.leaves.get(name, [leaf])
                self.set(name, leaf)
        elif roots:
            self.lose(op, roots)
        elif len(op.results) == 1 and (leaf := self.leaf(op.operands[0], op.types[0][0])) is not None:
            self.set(op.results[0], leaf)

    def offset(self, op: Op, tensor: int) -> Linear | None:
        """Byte offset that ``op``'s coordinate, its next operand, adds to its operand ``tensor``."""
        kinds = op.types[0]
        layout, unit = _layout(kinds[tensor]), _element_bytes(kinds[tensor])
        coordinate = _quoted(kinds[tensor + 1])
        if layout is None or unit is None or coordinate is None:
            return None
        leaves = iter(self.leaves.get(op.operands[tensor + 1], []))
        return _index(_tree(coordinate), *layout, unit, leaves)

    def move(self, op: Op, address: Value, offset: Linear | None, scale: int | None) -> None:
        moved = None
        if isinstance(address, Linear) and offset is not None and scale is not None:
            moved = address.plus(offset, scale)
        self.set(op.results[0], Lost(_roots(address)) if moved is None else moved)

    def instruction(self, op: Op, inputs: list[Value], roots: frozenset[str]) -> None:
        name = op.name
        if name == "cute_nvgpu.atom.set_value" and "tma_bar>" in op.text and isinstance(inputs[1], Linear):
            self.barriers[op.results[0]] = inputs[1]
        elif name in ("cute.memref.load", "cute.memref.load_vec", "cute.memref.store") and not _roots(*inputs[1:]):
            offset = self.offset(op, 0)
            address = inputs[0].plus(offset) if isinstance(inputs[0], Linear) and offset is not None else None
            self.use(op, address or Lost(roots), _WRITE if name == "cute.memref.store" else _READ)
        elif name == "llvm.load":
            self.use(op, inputs[0], _READ)
        elif name == "llvm.store" and not _roots(inputs[0]):
            self.use(op, inputs[1], _WRITE)
        elif name == "cute.copy" and not _roots(inputs[0], *inputs[3:]):
            atom, *tensors = op.types[0]
            for k, write in ((1, False), (2, True)):
                if _roots(inputs[k]):
                    if any(name in atom for name in _BULK_COPIES[write]):
                        access = "tma", write
                    else:  # through registers
                        access = ("threads", write) if ", rmem" in tensors[2 - k] else None
                    self.use(op, inputs[k], access, _extent_of(op.types[0][k]), self.barriers.get(op.operands[0]))
        elif name == "cute.gemm" and not _roots(*inputs[:2], *inputs[4:]):
            for k in (2, 3):
                if _roots(inputs[k]):
                    self.use(op, inputs[k], _MMA, _extent_of(op.types[0][k]))
        elif name == "nvvm.tcgen05.mma":
            for value in filter(_roots, inputs):
                self.use(op, value, _MMA if _is_descriptor(value) else None)
        elif name in ("nvvm.inline_ptx", "llvm.inline_asm"):
            self.assembly(op, inputs)
        else:
            self.unknown(op)

    def assembly(self, op: Op, inputs: list[Value]) -> None:
        """Inline PTX: the instructions that take an address, after straight-line moves and additions of it."""
        code = (op.attribute("ptxCode") or op.attribute("asm_string") or "").replace("\\0A", "\n").replace("\\09", "\t")
        numbers = [int(n) for n in re.findall(r"\$(\d+)", code)]
        outputs = max(numbers, default=-1) + 1 - len(inputs)
        if outputs != len(op.results) or re.search(r"\b(bra|brx|call)\b", code):
            return self.unknown(op)
        registers = {f"${k}": value for k, value in enumerate(inputs, outputs)}
        for statement in code.split(";"):
            statement = re.sub(r"^[\s{}]*(@!?[\w$]+\s+)?", "", statement).strip()
            instruction, _, rest = statement.partition(" ")
            operands = _split(rest)
            taken = {r: registers[r] for r in re.findall(r"[$%]?\w+", rest) if _roots(registers.get(r, Linear()))}
            if not taken:
                registers.pop(operands[0] if operands else "", None)
            elif re.fullmatch(r"mov\.[bus](32|64)|add\.[us]32", instruction):
                registers[operands[0]] = self.moved(instruction, operands[1:], taken)
            else:
                access = self.accessed(instruction, operands, taken)
                for value in taken.values():
                    self.use(op, value, access)
        for k, name in enumerate(op.results):
            self.set(name, registers.get(f"${k}"))

    @staticmethod
    def moved(instruction: str, sources: list[str], taken: dict[str, Value]) -> Value:
        """An address after ``mov d, a``, ``mov d, {a, high}`` (a descriptor's low word) or ``add d, a, constant``."""
        low, *other = _split(sources[0].strip("{}")) if instruction.startswith("mov") else sources
        value = taken.get(low)
        if isinstance(value, Linear) and not taken.keys() & {*other}:
            if not instruction.startswith("add"):
                return value
            if re.fullmatch(r"0x[\da-fA-F]+|\d+", other[0]):
                return value.plus(Linear(int(other[0], 0)))
        return Lost(_roots(*taken.values()))

    @staticmethod
    def accessed(instruction: str, operands: list[str], taken: dict[str, Value]) -> tuple[str, bool] | None:
        """How an instruction accesses the addresses it takes, if every one is an operand that it accesses so."""
        if instruction.startswith("tcgen05.mma."):
            known = all(r in operands[1:] and _is_descriptor(value) for r, value in taken.items())
            return _MMA if known else None
        if len(taken) != 1:
            return None
        ((register, value),) = taken.items()
        if not isinstance(value, Linear) or value.shift:
            return None
        named = [r for r in re.findall(r"[$%]?\w+", ", ".join(operands)) if r == register]
        bracketed = re.findall(r"\[(.*?)\]", ", ".join(operands))
        for pattern, k, access in _ASM_ACCESS:
            if pattern.match(instruction) and len(named) == 1 and bracketed[k : k + 1] == named:
                return access
        return None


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
    """A CuTe tuple such as ``((8,_),?{div=2})``: ints, None for ``_`` and ``"?"``."""
    text = text.strip()
    if text.startswith("(") and text.endswith(")"):
        return tuple(_tree(part) for part in _split(text[1:-1]))
    if text == "_":
        return None
    return int(text) if re.fullmatch(r"-?\d+", text) else "?"


def _element_bytes(kind: str) -> int | None:
    if "smem_desc_view" in kind:
        return _DESCRIPTOR_BYTES
    found = re.match(r"!cute\.(?:memref|ptr)<(\w+), smem", kind)
    return found and _ELEMENT_BYTES.get(found[1].removeprefix("u"))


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
    """Bytes from a tensor's first element to its last; None if its type does not say."""
    layout, unit = _layout(kind), _element_bytes(kind)
    return None if layout is None or unit is None else _extent(*layout, unit)


def _extent(shape, stride, unit: int) -> int | None:
    total = 0
    for n, d in _modes(shape, stride):
        if n == 1:
            continue
        if type(n) is not int or type(d) is not int or d < 0:
            return None
        total += (n - 1) * d * unit
    return total


def _index(coordinate, shape, stride, unit: int, leaves: Iterator[Linear]) -> Linear | None:
    """Byte offset of a coordinate; ``leaves`` are its dynamic parts, in order."""
    if coordinate is None:
        return Linear()
    if isinstance(coordinate, tuple):
        if not isinstance(shape, tuple) or not isinstance(stride, tuple) or len(coordinate) != len(shape):
            return None
        total = Linear()
        for c, n, d in zip(coordinate, shape, stride, strict=True):
            part = _index(c, n, d, unit, leaves)
            if part is None or (total := total.plus(part)) is None:
                return None
        return total
    value = Linear(coordinate) if isinstance(coordinate, int) else next(leaves, None)
    if value is None:
        return None
    if value == Linear():
        return value
    modes = [(n, d) for n, d in _modes(shape, stride) if n != 1]
    if any(type(n) is not int or type(d) is not int for n, d in modes[:-1]) or (
        modes and type(modes[-1][1]) is not int
    ):
        return None
    if len(modes) <= 1:
        return Linear().plus(value, modes[0][1] * unit) if modes else Linear()
    if value.terms:
        return None  # one number over several modes: not linear in it
    rest, total = value.const, 0
    for n, d in modes[:-1]:
        rest, digit = divmod(rest, n)
        total += digit * d
    return Linear((total + rest * modes[-1][1]) * unit)


# Results


@dataclass
class RawUses:
    """Every use of each buffer's address in a finished kernel."""

    sites: dict[str, list[Site]]  # by buffer
    values: _Scan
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

    def holders(self, site: Site, held: list[tuple], stride: int | None, stages: int) -> list:
        """The handles of ``held``, pairs of a handle and its stage's index, that between them hold the stage ``site``
        addresses in a buffer with ``stages`` stages ``stride`` bytes apart; none if that is not shown."""
        if stages == 1:
            return [handle for handle, _ in held[:1]]
        address = site.address
        if address is None or site.extent is None or stride is None:
            return []
        if stride % address.block or self.aligned[address.root] % address.block:
            return []
        return self._holders(address, held, stride, site.extent)

    def completes(self, site: Site, handle, channel: str) -> bool:
        """Whether a TMA fill completes on the FULL barrier of ``handle``'s stage of ``channel``."""
        bar = site.barrier
        if bar is None or bar.root != f"full {channel}":
            return False
        return handle.chan.n == 1 or bool(self._holders(bar, [(handle, handle.index)], _BARRIER_BYTES))

    def _holders(self, address: Linear, held: list[tuple], stride: int, extent: int = 0) -> list:
        for handle, index in held:
            if self._selects(address, handle, index, stride, extent):
                return [handle]
        for name, k in address.terms:
            if name in self.values.either:
                rest = Linear(address.const, tuple(t for t in address.terms if t[0] != name))
                found = [self._holders(rest.plus(v, k), held, stride, extent) for v in self.values.either[name]]
                if all(found):
                    return list(dict.fromkeys(h for handles in found for h in handles))
        return []

    def _selects(self, address: Linear, handle, index: ValueRef | None, stride: int, extent: int) -> bool:
        const, terms = address.const, dict(address.terms)
        if handle.slot is not None:
            const -= handle.slot * stride
        elif terms.pop(self.indices.get(index), None) != stride:
            return False
        if not terms and const < 0:
            return False
        return abs(const) + extent < stride and self._inside(terms.items(), stride)

    def _inside(self, terms, stride: int, seen: frozenset[str] = frozenset()) -> bool:
        """Whether every term, a coordinate times its stride, is a coordinate inside a stage."""
        values = self.values
        for name, k in terms:
            k = abs(k)
            if name in seen:
                continue
            if name in values.quotients:
                # ``x // n`` is a digit of ``x``: it moves the address as ``x``, which is not negative, would with 1/n of the stride.
                x, n = values.quotients[name]
                scaled = [Linear(max(x.const, 0) * k // n, tuple((t, -(-abs(c) * k // n)) for t, c in x.terms))]
            elif k >= stride or k * values.limits.get(name, 0) >= stride:
                return False
            else:
                scaled = [Linear().plus(v, k) for v in (*values.steps.get(name, ()), *values.either.get(name, ()))]
            if not all(abs(v.const) < stride and self._inside(v.terms, stride, seen | {name}) for v in scaled):
                return False
        return True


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
    indices = {ref: value(ref) for ref in refs - {None}}
    (body,) = function.regions
    broken: set[str] = set()
    while True:  # each pass drops the carried values that turned out not to keep their address
        run = _Scan(roots, set(indices.values()))
        run.broken |= broken
        run.block(body)
        if run.broken == broken:
            break
        broken = run.broken
    aligned = {}
    for key, ref in kernel._ws_ir_values.items():
        found = re.search(r"smem, align<(\d+)>", marks[ref.mark].types[1][ref.number])
        aligned[key[1]] = int(found[1]) if found and key[0] == "smem" else 1
    return RawUses(run.sites, run, aligned, indices, marks)


def _last(op: Op) -> int:
    """Position of the last operation nested in ``op``."""
    while inner := [region for region in op.regions if region.ops]:
        op = inner[-1].ops[-1]
    return op.position
