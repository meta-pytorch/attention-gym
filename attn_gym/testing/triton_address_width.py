"""Find int32 products in the address arithmetic of a compiled Triton kernel.

A kernel's int64 specialization is only safe when every index is widened before the first
multiply that can pass INT32_MAX: ``(chunk * stride).to(tl.int64)`` overflows first and widens
too late. Executing such an overflow takes tensors of more than 2**31 elements, so this module
reads the kernel's Triton IR instead. It walks back from every pointer offset through the
arithmetic that forms it and reports int32 multiplies whose result is not provably small.

``linted_compiles`` applies the check to every kernel compiled while it is active, except the
int32 specialization of a kernel that takes ``USE_INT64_OFFSETS``: a kernel without that
parameter has one specialization, which must be safe at any size. ``forced_int64_offsets``
also makes every launch select the int64 specialization, on inputs of any size.
``checked_launch_bounds`` checks what ``bounded_launches`` promises, also on small inputs.
"""

from __future__ import annotations

import contextlib
import re
from collections import ChainMap, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, field
from functools import cached_property

import torch

from attn_gym._backends.layout import storage_cosize

_NAME = r"%[\w.$-]+(?:#\d+)?"
_RESULT = rf"{_NAME}(?::\d+)?"
_OPERATION = re.compile(rf'(?:({_RESULT}(?:\s*,\s*{_RESULT})*)\s*=\s*)?"?([\w.]+)"?(.*)')
_LOCATION = re.compile(r"loc\((#loc\d*)\)\s*$")
_LOCATION_ENTRY = re.compile(r"^(#loc\d*) = loc\((.*)\)\s*$")
_FILE_LOCATION = re.compile(r'"([^"]+\.py)":(\d+):\d+')

_RESHAPES = {"tt.splat", "tt.broadcast", "tt.expand_dims", "tt.reshape", "tt.trans"}
_PRODUCTS = {"arith.muli", "arith.shli"}
_COMPARISONS = {"arith.cmpi", "arith.cmpf"}
_PREDICATE_TYPE = r"(?:i1|tensor<(?:\d+x)+i1>)"
_Interval = tuple[int, int]


@dataclass(eq=False)
class _Value:
    name: str = ""
    op: str = ""
    rest: str = ""
    operands: list[_Value] = field(default_factory=list)

    @cached_property
    def types(self) -> str:
        return self.rest.partition(" loc(")[0].rpartition(" : ")[2]

    @cached_property
    def bits(self) -> int | None:
        if self.op in _COMPARISONS:  # cmpi/cmpf print the operand type, not the i1 result
            return 1
        # A tensor select prints the condition type first, then the selected value type.
        result = re.split(r" to | -> |, (?=tensor<|i\d)", self.types)[-1]
        match = re.match(r"(?:tensor<(?:\d+x)*)?i(\d+)\b", result)
        return int(match[1]) if match else None

    @cached_property
    def summary_range(self) -> _Interval | None:
        """Predicates and counts summarize data rather than carrying its numeric address value."""
        if self.op.startswith("arith.") and self.bits == 1:
            return -1, 0  # signed representation of i1
        if self.op in {"arith.extui", "arith.extsi"} and re.match(rf"{_PREDICATE_TYPE} to ", self.types):
            return (0, 1) if self.op == "arith.extui" else (-1, 0)
        if re.fullmatch(_PREDICATE_TYPE, self.types.partition(" -> ")[2]):
            return -1, 0
        if self.op in {"math.ctpop", "math.ctlz", "math.cttz"} and self.bits:
            return (-1, 0) if self.bits == 1 else (0, self.bits)
        if self.op == "tt.extern_elementwise" and (
            match := re.search(r'\bsymbol = "__nv_(?:popc|clz|ffs)(ll)?"', self.rest)
        ):
            return 0, 64 if match[1] else 32
        if self.op == "tt.histogram" and (match := re.match(r"tensor<(\d+)xi\d+>", self.types)):
            return 0, int(match[1])  # a bin counts at most the entire input vector
        return None


@dataclass
class _Region:
    names: ChainMap[str, _Value] = field(default_factory=ChainMap)
    results: list[_Value] = field(default_factory=list)
    carried: list[_Value] = field(default_factory=list)
    # Incoming values can appear before or after a CFG block's definition.
    block_args: dict[tuple[str, int], _Value] = field(default_factory=lambda: defaultdict(_Value))
    op: str = ""

    def define_block(self, line: str) -> None:
        label = line.partition("(")[0]
        for i, name in enumerate(re.findall(rf"({_NAME})\s*:", line)):
            arg = self.block_args[label, i]
            self.names[name] = arg
            # scf.while's after-region receives scf.condition's values. A reduce/scan
            # combiner receives input elements or previous partial results.
            if self.results:
                arg.operands.append(self.results[i % len(self.results)])

    def yield_values(self, op: str, args: list[_Value]) -> None:
        targets = self.carried if self.op in {"scf.for", "scf.while"} else self.results
        if op == "scf.condition":
            targets = self.results
            for result in targets:
                result.operands.append(args[0])
            args = args[1:]
        for target, arg in zip(targets, args, strict=True):
            target.operands.append(arg)


def _address_roots(ttir: str) -> list[_Value]:
    """Build the backwards SSA graph from Triton's pretty-printed TTIR, including region edges."""
    roots: list[_Value] = []
    stack = [_Region()]
    # Link direct calls even if the called function is printed after the caller.
    formals: dict[tuple[str, int], _Value] = defaultdict(_Value)
    returns: dict[tuple[str, int], _Value] = defaultdict(_Value)
    forward_refs: list[tuple[ChainMap[str, _Value], str, _Value]] = []
    function = ""

    def uses(text: str) -> list[_Value]:
        operands = []
        for name in re.findall(_NAME, text):
            name = name.removesuffix("#0")
            value = region.names.get(name)
            if value is None:
                value = _Value()
                forward_refs.append((region.names, name, value))
            operands.append(value)
        return operands

    for raw in ttir.splitlines():
        line = raw.strip()
        region = stack[-1]
        if line.startswith("}"):
            if len(stack) > 1:
                stack.pop()
            if line.endswith("{"):  # else/do: same results, fresh lexical scope
                region.names = stack[-1].names.new_child()
                region.block_args.clear()
                stack.append(region)
            continue
        if line.startswith("^"):
            region.define_block(line)
            continue
        match = _OPERATION.fullmatch(line)
        if not match:
            continue
        result_names, op, rest = match.groups()
        rest = rest.strip()
        if op == "tt.func":
            function = re.search(r"@([\w.$-]+)", rest)[1]
            names = re.findall(rf"({_NAME})\s*:", rest)
            stack.append(_Region(ChainMap({n: formals[function, i] for i, n in enumerate(names)})))
            continue
        args = uses(rest.partition(" loc(")[0])
        if op == "tt.return":
            for i, arg in enumerate(args):
                returns[function, i].operands.append(arg)
            continue
        if op in {"cf.br", "cf.cond_br"}:
            for label, operands in re.findall(r"(\^[\w.$-]+)\(([^)]*)\)", rest):
                for i, arg in enumerate(uses(operands)):
                    region.block_args[label, i].operands.append(arg)
            continue
        if op == "scf.condition" or op.endswith((".yield", ".return")):
            region.yield_values(op, args)
            continue

        if op == "scf.for":
            # Only the bounds and step are common to every result; each iter_arg has its
            # own initial value and backedge. Binder names in the header are not operands.
            args = uses(rest.split("iter_args")[0])[1:]
        elif op == "scf.while":
            args = []  # scf.condition supplies each result
        results = []
        for name, count in re.findall(rf"({_NAME})(?::(\d+))?", result_names or ""):
            for i in range(int(count or 1)):
                key = f"{name}#{i}" if i else name
                value = _Value(key, op, rest, args.copy())
                region.names[key] = value
                results.append(value)
                if op == "tt.addptr":
                    roots.append(value)
        if op == "tt.call":
            callee = re.search(r"@([\w.$-]+)", rest)[1]
            for i, arg in enumerate(args):
                formals[callee, i].operands.append(arg)
            for i, result in enumerate(results):
                result.operands.append(returns[callee, i])
        if line.endswith("{"):
            child = _Region(region.names.new_child(), results, op=op)
            stack.append(child)
            if op in {"scf.for", "scf.while"}:
                bindings = re.findall(rf"({_NAME})\s*=\s*({_NAME})", rest)
                if op == "scf.for":
                    (iv, _), *bindings = bindings
                    induction = "" if "unsigned" in rest.split() else "scf.for.iv"
                    child.names[iv] = _Value(iv, induction, operands=args)
                for param, initial in bindings:
                    arg = _Value(operands=uses(initial))
                    child.names[param] = arg
                    child.carried.append(arg)
                if op == "scf.for":
                    for result, arg in zip(results, child.carried, strict=True):
                        result.operands.append(arg)
    # CFG block order need not be dominance order. Keep a reference to its lexical scope
    # rather than resolving a forward use to a same-named value in a later function/region.
    for names, name, reference in forward_refs:
        if name in names:
            reference.operands.append(names[name])
    return roots


class _Ranges:
    """Signed intervals in one module; unknown after a possible wraparound."""

    def __init__(self, backend: str) -> None:
        self.backend = backend
        self.known: dict[_Value, _Interval | None] = {}

    def __call__(self, value: _Value) -> _Interval | None:
        if value not in self.known:
            self.known[value] = None
            if value.op == "scf.for.iv":
                lower, upper, step = map(self, value.operands)
                bits = value.operands[2].bits
                # A wrapped final increment need not terminate a lowered signed loop.
                if (
                    lower
                    and upper
                    and step
                    and bits
                    and step[0] > 0
                    and lower[0] < upper[1]
                    and upper[1] - 1 + step[1] < 1 << (bits - 1)
                ):
                    self.known[value] = lower[0], upper[1] - 1
            elif bits := value.bits:
                signed = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
                interval = _infer_range(value, signed, self)
                if interval is not None and signed[0] <= interval[0] <= interval[1] <= signed[1]:
                    self.known[value] = interval
        return self.known[value]


def _infer_range(value: _Value, signed: _Interval, ranges: _Ranges) -> _Interval | None:
    if value.summary_range is not None:
        return value.summary_range
    match value.op:
        case "arith.constant":
            literal = value.rest.partition(" : ")[0].removeprefix("dense<").removesuffix(">")
            if re.fullmatch(r"-?\d+", literal):
                return int(literal), int(literal)
        case "tt.get_program_id":
            if ranges.backend == "cuda" and value.rest.split()[0] in {"y", "z"}:
                return 0, 65534  # CUDA permits at most 65535 blocks on either axis.
        case "tt.make_range":
            limits = dict(re.findall(r"(start|end) = (-?\d+)", value.rest))
            if "start" in limits and "end" in limits:
                return int(limits["start"]), int(limits["end"]) - 1
        case op if op in _RESHAPES or op in {"arith.extsi", "arith.trunci", "arith.extui"}:
            arg = ranges(value.operands[0])
            if arg is not None and (op != "arith.extui" or arg[0] >= 0):
                return arg
        case "arith.select":
            a, b = (ranges(arg) or signed for arg in value.operands[1:])
            return min(a[0], b[0]), max(a[1], b[1])
        case op if op.startswith("arith.") and len(value.operands) == 2:
            (lo, hi), (other_lo, other_hi) = (ranges(arg) or signed for arg in value.operands)
            match op:
                case "arith.addi":
                    return lo + other_lo, hi + other_hi
                case "arith.subi":
                    return lo - other_hi, hi - other_lo
                case "arith.minsi":
                    return min(lo, other_lo), min(hi, other_hi)
                case "arith.maxsi":
                    return max(lo, other_lo), max(hi, other_hi)
                case "arith.andi" | "arith.minui" if lo >= 0 or other_lo >= 0:
                    return 0, min(b for a, b in ((lo, hi), (other_lo, other_hi)) if a >= 0)
                case "arith.remsi":
                    limit = max(abs(other_lo), abs(other_hi)) - 1
                    return max(min(lo, 0), -limit), min(max(hi, 0), limit)
                case "arith.remui" if other_lo >= 0:
                    return 0, other_hi - 1
                case "arith.divsi" if 0 < other_lo or other_hi < 0:
                    # Division truncates toward zero; its extrema occur at endpoints.
                    quotients = [
                        abs(x) // abs(y) * (-1 if (x < 0) != (y < 0) else 1)
                        for x in (lo, hi)
                        for y in (other_lo, other_hi)
                    ]
                    return min(quotients), max(quotients)
                case "arith.divui" if lo >= 0:
                    return 0, hi
                case "arith.muli" | "arith.shli":
                    if op == "arith.shli":
                        if not 0 <= other_lo <= other_hi < signed[1].bit_length() + 1:
                            return None
                        other_lo, other_hi = 1 << other_lo, 1 << other_hi
                    products = [x * y for x in (lo, hi) for y in (other_lo, other_hi)]
                    return min(products), max(products)
    return None


def _source_location(location: str | None, table: dict[str, str]) -> str:
    for _ in range(8):  # named and callsite locations nest
        if location is None or location not in table:
            return "unknown location"
        entry = table[location]
        if match := _FILE_LOCATION.search(entry):
            return f"{match.group(1)}:{match.group(2)}"
        nested = re.search(r"#loc\d*", entry)
        location = nested.group(0) if nested else None
    return "unknown location"


def narrow_address_products(ttir: str, *, backend: str = "cuda") -> list[str]:
    """Report int32 products reaching tt.addptr unless their range on the target fits int32."""
    locations = dict(entry.groups() for line in ttir.splitlines() if (entry := _LOCATION_ENTRY.match(line)))
    ranges = _Ranges(backend)
    findings = []
    pending = _address_roots(ttir)
    visited = set(pending)
    while pending:
        value = pending.pop()
        if value.summary_range is not None:
            continue  # score-key arithmetic upstream of a predicate/count is not a pointer offset
        if value.op in _PRODUCTS and value.bits == 32 and ranges(value) is None:
            location = _LOCATION.search(value.rest)
            findings.append(
                f"{value.name} = {value.op} {value.rest.split(' loc(')[0]} "
                f"at {_source_location(location[1] if location else None, locations)}"
            )
        for operand in value.operands:
            if operand not in visited:
                visited.add(operand)
                pending.append(operand)
    return sorted(findings)


@contextlib.contextmanager
def linted_compiles(source_prefix: str = "") -> Iterator[dict[str, list[str]]]:
    """Check the Triton kernels compiled inside the block; yield findings by kernel name.

    Checked: every specialization except the int32 one of a kernel taking ``USE_INT64_OFFSETS``.
    A kernel with a finding raises from its launch, every time it is launched, so each test
    that reaches it fails. ``source_prefix`` limits the check to kernels whose source file path
    contains it.
    """
    import triton

    findings: dict[str, list[str]] = {}
    previous = triton.knobs.runtime.jit_post_compile_hook

    def check(**kwargs) -> None:
        if previous is not None:
            previous(**kwargs)
        function = kwargs["fn"].jit_function
        if source_prefix not in (function.fn.__code__.co_filename or ""):
            return
        if "USE_INT64_OFFSETS" in function.arg_names:
            flag = (function.arg_names.index("USE_INT64_OFFSETS"),)
            if not kwargs["compile"]["constants"].get(flag):
                return
        cache = function.device_caches[kwargs["compile"]["device"]][0]
        key = kwargs["compile"]["key"]
        kernel = cache[key]
        products = narrow_address_products(kernel.asm["ttir"], backend=kernel.metadata.target.backend)
        if products:
            # Forget the kernel so its next launch reports the finding again.
            del cache[key]
            findings[function.fn.__qualname__] = products
            raise AssertionError(
                f"{function.fn.__qualname__} multiplies address indices in int32; widen an "
                "operand to tl.int64 before the multiply:\n  " + "\n  ".join(products)
            )

    triton.knobs.runtime.jit_post_compile_hook = check
    try:
        yield findings
    finally:
        triton.knobs.runtime.jit_post_compile_hook = previous


@contextlib.contextmanager
def forced_int64_offsets(source_prefix: str = "") -> Iterator[dict[str, list[str]]]:
    """Launch int64 specializations on inputs of any size and check their address arithmetic."""
    from attn_gym._backends.triton import utils

    previous = utils.force_int64_offsets
    utils.force_int64_offsets = True
    try:
        with linted_compiles(source_prefix) as findings:
            yield findings
    finally:
        utils.force_int64_offsets = previous


@contextlib.contextmanager
def checked_launch_bounds() -> Iterator[None]:
    """Fail a launch that addresses a tensor larger than its ``bounded_launches`` block declares.

    A block that leaves out a workspace gives wrong results only past ``2**31`` elements. The
    declared bound scales with the inputs, so the omission shows here at any size where the
    workspace is larger than the bound. Operands, and views of them, are exempt: the block reads
    their extents itself.
    """
    from attn_gym._backends.triton import utils

    previous = utils._launch_requires_int64

    def check(args: tuple, kwargs: dict) -> bool:
        if utils._launch_bounds.entered:
            bound = utils._launch_bounds.entered[-1]
            operands = {tensor.untyped_storage()._cdata for tensor in _tensors(bound.operands)}
            for tensor in _tensors((*args, *kwargs.values())):
                extent = storage_cosize(tensor.shape, tensor.stride())
                if extent > bound.elements and tensor.untyped_storage()._cdata not in operands:
                    raise AssertionError(
                        f"a launch addresses {extent} elements (shape {tuple(tensor.shape)}), more than the "
                        f"{bound.elements} its bounded_launches block declares"
                    )
        return previous(args, kwargs)

    utils._launch_requires_int64 = check
    try:
        yield
    finally:
        utils._launch_requires_int64 = previous


def _tensors(values) -> Iterator[torch.Tensor]:
    from triton.tools.tensor_descriptor import TensorDescriptor

    for value in values:
        value = value.base if isinstance(value, TensorDescriptor) else value
        if isinstance(value, torch.Tensor):
            yield value
        elif isinstance(value, tuple | list):
            yield from _tensors(value)
