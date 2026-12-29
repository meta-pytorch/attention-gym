"""The IR of a traced kernel, kept for ``certify`` to find raw accesses, CpAsync fills and matching branch guards.

A ``self.buffer()`` tensor leaves no event when it is loaded, stored or handed to an instruction. The IR does show
it, so a compile keeps the finished kernel function as text (``raw_use.py`` reads it), with the trace events and a
few values located in it. Text, because reading a value through CuTeDSL's Python bindings can insert operations.

Locations are discardable attributes on operations, set while tracing and removed once the text is taken, so
lowering never sees them. Without a capture, ``certify`` keeps the ``raw_buffer`` premise and treats branches as independent.
"""

from __future__ import annotations

import itertools
import zlib
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cache

from cutlass import cute
from cutlass._mlir import ir

MARK = "wd.mark"


@dataclass(frozen=True)
class Place:
    """Just after the operation marked ``mark``, or at the start of its region ``region``."""

    mark: int
    region: int | None = None


@dataclass(frozen=True)
class ValueRef:
    """An SSA value: result ``number`` of the operation marked ``mark``, or argument ``number`` of its region ``region``."""

    mark: int
    region: int | None
    number: int


@dataclass(frozen=True)
class KernelIR:
    """One finished kernel function in MLIR's generic form."""

    data: bytes

    @property
    def text(self) -> str:
        return zlib.decompress(self.data).decode()


@cache
def tiled_layout(kind: str, side: str) -> str | None:
    """Where CuTe puts each thread's values in the tile on one ``side`` of a ``cute.tiled_copy`` type, "src" or "dst", or
    each CTA's of a ``cute.tiled_mma`` type, "a", "b" or "c": a layout over ``(thread, value)``. A copy's type prints only
    the layout asked for. None if CuTe cannot read the type."""
    try:
        return str(getattr(ir.Type.parse(kind, ir.Context()), f"layout_{side}_tv_tiled"))
    except (ir.MLIRError, AttributeError):
        return None


class _Capture:
    def __init__(self):
        self.ids = itertools.count()
        self.waiting = None  # (kernel, body block) of a kernel whose roles were dispatched


_active: list[_Capture] = []


@contextmanager
def capturing():
    """Around a compile: a kernel that calls ``capture_at_end`` keeps its IR once its body is traced."""
    dsl = cute.kernel.__self__
    name = "generate_func_ret_op"  # CuTeDSL ends every traced function with it
    returns = getattr(dsl, name, None)
    if returns is None or name not in vars(dsl):
        yield
        return
    capture = _Capture()

    def end_function(self, *args, **kwargs):
        out = returns(self, *args, **kwargs)
        if capture.waiting is not None and ir.InsertionPoint.current.block == capture.waiting[1]:
            kernel, block = capture.waiting
            capture.waiting = None
            _finish(kernel, block.owner)
        return out

    _active.append(capture)
    setattr(dsl, name, end_function)
    try:
        yield
    finally:
        setattr(dsl, name, returns)
        _active.remove(capture)


def capture_at_end(kernel) -> None:
    """Keep ``kernel``'s IR as ``_ws_ir`` when the function being traced ends, if its accesses need the IR."""
    if _active:
        _active[-1].waiting = (kernel, ir.InsertionPoint.current.block)


def _finish(kernel, function) -> None:
    from attn_gym.warpdrive.channels import CpAsync  # channels imports kernel_ir

    function = function.operation
    if (
        kernel._ws_raw_buffers
        or any(
            ev.kind == "raw_buffer" or (ev.kind == "op" and ev.data["op"] == "peek")
            for role in kernel._ws_role_events
            for ev in role.events
        )
        or any(chan.producer is CpAsync and chan.buffers for chan in kernel._ws_chans.values())
    ):
        text = function.get_asm(print_generic_op_form=True, enable_debug_info=False)
        kernel._ws_ir = KernelIR(zlib.compress(text.encode(), 1))

    def unmark(op):
        if MARK in op.attributes:
            del op.attributes[MARK]
        return ir.WalkResult.ADVANCE

    function.walk(unmark, ir.WalkOrder.PRE_ORDER)


def here() -> Place | None:
    """Where tracing stands; None without a capture."""
    if not _active or (point := ir.InsertionPoint.current).ref_operation is not None:
        return None
    ops = point.block.operations
    if len(ops):
        return Place(_mark(ops[len(ops) - 1]))
    region = _region(point.block)
    return None if region is None else Place(_mark(point.block.owner), region)


def stage_index(index) -> int | ValueRef | None:
    """The initial ring index can still be a constant, with no IR definition to mark."""
    value = getattr(index, "value", None)
    return value if type(value) is int else ref(value)


def ref(value) -> ValueRef | None:
    """Where ``value`` is defined; None without a capture."""
    if not _active or not isinstance(value, ir.Value):
        return None
    owner = value.owner
    if isinstance(owner, ir.Block):
        region = _region(owner)
        return None if region is None else ValueRef(_mark(owner.owner), region, ir.BlockArgument(value).arg_number)
    return ValueRef(_mark(owner), None, ir.OpResult(value).result_number)


def _region(block) -> int | None:
    """Which region of its operation ``block`` starts."""
    regions = block.owner.operation.regions
    return next((k for k, r in enumerate(regions) if len(r.blocks) and r.blocks[0] == block), None)


def _mark(op) -> int:
    attributes = op.operation.attributes
    if MARK not in attributes:
        attributes[MARK] = ir.IntegerAttr.get(ir.IntegerType.get_signless(32), next(_active[-1].ids))
    return ir.IntegerAttr(attributes[MARK]).value
