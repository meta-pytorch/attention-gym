"""Device-side code (``.text``) prefetch into L2 for CuTeDSL / warpdrive kernels.

Large megakernels whose SASS ``.text`` exceeds 100 KB–1 MB get evicted from L2 by
intervening weight traffic between steps. When the next step launches a distinct kernel
binary, all SMs miss L1I/L2 simultaneously on cold instruction fetches.

The ``WarpSpecialized.prefetch_code`` setting streams the kernel's native ``.text`` into L2
with ``evict_last`` from selected CTAs at entry (or from idle padding warps). The loads run
inside a ``noinline`` helper so ``ptxas`` keeps the loop out of the main kernel's
uniform-register and register-allocation analysis.

At compile time, the helper emits a ``.global`` table with a null end pointer.
After compilation, :func:`patch_object_cubins` patches two native relocations to supply
the half-open address range of the kernel's SASS at load time. Native images with only
implicit relocation addends (e.g. SM80), and Mercury images whose final SASS size isn't
known here, keep a null end pointer and never issue a prefetch load.
"""

from __future__ import annotations

import contextvars
from collections.abc import Iterator
from contextlib import contextmanager

import cutlass
from cutlass._mlir import ir
from cutlass._mlir.dialects import arith, llvm, scf
from cutlass.cutlass_dsl import T, dsl_user_op

from ._prefetch_cubin import _SINK_SYM, _TAB_PREFIX, PREFETCH_FN_PREFIX, patch_object_cubins

_DEFAULT_STRIDE = 16

_TRACED_TABLES: contextvars.ContextVar[set[str] | None] = contextvars.ContextVar(
    "_warpdrive_prefetch_tables", default=None
)


@contextmanager
def track_prefetch_code() -> Iterator[set[str]]:
    """Collect every kernel's prefetch table name for verification after export."""
    tables: set[str] = set()
    token = _TRACED_TABLES.set(tables)
    try:
        yield tables
    finally:
        _TRACED_TABLES.reset(token)


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _reader_lanes(
    grid: tuple[cutlass.Int32, cutlass.Int32, cutlass.Int32],
    warps: int,
    stride: int,
    replicas: int,
) -> cutlass.Uint64:
    """Grid stride in cache lines for one replica's lanes."""
    gx, gy, gz = grid
    ctas = cutlass.Uint64(gx) * gy * gz
    readers = (ctas - 1) // stride + 1
    per_replica = cutlass.max(readers // replicas, cutlass.Uint64(1))
    lanes = 32 * warps
    # A 64-bit address space holds at most 2**57 128-byte lines. Extra readers have
    # no work; bounding them before the multiply also leaves room for the 8-way unroll.
    return cutlass.min(per_replica, cutlass.Uint64((1 << 57) // lanes)) * lanes


def _prefetch_asm(warps: int, stride: int, replicas: int = 1) -> str:
    """PTX body of the out-of-line prefetch helper for ``warps`` warps per reader CTA.

    ``$0`` is the CTA's linear rank (0 .. total_ctas - 1), ``$1`` is the ``.global`` table
    address ``[begin, end, scratch]`` (a null end disables prefetch), and ``$2`` is the lane
    count per replica. ``$3`` is the linear thread index within the calling warp group.
    Every ``stride``-th rank is a reader; readers split the kernel's 128-byte
    ``.text`` lines with 8 loads per lane and ``L2::evict_last``. With ``replicas=2``, they form
    two equal halves that each cover all of ``.text``, warming both L2 partitions of a
    dual-die GPU (e.g. GB200). Readers whose XOR matches the marker atomically set its bits
    in a shared scratch word to keep their loads live without racing other readers.
    """
    lanes = 32 * warps
    shift = stride.bit_length() - 1
    replica_lines: list[str] = []
    if replicas == 2:
        # Fold the second half onto the first. The bounds check drops any odd leftover.
        replica_lines = [
            "  setp.ge.u64 %pcp, %pcc, %pcnw; @%pcp sub.u64 %pcc, %pcc, %pcnw;",
        ]
    # Non-droppable demand loads (ld.global.cg.L2::cache_hint) are used rather than
    # prefetch.global.L2 (CCTL.E.PF2/PML2), which hardware throttles/drops under heavy weight
    # traffic (~80 us/step slower on GB200 Inkling T=8). Note: compute-sanitizer memcheck
    # flags ld.global reads of the executable .text segment as out-of-bounds because .text is
    # not a data allocation; disable via prefetch_code=False (or checked=True) under memcheck.
    body = [
        "{ .reg .pred %pcp; .reg .b32 %pcacc;",
        "  .reg .b64 %pcbase, %pcn, %pcaddr, %pcpol, %pci, %pck, %pcc, %pcnw;",
        f"  shr.u64 %pcc, $0, {shift}; shr.u64 %pcnw, $2, {lanes.bit_length() - 1};",
        *replica_lines,
        "  setp.ge.u64 %pcp, %pcc, %pcnw; @%pcp bra PC_DONE;",
        f"  cvt.u64.u32 %pci, $3; mad.lo.u64 %pci, %pcc, {lanes}, %pci;",
        "  createpolicy.fractional.L2::evict_last.b64 %pcpol, 1.0; mov.u32 %pcacc, 0;",
        "  ld.global.u64 %pcbase, [$1];",
        "  ld.global.u64 %pcn, [$1+8];",
        "  setp.le.u64 %pcp, %pcn, %pcbase; @%pcp bra PC_DONE;",
        "  sub.u64 %pcn, %pcn, %pcbase; sub.u64 %pcn, %pcn, 1;",
        "  shr.u64 %pcn, %pcn, 7; add.u64 %pcn, %pcn, 1;",
        "PC_LOOP:",
        "  setp.ge.u64 %pcp, %pci, %pcn; @%pcp bra PC_NEXT;",
    ]
    for j in range(8):
        body.append(
            f"  {{ .reg .b32 %pcv; .reg .pred %pcq; mad.lo.u64 %pck, $2, {j}, %pci;"
            " setp.lt.u64 %pcq, %pck, %pcn; shl.b64 %pcaddr, %pck, 7;"
            " add.u64 %pcaddr, %pcaddr, %pcbase; mov.u32 %pcv, 0;"
            " @%pcq ld.global.cg.L2::cache_hint.u32 %pcv, [%pcaddr], %pcpol;"
            " xor.b32 %pcacc, %pcacc, %pcv; }"
        )
    body.extend(
        [
            "  mad.lo.u64 %pci, $2, 8, %pci; bra PC_LOOP;",
            "PC_NEXT:",
            "  setp.eq.u32 %pcp, %pcacc, 0x9E3779B9;",
            "  @%pcp red.relaxed.gpu.global.or.b32 [$1+16], %pcacc;",
            "PC_DONE:",
            "}",
        ]
    )
    return "\n".join(body)


def _find_enclosing_kernel_and_module(ip: ir.InsertionPoint) -> tuple[str, ir.Operation]:
    """Walk up from ``ip`` to the enclosing ``cuda.kernel`` symbol name and ``gpu.module``."""
    op = ip.block.owner
    kernel_sym: str | None = None
    while op is not None:
        name = op.operation.name
        if name == "cuda.kernel" and kernel_sym is None:
            kernel_sym = ir.StringAttr(op.attributes["sym_name"]).value
        if name == "gpu.module":
            if kernel_sym is not None:
                return kernel_sym, op.operation
            break
        op = op.parent
    raise RuntimeError("code prefetch must be emitted inside a CuTeDSL @cute.kernel")


def _define_table(tab_sym: str, symbols: ir.SymbolTable, loc) -> None:
    external = ir.Attribute.parse("#llvm.linkage<external>")
    zero = ir.IntegerAttr.get(T.i64(), 0)
    if _SINK_SYM not in symbols:
        llvm.GlobalOp(T.i64(), _SINK_SYM, external, addr_space=1, alignment=8, value=zero, loc=loc)
    if tab_sym not in symbols:
        # Reserve the end relocation in scratch. The patcher moves it to word 1 only for native SASS.
        array_type = ir.Type.parse("!llvm.array<3 x i64>")
        table = llvm.GlobalOp(array_type, tab_sym, external, addr_space=1, alignment=8, loc=loc)
        with ir.InsertionPoint(table.initializer.blocks.append()):
            sink = llvm.mlir_addressof(llvm.PointerType.get(1), _SINK_SYM, loc=loc)
            sink_address = llvm.ptrtoint(T.i64(), sink, loc=loc)
            null_end = llvm.ConstantOp(T.i64(), zero, loc=loc).result
            array = llvm.mlir_undef(array_type, loc=loc)
            for i, value in enumerate((sink_address, null_end, sink_address)):
                array = llvm.insertvalue(array, value, [i], loc=loc)
            llvm.return_(arg=array, loc=loc)


def _define_reader(fn_sym: str, tab_sym: str, warps: int, stride: int, replicas: int, loc) -> None:
    fn = llvm.LLVMFuncOp(
        fn_sym,
        ir.TypeAttr.get(ir.Type.parse("!llvm.func<void (i64, i32)>")),
        linkage=ir.Attribute.parse("#llvm.linkage<internal>"),
        loc=loc,
    )
    block = fn.body.blocks.append(T.i64(), T.i32())
    with ir.InsertionPoint(block):
        rank, lane = block.arguments
        table = llvm.mlir_addressof(llvm.PointerType.get(1), tab_sym, loc=loc)
        width = _reader_lanes(cutlass.cute.arch.grid_dim(), warps, stride, replicas)
        llvm.inline_asm(
            None,
            [rank, table, width.ir_value(), lane],
            _prefetch_asm(warps, stride, replicas),
            "l,l,l,r",
            has_side_effects=True,
            loc=loc,
        )
        llvm.return_(loc=loc)


@dsl_user_op
def _prefetch_code(
    rank,
    *,
    warps: int = 1,
    stride: int = _DEFAULT_STRIDE,
    replicas: int = 1,
    first_warp: bool = True,
    loc=None,
    ip=None,
) -> None:
    """Prefetch the enclosing kernel's native ``.text`` into L2 from every ``stride``-th CTA.

    ``rank`` is the CTA's uniform rank (e.g. ``total_ctas - 1 - linear_cta`` so persistent
    grids count away from CTA 0). ``warps`` is the power-of-two number of calling warps per
    reader CTA. ``replicas`` (1 or 2) controls how many full passes over ``.text`` the
    reader CTAs partition themselves into (2 warms both L2s of a dual-die GPU). When
    ``first_warp`` is True, only the first ``warps`` linear warps participate; when False, the
    caller must already have branched to an aligned ``warps``-warp group
    (``first_warp_idx % warps == 0``). Requires SM80+ (``L2::evict_last``).
    """
    if not _is_power_of_two(warps) or warps > 32:
        raise ValueError(f"warps must be a power of two between 1 and 32, got {warps}")
    if not _is_power_of_two(stride):
        raise ValueError(f"stride must be a positive power of two, got {stride}")
    if replicas not in (1, 2):
        raise ValueError(f"replicas must be 1 or 2, got {replicas}")

    tables = _TRACED_TABLES.get()
    if tables is None:
        raise RuntimeError("prefetch_code=True requires compile_tvm_ffi to patch the native image")
    ip_cur = ip or ir.InsertionPoint.current
    kernel_sym, gpu_mod = _find_enclosing_kernel_and_module(ip_cur)
    tab_sym = f"{_TAB_PREFIX}{kernel_sym}"
    fn_sym = f"{PREFETCH_FN_PREFIX}{warps}_{stride}_{replicas}__{kernel_sym}"
    symbols = ir.SymbolTable(gpu_mod)
    with ir.InsertionPoint.at_block_begin(gpu_mod.regions[0].blocks[0]):
        _define_table(tab_sym, symbols, loc)
        if fn_sym not in symbols:
            _define_reader(fn_sym, tab_sym, warps, stride, replicas, loc)

    rank_ir = cutlass.Uint64(rank).ir_value(loc=loc, ip=ip_cur)
    with ip_cur:
        if stride > 1:
            zero = arith.ConstantOp(T.i64(), ir.IntegerAttr.get(T.i64(), 0), loc=loc).result
            mask = arith.ConstantOp(
                T.i64(), ir.IntegerAttr.get(T.i64(), stride - 1), loc=loc
            ).result
            rem = arith.AndIOp(rank_ir, mask, loc=loc).result
            cond = arith.CmpIOp(arith.CmpIPredicate.eq, rem, zero, loc=loc).result
        else:
            cond = arith.ConstantOp(T.bool(), ir.BoolAttr.get(True), loc=loc).result
        tx, ty, tz = cutlass.cute.arch.thread_idx(loc=loc)
        nx, ny, _ = cutlass.cute.arch.block_dim(loc=loc)
        tid = tx + nx * (ty + ny * tz)
        lanes = 32 * warps
        if first_warp:
            cond = arith.AndIOp(cond, (tid < lanes).ir_value(), loc=loc).result
        lane = (tid & (lanes - 1)).ir_value()
        if_op = scf.IfOp(cond, loc=loc)
        with ir.InsertionPoint(if_op.then_block):
            llvm.CallOp(
                None,
                [rank_ir, lane],
                [],
                [],
                callee=fn_sym,
                no_inline=True,
                loc=loc,
            )
            scf.YieldOp([], loc=loc)

    tables.add(tab_sym)


__all__ = [
    "PREFETCH_FN_PREFIX",
    "patch_object_cubins",
    "track_prefetch_code",
]
