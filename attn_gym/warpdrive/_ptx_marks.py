"""What the compile writes into a kernel's code for the standalone PTX checks (``ptx_check``) to
read: the source locations of managed arrives and of a copy-drain audit site, and the respelled
arrives of a TMEM drain waiver."""

from collections.abc import Iterator
from contextlib import contextmanager

# CuTeDSL's MLIR bindings are imported where the compile marks code, so that ptx_check, which reads
# the spellings below, imports without CuTeDSL (an optional extra).

# warpdrive reserves these spellings for the waivers; code that writes one by hand opts out of the
# check it names (docs/warpdrive/dropping-down.md).
# unchecked("copy-drain") gives its S-to-T copy a location in this file.
UNCHECKED_COPY_DRAIN_FILE = "<warpdrive-unchecked-copy-drain>"
# unchecked("tmem-drain") respells each thread arrive inside its block with this state register,
# declared in a scope of its own; LLVM names no register %warpdrive_*.
TMEM_DRAIN_TAG = "%warpdrive_tmem_drain"


def _thread_arrive(op) -> bool:
    """``mbarrier.arrive`` and ``arrive_drop``, with their ``expect_tx`` and ``nocomplete`` forms."""
    return op.name.startswith("nvvm.mbarrier.arrive")


@contextmanager
def _new_ops(match) -> Iterator[list]:
    """Collect the operations (nested ones included) built inside the block that ``match``."""
    from cutlass._mlir import ir

    block = ir.InsertionPoint.current.block
    existing = {op.operation for op in block.operations}
    found: list = []
    yield found

    def collect(op: ir.Operation) -> ir.WalkResult:
        if match(op):
            found.append(op)
        return ir.WalkResult.ADVANCE

    for op in block.operations:
        if op.operation not in existing:
            op.operation.walk(collect)


@contextmanager
def locate_arrives(loc) -> Iterator[None]:
    """Give the thread mbarrier arrives built inside the block the location ``loc`` (None leaves
    theirs): line information, and the PTX checks reading it, then name the user's call rather than
    the layer that built them."""
    with _new_ops(_thread_arrive) as arrives:
        yield
    if loc is not None:
        for op in arrives:
            op.location = loc


@contextmanager
def mark_copy_drain_site(site: str, line: int) -> Iterator[None]:
    """Attach the audit location to the new S-to-T copy op, not its helper or its neighbors."""
    from cutlass._mlir import ir

    from attn_gym.warpdrive.protocol import ProtocolError

    def s2t_copy(op):
        return op.name == "cute.copy" and "!cute_nvgpu.atom.s2t_copy<" in str(op.operands[0].type)

    with _new_ops(s2t_copy) as copies:
        yield
    if len(copies) != 1:
        raise ProtocolError(
            f"unchecked('copy-drain') at {site} needs exactly one native S-to-T cute.copy; found {len(copies)}"
        )
    copies[0].location = ir.Location.file(UNCHECKED_COPY_DRAIN_FILE, line, 1)


def _respell(op, site: str) -> None:
    """Replace the arrive ``op`` with the same instruction, written as inline PTX whose state
    register is ``TMEM_DRAIN_TAG``, declared in a scope of its own. ptxas compiles it to the same
    code: the state is unused. The asm has side effects and clobbers memory, so LLVM moves no
    memory access, fence or other side effect across it, which the arrive's release needs. Only
    the form the managed signals and ``cute.arch.mbarrier_arrive`` emit for a CTA's own barrier is
    respelled: a release at CTA scope on a ``.shared`` address, with an optional count."""
    from cutlass._mlir import ir
    from cutlass._mlir.dialects import llvm

    from attn_gym.warpdrive.protocol import ProtocolError

    view = op.opview
    cta = "scope" not in op.attributes or "cta" in str(op.attributes["scope"])
    relaxed = "relaxed" in op.attributes and ir.BoolAttr(op.attributes["relaxed"]).value
    multicast = getattr(view, "multicastMask", None)
    if (
        op.name != "nvvm.mbarrier.arrive"
        or relaxed
        or not cta
        or multicast is not None
        or str(view.addr.type) != "!llvm.ptr<3>"
        or any(list(result.uses) for result in op.results)
    ):
        raise ProtocolError(
            f"unchecked('tmem-drain') at {site} encloses {op.name} on a {view.addr.type} address: it "
            "waives only a CTA-scope release arrive on the CTA's own barrier (cute.arch.mbarrier_arrive "
            "without a peer rank, or a managed Threads or Warps signal)"
        )
    count = view.count
    operands, address = ([view.addr, count], "[$0], $1") if count is not None else ([view.addr], "[$0]")
    asm = f"{{\n\t.reg .b64 {TMEM_DRAIN_TAG};\n\tmbarrier.arrive.shared.b64 {TMEM_DRAIN_TAG}, {address};\n\t}}"
    constraints = ",".join(["r"] * len(operands) + ["~{memory}"])
    with ir.InsertionPoint(op):
        llvm.inline_asm(None, operands, asm, constraints, has_side_effects=True, loc=op.location)
    op.erase()


@contextmanager
def respell_tmem_drain_arrives(site: str) -> Iterator[list]:
    """Respell the native thread mbarrier arrives built inside the block (``_respell``), which
    ``check_tmem_handoffs`` then skips as handing no TMEM to a tcgen05 side. Yields a list that
    holds those arrives when the block ends (empty for a block without one). An arrive written as
    inline PTX keeps its spelling, so the check still reads it."""
    with _new_ops(_thread_arrive) as arrives:
        yield arrives
    for op in arrives:
        _respell(op, site)
