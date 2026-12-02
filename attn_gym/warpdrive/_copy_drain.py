"""Mark one native S-to-T copy for the standalone PTX diagnostic."""

from collections.abc import Iterator
from contextlib import contextmanager

UNCHECKED_COPY_DRAIN_FILE = "<warpdrive-unchecked-copy-drain>"


@contextmanager
def mark_copy_drain_site(site: str, line: int) -> Iterator[None]:
    """Attach the audit location to the new S-to-T copy op, not its helper or its neighbors."""
    from cutlass._mlir import ir

    from attn_gym.warpdrive.protocol import ProtocolError

    block = ir.InsertionPoint.current.block
    existing = {op.operation for op in block.operations}
    yield
    copies: list[ir.Operation] = []

    def collect(op: ir.Operation) -> ir.WalkResult:
        if op.name == "cute.copy" and "!cute_nvgpu.atom.s2t_copy<" in str(op.operands[0].type):
            copies.append(op)
        return ir.WalkResult.ADVANCE

    for op in block.operations:
        if op.operation not in existing:
            op.operation.walk(collect)
    if len(copies) != 1:
        raise ProtocolError(
            f"unchecked('copy-drain') at {site} needs exactly one native S-to-T cute.copy; "
            f"found {len(copies)}"
        )
    copies[0].location = ir.Location.file(UNCHECKED_COPY_DRAIN_FILE, line, 1)
