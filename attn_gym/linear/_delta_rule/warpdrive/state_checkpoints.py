"""Selected-prefix stores at the existing FP32 state handoffs of the paged prefills."""

from typing import NamedTuple

import cutlass
from cutlass import cute

from attn_gym.linear._delta_rule.constants import DEFAULT_CHUNK_SIZE

from .bundles.tvm_ffi import make_counter_signature, make_dynamic_signature_tensor
from .kda_common import store_tmem_state


class CheckpointTensors(NamedTuple):
    state_pool: cute.Tensor
    checkpoint_positions: cute.Tensor
    checkpoint_slots: cute.Tensor


def make_checkpoint_signature(dtype, use_int64_offsets: bool) -> CheckpointTensors | None:
    """Optional [slots, H, V, K] pool (only element-aligned) and two int32 request vectors."""
    if dtype is None:
        return None
    pool = make_dynamic_signature_tensor(dtype, 4, assumed_align=dtype.width // 8, use_int64_offsets=use_int64_offsets)
    sequences = cute.sym_int()
    return CheckpointTensors(pool, make_counter_signature(sequences), make_counter_signature(sequences))


@cute.jit
def checkpoint_row(checkpoints: CheckpointTensors | None, routes, batch, length, head, row, start_in_sequence=0):
    """Resolve the request in this item's (start, start + length] interval, relative to its start."""
    result = None
    if cutlass.const_expr(checkpoints is not None):
        pos = checkpoints.checkpoint_positions[batch]
        slot = checkpoints.checkpoint_slots[batch]
        local = pos - start_in_sequence
        enabled = (routes[batch] > 0) & (slot > 0)
        valid = enabled & (local > 0) & (local <= length) & (pos % DEFAULT_CHUNK_SIZE == 0)
        result = (
            cutlass.select_(valid, local, -1),
            checkpoints.state_pool[cutlass.max(slot, 0), head, row, None],
        )
    return result


@cute.jit
def store_checkpoint(
    checkpoint,
    boundary,
    taddr,
    row_valid,
    first: cutlass.Constexpr[int],
    width: cutlass.Constexpr[int],
):
    """Read only columns this role owns, after its update wait and before it decays them again.

    The destination is independent of the running cache's dtype, alignment and slot stride.
    The TMEM loads stay outstanding: inside the chunk loop the same thread's state-operand
    ``tcgen05.st`` and its ``wait::st`` complete them (PTX ISA 9.7.18.6.2, assumption H4) before
    the operand-ready signal; at an item's end the caller waits (``tcgen05.wait::ld``) before its
    next signal.
    """
    if cutlass.const_expr(checkpoint is not None):
        position, dst = checkpoint
        if position == boundary:
            store_tmem_state(dst, taddr, row_valid, first, width, dst.element_type.width // 8)
