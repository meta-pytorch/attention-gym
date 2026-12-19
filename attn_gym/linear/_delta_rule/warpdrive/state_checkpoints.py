"""Selected-prefix stores at the existing FP32 state handoffs of the paged prefills."""

from typing import NamedTuple

import cutlass
from cutlass import Int32, cute

from attn_gym._backends.cute.device import upper_bound
from attn_gym.linear._delta_rule.constants import DEFAULT_CHUNK_SIZE

from .bundles.tvm_ffi import make_counter_signature, make_dynamic_signature_tensor
from .common import resolve_paged_state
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


# NOTE [Boundary commit]: replay keeps each pool slot at its sequence's last complete
# 64-token boundary and the replay cache holds the tokens after it, so a paged forward with
# ``commit_boundary`` stores that boundary instead of the exit state. A boundary strictly inside
# a sequence reuses the checkpoint store; a sequence ending on one keeps the exit store; a
# sequence without a complete chunk leaves a resumed slot untouched and zeroes a fresh one.
# The fused Triton recurrence (``COMMIT_BOUNDARY`` in kda/fwd/triton/chunk_delta_h.py) follows
# the same contract. A chain commits its own checkpoint bits, which can differ from the uncut
# scan's rounding (batch_invariant pins the uncut scan). The piece containing the boundary
# writes the dense FP32 seed buffer instead of the last piece writing its exit state. With no
# boundary the gathered seed stays put: the scatter skips resumed slots and stores fresh zeros.
@cute.jit
def commit_position(active, length):
    """The last complete boundary strictly inside an active sequence, else -1; see NOTE [Boundary
    commit]."""
    boundary = length - length % DEFAULT_CHUNK_SIZE
    return cutlass.select_(active & (boundary > 0) & (boundary < length), boundary, -1)


@cute.jit
def paged_commit(
    enabled: cutlass.Constexpr[bool], state_out, state_indices, has_initial_state, batch, length, head, row
):
    """The ``store_checkpoint`` target of ``commit_position`` for row ``row`` of a
    ``[slots, H, V, K]`` pool, or None when disabled."""
    result = None
    if cutlass.const_expr(enabled):
        slot, active, _, _ = resolve_paged_state(batch, state_indices, has_initial_state)
        result = commit_position(active, length), state_out[slot, head, row, None]
    return result


@cute.jit
def piece_sequence(cu_seqlens, start):
    """Locate a nonempty piece by its first token, excluding the end sentinel."""
    return upper_bound(cu_seqlens, start, Int32(1), Int32(cu_seqlens.shape[0]) - 1) - 1


@cute.jit
def chain_commit(cu_seqlens, start):
    """The sequence's boundary relative to this piece's start, and its dense row.

    Only positive tile ends match, so a cut on the boundary commits the preceding piece's
    exit, not the next piece's seed. Only the last piece can have a padded tile end, which
    lies past the sequence end and therefore cannot match a complete boundary.
    """
    batch = piece_sequence(cu_seqlens, start)
    begin = Int32(cu_seqlens[batch])
    end = Int32(cu_seqlens[batch + 1])
    return end - start - (end - begin) % DEFAULT_CHUNK_SIZE, batch


@cute.jit
def item_checkpoint_row(
    checkpoints: CheckpointTensors | None,
    routes,
    cu_seqlens,
    chained: cutlass.Constexpr[bool],
    batch,
    start,
    length,
    head,
    row,
):
    """``checkpoint_row`` of a prefill item covering tokens ``[start, start + length)``. A chain
    item's ``batch`` is a piece slot: find its sequence among the starts of ``cu_seqlens`` (not
    the end sentinel) and test the piece's interval of it."""
    offset = 0
    if cutlass.const_expr(checkpoints is not None and chained):
        batch = piece_sequence(cu_seqlens, start)
        offset = start - Int32(cu_seqlens[batch])
    return checkpoint_row(checkpoints, routes, batch, length, head, row, offset)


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
    """
    if cutlass.const_expr(checkpoint is not None):
        position, dst = checkpoint
        if position == boundary:
            store_tmem_state(dst, taddr, row_valid, first, width, dst.element_type.width // 8)
