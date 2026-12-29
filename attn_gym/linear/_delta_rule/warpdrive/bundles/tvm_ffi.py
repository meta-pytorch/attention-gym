# SPDX-License-Identifier: BSD-3-Clause

"""Fake tensor layouts shared by GDN and KDA bundle compiles."""

from collections.abc import Callable
from typing import Any

import cutlass
from cutlass import cute

from attn_gym.linear._delta_rule.gate import RawInputs
from attn_gym.warpdrive.cache import make_fake_compact_tensor, make_fake_strided_tensor

from ..common import WORK_ITEM_FIELDS
from ..scratch import SCRATCH_ALIGN


def paged_pool_signature(dtype: Any, extent: Callable, align: int):
    """Paged state rows promise the same byte alignment as their base (see paged_state_align)."""
    return make_fake_strided_tensor(
        dtype,
        tuple(extent() for _ in range(4)),
        stride_divisibility=align // (dtype.width // 8),
        assumed_align=align,
    )


def make_dynamic_signature_tensor(
    dtype: Any,
    rank: int,
    *,
    assumed_align: int = 16,
    use_int64_offsets: bool = False,
):
    """Match upstream ``mark_layout_dynamic(leading_dim=rank - 1)``: int64 outer strides
    with no divisibility promise. Only the extent width changes in the wide ABI.
    """
    if dtype is None:
        return None
    sym_int = cute.sym_int64 if use_int64_offsets else cute.sym_int
    return make_fake_strided_tensor(dtype, tuple(sym_int() for _ in range(rank)), assumed_align=assumed_align)


def make_packed_operand_signature(dtype: Any, rank: int, *, assumed_align: int = 16, use_int64_offsets: bool = False):
    """A ``[1, T, ...]`` token operand: ``make_dynamic_signature_tensor`` with a static size-one leading mode."""
    sym_int = cute.sym_int64 if use_int64_offsets else cute.sym_int
    return make_fake_strided_tensor(dtype, (1, *(sym_int() for _ in range(rank - 1))), assumed_align=assumed_align)


def token_rows(operand: cute.Tensor) -> cute.Tensor:
    """The ``[T, ...]`` rows of a ``[1, T, ...]`` operand, inside a ``@cute.jit`` host."""
    return operand[(0,) + (None,) * (cute.rank(operand) - 1)]


def make_raw_inputs_signature(bias_rank: int) -> RawInputs:
    """Gate parameters with ``dt_bias`` shaped ``[H]`` (rank 1, GDN) or ``[H, D]`` (rank 2, KDA)."""
    bias_shape = tuple(cute.sym_int() for _ in range(bias_rank))
    A_log, dt_bias = (
        make_fake_compact_tensor(cutlass.Float32, shape, assumed_align=4) for shape in (bias_shape[:1], bias_shape)
    )
    return RawInputs(A_log, dt_bias, cutlass.Float32(0))


def work_items_signature(rows: Any):
    return make_fake_compact_tensor(cutlass.Int32, (rows, WORK_ITEM_FIELDS))


def scratch_signature():
    """The byte allocation a launch views as its scratch buffers (``scratch.cute_views``)."""
    return make_fake_compact_tensor(cutlass.Uint8, (cute.sym_int64(),), assumed_align=SCRATCH_ALIGN)


def make_counter_signature(entries: Any = 1):
    """Create a compact int32 work-count or scheduler-counter signature."""
    return make_fake_compact_tensor(cutlass.Int32, (entries,), assumed_align=4)


def make_paged_route_signatures(sequences: Any, *, has_initial_state: bool):
    """Create the shared route and optional seed-mask signatures."""
    mask = make_fake_compact_tensor(cutlass.Uint8, (sequences,), assumed_align=1) if has_initial_state else None
    return make_counter_signature(sequences), mask
