# SPDX-License-Identifier: BSD-3-Clause

"""KDA forward loads of 16-bit Q/K/V projection views.

TMA requires 16-byte bases and pitches. At 8-byte alignment (e.g. a fused QKV+beta
projection at 12 heads) the same producer warp fills the same swizzled boxes with
``cp.async`` instead. The gate or diagonal still arrives by TMA: arm only its bytes,
plus one ``arrive.noinc`` per lane after all the projection copies of that stage.
All consumers read these boxes with ordinary shared loads after the same full wait.
"""

from enum import Enum

import cutlass
from cutlass import Int32, Int64, cute
from cutlass.cute.arch import inline_ptx

from attn_gym._backends.cute.utils import TMA_ALIGNMENT_BYTES, tensor_supports_tma
from attn_gym.linear._delta_rule.wd_support import KDA_QKV_ALIGNMENT
from attn_gym.warpdrive.kernel import WARP_SIZE
from attn_gym.warpdrive.primitives.ragged_tma import RaggedTma, ragged_load, segment_descriptors

from .common import KDA_B_T as B_T
from .ptx import swizzle_xor_128b
from .ragged import make_ragged_tmas


class Projection(Enum):
    """Load mechanism and minimum row alignment in bytes, shared by Q, K and V."""

    TMA = TMA_ALIGNMENT_BYTES
    CP_ASYNC = KDA_QKV_ALIGNMENT

    @classmethod
    def for_tensors(cls, q, k, v):
        return cls.TMA if all(tensor_supports_tma(x) for x in (q, k, v)) else cls.CP_ASYNC

    @property
    def tma(self) -> bool:
        return self is Projection.TMA

    @property
    def suffix(self) -> str:
        return "" if self.tma else f"_cp{self.value}"

    @property
    def full_counts(self) -> int:
        return 1 if self.tma else 1 + WARP_SIZE

    @property
    def override(self) -> dict | None:
        return None if self.tma else {"full_counts": self.full_counts}

    def make_loads(self, op, tensors, box, slots, keys, first_index=0):
        return make_ragged_tmas(op, tensors, box, slots, keys, first_index) if self.tma else tensors

    @staticmethod
    def descriptors(loads, end, key, moves_rows=True):
        tmas = tuple(x for x in loads if isinstance(x, RaggedTma))
        descs = iter(segment_descriptors(tmas, end, key, moves_rows) if tmas else ())
        return tuple(next(descs) if isinstance(x, RaggedTma) else None for x in loads)

    def load(self, src, dst, rows, coord, barrier, desc):
        if self.tma:
            ragged_load(src, dst, rows, coord, barrier, desc)
        else:
            _load_box(src, dst, rows, coord)

    def load_boxes(self, src, boxes, rows, head, barrier, desc, first_col=0):
        for col, box in enumerate(boxes):
            self.load(src, box, rows, (first_col + col, head), barrier, desc)

    def arrive(self, barrier):
        if not self.tma:
            cute.arch.cp_async_mbarrier_arrive_noinc(barrier)


@cute.jit
def _load_box(src, dst, rows, coord):
    """One warp copies two 128-byte rows per instruction, zero-filling the ragged tail."""
    start, valid = rows
    box, head = coord
    lane = cute.arch.lane_idx()
    elem_bytes = src.element_type.width // 8
    cols = 128 // elem_bytes
    lanes = 128 // KDA_QKV_ALIGNMENT
    rows_per_copy = WARP_SIZE // lanes
    col = (lane % lanes) * (KDA_QKV_ALIGNMENT // elem_bytes)
    # Full unrolling keeps every row address live in the load warp (128 B of stack at D=128).
    for i in cutlass.range(B_T // rows_per_copy, unroll=4):
        row = rows_per_copy * i + lane // lanes
        source = src.iterator + src.layout((Int64(start) + row, head, box * cols + col))
        dest = dst.iterator.toint() + elem_bytes * (row * cols + swizzle_xor_128b(row, col))
        inline_ptx(
            f"cp.async.ca.shared.global [$0], [$1], {KDA_QKV_ALIGNMENT}, $2;",
            read_only_args=[Int32(dest), source.toint(), Int32(row < valid) * KDA_QKV_ALIGNMENT],
        )
