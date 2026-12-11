"""SMEM box layouts and views, and single-CTA TMA copies, without multicast, between them and
tiles of a TMA coordinate tensor."""

import cutlass
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass import cute
from cutlass.cute.nvgpu import cpasync

from attn_gym.warpdrive.compat import LayoutEnum


def tma_partition_tiles(atom, smem, gmem, tile_rank: int = 3):
    """Partition SMEM and global tiles for a single-CTA TMA copy without multicast.

    The first ``tile_rank`` modes become ``(atom_v, rest_v)``; outer modes, such as stage
    or global tile indices, stay intact. Use rank 3 for ``(MMA, MMA_M, MMA_K)`` operands
    or rank 2 for ``(M, N)`` epilogue tiles and SMEM boxes. Either input may omit the outer modes.
    """
    return cpasync.tma_partition(
        atom,
        0,
        cute.make_layout(1),
        cute.group_modes(smem, 0, tile_rank),
        cute.group_modes(gmem, 0, tile_rank),
    )


def swizzled_box(dtype, rows: int, cols: int) -> cute.ComposedLayout:
    """The row-major ``(rows, cols)`` SMEM layout of one TMA box, swizzled by the widest atom
    that divides its rows' bytes (128-byte swizzle when rows are a multiple of 128 bytes)."""
    box = sm100_utils.make_smem_layout_epi(dtype, LayoutEnum.ROW_MAJOR, (rows, cols), 1)
    return cute.select(box, mode=[0, 1])


def box_shape(box) -> tuple:
    """The ``(rows, cols)`` of an SMEM box (tensor or layout)."""
    return cute.size(box, mode=[0]), cute.size(box, mode=[1])


@cute.jit
def smem_box(dtype: cutlass.Constexpr, addr, layout, align: cutlass.Constexpr[int] = 1024):
    """The ``layout`` SMEM tensor of ``dtype`` at the ``align``-byte aligned 32-bit shared
    address ``addr``."""
    ptr = cute.make_ptr(dtype, addr, cute.AddressSpace.smem, assumed_align=align)
    return cute.make_tensor(ptr, layout)


def boxes_at(dtype, addr, box, count: int):
    """``count`` SMEM boxes of the compact layout ``box`` laid end to end from the 1024-byte
    aligned shared address ``addr``; each box assumes the alignment its offset keeps."""
    box_bytes = cute.size(box) * dtype.width // 8
    align = min(1024, box_bytes & -box_bytes)
    return (smem_box(dtype, addr + i * box_bytes, box, align) for i in range(count))


def stage_boxes(ring, stage, box):
    """The boxes of layout ``box`` filling stage ``stage`` of a compact ``(elements, stages)``
    SMEM ring."""
    dtype = ring.element_type
    stage_elems = ring.shape[0]
    base = ring.iterator.toint() + stage * (stage_elems * dtype.width // 8)
    return boxes_at(dtype, base, box, stage_elems // cute.size(box))


@cute.jit
def tma_box_load(atom, gmem: cute.Tensor, smem: cute.Tensor, barrier, desc=None):
    """TMA the box ``gmem`` (a tile of ``atom``'s coordinate view) into ``smem``, completing
    on ``barrier``. ``desc``: a descriptor pointer to issue through instead of ``atom``'s."""
    s, g = tma_partition_tiles(atom, smem, gmem, cute.rank(smem))
    cute.copy(atom, g, s, tma_bar_ptr=barrier, tma_desc_ptr=desc)


@cute.jit
def tma_box_store(atom, smem: cute.Tensor, gmem: cute.Tensor, desc=None):
    """TMA-store the SMEM box ``smem`` to the tile ``gmem`` of ``atom``'s coordinate view;
    ``desc`` as in ``tma_box_load``."""
    s, g = tma_partition_tiles(atom, smem, gmem, cute.rank(smem))
    cute.copy(atom, s, g, tma_desc_ptr=desc)


def load_boxes(atom, src, boxes, barrier):
    """Load consecutive column boxes of the TMA coordinate view ``src`` into ``boxes``, completing
    on ``barrier``."""
    for col, dst in enumerate(boxes):
        tma_box_load(atom, cute.local_tile(src, box_shape(dst), (0, col)), dst, barrier)


def store_boxes(atom, boxes, dst):
    """TMA-store the SMEM ``boxes`` to consecutive column boxes of the TMA coordinate view
    ``dst``."""
    for col, src in enumerate(boxes):
        tma_box_store(atom, src, cute.local_tile(dst, box_shape(src), (0, col)))
