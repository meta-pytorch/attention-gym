"""SMEM box layouts and views, and TMA copies between them and tiles of a TMA coordinate
tensor."""

from dataclasses import dataclass

import cutlass
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass import cute
from cutlass.cute.nvgpu import cpasync

from attn_gym.warpdrive.compat import LayoutEnum
from attn_gym.warpdrive.tma import record_multicast_split


@dataclass(frozen=True)
class TiledTma:
    """A tiled TMA ``CopyAtom`` paired with its constructor's ``num_multicast`` split.

    CuTeDSL drops ``num_multicast`` from the device atom's type across ``@cute.kernel``
    (NVIDIA/cutlass#4067). Passing a ``TiledTma`` carries that static factor across the
    launch boundary with no extra kernel argument; call ``unwrap()`` or the ``tma_*`` helpers
    after ``begin_roles()`` (which clears per-trace maps, as for ``Cluster.multicast``) so
    the split is recorded for warpdrive's TMA byte check (earlier calls fall back to
    ``unverified``).
    """

    atom: object
    num_multicast: int = 1

    def __post_init__(self):
        if type(self.num_multicast) is not int or self.num_multicast < 1:
            raise ValueError(f"num_multicast must be a positive int, got {self.num_multicast!r}")

    def __extract_mlir_values__(self):
        return self.atom.__extract_mlir_values__()

    def __new_from_mlir_values__(self, values):
        return TiledTma(self.atom.__new_from_mlir_values__(values), self.num_multicast)

    def unwrap(self):
        """Record this atom's multicast split on its device IR value and return the ``CopyAtom``."""
        record_multicast_split(self.atom, self.num_multicast)
        return self.atom


def wrap_tma(atom, num_multicast: int = 1) -> TiledTma:
    """Pair a tiled TMA ``CopyAtom`` with its constructor's ``num_multicast`` factor."""
    return TiledTma(atom, num_multicast)


def _unwrap_tma(atom):
    return atom.unwrap() if isinstance(atom, TiledTma) else atom


def tma_partition_tiles(atom, smem, gmem, tile_rank: int = 3, *, multicast=None):
    """Partition SMEM and global tiles for a TMA copy, non-multicast unless ``multicast`` (this
    CTA's share of a multicast mode, with ``coord`` and ``layout``, such as
    ``Cluster.multicast("n")``) splits each tile among the CTAs sharing it; the share must match
    the atom's multicast factor.

    The first ``tile_rank`` modes become ``(atom_v, rest_v)``; outer modes, such as stage
    or global tile indices, stay intact. Use rank 3 for ``(MMA, MMA_M, MMA_K)`` operands
    or rank 2 for ``(M, N)`` epilogue tiles and SMEM boxes. Either input may omit the outer modes.
    """
    atom = _unwrap_tma(atom)
    coord, layout = (0, cute.make_layout(1)) if multicast is None else (multicast.coord, multicast.layout)
    return cpasync.tma_partition(
        atom,
        coord,
        layout,
        cute.group_modes(smem, 0, tile_rank),
        cute.group_modes(gmem, 0, tile_rank),
    )


def swizzled_box(dtype, rows: int, cols: int) -> cute.ComposedLayout:
    """The row-major ``(rows, cols)`` SMEM layout of one TMA box, swizzled by the widest atom
    that divides its rows' bytes (128-byte swizzle when rows are a multiple of 128 bytes)."""
    box = sm100_utils.make_smem_layout_epi(dtype, LayoutEnum.ROW_MAJOR, (rows, cols), 1)
    return cute.select(box, mode=[0, 1])


def box_shape(box) -> tuple:
    """The extent of each mode of an SMEM box (tensor or layout): ``(rows, cols)`` for a 2-D
    box."""
    return tuple(cute.size(box, mode=[i]) for i in range(cute.rank(box)))


@cute.jit
def smem_box(dtype: cutlass.Constexpr, addr, layout, align: cutlass.Constexpr[int] = 1024):
    """The ``layout`` SMEM tensor of ``dtype`` at the ``align``-byte aligned 32-bit shared
    address ``addr``."""
    ptr = cute.make_ptr(dtype, addr, cute.AddressSpace.smem, assumed_align=align)
    return cute.make_tensor(ptr, layout)


def boxes_at(dtype, addr, box, count: int, align: int = 1024):
    """``count`` SMEM boxes of the compact layout ``box`` laid end to end from the ``align``-byte
    aligned shared address ``addr``; each box assumes the alignment its offset keeps."""
    box_bytes = cute.size(box) * dtype.width // 8
    align = min(align, box_bytes & -box_bytes)
    return (smem_box(dtype, addr + i * box_bytes, box, align) for i in range(count))


def stage_boxes(ring, stage, box):
    """The boxes of layout ``box`` filling stage ``stage`` of a compact ``(elements, stages)``
    SMEM ring."""
    dtype = ring.element_type
    stage_elems = ring.shape[0]
    base = ring.iterator.toint() + stage * (stage_elems * dtype.width // 8)
    return boxes_at(dtype, base, box, stage_elems // cute.size(box), min(1024, ring.iterator.alignment))


def tma_box(box, layout):
    """Move a box's swizzle to its pointer so the TMA destination has a static byte count."""
    return cute.make_tensor(cute.recast_ptr(box.iterator, layout.inner, box.element_type), layout.outer)


def tma_stage_boxes(ring, stage, layout):
    """The swizzled TMA destinations of one compact ring stage."""
    return (tma_box(box, layout) for box in stage_boxes(ring, stage, layout))


@cute.jit
def tma_load(atom, gmem: cute.Tensor, smem: cute.Tensor, barrier, desc=None, *, multicast=None):
    """TMA the box ``gmem`` (a tile of ``atom``'s coordinate view) into ``smem``, completing
    on ``barrier``. ``desc``: a descriptor pointer to issue through instead of ``atom``'s.
    ``multicast``: as in ``tma_partition_tiles``, with ``mask`` (None when not multicast)."""
    atom = _unwrap_tma(atom)
    s, g = tma_partition_tiles(atom, smem, gmem, cute.rank(smem), multicast=multicast)
    mcast = {} if cutlass.const_expr(multicast is None or multicast.mask is None) else {"mcast_mask": multicast.mask}
    cute.copy(atom, g, s, tma_bar_ptr=barrier, tma_desc_ptr=desc, **mcast)


@cute.jit
def tma_store(atom, smem: cute.Tensor, gmem: cute.Tensor, desc=None):
    """TMA-store the SMEM box ``smem`` to the tile ``gmem`` of ``atom``'s coordinate view;
    ``desc`` as in ``tma_load``."""
    atom = _unwrap_tma(atom)
    s, g = tma_partition_tiles(atom, smem, gmem, cute.rank(smem))
    cute.copy(atom, s, g, tma_desc_ptr=desc)


def tma_load_boxes(atom, src, boxes, barrier, *, multicast=None):
    """Load consecutive 2-D column boxes of the TMA coordinate view ``src`` into ``boxes``, completing
    on ``barrier``; ``multicast`` as in ``tma_load``."""
    for col, dst in enumerate(boxes):
        tma_load(atom, cute.local_tile(src, box_shape(dst), (0, col)), dst, barrier, multicast=multicast)


def tma_store_boxes(atom, boxes, dst):
    """TMA-store the SMEM ``boxes`` to consecutive 2-D column boxes of the TMA coordinate view
    ``dst``."""
    for col, src in enumerate(boxes):
        tma_store(atom, src, cute.local_tile(dst, box_shape(src), (0, col)))
