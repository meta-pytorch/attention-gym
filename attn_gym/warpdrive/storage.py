"""Named per-CTA SMEM buffers and handle-stage views.

Declare buffers once and bind them to channels::

    self.smem_plan = SmemPlan()
    A = self.smem_plan.buffer("A", cutlass.BFloat16, align=1024)
    B = self.smem_plan.buffer("B", cutlass.BFloat16, align=1024)
    self.ab = Ring(4, Tma(stage_bytes), Umma, buffer={"A": A, "B": B})

Layouts bind at ``begin_roles(work=bound, layouts={"A": a_layout, ...})`` because they
usually depend on the entry point's tiled MMA. Buffers allocate in declaration order,
after the layer's barriers and TMEM bookkeeping. ``self.buffer("A")`` returns the whole tensor;
``h.data`` selects the handle's stage. Register partitions with
``end.views(A=StageView(tAsA, axis=1))`` and select them with ``h.view("A")``.
Both use ``h.index``; there is no separate cursor.

``overlaps=`` reuses another buffer's bytes without adding to SMEM accounting. Several
channels may bind one buffer. Each CTA owns a copy at the same offset, including in a
CTA pair where 2-CTA MMA reads the peer's operands. Buffered Threads/Warps-to-UMMA
handoffs default to a proxy fence and cluster-scope ordering so the pair's MMA issuer
sees both CTAs' writes. Binding does not supply peer addressing.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from cutlass import Boolean, Uint8, cute

from attn_gym.warpdrive.compat import TENSOR_CLASS, SmemAllocator, target_arch
from attn_gym.warpdrive.protocol import ProtocolError


@dataclass(eq=False)
class SmemBuffer:
    """A named SMEM buffer whose layout and swizzle bind at ``begin_roles``.

    ``overlaps`` reuses another buffer's bytes, starting at its first byte.
    """

    name: str
    dtype: type
    align: int = 16
    stage_axis: int = -1
    overlaps: SmemBuffer | None = None

    @property
    def root(self) -> SmemBuffer:
        return self if self.overlaps is None else self.overlaps.root


class SmemPlan:
    """Named per-CTA SMEM buffers, allocated by ``begin_roles`` in declaration order."""

    def __init__(self):
        self.buffers: dict[str, SmemBuffer] = {}

    def buffer(
        self,
        name: str,
        dtype: type,
        *,
        align: int = 16,
        stage_axis: int = -1,
        overlaps: SmemBuffer | None = None,
    ) -> SmemBuffer:
        """Declare a buffer, optionally sharing another buffer's bytes.

        ``stage_axis`` selects the stage mode (last by default, as in CUTLASS staged layouts).
        An ``overlaps`` buffer must fit in the root allocation and need no stricter alignment.
        """
        if not isinstance(name, str) or not name:
            raise ValueError(f"SMEM buffer name must be a non-empty str, got {name!r}")
        if name in self.buffers:
            raise ValueError(f"SMEM buffer {name!r} is already declared")
        if type(align) is not int or align <= 0 or align & (align - 1):
            raise ValueError(f"SMEM buffer {name}: align must be a power-of-two int, got {align!r}")
        if type(stage_axis) is not int:
            raise ValueError(f"SMEM buffer {name}: stage_axis must be an int, got {stage_axis!r}")
        if overlaps is not None:
            if not isinstance(overlaps, SmemBuffer):
                raise TypeError(f"SMEM buffer {name}: overlaps must be a SmemBuffer, got {type(overlaps).__name__}")
            if self.buffers.get(overlaps.name) is not overlaps:
                raise ProtocolError(f"SMEM buffer {name} overlaps {overlaps.name!r}, which is not in this plan")
            # SmemAllocator raises owned allocations to natural alignment. Recasting
            # a pointer for an alias does not, even if its element type is wider.
            root = overlaps.root
            available = max(root.align, root.dtype.width // 8)
            required = max(align, dtype.width // 8)
            if root.align % align or available % required:
                raise ValueError(
                    f"SMEM buffer {name} needs {required}-byte alignment, but it overlaps "
                    f"{root.name} (declared align={root.align})"
                )
        buf = SmemBuffer(name, dtype, align, stage_axis, overlaps)
        self.buffers[name] = buf
        return buf

    def __getitem__(self, name: str) -> SmemBuffer:
        if name not in self.buffers:
            raise ProtocolError(f"no SMEM buffer named {name!r} (have {sorted(self.buffers)})")
        return self.buffers[name]


@dataclass(frozen=True)
class StageView:
    """A tensor partition with the buffer's stage mode at ``axis``.

    ``end.views(A=StageView(tAsA, axis=1))`` binds it to channel buffer A;
    ``h.view("A")`` selects ``tAsA`` at ``h.index``.
    """

    tensor: object
    axis: int


@dataclass
class ResolvedBuffer:
    """A buffer's tensor and byte layout after ``begin_roles``.

    ``nbytes`` and ``stage_span`` are ``None`` when their layout facts are not static.
    ``stage_span(s)`` is a half-open byte range relative to the root buffer,
    or ``None`` for a stage outside the layout.
    """

    tensor: object
    nbytes: int | None
    stages: int | None
    stage_stride: int | None = None  # bytes between consecutive stages
    stage_bytes: int | None = None
    channels: list = field(default_factory=list)  # channel names binding this buffer
    base_ptr: object = None  # byte-0 pointer of the root allocation (unshifted when root has offset)

    def stage_span(self, stage: int) -> tuple[int, int] | None:
        if self.stages is None or not 0 <= stage < self.stages:
            return None
        if self.stage_stride is None or self.stage_bytes is None:
            return None
        start = stage * self.stage_stride
        return start, start + self.stage_bytes


def split_layout(layout):
    """Return ``(outer, inner, offset)`` for a plain or composed layout."""
    if isinstance(layout, cute.ComposedLayout):
        return layout.outer, layout.inner, layout.offset
    return layout, None, 0


def _swizzle_block_bytes(swizzle) -> int | None:
    """Byte alignment/granularity of a pointer swizzle (``None`` when unprovable)."""
    if swizzle is None:
        return 1
    if not isinstance(swizzle, cute.Swizzle):
        return None
    if not swizzle.num_bits:
        return 1
    # Sw<B,M,S> on a pointer (PDSL) XORs B byte-address bits starting at M (M-S for negative S).
    # It cannot move a byte across a 2**(M + max(0, -S) + B) boundary.
    return 1 << (swizzle.num_base + max(0, -swizzle.num_shift) + swizzle.num_bits)


def _swizzle_preserves_alignment(swizzle, block: int, elem: int, align: int, origin: int, modes: tuple) -> bool:
    if block == 1 or swizzle.num_shift <= 0:
        return True
    # The source bits XORed into the byte lane of an element must stay zero:
    # every byte address modulo period must be below limit.
    limit = 1 << (swizzle.num_base + swizzle.num_shift)
    period = min(block, elem) << swizzle.num_shift
    if limit >= period or elem >= period:
        return True
    if align % period:
        return False
    # The safe interval spans at most half a period, so any two safe neighbors
    # differ by the signed residue of their stride. Bound the resulting linear
    # layout at its two extreme corners, including carries between modes.
    lo = hi = origin * elem % period
    half = period // 2
    for n, stride in modes:
        if not isinstance(n, int) or not isinstance(stride, int):
            return False
        step = (stride * elem + half) % period - half
        lo += (n - 1) * min(0, step)
        hi += (n - 1) * max(0, step)
    return 0 <= lo and hi < limit


def check_smem_capacity(buffers: dict[str, SmemBuffer], resolved: dict[str, ResolvedBuffer], layer_bytes: int) -> None:
    """Raise if the plan and the layer's own ``layer_bytes`` cannot fit one CTA on the target.

    CuTeDSL compiles such a kernel and its launch then fails with CUDA_ERROR_INVALID_VALUE. The sum
    omits alignment padding, buffers of unknown size and what the kernel allocates later, so a
    kernel that passes can still exceed the limit.
    """
    plan_bytes = sum(r.nbytes or 0 for name, r in resolved.items() if buffers[name].overlaps is None)
    arch = target_arch()
    capacity = SmemAllocator.capacity_in_bytes(arch)
    if plan_bytes + layer_bytes > capacity:
        raise ValueError(
            f"SMEM plan needs at least {plan_bytes + layer_bytes} > {capacity} bytes per CTA on {arch} "
            f"({plan_bytes} in buffers, {layer_bytes} for barriers and layer state)"
        )


def allocate(smem, buf: SmemBuffer, layout, resolved: dict) -> ResolvedBuffer:
    """Allocate or alias one buffer and record its byte layout."""
    outer, inner, offset = split_layout(layout)
    is_composed = isinstance(layout, cute.ComposedLayout)
    if is_composed and (not isinstance(offset, int) or offset < 0):
        raise ProtocolError(f"SMEM buffer {buf.name}: composed layout offset must be a static int >= 0, got {offset!r}")
    width = 8 if buf.dtype is Boolean else buf.dtype.width  # Boolean occupies one byte in SMEM.
    if offset and (offset * width) % 8 != 0:
        raise ProtocolError(
            f"SMEM buffer {buf.name}: composed layout offset {offset} ({offset * width} bits) is not byte-aligned"
        )
    offset_bytes = (offset * width) // 8
    # cosize counts the distance spanned by negative strides, but does not move
    # the origin. Only a composed offset can put those coordinates inside the root.
    modes = tuple(zip(cute.flatten((outer.shape,)), cute.flatten((outer.stride,))))
    before = sum((n - 1) * -d for n, d in modes if isinstance(n, int) and isinstance(d, int) and d < 0)
    if before > offset:
        raise ProtocolError(f"SMEM buffer {buf.name}: layout reaches {before - offset} elements before the allocation")
    cosize = cute.cosize(outer)
    span_elems = (offset + cosize) if isinstance(cosize, int) else None
    nbits = span_elems * width if span_elems is not None else None
    # Ceiling to whole bytes so sub-byte layouts (e.g. 17 FP4 elements = 68 bits -> 9 B)
    # cannot silently round down and write past a smaller root allocation.
    nbytes = (nbits + 7) // 8 if nbits is not None else None

    swizzle = inner if is_composed else None
    block = _swizzle_block_bytes(swizzle)
    if block is None:
        raise ProtocolError(
            f"SMEM buffer {buf.name}: cannot bound physical footprint of composed inner layout {swizzle!r}"
        )
    if not _swizzle_preserves_alignment(swizzle, block, width // 8, buf.root.align, offset, modes):
        raise ProtocolError(f"SMEM buffer {buf.name}: swizzle {swizzle} can misalign {width // 8}-byte elements")
    phys_bytes = ((nbytes + block - 1) // block) * block if nbytes is not None else None

    if buf.overlaps is None:
        if buf.align % block != 0:
            raise ProtocolError(
                f"SMEM buffer {buf.name}: swizzle {swizzle} requires {block}-byte alignment, got align={buf.align}"
            )
        if phys_bytes is not None and nbytes is not None and phys_bytes > nbytes:
            raise ProtocolError(
                f"SMEM buffer {buf.name}: swizzle {swizzle} spans {phys_bytes} B, exceeding layout size {nbytes} B"
            )
        if offset == 0:
            tensor = smem.allocate_tensor(buf.dtype, outer, buf.align, swizzle)
            base_ptr = tensor.iterator
        else:
            if nbytes is None:
                raise ProtocolError(f"SMEM buffer {buf.name}: dynamic composed layout is not supported")
            raw_ptr = smem.allocate(max(nbytes, 1), max(buf.align, width // 8 if width >= 8 else 1))
            base_u8 = cute.recast_ptr(raw_ptr, None, dtype=Uint8)
            ptr = cute.recast_ptr(base_u8 + offset_bytes, swizzle, dtype=buf.dtype)
            tensor = TENSOR_CLASS(cute.make_tensor(ptr, outer), dtype=buf.dtype)
            base_ptr = base_u8
    else:
        root = resolved[buf.root.name]
        if buf.root.align % block != 0:
            raise ProtocolError(
                f"SMEM buffer {buf.name}: swizzle {swizzle} requires {block}-byte root alignment, "
                f"but {buf.root.name} has align={buf.root.align}"
            )
        if phys_bytes is not None and root.nbytes is not None and phys_bytes > root.nbytes:
            raise ProtocolError(
                f"SMEM buffer {buf.name} ({phys_bytes} B) overlaps {buf.root.name}, which has only {root.nbytes} B"
            )
        base_ptr = root.base_ptr
        if offset == 0:
            dtype = None if buf.dtype is base_ptr.dtype else buf.dtype
            ptr = cute.recast_ptr(base_ptr, swizzle, dtype)
        else:
            base_u8 = cute.recast_ptr(base_ptr, None, dtype=Uint8)
            ptr = cute.recast_ptr(base_u8 + offset_bytes, swizzle, dtype=buf.dtype)
        tensor = cute.make_tensor(ptr, outer)
        if buf.dtype is Boolean:
            tensor = TENSOR_CLASS(tensor, dtype=Boolean)

    rank = cute.rank(outer)
    axis = buf.stage_axis + rank if buf.stage_axis < 0 else buf.stage_axis
    if not 0 <= axis < rank:
        raise ProtocolError(f"SMEM buffer {buf.name}: stage_axis {buf.stage_axis} is outside its rank-{rank} layout")
    stages = cute.size(outer, mode=[axis])
    stage_mode = cute.get(outer, mode=[axis])  # rank-1 layouts have int shape/stride, not tuples
    stride = _stage_stride(stage_mode.shape, stage_mode.stride)
    out = ResolvedBuffer(tensor, nbytes, stages if isinstance(stages, int) else None, base_ptr=base_ptr)
    if isinstance(stages, int) and stride is not None and nbytes is not None and offset == 0:
        stride_bits = stride * width
        stage_stride = stride_bits // 8
        stage_bytes = nbytes - (stages - 1) * stage_stride
        if (
            stride_bits % 8 == 0
            and nbits % 8 == 0
            and 0 < stage_bytes <= stage_stride
            and stage_stride % block == 0
            and stage_bytes % block == 0
        ):
            out.stage_stride, out.stage_bytes = stage_stride, stage_bytes
    return out


def _stage_stride(shape, stride) -> int | None:
    """Return the element stride of the only non-unit stage submode.

    CUTLASS epilogue layouts can represent the stage mode as ``(1, n)``.
    """
    live = [d for n, d in zip(cute.flatten((shape,)), cute.flatten((stride,))) if n != 1]
    if len(live) != 1 or not isinstance(live[0], int):
        return None
    return live[0]


def stage_extent(tensor, axis: int, what: str) -> int:
    """Return the static stage extent; reject an invalid axis or dynamic extent."""
    rank = cute.rank(tensor)
    if rank == 1:
        raise ProtocolError(
            f"{what}: a rank-1 layout is all stage mode, so each stage would be one element; "
            "add a per-stage mode, e.g. (1, n)"
        )
    norm = axis + rank if axis < 0 else axis
    if not 0 <= norm < rank:
        raise ProtocolError(f"{what}: stage axis {axis} is outside a rank-{rank} tensor")
    extent = cute.size(tensor, mode=[norm])
    if not isinstance(extent, int):
        raise ProtocolError(f"{what}: the stage mode must be static, got extent {extent}")
    return extent


def project(tensor, axis: int, index, coord: tuple = ()):
    """Fix ``tensor``'s stage mode ``axis`` to ``index``.

    ``coord`` has one entry per other mode; ``None`` keeps that mode. Omit it to keep all.
    """
    rank = cute.rank(tensor)
    norm = axis + rank if axis < 0 else axis
    rest = list(coord) if coord else [None] * (rank - 1)
    if len(rest) != rank - 1:
        raise ProtocolError(f"a stage view of a rank-{rank} tensor takes {rank - 1} coordinates, got {len(rest)}")
    return tensor[(*rest[:norm], index, *rest[norm:])]
