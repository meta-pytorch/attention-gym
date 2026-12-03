"""Named per-CTA SMEM buffers and handle-stage views.

Declare buffers once and bind them to channels::

    self.smem_plan = SmemPlan()
    A = self.smem_plan.buffer("A", cutlass.BFloat16, align=1024)
    B = self.smem_plan.buffer("B", cutlass.BFloat16, align=1024)
    self.ab = Ring(4, Tma(stage_bytes), Umma, buffer={"A": A, "B": B})

Layouts bind at ``begin_roles(work=bound, layouts={"A": a_layout, ...})`` because they
usually depend on the entry point's tiled MMA. Buffers allocate in declaration order,
after the layer's barriers and payloads. ``self.buffer("A")`` returns the whole tensor;
``h.data`` selects the handle's stage. Register partitions with
``end.views(A=StageView(tAsA, axis=1))`` and select them with ``h.view("A")``.
Both use ``h.index``; there is no separate cursor.

``overlaps=`` reuses another buffer's bytes without adding to SMEM accounting. Several
channels may bind one buffer. Each CTA owns a copy at the same offset, including in a
CTA pair where 2-CTA MMA reads the peer's operands. Buffer bindings add no fences or
DSMEM publication; the channel's ``remote_scope`` and fences still govern ordering.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from cutlass import Boolean, cute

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
        overlaps: SmemBuffer | str | None = None,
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
            raise ValueError(
                f"SMEM buffer {name}: align must be a power-of-two int, got {align!r}"
            )
        if type(stage_axis) is not int:
            raise ValueError(f"SMEM buffer {name}: stage_axis must be an int, got {stage_axis!r}")
        if isinstance(overlaps, str):
            if overlaps not in self.buffers:
                raise ProtocolError(f"SMEM buffer {name} overlaps unknown buffer {overlaps!r}")
            overlaps = self.buffers[overlaps]
        if overlaps is not None:
            if self.buffers.get(overlaps.name) is not overlaps:
                raise ProtocolError(
                    f"SMEM buffer {name} overlaps {overlaps.name!r}, which is not in this plan"
                )
            if overlaps.root.align % align:
                raise ValueError(
                    f"SMEM buffer {name} needs {align}-byte alignment, but it overlaps "
                    f"{overlaps.root.name} ({overlaps.root.align}-byte aligned)"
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
    ``stage_span(s)`` is a half-open byte range relative to the root buffer.
    """

    buffer: SmemBuffer
    tensor: object
    nbytes: int | None
    stages: int | None
    stage_stride: int | None = None  # bytes between consecutive stages
    stage_bytes: int | None = None
    channels: list = field(default_factory=list)  # channel names binding this buffer

    def stage_span(self, stage: int) -> tuple[int, int] | None:
        if self.stage_stride is None or self.stage_bytes is None:
            return None
        start = stage * self.stage_stride
        return start, start + self.stage_bytes


def split_layout(layout):
    """Return ``(outer, swizzle)`` for a plain or composed layout."""
    if isinstance(layout, cute.ComposedLayout):
        return layout.outer, layout.inner
    return layout, None


def allocate(smem, buf: SmemBuffer, layout, resolved: dict) -> ResolvedBuffer:
    """Allocate or alias one buffer and record its byte layout."""
    outer, swizzle = split_layout(layout)
    if buf.overlaps is None:
        tensor = smem.allocate_tensor(buf.dtype, outer, buf.align, swizzle)
    else:
        parent = resolved[buf.overlaps.name]
        dtype = None if buf.dtype is parent.buffer.dtype else buf.dtype
        tensor = cute.make_tensor(cute.recast_ptr(parent.tensor.iterator, swizzle, dtype), outer)
    width = 8 if buf.dtype is Boolean else buf.dtype.width  # Boolean occupies one byte in SMEM.
    cosize = cute.cosize(outer)
    nbytes = cosize * width // 8 if isinstance(cosize, int) else None
    rank = cute.rank(outer)
    axis = buf.stage_axis + rank if buf.stage_axis < 0 else buf.stage_axis
    if not 0 <= axis < rank:
        raise ProtocolError(
            f"SMEM buffer {buf.name}: stage_axis {buf.stage_axis} is outside its rank-{rank} layout"
        )
    stages = cute.size(outer, mode=[axis])
    stage_mode = cute.get(outer, mode=[axis])  # rank-1 layouts have int shape/stride, not tuples
    stride = _stage_stride(stage_mode.shape, stage_mode.stride)
    out = ResolvedBuffer(buf, tensor, nbytes, stages if isinstance(stages, int) else None)
    if isinstance(stages, int) and stride is not None and nbytes is not None:
        stride_bits = stride * width
        stage_stride = stride_bits // 8
        stage_bytes = nbytes - (stages - 1) * stage_stride
        if (
            stride_bits % 8 == 0
            and cosize * width % 8 == 0
            and 0 < stage_bytes <= stage_stride
            and _preserves_stages(swizzle, buf.root.align, stage_stride, stage_bytes)
        ):
            out.stage_stride, out.stage_bytes = stage_stride, stage_bytes
    if buf.overlaps is not None:
        root = resolved[buf.root.name]
        if nbytes is not None and root.nbytes is not None and nbytes > root.nbytes:
            raise ProtocolError(
                f"SMEM buffer {buf.name} ({nbytes} B) overlaps {root.buffer.name}, which has only "
                f"{root.nbytes} B"
            )
    return out


def _preserves_stages(swizzle, align: int, stride: int, size: int) -> bool:
    """Whether pointer swizzling keeps a stage inside its outer layout's byte interval."""
    if swizzle is None:
        return True
    if not isinstance(swizzle, cute.Swizzle):
        return False
    if not swizzle.num_bits:
        return True
    # Sw<B,M,S> XORs B address bits starting at M (M-S for a negative shift). It cannot
    # move a byte across a block boundary above those bits. Check both ends of every stage.
    block = 1 << (swizzle.num_base + max(0, -swizzle.num_shift) + swizzle.num_bits)
    return all(n % block == 0 for n in (align, stride, size))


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
        raise ProtocolError(
            f"a stage view of a rank-{rank} tensor takes {rank - 1} coordinates, got {len(rest)}"
        )
    return tensor[(*rest[:norm], index, *rest[norm:])]
