# Copyright (c) 2025 Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Ragged TMA loads and stores: per-segment clipping with descriptors based at each tensor.

TMA clips at tensor edges, not at the ends of the segments (sequences, groups) packed back to
back in a tensor. A packed ``(tokens, *rest)`` tensor viewed as ``(min(tokens, edge), *rest,
select)`` (``tail_view``), with the first and last modes both at the token stride and the base
at the tensor, clips a box of ``valid <= edge`` rows ending at token ``end >= edge`` at that
end: the box starts ``edge - valid`` rows into the first mode, so its rows past ``valid`` fall
outside it. Loads zero-fill those rows and stores drop them, as cuDNN's per-sequence
descriptors do, so no segment reads or writes another's tokens.

A box ending before token ``edge`` (only a segment ending before token ``edge`` has one) clips
only at token ``edge``, or the tensor's end if earlier. Its item gets a per-segment descriptor,
as cudnn-frontend's linear attention kernels build for every sequence: the issuing warp copies
the tensor's descriptor into a global slot and replaces its token and select extents with the
segment's end and 1. Every TMA issues through a descriptor address chosen once per item
(``segment_descriptors``): that slot, or the kernel parameter holding the shared descriptor, so
each site keeps one TMA path. Measured alternatives (GB300, the linear
attention kernels): a per-box branch slowed the load warps (8x4096 H32: GDN prefill +7%, GDN
bprop +4%, KDA bprop +10%); a second, per-item copy of the load loops cost up to 11% (KDA bprop
at d=64); rewriting the whole descriptor (``update_tma_descriptor``) in the cold branch cost
1-3% on the GDN chain kernels; and loading such boxes one row per TMA put 4096 TMAs on one tinv
CTA (73 -> 233 us).

Keep descriptor bases at the tensor. A base one box before it (the former ``edge_view``) made
gdn_bprop's Q/K/V/dO loads fault on GB300 (Xid 31, MMU ``FAULT_PDE ACCESS_TYPE_VIRT_READ`` at
exactly ``tensor - 64`` rows: a TMA load reads its descriptor's base page even when no box
element lies there) whenever a tensor started its mapping, a caching-allocator segment start or
a ``cuMemMap`` mapping with unmapped VA before it; the same tensors 1 MiB into a larger buffer
loaded fine. A base ``2**30`` rows early raised illegal addresses on loads outright, and on
stores (``UTMASTG``, "Warp Out of range Address") whenever another context on the GPU hit a
device-side assert while the kernel ran: kda_bprop's dq/dk/dv stores faulted in 8 of 11
full-suite runs that included the warpdrive invalid-offset subprocess tests and in 0 of 11
without them. PTX ISA 9.5 (5.5.3.3) also leaves an out-of-bounds access through a descriptor of
the large allocation class undefined unless the
``CU_DEVICE_ATTRIBUTE_TENSOR_MAP_LARGE_ALLOC_MIN_SIZE`` bytes (131072 where the class has an
effect) from its base are accessible, which nothing guarantees before a caller's tensor. A slot
copies the shared descriptor's allocation class (replacing only extents never clears it). With
the base at the tensor, that window lies inside the tensor when its storage is continuously
mapped: the encoder classes a ``tail_view`` by the tensor's span, not by its aliased modes'
product (measured on driver 580.126.20 with CuTeDSL 4.8.1: large exactly from 128 KiB, for the
plain tensor and its ``tail_view`` alike). Keeping the class matters for speed too: a small
descriptor's out-of-bounds box rows still issue memory requests, remapped to the last valid row,
which can make a few L2 slices the bottleneck.
"""

from typing import NamedTuple

import cutlass
import cutlass._mlir.dialects.cute as _cute_ir
import cutlass._mlir.dialects.cute_nvgpu as _cute_nvgpu_ir
import torch
from cutlass import cute
from cutlass.cute.arch import inline_ptx
from cutlass.cute.nvgpu import cpasync

from attn_gym.warpdrive import bounds
from attn_gym.warpdrive.cache import make_fake_compact_tensor
from attn_gym.warpdrive.primitives.tma_tiles import box_shape, tma_load, tma_store

DESCRIPTOR_WORDS = 16  # int64 words of one 128-byte TMA descriptor


@cute.jit
def tail_view(tensor: cute.Tensor, edge: cutlass.Constexpr[int]) -> cute.Tensor:
    """``(tokens, *rest)`` -> ``(min(tokens, edge), *rest, max(tokens - edge + 1, 1))``, the
    first and last modes at the token stride and the base at the tensor. ``tail_rows`` puts its
    clipping edge at a box's valid end ``box_end >= edge`` (rows past it zero-fill or drop, the
    slack past the last segment included); a box ending before token ``edge`` clips only
    there."""
    tokens = tensor.shape[0]
    shape = (cutlass.min(tokens, edge), *tensor.shape[1:], cutlass.max(tokens - edge + 1, 1))
    stride = (*tensor.stride, tensor.stride[0])
    return cute.make_tensor(tensor.iterator, cute.make_layout(shape, stride=stride))


@cute.jit
def tail_rows(rt: "RaggedTma", start, box_end):
    """The rows from token ``start`` of ``rt``'s TMA coordinate tensor, as a tensor whose row
    ``i`` is token ``start + i``: rows at or past token ``max(box_end, rt.edge)`` lie past the
    edge. ``box_end`` is the end of the issued box's valid rows, at most ``edge`` rows past the
    box's first row (``start``, or a later row a partition of the view adds); a later segment
    end would shift the box's first rows out of the view."""
    rank = cute.rank(rt.view)
    select = cutlass.max(box_end - rt.edge, 0)
    rows = rt.view[(None,) * (rank - 1) + (select,)]
    return cute.domain_offset((start - select,) + (0,) * (rank - 2), rows)


class RaggedTma(NamedTuple):
    """TMA boxes of ``edge`` rows of a packed ``(tokens, *rest)`` tensor, clipped at each box's
    segment end. ``atom`` and ``view`` are the ``tail_view`` descriptor and its TMA coordinates,
    ``slots`` is the ``(rows, DESCRIPTOR_WORDS)`` int64 global slot buffer (retaining its real
    ``rows`` extent for bounds checks), and ``region`` carries static ``edge``/``index`` and
    ``keys`` as ``make_layout((edge, keys), stride=(index, 0))``. Build with ``make_ragged_tma``."""

    atom: cute.CopyAtom
    view: cute.Tensor
    slots: cute.Tensor
    region: cute.Layout

    @property
    def edge(self) -> int:
        """Static box height and clipping edge; the slots have one row per short segment end."""
        return self.region.shape[0]

    @property
    def keys(self):
        return self.region.shape[1]

    @property
    def index(self) -> int:
        return self.region.stride[0]


def tma_slot_rows(tensors: int, edge: int, keys: int) -> int:
    """Rows of the ``(rows, DESCRIPTOR_WORDS)`` int64 slot buffer of a kernel with ``tensors``
    ragged tensors and ``keys`` item keys."""
    return tensors * edge * keys


def new_tma_slots(rows: int, device) -> torch.Tensor:
    """A slot buffer of ``rows`` descriptors (uninitialized: every slot is written before use).
    Kernels launched one after another may share one."""
    return torch.empty(max(rows, 1), DESCRIPTOR_WORDS, dtype=torch.int64, device=device)


def make_fake_tma_slots(rows=None):
    """The compile-time stand-in of a slot buffer of ``rows`` (default: a fresh symbolic
    extent) compact, 128-byte aligned descriptors."""
    rows = cute.sym_int() if rows is None else rows
    return make_fake_compact_tensor(cutlass.Int64, (rows, DESCRIPTOR_WORDS), assumed_align=DESCRIPTOR_WORDS * 8)


@cute.jit
def make_ragged_tma(
    op,
    tensor: cute.Tensor,
    box_layout,
    slots: cute.Tensor,
    keys,
    *,
    index: cutlass.Constexpr[int] = 0,
    num_multicast: cutlass.Constexpr[int] = 1,
) -> RaggedTma:
    """The ``RaggedTma`` of a ``(tokens, *rest)`` tensor moving SMEM boxes of layout
    ``box_layout`` (``edge`` rows, then the box's extents of the next modes) with TMA op ``op``
    and multicast factor ``num_multicast``, whose per-segment descriptors take ragged tensor
    ``index``'s ``keys`` item keys of the slot buffer ``slots``. Ragged tensors sharing a slot
    buffer in one launch take distinct indices with one ``edge`` and ``keys``, which keeps their
    regions disjoint. ``tokens`` must be dynamic or above ``edge``: a static select extent of 1
    leaves no descriptor dimension to clip. Tokens and the select mode must each keep a descriptor
    dimension of their own, which a box whose layout merges tokens with another mode does not
    give; ``segment_descriptors`` raises for such a tensor."""
    tiler = box_shape(box_layout)
    edge = tiler[0]
    if cutlass.const_expr(
        isinstance(slots.shape[0], int) and isinstance(keys, int) and (index + 1) * edge * keys > slots.shape[0]
    ):
        raise IndexError(
            f"ragged TMA slots buffer has {slots.shape[0]} rows, need at least {(index + 1) * edge * keys} "
            f"(index={index}, edge={edge}, keys={keys})"
        )
    atom, view = cpasync.make_tiled_tma_atom(
        op, tail_view(tensor, edge), box_layout, tiler, num_multicast=num_multicast
    )
    region = cute.make_layout((edge, cutlass.Int64(keys)), stride=(index, 0))
    return RaggedTma(atom, view, slots, region)


def _descriptor_type(space: cute.AddressSpace):
    # 64 bytes: the alignment of a descriptor kernel parameter (slots align to 128)
    return _cute_ir.PtrType.get(_cute_nvgpu_ir.TmaDescriptorTiledType.get(), space, 64)


@cutlass.dsl_user_op
def _shared_descriptor(rt: RaggedTma, *, loc=None, ip=None) -> cutlass.Int64:
    """The generic address of ``rt``'s shared descriptor (a kernel parameter)."""
    exec_atom = _cute_nvgpu_ir.atom_make_exec_tma(rt.atom._trait.value, loc=loc, ip=ip)
    ptr_type = _descriptor_type(cute.AddressSpace.generic)
    return _cute_nvgpu_ir.get_tma_desc_addr(ptr_type, exec_atom, loc=loc, ip=ip).toint()


@cutlass.dsl_user_op
def _descriptor_at(addr, space: cute.AddressSpace, *, loc=None, ip=None):
    """The descriptor pointer of address ``addr`` in ``space``."""
    value = cutlass.Int64(addr).ir_value(loc=loc, ip=ip)
    aligned = _cute_ir.assume(_cute_ir.ConstrainedIntType.get(64, 64), value, loc=loc, ip=ip)
    return _cute_ir.inttoptr(_descriptor_type(space), aligned, loc=loc, ip=ip)


def _clip_modes(rt: RaggedTma) -> tuple[int, int]:
    """A stride ``1@d`` of the coordinate tensor advances descriptor dimension ``d``.
    Token and select must each control a whole dimension, not share it with another mode."""
    strides = rt.view.stride
    modes = [s.mode for s in cute.flatten(strides) if isinstance(s, cute.ScaledBasis)]

    def descriptor_dim(stride):
        if (
            isinstance(stride, cute.ScaledBasis)
            and len(stride.mode) == 1
            and modes.count(stride.mode) == 1
            and stride.is_static()
            and stride.value == 1
        ):
            return stride.mode[0]
        raise NotImplementedError(f"ragged TMA modes not separate descriptor dims: {rt.view}")

    return descriptor_dim(strides[0]), descriptor_dim(strides[-1])


@cute.jit
def _write_descriptors(rts: tuple, end, key) -> tuple:
    """Each tensor's ``tensor[:end]`` tail-view descriptor in its slot ``(end, key)`` (``end <
    edge``: the shared one with token extent ``end`` and select extent 1); returns the slots'
    addresses."""
    gmem = cute.AddressSpace.gmem
    for rt in rts:
        bounds.check_index(end, rt.edge, "ragged TMA segment end")
        bounds.check_index(key, rt.keys, "ragged TMA slot key")
    descs = [
        _descriptor_at(
            rt.slots[
                (cutlass.Int64(rt.index * rt.edge) + cutlass.Int64(end)) * rt.keys + cutlass.Int64(key), None
            ].iterator.toint(),
            gmem,
        )
        for rt in rts
    ]
    with cute.arch.elect_one():
        for rt, desc in zip(rts, descs):
            tokens, select = _clip_modes(rt)
            cpasync.copy_tensormap(rt.atom, desc)
            replace = "tensormap.replace.tile.global_dim.global.b1024.b32 [$0], {}, $1;"
            inline_ptx(replace.format(tokens), read_only_args=[desc.toint(), cutlass.Int32(end)])
            inline_ptx(replace.format(select), read_only_args=[desc.toint(), cutlass.Int32(1)])
    cute.arch.sync_warp()
    inline_ptx("fence.proxy.tensormap::generic.release.cta;")
    for desc in descs:
        inline_ptx(
            "fence.proxy.tensormap::generic.acquire.cta [$0], 128;",
            read_only_args=[desc.toint()],
        )
    return tuple(desc.toint() for desc in descs)


@cute.jit
def segment_descriptors(rts: tuple, segment_end, key, moves_rows=True) -> tuple:
    """One descriptor pointer per ``RaggedTma`` of ``rts`` (one or more, of one ``edge``), for
    the ``tma_desc_ptr`` of the TMAs of an item of the segment ending at token ``segment_end``:
    the shared descriptors unless the item ``moves_rows`` and ``segment_end < edge``; then each
    tensor's descriptor clipped at ``segment_end``, written to its slot ``(segment_end, key)``.
    An item that issues no TMA through them passes ``moves_rows=False`` and writes no slot. All
    lanes of the warp that issues the item's TMAs call it, once per item.

    Ordering: one lane copies each tensor's descriptor into its slot and replaces the two
    extents (generic-proxy writes in program order), then the warp synchronizes; one
    tensormap-proxy release fence and each lane's acquire fence on every slot precede, in program
    order, every TMA the warp issues through them. A slot is written once per launch: the caller
    keeps ``key`` unique among the warps moving rows of segments ending at ``segment_end`` (a
    linear attention sequence that short has one chunk per head; a grouped GEMM group, one
    m-tile per n-tile; a multicast cluster, one key per CTA in the multicast group), and each warp
    writes its slot once and reads only its own. CTA scope suffices because those TMAs are this
    CTA's. Kernels sharing a slot buffer run one
    after another (stream order, or PDL with ``griddepcontrol.wait`` before any
    item, which waits for the previous grid and its TMAs to complete), so no slot is rewritten
    while a TMA reads it; under PDL that the wait also orders the earlier grid's tensormap-proxy
    reads before these generic writes is assumption E5 (``docs/warpdrive/guarantees.md``). One
    release fence covers all of an item's descriptors: each fence costs about a microsecond on
    the issuing warp."""
    edge = rts[0].edge
    if cutlass.const_expr(any(rt.edge != edge for rt in rts)):
        raise ValueError(f"segment_descriptors needs ragged TMAs of one edge: {rts}")
    addrs = tuple(_shared_descriptor(rt) for rt in rts)
    if moves_rows and segment_end < edge:
        addrs = _write_descriptors(rts, segment_end, key)
    return tuple(descriptor_at(addr) for addr in addrs)


def descriptor_at(addr):
    """The descriptor pointer, for a TMA's ``tma_desc_ptr``, at the generic integer address
    ``addr`` (an entry of ``segment_descriptors`` kept as an integer)."""
    return _descriptor_at(addr, cute.AddressSpace.generic)


@cute.jit
def _box_rows(rt: RaggedTma, box: cute.Tensor, rows, coord: tuple):
    """The coordinate tile of SMEM box ``box`` at the tokens ``rows = (start, valid)`` and
    ``coord`` of tensor modes ``1..R-1``: box indices for the box's modes past the first, then
    element coordinates of the modes the box leaves out."""
    start, valid = rows
    shape = box_shape(box)
    expected = cute.rank(rt.view) - 2  # view: (tokens, *modes 1..R-1, select)
    if cutlass.const_expr(len(coord) != expected):
        raise ValueError(f"ragged TMA coord {coord} needs {expected} entries, one per tensor mode after tokens")
    # local_tile takes coordinates past the box's modes as element indices
    return cute.local_tile(tail_rows(rt, start, start + valid), shape, (0, *coord))


@cute.jit
def ragged_load(
    rt: RaggedTma,
    dst: cute.Tensor,
    rows,
    coord: tuple,
    barrier,
    desc,
    *,
    multicast=None,
):
    """TMA the tokens ``rows = (start, valid)`` of a 2-D to 4-D tensor into the SMEM box ``dst``
    (``rt.edge`` rows, then the extents of the next box modes), completing on ``barrier``; rows
    ``>= valid`` load as zeros when ``valid`` is ``min(rt.edge, segment_end - start)`` for the
    ``segment_end`` given to ``segment_descriptors`` (the clip is the segment's end, not
    ``valid``). ``coord`` holds one entry per tensor mode after tokens, in mode
    order: the box index along each of the box's further modes (``(col_box,)`` for a 2-D box),
    then the element coordinate of each mode the box leaves out. The box spans tokens and the
    contiguous mode: a contiguous token mode would put the select mode at an illegal TMA stride,
    so 1-D data takes plain ``tma_load``. ``desc``: the item's ``segment_descriptors`` entry for
    ``rt`` (required: None issues through the shared descriptor, which clips a box ending before
    token ``rt.edge`` only there, so pass it only when no such box issues). ``multicast``: as in
    ``tma_load``."""
    tma_load(rt.atom, _box_rows(rt, dst, rows, coord), dst, barrier, desc, multicast=multicast)


@cute.jit
def ragged_store(rt: RaggedTma, src: cute.Tensor, rows, coord: tuple, desc):
    """TMA-store the SMEM box ``src`` to the tokens ``rows = (start, valid)`` at ``coord``;
    rows ``>= valid`` drop. ``rows``, ``coord`` and ``desc`` as in ``ragged_load``."""
    tma_store(rt.atom, src, _box_rows(rt, src, rows, coord), desc)


def ragged_load_boxes(rt: RaggedTma, boxes, rows, rest: tuple, barrier, desc, first_col=0, *, multicast=None):
    """``ragged_load`` the 2-D ``boxes`` from consecutive column boxes from ``first_col``, at
    coordinates ``rest`` of the modes after the columns."""
    for col, dst in enumerate(boxes):
        ragged_load(rt, dst, rows, (first_col + col, *rest), barrier, desc, multicast=multicast)


def ragged_store_boxes(rt: RaggedTma, boxes, rows, rest: tuple, desc, first_col=0):
    """``ragged_store`` the 2-D SMEM ``boxes`` to consecutive column boxes from ``first_col``, at
    coordinates ``rest`` of the modes after the columns."""
    for col, src in enumerate(boxes):
        ragged_store(rt, src, rows, (first_col + col, *rest), desc)
