"""Invert sparse MLA gathers and reduce per-occurrence gradients in a fixed FP32 order."""

from dataclasses import dataclass

import cutlass
import torch
from cuda.bindings import driver as cuda
from cutlass import Float32, Int32, Int64, const_expr, cute

from attn_gym.warpdrive import Local, OneShot, Raster, WarpSpecialized, WorkCursor, WorkStream, role
from attn_gym.warpdrive.cache import compile_tvm_ffi, jit_cache, make_fake_compact_tensor
from attn_gym.warpdrive.cache.target import compile_target_scope, detect_cuda_compile_target, get_compile_target


@dataclass(frozen=True)
class ReduceParams:
    partials: cute.Tensor
    order: cute.Tensor
    keys: cute.Tensor
    starts: cute.Tensor
    out: cute.Tensor


class OccurrenceReduceKernel(WarpSpecialized):
    """One CTA per dV row or one warp per dK row, independent of the scatter's CLC schedule.

    Skew can put millions of duplicate occurrences on one key. First collapse each aligned
    1024-entry run of a single key in place, into its first occurrence. Then sum each key's
    unaligned ends and the collapsed runs between them, in order. The two launches touch
    disjoint rows within each pass; only the second pass reads the first pass's result.
    """

    CHUNK = 1024

    def __init__(self, dim: int, *, chunks: bool = False, accumulate: bool = False):
        assert dim in (64, 512)
        self.vec = 4 if dim == 512 else 2
        self.vecs_per_row = dim // self.vec
        self.rows = 128 // self.vecs_per_row
        self.chunks = chunks
        self.accumulate = accumulate
        self.work = WorkStream(mapping=Raster(), schedule=OneShot(grid="1d"))

    def _vec(self, tensor, row, col):
        return cute.local_tile(tensor, (self.vec,), (Int64(row) * self.vecs_per_row + col,))

    @cute.jit
    def _add_span(
        self,
        params: ReduceParams,
        acc: cute.Tensor,
        col: Int32,
        start: Int32,
        stop: Int32,
        step: cutlass.Constexpr[int],
    ):
        # Issue independent loads ahead of the dependent FP32 adds without reassociating them.
        pos = start
        while pos + 8 * step <= stop:
            for i in cutlass.range_constexpr(8):
                v = self._vec(params.partials, params.order[pos + i * step], col).load()
                acc.store(acc.load() + v)
            pos += 8 * step
        while pos < stop:
            v = self._vec(params.partials, params.order[pos], col).load()
            acc.store(acc.load() + v)
            pos += step

    @role(range(4))
    @cute.jit
    def reduce(self, params: ReduceParams, local: Local, work: WorkCursor):
        while work.valid:
            tile, _, _ = work.item
            row = tile * self.rows + local.tid // self.vecs_per_row
            col = local.tid % self.vecs_per_row
            acc = cute.make_rmem_tensor((self.vec,), Float32)
            acc.fill(Float32(0.0))
            if const_expr(self.chunks):
                start = row * self.CHUNK
                stop = start + self.CHUNK
                if stop <= params.order.shape[0]:
                    key = params.keys[start]
                    if (key >= 0) & (key < params.starts.shape[0] - 1) & (key == params.keys[stop - 1]):
                        self._add_span(params, acc, col, start, stop, 1)
                        self._vec(params.partials, params.order[start], col).store(acc.load())
            elif row < params.starts.shape[0] - 1:
                pos = params.starts[row]
                stop = params.starts[row + 1]
                dst = self._vec(params.out, row, col)
                if const_expr(self.accumulate):
                    acc.store(dst.load())
                first_chunk = (pos + self.CHUNK - 1) // self.CHUNK * self.CHUNK
                end_chunks = stop // self.CHUNK * self.CHUNK
                if first_chunk < end_chunks:
                    self._add_span(params, acc, col, pos, first_chunk, 1)
                    self._add_span(params, acc, col, first_chunk, end_chunks, self.CHUNK)
                    pos = end_chunks
                self._add_span(params, acc, col, pos, stop, 1)
                dst.store(acc.load())
            work.advance()
        return work

    @cute.jit
    def __call__(
        self,
        partials: cute.Tensor,
        order: cute.Tensor,
        keys: cute.Tensor,
        starts: cute.Tensor,
        out: cute.Tensor,
        stream: cuda.CUstream,
    ):
        rows = order.shape[0] // self.CHUNK if const_expr(self.chunks) else starts.shape[0] - 1
        bound = self.work.bind(((rows + self.rows - 1) // self.rows, 1, 1))
        self.kernel(ReduceParams(partials, order, keys, starts, out), bound).launch(
            **self.launch_config(bound), stream=stream
        )

    @cute.kernel
    def kernel(self, params: ReduceParams, bound):
        self.begin_roles(work=bound)
        self.run_roles(params)


@jit_cache
def compile_reduce_occ(op: OccurrenceReduceKernel):
    visits = cute.sym_int()
    return compile_tvm_ffi(
        op,
        make_fake_compact_tensor(Float32, (cute.sym_int64(),), assumed_align=16),
        make_fake_compact_tensor(Int32, (visits,), assumed_align=4),
        make_fake_compact_tensor(Int32, (visits,), assumed_align=4),
        make_fake_compact_tensor(Int32, (cute.sym_int(),), assumed_align=4),
        make_fake_compact_tensor(Float32, (cute.sym_int64(),), assumed_align=16),
        name="sparse_mla_reduce_occ",
        gpu_arch=get_compile_target().gpu_arch,
    )


def invert_indices(indices: torch.Tensor, seqlen_k: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Keep duplicate positions in query-major order; lower bounds exclude negative and positive OOB keys."""
    if indices.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"Per-occurrence inverse requires int32 or int64 indices, got {indices.dtype}")
    if seqlen_k < 0 or seqlen_k >= 2**31 - 1:
        raise ValueError(f"Per-occurrence inverse requires 0 <= seqlen_k < 2**31 - 1, got {seqlen_k}")
    flat = indices.reshape(-1)
    if flat.dtype == torch.int64:
        flat = torch.where((flat >= 0) & (flat < seqlen_k), flat, -1).to(torch.int32)
    keys, order = torch.sort(flat, stable=True)
    boundaries = torch.arange(seqlen_k + 1, dtype=torch.int32, device=indices.device)
    starts = torch.searchsorted(keys, boundaries, out_int32=True)
    return order.int(), keys, starts


def reduce_occurrences(
    partials: torch.Tensor,
    inverse: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    out: torch.Tensor,
    *,
    accumulate: bool,
    checked: bool,
) -> None:
    """Reduce only the slots gathered by each key, including the existing gradient if supplied."""
    order, keys, starts = inverse
    if partials.ndim < 2 or out.ndim < 2:
        raise ValueError("Per-occurrence reduction requires at least 2D partials and output tensors")
    dim = partials.shape[-1]
    if dim not in (64, 512):
        raise ValueError(f"Per-occurrence reduction requires partial width 64 or 512, got {dim}")
    if out.shape[-1] != dim:
        raise ValueError(f"Per-occurrence reduction width mismatch: partials={dim}, out={out.shape[-1]}")
    if partials.dtype != torch.float32 or out.dtype != torch.float32:
        raise ValueError("Per-occurrence reduction requires FP32 partials and output")
    if not partials.is_contiguous() or not out.is_contiguous():
        raise ValueError("Per-occurrence reduction requires contiguous partials and output")
    if partials.data_ptr() % 16 or out.data_ptr() % 16:
        raise ValueError("Per-occurrence reduction requires 16-byte aligned FP32 partials and output")
    if order.dtype != torch.int32 or keys.dtype != torch.int32 or starts.dtype != torch.int32:
        raise ValueError("Per-occurrence reduction requires int32 inverse metadata")
    if order.ndim != 1 or keys.ndim != 1 or starts.ndim != 1 or order.shape != keys.shape or starts.numel() < 1:
        raise ValueError("Per-occurrence reduction requires 1D matching (order, keys) and non-empty starts")
    if not order.is_contiguous() or not keys.is_contiguous() or not starts.is_contiguous():
        raise ValueError("Per-occurrence reduction requires contiguous inverse metadata")
    if not (partials.device == out.device == order.device == keys.device == starts.device):
        raise ValueError("Per-occurrence reduction requires all tensors on the same device")
    expected_partials = order.numel() * dim
    expected_out = (starts.numel() - 1) * dim
    if partials.numel() != expected_partials:
        raise ValueError(f"Per-occurrence partials size mismatch: expected {expected_partials}, got {partials.numel()}")
    if out.numel() != expected_out:
        raise ValueError(f"Per-occurrence output size mismatch: expected {expected_out}, got {out.numel()}")
    with compile_target_scope(detect_cuda_compile_target(out.device.index)):
        for chunks in (True, False):
            if chunks and order.numel() < OccurrenceReduceKernel.CHUNK:
                continue
            op = OccurrenceReduceKernel.get_or_build(
                dim, chunks=chunks, accumulate=accumulate and not chunks, checked=checked
            )
            compile_reduce_occ(op)(partials.view(-1), order, keys, starts, out.view(-1))
