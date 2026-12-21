# Copyright (c) 2025 Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Deterministic per-worker FP32 private-slice reduction for warpdrive sparse backward kernels.

Backward kernels running under :class:`~attn_gym.warpdrive.TilePersistent` (``axis="x"``) write
gradients into per-worker private FP32 slices ``accum[worker, 0:num_elems]`` and finish with
:func:`reduce_deterministic_accum`, which sums ``worker = 0, 1, ..., num_workers - 1`` in fixed
ascending order with 128-bit ``TensorSSA`` vector loads and 64-bit slice addressing.
"""

from dataclasses import dataclass

import cutlass
import torch
from cuda.bindings import driver as cuda
from cutlass import Float32, Int32, Int64, cute

from attn_gym._backends.cute.utils import TMA_ALIGNMENT_BYTES, cute_dtype
from attn_gym._backends.device import initialized_cuda_device
from attn_gym.warpdrive import Local, OneShot, Raster, WarpSpecialized, WorkCursor, WorkStream, role
from attn_gym.warpdrive.cache import compile_tvm_ffi, jit_cache, make_fake_compact_tensor
from attn_gym.warpdrive.cache.target import compile_target_scope, detect_compile_target, get_compile_target

DEFAULT_WORKSPACE_BUDGET_BYTES = 256 * 1024 * 1024  # 256 MiB per gradient buffer


def _tensor_byte_span(t: torch.Tensor, nbytes: int | None = None) -> tuple[int, int] | None:
    """Return the reachable [lo, hi) device byte span of t (or explicit nbytes)."""
    if nbytes is not None:
        if nbytes <= 0:
            return None
        start = t.data_ptr()
        return start, start + nbytes
    if t.numel() == 0:
        return None
    itemsize = t.element_size()
    lo_off = 0
    hi_off = 0
    for size, stride in zip(t.shape, t.stride(), strict=True):
        if size > 1:
            delta = (size - 1) * stride
            if delta < 0:
                lo_off += delta
            else:
                hi_off += delta
    base = t.data_ptr()
    return base + lo_off * itemsize, base + (hi_off + 1) * itemsize


def has_internal_overlap(t: torch.Tensor) -> bool:
    """Return whether two distinct indices in t map to the same storage element."""
    if t.numel() <= 1:
        return False
    dims = [(abs(stride), size) for size, stride in zip(t.shape, t.stride(), strict=True) if size > 1]
    dims.sort()
    span = 1
    for stride, size in dims:
        if stride < span:
            return True
        span += (size - 1) * stride
    return False


def tensors_overlap(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    a_nbytes: int | None = None,
    b_nbytes: int | None = None,
) -> bool:
    """Return whether the reachable byte spans of a and b overlap on the same device."""
    if a.device != b.device:
        return False
    span_a = _tensor_byte_span(a, a_nbytes)
    span_b = _tensor_byte_span(b, b_nbytes)
    if span_a is None or span_b is None:
        return False
    return span_a[0] < span_b[1] and span_b[0] < span_a[1]


def choose_det_num_workers(
    total_items: int,
    max_workers: int,
    slice_elems: int,
    *,
    workspace_budget_bytes: int = DEFAULT_WORKSPACE_BUDGET_BYTES,
) -> int:
    """Choose deterministic worker count bounded by work items, SM count, and FP32 workspace.

    Guarantees at least 1 worker and never exceeds ``min(total_items, max_workers)`` when
    ``total_items > 0``.
    """
    if total_items <= 0 or max_workers <= 0:
        return 1
    slice_bytes = max(slice_elems * 4, 1)
    budget_workers = max(workspace_budget_bytes // slice_bytes, 1)
    return max(1, min(total_items, max_workers, budget_workers))


@dataclass(frozen=True)
class ReduceParams:
    accum: cute.Tensor  # (num_workers * num_elems,) float32, contiguous
    out: cute.Tensor  # (num_elems,) out_dtype, contiguous
    num_workers: Int32
    num_elems: Int64


class DeterministicAccumReduceKernel(WarpSpecialized):
    """Single-role warpdrive kernel that sums ``accum[0..W-1, :]`` in fixed worker order."""

    THREADS = 128
    VEC = 4  # 128-bit FP32 vector load width
    ELEMS_PER_CTA = THREADS * VEC  # 512 elements per CTA

    def __init__(self, out_dtype: type, *, accumulate: bool = False):
        self.out_dtype = out_dtype
        self.accumulate = accumulate
        self.work = WorkStream(mapping=Raster(), schedule=OneShot(grid="1d"))

    @role(range(4))
    @cute.jit
    def reduce(self, params: ReduceParams, local: Local, work: WorkCursor):
        while work.valid:
            cta_idx, _, _ = work.item
            base = Int64(cta_idx) * Int64(self.ELEMS_PER_CTA) + Int64(local.tid) * Int64(self.VEC)
            num_elems = params.num_elems
            num_workers = params.num_workers

            if (num_elems & Int64(3)) == Int64(0) and base + Int64(self.VEC) <= num_elems:
                vec_idx = base >> Int64(2)
                slice_vecs = num_elems >> Int64(2)
                acc = cute.make_rmem_tensor((4,), Float32)
                if cutlass.const_expr(self.accumulate):
                    if cutlass.const_expr(self.out_dtype is cutlass.Float32):
                        acc.store(cute.local_tile(params.out, (4,), (vec_idx,)).load())
                    else:
                        for k in cutlass.range_constexpr(self.VEC):
                            acc[k] = Float32(params.out[base + Int64(k)])
                else:
                    acc.fill(Float32(0.0))
                w = Int32(0)
                while w < num_workers:
                    v = cute.local_tile(params.accum, (4,), (Int64(w) * slice_vecs + vec_idx,)).load()
                    acc.store(acc.load() + v)
                    w = w + 1
                if cutlass.const_expr(self.out_dtype is cutlass.Float32):
                    cute.local_tile(params.out, (4,), (vec_idx,)).store(acc.load())
                else:
                    for k in cutlass.range_constexpr(self.VEC):
                        params.out[base + Int64(k)] = self.out_dtype(acc[k])
            elif base < num_elems:
                for k in cutlass.range_constexpr(self.VEC):
                    idx = base + Int64(k)
                    if idx < num_elems:
                        acc_s = Float32(params.out[idx]) if cutlass.const_expr(self.accumulate) else Float32(0.0)
                        w = Int32(0)
                        while w < num_workers:
                            acc_s = acc_s + params.accum[Int64(w) * num_elems + idx]
                            w = w + 1
                        params.out[idx] = self.out_dtype(acc_s)

            work.advance()
        return work

    @cute.jit
    def __call__(
        self,
        accum: cute.Tensor,
        out: cute.Tensor,
        num_workers: Int32,
        stream: cuda.CUstream,
    ):
        # cute.size() preserves the 64-bit ABI width; out.shape[0] narrows to int32 on CuTeDSL 4.8.
        num_elems = Int64(cute.size(out))
        num_ctas = Int32((num_elems + Int64(self.ELEMS_PER_CTA - 1)) // Int64(self.ELEMS_PER_CTA))
        bound = self.work.bind((num_ctas, 1, 1), None, None)
        params = ReduceParams(accum=accum, out=out, num_workers=num_workers, num_elems=num_elems)
        self.launch(params, bound).launch(**self.launch_config(bound), stream=stream)

    @cute.kernel
    def launch(self, params: ReduceParams, bound):
        self.begin_roles(work=bound)
        self.run_roles(params)


@jit_cache
def compile_deterministic_reduce(op: DeterministicAccumReduceKernel):
    """Compile and cache :class:`DeterministicAccumReduceKernel`."""
    n_accum = cute.sym_int64()
    n_out = cute.sym_int64()
    fake_accum = make_fake_compact_tensor(cutlass.Float32, (n_accum,), assumed_align=16)
    fake_out = make_fake_compact_tensor(op.out_dtype, (n_out,), assumed_align=16)
    return compile_tvm_ffi(
        op,
        fake_accum,
        fake_out,
        Int32(1),
        name="deterministic_accum_reduce",
        gpu_arch=get_compile_target().gpu_arch,
    )


def reduce_deterministic_accum(
    accum: torch.Tensor,
    out: torch.Tensor,
    num_workers: int | None = None,
    *,
    accumulate: bool = False,
    checked: bool = False,
) -> torch.Tensor:
    """Deterministically sum ``accum[:num_workers]`` (FP32) into ``out`` in fixed worker order.

    ``accum`` must be contiguous with shape ``(W, *out.shape)`` and dtype ``torch.float32``;
    ``out`` must be contiguous with dtype ``bf16``, ``fp16``, or ``fp32``. When
    ``accumulate=True``, the existing contents of ``out`` are added before worker 0.
    """
    if accum.dtype != torch.float32:
        raise ValueError(f"accum must be float32, got {accum.dtype}")
    if accum.device != out.device:
        raise ValueError(f"accum.device={accum.device} must match out.device={out.device}")
    if not accum.is_contiguous() or not out.is_contiguous():
        raise ValueError("accum and out must be contiguous")
    if accum.ndim < 1:
        raise ValueError(f"accum must have at least 1 dimension (W, *out.shape), got {accum.shape}")
    w = int(accum.shape[0]) if num_workers is None else int(num_workers)
    if w <= 0 or w > accum.shape[0]:
        raise ValueError(f"num_workers={w} out of range for accum.shape[0]={accum.shape[0]}")
    if tuple(accum.shape[1:]) != tuple(out.shape):
        raise ValueError(f"accum.shape[1:]={tuple(accum.shape[1:])} must match out.shape={tuple(out.shape)}")
    if out.numel() == 0:
        return out
    if accum.data_ptr() % TMA_ALIGNMENT_BYTES != 0 or out.data_ptr() % TMA_ALIGNMENT_BYTES != 0:
        raise ValueError(f"accum and out must be {TMA_ALIGNMENT_BYTES}-byte aligned")
    if tensors_overlap(accum, out, a_nbytes=accum[:w].nbytes):
        raise ValueError("accum and out must not overlap in memory")
    out_dtype = cute_dtype(out.dtype).cute_type
    op = DeterministicAccumReduceKernel.get_or_build(out_dtype, accumulate=accumulate, checked=checked)
    with compile_target_scope(detect_compile_target(accum.device)):
        fn = compile_deterministic_reduce(op)
    with initialized_cuda_device(accum):
        fn(accum.view(-1), out.view(-1), w)
    return out


__all__ = [
    "DEFAULT_WORKSPACE_BUDGET_BYTES",
    "DeterministicAccumReduceKernel",
    "ReduceParams",
    "choose_det_num_workers",
    "compile_deterministic_reduce",
    "reduce_deterministic_accum",
    "tensors_overlap",
]
