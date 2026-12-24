"""Opinionated primitives for standalone CuTeDSL kernels."""

from __future__ import annotations

import math
import operator
from functools import cache
from typing import NamedTuple

import torch

TMA_ALIGNMENT_BYTES = 16
_CUTE_DTYPES = {
    torch.float16: ("Float16", "fp16"),
    torch.bfloat16: ("BFloat16", "bf16"),
    torch.float32: ("Float32", "fp32"),
}

_DTYPE_NAMES = {
    spelling: dtype for dtype, (type_name, tag) in _CUTE_DTYPES.items() for spelling in (type_name.lower(), tag)
}


class CuteDType(NamedTuple):
    """A Torch storage dtype's CuTeDSL scalar type and kernel-name tag."""

    cute_type: type
    name: str

    def __cute_runtime_key__(self) -> tuple[str, str, str]:
        return (self.cute_type.__module__, self.cute_type.__qualname__, self.name)


@cache
def cute_dtype(dtype: str | torch.dtype | type) -> CuteDType:
    """Describe an fp16, bf16, or fp32 name, Torch dtype or CuTeDSL scalar type."""
    import cutlass
    import cutlass.torch

    if isinstance(dtype, str):
        if dtype not in _DTYPE_NAMES:
            raise TypeError(f"no CuTeDSL storage type for {dtype}")
        dtype = _DTYPE_NAMES[dtype]
    elif not isinstance(dtype, torch.dtype):
        dtype = cutlass.torch.dtype(dtype)
    if dtype not in _CUTE_DTYPES:
        raise TypeError(f"no CuTeDSL storage type for {dtype}")
    type_name, name = _CUTE_DTYPES[dtype]
    return CuteDType(getattr(cutlass, type_name), name)


def requires_int64_abi(*tensors: torch.Tensor | None) -> bool:
    """Check both reachable cosize and every stride exposed through the CuTe ABI.

    Unlike cosize, TVM-FFI must represent a size-1 mode's unreachable stride. Torch strides are
    nonnegative, so the largest stride and the largest reachable offset bound them all. Callers
    may omit int32 routing arrays, counters and work tables that are bounded by construction.
    """
    # Builtin reductions instead of generator expressions: this runs on every launch.
    for tensor in tensors:
        if tensor is None:
            continue
        strides = tensor.stride()
        if not strides:
            continue
        if max(strides) > 2**31 - 1:
            return True
        # One query settles a contiguous tensor, whose largest offset is one below its element count.
        if tensor.is_contiguous():
            if tensor.numel() > 2**31:
                return True
        # Otherwise the cosize is one past the largest reachable offset.
        elif sum(map(operator.mul, tensor.shape, strides)) - sum(strides) >= 2**31 and tensor.numel():
            return True
    return False


def tensor_supports_contiguous_dim(
    tensor: torch.Tensor,
    *,
    dim: int = -1,
    alignment_bytes: int = 1,
) -> bool:
    """Return whether one tensor mode is contiguous with aligned slice origins.

    ``alignment_bytes`` applies to the base pointer and every other mode's stride in
    bytes, so every slice along ``dim`` starts at that alignment. Use element-size
    alignment for the general scalar/gather path and a vector width such as 16 for a
    vectorized specialization.
    """
    strides = tensor.stride()
    if not -len(strides) <= dim < len(strides) or not 1 <= alignment_bytes:
        return False
    dim %= len(strides)
    # Each other byte stride is a multiple of the alignment exactly when their gcd is.
    others = math.gcd(*strides[:dim], *strides[dim + 1 :])
    return (
        strides[dim] == 1
        and tensor.data_ptr() % alignment_bytes == 0
        and others * tensor.element_size() % alignment_bytes == 0
    )


def validate_tma_tensor(name: str, tensor: torch.Tensor, *, alignment: int = TMA_ALIGNMENT_BYTES) -> None:
    """Reject layouts that cannot satisfy the aligned TMA tensor contract."""
    if tensor.data_ptr() % alignment:
        raise ValueError(f"{name} data pointer must be {alignment}-byte aligned")
    *outer_strides, inner_stride = tensor.stride()
    if inner_stride != 1:
        raise ValueError(f"{name} innermost stride must be one")
    element_bytes = tensor.element_size()
    for stride in outer_strides:
        if stride < 0:
            raise ValueError(f"{name} outer strides must be nonnegative")
        if stride * element_bytes % TMA_ALIGNMENT_BYTES:
            raise ValueError(f"{name} outer byte strides must be multiples of {TMA_ALIGNMENT_BYTES}")


def tensor_supports_tma(tensor: torch.Tensor) -> bool:
    """Return whether a CUDA tensor has a TMA-compatible aligned row layout."""
    return tensor.is_cuda and tensor_supports_contiguous_dim(
        tensor,
        alignment_bytes=TMA_ALIGNMENT_BYTES,
    )


def tensor_supports_tma_rows(tensor: torch.Tensor) -> bool:
    """Return whether the last two modes form aligned, compact rows for TMA kernels."""
    return tensor.ndim >= 2 and tensor.stride(-2) == tensor.shape[-1] and tensor_supports_tma(tensor)


def untracked(tensor: torch.Tensor | None) -> torch.Tensor | None:
    """``tensor`` detached from autograd, without the alias a ``detach`` of an untracked one costs."""
    return tensor.detach() if tensor is not None and tensor.requires_grad else tensor


def align_tensor_base(tensor: torch.Tensor) -> torch.Tensor:
    """Copy only when the base misses the 16-byte alignment promised by the kernel ABI."""
    return tensor if tensor.data_ptr() % 16 == 0 else tensor.clone()


def normalize_tma_tensor(tensor: torch.Tensor) -> torch.Tensor:
    """Copy unless the tensor satisfies the aligned TMA contract.

    The copy is a ``clone``: ``.contiguous()`` returns a contiguous view unchanged even when its
    storage offset breaks the alignment.
    """
    if tensor_supports_tma(tensor):
        return tensor
    return tensor.clone(memory_format=torch.contiguous_format)


def normalize_tma_rows(tensor: torch.Tensor) -> torch.Tensor:
    """Copy unless the tensor satisfies the aligned, compact-row TMA contract."""
    if tensor_supports_tma_rows(tensor):
        return tensor
    return tensor.clone(memory_format=torch.contiguous_format)


def normalize_compact_tensor(
    tensor: torch.Tensor,
    *,
    alignment_bytes: int = 128,
) -> torch.Tensor:
    """Copy unless the full tensor is compact with aligned slice origins or already has the copy's layout.

    The copy has the dense strides of the shape and a base from the caching allocator, aligned
    far past any ``alignment_bytes`` used here. It cannot realign slice origins that the shape
    itself misaligns, such as FP32 rows of four heads (16 bytes), so a dense tensor with an
    aligned base is returned as is.
    """
    if tensor.is_contiguous() and (
        tensor_supports_contiguous_dim(tensor, alignment_bytes=alignment_bytes)
        or (tensor.data_ptr() % alignment_bytes == 0 and _has_dense_strides(tensor))
    ):
        return tensor
    return tensor.clone(memory_format=torch.contiguous_format)


def _has_dense_strides(tensor: torch.Tensor) -> bool:
    """Whether every stride, size-one modes included, equals that of a new contiguous tensor."""
    expected = 1
    for size, stride in zip(reversed(tensor.shape), reversed(tensor.stride()), strict=True):
        if stride != expected:
            return False
        expected *= max(size, 1)
    return True


__all__ = [
    "TMA_ALIGNMENT_BYTES",
    "CuteDType",
    "align_tensor_base",
    "cute_dtype",
    "normalize_compact_tensor",
    "normalize_tma_rows",
    "normalize_tma_tensor",
    "requires_int64_abi",
    "tensor_supports_contiguous_dim",
    "tensor_supports_tma",
    "tensor_supports_tma_rows",
    "untracked",
    "validate_tma_tensor",
]
