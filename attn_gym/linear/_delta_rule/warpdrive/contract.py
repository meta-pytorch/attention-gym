# SPDX-License-Identifier: BSD-3-Clause
#
# Host helpers and launch-contract checks derived in 2026 from the cudnn-frontend v1.30.0 kernel
# modules (common/host.py, common/launch.py, kda_prefill_f16, gdn_bprop_f16, gdn_tinv_f16).

"""Host-side launch contract of the warpdrive GDN and KDA launch bundles.

Dtype mapping and the operand checks the drivers and bundles run on tensor metadata before selecting
a compiled ABI, so an invalid launch fails with a ``ValueError`` instead of compiling a kernel whose
TMA descriptors cannot work. Nothing here traces or launches a kernel.
"""

import functools
from collections.abc import Sequence

import cutlass
import torch

from attn_gym._backends.cute.utils import (
    cute_dtype,
    tensor_supports_contiguous_dim,
    validate_tma_tensor,
)

from .common import CUTE_NAMES

IO_DTYPES = ("bfloat16", "float16")
SCALAR_DTYPES = ("float32", "bfloat16", "float16")
STATE_DTYPES = ("float32", "bfloat16")


# ---- dtypes ----------------------------------------------------------------------------------


@functools.cache
def get_dtype(dtype):
    """Map an exact Torch dtype name to its CuTeDSL type."""
    name = str(dtype).removeprefix("torch.")
    if name not in SCALAR_DTYPES:
        raise ValueError(f"Unsupported dtype {dtype}, expected bfloat16, float16 or float32")
    return cute_dtype(name).cute_type


def floating_tensor_dtype(tensor: torch.Tensor | None) -> type | None:
    """CuTeDSL storage type for a floating-point bundle operand; None when absent."""
    return None if tensor is None else get_dtype(tensor.dtype)


def offsets_dtype(cu_seqlens: torch.Tensor) -> type:
    """CuTeDSL storage type of a validated int32/int64 offsets vector."""
    return cutlass.Int64 if cu_seqlens.dtype == torch.int64 else cutlass.Int32


@functools.cache
def dtype_name(dtype) -> str:
    """Bare dtype name (``"float32"``, ``"int64"``, ...) of a Torch dtype, CuTeDSL type or name."""
    if isinstance(dtype, type):
        return dtype.__name__.lower()
    return str(dtype).split(".")[-1]


def op_dtype_name(dtype) -> str:
    """The op constructors' name (``"fp16"``, ``"bf16"``, ``"fp32"``) of a CuTeDSL type."""
    return CUTE_NAMES[dtype]


def tma_divisibility(dtype) -> int:
    """Elements per 16 bytes of a CuTeDSL type: the outer-stride divisibility a compile signature
    may assume for a public TMA operand, which the host checks only to 16 bytes. Promising more
    (e.g. 8 fp32 elements) rejects legal strided inputs at launch."""
    return 16 // (dtype.width // 8)


# ---- generic checks --------------------------------------------------------------------------


def validate_cuda_tensors(reference: torch.Tensor, **tensors: torch.Tensor | None) -> None:
    """Reject cross-device or inactive-device launches before selecting a compiled ABI."""
    if not reference.is_cuda:
        raise ValueError("the warpdrive launch bundles require CUDA tensors")
    index = reference.get_device()
    if torch.cuda.current_device() != index:
        raise ValueError("the active CUDA device must match the input device")
    for name, tensor in tensors.items():
        # The index is -1 off CUDA, and cheaper to read than ``device``.
        if tensor is not None and tensor.get_device() != index:
            raise ValueError(f"{name} must be on {reference.device}")


def validate_seqlens(cu_seqlens: torch.Tensor) -> int:
    """Check the ``[B + 1]`` int32/int64 cumulative-length vector; return ``B``."""
    if cu_seqlens.ndim != 1 or cu_seqlens.numel() < 2 or not cu_seqlens.is_contiguous():
        raise ValueError("cu_seqlens must be a compact vector with at least two entries")
    if cu_seqlens.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"cu_seqlens must have dtype int32 or int64, got {cu_seqlens.dtype}")
    if cu_seqlens.data_ptr() % cu_seqlens.element_size():
        raise ValueError("cu_seqlens data pointer must be element aligned")
    return cu_seqlens.numel() - 1


def validate_tensor(
    name: str,
    tensor: torch.Tensor | None,
    shape: Sequence[int | None],
    dtypes: Sequence[str],
    *,
    align: int = 16,
    tma: bool = False,
    compact: bool = False,
    min_rows: int = 0,
) -> None:
    """Check one launch tensor: ``shape`` (``None`` = any extent), dtype name, ``min_rows`` for
    mode 0, base alignment, unit inner stride, and nonnegative (TMA: 16-byte) outer strides."""
    if tensor is None:
        raise ValueError(f"{name} is required")
    extents = tensor.shape
    matches = len(extents) == len(shape)
    for want, got in zip(shape, extents):
        if want is not None and want != got:
            matches = False
    if not matches:
        want = tuple("*" if extent is None else extent for extent in shape)
        raise ValueError(f"{name} must have shape {want}, got {tuple(extents)}")
    if extents[0] < min_rows:
        raise ValueError(f"{name} requires at least {min_rows} rows, got {extents[0]}")
    if dtype_name(tensor.dtype) not in dtypes:
        raise ValueError(f"{name} must have dtype in {tuple(dtypes)}, got {tensor.dtype}")
    if tma:
        validate_tma_tensor(name, tensor, alignment=align)
        return
    if tensor.data_ptr() % align:
        raise ValueError(f"{name} data pointer must be {align}-byte aligned")
    strides = tensor.stride()
    if strides[-1] != 1 or min(strides) < 0:
        raise ValueError(f"{name} needs a unit inner stride and nonnegative outer strides")
    if compact and not tensor.is_contiguous():
        raise ValueError(f"{name} must be compact")


# ---- KDA forward -----------------------------------------------------------------------------


def validate_kda_forward_operands(q, k, v, gate, beta, o, cu_seqlens):
    """Check the packed KDA forward operands: ``[T, H, D]`` q/k/v, ``[T, HO, DV]`` output, the
    ``[T, HO, DK]`` channel gate and ``[T, HO]`` beta (fp32 or the io dtype)."""
    validate_cuda_tensors(q, k=k, v=v, gate=gate, beta=beta, o=o, cu_seqlens=cu_seqlens)
    validate_seqlens(cu_seqlens)
    if q.ndim != 3 or v.ndim != 3 or gate.ndim != 3:
        raise ValueError("q, k, v and o must be packed [T, H, D] and gate [T, HO, DK]")
    tokens, dim_k, dim_v, heads_out = q.shape[0], q.shape[2], v.shape[2], gate.shape[1]
    io = (dtype_name(q.dtype),)
    if io[0] not in IO_DTYPES:
        raise ValueError(f"q must have dtype in {IO_DTYPES}, got {q.dtype}")
    for name, tensor, shape in (
        ("q", q, (tokens, None, dim_k)),
        ("k", k, (tokens, None, dim_k)),
        ("v", v, (tokens, None, dim_v)),
        ("o", o, (tokens, heads_out, dim_v)),
    ):
        validate_tensor(name, tensor, shape, io, tma=True)
    for name, heads in (("q", q.shape[1]), ("k", k.shape[1]), ("v", v.shape[1])):
        if heads <= 0 or heads_out % heads:
            raise ValueError(f"{name} heads ({heads}) must divide the output heads ({heads_out})")
    validate_tensor("gate", gate, (tokens, heads_out, dim_k), ("float32", *io), tma=True)
    validate_tensor("beta", beta, (tokens, heads_out), ("float32", *io))


def paged_state_align(pool: torch.Tensor) -> int:
    """The state row alignment a paged prefill compiles for: 16 bytes, or the element size for a
    pool whose rows are not all 16-byte aligned (NOTE [Unaligned state rows] in kda_common)."""
    return 16 if tensor_supports_contiguous_dim(pool, alignment_bytes=16) else pool.element_size()


def validate_kda_forward_states(q, v, heads_out, num_seqs, **states):
    """Check optional ``[rows, HO, V, K]`` states with at least ``num_seqs`` rows and 16-byte aligned
    bases."""
    validate_cuda_tensors(q, **states)
    for name, state in states.items():
        if state is not None:
            validate_tensor(
                name, state, (None, heads_out, v.shape[2], q.shape[2]), STATE_DTYPES, align=16, min_rows=num_seqs
            )


# ---- GDN backward ----------------------------------------------------------------------------


def validate_gdn_bwd_operands(q, k, v, do, gate, beta, cu_seqlens, *, initial_state, d_final_state) -> None:
    """Check the caller's tensors of a packed GDN backward: ``[1, T, H, D]`` q/k/v/do, ``[1, T, HO]``
    gate and fp32 beta, and the optional ``[rows, HO, V, K]`` states with at least one row per sequence of the
    validated ``cu_seqlens``. The launch's other buffers are the driver's own: ``test/gdn/wd_launch_checks.py``
    checks them on every plan."""
    if beta.dtype != torch.float32:
        raise TypeError("beta must be fp32")
    states = {"initial_state": initial_state, "d_final_state": d_final_state}
    validate_cuda_tensors(q, k=k, v=v, do=do, gate=gate, beta=beta, **states)
    if q.ndim != 4 or v.ndim != 4 or gate.ndim != 3:
        raise ValueError("q, k, v, do must be packed [1, T, H, D] and gate, beta [1, T, HO]")
    tokens, dim_k, dim_v, heads_out = q.shape[1], q.shape[3], v.shape[3], gate.shape[2]
    io = (dtype_name(q.dtype),)
    if io[0] not in IO_DTYPES:
        raise ValueError(f"q must have dtype in {IO_DTYPES}, got {q.dtype}")
    for name, tensor, shape in (
        ("q", q, (1, tokens, None, dim_k)),
        ("k", k, (1, tokens, None, dim_k)),
        ("v", v, (1, tokens, heads_out, dim_v)),
        ("do", do, (1, tokens, heads_out, dim_v)),
    ):
        validate_tensor(name, tensor, shape, io, tma=True)
    for name, heads in (("q", q.shape[2]), ("k", k.shape[2]), ("v", heads_out)):
        if heads <= 0 or heads_out % heads:
            raise ValueError(f"{name} heads ({heads}) must divide the output heads ({heads_out})")
    validate_tensor("gate", gate, (1, tokens, heads_out), SCALAR_DTYPES)
    validate_tensor("beta", beta, (1, tokens, heads_out), ("float32",))
    num_seqs = cu_seqlens.numel() - 1
    for name, state in states.items():
        if state is not None:
            validate_tensor(name, state, (None, heads_out, dim_v, dim_k), STATE_DTYPES, tma=True, min_rows=num_seqs)
