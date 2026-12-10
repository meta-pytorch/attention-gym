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
from attn_gym.linear._delta_rule.paged_state import overlaps_any
from attn_gym.warpdrive.primitives.ragged_tma import DESCRIPTOR_WORDS, new_tma_slots

from .common import CUTE_NAMES, WORK_ITEM_FIELDS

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


def validate_seqlens(cu_seqlens: torch.Tensor) -> int:
    """Check the ``[B + 1]`` int32/int64 cumulative-length vector; return ``B``."""
    if cu_seqlens.ndim != 1 or cu_seqlens.numel() < 2 or not cu_seqlens.is_contiguous():
        raise ValueError("cu_seqlens must be a compact vector with at least two entries")
    if cu_seqlens.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"cu_seqlens must have dtype int32 or int64, got {cu_seqlens.dtype}")
    if cu_seqlens.data_ptr() % cu_seqlens.element_size():
        raise ValueError("cu_seqlens data pointer must be element aligned")
    return cu_seqlens.numel() - 1


def resolve_tma_slots(slots: torch.Tensor | None, rows: int, device: torch.device) -> torch.Tensor:
    """Reuse a checked descriptor workspace or allocate one for this launch."""
    if slots is None:
        return new_tma_slots(rows, device)
    validate_tensor(
        "tma_slots",
        slots,
        (None, DESCRIPTOR_WORDS),
        ("int64",),
        align=128,
        compact=True,
        min_rows=rows,
    )
    return slots


def validate_disjoint_outputs(reads: Sequence[torch.Tensor | None], **outputs: torch.Tensor | None) -> None:
    live = [t for t in reads if t is not None]
    for name, output in outputs.items():
        if output is not None:
            if overlaps_any(output, live):
                raise ValueError(f"{name} may not alias inputs, workspace or other outputs")
            live.append(output)


def validate_head_groups(heads: int, groups: int) -> None:
    if heads < 1 or groups < 1 or heads % groups:
        raise ValueError("B/C groups must divide the number of heads")


def validate_pre_gate_out(
    pre: torch.Tensor, z: torch.Tensor | None, x: torch.Tensor, *read: torch.Tensor | None
) -> None:
    """The fused epilogue vector-loads z and writes a separate compact FP32 residual."""
    validate_tensor("pre_gate_out", pre, x.shape, ("float32",), compact=True)
    validate_tensor("out_gate", z, x.shape, (dtype_name(x.dtype),), tma=True)
    if pre.device != x.device or z.device != x.device:
        raise ValueError("pre_gate_out and out_gate must be on the input device")
    if overlaps_any(pre, (x, z, *read)):
        raise ValueError("pre_gate_out cannot alias inputs or workspace")


def validate_mamba2_steps(
    x: torch.Tensor,
    dt: torch.Tensor,
    a: torch.Tensor,
    bias: torch.Tensor | None,
    limits: tuple[float, float],
) -> None:
    """The 64-token prefill and 128-token piece summaries share the FP32 raw-step contract."""
    if dt.shape != x.shape[:2] or dt.dtype != torch.float32:
        raise ValueError("Mamba2 raw dt must be FP32 [tokens, heads]")
    if any(t.device != x.device for t in (dt, a, bias) if t is not None):
        raise ValueError("raw dt, A and dt_bias must be on the input device")
    validate_tensor("A", a, (x.shape[1],), ("float32",), align=4)
    if bias is not None:
        validate_tensor("dt_bias", bias, a.shape, ("float32",), align=4)
    if not 0 <= limits[0] <= limits[1]:
        raise ValueError("dt_limit must satisfy 0 <= low <= high")


def validate_dt_eff_out(out: torch.Tensor, dt: torch.Tensor, *read: torch.Tensor | None) -> None:
    """The gate warp writes a distinct FP32 [tokens, heads] tape, contiguous along tokens."""
    if out.shape != dt.shape or out.ndim != 2:
        raise ValueError(f"dt_eff_out must have shape {tuple(dt.shape)}, got {tuple(out.shape)}")
    validate_tensor("dt_eff_out", out.mT, dt.shape[::-1], ("float32",), align=4, compact=True)
    if out.device != dt.device:
        raise ValueError("dt_eff_out must be on the input device")
    if overlaps_any(out, (dt, *read)):
        raise ValueError("dt_eff_out cannot alias inputs or workspace")


def validate_work_table(work_items, work_count, scheduler_counter, *, min_rows: int) -> None:
    """Check the ``[rows, WORK_ITEM_FIELDS]`` item table, its count cell and the ticket counter."""
    validate_tensor(
        "work_items",
        work_items,
        (None, WORK_ITEM_FIELDS),
        ("int32",),
        compact=True,
        min_rows=min_rows,
    )
    validate_tensor("work_count", work_count, (None,), ("int32",), align=4, min_rows=1)
    validate_tensor("scheduler_counter", scheduler_counter, (None,), ("int32",), align=4, min_rows=1)


def paged_state_align(pool: torch.Tensor) -> int:
    """The state row alignment a paged prefill compiles for: 16 bytes, or the element size for a
    pool whose rows are not all 16-byte aligned (NOTE [Unaligned state rows] in state_rows)."""
    return 16 if tensor_supports_contiguous_dim(pool, alignment_bytes=16) else pool.element_size()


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
