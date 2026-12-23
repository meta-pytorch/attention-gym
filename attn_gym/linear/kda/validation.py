# Copyright (c) 2025 Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Shared validation for the public KDA delta-rule contract.

Both ops and both implementations share one tensor/packed contract, stated
here once; implementation-specific constraints stay with the implementation.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal, NamedTuple

import torch

from attn_gym._backends.arch import SM100_KERNELS_REQUIREMENT, get_device_properties
from attn_gym.linear._delta_rule.chunk_schedule import ScheduleRequest
from attn_gym.linear._delta_rule.validation import (
    resolve_chunk_kernel_options,
    validate_chunk_grid_y,
    validate_delta_rule_inputs,
)
from attn_gym.linear.types import KERNEL_OPTION_SPEC, IntraChunkDtypes
from attn_gym.types import KernelOptionSpec

SUPPORTED_INPUT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
# ``intra_chunk_dtypes`` when the option is omitted.
DEFAULT_INTRA_CHUNK_DTYPES: IntraChunkDtypes = "tf32+bf16"
# The one kernel set of FP16 Q/K/V; internal, not a public option value.
FP16_INTRA_CHUNK_DTYPES = "tf32+fp16"


class ResolvedKernelOptions(NamedTuple):
    """Validated ``chunk_kda`` backend selection, warpdrive switches, tuning request, and ragged
    launch schedule."""

    backend: Literal["auto", "fused", "warpdrive"]
    split_backward: bool
    split_forward: bool
    batch_invariant: bool
    autotune: bool
    schedule: ScheduleRequest
    # ``None`` when omitted; ``resolve_intra_chunk_dtypes`` picks the default by input dtype.
    intra_chunk_dtypes: IntraChunkDtypes | None
    # ``None`` when omitted: inferred from grad mode where the forward runs.
    exact_recompute: bool | None
    device_plan: bool = False


def resolve_kernel_options(
    kernel_options: Mapping[str, object] | None,
    spec: KernelOptionSpec = KERNEL_OPTION_SPEC,
    *,
    op_name: str = "chunk_kda",
    saved: Mapping[str, object] | None = None,
) -> ResolvedKernelOptions:
    """Validate chunk options, using the options its forward ``saved`` for a staged backward. The staged
    operations pass ``KDA_STAGED_OPTION_SPEC``, which has no ``device_plan``."""
    if kernel_options is not None and (kernel_options.get("intra_chunk_dtypes") == FP16_INTRA_CHUNK_DTYPES):
        raise ValueError(
            f"{op_name}: kernel_options['intra_chunk_dtypes']={FP16_INTRA_CHUNK_DTYPES!r} is no "
            "longer an option value: FP16 q/k/v have one fixed kernel set, so omit the option; "
            "BF16 (or FP32 or mixed) q/k/v take 'tf32+bf16' (default), 'tf32' or 'bf16'"
        )
    options = resolve_chunk_kernel_options(kernel_options, spec, op_name=op_name, saved=saved)
    options["schedule"] = ScheduleRequest(options["schedule"])
    return ResolvedKernelOptions(**options)


def reject_unsupported_options(
    options: ResolvedKernelOptions, backend: Literal["fused", "warpdrive"], *, op_name: str
) -> None:
    """Reject options the caller set that the built-in ``backend`` this call resolved to would ignore.

    ``"schedule": "auto"`` and omitted options pin nothing. A staged backward's options include those it
    inherited, which its forward checked against the same backend.
    """
    if backend == "warpdrive":
        if options.schedule is not ScheduleRequest.AUTO:
            raise ValueError(
                f"{op_name}: this call runs on the 'warpdrive' backend, which cannot honor "
                f"kernel_options['schedule']={options.schedule.value!r}: its grids always stride over the "
                "active work only. Omit 'schedule', or set 'backend' to 'fused'"
            )
        return
    for name in ("intra_chunk_dtypes", "exact_recompute"):
        value = getattr(options, name)
        if value is not None:
            raise ValueError(
                f"{op_name}: this call runs on the 'fused' backend, which cannot honor "
                f"kernel_options[{name!r}]={value!r}. Omit {name!r}, or set 'backend' to 'warpdrive' on "
                f"{SM100_KERNELS_REQUIREMENT}"
            )


def resolve_intra_chunk_dtypes(
    intra_chunk_dtypes: IntraChunkDtypes | None, compute_dtype: torch.dtype, *, op_name: str
) -> str:
    """Choose intra-chunk operand dtypes from the Q/K/V kernel dtype, not the caller's dtype.

    Replay uses BF16 even for FP16 inputs. The built-in CUDA and reference paths reject
    incompatible choices, including during ``torch.compile`` tracing.
    """
    if compute_dtype == torch.float16:
        if intra_chunk_dtypes is not None:
            raise ValueError(
                f"{op_name}: FP16 q/k/v have one fixed kernel set and take no "
                f"kernel_options['intra_chunk_dtypes'], got {intra_chunk_dtypes!r}: their decay "
                "products need TF32 (the in-chunk decay factors 2^-g overflow FP16) and their "
                "solve operands are FP16"
            )
        return FP16_INTRA_CHUNK_DTYPES
    return DEFAULT_INTRA_CHUNK_DTYPES if intra_chunk_dtypes is None else intra_chunk_dtypes


def kernel_dtype(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.dtype:
    """Return the Q/K/V dtype the KDA chunk kernels compute in.

    Q/K/V that share FP16 or BF16 run as given; FP32 or mixed Q/K/V run in BF16.
    """
    if q.dtype in (torch.float16, torch.bfloat16) and k.dtype == v.dtype == q.dtype:
        return q.dtype
    return torch.bfloat16


def cast_to_kernel_dtypes(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, gate: torch.Tensor, beta: torch.Tensor
) -> tuple[torch.Tensor, ...]:
    """Cast chunk operands to the dtypes the KDA chunk kernels compute in.

    Q/K/V follow ``kernel_dtype``; gate and beta run in FP32. Callers return the output in the
    original ``q.dtype``. Each cast is an autograd op, so gradients come back in the caller's
    dtypes.
    """
    dtype = kernel_dtype(q, k, v)
    return (*(tensor.to(dtype) for tensor in (q, k, v)), gate.float(), beta.float())


def validate_kda_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gate: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    *,
    op_name: str,
    gate_name: str,
    allow_grouped_heads: bool = False,
    warpdrive_operator: bool = False,
) -> None:
    """Validate the shared KDA operation contract before normalizing inputs.

    ``allow_grouped_heads`` admits value-head counts that are positive multiples of the
    q/k head count (the recurrent forms map heads in-kernel); the chunk pipeline requires
    equal head counts. This is the multi-value attention (MVA) pattern of "Transformers
    are SSMs" (arXiv:2405.21060, section 7.2): only q/k are shared across a group, while
    the gate and beta drive each value head's state update and keep one entry per value
    head. With ``warpdrive_operator`` (``validate_delta_rule_inputs``), the operator checks the
    shapes; the dtypes that ``cast_to_kernel_dtypes`` hides are checked here.
    """
    validate_delta_rule_inputs(
        q,
        k,
        v,
        gate,
        beta,
        initial_state,
        cu_seqlens,
        op_name=op_name,
        gate_name=gate_name,
        vector_gate=True,
        allow_grouped_heads=allow_grouped_heads,
        warpdrive_operator=warpdrive_operator,
    )
    data_tensors = (q, k, v, gate, beta) + (() if initial_state is None else (initial_state,))
    if any(tensor.dtype not in SUPPORTED_INPUT_DTYPES for tensor in data_tensors):
        supported = ", ".join(str(dtype) for dtype in SUPPORTED_INPUT_DTYPES)
        raise TypeError(f"{op_name} inputs must use one of {supported}")


def validate_output_chunk_grid(chunks: int, schedule: ScheduleRequest) -> None:
    """Static output grids put chunks on grid Y; persistent grids stride over them on grid X."""
    if schedule is not ScheduleRequest.PERSISTENT:
        validate_chunk_grid_y(chunks, "chunk_kda")


def validate_persistent_schedule(device: torch.device, schedule: ScheduleRequest) -> None:
    """Reject a persistent Triton schedule on a GPU without TMA, which its output kernel needs.

    That kernel runs after the recurrence, so a paged call checks here, before the recurrence
    advances the caller's pool.
    """
    if schedule is ScheduleRequest.PERSISTENT and get_device_properties(device).major < 9:
        raise ValueError(
            "kernel_options['schedule']='persistent' on the 'fused' backend requires CUDA capability 9.0 or "
            "newer; use 'static' or 'auto'"
        )


__all__ = [
    "DEFAULT_INTRA_CHUNK_DTYPES",
    "FP16_INTRA_CHUNK_DTYPES",
    "SUPPORTED_INPUT_DTYPES",
    "cast_to_kernel_dtypes",
    "kernel_dtype",
    "reject_unsupported_options",
    "resolve_intra_chunk_dtypes",
    "resolve_kernel_options",
    "validate_kda_inputs",
    "validate_output_chunk_grid",
    "validate_persistent_schedule",
]
