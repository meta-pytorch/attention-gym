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

from attn_gym.linear._delta_rule.chunk_schedule import ScheduleRequest
from attn_gym.linear._delta_rule.gate import _validate_gate_inputs, _validate_lower_bound
from attn_gym.linear._delta_rule.validation import (
    resolve_chunk_kernel_options,
    validate_chunk_grid_y,
    validate_delta_rule_inputs,
)
from attn_gym.linear.types import KERNEL_OPTION_SPEC, GateTransform, IntraChunkDtypes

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


def resolve_kernel_options(
    kernel_options: Mapping[str, object] | None,
    *,
    op_name: str = "chunk_kda",
    tape: tuple[str, bool] | None = None,
) -> ResolvedKernelOptions:
    """Validate chunk options, using the saved forward backend for a staged backward."""
    if kernel_options is not None and (kernel_options.get("intra_chunk_dtypes") == FP16_INTRA_CHUNK_DTYPES):
        raise ValueError(
            f"{op_name}: kernel_options['intra_chunk_dtypes']={FP16_INTRA_CHUNK_DTYPES!r} is no "
            "longer an option value: FP16 q/k/v have one fixed kernel set, so omit the option; "
            "BF16 (or FP32 or mixed) q/k/v take 'tf32+bf16' (default), 'tf32' or 'bf16'"
        )
    options = resolve_chunk_kernel_options(kernel_options, KERNEL_OPTION_SPEC, op_name=op_name, tape=tape)
    # warpdrive accepts every schedule and ignores it: its grids already stride over active work.
    options["schedule"] = ScheduleRequest(options["schedule"])
    return ResolvedKernelOptions(**options)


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


class InputTransforms(NamedTuple):
    """The raw-input transforms of ``paged_chunk_kda``, in its operator's argument order."""

    gate_transform: str | None = None
    A_log: torch.Tensor | None = None
    dt_bias: torch.Tensor | None = None
    lower_bound: float = -5.0
    beta_sigmoid: bool = False
    qk_l2norm: bool = False

    @property
    def active(self) -> bool:
        return self.gate_transform is not None or self.beta_sigmoid or self.qk_l2norm

    @property
    def gate_parameters(self) -> tuple[torch.Tensor, ...]:
        return tuple(t for t in (self.A_log, self.dt_bias) if t is not None)

    @property
    def bounded_gate(self) -> tuple[torch.Tensor, torch.Tensor, float] | None:
        """The bounded gate's ``(A_log, dt_bias, lower_bound)`` as the warpdrive KDA driver takes it."""
        return None if self.gate_transform is None else (self.A_log, self.dt_bias, float(self.lower_bound))

    def kernel_kwargs(self) -> dict:
        """The transforms as the warpdrive KDA driver takes them."""
        return {
            "bounded_gate": self.bounded_gate,
            "beta_sigmoid": self.beta_sigmoid,
            "qk_l2norm": self.qk_l2norm,
        }


NO_TRANSFORMS = InputTransforms()


def validate_input_transforms(transforms: InputTransforms, gate: torch.Tensor) -> None:
    """Accept only ``"bounded"`` gates with contiguous parameters and boolean flags."""
    gate_transform, A_log, dt_bias, lower_bound, beta_sigmoid, qk_l2norm = transforms
    if gate_transform is None:
        if A_log is not None or dt_bias is not None:
            raise ValueError("A_log and dt_bias require gate_transform='bounded'")
    elif gate_transform != "bounded":
        raise ValueError(f"gate_transform must be 'bounded' or None, got {gate_transform!r}")
    else:
        if not isinstance(A_log, torch.Tensor) or not isinstance(dt_bias, torch.Tensor):
            raise TypeError("gate_transform='bounded' requires A_log and dt_bias tensors")
        _validate_gate_inputs(gate, A_log, dt_bias)
        if not (A_log.is_contiguous() and dt_bias.is_contiguous()):
            raise ValueError("A_log and dt_bias must be contiguous")
        _validate_lower_bound(GateTransform.BOUNDED, lower_bound)
    if type(beta_sigmoid) is not bool or type(qk_l2norm) is not bool:
        raise TypeError("beta_sigmoid and qk_l2norm must be bool")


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
) -> None:
    """Validate the shared KDA operation contract before normalizing inputs.

    ``allow_grouped_heads`` admits value-head counts that are positive multiples of the
    q/k head count (the recurrent forms map heads in-kernel); the chunk pipeline requires
    equal head counts. This is the multi-value attention (MVA) pattern of "Transformers
    are SSMs" (arXiv:2405.21060, section 7.2): only q/k are shared across a group, while
    the gate and beta drive each value head's state update and keep one entry per value
    head.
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
    )
    data_tensors = (q, k, v, gate, beta) + (() if initial_state is None else (initial_state,))
    if any(tensor.dtype not in SUPPORTED_INPUT_DTYPES for tensor in data_tensors):
        supported = ", ".join(str(dtype) for dtype in SUPPORTED_INPUT_DTYPES)
        raise TypeError(f"{op_name} inputs must use one of {supported}")


def validate_output_chunk_grid(chunks: int, schedule: ScheduleRequest) -> None:
    """Static output grids put chunks on grid Y; persistent grids stride over them on grid X."""
    if schedule is not ScheduleRequest.PERSISTENT:
        validate_chunk_grid_y(chunks, "chunk_kda")


__all__ = [
    "DEFAULT_INTRA_CHUNK_DTYPES",
    "FP16_INTRA_CHUNK_DTYPES",
    "NO_TRANSFORMS",
    "SUPPORTED_INPUT_DTYPES",
    "InputTransforms",
    "cast_to_kernel_dtypes",
    "kernel_dtype",
    "resolve_intra_chunk_dtypes",
    "resolve_kernel_options",
    "validate_input_transforms",
    "validate_kda_inputs",
    "validate_output_chunk_grid",
]
