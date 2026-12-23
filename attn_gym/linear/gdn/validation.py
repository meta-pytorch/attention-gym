"""Validation shared by public gated delta rule operations."""

from __future__ import annotations

from typing import get_args

import torch

from attn_gym.linear._delta_rule.validation import validate_delta_rule_inputs
from attn_gym.linear.types import Backend


def validate_decode_options(
    backend: str,
    has_initial_state: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    checkpoint_slots: torch.Tensor | None,
) -> None:
    """Reject option conflicts of ``gdn_recurrent_decode``, in its CUDA implementation and its fake."""
    if backend not in get_args(Backend):
        raise ValueError(f"backend must be one of {get_args(Backend)}, got {backend!r}")
    if (cu_seqlens is None) != (checkpoint_slots is None):
        raise ValueError("cu_seqlens and checkpoint_slots must be supplied together")
    if cu_seqlens is not None and has_initial_state is not None:
        raise ValueError("recurrent_gdn_decode does not support has_initial_state in speculative decode")


def cast_to_kernel_dtypes(
    gate: torch.Tensor, beta: torch.Tensor, initial_state: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Cast the gate, beta and entry state to the FP32 the GDN chunk kernels compute in.

    Q/K/V run as given. Each cast is an autograd op, so gradients come back in the caller's
    dtypes (a BF16 entry state gets a BF16 cotangent).
    """
    return gate.float(), beta.float(), None if initial_state is None else initial_state.float()


def validate_gdn_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gate: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None = None,
    *,
    warpdrive_operator: bool = False,
) -> None:
    """Validate backend-independent gated delta rule tensor invariants. With ``warpdrive_operator``
    (``validate_delta_rule_inputs``), the operator checks Q/K/V and the shapes; the dtypes that
    ``cast_to_kernel_dtypes`` hides are checked here."""
    validate_delta_rule_inputs(
        q,
        k,
        v,
        gate,
        beta,
        initial_state,
        cu_seqlens,
        op_name="gated delta rule",
        gate_name="gate",
        vector_gate=False,
        allow_grouped_heads=True,
        warpdrive_operator=warpdrive_operator,
    )
    tensors = (
        (() if warpdrive_operator else (q, k, v)) + (gate, beta) + (() if initial_state is None else (initial_state,))
    )
    if not all(tensor.is_floating_point() for tensor in tensors):
        raise ValueError("all inputs must have floating-point dtypes")
    if not warpdrive_operator and (k.dtype != q.dtype or v.dtype != q.dtype):
        raise ValueError("q, k, and v must have the same dtype")

    compute_dtype = torch.promote_types(q.dtype, torch.float32)
    if initial_state is not None and initial_state.dtype not in (compute_dtype, torch.bfloat16):
        raise ValueError(
            f"initial_state must have dtype {compute_dtype} or torch.bfloat16 for {q.dtype} q, "
            f"got {initial_state.dtype}"
        )


__all__ = ["cast_to_kernel_dtypes", "validate_gdn_inputs"]
