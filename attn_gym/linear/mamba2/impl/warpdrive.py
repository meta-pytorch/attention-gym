"""Private entry points of the warpdrive (CuTeDSL, SM100-family) Mamba2 chunk forward.

Inputs follow :func:`attn_gym.linear.chunk_mamba2` and :func:`~attn_gym.linear.paged_chunk_mamba2`
after their public validation. The gate warp prepares the FP32 step and decay inline. The
output epilogue applies ``D`` and ``silu(z)`` before rounding once to the IO dtype; it saves
no training tapes. The training forward and backward live in ``warpdrive_train``.
"""

from __future__ import annotations

import importlib

import torch

from attn_gym._backends.cute import normalize_tma_tensor
from attn_gym.linear._delta_rule.validation import require_inference_only, validate_paged_state
from attn_gym.linear.mamba2.validation import (
    NO_DT_LIMIT,
    validate_state_cache_aliasing,
    warpdrive_chunk_rejection,
)


def _driver():
    # Note: Lazy Imports (see attn_gym/linear/__init__.py)
    try:
        return importlib.import_module("attn_gym.linear._delta_rule.warpdrive.drivers.mamba2")
    except ImportError as error:
        raise ImportError(
            "the warpdrive Mamba2 backend requires CUDA and attn-gym[linear]"
        ) from error


def validate_warpdrive_inputs(
    x: torch.Tensor, B: torch.Tensor, cu_seqlens: torch.Tensor | None
) -> None:
    """Reject inputs the warpdrive forward does not serve, before any launch."""
    if (reject := warpdrive_chunk_rejection(x, B, cu_seqlens)) is not None:
        raise reject()


def pack_tokens(tensor: torch.Tensor) -> torch.Tensor:
    """``[batch, T, ...] -> [batch * T, ...]`` behind an aligned TMA layout."""
    return normalize_tma_tensor(tensor.reshape(-1, *tensor.shape[2:]))


def compact(tensor: torch.Tensor) -> torch.Tensor:
    # Even a contiguous tensor can have a non-unit stride on a singleton last axis; the FFI
    # signature requires unit stride there. clone, unlike contiguous(), also resets that stride.
    if tensor.stride(-1) != 1:
        return tensor.clone(memory_format=torch.contiguous_format)
    return tensor.contiguous()


def sequence_offsets(x: torch.Tensor, cu_seqlens: torch.Tensor | None) -> torch.Tensor:
    if cu_seqlens is not None:
        return cu_seqlens
    batch, length = x.shape[:2]
    return torch.arange(0, batch * length + 1, length, dtype=torch.int32, device=x.device)


def skip_rows(D: torch.Tensor, heads: int, head_dim: int) -> torch.Tensor:
    """The FP32 ``[H, P]`` skip weight the warpdrive kernels read, broadcasting a per-head D."""
    return D.float().reshape(heads, -1).expand(heads, head_dim)


def scan_packed(x, dt, A, B, C, D, z, cu_seqlens, dt_bias, dt_softplus, dt_limit, **state):
    """The packed output ``[batch * T, H, P]`` and the driver's final state; ``state`` passes
    the driver's state, split and training-tape arguments through."""
    heads, head_dim = x.shape[2:]
    return _driver().mamba2_forward(
        pack_tokens(C),
        pack_tokens(B),
        pack_tokens(x),
        None,
        compact(dt.reshape(-1, heads).float()),
        sequence_offsets(x, cu_seqlens),
        a=compact(A.float()),
        dt_bias=None if dt_bias is None else compact(dt_bias.float()),
        dt_softplus=dt_softplus,
        dt_limit=dt_limit,
        skip=None if D is None else skip_rows(D, heads, head_dim),
        out_gate=None if z is None else pack_tokens(z),
        **state,
    )


def chunk_forward_warpdrive(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor | None = None,
    z: torch.Tensor | None = None,
    initial_state: torch.Tensor | None = None,
    *,
    dt_bias: torch.Tensor | None = None,
    dt_softplus: bool = False,
    dt_limit: tuple[float, float] = NO_DT_LIMIT,
    cu_seqlens: torch.Tensor | None = None,
    output_final_state: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Inference forward of :func:`~attn_gym.linear.chunk_mamba2` with FP32 state math."""
    validate_warpdrive_inputs(x, B, cu_seqlens)
    require_inference_only(
        (x, dt, A, B, C, D, z, initial_state, dt_bias),
        "the warpdrive Mamba2 forward is inference-only; call it under torch.no_grad()",
    )
    y, final_state = scan_packed(
        x,
        dt,
        A,
        B,
        C,
        D,
        z,
        cu_seqlens,
        dt_bias,
        dt_softplus,
        dt_limit,
        split=True,
        initial_state=initial_state,
        output_final_state=output_final_state,
    )
    return y.view(x.shape), final_state


def paged_chunk_forward_warpdrive(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    state_cache: torch.Tensor,
    state_indices: torch.Tensor,
    D: torch.Tensor | None = None,
    z: torch.Tensor | None = None,
    *,
    cu_seqlens: torch.Tensor | None = None,
    has_initial_state: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    dt_softplus: bool = False,
    dt_limit: tuple[float, float] = NO_DT_LIMIT,
) -> torch.Tensor:
    """:func:`~attn_gym.linear.paged_chunk_mamba2` on warpdrive: advances ``state_cache``
    (FP32 or BF16 ``[slots, H, P, N]``) in place and returns the output."""
    validate_warpdrive_inputs(x, B, cu_seqlens)
    require_inference_only(
        (x, dt, A, B, C, D, z, state_cache, dt_bias),
        "the warpdrive Mamba2 paged forward is inference-only; call it under torch.no_grad()",
    )
    validate_state_cache_aliasing(
        state_cache,
        (x, dt, A, B, C, D, z, state_indices, cu_seqlens, has_initial_state, dt_bias),
        "paged_chunk_mamba2",
    )
    paged = validate_paged_state(C, x, state_cache, cu_seqlens, state_indices, has_initial_state)
    y, _ = scan_packed(
        x,
        dt,
        A,
        B,
        C,
        D,
        z,
        cu_seqlens,
        dt_bias,
        dt_softplus,
        dt_limit,
        initial_state=paged.cache,
        state_indices=paged.indices,
        has_initial_state=paged.byte_mask,
    )
    return y.view(x.shape)


__all__ = [
    "chunk_forward_warpdrive",
    "compact",
    "pack_tokens",
    "paged_chunk_forward_warpdrive",
    "scan_packed",
    "sequence_offsets",
    "skip_rows",
    "validate_warpdrive_inputs",
]
