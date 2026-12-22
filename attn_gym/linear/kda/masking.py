"""Opt-in masking for fixed-capacity packed KDA tensors.

Masking is bandwidth-critical under CUDA Graph over-capture: it runs on the
physical capacity buffer every step. On the eligible eager CUDA path the row
kernel never reads padding rows (it write-only zeros them) and the gradient
barrier aliases ``x`` in the forward. Compiled graphs, transforms and unsupported layouts
keep the ``torch.where`` form so Inductor owns fusion.
"""

from __future__ import annotations

import torch

from attn_gym._backends.autograd import apply_function, transforms_active
from attn_gym._cu_seqlens import validate_packed_offsets


def _mask_inactive_rows(x: torch.Tensor, active_mask: torch.Tensor) -> torch.Tensor:
    """Use the optional Triton row kernel, falling back to ordinary ATen masking."""
    try:
        from attn_gym.linear.kda.fwd.triton.masking import mask_inactive_rows
    except ModuleNotFoundError as error:
        if error.name is None or error.name.split(".", 1)[0] != "triton":
            raise
        mask = active_mask.reshape(1, -1, *((1,) * (x.ndim - 2)))
        return torch.where(mask, x, 0)

    return mask_inactive_rows(x, active_mask)


class _MaskRows(torch.autograd.Function):
    """Row masking whose every derivative zeroes inactive tokens.

    ``preserve_values=True`` is the gradient barrier: a zero-copy identity in
    the forward (the result aliases ``x``) that still masks cotangents.
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, active_mask: torch.Tensor, preserve_values: bool) -> torch.Tensor:
        ctx.save_for_backward(active_mask)
        return x if preserve_values else _mask_inactive_rows(x, active_mask)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (active_mask,) = ctx.saved_tensors
        # A transform may start after the forward, so choose the path again.
        return mask_inactive_tokens(grad_output.contiguous(), active_mask), None, None


def _use_row_kernel(x: torch.Tensor, active_mask: torch.Tensor) -> bool:
    """Gate the bandwidth-optimized path to layouts the row kernel supports.

    Compiled graphs keep the where-form so Inductor owns fusion and traced
    autograd sees ordinary aten semantics. ``torch.func`` transforms and forward-mode
    AD, which ``_MaskRows`` does not implement, and non-contiguous or CPU inputs use
    the where-form as well.
    """
    return (
        not torch.compiler.is_compiling()
        and not transforms_active()
        and x.is_cuda
        and x.dtype in {torch.float16, torch.bfloat16, torch.float32}
        and x.is_contiguous()
        and active_mask.is_contiguous()
    )


def _validate_packed_mask(x: torch.Tensor, active_mask: torch.Tensor) -> None:
    """Validate one packed ``[1, T, ...]`` tensor against its token mask."""
    if x.ndim < 2 or x.shape[0] != 1:
        raise ValueError(f"x must have packed shape [1, T, ...], got {tuple(x.shape)}")
    if active_mask.shape != (x.shape[1],):
        raise ValueError(f"active_mask must have shape [{x.shape[1]}], got {tuple(active_mask.shape)}")
    if active_mask.dtype != torch.bool or active_mask.device != x.device:
        raise ValueError(
            f"active_mask must be torch.bool on {x.device}, got {active_mask.dtype} on {active_mask.device}"
        )


def active_token_mask(x: torch.Tensor, cu_seqlens: torch.Tensor) -> torch.Tensor:
    """Construct a reusable predicate for the active packed token prefix.

    Construct the predicate inside CUDA Graph capture so replay recomputes it from
    the device-resident ``cu_seqlens[-1]`` endpoint.
    """
    if x.ndim < 2 or x.shape[0] != 1:
        raise ValueError(f"x must have packed shape [1, T, ...], got {tuple(x.shape)}")
    validate_packed_offsets(cu_seqlens, x.device)

    index_dtype = torch.int64 if x.shape[1] > 2**31 else torch.int32
    token = torch.arange(x.shape[1], device=x.device, dtype=index_dtype)
    return token < cu_seqlens[-1]


def mask_inactive_tokens(
    x: torch.Tensor,
    active_mask: torch.Tensor | None,
) -> torch.Tensor:
    """Zero inactive token values and derivatives using a reusable mask.

    Passing ``None`` returns ``x`` unchanged, which keeps the default dense and
    exact-packed paths free of masking operations.
    """
    if active_mask is None:
        return x
    _validate_packed_mask(x, active_mask)
    if _use_row_kernel(x, active_mask):
        return apply_function(_MaskRows, x, active_mask, False)
    mask = active_mask.reshape(1, -1, *((1,) * (x.ndim - 2)))
    return torch.where(mask, x, 0)


def mask_inactive_token_gradients(
    x: torch.Tensor,
    active_mask: torch.Tensor | None,
) -> torch.Tensor:
    """Preserve values while blocking inactive automatic-differentiation paths.

    Place this barrier between a parameterized producer and a primitive that ignores
    inactive forward rows but leaves their input-gradient suffix undefined. Forward
    values pass through unchanged while cotangents and tangents are row-masked, so
    automatic-differentiation paths are zero on inactive tokens and subsequent
    derivatives inherit the same mask. On the eligible eager CUDA path the result
    aliases ``x`` storage; compiled, transformed and fallback paths materialize ``torch.where``.
    Passing ``None`` returns ``x`` unchanged.
    """
    if active_mask is None:
        return x
    _validate_packed_mask(x, active_mask)
    if _use_row_kernel(x, active_mask):
        # The result aliases ``x``. Only ``apply`` marks it as a view whose later tracked edits raise.
        return _MaskRows.apply(x, active_mask, True)
    mask = active_mask.reshape(1, -1, *((1,) * (x.ndim - 2)))
    return torch.where(mask, x, x.detach())


__all__ = [
    "active_token_mask",
    "mask_inactive_token_gradients",
    "mask_inactive_tokens",
]
