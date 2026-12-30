# Copyright (c) 2025-2026 Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Public FP8/MXFP8 quantization, fast Walsh-Hadamard rotation, and stochastic rounding APIs.

Fused CUDA quantization and Hadamard transforms are registered via ``torch.library.define`` /
``impl`` so ``torch.compile(fullgraph=True)`` traces them cleanly as Layer-1 prep ops independent
of downstream attention kernels. Per-head FP8 quantization (``quantize_fp8``) is pure PyTorch so
Inductor can fuse it directly into surrounding projections.
"""

from __future__ import annotations

import torch
from torch import Tensor

from attn_gym.lowp.impl.reference import (
    ref_dequantize_fp8,
    ref_dequantize_mxfp8,
    ref_hadamard_transform,
    ref_quantize_fp8,
    ref_quantize_mxfp8,
)
from attn_gym.lowp.types import (
    SF_VEC_SIZE,
    FP8Tensor,
    MXFP8Tensor,
    RotationKind,
    RotationSpec,
    RoundingMode,
    ScaleLayout,
    ScaleRule,
)
from attn_gym.types import Impl, resolve_impl

_SUPPORTED_TRITON_DIMS = (32, 64, 128, 256)


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def _normalize_axis(axis: int, ndim: int) -> int:
    if axis < -ndim or axis >= ndim:
        raise IndexError(f"axis {axis} is out of bounds for tensor of rank {ndim}")
    return axis + ndim if axis < 0 else axis


def _validate_hadamard_inputs(x: Tensor, block_size: int, kind: str) -> int:
    if not x.is_floating_point():
        raise TypeError(f"hadamard_transform requires a floating-point tensor, got {x.dtype}")
    if kind not in ("hadamard", "rht"):
        raise ValueError(f"kind must be 'hadamard' or 'rht', got {kind!r}")
    dim = x.shape[-1]
    blk = dim if block_size == 0 else block_size
    if dim not in _SUPPORTED_TRITON_DIMS or blk not in _SUPPORTED_TRITON_DIMS or dim % blk != 0:
        raise ValueError(
            f"lowp_hadamard requires dim and block_size in {{32,64,128,256}} with dim % block_size == 0, "
            f"got dim={dim}, block_size={blk}"
        )
    return blk


def _validate_quantize_mxfp8_inputs(
    x: Tensor,
    axis: int,
    layout: str,
    scale_rule: str,
    rounding: str,
    rot_mode: str,
    rot_kind: str,
    rot_block_size: int,
) -> int:
    if not x.is_floating_point():
        raise TypeError(f"quantize_mxfp8 requires a floating-point tensor, got {x.dtype}")
    if layout not in ("raw", "interleaved_sf", "per_token"):
        raise ValueError(f"layout must be 'raw', 'interleaved_sf', or 'per_token', got {layout!r}")
    if scale_rule not in ("ceil", "floor"):
        raise ValueError(f"scale_rule must be 'ceil' or 'floor', got {scale_rule!r}")
    if rounding not in ("rtn", "sr"):
        raise ValueError(f"rounding must be 'rtn' or 'sr', got {rounding!r}")
    norm_axis = _normalize_axis(axis, x.ndim)
    dim = x.shape[-1]
    if dim not in _SUPPORTED_TRITON_DIMS:
        raise ValueError(f"lowp_quantize_mxfp8 supports head_dim in {{32,64,128,256}}, got {dim}")
    if norm_axis == x.ndim - 1:
        if layout == "interleaved_sf" and x.ndim != 4:
            raise ValueError("interleaved_sf layout requires 4-D (B, S, H, D) tensors")
    elif x.ndim == 4 and norm_axis == 1:
        if layout not in ("raw", "interleaved_sf"):
            raise ValueError(f"key-axis quantization requires raw or interleaved_sf layout, got {layout!r}")
    else:
        raise ValueError(f"quantize_mxfp8(impl='fused') supports axis=-1 or 4-D axis=1, got ndim={x.ndim}, axis={axis}")
    if rot_mode != "none":
        rot = RotationSpec(
            mode=rot_mode,  # type: ignore[arg-type]
            kind=rot_kind,  # type: ignore[arg-type]
            block_size=None if rot_block_size == 0 else rot_block_size,
        )
        rot.resolve_block_size(dim)
    return norm_axis


# ------------------------------------------------------------------ Layer-1 registered ops

torch.library.define(
    "attn_gym::lowp_hadamard",
    "(Tensor x, int block_size, str kind, int seed, bool inverse) -> Tensor",
)
torch.library.define(
    "attn_gym::lowp_quantize_mxfp8",
    "(Tensor x, int axis, str layout, str scale_rule, str rounding, int seed, "
    "str rot_mode, str rot_kind, int rot_block_size, int rot_seed, bool return_dequant) "
    "-> (Tensor, Tensor, Tensor)",
)


def _lowp_hadamard_cuda(
    x: Tensor,
    block_size: int,
    kind: str,
    seed: int,
    inverse: bool,
) -> Tensor:
    blk = _validate_hadamard_inputs(x, block_size, kind)
    from attn_gym.lowp.impl.triton_quant import triton_hadamard_transform

    return triton_hadamard_transform(
        x,
        block_size=blk,
        kind=kind,  # type: ignore[arg-type]
        seed=seed,
        inverse=inverse,
    )


torch.library.impl("attn_gym::lowp_hadamard", "CUDA", _lowp_hadamard_cuda)


@torch.library.register_fake("attn_gym::lowp_hadamard")
def _lowp_hadamard_fake(
    x: Tensor,
    block_size: int,
    kind: str,
    seed: int,
    inverse: bool,
) -> Tensor:
    _ = (seed, inverse)
    _validate_hadamard_inputs(x, block_size, kind)
    return torch.empty(x.shape, dtype=x.dtype, device=x.device)


def _lowp_quantize_mxfp8_cuda(
    x: Tensor,
    axis: int,
    layout: str,
    scale_rule: str,
    rounding: str,
    seed: int,
    rot_mode: str,
    rot_kind: str,
    rot_block_size: int,
    rot_seed: int,
    return_dequant: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    norm_axis = _validate_quantize_mxfp8_inputs(
        x, axis, layout, scale_rule, rounding, rot_mode, rot_kind, rot_block_size
    )
    from attn_gym.lowp.impl.triton_quant import (
        triton_quantize_keys_mxfp8,
        triton_quantize_rows_mxfp8,
    )

    rot = (
        RotationSpec(
            mode=rot_mode,  # type: ignore[arg-type]
            kind=rot_kind,  # type: ignore[arg-type]
            block_size=None if rot_block_size == 0 else rot_block_size,
            seed=rot_seed,
        )
        if rot_mode != "none"
        else None
    )
    if norm_axis == x.ndim - 1:
        mx, hat = triton_quantize_rows_mxfp8(
            x,
            layout=layout,  # type: ignore[arg-type]
            scale_rule=scale_rule,  # type: ignore[arg-type]
            rounding=rounding,  # type: ignore[arg-type]
            seed=seed,
            rotation=rot,
            return_dequant=return_dequant,
        )
    else:
        mx, hat = triton_quantize_keys_mxfp8(
            x,
            layout=layout,  # type: ignore[arg-type]
            scale_rule=scale_rule,  # type: ignore[arg-type]
            rounding=rounding,  # type: ignore[arg-type]
            seed=seed,
            rotation=rot,
            return_dequant=return_dequant,
        )
    hat_out = hat if hat is not None else x.new_empty((0,), dtype=torch.bfloat16)
    return mx.data, mx.scale, hat_out


torch.library.impl("attn_gym::lowp_quantize_mxfp8", "CUDA", _lowp_quantize_mxfp8_cuda)


@torch.library.register_fake("attn_gym::lowp_quantize_mxfp8")
def _lowp_quantize_mxfp8_fake(
    x: Tensor,
    axis: int,
    layout: str,
    scale_rule: str,
    rounding: str,
    seed: int,
    rot_mode: str,
    rot_kind: str,
    rot_block_size: int,
    rot_seed: int,
    return_dequant: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    _ = (seed, rot_seed)
    norm_axis = _validate_quantize_mxfp8_inputs(
        x, axis, layout, scale_rule, rounding, rot_mode, rot_kind, rot_block_size
    )
    data = x.new_empty(x.shape, dtype=torch.float8_e4m3fn)
    if norm_axis == x.ndim - 1:
        d = x.shape[-1]
        num_groups = _ceil_div(d, SF_VEC_SIZE)
        if layout == "interleaved_sf":
            b, s, h, _ = x.shape
            rest_m = _ceil_div(s, 128)
            rest_k = _ceil_div(num_groups, 4)
            scale = x.new_empty((b, h, rest_m, rest_k, 32, 4, 4), dtype=torch.float8_e8m0fnu)
        elif layout == "per_token":
            scale = x.new_empty(x.shape[:-1], dtype=torch.float8_e8m0fnu)
        else:
            scale = x.new_empty((*x.shape[:-1], num_groups), dtype=torch.float8_e8m0fnu)
    else:
        b, s, h, d = x.shape
        num_groups = _ceil_div(s, SF_VEC_SIZE)
        if layout == "interleaved_sf":
            rest_m = _ceil_div(d, 128)
            rest_k = _ceil_div(num_groups, 4)
            scale = x.new_empty((b, h, rest_m, rest_k, 32, 4, 4), dtype=torch.float8_e8m0fnu)
        else:
            scale = x.new_empty((b, num_groups, h, d), dtype=torch.float8_e8m0fnu)
    hat = x.new_empty(x.shape if return_dequant else (0,), dtype=torch.bfloat16)
    return data, scale, hat


_lowp_hadamard_op = torch.ops.attn_gym.lowp_hadamard.default
_lowp_quantize_mxfp8_op = torch.ops.attn_gym.lowp_quantize_mxfp8.default


# ------------------------------------------------------------------ Public APIs


def hadamard_transform(
    x: Tensor,
    *,
    block_size: int | None = None,
    kind: RotationKind = "rht",
    seed: int = 0,
    inverse: bool = False,
    impl: Impl | str = Impl.FUSED,
) -> Tensor:
    """Apply an orthonormal Walsh-Hadamard or Randomized Hadamard Transform along the last dim."""
    if not x.is_floating_point():
        raise TypeError(f"hadamard_transform requires a floating-point tensor, got {x.dtype}")
    if kind not in ("hadamard", "rht"):
        raise ValueError(f"kind must be 'hadamard' or 'rht', got {kind!r}")
    resolved = resolve_impl(impl)
    if resolved is Impl.REFERENCE:
        return ref_hadamard_transform(x, block_size=block_size, kind=kind, seed=seed, inverse=inverse)
    if not x.is_cuda:
        raise RuntimeError("hadamard_transform(impl='fused') requires a CUDA tensor; pass impl='reference' on CPU")
    return _lowp_hadamard_op(
        x,
        0 if block_size is None else int(block_size),
        kind,
        int(seed),
        bool(inverse),
    )


def quantize_mxfp8(
    x: Tensor,
    *,
    axis: int = -1,
    layout: ScaleLayout = "raw",
    scale_rule: ScaleRule = "ceil",
    rounding: RoundingMode = "rtn",
    seed: int = 0,
    rotation: RotationSpec | None = None,
    return_dequant: bool = False,
    impl: Impl | str = Impl.FUSED,
) -> MXFP8Tensor | tuple[MXFP8Tensor, Tensor]:
    """Quantize ``x`` to :class:`MXFP8Tensor` (E4M3FN + UE8M0) in a single fused pass."""
    if not x.is_floating_point():
        raise TypeError(f"quantize_mxfp8 requires a floating-point tensor, got {x.dtype}")
    if layout not in ("raw", "interleaved_sf", "per_token"):
        raise ValueError(f"layout must be 'raw', 'interleaved_sf', or 'per_token', got {layout!r}")
    if scale_rule not in ("ceil", "floor"):
        raise ValueError(f"scale_rule must be 'ceil' or 'floor', got {scale_rule!r}")
    if rounding not in ("rtn", "sr"):
        raise ValueError(f"rounding must be 'rtn' or 'sr', got {rounding!r}")
    resolved = resolve_impl(impl)
    norm_axis = _normalize_axis(axis, x.ndim)
    if resolved is Impl.REFERENCE:
        mx = ref_quantize_mxfp8(
            x,
            axis=norm_axis,
            layout=layout,
            scale_rule=scale_rule,
            rounding=rounding,
            seed=seed,
            rotation=rotation,
        )
        if return_dequant:
            return mx, ref_dequantize_mxfp8(mx, dtype=torch.bfloat16, unrotate=False)
        return mx

    if not x.is_cuda:
        raise RuntimeError("quantize_mxfp8(impl='fused') requires a CUDA tensor; pass impl='reference' on CPU")
    rot_mode = "none" if rotation is None else rotation.mode
    rot_kind = "rht" if rotation is None else rotation.kind
    rot_block_size = 0 if (rotation is None or rotation.block_size is None) else int(rotation.block_size)
    rot_seed = 0 if rotation is None else int(rotation.seed)
    data, scale, hat = _lowp_quantize_mxfp8_op(
        x,
        norm_axis,
        layout,
        scale_rule,
        rounding,
        int(seed),
        rot_mode,
        rot_kind,
        rot_block_size,
        rot_seed,
        bool(return_dequant),
    )
    stored_rot = rotation if (rotation is not None and rotation.mode != "none") else None
    mx = MXFP8Tensor(
        data=data,
        scale=scale,
        axis=norm_axis,
        layout=layout,
        scale_rule=scale_rule,
        rotation=stored_rot,
    )
    if return_dequant:
        return mx, hat
    return mx


def dequantize_mxfp8(
    mx: MXFP8Tensor,
    *,
    dtype: torch.dtype = torch.float32,
    unrotate: bool = True,
) -> Tensor:
    """Dequantize an :class:`MXFP8Tensor` back to floating point."""
    return ref_dequantize_mxfp8(mx, dtype=dtype, unrotate=unrotate)


def quantize_fp8(
    x: Tensor,
    *,
    dtype: torch.dtype = torch.float8_e4m3fn,
    num_kv_heads: int | None = None,
    cu_seqlens: Tensor | None = None,
    seqused: Tensor | None = None,
) -> FP8Tensor:
    """Quantize dense ``(B, S, H, D)`` or varlen ``(T, H, D)`` tensor to per-(B, H_kv) FP8.

    Produces :class:`FP8Tensor` whose ``descale`` has shape ``(B, H_kv)`` in ``float32``,
    matching ``flash_attn.cute.interface.TensorwiseScales``. Implemented in pure PyTorch so
    ``torch.compile`` / Inductor can fuse quantization directly into preceding projections.

    Inactive padding slots beyond ``seqused`` are zeroed in the quantized payload as well as
    excluded from ``amax`` so trailing NaNs cannot contaminate downstream PV MMA tiles. For
    pre-quantized :class:`FP8Tensor` inputs, callers are responsible for keeping padding finite.
    """
    return ref_quantize_fp8(x, dtype=dtype, num_kv_heads=num_kv_heads, cu_seqlens=cu_seqlens, seqused=seqused)


def dequantize_fp8(
    x_fp8: FP8Tensor,
    *,
    dtype: torch.dtype = torch.float32,
    cu_seqlens: Tensor | None = None,
) -> Tensor:
    """Dequantize an :class:`FP8Tensor` back to ``dtype``."""
    return ref_dequantize_fp8(x_fp8, dtype=dtype, cu_seqlens=cu_seqlens)
