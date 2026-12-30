# Copyright (c) 2025-2026 Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Core types, descriptors, and option schemas for low-precision attention."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, TypedDict

import torch
from torch import Tensor

from attn_gym.types import KernelOptionSpec

SF_VEC_SIZE = 32
E4M3_MAX = 448.0

ScaleRule = Literal["ceil", "floor"]
RoundingMode = Literal["rtn", "sr"]
ScaleLayout = Literal["raw", "interleaved_sf", "per_token"]
RotationMode = Literal["none", "qk", "v", "qkv"]
RotationKind = Literal["rht", "hadamard"]
PvPrecision = Literal["mxfp8", "bf16"]
PvNormalizer = Literal["rounded_p", "fp32"]
KVVLayout = Literal["per_token", "head_dim", "key_block"]
BwdMode = Literal["mirror_bf16", "mxfp8"]


@dataclass(frozen=True, slots=True)
class RotationSpec:
    """Orthogonal rotation applied along ``head_dim`` before quantization.

    Attributes:
        mode: Which attention operands are rotated: ``"none"``, ``"qk"``, ``"v"``, or ``"qkv"``.
            Rotating Q and K preserves inner products ``(Q R)(K R)^T = Q K^T`` (applied post-RoPE).
            Rotating V requires inverse-rotating attention output ``O = (P (V R)) R^T``.
        kind: ``"rht"`` (Randomized Hadamard Transform, ``diag(s) H`` with deterministic
            Rademacher signs ``s in {-1, +1}`` to eliminate DC concentration) or ``"hadamard"``
            (plain orthonormal Walsh-Hadamard transform).
        block_size: Hadamard block size along ``head_dim`` (power of 2 in ``{32, 64, 128, 256}``).
            ``None`` rotates the full ``head_dim``.
        seed: Deterministic seed for Rademacher signs when ``kind == "rht"``.
    """

    mode: RotationMode = "none"
    kind: RotationKind = "rht"
    block_size: int | None = None
    seed: int = 0

    def __post_init__(self) -> None:
        if self.mode not in ("none", "qk", "v", "qkv"):
            raise ValueError(f"unsupported rotation mode: {self.mode!r}")
        if self.kind not in ("rht", "hadamard"):
            raise ValueError(f"unsupported rotation kind: {self.kind!r}")
        if self.block_size is not None and (
            type(self.block_size) is not int or self.block_size not in (32, 64, 128, 256)
        ):
            raise ValueError(f"rotation block_size must be None or one of 32, 64, 128, 256, got {self.block_size!r}")
        if type(self.seed) is not int:
            raise TypeError(f"rotation seed must be an int, got {type(self.seed).__name__}")

    @property
    def rotates_qk(self) -> bool:
        return self.mode in ("qk", "qkv")

    @property
    def rotates_v(self) -> bool:
        return self.mode in ("v", "qkv")

    def resolve_block_size(self, head_dim: int) -> int:
        block = head_dim if self.block_size is None else self.block_size
        if block not in (32, 64, 128, 256) or head_dim % block != 0:
            raise ValueError(
                f"head_dim={head_dim} must be divisible by rotation block_size={block} "
                "(supported block sizes: 32, 64, 128, 256)"
            )
        return block


@dataclass(frozen=True, slots=True)
class FP8Tensor:
    """Per-(batch, kv_head) FP8 tensor descriptor matching FA4 ``TensorwiseScales``.

    ``descale`` is an optional ``float32`` tensor of shape ``(batch_size, num_kv_heads)``
    giving the multiplicative dequantization factor ``x_approx = data.float() * descale``.
    ``descale=None`` represents unit scale (1.0).
    """

    data: Tensor
    descale: Tensor | None = None

    def __post_init__(self) -> None:
        if self.data.dtype not in (torch.float8_e4m3fn, torch.float8_e5m2):
            raise TypeError(f"FP8Tensor.data must be float8_e4m3fn or float8_e5m2, got {self.data.dtype}")
        if self.descale is not None:
            if self.descale.dtype != torch.float32:
                raise TypeError(f"FP8Tensor.descale must be float32, got {self.descale.dtype}")
            if self.descale.ndim != 2:
                raise ValueError(
                    f"FP8Tensor.descale must be 2-D (batch_size, num_kv_heads), got {tuple(self.descale.shape)}"
                )
            if self.descale.device != self.data.device:
                raise ValueError(
                    f"FP8Tensor data ({self.data.device}) and descale ({self.descale.device}) "
                    "must be on the same device"
                )

    @property
    def shape(self) -> torch.Size:
        return self.data.shape

    @property
    def dtype(self) -> torch.dtype:
        return self.data.dtype

    @property
    def device(self) -> torch.device:
        return self.data.device

    @property
    def ndim(self) -> int:
        return self.data.ndim

    def dequantize(self, *, dtype: torch.dtype = torch.float32, cu_seqlens: Tensor | None = None) -> Tensor:
        """Dequantize to ``dtype`` using ``descale``."""
        from attn_gym.lowp.quant import dequantize_fp8

        return dequantize_fp8(self, dtype=dtype, cu_seqlens=cu_seqlens)


@dataclass(frozen=True, slots=True)
class MXFP8Tensor:
    """Explicit MXFP8 tensor descriptor (E4M3FN payload + UE8M0 block scales).

    Lightweight, ``torch.compile``-friendly container that carries the exact scale axis and
    physical scale layout so operands can be quantized once (e.g. in a KV cache or fused
    projection epilogue) and consumed directly without re-quantizing.
    """

    data: Tensor
    scale: Tensor
    axis: int
    layout: ScaleLayout = "raw"
    scale_rule: ScaleRule = "ceil"
    rotation: RotationSpec | None = None

    def __post_init__(self) -> None:
        if self.data.dtype != torch.float8_e4m3fn:
            raise TypeError(f"MXFP8Tensor.data must be float8_e4m3fn, got {self.data.dtype}")
        if self.scale.dtype != torch.float8_e8m0fnu:
            raise TypeError(f"MXFP8Tensor.scale must be float8_e8m0fnu, got {self.scale.dtype}")
        if self.data.device != self.scale.device:
            raise ValueError(
                f"MXFP8Tensor data ({self.data.device}) and scale ({self.scale.device}) must be on the same device"
            )
        if not (-self.data.ndim <= self.axis < self.data.ndim):
            raise ValueError(f"axis {self.axis} out of range for ndim {self.data.ndim}")
        if self.layout not in ("raw", "interleaved_sf", "per_token"):
            raise ValueError(f"unsupported scale layout: {self.layout!r}")

    @property
    def shape(self) -> torch.Size:
        return self.data.shape

    @property
    def device(self) -> torch.device:
        return self.data.device

    @property
    def ndim(self) -> int:
        return self.data.ndim

    @property
    def rotated(self) -> bool:
        return self.rotation is not None and self.rotation.mode != "none"

    @property
    def normalized_axis(self) -> int:
        return self.axis % self.data.ndim

    def dequantize(self, *, dtype: torch.dtype = torch.float32, unrotate: bool = True) -> Tensor:
        """Dequantize to ``dtype``, optionally inverting any stored rotation."""
        from attn_gym.lowp.quant import dequantize_mxfp8

        return dequantize_mxfp8(self, dtype=dtype, unrotate=unrotate)


class LowPAttentionKernelOptions(TypedDict, total=False):
    """Kernel-level options for :func:`attn_gym.lowp.mxfp8_attention` and :func:`attn_gym.lowp.sdpa_mxfp8`."""

    backend: Literal["auto", "flash_attn"]
    """Select the optimized backend (``"auto"`` resolves to ``"flash_attn"``). Changes speed only;
    ``"auto"`` and ``"flash_attn"`` select the same kernel and are bit-identical."""


LOWP_ATTN_KERNEL_OPTION_SPEC: KernelOptionSpec = {
    "backend": (("auto", "flash_attn"), "auto"),
}


class LowPFp8AttentionKernelOptions(TypedDict, total=False):
    """Kernel-level options for :func:`attn_gym.lowp.fp8_attention`."""

    backend: Literal["auto", "flash_attn"]
    """Select the optimized backend (``"auto"`` resolves to ``"flash_attn"``). Changes speed only;
    ``"auto"`` and ``"flash_attn"`` select the same kernel and are bit-identical."""
    num_splits: int
    """Split-KV partition count (``0`` = backend heuristic, ``>= 1`` = explicit splits). Changes
    speed and floating-point rounding via reduction order; ``> 1`` is rejected by ``flash_attn``
    when ``head_dim_qk != head_dim_v``."""


LOWP_FP8_ATTN_KERNEL_OPTION_SPEC: KernelOptionSpec = {
    "backend": (("auto", "flash_attn"), "auto"),
    "num_splits": (int, 0),
}


class LowPDecodeKernelOptions(TypedDict, total=False):
    """Kernel-level options for :func:`attn_gym.lowp.mxfp8_decode`."""

    backend: Literal["auto", "warpdrive"]
    """Select the optimized decode backend (``"auto"`` resolves to ``"warpdrive"``). Changes speed
    only; ``"auto"`` and ``"warpdrive"`` select the same kernel and are bit-identical."""
    num_splits: int
    """Split-KV partition count (``0`` = SM/wave heuristic, ``>= 1`` = explicit splits). Changes
    speed and floating-point rounding via partial-reduction order."""


LOWP_DECODE_KERNEL_OPTION_SPEC: KernelOptionSpec = {
    "backend": (("auto", "warpdrive"), "auto"),
    "num_splits": (int, 0),
}
