# Copyright (c) 2025-2026 Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""FP8/MXFP8 low-precision attention, rotations, quantization, and KV-cache primitives."""

from attn_gym.lowp.kv_cache import LowPrecisionKVCache
from attn_gym.lowp.quant import (
    dequantize_fp8,
    dequantize_mxfp8,
    hadamard_transform,
    quantize_fp8,
    quantize_mxfp8,
)
from attn_gym.lowp.types import (
    E4M3_MAX,
    LOWP_ATTN_KERNEL_OPTION_SPEC,
    SF_VEC_SIZE,
    BwdMode,
    FP8Tensor,
    KVVLayout,
    LowPAttentionKernelOptions,
    MXFP8Tensor,
    PvNormalizer,
    PvPrecision,
    RotationKind,
    RotationMode,
    RotationSpec,
    RoundingMode,
    ScaleLayout,
    ScaleRule,
)

__all__ = [
    "E4M3_MAX",
    "LOWP_ATTN_KERNEL_OPTION_SPEC",
    "SF_VEC_SIZE",
    "BwdMode",
    "FP8Tensor",
    "KVVLayout",
    "LowPAttentionKernelOptions",
    "LowPrecisionKVCache",
    "MXFP8Tensor",
    "PvNormalizer",
    "PvPrecision",
    "RotationKind",
    "RotationMode",
    "RotationSpec",
    "RoundingMode",
    "ScaleLayout",
    "ScaleRule",
    "dequantize_fp8",
    "dequantize_mxfp8",
    "hadamard_transform",
    "quantize_fp8",
    "quantize_mxfp8",
]
