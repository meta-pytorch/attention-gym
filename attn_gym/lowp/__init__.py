# Copyright (c) 2025-2026 Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""FP8/MXFP8 low-precision attention, rotations, quantization, and KV-cache primitives."""

from attn_gym.lowp.api import fp8_attention, mxfp8_attention, mxfp8_decode, sdpa_mxfp8
from attn_gym.lowp.impl.flash_attn_glue import FlashAttnFP8Caps, detect_flash_attn_fp8_caps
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
    LOWP_DECODE_KERNEL_OPTION_SPEC,
    LOWP_FP8_ATTN_KERNEL_OPTION_SPEC,
    SF_VEC_SIZE,
    BwdMode,
    FP8Tensor,
    KVVLayout,
    LowPAttentionKernelOptions,
    LowPDecodeKernelOptions,
    LowPFp8AttentionKernelOptions,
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
    "LOWP_DECODE_KERNEL_OPTION_SPEC",
    "LOWP_FP8_ATTN_KERNEL_OPTION_SPEC",
    "SF_VEC_SIZE",
    "BwdMode",
    "FP8Tensor",
    "FlashAttnFP8Caps",
    "KVVLayout",
    "LowPAttentionKernelOptions",
    "LowPDecodeKernelOptions",
    "LowPFp8AttentionKernelOptions",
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
    "detect_flash_attn_fp8_caps",
    "fp8_attention",
    "hadamard_transform",
    "mxfp8_attention",
    "mxfp8_decode",
    "quantize_fp8",
    "quantize_mxfp8",
    "sdpa_mxfp8",
]
