# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
# Copyright (c) 2025 Meta Platforms, Inc. and affiliates.
#
# Portions of this file are derived from flash-linear-attention
# (https://github.com/fla-org/flash-linear-attention) and are licensed under
# the MIT license; for the full list of FLA contributors, visit
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors
# The remaining portions are licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
#
# Consolidated utilities for the KDA kernels (forward + backward). Merges the
# former ``common/utils.py`` (Meta) and ``fla_ops/utils.py`` (FLA) into a single
# module. Targets NVIDIA GPUs only.

import os

import torch
import triton
import triton.language as tl

from attn_gym._backends.triton.utils import configure_triton_allocator, exp2

IS_GATHER_SUPPORTED = hasattr(triton.language, "gather")


def _uses_pre_ampere_triton_target() -> bool:
    try:
        backend = triton.runtime.driver.active.get_current_target().backend
    except Exception:
        return False
    return backend == "cuda" and torch.cuda.get_device_capability(0)[0] < 8


# KDA Triton kernels import exp2 from here so direct imports of their launchers also
# install the scratch allocator and pre-Ampere TF32 policy. GDN imports the KDA recurrence.
if _uses_pre_ampere_triton_target():
    # Make old cards happy, since triton will use tf32 by default.
    os.environ["TRITON_F32_DEFAULT"] = "ieee"

configure_triton_allocator()


@triton.jit
def masked_exp2(value, mask, FASTMATH: tl.constexpr = True):
    """Mask exponent inputs and select approximate or precise exponentiation."""
    exponent = tl.where(mask, value, 0.0)
    return tl.where(mask, exp2(exponent, FASTMATH), 0.0)


if not IS_GATHER_SUPPORTED:

    @triton.jit
    def gather(src, index, axis, _builder=None):
        return None
else:
    gather = tl.gather  # type: ignore
