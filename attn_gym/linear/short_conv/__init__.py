# Copyright (c) 2025 Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Short-convolution operations shared by the linear-attention models."""

from __future__ import annotations

from typing import TYPE_CHECKING

from attn_gym.linear._lazy import lazy_exports

# Registers the torch-only operator schemas; the CuTeDSL backend stays unimported
# until a fused call or a backend export first needs it.
from attn_gym.linear.short_conv import ops as _ops
from attn_gym.linear.short_conv.api import (
    causal_conv1d,
    causal_conv1d_decode,
    is_causal_conv1d_available,
    paged_causal_conv1d,
)
from attn_gym.linear.short_conv.types import (
    ShortConvConfig,
    ShortConvDecodeKernelOptions,
    ShortConvKernelOptions,
    ShortConvPagedKernelOptions,
)

if TYPE_CHECKING:
    from attn_gym.linear.short_conv.activations import register_activation
    from attn_gym.linear.short_conv.cute import ShortConvTunedConfig, tune_causal_conv1d

# Note: Lazy Imports (see attn_gym/linear/__init__.py)
_BACKEND_EXPORTS = {
    "ShortConvTunedConfig": "attn_gym.linear.short_conv.cute",
    "register_activation": "attn_gym.linear.short_conv.activations",
    "tune_causal_conv1d": "attn_gym.linear.short_conv.cute",
}


__getattr__ = lazy_exports(__name__, _BACKEND_EXPORTS, requirement="CuTeDSL backend")


__all__ = sorted(  # noqa: PLE0605 -- backend exports resolve lazily
    [
        "ShortConvConfig",
        "ShortConvDecodeKernelOptions",
        "ShortConvKernelOptions",
        "ShortConvPagedKernelOptions",
        "causal_conv1d",
        "causal_conv1d_decode",
        "is_causal_conv1d_available",
        "paged_causal_conv1d",
        *_BACKEND_EXPORTS,
    ]
)
