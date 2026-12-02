# Copyright (c) 2025 Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Kernel options of the short convolution, shared by its CuTeDSL and PyTorch backends."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypedDict


@dataclass(frozen=True)
class ShortConvConfig:
    """Compile-time launch and register-tiling specialization."""

    threads: int
    channels_per_thread: int
    times_per_block: int

    def as_tuple(self) -> tuple[int, int, int]:
        return self.threads, self.channels_per_thread, self.times_per_block


class ShortConvDecodeKernelOptions(TypedDict, total=False):
    """Kernel options of :func:`causal_conv1d_decode`."""

    forward_config: ShortConvConfig
    """Forward schedule specialization. Defaults to a measured schedule for the inputs and
    device."""


class ShortConvKernelOptions(ShortConvDecodeKernelOptions, total=False):
    """Kernel options of :func:`causal_conv1d`.

    An absent schedule uses the measured default for the dtype and layout. The operation never
    benchmarks on its own, so there is no ``autotune`` key; :func:`tune_causal_conv1d` selects
    schedules explicitly.
    """

    input_grad_config: ShortConvConfig
    """Input-gradient schedule specialization."""

    weight_grad_config: ShortConvConfig
    """Weight-gradient schedule specialization."""

    persistent_tma_input_gradient: bool
    """Use an explicit machine-bounded persistent worker grid for packed TMA input gradients.
    Defaults to ``False`` because it favors overcaptured replays and can regress full-capacity
    backward. Requires ``x``'s base and outer strides to be 16-byte aligned; backward raises
    otherwise."""


# Unannotated: the CuTeDSL kernels import this module, and importing attn_gym.types for
# KernelOptionSpec would add that module to their compile cache key.
DECODE_KERNEL_OPTION_SPEC = {"forward_config": (ShortConvConfig, None)}
KERNEL_OPTION_SPEC = {
    **DECODE_KERNEL_OPTION_SPEC,
    "input_grad_config": (ShortConvConfig, None),
    "weight_grad_config": (ShortConvConfig, None),
    "persistent_tma_input_gradient": (bool, False),
}
