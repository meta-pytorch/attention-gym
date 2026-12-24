# Copyright (c) 2025 Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Kernel options of the short convolution, shared by its CuTeDSL, Triton, and PyTorch backends."""

from __future__ import annotations

from typing import Literal

from attn_gym.linear.short_conv.config import ShortConvConfig
from attn_gym.types import (
    BATCH_INVARIANT_OPTION_SPEC,
    TUNING_OPTION_SPEC,
    BatchInvariantOptions,
    KernelOptionSpec,
    TuningOptions,
)


class ShortConvPagedKernelOptions(BatchInvariantOptions, total=False):
    """Kernel options of :func:`paged_causal_conv1d`; every option type with a ``backend`` key extends it.

    There is no ``autotune`` key: paged prefill advances the history pool in place, so it is
    never benchmarked, and the Triton kernels use a fixed tile.
    """

    backend: Literal["auto", "fused", "warpdrive"]
    """Choose the fused backend. ``"auto"`` (default) runs CuTeDSL on NVIDIA GPUs, which needs
    ``attn-gym[linear]``, and Triton on ROCm. ``"fused"`` requires the portable Triton kernels on
    any CUDA or HIP GPU; ``"warpdrive"`` requires CuTeDSL on NVIDIA. Explicit requests are never
    rerouted."""


class ShortConvDecodeKernelOptions(ShortConvPagedKernelOptions, total=False):
    """Kernel options of :func:`causal_conv1d_decode`.

    There is no ``autotune`` key: the step updates ``state`` in place and is never tuned.
    """

    forward_config: ShortConvConfig
    """CuTeDSL forward schedule specialization; requires ``backend="warpdrive"``. Defaults to a
    measured schedule for the inputs and device. Decode handles one token per sequence and
    ignores ``times_per_block``."""


class ShortConvKernelOptions(ShortConvDecodeKernelOptions, TuningOptions, total=False):
    """Kernel options of :func:`causal_conv1d`.

    The CuTeDSL schedule keys (``forward_config``, ``input_grad_config``, ``weight_grad_config``,
    ``persistent_tma_input_gradient``) require ``backend="warpdrive"``. An absent schedule uses
    the measured default for the dtype and layout; the CuTeDSL kernels never benchmark on their
    own, and :func:`tune_causal_conv1d` selects schedules explicitly.

    ``autotune`` tunes only the Triton kernels' tile candidates and defaults to ``True``: every
    candidate computes bitwise-identical outputs and gradients, so tuning changes only speed.
    The CuTeDSL kernels ignore it and launch measured or given schedules.
    """

    input_grad_config: ShortConvConfig
    """Input-gradient schedule specialization. A custom tile can select a different gradient
    kernel, which changes rounding."""

    weight_grad_config: ShortConvConfig
    """Weight-gradient schedule specialization. Rounding can change as for ``input_grad_config``."""

    persistent_tma_input_gradient: bool
    """Use an explicit machine-bounded persistent worker grid for packed TMA input gradients.
    Changes speed only. Defaults to ``False`` because it favors overcaptured replays and can regress full-capacity
    backward. Requires ``x``'s base and outer strides to be 16-byte aligned; backward raises
    otherwise."""


PAGED_KERNEL_OPTION_SPEC: KernelOptionSpec = {
    **BATCH_INVARIANT_OPTION_SPEC,
    "backend": (("auto", "fused", "warpdrive"), "auto"),
}
# Keys only the CuTeDSL kernels read; they require an explicit ``backend="warpdrive"``.
CUTEDSL_OPTION_SPEC: KernelOptionSpec = {
    "forward_config": (ShortConvConfig, None),
    "input_grad_config": (ShortConvConfig, None),
    "weight_grad_config": (ShortConvConfig, None),
    "persistent_tma_input_gradient": (bool, False),
}
DECODE_KERNEL_OPTION_SPEC: KernelOptionSpec = {
    **PAGED_KERNEL_OPTION_SPEC,
    "forward_config": CUTEDSL_OPTION_SPEC["forward_config"],
}
KERNEL_OPTION_SPEC: KernelOptionSpec = {**PAGED_KERNEL_OPTION_SPEC, **CUTEDSL_OPTION_SPEC, **TUNING_OPTION_SPEC}
