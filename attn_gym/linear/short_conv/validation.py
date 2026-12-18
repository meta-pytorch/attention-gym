# Copyright (c) 2025 Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Device-neutral tensor and schedule contracts of the short-convolution operations."""

from __future__ import annotations

from collections.abc import Mapping
from numbers import Integral
from typing import Any

import torch

from attn_gym._cu_seqlens import validate_packed_offsets
from attn_gym.linear._delta_rule.paged_state import validate_has_initial_state, validate_state_indices
from attn_gym.linear.short_conv.types import CUTEDSL_OPTION_SPEC, ShortConvConfig
from attn_gym.types import KernelOptionSpec, validate_kernel_options

_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def _validate_channel_contiguous_input(x: torch.Tensor) -> None:
    if x.dtype not in _SUPPORTED_DTYPES or x.stride(-1) != 1:
        raise ValueError("x must be an FP16, BF16, or FP32 tensor with contiguous channels")


def validate_inputs(
    x: torch.Tensor,
    weight: torch.Tensor,
    cu_seqlens: torch.Tensor | None = None,
    initial_state: torch.Tensor | None = None,
) -> None:
    """Validate the shared training, tuning, and paged-prefill tensor contract."""
    if x.ndim != 3:
        raise ValueError(f"x must have shape [B, T, C], got {tuple(x.shape)}")
    if x.shape[0] < 1 or x.shape[1] < 1 or x.shape[2] < 1:
        raise ValueError(f"x must have positive B, T, and C dimensions, got {tuple(x.shape)}")
    _validate_channel_contiguous_input(x)
    if weight.ndim != 2 or weight.shape[0] != x.shape[2] or weight.shape[1] < 1:
        raise ValueError(f"weight must have shape [C, W] with W positive, got {tuple(weight.shape)}")
    if weight.dtype != x.dtype or weight.device != x.device or not weight.is_contiguous():
        raise ValueError("weight must match x dtype and be contiguous on x.device")
    if cu_seqlens is not None:
        if x.shape[0] != 1:
            raise ValueError("packed cu_seqlens require x to have batch size 1")
        validate_packed_offsets(cu_seqlens, x.device)
    if initial_state is not None:
        state_sequences = x.shape[0] if cu_seqlens is None else cu_seqlens.shape[0] - 1
        expected_state = (state_sequences, weight.shape[1] - 1, x.shape[2])
        if initial_state.shape != expected_state:
            raise ValueError(f"initial_state must have shape {expected_state}, got {tuple(initial_state.shape)}")
        if initial_state.dtype != x.dtype or initial_state.device != x.device or not initial_state.is_contiguous():
            raise ValueError("initial_state must match x dtype and be contiguous on x.device")


def _validate_state_pool(x: torch.Tensor, weight: torch.Tensor, state: torch.Tensor) -> None:
    """Validate a mutable history pool of compact, non-overlapping ``[W - 1, C]`` slots."""
    channels = x.shape[-1]
    if state.dtype != x.dtype or state.device != x.device:
        raise ValueError("state must match x dtype and be on x.device")
    if state.stride()[1:] != (channels, 1):
        raise ValueError("state must be contiguous within each [W - 1, C] slot")
    if state.stride(0) < (weight.shape[1] - 1) * channels:
        raise ValueError("state slots must not overlap")


def validate_decode_inputs(
    x: torch.Tensor,
    weight: torch.Tensor,
    state: torch.Tensor,
    state_indices: torch.Tensor | None,
    has_initial_state: torch.Tensor | None = None,
) -> None:
    """Validate the one-token in-place decode tensor contract."""
    if x.ndim != 2:
        raise ValueError(f"x must have shape [num_sequences, C], got {tuple(x.shape)}")
    if x.shape[0] < 1 or x.shape[1] < 1:
        raise ValueError(f"x must have positive sequence and channel dimensions, got {tuple(x.shape)}")
    _validate_channel_contiguous_input(x)
    if weight.ndim != 2 or weight.shape[0] != x.shape[1] or weight.shape[1] < 2:
        raise ValueError(f"weight must have shape [{x.shape[1]}, W] with W >= 2, got {tuple(weight.shape)}")
    if weight.dtype != x.dtype or weight.device != x.device or not weight.is_contiguous():
        raise ValueError("weight must match x dtype and be contiguous on x.device")

    sequences, channels = x.shape
    slots = sequences if state_indices is None else (state.shape[0] if state.ndim == 3 else -1)
    expected_state = (slots, weight.shape[1] - 1, channels)
    if slots < 1 or state.ndim != 3 or state.shape != expected_state:
        raise ValueError(f"state must have shape {expected_state}, got {tuple(state.shape)}")
    _validate_state_pool(x, weight, state)
    if state_indices is not None:
        validate_state_indices(state_indices, sequences, x.device)
    validate_has_initial_state(has_initial_state, sequences, x.device)


def validate_paged_inputs(
    x: torch.Tensor,
    weight: torch.Tensor,
    state: torch.Tensor,
    state_indices: torch.Tensor,
    has_initial_state: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
) -> None:
    """Validate multi-token convolution over a mutable paged history pool."""
    validate_inputs(x, weight, cu_seqlens)
    if weight.shape[1] < 2:
        raise ValueError("paged causal convolution requires W >= 2; width one carries no history")

    sequences = x.shape[0] if cu_seqlens is None else cu_seqlens.shape[0] - 1
    channels = x.shape[2]
    expected_tail = (weight.shape[1] - 1, channels)
    if state.ndim != 3 or state.shape[1:] != expected_tail or state.shape[0] < 1:
        raise ValueError(f"state must have shape [num_slots, {expected_tail[0]}, {channels}], got {tuple(state.shape)}")
    _validate_state_pool(x, weight, state)
    validate_state_indices(state_indices, sequences, x.device)
    validate_has_initial_state(has_initial_state, sequences, x.device)


def validate_config(config: ShortConvConfig, channels: int, name: str) -> None:
    """Reject non-integer schedules and configurations that cannot form safe channel groups."""
    if not all(isinstance(field, Integral) for field in config.as_tuple()):
        raise TypeError(f"{name} fields must be integers")
    if config.threads < 32 or config.threads > 1024 or config.threads % 32 != 0:
        raise ValueError(f"{name}.threads must be a warp multiple in [32, 1024]")
    if config.channels_per_thread < 1 or channels % config.channels_per_thread != 0:
        raise ValueError(f"C must be divisible by positive {name}.channels_per_thread")
    if config.times_per_block < 1:
        raise ValueError(f"{name}.times_per_block must be positive")


def resolve_kernel_options(
    kernel_options: Mapping[str, Any] | None, spec: KernelOptionSpec, *, op_name: str
) -> dict[str, Any]:
    """Validate ``kernel_options`` against ``spec``, fill defaults, and enforce backend constraints.

    CuTeDSL keys require an explicit ``backend="warpdrive"``. A key counts when present, so an
    explicit default such as ``persistent_tma_input_gradient=False`` is rejected too.
    ``batch_invariant=True`` is a CuTeDSL mode that ``"auto"`` also accepts on NVIDIA, so only an
    explicit ``backend="fused"`` rejects it.
    """
    options = validate_kernel_options(kernel_options, spec, op_name=op_name)
    if options["backend"] == "fused" and options["batch_invariant"]:
        raise ValueError("batch_invariant=True requires CuTeDSL; kernel_options['backend']='fused' runs Triton")
    if kernel_options is not None and options["backend"] != "warpdrive":
        for name in CUTEDSL_OPTION_SPEC:
            if name in kernel_options:
                raise ValueError(f"{name} requires kernel_options['backend']='warpdrive'")
    return options


def validate_triton_activation(activation: str | None) -> None:
    """Reject activations the Triton kernels do not implement.

    Names added with ``register_activation`` compile only into the CuTeDSL kernels. This check needs
    neither backend, so it runs in fake implementations too.
    """
    if activation not in (None, "silu"):
        raise ValueError(
            f"the Triton backend supports the activations None and 'silu', not {activation!r}; activations "
            "added with register_activation run only with kernel_options={'backend': 'warpdrive'}"
        )


def validate_schedules(options: Mapping[str, Any], channels: int, packed: bool = False) -> None:
    """Reject kernel options that no CuTeDSL launch accepts, whichever implementation runs."""
    for name in ("forward_config", "input_grad_config", "weight_grad_config"):
        if (config := options.get(name)) is not None:
            validate_config(config, channels, name)
    if options.get("persistent_tma_input_gradient") and not packed:
        raise ValueError("persistent TMA input gradients require packed cu_seqlens")


__all__ = [
    "resolve_kernel_options",
    "validate_config",
    "validate_decode_inputs",
    "validate_inputs",
    "validate_paged_inputs",
    "validate_schedules",
    "validate_triton_activation",
]
