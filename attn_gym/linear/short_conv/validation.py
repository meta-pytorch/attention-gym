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

from attn_gym._backends.layout import layout_overlaps
from attn_gym._cu_seqlens import validate_packed_offsets
from attn_gym.linear._delta_rule.paged_state import validate_has_initial_state, validate_state_indices
from attn_gym.linear.short_conv.types import CUTEDSL_OPTION_SPEC, ShortConvConfig
from attn_gym.types import KernelOptionSpec, validate_kernel_options

_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def validate_channel_contiguous_input(x: torch.Tensor) -> None:
    # Unit channel stride lets every backend read x, the largest operand, with vectorized,
    # coalesced loads.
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
    validate_channel_contiguous_input(x)
    if weight.ndim != 2 or weight.shape[0] != x.shape[2] or weight.shape[1] < 1:
        raise ValueError(f"weight must have shape [C, W] with W positive, got {tuple(weight.shape)}")
    if weight.dtype != x.dtype or weight.device != x.device:
        raise ValueError("weight must match x dtype and be on x.device")
    if cu_seqlens is not None:
        if x.shape[0] != 1:
            raise ValueError("packed cu_seqlens require x to have batch size 1")
        validate_packed_offsets(cu_seqlens, x.device)
    if initial_state is not None:
        validate_initial_state(x, weight, cu_seqlens, initial_state)


def validate_initial_state(
    x: torch.Tensor, weight: torch.Tensor, cu_seqlens: torch.Tensor | None, initial_state: torch.Tensor
) -> None:
    """Validate a training history against inputs that passed the rest of ``validate_inputs``."""
    state_sequences = x.shape[0] if cu_seqlens is None else cu_seqlens.shape[0] - 1
    expected_state = (state_sequences, weight.shape[1] - 1, x.shape[2])
    if initial_state.shape != expected_state:
        raise ValueError(f"initial_state must have shape {expected_state}, got {tuple(initial_state.shape)}")
    if initial_state.dtype != x.dtype or initial_state.device != x.device:
        raise ValueError("initial_state must match x dtype and be on x.device")


def _validate_state_pool(x: torch.Tensor, state: torch.Tensor, *, sliding: bool = False) -> None:
    """Validate a mutable history pool whose elements occupy distinct memory, in any layout.

    ``sliding`` also accepts slots a divisor of a row apart (strides ``(S, C, 1)`` with ``S``
    dividing ``C``), whose overlapping rows speculative decode writes consistently. The CuTeDSL
    kernels also need compact slots (``validate_compact_slots``).
    """
    if state.dtype != x.dtype or state.device != x.device:
        raise ValueError("state must match x dtype and be on x.device")
    channels = state.shape[2]
    slot_stride = state.stride(0)
    if sliding and state.stride()[1:] == (channels, 1) and 0 < slot_stride <= channels and channels % slot_stride == 0:
        return
    # A contiguous pool, the common case, cannot overlap; skip the stride walk.
    if not state.is_contiguous() and layout_overlaps(state.shape, state.stride()):
        raise ValueError("state slots must not overlap")


def validate_compact_slots(state: torch.Tensor) -> None:
    """Require each ``[W - 1, C]`` slot of a history pool to be contiguous."""
    if state.stride()[1:] != (state.shape[2], 1):
        raise ValueError("state must be contiguous within each [W - 1, C] slot")


def validate_contiguous(*, has_triton_kernel: bool = True, **tensors: torch.Tensor | None) -> None:
    """Require the operands the CuTeDSL kernels address as compact arrays to be contiguous.

    The error suggests the Triton backend, which takes any layout, unless the operation has no
    Triton kernel.
    """
    for name, tensor in tensors.items():
        if tensor is not None and not tensor.is_contiguous():
            alternative = "; kernel_options={'backend': 'fused'} takes any layout" if has_triton_kernel else ""
            raise ValueError(f"the CuTeDSL backend requires a contiguous {name}{alternative}")


def _reject_aliasing(state: torch.Tensor, read_only: tuple[torch.Tensor | None, ...]) -> None:
    # The predicate is a non-traceable C++ check, so only opaque backend implementations request
    # it; public graph-visible validation stays structural.
    if any(tensor is not None and torch._C._overlaps(state, tensor) for tensor in read_only):
        raise ValueError("the state pool must not alias read-only inputs")


def _validate_decode_operands(x: torch.Tensor, weight: torch.Tensor, rows: str) -> None:
    """Validate the ``[rows, C]`` input and ``[C, W]`` weights of a decode step."""
    if x.ndim != 2:
        raise ValueError(f"x must have shape [{rows}, C], got {tuple(x.shape)}")
    if x.shape[0] < 1 or x.shape[1] < 1:
        raise ValueError(f"x must have positive row and channel dimensions, got {tuple(x.shape)}")
    validate_channel_contiguous_input(x)
    if weight.ndim != 2 or weight.shape[0] != x.shape[1] or weight.shape[1] < 2:
        raise ValueError(f"weight must have shape [{x.shape[1]}, W] with W >= 2, got {tuple(weight.shape)}")
    if weight.dtype != x.dtype or weight.device != x.device:
        raise ValueError("weight must match x dtype and be on x.device")


def validate_decode_inputs(
    x: torch.Tensor,
    weight: torch.Tensor,
    state: torch.Tensor,
    state_indices: torch.Tensor | None,
    has_initial_state: torch.Tensor | None = None,
    *,
    reject_aliasing: bool = False,
) -> None:
    """Validate the one-token in-place decode tensor contract.

    Backend implementations pass ``reject_aliasing=True`` to reject a pool overlapping a read-only input.
    """
    _validate_decode_operands(x, weight, "num_sequences")
    sequences, channels = x.shape
    slots = sequences if state_indices is None else (state.shape[0] if state.ndim == 3 else -1)
    expected_state = (slots, weight.shape[1] - 1, channels)
    if slots < 1 or state.ndim != 3 or state.shape != expected_state:
        raise ValueError(f"state must have shape {expected_state}, got {tuple(state.shape)}")
    _validate_state_pool(x, state)
    if state_indices is not None:
        validate_state_indices(state_indices, sequences, x.device)
    validate_has_initial_state(has_initial_state, sequences, x.device)
    if reject_aliasing:
        _reject_aliasing(state, (x, weight, state_indices, has_initial_state))


def validate_spec_decode_inputs(
    x: torch.Tensor,
    weight: torch.Tensor,
    state: torch.Tensor,
    state_indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
    checkpoint_slots: torch.Tensor,
    *,
    reject_aliasing: bool = False,
) -> None:
    """Validate the speculative verify-row decode tensor contract.

    ``state_indices`` and ``checkpoint_slots`` may be strided. ``state`` may be a sliding view
    whose slots are a divisor of a row apart. Backend implementations pass
    ``reject_aliasing=True`` to reject a pool overlapping a read-only input.
    """
    _validate_decode_operands(x, weight, "tokens")
    if x.shape[0] > 2**31 - 1:
        raise ValueError(f"x has {x.shape[0]} tokens; int32 cu_seqlens address at most {2**31 - 1}")
    validate_packed_offsets(cu_seqlens, x.device)
    sequences = cu_seqlens.shape[0] - 1
    if state_indices.shape != (sequences,) or state_indices.dtype != torch.int32 or state_indices.device != x.device:
        raise ValueError(f"state_indices must be int32 with shape ({sequences},) on x.device")
    if (
        checkpoint_slots.ndim != 2
        or checkpoint_slots.shape[0] != sequences
        or checkpoint_slots.shape[1] < 1
        or checkpoint_slots.dtype != torch.int32
        or checkpoint_slots.device != x.device
    ):
        raise ValueError(
            f"checkpoint_slots must be int32 with shape ({sequences}, num_speculative_tokens + 1) on x.device"
        )
    expected_state = (weight.shape[1] - 1, x.shape[1])
    if state.ndim != 3 or state.shape[0] < 1 or state.shape[1:] != expected_state:
        raise ValueError(
            f"state must have shape [num_slots, {expected_state[0]}, {expected_state[1]}], got {tuple(state.shape)}"
        )
    if state.shape[0] > 2**31 - 1:
        raise ValueError(f"state has {state.shape[0]} slots; int32 slot ids address at most {2**31 - 1}")
    _validate_state_pool(x, state, sliding=True)
    if reject_aliasing:
        _reject_aliasing(state, (x, weight, state_indices, cu_seqlens, checkpoint_slots))


def validate_paged_inputs(
    x: torch.Tensor,
    weight: torch.Tensor,
    state: torch.Tensor,
    state_indices: torch.Tensor,
    has_initial_state: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    *,
    reject_aliasing: bool = False,
) -> None:
    """Validate multi-token convolution over a mutable paged history pool.

    Backend implementations pass ``reject_aliasing=True`` to reject a pool overlapping a read-only input.
    """
    validate_inputs(x, weight, cu_seqlens)
    if weight.shape[1] < 2:
        raise ValueError("paged causal convolution requires W >= 2; width one carries no history")

    sequences = x.shape[0] if cu_seqlens is None else cu_seqlens.shape[0] - 1
    channels = x.shape[2]
    expected_tail = (weight.shape[1] - 1, channels)
    if state.ndim != 3 or state.shape[1:] != expected_tail or state.shape[0] < 1:
        raise ValueError(f"state must have shape [num_slots, {expected_tail[0]}, {channels}], got {tuple(state.shape)}")
    _validate_state_pool(x, state)
    validate_state_indices(state_indices, sequences, x.device)
    validate_has_initial_state(has_initial_state, sequences, x.device)
    if reject_aliasing:
        _reject_aliasing(state, (x, weight, state_indices, has_initial_state, cu_seqlens))


def validate_config(config: ShortConvConfig, channels: int, name: str) -> None:
    """Reject non-integer schedules and configurations that cannot form safe channel groups.

    Every CuTeDSL training forward checks its schedule, so plain ints skip the ABC check.
    """
    threads, channels_per_thread, times_per_block = fields = config.as_tuple()
    if not type(threads) is type(channels_per_thread) is type(times_per_block) is int and not all(
        isinstance(field, Integral) for field in fields
    ):
        raise TypeError(f"{name} fields must be integers")
    if threads < 32 or threads > 1024 or threads % 32 != 0:
        raise ValueError(f"{name}.threads must be a warp multiple in [32, 1024]")
    if channels_per_thread < 1 or channels % channels_per_thread != 0:
        raise ValueError(f"C must be divisible by positive {name}.channels_per_thread")
    if times_per_block < 1:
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


def validate_cute_forward(
    x: torch.Tensor,
    weight: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    initial_state: torch.Tensor | None,
    schedule: list[int],
) -> ShortConvConfig:
    """Check the CuTeDSL training forward operator's operands and return its schedule."""
    validate_inputs(x, weight, cu_seqlens, initial_state)
    validate_contiguous(weight=weight, initial_state=initial_state)
    config = ShortConvConfig(*schedule)
    validate_config(config, x.shape[2], "forward_config")
    return config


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
    "validate_channel_contiguous_input",
    "validate_compact_slots",
    "validate_config",
    "validate_contiguous",
    "validate_cute_forward",
    "validate_decode_inputs",
    "validate_initial_state",
    "validate_inputs",
    "validate_paged_inputs",
    "validate_schedules",
    "validate_spec_decode_inputs",
    "validate_triton_activation",
]
