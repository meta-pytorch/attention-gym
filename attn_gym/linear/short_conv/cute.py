# Copyright (c) 2025 Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CuTeDSL causal depthwise convolution with a first-order backward.

The implementation accepts FP16, BF16, or FP32 ``[B, T, C]`` input with contiguous channels
and reads it in place through its batch and token strides, treating every batch row as an
independent sequence. Dense inputs may supply their preceding ``W - 1`` input positions as
functional state. An optional CUDA ``cu_seqlens`` tensor instead delimits independent
sequences packed into ``[1, T, C]``. Its final offset is the dynamic active endpoint and may
be smaller than the physical capacity ``T``. Inference prefill and decode can instead address
a mutable paged history pool directly. Each thread owns a compile-time number of adjacent
channels. Forward stages its input window in registers, while backward computes input
gradients and FP32 weight-gradient partials followed by a Torch reduction.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from numbers import Integral
from typing import NamedTuple, TypedDict

import torch

from attn_gym._backends.arch import get_device_properties
from attn_gym._backends.cute.utils import (
    TMA_ALIGNMENT_BYTES,
    align_tensor_base,
    cute_dtype,
    requires_int64_abi,
    tensor_supports_contiguous_dim,
)
from attn_gym._backends.tune import tune
from attn_gym._cu_seqlens import validate_packed_offsets
from attn_gym.linear.short_conv import ops as short_conv_ops
from attn_gym.linear.short_conv._common import ShortConvConfig, ShortConvKernel
from attn_gym.linear.short_conv.activations import Activation, resolve_activation
from attn_gym.linear.short_conv.backward import (
    CausalConv1dSiluInitialStateGradient,
    CausalConv1dSiluInputGradient,
    CausalConv1dSiluInputGradientTma,
    CausalConv1dSiluWeightGradientPartials,
    CausalConv1dSiluWeightGradientPartialsTma,
    ShortConvTmaKernel,
    _compile_initial_state_gradient,
    _compile_input_gradient,
    _compile_weight_gradient,
)
from attn_gym.linear.short_conv.forward import (
    CausalConv1dPagedForward,
    CausalConv1dPagedStateUpdate,
    CausalConv1dSiluDecode,
    CausalConv1dSiluForward,
    CausalConv1dSpecDecode,
    _compile_decode,
    _compile_forward,
    _compile_paged_forward,
    _compile_paged_state_update,
    _compile_spec_decode,
)
from attn_gym.linear.types import SpecDecodeHistory
from attn_gym.types import KernelOptionSpec, validate_kernel_options
from attn_gym.utils import cdiv
from attn_gym.warpdrive.scheduling import INT32_MAX, OneShot

SHORT_CONV_DTYPES = {dtype: cute_dtype(dtype) for dtype in (torch.float16, torch.bfloat16, torch.float32)}


_PERSISTENT_TMA_DX_CTAS_PER_SM = 8


def _persistent_tma_dx_workers(
    channels: int,
    config: ShortConvConfig,
    device: torch.device,
) -> int:
    """Return the hardware-bound worker cap; the launcher clamps it to runtime T."""
    channel_blocks = cdiv(channels, config.threads * config.channels_per_thread)
    device_workers = get_device_properties(device).multi_processor_count * _PERSISTENT_TMA_DX_CTAS_PER_SM
    return cdiv(device_workers, channel_blocks)


@dataclass(frozen=True)
class ShortConvTunedConfig:
    """Selected specializations for forward and both first-order gradients."""

    forward: ShortConvConfig
    input_gradient: ShortConvConfig
    weight_gradient: ShortConvConfig

    @classmethod
    def default(
        cls,
        dtype: torch.dtype = torch.bfloat16,
        *,
        packed: bool = False,
    ) -> ShortConvTunedConfig:
        """Return measured GB300 defaults for one storage dtype and layout mode."""
        if dtype not in SHORT_CONV_DTYPES:
            raise ValueError(f"unsupported short-convolution dtype {dtype}")
        return cls(*_DEFAULT_SCHEDULES[dtype == torch.float32, packed])

    def kernel_options(self) -> ShortConvKernelOptions:
        """Return these specializations as ``kernel_options`` for :func:`causal_conv1d`."""
        return {
            "forward_config": self.forward,
            "input_grad_config": self.input_gradient,
            "weight_grad_config": self.weight_gradient,
        }


# Rows are (FP32 storage, packed layout); FP16 and BF16 use the same schedules.
_DEFAULT_SCHEDULES = {
    (False, False): (
        ShortConvConfig(128, 4, 16),
        ShortConvConfig(128, 2, 32),
        ShortConvConfig(128, 2, 64),
    ),
    (False, True): (
        ShortConvConfig(128, 4, 16),
        ShortConvConfig(128, 4, 16),
        ShortConvConfig(128, 2, 32),
    ),
    (True, False): (
        ShortConvConfig(128, 4, 4),
        ShortConvConfig(128, 2, 12),
        ShortConvConfig(128, 2, 160),
    ),
    (True, True): (
        ShortConvConfig(128, 4, 4),
        ShortConvConfig(128, 2, 16),
        ShortConvConfig(128, 4, 32),
    ),
}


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


DECODE_KERNEL_OPTION_SPEC: KernelOptionSpec = {"forward_config": (ShortConvConfig, None)}
KERNEL_OPTION_SPEC: KernelOptionSpec = {
    **DECODE_KERNEL_OPTION_SPEC,
    "input_grad_config": (ShortConvConfig, None),
    "weight_grad_config": (ShortConvConfig, None),
    "persistent_tma_input_gradient": (bool, False),
}


def _sequence_grid(sequences: int) -> str:
    """Pick the static grid of NOTE [Sequence launch grids] for one launch."""
    # Only the sequence count can pass a grid limit: grid.x fits any channel-block count, and
    # the rows are bounded by the unrolled width.
    return OneShot.grid_for((1, 1, sequences))


def _time_grid(rows: int, packed: bool, tokens: int, channels: int, config: ShortConvConfig) -> str:
    """Pick the static grid of NOTE [Long-sequence launch grids] for one time-tiled launch over
    ``rows`` dense batch rows (one packed row), or raise when no grid can launch the space."""
    space = (
        cdiv(tokens, config.times_per_block),
        cdiv(channels, config.threads * config.channels_per_thread),
        1 if packed else rows,
    )
    ctas = space[0] * space[1] * space[2]
    # The launch bounds every stream's item count by Int32 (BoundWork.grid).
    if ctas > INT32_MAX:
        raise ValueError(
            f"{space[2]} rows x {space[0]} time tiles x {space[1]} channel blocks are {ctas} "
            f"short-convolution CTAs, more than one launch can index ({INT32_MAX}); split the "
            "batch or the sequence"
        )
    return OneShot.grid_for(space)


def _supports_tma(
    config: ShortConvConfig,
    selected: ShortConvConfig | None,
    channels: int,
    width: int,
    major: int,
) -> bool:
    """TMA zero-fills partial time boxes; only the schedule and channel tile must fit."""
    return (
        major >= 9
        and config == selected
        and width > 1
        and channels % (config.threads * config.channels_per_thread) == 0
        and config.times_per_block % ShortConvTmaKernel.tma_stage_tokens == 0
    )


def _input_tma_schedule(dtype: torch.dtype, packed: bool) -> ShortConvConfig | None:
    if dtype == torch.float32 and not packed:
        return None
    return ShortConvTunedConfig.default(dtype, packed=packed).input_gradient


def _validate_channel_contiguous_input(x: torch.Tensor, *, allow_meta: bool) -> None:
    """A raw Meta dispatch has no physical device; CUDA and fake-CUDA use the same metadata."""
    if x.dtype not in SHORT_CONV_DTYPES or not (x.is_cuda or (allow_meta and x.is_meta)) or x.stride(-1) != 1:
        raise ValueError("x must be a CUDA FP16, BF16, or FP32 tensor with contiguous channels")


def _validate_inputs(
    x: torch.Tensor,
    weight: torch.Tensor,
    cu_seqlens: torch.Tensor | None = None,
    initial_state: torch.Tensor | None = None,
    *,
    allow_meta: bool = False,
) -> None:
    """Validate the shared training, tuning, and paged-prefill tensor contract."""
    if x.ndim != 3:
        raise ValueError(f"x must have shape [B, T, C], got {tuple(x.shape)}")
    if x.shape[0] < 1 or x.shape[1] < 1 or x.shape[2] < 1:
        raise ValueError(f"x must have positive B, T, and C dimensions, got {tuple(x.shape)}")
    _validate_channel_contiguous_input(x, allow_meta=allow_meta)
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


def _validate_state_pool(x: torch.Tensor, state: torch.Tensor) -> None:
    """Validate a mutable history pool of compact, non-overlapping ``[L, C]`` slots, ``L = state.shape[1]``."""
    rows, channels = state.shape[1], x.shape[-1]
    if state.dtype != x.dtype or state.device != x.device:
        raise ValueError("state must match x dtype and be on x.device")
    if state.stride()[1:] != (channels, 1):
        raise ValueError(f"state must be contiguous within each [{rows}, {channels}] slot")
    if state.stride(0) < rows * channels:
        raise ValueError("state slots must not overlap")


def _validate_sequence_vector(
    x: torch.Tensor,
    tensor: torch.Tensor | None,
    sequences: int,
    dtype: torch.dtype,
    name: str,
) -> None:
    """Validate an optional contiguous per-sequence vector on ``x.device``."""
    if tensor is not None and (
        tensor.shape != (sequences,) or tensor.dtype != dtype or tensor.device != x.device or not tensor.is_contiguous()
    ):
        dtype_name = str(dtype).removeprefix("torch.")
        raise ValueError(f"{name} must be contiguous {dtype_name} with shape ({sequences},) on x.device")


def _validate_decode_inputs(
    x: torch.Tensor,
    weight: torch.Tensor,
    state: torch.Tensor,
    state_indices: torch.Tensor | None,
    has_initial_state: torch.Tensor | None = None,
    *,
    allow_meta: bool = False,
) -> None:
    """Validate the one-token in-place decode tensor contract."""
    if x.ndim != 2:
        raise ValueError(f"x must have shape [num_sequences, C], got {tuple(x.shape)}")
    if x.shape[0] < 1 or x.shape[1] < 1:
        raise ValueError(f"x must have positive sequence and channel dimensions, got {tuple(x.shape)}")
    _validate_channel_contiguous_input(x, allow_meta=allow_meta)
    if weight.ndim != 2 or weight.shape[0] != x.shape[1] or weight.shape[1] < 2:
        raise ValueError(f"weight must have shape [{x.shape[1]}, W] with W >= 2, got {tuple(weight.shape)}")
    if weight.dtype != x.dtype or weight.device != x.device or not weight.is_contiguous():
        raise ValueError("weight must match x dtype and be contiguous on x.device")

    sequences, channels = x.shape
    slots = sequences if state_indices is None else (state.shape[0] if state.ndim == 3 else -1)
    expected_state = (slots, weight.shape[1] - 1, channels)
    if slots < 1 or state.ndim != 3 or state.shape != expected_state:
        raise ValueError(f"state must have shape {expected_state}, got {tuple(state.shape)}")
    _validate_state_pool(x, state)
    _validate_sequence_vector(x, state_indices, sequences, torch.int32, "state_indices")
    _validate_sequence_vector(x, has_initial_state, sequences, torch.bool, "has_initial_state")


def _validate_spec_decode_inputs(
    x: torch.Tensor,
    weight: torch.Tensor,
    state: torch.Tensor,
    state_indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
    *,
    allow_meta: bool = False,
) -> None:
    """Validate the speculative verify-row tensor contract of the custom op."""
    if x.ndim != 2 or x.shape[1] < 1:
        raise ValueError(f"x must have shape [T, C], got {tuple(x.shape)}")
    _validate_channel_contiguous_input(x, allow_meta=allow_meta)
    channels = x.shape[1]
    if weight.ndim != 2 or weight.shape[0] != channels or weight.shape[1] < 2:
        raise ValueError(
            f"weight must have shape [{channels}, W] with W >= 2, got {tuple(weight.shape)}"
        )
    if weight.dtype != x.dtype or weight.device != x.device or not weight.is_contiguous():
        raise ValueError("weight must match x dtype and be contiguous on x.device")
    validate_packed_offsets(cu_seqlens, x.device)
    sequences = cu_seqlens.shape[0] - 1
    if (
        state_indices.shape != (sequences,)
        or state_indices.dtype != torch.int32
        or state_indices.device != x.device
    ):
        raise ValueError(f"state_indices must be int32 with shape ({sequences},) on x.device")
    _validate_sequence_vector(
        x, num_accepted_tokens, sequences, torch.int32, "num_accepted_tokens"
    )
    if state.ndim != 3 or state.shape[2] != channels or state.shape[1] < weight.shape[1] - 1:
        raise ValueError(
            f"state must have shape [num_slots, L, {channels}] with L >= {weight.shape[1] - 1}, "
            f"got {tuple(state.shape)}"
        )
    _validate_state_pool(x, state)


def _validate_paged_inputs(
    x: torch.Tensor,
    weight: torch.Tensor,
    state: torch.Tensor,
    state_indices: torch.Tensor,
    has_initial_state: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    *,
    allow_meta: bool = False,
) -> None:
    """Validate multi-token convolution over a mutable paged history pool."""
    _validate_inputs(x, weight, cu_seqlens, allow_meta=allow_meta)
    if weight.shape[1] < 2:
        raise ValueError("paged causal convolution requires W >= 2; width one carries no history")

    sequences = x.shape[0] if cu_seqlens is None else cu_seqlens.shape[0] - 1
    channels = x.shape[2]
    expected_tail = (weight.shape[1] - 1, channels)
    if state.ndim != 3 or state.shape[1:] != expected_tail or state.shape[0] < 1:
        raise ValueError(f"state must have shape [num_slots, {expected_tail[0]}, {channels}], got {tuple(state.shape)}")
    _validate_state_pool(x, state)
    _validate_sequence_vector(x, state_indices, sequences, torch.int32, "state_indices")
    _validate_sequence_vector(x, has_initial_state, sequences, torch.bool, "has_initial_state")


def _needs_int64(x: torch.Tensor, *tensors: torch.Tensor | None) -> bool:
    """Return whether a ``[B, T, C]`` launch needs 64-bit offsets and ABI fields."""
    # The flattened row count is itself an ABI field, not just an address bound.
    return x.shape[0] * x.shape[1] > 2**31 - 1 or requires_int64_abi(x, *tensors)


def _input_alignment(x: torch.Tensor, config: ShortConvConfig, *, tma: bool = False) -> int:
    """Select the widest input signature ``x`` satisfies in place, in bytes.

    Candidates are TMA's 16 bytes when ``tma`` is set, then one channel group's vector
    width, then the element size, which every channel-contiguous view satisfies.
    """
    vector = min(TMA_ALIGNMENT_BYTES, config.channels_per_thread * x.element_size())
    for alignment in (TMA_ALIGNMENT_BYTES, vector) if tma else (vector,):
        if tensor_supports_contiguous_dim(x, alignment_bytes=alignment):
            return alignment
    return x.element_size()


def _full_time_tiles(tokens: int, config: ShortConvConfig, *, packed: bool) -> bool:
    """Whether a dense forward can skip tail bounds because every time tile is full.

    Packed tiles always bound by the runtime endpoint, so packed launches never key on T.
    """
    return not packed and tokens % config.times_per_block == 0


class _KernelCall(NamedTuple):
    """The kernel of one training launch and its matching runtime operands."""

    kernel: ShortConvKernel
    operands: tuple


class _TrainingProblem:
    """Bind real training operands once, then project each phase onto its compiled ABI."""

    def __init__(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        cu_seqlens: torch.Tensor | None,
        initial_state: torch.Tensor | None,
        activation: Activation,
    ):
        self.x = x
        self.weight = align_tensor_base(weight)
        self.offsets = cu_seqlens
        self.state = None if initial_state is None else align_tensor_base(initial_state).flatten(0, 1)
        self.activation = activation

    def _static(self, config: ShortConvConfig, alignment: int) -> tuple:
        """The constructor arguments every training kernel shares."""
        return (
            self.x.shape[2],
            self.weight.shape[1],
            config,
            SHORT_CONV_DTYPES[self.x.dtype],
            alignment,
            self.activation,
            self.offsets is not None,
            self.state is not None,
        )

    def grid(self, config: ShortConvConfig) -> str:
        x = self.x
        return _time_grid(x.shape[0], self.offsets is not None, x.shape[1], x.shape[2], config)

    def forward(self, config: ShortConvConfig, output: torch.Tensor) -> _KernelCall:
        tokens = self.x.shape[1]
        kernel = CausalConv1dSiluForward.get_or_build(
            *self._static(config, _input_alignment(self.x, config)),
            _needs_int64(self.x, self.weight, output, self.state),
            _full_time_tiles(tokens, config, packed=self.offsets is not None),
            self.grid(config),
        )
        return _KernelCall(kernel, (self.x, self.weight, output, self.offsets, self.state, tokens))

    def input_gradient(
        self,
        config: ShortConvConfig,
        dy: torch.Tensor,
        dx: torch.Tensor,
        *,
        persistent: bool = False,
    ) -> _KernelCall:
        x = self.x
        packed = self.offsets is not None
        eligible = _supports_tma(
            config,
            _input_tma_schedule(x.dtype, packed),
            x.shape[2],
            self.weight.shape[1],
            get_device_properties(x.device).major,
        )
        alignment = _input_alignment(x, config, tma=eligible)
        use_tma = eligible and alignment == TMA_ALIGNMENT_BYTES
        workers = 0
        if persistent:
            if not (packed and eligible):
                raise ValueError("persistent TMA input gradients require a packed staged specialization")
            if not use_tma:
                raise ValueError(
                    "persistent TMA input gradients require x's base and outer strides to be "
                    f"{TMA_ALIGNMENT_BYTES}-byte aligned"
                )
            workers = _persistent_tma_dx_workers(x.shape[2], config, x.device)
        static = (
            *self._static(config, alignment),
            _needs_int64(x, self.weight, dy, dx, self.state),
            self.grid(config),
        )
        kernel = (
            CausalConv1dSiluInputGradientTma.get_or_build(*static, workers)
            if use_tma
            else CausalConv1dSiluInputGradient.get_or_build(*static)
        )
        return _KernelCall(kernel, (x, self.weight, dy, dx, self.offsets, self.state, x.shape[1]))

    def weight_gradient(self, config: ShortConvConfig, dy: torch.Tensor, partials: torch.Tensor) -> _KernelCall:
        x = self.x
        # Unlike dX, dW has a staged default even for dense FP32.
        selected = ShortConvTunedConfig.default(x.dtype, packed=self.offsets is not None).weight_gradient
        # Portable dW also uses the widest aligned signature, independently of TMA eligibility.
        alignment = _input_alignment(x, config, tma=True)
        use_tma = alignment == TMA_ALIGNMENT_BYTES and _supports_tma(
            config,
            selected,
            x.shape[2],
            self.weight.shape[1],
            get_device_properties(x.device).major,
        )
        kernel_type = CausalConv1dSiluWeightGradientPartialsTma if use_tma else CausalConv1dSiluWeightGradientPartials
        kernel = kernel_type.get_or_build(
            *self._static(config, alignment),
            _needs_int64(x, self.weight, dy, partials, self.state),
            self.grid(config),
        )
        return _KernelCall(kernel, (x, self.weight, dy, partials, self.offsets, self.state, x.shape[1]))

    def partials(self, config: ShortConvConfig) -> torch.Tensor:
        batches, tokens, channels = self.x.shape
        return self.x.new_empty(
            (batches, cdiv(tokens, config.times_per_block), channels, self.weight.shape[1]),
            dtype=torch.float32,
        )


def _launch_forward(
    x: torch.Tensor,
    weight: torch.Tensor,
    config: ShortConvConfig,
    cu_seqlens: torch.Tensor | None = None,
    initial_state: torch.Tensor | None = None,
    *,
    activation: str | None,
) -> torch.Tensor:
    problem = _TrainingProblem(x, weight, cu_seqlens, initial_state, resolve_activation(activation))
    output = x.new_empty(x.shape)
    call = problem.forward(config, output.flatten(0, 1))
    _compile_forward(call.kernel)(*call.operands)
    return output


def _launch_backward(
    x: torch.Tensor,
    weight: torch.Tensor,
    grad_output: torch.Tensor,
    input_config: ShortConvConfig,
    weight_config: ShortConvConfig,
    cu_seqlens: torch.Tensor | None = None,
    initial_state: torch.Tensor | None = None,
    compute_initial_state_grad: bool = True,
    *,
    persistent_tma_input_gradient: bool = False,
    activation: str | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Launch on ``x`` in place; autograd routes its contiguous gradient back through any view."""
    problem = _TrainingProblem(x, weight, cu_seqlens, initial_state, resolve_activation(activation))
    dy = align_tensor_base(grad_output.contiguous()).flatten(0, 1)
    grad_x = x.new_empty(x.shape)
    dx = problem.input_gradient(input_config, dy, grad_x.flatten(0, 1), persistent=persistent_tma_input_gradient)
    _compile_input_gradient(dx.kernel)(*dx.operands)
    partials = problem.partials(weight_config)
    dw = problem.weight_gradient(weight_config, dy, partials)
    _compile_weight_gradient(dw.kernel)(*dw.operands)
    grad_initial_state = None
    if initial_state is not None and compute_initial_state_grad:
        if weight.shape[1] == 1:
            grad_initial_state = torch.zeros_like(initial_state)
        else:
            grad_initial_state = torch.empty_like(initial_state)
            kernel = CausalConv1dSiluInitialStateGradient.get_or_build(
                x.shape[2],
                weight.shape[1],
                ShortConvConfig(input_config.threads, input_config.channels_per_thread, 1),
                SHORT_CONV_DTYPES[x.dtype],
                _input_alignment(x, input_config),
                problem.activation,
                cu_seqlens is not None,
                _sequence_grid(initial_state.shape[0]),
                _needs_int64(x, problem.weight, dy, problem.state, grad_initial_state),
            )
            _compile_initial_state_gradient(kernel)(
                x,
                problem.weight,
                problem.state,
                dy,
                grad_initial_state.flatten(0, 1),
                cu_seqlens,
                x.shape[1],
            )
    return grad_x, partials.sum(dim=(0, 1)).to(x.dtype), grad_initial_state


def _compatible_config(config: ShortConvConfig, channels: int) -> ShortConvConfig:
    """Adapt the packed channel width while preserving the tuned schedule."""
    if channels % config.channels_per_thread == 0:
        return config
    channels_per_thread = 1
    for divisor in range(config.channels_per_thread, 1, -1):
        if config.channels_per_thread % divisor == 0 and channels % divisor == 0:
            channels_per_thread = divisor
            break
    return ShortConvConfig(config.threads, channels_per_thread, config.times_per_block)


def _default_decode_config(x: torch.Tensor, width: int, activation: str | None) -> ShortConvConfig:
    """Select the measured one-token schedule for the active architecture."""
    default = ShortConvTunedConfig.default(x.dtype).forward
    if x.dtype is torch.bfloat16 and width == 4 and activation == "silu":
        major = get_device_properties(x.device).major
        if major == 9:
            # Narrower channel ownership gives Qwen's small H100 decode grids more CTAs.
            default = ShortConvConfig(
                default.threads,
                1 if x.shape[0] <= 8 else 2,
                default.times_per_block,
            )
        elif major == 10 and x.shape[0] <= 256 and x.shape[1] in (768, 1536, 3072, 6144):
            local_heads = x.shape[1] // (3 * 128)
            sequence_heads = x.shape[0] * local_heads
            default = ShortConvConfig(
                default.threads,
                1 if sequence_heads <= 128 else 2,
                default.times_per_block,
            )
    return _compatible_config(default, x.shape[1])


def _candidate_configs(
    kind: str,
    channels: int,
    dtype: torch.dtype = torch.bfloat16,
    *,
    packed: bool = False,
) -> tuple[ShortConvConfig, ...]:
    """Return the focused schedule space used by the explicit tuning flow."""
    defaults = ShortConvTunedConfig.default(dtype, packed=packed)
    if kind == "forward":
        default = defaults.forward
        candidates = (
            ShortConvConfig(64, 4, 8),
            ShortConvConfig(128, 2, 8),
            ShortConvConfig(128, 4, 4),
            ShortConvConfig(128, 4, 8),
            ShortConvConfig(128, 4, 16),
            ShortConvConfig(256, 4, 8),
        )
    elif kind == "input_gradient":
        default = defaults.input_gradient
        candidates = (
            ShortConvConfig(64, 4, 8),
            ShortConvConfig(128, 2, 8),
            ShortConvConfig(128, 4, 6),
            ShortConvConfig(128, 4, 8),
            ShortConvConfig(128, 4, 10),
            ShortConvConfig(128, 4, 12),
            ShortConvConfig(256, 4, 8),
        )
    elif kind == "weight_gradient":
        default = defaults.weight_gradient
        candidates = (
            ShortConvConfig(64, 4, 128),
            ShortConvConfig(128, 2, 64),
            ShortConvConfig(128, 4, 32),
            ShortConvConfig(128, 4, 64),
            ShortConvConfig(128, 4, 128),
            ShortConvConfig(256, 4, 128),
        )
    else:  # pragma: no cover - internal callers use the literals above.
        raise ValueError(f"unknown short-convolution kernel kind {kind!r}")
    candidates = (*candidates, _compatible_config(default, channels))
    return tuple(dict.fromkeys(config for config in candidates if channels % config.channels_per_thread == 0))


def tune_causal_conv1d(
    x: torch.Tensor,
    weight: torch.Tensor,
    grad_output: torch.Tensor,
    *,
    activation: str | None = None,
    cu_seqlens: torch.Tensor | None = None,
    initial_state: torch.Tensor | None = None,
    forward_configs: Iterable[ShortConvConfig] | None = None,
    input_grad_configs: Iterable[ShortConvConfig] | None = None,
    weight_grad_configs: Iterable[ShortConvConfig] | None = None,
    parallel_compile: bool = True,
) -> ShortConvTunedConfig:
    """Compile and benchmark forward, input-gradient, and weight-gradient schedules.

    Width is an operation parameter and is specialized but not autotuned. Packed
    offsets, activation, and initial state use the same inputs accepted by the public
    operation. Pass the result to :func:`causal_conv1d` as
    ``kernel_options=tuned.kernel_options()``.
    Tuning uses the shared CuTeDSL ``tune`` flow: cached variants compile in
    parallel and execute sequentially under the vetted Inductor GPU benchmarker.
    """
    resolved_activation = resolve_activation(activation)
    # Script-defined (__main__) activations cannot be pickled into the fresh
    # compiler driver; compile those candidates in this process instead.
    parallel_compile = parallel_compile and resolved_activation.crosses_process_boundary
    _validate_inputs(x, weight, cu_seqlens, initial_state)
    if grad_output.shape != x.shape or grad_output.dtype != x.dtype:
        raise ValueError("grad_output must match x shape and dtype")
    if grad_output.device != x.device or not grad_output.is_contiguous():
        raise ValueError("grad_output must be contiguous on x.device")

    problem = _TrainingProblem(
        x, weight, cu_seqlens, None if weight.shape[1] == 1 else initial_state, resolved_activation
    )
    batches, tokens, channels = x.shape
    dy = align_tensor_base(grad_output).flatten(0, 1)

    def select(
        kind: str,
        configs: Iterable[ShortConvConfig] | None,
        name: str,
        compile_fn: Callable,
        project: Callable[[ShortConvConfig], _KernelCall],
    ) -> ShortConvConfig:
        configs = (
            _candidate_configs(kind, channels, x.dtype, packed=cu_seqlens is not None)
            if configs is None
            else tuple(configs)
        )
        calls = {}
        for config in configs:
            _validate_config(config, channels, name)
            calls[config] = project(config)
        return tune(
            configs,
            compile_fn,
            lambda kernel, config: kernel(*calls[config].operands),
            compile_call=lambda config: (calls[config].kernel,),
            parallel_compile=parallel_compile,
        )

    # The phases run sequentially and overwrite the same compact [B*T, C] destination.
    output = x.new_empty(batches * tokens, channels)
    forward = select(
        "forward",
        forward_configs,
        "forward_configs",
        _compile_forward,
        lambda config: problem.forward(config, output),
    )
    input_gradient = select(
        "input_gradient",
        input_grad_configs,
        "input_grad_configs",
        _compile_input_gradient,
        lambda config: problem.input_gradient(config, dy, output),
    )
    weight_gradient = select(
        "weight_gradient",
        weight_grad_configs,
        "weight_grad_configs",
        _compile_weight_gradient,
        lambda config: problem.weight_gradient(config, dy, problem.partials(config)),
    )
    return ShortConvTunedConfig(forward, input_gradient, weight_gradient)


def _launch_decode(
    x: torch.Tensor,
    weight: torch.Tensor,
    state: torch.Tensor,
    config: ShortConvConfig,
    state_indices: torch.Tensor | None,
    *,
    activation: str | None,
    has_initial_state: torch.Tensor | None = None,
) -> torch.Tensor:
    """Allocate a contiguous output and launch the compiled decode on ``x`` in place."""
    resolved_activation = resolve_activation(activation)
    weight = align_tensor_base(weight)
    if state.data_ptr() % 16 != 0:
        raise ValueError("state storage must be 16-byte aligned for the in-place advance")
    channels = x.shape[1]
    width = weight.shape[1]
    dtype = SHORT_CONV_DTYPES[x.dtype]
    output = x.new_empty(x.shape)
    kernel = CausalConv1dSiluDecode.get_or_build(
        channels,
        width,
        # Decode has no time tile, so the caller's tile size stays out of the compile key.
        ShortConvConfig(config.threads, config.channels_per_thread, 1),
        dtype,
        _input_alignment(x, config),
        resolved_activation,
        state_indices is not None,
        _sequence_grid(x.shape[0]),
        has_initial_state is not None,
    )
    _compile_decode(kernel)(x, weight, output, state, state_indices, has_initial_state)
    return output


def _launch_paged_forward(
    x: torch.Tensor,
    weight: torch.Tensor,
    state: torch.Tensor,
    state_indices: torch.Tensor,
    has_initial_state: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    config: ShortConvConfig,
    *,
    activation: str | None,
) -> torch.Tensor:
    """Run paged prefill and advance selected history slots in place."""
    resolved_activation = resolve_activation(activation)
    weight = align_tensor_base(weight)
    if state.data_ptr() % 16 != 0:
        raise ValueError("state storage must be 16-byte aligned for the in-place advance")
    batches, tokens, channels = x.shape
    width = weight.shape[1]
    packed = cu_seqlens is not None
    dtype = SHORT_CONV_DTYPES[x.dtype]
    output = x.new_empty(x.shape)
    use_int64_offsets = _needs_int64(x, output)
    # Both kernels share channel ownership, so they read x through one signature.
    input_alignment = _input_alignment(x, config)
    forward_kernel = CausalConv1dPagedForward.get_or_build(
        channels,
        width,
        config,
        dtype,
        input_alignment,
        resolved_activation,
        packed,
        has_initial_state is not None,
        use_int64_offsets,
        _time_grid(state_indices.shape[0], packed, tokens, channels, config),
    )
    _compile_paged_forward(forward_kernel)(
        x,
        weight,
        output.view(batches * tokens, channels),
        cu_seqlens,
        state,
        state_indices,
        has_initial_state,
        tokens,
    )
    state_kernel = CausalConv1dPagedStateUpdate.get_or_build(
        channels,
        width,
        ShortConvConfig(config.threads, config.channels_per_thread, 1),
        dtype,
        input_alignment,
        packed,
        has_initial_state is not None,
        _sequence_grid(state_indices.shape[0]),
        use_int64_offsets,
    )
    _compile_paged_state_update(state_kernel)(
        x,
        state,
        state_indices,
        has_initial_state,
        cu_seqlens,
        tokens,
    )
    return output


def _cute_short_conv_fwd_cuda(
    x: torch.Tensor,
    weight: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    initial_state: torch.Tensor | None,
    schedule: list[int],
    *,
    activation: str | None = None,
) -> torch.Tensor:
    return _launch_forward(x, weight, ShortConvConfig(*schedule), cu_seqlens, initial_state, activation=activation)


torch.library.impl("attn_gym::_cute_short_conv_fwd", "CUDA", _cute_short_conv_fwd_cuda)


def _cute_short_conv_paged_fwd_cuda(
    x: torch.Tensor,
    weight: torch.Tensor,
    state: torch.Tensor,
    state_indices: torch.Tensor,
    has_initial_state: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    *,
    activation: str | None = None,
) -> torch.Tensor:
    """Launch paged prefill with the tuned forward defaults."""
    _validate_paged_inputs(x, weight, state, state_indices, has_initial_state, cu_seqlens)
    default = ShortConvTunedConfig.default(x.dtype, packed=cu_seqlens is not None).forward
    config = _compatible_config(default, x.shape[2])
    return _launch_paged_forward(
        x,
        weight,
        state,
        state_indices,
        has_initial_state,
        cu_seqlens,
        config,
        activation=activation,
    )


torch.library.impl("attn_gym::_cute_short_conv_paged_fwd", "CUDA", _cute_short_conv_paged_fwd_cuda)


def _cute_short_conv_decode_cuda(
    x: torch.Tensor,
    weight: torch.Tensor,
    state: torch.Tensor,
    state_indices: torch.Tensor | None,
    schedule: list[int] | None = None,
    *,
    activation: str | None = None,
    has_initial_state: torch.Tensor | None = None,
) -> torch.Tensor:
    _validate_decode_inputs(x, weight, state, state_indices, has_initial_state)
    if schedule is None:
        config = _default_decode_config(x, weight.shape[1], activation)
    else:
        config = ShortConvConfig(*schedule)
        _validate_config(config, x.shape[1], "forward_config")
    return _launch_decode(
        x,
        weight,
        state,
        config,
        state_indices,
        activation=activation,
        has_initial_state=has_initial_state,
    )


torch.library.impl("attn_gym::_cute_short_conv_decode", "CUDA", _cute_short_conv_decode_cuda)


def _spec_decode_config(channels: int, sequences: int, element_size: int) -> ShortConvConfig:
    """Select 256 threads with one channel each for small grids, 4-byte channel groups after.

    Measured on B200 (BF16, W = 4, C = 4096/8192, N = 1-256, L2-cold state): switching above
    ``sequences * channels = 65536`` averages within 1.6% of the best configuration (worst 8%).
    """
    channels_per_thread = 1 if sequences * channels <= 65536 else max(1, 4 // element_size)
    while channels % channels_per_thread:
        channels_per_thread //= 2
    return ShortConvConfig(256, channels_per_thread, 1)


def _cute_short_conv_spec_decode_cuda(
    x: torch.Tensor,
    weight: torch.Tensor,
    state: torch.Tensor,
    state_indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
    schedule: list[int] | None,
    activation: str | None,
) -> torch.Tensor:
    """Allocate a contiguous output and launch the compiled speculative decode."""
    _validate_spec_decode_inputs(x, weight, state, state_indices, cu_seqlens, num_accepted_tokens)
    if any(
        torch._C._overlaps(state, tensor)
        for tensor in (x, weight, state_indices, cu_seqlens, num_accepted_tokens)
    ):
        raise ValueError("state must not alias any other causal_conv1d_decode input")
    channels, width = weight.shape
    sequences = cu_seqlens.shape[0] - 1
    if schedule is None:
        config = _spec_decode_config(channels, sequences, x.element_size())
    else:
        config = ShortConvConfig(*schedule)
        _validate_config(config, channels, "forward_config")
    if state.data_ptr() % 16:
        raise ValueError("state storage must be 16-byte aligned for the in-place advance")
    vector_bytes = min(16, config.channels_per_thread * x.element_size())
    alignment = (
        vector_bytes
        if tensor_supports_contiguous_dim(x, alignment_bytes=vector_bytes)
        else x.element_size()
    )
    output = x.new_empty(x.shape)
    op = CausalConv1dSpecDecode.get_or_build(
        channels,
        width,
        state.shape[1],
        SHORT_CONV_DTYPES[x.dtype],
        resolve_activation(activation),
        config.threads,
        config.channels_per_thread,
        alignment,
        OneShot.grid_for((1, 1, sequences)),
    )
    _compile_spec_decode(op)(
        x, align_tensor_base(weight), output, state, state_indices, cu_seqlens, num_accepted_tokens
    )
    return output


torch.library.impl(
    "attn_gym::_cute_short_conv_spec_decode", "CUDA", _cute_short_conv_spec_decode_cuda
)


def _cute_short_conv_bwd_cuda(
    x: torch.Tensor,
    weight: torch.Tensor,
    grad_output: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    initial_state: torch.Tensor | None,
    input_schedule: list[int],
    weight_schedule: list[int],
    persistent_tma_input_gradient: bool,
    *,
    activation: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Keep the configured first-order backward launchers opaque.

    ``initial_state`` remains an optional input for preactivation recomputation,
    but its gradient is never computed; use the ``_with_state_grad`` variant for that.
    """
    grad_x, grad_weight, _ = _launch_backward(
        x,
        weight,
        grad_output,
        ShortConvConfig(*input_schedule),
        ShortConvConfig(*weight_schedule),
        cu_seqlens,
        initial_state,
        compute_initial_state_grad=False,
        persistent_tma_input_gradient=persistent_tma_input_gradient,
        activation=activation,
    )
    return grad_x, grad_weight


def _cute_short_conv_bwd_with_state_grad_cuda(
    x: torch.Tensor,
    weight: torch.Tensor,
    grad_output: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    initial_state: torch.Tensor,
    input_schedule: list[int],
    weight_schedule: list[int],
    persistent_tma_input_gradient: bool,
    *,
    activation: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute the configured first-order backward including the state gradient."""
    grad_x, grad_weight, grad_initial_state = _launch_backward(
        x,
        weight,
        grad_output,
        ShortConvConfig(*input_schedule),
        ShortConvConfig(*weight_schedule),
        cu_seqlens,
        initial_state,
        compute_initial_state_grad=True,
        persistent_tma_input_gradient=persistent_tma_input_gradient,
        activation=activation,
    )
    return grad_x, grad_weight, grad_initial_state


torch.library.impl("attn_gym::_cute_short_conv_bwd", "CUDA", _cute_short_conv_bwd_cuda)
torch.library.impl(
    "attn_gym::_cute_short_conv_bwd_with_state_grad",
    "CUDA",
    _cute_short_conv_bwd_with_state_grad_cuda,
)


@torch.library.register_fake("attn_gym::_cute_short_conv_fwd")
def _forward_fake(x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
    return x.new_empty(x.shape)


@torch.library.register_fake("attn_gym::_cute_short_conv_decode")
def _decode_fake(x, weight, state, state_indices, schedule=None, *, activation=None, has_initial_state=None):
    _validate_decode_inputs(x, weight, state, state_indices, has_initial_state, allow_meta=True)
    if schedule is not None:
        _validate_config(ShortConvConfig(*schedule), x.shape[1], "forward_config")
    return x.new_empty(x.shape)


@torch.library.register_fake("attn_gym::_cute_short_conv_spec_decode")
def _cute_short_conv_spec_decode_fake(
    x, weight, state, state_indices, cu_seqlens, num_accepted_tokens, schedule, activation
):
    _validate_spec_decode_inputs(
        x, weight, state, state_indices, cu_seqlens, num_accepted_tokens, allow_meta=True
    )
    if schedule is not None:
        _validate_config(ShortConvConfig(*schedule), x.shape[1], "forward_config")
    return x.new_empty(x.shape)


@torch.library.register_fake("attn_gym::_cute_short_conv_paged_fwd")
def _paged_forward_fake(x, weight, state, state_indices, has_initial_state, cu_seqlens, *, activation=None):
    _validate_paged_inputs(x, weight, state, state_indices, has_initial_state, cu_seqlens, allow_meta=True)
    return x.new_empty(x.shape)


@torch.library.register_fake("attn_gym::_cute_short_conv_bwd")
def _backward_fake(x: torch.Tensor, weight: torch.Tensor, *args, **kwargs) -> tuple[torch.Tensor, torch.Tensor]:
    """Describe backward output metadata without invoking the compiler."""
    return x.new_empty(x.shape), weight.new_empty(weight.shape)


@torch.library.register_fake("attn_gym::_cute_short_conv_bwd_with_state_grad")
def _backward_with_state_grad_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    grad_output: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    initial_state: torch.Tensor,
    *args,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Describe stateful backward output metadata without invoking the compiler."""
    return *_backward_fake(x, weight), torch.empty_like(initial_state)


class _ShortConv(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        cu_seqlens: torch.Tensor | None,
        initial_state: torch.Tensor | None,
        activation: str | None,
        forward: ShortConvConfig,
        input_grad: ShortConvConfig,
        weight_grad: ShortConvConfig,
        persistent: bool,
    ) -> torch.Tensor:
        ctx.save_for_backward(x, weight, cu_seqlens, initial_state)
        ctx.activation = activation
        ctx.backward_config = (input_grad.as_tuple(), weight_grad.as_tuple(), persistent)
        return short_conv_ops.short_conv_forward_op(
            x, weight, cu_seqlens, initial_state, forward.as_tuple(), activation=activation
        )

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        x, weight, cu_seqlens, initial_state = ctx.saved_tensors
        args = x, weight, grad_output, cu_seqlens, initial_state, *ctx.backward_config
        if ctx.needs_input_grad[3]:
            grad_x, grad_weight, grad_state = short_conv_ops.short_conv_backward_with_state_grad_op(
                *args, activation=ctx.activation
            )
        else:
            grad_x, grad_weight = short_conv_ops.short_conv_backward_op(*args, activation=ctx.activation)
            grad_state = None
        return grad_x, grad_weight, None, grad_state, None, None, None, None, None


def _validate_config(config: ShortConvConfig, channels: int, name: str) -> None:
    """Reject non-integer schedules and configurations that cannot form safe channel groups."""
    if not all(isinstance(field, Integral) for field in config.as_tuple()):
        raise TypeError(f"{name} fields must be integers")
    if config.threads < 32 or config.threads > 1024 or config.threads % 32 != 0:
        raise ValueError(f"{name}.threads must be a warp multiple in [32, 1024]")
    if config.channels_per_thread < 1 or channels % config.channels_per_thread != 0:
        raise ValueError(f"C must be divisible by positive {name}.channels_per_thread")
    if config.times_per_block < 1:
        raise ValueError(f"{name}.times_per_block must be positive")


def dense_final_conv_state(
    x: torch.Tensor,
    initial_state: torch.Tensor | None,
    state_length: int,
) -> torch.Tensor:
    """Return the final dense history for a positive state length."""
    if x.shape[1] >= state_length:
        if initial_state is None:
            return x[:, -state_length:].clone()
        # Preserve the shaped zero gradient of replaced caller history.
        return x[:, -state_length:] + initial_state[:, :0].sum()
    prefix = (
        x.new_zeros(x.shape[0], state_length - x.shape[1], x.shape[2])
        if initial_state is None
        else initial_state[:, x.shape[1] :]
    )
    return torch.cat((prefix, x), dim=1)


def packed_final_conv_state(
    x: torch.Tensor,
    initial_state: torch.Tensor | None,
    state_length: int,
    cu_seqlens: torch.Tensor,
) -> torch.Tensor:
    """Gather final histories from packed sequences without host reads."""
    starts = cu_seqlens[:-1].to(torch.int64)
    ends = cu_seqlens[1:].to(torch.int64)
    offsets = torch.arange(state_length, device=x.device)
    positions = ends[:, None] - state_length + offsets
    from_input = positions >= starts[:, None]
    input_values = x[0, positions.clamp(0, x.shape[1] - 1)]
    if initial_state is None:
        state_values = torch.zeros_like(input_values)
    else:
        state_positions = (offsets + (ends - starts)[:, None]).clamp(0, state_length - 1)
        state_values = initial_state.gather(
            1,
            state_positions[:, :, None].expand(-1, -1, x.shape[2]),
        )
    return torch.where(from_input[:, :, None], input_values, state_values)


def final_conv_state(
    x: torch.Tensor,
    initial_state: torch.Tensor | None,
    state_length: int,
    cu_seqlens: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return each sequence's final short history without copying the complete input."""
    if state_length == 0:
        num_sequences = x.shape[0] if cu_seqlens is None else cu_seqlens.shape[0] - 1
        final_state = x[:, :0].expand(num_sequences, -1, -1).clone()
        return final_state if initial_state is None else final_state + initial_state
    if cu_seqlens is None:
        return dense_final_conv_state(x, initial_state, state_length)
    return packed_final_conv_state(x, initial_state, state_length, cu_seqlens)


def causal_conv1d(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    activation: str | None = None,
    cu_seqlens: torch.Tensor | None = None,
    initial_state: torch.Tensor | None = None,
    return_final_state: bool = False,
    kernel_options: ShortConvKernelOptions | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Apply causal depthwise convolution with an optional fused activation.

    Width is inferred from ``weight.shape[1]`` and compile-time specialized.
    Schedule fields control register shapes, vector partitioning, unrolled loops,
    and block mapping, so changing one compiles and caches a distinct kernel.

    Args:
        x: CUDA FP16, BF16, or FP32 input with shape ``[B, T, C]`` and contiguous
            channels. Batch and token strides are arbitrary, so slices, permutations, and
            expanded views are read in place. Each batch row is convolved as an
            independent sequence.
        weight: Contiguous depthwise weights with shape ``[C, W]`` matching
            ``x`` dtype and device.
        activation: Optional activation fused into the convolution epilogue and
            recomputed by the backward kernels. ``None`` applies no activation;
            ``"silu"`` is built in and :func:`register_activation` adds custom
            names. The name is an ordinary string argument, so compiled graphs
            specialize on it like any other static scalar.
        cu_seqlens: Optional contiguous CUDA int32 offsets delimiting independent
            sequences in a packed ``[1, T, C]`` input. Offsets must be nondecreasing,
            begin at zero, and end at an active endpoint ``L <= T``; repeated offsets
            represent empty padding slots for static-shape CUDA Graph replay. Only
            output positions before ``L`` are defined.
        initial_state: Optional causal history with shape ``[N, W - 1, C]``, where
            ``N`` is the dense batch size or the number of packed sequences. Absence
            is equivalent to an all-zero history.
        return_final_state: Return the final ``W - 1`` input positions with the output.
        kernel_options: Optional :class:`ShortConvKernelOptions` selecting the forward and
            gradient schedules. There is no ``autotune`` key: this operation never benchmarks.

    Returns:
        A contiguous tensor with the same shape, dtype, and device as ``x``. The input
        gradient is also computed contiguous and flows back through any view that produced
        ``x``. For packed input, only output and input-gradient positions in ``[0, L)`` are
        defined; parameter, state, and final-state values exclude the inactive suffix. When
        ``return_final_state`` is true, also returns ``[N, W - 1, C]`` history.
    """
    options = validate_kernel_options(kernel_options, KERNEL_OPTION_SPEC, op_name="causal_conv1d")
    persistent_tma_input_gradient = options["persistent_tma_input_gradient"]
    resolve_activation(activation)
    _validate_inputs(x, weight, cu_seqlens, initial_state)
    channels = x.shape[2]
    kernel_initial_state = None if weight.shape[1] == 1 else initial_state
    defaults = ShortConvTunedConfig.default(
        x.dtype,
        packed=cu_seqlens is not None,
    )
    forward = options["forward_config"] or _compatible_config(defaults.forward, channels)
    input_grad = options["input_grad_config"] or _compatible_config(defaults.input_gradient, channels)
    weight_grad = options["weight_grad_config"] or _compatible_config(defaults.weight_gradient, channels)
    for name in ("forward_config", "input_grad_config", "weight_grad_config"):
        if (config := options[name]) is not None:
            _validate_config(config, channels, name)
    if persistent_tma_input_gradient:
        if cu_seqlens is None:
            raise ValueError("persistent TMA input gradients require packed cu_seqlens")
        # The opaque backward checks the physical target and pointer alignment at execution.
        major = 9 if torch.compiler.is_compiling() else get_device_properties(x.device).major
        if not _supports_tma(input_grad, _input_tma_schedule(x.dtype, True), channels, weight.shape[1], major):
            raise ValueError("persistent TMA input gradients require the staged input-gradient specialization")
    output = _ShortConv.apply(
        x,
        weight,
        cu_seqlens,
        kernel_initial_state,
        activation,
        forward,
        input_grad,
        weight_grad,
        persistent_tma_input_gradient,
    )
    if initial_state is not None and weight.shape[1] == 1:
        output = output + initial_state.sum()
    if not return_final_state:
        return output
    return output, final_conv_state(
        x,
        initial_state,
        weight.shape[1] - 1,
        cu_seqlens,
    )


def paged_causal_conv1d(
    x: torch.Tensor,
    weight: torch.Tensor,
    state_cache: torch.Tensor,
    state_indices: torch.Tensor,
    *,
    activation: str | None = None,
    cu_seqlens: torch.Tensor | None = None,
    has_initial_state: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply multi-token convolution while advancing a paged history in place.

    Args:
        x: ``[B, T, C]`` input with contiguous channels. Batch and token strides are
            arbitrary, as in a column slice of a fused projection, and are read in place.
            With ``cu_seqlens``, ``B`` must be one and the physical token axis contains
            packed logical sequences.
        weight: Contiguous depthwise weights ``[C, W]`` with ``W >= 2``.
        state_cache: Mutable history pool ``[num_slots, W - 1, C]``. Each slot
            must be compact, while padding between slots is supported. The storage
            base must be 16-byte aligned.
        state_indices: Contiguous int32 slot indices, one per logical sequence.
            Positive indices must be unique and less than ``state_cache.shape[0]``.
            Non-positive entries produce zero output and leave the pool untouched.
        activation: Any registered activation name, or ``None``.
        cu_seqlens: Optional contiguous int32 packed boundaries ``[N + 1]``.
        has_initial_state: Optional contiguous bool mask with one entry per
            sequence. False entries read zero history before overwriting the slot.

    Returns:
        The activated contiguous output with the same shape and dtype as ``x``. For packed
        input, only rows before ``cu_seqlens[-1]`` are defined. ``state_cache`` is advanced in place.
        Empty fresh sequences clear their selected history; empty resumed sequences
        preserve it.

    Batch size, token capacity, and sequence count bind at launch and reuse a compiled
    kernel. Packed/dense mode, optional-mask presence, channels, width, dtype, activation,
    schedule, and address width remain specialized.

    This operation is inference-only. Use :func:`causal_conv1d` for autograd.
    """
    resolve_activation(activation)
    if not x.is_cuda or (torch.is_grad_enabled() and any(tensor.requires_grad for tensor in (x, weight, state_cache))):
        _validate_paged_inputs(x, weight, state_cache, state_indices, has_initial_state, cu_seqlens)
        raise RuntimeError(
            "paged_causal_conv1d is inference-only and has no backward; use "
            "causal_conv1d for training or call under torch.no_grad()"
        )
    return short_conv_ops.short_conv_paged_forward_op(
        x,
        weight,
        state_cache,
        state_indices,
        has_initial_state,
        cu_seqlens,
        activation=activation,
    )


def causal_conv1d_decode(
    x: torch.Tensor,
    weight: torch.Tensor,
    state: torch.Tensor,
    *,
    activation: str | None = None,
    state_indices: torch.Tensor | None = None,
    has_initial_state: torch.Tensor | None = None,
    spec_decode: SpecDecodeHistory | None = None,
    kernel_options: ShortConvDecodeKernelOptions | None = None,
) -> torch.Tensor:
    """Advance the convolution by one token per sequence over a paged history.

    The decode counterpart to :func:`causal_conv1d`, fused: one program reads a slot's
    history, convolves the new token in, and writes the shifted history back, so no
    gather or scatter surrounds the call.

    Args:
        x: ``[num_sequences, C]`` input, one token per sequence, matching ``weight`` and
            ``state`` in dtype. Channels must be contiguous; the row stride is arbitrary,
            as in a column slice of a fused projection, and rows are read in place.
        weight: Contiguous depthwise weights ``[C, W]``. ``W >= 2``; a width-1
            convolution carries no history and needs no update.
        state: Causal history ``[num_slots, W - 1, C]`` holding each slot's trailing
            ``W - 1`` inputs, oldest first -- the layout :func:`causal_conv1d` takes as
            ``initial_state`` and returns as its final state. Advanced **in place**: the
            rows shift left and ``x`` becomes the newest. Each slot must be contiguous,
            but padding between slots is supported. The storage must be 16-byte aligned,
            since the launcher cannot realign it without losing the update.
        activation: Any name registered with :func:`register_activation`, or ``None``.
        state_indices: Optional contiguous int32 slot indices, one per sequence, selecting
            rows of a paged ``state`` pool. Without them, sequence ``i`` uses slot ``i``.
            Positive slots must be distinct. Non-positive entries produce zero output and
            leave the pool untouched.
        has_initial_state: Optional contiguous CUDA bool mask, one entry per sequence.
            ``True`` reads the selected history; ``False`` starts from zeros without
            reading that slot, even if it contains NaNs. ``None`` resumes every live
            slot. Non-positive explicit indices remain inactive regardless of this mask;
            without ``state_indices``, slot zero is a valid sequence slot.
        spec_decode: Optional :class:`SpecDecodeHistory` selecting speculative decode:
            ``x`` is ``[T, C]`` holding ``N`` ragged rows (a token and its drafts) packed by
            ``cu_seqlens``, and ``state`` is ``[num_slots, L, C]`` with ``L >= W - 1``.
            ``state_indices`` is required and names one slot per row (``[N]``, may be
            strided, such as column zero of a vLLM-style slot table). A row reads its history
            from rows ``num_accepted_tokens[i] - 1`` onward and rewrites the slot from row
            zero as the last ``W - 2`` history rows followed by its inputs, so the next step
            can resume after any accepted prefix. Rows should hold at most ``L - W + 2``
            tokens; inputs past the slot are not saved. Non-positive slots, and accepted
            counts outside ``[1, L - W + 2]``, produce zero output and leave the pool
            untouched; empty rows are untouched. Output rows outside
            ``[cu_seqlens[0], cu_seqlens[-1])``, such as CUDA Graph padding, are zero.
            ``has_initial_state`` is not supported.
        kernel_options: Optional :class:`ShortConvDecodeKernelOptions` selecting the schedule.

    Returns:
        The activated contiguous output ``[num_sequences, C]`` (``[T, C]`` in speculative
        decode), same dtype as ``x``.

    Inference-only: the single-token step has no backward, so gradient-tracking inputs
    are rejected when autograd is enabled.
    """
    options = validate_kernel_options(kernel_options, DECODE_KERNEL_OPTION_SPEC, op_name="causal_conv1d_decode")
    resolve_activation(activation)
    if spec_decode is not None:
        if has_initial_state is not None:
            raise ValueError("speculative decode does not support has_initial_state")
        if state_indices is None:
            raise ValueError("speculative decode needs int32 state_indices, one slot per row")
        forward_config = options["forward_config"]
        if torch.is_grad_enabled() and any(t.requires_grad for t in (x, weight, state)):
            raise RuntimeError(
                "causal_conv1d_decode is inference-only and has no backward; use "
                "causal_conv1d for training or call under torch.no_grad()"
            )
        return short_conv_ops.short_conv_spec_decode_op(
            x,
            weight,
            state,
            state_indices,
            *spec_decode,
            None if forward_config is None else forward_config.as_tuple(),
            activation,
        )
    if not x.is_cuda or (torch.is_grad_enabled() and any(tensor.requires_grad for tensor in (x, weight, state))):
        _validate_decode_inputs(x, weight, state, state_indices, has_initial_state)
        raise RuntimeError(
            "causal_conv1d_decode is inference-only and has no backward; use "
            "causal_conv1d for training or call under torch.no_grad()"
        )
    forward_config = options["forward_config"]
    return short_conv_ops.short_conv_decode_op(
        x,
        weight,
        state,
        state_indices,
        None if forward_config is None else forward_config.as_tuple(),
        activation=activation,
        has_initial_state=has_initial_state,
    )


__all__ = [
    "ShortConvConfig",
    "ShortConvDecodeKernelOptions",
    "ShortConvKernelOptions",
    "ShortConvTunedConfig",
    "causal_conv1d",
    "causal_conv1d_decode",
    "paged_causal_conv1d",
    "tune_causal_conv1d",
]
