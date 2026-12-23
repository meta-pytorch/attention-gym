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

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any, NamedTuple

import torch

from attn_gym._backends.arch import get_device_properties
from attn_gym._backends.autograd import apply_function
from attn_gym._backends.cute.utils import (
    TMA_ALIGNMENT_BYTES,
    align_tensor_base,
    cute_dtype,
    requires_int64_abi,
    tensor_supports_contiguous_dim,
)
from attn_gym._backends.tune import tune
from attn_gym.linear._delta_rule.validation import tracks_grad
from attn_gym.linear.short_conv import ops as short_conv_ops
from attn_gym.linear.short_conv._common import ShortConvKernel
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
    EMPTY_SEQUENCES_PER_ITEM,
    PAGED_PREFILL_LARGE_CONFIG,
    CausalConv1dPagedForward,
    CausalConv1dSiluDecode,
    CausalConv1dSiluForward,
    CausalConv1dSpecDecode,
    _compile_decode,
    _compile_forward,
    _compile_paged_forward,
    _compile_spec_decode,
)
from attn_gym.linear.short_conv.types import (
    ShortConvConfig,
    ShortConvDecodeKernelOptions,
    ShortConvKernelOptions,
)
from attn_gym.linear.short_conv.validation import (
    validate_compact_slots,
    validate_config,
    validate_contiguous,
    validate_cute_forward,
    validate_decode_inputs,
    validate_inputs,
    validate_paged_inputs,
    validate_spec_decode_inputs,
)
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
        """Return these specializations as ``kernel_options`` for :func:`causal_conv1d`.

        They select ``backend="warpdrive"``, which the schedule keys require.
        """
        return {
            "backend": "warpdrive",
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


def _sequence_grid(sequences: int) -> str:
    """Pick the static grid of NOTE [Sequence launch grids] for one launch."""
    # Only the sequence count can pass a grid limit: grid.x fits any channel-block count, and
    # the rows are bounded by the unrolled width.
    return OneShot.grid_for((1, 1, sequences))


def _time_grid(
    rows: int,
    packed: bool,
    tokens: int,
    channels: int,
    config: ShortConvConfig,
    extra_time_blocks: int = 0,
) -> str:
    """Pick the static grid of NOTE [Long-sequence launch grids] for one time-tiled launch over
    ``rows`` dense batch rows (one packed row) and ``extra_time_blocks`` items besides the time
    tiles, or raise when no grid can launch the space."""
    space = (
        cdiv(tokens, config.times_per_block) + extra_time_blocks,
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


def _validate_cuda_input(x: torch.Tensor, *, allow_meta: bool) -> None:
    """A raw Meta dispatch has no physical device; CUDA and fake-CUDA use the same metadata."""
    if not (x.is_cuda or (allow_meta and x.is_meta)):
        raise ValueError("x must be a CUDA tensor")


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


def _state_alignment(state: torch.Tensor, config: ShortConvConfig) -> int:
    """Select the widest channel-group vector, in bytes, that every slot of ``state`` keeps
    aligned: the storage is 16-byte aligned, so only the slot stride can break a vector."""
    vector = min(TMA_ALIGNMENT_BYTES, config.channels_per_thread * state.element_size())
    return vector if state.stride(0) * state.element_size() % vector == 0 else state.element_size()


# NOTE [Programmatic decode launches]
# A one-token decode moves a few KiB to a few MiB, so on SM90+ its launch latency is a large part
# of its cost. A programmatic dependent launch hides it behind the preceding kernel's tail when
# that kernel releases its dependents early (cuBLAS GEMMs such as the input projection do, and so
# does another programmatic launch exiting); the decode waits for the predecessor before any
# memory access, so the result is unchanged. Launching early also places CTAs on the SMs that are
# free at that moment, beside the still-running predecessor; a large grid then crowds those SMs.
# On GB300 behind a cuBLAS input projection, grids up to about 2.5 CTAs per SM gained 0.1-0.8 us
# per call while 3.4 and more lost up to 1 us, so only grids of at most two CTAs per SM launch
# programmatically. The bound depends only on host-known shapes. The decode in turn releases its
# own dependents once its loads are issued, so the next kernel (the next layer's projection)
# launches into the decode's tail; releasing before the loads measured slower in a decode chain.
_PROGRAMMATIC_DECODE_CTAS_PER_SM = 2


def _programmatic_decode(x: torch.Tensor, config: ShortConvConfig) -> bool:
    """Whether a decode launch is programmatic; see NOTE [Programmatic decode launches]."""
    properties = get_device_properties(x.device)
    ctas = x.shape[0] * cdiv(x.shape[1], config.threads * config.channels_per_thread)
    return properties.major >= 9 and ctas <= _PROGRAMMATIC_DECODE_CTAS_PER_SM * properties.multi_processor_count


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

    def forward(self, config: ShortConvConfig, output: torch.Tensor, *, batch_invariant: bool = False) -> _KernelCall:
        tokens = self.x.shape[1]
        kernel = CausalConv1dSiluForward.get_or_build(
            *self._static(config, _input_alignment(self.x, config)),
            _needs_int64(self.x, self.weight, output, self.state),
            _full_time_tiles(tokens, config, packed=self.offsets is not None),
            self.grid(config),
            batch_invariant and self.offsets is not None and self.state is None and self.weight.shape[1] > 1,
        )
        return _KernelCall(kernel, (self.x, self.weight, output, self.offsets, self.state, tokens))

    def input_gradient(
        self,
        config: ShortConvConfig,
        dy: torch.Tensor,
        dx: torch.Tensor,
        *,
        persistent: bool = False,
        batch_invariant: bool = False,
    ) -> _KernelCall:
        x = self.x
        packed = self.offsets is not None
        # TMA eligibility depends on the batch's alignment and changes the FP32 reduction.
        eligible = not batch_invariant and _supports_tma(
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
        zero_history = batch_invariant and packed and self.state is None and self.weight.shape[1] > 1
        kernel = (
            CausalConv1dSiluInputGradientTma.get_or_build(*static, workers)
            if use_tma
            else CausalConv1dSiluInputGradient.get_or_build(*static, zero_history)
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
    batch_invariant: bool = False,
) -> torch.Tensor:
    problem = _TrainingProblem(x, weight, cu_seqlens, initial_state, resolve_activation(activation))
    output = x.new_empty(x.shape)
    call = problem.forward(config, output.flatten(0, 1), batch_invariant=batch_invariant)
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
    batch_invariant: bool = False,
    activation: str | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Launch on ``x`` in place; autograd routes its contiguous gradient back through any view."""
    problem = _TrainingProblem(x, weight, cu_seqlens, initial_state, resolve_activation(activation))
    dy = align_tensor_base(grad_output.contiguous()).flatten(0, 1)
    grad_x = x.new_empty(x.shape)
    dx = problem.input_gradient(
        input_config,
        dy,
        grad_x.flatten(0, 1),
        persistent=persistent_tma_input_gradient,
        batch_invariant=batch_invariant,
    )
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


# A 16-bit paged prefill of at most this many capacity elements (``x.numel()``) has too few
# tiles to fill a GB300 with the large schedule; narrow tiles keep its latency down.
_SMALL_PAGED_PREFILL_ELEMENTS = 1 << 21


def _default_paged_config(x: torch.Tensor, *, packed: bool) -> ShortConvConfig:
    """Select the measured GB300 paged-prefill schedule from the host-known capacity."""
    if x.dtype is torch.float32:
        default = ShortConvTunedConfig.default(x.dtype, packed=packed).forward
    elif x.numel() <= _SMALL_PAGED_PREFILL_ELEMENTS:
        default = ShortConvConfig(128, 2, 4)
    else:
        default = PAGED_PREFILL_LARGE_CONFIG
    return _compatible_config(default, x.shape[2])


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
    validate_inputs(x, weight, cu_seqlens, initial_state)
    validate_contiguous(weight=weight, initial_state=initial_state)
    _validate_cuda_input(x, allow_meta=False)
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
            validate_config(config, channels, name)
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
        _state_alignment(state, config),
        has_initial_state is not None,
        _programmatic_decode(x, config),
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
    """Run paged prefill and advance selected history slots in place in one launch."""
    resolved_activation = resolve_activation(activation)
    weight = align_tensor_base(weight)
    if state.data_ptr() % 16 != 0:
        raise ValueError("state storage must be 16-byte aligned for the in-place advance")
    batches, tokens, channels = x.shape
    width = weight.shape[1]
    packed = cu_seqlens is not None
    dtype = SHORT_CONV_DTYPES[x.dtype]
    output = x.new_empty(x.shape)
    kernel = CausalConv1dPagedForward.get_or_build(
        channels,
        width,
        config,
        dtype,
        _input_alignment(x, config),
        resolved_activation,
        packed,
        has_initial_state is not None,
        _needs_int64(x, output),
        # Packed launches begin with the empty-sequence items of NOTE [Fused paged history advance].
        _time_grid(
            state_indices.shape[0],
            packed,
            tokens,
            channels,
            config,
            cdiv(state_indices.shape[0], EMPTY_SEQUENCES_PER_ITEM) if packed else 0,
        ),
    )
    _compile_paged_forward(kernel)(
        x,
        weight,
        output.view(batches * tokens, channels),
        cu_seqlens,
        state,
        state_indices,
        has_initial_state,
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
    batch_invariant: bool = False,
) -> torch.Tensor:
    """Check a raw operator call, then launch the forward."""
    config = validate_cute_forward(x, weight, cu_seqlens, initial_state, schedule)
    return _launch_forward(
        x,
        weight,
        config,
        cu_seqlens,
        initial_state,
        activation=activation,
        batch_invariant=batch_invariant,
    )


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
    """Launch paged prefill with the measured default schedule."""
    validate_paged_inputs(x, weight, state, state_indices, has_initial_state, cu_seqlens, reject_aliasing=True)
    validate_compact_slots(state)
    validate_contiguous(weight=weight)
    return _launch_paged_forward(
        x,
        weight,
        state,
        state_indices,
        has_initial_state,
        cu_seqlens,
        _default_paged_config(x, packed=cu_seqlens is not None),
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
    validate_decode_inputs(x, weight, state, state_indices, has_initial_state, reject_aliasing=True)
    validate_compact_slots(state)
    validate_contiguous(weight=weight)
    if schedule is None:
        config = _default_decode_config(x, weight.shape[1], activation)
    else:
        config = ShortConvConfig(*schedule)
        validate_config(config, x.shape[1], "forward_config")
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
    """Select 256 threads with one channel each for small grids, then 128 threads with 4-byte and,
    above ``sequences * channels = 262144``, 16-byte channel groups.

    Measured on GB300 (BF16, W = 4, C = 4096/8192, k = 1/3/7, N = 1-256, L2-cold state): within
    2.5% of the best configuration on average (worst 9%).
    """
    work = sequences * channels
    if work <= 65536:
        return _compatible_config(ShortConvConfig(256, 1, 1), channels)
    group_bytes = 4 if work <= 262144 else 16
    return _compatible_config(ShortConvConfig(128, max(1, group_bytes // element_size), 1), channels)


def _cute_short_conv_spec_decode_cuda(
    x: torch.Tensor,
    weight: torch.Tensor,
    state: torch.Tensor,
    state_indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
    checkpoint_slots: torch.Tensor,
    schedule: list[int] | None = None,
    *,
    activation: str | None = None,
) -> torch.Tensor:
    """Allocate a contiguous output and launch the compiled speculative decode."""
    validate_spec_decode_inputs(x, weight, state, state_indices, cu_seqlens, checkpoint_slots, reject_aliasing=True)
    validate_compact_slots(state)
    validate_contiguous(weight=weight, has_triton_kernel=False)
    channels, width = weight.shape
    sequences = cu_seqlens.shape[0] - 1
    if schedule is None:
        config = _spec_decode_config(channels, sequences, x.element_size())
    else:
        config = ShortConvConfig(*schedule)
        validate_config(config, channels, "forward_config")
    if state.data_ptr() % 16:
        raise ValueError("state storage must be 16-byte aligned for the in-place advance")
    output = x.new_empty(x.shape)
    op = CausalConv1dSpecDecode.get_or_build(
        channels,
        width,
        ShortConvConfig(config.threads, config.channels_per_thread, 1),
        SHORT_CONV_DTYPES[x.dtype],
        _input_alignment(x, config),
        _state_alignment(state, config),
        resolve_activation(activation),
        _sequence_grid(sequences),
        # Powers of two up to 8 tokens bound the variants; longer rows take several chunks.
        min(8, 1 << (checkpoint_slots.shape[1] - 1).bit_length()),
        requires_int64_abi(x, output, state, state_indices, checkpoint_slots),
    )
    _compile_spec_decode(op)(x, align_tensor_base(weight), output, state, state_indices, cu_seqlens, checkpoint_slots)
    return output


torch.library.impl("attn_gym::_cute_short_conv_spec_decode", "CUDA", _cute_short_conv_spec_decode_cuda)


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
    batch_invariant: bool = False,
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
        batch_invariant=batch_invariant,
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
    batch_invariant: bool = False,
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
        batch_invariant=batch_invariant,
        activation=activation,
    )
    return grad_x, grad_weight, grad_initial_state


torch.library.impl("attn_gym::_cute_short_conv_bwd", "CUDA", _cute_short_conv_bwd_cuda)
torch.library.impl(
    "attn_gym::_cute_short_conv_bwd_with_state_grad",
    "CUDA",
    _cute_short_conv_bwd_with_state_grad_cuda,
)


@torch.library.register_fake("attn_gym::_cute_short_conv_decode")
def _decode_fake(x, weight, state, state_indices, schedule=None, *, activation=None, has_initial_state=None):
    validate_decode_inputs(x, weight, state, state_indices, has_initial_state)
    validate_compact_slots(state)
    validate_contiguous(weight=weight)
    _validate_cuda_input(x, allow_meta=True)
    resolve_activation(activation)
    if schedule is not None:
        validate_config(ShortConvConfig(*schedule), x.shape[1], "forward_config")
    return x.new_empty(x.shape)


@torch.library.register_fake("attn_gym::_cute_short_conv_spec_decode")
def _spec_decode_fake(x, weight, state, state_indices, cu_seqlens, checkpoint_slots, schedule=None, *, activation=None):
    validate_spec_decode_inputs(x, weight, state, state_indices, cu_seqlens, checkpoint_slots)
    validate_compact_slots(state)
    validate_contiguous(weight=weight, has_triton_kernel=False)
    _validate_cuda_input(x, allow_meta=True)
    resolve_activation(activation)
    if schedule is not None:
        validate_config(ShortConvConfig(*schedule), x.shape[1], "forward_config")
    return x.new_empty(x.shape)


@torch.library.register_fake("attn_gym::_cute_short_conv_paged_fwd")
def _paged_forward_fake(x, weight, state, state_indices, has_initial_state, cu_seqlens, *, activation=None):
    validate_paged_inputs(x, weight, state, state_indices, has_initial_state, cu_seqlens)
    validate_compact_slots(state)
    validate_contiguous(weight=weight)
    _validate_cuda_input(x, allow_meta=True)
    resolve_activation(activation)
    return x.new_empty(x.shape)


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
        batch_invariant: bool,
    ) -> torch.Tensor:
        ctx.save_for_backward(x, weight, cu_seqlens, initial_state)
        ctx.backward_kwargs = {"activation": activation, "batch_invariant": batch_invariant}
        ctx.backward_config = (input_grad.as_tuple(), weight_grad.as_tuple(), persistent)
        return short_conv_ops.short_conv_forward_op(
            x,
            weight,
            cu_seqlens,
            initial_state,
            forward.as_tuple(),
            activation=activation,
            batch_invariant=batch_invariant,
        )

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        x, weight, cu_seqlens, initial_state = ctx.saved_tensors
        args = x, weight, grad_output, cu_seqlens, initial_state, *ctx.backward_config
        if ctx.needs_input_grad[3]:
            grad_x, grad_weight, grad_state = short_conv_ops.short_conv_backward_with_state_grad_op(
                *args, **ctx.backward_kwargs
            )
        else:
            grad_x, grad_weight = short_conv_ops.short_conv_backward_op(*args, **ctx.backward_kwargs)
            grad_state = None
        return grad_x, grad_weight, None, grad_state, None, None, None, None, None, None


def causal_conv1d_cuda(
    x: torch.Tensor,
    weight: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    initial_state: torch.Tensor | None,
    activation: str | None,
    options: Mapping[str, Any],
) -> torch.Tensor:
    """Run :func:`attn_gym.linear.short_conv.causal_conv1d` through its training operators.

    ``initial_state`` is None for width one, and ``options`` are validated kernel options. The
    forward operator checks the tensors.
    """
    persistent_tma_input_gradient = options["persistent_tma_input_gradient"]
    # Traced graphs reject an unknown activation here; the opaque forward resolves it again.
    resolve_activation(activation)
    channels = x.shape[2]
    # The forward operator rejects unsupported dtypes.
    default_forward, default_input_grad, default_weight_grad = _DEFAULT_SCHEDULES[
        x.dtype == torch.float32, cu_seqlens is not None
    ]
    forward = options["forward_config"] or _compatible_config(default_forward, channels)
    input_grad = options["input_grad_config"] or _compatible_config(default_input_grad, channels)
    weight_grad = options["weight_grad_config"] or _compatible_config(default_weight_grad, channels)
    if options["batch_invariant"]:
        # The kernels form int32 time indices before masking the last tile. dX also
        # reads up to W-1 future gradients. Dense training can pack B*T close to 2**31.
        tiles = [(forward, 0)]
        if tracks_grad((x, weight, initial_state)):
            tiles.extend(((input_grad, weight.shape[1] - 1), (weight_grad, 0)))
        for config, halo in tiles:
            tile = config.times_per_block
            if x.shape[1] > min(INT32_MAX, (INT32_MAX + 1 - halo) // tile * tile):
                raise ValueError(
                    "batch_invariant short convolution requires the token count, last tile and halo to fit int32"
                )
    if persistent_tma_input_gradient:
        # The opaque backward checks the physical target and pointer alignment at execution.
        major = 9 if torch.compiler.is_compiling() else get_device_properties(x.device).major
        if not _supports_tma(input_grad, _input_tma_schedule(x.dtype, True), channels, weight.shape[1], major):
            raise ValueError("persistent TMA input gradients require the staged input-gradient specialization")
    return apply_function(
        _ShortConv,
        x,
        weight,
        cu_seqlens,
        initial_state,
        activation,
        forward,
        input_grad,
        weight_grad,
        persistent_tma_input_gradient,
        options["batch_invariant"],
    )


__all__ = [
    "ShortConvConfig",
    "ShortConvDecodeKernelOptions",
    "ShortConvKernelOptions",
    "ShortConvTunedConfig",
    "tune_causal_conv1d",
]
