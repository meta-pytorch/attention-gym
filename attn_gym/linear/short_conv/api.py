# Copyright (c) 2025 Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Public short-convolution operations."""

from __future__ import annotations

from typing import Literal

import torch

from attn_gym.linear._delta_rule.span import pack_dense_batch
from attn_gym.linear._delta_rule.validation import require_inference_only, tracks_grad
from attn_gym.linear.short_conv import ops as short_conv_ops
from attn_gym.linear.short_conv import reference
from attn_gym.linear.short_conv.reference import final_conv_state
from attn_gym.linear.short_conv.types import (
    DECODE_KERNEL_OPTION_SPEC,
    KERNEL_OPTION_SPEC,
    PAGED_KERNEL_OPTION_SPEC,
    ShortConvDecodeKernelOptions,
    ShortConvKernelOptions,
    ShortConvPagedKernelOptions,
)
from attn_gym.linear.short_conv.validation import (
    resolve_kernel_options,
    validate_channel_contiguous_input,
    validate_config,
    validate_decode_inputs,
    validate_initial_state,
    validate_inputs,
    validate_paged_inputs,
    validate_schedules,
    validate_spec_decode_inputs,
)
from attn_gym.linear.types import Impl, SpecDecodeCheckpoints, resolve_impl


def _validate_invariant_activation(batch_invariant: bool, activation: str | None) -> None:
    # Registered functions can inspect their register fragment, whose width depends on the batch.
    if batch_invariant and activation not in (None, "silu"):
        raise ValueError("batch_invariant requires a built-in activation (None or 'silu')")


def _select_backend(
    impl: Impl, backend: str, x: torch.Tensor, op_name: str, *, batch_invariant: bool
) -> Literal["reference", "triton", "cutedsl"]:
    """Select the implementation running ``op_name``.

    ``"auto"`` runs CuTeDSL on NVIDIA and Triton on ROCm; explicit requests are never rerouted.
    """
    if impl is Impl.REFERENCE:
        return "reference"
    if not x.is_cuda:
        raise ValueError(f"{op_name}(impl='fused') requires a CUDA tensor; use impl='reference' on {x.device.type}")
    rocm = torch.version.hip is not None
    if backend == "fused" or (backend == "auto" and rocm):
        if batch_invariant:
            # An explicit backend="fused" was already rejected with the options.
            raise ValueError(f"{op_name} on ROCm does not support batch_invariant=True: its Triton backend has none")
        return "triton"
    if rocm:
        raise ValueError(f"{op_name}(backend='warpdrive') requires an NVIDIA GPU; use backend='fused' on ROCm")
    return "cutedsl"


def _import_cutedsl(op_name: str):
    # An import statement, unlike importlib.import_module, traces under torch.compile(fullgraph=True).
    try:
        from attn_gym.linear.short_conv import cute
    except ImportError as error:
        raise ImportError(
            f"{op_name}(impl='fused') on NVIDIA requires the optional CuTeDSL backend: pip install attn-gym[linear]"
        ) from error
    return cute


def _inference_only_message(op_name: str) -> str:
    return (
        f"{op_name} is inference-only and has no backward; use causal_conv1d for training or call under torch.no_grad()"
    )


def causal_conv1d(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    activation: str | None = None,
    cu_seqlens: torch.Tensor | None = None,
    initial_state: torch.Tensor | None = None,
    return_final_state: bool = False,
    impl: Impl | str = Impl.FUSED,
    kernel_options: ShortConvKernelOptions | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Apply causal depthwise convolution with an optional fused activation.

    Width is inferred from ``weight.shape[1]``. The CuTeDSL and Triton kernels specialize it at
    compile time. The CuTeDSL schedule fields control register shapes, vector partitioning,
    unrolled loops, and block mapping, so changing one compiles and caches a distinct kernel.

    Every output row sums its ``W`` taps in FP32 from the newest input back and activates the FP32
    sum. In the Triton and eager PyTorch implementations, a sequence split across calls (one call's
    final state as the next call's ``initial_state``) gives the bits of one call, and an all-zero
    ``initial_state`` gives the bits of none.

    Args:
        x: FP16, BF16, or FP32 input with shape ``[B, T, C]`` and contiguous channels. Batch
            and token strides are arbitrary, so slices, permutations, and expanded views are
            read in place except when invariant training needs to pack dense rows.
            Each batch row is convolved as an independent sequence.
        weight: Depthwise weights with shape ``[C, W]`` matching ``x`` dtype and device, in any
            layout; the CuTeDSL kernels need them contiguous.
        activation: Optional activation fused into the convolution epilogue and
            recomputed by the backward kernels. ``None`` applies no activation;
            ``"silu"`` is built in and :func:`register_activation` adds custom
            names for the CuTeDSL kernels only; the Triton kernels raise for them. The
            name is an ordinary string argument, so compiled graphs specialize on it like
            any other static scalar.
        cu_seqlens: Optional contiguous int32 offsets on ``x.device`` delimiting independent
            sequences in a packed ``[1, T, C]`` input. Offsets must be nondecreasing,
            begin at zero, and end at an active endpoint ``L <= T``; repeated offsets
            represent empty padding slots for static-shape CUDA Graph replay. Only
            output positions before ``L`` are defined.
        initial_state: Optional causal history with shape ``[N, W - 1, C]``, where
            ``N`` is the dense batch size or the number of packed sequences, in any layout; the
            CuTeDSL kernels need it contiguous. Absence is equivalent to an all-zero history.
        return_final_state: Return the final ``W - 1`` input positions with the output.
        impl: ``"fused"`` (default) runs the kernels that ``kernel_options["backend"]`` selects:
            by default CuTeDSL on NVIDIA GPUs, which needs ``attn-gym[linear]``, and Triton on
            ROCm; other devices need ``"reference"``. ``"reference"`` runs the PyTorch
            implementation, which accumulates in FP32 and supports the activations ``None`` and
            ``"silu"``, on any device. There is no automatic fallback between implementations
            or backends.
        kernel_options: Optional :class:`ShortConvKernelOptions` selecting the backend, Triton
            tuning, and, with ``backend="warpdrive"``, the CuTeDSL forward and gradient
            schedules. The PyTorch implementation validates and ignores them.
            ``{"batch_invariant": True}`` needs CuTeDSL (the Triton backend raises) and
            ``None`` or ``"silu"``.
            With fixed inputs, weights, history, activation, hardware and software, a
            sequence's output and final history keep their bits across batch sizes,
            neighbors, and dense or packed layouts. All use the same newest-first FP32
            FMAs, including zero history at packed boundaries. With fixed upstream gradients,
            the input and initial-history gradients also keep their bits. The shared weight
            gradient reduces across sequences and is excluded. Invariant training packs dense
            rows (tile indices including the gradient halo must fit int32) and uses the direct input-gradient kernel,
            so ``persistent_tma_input_gradient`` is unavailable.

    Returns:
        A contiguous tensor with the same shape, dtype, and device as ``x``. The fused
        implementations also compute the input gradient contiguous; it flows back through any view that produced
        ``x``. For packed input, only output and input-gradient positions in ``[0, L)`` are
        defined; parameter, state, and final-state values exclude the inactive suffix. When
        ``return_final_state`` is true, also returns ``[N, W - 1, C]`` history.
    """
    selected_impl = resolve_impl(impl)
    options = resolve_kernel_options(kernel_options, KERNEL_OPTION_SPEC, op_name="causal_conv1d")
    backend = _select_backend(
        selected_impl, options["backend"], x, "causal_conv1d", batch_invariant=options["batch_invariant"]
    )
    if backend == "reference" or x.ndim != 3 or weight.ndim != 2:
        # Otherwise the registered forward operators check the tensors; the shapes read before
        # they run need their ranks, so this raises for malformed ones.
        validate_inputs(x, weight, cu_seqlens, initial_state)
    # Schedules are checked before the operator schema converts their fields to ints.
    validate_schedules(options, x.shape[2], packed=cu_seqlens is not None)
    width = weight.shape[1]
    history = None if width == 1 else initial_state
    match backend:
        case "reference":
            output = reference.causal_conv1d(
                x, weight, activation=activation, cu_seqlens=cu_seqlens, initial_state=history
            )
        case "triton":
            output = short_conv_ops.TritonShortConv.apply(
                x, weight, cu_seqlens, history, activation, options["autotune"]
            )
        case "cutedsl":
            cute = _import_cutedsl("causal_conv1d")
            _validate_invariant_activation(options["batch_invariant"], activation)
            dense_shape = None
            if options["batch_invariant"] and tracks_grad((x, weight, history)):
                if options["persistent_tma_input_gradient"]:
                    raise ValueError("batch_invariant training does not support persistent_tma_input_gradient")
                if cu_seqlens is None:
                    # Packing hides the channel stride the forward operator checks.
                    validate_channel_contiguous_input(x)
                    # Dense and packed dX contract different products. Pack the history gather too:
                    # its backward accumulates into zero, unlike a dense slice that copies -0.
                    dense_shape = x.shape
                    cu_seqlens, x = pack_dense_batch(x)
            output = cute.causal_conv1d_cuda(x, weight, cu_seqlens, history, activation, options)
            if dense_shape is not None:
                output = output.view(dense_shape)
    if initial_state is not None and width == 1:
        if backend != "reference":
            # The operator ran without the empty history; it checked everything else.
            validate_initial_state(x, weight, cu_seqlens, initial_state)
        output = reference.with_empty_state_grad(output, initial_state)
    if not return_final_state:
        return output
    return output, final_conv_state(x, initial_state, width - 1, cu_seqlens)


def paged_causal_conv1d(
    x: torch.Tensor,
    weight: torch.Tensor,
    state_cache: torch.Tensor,
    state_indices: torch.Tensor,
    *,
    activation: str | None = None,
    cu_seqlens: torch.Tensor | None = None,
    has_initial_state: torch.Tensor | None = None,
    impl: Impl | str = Impl.FUSED,
    kernel_options: ShortConvPagedKernelOptions | None = None,
) -> torch.Tensor:
    """Apply multi-token convolution while advancing a paged history in place.

    Args:
        x: ``[B, T, C]`` input with contiguous channels. Batch and token strides are
            arbitrary, as in a column slice of a fused projection, and are read in place.
            With ``cu_seqlens``, ``B`` must be one and the physical token axis contains
            packed logical sequences.
        weight: Depthwise weights ``[C, W]`` with ``W >= 2``, in any layout; the CuTeDSL kernels need
            them contiguous.
        state_cache: Mutable history pool ``[num_slots, W - 1, C]`` in any layout whose elements
            do not overlap. The CuTeDSL kernels need contiguous slots (padding between slots
            is supported) and a 16-byte aligned storage base.
        state_indices: Contiguous int32 slot indices, one per logical sequence.
            Positive indices must be unique and less than ``state_cache.shape[0]``.
            Non-positive entries produce zero output and leave the pool untouched.
        activation: ``None``, ``"silu"``, or a name registered for the CuTeDSL kernels, which
            the Triton kernels reject.
        cu_seqlens: Optional contiguous int32 packed boundaries ``[N + 1]``.
        has_initial_state: Optional contiguous bool mask with one entry per
            sequence. False entries read zero history before overwriting the slot.
        impl: ``"fused"`` (default) runs the backend ``kernel_options["backend"]`` selects, as for
            :func:`causal_conv1d`. ``"reference"`` runs the PyTorch implementation on any device.
        kernel_options: Optional :class:`ShortConvPagedKernelOptions` selecting the backend; the pool
            advances in place, so nothing is tuned. ``{"batch_invariant": True}`` extends
            :func:`causal_conv1d`'s CuTeDSL output and history guarantee to the updated slots; the
            Triton backend rejects it. The PyTorch implementation validates and ignores them.

    Returns:
        The activated contiguous output with the same shape and dtype as ``x``. For packed
        input, only rows before ``cu_seqlens[-1]`` are defined. ``state_cache`` is advanced in place.
        Empty fresh sequences clear their selected history; empty resumed sequences
        preserve it.

    In the CuTeDSL kernels, batch size, token capacity, and sequence count bind at launch and
    reuse a compiled kernel; the capacity only picks one of two 16-bit schedules, small or large.
    Packed/dense mode, optional-mask presence, channels, width, dtype, activation, schedule, and
    address width remain specialized. The Triton kernels do the same, also specializing whether a
    dense batch stride is a multiple of 16 elements, and keep :func:`causal_conv1d`'s tap order.

    This operation is inference-only. Use :func:`causal_conv1d` for autograd.
    """
    selected_impl = resolve_impl(impl)
    options = resolve_kernel_options(kernel_options, PAGED_KERNEL_OPTION_SPEC, op_name="paged_causal_conv1d")
    require_inference_only((x, weight, state_cache), _inference_only_message("paged_causal_conv1d"))
    # The registered operators check the tensor contract.
    match _select_backend(
        selected_impl, options["backend"], x, "paged_causal_conv1d", batch_invariant=options["batch_invariant"]
    ):
        case "triton":
            return short_conv_ops.triton_short_conv_paged_forward_op(
                x, weight, state_cache, state_indices, has_initial_state, cu_seqlens, activation=activation
            )
        case "cutedsl":
            _import_cutedsl("paged_causal_conv1d")
            _validate_invariant_activation(options["batch_invariant"], activation)
            return short_conv_ops.short_conv_paged_forward_op(
                x, weight, state_cache, state_indices, has_initial_state, cu_seqlens, activation=activation
            )
    validate_paged_inputs(x, weight, state_cache, state_indices, has_initial_state, cu_seqlens)
    return reference.paged_causal_conv1d(
        x,
        weight,
        state_cache,
        state_indices,
        activation=activation,
        cu_seqlens=cu_seqlens,
        has_initial_state=has_initial_state,
    )


def causal_conv1d_decode(
    x: torch.Tensor,
    weight: torch.Tensor,
    state: torch.Tensor,
    *,
    activation: str | None = None,
    state_indices: torch.Tensor | None = None,
    has_initial_state: torch.Tensor | None = None,
    spec_decode: SpecDecodeCheckpoints | None = None,
    impl: Impl | str = Impl.FUSED,
    kernel_options: ShortConvDecodeKernelOptions | None = None,
) -> torch.Tensor:
    """Advance the convolution by one token per sequence over a paged history.

    The decode counterpart to :func:`causal_conv1d`. The CuTeDSL kernel is fused: one program
    reads a slot's history, convolves the new token in, and writes the shifted history back, so
    no gather or scatter surrounds the call.

    Args:
        x: ``[num_sequences, C]`` input, one token per sequence, matching ``weight`` and
            ``state`` in dtype. Channels must be contiguous; the row stride is arbitrary,
            as in a column slice of a fused projection, and rows are read in place.
        weight: Depthwise weights ``[C, W]`` in any layout; the CuTeDSL kernel needs them
            contiguous. ``W >= 2``; a width-1 convolution carries no history and needs no update.
        state: Causal history ``[num_slots, W - 1, C]`` holding each slot's trailing
            ``W - 1`` inputs, oldest first -- the layout :func:`causal_conv1d` takes as
            ``initial_state`` and returns as its final state. Advanced **in place**: the
            rows shift left and ``x`` becomes the newest. Any layout whose elements do not
            overlap is accepted. The CuTeDSL kernel needs contiguous slots (padding between
            slots is supported) and 16-byte aligned storage, since its launcher cannot realign
            it without losing the update.
        activation: ``None``, ``"silu"``, or a name registered for the CuTeDSL kernels with
            :func:`register_activation`.
        state_indices: Optional contiguous int32 slot indices, one per sequence, selecting
            rows of a paged ``state`` pool. Without them, sequence ``i`` uses slot ``i``.
            Positive slots must be distinct. Non-positive entries produce zero output and
            leave the pool untouched.
        has_initial_state: Optional contiguous bool mask on ``x.device``, one entry per
            sequence. ``True`` reads the selected history; ``False`` starts from zeros without
            reading that slot, even if it contains NaNs. ``None`` resumes every live
            slot. Non-positive explicit indices remain inactive regardless of this mask;
            without ``state_indices``, slot zero is a valid sequence slot.
        spec_decode: Optional :class:`SpecDecodeCheckpoints` selecting speculative decode, as
            for :func:`~attn_gym.linear.gdn.recurrent_gdn_decode`: ``x`` is ``[T, C]`` holding
            ``N`` ragged rows (a token and its drafts) packed by ``cu_seqlens``. Row ``i``
            starts from the history in slot ``state_indices[i]`` (required, ``[N]``, may be
            strided) and writes the history after its token ``t`` to slot
            ``checkpoint_slots[i, t]`` (``[N, K]``, may be strided). The read slot may also
            appear in the table: every history is loaded before the row writes anything.
            Non-positive checkpoint slots, and tokens past column ``K - 1``, save nothing. A
            non-positive read slot produces zero output and saves nothing; empty rows are
            untouched. Output rows outside ``[cu_seqlens[0], cu_seqlens[-1])``, such as CUDA
            Graph padding, are zero. ``state`` may also be a sliding view whose slots are a
            divisor ``S`` of a row apart (strides ``(S, C, 1)``), such as vLLM's
            ``[num_blocks, W - 1 + k, C]`` buffer viewed as overlapping slots (see
            :class:`SpecDecodeCheckpoints`): where a row's checkpoint slots overlap, the later
            token's history wins, and a checkpoint one row after the previous token's writes
            only its newest row. The
            caller guarantees ``0 <= cu_seqlens[0] <= ... <= cu_seqlens[N] <= T`` and that no
            pool row one row writes is read or written by another; these device values are
            not checked. ``has_initial_state`` is not supported. Runs on CuTeDSL and
            ``impl="reference"``; the Triton backend raises ``ValueError``.
        impl: ``"fused"`` (default) runs the backend ``kernel_options["backend"]`` selects, as for
            :func:`causal_conv1d`. ``"reference"`` runs the PyTorch implementation on any device.
        kernel_options: Optional :class:`ShortConvDecodeKernelOptions` selecting the backend and,
            with ``backend="warpdrive"``, the CuTeDSL schedule; the step updates ``state`` in place,
            so nothing is tuned. ``{"batch_invariant": True}`` gives the CuTeDSL output and updated
            slots (each row's checkpoints in speculative decode) the same guarantee as
            :func:`paged_causal_conv1d`; the Triton backend rejects it.
            The PyTorch implementation validates and ignores these options.

    Returns:
        The activated contiguous output ``[num_sequences, C]`` (``[T, C]`` in speculative
        decode), same dtype as ``x``.

    Inference-only: the single-token step has no backward, so gradient-tracking inputs
    are rejected when autograd is enabled.

    The Triton kernel keeps :func:`causal_conv1d`'s tap order, so consecutive steps continue a
    sequence with the bits of one pass.

    On SM90 and newer, small CuTeDSL launches are programmatic dependent launches, also inside
    a CUDA graph: the kernel may start during the preceding kernel's tail but waits for it to
    finish before touching memory, so results do not depend on it (see NOTE [Programmatic
    decode launches]). Triton launches are ordinary.
    """
    selected_impl = resolve_impl(impl)
    options = resolve_kernel_options(kernel_options, DECODE_KERNEL_OPTION_SPEC, op_name="causal_conv1d_decode")
    require_inference_only((x, weight, state), _inference_only_message("causal_conv1d_decode"))
    if spec_decode is not None:
        return _causal_conv1d_spec_decode(
            x, weight, state, state_indices, has_initial_state, spec_decode, activation, selected_impl, options
        )
    # The registered operators check the tensor contract and the schedule.
    match _select_backend(
        selected_impl, options["backend"], x, "causal_conv1d_decode", batch_invariant=options["batch_invariant"]
    ):
        case "triton":
            return short_conv_ops.triton_short_conv_decode_op(
                x, weight, state, state_indices, has_initial_state, activation=activation
            )
        case "cutedsl":
            _import_cutedsl("causal_conv1d_decode")
            _validate_invariant_activation(options["batch_invariant"], activation)
            config = options["forward_config"]
            if config is not None:
                # Checked before the operator schema converts its fields to ints.
                validate_config(config, x.shape[-1], "forward_config")
            return short_conv_ops.short_conv_decode_op(
                x,
                weight,
                state,
                state_indices,
                None if config is None else config.as_tuple(),
                activation=activation,
                has_initial_state=has_initial_state,
            )
    validate_decode_inputs(x, weight, state, state_indices, has_initial_state)
    validate_schedules(options, x.shape[1])
    return reference.causal_conv1d_decode(
        x,
        weight,
        state,
        activation=activation,
        state_indices=state_indices,
        has_initial_state=has_initial_state,
    )


def _causal_conv1d_spec_decode(
    x: torch.Tensor,
    weight: torch.Tensor,
    state: torch.Tensor,
    state_indices: torch.Tensor | None,
    has_initial_state: torch.Tensor | None,
    spec_decode: SpecDecodeCheckpoints,
    activation: str | None,
    selected_impl: Impl,
    options: dict,
) -> torch.Tensor:
    """Run the speculative verify rows of :func:`causal_conv1d_decode` on CuTeDSL or the reference."""
    if has_initial_state is not None:
        raise ValueError("speculative decode does not support has_initial_state")
    if state_indices is None:
        raise ValueError("speculative decode needs int32 state_indices, one slot per row")
    # No Triton kernel exists with or without batch_invariant, so the error below covers both.
    backend = _select_backend(selected_impl, options["backend"], x, "causal_conv1d_decode", batch_invariant=False)
    if backend == "triton":
        raise ValueError(
            "causal_conv1d_decode(spec_decode=...) has no Triton kernel; use backend='warpdrive' on NVIDIA "
            "or impl='reference'"
        )
    if backend == "cutedsl":
        _import_cutedsl("causal_conv1d_decode")
        _validate_invariant_activation(options["batch_invariant"], activation)
        config = options["forward_config"]
        if config is not None:
            # Checked before the operator schema converts its fields to ints.
            validate_config(config, x.shape[-1], "forward_config")
        return short_conv_ops.short_conv_spec_decode_op(
            x,
            weight,
            state,
            state_indices,
            *spec_decode,
            None if config is None else config.as_tuple(),
            activation=activation,
        )
    validate_spec_decode_inputs(x, weight, state, state_indices, *spec_decode)
    validate_schedules(options, x.shape[1])
    return reference.causal_conv1d_spec_decode(x, weight, state, state_indices, *spec_decode, activation=activation)


__all__ = ["causal_conv1d", "causal_conv1d_decode", "paged_causal_conv1d"]
