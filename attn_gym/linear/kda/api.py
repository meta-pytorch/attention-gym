# Copyright (c) 2025 Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Public KDA operations.

``chunk_kda`` supports training and prefill; ``paged_chunk_kda`` advances a mutable
state cache during inference; ``recurrent_kda`` supports decode and inference prefill.
Use ``impl`` to select fused kernels or the eager reference where available.
"""

from __future__ import annotations

from collections.abc import Mapping
from functools import partial
from numbers import Real
from typing import Literal

import torch

from attn_gym._backends.autotune import should_autotune
from attn_gym.backends import dispatch_fused, get_device_backend
from attn_gym.linear._delta_rule.constants import DEFAULT_CHUNK_SIZE as _CHUNK_SIZE
from attn_gym.linear._delta_rule.paged_call import (
    prepare_raw_prefill_inputs,
    validate_paged_chunk_call,
    validate_raw_prefill_params,
)
from attn_gym.linear._delta_rule.recurrent_ops import validate_recurrent_state_mode
from attn_gym.linear._delta_rule.reference import reference_delta_rule
from attn_gym.linear._delta_rule.replay import copy_replay_tails
from attn_gym.linear._delta_rule.validation import (
    allocate_decode_out,
    resolve_chunk_backend,
    resolve_decode_scale,
    resolve_scale,
)
from attn_gym.linear.kda.constants import LOG2_E
from attn_gym.linear.kda.impl.fused import chunk_forward as _fused_chunk_forward
from attn_gym.linear.kda.impl.fused import paged_chunk_forward as _fused_paged_chunk_forward
from attn_gym.linear.kda.impl.warpdrive import chunk_forward as _warpdrive_chunk_forward
from attn_gym.linear.kda.impl.warpdrive import (
    paged_chunk_forward as _warpdrive_paged_chunk_forward,
)
from attn_gym.linear.kda.naive import naive_chunk_kda, naive_recurrent_kda
from attn_gym.linear.kda.ops import recurrent_decode_forward as _fused_recurrent_decode_forward
from attn_gym.linear.kda.ops import recurrent_forward as _fused_recurrent_forward
from attn_gym.linear.kda.validation import (
    kernel_dtype,
    reject_unsupported_options,
    resolve_intra_chunk_dtypes,
    resolve_kernel_options,
    validate_kda_inputs,
)
from attn_gym.linear.types import (
    DECODE_OPTION_SPEC,
    RECURRENT_OPTION_SPEC,
    DecodeKernelOptions,
    Impl,
    KernelOptions,
    RecurrentKernelOptions,
    ReplayState,
    SpecDecodeCheckpoints,
    StateCheckpoints,
    resolve_impl,
)
from attn_gym.types import validate_kernel_options

_DECODE_GATE_TRANSFORMS = {
    "bounded": True,
    "softplus": False,
}


def _resolve_decode_gate_transform(gate_transform: str) -> bool:
    try:
        return _DECODE_GATE_TRANSFORMS[gate_transform]
    except KeyError:
        supported = ", ".join(sorted(_DECODE_GATE_TRANSFORMS))
        raise ValueError(f"gate_transform must be one of {{{supported}}}, got {gate_transform!r}") from None


def chunk_kda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gate: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None = None,
    *,
    cu_seqlens: torch.Tensor | None = None,
    scale: float | None = None,
    output_final_state: bool = False,
    fastmath: bool = True,
    impl: Impl | str = Impl.FUSED,
    kernel_options: KernelOptions | Mapping[str, object] | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Apply chunk-parallel KDA for training and prefill.

    Args:
        q: Queries shaped ``[B, T, H, K]``, scaled by ``scale`` internally. Use
            L2-normalized Q/K with FP16: the products accumulate in FP32, but unscaled
            attention scores can exceed the largest finite FP16 value (65504) when staged for
            the next multiply. BF16 kernels do not have this FP16 range limit.
        k: Keys shaped like ``q`` and subject to the same FP16 range limitation.
        v: Values shaped ``[B, T, H, V]``.
        gate: Finite, nonpositive per-token natural-log decay shaped like ``q``. At
            each token the previous state is multiplied channelwise by ``exp(gate)``.
            Pass per-token values, not cumulative gates; chunking and log-base conversion
            are internal. For training with warpdrive, keep gates in about ``[-5.25, 0]``
            (``WARPDRIVE_MAX_GATE_LOWER_BOUND_MAGNITUDE``). More negative uniform gates can
            rapidly degrade gradients; large output gradients or key components reduce the margin.
            Triton supports about ``[-5.914, 0]`` (``MAX_GATE_LOWER_BOUND_MAGNITUDE``).
            The common floor of ``-5`` fits both. These limits are not checked at runtime and do
            not apply to reference or recurrent execution. See the KDA gate contract in
            ``docs/linear.md`` for the 16-token decay limit and FP16 state-gradient range.
        beta: Per-token write gate shaped ``[B, T, H]``.
        initial_state: Starting recurrent state, with one ``[H, V, K]`` entry per
            logical sequence.
        cu_seqlens: Packed offsets shaped ``[N + 1]`` for batch-one inputs, as
            contiguous ``int32`` on ``q.device``; they start at zero, never
            decrease, may repeat for empty sequences whose states pass through,
            and may end before ``T``. When the endpoint is below ``T``, output
            values and token-input gradients beyond it are undefined. Fixed-capacity
            callers must sanitize outputs with ``mask_inactive_tokens`` and protect
            parameterized input producers with ``mask_inactive_token_gradients``.
        scale: Query scale, applied inside the kernels in FP32. Defaults to
            ``1 / sqrt(K)``. With FP16 and ``scale > 1``, warpdrive backward casts
            ``scale * dO`` to FP16, so its elements must stay within 65504.
        output_final_state: Return the final recurrent state with the output.
        fastmath: ``True`` is the default because it’s faster, and turning it off usually
            didn’t improve accuracy in our tests. If you’re seeing unexpected outputs or
            gradients, especially with strong negative gates, try ``False`` and compare
            against the reference. It can preserve small contributions that fast math
            drops when intermediate values fall into the subnormal range. On warpdrive both
            values give the same bits inside its gate range; ``False`` only keeps results
            finite slightly past it, where accuracy is already poor ("Fast math and
            precision" in ``docs/linear.md``). The reference backend uses normal PyTorch math
            for either value. Configure gate production separately with ``bound_gate`` or
            ``gate_transform``.
        impl: ``"fused"`` uses a registered device handler if available, or the
            optimized CUDA kernels otherwise. ``"reference"`` uses differentiable eager
            PyTorch in FP32. There is no automatic fallback between the two.
        kernel_options: Backend-specific options. This is a sneaky BC trick.
            It is annoying to have a bunch of kwargs that its hard to know when they apply
            but, this trick allows us to add new options without breaking the API. I will
            do my best to add new options by providing a nice typed dict and hopefully
            your agent will now how to use this and be able to find the right option to wiggle.
            Registered device handlers receive these options unchanged. For the built-in CUDA
            options, see :class:`attn_gym.linear.types.KernelOptions`. The default backend,
            ``"auto"``, uses warpdrive for FP16 and BF16 on supported SM100-family GPUs with
            CuTeDSL and TVM-FFI installed; other CUDA devices use Triton (see "Chunk backend selection" in
            ``docs/linear.md``). ``"autotune"`` (default ``True``) tunes Triton
            configurations. Warpdrive chooses a plan without benchmarking.
            ``"intra_chunk_dtypes"`` sets warpdrive operand precision in forward and backward.
            BF16 kernels accept ``"tf32+bf16"`` (TF32 decay, BF16 solve; default), ``"tf32"``
            or ``"bf16"``. FP16 kernels have one fixed set and reject the option.
            Replay-backed ``paged_chunk_kda`` uses BF16 even for FP16 inputs. Incompatible
            choices raise on the CUDA and reference paths. See "Operand precision" in
            ``docs/linear.md``.
            ``"batch_invariant": True`` keeps each sequence's outputs, final state and gradients
            bitwise independent of its neighbors. It pins Triton tiles or disables warpdrive
            piece splitting, without changing the backend.
            ``"exact_recompute"`` (omit to infer it from grad mode) keeps a warpdrive forward
            off the shared prep that the backward's recompute does not reproduce.
            ``"schedule"`` picks Triton's launch grids. An option that the selected backend
            cannot honor raises: ``"schedule"`` other than ``"auto"`` on warpdrive, and
            ``"intra_chunk_dtypes"`` or ``"exact_recompute"`` on Triton. With ``"auto"`` the
            GPU decides which applies, so name the backend when you set one of them.
            ``"device_plan": True`` lets CUDA-graph replays choose the warpdrive forward plan
            from their lengths. Eager calls and exact recomputation keep the host plan.

    Returns:
        The output in ``q.dtype`` and either an FP32 final state with one entry
        per logical sequence or ``None``.
    """
    selected_impl = resolve_impl(impl)
    if selected_impl is Impl.FUSED and get_device_backend("chunk_kda", q.device.type) is None:
        # The built-in path checks the inputs for the backend it selects.
        return _chunk_kda_cuda(
            q,
            k,
            v,
            gate,
            beta,
            initial_state,
            cu_seqlens=cu_seqlens,
            scale=scale,
            output_final_state=output_final_state,
            fastmath=fastmath,
            kernel_options=kernel_options,
        )
    validate_kda_inputs(
        q,
        k,
        v,
        gate,
        beta,
        initial_state,
        cu_seqlens,
        op_name="chunk_kda",
        gate_name="gate",
    )
    scale = resolve_scale(scale, q.shape[-1])
    if selected_impl is Impl.FUSED:
        return dispatch_fused(
            "chunk_kda",
            q.device,
            _chunk_kda_cuda,
            q,
            k,
            v,
            gate,
            beta,
            initial_state,
            cu_seqlens=cu_seqlens,
            scale=scale,
            output_final_state=output_final_state,
            fastmath=fastmath,
            kernel_options=kernel_options,
        )

    options = resolve_kernel_options(kernel_options)
    resolve_intra_chunk_dtypes(options.intra_chunk_dtypes, kernel_dtype(q, k, v), op_name="chunk_kda")
    return reference_delta_rule(
        partial(naive_chunk_kda, chunk_size=_CHUNK_SIZE),
        q,
        k,
        v,
        gate.float() * LOG2_E,
        beta,
        compute_dtype=torch.float32,
        scale=scale,
        initial_state=initial_state,
        cu_seqlens=cu_seqlens,
        output_final_state=output_final_state,
    )


def _chunk_kda_cuda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gate: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None,
    *,
    cu_seqlens: torch.Tensor | None,
    scale: float | None,
    output_final_state: bool,
    fastmath: bool,
    kernel_options: KernelOptions | Mapping[str, object] | None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    options = resolve_kernel_options(kernel_options)
    backend = resolve_chunk_backend(options.backend, q)
    reject_unsupported_options(options, backend, op_name="chunk_kda")
    warpdrive = backend == "warpdrive"
    validate_kda_inputs(
        q,
        k,
        v,
        gate,
        beta,
        initial_state,
        cu_seqlens,
        op_name="chunk_kda",
        gate_name="gate",
        warpdrive_operator=warpdrive,
    )
    scale = resolve_scale(scale, q.shape[-1])
    intra_chunk_dtypes = resolve_intra_chunk_dtypes(
        options.intra_chunk_dtypes, kernel_dtype(q, k, v), op_name="chunk_kda"
    )
    if warpdrive:
        return _warpdrive_chunk_forward(
            q,
            k,
            v,
            gate,
            beta,
            initial_state,
            cu_seqlens=cu_seqlens,
            scale=scale,
            output_final_state=output_final_state,
            fastmath=fastmath,
            split_backward=options.split_backward,
            split_forward=options.split_forward,
            intra_chunk_dtypes=intra_chunk_dtypes,
            batch_invariant=options.batch_invariant,
            exact_recompute=options.exact_recompute,
            device_plan=options.device_plan,
        )
    return _fused_chunk_forward(
        q,
        k,
        v,
        gate,
        beta,
        initial_state,
        cu_seqlens=cu_seqlens,
        scale=scale,
        output_final_state=output_final_state,
        fastmath=fastmath,
        autotune=should_autotune(options.autotune),
        batch_invariant=options.batch_invariant,
        schedule=options.schedule,
    )


def paged_chunk_kda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gate: torch.Tensor,
    beta: torch.Tensor,
    state_cache: torch.Tensor,
    state_indices: torch.Tensor,
    *,
    cu_seqlens: torch.Tensor | None = None,
    has_initial_state: torch.Tensor | None = None,
    kernel_options: KernelOptions | None = None,
    replay_state: ReplayState | None = None,
    state_checkpoints: StateCheckpoints | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply inference-only chunk KDA while advancing a paged state cache in place.

    Paged and replay-backed calls use ``fastmath=True``.

    Args:
        q: Queries shaped ``[B, T, H, K]``, scaled by ``1/sqrt(K)`` internally.
        k: Keys shaped like ``q``.
        v: Values shaped ``[B, T, H, V]``.
        gate: Finite, nonpositive per-token natural-log decay shaped like ``q``.
            Pass per-token values, not cumulative gates; chunking and log-base
            conversion are internal, matching :func:`chunk_kda`.
        beta: Per-token write gate shaped ``[B, T, H]``.
        state_cache: Mutable FP32 or BF16 state pool shaped ``[num_slots, H, V, K]``.
            Recurrence math remains FP32; BF16 affects persistent storage only. The pool base
            and slot stride need only element alignment.
        state_indices: Contiguous ``int32`` slot indices, one per logical sequence.
            Positive, unique indices select cache slots to read and advance;
            non-positive indices produce zero output and leave the cache untouched.
        cu_seqlens: Packed offsets shaped ``[N + 1]`` for batch-one inputs, as
            contiguous ``int32`` on ``q.device``. They start at zero, never
            decrease, may repeat for empty sequences, and may end before ``T``; output rows
            past ``cu_seqlens[-1]`` are unspecified.
        has_initial_state: Optional contiguous boolean mask, one per logical sequence.
            False entries ignore the selected cache contents and start from zero before
            advancing that slot. This is useful when a slot has just been assigned.
        kernel_options: Backend, schedule, precision, batch invariance and ``device_plan`` follow ``chunk_kda``.
            Paged KDA has no backward, so it rejects ``"exact_recompute"``.
            Replay casts Q/K/V to BF16 before choosing operand precision. Paged execution does
            not support split schedules. ``"autotune"`` only tunes Triton kernels. Static Triton
            schedules launch one program per 64-token chunk slot and raise ``ValueError`` past
            65,535 slots, about 33,000 replay requests; ``"schedule": "persistent"`` does not.
        replay_state: Optional :class:`ReplayState` persistent cache.
            Q, K, and V use BF16, gate and beta use FP32, and count uses int32. The five
            token caches have shape ``[num_slots, 64, ...]``; every count must remain in
            ``[0, 63]``, and no replay-state tensors may alias. Together, ``state_cache`` and
            ``replay_state`` own the logical recurrent state: ``state_cache`` is the FP32 state
            after the last complete 64-token chunk, while ``replay_state`` retains the unfinished
            suffix. For example, after 150 tokens they hold the state at token 128 and the final
            22 tokens, respectively. Callers must preserve and pass both across invocations;
            switching to state-only decode would discard that suffix. Decode, speculative
            verify rows and prefill share one path: each request's suffix and new tokens run in
            one packed forward. It supports ``torch.compile`` and CUDA graph capture.

            Persistent storage consists of the five per-slot token caches plus their counts.
            Each call additionally allocates five packed buffers with token capacity
            ``total_input_capacity + 63 * num_requests``, plus routing and compute
            intermediates. CUDA graph users such as vLLM must budget this workspace for every
            captured bucket. The pack capacity must fit signed int32 offsets.
            Graph replay may change packed offsets, slot routing, initialization flags, and replay
            counts while tensor shapes remain fixed to that bucket.

        state_checkpoints: Optional per-sequence checkpoints written into caller-chosen slots of a
            state pool. See :class:`attn_gym.linear.StateCheckpoints` for layout and boundary
            semantics. With replay, only the completed boundary state is saved. The caller must
            separately preserve any replay tail needed to resume.
        out: Optional caller-owned output shaped like ``v`` in ``q.dtype``, for example a slice of
            a serving engine's buffer, with contiguous, 16-byte aligned ``[H, V]`` token rows. It must
            not overlap another operand or require grad; see "Caller-owned paged outputs" in
            ``docs/linear.md`` for the full contract. Layouts the kernels cannot store into raise
            before any state moves. Rows past ``cu_seqlens[-1]`` are unspecified; null routes zero
            their rows. Replay (either backend) stores into ``out`` directly, as warpdrive without
            replay does when Q/K/V are FP16 or BF16; other paths copy their result into it.
    Returns:
        The output in ``q.dtype`` (``out`` when given). ``state_cache`` is advanced in place.
    """
    options = resolve_kernel_options(kernel_options, op_name="paged_chunk_kda")
    if options.split_backward or options.split_forward:
        raise ValueError("split schedules are not supported by paged_chunk_kda")
    backend = resolve_chunk_backend(options.backend, q)
    if options.exact_recompute is not None:
        raise ValueError(
            f"paged_chunk_kda has no backward on any backend (this call runs on {backend!r}), so it cannot honor "
            f"kernel_options['exact_recompute']={options.exact_recompute!r}. Omit it"
        )
    reject_unsupported_options(options, backend, op_name="paged_chunk_kda")
    return _dispatch_paged_chunk_kda(
        q,
        k,
        v,
        gate,
        beta,
        state_cache,
        state_indices,
        cu_seqlens=cu_seqlens,
        has_initial_state=has_initial_state,
        options=options,
        backend=backend,
        replay_state=replay_state,
        state_checkpoints=state_checkpoints,
        out=out,
        op_name="paged_chunk_kda",
    )


def _dispatch_paged_chunk_kda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gate: torch.Tensor,
    beta: torch.Tensor,
    state_cache: torch.Tensor,
    state_indices: torch.Tensor,
    *,
    cu_seqlens: torch.Tensor | None,
    has_initial_state: torch.Tensor | None,
    options,
    backend: str,
    replay_state: ReplayState | None,
    state_checkpoints: StateCheckpoints | None,
    out: torch.Tensor | None,
    op_name: str,
    raw_inputs=None,
) -> torch.Tensor:
    warpdrive_operator = backend == "warpdrive" and replay_state is None
    validate_kda_inputs(
        q,
        k,
        v,
        gate,
        beta,
        None,
        cu_seqlens,
        op_name=op_name,
        gate_name="raw_gate" if raw_inputs is not None else "gate",
        warpdrive_operator=warpdrive_operator,
    )
    replay_state = validate_paged_chunk_call(
        q,
        k,
        v,
        gate,
        beta,
        state_cache,
        state_indices,
        cu_seqlens=cu_seqlens,
        has_initial_state=has_initial_state,
        state_checkpoints=state_checkpoints,
        replay_state=replay_state,
        out=out,
        warpdrive_operator=warpdrive_operator,
        raw_inputs=raw_inputs,
    )
    # Replay runs Q/K/V in BF16, so FP16 replay calls resolve the option as their BF16 cast.
    compute_dtype = kernel_dtype(q, k, v) if replay_state is None else torch.bfloat16
    intra_chunk_dtypes = resolve_intra_chunk_dtypes(options.intra_chunk_dtypes, compute_dtype, op_name=op_name)
    if backend == "warpdrive":
        return _warpdrive_paged_chunk_forward(
            q,
            k,
            v,
            gate,
            beta,
            state_cache,
            state_indices,
            cu_seqlens=cu_seqlens,
            has_initial_state=has_initial_state,
            scale=resolve_scale(None, q.shape[-1]),
            replay_state=replay_state,
            state_checkpoints=state_checkpoints,
            intra_chunk_dtypes=intra_chunk_dtypes,
            batch_invariant=options.batch_invariant,
            device_plan=options.device_plan,
            out=out,
            raw_inputs=raw_inputs,
        )
    return _fused_paged_chunk_forward(
        q,
        k,
        v,
        gate,
        beta,
        state_cache,
        state_indices,
        cu_seqlens=cu_seqlens,
        has_initial_state=has_initial_state,
        autotune=should_autotune(options.autotune),
        schedule=options.schedule,
        replay_state=replay_state,
        state_checkpoints=state_checkpoints,
        out=out,
    )


def paged_kda_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_gate: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state_cache: torch.Tensor,
    state_indices: torch.Tensor,
    *,
    cu_seqlens: torch.Tensor | None = None,
    has_initial_state: torch.Tensor | None = None,
    lower_bound: float = -5.0,
    gate_transform: Literal["bounded", "softplus"] = "bounded",
    kernel_options: KernelOptions | None = None,
    replay_state: ReplayState | None = None,
    state_checkpoints: StateCheckpoints | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run inference-only paged KDA prefill from raw projections, advancing ``state_cache`` in place.

    Prefill counterpart to :func:`recurrent_kda_decode`: accepts unnormalized ``q`` and ``k`` and
    unactivated ``raw_gate`` and ``raw_beta`` with ``A_log`` and ``dt_bias``, applying::

        gate = lower_bound * sigmoid(exp(A_log) * (raw_gate + dt_bias))  # gate_transform="bounded"
        gate = -exp(A_log) * softplus(raw_gate + dt_bias)                # gate_transform="softplus"
        beta = sigmoid(raw_beta)
        q, k = x * rsqrt(sum(x**2) + 1e-6)

    On SM100-family GPUs with ``backend`` resolving to ``"warpdrive"``, ``gate_transform="bounded"``,
    no ``replay_state``, FP16/BF16 shared-dtype projections, FP32 gate parameters, and ``K = 128``, the
    warpdrive kernels fuse these transforms directly (returning bits identical to calling
    :func:`l2norm`, :func:`gate_transform`, ``sigmoid``, and :func:`paged_chunk_kda`). All other
    configurations prepare the inputs and delegate to :func:`paged_chunk_kda`, preserving backend
    selection, ``replay_state``, ``state_checkpoints``, and ``out``.

    Args:
        q: Raw queries shaped ``[B, T, H, K]``, scaled by ``1/sqrt(K)`` internally.
        k: Raw keys shaped like ``q``.
        v: Values shaped ``[B, T, H, V]``.
        raw_gate: Unactivated per-channel gate shaped ``[B, T, H, K]``.
        raw_beta: Unactivated write gate shaped ``[B, T, H]``.
        A_log: FP32 per-head log decay scale shaped ``[H]``.
        dt_bias: FP32 per-head/channel gate bias shaped ``[H, K]``.
        state_cache: Mutable FP32 or BF16 state pool shaped ``[num_slots, H, V, K]``.
        state_indices: Contiguous ``int32`` slot indices, one per logical sequence.
        cu_seqlens: Optional packed offsets shaped ``[N + 1]`` for batch-one inputs.
        has_initial_state: Optional contiguous boolean mask, one per logical sequence.
        lower_bound: Finite nonpositive floor for ``gate_transform="bounded"`` (default ``-5.0``);
            ignored for ``gate_transform="softplus"``. Transformed gates must stay within chunk
            KDA's finite decay range (warpdrive FP32 decay requires each aligned 16-token sum
            above ``-126 * ln(2)``, about ``-5.45`` per saturated token; recommended training
            floors are ``-5.25`` on warpdrive and ``-5.914`` on Triton).
        gate_transform: Gate activation kind: ``"bounded"`` (default) or ``"softplus"``.
            Unbounded softplus gates can exceed chunk KDA's finite decay range if inputs are large.
        kernel_options: Same options as :func:`paged_chunk_kda`.
        replay_state: Optional :class:`ReplayState` persistent cache.
        state_checkpoints: Optional :class:`StateCheckpoints` per-sequence checkpoints.
        out: Optional caller-owned output shaped like ``v`` in ``q.dtype``.

    Returns:
        The output in ``q.dtype`` (``out`` when given). ``state_cache`` is advanced in place.
    """
    from attn_gym.linear._delta_rule.validation import require_inference_only
    from attn_gym.linear.types import GateTransform, resolve_gate_transform

    options = resolve_kernel_options(kernel_options, op_name="paged_kda_prefill")
    if options.split_backward or options.split_forward:
        raise ValueError("split schedules are not supported by paged_kda_prefill")
    backend = resolve_chunk_backend(options.backend, q)
    if options.exact_recompute is not None:
        raise ValueError(
            f"paged_kda_prefill has no backward on any backend (this call runs on {backend!r}), so it cannot honor "
            f"kernel_options['exact_recompute']={options.exact_recompute!r}. Omit it"
        )
    reject_unsupported_options(options, backend, op_name="paged_kda_prefill")
    kind = resolve_gate_transform(gate_transform)
    raw_inputs = validate_raw_prefill_params(A_log, dt_bias, kind=kind, lower_bound=lower_bound)
    require_inference_only(
        (q, k, v, raw_gate, raw_beta, A_log, dt_bias, state_cache, *(replay_state or ())),
        "paged_kda_prefill is inference-only; call under torch.no_grad() or torch.inference_mode()",
    )
    warpdrive_operator = backend == "warpdrive" and replay_state is None
    fused_raw = (
        warpdrive_operator
        and kind is GateTransform.BOUNDED
        and q.dtype in (torch.float16, torch.bfloat16)
        and k.dtype == q.dtype
        and v.dtype == q.dtype
        and raw_gate.dtype == q.dtype
        and raw_beta.dtype == q.dtype
        and A_log.dtype == torch.float32
        and dt_bias.dtype == torch.float32
        and q.ndim == 4
        and q.shape[-1] == 128
    )
    if fused_raw:
        return _dispatch_paged_chunk_kda(
            q,
            k,
            v,
            raw_gate,
            raw_beta,
            state_cache,
            state_indices,
            cu_seqlens=cu_seqlens,
            has_initial_state=has_initial_state,
            options=options,
            backend=backend,
            replay_state=None,
            state_checkpoints=state_checkpoints,
            out=out,
            op_name="paged_kda_prefill",
            raw_inputs=raw_inputs,
        )
    q_norm, k_norm, gate, beta = prepare_raw_prefill_inputs(
        q,
        k,
        v,
        raw_gate,
        raw_beta,
        raw_inputs,
        state_cache,
        out,
        kind=kind,
        batch_invariant=options.batch_invariant,
    )
    return _dispatch_paged_chunk_kda(
        q_norm,
        k_norm,
        v,
        gate,
        beta,
        state_cache,
        state_indices,
        cu_seqlens=cu_seqlens,
        has_initial_state=has_initial_state,
        options=options,
        backend=backend,
        replay_state=replay_state,
        state_checkpoints=state_checkpoints,
        out=out,
        op_name="paged_kda_prefill",
    )


def recurrent_kda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gate: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None = None,
    *,
    cu_seqlens: torch.Tensor | None = None,
    scale: float | None = None,
    output_final_state: bool = False,
    state_indices: torch.Tensor | None = None,
    has_initial_state: torch.Tensor | None = None,
    impl: Impl | str = Impl.FUSED,
    kernel_options: RecurrentKernelOptions | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Apply recurrent KDA for decoding and inference prefill.

    Args:
        q: Queries shaped ``[B, T, HK, K]``, scaled by ``scale`` internally. ``HK``
            may divide the value head count ``H`` for multi-value attention (MVA): each
            block of ``H // HK`` consecutive value heads shares one query/key head, while
            the gate, beta, and state stay per value head.
        k: Keys shaped like ``q``.
        v: Values shaped ``[B, T, H, V]``.
        gate: Finite, nonpositive per-token natural-log decay shaped ``[B, T, H, K]``,
            one decay vector per value head. At each token the previous state is
            multiplied channelwise by ``exp(gate)``. Use the same non-cumulative
            representation for chunked and recurrent execution; recurrent execution has
            no chunk-rebase lower limit.
        beta: Per-token write gate shaped ``[B, T, H]``.
        initial_state: Starting recurrent state, with one ``[H, V, K]`` entry per
            logical sequence.
        cu_seqlens: Packed offsets shaped ``[N + 1]`` for batch-one inputs, as
            contiguous ``int32`` on ``q.device``; they start at zero, never
            decrease, may repeat for empty sequences whose states pass through,
            and may end before ``T``.
        scale: Query scale. Defaults to ``1 / sqrt(K)``.
        output_final_state: Return the final recurrent state with the output. Rejected
            together with ``state_indices``, which advances the pool in place instead.
        state_indices: Contiguous ``int32`` slot indices, one per logical sequence,
            selecting rows of a paged ``initial_state`` pool shaped
            ``[num_slots, H, V, K]``. Each sequence reads and advances
            ``initial_state[state_indices[i]]`` **in place**. An index not in
            [1, num_slots) implies padding and are ignored by the kernel. The active
            indices also have to be unique to prevent two sequences from writing
            the same slot concurrently.
            Example:
                num_slots = 6
                state_indices = [3, -1, 5, 0]

                seq 0 reads and updates initial_state[3]
                seq 1 is padding (index is -1) so this is ignored
                seq 2 reads and updates initial_state[5]
                seq 3 is padding bc 0
        has_initial_state: Optional contiguous boolean mask, one per logical sequence.
            False entries ignore stale contents in the selected slot and start from zero.
        impl: ``"fused"`` uses the inference-only optimized scan; ``"reference"``
            uses differentiable eager PyTorch in FP32, with no automatic
            fallback.
        kernel_options: Fused-scan options, see
            :class:`attn_gym.linear.types.RecurrentKernelOptions`. ``"autotune"`` (default
            ``True``) benchmarks candidate value-tile sizes for non-paged execution;
            winners are cached and reused. Paged execution and ``False`` launch a heuristic
            config, so results are reproducible across processes and autotune cache states.
            That config still follows the batch shape: ``{"batch_invariant": True}`` makes
            a sequence's bits independent of the rest of the batch.

    Returns:
        The output in ``q.dtype`` and either an FP32 final state with one entry
        per logical sequence or ``None``.

    Serving limitations: without ``state_indices`` state rows map directly to logical
    sequences and final states are written out of place, decode preprocessing and scan are
    separate launches, and speculative-decoding rollback is unsupported.
    """
    selected_impl = resolve_impl(impl)
    options = validate_kernel_options(kernel_options, RECURRENT_OPTION_SPEC, op_name="recurrent_kda")
    # A paged pool's leading dimension is the slot count, not the sequence count, so the
    # shared per-sequence state check does not apply; the pool is checked below instead.
    validate_kda_inputs(
        q,
        k,
        v,
        gate,
        beta,
        None if state_indices is not None else initial_state,
        cu_seqlens,
        op_name="recurrent_kda",
        gate_name="gate",
        allow_grouped_heads=True,
    )
    validate_recurrent_state_mode(
        q,
        v,
        initial_state,
        cu_seqlens,
        state_indices,
        has_initial_state,
        output_final_state=output_final_state,
        impl=selected_impl,
    )
    scale = resolve_scale(scale, q.shape[-1])
    if selected_impl is Impl.FUSED:
        return _fused_recurrent_forward(
            q,
            k,
            v,
            gate,
            beta,
            initial_state,
            cu_seqlens=cu_seqlens,
            scale=scale,
            output_final_state=output_final_state,
            state_indices=state_indices,
            has_initial_state=has_initial_state,
            autotune=should_autotune(options["autotune"]),
            batch_invariant=options["batch_invariant"],
        )
    return reference_delta_rule(
        naive_recurrent_kda,
        q,
        k,
        v,
        gate.float() * LOG2_E,
        beta,
        compute_dtype=torch.float32,
        scale=scale,
        initial_state=initial_state,
        cu_seqlens=cu_seqlens,
        output_final_state=output_final_state,
    )


def recurrent_kda_decode(
    packed_qkv: torch.Tensor,
    raw_gate: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state_cache: torch.Tensor,
    state_indices: torch.Tensor,
    *,
    has_initial_state: torch.Tensor | None = None,
    spec_decode: SpecDecodeCheckpoints | None = None,
    gate_transform: Literal["bounded", "softplus"] = "bounded",
    lower_bound: float = -5.0,
    scale: float | None = None,
    out: torch.Tensor | None = None,
    kernel_options: DecodeKernelOptions | None = None,
) -> torch.Tensor:
    """Run ordinary or speculative paged KDA decode with fused preprocessing.

    Args:
        packed_qkv: Post-convolution QKV shaped ``[T, H * (2 * K + V)]``. ``T`` is
            the batch size for ordinary decode and the packed token count for speculative
            decode. Each token stores ``[Q for all heads | K for all heads | V for all heads]``;
            within each section, head rows are contiguous.
        raw_gate: Unactivated gate shaped ``[1, T, H, K]``.
        raw_beta: Unactivated write gate shaped ``[1, T, H]``.
        A_log: FP32 per-head log decay parameter shaped ``[H]``.
        dt_bias: FP32 per-head/channel gate bias shaped ``[H, K]``.
        state_cache: FP32 or BF16 paged state pool shaped ``[num_slots, H, V, K]``.
            Slots may have padding between them but each ``[H, V, K]`` row must be dense.
            Recurrence math remains FP32 and the updated state is cast to the pool dtype.
            ``K`` must be at most 256.
            Paged chunk and recurrent prefill use the same ``[H, V, K]`` slot layout, so the
            cache can transition directly from prefill to decode without a layout conversion.
        state_indices: Int32 slot indices (possibly strided), one per sequence: ``[B]`` for
            ordinary decode, ``[N]`` read slots for speculative decode. Non-positive indices
            are padding/null entries: they produce zero output and leave the cache
            untouched. Every positive index must be in ``[1, num_slots)``. Positive slots
            used by different sequences must not alias when either sequence may write the
            slot, because those updates execute concurrently. These value constraints are
            caller responsibilities and are not host-validated.
        has_initial_state: Optional contiguous boolean mask, one per sequence. False
            entries mark freshly assigned slots whose contents are garbage: the step
            starts from the zero state and overwrites the slot. Ordinary decode only.
        spec_decode: Optional :class:`SpecDecodeCheckpoints` selecting speculative decode:
            ``packed_qkv`` holds ``N`` ragged verify rows packed by ``cu_seqlens``, row
            ``i`` starts from ``state_indices[i]``, and the state after its token ``t`` is
            written to ``checkpoint_slots[i, t]``. Output rows outside
            ``[cu_seqlens[0], cu_seqlens[-1])``, such as CUDA Graph padding, are zero.
            Monotone ``cu_seqlens`` and in-range slots are caller responsibilities and are
            not host-validated.
        gate_transform: Pointwise gate transform. ``"bounded"`` computes
            ``lower_bound * sigmoid(exp(A_log) * (raw_gate + dt_bias))``;
            ``"softplus"`` computes
            ``-exp(A_log) * softplus(raw_gate + dt_bias)``.
        lower_bound: Finite nonpositive bound used only by the ``"bounded"`` transform.
        scale: Query scale. Defaults to ``1 / sqrt(K)``.
        out: Optional caller-owned contiguous output buffer shaped ``[1, T, H, V]``
            in ``packed_qkv.dtype`` on the same device. When supplied, the kernel
            writes into and returns this exact tensor. It must not alias any input.
        kernel_options: ``"backend": "auto"`` uses warpdrive on SM100-family GPUs with
            CuTeDSL and TVM-FFI when ``K >= 64`` and ``K % 8 == 0`` (any ``V >= 1``),
            Triton otherwise. Set ``"warpdrive"`` (any ``1 <= K <= 256``, NVIDIA SM80+)
            or ``"fused"`` (Triton) to require that backend. On either backend, set
            ``"batch_invariant": True`` to keep output and checkpoint bits independent
            of batch size and neighbors, not to match another backend or chunked KDA.

    Returns:
        Decode output shaped ``[1, T, H, V]`` in ``packed_qkv.dtype``, where ``T`` is
        the number of packed input tokens (equal to ``B`` for ordinary decode). This is
        ``out`` itself when supplied. The operation is inference-only and advances
        ``state_cache`` in place, retaining speculative prefix checkpoints.
    """
    options = validate_kernel_options(kernel_options, DECODE_OPTION_SPEC, op_name="recurrent_kda_decode")
    use_lower_bound = _resolve_decode_gate_transform(gate_transform)
    if use_lower_bound:
        if not isinstance(lower_bound, Real) or isinstance(lower_bound, bool):
            raise TypeError("lower_bound must be a real scalar")
        lower_bound = float(lower_bound)
    else:
        lower_bound = 0.0
    scale = resolve_decode_scale(scale, state_cache)
    out = allocate_decode_out(packed_qkv, state_cache, out)

    return _fused_recurrent_decode_forward(
        packed_qkv,
        raw_gate,
        raw_beta,
        A_log,
        dt_bias,
        state_cache,
        state_indices,
        has_initial_state,
        spec_decode,
        out,
        lower_bound,
        use_lower_bound,
        scale,
        options["batch_invariant"],
        options["backend"],
    )


__all__ = [
    "Impl",
    "KernelOptions",
    "ReplayState",
    "chunk_kda",
    "copy_replay_tails",
    "paged_chunk_kda",
    "paged_kda_prefill",
    "recurrent_kda",
    "recurrent_kda_decode",
]
