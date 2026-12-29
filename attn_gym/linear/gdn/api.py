"""Public gated delta rule operations."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from attn_gym._backends.autotune import should_autotune
from attn_gym.backends import dispatch_fused, get_device_backend
from attn_gym.linear._delta_rule.paged_call import PagedChunkArgs, validate_paged_chunk_call
from attn_gym.linear._delta_rule.paged_plan import (
    PagedChunkPlan,
    build_paged_plan,
    require_plannable,
    run_paged_plan,
)
from attn_gym.linear._delta_rule.recurrent_ops import validate_recurrent_state_mode
from attn_gym.linear._delta_rule.reference import reference_delta_rule
from attn_gym.linear._delta_rule.replay import copy_replay_tails
from attn_gym.linear._delta_rule.state_checkpoints import validate_state_checkpoints
from attn_gym.linear._delta_rule.validation import (
    resolve_chunk_backend,
    resolve_chunk_kernel_options,
    resolve_decode_out,
    resolve_scale,
    validate_decode_inputs,
)
from attn_gym.linear.gdn.impl.reference import chunk_forward, recurrent_forward
from attn_gym.linear.gdn.impl.warpdrive import chunk_forward as warpdrive_chunk_forward
from attn_gym.linear.gdn.impl.warpdrive import paged_chunk_forward as warpdrive_paged_chunk_forward
from attn_gym.linear.gdn.impl.warpdrive_ops import validate_warpdrive_available
from attn_gym.linear.gdn.ops import chunk_forward as fused_chunk_forward
from attn_gym.linear.gdn.ops import paged_chunk_forward as fused_paged_chunk_forward
from attn_gym.linear.gdn.ops import recurrent_decode_forward
from attn_gym.linear.gdn.ops import recurrent_forward as fused_recurrent_forward
from attn_gym.linear.gdn.validation import cast_to_kernel_dtypes, validate_gdn_inputs
from attn_gym.linear.types import (
    GDN_KERNEL_OPTION_SPEC,
    RECURRENT_OPTION_SPEC,
    Impl,
    RecurrentKernelOptions,
    ReplayState,
    SpecDecodeCheckpoints,
    StateCheckpoints,
    resolve_impl,
)
from attn_gym.linear.types import GDNKernelOptions as KernelOptions
from attn_gym.types import BATCH_INVARIANT_OPTION_SPEC, BatchInvariantOptions, validate_kernel_options


def chunk_gdn(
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
    impl: Impl | str = Impl.FUSED,
    kernel_options: KernelOptions | Mapping[str, object] | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Apply chunk-parallel gated delta rule attention for training and prefill.

    Inputs use the token-major layout ``[batch, sequence, heads, dimension]``. The scalar
    natural-log gate decays the previous state before each beta-scaled delta update, and the query
    reads the updated state. Chunking changes only the decomposition and floating-point order of
    that recurrence. FP16 and BF16 inputs use FP32 recurrence math and state.

    Gates must be finite and nonpositive. Chunk backends accumulate gates in FP32 within each
    64-token chunk, so the prefix sums must stay finite and keep later decay differences: avoid
    isolated gates of magnitude ``1e5`` or larger among ordinary-sized gates. Gates are neither
    clamped nor checked; see ``docs/linear.md`` for the measured error ranges.

    Args:
        q: Queries shaped ``[B, T, HK, K]``. ``HK`` may divide the value head count ``H``
            for grouped-head attention: each block of ``H // HK`` consecutive value heads
            shares one query/key head.
        k: Keys shaped like ``q`` and using the same dtype.
        v: Values shaped ``[B, T, H, V]`` and using the same dtype as ``q``.
        gate: Floating per-token scalar natural-log decay shaped ``[B, T, H]``.
        beta: Floating per-token write gate shaped ``[B, T, H]``.
        initial_state: Initial recurrent state shaped ``[N, H, V, K]`` in the recurrence compute
            dtype or BF16, where ``N`` is the number of logical sequences. BF16 state is promoted
            to the compute dtype for recurrence math.
        cu_seqlens: Optional packed offsets shaped ``[N + 1]`` for batch-one inputs. They start at
            zero, never decrease, and may end before ``T``; output beyond the terminal offset is
            unspecified.
        scale: Query scale. Defaults to ``1 / sqrt(K)``.
        output_final_state: Return the final recurrent state with the output.
        impl: ``"fused"`` (default) uses a registered device handler if available. Otherwise
            it uses the optimized CUDA chunk kernels that
            ``kernel_options["backend"]`` selects, on CUDA capability 8.0+ with FP16/BF16 QKV
            and equal ``K = V`` of 64 or 128; ``"reference"`` uses eager PyTorch.
        kernel_options: Passed unchanged to registered handlers. On CUDA, ``"backend": "auto"``
            (default) uses warpdrive on supported SM100-family
            GPUs with CuTeDSL installed, and Triton elsewhere. Select ``"fused"`` or
            ``"warpdrive"`` to require that backend (see "Chunk backend selection" in
            ``docs/linear.md``). With an explicit warpdrive backend,
            ``split_forward`` and ``split_backward`` enable approximate forgetting-horizon
            schedules for calls without an initial or returned state, and ``device_plan`` lets
            CUDA-graph replays choose the forward plan from their lengths (see
            :class:`attn_gym.linear.types.GDNKernelOptions`). Triton benchmarks candidate
            configurations by default; ``"autotune": False`` or deterministic algorithms pin the
            forward and backward configurations. Warpdrive selects a plan without benchmarking.
            ``"batch_invariant": True`` keeps each sequence's outputs, final state and gradients
            bitwise independent of its neighbors. It pins Triton tiles or disables warpdrive
            piece splitting, without changing the backend.

    Returns:
        The output in ``q.dtype`` and either the final recurrent state or ``None``.
    """
    selected_impl = resolve_impl(impl)
    if selected_impl is Impl.FUSED and get_device_backend("chunk_gdn", q.device.type) is None:
        # The built-in path checks the inputs for the backend it selects.
        return _chunk_gdn_cuda(
            q,
            k,
            v,
            gate,
            beta,
            initial_state,
            cu_seqlens=cu_seqlens,
            scale=scale,
            output_final_state=output_final_state,
            kernel_options=kernel_options,
        )
    validate_gdn_inputs(q, k, v, gate, beta, initial_state, cu_seqlens)
    scale = resolve_scale(scale, q.shape[-1])
    if selected_impl is Impl.FUSED:
        return dispatch_fused(
            "chunk_gdn",
            q.device,
            _chunk_gdn_cuda,
            q,
            k,
            v,
            gate,
            beta,
            initial_state,
            cu_seqlens=cu_seqlens,
            scale=scale,
            output_final_state=output_final_state,
            kernel_options=kernel_options,
        )

    resolve_chunk_kernel_options(kernel_options, GDN_KERNEL_OPTION_SPEC, op_name="chunk_gdn")
    return reference_delta_rule(
        chunk_forward,
        q,
        k,
        v,
        gate,
        beta,
        compute_dtype=torch.promote_types(q.dtype, torch.float32),
        scale=scale,
        initial_state=initial_state,
        cu_seqlens=cu_seqlens,
        output_final_state=output_final_state,
    )


def _chunk_gdn_cuda(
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
    kernel_options: KernelOptions | Mapping[str, object] | None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    options = resolve_chunk_kernel_options(kernel_options, GDN_KERNEL_OPTION_SPEC, op_name="chunk_gdn")
    warpdrive = resolve_chunk_backend(options["backend"], q) == "warpdrive"
    validate_gdn_inputs(q, k, v, gate, beta, initial_state, cu_seqlens, warpdrive_operator=warpdrive)
    scale = resolve_scale(scale, q.shape[-1])
    gate, beta, initial_state = cast_to_kernel_dtypes(gate, beta, initial_state)
    if warpdrive:
        return warpdrive_chunk_forward(
            q,
            k,
            v,
            gate,
            beta,
            initial_state,
            cu_seqlens=cu_seqlens,
            scale=scale,
            output_final_state=output_final_state,
            split_backward=options["split_backward"],
            split_forward=options["split_forward"],
            batch_invariant=options["batch_invariant"],
            device_plan=options["device_plan"],
        )
    return fused_chunk_forward(
        q,
        k,
        v,
        gate,
        beta,
        initial_state,
        cu_seqlens=cu_seqlens,
        scale=scale,
        output_final_state=output_final_state,
        autotune=should_autotune(options["autotune"]),
        batch_invariant=options["batch_invariant"],
    )


def paged_chunk_gdn(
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
    scale: float | None = None,
    kernel_options: KernelOptions | None = None,
    replay_state: ReplayState | None = None,
    state_checkpoints: StateCheckpoints | None = None,
    out: torch.Tensor | None = None,
    plan: PagedChunkPlan | None = None,
) -> torch.Tensor:
    """Apply inference-only chunk GDN while advancing a paged state cache in place.

    Requires CUDA capability 8.0 or newer.

    Args:
        q: Queries shaped ``[B, T, HK, K]``. ``HK`` may divide the value-head count.
        k: Keys shaped like ``q`` and using the same dtype.
        v: Values shaped ``[B, T, H, V]`` and using the same dtype as ``q``.
        gate: Floating per-token scalar natural-log decay shaped ``[B, T, H]``.
        beta: Floating per-token write gate shaped ``[B, T, H]``.
        state_cache: Mutable FP32 or BF16 state pool shaped ``[num_slots, H, V, K]``.
            Recurrence math remains FP32; BF16 affects persistent storage only. The pool base
            and slot stride need only element alignment.
        state_indices: Contiguous int32 slot indices, one per logical sequence. Positive,
            unique indices select slots to advance; non-positive indices produce zero output
            and leave the cache untouched.
        cu_seqlens: Optional packed offsets shaped ``[N + 1]`` for batch-one inputs. Values
            must start at zero, be nondecreasing, and end at or before the physical token
            capacity ``T``; the tensor defines one interval per ``state_indices`` entry.
            Output rows past ``cu_seqlens[-1]`` are unspecified.
        has_initial_state: Optional contiguous boolean mask, one per logical sequence. False
            entries start from zero and overwrite the selected slot.
        scale: Query scale. Defaults to ``1 / sqrt(K)``.
        kernel_options: Backend selection, batch invariance and ``device_plan`` follow
            ``chunk_gdn``. Paged execution does not support split schedules. The fused Triton
            backend is limited to CUDA's 65,535-chunk static grid-y ceiling (checked before replay
            mutation). Triton tunes its factor and output kernels unless ``"batch_invariant": True``,
            ``"autotune": False`` or deterministic algorithms pin them. The recurrence that
            advances ``state_cache`` never tunes; neither does warpdrive.
        replay_state: Optional persistent token cache for replay-backed decode and streaming
            prefill. When supplied, ``state_cache`` stores each slot's last completed 64-token
            chunk boundary and ``replay_state`` stores the unfinished suffix so chunked execution
            reproduces ``chunk_gdn`` over the whole stream (with ``batch_invariant=True`` on
            both calls, matching backend and scale, BF16 Q/K/V, and an FP32 ``state_cache``).
            Allocate slots with
            ``ReplayState.slot_layout(H, K, key_heads=HK, scalar_gate=True)``.
        state_checkpoints: Optional per-sequence checkpoints written into caller-chosen slots of a
            state pool. See :class:`attn_gym.linear.StateCheckpoints` for layout and boundary
            semantics. With replay, only the completed boundary state is saved. The caller must
            separately preserve any replay tail needed to resume.
        out: Optional caller-owned output shaped like ``v`` in ``q.dtype``, for example a slice of
            a serving engine's buffer, with contiguous, 16-byte aligned ``[H, V]`` token rows. It must
            not overlap another operand or require grad; see "Caller-owned paged outputs" in
            ``docs/linear.md`` for the full contract. Layouts the kernels cannot store into raise
            before any state moves. Rows past ``cu_seqlens[-1]`` are unspecified; null routes zero
            their rows. Warpdrive and replay (either backend) store into ``out`` directly; the
            fused backend without replay copies its result into it.

        plan: Optional :class:`PagedChunkPlan` from :func:`paged_chunk_gdn_plan`. The plan fixes
            ``scale`` and ``kernel_options`` and excludes ``replay_state``. Pass only the tensors with the same
            layout on subsequent calls. Aliasing and output storage are checked on every call.
            Reuse saves host setup time without changing the output, state or checkpoint bits.

    Returns:
        The output in ``q.dtype`` (``out`` when given). ``state_cache`` is advanced in place.
    """
    args = PagedChunkArgs(
        q, k, v, gate, beta, state_cache, state_indices, cu_seqlens, has_initial_state, state_checkpoints, out
    )
    if plan is not None:
        if scale is not None or kernel_options is not None or replay_state is not None:
            raise ValueError("a planned paged_chunk_gdn call takes no scale, kernel_options or replay_state")
        return run_paged_plan(plan, "GDN", args)
    options, backend, replay_state = _validate_paged_call("paged_chunk_gdn", args, kernel_options, replay_state)
    scale = resolve_scale(scale, q.shape[-1])
    gate, beta, _ = cast_to_kernel_dtypes(gate, beta, None)
    if backend == "warpdrive":
        return warpdrive_paged_chunk_forward(
            q,
            k,
            v,
            gate,
            beta,
            state_cache,
            state_indices,
            cu_seqlens=cu_seqlens,
            has_initial_state=has_initial_state,
            scale=scale,
            batch_invariant=options["batch_invariant"],
            device_plan=options["device_plan"],
            replay_state=replay_state,
            state_checkpoints=state_checkpoints,
            out=out,
        )
    return fused_paged_chunk_forward(
        q,
        k,
        v,
        gate,
        beta,
        state_cache,
        state_indices,
        cu_seqlens=cu_seqlens,
        has_initial_state=has_initial_state,
        scale=scale,
        autotune=should_autotune(options["autotune"]),
        replay_state=replay_state,
        state_checkpoints=state_checkpoints,
        out=out,
    )


def paged_chunk_gdn_plan(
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
    scale: float | None = None,
    kernel_options: KernelOptions | None = None,
    state_checkpoints: StateCheckpoints | None = None,
    out: torch.Tensor | None = None,
) -> PagedChunkPlan:
    """Build a reusable warpdrive launch for :func:`paged_chunk_gdn` calls with the same layout.

    Pass the call's tensors, including ``cu_seqlens``, without ``replay_state``. The plan fixes
    ``scale`` and ``kernel_options``; pass them here, not when calling ``paged_chunk_gdn(..., plan=plan)``.
    Set ``device_plan`` here to allow CUDA graph replays to choose the schedule from the current
    lengths. See :class:`PagedChunkPlan` for layout, stream and lifetime rules.
    """
    args = PagedChunkArgs(
        q, k, v, gate, beta, state_cache, state_indices, cu_seqlens, has_initial_state, state_checkpoints, out
    )
    require_plannable(args)
    options, backend, _ = _validate_paged_call("paged_chunk_gdn_plan", args, kernel_options, None)
    return build_paged_plan(
        "GDN",
        args,
        backend,
        validate_warpdrive_available,
        scale=resolve_scale(scale, q.shape[-1]),
        batch_invariant=options["batch_invariant"],
        device_plan=options["device_plan"],
    )


def _validate_paged_call(
    op_name: str,
    args: PagedChunkArgs,
    kernel_options: KernelOptions | None,
    replay_state: ReplayState | None,
) -> tuple[dict[str, Any], str, ReplayState | None]:
    """Run the public paged checks for a one-shot call or a reusable plan."""
    q, k, v, gate, beta = args.q, args.k, args.v, args.gate, args.beta
    cu_seqlens = args.cu_seqlens
    options = resolve_chunk_kernel_options(kernel_options, GDN_KERNEL_OPTION_SPEC, op_name=op_name)
    if options["split_backward"] or options["split_forward"]:
        raise ValueError(f"split schedules are not supported by {op_name}")
    backend = resolve_chunk_backend(options["backend"], q)
    warpdrive_operator = backend == "warpdrive" and replay_state is None
    validate_gdn_inputs(q, k, v, gate, beta, None, cu_seqlens, warpdrive_operator=warpdrive_operator)
    replay_state = validate_paged_chunk_call(args, replay_state, warpdrive_operator=warpdrive_operator)
    return options, backend, replay_state


def recurrent_gdn(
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
    state_checkpoints: StateCheckpoints | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Apply recurrent gated delta rule attention for decoding and inference prefill.

    The recurrence consumes tokens in order, carrying an explicit ``[N, H, V, K]`` state. Inputs
    and outputs use the token-major layout ``[batch, sequence, heads, dimension]``. FP16 and BF16
    inputs use FP32 recurrence math. State may use BF16 storage and is promoted for recurrence
    math.

    Args:
        q: Queries shaped ``[B, T, HK, K]``. ``HK`` may divide the value head count ``H``
            for grouped-head attention: each block of ``H // HK`` consecutive value heads
            shares one query/key head.
        k: Keys shaped like ``q`` and using the same dtype.
        v: Values shaped ``[B, T, H, V]`` and using the same dtype as ``q``.
        gate: Floating per-token scalar natural-log decay shaped ``[B, T, H]``.
        beta: Floating per-token write gate shaped ``[B, T, H]``.
        initial_state: Initial recurrent state shaped ``[N, H, V, K]`` in the recurrence compute
            dtype or BF16, where ``N`` is the number of logical sequences. BF16 state is promoted
            to the compute dtype for recurrence math.
        cu_seqlens: Optional packed offsets shaped ``[N + 1]`` for batch-one inputs. They start at
            zero, never decrease, and may end before ``T``; output beyond the terminal offset is
            unspecified.
        scale: Query scale. Defaults to ``1 / sqrt(K)``.
        output_final_state: Return the final recurrent state with the output. Rejected with
            ``state_indices``, which advances the state pool in place instead.
        state_indices: Optional contiguous ``int32`` slot indices selecting rows of a mutable
            ``initial_state`` pool shaped ``[num_slots, H, V, K]``. Positive indices must be unique
            and in ``[1, num_slots)``; nonpositive indices produce zero output and leave the pool
            untouched. These value constraints are caller responsibilities.
        has_initial_state: Optional contiguous boolean mask indicating whether each selected slot
            should be loaded. False entries mark freshly assigned slots whose contents are
            garbage: they start from zero and overwrite the slot, even for empty sequences.
        impl: ``"fused"`` uses the inference-only Triton scan; ``"reference"`` uses eager
            PyTorch with autograd support.
        kernel_options: Fused-scan options, see
            :class:`attn_gym.linear.types.RecurrentKernelOptions`. ``"autotune"`` (default
            ``True``) benchmarks candidate value-tile sizes for non-paged execution. When
            ``False``, and always for paged execution (which mutates the state cache), a
            heuristic picks the config, so results are reproducible across processes and
            autotune cache states. That config still follows the batch shape:
            ``{"batch_invariant": True}`` makes a sequence's bits independent of the rest of
            the batch.
        state_checkpoints: Optional per-sequence checkpoints, written directly from the FP32
            recurrent accumulator into caller-chosen slots of a state pool. Requires
            ``state_indices`` and ``impl="fused"``. Boundaries are relative to this call;
            see :class:`attn_gym.linear.StateCheckpoints` for layout and boundary semantics.

    Returns:
        The output in ``q.dtype`` and either the final recurrent state or ``None``.
    """
    selected_impl = resolve_impl(impl)
    options = validate_kernel_options(kernel_options, RECURRENT_OPTION_SPEC, op_name="recurrent_gdn")
    if state_checkpoints is not None and state_indices is None:
        raise ValueError("state_checkpoints requires state_indices for paged recurrent_gdn")
    validate_gdn_inputs(
        q,
        k,
        v,
        gate,
        beta,
        None if state_indices is not None else initial_state,
        cu_seqlens,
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
    validate_state_checkpoints(state_checkpoints, q, v, cu_seqlens)

    scale = q.shape[-1] ** -0.5 if scale is None else scale
    if selected_impl is Impl.FUSED:
        return fused_recurrent_forward(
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
            state_checkpoints=state_checkpoints,
        )

    return reference_delta_rule(
        recurrent_forward,
        q,
        k,
        v,
        gate,
        beta,
        compute_dtype=torch.promote_types(q.dtype, torch.float32),
        scale=scale,
        initial_state=initial_state,
        cu_seqlens=cu_seqlens,
        output_final_state=output_final_state,
    )


def recurrent_gdn_decode(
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
    scale: float | None = None,
    out: torch.Tensor | None = None,
    kernel_options: BatchInvariantOptions | None = None,
) -> torch.Tensor:
    """Run ordinary or speculative paged GDN decode with fused preprocessing.

    One Triton kernel slices the post-convolution QKV buffer, computes the gate as
    ``-exp(A_log) * softplus(raw_gate + dt_bias)`` and the write gate as
    ``sigmoid(raw_beta)``, L2-normalizes q and k, and advances the selected cache
    slots in place, so serving callers launch no separate elementwise kernels.

    Args:
        packed_qkv: Post-convolution QKV shaped ``[T, HK*K + HK*K + H*V]``. ``T`` is
            the batch size for ordinary decode and the packed token count for speculative
            decode. Each token stores ``[Q for HK heads | K for HK heads | V for H heads]``;
            within each section head rows are contiguous. ``HK`` may divide ``H`` for
            grouped-head attention.
        raw_gate: Unactivated per-head gate projection shaped ``[1, T, H]``.
        raw_beta: Unactivated write gate shaped ``[1, T, H]``.
        A_log: FP32 per-head log decay parameter shaped ``[H]``.
        dt_bias: FP32 per-head gate bias shaped ``[H]``.
        state_cache: FP32 or BF16 paged state pool shaped ``[num_slots, H, V, K]``.
            Slots may have padding between them but each ``[H, V, K]`` row must be dense.
            Recurrence math remains FP32 and the updated state is cast to the pool dtype.
            ``K`` must be at most 256.
        state_indices: Contiguous int32 slot indices, one per sequence: ``[B]`` for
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
        scale: Query scale. Defaults to ``1 / sqrt(K)``.
        out: Optional caller-owned contiguous output buffer shaped ``[1, T, H, V]`` in
            ``packed_qkv.dtype`` on the same device. When supplied, the kernel writes
            into and returns this exact tensor. It must not alias any input.
        kernel_options: Set ``{"batch_invariant": True}`` to keep output and checkpoint bits
            independent of batch size and neighbors. This does not match chunked GDN arithmetic.

    Returns:
        Decode output shaped ``[1, T, H, V]`` in ``packed_qkv.dtype``, where ``T`` is
        the number of packed input tokens (equal to ``B`` for ordinary decode). This is
        ``out`` itself when supplied. The operation is inference-only and advances
        ``state_cache`` in place, retaining speculative prefix checkpoints.
    """
    options = validate_kernel_options(kernel_options, BATCH_INVARIANT_OPTION_SPEC, op_name="recurrent_gdn_decode")
    cu_seqlens, checkpoint_slots = (None, None) if spec_decode is None else spec_decode
    num_tokens, heads, value_dim, key_dim = validate_decode_inputs(
        packed_qkv,
        raw_gate,
        raw_beta,
        A_log,
        dt_bias,
        state_cache,
        state_indices,
        has_initial_state,
        op_name="recurrent_gdn_decode",
        cu_seqlens=cu_seqlens,
        checkpoint_slots=checkpoint_slots,
    )
    qk_channels = packed_qkv.shape[1] - heads * value_dim
    key_heads = qk_channels // (2 * key_dim)
    if qk_channels <= 0 or key_heads < 1 or qk_channels != 2 * key_heads * key_dim or heads % key_heads != 0:
        raise ValueError(
            f"packed_qkv must have shape [T, 2*HK*{key_dim} + {heads}*{value_dim}] with HK a "
            f"positive divisor of {heads} value heads, got {tuple(packed_qkv.shape)}"
        )
    for name, tensor in (("raw_gate", raw_gate), ("raw_beta", raw_beta)):
        if tensor.shape != (1, num_tokens, heads) or tensor.stride(2) != 1:
            raise ValueError(f"{name} must have shape {(1, num_tokens, heads)} with contiguous heads")
    if dt_bias.shape != (heads,) or dt_bias.dtype != torch.float32 or not dt_bias.is_contiguous():
        raise ValueError(f"dt_bias must be contiguous float32 with shape ({heads},)")

    scale = resolve_scale(scale, key_dim)

    out = resolve_decode_out(packed_qkv, out, (1, num_tokens, heads, value_dim))
    return recurrent_decode_forward(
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
        scale,
        options["batch_invariant"],
    )


__all__ = [
    "KernelOptions",
    "ReplayState",
    "chunk_gdn",
    "copy_replay_tails",
    "paged_chunk_gdn",
    "paged_chunk_gdn_plan",
    "recurrent_gdn",
    "recurrent_gdn_decode",
]
