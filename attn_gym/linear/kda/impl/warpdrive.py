# SPDX-License-Identifier: BSD-3-Clause

"""Autograd integration for the warpdrive KDA kernels."""

from __future__ import annotations

import threading
from functools import partial
from typing import NamedTuple

import torch

from attn_gym._backends.cute import tensor_supports_tma
from attn_gym.linear._delta_rule.replay import replay_paged_chunk_forward
from attn_gym.linear._delta_rule.span import pack_dense_batch
from attn_gym.linear._delta_rule.state_checkpoints import state_checkpoint_op_args
from attn_gym.linear._delta_rule.validation import (
    require_inference_only,
    resolve_scale,
    tracks_grad,
)
from attn_gym.linear._delta_rule.wd_support import entry_state_rows as _entry_state_rows
from attn_gym.linear.kda.impl.warpdrive_ops import (
    _empty_like_token_operand,
    _normalize_operands,
    chunk_warpdrive_packed_bwd_with_exit_cotangent_op,
    chunk_warpdrive_packed_bwd_with_state_op,
    chunk_warpdrive_packed_fwd_op,
    chunk_warpdrive_packed_fwd_paged_op,
    chunk_warpdrive_packed_local_bwd_op,
    validate_warpdrive_available,
)
from attn_gym.linear.kda.validation import NO_TRANSFORMS, InputTransforms, cast_to_kernel_dtypes, kernel_dtype
from attn_gym.linear.types import ReplayState, StateCheckpoints


def normalize_output_grad(d_output: torch.Tensor | None, value: torch.Tensor) -> torch.Tensor:
    """Materialize the contiguous output cotangent required by the warpdrive operator ABI."""
    return torch.zeros_like(value) if d_output is None else d_output.contiguous()


class ChunkKdaWarpdrive(torch.autograd.Function):
    """Attach warpdrive's BT16 backward to the warpdrive forward.

    One forward operator serves every state mode; the entry and exit states determine which
    backward operator is called. Forward and backward normally choose their own plans from the
    packed shape. When the forward pins its plan with ``batch_invariant``, the backward also
    runs unchained. ``exact_recompute`` keeps the forward off the shared prep, so the backward
    recomputes the forward's states bit for bit. When autograd records the call
    (``differentiated``), the forward also saves the piece states a chain backward reads (NOTE
    [Piece entry states] in the warpdrive KDA driver); no backward reads them otherwise. With an
    entry state the backward carries the state cotangent in FP32 across chunks, pieces and work
    items.
    """

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        value: torch.Tensor,
        gate: torch.Tensor,
        beta: torch.Tensor,
        initial_state: torch.Tensor | None,
        cu_seqlens: torch.Tensor,
        scale: float,
        split_backward: bool,
        split_forward: bool,
        output_final_state: bool,
        fastmath: bool,
        intra_chunk_dtypes: str,
        nonempty: bool,
        batch_invariant: bool,
        exact_recompute: bool,
        differentiated: bool,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        # Rebuild the forward's operands at the same precision during backward.
        ctx.split_backward = split_backward
        ctx.intra_chunk_dtypes = intra_chunk_dtypes
        ctx.scale, ctx.fastmath = scale, fastmath
        ctx.batch_invariant = batch_invariant
        entry_rows = None
        if exact_recompute and differentiated and not (split_forward or split_backward or batch_invariant):
            entry_rows = entry_state_rows(gate, value, cu_seqlens)
        saves_states = entry_rows is not None
        output, final_state, entry_states = chunk_warpdrive_packed_fwd_op(
            q,
            k,
            value,
            gate,
            beta,
            initial_state,
            cu_seqlens,
            scale,
            split_forward,
            batch_invariant,
            output_final_state,
            fastmath,
            nonempty,
            intra_chunk_dtypes,
            exact_recompute,
            entry_rows if saves_states else 0,
        )
        ctx.save_for_backward(
            q,
            k,
            value,
            gate,
            beta,
            initial_state,
            cu_seqlens,
            entry_states if saves_states else None,
        )
        ctx.set_materialize_grads(False)
        if output_final_state:
            return output, final_state
        return output

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, d_output: torch.Tensor | None, d_final_state: torch.Tensor | None = None):
        q, k, value, gate, beta, initial_state, cu_seqlens, entry_states = ctx.saved_tensors
        d_output = normalize_output_grad(d_output, value)
        if initial_state is None and d_final_state is None:
            gradients = chunk_warpdrive_packed_local_bwd_op(
                q,
                k,
                value,
                gate,
                beta,
                d_output,
                cu_seqlens,
                ctx.split_backward,
                ctx.scale,
                ctx.fastmath,
                ctx.intra_chunk_dtypes,
                ctx.batch_invariant,
                entry_states,
            )
            gradients = (*gradients, None)
        elif initial_state is None:
            gradients = chunk_warpdrive_packed_bwd_with_exit_cotangent_op(
                q,
                k,
                value,
                gate,
                beta,
                d_output,
                cu_seqlens,
                d_final_state,
                ctx.scale,
                ctx.fastmath,
                ctx.intra_chunk_dtypes,
                ctx.batch_invariant,
                entry_states,
            )
            gradients = (*gradients, None)
        else:
            gradients = chunk_warpdrive_packed_bwd_with_state_op(
                q,
                k,
                value,
                gate,
                beta,
                d_output,
                cu_seqlens,
                initial_state,
                d_final_state,
                ctx.scale,
                ctx.fastmath,
                ctx.intra_chunk_dtypes,
                ctx.batch_invariant,
                entry_states,
            )
        return *gradients, *(None,) * 11


def entry_state_rows(gate: torch.Tensor, value: torch.Tensor, cu_seqlens: torch.Tensor):
    """``wd_support.entry_state_rows`` for this packed ``[1, T, H, D]`` KDA gate."""
    from attn_gym.linear._delta_rule.warpdrive.drivers import kda as driver

    return _entry_state_rows(driver, gate, value, cu_seqlens)


def validate_warpdrive_constraints(q: torch.Tensor, value: torch.Tensor) -> None:
    """Validate the device and head dimensions the warpdrive KDA kernels support.

    Dtypes and layouts are normalized instead: ``cast_to_kernel_dtypes`` applies the fused
    dtype policy and the registered operators copy operands their launchers cannot address.
    """
    if not q.is_cuda:
        raise ValueError("the warpdrive KDA backend requires CUDA tensors")
    if q.shape[-1] != 128 or value.shape[-1] != 128:
        raise ValueError("the warpdrive KDA backend requires K=V=128")


def chunk_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    value: torch.Tensor,
    gate: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None = None,
    *,
    cu_seqlens: torch.Tensor | None = None,
    scale: float | None = None,
    output_final_state: bool = False,
    fastmath: bool = True,
    split_backward: bool = False,
    split_forward: bool = False,
    intra_chunk_dtypes: str,
    batch_invariant: bool,
    exact_recompute: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run the optional warpdrive implementation behind the shared ``chunk_kda`` contract.

    ``exact_recompute=None`` (the option omitted) infers it from grad mode (``KernelOptions``).
    """
    scale = resolve_scale(scale, q.shape[-1])
    if split_backward and (initial_state is not None or output_final_state):
        raise ValueError("split_backward currently requires a no-state call")
    if split_forward and (initial_state is not None or output_final_state):
        raise ValueError("split_forward currently requires a no-state call")
    if not torch.compiler.is_compiling():
        validate_warpdrive_available(q)
    validate_warpdrive_constraints(q, value)

    # Inferred while tracing under torch.compile; inference and no_grad keep the shared prep.
    differentiated = tracks_grad((q, k, value, gate, beta, initial_state))
    if exact_recompute is None:
        exact_recompute = differentiated
    output_dtype, output_shape = q.dtype, value.shape
    q, k, value, gate, beta = cast_to_kernel_dtypes(q, k, value, gate, beta)
    # Dense batches with tokens have no empty sequences, so the final state needs no seeding.
    nonempty = cu_seqlens is None and q.shape[1] > 0
    if cu_seqlens is None:
        cu_seqlens, q, k, value, gate, beta = pack_dense_batch(q, k, value, gate, beta)
    if initial_state is not None:
        initial_state = initial_state.float()
        if initial_state.stride(-1) != 1:
            initial_state = initial_state.contiguous()
    result = ChunkKdaWarpdrive.apply(
        q,
        k,
        value,
        gate,
        beta,
        initial_state,
        cu_seqlens,
        scale,
        split_backward,
        split_forward,
        output_final_state,
        fastmath,
        intra_chunk_dtypes,
        nonempty,
        batch_invariant,
        exact_recompute,
        differentiated,
    )
    output, final_state = result if output_final_state else (result, None)
    return output.reshape(output_shape).to(output_dtype), final_state


def paged_chunk_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    value: torch.Tensor,
    gate: torch.Tensor,
    beta: torch.Tensor,
    state_cache: torch.Tensor,
    state_indices: torch.Tensor,
    *,
    cu_seqlens: torch.Tensor | None,
    has_initial_state: torch.Tensor | None,
    scale: float,
    replay_state: ReplayState | None = None,
    state_checkpoints: StateCheckpoints | None = None,
    intra_chunk_dtypes: str,
    batch_invariant: bool,
    out: torch.Tensor | None = None,
    transforms: InputTransforms = NO_TRANSFORMS,
) -> torch.Tensor:
    """Advance selected state-cache slots with the warpdrive KDA kernels, optionally through
    replay-backed decode and prefill; ``batch_invariant`` pins the plans of both. A replay
    copies its output into ``out`` and takes no ``transforms``."""
    require_inference_only(
        (q, k, value, gate, beta, state_cache, *(replay_state or ())),
        "paged_chunk_kda is inference-only; call under torch.no_grad() or torch.inference_mode()",
    )
    if not torch.compiler.is_compiling():
        validate_warpdrive_available(q)
    validate_warpdrive_constraints(q, value)
    options = {"intra_chunk_dtypes": intra_chunk_dtypes, "batch_invariant": batch_invariant}
    paged_forward = partial(_paged_chunk_state_forward, scale=scale, **options)
    if replay_state is None:
        return paged_forward(
            q,
            k,
            value,
            gate,
            beta,
            state_cache,
            state_indices,
            cu_seqlens=cu_seqlens,
            has_initial_state=has_initial_state,
            state_checkpoints=state_checkpoints,
            out=out,
            transforms=transforms,
        )
    output = replay_paged_chunk_forward(
        q,
        k,
        value,
        gate,
        beta,
        state_cache,
        state_indices,
        replay_state,
        cu_seqlens=cu_seqlens,
        has_initial_state=has_initial_state,
        chunk_forward=partial(chunk_forward, scale=scale, **options),
        paged_forward=paged_forward,
        state_checkpoints=state_checkpoints,
    )
    return output if out is None else out.copy_(output)


def _cast_paged_operands(q, k, value, gate, beta, transforms: InputTransforms) -> tuple[torch.Tensor, ...]:
    """``cast_to_kernel_dtypes``, except that the kernels also read a raw gate or beta logits in the
    Q/K/V dtype."""
    dtype = kernel_dtype(q, k, value)
    raw = (dtype, torch.float32)
    keep_gate = transforms.gate_transform is not None and gate.dtype in raw
    keep_beta = transforms.beta_sigmoid and beta.dtype in raw
    return (
        *(tensor.to(dtype) for tensor in (q, k, value)),
        gate if keep_gate else gate.float(),
        beta if keep_beta else beta.float(),
    )


def _paged_chunk_state_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    value: torch.Tensor,
    gate: torch.Tensor,
    beta: torch.Tensor,
    state_cache: torch.Tensor,
    state_indices: torch.Tensor,
    *,
    cu_seqlens: torch.Tensor | None,
    has_initial_state: torch.Tensor | None,
    scale: float,
    intra_chunk_dtypes: str,
    batch_invariant: bool,
    state_checkpoints: StateCheckpoints | None = None,
    out: torch.Tensor | None = None,
    transforms: InputTransforms = NO_TRANSFORMS,
) -> torch.Tensor:
    """Advance selected state-cache slots with the paged warpdrive KDA forward; the kernels write
    ``out`` unless it needs a cast or the dense batch is packed."""
    output_dtype, output_shape = q.dtype, value.shape
    q, k, value, gate, beta = _cast_paged_operands(q, k, value, gate, beta, transforms)
    if cu_seqlens is None:
        cu_seqlens, q, k, value, gate, beta = pack_dense_batch(q, k, value, gate, beta)
    direct = out is not None and out.dtype == q.dtype and out.shape == value.shape
    output = out if direct else _empty_like_token_operand(value)
    chunk_warpdrive_packed_fwd_paged_op(
        q,
        k,
        value,
        gate,
        beta,
        state_cache,
        state_indices,
        has_initial_state,
        cu_seqlens,
        scale,
        output,
        intra_chunk_dtypes,
        batch_invariant,
        *state_checkpoint_op_args(state_checkpoints),
        *transforms,
    )
    if out is None:
        return output.reshape(output_shape).to(output_dtype)
    return out if direct else out.copy_(output.reshape(output_shape))


# NOTE [Paged fast path]
# An inference engine repeats one paged call layout in every KDA layer of a step. The first call of
# a layout takes the validated path; when the warpdrive operator used its operands as given (no
# cast, copy or dense-batch packing), the layout is remembered and later calls skip validation,
# the registered operator and the launch checks to replay a driver ``PagedForward``. The key holds
# everything that validation reads: each tensor's shape, strides, dtype, device and base
# alignment, the options with their types and the active device, so a hit cannot admit an input the
# validated path rejects. Other layouts are remembered as None. Only aliasing depends on addresses:
# a hit whose pool shares a storage with an input takes the validated path. Scratch belongs to one
# thread's stream: each keeps the launches of its last _LAUNCHES_PER_STREAM layouts, and CUDA graph
# capture allocates its own. Launches hold their compiled bundles past jit_cache's cache_clear();
# clear_paged_layouts() drops them. Grad mode, compilation, dispatch modes, tensor subclasses and
# empty tensors take the validated path.
_MAX_LAYOUTS = 256
_LAUNCHES_PER_STREAM = 2
_LAYOUTS: dict = {}


class _ThreadLaunches(threading.local):
    def __init__(self) -> None:
        self.by_stream: dict[int, dict] = {}


_THREAD_LAUNCHES = _ThreadLaunches()


class _PagedLayout(NamedTuple):
    launch: type
    scale: float
    intra_chunk_dtypes: str
    batch_invariant: bool
    output_shape: torch.Size
    output_stride: tuple[int, ...]


def _tensor_layout(tensor: torch.Tensor | None):
    if tensor is None:
        return None
    return tensor.shape, tensor.stride(), tensor.dtype, tensor.get_device(), tensor.data_ptr() % 128


def _storage(tensor: torch.Tensor) -> int:
    """The address of the storage ``tensor`` views; ``torch._C._overlaps`` compares within one."""
    return tensor.data_ptr() - tensor.storage_offset() * tensor.element_size()


def paged_layout_key(
    q,
    k,
    value,
    gate,
    beta,
    state_cache,
    state_indices,
    cu_seqlens,
    has_initial_state,
    kernel_options,
    replay_state,
    state_checkpoints,
    out,
    transforms: InputTransforms,
):
    """The NOTE [Paged fast path] key of an eligible call, else None."""
    if (
        replay_state is not None
        or cu_seqlens is None
        or not q.is_cuda
        or torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or torch._C._len_torch_dispatch_stack()
        or torch._C._is_torch_function_mode_enabled()
        or q.get_device() != torch.cuda.current_device()
        or (state_checkpoints is not None and type(state_checkpoints) is not StateCheckpoints)
    ):
        return None
    tensors = (
        q,
        k,
        value,
        gate,
        beta,
        state_cache,
        state_indices,
        cu_seqlens,
        has_initial_state,
        out,
        transforms.A_log,
        transforms.dt_bias,
        *(state_checkpoints or ()),
    )
    # An empty view's data pointer does not identify its storage (``_storage``).
    if any(type(tensor) is not torch.Tensor or not tensor.numel() for tensor in tensors if tensor is not None):
        return None
    if kernel_options is not None and type(kernel_options) is not dict:
        return None
    # Validation rejects integer flags, which hash like booleans.
    options = None if kernel_options is None else tuple((n, type(v), v) for n, v in kernel_options.items())
    scalars = tuple((type(v), v) for v in (transforms.gate_transform, *transforms[3:]))
    try:
        hash((options, scalars))
    except TypeError:
        return None
    return options, scalars, state_checkpoints is None, *map(_tensor_layout, tensors)


def remember_paged_layout(
    key,
    q: torch.Tensor,
    k: torch.Tensor,
    value: torch.Tensor,
    gate: torch.Tensor,
    beta: torch.Tensor,
    state_cache: torch.Tensor,
    state_indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
    has_initial_state: torch.Tensor | None,
    state_checkpoints: StateCheckpoints | None,
    out: torch.Tensor | None,
    transforms: InputTransforms,
    *,
    scale: float,
    intra_chunk_dtypes: str,
    batch_invariant: bool,
) -> None:
    """Remember the layout of a validated warpdrive call, as None unless it used its operands as
    given."""
    if key is None or key in _LAYOUTS:
        return
    from attn_gym.linear._delta_rule.warpdrive.drivers.kda import PagedForward

    if len(_LAYOUTS) >= _MAX_LAYOUTS:
        del _LAYOUTS[next(iter(_LAYOUTS))]
    operands = (q, k, value, gate, beta, cu_seqlens)
    kernel_operands = _normalize_operands(*_cast_paged_operands(q, k, value, gate, beta, transforms), cu_seqlens)
    copied = any(a is not b or a.data_ptr() % 16 for a, b in zip(operands, kernel_operands))
    if copied or (out is not None and not tensor_supports_tma(out)):
        _LAYOUTS[key] = None
        return
    output = torch.empty_like(value[0], device="meta")
    _LAYOUTS[key] = _PagedLayout(
        PagedForward, scale, intra_chunk_dtypes, batch_invariant, output.shape, output.stride()
    )


def paged_fast_path(
    key,
    q: torch.Tensor,
    k: torch.Tensor,
    value: torch.Tensor,
    gate: torch.Tensor,
    beta: torch.Tensor,
    state_cache: torch.Tensor,
    state_indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
    has_initial_state: torch.Tensor | None,
    state_checkpoints: StateCheckpoints | None,
    out: torch.Tensor | None,
    transforms: InputTransforms,
) -> torch.Tensor | None:
    """Replay a remembered layout (NOTE [Paged fast path]); None takes the validated path."""
    layout = _LAYOUTS.get(key)
    if layout is None:
        return None
    read_only = (q, k, value, gate, beta, cu_seqlens, state_indices, has_initial_state, *transforms[1:3])
    storages = {_storage(tensor) for tensor in read_only if tensor is not None}
    if _storage(state_cache) in storages or (
        out is not None
        and _storage(out) in storages | {_storage(tensor) for tensor in (state_cache, *(state_checkpoints or ()))}
    ):
        return None
    operands = (q[0], k[0], value[0], gate[0], beta[0])
    if out is None:
        output = torch.empty_strided(layout.output_shape, layout.output_stride, dtype=q.dtype, device=q.device)
    else:
        output = out[0]
    has_initial_state = None if has_initial_state is None else has_initial_state.view(torch.uint8)
    args = (*operands, output, cu_seqlens, state_cache, state_indices, has_initial_state, state_checkpoints)
    # Capture allocates the graph's own scratch.
    capturing = torch.cuda.is_current_stream_capturing()
    stream = torch._C._cuda_getCurrentRawStream(q.get_device())
    launches = {} if capturing else _THREAD_LAUNCHES.by_stream.setdefault(stream, {})
    launch = launches.get(key)
    kernel_kwargs = transforms.kernel_kwargs()
    if launch is None:
        if len(launches) >= _LAUNCHES_PER_STREAM:
            del launches[next(iter(launches))]
        launch = launches[key] = layout.launch(
            *args,
            intra_chunk_dtypes=layout.intra_chunk_dtypes,
            fastmath=True,
            batch_invariant=layout.batch_invariant,
            **kernel_kwargs,
        )
    launch(*args, layout.scale, kernel_kwargs["bounded_gate"])
    return output.unsqueeze(0) if out is None else out


def clear_paged_layouts() -> None:
    """Forget every remembered layout and this thread's launch scratch."""
    _LAYOUTS.clear()
    _THREAD_LAUNCHES.by_stream.clear()


__all__ = ["chunk_forward", "paged_chunk_forward"]
