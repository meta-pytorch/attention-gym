"""Registered operators for fused gated delta rule implementations."""

from __future__ import annotations

import importlib
from functools import partial

import torch

from attn_gym._backends.arch import get_device_properties
from attn_gym._backends.autotune import should_autotune
from attn_gym.linear._delta_rule.chunk_ops import _plain_gate_scan_op
from attn_gym.linear._delta_rule.chunk_schedule import chunk_capacity, prepare_ragged_chunk_metadata
from attn_gym.linear._delta_rule.constants import DEFAULT_CHUNK_SIZE as _CHUNK_SIZE
from attn_gym.linear._delta_rule.recurrent_ops import (
    recurrent_fwd_fake,
    recurrent_fwd_no_state_fake,
    recurrent_fwd_paged_fake,
)
from attn_gym.linear._delta_rule.replay import replay_paged_chunk_forward
from attn_gym.linear._delta_rule.span import pack_dense_batch, requires_packing
from attn_gym.linear._delta_rule.state_checkpoints import state_checkpoint_op_args
from attn_gym.linear._delta_rule.validation import require_inference_only, validate_chunk_grid_y
from attn_gym.linear._lazy import register_lazy_cuda_impls
from attn_gym.linear.types import ReplayState, SpecDecodeCheckpoints, StateCheckpoints

_CHUNK_ARGS = (
    "(Tensor q, Tensor k, Tensor v, Tensor cumulative_gate, Tensor beta, "
    "Tensor? initial_state, float scale, bool autotune)"
)
torch.library.define("attn_gym::gdn_chunk_fwd", _CHUNK_ARGS + " -> (Tensor, Tensor)")
torch.library.define(
    "attn_gym::gdn_chunk_fwd_with_state",
    _CHUNK_ARGS + " -> (Tensor, Tensor, Tensor)",
)
_CHUNK_BWD_ARGS = (
    "(Tensor q, Tensor k, Tensor v, Tensor cumulative_gate, Tensor beta, Tensor inverse, "
    "Tensor d_output, Tensor? d_final_state, Tensor? initial_state, Tensor? cu_seqlens, "
    "Tensor? chunk_offsets, float scale, bool autotune, bool batch_invariant=False)"
)
torch.library.define(
    "attn_gym::gdn_chunk_bwd",
    _CHUNK_BWD_ARGS + " -> (Tensor, Tensor, Tensor, Tensor, Tensor)",
)
torch.library.define(
    "attn_gym::gdn_chunk_bwd_with_state_grad",
    _CHUNK_BWD_ARGS + " -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)",
)
_CHUNK_PACKED_ARGS = (
    "(Tensor q, Tensor k, Tensor v, Tensor cumulative_gate, Tensor beta, "
    "Tensor? initial_state, Tensor cu_seqlens, Tensor chunk_offsets, SymInt capacity, "
    "float scale, bool autotune)"
)
torch.library.define(
    "attn_gym::gdn_chunk_fwd_packed",
    _CHUNK_PACKED_ARGS + " -> (Tensor, Tensor)",
)
torch.library.define(
    "attn_gym::gdn_chunk_fwd_packed_with_state",
    _CHUNK_PACKED_ARGS + " -> (Tensor, Tensor, Tensor)",
)
torch.library.define(
    "attn_gym::gdn_chunk_fwd_packed_paged",
    "(Tensor q, Tensor k, Tensor v, Tensor cumulative_gate, Tensor beta, "
    "Tensor(a!) state_cache, Tensor state_indices, Tensor? has_initial_state, "
    "Tensor cu_seqlens, Tensor chunk_offsets, SymInt capacity, float scale, bool autotune, "
    "Tensor(b!)? checkpoint_states=None, Tensor? checkpoint_positions=None, "
    "Tensor? checkpoint_slots=None) "
    "-> Tensor",
)
_RECURRENT_ARGS = (
    "(Tensor q, Tensor k, Tensor v, Tensor gate, Tensor beta, Tensor? initial_state, "
    "Tensor? cu_seqlens, float scale, bool autotune, bool batch_invariant)"
)
torch.library.define("attn_gym::gdn_recurrent_fwd", _RECURRENT_ARGS + " -> (Tensor, Tensor)")
torch.library.define("attn_gym::gdn_recurrent_fwd_no_state", _RECURRENT_ARGS + " -> Tensor")
torch.library.define(
    "attn_gym::gdn_recurrent_fwd_paged",
    "(Tensor q, Tensor k, Tensor v, Tensor gate, Tensor beta, Tensor(a!) state_cache, "
    "Tensor state_indices, Tensor? has_initial_state, Tensor? cu_seqlens, float scale, "
    "bool batch_invariant, Tensor(b!)? checkpoint_states=None, "
    "Tensor? checkpoint_positions=None, "
    "Tensor? checkpoint_slots=None) -> Tensor",
)
torch.library.define(
    "attn_gym::gdn_recurrent_decode",
    "(Tensor packed_qkv, Tensor raw_gate, Tensor raw_beta, Tensor A_log, Tensor dt_bias,"
    " Tensor(a!) state_cache, Tensor state_indices, Tensor? has_initial_state, Tensor(b!) out,"
    " float scale, bool batch_invariant=False) -> ()",
)
torch.library.define(
    "attn_gym::gdn_recurrent_spec_decode",
    "(Tensor packed_qkv, Tensor raw_gate, Tensor raw_beta, Tensor A_log, Tensor dt_bias,"
    " Tensor(a!) state_cache, Tensor state_indices, Tensor cu_seqlens,"
    " Tensor checkpoint_slots, Tensor(b!) out, float scale, bool batch_invariant=False) -> ()",
)


def _chunk_backend():
    try:
        return importlib.import_module("attn_gym.linear.gdn.impl.chunk")
    except ImportError as error:
        raise ImportError("chunk_gdn(impl='fused') requires CUDA with Triton support") from error


def _recurrent_backend():
    try:
        return importlib.import_module("attn_gym.linear.gdn.impl.fused")
    except ImportError as error:
        raise ImportError("recurrent_gdn(impl='fused') requires CUDA with Triton support") from error


register_lazy_cuda_impls(
    _chunk_backend,
    {
        f"gdn_{op}": f"_gdn_{op}_cuda"
        for op in (
            "chunk_fwd",
            "chunk_fwd_with_state",
            "chunk_bwd",
            "chunk_bwd_with_state_grad",
            "chunk_fwd_packed",
            "chunk_fwd_packed_with_state",
            "chunk_fwd_packed_paged",
        )
    },
)
register_lazy_cuda_impls(
    _recurrent_backend,
    {
        f"gdn_{op}": f"_gdn_{op}_cuda"
        for op in (
            "recurrent_fwd",
            "recurrent_fwd_no_state",
            "recurrent_fwd_paged",
            "recurrent_decode",
            "recurrent_spec_decode",
        )
    },
)


@torch.library.register_fake("attn_gym::gdn_chunk_fwd")
def _chunk_fwd_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cumulative_gate: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None,
    scale: float,
    autotune: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    del k, cumulative_gate, beta, initial_state, scale, autotune
    inverse = q.new_empty(q.shape[0], q.shape[1], v.shape[2], 64)
    # The chunk fakes mirror the kernels' fresh contiguous outputs, not the input strides.
    return v.new_empty(v.shape), inverse


@torch.library.register_fake("attn_gym::gdn_chunk_fwd_with_state")
def _chunk_fwd_with_state_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cumulative_gate: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None,
    scale: float,
    autotune: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    output, inverse = _chunk_fwd_fake(q, k, v, cumulative_gate, beta, initial_state, scale, autotune)
    final_state = q.new_empty(q.shape[0], v.shape[2], v.shape[-1], q.shape[-1], dtype=torch.float32)
    return output, final_state, inverse


@torch.library.register_fake("attn_gym::gdn_chunk_fwd_packed")
def _chunk_fwd_packed_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cumulative_gate: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None,
    cu_seqlens: torch.Tensor,
    chunk_offsets: torch.Tensor,
    capacity: int,
    scale: float,
    autotune: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    del k, cumulative_gate, beta, initial_state, cu_seqlens, chunk_offsets, capacity, scale
    del autotune
    inverse = q.new_empty(q.shape[0], q.shape[1], v.shape[2], 64)
    return v.new_empty(v.shape), inverse


@torch.library.register_fake("attn_gym::gdn_chunk_fwd_packed_with_state")
def _chunk_fwd_packed_with_state_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cumulative_gate: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None,
    cu_seqlens: torch.Tensor,
    chunk_offsets: torch.Tensor,
    capacity: int,
    scale: float,
    autotune: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    output, inverse = _chunk_fwd_packed_fake(
        q,
        k,
        v,
        cumulative_gate,
        beta,
        initial_state,
        cu_seqlens,
        chunk_offsets,
        capacity,
        scale,
        autotune,
    )
    final_state = q.new_empty(
        cu_seqlens.shape[0] - 1,
        v.shape[2],
        v.shape[-1],
        q.shape[-1],
        dtype=torch.float32,
    )
    return output, final_state, inverse


@torch.library.register_fake("attn_gym::gdn_chunk_fwd_packed_paged")
def _chunk_fwd_packed_paged_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cumulative_gate: torch.Tensor,
    beta: torch.Tensor,
    state_cache: torch.Tensor,
    state_indices: torch.Tensor,
    has_initial_state: torch.Tensor | None,
    cu_seqlens: torch.Tensor,
    chunk_offsets: torch.Tensor,
    capacity: int,
    scale: float,
    autotune: bool,
    checkpoint_states: torch.Tensor | None = None,
    checkpoint_positions: torch.Tensor | None = None,
    checkpoint_slots: torch.Tensor | None = None,
) -> torch.Tensor:
    return torch.empty(v.shape, dtype=q.dtype, device=v.device)


@torch.library.register_fake("attn_gym::gdn_chunk_bwd")
def _chunk_bwd_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cumulative_gate: torch.Tensor,
    beta: torch.Tensor,
    inverse: torch.Tensor,
    d_output: torch.Tensor,
    d_final_state: torch.Tensor | None,
    initial_state: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    chunk_offsets: torch.Tensor | None,
    scale: float,
    autotune: bool,
    batch_invariant: bool = False,
) -> tuple[torch.Tensor, ...]:
    del inverse, d_output, d_final_state, initial_state, cu_seqlens, chunk_offsets, scale
    del autotune
    return tuple(tensor.new_empty(tensor.shape) for tensor in (q, k, v, cumulative_gate, beta))


@torch.library.register_fake("attn_gym::gdn_chunk_bwd_with_state_grad")
def _chunk_bwd_with_state_grad_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cumulative_gate: torch.Tensor,
    beta: torch.Tensor,
    inverse: torch.Tensor,
    d_output: torch.Tensor,
    d_final_state: torch.Tensor | None,
    initial_state: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    chunk_offsets: torch.Tensor | None,
    scale: float,
    autotune: bool,
    batch_invariant: bool = False,
) -> tuple[torch.Tensor, ...]:
    outputs = _chunk_bwd_fake(
        q,
        k,
        v,
        cumulative_gate,
        beta,
        inverse,
        d_output,
        d_final_state,
        initial_state,
        cu_seqlens,
        chunk_offsets,
        scale,
        autotune,
        batch_invariant,
    )
    state_batch = q.shape[0] if cu_seqlens is None else cu_seqlens.shape[0] - 1
    d_initial_state = q.new_empty(state_batch, v.shape[2], v.shape[-1], q.shape[-1], dtype=torch.float32)
    return *outputs, d_initial_state


torch.library.register_fake("attn_gym::gdn_recurrent_fwd", recurrent_fwd_fake)
torch.library.register_fake("attn_gym::gdn_recurrent_fwd_no_state", recurrent_fwd_no_state_fake)
torch.library.register_fake("attn_gym::gdn_recurrent_fwd_paged", recurrent_fwd_paged_fake)


@torch.library.register_fake("attn_gym::gdn_recurrent_decode")
def _recurrent_decode_fake(
    packed_qkv: torch.Tensor,
    raw_gate: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state_cache: torch.Tensor,
    state_indices: torch.Tensor,
    has_initial_state: torch.Tensor | None,
    out: torch.Tensor,
    scale: float,
    batch_invariant: bool = False,
) -> None:
    """The decode op returns nothing and mutates preallocated buffers; no metadata to fake."""


@torch.library.register_fake("attn_gym::gdn_recurrent_spec_decode")
def _recurrent_spec_decode_fake(
    packed_qkv: torch.Tensor,
    raw_gate: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state_cache: torch.Tensor,
    state_indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
    checkpoint_slots: torch.Tensor,
    out: torch.Tensor,
    scale: float,
    batch_invariant: bool = False,
) -> None:
    """The speculative op mutates caller-owned state and output buffers."""


chunk_fwd_op = torch.ops.attn_gym.gdn_chunk_fwd.default
chunk_fwd_with_state_op = torch.ops.attn_gym.gdn_chunk_fwd_with_state.default
chunk_bwd_op = torch.ops.attn_gym.gdn_chunk_bwd.default
chunk_bwd_with_state_grad_op = torch.ops.attn_gym.gdn_chunk_bwd_with_state_grad.default
chunk_fwd_packed_op = torch.ops.attn_gym.gdn_chunk_fwd_packed.default
chunk_fwd_packed_with_state_op = torch.ops.attn_gym.gdn_chunk_fwd_packed_with_state.default
chunk_fwd_packed_paged_op = torch.ops.attn_gym.gdn_chunk_fwd_packed_paged.default
recurrent_fwd_op = torch.ops.attn_gym.gdn_recurrent_fwd.default
recurrent_fwd_no_state_op = torch.ops.attn_gym.gdn_recurrent_fwd_no_state.default
recurrent_fwd_paged_op = torch.ops.attn_gym.gdn_recurrent_fwd_paged.default
recurrent_decode_op = torch.ops.attn_gym.gdn_recurrent_decode.default
recurrent_spec_decode_op = torch.ops.attn_gym.gdn_recurrent_spec_decode.default


class _ChunkGDN(torch.autograd.Function):
    """Attach first-order autograd to dense or fixed-capacity packed chunk operators."""

    @staticmethod
    def forward(
        ctx,
        q,
        k,
        v,
        gate,
        beta,
        initial_state,
        cu_seqlens,
        chunk_offsets,
        capacity,
        scale,
        autotune,
        batch_invariant,
        output_final_state,
    ):
        cumulative_gate = _plain_gate_scan_op(gate.unsqueeze(-1), cu_seqlens, chunk_offsets, False).squeeze(-1)
        if cu_seqlens is None:
            args = (q, k, v, cumulative_gate, beta, initial_state, scale, autotune)
            if output_final_state:
                output, final_state, inverse = chunk_fwd_with_state_op(*args)
            else:
                output, inverse = chunk_fwd_op(*args)
        else:
            args = (
                q,
                k,
                v,
                cumulative_gate,
                beta,
                initial_state,
                cu_seqlens,
                chunk_offsets,
                capacity,
                scale,
                autotune,
            )
            if output_final_state:
                output, final_state, inverse = chunk_fwd_packed_with_state_op(*args)
            else:
                output, inverse = chunk_fwd_packed_op(*args)
        ctx.save_for_backward(
            q,
            k,
            v,
            cumulative_gate,
            beta,
            inverse,
            initial_state,
            cu_seqlens,
            chunk_offsets,
        )
        ctx.scale = scale
        ctx.autotune = autotune
        ctx.batch_invariant = batch_invariant
        ctx.set_materialize_grads(False)
        if output_final_state:
            return output, final_state
        return output

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, d_output, d_final_state=None):
        (
            q,
            k,
            v,
            cumulative_gate,
            beta,
            inverse,
            initial_state,
            cu_seqlens,
            chunk_offsets,
        ) = ctx.saved_tensors
        if d_output is None:
            d_output = torch.zeros_like(v)
        args = (
            q,
            k,
            v,
            cumulative_gate,
            beta,
            inverse,
            d_output,
            d_final_state,
            initial_state,
            cu_seqlens,
            chunk_offsets,
            ctx.scale,
            # The mode can change between an eager forward and its backward.
            should_autotune(ctx.autotune),
            ctx.batch_invariant,
        )
        if initial_state is not None:
            dq, dk, dv, d_gate, db, d_initial_state = chunk_bwd_with_state_grad_op(*args)
        else:
            dq, dk, dv, d_gate, db = chunk_bwd_op(*args)
            d_initial_state = None
        return dq, dk, dv, d_gate, db, d_initial_state, None, None, None, None, None, None, None


def _validate_fused_chunk_qkv(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> None:
    """Validate the dtype, device, and dimensions shared by fused chunk paths."""
    if not q.is_cuda:
        raise ValueError("chunk_gdn(impl='fused') requires CUDA tensors")
    if q.dtype not in (torch.float16, torch.bfloat16) or k.dtype != q.dtype or v.dtype != q.dtype:
        raise TypeError("chunk_gdn(impl='fused') requires matching float16 or bfloat16 QKV")
    if (q.shape[-1], v.shape[-1]) not in ((64, 64), (128, 128)):
        raise ValueError("chunk_gdn(impl='fused') requires K=V in {64, 128}")
    # Triton lowers TensorDescriptor accesses to pointer operations before Hopper.
    if not torch.compiler.is_compiling() and get_device_properties(q.device).major < 8:
        raise ValueError("fused chunk GDN requires CUDA capability 8.0 or newer")


def chunk_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gate: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None = None,
    *,
    cu_seqlens: torch.Tensor | None = None,
    scale: float,
    output_final_state: bool = False,
    autotune: bool,
    batch_invariant: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Route dense inputs and invoke the fused scalar chunk forward operator.

    Gate, beta, and the entry state arrive in FP32 (``chunk_gdn`` casts them).
    """
    _validate_fused_chunk_qkv(q, k, v)
    output_shape = v.shape
    batch, tokens = q.shape[:2]
    if cu_seqlens is not None and batch != 1:
        raise ValueError("explicit packed chunk_gdn requires batch size one")
    if cu_seqlens is None and requires_packing(batch, tokens, batch_invariant):
        cu_seqlens, q, k, v, gate, beta = pack_dense_batch(q, k, v, gate, beta)

    metadata = prepare_ragged_chunk_metadata(cu_seqlens, q.shape[1], 64) if cu_seqlens is not None else None
    chunk_offsets = None if metadata is None else metadata.chunk_offsets
    capacity = 0 if metadata is None else metadata.capacity
    result = _ChunkGDN.apply(
        q,
        k,
        v,
        gate,
        beta,
        initial_state,
        cu_seqlens,
        chunk_offsets,
        capacity,
        scale,
        autotune,
        batch_invariant,
        output_final_state,
    )
    if output_final_state:
        output, final_state = result
        return output.reshape(output_shape), final_state
    return result.reshape(output_shape), None


def paged_chunk_forward(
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
    scale: float,
    autotune: bool,
    batch_invariant: bool,
    replay_state: ReplayState | None = None,
    state_checkpoints: StateCheckpoints | None = None,
) -> torch.Tensor:
    """Normalize inputs and advance selected state-cache slots with chunk GDN.

    Gate and beta arrive in FP32 (``paged_chunk_gdn`` casts them).
    """
    _validate_fused_chunk_qkv(q, k, v)
    require_inference_only(
        (q, k, v, gate, beta, state_cache, *(replay_state or ())),
        "paged_chunk_gdn is inference-only; call under torch.no_grad() or torch.inference_mode()",
    )
    if replay_state is None:
        return _paged_chunk_state_forward(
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
            autotune=autotune,
            state_checkpoints=state_checkpoints,
        )

    # Both replay paths run one 64-token row per request. Check that pass before decode
    # appends to the replay cache or prefill advances the state pool in its prefix pass.
    sequences = state_indices.shape[0]
    validate_chunk_grid_y(chunk_capacity(sequences * _CHUNK_SIZE, sequences, _CHUNK_SIZE), "chunk_gdn")
    return replay_paged_chunk_forward(
        q,
        k,
        v,
        gate,
        beta,
        state_cache,
        state_indices,
        replay_state,
        cu_seqlens=cu_seqlens,
        has_initial_state=has_initial_state,
        state_checkpoints=state_checkpoints,
        chunk_forward=partial(
            chunk_forward,
            scale=scale,
            autotune=autotune,
            batch_invariant=batch_invariant,
        ),
        paged_forward=partial(_paged_chunk_state_forward, scale=scale, autotune=autotune),
    )


def _paged_chunk_state_forward(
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
    scale: float,
    autotune: bool,
    state_checkpoints: StateCheckpoints | None = None,
) -> torch.Tensor:
    """Run the state-only paged chunk GDN path."""
    output_shape = v.shape
    if cu_seqlens is None:
        cu_seqlens, q, k, v, gate, beta = pack_dense_batch(q, k, v, gate, beta)

    metadata = prepare_ragged_chunk_metadata(cu_seqlens, q.shape[1], _CHUNK_SIZE)
    cumulative_gate = _plain_gate_scan_op(
        gate.unsqueeze(-1), metadata.cu_seqlens, metadata.chunk_offsets, False
    ).squeeze(-1)
    output = chunk_fwd_packed_paged_op(
        q,
        k,
        v,
        cumulative_gate,
        beta,
        state_cache,
        state_indices,
        has_initial_state,
        metadata.cu_seqlens,
        metadata.chunk_offsets,
        metadata.capacity,
        scale,
        autotune,
        *state_checkpoint_op_args(state_checkpoints),
    )
    return output.reshape(output_shape)


def recurrent_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gate: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None,
    *,
    cu_seqlens: torch.Tensor | None,
    scale: float,
    output_final_state: bool,
    state_indices: torch.Tensor | None,
    has_initial_state: torch.Tensor | None,
    autotune: bool,
    batch_invariant: bool,
    state_checkpoints: StateCheckpoints | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Normalize inputs and invoke the fused recurrent GDN operator."""
    if q.shape[-1] > 256:
        raise ValueError(f"recurrent_gdn requires K in [1, 256], got {q.shape[-1]}")
    if not q.is_cuda:
        raise ValueError("recurrent_gdn(impl='fused') requires CUDA tensors")
    if q.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError("recurrent_gdn(impl='fused') requires float16, bfloat16, or float32 QKV")
    require_inference_only(
        (q, k, v, gate, beta, initial_state),
        "recurrent_gdn(impl='fused') is inference-only and has no backward; "
        "call under torch.no_grad() or torch.inference_mode()",
    )

    q, k, v = (tensor.contiguous() for tensor in (q, k, v))
    gate, beta = (tensor.float().contiguous() for tensor in (gate, beta))
    if state_indices is not None:
        assert initial_state is not None
        return recurrent_fwd_paged_op(
            q,
            k,
            v,
            gate,
            beta,
            initial_state,
            state_indices,
            has_initial_state,
            cu_seqlens,
            scale,
            batch_invariant,
            *state_checkpoint_op_args(state_checkpoints),
        ), None
    if initial_state is not None:
        initial_state = initial_state.contiguous()
    args = (q, k, v, gate, beta, initial_state, cu_seqlens, scale, autotune, batch_invariant)
    if output_final_state:
        return recurrent_fwd_op(*args)
    return recurrent_fwd_no_state_op(*args), None


def recurrent_decode_forward(
    packed_qkv: torch.Tensor,
    raw_gate: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state_cache: torch.Tensor,
    state_indices: torch.Tensor,
    has_initial_state: torch.Tensor | None,
    spec_decode: SpecDecodeCheckpoints | None,
    out: torch.Tensor,
    scale: float,
    batch_invariant: bool,
) -> torch.Tensor:
    """Invoke the lazily loaded fused decode implementation."""
    if not packed_qkv.is_cuda:
        raise ValueError("recurrent_gdn_decode requires CUDA tensors")
    require_inference_only(
        (packed_qkv, raw_gate, raw_beta, A_log, dt_bias, state_cache, out),
        "recurrent_gdn_decode is inference-only and has no backward; "
        "call under torch.no_grad() / torch.inference_mode()",
    )
    if spec_decode is not None:
        recurrent_spec_decode_op(
            packed_qkv,
            raw_gate,
            raw_beta,
            A_log,
            dt_bias,
            state_cache,
            state_indices,
            *spec_decode,
            out,
            scale,
            batch_invariant,
        )
    else:
        recurrent_decode_op(
            packed_qkv,
            raw_gate,
            raw_beta,
            A_log,
            dt_bias,
            state_cache,
            state_indices,
            has_initial_state,
            out,
            scale,
            batch_invariant,
        )
    return out


__all__ = [
    "chunk_bwd_op",
    "chunk_bwd_with_state_grad_op",
    "chunk_forward",
    "chunk_fwd_op",
    "chunk_fwd_packed_op",
    "chunk_fwd_packed_paged_op",
    "chunk_fwd_packed_with_state_op",
    "chunk_fwd_with_state_op",
    "paged_chunk_forward",
    "recurrent_decode_forward",
    "recurrent_decode_op",
    "recurrent_forward",
    "recurrent_fwd_no_state_op",
    "recurrent_fwd_op",
    "recurrent_fwd_paged_op",
    "recurrent_spec_decode_op",
]
