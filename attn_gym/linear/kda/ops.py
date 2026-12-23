"""Torch-only private operator contracts for fused KDA backends.

Schemas, fake implementations, and dispatch registrations live here so they
exist before graph capture. CUDA implementations import their optional backend
only when the dispatcher executes the operator.
"""

from __future__ import annotations

import importlib

import torch

from attn_gym.linear._delta_rule.chunk_schedule import ScheduleRequest
from attn_gym.linear._delta_rule.constants import DEFAULT_CHUNK_SIZE as _CHUNK_SIZE
from attn_gym.linear._delta_rule.recurrent_ops import (
    recurrent_fwd_fake,
    recurrent_fwd_no_state_fake,
    recurrent_fwd_paged_fake,
)
from attn_gym.linear._delta_rule.validation import require_inference_only, unpack_spec_decode, validate_decode_op
from attn_gym.linear._lazy import register_lazy_cuda_impls
from attn_gym.linear.kda.validation import validate_persistent_schedule
from attn_gym.linear.types import SpecDecodeCheckpoints

# Fixed-arity schema pairs avoid optional outputs on hot paths. ``fastmath`` is the trailing
# defaulted argument so positional callers of the original schema keep working.
_CHUNK_FWD_ARGS = (
    "(Tensor q, Tensor k, Tensor v, Tensor cumulative_gate, Tensor beta, Tensor? initial_state,"
    " float scale, bool autotune, str schedule, bool fastmath=False)"
)
torch.library.define(
    "attn_gym::kda_chunk_fwd",
    f"{_CHUNK_FWD_ARGS} -> (Tensor, Tensor, Tensor)",
)
torch.library.define(
    "attn_gym::kda_chunk_fwd_with_state",
    f"{_CHUNK_FWD_ARGS} -> (Tensor, Tensor, Tensor, Tensor)",
)

_CHUNK_RAGGED_FWD_ARGS = (
    "(Tensor q, Tensor k, Tensor v, Tensor cumulative_gate, Tensor beta, "
    "Tensor? initial_state, Tensor cu_seqlens, Tensor chunk_offsets, float scale, "
    "bool autotune, str schedule, bool fastmath=False)"
)
torch.library.define(
    "attn_gym::kda_chunk_fwd_ragged",
    f"{_CHUNK_RAGGED_FWD_ARGS} -> (Tensor, Tensor, Tensor)",
)
torch.library.define(
    "attn_gym::kda_chunk_fwd_ragged_with_state",
    f"{_CHUNK_RAGGED_FWD_ARGS} -> (Tensor, Tensor, Tensor, Tensor)",
)
torch.library.define(
    "attn_gym::kda_chunk_fwd_ragged_paged",
    "(Tensor q, Tensor k, Tensor v, Tensor cumulative_gate, Tensor beta, "
    "Tensor(a!) state_cache, Tensor state_indices, Tensor? has_initial_state, "
    "Tensor cu_seqlens, "
    "Tensor chunk_offsets, bool autotune, str schedule, "
    "Tensor(b!)? checkpoint_states=None, Tensor? checkpoint_positions=None, "
    "Tensor? checkpoint_slots=None, bool commit_boundary=False) -> Tensor",
)

_CHUNK_BWD_ARGS = (
    "(Tensor q, Tensor k, Tensor v, Tensor cumulative_gate, Tensor beta, Tensor Aqk, "
    "Tensor Akk, Tensor? cu_seqlens, Tensor? chunk_offsets, Tensor? d_output, "
    "Tensor? d_final_state, {initial_state}, float scale, bool fastmath, bool autotune, "
    "str schedule)"
)
torch.library.define(
    "attn_gym::kda_chunk_bwd",
    _CHUNK_BWD_ARGS.format(initial_state="Tensor? initial_state") + " -> (Tensor, Tensor, Tensor, Tensor, Tensor)",
)
torch.library.define(
    "attn_gym::kda_chunk_bwd_with_state_grad",
    _CHUNK_BWD_ARGS.format(initial_state="Tensor initial_state")
    + " -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)",
)

_RECURRENT_FWD_ARGS = (
    "(Tensor q, Tensor k, Tensor v, Tensor gate, Tensor beta,"
    " Tensor? initial_state, Tensor? cu_seqlens, float scale, bool autotune,"
    " bool batch_invariant)"
)
torch.library.define("attn_gym::kda_recurrent_fwd", _RECURRENT_FWD_ARGS + " -> (Tensor, Tensor)")
torch.library.define("attn_gym::kda_recurrent_fwd_no_state", _RECURRENT_FWD_ARGS + " -> Tensor")
# Separate schema: the paged variant advances the state pool in place, so the final state
# is not an output and the alias annotation has to declare the mutation.
torch.library.define(
    "attn_gym::kda_recurrent_fwd_paged",
    "(Tensor q, Tensor k, Tensor v, Tensor gate, Tensor beta, Tensor(a!) state_cache,"
    " Tensor state_indices, Tensor? has_initial_state, Tensor? cu_seqlens, float scale,"
    " bool batch_invariant) -> Tensor",
)
torch.library.define(
    "attn_gym::kda_recurrent_decode_v2",
    "(Tensor packed_qkv, Tensor raw_gate, Tensor raw_beta, Tensor A_log, Tensor dt_bias,"
    " Tensor(a!) state_cache, Tensor state_indices, Tensor? has_initial_state, Tensor(b!) out,"
    ' float lower_bound, bool use_lower_bound, float scale, bool batch_invariant=False, str backend="auto",'
    " Tensor? cu_seqlens=None, Tensor? checkpoint_slots=None) -> ()",
)

_DELTA_H_ARGS = (
    "(Tensor k, Tensor w, Tensor u, Tensor gk, Tensor? initial_state, "
    "Tensor? cu_seqlens, Tensor? chunk_offsets, SymInt capacity, bool fastmath=True)"
)
torch.library.define(
    "attn_gym::kda_delta_h",
    f"{_DELTA_H_ARGS} -> (Tensor, Tensor)",
)
torch.library.define(
    "attn_gym::kda_delta_h_with_state",
    f"{_DELTA_H_ARGS} -> (Tensor, Tensor, Tensor)",
)
torch.library.define(
    "attn_gym::kda_delta_h_paged",
    "(Tensor k, Tensor w, Tensor u, Tensor gk, Tensor(a!) state_cache, "
    "Tensor state_indices, Tensor? has_initial_state, Tensor? cu_seqlens, "
    "Tensor? chunk_offsets, "
    "SymInt capacity, bool fastmath=True, "
    "Tensor(b!)? checkpoint_states=None, Tensor? checkpoint_positions=None, "
    "Tensor? checkpoint_slots=None, bool commit_boundary=False) -> (Tensor, Tensor)",
)


def _chunk_backend():
    try:
        return importlib.import_module("attn_gym.linear.kda.impl.chunk")
    except ImportError as error:
        raise ImportError("chunk_kda(impl='fused') requires CUDA with Triton support") from error


def _recurrent_backend():
    try:
        return importlib.import_module("attn_gym.linear.kda.fwd.triton.recurrent")
    except ImportError as error:
        raise ImportError("recurrent_kda(impl='fused') requires CUDA with Triton support") from error


def _delta_h_backend():
    try:
        return importlib.import_module("attn_gym.linear.kda.fwd.triton.chunk_delta_h")
    except ImportError as error:
        raise ImportError("chunk_kda(impl='fused') requires CUDA with Triton support") from error


register_lazy_cuda_impls(
    _chunk_backend,
    {
        "kda_chunk_fwd": "_chunk_kda_fwd_cuda",
        "kda_chunk_fwd_with_state": "_chunk_kda_fwd_with_state_cuda",
        "kda_chunk_fwd_ragged": "_chunk_kda_fwd_ragged_cuda",
        "kda_chunk_fwd_ragged_with_state": "_chunk_kda_fwd_ragged_with_state_cuda",
        "kda_chunk_fwd_ragged_paged": "_chunk_kda_fwd_ragged_paged_cuda",
        "kda_chunk_bwd": "_chunk_kda_bwd_cuda",
        "kda_chunk_bwd_with_state_grad": "_chunk_kda_bwd_with_state_grad_cuda",
    },
)
register_lazy_cuda_impls(
    _recurrent_backend,
    {
        "kda_recurrent_fwd": "_kda_recurrent_fwd_cuda",
        "kda_recurrent_fwd_no_state": "_kda_recurrent_fwd_no_state_cuda",
        "kda_recurrent_fwd_paged": "_kda_recurrent_fwd_paged_cuda",
    },
)
register_lazy_cuda_impls(
    lambda: importlib.import_module("attn_gym.linear.kda.impl.decode"),
    {"kda_recurrent_decode_v2": "decode_cuda"},
)
register_lazy_cuda_impls(
    _delta_h_backend,
    {
        "kda_delta_h": "_delta_h_cuda",
        "kda_delta_h_with_state": "_delta_h_with_state_cuda",
        "kda_delta_h_paged": "_delta_h_paged_cuda",
    },
)


def _chunk_fwd_fake_common(q: torch.Tensor, v: torch.Tensor):
    factor_shape = (q.shape[0], q.shape[1], q.shape[2], _CHUNK_SIZE)
    return v.new_empty(v.shape), q.new_empty(factor_shape), q.new_empty(factor_shape)


@torch.library.register_fake("attn_gym::kda_chunk_fwd")
def _chunk_fwd_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cumulative_gate: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None,
    scale: float,
    autotune: bool,
    schedule: str,
    fastmath: bool = False,
):
    del k, cumulative_gate, beta, initial_state, scale, autotune, schedule, fastmath
    return _chunk_fwd_fake_common(q, v)


@torch.library.register_fake("attn_gym::kda_chunk_fwd_with_state")
def _chunk_fwd_with_state_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cumulative_gate: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None,
    scale: float,
    autotune: bool,
    schedule: str,
    fastmath: bool = False,
):
    del k, cumulative_gate, beta, initial_state, scale, autotune, schedule, fastmath
    output, aqk, akk = _chunk_fwd_fake_common(q, v)
    state = q.new_empty(
        (q.shape[0], q.shape[2], v.shape[-1], q.shape[3]),
        dtype=torch.float32,
    )
    return output, state, aqk, akk


@torch.library.register_fake("attn_gym::kda_chunk_fwd_ragged")
def _chunk_fwd_ragged_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cumulative_gate: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None,
    cu_seqlens: torch.Tensor,
    chunk_offsets: torch.Tensor,
    scale: float,
    autotune: bool,
    schedule: str,
    fastmath: bool = False,
):
    del (
        k,
        cumulative_gate,
        beta,
        initial_state,
        cu_seqlens,
        chunk_offsets,
        scale,
        autotune,
        schedule,
        fastmath,
    )
    return _chunk_fwd_fake_common(q, v)


@torch.library.register_fake("attn_gym::kda_chunk_fwd_ragged_with_state")
def _chunk_fwd_ragged_with_state_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cumulative_gate: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None,
    cu_seqlens: torch.Tensor,
    chunk_offsets: torch.Tensor,
    scale: float,
    autotune: bool,
    schedule: str,
    fastmath: bool = False,
):
    del k, cumulative_gate, beta, initial_state, chunk_offsets, scale, autotune, schedule
    del fastmath
    output, aqk, akk = _chunk_fwd_fake_common(q, v)
    state = q.new_empty(
        (cu_seqlens.shape[0] - 1, q.shape[2], v.shape[-1], q.shape[3]),
        dtype=torch.float32,
    )
    return output, state, aqk, akk


@torch.library.register_fake("attn_gym::kda_chunk_fwd_ragged_paged")
def _chunk_fwd_ragged_paged_fake(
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
    autotune: bool,
    schedule: str,
    checkpoint_states: torch.Tensor | None = None,
    checkpoint_positions: torch.Tensor | None = None,
    checkpoint_slots: torch.Tensor | None = None,
    commit_boundary: bool = False,
) -> torch.Tensor:
    del (
        k,
        cumulative_gate,
        beta,
        state_cache,
        state_indices,
        has_initial_state,
        cu_seqlens,
        chunk_offsets,
        autotune,
    )
    validate_persistent_schedule(q.device, ScheduleRequest(schedule))
    return v.new_empty(v.shape, dtype=q.dtype)


def _chunk_bwd_fake_common(q, k, v, cumulative_gate, beta):
    return (
        q.new_empty(q.shape),
        k.new_empty(k.shape),
        v.new_empty(v.shape),
        cumulative_gate.new_empty(cumulative_gate.shape),
        beta.new_empty(beta.shape),
    )


@torch.library.register_fake("attn_gym::kda_chunk_bwd")
def _chunk_bwd_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cumulative_gate: torch.Tensor,
    beta: torch.Tensor,
    aqk: torch.Tensor,
    akk: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    chunk_offsets: torch.Tensor | None,
    d_output: torch.Tensor | None,
    d_final_state: torch.Tensor | None,
    initial_state: torch.Tensor | None,
    scale: float,
    fastmath: bool,
    autotune: bool,
    schedule: str,
):
    del aqk, akk, cu_seqlens, chunk_offsets, d_output, d_final_state, initial_state
    del scale, fastmath, autotune, schedule
    return _chunk_bwd_fake_common(q, k, v, cumulative_gate, beta)


@torch.library.register_fake("attn_gym::kda_chunk_bwd_with_state_grad")
def _chunk_bwd_with_state_grad_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cumulative_gate: torch.Tensor,
    beta: torch.Tensor,
    aqk: torch.Tensor,
    akk: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    chunk_offsets: torch.Tensor | None,
    d_output: torch.Tensor | None,
    d_final_state: torch.Tensor | None,
    initial_state: torch.Tensor,
    scale: float,
    fastmath: bool,
    autotune: bool,
    schedule: str,
):
    del (
        aqk,
        akk,
        cu_seqlens,
        chunk_offsets,
        d_output,
        d_final_state,
        scale,
        fastmath,
        autotune,
        schedule,
    )
    return (
        *_chunk_bwd_fake_common(q, k, v, cumulative_gate, beta),
        initial_state.new_empty(initial_state.shape, dtype=torch.float32),
    )


torch.library.register_fake("attn_gym::kda_recurrent_fwd", recurrent_fwd_fake)
torch.library.register_fake("attn_gym::kda_recurrent_fwd_no_state", recurrent_fwd_no_state_fake)
torch.library.register_fake("attn_gym::kda_recurrent_fwd_paged", recurrent_fwd_paged_fake)


@torch.library.register_fake("attn_gym::kda_recurrent_decode_v2")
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
    lower_bound: float,
    use_lower_bound: bool,
    scale: float,
    batch_invariant: bool = False,
    backend: str = "auto",
    cu_seqlens: torch.Tensor | None = None,
    checkpoint_slots: torch.Tensor | None = None,
) -> None:
    """Validate operands and options while tracing; the op returns nothing and mutates preallocated buffers."""
    del batch_invariant
    validate_decode_op(
        packed_qkv,
        raw_gate,
        raw_beta,
        A_log,
        dt_bias,
        state_cache,
        state_indices,
        has_initial_state,
        out,
        scalar_gate=False,
        use_lower_bound=use_lower_bound,
        lower_bound=lower_bound,
        scale=scale,
        backend=backend,
        cu_seqlens=cu_seqlens,
        checkpoint_slots=checkpoint_slots,
        op_name="recurrent_kda_decode",
    )


def _delta_h_fake_common(k: torch.Tensor, u: torch.Tensor, capacity: int) -> tuple[torch.Tensor, torch.Tensor]:
    h = k.new_empty(k.shape[0], capacity, k.shape[2], k.shape[3], u.shape[-1])
    return h, u.new_empty(u.shape)


@torch.library.register_fake("attn_gym::kda_delta_h")
def _delta_h_fake(
    k: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    gk: torch.Tensor,
    initial_state: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    chunk_offsets: torch.Tensor | None,
    capacity: int,
    fastmath: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    del w, gk, initial_state, cu_seqlens, chunk_offsets, fastmath
    return _delta_h_fake_common(k, u, capacity)


@torch.library.register_fake("attn_gym::kda_delta_h_with_state")
def _delta_h_with_state_fake(
    k: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    gk: torch.Tensor,
    initial_state: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    chunk_offsets: torch.Tensor | None,
    capacity: int,
    fastmath: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del w, gk, initial_state, chunk_offsets, fastmath
    h, v_new = _delta_h_fake_common(k, u, capacity)
    state_batch = k.shape[0] if cu_seqlens is None else cu_seqlens.shape[0] - 1
    final_state = k.new_empty((state_batch, k.shape[2], u.shape[-1], k.shape[3]), dtype=torch.float32)
    return h, v_new, final_state


@torch.library.register_fake("attn_gym::kda_delta_h_paged")
def _delta_h_paged_fake(
    k: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    gk: torch.Tensor,
    state_cache: torch.Tensor,
    state_indices: torch.Tensor,
    has_initial_state: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    chunk_offsets: torch.Tensor | None,
    capacity: int,
    fastmath: bool = True,
    checkpoint_states: torch.Tensor | None = None,
    checkpoint_positions: torch.Tensor | None = None,
    checkpoint_slots: torch.Tensor | None = None,
    commit_boundary: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    del w, gk, state_cache, state_indices, has_initial_state, cu_seqlens, chunk_offsets
    del fastmath
    return _delta_h_fake_common(k, u, capacity)


chunk_fwd_op = torch.ops.attn_gym.kda_chunk_fwd.default
chunk_fwd_with_state_op = torch.ops.attn_gym.kda_chunk_fwd_with_state.default
chunk_fwd_ragged_op = torch.ops.attn_gym.kda_chunk_fwd_ragged.default
chunk_fwd_ragged_with_state_op = torch.ops.attn_gym.kda_chunk_fwd_ragged_with_state.default
chunk_fwd_ragged_paged_op = torch.ops.attn_gym.kda_chunk_fwd_ragged_paged.default
chunk_bwd_op = torch.ops.attn_gym.kda_chunk_bwd.default
chunk_bwd_with_state_grad_op = torch.ops.attn_gym.kda_chunk_bwd_with_state_grad.default
recurrent_fwd_op = torch.ops.attn_gym.kda_recurrent_fwd.default
recurrent_fwd_no_state_op = torch.ops.attn_gym.kda_recurrent_fwd_no_state.default
recurrent_fwd_paged_op = torch.ops.attn_gym.kda_recurrent_fwd_paged.default
recurrent_decode_op = torch.ops.attn_gym.kda_recurrent_decode_v2.default
delta_h_op = torch.ops.attn_gym.kda_delta_h.default
delta_h_with_state_op = torch.ops.attn_gym.kda_delta_h_with_state.default
delta_h_paged_op = torch.ops.attn_gym.kda_delta_h_paged.default


def recurrent_forward(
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
    state_indices: torch.Tensor | None = None,
    has_initial_state: torch.Tensor | None = None,
    autotune: bool,
    batch_invariant: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Validate and invoke the lazily loaded fused recurrent implementation."""
    if q.shape[-1] > 256:
        raise ValueError(f"recurrent_kda requires K in [1, 256], got {q.shape[-1]}")
    if not q.is_cuda:
        raise ValueError("the fused recurrent scan requires CUDA tensors")
    require_inference_only(
        (q, k, v, gate, beta, initial_state),
        "recurrent_kda is inference-only and has no backward; use chunk_kda for "
        "training or call under torch.no_grad() / torch.inference_mode()",
    )

    q, k, v, beta = (tensor.contiguous() for tensor in (q, k, v, beta))
    # FP32 gate loads measured faster than bf16 in the latency-bound scan loop.
    gate = gate.float().contiguous()
    if state_indices is not None:
        # `.contiguous()` on the pool would copy and silently drop the in-place advance.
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
    lower_bound: float,
    use_lower_bound: bool,
    scale: float,
    batch_invariant: bool,
    backend: str,
) -> torch.Tensor:
    """Run either decode mode through the same mutable operator."""
    if not packed_qkv.is_cuda:
        raise ValueError("recurrent_kda_decode requires CUDA tensors")
    require_inference_only(
        (packed_qkv, raw_gate, raw_beta, A_log, dt_bias, state_cache, out),
        "recurrent_kda_decode is inference-only and has no backward; "
        "call under torch.no_grad() / torch.inference_mode()",
    )
    cu_seqlens, checkpoint_slots = unpack_spec_decode(spec_decode)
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
        lower_bound,
        use_lower_bound,
        scale,
        batch_invariant,
        backend,
        cu_seqlens,
        checkpoint_slots,
    )
    return out


__all__ = [
    "chunk_bwd_op",
    "chunk_bwd_with_state_grad_op",
    "chunk_fwd_op",
    "chunk_fwd_ragged_op",
    "chunk_fwd_ragged_paged_op",
    "chunk_fwd_ragged_with_state_op",
    "chunk_fwd_with_state_op",
    "delta_h_op",
    "delta_h_paged_op",
    "delta_h_with_state_op",
    "recurrent_decode_forward",
    "recurrent_decode_op",
    "recurrent_forward",
    "recurrent_fwd_no_state_op",
    "recurrent_fwd_op",
    "recurrent_fwd_paged_op",
]
