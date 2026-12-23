"""Dense training-capable fused chunk GDN implementation."""

from __future__ import annotations

from typing import NamedTuple

import torch

from attn_gym._backends.arch import get_device_properties
from attn_gym._backends.cute import (
    normalize_compact_tensor,
    normalize_tma_rows,
)
from attn_gym._backends.triton.utils import bounded_launches
from attn_gym._cu_seqlens import validate_packed_offsets
from attn_gym.linear._delta_rule.chunk_schedule import chunk_workspace_elements
from attn_gym.linear._delta_rule.span import zero_state
from attn_gym.linear._delta_rule.state_checkpoints import state_checkpoints_from_op_args
from attn_gym.linear._delta_rule.triton.chunk_scheduler import RaggedChunkMetadata
from attn_gym.linear._delta_rule.validation import validate_chunk_grid_y, validate_paged_state
from attn_gym.linear.gdn.bwd.triton.chunk_gdn_bwd_delta_h import chunk_gdn_bwd_delta_h
from attn_gym.linear.gdn.bwd.triton.chunk_gdn_bwd_wy import chunk_gdn_bwd_wy
from attn_gym.linear.gdn.fwd.triton.chunk_gdn_fwd_intra import (
    chunk_gdn_fwd_intra,
    chunk_gdn_recompute_w_u_qg_kg,
)
from attn_gym.linear.gdn.fwd.triton.chunk_gdn_fwd_output import chunk_gdn_fwd_output
from attn_gym.linear.gdn.fwd.triton.chunk_gdn_fwd_recurrence import (
    chunk_gdn_fwd_recurrence_dense,
    chunk_gdn_fwd_recurrence_packed,
)
from attn_gym.linear.kda.fwd.triton.chunk_delta_h import _run_chunk_recurrence


def validate_supported_device(q: torch.Tensor) -> None:
    """Reject devices older than the Ampere-capable fused implementation."""
    if get_device_properties(q.device).major < 8:
        raise ValueError("fused chunk_gdn requires CUDA capability 8.0 or newer")


def require_fp32(**tensors: torch.Tensor | None) -> None:
    """Require the FP32 gate, beta, and state that the kernels and fakes assume."""
    for name, tensor in tensors.items():
        if tensor is not None and tensor.dtype != torch.float32:
            raise TypeError(f"fused chunk_gdn requires float32 {name}, got {tensor.dtype}")


class ChunkGDNFactors(NamedTuple):
    """Local WY factors shared by context-parallel state summaries and output composition."""

    w: torch.Tensor
    u: torch.Tensor
    kg: torch.Tensor
    inverse: torch.Tensor


def _prepare_chunk_gdn_fwd(
    k: torch.Tensor,
    v: torch.Tensor,
    cumulative_gate: torch.Tensor,
    beta: torch.Tensor,
    metadata: RaggedChunkMetadata | None,
    *,
    autotune: bool,
) -> ChunkGDNFactors:
    """Run the intra-chunk factorization on already normalized inputs."""
    return ChunkGDNFactors(*chunk_gdn_fwd_intra(k, v, cumulative_gate, beta, metadata, autotune=autotune))


def _finish_chunk_gdn_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    factors: ChunkGDNFactors,
    cumulative_gate: torch.Tensor,
    initial_state: torch.Tensor | None,
    metadata: RaggedChunkMetadata | None,
    scale: float,
    store_final_state: bool = True,
    *,
    autotune: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run the state recurrence and output composition from prepared factors.

    The packed path accepts ``initial_state=None`` and ``store_final_state=False``; the dense
    path always takes and returns a state.
    """
    if metadata is None:
        h, v_new, final_state = chunk_gdn_fwd_recurrence_dense(
            factors.kg, factors.w, factors.u, cumulative_gate, initial_state
        )
    else:
        h, v_new, final_state = chunk_gdn_fwd_recurrence_packed(
            factors.kg,
            factors.w,
            factors.u,
            cumulative_gate,
            initial_state,
            metadata,
            store_final_state=store_final_state,
        )
    output = chunk_gdn_fwd_output(q, k, v_new, h, cumulative_gate, scale, metadata, autotune=autotune)
    return output, final_state


def chunk_gdn_fwd_dense(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cumulative_gate: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None,
    scale: float,
    autotune: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the dense B=1 BT64 scalar forward and return output, state, and inverse tape."""
    validate_supported_device(q)
    batch, tokens, key_heads, key_dim = q.shape
    value_heads, value_dim = v.shape[2:]
    if batch != 1 or tokens % 64 or (key_dim, value_dim) not in ((64, 64), (128, 128)):
        raise ValueError("dense fused chunk GDN requires B=1, complete BT64 chunks, and K=V in {64, 128}")
    if k.shape != q.shape or v.shape[:2] != q.shape[:2] or value_heads % key_heads:
        raise ValueError("dense fused chunk GDN requires matching Q/K and H % HK == 0")
    if cumulative_gate.shape != v.shape[:3] or beta.shape != v.shape[:3]:
        raise ValueError("cumulative_gate and beta must have shape [B,T,H]")
    require_fp32(cumulative_gate=cumulative_gate, beta=beta, initial_state=initial_state)
    if initial_state is None:
        initial_state = zero_state(q, v, None)
    q, k, v = (normalize_tma_rows(tensor) for tensor in (q, k, v))
    cumulative_gate, beta, initial_state = (
        normalize_compact_tensor(tensor) for tensor in (cumulative_gate, beta, initial_state)
    )

    operands = (q, k, v, cumulative_gate, beta, initial_state)
    with bounded_launches(chunk_workspace_elements(q, v, None), *operands):
        factors = _prepare_chunk_gdn_fwd(k, v, cumulative_gate, beta, None, autotune=autotune)
        output, final_state = _finish_chunk_gdn_fwd(
            q, k, factors, cumulative_gate, initial_state, None, scale, autotune=autotune
        )
    return output, final_state, factors.inverse


def _gdn_chunk_fwd_cuda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cumulative_gate: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None,
    scale: float,
    autotune: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Registered dense forward without a public final-state output."""
    output, _state, inverse = chunk_gdn_fwd_dense(q, k, v, cumulative_gate, beta, initial_state, scale, autotune)
    return output, inverse


def _gdn_chunk_fwd_with_state_cuda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cumulative_gate: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None,
    scale: float,
    autotune: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Registered dense forward with final state and inverse tape."""
    return chunk_gdn_fwd_dense(q, k, v, cumulative_gate, beta, initial_state, scale, autotune)


def chunk_gdn_fwd_packed(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cumulative_gate: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None,
    metadata: RaggedChunkMetadata,
    scale: float,
    autotune: bool,
    store_final_state: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Run fixed-capacity packed scalar forward and return output, state, and inverse tape.

    A missing ``initial_state`` is a zero state that is never materialized; the final state is
    ``None`` when ``store_final_state`` is false.
    """
    validate_supported_device(q)
    batch, _tokens, key_heads, key_dim = q.shape
    value_heads, value_dim = v.shape[2:]
    if batch != 1 or (key_dim, value_dim) not in ((64, 64), (128, 128)):
        raise ValueError("packed fused chunk GDN requires B=1 and K=V in {64, 128}")
    if k.shape != q.shape or v.shape[:2] != q.shape[:2] or value_heads % key_heads:
        raise ValueError("packed fused chunk GDN requires matching Q/K and H % HK == 0")
    require_fp32(cumulative_gate=cumulative_gate, beta=beta, initial_state=initial_state)
    q, k, v = (normalize_tma_rows(tensor) for tensor in (q, k, v))
    cumulative_gate, beta = (normalize_compact_tensor(tensor) for tensor in (cumulative_gate, beta))
    if initial_state is not None:
        initial_state = normalize_compact_tensor(initial_state)

    operands = (q, k, v, cumulative_gate, beta, initial_state)
    with bounded_launches(chunk_workspace_elements(q, v, metadata), *operands):
        factors = _prepare_chunk_gdn_fwd(k, v, cumulative_gate, beta, metadata, autotune=autotune)
        output, final_state = _finish_chunk_gdn_fwd(
            q,
            k,
            factors,
            cumulative_gate,
            initial_state,
            metadata,
            scale,
            store_final_state,
            autotune=autotune,
        )
    return output, final_state, factors.inverse


def _gdn_chunk_fwd_packed_cuda(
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
    """Registered packed forward without a public final-state output."""
    metadata = RaggedChunkMetadata(cu_seqlens, chunk_offsets, capacity, 64)
    output, _state, inverse = chunk_gdn_fwd_packed(
        q,
        k,
        v,
        cumulative_gate,
        beta,
        initial_state,
        metadata,
        scale,
        autotune,
        store_final_state=False,
    )
    return output, inverse


def _gdn_chunk_fwd_packed_with_state_cuda(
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
    """Registered packed forward with final state and inverse tape."""
    metadata = RaggedChunkMetadata(cu_seqlens, chunk_offsets, capacity, 64)
    return chunk_gdn_fwd_packed(q, k, v, cumulative_gate, beta, initial_state, metadata, scale, autotune)


def _gdn_chunk_fwd_packed_paged_cuda(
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
    commit_boundary: bool = False,
) -> torch.Tensor:
    """Run packed scalar GDN while advancing selected cache slots in place.

    ``autotune`` covers only the factor and output kernels; the recurrence that advances
    ``state_cache`` always launches its fixed configuration.
    """
    validate_supported_device(q)
    # The output kernel checks this too, but only after the recurrence has advanced the cache.
    validate_chunk_grid_y(capacity, "chunk_gdn")
    metadata = RaggedChunkMetadata(cu_seqlens, chunk_offsets, capacity, 64)
    batch, _tokens, key_heads, key_dim = q.shape
    value_heads, value_dim = v.shape[2:]
    if batch != 1 or (key_dim, value_dim) not in ((64, 64), (128, 128)):
        raise ValueError("paged fused chunk GDN requires B=1 and K=V in {64, 128}")
    if k.shape != q.shape or v.shape[:2] != q.shape[:2] or value_heads % key_heads:
        raise ValueError("paged fused chunk GDN requires matching Q/K and H % HK == 0")
    if cumulative_gate.shape != v.shape[:3] or beta.shape != v.shape[:3]:
        raise ValueError("cumulative_gate and beta must have shape [B,T,H]")
    require_fp32(cumulative_gate=cumulative_gate, beta=beta)
    paged_state = validate_paged_state(
        q, v, state_cache, cu_seqlens, state_indices, has_initial_state, commit_boundary=commit_boundary
    )
    q, k, v = (normalize_tma_rows(tensor) for tensor in (q, k, v))
    cumulative_gate, beta = (normalize_compact_tensor(tensor) for tensor in (cumulative_gate, beta))

    w, u, restored_k, _inverse = chunk_gdn_fwd_intra(k, v, cumulative_gate, beta, metadata, autotune=autotune)
    h, v_new, final_state = _run_chunk_recurrence(
        restored_k,
        w,
        u,
        cumulative_gate,
        paged_state,
        metadata,
        chunk_size=64,
        output_final_state=False,
        fastmath=True,
        state_checkpoints=state_checkpoints_from_op_args(checkpoint_states, checkpoint_positions, checkpoint_slots),
    )
    assert final_state is None
    return chunk_gdn_fwd_output(q, k, v_new, h, cumulative_gate, scale, metadata, autotune=autotune)


class ChunkGDNBwdPrepared(NamedTuple):
    """Recomputed local tensors shared across the context-parallel backward boundary."""

    w: torch.Tensor
    qg: torch.Tensor | None  # Only staged reverse summaries consume it.
    kg: torch.Tensor
    h: torch.Tensor
    v_new: torch.Tensor


def _prepare_chunk_gdn_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cumulative_gate: torch.Tensor,
    beta: torch.Tensor,
    inverse: torch.Tensor,
    initial_state: torch.Tensor | None,
    metadata: RaggedChunkMetadata | None,
    *,
    store_qg: bool,
    autotune: bool,
) -> ChunkGDNBwdPrepared:
    """Recompute local factors and forward state on normalized inputs."""
    w, u, qg, kg = chunk_gdn_recompute_w_u_qg_kg(
        q, k, v, cumulative_gate, beta, inverse, metadata, store_qg=store_qg, autotune=autotune
    )
    if metadata is None:
        recurrence_state = zero_state(q, v, None) if initial_state is None else initial_state
        h, v_new, _final_state = chunk_gdn_fwd_recurrence_dense(kg, w, u, cumulative_gate, recurrence_state)
    else:
        h, v_new, _final_state = chunk_gdn_fwd_recurrence_packed(
            kg, w, u, cumulative_gate, initial_state, metadata, store_final_state=False
        )
    return ChunkGDNBwdPrepared(w, qg, kg, h, v_new)


def chunk_gdn_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cumulative_gate: torch.Tensor,
    beta: torch.Tensor,
    inverse: torch.Tensor,
    d_output: torch.Tensor,
    d_final_state: torch.Tensor | None,
    initial_state: torch.Tensor | None,
    metadata: RaggedChunkMetadata | None,
    scale: float,
    autotune: bool,
    batch_invariant: bool,
) -> tuple[torch.Tensor, ...]:
    """Differentiate dense or packed fused chunk GDN through one shared protocol."""
    validate_supported_device(q)
    require_fp32(cumulative_gate=cumulative_gate, beta=beta, initial_state=initial_state)
    q, k, v = (normalize_tma_rows(tensor) for tensor in (q, k, v))
    cumulative_gate, beta, inverse, d_output = (
        normalize_compact_tensor(tensor) for tensor in (cumulative_gate, beta, inverse, d_output)
    )
    if d_final_state is not None:
        d_final_state = normalize_compact_tensor(d_final_state)
    if initial_state is not None:
        initial_state = normalize_compact_tensor(initial_state)
    operands = (q, k, v, cumulative_gate, beta, inverse, d_output, d_final_state, initial_state)
    with bounded_launches(chunk_workspace_elements(q, v, metadata), *operands):
        prepared = _prepare_chunk_gdn_bwd(
            q,
            k,
            v,
            cumulative_gate,
            beta,
            inverse,
            initial_state,
            metadata,
            store_qg=False,
            autotune=autotune,
        )
        return _finish_chunk_gdn_bwd(
            *operands,
            metadata,
            prepared,
            scale,
            autotune=autotune,
            batch_invariant=batch_invariant,
        )


def _finish_chunk_gdn_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cumulative_gate: torch.Tensor,
    beta: torch.Tensor,
    inverse: torch.Tensor,
    d_output: torch.Tensor,
    d_final_state: torch.Tensor | None,
    initial_state: torch.Tensor | None,
    metadata: RaggedChunkMetadata | None,
    prepared: ChunkGDNBwdPrepared,
    scale: float,
    *,
    autotune: bool,
    batch_invariant: bool,
) -> tuple[torch.Tensor, ...]:
    """Finish the local gradients from recomputed factors and the exit-state cotangent.

    ``autotune`` selects the kernel configurations by benchmark.
    """
    dh, d_initial_state, dv = chunk_gdn_bwd_delta_h(
        q,
        k,
        prepared.w,
        cumulative_gate,
        d_output,
        d_final_state,
        initial_state,
        metadata,
        scale,
        autotune=autotune,
    )
    dq, dk, dv, d_gate, db = chunk_gdn_bwd_wy(
        q,
        k,
        v,
        prepared.v_new,
        prepared.w,
        cumulative_gate,
        beta,
        inverse,
        prepared.h,
        d_output,
        dh,
        dv,
        metadata,
        scale,
        autotune=autotune,
        batch_invariant=batch_invariant,
    )
    return dq, dk, dv, d_gate, db, d_initial_state


def resolve_backward_metadata(
    q: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    chunk_offsets: torch.Tensor | None,
) -> RaggedChunkMetadata | None:
    """Reconstruct shape-derived packed metadata for the merged backward schemas."""
    if cu_seqlens is None and chunk_offsets is None:
        return None
    if cu_seqlens is None or chunk_offsets is None:
        raise ValueError("cu_seqlens and chunk_offsets must be supplied together")
    device = q.device
    validate_packed_offsets(cu_seqlens, device)
    validate_packed_offsets(chunk_offsets, device, name="chunk_offsets")
    if chunk_offsets.shape != cu_seqlens.shape:
        raise ValueError("packed metadata tensors must have matching [N+1] shapes")
    return RaggedChunkMetadata.from_offsets(cu_seqlens, chunk_offsets, q.shape[1], 64)


def _gdn_chunk_bwd_cuda(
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
    """Registered dense or packed backward without an initial-state gradient output."""
    dq, dk, dv, dg, db, _d_initial_state = chunk_gdn_bwd(
        q,
        k,
        v,
        cumulative_gate,
        beta,
        inverse,
        d_output,
        d_final_state,
        initial_state,
        resolve_backward_metadata(q, cu_seqlens, chunk_offsets),
        scale,
        autotune,
        batch_invariant,
    )
    return dq, dk, dv, dg, db


def _gdn_chunk_bwd_with_state_grad_cuda(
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
    """Registered dense or packed backward preserving the initial-state gradient."""
    return chunk_gdn_bwd(
        q,
        k,
        v,
        cumulative_gate,
        beta,
        inverse,
        d_output,
        d_final_state,
        initial_state,
        resolve_backward_metadata(q, cu_seqlens, chunk_offsets),
        scale,
        autotune,
        batch_invariant,
    )


__all__ = ["chunk_gdn_bwd", "chunk_gdn_fwd_dense", "chunk_gdn_fwd_packed"]
