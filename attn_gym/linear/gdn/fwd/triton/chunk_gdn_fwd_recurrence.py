"""Scalar-gate inter-chunk state recurrence.

The dense path keeps its own BT64 kernel; the packed path reuses the KDA recurrence kernel,
which already specializes on a per-head scalar gate.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

from attn_gym._backends.arch import get_device_properties
from attn_gym._backends.triton.utils import launch_addressed, offset_strides, ptr_offset
from attn_gym.linear._delta_rule.triton.chunk_scheduler import RaggedChunkMetadata
from attn_gym.linear.kda.fwd.triton.chunk_delta_h import _delta_h_launch


@triton.jit(do_not_specialize=["T"])
def chunk_gdn_fwd_recurrence_kernel(
    k_desc,
    w_desc,
    u_desc,
    v_new_desc,
    h_desc,
    cumulative_gate,
    initial_state_desc,
    final_state_desc,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    NUM_STAGES: tl.constexpr,
    USE_INT64_OFFSETS: tl.constexpr,
):
    """Keep one KxBV state tile resident while traversing BT64 chunks."""
    gate_strides = offset_strides((H, 1), USE_INT64_OFFSETS)
    batch_head = tl.program_id(0)
    value_tile = tl.program_id(1)
    batch = batch_head // H
    head = batch_head % H
    gate_batch = batch.to(tl.int64) if USE_INT64_OFFSETS else batch
    state_vk = initial_state_desc.load([batch, head, value_tile * BV, 0])
    state = tl.trans(tl.reshape(state_vk, [BV, K])).to(tl.float32)
    for chunk in tl.range(0, T // BT, warp_specialize=True, num_stages=NUM_STAGES):
        token = chunk * BT
        h_desc.store(
            [batch, chunk, head, 0, value_tile * BV],
            tl.reshape(state.to(k_desc.dtype), [1, 1, 1, K, BV]),
        )
        w = tl.reshape(w_desc.load([batch, token, head, 0]), [BT, K])
        u = tl.reshape(u_desc.load([batch, token, head, value_tile * BV]), [BT, BV])
        v_new = u.to(tl.float32) - tl.dot(w, state.to(w.dtype))
        v_new_desc.store(
            [batch, token, head, value_tile * BV],
            tl.reshape(v_new.to(u.dtype), [1, BT, 1, BV]),
        )

        gate_chunk = chunk.to(tl.int64) if USE_INT64_OFFSETS else chunk
        gate_token = gate_batch * T + gate_chunk * BT + (BT - 1)
        final_gate = tl.load(cumulative_gate + ptr_offset((gate_token, head), gate_strides)).to(
            tl.float32
        )
        state *= tl.exp2(final_gate)
        restored_key = tl.reshape(k_desc.load([batch, token, head, 0]), [BT, K])
        state = tl.dot(tl.trans(restored_key), v_new.to(restored_key.dtype), acc=state)

    final_state_desc.store(
        [batch, head, value_tile * BV, 0],
        tl.reshape(tl.trans(state), [1, 1, BV, K]),
    )


def chunk_gdn_fwd_recurrence_dense(
    k: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    cumulative_gate: torch.Tensor,
    initial_state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run dense BT64 recurrence with precomputed restored keys."""
    batch, tokens, heads, key_dim = k.shape
    value_dim = u.shape[-1]
    if tokens % 64 or (key_dim, value_dim) not in ((64, 64), (128, 128)):
        raise ValueError(
            "dense fused chunk GDN requires complete BT64 chunks and K=V in {64, 128}"
        )
    if w.shape != k.shape or cumulative_gate.shape != k.shape[:3]:
        raise ValueError("w must match k and cumulative_gate must have shape [B,T,H]")
    if initial_state.shape != (batch, heads, value_dim, key_dim):
        raise ValueError("initial_state must have shape [B,H,V,K]")

    chunks = tokens // 64
    # Chunks execute serially inside each program, so only batch/head/value tiles contribute
    # launch parallelism. Split D64 values when the unsplit grid cannot fill one GPU wave;
    # otherwise BV64 avoids duplicating the K/W traffic across two programs.
    program_count = batch * heads
    num_sms = get_device_properties(k.device).multi_processor_count
    use_small_value_tile = value_dim == 64 and program_count < num_sms
    block_value = 32 if use_small_value_tile else 64
    num_stages = 2 if use_small_value_tile else 3
    h = torch.empty(batch, chunks, heads, key_dim, value_dim, dtype=k.dtype, device=k.device)
    v_new = torch.empty_like(u)
    final_state = torch.empty_like(initial_state)
    launch_addressed(
        chunk_gdn_fwd_recurrence_kernel[(batch * heads, value_dim // block_value)],
        TensorDescriptor.from_tensor(k, [1, 64, 1, key_dim]),
        TensorDescriptor.from_tensor(w, [1, 64, 1, key_dim]),
        TensorDescriptor.from_tensor(u, [1, 64, 1, block_value]),
        TensorDescriptor.from_tensor(v_new, [1, 64, 1, block_value]),
        TensorDescriptor.from_tensor(h, [1, 1, 1, key_dim, block_value]),
        cumulative_gate,
        TensorDescriptor.from_tensor(initial_state, [1, 1, block_value, key_dim]),
        TensorDescriptor.from_tensor(final_state, [1, 1, block_value, key_dim]),
        tokens,
        H=heads,
        K=key_dim,
        BT=64,
        BV=block_value,
        NUM_STAGES=num_stages,
        num_warps=4,
        num_stages=num_stages,
    )
    return h, v_new, final_state


def chunk_gdn_fwd_recurrence_packed(
    restored_k: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    cumulative_gate: torch.Tensor,
    initial_state: torch.Tensor | None,
    metadata: RaggedChunkMetadata,
    *,
    store_final_state: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Run fixed-capacity packed recurrence with empty-sequence state identity.

    ``initial_state=None`` starts every sequence from zero without materializing a state, and
    ``store_final_state=False`` skips the final state, so zero-length padding intervals cost
    nothing in the recurrence.
    """
    metadata.validate_chunk_size(64)
    batch, tokens, heads, key_dim = restored_k.shape
    value_dim = u.shape[-1]
    num_sequences = metadata.cu_seqlens.shape[0] - 1
    if batch != 1 or tokens == 0 or (key_dim, value_dim) not in ((64, 64), (128, 128)):
        raise ValueError(
            "packed fused chunk GDN recurrence requires B=1, T>0, and K=V in {64, 128}"
        )
    expected_state = (num_sequences, heads, value_dim, key_dim)
    if initial_state is not None and initial_state.shape != expected_state:
        raise ValueError(f"initial_state must have shape {expected_state}")

    # The KDA recurrence kernel owns the scalar-gate specialization: on SM100 its warp-specialized
    # TMA schedule steps a chunk in about half the time of a plain Triton loop, and it falls back
    # to ordinary pipelining for FP32 inputs and other architectures.
    final_state = (
        restored_k.new_empty(expected_state, dtype=torch.float32) if store_final_state else None
    )
    h, v_new = _delta_h_launch(
        restored_k,
        w,
        u,
        cumulative_gate,
        initial_state,
        None,
        None,
        metadata.cu_seqlens,
        metadata.chunk_offsets,
        metadata.capacity,
        final_state,
    )
    return h, v_new, final_state


__all__ = ["chunk_gdn_fwd_recurrence_dense", "chunk_gdn_fwd_recurrence_packed"]
