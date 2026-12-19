# Copyright (c) 2025 Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Inter-chunk scalar- and vector-gated delta-rule state recurrence.

A single kernel (B=1, 64-token chunks) keeps the full [K, BV] state in one accumulator.
KDA uses K=V=128; scalar GDN additionally supports K=V=64. Blackwell overlaps descriptor
loads with the serial D128 state MMAs through warp specialization; D64, Hopper, and FP32 use
ordinary pipelining because the smaller shape does not yet have a tuned warp-specialized schedule
and the Hopper warp-specialization pass cannot commit this kernel's descriptor stores.
Host-side tensor descriptors use hardware TMA where available and Triton
fallback lowering on SM80. They do not survive Dynamo/Inductor tracing, so
the launch sits behind a compiler-opaque ``torch.library`` op pair.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

from attn_gym._backends.arch import device_runs_sm100_kernels, get_device_properties
from attn_gym._backends.triton.utils import (
    can_use_tensor_descriptor,
    launch_addressed,
    offset_strides,
    ptr_offset,
    reflect_ftz_option,
)
from attn_gym.linear._delta_rule.paged_state import PagedState
from attn_gym.linear._delta_rule.state_checkpoints import (
    checkpoint_writes,
    state_checkpoint_op_args,
    state_checkpoints_from_op_args,
    validate_state_checkpoints,
)
from attn_gym.linear._delta_rule.triton.chunk_scheduler import (
    GridScheduler,
    RaggedChunkMetadata,
    ScheduleRequest,
    load_ragged_sequence_extent,
    load_ragged_sequence_work,
)
from attn_gym.linear._delta_rule.triton.paged_state import resolve_paged_state
from attn_gym.linear._delta_rule.triton.state_checkpoints import (
    load_checkpoint_target,
    store_checkpoint,
)
from attn_gym.linear._delta_rule.validation import validate_paged_state
from attn_gym.linear.kda.ops import delta_h_op as _delta_h_op
from attn_gym.linear.kda.ops import delta_h_paged_op as _delta_h_paged_op
from attn_gym.linear.kda.ops import delta_h_with_state_op as _delta_h_with_state_op
from attn_gym.linear.kda.utils import exp2
from attn_gym.linear.types import StateCheckpoints


@triton.jit
def _run_chunk_delta_h_sequence(
    k_desc,
    w_desc,
    u_desc,
    vnew_desc,
    h_desc,
    gk_desc,
    h0,
    ht,
    checkpoints,
    state_indices,
    has_initial_state,
    cu_seqlens,
    chunk_offsets,
    k,
    w,
    u,
    gk,
    v_new,
    T,
    i_nh,
    i_v,
    H0_STRIDES,
    HT_STRIDES,
    DYNAMIC_STATE_LAYOUT: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    WARP_SPECIALIZE: tl.constexpr,
    NUM_STAGES: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_STATE_INDICES: tl.constexpr,
    USE_HAS_INITIAL_STATE: tl.constexpr,
    COMMIT_BOUNDARY: tl.constexpr,
    USE_INT64_OFFSETS: tl.constexpr,
    SCALAR_GATE: tl.constexpr,
    FASTMATH: tl.constexpr,
):
    """Process one sequence, head, and value tile through the state recurrence.

    The full ``[K, BV]`` state stays in one FP32 accumulator while complete
    chunks use tensor descriptors and a partial tail uses masked pointers.
    Raw-pointer state and tail paths index at the selected offset width; descriptor
    coordinates are cast back to int32, each bounded by one descriptor dimension.
    """
    index_type: tl.constexpr = tl.int64 if USE_INT64_OFFSETS else tl.int32
    i_n, i_h = i_nh // H, i_nh % H
    i_n, i_v, T = i_n.to(index_type), i_v.to(index_type), T.to(index_type)
    # Raw pointers index the head at the selected width; descriptors take it as int32.
    head, i_h = i_h.to(index_type), i_h.to(tl.int32)
    if IS_VARLEN:
        bos, eos, boh = load_ragged_sequence_work(cu_seqlens, chunk_offsets, i_n)
        bos, eos, boh = bos.to(index_type), eos.to(index_type), boh.to(index_type)
        T = eos - bos
    else:
        bos = i_n * T
        boh = i_n * tl.cdiv(T, BT)
    NT = tl.cdiv(T, BT)
    NT_full = T // BT

    o_k = tl.arange(0, K)
    o_v = i_v * BV + tl.arange(0, BV)
    value_column = (i_v * BV).to(tl.int32)

    i_state, state_active, load_initial = resolve_paged_state(
        i_n,
        state_indices,
        has_initial_state,
        USE_STATE_INDICES,
        USE_HAS_INITIAL_STATE,
    )
    if USE_STATE_INDICES and not state_active:
        for i_t in tl.range(0, NT):
            chunk = (boh + i_t).to(tl.int32)
            h_desc.store(
                [0, chunk, i_h, 0, value_column],
                tl.reshape(
                    tl.zeros([K, BV], dtype=k.dtype.element_ty),
                    [1, 1, 1, K, BV],
                ),
            )
            o_t = bos + i_t * BT + tl.arange(0, BT)
            m_t = o_t < bos + T
            tl.store(
                v_new + ptr_offset((o_t[:, None], head, o_v[None, :]), (H * V, V, 1)),
                0.0,
                mask=m_t[:, None],
            )
        return
    if DYNAMIC_STATE_LAYOUT:
        state_indices_4d = (i_state, head, o_v[None, :], o_k[:, None])
        p_h0 = ptr_offset(state_indices_4d, offset_strides(H0_STRIDES, USE_INT64_OFFSETS))
        p_ht = ptr_offset(state_indices_4d, offset_strides(HT_STRIDES, USE_INT64_OFFSETS))
    else:
        p_h0 = i_state * H * V * K + head * V * K
        p_h0 += ptr_offset((o_v[None, :], o_k[:, None]), (K, 1))
        p_ht = p_h0

    b_h = tl.zeros([K, BV], dtype=tl.float32)
    if USE_INITIAL_STATE:
        m_state = (o_v[None, :] < V) & load_initial
        b_h += tl.load(
            h0 + p_h0,
            mask=m_state,
            other=0.0,
        ).to(
            tl.float32,
        )

    if checkpoints is not None:
        checkpoint_position, slot = load_checkpoint_target(checkpoints, i_n, T)
    # Replay commits the state at the last complete chunk boundary, which the loop below
    # leaves in b_h, so a boundary commit skips the partial tail's state update.
    need_final_state: tl.constexpr = STORE_FINAL_STATE and not COMMIT_BOUNDARY

    for i_t in tl.range(0, NT_full, warp_specialize=WARP_SPECIALIZE, num_stages=NUM_STAGES):
        chunk = (boh + i_t).to(tl.int32)
        tok = bos + i_t * BT
        token = tok.to(tl.int32)
        h_desc.store(
            [0, chunk, i_h, 0, value_column],
            tl.reshape(b_h.to(k.dtype.element_ty), [1, 1, 1, K, BV]),
        )
        b_w = tl.reshape(w_desc.load([0, token, i_h, 0]), [BT, K])
        b_u = tl.reshape(u_desc.load([0, token, i_h, value_column]), [BT, BV])
        b_vnew = b_u.to(tl.float32) - tl.dot(b_w, b_h.to(k.dtype.element_ty))
        vnew_desc.store(
            [0, token, i_h, value_column],
            tl.reshape(b_vnew.to(k.dtype.element_ty), [1, BT, 1, BV]),
        )
        if SCALAR_GATE:
            b_decay = tl.load(gk + (tok + BT - 1) * H + head)
            b_h = b_h * exp2(b_decay, FASTMATH)
        else:
            b_decay = tl.reshape(gk_desc.load([0, token + BT - 1, i_h, 0]), [K])
            b_h = b_h * exp2(b_decay, FASTMATH)[:, None]
        b_k = tl.reshape(k_desc.load([0, token, i_h, 0]), [BT, K])
        b_h = tl.dot(tl.permute(b_k, [1, 0]), b_vnew.to(k.dtype.element_ty), acc=b_h)

        if checkpoints is not None:  # noqa: SIM102 - optional target needs its constexpr guard
            # Store the post-chunk FP32 accumulator, not the rounded chunk-entry tape.
            if (i_t + 1) * BT == checkpoint_position:
                store_checkpoint(
                    checkpoints,
                    slot,
                    ptr_offset((head, o_v[None, :], o_k[:, None]), (V * K, K, 1)),
                    b_h,
                    None,
                )

    if NT_full < NT:
        # Peeled partial tail chunk: masked pointers keep the loads and the
        # v_new store inside this sequence's tokens.
        chunk = (boh + NT_full).to(tl.int32)
        h_desc.store(
            [0, chunk, i_h, 0, value_column],
            tl.reshape(b_h.to(k.dtype.element_ty), [1, 1, 1, K, BV]),
        )
        o_t = bos + NT_full * BT + tl.arange(0, BT)
        m_t = o_t < bos + T
        b_w = tl.load(
            w + ptr_offset((o_t[:, None], head, o_k[None, :]), (H * K, K, 1)),
            mask=m_t[:, None],
            other=0.0,
        )
        b_u = tl.load(
            u + ptr_offset((o_t[:, None], head, o_v[None, :]), (H * V, V, 1)),
            mask=m_t[:, None],
            other=0.0,
        )
        b_vnew = b_u.to(tl.float32) - tl.dot(b_w, b_h.to(k.dtype.element_ty))
        tl.store(
            v_new + ptr_offset((o_t[:, None], head, o_v[None, :]), (H * V, V, 1)),
            b_vnew.to(k.dtype.element_ty),
            mask=m_t[:, None],
        )
        if need_final_state:
            if SCALAR_GATE:
                b_decay = tl.load(gk + (bos + T - 1) * H + head)
                b_h = b_h * exp2(b_decay, FASTMATH)
            else:
                b_decay = tl.reshape(gk_desc.load([0, (bos + T - 1).to(tl.int32), i_h, 0]), [K])
                b_h = b_h * exp2(b_decay, FASTMATH)[:, None]
            b_k = tl.load(
                k + ptr_offset((o_t[:, None], head, o_k[None, :]), (H * K, K, 1)),
                mask=m_t[:, None],
                other=0.0,
            )
            b_h = tl.dot(tl.permute(b_k, [1, 0]), b_vnew.to(k.dtype.element_ty), acc=b_h)

    if STORE_FINAL_STATE:
        if COMMIT_BOUNDARY:
            # Without a complete chunk a resumed slot keeps its boundary and a fresh one is zeroed
            # (see NOTE [Boundary commit] in _delta_rule/warpdrive/state_checkpoints.py).
            if NT_full > 0:
                tl.store(ht + p_ht, b_h)
            elif not load_initial:
                tl.store(ht + p_ht, tl.zeros([K, BV], dtype=b_h.dtype))
        else:
            tl.store(
                ht + p_ht,
                b_h,
            )


@triton.jit(do_not_specialize=["T"])
def chunk_delta_h_kernel(
    k_desc,
    w_desc,
    u_desc,
    vnew_desc,
    h_desc,
    gk_desc,
    h0,
    ht,
    checkpoints,
    state_indices,
    has_initial_state,
    cu_seqlens,
    chunk_offsets,
    k,
    w,
    u,
    gk,
    v_new,
    T,
    h0_stride_0,
    h0_stride_1,
    h0_stride_2,
    h0_stride_3,
    ht_stride_0,
    ht_stride_1,
    ht_stride_2,
    ht_stride_3,
    DYNAMIC_STATE_LAYOUT: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    WARP_SPECIALIZE: tl.constexpr,
    NUM_STAGES: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_STATE_INDICES: tl.constexpr,
    USE_HAS_INITIAL_STATE: tl.constexpr,
    COMMIT_BOUNDARY: tl.constexpr,
    USE_INT64_OFFSETS: tl.constexpr,
    SCALAR_GATE: tl.constexpr,
    FASTMATH: tl.constexpr = True,
):
    """Primary inter-chunk recurrence launcher."""
    _run_chunk_delta_h_sequence(
        k_desc,
        w_desc,
        u_desc,
        vnew_desc,
        h_desc,
        gk_desc,
        h0,
        ht,
        checkpoints,
        state_indices,
        has_initial_state,
        cu_seqlens,
        chunk_offsets,
        k,
        w,
        u,
        gk,
        v_new,
        T,
        tl.program_id(0),
        tl.program_id(1),
        (h0_stride_0, h0_stride_1, h0_stride_2, h0_stride_3),
        (ht_stride_0, ht_stride_1, ht_stride_2, ht_stride_3),
        DYNAMIC_STATE_LAYOUT,
        H,
        K,
        V,
        BT,
        BV,
        WARP_SPECIALIZE,
        NUM_STAGES,
        USE_INITIAL_STATE,
        STORE_FINAL_STATE,
        IS_VARLEN,
        USE_STATE_INDICES,
        USE_HAS_INITIAL_STATE,
        COMMIT_BOUNDARY,
        USE_INT64_OFFSETS,
        SCALAR_GATE,
        FASTMATH,
    )


@triton.jit(do_not_specialize=["T", "NUM_SEQUENCES"])
def chunk_delta_h_persistent_kernel(
    k_desc,
    w_desc,
    u_desc,
    vnew_desc,
    h_desc,
    gk_desc,
    h0,
    ht,
    checkpoints,
    state_indices,
    has_initial_state,
    cu_seqlens,
    chunk_offsets,
    k,
    w,
    u,
    gk,
    v_new,
    T,
    h0_stride_0,
    h0_stride_1,
    h0_stride_2,
    h0_stride_3,
    ht_stride_0,
    ht_stride_1,
    ht_stride_2,
    ht_stride_3,
    DYNAMIC_STATE_LAYOUT: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    WARP_SPECIALIZE: tl.constexpr,
    NUM_STAGES: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    USE_STATE_INDICES: tl.constexpr,
    USE_HAS_INITIAL_STATE: tl.constexpr,
    COMMIT_BOUNDARY: tl.constexpr,
    USE_INT64_OFFSETS: tl.constexpr,
    SCALAR_GATE: tl.constexpr,
    NUM_SEQUENCES,
    FASTMATH: tl.constexpr = True,
):
    """Stride persistent workers over sequence recurrences after the first wave."""
    worker = tl.program_id(0)
    num_workers = tl.num_programs(0)
    i_v = tl.program_id(1)
    # Sequence-head task counts can pass INT32_MAX with small tensors (many empty sequences).
    index_type: tl.constexpr = tl.int64 if USE_INT64_OFFSETS else tl.int32
    sequence_extent = load_ragged_sequence_extent(cu_seqlens, NUM_SEQUENCES).to(index_type)
    active_tasks = sequence_extent * H
    task_end = NUM_SEQUENCES.to(index_type) * H if STORE_FINAL_STATE else active_tasks
    for i_nh in tl.range(num_workers + worker, task_end, num_workers):
        _run_chunk_delta_h_sequence(
            k_desc,
            w_desc,
            u_desc,
            vnew_desc,
            h_desc,
            gk_desc,
            h0,
            ht,
            checkpoints,
            state_indices,
            has_initial_state,
            cu_seqlens,
            chunk_offsets,
            k,
            w,
            u,
            gk,
            v_new,
            T,
            i_nh,
            i_v,
            (h0_stride_0, h0_stride_1, h0_stride_2, h0_stride_3),
            (ht_stride_0, ht_stride_1, ht_stride_2, ht_stride_3),
            DYNAMIC_STATE_LAYOUT,
            H,
            K,
            V,
            BT,
            BV,
            WARP_SPECIALIZE,
            NUM_STAGES,
            USE_INITIAL_STATE,
            STORE_FINAL_STATE,
            True,
            USE_STATE_INDICES,
            USE_HAS_INITIAL_STATE,
            COMMIT_BOUNDARY,
            USE_INT64_OFFSETS,
            SCALAR_GATE,
            FASTMATH,
        )


# The op pair's schemas, fakes, and dispatch registrations live in
# attn_gym.linear.kda.ops; this module provides the CUDA entry points.
_CHUNK_SIZE = 64
_BLOCK_VALUE_DIM = 64
_MIN_PERSISTENT_SEQUENCES = 32
_MIN_PERSISTENT_HEADS = 8
_AUTO_PERSISTENT_MAX_AVERAGE_TOKENS = _CHUNK_SIZE
_INT32_MAX = 2**31 - 1


def _persistent_sequence_workers(
    metadata: RaggedChunkMetadata,
    tokens: int,
    heads: int,
    value_tiles: int,
    device: torch.device,
    schedule: ScheduleRequest,
) -> int:
    """Return the sequence-head workers for the selected recurrence schedule."""
    num_sequences = metadata.cu_seqlens.shape[0] - 1
    workers = GridScheduler(metadata, ctas_per_sm=1).resolve_sequences(schedule, heads * value_tiles, device)
    if workers is None:
        return 0
    # Longer capacity-average recurrences favor the fully warp-specialized grid;
    # explicit PERSISTENT remains available for targeted tuning experiments.
    if schedule is ScheduleRequest.AUTO and (
        num_sequences < _MIN_PERSISTENT_SEQUENCES
        or heads < _MIN_PERSISTENT_HEADS
        or tokens > num_sequences * _AUTO_PERSISTENT_MAX_AVERAGE_TOKENS
    ):
        return 0
    return max(1, workers // value_tiles)


def _delta_h_launch(
    k: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    gk: torch.Tensor,
    initial_state: torch.Tensor | None,
    state_indices: torch.Tensor | None,
    has_initial_state: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    chunk_offsets: torch.Tensor | None,
    capacity: int,
    final_state: torch.Tensor | None,
    schedule: ScheduleRequest = ScheduleRequest.AUTO,
    fastmath: bool = True,
    state_checkpoints: StateCheckpoints | None = None,
    commit_boundary: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Allocate outputs and launch the recurrence; runs eagerly inside the op."""
    validate_state_checkpoints(state_checkpoints, k, u, cu_seqlens)
    batch, tokens, heads, key_dim = k.shape
    value_dim = u.shape[-1]
    h = k.new_empty(batch, capacity, heads, key_dim, value_dim)
    # Contiguous: the kernel also stores v_new through raw (H * V, V, 1) offsets.
    v_new = u.new_empty(u.shape)
    scalar_gate = gk.ndim == 3
    if scalar_gate:
        gk = gk.contiguous()
    elif not can_use_tensor_descriptor(gk):
        gk = gk.clone(memory_format=torch.contiguous_format)
    state_batch = batch if cu_seqlens is None else cu_seqlens.shape[0] - 1
    compact_state_strides = (heads * value_dim * key_dim, value_dim * key_dim, key_dim, 1)
    h0_strides = initial_state.stride() if initial_state is not None else compact_state_strides
    ht_strides = final_state.stride() if final_state is not None else compact_state_strides
    # FP32 tiles double the descriptor staging past the shared-memory limit at
    # the 16-bit tile shape. Hopper also uses ordinary pipelining: its Triton
    # warp-specialization pass cannot commit the descriptor stores in this loop.
    # SM120 also uses ordinary pipelining because this schedule is SM100-specific.
    use_16bit_config = k.element_size() == 2
    use_warp_specialization = use_16bit_config and key_dim == value_dim == 128 and device_runs_sm100_kernels(k.device)
    # Two D64 value tiles improve occupancy for recurrent sequences, but duplicate setup and
    # descriptor traffic when nearly every packed sequence contains only one or two chunks.
    short_scalar_sequences = (
        scalar_gate and key_dim == value_dim == 64 and cu_seqlens is not None and capacity <= 2 * state_batch
    )
    use_small_value_tile = not use_16bit_config or (
        scalar_gate and key_dim == value_dim == 64 and not short_scalar_sequences
    )
    max_block_value_dim = _BLOCK_VALUE_DIM // 2 if use_small_value_tile else _BLOCK_VALUE_DIM
    block_value_dim = min(value_dim, max_block_value_dim)
    descriptors = (
        TensorDescriptor.from_tensor(k, [1, _CHUNK_SIZE, 1, key_dim]),
        TensorDescriptor.from_tensor(w, [1, _CHUNK_SIZE, 1, key_dim]),
        TensorDescriptor.from_tensor(u, [1, _CHUNK_SIZE, 1, block_value_dim]),
        TensorDescriptor.from_tensor(v_new, [1, _CHUNK_SIZE, 1, block_value_dim]),
        TensorDescriptor.from_tensor(h, [1, 1, 1, key_dim, block_value_dim]),
        TensorDescriptor.from_tensor(k if scalar_gate else gk, [1, 1, 1, key_dim]),
    )
    kernel_args = (
        *descriptors,
        initial_state,
        final_state,
        checkpoint_writes(state_checkpoints),
        state_indices,
        has_initial_state,
        cu_seqlens,
        chunk_offsets,
        k,
        w,
        u,
        gk,
        v_new,
        tokens,
        *h0_strides,
        *ht_strides,
    )
    kernel_options = {
        "DYNAMIC_STATE_LAYOUT": (initial_state is not None and not initial_state.is_contiguous())
        or (final_state is not None and not final_state.is_contiguous()),
        "H": heads,
        "K": key_dim,
        "V": value_dim,
        "BT": _CHUNK_SIZE,
        "BV": block_value_dim,
        "WARP_SPECIALIZE": use_warp_specialization,
        "NUM_STAGES": 3 if use_warp_specialization else 2,
        "USE_INITIAL_STATE": initial_state is not None,
        "STORE_FINAL_STATE": final_state is not None,
        "USE_STATE_INDICES": state_indices is not None,
        "USE_HAS_INITIAL_STATE": has_initial_state is not None,
        "COMMIT_BOUNDARY": commit_boundary,
        "SCALAR_GATE": scalar_gate,
        "FASTMATH": fastmath,
        **reflect_ftz_option(fastmath),
        "num_warps": 4,
    }
    value_tiles = value_dim // block_value_dim
    sequence_workers = 0
    if cu_seqlens is not None:
        assert chunk_offsets is not None
        sequence_workers = _persistent_sequence_workers(
            RaggedChunkMetadata(cu_seqlens, chunk_offsets, capacity, _CHUNK_SIZE),
            tokens,
            heads,
            value_tiles,
            k.device,
            schedule,
        )
    if sequence_workers:
        # Keep one machine-sized wave on the primary schedule, then stride persistent
        # workers over the remaining work. Blackwell warp-specializes the first launch;
        # Hopper uses ordinary pipelining.
        launch_addressed(
            chunk_delta_h_kernel[(sequence_workers, value_tiles)],
            *kernel_args,
            **kernel_options,
            IS_VARLEN=True,
        )
        persistent_options = kernel_options | {
            "WARP_SPECIALIZE": False,
            "NUM_STAGES": 2,
        }
        launch_addressed(
            chunk_delta_h_persistent_kernel[(sequence_workers, value_tiles)],
            *kernel_args,
            **persistent_options,
            NUM_SEQUENCES=state_batch,
            int64_offsets=state_batch * heads > _INT32_MAX,
        )
    else:
        launch_addressed(
            chunk_delta_h_kernel[(state_batch * heads, value_tiles)],
            *kernel_args,
            **kernel_options,
            IS_VARLEN=cu_seqlens is not None,
        )
    return h, v_new


def _delta_h_cuda(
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
    return _delta_h_launch(
        k,
        w,
        u,
        gk,
        initial_state,
        None,
        None,
        cu_seqlens,
        chunk_offsets,
        capacity,
        None,
        fastmath=fastmath,
    )


def _delta_h_with_state_cuda(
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
    state_batch = k.shape[0] if cu_seqlens is None else cu_seqlens.shape[0] - 1
    final_state = torch.empty(state_batch, k.shape[2], u.shape[-1], k.shape[3], dtype=torch.float32, device=k.device)
    h, v_new = _delta_h_launch(
        k,
        w,
        u,
        gk,
        initial_state,
        None,
        None,
        cu_seqlens,
        chunk_offsets,
        capacity,
        final_state,
        fastmath=fastmath,
    )
    return h, v_new, final_state


def _delta_h_paged_cuda(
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
    return _delta_h_launch(
        k,
        w,
        u,
        gk,
        state_cache,
        state_indices,
        has_initial_state,
        cu_seqlens,
        chunk_offsets,
        capacity,
        state_cache,
        fastmath=fastmath,
        state_checkpoints=state_checkpoints_from_op_args(checkpoint_states, checkpoint_positions, checkpoint_slots),
        commit_boundary=commit_boundary,
    )


def chunk_gated_delta_rule_fwd_h(
    k: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    gk: torch.Tensor,
    initial_state: torch.Tensor | None,
    *,
    state_indices: torch.Tensor | None = None,
    has_initial_state: torch.Tensor | None = None,
    chunk_size: int = 64,
    output_final_state: bool = True,
    metadata: RaggedChunkMetadata | None = None,
    fastmath: bool = True,
    state_checkpoints: StateCheckpoints | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Run the fixed-length or packed inter-chunk delta-rule state recurrence.

    ``gk`` may hold one cumulative log2 decay per key channel (KDA) or one
    scalar decay per head (GDN). Launch configurations are chosen heuristically, not tuned.
    ``fastmath`` selects the decay ``exp2``.
    """
    if state_indices is not None:
        if initial_state is None:
            raise ValueError("state_indices requires initial_state as the paged state pool")
        state = validate_paged_state(
            k,
            u,
            initial_state,
            None if metadata is None else metadata.cu_seqlens,
            state_indices,
            has_initial_state,
        )
    else:
        if has_initial_state is not None:
            raise ValueError("has_initial_state requires state_indices")
        state = initial_state
    return _run_chunk_recurrence(
        k,
        w,
        u,
        gk,
        state,
        metadata,
        chunk_size=chunk_size,
        output_final_state=output_final_state,
        fastmath=fastmath,
        state_checkpoints=state_checkpoints,
    )


def _run_chunk_recurrence(
    k: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    gk: torch.Tensor,
    initial_state: torch.Tensor | PagedState | None,
    metadata: RaggedChunkMetadata | None,
    *,
    chunk_size: int,
    output_final_state: bool,
    fastmath: bool,
    state_checkpoints: StateCheckpoints | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Run a recurrence whose caller has already validated any paged state."""
    batch, tokens, heads, key_dim = k.shape
    value_dim = u.shape[-1]
    if metadata is None:
        cu_seqlens = None
        chunk_offsets = None
        chunks = tokens // chunk_size
    else:
        metadata.validate_chunk_size(chunk_size)
        cu_seqlens = metadata.cu_seqlens
        chunk_offsets = metadata.chunk_offsets
        chunks = metadata.capacity
    if tokens % chunk_size and metadata is None:
        raise ValueError(f"the inter-chunk state recurrence requires complete chunks, got T={tokens}")
    scalar_gdn_shape = gk.ndim == 3 and (key_dim, value_dim) in (
        (64, 64),
        (128, 128),
    )
    if chunk_size != _CHUNK_SIZE or not (scalar_gdn_shape or (key_dim, value_dim) == (128, 128)):
        raise ValueError(
            "the inter-chunk state recurrence requires K=V=128, or scalar-gate "
            "K=V=64, with 64-token chunks; "
            f"got K={key_dim}, V={value_dim}, chunk_size={chunk_size}"
        )
    if batch != 1:
        raise ValueError("the inter-chunk state recurrence requires batch size one")
    if not k.is_cuda:
        raise ValueError("the inter-chunk state recurrence requires CUDA tensors")
    if k.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise TypeError("the inter-chunk state recurrence requires bfloat16, float16, or float32 inputs")
    if not (k.dtype == w.dtype == u.dtype):
        raise TypeError("the inter-chunk state recurrence requires matching k, w, and u dtypes")
    if w.shape != k.shape or gk.shape not in (k.shape, k.shape[:3]):
        raise ValueError("w must match k and gk must have shape [B,T,H,K] or [B,T,H]")
    if u.shape != (batch, tokens, heads, value_dim):
        raise ValueError("u must have shape [B, T, H, V]")
    if not torch.compiler.is_compiling() and get_device_properties(k.device).major < 8:
        raise ValueError("the inter-chunk state recurrence requires CUDA capability 8.0 or newer")
    state_batch = batch if cu_seqlens is None else cu_seqlens.shape[0] - 1
    expected_state_shape = (state_batch, heads, value_dim, key_dim)
    if isinstance(initial_state, PagedState):
        if output_final_state:
            raise ValueError("paged state is advanced in place; drop output_final_state")
    elif state_checkpoints is not None:
        raise ValueError("state_checkpoints requires paged state_indices")
    elif initial_state is not None:
        if initial_state.shape != expected_state_shape:
            raise ValueError(f"initial_state must have shape {expected_state_shape}, got {tuple(initial_state.shape)}")
        if initial_state.stride(-1) != 1 or any(stride < 0 for stride in initial_state.stride()):
            raise TypeError("initial_state requires a contiguous key mode")

    if tokens == 0:
        # Zero-size tensors cannot back descriptors; the recurrence is empty
        # and the final state is the (possibly zero) initial state.
        h = k.new_empty(batch, chunks, heads, key_dim, value_dim)
        final_state = None
        if output_final_state:
            final_state = (
                initial_state.float().clone()
                if isinstance(initial_state, torch.Tensor)
                else torch.zeros(expected_state_shape, dtype=torch.float32, device=k.device)
            )
        return h, u.new_empty(u.shape), final_state

    if not all(can_use_tensor_descriptor(t) for t in (k, w, u)):
        raise ValueError(
            "the inter-chunk state recurrence requires 16-byte-aligned, last-dimension-contiguous k, w, and u"
        )

    if isinstance(initial_state, PagedState):
        h, v_new = _delta_h_paged_op(
            k,
            w,
            u,
            gk,
            initial_state.cache,
            initial_state.indices,
            initial_state.has_initial_state,
            cu_seqlens,
            chunk_offsets,
            chunks,
            fastmath,
            *state_checkpoint_op_args(state_checkpoints),
            initial_state.commit_boundary,
        )
        return h, v_new, None
    if output_final_state:
        h, v_new, final_state = _delta_h_with_state_op(
            k, w, u, gk, initial_state, cu_seqlens, chunk_offsets, chunks, fastmath
        )
        return h, v_new, final_state
    h, v_new = _delta_h_op(k, w, u, gk, initial_state, cu_seqlens, chunk_offsets, chunks, fastmath)
    return h, v_new, None


__all__ = ["chunk_gated_delta_rule_fwd_h"]
