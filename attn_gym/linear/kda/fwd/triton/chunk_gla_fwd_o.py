# Copyright (c) 2025 Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
#
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang
#
# Forward-only GLA output projection, based on
# genai/llama4x/llama4x/ops/fla/ops/gla/chunk.py.

from __future__ import annotations

from typing import Any

import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

from attn_gym._backends.triton.tune import TritonTuner
from attn_gym._backends.triton.utils import (
    can_use_tensor_descriptors,
    launch_addressed,
    ptr_offset,
)
from attn_gym.linear._delta_rule.triton.chunk_scheduler import (
    GridScheduler,
    RaggedChunkMetadata,
    ScheduleRequest,
    decode_ragged_task,
    load_ragged_chunk_count,
    load_ragged_chunk_work,
    load_ragged_task_count,
)
from attn_gym.linear.kda.utils import exp2
from attn_gym.linear.kda.validation import validate_output_chunk_grid
from attn_gym.utils import cdiv, next_power_of_2


@triton.jit(
    do_not_specialize=[
        "T",
        "num_sequences",
        "q_stride_t",
        "q_stride_h",
    ]
)
def chunk_gla_fwd_kernel_o(
    q,
    v,
    g,
    h,
    o,
    A,
    cu_seqlens,
    chunk_offsets,
    scale,
    T,
    q_stride_t,
    q_stride_h,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    num_sequences,
    BK: tl.constexpr,
    BV: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_INT64_OFFSETS: tl.constexpr,
    FASTMATH: tl.constexpr = True,
):
    i_v, i_t, i_bh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    if USE_INT64_OFFSETS:
        i_v = i_v.to(tl.int64)
        i_t = i_t.to(tl.int64)
        i_bh = i_bh.to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
        if i_t >= load_ragged_chunk_count(chunk_offsets, num_sequences):
            return
        i_tg = i_t
        i_n, i_t, token_start, _ = load_ragged_chunk_work(
            cu_seqlens,
            chunk_offsets,
            i_t,
            num_sequences,
            BT,
        )
        if USE_INT64_OFFSETS:
            i_n = i_n.to(tl.int64)
            i_t = i_t.to(tl.int64)
            token_start = token_start.to(tl.int64)
        eos = tl.load(cu_seqlens + ptr_offset((i_n, 1), (1, 1))).to(tl.int32)
        if USE_INT64_OFFSETS:
            eos = eos.to(tl.int64)
        # token_start == bos + i_t * BT; only eos still needs a load for masking.
        bos = token_start - i_t * BT
        T = eos - bos
        NT = tl.cdiv(T, BT)
    else:
        NT = tl.cdiv(T, BT)
        i_tg = i_b * NT + i_t
        bos = i_b * T

    o_i = tl.arange(0, BT)
    o_t = i_t * BT + o_i
    o_v = i_v * BV + tl.arange(0, BV)
    m_t = o_t < T
    m_v = o_v < V
    m_tv = m_t[:, None] & m_v[None, :]
    m_s = o_i[:, None] >= o_i[None, :]

    q += bos * q_stride_t + i_h * q_stride_h
    g += ptr_offset((bos, i_h), (H * K, K))
    h += ptr_offset((i_tg, i_h), (H * K * V, K * V))
    v += ptr_offset((bos, i_h), (H * V, V))
    o += ptr_offset((bos, i_h), (H * V, V))
    A += ptr_offset((bos, i_h), (H * BT, BT))

    b_o = tl.zeros([BT, BV], dtype=tl.float32)
    for i_k in range(tl.cdiv(K, BK)):
        key_tile = i_k.to(tl.int64) if USE_INT64_OFFSETS else i_k
        o_k = key_tile * BK + tl.arange(0, BK)
        m_k = o_k < K
        m_qg = m_t[:, None] & m_k[None, :]
        p_q = q + o_t[:, None] * q_stride_t + o_k[None, :]
        p_g = g + ptr_offset((o_t[:, None], o_k[None, :]), (H * K, 1))
        p_h = h + ptr_offset((o_k[:, None], o_v[None, :]), (V, 1))

        # [BT, BK]
        b_q = tl.load(p_q, mask=m_qg, other=0.0)
        # [BT, BK]
        b_g = tl.load(p_g, mask=m_qg, other=0.0).to(tl.float32)
        # [BT, BK]
        b_qg = (b_q * exp2(b_g, FASTMATH)).to(b_q.dtype)
        # [BK, BV]
        b_h = tl.load(p_h, mask=m_k[:, None] & m_v[None, :], other=0.0)
        # works but dkw, owing to divine benevolence
        # [BT, BV]
        if i_k >= 0:
            b_o += tl.dot(b_qg, b_h.to(b_qg.dtype))
    b_o *= scale
    p_v = v + ptr_offset((o_t[:, None], o_v[None, :]), (H * V, 1))
    p_o = o + ptr_offset((o_t[:, None], o_v[None, :]), (H * V, 1))
    p_A = A + ptr_offset((o_t[:, None], o_i[None, :]), (H * BT, 1))
    # [BT, BV]
    b_v = tl.load(p_v, mask=m_tv, other=0.0)
    # [BT, BT]
    b_A = tl.load(p_A, mask=m_t[:, None], other=0.0)
    b_A = tl.where(m_s, b_A, 0.0).to(b_v.dtype)
    b_o += tl.dot(b_A, b_v)
    tl.store(p_o, b_o.to(o.dtype.element_ty), mask=m_tv)


@triton.jit
def _compose_output_tma(
    q_desc,
    v_desc,
    g_desc,
    h_desc,
    o_desc,
    A_desc,
    scale,
    batch,
    token_start,
    head,
    chunk,
    value_tile,
    K: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    FASTMATH: tl.constexpr,
):
    """Compose one complete output tile with TMA-backed tensor descriptors."""
    b_o = tl.zeros([BT, BV], dtype=tl.float32)
    for key_tile in range(tl.cdiv(K, BK)):
        key_start = key_tile * BK
        b_q = q_desc.load([batch, token_start, head, key_start])
        b_q = tl.reshape(b_q, [BT, BK])
        b_g = g_desc.load([batch, token_start, head, key_start])
        b_g = tl.reshape(b_g, [BT, BK]).to(tl.float32)
        b_qg = (b_q * exp2(b_g, FASTMATH)).to(b_q.dtype)

        b_h = h_desc.load([batch, chunk, head, key_start, value_tile * BV])
        b_h = tl.reshape(b_h, [BK, BV]).to(b_qg.dtype)
        b_o += tl.dot(b_qg, b_h)

    b_o *= scale
    b_A = A_desc.load([batch, token_start, head, 0])
    b_A = tl.reshape(b_A, [BT, BT])
    offset = tl.arange(0, BT)
    b_A = tl.where(offset[:, None] >= offset[None, :], b_A, 0.0)
    b_v = v_desc.load([batch, token_start, head, value_tile * BV])
    b_v = tl.reshape(b_v, [BT, BV])
    b_o += tl.dot(b_A.to(b_v.dtype), b_v)
    o_desc.store(
        [batch, token_start, head, value_tile * BV],
        tl.reshape(b_o.to(b_v.dtype), [1, BT, 1, BV]),
    )


@triton.jit
def chunk_gla_fwd_kernel_o_tma(
    q_desc,
    v_desc,
    g_desc,
    h_desc,
    o_desc,
    A_desc,
    scale,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    FASTMATH: tl.constexpr = True,
):
    """Compose fixed KDA output tiles with TMA-backed tensor descriptors."""
    value_tile, chunk, batch_head = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    batch, head = batch_head // H, batch_head % H
    _compose_output_tma(
        q_desc,
        v_desc,
        g_desc,
        h_desc,
        o_desc,
        A_desc,
        scale,
        batch,
        chunk * BT,
        head,
        chunk,
        value_tile,
        K,
        BT,
        BK,
        BV,
        FASTMATH,
    )


@triton.jit
def _compose_ragged_output_task(
    q_desc,
    v_desc,
    g_desc,
    h_desc,
    o_desc,
    A_desc,
    q,
    v,
    g,
    h,
    o,
    A,
    cu_seqlens,
    chunk_offsets,
    scale,
    q_stride_t,
    q_stride_h,
    i_v,
    global_chunk,
    i_h,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    num_sequences,
    USE_INT64_OFFSETS: tl.constexpr,
    FASTMATH: tl.constexpr,
):
    """Compose one active (value-tile, chunk, head) ragged output tile.

    Full chunks go through TMA with int32 coordinates, which the host's TMA eligibility check
    bounds per dimension; partial tails use masked pointers at the selected offset width.
    """
    if USE_INT64_OFFSETS:
        i_v = i_v.to(tl.int64)
        global_chunk = global_chunk.to(tl.int64)
        i_h = i_h.to(tl.int64)
    _, _, token_start, valid_tokens = load_ragged_chunk_work(
        cu_seqlens,
        chunk_offsets,
        global_chunk,
        num_sequences,
        BT,
    )
    if valid_tokens == BT:
        _compose_output_tma(
            q_desc,
            v_desc,
            g_desc,
            h_desc,
            o_desc,
            A_desc,
            scale,
            0,
            token_start.to(tl.int32),
            i_h.to(tl.int32),
            global_chunk.to(tl.int32),
            i_v.to(tl.int32),
            K,
            BT,
            BK,
            BV,
            FASTMATH,
        )
    else:
        o_i = tl.arange(0, BT)
        o_t = token_start + o_i
        o_v = i_v * BV + tl.arange(0, BV)
        m_t = o_i < valid_tokens
        m_v = o_v < V
        m_tv = m_t[:, None] & m_v[None, :]
        b_o = tl.zeros([BT, BV], dtype=tl.float32)
        for i_k in range(tl.cdiv(K, BK)):
            key_tile = i_k.to(tl.int64) if USE_INT64_OFFSETS else i_k
            o_k = key_tile * BK + tl.arange(0, BK)
            m_k = o_k < K
            m_qg = m_t[:, None] & m_k[None, :]
            p_q = q + o_t[:, None] * q_stride_t + i_h * q_stride_h + o_k[None, :]
            p_g = g + ptr_offset((o_t[:, None], i_h, o_k[None, :]), (H * K, K, 1))
            p_h = h + ptr_offset(
                (global_chunk, i_h, o_k[:, None], o_v[None, :]),
                (H * K * V, K * V, V, 1),
            )
            b_q = tl.load(p_q, mask=m_qg, other=0.0)
            b_g = tl.load(p_g, mask=m_qg, other=0.0).to(tl.float32)
            b_qg = (b_q * exp2(b_g, FASTMATH)).to(b_q.dtype)
            b_h = tl.load(p_h, mask=m_k[:, None] & m_v[None, :], other=0.0)
            b_o += tl.dot(b_qg, b_h.to(b_qg.dtype))

        b_o *= scale
        p_v = v + ptr_offset((o_t[:, None], i_h, o_v[None, :]), (H * V, V, 1))
        p_A = A + ptr_offset((o_t[:, None], i_h, o_i[None, :]), (H * BT, BT, 1))
        b_v = tl.load(p_v, mask=m_tv, other=0.0)
        b_A = tl.load(p_A, mask=m_t[:, None], other=0.0)
        b_A = tl.where(o_i[:, None] >= o_i[None, :], b_A, 0.0).to(b_v.dtype)
        b_o += tl.dot(b_A, b_v)
        p_o = o + ptr_offset((o_t[:, None], i_h, o_v[None, :]), (H * V, V, 1))
        tl.store(p_o, b_o.to(o.dtype.element_ty), mask=m_tv)


@triton.jit(do_not_specialize=["num_sequences"])
def chunk_gla_fwd_kernel_o_ragged_tma(
    q_desc,
    v_desc,
    g_desc,
    h_desc,
    o_desc,
    A_desc,
    q,
    v,
    g,
    h,
    o,
    A,
    cu_seqlens,
    chunk_offsets,
    scale,
    q_stride_t,
    q_stride_h,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    num_sequences,
    USE_INT64_OFFSETS: tl.constexpr,
    FASTMATH: tl.constexpr = True,
):
    """Launch one CTA per capacity task; capacity-only CTAs exit immediately."""
    i_v, global_chunk, i_h = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    if global_chunk >= load_ragged_chunk_count(chunk_offsets, num_sequences):
        return
    _compose_ragged_output_task(
        q_desc,
        v_desc,
        g_desc,
        h_desc,
        o_desc,
        A_desc,
        q,
        v,
        g,
        h,
        o,
        A,
        cu_seqlens,
        chunk_offsets,
        scale,
        q_stride_t,
        q_stride_h,
        i_v,
        global_chunk,
        i_h,
        H,
        K,
        V,
        BT,
        BK,
        BV,
        num_sequences,
        USE_INT64_OFFSETS,
        FASTMATH,
    )


@triton.jit(do_not_specialize=["num_sequences", "num_workers"])
def chunk_gla_fwd_kernel_o_ragged_tma_persistent(
    q_desc,
    v_desc,
    g_desc,
    h_desc,
    o_desc,
    A_desc,
    q,
    v,
    g,
    h,
    o,
    A,
    cu_seqlens,
    chunk_offsets,
    scale,
    q_stride_t,
    q_stride_h,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    num_sequences,
    num_workers,
    USE_INT64_OFFSETS: tl.constexpr,
    FASTMATH: tl.constexpr = True,
):
    """Stride a bounded worker grid over active (chunk, head, value-tile) tasks."""
    worker = tl.program_id(0)
    num_value_tiles: tl.constexpr = tl.cdiv(V, BV)
    subtasks: tl.constexpr = H * num_value_tiles
    total_tasks = load_ragged_task_count(chunk_offsets, num_sequences, subtasks)
    # num_stages=1 stops the software pipeliner from double-buffering the
    # outer task loop; the extra SMEM stage costs a resident CTA per SM.
    for task in tl.range(worker, total_tasks, num_workers, num_stages=1):
        # TMA descriptor offsets are int32; chunk capacity and subtask indices
        # each remain in range even when their flattened product needs int64.
        global_chunk, remainder = decode_ragged_task(task, subtasks)
        global_chunk = global_chunk.to(tl.int32)
        remainder = remainder.to(tl.int32)
        _compose_ragged_output_task(
            q_desc,
            v_desc,
            g_desc,
            h_desc,
            o_desc,
            A_desc,
            q,
            v,
            g,
            h,
            o,
            A,
            cu_seqlens,
            chunk_offsets,
            scale,
            q_stride_t,
            q_stride_h,
            remainder % num_value_tiles,
            global_chunk,
            remainder // num_value_tiles,
            H,
            K,
            V,
            BT,
            BK,
            BV,
            num_sequences,
            USE_INT64_OFFSETS,
            FASTMATH,
        )


def _fwd_o_tuning_key(args: dict[str, Any]) -> tuple[Any, ...]:
    return (
        *(args[name].dtype for name in ("q", "v", "g", "h", "A")),
        args["H"],
        args["K"],
        args["V"],
        # The grid scales with the chunk count; tune per power of two of it, not per T.
        next_power_of_2(cdiv(args["T"], args["BT"])),
        args["BT"],
        args["FASTMATH"],
        args["IS_VARLEN"],
        args["USE_INT64_OFFSETS"],
    )


# Each launch overwrites o from its inputs, so benchmarking needs no reset.
_fwd_o = TritonTuner(
    chunk_gla_fwd_kernel_o,
    [
        triton.Config({"BK": 64, "BV": 64}, num_warps=4, num_stages=4),
        triton.Config({"BK": 32, "BV": 64}, num_warps=2, num_stages=4),
        triton.Config({"BK": 32, "BV": 64}, num_warps=4, num_stages=4),
        triton.Config({"BK": 64, "BV": 32}, num_warps=4, num_stages=4),
        triton.Config({"BK": 64, "BV": 64}, num_warps=2, num_stages=4),
        triton.Config({"BK": 64, "BV": 64}, num_warps=8, num_stages=4),
    ],
    key=_fwd_o_tuning_key,
)


def chunk_gla_fwd_o_gk(
    q: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    A: torch.Tensor,
    h: torch.Tensor,
    scale: float,
    *,
    chunk_size: int = 64,
    metadata: RaggedChunkMetadata | None = None,
    autotune: bool,
    schedule: ScheduleRequest = ScheduleRequest.AUTO,
    fastmath: bool = True,
) -> torch.Tensor:
    """Compose fixed-length or packed KDA intra- and inter-chunk output terms.

    Args:
        schedule: Ragged launch geometry, as ``chunk_kda``'s ``kernel_options['schedule']``.
            AUTO keeps the static grid; dense inputs always use
            their exact launch grid.
        fastmath: Select fast or non-fast query-gating exponentials.

    Raises:
        ValueError: If persistent scheduling is forced for a packed input outside
            the TMA path, where no persistent kernel exists to honor it.
    """
    if metadata is not None:
        metadata.validate_chunk_size(chunk_size)
    batch, tokens, heads, key_dim = q.shape
    value_dim = v.shape[-1]
    if metadata is None and tokens % chunk_size:
        raise ValueError(f"the dense KDA output kernel requires complete chunks, got T={tokens}")
    chunks = cdiv(tokens, chunk_size) if metadata is None else metadata.capacity
    validate_output_chunk_grid(chunks, ScheduleRequest.STATIC if metadata is None else schedule)
    if g.shape != q.shape:
        raise ValueError("g must have the same shape as q")
    if v.shape != (batch, tokens, heads, value_dim):
        raise ValueError("v must have shape [B, T, H, V]")
    if A.shape != (batch, tokens, heads, chunk_size):
        raise ValueError(f"A must have shape {(batch, tokens, heads, chunk_size)}, got {tuple(A.shape)}")
    expected_h_shape = (batch, chunks, heads, key_dim, value_dim)
    if h.shape != expected_h_shape:
        raise ValueError(f"h must have shape {expected_h_shape}, got {tuple(h.shape)}")

    output = torch.empty(v.shape, dtype=v.dtype, device=v.device)
    if chunks == 0:
        return output
    ragged_tma = (
        metadata is not None
        and batch == 1
        and (key_dim, value_dim, chunk_size) == (128, 128, 64)
        and can_use_tensor_descriptors(q, v, g, h, output, A)
    )
    if metadata is not None:
        subtasks = heads * cdiv(value_dim, 64)  # 64 = the persistent kernel's BV tile
        workers = GridScheduler(metadata).resolve_flat(
            schedule,
            subtasks,
            q.device,
            eligible=ragged_tma,
            requirement="the 'fused' backend's TMA path on packed inputs: CUDA capability 9.0 or newer, batch=1, "
            "K=V=128, chunk_size=64, and TMA-capable tensors",
            auto_persistent=False,  # heavy kernel; see GridScheduler.resolve_flat
        )
    if (
        metadata is None
        and (key_dim, value_dim, chunk_size) == (128, 128, 64)
        and can_use_tensor_descriptors(q, v, g, h, output, A)
    ):
        block_key_dim = 32
        block_value_dim = 64
        chunk_gla_fwd_kernel_o_tma[(cdiv(value_dim, block_value_dim), chunks, batch * heads)](
            TensorDescriptor.from_tensor(q, [1, chunk_size, 1, block_key_dim]),
            TensorDescriptor.from_tensor(v, [1, chunk_size, 1, block_value_dim]),
            TensorDescriptor.from_tensor(g, [1, chunk_size, 1, block_key_dim]),
            TensorDescriptor.from_tensor(h, [1, 1, 1, block_key_dim, block_value_dim]),
            TensorDescriptor.from_tensor(output, [1, chunk_size, 1, block_value_dim]),
            TensorDescriptor.from_tensor(A, [1, chunk_size, 1, chunk_size]),
            scale,
            H=heads,
            K=key_dim,
            V=value_dim,
            BT=chunk_size,
            BK=block_key_dim,
            BV=block_value_dim,
            FASTMATH=fastmath,
            enable_reflect_ftz=fastmath,
            num_warps=2,
            num_stages=3,
        )
    else:
        if ragged_tma:
            block_key_dim = 32
            block_value_dim = 64
            value_tiles = cdiv(value_dim, block_value_dim)
            args = (
                TensorDescriptor.from_tensor(q, [1, chunk_size, 1, block_key_dim]),
                TensorDescriptor.from_tensor(v, [1, chunk_size, 1, block_value_dim]),
                TensorDescriptor.from_tensor(g, [1, chunk_size, 1, block_key_dim]),
                TensorDescriptor.from_tensor(h, [1, 1, 1, block_key_dim, block_value_dim]),
                TensorDescriptor.from_tensor(output, [1, chunk_size, 1, block_value_dim]),
                TensorDescriptor.from_tensor(A, [1, chunk_size, 1, chunk_size]),
                q,
                v,
                g,
                h,
                output,
                A,
                metadata.cu_seqlens,
                metadata.chunk_offsets,
                scale,
                q.stride(1),
                q.stride(2),
            )
            kwargs = {
                "H": heads,
                "K": key_dim,
                "V": value_dim,
                "BT": chunk_size,
                "BK": block_key_dim,
                "BV": block_value_dim,
                "num_sequences": metadata.cu_seqlens.shape[0] - 1,
                "FASTMATH": fastmath,
                "enable_reflect_ftz": fastmath,
                "num_warps": 2,
                "num_stages": 3,
                # The partial-tail pointer branch otherwise pushes this kernel
                # past the dense register budget and loses a resident CTA.
                "maxnreg": 136,
            }
            if workers is not None:
                launch_addressed(
                    chunk_gla_fwd_kernel_o_ragged_tma_persistent[(workers,)],
                    *args,
                    num_workers=workers,
                    **kwargs,
                )
            else:
                launch_addressed(
                    chunk_gla_fwd_kernel_o_ragged_tma[(value_tiles, chunks, heads)],
                    *args,
                    **kwargs,
                )
            return output

        def grid(meta):
            return (cdiv(value_dim, meta["BV"]), chunks, batch * heads)

        cu_seqlens = None if metadata is None else metadata.cu_seqlens
        chunk_offsets = None if metadata is None else metadata.chunk_offsets
        launch_addressed(
            _fwd_o[grid],
            q=q,
            v=v,
            g=g,
            h=h,
            o=output,
            A=A,
            cu_seqlens=cu_seqlens,
            chunk_offsets=chunk_offsets,
            scale=scale,
            T=tokens,
            q_stride_t=q.stride(1),
            q_stride_h=q.stride(2),
            H=heads,
            K=key_dim,
            V=value_dim,
            BT=chunk_size,
            num_sequences=(0 if metadata is None else metadata.cu_seqlens.shape[0] - 1),
            IS_VARLEN=metadata is not None,
            FASTMATH=fastmath,
            enable_reflect_ftz=fastmath,
            autotune=autotune,
        )
    return output


__all__ = ["chunk_gla_fwd_o_gk"]
