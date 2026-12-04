"""Pool completed blocks into paged keys and retain their unpooled successors in a ring."""

import triton
import triton.language as tl
from torch import Tensor

from attn_gym._backends.triton.utils import (
    _document_ids,
    offset_strides,
    ptr_offset,
    requires_int64_offsets,
)


@triton.jit
def _normalize_rotate(
    pooled,
    Weight,
    Rope,
    block_start,
    dims,
    stride_w,
    rope_strides,
    eps,
    D: tl.constexpr,
    ROTARY: tl.constexpr,
    KEY_TYPE: tl.constexpr,
):
    pooled = pooled.to(KEY_TYPE).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(pooled * pooled, 0) / D + eps)
    weight = tl.load(Weight + dims * stride_w, dims < D, 0).to(tl.float32)
    normed = ((1.0 + weight) * (pooled * inv_rms)).to(KEY_TYPE)
    if ROTARY:
        half: tl.constexpr = ROTARY // 2
        partner = tl.gather(normed, tl.where(dims < half, dims + half, dims - half), 0)
        signed = tl.where(dims < half, -partner, partner).to(tl.float32)
        cos = tl.load(Rope + ptr_offset((block_start, dims), rope_strides), dims < ROTARY, 1)
        sin = tl.load(
            Rope + ptr_offset((block_start, ROTARY + dims), rope_strides), dims < ROTARY, 0
        )
        # Eager RoPE rounds each coefficient, product, and sum to the key dtype.
        direct = (normed.to(tl.float32) * cos.to(KEY_TYPE).to(tl.float32)).to(KEY_TYPE)
        crossed = (signed * sin.to(KEY_TYPE).to(tl.float32)).to(KEY_TYPE)
        rotated = (direct.to(tl.float32) + crossed.to(tl.float32)).to(KEY_TYPE)
        normed = tl.where(dims < ROTARY, rotated, normed)
    return normed


@triton.jit(
    do_not_specialize=[
        "sequences",
        "ring_capacity",
        "page_size",
        "eps",
        "stride_rt",
        "stride_rd",
        "stride_kp",
        "stride_ks",
        "stride_kd",
        "stride_cp",
        "stride_cs",
        "stride_cd",
        "stride_bs",
        "stride_bp",
        "stride_rs",
        "stride_w",
        "stride_rope_p",
        "stride_rope_d",
    ]
)
def _key_update(
    RawKeys,
    KeyCache,
    RawCache,
    BlockTable,
    RawBlockTable,
    CuQ,
    Lengths,
    Weight,
    Rope,
    sequences,
    ring_capacity,
    page_size,
    eps,
    stride_rt,
    stride_rd,
    stride_kp,
    stride_ks,
    stride_kd,
    stride_cp,
    stride_cs,
    stride_cd,
    stride_bs,
    stride_bp,
    stride_rs,
    stride_w,
    stride_rope_p,
    stride_rope_d,
    D: tl.constexpr,
    ROTARY: tl.constexpr,
    RATIO: tl.constexpr,
    BD: tl.constexpr,
    WIDE: tl.constexpr,
):
    row = tl.program_id(0)
    sequence = _document_ids(CuQ, row, sequences, WIDE).to(tl.int64 if WIDE else tl.int32)
    if sequence >= sequences:
        return
    start = tl.load(CuQ + sequence)
    end = tl.load(CuQ + sequence + 1)
    length = tl.load(Lengths + sequence)
    position = length - (end - row)
    prefix = position % RATIO
    if row != start and prefix != 0:
        return

    # Each completed block belongs to its first new row. Only the first CTA of a sequence
    # can need old ring members; that same CTA owns every tail store, issued after its reads.
    dims = tl.arange(0, BD)
    raw_strides = offset_strides((stride_rt, stride_rd), WIDE)
    ring_strides = offset_strides((stride_cp, stride_cs, stride_cd), WIDE)
    ring_page = tl.load(RawBlockTable + sequence * stride_rs)
    block_start = position - prefix
    if length - block_start >= RATIO:
        total = tl.full((BD,), 0, tl.float32)
        for i in range(prefix):
            slot = (block_start + i) % ring_capacity
            val = tl.load(
                RawCache + ptr_offset((ring_page, slot, dims), ring_strides), dims < D, 0
            )
            total += val.to(tl.float32)
        for i in range(RATIO - prefix):
            val = tl.load(RawKeys + ptr_offset((row + i, dims), raw_strides), dims < D, 0)
            total += val.to(tl.float32)
        out = _normalize_rotate(
            total / RATIO,
            Weight,
            Rope,
            block_start,
            dims,
            offset_strides((stride_w,), WIDE)[0],
            offset_strides((stride_rope_p, stride_rope_d), WIDE),
            eps,
            D,
            ROTARY,
            RawKeys.dtype.element_ty,
        )
        block = position // RATIO
        table_strides = offset_strides((stride_bs, stride_bp), WIDE)
        page = tl.load(BlockTable + ptr_offset((sequence, block // page_size), table_strides))
        key_strides = offset_strides((stride_kp, stride_ks, stride_kd), WIDE)
        tl.store(
            KeyCache + ptr_offset((page, block % page_size, dims), key_strides), out, dims < D
        )

    if row == start:
        tail_size = tl.minimum(length % RATIO, end - start)
        for i in range(tail_size):
            val = tl.load(RawKeys + ptr_offset((end - tail_size + i, dims), raw_strides), dims < D)
            slot = (length - tail_size + i) % ring_capacity
            tl.store(RawCache + ptr_offset((ring_page, slot, dims), ring_strides), val, dims < D)


def launch(
    raw_keys: Tensor,
    key_cache: Tensor,
    raw_cache: Tensor,
    block_table: Tensor,
    raw_block_table: Tensor,
    cu_seqlens_q: Tensor,
    seqused_k: Tensor,
    norm_weight: Tensor,
    rope_cache: Tensor,
    compress_ratio: int,
    eps: float,
) -> None:
    tokens, head_dim = raw_keys.shape
    if tokens == 0:
        return
    tensors = (
        raw_keys,
        key_cache,
        raw_cache,
        block_table,
        raw_block_table,
        cu_seqlens_q,
        seqused_k,
        norm_weight,
        rope_cache,
    )
    _key_update[(tokens,)](
        *tensors,
        seqused_k.shape[0],
        raw_cache.shape[1],
        key_cache.shape[1],
        eps,
        *raw_keys.stride(),
        *key_cache.stride(),
        *raw_cache.stride(),
        *block_table.stride(),
        raw_block_table.stride(0),
        norm_weight.stride(0),
        *rope_cache.stride(),
        D=head_dim,
        ROTARY=rope_cache.shape[1] // 2,
        RATIO=compress_ratio,
        BD=triton.next_power_of_2(head_dim),
        WIDE=requires_int64_offsets(*tensors),
        num_warps=1,
        enable_fp_fusion=False,
    )
