# Copyright (c) 2025-2026 Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Split-KV reduction epilogue for ``MXFP8DecodeKernel``."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

from attn_gym._backends.triton.utils import (
    configure_triton_allocator,
    launch_addressed,
    offset_strides,
    ptr_offset,
)
from attn_gym.lowp.impl.triton_quant import (
    _is_nan,
    _max_nan,
    _maximum_nan,
    _scaled_diff,
)

configure_triton_allocator()


@triton.jit(do_not_specialize=["H_kv", "qpk", "num_splits"])
def _combine_splits_kernel(
    o_part_ptr,
    m_part_ptr,
    l_part_ptr,
    o_out_ptr,
    lse_out_ptr,
    H_kv,
    qpk,
    num_splits,
    softmax_scale,
    DIM: tl.constexpr,
    BLOCK_S: tl.constexpr,
    USE_INT64_OFFSETS: tl.constexpr,
):
    pid = tl.program_id(0)
    pid_w = pid.to(tl.int64) if USE_INT64_OFFSETS else pid
    qpk_w, hkv_w, ns_w = offset_strides((qpk, H_kv, num_splits), USE_INT64_OFFSETS)
    qh_local = pid_w % qpk_w
    bhkv = pid_w // qpk_w
    h_kv = bhkv % hkv_w
    b = bhkv // hkv_w
    h_global = h_kv * qpk_w + qh_local
    H_q = hkv_w * qpk_w

    stat_base = ((b * hkv_w + h_kv) * ns_w) * qpk_w + qh_local
    col = tl.arange(0, DIM)
    dim_w = tl.cast(DIM, tl.int64 if USE_INT64_OFFSETS else tl.int32)
    s_offs = tl.arange(0, BLOCK_S)
    s_w = s_offs.to(tl.int64) if USE_INT64_OFFSETS else s_offs

    if num_splits <= BLOCK_S:
        s_mask = s_offs < num_splits
        m_vec = tl.load(
            m_part_ptr + stat_base + s_w * qpk_w,
            mask=s_mask,
            other=-float("inf"),
        )
        l_vec = tl.load(
            l_part_ptr + stat_base + s_w * qpk_w,
            mask=s_mask,
            other=0.0,
        )
        max_m = _max_nan(m_vec, axis=0)
        l_has_nan = _is_nan(_max_nan(l_vec, axis=0))
        has_valid = max_m != -float("inf")
        w = tl.where(
            s_mask & has_valid & (m_vec != -float("inf")) & (l_vec > 0.0),
            l_vec * tl.exp(_scaled_diff(m_vec, max_m, softmax_scale)),
            0.0,
        )
        o_offs = (stat_base + s_w[:, None] * qpk_w) * dim_w + col[None, :]
        o_mat = tl.load(o_part_ptr + o_offs, mask=s_mask[:, None], other=0.0)
        acc = tl.sum(w[:, None] * o_mat, axis=0)
        denom = tl.sum(w, axis=0)
    else:
        max_m = -float("inf")
        l_has_nan = False
        for s0 in range(0, num_splits, BLOCK_S):
            s_idx = s0 + s_offs
            s_mask = s_idx < num_splits
            s_idx_w = (s0 + s_w) if USE_INT64_OFFSETS else s_idx
            m_vals = tl.load(
                m_part_ptr + stat_base + s_idx_w * qpk_w,
                mask=s_mask,
                other=-float("inf"),
            )
            l_vals = tl.load(
                l_part_ptr + stat_base + s_idx_w * qpk_w,
                mask=s_mask,
                other=0.0,
            )
            max_m = _maximum_nan(max_m, _max_nan(m_vals, axis=0))
            l_has_nan = l_has_nan | _is_nan(_max_nan(l_vals, axis=0))
        acc = tl.zeros((DIM,), dtype=tl.float32)
        denom = 0.0
        has_valid = max_m != -float("inf")
        for s0 in range(0, num_splits, BLOCK_S):
            s_idx = s0 + s_offs
            s_mask = s_idx < num_splits
            s_idx_w = (s0 + s_w) if USE_INT64_OFFSETS else s_idx
            m_vec = tl.load(
                m_part_ptr + stat_base + s_idx_w * qpk_w,
                mask=s_mask,
                other=-float("inf"),
            )
            l_vec = tl.load(
                l_part_ptr + stat_base + s_idx_w * qpk_w,
                mask=s_mask,
                other=0.0,
            )
            w = tl.where(
                s_mask & has_valid & (m_vec != -float("inf")) & (l_vec > 0.0),
                l_vec * tl.exp(_scaled_diff(m_vec, max_m, softmax_scale)),
                0.0,
            )
            o_offs = (stat_base + s_idx_w[:, None] * qpk_w) * dim_w + col[None, :]
            o_mat = tl.load(o_part_ptr + o_offs, mask=s_mask[:, None], other=0.0)
            acc += tl.sum(w[:, None] * o_mat, axis=0)
            denom += tl.sum(w, axis=0)

    row_nan = _is_nan(max_m) | _is_nan(denom) | l_has_nan
    inv_denom = tl.where(row_nan, float("nan"), tl.where(denom > 0.0, 1.0 / denom, 0.0))
    out_vals = tl.where(row_nan, float("nan"), acc * inv_denom)
    out_row = b * H_q + h_global
    out_off = ptr_offset((out_row, col), offset_strides((DIM, 1), USE_INT64_OFFSETS))
    tl.store(o_out_ptr + out_off, out_vals.to(o_out_ptr.dtype.element_ty))
    final_lse = tl.where(
        row_nan,
        float("nan"),
        tl.where(denom > 0.0, max_m * softmax_scale + tl.log(denom), -float("inf")),
    )
    tl.store(lse_out_ptr + out_row, final_lse)


@torch.library.custom_op("attn_gym::lowp_combine_splits", mutates_args=())
def _combine_splits_op(
    o_partial: Tensor,
    m_partial: Tensor,
    l_partial: Tensor,
    out_dtype: torch.dtype,
    softmax_scale: float,
) -> tuple[Tensor, Tensor]:
    """Reduce contiguous Split-KV partials into (B, 1, H_q, D) and (B, H_q, 1).

    Empty splits must store finite zeros in ``o_partial`` (as written by ``MXFP8DecodeKernel``)
    so masked terms never form ``0 * NaN``.
    """
    o_c = o_partial.contiguous()
    m_c = m_partial.contiguous()
    l_c = l_partial.contiguous()
    b, h_kv, num_splits, qpk, d = o_c.shape
    h_q = h_kv * qpk
    out = torch.empty((b, 1, h_q, d), dtype=out_dtype, device=o_c.device)
    lse = torch.empty((b, h_q, 1), dtype=torch.float32, device=o_c.device)
    if b > 0 and h_q > 0:
        grid = (b * h_q,)
        block_s = 16 if num_splits <= 16 else 32
        with torch.cuda.device(o_c.device):
            launch_addressed(
                _combine_splits_kernel[grid],
                o_c,
                m_c,
                l_c,
                out,
                lse,
                h_kv,
                qpk,
                num_splits,
                float(softmax_scale),
                DIM=d,
                BLOCK_S=block_s,
                num_warps=2,
            )
    return out, lse


@_combine_splits_op.register_fake
def _combine_splits_fake(
    o_partial: Tensor,
    m_partial: Tensor,
    l_partial: Tensor,
    out_dtype: torch.dtype,
    softmax_scale: float,
) -> tuple[Tensor, Tensor]:
    _ = (m_partial, l_partial, softmax_scale)
    b, h_kv, _num_splits, qpk, d = o_partial.shape
    h_q = h_kv * qpk
    return (
        torch.empty((b, 1, h_q, d), dtype=out_dtype, device=o_partial.device),
        torch.empty((b, h_q, 1), dtype=torch.float32, device=o_partial.device),
    )


def combine_splits(
    o_partial: Tensor,
    m_partial: Tensor,
    l_partial: Tensor,
    out_dtype: torch.dtype,
    *,
    softmax_scale: float = 1.0,
) -> tuple[Tensor, Tensor]:
    """Reduce Split-KV partials (separate raw max and sum) into (B, 1, H_q, D) and (B, H_q, 1)."""
    return _combine_splits_op(o_partial, m_partial, l_partial, out_dtype, float(softmax_scale))
