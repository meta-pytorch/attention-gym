# Copyright (c) 2025-2026 Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Fused Triton kernels for MXFP8 quantization, Fast Walsh-Hadamard rotations, SR, and KV cache."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from torch import Tensor

from attn_gym._backends.arch import get_device_properties
from attn_gym._backends.device import on_tensor_device
from attn_gym._backends.triton.utils import (
    configure_triton_allocator,
    grid_limit_violation,
    launch_addressed,
    offset_strides,
    ptr_offset,
)
from attn_gym.lowp.types import (
    SF_VEC_SIZE,
    MXFP8Tensor,
    RotationSpec,
    RoundingMode,
    ScaleLayout,
    ScaleRule,
)
from attn_gym.utils import cdiv

configure_triton_allocator()


_CVT_RS_CAPABILITIES = frozenset(((10, 0), (10, 3), (10, 7)))


def _has_blackwell_cvt_rs(device: torch.device) -> bool:
    """Return whether ``device`` supports PTX ``cvt.rs.satfinite.e4m3x4.f32`` (SM100/SM103/SM107)."""
    if torch.version.hip is not None or device.type != "cuda":
        return False
    props = get_device_properties(device)
    return (props.major, props.minor) in _CVT_RS_CAPABILITIES


def _check_grid(grid: tuple[int, ...], device: torch.device, num_warps: int) -> None:
    if (reason := grid_limit_violation(grid, device, num_warps)) is not None:
        raise ValueError(f"Triton launch grid {grid} exceeds device limits: {reason}")


@triton.constexpr_function
def _log2_int(n: int) -> int:
    return n.bit_length() - 1


@triton.jit
def _murmur3_u32(val, seed):
    """32-bit Murmur3 finalizer matching ``reference.rademacher_signs`` and ``_hash_u32``."""
    h = val.to(tl.uint32) * tl.cast(0x9E3779B1, tl.uint32) + seed.to(tl.uint32)
    h = (h ^ (h >> 16)) * tl.cast(0x85EBCA6B, tl.uint32)
    h = (h ^ (h >> 13)) * tl.cast(0xC2B2AE35, tl.uint32)
    return h ^ (h >> 16)


@triton.jit
def _rademacher_signs(col_idx, seed):
    """Bit-identical to ``reference.rademacher_signs``."""
    h = seed.to(tl.uint32) ^ (col_idx.to(tl.uint32) * tl.cast(0x9E3779B1, tl.uint32))
    h = (h ^ (h >> 16)) * tl.cast(0x85EBCA6B, tl.uint32)
    h = (h ^ (h >> 13)) * tl.cast(0xC2B2AE35, tl.uint32)
    h = h ^ (h >> 16)
    return tl.where((h & 1) == 0, 1.0, -1.0)


@triton.jit
def _fwht_blocks(x, ROWS: tl.constexpr, DIM: tl.constexpr, BLOCK_H: tl.constexpr):
    """Orthonormal Walsh-Hadamard transform on the last axis of ``x`` ``(ROWS, DIM)``.

    Uses log2(BLOCK_H) bit-cyclic Kronecker butterfly stages entirely in registers.
    """
    NUM_BLK: tl.constexpr = DIM // BLOCK_H
    N: tl.constexpr = ROWS * NUM_BLK
    HALF: tl.constexpr = BLOCK_H // 2
    y = tl.reshape(x, (N, BLOCK_H))
    for _ in tl.static_range(_log2_int(BLOCK_H)):
        pairs = tl.reshape(y, (N, HALF, 2))
        a, b = tl.split(pairs)
        y = tl.join(a + b, a - b)
        y = tl.trans(y, (0, 2, 1))
        y = tl.reshape(y, (N, BLOCK_H))
    inv_sqrt: tl.constexpr = 1.0 / (BLOCK_H**0.5)
    return tl.reshape(y * inv_sqrt, (ROWS, DIM))


@triton.jit
def _apply_rotation(
    x,
    seed,
    ROWS: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK_H: tl.constexpr,
    USE_RHT: tl.constexpr,
    INVERSE: tl.constexpr,
):
    if USE_RHT:
        signs = _rademacher_signs(tl.arange(0, DIM), seed)[None, :]
        if not INVERSE:
            x = x * signs
        x = _fwht_blocks(x, ROWS, DIM, BLOCK_H)
        if INVERSE:
            x = x * signs
        return x
    return _fwht_blocks(x, ROWS, DIM, BLOCK_H)


@triton.jit
def _is_nan(x):
    return ~((x <= 0.0) | (x > 0.0))


@triton.jit
def _amax_nan(x, axis: tl.constexpr, keep_dims: tl.constexpr = False):
    amax = tl.max(tl.abs(x), axis=axis, keep_dims=keep_dims)
    any_nan = tl.sum(_is_nan(x).to(tl.int32), axis=axis, keep_dims=keep_dims) > 0
    return tl.where(any_nan, float("nan"), amax)


@triton.jit
def _max_nan(x, axis: tl.constexpr):
    m = tl.max(x, axis=axis)
    any_nan = tl.sum(_is_nan(x).to(tl.int32), axis=axis) > 0
    return tl.where(any_nan, float("nan"), m)


@triton.jit
def _maximum_nan(a, b):
    return tl.where(_is_nan(a) | _is_nan(b), float("nan"), tl.maximum(a, b))


@triton.jit
def _scaled_diff(a, b, scale_log2):
    """Compute ``(a - b) * scale_log2`` without FMA cancellation or opposite-sign overflow."""
    diff = a - b
    both_finite = (a != float("inf")) & (a != -float("inf")) & (b != float("inf")) & (b != -float("inf"))
    is_inf_diff = both_finite & ((diff == float("inf")) | (diff == -float("inf")))
    return tl.where(
        scale_log2 == 0.0,
        a - a,
        tl.where(is_inf_diff, a * scale_log2 - b * scale_log2, diff * scale_log2),
    )


@triton.jit
def _mx_exponent(amax, SCALE_CEIL: tl.constexpr):
    """Signed UE8M0 exponent e in [-127, 127]; 0 for amax == 0, 127 for Inf/NaN."""
    bits = amax.to(tl.int32, bitcast=True) & 0x7FFFFFFF
    if SCALE_CEIL:
        # 2^ceil(log2(amax / 448)): 448 = 1.75 * 2^8 -> mantissa > 0.75 (0x600000)
        e = (bits >> 23) - 135 + ((bits & 0x7FFFFF) > 0x600000).to(tl.int32)
    else:
        # OCP floor: floor(log2(amax)) - 8 = (bits >> 23) - 127 - 8
        e = (bits >> 23) - 135
    e = tl.minimum(tl.maximum(e, -127), 127)
    e = tl.where((bits >> 23) == 0xFF, 127, e)
    return tl.where(amax == 0.0, 0, e)


@triton.jit
def _exp2_int(e):
    """Exact 2^e in FP32 for integer e in [-127, 127]."""
    return tl.where(e == -127, 0x400000, (e + 127) << 23).to(tl.float32, bitcast=True)


@triton.jit
def _to_e4m3_sr_hw(x, flat_idx, sr_seed, ROWS: tl.constexpr, DIM: tl.constexpr):
    """Blackwell hardware stochastic rounding ``cvt.rs.satfinite.e4m3x4.f32`` (layout-independent)."""
    Q: tl.constexpr = DIM // 4
    x_22 = tl.reshape(x, (ROWS, Q, 2, 2))
    ev, od = tl.split(x_22)  # each (ROWS, Q, 2): ev=(x0,x2), od=(x1,x3)
    x0, x2 = tl.split(ev)
    x1, x3 = tl.split(od)
    # Generate one fresh 32-bit random word (4 random bytes) per quad.
    quad_idx = tl.reshape(flat_idx, (ROWS, Q, 4))
    # Use element 0 index of each quad to seed the 32-bit hash.
    q_ev, _ = tl.split(tl.reshape(quad_idx, (ROWS, Q, 2, 2)))
    q0, _ = tl.split(q_ev)
    rbits = _murmur3_u32(q0, sr_seed)
    packed = tl.inline_asm_elementwise(
        asm="cvt.rs.satfinite.e4m3x4.f32 $0, {$4, $3, $2, $1}, $5;",
        constraints="=r,f,f,f,f,r",
        args=[x0, x1, x2, x3, rbits],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )
    b0 = (packed & 0xFF).to(tl.uint8)
    b1 = ((packed >> 8) & 0xFF).to(tl.uint8)
    b2 = ((packed >> 16) & 0xFF).to(tl.uint8)
    b3 = ((packed >> 24) & 0xFF).to(tl.uint8)
    # Reassemble (ROWS, Q, 4) -> (ROWS, DIM) in exact [b0, b1, b2, b3] order.
    p01 = tl.join(b0, b1)  # (ROWS, Q, 2)
    p23 = tl.join(b2, b3)  # (ROWS, Q, 2)
    out4 = tl.reshape(tl.trans(tl.join(p01, p23), (0, 1, 3, 2)), (ROWS, DIM))
    return out4.to(tl.float8e4nv, bitcast=True)


@triton.jit
def _to_e4m3_sr_soft(x, flat_idx, sr_seed):
    """Exact software stochastic rounding to E4M3FN for non-Blackwell GPUs."""
    ax = tl.minimum(tl.abs(x), 448.0)
    # Clamp to subnormal floor to extract exponent cleanly.
    ax_bits = tl.maximum(ax, 0.001953125).to(tl.int32, bitcast=True)
    k = tl.minimum(tl.maximum(((ax_bits >> 23) & 0xFF) - 127, -6), 8)
    step = tl.where(ax < 0.015625, 0.001953125, _exp2_int(k - 3))
    lo = tl.floor(ax / step) * step
    frac = tl.minimum(tl.maximum((ax - lo) / step, 0.0), 1.0)
    u = (_murmur3_u32(flat_idx, sr_seed) >> 8).to(tl.float32) * (1.0 / 16777216.0)
    rounded_abs = tl.where(u < frac, tl.minimum(lo + step, 448.0), lo)
    signed = tl.where(_is_nan(x), x, tl.where(x < 0.0, -rounded_abs, rounded_abs))
    return signed.to(tl.float8e4nv)


@triton.jit
def _interleaved_sf_offset(bh, m, g, rest_m, rest_k, USE_INT64_OFFSETS: tl.constexpr):
    """Element offset in SM100 ``BlockScaledBasicChunk(32)`` buffer ``(B*H, rest_m, rest_k, 32, 4, 4)``."""
    bh_w = bh.to(tl.int64) if USE_INT64_OFFSETS else bh
    m_w = m.to(tl.int64) if USE_INT64_OFFSETS else m
    g_w = g.to(tl.int64) if USE_INT64_OFFSETS else g
    rest_m_w = tl.cast(rest_m, tl.int64 if USE_INT64_OFFSETS else tl.int32)
    rest_k_w = tl.cast(rest_k, tl.int64 if USE_INT64_OFFSETS else tl.int32)
    return (
        ((bh_w * rest_m_w + m_w // 128) * rest_k_w + g_w // 4) * 512
        + (m_w % 32) * 16
        + ((m_w % 128) // 32) * 4
        + (g_w % 4)
    )


@triton.jit(do_not_specialize=["rows", "rot_seed"])
def _hadamard_kernel(
    x_ptr,
    out_ptr,
    rows,
    rot_seed,
    DIM: tl.constexpr,
    BLOCK_H: tl.constexpr,
    ROWS: tl.constexpr,
    USE_RHT: tl.constexpr,
    INVERSE: tl.constexpr,
    USE_INT64_OFFSETS: tl.constexpr,
):
    row = tl.program_id(0)
    row_w = row.to(tl.int64) if USE_INT64_OFFSETS else row
    r_idx = row_w * ROWS + tl.arange(0, ROWS)
    valid = r_idx < rows
    s_row, s_col = offset_strides((DIM, 1), USE_INT64_OFFSETS)
    offs = ptr_offset((r_idx[:, None], tl.arange(0, DIM)[None, :]), (s_row, s_col))
    x = tl.load(x_ptr + offs, mask=valid[:, None], other=0.0).to(tl.float32)
    y = _apply_rotation(x, rot_seed, ROWS, DIM, BLOCK_H, USE_RHT, INVERSE)
    tl.store(out_ptr + offs, y.to(out_ptr.dtype.element_ty), mask=valid[:, None])


@triton.jit(do_not_specialize=["rows", "S", "H", "rot_seed", "sr_seed"])
def _quantize_rows_mxfp8_kernel(
    x_ptr,
    x8_ptr,
    sf_ptr,
    hat_ptr,
    rows,
    S,
    H,
    rot_seed,
    sr_seed,
    DIM: tl.constexpr,
    ROWS: tl.constexpr,
    LAYOUT_KIND: tl.constexpr,  # 0=raw, 1=interleaved_sf, 2=per_token
    SCALE_CEIL: tl.constexpr,
    USE_SR: tl.constexpr,
    USE_HW_SR: tl.constexpr,
    USE_ROT: tl.constexpr,
    USE_RHT: tl.constexpr,
    BLOCK_H: tl.constexpr,
    WRITE_HAT: tl.constexpr,
    USE_INT64_OFFSETS: tl.constexpr,
):
    pid = tl.program_id(0)
    pid_w = pid.to(tl.int64) if USE_INT64_OFFSETS else pid
    r_idx = pid_w * ROWS + tl.arange(0, ROWS)
    valid = r_idx < rows
    s_row, s_col = offset_strides((DIM, 1), USE_INT64_OFFSETS)
    col = tl.arange(0, DIM)[None, :]
    offs = ptr_offset((r_idx[:, None], col), (s_row, s_col))
    x = tl.load(x_ptr + offs, mask=valid[:, None], other=0.0).to(tl.float32)
    if USE_ROT:
        x = _apply_rotation(x, rot_seed, ROWS, DIM, BLOCK_H, USE_RHT, False)

    NG: tl.constexpr = DIM // 32
    if LAYOUT_KIND == 2:
        # Per-token single UE8M0 scale over all DIM channels.
        amax = _amax_nan(x, axis=1)
        e = _mx_exponent(amax, SCALE_CEIL)
        inv_s = _exp2_int(-e)[:, None]
        scaled = x * inv_s
        if USE_SR:
            flat_u32 = (r_idx[:, None] * DIM + col).to(tl.uint32)
            if USE_HW_SR:
                x8 = _to_e4m3_sr_hw(scaled, flat_u32, sr_seed, ROWS, DIM)
            else:
                x8 = _to_e4m3_sr_soft(scaled, flat_u32, sr_seed)
        else:
            x8 = scaled.to(tl.float8e4nv)
        tl.store(x8_ptr + offs, x8, mask=valid[:, None])
        if WRITE_HAT:
            hat = (x8.to(tl.float32) * _exp2_int(e)[:, None]).to(tl.bfloat16)
            tl.store(hat_ptr + offs, hat, mask=valid[:, None])
        sf_offs = r_idx
        tl.store(sf_ptr + sf_offs, (e + 127).to(tl.uint8), mask=valid)
    else:
        groups = tl.reshape(x, (ROWS, NG, 32))
        e = _mx_exponent(_amax_nan(groups, axis=2), SCALE_CEIL)  # (ROWS, NG)
        scaled_g = groups * _exp2_int(-e)[:, :, None]
        scaled = tl.reshape(scaled_g, (ROWS, DIM))
        if USE_SR:
            flat_u32 = (r_idx[:, None] * DIM + col).to(tl.uint32)
            if USE_HW_SR:
                x8 = _to_e4m3_sr_hw(scaled, flat_u32, sr_seed, ROWS, DIM)
            else:
                x8 = _to_e4m3_sr_soft(scaled, flat_u32, sr_seed)
        else:
            x8 = scaled.to(tl.float8e4nv)
        tl.store(x8_ptr + offs, x8, mask=valid[:, None])
        if WRITE_HAT:
            x8_g = tl.reshape(x8.to(tl.float32), (ROWS, NG, 32))
            hat = tl.reshape(x8_g * _exp2_int(e)[:, :, None], (ROWS, DIM)).to(tl.bfloat16)
            tl.store(hat_ptr + offs, hat, mask=valid[:, None])
        g = tl.arange(0, NG)[None, :]
        if LAYOUT_KIND == 0:
            sf_s_row, sf_s_g = offset_strides((NG, 1), USE_INT64_OFFSETS)
            sf_offs = ptr_offset((r_idx[:, None], g), (sf_s_row, sf_s_g))
            tl.store(sf_ptr + sf_offs, (e + 127).to(tl.uint8), mask=valid[:, None])
        else:
            H_w, S_w = offset_strides((H, S), USE_INT64_OFFSETS)
            token = (r_idx // H_w) % S_w
            bh = (r_idx // (H_w * S_w)) * H_w + (r_idx % H_w)
            sf_offs = _interleaved_sf_offset(
                bh[:, None], token[:, None], g, tl.cdiv(S, 128), tl.cdiv(NG, 4), USE_INT64_OFFSETS
            )
            tl.store(sf_ptr + sf_offs, (e + 127).to(tl.uint8), mask=valid[:, None])


@triton.jit(do_not_specialize=["S", "H", "rot_seed", "sr_seed"])
def _quantize_keys_mxfp8_kernel(
    x_ptr,
    x8_ptr,
    sf_ptr,
    hat_ptr,
    S,
    H,
    rot_seed,
    sr_seed,
    DIM: tl.constexpr,
    LAYOUT_KIND: tl.constexpr,  # 0=raw (B, ceil(S/32), H, D), 1=interleaved_sf (MN=D, K=ceil(S/32))
    SCALE_CEIL: tl.constexpr,
    USE_SR: tl.constexpr,
    USE_HW_SR: tl.constexpr,
    USE_ROT: tl.constexpr,
    USE_RHT: tl.constexpr,
    BLOCK_H: tl.constexpr,
    WRITE_HAT: tl.constexpr,
    USE_INT64_OFFSETS: tl.constexpr,
):
    pid = tl.program_id(0)
    n_groups = tl.cdiv(S, 32)
    group = pid % n_groups
    bh = pid // n_groups
    b = bh // H
    h = bh % H
    group_w = group.to(tl.int64) if USE_INT64_OFFSETS else group
    token = group_w * 32 + tl.arange(0, 32)
    valid = (token < S)[:, None]
    channel = tl.arange(0, DIM)
    b_w = b.to(tl.int64) if USE_INT64_OFFSETS else b
    h_w = h.to(tl.int64) if USE_INT64_OFFSETS else h
    S_w = tl.cast(S, tl.int64 if USE_INT64_OFFSETS else tl.int32)
    H_w = tl.cast(H, tl.int64 if USE_INT64_OFFSETS else tl.int32)
    row_base = (b_w * S_w + token) * H_w + h_w
    offs = ptr_offset((row_base[:, None], channel[None, :]), offset_strides((DIM, 1), USE_INT64_OFFSETS))
    x = tl.load(x_ptr + offs, mask=valid, other=0.0).to(tl.float32)
    if USE_ROT:
        x = _apply_rotation(x, rot_seed, 32, DIM, BLOCK_H, USE_RHT, False)
    e = _mx_exponent(_amax_nan(x, axis=0), SCALE_CEIL)  # (DIM,)
    scaled = x * _exp2_int(-e)[None, :]
    if USE_SR:
        flat_u32 = (row_base[:, None] * DIM + channel[None, :]).to(tl.uint32)
        if USE_HW_SR:
            x8 = _to_e4m3_sr_hw(scaled, flat_u32, sr_seed, 32, DIM)
        else:
            x8 = _to_e4m3_sr_soft(scaled, flat_u32, sr_seed)
    else:
        x8 = scaled.to(tl.float8e4nv)
    tl.store(x8_ptr + offs, x8, mask=valid)
    if WRITE_HAT:
        hat = (x8.to(tl.float32) * _exp2_int(e)[None, :]).to(tl.bfloat16)
        tl.store(hat_ptr + offs, hat, mask=valid)
    if LAYOUT_KIND == 0:
        n_groups = tl.cdiv(S, 32)
        ng_w = tl.cast(n_groups, tl.int64 if USE_INT64_OFFSETS else tl.int32)
        sf_row = (b_w * ng_w + group_w) * H_w + h_w
        sf_offs = ptr_offset((sf_row, channel), offset_strides((DIM, 1), USE_INT64_OFFSETS))
        tl.store(sf_ptr + sf_offs, (e + 127).to(tl.uint8))
    else:
        sf_offs = _interleaved_sf_offset(
            bh, channel, group, tl.cdiv(DIM, 128), tl.cdiv(tl.cdiv(S, 32), 4), USE_INT64_OFFSETS
        )
        tl.store(sf_ptr + sf_offs, (e + 127).to(tl.uint8))


@triton.jit(
    do_not_specialize=[
        "S_new",
        "max_S",
        "H_kv",
        "page_size",
        "max_pages",
        "num_pages",
        "rot_seed",
    ]
)
def _kv_cache_update_mxfp8_kernel(
    k_in_ptr,
    v_in_ptr,
    k_data_ptr,
    k_sf_ptr,
    v_data_ptr,
    v_sf_ptr,
    seqlens_ptr,
    block_table_ptr,
    S_new,
    max_S,
    H_kv,
    page_size,
    max_pages,
    num_pages,
    rot_seed,
    DIM: tl.constexpr,
    V_PER_TOKEN: tl.constexpr,
    IS_PAGED: tl.constexpr,
    ROT_K: tl.constexpr,
    ROT_V: tl.constexpr,
    USE_RHT: tl.constexpr,
    BLOCK_H: tl.constexpr,
    SCALE_CEIL: tl.constexpr,
    USE_INT64_OFFSETS: tl.constexpr,
):
    """Fused [RHT] + MXFP8 quantize + scatter into contiguous or paged KV cache.

    Grid: ``(B * S_new * H_kv,)``. One program quantizes 1 token-head pair (k, v) in registers.
    Capture-safe: reads dynamic ``cache_seqlens[b]`` on device without host syncs.
    """
    pid = tl.program_id(0)
    pid_w = pid.to(tl.int64) if USE_INT64_OFFSETS else pid
    h = pid_w % H_kv
    bs = pid_w // H_kv
    s_local = bs % S_new
    b = bs // S_new
    start_pos = tl.load(seqlens_ptr + b).to(tl.int64 if USE_INT64_OFFSETS else tl.int32)
    dst_pos = start_pos + s_local

    col = tl.arange(0, DIM)
    in_offs = ptr_offset((pid_w, col), offset_strides((DIM, 1), USE_INT64_OFFSETS))
    k_row = tl.load(k_in_ptr + in_offs).to(tl.float32)
    v_row = tl.load(v_in_ptr + in_offs).to(tl.float32)

    if ROT_K:
        k_row = tl.reshape(
            _apply_rotation(tl.reshape(k_row, (1, DIM)), rot_seed, 1, DIM, BLOCK_H, USE_RHT, False),
            (DIM,),
        )
    if ROT_V:
        v_row = tl.reshape(
            _apply_rotation(tl.reshape(v_row, (1, DIM)), rot_seed, 1, DIM, BLOCK_H, USE_RHT, False),
            (DIM,),
        )

    mS_w = tl.cast(max_S, tl.int64 if USE_INT64_OFFSETS else tl.int32)
    H_w = tl.cast(H_kv, tl.int64 if USE_INT64_OFFSETS else tl.int32)
    if IS_PAGED:
        np_w = tl.cast(num_pages, tl.int64 if USE_INT64_OFFSETS else tl.int32)
        page_idx = dst_pos // page_size
        slot_idx = dst_pos % page_size
        in_table = (dst_pos >= 0) & (dst_pos < mS_w) & (page_idx < max_pages)
        bt_offs = ptr_offset((b, page_idx), offset_strides((max_pages, 1), USE_INT64_OFFSETS))
        phys_page = tl.load(block_table_ptr + bt_offs, mask=in_table, other=-1).to(
            tl.int64 if USE_INT64_OFFSETS else tl.int32
        )
        in_bounds = in_table & (phys_page >= 0) & (phys_page < np_w)
        phys_safe = tl.where(in_bounds, phys_page, 0)
        ps_w = tl.cast(page_size, tl.int64 if USE_INT64_OFFSETS else tl.int32)
        dst_row = (phys_safe * ps_w + slot_idx) * H_w + h
    else:
        in_bounds = (dst_pos >= 0) & (dst_pos < mS_w)
        dst_row = (b * mS_w + dst_pos) * H_w + h

    dst_offs = ptr_offset((dst_row, col), offset_strides((DIM, 1), USE_INT64_OFFSETS))
    NG: tl.constexpr = DIM // 32
    g = tl.arange(0, NG)
    sf_dst_offs = ptr_offset((dst_row, g), offset_strides((NG, 1), USE_INT64_OFFSETS))

    # Quantize K along head_dim in 32-element MX blocks.
    k_g = tl.reshape(k_row, (NG, 32))
    ek = _mx_exponent(_amax_nan(k_g, axis=1), SCALE_CEIL)
    k8 = tl.reshape(k_g * _exp2_int(-ek)[:, None], (DIM,)).to(tl.float8e4nv)
    tl.store(k_data_ptr + dst_offs, k8, mask=in_bounds)
    tl.store(k_sf_ptr + sf_dst_offs, (ek + 127).to(tl.uint8), mask=in_bounds)

    # Quantize V: either per-token (1 E8M0 scale) or head_dim (NG E8M0 scales).
    if V_PER_TOKEN:
        ev = _mx_exponent(_amax_nan(v_row, axis=0), SCALE_CEIL)
        v8 = (v_row * _exp2_int(-ev)).to(tl.float8e4nv)
        tl.store(v_data_ptr + dst_offs, v8, mask=in_bounds)
        tl.store(v_sf_ptr + dst_row, (ev + 127).to(tl.uint8), mask=in_bounds)
    else:
        v_g = tl.reshape(v_row, (NG, 32))
        ev = _mx_exponent(_amax_nan(v_g, axis=1), SCALE_CEIL)
        v8 = tl.reshape(v_g * _exp2_int(-ev)[:, None], (DIM,)).to(tl.float8e4nv)
        tl.store(v_data_ptr + dst_offs, v8, mask=in_bounds)
        tl.store(v_sf_ptr + sf_dst_offs, (ev + 127).to(tl.uint8), mask=in_bounds)


def _interleaved_buffer(batch: int, nheads: int, mn: int, sf_k: int, device: torch.device) -> Tensor:
    rest_m, rest_k = math.ceil(mn / 128), math.ceil(sf_k / 4)
    alloc = torch.zeros if (mn % 128 or sf_k % 4) else torch.empty
    return alloc((batch, nheads, rest_m, rest_k, 32, 4, 4), dtype=torch.uint8, device=device)


def triton_hadamard_transform(
    x: Tensor,
    *,
    block_size: int | None = None,
    kind: str = "rht",
    seed: int = 0,
    inverse: bool = False,
) -> Tensor:
    """Fused Triton orthonormal Walsh-Hadamard / RHT along the last dimension."""
    dim = x.shape[-1]
    if kind not in ("hadamard", "rht"):
        raise ValueError(f"kind must be 'hadamard' or 'rht', got {kind!r}")
    blk = dim if block_size is None else block_size
    if dim not in (32, 64, 128, 256) or blk not in (32, 64, 128, 256) or dim % blk != 0:
        raise ValueError(
            f"triton_hadamard_transform requires dim and block_size in {{32,64,128,256}}, got dim={dim}, block_size={blk}"
        )
    x_contig = x.contiguous()
    out = torch.empty_like(x_contig)
    rows = x_contig.numel() // dim
    if rows == 0:
        return out
    rows_per_prog = 16 if dim <= 128 else 8
    grid = (cdiv(rows, rows_per_prog),)
    _check_grid(grid, x_contig.device, 4)
    with on_tensor_device(x_contig):
        launch_addressed(
            _hadamard_kernel[grid],
            x_contig,
            out,
            rows,
            int(seed) & 0xFFFFFFFF,
            DIM=dim,
            BLOCK_H=blk,
            ROWS=rows_per_prog,
            USE_RHT=(kind == "rht"),
            INVERSE=inverse,
            num_warps=4,
        )
    return out


def triton_quantize_rows_mxfp8(
    x: Tensor,
    *,
    layout: ScaleLayout = "raw",
    scale_rule: ScaleRule = "ceil",
    rounding: RoundingMode = "rtn",
    seed: int = 0,
    rotation: RotationSpec | None = None,
    return_dequant: bool = False,
) -> tuple[MXFP8Tensor, Tensor | None]:
    """Single-pass Triton [optional RHT] + MXFP8 quantization along the last dim (head_dim)."""
    if scale_rule not in ("ceil", "floor"):
        raise ValueError(f"scale_rule must be 'ceil' or 'floor', got {scale_rule!r}")
    if rounding not in ("rtn", "sr"):
        raise ValueError(f"rounding must be 'rtn' or 'sr', got {rounding!r}")
    x_c = x.contiguous()
    dim = x_c.shape[-1]
    if dim not in (32, 64, 128, 256):
        raise ValueError(f"triton_quantize_rows_mxfp8 supports head_dim in {{32,64,128,256}}, got {dim}")
    if layout == "interleaved_sf" and x_c.ndim != 4:
        raise ValueError("interleaved_sf layout requires 4-D (B, S, H, D) tensors")

    use_rot = rotation is not None and rotation.mode != "none"
    blk = rotation.resolve_block_size(dim) if use_rot else dim
    use_rht = (rotation.kind == "rht") if use_rot else False
    rot_seed = (int(rotation.seed) & 0xFFFFFFFF) if use_rot else 0

    x8 = torch.empty(x_c.shape, dtype=torch.float8_e4m3fn, device=x_c.device)
    hat = torch.empty(x_c.shape, dtype=torch.bfloat16, device=x_c.device) if return_dequant else x8

    if layout == "raw":
        sf_u8 = torch.empty((*x_c.shape[:-1], dim // SF_VEC_SIZE), dtype=torch.uint8, device=x_c.device)
        layout_kind = 0
        S, H = 1, 1
    elif layout == "interleaved_sf":
        b, S, H, _ = x_c.shape
        sf_u8 = _interleaved_buffer(b, H, S, dim // SF_VEC_SIZE, x_c.device)
        layout_kind = 1
    elif layout == "per_token":
        sf_u8 = torch.empty(x_c.shape[:-1], dtype=torch.uint8, device=x_c.device)
        layout_kind = 2
        S, H = 1, 1
    else:
        raise ValueError(f"unsupported layout: {layout!r}")

    rows = x_c.numel() // dim
    if rows > 0:
        rows_per_prog = 16 if dim <= 128 else 8
        grid = (cdiv(rows, rows_per_prog),)
        _check_grid(grid, x_c.device, 4)
        with on_tensor_device(x_c):
            launch_addressed(
                _quantize_rows_mxfp8_kernel[grid],
                x_c,
                x8,
                sf_u8,
                hat,
                rows,
                S,
                H,
                rot_seed,
                int(seed) & 0xFFFFFFFF,
                DIM=dim,
                ROWS=rows_per_prog,
                LAYOUT_KIND=layout_kind,
                SCALE_CEIL=(scale_rule == "ceil"),
                USE_SR=(rounding == "sr"),
                USE_HW_SR=_has_blackwell_cvt_rs(x_c.device),
                USE_ROT=use_rot,
                USE_RHT=use_rht,
                BLOCK_H=blk,
                WRITE_HAT=return_dequant,
                num_warps=4,
            )
    mx = MXFP8Tensor(
        data=x8,
        scale=sf_u8.view(torch.float8_e8m0fnu),
        axis=x_c.ndim - 1,
        layout=layout,
        scale_rule=scale_rule,
        rotation=rotation if use_rot else None,
    )
    return mx, (hat if return_dequant else None)


def triton_quantize_keys_mxfp8(
    v: Tensor,
    *,
    layout: ScaleLayout = "interleaved_sf",
    scale_rule: ScaleRule = "ceil",
    rounding: RoundingMode = "rtn",
    seed: int = 0,
    rotation: RotationSpec | None = None,
    return_dequant: bool = False,
) -> tuple[MXFP8Tensor, Tensor | None]:
    """Single-pass Triton [optional RHT] + MXFP8 quantization along sequence axis (axis=1)."""
    if scale_rule not in ("ceil", "floor"):
        raise ValueError(f"scale_rule must be 'ceil' or 'floor', got {scale_rule!r}")
    if rounding not in ("rtn", "sr"):
        raise ValueError(f"rounding must be 'rtn' or 'sr', got {rounding!r}")
    if v.ndim != 4:
        raise ValueError(f"triton_quantize_keys_mxfp8 expects 4-D (B, S, H, D), got {tuple(v.shape)}")
    v_c = v.contiguous()
    b, s, h, dim = v_c.shape
    if dim not in (32, 64, 128, 256):
        raise ValueError(f"triton_quantize_keys_mxfp8 supports head_dim in {{32,64,128,256}}, got {dim}")
    if layout not in ("raw", "interleaved_sf"):
        raise ValueError(f"key-axis quantization requires raw or interleaved_sf layout, got {layout!r}")

    use_rot = rotation is not None and rotation.mode != "none"
    blk = rotation.resolve_block_size(dim) if use_rot else dim
    use_rht = (rotation.kind == "rht") if use_rot else False
    rot_seed = (int(rotation.seed) & 0xFFFFFFFF) if use_rot else 0

    v8 = torch.empty(v_c.shape, dtype=torch.float8_e4m3fn, device=v_c.device)
    hat = torch.empty(v_c.shape, dtype=torch.bfloat16, device=v_c.device) if return_dequant else v8
    sf_k = math.ceil(s / SF_VEC_SIZE)
    if layout == "raw":
        sf_u8 = torch.empty((b, sf_k, h, dim), dtype=torch.uint8, device=v_c.device)
        layout_kind = 0
    else:
        sf_u8 = _interleaved_buffer(b, h, dim, sf_k, v_c.device)
        layout_kind = 1

    if b > 0 and s > 0 and h > 0:
        grid = (cdiv(s, SF_VEC_SIZE) * b * h,)
        _check_grid(grid, v_c.device, 4)
        with on_tensor_device(v_c):
            launch_addressed(
                _quantize_keys_mxfp8_kernel[grid],
                v_c,
                v8,
                sf_u8,
                hat,
                s,
                h,
                rot_seed,
                int(seed) & 0xFFFFFFFF,
                DIM=dim,
                LAYOUT_KIND=layout_kind,
                SCALE_CEIL=(scale_rule == "ceil"),
                USE_SR=(rounding == "sr"),
                USE_HW_SR=_has_blackwell_cvt_rs(v_c.device),
                USE_ROT=use_rot,
                USE_RHT=use_rht,
                BLOCK_H=blk,
                WRITE_HAT=return_dequant,
                num_warps=4,
            )
    mx = MXFP8Tensor(
        data=v8,
        scale=sf_u8.view(torch.float8_e8m0fnu),
        axis=1,
        layout=layout,
        scale_rule=scale_rule,
        rotation=rotation if use_rot else None,
    )
    return mx, (hat if return_dequant else None)


def triton_kv_cache_update_mxfp8(
    k_new: Tensor,
    v_new: Tensor,
    k_data: Tensor,
    k_scale: Tensor,
    v_data: Tensor,
    v_scale: Tensor,
    cache_seqlens: Tensor,
    *,
    v_per_token: bool,
    block_table: Tensor | None = None,
    max_seqlen: int | None = None,
    rotation: RotationSpec | None = None,
    scale_rule: ScaleRule = "ceil",
) -> None:
    """Fused [optional RHT] + MXFP8 quantize + scatter into contiguous or paged KV cache."""
    k_c = k_new.contiguous()
    v_c = v_new.contiguous()
    seqlens_c = cache_seqlens.contiguous()
    b, s_new, h_kv, dim = k_c.shape
    if b == 0 or s_new == 0:
        return
    is_paged = block_table is not None
    rot = rotation if rotation is not None else RotationSpec()
    blk = rot.resolve_block_size(dim) if (rot.rotates_qk or rot.rotates_v) else dim
    page_size = k_data.shape[1] if is_paged else 1
    max_pages = block_table.shape[1] if is_paged else 1
    num_pages = k_data.shape[0] if is_paged else 1
    max_s = int(max_seqlen) if max_seqlen is not None else (max_pages * page_size if is_paged else k_data.shape[1])
    bt_arg = block_table.contiguous() if is_paged else seqlens_c
    grid = (b * s_new * h_kv,)
    _check_grid(grid, k_c.device, 4)
    with on_tensor_device(k_c):
        launch_addressed(
            _kv_cache_update_mxfp8_kernel[grid],
            k_c,
            v_c,
            k_data,
            k_scale.view(torch.uint8),
            v_data,
            v_scale.view(torch.uint8),
            seqlens_c,
            bt_arg,
            s_new,
            max_s,
            h_kv,
            page_size,
            max_pages,
            num_pages,
            int(rot.seed) & 0xFFFFFFFF,
            DIM=dim,
            V_PER_TOKEN=v_per_token,
            IS_PAGED=is_paged,
            ROT_K=rot.rotates_qk,
            ROT_V=rot.rotates_v,
            USE_RHT=(rot.kind == "rht"),
            BLOCK_H=blk,
            SCALE_CEIL=(scale_rule == "ceil"),
            num_warps=4,
        )
