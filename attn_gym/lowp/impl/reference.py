# Copyright (c) 2025-2026 Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""FP64/FP32 numerical reference and emulator for MXFP8 attention, rotations, SR, and KV caches."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor

from attn_gym.lowp.types import (
    E4M3_MAX,
    SF_VEC_SIZE,
    FP8Tensor,
    MXFP8Tensor,
    PvNormalizer,
    PvPrecision,
    RotationSpec,
    RoundingMode,
    ScaleLayout,
    ScaleRule,
)

LOG2E = math.log2(math.e)
BAND_ROWS = 256
BAND_BLOCK_N = 128


def rademacher_signs(dim: int, seed: int, device: torch.device | str) -> Tensor:
    """Deterministic +-1.0 float32 Rademacher vector matching the Triton inline bit hash.

    Uses a 32-bit Murmur3 finalizer over ``(seed ^ (idx * 0x9E3779B1))`` so host reference and
    device Triton/CuTe kernels produce bit-identical signs without extra HBM traffic.
    """
    idx = torch.arange(dim, device=device, dtype=torch.int64)
    h = ((int(seed) & 0xFFFFFFFF) ^ ((idx * 0x9E3779B1) & 0xFFFFFFFF)) & 0xFFFFFFFF
    h = ((h ^ (h >> 16)) * 0x85EBCA6B) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 0xC2B2AE35) & 0xFFFFFFFF
    h = (h ^ (h >> 16)) & 0xFFFFFFFF
    return torch.where((h & 1) == 0, 1.0, -1.0).to(torch.float32)


def hadamard_matrix(block_size: int, device: torch.device | str, dtype: torch.dtype) -> Tensor:
    """Orthonormal Walsh-Hadamard matrix H / sqrt(block_size) of shape ``(block_size, block_size)``."""
    if block_size <= 0 or (block_size & (block_size - 1)) != 0:
        raise ValueError(f"block_size must be a power of 2, got {block_size}")
    h = torch.ones((1, 1), device=device, dtype=torch.float64)
    while h.shape[0] < block_size:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return (h / math.sqrt(block_size)).to(dtype)


def ref_hadamard_transform(
    x: Tensor,
    *,
    block_size: int | None = None,
    kind: str = "rht",
    seed: int = 0,
    inverse: bool = False,
) -> Tensor:
    """Exact FP64 orthonormal Walsh-Hadamard (or Randomized Hadamard) transform along last dim.

    Forward RHT computes ``(x * signs) @ H``; inverse computes ``(y @ H) * signs`` so
    ``inverse(forward(x)) == x`` (up to floating-point rounding) since ``H^T = H`` and
    ``diag(signs)^2 = I``.
    """
    dim = x.shape[-1]
    blk = dim if block_size is None else block_size
    if blk <= 0 or (blk & (blk - 1)) != 0 or dim % blk != 0:
        raise ValueError(f"last dim {dim} must be divisible by power-of-2 block_size {blk}")
    orig_dtype = x.dtype
    y = x.to(torch.float64)
    signs = rademacher_signs(dim, seed, x.device).to(torch.float64) if kind == "rht" else None
    if signs is not None and not inverse:
        y = y * signs
    h = hadamard_matrix(blk, x.device, torch.float64)
    y = y.unflatten(-1, (dim // blk, blk)) @ h
    y = y.flatten(-2)
    if signs is not None and inverse:
        y = y * signs
    return y.to(orig_dtype)


def ref_mx_exponent(amax: Tensor, scale_rule: ScaleRule = "ceil") -> Tensor:
    """Compute signed UE8M0 exponent ``e`` in ``[-127, 127]`` for group absolute maxima.

    - ``"ceil"`` (FlashAttention / TML default): ``ceil(log2(amax / 448))``, zero-group -> 0.
    - ``"floor"`` (OCP MX v1.0): ``floor(log2(amax)) - 8``, zero-group -> 0.
    """
    amax_f64 = amax.to(torch.float64)
    mantissa, exponent = torch.frexp(amax_f64)
    if scale_rule == "ceil":
        # 448 = 0.875 * 2^9; frexp returns mantissa in [0.5, 1.0).
        e = (exponent - 9 + (mantissa > 0.875).to(torch.int32)).clamp(-127, 127)
    elif scale_rule == "floor":
        # floor(log2(amax)) = exponent - 1; E4M3 max exponent is 8 -> e = exponent - 9.
        e = (exponent - 9).clamp(-127, 127)
    else:
        raise ValueError(f"unknown scale_rule: {scale_rule!r}")
    e = torch.where(~torch.isfinite(amax_f64), torch.full_like(e, 127), e)
    return torch.where(amax_f64 == 0.0, torch.zeros_like(e), e).to(torch.int32)


def _hash_u32(indices: Tensor, seed: int) -> Tensor:
    """Deterministic 32-bit unsigned hash (returned as int64 in [0, 2^32))."""
    s = int(seed) & 0xFFFFFFFF
    h = (indices.to(torch.int64) * 0x9E3779B1 + s) & 0xFFFFFFFF
    h = ((h ^ (h >> 16)) * 0x85EBCA6B) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 0xC2B2AE35) & 0xFFFFFFFF
    return (h ^ (h >> 16)) & 0xFFFFFFFF


def ref_stochastic_round_e4m3(x: Tensor, seed: int = 0) -> Tensor:
    """Exact unbiased stochastic rounding from FP32/FP64 to ``float8_e4m3fn``.

    Uses 23-bit uniform random draws derived deterministically from flat index and ``seed``.
    Values outside ``[-448, 448]`` saturate to ``+-448``; exact E4M3 values are preserved;
    subnormals (multiples of ``2^-9``) and normals bracket to exact adjacent E4M3 values.
    """
    x_f64 = x.to(torch.float64)
    sign = torch.sign(x_f64)
    ax = x_f64.abs().clamp(max=E4M3_MAX)
    # Compute ULP spacing of E4M3FN at |x|:
    # Subnormals: |x| < 2^-6 -> step = 2^-9; Normals: 2^k <= |x| < 2^(k+1) -> step = 2^(k-3).
    _, exp_frexp = torch.frexp(ax.clamp(min=2.0**-9))
    k = (exp_frexp - 1).clamp(min=-6, max=8)
    step = torch.where(
        ax < 2.0**-6, torch.full_like(ax, 2.0**-9), torch.exp2((k - 3).to(torch.float64))
    )
    lo = torch.floor(ax / step) * step
    frac = ((ax - lo) / step).clamp(0.0, 1.0)
    flat_idx = torch.arange(x.numel(), device=x.device, dtype=torch.int64).reshape(x.shape)
    u = (_hash_u32(flat_idx, seed) >> 8).to(torch.float64) * (2.0**-24)
    rounded_abs = torch.where(u < frac, (lo + step).clamp(max=E4M3_MAX), lo)
    out = torch.where(torch.isnan(x_f64), x_f64, sign * rounded_abs)
    return out.to(torch.float8_e4m3fn)


def ref_interleave_sf(sf: Tensor) -> Tensor:
    """Interleave UE8M0 scales ``(B, MN, H, sf_k)`` into SM100 ``BlockScaledBasicChunk(32)``.

    Matches ``flash_attn.cute.blockscaled_utils.interleave_sf`` byte-for-byte:
    output shape ``(B, H, ceil(MN/128), ceil(sf_k/4), 32, 4, 4)``, zero-padded.
    """
    if sf.ndim != 4:
        raise ValueError(f"interleave_sf expects 4-D (B, MN, H, sf_k), got {tuple(sf.shape)}")
    b, mn, h, sf_k = sf.shape
    rest_m = math.ceil(mn / 128)
    rest_k = math.ceil(sf_k / 4)
    raw = sf.view(torch.uint8).permute(0, 2, 1, 3).contiguous()  # (B, H, MN, sf_k)
    pad_m = rest_m * 128 - mn
    pad_k = rest_k * 4 - sf_k
    if pad_m or pad_k:
        raw = F.pad(raw, (0, pad_k, 0, pad_m), value=0)
    # (B, H, rest_m, 4, 32, rest_k, 4) -> (B, H, rest_m, rest_k, 32, 4, 4)
    out = raw.reshape(b, h, rest_m, 4, 32, rest_k, 4).permute(0, 1, 2, 5, 4, 3, 6).contiguous()
    return out.view(torch.float8_e8m0fnu)


def ref_deinterleave_sf(sf: Tensor, batch: int, mn: int, nheads: int, sf_k: int) -> Tensor:
    """Inverse of :func:`ref_interleave_sf`, returning raw ``(B, MN, H, sf_k)`` UE8M0."""
    rest_m = math.ceil(mn / 128)
    rest_k = math.ceil(sf_k / 4)
    t = sf.view(torch.uint8).reshape(batch, nheads, rest_m, rest_k, 32, 4, 4)
    raw = t.permute(0, 1, 2, 5, 4, 3, 6).reshape(batch, nheads, rest_m * 128, rest_k * 4)
    raw = raw[:, :, :mn, :sf_k].permute(0, 2, 1, 3).contiguous()
    return raw.view(torch.float8_e8m0fnu)


def ref_quantize_mxfp8(
    x: Tensor,
    *,
    axis: int = -1,
    layout: ScaleLayout = "raw",
    scale_rule: ScaleRule = "ceil",
    rounding: RoundingMode = "rtn",
    seed: int = 0,
    rotation: RotationSpec | None = None,
) -> MXFP8Tensor:
    """Exact FP64 reference MXFP8 quantization with optional rotation and stochastic rounding."""
    norm_axis = axis % x.ndim
    work = x
    rotated = False
    if rotation is not None and rotation.mode != "none":
        blk = rotation.resolve_block_size(x.shape[-1])
        work = ref_hadamard_transform(
            work.to(torch.float64),
            block_size=blk,
            kind=rotation.kind,
            seed=rotation.seed,
            inverse=False,
        )
        rotated = True

    if layout == "per_token":
        # One UE8M0 scale per slice along the last dimension (head_dim).
        if norm_axis != x.ndim - 1:
            raise ValueError("layout='per_token' requires axis=-1")
        xf = work.to(torch.float64)
        amax = xf.abs().amax(dim=-1, keepdim=True)
        exp = ref_mx_exponent(amax, scale_rule=scale_rule)
        scale_f = torch.exp2(exp.to(torch.float64))
        scaled = (xf / scale_f).clamp(-E4M3_MAX, E4M3_MAX)
        if rounding == "sr":
            data = ref_stochastic_round_e4m3(scaled, seed=seed)
        else:
            data = scaled.to(torch.float32).to(torch.float8_e4m3fn)
        sf = (exp + 127).to(torch.uint8).view(torch.float8_e8m0fnu).squeeze(-1).contiguous()
        return MXFP8Tensor(
            data=data.contiguous(),
            scale=sf,
            axis=norm_axis,
            layout="per_token",
            scale_rule=scale_rule,
            rotation=rotation if rotated else None,
        )

    size = work.shape[norm_axis]
    num_groups = math.ceil(size / SF_VEC_SIZE)
    moved = work.movedim(norm_axis, -1).to(torch.float64)
    pad = num_groups * SF_VEC_SIZE - size
    if pad:
        moved = F.pad(moved, (0, pad))
    groups = moved.unflatten(-1, (num_groups, SF_VEC_SIZE))
    amax = groups.abs().amax(dim=-1, keepdim=True)
    exp = ref_mx_exponent(amax, scale_rule=scale_rule)
    scale_f = torch.exp2(exp.to(torch.float64))
    scaled = (groups / scale_f).clamp(-E4M3_MAX, E4M3_MAX).flatten(-2)[..., :size]
    scaled = scaled.movedim(-1, norm_axis).contiguous()
    if rounding == "sr":
        data = ref_stochastic_round_e4m3(scaled, seed=seed)
    else:
        data = scaled.to(torch.float32).to(torch.float8_e4m3fn)
    sf_raw = (
        (exp.squeeze(-1) + 127)
        .to(torch.uint8)
        .view(torch.float8_e8m0fnu)
        .movedim(-1, norm_axis)
        .contiguous()
    )
    if layout == "interleaved_sf":
        if x.ndim != 4:
            raise ValueError("interleaved_sf layout requires 4-D (B, S, H, D) tensors")
        if norm_axis == 3:
            sf_out = ref_interleave_sf(sf_raw)
        elif norm_axis == 1:
            # PV V operand: MN = head_dim, K = ceil(S/32)
            sf_out = ref_interleave_sf(sf_raw.permute(0, 3, 2, 1))
        else:
            raise ValueError(
                f"interleaved_sf supports axis 1 or 3 for 4-D tensors, got {norm_axis}"
            )
    else:
        sf_out = sf_raw
    return MXFP8Tensor(
        data=data.contiguous(),
        scale=sf_out,
        axis=norm_axis,
        layout=layout,
        scale_rule=scale_rule,
        rotation=rotation if rotated else None,
    )


def ref_dequantize_mxfp8(
    mx: MXFP8Tensor, *, dtype: torch.dtype = torch.float32, unrotate: bool = True
) -> Tensor:
    """Exact FP64 dequantization of an :class:`MXFP8Tensor`."""
    norm_axis = mx.normalized_axis
    data_f64 = mx.data.to(torch.float64)
    if mx.layout == "per_token":
        sf_u8 = mx.scale.view(torch.uint8)
        exp = sf_u8.to(torch.int32) - 127
        scales = torch.where(
            sf_u8 == 255,
            torch.full_like(exp, float("nan"), dtype=torch.float64),
            torch.exp2(exp.to(torch.float64)),
        )
        out = data_f64 * scales.unsqueeze(-1)
    else:
        if mx.layout == "interleaved_sf":
            b, s, h, d = mx.shape
            if norm_axis == 3:
                sf_raw = ref_deinterleave_sf(mx.scale, b, s, h, math.ceil(d / SF_VEC_SIZE))
            elif norm_axis == 1:
                sf_raw = ref_deinterleave_sf(
                    mx.scale, b, d, h, math.ceil(s / SF_VEC_SIZE)
                ).permute(0, 3, 2, 1)
            else:
                raise ValueError(f"unsupported interleaved_sf axis {norm_axis}")
        else:
            sf_raw = mx.scale
        sf_u8 = sf_raw.view(torch.uint8)
        exp = sf_u8.to(torch.int32) - 127
        block_scales = torch.where(
            sf_u8 == 255,
            torch.full_like(exp, float("nan"), dtype=torch.float64),
            torch.exp2(exp.to(torch.float64)),
        )
        scales = block_scales.repeat_interleave(SF_VEC_SIZE, dim=norm_axis)
        size = mx.shape[norm_axis]
        scales = scales.narrow(norm_axis, 0, size)
        out = data_f64 * scales
    if unrotate and mx.rotated and mx.rotation is not None:
        blk = mx.rotation.resolve_block_size(out.shape[-1])
        out = ref_hadamard_transform(
            out,
            block_size=blk,
            kind=mx.rotation.kind,
            seed=mx.rotation.seed,
            inverse=True,
        )
    return out.to(dtype)


def _safe_fp8_descale(amax: Tensor, fp8_max: float) -> Tensor:
    """Compute a strictly positive representable float32 descale without reciprocal overflow."""
    tiny = float(torch.finfo(torch.float32).tiny)
    raw = (amax / fp8_max).clamp(min=tiny)
    return torch.where(amax > 0.0, raw, torch.ones_like(amax))


def ref_quantize_fp8(
    x: Tensor,
    *,
    dtype: torch.dtype = torch.float8_e4m3fn,
    num_kv_heads: int | None = None,
    cu_seqlens: Tensor | None = None,
    seqused: Tensor | None = None,
) -> FP8Tensor:
    """Quantize dense ``(B, S, H, D)`` or varlen ``(T, H, D)`` tensor to per-(B, H_kv) FP8."""
    if not x.is_floating_point():
        raise TypeError(f"quantize_fp8 requires a floating-point tensor, got {x.dtype}")
    if dtype not in (torch.float8_e4m3fn, torch.float8_e5m2):
        raise TypeError(f"dtype must be float8_e4m3fn or float8_e5m2, got {dtype}")
    fp8_max = float(torch.finfo(dtype).max)
    xf = x.float()
    if cu_seqlens is None:
        if x.ndim != 4:
            raise ValueError(f"dense quantize_fp8 expects (B, S, H, D), got {tuple(x.shape)}")
        b, s, h, d = x.shape
        h_kv = h if num_kv_heads is None else int(num_kv_heads)
        if h % h_kv != 0:
            raise ValueError(f"heads ({h}) must be divisible by num_kv_heads ({h_kv})")
        qpk = h // h_kv
        if s == 0 or b == 0:
            descale = torch.ones((b, h_kv), dtype=torch.float32, device=x.device)
            return FP8Tensor(
                data=torch.empty(x.shape, dtype=dtype, device=x.device), descale=descale
            )
        grouped = xf.reshape(b, s, h_kv, qpk, d)
        abs_grouped = torch.nan_to_num(grouped.abs(), nan=0.0)
        if seqused is not None:
            pos = torch.arange(s, device=x.device)[None, :]
            active = (pos < seqused.to(device=x.device)[:, None]).reshape(b, s, 1, 1, 1)
            abs_grouped = torch.where(active, abs_grouped, torch.zeros_like(abs_grouped))
        amax = abs_grouped.amax(dim=(1, 3, 4))  # (B, H_kv)
        descale = _safe_fp8_descale(amax, fp8_max)
        q = (
            (grouped / descale.reshape(b, 1, h_kv, 1, 1))
            .clamp(-fp8_max, fp8_max)
            .reshape(b, s, h, d)
            .to(dtype)
        )
        return FP8Tensor(data=q.contiguous(), descale=descale.contiguous())

    if x.ndim != 3:
        raise ValueError(f"varlen quantize_fp8 expects (T, H, D), got {tuple(x.shape)}")
    t_total, h, d = x.shape
    h_kv = h if num_kv_heads is None else int(num_kv_heads)
    if h % h_kv != 0:
        raise ValueError(f"heads ({h}) must be divisible by num_kv_heads ({h_kv})")
    qpk = h // h_kv
    b = int(cu_seqlens.numel()) - 1
    if b <= 0 or t_total == 0:
        descale = torch.ones((max(b, 0), h_kv), dtype=torch.float32, device=x.device)
        return FP8Tensor(data=torch.empty(x.shape, dtype=dtype, device=x.device), descale=descale)
    cu = cu_seqlens.to(torch.int64)
    lengths = cu[1:] - cu[:-1]
    batch_ids = torch.repeat_interleave(
        torch.arange(b, device=x.device, dtype=torch.int64), lengths, output_size=t_total
    )
    tok_amax = torch.nan_to_num(xf.reshape(t_total, h_kv, qpk, d).abs(), nan=0.0).amax(
        dim=(2, 3)
    )  # (T, H_kv)
    if seqused is not None:
        tok_pos = torch.arange(t_total, device=x.device, dtype=torch.int64) - cu[batch_ids]
        active = (tok_pos < seqused.to(device=x.device, dtype=torch.int64)[batch_ids]).unsqueeze(
            -1
        )
        tok_amax = torch.where(active, tok_amax, torch.zeros_like(tok_amax))
    amax = torch.zeros((b, h_kv), dtype=torch.float32, device=x.device)
    amax.scatter_reduce_(
        0, batch_ids.unsqueeze(-1).expand(-1, h_kv), tok_amax, reduce="amax", include_self=True
    )
    descale = _safe_fp8_descale(amax, fp8_max)
    tok_sc = descale[batch_ids].reshape(t_total, h_kv, 1, 1)
    q = (
        (xf.reshape(t_total, h_kv, qpk, d) / tok_sc)
        .clamp(-fp8_max, fp8_max)
        .reshape(t_total, h, d)
        .to(dtype)
    )
    return FP8Tensor(data=q.contiguous(), descale=descale.contiguous())


def ref_quantize_fp8_paged(
    x: Tensor,
    *,
    batch_size: int,
    dtype: torch.dtype = torch.float8_e4m3fn,
    page_table: Tensor | None = None,
    seqused: Tensor | None = None,
) -> FP8Tensor:
    """Quantize a paged KV pool ``(num_pages, page_size, H_kv, D)`` with shared-page-safe scales.

    Produces a single per-KV-head scale broadcast to ``(batch_size, H_kv)`` computed over the
    union of active physical slots referenced by ``page_table`` (and bounded by ``seqused``),
    so unreferenced pages and trailing unused slots never perturb active scales.
    """
    if not x.is_floating_point():
        raise TypeError(f"paged quantize_fp8 requires a floating-point tensor, got {x.dtype}")
    if dtype not in (torch.float8_e4m3fn, torch.float8_e5m2):
        raise TypeError(f"dtype must be float8_e4m3fn or float8_e5m2, got {dtype}")
    if x.ndim != 4:
        raise ValueError(
            f"paged quantize_fp8 expects 4-D (num_pages, page_size, H_kv, D), got {tuple(x.shape)}"
        )
    fp8_max = float(torch.finfo(dtype).max)
    num_pages, page_size, h_kv, _ = x.shape
    if num_pages == 0 or page_size == 0 or batch_size == 0:
        descale = torch.ones((batch_size, h_kv), dtype=torch.float32, device=x.device)
        return FP8Tensor(data=torch.empty(x.shape, dtype=dtype, device=x.device), descale=descale)
    xf = x.float()
    abs_x = torch.nan_to_num(xf.abs(), nan=0.0)
    if page_table is not None:
        max_tbl = page_table.shape[1]
        pt = page_table.to(device=x.device, dtype=torch.int64)
        pg_valid = (pt >= 0) & (pt < num_pages)
        slot_pos = (
            torch.arange(max_tbl, device=x.device, dtype=torch.int64)[None, :, None] * page_size
            + torch.arange(page_size, device=x.device, dtype=torch.int64)[None, None, :]
        )
        if seqused is not None:
            seq_ok = slot_pos < seqused.to(device=x.device, dtype=torch.int64)[:, None, None]
        else:
            seq_ok = torch.ones(
                (batch_size, max_tbl, page_size), dtype=torch.bool, device=x.device
            )
        active_3d = pg_valid[:, :, None] & seq_ok
        safe_pt = pt.clamp(0, num_pages - 1)
        flat_slot = (
            safe_pt[:, :, None] * page_size
            + torch.arange(page_size, device=x.device, dtype=torch.int64)[None, None, :]
        )
        active_pool = torch.zeros(num_pages * page_size, dtype=torch.int32, device=x.device)
        active_pool.scatter_add_(0, flat_slot.reshape(-1), active_3d.reshape(-1).to(torch.int32))
        active_mask = (active_pool > 0).reshape(num_pages, page_size, 1, 1)
        abs_x = torch.where(active_mask, abs_x, torch.zeros_like(abs_x))
    amax = abs_x.amax(dim=(0, 1, 3))  # (H_kv,)
    per_head = _safe_fp8_descale(amax, fp8_max)  # (H_kv,)
    q = (xf / per_head.reshape(1, 1, h_kv, 1)).clamp(-fp8_max, fp8_max).to(dtype)
    descale = per_head.unsqueeze(0).expand(batch_size, h_kv).contiguous()
    return FP8Tensor(data=q.contiguous(), descale=descale)


def ref_dequantize_fp8(
    x_fp8: FP8Tensor,
    *,
    dtype: torch.dtype = torch.float32,
    cu_seqlens: Tensor | None = None,
) -> Tensor:
    """Dequantize an :class:`FP8Tensor` back to ``dtype``."""
    xf = x_fp8.data.float()
    if x_fp8.descale is None:
        return xf.to(dtype)
    if cu_seqlens is None:
        b, s, h, d = xf.shape
        if x_fp8.descale.ndim != 2 or x_fp8.descale.shape[0] != b:
            raise ValueError(
                f"descale must have shape ({b}, H_kv), got {tuple(x_fp8.descale.shape)}"
            )
        h_kv = x_fp8.descale.shape[1]
        if h % h_kv != 0:
            raise ValueError(f"heads ({h}) must be divisible by descale H_kv ({h_kv})")
        qpk = h // h_kv
        return (
            (xf.reshape(b, s, h_kv, qpk, d) * x_fp8.descale.reshape(b, 1, h_kv, 1, 1))
            .reshape(b, s, h, d)
            .to(dtype)
        )
    t_total, h, d = xf.shape
    b = int(cu_seqlens.numel()) - 1
    if t_total == 0 or b <= 0:
        return xf.to(dtype)
    if x_fp8.descale.ndim != 2 or x_fp8.descale.shape[0] != b:
        raise ValueError(f"descale must have shape ({b}, H_kv), got {tuple(x_fp8.descale.shape)}")
    cu = cu_seqlens.to(torch.int64)
    lengths = cu[1:] - cu[:-1]
    batch_ids = torch.repeat_interleave(
        torch.arange(b, device=xf.device, dtype=torch.int64), lengths, output_size=t_total
    )
    h_kv = x_fp8.descale.shape[1]
    if h % h_kv != 0:
        raise ValueError(f"heads ({h}) must be divisible by descale H_kv ({h_kv})")
    qpk = h // h_kv
    tok_sc = x_fp8.descale[batch_ids].reshape(t_total, h_kv, 1, 1)
    return (xf.reshape(t_total, h_kv, qpk, d) * tok_sc).reshape(t_total, h, d).to(dtype)


def normalize_window_size(
    window_size: tuple[int | None, int | None], *, causal: bool
) -> tuple[int | None, int | None, bool]:
    """Canonicalize FA4 window bounds and effective causal flag.

    Matches FA4 ``interface.py``: negative bounds map to ``None`` (unbounded), ``causal=True``
    forces ``wr = 0``, and ``(wl=None, wr=0)`` canonicalizes ``effective_causal = True``.
    """
    wl_raw, wr_raw = window_size
    wl = None if (wl_raw is None or wl_raw < 0) else int(wl_raw)
    wr = None if (wr_raw is None or wr_raw < 0) else int(wr_raw)
    if causal:
        wr = 0
    eff_causal = bool(causal) or (wl is None and wr == 0)
    return wl, wr, eff_causal


def _safe_pv_einsum(p: Tensor, v: Tensor, *, mask: Tensor, batched: bool = True) -> Tensor:
    """Compute P @ V suppressing only logically masked (~mask) NaN entries in V."""
    if not torch.isnan(v).any():
        return torch.einsum("bhqk,bkhd->bqhd" if batched else "hqk,khd->qhd", p, v)
    zero = torch.zeros((), dtype=p.dtype, device=p.device)
    if batched:
        v_b = v.permute(0, 2, 1, 3).unsqueeze(2)
        p_b = p.unsqueeze(-1)
        m_b = mask[None, None, :, :, None]
        prod = torch.where(m_b, p_b * v_b, zero)
        return prod.sum(dim=3).permute(0, 2, 1, 3)
    v_b = v.permute(1, 0, 2).unsqueeze(1)
    p_b = p.unsqueeze(-1)
    m_b = mask[None, :, :, None]
    prod = torch.where(m_b, p_b * v_b, zero)
    return prod.sum(dim=2).permute(1, 0, 2)


def _causal_and_band_masks(
    sq: int,
    sk: int,
    causal: bool,
    native_pv: bool,
    device: torch.device,
    window_size: tuple[int | None, int | None] = (None, None),
) -> tuple[Tensor, Tensor]:
    """Visibility mask (causal + sliding window) and FA4 causal native-PV BF16 band mask."""
    rows = torch.arange(sq, device=device)[:, None]
    cols = torch.arange(sk, device=device)[None, :]
    wl, wr, eff_causal = normalize_window_size(window_size, causal=causal)
    visible = torch.ones((sq, sk), dtype=torch.bool, device=device)
    if wr is not None:
        visible = visible & (cols <= rows + sk - sq + wr)
    if wl is not None:
        visible = visible & (cols >= rows + sk - sq - wl)
    if not (eff_causal and native_pv):
        return visible, torch.zeros_like(visible)
    tile_start = (rows // BAND_ROWS) * BAND_ROWS
    band = ((cols // BAND_BLOCK_N) + 1) * BAND_BLOCK_N > tile_start + sk - sq
    return visible, visible & band


def _expand_kv_heads(x: Tensor, num_q_heads: int) -> Tensor:
    h_kv = x.shape[2]
    if h_kv == num_q_heads:
        return x
    return x.repeat_interleave(num_q_heads // h_kv, dim=2)


def ref_mxfp8_attention_fwd(
    q: Tensor | MXFP8Tensor,
    k: Tensor | MXFP8Tensor,
    v: Tensor | MXFP8Tensor,
    *,
    causal: bool = False,
    softmax_scale: float | None = None,
    pv_precision: PvPrecision = "mxfp8",
    pv_normalizer: PvNormalizer = "rounded_p",
    rotation: RotationSpec | None = None,
    scale_rule: ScaleRule = "ceil",
    window_size: tuple[int | None, int | None] = (None, None),
    softcap: float = 0.0,
    learnable_sink: Tensor | None = None,
    out_dtype: torch.dtype | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Exact FP64 forward oracle for MXFP8 attention.

    Returns ``(out, lse, stats)`` where ``out`` has shape ``(B, Sq, Hq, Dv)``, ``lse`` has
    shape ``(B, Hq, Sq)`` in natural-log FP32, and ``stats`` has shape ``(B, Hq, Sq, 2)`` in
    FP32 holding ``(row_max_unscaled, pv_normalizer_L)`` matching ``BlockScales.stats_out``.
    """
    rot = rotation if rotation is not None else RotationSpec()
    native_pv = pv_precision == "mxfp8"
    wl, wr, eff_causal = normalize_window_size(window_size, causal=causal)
    window_size = (wl, wr)
    causal = eff_causal
    q_rot_spec = RotationSpec("qk", rot.kind, rot.block_size, rot.seed) if rot.rotates_qk else None
    v_rot_spec = RotationSpec("v", rot.kind, rot.block_size, rot.seed) if rot.rotates_v else None

    if isinstance(q, MXFP8Tensor):
        q_hat = ref_dequantize_mxfp8(q, dtype=torch.float64, unrotate=False)
        q_ref_dtype = torch.bfloat16
    else:
        q_mx = ref_quantize_mxfp8(
            q, axis=-1, layout="raw", scale_rule=scale_rule, rotation=q_rot_spec
        )
        q_hat = ref_dequantize_mxfp8(q_mx, dtype=torch.float64, unrotate=False)
        q_ref_dtype = q.dtype

    if isinstance(k, MXFP8Tensor):
        k_hat = ref_dequantize_mxfp8(k, dtype=torch.float64, unrotate=False)
    else:
        k_mx = ref_quantize_mxfp8(
            k, axis=-1, layout="raw", scale_rule=scale_rule, rotation=q_rot_spec
        )
        k_hat = ref_dequantize_mxfp8(k_mx, dtype=torch.float64, unrotate=False)

    # V handling: preserve original rotated V for causal BF16 band when native_pv & causal.
    if isinstance(v, MXFP8Tensor):
        if native_pv and causal:
            raise ValueError(
                "causal native MXFP8 PV requires unquantized BF16 V for the diagonal band"
            )
        v_hat = ref_dequantize_mxfp8(v, dtype=torch.float64, unrotate=False)
        v_band = v_hat
        v_rotated = v.rotated
        v_rot_used = v.rotation
    else:
        v_work = (
            ref_hadamard_transform(
                v, block_size=rot.resolve_block_size(v.shape[-1]), kind=rot.kind, seed=rot.seed
            )
            if rot.rotates_v
            else v
        )
        v_band = v_work.to(torch.float64)
        if native_pv:
            v_mx = ref_quantize_mxfp8(v_work, axis=1, layout="raw", scale_rule=scale_rule)
            v_hat = ref_dequantize_mxfp8(v_mx, dtype=torch.float64, unrotate=False)
        else:
            v_hat = v_band
        v_rotated = rot.rotates_v
        v_rot_used = v_rot_spec

    b, sq, hq, d = q_hat.shape
    sk = k_hat.shape[1]
    dv = v_hat.shape[-1]
    target_dtype = q_ref_dtype if out_dtype is None else out_dtype
    scale = (d**-0.5) if softmax_scale is None else float(softmax_scale)
    if sq == 0 or sk == 0:
        out_empty = torch.zeros((b, sq, hq, dv), dtype=target_dtype, device=q_hat.device)
        if sk == 0 and sq > 0 and learnable_sink is not None:
            lse_empty = (
                learnable_sink.to(dtype=torch.float32, device=q_hat.device)
                .reshape(1, hq, 1)
                .expand(b, hq, sq)
                .contiguous()
            )
        else:
            lse_empty = torch.full(
                (b, hq, sq), float("-inf"), dtype=torch.float32, device=q_hat.device
            )
        stats_empty = torch.zeros((b, hq, sq, 2), dtype=torch.float32, device=q_hat.device)
        stats_empty[..., 0] = float("-inf")
        return out_empty, lse_empty, stats_empty
    k_exp = _expand_kv_heads(k_hat, hq)
    v_hat_exp = _expand_kv_heads(v_hat, hq)
    v_band_exp = _expand_kv_heads(v_band, hq)
    visible, band = _causal_and_band_masks(
        sq, sk, causal, native_pv, q_hat.device, window_size=window_size
    )

    # Compute S = Q_hat @ K_hat^T in FP64: (B, Hq, Sq, Sk)
    s_unscaled = torch.einsum("bqhd,bkhd->bhqk", q_hat, k_exp)
    if native_pv:
        # Match FA4's online reverse-128-key-tile recurrence (FA4 test_mxfp8_pv.py):
        # each 128-key tile rounds P against its running tile maximum (with +8 log2 bias
        # so P lies in [0, 256] for E4M3FN) before rescaling the accumulated output.
        offset = 8.0
        if softcap > 0.0:
            s_work = softcap * torch.tanh((s_unscaled * scale) / softcap)
            tile_scale_log2 = LOG2E
            eff_scale = 1.0
        else:
            s_work = s_unscaled.float().to(torch.float64)
            tile_scale_log2 = scale * LOG2E
            eff_scale = scale

        maximum = torch.full((b, hq, sq), float("-inf"), dtype=torch.float64, device=q_hat.device)
        l_fp32 = torch.zeros((b, hq, sq), dtype=torch.float64, device=q_hat.device)
        l_rounded = torch.zeros((b, hq, sq), dtype=torch.float64, device=q_hat.device)
        o_unnorm = torch.zeros((b, sq, hq, dv), dtype=torch.float64, device=q_hat.device)
        for start in range(((sk - 1) // BAND_BLOCK_N) * BAND_BLOCK_N, -1, -BAND_BLOCK_N):
            end = min(start + BAND_BLOCK_N, sk)
            vis_tile = visible[:, start:end]
            band_tile = band[:, start:end]
            s_tile = s_work[..., start:end].masked_fill(~vis_tile, float("-inf"))
            new_max = torch.maximum(maximum, s_tile.amax(dim=-1))
            safe_max = torch.where(torch.isneginf(new_max), torch.zeros_like(new_max), new_max)
            prev_safe = torch.where(torch.isneginf(maximum), torch.zeros_like(maximum), maximum)
            alpha = torch.where(
                torch.isneginf(maximum),
                torch.zeros_like(maximum),
                torch.exp2((prev_safe - safe_max) * tile_scale_log2),
            )
            bias = offset - safe_max * tile_scale_log2
            exp_arg = torch.where(
                vis_tile, s_tile * tile_scale_log2 + bias.unsqueeze(-1), float("-inf")
            )
            p32 = torch.exp2(exp_arg.float()).to(torch.float64).masked_fill(~vis_tile, 0.0)
            p_e4m3 = p32.to(torch.float32).to(torch.float8_e4m3fn).to(torch.float64)
            p_bf16 = p32.to(torch.bfloat16).to(torch.float64)
            p_tile = torch.where(band_tile, p_bf16, p_e4m3)
            p_quant_part = p_tile.masked_fill(band_tile, 0.0)
            p_band_part = p_tile.masked_fill(~band_tile, 0.0)
            pv_tile = _safe_pv_einsum(
                p_quant_part, v_hat_exp[:, start:end], mask=vis_tile & ~band_tile
            )
            if causal:
                pv_tile = pv_tile + _safe_pv_einsum(
                    p_band_part, v_band_exp[:, start:end], mask=band_tile
                )
            o_unnorm = o_unnorm * alpha.permute(0, 2, 1).unsqueeze(-1) + pv_tile
            l_fp32 = l_fp32 * alpha + p32.sum(dim=-1)
            l_rounded = l_rounded * alpha + p_tile.sum(dim=-1)
            maximum = new_max

        row_max = maximum
        max_scaled = torch.where(
            torch.isneginf(row_max), torch.full_like(row_max, float("-inf")), row_max * eff_scale
        )
        if learnable_sink is not None:
            sink_scaled = learnable_sink.to(torch.float64).reshape(1, hq, 1)
            new_max_scaled = torch.maximum(max_scaled, sink_scaled)
            alpha_sink = torch.where(
                torch.isneginf(max_scaled),
                torch.zeros_like(max_scaled),
                torch.exp2((max_scaled - new_max_scaled) * LOG2E),
            )
            sink_mass = torch.exp2((sink_scaled - new_max_scaled) * LOG2E + offset)
            o_unnorm = o_unnorm * alpha_sink.permute(0, 2, 1).unsqueeze(-1)
            l_fp32 = l_fp32 * alpha_sink + sink_mass
            l_rounded = l_rounded * alpha_sink + sink_mass
            max_scaled = new_max_scaled
            row_max = (max_scaled / eff_scale) if eff_scale > 0.0 else torch.zeros_like(max_scaled)
        has_visible = ~torch.isneginf(max_scaled)
        l_norm = l_rounded if pv_normalizer == "rounded_p" else l_fp32
    else:
        offset = 0.0
        if softcap > 0.0:
            s_scaled = softcap * torch.tanh((s_unscaled * scale) / softcap)
            s_masked = s_scaled.masked_fill(~visible, float("-inf"))
            row_max = s_masked.amax(dim=-1)
            if learnable_sink is not None:
                sink = learnable_sink.to(torch.float64).reshape(1, hq, 1)
                row_max = torch.maximum(row_max, sink)
            has_visible = ~torch.isneginf(row_max)
            safe_max = torch.where(has_visible, row_max, torch.zeros_like(row_max))
            p_raw = torch.exp2((s_scaled - safe_max.unsqueeze(-1)) * LOG2E).masked_fill(
                ~visible, 0.0
            )
            sink_mass = (
                torch.exp2((learnable_sink.to(torch.float64).reshape(1, hq, 1) - safe_max) * LOG2E)
                if learnable_sink is not None
                else None
            )
            max_scaled = safe_max
        else:
            s_masked = s_unscaled.masked_fill(~visible, float("-inf"))
            row_max = s_masked.amax(dim=-1)  # (B, Hq, Sq), -inf if no visible keys
            max_scaled = torch.where(
                torch.isneginf(row_max),
                torch.full_like(row_max, float("-inf")),
                row_max * scale,
            )
            if learnable_sink is not None:
                sink_scaled = learnable_sink.to(torch.float64).reshape(1, hq, 1)
                max_scaled = torch.maximum(max_scaled, sink_scaled)
                row_max = (max_scaled / scale) if scale > 0.0 else torch.zeros_like(max_scaled)
            has_visible = ~torch.isneginf(max_scaled)
            safe_max_scaled = torch.where(has_visible, max_scaled, torch.zeros_like(max_scaled))
            p_arg = torch.where(
                visible,
                (s_unscaled * scale - safe_max_scaled.unsqueeze(-1)) * LOG2E,
                float("-inf"),
            )
            p_raw = torch.exp2(p_arg).masked_fill(~visible, 0.0)
            sink_mass = (
                torch.exp2(
                    (learnable_sink.to(torch.float64).reshape(1, hq, 1) - safe_max_scaled) * LOG2E
                )
                if learnable_sink is not None
                else None
            )
        p_pv = p_raw.to(torch.bfloat16).to(torch.float64)
        l_fp32 = p_raw.sum(dim=-1)
        if sink_mass is not None:
            l_fp32 = l_fp32 + sink_mass
        l_norm = l_fp32
        o_unnorm = _safe_pv_einsum(p_pv, v_hat_exp, mask=visible)

    inv_l = torch.where(l_norm > 0, 1.0 / l_norm, torch.zeros_like(l_norm))
    o_f64 = o_unnorm * inv_l.permute(0, 2, 1).unsqueeze(-1)
    if v_rotated and v_rot_used is not None:
        blk = v_rot_used.resolve_block_size(dv)
        o_f64 = ref_hadamard_transform(
            o_f64, block_size=blk, kind=v_rot_used.kind, seed=v_rot_used.seed, inverse=True
        )

    # Natural-log LSE uses the unrounded FP32 sum (matching FA4 BlockScales contract).
    lse = torch.where(
        has_visible,
        max_scaled + (torch.log(l_fp32.clamp(min=1e-300)) - offset * math.log(2.0)),
        torch.full_like(max_scaled, float("-inf")),
    ).to(torch.float32)
    stats = torch.stack([row_max.to(torch.float32), l_norm.to(torch.float32)], dim=-1)
    return o_f64.to(target_dtype), lse, stats


def ref_mxfp8_attention_bwd(
    dout: Tensor,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    out: Tensor,
    stats: Tensor,
    *,
    causal: bool = False,
    softmax_scale: float | None = None,
    pv_precision: PvPrecision = "mxfp8",
    rotation: RotationSpec | None = None,
    scale_rule: ScaleRule = "ceil",
    bwd_mode: str = "mirror_bf16",
    bwd_rounding: RoundingMode = "rtn",
    sr_seed: int = 0,
) -> tuple[Tensor, Tensor, Tensor]:
    """Reference backward differentiating the quantized MXFP8 forward.

    - ``bwd_mode == 'mirror_bf16'``: mirrors the quantized forward with BF16 GEMMs (FA4 #3201/#3202).
    - ``bwd_mode == 'mxfp8'``: reference MXFP8 backward approximation quantizing ``dO`` (head-dim
      blocks) and ``dS`` (key-axis blocks) with optional stochastic rounding (``bwd_rounding == 'sr'``).
    """
    rot = rotation if rotation is not None else RotationSpec()
    native_pv = pv_precision == "mxfp8"
    q_rot_spec = RotationSpec("qk", rot.kind, rot.block_size, rot.seed) if rot.rotates_qk else None

    q_mx = ref_quantize_mxfp8(q, axis=-1, layout="raw", scale_rule=scale_rule, rotation=q_rot_spec)
    k_mx = ref_quantize_mxfp8(k, axis=-1, layout="raw", scale_rule=scale_rule, rotation=q_rot_spec)
    q_hat = ref_dequantize_mxfp8(q_mx, dtype=torch.float64, unrotate=False)
    k_hat = ref_dequantize_mxfp8(k_mx, dtype=torch.float64, unrotate=False)

    if rot.rotates_v:
        blk_v = rot.resolve_block_size(v.shape[-1])
        v_rot = ref_hadamard_transform(v, block_size=blk_v, kind=rot.kind, seed=rot.seed)
        out_rot = ref_hadamard_transform(out, block_size=blk_v, kind=rot.kind, seed=rot.seed)
        dout_rot = ref_hadamard_transform(dout, block_size=blk_v, kind=rot.kind, seed=rot.seed)
    else:
        v_rot, out_rot, dout_rot = v, out, dout

    v_band = v_rot.to(torch.float64)
    if native_pv:
        v_mx = ref_quantize_mxfp8(v_rot, axis=1, layout="raw", scale_rule=scale_rule)
        v_hat = ref_dequantize_mxfp8(v_mx, dtype=torch.float64, unrotate=False)
    else:
        v_hat = v_band

    b, sq, hq, d = q_hat.shape
    sk, hkv = k_hat.shape[1], k_hat.shape[2]
    dv = v_hat.shape[-1]
    scale = (d**-0.5) if softmax_scale is None else float(softmax_scale)
    offset = 8.0 if native_pv else 0.0
    c = scale * LOG2E
    visible, band = _causal_and_band_masks(sq, sk, causal, native_pv, q.device)

    k_exp = _expand_kv_heads(k_hat, hq)
    v_hat_exp = _expand_kv_heads(v_hat, hq)
    v_band_exp = _expand_kv_heads(v_band, hq)

    m = stats[..., 0].to(torch.float64)  # (B, Hq, Sq)
    l_norm = stats[..., 1].to(torch.float64)
    safe_m = torch.where(torch.isneginf(m), torch.zeros_like(m), m)

    s = torch.einsum("bqhd,bkhd->bhqk", q_hat, k_exp)
    p = torch.exp2((s - safe_m.unsqueeze(-1)) * c + offset).masked_fill(~visible, 0.0)
    if native_pv:
        p_e4m3 = p.to(torch.float32).to(torch.float8_e4m3fn).to(torch.float64)
        p_bf16 = p.to(torch.bfloat16).to(torch.float64)
        p_hat = torch.where(band, p_bf16, p_e4m3)
    else:
        p_hat = p.to(torch.bfloat16).to(torch.float64)

    # Unified backward recipe shared across reference, Triton, and FA4 glue:
    # - When bwd_mode=='mxfp8' or bwd_rounding=='sr', quantize dO along head_dim with
    #   MXFP8 (using bwd_rounding, seed=sr_seed).
    # - When bwd_mode=='mxfp8', additionally quantize dS along the key axis in 32-key
    #   blocks (using bwd_rounding, seed=sr_seed + 101).
    # - Mirrors FA4 MxMirrorBwd (ed0b718c): recomputes P_hat against the saved final
    #   row max rather than differentiating the reverse online tile rescaling.
    if bwd_mode == "mxfp8" or bwd_rounding == "sr":
        do_work = ref_dequantize_mxfp8(
            ref_quantize_mxfp8(
                dout_rot,
                axis=-1,
                layout="raw",
                scale_rule=scale_rule,
                rounding=bwd_rounding,
                seed=sr_seed,
            ),
            dtype=torch.float64,
        )
    else:
        do_work = dout_rot.to(torch.float64)

    inv_l = torch.where(l_norm > 0, 1.0 / l_norm, torch.zeros_like(l_norm))
    do_scaled = do_work * inv_l.permute(0, 2, 1).unsqueeze(-1)
    d_row = (do_scaled * out_rot.to(torch.float64)).sum(dim=-1).permute(0, 2, 1)
    dp_hat = torch.einsum("bqhd,bkhd->bhqk", do_scaled, v_hat_exp)
    if causal and native_pv:
        dp_band = torch.einsum("bqhd,bkhd->bhqk", do_scaled, v_band_exp)
        dp = torch.where(band, dp_band, dp_hat)
    else:
        dp = dp_hat
    ds = scale * p * (dp - d_row.unsqueeze(-1))
    if bwd_mode == "mxfp8":
        ds = ref_dequantize_mxfp8(
            ref_quantize_mxfp8(
                ds,
                axis=3,
                layout="raw",
                scale_rule=scale_rule,
                rounding=bwd_rounding,
                seed=sr_seed + 101,
            ),
            dtype=torch.float64,
        )
    dv_exp = torch.einsum("bhqk,bqhd->bkhd", p_hat, do_scaled)
    dk_exp = torch.einsum("bhqk,bqhd->bkhd", ds, q_hat)
    dq_rot = torch.einsum("bhqk,bkhd->bqhd", ds, k_exp)

    # Reduce GQA head groups back to hkv.
    if hkv != hq:
        g = hq // hkv
        dk_rot = dk_exp.reshape(b, sk, hkv, g, d).sum(dim=3)
        dv_rot = dv_exp.reshape(b, sk, hkv, g, dv).sum(dim=3)
    else:
        dk_rot, dv_rot = dk_exp, dv_exp

    # Inverse-rotate gradients back to original basis (R^T for forward R).
    if rot.rotates_qk:
        blk_qk = rot.resolve_block_size(d)
        dq = ref_hadamard_transform(
            dq_rot, block_size=blk_qk, kind=rot.kind, seed=rot.seed, inverse=True
        )
        dk = ref_hadamard_transform(
            dk_rot, block_size=blk_qk, kind=rot.kind, seed=rot.seed, inverse=True
        )
    else:
        dq, dk = dq_rot, dk_rot
    if rot.rotates_v:
        blk_v = rot.resolve_block_size(dv)
        dv = ref_hadamard_transform(
            dv_rot, block_size=blk_v, kind=rot.kind, seed=rot.seed, inverse=True
        )
    else:
        dv = dv_rot
    return dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype)


def ref_mxfp8_decode(
    q: Tensor,
    k_deq: Tensor,
    v_deq: Tensor,
    *,
    seqused_k: Tensor | None = None,
    valid_mask: Tensor | None = None,
    softmax_scale: float | None = None,
    rotation: RotationSpec | None = None,
    scale_rule: ScaleRule = "ceil",
) -> tuple[Tensor, Tensor]:
    """Exact FP64 decode oracle over dequantized (rotated-space) K/V cache tensors.

    Args:
        q: Query ``(B, Sq, Hq, D)`` in BF16/FP16/FP32 (typically ``Sq == 1``).
        k_deq: Dequantized keys ``(B, Sk, Hkv, D)`` in the cache's stored (possibly rotated) basis.
        v_deq: Dequantized values ``(B, Sk, Hkv, Dv)`` in the cache's stored (possibly rotated) basis.
        seqused_k: Optional int32 ``(B,)`` valid KV length per batch sequence.
    Returns:
        ``(out, lse)`` with ``out`` shape ``(B, Sq, Hq, Dv)`` and natural-log FP32 ``lse`` ``(B, Hq, Sq)``.
    """
    rot = rotation if rotation is not None else RotationSpec()
    q_rot_spec = RotationSpec("qk", rot.kind, rot.block_size, rot.seed) if rot.rotates_qk else None
    q_mx = ref_quantize_mxfp8(q, axis=-1, layout="raw", scale_rule=scale_rule, rotation=q_rot_spec)
    q_hat = ref_dequantize_mxfp8(q_mx, dtype=torch.float64, unrotate=False)

    b, sq, hq, d = q_hat.shape
    sk = k_deq.shape[1]
    dv = v_deq.shape[-1]
    if sk == 0:
        return (
            torch.zeros((b, sq, hq, dv), dtype=q.dtype, device=q.device),
            torch.full((b, hq, sq), float("-inf"), dtype=torch.float32, device=q.device),
        )
    scale = (d**-0.5) if softmax_scale is None else float(softmax_scale)
    k_exp = _expand_kv_heads(k_deq.to(torch.float64), hq)
    v_exp = _expand_kv_heads(v_deq.to(torch.float64), hq)

    s = torch.einsum("bqhd,bkhd->bhqk", q_hat, k_exp) * scale
    valid_2d: Tensor | None = None
    if seqused_k is not None:
        valid_2d = torch.arange(sk, device=q.device)[None, :] < seqused_k[:, None]
    if valid_mask is not None:
        vm = valid_mask.to(device=q.device, dtype=torch.bool)
        valid_2d = vm if valid_2d is None else (valid_2d & vm)
    if valid_2d is not None:
        valid = valid_2d[:, None, None, :]
        s = s.masked_fill(~valid, float("-inf"))
    row_max = s.amax(dim=-1)
    has_valid = ~torch.isneginf(row_max)
    safe_max = torch.where(has_valid, row_max, torch.zeros_like(row_max))
    p = torch.exp(s - safe_max.unsqueeze(-1))
    if valid_2d is not None:
        p = p.masked_fill(~valid, 0.0)
        v_exp = v_exp.masked_fill(~valid_2d[:, :, None, None], 0.0)
    row_sum = p.sum(dim=-1)
    inv_sum = torch.where(row_sum > 0, 1.0 / row_sum, torch.zeros_like(row_sum))
    o_f64 = torch.einsum("bhqk,bkhd->bqhd", p, v_exp) * inv_sum.permute(0, 2, 1).unsqueeze(-1)
    if rot.rotates_v:
        blk_v = rot.resolve_block_size(dv)
        o_f64 = ref_hadamard_transform(
            o_f64, block_size=blk_v, kind=rot.kind, seed=rot.seed, inverse=True
        )
    lse = torch.where(
        has_valid,
        safe_max + torch.log(row_sum.clamp(min=1e-300)),
        torch.full_like(row_max, float("-inf")),
    ).to(torch.float32)
    return o_f64.to(q.dtype), lse


def ref_fp8_attention_fwd(
    q: Tensor | FP8Tensor,
    k: Tensor | FP8Tensor,
    v: Tensor | FP8Tensor,
    *,
    fp8_dtype: torch.dtype = torch.float8_e4m3fn,
    causal: bool = False,
    softmax_scale: float | None = None,
    window_size: tuple[int | None, int | None] = (None, None),
    softcap: float = 0.0,
    learnable_sink: Tensor | None = None,
    cu_seqlens_q: Tensor | None = None,
    cu_seqlens_k: Tensor | None = None,
    seqused_q: Tensor | None = None,
    seqused_k: Tensor | None = None,
    page_table: Tensor | None = None,
    out_dtype: torch.dtype | None = None,
) -> tuple[Tensor, Tensor]:
    """Exact FP64 forward oracle for per-(B, H_kv) FP8 attention (FA4 TensorwiseScales)."""
    if page_table is not None and cu_seqlens_k is not None:
        raise ValueError("cu_seqlens_k is not supported when page_table is provided")
    is_varlen_q = cu_seqlens_q is not None
    if not is_varlen_q and cu_seqlens_k is not None:
        raise ValueError("cu_seqlens_k requires cu_seqlens_q")
    q_raw = q.data if isinstance(q, FP8Tensor) else q
    k_raw = k.data if isinstance(k, FP8Tensor) else k
    v_raw = v.data if isinstance(v, FP8Tensor) else v
    for name, ten in (("q", q_raw), ("k", k_raw), ("v", v_raw)):
        if not ten.is_floating_point():
            raise TypeError(f"{name} must be a floating-point tensor, got {ten.dtype}")
    h_kv = k_raw.shape[-2]
    b_logical = (int(cu_seqlens_q.numel()) - 1) if is_varlen_q else q_raw.shape[0]
    if page_table is not None and page_table.shape[0] != b_logical:
        raise ValueError(
            f"page_table batch dim ({page_table.shape[0]}) must match batch size ({b_logical})"
        )

    def _validate_descale(x_fp8: FP8Tensor, name: str) -> None:
        if x_fp8.descale is not None and tuple(x_fp8.descale.shape) != (b_logical, h_kv):
            raise ValueError(
                f"{name}.descale must have shape ({b_logical}, {h_kv}), "
                f"got {tuple(x_fp8.descale.shape)}"
            )

    if isinstance(q, FP8Tensor):
        _validate_descale(q, "q")
        q_hat = ref_dequantize_fp8(q, dtype=torch.float64, cu_seqlens=cu_seqlens_q)
        q_ref_dtype = torch.bfloat16
    else:
        q_fp8 = ref_quantize_fp8(
            q, dtype=fp8_dtype, num_kv_heads=h_kv, cu_seqlens=cu_seqlens_q, seqused=seqused_q
        )
        q_hat = ref_dequantize_fp8(q_fp8, dtype=torch.float64, cu_seqlens=cu_seqlens_q)
        q_ref_dtype = q.dtype

    k_descale_paged: Tensor | None = None
    v_descale_paged: Tensor | None = None
    if page_table is not None:
        # FA4 TensorwiseScales indexes paged K/V descales by logical sequence (B, H_kv), NOT page.
        # Keep raw FP8 page pool and apply logical descale[bi] AFTER gathering pages.
        if isinstance(k, FP8Tensor):
            _validate_descale(k, "k")
            k_pool_f64 = k.data.to(torch.float64)
            k_descale_paged = k.descale.to(torch.float64) if k.descale is not None else None
        else:
            k_fp8 = ref_quantize_fp8_paged(
                k, batch_size=b_logical, dtype=fp8_dtype, page_table=page_table, seqused=seqused_k
            )
            k_pool_f64 = k_fp8.data.to(torch.float64)
            k_descale_paged = (
                k_fp8.descale.to(torch.float64) if k_fp8.descale is not None else None
            )
        if isinstance(v, FP8Tensor):
            _validate_descale(v, "v")
            v_pool_f64 = v.data.to(torch.float64)
            v_descale_paged = v.descale.to(torch.float64) if v.descale is not None else None
        else:
            v_fp8 = ref_quantize_fp8_paged(
                v, batch_size=b_logical, dtype=fp8_dtype, page_table=page_table, seqused=seqused_k
            )
            v_pool_f64 = v_fp8.data.to(torch.float64)
            v_descale_paged = (
                v_fp8.descale.to(torch.float64) if v_fp8.descale is not None else None
            )
        k_hat = k_pool_f64
        v_hat = v_pool_f64
    else:
        if isinstance(k, FP8Tensor):
            _validate_descale(k, "k")
            k_hat = ref_dequantize_fp8(k, dtype=torch.float64, cu_seqlens=cu_seqlens_k)
        else:
            k_fp8 = ref_quantize_fp8(
                k, dtype=fp8_dtype, num_kv_heads=h_kv, cu_seqlens=cu_seqlens_k, seqused=seqused_k
            )
            k_hat = ref_dequantize_fp8(k_fp8, dtype=torch.float64, cu_seqlens=cu_seqlens_k)
        if isinstance(v, FP8Tensor):
            _validate_descale(v, "v")
            v_hat = ref_dequantize_fp8(v, dtype=torch.float64, cu_seqlens=cu_seqlens_k)
        else:
            v_fp8 = ref_quantize_fp8(
                v, dtype=fp8_dtype, num_kv_heads=h_kv, cu_seqlens=cu_seqlens_k, seqused=seqused_k
            )
            v_hat = ref_dequantize_fp8(v_fp8, dtype=torch.float64, cu_seqlens=cu_seqlens_k)

    target_dtype = q_ref_dtype if out_dtype is None else out_dtype
    d = q_hat.shape[-1]
    dv = v_hat.shape[-1]
    hq = q_hat.shape[-2]
    scale = (d**-0.5) if softmax_scale is None else float(softmax_scale)

    def _attach_zero_grad(t: Tensor) -> Tensor:
        if torch.is_grad_enabled():
            orig_ops = [
                op
                for op in (q, k, v, learnable_sink)
                if isinstance(op, Tensor) and op.requires_grad
            ]
            if orig_ops:
                return t + sum(op.reshape(-1)[:0].sum().to(t.dtype) for op in orig_ops)
        return t

    def _attend_one(qi: Tensor, ki: Tensor, vi: Tensor) -> tuple[Tensor, Tensor]:
        sq_i, sk_i = qi.shape[0], ki.shape[0]
        if sq_i == 0 or sk_i == 0:
            if sk_i == 0 and sq_i > 0 and learnable_sink is not None:
                lse_e = (
                    learnable_sink.to(dtype=torch.float32, device=qi.device)
                    .reshape(hq, 1)
                    .expand(hq, sq_i)
                    .contiguous()
                )
            else:
                lse_e = torch.full(
                    (hq, sq_i), float("-inf"), dtype=torch.float32, device=qi.device
                )
            zero_out = torch.zeros((sq_i, hq, dv), dtype=torch.float64, device=qi.device)
            return _attach_zero_grad(zero_out), lse_e
        k_exp = ki.repeat_interleave(hq // h_kv, dim=1)
        v_exp = vi.repeat_interleave(hq // h_kv, dim=1)
        visible, _ = _causal_and_band_masks(
            sq_i, sk_i, causal, False, qi.device, window_size=window_size
        )
        s = torch.einsum("qhd,khd->hqk", qi, k_exp) * scale
        if softcap > 0.0:
            s = softcap * torch.tanh(s / softcap)
        s_masked = s.masked_fill(~visible, float("-inf"))
        row_max = s_masked.amax(dim=-1)
        if learnable_sink is not None:
            sink = learnable_sink.to(torch.float64).unsqueeze(-1)
            row_max = torch.maximum(row_max, sink)
        has_vis = ~torch.isneginf(row_max)
        safe_max = torch.where(has_vis, row_max, torch.zeros_like(row_max))
        p = torch.exp(s_masked - safe_max.unsqueeze(-1))
        l_sum = p.sum(dim=-1)
        if learnable_sink is not None:
            l_sum = l_sum + torch.exp(learnable_sink.to(torch.float64).unsqueeze(-1) - safe_max)
        inv_l = torch.where(l_sum > 0, 1.0 / l_sum, torch.zeros_like(l_sum))
        o = _safe_pv_einsum(p, v_exp, mask=visible, batched=False) * inv_l.transpose(
            0, 1
        ).unsqueeze(-1)
        lse = torch.where(
            has_vis,
            safe_max + torch.log(l_sum.clamp(min=1e-300)),
            torch.full_like(row_max, float("-inf")),
        ).to(torch.float32)
        return o, lse

    def _gather_paged_kv(bi: int, lk: int) -> tuple[Tensor, Tensor]:
        assert page_table is not None
        page_size = k_hat.shape[1]
        n_pages = (lk + page_size - 1) // page_size
        pids = page_table[bi, :n_pages].to(torch.int64)
        ki = k_hat[pids].reshape(n_pages * page_size, h_kv, d)[:lk]
        vi = v_hat[pids].reshape(n_pages * page_size, h_kv, dv)[:lk]
        if k_descale_paged is not None:
            ki = ki * k_descale_paged[bi].reshape(1, h_kv, 1)
        if v_descale_paged is not None:
            vi = vi * v_descale_paged[bi].reshape(1, h_kv, 1)
        return ki, vi

    if is_varlen_q:
        assert cu_seqlens_q is not None
        out = torch.zeros((q_hat.shape[0], hq, dv), dtype=torch.float64, device=q_hat.device)
        if b_logical == 0:
            out = _attach_zero_grad(out)
        lse = torch.full(
            (hq, q_hat.shape[0]), float("-inf"), dtype=torch.float32, device=q_hat.device
        )
        cu_q = cu_seqlens_q.tolist()
        cu_k = cu_seqlens_k.tolist() if cu_seqlens_k is not None else None
        sq_u = seqused_q.tolist() if seqused_q is not None else None
        sk_u = seqused_k.tolist() if seqused_k is not None else None
        for bi in range(b_logical):
            q0, q1 = cu_q[bi], cu_q[bi + 1]
            if sq_u is not None:
                q1 = min(q1, q0 + sq_u[bi])
            if page_table is not None:
                page_size = k_hat.shape[1]
                lk = sk_u[bi] if sk_u is not None else page_table.shape[1] * page_size
                ki, vi = _gather_paged_kv(bi, lk)
            else:
                assert cu_k is not None
                k0, k1 = cu_k[bi], cu_k[bi + 1]
                if sk_u is not None:
                    k1 = min(k1, k0 + sk_u[bi])
                ki, vi = k_hat[k0:k1], v_hat[k0:k1]
            oi, lsei = _attend_one(q_hat[q0:q1], ki, vi)
            out[q0:q1] = oi
            lse[:, q0:q1] = lsei
        return out.to(target_dtype), lse

    sq = q_hat.shape[1]
    out = torch.zeros((b_logical, sq, hq, dv), dtype=torch.float64, device=q_hat.device)
    if b_logical == 0:
        out = _attach_zero_grad(out)
    lse = torch.full((b_logical, hq, sq), float("-inf"), dtype=torch.float32, device=q_hat.device)
    sq_u = seqused_q.tolist() if seqused_q is not None else None
    sk_u = seqused_k.tolist() if seqused_k is not None else None
    for bi in range(b_logical):
        lq = sq if sq_u is None else min(sq, sq_u[bi])
        if page_table is not None:
            page_size = k_hat.shape[1]
            lk = sk_u[bi] if sk_u is not None else page_table.shape[1] * page_size
            ki, vi = _gather_paged_kv(bi, lk)
        else:
            lk = k_hat.shape[1] if sk_u is None else min(k_hat.shape[1], sk_u[bi])
            ki, vi = k_hat[bi, :lk], v_hat[bi, :lk]
        oi, lsei = _attend_one(q_hat[bi, :lq], ki, vi)
        out[bi, :lq] = oi
        lse[bi, :, :lq] = lsei
    return out.to(target_dtype), lse
