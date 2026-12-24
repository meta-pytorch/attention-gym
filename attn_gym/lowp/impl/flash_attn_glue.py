# Copyright (c) 2025-2026 Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Layer-2 FlashAttention CuTe glue for FP8 (TensorwiseScales) and MXFP8 (BlockScales).

This module is strictly the kernel-dispatch boundary: its ``torch.library.define`` / ``impl``
operators accept already-quantized FP8 / MXFP8 payloads and scale buffers directly, with
no hidden quantization or rotation inside the op. Layer-1 prep ops (``quantize_fp8``,
``quantize_mxfp8``, ``hadamard_transform``) compose cleanly ahead of these ops so
``torch.compile(fullgraph=True)`` traces both dense and pre-quantized paths end-to-end.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from attn_gym._backends.device import initialized_cuda_device, on_tensor_device
from attn_gym.lowp.types import PvNormalizer, ScaleRule


@dataclass(frozen=True, slots=True)
class FlashAttnFP8Caps:
    """Detected FP8 / MXFP8 capabilities of the installed ``flash_attn.cute`` package."""

    available: bool = False
    has_tensorwise_scales: bool = False
    has_block_scales: bool = False
    has_stats_out: bool = False
    has_mirror_bwd: bool = False
    has_hd256_bwd: bool = False


_CAPS_CACHE: FlashAttnFP8Caps | None = None


@torch._dynamo.assume_constant_result
def detect_flash_attn_fp8_caps() -> FlashAttnFP8Caps:
    """Probe installed ``flash_attn.cute`` FP8 / MXFP8 features without failing if absent."""
    global _CAPS_CACHE
    if _CAPS_CACHE is not None:
        return _CAPS_CACHE
    try:
        iface = importlib.import_module("flash_attn.cute.interface")
    except (ImportError, OSError, RuntimeError):
        _CAPS_CACHE = FlashAttnFP8Caps()
        return _CAPS_CACHE

    has_tensorwise_scales = getattr(iface, "TensorwiseScales", None) is not None
    block_scales = getattr(iface, "BlockScales", None)
    has_block_scales = block_scales is not None
    has_stats_out = False
    if has_block_scales:
        fields = getattr(block_scales, "_fields", ())
        has_stats_out = "stats_out" in fields
    has_mirror_bwd = getattr(iface, "MxMirrorBwd", None) is not None
    has_hd256_bwd = getattr(iface, "MxHd256BwdOperands", None) is not None

    _CAPS_CACHE = FlashAttnFP8Caps(
        available=True,
        has_tensorwise_scales=has_tensorwise_scales,
        has_block_scales=has_block_scales,
        has_stats_out=has_stats_out,
        has_mirror_bwd=has_mirror_bwd,
        has_hd256_bwd=has_hd256_bwd,
    )
    return _CAPS_CACHE


def _clear_caps_cache() -> None:
    global _CAPS_CACHE
    _CAPS_CACHE = None


detect_flash_attn_fp8_caps.cache_clear = _clear_caps_cache  # type: ignore[attr-defined]


def flash_attn_supports_fp8_fwd() -> bool:
    """Return whether installed FlashAttention supports TensorwiseScales FP8 forward."""
    caps = detect_flash_attn_fp8_caps()
    return caps.available and caps.has_tensorwise_scales


def flash_attn_supports_mxfp8_fwd(
    head_dim: int,
    *,
    need_stats: bool = False,
    scale_rule: ScaleRule = "ceil",
) -> bool:
    """Return whether installed FlashAttention can serve this MXFP8 forward call."""
    if scale_rule != "ceil":
        return False
    caps = detect_flash_attn_fp8_caps()
    if not (caps.available and caps.has_block_scales):
        return False
    if need_stats and not caps.has_stats_out:
        return False
    if head_dim in (64, 128):
        return True
    if head_dim == 256:
        # hd256 MXFP8 landed in #3122/#3123 alongside #3124 stats_out.
        return caps.has_stats_out or caps.has_hd256_bwd
    return False


# ------------------------------------------------------------------ Shared op metadata checks


_FP8_DTYPES = (torch.float8_e4m3fn, torch.float8_e5m2)


def _validate_fa4_fp8_fwd_inputs(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    descale_q: Tensor | None,
    descale_k: Tensor | None,
    descale_v: Tensor | None,
    learnable_sink: Tensor | None,
    cu_seqlens_q: Tensor | None,
    cu_seqlens_k: Tensor | None,
    seqused_q: Tensor | None,
    seqused_k: Tensor | None,
    page_table: Tensor | None,
    softmax_scale: float,
    num_splits: int,
) -> None:
    if q.dtype not in _FP8_DTYPES or k.dtype not in _FP8_DTYPES or v.dtype not in _FP8_DTYPES:
        raise TypeError(f"fa4_fp8_fwd requires float8 Q/K/V, got {q.dtype}, {k.dtype}, {v.dtype}")
    dev = q.device
    for opt in (
        k,
        v,
        descale_q,
        descale_k,
        descale_v,
        learnable_sink,
        cu_seqlens_q,
        cu_seqlens_k,
        seqused_q,
        seqused_k,
        page_table,
    ):
        if opt is not None and opt.device != dev:
            raise ValueError("all fa4_fp8_fwd tensor operands must be on the same device")
    for dsc in (descale_q, descale_k, descale_v):
        if dsc is not None and dsc.dtype != torch.float32:
            raise TypeError(f"fa4_fp8_fwd descale tensors must be float32, got {dsc.dtype}")
    if num_splits < 0:
        raise ValueError(f"num_splits must be >= 0, got {num_splits}")
    if softmax_scale <= 0.0:
        raise ValueError(f"fa4_fp8_fwd requires softmax_scale > 0, got {softmax_scale!r}")
    if q.shape[-1] != v.shape[-1] and num_splits > 1:
        raise ValueError(
            f"kernel_options['num_splits']={num_splits} is not supported by the 'flash_attn' backend "
            f"when head_dim_qk ({q.shape[-1]}) != head_dim_v ({v.shape[-1]}); omit num_splits or set 0/1"
        )
    if cu_seqlens_q is not None and q.ndim != 3:
        raise ValueError(f"varlen fa4_fp8_fwd expects 3-D Q (T, H, D), got {tuple(q.shape)}")
    if cu_seqlens_q is None and q.ndim != 4:
        raise ValueError(f"dense fa4_fp8_fwd expects 4-D Q (B, S, H, D), got {tuple(q.shape)}")


def _validate_fa4_mxfp8_fwd_inputs(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    sfq: Tensor,
    sfk: Tensor,
    sfv: Tensor | None,
    v_bf16: Tensor | None,
    causal: bool,
    softmax_scale: float,
    pv_normalizer: str,
    window_left: int,
    window_right: int,
    softcap: float,
    learnable_sink: Tensor | None,
) -> None:
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("fa4_mxfp8_fwd expects 4-D Q, K, and V tensors")
    if q.dtype != torch.float8_e4m3fn or k.dtype != torch.float8_e4m3fn:
        raise TypeError(f"fa4_mxfp8_fwd requires float8_e4m3fn Q and K, got {q.dtype} and {k.dtype}")
    if sfq.dtype != torch.float8_e8m0fnu or sfk.dtype != torch.float8_e8m0fnu:
        raise TypeError(f"fa4_mxfp8_fwd requires float8_e8m0fnu sfq/sfk, got {sfq.dtype} and {sfk.dtype}")
    native_pv = sfv is not None
    if native_pv:
        if v.dtype != torch.float8_e4m3fn or sfv.dtype != torch.float8_e8m0fnu:
            raise TypeError(
                f"fa4_mxfp8_fwd native PV requires float8_e4m3fn V and float8_e8m0fnu sfv, got {v.dtype} and {sfv.dtype}"
            )
    elif v.dtype not in (torch.bfloat16, torch.float16):
        raise TypeError(f"fa4_mxfp8_fwd QK-only mode requires bfloat16 or float16 V, got {v.dtype}")
    dev = q.device
    for opt in (k, v, sfq, sfk, sfv, v_bf16, learnable_sink):
        if opt is not None and opt.device != dev:
            raise ValueError("all fa4_mxfp8_fwd tensor operands must be on the same device")
    if softmax_scale <= 0.0:
        raise ValueError(f"fa4_mxfp8_fwd requires softmax_scale > 0, got {softmax_scale!r}")
    has_custom_window = window_left >= 0 or (window_right >= 0 and not (causal and window_right == 0))
    if native_pv and (has_custom_window or softcap > 0.0 or learnable_sink is not None):
        raise ValueError("fa4_mxfp8_fwd(native_pv=True) does not support window_size, softcap, or learnable_sink")
    if not native_pv and pv_normalizer != "rounded_p":
        raise ValueError(f"fa4_mxfp8_fwd QK-only mode only supports pv_normalizer='rounded_p', got {pv_normalizer!r}")
    if pv_normalizer not in ("rounded_p", "fp32"):
        raise ValueError(f"pv_normalizer must be 'rounded_p' or 'fp32', got {pv_normalizer!r}")


def _mask_seqused_q_outputs(
    out: Tensor,
    lse: Tensor,
    seqused_q: Tensor,
    cu_seqlens_q: Tensor | None,
) -> tuple[Tensor, Tensor]:
    """Zero uninitialized FA4 trailing ``seqused_q`` rows (out -> 0, lse -> -inf) without host sync."""
    if cu_seqlens_q is None:
        s_q = out.shape[1]
        pos = torch.arange(s_q, device=out.device, dtype=torch.int64)[None, :]
        active = pos < seqused_q.to(device=out.device, dtype=torch.int64)[:, None]  # (B, Sq)
        out = torch.where(active[:, :, None, None], out, torch.zeros_like(out))
        lse = torch.where(active[:, None, :], lse, torch.full_like(lse, float("-inf")))
        return out, lse
    t_q = out.shape[0]
    b = int(cu_seqlens_q.numel()) - 1
    if t_q == 0 or b <= 0:
        return out, lse
    cu = cu_seqlens_q.to(device=out.device, dtype=torch.int64)
    lengths = cu[1:] - cu[:-1]
    batch_ids = torch.repeat_interleave(torch.arange(b, device=out.device, dtype=torch.int64), lengths, output_size=t_q)
    tok_pos = torch.arange(t_q, device=out.device, dtype=torch.int64) - cu[batch_ids]
    active = tok_pos < seqused_q.to(device=out.device, dtype=torch.int64)[batch_ids]  # (T,)
    out = torch.where(active[:, None, None], out, torch.zeros_like(out))
    lse = torch.where(active[None, :], lse, torch.full_like(lse, float("-inf")))
    return out, lse


# ------------------------------------------------------------------ Layer-2 registered ops

torch.library.define(
    "attn_gym::fa4_fp8_fwd",
    "(Tensor q, Tensor k, Tensor v, Tensor? descale_q, Tensor? descale_k, Tensor? descale_v, "
    "bool causal, float softmax_scale, int window_left, int window_right, float softcap, "
    "Tensor? learnable_sink, Tensor? cu_seqlens_q, Tensor? cu_seqlens_k, "
    "int max_seqlen_q, int max_seqlen_k, Tensor? seqused_q, Tensor? seqused_k, "
    "Tensor? page_table, int num_splits) -> (Tensor, Tensor)",
)
torch.library.define(
    "attn_gym::fa4_mxfp8_fwd",
    "(Tensor q, Tensor k, Tensor v, Tensor sfq, Tensor sfk, Tensor? sfv, Tensor? v_bf16, "
    "bool causal, float softmax_scale, str pv_normalizer, int window_left, int window_right, "
    "float softcap, Tensor? learnable_sink, bool return_stats) -> (Tensor, Tensor, Tensor)",
)
torch.library.define(
    "attn_gym::fa4_mxfp8_bwd",
    "(Tensor dout, Tensor q_hat, Tensor k_hat, Tensor v_hat, Tensor out_rot, Tensor stats, "
    "Tensor? v_band, bool causal, float softmax_scale, bool native_pv, bool deterministic) "
    "-> (Tensor, Tensor, Tensor)",
)


def _fa4_fp8_fwd_cuda(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    descale_q: Tensor | None,
    descale_k: Tensor | None,
    descale_v: Tensor | None,
    causal: bool,
    softmax_scale: float,
    window_left: int,
    window_right: int,
    softcap: float,
    learnable_sink: Tensor | None,
    cu_seqlens_q: Tensor | None,
    cu_seqlens_k: Tensor | None,
    max_seqlen_q: int,
    max_seqlen_k: int,
    seqused_q: Tensor | None,
    seqused_k: Tensor | None,
    page_table: Tensor | None,
    num_splits: int,
) -> tuple[Tensor, Tensor]:
    """Dispatch pre-quantized FP8 Q/K/V + TensorwiseScales to ``flash_attn.cute``."""
    _validate_fa4_fp8_fwd_inputs(
        q,
        k,
        v,
        descale_q,
        descale_k,
        descale_v,
        learnable_sink,
        cu_seqlens_q,
        cu_seqlens_k,
        seqused_q,
        seqused_k,
        page_table,
        softmax_scale,
        num_splits,
    )
    caps = detect_flash_attn_fp8_caps()
    if not (caps.available and caps.has_tensorwise_scales):
        raise RuntimeError("FlashAttention FP8 backend requires flash-attn-4 (flash_attn.cute) with TensorwiseScales")
    iface = importlib.import_module("flash_attn.cute.interface")
    TensorwiseScales = iface.TensorwiseScales
    _flash_attn_fwd = iface._flash_attn_fwd

    scales = TensorwiseScales(
        descale_q.detach() if descale_q is not None else None,
        descale_k.detach() if descale_k is not None else None,
        descale_v.detach() if descale_v is not None else None,
    )
    kwargs: dict[str, Any] = {
        "softmax_scale": softmax_scale,
        "causal": causal,
        "window_size_left": None if window_left < 0 else window_left,
        "window_size_right": None if window_right < 0 else window_right,
        "softcap": softcap,
        "learnable_sink": learnable_sink.detach() if learnable_sink is not None else None,
        "cu_seqlens_q": cu_seqlens_q,
        "cu_seqlens_k": cu_seqlens_k,
        "max_seqlen_q": None if max_seqlen_q <= 0 else max_seqlen_q,
        "max_seqlen_k": None if max_seqlen_k <= 0 else max_seqlen_k,
        "seqused_q": seqused_q,
        "seqused_k": seqused_k,
        "page_table": page_table,
        "num_splits": num_splits,
        "return_lse": True,
        "scales": scales,
    }
    with on_tensor_device(q):
        fwd_res = _flash_attn_fwd(q.detach(), k.detach(), v.detach(), **kwargs)
        out, lse = fwd_res[0].contiguous(), fwd_res[1].contiguous()
        if seqused_q is not None:
            out, lse = _mask_seqused_q_outputs(out, lse, seqused_q, cu_seqlens_q)
    return out, lse


torch.library.impl("attn_gym::fa4_fp8_fwd", "CUDA", _fa4_fp8_fwd_cuda)


@torch.library.register_fake("attn_gym::fa4_fp8_fwd")
def _fa4_fp8_fwd_fake(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    descale_q: Tensor | None,
    descale_k: Tensor | None,
    descale_v: Tensor | None,
    causal: bool,
    softmax_scale: float,
    window_left: int,
    window_right: int,
    softcap: float,
    learnable_sink: Tensor | None,
    cu_seqlens_q: Tensor | None,
    cu_seqlens_k: Tensor | None,
    max_seqlen_q: int,
    max_seqlen_k: int,
    seqused_q: Tensor | None,
    seqused_k: Tensor | None,
    page_table: Tensor | None,
    num_splits: int,
) -> tuple[Tensor, Tensor]:
    _ = (causal, window_left, window_right, softcap, max_seqlen_q, max_seqlen_k)
    _validate_fa4_fp8_fwd_inputs(
        q,
        k,
        v,
        descale_q,
        descale_k,
        descale_v,
        learnable_sink,
        cu_seqlens_q,
        cu_seqlens_k,
        seqused_q,
        seqused_k,
        page_table,
        softmax_scale,
        num_splits,
    )
    dv = v.shape[-1]
    if cu_seqlens_q is not None:
        total_q, h_q, _ = q.shape
        out = q.new_empty((total_q, h_q, dv), dtype=torch.bfloat16)
        lse = q.new_empty((h_q, total_q), dtype=torch.float32)
    else:
        b, s_q, h_q, _ = q.shape
        out = q.new_empty((b, s_q, h_q, dv), dtype=torch.bfloat16)
        lse = q.new_empty((b, h_q, s_q), dtype=torch.float32)
    return out, lse


def _fa4_mxfp8_fwd_cuda(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    sfq: Tensor,
    sfk: Tensor,
    sfv: Tensor | None,
    v_bf16: Tensor | None,
    causal: bool,
    softmax_scale: float,
    pv_normalizer: str,
    window_left: int,
    window_right: int,
    softcap: float,
    learnable_sink: Tensor | None,
    return_stats: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    """Dispatch pre-quantized MXFP8 Q/K (+ optional E4M3 V & causal BF16 V) to ``flash_attn.cute``."""
    _validate_fa4_mxfp8_fwd_inputs(
        q,
        k,
        v,
        sfq,
        sfk,
        sfv,
        v_bf16,
        causal,
        softmax_scale,
        pv_normalizer,
        window_left,
        window_right,
        softcap,
        learnable_sink,
    )
    caps = detect_flash_attn_fp8_caps()
    if not (caps.available and caps.has_block_scales):
        raise RuntimeError("FlashAttention MXFP8 backend requires flash-attn-4 (flash_attn.cute) with BlockScales")
    iface = importlib.import_module("flash_attn.cute.interface")
    BlockScales = iface.BlockScales
    _flash_attn_fwd = iface._flash_attn_fwd

    native_pv = sfv is not None
    b, s_q, h_q, _ = q.shape
    scale_kwargs: dict[str, Any] = {"pv_normalizer": pv_normalizer} if native_pv else {}
    stats: Tensor | None = None
    if return_stats:
        if not caps.has_stats_out:
            raise RuntimeError("FlashAttention MXFP8 backward requires BlockScales.stats_out (PR #3124+)")
        stats = torch.empty((b, h_q, s_q, 2), dtype=torch.float32, device=q.device)
        scale_kwargs["stats_out"] = stats

    scales = BlockScales(
        sfq.detach(),
        sfk.detach(),
        sfv.detach() if sfv is not None else None,
        v_bf16.detach() if v_bf16 is not None else None,
        **scale_kwargs,
    )
    fwd_kwargs: dict[str, Any] = {
        "softmax_scale": softmax_scale,
        "causal": causal,
        "return_lse": True,
        "scales": scales,
    }
    if not native_pv:
        fwd_kwargs["window_size_left"] = None if window_left < 0 else window_left
        fwd_kwargs["window_size_right"] = None if window_right < 0 else window_right
        fwd_kwargs["softcap"] = softcap
        fwd_kwargs["learnable_sink"] = learnable_sink.detach() if learnable_sink is not None else None
    with on_tensor_device(q):
        fwd_res = _flash_attn_fwd(q.detach(), k.detach(), v.detach(), **fwd_kwargs)
    stats_out = stats if stats is not None else q.new_empty((0,), dtype=torch.float32)
    return fwd_res[0].contiguous(), fwd_res[1].contiguous(), stats_out


torch.library.impl("attn_gym::fa4_mxfp8_fwd", "CUDA", _fa4_mxfp8_fwd_cuda)


@torch.library.register_fake("attn_gym::fa4_mxfp8_fwd")
def _fa4_mxfp8_fwd_fake(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    sfq: Tensor,
    sfk: Tensor,
    sfv: Tensor | None,
    v_bf16: Tensor | None,
    causal: bool,
    softmax_scale: float,
    pv_normalizer: str,
    window_left: int,
    window_right: int,
    softcap: float,
    learnable_sink: Tensor | None,
    return_stats: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    _validate_fa4_mxfp8_fwd_inputs(
        q,
        k,
        v,
        sfq,
        sfk,
        sfv,
        v_bf16,
        causal,
        softmax_scale,
        pv_normalizer,
        window_left,
        window_right,
        softcap,
        learnable_sink,
    )
    b, s_q, h_q, _ = q.shape
    dv = v.shape[-1]
    out = q.new_empty((b, s_q, h_q, dv), dtype=torch.bfloat16)
    lse = q.new_empty((b, h_q, s_q), dtype=torch.float32)
    stats = q.new_empty((b, h_q, s_q, 2) if return_stats else (0,), dtype=torch.float32)
    return out, lse, stats


def _fa4_mxfp8_bwd_cuda(
    dout: Tensor,
    q_hat: Tensor,
    k_hat: Tensor,
    v_hat: Tensor,
    out_rot: Tensor,
    stats: Tensor,
    v_band: Tensor | None,
    causal: bool,
    softmax_scale: float,
    native_pv: bool,
    deterministic: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    """Dispatch FA4 mirrored BF16 backward (``MxMirrorBwd``) over dequantized forward operands."""
    caps = detect_flash_attn_fp8_caps()
    if not caps.has_mirror_bwd:
        raise RuntimeError("FlashAttention mirrored MXFP8 backward requires PR #3201/#3202 (MxMirrorBwd)")
    iface = importlib.import_module("flash_attn.cute.interface")
    cfg = importlib.import_module("flash_attn.cute.config")
    MxMirrorBwd = iface.MxMirrorBwd
    Mxfp8Mirror = cfg.Mxfp8Mirror
    _flash_attn_bwd = iface._flash_attn_bwd

    mode = Mxfp8Mirror.PV if native_pv else Mxfp8Mirror.QK
    with initialized_cuda_device(dout):
        dq, dk, dv = _flash_attn_bwd(
            q_hat,
            k_hat,
            v_hat,
            out_rot,
            dout,
            None,
            softmax_scale=softmax_scale,
            causal=causal,
            deterministic=deterministic,
            mx_mirror=MxMirrorBwd(stats, mode, v_band),
        )[:3]
    return dq.contiguous(), dk.contiguous(), dv.contiguous()


torch.library.impl("attn_gym::fa4_mxfp8_bwd", "CUDA", _fa4_mxfp8_bwd_cuda)


@torch.library.register_fake("attn_gym::fa4_mxfp8_bwd")
def _fa4_mxfp8_bwd_fake(
    dout: Tensor,
    q_hat: Tensor,
    k_hat: Tensor,
    v_hat: Tensor,
    out_rot: Tensor,
    stats: Tensor,
    v_band: Tensor | None,
    causal: bool,
    softmax_scale: float,
    native_pv: bool,
    deterministic: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    _ = (dout, out_rot, stats, v_band, causal, softmax_scale, native_pv, deterministic)
    return (
        torch.empty(q_hat.shape, dtype=q_hat.dtype, device=q_hat.device),
        torch.empty(k_hat.shape, dtype=k_hat.dtype, device=k_hat.device),
        torch.empty(v_hat.shape, dtype=v_hat.dtype, device=v_hat.device),
    )


_fa4_fp8_fwd_op = torch.ops.attn_gym.fa4_fp8_fwd.default
_fa4_mxfp8_fwd_op = torch.ops.attn_gym.fa4_mxfp8_fwd.default
_fa4_mxfp8_bwd_op = torch.ops.attn_gym.fa4_mxfp8_bwd.default


# ------------------------------------------------------------------ Typed Layer-2 wrappers


def fa4_fp8_fwd(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    descale_q: Tensor | None = None,
    descale_k: Tensor | None = None,
    descale_v: Tensor | None = None,
    causal: bool = False,
    softmax_scale: float | None = None,
    window_size: tuple[int | None, int | None] = (None, None),
    softcap: float = 0.0,
    learnable_sink: Tensor | None = None,
    cu_seqlens_q: Tensor | None = None,
    cu_seqlens_k: Tensor | None = None,
    max_seqlen_q: int | None = None,
    max_seqlen_k: int | None = None,
    seqused_q: Tensor | None = None,
    seqused_k: Tensor | None = None,
    page_table: Tensor | None = None,
    num_splits: int = 0,
) -> tuple[Tensor, Tensor]:
    """Thin typed wrapper over ``attn_gym::fa4_fp8_fwd``."""
    scale = (q.shape[-1] ** -0.5) if softmax_scale is None else float(softmax_scale)
    wl, wr = window_size
    return _fa4_fp8_fwd_op(
        q,
        k,
        v,
        descale_q,
        descale_k,
        descale_v,
        bool(causal),
        scale,
        -1 if wl is None else int(wl),
        -1 if wr is None else int(wr),
        float(softcap),
        learnable_sink,
        cu_seqlens_q,
        cu_seqlens_k,
        0 if max_seqlen_q is None else int(max_seqlen_q),
        0 if max_seqlen_k is None else int(max_seqlen_k),
        seqused_q,
        seqused_k,
        page_table,
        int(num_splits),
    )


def fa4_mxfp8_fwd(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    sfq: Tensor,
    sfk: Tensor,
    *,
    sfv: Tensor | None = None,
    v_bf16: Tensor | None = None,
    causal: bool = False,
    softmax_scale: float | None = None,
    pv_normalizer: PvNormalizer = "rounded_p",
    window_size: tuple[int | None, int | None] = (None, None),
    softcap: float = 0.0,
    learnable_sink: Tensor | None = None,
    return_stats: bool = False,
) -> tuple[Tensor, Tensor, Tensor | None]:
    """Thin typed wrapper over ``attn_gym::fa4_mxfp8_fwd``."""
    scale = (q.shape[-1] ** -0.5) if softmax_scale is None else float(softmax_scale)
    wl, wr = window_size
    out, lse, stats = _fa4_mxfp8_fwd_op(
        q,
        k,
        v,
        sfq,
        sfk,
        sfv,
        v_bf16,
        bool(causal),
        scale,
        pv_normalizer,
        -1 if wl is None else int(wl),
        -1 if wr is None else int(wr),
        float(softcap),
        learnable_sink,
        bool(return_stats),
    )
    return out, lse, (stats if return_stats else None)


def fa4_mxfp8_bwd(
    dout: Tensor,
    q_hat: Tensor,
    k_hat: Tensor,
    v_hat: Tensor,
    out_rot: Tensor,
    stats: Tensor,
    *,
    v_band: Tensor | None = None,
    causal: bool = False,
    softmax_scale: float,
    native_pv: bool,
    deterministic: bool = False,
) -> tuple[Tensor, Tensor, Tensor]:
    """Thin typed wrapper over ``attn_gym::fa4_mxfp8_bwd``."""
    return _fa4_mxfp8_bwd_op(
        dout,
        q_hat,
        k_hat,
        v_hat,
        out_rot,
        stats,
        v_band,
        bool(causal),
        float(softmax_scale),
        bool(native_pv),
        bool(deterministic),
    )
