# Copyright (c) 2025-2026 Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Public user-facing APIs for FP8 and MXFP8 low-precision attention.

Layered boundary architecture:
  - Layer 1 (``attn_gym.lowp.quant``): standalone ``torch.library.define`` / ``impl`` and
    Inductor-fusable quantization and Hadamard rotation primitives (``quantize_fp8``,
    ``quantize_mxfp8``, ``hadamard_transform``).
  - Layer 2 (``attn_gym.lowp.impl.flash_attn_glue``): thin FA4 ``define`` / ``impl`` kernel
    wrappers taking already-quantized FP8 / MXFP8 payloads and scale buffers directly
    (``fa4_fp8_fwd``, ``fa4_mxfp8_fwd``, ``fa4_mxfp8_bwd``).
  - Layer 3 (this module): composable functional APIs (``fp8_attention``, ``mxfp8_attention``,
    ``sdpa_mxfp8``) accepting either dense floating tensors or pre-quantized ``FP8Tensor`` /
    ``MXFP8Tensor`` inputs, tracing cleanly through ``torch.compile(fullgraph=True)``.
"""

from __future__ import annotations

import importlib.util
import math
from typing import Any

import torch
from torch import Tensor

from attn_gym._backends.arch import cuda_runs_sm100_kernels, get_device_properties
from attn_gym.lowp.impl.flash_attn_glue import (
    _mask_seqused_q_outputs,
    detect_flash_attn_fp8_caps,
    fa4_fp8_fwd,
    fa4_mxfp8_bwd,
    fa4_mxfp8_fwd,
    flash_attn_supports_fp8_fwd,
    flash_attn_supports_mxfp8_fwd,
)
from attn_gym.lowp.impl.reference import (
    normalize_window_size,
    ref_fp8_attention_fwd,
    ref_interleave_sf,
    ref_mxfp8_attention_bwd,
    ref_mxfp8_attention_fwd,
    ref_mxfp8_decode,
    ref_quantize_fp8_paged,
)
from attn_gym.lowp.kv_cache import LowPrecisionKVCache
from attn_gym.lowp.quant import hadamard_transform, quantize_fp8, quantize_mxfp8
from attn_gym.lowp.types import (
    LOWP_ATTN_KERNEL_OPTION_SPEC,
    LOWP_DECODE_KERNEL_OPTION_SPEC,
    LOWP_FP8_ATTN_KERNEL_OPTION_SPEC,
    BwdMode,
    FP8Tensor,
    LowPAttentionKernelOptions,
    LowPDecodeKernelOptions,
    LowPFp8AttentionKernelOptions,
    MXFP8Tensor,
    PvNormalizer,
    PvPrecision,
    RotationSpec,
    RoundingMode,
    ScaleRule,
)
from attn_gym.types import Impl, resolve_impl, validate_kernel_options


def _same_basis(a: RotationSpec | None, b: RotationSpec | None) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    return a.kind == b.kind and a.block_size == b.block_size and a.seed == b.seed


def _validate_qkv_4d(
    q: Tensor | MXFP8Tensor | FP8Tensor,
    k: Tensor | MXFP8Tensor | FP8Tensor,
    v: Tensor | MXFP8Tensor | FP8Tensor,
    op_name: str,
) -> tuple[int, int, int, int, int, int, int]:
    q_t = q.data if isinstance(q, (MXFP8Tensor, FP8Tensor)) else q
    k_t = k.data if isinstance(k, (MXFP8Tensor, FP8Tensor)) else k
    v_t = v.data if isinstance(v, (MXFP8Tensor, FP8Tensor)) else v
    for name, ten in (("q", q_t), ("k", k_t), ("v", v_t)):
        if not ten.is_floating_point():
            raise TypeError(f"{op_name} requires floating-point {name}, got {ten.dtype}")
    if q_t.ndim != 4 or k_t.ndim != 4 or v_t.ndim != 4:
        raise ValueError(
            f"{op_name} expects 4-D (B, S, H, D) tensors, got "
            f"Q={tuple(q_t.shape)}, K={tuple(k_t.shape)}, V={tuple(v_t.shape)}"
        )
    b, s_q, h_q, d = q_t.shape
    b_k, s_k, h_kv, d_k = k_t.shape
    b_v, s_v, h_v, d_v = v_t.shape
    if b != b_k or b != b_v or s_k != s_v or h_kv != h_v:
        raise ValueError(f"mismatched Q/K/V shapes: Q={tuple(q_t.shape)}, K={tuple(k_t.shape)}, V={tuple(v_t.shape)}")
    if d != d_k:
        raise ValueError(f"{op_name} requires matching Q/K head_dim, got Q={d}, K={d_k}")
    if h_q % h_kv != 0:
        raise ValueError(f"H_q ({h_q}) must be divisible by H_kv ({h_kv})")
    return b, s_q, s_k, h_q, h_kv, d, d_v


def _validate_mx_inputs(
    q: Tensor | MXFP8Tensor,
    k: Tensor | MXFP8Tensor,
    v: Tensor | MXFP8Tensor,
    rot: RotationSpec,
) -> None:
    """Validate rotation-basis consistency when any operand is a pre-quantized MXFP8Tensor."""
    q_rot = q.rotation if isinstance(q, MXFP8Tensor) else (rot if rot.rotates_qk else None)
    k_rot = k.rotation if isinstance(k, MXFP8Tensor) else (rot if rot.rotates_qk else None)
    if isinstance(q, MXFP8Tensor) and rot.rotates_qk and not _same_basis(q.rotation, rot):
        raise ValueError(f"pre-quantized Q rotation ({q.rotation}) conflicts with requested rotation ({rot})")
    if isinstance(k, MXFP8Tensor) and rot.rotates_qk and not _same_basis(k.rotation, rot):
        raise ValueError(f"pre-quantized K rotation ({k.rotation}) conflicts with requested rotation ({rot})")
    if not _same_basis(q_rot, k_rot):
        raise ValueError(f"Q and K must share the same rotation basis, got Q={q_rot} vs K={k_rot}")
    if isinstance(v, MXFP8Tensor) and rot.rotates_v and not _same_basis(v.rotation, rot):
        raise ValueError(f"pre-quantized V rotation ({v.rotation}) conflicts with requested rotation ({rot})")


def _validate_softmax_scale(scale: float) -> None:
    """Validate softmax_scale is finite, non-negative, and safe when multiplied by log2(e) in FP32."""
    f32_log2_max = float(torch.finfo(torch.float32).max) / math.log2(math.e)
    if not math.isfinite(scale) or scale < 0.0 or scale > f32_log2_max:
        raise ValueError(
            f"softmax_scale must be finite with softmax_scale * log2(e) <= float32 max and >= 0, got {scale!r}"
        )


def _validate_attn_math_options(
    pv_precision: str,
    pv_normalizer: str,
    scale_rule: str,
    bwd_mode: str,
    rounding: str,
    softmax_scale: float,
    softcap: float,
) -> None:
    if pv_precision not in ("bf16", "mxfp8"):
        raise ValueError(f"pv_precision must be 'bf16' or 'mxfp8', got {pv_precision!r}")
    if pv_normalizer not in ("rounded_p", "fp32"):
        raise ValueError(f"pv_normalizer must be 'rounded_p' or 'fp32', got {pv_normalizer!r}")
    if scale_rule not in ("ceil", "floor"):
        raise ValueError(f"scale_rule must be 'ceil' or 'floor', got {scale_rule!r}")
    if bwd_mode not in ("mirror_bf16", "mxfp8"):
        raise ValueError(f"bwd_mode must be 'mirror_bf16' or 'mxfp8', got {bwd_mode!r}")
    if rounding not in ("rtn", "sr"):
        raise ValueError(f"rounding must be 'rtn' or 'sr', got {rounding!r}")
    _validate_softmax_scale(softmax_scale)
    if not math.isfinite(softcap) or softcap < 0.0:
        raise ValueError(f"softcap must be finite and >= 0, got {softcap!r}")


def _ensure_interleaved_mx(
    x: Tensor | MXFP8Tensor,
    *,
    axis: int,
    rotation: RotationSpec | None,
    return_dequant: bool,
) -> tuple[MXFP8Tensor, Tensor | None]:
    """Prepare an operand via Layer-1 ``quantize_mxfp8`` or accept a pre-quantized MXFP8Tensor."""
    if isinstance(x, MXFP8Tensor):
        expected_axis = axis % x.ndim
        if x.normalized_axis != expected_axis:
            raise ValueError(
                f"FlashAttention MXFP8 glue expects scale axis {expected_axis}, "
                f"got MXFP8Tensor with axis={x.normalized_axis}"
            )
        mx = x
        if x.layout == "raw":
            sf_raw = x.scale if x.normalized_axis == 3 else x.scale.permute(0, 3, 2, 1).contiguous()
            sf_int = ref_interleave_sf(sf_raw)
            mx = MXFP8Tensor(
                data=x.data,
                scale=sf_int,
                axis=x.axis,
                layout="interleaved_sf",
                scale_rule=x.scale_rule,
                rotation=x.rotation,
            )
        elif x.layout != "interleaved_sf":
            raise ValueError(
                f"FlashAttention MXFP8 glue expects MXFP8Tensor with layout 'interleaved_sf' or 'raw', got {x.layout!r}"
            )
        hat = mx.dequantize(dtype=torch.bfloat16, unrotate=False) if return_dequant else None
        return mx, hat
    res = quantize_mxfp8(
        x,
        axis=axis,
        layout="interleaved_sf",
        scale_rule="ceil",
        rounding="rtn",
        rotation=rotation,
        return_dequant=return_dequant,
        impl="fused",
    )
    if return_dequant:
        assert isinstance(res, tuple)
        return res
    assert isinstance(res, MXFP8Tensor)
    return res, None


# ------------------------------------------------------------------ Autograd functions


class _RefMXFP8AttentionFn(torch.autograd.Function):
    """FP64/FP32 reference MXFP8 attention forward + FA4-mirrored backward.

    For ``pv_precision='bf16'`` (QK-only) the backward matches the quantized-QK forward;
    for ``pv_precision='mxfp8'`` it mirrors FA4 ``MxMirrorBwd`` (recomputing ``P_hat``
    against the saved final row max rather than differentiating the online reverse tile loop).
    """

    @staticmethod
    def forward(
        ctx: Any,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        causal: bool,
        softmax_scale: float,
        pv_precision: PvPrecision,
        pv_normalizer: PvNormalizer,
        scale_rule: ScaleRule,
        rotation: RotationSpec,
        window_size: tuple[int | None, int | None],
        softcap: float,
        learnable_sink: Tensor | None,
        bwd_mode: BwdMode,
        rounding: RoundingMode,
        sr_seed: int,
    ) -> tuple[Tensor, Tensor]:
        ctx.set_materialize_grads(False)
        out, lse, stats = ref_mxfp8_attention_fwd(
            q,
            k,
            v,
            causal=causal,
            softmax_scale=softmax_scale,
            pv_precision=pv_precision,
            pv_normalizer=pv_normalizer,
            rotation=rotation,
            scale_rule=scale_rule,
            window_size=window_size,
            softcap=softcap,
            learnable_sink=learnable_sink,
        )
        ctx.save_for_backward(q, k, v, out, stats)
        ctx.mark_non_differentiable(lse)
        ctx.meta = (
            causal,
            softmax_scale,
            pv_precision,
            scale_rule,
            rotation,
            window_size,
            softcap,
            learnable_sink is not None,
            bwd_mode,
            rounding,
            sr_seed,
        )
        return out, lse

    @staticmethod
    def backward(ctx: Any, dout: Tensor | None, _dlse: Tensor | None) -> tuple[Any, ...]:
        if dout is None:
            return (None,) * 15
        q, k, v, out, stats = ctx.saved_tensors
        (
            causal,
            softmax_scale,
            pv_precision,
            scale_rule,
            rotation,
            window_size,
            softcap,
            has_sink,
            bwd_mode,
            rounding,
            sr_seed,
        ) = ctx.meta
        has_custom_win = window_size[0] is not None or (
            window_size[1] is not None and not (causal and window_size[1] == 0)
        )
        if has_custom_win or softcap > 0.0 or has_sink:
            raise NotImplementedError(
                "reference MXFP8 backward does not yet support window_size, softcap, or learnable_sink"
            )
        dq, dk, dv = ref_mxfp8_attention_bwd(
            dout,
            q,
            k,
            v,
            out,
            stats,
            causal=causal,
            softmax_scale=softmax_scale,
            pv_precision=pv_precision,
            rotation=rotation,
            scale_rule=scale_rule,
            bwd_mode=bwd_mode,
            bwd_rounding=rounding,
            sr_seed=sr_seed,
        )
        return (
            dq if ctx.needs_input_grad[0] else None,
            dk if ctx.needs_input_grad[1] else None,
            dv if ctx.needs_input_grad[2] else None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


class _FA4MXFP8AttentionFn(torch.autograd.Function):
    """Differentiable Layer-1 + Layer-2 FlashAttention MXFP8 forward + mirrored BF16 backward."""

    @staticmethod
    def forward(
        ctx: Any,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        causal: bool,
        softmax_scale: float,
        pv_precision: PvPrecision,
        pv_normalizer: PvNormalizer,
        rotation: RotationSpec,
        rounding: RoundingMode,
        sr_seed: int,
        backend: str,
    ) -> tuple[Tensor, Tensor]:
        ctx.set_materialize_grads(False)
        native_pv = pv_precision == "mxfp8"
        qk_rot = RotationSpec("qk", rotation.kind, rotation.block_size, rotation.seed) if rotation.rotates_qk else None
        q_mx, q_hat = _ensure_interleaved_mx(q, axis=3, rotation=qk_rot, return_dequant=True)
        k_mx, k_hat = _ensure_interleaved_mx(k, axis=3, rotation=qk_rot, return_dequant=True)
        v_work = (
            hadamard_transform(
                v,
                block_size=rotation.resolve_block_size(v.shape[-1]),
                kind=rotation.kind,
                seed=rotation.seed,
            )
            if rotation.rotates_v
            else v.contiguous()
        )
        v_band: Tensor | None = None
        if native_pv:
            v_mx, v_hat = _ensure_interleaved_mx(v_work, axis=1, rotation=None, return_dequant=True)
            v_fwd = v_mx.data
            sfv: Tensor | None = v_mx.scale
            if causal:
                v_band = v_work.to(torch.bfloat16).contiguous()
        else:
            v_fwd = v_work.to(torch.bfloat16).contiguous()
            sfv = None
            v_hat = v_fwd

        out_rot, lse, stats = fa4_mxfp8_fwd(
            q_mx.data,
            k_mx.data,
            v_fwd,
            q_mx.scale,
            k_mx.scale,
            sfv=sfv,
            v_bf16=v_band,
            causal=causal,
            softmax_scale=softmax_scale,
            pv_normalizer=pv_normalizer,
            return_stats=True,
        )
        assert stats is not None and q_hat is not None and k_hat is not None and v_hat is not None
        out = (
            hadamard_transform(
                out_rot,
                block_size=rotation.resolve_block_size(out_rot.shape[-1]),
                kind=rotation.kind,
                seed=rotation.seed,
                inverse=True,
            ).to(q.dtype)
            if rotation.rotates_v
            else out_rot.to(q.dtype)
        )
        ctx.save_for_backward(
            q_hat,
            k_hat,
            v_hat,
            out_rot,
            stats,
            v_band if v_band is not None else q.new_empty((0,), dtype=torch.bfloat16),
        )
        ctx.mark_non_differentiable(lse)
        # Save resolved forward option policy with saved state so backward never reads caller dicts.
        ctx.meta = (
            causal,
            softmax_scale,
            native_pv,
            rotation,
            rounding,
            sr_seed,
            backend,
            q.dtype,
            k.dtype,
            v.dtype,
        )
        return out, lse

    @staticmethod
    def backward(ctx: Any, dout: Tensor | None, _dlse: Tensor | None) -> tuple[Any, ...]:
        if dout is None:
            return (None,) * 11
        q_hat, k_hat, v_hat, out_rot, stats, v_band_raw = ctx.saved_tensors
        causal, softmax_scale, native_pv, rotation, rounding, sr_seed, backend, q_dt, k_dt, v_dt = ctx.meta
        if backend != "flash_attn":
            raise ValueError(f"unsupported saved mxfp8_attention backward backend: {backend!r}")
        dout_work = (
            hadamard_transform(
                dout,
                block_size=rotation.resolve_block_size(dout.shape[-1]),
                kind=rotation.kind,
                seed=rotation.seed,
            ).to(torch.bfloat16)
            if rotation.rotates_v
            else dout.to(torch.bfloat16)
        ).contiguous()
        if rounding == "sr":
            _, dout_sr = quantize_mxfp8(
                dout_work,
                axis=-1,
                layout="raw",
                rounding="sr",
                seed=sr_seed,
                return_dequant=True,
                impl="fused",
            )
            dout_work = dout_sr
        dq, dk, dv = fa4_mxfp8_bwd(
            dout_work,
            q_hat,
            k_hat,
            v_hat,
            out_rot,
            stats,
            v_band=v_band_raw if v_band_raw.numel() > 0 else None,
            causal=causal,
            softmax_scale=softmax_scale,
            native_pv=native_pv,
            deterministic=torch.are_deterministic_algorithms_enabled(),
        )
        if rotation.rotates_qk:
            blk = rotation.resolve_block_size(dq.shape[-1])
            dq = hadamard_transform(dq, block_size=blk, kind=rotation.kind, seed=rotation.seed, inverse=True)
            dk = hadamard_transform(dk, block_size=blk, kind=rotation.kind, seed=rotation.seed, inverse=True)
        if rotation.rotates_v:
            blk_v = rotation.resolve_block_size(dv.shape[-1])
            dv = hadamard_transform(dv, block_size=blk_v, kind=rotation.kind, seed=rotation.seed, inverse=True)
        return (
            dq.to(q_dt) if ctx.needs_input_grad[0] else None,
            dk.to(k_dt) if ctx.needs_input_grad[1] else None,
            dv.to(v_dt) if ctx.needs_input_grad[2] else None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


# ------------------------------------------------------------------ Public APIs


def fp8_attention(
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
    max_seqlen_q: int | None = None,
    max_seqlen_k: int | None = None,
    seqused_q: Tensor | None = None,
    seqused_k: Tensor | None = None,
    page_table: Tensor | None = None,
    return_lse: bool = False,
    impl: Impl | str = Impl.FUSED,
    kernel_options: LowPFp8AttentionKernelOptions | None = None,
) -> Tensor | tuple[Tensor, Tensor]:
    """Per-(batch, kv_head) FP8 attention composing Layer-1 ``quantize_fp8`` + Layer-2 FA4 glue.

    Accepts either floating-point tensors (BF16/FP16/FP32) or pre-quantized :class:`FP8Tensor`
    descriptors matching ``flash_attn.cute.interface.TensorwiseScales``. Supports dense
    ``(B, S, H, D)`` and varlen ``(T, H, D)`` layouts, paged KV, local sliding windows,
    softcap, learnable sinks, and split-KV. Both dense and pre-quantized paths trace cleanly
    under ``torch.compile(fullgraph=True)``.
    """
    resolved_impl = resolve_impl(impl)
    opts = validate_kernel_options(kernel_options, LOWP_FP8_ATTN_KERNEL_OPTION_SPEC, op_name="fp8_attention")
    num_splits = opts["num_splits"]
    if type(num_splits) is bool:
        raise TypeError("kernel_options['num_splits'] must be an int, not bool")
    if num_splits < 0:
        raise ValueError(f"kernel_options['num_splits'] must be >= 0, got {num_splits}")
    if fp8_dtype not in (torch.float8_e4m3fn, torch.float8_e5m2):
        raise TypeError(f"fp8_dtype must be float8_e4m3fn or float8_e5m2, got {fp8_dtype}")
    if page_table is not None and cu_seqlens_k is not None:
        raise ValueError("cu_seqlens_k is not supported when page_table is provided")
    is_varlen = cu_seqlens_q is not None or cu_seqlens_k is not None
    q_t = q.data if isinstance(q, FP8Tensor) else q
    k_t = k.data if isinstance(k, FP8Tensor) else k
    v_t = v.data if isinstance(v, FP8Tensor) else v
    for name, ten in (("q", q_t), ("k", k_t), ("v", v_t)):
        if not ten.is_floating_point():
            raise TypeError(f"fp8_attention requires floating-point {name}, got {ten.dtype}")
    if is_varlen:
        if cu_seqlens_q is None or (cu_seqlens_k is None and page_table is None):
            raise ValueError("varlen fp8_attention requires cu_seqlens_q and (cu_seqlens_k or page_table)")
        if q_t.ndim != 3:
            raise ValueError(f"varlen fp8_attention expects 3-D Q (T, H, D), got {tuple(q_t.shape)}")
        b_logical = int(cu_seqlens_q.numel()) - 1
        d = q_t.shape[-1]
        h_kv = k_t.shape[-2]
        h_q = q_t.shape[-2]
        if h_q % h_kv != 0:
            raise ValueError(f"H_q ({h_q}) must be divisible by H_kv ({h_kv})")
    elif page_table is not None:
        if q_t.ndim != 4 or k_t.ndim != 4 or v_t.ndim != 4:
            raise ValueError(
                f"paged fp8_attention expects 4-D Q/K/V, got Q={tuple(q_t.shape)}, K={tuple(k_t.shape)}, V={tuple(v_t.shape)}"
            )
        b_logical = q_t.shape[0]
        d = q_t.shape[-1]
        h_kv = k_t.shape[-2]
        h_q = q_t.shape[-2]
        if h_q % h_kv != 0:
            raise ValueError(f"H_q ({h_q}) must be divisible by H_kv ({h_kv})")
    else:
        b_logical, _, _, h_q, h_kv, d, _ = _validate_qkv_4d(q, k, v, "fp8_attention")
    if page_table is not None and page_table.shape[0] != b_logical:
        raise ValueError(f"page_table batch dim ({page_table.shape[0]}) must match batch size ({b_logical})")
    for name, opnd in (("q", q), ("k", k), ("v", v)):
        if isinstance(opnd, FP8Tensor) and opnd.descale is not None and tuple(opnd.descale.shape) != (b_logical, h_kv):
            raise ValueError(f"{name}.descale must have shape ({b_logical}, {h_kv}), got {tuple(opnd.descale.shape)}")

    wl, wr, eff_causal = normalize_window_size(window_size, causal=causal)
    norm_window = (wl, wr)
    causal = eff_causal
    scale = (d**-0.5) if softmax_scale is None else float(softmax_scale)
    _validate_softmax_scale(scale)
    if not math.isfinite(softcap) or softcap < 0.0:
        raise ValueError(f"softcap must be finite and >= 0, got {softcap!r}")

    participating_tensors = [q_t, k_t, v_t]
    for opnd in (q, k, v):
        if isinstance(opnd, FP8Tensor) and opnd.descale is not None:
            participating_tensors.append(opnd.descale)
    if learnable_sink is not None:
        participating_tensors.append(learnable_sink)
    if torch.is_grad_enabled() and any(t.requires_grad for t in participating_tensors):
        raise NotImplementedError(
            "fp8_attention is forward-only and does not support autograd; "
            "run under torch.no_grad() or use mxfp8_attention"
        )

    target_dtype = torch.bfloat16 if isinstance(q, FP8Tensor) else q_t.dtype
    if resolved_impl is Impl.REFERENCE:
        out, lse = ref_fp8_attention_fwd(
            q,
            k,
            v,
            fp8_dtype=fp8_dtype,
            causal=causal,
            softmax_scale=scale,
            window_size=norm_window,
            softcap=softcap,
            learnable_sink=learnable_sink,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            seqused_q=seqused_q,
            seqused_k=seqused_k,
            page_table=page_table,
            out_dtype=target_dtype,
        )
        return (out, lse) if return_lse else out

    _ = opts["backend"]
    if not q_t.is_cuda:
        raise RuntimeError("fp8_attention(impl='fused') requires CUDA tensors; pass impl='reference' on CPU")
    if not cuda_runs_sm100_kernels(q_t.device):
        raise RuntimeError(
            "fp8_attention(impl='fused') requires an SM100-family GPU (SM100/SM103/SM107); "
            "pass impl='reference' on older GPUs or CPU"
        )
    if scale == 0.0:
        raise ValueError(
            "fp8_attention(impl='fused') requires softmax_scale > 0 (FA4 scales -inf masked scores); "
            "pass impl='reference' for softmax_scale=0"
        )
    dv = v_t.shape[-1]
    if num_splits > 1 and d != dv:
        raise ValueError(
            f"kernel_options['num_splits']={num_splits} is not supported by the 'flash_attn' backend "
            f"when head_dim_qk ({d}) != head_dim_v ({dv}); omit num_splits or set 0/1"
        )
    if not flash_attn_supports_fp8_fwd():
        raise RuntimeError(
            f"fp8_attention(impl='fused') requires flash_attn.cute with TensorwiseScales "
            f"(caps={detect_flash_attn_fp8_caps()}); pass impl='reference' for CPU/reference"
        )

    # Empty sequence short-circuit (zero-token Q or K).
    if (not is_varlen and (q_t.shape[1] == 0 or (page_table is None and k_t.shape[1] == 0))) or (
        is_varlen and q_t.shape[0] == 0
    ):
        dv = v_t.shape[-1]
        if is_varlen:
            out_e = torch.zeros((q_t.shape[0], q_t.shape[1], dv), dtype=target_dtype, device=q_t.device)
            lse_e = torch.full((q_t.shape[1], q_t.shape[0]), float("-inf"), dtype=torch.float32, device=q_t.device)
        else:
            out_e = torch.zeros(
                (q_t.shape[0], q_t.shape[1], q_t.shape[2], dv),
                dtype=target_dtype,
                device=q_t.device,
            )
            if q_t.shape[1] > 0 and learnable_sink is not None:
                lse_e = (
                    learnable_sink.to(dtype=torch.float32, device=q_t.device)
                    .reshape(1, h_q, 1)
                    .expand(q_t.shape[0], h_q, q_t.shape[1])
                    .contiguous()
                )
            else:
                lse_e = torch.full(
                    (q_t.shape[0], q_t.shape[2], q_t.shape[1]),
                    float("-inf"),
                    dtype=torch.float32,
                    device=q_t.device,
                )
        if seqused_q is not None:
            out_e, lse_e = _mask_seqused_q_outputs(out_e, lse_e, seqused_q, cu_seqlens_q)
        return (out_e, lse_e) if return_lse else out_e

    # Layer 1: quantize floating inputs to per-(B, H_kv) FP8Tensor.
    # Paged pools use a shared-page-safe per-KV-head scale broadcast to (B, H_kv).
    q_fp8 = (
        q
        if isinstance(q, FP8Tensor)
        else quantize_fp8(q, dtype=fp8_dtype, num_kv_heads=h_kv, cu_seqlens=cu_seqlens_q, seqused=seqused_q)
    )
    if page_table is not None:
        k_fp8 = (
            k
            if isinstance(k, FP8Tensor)
            else ref_quantize_fp8_paged(
                k, batch_size=b_logical, dtype=fp8_dtype, page_table=page_table, seqused=seqused_k
            )
        )
        v_fp8 = (
            v
            if isinstance(v, FP8Tensor)
            else ref_quantize_fp8_paged(
                v, batch_size=b_logical, dtype=fp8_dtype, page_table=page_table, seqused=seqused_k
            )
        )
    else:
        k_fp8 = (
            k
            if isinstance(k, FP8Tensor)
            else quantize_fp8(k, dtype=fp8_dtype, num_kv_heads=h_kv, cu_seqlens=cu_seqlens_k, seqused=seqused_k)
        )
        v_fp8 = (
            v
            if isinstance(v, FP8Tensor)
            else quantize_fp8(v, dtype=fp8_dtype, num_kv_heads=h_kv, cu_seqlens=cu_seqlens_k, seqused=seqused_k)
        )

    # Layer 2: thin FA4 TensorwiseScales custom_op.
    out, lse = fa4_fp8_fwd(
        q_fp8.data.contiguous(),
        k_fp8.data.contiguous(),
        v_fp8.data.contiguous(),
        descale_q=q_fp8.descale,
        descale_k=k_fp8.descale,
        descale_v=v_fp8.descale,
        causal=causal,
        softmax_scale=scale,
        window_size=norm_window,
        softcap=softcap,
        learnable_sink=learnable_sink,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        seqused_q=seqused_q,
        seqused_k=seqused_k,
        page_table=page_table,
        num_splits=num_splits,
    )
    if out.dtype != target_dtype:
        out = out.to(target_dtype)
    return (out, lse) if return_lse else out


def mxfp8_attention(
    q: Tensor | MXFP8Tensor,
    k: Tensor | MXFP8Tensor,
    v: Tensor | MXFP8Tensor,
    *,
    causal: bool = False,
    softmax_scale: float | None = None,
    pv_precision: PvPrecision = "mxfp8",
    pv_normalizer: PvNormalizer = "rounded_p",
    scale_rule: ScaleRule = "ceil",
    rotation: RotationSpec | None = None,
    window_size: tuple[int | None, int | None] = (None, None),
    softcap: float = 0.0,
    learnable_sink: Tensor | None = None,
    bwd_mode: BwdMode = "mirror_bf16",
    rounding: RoundingMode = "rtn",
    sr_seed: int = 0,
    return_lse: bool = False,
    impl: Impl | str = Impl.FUSED,
    kernel_options: LowPAttentionKernelOptions | None = None,
) -> Tensor | tuple[Tensor, Tensor]:
    """Composable MXFP8 scaled dot-product attention in ``(B, S, H, D)`` layout.

    Composes Layer-1 prep ops (``hadamard_transform``, ``quantize_mxfp8``) with Layer-2
    FlashAttention CuTe ``BlockScales`` glue (``fa4_mxfp8_fwd`` / ``fa4_mxfp8_bwd``). Accepts
    either dense floating-point tensors (BF16/FP16/FP32) or pre-quantized :class:`MXFP8Tensor`
    operands, tracing both paths cleanly through ``torch.compile(fullgraph=True)``. Use
    ``impl='reference'`` for the exact FP64/FP32 oracle on CPU or CUDA.
    """
    resolved_impl = resolve_impl(impl)
    opts = validate_kernel_options(kernel_options, LOWP_ATTN_KERNEL_OPTION_SPEC, op_name="mxfp8_attention")
    rot = rotation if rotation is not None else RotationSpec()
    b, s_q, s_k, h_q, _h_kv, d, dv = _validate_qkv_4d(q, k, v, "mxfp8_attention")
    if d != dv:
        raise ValueError(f"mxfp8_attention requires equal Q/K/V head_dim, got Q={d}, V={dv}")
    scale = (d**-0.5) if softmax_scale is None else float(softmax_scale)
    _validate_attn_math_options(pv_precision, pv_normalizer, scale_rule, bwd_mode, rounding, scale, softcap)
    _validate_mx_inputs(q, k, v, rot)

    wl, wr, eff_causal = normalize_window_size(window_size, causal=causal)
    norm_window = (wl, wr)
    causal = eff_causal
    has_custom_window = wl is not None or (wr is not None and not (causal and wr == 0))
    any_mx = isinstance(q, MXFP8Tensor) or isinstance(k, MXFP8Tensor) or isinstance(v, MXFP8Tensor)
    grad_enabled = torch.is_grad_enabled()
    participating_grad = grad_enabled and (
        any(
            (x.data.requires_grad or x.scale.requires_grad) if isinstance(x, MXFP8Tensor) else x.requires_grad
            for x in (q, k, v)
        )
        or (learnable_sink is not None and learnable_sink.requires_grad)
    )
    if participating_grad:
        if any_mx:
            raise NotImplementedError(
                "autograd with pre-quantized MXFP8Tensor operands is not supported; "
                "pass floating-point Q/K/V or run under torch.no_grad()"
            )
        if learnable_sink is not None and learnable_sink.requires_grad:
            raise NotImplementedError("autograd through learnable_sink is not yet supported in mxfp8_attention")
    needs_grad = participating_grad

    q_t = q.data if isinstance(q, MXFP8Tensor) else q
    target_dtype = torch.bfloat16 if isinstance(q, MXFP8Tensor) else q_t.dtype

    if resolved_impl is Impl.REFERENCE:
        if needs_grad:
            if has_custom_window or softcap > 0.0 or learnable_sink is not None:
                raise NotImplementedError(
                    "reference MXFP8 backward does not yet support window_size, softcap, or learnable_sink"
                )
            assert isinstance(q, Tensor) and isinstance(k, Tensor) and isinstance(v, Tensor)
            out, lse = _RefMXFP8AttentionFn.apply(
                q,
                k,
                v,
                causal,
                scale,
                pv_precision,
                pv_normalizer,
                scale_rule,
                rot,
                norm_window,
                softcap,
                learnable_sink,
                bwd_mode,
                rounding,
                sr_seed,
            )
        else:
            out, lse, _ = ref_mxfp8_attention_fwd(
                q,
                k,
                v,
                causal=causal,
                softmax_scale=scale,
                pv_precision=pv_precision,
                pv_normalizer=pv_normalizer,
                rotation=rot,
                scale_rule=scale_rule,
                window_size=norm_window,
                softcap=softcap,
                learnable_sink=learnable_sink,
                out_dtype=target_dtype,
            )
        return (out, lse) if return_lse else out

    resolved_backend = "flash_attn" if opts["backend"] in ("auto", "flash_attn") else opts["backend"]
    if not q_t.is_cuda:
        raise RuntimeError("mxfp8_attention(impl='fused') requires CUDA tensors; pass impl='reference' on CPU")
    is_sm100 = cuda_runs_sm100_kernels(q_t.device)
    caps = detect_flash_attn_fp8_caps()
    fa_ok = is_sm100 and scale > 0.0 and flash_attn_supports_mxfp8_fwd(d, need_stats=needs_grad, scale_rule=scale_rule)
    if (
        needs_grad
        and fa_ok
        and (
            bwd_mode == "mxfp8"
            or not caps.has_mirror_bwd
            or (d == 256 and pv_precision == "mxfp8")
            or has_custom_window
            or softcap > 0.0
            or learnable_sink is not None
        )
    ):
        fa_ok = False
    if not fa_ok:
        raise RuntimeError(
            f"FlashAttention MXFP8 backend unsupported for head_dim={d}, pv_precision={pv_precision!r}, "
            f"scale_rule={scale_rule!r}, softmax_scale={scale}, bwd_mode={bwd_mode!r}, "
            f"needs_grad={needs_grad}, is_sm100={is_sm100} (caps={caps}); "
            "pass impl='reference' for CPU/non-SM100 or exact reference training"
        )
    native_pv = pv_precision == "mxfp8"
    if native_pv and (has_custom_window or softcap > 0.0 or learnable_sink is not None):
        raise NotImplementedError(
            "Native MXFP8 PV does not support window_size, softcap, or learnable_sink; "
            "use pv_precision='bf16' (QK-only MXFP8) or fp8_attention (TensorwiseScales)"
        )

    if s_q == 0 or s_k == 0:
        out_e = torch.zeros((b, s_q, h_q, d), dtype=target_dtype, device=q_t.device)
        if needs_grad:
            assert isinstance(q, Tensor) and isinstance(k, Tensor) and isinstance(v, Tensor)
            # Value-independent 0-element slices avoid FP16 sum overflow (inf * 0 -> NaN).
            zero_link = q.reshape(-1)[:0].sum() + k.reshape(-1)[:0].sum() + v.reshape(-1)[:0].sum()
            out_e = out_e + zero_link.to(target_dtype)
        if s_k == 0 and s_q > 0 and learnable_sink is not None:
            lse_e = (
                learnable_sink.to(dtype=torch.float32, device=q_t.device)
                .reshape(1, h_q, 1)
                .expand(b, h_q, s_q)
                .contiguous()
            )
        else:
            lse_e = torch.full((b, h_q, s_q), float("-inf"), dtype=torch.float32, device=q_t.device)
        return (out_e, lse_e) if return_lse else out_e

    if needs_grad:
        assert isinstance(q, Tensor) and isinstance(k, Tensor) and isinstance(v, Tensor)
        out, lse = _FA4MXFP8AttentionFn.apply(
            q,
            k,
            v,
            causal,
            scale,
            pv_precision,
            pv_normalizer,
            rot,
            rounding,
            sr_seed,
            resolved_backend,
        )
        return (out, lse) if return_lse else out

    # Forward-only path: Layer 1 prep -> Layer 2 fa4_mxfp8_fwd -> optional inverse RHT.
    qk_rot = RotationSpec("qk", rot.kind, rot.block_size, rot.seed) if rot.rotates_qk else None
    q_mx, _ = _ensure_interleaved_mx(q, axis=3, rotation=qk_rot, return_dequant=False)
    k_mx, _ = _ensure_interleaved_mx(k, axis=3, rotation=qk_rot, return_dequant=False)
    v_band: Tensor | None = None
    if native_pv:
        if isinstance(v, MXFP8Tensor):
            v_mx, _ = _ensure_interleaved_mx(v, axis=1, rotation=None, return_dequant=False)
            if causal:
                raise ValueError("causal native MXFP8 PV requires unquantized BF16 V for the diagonal band")
            v_fwd = v_mx.data
            sfv: Tensor | None = v_mx.scale
        else:
            v_work = (
                hadamard_transform(
                    v,
                    block_size=rot.resolve_block_size(v.shape[-1]),
                    kind=rot.kind,
                    seed=rot.seed,
                )
                if rot.rotates_v
                else v.contiguous()
            )
            v_mx, _ = _ensure_interleaved_mx(v_work, axis=1, rotation=None, return_dequant=False)
            v_fwd = v_mx.data
            sfv = v_mx.scale
            if causal:
                v_band = v_work.to(torch.bfloat16).contiguous()
    else:
        if isinstance(v, MXFP8Tensor):
            v_fwd = v.dequantize(dtype=torch.bfloat16, unrotate=False).contiguous()
        elif rot.rotates_v:
            v_fwd = (
                hadamard_transform(
                    v,
                    block_size=rot.resolve_block_size(v.shape[-1]),
                    kind=rot.kind,
                    seed=rot.seed,
                )
                .to(torch.bfloat16)
                .contiguous()
            )
        else:
            v_fwd = v.to(torch.bfloat16).contiguous()
        sfv = None

    out, lse, _ = fa4_mxfp8_fwd(
        q_mx.data,
        k_mx.data,
        v_fwd,
        q_mx.scale,
        k_mx.scale,
        sfv=sfv,
        v_bf16=v_band,
        causal=causal,
        softmax_scale=scale,
        pv_normalizer=pv_normalizer,
        window_size=norm_window,
        softcap=softcap,
        learnable_sink=learnable_sink,
        return_stats=False,
    )
    v_rot_out = rot if rot.rotates_v else None
    if isinstance(v, MXFP8Tensor) and v.rotated and v.rotation is not None and v_rot_out is None:
        v_rot_out = v.rotation
    if v_rot_out is not None:
        out = hadamard_transform(
            out,
            block_size=v_rot_out.resolve_block_size(out.shape[-1]),
            kind=v_rot_out.kind,
            seed=v_rot_out.seed,
            inverse=True,
        )
    if out.dtype != target_dtype:
        out = out.to(target_dtype)
    return (out, lse) if return_lse else out


def sdpa_mxfp8(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    *,
    is_causal: bool = False,
    scale: float | None = None,
    enable_gqa: bool = False,
    pv_precision: PvPrecision = "mxfp8",
    pv_normalizer: PvNormalizer = "rounded_p",
    scale_rule: ScaleRule = "ceil",
    rotation: RotationSpec | None = None,
    window_size: tuple[int | None, int | None] = (None, None),
    softcap: float = 0.0,
    learnable_sink: Tensor | None = None,
    bwd_mode: BwdMode = "mirror_bf16",
    rounding: RoundingMode = "rtn",
    sr_seed: int = 0,
    impl: Impl | str = Impl.FUSED,
    kernel_options: LowPAttentionKernelOptions | None = None,
) -> Tensor:
    """Drop-in ``F.scaled_dot_product_attention``-compatible MXFP8 adapter in ``(B, H, S, D)``."""
    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
        raise ValueError(f"sdpa_mxfp8 expects 4-D (B, H, S, D) tensors, got Q={tuple(query.shape)}")
    if not enable_gqa and query.shape[1] != key.shape[1]:
        raise ValueError(f"H_q ({query.shape[1]}) != H_kv ({key.shape[1]}); pass enable_gqa=True for GQA")
    if is_causal and query.shape[2] != key.shape[2]:
        raise ValueError(
            f"sdpa_mxfp8(is_causal=True) requires Sq == Sk (got Sq={query.shape[2]}, Sk={key.shape[2]}): "
            "PyTorch SDPA uses upper-left causal alignment whereas FlashAttention uses bottom-right; "
            "call mxfp8_attention(..., causal=True) directly for bottom-right alignment"
        )
    out = mxfp8_attention(
        query.transpose(1, 2),
        key.transpose(1, 2),
        value.transpose(1, 2),
        causal=is_causal,
        softmax_scale=scale,
        pv_precision=pv_precision,
        pv_normalizer=pv_normalizer,
        scale_rule=scale_rule,
        rotation=rotation,
        window_size=window_size,
        softcap=softcap,
        learnable_sink=learnable_sink,
        bwd_mode=bwd_mode,
        rounding=rounding,
        sr_seed=sr_seed,
        return_lse=False,
        impl=impl,
        kernel_options=kernel_options,
    )
    assert isinstance(out, Tensor)
    return out.transpose(1, 2)


_DECODE_TILE_M = 128
_DECODE_SF_VEC_SIZE = 32


_HAS_CUTLASS: bool | None = None


@torch._dynamo.assume_constant_result
def _has_cutlass() -> bool:
    global _HAS_CUTLASS
    if _HAS_CUTLASS is None:
        _HAS_CUTLASS = importlib.util.find_spec("cutlass") is not None
    return _HAS_CUTLASS


def _pick_decode_splits(b: int, h_kv: int, max_s: int, head_dim: int, device: torch.device, requested: int) -> int:
    if requested > 0:
        return requested
    max_tiles = max(1, math.ceil(max_s / _DECODE_TILE_M))
    if max_tiles <= 2 or device.type != "cuda":
        return 1
    num_sms = get_device_properties(device).multi_processor_count
    ctas_per_sm = 2 if head_dim <= 128 else 1
    target_ctas = ctas_per_sm * num_sms
    splits = max(1, min(max_tiles, target_ctas // max(1, b * h_kv)))
    return min(splits, 32)


def _validate_decode_op_inputs(
    q_in: Tensor,
    k_data: Tensor,
    v_data: Tensor,
    k_scale: Tensor,
    v_scale: Tensor,
    seqused_k: Tensor,
    num_splits: int,
    scale_rule: str,
) -> tuple[int, int, int, int, int]:
    if q_in.ndim != 4 or k_data.ndim != 4 or v_data.ndim != 4:
        raise ValueError("warpdrive_mxfp8_decode requires 4-D q_in, k_data, and v_data")
    if q_in.dtype not in (torch.bfloat16, torch.float32):
        raise TypeError(f"warpdrive_mxfp8_decode requires bfloat16 or float32 q_in, got {q_in.dtype}")
    if k_data.dtype != torch.float8_e4m3fn or v_data.dtype != torch.float8_e4m3fn:
        raise TypeError(f"k_data and v_data must be float8_e4m3fn, got {k_data.dtype} and {v_data.dtype}")
    if k_scale.dtype != torch.float8_e8m0fnu or v_scale.dtype != torch.float8_e8m0fnu:
        raise TypeError(f"k_scale and v_scale must be float8_e8m0fnu, got {k_scale.dtype} and {v_scale.dtype}")
    dev = q_in.device
    if any(t.device != dev for t in (k_data, v_data, k_scale, v_scale, seqused_k)):
        raise ValueError("all warpdrive_mxfp8_decode tensor operands must be on the same device")
    b, h_kv, qpk, d = q_in.shape
    max_s = k_data.shape[1]
    if d not in (64, 128, 256) or qpk <= 0 or qpk > 32 or max_s < _DECODE_TILE_M:
        raise ValueError(
            f"warpdrive_mxfp8_decode requires D in {{64,128,256}}, 1<=qpk<=32, max_s>={_DECODE_TILE_M}; "
            f"got D={d}, qpk={qpk}, max_s={max_s}"
        )
    if tuple(k_data.shape) != (b, max_s, h_kv, d) or tuple(v_data.shape) != (b, max_s, h_kv, d):
        raise ValueError("k_data and v_data must have shape (B, max_s, H_kv, D)")
    if tuple(k_scale.shape) != (b, max_s, h_kv, d // _DECODE_SF_VEC_SIZE) or tuple(v_scale.shape) != (
        b,
        max_s,
        h_kv,
    ):
        raise ValueError("k_scale/v_scale shapes do not match k_data/v_data")
    if seqused_k.dtype != torch.int32 or tuple(seqused_k.shape) != (b,):
        raise ValueError(f"seqused_k must be int32 ({b},), got {seqused_k.dtype} {tuple(seqused_k.shape)}")
    if scale_rule not in ("ceil", "floor"):
        raise ValueError(f"scale_rule must be 'ceil' or 'floor', got {scale_rule!r}")
    if num_splits < 0:
        raise ValueError(f"num_splits must be >= 0, got {num_splits}")
    return b, h_kv, qpk, d, max_s


def _validate_combine_op_inputs(
    o_partial: Tensor, m_partial: Tensor, l_partial: Tensor, out_dtype: torch.dtype
) -> tuple[int, int, int, int, int]:
    if o_partial.ndim != 5:
        raise ValueError(f"o_partial must be 5-D (B, H_kv, S, qpk, D), got {tuple(o_partial.shape)}")
    if o_partial.dtype != torch.float32 or m_partial.dtype != torch.float32 or l_partial.dtype != torch.float32:
        raise TypeError(
            f"combine_splits requires float32 partials, got {o_partial.dtype}, {m_partial.dtype}, {l_partial.dtype}"
        )
    if out_dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise TypeError(f"combine_splits requires bfloat16, float16, or float32 out_dtype, got {out_dtype}")
    b, h_kv, num_splits, qpk, d = o_partial.shape
    expected_stat = (b, h_kv, num_splits, qpk)
    if tuple(m_partial.shape) != expected_stat or tuple(l_partial.shape) != expected_stat:
        raise ValueError(
            f"m_partial/l_partial must have shape {expected_stat}, got {tuple(m_partial.shape)} and {tuple(l_partial.shape)}"
        )
    if m_partial.device != o_partial.device or l_partial.device != o_partial.device:
        raise ValueError("o_partial, m_partial, and l_partial must be on the same device")
    if d not in (32, 64, 128, 256):
        raise ValueError(f"combine_splits requires head_dim in {{32, 64, 128, 256}}, got {d}")
    return b, h_kv, num_splits, qpk, d


# Eager torch-only operator registration; CUDA kernels are imported lazily inside the impl.
torch.library.define(
    "attn_gym::lowp_warpdrive_mxfp8_decode",
    "(Tensor q_in, Tensor k_data, Tensor v_data, Tensor k_scale, Tensor v_scale, "
    "Tensor seqused_k, float softmax_scale, int num_splits, str scale_rule) -> (Tensor, Tensor, Tensor)",
)
torch.library.define(
    "attn_gym::lowp_combine_splits",
    "(Tensor o_partial, Tensor m_partial, Tensor l_partial, ScalarType out_dtype, float softmax_scale) "
    "-> (Tensor, Tensor)",
)


def _warpdrive_mxfp8_decode_cuda(
    q_in: Tensor,
    k_data: Tensor,
    v_data: Tensor,
    k_scale: Tensor,
    v_scale: Tensor,
    seqused_k: Tensor,
    softmax_scale: float,
    num_splits: int,
    scale_rule: str,
) -> tuple[Tensor, Tensor, Tensor]:
    _validate_decode_op_inputs(q_in, k_data, v_data, k_scale, v_scale, seqused_k, num_splits, scale_rule)
    from attn_gym.lowp.impl.warpdrive_decode import run_warpdrive_mxfp8_decode

    o_p, m_p, l_p, _, _ = run_warpdrive_mxfp8_decode(
        q_in,
        k_data,
        v_data,
        k_scale,
        v_scale,
        seqused_k,
        softmax_scale=softmax_scale,
        num_splits=num_splits,
        scale_rule=scale_rule,  # type: ignore[arg-type]
        checked=False,
    )
    return o_p, m_p, l_p


torch.library.impl("attn_gym::lowp_warpdrive_mxfp8_decode", "CUDA", _warpdrive_mxfp8_decode_cuda)


@torch.library.register_fake("attn_gym::lowp_warpdrive_mxfp8_decode")
def _warpdrive_mxfp8_decode_fake(
    q_in: Tensor,
    k_data: Tensor,
    v_data: Tensor,
    k_scale: Tensor,
    v_scale: Tensor,
    seqused_k: Tensor,
    softmax_scale: float,
    num_splits: int,
    scale_rule: str,
) -> tuple[Tensor, Tensor, Tensor]:
    _ = softmax_scale
    b, h_kv, qpk, d, max_s = _validate_decode_op_inputs(
        q_in, k_data, v_data, k_scale, v_scale, seqused_k, num_splits, scale_rule
    )
    splits = _pick_decode_splits(b, h_kv, max_s, d, q_in.device, num_splits)
    return (
        torch.empty((b, h_kv, splits, qpk, d), dtype=torch.float32, device=q_in.device),
        torch.empty((b, h_kv, splits, qpk), dtype=torch.float32, device=q_in.device),
        torch.empty((b, h_kv, splits, qpk), dtype=torch.float32, device=q_in.device),
    )


def _combine_splits_cuda_dispatch(
    o_partial: Tensor,
    m_partial: Tensor,
    l_partial: Tensor,
    out_dtype: torch.dtype,
    softmax_scale: float,
) -> tuple[Tensor, Tensor]:
    _validate_combine_op_inputs(o_partial, m_partial, l_partial, out_dtype)
    from attn_gym.lowp.impl.split_combine import combine_splits_cuda

    return combine_splits_cuda(o_partial, m_partial, l_partial, out_dtype, softmax_scale)


torch.library.impl("attn_gym::lowp_combine_splits", "CUDA", _combine_splits_cuda_dispatch)


@torch.library.register_fake("attn_gym::lowp_combine_splits")
def _combine_splits_fake(
    o_partial: Tensor,
    m_partial: Tensor,
    l_partial: Tensor,
    out_dtype: torch.dtype,
    softmax_scale: float,
) -> tuple[Tensor, Tensor]:
    _ = softmax_scale
    b, h_kv, _num_splits, qpk, d = _validate_combine_op_inputs(o_partial, m_partial, l_partial, out_dtype)
    h_q = h_kv * qpk
    return (
        torch.empty((b, 1, h_q, d), dtype=out_dtype, device=o_partial.device),
        torch.empty((b, h_q, 1), dtype=torch.float32, device=o_partial.device),
    )


_warpdrive_mxfp8_decode_op = torch.ops.attn_gym.lowp_warpdrive_mxfp8_decode.default
_combine_splits_op = torch.ops.attn_gym.lowp_combine_splits.default


def _validate_decode_public_inputs(
    q: Tensor,
    kv_cache: LowPrecisionKVCache,
    seqused_k: Tensor | None,
) -> tuple[int, int, int, int, Tensor]:
    if q.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise TypeError(f"mxfp8_decode requires bfloat16, float16, or float32 q, got {q.dtype}")
    if q.ndim != 4 or q.shape[1] != 1:
        raise ValueError(f"mxfp8_decode expects q shape (B, 1, H_q, D), got {tuple(q.shape)}")
    b, _, h_q, d = q.shape
    h_kv = kv_cache.num_kv_heads
    if b != kv_cache.batch_size:
        raise ValueError(f"q batch size ({b}) must match kv_cache.batch_size ({kv_cache.batch_size})")
    if d != kv_cache.head_dim:
        raise ValueError(f"q head_dim ({d}) must match kv_cache.head_dim ({kv_cache.head_dim})")
    if h_q % h_kv != 0:
        raise ValueError(f"H_q ({h_q}) must be divisible by H_kv ({h_kv})")
    if q.device != kv_cache.device:
        raise ValueError(f"q device ({q.device}) must match kv_cache device ({kv_cache.device})")
    seqlens = kv_cache.seqlens if seqused_k is None else seqused_k
    if seqlens.dtype != torch.int32 or seqlens.shape != (b,):
        raise ValueError(f"seqused_k must be int32 ({b},), got {seqlens.dtype} {tuple(seqlens.shape)}")
    if seqlens.device != q.device:
        raise ValueError(f"seqused_k device ({seqlens.device}) must match q device ({q.device})")
    return b, h_q, h_kv, d, seqlens.contiguous()


def _decode_fused(
    q: Tensor,
    kv_cache: LowPrecisionKVCache,
    *,
    seqused_k: Tensor | None = None,
    softmax_scale: float | None = None,
    scale_rule: ScaleRule = "ceil",
    num_splits: int = 0,
    backend: str = "auto",
    checked: bool = False,
) -> tuple[Tensor, Tensor]:
    """Validate and execute fused MXFP8 decode on the SM100-family warpdrive SwapAB kernel."""
    if backend not in ("auto", "warpdrive"):
        raise ValueError(f"unsupported decode backend: {backend!r}")
    if torch.is_grad_enabled() and q.requires_grad:
        raise NotImplementedError(
            "mxfp8_decode(impl='fused') does not support autograd; run under torch.no_grad() or pass impl='reference'"
        )
    b, h_q, h_kv, d, seqlens = _validate_decode_public_inputs(q, kv_cache, seqused_k)
    if b == 0 or h_q == 0:
        return (
            torch.empty((b, 1, h_q, d), dtype=q.dtype, device=q.device),
            torch.empty((b, h_q, 1), dtype=torch.float32, device=q.device),
        )

    qpk = h_q // h_kv
    scale = (d**-0.5) if softmax_scale is None else float(softmax_scale)
    rot = kv_cache.rotation
    is_sm100 = q.is_cuda and cuda_runs_sm100_kernels(q.device)
    has_cutlass = _has_cutlass()
    can_warpdrive_swapab = (
        is_sm100
        and has_cutlass
        and not kv_cache.is_paged
        and kv_cache.v_layout == "per_token"
        and d in (64, 128, 256)
        and qpk <= 32
        and kv_cache.max_seqlen >= 128
    )
    if not can_warpdrive_swapab:
        raise RuntimeError(
            "mxfp8_decode(impl='fused') requires SM100-family CUDA + cutlass, contiguous cache, "
            f"v_layout='per_token', head_dim in {{64,128,256}}, GQA<=32, and max_seqlen>=128 "
            f"(got is_sm100={is_sm100}, has_cutlass={has_cutlass}, paged={kv_cache.is_paged}, "
            f"v_layout={kv_cache.v_layout!r}, D={d}, qpk={qpk}, max_seqlen={kv_cache.max_seqlen}); "
            "pass impl='reference' for paged, head_dim, key_block, or CPU decode"
        )

    if rot.rotates_qk:
        q_in = hadamard_transform(
            q.float(),
            block_size=rot.resolve_block_size(d),
            kind=rot.kind,
            seed=rot.seed,
        )
    elif q.dtype == torch.bfloat16:
        q_in = q
    else:
        q_in = q.float()
    q_in_g = q_in.reshape(b, h_kv, qpk, d).contiguous()
    if checked:
        from attn_gym.lowp.impl.warpdrive_decode import run_warpdrive_mxfp8_decode

        o_partial, m_partial, l_partial, _, _ = run_warpdrive_mxfp8_decode(
            q_in_g,
            kv_cache.k_data,
            kv_cache.v_data,
            kv_cache.k_scale,
            kv_cache.v_scale,
            seqlens,
            softmax_scale=scale,
            num_splits=num_splits,
            scale_rule=scale_rule,
            checked=True,
        )
    else:
        resolved_splits = _pick_decode_splits(b, h_kv, kv_cache.max_seqlen, d, q.device, num_splits)
        o_partial, m_partial, l_partial = _warpdrive_mxfp8_decode_op(
            q_in_g,
            kv_cache.k_data,
            kv_cache.v_data,
            kv_cache.k_scale,
            kv_cache.v_scale,
            seqlens,
            float(scale),
            int(resolved_splits),
            scale_rule,
        )
    out, lse = _combine_splits_op(o_partial, m_partial, l_partial, q.dtype, float(scale))
    if rot.rotates_v:
        out = hadamard_transform(out, block_size=rot.resolve_block_size(d), kind=rot.kind, seed=rot.seed, inverse=True)
    return out, lse


def mxfp8_decode(
    q: Tensor,
    kv_cache: LowPrecisionKVCache,
    *,
    seqused_k: Tensor | None = None,
    softmax_scale: float | None = None,
    scale_rule: ScaleRule = "ceil",
    return_lse: bool = False,
    impl: Impl | str = Impl.FUSED,
    kernel_options: LowPDecodeKernelOptions | None = None,
) -> Tensor | tuple[Tensor, Tensor]:
    """Decode attention over a LowPrecisionKVCache (q shape (B, 1, H_q, D)).

    ``impl='fused'`` runs the native SM100-family (SM100/SM103/SM107) warpdrive SwapAB MXFP8
    kernel (``tcgen05.MmaMXF8F6F4Op`` QK + ``tcgen05.MmaF8F6F4Op`` PV) on contiguous
    ``per_token`` caches; ``impl='reference'`` provides the exact FP64/FP32 oracle for
    paged, ``head_dim``, ``key_block``, and CPU caches.
    """
    resolved_impl = resolve_impl(impl)
    opts = validate_kernel_options(kernel_options, LOWP_DECODE_KERNEL_OPTION_SPEC, op_name="mxfp8_decode")
    if scale_rule not in ("ceil", "floor"):
        raise ValueError(f"scale_rule must be 'ceil' or 'floor', got {scale_rule!r}")
    num_splits = opts["num_splits"]
    if type(num_splits) is bool:
        raise TypeError("kernel_options['num_splits'] must be an int, not bool")
    if num_splits < 0:
        raise ValueError(f"kernel_options['num_splits'] must be >= 0, got {num_splits}")
    if softmax_scale is not None:
        _validate_softmax_scale(float(softmax_scale))
    b, h_q, _h_kv, d, seqlens = _validate_decode_public_inputs(q, kv_cache, seqused_k)
    if resolved_impl is Impl.REFERENCE:
        if b == 0 or h_q == 0:
            out_e = torch.empty((b, 1, h_q, d), dtype=q.dtype, device=q.device)
            lse_e = torch.empty((b, h_q, 1), dtype=torch.float32, device=q.device)
            return (out_e, lse_e) if return_lse else out_e
        k_hat, v_hat = kv_cache.dequantize(seqlens=seqlens, dtype=torch.float32, unrotate=False)
        valid_mask = kv_cache.valid_key_mask(seqlens=seqlens)
        out, lse = ref_mxfp8_decode(
            q,
            k_hat,
            v_hat,
            seqused_k=seqlens,
            softmax_scale=softmax_scale,
            rotation=kv_cache.rotation,
            scale_rule=scale_rule,
            valid_mask=valid_mask,
        )
        return (out, lse) if return_lse else out
    out, lse = _decode_fused(
        q,
        kv_cache,
        seqused_k=seqlens,
        softmax_scale=softmax_scale,
        scale_rule=scale_rule,
        num_splits=num_splits,
        backend=opts["backend"],
    )
    return (out, lse) if return_lse else out
