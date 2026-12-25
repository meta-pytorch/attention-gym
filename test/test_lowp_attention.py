# Copyright (c) 2025-2026 Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for attn_gym.lowp FP8/MXFP8 attention APIs and FlashAttention CuTe glue."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import NamedTuple
from unittest import mock

import pytest
import torch
import torch.nn.functional as F

from attn_gym._backends.arch import cuda_runs_sm100_kernels
from attn_gym.lowp import (
    FP8Tensor,
    MXFP8Tensor,
    RotationSpec,
    detect_flash_attn_fp8_caps,
    fp8_attention,
    mxfp8_attention,
    quantize_fp8,
    quantize_mxfp8,
    sdpa_mxfp8,
)
from attn_gym.lowp.impl.flash_attn_glue import (
    _fa4_fp8_fwd_op,
    _fa4_mxfp8_bwd_op,
    _fa4_mxfp8_fwd_op,
    flash_attn_supports_mxfp8_fwd,
)

CUDA_AVAILABLE = torch.cuda.is_available()
SM100_AVAILABLE = CUDA_AVAILABLE and cuda_runs_sm100_kernels()
FA4_CAPS = detect_flash_attn_fp8_caps()
requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="requires CUDA")
requires_sm100 = pytest.mark.skipif(not SM100_AVAILABLE, reason="requires SM100/SM103 GPU")
requires_live_fa4_fp8 = pytest.mark.skipif(
    not (SM100_AVAILABLE and FA4_CAPS.available and FA4_CAPS.has_tensorwise_scales),
    reason="requires SM100-family CUDA + live flash_attn.cute with TensorwiseScales",
)
requires_live_fa4_mxfp8 = pytest.mark.skipif(
    not (SM100_AVAILABLE and FA4_CAPS.available and FA4_CAPS.has_block_scales),
    reason="requires SM100 + live flash_attn.cute with BlockScales",
)


def _assert_close(
    actual: torch.Tensor,
    expected: torch.Tensor,
    label: str,
    *,
    rel_l2: float,
    max_abs: float,
    cosine: float = 0.99,
    p99: float | None = None,
) -> None:
    a = actual.float()
    e = expected.float()
    assert torch.isfinite(a).all(), f"{label}: non-finite actual"
    assert torch.isfinite(e).all(), f"{label}: non-finite expected"
    diff = (a - e).abs()
    got_max = float(diff.max().item())
    got_rel = float((diff.norm() / e.norm().clamp(min=1e-12)).item())
    got_cos = float(F.cosine_similarity(a.reshape(-1), e.reshape(-1), dim=0).item())
    assert got_rel <= rel_l2, f"{label}: rel_l2={got_rel:.5f} > {rel_l2}"
    assert got_max <= max_abs, f"{label}: max_abs={got_max:.5f} > {max_abs}"
    assert got_cos >= cosine, f"{label}: cosine={got_cos:.5f} < {cosine}"
    if p99 is not None:
        got_p99 = float(torch.quantile(diff.reshape(-1), 0.99).item())
        assert got_p99 <= p99, f"{label}: p99={got_p99:.5f} > {p99}"


def _make_fake_fa4_module(*, with_bwd: bool = False):
    """Construct a minimal fake ``flash_attn.cute.interface`` module for contract tests."""
    calls: dict[str, object] = {}

    class TensorwiseScales(NamedTuple):
        q: torch.Tensor | None = None
        k: torch.Tensor | None = None
        v: torch.Tensor | None = None

    if with_bwd:

        class BlockScales(NamedTuple):
            q: torch.Tensor
            k: torch.Tensor
            v: torch.Tensor | None = None
            v_bf16: torch.Tensor | None = None
            pv_normalizer: str = "rounded_p"
            stats_out: torch.Tensor | None = None
    else:

        class BlockScales(NamedTuple):
            q: torch.Tensor
            k: torch.Tensor
            v: torch.Tensor | None = None
            v_bf16: torch.Tensor | None = None
            pv_normalizer: str = "rounded_p"

    class MxMirrorBwd(NamedTuple):
        stats: torch.Tensor
        mode: str
        v_bf16: torch.Tensor | None = None

    def _flash_attn_fwd(q, k, v, **kwargs):
        calls["fwd_q_dtype"] = q.dtype
        calls["fwd_k_dtype"] = k.dtype
        calls["fwd_v_dtype"] = v.dtype
        calls["fwd_kwargs"] = kwargs
        scales = kwargs.get("scales")
        if getattr(scales, "stats_out", None) is not None:
            scales.stats_out.zero_()
            scales.stats_out[..., 1] = 1.0
        dv = v.shape[-1]
        if kwargs.get("cu_seqlens_q") is not None:
            t_q, h_q, _ = q.shape
            out = torch.ones((t_q, h_q, dv), dtype=torch.bfloat16, device=q.device)
            lse = torch.zeros((h_q, t_q), dtype=torch.float32, device=q.device)
        else:
            b, s_q, h_q, _ = q.shape
            out = torch.ones((b, s_q, h_q, dv), dtype=torch.bfloat16, device=q.device)
            lse = torch.zeros((b, h_q, s_q), dtype=torch.float32, device=q.device)
        return out, lse

    def _flash_attn_bwd(q, k, v, out, dout, lse, **kwargs):
        calls["bwd_kwargs"] = kwargs
        calls["bwd_shapes"] = (q.shape, k.shape, v.shape, out.shape, dout.shape)
        return (
            torch.ones_like(q) * 0.25,
            torch.ones_like(k) * 0.5,
            torch.ones_like(v) * 0.75,
        )

    ns_kwargs: dict[str, object] = {
        "TensorwiseScales": TensorwiseScales,
        "BlockScales": BlockScales,
        "_flash_attn_fwd": _flash_attn_fwd,
    }
    if with_bwd:
        ns_kwargs["MxMirrorBwd"] = MxMirrorBwd
        ns_kwargs["_flash_attn_bwd"] = _flash_attn_bwd
    fake_iface = SimpleNamespace(**ns_kwargs)
    fake_cfg = SimpleNamespace(Mxfp8Mirror=SimpleNamespace(PV="pv", QK="qk"))
    return calls, fake_iface, fake_cfg


# ------------------------------------------------------------------ Option & contract validation


@pytest.mark.parametrize("impl", ["fused", "reference"])
def test_attention_rejects_bad_kernel_options_and_math_args(impl: str) -> None:
    q = torch.randn(1, 8, 2, 64, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="unsupported"):
        mxfp8_attention(q, q, q, impl=impl, kernel_options={"unknown": True})  # type: ignore[typeddict-unknown-key]
    with pytest.raises(ValueError, match="backend"):
        mxfp8_attention(q, q, q, impl=impl, kernel_options={"backend": "triton"})  # type: ignore[typeddict-item]
    with pytest.raises(ValueError, match="unsupported"):
        fp8_attention(q, q, q, impl=impl, kernel_options={"bad": 1})  # type: ignore[typeddict-unknown-key]
    with pytest.raises(ValueError, match="softmax_scale"):
        mxfp8_attention(q, q, q, impl=impl, softmax_scale=-1.0)
    with pytest.raises(ValueError, match="softcap"):
        fp8_attention(q, q, q, impl=impl, softcap=-0.5)


def test_sdpa_mxfp8_and_contract_guards() -> None:
    torch.manual_seed(7)
    q = torch.randn(1, 4, 16, 64, dtype=torch.bfloat16)
    k = torch.randn(1, 2, 16, 64, dtype=torch.bfloat16)
    v = torch.randn(1, 2, 16, 64, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="enable_gqa=True"):
        sdpa_mxfp8(q, k, v, impl="reference")
    out_sdpa = sdpa_mxfp8(q, k, v, is_causal=True, enable_gqa=True, impl="reference")
    out_direct = mxfp8_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), causal=True, impl="reference"
    ).transpose(1, 2)
    assert torch.equal(out_sdpa, out_direct)

    # Empty sequence handling
    q0 = torch.randn(1, 0, 2, 64, dtype=torch.float16)
    k1 = torch.randn(1, 16, 2, 64, dtype=torch.float16)
    o0, l0 = mxfp8_attention(q0, k1, k1, return_lse=True, impl="reference")
    assert o0.shape == (1, 0, 2, 64) and o0.dtype == torch.float16 and l0.shape == (1, 2, 0)
    of0, lf0 = fp8_attention(q0, k1, k1, return_lse=True, impl="reference")
    assert of0.shape == (1, 0, 2, 64) and of0.dtype == torch.float16 and lf0.shape == (1, 2, 0)

    # Pre-quantized MXFP8Tensor rotation basis and requires_grad guards
    q_b = torch.randn(1, 16, 2, 64, dtype=torch.bfloat16)
    q_mx = quantize_mxfp8(q_b, axis=-1, layout="raw", rotation=RotationSpec("qk", seed=1), impl="reference")
    k_mx = quantize_mxfp8(q_b, axis=-1, layout="raw", rotation=RotationSpec("qk", seed=2), impl="reference")
    with pytest.raises(ValueError, match="same rotation basis"):
        mxfp8_attention(q_mx, k_mx, q_b, impl="reference")
    q_mx_grad = MXFP8Tensor(q_mx.data.detach().requires_grad_(True), q_mx.scale, axis=3, rotation=q_mx.rotation)
    with pytest.raises(NotImplementedError, match="pre-quantized MXFP8Tensor"):
        mxfp8_attention(q_mx_grad, q_mx, q_b, impl="reference")


# ------------------------------------------------------------------ Reference oracles (CPU/CUDA)


def test_reference_mxfp8_fwd_bwd_rotations_sr_and_modifiers() -> None:
    torch.manual_seed(13)
    q = torch.randn(1, 32, 4, 64, dtype=torch.float32, requires_grad=True)
    k = torch.randn(1, 32, 2, 64, dtype=torch.float32, requires_grad=True)
    v = torch.randn(1, 32, 2, 64, dtype=torch.float32, requires_grad=True)
    out = mxfp8_attention(
        q,
        k,
        v,
        causal=True,
        pv_precision="mxfp8",
        rotation=RotationSpec("qkv", kind="rht", seed=3),
        bwd_mode="mxfp8",
        rounding="sr",
        sr_seed=11,
        impl="reference",
    )
    out.sum().backward()
    assert q.grad is not None and k.grad is not None and v.grad is not None
    assert torch.isfinite(q.grad).all() and torch.isfinite(k.grad).all() and torch.isfinite(v.grad).all()

    # QK-only MXFP8 with window_size, softcap, and learnable_sink
    sink = torch.linspace(-0.5, 0.5, 4)
    o_mod, lse_mod = mxfp8_attention(
        q.detach(),
        k.detach(),
        v.detach(),
        causal=True,
        pv_precision="bf16",
        window_size=(8, 0),
        softcap=30.0,
        learnable_sink=sink,
        return_lse=True,
        impl="reference",
    )
    assert torch.isfinite(o_mod).all() and torch.isfinite(lse_mod).all()


def test_reference_fp8_attention_dense_varlen_and_paged() -> None:
    torch.manual_seed(21)
    q = torch.randn(2, 16, 4, 64, dtype=torch.bfloat16)
    k = torch.randn(2, 20, 2, 64, dtype=torch.bfloat16)
    v = torch.randn(2, 20, 2, 64, dtype=torch.bfloat16)
    sink = torch.zeros(4, dtype=torch.float32)
    out_dense, lse_dense = fp8_attention(
        q,
        k,
        v,
        causal=True,
        window_size=(8, 0),
        softcap=25.0,
        learnable_sink=sink,
        return_lse=True,
        impl="reference",
    )
    # Pre-quantized FP8Tensor matches dense path bit-for-bit.
    q_fp8 = quantize_fp8(q, num_kv_heads=2)
    k_fp8 = quantize_fp8(k, num_kv_heads=2)
    v_fp8 = quantize_fp8(v, num_kv_heads=2)
    out_pre, lse_pre = fp8_attention(
        q_fp8,
        k_fp8,
        v_fp8,
        causal=True,
        window_size=(8, 0),
        softcap=25.0,
        learnable_sink=sink,
        return_lse=True,
        impl="reference",
    )
    assert torch.equal(out_dense, out_pre) and torch.equal(lse_dense, lse_pre)

    # Varlen reference matches concatenated dense slices.
    cu_q = torch.tensor([0, 7, 16], dtype=torch.int32)
    cu_k = torch.tensor([0, 9, 20], dtype=torch.int32)
    qv = torch.randn(16, 4, 64, dtype=torch.bfloat16)
    kv = torch.randn(20, 2, 64, dtype=torch.bfloat16)
    vv = torch.randn(20, 2, 64, dtype=torch.bfloat16)
    out_v, lse_v = fp8_attention(
        qv,
        kv,
        vv,
        causal=True,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_k,
        return_lse=True,
        impl="reference",
    )
    assert out_v.shape == (16, 4, 64) and lse_v.shape == (4, 16)
    assert torch.isfinite(out_v).all() and torch.isfinite(lse_v).all()

    # Real paged FP8 test: num_pages > B, permuted page_table, distinct logical descales
    b_p, num_pages, page_size, h_q, h_kv, d = 2, 5, 8, 4, 2, 64
    q_p = torch.randn(b_p, 6, h_q, d, dtype=torch.bfloat16)
    k_pool = torch.randn(num_pages, page_size, h_kv, d, dtype=torch.bfloat16)
    v_pool = torch.randn(num_pages, page_size, h_kv, d, dtype=torch.bfloat16)
    page_table = torch.tensor([[3, 1], [4, 0]], dtype=torch.int32)
    seqused_k = torch.tensor([13, 11], dtype=torch.int32)
    out_p, lse_p = fp8_attention(
        q_p,
        k_pool,
        v_pool,
        page_table=page_table,
        seqused_k=seqused_k,
        return_lse=True,
        impl="reference",
    )
    assert out_p.shape == q_p.shape and torch.isfinite(out_p).all() and torch.isfinite(lse_p).all()
    # Pre-quantized paged pool with logical (B, H_kv) descales applies descale[b] AFTER gather
    k_raw = k_pool.to(torch.float8_e4m3fn)
    v_raw = v_pool.to(torch.float8_e4m3fn)
    k_sc = torch.tensor([[1.0, 2.0], [3.0, 0.5]], dtype=torch.float32)
    v_sc = torch.tensor([[2.0, 0.5], [0.25, 4.0]], dtype=torch.float32)
    out_pp, lse_pp = fp8_attention(
        q_p,
        FP8Tensor(k_raw, k_sc),
        FP8Tensor(v_raw, v_sc),
        page_table=page_table,
        seqused_k=seqused_k,
        return_lse=True,
        impl="reference",
    )
    # Match against explicitly gathered dense KV with the same logical scales
    for bi in range(b_p):
        lk = int(seqused_k[bi].item())
        pids = page_table[bi].to(torch.int64)
        k_g = k_raw[pids].reshape(-1, h_kv, d)[:lk].unsqueeze(0)
        v_g = v_raw[pids].reshape(-1, h_kv, d)[:lk].unsqueeze(0)
        o_d, l_d = fp8_attention(
            q_p[bi : bi + 1],
            FP8Tensor(k_g, k_sc[bi : bi + 1]),
            FP8Tensor(v_g, v_sc[bi : bi + 1]),
            return_lse=True,
            impl="reference",
        )
        torch.testing.assert_close(out_pp[bi : bi + 1], o_d, atol=0.0, rtol=0.0)
        torch.testing.assert_close(lse_pp[bi : bi + 1], l_d, atol=0.0, rtol=0.0)
    # Reject cu_seqlens_k with page_table (matching FA4 contract)
    with pytest.raises(ValueError, match="cu_seqlens_k"):
        fp8_attention(
            qv,
            k_pool,
            v_pool,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            page_table=page_table,
            impl="reference",
        )


def test_causal_windows_online_native_pv_sink_and_autograd_contracts() -> None:
    # 1. Window canonicalization: causal=True forces wr=0 even with (None, 1); (-1, -1) = unbounded
    q0 = torch.zeros(1, 3, 1, 64, dtype=torch.float32)
    k0 = torch.zeros(1, 3, 1, 64, dtype=torch.float32)
    v0 = torch.tensor([[[[1.0] * 64], [[4.0] * 64], [[16.0] * 64]]], dtype=torch.float32)
    o_c = mxfp8_attention(q0, k0, v0, causal=True, window_size=(None, 1), impl="reference")
    torch.testing.assert_close(o_c[0, 0, 0, 0], torch.tensor(1.0), atol=1e-2, rtol=1e-2)
    o_u = mxfp8_attention(q0, k0, v0, causal=False, window_size=(-1, -1), impl="reference")
    torch.testing.assert_close(o_u[0, 0, 0, 0], torch.tensor(7.0), atol=1e-2, rtol=1e-2)

    # 2. sdpa_mxfp8 rejects unequal Sq != Sk when is_causal=True (upper-left vs bottom-right)
    with pytest.raises(ValueError, match="Sq == Sk"):
        sdpa_mxfp8(
            torch.zeros(1, 1, 1, 64),
            torch.zeros(1, 1, 3, 64),
            torch.zeros(1, 1, 3, 64),
            is_causal=True,
            impl="reference",
        )
    # Equal-length causal sdpa_mxfp8 agrees with PyTorch SDPA
    torch.manual_seed(7)
    qs = torch.randn(1, 2, 16, 64, dtype=torch.bfloat16)
    ks = torch.randn(1, 2, 16, 64, dtype=torch.bfloat16)
    vs = torch.randn(1, 2, 16, 64, dtype=torch.bfloat16)
    o_sdpa = sdpa_mxfp8(qs, ks, vs, is_causal=True, pv_precision="bf16", impl="reference")
    o_pt = torch.nn.functional.scaled_dot_product_attention(qs, ks, vs, is_causal=True)
    _assert_close(o_sdpa, o_pt, "sdpa_mxfp8 vs torch SDPA", rel_l2=0.05, max_abs=0.15, cosine=0.998)

    # 3. Online reverse-128-tile native-PV recurrence preserves early-tile value when later tile has smaller max
    q_t = torch.zeros(1, 1, 1, 64, dtype=torch.bfloat16)
    q_t[0, 0, 0, 0] = 8.0
    k_t = torch.zeros(1, 256, 1, 64, dtype=torch.bfloat16)
    k_t[0, 0, 0, 0] = 16.0  # logit = 8*16 / sqrt(64) = 16.0 in tile 0
    v_t = torch.zeros(1, 256, 1, 64, dtype=torch.bfloat16)
    v_t[0, 128, 0, :] = float(2**20)  # tile 1 (processed first in reverse order)
    o_on = mxfp8_attention(q_t, k_t, v_t, causal=False, pv_precision="mxfp8", pv_normalizer="fp32", impl="reference")
    assert o_on[0, 0, 0, 0].item() > 0.05, f"expected online recurrence to preserve mass, got {o_on[0, 0, 0, 0]}"

    # 4. Sink normalization in native-PV AND empty-K LSE = learnable_sink
    q_s = torch.zeros(1, 1, 1, 64, dtype=torch.float32)
    k_s = torch.zeros(1, 3, 1, 64, dtype=torch.float32)
    v_s = torch.ones(1, 3, 1, 64, dtype=torch.float32)
    sink = torch.tensor([2.0], dtype=torch.float32)
    o_sk, lse_sk = mxfp8_attention(
        q_s, k_s, v_s, pv_precision="mxfp8", learnable_sink=sink, return_lse=True, impl="reference"
    )
    exp_o = 3.0 / (3.0 + math.exp(2.0))
    exp_lse = math.log(3.0 + math.exp(2.0))
    torch.testing.assert_close(o_sk[0, 0, 0, 0], torch.tensor(exp_o), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(lse_sk[0, 0, 0], torch.tensor(exp_lse), atol=1e-3, rtol=1e-3)
    _, lse_empty = mxfp8_attention(
        q_s,
        torch.empty(1, 0, 1, 64, dtype=torch.float32),
        torch.empty(1, 0, 1, 64, dtype=torch.float32),
        learnable_sink=sink,
        return_lse=True,
        impl="reference",
    )
    torch.testing.assert_close(lse_empty[0, 0, 0], torch.tensor(2.0), atol=0.0, rtol=0.0)

    # 5. Autograd eligibility: no_grad allows prequantized; mixed MX+grad & sink grad reject; non-float rejects
    k_mx = quantize_mxfp8(k_s, axis=-1, impl="reference")
    q_rg = q_s.clone().requires_grad_(True)
    with pytest.raises(NotImplementedError, match="pre-quantized MXFP8Tensor"):
        mxfp8_attention(q_rg, k_mx, v_s, impl="reference")
    with torch.no_grad():
        o_ng = mxfp8_attention(q_rg, k_mx, v_s, impl="reference")
        assert o_ng.shape == q_s.shape
    sink_rg = sink.clone().requires_grad_(True)
    with pytest.raises(NotImplementedError, match="learnable_sink"):
        mxfp8_attention(q_s, k_s, v_s, learnable_sink=sink_rg, impl="reference")
    with pytest.raises(TypeError, match="floating-point"):
        mxfp8_attention(
            torch.ones(1, 4, 1, 64, dtype=torch.int32),
            torch.ones(1, 4, 1, 64, dtype=torch.int32),
            torch.ones(1, 4, 1, 64, dtype=torch.int32),
            impl="reference",
        )


# ------------------------------------------------------------------ Layer-2 FA4 glue contract, opcheck & compile


def test_flash_attn_caps_probe_handles_versions() -> None:
    detect_flash_attn_fp8_caps.cache_clear()
    with mock.patch("importlib.import_module", side_effect=ImportError("no fa4")):
        caps = detect_flash_attn_fp8_caps()
        assert not caps.available and not caps.has_tensorwise_scales and not caps.has_block_scales
        assert not flash_attn_supports_mxfp8_fwd(128)

    _, main_iface, _ = _make_fake_fa4_module(with_bwd=False)
    detect_flash_attn_fp8_caps.cache_clear()
    with mock.patch("importlib.import_module", return_value=main_iface):
        caps_m = detect_flash_attn_fp8_caps()
        assert caps_m.available and caps_m.has_tensorwise_scales and caps_m.has_block_scales
        assert not caps_m.has_stats_out and not caps_m.has_mirror_bwd
        assert flash_attn_supports_mxfp8_fwd(128)
        assert not flash_attn_supports_mxfp8_fwd(256)
        assert not flash_attn_supports_mxfp8_fwd(128, need_stats=True)

    _, stack_iface, _ = _make_fake_fa4_module(with_bwd=True)
    detect_flash_attn_fp8_caps.cache_clear()
    with mock.patch("importlib.import_module", return_value=stack_iface):
        caps_s = detect_flash_attn_fp8_caps()
        assert caps_s.has_stats_out and caps_s.has_mirror_bwd
        assert flash_attn_supports_mxfp8_fwd(256, need_stats=True)
    detect_flash_attn_fp8_caps.cache_clear()


@requires_sm100
def test_layer2_fa4_glue_opcheck_mocked_routing_and_fullgraph_compile() -> None:
    calls, fake_iface, fake_cfg = _make_fake_fa4_module(with_bwd=True)

    import importlib as _importlib

    real_import = _importlib.import_module

    def _fake_import(name: str, package=None):
        if name == "flash_attn.cute.interface":
            return fake_iface
        if name == "flash_attn.cute.config":
            return fake_cfg
        return real_import(name, package)

    detect_flash_attn_fp8_caps.cache_clear()
    with mock.patch("attn_gym.lowp.impl.flash_attn_glue.importlib.import_module", side_effect=_fake_import):
        # 1. opcheck on Layer-2 custom ops (fa4_fp8_fwd, fa4_mxfp8_fwd, fa4_mxfp8_bwd)
        qf = torch.randn(2, 64, 4, 128, device="cuda", dtype=torch.bfloat16)
        kf = torch.randn(2, 64, 2, 128, device="cuda", dtype=torch.bfloat16)
        vf = torch.randn(2, 64, 2, 128, device="cuda", dtype=torch.bfloat16)
        q_fp8 = quantize_fp8(qf, num_kv_heads=2)
        k_fp8 = quantize_fp8(kf, num_kv_heads=2)
        v_fp8 = quantize_fp8(vf, num_kv_heads=2)
        torch.library.opcheck(
            _fa4_fp8_fwd_op,
            (
                q_fp8.data,
                k_fp8.data,
                v_fp8.data,
                q_fp8.descale,
                k_fp8.descale,
                v_fp8.descale,
                True,
                128**-0.5,
                -1,
                -1,
                0.0,
                None,
                None,
                None,
                0,
                0,
                None,
                None,
                None,
                1,
            ),
            test_utils=("test_faketensor", "test_aot_dispatch_dynamic"),
        )
        q_mx = quantize_mxfp8(qf, axis=-1, layout="interleaved_sf")
        k_mx = quantize_mxfp8(kf, axis=-1, layout="interleaved_sf")
        v_mx = quantize_mxfp8(vf, axis=1, layout="interleaved_sf")
        torch.library.opcheck(
            _fa4_mxfp8_fwd_op,
            (
                q_mx.data,
                k_mx.data,
                v_mx.data,
                q_mx.scale,
                k_mx.scale,
                v_mx.scale,
                vf,
                True,
                128**-0.5,
                "rounded_p",
                -1,
                -1,
                0.0,
                None,
                True,
            ),
            test_utils=("test_faketensor", "test_aot_dispatch_dynamic"),
        )
        stats = torch.ones((2, 4, 64, 2), device="cuda", dtype=torch.float32)
        qf_nc = qf.transpose(1, 2).contiguous().transpose(1, 2)
        torch.library.opcheck(
            _fa4_mxfp8_bwd_op,
            (qf_nc, qf_nc, kf, vf, qf_nc, stats, vf, True, 128**-0.5, True, False),
            test_utils=("test_schema", "test_faketensor", "test_aot_dispatch_dynamic"),
        )
        # Layer-2 op directly rejects unsupported modifiers rather than silently dropping them
        with pytest.raises(ValueError, match="native_pv"):
            _fa4_mxfp8_fwd_op(
                q_mx.data,
                k_mx.data,
                v_mx.data,
                q_mx.scale,
                k_mx.scale,
                v_mx.scale,
                vf,
                False,
                128**-0.5,
                "rounded_p",
                16,
                -1,
                0.0,
                None,
                False,
            )
        with pytest.raises(ValueError, match="pv_normalizer"):
            _fa4_mxfp8_fwd_op(
                q_mx.data,
                k_mx.data,
                vf,
                q_mx.scale,
                k_mx.scale,
                None,
                None,
                False,
                128**-0.5,
                "fp32",
                -1,
                -1,
                0.0,
                None,
                False,
            )

        # 2. Fullgraph torch.compile for BOTH dense AND pre-quantized FP8Tensor / MXFP8Tensor!
        def fn_fp8_pre(qd, qsc, kd, ksc, vd, vsc):
            return fp8_attention(FP8Tensor(qd, qsc), FP8Tensor(kd, ksc), FP8Tensor(vd, vsc), causal=True)

        out_fp8_c = torch.compile(fn_fp8_pre, fullgraph=True)(
            q_fp8.data, q_fp8.descale, k_fp8.data, k_fp8.descale, v_fp8.data, v_fp8.descale
        )
        assert out_fp8_c.shape == (2, 64, 4, 128) and out_fp8_c.dtype == torch.bfloat16

        def fn_mx_pre(qd, qs, kd, ks, vd, vs):
            return mxfp8_attention(
                MXFP8Tensor(qd, qs, axis=3, layout="interleaved_sf"),
                MXFP8Tensor(kd, ks, axis=3, layout="interleaved_sf"),
                MXFP8Tensor(vd, vs, axis=1, layout="interleaved_sf"),
                causal=False,
            )

        out_mx_c = torch.compile(fn_mx_pre, fullgraph=True)(
            q_mx.data, q_mx.scale, k_mx.data, k_mx.scale, v_mx.data, v_mx.scale
        )
        assert out_mx_c.shape == (2, 64, 4, 128) and out_mx_c.dtype == torch.bfloat16

        # 3. Mirrored BF16 backward routing with RHT adjoints & SR dO
        qg = qf.clone().requires_grad_(True)
        kg = kf.clone().requires_grad_(True)
        vg = vf.clone().requires_grad_(True)
        out_g = mxfp8_attention(
            qg,
            kg,
            vg,
            causal=True,
            pv_precision="mxfp8",
            rotation=RotationSpec("qkv", seed=3),
            rounding="sr",
            sr_seed=5,
        )
        out_g.sum().backward()
        assert qg.grad is not None and kg.grad is not None and vg.grad is not None
        assert calls["fwd_q_dtype"] == torch.float8_e4m3fn
        assert "mx_mirror" in calls["bwd_kwargs"]

        # 4. Native PV rejects window_size / softcap / learnable_sink cleanly
        with pytest.raises(NotImplementedError, match="Native MXFP8 PV"):
            mxfp8_attention(qf, kf, vf, pv_precision="mxfp8", softcap=20.0)
    detect_flash_attn_fp8_caps.cache_clear()


# ------------------------------------------------------------------ Live flash_attn.cute integration


@requires_live_fa4_fp8
@pytest.mark.parametrize("fp8_dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
def test_live_fa4_fp8_attention_dense_modifiers_varlen_and_compile(fp8_dtype: torch.dtype) -> None:
    torch.manual_seed(31)
    q = torch.randn(2, 137, 4, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(2, 193, 2, 128, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(2, 193, 2, 128, device="cuda", dtype=torch.bfloat16)
    sink = torch.linspace(-0.2, 0.2, 4, device="cuda", dtype=torch.float32)
    out, lse = fp8_attention(
        q,
        k,
        v,
        fp8_dtype=fp8_dtype,
        causal=True,
        window_size=(64, 0),
        softcap=30.0,
        learnable_sink=sink,
        return_lse=True,
    )
    ref, lse_ref = fp8_attention(
        q,
        k,
        v,
        fp8_dtype=fp8_dtype,
        causal=True,
        window_size=(64, 0),
        softcap=30.0,
        learnable_sink=sink,
        return_lse=True,
        impl="reference",
    )
    rel_tol = 0.03 if fp8_dtype == torch.float8_e4m3fn else 0.06
    max_tol = 0.08 if fp8_dtype == torch.float8_e4m3fn else 0.15
    _assert_close(out, ref, f"live fa4 fp8 {fp8_dtype}", rel_l2=rel_tol, max_abs=max_tol, cosine=0.998)
    _assert_close(lse, lse_ref, f"live fa4 fp8 lse {fp8_dtype}", rel_l2=0.01, max_abs=0.05, cosine=0.999)

    # Pre-quantized FP8Tensor under torch.compile(fullgraph=True)
    q_fp8 = quantize_fp8(q, dtype=fp8_dtype, num_kv_heads=2)
    k_fp8 = quantize_fp8(k, dtype=fp8_dtype, num_kv_heads=2)
    v_fp8 = quantize_fp8(v, dtype=fp8_dtype, num_kv_heads=2)
    fn_pre = torch.compile(
        lambda qd, qs, kd, ks, vd, vs: fp8_attention(
            FP8Tensor(qd, qs), FP8Tensor(kd, ks), FP8Tensor(vd, vs), causal=True
        ),
        fullgraph=True,
    )
    out_pre_c = fn_pre(q_fp8.data, q_fp8.descale, k_fp8.data, k_fp8.descale, v_fp8.data, v_fp8.descale)
    out_pre_e = fp8_attention(q_fp8, k_fp8, v_fp8, causal=True)
    assert torch.equal(out_pre_c, out_pre_e)

    # Varlen FP8 attention
    cu_q = torch.tensor([0, 45, 137], device="cuda", dtype=torch.int32)
    cu_k = torch.tensor([0, 61, 193], device="cuda", dtype=torch.int32)
    qv = torch.randn(137, 4, 128, device="cuda", dtype=torch.bfloat16)
    kv = torch.randn(193, 2, 128, device="cuda", dtype=torch.bfloat16)
    vv = torch.randn(193, 2, 128, device="cuda", dtype=torch.bfloat16)
    out_v = fp8_attention(
        qv,
        kv,
        vv,
        fp8_dtype=fp8_dtype,
        causal=True,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_k,
        max_seqlen_q=92,
        max_seqlen_k=132,
    )
    ref_v = fp8_attention(
        qv,
        kv,
        vv,
        fp8_dtype=fp8_dtype,
        causal=True,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_k,
        impl="reference",
    )
    _assert_close(
        out_v,
        ref_v,
        f"live fa4 fp8 varlen {fp8_dtype}",
        rel_l2=rel_tol,
        max_abs=max_tol,
        cosine=0.998,
    )

    # Paged FP8 attention (num_pages > B, permuted page_table)
    k_pool = torch.randn(6, 128, 2, 128, device="cuda", dtype=torch.bfloat16)
    v_pool = torch.randn(6, 128, 2, 128, device="cuda", dtype=torch.bfloat16)
    pt = torch.tensor([[4, 1], [5, 2]], device="cuda", dtype=torch.int32)
    sk_u = torch.tensor([190, 150], device="cuda", dtype=torch.int32)
    out_pg = fp8_attention(q, k_pool, v_pool, fp8_dtype=fp8_dtype, page_table=pt, seqused_k=sk_u)
    ref_pg = fp8_attention(q, k_pool, v_pool, fp8_dtype=fp8_dtype, page_table=pt, seqused_k=sk_u, impl="reference")
    _assert_close(
        out_pg,
        ref_pg,
        f"live fa4 fp8 paged {fp8_dtype}",
        rel_l2=rel_tol,
        max_abs=max_tol,
        cosine=0.998,
    )


@requires_live_fa4_mxfp8
def test_live_fa4_mxfp8_attention_qk_pv_dtypes_rotations_and_compile() -> None:
    torch.manual_seed(41)
    # 1. QK-only MXFP8 with window_size, softcap, learnable_sink, and FP16/FP32 inputs
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        q = torch.randn(2, 137, 4, 128, device="cuda", dtype=dtype)
        k = torch.randn(2, 193, 2, 128, device="cuda", dtype=dtype)
        v = torch.randn(2, 193, 2, 128, device="cuda", dtype=dtype)
        sink = torch.linspace(-0.2, 0.2, 4, device="cuda", dtype=torch.float32)
        out = mxfp8_attention(
            q,
            k,
            v,
            causal=True,
            pv_precision="bf16",
            window_size=(64, 0),
            softcap=30.0,
            learnable_sink=sink,
        )
        ref = mxfp8_attention(
            q,
            k,
            v,
            causal=True,
            pv_precision="bf16",
            window_size=(64, 0),
            softcap=30.0,
            learnable_sink=sink,
            impl="reference",
        )
        assert out.dtype == dtype
        _assert_close(out, ref, f"live fa4 qk mxfp8 {dtype}", rel_l2=0.02, max_abs=0.05, cosine=0.999)

    # 2. Native MXFP8 PV with RHT, causal v_bf16, and both normalizers
    q = torch.randn(2, 256, 4, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(2, 256, 2, 128, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(2, 256, 2, 128, device="cuda", dtype=torch.bfloat16)
    for norm in ("rounded_p", "fp32"):
        out = mxfp8_attention(
            q,
            k,
            v,
            causal=True,
            pv_precision="mxfp8",
            pv_normalizer=norm,
            rotation=RotationSpec("qkv", seed=3),
        )
        ref = mxfp8_attention(
            q,
            k,
            v,
            causal=True,
            pv_precision="mxfp8",
            pv_normalizer=norm,
            rotation=RotationSpec("qkv", seed=3),
            impl="reference",
        )
        _assert_close(out, ref, f"live fa4 native pv {norm}", rel_l2=0.02, max_abs=0.06, cosine=0.999)

    # 3. Fullgraph torch.compile on BOTH dense AND pre-quantized MXFP8Tensor!
    fn_dense = torch.compile(
        lambda qi, ki, vi: mxfp8_attention(qi, ki, vi, causal=True, rotation=RotationSpec("qkv", seed=7)),
        fullgraph=True,
    )
    out_dc = fn_dense(q, k, v)
    out_de = mxfp8_attention(q, k, v, causal=True, rotation=RotationSpec("qkv", seed=7))
    assert torch.equal(out_dc, out_de)

    q_mx = quantize_mxfp8(q, axis=-1, layout="interleaved_sf")
    k_mx = quantize_mxfp8(k, axis=-1, layout="interleaved_sf")
    v_mx = quantize_mxfp8(v, axis=1, layout="interleaved_sf")
    fn_pre = torch.compile(
        lambda qd, qs, kd, ks, vd, vs: mxfp8_attention(
            MXFP8Tensor(qd, qs, axis=3, layout="interleaved_sf"),
            MXFP8Tensor(kd, ks, axis=3, layout="interleaved_sf"),
            MXFP8Tensor(vd, vs, axis=1, layout="interleaved_sf"),
            causal=False,
        ),
        fullgraph=True,
    )
    out_pc = fn_pre(q_mx.data, q_mx.scale, k_mx.data, k_mx.scale, v_mx.data, v_mx.scale)
    out_pe = mxfp8_attention(q_mx, k_mx, v_mx, causal=False)
    assert torch.equal(out_pc, out_pe)


def test_paged_active_slot_isolation_window_causal_nan_mask_and_empty_grad():
    """Active-slot paged FP8 isolation, (-1, 0) effective causal band, masked NaN V, empty grad."""
    # 1. Paged FP8 ignores unused trailing slots and unreferenced physical pages
    q = torch.zeros(2, 1, 1, 64, dtype=torch.bfloat16)
    k = torch.zeros(2, 2, 1, 64, dtype=torch.bfloat16)
    v = torch.ones(2, 2, 1, 64, dtype=torch.bfloat16)
    v[0, 1] = 2.0**24  # unused trailing slot in shared page 0
    v[1] = 2.0**24  # unreferenced physical page 1
    pt = torch.tensor([[0], [0]], dtype=torch.int32)
    seq_k = torch.tensor([1, 1], dtype=torch.int32)
    out_p = fp8_attention(q, k, v, page_table=pt, seqused_k=seq_k, impl="reference")
    torch.testing.assert_close(out_p.float(), torch.ones_like(out_p.float()), atol=1e-2, rtol=1e-2)

    # 2. window_size=(-1, 0) canonicalizes to effective causal (enables BF16 diagonal band)
    q0 = torch.zeros(1, 2, 1, 64, dtype=torch.float32)
    k0 = torch.zeros(1, 2, 1, 64, dtype=torch.float32)
    v0 = torch.ones(1, 2, 1, 64, dtype=torch.float32)
    v0[0, 1] = 2.0**24
    o_w = mxfp8_attention(q0, k0, v0, causal=False, window_size=(-1, 0), impl="reference")
    torch.testing.assert_close(o_w[0, 0], torch.ones(1, 64), atol=1e-2, rtol=1e-2)

    # 3. Masked NaN in V never poisons causal output (even for large finite V=1024 in FP8),
    # while a *visible* NaN in V still propagates NaN even when rounded P == 0.
    v_nan = torch.full((1, 2, 1, 64), 1024.0, dtype=torch.float32)
    v_nan[0, 1] = float("nan")
    o_mn = mxfp8_attention(q0, k0, v_nan, causal=True, impl="reference")
    torch.testing.assert_close(o_mn[0, 0], torch.full((1, 64), 1024.0), atol=16.0, rtol=0.05)
    o_fn = fp8_attention(q0, k0, v_nan, causal=True, impl="reference")
    torch.testing.assert_close(o_fn[0, 0], torch.full((1, 64), 1024.0), atol=16.0, rtol=0.05)
    q_vis = torch.ones(1, 1, 1, 64, dtype=torch.float32)
    k_vis = torch.cat([torch.ones(1, 1, 1, 64), -torch.ones(1, 1, 1, 64)], dim=1)
    v_vis = torch.ones(1, 2, 1, 64, dtype=torch.float32)
    v_vis[0, 1] = float("nan")
    o_vis = mxfp8_attention(q_vis, k_vis, v_vis, causal=False, impl="reference")
    assert torch.isnan(o_vis).all()

    # 4. fp8_attention explicitly rejects autograd on both reference and fused paths,
    #    and succeeds cleanly under torch.no_grad() (including empty K and B=0).
    qf = torch.ones(1, 16, 1, 64, dtype=torch.float16, requires_grad=True)
    ke = torch.empty(1, 0, 1, 64, dtype=torch.float16, requires_grad=True)
    ve = torch.empty(1, 0, 1, 64, dtype=torch.float16, requires_grad=True)
    with pytest.raises(NotImplementedError, match="forward-only"):
        fp8_attention(qf, ke, ve, impl="reference")
    with torch.no_grad():
        oe_fp8 = fp8_attention(qf, ke, ve, impl="reference")
        assert torch.isfinite(oe_fp8).all() and (oe_fp8 == 0).all()

    # 5. fp8_attention rejects softmax_scale whose * log2(e) overflows FP32
    with pytest.raises(ValueError, match="softmax_scale"):
        fp8_attention(q0, k0, torch.ones_like(q0), softmax_scale=3e38, impl="reference")


def test_lowp_attention_kernel_options_enforcement():
    """Kernel options take effect or raise naming the option; reference validates then ignores."""
    q = torch.randn(1, 4, 2, 64, dtype=torch.bfloat16)
    k = torch.randn(1, 4, 2, 64, dtype=torch.bfloat16)
    v = torch.randn(1, 4, 2, 64, dtype=torch.bfloat16)

    # num_splits belongs in fp8_attention kernel_options (validated then ignored on reference)
    out = fp8_attention(q, k, v, impl="reference", kernel_options={"num_splits": 2})
    assert out.shape == q.shape
    with pytest.raises(TypeError, match="num_splits"):
        fp8_attention(q, k, v, impl="reference", kernel_options={"num_splits": True})  # type: ignore[typeddict-item]
    with pytest.raises(ValueError, match="num_splits"):
        fp8_attention(q, k, v, impl="reference", kernel_options={"num_splits": -1})

    # mxfp8_attention does not support num_splits -> rejected by validate_kernel_options
    with pytest.raises(ValueError, match="num_splits"):
        mxfp8_attention(q, k, v, impl="reference", kernel_options={"num_splits": 2})  # type: ignore[typeddict-item]


def test_fp8_fused_guards_seqused_mask_fake_validation_ref_compile_and_bwd_oracle(monkeypatch: pytest.MonkeyPatch):
    """Verify #1327 FP8 unequal-dim num_splits guard, scale=0/SM10x guards, seqused_q masking, fake checks, fullgraph ref compile, and QK-only bwd oracle."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    from attn_gym.lowp import api as lowp_api
    from attn_gym.lowp.impl.flash_attn_glue import _mask_seqused_q_outputs

    # 1. seqused_q padding masking zeroes trailing rows and sets lse to -inf (dense & varlen)
    out_d = torch.full((2, 4, 2, 64), 99.0, dtype=torch.bfloat16)
    lse_d = torch.full((2, 2, 4), 7.0, dtype=torch.float32)
    o_m, l_m = _mask_seqused_q_outputs(out_d, lse_d, torch.tensor([0, 2], dtype=torch.int32), None)
    assert (o_m[0] == 0).all() and torch.isneginf(l_m[0]).all()
    assert (o_m[1, :2] == 99.0).all() and (o_m[1, 2:] == 0).all()
    assert (l_m[1, :, :2] == 7.0).all() and torch.isneginf(l_m[1, :, 2:]).all()
    out_v = torch.full((5, 2, 64), 5.0, dtype=torch.bfloat16)
    lse_v = torch.full((2, 5), 3.0, dtype=torch.float32)
    cu_q = torch.tensor([0, 2, 5], dtype=torch.int32)
    ov_m, lv_m = _mask_seqused_q_outputs(out_v, lse_v, torch.tensor([0, 2], dtype=torch.int32), cu_q)
    assert (ov_m[:2] == 0).all() and torch.isneginf(lv_m[:, :2]).all()
    assert (ov_m[2:4] == 5.0).all() and (ov_m[4:] == 0).all()
    assert (lv_m[:, 2:4] == 3.0).all() and torch.isneginf(lv_m[:, 4:]).all()

    # 2. Fake validation matches real op checks (QK-only pv_normalizer='fp32', FP8 unequal-dim num_splits)
    with FakeTensorMode():
        q8 = torch.empty((1, 4, 2, 128), dtype=torch.float8_e4m3fn)
        v8 = torch.empty((1, 4, 2, 64), dtype=torch.float8_e4m3fn)
        sf = torch.empty((1, 2, 1, 1, 32, 4, 4), dtype=torch.float8_e8m0fnu)
        with pytest.raises(ValueError, match="pv_normalizer"):
            _fa4_mxfp8_fwd_op(
                q8, q8, q8.to(torch.bfloat16), sf, sf, None, None, False, 0.125, "fp32", -1, -1, 0.0, None, False
            )
        with pytest.raises(ValueError, match="num_splits"):
            _fa4_fp8_fwd_op(
                q8, q8, v8, None, None, None, False, 0.125, -1, -1, 0.0, None, None, None, 0, 0, None, None, None, 4
            )

    # 3. Fused FP8 guards: SM10x, softmax_scale=0, and unequal-dim num_splits > 1
    if torch.cuda.is_available():
        qc = torch.randn(1, 8, 2, 128, device="cuda", dtype=torch.bfloat16)
        kc = torch.randn(1, 8, 2, 128, device="cuda", dtype=torch.bfloat16)
        vc = torch.randn(1, 8, 2, 64, device="cuda", dtype=torch.bfloat16)
        monkeypatch.setattr(lowp_api, "cuda_runs_sm100_kernels", lambda _d: False)
        with pytest.raises(RuntimeError, match="SM100"):
            fp8_attention(qc, kc, kc, impl="fused")
        monkeypatch.setattr(lowp_api, "cuda_runs_sm100_kernels", lambda _d: True)
        with pytest.raises(ValueError, match="softmax_scale > 0"):
            fp8_attention(qc, kc, kc, softmax_scale=0.0, impl="fused")
        with pytest.raises(ValueError, match="num_splits"):
            fp8_attention(qc, kc, vc, impl="fused", kernel_options={"num_splits": 4})

    # 4. CPU reference mxfp8_attention and fp8_attention trace under torch.compile(fullgraph=True)
    q_c = torch.randn(1, 8, 2, 64, dtype=torch.float32)
    k_c = torch.randn(1, 8, 2, 64, dtype=torch.float32)
    v_c = torch.randn(1, 8, 2, 64, dtype=torch.float32)
    fn_mx = torch.compile(
        lambda a, b, c: mxfp8_attention(a, b, c, causal=True, impl="reference"), backend="eager", fullgraph=True
    )
    torch.testing.assert_close(fn_mx(q_c, k_c, v_c), mxfp8_attention(q_c, k_c, v_c, causal=True, impl="reference"))
    fn_fp8 = torch.compile(
        lambda a, b, c: fp8_attention(a, b, c, causal=True, impl="reference"), backend="eager", fullgraph=True
    )
    torch.testing.assert_close(fn_fp8(q_c, k_c, v_c), fp8_attention(q_c, k_c, v_c, causal=True, impl="reference"))

    # 5. Independent exact-autograd oracle check for QK-only (pv_precision='bf16') dQ/dK/dV
    torch.manual_seed(17)
    q_g = torch.randn(1, 16, 2, 64, dtype=torch.float32, requires_grad=True)
    k_g = torch.randn(1, 16, 2, 64, dtype=torch.float32, requires_grad=True)
    v_g = torch.randn(1, 16, 2, 64, dtype=torch.float32, requires_grad=True)
    do = torch.randn(1, 16, 2, 64, dtype=torch.float32)
    out_g = mxfp8_attention(q_g, k_g, v_g, causal=True, pv_precision="bf16", impl="reference")
    (out_g * do).sum().backward()
    # Independent exact PyTorch autograd over the quantized Q_hat, K_hat, and exact FP64 V_hat
    q_hat = quantize_mxfp8(q_g.detach(), axis=-1, impl="reference").dequantize(dtype=torch.float64).requires_grad_(True)
    k_hat = quantize_mxfp8(k_g.detach(), axis=-1, impl="reference").dequantize(dtype=torch.float64).requires_grad_(True)
    v_hat = v_g.detach().to(torch.float64).requires_grad_(True)
    s = torch.einsum("bqhd,bkhd->bhqk", q_hat, k_hat) * (64**-0.5)
    mask = torch.tril(torch.ones(16, 16, dtype=torch.bool))
    p = torch.softmax(s.masked_fill(~mask, float("-inf")), dim=-1)
    o_ind = torch.einsum("bhqk,bkhd->bqhd", p, v_hat)
    (o_ind * do.to(torch.float64)).sum().backward()
    # Matches independent FP64 autograd over (Q_hat, K_hat, V_hat) within bwd_mode='bf16_mirror' P/dO BF16 rounding.
    torch.testing.assert_close(q_g.grad, q_hat.grad.to(torch.float32), atol=5e-3, rtol=5e-3)
    torch.testing.assert_close(k_g.grad, k_hat.grad.to(torch.float32), atol=5e-3, rtol=5e-3)
    torch.testing.assert_close(v_g.grad, v_hat.grad.to(torch.float32), atol=5e-3, rtol=5e-3)
    # Opposing-K sub-BF16 V probe: confirms FP32 V_hat is preserved (not rounded to BF16) in QK-only bwd.
    q_p = torch.zeros(1, 2, 1, 32, dtype=torch.float32, requires_grad=True)
    k_p = torch.zeros(1, 2, 1, 32, dtype=torch.float32)
    k_p[0, 0, 0, 0], k_p[0, 1, 0, 0] = 1.0, -1.0
    v_p = torch.zeros(1, 2, 1, 32, dtype=torch.float32)
    v_p[0, 0, 0, 0], v_p[0, 1, 0, 0] = 1.001, 0.999
    out_p = mxfp8_attention(q_p, k_p, v_p, causal=False, softmax_scale=1.0, pv_precision="bf16", impl="reference")
    out_p[0, 0, 0, 0].backward()
    assert q_p.grad[0, 0, 0, 0].item() > 4e-4

    # 6. Raw FA4 op fake rejects int32 payloads and mismatched optional tensor devices
    with FakeTensorMode():
        qi = torch.empty((1, 4, 2, 64), dtype=torch.int32, device="meta")
        q8m = torch.empty((1, 4, 2, 64), dtype=torch.float8_e4m3fn, device="meta")
        dsc_cpu = torch.empty((1, 2), dtype=torch.float32, device="cpu")
        sf_cpu = torch.empty((1, 2, 1, 1, 32, 4, 4), dtype=torch.float8_e8m0fnu, device="cpu")
        with pytest.raises(TypeError, match="float8"):
            _fa4_fp8_fwd_op(
                qi, qi, qi, None, None, None, False, 0.125, -1, -1, 0.0, None, None, None, 0, 0, None, None, None, 0
            )
        with pytest.raises(ValueError, match="same device"):
            _fa4_fp8_fwd_op(
                q8m,
                q8m,
                q8m,
                dsc_cpu,
                None,
                None,
                False,
                0.125,
                -1,
                -1,
                0.0,
                None,
                None,
                None,
                0,
                0,
                None,
                None,
                None,
                0,
            )
        with pytest.raises(TypeError, match="float8_e4m3fn"):
            _fa4_mxfp8_fwd_op(
                qi, qi, qi, sf_cpu, sf_cpu, None, None, False, 0.125, "rounded_p", -1, -1, 0.0, None, False
            )
        with pytest.raises(ValueError, match="same device"):
            _fa4_mxfp8_fwd_op(
                q8m,
                q8m,
                q8m.to(torch.bfloat16),
                sf_cpu,
                sf_cpu,
                None,
                None,
                False,
                0.125,
                "rounded_p",
                -1,
                -1,
                0.0,
                None,
                False,
            )

    # 7. Empty-K shortcut with learnable_sink still masks inactive seqused_q rows on both paths
    q_ek = torch.randn(1, 3, 2, 64, dtype=torch.bfloat16)
    k_ek = torch.empty(1, 0, 2, 64, dtype=torch.bfloat16)
    sink_ek = torch.tensor([2.0, -1.0], dtype=torch.float32)
    sq_ek = torch.tensor([1], dtype=torch.int32)
    out_ref_ek, lse_ref_ek = fp8_attention(
        q_ek, k_ek, k_ek, learnable_sink=sink_ek, seqused_q=sq_ek, return_lse=True, impl="reference"
    )
    assert torch.equal(lse_ref_ek[0, :, 0], sink_ek)
    assert torch.all(lse_ref_ek[0, :, 1:] == float("-inf"))
    if torch.cuda.is_available():
        monkeypatch.setattr(lowp_api, "flash_attn_supports_fp8_fwd", lambda: True)
        out_f_ek, lse_f_ek = fp8_attention(
            q_ek.cuda(),
            k_ek.cuda(),
            k_ek.cuda(),
            learnable_sink=sink_ek.cuda(),
            seqused_q=sq_ek.cuda(),
            return_lse=True,
            impl="fused",
        )
        assert torch.equal(out_f_ek.cpu(), out_ref_ek)
        assert torch.equal(lse_f_ek.cpu(), lse_ref_ek)

    # 8. ref_quantize_fp8_paged with batch_size=0 returns zero-filled payload (no uninitialized NaNs)
    from attn_gym.lowp.impl.reference import ref_quantize_fp8_paged

    pool0 = torch.randn(2, 4, 2, 64, dtype=torch.bfloat16)
    pt0 = torch.empty((0, 2), dtype=torch.int32)
    sk0 = torch.empty((0,), dtype=torch.int32)
    fp8_0 = ref_quantize_fp8_paged(pool0, page_table=pt0, seqused=sk0, batch_size=0)
    assert (fp8_0.data.to(torch.float32) == 0).all()

    # 9. Mutating caller kernel_options after forward does not affect backward; deterministic mode is read live.
    if torch.cuda.is_available():
        from attn_gym.lowp.impl.flash_attn_glue import FlashAttnFP8Caps

        recorded_bwd: list[bool] = []
        monkeypatch.setattr(
            lowp_api,
            "detect_flash_attn_fp8_caps",
            lambda: FlashAttnFP8Caps(True, True, True, True, True, True),
        )
        monkeypatch.setattr(lowp_api, "flash_attn_supports_mxfp8_fwd", lambda *_a, **_kw: True)
        monkeypatch.setattr(
            lowp_api,
            "fa4_mxfp8_fwd",
            lambda q_d, *_a, **_kw: (
                torch.zeros(q_d.shape, dtype=torch.bfloat16, device=q_d.device),
                torch.zeros((q_d.shape[0], q_d.shape[2], q_d.shape[1]), dtype=torch.float32, device=q_d.device),
                torch.zeros((q_d.shape[0], q_d.shape[2], q_d.shape[1]), dtype=torch.float32, device=q_d.device),
            ),
        )
        monkeypatch.setattr(
            lowp_api,
            "fa4_mxfp8_bwd",
            lambda dout, qh, kh, vh, *_a, **kw: (
                recorded_bwd.append(bool(kw["deterministic"])),
                (torch.ones_like(qh), torch.ones_like(kh), torch.ones_like(vh)),
            )[1],
        )
        caller_opts: dict[str, str] = {"backend": "auto"}
        qm = torch.randn(1, 32, 2, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        km = torch.randn(1, 32, 2, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        vm = torch.randn(1, 32, 2, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        out_m = mxfp8_attention(qm, km, vm, causal=True, pv_precision="bf16", impl="fused", kernel_options=caller_opts)
        caller_opts["backend"] = "mutated_invalid"
        prev_det = torch.are_deterministic_algorithms_enabled()
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
            out_m.sum().backward()
        finally:
            torch.use_deterministic_algorithms(prev_det)
        assert recorded_bwd == [True]
        assert qm.grad is not None and km.grad is not None and vm.grad is not None
