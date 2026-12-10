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
    not (CUDA_AVAILABLE and FA4_CAPS.available and FA4_CAPS.has_tensorwise_scales),
    reason="requires CUDA + live flash_attn.cute with TensorwiseScales",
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
    q_mx = quantize_mxfp8(
        q_b, axis=-1, layout="raw", rotation=RotationSpec("qk", seed=1), impl="reference"
    )
    k_mx = quantize_mxfp8(
        q_b, axis=-1, layout="raw", rotation=RotationSpec("qk", seed=2), impl="reference"
    )
    with pytest.raises(ValueError, match="same rotation basis"):
        mxfp8_attention(q_mx, k_mx, q_b, impl="reference")
    q_mx_grad = MXFP8Tensor(
        q_mx.data.detach().requires_grad_(True), q_mx.scale, axis=3, rotation=q_mx.rotation
    )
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
    assert (
        torch.isfinite(q.grad).all()
        and torch.isfinite(k.grad).all()
        and torch.isfinite(v.grad).all()
    )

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
    _assert_close(
        o_sdpa, o_pt, "sdpa_mxfp8 vs torch SDPA", rel_l2=0.05, max_abs=0.15, cosine=0.998
    )

    # 3. Online reverse-128-tile native-PV recurrence preserves early-tile value when later tile has smaller max
    q_t = torch.zeros(1, 1, 1, 64, dtype=torch.bfloat16)
    q_t[0, 0, 0, 0] = 8.0
    k_t = torch.zeros(1, 256, 1, 64, dtype=torch.bfloat16)
    k_t[0, 0, 0, 0] = 16.0  # logit = 8*16 / sqrt(64) = 16.0 in tile 0
    v_t = torch.zeros(1, 256, 1, 64, dtype=torch.bfloat16)
    v_t[0, 128, 0, :] = float(2**20)  # tile 1 (processed first in reverse order)
    o_on = mxfp8_attention(
        q_t, k_t, v_t, causal=False, pv_precision="mxfp8", pv_normalizer="fp32", impl="reference"
    )
    assert o_on[0, 0, 0, 0].item() > 0.05, (
        f"expected online recurrence to preserve mass, got {o_on[0, 0, 0, 0]}"
    )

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
    with mock.patch(
        "attn_gym.lowp.impl.flash_attn_glue.importlib.import_module", side_effect=_fake_import
    ):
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
            return fp8_attention(
                FP8Tensor(qd, qsc), FP8Tensor(kd, ksc), FP8Tensor(vd, vsc), causal=True
            )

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
    _assert_close(
        out, ref, f"live fa4 fp8 {fp8_dtype}", rel_l2=rel_tol, max_abs=max_tol, cosine=0.998
    )
    _assert_close(
        lse, lse_ref, f"live fa4 fp8 lse {fp8_dtype}", rel_l2=0.01, max_abs=0.05, cosine=0.999
    )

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
    out_pre_c = fn_pre(
        q_fp8.data, q_fp8.descale, k_fp8.data, k_fp8.descale, v_fp8.data, v_fp8.descale
    )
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
    ref_pg = fp8_attention(
        q, k_pool, v_pool, fp8_dtype=fp8_dtype, page_table=pt, seqused_k=sk_u, impl="reference"
    )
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
        _assert_close(
            out, ref, f"live fa4 qk mxfp8 {dtype}", rel_l2=0.02, max_abs=0.05, cosine=0.999
        )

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
        _assert_close(
            out, ref, f"live fa4 native pv {norm}", rel_l2=0.02, max_abs=0.06, cosine=0.999
        )

    # 3. Fullgraph torch.compile on BOTH dense AND pre-quantized MXFP8Tensor!
    fn_dense = torch.compile(
        lambda qi, ki, vi: mxfp8_attention(
            qi, ki, vi, causal=True, rotation=RotationSpec("qkv", seed=7)
        ),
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

    # 4. Empty K differentiable path populates zero grads on Q, K, AND V
    qf = torch.ones(1, 1024, 1, 64, dtype=torch.float16, requires_grad=True)
    ke = torch.empty(1, 0, 1, 64, dtype=torch.float16, requires_grad=True)
    ve = torch.empty(1, 0, 1, 64, dtype=torch.float16, requires_grad=True)
    oe_fp8 = fp8_attention(qf, ke, ve, impl="reference")
    assert torch.isfinite(oe_fp8).all() and (oe_fp8 == 0).all()
    oe_fp8.sum().backward()
    assert qf.grad is not None and (qf.grad == 0).all()
    assert ke.grad is not None and ke.grad.shape == ke.shape
    assert ve.grad is not None and ve.grad.shape == ve.shape
    # B=0 dense and varlen empty-batch differentiable paths also preserve grad graph
    qb0 = torch.empty(0, 4, 1, 64, dtype=torch.float32, requires_grad=True)
    kb0 = torch.empty(0, 4, 1, 64, dtype=torch.float32, requires_grad=True)
    vb0 = torch.empty(0, 4, 1, 64, dtype=torch.float32, requires_grad=True)
    fp8_attention(qb0, kb0, vb0, impl="reference").sum().backward()
    assert qb0.grad is not None and kb0.grad is not None and vb0.grad is not None
    qv0 = torch.empty(0, 1, 64, dtype=torch.float32, requires_grad=True)
    kv0 = torch.empty(0, 1, 64, dtype=torch.float32, requires_grad=True)
    vv0 = torch.empty(0, 1, 64, dtype=torch.float32, requires_grad=True)
    cu0 = torch.zeros(1, dtype=torch.int32)
    fp8_attention(
        qv0, kv0, vv0, cu_seqlens_q=cu0, cu_seqlens_k=cu0, impl="reference"
    ).sum().backward()
    assert qv0.grad is not None and kv0.grad is not None and vv0.grad is not None
    # B=0 dense and varlen empty-batch differentiable paths also preserve grad graph
    qb0 = torch.empty(0, 4, 1, 64, dtype=torch.float32, requires_grad=True)
    kb0 = torch.empty(0, 4, 1, 64, dtype=torch.float32, requires_grad=True)
    vb0 = torch.empty(0, 4, 1, 64, dtype=torch.float32, requires_grad=True)
    fp8_attention(qb0, kb0, vb0, impl="reference").sum().backward()
    assert qb0.grad is not None and kb0.grad is not None and vb0.grad is not None
    qv0 = torch.empty(0, 1, 64, dtype=torch.float32, requires_grad=True)
    kv0 = torch.empty(0, 1, 64, dtype=torch.float32, requires_grad=True)
    vv0 = torch.empty(0, 1, 64, dtype=torch.float32, requires_grad=True)
    cu0 = torch.zeros(1, dtype=torch.int32)
    fp8_attention(
        qv0, kv0, vv0, cu_seqlens_q=cu0, cu_seqlens_k=cu0, impl="reference"
    ).sum().backward()
    assert qv0.grad is not None and kv0.grad is not None and vv0.grad is not None

    # 5. fp8_attention rejects softmax_scale whose * log2(e) overflows FP32
    with pytest.raises(ValueError, match="softmax_scale"):
        fp8_attention(q0, k0, torch.ones_like(q0), softmax_scale=3e38, impl="reference")
