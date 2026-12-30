# Copyright (c) 2025-2026 Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for MXFP8 quantization, fast Walsh-Hadamard rotations, SR, KV caches, and FP64 oracle."""

from __future__ import annotations

import pytest
import torch

from attn_gym.lowp import (
    LowPrecisionKVCache,
    RotationSpec,
    dequantize_mxfp8,
    hadamard_transform,
    quantize_mxfp8,
)
from attn_gym.lowp.impl.reference import (
    ref_mxfp8_attention_bwd,
    ref_mxfp8_attention_fwd,
    ref_mxfp8_decode,
)

CUDA_REQUIRED = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@CUDA_REQUIRED
@pytest.mark.parametrize("dim,block_size", [(64, None), (128, 32), (128, None), (256, 64), (256, None)])
@pytest.mark.parametrize("kind", ["rht", "hadamard"])
def test_hadamard_triton_matches_reference_and_inverts(dim, block_size, kind):
    x = torch.randn(2, 37, 4, dim, device="cuda", dtype=torch.float32)
    y_fused = hadamard_transform(x, block_size=block_size, kind=kind, seed=17, impl="fused")
    y_ref = hadamard_transform(x, block_size=block_size, kind=kind, seed=17, impl="reference")
    torch.testing.assert_close(y_fused, y_ref, atol=1e-5, rtol=1e-5)

    # Exact orthogonal inverse recovers x.
    x_rec = hadamard_transform(y_fused, block_size=block_size, kind=kind, seed=17, inverse=True)
    torch.testing.assert_close(x_rec, x, atol=1e-5, rtol=1e-5)

    # Inner-product invariance: (Q R)(K R)^T == Q K^T.
    k = torch.randn_like(x)
    k_rot = hadamard_transform(k, block_size=block_size, kind=kind, seed=17, impl="fused")
    dots_orig = torch.einsum("bqhd,bkhd->bhqk", x, k)
    dots_rot = torch.einsum("bqhd,bkhd->bhqk", y_fused, k_rot)
    torch.testing.assert_close(dots_rot, dots_orig, atol=1e-4, rtol=1e-4)


@CUDA_REQUIRED
@pytest.mark.parametrize("dim", [64, 128, 256])
@pytest.mark.parametrize("layout", ["raw", "interleaved_sf", "per_token"])
@pytest.mark.parametrize("scale_rule", ["ceil", "floor"])
@pytest.mark.parametrize("seqlen", [17, 128, 135])
def test_quantize_rows_mxfp8_matches_reference(dim, layout, scale_rule, seqlen):
    x = torch.randn(2, seqlen, 4, dim, device="cuda", dtype=torch.bfloat16) * 3.0
    mx_fused, hat_fused = quantize_mxfp8(
        x, axis=-1, layout=layout, scale_rule=scale_rule, return_dequant=True, impl="fused"
    )
    mx_ref, hat_ref = quantize_mxfp8(
        x, axis=-1, layout=layout, scale_rule=scale_rule, return_dequant=True, impl="reference"
    )
    assert torch.equal(mx_fused.scale.view(torch.uint8), mx_ref.scale.view(torch.uint8))
    assert torch.equal(mx_fused.data.view(torch.uint8), mx_ref.data.view(torch.uint8))
    assert torch.equal(hat_fused, hat_ref)

    deq = dequantize_mxfp8(mx_fused, dtype=torch.bfloat16)
    assert torch.equal(deq, hat_fused)


@CUDA_REQUIRED
@pytest.mark.parametrize("dim", [64, 128, 256])
@pytest.mark.parametrize("layout", ["raw", "interleaved_sf"])
@pytest.mark.parametrize("seqlen", [19, 64, 133])
def test_quantize_keys_mxfp8_matches_reference(dim, layout, seqlen):
    v = torch.randn(2, seqlen, 4, dim, device="cuda", dtype=torch.bfloat16) * 2.5
    mx_fused, hat_fused = quantize_mxfp8(v, axis=1, layout=layout, return_dequant=True, impl="fused")
    mx_ref, hat_ref = quantize_mxfp8(v, axis=1, layout=layout, return_dequant=True, impl="reference")
    assert torch.equal(mx_fused.scale.view(torch.uint8), mx_ref.scale.view(torch.uint8))
    assert torch.equal(mx_fused.data.view(torch.uint8), mx_ref.data.view(torch.uint8))
    assert torch.equal(hat_fused, hat_ref)


@CUDA_REQUIRED
@pytest.mark.parametrize("dim,block_size", [(128, None), (128, 32), (256, 128)])
def test_fused_rotate_and_quantize_matches_reference(dim, block_size):
    x = torch.randn(2, 45, 4, dim, device="cuda", dtype=torch.bfloat16)
    rot = RotationSpec("qk", kind="rht", block_size=block_size, seed=42)
    mx_fused = quantize_mxfp8(x, axis=-1, layout="interleaved_sf", rotation=rot, impl="fused")
    mx_ref = quantize_mxfp8(x, axis=-1, layout="interleaved_sf", rotation=rot, impl="reference")
    # Fused Triton computes FWHT in FP32 vs FP64 ref, so scales/values match tightly.
    deq_fused = dequantize_mxfp8(mx_fused, dtype=torch.float32)
    deq_ref = dequantize_mxfp8(mx_ref, dtype=torch.float32)
    rel_diff = (deq_fused - deq_ref).norm() / deq_ref.norm()
    assert rel_diff < 5e-3


@CUDA_REQUIRED
def test_stochastic_rounding_unbiased_and_deterministic():
    # Constant tensor whose scaled value falls 1/4 of the way between E4M3 grid points.
    # Scale for amax=1.03125 under ceil rule: 448 * 2^-9 = 0.875 < 1.03125 <= 1.75 -> e=-8 -> s=2^-8.
    # Scaled value = 1.03125 * 256 = 264.0 (between 256 and 288 -> 1/4 of ULP!).
    val = 1.03125
    x = torch.full((4, 64, 4, 128), val, device="cuda", dtype=torch.float32)
    mx_sr1 = quantize_mxfp8(x, axis=-1, layout="raw", rounding="sr", seed=123, impl="fused")
    mx_sr1_dup = quantize_mxfp8(x, axis=-1, layout="raw", rounding="sr", seed=123, impl="fused")
    mx_sr2 = quantize_mxfp8(x, axis=-1, layout="raw", rounding="sr", seed=456, impl="fused")
    mx_rtn = quantize_mxfp8(x, axis=-1, layout="raw", rounding="rtn", impl="fused")

    assert torch.equal(mx_sr1.data.view(torch.uint8), mx_sr1_dup.data.view(torch.uint8))
    assert not torch.equal(mx_sr1.data.view(torch.uint8), mx_sr2.data.view(torch.uint8))

    deq_sr = dequantize_mxfp8(mx_sr1, dtype=torch.float32)
    deq_rtn = dequantize_mxfp8(mx_rtn, dtype=torch.float32)
    # RTN biases every element to 1.0 (bias = -0.03125); SR mean matches 1.03125 closely.
    rtn_bias = abs(deq_rtn.mean().item() - val)
    sr_bias = abs(deq_sr.mean().item() - val)
    assert rtn_bias > 0.02
    assert sr_bias < 0.002


@CUDA_REQUIRED
def test_rht_suppresses_correlated_qk_outliers_in_mxfp8_attention():
    torch.manual_seed(7)
    q = torch.randn(1, 128, 4, 128, device="cuda", dtype=torch.bfloat16) * 0.5
    k = torch.randn(1, 128, 4, 128, device="cuda", dtype=torch.bfloat16) * 0.5
    v = torch.randn(1, 128, 4, 128, device="cuda", dtype=torch.bfloat16) * 0.5
    # Correlated Q/K outlier channels: without rotation, one channel carries a single coherent
    # E4M3 rounding error (~6% of q_c*k_c) into every attention logit; full head-dim RHT
    # spreads it across 128 coordinates so rounding errors cancel by ~1/sqrt(128).
    k[..., 3] = torch.randn_like(k[..., 3]) * 12.0
    q[..., 3] = torch.randn_like(q[..., 3]) * 12.0
    k[..., 35] = torch.randn_like(k[..., 35]) * 12.0
    q[..., 35] = torch.randn_like(q[..., 35]) * 12.0

    s = torch.einsum("bqhd,bkhd->bhqk", q.double(), k.double()) * (128**-0.5)
    o_exact = torch.einsum("bhqk,bkhd->bqhd", torch.softmax(s, dim=-1), v.double())
    o_plain, _, _ = ref_mxfp8_attention_fwd(q, k, v, pv_precision="bf16")
    o_rot, _, _ = ref_mxfp8_attention_fwd(q, k, v, pv_precision="bf16", rotation=RotationSpec("qk", kind="rht", seed=0))
    err_plain = (o_plain.double() - o_exact).norm() / o_exact.norm()
    err_rot = (o_rot.double() - o_exact).norm() / o_exact.norm()
    assert err_rot < err_plain * 0.5


@CUDA_REQUIRED
@pytest.mark.parametrize("pv_precision", ["bf16", "mxfp8"])
def test_causal_forward_is_bitwise_leak_free(pv_precision):
    torch.manual_seed(3)
    q = torch.randn(1, 160, 2, 64, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(1, 160, 2, 64, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(1, 160, 2, 64, device="cuda", dtype=torch.bfloat16)
    k2, v2 = k.clone(), v.clone()
    # Perturb future tokens [80:] massively.
    k2[:, 80:] *= 1000.0
    v2[:, 80:] *= 1000.0

    o1, _, _ = ref_mxfp8_attention_fwd(q, k, v, causal=True, pv_precision=pv_precision)
    o2, _, _ = ref_mxfp8_attention_fwd(q, k2, v2, causal=True, pv_precision=pv_precision)
    assert torch.equal(o1[:, :80], o2[:, :80])


@CUDA_REQUIRED
def test_sr_reduces_mxfp8_backward_gradient_bias():
    torch.manual_seed(11)
    q = torch.randn(1, 64, 2, 64, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(1, 64, 2, 64, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(1, 64, 2, 64, device="cuda", dtype=torch.bfloat16)
    dout = torch.randn(1, 64, 2, 64, device="cuda", dtype=torch.bfloat16)
    out, _, stats = ref_mxfp8_attention_fwd(q, k, v, causal=False, pv_precision="mxfp8")

    # Exact mirrored backward derivative.
    dq_ex, dk_ex, dv_ex = ref_mxfp8_attention_bwd(
        dout, q, k, v, out, stats, pv_precision="mxfp8", bwd_mode="mirror_bf16"
    )
    # RTN MXFP8 backward.
    _dq_rtn, _dk_rtn, dv_rtn = ref_mxfp8_attention_bwd(
        dout, q, k, v, out, stats, pv_precision="mxfp8", bwd_mode="mxfp8", bwd_rounding="rtn"
    )
    # Average SR MXFP8 backward across 16 independent seeds -> bias drops sharply.
    dq_sr = torch.zeros_like(dq_ex, dtype=torch.float64)
    dk_sr = torch.zeros_like(dk_ex, dtype=torch.float64)
    dv_sr = torch.zeros_like(dv_ex, dtype=torch.float64)
    n_seeds = 16
    for s in range(n_seeds):
        g = ref_mxfp8_attention_bwd(
            dout,
            q,
            k,
            v,
            out,
            stats,
            pv_precision="mxfp8",
            bwd_mode="mxfp8",
            bwd_rounding="sr",
            sr_seed=100 * (s + 1),
        )
        dq_sr += g[0].double()
        dk_sr += g[1].double()
        dv_sr += g[2].double()
    dq_sr /= n_seeds
    dk_sr /= n_seeds
    dv_sr /= n_seeds

    err_rtn = (dv_rtn.double() - dv_ex.double()).norm() / dv_ex.double().norm()
    err_sr = (dv_sr - dv_ex.double()).norm() / dv_ex.double().norm()
    assert err_sr < err_rtn


@CUDA_REQUIRED
@pytest.mark.parametrize("v_layout", ["per_token", "head_dim", "key_block"])
@pytest.mark.parametrize("rot_mode", ["none", "qkv"])
def test_lowp_kv_cache_prefill_and_incremental_append(v_layout, rot_mode):
    b, s_pre, s_dec, h_kv, d = 2, 40, 11, 4, 128
    rot = RotationSpec(rot_mode, kind="rht", seed=5)
    cache = LowPrecisionKVCache(
        batch_size=b,
        max_seqlen=128,
        num_kv_heads=h_kv,
        head_dim=d,
        device="cuda",
        v_layout=v_layout,
        rotation=rot,
    )
    k_all = torch.randn(b, s_pre + s_dec, h_kv, d, device="cuda", dtype=torch.bfloat16)
    v_all = torch.randn(b, s_pre + s_dec, h_kv, d, device="cuda", dtype=torch.bfloat16)

    # Prefill then append 1 token at a time.
    cache.update(k_all[:, :s_pre], v_all[:, :s_pre])
    for t in range(s_dec):
        cache.update(k_all[:, s_pre + t : s_pre + t + 1], v_all[:, s_pre + t : s_pre + t + 1])
    assert cache.seqlens.tolist() == [s_pre + s_dec] * b

    # Compare against one-shot cache populated with all tokens at once.
    cache_ref = LowPrecisionKVCache(
        batch_size=b,
        max_seqlen=128,
        num_kv_heads=h_kv,
        head_dim=d,
        device="cuda",
        v_layout=v_layout,
        rotation=rot,
    )
    cache_ref.update(k_all, v_all)
    k_deq, v_deq = cache.dequantize(dtype=torch.float32, unrotate=True)
    k_ref, v_ref = cache_ref.dequantize(dtype=torch.float32, unrotate=True)
    torch.testing.assert_close(k_deq, k_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(v_deq, v_ref, atol=1e-5, rtol=1e-5)

    # Verify memory reduction vs BF16 KV cache (key_block includes fixed 32-token BF16 tail).
    bf16_bytes = 2 * b * 128 * h_kv * d * 2
    cap_ratio = 0.66 if v_layout == "key_block" else 0.53
    assert cache.memory_bytes() < bf16_bytes * cap_ratio

    # Verify decode reference runs cleanly against cache.
    q = torch.randn(b, 1, h_kv * 4, d, device="cuda", dtype=torch.bfloat16)
    k_rot, v_rot = cache.dequantize(dtype=torch.float32, unrotate=False)
    out, lse = ref_mxfp8_decode(q, k_rot, v_rot, seqused_k=cache.seqlens, rotation=rot)
    assert out.shape == (b, 1, h_kv * 4, d) and lse.shape == (b, h_kv * 4, 1)
    assert torch.isfinite(out).all() and torch.isfinite(lse).all()


@CUDA_REQUIRED
@pytest.mark.parametrize("v_layout", ["per_token", "head_dim"])
def test_paged_lowp_kv_cache_matches_contiguous(v_layout):
    b, total_s, h_kv, d = 2, 75, 4, 128
    rot = RotationSpec("qkv", kind="rht", seed=9)
    paged = LowPrecisionKVCache(
        batch_size=b,
        max_seqlen=128,
        num_kv_heads=h_kv,
        head_dim=d,
        device="cuda",
        v_layout=v_layout,
        rotation=rot,
        page_size=32,
    )
    dense = LowPrecisionKVCache(
        batch_size=b,
        max_seqlen=128,
        num_kv_heads=h_kv,
        head_dim=d,
        device="cuda",
        v_layout=v_layout,
        rotation=rot,
    )
    k = torch.randn(b, total_s, h_kv, d, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(b, total_s, h_kv, d, device="cuda", dtype=torch.bfloat16)
    paged.update(k[:, :50], v[:, :50])
    paged.update(k[:, 50:], v[:, 50:])
    dense.update(k, v)
    kp, vp = paged.dequantize(dtype=torch.float32, unrotate=True)
    kd, vd = dense.dequantize(dtype=torch.float32, unrotate=True)
    torch.testing.assert_close(kp, kd, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(vp, vd, atol=1e-5, rtol=1e-5)


@CUDA_REQUIRED
def test_triton_quant_compile_reuse_across_dynamic_shapes(triton_compiles):
    # Warm once for D=128 interleaved_sf + RHT, then verify dynamic shapes trigger 0 recompiles.
    rot = RotationSpec("qk", kind="rht", seed=0)
    x0 = torch.randn(1, 33, 4, 128, device="cuda", dtype=torch.bfloat16)
    quantize_mxfp8(x0, axis=-1, layout="interleaved_sf", rotation=rot, impl="fused")
    triton_compiles.clear()
    for s in (1, 16, 17, 64, 128, 129, 257):
        x = torch.randn(2, s, 4, 128, device="cuda", dtype=torch.bfloat16)
        quantize_mxfp8(x, axis=-1, layout="interleaved_sf", rotation=rot, impl="fused")
    assert sum(triton_compiles.values()) == 0, f"unexpected recompiles across dynamic shapes: {triton_compiles}"


@CUDA_REQUIRED
def test_stochastic_rounding_hw_preserves_lane_ordering():
    # Non-constant values verify cvt.rs.satfinite.e4m3x4.f32 packs lanes in exact order.
    vals = torch.arange(1, 65, device="cuda", dtype=torch.float32).reshape(1, 1, 1, 64) * 0.25
    mx = quantize_mxfp8(vals, axis=-1, layout="raw", rounding="sr", seed=7, impl="fused")
    deq = mx.dequantize(dtype=torch.float32)
    # Every entry is exact or within 1 E4M3 ULP; reversing 4-element lanes would violate monotonicity.
    torch.testing.assert_close(deq, vals, atol=2.5, rtol=0.2)
    assert (deq[..., 1:] >= deq[..., :-1] - 1.5).all()


def test_kv_cache_num_pages_validation():
    with pytest.raises(ValueError, match="num_pages"):
        LowPrecisionKVCache(
            batch_size=2,
            max_seqlen=128,
            num_kv_heads=2,
            head_dim=64,
            device="cpu",
            page_size=32,
            num_pages=4,
        )


@CUDA_REQUIRED
@pytest.mark.parametrize("rounding", ["rtn", "sr"])
def test_quantize_mxfp8_preserves_nan_and_inf_scale(rounding: str):
    # NaN must propagate (never collapse to 0) and Inf/NaN blocks must clamp UE8M0 scale to 127.
    x = torch.ones(1, 2, 1, 64, device="cuda", dtype=torch.float32)
    x[0, 0, 0, 5] = float("nan")
    x[0, 1, 0, 3] = float("inf")
    for impl in ("fused", "reference"):
        mx = quantize_mxfp8(x, axis=-1, layout="raw", rounding=rounding, seed=11, impl=impl)
        deq = mx.dequantize(dtype=torch.float32)
        assert torch.isnan(deq[0, 0, 0, 5]), f"NaN lost under impl={impl}, rounding={rounding}"
        # Signed exponent e=127 -> UE8M0 byte 254 (max finite 2^127, matching Triton & reference).
        assert int(mx.scale.view(torch.uint8)[0, 0, 0, 0].item()) == 254
        assert int(mx.scale.view(torch.uint8)[0, 1, 0, 0].item()) == 254


@CUDA_REQUIRED
def test_kv_cache_update_noncontiguous_seqlens_and_oob_mask():
    b, h_kv, d = 3, 2, 64
    cache = LowPrecisionKVCache(batch_size=b, max_seqlen=32, num_kv_heads=h_kv, head_dim=d, device="cuda")
    sl_buf = torch.tensor([0, 99, 4, 99, 30, 99], device="cuda", dtype=torch.int32)
    sl_strided = sl_buf[::2]  # batch 2 at pos=30 clips trailing 2 tokens at capacity=32
    k = torch.ones(b, 4, h_kv, d, device="cuda", dtype=torch.bfloat16)
    k[1] = 2.0
    k[2] = 3.0
    v = k.clone()
    cache.update(k, v, cache_seqlens=sl_strided, advance_seqlens=False)
    full_lens = torch.tensor([32, 32, 32], device="cuda", dtype=torch.int32)
    kd, vd = cache.dequantize(seqlens=full_lens)
    torch.testing.assert_close(kd[0, :4], torch.ones_like(kd[0, :4]), atol=1e-2, rtol=1e-2)
    assert (kd[0, 4:] == 0).all()
    assert (kd[1, :4] == 0).all()
    torch.testing.assert_close(kd[1, 4:8], torch.full_like(kd[1, 4:8], 2.0), atol=1e-2, rtol=1e-2)
    assert (kd[1, 8:] == 0).all()
    assert (kd[2, :30] == 0).all()
    torch.testing.assert_close(kd[2, 30:32], torch.full_like(kd[2, 30:32], 3.0), atol=1e-2, rtol=1e-2)
    assert torch.isfinite(vd).all()

    # Paged cache with -1 physical page sentinel and non-multiple max_seqlen=33 stays in-bounds.
    paged = LowPrecisionKVCache(
        batch_size=1,
        max_seqlen=33,
        num_kv_heads=1,
        head_dim=64,
        device="cuda",
        page_size=32,
        num_pages=2,
    )
    assert paged.block_table is not None
    paged.block_table[0, 1] = -1  # sentinel unallocated physical page
    kp0 = torch.ones(1, 30, 1, 64, device="cuda", dtype=torch.bfloat16)
    kp1 = torch.full((1, 6, 1, 64), 2.0, device="cuda", dtype=torch.bfloat16)
    paged.update(kp0, kp0)
    paged.update(kp1, kp1)  # pos 30..31 write page 0, pos 32 hits -1 sentinel, pos 33..35 clip
    assert int(paged.seqlens[0].item()) == 33
    # Untouched physical page 1 must remain all zeros (never written via -1 sentinel).
    assert (paged.k_data[1].view(torch.uint8) == 0).all()


def test_quantize_mxfp8_fused_rejects_cpu():
    x = torch.randn(1, 4, 2, 64, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="impl='reference'"):
        quantize_mxfp8(x, axis=-1, impl="fused")


def test_quantize_fp8_dense_gqa_and_varlen():
    from attn_gym.lowp import dequantize_fp8, quantize_fp8

    torch.manual_seed(11)
    x = torch.randn(2, 19, 8, 64, dtype=torch.bfloat16) * 5.0
    fp8 = quantize_fp8(x, dtype=torch.float8_e4m3fn, num_kv_heads=2)
    assert fp8.data.dtype == torch.float8_e4m3fn
    assert fp8.descale is not None and fp8.descale.shape == (2, 2)
    rec = dequantize_fp8(fp8, dtype=torch.float32)
    rel = (rec - x.float()).norm() / x.float().norm()
    assert rel.item() < 0.05

    cu = torch.tensor([0, 7, 19], dtype=torch.int32)
    xv = torch.randn(19, 8, 64, dtype=torch.bfloat16) * 3.0
    fp8_v = quantize_fp8(xv, dtype=torch.float8_e5m2, num_kv_heads=4, cu_seqlens=cu)
    assert fp8_v.descale is not None and fp8_v.descale.shape == (2, 4)
    rec_v = fp8_v.dequantize(dtype=torch.float32, cu_seqlens=cu)
    rel_v = (rec_v - xv.float()).norm() / xv.float().norm()
    assert rel_v.item() < 0.08


@CUDA_REQUIRED
def test_layer1_prep_custom_ops_opcheck_and_fullgraph_compile():
    from attn_gym.lowp.quant import _lowp_hadamard_op, _lowp_quantize_mxfp8_op

    torch.manual_seed(19)
    x = torch.randn(2, 37, 4, 128, device="cuda", dtype=torch.bfloat16)
    torch.library.opcheck(
        _lowp_hadamard_op,
        (x, 128, "rht", 7, False),
        test_utils=("test_schema", "test_faketensor", "test_aot_dispatch_dynamic"),
    )
    torch.library.opcheck(
        _lowp_quantize_mxfp8_op,
        (x, 3, "interleaved_sf", "ceil", "rtn", 0, "qk", "rht", 128, 3, False),
        test_utils=("test_schema", "test_faketensor", "test_aot_dispatch_dynamic"),
    )
    torch.library.opcheck(
        _lowp_quantize_mxfp8_op,
        (x, 1, "interleaved_sf", "ceil", "rtn", 0, "none", "rht", 0, 0, True),
        test_utils=("test_schema", "test_faketensor", "test_aot_dispatch_dynamic"),
    )
    # per_token layout fake shape (*lead,) + non-contiguous transposed inputs
    x_nc = torch.randn(2, 4, 37, 128, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
    torch.library.opcheck(
        _lowp_hadamard_op,
        (x_nc, 128, "rht", 7, False),
        test_utils=("test_schema", "test_faketensor", "test_aot_dispatch_dynamic"),
    )
    torch.library.opcheck(
        _lowp_quantize_mxfp8_op,
        (x_nc, 3, "per_token", "ceil", "rtn", 0, "none", "rht", 0, 0, False),
        test_utils=("test_schema", "test_faketensor", "test_aot_dispatch_dynamic"),
    )

    def prep(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        t_r = hadamard_transform(t, block_size=128, kind="rht", seed=5)
        mx = quantize_mxfp8(t_r, axis=-1, layout="interleaved_sf")
        return mx.data, mx.scale

    fn = torch.compile(prep, fullgraph=True)
    d_c, s_c = fn(x)
    d_e, s_e = prep(x)
    assert torch.equal(d_c.view(torch.uint8), d_e.view(torch.uint8))
    assert torch.equal(s_c.view(torch.uint8), s_e.view(torch.uint8))


def test_primitives_edge_cases_ue8m0_nan_subnormal_fp8_and_validation():
    from attn_gym.lowp import MXFP8Tensor, dequantize_mxfp8, quantize_fp8

    # 1. Reserved UE8M0 byte 255 (0xFF) decodes to NaN (not 2**128) for both raw & per_token
    data = torch.ones((1, 2, 1, 32), dtype=torch.float8_e4m3fn)
    sf_raw = torch.full((1, 2, 1, 1), 255, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    deq_raw = dequantize_mxfp8(MXFP8Tensor(data=data, scale=sf_raw, axis=3, layout="raw"))
    assert torch.isnan(deq_raw).all()
    sf_pt = torch.full((1, 2, 1), 255, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    deq_pt = dequantize_mxfp8(MXFP8Tensor(data=data, scale=sf_pt, axis=3, layout="per_token"))
    assert torch.isnan(deq_pt).all()

    # 2. Subnormal amax=1e-39 + zeros must not produce NaN in quantize_fp8
    x_sub = torch.zeros((1, 4, 2, 32), dtype=torch.float32)
    x_sub[0, 0, 0, 0] = 1e-39
    fp8_sub = quantize_fp8(x_sub)
    assert torch.isfinite(fp8_sub.dequantize()).all()
    assert not torch.isnan(fp8_sub.dequantize()).any()

    # 3. seqused masks trailing padding out of dynamic FP8 scales
    x_pad = torch.ones((1, 4, 1, 32), dtype=torch.float32)
    x_pad[0, 3] = 65536.0
    seq = torch.tensor([3], dtype=torch.int32)
    fp8_masked = quantize_fp8(x_pad, seqused=seq)
    torch.testing.assert_close(fp8_masked.dequantize()[:, :3], torch.ones((1, 3, 1, 32)), atol=1e-2, rtol=1e-2)

    # 4. Invalid axis, enums, and non-floating-point dtypes raise explicitly
    x_f = torch.randn((1, 4, 2, 32), dtype=torch.float32)
    with pytest.raises(IndexError):
        quantize_mxfp8(x_f, axis=7, impl="reference")
    with pytest.raises(ValueError, match="scale_rule"):
        quantize_mxfp8(x_f, scale_rule="bad", impl="reference")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="kind"):
        hadamard_transform(x_f, kind="bad", impl="reference")  # type: ignore[arg-type]
    x_i = torch.ones((1, 4, 2, 32), dtype=torch.int32)
    with pytest.raises(TypeError, match="floating-point"):
        quantize_mxfp8(x_i, impl="reference")
    with pytest.raises(TypeError, match="floating-point"):
        quantize_fp8(x_i)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_kv_cache_update_non_power_of_two_head_dim_cuda():
    """CUDA LowPrecisionKVCache.update handles non-power-of-2 multiples of 32 (e.g. D=96)."""
    for d in (96, 512):
        cache = LowPrecisionKVCache(
            batch_size=1,
            max_seqlen=8,
            num_kv_heads=2,
            head_dim=d,
            device="cuda",
            v_layout="per_token",
        )
        k = torch.randn(1, 2, 2, d, device="cuda", dtype=torch.bfloat16)
        v = torch.randn(1, 2, 2, d, device="cuda", dtype=torch.bfloat16)
        if d == 512:
            cache.update(k, v, advance_seqlens=False)  # warmup
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                cache.update(k, v, advance_seqlens=False)
            g.replay()
            cache.seqlens.fill_(2)
        else:
            cache.update(k, v)
        kd, vd = cache.dequantize(dtype=torch.float32)
        assert kd.shape == (1, 2, 2, d) and vd.shape == (1, 2, 2, d)
        assert torch.isfinite(kd).all() and torch.isfinite(vd).all()


def test_has_blackwell_cvt_rs_sm10x_and_rocm_gating(monkeypatch: pytest.MonkeyPatch):
    """_has_blackwell_cvt_rs covers SM100/SM103/SM107 and rejects ROCm and SM80/SM90/SM120."""
    from types import SimpleNamespace

    from attn_gym.lowp.impl import triton_quant

    dev = torch.device("cuda", 0)
    monkeypatch.setattr(torch.version, "hip", None)
    for cap, expected in [
        ((8, 0), False),
        ((9, 0), False),
        ((10, 0), True),
        ((10, 3), True),
        ((10, 7), True),
        ((12, 0), False),
    ]:
        monkeypatch.setattr(
            triton_quant, "get_device_properties", lambda _d, c=cap: SimpleNamespace(major=c[0], minor=c[1])
        )
        assert triton_quant._has_blackwell_cvt_rs(dev) is expected

    monkeypatch.setattr(torch.version, "hip", "6.3.0")
    monkeypatch.setattr(triton_quant, "get_device_properties", lambda _d: SimpleNamespace(major=10, minor=3))
    assert triton_quant._has_blackwell_cvt_rs(dev) is False
    assert triton_quant._has_blackwell_cvt_rs(torch.device("cpu")) is False


def test_layer1_fake_validation_and_inactive_fp8_nan_zeroing():
    """Fake kernels enforce the same metadata contract as CUDA ops; quantize_fp8 zeros inactive NaNs."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    from attn_gym.lowp.quant import _lowp_hadamard_op, _lowp_quantize_mxfp8_op, quantize_fp8

    with FakeTensorMode():
        x = torch.empty((1, 4, 2, 64), dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="block_size"):
            _lowp_hadamard_op(x, 13, "rht", 0, False)
        with pytest.raises(ValueError, match="kind"):
            _lowp_hadamard_op(x, 64, "bad", 0, False)
        with pytest.raises(ValueError, match="key-axis"):
            _lowp_quantize_mxfp8_op(x, 1, "per_token", "ceil", "rtn", 0, "none", "rht", 0, 0, False)

    # Inactive trailing NaN past seqused must be zeroed in quantized payload too (not just amax).
    x_pad = torch.ones(1, 4, 1, 64, dtype=torch.float32)
    x_pad[0, 2:] = float("nan")
    fp8_pad = quantize_fp8(x_pad, seqused=torch.tensor([2], dtype=torch.int32))
    assert torch.isfinite(fp8_pad.data.float()).all()
    assert (fp8_pad.data.float()[0, 2:] == 0).all()
