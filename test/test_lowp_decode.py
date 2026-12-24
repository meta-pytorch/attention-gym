# Copyright (c) 2025-2026 Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for warpdrive SM100 SwapAB MXFP8 decode and LowPrecisionKVCache decode."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from attn_gym._backends.arch import cuda_runs_sm100_kernels
from attn_gym.lowp import LowPrecisionKVCache, RotationSpec, mxfp8_decode
from attn_gym.lowp.api import _decode_fused
from attn_gym.lowp.impl.warpdrive_decode import (
    MXFP8DecodeKernel,
    _compile_mxfp8_decode,
)

CUDA_AVAILABLE = torch.cuda.is_available()
SM100_AVAILABLE = CUDA_AVAILABLE and cuda_runs_sm100_kernels()
requires_sm100 = pytest.mark.skipif(not SM100_AVAILABLE, reason="requires SM100/SM103 GPU")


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


@pytest.mark.parametrize("impl", ["fused", "reference"])
def test_mxfp8_decode_rejects_bad_kernel_options(impl: str) -> None:
    cache = LowPrecisionKVCache(batch_size=1, max_seqlen=64, num_kv_heads=2, head_dim=64, device="cpu")
    q = torch.randn(1, 1, 2, 64, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="unsupported"):
        mxfp8_decode(q, cache, impl=impl, kernel_options={"bad": 1})  # type: ignore[typeddict-unknown-key]
    with pytest.raises(TypeError):
        mxfp8_decode(q, cache, impl=impl, kernel_options={"num_splits": "four"})  # type: ignore[typeddict-item]
    with pytest.raises(ValueError, match="backend"):
        mxfp8_decode(q, cache, impl=impl, kernel_options={"backend": "triton"})  # type: ignore[typeddict-item]


@pytest.mark.parametrize("v_layout", ["per_token", "head_dim", "key_block"])
def test_reference_decode_all_kv_layouts_paged_and_incremental_append(v_layout: str) -> None:
    torch.manual_seed(17)
    b, h_kv, h_q, d = 2, 2, 4, 64
    cache = LowPrecisionKVCache(
        batch_size=b,
        max_seqlen=128,
        num_kv_heads=h_kv,
        head_dim=d,
        device="cpu",
        v_layout=v_layout,  # type: ignore[arg-type]
    )
    k0 = torch.randn(b, 40, h_kv, d, dtype=torch.bfloat16)
    v0 = torch.randn(b, 40, h_kv, d, dtype=torch.bfloat16)
    cache.update(k0, v0)
    k1 = torch.randn(b, 13, h_kv, d, dtype=torch.bfloat16)
    v1 = torch.randn(b, 13, h_kv, d, dtype=torch.bfloat16)
    cache.update(k1, v1)
    q = torch.randn(b, 1, h_q, d, dtype=torch.bfloat16)
    out, lse = mxfp8_decode(q, cache, return_lse=True, impl="reference")
    assert out.shape == (b, 1, h_q, d) and lse.shape == (b, h_q, 1)
    assert torch.isfinite(out).all() and torch.isfinite(lse).all()

    # Paged cache with -1 sentinel skips invalid physical page cleanly in reference decode.
    paged = LowPrecisionKVCache(
        batch_size=1,
        max_seqlen=64,
        num_kv_heads=1,
        head_dim=64,
        device="cpu",
        page_size=32,
        num_pages=2,
    )
    assert paged.block_table is not None
    paged.block_table[0, 1] = -1
    kp = torch.ones(1, 35, 1, 64, dtype=torch.bfloat16)
    vp = torch.full((1, 35, 1, 64), 3.0, dtype=torch.bfloat16)
    paged.update(kp, vp)
    out_p = mxfp8_decode(torch.ones(1, 1, 1, 64, dtype=torch.bfloat16), paged, impl="reference")
    torch.testing.assert_close(out_p.float(), torch.full_like(out_p.float(), 3.0), atol=1e-2, rtol=1e-2)


@requires_sm100
@pytest.mark.parametrize("d,qpk,sk,num_splits", [(64, 4, 257, 1), (128, 8, 513, 2), (256, 16, 384, 3)])
@pytest.mark.parametrize("rot_mode", ["none", "qkv"])
def test_warpdrive_mxfp8_decode_matches_oracle(d: int, qpk: int, sk: int, num_splits: int, rot_mode: str) -> None:
    torch.manual_seed(31 + d + qpk)
    b, h_kv = 2, 2
    h_q = h_kv * qpk
    rot = RotationSpec(mode=rot_mode, kind="rht", seed=5)  # type: ignore[arg-type]
    cache = LowPrecisionKVCache(
        batch_size=b,
        max_seqlen=max(512, sk + 128),
        num_kv_heads=h_kv,
        head_dim=d,
        device="cuda",
        rotation=rot,
    )
    k = torch.randn(b, sk, h_kv, d, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(b, sk, h_kv, d, device="cuda", dtype=torch.bfloat16)
    cache.update(k, v)
    q = torch.randn(b, 1, h_q, d, device="cuda", dtype=torch.bfloat16)
    out_wd, lse_wd = mxfp8_decode(
        q,
        cache,
        return_lse=True,
        kernel_options={"backend": "warpdrive", "num_splits": num_splits},
    )
    out_ref, lse_ref = mxfp8_decode(q, cache, return_lse=True, impl="reference")
    _assert_close(
        out_wd,
        out_ref,
        f"warpdrive D={d} qpk={qpk} rot={rot_mode}",
        rel_l2=0.04,
        max_abs=0.12,
        cosine=0.998,
        p99=0.05,
    )
    _assert_close(lse_wd, lse_ref, f"warpdrive lse D={d} qpk={qpk}", rel_l2=0.02, max_abs=0.08, cosine=0.999)


@requires_sm100
def test_warpdrive_mxfp8_decode_checked_build_and_compile_reuse() -> None:
    torch.manual_seed(43)
    cache = LowPrecisionKVCache(batch_size=2, max_seqlen=640, num_kv_heads=2, head_dim=128, device="cuda")
    k = torch.randn(2, 513, 2, 128, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(2, 513, 2, 128, device="cuda", dtype=torch.bfloat16)
    cache.update(k, v)
    q = torch.randn(2, 1, 16, 128, device="cuda", dtype=torch.bfloat16)
    out_chk, _ = _decode_fused(q, cache, num_splits=2, checked=True)
    out_ref = mxfp8_decode(q, cache, impl="reference")
    _assert_close(out_chk, out_ref, "checked warpdrive vs ref", rel_l2=0.04, max_abs=0.12, cosine=0.999)

    # Verify real warpdrive check verdicts (TMA + release fences) and compile reuse
    op = MXFP8DecodeKernel.get_or_build(128, 16, 8, checked=True, q_is_fp32=False)
    checks = op.checks()
    assert checks.channels["k"].tma == checks.channels["v"].tma == "verified", op.describe()
    assert checks.fences["s", "release_fence"] == "covered", op.describe()
    assert checks.fences["o", "release_fence"] == "covered", op.describe()
    _compile_mxfp8_decode.cache_clear()
    for b_i, sk_i, sp_i in [(1, 129, 1), (2, 256, 2), (3, 511, 3)]:
        c_i = LowPrecisionKVCache(batch_size=b_i, max_seqlen=640, num_kv_heads=2, head_dim=128, device="cuda")
        ki = torch.randn(b_i, sk_i, 2, 128, device="cuda", dtype=torch.bfloat16)
        c_i.update(ki, ki)
        qi = torch.randn(b_i, 1, 16, 128, device="cuda", dtype=torch.bfloat16)
        _ = mxfp8_decode(qi, c_i, kernel_options={"backend": "warpdrive", "num_splits": sp_i})
    info = _compile_mxfp8_decode.cache_info()
    assert info.currsize == 1 and info.hits >= 2


@requires_sm100
@pytest.mark.parametrize("head_dim", [64, 128, 256])
def test_warpdrive_decode_checked_boundary_trips(head_dim: int) -> None:
    torch.manual_seed(49 + head_dim)
    cache = LowPrecisionKVCache(batch_size=2, max_seqlen=896, num_kv_heads=1, head_dim=head_dim, device="cuda")
    k = torch.randn(2, 777, 1, head_dim, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(2, 777, 1, head_dim, device="cuda", dtype=torch.bfloat16)
    cache.update(k, v)
    q = torch.randn(2, 1, 8, head_dim, device="cuda", dtype=torch.bfloat16)
    for sl_pair, n_sp in (([0, 1], 2), ([1, 128], 2), ([129, 777], 1)):
        sl = torch.tensor(sl_pair, device="cuda", dtype=torch.int32)
        out_c, lse_c = _decode_fused(q, cache, seqused_k=sl, num_splits=n_sp, checked=True)
        out_r, lse_r = mxfp8_decode(q, cache, seqused_k=sl, return_lse=True, impl="reference")
        for bi, length in enumerate(sl_pair):
            if length == 0:
                assert (out_c[bi] == 0).all() and torch.isneginf(lse_c[bi]).all()
            else:
                _assert_close(
                    out_c[bi],
                    out_r[bi],
                    f"boundary D={head_dim} len={length}",
                    rel_l2=0.05,
                    max_abs=0.15,
                    cosine=0.995,
                )
                assert torch.isfinite(lse_c[bi]).all() and torch.isfinite(lse_r[bi]).all()


@requires_sm100
def test_kv_cache_update_and_warpdrive_decode_cudagraph_capture() -> None:
    torch.manual_seed(54)
    b, h_kv, h_q, d = 2, 2, 16, 128
    cache = LowPrecisionKVCache(batch_size=b, max_seqlen=256, num_kv_heads=h_kv, head_dim=d, device="cuda")
    seqlens_ref = cache.seqlens
    k0 = torch.randn(b, 140, h_kv, d, device="cuda", dtype=torch.bfloat16)
    v0 = torch.randn(b, 140, h_kv, d, device="cuda", dtype=torch.bfloat16)
    cache.update(k0, v0)
    k_step = torch.randn(b, 1, h_kv, d, device="cuda", dtype=torch.bfloat16)
    v_step = torch.randn(b, 1, h_kv, d, device="cuda", dtype=torch.bfloat16)
    q_step = torch.randn(b, 1, h_q, d, device="cuda", dtype=torch.bfloat16)
    _ = mxfp8_decode(q_step, cache)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        cache.update(k_step, v_step)
        out_g = mxfp8_decode(q_step, cache)
    g.replay()
    torch.cuda.synchronize()
    assert int(cache.seqlens[0].item()) == 141
    g.replay()
    torch.cuda.synchronize()
    assert cache.seqlens is seqlens_ref and int(cache.seqlens[0].item()) == 142
    out_ref = mxfp8_decode(q_step, cache, impl="reference")
    _assert_close(
        out_g,
        out_ref,
        "cudagraph decode vs ref",
        rel_l2=0.04,
        max_abs=0.12,
        cosine=0.999,
        p99=0.05,
    )


@requires_sm100
def test_warpdrive_decode_edge_cases_numerics_and_split_kv() -> None:
    # 1. Tiny value scale (2^-90) no underflow + unaligned Q + paged rejection
    paged = LowPrecisionKVCache(batch_size=1, max_seqlen=128, num_kv_heads=1, head_dim=64, device="cuda", page_size=32)
    with pytest.raises(RuntimeError, match="impl='reference'"):
        mxfp8_decode(torch.randn(1, 1, 4, 64, device="cuda", dtype=torch.bfloat16), paged)

    cache = LowPrecisionKVCache(batch_size=1, max_seqlen=128, num_kv_heads=1, head_dim=64, device="cuda")
    k = torch.zeros(1, 32, 1, 64, device="cuda", dtype=torch.float32)
    v = torch.full((1, 32, 1, 64), 2.0**-90, device="cuda", dtype=torch.float32)
    cache.update(k, v)
    q = torch.zeros(1, 1, 4, 64, device="cuda", dtype=torch.float32)
    out = mxfp8_decode(q, cache, kernel_options={"backend": "warpdrive", "num_splits": 1})
    torch.testing.assert_close(out, torch.full_like(out, 2.0**-90), atol=0.0, rtol=1e-2)

    # 2. Ragged tail masks out-of-range NaN V slots (0 * NaN must NOT poison output)
    c_nan_v = LowPrecisionKVCache(batch_size=1, max_seqlen=128, num_kv_heads=1, head_dim=64, device="cuda")
    k2 = torch.zeros(1, 2, 1, 64, device="cuda", dtype=torch.bfloat16)
    v2 = torch.ones(1, 2, 1, 64, device="cuda", dtype=torch.bfloat16)
    v2[0, 1] = float("nan")
    c_nan_v.update(k2, v2, advance_seqlens=False)
    q1 = torch.zeros(1, 1, 1, 64, device="cuda", dtype=torch.bfloat16)
    seq1 = torch.tensor([1], device="cuda", dtype=torch.int32)
    out_v = mxfp8_decode(q1, c_nan_v, seqused_k=seq1, kernel_options={"backend": "warpdrive", "num_splits": 1})
    assert torch.isfinite(out_v).all()
    torch.testing.assert_close(out_v.float(), torch.ones_like(out_v.float()), atol=1e-2, rtol=1e-2)

    # 3. Valid NaN score propagates (NaN, NaN)
    q_nan = torch.zeros(1, 1, 1, 64, device="cuda", dtype=torch.float32)
    q_nan[0, 0, 0, 0] = float("nan")
    c_one = LowPrecisionKVCache(batch_size=1, max_seqlen=128, num_kv_heads=1, head_dim=64, device="cuda")
    c_one.update(
        torch.ones(1, 1, 1, 64, device="cuda", dtype=torch.float32),
        torch.ones(1, 1, 1, 64, device="cuda", dtype=torch.float32),
    )
    o_wd, lse_wd = mxfp8_decode(q_nan, c_one, return_lse=True, kernel_options={"backend": "warpdrive", "num_splits": 1})
    assert torch.isnan(o_wd).all() and torch.isnan(lse_wd).all()

    # 4. Split-KV preserves relative mass (129 huge-negative keys & 2^24 vs 2^24+2 at scale=0.75)
    q_big = torch.full((1, 1, 1, 64), 2.0**50, device="cuda", dtype=torch.float32)
    c_sp = LowPrecisionKVCache(batch_size=1, max_seqlen=256, num_kv_heads=1, head_dim=64, device="cuda")
    k129 = torch.full((1, 129, 1, 64), -(2.0**50), device="cuda", dtype=torch.float32)
    v129 = torch.ones((1, 129, 1, 64), device="cuda", dtype=torch.float32)
    v129[0, 128] = 9.0
    c_sp.update(k129, v129)
    o_sp = mxfp8_decode(q_big, c_sp, kernel_options={"backend": "warpdrive", "num_splits": 2})
    torch.testing.assert_close(o_sp.float(), torch.full_like(o_sp.float(), 137.0 / 129.0), atol=2e-2, rtol=2e-2)

    c_sp2 = LowPrecisionKVCache(batch_size=1, max_seqlen=256, num_kv_heads=1, head_dim=64, device="cuda")
    q_u = torch.ones((1, 1, 1, 64), device="cuda", dtype=torch.float32)
    k_u = torch.zeros((1, 256, 1, 64), device="cuda", dtype=torch.float32)
    k_u[0, :, :, :32] = 2.0**19
    k_u[0, 128:, :, 32] = 2.0
    v_u = torch.zeros((1, 256, 1, 64), device="cuda", dtype=torch.float32)
    v_u[0, :128] = 1.0
    c_sp2.update(k_u, v_u)
    o_sp2 = mxfp8_decode(q_u, c_sp2, softmax_scale=0.75, kernel_options={"backend": "warpdrive", "num_splits": 2})
    expected_w = math.exp(-1.5) / (1.0 + math.exp(-1.5))
    torch.testing.assert_close(o_sp2.float(), torch.full_like(o_sp2.float(), expected_w), atol=1e-2, rtol=1e-2)

    # 5. Opposite-sign overflow (±3*2^126, scale=2^-126) & -inf dot + finite -3*2^126 (scale=1.0)
    q_h = torch.full((1, 1, 1, 64), 2.0**60, device="cuda", dtype=torch.float32)
    k_h = torch.empty((1, 2, 1, 64), device="cuda", dtype=torch.float32)
    k_h[0, 0] = -3.0 * (2.0**60)
    k_h[0, 1] = 3.0 * (2.0**60)
    v_h = torch.empty((1, 2, 1, 64), device="cuda", dtype=torch.float32)
    v_h[0, 0] = 256.0
    v_h[0, 1] = 0.0
    c_h = LowPrecisionKVCache(batch_size=1, max_seqlen=128, num_kv_heads=1, head_dim=64, device="cuda")
    c_h.update(k_h, v_h)
    exp_h = 256.0 * math.exp(-6.0) / (1.0 + math.exp(-6.0))
    o_hw = mxfp8_decode(q_h, c_h, softmax_scale=2.0**-126, kernel_options={"backend": "warpdrive", "num_splits": 1})
    torch.testing.assert_close(o_hw.float(), torch.full_like(o_hw.float(), exp_h), atol=2e-2, rtol=2e-2)

    k_m = torch.empty((1, 2, 1, 64), device="cuda", dtype=torch.float32)
    k_m[0, 0] = -6.0 * (2.0**60)
    k_m[0, 1] = -3.0 * (2.0**60)
    v_m = torch.empty((1, 2, 1, 64), device="cuda", dtype=torch.float32)
    v_m[0, 0] = 2.0
    v_m[0, 1] = 7.0
    c_m = LowPrecisionKVCache(batch_size=1, max_seqlen=128, num_kv_heads=1, head_dim=64, device="cuda")
    c_m.update(k_m, v_m)
    o_mw, lse_mw = mxfp8_decode(
        q_h,
        c_m,
        softmax_scale=1.0,
        return_lse=True,
        kernel_options={"backend": "warpdrive", "num_splits": 1},
    )
    assert torch.isfinite(o_mw).all() and torch.isfinite(lse_mw).all()
    torch.testing.assert_close(o_mw.float(), torch.full_like(o_mw.float(), 7.0), atol=1e-2, rtol=1e-2)

    # 6. Checked cold path (opposite-sign overflow + softmax_scale=0.0 across 1 & 3 splits)
    o_chk_cold, _ = _decode_fused(q_h, c_h, softmax_scale=2.0**-126, num_splits=1, checked=True)
    torch.testing.assert_close(o_chk_cold.float(), torch.full_like(o_chk_cold.float(), exp_h), atol=2e-2, rtol=2e-2)
    for n_sp in (1, 3):
        o_z, lse_z = mxfp8_decode(
            q_h,
            c_h,
            softmax_scale=0.0,
            return_lse=True,
            kernel_options={"backend": "warpdrive", "num_splits": n_sp},
        )
        o_zr, lse_zr = mxfp8_decode(q_h, c_h, softmax_scale=0.0, return_lse=True, impl="reference")
        torch.testing.assert_close(o_z.float(), o_zr.float(), atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(lse_z, lse_zr, atol=1e-3, rtol=1e-3)

    # 7. Direct combine_splits: opposite-sign ±3e38 split maxima + 40-split loop branch
    from attn_gym.lowp.api import _combine_splits_op
    from attn_gym.lowp.impl.split_combine import combine_splits

    o_p = torch.zeros((1, 1, 2, 1, 64), device="cuda", dtype=torch.float32)
    o_p[0, 0, 0] = 256.0
    o_p[0, 0, 1] = 0.0
    m_p = torch.tensor([[[[-3.0 * (2.0**126)], [3.0 * (2.0**126)]]]], device="cuda", dtype=torch.float32)
    l_p = torch.ones((1, 1, 2, 1), device="cuda", dtype=torch.float32)
    o_cb, lse_cb = combine_splits(o_p, m_p, l_p, torch.float32, softmax_scale=2.0**-126)
    torch.testing.assert_close(o_cb.float(), torch.full_like(o_cb.float(), exp_h), atol=1e-3, rtol=1e-3)
    assert torch.isfinite(lse_cb).all()
    o_40 = torch.ones((1, 1, 40, 1, 64), device="cuda", dtype=torch.float32)
    m_40 = torch.zeros((1, 1, 40, 1), device="cuda", dtype=torch.float32)
    l_40 = torch.ones((1, 1, 40, 1), device="cuda", dtype=torch.float32)
    o_cb40, lse_cb40 = combine_splits(o_40, m_40, l_40, torch.bfloat16, softmax_scale=0.0)
    torch.testing.assert_close(o_cb40.float(), torch.ones_like(o_cb40.float()), atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(lse_cb40, torch.full_like(lse_cb40, math.log(40.0)), atol=1e-3, rtol=1e-3)

    # 8. opcheck & fullgraph torch.compile on warpdrive decode + combine_splits custom ops
    from attn_gym.lowp.api import _warpdrive_mxfp8_decode_op

    torch.library.opcheck(
        _combine_splits_op,
        (o_p, m_p, l_p, torch.bfloat16, 2.0**-126),
        test_utils=("test_schema", "test_faketensor", "test_aot_dispatch_dynamic"),
    )
    q_g = torch.randn((1, 1, 4, 64), device="cuda", dtype=torch.bfloat16)
    torch.library.opcheck(
        _warpdrive_mxfp8_decode_op,
        (
            q_g,
            cache.k_data,
            cache.v_data,
            cache.k_scale,
            cache.v_scale,
            cache.seqlens,
            64**-0.5,
            2,
            "ceil",
        ),
        test_utils=("test_faketensor", "test_aot_dispatch_dynamic"),
    )
    q_comp = torch.randn((1, 1, 4, 64), device="cuda", dtype=torch.bfloat16)
    fn_dec = torch.compile(lambda qt: mxfp8_decode(qt, cache), fullgraph=True)
    torch.testing.assert_close(fn_dec(q_comp), mxfp8_decode(q_comp, cache), atol=0.0, rtol=0.0)

    # 9. Float32 overflow softmax_scale rejected
    with pytest.raises(ValueError, match="float32"):
        mxfp8_decode(q_comp, cache, softmax_scale=1e39, impl="reference")


@requires_sm100
def test_warpdrive_decode_ue8m0_nan_and_scale_overflow():
    """UE8M0 scale byte 255 -> NaN output with finite LSE; softmax_scale*log2(e) overflow rejected."""
    device = torch.device("cuda")
    cache = LowPrecisionKVCache(
        batch_size=1,
        max_seqlen=128,
        num_kv_heads=1,
        head_dim=64,
        device=device,
        v_layout="per_token",
    )
    k = torch.zeros(1, 1, 1, 64, device=device, dtype=torch.bfloat16)
    v = torch.ones(1, 1, 1, 64, device=device, dtype=torch.bfloat16)
    cache.update(k, v)
    q = torch.zeros(1, 1, 1, 64, device=device, dtype=torch.bfloat16)

    # Scale > float32_max / log2(e) must be rejected cleanly
    with pytest.raises(ValueError, match="softmax_scale"):
        mxfp8_decode(q, cache, softmax_scale=3e38)

    # Reserved UE8M0 byte 255 -> NaN output (not +inf) with finite LSE, matching reference
    cache.v_scale.view(torch.uint8)[0, 0, 0] = 255
    o_wd, lse_wd = mxfp8_decode(q, cache, return_lse=True)
    o_ref, lse_ref = mxfp8_decode(q, cache, return_lse=True, impl="reference")
    assert torch.isnan(o_wd).all() and torch.isnan(o_ref).all()
    assert torch.isfinite(lse_wd).all() and torch.isfinite(lse_ref).all()
    torch.testing.assert_close(lse_wd, lse_ref, atol=1e-3, rtol=1e-3)


def test_decode_kernel_options_contract_and_raw_op_validation():
    """Shared public decode contract, eager op registration, meta fake, and dtype/device validation."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    from attn_gym.lowp.api import _combine_splits_op, _warpdrive_mxfp8_decode_op

    # Both ops are eagerly registered via attn_gym.lowp without importing CUDA backends.
    assert hasattr(torch.ops.attn_gym, "lowp_warpdrive_mxfp8_decode")
    assert hasattr(torch.ops.attn_gym, "lowp_combine_splits")

    cache = LowPrecisionKVCache(batch_size=2, max_seqlen=128, num_kv_heads=1, head_dim=64, device="cpu")
    q = torch.randn(2, 1, 1, 64, dtype=torch.bfloat16)
    with pytest.raises(TypeError, match="num_splits"):
        mxfp8_decode(q, cache, impl="reference", kernel_options={"num_splits": True})  # type: ignore[typeddict-item]
    # Reference decode enforces the same public shape/batch/dtype contract as fused decode.
    with pytest.raises(ValueError, match="batch size"):
        mxfp8_decode(torch.randn(1, 1, 1, 64, dtype=torch.bfloat16), cache, impl="reference")
    with pytest.raises(ValueError, match="q shape"):
        mxfp8_decode(torch.randn(2, 2, 1, 64, dtype=torch.bfloat16), cache, impl="reference")
    with pytest.raises(TypeError, match="bfloat16, float16, or float32"):
        mxfp8_decode(torch.zeros(2, 1, 1, 64, dtype=torch.int32), cache, impl="reference")
    # Fused decode rejects autograd cleanly.
    with pytest.raises(NotImplementedError, match="autograd"):
        mxfp8_decode(torch.randn(2, 1, 1, 64, dtype=torch.bfloat16, requires_grad=True), cache, impl="fused")

    # Fake validation on meta device works at capacity 512 with auto num_splits=0 and rejects bad dtypes.
    with FakeTensorMode():
        qm = torch.empty((1, 1, 4, 64), dtype=torch.bfloat16, device="meta")
        km = torch.empty((1, 512, 1, 64), dtype=torch.float8_e4m3fn, device="meta")
        ksm = torch.empty((1, 512, 1, 2), dtype=torch.float8_e8m0fnu, device="meta")
        vsm = torch.empty((1, 512, 1), dtype=torch.float8_e8m0fnu, device="meta")
        slm = torch.empty((1,), dtype=torch.int32, device="meta")
        op_m, mp_m, lp_m = _warpdrive_mxfp8_decode_op(qm, km, km, ksm, vsm, slm, 0.125, 0, "ceil")
        assert op_m.shape == (1, 1, 1, 4, 64) and mp_m.shape == (1, 1, 1, 4) and lp_m.shape == (1, 1, 1, 4)
        with pytest.raises(TypeError, match="bfloat16 or float32"):
            _warpdrive_mxfp8_decode_op(qm.to(torch.int32), km, km, ksm, vsm, slm, 0.125, 1, "ceil")
        with pytest.raises(TypeError, match="float8_e4m3fn"):
            _warpdrive_mxfp8_decode_op(qm, km.to(torch.float32), km, ksm, vsm, slm, 0.125, 1, "ceil")
        bad_o = torch.empty((1, 1, 2, 1, 96), dtype=torch.float32)
        bad_m = torch.empty((1, 1, 2, 1), dtype=torch.float32)
        with pytest.raises(ValueError, match="head_dim"):
            _combine_splits_op(bad_o, bad_m, bad_m, torch.bfloat16, 0.125)
        with pytest.raises(TypeError, match="float32 partials"):
            _combine_splits_op(torch.empty((1, 1, 2, 1, 64), dtype=torch.int32), bad_m, bad_m, torch.bfloat16, 0.125)
        with pytest.raises(TypeError, match="out_dtype"):
            _combine_splits_op(torch.empty((1, 1, 2, 1, 64), dtype=torch.float32), bad_m, bad_m, torch.int32, 0.125)
