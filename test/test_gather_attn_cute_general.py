# Copyright (c) 2025 Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Public gather_attn tests for the native warpdrive general CuTe forward + backward path."""

from __future__ import annotations

import pytest
import torch

from attn_gym.sparse.gather_attn import gather_attn
from attn_gym.sparse.gather_attn.impl.ops import _gather_attn_bwd_op, _gather_attn_fwd_op
from attn_gym.types import AuxRequest, Impl

pytest.importorskip("cutlass.cute")
pytestmark = pytest.mark.usefixtures("requires_blackwell")


def _assert_close_rms(
    actual: torch.Tensor, ref: torch.Tensor, *, atol: float = 2e-2, rtol: float = 2e-2, rms_tol: float = 1e-2
):
    torch.testing.assert_close(actual.float(), ref.float(), atol=atol, rtol=rtol)
    err = (actual.float() - ref.float()).pow(2).mean().sqrt().item()
    norm = ref.float().pow(2).mean().sqrt().item()
    assert err <= rms_tol * max(norm, 1e-4), f"rel RMS {err / max(norm, 1e-4):.4e} > {rms_tol}"


def _make_general_case(
    *,
    batch: int = 1,
    sq: int = 32,
    sk: int = 64,
    heads: int = 16,
    kv_heads: int = 4,
    head_dim: int = 128,
    head_dim_v: int = 128,
    rope_dim: int = 0,
    topk: int = 16,
    window: int = 0,
    separate_v: bool = True,
    with_sink: bool = False,
    packed: bool = False,
    seed: int = 2026,
):
    g = torch.Generator(device="cuda").manual_seed(seed)

    def rand(*shape):
        return (torch.randn(*shape, device="cuda", dtype=torch.bfloat16, generator=g) * 0.25).requires_grad_(True)

    q = rand(batch, heads, sq, head_dim)
    sk_t = rand(batch, kv_heads, sk, head_dim)
    lk_t = rand(batch, kv_heads, sq, head_dim) if window > 0 else None
    sv_t = rand(batch, kv_heads, sk, head_dim_v) if separate_v else None
    lv_t = rand(batch, kv_heads, sq, head_dim_v) if (separate_v and window > 0) else None
    qr_t = rand(batch, heads, sq, rope_dim) if rope_dim > 0 else None
    skr_t = rand(batch, kv_heads, sk, rope_dim) if rope_dim > 0 else None
    lkr_t = rand(batch, kv_heads, sq, rope_dim) if (rope_dim > 0 and window > 0) else None
    sink = (
        (torch.randn(heads, device="cuda", dtype=torch.float32, generator=g) * 0.25).requires_grad_(True)
        if with_sink
        else None
    )

    cu_q = cu_k = None
    if packed:
        assert batch == 1
        cu_q = torch.tensor([0, sq // 2, sq], device="cuda", dtype=torch.int32)
        cu_k = torch.tensor([0, sk // 2, sk], device="cuda", dtype=torch.int32)
        idx = torch.randint(0, sk // 2, (batch, sq, topk), device="cuda", dtype=torch.int32, generator=g)
    else:
        idx = torch.randint(0, sk, (batch, sq, topk), device="cuda", dtype=torch.int32, generator=g)
    if topk >= 3:
        idx[..., 1] = idx[..., 0]  # duplicate
        idx[:, ::4, -1] = -1  # invalid padding
        idx[:, ::5, -2] = sk + 7  # out-of-range
    scale = (head_dim + rope_dim) ** -0.5

    q_in = (q, qr_t) if rope_dim > 0 else q
    lk_in = ((lk_t, lkr_t) if rope_dim > 0 else lk_t) if lk_t is not None else None
    sk_in = (sk_t, skr_t) if rope_dim > 0 else sk_t
    leaves = [t for t in (q, sk_t, lk_t, sv_t, lv_t, qr_t, skr_t, lkr_t, sink) if t is not None]
    return {
        "q_in": q_in,
        "lk_in": lk_in,
        "sk_in": sk_in,
        "idx": idx,
        "sink": sink,
        "cu_q": cu_q,
        "cu_k": cu_k,
        "window": window,
        "scale": scale,
        "lv_t": lv_t,
        "sv_t": sv_t,
        "leaves": leaves,
        "raw": (q, sk_t, lk_t, sv_t, lv_t, qr_t, skr_t, lkr_t),
    }


def _run_gather(case, *, impl=Impl.FUSED, backend="cute", grad_out=None):
    out, aux = gather_attn(
        case["q_in"],
        case["lk_in"],
        case["sk_in"],
        case["idx"],
        case["sink"],
        sliding_window_size=case["window"],
        cu_seqlens=case["cu_q"],
        cu_seqlens_k=case["cu_k"],
        impl=impl,
        kernel_options=None if (impl is Impl.REFERENCE or backend is None) else {"backend": backend},
        scale=case["scale"],
        return_aux=AuxRequest(lse=True),
        local_v=case["lv_t"],
        sparse_v=case["sv_t"],
    )
    grads = None
    if grad_out is not None:
        grads = torch.autograd.grad(out, case["leaves"], grad_out)
    return out, aux.lse, grads


def _run_reference_fp64(case, *, grad_out=None):
    """Run the reference path in float64 from detached BF16 inputs to avoid BF16 reference noise."""
    q, sk, lk, sv, lv, qr, skr, lkr = [
        None if t is None else t.detach().double().requires_grad_(True) for t in case["raw"]
    ]
    sink = None if case["sink"] is None else case["sink"].detach().double().requires_grad_(True)
    q_in = (q, qr) if qr is not None else q
    lk_in = ((lk, lkr) if lkr is not None else lk) if lk is not None else None
    sk_in = (sk, skr) if skr is not None else sk
    leaves = [t for t in (q, sk, lk, sv, lv, qr, skr, lkr, sink) if t is not None]
    out, aux = gather_attn(
        q_in,
        lk_in,
        sk_in,
        case["idx"],
        sink,
        sliding_window_size=case["window"],
        cu_seqlens=case["cu_q"],
        cu_seqlens_k=case["cu_k"],
        impl=Impl.REFERENCE,
        scale=case["scale"],
        return_aux=AuxRequest(lse=True),
        local_v=lv,
        sparse_v=sv,
    )
    grads = None
    if grad_out is not None:
        grads = torch.autograd.grad(out, leaves, grad_out.detach().double())
    return out, aux.lse, grads


@pytest.mark.parametrize(
    "cfg",
    [
        pytest.param(
            {"heads": 64, "kv_heads": 1, "head_dim": 128, "head_dim_v": 128, "separate_v": False, "window": 0},
            id="mqa_d128_kv",
        ),
        pytest.param(
            {"heads": 64, "kv_heads": 1, "head_dim": 256, "head_dim_v": 256, "separate_v": False, "window": 8},
            id="mqa_d256_w8",
        ),
        pytest.param(
            {
                "heads": 32,
                "kv_heads": 8,
                "head_dim": 128,
                "head_dim_v": 128,
                "separate_v": True,
                "window": 16,
                "with_sink": True,
            },
            id="gqa_32_8_d128_w16",
        ),
        pytest.param(
            {
                "heads": 64,
                "kv_heads": 1,
                "head_dim": 192,
                "head_dim_v": 128,
                "separate_v": True,
                "window": 0,
                "with_sink": True,
            },
            id="unabsorbed_192_128_w0",
        ),
        pytest.param(
            {
                "heads": 16,
                "kv_heads": 4,
                "head_dim": 192,
                "head_dim_v": 128,
                "rope_dim": 64,
                "separate_v": True,
                "window": 8,
                "with_sink": True,
                "packed": True,
            },
            id="packed_gqa_192_128_r64_w8",
        ),
        pytest.param(
            {
                "batch": 2,
                "heads": 16,
                "kv_heads": 4,
                "head_dim": 128,
                "head_dim_v": 64,
                "rope_dim": 128,
                "separate_v": True,
                "window": 0,
            },
            id="batched_gqa_128_64_r128_w0",
        ),
    ],
)
def test_general_cute_matches_reference_fwd_bwd(cfg):
    """Public gather_attn with backend='cute' matches FP32 reference across MQA/GQA, unequal D/V, RoPE, varlen."""
    case = _make_general_case(**cfg)
    grad_out = torch.randn(case["raw"][0].shape[:-1] + (cfg["head_dim_v"],), device="cuda", dtype=torch.bfloat16) * 0.25

    out, lse, grads = _run_gather(case, impl=Impl.FUSED, backend="cute", grad_out=grad_out)

    ref_out, ref_lse, ref_grads = _run_reference_fp64(case, grad_out=grad_out)

    _assert_close_rms(out, ref_out, atol=2e-2, rtol=2e-2, rms_tol=5e-3)
    torch.testing.assert_close(lse.float(), ref_lse.float(), atol=2e-2, rtol=2e-2)
    for g, rg in zip(grads, ref_grads, strict=True):
        _assert_close_rms(g, rg, atol=3e-2, rtol=3e-2, rms_tol=1e-2)


@pytest.mark.parametrize(
    "cfg",
    [
        pytest.param(
            {"heads": 16, "kv_heads": 1, "head_dim": 192, "head_dim_v": 128, "separate_v": True, "window": 0},
            id="auto_unequal_192_128",
        ),
        pytest.param(
            {
                "heads": 16,
                "kv_heads": 4,
                "head_dim": 128,
                "head_dim_v": 128,
                "rope_dim": 64,
                "separate_v": False,
                "window": 8,
            },
            id="auto_paired_gqa",
        ),
        pytest.param(
            {
                "heads": 16,
                "kv_heads": 4,
                "head_dim": 128,
                "head_dim_v": 64,
                "rope_dim": 64,
                "separate_v": True,
                "window": 8,
            },
            id="auto_paired_separate_v",
        ),
        pytest.param(
            {
                "heads": 16,
                "kv_heads": 1,
                "head_dim": 192,
                "head_dim_v": 192,
                "rope_dim": 64,
                "separate_v": False,
                "window": 8,
            },
            id="auto_paired_shared_d192_r64",
        ),
        pytest.param(
            {
                "heads": 16,
                "kv_heads": 1,
                "head_dim": 256,
                "head_dim_v": 256,
                "rope_dim": 64,
                "separate_v": False,
                "window": 0,
            },
            id="auto_paired_shared_d256_r64",
        ),
        pytest.param(
            {
                "heads": 32,
                "kv_heads": 1,
                "head_dim": 256,
                "head_dim_v": 256,
                "rope_dim": 0,
                "separate_v": False,
                "window": 8,
            },
            id="auto_bare_shared_mqa_d256",
        ),
    ],
)
def test_general_cute_auto_routes_triton_unsupported_shapes(cfg):
    """backend=None auto-selects CuTe general path for unequal D!=V and paired GQA/separate-V/wide-D shapes."""
    case = _make_general_case(**cfg)
    grad_out = torch.randn(case["raw"][0].shape[:-1] + (cfg["head_dim_v"],), device="cuda", dtype=torch.bfloat16) * 0.25
    out, lse, grads = _run_gather(case, impl=Impl.FUSED, backend=None, grad_out=grad_out)
    ref_out, ref_lse, ref_grads = _run_reference_fp64(case, grad_out=grad_out)
    _assert_close_rms(out, ref_out, atol=2e-2, rtol=2e-2, rms_tol=5e-3)
    torch.testing.assert_close(lse.float(), ref_lse.float(), atol=2e-2, rtol=2e-2)
    for g, rg in zip(grads, ref_grads, strict=True):
        _assert_close_rms(g, rg, atol=3e-2, rtol=3e-2, rms_tol=1e-2)


def test_general_cute_large_batch_deterministic_backward(deterministic_algorithms):
    """B=65536 BF16 shared-KV D=192 auto-promotes to CuTe and splits batches for grid.z <= 65535."""
    batch = 65536
    query = torch.zeros(batch, 1, 1, 192, device="cuda", dtype=torch.bfloat16)
    kv = torch.ones_like(query, requires_grad=True)
    indices = torch.zeros(batch, 1, 1, device="cuda", dtype=torch.int32)
    sink = query.new_zeros(1, requires_grad=True)
    actual = gather_attn(query, None, kv, indices, sink, sliding_window_size=0)
    torch.testing.assert_close(actual, 0.5 * kv, atol=1e-2, rtol=1e-2)
    grad_out = torch.ones_like(actual)
    grad_out[0] = -65535.0
    actual.backward(grad_out)
    assert kv.grad is not None and torch.isfinite(kv.grad).all()
    assert sink.grad is not None and torch.isfinite(sink.grad).all()


def test_general_cute_determinism(deterministic_algorithms):
    """Bitwise deterministic repeats for general CuTe fwd + bwd under deterministic_algorithms."""
    case = _make_general_case(heads=16, kv_heads=4, head_dim=192, head_dim_v=128, rope_dim=64, window=8, with_sink=True)
    grad_out = torch.randn(1, 16, 32, 128, device="cuda", dtype=torch.bfloat16) * 0.25
    out1, lse1, grads1 = _run_gather(case, backend="cute", grad_out=grad_out)
    out2, lse2, grads2 = _run_gather(case, backend="cute", grad_out=grad_out)
    assert torch.equal(out1, out2)
    assert torch.equal(lse1, lse2)
    for g1, g2 in zip(grads1, grads2, strict=True):
        assert torch.equal(g1, g2)


@pytest.mark.parametrize(
    "query_value, scale",
    [(8192, 1.0), (-8192, 1.0), (12288, 0.1)],
    ids=["pos_2p26", "neg_2p26", "non_binary_scale"],
)
def test_general_cute_extreme_tied_logits_with_sink(query_value, scale):
    """Public general CuTe fwd+bwd preserves exact centered weights at +/-2**26 and non-binary scale ties."""
    q = torch.zeros((1, 8, 4, 128), device="cuda", dtype=torch.bfloat16)
    k = torch.zeros((1, 2, 4, 128), device="cuda", dtype=torch.bfloat16)
    v = torch.zeros((1, 2, 4, 128), device="cuda", dtype=torch.bfloat16)
    q[..., 0] = query_value
    k[..., 0] = 8192
    v[..., 1] = v.new_tensor([0, 1, 3, 0])
    q.requires_grad_(True)
    k.requires_grad_(True)
    v.requires_grad_(True)
    # Exact FP32 rounded scaled center matches mul.rn.f32; tests both +/-2**26 and non-binary 0.1f FFMA sensitivity.
    raw_score = torch.tensor(float(query_value * 8192), device="cuda", dtype=torch.float32)
    sink = (raw_score * torch.tensor(scale, device="cuda", dtype=torch.float32)).expand(8).clone().requires_grad_(True)
    idx = torch.tensor([[[0, 1, 2, -1]] * 4], device="cuda", dtype=torch.int32)
    dout = torch.zeros((1, 8, 4, 128), device="cuda", dtype=torch.bfloat16)
    dout[..., 1] = 1.0

    out = gather_attn(
        q, None, k, idx, sink, sparse_v=v, sliding_window_size=0, scale=scale, kernel_options={"backend": "cute"}
    )
    dq, dk, dv, dsink = torch.autograd.grad(out, (q, k, v, sink), dout)

    # Exact FP32 tie: P = [1/4, 1/4, 1/4], sink prob = 1/4, out[..., 1] = (0+1+3)/4 = 1.0.
    # Across 4 query tokens x 4 heads per KV group = 16 occurrences per key: dv[..., 1] = 16 * 1/4 = 4.0;
    # across 4 query tokens per head: dsink = 4 * (-1/4) = -1.0.
    expected_out = torch.zeros_like(out)
    expected_out[..., 1] = 1.0
    expected_dv = torch.zeros_like(v)
    expected_dv[:, :, :3, 1] = 4.0
    expected_dsink = torch.full_like(sink, -1.0)
    ds = q.new_tensor(scale / 4).float()
    expected_dq = torch.zeros_like(q)
    expected_dq[..., 0] = 8192 * ds
    expected_dk = torch.zeros_like(k)
    expected_dk[..., 0] = k.new_tensor([-16, 0, 32, 0]) * (query_value * ds)

    torch.testing.assert_close(out, expected_out, atol=0, rtol=0)
    torch.testing.assert_close(dv, expected_dv, atol=0, rtol=0)
    torch.testing.assert_close(dsink, expected_dsink, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(dq, expected_dq, atol=0, rtol=0)
    torch.testing.assert_close(dk, expected_dk, atol=0, rtol=0)


def test_general_cute_multiblock_rising_max_fwd_bwd():
    """Multi-block (>128 selected keys) centered rescaling matches FP64 reference when later blocks dominate."""
    case = _make_general_case(
        sq=16,
        sk=256,
        heads=16,
        kv_heads=4,
        head_dim=192,
        head_dim_v=128,
        rope_dim=64,
        topk=200,
        window=0,
        with_sink=True,
    )
    _, sk, _, _, _, _, skr, _ = case["raw"]
    # Boost second-block keys so online softmax rescales across the 128-entry block boundary.
    with torch.no_grad():
        sk[:, :, 160:, :] *= 3.0
        skr[:, :, 160:, :] *= 3.0
    case["idx"] = torch.arange(200, device="cuda", dtype=torch.int32).view(1, 1, 200).expand(1, 16, 200).contiguous()
    grad_out = torch.randn(1, 16, 16, 128, device="cuda", dtype=torch.bfloat16) * 0.25

    out, lse, grads = _run_gather(case, impl=Impl.FUSED, backend="cute", grad_out=grad_out)
    ref_out, ref_lse, ref_grads = _run_reference_fp64(case, grad_out=grad_out)
    _assert_close_rms(out, ref_out, atol=2e-2, rtol=2e-2, rms_tol=5e-3)
    torch.testing.assert_close(lse.float(), ref_lse.float(), atol=2e-2, rtol=2e-2)
    for g, rg in zip(grads, ref_grads, strict=True):
        _assert_close_rms(g, rg, atol=3e-2, rtol=3e-2, rms_tol=1e-2)


def test_general_cute_auto_routes_triton_window_and_stride_limits():
    """backend=None auto-routes Triton-unsupported grouped W>2048 and non-unit KV strides to CuTe general."""
    # 1. Bare grouped with non-unit KV inner stride (stride(-1) == 2)
    q = torch.randn(1, 8, 16, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k_raw = torch.randn(1, 2, 32, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k_s2 = k_raw[..., ::2]
    assert k_s2.stride(-1) == 2
    idx = torch.randint(0, 32, (1, 16, 16), device="cuda", dtype=torch.int32)
    dout = torch.randn_like(q) * 0.25
    out = gather_attn(q, None, k_s2, idx, sliding_window_size=0)
    dq, dk_raw = torch.autograd.grad(out, (q, k_raw), dout)
    qf, kf = q.detach().double().requires_grad_(True), k_raw.detach().double().requires_grad_(True)
    ref_out = gather_attn(qf, None, kf[..., ::2], idx, sliding_window_size=0, impl=Impl.REFERENCE)
    ref_dq, ref_dk = torch.autograd.grad(ref_out, (qf, kf), dout.double())
    _assert_close_rms(out, ref_out, atol=2e-2, rtol=2e-2, rms_tol=5e-3)
    _assert_close_rms(dq, ref_dq, atol=3e-2, rtol=3e-2, rms_tol=1e-2)
    _assert_close_rms(dk_raw, ref_dk, atol=3e-2, rtol=3e-2, rms_tol=1e-2)

    # 2. Paired shared MQA with non-unit latent KV inner stride (stride(-1) == 2)
    qm = torch.randn(1, 8, 16, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    qrm = torch.randn(1, 8, 16, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    km_raw = torch.randn(1, 1, 32, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    krm = torch.randn(1, 1, 32, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    scale_m = 192**-0.5
    out_m = gather_attn((qm, qrm), None, (km_raw[..., ::2], krm), idx, sliding_window_size=0, scale=scale_m)
    dqm, dqrm, dkm, dkrm = torch.autograd.grad(out_m, (qm, qrm, km_raw, krm), dout)
    qmf, qrmf, kmf, krmf = [t.detach().double().requires_grad_(True) for t in (qm, qrm, km_raw, krm)]
    ref_m = gather_attn(
        (qmf, qrmf), None, (kmf[..., ::2], krmf), idx, sliding_window_size=0, scale=scale_m, impl=Impl.REFERENCE
    )
    ref_gm = torch.autograd.grad(ref_m, (qmf, qrmf, kmf, krmf), dout.double())
    _assert_close_rms(out_m, ref_m, atol=2e-2, rtol=2e-2, rms_tol=5e-3)
    for g, rg in zip((dqm, dqrm, dkm, dkrm), ref_gm, strict=True):
        _assert_close_rms(g, rg, atol=3e-2, rtol=3e-2, rms_tol=1e-2)

    # 3. Bare grouped with W=2049 (> Triton's 2048 window cap)
    qw = torch.randn(1, 8, 16, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    kw = torch.randn(1, 2, 16, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    out_w = gather_attn(qw, kw, kw, idx[:, :, :8], sliding_window_size=2049)
    dqw, dkw = torch.autograd.grad(out_w, (qw, kw), dout)
    qwf, kwf = qw.detach().double().requires_grad_(True), kw.detach().double().requires_grad_(True)
    ref_w = gather_attn(qwf, kwf, kwf, idx[:, :, :8], sliding_window_size=2049, impl=Impl.REFERENCE)
    ref_dqw, ref_dkw = torch.autograd.grad(ref_w, (qwf, kwf), dout.double())
    _assert_close_rms(out_w, ref_w, atol=2e-2, rtol=2e-2, rms_tol=5e-3)
    _assert_close_rms(dqw, ref_dqw, atol=3e-2, rtol=3e-2, rms_tol=1e-2)
    _assert_close_rms(dkw, ref_dkw, atol=3e-2, rtol=3e-2, rms_tol=1e-2)


def test_general_cute_empty_zero_work_and_alias():
    """Zero work (including non-64-aligned D), empty sparse pool, singleton LSE strides, and alias handling."""

    # 1. Zero work (W=0, K=0) honors trivial empty-work contract across auto, triton, and cute
    q96 = torch.randn(1, 8, 16, 96, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k96 = torch.randn(1, 2, 32, 96, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    idx0_96 = torch.empty(1, 16, 0, device="cuda", dtype=torch.int32)
    idx0_96_routed = torch.empty(1, 2, 16, 0, device="cuda", dtype=torch.int32)
    q16 = q96.half().detach().requires_grad_(True)
    k16 = k96.half().detach().requires_grad_(True)
    for opts in (None, {"backend": "cute"}, {"backend": "triton"}):
        for idx_empty in (idx0_96, idx0_96_routed):
            out0_96 = gather_attn(q96, None, k96, idx_empty, sliding_window_size=0, kernel_options=opts)
            assert out0_96.shape == (1, 8, 16, 96) and (out0_96 == 0).all()
            out0_16 = gather_attn(q16, None, k16, idx_empty, sliding_window_size=0, kernel_options=opts)
            assert out0_16.shape == (1, 8, 16, 96) and (out0_16 == 0).all()

    # 2. Zero work (W=0, K=0) with unequal V=128 vs D=192 and paired GQA across auto/triton/cute
    q = torch.randn(1, 8, 16, 192, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(1, 2, 32, 192, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(1, 2, 32, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    qr = torch.randn(1, 8, 16, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    kr = torch.randn(1, 2, 32, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    idx0 = torch.empty(1, 16, 0, device="cuda", dtype=torch.int32)
    for opts in (None, {"backend": "cute"}, {"backend": "triton"}):
        out0 = gather_attn(
            (q, qr), None, (k, kr), idx0, sparse_v=v, sliding_window_size=0, scale=256**-0.5, kernel_options=opts
        )
        assert out0.shape == (1, 8, 16, 128) and (out0 == 0).all()
        grads0 = torch.autograd.grad(out0, (q, qr, k, kr, v), torch.ones_like(out0))
        assert all((g == 0).all() for g in grads0)

    # 3. Empty sparse pool (Sk=0, W=0, K=16) with unequal V
    k_empty = torch.empty(1, 2, 0, 192, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    v_empty = torch.empty(1, 2, 0, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    idx16 = torch.zeros(1, 16, 16, device="cuda", dtype=torch.int32)
    out_e = gather_attn(
        q, None, k_empty, idx16, sparse_v=v_empty, sliding_window_size=0, kernel_options={"backend": "cute"}
    )
    assert out_e.shape == (1, 8, 16, 128) and (out_e == 0).all()
    dq_e, dk_e, dv_e = torch.autograd.grad(out_e, (q, k_empty, v_empty), torch.ones_like(out_e))
    assert (dq_e == 0).all() and dk_e.shape == k_empty.shape and dv_e.shape == v_empty.shape

    # 4. Alias local_kv is sparse_kv, local_v is sparse_v with W > 0
    k_s = torch.randn(1, 4, 32, 192, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    v_s = torch.randn(1, 4, 32, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    q_s = torch.randn(1, 16, 32, 192, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    idx_s = torch.randint(0, 32, (1, 32, 16), device="cuda", dtype=torch.int32)
    dout_s = torch.randn(1, 16, 32, 128, device="cuda", dtype=torch.bfloat16) * 0.25
    out_a = gather_attn(
        q_s, k_s, k_s, idx_s, local_v=v_s, sparse_v=v_s, sliding_window_size=8, kernel_options={"backend": "cute"}
    )
    dq_a, dk_a, dv_a = torch.autograd.grad(out_a, (q_s, k_s, v_s), dout_s)
    out_r = gather_attn(q_s, k_s, k_s, idx_s, local_v=v_s, sparse_v=v_s, sliding_window_size=8, impl=Impl.REFERENCE)
    dq_r, dk_r, dv_r = torch.autograd.grad(out_r, (q_s, k_s, v_s), dout_s)
    _assert_close_rms(out_a, out_r)
    for g, rg in zip((dq_a, dk_a, dv_a), (dq_r, dk_r, dv_r), strict=True):
        _assert_close_rms(g, rg, atol=3e-2, rtol=3e-2, rms_tol=1e-2)

    # 5. Singleton H=1 and T=1 preserve canonical contiguous LSE strides (matching fake tensor)
    for h_s, t_s in ((1, 8), (8, 1)):
        qs = torch.randn(2, h_s, t_s, 128, device="cuda", dtype=torch.bfloat16)
        ks = torch.randn(2, 1, 16, 128, device="cuda", dtype=torch.bfloat16)
        vs = torch.randn(2, 1, 16, 64, device="cuda", dtype=torch.bfloat16)
        idxs = torch.randint(0, 16, (2, t_s, 8), device="cuda", dtype=torch.int32)
        _, aux_s = gather_attn(
            qs,
            None,
            ks,
            idxs,
            sparse_v=vs,
            sliding_window_size=0,
            return_aux=AuxRequest(lse=True),
            kernel_options={"backend": "cute"},
        )
        assert aux_s.lse.stride() == (h_s * t_s, t_s, 1), f"unexpected LSE stride {aux_s.lse.stride()} for {(h_s, t_s)}"


@pytest.mark.parametrize("permuted", [False, True], ids=["compact", "permuted"])
@pytest.mark.parametrize("unequal_paired", [False, True], ids=["gqa_d128", "unequal_192_128_r64"])
def test_general_cute_opcheck(permuted, unequal_paired):
    """torch.library.opcheck passes for fwd + bwd on compact and dense-permuted layouts."""
    cfg = (
        {"heads": 16, "kv_heads": 4, "head_dim": 192, "head_dim_v": 128, "rope_dim": 64, "window": 8, "with_sink": True}
        if unequal_paired
        else {
            "heads": 16,
            "kv_heads": 4,
            "head_dim": 128,
            "head_dim_v": 128,
            "rope_dim": 0,
            "window": 0,
            "with_sink": False,
        }
    )
    case = _make_general_case(sq=16, sk=32, topk=16, **cfg)
    q, sk, lk, sv, lv, qr, skr, lkr = [None if t is None else t.detach() for t in case["raw"]]

    def _maybe_perm(t):
        if t is None or not permuted:
            return t
        return t.movedim(1, -1).contiguous().movedim(-1, 1)

    q, sk, lk, sv, lv, qr, skr, lkr = map(_maybe_perm, (q, sk, lk, sv, lv, qr, skr, lkr))
    sink = None if case["sink"] is None else case["sink"].detach()
    idx = case["idx"]
    share_kv = cfg["kv_heads"] == 1
    common = (q, sk, lk, idx, sink, None, None, cfg["window"], share_kv, case["scale"])
    extras = (qr, skr, lkr, sv, lv)

    for needs_backward in (False, True):
        torch.library.opcheck(
            _gather_attn_fwd_op,
            (*common, needs_backward, "cute", True, *extras),
            {"autotune": False, "batch_invariant": False},
        )
    out, lse, state = _gather_attn_fwd_op(*common, True, "cute", True, *extras, autotune=False, batch_invariant=False)
    grad_out = torch.randn_like(out)
    if permuted:
        grad_out = grad_out.movedim(1, -1).contiguous().movedim(-1, 1)
    torch.library.opcheck(
        _gather_attn_bwd_op,
        (
            q,
            sk,
            lk,
            idx,
            state,
            sink,
            None,
            None,
            out,
            lse,
            grad_out,
            cfg["window"],
            share_kv,
            case["scale"],
            "cute",
            True,
            *extras,
        ),
        {"autotune": False, "batch_invariant": False},
    )


def test_general_cute_compile_and_cuda_graph():
    """Fullgraph dynamic torch.compile training and CUDA Graph capture/replay work on general CuTe."""
    cfg = {
        "heads": 16,
        "kv_heads": 4,
        "head_dim": 192,
        "head_dim_v": 128,
        "rope_dim": 64,
        "window": 8,
        "with_sink": True,
    }
    # Use non-coincidental (sq, sk, topk) so Dynamo does not unify sequence dims with rope_dim/head_dim/heads.
    eager_case = _make_general_case(sq=33, sk=71, topk=17, **cfg)
    comp_case = _make_general_case(sq=33, sk=71, topk=17, **cfg)
    grad_out = torch.randn(1, 16, 33, 128, device="cuda", dtype=torch.bfloat16) * 0.25

    eager_out, eager_lse, eager_grads = _run_gather(eager_case, backend=None, grad_out=grad_out)

    from torch._dynamo.testing import CompileCounterWithBackend

    counter = CompileCounterWithBackend("inductor")
    compiled = torch.compile(gather_attn, backend=counter, fullgraph=True, dynamic=True)
    comp_out, comp_aux = compiled(
        comp_case["q_in"],
        comp_case["lk_in"],
        comp_case["sk_in"],
        comp_case["idx"],
        comp_case["sink"],
        sliding_window_size=comp_case["window"],
        scale=comp_case["scale"],
        return_aux=AuxRequest(lse=True),
        local_v=comp_case["lv_t"],
        sparse_v=comp_case["sv_t"],
    )
    comp_grads = torch.autograd.grad(comp_out, comp_case["leaves"], grad_out)
    _assert_close_rms(comp_out, eager_out, atol=1e-2, rtol=1e-2, rms_tol=5e-3)
    torch.testing.assert_close(comp_aux.lse, eager_lse, atol=1e-4, rtol=1e-4)
    for cg, eg in zip(comp_grads, eager_grads, strict=True):
        _assert_close_rms(cg, eg, atol=2e-2, rtol=2e-2, rms_tol=5e-3)
    initial_frames = counter.frame_count
    assert initial_frames > 0

    # Second distinct runtime sequence/topk shape reuses the compiled dynamic graph without recompiling.
    case2 = _make_general_case(sq=49, sk=97, topk=23, **cfg)
    grad_out2 = torch.randn(1, 16, 49, 128, device="cuda", dtype=torch.bfloat16) * 0.25
    comp_out2, comp_aux2 = compiled(
        case2["q_in"],
        case2["lk_in"],
        case2["sk_in"],
        case2["idx"],
        case2["sink"],
        sliding_window_size=case2["window"],
        scale=case2["scale"],
        return_aux=AuxRequest(lse=True),
        local_v=case2["lv_t"],
        sparse_v=case2["sv_t"],
    )
    comp_grads2 = torch.autograd.grad(comp_out2, case2["leaves"], grad_out2)
    assert counter.frame_count == initial_frames, (
        f"expected dynamic shape reuse ({initial_frames} frames), got {counter.frame_count}"
    )
    ref_out2, ref_lse2, ref_grads2 = _run_reference_fp64(case2, grad_out=grad_out2)
    _assert_close_rms(comp_out2, ref_out2, atol=2e-2, rtol=2e-2, rms_tol=5e-3)
    torch.testing.assert_close(comp_aux2.lse.float(), ref_lse2.float(), atol=2e-2, rtol=2e-2)
    for cg2, rg2 in zip(comp_grads2, ref_grads2, strict=True):
        _assert_close_rms(cg2, rg2, atol=3e-2, rtol=3e-2, rms_tol=1e-2)

    # CUDA Graph capture + replay (fwd + bwd)
    g_case = _make_general_case(heads=16, kv_heads=4, head_dim=192, head_dim_v=128, window=0, separate_v=True)
    q, sk, _, sv, *_ = g_case["raw"]
    idx = g_case["idx"]
    dout = torch.randn(1, 16, 32, 128, device="cuda", dtype=torch.bfloat16) * 0.25

    def step():
        o = gather_attn(
            q,
            None,
            sk,
            idx,
            sparse_v=sv,
            sliding_window_size=0,
            scale=g_case["scale"],
            kernel_options={"backend": "cute"},
        )
        return o, *torch.autograd.grad(o, (q, sk, sv), dout)

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        ref = step()
    torch.cuda.current_stream().wait_stream(s)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        cap = step()
    graph.replay()
    torch.cuda.synchronize()
    for a, b in zip(cap, ref, strict=True):
        _assert_close_rms(a, b, atol=1e-2, rtol=1e-2, rms_tol=5e-3)


def test_general_cute_rejections():
    """Unsupported bwd_recompute_p=False, widths, dtypes, and batch_invariant backward fail cleanly."""
    q = torch.randn(1, 16, 16, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(1, 4, 32, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(1, 4, 32, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    idx = torch.randint(0, 32, (1, 16, 16), device="cuda", dtype=torch.int32)

    with pytest.raises(ValueError, match="bwd_recompute_p=False"):
        gather_attn(
            q,
            None,
            k,
            idx,
            sparse_v=v,
            sliding_window_size=0,
            kernel_options={"backend": "cute", "bwd_recompute_p": False},
        )

    # V > D rejected
    v_wide = torch.randn(1, 4, 32, 192, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="head_dim_v"):
        gather_attn(
            q.detach(),
            None,
            k.detach(),
            idx,
            sparse_v=v_wide,
            sliding_window_size=0,
            kernel_options={"backend": "cute"},
        )

    # Non-64-aligned width rejected on CuTe
    q96 = torch.randn(1, 16, 16, 96, device="cuda", dtype=torch.bfloat16)
    k96 = torch.randn(1, 4, 32, 96, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="head_dim"):
        gather_attn(q96, None, k96, idx, sliding_window_size=0, kernel_options={"backend": "cute"})

    # batch_invariant backward still rejected
    out_bi = gather_attn(
        q, None, k, idx, sparse_v=v, sliding_window_size=0, kernel_options={"backend": "cute", "batch_invariant": True}
    )
    with pytest.raises(RuntimeError, match="batch_invariant=True"):
        out_bi.sum().backward()
