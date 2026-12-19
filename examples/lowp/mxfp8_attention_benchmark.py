# Copyright (c) 2025-2026 Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""End-to-end numerics and performance benchmark for attn_gym.lowp on SM100/SM103.

Evaluates:
  1. Forward & decode numerics vs FP64 exact oracle on Gaussian and 50x-outlier activations
     (showing RHT outlier suppression across QK/V and KV-cache layouts).
  2. Backward gradient bias: RTN vs Blackwell hardware cvt.rs stochastic rounding.
  3. Fused RHT+MXFP8 quantization bandwidth vs unfused 2-pass.
  4. Native warpdrive SM100 SwapAB MXFP8 decode latency & speedup vs BF16 SDPA decode.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from attn_gym.lowp import (
    LowPrecisionKVCache,
    RotationSpec,
    detect_flash_attn_fp8_caps,
    hadamard_transform,
    mxfp8_attention,
    mxfp8_decode,
    quantize_mxfp8,
)


def _bench_us(fn, *, warmup: int = 10, iters: int = 50) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        starts[i].record()
        fn()
        ends[i].record()
    torch.cuda.synchronize()
    times = sorted(s.elapsed_time(e) * 1e3 for s, e in zip(starts, ends, strict=True))
    return times[len(times) // 2]


def _fp64_attn(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *, causal: bool) -> torch.Tensor:
    _b, sq, hq, d = q.shape
    hkv = k.shape[2]
    qf = q.double().transpose(1, 2)
    kf = k.double().repeat_interleave(hq // hkv, dim=2).transpose(1, 2)
    vf = v.double().repeat_interleave(hq // hkv, dim=2).transpose(1, 2)
    scores = torch.matmul(qf, kf.transpose(-2, -1)) * (d**-0.5)
    if causal:
        sk = k.shape[1]
        mask = torch.ones((sq, sk), dtype=torch.bool, device=q.device).triu(diagonal=1 + sk - sq)
        scores = scores.masked_fill(mask, float("-inf"))
    p = torch.softmax(scores, dim=-1)
    return torch.matmul(p, vf).transpose(1, 2)


def _rel_l2(x: torch.Tensor, ref: torch.Tensor) -> float:
    return ((x.double() - ref.double()).norm() / ref.double().norm()).item()


def run_numerics() -> None:
    fa4_caps = detect_flash_attn_fp8_caps()
    attn_impl = "fused" if fa4_caps.has_block_scales else "reference"
    print(
        f"=== 1. Forward Numerics vs FP64 Exact Oracle (B=2, S=256, H_q=8, H_kv=2, D=128, causal, impl={attn_impl}) ==="
    )
    torch.manual_seed(0)
    for regime in ("gaussian", "v_outlier_50x", "asymmetric_qk_50x"):
        q = torch.randn(2, 256, 8, 128, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(2, 256, 2, 128, device="cuda", dtype=torch.bfloat16)
        v = torch.randn(2, 256, 2, 128, device="cuda", dtype=torch.bfloat16)
        if regime == "v_outlier_50x":
            v[..., 5] *= 50.0
        elif regime == "asymmetric_qk_50x":
            # Inversely scaled Q/K channels show why opt-in rotation ('none'/'v') can beat 'qkv' in FP8.
            k[..., [3, 37, 91]] *= 50.0
            q[..., [3, 37, 91]] *= 0.05
        ref = _fp64_attn(q, k, v, causal=True)
        bf16 = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            is_causal=True,
            enable_gqa=True,
        ).transpose(1, 2)
        print(f"  [{regime}]")
        print(f"    BF16 SDPA                      rel_L2={_rel_l2(bf16, ref):.5f}")
        for label, kw in [
            (
                "MXFP8 QK + BF16 PV (no rot)   ",
                {"pv_precision": "bf16", "rotation": RotationSpec("none")},
            ),
            (
                "MXFP8 QK + BF16 PV (RHT QK)   ",
                {"pv_precision": "bf16", "rotation": RotationSpec("qk", block_size=128)},
            ),
            (
                "MXFP8 QK + MXFP8 PV (no rot)  ",
                {"pv_precision": "mxfp8", "rotation": RotationSpec("none")},
            ),
            (
                "MXFP8 QK + MXFP8 PV (RHT QKV) ",
                {"pv_precision": "mxfp8", "rotation": RotationSpec("qkv", block_size=128)},
            ),
        ]:
            out = mxfp8_attention(q, k, v, causal=True, impl=attn_impl, **kw)
            print(f"    {label} rel_L2={_rel_l2(out, ref):.5f}")

    print(
        "\n=== 2. KV-Cache Decode Numerics vs FP64 Exact Oracle (B=4, S=1024, H_q=16, H_kv=2, D=128) ==="
    )
    torch.manual_seed(1)
    q = torch.randn(4, 1, 16, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(4, 1024, 2, 128, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(4, 1024, 2, 128, device="cuda", dtype=torch.bfloat16)
    v[..., 11] *= 50.0
    ref_dec = _fp64_attn(q, k, v, causal=False)
    bf16_bytes = (k.numel() + v.numel()) * 2
    for v_layout in ("per_token", "head_dim", "key_block"):
        for rot_mode in ("none", "qkv"):
            rot = RotationSpec(rot_mode, block_size=128)  # type: ignore[arg-type]
            cache = LowPrecisionKVCache(
                batch_size=4,
                max_seqlen=1024,
                num_kv_heads=2,
                head_dim=128,
                device="cuda",
                v_layout=v_layout,
                rotation=rot,  # type: ignore[arg-type]
            )
            cache.update(k, v)
            out = mxfp8_decode(q, cache, impl="fused" if v_layout == "per_token" else "reference")
            ratio = cache.memory_bytes() / bf16_bytes
            print(
                f"  v_layout={v_layout:9s} rot={rot_mode:4s}: rel_L2={_rel_l2(out, ref_dec):.5f}  mem={ratio:.3f}x BF16"
            )

    print(
        "\n=== 3. Stochastic Rounding Unbiasedness (64-trial quantization bias on small gradients) ==="
    )
    torch.manual_seed(2)
    x = torch.randn(8, 256, 128, device="cuda", dtype=torch.bfloat16) * 0.05
    x_rtn = quantize_mxfp8(x, axis=-1, rounding="rtn").dequantize(dtype=torch.float32)
    sr_acc = torch.zeros_like(x, dtype=torch.float32)
    for s in range(64):
        sr_acc += quantize_mxfp8(x, axis=-1, rounding="sr", seed=s).dequantize(dtype=torch.float32)
    sr_mean = sr_acc / 64.0
    print(f"  RTN rel_L2 bias:     {_rel_l2(x_rtn, x.float()):.5f}")
    print(
        f"  SR 64-avg rel_L2:    {_rel_l2(sr_mean, x.float()):.5f}  (reduction: {_rel_l2(x_rtn, x.float()) / _rel_l2(sr_mean, x.float()):.2f}x)"
    )


def run_benchmarks() -> None:
    dev_name = torch.cuda.get_device_name(0)
    print(f"\n=== 4. Fused RHT + MXFP8 Quantization Bandwidth ({dev_name}) ===")
    x = torch.randn(4, 4096, 32, 128, device="cuda", dtype=torch.bfloat16)
    rot = RotationSpec("qk", block_size=128)
    bytes_moved = x.numel() * 2 + x.numel() * 1 + (x.numel() // 32) * 1
    t_fused = _bench_us(lambda: quantize_mxfp8(x, axis=-1, layout="interleaved_sf", rotation=rot))
    t_unfused = _bench_us(
        lambda: quantize_mxfp8(
            hadamard_transform(x, block_size=128), axis=-1, layout="interleaved_sf"
        )
    )
    bw_fused = bytes_moved / (t_fused * 1e-6) / 1e12
    bw_unfused = bytes_moved / (t_unfused * 1e-6) / 1e12
    print(
        f"  Shape (4, 4096, 32, 128): fused={t_fused:7.1f} us ({bw_fused:.2f} TB/s)  unfused={t_unfused:7.1f} us ({bw_unfused:.2f} TB/s)  speedup={t_unfused / t_fused:.2f}x"
    )

    print(f"\n=== 5. Warpdrive SM100 SwapAB MXFP8 Decode vs BF16 SDPA Decode ({dev_name}) ===")
    print("  Config: B=8, H_q=32, H_kv=4 (GQA=8), D=128, per_token V-scale MXFP8 KV cache")
    b, h_q, h_kv, d = 8, 32, 4, 128
    q = torch.randn(b, 1, h_q, d, device="cuda", dtype=torch.bfloat16)
    q_sdpa = q.transpose(1, 2).contiguous()

    def _graph_bench_us(fn) -> float:
        fn()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn()
        return _bench_us(g.replay)

    for seqlen in (8192, 32768, 65536, 131072):
        k = torch.randn(b, seqlen, h_kv, d, device="cuda", dtype=torch.bfloat16)
        v = torch.randn(b, seqlen, h_kv, d, device="cuda", dtype=torch.bfloat16)
        k_sdpa = k.transpose(1, 2).contiguous()
        v_sdpa = v.transpose(1, 2).contiguous()
        cache = LowPrecisionKVCache(
            batch_size=b,
            max_seqlen=seqlen,
            num_kv_heads=h_kv,
            head_dim=d,
            device="cuda",
            v_layout="per_token",
        )
        cache.update(k, v)
        out_bf16 = F.scaled_dot_product_attention(
            q_sdpa, k_sdpa, v_sdpa, enable_gqa=True
        ).transpose(1, 2)
        out_wd = mxfp8_decode(q, cache)
        rel_err = _rel_l2(out_wd, out_bf16)
        assert rel_err < 0.08, f"unexpected decode error at S={seqlen}: rel_L2={rel_err:.4f}"
        t_bf16 = _graph_bench_us(
            lambda ks=k_sdpa, vs=v_sdpa: F.scaled_dot_product_attention(
                q_sdpa, ks, vs, enable_gqa=True
            )
        )
        t_wd = _graph_bench_us(lambda c=cache: mxfp8_decode(q, c))
        kv_bytes_mx = cache.memory_bytes()
        kv_bytes_bf16 = (k.numel() + v.numel()) * 2
        bw_wd = kv_bytes_mx / (t_wd * 1e-6) / 1e12
        bw_bf16 = kv_bytes_bf16 / (t_bf16 * 1e-6) / 1e12
        print(
            f"  S={seqlen:6d} (CUDAGraph): warpdrive_mxfp8={t_wd:7.1f} us ({bw_wd:.2f} TB/s)  "
            f"bf16_sdpa={t_bf16:7.1f} us ({bw_bf16:.2f} TB/s)  speedup={t_bf16 / t_wd:.2f}x"
        )


if __name__ == "__main__":
    run_numerics()
    run_benchmarks()
