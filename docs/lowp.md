# Low-Precision (FP8 & MXFP8) Attention

`attn_gym.lowp` provides composable, functional primitives for **FP8** (per-head `TensorwiseScales`)
and **MXFP8** (OCP Microscaling E4M3FN payload + 32-element UE8M0 `BlockScales`) attention across
**training** and **inference**, organized into three clean layers:

- **Layer 1 — Prep & quantization primitives**:
  [`FP8Tensor`][attn_gym.lowp.FP8Tensor], [`MXFP8Tensor`][attn_gym.lowp.MXFP8Tensor],
  [`RotationSpec`][attn_gym.lowp.RotationSpec], [`quantize_fp8`][attn_gym.lowp.quantize_fp8],
  [`dequantize_fp8`][attn_gym.lowp.dequantize_fp8],
  [`quantize_mxfp8`][attn_gym.lowp.quantize_mxfp8],
  [`dequantize_mxfp8`][attn_gym.lowp.dequantize_mxfp8],
  [`hadamard_transform`][attn_gym.lowp.hadamard_transform], and
  [`LowPrecisionKVCache`][attn_gym.lowp.LowPrecisionKVCache].
  Fused Triton Walsh-Hadamard / Randomized Hadamard Transform and Blackwell hardware stochastic
  rounding (`cvt.rs.satfinite.e4m3x4.f32`) are exposed as `torch.library.define` / `impl` primitives
  (`attn_gym::lowp_hadamard`, `attn_gym::lowp_quantize_mxfp8`).
- **Layer 2 — Thin `flash_attn.cute` SM100 FP8/MXFP8 glue**:
  dynamic capability detection
  ([`detect_flash_attn_fp8_caps`][attn_gym.lowp.detect_flash_attn_fp8_caps]) and pre-quantized
  `torch.library.define` / `impl` wrappers (`attn_gym::fa4_fp8_fwd`, `attn_gym::fa4_mxfp8_fwd`,
  `attn_gym::fa4_mxfp8_bwd`) over `flash_attn.cute` `TensorwiseScales`, `BlockScales`, and
  optional training-stack `stats_out` / `MxMirrorBwd` extensions (`D <= 128` mirrored BF16 backward; `MxHd256BwdOperands` is capability-detected for HD256 forward support).
  Because prep/quantization lives outside the FA4 custom ops, `torch.compile(fullgraph=True)`
  traces both unquantized and pre-quantized inputs end-to-end and Inductor can fuse prep ops with
  upstream QKV projections.
- **Layer 3 — Composable functional attention & native `warpdrive` decode**:
  [`fp8_attention`][attn_gym.lowp.fp8_attention],
  [`mxfp8_attention`][attn_gym.lowp.mxfp8_attention],
  [`sdpa_mxfp8`][attn_gym.lowp.sdpa_mxfp8], and
  [`mxfp8_decode`][attn_gym.lowp.mxfp8_decode].
  Every operation supports an exact FP64/FP32 oracle (`impl='reference'`). Decode
  (`impl='fused'`) runs a native SM100-family (SM100/SM103/SM107) `warpdrive` SwapAB MXFP8 kernel
  pairing `tcgen05.MmaMXF8F6F4Op` (QK) with `tcgen05.MmaF8F6F4Op` (PV) and per-token V-scale folding
  for 0.51x KV-cache memory and CUDA-Graph-safe decode faster than PyTorch BF16 SDPA at 8K-128K context on GB300.

## Quick Start

### FP8 & MXFP8 Attention (`flash_attn.cute` + Exact Reference)

```python
import torch
from attn_gym.lowp import (
    RotationSpec,
    fp8_attention,
    mxfp8_attention,
    quantize_mxfp8,
    sdpa_mxfp8,
)

q = torch.randn(2, 1024, 8, 128, device='cuda', dtype=torch.bfloat16)
k = torch.randn(2, 1024, 2, 128, device='cuda', dtype=torch.bfloat16)
v = torch.randn(2, 1024, 2, 128, device='cuda', dtype=torch.bfloat16)

# Per-head FP8 attention via flash_attn.cute TensorwiseScales (supports dense, varlen, paged KV)
out_fp8 = fp8_attention(q, k, v, causal=True)

# MXFP8 attention via flash_attn.cute BlockScales (dense BF16 or pre-quantized MXFP8Tensor)
out_mx = mxfp8_attention(
    q, k, v,
    causal=True,
    pv_precision='mxfp8',
    pv_normalizer='rounded_p',
    rotation=RotationSpec('v', block_size=128),
)

# Pre-quantized inputs stay fullgraph-traceable under torch.compile
q_mx = quantize_mxfp8(q, axis=-1, layout='interleaved_sf')
k_mx = quantize_mxfp8(k, axis=-1, layout='interleaved_sf')
out_pre = mxfp8_attention(q_mx, k_mx, v, causal=True)

# Drop-in (B, H, S, D) SDPA layout; use impl='reference' on CPU or without flash_attn.cute
out_sdpa = sdpa_mxfp8(
    q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
    is_causal=True, enable_gqa=True, impl='reference',
)
```

### Low-Precision KV-Cache Decode

```python
import torch
from attn_gym.lowp import LowPrecisionKVCache, mxfp8_decode

cache = LowPrecisionKVCache(
    batch_size=8, max_seqlen=65536, num_kv_heads=4, head_dim=128,
    device='cuda', v_layout='per_token',  # 0.510x BF16 memory, zero causal leak
)
cache.update(k_prefill, v_prefill)
q_step = torch.randn(8, 1, 32, 128, device='cuda', dtype=torch.bfloat16)
out = mxfp8_decode(q_step, cache)  # Dispatches to warpdrive SM100 SwapAB MXFP8
```

## Design Choices & Numerical Notes

- **Compositional rather than prescriptive**: unlike module-swapping wrappers, `fp8_attention`,
  `mxfp8_attention`, `sdpa_mxfp8`, `quantize_fp8`, `quantize_mxfp8`, `hadamard_transform`, and
  `LowPrecisionKVCache` compose at the tensor level and accept pre-quantized
  [`FP8Tensor`][attn_gym.lowp.FP8Tensor] / [`MXFP8Tensor`][attn_gym.lowp.MXFP8Tensor] operands.
- **Zero-leak KV-cache V layouts**:
  - `per_token` (default, 0.510x BF16): 1 UE8M0 scale per `(token, kv_head)`. Folds directly into
    softmax weights inside `MXFP8DecodeKernel` so `PV` stays native `FP8 x FP8` without BF16 upcast.
  - `head_dim` (0.516x BF16): 32-channel MXFP8 blocks per token; O(1) append, zero causal leak
    (exact reference decode via `impl='reference'`).
  - `key_block` (0.531x BF16): 32-key MXFP8 blocks for committed blocks + exact BF16 tail buffer
    for trailing `< 32` tokens (zero leak during incremental append; arbitrary mid-block `seqused_k`
    truncation inside committed blocks shares that block's scale; exact reference decode via `impl='reference'`).
- **Opt-in orthogonal rotations (`RotationSpec`)**: E4M3FN has ~14.8 octaves of floating-point
  dynamic range, so moderate (`<= 50x`) outliers do not necessarily benefit from `qkv` rotation
  (and inversely scaled Q/K channels can suffer cancellation under `qk` rotation). Keeping
  `RotationSpec(mode='none' | 'qk' | 'v' | 'qkv')` explicit lets callers target `v` or `qkv` only
  where activation distributions warrant it.
- **Blackwell hardware stochastic rounding (`rounding='sr'`)**: uses `cvt.rs.satfinite.e4m3x4.f32`
  with a counter-based Murmur3 finalizer RNG, reducing 64-trial quantization bias by >5x on small gradients.

## GB300 Benchmark Summary

Measured on NVIDIA GB300 (`torch==2.17.0.dev20261209+cu134`, `nvidia-cutlass-dsl==4.8.1`, `triton==3.9.0`, `examples/lowp/mxfp8_attention_benchmark.py`, `B=8, H_q=32, H_kv=4, D=128`, CUDA Graph replay):

| Sequence Length | `warpdrive` MXFP8 Decode | BF16 SDPA Decode | Speedup | KV Memory |
|---:|---:|---:|---:|---:|
| 8,192 | 26.5 us (2.58 TB/s) | 32.6 us (4.12 TB/s) | **1.23x** | 0.510x BF16 |
| 32,768 | 59.2 us (4.62 TB/s) | 85.9 us (6.25 TB/s) | **1.45x** | 0.510x BF16 |
| 65,536 | 94.2 us (5.81 TB/s) | 157.6 us (6.81 TB/s) | **1.67x** | 0.510x BF16 |
| 131,072 | 170.0 us (6.44 TB/s) | 299.1 us (7.18 TB/s) | **1.76x** | 0.510x BF16 |

Fused RHT + MXFP8 quantization (`(4, 4096, 32, 128)`, `interleaved_sf`): **118.7 us (1.71 TB/s)**
vs unfused 2-pass **148.3 us (1.37 TB/s)** (**1.25x** speedup).

## API Reference

::: attn_gym.lowp.fp8_attention
::: attn_gym.lowp.mxfp8_attention
::: attn_gym.lowp.sdpa_mxfp8
::: attn_gym.lowp.mxfp8_decode
::: attn_gym.lowp.LowPrecisionKVCache
::: attn_gym.lowp.quantize_fp8
::: attn_gym.lowp.dequantize_fp8
::: attn_gym.lowp.quantize_mxfp8
::: attn_gym.lowp.dequantize_mxfp8
::: attn_gym.lowp.hadamard_transform
::: attn_gym.lowp.RotationSpec
::: attn_gym.lowp.FP8Tensor
::: attn_gym.lowp.MXFP8Tensor
::: attn_gym.lowp.detect_flash_attn_fp8_caps
