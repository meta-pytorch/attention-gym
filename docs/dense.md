# Dense attention

## Packed short-sequence SDPA

`packed_short_seq_sdpa` computes `softmax(q @ k^T * scale) @ v` for very short sequences
(`Tq <= Tk <= 16`), with Triton forward and backward kernels:

```python
from attn_gym.dense import packed_short_seq_sdpa

out = packed_short_seq_sdpa(q, k, v, is_causal=True)
# q: [B, H, Tq, D], k and v: [B, H, Tk, D], out: [B, H, Tq, D]
```

It matches `torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=..., scale=...)`
without an attention mask or dropout. `scale` defaults to `1 / sqrt(D)`, and `is_causal` aligns
the mask to the top-left corner, as SDPA does.

### Why packing

Flash-style kernels stream K/V in blocks and pad every sequence to a full block, typically 64 or
128 rows. With `T = 4` almost all of that tile is padding, and the online-softmax bookkeeping buys
nothing because the whole `[Tq, Tk]` score tile fits on chip.

This kernel computes the score tile in one pass instead. Each program packs `16 // Tq`
(batch, head) pairs into a `16 x (16 * Tk / Tq)` tile, so the matmuls run on tensor cores with
little padding. A block-diagonal mask keeps the packed pairs from attending to each other.

The forward pass computes one numerically stable softmax and stores the row log-sum-exp. The
backward pass recomputes `P` from it and keeps `S`, `P`, `dP`, `dS` and every gradient
accumulation in fp32; fp16/bf16 is used only for `tl.dot` operands, which accumulate in fp32.

### Restrictions

| Input | Requirement |
|---|---|
| Device and dtype | CUDA; `q`, `k`, `v` share `torch.float16` or `torch.bfloat16` |
| Sequence lengths | `Tq` and `Tk` powers of two, `Tq <= Tk <= 16` |
| Head dimension `D` | Power of two in `[16, 256]` |
| Heads | Same `B` and `H` for `q`, `k`, `v` (no grouped-query attention) |
| Options | No attention mask, no dropout |

Unsupported inputs raise `ValueError`. Inputs that are not contiguous `[B * H, T, D]` buffers are
copied to that layout first. The backward pass saves `q`, `k`, `v`, the output and an fp32
log-sum-exp of shape `[B * H, Tq]`. `B * H` is a runtime kernel argument, so changing the batch
size does not recompile the kernels.

### Numerics

`dq` and `dk` use `delta = rowsum(dO * O)` with `O` rounded to the input dtype. Their error is
larger than that of the forward output and `dv` (relative RMS up to about 0.9 bf16 or 2 fp16
epsilon versus fp64 in the tests, against 0.3 for the output), and grows when softmax rows are
close to one-hot.

### Performance

`B=512, H=16, T=4, D=128`, causal, bf16, on an H100 (96 GB, about 2.0 TB/s measured HBM copy
bandwidth), PyTorch 2.16.0a0 and Triton 3.8.0. Each time is the median of
`triton.testing.do_bench`, which clears L2 before every call; the table shows the middle of three
runs, which agreed within 2.5%. Forward and backward are timed separately and fwd+bwd is their sum.
Speedups are relative to SDPA with the default backend (its time divided by the implementation's
time). `flex_attention` uses a causal `BlockMask` with the default block size of 128.

| Implementation | fwd (us) | fwd speedup | fwd+bwd (us) | fwd+bwd speedup |
|---|---|---|---|---|
| SDPA, default backend (baseline) | 175.4 | 1.0x | 1051.0 | 1.0x |
| SDPA, MATH backend | 202.2 | 0.9x | 478.3 | 2.2x |
| `flex_attention` | 65.5 | 2.7x | 563.7 | 1.9x |
| `packed_short_seq_sdpa` | 24.3 | 7.2x | 69.2 | 15.2x |

Reproduce with:

```bash
python benchmarks/packed_short_seq_benchmark.py
```
