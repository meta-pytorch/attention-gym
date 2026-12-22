# Sparse attention

## Batch invariance

Set `kernel_options={"batch_invariant": True}` on `lightning_indexer` and `paged_lightning_indexer`
for identical selections across batch composition, document packing and query chunking on the
same GPU model and software stack. Both APIs use the same fixed 32-candidate Triton scoring tile
and deterministic Top-K, with lower IDs winning equal scores and valid IDs ascending. `backend`
chooses only the selector. This opt-in is independent of global deterministic mode. It requires
identical queries, weights and transformed candidate keys; it does not change upstream projections.

Scoring supports FP16/BF16 on SM80+, H <= 128, D <= 256 and candidate capacity <= 2**22.
Both fused indexers reject native MXFP8 in this mode, regardless of the selector backend.
For nonzero `topk`, each unpacked document's uncompressed length must fit in
int32; the batch total can exceed that limit. For packed `lightning_indexer`, capacity is the
entire `k.shape[1]`, including padding, not the longest document. The CuTe score workspace
uses that full row width: batch-invariant scoring caps each slab at 32 MiB, so at 131,072
query rows and 32,768 packed candidates a slab holds 128 query pairs and scoring and selection
each launch 512 times when `0 < topk < 32,768`.

`gather_attn` and `paged_sparse_decode` also accept `batch_invariant`. They preserve output and
LSE bits for identical Q/K/V, scale, sink, and ordered keys, including across the two APIs
under the same backend (`backend="triton"` or native warpdrive `backend="cute"`
on SM100-family GPUs for BF16 64-aligned head dims, including `head_dim=576/head_dim_v=512`
where `paged_sparse_decode` automatically selects warpdrive). Under `backend="cute"`, both APIs
share one unsplit `WarpdriveBatchInvariantAttnKernel` (`attn_gym/sparse/_warpdrive_batch_invariant.py`)
that processes compacted selected keys followed by the local window in fixed 128-key blocks with
`tcgen05` `Q@K^T` / `P@V` and natural-logit softmax centering. Under `backend="triton"`, each CTA
owns up to 16 query heads; tiles depend on the device, dtype and feature widths, not batch shape.
Selection padding is compacted, preserving order and duplicates, followed by the local window.
Qwen's caller expands four-token block IDs and appends the incomplete tail on the gather side.

Both backends accept shared and per-KV-head lists. For bitwise comparisons, explicitly select
one backend supported by both calls. Match the ordered stream **per KV head**: for a shared
window cache, expand the selected blocks, discard entries at or after the aligned window start,
then append the window through the query position. Pass that stream to
`gather_attn` with `sliding_window_size=0` to avoid counting the window twice.

Batch-invariant paged decode allocates scratch for `tokens × routes × topk × index_block_size`
expanded entry IDs, even when `topk_length` is small or the selection is all padding.
Here `routes` is 1 for shared lists and `Hkv` for per-KV-head lists. For a nonempty launch,
`topk × index_block_size` must fit in the signed int32 count for one list.
Each ID costs 4 bytes (or 8 bytes on Triton when a sparse page-table row can address at least `2**31` entries; `backend="cute"` requires block-table capacities below `2**31`),
plus 4 bytes per list for its count and 24 bytes per query row for window metadata. For example,
131,072 rows, 512 shared blocks per row and four entries per block need 1 GiB for int32 IDs alone.

```python
options = {"batch_invariant": True}
blocks = paged_lightning_indexer(
    query, key_cache, weights, block_table, cu_seqlens_q, seqused_k,
    topk=512, compress_ratio=4, kernel_options=options,
)
output = paged_sparse_decode(
    attention_query, kv, blocks, cu_seqlens_q, seqused_k,
    index_block_size=4, kernel_options=options,
)
```

Gather defaults to Triton in this mode for supported inputs and also accepts explicit `backend="cute"` on
SM100-family GPUs for BF16 64-aligned head dimensions (shared-KV MLA and general grouped/separate
K/V). Triton supports FP16/BF16/FP32, head dimensions up to 512, and nonempty key-only RoPE up to
128 on the existing BF16 shared-KV schedule. Separate values or `1 < kv_heads < heads` on Triton
still require SM100-family hardware, BF16, head dimensions divisible by 16 and at most 256, unit
inner KV strides, and a window of at most 2048. **Fused `gather_attn` backward raises in this
mode.** Repacking can change the order of gradient accumulation even with deterministic algorithms
enabled. Forward still accepts inputs with `requires_grad=True`. To train, omit `batch_invariant`
or set it to `False` on the forward call. Paged attention and indexer selection remain
nondifferentiable.

The FP16 invariant path keeps small attention weights through the value product instead of
rounding the weights to FP16 first.

All four options default to false. Reference implementations validate and ignore them. The
fixed arithmetic and extra selection metadata need not match the default kernels' output bits
or throughput. CUDA Graphs retain the mode chosen at capture. Pass the option on both training
and generation calls: a model's global batch-invariance flag does not configure these kernels.

## Lightning indexer

`lightning_indexer` selects a shared pool of key positions using multi-head weighted
ReLU scores. It returns indices, not attention outputs or differentiable scores:

```python
from attn_gym.sparse import lightning_indexer

indices = lightning_indexer(q, k, weights, topk=128, causal=True)
# q: [B, T, H, D], k: [B, T, D], weights: [B, T, H]
# indices: [B, T, 128], int32

# DeepSeek compressed sparse attention: one candidate per 4 consecutive tokens.
indices = lightning_indexer(q, k_compressed, weights, topk=128, causal=True, compress_ratio=4)
# k_compressed: [B, T // 4, D]; query t may select candidates s < (t + 1) // 4
```

The score for a query/candidate pair is
`sum_h(weights[h] * relu(dot(q[h], k))) / sqrt(H * D)`.
Weights may be negative. Without packed offsets, `k` holds `S = T // compress_ratio`
candidates, each summarizing `compress_ratio` consecutive tokens (a trailing partial window
forms no candidate). For packed documents, pass paired `cu_seqlens` and `cu_seqlens_k`:
compression and causal positions restart per document, and output indices are document-local.
With causal selection, query `t` considers only candidates `s < (t + 1) // compress_ratio`, those
whose tokens all lie at positions `<= t` (candidates `0..t` with the default ratio of 1);
rows with fewer than `topk` candidates contain `-1` padding. `compress_ratio != 1` requires
`causal=True`. Mask padding before gathering: a raw PyTorch index of `-1` selects the last
position rather than an invalid position. `topk=0` returns an empty last dimension.
Outside [batch-invariant mode](#batch-invariance), output order and tie-breaking are unspecified,
including between repeated calls, unless `torch.use_deterministic_algorithms(True)` is enabled:
fused backends are repeatable, and CuTe returns ascending indices with equal ordered-FP32
scores resolved toward lower indices.

### Implementations and device dispatch

- `impl="reference"` evaluates PyTorch scoring and Top-K on CPU or CUDA. FP16/BF16/FP32
  inputs accumulate in FP32; FP64 inputs retain FP64. It materializes the score intermediates
  and is intended for correctness checks and small inputs.
- `impl="fused"` (the default) selects **CuTe on SM100-family GPUs**, or **Triton on other NVIDIA GPUs
  with compute capability 9.0 or newer**, including Hopper. Both optimized implementations
  keep their selection state on chip. CuTe generates scores with
  [warpdrive](warpdrive/index.md) TMA/MMA/epilogue kernels, separately from radix Top-K, and
  reuses a per-call FP32 score slab capped at **1024 query rows and
  `max(32 MiB, min(512 MiB, 2 MiB per SM, total_memory // 256))`** (296 MiB on a 148-SM B200,
  304 MiB on a 152-SM GB300), independent of batch size and sequence length, and skips scoring
  dense slabs whose rows all have `visible <= topk`.
  The 2 MiB/SM share keeps at least 8 query pairs per SM at 32,768 candidates and 2 pairs per SM at 131,072 candidates. Large inputs are
  processed in slabs rather than an unbounded quadratic score allocation. This scratch is
  additional to the returned indices; Triton needs no global score scratch.
- `kernel_options={"backend": "cute"}` or `{"backend": "triton"}` overrides that choice.
  Omit options for automatic selection. `impl="reference"` validates options and ignores them.
  Unsupported shapes, missing dependencies, and launch errors propagate;
  there is no retry with another backend.

| Restriction | CuTe | Triton |
|---|---|---|
| GPU | SM100, SM103, or SM107 | SM90 or newer |
| Input dtype | FP16 or BF16, shared by all inputs; [MXFP8](#explicit-scale-mxfp8-scoring) | FP16 or BF16, shared by all inputs |
| Heads `H` | Positive and even | `1..256` |
| Head dimension `D` | Positive, divisible by 16 | `8..256`, divisible by 8 |
| Sequence length `T` | `1..2**20` | `1..2**20` |
| `topk` | Non-negative; missing candidates pad with `-1` | Non-negative; missing candidates pad with `-1`; per-tile cost grows with `topk` |
| Layout | Q/K last stride 1, bases and non-singleton outer strides 16-byte aligned; weights may be strided | Q/K last stride 1, bases and outer strides 16-byte aligned; weights may be strided |

For nonzero `topk`, CuTe limits candidate capacity `S` to `2**22` so at least one query
pair's FP32 scores fit the 32 MiB minimum workspace. This includes inactive packed capacity.

CuTe accepts independently permuted or padded outer dimensions and broadcast inputs without
materializing contiguous copies. Weights need only element alignment, not TMA alignment.

CuTe additionally requires the optional `linear` dependencies. It supports the SM100 family
(SM100, SM103 including GB300, and Rubin SM107 with CuTeDSL 4.8+), not every Blackwell variant;
other supported devices use Triton by default.

### Explicit-scale MXFP8 scoring

For prequantized `torch.float8_e4m3fn` Q/K, supply `torch.float8_e8m0fnu` scales for
32-channel groups and BF16 or FP32 head weights:

```python
from attn_gym.sparse import BlockScales, lightning_indexer

indices = lightning_indexer(
    q8, k8, weights, topk=512, causal=True, compress_ratio=4,
    scales=BlockScales(q=q_scale, k=k_scale),
)
# q8: [B,T,H,128], k8: [B,T//4,128]
# q_scale: [B,T,H,4], k_scale: [B,T//4,4], weights: [B,T,H]
```

Each pair of scales multiplies its 32-element dot product before groups are summed
and ReLU is applied. Scales cannot generally be folded into the head weights. The caller
owns quantization: to represent an all-zero group, pass zero data with a positive scale
(E8M0 has no zero). Scale values and FP32 scoring intermediates, including the head sum
before normalization, must be finite. The operation does not check values on device.

The only fused dense MXFP8 scorer is Warpdrive on the SM100 family, with `H` in `{32, 64}`
and `D=128`. On SM103, MXFP8 requires the default `sm_103a` target rather than
`CUTE_DSL_ARCH=sm_103f`. Q/K have the same alignment requirements as the CuTe FP16/BF16 path;
scale tensors may have arbitrary nonnegative strides. The MMA warp consumes both the TMA-loaded
Q/K and the packed scale blocks; the existing radix Top-K reads the resulting FP32 scores.
Deterministic mode changes selection, not scoring. Triton does not support MXFP8.
`impl="reference"` evaluates scaled scores in PyTorch on CPU or CUDA for any `D` divisible
by 32. MXFP8 rejects packed `cu_seqlens` in both implementations. Without scales,
the reference treats matching E4M3FN Q, K and weights as ordinary floating-point inputs,
including in packed mode; fused E4M3FN always requires scales.

### Compilation and training scope

Both fused backends support the **public API** under `torch.compile(fullgraph=True)`,
including changing batch/sequence sizes with `dynamic=True`. Backend selection and TMA
setup happen inside a private operator on real CUDA tensors, rather than during tracing.
Static-shape CUDA Graph capture/replay is supported after warming up compilation:

```python
import torch

compiled_indexer = torch.compile(lightning_indexer, fullgraph=True, dynamic=True)
indices = compiled_indexer(q, k, weights, 128, causal=True)
```

**Selection is nondifferentiable.** Inputs may require gradients, but the integer result
has no gradient function. Gather attention can train its own Q/K/V computation with
these indices held fixed. It does **not** propagate gradients through the selection step
into the indexer's queries, keys, scoring weights, or scales. This API supplies no surrogate gradient
or indexer-training loss.

Selection with NaN/Inf scores is unspecified and may differ across backends.

::: attn_gym.sparse.indexer.lightning_indexer


## Indexer selection during paged decode

`paged_lightning_indexer` scores new queries against cached completed-block keys.
With a raw-token KV window, both operations use the same packed query offsets and raw-token lengths:

```python
from attn_gym.sparse import PagedKV, paged_lightning_indexer, paged_sparse_decode

block_ids = paged_lightning_indexer(
    index_query,         # [tokens, index_heads, index_head_dim]
    index_key_cache,     # [candidate_pages, candidate_page_size, index_head_dim]
    index_weights,       # [tokens, index_heads]
    candidate_table,     # int32 [sequences, max_candidate_pages]
    cu_seqlens_q,        # int32 [sequences + 1]
    seqused_k,           # int32 [sequences], RAW tokens including current queries
    topk=512,
    compress_ratio=4,
)
output = paged_sparse_decode(
    query,
    PagedKV(key_cache, value_cache, kv_table),  # raw-token KV pages
    block_ids,          # int32 [tokens, 512], sequence-local blocks; -1 padding
    cu_seqlens_q,
    seqused_k,
    index_block_size=4,
    window_size=0,      # shared raw KV still includes the incomplete causal block
)
```

For a sequence with `n` new queries and raw length `L`, query `i` has absolute
position `p = L - n + i`. It can select blocks `0 .. (p + 1) // compress_ratio - 1`.
Thus a three-query suffix ending at raw length 10, with compression 4, sees
2, 2, and 2 completed candidates; a suffix ending at length 9 sees 1, 2, and 2.
Optional `query_positions` (int32 `[tokens]`) overrides these positions for non-suffix
queries. Visibility remains capped by `seqused_k // compress_ratio`. Query capacity
rows beyond `cu_seqlens_q[-1]` return only -1.

Candidate pages and KV pages have independent layouts and page tables. Candidate
`b` is read from
`index_key_cache[candidate_table[s, b // candidate_page_size], b % candidate_page_size]`.
Returned IDs are **logical sequence-local blocks**, never physical page IDs. For a
raw KV source, use `index_block_size=compress_ratio`. For pooled sparse KV, use
`index_block_size=1` and pass a separate raw-token `window_kv` when reusing the
indexer’s raw `seqused_k`. With separate sources, `window_size` must explicitly
cover the raw tail the model needs; decode does not add the incomplete block for you.
Without `window_kv`, decode interprets lengths and window positions in pooled entries,
not raw tokens.

The caller owns the persistent cache and partial-block state:

1. Keep the state that the model’s pooling rule needs, including any history for
   overlapping blocks. Do not publish partial candidates.
2. When a block completes, compute its key with the model’s pooling and transforms.
   Write the finished key to its candidate slot before any query can select it.
3. Run selection for every query, including when all indexer parameters are frozen.
   The integer selection result is nondifferentiable.

For example, the DeepSeek `compress` function in `examples/sparse/compressed_sparse_attention.py`
weights projections from the current and previous blocks together. Keeping only the
incomplete block would lose inputs needed for the next candidate.

The selector never repools or mutates the cache and never exposes an incomplete
candidate. Page allocation, prefix sharing, copy-on-write, and rolling back speculative
tokens remain caller responsibilities. Unused page-table entries may be -1; all visible
completed blocks must have valid pages. Device metadata values are caller invariants.

The fused operation supports FP16/BF16 on SM80+ NVIDIA GPUs, arbitrary nonnegative
tensor strides, `torch.compile(fullgraph=True)`, and CUDA Graph replay with updated
query offsets, lengths, positions, and page tables. `impl="reference"` supplies an eager
CPU/CUDA oracle. The fused indexer has two stages: first score visible cached keys, then
select Top-K from the FP32 scores. `kernel_options={"backend": "triton"}` uses Triton
for both stages and covers general strides on SM80+. `{"backend": "cute"}` (the
SM100-family default) keeps the Warpdrive radix selector. When the compile target, layout and
workload support Warpdrive scoring, it scores the visible candidates; otherwise Triton does so
without copying the cache. Dispatch does not benchmark.
Supported head counts share a compiled scorer per dtype, position mode and address width.
Order and ties are unspecified unless deterministic algorithms or [batch invariance](#batch-invariance) are enabled.

A **slab** holds FP32 scores for a batch of packed query rows. Its columns span one request’s
**candidate capacity**: the block-table width times the page size, including unused slots.
The selector consumes the slab before the next rows reuse it. Score scratch is capped at
32 MiB and capacity at `2**22` candidates per request. The CuTe selector also reads row bounds.
The CuTe selector uses 1024 threads per decode query (512 per dense indexer row). Like the
dense selector, it stops refining a boundary bucket when its ordered-key minimum and maximum
match, or when every member is needed. Exact ties larger than the shrink buffer can finish
without further radix passes. Deterministic mode still chooses the lowest IDs among ties and
returns ascending IDs.

### Paged MXFP8 scoring

The caller can supply prequantized E4M3FN queries and cached keys with two E8M0 scale tensors:
`q_scale[t, h, g]` and `k_scale[physical_page, slot, g]`, where `g` is a 32-channel group.
Pass `scales=(q_scale, k_scale)` or `scales=BlockScales(q=q_scale, k=k_scale)`, as for the
dense indexer. Weights are BF16 or FP32.
The cache owner quantizes each finished key and stores its scales in the same page and slot.
The operation neither quantizes inputs nor changes the cache. Live scale values and FP32
scoring intermediates must be finite; the launcher does not read them back to check.
Each pair of scale factors applies inside its group's dot product, before ReLU. Top-K still
consumes FP32 scores and returns the same sequence-local ID format as the BF16 path.

The fused MXFP8 implementation targets compact `H` in `4..64` (multiple of 4, covering QSA `H=4`, GLM-5 `H=32`, DeepSeek-V3.2/V4 `H=64`) and `D=128` decode with 64-candidate pages on
the SM100 family. It requires narrow scorer addressing, 16-byte-aligned payloads, and compact
scale rows with a 4-byte-aligned base. There is no implicit BF16 conversion or Triton MXFP8
scorer. Use `impl="reference"` for general scale layouts and head counts, or for unscaled
E4M3FN with matching weights.

::: attn_gym.sparse.indexer.paged_lightning_indexer


## Gather attention and sparse MLA

`gather_attn` takes a query, a local KV pool, a sparse KV pool, and selected sparse indices.
Each key pool supplies its own values by default. The local window and sparse selections share one
softmax. Packed selections are document-local; invalid indices are ignored and duplicates retain
their multiplicity. The caller is responsible for sparse causality.

Pass `kv_indices` as `[B, T, K]` for one list per token, or `[B, Hkv, T, K]` for one
list per KV head and token. Query head `h` reads the list and both pools at KV head
`h // (H // Hkv)`. This includes MHA (one list per query head); different lists within a
single GQA group are not supported. For MQA, `[B, 1, T, K]` is equivalent to the shared form.
Both Triton and CuTe general support per-KV-head lists in forward and backward. The route
axis controls selection even when the KV tensors are expanded views with zero head stride.
When using packed inputs, keep the batch axis (`[1, Hkv, T, K]`); each route uses the same
document boundaries and its own document-local selections.

Inputs can be either:

- a **Tensor**, used directly for the query or KV operand; or
- a **two-tensor tuple** `(latent, rope)`, with an optional readability helper
  `RopePair(latent=..., rope=...)`.

The second component is already rotated by the model. It adds a score term, not a value term.

For each head at query position `t`, let `M_t` be the **multiset union** of:

- local positions `max(document_start, t - sliding_window_size + 1) <= j <= t`, including
  the current position; and
- valid sparse selections from every slot of that head’s list.

Each occurrence `i` supplies a key and a value `v_i` from its own pool. Duplicate sparse slots,
and local/sparse occurrences referring to the same tensor row, contribute separately:

```text
z_i    = scale * (query.latent · kv_i.latent + query.rope · kv_i.rope)
Z      = sum_{i in M_t} exp(z_i) + exp(s_h)
output = sum_{i in M_t} exp(z_i) * v_i / Z
LSE    = log(Z)
```

Bare tensors omit the rotary dot product. Without separate values, `v_i` is the key tensor
or the latent component of a paired key.
The optional per-head sink `s_h = attention_sink[h]` is **unscaled**: it adds only to the
softmax denominator and LSE, never to the value numerator. Without a sink, `s_h = -inf`.
A row with no real keys returns zero output and its sink logit as LSE, or `-inf` without a
sink. In particular, when `Z = 0`, output is defined as zero rather than dividing by zero;
that row's output-loss gradient contributions to all inputs are zero.

The same query pair attends to both pools; each pool provides its own rotary keys. A shared latent KV tensor's
gradient includes both its key and value contributions. The rotary components have separate
gradients. Tuple construction stores references only; it does not concatenate or copy tensors.
With `impl="reference"`, pass `local_v` and `sparse_v` to use independent values for bare or
split Q/K inputs. Values share each key pool's batch, KV heads and token count. The two value
pools share a feature width, which sets the output width. For example, QSA can score a
192-wide base plus a 64-wide rotary component and return 256-wide values. The Triton backend requires bare Q/K and equal key/value widths for the separate-value path;
the SM100-family CuTe general path also supports paired Q/K and unequal 64-aligned `V <= D <= 256`.

### DeepSeek-V4: bare tensors

DeepSeek-V4 applies RoPE within its shared 512-wide representation before calling attention,
and inverse RoPE to the corresponding output channels afterward. It uses bare tensors:

```python
from attn_gym.sparse import gather_attn

out = gather_attn(
    q,                   # [B, H, T, 512]
    local_kv,            # [B, 1, T, 512]
    compressed_kv,       # [B, 1, S, 512]
    indices,             # [B, T, topk]
    attention_sink=sink,
    sliding_window_size=128,
    scale=model_scale,
    cu_seqlens=cu_q,
    cu_seqlens_k=cu_k,
)
```

### GLM absorbed MLA: separate latent and rotary components

The non-rotary query must already be multiplied by the key up-projection. The shared latent
remains both a key component and the value; the extra rotary keys affect only the scores.

```python
import torch
from attn_gym.sparse import RopePair, gather_attn


def sparse_mla(q_latent, q_rope, kv_latent, k_rope, indices, cu_q, cu_k):
    return gather_attn(
        query=RopePair(q_latent, q_rope),    # [1, H, T, 512], [1, H, T, 64]
        local_kv=None,
        sparse_kv=(kv_latent, k_rope),      # [1, 1, S, 512], [1, 1, S, 64]
        kv_indices=indices,
        sliding_window_size=0,
        scale=1 / 16,  # GLM's original expanded QK width is 192 + 64.
        cu_seqlens=cu_q,
        cu_seqlens_k=cu_k,
    )


compiled_mla = torch.compile(sparse_mla, fullgraph=True, dynamic=True)
# out_latent = compiled_mla(q_latent, q_rope, kv_latent, k_rope, indices, cu_q, cu_k)
# out_latent: [1, H, T, 512]; the model then applies its value up-projection.
```

Paired inputs require an explicit `scale`, **including zero-width rotary pairs**: absorbing
the key projection changes the tensor width, not the model's attention scale. Bare tensors
retain their default inverse-square-root head-dimension scale. `local_kv=None` requires
`sliding_window_size=0`; it avoids packing an unused local pool. Each supplied pool must match
the query's bare/paired form, even when the local window is zero.

### Backends and compilation

Automatic fused selection prefers eligible native warpdrive CuTe MLA calls (and CuTe general
calls where Triton cannot run or falls back off its shared-KV schedule, including unequal
`V < D`, paired GQA/separate-V/wide-D, and bare shared-KV MQA at `D in {192, 256}`) on
SM100-family GPUs, otherwise it selects Triton. Nonempty paired FP16 calls are not supported
by either fused backend; use the reference implementation for those inputs.

Here `H` is the query head count, `D` the latent width, `R` the rotary width, and `W` the local
window size. All query/KV components must share a dtype and device; the optional sink can
also use FP32. Local and sparse pools must have the same KV head count, which must divide `H`.
On Triton, separate values or `1 < kv_heads < H` use the grouped schedule: SM100-family hardware,
BF16, equal `D = V <= 256` divisible by 16, unit KV feature strides, and `W <= 2048`. Explicit
`backend="cute"` (and automatic selection when Triton cannot run) routes eligible BF16 64-aligned
`0 < V <= D <= 256`, `R` in `{0, 64, 128}` shapes to the native warpdrive general kernels.
For a nonempty selection or local window the Triton call supports at most
65,535 query heads, the CUDA grid Y/Z limit. A batch with `batch_size * H > 65535` and `H <= 65535`
runs in batch slabs; it does not split a single sequence's heads.

| Input form | CuTe (native warpdrive MLA & general) | Triton |
|---|---|---|
| Bare tensors | SM100-family GPU, BF16: dedicated MLA path for `kv_heads = 1`, `V = K`, `1 <= H <= 128`, `D = 512`; general warpdrive path for GQA/MQA and separate/unequal values with 64-aligned `0 < V <= D <= 256` (`bwd_recompute_p=True`; auto-selected when `V != D`) | With shared values and one or `H` KV heads, the generic CUDA path supports FP16/BF16/FP32 with no fixed `D` or `W` eligibility bounds. A specialized BF16 shared-KV schedule requires `16 <= H <= 128` and uses the same GPU, `D`, `W`, and latent-stride constraints as nonempty pairs below, without rotary requirements. Other equal-width inputs use the grouped schedule above. |
| Nonempty `(latent, rope)` pairs (`R > 0`) | SM100-family GPU, BF16: dedicated MLA path for `D = 512, R = 64, kv_heads = 1, V = K, 1 <= H <= 128`; general warpdrive path for `R` in `{64, 128}`, 64-aligned `0 < V <= D <= 256`, any dividing `kv_heads`, and separate/unequal values (auto-selected when Triton cannot run) | Compute capability major >= 8 (Ampere or newer, including Hopper and SM120), BF16, one shared KV head, `1 <= H <= 128`, `D` in `{16, 32, ..., 128, 512}`, `R` in `{16, 32, 64, 128}`, `0 <= W <= 2048`; shared-schedule stride requirements below must hold. Head tiles are padded to at least 16 rows. No generic paired path. |
| Zero-width pairs (`R = 0`) | Same eligibility as bare tensors | Same eligibility as bare tensors with shared values, including grouped KV heads; rotary operands are omitted from the kernels and their gradients have empty feature dimensions. |

Zero-width pairs retain paired-form validation and require explicit `scale`; they do not gain
the bare-tensor default scale. Reference attention runs on CPU or CUDA and accepts any KV head
count dividing `H` for every form, without the fused backends' fixed feature/head bounds.
The generic Triton launcher does not define a universal maximum latent width: compilation and
device resource limits still apply, so its lack of a fixed bound is not a promise that every
positive width can launch.

**Layouts and dependency constraints:**

- The Triton shared schedule requires query latent feature stride 1, sparse latent KV feature
  stride 1, and, when `W > 0`, local latent KV feature stride 1. For multiple query heads,
  KV head strides must be zero; the public API expands shape-one shared KV to zero-head-stride
  views. A singleton head may retain its ordinary stride. The same head-stride rule applies to
  rotary KV, which need not have unit feature stride. Required query layouts are
  normalized by the launch path. Without a window, local operands are not read and do not
  restrict this schedule. These rules also govern the specialized bare-tensor schedule, except
  for the rotary requirements.
- Generic Triton uses stride-aware KV loads when a tensor-descriptor layout is unavailable;
  the shared schedule's unit-KV-feature-stride restriction does not constrain that bare or
  zero-width fallback.
- CuTe's eligibility predicate does not impose query/KV stride bounds. The warpdrive adapter
  preserves zero-copy 16-byte-aligned row-contiguous views and materializes only incompatible
  layouts. Attention sinks (including singleton strided views) and native forward/backward are supported
  via `cutlass.cute` with no external `flash-attn` dependency. The dedicated MLA path supports
  `1 <= H <= 128` and `bwd_recompute_p=True|False`; the general path requires `bwd_recompute_p=True`
  for training and ignores `rescale_threshold`.

Triton's grouped schedule (separate values or `1 < kv_heads < H`) uses dense tiles only for
shared lists. With `W = 0`, tiles of nearby queries whose selections fall in a short
span read every key and value row in that span, selected or not, and give unselected rows zero
probability. Zero times NaN or Inf is still NaN, so a non-finite unselected row near selected
ones can make those queries' outputs and gradients NaN. Zero-fill fixed-capacity pool padding
rather than leaving it NaN.

With `local_kv=None`, Attention Gym passes the latent and rotary sparse pools as separate
operands without concatenating components or packing the pools. Eligible native layouts avoid
pool copies; the adapter normalizes only incompatible layouts. Supplying a local pool packs
both pools into the candidate order. When `W = 0` and the sparse slot count is zero, fused
attention instead uses the common trivial-empty path: zero output, sink-inclusive LSE, no
attention kernel launch, and deterministic zero output-loss gradients, independent of backend
kernel eligibility.

Both forward and backward support `torch.compile(fullgraph=True)`; static-shape CUDA Graph
training replay is supported, including Inductor's `mode="reduce-overhead"`. Tensor metadata
is guarded; device and installed CuTeDSL capabilities are constant for a compiled graph.

Use `kernel_options={"backend": "cute"}` or `{"backend": "triton"}` to require a backend;
launch errors propagate without retrying another backend. The CuTe backend defaults to `bwd_recompute_p=True`, recomputing probabilities in backward;
set it to `False` to save them on the dedicated MLA path (general CuTe training rejects `False`).
LSE can be requested with `return_aux=AuxRequest(lse=True)` and is nondifferentiable on fused
backends. Selection itself remains nondifferentiable.

**CuTe inference rescaling.** `kernel_options={"rescale_threshold": 6.0}` is the default,
matching FlashMLA. The threshold `T` is a finite, nonnegative float64-range number
(`0.0 <= T <= sys.float_info.max`) in log₂ units. On eligible gather4 inference calls
(CuTeDSL 4.8+, `65 <= H <= 128`, uniformly pitched KV and aligned index rows), two numerical
changes apply relative to the sequential two-CTA inference schedule:

1. **Dual-partial QK reduction:** the single-gather schedule sums two 256-wide partial dot
   products per key rather than a sequential 512-wide reduction, changing floating-point
   association (including on adversarial cancellation patterns).
2. **Delayed accumulator rescaling:** a warp rescales the running sum and output only when
   any head's maximum rises more than `T` log₂ units above its current softmax center, which
   changes rounding and can overflow large values before normalization.

**Use `0.0` to restore exact per-block rescaling and the sequential two-CTA reduction** on
those shapes. Training (gradients required), saved-P requests (`bwd_recompute_p=False` or
native `return_p=True`), `batch_invariant=True`, other CuTe layouts, Triton and
`impl="reference"` validate the option but do not delay rescaling.

In a GB300 prototype sweep, `6.0` matched FA4's `8.0` throughput while leaving four times as
much BF16 headroom. Before normalization a weight can reach `2**T` instead of 1. In a
power-of-two sweep with `m` equal same-sign payloads at an integer rise `T`, the observed
finite BF16 limit was `BF16max / (m * 2**T)` (first overflowing powers of two at `T=6`:
`2**122` for one payload and `2**112` for 1024). This describes that measured sweep, not a
general guarantee for arbitrary scores or sums; even exact rescaling cannot prevent overflow
in the dot product or a large sum of values.

Both fused backends support `torch.use_deterministic_algorithms(True)`. General CuTe backward,
including per-KV-head routing, then accumulates into private FP32 worker slices and reduces
those slices in ascending worker order instead of scattering with unordered atomics.
The native warpdrive CuTe sparse MLA backward uses a bitwise-deterministic reduction in fixed FP32 order —
stable per-occurrence reduction (building an on-device inverse index and collapsing aligned
1024-occurrence runs of the same key before final summation) for eligible fixed-length sparse
inputs within the 16 GiB gradient-scratch cap, and per-worker private-slice reduction
otherwise — and automatically chunks the transient BF16 `dS` workspace to `<= 4 GiB` (with a
one-token floor) across query tokens and batches on long sequences (leaving occurrence-eligible
inputs single-chunk, and capping coexisting token-chunked `dV`+`dK` deterministic partials so
peak `dS`+gradient scratch never exceeds the unchunked path), while Triton switches to pinned configurations and output-owned sparse reduction.
The Triton kernels autotune by default, and their candidates differ in floating-point order,
so the winner picked by timing decides the output bits. Deterministic algorithms, or
`kernel_options={"autotune": False}`, launch each Triton kernel's pinned configuration
instead (see [Determinism](determinism.md#autotuned-kernels)). Triton shared-KV backward uses
atomic sparse-gradient accumulation by default, including paired rotary inputs. Enabling
deterministic algorithms selects an output-owned reduction in both strict and warn-only mode.
With nonempty rotary components, deterministic backward builds a reverse query map and FP32
per-head gradient partials, then reduces the heads in a fixed order.
The output-owned sparse backward path chunks along sparse key positions so FP32 partial buffers
target 128 MiB, with a floor of one key position across all batches. Cases whose full FP32 partial
buffer fits within 128 MiB execute in a single sparse kernel launch. Reverse-map storage and window
scratch remain separate from this partial-buffer budget.

For per-KV-head lists, Triton builds inverse maps independently for each batch and KV head.
Tied-value MHA saves a query list and offsets per route. Grouped backward rebuilds compacted
selections and either accumulates with FP32 atomics or inverts those selections into ordered
query/key-mask pairs per key tile. Deterministic mode always uses the latter, including when
it is enabled after an eager forward. Duplicate selections contribute once per occurrence.
PyTorch does not allow changing deterministic mode between a compiled forward and its backward.

::: attn_gym.sparse.gather_attn.gather_attn


## Paged sparse decode

`paged_sparse_decode` runs decode attention directly on paged KV caches. Its default non-batch-invariant kernel
translates sequence-local block ids into physical pages and slots, without allocating an
expanded entry list or physical-address list per step. See the
[API reference below](#attn_gym.sparse.paged_decode.paged_sparse_decode) for the full key-set,
query-position, shared/separate window, and attention-sink contracts.

For `N` packed query rows, `indices` is either `[N, K]` (shared) or `[N, Hkv, K]` (one block
list per KV head). As in gather attention, `[N, 1, K]` is equivalent to shared routing for MQA.
Both Triton and CuTe support either layout in regular and batch-invariant decode. Triton uses
its row or split producer rather than shared-list query tiles for per-KV-head selections.
The page tables and sequence lengths remain per sequence. Each query head uses the same KV
head for its sparse list, translated cache entries and window.

`topk_length` is contiguous int32 on the query device, shaped `[N]` for all routes or
`[N, Hkv]` for explicit per-KV-head lists. Clamp each length to `[0, K]` (default `K`)
**before** filtering invalid IDs or expanding blocks. Padding consumes slots and repeated
blocks contribute repeatedly. Shared lists accept only the shared budget.

```python
from attn_gym.sparse import PagedKV, paged_sparse_decode

kv = PagedKV(key_cache, value_cache, block_table)
# K/V feature widths may differ; block_table maps logical pages to physical page ids.
out = paged_sparse_decode(
    query,              # [tokens, heads, head_dim]
    kv,
    indices,            # int32 [tokens, topk] logical block ids
    cu_seqlens_q,       # int32 [num_sequences + 1]
    seqused_k,          # int32 [num_sequences], key counts within the window source
    topk_length=topk_length,  # optional int32 [tokens]: prefix lengths to read
    index_block_size=4,
)
```

| Model | Mapping |
|---|---|
| Qwen QSA | compressed-block ids, `index_block_size=4`, `window_size=0`, separate K/V, GQA |
| DeepSeek V3.2 DSA | token ids, `index_block_size=1`, values as `key_cache[..., :512]` |
| DeepSeek V4 / V4.1 | compressed-entry ids into `kv`, raw cache as `window_kv`, `window_size=128`, `attention_sink` |

### Reusing K/V during prefill

On SM100-family GPUs, eligible BF16 Triton prefills with shared lists and a shared cache reuse K/V across queries.
The GPU checks each query’s selection before its causal window. If every earlier block appears
once, the query attends to the full prefix. If some are missing, their values are masked out.
If an earlier block appears twice, the per-row kernel counts it twice, as usual. No caller flag
or host-side check is needed. The tile can sum in a different order; batch-invariant attention
keeps its original order.

### Implementations

- `impl="reference"` materializes each row's key sets on CPU or CUDA as a correctness oracle.
  It accepts head dimensions outside the fused kernel's restrictions below.
- `impl="fused"` (default) runs Triton, or the warpdrive (CuTe) kernel on eligible inputs
  where Triton cannot run or warpdrive measured faster on GB300: head dimensions that are not
  powers of two (576/512) or more than 32 query heads per KV head at `head_dim = 512`;
  `head_dim = 512` with more than one query row, at least 64 keys per row and 8192 row-keys
  (1.1-2.3x); and `head_dim = 128` prefill that Triton would run as query tiles over at least
  2048 selected entries (1.5-4.7x). Triton stays faster for D128/D256 decode, single-row or
  lightly loaded D512, and D256 prefill: the warpdrive gather issues 16-byte `cp.async`
  copies through the LSU at about 45 GB/s per CTA. Routing reads only tensor metadata and
  imports CuTeDSL only once it chooses warpdrive. Without CuTeDSL, either list layout uses Triton
  where supported.
  `kernel_options={"backend": "cute"}` or `{"backend": "triton"}` overrides the choice, and
  `"cute"` raises for ineligible inputs. The warpdrive kernel
  (`attn_gym/sparse/paged_decode/impl/warpdrive.py`) needs an SM100-family GPU, BF16, head
  dimensions that are multiples of 64 with `head_dim <= 576` and
  `head_dim_v <= min(head_dim, 512)` (so DeepSeek V3.2's 576/512 latent runs fused), and 16-byte
  aligned query and cache rows. With `batch_invariant=True`, `backend="cute"` (and automatic
  selection for shapes Triton cannot run, such as `head_dim=576/head_dim_v=512`) runs the shared
  unsplit `WarpdriveBatchInvariantAttnKernel` (`attn_gym/sparse/_warpdrive_batch_invariant.py`).
  Without `batch_invariant`, each CTA gathers 128 entries per step with `cp.async` into swizzled
  SMEM and runs QK and PV on `tcgen05` with the query heads in the MMA's N dimension; small grids
  split each row's blocks and merge the FP32 partials in ascending split order. Batch, query
  length, page size, index block size and topk are runtime values. It does not reuse K/V across
  prefill queries.
- The Triton backend runs a producer and, when splitting, a merge kernel on CUDA.
  The producer launches over packed query rows and looks up each row’s request in
  `cu_seqlens_q` on the GPU. The same CUDA Graph can replay different mixtures of prefill and
  decode at fixed capacities without a host-side length bound.
  To migrate an existing call, drop the `max_seqlen_q` keyword; do not compute a replacement.
  It supports `torch.compile(fullgraph=True, dynamic=True)` and CUDA graph capture. Batch,
  sequence count, split count, sparse capacity, and block-table widths are runtime values.
  Tile width and warp count depend on the number of (row, KV head) pairs, head dimensions,
  and sparse budget. With fixed head dimensions and sparse budget, varying batch size uses
  at most three producer tile configurations.

  Each split stores an unnormalized weighted-value sum, exponential sum, and maximum. The
  merge rescales these to a common maximum and normalizes once; a single split writes the
  result directly. The kernel needs FP16/BF16 inputs, power-of-two head dimensions of at
  least 16, and at most 16K elements in `padded_group * max(head_dim, head_dim_v)` per KV head.
  Here `padded_group` is the number of query heads per KV head, rounded up to a power of two
  of at least 16 (for example 64 x 256 or 32 x 512). Quantized caches (FP8/FP4 DeepSeek
  formats) are not supported yet. On SM100-family GPUs with BF16 inputs, the warpdrive backend
  above runs some shapes outside these limits, such as DeepSeek V3.2's 576-wide latent;
  elsewhere they need the reference path.

The fused backend accepts caches with a contiguous feature dimension and arbitrary outer strides,
including layouts whose relative offsets require int64 addressing. With other compile-time
choices fixed, sparse capacities within the same tile and offset-width classes reuse the producer
kernel; the merge specializes on a power-of-two split bucket. Oversized positive block ids are
masked out before block-to-entry multiplication can overflow.

To benchmark `paged_sparse_decode` on your hardware, run
`benchmarks/sparse/paged_sparse_decode_benchmark.py`. Pass `--cold` to evict K/V from L2 before
each call (measuring HBM bandwidth utilization), `--json <path>` to save results, and
`--peak-bandwidth-tbps` / `--measured-bandwidth-tbps` to calibrate the `SOL us` bandwidth-only
speed-of-light estimate:

```bash
python benchmarks/sparse/paged_sparse_decode_benchmark.py \
  --heads 6 --kv-heads 1 --context 32771 --cold \
  --vllm-root /path/to/vllm --peak-bandwidth-tbps 8 \
  --json paged_decode_cold.json
```

::: attn_gym.sparse.paged_decode.paged_sparse_decode
