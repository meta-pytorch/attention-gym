# Examples

[Back to warpdrive](index.md)

Start with GEMM for the basic handoff; use the other examples for the feature you need.
These are teaching kernels with the input limits below, not drop-in replacements for every
PyTorch or FA4 feature.

| Start here to… | Source | Guide |
|---|---|---|
| Write a basic GEMM | [gemm.py](https://github.com/meta-pytorch/attention-gym/blob/main/attn_gym/warpdrive/examples/gemm.py) | [GEMM](#gemm) |
| Add persistent scheduling and CTA clusters | [persistent_gemm.py](https://github.com/meta-pytorch/attention-gym/blob/main/attn_gym/warpdrive/examples/persistent_gemm.py) | [GEMM](#gemm), [tile boundaries](#tile-boundaries) |
| Handle grouped GEMM and ragged groups | [grouped_gemm.py](https://github.com/meta-pytorch/attention-gym/blob/main/attn_gym/warpdrive/examples/grouped_gemm.py) | [Grouped GEMM](#grouped-gemm) |
| Build attention with multiple consumers | [fa4_fwd.py](https://github.com/meta-pytorch/attention-gym/blob/main/attn_gym/warpdrive/examples/fa4_fwd.py) | [Forward](#attention-forward) |
| Study attention backward and overlapping lifetimes | [fa4_bwd.py](https://github.com/meta-pytorch/attention-gym/blob/main/attn_gym/warpdrive/examples/fa4_bwd.py) | [Backward](#attention-backward) |
| Consume a device-built work list | [packed_work.py](https://github.com/meta-pytorch/attention-gym/blob/main/attn_gym/warpdrive/examples/packed_work.py) | [Scheduling](scheduling.md) |
| Decode one token with split KV | [fa4_decode_swapab.py](https://github.com/meta-pytorch/attention-gym/blob/main/attn_gym/warpdrive/examples/fa4_decode_swapab.py) | [Decode](#single-token-decode), [shared KV](#shared-kv-ring) |
| Schedule a Qwen3-0.6B decode step with persistent CTAs | [qwen_megakernel](https://github.com/meta-pytorch/attention-gym/tree/main/attn_gym/warpdrive/examples/qwen_megakernel) | [Qwen3 decode megakernel](#qwen3-decode-megakernel) |
| Mix managed and raw synchronization | [raw_interop.py](https://github.com/meta-pytorch/attention-gym/blob/main/attn_gym/warpdrive/examples/raw_interop.py) | [Dropping down](dropping-down.md) |
| Reuse CUTLASS or FA4 tile orders | [external_maps.py](https://github.com/meta-pytorch/attention-gym/blob/main/attn_gym/warpdrive/examples/external_maps.py) | [External tile orders](scheduling.md#external-tile-orders-subclass-workmap) |
| Visualize which CTA runs each item | [schedule_views.py](https://github.com/meta-pytorch/attention-gym/blob/main/attn_gym/warpdrive/examples/schedule_views.py) | [Tracing](tracing.md#see-which-cta-runs-what) |

The GEMM and FA4 `bench_*.py` drivers warm up and capture each variant on a side stream, then
rotate which variant replays first in each round. Compare variants from the same run. With
`--output`, the GEMM drivers save the GPU and per-round medians; the FA4 drivers also save
package versions, source hashes and every replay sample.

## GEMM

```python
import torch
from attn_gym.warpdrive.examples.gemm import gemm

a = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16)
b = torch.randn_like(a)
d = gemm(a, b)  # A @ B.T
```

To use a persistent two-CTA kernel:

```python
from attn_gym.warpdrive import ClusterLaunchControl, CtaPair
from attn_gym.warpdrive.examples.persistent_gemm import persistent_gemm

d = persistent_gemm(a, b, schedule=ClusterLaunchControl(), cluster=CtaPair())
```

```text
load A/B -- ab ring --> MMA -- acc ring --> epilogue writes A @ B.T
```

Both wrappers require:

- BF16 `a: (M, K)`, `b: (N, K)` on one CUDA device; contiguous and 16-byte aligned.
- K and N multiples of 8.
- Optional `out`: BF16 `(M, N)`, same device, contiguous, 16-byte aligned, disjoint from
  both inputs. Empty outputs return early; K=0 writes zeros.

`PersistentGemm` defaults to two accumulator stages: the next mainloop can use one while
the epilogue drains the other. All stage choices must fit SMEM and TMEM.

### Keep A across output tiles

Pass `reuse_a=True` when a persistent worker visits several columns of the same tile row in
succession. The choice is static; M, N and K stay dynamic. For example, with four M tiles
and 76 CTA pairs, plain `Raster()` and `StaticPersistent()` step by 76 items, so each pair
keeps the same row:

```python
from attn_gym.warpdrive import Raster

a = torch.randn(1024, 640, device="cuda", dtype=torch.bfloat16)
b = torch.randn(16384, 640, device="cuda", dtype=torch.bfloat16)
d = persistent_gemm(a, b, cluster=CtaPair(), mapping=Raster(), max_ctas=152,
                    tile_n=128, ab_stages=4, reuse_a=True)
```

Each CTA uses four 8 KiB B stages here. Of the 192 KiB input budget that leaves ten 16 KiB
A tiles, enough for K up to 640. Larger K streams A and B by ring stage as usual. The default
mapping (`Raster(swizzle=8)`) and dynamic schedules need not repeat a row. Reuse is off by
default: check the actual assignment and benchmark the cost of a shallower pipeline.

When A fits, the loader writes A by K tile instead of ring stage. A row change loads both
operands; a repeat loads only B. Every CTA sees the same row changes and takes the same
stages. [Variable bytes](channels.md#variable-bytes) counts the full destination tiles,
including multicast contributions; the layer doubles the count for a pair. The TMA check
reports these runtime counts as `unverified`.

MMA waits for the stage carrying each new A tile before its first read. If a read happens
at epoch `e`, the loader waits for its completion at `e + ab_stages`, including all multicast
readers. The next write of that A tile is at least `ceil(K / 64)` epochs later. When that's
less than a ring lap, the loader drains the ring with `ab.tail()` before changing rows.

### Choose the tile width

**Do not copy a fixed `tile_n` into your kernel.** The launch ends with its busiest cluster, which
runs `ceil(tiles / clusters)` tiles. Just past a multiple of the cluster count, a whole extra round
runs for a few tiles. For M=2048, N=4480 on 76 CTA pairs:

| `tile_n` | Tiles | Rounds | Columns on the busiest pair |
|---|---|---|---|
| 224 | 8 x 20 = 160 | 3 (the third runs 8 tiles) | 672 |
| 160 | 8 x 28 = 224 | 3 (the third runs 72 tiles) | 480 |

`persistent_gemm()` calls `balanced_tile_n()`, which picks the width from 128 to 256 that minimizes
`rounds * (tile_n + 16)`; the 16 columns stand for the fixed cost of a tile. An explicit `tile_n`
overrides it. Dynamic schedules need it too: they move tiles between CTAs but cannot split one.

CTA pair on a GB200, µs per call: median [lowest, highest] of the interleaved rounds.

| M x N x K | `tile_n=224` | Chosen width | Its time | Speedup |
|---|---|---|---|---|
| 2101 x 1960 x 4096 | 39.2 [37.4, 41.9] | 256 | 26.1 [23.9, 28.8] | 1.50x |
| 2048 x 4480 x 2048 | 38.2 [35.8, 43.2] | 160 | 29.0 [27.0, 31.0] | 1.32x |
| 4179 x 2984 x 2048 | 46.4 [45.0, 48.1] | 256 | 41.3 [39.7, 42.5] | 1.13x |
| 11002 x 15976 x 1024 | 290.2 [288.8, 297.8] | 256 | 292.3 [276.1, 301.6] | 0.99x |
| 4096 x 4096 x 4096 | 108.8 [107.4, 110.3] | 224 | same kernel | 1.00x |

These include the best and the worst of the 24 shapes timed; the geometric mean over all 24 is
1.11x. Two copies of the same kernel differed by up to 9%, so ignore small differences.

If you adapt this kernel:

- Count tiles and clusters the way your kernel launches them, including `max_ctas`.
- The 16 is not delicate: values from 12 to 48 did about equally well here. Time every width on a
  few shapes if your epilogue is much heavier.
- Each width is a separate compile, so keep the list short, and warm up the widths you need before
  capturing a CUDA graph.
- Setting the width at run time, so that tiles differ by at most 32 columns, was no faster on average
  in a prototype. It also needs raw MMA instructions.

<details markdown="1">
<summary>Tile choices, benchmarks and buffer reuse</summary>

For two pairs sharing A along N, pass `cluster=Cluster(2, 2, pair=True)`; see
[clusters](clusters.md#larger-clusters).

To compare configurations, benchmark them:

```bash
python -m attn_gym.warpdrive.examples.bench_persistent_gemm \
  --variants mm single pair pair_n256 pair_clc --output persistent_gemm.json
```

Variants are `mm` (`torch.mm`), `single`/`pair` with optional `_late` (`early_release=False`),
`_clc`/`_atomic` schedules, `_acc1` (`acc_stages=1`) and `_n<tile_n>` (default: chosen for the
shape).

### Tile boundaries

Two accumulator buffers let MMA and epilogue overlap. `Umma` publishes asynchronously;
the epilogue can return TMEM as soon as its final read completes:

```text
early_release=True:   last tcgen05.ld -> wait::ld -> release TMEM -> SMEM/TMA store
 early_release=False: last tcgen05.ld -> SMEM/TMA store -> wait::ld -> release TMEM
```

`early_release=True` is the default. It changes **when TMEM is reusable**, not when the
output store finishes. It matters where the epilogue is long relative to the mainloop
(short-K pairs); the second accumulator stage matters more, most where the epilogue is as
long as the mainloop.

Work-ring scope is a tile-boundary cost too: ordering peer reads before rank 0's next remote
`st.async` refill requires `remote_scope="cluster"` (paired cluster-scope remote releases and
cluster-scope acquire waits; PTX ISA 9.5 §9.7.15.16.19 Example 4). On SM103, cluster-scope
remote releases emit `MEMBAR.ALL.GPU` in SASS (draining in-flight GMEM traffic on whichever warp
executes them), whereas cluster-scope acquire waits emit predicated `CCTL.IVALL`. Broadcast
schedules therefore relay peer items through the otherwise-idle peer scheduler warp (`work.relay`
over `work_cluster`, [scheduling](scheduling.md)), keeping worker roles (`load`, `mma`, `epilogue`)
on CTA-local `work_ring` with zero worker `MEMBAR.ALL.GPU` releases (matched GB300
`PersistentGemm(tile_n=256, ClusterLaunchControl)` CUDA-graph medians vs direct worker cluster
releases: `4096×4096×256` 11.00 vs 13.10 µs (−16.0%) on `CtaPair` and 11.06 vs 13.26 µs (−16.6%)
on `Cluster(2,2,pair=True)`; `4096×4096×1024` 23.30 vs 23.67 µs (−1.6%) and 24.32 vs 24.72 µs
(−1.6%)).

</details>

## Grouped GEMM

```python
from attn_gym.warpdrive.examples.grouped_gemm import grouped_gemm

a = torch.randn(4096, 7168, device="cuda", dtype=torch.bfloat16)  # the experts' rows, concatenated
b = torch.randn(8, 2048, 7168, device="cuda", dtype=torch.bfloat16)  # one (N, K) weight per expert
offsets = torch.tensor([700, 700, 1500, 2100, 2100, 3000, 4000, 4096], device="cuda", dtype=torch.int32)
out = grouped_gemm(a, b, offsets)  # out[s_g:e_g] = a[s_g:e_g] @ b[g].T
```

`offsets` contains **end rows**, not sizes (`torch._grouped_mm` calls it `offs`):

```text
offsets = [700, 700, 1500, ...]
group 0: rows [0, 700)      group 1: empty      group 2: rows [700, 1500)
```

**Inputs and limits:**

- `a: (total_M, K)`, `b: (G, N, K)`, BF16; GEMM's device, contiguity, alignment and
  K/N-multiple-of-8 limits apply.
- `offsets: (G,)`, contiguous int32 on the same device; nonnegative, nondecreasing,
  at most `total_M`, and unchanged during execution. Values are read only on-device.
- `total_M + (G + 1) * 256` must fit int32. `out` must not overlap `a`, `b` or `offsets`.
- Empty/arbitrary-size groups are allowed; rows past `offsets[-1]` stay untouched. Invalid
  offset values are clamped to the previous end and A's end: wrong rows, but in bounds.

One compiled kernel handles dynamic `G`, `total_M`, `N`, `K` and routing. Options are
`schedule` (default `StaticPersistent()`), `cluster` (`SingleCta()` or `CtaPair()`),
`max_ctas`, `tile_n`, `ab_stages`, `acc_stages`, `c_stages`, `epi_tile_n` and `roles`.

<details markdown="1">
<summary>How grouped work, loads and stores are handled</summary>

**Finding work.** At most `active = min(total_M, G)` groups can be nonempty. The first tile
of each needs one row; each additional tile needs `tile_m` more. The host therefore reserves
`active + (total_M - active) // tile_m` m-tiles without reading offsets. `GroupedTiles`
numbers real tiles back to back, dropping only indices after the last tile. Its
[decode state](scheduling.md#decode-state) carries the prefix-sum walk between items,
loading one group end per warp lane on a miss. A warp prefix sum of the 32 tile counts
and a ballot identify the group that owns the requested tile. Consecutive real-tile indices
keep dropped entries from unbalancing static units' strided sequences.

**Skipping empty A boxes.** A uses one descriptor plus `cute.domain_offset`. For each K tile,
load only the 32-row boxes intersecting the group. A partial box counts in full. B is
`(N, K, G)`, with group as a TMA coordinate. Both CTAs in a pair load their half of B even
when the peer has no A rows. They pass the same [byte count](channels.md#variable-bytes) to
`produce`: half the pair's combined A and B bytes. For 129 rows, for example, the leader loads
four A boxes and the peer one. The runtime count leaves the TMA check `unverified`.

**Stopping stores at a group boundary.** MMA reduces over K, not across rows. A skipped row
can hold a stale NaN, and the last loaded box can include rows of the next group. Neither can
affect a result in a different row. The output stores through a
[ragged TMA](dropping-down.md#ragged-tma-clip-at-segment-ends) descriptor based at the
output, which clips a store box at the group's end. Each item of a group ending before row
128 (one store box) stores through its own copy of the descriptor, clipped at the group's end,
that its store warp writes to a global slot.

</details>

**Choosing a cluster.** Small skewed groups waste rows in 128-row tiles; a pair's 256-row
tiles waste about twice as many, so `CtaPair()` pays only with few groups and large N.

```bash
python -m attn_gym.warpdrive.examples.bench_grouped_gemm --output grouped_gemm.json
```

The default shapes use skewed routing with 1/8 of the experts idle. To measure sparse work
lookup, pass `--sparse-decode --variants single`: 32 rows route to 256 experts at N=256, K=128.
The bench also compares `torch._grouped_mm`, a `torch.mm` loop, Inductor's Triton template and
FlexGEMM's QUACK backend (`--help` lists variants).

## Attention forward

```python
from attn_gym.warpdrive.examples.fa4_fwd import fa4_fwd

out, lse = fa4_fwd(q, k, v)
```

This teaching kernel computes **unmasked attention** using `flash_attn.cute` and `quack`
helpers. It does not implement the full FA4 API.

| Input/output | Contract |
|---|---|
| Q/K/V | BF16 `(batch, seqlen, heads, head_dim)`, contiguous, 16-byte aligned, one CUDA device |
| Dimensions | Head dimension 64 or 128; matching batch/head counts; K and V shapes match |
| Sequence lengths | Positive key length divisible by `tile_n` (128 or 64); ragged Q allowed |
| O / LSE | O has Q's shape; LSE is fp32 `(batch, heads, seqlen_q)`, natural-log units |
| Not supported | Varlen or GQA |

The tiling needs `2 * (tile_n + head_dim) <= 512` TMEM columns. Wrapper checks are not a
complete validator of rank, head dimension or device requirements; enforce the full contract
in another wrapper.

Use `schedule=` to choose a schedule and `mapping=` to choose the tile order: `Raster` or a
custom `WorkMap`, including [external tile orders](scheduling.md#external-tile-orders-subclass-workmap).
Override warp placement and register budgets with
[`roles={...}`](roles.md#choose-placement-in-the-constructor).

`tile_n=64` halves the K/V tile; `rescale_threshold` controls FA4's lazy rescale. Head dimension
comes from the tensors. See [configuration](configuration.md) for all options and fixed choices.

Compare `StaticPersistent()` (FA4's default) with `ClusterLaunchControl()` on your workload;
they can launch different numbers of CTAs.

K/V share channel-bound SMEM. The constructor-only `overlap_o_q=True` also reuses Q's bytes
for epilogue SMEM; `fa4_fwd` does not expose it. This requires a non-persistent schedule
(`OneShot()` among built-ins). Persistence would need an epilogue-to-load ordering edge:
**sharing an address does not create a handoff**.

### Hardware row max on SM103

```python
from attn_gym.warpdrive import ClusterLaunchControl, CtaPair

out, lse = fa4_fwd(
    q,
    k,
    v,
    cluster=CtaPair(),
    schedule=ClusterLaunchControl(),
    split_p=True,
    use_ldred_rowmax=True,
)
```

`use_ldred_rowmax=True` combines score loading and maximum reduction with `tcgen05.ld.red`:

```text
128 scores -> four 32-column hardware maxima -> existing software row-max updater
```

- SM103-family targets only (SM103 and SM107); an SM100 target raises `ValueError`. Default is false, retaining the software path.
- Rescale threshold, exponentials, BF16 P conversion and row sums are unchanged, including
  fast-exp2's flush-to-zero rescale behavior.
- Tests compare O/LSE bitwise: ragged Q, nonuniform scales, repeated launches, persistent
  wraps, and subnormal rescale amplified by large finite V. SASS and wrapper kernel-name
  checks verify that the hardware path runs.
- `LDTM.STAT.x32.MAX.F32` replaces the software path's maximum reduction without reducing
  the score bytes loaded.

```bash
python -m attn_gym.warpdrive.examples.bench_fa4_fwd --shape 0 --output fa4_fwd.json
```

Shapes 0-2 are `(batch, heads, length)` `(4,16,4096)`, `(2,16,8192)` and `(8,16,1024)`, head
dimension 128, non-causal; variants are CLC split-P with software and hardware max, static
with hardware max, and FA4's default. `--profile` warms every variant and profiles one forward
each between CUDA profiler start/stop (`ncu --profile-from-start off`).

## Attention backward

```python
from attn_gym.warpdrive import CtaPair
from attn_gym.warpdrive.examples.fa4_bwd import fa4_bwd

dq, dk, dv = fa4_bwd(q, k, v, out, dout, lse, causal=False)  # FA4's 1-CTA kernel
dq, dk, dv = fa4_bwd(q, k, v, out, dout, lse, causal=False, cluster=CtaPair())  # FA4's default
```

This example ports both head-dimension-128 kernels from FA4's `flash_bwd_sm100.py`. The
1-CTA path is `FlashAttentionBackward` (FA4's `disable_2cta` option); `cluster=CtaPair()`
selects `FlashAttentionBackward2Cta`, FA4's default.

```text
FA4 preprocess -> warpdrive main kernel -> FA4 dQ postprocess
  dPsum = rowsum(dO * O)
  LSE_log2 = LSE * log2(e)
  zero fp32 dQ accumulator
```

**Inputs and limits:**

- BF16 `(batch, seqlen, heads, 128)` inputs, contiguous, 16-byte aligned, one CUDA device;
  matching batch/head counts, no GQA. Forward LSE: fp32 `(batch, heads, seqlen_q)`.
- Arbitrary sequence lengths: TMA zero-fills partial loads, keys past `seqlen_k` are masked,
  and dK/dV stores are clipped. `causal=True` is bottom-right aligned.
- No varlen, paging, block sparsity, score mods, softcap or deterministic mode.

<details markdown="1">
<summary>Role layout, cross-CTA exchange and design notes</summary>

**1-CTA.** Each `OneShot()` item is a 128-key tile. `Raster()` over `(n_blocks, heads, batch)`
matches FA4's `SingleTileScheduler` order. Four roles use 14 warps: reduce 0–3, two compute
warpgroups 4–11 sharing each tile, MMA 12, load 13. Eleven channels (seven with `Warps`
sides) pipeline five MMAs per tile through overlapping handles, three TMEM aliases and two
SMEM epilogue overlaps.

**2-CTA.** A pair owns a 256-key item and the leader issues `CtaGroup.TWO` MMAs; a fifth role,
the relay warp 14, joins them. S^T, dP^T, dV and dK keep their rows in their CTA, so the compute
warps and epilogue are the 1-CTA code (shared helpers). The other operands split differently
across the pair: Qt, dOt and Kt are separate TMA loads, and dQ = dS K needs each CTA's dS for
the other's query rows:

```text
compute (CTA r): dS^T for its 128 keys x 128 queries
   own query half  -> own sdS, key block r
   peer's half     -> sdSx --cp.async.bulk.shared::cluster--> peer's sdS, key block r
                                     completes on peer's xchg barrier (armed by thread 0)
compute (CTA r): sdS written and S_{t+1} read -> local xchg (8 warps + peer copy)
relay (CTA r):   wait xchg -> ds full (leader, 2 relay arrivals) -> leader issues dQ_t
```

Thirteen channels (those with an MMA side pair-scoped), one raw barrier, and TMEM S / dV / dP /
dK with P over S, dS over dP and this CTA's 64 dQ columns over S's tail. Both
[class docstrings](https://github.com/meta-pytorch/attention-gym/blob/main/attn_gym/warpdrive/examples/fa4_bwd.py) map channels, TMEM and MMA order.

Design points worth reusing:

- **Read the next epoch before owning it.** S_{t+1} needs Q_{t+1} while dK_t still holds Q_t:
  the port uses `q.peek()` and `preview.view("Q", read=True, by="umma")`, and the next
  `q.wait()` owns that epoch ([previews](channels.md#previews)). The 2-CTA kernel previews dO
  the same way.
- **Defer a commit past the loop's back edge** with `commit(signal=False)` and a raw arrival
  after S_{t+1}'s load (FA4's "dS_t is published once S_{t+1} is read"). The handle still closes
  in its opening region; only the raw signal is deferred.
- **Arrive once per warp.** `Warps` sides synchronize readers before electing an arrival.
- **Two Q stages are required:** with one, S_{t+1} waits for a load that needs Q_t's release.
- **Write the peer's dS straight to SMEM** once the ds acquire guards it, and acquire ds only
  after both dS stages are in TMEM.
- dQ reduce and dK/dV epilogues order SMEM staging with declared `NamedBarrier`s and
  `bulk_commit_group`/`bulk_wait_group`, as in the persistent GEMM epilogue.
- The pair's dS exchange is raw: compute thread 0 arms the peer's `xchg` mbarrier
  (`mbarrier.arrive.expect_tx` on the peer) and issues `cp.async.bulk.shared::cluster`; the relay
  waits with a hand-kept phase. The eight local compute warps also arrive on `xchg` after
  reading S. Only the relay publishes this CTA's sdS to the leader, so `ds` overrides its
  full count to two. The relay's acquire of the local releases carries the stores through
  its own release (PTX ISA 9.5 §8.9.5). The next `ds.acquire()` waits for dQ before reusing
  sdS, sdSx or `xchg`.
- See [alias checks](guarantees.md#aliases) when reading reports for peeled iterations and
  pair storage.

</details>

### Correctness

dK and dV are bit for bit FA4's results from the same kernel configuration (1-CTA against
`disable_2cta`, the pair against FA4's default), non-causal and causal, including ragged
lengths. dQ differs only by the order in which CTAs' TMA reduce-adds land in the fp32
accumulator (FA4 is not bitwise reproducible there either). All three match an fp32 autograd
reference within FA4's own error.
dK/dV are deterministic across launches; dQ is not, as in FA4.

```bash
python -m attn_gym.warpdrive.examples.bench_fa4_bwd \
  --output bwd.json  # add --causal for the causal rows
```

The bench graph-replays one whole backward call (preprocess, main kernel, postprocess) per
variant and times the main kernel with CUPTI.

## Single-token decode

```python
from attn_gym.warpdrive.examples.fa4_decode_swapab import fa4_decode

out, lse = fa4_decode(q, k, v, num_splits=8, seqused_k=lengths, splits_per_seq=counts)
```

This ports FA4's `flash_fwd_decode_sm100.py`. Swapping the MMA operands puts 128 KV tokens
along M and one KV head's query heads along N:

```text
S^T = K Q^T -> softmax -> P^T -> O^T = V^T P^T
```

| Input | Contract |
|---|---|
| Q | BF16, contiguous `(batch, 1, heads, d)` |
| K / V | BF16, contiguous `(batch, kv_len, kv_heads, d or d_v)` |
| Heads | Query heads divisible by KV heads, at most 32 per KV head |
| Dimensions | `d` divisible by K step (default 64); `d_v` divisible by 128. Defaults 128/128; 256 works for either |
| `seqused_k` | int32 per-sequence lengths; rows past the length must be finite—FA4's bounded V descriptor is not ported |
| `splits_per_seq` | int32 per-sequence counts, at most `num_splits`; caps splits as FA4's prepare kernel does |
| Not supported | Paging, varlen Q, masks, score mods |

`decode_partials` returns fp32 O `(splits, batch, 1, heads, d_v)` and LSE
`(splits, batch, heads, 1)` in FA4's combine layout. Splits past a sequence's count are
unwritten; kept splits with no KV blocks write O=0, LSE=-inf. `fa4_decode` uses FA4's combine
kernel and returns BF16 O `(batch, 1, heads, d_v)` and fp32 LSE `(batch, heads, 1)`.

<details markdown="1">
<summary>Decode roles and handoffs</summary>

The roles keep FA4's placement: QK and PV MMA warps, K/V-load plus split-LSE warp,
Q-load/O-store warp, two alternating softmax warpgroups, and correction warpgroup.

- `SplitKV` supplies `(split, kv_head, batch, splits)` items; the fourth word is the sequence's
  split count. Per-sequence counts are read after `PdlWait()`; indices past the count are
  dropped.
- `Sharing.ROUND_ROBIN` on S, P and row-max/row-sum mailboxes gives softmax[i] blocks
  i, i+2, … with one warpgroup's counts. **OneShot only:** after an odd block count, another
  item would start on softmax[1]'s epochs.
- Thread mailboxes use NamedBarrier-backed channels and a turnstile for the shared row-max
  exchange. Three one-shot `NamedBarrier` flags finish split statistics; one-shot flags
  instead of ring channels free named-barrier IDs (12 to 9 of 13 here).
- P occupies a 4-stage SMEM ring as PV's B operand, with no TMEM alias.

</details>

`SwapABDecode` configures `tile_n` (default 256), `tile_k` (64), S/P depths (4/4), head
dimensions and role registers; wrappers forward these keywords. See
[configuration](configuration.md) for valid ranges.

Default K/V storage is **split rings**, 7/5 stages for 8-head tiles. `shared_kv=True` selects
[FA4's shared ring](#shared-kv-ring), with two MMA cursors and two-block K lookahead. Other
port differences: the first PV overwrites its O slot instead of zero-filling TMEM first;
empty splits use the normal tail with zero sums.

Tests match FA4 partials and combined outputs bitwise, using FA4's actual split counts and
the table captured at its combine call.

Tips for short decodes, where setup and tail dominate:

- **Precompute divisors on the host.** `SplitKV.bind()` builds `FastDivmodDivisor` values once,
  so roles avoid general integer division.
- **Order the tail by dependency.** Correction runs the row-sum/1/L stats round trip before
  waiting for the final O slots.

```bash
python -m attn_gym.warpdrive.examples.bench_fa4_decode \
  --output decode.json  # add --shared-kv for the shared ring
```

The bench runs FA4's prepare/decode/combine against the port's decode/combine on seven dense
and ragged shapes, timing the decode kernel with CUPTI, and asserts bitwise partials.
For NCU source attribution add
`--profile --shapes 0` under
`CUTE_DSL_LINEINFO=1 ncu --profile-from-start off --cache-control none --import-source yes`,
filtering kernels to `attn_kernel|warpdrive_fa4_decode`.

### Decode racecheck

compute-sanitizer racecheck reports RAW hazards between correction's lane-0 stores to
`sRowSums` and `split_stats`'s vectorized read. They are **false positives**: all correction
threads arrive on the one-shot `sum_done` named barrier after the stores and the load warp
syncs before reading, which publishes ordinary SMEM writes
([one-shot done flag](channels.md#one-shot-done-flag)); FA4's own decode reports the same
handoff. New access pairs need a fresh audit.

### Shared KV ring

```python
out, lse = fa4_decode(q, k, v, num_splits, seqused_k=lengths, splits_per_seq=counts, shared_kv=True)
```

`shared_kv=True` chooses `SharedKVDecode`: one ring of `sum(kv_stages)` stages containing
**either K or V^T** (their buffers overlap), not two readers joining on every stage.

```text
one TMA producer -> mixed K / V^T epochs
                   QK owns K epochs; skips V
                   PV owns V epochs; skips K
```

The declaration uses `consumer_sharing=Sharing.EXCLUSIVE` with QK/PV consumer roles.
FA4's QKIssued/PVIssued `NamedBarrier`s bound cursor skew; follow the
[rendezvous recipe](channels.md#rendezvous-recipe-fa4s-qkissuedpvissued).

Both MMA warps probe the next stage after releasing, using try tokens.
The loader probes after each commit within a block's K or V group; its token
cannot cross those dynamic regions, unlike FA4's loader token.

With split rings, V-stage reuse waits on the previous PV before the loader reaches the next K.
The shared ring lets V reuse K stages that QK already released. Compare with `--shared-kv`;
the shape determines whether that reuse helps.

## Qwen3 decode megakernel

The [Qwen3-0.6B example](https://github.com/meta-pytorch/attention-gym/tree/main/attn_gym/warpdrive/examples/qwen_megakernel)
computes **one token for one sequence** with the dense BF16 checkpoint. Given a token, its
position and the preceding tokens' K/V cache, the step writes the new cache row in each layer
and returns next-token logits. K and V are separate contiguous BF16 tensors of shape
`(28, 8, max_len, 128)`; `max_len` is a multiple of 64 and `0 < position < max_len`.
It takes 29 launches: one per transformer layer, then one for
the language-model head. Within a layer, thread blocks (CTAs) stay resident and execute several
different operations instead of launching a kernel for each one.

```text
repeat for 28 layers:
  QKV → split-KV attention → output projection + residual → SiLU(gate) × up → down + residual
final RMSNorm + tied vocabulary projection → logits
```

Start with [schedule.py](https://github.com/meta-pytorch/attention-gym/blob/main/attn_gym/warpdrive/examples/qwen_megakernel/schedule.py).
Each row of its instruction table names an operation, layer, tile and split. The host places
rows in dependency order on the CTA predicted to finish each row first. For example, an
attention row can run as soon as the Q/K/V tiles for its KV head are ready; it need not wait
for all other heads. The prediction chooses a placement, **not** when a result is safe to read.

[core.py](https://github.com/meta-pytorch/attention-gym/blob/main/attn_gym/warpdrive/examples/qwen_megakernel/core.py)
implements that handoff. One load warp streams weights and KV tiles into a shared-memory ring
while eight compute warps execute their CTA's rows. Between CTAs, each producer writes a
64-bit word containing an FP32 value and the current step's epoch. Consumers poll for that
epoch so they never mistake a previous step's activation for the current one. The static
schedule relies on the grid making progress: reserve the GPU rather than running alongside
another grid of spinning CTAs.

**Why stop at a layer boundary?** The next QKV projection needs the whole residual vector,
which the previous layer's CTAs already publish in global memory. No on-chip result has to be
spilled just to launch the next layer. With CUDA programmatic dependent launches, its CTAs can
start as SMs become free and poll for the residual using the same protocol as within a layer.

On a dedicated SM100-family GPU (for example, a GB200), install the `linear` extra,
`huggingface_hub` and `safetensors`. The benchmark loads `Qwen/Qwen3-0.6B` from Hugging Face
(or pass `--checkpoint /path/to/Qwen3-0.6B`), checks the logits against the
[PyTorch reference](https://github.com/meta-pytorch/attention-gym/blob/main/attn_gym/warpdrive/examples/qwen_megakernel/ref.py), then reports
median ms/token for warm CUDA-graph replays of the same token at the same position. Loading,
prefill and compilation are not timed.

```bash
python -m attn_gym.warpdrive.examples.qwen_megakernel.bench --ctx-len 1024
```

For a check without downloading weights, use the three-layer random model:

```bash
python -m pytest test/warpdrive/test_warpdrive_qwen_megakernel.py::test_decode_steps_random_weights
```

For full models (Inkling and Qwen4), speculative decoding and serving, see
[mega-decode](https://github.com/drisspg/mega-decode).

## Known limits

Both [Swap-AB attention decode](#single-token-decode) variants are OneShot-only. See the
[safety contract](guarantees.md) for layer mechanisms and analysis boundaries.

For the normal and quick-fuzz commands, see [Tests](index.md#tests). Long campaigns and
what the harness covers are in the [fuzz harness guide](https://github.com/meta-pytorch/attention-gym/blob/main/test/warpdrive_fuzz/README.md).
