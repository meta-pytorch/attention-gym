# Does swizzle 8 leave holes at the edge of a GEMM?

No. A final band of two columns is visited as a two-column rectangle, not an eight-column rectangle with six unused slots per row. [`RasterBand.item_spec` and `rank_spec`](Warpdrive/RasterBand.lean) prove that valid indices and in-bounds `(m,n,l)` tiles are in bijection, including when the **first** band is already shorter than the swizzle. The proof covers both `along="m"` (bands of `n`) and `along="n"` (bands of `m`), arbitrary layer counts and any swizzle greater than one. An empty tile space has no valid index or tile.

## A reachable wrong tile

Take a bound space of `(2,10,1)` and the default `Raster(swizzle=8)`. Indices 0–15 visit both rows of columns 0–7. The four remaining indices must name:

| Index | 16 | 17 | 18 | 19 |
|---|---|---|---|---|
| `(m,n)` | `(0,8)` | `(0,9)` | `(1,8)` | `(1,9)` |

On a four-CTA static launch, CTA 2 reaches index 18 at local step 4. Its in-band offset is 2. With divisor 2 the row is 1 and the column is 8. Replacing **only** the final width by 8 gives row 0 and column 10, outside the shape. The [Lean control](Warpdrive/Raster/Controls.lean) also checks that **no** valid index with that change reaches `(1,8)`. With the axes transposed (`along="n"`, shape `(10,2,1)`), the real decoder returns `(8,1)` at the same index.

## How the proof reaches the kernel

1. [`Raster.decode`](../../attn_gym/warpdrive/scheduling.py) takes out the layer first. Let `r` be the remaining index, `A` the along extent, `B` the banded extent and `S` the swizzle. The model uses the production divisor `min(S,B) * A` to locate `start = (r // divisor) * S`. It decodes `offset = r - start*A` using `w = min(S, B-start)`: the along coordinate is `offset // w` and the banded coordinate is `start + offset % w`. The proof can reason with `S*A` because the two divisors give the same quotient on valid indices: if `B < S`, both quotients are zero. This is a proof over naturals, **not** a suggestion to compute `S*A` in device arithmetic.
2. To invert a tile with along coordinate `a` and banded coordinate `b`, `rank` counts tiles in earlier layers, all columns before `start = (b // S)*S`, the `a` whole rows of width `w`, and the `b % S` earlier columns in this row. `item_spec` proves range and `rank(item(i)) = i`; `rank_spec` proves range and `item(rank(t)) = t`. The ragged-band step is the strict bound `offset < w*A`, which needs **both** `offset < S*A` and `offset < (B-start)*A`.
3. [`PersistentGemm`](../../attn_gym/warpdrive/examples/persistent_gemm.py) defaults to `SingleCta()`, `Raster(swizzle=8)` and local `StaticPersistent()`. It binds `(m_tiles,n_tiles,1)` from the output shape and cluster tile. `load`, `mma` and `epilogue` each advance once per valid loop turn; `load` and `epilogue` pass the item to `mma_tile_mn`, which leaves `(m,n)` unchanged for `SingleCta`. [`WorkCoverage.existsUniqueTurn`](Warpdrive/WorkCoverage.lean) assigns each valid index to exactly one `(CTA, step)` in the actual positive grid. `RasterBand.eachTileOnce` composes that assignment with the inverse above: **per participating role**, each logical tile has exactly one valid turn, and `item_spec` excludes out-of-range tiles on all such turns.

**Boundary.** This is a source-level model of the swizzled, unfiltered mapping on already-bound extents and an admitted launch, not a proof of `bind`, machine-width lowering, role progress, tensor addresses, GEMM values or stores. The [raster contract](RasterContract.md) combines this result with [`RasterWork`](Warpdrive/RasterWork.lean) for the plain branch and checks both against Python. [`test_raster_is_a_bijection` and `test_raster_swizzle_bands`](../../test/warpdrive/test_warpdrive_scheduling.py) exercise the Python mapping on sampled shapes; they are not premises of these theorems. Check the proof from this directory with `lake build +Warpdrive.Raster.Controls`.
