# Which tiles survive a device-read limit?

For `TilePersistent("y")` over `(pairs, chunks, heads)`, a limit of six means **the first six chunks of every `(pair, head)`**, not six tiles in the whole launch. Each eligible tile belongs to exactly one `(worker, step)` on its slice. Two roles use the same owner if they observe the same clipped bound. For `OneShot` on plain `Raster()`, the limit instead takes a prefix of the **linear tile index**, independently of which grid encodes the tile.

These are source-level arithmetic contracts in [`Warpdrive.LocalWork`](Warpdrive/LocalWork.lean). Build them with `lake build +Warpdrive.LocalWork` here. The source is [`attn_gym/warpdrive/scheduling.py`](../../attn_gym/warpdrive/scheduling.py); the proofs do not inspect emitted PTX or certify a launch.

## One slice, several decoding sites

[`test_tile_persistent_assignment_keeps_a_folded_grid_order`](../../test/warpdrive/test_warpdrive_scheduler_interface.py) uses 6 pairs, 11 chunks, 3 heads and 4 workers per slice. Its `assignment()` is host-side and ignores device limits. Apply a limit of six to that geometry: on `(pair=5, head=2)`, worker 1 gets chunk 1, then chunk 5; its next candidate, 9, is terminal. Another role that read **five** instead would miss `(5,5,2)` on that same turn. The Lean example checks this mismatch. The separate `test_limit_ends_every_role_at_the_device_count` in that file exercises real limited cursors against an axis-coordinate oracle; it isn't a premise of the proof.

Three facts compose in `readyLastEntryCoverage`:

1. **Observation.** `WorkCursor.create` (local branch) and `_single_item` call `_local_start`: the optional `ready.wait()` returns, `_limited()` samples the limit once at this site, then the mapping starts and the schedule obtains its first item. The theorem takes an abstract publication observation, a last word stable from then on, and a post-publication read at each site. It does **not** derive those hypotheses from the presence of `PdlWait()`.
2. **Arithmetic.** For `LastEntry`, supply a readable, nonempty Int32 table and a positive integer scale. `lastEntryExact` models **word multiplication before clipping**. Both signed bounds are needed: `−2³¹ ≤ last.toInt * scale < 2³¹`. The arithmetic identity also holds for scale zero, but the constructor rejects it. For example, `−1,073,741,825 × 2` wraps to `2,147,483,646` as Int32: capacity 11 clips that to 11, whereas the mathematical negative product clips to zero. The model starts from the supplied last word; it does not prove the table access in bounds or the table contents correct.
3. **Geometry.** `_index_count` selects the axis extent (zero for an empty space), `_limited()` computes `min(extent, max(sample, 0))`, and `_decode` replaces only that coordinate in `blockIdx`. For each in-range pair of other coordinates, [`WorkCoverage.existsUniqueTurn`](Warpdrive/WorkCoverage.lean) supplies the unique owner of `coord = worker + step * units`. `tileSliceCoverage` proves existence **iff** the coordinate is below the clipped bound, and uniqueness among valid turns. Here `units` is the positive stride along the axis, not the size of the whole grid. An oversized fixed `units` leaves workers idle; a nonpositive sample leaves every worker idle.

The result is one and the same valid turn for an eligible tile at **every** site satisfying the publication contract. `siteAgreement` also gives the converse for the validity tests: if clipped samples differ, some `(worker, step)` distinguishes them. Raw samples can differ without changing the prefix when both saturate. This explains why agreement matters; it isn't permission to race the limit table.

## OneShot: one index, three encodings

For an in-bounds plain Raster tile `(m,n,l)`, `ownerInGrid` and `oneShotFirstAtOwner` exhibit its logical work unit and recover both its words and the linear index `(l * n_tiles + n) * m_tiles + m`:

- Direct tile grid: the unit coordinates are `(m,n,l)`.
- Folded grid (`"2d"`): they are `(m + l * m_tiles,n,0)`; `_unfold_l` recovers `m,l`.
- Flat grid: they are `(linear,0,0)` and plain Raster decodes the index. `"auto"` uses the direct grid or flat fallback, **not** the folded grid.

`oneShotOwnerAtFirst` proves the reverse: a logical block is recovered from its first words, so two different units cannot both own the same tile. Work units count clusters, not individual ranks (`blockIdx.x // cs`); the `cs` cooperating CTAs are not duplicate work assignments. `oneShotPrefix` shows that an owner's index is valid precisely at step zero for a tile below the clipped linear bound. `next_index` returns the limited total, not a second item. An empty space has no logical owner; the launch's placeholder unit has no valid turn.

**Boundary.** These results require the modeled built-in schedule and plain Raster geometry, an admitted launch with representable cursor arithmetic, and the valid-loop contract. `TilePersistent("y")` and `TilePersistent("z")` require a single-CTA cluster; for `"x"` the stride and initial worker are in whole clusters. None of this proves which grid a compiler emitted, that no instruction computes speculative words for invalid items (`_first_words` can use pure launch data before a hook), that `griddepcontrol.wait` makes a write visible, or that a kernel body executes, stores, or terminates. [`GdnSummary`](../../attn_gym/linear/_delta_rule/warpdrive/gdn_summary.py) is a real `OneShot`/`LastEntry(count)` client but uses custom `SummaryItems.decode`: neither its item mapping nor any of its tensor effects follows from the plain Raster theorem.
