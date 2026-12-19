# What can I prove about my Warpdrive kernel?

Pick a promise an author cares about, not a list of PTX instructions. Name the **noun** whose state changes, the **verb** that changes it, and the property inherited by a kernel that uses that verb correctly. A kernel can satisfy some rows and fail others; there is no aggregate “verified” bit.

| Question about my kernel | Warpdrive nouns and verbs | Evidence I can reuse |
| --- | --- | --- |
| Is every intended tile assigned, exactly once? | `WorkStream` → `WorkCursor.valid`, `.item`, `.advance()` | [Static assignment](Warpdrive/WorkCoverage.lean) plus [plain `Raster` decoding](Warpdrive/RasterWork.lean) yields a unique `(CTA, local iteration)` for each tile. See below. |
| Is the channel carrying the intended input tile? | `tiles.produce()` → TMA source → `tiles.wait()` → load | [Source-item route](Extend.md) checks the ordered copy operands for a bounded launch; [the Lean model](Warpdrive/ItemRoute.lean) locates the matching write before the reader, not merely a repeat of the same slot. Not output-value correctness. |
| Can a role accidentally spend yesterday's permission? | `Consumer` → `.try_wait()` → `Token` → `.wait(token=...)` | [Token freshness](Warpdrive/ProbeToken.lean) for straight-line uses of genuine probes. Readiness of an actual barrier is a separate fact. |
| Do consumers see the right generation, and can a producer reuse the storage? | `Ring`, `Handle` → `.produce()`, `.consume()`, `.release()`; `SmemPlan`, `StageView` → `.view()` | [Handoff and use checking](Reuse.md) and [physical overlap](SmemPlan.md). A count alone proves neither visibility nor disjointness. |
| Can a late participant be left behind? | `Threads`, `Warps`, `Umma` → signal, join, observe completion | [Counted return and warp return](Portfolio.md). Matching the dynamic participants, phase and protected effects to compiled instructions is still required. |
| Can my protocol get stuck even if every access is safe? | Bound producer/consumer roles → sequences of acquire, commit, wait, release | [Finite liveness](Liveness.md) of normalized straight-line graphs. Does not establish GPU scheduling fairness or termination of user work. |
| Could two turns write the same output byte? | `.item` → role body → output store | [`RasterWork.outputSeparated`](Warpdrive/RasterWork.lean) proves disjointness between distinct turns if stores stay within their tile's interval and width ≤ stride. The kernel must justify those footprints. This says nothing about the values stored. |

[Default and optional proofs](Extend.md): for the supported `Tma → Threads` profile the offline checker supplies the managed handoff with no user-written Lean. Authors may import `Capture.handoff` and prove properties of their own stores in a [separate file](clients/OwnOutput.lean).

## Worked composition: work assignment is not tile identity

Consider one `SingleCta` work **unit** per CTA (not one CTA in the entire launch). Use a local `StaticPersistent()` schedule and `Raster(along="m", swizzle=1)` with no dropped items. Each role starts a local cursor and runs `while work.valid: body(work.item); work.advance()`; `body` neither changes the cursor nor exits early.

1. [`WorkCoverage.existsUniqueTurn`](Warpdrive/WorkCoverage.lean) assigns each eligible **index** to one pair: CTA `index % grid`, iteration `index / grid`. It reuses the ownership arithmetic already needed by exclusive consumers. `int32Advance` also checks the last, terminal increment under the launch bound `total + grid - 1 < 2^31`.
2. [`RasterWork.item_linear` and `linear_item`](Warpdrive/RasterWork.lean) show decoding and the coordinate specification are inverses for in-domain tiles. Without this step a correct scheduler could visit every **index** and still repeat a **tile**. The shape here is the already-bound nonnegative tile shape, with `m` fastest and the layer last.
3. [`RasterWork.eachTileOnce`](Warpdrive/RasterWork.lean) combines them: each logical tile belongs to one valid `(CTA, iteration)` **per participating role**. `ofBody` lets a client lift a fact proved for each valid body turn to every intended tile. This is a mathematical assignment theorem, not a certificate that an arbitrary compiled role actually performed that turn or issued one store.
4. `outputSeparated` connects assignment to [physical intervals](Warpdrive/Storage.lean): give the body an output interval for its tile, with width no greater than stride, and two distinct turns cannot touch the same byte **inside those intervals**. This need not order the CTAs, and it does not separate two lanes writing within a single turn.

For a `(3, 2, 1)` tile space on four CTAs, both roles should see:

```text
CTA 0: tiles 0, 4    CTA 1: tiles 1, 5    CTA 2: tile 2    CTA 3: tile 3
```

Two different mistakes: use stride 2 on a three-CTA launch and two CTAs get tile 2; keep the correct schedule but write `out[m]` instead of `out[l,n,m]` and `(0,0,0)` and `(0,1,0)` still collide. Both distinctions are checked in Lean. The [raster contract](RasterContract.md) covers both orientations and all positive swizzles, including [ragged bands](RasterBand.md). This plain static-assignment theorem does not prove progress or anything about the actual output stores. The [safe device replay](experiments/work_replay.py) compares both roles' complete tile-ID logs (including unused entries) and per-tile hit counts from the repository's `ScheduleToy` with Lean's schedule on three small launches. This is sampled implementation evidence, not PTX refinement.

## Worked authority check: can this `Token` skip this wait?

[`ProbeToken.fast_iff`](Warpdrive/ProbeToken.lean) characterizes the decision from the operations **between** a probe and its use. The end and slot must match, no intervening take of that key or raw state access of that end may invalidate the probe, and the probe must be ready. An unchanged, valid **false** probe takes the blocking path; it is not a successful grant. Advancing a *different fixed slot* leaves this token valid. Four advances of a two-stage ring repeat the physical slot **and parity**, but still invalidate the original token. These are different promises from whether a wait will eventually finish or whether the observed data is visible.

The [actual token implementation](../../attn_gym/warpdrive/channels.py) checks trace metadata separately from the runtime bit. The model does not authenticate arbitrary tokens, prove loop/branch re-stamping, or establish that a true hardware poll observed the right FULL phase. [Implementation tests](../../test/warpdrive/test_warpdrive_tokens.py) exercise both accepted and rejected API uses, including loop-carried tokens outside this model.

## Reproduce

From the repository root with the checkout's `.venv` and pinned Lean/Lake on `PATH`:

```sh
(cd formal/warpdrive && lake build)
gpu-run --no-wait auto -- timeout 90s .venv/bin/python -m formal.warpdrive.experiments.work_replay
```

For future entries use the same test: **name one kernel-visible promise, identify which facts the primitive proves once, say what the kernel still owes, and exhibit a misuse that changes the answer.** The [memory primitive map](Primitives.md) has candidate contracts for the rest of the API.
