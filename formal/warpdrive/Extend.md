# Verify one more thing about your kernel

A kernel does not get a global “verified” sticker. Start with one sentence about an operation you call. Keep three things separate: **what the algorithm wants**, **what the compiled code actually requests**, and **the primitive theorem that connects those facts to a particular use**. The [executed notebook](verified.ipynb) works through an example.

## Start with managed use. Add a proof only if you want one.

For the supported two-stage `Tma → Threads` ring, **correct use of the handoff is the default claim**. From the repository root, with the pinned Lake/Lean on `PATH`:

```sh
(cd formal/warpdrive && lake build)
python -m formal.warpdrive.experiments.reuse formal/warpdrive/fixtures/reuse-second.ptx \
  --abi interior --iterations 7 --source-tiles 7
```

No `--expect`, user theorem or Lean source is needed. The offline checker inspects the actual uses of `.produce()`, `.wait()`, `.view()` and `.release()` in the emitted PTX and instantiates the library handoff theorem. `handoff: checked_in_model` means conflicting shared stage payload effects are ordered under the [profile and PTX assumptions](Reuse.md); it says nothing about whether the author computed or stored the intended answer. This is **not** run by every Warpdrive compile. `--extract-only` inspects uses without claiming a checked theorem.

**Optionally import the result into your project.** Here's one stronger contract: my completed reader turn `i` stores to `out[i]`. That is *my* algorithm; it isn't essential to a safe ring. Ask for evidence of store addresses, then check the separate [author file](clients/OwnOutput.lean):

```sh
out=$(mktemp -d)
python -m formal.warpdrive.experiments.reuse formal/warpdrive/fixtures/reuse-second.ptx \
  --abi interior --iterations 7 --source-tiles 7 --with-stores --emit-lean "$out/Capture.lean"
(cd formal/warpdrive && lake env lean -R "$out" -o "$out/Capture.olean" "$out/Capture.lean" && \
  LEAN_PATH="$out${LEAN_PATH:+:$LEAN_PATH}" lake env lean -DwarningAsError=true clients/OwnOutput.lean)
```

`import Capture` brings in **`Capture.handoff`** unchanged. `--with-stores` additionally checks a narrower use pattern: one aligned FP32 store in lane 32 of every completed reader turn, after its loads and before its fence, with a unique address over explored alternatives. The export includes `Capture.outputSlots`, `Capture.storeCount`, and `Capture.inBounds`. The author's only kernel-specific proof for placement is `theorem placed : Follows id Capture.outputSlots := by decide`. The [library](Warpdrive/OutputUse.lean) derives unique coverage from placement and length; injective mappings can also give byte-disjointness. Neither proves the data value written or that the launch terminates.

Try the same commands in a **fresh output directory** with `reuse-wrong-output.ptx`: the capture still imports, `handoff` and `inBounds` still hold, but `placed` fails. The stores all target slot zero. Move the shared load after release instead (`reuse-after-release.ptx`), and the **default** handoff check refuses before there is anything to import.

`unchecked(..., reason=...)` still suppresses a Python trace check; it does not submit a proof. A downstream theorem is about the PTX effects, allocation assumptions and launch in its capture. It does not automatically change a trace diagnostic or excuse unchecked accesses elsewhere. Keep the generated file unchanged, regenerate it when the artifact or inputs change, and review the client's assumptions/axioms. The prototype trusts extraction and the host binding; it does not certify arbitrary Warpdrive nouns or kernels.

## Reuse the existing source-item contract

**Promise.** On `tiles.produce()` turn `k`, the TMA engine is asked for the intended source tile. A `tiles.wait()` reader of that generation should not be attributed to the fill of an earlier turn just because the same physical slot is reused. This is a route through a ring, **not a theorem about the values computed**, a proof of GPU progress, or an implementation of the whole PTX memory model.

1. **State intent independently.** Read the algorithm, not the extractor's answer. `InteriorSample` reads seven successive input tiles (`0,1,2,3,4,5,6`). The [other real kernel](experiments/first.py) cycles through a smaller source (`0,1,2,0,1,2,0` with three source tiles). Repetition is legal; the spec decides. Keep the launch bound separate from the expected sequence.
2. **Get evidence.** Capture uninstrumented PTX with the real launch signature. The worked fixtures are checked in; no GPU or PTX assembler is needed to rerun their checks. For a new capture, copy the `capture_ptx` pattern in [the reproduction driver](experiments/second.py). Pin the PTX bytes, target, ABI, and launch rather than assuming a source annotation accounts for every use.
3. **Check a property, not just the file hash.** With Python 3.10+ and the pinned Lean toolchain (`lean-toolchain`) on `PATH`, run these from the repo root:

   ```sh
   (cd formal/warpdrive && lake build)
   evidence=$(mktemp -d)
   python -m formal.warpdrive.experiments.item_route \
     formal/warpdrive/fixtures/reuse-first.ptx --abi toy --iterations 7 --source-tiles 3 \
     --expect 0,1,2,0,1,2,0 --emit-lean "$evidence/Capture.lean"
   ```

   The PTX checker derives each source tile from the actual elected copy's descriptor coordinates. Lean checks the concrete comparison and, on a match, specializes the reusable [reader theorem](Warpdrive/ItemRoute.lean) to those routes. The generated namespace is named after the file (`Capture` here). It contains `expected`, `observed`, the extracted element list `bf16Reads`, `checked`, and, on success, `matched`. Give captures distinct filenames to import multiple proofs together. `--emit-lean` only creates a **new** file; stale or missing Lean build artifacts do not yield a verdict. The SHA-256 identifies the artifact; it does not prove the Python parser or the descriptor binding sound.
4. **Extend without editing Warpdrive.** Keep the generated file unchanged. For this toy, add a client lemma about all seven turns to a working copy:

   ```sh
   cp "$evidence/Capture.lean" "$evidence/Client.lean"
   cat >> "$evidence/Client.lean" <<'LEAN'
   namespace Capture
   theorem repeatsThree : ∀ k : Fin 7, observed[k.val]? = some (k.val % 3) := by
     have same : expected = observed := (Warpdrive.ItemRoute.check_iff expected observed).mp checked
     rw [← same]
     decide
   end Capture
   #print axioms Capture.repeatsThree
   #print axioms Capture.matched
   LEAN
   (cd formal/warpdrive && lake build --no-build +Warpdrive.ItemRoute && lake env lean -DwarningAsError=true "$evidence/Client.lean")
   ```

   Change `% 3` to `% 2`: this proof should fail, even though the ring's synchronization has not changed. Another author claim can check *which element* the held view accesses: for the interior capture, `example : bf16Reads = [17 * 64 + 5] := by decide` belongs inside its generated namespace. A valid but unintended in-tile load passes the source-route check and fails this added claim. Do not use `--expect` taken from `observed` to claim an independent specification.

   Don't substitute `sorry` or a new `axiom` for a proof. The command treats warnings as errors; review the printed axioms as well. Lean cannot tell a hand-edited route from an extracted route. For review, rerun the extractor on the pinned bytes and compare the generated file, not just its SHA comment. To import captures from a scratch client, compile each named module first inside `formal/warpdrive` (e.g. `lake env lean -R "$evidence" -o "$evidence/Capture.olean" "$evidence/Capture.lean"`), then put `"$evidence"` on `LEAN_PATH` when checking the importing client.

### Read the verdict

- **0, `match`:** the extracted source IDs satisfy the supplied spec for this launch; the generated model theorem typechecked. It is conditional on the PTX-to-event and host bindings.
- **1, `mismatch`:** the artifact is in scope, but Lean checked that the routes differ. `first_mismatch` is the first zero-based producer turn that disagrees. For the [compiled repeated-source control](fixtures/reuse-wrong-source.ptx) with the interior spec above, it is turn 1. This is a discrepancy in source selection **if that turn issues**, not a race diagnosis or proof that a bad GPU run occurred.
- **2, `NOT CERTIFIED` or invalid arguments:** e.g. unsupported PTX, an ambiguous or unaccounted-for source, a read after release, wrong ABI, invalid spec, or an unavailable Lean toolchain. No successful claim. It is not a finding that a GPU produced a wrong numerical result.

### What the author still owns

The [supported bounded profile](Reuse.md) has one CTA, two producer/consumer warps in total, two 8192-byte stages, one ordinary reading lane, and `1..32` concrete iterations. `--source-tiles` is a runtime argument used by the toy's modulo calculation; for the interior ABI it is only the claimed descriptor capacity. Neither value authenticates the real launch. The descriptor must really map the checked `(0,64*source)` box to the claimed tensor; storage must be live, properly sized, and disjoint as required. Python checks all abstract alternatives it explores for an elected copy. It can forget correlations between unknown branch predicates: an abstract path need not be feasible even for one lane. A single admitted ID bounds what a reached issue can select; it does not prove that the issue, the reader, or the whole launch makes progress. The Lean theorem starts from a legal phase-model run. Neither layer proves ptxas/SASS conformance, the floating-point result, or which global output cell a store targets. The example's logical turn is the role's loop index; it does not silently bind an arbitrary `WorkCursor` to a ring.

## Adding a different noun or verb

| If the question is… | Reuse this inner piece | New evidence the kernel must supply |
| --- | --- | --- |
| Does `work.advance()` cover the whole output? | [`eachTileOnce` / `ofBody`](Warpdrive/RasterWork.lean) for local static scheduling and plain Raster. | Match the actual loop and grid to that schedule; show what the body writes at each turn. |
| Does `out[k]` receive the sample from turn `k`? | Reuse the checked source route and stage/reader contract. | `--with-stores` supplies output addresses for the supported pattern. Add your placement proof; **the value dependency on that turn's load** is still open. |
| Is it safe to alias two stage views? | [Physical spans](SmemPlan.md) and [handoff](Reuse.md). | Cover all emitted accesses. For overlapping bytes identify the last old effect and the matched return before the new write, including asynchronous effects. |
| Is a `Token` permission for this `wait`? | [`ProbeToken.fast_iff`](Warpdrive/ProbeToken.lean) for straight-line probe uses. | Bind the end, slot, intervening operations and phase observation. The theorem does not authenticate arbitrary tokens or model all loop-carried tokens. |

For a new unsupported lowering, extend the evidence collector only for operations whose semantics you can justify; reject the rest. Supply a positive kernel and a **near miss** that keeps other contracts intact. Report separately what Lean proved, what was extracted, what assumption connects them, and what was only sampled. Keeping those distinctions makes results reusable without overstating them.
