# Does EMPTY cover the fourth MMA?

`Gemm()` loads four K64 slabs into three shared-memory stages for the launch `(M, N, K) = (160, 288, 256)`. Slab 3 overwrites slab 0. Before that overwrite, has the last MMA **finished reading** slab 0, or has the warp merely **issued** it?

| Stage-0 use | Emitted evidence in the [production PTX](fixtures/gemm-default.ptx) |
| --- | --- |
| Load A and B | Warp 4 arms FULL for 49,152 bytes at L2736. A and B target the same FULL word at L2745 and L2753. |
| Start using the tile | Warp 5 retries its FULL wait at L2805 and executes `tcgen05.fence::after_thread_sync` at L2811. |
| Read its four K16 slices | The elected thread issues MMA at L2828, L2842, L2856 and L2870. Each issue names its own A and B descriptor. These are **not** timestamps of completed operand reads. |
| Hand this stage back | At L2876 the elected thread commits prior MMA work to the stage's EMPTY word. At stage 0 that is byte offset 24 from the dynamic-shared root, **not** offset 48 (the accumulator FULL word). |
| Refill | On its fourth trip warp 4 returns to the **same** EMPTY word with the opposite parity at L2726; only its successful path advances to issue the next pair of fills. |

A compile-only negative control moves `release()` before the fourth `cute.gemm`, keeping the A and B views. The resulting PTX still has four MMA sites, two TMA sites, the same barrier counts and the same instruction histogram. It changes exactly what EMPTY means: the commit can now finish with the fourth MMA's reads unaccounted for. No mutant is launched. See the [driver](experiments/gemm_early_return.py).

The [ISA audit](MmaIsa.md) distinguishes the PTX instruction rules from the assumptions needed to compose them. In particular, they do not give unconditional first-use credit for EMPTY parity 1 on a fresh phase-0 barrier. A true, phase-matched wait and a well-defined uniform retry are not guaranteed merely because the kernel compiled or ran. A tensor map passed by the host must also really describe the [two BF16 tiles and their layout](GemmOperand.md). This is an operand-lifetime claim, not GEMM numerics or progress.

## Run the check

From the repository root with Python 3.10+ and the pinned Lean on `PATH` (no GPU or Python CUDA packages needed):

```sh
(cd formal/warpdrive && lake build)
fx=formal/warpdrive/fixtures
python -m formal.warpdrive.experiments.gemm_handoff "$fx/gemm-default.ptx"
```

The checker reads the unmodified PTX; it does not recompile or execute it. `GemmCapture.orderedUse` states the whole chain: both old fills have landed before the old operand use, and that use precedes the reached refill write. `GemmCapture.beforeRefill` isolates the return direction. The [optional client](clients/LastK16.lean) picks byte 51,311 in the fourth B operand; its old and new physical bindings are equal. It pins the entry and epilogue, interprets the warp dispatch and both stage loops, and takes the return's position, issuer and word from the executed instructions. `GemmCapture.protectedRead` connects all 32 decoded operands to their matching dynamic MMA issues and proves the old read occurs in the log *before* a later copy that can overwrite that byte. The optional export is an ordinary Lean module, not a new authority granted to an unchecked kernel:

```sh
out=$(mktemp -d)
python -m formal.warpdrive.experiments.gemm_handoff "$fx/gemm-default.ptx" --emit-lean "$out/GemmCapture.lean"
(cd formal/warpdrive && lake env lean -R "$out" -o "$out/GemmCapture.olean" "$out/GemmCapture.lean" && \
 LEAN_PATH="$out${LEAN_PATH:+:$LEAN_PATH}" lake env lean -DwarningAsError=true clients/LastK16.lean)
```

For the failing control use the [delta from the actual compiled mutant](fixtures/gemm-early-return.patch), not a hand-authored trace:

```sh
patch --batch --fuzz=0 -o "$out/early.ptx" "$fx/gemm-default.ptx" < "$fx/gemm-early-return.patch"
python -m formal.warpdrive.experiments.gemm_handoff "$out/early.ptx"
```

| Exit | Meaning |
| --- | --- |
| 0, `checked_in_model` | Lean accepted the extracted handoff. The JSON gives `issued_before_return: 4` on each slab. |
| 1, `refused` | Lean checked a false comparison on the extracted protocol. On the control, the fourth MMA at L2876 follows the return at L2864; only **three** issues precede it. |
| 2, `NOT CERTIFIED` | No verdict: unsupported or ambiguous instructions, bad footprint, or a missing/stale Lean build, for example. This is *not* proof a race was observed. |

**What the replay distinguishes.** The [event model and its laws](MmaHandoffModel.md) separate issue, last read, completion, deferred arrival and copy write. The [finite execution](Warpdrive/MmaWrapReplay.lean) leaves the fourth MMA issued but with its B read still pending. On the production manifest, the return is disabled at this point. Finish that MMA, and the stage-0 return, true producer wait and B refill can proceed. In the real early-return manifest the return is already enabled: there is a legal *model* execution where the B refill writes before the fourth old B read. Both cases use the same transition rules. The bad case is not inferred from a hash or numerical mismatch. Combining the early return with a fourth B descriptor aimed at a different stage is rejected **without** exporting this overlap witness: it no longer names the same physical bytes.

## Which bytes and which phase?

- **Bytes.** The [operand decoder](experiments/gemm_operand.py) uses the actual descriptor words. For each K16 the A and B footprints contain 4,096 and 8,192 bytes, not necessarily contiguous. The four K16s partition the two padded TMA boxes. [`MmaBytes.inFill`](Warpdrive/MmaBytes.lean) bounds *any* modeled SW128 read of each concrete descriptor, including the last byte of a swizzled chunk. Changing just the final B descriptor by one stage keeps all issues and words intact but fails the footprint check.
- **Phase.** Offset 24 alone doesn't identify a return: both slab 0 and slab 3 commit there. As an independent check on this four-turn projection, [`wrapSignal`](Warpdrive/MmaObservedPhase.lean) proves that a true stage-0 wrap poll can only have observed the old signal. The later commit needs a second successful FULL observation. Its parity and the 49,152-byte credit bound require **both** later copies to land; those copies cannot even issue before the wrap poll. An extra unaccounted arrival invalidates the argument; a false retry grants no permission.
- **Evidence, not axioms.** [Two native GB300 captures](fixtures/gemm-handoff-observed.json) corroborate the issuing warp, descriptors, physical addresses, true waits and wrap at CTAs 0 and 3 of the four-CTA grid. The full output (46,080 elements) matched an exact CPU oracle on this launch. Neither a SASS trace index nor completion of the whole kernel is a timestamp of an MMA operand read. The compile-only mutant was never run.
