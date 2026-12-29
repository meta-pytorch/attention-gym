# The fence contract: default SMEM handoffs

[`FenceContract`](Warpdrive/Fence/Spec.lean) is one closed proposition, proved by
[`Warpdrive.Fence.fenceContract`](Warpdrive/Fence/Proof.lean). **[Grade H](Verified.md):**
the selector is a host plan. For every declaration and consumer mechanism in it, the
default plan discharges the following cross-proxy obligations under `ProxyLaws`. The proof
uses [`FencePolicy.derived`, `mem_required` and `release_iff`](FencePolicy.md). No ban on
TMA consumers is needed: one MMA reader suffices for publication. Source:
`fences.py:derived_fences`, `channels.py:Channel.__post_init__`, `Channel.fences`, `_End._wait_scope`
and `_End._thread_arrive` at `0d725a16` (including #1227).

| Same-cell conflict | What orders the proxy crossing | PTX ISA 9.5 interpretation |
| --- | --- | --- |
| Generic store → MMA operand read | Each writer fences before **commit** | `explicitProxy`, [X1a](OrderAudit.md): §§8.6, 9.7.15.4, 9.7.18.6.5; proxy fences “take effect within a single thread” |
| MMA read → generic overwrite | Observe the elected commit before reuse | `mmaReuse`: **hardware assumption**, not promised by §9.7.18.6.5 |
| TMA fill → generic read | Observe that copy's completion | `bulkCompletion`, X1b: §9.7.10.28.2, “followed by an implicit generic-async proxy fence” |
| Generic read → TMA refill | Each reader fences before **release** | `explicitProxy`, X1a, including a TMA channel without `buffer=` |

`Threads` and `Warps` are generic. `CpAsync` writes through the generic proxy but completes asynchronously.
Its CTA-local readers must be generic, so it derives neither proxy fence ([publication](CertContract.md#non-bulk-copies)).
MMA operands require bound SMEM. Mixed consumers are
checked role by role; an MMA role does not inherit thread readers' release fences.
Same-proxy and read/read pairs have no cross-proxy obligation. An external signal is raw;
completion assumptions for the reverse direction are claimed only with both sides managed.

## Paired channels

`remoteScope` selects the default. `Full` describes FULL publication; `Plan.empty` describes
what the producer waits for on EMPTY. CTA-local channels ignore the remote plan.
This is a **scope selection**, not evidence about emitted instructions.

- **`cluster_smem`**: buffered `Threads/Warps → Umma` with a derived commit fence and no
  other consumer mechanism. Each writer still needs its own proxy fence. Both local and
  remote FULL signallers execute `fence.release.sync_restrict::shared::cta.cluster` before
  `mbarrier.arrive.relaxed.cluster`. The waiter executes
  `fence.acquire.sync_restrict::shared::cluster.cluster` after
  `mbarrier.try_wait.parity.relaxed.cluster`; only a successful probe observes the release
  (`compat.py:mbarrier_arrive`, `mbarrier_try_wait`; PTX §§8.8, 9.7.15.4). This covers only
  the signaller's **own** SMEM. On EMPTY, `tcgen05.commit` delivers completion to each
  target CTA's own barrier (§9.7.18.12.1). A CTA-scope wait suffices **under `mmaReuse`**;
  it does not order generic accesses between CTAs.
- **`cluster`**: buffered generic writers with mixed MMA and generic readers, and multicast
  TMA with a derived reader release fence. Remote arrivals use `.release.cluster` and waits
  use `.acquire.cluster`. Local arrivals retain `.release.cta`. For mixed local/remote arrivals
  this assumes a later local arrival preserves a peer release, not the mutually strong chain
  of §9.7.15.16.19 example 4 (see [memory scope](../../docs/warpdrive/clusters.md#memory-scope)).
  **GMEM and peer writes require this full form.** The selector cannot infer these custom
  accesses; the caller must request it. The theorem does not certify those accesses.
- **`cta`**: all other defaults. There is no implied cross-CTA publication.

**Open assumption — elected lane.** For `Warps`, `_End._arrive` runs `sync_warp()` before
one elected lane signals. We assume the other lanes' accesses and proxy fences are ordered
before that signal. PTX ISA 9.5 §8.9.4 does **not** list `bar.warp.sync` as synchronizing.
The model assumes this handoff; it neither derives it from that section nor treats the
elected lane's proxy fence as a substitute for the other lanes' fences.

**Boundary.** This is a static function, not an event trace. The profile presupposes the
access modes above, lane participation and placement, coverage of the same bytes, completion,
and correctly matched synchronization ([X2–X6](OrderAudit.md)); it proves none of them.
It does not extend X1b to MMA, prove any PTX execution safe, or certify TMEM waits, raw
access, explicit overrides, `skip_fence`, or `signal=False`. In particular, an accepted
`release_fence=()` can remove the only refill fence. [HandleUse](HandleUse.md) and
[the bulk witness](FencePolicy.md#the-ring-result) address different, dynamic questions.

**Controls and fidelity.** [Controls](Warpdrive/Fence/Controls.lean) supplies a nontrivial
interpretation and witnesses. `dropCommit`, `swapSides` and `ctaOnly` fail its obligations,
not necessarily on hardware. `dropRestrictedRelease` removes just the restricted release;
`gmemOrPeerWrite` distinguishes restricted from full publication outside local SMEM;
`mixedNeedsCluster` rules out a local EMPTY wait for mixed consumers. External producers
and consumers can omit the needed fence; `missingMmaReuse` shows X1a and X1b alone do not order reuse.

[The CPU test](../../test/warpdrive/test_formal_fence_spec.py)
checks 72 ordered access pairs, two all-pairs kind orders, 214 `Ring` declarations and 298
role plans by Lean reduction. Of the declarations, 198 select CTA, 10 full cluster and 6
restricted cluster. The test calls `derived_fences`, `Channel.fences` and both real wait
selectors with a synthetic paired placement. It separately checks 62,918 accepted `Slots`
replacement/scope settings (1,580 explicit `cluster_smem`), 194 rejected restricted scopes
and the role/skip truth table in Python. Equivalent buffer names, sizes, placements, roles,
wait modes and multicast modes collapse to the selector inputs; no GPU is involved.

```sh
(cd formal/warpdrive && PATH=$HOME/.elan/bin:$PATH lake build)
PATH=$HOME/.elan/bin:$PATH .venv/bin/python -m pytest -n 6 test/warpdrive/test_formal_fence_spec.py
```

## Review record

**Statement review:** accepted at `a3cce2b7` for the #1227 scope revision, with open items; see
[Re-review](#re-review-1227-scope-revision). The historical sign-off below covers only the
prior statement and source.

### Re-review (#1227 scope revision)

- **Verdict:** accepted for [default derived fences and the paired FULL/EMPTY scope selection
  of managed declarations; PTX 9.5 interpretations X1a and X1b; the hardware assumption
  `mmaReuse`, including a multicast commit observed at CTA scope; the elected-lane assumption;
  grade H]. Independent re-review, not by the proof author, following
  [SpecReview.md](SpecReview.md), 2026-12-22.
- **Revision:** statement, proof, controls and test at `a3cce2b7`. `channels.py`, `fences.py` and
  `compat.py` are unchanged from the pin `0d725a16`, which contains #1227 (`abb58e93`).
- **Statement against source:** no mismatch found.
  - `remoteScope` is the `__post_init__` branch, including `mma_only`.
  - `Scope.empty` is `_wait_scope`: only `ProducerEnd` lowers `cluster_smem` to CTA.
  - `_thread_arrive` gives local and remote `cluster_smem` arrivals the same restricted release
    and relaxed cluster arrive. Under `cluster`, local arrivals stay at CTA scope.
  - `mbarrier_try_wait` runs the restricted acquire after every relaxed cluster probe.
- **ISA text**, read in PTX ISA 9.5 at docs.nvidia.com on the review date:
  - §9.7.15.4 limits the `sync_restrict::shared::cta` release to objects in `.shared::cta` and
    the `shared::cluster` acquire to `.shared::cluster`.
  - §8.8 lists a release fence before a strong write, and a strong read before an acquire fence.
  - §9.7.18.12.1 multicasts the commit signal “to the same offset as mbar in the shared memory
    of each destination CTA”.
  - §8.9.4 names `fence.sc`, `bar{.cta}`, `barrier.cluster` and release/acquire patterns, and
    not `bar.warp.sync`. The elected-lane paragraph is accurate.
- **Controls:** each of the three new controls passes under the statement and fails under one
  single-clause change to Spec (reviewer scratch, not in the tree).
  - `dropRestrictedRelease` is the only control lost when `Full.sufficient` ignores the release
    flag.
  - `mixedNeedsCluster` is lost when `emptySufficient` ignores `onlyCommits`, when `reuse`
    passes `true`, or when `Scope.empty` lowers `cluster`.
  - `gmemOrPeerWrite` is lost when `Full.sufficient` ignores `localSmemOnly`. It is a truth
    table for that function, not a refusal of `Covers`: no `Channel` field describes GMEM or
    peer writes.
- **Evidence:** `lake build` passed. `fenceContract` and `witnesses` use `propext` and
  `Quot.sound`; the other controls use `propext` or no axiom. No `sorry` or `native_decide`.
  The three tests passed without skips. Recounted: 190 declarations, 270 role plans, a
  174/10/6 scope split, 60,830 accepted `Slots` settings, 1,580 with explicit `cluster_smem`, and
  170 rejections.
- **Open, not blocking:**
  - No control drops the restricted acquire alone, and none puts a restricted FULL on a mixed
    channel. No control fails when `Full.sufficient` ignores the acquire flag, or when
    `publish` passes `true` for `commitOnly c`. Both missing refusals prove under the current
    statement: `full := .relaxedCluster true false` on `operand`, and
    `full := .relaxedCluster true true` on `sharedOperand`.
  - The CTA-scope commit-only EMPTY is a clause of `emptySufficient`, not a field of
    `ProxyLaws`. `missingMmaReuse` tests only the unpaired case, so nothing separates the
    local assumption from its cross-CTA use.
  - The elected-lane assumption is prose only. `generic` merges `Threads` and `Warps`, so the
    theorem cannot depend on it. Under `cluster_smem` the restricted release also runs only on
    the elected lane, so the other lanes' stores reach the peer only through this assumption.
    §9.7.15.2 does say `bar.warp.sync` guarantees “memory ordering among threads participating
    in barrier”; [WarpReturn.md](WarpReturn.md) lifts that prose as a named law, and this
    contract does not.
  - Requiring the unrestricted form for mixed consumers strengthens the MMA rows. There is no
    row for a generic reader's own cross-CTA visibility.
  - The fidelity test writes `Scope.<wait scope>.full` on the Python side, so the two restricted
    flags and `_thread_arrive` are compared by source reading, not by the test.
    `test_buffered_pair_mma_emits_cluster_handoff` checks the emitted fence pair, and no
    restricted EMPTY wait, for a `Threads` and a `Warps` pair kernel. It passed here.
  - The open items of the historical review remain.

### Historical review

- **Verdict:** accepted for [default derived fences and scope of managed declarations, PTX 9.5
  interpretations X1a, X1b and the hardware assumption `mmaReuse`; grade H]. Independent
  re-review, not by the proof author, following [SpecReview.md](SpecReview.md), 2026-12-19 at
  `b63a5b11`. The first review (statement `6cf98438`) required changes.
- **Statement revision:** `5b657817`, which dropped the `.tma ∉ c.consumers` premise. The
  constructors reject TMA consumers, so that only widens the Lean domain.
- **Sources:** `fences.py` and `channels.py` are unchanged from `b9aa2415` to `b63a5b11`. The
  PTX rows are interpretations, not an ISA audit; the quotations were not rechecked.
- **Required items closed:** the README names `mmaReuse`; the grade is H; the source pin is
  reachable. `externalProducer`, `externalConsumer` and `missingMmaReuse` are the premise
  controls the first review recommended.
- **Evidence:** `lake build` passed, with `fenceContract` on `propext` and `Quot.sound` only. The
  three tests in `test_formal_fence_spec.py` passed without skips. Recounted: 72 pairs, 190
  declarations, 270 role plans, 59,250 `Slots` cases.
- **Open, not blocking:** `swapSides` changes two fields. `Fence.ProxyLaws` is not connected to
  `Ptx94.ProxyLaws`. The `reuse` and `observe` rows restate their premises once the scope holds.
