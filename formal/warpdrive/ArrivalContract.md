# Does each barrier get the count it was initialized with?

**Grade M.** [`ArrivalContract`](Warpdrive/Arrival/Spec.lean)
is a closed proposition, proved as [`Warpdrive.Arrival.arrivalContract`](Warpdrive/Arrival/Proof.lean).
Fix one channel, FULL or EMPTY, one slot and one phase. For any admitted roster of sites
and any CTA rank `d`, `programmed sites d` equals the number of occurrences of `d` in
`arrivals size sites`. Every occurrence is in the cluster. Every bit of a derived UMMA
commit mask selects exactly a listed destination, including no high bits.

| Host account | Modeled signal |
| --- | --- |
| `Threads`: `32 × width` | All lanes of each dispatched warp arrive on every target. |
| `CpAsync`: `32 × width` | One CTA-local `cp.async.mbarrier.arrive.noinc` per producer lane, including lanes that copied nothing. |
| `Warps`: thread count divided by 32 | One elected lane per warp arrives on every target. |
| `Tma`: one per arming CTA | One elected `arrive.expect_tx` per armed target. Copies contribute bytes, not arrivals. |
| `Umma`: one per issuing CTA | One elected commit pays one ticket per set bit at completion. |

**Input boundary** (Python through `fcd30ecd`). `kernel.py:_bind`, role placement,
`channels.py:Channel.slot_counts` and `cluster.py:derive_scope` resolve a row per sending
instance/source CTA, with its slot, owner and targets already selected. `Admitted` requires
nonempty spans, single-warp TMA/UMMA roles, duplicate-free in-range targets and equal width
and lane participation for the phase owner and the initialization representative. JOIN keeps
both identical. A rotating or exclusive owner may change warp location, not the local target.
An inactive rank has no phase: zero in this accounting is **not** a zero `mbarrier.init`;
Python allocates unused replicas for uniform offsets. The theorem does not establish that a
waiter has a sender, that the correct roles executed, or that each paid the intended phase.
It excludes named barriers, raw code, overrides, transaction bytes, visibility and progress.

**Evidence.** [`test_formal_arrival.py`](../../test/warpdrive/test_formal_arrival.py) replays
`_signal` and `_arm` per warp, replacing device instructions with CPU observations. It checks
recipients per source and payments against `_barrier_init_runs` for all active waiters, then
compares the real counts with both Lean functions. Nine kernels cover JointGemm, clustered
PersistentGemm and scheduler relay, multicast, fixed `Consumer[Instance]`, `CpAsync`, rotation and exclusive
ownership (274 active rank/slot checks, 35 distinct Lean comparisons). No PTX or GPU execution.
[Controls](Warpdrive/Arrival/Controls.lean) drop JointGemm's 129th ticket, charge two idle
warps, shift the pair mask by one, and exhibit an admitted change of owner. Count mismatches
also expose unequal widths, changed lane participation, two-warp TMA, duplicate thread
targets and out-of-cluster UMMA bits. UMMA masks collapse duplicates, so they need no
`Nodup`. A wide TMA payer alone can balance; its width restriction models source admission.

```bash
export PATH=$HOME/.elan/bin:$PATH
(cd formal/warpdrive && lake build)
.venv/bin/python -m pytest -n 6 test/warpdrive/test_formal_arrival.py
```

**Reuse.** `RolePlacement.Span` supplies the warp interval and `ClusterTargets.mask_bit`
proves the encoding. `ClusterTargets.emptyMask_bit` still answers **which** GEMM readers
belong; a balanced swap can preserve every count. `JoinCounter` and `CountRing` still handle
pending-count updates and reuse across phases; this result is only the initial total, not
their authenticated return history.

## Review record

- **Verdict:** accepted for [one managed FULL or EMPTY slot and phase, admitted rosters, initial
  count against modeled arrivals per CTA rank; grade M]. Independent re-review, not by the proof
  author, following [SpecReview.md](SpecReview.md), 2026-12-19 at `b63a5b11`. The first review
  required changes.
- **Statement revision:** `48edf33a`, unchanged since the first review.
- **Sources:** `channels.py` and `cluster.py` are unchanged from `16e0087b` to `b63a5b11`.
  `kernel.py` changed in declaration claiming and collection (`f83a96fc`, `b63a5b11`), not in
  `_bind`'s checks, `_check_signal_once`, `_check_turns` or `_check_role_rotation`.
- **Required items closed:** the README reports the measured 8 kernels, 270 checks and 34
  claims; the pin is reachable; `unequalWidth`, `unequalParticipation`, `wideArm`,
  `duplicateTarget` and `outsideCluster` show each `Admitted` clause matters, with the UMMA
  duplicate exception stated.
- **Evidence:** `lake build` passed, with `arrivalContract` on standard axioms only. Both tests
  in `test_formal_arrival.py` passed without skips. Recounted 8 / 270 / 34 from the replay.
- **Open, not blocking:** `emit` remains the author's device model, tied to code only by the
  CPU replay. The `#guard` comparisons use the evaluator, not the kernel.
