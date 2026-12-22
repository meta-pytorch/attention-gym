# The channel certificate: one theorem, instantiated by every compile

**[Grade M](Verified.md), instantiated from each kernel's trace. Review: [changes required](#review-record).**
[Statement](Warpdrive/Cert/Spec.lean) · [Checker](Warpdrive/Cert/Check.lean) · [Proof](Warpdrive/Cert/Proof.lean) ·
[Grant rule](Warpdrive/Cert/Grant.lean) · [Controls](Warpdrive/Cert/Controls.lean) ·
[Emitter](../../attn_gym/warpdrive/certify.py) · [Tests](../../test/warpdrive/test_formal_cert.py)

`Warpdrive.Cert.certContract : CertContract View.check` says: if the checker accepts a **view**, one
channel and what its roles do with it, then in every interleaving, for all loop trip counts and all
branch outcomes,

- `RaceFree`: two conflicting accesses to one slot, in different epochs or on opposite sides, are ordered.
  The earlier one is also complete: its `tcgen05` waits, proxy fence, bulk-store wait or byte count come first.
- `Leased`: every access and every return names a lease its lane holds, and only a wait can block.

```python
from attn_gym.warpdrive import certify

report = certify.check_kernel(kernel)  # a kernel traced in this process (compile it uncached)
print(report.describe())
report.lean  # the generated module: one `Certified` theorem per proved or conditional channel
```

The emitter turns the trace into one `View` per channel, and Lean evaluates `View.check` in its kernel
(`decide +kernel`, no `native_decide`). Nobody writes Lean for a kernel. Nothing runs at launch, at
compile time or on a cache hit.

## What a verdict means

| Status | Meaning |
| --- | --- |
| `proved` | `Certified` holds for the traced channel, under the premises below. |
| `conditional` | It holds if the roles also do what the verdict names, e.g. `epilogue runs tcgen05.wait::ld before its signal at gemm.py:162`. The trace cannot show it. |
| `refused` | The checker stopped at the operation named, with its role and source line. Either a bug or a shape the checker cannot follow, such as the same fence written in both arms of an `if`. |
| `uncovered` | The model does not describe the channel; the verdict says why. |

There is **no verdict for a kernel**. A view holds one channel, so a skipped channel neither weakens nor
strengthens another's theorem. `Report.boundaries` lists what no theorem speaks about: raw roles, TMEM
accesses that no channel hands over or that are only raw views, unbound buffers, storage shared by several
channels, and fills whose barrier the TMA check could not verify. **Read it with the verdicts**: two rings
over one buffer can both be `proved` while nothing orders one against the other.

## What is modeled

- Any number of open leases per side, returned in any order, with loop-carried leases.
- Joined and rotating sides, spans, `peek`, `retire` and `consume_unread`.
- Clusters: who pays which word, multicast and pair fills, the word that counts each copy's bytes, and
  the scopes `cta`, `cluster` and `cluster_smem`. Generic SMEM order crosses CTAs only through a
  wide enough signal.
- The [fence rules](Warpdrive/FenceRules.lean), the table `fences.py` uses: `smem_async`, `tmem_store`,
  `tmem_load`. Bulk-store commit and wait groups are added here.

## Premises

| Premise | Discharged by |
| --- | --- |
| `Grant`: a wait that passes has observed the close of every lane it awaits. | `grant_of_words` proves it from `Paid` and `Passed`, two facts about each barrier word. In the model of [`phaseContract`](PhaseContract.md) they are `phase_paid` and `phase_passed`; for the cursors of [`ringContract`](RingContract.md), `ring_full_passed` and `ring_empty_passed`. For a ring with one lane per side nothing is left to assume (`ring_grant_single`). **Open:** that a kernel's words are instances of those models, with the arrival counts of [`arrivalContract`](ArrivalContract.md) and, for a fill, its byte count. |
| The view is what the kernel does. | The emitter, **trusted**. `test_models` checks it on small kernels, broken ones included; no proof covers it. |
| Annotations are true: an annotated access has the declared direction, agent and columns, and an unannotated or raw view is used only while its handle is open. | The author. Where a role annotates nothing, the emitter assumes the accesses its mechanism and declared fences allow. What it rules out is a named premise: that a thread role does not bulk-store a stage filled by threads, that an MMA role passes raw views only to MMAs, and that a TMEM slot is the one of the stage held. |
| `asyncRelay`: an asynchronous signal (a byte count, `tcgen05.commit`) also carries what its issuer had observed. | Hardware assumption. PTX §8.9.1.1 does **not** give it ([OrderAudit.md](OrderAudit.md), X2). It is needed where a fill or an MMA stands between two conflicting thread accesses, as in FA4's score slots. |
| `mmaReuse`: MMA completion orders its SMEM reads before a later write, generic or TMA, and a completed fill is visible to an MMA. | Hardware assumption, wider than in [FenceContract.md](FenceContract.md), which has only the generic write. |
| `tcgen05.wait::st` completes an earlier load of the same lane if a store came between them. | Hardware assumption, the one [`alias.py`](../../attn_gym/warpdrive/alias.py) makes. FA4's score slots need it. |

## Not claimed

- Liveness. A dropped return hangs and does not race. The checker still refuses it when the loop leaks a lease;
  a producer's `retire` in its place, which signals nothing, is accepted.
- Order between accesses of **one side in one epoch**: joined roles, the lanes of a role, or one lane that stores a
  stage and then bulk-stores from it. A fence missing there is not refused.
- Loads and stores by a role that signals with `tcgen05.commit`. One elected lane commits, so they are `uncovered`.
- `tcgen05` `before`/`after_thread_sync` fences, which `ptx_check.check_tcgen05_sync` checks on the PTX.
- TMEM regions with fewer slots than their ring has stages, buffers of one channel whose stages overlap crosswise,
  and spans whose loop goes on after the last signal.
- Named barriers, exclusive consumers, `external=` sides, overridden counts, and channels whose barrier
  pointer leaves the layer. These, and the line above, are `uncovered`.
- Payload values, bounds and lowering to PTX.

**Issue 1304 shows the limit.** The checker refuses a missing `wait::ld` on every channel that carries TMEM.
But the three handoffs that PR fixed in `gdn_bprop` take TMEM as raw views and signal through raw barriers.
They appear under `Report.boundaries`, so reverting the PR would **not** be refused. Annotating those views
(`tmem.access`) on a managed channel would bring them in.

## Coverage

One configuration per kernel, traced on CPU. `test_shipped_kernels` pins every channel's status.

| Kernel | Channels | Proved | Conditional | Uncovered | Lean (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `gemm` | 2 | 0 | 2 | 0 | 0.29 |
| `pgemm_clc_pair` | 5 | 3 | 2 | 0 | 0.41 |
| `fa4_fwd` | 6 | 5 | 1 | 0 | 0.58 |
| `fa4_fwd_clc_pair` | 9 | 7 | 2 | 0 | 0.81 |
| `fa4_bwd` | 11 | 11 | 0 | 0 | 0.63 |
| `fa4_bwd_2cta` | 13 | 12 | 0 | 1 | 0.77 |
| `sparse_mla` | 13 | 8 | 3 | 2 | 0.71 |
| `gdn_bprop` | 16 | 6 | 7 | 3 | 0.77 |
| `gdn_bprop_summary` | 11 | 10 | 1 | 0 | 0.70 |
| `gdn_prefill` | 16 | 2 | 6 | 8 | 0.75 |
| `gdn_recompute` | 6 | 4 | 2 | 0 | 0.46 |
| `gdn_summary` | 6 | 5 | 1 | 0 | 0.48 |
| `gdn_tinv` | 4 | 2 | 2 | 0 | 0.33 |
| `kda_bprop` | 19 | 9 | 7 | 3 | 0.94 |
| `kda_bprop_summary` | 9 | 8 | 1 | 0 | 0.62 |
| `kda_prefill` | 10 | 0 | 7 | 3 | 0.53 |
| `kda_prep_prefill` | 5 | 1 | 4 | 0 | 0.37 |
| `kda_recompute` | 8 | 0 | 4 | 4 | 0.37 |
| `kda_summary` | 7 | 0 | 4 | 3 | 0.38 |
| **Total** | **176** | **93** | **56** | **27** | |

Of the uncovered channels, most hand out a barrier pointer that could be used to wait. The rest have
overridden counts, an `external=` side, or a `peek` whose wait runs on different paths. The most common
premise, that a role "only loads from the stages it does not annotate", goes away once the role calls
`h.access(read=True)`. `kda_prep` needs a CUDA context to trace and is not in the table.

A wider sweep, not in the tests, ran 129 configurations: every GDN and KDA one in `test_wd_sync.KERNELS`, plus
the other GEMM and FA4 schedules, the decode kernels and the Qwen megakernel. Of 1,341 channels, 448 were proved,
552 conditional, 341 uncovered and none refused.

## Mutations

Every wait, return and fence of every proved or conditional channel is dropped in turn, and an access is
added after every return.

| Mutation | Must refuse | Refused | Redundant, still accepted |
| --- | ---: | ---: | ---: |
| Dropped wait | 566 | 566 (100%) | – |
| Dropped return | 563 | 563 (100%) | – |
| Access after return | 563 | 563 (100%) | – |
| Dropped `fence.proxy.async` | 86 | 86 (100%) | 53 |
| Dropped `tcgen05.wait::st` | 31 | 31 (100%) | 37 |
| Dropped `tcgen05.wait::ld` | 30 | 30 (100%) | 26 |
| Dropped bulk-store commit or wait | 34 | 34 (100%) | 46 |

A redundant fence is one that this channel does not depend on: it serves another channel, or a later wait
or group commit covers the same accesses. The test decides which fences are redundant with its own walk of the operations, which shares
the fence table with the checker but no code, and requires the two to agree on every fence.

These edit the view, so they test the checker and not the emitter. `test_models` tests the emitter, on small kernels
with a missing fence, a read before the wait, a load after the release, shared TMEM columns and so on.

[Controls.lean](Warpdrive/Cert/Controls.lean) shows the statement itself can fail. Each mutant there reaches a
race or a stray access from the initial state: `dropped_wait`, `late_access`, `dropped_proxy_fence`,
`dropped_load_wait`, `dropped_store_wait`, `dropped_bulk_wait`, `ownership_hole`, `narrow_scope` (issue 1227),
`wrong_target`, `wrong_word` and `elected_commit`. `contract_discriminates` refutes the contract for a
checker that skips the fences. `held_twice` reaches a second lap with two leases held and returned out of order.

## Run

```sh
cd formal/warpdrive && PATH=$HOME/.elan/bin:$PATH lake build && cd ../..
PATH=$HOME/.elan/bin:$PATH pytest -n 6 test/warpdrive/test_formal_cert.py
```

`certContract` uses only `propext`, `Classical.choice` and `Quot.sound`; `test_contract_axioms` checks this.

## Review this first

1. `HB`, `Protects` and `Conflict` in [Spec.lean](Warpdrive/Cert/Spec.lean): are these the races that matter, and is
   `asyncRelay` acceptable?
2. `_payload` and `_body` in the emitter: a missed access is the way to a false `proved`.
3. `_unmodeled`: anything it lets through must be modeled.

## Review record

- **Verdict:** changes required. The Lean statement is closed and reads as this page says. The premise
  inventory and two verdict labels do not match it yet (blocking list below).
- **Statement revision:** `1ee76594` (`Spec.lean`), checker `edd359b2`, emitter `fd430c44`; Lean 4.19.0.
- **Reviewer:** an independent agent, not the proof author, following [SpecReview.md](SpecReview.md).
- **Sources:** `channels.py:_End._arrive`, `_signal`, `Handle._close`; `kernel.py:WarpSpecialized.buffer`;
  `protocol.py:Event`; [OrderAudit.md](OrderAudit.md) X2; [FenceContract.md](FenceContract.md), elected lane;
  [ArrivalContract.md](ArrivalContract.md), counts per mechanism.
- **Checked, no finding:**
  - `certContract : ∀ V, View.check V = true → Certified V` has no other hypothesis. `Local` gives every trip
    count and branch outcome, `Step` every interleaving, with `Grant` as the guard of `take`.
  - `#print axioms` on `certContract`, `ring_grant`, `ring_grant_single`, the phase and ring lemmas and all
    controls: at most `propext`, `Classical.choice`, `Quot.sound` (`grant_of_words` without choice). An emitted
    module (`gemm`) too. No `sorry`, `native_decide`, `axiom` or `implemented_by` under `Cert/`.
  - **Controls.** Nine reach `¬ RaceFree` and two `¬ Leased` from `V.init` through `play_reach`, with
    `Protects` refuted in both directions. Each is one change from an accepted view; the baselines the file
    omits (`elected` with a `threads` seat, `unwaited` with `bulkWait 0`, one-take `pairwise`) check in scratch.
  - **Emitter probes**, toy kernels traced on CPU:
    - `refused`: a read after the last proxy fence, a fence in a branch or in a loop, a read in a loop after
      the fence, a pair ring with `remote_scope="cta"` (issue 1227), a missing commit fence before an MMA or
      bulk-store reader.
    - `conditional`, premise named: a raw signal before the access or issued twice, `unchecked("fence")` with
      no declared fence, missing TMEM waits.
    - `proved` with a boundary line: two rings over one buffer or over declared-overlapping buffers, TMEM
      written by a role that does not bind the ring.
  - `lake build` passes. `pytest -n 8 test/warpdrive/test_formal_cert.py`: 58 passed, 4 skipped.
- **Blocking:**
  1. **`Warps` seats rest on a premise this page omits.** `_End._arrive` runs `sync_warp()` and one elected
     lane arrives. The view gives each of the role's lanes its own `close`, `publishes` treats `.warps` as
     `.threads`, and `Grant` and `HB.sync` use every lane's close. That is the elected-lane assumption
     (`bar.warp.sync` as memory ordering), open in FenceContract.md and proved in
     [WarpReturn.md](WarpReturn.md) only under `Ptx94.Laws`. Add it to Premises. 35 of the 112 proved or
     conditional views of the 15 kernels traced here (all but FA4) have such a seat.
  2. **`asyncRelay` is not isolated, and is understated.** It is no hypothesis of `certContract`: it is
     `HB.sync` and `HB.trans` applied to the close of a `tma` or `umma` seat, so it is part of what
     "ordered" means. §8.9.1.1 does more than omit it: a complete-tx "does not transitively establish
     ordering with respect to prior instructions from the issuing thread", and X2 says not to build such
     edges. No control varies it. In scratch, with an asynchronous signal ordering only its own payload:
     `scores` with two reader lanes and a two-lane `Threads → Umma` operand ring both pass `check` and
     leave conflicts unordered (6 of 29, 2 of 12); `pairwise returns` and `turns 1` leave none. By a
     structural count, 45 of the 112 emitted views (36 of 59 proved) have a cross-lane clash whose only
     return path is such a signal. Required: quote the ISA text, name the rule in Lean or add the control
     both ways, and state how many channels depend on it. `mmaReuse` (the consumer arm of `Chan.wide`) and
     the `wait::st` rule (the second arm of `Fenced`) are built in the same way and have static controls
     only.
  3. **`proved` with a fill that the TMA check could not verify.** The channel stays `proved` and gets a
     boundary line. But `Protects.landed` and `Grant` on FULL are premises of that channel's own theorem,
     not something "no theorem speaks about". `RefilledRing(None)`, whose producer issues no copy, is the
     first `proved` row of `test_models`; 17 of the 59 proved views are in this state. Make it
     `conditional` with the premise named.
  4. **`self.buffer()` in a role that binds the channel leaves no event.** A consumer that releases and then
     writes `self.buffer("X")` is `proved` with no boundary line; so is one that keeps `h.data` past its
     `with` block. The page says boundaries list unbound buffers, but `kernel.buffer` records one only
     for a role that does not bind the channel. Record the call as a boundary or a premise, or name both
     cases under Premises and "Review this first".
  5. **`ring_grant_single` does not leave "nothing to assume".** It proves `Grant` for `counted who s`, a
     trace built from the ring's counters. Nothing couples `Cert.Reach` to `RingFifo.Reachable`, and no
     instance of `Paid` or `Passed` exists, so `grant_of_words` has no user. Say the binding is open for every
     channel.
- **Not blocking, recommended:**
  - Reach `retire`, a `branch` and `bulkWait` in an accepted view (all three play in scratch), and a race
    behind `bulk_groups` and `load_then_store`, which show refusals only.
  - Have `test_contract_axioms` check every control, and fail instead of skipping without `flash_attn`.
  - A conditional channel's emitted theorem is about the view with the assumed fences inserted; the
    premise is only in the module comment.
- **Not reproduced:** the four FA4 rows (skipped here, no `flash_attn`) and therefore the totals of the
  coverage and mutation tables; the 129-configuration sweep; `kda_prep`.
