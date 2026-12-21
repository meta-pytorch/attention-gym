# What "formally verified" means for a Warpdrive kernel

This page is the definition. Every other page in this folder states which part of it a result
supplies, and at which evidence grade. The normative form is the Lean module
[`Verified.lean`](Warpdrive/Verified.lean), built by the default `lake build`. Where the prose
and the Lean disagree, the Lean wins and the prose is a bug.

## Definition

Fix three things:

- **the artifact**: the exact bytes handed to the assembler (a PTX module today), with the
  selected entry, ABI and target;
- **the semantics `S`**: a named, versioned transition system for those bytes. A step is an
  instruction of one thread or an action of an asynchronous engine: a TMA beat, an MMA
  operand read, a barrier phase completion. `S` also fixes:
  - each step's per-cell reads and writes;
  - the memory model's order on a trace and its race exemptions;
  - the undefined states;
  - successful completion;
  - the fairness premise;
- **the contract `c`**, with three parts:
  - the launches the kernel accepts (`c.domain`): shapes, alignment, non-aliasing, and the
    descriptor facts PTX cannot see;
  - the cells it may write (`c.mayWrite`): outputs and owned workspace;
  - what a completed execution must expose (`c.spec`).

The kernel is **formally verified** with respect to `S` and `c` when there is a closed,
machine-checked Lean proof of `VerifiedArtifact bytes c`. The bytes must decode under `S` to
a program `k`. For every launch `l` the contract accepts, the following must hold.

| | Clause | Lean | Meaning |
| --- | --- | --- | --- |
| V0 | Inhabited | `Inhabited` | The domain is non-empty, and every accepted launch has an execution that completes successfully. |
| V1 | Defined | `Defined` | No reachable state is undefined. Examples: an out-of-bounds or misaligned access, a wait outside its documented phase window, a mixed-size race, an invalid descriptor, a trap, TMEM use after dealloc. |
| V2 | Race-free | `RaceFree` | In every reachable trace, two distinct steps that access a common **physical cell**, at least one writing it, are ordered by `S`'s memory model in one direction or are exempt. Cells are bytes, TMEM lane × column and mbarrier words, never buffer names. The order need not be transitive. Asynchronous engine actions are steps, so a TMA write races a generic read unless ordered. |
| V3 | Confined | `Confined` | No reachable step writes a cell outside `c.mayWrite`, not even temporarily. |
| V4 | Terminates | `Terminates` | Every maximal behavior completes. A reachable non-final state always has a next step, so there is no finite deadlock. No infinite execution is fair, so there is no livelock or lost wakeup under the scheduling premise. |
| V5 | Correct | `Correct` | Every reachable final state's observation satisfies `c.spec` for its launch. |

**Safe** means V0–V3, the tier the Warpdrive primitives are designed to supply by
construction. **Verified** means V0–V5. "Formally verified" with no qualifier always means
Verified, and always names the artifact, `S` and `c`.

Three properties of this shape are deliberate:

- **Safety is judged on every reachable finite trace (V1–V3).** It covers transitions into
  undefined states, so a semantics cannot drop a faulting or stuck branch by having runs
  only of complete executions.
- **Progress is judged on maximal behaviors (V4).** A finite stuck state fails it even when
  no infinite run exists. An infinite fair polling loop fails it rather than counting as
  "not done yet".
- **V0 is not optional.** An empty domain, or a launch with no completing execution, would
  make V1–V5 vacuously true. `not_verified_of_empty_domain` and
  `not_verified_of_unfinishable` are the controls. `OneStore.verified` shows the definition is
  satisfiable: a one-store kernel is Verified under a toy semantics.

### Race freedom and the PTX memory model

V2 asks the memory model, not a stronger house rule. PTX ISA §8.7 does not count a
*morally strong* pair as a race. Such a pair uses the same proxy and overlaps completely,
and is either in program order or two strong operations with mutually inclusive scopes.
`S.exempt` carries exactly that. mbarrier operations are atomic on their word under their
own rules. A plain store aliasing the barrier word is still a conflict.

The protocol theorems prove something stronger: `OrderedConflicts` orders **every**
conflicting pair, so it never needs an exemption. `ordered_of_orderedConflicts` shows the
stronger statement implies V2.

## What the definition excludes

- **No result about a model stands in for the artifact.** A theorem about a hand-written
  state machine or a transcription of PTX is evidence, not an instance, until a proof ties
  it to every reachable trace of the decoded bytes.
- **No checker run counts.** Only a Lean proof establishes a clause. A trusted Python
  checker, a passing test, a CUTracer trace or a fuzz campaign may find bugs; none
  establishes a clause. A checker counts only when it is proved sound in Lean or emits a
  Lean proof.
- **No hidden narrowing of the domain.** A bounded or single-launch domain ("n ≤ 32
  iterations", "this launch") is a legitimate claim when advertised as such. It certifies
  nothing beyond itself. A claim about a public API requires that every launch the API
  accepts lies in `c.domain`.
- **No source-level claim.** The CuTeDSL source, Warpdrive declarations and `describe()`
  express intent. The artifact is what is verified.
- **No SASS or hardware claim.** A PTX-level claim trusts ptxas, the driver and the GPU to
  implement `S` (T2 below).
- **Isolation is part of the claim.** Unless `S` and `c` say otherwise, a claim assumes the
  kernel runs alone on memory the contract describes. Concurrent kernels, programmatic
  dependent launch, host writes and CUDA Graph replay with reused workspace are out of
  scope unless modeled. A fresh-workspace assumption has failed in practice
  ([DynamicWork.md](DynamicWork.md)).
- **Determinism is not required** unless `c.spec` demands it.

## Trusted base

A verification claim is exactly as strong as the following, and must cite each by version.

| | Trusted item | Today's instance |
| --- | --- | --- |
| T1 | The semantics `S`: decoding, the per-instruction effects, the memory model and its exemptions, the undefined states, completion and the fairness premise. `S` must be fixed independently of the kernel. If `S` lets `orders` be total, `undefined` be empty or a decoder ignore its bytes, then nothing has been verified. | [GradeF.S](GradeF.md) for InteriorSample. Other models: [PTX ISA 9.5](SpecVersions.md) as read in [OrderAudit.md](OrderAudit.md); its named rules X1a–X6, which cover the TMA↔generic fragment audited there; and per-proof operational models (`TmaPhase`, `Device`, `BulkModel`, `MmaHandoff`). |
| T2 | That ptxas, the driver and the hardware implement `S`. | Unverifiable here. CUTracer and runtime oracles can refute it, never confirm it. |
| T3 | The contract's host facts: descriptor contents, allocation sizes and classes, alignment, non-aliasing. | Python host checks, plus premises such as `MapBound` ([Launch.md](Launch.md)). The tensor map is opaque to PTX. |
| T4 | The fairness premise: weak fairness among threads and engines, and co-residency of CTAs that wait on one another. | See `GradeF.Fair` for the single-CTA case. Only V4 depends on it. |
| T5 | That `c.spec` captures the intent: an independent reference, with tolerance and NaN policy where relevant. | `GradeF.Reference` for InteriorSample: exact BF16→FP32 widening for non-NaNs; any FP32 NaN for a BF16 NaN. |
| T6 | The Lean kernel and the standard axioms (`propext`, `Classical.choice`, `Quot.sound`), audited by `#print axioms` on the closed certificate. | Lean 4.19.0. |

## How Warpdrive is meant to reach it

The thesis is that a kernel author proves nothing about synchronization. Warpdrive proves it
once per primitive, and each kernel discharges only mechanical obligations:

1. **Primitive theorems**, once per primitive. Each says the primitive's plan is race-free
   (and, where applicable, live) for any trip count. Examples: `Slot.raceFree` and `compose`.
2. **Lowering theorems**, once per lowering and supported PTX fragment. Each says every
   reachable trace of the emitted fragment, under `S`, *realizes* the plan (`Realizes` in
   [Refinement.lean](Warpdrive/Refinement.lean)). Realizing the plan means:
   - every step maps to a plan effect with a covering footprint;
   - distinct conflicting steps map to distinct effects;
   - every conflicting pair the plan orders is ordered by `S`'s memory model.
3. **Conformance**, mechanical and per compile. The kernel uses each primitive within its
   contract, and every access of every role is accounted to a lease or a separated region.
   Every `unchecked` block carries its own effect and ordering obligation. The result must be
   a Lean proof, or the output of a checker proved sound.
4. **Contract discharge**, per launch: host checks establish `c.domain` (T3).

[`raceFree_of_realizes`](Warpdrive/Verified.lean) composes steps 1–3 for V2. The plan may
depend on the trace, and because `Slot` bounds the number of leases, each finite trace takes
its own plan. A protocol proved directly at its concrete endpoints, as `SharedReaderRun` is,
can skip the plan and use `ordered_of_orderedConflicts`. V1 and V3 compose from
per-primitive bounds and phase windows plus each role body's indexing. V4 composes per-role
progress, the protocol graph ([Liveness](Liveness.md)) and T4. V5 splits into dataflow (which
tile reaches which role and output) and the role bodies' arithmetic.

**Raw code.** An `unchecked` region, a raw barrier or an escape hatch is not outside the
definition. It is a hole in step 3: until the author supplies its effects and orderings as a
Lean obligation, the kernel is not Verified, whatever the rest proves.

## Evidence grades

Every result in this folder has one of these grades. Only **F** is formal verification.

| Grade | Meaning |
| --- | --- |
| **F** | A closed Lean proof of the clause for the decoded artifact, for all launches in the stated domain, under a stated `S`. |
| **M** | A Lean proof about a model of a primitive or protocol. Its correspondence to the artifact is not proved. |
| **C** | A program checked the actual PTX: exact-text recognition, a bounded extractor, a static lint. The check is not proved to imply the clause. |
| **H** | A Lean proof or check about the host plan: masks, layouts, allocation geometry. |
| **O** | Observed: runtime oracles, traces, fuzzing. |

## Status at this commit

[InteriorSample](GradeF.md) has a closed **grade F** proof of V0–V5 for one captured
module under a restricted PTX semantics. It proves the lane traces directly; it does
not establish a lowering theorem for a primitive or certify other users.

### By clause outside this artifact

| Clause | Best evidence today | Grade | Blocking gap |
| --- | --- | --- | --- |
| V0 | Native runs and replays of the test kernels. | O | No corresponding proof of completion for these kernels. |
| V1 | Launch bounds for the TMA toy ([Launch.md](Launch.md)); TMEM geometry ([TmemPlan](Warpdrive/TmemPlan.lean)); descriptor decoding for one GEMM tile ([GemmOperand.md](GemmOperand.md)). | M, H, C | **The default lowering's captured PTX has no documented basis for its first EMPTY wait.** On any positive trip count it polls operand 1 on a phase-0 barrier, outside the window PTX documents (`Admission.firstWaitOutsideWindow`, `Bootstrap.firstEmptyUncovered`). Its timed `bra.uni` retry also needs a guard uniformity that PTX does not guarantee. These are missing justifications, not demonstrated failures ([Bootstrap.md](Bootstrap.md)). The opt-in `wait="reuse"` lowering avoids both on its supported profile, but that does not settle V1. |
| V2 | TMA toy in its model: `Admission.checkedPayload`, conditional on a Lean exact-text recognizer (`Admission.conditional_iff`). Two readers share one theorem ([Reuse.md](Reuse.md)). The compiled `Gemm()` corner CTA of a four-CTA launch ([MmaHandoff.md](MmaHandoff.md)). | M; C for the bindings | No lowering theorem (step 2), no proved conformance (step 3). Generic↔async order rests on X1–X6. For MMA, both payload endpoints are async, and the missing rule is tcgen05 completion-to-causality ([MmaIsa.md](MmaIsa.md)). |
| V3 | Physical SMEM/TMEM separation of the plan ([SmemPlan.md](SmemPlan.md)). | H | Nothing about role-body stores. |
| V4 | No stuck prefix for finite, straight-line normalized channel graphs ([Liveness.md](Liveness.md)). | M | Loops, dynamic control, TMA, named rendezvous and T4 are not modeled. |
| V5 | Tile coverage and output separation (`RasterWork.eachTileOnce`, `outputSeparated`, [RasterBand](RasterBand.md)). Source-tile routing for bounded launches (`ItemRoute.readOrigin`, [Extend.md](Extend.md)). | M, C | No value-level specification for these kernels (T5). |

### By core primitive outside this artifact

No primitive has a lowering theorem (step 2), so no entry is above grade C. The middle
column names the strongest evidence tied to real PTX, where any exists.
[Primitives.md](Primitives.md) lists the further model contracts: fixed `Slots`, token
freshness, sharing modes, tails, role placement and barrier storage.

| Primitive | Primitive theorem (grade M) | Evidence on real PTX | Not established |
| --- | --- | --- | --- |
| Ring / Channel: `produce`, `commit`, `wait`, `release` | `Slot.raceFree`, `Handoffs.raceFree` for any lease count; parity exactness across wraps (`producerWaitExact`, `oneOutstanding`) | C: the reuse users, two-stage `Tma → Threads`, `wait="reuse"`, one CTA, a Python extractor checked for 1..32 iterations ([Reuse.md](Reuse.md)) | Other roles and depths, clusters, any lowering theorem. The default lowering's first wait (V1). |
| `Tma(tx_bytes)` FULL accounting | `FullTransactions.ready_iff`; per-cell beat model (`Beats`, `Device`) | C: JointGemm static site binding ([JoinedEvidence.md](JoinedEvidence.md)) | Per-iteration binding; descriptor contents (T3). |
| `Threads` / `Warps` joined return | `CountRing`; `JoinedReturn.countedRefill` proves the read→refill edge under explicit laws; warp return ([WarpReturn.md](WarpReturn.md)) | C: the 129-vs-128 count at JointGemm's init site | That every counted participant is an executed arrival. |
| `Umma` commit and MMA SMEM reads | `TmemLease.slotSafe`; GEMM issue-to-commit model ([MmaHandoff.md](MmaHandoff.md)) | C: one `Gemm()` corner CTA, one launch, four K iterations | tcgen05 completion-to-causality from the ISA; clustered and `cta_group::2` MMA. |
| Fences: `commit_fence`, `release_fence`, preview, unread release | `BulkModel.baseline` with negative controls; `HandleUse.Loop.conservative_fenced`; [FencePolicy](FencePolicy.md) | C: fence site on the reuse path; PTX regression tests | That every fence override is equivalent. |
| TMEM allocation and retirement | `TmemRetire.retire` (group 1) | C: static `check_tcgen05_sync` on FA4 teardown ([Integration.md](Integration.md)); O: CUTracer | That every MMA commit is observed before dealloc, e.g. on FA4's 416 exits. |
| TMA store groups | `BulkStore.reuseSafe`, `observedEffect`, `exitSourceSafe` (source-read retirement; a full wait also gives destination visibility to the issuer) | C: one FA4 epilogue site listing | Publication of the destination to other threads; the whole epilogue. |
| Named barriers, `Turnstile` | `NamedRound`, `TurnHandoff` | None | Payload order and lowering. |
| Cluster, multicast, remote arrivals | Host-plan identities (`ClusterTargets`, [PrimitiveContracts.md](PrimitiveContracts.md)) | H: host masks for 16 cluster geometries | Every device-side clause. |
| Barrier init and wait modes | First-use substitution (`ProducerPoll.Run.projected`) | C: Bootstrap audit of the captured PTX | Initialization publication; the default first wait (V1). |
| `SmemPlan`, `TmemPlan` | Physical separation and overlap, nested aliases | H: FA4 K/V and S/P overlaps derived | Arbitrary indexing inside role bodies (V1, V3). |
| Work streams and schedulers | `WorkCoverage.existsUniqueTurn`, `RasterWork`, `RasterBand`, `LocalWork`, `DynamicWork`, `CancelWork` | C: CLC coordinate-guard PTX regression ([CancelWork.md](CancelWork.md)); O: tile-ID replay | That the compiled roles perform each turn; CLC's `Grid.guarded` is a transcription. |
| `unchecked` and escape hatches | None, by design | None | Everything: an obligation for the author (step 3). |

### What remains for reusable primitive proofs

1. **Generalize the Lean `S`** for the typed PTX fragment these kernels actually emit: the mbarrier
   family, the TMA copy, `fence.proxy.async`, generic loads and stores, `elect.sync`,
   branches and cursor arithmetic. X1–X6 become derived facts or explicit fields of `S`
   rather than prose, and the grade-M operational models are rebased onto it.
2. **A lowering theorem for the managed ring on `wait="reuse"`** against that `S`, for all
   trip counts. That is the first step-2 result.
3. **Conformance that emits Lean proofs**, together with the role bodies' V1/V3 obligations,
   for the two-stage TMA→Threads reader and then `Gemm()`. That would establish Safe via reusable lowering proofs.
