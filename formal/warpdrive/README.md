# Kernel contracts for Warpdrive

**Definition first: [what "formally verified" means for a Warpdrive kernel](Verified.md)** ([Lean](Warpdrive/Verified.lean)). It fixes the clauses, the trusted base and the evidence grades, and records the status at this commit: [one captured InteriorSample module](GradeF.md) is verified under a restricted PTX semantics.

## Contracts

Each contract is one closed Lean proposition in a spec file you can review on its own. It is
proved separately and checked against the real Python code. See each review record for the
[statement review](SpecReview.md) verdict. Grades are those of [Verified.md](Verified.md).

| Contract | Claim | Grade | Binding to real code |
| --- | --- | --- | --- |
| [Ring](RingContract.md) | An mbarrier `Ring` is a bounded FIFO of capacity `d`. Items are read in order, never twice, and never from a stage the producer holds. Every wait targets the right phase. `wait="reuse"` needs no undocumented PTX case. | M | CPU fidelity test against `PipelineState` and `_take`. A Lean decoder proves the compiled cursor arithmetic (reuse and GEMM) and the reuse loop's barrier sites ([RingTranslation.md](RingTranslation.md)). |
| [Raster](RasterContract.md) | Raster decode is a bijection from `[0, m·n·l)` onto the tile box, for either orientation and every positive swizzle width. | M | CPU fidelity test against the real `Raster` decode. |
| [Fences](FenceContract.md) | For every accepted channel declaration, the default fences discharge each modeled cross-proxy SMEM obligation under X1a, X1b and the hardware assumption `mmaReuse`. | H | Enumerates the real `derived_fences` and `Channel.fences` over 214 declarations and 62,918 accepted override/scope settings. |
| [SMEM stages](SmemStagesContract.md) | Every stage of a profiled buffer is a nonempty, aligned, in-bounds span covering its physical bytes (including SW128), and stages do not overlap. | H | Five real CuTe allocations: three satisfy `Profile` and `Contract`, two fail `Profile`. |
| [Arrivals](ArrivalContract.md) | Per barrier, phase and CTA, the programmed init count equals the arrivals the signal sites deliver, and every UMMA mask bit targets a real rank. | M | CPU replay of `_arm` and `_signal`: 9 kernels, 274 rank/slot checks, 35 distinct Lean claims, including per-lane `CpAsync` arrivals. |
| [Phases](PhaseContract.md) | For one mbarrier word under any delivery order, every wait attempt sees the right completion count (a retry sees `g`, a pass `g+1`), no phase is reused before every declared waiter passed it, and only a declared final credit is unobserved at storage retirement. The repaired GDN and KDA bprop raw signals satisfy it over any item list, given two named handoff premises. | M | [GB200 per-thread traces](PhaseContract.md#device-fidelity) matched the plans in 56/56 runs on `9eb406f3` and mismatched in 36/56 on `240512c5`, where the bug controls match observed traces; the handoff premises remain open. |
| [Channel certificate](CertContract.md) | In a channel that the checker accepts, conflicting accesses in different epochs or on opposite sides are ordered and complete, and no access is outside a lease, for every interleaving, trip count and branch outcome. | M | Tier 1 accepts **154/154 internal managed channels** across 19 kernel configurations (154/176 overall), with no Lean per kernel: 14 proved (including `gdn_prefill.beta` with `CpAsync`), 140 conditional (including the [guarded preview](CertContract.md#guarded-previews) in `gdn_bprop.state`), none refused. The 22 uncovered channels use 10 `external=` sides, 10 raw barrier pointers and 2 count overrides. Of the conditional channels, 67 need `async_relay`, which PTX §8.9.1.1 does not give. The barrier-grant rule is proved for roles coupled to their barrier words; that the PTX implements those words, and the emitter, are trusted. Every dropped wait, return and needed fence is refused. |
| [Tier 2, `wdcheck`](Tier2.md) | A compiled checker of real PTX: a channel it verifies has no undefined step and no unordered conflict, for every launch in its domain. | V1 and V2 per channel, under its PTX semantics; the Lean compiler is trusted | The [19-kernel CPU survey](Tier2.md#beyond-the-kernels-above) verifies **30 channels** (previously 22), with 56 refused and 104 uncovered. All 19 modules decode; their wall times sum to 130.89 s. New: six in `kda_bprop_summary` (13.14 s), `gdn_bprop_summary.dout` (3.88 s for the module) and all stages of `gdn_tinv.gate` (20.79 s). No per-kernel Lean. The compiled CpAsync control verifies; `gdn_prefill.beta` is exported but refused at an MMA (18.00 s for the module). `reuse-first` and `reuse-second` still verify outside the survey. |
| [SysComm](SysCommContract.md) | Two GPUs sharing a `d`-slot symmetric-memory ring with `.sys` READY/FREE epochs have ordered payload conflicts, no slot lapping, and exact in-order delivery for generic and TMA-bulk payloads. | M | Model only (no kernel yet); 11 reachable mutation controls + [proposed Warpdrive `SysRing` design](SysCommDesign.md) (flagging PyTorch `symm_mem` virtual-address aliasing and `fence.proxy.alias`). |

**Bugs found by this work**, each with a regression test:
- **Arrivals:** sharing one `Ring` between two kernels silently rewrote the first kernel's
  EMPTY count from 32 to 128, which would hang it. A UMMA mask override could also target a
  nonexistent CTA.
- **Fences:** four default-fence gaps on tcgen05/UMMA paths:
  - paired MMA reading peer-CTA operands with no cluster release/acquire;
  - a previewed `consume_unread` lost its warp sync;
  - TMEM release lacked `before_thread_sync`;
  - an acquire's fence skip leaked into a named rendezvous.
- **SMEM:** a negative-stride layout reached 124 bytes below its stage (into the barriers);
  a swizzle on Int32 emitted a misaligned store across the stage boundary; an alias was
  under-aligned.
- **Scheduling:** a static extent above `INT32_MAX` was silently truncated, losing work; an
  idle CTA divided by a wrapped zero; `TilePersistent` along y or z could launch an invalid
  grid.

Earlier:
- the preview fence dropped across loop backedges ([HandleUse.md](HandleUse.md));
- the CLC coordinate query was unguarded ([CancelWork.md](CancelWork.md));
- the atomic workspace was shared across captured graphs ([DynamicWork.md](DynamicWork.md)).

## Background

**Start here: [Warpdrive GEMM Walkthrough](gemm_walkthrough.html) ([run the notebook](gemm_walkthrough.ipynb)).** Follow one real output tile from the TMA load through MMA to the predicated store, and test what it means for both input copies to have completed. The [companion proof walkthrough](verified.html) ([notebook](verified.ipynb)) compares a valid reader, a late load and a copy of the wrong tile. [Bring your own claim](Extend.md) shows how to specialize a theorem without changing the runtime. The [kernel contract map](KernelContracts.md) covers work assignment, token freshness, publication, safe reuse and progress.

[Default and optional proofs](Extend.md): for the supported `Tma → Threads` profile the offline checker supplies the managed handoff with no user-written Lean. Authors may import `Capture.handoff` and prove properties of their own stores in a [separate file](clients/OwnOutput.lean).

**Prove the protocol once; check how each kernel uses it.** A kernel should supply
its role bindings, control flow, and a conservative account of its actual memory
effects. It should not need a new proof that a correctly used ring can wrap safely.
The prototype checks one captured PTX module and proves payload race freedom **in a
restricted model of its handoff**. It is not an unconditional PTX, compiler or hardware
certificate. In fact the captured kernel is **not admitted under the documented wait
window alone**: its first producer wait asks for parity 1 on a phase-0 barrier. See
[the bootstrap result](Bootstrap.md). The [second-kernel reuse experiment](Reuse.md)
adds an opt-in lowering that avoids those two wait assumptions and checks two real users
with a single reader contract. Existing kernels keep the original lowering by default.

[Does EMPTY cover the fourth MMA?](MmaHandoff.md) follows the last use of a real A/B stage before the producer refills it. Moving `release()` before one `cute.gemm` keeps every barrier count and the instruction histogram intact. The instruction order and operand descriptors, not the counts, distinguish the two programs.

[Who still owns this GEMM stage?](PrimitiveContracts.md) checks the actual clustered `PersistentGemm` host plan, then composes target identities, numeric return counts and tail drainage. The [primitive map](Primitives.md) lists the public contracts, which have proofs, and which still need a device binding.

[When can an unread pass skip the fence?](HandleUse.md#two-rules-for-the-pass-fence) A role can read a tile through `peek()` in one iteration and release it with `consume_unread()` in the next. The old lowering dropped the fence needed before refill. The corrected rule covers every modeled trip count, including zero, without adding a fence to ends that never peek.

Two scheduler contracts also exposed implementation bugs. [Cancellation](CancelWork.md) has no coordinate on failure: the fixed helper predicates the PTX coordinate query itself, rather than selecting its result afterwards. [Atomic work assignment](DynamicWork.md) needs fresh zero counters: two independent graphs captured on one stream must not share the first graph’s initialization. The [device regression](../../test/warpdrive/test_atomic_workspace_graph.py) checks that the second graph can replay first. These are specific fixes and contracts, not whole-kernel proofs.

The [broader proof portfolio](Portfolio.md) collects the multi-reader ring, warp return,
exclusive ownership, swizzled SMEM aliases, TMEM retirement, bulk stores and straight-line
liveness. Its JointGemm and FA4 cases separate reusable theorems from artifact-specific evidence.

## Rebuild the reading pages

The HTML files are offline reading copies of the executed notebooks. From the repository root, in a notebook environment with `nbconvert` installed, regenerate them in this order (the GEMM page links to the other output):

```sh
python -m formal.warpdrive.experiments.render_walkthrough formal/warpdrive/verified.ipynb formal/warpdrive/verified.html
python -m formal.warpdrive.experiments.render_walkthrough formal/warpdrive/gemm_walkthrough.ipynb formal/warpdrive/gemm_walkthrough.html
```

## Run

With [elan](https://github.com/leanprover/elan) installed, from the repository root:

```sh
cd formal/warpdrive
lake clean && lake build
lake exe warpdrive-check --self-test
lake exe warpdrive-check --model fixtures/tma-toy.ptx
```

Without `--model`, the checker returns exit 1 for the baseline (conditional only).
The compiled no-fence profile also returns 1, even in model mode; an unknown file
returns 2. Exact profile recognition is not a general-purpose PTX verifier.

The pin is Lean 4.19.0 (`lean-toolchain`), using only its standard library. With elan
this needs no default toolchain: `elan toolchain install leanprover/lean4:v4.19.0` once,
then `lake` selects it from `lean-toolchain`.

**PTX version.** The semantics are cited against PTX ISA 9.5; the fixtures declare
`.version 9.4`, which CuTeDSL 4.8.1 and 4.9.0 both still emit. [SpecVersions.md](SpecVersions.md)
has the section-by-section 9.4→9.5 re-audit and what a CuTeDSL update does to each checker.

## What's proved

| Contract | Lean result | Still owed by the caller or backend |
| --- | --- | --- |
| One physical slot, any finite prefix of leases | [`Slot.raceFree`](Warpdrive/Protocol.lean): if each lease is read-only or has at most one accessor per physical cell, sound publication and return order every conflicting pair across leases. No final drain required for the last open lease. | Complete effect/participant coverage; every relevant access really falls between its bookends, including **asynchronous effects**, not merely issue sites. |
| Ring wrap | [`oneOutstanding`, `producerWaitExact`, `consumerWaitExact`](Warpdrive/Parity.lean): at most one FULL is outstanding per slot. For the two-stage advancing cursor, both local wait bits match the intended generation across any number of wraps. | Show the actual instructions refine those transitions and cursors, that waiter counts correspond to completed generations, and that the initial EMPTY credit is valid. A missing return gate breaks the argument. |
| Barrier accounting | [`fullReady`, `allArrived`](Warpdrive/Barrier.lean): with one matched transaction per FULL phase, zero pending arrivals **and** zero signed transaction bytes require both arming and completion, in either order. An EMPTY count backed by one ticket per participant cannot complete with a missing participant. | Establish matching, bounded counters, phase validity, and actual per-lane tickets. The hardware does not authenticate lane identity. |
| Storage and alias reuse | [`StageLayout.separate`](Warpdrive/Storage.lean) derives disjointness from physical extents/strides. [`compose`](Warpdrive/Protocol.lean) combines safe components with disjoint footprints **or** an ordered retirement before reuse of the same cells. | Justify physical footprints, root identity and bounds. See the [TMEM lane/column, slot and allocation proofs](Warpdrive/TmemPlan.lean). Actual accesses, outstanding operations and safe teardown still need independent evidence. |
| Kernel inheritance | [`Realizes.inheritSafety`](Warpdrive/Refinement.lean) transfers the result if extraction conservatively covers conflicting effects and the abstract order really protects their concrete endpoints. | Give this refinement for **every legal execution**, not one recorded schedule. The concrete endpoint relation is deliberately **not** assumed transitive across proxies. |

### Worked case: one producer, two stages, generic SMEM readers

[`TmaToy.payloadSafe`](Warpdrive/TmaToy.lean) models the payload in the existing
single-CTA TMA fixture. A fill touches 8,192 bytes; the consumer reads the first
and last BF16. The proof derives disjointness between the two stages and shows
that each producer lease has one fill and each consumer lease is read-only. It
then applies the shared primitive result for **any tile count**, conditional on
matching handoffs. There is no per-kernel schedule enumeration.

Two fresh compiles produced [the same PTX 9.4 witness](Witness.md). It contains
both FULL publication and EMPTY return; the consumer's proxy fence is on the
return path before refill. Compiling with an empty release-fence override removed
**only that instruction**. Warpdrive still verified the TMA byte count but said
the fence was unverified: the actual reader was missing from the annotations.

**The checked chain:**

1. [WitnessDecode](Warpdrive/WitnessDecode.lean) recognizes both complete PTX files by
   exact rendering. The baseline CFG forces the reader through the fence; the compiled
   mutant bypasses it. Wrong barriers, predicates and extra loads are rejected. This
   recognizer deliberately rejects even equivalent compiler listings.
2. [CursorLowering](Warpdrive/CursorLowering.lean) executes the same typed PTX arithmetic
   used by the recognizer. For every successful local iteration the cursor, backedge,
   byte addresses and parity match the plan, with signed/unsigned width bounds proved.
   The [launch checks](Launch.md) cover the source, output, descriptor schema and
   16,512-byte shared allocation. The actual driver tensor map is opaque.
3. [TmaPhase](Warpdrive/TmaPhase.lean) proves matching phases for independently advancing
   lanes. Arm and issue may elect different lanes. A checked execution has both stages in
   flight, reverse completion order and reuse of stage zero. No progress assumption is needed.
4. [TmaPayload](Warpdrive/TmaPayload.lean) assigns the 4,096 BF16 fill effects and two loads
   physical byte footprints. [TmaWitness](Warpdrive/TmaWitness.lean) recovers the matched
   instructions in the executed prefix for every conflicting pair.
5. [BulkModel.baseline](Warpdrive/BulkModel.lean) proves ordered conflicts for the model.
   Chapter 8 alone does not specify a generic↔async proxy-preserved edge. The proof uses
   separate rules for observing *this copy's* completion and for the reader fencing before
   a later refill. [The ISA audit](OrderAudit.md) identifies exactly where those rules come
   from and what their interpretation assumes. Causality is not assumed transitive.
6. [The top-level theorem](Warpdrive/Admission.lean), `checkedPayload`, starts with an
   operational execution, **not a phase witness supplied by the caller**. It joins
   [per-lane grants](Warpdrive/ProducerPoll.lean), permits [independent BF16 writes](Warpdrive/Beats.lean)
   in any order within or between outstanding copies, and reconstructs a phase witness
   for each physical cell. Completion requires all 4,096 beats, not just issue. The
   [device simulation](Warpdrive/Device.lean) uses actual phase bits and signed byte counts;
   the separate [queue proof](Warpdrive/Transactions.lean) does not assume FIFO delivery.
   The native self-test replays three fills (12,288 writes), reverse completion order,
   32 producer and 32 consumer contributions per tile, and a stage wrap. It rejects a
   premature join, premature completion and duplicate beat.

### What extends to FA4 TMEM

The [TMEM plan](Warpdrive/TmemPlan.lean) resolves nested aliases and proves bounds and
separation at physical lane/column granularity. S[1] and P[1] really overlap at column
192; using P's width as its stride would put it at 128. [TmemLease.slotSafe](Warpdrive/TmemLease.lean)
uses the same ring proof for mixed read/write leases. It credits the specific MMA A-read →
D-write and aligned load → store pairs, not a blanket same-warp order. Issuing QK before
PV fails this positive certificate. FA4's emitted operand mapping, completion, 256-participant
handoff and deallocation are **not** verified. See the [CUTracer study](Integration.md)
for production observations and mutants.

## Admission rule for a kernel

1. Export the managed protocol with physical storage and effect footprints by role,
   lane, slot and generation. Unknown pointers, raw async operations and unmodeled
   branches must yield **not certified**, not an empty effect set. A role is not
   one atomic participant just because it has one name.
2. Check the kernel-specific obligations: effects stay within leases, writers
   within a lease do not collide, all aliases refer to the correct physical cells,
   and every conflicting pair lies within the composed domains. Read-only sharing
   is legal. Reuse after release requires actual completion by every prior user.
3. Prove the managed primitive's lowering in one supported PTX fragment and reuse
   that theorem for admitted instantiations. Pin target, PTX version and supported
   qualifiers; reject unsupported lowerings. CUTracer can disprove an assumed
   correspondence or expose a missing case, not prove it for all executions.

**Strict verdict and next engineering step.** The instruction slice and the operational
model are not a whole-ISA interpreter. Even with the launch and address checks, the
captured positive-trip entry asks for an undocumented first-use credit and assumes
uniform predicates at its timed `@P1 bra.uni` retries. The [bootstrap audit](Bootstrap.md)
gives the evidence and a candidate that avoids both obligations: skip EMPTY on each
slot's first use and use an ordinary predicated branch for polling. The model proves
the first-use substitution. The [follow-up](Reuse.md) compiles and times that option,
checks two independently written consumers and rejects a real compiled use after release. A production
certificate should also bind the actual descriptor and operands, account for every
raw access, and explicitly adopt or further validate the [PTX interpretation](OrderAudit.md).
CUTracer is complementary binary evidence, not the missing universal proof.
