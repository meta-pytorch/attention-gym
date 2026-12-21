# The SysComm contract: two GPUs, one directed ring

**[Grade M](Verified.md), model only. Review: accepted (two-GPU stride-one model, one §8.5 program, non-aliased mappings).**
[Statement](Warpdrive/SysComm/Spec.lean) · [Proof](Warpdrive/SysComm/Proof.lean) ·
[Controls](Warpdrive/SysComm/Controls.lean) · [Proposed lowering](SysCommDesign.md).

`Warpdrive.SysComm.sysCommContract : SysCommContract` covers every depth `d > 0`,
trip count `n ≥ 0`, generic or bulk payload, and direct or fenced system releases and
acquires. For **every finite reachable prefix**, `Safe` checks every enabled beat,
including one that would fault. All same-cell payload conflicts are ordered, no slot has more
than one unreturned issue, both writes finish before reading, and retirement returns
exactly `(slot, lap+1, lap+1)` for item `k` (`slot=k%d`, `lap=k//d`). The output is the
exact prefix of these samples, in order. `serial` constructs a completing execution
for every parameter choice; this is **not** V4. These are payload analogues of V1/V2
and a delivery property, not `VerifiedArtifact`.

## Model and premises

- The [design](SysCommDesign.md) supplies the protocol, not an existing kernel; `.sys` covers threads in one PTX §8.5 program with non-aliased mappings (see [virtual-address aliasing](SysCommDesign.md#lowering--ptx-isa-95) for PyTorch `symm_mem`). Two
  aggregate ends issue and retire in stride-one order from empty. `issue` acquires FREE;
  per-slot writes and publication can interleave arbitrarily across slots. `readX` acquires
  READY; `readY` includes successful load completion; `release` records both samples and
  signals FREE. Two disjoint, equal-size physical cells per slot, two ordered beats each
  way. A cell holds its write generation, not the expected read value. Ghost snapshots
  retain the epochs at issue and first read. `Chain` proves the frontiers
  `free ≤ ry ≤ rx ≤ ready ≤ y ≤ x ≤ issued ≤ free+1`; `visits_next` binds each slot's
  counts to the two global cursors. No global order of async completions is assumed.
- Host: zero-initialized private pads and payload tags, no other access, no aliases,
  peer-accessible mappings, aligned system-atomic words, no epoch overflow. Successful
  polls read the corresponding current word; retries stutter. No PTX weak-memory
  execution enumeration. Reads sample the physical cell at that step. The independent
  `Ordered` check uses the frontier of **all** prior conflicting beats: write→read via
  acquired READY, read→write via acquired FREE, write→write via prior store completion
  on the same issuer. Weak payload pairs have no §8.7.1 exemption.
- [PTX 9.5](SpecVersions.md) §§8.5, 8.7–8.9: signal operations are strong, generic,
  same word, complete overlap. `MorallyStrong` requires both scopes to include “the
  thread executing the other operation”; `Sync` also requires both patterns. Fence and
  access have the same scope here. Only base causality is transitively composed.
- **Async interpretation**, extending [OrderAudit](OrderAudit.md) X1–X6: full group
  observation covers destination writes (§9.7.10.28.6.2); completion is “followed by an
  implicit generic-async proxy fence” (§9.7.10.28.2). Assume this hands the issuer's
  effects to system release, including source-read retirement after matched local
  mbarrier completion on the return path. Assume a matched system acquire followed by
  the issuing thread's global async fence carries those effects into its next bulk
  operation (§9.7.15.4). **§8.9.5 alone gives no such cross-GPU async rule.** Missing
  bridges leave conflicts unordered *in this model*, not necessarily on a device.

## Evidence and limits

`senderGpu`, `receiverGpu`, `bareRelaxed` and `missingLoadFence` execute unordered
reads. `freeCluster`, `freeCta`, `barePoll` and `missingStoreFence` execute unordered
refills. `omittedWait` and `readOnlyWait` retire `(1,0)` then race the late Y write;
`skippedFree` overwrites held X and retires `(1,2)`. `wrap` reuses one slot;
`outOfOrder` publishes slot 1 while slot 0 is incomplete, then delivers 0 before 1.
All replay from initialization. No proof of lane joins, actual copy decomposition,
SMEM lifetimes, barrier phases, lowering, peer hardware, watchdogs, or fairness.

```sh
cd formal/warpdrive && PATH=$HOME/.elan/bin:$PATH lake build
```

## Review record

- **Verdict:** accepted for [two-GPU stride-one `SysRing` model; one §8.5 program, non-aliased
  mappings; grade M]. This covers the closed statement and this page. It does **not** cover the
  lowering table or `ptx_check` rules in [SysCommDesign.md](SysCommDesign.md): they stay a
  proposal, and the design items below come first before a lowering cites this contract.
- **Revision:** `18ca3240`; statement `26e74c63` (`Spec.lean`), controls `890bbd08`. Reviewed
  2026-12-21. Lean 4.19 build green. `sysCommContract` uses `propext`, `Classical.choice`,
  `Quot.sound`; the 13 control theorems use `propext`, `Quot.sound`. No fidelity run: no
  implementation exists.
- **Reviewer:** an independent agent, not the proof author, following [SpecReview.md](SpecReview.md).
- **Statement against this page:** they match. The quantifiers are in `SysCommContract`, not in
  proof signatures. Three things to read with it:
  - `Sync`, `ObservesStore` and `IntoPayload` hold for `managed` by construction. The theorem
    proves the counter frontier and exact delivery; the PTX content is those three definitions,
    which are assumptions and not derived.
  - `Safe.reuse` restates the `issue` guard; the invariant is `window`. `Safe.complete` states
    only `y`; `x` follows from `Chain`, not from `Safe`.
  - Both `≠ .relaxed` hypotheses are needed, and a generic payload is safe with no proxy fence
    and no group drain (reviewer scratch, not in the tree).
- **PTX 9.5 citations:** accurate, quotations checked against the archived text. §9.7.10.28.6.2:
  the default wait includes “Writes being made visible to the executing thread”, `.read` stops
  after the source reads, and `.sync_restrict::proxy::async` orders “not before subsequent
  generic-proxy accesses”. §9.7.10.28.2 has the implicit-fence sentence. §§8.9.2 and 8.9.4
  require the observed pair and both pattern endpoints to be morally strong. §8.9.5 has three
  proxy-preserved clauses, none for async accesses from two thread blocks. Every instruction in
  the table is valid 9.4 syntax. That the implicit fence composes with the issuer's system
  release is an assumption, as stated here: no thread owns that fence
  ([OrderAudit](OrderAudit.md) X1b).
- **Premises:**
  - ISA: §§8.5, 8.7–8.9 for the signal pair.
  - Interpretation, no owner: X1–X6 and the two cross-GPU async bridges above.
  - Host, nothing discharges them: zeroed private pads, no other access, peer mappings,
    system-atomic words, no overflow, **no aliases**, and **both ranks counting as one program**
    for §8.5 `.sys` (“all threads in the current program”). The last is in the design and missing
    from the host list here.
  - Built into the machine: stride-one cursors, one consumer, X before Y, an atomic successful
    poll with the first read beat, and FREE only after the last read beat.
- **Controls:** all replay from `init`.
  - Three change the execution: `omittedWait` and `readOnlyWait` (one trace, `out = [(0,1,0)]`)
    and `skippedFree` (`out = [(0,1,2)]`). They break `delivered`, and `skippedFree` also `window`.
  - Eight (`senderGpu`, `receiverGpu`, `bareRelaxed`, `missingLoadFence`, `freeCluster`,
    `freeCta`, `barePoll`, `missingStoreFence`) do not: `Enabled` ignores links and fences, so
    their states and outputs equal the accepted profile's, and `¬ Ordered` is the one false
    static conjunct at a reachable, executed beat with a prior conflicting access. They show
    the conjuncts are not vacuous. They cannot show a wrong value, because the model has no
    weak-memory behaviors.
  - Witnesses: `wrap`, `outOfOrder`, and `serial` for every `d` and `n`.
- **Not blocking, recommended:**
  - Add a get-side control. FREE-after-load is built in and cannot fail today. In a scratch copy
    with the `release` guard changed to `free < rx`, the accepted plan retires `(0,1,0)`, refills
    legally, then executes a `readY` that the unchanged `Ordered` rejects and that returns lap 2.
  - Add the one-program premise to the host list, and say that eight controls leave the
    transition system unchanged.
  - Add a control with both ends holding at once (reachable at `d = 2`, checked in scratch).
  - The header still reads “not independently reviewed”.
- **Design, outside this acceptance:**
  - **Aliases.** PyTorch's `map_block` reserves each mapping with no address hint, so two ranks
    reach one cell through different virtual addresses. §8.6 makes those different proxies:
    by §8.7 the signal pair is then not morally strong, and §8.9.5 clause 1 does not order the
    payload. The non-aliased profile has no known carrier. Name the alias fences PTX 9.4 gives
    (`fence.proxy.alias.release.sys` and `.acquire.sys`; the §9.7.15.4 example is this handoff)
    and §8.6.1.
  - **`sys-proxy` anchor.** `ld.relaxed.sys` (success) → `fence.proxy.async.global` →
    `fence.acq_rel.sys` → bulk issue passes `sys-pattern` and `sys-proxy` as worded. §8.8 limits
    an acquire to operations after its last instruction, so require the proxy fence after the
    end of the acquire pattern.
  - **Load drain on the back edge.** Require the True `try_wait` to follow the current
    iteration's issue, as the rule already says for signal polls.
  - **First use.** The model's `issue` never skips the FREE poll. Define “first use” as epoch 0
    after a collective reset, or drop both exemptions: a zero pad passes the poll anyway.
  - **Graph replay.** A captured kernel argument replays a stale starting epoch. Read it from
    device memory, or name the cross-rank reset node.
  - **Uncited text.** Bulk copies default to `.weak`. §9.7.10.28.4.1 `.relaxed.sys` with `.b128`
    (9.3), §8.6.1 and the async forms in §8.8 are the ISA's own system-scope cross-proxy
    statements; say why the weak forms are used. Async-groups are per thread (§9.7.10.28.1.1):
    the elected lane issues, commits, waits and releases.
- **Excluded:** as listed under limits, plus aliased or multi-process address spaces, a fence
  scoped differently from its access, mixed generic and bulk ends, byte order within a copy,
  several consumers, and timeouts.
