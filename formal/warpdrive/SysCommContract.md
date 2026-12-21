# The SysComm contract: two GPUs, one directed ring

**[Grade M](Verified.md), model only. Review: not independently reviewed.**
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

- The [design](SysCommDesign.md) supplies the protocol, not an existing kernel. Two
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
