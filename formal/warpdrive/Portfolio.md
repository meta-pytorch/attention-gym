# Warpdrive proof portfolio: beyond the single reader

This is the broad first pass. These are proofs about named contracts, not a list
of kernels certified on hardware. All modules in [Portfolio.lean](Warpdrive/Portfolio.lean)
are imported by the default Lake build, including their negative controls.
For the current coverage of each API operation, including the preview fence and scheduler
fixes prompted by these proofs, see the [primitive contract map](Primitives.md).

## One example that ties the pieces together

The [three-stage JointGemm capture](JoinedEvidence.md) has two different reasons
not to reuse an A/B stage too soon:

- **FULL:** two TMA transfers contribute **16,384 + 8,192 = 24,576 bytes**. The
  [transaction ledger](Warpdrive/FullTransactions.lean) proves that pending arrival
  and signed byte count both zero imply every positive-size, matched transaction
  has been issued and completed. This needs the *right* total and one ticket per
  transaction. Declaring just 8,192 bytes lets B complete and FULL open with A
  still in flight. Overdeclaring leaves the barrier waiting even after both finish.
- **EMPTY:** the four CUDA reader warps use `Threads`, so the required count is
  **4 × 32 + one MMA completion = 129**, not 128. Reader identity is not encoded in
  an mbarrier. [CountRing](Warpdrive/CountRing.lean) proves that, given the declared
  one-return-per-member discipline, the physical zero count implies the join of
  *all* members. In the [replay](Warpdrive/JointReplay.lean), 128 return while one
  CUDA lane still has not loaded. At 129 the refill blocks. At 128 the same actions
  let the old lane read after the overwrite. Only the correct kernel was run on GPU.

[`abHandoff`](Warpdrive/JointGemm.lean) combines the numerical EMPTY guard with
stage geometry. Different A/B root intervals or different slots cannot conflict.
For a conflicting pair on one slot, the [ring proof](Warpdrive/JoinRing.lean) locates
the matched [publication or return path](Warpdrive/FanoutPaths.lean), for any finite
prefix and ring depth greater than zero. Each reader owns its own advancing cursor;
a fast reader need not wait for a slow peer to read **another** stage. No ordering
between peer reads is assumed. Full-byte accounting is a separate proof about each
publication; converting PTX into correctly attributed tickets is still an obligation.

## What composes, and what does not

| Layer | Reusable result | Control that distinguishes it | Boundary |
| --- | --- | --- | --- |
| [Warp-aggregated return](WarpReturn.md) | A non-elected lane's read can be handed back through its own fence, a full-mask warp rendezvous, the elected arrival, and the issuer's matching wait. [JoinedReturn](Warpdrive/JoinedReturn.lean) relates that local proof to the outer ring on a common history. | In the [merged witness](Warpdrive/MergedWitness.lean), retag **only the reader's fence** to a different generation. The coarse return log is unchanged; the lane-level proof fails. | Election is not a memory fence. The mapped read, warp mask, cell/scope and the [PTX instruction-prose rules](OrderAudit.md) are required. `Warps` is a different mechanism from JointGemm's CUDA `Threads` side. |
| [Declared SMEM geometry](SmemPlan.md) | Root aliases preserve storage identity; all bytes of supported affine layouts, including the observed CuTe pointer swizzle, lie within the checked spans. [FA4 K/V composition](Warpdrive/FA4Overlap.lean) derives same-stage handoff evidence when actual modeled K/V bytes intersect. | In a legal half-width V view, V[1] collides with K[0] at byte **16,384**. Each view alone fits. | This is not bounds checking for arbitrary pointers, nor proof of MMA SMEM completion. The layout transcription and actual instruction coverage still matter. |
| [Exclusive / round-robin ownership](ExclusiveEpoch.md) | Owner, stride and number of waits, including an uneven final round. A matched rendezvous plus the reuse bound makes a parity wait exact. | All six epochs can have unique owners while an owner skipping five polls an out-of-window parity before *any* fill. | A statically correct partition is not a grant, an acquire fence or a progress guarantee. |
| [TMA store source lifetime](BulkStore.md) | Generic writers must publish to the async issuer. The issuer's returning `wait_group.read N` credits older committed **source reads**, not the new group or completed GMEM writes. | If two groups read the same physical byte, `.read 1` plus handback cannot authorize overwriting it; another lane's wait cannot retire the ticket either. | A matched EMPTY handback is external, not supplied by the bulk wait. Destination visibility to other threads is separate. |
| [TMEM allocation retirement](TmemRetire.md) | In the group-1 machine, checked retirement leaves no outstanding access to freed columns. [`owners`](Warpdrive/TmemRetire.lean) gives the existing alias-composition theorem a cut between two allocations' effects on its logical timeline. | Waiting for the wrong kind/issuer, missing a participant, or freeing before a matched commit observation can leave a stale access that lands in the next allocation. | The enrolled physical config requires distinct threads, exact count and allocator membership. FA4 has 416 modeled exits; the matching observation of every MMA commit is **not** established for its binary. A trace-time cut is not itself PTX causality. |
| [Finite protocol liveness](Liveness.md) | For correctly normalized straight-line operations, acyclic dependencies, a topological certificate, a complete run and absence of stuck nonterminal prefixes are equivalent. | Two balanced channels can deadlock across roles. In the depth control, one stage stalls; two stages complete. Balanced events with a missing initial epoch are also refused by the continuity check. | No guarantee about user work, hardware scheduling, dynamic branches, loops, or fairness. Liveness is not payload ordering. |

## Evidence and next boundary

From the repo root:

```sh
cd formal/warpdrive
lake clean && lake build
lake env lean --stdin <<'LEAN'
import Warpdrive
#print axioms Warpdrive.JointGemm.abHandoff
#print axioms Warpdrive.JoinedReturn.countedRefill
#print axioms Warpdrive.TmemRetire.retire
LEAN
```

[JoinedEvidence.md](JoinedEvidence.md) gives a reproducible compile-only PTX probe.
It checks role dispatch and operands of the actual JointGemm barrier and copy sites;
a short count, a B copy pointed at EMPTY, and a removed fence fail at those sites,
not just at a hash check. Both existing GB300 numerical oracles passed, including
13 K tiles with ragged edges. They are independent observations, not an admission.
In particular the unmodified kernel still uses the **original first-use EMPTY poll**;
none of these proofs silently assigns it the newer first-use bypass.

The most useful gap for the next pass is **dynamic effect-to-ticket provenance**:
which commit, from which issuer, on which phase, did the participant actually
observe? That one question gates both a mixed-reader release and a TMEM deallocation.
The proofs above identify how to use that evidence once available; they do not
turn an annotation, a static PTX site, or a sampled trace into the evidence itself.
