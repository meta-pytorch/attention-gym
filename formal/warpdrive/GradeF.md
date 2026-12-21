# InteriorSample: one Grade-F artifact

[Warpdrive.GradeF.verified](Warpdrive/GradeF/Proof.lean) proves the six
[Verified](Verified.md) clauses for the sole entry of
[reuse-second.ptx](fixtures/reuse-second.ptx) (capture b5ce4358, CUDA 13.4.59,
PTX 9.4, sm_100a). The claim uses [fragment S](Warpdrive/GradeF/Spec.lean) at 2b41c8ab:

    theorem verified : VerifiedArtifact (S := S) reuseSecondBytes interiorContract

Every accepted launch has a completing execution. Every reachable prefix is defined,
race-free and write-confined. No nonfinal prefix is stuck, no infinite run is fair,
and every final execution returns the specified FP32 bits.

## What the statement trusts

- **Host and reference (T3, T5).** One isolated 64-thread CTA, fresh 16,512-byte
  shared workspace aligned to 1,024, and disjoint resident input/output ranges aligned
  to 16/4 bytes. [Domain](Warpdrive/GradeF/Contract.lean) checks address bounds and
  signed height `64*n < 2^31`; `admits` witnesses every such natural n, including zero.
  The host supplies an immutable, compact, unswizzled tensor map: n consecutive 64×64
  BF16 tiles. Only workspace and 4n output bytes may change. For each t < n the result
  is [sample (17,5)](experiments/second.py), element 1093 of tile t, widened by shifting
  left 16 bits (NaNs become `0x7fffffff`). The load displacement is 2314 − 128 = 2186 bytes.
- **Instructions (T1).** [Decode](Warpdrive/GradeF/Decode.lean) parses the module from
  `include_str` (97 instructions in each capture, counting both retry branches). [Interpreter](Warpdrive/GradeF/Interpreter.lean)
  evaluates register and predicate operations before scheduling: control and addresses
  are payload-independent. A symbolic BF16 load feeds conversion and store; observation
  follows the last matching beat, load and store. Loop fuel exhaustion faults. A failed
  poll includes its retry branch; elapsed time is abstract. Full-mask elections use one
  arbitrary but stable winner. [Binding](Warpdrive/GradeF/Binding.lean) caches syntax,
  not evidence: Lean checks decoding and [binding_all](Warpdrive/GradeF/LocalProof.lean)
  proves the lane plan. Neither the plan nor a Python extractor defines S.
- **Execution and order (T1, T4).** [Semantics](Warpdrive/GradeF/Semantics.lean) starts
  with an empty trace. Lane order and collective rendezvous constrain interleavings.
  FULL requires an arm and all 4096 two-byte beats; EMPTY requires 32 arrivals.
  [Barrier](Warpdrive/GradeF/Barrier.lean) checks phase windows even on timeout.
  [Memory](Warpdrive/GradeF/Memory.lean) uses physical bytes, initialization publication,
  same-lane order, and [X1a–X6](OrderAudit.md) as interpreted for this fragment, not
  trace order. Exemptions cover same-lane identical instructions and same-word barrier
  atomics, never overlapping async payloads. All instructions
  and beats must retire; weak fairness requires continuously enabled occurrences to run.
- **Boundary (T2, T6).** Lean 4.19.0 and its standard axioms. Fidelity of S to the ISA,
  ptxas, driver and hardware is trusted, not proved. No source/lowering theorem, general
  PTX validator, other topology, concurrent launch or GPU result is claimed.

## Negative controls

[Controls](Warpdrive/GradeF/Controls.lean) proves successful decoding **and** failure
under the same S and contract, at n = 3 with elected lane 0. The three edits each
remove one instruction from the original bytes before decoding.

| Theorem | Bytes | Reachable violation |
| --- | --- | --- |
| `afterRelease` | [separate capture](fixtures/reuse-after-release.ptx) | ¬ RaceFree: first load unordered with slot-zero refill |
| `noFence` | delete `fence.proxy.async.shared::cta` | ¬ RaceFree: same conflict without the reader fence |
| `noGuard` | delete the first-lap skip branch | ¬ Defined: parity 1 on fresh EMPTY |
| `noFlip` | delete producer phase XOR | ¬ Defined: parity 1 on first reuse before EMPTY completes |

Run `timeout 180s lake build` here. The five `#print axioms` checks report only `propext, Classical.choice, Quot.sound`.
[Independent spec review](SpecReview.md): not reviewed.
