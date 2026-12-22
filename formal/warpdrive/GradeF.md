# InteriorSample: one Grade-F artifact

**Statement review:** accepted at ccf642b9 for [`reuse-second.ptx` alone; one isolated 64-thread
CTA; the payload-independent PTX 9.4 profile fragment `S`; grade F]. See [Re-review](#re-review).

[Warpdrive.GradeF.verified](Warpdrive/GradeF/Proof.lean) proves the six
[Verified](Verified.md) clauses for the sole entry of
[reuse-second.ptx](fixtures/reuse-second.ptx) (capture b5ce4358, CUDA 13.4.59,
PTX 9.4, sm_100a). The claim uses [fragment S](Warpdrive/GradeF/Spec.lean):

    theorem verified : VerifiedArtifact (S := S) reuseSecondBytes interiorContract

Every accepted launch has a completing execution. Every reachable prefix is defined,
race-free and write-confined. No nonfinal prefix is stuck, no infinite run is fair,
and every final execution meets the FP32 output relation.

## What the statement trusts

- **Host and reference (T3, T5).** One isolated 64-thread CTA, fresh 16,512-byte
  shared workspace aligned to 1,024, and disjoint resident input/output ranges aligned
  to 16/4 bytes. [Domain](Warpdrive/GradeF/Contract.lean) checks address bounds and
  signed height `64*n < 2^31`; `admits` witnesses every such natural n, including zero.
  The host supplies an immutable, compact, unswizzled tensor map: n consecutive 64×64
  BF16 tiles. Only workspace and 4n output bytes may change. For each t < n the result
  is [sample (17,5)](experiments/second.py), element 1093 of tile t. The load displacement
  is 2314 − 128 = 2186 bytes. [Reference](Warpdrive/GradeF/Contract.lean) requires exact
  BF16→FP32 widening (append 16 zero bits, including for signed zeros, subnormals and
  infinities). For a BF16 NaN, the set of possible outputs must instead be **all and only
  FP32 NaNs**, with no fixed sign or payload (PTX 9.4 §9.7.10.24).
- **Instructions (T1).** [Decode](Warpdrive/GradeF/Decode.lean) parses the module from
  `include_str` (97 instructions in each capture, counting both retry branches). [Interpreter](Warpdrive/GradeF/Interpreter.lean)
  evaluates register and predicate operations before scheduling. Control and addresses
  are payload-independent, so `S.init` runs each lane's script to completion. `S.State` holds
  the launch, occurrence graph and trace, with no register or memory bank. A symbolic
  BF16 load feeds conversion and store; observation follows the last matching beat, load
  and store and relates each output address to its possible values. S hardcodes this
  kernel's profile: a 32-byte barrier arena, init counts 1 or 32, 8192-byte copies as
  4096 two-byte beats, and loop fuel `n` (exhaustion faults). A failed poll includes its
  retry branch; elapsed time is abstract. Full-mask elections use one arbitrary but
  stable winner (PTX §9.7.15.15). [Binding](Warpdrive/GradeF/Binding.lean) caches syntax,
  not evidence: Lean checks decoding and [binding_all](Warpdrive/GradeF/LocalProof.lean)
  proves the lane plan. Neither the plan nor a Python extractor defines S.
- **Execution and order (T1, T4).** [Semantics](Warpdrive/GradeF/Semantics.lean) starts
  with an empty trace. Lane order and collective rendezvous constrain interleavings.
  FULL requires an arm and all 4096 two-byte beats; EMPTY requires 32 arrivals.
  [Barrier](Warpdrive/GradeF/Barrier.lean) checks phase windows even on timeout.
  [Memory](Warpdrive/GradeF/Memory.lean) uses physical bytes, initialization publication,
  same-lane order, and [X1a–X6](OrderAudit.md) as interpreted for this fragment, not
  trace order. The `forward` and `async` rules assume `Legal` traces: V2 must be read
  together with V1. Exemptions cover same-lane identical instructions and same-word barrier
  atomics, never overlapping async payloads. All instructions
  and beats must retire; weak fairness requires continuously enabled occurrences to run.
- **Boundary (T2, T6).** Lean 4.19.0 and its standard axioms. Fidelity of S to the ISA,
  ptxas, driver and hardware is trusted, not proved. No source/lowering theorem, general
  PTX validator, other topology, concurrent launch or GPU result is claimed.

## Negative controls

[Controls](Warpdrive/GradeF/Controls.lean) proves successful decoding **and** failure
under the same S at n = 3. The PTX mutations use `interiorContract` and elected lane 0.
The V5 control instead changes only the requested element: the actual sample is a NaN,
its neighbor is zero, and `0xffc00001` is a possible output only for the former.

| Theorem | Bytes | Reachable violation |
| --- | --- | --- |
| `afterRelease` | [separate capture](fixtures/reuse-after-release.ptx) | ¬ RaceFree: first load unordered with slot-zero refill |
| `noFence` | delete `fence.proxy.async.shared::cta` | ¬ RaceFree: same conflict without the reader fence |
| `noGuard` | delete the first-lap skip branch | ¬ Defined: parity 1 on fresh EMPTY |
| `noFlip` | delete producer phase XOR | ¬ Defined: parity 1 on first reuse before EMPTY completes |
| `noArrive` | delete the EMPTY arrival (line 139) | ¬ Terminates: [fair infinite polling](Warpdrive/GradeF/NoArrive.lean) after all enabled work retires |
| `wrongElement` | original bytes, request element 1092 | ¬ Correct: the load samples 1093 |

Run `timeout 180s lake build` here. The `#print axioms` checks for `verified` and the controls
report only `propext, Classical.choice, Quot.sound`.
The [independent spec review](SpecReview.md) below records the re-review acceptance and the retained original review.

## Review record

### Re-review

- **Verdict:** accepted for [`reuse-second.ptx` alone; one isolated 64-thread CTA; the
  payload-independent PTX 9.4 profile fragment `S`; grade F].
- **Revision:** `ccf642b9`, reviewed 2026-12-21 by an independent agent, not the proof author,
  following [SpecReview.md](SpecReview.md). Statement files last changed at `c3a24197` (Memory,
  Contract), `0bc521e0` (Decode, Interpreter, Spec), `dfd02da4` (Semantics), `a6780e08` (Action,
  Machine, Code, Stamp, Barrier) and `03e19832` (Verified.lean); fixtures at `b5ce4358`. All are
  ancestors of this commit. Lean 4.19.0: `lake build WarpdriveGradeF` is green here and from an empty build
  directory on `git archive ccf642b9`. `verified`, the six controls and `noArriveRun` use
  `propext`, `Classical.choice`, `Quot.sound`; `decodedNoArrive` uses `propext`. No `sorry`,
  `native_decide` or added axiom. No device run.
- **Item 1, NaN bits: resolved.** `Memory.cvt` is now a relation: any FP32 NaN for a BF16 NaN,
  the shifted bits otherwise. `Reference` no longer calls it. `Contract.Widen` restates the
  classification and the widening (`x ++ 0#16`), and `cvt_iff` in the proof module Correct joins
  the two. The quotation is in §9.7.10.24 of the archived PTX 9.4 and 9.5. The same section says
  “By default, subnormal numbers are supported” for sm_20+, and Decode accepts only the unmodified
  `cvt.f32.bf16`. Reviewer scratch, not in the tree:
  - By IEEE field, `isF32NaN v` iff the exponent is `0xff` and the fraction is nonzero. For a
    NaN `x`, `Widen x v` iff `v` is such a NaN. Otherwise `Widen x v` iff `v` has the sign,
    exponent and fraction of `x` followed by 16 zero fraction bits.
  - For a constant tile `x`, `verified` gives a reachable final state whose first output word
    can hold `v` iff `Widen x v`. For `0x7fc1` and `0xff81` that includes `0xffc00001`, `0x7f800001`
    and `0x7fffffff`, and excludes ±inf and zero. For `0x8000`, `0x0001`, `0x807f`, `0x7f80` and
    `0xff80` the only outputs are `0x80000000`, `0x00010000`, `0x807f0000`, `0x7f800000` and
    `0xff800000`.
- **Item 2, statement revision: resolved.** The claim no longer cites `2b41c8ab`; the revision is
  the one recorded here. “Instructions (T1)” now says `S.State` has no register or memory bank
  and lists the profile constants `S` hardcodes.
- **New controls:**
  - `wrongElement` changes only 1093 to 1092 in the contract, with the same `Domain`, `MayWrite`
    and `Widen`. At n = 3 with sample `0x7fc1` and zeros elsewhere, `0xffc00001` is observable
    at the first output and the mutated contract forbids it. V5 can fail, on a noncanonical NaN.
  - `noArrive`: the evaluated `noArriveBytes` differ from the fixture by line 139 alone, and
    `scripts` shows each lane's script at `exampleLaunch` is the original minus its arrivals.
    `noArriveRun` is an `InfiniteRun` from `S.init` at an accepted launch: a finite prefix retires
    every enabled occurrence, then one eligible wait fails its poll forever. Nothing is enabled
    in the suffix, so the run is weakly fair. `Fair` is satisfiable and the second V4 clause
    can fail.
- **Not blocking:**
  - `Widen` and `cvt` share `isF32NaN` from Memory, so the reference does not check that
    predicate. The field-wise scratch above does. Restating it in Contract would close this.
  - V3 still has no control; the store bound in `Valid` shadows it.
  - Nothing proves the `noArrive` run avoids undefined states. By inspection its polls stay
    inside `Window`.
  - The sentence above this record, “records the pre-fix statement”, now describes the original
    review only. Of its other recommendations, only the `Exempt` remark is still open.
- **Excluded:** as under Boundary. NaN samples are in scope.

### Original review (pre-fix statement, recorded at 67d4f648)

- **Verdict:** changes required. Two blocking items; nothing else found blocks acceptance for
  [`reuse-second.ptx` alone; one isolated 64-thread CTA; the payload-independent PTX 9.4
  fragment `S`; grade F].
- **Blocking:**
  1. **NaN bits.** `Memory.cvt` sends every BF16 NaN to `0x7fffffff`, and `Reference` calls the
     same `cvt`: it is not an independent reference (T5), and V5 proves bits that `S` invented.
     PTX 9.4 §9.7.10.24, unchanged in 9.5: “For cvt.f32.bf16, NaN input yields unspecified NaN.”
     `Domain` leaves `tile` free. Reviewer scratch, not in the tree: for sampled element
     `0x7fc1`, `verified` gives a final state whose only output is `0x7fffffff`. Either exclude
     NaN samples in `Domain`, or let `S` return any FP32 NaN and `Reference` accept any.
     Verified.md and the README inherit the claim.
  2. **Statement revision.** `2b41c8ab` is not an ancestor of this branch. The same tree is
     `0bcb443b`; the statement files last changed at `0bc521e0` (Decode, Interpreter, Spec),
     `a19377c5` (Memory), `5988a3a4` (Contract) and `dfd02da4` (Semantics).
- **Revision:** `03e19832`, reviewed 2026-12-21. Lean 4.19.0, `lake build WarpdriveGradeF` green. `verified`,
  the four controls and `binding_all` use `propext`, `Classical.choice`, `Quot.sound`; `decoded`
  uses `propext`. No `sorry`, `native_decide` or added axiom. The two `unsafe evalTerm`
  elaborators in Binding only reify literals that `decide +kernel` rechecks. Fixtures unchanged
  since `b5ce4358`. No device run.
- **Reviewer:** an independent agent, not the proof author, following [SpecReview.md](SpecReview.md).
- **Decoding (reviewer scratch):** deleting or duplicating any one of the 150 lines leaves
  `decode` unchanged only for the 17 comment and blank lines; of the other 133, 90 change the
  `Program` and 43 are rejected. Operand edits (load displacement, wait parity register, store
  pointer, expected bytes, init count, coordinates, barrier offsets, branch targets and
  predicates) are each rejected or change the `Program`; each accepted one changes a lane script,
  except the `try_wait` time hint. Also ignored: comments and `.reg` counts beyond “> 0”. The
  after-release capture has other register numbers and decodes through the same function. The
  import closure of [Spec](Warpdrive/GradeF/Spec.lean) excludes `Plan`, `Names` and every proof
  module.
- **What `S` is.** `S.State` is a launch, an occurrence graph and a trace: no registers, no
  memory. `S.init` runs `script` on each lane to completion for one winner; `S.step` fires one
  instruction occurrence or one beat of that graph and never reads the program again. That is
  exact for the decodable operations, because no register effect depends on the schedule: the
  loaded half feeds only `cvt` then `st`, tokens are tagged, shuffles occur only in the straight
  prefix, and the retry predicate is scoped. Scratch: load-to-address, payload into a cursor or
  loop predicate, and a token used as a pointer each emit `fault`. “Instructions (T1)” above
  discloses this.
- **Sources,** quotations checked in the archived PTX 9.4 (SHA-256 `e9e398f3…`):
  - §9.7.15.15: “the same leader thread is elected for the same membermask every time” (the
    stable winner; `S` quantifies over all 32);
  - §9.7.10.6 `shfl.sync`; §9.7.15.16.19 wait window (`Window`); §9.7.15.16.5.1 “at least one
    test_wait or try_wait … which returns True … before an arrive-on operation in the subsequent
    primary phase” (`CanSignal`); §9.7.10.28.1 read before completion (`Covered`);
  - §9.7.15.4 `.mbarrier_init` and §9.7.15.1 `bar.sync` (`Ordered.init`);
  - [OrderAudit](OrderAudit.md) X1a (`reverse`), X1b (`forward`), X2–X6 (`async`, `Pairs`,
    per-beat cells).
- **Premises:**
  - Interpretation, no owner: X1a–X6; init publication, which OrderAudit lists as not covered;
    barrier operations atomic on their word.
  - Host (T3): one 64-thread CTA, the 16,512-byte window, an immutable input, and the tensor-map
    geometry. `S` hardcodes that geometry: 4096 two-byte beats from `input + 2·(64·y + x + k)`.
  - Built into the machine: a 32-byte barrier arena at the workspace base, init counts 1 or 32,
    expected bytes 8192, `x = 0`, `y % 64 = 0`, loop fuel `n`, and a lane's k-th use of a barrier
    is phase k. Each fails closed as undefined. `S` is therefore a profile semantics, not one
    “fixed independently of the kernel” as Verified.md T1 asks.
- **Controls:** the four decode through `S.decode` and fail for `interiorContract` from `init` at
  `exampleLaunch`. The three edits remove exactly lines 137, 67 and 100. They kill V1 and V2
  only; nothing in the tree kills V3, V4 or V5.
- **Not blocking, recommended:**
  - A V5 control. Scratch: `¬ Correct (kernel .good)` for a contract sampling element 1092.
    `reuse-wrong-source.ptx` and `reuse-wrong-output.ptx` already decode, with every copy at
    `y = 0` and every store at `out` respectively.
  - A V4 control. Without line 139 the module still decodes and the producer never passes its
    first reuse wait; an infinite polling run there would also show `Fair` is satisfiable. V3 is
    shadowed by the store bound in `Valid`.
  - State that `S.State` has no registers or memory, cite §9.7.15.15, and say that `forward` and
    `async` are sound only on `Legal` traces, so V2 is not quotable without V1.
  - `Exempt`'s same-lane disjunct is subsumed by `Ordered.generic`.
  - The line above still reads “not reviewed”.
- **Excluded:** as under Boundary, plus NaN samples until item 1 is resolved.
