# The ring contract: an mbarrier `Ring` is a bounded FIFO

**Statement:** [`RingFifo/Spec.lean`](Warpdrive/RingFifo/Spec.lean), definitions only; review
this file. **Proof:** [`RingFifo/Proof.lean`](Warpdrive/RingFifo/Proof.lean).

## What it says

The whole statement is one closed proposition, `RingContract` in the spec, proved as
`ringContract`. Any change to what is claimed is a diff of the spec file. For every depth `d ≥ 1`, under either first-use lowering and every barrier semantics that
agrees with PTX on the documented `try_wait.parity` cases, every reachable state of the ring
satisfies the following.

| Theorem | Meaning |
| --- | --- |
| `refines` | Every ring step is a step of a bounded FIFO of capacity `d`: the producer starts an item only while fewer than `d` are unconsumed, and the consumer reads only published items. |
| `complete` | Every FIFO step the contract allows is taken by a ring step. The ring never blocks where the FIFO could proceed (single step, not a progress guarantee). |
| `delivered` | The items the consumer has read are exactly `0, 1, 2, …` in order: no gaps and no duplicates. Together with `Step.wait`, each comes from the stage the producer wrote it to. This is a safety property; it does not say every published item is eventually read. |
| `exclusive` | The producer and the consumer never hold the same stage. |
| `bounded` | `consumed ≤ produced ≤ consumed + d`. |
| `fullWaitTargets` | Under either lowering, every FULL wait uses a documented operand equal to the parity of its target phase, and the target is the current or immediately preceding phase (`Targets`). |
| `reuseWaitsDocumented` | Under `wait="reuse"`, every wait, EMPTY included, satisfies `Targets`. |
| `standardFirstLap` | Under the standard lowering, the same holds from the second lap on. On the first lap the EMPTY wait is exactly `(0 completions, operand 1)`, which PTX does not document. |

## What it assumes

- **One hardware assumption, `Barrier`.** `try_wait.parity` behaves as PTX 9.5 §9.7.15.16.19
  documents: it passes on the parity of the immediately preceding phase and fails on the
  current one. Nothing else about the barrier is assumed.
- **The standard lowering also assumes `FreshPasses`.** A fresh barrier passes a parity-1 wait.
  This is the convention CUTLASS relies on, not a documented PTX rule ([Bootstrap.md](Bootstrap.md)).
  The reuse lowering does not need it.

The theorems are stated for a single use profile and the model omits several things; both are
listed in the spec's *Model profile* section. Briefly, the profile is:

- one lease per end, managed operations only;
- cursors are each end's held-or-next state;
- `commit` means publication completed.

Out of the model: memory ordering, barrier initialization, the PTX poll-before-next-arrive
rule, and termination.

## Evidence

- **The contract is grade M** in [Verified.md](Verified.md)'s terms: a Lean proof about a model
  of the ring.
- **The statement is reviewed** under [SpecReview.md](SpecReview.md); see the review record
  below. [Controls.lean](Warpdrive/RingFifo/Controls.lean) supplies:
  - reachable wraps at depths 2 and 3, with every step kind and both ends holding at once;
  - seven mutants that must fail, each a changed implementation or capacity: a producer that
    never waits, a missing phase flip, an early or late reuse latch, capacity `d+1`, a wrong
    FULL parity, and a repeated item ID with correct counters;
  - two examples where a passing parity bit names the wrong generation;
  - two bootstrap checks: the standard lowering depends on the fresh-barrier convention, and
    the reuse lowering does not.
- **Fidelity is checked against the real code.** `test/warpdrive/test_formal_ring_spec.py`
  drives the real CUTLASS `PipelineState` and Warpdrive's `_take` reuse decisions on CPU, and
  compares them with the Lean definitions.
- **Bound to compiled PTX** ([RingTranslation.md](RingTranslation.md)). A Lean decoder and
  interpreter read the captured PTX bytes themselves and prove three things:
  - the cursor arithmetic of both reuse ends and both GEMM ring ends computes `advance` for
    every in-domain register value;
  - the reuse barrier sites have the right addresses and operands;
  - every completed loop path of the reuse kernel admits `Step.acquire` or `Step.wait`,
    **provided** the PTX cursor matches the model's held-or-next cursor at the loop header,
    the end is free, the barrier arena fits in 32 bits, and a successful poll at the computed
    address means `B.passes` for the model barrier (`PtxAdmission.ringAdmission`). Replay over
    any number of turns (`prefixReplay`) does not establish these premises.

  Still missing: deriving `commit` and `release` from elected TMA transactions and joined
  arrivals, and the whole-module quantifier that grade F requires.

Unlike the earlier per-slot results (`Parity`, `RingTail`), this contract covers every depth
and the whole ring at once. It isolates the single PTX case it relies on, and proves that the
reuse lowering avoids that case.

## Review record

- **Verdict:** accepted for the aggregate, stride-one mbarrier-ring profile, grade M.
- **Statement revision:** `7ee555a6` (`Spec.lean`). Later commits changed only proofs, controls
  and documentation.
- **Reviewer:** an independent agent, not the proof author, following [SpecReview.md](SpecReview.md).
- **Sources:**
  - `kernel.py:WarpSpecialized._make_end`;
  - CUTLASS `pipeline/helpers.py:make_pipeline_state`, `PipelineState.advance`;
  - `channels.py:_End.__init__`, `_next`, `_take`, `_reuse_wait`;
  - PTX 9.5 §9.7.15.16.5.1, .8, .12 and .19.
- **Issues found and resolved:**
  - the model's cursor and `commit` are not the code's register or handle close; this is now
    stated in the profile;
  - a parity bit does not identify a phase; fixed by `Targets`;
  - the quantifiers lived in proof signatures; fixed by the closed `RingContract`.
- **Excluded:** per-participant arrivals, physical barrier binding, poll-before-next-arrive,
  payload visibility, termination, and other `Ring` profiles (named barriers, tail and drain,
  tokens, previews, several leases).

## Re-run

```bash
cd formal/warpdrive && PATH=$HOME/.elan/bin:$PATH lake build Warpdrive.RingFifo.Proof
```
