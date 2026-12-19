import Std

/-! # The ring contract: a `Ring(d, …)` is a bounded FIFO of capacity `d`

This module is the **statement**: definitions only, no proofs. It is the part a reviewer
must read and agree with; `RingFifo/Proof.lean` proves it.

Three layers, each named so a review can check it separately:

1. `Fifo`: the abstract contract, a bounded queue of capacity `d`.
2. `Barrier`: the one hardware assumption, the documented case of
   `mbarrier.try_wait.parity` (PTX ISA 9.5 §9.7.15.16.19), stated over completed-phase counts.
   Nothing about memory ordering or data visibility is assumed or concluded here.
3. `Ring`: Warpdrive's ring as the code runs it: one producer cursor and one consumer cursor
   (`PipelineState`: index, phase bit), per-stage FULL and EMPTY barriers, and the two
   first-use lowerings. Ghost fields (laps, counts, slot contents, reads) exist only to state
   the contract; the code never reads them.

## Model profile

The contract covers this use of a ring, and claims nothing outside it:

- One producer end and one aggregate consumer end, each with at most one outstanding lease,
  advancing by one stage per lease through managed `acquire`/`commit` and `wait`/`release`
  only: no raw state, tokens, `peek`, `span`, `tail` or `consume_unread`.
- `pIndex`/`cIndex` and the phases are each end's held-or-next cursor, not the registers of
  the compiled code (`_End._take` advances its register before the wait returns).
- `commit` is the **publication** of the item: the FULL phase completing. For a `Tma`
  producer that completion is the transaction bytes landing, not the Python handle closing.
  Splitting arming from completion, and several outstanding leases, are future work.
- Each signal is one barrier completion. Refining per-lane arrivals to a completion is a
  separate obligation (`JoinCounter`, `CountRing`).
- `wait="reuse"` is restricted by the code to two-stage `Ring(Tma(...), Threads)`; for
  `d ≠ 2` the reuse results are about the model only.

Outside the model, and so not concluded: memory ordering and data visibility (the PTX memory
model); barrier initialization and its publication; PTX's requirement that each phase be
observed by a passing wait before an arrive-on of the next phase (§9.7.15.16.5.1), since an
aggregate completion is not one arrive-on; wait retries, scheduling fairness and termination.
Completeness below is single-step: an enabled contract step is taken by some ring step, not
that a run eventually takes it. -/
namespace Warpdrive.RingFifo

/-! ## 1. The abstract contract -/

namespace Fifo

/-- Items are numbered `0, 1, 2, …` in production order. `produced` items have been
published; the producer may be writing item `produced` (`writing`) and the consumer reading
item `consumed` (`reading`). -/
structure State where
  produced : Nat := 0
  consumed : Nat := 0
  writing : Bool := false
  reading : Bool := false
  deriving DecidableEq, Repr

/-- A bounded FIFO of capacity `d`: the producer starts item `produced` only while fewer than
`d` items are unconsumed; the consumer starts item `consumed` only once it is published. -/
inductive Step (d : Nat) : State → State → Prop where
  | startWrite {s} : s.writing = false → s.produced < s.consumed + d →
      Step d s { s with writing := true }
  | publish {s} : s.writing = true →
      Step d s { s with writing := false, produced := s.produced + 1 }
  | startRead {s} : s.reading = false → s.consumed < s.produced →
      Step d s { s with reading := true }
  | finishRead {s} : s.reading = true →
      Step d s { s with reading := false, consumed := s.consumed + 1 }

end Fifo

/-! ## 2. The barrier assumption -/

/-- PTX documents `try_wait.parity` for two operands: the parity of the **current incomplete**
phase (returns false) and of the **immediately preceding** phase (returns true). After
`completed` phase completions the current phase is `completed`; a preceding phase exists only
when `completed > 0`. On a fresh barrier, operand 1 names neither. -/
def Documented (completed operand : Nat) : Prop := 0 < completed ∨ operand = 0

/-- The waiter's intended phase `target` is the current incomplete phase or the immediately
preceding one. `Documented` constrains only the parity bit; a waiter whose target fell further
behind would pass on a later phase of the same parity (PTX requires tracking phases across
the barrier's lifetime, §9.7.15.16.19). -/
def InWindow (completed target : Nat) : Prop := target = completed ∨ target + 1 = completed

/-- A wait on a barrier with `completed` completions, using parity `operand`, correctly
asks for phase `target`: the operand is documented, the target is in the window, and the
operand is the target's parity. -/
def Targets (completed operand target : Nat) : Prop :=
  Documented completed operand ∧ InWindow completed target ∧ operand = target % 2

/-- A barrier semantics: whether `try_wait.parity` with `operand` passes after `completed`
completions. Only the documented cases are constrained; anything else is unknown. -/
structure Barrier where
  passes : Nat → Nat → Prop
  documented : ∀ completed operand, operand < 2 → Documented completed operand →
    (passes completed operand ↔ completed % 2 ≠ operand)

/-- The convention CUTLASS and the default lowering rely on: on a fresh barrier, a wait on
parity 1 passes. PTX does not document it (`Bootstrap.md`). -/
def FreshPasses (B : Barrier) : Prop := B.passes 0 1

/-! ## 3. Warpdrive's ring -/

/-- `PipelineState.advance()`: next index, and the phase bit flips when the index wraps. -/
def advance (d index phase : Nat) : Nat × Nat :=
  if index + 1 = d then (0, 1 - phase) else (index + 1, phase)

/-- `wait="suspend"`/`"spin"` (standard) wait on EMPTY from the first acquire, relying on
`FreshPasses`. `wait="reuse"` skips the EMPTY wait until the producer has wrapped once
(`ProducerEnd._wrapped` in `channels.py`). -/
inductive Lowering where
  | standard
  | reuse
  deriving DecidableEq, Repr

structure State where
  -- Code state: cursors (`PipelineState`), the reuse flag and the barriers' completed phases.
  pIndex : Nat := 0
  pPhase : Nat := 1
  cIndex : Nat := 0
  cPhase : Nat := 0
  wrapped : Bool := false
  holdP : Bool := false
  holdC : Bool := false
  full : Nat → Nat := fun _ => 0
  empty : Nat → Nat := fun _ => 0
  -- Ghost state: laps, item counts, which item each stage last received, items read.
  pLap : Nat := 0
  cLap : Nat := 0
  produced : Nat := 0
  consumed : Nat := 0
  slot : Nat → Option Nat := fun _ => none
  reads : List (Option Nat) := []

def bump (f : Nat → Nat) (i : Nat) : Nat → Nat := fun j => if j = i then f j + 1 else f j

/-- Whether the producer's acquire issues its EMPTY wait. -/
def waitsOnEmpty : Lowering → State → Bool
  | .standard, _ => true
  | .reuse, s => s.wrapped

/-- One step of the code. Each wait passes exactly when the barrier semantics says so. -/
inductive Step (d : Nat) (B : Barrier) (low : Lowering) : State → State → Prop where
  | acquire {s} : s.holdP = false →
      (waitsOnEmpty low s = true → B.passes (s.empty s.pIndex) s.pPhase) →
      Step d B low s { s with holdP := true, wrapped := s.wrapped || decide (s.pIndex + 1 = d) }
  | commit {s} : s.holdP = true →
      Step d B low s { s with
        holdP := false
        full := bump s.full s.pIndex
        slot := fun j => if j = s.pIndex then some s.produced else s.slot j
        pIndex := (advance d s.pIndex s.pPhase).1
        pPhase := (advance d s.pIndex s.pPhase).2
        pLap := if s.pIndex + 1 = d then s.pLap + 1 else s.pLap
        produced := s.produced + 1 }
  | wait {s} : s.holdC = false → B.passes (s.full s.cIndex) s.cPhase →
      Step d B low s { s with holdC := true, reads := s.reads ++ [s.slot s.cIndex] }
  | release {s} : s.holdC = true →
      Step d B low s { s with
        holdC := false
        empty := bump s.empty s.cIndex
        cIndex := (advance d s.cIndex s.cPhase).1
        cPhase := (advance d s.cIndex s.cPhase).2
        cLap := if s.cIndex + 1 = d then s.cLap + 1 else s.cLap
        consumed := s.consumed + 1 }

inductive Reachable (d : Nat) (B : Barrier) (low : Lowering) : State → Prop where
  | init : Reachable d B low {}
  | step {s t} : Reachable d B low s → Step d B low s t → Reachable d B low t

/-- What the ring exposes to the contract. -/
def abstract (s : State) : Fifo.State := ⟨s.produced, s.consumed, s.holdP, s.holdC⟩

/-- The barrier assumptions a lowering needs: the documented cases, plus the fresh-barrier
convention for the standard lowering. -/
def Assumes (B : Barrier) : Lowering → Prop
  | .standard => FreshPasses B
  | .reuse => True

/-! ## The contract (proved in `RingFifo/Proof.lean`)

For every depth `d ≥ 1`, lowering `low` and barrier `B` satisfying `Assumes B low`, and every
reachable state `s`:

* **Refinement.** Every ring step is a `Fifo.Step` of the abstraction, and every `Fifo.Step`
  enabled at the abstraction is taken by some ring step: the code neither proceeds early nor
  blocks when the contract allows progress.
* **Delivery.** `s.reads = [some 0, some 1, …]`: the consumer receives every item in order,
  exactly once, from the stage the producer wrote it to.
* **Exclusion.** The producer and the consumer never hold the same stage.
* **Documented waits.** Every wait the code issues targets a phase in the window (`InWindow`)
  and uses a `Documented` operand. Under `standard`, the first lap's EMPTY waits are the
  exception: fresh barriers, relying on `FreshPasses`. -/

def Delivered (s : State) : Prop :=
  s.reads = (List.range (s.consumed + if s.holdC then 1 else 0)).map some

def Exclusive (s : State) : Prop := s.holdP = true → s.holdC = true → s.pIndex ≠ s.cIndex

/-- Every wait the code would issue next from `s` uses a documented operand for a target
phase in the window. The consumer's `cLap`-th use of its stage waits for FULL phase `cLap`;
the producer's `pLap`-th use waits for EMPTY phase `pLap - 1`, the previous lap's release. -/
def WaitsDocumented (low : Lowering) (s : State) : Prop :=
  (s.holdP = false → waitsOnEmpty low s = true → 0 < s.pLap ∧
    Targets (s.empty s.pIndex) s.pPhase (s.pLap - 1)) ∧
  (s.holdC = false → Targets (s.full s.cIndex) s.cPhase s.cLap)

/-- The contract for one depth, barrier semantics and lowering, every clause over every
reachable state. -/
structure Contract (d : Nat) (B : Barrier) (low : Lowering) : Prop where
  refines : ∀ s t, Reachable d B low s → Step d B low s t → Fifo.Step d (abstract s) (abstract t)
  complete : ∀ s a, Reachable d B low s → Fifo.Step d (abstract s) a →
    ∃ t, Step d B low s t ∧ abstract t = a
  delivered : ∀ s, Reachable d B low s → Delivered s
  exclusive : ∀ s, Reachable d B low s → Exclusive s
  bounded : ∀ s, Reachable d B low s → s.consumed ≤ s.produced ∧ s.produced ≤ s.consumed + d
  fullWaits : ∀ s, Reachable d B low s → s.holdC = false →
    Targets (s.full s.cIndex) s.cPhase s.cLap
  emptyWaits : ∀ s, Reachable d B low s → s.holdP = false → waitsOnEmpty low s = true →
    (0 < s.pLap ∧ Targets (s.empty s.pIndex) s.pPhase (s.pLap - 1)) ∨
    (low = .standard ∧ s.pLap = 0 ∧ s.empty s.pIndex = 0 ∧ s.pPhase = 1)

/-- **The ring contract**: it holds for every depth, every barrier semantics that agrees with
PTX on the documented cases, and both lowerings, given each lowering's assumptions. -/
def RingContract : Prop :=
  ∀ d B low, 0 < d → Assumes B low → Contract d B low

end Warpdrive.RingFifo
