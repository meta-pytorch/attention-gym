import Warpdrive.Refinement

/-! What "formally verified" means for a Warpdrive kernel. The prose definition, the trusted
base and the status are in `Verified.md`; this module is the normative form.

A claim is about the **compiled artifact** (the bytes ptxas receives) under a named execution
semantics, for **every** launch the kernel accepts. Safety clauses quantify over every
reachable finite trace, including transitions into undefined states; progress quantifies
over maximal behaviors, so a finite deadlock or an infinite fair run is a failure. See
`Warpdrive.GradeF.verified` for one captured PTX module under a restricted semantics. -/
namespace Warpdrive.Verified

/-- An execution semantics for compiled kernels, as a labeled transition system. Every field
is trusted: a claim is only as strong as the instance it names (for PTX: ISA 9.5, the order
rules X1a–X6 of `OrderAudit.md` and the premises listed in `Verified.md`). -/
structure Semantics where
  /-- Artifact bytes, e.g. a PTX module as handed to ptxas. -/
  Bytes : Type
  /-- The decoded program, with the selected entry, ABI and target. -/
  Program : Type
  /-- Grid, cluster and block shape, kernel arguments, and the initial memory they denote. -/
  Launch : Type
  State : Type
  /-- One transition: an instruction executed by one thread, or one action of an
  asynchronous engine (a TMA beat, an MMA operand read, a barrier completion). -/
  Event : Type
  /-- Physical storage units: bytes of global/shared memory, TMEM lanes × columns,
  mbarrier words. Never buffer names or logical indices. -/
  Cell : Type
  Observation : Type
  decode : Bytes → Option Program
  init : Program → Launch → State → Prop
  step : State → Event → State → Prop
  reads : Event → Cell → Prop
  writes : Event → Cell → Prop
  /-- The memory model's order between two positions of a finite trace (PTX causality
  order). It need not be transitive. -/
  orders : List Event → Nat → Nat → Prop
  /-- Conflicting pairs the memory model does not count as races (PTX: morally strong pairs,
  such as scope-compatible strong atomics on the same location). -/
  exempt : List Event → Nat → Nat → Prop
  /-- Behavior the semantics leaves undefined: out-of-bounds or misaligned access, a wait
  outside its documented phase window, a mixed-size race, an invalid descriptor, a trap. -/
  undefined : State → Prop
  /-- Successful completion: every thread exited, no asynchronous operation outstanding. -/
  final : State → Prop
  /-- Scheduling premise on an infinite run: weak fairness among threads and engines, given
  co-residency of every CTA that waits on another. -/
  fair : (Nat → State) → (Nat → Event) → Prop
  observe : State → Observation

variable {S : Semantics}

/-- States reachable from an initial state of `k` on `l`, with the trace of events taken. -/
inductive Reach (S : Semantics) (k : S.Program) (l : S.Launch) : S.State → List S.Event → Prop
  | init {s} : S.init k l s → Reach S k l s []
  | step {s tr e s'} : Reach S k l s tr → S.step s e s' → Reach S k l s' (tr ++ [e])

/-- An infinite execution of `k` on `l`. -/
def InfiniteRun (k : S.Program) (l : S.Launch) (state : Nat → S.State) (event : Nat → S.Event) :
    Prop :=
  S.init k l (state 0) ∧ ∀ n, S.step (state n) (event n) (state (n + 1))

def Accesses (S : Semantics) (e : S.Event) (c : S.Cell) : Prop := S.reads e c ∨ S.writes e c

/-- Two distinct positions of a trace access a common cell, at least one writing it. -/
def Conflict (tr : List S.Event) (i j : Nat) : Prop :=
  ∃ (hi : i < tr.length) (hj : j < tr.length), i ≠ j ∧ ∃ c,
    Accesses S tr[i] c ∧ Accesses S tr[j] c ∧ (S.writes tr[i] c ∨ S.writes tr[j] c)

/-- What the kernel promises: which launches it accepts (shapes, alignment, non-aliasing,
host-side descriptor facts), which cells it may write (outputs and owned workspace), and what
a completed execution must expose. -/
structure Contract (S : Semantics) where
  domain : S.Launch → Prop
  mayWrite : S.Launch → S.Cell → Prop
  spec : S.Launch → S.Observation → Prop

/-- (V0) The claim is not vacuous: some launch is accepted, and every accepted launch can
complete. -/
def Inhabited (k : S.Program) (c : Contract S) : Prop :=
  (∃ l, c.domain l) ∧ ∀ l, c.domain l → ∃ s tr, Reach S k l s tr ∧ S.final s

/-- (V1) No reachable state is undefined. -/
def Defined (k : S.Program) (c : Contract S) : Prop :=
  ∀ l s tr, c.domain l → Reach S k l s tr → ¬ S.undefined s

/-- (V2) Every conflicting pair of a reachable trace is exempt or ordered by the memory
model, asynchronous engine actions included. -/
def RaceFree (k : S.Program) (c : Contract S) : Prop :=
  ∀ l s tr, c.domain l → Reach S k l s tr → ∀ i j, Conflict tr i j →
    S.exempt tr i j ∨ S.orders tr i j ∨ S.orders tr j i

/-- (V3) No reachable transition writes a cell outside the contract, even temporarily. -/
def Confined (k : S.Program) (c : Contract S) : Prop :=
  ∀ l s tr, c.domain l → Reach S k l s tr → ∀ i (hi : i < tr.length) cell,
    S.writes tr[i] cell → c.mayWrite l cell

/-- (V4) Every maximal behavior completes: no reachable non-final state is stuck, and no
infinite run is fair (no deadlock, livelock or lost wakeup). -/
def Terminates (k : S.Program) (c : Contract S) : Prop :=
  (∀ l s tr, c.domain l → Reach S k l s tr → ¬ S.final s → ∃ e s', S.step s e s') ∧
  (∀ l state event, c.domain l → InfiniteRun k l state event → ¬ S.fair state event)

/-- (V5) Every reachable final state meets the specification. -/
def Correct (k : S.Program) (c : Contract S) : Prop :=
  ∀ l s tr, c.domain l → Reach S k l s tr → S.final s → c.spec l (S.observe s)

/-- **Safe**: V0–V3, the tier Warpdrive's primitives are meant to supply by construction. -/
structure Safe (k : S.Program) (c : Contract S) : Prop where
  inhabited : Inhabited k c
  defined : Defined k c
  raceFree : RaceFree k c
  confined : Confined k c

/-- **Formally verified**: V0–V5. -/
structure Verified (k : S.Program) (c : Contract S) : Prop extends Safe k c where
  terminates : Terminates k c
  correct : Correct k c

/-- The statement a certificate must prove: about bytes, never about a hand-written model. -/
def VerifiedArtifact (bytes : S.Bytes) (c : Contract S) : Prop :=
  ∃ k, S.decode bytes = some k ∧ Verified k c

/-! ### Controls: the clauses that make vacuous certificates fail -/

theorem not_verified_of_empty_domain {k : S.Program} {c : Contract S}
    (empty : ∀ l, ¬ c.domain l) : ¬ Verified k c := fun v =>
  let ⟨l, accepted⟩ := v.inhabited.1
  empty l accepted

theorem not_verified_of_unfinishable {k : S.Program} {c : Contract S} {l : S.Launch}
    (accepted : c.domain l) (never : ∀ s tr, Reach S k l s tr → ¬ S.final s) :
    ¬ Verified k c := fun v =>
  let ⟨s, tr, reach, fin⟩ := v.inhabited.2 l accepted
  never s tr reach fin

/-! ### How Warpdrive discharges V2 -/

/-- One trace as a `Memory` over its positions: the coarse view the protocol theorems use
(an event writes if it writes any cell). -/
def traceMemory (tr : List S.Event) : Memory Nat S.Cell Nat where
  point i := i
  touches i c := ∃ hi : i < tr.length, Accesses S tr[i] c
  writes i := ∃ hi : i < tr.length, ∃ c, S.writes tr[i] c

/-- Ordering every coarse conflict of a trace is enough for V2 on that trace. -/
theorem ordered_of_orderedConflicts {tr : List S.Event}
    (h : OrderedConflicts (traceMemory tr) (S.orders tr) (· < tr.length)) (i j : Nat)
    (conflict : Conflict tr i j) : S.exempt tr i j ∨ S.orders tr i j ∨ S.orders tr j i := by
  obtain ⟨hi, hj, ne, c, ai, aj, w⟩ := conflict
  refine Or.inr (h i j hi hj ne ⟨c, ⟨hi, ai⟩, ⟨hj, aj⟩⟩ ?_)
  exact w.imp (fun wi => ⟨hi, c, wi⟩) (fun wj => ⟨hj, c, wj⟩)

/-- Warpdrive's route to V2 without a per-kernel proof. For each reachable trace, a plan whose
race freedom comes from the primitive theorems (`Slot.raceFree`, `compose`, …, proved once),
and a realization of the trace by that plan (`Realizes`): the lowering and conformance
obligation. `Realizes.sound` asks only that conflicting concrete endpoints ordered by the plan
be ordered by the memory model, not that every plan ordering hold. -/
theorem raceFree_of_realizes {k : S.Program} {c : Contract S} {A B Q : Type}
    (plan : S.Launch → List S.Event → Memory A B Q) (po : S.Launch → List S.Event → Order Q)
    (covers : S.Launch → List S.Event → A → Prop)
    (realize : ∀ l s tr, c.domain l → Reach S k l s tr →
      Realizes (traceMemory tr) (S.orders tr) (plan l tr) (po l tr) (· < tr.length) (covers l tr))
    (primitive : ∀ l s tr, c.domain l → Reach S k l s tr →
      Warpdrive.RaceFree (plan l tr) (po l tr) (covers l tr)) :
    RaceFree k c := fun l s tr dom reach =>
  ordered_of_orderedConflicts ((realize l s tr dom reach).inheritSafety (primitive l s tr dom reach))

/-! ### Satisfiability: a one-step kernel is Verified -/

namespace OneStore

/-- One thread performs one store to one cell, then exits. -/
def semantics : Semantics where
  Bytes := Unit
  Program := Unit
  Launch := Unit
  State := Bool
  Event := Unit
  Cell := Unit
  Observation := Bool
  decode _ := some ()
  init _ _ s := s = false
  step s _ s' := s = false ∧ s' = true
  reads _ _ := False
  writes _ _ := True
  orders _ _ _ := False
  exempt _ _ _ := False
  undefined _ := False
  final s := s = true
  fair _ _ := True
  observe s := s

def contract : Contract semantics := ⟨fun _ => True, fun _ _ => True, fun _ o => o = true⟩

theorem reach_shape {s : Bool} {tr : List Unit} (r : Reach semantics () () s tr) :
    (s = false ∧ tr = []) ∨ (s = true ∧ tr = [()]) := by
  induction r with
  | init h => exact Or.inl ⟨h, rfl⟩
  | step _ st ih =>
    obtain ⟨was, now⟩ := st
    rcases ih with ⟨_, rfl⟩ | ⟨hs, _⟩
    · exact Or.inr ⟨now, rfl⟩
    · simp_all

theorem verified : VerifiedArtifact (S := semantics) () contract := by
  refine ⟨(), rfl, ⟨⟨⟨⟨(), trivial⟩, ?_⟩, ?_, ?_, ?_⟩, ?_, ?_⟩⟩
  · intro _ _
    exact ⟨true, [()], Reach.step (Reach.init rfl) ⟨rfl, rfl⟩, rfl⟩
  · intro _ _ _ _ _ h
    exact h
  · intro _ s tr _ r i j conflict
    obtain ⟨hi, hj, ne, _⟩ := conflict
    rcases reach_shape r with ⟨_, rfl⟩ | ⟨_, rfl⟩
    · simp at hi
    · simp at hi hj; omega
  · intro _ _ _ _ _ _ _ _ _
    trivial
  · refine ⟨?_, ?_⟩
    · intro _ s tr _ r notFinal
      rcases reach_shape r with ⟨rfl, _⟩ | ⟨rfl, _⟩
      · exact ⟨(), true, rfl, rfl⟩
      · exact False.elim (notFinal rfl)
    · intro _ state event _ run _
      have one : state 1 = true := (run.2 0).2
      exact absurd (run.2 1).1 (by simp [one])
  · intro _ s tr _ r fin
    exact fin

end OneStore

end Warpdrive.Verified
