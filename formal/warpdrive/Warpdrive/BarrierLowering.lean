import Warpdrive.TmaPhase

/-! Physical v0 mbarrier accounting for the CTA-local witness. Each object stores only
its current phase bit, pending arrivals and signed transaction bytes. Phase transitions
are explicit events, as in `TmaPhase`; readiness enables a transition but is not a wait.
The refinement below uses lane identities and absolute generations only on the proof side. -/
namespace Warpdrive.BarrierLowering

open TmaPhase (Stage Lane Event slot visits)

structure Register where
  phase : Fin 2
  pending : Nat
  tx : Int
  deriving DecidableEq, Repr

def Register.ready (r : Register) : Prop := r.pending = 0 ∧ r.tx = 0

def Register.wait (r : Register) (operand : Nat) : Prop := r.phase.val ≠ operand

instance (r : Register) : Decidable r.ready := inferInstanceAs (Decidable (_ ∧ _))
instance (r : Register) (operand : Nat) : Decidable (r.wait operand) :=
  inferInstanceAs (Decidable (_ ≠ _))

structure State where
  full : Stage → Register
  empty : Stage → Register

def initial : State := ⟨fun _ => ⟨0, 1, 0⟩, fun _ => ⟨0, 32, 0⟩⟩

private def modify (regs : Stage → Register) (atStage : Stage) (f : Register → Register) :
    Stage → Register := fun stage => if stage = atStage then f (regs stage) else regs stage

private def Register.reset (r : Register) (expected : Nat) : Register :=
  ⟨r.phase + 1, expected, 0⟩

/-- Apply only the addressed register effect; election and arrival lane IDs are erased. -/
def applyEvent (p : State) : Event → State
  | .arm n _ => {p with full := modify p.full (slot n) fun r =>
      {r with pending := r.pending - 1, tx := r.tx + 8192}}
  | .complete n => {p with full := modify p.full (slot n) fun r => {r with tx := r.tx - 8192}}
  | .publish n => {p with full := modify p.full (slot n) (·.reset 1)}
  | .arrive n _ => {p with empty := modify p.empty (slot n) fun r => {r with pending := r.pending - 1}}
  | .release n => {p with empty := modify p.empty (slot n) (·.reset 32)}
  | _ => p

private def bit (n : Nat) : Fin 2 := ⟨n % 2, Nat.mod_lt _ (by decide)⟩

private theorem bit_succ (n : Nat) : bit n + 1 = bit (n + 1) := by
  apply Fin.ext; change (n % 2 + 1) % 2 = (n + 1) % 2; omega

private def fullView (s : TmaPhase.State) (j : Stage) : Register :=
  ⟨bit (s.published j), TmaPhase.fullPending s j, TmaPhase.fullTx s j⟩

private def emptyView (s : TmaPhase.State) (j : Stage) : Register :=
  ⟨bit (s.released j), TmaPhase.emptyPending s j, 0⟩

structure Relation (p : State) (s : TmaPhase.State) : Prop where
  full : ∀ j, p.full j = fullView s j
  empty : ∀ j, p.empty j = emptyView s j

namespace Relation
variable {p : State} {s : TmaPhase.State} (h : Relation p s) (j : Stage)
include h

theorem fullPhase : (p.full j).phase.val = s.published j % 2 := by rw [h.full]; rfl
theorem fullPending : (p.full j).pending = TmaPhase.fullPending s j := by rw [h.full]; rfl
theorem fullTx : (p.full j).tx = TmaPhase.fullTx s j := by rw [h.full]; rfl
theorem emptyPhase : (p.empty j).phase.val = s.released j % 2 := by rw [h.empty]; rfl
theorem emptyPending : (p.empty j).pending = TmaPhase.emptyPending s j := by rw [h.empty]; rfl
theorem emptyTx : (p.empty j).tx = 0 := by rw [h.empty]; rfl

theorem fullReady : (p.full j).ready ↔
    TmaPhase.fullPending s j = 0 ∧ TmaPhase.fullTx s j = 0 := by
  rw [Register.ready, h.fullPending, h.fullTx]

theorem emptyReady : (p.empty j).ready ↔ TmaPhase.emptyPending s j = 0 := by
  simp [Register.ready, h.emptyPending, h.emptyTx]

theorem fullWait (operand : Nat) : (p.full j).wait operand ↔ s.published j % 2 ≠ operand := by
  rw [Register.wait, h.fullPhase]

theorem emptyWait (operand : Nat) : (p.empty j).wait operand ↔ s.released j % 2 ≠ operand := by
  rw [Register.wait, h.emptyPhase]
end Relation

theorem relation_initial : Relation initial TmaPhase.initial := by
  constructor <;> intro j
  · simp [initial, fullView, TmaPhase.fullPending, TmaPhase.fullTx, TmaPhase.fullArmed,
      TmaPhase.fullDone, TmaPhase.initial, bit]
  · rw [emptyView, TmaPhase.emptyPending_initial]
    rfl

/-! The update equations expose just the changed counter, without depending on the
implementation of `TmaPhase`'s function update. -/
private theorem completed_complete (s : TmaPhase.State) (n : Nat) (j : Stage) :
    (TmaPhase.advance s (.complete n)).completed j =
      if j = slot n then s.completed (slot n) + 1 else s.completed j := rfl

private theorem published_publish (s : TmaPhase.State) (n : Nat) (j : Stage) :
    (TmaPhase.advance s (.publish n)).published j =
      if j = slot n then s.published (slot n) + 1 else s.published j := rfl

private theorem released_release (s : TmaPhase.State) (n : Nat) (j : Stage) :
    (TmaPhase.advance s (.release n)).released j =
      if j = slot n then s.released (slot n) + 1 else s.released j := rfl

private theorem arrived_arrive (s : TmaPhase.State) (n : Nat) (lane other : Lane) :
    (TmaPhase.advance s (.arrive n lane)).arrived other =
      if other = lane then s.arrived lane + 1 else s.arrived other := rfl

private theorem full_bounds {s : TmaPhase.State} {j : Stage} (w : TmaPhase.Window s j) :
    visits j s.producer ≤ s.published j + 1 ∧ s.written j ≤ s.published j + 1 := by
  have := w.producerReleased; have := w.releasedPublished
  have := w.writtenIssued; have := w.issuedProducer
  omega

attribute [local simp] applyEvent modify fullView emptyView TmaPhase.fullPending TmaPhase.fullTx
  TmaPhase.fullArmed TmaPhase.fullDone

private theorem full_step {p s e t} (reach : TmaPhase.Reach s) (rel : Relation p s)
    (step : TmaPhase.Step s e t) (j : Stage) : (applyEvent p e).full j = fullView t j := by
  obtain ⟨ok, rfl⟩ := step
  cases e with
  | arm n lane =>
    obtain ⟨ha, credit⟩ := ok
    by_cases hit : j = slot n
    · subst j
      have w := reach.window (slot n)
      have cap := (full_bounds w).1
      have lower := w.publishedArmed
      have next := TmaPhase.visits_mono (slot n) (show n + 1 ≤ s.producer by omega)
      simp only [TmaPhase.visits_succ, if_pos rfl, if_true, ← ha] at next lower
      have eq : s.published (slot n) = visits (slot n) n := by omega
      simp [rel.full, TmaPhase.advance, ← ha, eq, TmaPhase.visits_succ]
      split <;> decide
    · simp [hit, rel.full, TmaPhase.advance, ← ha, TmaPhase.visits_succ]
  | complete n =>
    by_cases hit : j = slot n
    · subst j
      have w := reach.window (slot n)
      have cap := (full_bounds w).2
      have lower := w.publishedCompleted
      have credit := ok.2
      have eq : s.completed (slot n) = s.published (slot n) := by omega
      simp [rel.full, completed_complete]
      simp [TmaPhase.advance, eq]
    · simp [hit, rel.full, completed_complete]
      simp [TmaPhase.advance]
  | publish n =>
    by_cases hit : j = slot n
    · subst j
      have w := reach.window (slot n)
      obtain ⟨pc, wc⟩ := full_bounds w
      have := w.armedProducer; have := w.completedWritten
      have a : visits (slot n) s.armed ≤ s.published (slot n) + 1 := by omega
      have d : s.completed (slot n) ≤ s.published (slot n) + 1 := by omega
      simp [rel.full, Register.reset, published_publish, bit_succ]
      simp [TmaPhase.advance, Nat.not_lt.mpr a, Nat.not_lt.mpr d]
    · simp [hit, rel.full, published_publish]
      simp [TmaPhase.advance]
  | _ => exact rel.full j

private theorem empty_step {p s e t} (reach : TmaPhase.Reach s) (rel : Relation p s)
    (step : TmaPhase.Step s e t) (j : Stage) : (applyEvent p e).empty j = emptyView t j := by
  obtain ⟨ok, rfl⟩ := step
  cases e with
  | arrive n lane =>
    have ha := ok.1
    by_cases hit : j = slot n
    · subst j
      have delta := TmaPhase.arrivalDecrementsPending reach (n := n) (lane := lane) ⟨ok, rfl⟩
      simp [rel.empty, ← delta]; rfl
    · have preserved : TmaPhase.emptyPending (TmaPhase.advance s (.arrive n lane)) j =
          TmaPhase.emptyPending s j := by
        unfold TmaPhase.emptyPending TmaPhase.emptyMissing
        congr 1
        apply List.filter_congr
        intro other _
        rw [arrived_arrive]
        by_cases same : other = lane
        · subst other; simp [TmaPhase.advance, ← ha, TmaPhase.visits_succ, hit]
        · simp [same, TmaPhase.advance]
      simp [hit, rel.empty, preserved]; rfl
  | release n =>
    by_cases hit : j = slot n
    · subst j
      have w := reach.window (slot n)
      have := w.publishedCompleted; have := w.completedWritten; have := w.writtenIssued
      have := w.issuedProducer; have := w.producerReleased
      have cap : s.published (slot n) ≤ s.released (slot n) + 1 := by omega
      have reset : TmaPhase.emptyPending (TmaPhase.advance s (.release n)) (slot n) = 32 := by
        unfold TmaPhase.emptyPending TmaPhase.emptyMissing
        rw [List.filter_eq_self.mpr, List.length_finRange]
        intro lane _
        have := w.arrivedConsumer lane; have := w.consumerPublished lane
        rw [released_release]; simp [TmaPhase.advance]; omega
      simp [rel.empty, Register.reset, reset, released_release, bit_succ]
    · have preserved : TmaPhase.emptyPending (TmaPhase.advance s (.release n)) j =
          TmaPhase.emptyPending s j := by
        simp [TmaPhase.emptyPending, TmaPhase.emptyMissing, released_release, hit]; rfl
      simp [hit, rel.empty, preserved, released_release]
  | _ => exact rel.empty j

theorem step_preserves {p s e t} (reach : TmaPhase.Reach s) (rel : Relation p s)
    (step : TmaPhase.Step s e t) : Relation (applyEvent p e) t :=
  ⟨full_step reach rel step, empty_step reach rel step⟩

end Warpdrive.BarrierLowering
