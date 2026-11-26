import Warpdrive.TmaPhase

/-! The engine can select *any* issued transaction. It has no generation
checks or FIFO rule; callbacks consume a token exactly once. The ring/window
proof, not engine scheduling, establishes order on the same physical slot. -/
namespace Warpdrive.Transactions
open TmaPhase (Event slot phase visits)

structure Engine where
  pending : Nat → Bool := fun _ => false
  finishing : Nat → Bool := fun _ => false

def initial : Engine := {}

def ready (q : Engine) : Event → Prop
  | .write n => q.pending n | .complete n => q.finishing n | _ => True

def applyEvent (q : Engine) : Event → Engine
  | .issue n _ => {q with pending := fun k => k == n || q.pending k}
  | .write n => ⟨fun k => k != n && q.pending k, fun k => k == n || q.finishing k⟩
  | .complete n => {q with finishing := fun k => k != n && q.finishing k}
  | _ => q

structure Agrees (q : Engine) (s : TmaPhase.State) : Prop where
  pending : ∀ n, q.pending n ↔ n < s.issued ∧ s.written (slot n) ≤ phase n
  finishing : ∀ n, q.finishing n ↔ s.completed (slot n) ≤ phase n ∧ phase n < s.written (slot n)

theorem initial_agrees : Agrees initial TmaPhase.initial := by
  constructor <;> intro n <;> simp [initial, TmaPhase.initial]

private theorem passed {n k : Nat} : n < k ↔ phase n < visits (slot n) k := by
  simp [phase, visits, slot]; omega

private theorem window {s n} (reach : TmaPhase.Reach s) :
    visits (slot n) s.issued ≤ s.completed (slot n) + 1 := by
  have w := reach.window (slot n)
  have := w.issuedProducer; have := w.producerReleased; have := w.releasedPublished
  have := w.publishedCompleted; omega

theorem enabledWrite {q s n} (reach : TmaPhase.Reach s) (rep : Agrees q s) (ok : q.pending n) :
    TmaPhase.enabled s (.write n) := by
  obtain ⟨issue, lower⟩ := (rep.pending n).mp ok
  have := passed.mp issue; have := window (n := n) reach
  have := (reach.window (slot n)).completedWritten
  exact ⟨by omega, by omega⟩

theorem enabledComplete {q s n} (reach : TmaPhase.Reach s) (rep : Agrees q s) (ok : q.finishing n) :
    TmaPhase.enabled s (.complete n) := by
  obtain ⟨lower, upper⟩ := (rep.finishing n).mp ok
  have := window (n := n) reach; have := (reach.window (slot n)).writtenIssued
  exact ⟨by omega, by omega⟩

theorem preserves {s q e} (reach : TmaPhase.Reach s) (rep : Agrees q s) (ok : TmaPhase.enabled s e) :
    Agrees (applyEvent q e) (TmaPhase.advance s e) := by
  cases e with
  | issue n l =>
    have eq := ok.1
    have lower := (reach.window (slot n)).writtenIssued
    rw [← eq, TmaPhase.visits_slot] at lower
    constructor
    · intro k
      simp only [applyEvent, TmaPhase.advance, Bool.or_eq_true, beq_iff_eq, rep.pending]
      by_cases same : k = n
      · subst k; omega
      · omega
    · exact rep.finishing
  | write n =>
    have eq := ok.1; have before := ok.2
    rw [← eq, ← passed] at before
    have completed := (reach.window (slot n)).completedWritten
    constructor <;> intro k
    all_goals
      simp only [applyEvent, TmaPhase.advance, TmaPhase.update, Bool.or_eq_true, Bool.and_eq_true,
        bne_iff_ne, beq_iff_eq, rep.pending, rep.finishing]
      by_cases same : slot k = slot n
      · simp only [same, if_true]
        have idK := TmaPhase.tileIdentity k; rw [same] at idK
        have idN := TmaPhase.tileIdentity n
        by_cases kn : k = n
        · subst k; omega
        · omega
      · have kn : k ≠ n := fun eq => same (eq ▸ rfl)
        simp [same, kn]
  | complete n =>
    have eq := ok.1; have before := ok.2
    constructor
    · exact rep.pending
    · intro k
      simp only [applyEvent, TmaPhase.advance, TmaPhase.update, Bool.and_eq_true, bne_iff_ne, rep.finishing]
      by_cases same : slot k = slot n
      · simp only [same, if_true]
        have idK := TmaPhase.tileIdentity k; rw [same] at idK
        have idN := TmaPhase.tileIdentity n
        by_cases kn : k = n
        · subst k; omega
        · omega
      · have kn : k ≠ n := fun eq => same (eq ▸ rfl)
        simp [same, kn]
  | _ => exact ⟨rep.pending,rep.finishing⟩

end Warpdrive.Transactions
