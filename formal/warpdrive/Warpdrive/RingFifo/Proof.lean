import Warpdrive.RingFifo.Spec

/-! Proof of the ring contract stated in `RingFifo/Spec.lean`, for every depth `d ≥ 1`,
both first-use lowerings and every barrier semantics satisfying `Assumes`. -/
namespace Warpdrive.RingFifo

variable {d : Nat} {B : Barrier} {low : Lowering} {s t : State}

/-- The inductive invariant. Item `k` lives in stage `k % d` on lap `k / d`, so each end's
count is `lap * d + index`; the two ends are at most one lap apart. -/
structure Inv (d : Nat) (s : State) : Prop where
  pBound : s.pIndex < d
  cBound : s.cIndex < d
  pPhase : s.pPhase = (1 + s.pLap) % 2
  cPhase : s.cPhase = s.cLap % 2
  produced : s.produced = s.pLap * d + s.pIndex
  consumed : s.consumed = s.cLap * d + s.cIndex
  window : (s.pLap = s.cLap ∧ s.cIndex ≤ s.pIndex) ∨ (s.pLap = s.cLap + 1 ∧ s.pIndex ≤ s.cIndex)
  holdP : s.holdP = true → s.pLap = s.cLap ∨ s.pIndex < s.cIndex
  holdC : s.holdC = true → s.pLap = s.cLap + 1 ∨ s.cIndex < s.pIndex
  full : ∀ i, i < d → (i < s.pIndex → s.full i = s.pLap + 1) ∧ (s.pIndex ≤ i → s.full i = s.pLap)
  empty : ∀ i, i < d → (i < s.cIndex → s.empty i = s.cLap + 1) ∧ (s.cIndex ≤ i → s.empty i = s.cLap)
  slotNew : ∀ i, i < s.pIndex → s.slot i = some (s.pLap * d + i)
  slotOld : ∀ i l, s.pIndex ≤ i → i < d → s.pLap = l + 1 → s.slot i = some (l * d + i)
  wrapped : s.wrapped = true ↔ (1 ≤ s.pLap ∨ (s.holdP = true ∧ s.pIndex + 1 = d))
  delivered : Delivered s

namespace Inv

theorem avail (h : Inv d s) :
    s.consumed < s.produced ↔ (s.pLap = s.cLap ∧ s.cIndex < s.pIndex) ∨ s.pLap = s.cLap + 1 := by
  rw [h.produced, h.consumed]
  have := h.cBound
  rcases h.window with ⟨e, _⟩ | ⟨e, _⟩
  · rw [e]; omega
  · rw [e, Nat.succ_mul]; omega

theorem room (h : Inv d s) : s.produced < s.consumed + d ↔ s.pLap = s.cLap ∨ s.pIndex < s.cIndex := by
  rw [h.produced, h.consumed]
  have := h.pBound
  rcases h.window with ⟨e, _⟩ | ⟨e, _⟩
  · rw [e]; omega
  · rw [e, Nat.succ_mul]; omega

theorem fullAt (h : Inv d s) :
    s.full s.cIndex = s.pLap + if s.cIndex < s.pIndex then 1 else 0 := by
  have f := h.full s.cIndex h.cBound
  by_cases lt : s.cIndex < s.pIndex
  · simp [lt, f.1 lt]
  · simp [lt, f.2 (by omega)]

theorem emptyAt (h : Inv d s) :
    s.empty s.pIndex = s.cLap + if s.pIndex < s.cIndex then 1 else 0 := by
  have f := h.empty s.pIndex h.pBound
  by_cases lt : s.pIndex < s.cIndex
  · simp [lt, f.1 lt]
  · simp [lt, f.2 (by omega)]

/-- The consumer's FULL wait is always documented, and its parity test is exactly
"an item is published and unread". -/
theorem consumerWait (h : Inv d s) :
    Documented (s.full s.cIndex) s.cPhase ∧
      (s.full s.cIndex % 2 ≠ s.cPhase ↔ s.consumed < s.produced) := by
  rw [h.fullAt, h.cPhase, h.avail]
  unfold Documented
  rcases h.window with ⟨e, _⟩ | ⟨e, _⟩ <;> by_cases lt : s.cIndex < s.pIndex <;> simp [lt] <;> omega

/-- The producer's EMPTY wait is documented from the second lap on; on the first lap it is
exactly the fresh-barrier case. Its parity test is always "a stage is free". -/
theorem producerWait (h : Inv d s) :
    (1 ≤ s.pLap → Documented (s.empty s.pIndex) s.pPhase) ∧
      (s.pLap = 0 → s.empty s.pIndex = 0 ∧ s.pPhase = 1) ∧
      (s.empty s.pIndex % 2 ≠ s.pPhase ↔ s.produced < s.consumed + d) := by
  rw [h.emptyAt, h.pPhase, h.room]
  unfold Documented
  rcases h.window with ⟨e, _⟩ | ⟨e, _⟩ <;> by_cases lt : s.pIndex < s.cIndex <;> simp [lt] <;> omega

/-- Under `Assumes`, the acquire's wait condition holds exactly when a stage is free. -/
theorem acquireIff (hB : Assumes B low) (h : Inv d s) (free : s.holdP = false) :
    (waitsOnEmpty low s = true → B.passes (s.empty s.pIndex) s.pPhase) ↔
      s.produced < s.consumed + d := by
  obtain ⟨later, first, parity⟩ := h.producerWait
  have phaseBit : s.pPhase < 2 := by rw [h.pPhase]; omega
  have wrappedIff : s.wrapped = true ↔ 1 ≤ s.pLap := by simpa [free] using h.wrapped
  by_cases lap : 1 ≤ s.pLap
  · have passes := (B.documented _ _ phaseBit (later lap)).trans parity
    cases low with
    | standard => simpa [waitsOnEmpty] using passes
    | reuse => simpa [waitsOnEmpty, wrappedIff.mpr lap] using passes
  · obtain ⟨e0, p1⟩ := first (by omega)
    have roomy : s.produced < s.consumed + d := parity.mp (by omega)
    refine ⟨fun _ => roomy, fun _ waits => ?_⟩
    cases low with
    | standard => rw [e0, p1]; exact hB
    | reuse => exact absurd (wrappedIff.mp (by simpa [waitsOnEmpty] using waits)) lap

theorem consumerIff (h : Inv d s) :
    B.passes (s.full s.cIndex) s.cPhase ↔ s.consumed < s.produced := by
  have phaseBit : s.cPhase < 2 := by rw [h.cPhase]; omega
  obtain ⟨doc, parity⟩ := h.consumerWait
  exact (B.documented _ _ phaseBit doc).trans parity

theorem slotAt (h : Inv d s) (ready : s.consumed < s.produced) :
    s.slot s.cIndex = some s.consumed := by
  rw [h.consumed]
  rcases h.avail.mp ready with ⟨e, lt⟩ | e
  · rw [h.slotNew _ lt, e]
  · rcases h.window with ⟨e', _⟩ | ⟨_, le⟩
    · omega
    · exact h.slotOld _ _ le h.cBound e

theorem init (hd : 0 < d) : Inv d {} where
  pBound := hd
  cBound := hd
  pPhase := rfl
  cPhase := rfl
  produced := by simp
  consumed := by simp
  window := by simp
  holdP := by simp
  holdC := by simp
  full := by simp
  empty := by simp
  slotNew := by simp
  slotOld := by simp
  wrapped := by simp
  delivered := by simp [Delivered]

theorem step (hB : Assumes B low) (h : Inv d s) (st : Step d B low s t) : Inv d t := by
  have := h.pBound
  have := h.cBound
  have hw := h.window
  cases st with
  | acquire free waits =>
    have roomy := (h.acquireIff hB free).mp waits
    have rm := h.room.mp roomy
    exact { h with
      holdP := fun _ => rm
      wrapped := by
        have := h.wrapped
        simp only [free, Bool.false_eq_true, false_and, or_false] at this
        simp [Bool.or_eq_true, this]
      delivered := h.delivered }
  | commit held =>
    have rm := h.holdP held
    by_cases w : s.pIndex + 1 = d
    · refine
        { pBound := by simp [advance, w]; omega
          cBound := h.cBound
          pPhase := by simp [advance, w, h.pPhase]; omega
          cPhase := h.cPhase
          produced := by simp [advance, w, h.produced, Nat.succ_mul]; omega
          consumed := h.consumed
          window := by simp [advance, w]; omega
          holdP := by simp
          holdC := fun hc => by have := h.holdC hc; simp [advance, w]; omega
          full := fun i hi => by
            have f := h.full i hi
            simp only [advance, w, if_true, bump]
            refine ⟨fun lt => absurd lt (Nat.not_lt_zero _), fun _ => ?_⟩
            by_cases e : i = s.pIndex
            · simp [e]; have := f.2 (by omega); simp [e] at this; omega
            · simp [e]; exact f.1 (by omega)
          empty := h.empty
          slotNew := fun i lt => by simp [advance, w] at lt
          slotOld := fun i l _ hi e => by
            simp [advance, w] at e
            subst e
            by_cases ei : i = s.pIndex
            · simp [ei, h.produced]
            · simp [ei, h.slotNew i (by omega)]
          wrapped := by
            have := h.wrapped
            simp [held, w] at this
            simp [advance, w, this]
          delivered := h.delivered }
    · refine
        { pBound := by simp [advance, w]; omega
          cBound := h.cBound
          pPhase := by simp [advance, w, h.pPhase]
          cPhase := h.cPhase
          produced := by simp [advance, w, h.produced]; omega
          consumed := h.consumed
          window := by simp [advance, w]; omega
          holdP := by simp
          holdC := fun hc => by have := h.holdC hc; simp [advance, w]; omega
          full := fun i hi => by
            have f := h.full i hi
            simp only [advance, w, if_false, bump]
            by_cases e : i = s.pIndex
            · subst e; have := f.2 (Nat.le_refl _); rw [if_pos rfl]; constructor <;> intro <;> omega
            · simp [e]; exact ⟨fun lt => f.1 (by omega), fun le => f.2 (by omega)⟩
          empty := h.empty
          slotNew := fun i lt => by
            simp [advance, w] at lt
            by_cases ei : i = s.pIndex
            · simp [ei, h.produced, w]
            · simp [ei, h.slotNew i (by omega), w]
          slotOld := fun i l le hi e => by
            simp [advance, w] at le e
            have ei : i ≠ s.pIndex := by omega
            simp [ei, h.slotOld i l (by omega) hi e]
          wrapped := by
            have := h.wrapped
            simp [held, w] at this
            simp [advance, w, this]
          delivered := h.delivered }
  | wait free passes =>
    have ready := h.consumerIff.mp passes
    have av := h.avail.mp ready
    exact { h with
      holdC := fun _ => by dsimp only; omega
      delivered := by
        have d0 := h.delivered
        simp only [Delivered, free, Bool.false_eq_true, if_false, Nat.add_zero] at d0
        simp [Delivered, d0, h.slotAt ready, List.range_succ] }
  | release held =>
    have hc := h.holdC held
    by_cases w : s.cIndex + 1 = d
    · refine
        { h with
          cBound := by simp [advance, w]; omega
          cPhase := by simp [advance, w, h.cPhase]; omega
          consumed := by simp [advance, w, h.consumed, Nat.succ_mul]; omega
          window := by simp [advance, w]; omega
          holdP := fun hp => by have := h.holdP hp; simp [advance, w]; omega
          holdC := by simp
          empty := fun i hi => by
            have f := h.empty i hi
            simp only [advance, w, if_true, bump]
            refine ⟨fun lt => absurd lt (Nat.not_lt_zero _), fun _ => ?_⟩
            by_cases e : i = s.cIndex
            · simp [e]; have := f.2 (by omega); simp [e] at this; omega
            · simp [e]; exact f.1 (by omega)
          delivered := by
            have d0 := h.delivered
            simp only [Delivered, held, if_true] at d0
            simp [Delivered, d0] }
    · refine
        { h with
          cBound := by simp [advance, w]; omega
          cPhase := by simp [advance, w, h.cPhase]
          consumed := by simp [advance, w, h.consumed]; omega
          window := by simp [advance, w]; omega
          holdP := fun hp => by have := h.holdP hp; simp [advance, w]; omega
          holdC := by simp
          empty := fun i hi => by
            have f := h.empty i hi
            simp only [advance, w, if_false, bump]
            by_cases e : i = s.cIndex
            · subst e; have := f.2 (Nat.le_refl _); rw [if_pos rfl]; constructor <;> intro <;> omega
            · simp [e]; exact ⟨fun lt => f.1 (by omega), fun le => f.2 (by omega)⟩
          delivered := by
            have d0 := h.delivered
            simp only [Delivered, held, if_true] at d0
            simp [Delivered, d0] }

end Inv

theorem Reachable.inv (hd : 0 < d) (hB : Assumes B low) (r : Reachable d B low s) : Inv d s := by
  induction r with
  | init => exact Inv.init hd
  | step _ st ih => exact ih.step hB st

namespace Inv

theorem consumerWindow (h : Inv d s) : InWindow (s.full s.cIndex) s.cLap := by
  rw [h.fullAt]; unfold InWindow
  rcases h.window with ⟨e, _⟩ | ⟨e, _⟩ <;> by_cases lt : s.cIndex < s.pIndex <;> simp [lt] <;> omega

theorem producerWindow (h : Inv d s) (lap : 0 < s.pLap) :
    InWindow (s.empty s.pIndex) (s.pLap - 1) := by
  rw [h.emptyAt]; unfold InWindow
  rcases h.window with ⟨e, _⟩ | ⟨e, _⟩ <;> by_cases lt : s.pIndex < s.cIndex <;> simp [lt] <;> omega

end Inv

/-! ## The contract -/

section Contract

variable (hd : 0 < d) (hB : Assumes B low)
include hd hB

/-- Every ring step is a step of the bounded FIFO. -/
theorem refines (r : Reachable d B low s) (st : Step d B low s t) :
    Fifo.Step d (abstract s) (abstract t) := by
  have h := r.inv hd hB
  cases st with
  | acquire free waits => exact .startWrite free ((h.acquireIff hB free).mp waits)
  | commit held => exact .publish held
  | wait free passes => exact .startRead free (h.consumerIff.mp passes)
  | release held => exact .finishRead held

/-- Every FIFO step enabled at the abstraction is taken by a ring step: the ring never
blocks where the contract allows progress. -/
theorem complete (r : Reachable d B low s) {a : Fifo.State} (fs : Fifo.Step d (abstract s) a) :
    ∃ t, Step d B low s t ∧ abstract t = a := by
  have h := r.inv hd hB
  cases fs with
  | startWrite free roomy => exact ⟨_, .acquire free ((h.acquireIff hB free).mpr roomy), rfl⟩
  | publish held => exact ⟨_, .commit held, rfl⟩
  | startRead free ready => exact ⟨_, .wait free (h.consumerIff.mpr ready), rfl⟩
  | finishRead held => exact ⟨_, .release held, rfl⟩

/-- The consumer receives items `0, 1, 2, …` in order, each exactly once. -/
theorem delivered (r : Reachable d B low s) : Delivered s := (r.inv hd hB).delivered

theorem exclusive (r : Reachable d B low s) : Exclusive s := by
  have h := r.inv hd hB
  intro hp hc
  have := h.holdP hp
  have := h.holdC hc
  omega

theorem bounded (r : Reachable d B low s) : s.consumed ≤ s.produced ∧ s.produced ≤ s.consumed + d := by
  have h := r.inv hd hB
  rw [h.produced, h.consumed]
  have := h.pBound
  have := h.cBound
  rcases h.window with ⟨e, _⟩ | ⟨e, _⟩
  · rw [e]; omega
  · rw [e, Nat.succ_mul]; omega

end Contract

theorem Inv.consumerTargets (h : Inv d s) : Targets (s.full s.cIndex) s.cPhase s.cLap :=
  ⟨h.consumerWait.1, h.consumerWindow, h.cPhase⟩

theorem Inv.producerTargets (h : Inv d s) (lap : 1 ≤ s.pLap) :
    Targets (s.empty s.pIndex) s.pPhase (s.pLap - 1) :=
  ⟨h.producerWait.1 lap, h.producerWindow lap, by rw [h.pPhase]; omega⟩

/-- Under either lowering, the consumer's FULL wait always targets the right phase. -/
theorem fullWaitTargets (hd : 0 < d) (hB : Assumes B low) (r : Reachable d B low s) :
    Targets (s.full s.cIndex) s.cPhase s.cLap :=
  (r.inv hd hB).consumerTargets

/-- Under `reuse`, every wait is documented and targets a phase in the window. -/
theorem reuseWaitsDocumented (hd : 0 < d) (r : Reachable d B .reuse s) :
    WaitsDocumented .reuse s := by
  have h := r.inv hd (show Assumes B .reuse from trivial)
  refine ⟨fun free waits => ?_, fun _ => h.consumerTargets⟩
  have lap : 1 ≤ s.pLap := by
    have := h.wrapped
    simp [free] at this
    exact this.mp (by simpa [waitsOnEmpty] using waits)
  exact ⟨lap, h.producerTargets lap⟩

/-- Under `standard`, the producer's EMPTY wait is documented exactly from the second lap on;
on the first lap it is the fresh-barrier case `(0 completions, operand 1)`. -/
theorem standardFirstLap (hd : 0 < d) (hB : Assumes B .standard)
    (r : Reachable d B .standard s) :
    (1 ≤ s.pLap → Targets (s.empty s.pIndex) s.pPhase (s.pLap - 1)) ∧
    (s.pLap = 0 → s.empty s.pIndex = 0 ∧ s.pPhase = 1 ∧ ¬ Documented 0 1) := by
  have h := r.inv hd hB
  refine ⟨h.producerTargets, fun lap => ?_⟩
  obtain ⟨e, p⟩ := h.producerWait.2.1 lap
  exact ⟨e, p, by simp [Documented]⟩

theorem ringContract : RingContract := by
  intro d B low hd hB
  refine
    { refines := fun _ _ r st => refines hd hB r st
      complete := fun _ _ r fs => complete hd hB r fs
      delivered := fun _ r => delivered hd hB r
      exclusive := fun _ r => exclusive hd hB r
      bounded := fun _ r => bounded hd hB r
      fullWaits := fun _ r _ => fullWaitTargets hd hB r
      emptyWaits := fun s r free waits => ?_ }
  have h := r.inv hd hB
  by_cases lap : 1 ≤ s.pLap
  · exact .inl ⟨lap, h.producerTargets lap⟩
  · obtain ⟨e, p⟩ := h.producerWait.2.1 (by omega)
    cases low with
    | standard => exact .inr ⟨rfl, by omega, e, p⟩
    | reuse =>
      have := h.wrapped
      simp [free] at this
      exact absurd (this.mp (by simpa [waitsOnEmpty] using waits)) lap

#print axioms ringContract

end Warpdrive.RingFifo
