import Warpdrive.RingFifo.Proof

/-! # Controls for the bounded FIFO statement

`run` replays a proposed schedule, returning `none` at its first blocked event. For the
baseline, `run_reachable` checks every successful event against a constructor of the
**original** `Step`. Mutants change one guard or cursor update; their traces start from
exactly the same empty ring. Witnesses and counterexamples are independent of the certificate;
only `reuse_ignores_fresh` uses its `Contract.fullWaits` and `Contract.emptyWaits` conclusions. -/

namespace Warpdrive.RingFifo.Controls

private def passes (fresh : Bool) (n bit : Nat) :=
  if n = 0 ∧ bit = 1 then fresh else decide (n % 2 ≠ bit)

/-- Two barriers identical on every documented bit. Only the answer at `(0,1)` differs. -/
def barrier (fresh : Bool) : Barrier where
  passes n bit := passes fresh n bit = true
  documented := by
    intro n bit _ doc
    have h : ¬ (n = 0 ∧ bit = 1) := by unfold Documented at doc; omega
    simp [passes, h]

inductive Event | acquire | commit | wait | release deriving DecidableEq
inductive Fault | baseline | neverWait | late | early | noFlip | wrongFull | repeatFirst deriving DecidableEq

open Event

/-- `late` enables the guard only after taking stage 0 again; `early` enables it one stage
before the last first-lap acquire. `noFlip` drops just the producer's phase flip. -/
private def tick (d : Nat) (fresh : Bool) (low : Lowering) (fault : Fault) (s : State) : Event → Option State
  | acquire =>
    let wait := waitsOnEmpty low s && fault != .neverWait
    if !s.holdP && (!wait || passes fresh (s.empty s.pIndex) s.pPhase) then
      let latch := match fault with
        | .late => s.pLap > 0 && s.pIndex == 0
        | .early => s.pIndex + 2 == d
        | _ => decide (s.pIndex + 1 = d)
      some { s with holdP := true, wrapped := s.wrapped || latch }
    else none
  | commit =>
    if s.holdP then some { s with
      holdP := false, full := bump s.full s.pIndex
      slot := fun j => if j = s.pIndex then some (if fault = .repeatFirst then 0 else s.produced) else s.slot j
      pIndex := (advance d s.pIndex s.pPhase).1
      pPhase := if fault = .noFlip then s.pPhase else (advance d s.pIndex s.pPhase).2
      pLap := if s.pIndex + 1 = d then s.pLap + 1 else s.pLap
      produced := s.produced + 1 }
    else none
  | wait =>
    let bit := if fault = .wrongFull then 1 - s.cPhase else s.cPhase
    if !s.holdC && passes fresh (s.full s.cIndex) bit then
      some { s with holdC := true, reads := s.reads ++ [s.slot s.cIndex] }
    else none
  | release =>
    if s.holdC then some { s with
      holdC := false, empty := bump s.empty s.cIndex
      cIndex := (advance d s.cIndex s.cPhase).1, cPhase := (advance d s.cIndex s.cPhase).2
      cLap := if s.cIndex + 1 = d then s.cLap + 1 else s.cLap
      consumed := s.consumed + 1 }
    else none

private def play (d : Nat) (fresh : Bool) (low : Lowering) (fault : Fault) (s : State) (es : List Event) :=
  es.foldlM (tick d fresh low fault) s

private abbrev run (d : Nat) (fresh : Bool) (low : Lowering) (fault : Fault) :=
  play d fresh low fault {}

private theorem tick_step {d fresh low s e t} (h : tick d fresh low .baseline s e = some t) :
    Step d (barrier fresh) low s t := by
  cases e <;> simp [tick] at h <;> obtain ⟨guard, rfl⟩ := h
  · exact .acquire guard.1 (fun waits => guard.2.resolve_left (by simp [waits]))
  · exact .commit guard
  · exact .wait guard.1 guard.2
  · exact .release guard

private theorem step_tick {d fresh low s t} (h : Step d (barrier fresh) low s t) :
    ∃ e, tick d fresh low .baseline s e = some t := by
  cases h with
  | acquire free ready =>
    refine ⟨acquire, ?_⟩
    cases w : waitsOnEmpty low s with
    | false => simp [tick, free, w]
    | true => simpa [tick, free, w] using ready w
  | commit held => exact ⟨commit, by simp [tick, held]⟩
  | wait free ready => exact ⟨wait, by simpa [tick, free] using ready⟩
  | release held => exact ⟨release, by simp [tick, held]⟩

private theorem run_reachable {d fresh low es t} (h : run d fresh low .baseline es = some t) :
    Reachable d (barrier fresh) low t := by
  suffices ∀ s, Reachable d (barrier fresh) low s → play d fresh low .baseline s es = some t →
      Reachable d (barrier fresh) low t from this {} .init h
  clear h
  induction es with
  | nil => intro s r eq; cases eq; exact r
  | cons e es ih =>
    intro s r eq
    cases ht : tick d fresh low .baseline s e with
    | none => simp [play, List.foldlM, ht] at eq
    | some u => exact ih u (r.step (tick_step ht)) (by simpa [play, List.foldlM, ht] using eq)

/-- Both handles open on distinct stages. `reads` is a prefix of item IDs, not payload bytes. -/
private abbrev overlap (s : State) : Prop :=
  s.holdP = true ∧ s.holdC = true ∧ s.pIndex ≠ s.cIndex

private def trip := [acquire, commit, wait, release]

/-- Interleave both ends after one whole lap; this really reuses the first stage. The same
witness works even when *no* fresh parity-one wait passes. -/
theorem depth_two_wrap (fresh : Bool) : ∃ s,
    Reachable 2 (barrier fresh) .reuse s ∧ overlap s ∧ s.pLap = 1 ∧ s.cLap = 1 ∧
    s.reads = [some 0, some 1, some 2] := by
  cases fresh <;> refine ⟨_, run_reachable (es := trip ++ trip ++ [acquire, commit, wait, acquire]) rfl, ?_⟩ <;> decide

/-- A non-power-of-two wrap using the standard lowering and its extra assumption. -/
theorem depth_three_wrap : ∃ s,
    Reachable 3 (barrier true) .standard s ∧ overlap s ∧ s.pLap = 1 ∧ s.cLap = 1 ∧
    s.reads = [some 0, some 1, some 2, some 3] := by
  refine ⟨_, run_reachable (es := trip ++ trip ++ trip ++ [acquire, commit, wait, acquire]) rfl, ?_⟩
  decide

/-- A full ring with an open read of stage 0. The next producer grant would also hold it. -/
private def fullAndReading := [acquire, commit, acquire, commit, wait]

/-- With no EMPTY wait, the producer reopens precisely the consumer's stage. -/
theorem never_wait_overlaps : ∃ s, run 2 false .reuse .neverWait (fullAndReading ++ [acquire]) = some s ∧
    ¬ Exclusive s := by refine ⟨_, rfl, ?_⟩; unfold Exclusive; decide

/-- The same bug on just the first reuse, from enabling `_wrapped` one take late. -/
theorem late_latch_overlaps : ∃ s, run 2 false .reuse .late (fullAndReading ++ [acquire]) = some s ∧
    ¬ Exclusive s := by refine ⟨_, rfl, ?_⟩; unfold Exclusive; decide

/-- Dropping the producer flip aliases the bootstrap bit: on the first reuse it *does*
issue EMPTY, but waits on bit one of a fresh barrier and takes the live stage. -/
theorem missing_flip_overlaps : ∃ s, run 2 true .reuse .noFlip (fullAndReading ++ [acquire]) = some s ∧
    ¬ Exclusive s := by refine ⟨_, rfl, ?_⟩; unfold Exclusive; decide

/-- Waiting on the opposite FULL bit allows a read of `none` before the first write. -/
theorem wrong_full_reads_unwritten : ∃ s, run 2 true .reuse .wrongFull [wait] = some s ∧
    ¬ Delivered s := by refine ⟨_, rfl, ?_⟩; unfold Delivered; decide

/-- Correct grants and valid (nonempty) slots are insufficient. Publishing item 0 twice
preserves the FIFO's abstract counters but violates delivery on the second read. -/
theorem repeated_item_loses_delivery : ∃ s t,
    run 2 false .reuse .repeatFirst (trip ++ [acquire, commit, wait]) = some s ∧
    run 2 false .reuse .baseline (trip ++ [acquire, commit, wait]) = some t ∧
    abstract s = abstract t ∧ s.reads = [some 0, some 0] ∧ ¬ Delivered s := by
  refine ⟨_, _, rfl, rfl, rfl, rfl, ?_⟩; unfold Delivered; decide

private def offersWrite (d : Nat) (fresh : Bool) (low : Lowering) (fault : Fault) (s : State) :=
  [acquire, commit, wait, release].any fun e =>
    ((tick d fresh low fault s e).map abstract) == some { abstract s with writing := true }

private theorem no_event_writes {d fresh low fault s}
    (h : offersWrite d fresh low fault s = false) :
    ¬ ∃ e t, tick d fresh low fault s e = some t ∧ abstract t = { abstract s with writing := true } := by
  rintro ⟨e, t, taken, same⟩
  have all := List.any_eq_false.mp h
  have blocked := all e (by cases e <;> simp)
  simp [taken, same] at blocked

private theorem no_write_refinement {d fresh low s} (h : offersWrite d fresh low .baseline s = false) :
    ¬ ∃ t, Step d (barrier fresh) low s t ∧ abstract t = { abstract s with writing := true } := by
  rintro ⟨t, step, same⟩
  obtain ⟨e, taken⟩ := step_tick step
  exact no_event_writes h ⟨e, t, taken, same⟩

/-- Changing capacity to `d+1` in the *contract* asks a correct two-stage ring to grant a
third write before any return. No concrete successor, not even a different event, matches. -/
theorem extra_capacity_fails_refinement : ∃ s,
    Reachable 2 (barrier false) .reuse s ∧
    Fifo.Step 3 (abstract s) { abstract s with writing := true } ∧
    ¬ ∃ t, Step 2 (barrier false) .reuse s t ∧ abstract t = { abstract s with writing := true } := by
  refine ⟨_, run_reachable (es := fullAndReading) rfl, .startWrite rfl (by decide), no_write_refinement rfl⟩

/-- Early latching polls the still-fresh EMPTY at stage 1. Under a permitted barrier the
write is lost from the set of transitions, even though a stage is available. -/
theorem early_latch_blocks_write : ∃ s, run 2 false .reuse .early [acquire, commit] = some s ∧
    Fifo.Step 2 (abstract s) { abstract s with writing := true } ∧
    ¬ ∃ e t, tick 2 false .reuse .early s e = some t ∧ abstract t = { abstract s with writing := true } := by
  exact ⟨_, rfl, .startWrite rfl (by decide), no_event_writes rfl⟩

private theorem switch_fresh {d s t a b} (doc : WaitsDocumented .reuse s)
    (step : Step d (barrier a) .reuse s t) : Step d (barrier b) .reuse s t := by
  have agree {a b : Bool} {n bit : Nat} (doc : Documented n bit) :
      (barrier a).passes n bit → (barrier b).passes n bit := by
    have h : ¬ (n = 0 ∧ bit = 1) := by unfold Documented at doc; omega
    simp [barrier, passes, h]
  cases step with
  | acquire free ready => exact .acquire free (fun w => agree ((doc.1 free w).2.1) (ready w))
  | commit held => exact .commit held
  | wait free ready => exact .wait free (agree (doc.2 free).1 ready)
  | release held => exact .release held

/-- In contrast to `standard_depends_on_fresh`, flipping the undocumented answer doesn't
change *any* reachable state under reuse, including its entire `reads` history. -/
theorem reuse_ignores_fresh {d s} (hd : 0 < d) :
    Reachable d (barrier false) .reuse s ↔ Reachable d (barrier true) .reuse s := by
  suffices ∀ a b, Reachable d (barrier a) .reuse s → Reachable d (barrier b) .reuse s from
    ⟨this false true, this true false⟩
  intro a b r
  induction r with
  | init => exact .init
  | step r st ih =>
    have c := ringContract d (barrier a) .reuse hd trivial
    apply ih.step (switch_fresh ?_ st)
    exact ⟨fun free w => (c.emptyWaits _ r free w).resolve_right (by simp), c.fullWaits _ r⟩

/-- Phase 1 and phase 3 have the same bit. A stale waiter for 1 cannot justify success at
completion count 4 by exhibiting only the documented, passing parity of phase 3. -/
theorem stale_target_outside_window :
    Documented 4 1 ∧ (barrier false).passes 4 1 ∧ ¬ InWindow 4 1 := by
  exact ⟨Or.inl (by decide), rfl, by unfold InWindow; decide⟩

/-- Target 3 is in the window at 4, but bit 0 denotes phase 4, not 3. -/
theorem wrong_bit_for_target : Documented 4 0 ∧ InWindow 4 3 ∧ ¬ Targets 4 0 3 := by
  unfold Documented InWindow Targets
  simp [Documented, InWindow]

/-- The standard lowering needs its extra assumption for backward refinement already on the
empty trace. Give the opposite answer only at `(0,1)` and its first write is enabled again. -/
theorem standard_depends_on_fresh :
    Fifo.Step 2 (abstract {}) { abstract {} with writing := true } ∧
    (¬ ∃ t, Step 2 (barrier false) .standard {} t ∧ abstract t = { abstract {} with writing := true }) ∧
    (∃ t, Step 2 (barrier true) .standard {} t ∧ abstract t = { abstract {} with writing := true }) := by
  exact ⟨.startWrite rfl (by decide), no_write_refinement rfl, _, .acquire rfl (fun _ => rfl), rfl⟩

/-- Dropping `Assumes` from `RingContract` fails, not just one proposed proof: this instance
cannot supply `Contract.complete`. The same barrier does satisfy the reuse assumptions. -/
theorem dropping_bootstrap_rejects_contract :
    Assumes (barrier false) .reuse ∧ ¬ Contract 2 (barrier false) .standard := by
  refine ⟨trivial, fun c => ?_⟩
  exact standard_depends_on_fresh.2.1 (c.complete _ _ .init standard_depends_on_fresh.1)

end Warpdrive.RingFifo.Controls
