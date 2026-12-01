import Std

/-! Which deferred arrival did the fourth producer wait observe? Project the two PTX
role logs of default `Gemm()` (CTA `(1,1,0)`, K=256) onto FULL[0] and EMPTY[0]. At
shared root 1024 these are bytes 1024 and 1048. In producer order the projection is

    (EMPTY 1; arm 49152; copy A; copy B); (EMPTY 0; arm 49152; copy A; copy B).

In consumer order it is `(FULL 0; commit); (FULL 1; commit)`. These are two dynamic
instances of the *same* commit site, not two different addresses. Slabs 1 and 2 and
the final accumulator commit target other words. The omitted MMAs matter for *what*
the signal covers, not for its identity. See `MmaIsa.md` for the separate ISA premises.
-/
namespace Warpdrive.MmaObservedPhase

/-- Logical event ranks in a finite execution. A rank at or above `stop` is unreached;
no successful continuation or measured asynchronous completion time is required. -/
structure Timeline where
  stop : Nat
  wrapWait : Nat
  laterArm : Nat
  laterA : Nat
  laterB : Nat
  laterLandA : Nat
  laterLandB : Nat
  oldFullWait : Nat
  oldCommit : Nat
  laterFullWait : Nat
  laterCommit : Nat
  oldSignal : Nat
  laterSignal : Nat
  /-- Counts of FULL phase transitions, not parity bits, at returning consumer waits. -/
  oldFullPhases : Nat
  laterFullPhases : Nat
  /-- Other counted arrivals to this live EMPTY word strictly before the poll. -/
  extraSignals : Nat
  passed : Bool
  deriving Repr

abbrev Prior (t : Timeline) (a b : Nat) := b < t.stop → a < b

/-- Each complete_tx credits its padded destination size after the copy lands.
Even granting *all* old credits, the second FULL needs both later completions. -/
def creditBound (t : Timeline) : Nat :=
  49152 + (if t.laterLandA < t.laterFullWait then 16384 else 0) +
          (if t.laterLandB < t.laterFullWait then 32768 else 0)

/-- Each unrestricted `arrive::one` contributes once at its **signal**, not its issue.
The two signals are not assumed to occur in issue order. -/
def emptyArrivals (t : Timeline) : Nat :=
  (if t.oldSignal < t.wrapWait then 1 else 0) +
  (if t.laterSignal < t.wrapWait then 1 else 0) + t.extraSignals

abbrev TrueEmpty (t : Timeline) : Prop := t.wrapWait < t.stop ∧ t.passed = true

/-- Necessary constraints, not a complete ISA semantics. The order edges come from
the two separate extracted role orders (wait/arm/A/B at L2726/2736/2745/2753,
FULL/commit at L2805/2876). The FULL counter starts at zero completed phases, is
monotone, and each transition consumes one 49152-byte arm's worth of real credits.
The only EMPTY rule is a count/parity test on true; it names no observed commit. -/
structure Laws (t : Timeline) : Prop where
  loadOrder : Prior t t.wrapWait t.laterArm ∧ Prior t t.laterArm t.laterA ∧
    Prior t t.laterA t.laterB
  land : Prior t t.laterA t.laterLandA ∧ Prior t t.laterB t.laterLandB
  mmaOrder : Prior t t.oldFullWait t.oldCommit ∧ Prior t t.oldCommit t.laterFullWait ∧
    Prior t t.laterFullWait t.laterCommit
  deferred : Prior t t.oldCommit t.oldSignal ∧ Prior t t.laterCommit t.laterSignal
  oldFull : t.oldFullWait < t.stop → t.oldFullPhases % 2 ≠ 0
  laterFull : t.laterFullWait < t.stop → t.laterFullPhases % 2 ≠ 1 ∧
    t.oldFullPhases ≤ t.laterFullPhases ∧ 49152 * t.laterFullPhases ≤ creditBound t
  empty : TrueEmpty t → emptyArrivals t % 2 ≠ 0

/-- A parity-1 FULL poll cannot be explained by the virgin phase 0: the *earlier*
true parity-0 FULL poll already requires an odd number of transitions. The next
true poll therefore requires at least two, which the first fill alone cannot fund. -/
theorem copiesBeforeFull {t : Timeline} (h : Laws t) (reached : t.laterFullWait < t.stop) :
    t.laterLandA < t.laterFullWait ∧ t.laterLandB < t.laterFullWait := by
  have oldCommit := h.mmaOrder.2.1 reached
  have oldWait := h.mmaOrder.1 (Nat.lt_trans oldCommit reached)
  have odd := h.oldFull (by omega)
  obtain ⟨even, mono, paid⟩ := h.laterFull reached
  unfold creditBound at paid
  split at paid <;> split at paid <;> omega

/-- Before the retry neither the later commit nor its deferred arrival could have
occurred. This does not use EMPTY parity, the old signal, or which wait passed. -/
theorem laterAfterWrap {t : Timeline} (h : Laws t) (polled : t.wrapWait < t.stop) :
    t.wrapWait < t.laterCommit ∧ t.wrapWait < t.laterSignal := by
  have order : t.wrapWait < t.laterCommit := by
    by_cases reached : t.laterCommit < t.stop
    · have full := h.mmaOrder.2.2 reached
      have copies := copiesBeforeFull h (Nat.lt_trans full reached)
      have a := h.land.1 (by omega)
      have arm := h.loadOrder.2.1 (by omega)
      have poll := h.loadOrder.1 (by omega)
      omega
    · omega
  refine ⟨order, ?_⟩
  by_cases reached : t.laterSignal < t.stop
  · exact Nat.lt_trans order (h.deferred.2 reached)
  · omega

/-- The old count-one signal is the unique source. Exclusivity is a physical-word
inventory premise (including absence of other writers), *not* a source-of-wait premise. -/
theorem wrapSignal {t : Timeline} (h : Laws t) (exclusive : t.extraSignals = 0)
    (passed : TrueEmpty t) :
    t.oldSignal < t.wrapWait ∧ t.wrapWait < t.laterCommit ∧ t.wrapWait < t.laterSignal := by
  have later := laterAfterWrap h passed.1
  have odd := h.empty passed
  simp only [emptyArrivals, if_neg (Nat.not_lt_of_ge (Nat.le_of_lt later.2)),
    exclusive, Nat.add_zero] at odd
  split at odd <;> omega

/-- At the first returning FULL poll, bound all transaction credits it could have seen,
without assuming which dynamic copy paid which phase. The same physical FULL word is
used twice, so the inventory includes the two later credits as well. -/
structure FirstCredits (t : Timeline) where
  oldA : Nat
  oldB : Nat
  paid : t.oldFullWait < t.stop → 49152 * t.oldFullPhases ≤
    (if oldA < t.oldFullWait then 16384 else 0) + (if oldB < t.oldFullWait then 32768 else 0) +
    (if t.laterLandA < t.oldFullWait then 16384 else 0) +
    (if t.laterLandB < t.oldFullWait then 32768 else 0)

/-- On the reached wrap neither later copy could have funded the first FULL wait. Its
odd completed-phase count then requires *both* old payload completions. -/
theorem firstPublished {t : Timeline} (h : Laws t) (exclusive : t.extraSignals = 0)
    (passed : TrueEmpty t) (f : FirstCredits t) :
    f.oldA < t.oldFullWait ∧ f.oldB < t.oldFullWait := by
  have old := (wrapSignal h exclusive passed).1
  have committed := h.deferred.1 (by omega)
  have waited := h.mmaOrder.1 (by omega)
  have oldReached : t.oldFullWait < t.stop := by omega
  have futureA : ¬ t.laterLandA < t.oldFullWait := by
    intro le
    have issued := h.land.1 (by omega)
    have armed := h.loadOrder.2.1 (by omega)
    have wrapped := h.loadOrder.1 (by omega)
    omega
  have futureB : ¬ t.laterLandB < t.oldFullWait := by
    intro le
    have issued := h.land.2 (by omega)
    have a := h.loadOrder.2.2 (by omega)
    have armed := h.loadOrder.2.1 (by omega)
    have wrapped := h.loadOrder.1 (by omega)
    omega
  have odd := h.oldFull oldReached
  have paid := f.paid oldReached
  simp only [if_neg futureA, if_neg futureB, Nat.add_zero] at paid
  split at paid <;> split at paid <;> omega

/-- Instruction-local completion rules at the old commit. `covered` is its statically
computed set of earlier same-issuer MMA occurrences, not a list of readers known to be
retired. Ranks are logical; no physical timestamp or per-byte bus transaction is implied. -/
structure Completion (t : Timeline) (covered : List (Nat × Nat)) where
  /-- Last architectural read of the chosen operand in each (turn, K16) occurrence. -/
  lastRead : Nat × Nat → Nat
  finished : Nat × Nat → Nat
  operand : ∀ u, Prior t (lastRead u) (finished u)
  signal : ∀ u ∈ covered, Prior t (finished u) t.oldSignal

/-- The fourth wait names no commit. The EMPTY/FULL phase argument identifies the old
signal; issuer order determines which operands it covers. Their last reads precede
any reached stage-0 refill effect issued by the later A or B copy. -/
theorem readBeforeRefill {t : Timeline} (h : Laws t) (exclusive : t.extraSignals = 0)
    (passed : TrueEmpty t) {covered : List (Nat × Nat)} (c : Completion t covered)
    {u : Nat × Nat} (tracked : u ∈ covered) {issue effect : Nat}
    (copy : issue = t.laterA ∨ issue = t.laterB) (afterIssue : Prior t issue effect)
    (written : effect < t.stop) : c.lastRead u < effect := by
  have obs := (wrapSignal h exclusive passed).1
  have completed := c.signal u tracked (Nat.lt_trans obs passed.1)
  have read := c.operand u (by omega)
  have issued := afterIssue written
  rcases copy with rfl | rfl
  · have arm := h.loadOrder.2.1 (Nat.lt_trans issued written)
    have wait := h.loadOrder.1 (by omega)
    omega
  · have a := h.loadOrder.2.2 (Nat.lt_trans issued written)
    have arm := h.loadOrder.2.1 (by omega)
    have wait := h.loadOrder.1 (by omega)
    omega

/-! Concrete schedules of the projection, not hardware observations. In `good`, the
first arm, both copies and their credits can occupy ranks 1–6, then FULL0 returns at 7.
After the retry at 10 the second pair lands at 14–15 before FULL1 at 16. -/
private def good : Timeline := {
  stop := 19, wrapWait := 10, laterArm := 11, laterA := 12, laterB := 13,
  laterLandA := 14, laterLandB := 15,
  oldFullWait := 7, oldCommit := 8, laterFullWait := 16, laterCommit := 17,
  oldSignal := 9, laterSignal := 18, oldFullPhases := 1, laterFullPhases := 2,
  extraSignals := 0, passed := true }

private theorem goodLaws : Laws good := by constructor <;> decide

private def paid : FirstCredits good := ⟨5, 6, by decide⟩
example : paid.oldA < good.oldFullWait ∧ paid.oldB < good.oldFullWait :=
  firstPublished goodLaws rfl (by decide) paid

example : good.oldSignal < good.wrapWait ∧ good.wrapWait < good.laterCommit ∧
    good.wrapWait < good.laterSignal := wrapSignal goodLaws rfl (by decide)

-- A false retry needs no arrival and grants no refill. The later role events are unreached.
private def retry : Timeline := { good with stop := 11, oldSignal := 11, passed := false }
example : Laws retry ∧ ¬ TrueEmpty retry ∧ ¬ (retry.oldSignal < retry.wrapWait) := by
  exact ⟨by constructor <;> decide, by decide, by decide⟩

-- An unknown earlier count-one arrival can pass exactly the same parity-0 poll
-- while the actual old commit is still in flight. Do not accept this execution as exclusive.
private def foreign : Timeline := { retry with passed := true, extraSignals := 1 }
example : Laws foreign ∧ TrueEmpty foreign ∧ ¬ (foreign.oldSignal < foreign.wrapWait) := by
  exact ⟨by constructor <;> decide, by decide, by decide⟩

end Warpdrive.MmaObservedPhase
