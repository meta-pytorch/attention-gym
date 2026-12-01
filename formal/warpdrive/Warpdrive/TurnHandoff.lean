import Warpdrive.Bootstrap

/-! CTA-local, enabled `TurnEnd.turn`: independent lane PCs and one counted mbarrier per
seat. The wait does not consult a global owner. A successful wait and its lane's normal
scope exit are separate events, so a short count can admit overlapping bodies. -/
namespace Warpdrive.TurnHandoff

abbrev Seat (k : Nat) := Fin (k + 2)

def next (p : Seat k) : Seat k :=
  if h : p.val + 1 < k + 2 then ⟨p.val + 1, h⟩ else 0

def prev (p : Seat k) : Seat k :=
  if p.val = 0 then ⟨k + 1, by omega⟩ else ⟨p.val - 1, by have := p.isLt; omega⟩

private theorem prev_eq {p j : Seat k} : prev j = p ↔ j = next p := by
  rw [Fin.ext_iff, Fin.ext_iff]; unfold prev next
  have := j.isLt; have := p.isLt
  split <;> split <;> change ((_ : Nat) = _ ↔ _ = (_ : Nat)) <;> simp only [Fin.val_zero] <;> omega

private theorem next_ne (p : Seat k) : next p ≠ p := by
  intro h; have eq := congrArg Fin.val h
  unfold next at eq; split at eq <;> simp only [Fin.val_zero] at eq <;> omega

/-- Outgoing-edge indexing: the register at physical `bar[next p]` is stored at `p`.
`generation` counts phase transitions; waits see only its low bit. `epoch` counts a lane's
completed scopes; only its low bit plus the initial seat offset is used by a wait. -/
structure State (k : Nat) where
  generation : Seat k → Nat
  pending : Seat k → Nat
  epoch : Seat k → Nat → Nat
  inside : Seat k → Nat → Bool

def initial (expected : Seat k → Nat) : State k :=
  ⟨fun _ => 0, expected, fun _ _ => 0, fun _ _ => false⟩

def seed (p : Seat k) := if p = 0 then 1 else 0

def operand (s : State k) (p : Seat k) (lane : Nat) := (s.epoch p lane + seed p) % 2

inductive Event (k : Nat) where
  | enter (p : Seat k) (lane : Nat)
  | leave (p : Seat k) (lane : Nat)
  | flip (sender : Seat k)
  deriving DecidableEq

/-- `width` is the number of participants, independent of the register's programmed count.
A timed-out wait stutters. A ready phase transition is split from the last arrival. -/
def enabled (width : Seat k → Nat) (s : State k) : Event k → Prop
  | .enter p l => l < width p ∧ s.inside p l = false ∧
      s.generation (prev p) % 2 ≠ operand s p l
  | .leave p l => s.inside p l = true ∧ 0 < s.pending p
  | .flip p => s.pending p = 0

private def put [DecidableEq ι] (f : ι → α) (i : ι) (a : α) := fun j => if j = i then a else f j

private def putLane (f : Seat k → Nat → α) (p : Seat k) (l : Nat) (v : α) :=
  fun j m => if j = p ∧ m = l then v else f j m

def advance (expected : Seat k → Nat) (s : State k) : Event k → State k
  | .enter p l => {s with inside := putLane s.inside p l true}
  | .leave p l => {s with
      inside := putLane s.inside p l false
      epoch := putLane s.epoch p l (s.epoch p l + 1)
      pending := put s.pending p (s.pending p - 1)}
  | .flip p => {s with
      generation := put s.generation p (s.generation p + 1)
      pending := put s.pending p (expected p)}

/-- The run index counts phase transitions, not waits, and never appears in `enabled`. -/
def cost : Event k → Nat | .flip _ => 1 | _ => 0

def seatAt (k : Nat) : Nat → Seat k | 0 => 0 | n + 1 => next (seatAt k n)

inductive Run (width expected : Seat k → Nat) : Nat → State k → Prop where
  | init : Run width expected 0 (initial expected)
  | step {n s e} : Run width expected n s → enabled width s e →
      Run width expected (n + cost e) (advance expected s e)

/-- Proof-only accounts: `owed p` contains participants not yet counted in `p`'s outgoing
phase. `focus` labels one seat, not necessarily a holder. In particular it need not have
entered or even have another call to make. Neither account is read by any transition. -/
private structure Inv (width : Seat k → Nat) (s : State k) (focus : Seat k)
    (owed : Seat k → List Nat) : Prop where
  count : ∀ p, s.pending p = (owed p).length
  nodup : ∀ p, (owed p).Nodup
  inactive : ∀ p, p ≠ focus → owed p = List.range (width p)
  cursor : ∀ p l, l < width p → s.epoch p l = s.generation p + (if l ∈ owed p then 0 else 1)
  holder : ∀ p l, s.inside p l = true → p = focus ∧ l ∈ owed p ∧ l < width p
  balance : ∀ p, s.generation (prev p) + seed p = s.generation p + (if p = focus then 1 else 0)

private theorem start (width : Seat k → Nat) :
    Inv width (initial width) 0 (fun p => List.range (width p)) := by
  constructor <;> simp [initial, seed, List.nodup_range] <;> intros <;> simp_all

/-- A mismatch of the two physical bits picks out precisely the current seat's still-owed
lanes, even if some of its other lanes have already left and start polling for the next lap. -/
private theorem parity {s : State k} (h : Inv w s f due) {p l} (bound : l < w p) :
    s.generation (prev p) % 2 ≠ operand s p l ↔ p = f ∧ l ∈ due p := by
  have b := h.balance p
  unfold operand; rw [h.cursor p l bound]
  have bit : seed p = 0 ∨ seed p = 1 := by unfold seed; split <;> simp
  by_cases hp : p = f
  · rw [if_pos hp] at b
    by_cases hl : l ∈ due p
    · rw [if_pos hl]; exact ⟨fun _ => ⟨hp, hl⟩, fun _ => by omega⟩
    · rw [if_neg hl]; exact ⟨fun _ => by omega, fun both => (hl both.2).elim⟩
  · rw [if_neg hp] at b
    have hl : l ∈ due p := by simpa [h.inactive _ hp] using bound
    rw [if_pos hl]; exact ⟨fun _ => by omega, fun both => (hp both.1).elim⟩

private theorem enter {s : State k} (h : Inv w s f due) (ok : enabled w s (.enter p l)) :
    Inv w (advance w s (.enter p l)) f due := by
  obtain ⟨bound, _, bits⟩ := ok
  obtain ⟨owner, ticket⟩ := (parity h bound).mp bits
  refine {h with holder := ?_}
  intro j m live
  change (if j = p ∧ m = l then true else s.inside j m) = true at live
  split at live
  · obtain ⟨rfl, rfl⟩ := ‹_ ∧ _›; exact ⟨owner, ticket, bound⟩
  · exact h.holder _ _ live

private theorem leave {s : State k} (h : Inv w s f due) (ok : enabled w s (.leave p l)) :
    Inv w (advance w s (.leave p l)) f (put due p ((due p).erase l)) := by
  obtain ⟨owner, ticket, bound⟩ := h.holder _ _ ok.1
  have paid := (h.nodup p).not_mem_erase (a := l)
  constructor
  · intro j; by_cases hj : j = p <;> simp [advance, put, hj, h.count, List.length_erase_of_mem ticket]
  · intro j; by_cases hj : j = p <;> simp [put, hj, List.Nodup.erase, h.nodup]
  · intro j other; have hj : j ≠ p := fun eq => other (eq.trans owner)
    simp [put, hj, h.inactive j other]
  · intro j m bm; by_cases hj : j = p
    · subst j; by_cases hm : m = l
      · subst m; simp [advance, put, putLane, ticket, paid, h.cursor p l bound]
      · simp [advance, put, putLane, hm, List.mem_erase_of_ne hm, h.cursor p m bm]
    · simp [advance, put, putLane, hj, h.cursor j m bm]
  · intro j m live; change (if j = p ∧ m = l then false else s.inside j m) = true at live
    split at live
    · contradiction
    · rename_i different
      obtain ⟨where_, owed, bm⟩ := h.holder j m live
      refine ⟨where_, ?_, bm⟩
      by_cases hj : j = p
      · have hm : m ≠ l := fun eq => different ⟨hj, eq⟩
        simpa [put, hj, List.mem_erase_of_ne hm] using owed
      · simpa [put, hj] using owed
  · exact h.balance

private theorem flipOnly {s : State k} (positive : ∀ j, 0 < w j) (h : Inv w s f due)
    (ok : enabled w s (.flip p)) : p = f := by
  by_cases eq : p = f
  · exact eq
  · have count := h.count p; rw [h.inactive p eq, List.length_range] at count
    have zero : s.pending p = 0 := ok; have := positive p; omega

private theorem flip {s : State k} (h : Inv w s p due) (ok : enabled w s (.flip p)) :
    Inv w (advance w s (.flip p)) (next p) (put due p (List.range (w p))) := by
  have empty : due p = [] := List.length_eq_zero_iff.mp ((h.count p).symm.trans ok)
  constructor
  · intro j; by_cases hj : j = p <;> simp [advance, put, hj, h.count]
  · intro j; by_cases hj : j = p <;> simp [put, hj, List.nodup_range, h.nodup]
  · intro j _; by_cases hj : j = p <;> simp [put, hj, h.inactive]
  · intro j l bound; have old := h.cursor j l bound
    by_cases hj : j = p
    · subst j; simpa [advance, put, empty, bound] using old
    · simpa [advance, put, hj] using old
  · intro j l live; obtain ⟨rfl, owed, _⟩ := h.holder j l live; simp [empty] at owed
  · intro j; have old := h.balance j
    change (if prev j = p then s.generation p + 1 else s.generation (prev j)) + seed j =
      (if j = p then s.generation p + 1 else s.generation j) + (if j = next p then 1 else 0)
    by_cases after : j = next p
    · have pred := prev_eq.mpr after
      have other : j ≠ p := fun eq => next_ne p (after.symm.trans eq)
      rw [if_pos pred, if_neg other, if_pos after]; rw [pred, if_neg other] at old; omega
    · have pred : prev j ≠ p := fun eq => after (prev_eq.mp eq)
      rw [if_neg pred, if_neg after]; by_cases hj : j = p
      · rw [if_pos hj]; rw [if_pos hj, hj] at old; rw [hj]; omega
      · rwa [if_neg hj] at old ⊢

private theorem invariant {s : State k} (positive : ∀ j, 0 < w j) (r : Run w w n s) :
    ∃ due, Inv w s (seatAt k n) due := by
  induction r with
  | init => exact ⟨_, start _⟩
  | @step n s e _ ok ih =>
    obtain ⟨due, h⟩ := ih
    cases e with
    | enter => exact ⟨_, enter h ok⟩
    | leave => exact ⟨_, leave h ok⟩
    | flip p =>
      have eq := flipOnly positive h ok
      subst p; exact ⟨_, flip h ok⟩

/-- Every successful wait belongs to the seat reached by that many successor handoffs.
The local epoch is the number of completed phases on this seat's outgoing register. -/
theorem entrySeat {s : State k} (positive : ∀ j, 0 < w j) (r : Run w w n s)
    (ok : enabled w s (.enter p l)) : p = seatAt k n ∧ s.epoch p l = s.generation p := by
  obtain ⟨due, h⟩ := invariant positive r
  obtain ⟨owner, ticket⟩ := (parity h ok.1).mp ok.2.2
  exact ⟨owner, by simp [h.cursor _ _ ok.1, ticket]⟩

/-- At numeric zero every bound predecessor lane has exited exactly this generation,
including the last lane; an incomplete body cannot be retired by another lane's arrival. -/
theorem countedHandoff {s : State k} (positive : ∀ j, 0 < w j) (r : Run w w n s)
    (ok : enabled w s (.flip p)) (bound : l < w p) :
    s.epoch p l = s.generation p + 1 ∧ s.inside p l = false := by
  obtain ⟨due, h⟩ := invariant positive r
  have empty : due p = [] := List.length_eq_zero_iff.mp ((h.count p).symm.trans ok)
  refine ⟨by simp [h.cursor _ _ bound, empty], ?_⟩
  cases live : s.inside p l with
  | false => rfl
  | true => have owed := (h.holder _ _ live).2.1; simp [empty] at owed

/-- In every finite interleaving under correct counts, any two lanes in scope are in the
same seat and the same unbounded local epoch. Lanes of one seat need not run in lockstep. -/
theorem holdersAgree {s : State k} (positive : ∀ j, 0 < w j) (r : Run w w n s)
    (a : s.inside p l = true) (b : s.inside q m = true) :
    p = q ∧ s.epoch p l = s.epoch q m := by
  obtain ⟨due, h⟩ := invariant positive r
  obtain ⟨owner, hl, bl⟩ := h.holder _ _ a
  obtain ⟨other, hm, bm⟩ := h.holder _ _ b
  have eq := owner.trans other.symm
  refine ⟨eq, ?_⟩
  rw [h.cursor _ _ bl, h.cursor _ _ bm, if_pos hl, if_pos hm, eq]

/-- All non-virgin operands name the current or immediately preceding phase. Seat 0's
first wait is the opposite-parity bootstrap convention, not an observed release. -/
theorem operandValid {s : State k} (positive : ∀ j, 0 < w j) (r : Run w w n s)
    (bound : l < w p) (nonVirgin : p ≠ 0 ∨ 0 < s.epoch p l) :
    Bootstrap.NamesPhase (s.generation (prev p)) (operand s p l) := by
  obtain ⟨due, h⟩ := invariant positive r
  have lo : seed p ≤ s.epoch p l := by
    unfold seed; split
    · exact nonVirgin.resolve_left (not_not_intro ‹p = 0›)
    · exact Nat.zero_le _
  have bit : seed p = 0 ∨ seed p = 1 := by unfold seed; split <;> simp
  refine ⟨s.epoch p l - seed p, ?_, by unfold operand; omega⟩
  have balance := h.balance p; have cursor := h.cursor _ _ bound
  by_cases active : p = seatAt k n
  · rw [if_pos active] at balance; split at cursor <;> omega
  · have ticket : l ∈ due p := by simpa [h.inactive _ active] using bound
    rw [if_neg active] at balance; rw [if_pos ticket] at cursor; omega

theorem virginOperand (w : Seat k → Nat) (l : Nat) :
    ¬ Bootstrap.NamesPhase ((initial w).generation (prev 0)) (operand (initial w) 0 l) :=
  Bootstrap.firstEmptyUncovered

private instance (w : Seat k → Nat) (s : State k) (e : Event k) : Decidable (enabled w s e) := by
  cases e <;> unfold enabled <;> infer_instance

private def replay (width expected : Seat k → Nat) (s : State k) : List (Event k) → Option (State k)
  | [] => some s
  | e :: es => if enabled width s e then replay width expected (advance expected s e) es else none

private theorem replayRun {s t : State k} (es : List (Event k)) (r : Run w c n s)
    (ok : replay w c s es = some t) : ∃ m, Run w c m t := by
  induction es generalizing n s with
  | nil => simp [replay] at ok; exact ⟨_, ok ▸ r⟩
  | cons e es ih =>
    simp only [replay] at ok; split at ok
    · exact ih (.step r ‹_›) ok
    · contradiction

private def smallWidth (p : Seat 0) := if p = 0 then 2 else 1

private def lap : List (Event 0) := [.enter 0 1, .enter 0 0, .leave 0 0, .leave 0 1,
  .flip 0, .enter 1 0, .leave 1 0, .flip 1]

private def twiceAround := lap ++ lap ++ [.enter 0 0]

/-- Nonempty unequal-width example: both seats pass twice (parity wraps) and one lane
of seat 0 enters its third scope. These are small abstract lane counts. -/
theorem wraps : ∃ (n : Nat) (s : State 0), Run smallWidth smallWidth n s ∧
    s.inside 0 0 = true ∧ s.epoch 0 0 = 2 := by
  let s := twiceAround.foldl (advance smallWidth) (initial smallWidth)
  have ok : replay smallWidth smallWidth (initial smallWidth) twiceAround = some s := by rfl
  obtain ⟨n, run⟩ := replayRun twiceAround .init ok
  exact ⟨n, s, run, rfl, rfl⟩

/-- Mutate the register count from predecessor width to destination width. The two-warp
sender owes 64 lanes, but its successor's register flips after only one warp exits. -/
private def twoWarps (p : Seat 0) := if p = 0 then 64 else 32

private def shortCount (p : Seat 0) := twoWarps (next p)

private def shortTrace : List (Event 0) :=
  (List.range 64).map (.enter 0) ++ (List.range 32).map (.leave 0) ++ [.flip 0, .enter 1 0]

set_option maxRecDepth 8192 in
theorem shortCountOverlaps : ∃ (n : Nat) (s : State 0), Run twoWarps shortCount n s ∧
    s.inside 0 32 = true ∧ s.inside 1 0 = true ∧ ¬ (∃ m, Run twoWarps twoWarps m s) := by
  let s := shortTrace.foldl (advance shortCount) (initial shortCount)
  have ok : replay twoWarps shortCount (initial shortCount) shortTrace = some s := by rfl
  obtain ⟨n, run⟩ := replayRun shortTrace .init ok
  have left : s.inside 0 32 = true := by rfl
  have right : s.inside 1 0 = true := by rfl
  refine ⟨n, s, run, left, right, ?_⟩
  rintro ⟨_, good⟩
  have positive (j) : 0 < twoWarps j := by unfold twoWarps; split <;> decide
  exact (by decide : (0 : Seat 0) ≠ 1) (holdersAgree positive good left right).1

set_option maxRecDepth 8192 in
example : (replay twoWarps twoWarps (initial twoWarps) shortTrace).isNone := by decide

end Warpdrive.TurnHandoff
