import Warpdrive.Fanout

/-! Fixed-slot mbarrier handoffs. The caller, not a ring cursor, supplies the physical
slot. Each end carries one phase word; grants test its pre-advance bit. `Fanout` supplies
the per-slot joined publication/return protocol, not a hardware memory-ordering rule. -/
namespace Warpdrive.FixedSlots

variable {R : Type} {d : Nat}

inductive End (R : Type) where
  | producer | reader (r : R)
  deriving DecidableEq

def End.openOp : End R → Fanout.Action R
  | .producer => .take | .reader r => .acquire r

def End.seed : End R → Nat
  | .producer => 1 | .reader _ => 0

def End.visits (e : End R) (s : Fanout.State R) := match e with
  | .producer => s.taken | .reader r => s.acquired r

structure State (R : Type) (d : Nat) where
  slot : Fin d → Fanout.State R
  mask : End R → BitVec 32

def initial : State R d := ⟨fun _ => Fanout.initial, fun e => match e with
  | .producer => BitVec.ofNat 32 (2^d - 1) | .reader _ => 0⟩

structure Handle (d : Nat) where
  index : Fin d
  phase : Bool

def selected (s : State R d) (e : End R) (j : Fin d) : Handle d :=
  ⟨j, (s.mask e).getLsbD j⟩

def ready (completed : Nat) (h : Handle d) : Prop := completed % 2 ≠ h.phase.toNat

abbrev Command (R : Type) (d : Nat) := Fin d × Fanout.Action R

/-- One serialized producer, one ticket per joined reader on each slot. The opening
checks use the packed word, not the logical generation comparison we want to prove. -/
def enabled (s : State R d) (j : Fin d) (op : Fanout.Action R) : Prop :=
  let t := s.slot j
  match op with
  | .take => t.taken = t.published ∧ ready t.released (selected s .producer j)
  | .acquire r => t.acquired r = t.returned r ∧ ready t.published (selected s (.reader r) j)
  | op => Fanout.enabled (fun _ => True) t op

variable [DecidableEq R]

def advance (s : State R d) (j : Fin d) (op : Fanout.Action R) : State R d :=
  ⟨fun k => if k = j then Fanout.advance (s.slot k) op else s.slot k,
   fun e => if e.openOp = op then s.mask e ^^^ BitVec.ofNat 32 (2^j.val) else s.mask e⟩

inductive Run : List (Command R d) → State R d → Prop where
  | init : Run [] initial
  | step {xs s j op} : Run xs s → enabled s j op → Run (xs ++ [(j, op)]) (advance s j op)

/-- Another slot's action changes neither the protocol state of this slot nor the bit
an end would capture in a handle here. No reachability premise is needed. -/
theorem otherSlotUnchanged (s : State R d) {j k : Fin d} (other : k ≠ j) (op : Fanout.Action R)
    (e : End R) : (advance s j op).slot k = s.slot k ∧
      selected (advance s j op) e k = selected s e k := by
  have ne : j.val ≠ k.val := fun eq => other (Fin.ext eq.symm)
  simp [advance, selected, other, BitVec.getLsbD_ofNat, Nat.testBit_two_pow, ne]
  split <;> simp [BitVec.getLsbD_ofNat, Nat.testBit_two_pow, ne]

structure Consistent (xs : List (Command R d)) (s : State R d) : Prop where
  window : ∀ j, Fanout.Window (s.slot j)
  count : ∀ (e : End R) j, e.visits (s.slot j) = xs.count (j, e.openOp)
  bit : ∀ e j, (selected s e j).phase.toNat = (e.seed + e.visits (s.slot j)) % 2

private theorem localGuard {xs} {s : State R d} (h : Consistent xs s) {j op}
    (ok : enabled s j op) : Fanout.enabled (fun _ => True) (s.slot j) op := by
  cases op with
  | take =>
    refine ⟨ok.1, Or.inr ?_⟩
    simpa only [ready, h.bit, End.seed, End.visits, Nat.add_comm 1] using ok.2
  | acquire r =>
    refine ⟨ok.1, ?_⟩
    simpa only [ready, h.bit, End.seed, End.visits, Nat.zero_add] using ok.2
  | _ => exact ok

private theorem visits_step (s : Fanout.State R) (e : End R) (op : Fanout.Action R) :
    e.visits (Fanout.advance s op) = e.visits s + if e.openOp = op then 1 else 0 := by
  cases e <;> cases op <;> simp [End.visits, End.openOp, Fanout.advance]

/-- Every admitted prefix projects to a valid single-slot window. Counts refer to
successful opens of this exact end and slot in the caller's trace, not total opens. -/
theorem Run.consistent [Inhabited R] {xs} {s : State R d} (run : Run xs s) (width : d ≤ 31) :
    Consistent xs s := by
  induction run with
  | init =>
    constructor
    · intro j; exact Fanout.invariant (Fanout.Run.stop _)
    · intro e j; cases e <;> rfl
    · intro e j
      have fits : j.val < 32 := by have := j.isLt; omega
      cases e <;> simp [selected, initial, BitVec.getLsbD_ofNat, j.isLt, fits,
        End.seed, End.visits, Fanout.initial]
  | @step xs s j op pre ok ih =>
    have sameSlot : (advance s j op).slot j = Fanout.advance (s.slot j) op := by simp [advance]
    have localRun : Fanout.Joined (s.slot j) _ _ :=
      Fanout.Run.step (localGuard ih ok) (Fanout.Run.stop _)
    constructor
    · intro k; by_cases same : k = j
      · subst k; simpa [advance] using localRun.window (ih.window j)
      · simpa [advance, same] using ih.window k
    · intro e k
      rw [List.count_append]
      by_cases same : k = j
      · subst k
        rw [sameSlot, visits_step, ih.count]
        by_cases hit : e.openOp = op
        · subst op; simp
        · have ne : (j, op) ≠ (j, e.openOp) := fun eq => hit (congrArg Prod.snd eq).symm
          simp [hit, List.count_cons_of_ne ne]
      · simp [advance, same, ih.count, List.count_cons, Prod.ext_iff, Ne.symm same]
    · intro e k
      by_cases same : k = j
      · subst k
        by_cases hit : e.openOp = op
        · have fits : j.val < 32 := by have := j.isLt; omega
          have flipped : (selected (advance s j op) e j).phase = !(selected s e j).phase := by
            simp only [selected, advance, if_pos hit, BitVec.getLsbD_xor, BitVec.getLsbD_ofNat,
              Nat.testBit_two_pow_self, decide_eq_true fits, Bool.and_self, Bool.xor_true]
          rw [flipped, sameSlot, visits_step, if_pos hit]
          have prior := ih.bit e j
          cases ph : (selected s e j).phase <;> rw [ph] at prior <;> simp at prior ⊢ <;> omega
        · simpa [selected, advance, hit, visits_step] using ih.bit e j
      · obtain ⟨slot, bit⟩ := otherSlotUnchanged s same op e
        rw [slot, bit]; exact ih.bit e k

/-- A producer grant names exactly the selected slot's returned generation. There
is no global ordinal and no assumed order of selection, including on first use. -/
theorem producerGrant [Inhabited R] {xs} {s : State R d} (run : Run xs s) (width : d ≤ 31)
    (j : Fin d) (ok : enabled s j .take) :
    (s.slot j).released = xs.count (j, .take) ∧
    (selected s .producer j).phase.toNat = (1 + xs.count (j, .take)) % 2 := by
  have rep := run.consistent width
  have n : (s.slot j).taken = xs.count (j, .take) := rep.count .producer j
  exact ⟨(Fanout.producerExact (rep.window j) (localGuard rep ok)).trans n,
    by simpa [End.seed, End.visits, n] using rep.bit .producer j⟩

/-- A reader's successful wait names publication `g + 1` with `g` returns, where
`g` counts just this reader's earlier waits on the selected slot. -/
theorem readerGrant [Inhabited R] {xs} {s : State R d} (run : Run xs s) (width : d ≤ 31)
    (j : Fin d) (r : R) (ok : enabled s j (.acquire r)) :
    let g := xs.count (j, .acquire r)
    (s.slot j).published = g + 1 ∧ (s.slot j).released = g ∧
      (selected s (.reader r) j).phase.toNat = g % 2 := by
  have rep := run.consistent width
  obtain ⟨pub, ret⟩ := Fanout.readerExact (rep.window j) (localGuard rep ok)
  have n : (s.slot j).acquired r = xs.count (j, .acquire r) := rep.count (.reader r) j
  exact ⟨pub.trans (by rw [n]), ret.trans n,
    by simpa [End.seed, End.visits, n] using rep.bit (.reader r) j⟩

/-- While this reader has an unreturned handle on `j`, no modeled writer can write
that slot. This is a protocol exclusion, not a fence or a check on raw view uses. -/
theorem heldExcludesRefill [Inhabited R] {xs} {s : State R d} (run : Run xs s) (width : d ≤ 31)
    (j : Fin d) (r : R) (held : (s.slot j).returned r < (s.slot j).acquired r) :
    ¬ enabled s j .write := Fanout.heldExcludesWrite ((run.consistent width).window j) held

private theorem returns_step (s : Fanout.State R) (r : R) (op : Fanout.Action R) :
    (Fanout.advance s op).returned r = s.returned r + if op = .give r then 1 else 0 := by
  cases op <;> simp [Fanout.advance, eq_comm]

private theorem Run.returns {xs} {s : State R d} (run : Run xs s) (j : Fin d) (r : R) :
    (s.slot j).returned r = xs.count (j, .give r) := by
  induction run with
  | init => rfl
  | @step xs s k op _ _ ih =>
    rw [List.count_append]
    by_cases same : j = k
    · subst k
      have slot : (advance s j op).slot j = Fanout.advance (s.slot j) op := by simp [advance]
      rw [slot, returns_step, ih]
      by_cases give : op = .give r
      · subst op; simp
      · have ne : (j, op) ≠ (j, .give r) := fun eq => give (congrArg Prod.snd eq)
        simp [give, List.count_cons_of_ne ne]
    · simp [advance, same, ih, List.count_cons, Prod.ext_iff, Ne.symm same]

/-- From the particular open until its reader gives this slot back, arbitrary intervening
work cannot change which publication its handle may read. Other slots may wrap repeatedly. -/
theorem readerHandleLease [Inhabited R] {pre rest} {s t : State R d} (before : Run pre s)
    (j : Fin d) (r : R) (grant : enabled s j (.acquire r)) (width : d ≤ 31)
    (after : Run (pre ++ (j, .acquire r) :: rest) t) (notReturned : (j, .give r) ∉ rest) :
    let h := selected s (.reader r) j
    let g := pre.count (j, .acquire r)
    (t.slot h.index).published = g + 1 ∧ (t.slot h.index).released = g ∧
      enabled t h.index (.read r) ∧ ¬ enabled t h.index .write := by
  dsimp only [selected]
  have same : pre.count (j, .acquire r) = pre.count (j, .give r) :=
    ((before.consistent width).count (.reader r) j).symm.trans (grant.1.trans (before.returns j r))
  have returned : (t.slot j).returned r = pre.count (j, .acquire r) := by
    rw [after.returns, same]; simp [List.count_cons, List.count_eq_zero.mpr notReturned]
  have acquired := (after.consistent width).count (.reader r) j
  simp only [End.visits, End.openOp, List.count_append, List.count_cons_self] at acquired
  have held : (t.slot j).returned r < (t.slot j).acquired r := by omega
  have w := (after.consistent width).window j
  have := w.granted r; have := w.joined r; have := w.oneLap
  have := w.fullWrite; have := w.writeTake
  exact ⟨by omega, by omega, held, heldExcludesRefill after width j r held⟩

/-! Two slots, one reader. Keep slot 0's producer handle open without publishing. On
slot 1 publish, consume, return; the *next* producer selection can be slot 1 again. -/
private def sample : List (Command Unit 2) :=
  [(0,.take), (1,.take), (1,.issue), (1,.write), (1,.publish),
   (1,.acquire ()), (1,.give ()), (1,.release)]

private instance (s : State Unit 2) (j : Fin 2) (op : Fanout.Action Unit) :
    Decidable (enabled s j op) := by
  cases op <;> simp only [enabled, ready, Fanout.enabled] <;> try infer_instance
  exact decidable_of_iff ((s.slot j).released < (s.slot j).returned ())
    ⟨fun h _ _ => h, fun h => h () trivial⟩

private theorem sampleRun : Run sample (sample.foldl (fun s c => advance s c.1 c.2) initial) := by
  have start : Run ([] : List (Command Unit 2)) initial := .init
  have a := start.step (j := 0) (op := .take) (by decide)
  have b := a.step (j := 1) (op := .take) (by decide)
  have c := b.step (j := 1) (op := .issue) (by decide)
  have d := c.step (j := 1) (op := .write) (by decide)
  have e := d.step (j := 1) (op := .publish) (by decide)
  have f := e.step (j := 1) (op := .acquire ()) (by decide)
  have g := f.step (j := 1) (op := .give ()) (by decide)
  exact g.step (by decide)

/-- An admitted `0,1,1` producer order advances slot 1 to generation 1, while slot 0
still has an outstanding producer and cannot grant a reader. -/
theorem noncyclicControl : ∃ s : State Unit 2, Run (sample ++ [(1,.take)]) s ∧
    (s.slot 1).taken = 2 ∧ (s.slot 0).taken = 1 ∧ ¬ enabled s 0 (.acquire ()) :=
  ⟨_, sampleRun.step (j := 1) (op := .take) (by decide), by decide⟩

/-- Mutant: toggle one *shared* reader bit on every wait. Give it the correct slot 0
barrier: after consuming only slot 1, it would grant a read of never-published slot 0. -/
theorem globalPhaseFalseGrant : ∃ s : State Unit 2, Run sample s ∧
    (s.slot 0).published = 0 ∧ (s.slot 0).acquired () = (s.slot 0).returned () ∧
    ¬ enabled s 0 (.acquire ()) ∧
    (s.slot 0).published % 2 ≠ (sample.countP (fun c => c.2 == .acquire ())) % 2 :=
  ⟨_, sampleRun, by decide⟩

end Warpdrive.FixedSlots
