import Warpdrive.JoinRing
import Warpdrive.Bootstrap

/-! A producer's final `tail()` on an advancing, unit-stride ring. It clones the
returned cursor and waits on EMPTY `depth` times without taking a stage. Readers
and the engine may continue between those waits. This is a control/drain theorem,
not remote memory ordering, instruction decoding, or termination. -/
namespace Warpdrive.RingTail
open JoinRing (Cursor)

/-- The cloned cursor steps exactly as it would on one more lap. -/
def after (c : Cursor d) : Nat → Cursor d
  | 0 => c
  | k + 1 => (after c k).next

private theorem tile_after (c : Cursor d) (k : Nat) : (after c k).tile = c.tile + k := by
  induction k with
  | zero => rfl
  | succ k ih => rw [after, JoinRing.Cursor.next_tile, ih, Nat.add_assoc]

private theorem decomp (p : Cursor d) : p.tile % d = p.stage.val ∧ p.tile / d = p.lap := by
  have pos := Nat.zero_lt_of_lt p.stage.isLt
  simp [JoinRing.Cursor.tile, Nat.add_mod, Nat.mod_eq_of_lt p.stage.isLt,
    Nat.mul_add_div pos, Nat.div_eq_of_lt p.stage.isLt]

/-- `advance_state(st, k)` as used by `skip`/strided ends: the batched index
and wrap count agree with k unit advances, including multiple wraps in one
call. Interpret the physical Int32 additions only when representable. -/
theorem advanceExact (c : Cursor d) (k : Nat) :
    (after c k).stage.val = (c.stage.val + k) % d ∧
    (after c k).lap = c.lap + (c.stage.val + k) / d := by
  obtain ⟨idx,lap⟩ := decomp (after c k)
  rw [tile_after, JoinRing.Cursor.tile, Nat.add_assoc] at idx lap
  have pos := Nat.zero_lt_of_lt c.stage.isLt
  exact ⟨by simpa using idx.symm, by simpa only [Nat.mul_add_div pos] using lap.symm⟩

/-- XOR the old bit with the parity of the *number of wraps*. A batched skip
advances only the cursor; it is neither a wait nor a return ticket. -/
theorem advanceBit (seed : Nat) (c : Cursor d) (k : Nat) :
    (seed + (after c k).lap) % 2 =
      ((seed + c.lap) % 2) ^^^ (((c.stage.val + k) / d) % 2) := by
  rw [(advanceExact c k).2, ← Nat.add_assoc, Nat.add_mod]
  -- The low bit of addition is XOR (no carry from below bit zero).
  have bits (x y : Nat) : (x % 2 + y % 2) % 2 = x % 2 ^^^ (y % 2) := by
    rcases (show x % 2 = 0 ∨ x % 2 = 1 by omega) with h | h <;>
      rcases (show y % 2 = 0 ∨ y % 2 = 1 by omega) with j | j <;> rw [h,j] <;> decide
  exact bits _ _

def operand (c : Cursor d) := (c.lap + 1) % 2

/-- Each physical stage is visited once. Even on a partial final lap its EMPTY
operand is the complement of *its own* number of grants, not the starting bit
of the sweep repeated at every stage. -/
theorem covers (c : Cursor d) (j : Fin d) : ∃ k : Fin d,
    (after c k.val).stage = j ∧ (after c k.val).lap = c.visits j ∧
    ∀ i : Fin d, (after c i.val).stage = j → i = k := by
  let offset := if j.val < c.stage.val then d - c.stage.val + j.val else j.val - c.stage.val
  have dj := j.isLt
  have dc := c.stage.isLt
  have hOff : offset < d := by dsimp [offset]; split <;> omega
  have atJ : c.tile + offset = d * c.visits j + j.val := by
    dsimp [offset, JoinRing.Cursor.tile, JoinRing.Cursor.visits]
    split <;> simp_all [Nat.mul_add] <;> omega
  let expected : Cursor d := ⟨j,c.visits j⟩
  have eq : (after c offset).tile = expected.tile := (tile_after c offset).trans atJ
  have stage := (decomp (after c offset)).1.symm.trans ((congrArg (· % d) eq).trans (decomp expected).1)
  have lap := (decomp (after c offset)).2.symm.trans ((congrArg (· / d) eq).trans (decomp expected).2)
  refine ⟨⟨offset,hOff⟩,Fin.ext stage,lap,?_⟩
  intro i hit
  have modulo := (decomp (after c i.val)).1
  rw [tile_after, hit] at modulo
  have same : (c.tile + i.val) % d = (c.tile + offset) % d := by
    rw [modulo, atJ]; simp [Nat.add_mod,Nat.mod_eq_of_lt dj]
  have cancel (n : Nat) (h : n < d) : ((c.tile + n) % d + (d - c.stage.val)) % d = n := by
    rw [Nat.mod_add_mod, show c.tile + n + (d - c.stage.val) = d * (c.lap + 1) + n by
      simp only [JoinRing.Cursor.tile,Nat.mul_add,Nat.mul_one]; omega]
    simp [Nat.add_mod, Nat.mod_eq_of_lt h]
  exact Fin.ext ((cancel i.val i.isLt).symm.trans (same ▸ cancel offset hOff))

private def Windows (s : JoinRing.State R d) := ∀ j, Fanout.Window (s.slots j)

/-- During shutdown, work already issued and other roles can run, but this
producer must not resume filling the ring. -/
def Stopped (es : List (JoinRing.Event R d)) := ∀ e ∈ es, e.event.op ≠ .take

private theorem progress [DecidableEq R] {s es t} (run : JoinRing.Run (R := R) (d := d) s es t)
    (stopped : Stopped es) (j : Fin d) :
    (t.slots j).taken = (s.slots j).taken ∧ (s.slots j).released ≤ (t.slots j).released := by
  induction run with
  | stop => exact ⟨rfl,Nat.le_refl _⟩
  | @step s cmd xs u ok run ih =>
    have ne := stopped _ List.mem_cons_self
    have later := ih (fun e h => stopped _ (List.mem_cons_of_mem _ h))
    obtain ⟨slot,op⟩ := cmd
    change op ≠ .take at ne
    rw [later.1]
    constructor
    · cases op <;> first | contradiction | (simp only [JoinRing.advance]; split <;> rfl)
    · apply Nat.le_trans _ later.2
      cases op <;> simp only [JoinRing.advance] <;> split <;> simp [Fanout.advance]

/-- `samples` are the wait operands, not state advances of the real producer.
A successful wait observes the physical phase at its own position in one
interleaving. Unsuccessful polls need not be recorded. -/
inductive Observes [DecidableEq R] : List (Cursor d) → JoinRing.State R d → JoinRing.State R d → Prop where
  | done (s) : Observes [] s s
  | poll {s es u c rest t} : JoinRing.Run s es u → Stopped es →
      (u.slots c.stage).released % 2 ≠ operand c → Observes rest u t → Observes (c :: rest) s t

private theorem Observes.progress [DecidableEq R] {cs s t} (h : Observes (R := R) (d := d) cs s t)
    (j : Fin d) : (t.slots j).taken = (s.slots j).taken ∧ (s.slots j).released ≤ (t.slots j).released := by
  induction h with
  | done => exact ⟨rfl,Nat.le_refl _⟩
  | poll run stopped _ _ ih =>
    have p := RingTail.progress run stopped j
    exact ⟨ih.1.trans p.1, Nat.le_trans p.2 ih.2⟩

private theorem Observes.seen [DecidableEq R] [Inhabited R] {cs s t} (h : Observes (R := R) (d := d) cs s t)
    (w : Windows s) {c : Cursor d} (mem : c ∈ cs) (lap : c.lap = (s.slots c.stage).taken) :
    (s.slots c.stage).taken ≤ (t.slots c.stage).released := by
  induction h with
  | done => simp at mem
  | @poll s es u p rest t run stopped pass tail ih =>
    have win (j : Fin d) := (run.project j).window (w j)
    have frozen := (RingTail.progress run stopped c.stage).1
    rcases List.mem_cons.mp mem with rfl | later
    · have one := (win c.stage).oneLap
      have monotone := (tail.progress c.stage).2
      unfold operand at pass
      omega
    · exact frozen ▸ ih win later (lap.trans frozen.symm)

private theorem Observes.windows [DecidableEq R] [Inhabited R] {cs s t}
    (h : Observes (R := R) (d := d) cs s t) (w : Windows s) : Windows t := by
  induction h with
  | done => exact w
  | poll run _ _ _ ih => exact ih fun j => (run.project j).window (w j)

/-- A full scan from the **returned** cursor leaves no pending generation and
no joined reader holding any stage. No new takes, but not a frozen snapshot.
The barrier interpretation of a success on a never-used stage is not supplied. -/
theorem drains [NeZero d] [DecidableEq R] [Inhabited R] {es s t}
    (prefixRun : JoinRing.Run (JoinRing.initial (R := R) (d := d)) es s)
    (sweep : Observes ((List.range d).map (after s.producer)) s t) :
    ∀ j : Fin d, (t.slots j).released = (s.slots j).taken ∧
      ∀ r, (t.slots j).returned r = (s.slots j).taken := by
  have start : JoinRing.Aligned (JoinRing.initial (R := R) (d := d)) := by
    constructor <;> intros <;> simp [JoinRing.initial, JoinRing.Cursor.visits, Fanout.initial]
  have win : Windows s := fun j => Fanout.invariant (prefixRun.project j)
  have finalWin := sweep.windows win
  intro j
  obtain ⟨k,stage,lap,_⟩ := covers s.producer j
  have align := (prefixRun.aligned start).producer j
  have lower := sweep.seen win (List.mem_map.mpr ⟨k.val,List.mem_range.mpr k.isLt,rfl⟩)
    (lap.trans (by simpa [stage] using align.symm))
  rw [stage] at lower
  have w := finalWin j
  have fixed := (sweep.progress j).1
  have rel := w.emptyFull; have written := w.fullWrite; have taken := w.writeTake
  refine ⟨by omega, fun r => ?_⟩
  have joined := w.joined r; have ticket := w.ticket r; have got := w.granted r; omega

/-- The EMPTY poll on a used stage targets its immediately preceding or current
phase even if some reader has not returned. For an unused stage the operand
is instead 1 on freshly initialized phase 0: the bootstrap gap applies. -/
theorem usedOperandValid {s : Fanout.State R} (w : Fanout.Window s) (used : 0 < s.taken) :
    Bootstrap.NamesPhase s.released ((s.taken + 1) % 2) := by
  have := w.emptyFull; have := w.fullWrite; have := w.writeTake; have := w.oneLap
  exact ⟨s.taken - 1,by omega,by omega⟩

namespace Controls
private abbrev S := JoinRing.State (Fin 1) 2
private abbrev Cmd := JoinRing.Command (Fin 1) 2

private instance (s : S) (cmd : Cmd) : Decidable (JoinRing.enabled s cmd) := by
  obtain ⟨j,op⟩ := cmd; cases op <;> unfold JoinRing.enabled Fanout.enabled <;> infer_instance

private def allowed (s : S) : List Cmd → Bool
  | [] => true
  | a :: xs => decide (JoinRing.enabled s a) && allowed (JoinRing.advance s a) xs

private theorem runOf {s : S} {cmds : List Cmd} (h : allowed s cmds = true) :
    ∃ es, JoinRing.Run s es (cmds.foldl JoinRing.advance s) := by
  induction cmds generalizing s with
  | nil => exact ⟨[],.stop _⟩
  | cons a xs ih =>
    obtain ⟨ok,rest⟩ := Bool.and_eq_true_iff.mp h
    obtain ⟨es,run⟩ := ih rest
    exact ⟨_,.step (of_decide_eq_true ok) run⟩

private def fill (j : Fin 2) : List Cmd := [⟨j,.take⟩,⟨j,.issue⟩,⟨j,.write⟩,⟨j,.publish⟩]
private def drain (j : Fin 2) : List Cmd := [⟨j,.acquire 0⟩,⟨j,.give 0⟩,⟨j,.release⟩]
private def three := fill 0 ++ fill 1 ++ drain 0 ++ drain 1 ++ fill 0 ++ [⟨0,.acquire 0⟩]
private def held : S := three.foldl JoinRing.advance JoinRing.initial

/-- Both EMPTY bits are 1, but stage 1 is free and stage 0 is still held.
Testing the initial operand at *both* stops lets the broken sweep return. -/
theorem frozenOperandExitsEarly : (∃ es, JoinRing.Run JoinRing.initial es held) ∧
    (∀ j : Fin 2, (held.slots j).released % 2 ≠ operand held.producer) ∧
    (held.slots 0).released % 2 = operand held.producer.next ∧
    (held.slots 0).returned 0 < (held.slots 0).acquired 0 :=
  ⟨runOf (s := JoinRing.initial) (cmds := three) (by decide), by decide, by decide, by decide⟩

/-- Stage 0 can still be read and returned *after* the first tail poll. The
correct sweep accepts once that EMPTY flips, with two generations retired. -/
theorem delayedReturnDrains : ∃ t,
    Observes ((List.range 2).map (after held.producer)) held t ∧ (t.slots 0).returned 0 = 2 := by
  let read : Cmd := ⟨0,.read 0⟩
  let give : Cmd := ⟨0,.give 0⟩
  let flip : Cmd := ⟨0,.release⟩
  let s₁ := JoinRing.advance held read
  let s₂ := JoinRing.advance s₁ give
  let t := JoinRing.advance s₂ flip
  have late : JoinRing.Run held [JoinRing.label held read, JoinRing.label s₁ give,
      JoinRing.label s₂ flip] t :=
    .step (by decide) (.step (by decide) (.step (by decide) (.stop t)))
  refine ⟨t, .poll (.stop _) (by simp [Stopped]) (by decide) (.poll late ?_ (by decide) (.done _)),rfl⟩
  simp [Stopped, JoinRing.label, Fanout.label, read, give, flip]

end Controls
end Warpdrive.RingTail
