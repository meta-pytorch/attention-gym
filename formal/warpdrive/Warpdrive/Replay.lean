import Warpdrive.Admission

/-! Exercise the combined per-lane / per-element operational interface. This
is a regression run, not a substitute for the all-prefix theorem. Executable
booleans below implement the same guards used in Run, including all beat IDs. -/
namespace Warpdrive.Replay
open ProducerPoll (Action Tickets)

private def all (p : Fin n → Bool) := (List.finRange n).all p

private theorem all_iff {n} (p : Fin n → Bool) : all p = true ↔ ∀ i, p i = true := by
  simp only [all,List.all_eq_true]
  constructor
  · intro h i
    have ix : i.val < (List.finRange n).length := by simp
    have value : (List.finRange n)[i.val]'ix = i := List.getElem_finRange ix
    exact h i (value ▸ List.getElem_mem ix)
  · exact fun h i _ => h i

private def beamOK (n : Nat) (s : Beats.State) : Beats.Action → Bool
  | .beat cookie i => (s.copies cookie).any (fun bits => !bits i)
  | .complete cookie => (s.copies cookie).any all
  | .role op => decide (Device.enabled n (Beats.view ⟨0,0⟩ s) (.role op)) && match op with
      | .issue _ => (s.copies s.actors.fill.tile).isNone | _ => true
  | .full stage => decide (s.bars.full stage).ready
  | .empty stage => decide (s.bars.empty stage).ready | .stutter => true

private theorem beamOK_iff (n s a) : beamOK n s a = true ↔ Beats.enabled n s a := by
  cases a with
  | beat k i | complete k => cases eq : s.copies k <;> simp [beamOK, Beats.enabled, eq, all_iff]
  | role op =>
    cases op <;> simp only [beamOK, Beats.enabled, Bool.and_eq_true, decide_eq_true_eq, and_true, Option.isNone_iff_eq_none]
    all_goals rfl
  | _ => simp [beamOK, Beats.enabled]

private def permit (n : Nat) (s : Beats.State) (ts : Tickets) : Action → Bool
  | .poll l => !ts l && decide (Device.enabled n (Beats.view ⟨0,0⟩ s) (.role .acquire))
  | .join => all ts
  | .device (.role .acquire) => false
  | .device op => beamOK n s op

private theorem permit_iff (n s ts a) : permit n s ts a = true ↔ ProducerPoll.allowed false n s ts a := by
  cases a with
  | poll l => simp only [permit, ProducerPoll.allowed, Bool.false_eq_true, if_false, Bool.and_eq_true,
      Bool.not_eq_true', decide_eq_true_eq]; rfl
  | join => exact all_iff _
  | device op =>
    cases op with
    | role r => cases r <;> simp [permit, ProducerPoll.allowed, beamOK_iff]
    | _ => simp [permit, ProducerPoll.allowed, beamOK_iff]

-- The proof representation uses function updates. Periodically materialize
-- them for replay so a full tile does not build a 4096-deep closure chain.
private def compact (n : Nat) (s : Beats.State) : Beats.State :=
  let v := Vector.ofFn fun i : Fin n => (s.copies i.val).map Vector.ofFn
  {s with copies := fun k => if h : k < n then v[k].map (fun bits i => bits[i.val]) else s.copies k}

private theorem compact_eq (n : Nat) (s : Beats.State) : compact n s = s := by
  have eq : (compact n s).copies = s.copies := by
    funext k; by_cases h : k < n <;> cases live : s.copies k <;> simp [compact,h,live]
  cases s; exact congrArg (fun q => Beats.State.mk _ _ q) eq

private def next (n : Nat) (s : Beats.State) (a : Action) :=
  let t := Beats.advance s (ProducerPoll.project a)
  match a with | .device (.beat _ i) => if i.val % 64 = 0 then compact n t else t | _ => t

private theorem next_eq (n s a) : next n s a = Beats.advance s (ProducerPoll.project a) := by
  simp [next,compact_eq]; split <;> rfl

def replay (n : Nat) (s : Beats.State) (ts : Tickets) : List Action → Option Beats.State
  | [] => some s
  | a :: rest => if permit n s ts a then replay n (next n s a) (ProducerPoll.update ts a) rest else none

theorem sound {n s ts xs final} (ok : replay n s ts xs = some final) : ProducerPoll.Run false n s ts xs final := by
  induction xs generalizing s ts with
  | nil => simp [replay] at ok; subst final; exact .stop _ _
  | cons a rest ih =>
    simp only [replay] at ok; split at ok
    · rename_i allow; exact .step ((permit_iff ..).mp allow) (ih (by simpa only [next_eq] using ok))
    · contradiction

private def pollAll := (List.finRange 32).map Action.poll
private def produce : List Action := pollAll ++ [.join,.device (.role (.arm 0)),.device (.role (.issue 1))]
private def retire (n : Nat) :=
  let ops : List Beats.Action := (List.finRange 32).map (fun l => .role (.consume l)) ++
    [.role .first,.role .last] ++ (List.finRange 32).map (fun l => .role (.arrive l)) ++ [.empty (TmaPhase.slot n)]
  ops.map Action.device
private def fill (n : Nat) := (List.finRange 4096).reverse.map fun i => Action.device (.beat n i)
private def finish (n : Nat) := [Action.device (.complete n),.device (.full (TmaPhase.slot n))]

/-- Two outstanding copies, reverse tile and element order, all tickets, one
wrap. Reject a premature join, a premature copy completion, and a duplicated
beat; accepting only the positive path would not exercise the guards. -/
def regressions : Bool := Id.run do
  let program := produce ++ produce ++ fill 1 ++ finish 1 ++ fill 0 ++ finish 0 ++ retire 0 ++ retire 1 ++ produce ++ fill 2 ++ finish 2 ++ retire 2
  let run := replay 3 Beats.initial (fun _ => false)
  let some final := run program | return false
  return final.actors.fill.tile == 3 && (final.actors.use 0).tile == 3 &&
    (final.bars.empty 0).pending == 32 && (final.bars.empty 0).phase == 0 &&
    (run ((pollAll.drop 1) ++ [.join])).isNone &&
    (run (produce ++ [.device (.beat 0 4095),.device (.complete 0)])).isNone &&
    (run (produce ++ [.device (.beat 0 4095),.device (.beat 0 4095)])).isNone

-- Run via the native checker with --self-test; a full tile is too deep for Lean's interpreter with the simple functional transaction representation.

end Warpdrive.Replay
