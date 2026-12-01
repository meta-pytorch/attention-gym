import Warpdrive.MmaHandoff

/-! A discriminating finite execution of the four-turn GEMM profile. The producer
issues the other two stages without waiting for them to land. We delay only the last
K16's architectural reads. The return's enabledness depends on *the actual program*.
This is an interleaving of the model, not a measured GPU trace. -/
namespace Warpdrive.MmaHandoff.WrapReplay

private def retire (k : Nat) : List (Event 3) := [.read 0 k .a, .read 0 k .b, .finish 0 k]

def firstThree : List (Event 3) := List.replicate 15 .producer ++
  [.write 0 0, .write 0 1, .land 0 0, .land 0 1, .flip ⟨.full, 0⟩] ++
  List.replicate 6 .consumer ++ (List.range 3).flatMap retire

private def overwrite : List (Event 3) := [.arrive 0, .flip ⟨.empty, 0⟩] ++
  List.replicate 4 .producer ++ [.write 3 1]

def finishWrap (early : Bool) : List (Event 3) := (if early then [] else retire 3) ++ overwrite

/-- Require the actual two program operands, not just a pair of event indices. The
byte-level descriptor/box evidence is checked separately in the exported capture. -/
def sameB (p : Program 3) : Bool :=
  match p.cons 0 >>= (·.mmas[3]?), p.prod 3 >>= (·.copies[1]?) with
  | some u, some c => decide (c.operand = .b ∧ u.b = c.slab)
  | _, _ => false

/-- The old fourth B operand can be read now but has not yet been read. Will the
commit already signal? In the premature-return program the signal needs only three
completions; the last B read is still outstanding even *after* the refill writes B. -/
def Distinguishes (p : Program 3) (early : Bool) (held done : State 3) : Prop :=
  held.read 0 3 .b = false ∧ held.done 0 3 = false ∧ enabled .ptx p held (.read 0 3 .b) ∧
  decide (enabled .ptx p held (.arrive 0)) = early ∧ done.written 3 1 = true ∧
  done.arrived 0 = true ∧ done.read 0 3 .b = !early ∧ sameB p = true ∧
  decide (enabled .ptx p done (.read 0 3 .b)) = early

instance (p : Program 3) (e : Bool) (s t : State 3) : Decidable (Distinguishes p e s t) := by
  unfold Distinguishes; infer_instance

def observes (p : Program 3) (early : Bool) : Bool :=
  match replay .ptx p (initial p) firstThree with
  | none => false
  | some held => match replay .ptx p held (finishWrap early) with
    | none => false
    | some done => decide (Distinguishes p early held done)

theorem reached {p : Program 3} {early : Bool} (test : observes p early = true) :
    ∃ held done, Run .ptx p firstThree held ∧ Run .ptx p (firstThree ++ finishWrap early) done ∧
      Distinguishes p early held done := by
  unfold observes at test
  split at test <;> try contradiction
  next s hs =>
    split at test <;> try contradiction
    next u hu =>
      have pre : Run .ptx p firstThree s := by simpa using replay_sound .init hs
      exact ⟨s, u, pre, replay_sound pre hu, of_decide_eq_true test⟩

end Warpdrive.MmaHandoff.WrapReplay
