import Warpdrive.GradeF.LocalDispatch

namespace Warpdrive.GradeF.Local
open RingFifo.PtxInt

private theorem exitProducer (v : Variant) (a : Args) (i : Thread) (s : File)
    (hs : prod s = producer v a a.n) :
    let r := block a i (parts v).choose s none
    visible r.actions = [] ∧ r.jump = some 19 := by
  have warp : s.w.r 2 = 0 := congrArg Prod.warp hs
  have ok : (prod s).valid = true := congrArg Prod.valid hs
  simp only [prod, Bool.and_eq_true] at ok
  have valid := ok.1.1.1.1.1.1.2
  cases v <;>
    simp (config := { decide := true }) only [parts, kernel, block, issue, File.alu, File.valid,
      set, Regs.writeP, exec, Arg.val, Effect.actions, Result.prepend, warp, valid, Bool.and_true,
      ↓reduceIte, and_true] <;> rfl

private theorem choose (v : Variant) (h : Fits a) (i : Thread) (s : File) (hs : input v s = initial a i) :
    let r := block a i (parts v).choose s (some 13)
    visible r.actions = [] ∧ if 32 ≤ i.val ∧ 0 < a.n then r.jump = none ∧ cons r.file = consumer a i 0
    else r.jump = some 19 := by
  have sign := positive h
  simp only [input, initial, Input.mk.injEq, Bool.and_eq_true] at hs
  obtain ⟨hb,hw,hn,ho,⟨⟨⟨h1,h2⟩,hr⟩,hd⟩⟩ := hs
  by_cases hp : i.val < 32
  case' pos => have hl : ¬32 ≤ i.val := by omega
  case' neg =>
    have hl : 32 ≤ i.val := by omega
    by_cases hz : a.n = 0
    case' neg => have hn' : 0 < a.n := by omega
  all_goals cases v
  all_goals
    simp (config := { decide := true }) only [↓reduceIte] at hn hr
    simp (config := { decide := true }) only [parts, kernel, block, issue, File.alu, File.word,
      File.valid, File.mark, set, Regs.writeP, Regs.write, exec, Arg.val, Effect.actions,
      Result.prepend, cons, *, ↓reduceIte, decide_false, decide_true, Bool.and_true, Bool.true_and,
      true_and, and_true, and_self, false_and] <;> first | exact ⟨rfl,rfl⟩ | rfl

private def rest (v : Variant) : List Chunk :=
  [.loop (parts v).prod 12, .straight (parts v).choose, .loop (parts v).cons 18, .straight [.label 19]]

private theorem splitScript (v : Variant) (a : Args) (i : Thread) :
    script (kernel v) a i = (enter v a i).actions ++ run a i (rest v) (enter v a i).file (enter v a i).jump := by
  rw [script, layout]
  simp only [run, enter, Result.prepend, List.append_assoc, rest]

private theorem body (v : Variant) (h : Fits a) (i : Thread) (r : Result) (d : Dispatch v a i r) :
    visible (run a i (rest v) r.file r.jump) = (List.range a.n).flatMap (turn v a i) := by
  have branch := d.2
  unfold rest
  split at branch
  · rename_i hp
    obtain ⟨hj,hs⟩ := branch
    obtain ⟨last,ops⟩ := producerLoop v h hp.1 hp.2 r.file hs
    obtain ⟨out,jump⟩ := exitProducer v a i _ last
    rw [hj, run, visAppend, ops, run, visAppend, out, jump, List.nil_append]
    exact List.append_nil _
  · rename_i hp
    obtain ⟨hj,hs⟩ := branch
    obtain ⟨out,go⟩ := choose v h i r.file hs
    rw [hj, run, run, visAppend, out, List.nil_append]
    split at go
    · rename_i hc
      obtain ⟨jump,start⟩ := go
      obtain ⟨_,ops⟩ := consumerLoop v h hc.1 hc.2 _ start
      rw [jump, run, visAppend, ops]
      exact List.append_nil _
    · rename_i hc
      have hz : a.n = 0 := by omega
      rw [go, hz]; rfl

end Warpdrive.GradeF.Local

namespace Warpdrive.GradeF
open Local

/-- Execute the decoded module on every lane, for every in-range trip count and
all elected leaders, including the separately compiled and edited controls. -/
theorem binding_all (v : Variant) (a : Args) (h : Fits a) (i : Thread) :
    visible (script (kernel v) a i) = plan v a i := by
  have d := dispatch v h i
  rw [splitScript, visAppend, d.1, body v h i _ d]; rfl

#print axioms binding_all

end Warpdrive.GradeF
