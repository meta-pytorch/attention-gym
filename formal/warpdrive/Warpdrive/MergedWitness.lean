import Warpdrive.JoinedReturn

/-! A common (not separately manufactured) occurrence stream for an outer
ring and one warp's elected return. Moving just the non-elected reader's fence
to a different generation leaves the coarse ring exactly unchanged. -/
namespace Warpdrive.JoinedReturn.Sample
open WarpReturn (Lane)

private def plan : WarpReturn.Plan 1 := ⟨fun _ l => if l = 1 then 1 else 0,true⟩
private def openStage : List (Mark 1) :=
  [.control ⟨.take,0⟩,.control ⟨.issue,0⟩,.control ⟨.write,0⟩,.control ⟨.publish,0⟩,.control ⟨.acquire 0,0⟩]

def trace (fenceGen : Nat) : List (Mark 1) := openStage ++ [.lane 0 (.read 0 1 0)] ++
  (List.finRange 32).flatMap (fun l => [Mark.lane 0 (.done 0 l)] ++
    (if l = 1 then [.lane fenceGen (.fence 0 l)] else []) ++ [.lane 0 (.enter 0 l WarpReturn.fullMask)]) ++
  [.lane 0 (.sync 0),.lane 0 (.arrive 0 0),.control ⟨.release,0⟩,.control ⟨.take,1⟩,.control ⟨.issue,1⟩]

private instance (m : Mark 1) : Decidable m.valid := by
  cases m with
  | control e => obtain ⟨op,_⟩ := e; cases op <;> unfold Mark.valid <;> infer_instance
  | lane _ e => cases e <;> unfold Mark.valid roleOnly <;> infer_instance

private instance (s : Fanout.State (Fin 1)) (a : Fanout.Action (Fin 1)) : Decidable (Fanout.enabled (fun _ => True) s a) := by
  cases a <;> unfold Fanout.enabled <;> infer_instance

private def runFrom (s : Fanout.State (Fin 1)) : List (Fanout.Event (Fin 1)) → Option (Fanout.State (Fin 1))
  | [] => some s
  | e :: es => if Fanout.enabled (fun _ => True) s e.op ∧ e = Fanout.label s e.op then
      runFrom (Fanout.advance s e.op) es else none

private theorem sound {s es t} (h : runFrom s es = some t) : Fanout.Joined s es t := by
  induction es generalizing s with
  | nil => simp [runFrom] at h; subst t; exact .stop _
  | cons e es ih =>
    simp only [runFrom] at h; split at h
    · rename_i ok; have next := Fanout.Run.step ok.1 (ih h); simpa only [← ok.2] using next
    · contradiction

set_option maxRecDepth 4096 in
private theorem good : WarpReturn.Run plan ((trace 0).filterMap (Mark.body 0)) := by decide +kernel

set_option maxRecDepth 4096 in
theorem reached : ∃ pre elected post, trace 0 = pre ++ .lane 0 (.arrive 0 elected) :: post ∧
    Mark.lane 0 (.read 0 1 0) ∈ pre ∧ Mark.lane 0 (.fence 0 1) ∈ pre ∧
    [Fanout.Event.mk .release 0,⟨.take,1⟩,⟨.issue,1⟩].Sublist (post.filterMap Mark.outer) := by
  let es := (trace 0).filterMap Mark.outer
  have ok : (runFrom Fanout.initial es).any (fun s => s.written == 1 && decide (s.written < s.issued)) = true := by decide
  cases eq : runFrom Fanout.initial es with
  | none => simp [eq] at ok
  | some s =>
    simp [eq] at ok
    exact mergedReadReturn (by decide) (sound eq) ok.2 (by omega) good rfl 0 1 0 (by decide)

set_option maxRecDepth 4096 in
theorem mislabeledFence : (trace 1).filterMap Mark.outer = (trace 0).filterMap Mark.outer ∧
    ¬ WarpReturn.Run plan ((trace 1).filterMap (Mark.body 0)) := by decide +kernel

end Warpdrive.JoinedReturn.Sample
