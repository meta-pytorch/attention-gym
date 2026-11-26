import Warpdrive.FullTransactions
import Warpdrive.CountRing

/-! The default AB ring of JointGemm in test_warpdrive_per_role.py: three
physical stages, one MMA completion and 4 × 32 CUDA thread arrivals per EMPTY.
Offsets are relative to the CTA's shared base and apply to the pinned artifact
in ../JoinedEvidence.md. The relation between every dynamic issued access and
these operands is not inferred by the static site check. -/
namespace Warpdrive.JointGemm

/-- The MMA completion is a different kind of participant, not CUDA lane 128. -/
abbrev Member := Option (Fin 128)
abbrev Stage := Fin 3

def binding : JoinCounter.Binding Member := (JoinCounter.Binding.lanes 128).withCompletion

@[simp] theorem expectedTickets : binding.members.length = 129 := by
  simp [binding,JoinCounter.Binding.lanes,JoinCounter.Binding.withCompletion]

inductive Operand where | a | b deriving DecidableEq

def Operand.layout : Operand → StageLayout
  | .a => ⟨1024,16384,16384⟩
  | .b => ⟨50176,8192,8192⟩

/-- Distinct operands' root intervals do not intersect; for the same operand,
only the same stage can conflict. Shared base + 50176 is B's *first* byte. -/
theorem sameStorage {x y : Operand} {j k : Stage} {byte}
    (a : x.layout.contains j.val byte) (b : y.layout.contains k.val byte) : x = y ∧ j = k := by
  have := j.isLt; have := k.isLt
  cases x <;> cases y <;> simp_all [Operand.layout,StageLayout.contains,Fin.ext_iff] <;> omega

/-- Array A accounts for 16,384 bytes, B for 8,192. Only *matching, unique*
per-transfer completions make equality at 24,576 a publication witness. -/
theorem readyForBoth {armed tx todo live}
    (p : FullTransactions.Phase FullTransactions.JointGemm.bytes [.a,.b] 24576 armed tx todo live) :
    (armed = true ∧ tx = 0) ↔ (armed = true ∧ todo = [] ∧ live = []) :=
  FullTransactions.ready_iff p (fun x => by cases x <;> decide) rfl

/-- One theorem for the mixed reader side. Apply per pair of *executed*,
overlapping AB payload effects. The consumer-to-signal bridge differs for
MMA and ordinary CUDA readers, even though the join/control proof does not. -/
theorem abHandoff {pre mid : List (JoinRing.Event Member 3)} {s t}
    {u v : JoinRing.Command Member 3} {x y : Operand} {byte}
    {remaining : Stage → Nat} (run : CountRing.Run binding (fun _ => 129) JoinRing.initial pre remaining s)
    (first : CountRing.enabled remaining s u) {after : Stage → Nat}
    (steps : CountRing.Run binding (CountRing.tick binding.members.length remaining u) (JoinRing.advance s u) mid after t)
    (last : CountRing.enabled after t v)
    (hazard : Fanout.Hazard u.op v.op)
    (effectU : x.layout.contains u.stage.val byte) (effectV : y.layout.contains v.stage.val byte) :
    x = y ∧ u.stage = v.stage ∧ Fanout.Evidence (JoinRing.stageTrace u.stage mid)
      (JoinRing.label s u).event (JoinRing.label t v).event := by
  obtain ⟨rfl,_⟩ := sameStorage effectU effectV
  have preRun : CountRing.Run binding (fun _ => binding.members.length) JoinRing.initial pre remaining s := by
    simpa using run
  obtain ⟨prefixRun,atFirst⟩ := preRun.project
  obtain ⟨suffixRun,atLast⟩ := steps.refines (atFirst.step first)
  exact ⟨rfl,JoinRing.sharedCell prefixRun (atFirst.allow first) suffixRun (atLast.allow last) hazard x.layout
    (by cases x <;> decide) effectU effectV⟩

/-- Replay controls below are models, not GPU executions. -/
private instance counterGuard {n : Nat} (counts : Fin n → Bool) (s : Fanout.State (Fin n))
    (op : Fanout.Action (Fin n)) : Decidable (Fanout.enabled (fun r => counts r = true) s op) := by
  cases op <;> unfold Fanout.enabled <;> infer_instance

private def replay {n} (counts : Fin n → Bool) (s : Fanout.State (Fin n)) :
    List (Fanout.Action (Fin n)) → Option (Fanout.State (Fin n))
  | [] => some s
  | op :: xs => if Fanout.enabled (fun r => counts r = true) s op then
      replay counts (Fanout.advance s op) xs else none

private theorem replaySound {n counts} {s t : Fanout.State (Fin n)} {xs} (h : replay counts s xs = some t) :
    ∃ es, Fanout.Run (fun r => counts r = true) s es t ∧ es.map (·.op) = xs := by
  induction xs generalizing s with
  | nil => simp [replay] at h; subst t; exact ⟨[],.stop _,rfl⟩
  | cons op xs ih =>
    simp only [replay] at h; split at h
    · rename_i allowed; obtain ⟨es,run,acts⟩ := ih h
      exact ⟨Fanout.label s op :: es,.step allowed run,by simp [Fanout.label,acts]⟩
    · contradiction

private def fill {n} : List (Fanout.Action (Fin n)) := [.take,.issue,.write,.publish]

/-- The slow member has acquired the stage but has not performed its load
when the fast member reads and returns. A count excluding the slow member
admits a refill and the late stale read; the real join refuses that schedule. -/
def slow : List (Fanout.Action (Fin 2)) := fill ++ [.acquire 0,.acquire 1,.read 0,.give 0,
  .release,.take,.issue,.write,.read 1]

theorem shortJoinWitness : ∃ es t, Fanout.Run (fun r : Fin 2 => decide (r = 0) = true)
    Fanout.initial es t ∧ es.map (·.op) = slow ∧ t.written = 2 ∧ t.returned 1 = 0 := by
  let t := slow.foldl Fanout.advance Fanout.initial
  have accepted : replay (fun r => decide (r = 0)) Fanout.initial slow = some t := rfl
  obtain ⟨es,run,eq⟩ := replaySound accepted
  exact ⟨es,t,run,eq,rfl,rfl⟩

example : (replay (fun _ => true) Fanout.initial slow).isNone := by decide

/-- Same fault at the actual ticket cardinality: 128 contributions leave
one outstanding. Models a count override being satisfied *without* the slow
129th ticket, not an actual execution of faulty PTX. -/
def lastLane : Fin 129 := 128
private def lateLane := (fill : List (Fanout.Action (Fin 129))) ++ [.acquire lastLane] ++
  (List.finRange 128).flatMap (fun i => [Fanout.Action.acquire i.castSucc,.give i.castSucc]) ++
  [.release,.take,.issue,.write,.read lastLane]

-- Exercise the larger control with the executable checker. The general
-- invariant and the explicit two-member counterexample above are Lean proofs.
#guard (replay (fun _ => true) Fanout.initial lateLane).isNone
#guard (replay (fun r => decide (r ≠ lastLane)) Fanout.initial lateLane).isSome

end Warpdrive.JointGemm
