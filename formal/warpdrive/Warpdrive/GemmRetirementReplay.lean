import Warpdrive.GemmRetirement

/-! Concrete counted replay for the six-stage `PersistentGemm.ab` channel in
`Cluster(4, 2, pair=True)`. Producer rank 1 multicasts B to rank 3; group 1
(leader rank 2) reads there and is the last to return stage 0 on lap two. -/
namespace Warpdrive.GemmRetirement.Replay
open ClusterTargets (Grid Group)

def grid : Grid := ⟨true, 2, 2⟩
def host : Plan := ⟨[63, 207, 243, 252], List.replicate 8 (List.replicate 6 3), true⟩

theorem agrees : host = expected grid 6 := by decide

abbrev producer : Fin grid.size := ⟨1, by decide⟩
abbrev destination : Fin grid.size := ⟨3, by decide⟩
abbrev groupB : Group grid := ⟨1, by decide⟩

private theorem copyB : (grid.copyMask .m producer.val).testBit destination.val = true := by decide
private theorem mmaB : destination.val / grid.width = groupB.val := by decide

def readerB : Reader host producer := ⟨groupB, readerFor agrees copyB mmaB⟩

private abbrev Stage := Fin 6
private abbrev Cmd := JoinRing.Command (Reader host producer) 6
private abbrev Pending := Stage → Nat
private abbrev State := JoinRing.State (Reader host producer) 6
private abbrev binding := host.binding producer

private instance (p : Pending) (s : State) (c : Cmd) : Decidable (CountRing.enabled p s c) := by
  obtain ⟨j, op⟩ := c
  cases op <;> simp only [CountRing.enabled, JoinCounter.enabled, Fanout.enabled] <;> infer_instance

private def next (x : Pending × State) (c : Cmd) :=
  (CountRing.tick binding.members.length x.1 c, JoinRing.advance x.2 c)

private def allowed (x : Pending × State) : List Cmd → Bool
  | [] => true
  | c :: cs => decide (CountRing.enabled x.1 x.2 c) && allowed (next x c) cs

private theorem runOf {x cs} (ok : allowed x cs = true) :
    ∃ es, CountRing.Run binding x.1 x.2 es (cs.foldl next x).1 (cs.foldl next x).2 := by
  induction cs generalizing x with
  | nil => exact ⟨[], .stop _ _⟩
  | cons c cs ih =>
    obtain ⟨step, rest⟩ := Bool.and_eq_true_iff.mp ok
    obtain ⟨es, run⟩ := ih rest
    exact ⟨_, .step (of_decide_eq_true step) run⟩

private def fill (j : Stage) : List Cmd := [⟨j,.take⟩, ⟨j,.issue⟩, ⟨j,.write⟩, ⟨j,.publish⟩]
private def use (j : Stage) (r : Reader host producer) : List Cmd :=
  [⟨j,.acquire r⟩, ⟨j,.read r⟩, ⟨j,.give r⟩]

private def body :=
  let stages := List.finRange 6
  stages.flatMap fill ++ stages.flatMap (fun j => binding.members.flatMap (use j) ++ [⟨j,.release⟩]) ++
    fill 0 ++ [⟨0,.acquire readerB⟩] ++ (binding.members.filter (· != readerB)).flatMap (use 0)

private def start : Pending × State := (host.count producer, JoinRing.initial)
private def held := body.foldl next start
private def readB : Cmd := ⟨0,.read readerB⟩
private def giveB : Cmd := ⟨0,.give readerB⟩
private def release : Cmd := ⟨0,.release⟩
private def paid := next (next held readB) giveB
private def final := next paid release

private theorem prefixRun : ∃ es, CountRing.Run binding start.1 start.2 es held.1 held.2 :=
  runOf (x := start) (cs := body) (by decide)

private theorem sweep : Sweep binding ((List.range 6).map (RingTail.after held.2.producer))
    held.1 held.2 final.2 := by
  -- Stages 1–5 are free. Stage 0 is polled last, after its delayed read and return.
  iterate 5 apply Sweep.poll (.stop _ _) (by simp [RingTail.Stopped]) (by decide)
  let late := [JoinRing.label held.2 readB, JoinRing.label (next held readB).2 giveB,
    JoinRing.label paid.2 release]
  have finish : CountRing.Run binding held.1 held.2 late final.1 final.2 :=
    .step (by decide) (.step (by decide) (.step (by decide) (.stop _ _)))
  exact .poll finish (by simp [RingTail.Stopped, late, JoinRing.label, Fanout.label, readB, giveB, release])
    (by decide) (.done _ _)

/-- A reached state, not a conditional trace: every slot has already been used,
so none of the six tail polls needs virgin EMPTY credit. The held B reader
blocks the numeric release on reused stage 0; the completed sweep retires
both generations for that very group. -/
theorem delayedReturnRetires : ∃ es remain s t,
    CountRing.Run (host.binding producer) (host.count producer) (JoinRing.initial (d := 6)) es remain s ∧
    (∀ j, 0 < (s.slots j).taken) ∧ s.producer.tile = 7 ∧ remain 0 = 1 ∧
    ¬ CountRing.enabled remain s ⟨0,.release⟩ ∧
    (s.slots 0).returned readerB < (s.slots 0).acquired readerB ∧
    (s.slots 0).released % 2 = RingTail.operand (RingTail.after s.producer 5) ∧
    Sweep (host.binding producer) ((List.range 6).map (RingTail.after s.producer)) remain s t ∧
    (t.slots 0).returned readerB = 2 := by
  obtain ⟨es, run⟩ := prefixRun
  have retired := returnedForCopy agrees copyB mmaB run sweep 0
  exact ⟨es, held.1, held.2, final.2, run, by decide, by decide, by decide, by decide, by decide,
    by decide, sweep, retired.trans (by decide)⟩

end Warpdrive.GemmRetirement.Replay
