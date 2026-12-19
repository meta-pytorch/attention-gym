import Warpdrive.Phase.Execution
import Warpdrive.Phase.Plans
import Warpdrive.RingFifo.Controls

/-! Reachable executions and single-change rejection controls. None of these are
premises of `phaseContract`. The two barrier implementations differ only at (0,1). -/
namespace Warpdrive.Phase.Controls

private def isa (fresh : Bool) : IsaLaws := ⟨RingFifo.Controls.barrier fresh⟩

private def trips : List Item := [⟨1,true⟩, ⟨0,false⟩, ⟨1,false⟩, ⟨3,false⟩, ⟨1,true⟩]

/-- Four writes, three observed EMPTY generations and one final credit. A fresh
parity-one success cannot be counted as the missing fourth observation. -/
theorem gdn_wrap : ∃ s, Reachable (Gdn.plan trips) (isa true) s ∧ AtRetirement (Gdn.plan trips) s ∧
    s.completed = 4 ∧ Observed s 2 ∧ ¬ Observed s 3 := by
  obtain ⟨scope, cert⟩ := Gdn.certified trips
  have boot : Bootstrap (Gdn.plan trips) (isa true) := ⟨fun _ => rfl⟩
  obtain ⟨s, run, ret⟩ := retirement_reachable scope boot cert
  have safe := phaseContract _ _ scope boot cert s run
  refine ⟨s, run, ret, (safe.exit ret).1, ⟨0, ret.exit.1 (.pass 2 0) ⟨by decide, by decide⟩⟩, ?_⟩
  rintro ⟨w, mem⟩
  have late : w < 0 := ((run.inv scope cert).active _ mem).2
  omega

/-- Six SCALE publications over two stages, both wrap through parity zero again.
Neither stage uses the fresh convention. -/
theorem kda_wrap (j : Fin 2) : ∃ s, Reachable (Kda.plan trips j) (isa false) s ∧
    AtRetirement (Kda.plan trips j) s ∧ s.completed = 3 ∧ ∀ g, g < 3 → Observed s g := by
  obtain ⟨scope, cert⟩ := Kda.certified trips j
  have boot : Bootstrap (Kda.plan trips j) (isa false) := ⟨by simp [Kda.plan, Kda.scale]⟩
  obtain ⟨s, run, ret⟩ := retirement_reachable scope boot cert
  have phases : (Kda.plan trips j).phases = 3 := by
    change (6 + 1 - j.val) / 2 = 3
    omega
  refine ⟨s, run, ret, ((Kda.safe _ _ _ s run).exit ret).1.trans phases, ?_⟩
  intro g hg
  exact ⟨0, ret.exit.1 (.pass g 0) ⟨phases.symm ▸ hg, Nat.zero_lt_succ _⟩⟩

/-- Two deferred commits issued in order by one participant on the same join. -/
private def joined : Plan where
  depth := 1
  stage := 0
  phases := 1
  payers := 2
  waiters _ := 1
  async _ _ := true
  owner _ := ⟨0,0⟩
  prior
    | .issue 0 1 => [.issue 0 0]
    | _ => []

private theorem joined_certified : ScopeCompatible joined ∧ PlanWitness joined := by
  refine ⟨⟨fun _ _ _ _ => rfl, fun _ _ _ _ _ => .inl rfl, fun _ _ => .inl rfl⟩, ?_⟩
  have only (a b : Node) (live : joined.live b) (m : a ∈ joined.needs b) :
      a = .issue 0 0 ∧ b = .issue 0 1 := by
    cases b <;> simp [joined, Plan.live, Plan.needs] at live m ⊢
    split at m <;> simp_all
  refine {
    stage := by decide
    positive := by decide
    inputs := ?_
    dag := ?_
    parity := fun _ _ _ => rfl
    balance := fun _ _ => .inl (Nat.zero_lt_succ _)
    suffix := by simp [joined]
    lap := by simp [Plan.live, joined]
    lower := by simp [Plan.live, joined]
    first := by simp [joined] }
  · intro a b live m
    rw [(only _ _ live m).1]
    exact ⟨by decide, by decide⟩
  · let rank : Node → Nat := fun n => match n with | .issue _ i => i | _ => 2
    refine ⟨rank, ?_⟩
    intro a b live edge
    cases edge with
    | direct m =>
      obtain ⟨rfl, rfl⟩ := only _ _ live m
      exact Nat.zero_lt_succ _
    | join hi => exact hi

/-- Mutating the contract to require commit-order delivery fails in a certified plan.
The intervening failed attempt is a real retry, not an observation. -/
theorem commit_order_false : ScopeCompatible joined ∧ PlanWitness joined ∧
    ∃ s t, Reachable joined (isa false) s ∧ s.delivered = [(0,1)] ∧ s.completed = 0 ∧
    Pending joined s 0 0 ∧ Step joined (isa false) s s ∧ ¬ Observed s 0 ∧
    Reachable joined (isa false) t ∧ t.completed = 1 ∧ Observed t 0 := by
  have r : Reachable joined (isa false) {} := .init
  have a := r.step (.issue (g := 0) (i := 0) (by simp [Ready, Plan.live, Plan.needs, joined]))
  have b := a.step (.issue (g := 0) (i := 1) (by simp [Ready, Plan.live, Plan.needs, joined, State.mark]))
  have c := b.step (.deliver (g := 0) (i := 1) (by simp [Pending, Plan.live, joined, State.mark]))
  let mid : State := {done := [.issue 0 1, .issue 0 0], delivered := [(0,1)], paid := [1]}
  change Reachable joined (isa false) mid at c
  have pending : Pending joined mid 0 0 := by simp [Pending, Plan.live, joined, mid]
  have retry := Step.retry (isa := isa false) (g := 0) (w := 0) (s := mid) (p := joined)
    (by simp [Ready, Plan.live, Plan.needs, joined, mid]) (by intro h; cases h)
  have d := (c.step retry).step (.deliver pending)
  change Reachable joined (isa false) {mid with delivered := [(0,0),(0,1)], paid := [], completed := 1} at d
  have e := d.step (.pass (g := 0) (w := 0) (by simp [Ready, Plan.live, Plan.needs, joined, mid]) rfl)
  exact ⟨joined_certified.1, joined_certified.2, _, _, c, rfl, rfl, pending, retry,
    by simp [Observed, mid], e, rfl, ⟨0, List.mem_cons_self ..⟩⟩

/-- ODONE paid per chunk instead of per nonempty item. The second payment has no
matching item wait. The plan is otherwise a single item with no terminal credits. -/
private def odone (payments : Nat) : Plan where
  depth := 1
  stage := 0
  phases := payments
  payers := 1
  waiters g := if g = 0 then 1 else 0
  async _ _ := true
  owner n := ⟨0, match n with | .issue _ _ => 0 | _ => 1⟩
  prior _ := []

theorem chunk_odone_item_wait : ¬ PlanWitness (odone 2) := by
  intro cert
  have := cert.balance 1 (by decide)
  simp [odone] at this

/-- Replace the only inter-item cg2 wait with a parity flip. -/
theorem gdn_flip : ¬ PlanWitness { Gdn.empty 2 1 with waiters := fun _ => 0 } := by
  intro cert
  exact Nat.not_lt_zero _ (cert.lap 0 0 ⟨by decide, by decide⟩).1

/-- Keep *all* the waits but remove the gate on the next unseeded first release.
Even imposing local cg0 issue order cannot force cg2's wait to have run. -/
private def ungated : Plan :=
  { Gdn.empty 2 1 with
    prior := fun n => if n = Node.issue 1 0 then [.issue 0 0] else (Gdn.empty 2 1).prior n }

theorem unconditional_wait_without_return : ¬ PlanWitness ungated := by
  intro cert
  obtain ⟨rank, dag⟩ := cert.dag
  have later := dag (.issue 0 0) (.pass 0 0) ⟨by decide, by decide⟩ (.join (by decide))
  have before (n : Node) (live : ungated.live n) (path : Path ungated (.pass 0 0) n) :
      rank (.pass 0 0) < rank n := by
    induction path with
    | one e => exact dag _ _ live e
    | more _ e ih =>
      apply Nat.lt_trans (ih _) (dag _ _ live e)
      cases e with
      | direct m => exact cert.inputs _ _ live m
      | join hi => exact ⟨live.1, hi⟩
  have path := (cert.lap 0 0 ⟨by decide, by decide⟩).2 0 (by decide)
  cases path with
  | one e => cases e with | direct m => simp [Plan.needs, ungated] at m
  | more prev e =>
    cases e with
    | direct m =>
      have eq := List.mem_singleton.mp (show _ ∈ [Node.issue 0 0] from m)
      subst eq
      exact Nat.lt_asymm later (before _ ⟨by decide, by decide⟩ prev)

/-- A release on a zero-write item (unseeded n=1) needs a nonexistent FULL wait. -/
theorem release_without_acquire : ¬ PlanWitness { Gdn.empty 0 1 with phases := 1 } := by
  intro cert
  have bad := cert.inputs (.receive ⟨0,0,0,0⟩) (.issue 0 0) ⟨by decide, by decide⟩ (by decide)
  simp [Plan.live, Gdn.empty] at bad

/-- Put the first-chunk wait back under the seed guard, keeping the capture waits. -/
private def skipped (xs : List Item) : Plan :=
  let waits := stream Item.chunks (fun b x => if x.seeded then kdaSites b x else (kdaSites b x).drop 1) 0 xs
  { Kda.plan xs 0 with waiters := fun g => if 2*g ∈ waits then 128 else 0 }

theorem unseeded_scale_skip :
    ¬ PlanWitness (skipped [⟨3,false⟩]) ∧
    ¬ PlanWitness (skipped [⟨1,false⟩, ⟨1,false⟩, ⟨1,false⟩]) := by
  constructor <;> intro cert <;> exact Nat.not_lt_zero _ (cert.lap 0 0 ⟨by decide, by decide⟩).1

/-- Resetting the base before the second live item changes stage-zero parity at n=2. -/
theorem per_item_reset : ¬ PlanWitness
    { Kda.plan [⟨2,false⟩, ⟨0,true⟩, ⟨1,false⟩] 0 with operand := fun _ _ => 0 } := by
  intro cert
  have bad : 0 = 1 := cert.parity 1 0 ⟨by decide, by decide⟩
  contradiction

theorem wrong_shift : ¬ PlanWitness
    { Kda.scale 0 2 1 with operand := fun g _ => (2*g / 4) % 2 } := by
  intro cert
  have bad : 0 = 1 := cert.parity 1 0 ⟨by decide, by decide⟩
  contradiction

/-- Moving the second probe to an independent owner removes the entry bound, even
though the second phase's own join still precedes its intended success. -/
theorem early_probe : ¬ PlanWitness { Kda.scale 0 2 1 with
    prior := fun n => if n = Node.pass 1 0 then [] else (Kda.scale 0 2 1).prior n } := by
  intro cert
  obtain ⟨_, _, _, need, _⟩ := cert.lower 0 0 ⟨by decide, by decide⟩
  exact List.not_mem_nil need

/-- Delete a single NBDY contribution without changing the MMA wait. At width one
this removes NBDY entirely; at width two one member of the join remains. -/
private def missingNbdy (width : Nat) : Plan :=
  let p := Kda.scale 0 2 width
  { p with hops := p.hops.erase ⟨0,0,0,0⟩ }

theorem missing_nbdy_or_joined_payer :
    ¬ PlanWitness (missingNbdy 1) ∧ ¬ PlanWitness (missingNbdy 2) := by
  constructor <;> intro cert <;>
    have bad := cert.inputs (.receive ⟨0,0,0,0⟩) (.send ⟨1,0,0,0⟩)
      (by unfold Plan.live; decide) (by decide) <;>
    exact absurd bad (by unfold Plan.live; decide)

private def remote (release : Scope) : Plan :=
  { odone 1 with
    hops := [⟨0,0,0,0⟩]
    owner := fun n => ⟨if n = Node.send ⟨0,0,0,0⟩ then 1 else 0, 0⟩
    release := fun _ => release
    acquire := fun _ => .cluster }

theorem weak_remote_scope : ScopeCompatible (remote .cluster) ∧ ¬ ScopeCompatible (remote .cta) := by
  refine ⟨⟨?_, ?_, fun _ _ => .inr ⟨rfl, rfl⟩⟩, ?_⟩
  · simp [remote, odone]
  · intro g i w _ _
    exact .inl rfl
  · intro scope
    have bad := scope.handoff ⟨0,0,0,0⟩ (List.mem_cons_self ..)
    simp [remote] at bad

theorem item_end_not_exit : ¬ PlanWitness { Gdn.empty 2 1 with terminal := fun _ => True } := by
  intro cert
  have bad : 1 = 2 := cert.suffix 0 (by decide) trivial
  contradiction

/-- A trailing deferred payment at role completion is *not* retirement evidence. -/
private def terminalCommit : Plan :=
  { joined with payers := 1, waiters := fun _ => 0, terminal := fun _ => True }

theorem pending_terminal_commit : ∃ s, Reachable terminalCommit (isa false) s ∧
    AtExit terminalCommit s ∧ ¬ AtRetirement terminalCommit s ∧ ¬ TerminalSafe terminalCommit s := by
  have r : Reachable terminalCommit (isa false) {} := .init
  have a := r.step (.issue (g := 0) (i := 0) (by simp [Ready, Plan.live, Plan.needs, terminalCommit, joined]))
  refine ⟨_, a, ⟨?_, fun _ _ _ => rfl⟩, ?_, ?_⟩
  · intro n live
    cases n <;> simp [Plan.live, terminalCommit, joined, State.mark] at live ⊢
    omega
  · intro ret
    exact ret.noPendingCommit 0 0 rfl (by simp [Pending, Plan.live, terminalCommit, joined, State.mark])
  · simp [TerminalSafe, State.mark, terminalCommit, joined]

theorem fresh_premise_needed : ¬ Bootstrap (Gdn.empty 1 1) (isa false) := by
  intro boot
  have bad : false = true := boot.fresh (by decide)
  contradiction

end Warpdrive.Phase.Controls
