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
  have safe := phaseContract _ _ scope cert s run
  refine ⟨s, run, ret, safe.exit ret, ⟨0, ret.exit.1 (.pass 2 0) ⟨by decide, by decide⟩⟩, ?_⟩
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
  refine ⟨s, run, ret, Eq.trans ((phaseContract _ _ scope cert s run).exit ret) phases, ?_⟩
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
  refine ⟨⟨fun _ _ _ _ => rfl, fun _ _ => .inl rfl⟩, ?_⟩
  have only (a b : Node) (live : joined.live b) (m : a ∈ joined.needs b) :
      a = .issue 0 0 ∧ b = .issue 0 1 := by
    cases b <;> simp [joined, Plan.live, Plan.needs] at live m ⊢
    split at m <;> simp_all
  refine {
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

/-- Stronger than an unfinished prefix: no execution from `init` can even exit. -/
def CannotExit (p : Plan) (law : IsaLaws) := ∀ s, Reachable p law s → ¬ AtExit p s

/-- Removing a node without rewiring its enforced successor permanently blocks exit.
No scope or plan certificate is assumed. -/
private theorem dangling {p : Plan} {a b : Node} (dead : ¬ p.live a) (live : p.live b)
    (need : a ∈ p.needs b) (enforced : Enforced p a b) (law : IsaLaws) :
    CannotExit p law ∧ ¬ PlanWitness p := by
  refine ⟨?_, fun cert => dead (cert.inputs _ _ live need)⟩
  intro s run exit
  suffices a ∉ s.done ∧ b ∉ s.done from this.2 (exit.1 _ live)
  clear exit
  have mark {t n} (ih : a ∉ t.done ∧ b ∉ t.done) (r : Ready p t n) :
      a ∉ (t.mark n).done ∧ b ∉ (t.mark n).done := by
    have na : a ≠ n := by rintro rfl; exact dead r.1
    have nb : b ≠ n := by rintro rfl; exact ih.1 (r.2.2 _ need enforced)
    simp [State.mark, na, nb, ih]
  induction run with
  | init => simp
  | step _ st ih =>
    cases st with
    | retry => exact ih
    | deliver => unfold land; dsimp only; split <;> exact ih
    | issue r | send r | receive r | fresh r _ | pass r _ => exact mark ih r

/-- A ready second issue before even one completion, with no generation-zero pass. -/
def LapHole (p : Plan) := ∃ s, Reachable p (isa true) s ∧ Ready p s (.issue 1 0) ∧
  s.completed = 0 ∧ ¬ Observed s 0 ∧ ¬ Safe p (isa true) s

private theorem hole {p : Plan} {s : State} (run : Reachable p (isa true) s)
    (ready : Ready p s (.issue 1 0)) (zero : s.completed = 0) (missing : ¬ Observed s 0) : LapHole p :=
  ⟨s, run, ready, zero, missing, fun safe => missing (safe.reuse 0 0 ready).2.1⟩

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

theorem chunk_odone_item_wait : LapHole (odone 2) ∧ ¬ PlanWitness (odone 2) := by
  have r : Reachable (odone 2) (isa true) {} := .init
  have a := r.step (.issue (g := 0) (i := 0) (by simp [Ready, Plan.live, Plan.needs, odone]))
  refine ⟨hole a (by simp [Ready, Plan.live, Plan.needs, odone, State.mark]) rfl
    (by simp [Observed, State.mark]), ?_⟩
  intro cert
  have := cert.balance 1 (by decide)
  simp [odone] at this

/-- Deleting the inter-item cg2 wait while retaining its outgoing edge blocks FULL. -/
private def flipped := { Gdn.empty 2 1 with waiters := fun _ => 0 }

theorem gdn_flip (law : IsaLaws) : CannotExit flipped law ∧ ¬ PlanWitness flipped :=
  dangling (a := .pass 0 0) (b := .send ⟨0,1,0,0⟩) (by simp [Plan.live, flipped])
    (by unfold Plan.live; decide) (by decide) (.inl rfl) law

/-- Keep *all* the waits but remove the gate on the next unseeded first release.
Even imposing local cg0 issue order cannot force cg2's wait to have run. -/
private def ungated : Plan :=
  { Gdn.empty 2 1 with
    prior := fun n => if n = Node.issue 1 0 then [.issue 0 0] else (Gdn.empty 2 1).prior n }

theorem ungated_scope : ScopeCompatible ungated := by
  refine ⟨?_, fun _ _ => .inl rfl⟩
  intro a b live m
  by_cases h : b = Node.issue 1 0
  · subst b
    simp [ungated] at m
    subst a
    rfl
  · exact (Gdn.scope 2 1).localOrder _ _ live (by simpa [ungated, h] using m)

theorem lap_hole_observable : LapHole ungated := by
  have r : Reachable ungated (isa true) {} := .init
  have a := r.step (.fresh (w := 0) (by simp [Ready, Plan.live, Plan.needs, ungated, Gdn.empty]) rfl)
  have b := a.step (.send (h := ⟨0,0,0,0⟩) (by simp [Ready, Plan.live, Plan.needs, ungated, Gdn.empty, State.mark]))
  have c := b.step (.receive (h := ⟨0,0,0,0⟩) (by simp [Ready, Plan.live, Plan.needs, ungated, Gdn.empty, State.mark]))
  have d := c.step (.issue (g := 0) (i := 0) (by simp [Ready, Plan.live, Plan.needs, ungated, Gdn.empty, State.mark]))
  exact hole d (by simp [Ready, Plan.live, Plan.needs, ungated, Gdn.empty, State.mark]) rfl (by simp [Observed, State.mark])

theorem unconditional_wait_without_return : LapHole ungated ∧ ¬ PlanWitness ungated := by
  refine ⟨lap_hole_observable, ?_⟩
  obtain ⟨s, run, _, _, _, bad⟩ := lap_hole_observable
  exact fun cert => bad (phaseContract _ _ ungated_scope cert s run)

/-- A release on a zero-write item (unseeded n=1) needs a nonexistent FULL wait. -/
private def extraRelease := { Gdn.empty 0 1 with phases := 1 }

theorem release_without_acquire (law : IsaLaws) : CannotExit extraRelease law ∧ ¬ PlanWitness extraRelease :=
  dangling (a := .receive ⟨0,0,0,0⟩) (b := .issue 0 0) (by unfold Plan.live; decide)
    ⟨by decide, by decide⟩ (by decide) (.inl rfl) law

/-- Put the first-chunk wait back under the seed guard, keeping the capture waits. -/
private def skipped (xs : List Item) : Plan :=
  let waits := stream Item.chunks (fun b x => if x.seeded then kdaSites b x else (kdaSites b x).drop 1) 0 xs
  { Kda.plan xs 0 with waiters := fun g => if 2*g ∈ waits then 128 else 0 }

theorem unseeded_scale_skip (law : IsaLaws) :
    (CannotExit (skipped [⟨3,false⟩]) law ∧ ¬ PlanWitness (skipped [⟨3,false⟩])) ∧
    (CannotExit (skipped [⟨1,false⟩, ⟨1,false⟩, ⟨1,false⟩]) law ∧
      ¬ PlanWitness (skipped [⟨1,false⟩, ⟨1,false⟩, ⟨1,false⟩])) := by
  constructor <;> apply dangling (a := .pass 0 0) (b := .send ⟨0,0,0,0⟩) <;>
    first | exact .inl rfl | unfold Plan.live; decide | decide

/-- A premature success, not just an operand mismatch. -/
def FalsePass (p : Plan) (count : Nat) := ∃ s, Reachable p (isa true) s ∧ s.completed = count ∧
  Ready p s (.pass 1 0) ∧ Step p (isa true) s (s.mark (.pass 1 0)) ∧ ¬ Safe p (isa true) s

private theorem falsePass {p : Plan} {s : State} (run : Reachable p (isa true) s)
    (ready : Ready p s (.pass 1 0)) (early : s.completed < 2)
    (ok : (isa true).barrier.passes s.completed (p.operand 1 0)) : FalsePass p s.completed :=
  ⟨s, run, rfl, ready, .pass ready ok, fun safe => Nat.ne_of_lt early ((safe.probe _ _ ready).2.mp ok)⟩

/-- Replay the entire one-generation schedule in a two-generation mutant. This
keeps the actual 128 lanes in the reset test instead of scaling the join down. -/
private theorem parityHole (width : Nat) (pos : 0 < width) (bit : Nat → Nat → Nat)
    (first : ∀ w, bit 0 w = 0) (second : bit 1 0 = 0) :
    let q := { Kda.scale 0 2 width with operand := bit }
    FalsePass q 1 ∧ ¬ PlanWitness q := by
  let p := Kda.scale 0 1 width
  let q := { Kda.scale 0 2 width with operand := bit }
  have scope := Kda.scope 0 1 width
  have cert := Kda.witness 0 1 width (by decide) pos
  have live {n : Node} (h : p.live n) : q.live n := by
    cases n <;> simp [Plan.live, p, q, Kda.scale] at h ⊢ <;> omega
  have ready {n : Node} {s : State} (r : Ready p s n) : Ready q s n := ⟨live r.1, r.2⟩
  have replay {s : State} (run : Reachable p (isa true) s) : Reachable q (isa true) s := by
    induction run with
    | init => exact .init
    | step _ st ih =>
      cases st with
      | issue r => exact ih.step (.issue (ready r))
      | send r => exact ih.step (.send (ready r))
      | receive r => exact ih.step (.receive (ready r))
      | fresh r ok => exact ih.step (.fresh (ready r) ok)
      | retry => exact ih
      | deliver pending => exact ih.step (.deliver ⟨live pending.1, pending.2⟩)
      | @pass g w r ok =>
        have eq : g = 0 := Nat.eq_zero_of_le_zero (Nat.le_of_lt_succ r.1.1)
        subst g
        apply ih.step (.pass (ready r) ?_)
        rw [show q.operand 0 w = 0 from first w]
        exact ok
  obtain ⟨s, run, ret⟩ := retirement_reachable (isa := isa true) scope ⟨fun _ => rfl⟩ cert
  have count : s.completed = 1 := (phaseContract _ _ scope cert s run).exit ret
  have r : Ready q s (.pass 1 0) := by
    refine ⟨⟨Nat.lt_succ_self 1, pos⟩, fun m => ?_, ?_⟩
    · exact Nat.lt_irrefl 1 ((run.inv scope cert).active _ m).1
    · intro a need _
      have eq : a = .pass 0 0 := List.mem_singleton.mp need
      exact eq.symm ▸ ret.exit.1 (.pass 0 0) ⟨Nat.lt_succ_self 0, pos⟩
  have ok : (isa true).barrier.passes s.completed (q.operand 1 0) := by
    rw [count, show q.operand 1 0 = 0 from second]; rfl
  refine ⟨count ▸ falsePass (replay run) r (by omega) ok, ?_⟩
  intro witness
  have bad : bit 1 0 = 1 := witness.parity 1 0 r.1
  omega

/-- Resetting the base before the second live item changes stage-zero parity at n=2. -/
private def reset := { Kda.plan [⟨2,false⟩, ⟨0,true⟩, ⟨1,false⟩] 0 with operand := fun _ _ => 0 }

theorem per_item_reset : FalsePass reset 1 ∧ ¬ PlanWitness reset :=
  parityHole 128 (by decide) (fun _ _ => 0) (fun _ => rfl) rfl

private def shifted := { Kda.scale 0 2 1 with operand := fun g _ => (2*g / 4) % 2 }

theorem wrong_shift : FalsePass shifted 1 ∧ ¬ PlanWitness shifted :=
  parityHole 1 (by decide) (fun g _ => (2*g / 4) % 2) (fun _ => rfl) rfl

/-- Remove the entry bound, even though the second phase's own join still precedes
its intended success. The fresh-passing barrier already accepts the second probe. -/
private def early := { Kda.scale 0 2 1 with
    prior := fun n => if n = Node.pass 1 0 then [] else (Kda.scale 0 2 1).prior n }

theorem early_probe : FalsePass early 0 ∧ ¬ PlanWitness early := by
  have run : Reachable early (isa true) {} := .init
  refine ⟨falsePass run (by simp [Ready, Plan.live, Plan.needs, early, Kda.scale]) (by decide) rfl, ?_⟩
  intro cert
  obtain ⟨_, _, _, need, _⟩ := cert.lower 0 0 ⟨by decide, by decide⟩
  exact List.not_mem_nil need

/-- Delete a single NBDY contribution without changing the MMA wait. At width one
this removes NBDY entirely; at width two one member of the join remains. -/
private def missingNbdy (width : Nat) : Plan :=
  let p := Kda.scale 0 2 width
  { p with hops := p.hops.erase ⟨0,0,0,0⟩ }

theorem missing_nbdy_or_joined_payer (law : IsaLaws) :
    (CannotExit (missingNbdy 1) law ∧ ¬ PlanWitness (missingNbdy 1)) ∧
    (CannotExit (missingNbdy 2) law ∧ ¬ PlanWitness (missingNbdy 2)) := by
  constructor <;> apply dangling (a := .receive ⟨0,0,0,0⟩) (b := .send ⟨1,0,0,0⟩) <;>
    first | exact .inl rfl | unfold Plan.live; decide | decide

/-- Put the MMA participant in a second CTA, then weaken only its outgoing release.
The remote transfer now gates reuse, unlike an isolated send/receive pair. -/
private def remote (release : Scope) : Plan :=
  let p := Kda.scale 0 2 1
  { p with
    owner := fun n => { p.owner n with cta := if (p.owner n).lane = 416 then 1 else 0 }
    release := fun h => if h.channel = 1 then release else .cluster
    acquire := fun _ => .cluster }

theorem weak_remote_scope : LapHole (remote .cta) ∧
    ScopeCompatible (remote .cluster) ∧ ¬ ScopeCompatible (remote .cta) := by
  refine ⟨?_, ⟨?_, ?_⟩, ?_⟩
  · have r : Reachable (remote .cta) (isa true) {} := .init
    have a := r.step (.receive (h := ⟨1,0,0,0⟩) (by
      refine ⟨by unfold Plan.live; decide, by simp, ?_⟩
      intro n need enforced
      have eq : n = .send ⟨1,0,0,0⟩ := List.mem_singleton.mp need
      subst n
      simp [Enforced, remote, Kda.scale] at enforced))
    exact hole a (by simp [Ready, Plan.live, Plan.needs, remote, Kda.scale, State.mark]) rfl
      (by simp [Observed, State.mark])
  · intro a b live prior
    have eq := (Kda.scope 0 2 1).localOrder a b live prior
    simp only [remote, eq]
  · intro h _
    exact .inr ⟨by simp [remote], rfl⟩
  · intro scope
    have bad := scope.handoff ⟨1,0,0,0⟩ (by decide)
    simp [remote, Kda.scale] at bad

/-- Merely relabeling the first credit terminal changes neither steps nor safety. -/
private def itemEnd := { Gdn.empty 2 1 with terminal := fun _ => True }

theorem item_label_safe (law : IsaLaws) (s : State) (run : Reachable itemEnd law s) : Safe itemEnd law s := by
  have replay : Reachable (Gdn.empty 2 1) law s := by
    induction run with
    | init => exact .init
    | step _ st ih =>
      cases st with
      | issue r => exact ih.step (.issue r)
      | send r => exact ih.step (.send r)
      | receive r => exact ih.step (.receive r)
      | deliver pending => exact ih.step (.deliver pending)
      | pass r ok => exact ih.step (.pass r ok)
      | retry => exact ih
      | fresh r ok => exact ih.step (.fresh r ok)
  have h := phaseContract _ _ (Gdn.scope 2 1) (Gdn.witness 2 1 (by decide)) s replay
  exact ⟨⟨h.tickets.bound, h.tickets.counts, h.tickets.exactDelivery⟩, h.probe, h.retry, h.bootstrap,
    h.reuse, fun ret => h.exit ⟨ret.exit, ret.noPendingCommit⟩⟩

/-- Actually retiring after the first item's delivery would fail `TerminalSafe`,
even though that item's only payment is complete and labeled terminal. -/
theorem item_end_not_exit : (∃ s, Reachable itemEnd (isa true) s ∧ itemEnd.terminal 0 ∧
    s.completed = 1 ∧ ¬ Observed s 0 ∧ ¬ AtExit itemEnd s ∧ ¬ TerminalSafe itemEnd s) ∧
    ¬ PlanWitness itemEnd := by
  have r : Reachable itemEnd (isa true) {} := .init
  have a := r.step (.fresh (w := 0) (by simp [Ready, Plan.live, Plan.needs, itemEnd, Gdn.empty]) rfl)
  have b := a.step (.send (h := ⟨0,0,0,0⟩) (by simp [Ready, Plan.live, Plan.needs, itemEnd, Gdn.empty, State.mark]))
  have c := b.step (.receive (h := ⟨0,0,0,0⟩) (by simp [Ready, Plan.live, Plan.needs, itemEnd, Gdn.empty, State.mark]))
  have d := c.step (.issue (g := 0) (i := 0) (by simp [Ready, Plan.live, Plan.needs, itemEnd, Gdn.empty, State.mark]))
  have e := d.step (.deliver (g := 0) (i := 0) (by simp [Pending, Plan.live, itemEnd, Gdn.empty, State.mark]))
  refine ⟨⟨_, e, trivial, rfl, ?_, ?_, ?_⟩, ?_⟩
  · unfold land; dsimp only; split <;> simp [Observed, State.mark]
  · intro exit
    have m := exit.1 (.pass 0 0) ⟨by decide, by decide⟩
    unfold land at m; dsimp only at m; split at m <;> simp [State.mark] at m
  · change ¬ (1 = 2); decide
  · intro cert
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

/-- Safety still holds, but the only fresh event can never run. -/
theorem fresh_premise_needed : CannotExit (Gdn.empty 1 1) (isa false) ∧
    ¬ Bootstrap (Gdn.empty 1 1) (isa false) := by
  constructor
  · intro s run exit
    apply absurd (exit.1 (.fresh 0) (by unfold Plan.live; decide))
    clear exit
    induction run with
    | init => simp
    | step prev st ih =>
      cases st with
      | retry => exact ih
      | deliver => unfold land; dsimp only; split <;> exact ih
      | fresh r ok =>
        rw [(phaseContract _ _ (Gdn.scope 1 1) (Gdn.witness 1 1 (by decide)) _ prev).bootstrap _ r] at ok
        cases ok
      | issue | send | receive | pass => simp [State.mark, ih]
  · intro boot
    have bad : false = true := boot.fresh (by decide)
    contradiction

end Warpdrive.Phase.Controls
