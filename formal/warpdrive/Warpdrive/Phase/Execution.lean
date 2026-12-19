import Warpdrive.Phase.Proof

/-! Satisfiability, separate from safety. A topological traversal that delivers every
payment immediately can finish the entire projected plan. This is existence of one
schedule, not progress of an arbitrary schedule or realizability of the external hops. -/
namespace Warpdrive.Phase

/-- An extra convention for constructing a retiring schedule, not for safety. -/
structure Bootstrap (p : Plan) (isa : IsaLaws) : Prop where
  fresh : 0 < p.bootstrap → RingFifo.FreshPasses isa.barrier

private def nodes (p : Plan) : List Node :=
  (List.range p.bootstrap).map Node.fresh ++
  p.hops.map Node.send ++ p.hops.map Node.receive ++
  (List.range p.phases).flatMap fun g =>
    (List.range p.payers).map (Node.issue g) ++ (List.range (p.waiters g)).map (Node.pass g)

private theorem mem_nodes {p : Plan} {n : Node} : n ∈ nodes p ↔ p.live n := by
  cases n <;> simp [nodes, Plan.live]

variable {p : Plan} {isa : IsaLaws} {s t : State}

private structure Cut (p : Plan) (isa : IsaLaws) (s : State) : Prop where
  run : Reachable p isa s
  delivered : ∀ g i, Node.issue g i ∈ s.done → (g,i) ∈ s.delivered

private theorem Cut.mark (cut : Cut p isa s) {n : Node} (st : Step p isa s (s.mark n))
    (other : ∀ g i, n ≠ .issue g i) : Cut p isa (s.mark n) := by
  refine ⟨cut.run.step st, ?_⟩
  intro g i m
  exact cut.delivered g i ((List.mem_cons.mp m).resolve_left (Ne.symm (other _ _)))

private theorem landDone (p : Plan) (s : State) (g i : Nat) :
    (land p s g i).done = s.done ∧ (land p s g i).delivered = (g,i) :: s.delivered := by
  unfold land
  dsimp only
  split <;> exact ⟨rfl, rfl⟩

variable (scope : ScopeCompatible p) (boot : Bootstrap p isa) (cert : PlanWitness p)
include scope boot cert

private theorem visit (cut : Cut p isa s) (n : Node) (live : p.live n)
    (deps : ∀ a, Edge p a n → a ∈ s.done) :
    ∃ t, Cut p isa t ∧ s.done ⊆ t.done ∧ n ∈ t.done := by
  by_cases old : n ∈ s.done
  · exact ⟨s, cut, List.Subset.refl _, old⟩
  have r : Ready p s n := ⟨live, old, fun a m _ => deps a (.direct m)⟩
  have inv := cut.run.inv scope cert
  have safe := phaseContract p isa scope cert s cut.run
  have mark (step : Step p isa s (s.mark n)) (other : ∀ g i, n ≠ .issue g i) :
      ∃ t, Cut p isa t ∧ s.done ⊆ t.done ∧ n ∈ t.done :=
    ⟨_, cut.mark step other, List.subset_cons_of_subset _ (List.Subset.refl _), List.mem_cons_self ..⟩
  cases n with
  | send h => exact mark (.send r) (by simp)
  | receive h => exact mark (.receive r) (by simp)
  | fresh w =>
    apply mark (.fresh r ?_) (by simp)
    rw [safe.bootstrap w r]
    exact boot.fresh (Nat.lt_of_le_of_lt (Nat.zero_le w) live)
  | pass g w =>
    obtain ⟨target, ok⟩ := safe.probe _ _ r
    apply mark (.pass r (ok.mpr ?_)) (by simp)
    rcases target.2.1 with eq | eq
    · obtain ⟨i, hi, unpaid⟩ := inv.incomplete
      have paid := cut.delivered g i (deps _ (.join hi))
      rw [inv.counts g i hi] at paid
      simp [eq, unpaid] at paid
    · exact eq.symm
  | issue g i =>
    have pending : Pending p (s.mark (.issue g i)) g i :=
      ⟨live, List.mem_cons_self .., fun paid => old (inv.issued _ _ paid)⟩
    obtain ⟨done, delivered⟩ := landDone p (s.mark (.issue g i)) g i
    refine ⟨_, ⟨(cut.run.step (.issue r)).step (.deliver pending), ?_⟩, ?_, ?_⟩
    · intro k j mem
      rw [done] at mem
      rw [delivered]
      rcases List.mem_cons.mp mem with eq | prev
      · cases eq; exact List.mem_cons_self ..
      · exact List.mem_cons_of_mem _ (cut.delivered _ _ prev)
    · rw [done]; exact List.subset_cons_of_subset _ (List.Subset.refl _)
    · rw [done]; exact List.mem_cons_self ..

private theorem layer (ns : List Node) (cut : Cut p isa s)
    (ready : ∀ n ∈ ns, p.live n ∧ ∀ a, Edge p a n → a ∈ s.done) :
    ∃ t, Cut p isa t ∧ s.done ⊆ t.done ∧ ns ⊆ t.done := by
  induction ns generalizing s with
  | nil => exact ⟨s, cut, List.Subset.refl _, List.nil_subset _⟩
  | cons n ns ih =>
    obtain ⟨live, deps⟩ := ready n (List.mem_cons_self ..)
    obtain ⟨u, cu, su, here⟩ := visit scope boot cert cut n live deps
    obtain ⟨t, ct, ut, rest⟩ := ih cu fun m hm => by
      obtain ⟨live, deps⟩ := ready m (List.mem_cons_of_mem n hm)
      exact ⟨live, fun a e => su (deps a e)⟩
    exact ⟨t, ct, List.Subset.trans su ut, List.cons_subset.mpr ⟨ut here, rest⟩⟩

/-- The finite graph check has a nonvacuous interpretation even on empty plans. -/
theorem retirement_reachable : ∃ s, Reachable p isa s ∧ AtRetirement p s := by
  obtain ⟨rank, ordered⟩ := cert.dag
  have through (k : Nat) : ∃ s, Cut p isa s ∧ ∀ b, p.live b → rank b < k → b ∈ s.done := by
    induction k with
    | zero => exact ⟨{}, ⟨.init, by simp⟩, by simp⟩
    | succ k ih =>
      obtain ⟨s, cut, lower⟩ := ih
      let ns := (nodes p).filter fun n => decide (rank n < k+1)
      have mem (b : Node) : b ∈ ns ↔ p.live b ∧ rank b < k+1 := by simp [ns, mem_nodes]
      have ready : ∀ b ∈ ns, p.live b ∧ ∀ a, Edge p a b → a ∈ s.done := by
        intro b hb
        obtain ⟨live, lt⟩ := (mem b).mp hb
        refine ⟨live, ?_⟩
        intro a edge
        have less := ordered _ _ live edge
        apply lower _ _ (by omega)
        cases edge with
        | direct prev => exact cert.inputs _ _ live prev
        | join hi => exact ⟨live.1, hi⟩
      obtain ⟨t, ct, _, all⟩ := layer scope boot cert ns cut ready
      exact ⟨t, ct, fun b live lt => all ((mem b).mpr ⟨live, lt⟩)⟩
  have bounded (ns : List Node) : ∃ k, ∀ b ∈ ns, rank b < k := by
    induction ns with
    | nil => exact ⟨0, by simp⟩
    | cons n ns ih =>
      obtain ⟨k, hk⟩ := ih
      refine ⟨max (rank n + 1) k, ?_⟩
      intro b hb
      rcases List.mem_cons.mp hb with rfl | prev
      · omega
      · have := hk b prev; omega
  obtain ⟨k, hk⟩ := bounded (nodes p)
  obtain ⟨s, cut, done⟩ := through k
  have clear (g i : Nat) (pending : Pending p s g i) : False :=
    pending.2.2 (cut.delivered g i pending.2.1)
  exact ⟨s, cut.run, ⟨fun n live => done n live (hk n (mem_nodes.mpr live)),
    fun _ _ pending => (clear _ _ pending).elim⟩, fun g i _ => clear g i⟩

#print axioms retirement_reachable

end Warpdrive.Phase
