import Warpdrive.Phase.Spec

/-! Prefix induction for the lap test. The only join edges available in a prefix are
justified by *earlier* exact passes. In particular a ready probe cannot use its own pass. -/
namespace Warpdrive.Phase
open RingFifo

variable {p : Plan} {isa : IsaLaws} {s t : State} {a b : Node} {g i w : Nat}

theorem Ready.needs (r : Ready p s b) (scope : ScopeCompatible p) :
    ∀ a ∈ p.needs b, a ∈ s.done := by
  intro a need
  apply r.2.2 a need
  cases b with
  | receive h =>
    rcases List.mem_cons.mp need with rfl | prev
    · exact .inr ⟨h, rfl, rfl, scope.handoff h r.1⟩
    · exact .inl (scope.localOrder _ _ r.1 prev)
  | _ => exact .inl (scope.localOrder _ _ r.1 need)

structure Inv (p : Plan) (s : State) : Prop where
  active : ∀ n ∈ s.done, p.live n
  prior : ∀ n ∈ s.done, ∀ x ∈ p.needs n, x ∈ s.done
  passed : ∀ g w, Node.pass g w ∈ s.done → g < s.completed
  issued : ∀ g i, (g,i) ∈ s.delivered → Node.issue g i ∈ s.done
  bound : s.completed ≤ p.phases
  counts : ∀ g i, i < p.payers →
    ((g,i) ∈ s.delivered ↔ g < s.completed ∨ (g = s.completed ∧ i ∈ s.paid))
  incomplete : ∃ i, i < p.payers ∧ i ∉ s.paid

namespace Inv

theorem init (cert : PlanWitness p) : Inv p {} where
  active := by simp
  prior := by simp
  passed := by simp
  issued := by simp
  bound := Nat.zero_le _
  counts := by simp
  incomplete := ⟨0, cert.positive, by simp⟩

theorem mark (h : Inv p s) (scope : ScopeCompatible p) (r : Ready p s a)
    (exactPass : ∀ g w, a = .pass g w → g < s.completed) : Inv p (s.mark a) where
  active := by
    intro n m
    rcases List.mem_cons.mp m with rfl | old
    · exact r.1
    · exact h.active _ old
  prior := by
    intro n m x prev
    apply List.mem_cons_of_mem
    rcases List.mem_cons.mp m with rfl | old
    · exact r.needs scope x prev
    · exact h.prior _ old x prev
  passed := by
    intro g w m
    rcases List.mem_cons.mp m with eq | old
    · exact exactPass _ _ eq.symm
    · exact h.passed _ _ old
  issued := fun g i m => List.mem_cons_of_mem _ (h.issued g i m)
  bound := h.bound
  counts := h.counts
  incomplete := h.incomplete

theorem edge (h : Inv p s) (e : Edge p a b) (ran : b ∈ s.done) : a ∈ s.done := by
  cases e with
  | direct d => exact h.prior _ ran _ d
  | join hi => exact h.issued _ _ ((h.counts _ _ hi).mpr (.inl (h.passed _ _ ran)))

theorem path (h : Inv p s) (e : Path p a b) (ran : b ∈ s.done) : a ∈ s.done := by
  induction e with
  | one e => exact h.edge e ran
  | more _ e ih => exact ih (h.edge e ran)

/-- At issue, the last edge of a witness path must be direct. No delivery of this
contribution has taken place, and a join edge would end at a pass, not an issue. -/
theorem beforeIssue (h : Inv p s) (e : Path p a (.issue g i))
    (ready : ∀ x ∈ p.needs (.issue g i), x ∈ s.done) : a ∈ s.done := by
  cases e with
  | one e => cases e with | direct d => exact ready _ d
  | more path e => cases e with | direct d => exact h.path path (ready _ d)

theorem reuse (h : Inv p s) (cert : PlanWitness p) (live : p.live (.issue (g+1) i))
    (ready : ∀ x ∈ p.needs (.issue (g+1) i), x ∈ s.done) :
    g < s.completed ∧ Observed s g ∧ ∀ w, w < p.waiters g → Node.pass g w ∈ s.done := by
  obtain ⟨pos, lap⟩ := cert.lap _ _ live
  have all := fun w hw => h.beforeIssue (lap w hw) ready
  exact ⟨h.passed _ _ (all 0 pos), ⟨0, all 0 pos⟩, all⟩

theorem delivery (h : Inv p s) (cert : PlanWitness p) (pending : Pending p s g i) :
    g = s.completed ∧ i ∉ s.paid := by
  obtain ⟨live, issued, new⟩ := pending
  have lo : g ≤ s.completed := by
    cases g with
    | zero => omega
    | succ g => exact (h.reuse cert live (h.prior _ issued)).1
  rw [h.counts _ _ live.2] at new
  exact ⟨by omega, fun paid => new (.inr ⟨by omega, paid⟩)⟩

theorem landStep (h : Inv p s) (cert : PlanWitness p) (pending : Pending p s g i) :
    Inv p (land p s g i) := by
  obtain ⟨rfl', _⟩ := h.delivery cert pending
  subst g
  obtain ⟨live, issued, _⟩ := pending
  have next : s.completed + 1 ≤ p.phases := live.1
  have issues : ∀ k j, (k,j) ∈ (s.completed,i) :: s.delivered → Node.issue k j ∈ s.done := by
    intro k j m
    rcases List.mem_cons.mp m with eq | old
    · cases eq; exact issued
    · exact h.issued _ _ old
  have arrivals (k j : Nat) (hj : j < p.payers) :
      (k,j) ∈ (s.completed,i) :: s.delivered ↔
      k < s.completed ∨ (k = s.completed ∧ j ∈ i :: s.paid) := by
    simp only [List.mem_cons, Prod.mk.injEq, h.counts _ _ hj]
    by_cases eq : k = s.completed <;> simp [eq]
  unfold land
  dsimp only
  split
  next full =>
    refine ⟨h.active, h.prior, fun k w m => Nat.lt_succ_of_lt (h.passed k w m), issues, next, ?_,
      ⟨0, cert.positive, by simp⟩⟩
    intro k j hj
    have paid : j ∈ i :: s.paid := full ⟨j, hj⟩
    simp only [arrivals k j hj, paid, and_true, List.not_mem_nil, and_false, or_false]
    omega
  next partialJoin =>
    refine ⟨h.active, h.prior, h.passed, issues, h.bound, arrivals, ?_⟩
    obtain ⟨j, missing⟩ := Classical.not_forall.mp partialJoin
    exact ⟨j.val, j.isLt, missing⟩

/-- A late probe would require the *next* generation's issue, and hence this very
wait already passing. An early probe lacks the preceding generation's entry witness. -/
theorem window (h : Inv p s) (scope : ScopeCompatible p) (cert : PlanWitness p) (r : Ready p s (.pass g w)) :
    InWindow s.completed g := by
  have lo : g ≤ s.completed := by
    cases g with
    | zero => omega
    | succ g =>
      obtain ⟨v, _, x, need, prev⟩ := cert.lower _ _ r.1
      have ran := r.needs scope x need
      apply h.passed g v
      rcases prev with rfl | path
      · exact ran
      · exact h.path path ran
  have hi : ¬ g + 1 < s.completed := by
    intro late
    have ran := h.issued _ _ ((h.counts _ _ cert.positive).mpr (.inl late))
    exact r.2.1 (h.path ((cert.lap _ _ (h.active _ ran)).2 w r.1.2) ran)
  unfold InWindow
  omega

theorem probe (h : Inv p s) (scope : ScopeCompatible p) (cert : PlanWitness p) (r : Ready p s (.pass g w)) :
    Targets s.completed (p.operand g w) g ∧
    (isa.barrier.passes s.completed (p.operand g w) ↔ s.completed = g + 1) := by
  have win := h.window scope cert r
  have bit := cert.parity _ _ r.1
  have doc : Documented s.completed (p.operand g w) := by
    unfold InWindow at win
    unfold Documented
    omega
  refine ⟨⟨doc, win, bit⟩, (isa.barrier.documented _ _ (by omega) doc).trans ?_⟩
  unfold InWindow at win
  omega

theorem fresh (h : Inv p s) (cert : PlanWitness p) (boot : Bootstrap p isa)
    (r : Ready p s (.fresh w)) : s.completed = 0 ∧ isa.barrier.passes s.completed 1 := by
  have zero : s.completed = 0 := by
    apply Classical.byContradiction
    intro nz
    have ran := h.issued _ _ ((h.counts 0 _ cert.positive).mpr (.inl (by omega)))
    exact r.2.1 (h.path (cert.first w r.1 _ (h.active _ ran)) ran)
  rw [zero]
  exact ⟨rfl, boot.fresh (Nat.lt_of_le_of_lt (Nat.zero_le w) r.1)⟩

theorem exit (h : Inv p s) (cert : PlanWitness p) (ret : AtRetirement p s) : TerminalSafe p s := by
  have done := ret.exit
  have bound := h.bound
  constructor
  · apply Classical.byContradiction
    intro ne
    obtain ⟨i, hi, unpaid⟩ := h.incomplete
    have live : p.live (.issue s.completed i) := ⟨by omega, hi⟩
    have pending : Pending p s s.completed i := by
      refine ⟨live, done.1 _ live, ?_⟩
      simp [h.counts _ _ hi, unpaid]
    exact ret.noPendingCommit _ _ (done.2 _ _ pending) pending
  · intro g hg missing
    have valid : g < p.phases := by omega
    rcases cert.balance _ valid with pos | tail
    · exact absurd ⟨0, done.1 (.pass g 0) ⟨valid, pos⟩⟩ missing
    · exact ⟨tail, cert.suffix _ valid tail⟩

theorem step (h : Inv p s) (scope : ScopeCompatible p) (cert : PlanWitness p) (st : Step p isa s t) : Inv p t := by
  cases st with
  | deliver pending => exact h.landStep cert pending
  | retry _ _ => exact h
  | pass r ok =>
    have eq := (h.probe (isa := isa) scope cert r).2.mp ok
    apply h.mark scope r
    intro g w e
    cases e
    omega
  | issue r | send r | receive r | fresh r _ => exact h.mark scope r (by simp)

end Inv

theorem Reachable.inv (scope : ScopeCompatible p) (cert : PlanWitness p) (run : Reachable p isa s) : Inv p s := by
  induction run with
  | init => exact Inv.init cert
  | step _ st ih => exact ih.step scope cert st

theorem phaseContract : PhaseContract := by
  intro p isa scope boot cert s run
  have h := run.inv scope cert
  refine {
    tickets := ⟨h.bound, h.counts, fun _ _ => h.delivery cert⟩
    probe := fun _ _ => h.probe scope cert
    retry := ?_
    bootstrap := fun _ => h.fresh cert boot
    reuse := fun _ _ r => h.reuse cert r.1 (r.needs scope)
    exit := h.exit cert }
  intro g w r fail
  have win := h.window scope cert r
  have ne := mt (h.probe (isa := isa) scope cert r).2.mpr fail
  unfold InWindow at win
  omega

#print axioms phaseContract

end Warpdrive.Phase
