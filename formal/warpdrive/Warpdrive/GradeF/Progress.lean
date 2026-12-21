import Warpdrive.GradeF.Machine

/-! Finite ranked graphs admit completing paths. On an infinite run, weak fairness
would force the same completion, after which neither firing nor polling is possible. -/
namespace Warpdrive.GradeF

inductive Path (s : State) : State → Prop
  | refl : Path s s
  | step {t u e} : Path s t → Step t e u → Path s u

/-- Among candidates, maximize the retired set on a finite list by inclusion. -/
private theorem maximal {α : Type} (P : α → Prop) (d : α → Node → Prop)
    (start : ∃ a, P a) (xs : List Node) :
    ∃ a, P a ∧ ∀ b, P b → (∀ x, d a x → d b x) → ∀ x ∈ xs, d b x → d a x := by
  induction xs with
  | nil =>
    obtain ⟨a, ha⟩ := start
    exact ⟨a, ha, by simp⟩
  | cons x xs ih =>
    obtain ⟨a, ha, hm⟩ := ih
    by_cases h : ∃ b, P b ∧ (∀ y, d a y → d b y) ∧ d b x
    · obtain ⟨b, hb, hab, hx⟩ := h
      refine ⟨b, hb, ?_⟩
      intro c hc hbc y hy hcy
      rcases List.mem_cons.mp hy with rfl | hy
      · exact hx
      · exact hab y (hm c hc (fun z hz => hbc z (hab z hz)) y hy hcy)
    · refine ⟨a, ha, ?_⟩
      intro b hb hab y hy hby
      rcases List.mem_cons.mp hy with rfl | hy
      · exact False.elim (h ⟨b, hb, hab, hby⟩)
      · exact hm b hb hab y hy hby

/-- Exhaust all possible retirements, even on a graph where some waits never pass. -/
theorem quiescent (s : State) (finite : ∃ xs : List Node, ∀ x, s.graph.live x → x ∈ xs) :
    ∃ t, Path s t ∧ ∀ x, ¬ t.graph.enabled (retired t.tr) x := by
  obtain ⟨xs, cover⟩ := finite
  let P := fun t => Path s t ∧ t.graph = s.graph
  obtain ⟨t, ⟨hp, hg⟩, max⟩ := maximal P (fun t => retired t.tr) ⟨s,.refl,rfl⟩ xs
  refine ⟨t,hp,?_⟩
  intro x en
  exact en.1.2.1 (max _ ⟨.step hp (.fire en), hg⟩ (fun _ h => List.mem_append_left _ h)
    x (cover x (hg ▸ en.1.1)) (by simp [retired]))

/-- Candidates can be path endpoints or times on a run. If each least-rank missing
node can eventually retire without losing earlier retirements, some candidate is full. -/
private theorem saturate {α : Type} (P : α → Prop) (d : α → Node → Prop)
    (live : Node → Prop) (r : Node → Nat) (start : ∃ a, P a)
    (finite : ∃ xs : List Node, ∀ x, live x → x ∈ xs)
    (advance : ∀ a, P a → ∀ x, live x → ¬ d a x →
      (∀ y, live y → r y < r x → d a y) → ∃ b, P b ∧ (∀ y, d a y → d b y) ∧ d b x) :
    ∃ a, P a ∧ ∀ x, live x → d a x := by
  obtain ⟨xs, cover⟩ := finite
  obtain ⟨a, ha, hm⟩ := maximal P d start xs
  refine ⟨a, ha, ?_⟩
  intro x hx
  induction x using (measure r).wf.induction with
  | h x ih =>
    apply Classical.byContradiction
    intro hn
    obtain ⟨b, hb, hab, hbx⟩ := advance a ha x hx hn (fun y hy lt => ih y lt hy)
    exact hn (hm b hb hab x (cover x hx) hbx)

private theorem reachTarget {s : State} {r : Node → Nat} (target : Node → Prop)
    (hf : ∃ xs : List Node, ∀ x, target x → x ∈ xs)
    (ho : ∀ d : Node → Prop, ∀ x, target x → ¬ d x →
      (∀ y, target y → r y < r x → d y) → s.graph.enabled d x) :
    ∃ t, Path s t ∧ t.graph = s.graph ∧ (∀ x, retired t.tr x → retired s.tr x ∨ target x) ∧
      ∀ x, target x → retired t.tr x := by
  let P := fun t : State => Path s t ∧ t.graph = s.graph ∧
    ∀ x, retired t.tr x → retired s.tr x ∨ target x
  have start : ∃ t, P t := ⟨s, .refl, rfl, fun _ hx => .inl hx⟩
  suffices ∃ t, P t ∧ ∀ x, target x → retired t.tr x by
    obtain ⟨t, ⟨p, hg, inv⟩, done⟩ := this
    exact ⟨t, p, hg, inv, done⟩
  apply saturate P (fun t => retired t.tr) target r start hf
  rintro t ⟨p, hg, inv⟩ x hx hn lower
  have en : t.graph.enabled (retired t.tr) x := by rw [hg]; exact ho _ x hx hn lower
  refine ⟨_, ⟨.step p (.fire en), hg, ?_⟩, ?_, ?_⟩
  · intro y hy
    simp [retired] at hy
    rcases hy with hy | rfl
    · exact inv y hy
    · exact .inr hx
  · exact fun _ hy => List.mem_append_left _ hy
  · simp [retired]

theorem Ranked.complete {s : State} (h : Ranked s.graph) : ∃ t, Path s t ∧ Final t := by
  obtain ⟨r, ho⟩ := h.order
  obtain ⟨t, p, hg, _, done⟩ := reachTarget (s := s) (r := r) s.graph.live h.finite ho
  exact ⟨t, p, fun x hx => done x (hg ▸ hx)⟩

theorem Ranked.progress {s : State} (h : Ranked s.graph) (hn : ¬ Final s) :
    ∃ e t, Step s e t := by
  obtain ⟨t, p, fin⟩ := h.complete
  have first : s = t ∨ ∃ e u, Step s e u := by
    clear fin
    induction p with
    | refl => exact .inl rfl
    | step _ st ih =>
      rcases ih with rfl | first
      · exact .inr ⟨_, _, st⟩
      · exact .inr first
  exact first.resolve_left (fun eq => hn (eq.symm ▸ fin))

theorem Ranked.untilRankBelow {s : State} {r : Node → Nat}
    (hf : ∃ xs : List Node, ∀ x, s.graph.live x → x ∈ xs) (k : Nat)
    (ho : ∀ d : Node → Prop, ∀ x, s.graph.live x → r x < k → ¬ d x →
      (∀ y, s.graph.live y → r y < r x → d y) → s.graph.enabled d x)
    (ht : s.tr = []) : ∃ t, Path s t ∧ ∀ x, retired t.tr x ↔ s.graph.live x ∧ r x < k := by
  obtain ⟨xs, cover⟩ := hf
  obtain ⟨t, p, _, inv, done⟩ := reachTarget (s := s) (r := r) (fun x => s.graph.live x ∧ r x < k)
    ⟨xs, fun x hx => cover x hx.1⟩ (fun d x hx hn lower => ho d x hx.1 hx.2 hn
      (fun y hy lt => lower y ⟨hy, Nat.lt_trans lt hx.2⟩ lt))
  refine ⟨t, p, fun x => ⟨fun hx => (inv x hx).resolve_left ?_, done x⟩⟩
  simp [retired, ht]

theorem Ranked.untilRank {s : State} {r : Node → Nat}
    (hf : ∃ xs : List Node, ∀ x, s.graph.live x → x ∈ xs)
    (ho : ∀ d : Node → Prop, ∀ x, s.graph.live x → ¬ d x →
      (∀ y, s.graph.live y → r y < r x → d y) → s.graph.enabled d x)
    (ht : s.tr = []) (k : Nat) : ∃ t, Path s t ∧ ∀ x, retired t.tr x ↔ s.graph.live x ∧ r x < k :=
  Ranked.untilRankBelow hf k (fun d x hx _ => ho d x hx) ht

private theorem stepData {a b : State} {ev : Event} (st : Step a ev b) :
    b.graph = a.graph ∧ b.tr = a.tr ++ [ev] := by
  cases st <;> exact ⟨rfl, rfl⟩

theorem Ranked.terminates {s : Nat → State} {e : Nat → Event} (h : Ranked (s 0).graph)
    (hs : ∀ n, Step (s n) (e n) (s (n+1))) : ¬ Fair s e := by
  intro fair
  obtain ⟨r, ho⟩ := h.order
  have graph : ∀ n, (s n).graph = (s 0).graph := by
    intro n
    induction n with
    | zero => rfl
    | succ n ih =>
      exact (stepData (hs n)).1.trans ih
  have mono : ∀ k m : Nat, k ≤ m → ∀ y, retired (s k).tr y → retired (s m).tr y := by
    intro k m le y hy
    induction le with
    | refl => exact hy
    | step le ih =>
      rename_i n
      rw [(stepData (hs n)).2]
      exact List.mem_append_left _ ih
  have finish : ∃ k, True ∧ ∀ x, (s 0).graph.live x → retired (s k).tr x := by
    apply saturate (fun _ : Nat => True) (fun k => retired (s k).tr) _ r ⟨0, trivial⟩ h.finite
    intro k _ x hx hn lower
    by_cases ever : ∃ m, k ≤ m ∧ retired (s m).tr x
    · obtain ⟨m, le, hmx⟩ := ever
      exact ⟨m, trivial, mono k m le, hmx⟩
    have enabled : ∀ m, k ≤ m → (s m).graph.enabled (retired (s m).tr) x := by
      intro m le
      rw [graph m]
      exact ho _ x hx (fun hmx => ever ⟨m, le, hmx⟩) (fun y hy lt => mono k m le y (lower y hy lt))
    obtain ⟨m, le, he⟩ := fair x k enabled
    exact False.elim (ever ⟨m+1, Nat.le_succ_of_le le, by simp [(stepData (hs m)).2, he, retired]⟩)
  obtain ⟨k, _, done⟩ := finish
  have fin : Final (s k) := fun x hx => done x (graph k ▸ hx)
  have impossible : ∀ {a b : State} {ev}, Step a ev b → Final a → False := by
    intro a b ev st ha
    cases st with
    | fire en => exact en.1.2.1 (ha _ en.1.1)
    | poll _ el _ => exact el.2.1 (ha _ el.1)
  exact impossible (hs k) fin

end Warpdrive.GradeF
