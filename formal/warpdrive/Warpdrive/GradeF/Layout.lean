import Warpdrive.GradeF.Rank

namespace Warpdrive.GradeF

private theorem mem_optional (x : Node) (xs : List Node) (p : Prop) [Decidable p] :
    x ∈ (if p then xs else []) ↔ p ∧ x ∈ xs := by
  by_cases h : p <;> simp [h]

private theorem mem_unless (x : Node) (xs : List Node) (p : Prop) [Decidable p] :
    x ∈ (if p then [] else xs) ↔ ¬p ∧ x ∈ xs := by
  by_cases h : p <;> simp [h]

private theorem mem_order (x : Node) (xs ys : List Node) (p : Prop) [Decidable p] :
    x ∈ (if p then xs ++ ys else ys ++ xs) ↔ x ∈ xs ∨ x ∈ ys := by
  by_cases h : p <;> simp [h, or_comm]

private theorem names_spec {v : Variant} {a : Args} {i : Thread} {x : Node}
    (h : x ∈ names v a i) : Named v a x ∧ x.tid = i ∧ x.beat = none := by
  simp only [names, List.mem_append, List.mem_flatMap, List.mem_range] at h
  rcases h with h | ⟨t, ht, h⟩
  · simp [startNodes, mem_optional] at h
    rcases h with rfl | rfl | rfl | ⟨hi, rfl | rfl⟩ | rfl | rfl
    · exact ⟨.sh _ _ (by decide), rfl, rfl⟩
    · exact ⟨.sh _ _ (by decide), rfl, rfl⟩
    · exact ⟨.sh _ _ (by decide), rfl, rfl⟩
    · exact ⟨.fi _ hi, rfl, rfl⟩
    · exact ⟨.ei _ hi, rfl, rfl⟩
    · exact ⟨.pub _, rfl, rfl⟩
    · exact ⟨.join _, rfl, rfl⟩
  · by_cases hi : i.val < 32
    · simp [turnNodes, hi, mem_optional, mem_unless] at h
      rcases h with ⟨hg, rfl⟩ | rfl | ⟨rfl, rfl⟩ | rfl | ⟨rfl, rfl⟩
      · exact ⟨.pw _ _ hi ht (by by_cases h : t < 2; exact .inr (hg h); exact .inl (by omega)), rfl, rfl⟩
      · exact ⟨.el _ _ _ hi ht (by decide), rfl, rfl⟩
      · exact ⟨.arm _ ht, rfl, rfl⟩
      · exact ⟨.el _ _ _ hi ht (by decide), rfl, rfl⟩
      · exact ⟨.cp _ _ ht, rfl, rfl⟩
    · simp only [turnNodes, if_neg hi, List.mem_append, mem_order, mem_optional, mem_unless] at h
      simp at h
      have hc := Nat.le_of_not_gt hi
      rcases h with rfl | (⟨hf, rfl⟩ | rfl) | ⟨rfl, rfl | rfl⟩
      · exact ⟨.cw _ _ hc ht, rfl, rfl⟩
      · exact ⟨.fx _ _ hc ht hf, rfl, rfl⟩
      · exact ⟨.ar _ _ hc ht, rfl, rfl⟩
      · exact ⟨.ld _ ht, rfl, rfl⟩
      · exact ⟨.st _ ht, rfl, rfl⟩

theorem names_lane {v : Variant} {a : Args} {i : Thread} {x : Node} :
    x ∈ names v a i → x.tid = i ∧ x.beat = none := fun h => (names_spec h).2

theorem mem_names {v : Variant} {a : Args} {x : Node} (hn : Named v a x) (hb : x.beat = none) :
    x ∈ names v a x.tid := by
  simp only [names, List.mem_append, List.mem_flatMap, List.mem_range]
  have hl : (leader a).val < 32 := a.leader.isLt
  have hr : ¬readLane.val < 32 := by decide
  cases hn with
  | sh i k hk =>
    have : k = 0 ∨ k = 1 ∨ k = 2 := by omega
    rcases this with rfl | rfl | rfl <;> exact .inl (by simp [startNodes, sh])
  | fi i hi => exact .inl (by simp [startNodes, fi, hi])
  | ei i hi => exact .inl (by simp [startNodes, ei, hi])
  | pub i => exact .inl (by simp [startNodes, pub])
  | join i => exact .inl (by simp [startNodes, join])
  | pw i t hi ht hg =>
    have hg' : ¬(t < 2 ∧ v ≠ .noGuard) := fun h => h.2 (hg.resolve_left (by omega))
    exact .inr ⟨t, ht, by simp [turnNodes, pw, hi, hg']⟩
  | el i t k hi ht hk =>
    have : k = 0 ∨ k = 1 := by omega
    rcases this with rfl | rfl <;> exact .inr ⟨t, ht, by simp [turnNodes, el, hi]⟩
  | arm t ht => exact .inr ⟨t, ht, by simp [turnNodes, arm, hl]⟩
  | cp t b ht =>
    change b = none at hb
    subst b
    exact .inr ⟨t, ht, by simp [turnNodes, cp, hl]⟩
  | cw i t hi ht => exact .inr ⟨t, ht, by simp [turnNodes, cw, Nat.not_lt.mpr hi]⟩
  | ld t ht =>
    refine .inr ⟨t, ht, ?_⟩
    simp only [ld, turnNodes, if_neg hr, List.mem_append, mem_order]
    simp
  | st t ht =>
    refine .inr ⟨t, ht, ?_⟩
    simp only [st, turnNodes, if_neg hr, List.mem_append, mem_order]
    simp
  | fx i t hi ht hf =>
    refine .inr ⟨t, ht, ?_⟩
    simp only [fx, turnNodes, if_neg (Nat.not_lt.mpr hi), List.mem_append, mem_order]
    simp [hf]
  | ar i t hi ht =>
    refine .inr ⟨t, ht, ?_⟩
    simp only [ar, turnNodes, if_neg (Nat.not_lt.mpr hi), List.mem_append, mem_order]
    simp

theorem live_names {v : Variant} {a : Args} {x : Node} : Live (names v a) x ↔ Named v a x := by
  by_cases hb : x.beat = none
  · have he : x.issue = x := by cases x; simp_all [Node.issue]
    simp only [Live, he, hb, ne_eq, not_true_eq_false, false_implies, and_true]
    exact ⟨fun h => (names_spec h).1, fun hn => mem_names hn hb⟩
  constructor
  · rintro ⟨hm, hen⟩
    have hn := (names_spec hm).1
    obtain ⟨d, b, u, w, hop⟩ := hen hb
    cases x with
    | mk i op s beat =>
      change op = _ at hop
      subst op
      cases hn with
      | cp t _ ht => exact .cp t beat ht
  · intro hn
    cases hn with
    | cp t b ht => exact ⟨mem_names (.cp t none ht) rfl, fun _ => ⟨_, _, _, _, rfl⟩⟩
    | _ => exact (hb rfl).elim

theorem peers {v : Variant} {a : Args} {z y : Node} (hn : Named v a z) (hp : Peer y z) :
    Named v a y ∧ tick v a y = tick v a z := by
  obtain ⟨i, op, s, b⟩ := y
  obtain ⟨rfl, rfl, rfl, h⟩ := hp
  cases hn <;> simp [sh, fi, ei, pub, join, pw, el, arm, cp, cw, ld, st, fx, ar] at h
  case sh k hk => exact ⟨.sh i k hk, rfl⟩
  case join => exact ⟨.join i, rfl⟩
  case el j t k hj ht hk => exact ⟨.el i t k (by omega) ht hk, rfl⟩

end Warpdrive.GradeF
