import Warpdrive.GradeF.Rank

namespace Warpdrive.GradeF

variable {v : Variant} {a : Args} {i : Thread} {x y : Node}

private def turnRank (v : Variant) (a : Args) (i : Thread) (t : Nat) :=
  if i.val < 32 then prodRank t else consRank v a t

private theorem turn_sorted (v : Variant) (a : Args) (i : Thread) (t : Nat) :
    (turnNodes v a i t).Pairwise (fun y x => tick v a y < tick v a x) ∧
    ∀ x ∈ turnNodes v a i t, turnRank v a i t ≤ tick v a x ∧ tick v a x < turnRank v a i t + 16 := by
  unfold turnNodes turnRank
  by_cases hi : i.val < 32
  · simp only [if_pos hi]
    by_cases hg : t < 2 ∧ v ≠ .noGuard
    · simp only [if_pos hg]
      split <;> simp [List.pairwise_cons] <;> omega
    · have ht : 2 ≤ t ∨ v = .noGuard := by
        by_cases hv : v = .noGuard
        · exact Or.inr hv
        · exact Or.inl (Nat.le_of_not_lt fun h => hg ⟨h, hv⟩)
      simp only [if_neg hg]
      split <;> simp [List.pairwise_cons, tick_pw hi ht] <;> omega
  · simp only [if_neg hi]
    split <;> split <;> split <;>
      simp (disch := assumption) [if_pos, if_neg, List.pairwise_cons, tick_cw (Nat.le_of_not_lt hi)] <;> omega

private theorem names_pairwise (v : Variant) (a : Args) (i : Thread) :
    (names v a i).Pairwise (fun y x => tick v a y < tick v a x) := by
  refine List.pairwise_append.mpr ⟨?_, List.pairwise_flatMap.mpr ⟨?_, ?_⟩, ?_⟩
  · unfold startNodes
    split <;> simp [List.pairwise_cons]
  · exact fun t _ => (turn_sorted v a i t).1
  · apply List.pairwise_lt_range.imp
    intro s t hst y hy x hx
    have hu := ((turn_sorted v a i s).2 y hy).2
    have hl := ((turn_sorted v a i t).2 x hx).1
    unfold turnRank consRank prodRank at hu hl
    by_cases hi : i.val < 32 <;> simp only [hi, if_false, if_true] at hu hl <;> omega
  · intro y hy x hx
    obtain ⟨t, _, ht⟩ := List.mem_flatMap.mp hx
    have hl := ((turn_sorted v a i t).2 x ht).1
    have hu : ∀ z ∈ startNodes a i, tick v a z < 8 := by
      unfold startNodes
      split <;> simp
    specialize hu y hy
    unfold turnRank consRank prodRank at hl
    split at hl <;> omega

theorem names_sorted (h : Before (names v a) y x) : tick v a y < tick v a x := by
  obtain ⟨i, pre, mid, post, he⟩ := h
  have hs := names_pairwise v a i
  rw [he] at hs
  exact hs.rel_of_mem_append (by simp) (by simp)

theorem before_names (hy : y ∈ names v a i) (hx : x ∈ names v a i)
    (hlt : tick v a y < tick v a x) : Before (names v a) y x := by
  obtain ⟨pre, tail, he⟩ := List.append_of_mem hy
  rw [he, List.mem_append, List.mem_cons] at hx
  rcases hx with hx | rfl | hx
  · have hs := names_pairwise v a i
    rw [he] at hs
    exact False.elim (Nat.lt_asymm hlt (hs.rel_of_mem_append hx (by simp)))
  · exact False.elim (Nat.lt_irrefl _ hlt)
  · obtain ⟨mid, post, rfl⟩ := List.append_of_mem hx
    exact ⟨i, pre, mid, post, by simpa using he⟩

theorem tick_bound (h : Named v a x) : tick v a x < 16 + 32*a.n := by
  cases h <;> simp (disch := assumption) [consRank, prodRank] <;> (repeat' split) <;> omega

end Warpdrive.GradeF
