import Std

namespace Warpdrive.Barrier

/-! A single v0 mbarrier phase in the CTA-local witness. Counters are sampled
at the transition test, before the hardware resets for the next phase. Ghost
flags record an arm and the matching transaction's *completion*, not issue.
One arm and one matching transaction are premises enforced by the constructors. -/
inductive Full (bytes : Int) : Bool → Bool → Nat → Int → Prop where
  | init : Full bytes false false 1 0
  | arm {done tx} : Full bytes false done 1 tx → Full bytes true done 0 (tx + bytes)
  | complete {armed pending tx} : Full bytes armed false pending tx →
      Full bytes armed true pending (tx - bytes)

/-- Completion may precede arming; a transient negative tx count is legal.
Testing only the arrival count, or only the tx count, would be unsound. -/
theorem fullReady {bytes armed done pending tx} (h : Full bytes armed done pending tx)
    (pos : 0 < bytes) : pending = 0 ∧ tx = 0 ↔ armed = true ∧ done = true := by
  have inv : pending = (if armed then 0 else 1) ∧
      tx = (if armed then bytes else 0) - (if done then bytes else 0) := by
    induction h with
    | init => simp
    | @arm done tx _ ih =>
      cases done <;> simp at ih ⊢ <;> omega
    | complete h ih =>
      obtain ⟨hp, htx⟩ := ih
      simp only [Bool.true_eq, if_true, Bool.false_eq_true, if_false] at *
      exact ⟨hp, by omega⟩
  cases armed <;> cases done <;> simp_all <;> omega

/-- Nonvacuity in both election orders, including a negative intermediate count. -/
example : Full 8192 true true 0 0 ∧ Full 8192 false true 1 (-8192) :=
  ⟨.arm (.complete .init), .complete .init⟩
example : Full 8192 true true 0 0 := .complete (.arm .init)

/-- The hardware counts, not names. The ghost list represents a role's linear
arrival tickets: a caller must justify one contribution per bound lane. Each
arrival removes its ticket and decrements the real pending count by one. -/
inductive Arrivals {Lane : Type} (bound : List Lane) : Nat → List Lane → List Lane → Prop where
  | init : Arrivals bound bound.length bound []
  | arrive {n remaining seen lane rest} : Arrivals bound (n + 1) remaining seen →
      remaining.Perm (lane :: rest) → Arrivals bound n rest (lane :: seen)

theorem allArrived {Lane} {bound remaining seen : List Lane}
    (h : Arrivals bound 0 remaining seen) : ∀ lane ∈ bound, lane ∈ seen := by
  have inv {n : Nat} {todo log : List Lane} (run : Arrivals bound n todo log) :
      todo.length = n ∧ ∀ l ∈ bound, l ∈ todo ∨ l ∈ log := by
    induction run with
    | init => simp
    | arrive prev perm ih =>
      obtain ⟨length, cover⟩ := ih
      constructor
      · have eq := perm.length_eq; simp at eq; omega
      · intro l hb
        rcases cover l hb with ht | hl
        · rcases List.mem_cons.mp (perm.mem_iff.mp ht) with rfl | rest
          · exact Or.inr (by simp)
          · exact Or.inl rest
        · exact Or.inr (List.mem_cons_of_mem _ hl)
  obtain ⟨length, cover⟩ := inv h
  have empty : remaining = [] := List.length_eq_zero_iff.mp length
  simpa [empty] using cover

/-- A counter without the role discipline can reach its target with a lane missing. -/
example : ([0, 0] : List Nat).length = 2 ∧ 1 ∉ ([0, 0] : List Nat) := by decide

end Warpdrive.Barrier
