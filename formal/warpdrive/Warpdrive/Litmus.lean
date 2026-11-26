import Warpdrive.Protocol

namespace Warpdrive.Litmus

inductive Use where
  | fill (round : Nat)
  | load (round lane : Nat)
  deriving DecidableEq

def leaseIndex : Use → Nat
  | .fill n => 2 * n
  | .load n _ => 2 * n + 1

private def memory : Memory Use Unit Nat where
  point e := 3 * leaseIndex e + 1
  touches := fun _ _ => True
  writes e := match e with | .fill _ => True | .load _ _ => False

/-- A missing edge splits the chain; point numbers alone imply no ordering. -/
private def chain (edge : Nat → Prop) : Order Nat where
  before x y := x < y ∧ ∀ k, x ≤ k → k < y → edge k
  irrefl _ h := Nat.lt_irrefl _ h.1
  trans := by
    intro x y z xy yz
    refine ⟨Nat.lt_trans xy.1 yz.1, ?_⟩
    intro k xk kz
    by_cases ky : k < y
    · exact xy.2 k xk ky
    · exact yz.2 k (by omega) kz

private def inPrefix (count : Nat) (e : Use) := leaseIndex e < count

private def joined (count : Nat) : Slot memory (chain fun _ => True) (inPrefix count) where
  count := count
  epoch := leaseIndex
  opened i := 3 * i
  closed i := 3 * i + 2
  bounded _ h := h
  starts e _ := ⟨by dsimp [memory]; omega, by simp⟩
  ends e _ _ := ⟨by dsimp [memory]; omega, by simp⟩
  span i _ := ⟨by omega, by simp⟩
  handoff i _ := ⟨by omega, by simp⟩
  lease i := by
    by_cases even : i % 2 = 0
    · right
      intro a b _ ha hb _ _
      obtain ⟨_, ea⟩ := ha
      obtain ⟨_, eb⟩ := hb
      cases a <;> cases b <;> simp_all [leaseIndex] <;> omega
    · left
      intro e he
      obtain ⟨_, eq⟩ := he
      cases e <;> simp_all [leaseIndex, memory] <;> omega

/-- Any finite prefix of leases, with arbitrarily many readers. Readers of
one lease need not precede one another. -/
example (count : Nat) : RaceFree memory (chain fun _ => True) (inPrefix count) :=
  (joined count).raceFree

private theorem gap (a b : Use) (k : Nat) (ne : a ≠ b) (w : memory.writes a ∨ memory.writes b)
    (left : memory.point a ≤ k) (right : k < memory.point b) :
    ¬ RaceFree memory (chain (· ≠ k)) (fun _ => True) := by
  intro safe
  rcases safe a b trivial trivial ne ⟨(), trivial, trivial⟩ w with ab | ba
  · exact ab.2 k left right rfl
  · have := ba.1; omega

/-- Dropping FULL breaks publication (fill 0 versus a reader of 0). -/
example : ¬ RaceFree memory (chain (· ≠ 2)) (fun _ => True) :=
  gap (.fill 0) (.load 0 7) 2 (by decide) (Or.inl trivial) (by decide) (by decide)

/-- Dropping EMPTY breaks reuse (a late reader of 0 versus fill 1), even
though the publication edge is still available. -/
example : ¬ RaceFree memory (chain (· ≠ 5)) (fun _ => True) :=
  gap (.load 0 7) (.fill 1) 5 (by decide) (Or.inr trivial) (by decide) (by decide)

/-- Keep every control handoff in the abstract plan, but withhold cross-proxy
endpoint protection for the read at point 4 and refill at point 7. The plan
remains safe; the pairwise refinement fails. This is not a PTX execution model. -/
private def withoutProxy (a b : Nat) := a < b ∧ ¬ (a = 4 ∧ b = 7)

example : RaceFree memory (chain fun _ => True) (inPrefix 3) ∧
    withoutProxy 4 5 ∧ withoutProxy 5 7 ∧ ¬ OrderedConflicts memory withoutProxy (inPrefix 3) := by
  refine ⟨(joined 3).raceFree, by simp [withoutProxy], by simp [withoutProxy], ?_⟩
  intro safe
  have bad := safe (.load 0 7) (.fill 1) (by simp [inPrefix, leaseIndex]) (by simp [inPrefix, leaseIndex])
    (by decide) ⟨(), trivial, trivial⟩ (Or.inr trivial)
  simp [withoutProxy, memory, leaseIndex] at bad

end Warpdrive.Litmus
