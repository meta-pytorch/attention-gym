import Warpdrive.SmemStages.Spec

namespace Warpdrive.SmemStages
open SmemPlan

private theorem position {v : View} {m : Mode} {i : Nat} {r : Span}
    (stage : v.layout.stage = [m]) (ok : v.span? i = some r) :
    r.lo = v.root.base + i * (m.stride * v.dtype.bytes) ∧
    r.hi ≤ r.lo + m.stride * v.dtype.bytes := by
  simp only [View.span?, stage] at ok
  split at ok <;> try contradiction
  cases ok
  exact ⟨rfl, Nat.add_le_add_left (by omega) _⟩

theorem stageContract : StageContract := by
  intro v m align h
  constructor
  · intro i hi
    let step := m.stride * v.dtype.bytes
    let width := (maxOffset v.layout.tile + 1) * v.dtype.bytes
    let lo := v.root.base + i * step
    have pos : 0 < width := Nat.mul_pos (Nat.succ_pos _) (by cases v.dtype <;> decide)
    have pitch : width ≤ step := Nat.mul_le_mul_right _ h.pitch
    have aligned : align ∣ lo := Nat.dvd_add h.base (Nat.dvd_mul_left_of_dvd h.step i)
    have bound : lo + width ≤ v.root.base + v.root.bytes := by
      have fit := h.fit
      simp only [Slice.bytes, h.stage, maxOffset, Nat.add_zero] at fit
      rw [Nat.add_mul, Nat.mul_assoc] at fit
      have := Nat.mul_le_mul_right step (show i ≤ m.extent - 1 by omega)
      dsimp only [lo, width, step] at *
      omega
    have sw : v.layout.swizzle.admits lo (lo + width) v.root.base v.dtype = true := by
      have guard := h.swizzle
      cases eq : v.layout.swizzle <;> rw [eq] at guard
      · rfl
      · obtain ⟨block, size, elem⟩ := guard
        have start := Nat.dvd_trans block aligned
        simp only [Swizzle.admits, Bool.and_eq_true, decide_eq_true_eq]
        exact ⟨⟨Nat.mod_eq_zero_of_dvd start, Nat.mod_eq_zero_of_dvd (Nat.dvd_add start size)⟩,
          Nat.mod_eq_zero_of_dvd elem⟩
      · contradiction
    have ok : v.span? i = some ⟨lo, lo + width⟩ := by
      simp only [View.span?, h.stage]
      exact if_pos ⟨hi, pos, pitch, bound, sw⟩
    exact ⟨_, ok, aligned, Nat.le_add_right .., Nat.lt_add_of_pos_right pos, bound,
      fun _ touch => (v.span_sound ok touch).1⟩
  · intro i j r s lt first second
    obtain ⟨start, stop⟩ := position h.stage first
    rw [(position h.stage second).1]
    rw [start, Nat.add_assoc, ← Nat.succ_mul] at stop
    exact Nat.le_trans stop (Nat.add_le_add_left (Nat.mul_le_mul_right _ lt) _)
  · intro i hi
    simp [View.span?, h.stage, Nat.not_lt.mpr hi]

#print axioms stageContract

end Warpdrive.SmemStages
