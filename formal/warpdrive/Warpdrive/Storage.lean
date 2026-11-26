import Warpdrive.Protocol

namespace Warpdrive

/-- Half-open physical intervals relative to one root; no root capacity or bounds proof.
Units are bytes for SMEM, or columns within a fixed TMEM lane domain. An adapter
must justify this bound on actual touches, including swizzles and vector widths. -/
structure StageLayout where
  base : Nat
  stride : Nat
  width : Nat

def StageLayout.contains (layout : StageLayout) (stage addr : Nat) : Prop :=
  layout.base + stage * layout.stride ≤ addr ∧
    addr < layout.base + stage * layout.stride + layout.width

theorem StageLayout.apart (layout : StageLayout) (fits : layout.width ≤ layout.stride)
    {i j addr : Nat} (lt : i < j) (a : layout.contains i addr) : ¬ layout.contains j addr := by
  intro b
  have step := Nat.mul_le_mul_right layout.stride (Nat.succ_le_of_lt lt)
  rw [Nat.succ_mul] at step
  unfold contains at a b
  omega

/-- Derive the spatial composition premise from a layout once; kernels only
supply coverage of their effects by the two assigned views. -/
theorem StageLayout.separate {E C P : Type} {m : Memory E C P} {o : Order P}
    (layout : StageLayout) (addr : C → Nat) {left right : E → Prop} {i j : Nat}
    (fits : layout.width ≤ layout.stride) (lt : i < j)
    (coversL : ∀ e c, left e → m.touches e c → layout.contains i (addr c))
    (coversR : ∀ e c, right e → m.touches e c → layout.contains j (addr c)) :
    Separation (m := m) (o := o) left right :=
  .disjoint fun a b c ha hb ac bc => layout.apart fits lt (coversL a c ha ac) (coversR b c hb bc)

/-- Distinct stage numbers do not rescue an overlapping physical layout. -/
example : let bad : StageLayout := ⟨0, 4, 8⟩
    bad.contains 0 4 ∧ bad.contains 1 4 := by simp [StageLayout.contains]

end Warpdrive
