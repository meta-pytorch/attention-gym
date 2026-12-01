import Warpdrive.MmaHandoff
import Warpdrive.MmaBytes

/-! Join a decoded SW128 descriptor to the *same occurrence* in the chronological
program. TMA/manifest offsets are relative to the arena; the swizzle uses absolute
CTA addresses. Checking the two tables separately would not establish this join. -/
namespace Warpdrive.MmaBinding
open MmaHandoff MmaBytes

def operand (b : Bool) : Operand := if b then .b else .a

def lookup (xs : List Binding) (t k : Nat) (b : Bool) : Option Binding :=
  xs[8*t + 2*k + (if b then 1 else 0)]?

/-- Read the stage from the MMA's raw operand in the program. The bound descriptor
must start in that very slab's box; its extent is in bytes, not rows. -/
def aligned (m : Manifest d) (root : Nat) (xs : List Binding) (t k : Nat) (b : Bool) : Bool :=
  match lookup xs t k b, m.readSlab? t k (operand b) with
  | some desc, some j =>
    let l := m.layout (operand b)
    decide (desc.check = true ∧ desc.fillBase = root + l.base + j.val*l.stride ∧
      128*desc.rows = l.width)
  | _, _ => false

theorem reads {m : Manifest d} {root : Nat} {xs : List Binding} {t k : Nat} {b : Bool}
    (ok : aligned m root xs t k b = true) {desc : Binding} (selected : lookup xs t k b = some desc)
    {byte : Nat} (hit : MmaBytes.MayRead desc.rows desc.descriptor byte) :
    m.MayRead t k (operand b) (byte-root) := by
  unfold aligned at ok
  rw [selected] at ok
  cases stage : m.readSlab? t k (operand b) with
  | none => simp [stage] at ok
  | some j =>
    simp only [stage, decide_eq_true_eq] at ok
    obtain ⟨checked, base, width⟩ := ok
    have bound := MmaBytes.boundReads (xs := [desc]) (by simpa using checked) (by simp) hit
    refine ⟨j, stage, ?_⟩
    unfold StageLayout.contains
    omega

end Warpdrive.MmaBinding
