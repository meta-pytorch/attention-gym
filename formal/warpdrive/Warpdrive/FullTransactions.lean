import Std

/-! A FULL phase armed once for multiple TMA transactions, notably A+B in
JointGemm. Each expected transaction has a distinct issue ticket (occurrences,
not just sizes). Completion consumes that issued ticket, in *any* order. The
signed hardware byte counter is modeled separately from both ghost inventories.
This is pre-reset accounting; valid byte sizes, no overflow, issuer election and
matching of each descriptor/barrier/phase must be established by the lowering. -/
namespace Warpdrive.FullTransactions

private def total {T : Type} (bytes : T → Nat) (xs : List T) : Nat := (xs.map bytes).sum

private theorem splitTotal {T : Type} (bytes : T → Nat) {xs : List T} {x rest}
    (perm : xs.Perm (x :: rest)) : total bytes xs = bytes x + total bytes rest := by
  have eq {l m : List T} (h : l.Perm m) : total bytes l = total bytes m := by
    induction h with
    | nil => rfl
    | cons _ _ ih => simpa [total] using ih
    | swap => simp [total]; omega
    | trans _ _ ih jh => exact ih.trans jh
  exact eq perm

/-- Unissued and in-flight tickets are ghost state; hardware only observes
one pending arrival and a signed tx-count. -/
inductive Phase {T : Type} (bytes : T → Nat) (expected : List T) (declared : Nat) :
    Bool → Int → List T → List T → Prop where
  | init : Phase bytes expected declared false 0 expected []
  | arm {tx todo live} : Phase bytes expected declared false tx todo live →
      Phase bytes expected declared true (tx + declared) todo live
  | issue {armed tx todo live x rest} : Phase bytes expected declared armed tx todo live →
      todo.Perm (x :: rest) → Phase bytes expected declared armed tx rest (x :: live)
  | complete {armed tx todo live x rest} : Phase bytes expected declared armed tx todo live →
      live.Perm (x :: rest) → Phase bytes expected declared armed (tx - bytes x) todo rest

/-- Counting bytes is a conservation law, not a per-copy ordering proof. It
remains true even when the host declaration is wrong. -/
theorem balance {T : Type} {bytes : T → Nat} {expected declared armed tx todo live}
    (p : Phase bytes expected declared armed tx todo live) :
    tx + total bytes expected = (if armed then (declared : Int) else 0) + total bytes todo + total bytes live := by
  induction p with
  | init => simp [total]
  | arm _ ih => simp only [Bool.false_eq_true,if_false,Int.zero_add] at ih; simp; omega
  | issue _ perm ih => have := splitTotal bytes perm; simp [total] at *; omega
  | complete _ perm ih => have := splitTotal bytes perm; omega

private theorem emptyOfZero {T : Type} {bytes : T → Nat} (positive : ∀ x, 0 < bytes x) {xs : List T}
    (h : total bytes xs = 0) : xs = [] := by
  cases xs with
  | nil => rfl
  | cons x xs => have := positive x; simp [total] at h; omega

/-- With the right total and positive transactions, physical FULL readiness
implies that *every* transaction was both issued and completed (not just one).
There is no assumption that the producer arms before completion. -/
theorem ready_iff {T : Type} {bytes : T → Nat} {expected declared armed tx todo live}
    (p : Phase bytes expected declared armed tx todo live) (positive : ∀ x, 0 < bytes x)
    (exactBytes : declared = total bytes expected) :
    (armed = true ∧ tx = 0) ↔ (armed = true ∧ todo = [] ∧ live = []) := by
  have inv := balance p
  constructor
  · rintro ⟨rfl,rfl⟩
    simp only [if_true, Int.zero_add] at inv
    exact ⟨rfl, emptyOfZero positive (by omega), emptyOfZero positive (by omega)⟩
  · rintro ⟨rfl,rfl,rfl⟩; simp [total,exactBytes] at inv; exact ⟨rfl,by omega⟩

namespace JointGemm
inductive Copy where | a | b deriving DecidableEq

def bytes : Copy → Nat | .a => 16384 | .b => 8192

private def mkLive (d : Nat) : Phase bytes [.a,.b] d false 0 [] [.b,.a] :=
  .issue (.issue .init (.refl _)) (.refl _)

/-- Both transactions may finish before the elected lane arms the phase. -/
theorem correctBytes : Phase bytes [.a,.b] 24576 true 0 [] [] :=
  .arm (.complete (.complete (mkLive 24576) (.refl _)) (.refl _))

/-- If only B's bytes are declared, B completes first and enables FULL with
A still in flight. Both cases use identical transaction identities. -/
theorem shortCount : Phase bytes [.a,.b] 8192 true 0 [] [.a] :=
  .complete (.arm (mkLive 8192)) (.refl _)

/-- With too many bytes, all effects have completed but FULL never becomes
ready on these actions alone. -/
theorem excessBytes : Phase bytes [.a,.b] 24592 true 16 [] [] :=
  .arm (.complete (.complete (mkLive 24592) (.refl _)) (.refl _))

end JointGemm
end Warpdrive.FullTransactions
