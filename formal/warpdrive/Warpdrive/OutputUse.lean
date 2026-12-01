import Warpdrive.Storage

/-! Optional client contract for where a kernel's FP32 output stores land. The input is
`observedStores`: for each logical turn, in order, the element index of the one store an
extractor attributed to that turn. Everything below is arithmetic on that list and an
author-supplied `mapping` from turn to intended element. Ring safety is neither assumed nor
reproved: grants, visibility and reuse stay with the handoff contracts. Trusted, not proved:
that the list reflects the emitted stores, the values stored, and that the output root plus
these offsets is a live, non-wrapping device address range. -/
namespace Warpdrive.OutputUse

/-- FP32 element `slot` of one output root: byte offsets `[4 * slot, 4 * slot + 4)`. -/
def cell : StageLayout := ⟨0, 4, 4⟩

theorem cell_contains {slot byte : Nat} :
    cell.contains slot byte ↔ 4 * slot ≤ byte ∧ byte < 4 * slot + 4 := by
  simp [cell, StageLayout.contains, Nat.mul_comm]

/-- Every observed store targets an element of a `slots`-element output. -/
def InBounds (slots : Nat) (observedStores : List Nat) : Prop :=
  ∀ slot ∈ observedStores, slot < slots

/-- Each represented turn stored to the element the author's mapping names. Turns past the
end of the list are unconstrained; pair with a length fact to exclude missing turns. -/
def Follows (mapping : Nat → Nat) (observedStores : List Nat) : Prop :=
  ∀ turn slot, observedStores[turn]? = some slot → slot = mapping turn

/-- No two of the first `turns` turns are mapped to one element. Repeats can be intended
(an accumulating output), so this is a separate premise, used only by `Follows.disjoint`. -/
def InjectiveOn (mapping : Nat → Nat) (turns : Nat) : Prop :=
  ∀ i, i < turns → ∀ j, j < turns → mapping i = mapping j → i = j

theorem follows_iff {mapping : Nat → Nat} {observedStores : List Nat} :
    Follows mapping observedStores ↔
      observedStores = (List.range observedStores.length).map mapping := by
  constructor
  · intro placed
    apply List.ext_getElem (by simp)
    intro turn inside _
    simpa using placed turn _ (List.getElem?_eq_getElem inside)
  · intro eq turn slot seen
    rw [eq] at seen
    obtain ⟨inside, rfl⟩ := List.getElem?_eq_some_iff.mp seen
    simp

instance (slots : Nat) (observedStores : List Nat) : Decidable (InBounds slots observedStores) :=
  inferInstanceAs (Decidable (∀ slot ∈ observedStores, slot < slots))

instance (mapping : Nat → Nat) (observedStores : List Nat) :
    Decidable (Follows mapping observedStores) := decidable_of_iff _ follows_iff.symm

instance (mapping : Nat → Nat) (turns : Nat) : Decidable (InjectiveOn mapping turns) :=
  inferInstanceAs (Decidable (∀ i, i < turns → ∀ j, j < turns → mapping i = mapping j → i = j))

/-- A represented store's four bytes lie inside the `4 * slots`-byte output. -/
theorem InBounds.bytes {slots turn slot byte : Nat} {observedStores : List Nat}
    (ok : InBounds slots observedStores) (seen : observedStores[turn]? = some slot)
    (hit : cell.contains slot byte) :
    4 * slot ≤ byte ∧ byte < 4 * slot + 4 ∧ 4 * slot + 4 ≤ 4 * slots := by
  have := ok slot (List.mem_of_getElem? seen)
  have := cell_contains.mp hit
  omega

/-- Stores of two distinct represented turns share no byte when the mapping they follow
does not repeat an element. Says nothing about several stores within one turn. -/
theorem Follows.disjoint {mapping : Nat → Nat} {observedStores : List Nat} {i j a b byte : Nat}
    (placed : Follows mapping observedStores) (inj : InjectiveOn mapping observedStores.length)
    (distinct : i ≠ j) (left : observedStores[i]? = some a) (right : observedStores[j]? = some b)
    (hit : cell.contains a byte) : ¬ cell.contains b byte := by
  have ne : a ≠ b := fun eq => distinct <|
    inj i (List.getElem?_eq_some_iff.mp left).1 j (List.getElem?_eq_some_iff.mp right).1
      (by rw [← placed i a left, ← placed j b right, eq])
  intro other
  rcases Nat.lt_or_gt_of_ne ne with lt | gt
  · exact cell.apart (Nat.le_refl 4) lt hit other
  · exact cell.apart (Nat.le_refl 4) gt other hit

/-- One store per turn at the turn's own element, with as many turns as elements: every
store is in bounds and every element is stored by exactly one turn. -/
theorem Follows.identity {observedStores : List Nat} {slots : Nat}
    (placed : Follows id observedStores) (full : observedStores.length = slots) :
    InBounds slots observedStores ∧ ∀ slot, slot < slots →
      ∃ turn : Nat, observedStores[turn]? = some slot ∧
        ∀ other : Nat, observedStores[other]? = some slot → other = turn := by
  subst full
  have own {turn : Nat} (inside : turn < observedStores.length) : observedStores[turn] = turn :=
    placed turn _ (List.getElem?_eq_getElem inside)
  constructor
  · intro slot seen
    obtain ⟨turn, inside, rfl⟩ := List.mem_iff_getElem.mp seen
    rw [own inside]; exact inside
  · intro slot inside
    exact ⟨slot, by rw [List.getElem?_eq_getElem inside, own inside],
      fun other seen => (placed other slot seen).symm⟩

example : Follows id [0, 1, 2] ∧ InBounds 3 [0, 1, 2] := by decide

/-- In bounds is not placement: three stores to element 0 fit a three-element output, but
turns 1 and 2 missed their elements, which are never written. -/
example : InBounds 3 [0, 0, 0] ∧ ¬ Follows id [0, 0, 0] ∧ 1 ∉ [0, 0, 0] ∧ 2 ∉ [0, 0, 0] := by
  decide

/-- The mapping is the author's: a reversed, strided output is placed and disjoint, while
an intended repeat is placed but offers no disjointness. -/
example : Follows (fun turn => 4 - 2 * turn) [4, 2, 0] ∧ InBounds 5 [4, 2, 0] ∧
    InjectiveOn (fun turn => 4 - 2 * turn) 3 ∧
    Follows (· % 2) [0, 1, 0] ∧ ¬ InjectiveOn (· % 2) 3 := by decide

end Warpdrive.OutputUse
