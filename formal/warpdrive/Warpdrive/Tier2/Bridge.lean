import Warpdrive.Verified

/-! The coarse trace memory charges an engine beat's write to *all* its cells.
Project to the actual conflicting byte first. An exemption must be true of the
whole pair: two atomic payments can also conflict on a payload byte. -/
namespace Warpdrive.Tier2
open Verified

variable {S : Semantics}

def atCell (tr : List S.Event) (c : S.Cell) : Memory Nat Unit Nat where
  point i := i
  touches i _ := ∃ h : i < tr.length, Accesses S tr[i] c
  writes i := ∃ h : i < tr.length, S.writes tr[i] c

/-- A component of a trace, with its own protocol order. The realization still
has to be sound in the *whole* trace. -/
structure Projection (tr : List S.Event) (c : S.Cell) (i j : Nat) where
  Effect : Type
  Point : Type
  plan : Memory Effect Unit Point
  po : Order Point
  runs : Nat → Prop
  covers : Effect → Prop
  left : runs i
  right : runs j
  realize : Realizes (atCell tr c) (S.orders tr) plan po runs covers
  primitive : Warpdrive.RaceFree plan po covers

/-- Cell-indexed variant of Verified.raceFree_of_realizes. Init publication
can be proved directly; payload handoffs use a protocol projection. -/
theorem raceFree_of_cells {k : S.Program} {C : Contract S}
    (lift : ∀ l s tr, C.domain l → Reach S k l s tr → ∀ i j (hi : i < tr.length) (hj : j < tr.length),
      i ≠ j → ∀ c, Accesses S tr[i] c → Accesses S tr[j] c → (S.writes tr[i] c ∨ S.writes tr[j] c) →
      S.exempt tr i j ∨ S.orders tr i j ∨ S.orders tr j i ∨ Nonempty (Projection tr c i j)) :
    Verified.RaceFree k C := by
  rintro l s tr dom reach i j ⟨hi,hj,ne,c,ai,aj,w⟩
  rcases lift l s tr dom reach i j hi hj ne c ai aj w with ex | f | b | p
  · exact .inl ex
  · exact .inr (.inl f)
  · exact .inr (.inr b)
  obtain ⟨p⟩ := p
  exact .inr (p.realize.inheritSafety p.primitive i j p.left p.right ne
    ⟨(), ⟨hi,ai⟩, ⟨hj,aj⟩⟩ (w.imp (fun h => ⟨hi,h⟩) (fun h => ⟨hj,h⟩)))

end Warpdrive.Tier2
