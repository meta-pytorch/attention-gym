import Warpdrive.Verified
import Warpdrive.Cert.Proof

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

open Cert (Event Effect Policy View Protects)
open FencePolicy (Side)

structure Use where
  event : Event
  side : Side
  effect : Effect

private def plan : Memory Use Unit Nat where
  point u := u.event.time
  touches _ _ := True
  writes u := u.effect.access.write = true

private def earlier : Order Nat := ⟨(· < ·), Nat.lt_trans, Nat.lt_irrefl⟩

/-- One component per physical payload cell. Discharge same-lease hazards
(e.g. distinct beats of one copy) by separation in 'conflict'. A lease plan
may be serialized; it is *not* PTX order. Only protection of the actual pair
by Tier 1 authorizes a concrete edge. -/
structure Channel (tr : List S.Event) (c : S.Cell) (P : Policy) (V : View) (s : Cert.State) where
  runs : Nat → Prop
  use : Nat → Use
  member : ∀ i, runs i → (use i).event ∈ s.tr
  write : ∀ i, runs i → (atCell tr c).writes i → plan.writes (use i)
  conflict : ∀ i j, runs i → runs j → i ≠ j → (plan.writes (use i) ∨ plan.writes (use j)) →
    Cert.Conflict V 0 (use i).side (use j).side (use i).effect (use j).effect (use i).event (use j).event
  transfer : ∀ i j, runs i → runs j → i ≠ j → (plan.writes (use i) ∨ plan.writes (use j)) →
    Protects P V s.tr 0 (use i).side (use i).effect (use j).effect (use i).event (use j).event →
    (use i).event.time < (use j).event.time ∧ S.orders tr i j

namespace Channel
variable {tr : List S.Event} {c : S.Cell} {P : Policy} {V : View} {s : Cert.State}

private theorem compare (p : Channel tr c P V s) (ok : V.check P = true) (reach : Cert.Reach V s)
    {i j} (a : p.runs i) (b : p.runs j) (ne : i ≠ j) (wr : plan.writes (p.use i) ∨ plan.writes (p.use j)) :
    ((p.use i).event.time < (p.use j).event.time ∧ S.orders tr i j) ∨
    ((p.use j).event.time < (p.use i).event.time ∧ S.orders tr j i) :=
  ((Cert.certContract _ _ ok).raceFree s reach _ (p.member _ a) _ (p.member _ b) _ _ _ _ _
    (p.conflict i j a b ne wr)).imp (p.transfer i j a b ne wr) (p.transfer j i b a ne.symm wr.symm)

def project (p : Channel tr c P V s) (ok : V.check P = true) (reach : Cert.Reach V s)
    {i j} (a : p.runs i) (b : p.runs j) : Projection tr c i j where
  Effect := Use
  Point := Nat
  plan := plan
  po := earlier
  runs := p.runs
  covers u := ∃ n, p.runs n ∧ p.use n = u
  left := a
  right := b
  realize := {
    effect := p.use
    cell := id
    covered := fun n h => ⟨n,h,rfl⟩
    footprint := by intros; trivial
    write := p.write
    distinct := by
      intro m n _ hm hn ne _ _ wr eq
      have o := (p.compare ok reach hm hn ne (wr.imp (p.write _ hm) (p.write _ hn))).imp And.left And.left
      rw [eq] at o
      exact o.elim (Nat.lt_irrefl _) (Nat.lt_irrefl _)
    sound := by
      intro m n _ hm hn _ _ wr lt
      change (p.use m).event.time < (p.use n).event.time at lt
      have ne : m ≠ n := by rintro rfl; exact Nat.lt_irrefl _ lt
      exact ((p.compare ok reach hm hn ne (wr.imp (p.write _ hm) (p.write _ hn))).resolve_right
        (fun h => Nat.lt_asymm lt h.1)).2 }
  primitive := by
    rintro _ _ ⟨m,hm,rfl⟩ ⟨n,hn,rfl⟩ ne _ wr
    exact (p.compare ok reach hm hn (fun h => ne (congrArg p.use h)) wr).imp And.left And.left

end Channel
end Warpdrive.Tier2
