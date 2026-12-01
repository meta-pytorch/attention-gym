import Warpdrive.ClusterTargets
import Warpdrive.CountRing
import Warpdrive.RingTail

/-! `PersistentGemm.ab` host plan → one producer CTA's counted ring → final EMPTY
sweep. Ticket identity is the MMA **group** whose leader commits, not a lane of
that group. See `PrimitiveContracts.md` for the remaining device obligations. -/
namespace Warpdrive.GemmRetirement
open ClusterTargets (Grid Group Axis)

/-- Observed host values in physical rank order (masks in leader-rank order).
No defaulting of missing elements is accepted by the plan comparison. -/
structure Plan where
  masks : List Nat
  counts : List (List Nat)
  tail : Bool
  deriving DecidableEq, Repr

variable {g : Grid}

def Plan.mask (a : Plan) (c : Group g) := a.masks[c.val]?.getD 0
def Plan.count (a : Plan) (p : Fin g.size) (j : Fin d) := (a.counts[p.val]?.getD [])[j.val]?.getD 0

def Plan.members (a : Plan) (p : Fin g.size) := (List.finRange g.groups).filter fun c =>
  (a.mask c).testBit p.val

abbrev Reader (a : Plan) (p : Fin g.size) := {c : Group g // c ∈ a.members p}

def Plan.binding (a : Plan) (p : Fin g.size) : JoinCounter.Binding (Reader a p) where
  members := (a.members p).attach
  total := List.mem_attach _
  unique := by
    have nd := ((JoinCounter.Binding.lanes g.groups).unique).filter (fun c => (a.mask c).testBit p.val)
    have mapped : ((a.members p).attach.map Subtype.val).Nodup := by simpa using nd
    exact (List.pairwise_map.mp mapped).imp (fun ne eq => ne (congrArg Subtype.val eq))

/-- Independent expected masks use the *intersection* of written CTAs with the
MMA's input CTAs. Only one ticket per consuming MMA group, even if it reads
both A and B or reads a peer CTA. -/
def expected (g : Grid) (depth : Nat) : Plan :=
  let masks := (List.finRange g.groups).map g.emptyMask
  let count (p : Fin g.size) := ((List.finRange g.groups).filter fun c => (g.emptyMask c).testBit p.val).length
  let remote := (List.finRange g.groups).any fun c => (List.finRange g.size).any fun p =>
    p.val != g.width * c.val && (g.emptyMask c).testBit p.val
  ⟨masks, (List.finRange g.size).map (fun p => List.replicate depth (count p)), remote⟩

private theorem mask_eq (ok : a = expected g d) (c : Group g) : a.mask c = g.emptyMask c := by
  subst a; simp [Plan.mask, expected, List.getElem?_eq_getElem, c.isLt]

private theorem counts_eq (ok : a = expected g d) (p : Fin g.size) :
    a.count p = (fun _ : Fin d => (a.binding p).members.length) := by
  funext j
  simp only [Plan.binding, List.length_attach, Plan.members, mask_eq ok]
  subst a; simp [Plan.count, expected, List.getElem?_eq_getElem, p.isLt, j.isLt]

/-- A reached copy to a CTA read by group `c` obliges that very group to pay
for this producer. Equal-sized masks pointing to different CTAs don't suffice. -/
theorem readerFor (ok : a = expected g d) {p dest : Fin g.size} {axis : Axis} {c : Group g}
    (copy : (g.copyMask axis p.val).testBit dest.val = true) (mma : dest.val / g.width = c.val) :
    c ∈ a.members p := by
  have key := ((ClusterTargets.copyMask_bit _ _ _ _).mp copy).2.2
  have bit := (ClusterTargets.emptyMask_bit g c p.val).mpr ⟨p.isLt, by cases axis <;> simp_all⟩
  exact List.mem_filter.mpr ⟨(JoinCounter.Binding.lanes _).total c, by simpa only [mask_eq ok] using bit⟩

/-- Readers may continue to run between tail polls. Each group return updates
the modeled numeric pending count; the join of all groups is not a wait guard. -/
inductive Sweep [DecidableEq R] (b : JoinCounter.Binding R) :
    List (JoinRing.Cursor d) → (Fin d → Nat) → JoinRing.State R d → JoinRing.State R d → Prop where
  | done (p s) : Sweep b [] p s s
  | poll {s es u c rest p q t} : CountRing.Run b p s es q u → RingTail.Stopped es →
      (u.slots c.stage).released % 2 ≠ RingTail.operand c → Sweep b rest q u t → Sweep b (c :: rest) p s t

private theorem Sweep.observes [DecidableEq R] [Inhabited R] {cs p s t} {b : JoinCounter.Binding R}
    (h : Sweep (d := d) b cs p s t) (r : CountRing.Represents b p s) : RingTail.Observes cs s t := by
  induction h with
  | done => exact .done _
  | poll run noNew pass _ ih =>
    obtain ⟨projected,now⟩ := run.refines r
    exact .poll projected noNew pass (ih now)

/-- For an affected CTA's real group identity, not merely for 'three arrivals':
if the manifest checks and the counted ring's final sweep returns, that group
has returned *every generation* taken on the physical slot. One physical
projection per producer; not a global cluster simulation or proof that the
MMA's actual SMEM reads have completed upon an inferred ticket. -/
theorem returnedForCopy [NeZero d] {a : Plan} (ok : a = expected g d)
    {p dest : Fin g.size} {c : Group g} {axis : Axis}
    (copy : (g.copyMask axis p.val).testBit dest.val = true) (mma : dest.val / g.width = c.val)
    {es remain s t} (body : CountRing.Run (a.binding p) (a.count p) (JoinRing.initial (d := d)) es remain s)
    (tail : Sweep (a.binding p) ((List.range d).map (RingTail.after s.producer)) remain s t) (j : Fin d) :
    (t.slots j).returned ⟨c,readerFor ok copy mma⟩ = (s.slots j).taken := by
  let reader : Reader a p := ⟨c, readerFor ok copy mma⟩
  letI : Inhabited (Reader a p) := ⟨reader⟩
  rw [counts_eq ok p] at body
  obtain ⟨ring,r⟩ := body.project
  exact (RingTail.drains ring (tail.observes r) j).2 reader

end Warpdrive.GemmRetirement
