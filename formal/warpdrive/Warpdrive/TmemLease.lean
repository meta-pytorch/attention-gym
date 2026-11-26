import Warpdrive.TmemPlan

/-! The two mixed leases in the default FA4 S/P protocol. This is the TMEM
payload, not a claim about async accesses to MMA's SMEM operands. PTX 9.4
§9.7.18.6.2 orders particular *operands*, not two whole instructions. -/
namespace Warpdrive.TmemLease

abbrev Row := Fin 128
abbrev Column := Fin 128
abbrev Cell := Row × Column

inductive Access where
  | pvA | qkD | loadS (row : Row) | storeP (row : Row)
  deriving DecidableEq

def memory : Memory Access Cell Access where
  point := id
  writes a := match a with | .qkD | .storeP _ => True | _ => False
  touches a c := match a with
    | .pvA => 64 ≤ c.2.val
    | .qkD => True
    | .loadS row => c.1 = row
    | .storeP row => c.1 = row ∧ 64 ≤ c.2.val

def producer : Access → Prop | .pvA | .qkD => True | _ => False
def softmax : Access → Prop | .loadS _ | .storeP _ => True | _ => False

/-- Separate proof obligations for the two PTX table entries. Constructor
guards cannot be replaced by tile reuse, same CTA, or just source order. -/
structure Issue where
  warp : Nat
  seq : Nat
  group : Fin 2 -- encoding of cta_group (ONE or TWO)

inductive Paired (issue : Access → Issue) : Access → Access → Prop where
  | mma : (issue .pvA).warp = (issue .qkD).warp → (issue .pvA).group = (issue .qkD).group →
      (issue .pvA).seq < (issue .qkD).seq → Paired issue .pvA .qkD
  | soft (row : Row) : (issue (.loadS row)).warp = (issue (.storeP row)).warp →
      (issue (.loadS row)).seq < (issue (.storeP row)).seq → Paired issue (.loadS row) (.storeP row)

/-- These are positive certificates for the supported subset (single issuer or
converged warp issuing .sync.aligned operations in warp-uniform order).
Distinct rows have no conflict even when issued by distinct warps. -/
theorem producerPairs {issue} (pair : Paired issue .pvA .qkD) :
    OrderedConflicts memory (Paired issue) producer := by
  intro a b ha hb ne _ _
  cases a <;> cases b <;> simp_all [producer, memory]

theorem softmaxPairs {issue} (pair : ∀ row, Paired issue (.loadS row) (.storeP row)) :
    OrderedConflicts memory (Paired issue) softmax := by
  intro a b ha hb ne overlap writes
  obtain ⟨⟨row,col⟩, ta, tb⟩ := overlap
  cases a <;> cases b <;> simp_all [softmax, memory]

/-- Map one lease's local column coordinate to the allocation-relative plan.
PV and the store use P's true alias; QK and the load use the entire S slot. -/
def physical (s : Fin 2) (c : Cell) : TmemPlan.Cell := (c.1, 128 * s.val + c.2.val)

theorem planFootprint (s : Fin 2) (a : Access) (c : Cell) : memory.touches a c ↔
    match a with
    | .pvA => TmemPlan.FA4.p.covers s.val TmemPlan.ummaLanes (physical s c)
    | .qkD => TmemPlan.FA4.s.covers s.val TmemPlan.ummaLanes (physical s c)
    | .loadS r => TmemPlan.FA4.s.covers s.val (· = r) (physical s c)
    | .storeP r => TmemPlan.FA4.p.covers s.val (· = r) (physical s c) := by
  have bound := c.2.isLt
  cases a <;> simp [memory, physical, TmemPlan.View.covers, TmemPlan.FA4.s, TmemPlan.FA4.p,
    TmemPlan.View.sub, TmemPlan.Region.view, TmemPlan.View.layout, TmemPlan.ummaLanes,
    StageLayout.contains, Nat.mul_comm, s.isLt] <;> omega

/-- One abstract access kind per row and epoch, not one record per emitted
instruction. Mapping several instructions to it requires a conflict-preserving
refinement (or finer effect IDs); this file does not perform that extraction. -/
structure Occurrence where
  epoch : Nat
  access : Access

def payload {P} (point : Occurrence → P) : Memory Occurrence Cell P where
  point := point
  touches a := memory.touches a.access
  writes a := memory.writes a.access

/-- Ring handoffs compose with the two intra-lease rules. Concrete lowering
must establish each named operand ordering; this is not a TMEM drain proof. -/
theorem slotSafe {P : Type} (order : Order P) (point : Occurrence → P) (uses : Occurrence → Prop)
    (s : Handoffs (payload point) order uses) (epoch : ∀ a, s.epoch a = a.epoch)
    (issue : Nat → Access → Issue)
    (roles : ∀ i, (∀ a, uses ⟨i,a⟩ → producer a) ∨ (∀ a, uses ⟨i,a⟩ → softmax a))
    (mma : ∀ i, Paired (issue i) .pvA .qkD)
    (soft : ∀ i r, Paired (issue i) (.loadS r) (.storeP r))
    (sound : ∀ {i a b}, Paired (issue i) a b → order.before (point ⟨i,a⟩) (point ⟨i,b⟩)) :
    RaceFree (payload point) order uses := by
  apply s.raceFree
  rintro i ⟨ea,a⟩ ⟨eb,b⟩ ⟨ha, za⟩ ⟨hb, zb⟩ ne shared wr
  simp only [epoch] at za zb; subst ea; subst eb
  have ab : a ≠ b := fun h => ne (h ▸ rfl)
  have paired : Paired (issue i) a b ∨ Paired (issue i) b a := by
    rcases roles i with prod | cons
    · exact producerPairs (mma i) a b (prod a ha) (prod b hb) ab shared wr
    · exact softmaxPairs (soft i) a b (cons a ha) (cons b hb) ab shared wr
  exact paired.imp sound sound

/-- No D-write → A-read pipelining rule: issuing QK before PV in one lease
leaves an actual overlapping cell without an intra-lease certificate. -/
theorem qkBeforePv {issue} (wrong : (issue .qkD).seq ≤ (issue .pvA).seq) :
    ¬ OrderedConflicts memory (Paired issue) producer := by
  intro safe
  have overlap : ∃ c, memory.touches .pvA c ∧ memory.touches .qkD c := ⟨(0,64), by change 64 ≤ 64; decide, trivial⟩
  rcases safe .pvA .qkD trivial trivial (by decide) overlap (.inr trivial) with fwd | rev
  · cases fwd; omega
  · cases rev

end Warpdrive.TmemLease
