import Std

/-! Protocol contracts, not an instruction semantics. Instantiate once per compatible
ordering domain. Points can include synchronization milestones as well as effects. -/
namespace Warpdrive

structure Order (Point : Type) where
  before : Point → Point → Prop
  trans : ∀ {a b c}, before a b → before b c → before a c
  irrefl : ∀ a, ¬ before a a

structure Memory (Effect Cell Point : Type) where
  point : Effect → Point
  touches : Effect → Cell → Prop
  writes : Effect → Prop

variable {E C P : Type} (m : Memory E C P) (o : Order P)

/-- Cells are physical overlap units, not buffer names or logical tensor indices. -/
def OrderedConflicts (protects : P → P → Prop) (uses : E → Prop) : Prop :=
  ∀ a b, uses a → uses b → a ≠ b →
    (∃ c, m.touches a c ∧ m.touches b c) → (m.writes a ∨ m.writes b) →
    protects (m.point a) (m.point b) ∨ protects (m.point b) (m.point a)

/-- Abstract protocol paths compose; concrete PTX endpoint protection need not. -/
abbrev RaceFree (uses : E → Prop) := OrderedConflicts m o.before uses

/-- A local lease is either shared read-only or exclusive per physical cell.
The latter permits parallel writers to disjoint parts of one tile. -/
def Lease (uses : E → Prop) : Prop :=
  (∀ e, uses e → ¬ m.writes e) ∨
  (∀ a b c, uses a → uses b → m.touches a c → m.touches b c → a = b)

/-- Alternate producer and consumer leases on a single physical slot. Bound is
in leases, not parity or a fixed unroll depth. The final lease need not close. -/
structure Handoffs (uses : E → Prop) where
  count : Nat
  epoch : E → Nat
  opened : Nat → P
  closed : Nat → P
  bounded : ∀ e, uses e → epoch e < count
  starts : ∀ e, uses e → o.before (opened (epoch e)) (m.point e)
  ends : ∀ e, uses e → epoch e + 1 < count → o.before (m.point e) (closed (epoch e))
  span : ∀ i, i + 1 < count → o.before (opened i) (closed i)
  handoff : ∀ i, i + 1 < count → o.before (closed i) (opened (i + 1))

structure Slot (uses : E → Prop) extends Handoffs m o uses where
  lease : ∀ i, Lease m (fun e => uses e ∧ epoch e = i)

variable {m o} {uses : E → Prop}

private theorem between (s : Handoffs m o uses) {i j : Nat} (lt : i < j) (bound : j < s.count) :
    o.before (s.closed i) (s.opened j) := by
  induction j with
  | zero => omega
  | succ j ih =>
    by_cases eq : i = j
    · subst j; exact s.handoff i bound
    · exact o.trans (ih (by omega) (by omega))
        (o.trans (s.span j (by omega)) (s.handoff j bound))

/-- A mixed read/write lease can discharge its own intra-lease conflicts using
a domain-specific primitive. The ring then adds the cross-lease result. -/
theorem Handoffs.raceFree (s : Handoffs m o uses)
    (inside : ∀ i, RaceFree m o (fun e => uses e ∧ s.epoch e = i)) : RaceFree m o uses := by
  intro a b ha hb ne shared wr
  obtain ⟨c, ac, bc⟩ := shared
  have ordered (x y : E) (hx : uses x) (hy : uses y) (lt : s.epoch x < s.epoch y) :=
    have bound := s.bounded y hy
    o.trans (s.ends x hx (by omega)) (o.trans (between s lt bound) (s.starts y hy))
  rcases Nat.lt_trichotomy (s.epoch a) (s.epoch b) with lt | eq | gt
  · exact Or.inl (ordered a b ha hb lt)
  · exact inside _ a b ⟨ha, eq⟩ ⟨hb, rfl⟩ ne ⟨c, ac, bc⟩ wr
  · exact Or.inr (ordered b a hb ha gt)

/-- Read-only or single-access leases need no intra-lease ordering rule. -/
theorem Slot.raceFree (s : Slot m o uses) : RaceFree m o uses := by
  apply s.toHandoffs.raceFree
  intro i a b ha hb ne shared wr
  obtain ⟨c, ac, bc⟩ := shared
  rcases s.lease i with readOnly | single
  · exact False.elim (wr.elim (readOnly a ha) (readOnly b hb))
  · exact False.elim (ne (single a b c ha hb ac bc))

/-- Two independently proved components may share a kernel either by spatial
separation or by an ordered retirement point before the second component uses the alias. -/
inductive Separation (left right : E → Prop) : Prop where
  | disjoint (apart : ∀ a b c, left a → right b → m.touches a c → ¬ m.touches b c)
  | reuse (cut : P) (drained : ∀ a, left a → o.before (m.point a) cut)
      (acquired : ∀ b, right b → o.before cut (m.point b))

variable {left right : E → Prop}

theorem compose (l : RaceFree m o left) (r : RaceFree m o right)
    (sep : Separation (m := m) (o := o) left right) :
    RaceFree m o (fun e => left e ∨ right e) := by
  have cross (a b : E) (ha : left a) (hb : right b) (c : C)
      (ac : m.touches a c) (bc : m.touches b c) : o.before (m.point a) (m.point b) := by
    cases sep with
    | disjoint apart => exact False.elim (apart a b c ha hb ac bc)
    | reuse cut drained acquired => exact o.trans (drained a ha) (acquired b hb)
  intro a b ha hb ne shared wr
  obtain ⟨c, ac, bc⟩ := shared
  rcases ha with la | ra <;> rcases hb with lb | rb
  · exact l a b la lb ne ⟨c, ac, bc⟩ wr
  · exact Or.inl (cross a b la rb c ac bc)
  · exact Or.inr (cross b a lb ra c bc ac)
  · exact r a b ra rb ne ⟨c, ac, bc⟩ wr

end Warpdrive
