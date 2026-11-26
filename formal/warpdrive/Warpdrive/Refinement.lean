import Warpdrive.Protocol

namespace Warpdrive

/-- Obligations for admitting one concrete execution to a proved plan. Neither
an annotation nor a trace supplies this structure. Concrete touches and writes
may be overapproximated, but an abstract ordering must hold concretely. -/
structure Realizes {E C P A B Q : Type} (actual : Memory E C P) (protects : P → P → Prop)
    (plan : Memory A B Q) (po : Order Q) (runs : E → Prop) (covers : A → Prop) where
  effect : E → A
  cell : C → B
  covered : ∀ e, runs e → covers (effect e)
  distinct : ∀ a b c, runs a → runs b → a ≠ b → actual.touches a c → actual.touches b c →
    (actual.writes a ∨ actual.writes b) → effect a ≠ effect b
  footprint : ∀ e c, runs e → actual.touches e c → plan.touches (effect e) (cell c)
  write : ∀ e, runs e → actual.writes e → plan.writes (effect e)
  sound : ∀ a b c, runs a → runs b → actual.touches a c → actual.touches b c →
    (actual.writes a ∨ actual.writes b) → po.before (plan.point (effect a)) (plan.point (effect b)) →
    protects (actual.point a) (actual.point b)

theorem Realizes.inheritSafety {E C P A B Q : Type} {actual : Memory E C P} {protects : P → P → Prop}
    {plan : Memory A B Q} {po : Order Q} {runs : E → Prop} {covers : A → Prop}
    (r : Realizes actual protects plan po runs covers) (safe : RaceFree plan po covers) :
    OrderedConflicts actual protects runs := by
  intro a b ha hb ne shared wr
  obtain ⟨c, ac, bc⟩ := shared
  have overlap := And.intro (r.footprint a c ha ac) (r.footprint b c hb bc)
  exact (safe _ _ (r.covered a ha) (r.covered b hb) (r.distinct a b c ha hb ne ac bc wr)
    ⟨r.cell c, overlap⟩ (wr.imp (r.write a ha) (r.write b hb))).imp
      (r.sound a b c ha hb ac bc wr) (r.sound b a c hb ha bc ac wr.symm)

end Warpdrive
