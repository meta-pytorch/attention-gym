import Warpdrive.TmaOrder

namespace Warpdrive.TmaPayload
open TmaOrder

/-- Scalar payload effects of one elected 64×64 BF16 transfer and the two
lane-zero loads. Offsets are relative to the beginning of the stage allocation;
FULL/EMPTY, descriptor storage, global source and result are not included. -/
inductive Op where
  | fill (element : Fin 4096) | first | last
  deriving DecidableEq

structure Access where
  tile : Nat
  op : Op
  deriving DecidableEq

def Access.plan (a : Access) : TmaToy.Effect := ⟨a.tile, match a.op with
  | .fill _ => .fill | .first => .first | .last => .last⟩

def Access.element (a : Access) : Nat := match a.op with
  | .fill i => i.val | .first => 0 | .last => 4095

def Access.node (a : Access) : Node := ⟨a.tile / 2, match a.op with
  | .fill _ => .write | .first => .first | .last => .last⟩

def Access.offset (a : Access) := 8192 * (a.tile % 2) + 2 * a.element

def scalar : Memory Access Nat Access where
  point a := a
  touches a c := a.offset ≤ c ∧ c < a.offset + 2
  writes a := match a.op with | .fill _ => True | _ => False

private theorem below (a : Access) : a.element < 4096 := by
  cases a with | mk _ op => cases op <;> simp [Access.element]

private theorem precise {a b : Access} {c : Nat} (ha : scalar.touches a c) (hb : scalar.touches b c) :
    a.tile % 2 = b.tile % 2 ∧ a.element = b.element := by
  have := below a; have := below b
  simp only [scalar, Access.offset] at ha hb
  omega

private theorem covered {a : Access} {c : Nat} (h : scalar.touches a c) :
    (TmaToy.memory id).touches a.plan c := by
  cases a with | mk t op =>
    cases op <;> simp_all [scalar, TmaToy.memory, Access.offset, Access.plan, Access.element, TmaToy.slot] <;> omega

private theorem noCollapse {a b : Access} {c : Nat} (ha : scalar.touches a c) (hb : scalar.touches b c)
    (eq : a.plan = b.plan) : a = b := by
  have same := (precise ha hb).2
  cases a with | mk t op =>
    cases b with | mk u oq =>
      cases op <;> cases oq <;> simp_all [Access.plan, Access.element, Fin.ext_iff]

private def clock (e : TmaToy.Effect) := 3 * TmaToy.leaseIdx e + 1
private def ltOrder : Order Nat := ⟨(· < ·), Nat.lt_trans, Nat.lt_irrefl⟩

/-- Construct the previously hypothetical abstract bookends from logical
lease indices. This order only becomes meaningful for a conflicting real pair
after the separate instruction-level certificate below; it is not GPU time. -/
private def handoffs (tiles : Nat) (stage : Fin 2) : Handoffs (TmaToy.memory clock) ltOrder
    (fun e => e.tile < tiles ∧ TmaToy.slot e = stage.val) where
  count := 2 * tiles
  epoch := TmaToy.leaseIdx
  opened i := 3 * i
  closed i := 3 * i + 2
  bounded := by
    intro e h
    obtain ⟨bound, _⟩ := h
    simp only [TmaToy.leaseIdx]; split <;> omega
  starts _ _ := by simp [TmaToy.memory, ltOrder, clock]
  ends _ _ _ := by simp [TmaToy.memory, ltOrder, clock]
  span _ _ := by simp [ltOrder]
  handoff _ _ := by simp [ltOrder]; omega

/-- One common physical element, one physical slot, and an endpoint-specific
ordering certificate. No order is inferred between disjoint slots. -/
def Certified (fenced : Bool) (a b : Access) := a.tile % 2 = b.tile % 2 ∧
  a.element = b.element ∧ Certificate fenced a.node b.node

private theorem certify {a b : Access} {c : Nat} (ha : scalar.touches a c) (hb : scalar.touches b c)
    (wr : scalar.writes a ∨ scalar.writes b) (lt : clock a.plan < clock b.plan) : Certified true a b := by
  obtain ⟨slot, element⟩ := precise ha hb
  refine ⟨slot, element, ?_⟩
  cases a with | mk t op => cases b with | mk u oq =>
    cases op <;> cases oq <;> simp_all [clock, TmaToy.leaseIdx, Access.plan, scalar, Access.node]
    all_goals first | exact writesOrdered (by omega) | exact readReturned (r := .first) (by omega) |
      exact readReturned (r := .last) (by omega) | exact readPublished (r := .first) (by omega) |
      exact readPublished (r := .last) (by omega)

/-- Every represented conflict in any subset of a finite tile prefix has a
certificate. The subset need not reach the epilogue. To interpret the paths,
prove that the predecessors of every executed endpoint occurred and carry the
instruction-specific protection. A syntactic path alone is not such a proof. -/
theorem certifiedPrefix (tiles : Nat) (runs : Access → Prop) (bounded : ∀ a, runs a → a.tile < tiles) :
    OrderedConflicts scalar (Certified true) runs := by
  have planSafe := TmaToy.payloadSafe ltOrder clock tiles (handoffs tiles) (by intros; rfl)
  apply Realizes.inheritSafety (plan := TmaToy.memory clock) (po := ltOrder) _ planSafe
  exact {
    effect := Access.plan, cell := id, covered := bounded
    footprint := fun _ _ _ => covered
    distinct := fun _ _ _ _ _ ne ac bc _ eq => ne (noCollapse ac bc eq)
    write := by rintro ⟨t, op⟩ _ w; cases op <;> simp_all [scalar, TmaToy.memory, Access.plan]
    sound := fun _ _ _ _ _ ac bc wr lt => certify ac bc wr lt }

end Warpdrive.TmaPayload
