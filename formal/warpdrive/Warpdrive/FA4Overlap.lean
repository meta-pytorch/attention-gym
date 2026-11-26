import Warpdrive.JoinRing
import Warpdrive.SmemPlan

/-! Compose actual default FA4 K/V swizzled geometry with the temporal ring
contract. K,V are *not* disjoint resources. This result applies only to the
modeled bytes of the views and to the admitted stage protocol. In particular,
it does not derive the SMEM-read completion semantics of tcgen05.commit. -/
namespace Warpdrive.FA4Overlap

inductive Tile where | k | v deriving DecidableEq

def Tile.view (base : Nat) : Tile → SmemPlan.View
  | .k => SmemPlan.FA4.k base | .v => SmemPlan.FA4.v base

/-- The two K/V exchanges per block alternate. With odd ring depth three,
consecutive generations of the *same* slot carry opposite tensor identities. -/
def kind (n : Nat) := if n % 2 = 0 then Tile.k else .v

theorem changesName (i : Nat) : kind (i + 3) ≠ kind i := by
  unfold kind; split <;> split <;> simp_all <;> omega

private theorem covered {base j byte x} (align : base % 1024 = 0) (h : (Tile.view base x).touches j.val byte) :
    (StageLayout.mk base 32768 32768).contains (j : Fin 3).val byte := by
  have spans := SmemPlan.FA4.kv_spans align j
  cases x with
  | k => exact ((SmemPlan.FA4.k base).span_sound spans.1 h).1
  | v => exact ((SmemPlan.FA4.v base).span_sound spans.2 h).1

/-- Even if the first instruction uses K and the second V, an actual shared
byte forces the same physical stage; the matched FULL/EMPTY path for that
stage is supplied by the ring. The actual MMA endpoint is one logical ticket. -/
theorem kvHandoff {s t xs mid} {a b : JoinRing.Command Unit 3} {base byte : Nat} {x y : Tile}
    (align : base % 1024 = 0) (pre : JoinRing.Run JoinRing.initial xs s) (first : JoinRing.enabled s a)
    (between : JoinRing.Run (JoinRing.advance s a) mid t) (last : JoinRing.enabled t b)
    (pair : Fanout.Hazard a.op b.op)
    (left : (Tile.view base x).touches a.stage.val byte) (right : (Tile.view base y).touches b.stage.val byte) :
    a.stage = b.stage ∧ Fanout.Evidence (JoinRing.stageTrace a.stage mid) (JoinRing.label s a).event (JoinRing.label t b).event :=
  JoinRing.sharedCell pre first between last pair ⟨base,32768,32768⟩ (Nat.le_refl _) (covered align left) (covered align right)

end Warpdrive.FA4Overlap
