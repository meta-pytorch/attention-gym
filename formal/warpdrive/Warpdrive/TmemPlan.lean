import Warpdrive.Storage

/-! Spatial semantics of `attn_gym/warpdrive/tmem.py`, relative to one TMEM allocation.
A cell is a physical lane and an FP32 column, not a logical tensor element. These are
footprints of declared views, not evidence about instructions, handoffs, or lifetimes. -/

namespace Warpdrive.TmemPlan

structure Region where
  base : Nat
  cols : Nat
  slots : Nat
  deriving DecidableEq, Repr

def Region.stop (r : Region) := r.base + r.slots * r.cols

def Region.layout (r : Region) : StageLayout := ⟨r.base, r.cols, r.cols⟩

/-- A resolved view keeps the root region even when its immediate parent is another alias. -/
structure View where
  root : Region
  offset : Nat
  cols : Nat
  fits : offset + cols ≤ root.cols

def Region.view (r : Region) : View := ⟨r, 0, r.cols, by simp⟩

def View.sub (v : View) (off width : Nat) (h : off + width ≤ v.cols) : View :=
  ⟨v.root, v.offset + off, width, by have := v.fits; omega⟩

def View.layout (v : View) : StageLayout := ⟨v.root.base + v.offset, v.root.cols, v.cols⟩

def View.col (v : View) (slot : Nat) := v.layout.base + slot * v.layout.stride

/-- `col(alias, j) = col(parent, j) + off` for every nesting depth, never a packed alias. -/
theorem View.sub_col (v : View) (h : off + width ≤ v.cols) (slot : Nat) :
    (v.sub off width h).col slot = v.col slot + off := by
  simp [col, layout, sub, Nat.add_assoc, Nat.add_comm, Nat.add_left_comm]

theorem View.sub_slot_geometry (v : View) (h : off + width ≤ v.cols) :
    (v.sub off width h).layout.stride = v.layout.stride ∧
      (v.sub off width h).root.slots = v.root.slots := ⟨rfl, rfl⟩

abbrev Cell := Fin 128 × Nat
abbrev Lanes := Fin 128 → Prop

def ummaLanes : Lanes := fun _ => True
def threadLanes (warp : Nat) : Lanes := fun lane => lane.val / 32 = warp % 4

/-- `lanes` may restrict a view to a role's physical subpartition (UMMA: all 128). -/
def View.covers (v : View) (slot : Nat) (lanes : Lanes) (c : Cell) : Prop :=
  slot < v.root.slots ∧ lanes c.1 ∧ v.layout.contains slot c.2

theorem different_lane_groups (a b : View) (hne : w % 4 ≠ w' % 4)
    (ha : a.covers i (threadLanes w) c) (hb : b.covers j (threadLanes w') c) : False :=
  hne (ha.2.1.symm.trans hb.2.1)

theorem View.sub_covers (v : View) (h : off + width ≤ v.cols)
    (hc : (v.sub off width h).covers slot lanes c) : v.covers slot lanes c := by
  obtain ⟨hs, hl, hlo, hhi⟩ := hc
  refine ⟨hs, hl, ?_, ?_⟩ <;> simp only [layout, sub] at * <;> omega

theorem View.root_covers (v : View) (h : v.covers slot lanes c) :
    v.root.layout.contains slot c.2 := by
  obtain ⟨_, _, hlo, hhi⟩ := h
  have := v.fits
  simp only [StageLayout.contains, layout, Region.layout] at *
  omega

theorem View.within_region (v : View) (h : v.covers slot lanes c) :
    v.root.base ≤ c.2 ∧ c.2 < v.root.stop := by
  obtain ⟨lo, hi⟩ := v.root_covers h
  have step := Nat.mul_le_mul_right v.root.cols (Nat.succ_le_of_lt h.1)
  rw [Nat.succ_mul] at step
  simp only [Region.layout, Region.stop] at *
  omega

/-- Even different aliases of a common root cannot share a cell across slots. -/
theorem different_slots (a b : View) (hr : a.root = b.root) (hne : i ≠ j)
    (ha : a.covers i la c) (hb : b.covers j lb c) : False := by
  have x := a.root_covers ha
  have y := b.root_covers hb
  rw [← hr] at y
  rcases Nat.lt_or_gt_of_ne hne with h | h
  · exact a.root.layout.apart (Nat.le_refl _) h x y
  · exact a.root.layout.apart (Nat.le_refl _) h y x

/-- Declarations in insertion order. `resolve` models successful lookups; invalid parent
references or out-of-bounds slices fail. The layout theorems do not require name freshness
or positivity, which the Python builder additionally checks before accepting declarations. -/
inductive Plan where
  | empty
  | region (prev : Plan) (name : String) (cols slots : Nat)
  | alias (prev : Plan) (name parent : String) (off width : Nat)

def Plan.used : Plan → Nat
  | .empty => 0
  | .region p _ w s => p.used + s * w
  | .alias p .. => p.used

def Plan.resolve : Plan → String → Option View
  | .empty, _ => none
  | .region p name w s, key =>
    if key = name then some (Region.mk p.used w s).view else p.resolve key
  | .alias p name parent off width, key =>
    if key = name then do
      let v ← p.resolve parent
      if h : off + width ≤ v.cols then some (v.sub off width h) else none
    else p.resolve key

/-- Roots reserve contiguous blocks; alias declarations never advance the frontier. -/
def Plan.roots : Plan → List Region
  | .empty => []
  | .region p _ w s => ⟨p.used, w, s⟩ :: p.roots
  | .alias p .. => p.roots

theorem Plan.resolve_root (p : Plan) (h : p.resolve key = some v) : v.root ∈ p.roots := by
  induction p generalizing key v with
  | empty => simp [resolve] at h
  | region p n w s ih =>
    simp only [resolve] at h
    split at h
    · cases h; exact List.Mem.head _
    · exact List.Mem.tail _ (ih h)
  | alias p n parent off width ih =>
    simp only [resolve] at h
    split at h
    · cases hp : p.resolve parent with
      | none => simp [hp] at h
      | some a =>
        simp only [hp, bind, Option.bind] at h
        split at h
        · cases h; exact ih (v := a) hp
        · contradiction
    · exact ih h

theorem Plan.root_bound (p : Plan) (hr : r ∈ p.roots) : r.stop ≤ p.used := by
  induction p with
  | empty => simp [roots] at hr
  | region p n w s ih =>
    rcases List.mem_cons.mp hr with e | old
    · subst r; exact Nat.le_refl _
    · exact Nat.le_trans (ih old) (Nat.le_add_right ..)
  | alias p _ _ _ _ ih => exact ih hr

theorem Plan.roots_apart (p : Plan) (ha : a ∈ p.roots) (hb : b ∈ p.roots) (hne : a ≠ b) :
    a.stop ≤ b.base ∨ b.stop ≤ a.base := by
  induction p with
  | empty => simp [roots] at ha
  | region p n w s ih =>
    rcases List.mem_cons.mp ha with ea | oldA <;> rcases List.mem_cons.mp hb with eb | oldB
    · exact False.elim (hne (ea.trans eb.symm))
    · exact Or.inr (ea ▸ p.root_bound oldB)
    · exact Or.inl (eb ▸ p.root_bound oldA)
    · exact ih oldA oldB
  | alias p _ _ _ _ ih => exact ih ha hb

theorem separate_regions (p : Plan) (ha : p.resolve ka = some a) (hb : p.resolve kb = some b)
    (hne : a.root ≠ b.root) (ca : a.covers i la c) (cb : b.covers j lb c) : False := by
  have := a.within_region ca
  have := b.within_region cb
  rcases p.roots_apart (p.resolve_root ha) (p.resolve_root hb) hne with h | h <;> omega

/-- First legal allocation covering the frontier; beyond 512 Python raises. -/
def Plan.allocCols (p : Plan) : Option Nat :=
  [32, 64, 128, 256, 512].find? (fun n => p.used ≤ n)

theorem within_allocation (p : Plan) (hv : p.resolve key = some v) (hc : v.covers i lanes c)
    (ok : p.allocCols = some n) : c.2 < n := by
  have usedBound : p.used ≤ n := by
    unfold Plan.allocCols at ok
    simpa using List.find?_some ok
  exact Nat.lt_of_lt_of_le (v.within_region hc).2
    (Nat.le_trans (p.root_bound (p.resolve_root hv)) usedBound)

namespace FA4

/-- `fa4_fwd.py`: default `tile_n = head_dim = 128`, `Q_STAGE = 2`. -/
def plan := ((Plan.empty.region "S" 128 2).region "O" 128 2).alias "P" "S" 64 64

def s := (Region.mk 0 128 2).view
def p := s.sub 64 64 (by decide)
def o := (Region.mk 256 128 2).view

theorem resolves : plan.resolve "S" = some s ∧ plan.resolve "P" = some p ∧
    plan.resolve "O" = some o ∧ plan.allocCols = some 512 := by exact ⟨rfl, rfl, rfl, rfl⟩

/-- In slot 1, S and P physically intersect at (lane 0, column 192). -/
theorem sp_overlap : s.covers 1 ummaLanes (0, 192) ∧
    p.covers 1 (threadLanes 4) (0, 192) := by
  unfold View.covers StageLayout.contains ummaLanes threadLanes
  decide

theorem sp_different_slots (hs : s.covers i ls c) (hp : p.covers j lp c) (hne : i ≠ j) :
    False := different_slots s p rfl hne hs hp

theorem po_disjoint (hp : p.covers i lp c) (ho : o.covers j lo c) : False :=
  separate_regions plan resolves.2.1 resolves.2.2.1 (by decide) hp ho

/-- Repacking P with its own 64-column stride puts P[1] at 128 instead of 192:
it would claim the lower half of S[1], outside the declared P[1]. -/
theorem independently_packed_wrong :
    let packed : StageLayout := ⟨p.col 0, p.cols, p.cols⟩
    packed.contains 1 128 ∧ s.layout.contains 1 128 ∧ ¬p.layout.contains 1 128 := by
  unfold StageLayout.contains
  decide

/-- An extra slice of P starts at 64 + 8 in S[0] and 192 + 8 in S[1]. A slice
fitting the root but extending beyond P is rejected at the immediate parent. -/
example :
    let nested := plan.alias "slice" "P" 8 16
    let bad := plan.alias "outside" "P" 60 8
    (nested.resolve "slice").map (fun v => (v.col 0, v.col 1, v.root.slots)) = some (72, 200, 2) ∧
      bad.resolve "outside" = none := ⟨rfl, rfl⟩

end FA4
end Warpdrive.TmemPlan
