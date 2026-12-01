import Warpdrive.WorkCoverage
import Warpdrive.Storage

/-! Which *logical tile* does a work index name? `Raster(along="m", swizzle=1)` in
`scheduling.py` divides out the layer and then the row. This models its local index
arithmetic after binding the shape, not the scheduler, compiler, or a role's body. -/
namespace Warpdrive.RasterWork

structure Tile where
  m : Nat
  n : Nat
  l : Nat
  deriving DecidableEq, Repr

structure Shape where
  m : Nat
  n : Nat
  l : Nat
  deriving Repr

def Shape.count (s : Shape) := s.m * s.n * s.l

def Shape.contains (s : Shape) (t : Tile) := t.m < s.m ∧ t.n < s.n ∧ t.l < s.l

private def remainder (i width : Nat) := i - (i / width) * width

private theorem remainder_eq (i width : Nat) : remainder i width = i % width := by
  rw [remainder, Nat.mul_comm (i / width), Nat.mod_eq_sub_mul_div]

def Shape.item (s : Shape) (index : Nat) : Tile :=
  let layer := s.m * s.n
  let r := remainder index layer
  ⟨remainder r s.m, r / s.m, index / layer⟩

/-- Independent specification: the linear output tile number for `(m,n,l)`. -/
def Shape.linear (s : Shape) (t : Tile) := (t.l * s.n + t.n) * s.m + t.m

private theorem packed_lt {low width high rows : Nat} (lo : low < width) (hi : high < rows) :
    low + high * width < rows * width := by
  calc low + high * width < width + high * width := Nat.add_lt_add_right lo _
       _ = (high + 1) * width := by simp [Nat.add_mul, Nat.add_comm]
       _ ≤ rows * width := Nat.mul_le_mul_right _ hi

private theorem expanded (s : Shape) (t : Tile) :
    s.linear t = t.m + t.n * s.m + t.l * (s.m * s.n) := by
  simp only [Shape.linear, Nat.add_mul, ← Nat.mul_assoc]
  ac_rfl

private theorem row_lt {s : Shape} {t : Tile} (h : s.contains t) :
    t.m + t.n * s.m < s.m * s.n := by simpa [Nat.mul_comm s.m s.n] using packed_lt h.1 h.2.1

theorem linear_in_range {s : Shape} {t : Tile} (h : s.contains t) : s.linear t < s.count := by
  rw [expanded, Shape.count, Nat.mul_comm (s.m * s.n) s.l]
  exact packed_lt (row_lt h) h.2.2

/-- No tile is lost: decoding its specified index recovers all three coordinates. -/
theorem item_linear {s : Shape} {t : Tile} (h : s.contains t) : s.item (s.linear t) = t := by
  have mpos : 0 < s.m := Nat.zero_lt_of_lt h.1
  have pos : 0 < s.m * s.n := Nat.mul_pos mpos (Nat.zero_lt_of_lt h.2.1)
  have hr := row_lt h
  simp [Shape.item, expanded, remainder_eq, Nat.add_mul_div_right _ _ pos,
    Nat.add_mul_div_right _ _ mpos, Nat.mod_eq_of_lt hr, Nat.div_eq_of_lt hr,
    Nat.mod_eq_of_lt h.1, Nat.div_eq_of_lt h.1]

private theorem unpack (i width : Nat) : i % width + i / width * width = i := by
  simpa [Nat.mul_comm] using Nat.mod_add_div i width

/-- No duplicate: the tile words of a valid cursor recover the index it came from. -/
theorem linear_item (s : Shape) (index : Nat) : s.linear (s.item index) = index := by
  simp only [expanded, Shape.item, remainder_eq, unpack]

theorem item_in_domain {s : Shape} {index : Nat} (valid : index < s.count) :
    s.contains (s.item index) := by
  have plane : 0 < s.m * s.n := by
    by_cases empty : s.m * s.n = 0
    · simp [Shape.count, empty] at valid
    · omega
  have mpos : 0 < s.m := by
    by_cases empty : s.m = 0
    · simp [empty] at plane
    · omega
  have hr := Nat.mod_lt index plane
  refine ⟨?_, ?_, ?_⟩ <;> simp only [Shape.item, remainder_eq]
  · exact Nat.mod_lt _ mpos
  · exact (Nat.div_lt_iff_lt_mul mpos).mpr (by simpa [Nat.mul_comm] using hr)
  · exact (Nat.div_lt_iff_lt_mul plane).mpr (by simpa [Shape.count, Nat.mul_comm s.l] using valid)

/-- One initialized local cursor per CTA, one `work.advance()` per valid role-body turn:
then every in-range logical tile, not just every linear index, belongs to exactly one turn.
No hardware execution, output address, or result value follows merely from that assignment. -/
theorem eachTileOnce {s : Shape} {grid : Nat} (gridPos : 0 < grid) {tile : Tile}
    (inside : s.contains tile) :
    ∃ turn : Fin grid × Nat,
      (WorkCoverage.Valid s.count turn ∧ s.item (WorkCoverage.index turn.1 turn.2) = tile) ∧
      ∀ other : Fin grid × Nat,
        (WorkCoverage.Valid s.count other ∧ s.item (WorkCoverage.index other.1 other.2) = tile) →
        other = turn := by
  obtain ⟨turn, ⟨valid, hit⟩, unique⟩ := WorkCoverage.existsUniqueTurn gridPos (linear_in_range inside)
  refine ⟨turn, ⟨valid, hit ▸ item_linear inside⟩, ?_⟩
  rintro other ⟨ok, visited⟩
  exact unique other ⟨ok, (linear_item s _).symm.trans (congrArg s.linear visited)⟩

/-- To establish a tile property for the whole launch domain, a client may prove it for
one arbitrary valid body turn. It must still justify what that body actually does. -/
theorem ofBody {s : Shape} {grid : Nat} (gridPos : 0 < grid) {P : Tile → Prop}
    (body : ∀ turn : Fin grid × Nat, WorkCoverage.Valid s.count turn →
      P (s.item (WorkCoverage.index turn.1 turn.2))) : ∀ tile, s.contains tile → P tile := by
  intro tile inside
  obtain ⟨turn, ⟨ok, hit⟩, _⟩ := eachTileOnce gridPos inside
  exact hit ▸ body turn ok

/-- A kernel-side contract for one output plane: if each turn confines its stores to its
own tile's interval and width ≤ stride, two distinct valid turns cannot write the same byte.
The body still owes that confinement. This neither orders nor rules out accesses within a turn. -/
theorem outputSeparated {s : Shape} {grid : Nat} {left right : Fin grid × Nat}
    (lv : WorkCoverage.Valid s.count left) (rv : WorkCoverage.Valid s.count right)
    (distinct : left ≠ right) (layout : StageLayout) (fits : layout.width ≤ layout.stride) {byte}
    (a : layout.contains (s.linear (s.item (WorkCoverage.index left.1 left.2))) byte) :
    ¬ layout.contains (s.linear (s.item (WorkCoverage.index right.1 right.2))) byte := by
  rw [linear_item] at a ⊢
  intro b
  rcases Nat.lt_trichotomy (WorkCoverage.index left.1 left.2) (WorkCoverage.index right.1 right.2) with lt | eq | gt
  · exact layout.apart fits lt a b
  · obtain ⟨_, _, unique⟩ := WorkCoverage.existsUniqueTurn (Nat.zero_lt_of_lt left.1.isLt) lv
    exact distinct ((unique left ⟨lv, rfl⟩).trans (unique right ⟨rv, eq.symm⟩).symm)
  · exact layout.apart fits gt b a

/-- Dropping `n` from the output address violates confinement even though the scheduler is
correct: distinct tiles with distinct scheduled turns get the same `m` offset. -/
example : let s : Shape := ⟨3, 2, 1⟩
    let a := s.item (WorkCoverage.index (0 : Fin 4) 0)
    let b := s.item (WorkCoverage.index (3 : Fin 4) 0)
    s.contains a ∧ s.contains b ∧ a ≠ b ∧ a.m = b.m := by
  simp only [Shape.contains]; decide

end Warpdrive.RasterWork
