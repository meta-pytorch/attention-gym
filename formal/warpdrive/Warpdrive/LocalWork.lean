import Warpdrive.RasterWork

/-! Local schedule geometry in `attn_gym/warpdrive/scheduling.py`. `clipped` is the bound
sampled *at one site* by `_local_start`, after its readiness hook. Neither equal samples
nor the visibility of the table are consequences of this arithmetic. -/
namespace Warpdrive.LocalWork

open RasterWork

/-- `BoundWork._limited`: a signed device read below zero denotes an empty prefix. -/
def clipped (capacity : Nat) (sample : Int) : Nat := min capacity sample.toNat

/-- `LastEntry.read`: the caller supplies a nonempty Int32 table and a positive static
scale; `last` is the word at `size - 1`. Multiplication precedes signed clipping. -/
def lastEntry (last : BitVec 32) (scale : Nat) : Int :=
  (last * BitVec.ofNat 32 scale).toInt

theorem lastEntryExact {last : BitVec 32} {scale : Nat}
    (lo : -(2^31) ≤ last.toInt * scale) (hi : last.toInt * scale < 2^31) :
    lastEntry last scale = last.toInt * scale := by
  have word := BitVec.ofInt_mul (n := 32) last.toInt (scale : Int)
  rw [BitVec.ofInt_toInt, BitVec.ofInt_natCast] at word
  exact (congrArg BitVec.toInt word.symm).trans (BitVec.toInt_ofInt_eq_self (by decide) lo hi)

/-- Effective OneShot geometries, not flags: `auto` uses direct or flat. Coordinates
here are *work units* (`blockIdx.x // cs`), not individual ranks of a CTA cluster. -/
inductive Geometry where | direct | folded | flat

def owner (g : Geometry) (s : Shape) (tile : Tile) : Tile :=
  match g with
  | .direct => tile
  | .folded => ⟨tile.m + tile.l * s.m, tile.n, 0⟩
  | .flat => ⟨s.linear tile, 0, 0⟩

/-- Logical work-unit extents; an empty launch's placeholder CTA is not a logical owner. -/
def unitShape (g : Geometry) (s : Shape) : Shape :=
  match g with
  | .direct => s | .folded => ⟨s.m * s.l, s.n, 1⟩ | .flat => ⟨s.count, 1, 1⟩

theorem ownerInGrid (g : Geometry) {s : Shape} {tile : Tile} (inside : s.contains tile) :
    (unitShape g s).contains (owner g s tile) := by
  cases g with
  | direct => exact inside
  | flat => exact ⟨linear_in_range inside, Nat.zero_lt_one, Nat.zero_lt_one⟩
  | folded =>
    refine ⟨?_, inside.2.1, Nat.zero_lt_one⟩
    change tile.m + tile.l * s.m < s.m * s.l
    have h := Nat.mul_le_mul_right s.m (Nat.succ_le_of_lt inside.2.2)
    rw [Nat.succ_mul, Nat.mul_comm s.l] at h
    have := inside.1
    omega

/-- `BoundWork.first_unit` and `OneShot._first_words` / `_first_item` for plain Raster. -/
def oneShotFirst (g : Geometry) (s : Shape) (block : Tile) : Nat × Tile :=
  match g with
  | .direct => (s.linear block, block)
  | .folded =>
    let layer := block.m / s.m
    let tile := Tile.mk (block.m - layer * s.m) block.n layer
    (s.linear tile, tile)
  | .flat => (block.m, s.item block.m)

/-- The orientations give different physical owners but the very same first index and words. -/
theorem oneShotFirstAtOwner (g : Geometry) {s : Shape} {tile : Tile} (inside : s.contains tile) :
    oneShotFirst g s (owner g s tile) = (s.linear tile, tile) := by
  cases g with
  | direct => rfl
  | folded =>
    have pos := Nat.zero_lt_of_lt inside.1
    simp [owner, oneShotFirst, Nat.add_mul_div_right _ _ pos, Nat.div_eq_of_lt inside.1]
  | flat => simp [owner, oneShotFirst, item_linear inside]

/-- Conversely, for any logical block in the grid its first words determine the block:
there is no second, different work unit for the tile. -/
theorem oneShotOwnerAtFirst (g : Geometry) {s : Shape} {block : Tile}
    (inGrid : (unitShape g s).contains block) :
    owner g s (oneShotFirst g s block).2 = block := by
  cases block with | mk x y z =>
    cases g with
    | direct => rfl
    | folded =>
      have hz : z < 1 := inGrid.2.2
      simp only [owner, oneShotFirst, Tile.mk.injEq]
      have := Nat.div_mul_le_self x s.m
      exact ⟨by omega, trivial, by omega⟩
    | flat =>
      have hy : y < 1 := inGrid.2.1
      have hz : z < 1 := inGrid.2.2
      simp [owner, oneShotFirst, linear_item, Nat.lt_one_iff.mp hy, Nat.lt_one_iff.mp hz]

/-- `OneShot.next_index` returns the *limited* total. Words kept in the cursor after
advance do not license a second visit. -/
def oneShotIndex (first bound : Nat) : Nat → Nat
  | 0 => first
  | _ + 1 => bound

theorem oneShotPrefix (g : Geometry) {s : Shape} {tile : Tile} (inside : s.contains tile)
    (sample : Int) (step : Nat) :
    oneShotIndex (oneShotFirst g s (owner g s tile)).1 (clipped s.count sample) step <
        clipped s.count sample ↔ step = 0 ∧ s.linear tile < clipped s.count sample := by
  rw [oneShotFirstAtOwner g inside]
  cases step <;> simp [oneShotIndex]

inductive Axis where | m | n | l

/-- The two unchanged `blockIdx` coordinates, bounded by the launch's orthogonal extents. -/
def Slice (s : Shape) : Axis → Type
  | .m => Fin s.n × Fin s.l
  | .n => Fin s.m × Fin s.l
  | .l => Fin s.m × Fin s.n

def tileAt {s : Shape} : (a : Axis) → Slice s a → Nat → Tile
  | .m, (n, l), c => ⟨c, n.val, l.val⟩
  | .n, (m, l), c => ⟨m.val, c, l.val⟩
  | .l, (m, n), c => ⟨m.val, n.val, c⟩

def axisTotal (s : Shape) (a : Axis) : Nat :=
  if s.count = 0 then 0 else match a with | .m => s.m | .n => s.n | .l => s.l

private theorem tileAt_inj {s : Shape} {a : Axis} (slice : Slice s a) {c d : Nat} :
    tileAt a slice c = tileAt a slice d ↔ c = d := by
  cases a <;> cases slice <;> simp [tileAt]

/-- The turn is valid and `_decode`'s words name the requested tile on this slice. -/
def Visits {s : Shape} {a : Axis} (slice : Slice s a) (sample : Int) (coord : Nat)
    {units : Nat} (turn : Fin units × Nat) : Prop :=
  WorkCoverage.Valid (clipped (axisTotal s a) sample) turn ∧
    tileAt a slice (WorkCoverage.index turn.1 turn.2) = tileAt a slice coord

/-- On *each* fixed slice there is exactly one `(axis block, local step)` for a coordinate
below the clipped end, and no valid turn can name one outside it. `units` is the actual
positive axis stride (capped grid dimension or configured constant), not total grid volume. -/
theorem tileSliceCoverage {s : Shape} {a : Axis} (slice : Slice s a) {units : Nat}
    (positive : 0 < units) (sample : Int) (coord : Nat) :
    (coord < clipped (axisTotal s a) sample ↔ ∃ turn, Visits slice sample coord (units := units) turn) ∧
      ∀ t u : Fin units × Nat, Visits slice sample coord t → Visits slice sample coord u → t = u := by
  simp only [Visits, tileAt_inj]
  constructor
  · constructor
    · intro h
      obtain ⟨turn, hit, _⟩ := WorkCoverage.existsUniqueTurn positive h
      exact ⟨turn, hit⟩
    · rintro ⟨turn, ok, rfl⟩; exact ok
  · intro t u ht hu
    have ok : WorkCoverage.index t.1 t.2 < clipped (axisTotal s a) sample := ht.1
    obtain ⟨_, _, unique⟩ := WorkCoverage.existsUniqueTurn positive (ht.2 ▸ ok)
    exact (unique t ht).trans (unique u hu).symm

/-- A table publisher and returning readiness hook may supply two facts: the last word stays
stable from publication onward, and every site's sample is in that interval. With a fitting
scaled word, *one and the same* turn visits the eligible tile at every site. `readAt` is an
abstract observation order supplied by the client, not a model of `griddepcontrol.wait`. -/
theorem readyLastEntryCoverage {Site : Type} {s : Shape} {a : Axis} (slice : Slice s a)
    {units : Nat} (positive : 0 < units) (tableLast : Nat → BitVec 32) (published : Nat)
    (readAt : Site → Nat) (afterReady : ∀ site, published ≤ readAt site)
    (stable : ∀ t, published ≤ t → tableLast t = tableLast published) (scale : Nat)
    (lo : -(2^31) ≤ (tableLast published).toInt * scale)
    (hi : (tableLast published).toInt * scale < 2^31) {coord : Nat}
    (eligible : coord < clipped (axisTotal s a) ((tableLast published).toInt * scale)) :
    ∃ owner : Fin units × Nat, ∀ site turn,
      Visits slice (lastEntry (tableLast (readAt site)) scale) coord turn ↔ turn = owner := by
  obtain ⟨covers, unique⟩ := tileSliceCoverage slice positive _ coord
  obtain ⟨owner, hit⟩ := covers.mp eligible
  refine ⟨owner, fun site turn => ?_⟩
  rw [stable _ (afterReady site), lastEntryExact lo hi]
  exact ⟨fun h => unique turn owner h hit, fun h => h ▸ hit⟩

/-- For two local decoding sites with the same grid, agreement on *all* validity tests is
exactly equality of their clipped snapshots. Readiness must supply the input contract;
there is no collective read or vote among roles. -/
theorem siteAgreement {units : Nat} (positive : 0 < units) (capacity : Nat) (left right : Int) :
    (∀ turn : Fin units × Nat, WorkCoverage.Valid (clipped capacity left) turn ↔
      WorkCoverage.Valid (clipped capacity right) turn) ↔
    clipped capacity left = clipped capacity right := by
  constructor
  · intro agree
    apply Nat.le_antisymm <;> apply Nat.le_of_not_gt <;> intro smaller
    · obtain ⟨turn, ⟨valid, hit⟩, _⟩ := WorkCoverage.existsUniqueTurn positive smaller
      exact Nat.lt_irrefl _ (hit ▸ (agree turn).mp valid)
    · obtain ⟨turn, ⟨valid, hit⟩, _⟩ := WorkCoverage.existsUniqueTurn positive smaller
      exact Nat.lt_irrefl _ (hit ▸ (agree turn).mpr valid)
  · intro eq turn; rw [eq]

/-- Derived from `test_tile_persistent_assignment_keeps_a_folded_grid_order`: on slice
(pair 5, head 2), four workers count chunks of capacity 11. With active count 6,
worker 1 has a second turn for chunk 5; with a stale count 5, another role misses it. -/
example : let slice : Slice ⟨6, 11, 3⟩ .n := (5, 2)
    let turn : Fin 4 × Nat := (1, 1)
    tileAt .n slice (WorkCoverage.index turn.1 turn.2) = ⟨5, 5, 2⟩ ∧
      WorkCoverage.Valid (clipped 11 6) turn ∧ ¬ WorkCoverage.Valid (clipped 11 5) turn := by
  unfold WorkCoverage.Valid; decide

/-- Signed underflow matters too: the negative product wraps to a positive length,
so comparing only to `INT32_MAX` could admit the whole slice instead of no work. -/
example : clipped 11 (lastEntry (BitVec.ofInt 32 (-1073741825)) 2) = 11 ∧
    clipped 11 ((-1073741825 : Int) * 2) = 0 := by decide

end Warpdrive.LocalWork
