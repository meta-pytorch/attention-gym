import Warpdrive.RasterWork

/-! The swizzled branch of `Raster.decode` in `attn_gym/warpdrive/scheduling.py`.
The last band is not padded: its *actual* width is the divisor of the in-band index. -/
namespace Warpdrive.RasterBand

open RasterWork

inductive Along where | m | n

private def swapShape : Along → Shape → Shape
  | .m, s => s | .n, s => ⟨s.n, s.m, s.l⟩

private def swapTile : Along → Tile → Tile
  | .m, t => t | .n, t => ⟨t.n, t.m, t.l⟩

private def indexStart (a b swizzle r : Nat) := (r / (min swizzle b * a)) * swizzle

private def width (b swizzle start : Nat) := min swizzle (b - start)

private def inBand (a start w r : Nat) : Nat × Nat :=
  let offset := r - start * a
  let row := offset / w
  (row, start + (offset - row * w))

private def planeItem (a b swizzle r : Nat) : Nat × Nat :=
  let start := indexStart a b swizzle r
  inBand a start (width b swizzle start) r

/-- Words of the swizzled branch, for the given orientation and already-bound space. -/
def item (along : Along) (s : Shape) (swizzle index : Nat) : Tile :=
  let ext := swapShape along s
  let plane := s.m * s.n
  let layer := index / plane
  let p := planeItem ext.m ext.n swizzle (index - layer * plane)
  swapTile along ⟨p.1, p.2, layer⟩

private def planeRank (a b swizzle row col : Nat) : Nat :=
  let start := col / swizzle * swizzle
  start * a + (row * width b swizzle start + col % swizzle)

/-- Rank a tile by counting earlier layers, earlier bands, whole rows in this band,
then preceding columns. This uses the tile coordinates, not a search for its index. -/
def rank (along : Along) (s : Shape) (swizzle : Nat) (tile : Tile) : Nat :=
  let ext := swapShape along s
  let t := swapTile along tile
  t.l * (s.m * s.n) + planeRank ext.m ext.n swizzle t.m t.n

private theorem pack_lt {q count w k : Nat} (hq : q < count) (hk : k < w) :
    q * w + k < count * w := by
  have := Nat.mul_le_mul_right w (Nat.succ_le_of_lt hq)
  rw [Nat.succ_mul] at this
  omega

private theorem div_pack {q w k : Nat} (hk : k < w) : (q * w + k) / w = q := by
  rw [Nat.add_comm, Nat.add_mul_div_right _ _ (Nat.zero_lt_of_lt hk), Nat.div_eq_of_lt hk]
  simp

private theorem decompose (x w : Nat) : x / w * w + x % w = x := by
  simpa [Nat.mul_comm, Nat.add_comm] using Nat.mod_add_div x w

/-- The cap in `band_tiles` matters when the *first* band is already ragged.
On a valid layer offset the smaller divisor then has quotient zero. -/
private theorem start_normal {a b swizzle r : Nat} (hr : r < b * a) :
    indexStart a b swizzle r = (r / (swizzle * a)) * swizzle := by
  unfold indexStart
  by_cases h : swizzle ≤ b
  · rw [Nat.min_eq_left h]
  · have bound := Nat.mul_le_mul_right a (show b ≤ swizzle by omega)
    rw [Nat.min_eq_right (by omega), Nat.div_eq_of_lt hr,
      Nat.div_eq_of_lt (Nat.lt_of_lt_of_le hr bound)]

private theorem bounds_at {b swizzle col : Nat} (hs : 0 < swizzle) (hc : col < b) :
    col % swizzle < width b swizzle (col / swizzle * swizzle) := by
  have := decompose col swizzle
  have := Nat.mod_lt col hs
  unfold width
  omega

/-- For an in-bounds tile, its in-band offset fits the last band as well as a full one. -/
private theorem plane_rank {a b swizzle row col : Nat} (hs : 0 < swizzle)
    (ha : row < a) (hb : col < b) :
    let r := planeRank a b swizzle row col
    r < b * a ∧ planeItem a b swizzle r = (row, col) := by
  let q := col / swizzle
  let base := q * swizzle
  let w := width b swizzle base
  let k := row * w + col % swizzle
  have hc : base + col % swizzle = col := decompose col swizzle
  have low : col % swizzle < w := bounds_at hs hb
  have hk : k < w * a := by simpa [k, Nat.mul_comm a] using pack_lt ha low
  have room : base + w ≤ b := by dsimp [w, width]; omega
  have hr : base * a + k < b * a := by
    have endBand := Nat.mul_le_mul_right a room
    rw [Nat.add_mul] at endBand
    omega
  have hFull : k < swizzle * a := Nat.lt_of_lt_of_le hk
    (Nat.mul_le_mul_right a (Nat.min_le_left ..))
  have baseEq : indexStart a b swizzle (base * a + k) = base := by
    rw [start_normal hr]
    change ((q * swizzle * a + k) / (swizzle * a)) * swizzle = q * swizzle
    rw [Nat.mul_assoc, div_pack hFull]
  refine ⟨hr, ?_⟩
  change planeItem a b swizzle (base * a + k) = (row, col)
  simp only [planeItem, baseEq, inBand, Nat.add_sub_cancel_left]
  change (k / w, base + (k - k / w * w)) = (row, col)
  rw [show k / w = row from div_pack low]
  simpa [k, Nat.add_sub_cancel_left] using hc

/-- Conversely every valid layer offset lies in the half-open interval of one band. -/
private theorem plane_item {a b swizzle r : Nat} (hs : 0 < swizzle) (hr : r < b * a) :
    let p := planeItem a b swizzle r
    p.1 < a ∧ p.2 < b ∧ planeRank a b swizzle p.1 p.2 = r := by
  have ha : 0 < a := Nat.pos_of_mul_pos_left (Nat.zero_lt_of_lt hr)
  let q := r / (swizzle * a)
  let base := q * swizzle
  let k := r % (swizzle * a)
  let w := width b swizzle base
  have dec : base * a + k = r := by
    simpa [base, Nat.mul_assoc, q, k] using decompose r (swizzle * a)
  have inside : base < b := Nat.lt_of_mul_lt_mul_right (show base * a < b * a by omega)
  have hFull : k < swizzle * a := Nat.mod_lt _ (Nat.mul_pos hs ha)
  have hTail : k < (b - base) * a := by rw [Nat.sub_mul]; omega
  have hk : k < w * a := by
    unfold w width
    cases Nat.le_total swizzle (b - base) with
    | inl h => simpa [Nat.min_eq_left h] using hFull
    | inr h => simpa [Nat.min_eq_right h] using hTail
  have hw : 0 < w := Nat.pos_of_mul_pos_right (Nat.zero_lt_of_lt hk)
  have row : k / w < a := (Nat.div_lt_iff_lt_mul hw).mpr (by simpa [Nat.mul_comm] using hk)
  have low := Nat.mod_lt k hw
  have lowFull : k % w < swizzle := Nat.lt_of_lt_of_le low (Nat.min_le_left ..)
  have remaining : w ≤ b - base := Nat.min_le_right ..
  have col : base + k % w < b := by omega
  have p : planeItem a b swizzle r = (k / w, base + k % w) := by
    simp only [planeItem, start_normal hr, inBand]
    change ((r - base * a) / w, base + ((r - base * a) - (r - base * a) / w * w)) = _
    rw [show r - base * a = k by omega, ← Nat.mod_eq_sub_div_mul]
  simp only [p, planeRank]
  have hq : (base + k % w) / swizzle = q := div_pack lowFull
  have hm : (base + k % w) % swizzle = k % w := by simp [base, Nat.mod_eq_of_lt lowFull]
  rw [hq, hm]
  exact ⟨row, col, by change base * a + (k / w * w + k % w) = r; rw [decompose, dec]⟩

private theorem area (d : Along) (s : Shape) : (swapShape d s).n * (swapShape d s).m = s.m * s.n := by
  cases d <;> simp [swapShape, Nat.mul_comm]

private theorem oriented (d : Along) {s : Shape} {t : Tile} :
    (swapShape d s).contains (swapTile d t) ↔ s.contains t := by
  cases d <;> simp [swapShape, swapTile, Shape.contains, and_left_comm]

private theorem swap_twice (d : Along) (t : Tile) : swapTile d (swapTile d t) = t := by cases d <;> rfl

/-- Every valid index decodes in range and can be recovered from its tile. -/
theorem item_spec (d : Along) {s : Shape} {swizzle i : Nat} (hs : 0 < swizzle) (hi : i < s.count) :
    s.contains (item d s swizzle i) ∧ rank d s swizzle (item d s swizzle i) = i := by
  let plane := s.m * s.n
  have hplane : 0 < plane := Nat.pos_of_mul_pos_right (Nat.zero_lt_of_lt hi)
  have hl : i / plane < s.l := (Nat.div_lt_iff_lt_mul hplane).mpr
    (by simpa [Shape.count, plane, Nat.mul_comm s.l] using hi)
  have hr : i % plane < (swapShape d s).n * (swapShape d s).m := by
    rw [area]; exact Nat.mod_lt _ hplane
  obtain ⟨ha, hb, recover⟩ := plane_item hs hr
  let p := planeItem (swapShape d s).m (swapShape d s).n swizzle (i % plane)
  have words : swapTile d (item d s swizzle i) = ⟨p.1, p.2, i / plane⟩ := by
    simp [item, swap_twice, ← Nat.mod_eq_sub_div_mul, p, plane]
  constructor
  · apply (oriented d).mp
    rw [words]
    exact ⟨ha, hb, by cases d <;> exact hl⟩
  · unfold rank
    rw [words]
    exact (congrArg (i / plane * plane + ·) recover).trans (decompose i plane)

/-- Every in-range tile has a valid rank whose decoded words are exactly that tile. -/
theorem rank_spec (d : Along) {s : Shape} {swizzle : Nat} {t : Tile} (hs : 0 < swizzle)
    (ht : s.contains t) : rank d s swizzle t < s.count ∧ item d s swizzle (rank d s swizzle t) = t := by
  have inside := (oriented d).mpr ht
  obtain ⟨hr, hit⟩ := plane_rank hs inside.1 inside.2.1
  rw [area] at hr
  let u := swapTile d t
  let plane := s.m * s.n
  let r := planeRank (swapShape d s).m (swapShape d s).n swizzle u.m u.n
  have hl : u.l < s.l := by cases d <;> exact ht.2.2
  have packed : rank d s swizzle t = u.l * plane + r := rfl
  rw [packed]
  constructor
  · simpa [Shape.count, plane, Nat.mul_comm s.l] using pack_lt hl hr
  · have layer : (u.l * plane + r) / plane = u.l := div_pack hr
    have p : planeItem (swapShape d s).m (swapShape d s).n swizzle r = (u.m, u.n) := hit
    unfold item
    simp only [show s.m * s.n = plane from rfl, layer, Nat.add_sub_cancel_left, p]
    exact swap_twice d t

/-- With local unfiltered `StaticPersistent` and one advance per valid turn, every tile
is assigned to exactly one `(CTA, step)`. In particular take `d = .m` and `swizzle = 8`. -/
theorem eachTileOnce (d : Along) {s : Shape} {swizzle grid : Nat} (hs : 0 < swizzle)
    (gridPos : 0 < grid) {t : Tile} (ht : s.contains t) :
    ∃ turn : Fin grid × Nat,
      (WorkCoverage.Valid s.count turn ∧ item d s swizzle (WorkCoverage.index turn.1 turn.2) = t) ∧
      ∀ other : Fin grid × Nat,
        (WorkCoverage.Valid s.count other ∧ item d s swizzle (WorkCoverage.index other.1 other.2) = t) →
        other = turn := by
  obtain ⟨eligible, decoded⟩ := rank_spec d hs ht
  obtain ⟨turn, ⟨valid, hit⟩, unique⟩ := WorkCoverage.existsUniqueTurn gridPos eligible
  refine ⟨turn, ⟨valid, hit ▸ decoded⟩, ?_⟩
  rintro other ⟨ok, visited⟩
  exact unique other ⟨ok, (item_spec d hs ok).2.symm.trans (congrArg (rank d s swizzle) visited)⟩

/-- `2 × 10` with swizzle 8: only columns 8 and 9 remain. Keeping the nominal
width changes a valid second-row tile into the nonexistent column 10. -/
example : let s : Shape := ⟨2, 10, 1⟩
    let wrong := fun i => inBand s.m (indexStart s.m s.n 8 i) 8 i
    WorkCoverage.index (2 : Fin 4) 4 = 18 ∧ 18 < s.count ∧
      item .m s 8 18 = ⟨1, 8, 0⟩ ∧ item .n ⟨10, 2, 1⟩ 8 18 = ⟨8, 1, 0⟩ ∧
      wrong 18 = (0, 10) ∧ ¬ s.contains ⟨(wrong 18).1, (wrong 18).2, 0⟩ ∧
      (∀ i : Fin s.count, wrong i ≠ (1, 8)) := by unfold Shape.contains; decide

end Warpdrive.RasterBand
