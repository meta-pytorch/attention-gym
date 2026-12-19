import Warpdrive.Raster.Proof

namespace Warpdrive.Raster.Controls

open RasterWork RasterBand

private def edge : Shape := ⟨2, 10, 1⟩

/-- Keep the nominal divisor 8 in the last band, where only two columns remain. -/
private def padded (i : Nat) : Tile :=
  let p := inBand edge.m (indexStart edge.m edge.n 8 i) 8 i
  ⟨p.1, p.2, 0⟩

theorem padded_out_of_range :
    WorkCoverage.index (2 : Fin 4) 4 = 18 ∧ 18 < edge.count ∧
    decode .m edge 8 18 = ⟨1, 8, 0⟩ ∧ decode .n ⟨10, 2, 1⟩ 8 18 = ⟨8, 1, 0⟩ ∧
    padded 18 = ⟨0, 10, 0⟩ ∧ ¬ edge.contains (padded 18) := by unfold Shape.contains; decide

theorem padded_loses_tile : ∀ i : Fin edge.count, padded i ≠ ⟨1, 8, 0⟩ := by decide

theorem padded_not_bijective : ¬ Bijection edge padded := by
  intro h
  obtain ⟨i, hi, hit⟩ := h.covers ⟨1, 8, 0⟩ (by unfold Shape.contains; decide)
  exact padded_loses_tile ⟨i, hi⟩ hit

/-- Discarding the layer keeps every result in range but repeats the first tile. -/
theorem lost_layer_repeats :
    ¬ Bijection ⟨2, 3, 2⟩ (fun i => { decode .n ⟨2, 3, 2⟩ 1 i with l := 0 }) := by
  intro h
  exact absurd (h.unique 0 6 (by decide) (by decide) rfl) (by decide)

/-- A contract admitting the terminal index asks for an out-of-range layer. -/
theorem inclusive_end_fails :
    ¬ (∀ i, i ≤ edge.count → edge.contains (decode .m edge 8 i)) := by
  intro h
  exact absurd (h edge.count (Nat.le_refl _)) (by unfold Shape.contains; decide)

/-- Without `Raster.__post_init__`'s positive width, a valid index leaves the box. -/
theorem zero_swizzle : ¬ Bijection ⟨2, 3, 1⟩ (decode .m ⟨2, 3, 1⟩ 0) := by
  intro h
  exact absurd (h.inside 3 (by decide)) (by unfold Shape.contains; decide)

end Warpdrive.Raster.Controls
