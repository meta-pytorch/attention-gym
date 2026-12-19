import Warpdrive.RasterBand

/-! `scheduling.py:Raster.decode` on bound, nonnegative extents. Only valid indices
name work; unused words computed at terminal indices are outside the observation. -/
namespace Warpdrive.Raster

open RasterWork RasterBand

/-- The plain branch divides by the along extent, the swizzled branch by the
actual band width. Both return words in `(m,n,l)` order. -/
def decode (d : Along) (s : Shape) (swizzle i : Nat) : Tile :=
  if swizzle = 1 then swapTile d ((swapShape d s).item i)
  else item d s swizzle i

/-- No out-of-range work, no missing tile and no two valid indices for the same tile. -/
structure Bijection (s : Shape) (f : Nat → Tile) : Prop where
  inside : ∀ i, i < s.count → s.contains (f i)
  covers : ∀ t, s.contains t → ∃ i, i < s.count ∧ f i = t
  unique : ∀ i j, i < s.count → j < s.count → f i = f j → i = j

def RasterContract : Prop :=
  ∀ d s swizzle, 0 < swizzle → Bijection s (decode d s swizzle)

end Warpdrive.Raster
