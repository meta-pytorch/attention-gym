import Warpdrive.Raster.Spec

namespace Warpdrive.Raster

open RasterWork RasterBand

private theorem ofInverse {s : Shape} {f : Nat → Tile} (g : Tile → Nat)
    (left : ∀ i, i < s.count → s.contains (f i) ∧ g (f i) = i)
    (right : ∀ t, s.contains t → g t < s.count ∧ f (g t) = t) : Bijection s f where
  inside i hi := (left i hi).1
  covers t ht := ⟨g t, right t ht⟩
  unique i j hi hj eq := (left i hi).2.symm.trans ((congrArg g eq).trans (left j hj).2)

theorem rasterContract : RasterContract := by
  intro d s w hw
  unfold decode
  by_cases plain : w = 1
  · simp only [plain, if_true]
    have count : (swapShape d s).count = s.count := by
      cases d <;> simp [Shape.count, swapShape, Nat.mul_comm]
    apply ofInverse (fun t => (swapShape d s).linear (swapTile d t))
    · intro i hi
      rw [← count] at hi
      rw [← oriented d, swap_twice]
      exact ⟨item_in_domain hi, linear_item _ _⟩
    · intro t ht
      have inside := (oriented d).mpr ht
      rw [item_linear inside, swap_twice, ← count]
      exact ⟨linear_in_range inside, rfl⟩
  · simp only [if_neg plain]
    exact ofInverse (rank d s w) (fun _ => item_spec d hw) (fun _ => rank_spec d hw)

#print axioms rasterContract

end Warpdrive.Raster
