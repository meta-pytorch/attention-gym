import Warpdrive.ExclusiveEpoch

/-! Linear coverage of `SingleCta` with local `StaticPersistent` and an unfiltered total.
In `attn_gym/warpdrive/scheduling.py`, `IndexSchedule.first_index` / `BoundWork.first_unit`
start at `blockIdx.x`, and `StaticPersistent.next_index` / `BoundWork.units` add `gridDim.x`.
`WorkCursor.create` and `advance` keep those indices when there is no limit or skip, and
`valid` tests `index < total`. This models a `while work.valid` loop advancing once per body
(as in `PersistentGemm`), not GPU progress, decode correctness, or the effects of the body.
The geometry uses the actual positive grid, not the host's `max_ctas` cap. -/
namespace Warpdrive.WorkCoverage

/-- The index candidate after `step` advances, including the first invalid candidate. -/
def index {grid : Nat} (unit : Fin grid) (step : Nat) : Nat :=
  ExclusiveEpoch.cursor unit step

def Valid {grid : Nat} (total : Nat) (turn : Fin grid × Nat) : Prop :=
  index turn.1 turn.2 < total

@[simp] theorem firstIndex {grid : Nat} (unit : Fin grid) : index unit 0 = unit.val := by
  simp [index, ExclusiveEpoch.cursor]

theorem advanceIndex {grid : Nat} (unit : Fin grid) (step : Nat) :
    index unit (step + 1) = index unit step + grid := ExclusiveEpoch.stride unit step

/-- The number of valid turns, including this unit's share of a partial final wave. -/
def tripCount {grid : Nat} (total : Nat) (unit : Fin grid) : Nat :=
  total / grid + (if unit.val < total % grid then 1 else 0)

theorem validIff {total grid : Nat} (unit : Fin grid) (step : Nat) :
    Valid total (unit, step) ↔ step < tripCount total unit :=
  ExclusiveEpoch.prefixCount unit total step

/-- The first invalid candidate, not necessarily an index equal to `total`. -/
theorem terminal {total grid : Nat} (unit : Fin grid) :
    total ≤ index unit (tripCount total unit) := by
  exact Nat.le_of_not_gt fun h => Nat.lt_irrefl _ ((validIff unit _).mp h)

/-- Each eligible index is assigned to exactly one `(unit, step)` in the valid loop prefix. -/
theorem existsUniqueTurn {total grid work : Nat} (gridPos : 0 < grid) (eligible : work < total) :
    ∃ turn : Fin grid × Nat, (Valid total turn ∧ index turn.1 turn.2 = work) ∧
      ∀ other : Fin grid × Nat, (Valid total other ∧ index other.1 other.2 = work) →
        other = turn := by
  let unit : Fin grid := ⟨work % grid, Nat.mod_lt _ gridPos⟩
  have hit : index unit (work / grid) = work :=
    (ExclusiveEpoch.ownerAndTurn unit (work / grid) work).mpr ⟨rfl, rfl⟩
  refine ⟨(unit, work / grid), ⟨?_, hit⟩, ?_⟩
  · simpa [Valid, hit] using eligible
  · rintro ⟨other, step⟩ ⟨_, h⟩
    obtain ⟨owner, localStep⟩ := (ExclusiveEpoch.ownerAndTurn other step work).mp h
    exact Prod.ext (Fin.ext owner.symm) localStep.symm

/-- A per-body index predicate suffices for the entire eligible range. The caller
must establish the predicate for each valid turn; coverage alone says nothing about stores. -/
theorem allWorkIff {total grid : Nat} (gridPos : 0 < grid) (P : Nat → Prop) :
    (∀ turn : Fin grid × Nat, Valid total turn → P (index turn.1 turn.2)) ↔
      ∀ work, work < total → P work := by
  constructor
  · intro body work eligible
    obtain ⟨turn, ⟨valid, hit⟩, _⟩ := existsUniqueTurn gridPos eligible
    simpa only [hit] using body turn valid
  · intro all turn valid
    exact all _ valid

/-- `IndexSchedule.index_limit` also bounds the candidate after the last advance.
Step zero is reached even if the unit has no valid work. -/
theorem reachedIndexBound {total grid step : Nat} (unit : Fin grid)
    (reached : step ≤ tripCount total unit) : index unit step ≤ total + grid - 1 := by
  cases step with
  | zero =>
    rw [firstIndex]
    have := unit.isLt
    omega
  | succ prev =>
    have valid : index unit prev < total := (validIff unit prev).mpr (by omega)
    rw [advanceIndex]
    omega

private theorem signedWord {n : Nat} (h : n < 2^31) : (BitVec.ofNat 32 n).toInt = (n : Int) := by
  have exactNat : (BitVec.ofNat 32 n).toNat = n := by
    rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt (show n < 2^32 by omega)]
  rw [BitVec.toInt_eq_toNat_of_lt (by rw [exactNat]; omega), exactNat]

/-- The launch bound `total + grid - 1 ≤ INT32_MAX` makes signed `valid` agree
with the Nat model, even at the first invalid candidate. This is an arithmetic model,
not an assertion about compilation or launch success. -/
theorem int32Cursor {total grid step : Nat} (unit : Fin grid)
    (admitted : total + grid - 1 < 2^31) (reached : step ≤ tripCount total unit) :
    (BitVec.ofNat 32 (index unit step)).toInt = (index unit step : Int) ∧
      ((BitVec.ofNat 32 (index unit step)).toInt < (BitVec.ofNat 32 total).toInt ↔
        Valid total (unit, step)) := by
  have := unit.isLt
  have bound := reachedIndexBound unit reached
  have exactIndex := signedWord (show index unit step < 2^31 by omega)
  have exactTotal := signedWord (show total < 2^31 by omega)
  refine ⟨exactIndex, ?_⟩
  rw [exactIndex, exactTotal]
  exact Int.ofNat_lt

/-- Adding the grid as a 32-bit word on a valid turn gives exactly the next Nat index
when interpreted as signed, including the final advance. -/
theorem int32Advance {total grid step : Nat} (unit : Fin grid)
    (admitted : total + grid - 1 < 2^31) (valid : Valid total (unit, step)) :
    (BitVec.ofNat 32 (index unit step) + BitVec.ofNat 32 grid).toInt =
      (index unit (step + 1) : Int) := by
  rw [← BitVec.ofNat_add, ← advanceIndex]
  exact (int32Cursor unit admitted (Nat.succ_le_of_lt ((validIff unit step).mp valid))).1

-- `test_static_assignment_strides_by_the_grid`: 6 items on 4 CTAs.
example : (List.finRange 4).map (tripCount 6) = [2, 2, 1, 1] ∧
    index (3 : Fin 4) (tripCount 6 (3 : Fin 4)) = 7 := by decide

-- `IndexSchedule.launch_units` gives a single idle CTA for empty work.
example : index (0 : Fin 1) (tripCount 0 (0 : Fin 1)) = 0 ∧ ¬ Valid 0 ((0 : Fin 1), 0) := by
  unfold Valid
  decide

-- At grid 3 and total 7, stride 2 duplicates work 2; stride 4 misses work 3.
example : ∃ a b : Fin 3 × Nat, a ≠ b ∧
    a.1.val + a.2 * 2 = 2 ∧ b.1.val + b.2 * 2 = 2 ∧ (2 : Nat) < 7 := by
  exact ⟨(0, 1), (2, 0), by decide, by decide, by decide, by decide⟩

example : (3 : Nat) < 7 ∧ ∀ (unit : Fin 3) (step : Nat), unit.val + step * 4 ≠ 3 := by
  refine ⟨by decide, ?_⟩
  intro unit step
  have := unit.isLt
  omega

-- Fitting the total is not enough: with grid 2 this terminal candidate changes sign.
example : ¬ Valid (2^31 - 1) ((0 : Fin 2), 2^30) ∧
    (BitVec.ofNat 32 (index (0 : Fin 2) (2^30))).toInt < 0 := by
  unfold Valid
  decide

end Warpdrive.WorkCoverage
