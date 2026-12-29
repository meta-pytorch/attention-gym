import Warpdrive.Arrival.Spec

namespace Warpdrive.Arrival

private theorem countOnce (xs : List Nat) (d : Nat) (nd : xs.Nodup) :
    xs.count d = if d ∈ xs then 1 else 0 := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
    obtain ⟨fresh, tail⟩ := List.nodup_cons.mp nd
    by_cases same : d = x
    · subst d; simp [List.count_cons, fresh, ih tail]
    · simp [List.count_cons, ih tail, same, Ne.symm same]

theorem maskTargets {size s} (ok : Admitted size s) (d : Nat) :
    (commitMask size s.targets).testBit d = true ↔ d ∈ s.targets := by
  simp only [commitMask, ClusterTargets.mask_bit, List.contains_iff_mem]
  exact ⟨And.right, fun h => ⟨ok.inside d h, h⟩⟩

private theorem recipientsCount {size s} (ok : Admitted size s) (d : Nat) :
    (recipients size s).count d = if d ∈ s.targets then 1 else 0 := by
  unfold recipients
  split
  · rw [countOnce _ d (List.nodup_range.filter _)]
    by_cases hit : d ∈ s.targets
    · simp [maskTargets ok, hit, ok.inside d hit]
    · simp [maskTargets ok, hit]
  · exact countOnce _ _ ok.unique

private theorem repeated (xs dests : List Nat) (d : Nat) :
    (xs.flatMap fun _ => dests).count d = xs.length * dests.count d := by
  induction xs <;> simp_all [Nat.succ_mul, Nat.add_comm]

private theorem credits_eq {r : Role} (ok : r.valid) :
    credits r = r.span.warps * (if r.kind.perThread then 32 else 1) := by
  cases h : r.kind <;> simp [credits, Kind.perThread, h] <;> simp [Role.valid, h] at ok <;> omega

private theorem siteCount {size s} (ok : Admitted size s) (d : Nat) :
    (emit s.payer (recipients size s)).count d = if d ∈ s.targets then credits s.initial else 0 := by
  rw [emit, repeated, repeated, recipientsCount ok, credits_eq ok.initial, ok.width]
  by_cases hit : d ∈ s.targets <;> by_cases all : s.payer.kind.perThread = true <;>
    simp [hit, ok.lanes, all]

theorem arrivalContract : ArrivalContract := by
  intro size sites ok d
  refine ⟨?_, ?_, fun s mem => maskTargets (ok s mem) d⟩
  · induction sites with
    | nil => simp [programmed, arrivals]
    | cons s sites ih =>
      obtain ⟨first, rest⟩ := List.forall_mem_cons.mp ok
      have count := ih rest
      simp only [programmed, arrivals, List.map_cons, List.sum_cons, List.flatMap_cons,
        List.count_append, siteCount first] at count ⊢
      rw [count]
  · intro mem
    obtain ⟨s, hs, hit⟩ := List.mem_flatMap.mp mem
    have pos := List.count_pos_iff.mpr hit
    rw [siteCount (ok s hs)] at pos
    split at pos
    · exact (ok s hs).inside d ‹_›
    · omega

#print axioms arrivalContract

end Warpdrive.Arrival
