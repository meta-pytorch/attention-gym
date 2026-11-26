import Warpdrive.Parity

/-! Logical consumer cursors on one ordered stream of published (not retired) epochs.
A local advance changes neither the producer's state nor a barrier's phase. -/
namespace Warpdrive.ExclusiveEpoch

/-- Round-robin instance `j` in binding order has completed `m` waits. -/
def cursor {k : Nat} (j : Fin k) (m : Nat) := j.val + m * k

theorem stride {k} (j : Fin k) (m : Nat) : cursor j (m + 1) = cursor j m + k := by
  simp [cursor, Nat.add_mul, Nat.add_assoc]

/-- The tile determines both its unique owning instance and its local wait number. -/
theorem ownerAndTurn {k} (j : Fin k) (m tile : Nat) :
    cursor j m = tile ↔ tile % k = j.val ∧ tile / k = m := by
  have pos : 0 < k := Nat.zero_lt_of_lt j.isLt
  constructor
  · rintro rfl
    simp [cursor, Nat.mod_eq_of_lt j.isLt, Nat.add_mul_div_right _ _ pos, Nat.div_eq_of_lt j.isLt]
  · rintro ⟨hj, hm⟩
    simpa [cursor, ← hj, ← hm, Nat.mul_comm] using Nat.mod_add_div tile k

/-- Exact number of local waits in a finite prefix, including an uneven final round. -/
theorem prefixCount {k} (j : Fin k) (total m : Nat) :
    cursor j m < total ↔ m < total / k + (if j.val < total % k then 1 else 0) := by
  have pos : 0 < k := Nat.zero_lt_of_lt j.isLt
  have endRound := Nat.mod_add_div total k
  rw [Nat.mul_comm k] at endRound
  unfold cursor
  rcases Nat.lt_trichotomy m (total / k) with lt | eq | gt
  · have bound := Nat.mul_le_mul_right k (Nat.succ_le_of_lt lt)
    rw [Nat.succ_mul] at bound
    have := j.isLt
    split <;> omega
  · subst m; split <;> omega
  · have bound := (Nat.div_lt_iff_lt_mul pos).mp gt
    split <;> omega

/-- Admitted mbarrier depths are multiples of `k`: stage reuse preserves its owner. -/
theorem sameOwnerNextLap (tile k stages : Nat) (depth : k ∣ stages) :
    (tile + stages) % k = tile % k := by
  obtain ⟨laps, rfl⟩ := depth
  simp

inductive Op where
  | wait | skip (count : Nat)

/-- Exclusive `walk` starts at zero. Only waits count as owned epochs. -/
def waits (atEpoch : Nat) : List Op → List Nat
  | [] => []
  | .wait :: rest => atEpoch :: waits (atEpoch + 1) rest
  | .skip count :: rest => waits (atEpoch + count) rest

/-- Project a tile-owner schedule onto one exclusive end. Adjacent skips can be
batched by `skip(n)` without changing the cursor or contributing any waits. -/
private def project {R : Type} [DecidableEq R] (role : R) (owners : List R) : List Op :=
  owners.map fun owner => if owner = role then .wait else .skip 1

private theorem waitLower {start tile : Nat} {ops : List Op} (h : tile ∈ waits start ops) :
    start ≤ tile := by
  induction ops generalizing start with
  | nil => simp [waits] at h
  | cons op ops ih =>
    cases op with
    | wait =>
      rcases List.mem_cons.mp h with rfl | h
      · exact Nat.le_refl _
      · exact Nat.le_trans (Nat.le_succ _) (ih h)
    | skip n => exact Nat.le_trans (Nat.le_add_right _ _) (ih h)

theorem exclusiveOwner {R : Type} [DecidableEq R] (role : R) (owners : List R) (base i : Nat) :
    base + i ∈ waits base (project role owners) ↔ owners[i]? = some role := by
  induction owners generalizing base i with
  | nil => simp [project, waits]
  | cons head tail ih =>
    have later : base ∉ waits (base + 1) (project role tail) := by
      intro h; have := waitLower h; omega
    change _ ∈ waits base ((if head = role then .wait else .skip 1) :: project role tail) ↔ _
    cases i with
    | zero => by_cases eq : head = role <;> simp [eq, waits, later]
    | succ i =>
      have next : base + (i + 1) = base + 1 + i := by omega
      have ne : base + 1 + i ≠ base := by omega
      by_cases eq : head = role <;> simp [eq, waits, next, ne, ih]

theorem exclusiveCount {R : Type} [DecidableEq R] (role : R) (owners : List R) (base : Nat) :
    (waits base (project role owners)).length = owners.count role := by
  induction owners generalizing base with
  | nil => rfl
  | cons head tail ih =>
    change (waits base ((if head = role then .wait else .skip 1) :: project role tail)).length = _
    by_cases eq : head = role <;> simp [eq, waits, ih, List.count_cons]

/-- The `Wide` launch: a waits five times; b skips five epochs then waits once. -/
private def wide (b : Bool) := waits 0 (if b then [.skip 5, .wait] else List.replicate 5 .wait)

/-- Raw bit comparison, *not* an ISA guarantee outside the valid phase window. -/
def passes (published generation : Nat) : Prop := published % 2 ≠ generation % 2

/-- Three stages, no producer steps yet. The two static wait lists partition the
six epochs, but b can reach its stage-2 poll at generation 1 in this initial state. -/
theorem wideBlindWait :
    (∀ e : Fin 6, (wide false).count e.val + (wide true).count e.val = 1) ∧
    wide true = [5] ∧ 5 % 3 = 2 ∧ Reachable 0 0 ∧
    passes 0 (5 / 3) ∧ 0 ≠ 5 / 3 + 1 := by
  exact ⟨by decide, rfl, rfl, .init, by unfold passes; decide, by decide⟩

/-- A matched handoff orders observation of the preceding same-slot fill before
this poll. Monotone FULL completions supply the lower bound; the producer's EMPTY
gate and no return yet for this generation supply the upper bound. -/
theorem matchedWait (full : Nat → Nat) {signal poll released generation : Nat}
    (monotone : ∀ {a b}, a ≤ b → full a ≤ full b)
    (priorFill : generation ≤ full signal) (matched : signal ≤ poll)
    (stage : Reachable (full poll) released) (notReturned : released ≤ generation) :
    (full poll = generation ∨ full poll = generation + 1) ∧
    (passes (full poll) generation ↔ full poll = generation + 1) := by
  have := monotone matched
  have := oneOutstanding stage
  unfold passes
  omega

end Warpdrive.ExclusiveEpoch
