import Std

namespace Warpdrive

/-! One physical slot, with one serialized producer and one serialized aggregate
consumer. Counters denote completed FULL and EMPTY generations, not instruction
issues. Both barriers begin in phase zero. A successful consumer wait tests the
previous FULL phase; the producer's complementary EMPTY wait grants initial use.
The transitions collapse an endpoint's successful wait, work and signal into one
completion. Refining per-lane arrivals and in-flight work to these transitions is
an obligation of the concrete primitive. Local wait operands must also encode
the intended generation in the legal phase window; the model does not decode them. -/
inductive Reachable : Nat → Nat → Prop where
  | init : Reachable 0 0
  | publish {p r} : Reachable p r → r % 2 = p % 2 → Reachable (p + 1) r
  | release {p r} : Reachable p r → p % 2 ≠ r % 2 → Reachable p (r + 1)

/-- Induction over any finite interleaving; no bound on ring wraps. -/
theorem oneOutstanding {p r} (h : Reachable p r) : r ≤ p ∧ p ≤ r + 1 := by
  induction h with
  | init => omega
  | publish _ _ ih => omega
  | release _ _ ih => omega

theorem emptyExact {p r} (h : Reachable p r) : r % 2 = p % 2 ↔ r = p := by
  have := oneOutstanding h
  omega

theorem fullExact {p r} (h : Reachable p r) : p % 2 ≠ r % 2 ↔ p = r + 1 := by
  have := oneOutstanding h
  omega

/-- If a producer bypasses its EMPTY wait, two completions can look like none. -/
example : 2 % 2 = 0 % 2 ∧ ¬ Reachable 2 0 := by
  constructor
  · decide
  · intro h; have := oneOutstanding h; omega

/-- Two-stage advancing ends in the compiled witness: at a wrap the stage
returns to zero and the wait bit flips. Producer starts at 1, consumer at 0. -/
def cursorAt (initial : Nat) : Nat → Nat × Nat
  | 0 => (0, initial)
  | n + 1 =>
    let (s, bit) := cursorAt initial n
    if s = 1 then (0, 1 - bit) else (s + 1, bit)

theorem cursorExact (initial n : Nat) (bit : initial ≤ 1) :
    cursorAt initial n = (n % 2, (initial + n / 2) % 2) := by
  induction n with
  | zero => simp [cursorAt, Nat.mod_eq_of_lt (show initial < 2 by omega)]
  | succ n ih =>
    simp only [cursorAt, ih]
    split <;> apply Prod.ext <;> simp only <;> omega

/-- Given the correct completed-generation counts for this slot, the witness's
local wait operands return the right credit. No preceding release is needed at n=0. -/
theorem producerWaitExact {n released : Nat} (h : Reachable (n / 2) released) :
    released % 2 ≠ (cursorAt 1 n).2 ↔ released = n / 2 := by
  rw [cursorExact 1 n (by decide)]
  have := oneOutstanding h
  simp only
  omega

theorem consumerWaitExact {n published : Nat} (h : Reachable published (n / 2)) :
    published % 2 ≠ (cursorAt 0 n).2 ↔ published = n / 2 + 1 := by
  rw [cursorExact 0 n (by decide)]
  simpa using fullExact h

end Warpdrive
