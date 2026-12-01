import Warpdrive.Parity

/-! `Consumer.try_wait()` → `wait(token=...)` on a probeable mbarrier channel, within one
straight-line trace region. `_End._probe`, `_take_token` and `_wait` in `channels.py` check
trace metadata before using the dynamic Boolean to decide whether to execute a blocking wait.
Only genuine, unmodified probes and legal slot arguments are inputs here. An end ID denotes
an `_EndRecord` identity (including its side), not a channel name or a physical barrier.

`ready` is the observed result for one participant. Interpreting the fast path as a safe
read needs the barrier protocol: a successful probe observed FULL for the intended generation,
and that credit remains valid until taken. We do not prove those hardware premises, memory
ordering, or progress of a blocking wait. Loop-carried tokens are re-stamped by the tracer;
its region, branch-merge, entry and back-edge checks are not modeled here. -/
namespace Warpdrive.ProbeToken

structure Key where
  endId : Nat
  slot : Option Nat  -- none for a ring, some j for fixed slot j
  deriving DecidableEq

inductive Event where
  | rawState (endId : Nat)  -- reading or assigning state invalidates every slot of the end
  | take (key : Key)        -- one traced step entry, not its dynamic distance in epochs
  deriving DecidableEq

/-- `_End._epoch`: number of end-wide raw accesses and number of steps for this key. -/
def stamp (trace : List Event) (k : Key) : Nat × Nat :=
  (trace.count (.rawState k.endId), trace.count (.take k))

structure Token where
  private mk ::
  key : Key
  epoch : Nat × Nat
  ready : Bool

def tryWait (trace : List Event) (k : Key) (ready : Bool) : Token :=
  ⟨k, stamp trace k, ready⟩

inductive Path where
  | reject | blocking | fast
  deriving DecidableEq

/-- `reject` is a trace error; `blocking` is a runtime wait, not a credit or a timeout. -/
def wait (trace : List Event) (k : Key) (t : Token) : Path :=
  if t.key = k ∧ t.epoch = stamp trace k then
    if t.ready then .fast else .blocking
  else .reject

/-- Characterization in terms of intervening *operations*, not equality of stored stamps. -/
theorem wait_after_probe (before between : List Event) (probed requested : Key) (ready : Bool) :
    wait (before ++ between) requested (tryWait before probed ready) =
      if probed = requested ∧ .rawState requested.endId ∉ between ∧ .take requested ∉ between
      then (if ready then .fast else .blocking) else .reject := by
  by_cases same : probed = requested
  · subst probed
    simp [wait, tryWait, stamp, Prod.ext_iff, List.count_eq_zero]
  · simp [wait, tryWait, same]

theorem fast_iff (before between : List Event) (probed requested : Key) (ready : Bool) :
    wait (before ++ between) requested (tryWait before probed ready) = .fast ↔
      probed = requested ∧ .rawState requested.endId ∉ between ∧ .take requested ∉ between ∧
      ready = true := by
  rw [wait_after_probe]
  split <;> rename_i h <;> cases ready <;> simp_all

theorem failed_probe_falls_back (before between : List Event) (k : Key)
    (noRaw : .rawState k.endId ∉ between) (noTake : .take k ∉ between) :
    wait (before ++ between) k (tryWait before k false) = .blocking := by
  simp [wait_after_probe, noRaw, noTake]

/-! Controls from `test/warpdrive/test_warpdrive_tokens.py`: a valid token survives another
fixed slot's wait; the two-stage ring repeats its physical stage *and* phase after four waits;
unrelated probes can have identical stamps. -/
private def ring : Key := ⟨0, none⟩
private def fixed (j : Nat) : Key := ⟨1, some j⟩

theorem other_slot_preserves_probe :
    wait [.take (fixed 0)] (fixed 1) (tryWait [] (fixed 1) true) = .fast := by decide

/-- Checking the two-stage hardware cursor instead of the trace stamp would grant this use. -/
theorem wrapped_cursor_rejects :
    let later := List.replicate 4 (Event.take ring)
    cursorAt 0 0 = cursorAt 0 (later.count (.take ring)) ∧
      wait later ring (tryWait [] ring true) = .reject := by decide

/-- A stamp-only check (even with the ready bit) would accept both wrong-key uses. -/
theorem stamp_without_key_aliases :
    let t := tryWait [] (fixed 0) true
    let otherEnd : Key := ⟨2, some 0⟩
    t.ready = true ∧ t.epoch = stamp [] otherEnd ∧ t.epoch = stamp [] (fixed 1) ∧
      wait [] otherEnd t = .reject ∧ wait [] (fixed 1) t = .reject := by decide

end Warpdrive.ProbeToken
