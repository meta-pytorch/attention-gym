import Warpdrive.Cert.Proof
import Warpdrive.Phase.Proof
import Warpdrive.RingFifo.Proof

/-! # Where the grant premise comes from

`Step.take` assumes `Grant`: a passing wait has observed every close it awaits. Real waits observe
one mbarrier word's completed phases. `grant_of_words` proves `Grant` from two facts about such words:

* `Paid`: a completed phase means every lane that pays the word arrived. `phase_paid` is that fact in the
  model of `Phase.phaseContract`, for one word; that the programmed count is the number of arrivals is
  `Arrival.arrivalContract`.
* `Passed`: a wait for epoch `n` passes only after its lap completed. `phase_passed` is that fact for one
  word; `ring_full_passed` and `ring_empty_passed` are it for the cursors of `RingFifo.ringContract`.

The **binding** stays a premise for every channel: that the words of a run in `Cert.Reach` are
instances of those models, so that these facts are `Paid` and `Passed` of its view. No theorem here
relates `Cert.Reach` to `RingFifo.Reachable` or `Phase.Reachable`. `ring_grant` takes the binding as
`Mirrors`. `ring_grant_single` constructs `Mirrors` only for `counted`, a trace built from the ring's own
counters, not for the trace of a run. -/
namespace Warpdrive.Cert
open FencePolicy (Side)

/-- Completed phases of side `s`'s word for slot `i` in rank `r`. -/
abbrev Completions := (s : Side) → (r i : Nat) → Nat

/-- Phase `g` of a slot's word completes only when every lane that pays it has closed its epoch. -/
def Paid (V : View) (tr : List Event) (done : Completions) : Prop :=
  ∀ s q r i g, i < V.chan.depth → V.owns s q (i + g * V.chan.depth) → r ∈ V.chan.sent s q.cta → g < done s r i →
    ∃ x ∈ tr, x.act = .close s ∧ x.who = q ∧ x.epoch = i + g * V.chan.depth

/-- The wait for epoch `n` in rank `r` passed: the awaited lap of its slot's word is complete. -/
def Passed (V : View) (done : Completions) (s : Side) (r n : Nat) : Prop :=
  let d := V.chan.depth
  match s with
  | .consumer => n / d < done .producer r (n % d)
  | .producer => d ≤ n → n / d - 1 < done .consumer r (n % d)

/-- **Word facts give the grant rule**, for any seats, rotation, placement and number of leases. -/
theorem grant_of_words {V : View} {tr done s p n} (pos : 0 < V.chan.depth) (paid : Paid V tr done)
    (passed : Passed V done s p.cta n) : Grant V tr s p n := by
  intro q m aw own go
  have split := Nat.mod_add_div m V.chan.depth
  have slot := Nat.mod_lt m pos
  cases s with
  | consumer =>
    simp only [Awaits] at aw; subst aw
    have := paid _ q p.cta _ (m / V.chan.depth) slot (by rw [Nat.mul_comm, split]; exact own) go passed
    rwa [Nat.mul_comm, split] at this
  | producer =>
    simp only [Awaits] at aw; subst aw
    have e : (m + V.chan.depth) / V.chan.depth - 1 = m / V.chan.depth := by
      rw [Nat.add_div_right _ pos]; simp
    have lap := passed (by omega)
    rw [e, Nat.add_mod_right] at lap
    have := paid _ q p.cta _ (m / V.chan.depth) slot (by rw [Nat.mul_comm, split]; exact own) go lap
    rwa [Nat.mul_comm, split] at this

/-! ## One word: `phaseContract` -/

/-- A completed phase was paid by every payer: `Paid` for one word. -/
theorem phase_paid {p isa s g i} (scope : Phase.ScopeCompatible p) (cert : Phase.PlanWitness p)
    (run : Phase.Reachable p isa s) (done : g < s.completed) (payer : i < p.payers) :
    Phase.Node.issue g i ∈ s.done :=
  have h := run.inv scope cert
  h.issued g i ((h.counts g i payer).mpr (.inl done))

/-- A wait for generation `g` passes only once it completed: `Passed` for one word. -/
theorem phase_passed {p isa s g w} (scope : Phase.ScopeCompatible p) (cert : Phase.PlanWitness p)
    (run : Phase.Reachable p isa s) (ready : Phase.Ready p s (.pass g w))
    (pass : isa.barrier.passes s.completed (p.operand g w)) : g < s.completed := by
  have := ((Phase.phaseContract p isa scope cert s run).probe g w ready).2.mp pass
  omega

/-! ## A ring's cursors: `ringContract` -/

section Ring
open RingFifo
variable {d : Nat} {B : Barrier} {low : Lowering} {s t : RingFifo.State}

theorem targets_pass {completed operand target : Nat} (h : Targets completed operand target)
    (pass : B.passes completed operand) : target < completed := by
  obtain ⟨doc, window, parity⟩ := h
  have := (B.documented completed operand (by omega) doc).mp pass
  rcases window with e | e
  · subst e; exact absurd parity.symm this
  · omega

theorem ring_full_passed (pos : 0 < d) (assumed : Assumes B low) (run : RingFifo.Reachable d B low s)
    (free : s.holdC = false) (pass : B.passes (s.full s.cIndex) s.cPhase) : s.cLap < s.full s.cIndex :=
  targets_pass ((ringContract d B low pos assumed).fullWaits s run free) pass

/-- On the first lap the producer awaits nothing; afterwards, the previous lap's return. -/
theorem ring_empty_passed (pos : 0 < d) (assumed : Assumes B low) (run : RingFifo.Reachable d B low s)
    (free : s.holdP = false) (waits : waitsOnEmpty low s = true) (pass : B.passes (s.empty s.pIndex) s.pPhase) :
    0 < s.pLap → s.pLap - 1 < s.empty s.pIndex := by
  intro lap
  rcases (ringContract d B low pos assumed).emptyWaits s run free waits with ⟨_, h⟩ | ⟨_, h, _⟩
  · exact targets_pass h pass
  · omega

theorem started_reading {a b : Fifo.State} (st : Fifo.Step d a b) (held : b.reading = true)
    (free : a.reading = false) : a.consumed < a.produced := by
  cases st with
  | startRead _ ready => exact ready
  | startWrite | publish => exact absurd (held.symm.trans free) (by simp)
  | finishRead => simp at held

theorem started_writing {a b : Fifo.State} (st : Fifo.Step d a b) (held : b.writing = true)
    (free : a.writing = false) : a.produced < a.consumed + d := by
  cases st with
  | startWrite _ room => exact room
  | startRead | finishRead => exact absurd (held.symm.trans free) (by simp)
  | publish => simp at held

/-- `tr` shows the closes the ring counted: every owner's, for each produced and consumed item. -/
structure Mirrors (V : View) (tr : List Event) (s : RingFifo.State) : Prop where
  depth : V.chan.depth = d
  produced : ∀ q m, V.owns .producer q m → m < s.produced → ∃ x ∈ tr, x.act = .close .producer ∧ x.who = q ∧ x.epoch = m
  consumed : ∀ q m, V.owns .consumer q m → m < s.consumed → ∃ x ∈ tr, x.act = .close .consumer ∧ x.who = q ∧ x.epoch = m

/-- **The grant rule holds for a single-word ring**: whenever the code's own wait passes, in
either lowering, the wait of item `consumed` or `produced` has observed what `Grant` says. -/
theorem ring_grant {V : View} {tr p} (pos : 0 < d) (assumed : Assumes B low) (run : RingFifo.Reachable d B low s)
    (mirror : Mirrors (d := d) V tr s) (step : RingFifo.Step d B low s t) :
    (t.holdC = true → s.holdC = false → Grant V tr .consumer p s.consumed) ∧
    (t.holdP = true → s.holdP = false → Grant V tr .producer p s.produced) := by
  have fifo := (ringContract d B low pos assumed).refines s t run step
  constructor
  · intro held free q m aw own _
    refine mirror.produced q m own ?_
    simp only [Awaits] at aw; subst aw
    exact started_reading fifo held free
  · intro held free q m aw own _
    refine mirror.consumed q m own ?_
    simp only [Awaits, mirror.depth] at aw
    have := started_writing fifo held free
    simp only [abstract] at this; omega

/-- The closes a ring with one lane per side has counted, as events of the view. Built from the
counters; that a run of the view logs these events is not proved. -/
def counted (who : Side → Part) (s : RingFifo.State) : List Event :=
  (List.range s.produced).map (fun m => ⟨m, who .producer, .close .producer, m⟩) ++
    (List.range s.consumed).map fun m => ⟨m, who .consumer, .close .consumer, m⟩

/-- **`Grant` for the counter-indexed trace** of a single-word ring with one lane per side: every wait
that passes has observed what `Grant` says of `counted who s`. -/
theorem ring_grant_single {V : View} {who : Side → Part} (depth : V.chan.depth = d)
    (single : ∀ s q m, V.owns s q m → q = who s) (pos : 0 < d) (assumed : Assumes B low)
    (run : RingFifo.Reachable d B low s) (step : RingFifo.Step d B low s t) :
    (t.holdC = true → s.holdC = false → Grant V (counted who s) .consumer (who .consumer) s.consumed) ∧
    (t.holdP = true → s.holdP = false → Grant V (counted who s) .producer (who .producer) s.produced) :=
  have mirror : Mirrors (d := d) V (counted who s) s :=
    { depth
      produced := fun q m own lt => ⟨⟨m, who .producer, .close .producer, m⟩,
        List.mem_append_left _ (List.mem_map.mpr ⟨m, List.mem_range.mpr lt, rfl⟩), rfl, (single _ q m own).symm, rfl⟩
      consumed := fun q m own lt => ⟨⟨m, who .consumer, .close .consumer, m⟩,
        List.mem_append_right _ (List.mem_map.mpr ⟨m, List.mem_range.mpr lt, rfl⟩), rfl, (single _ q m own).symm, rfl⟩ }
  ⟨(ring_grant pos assumed run mirror step).1, (ring_grant pos assumed run mirror step).2⟩

end Ring
end Warpdrive.Cert
