import Warpdrive.Barrier
import Warpdrive.Parity

/-! Control/phase model of the CTA-local, two-stage PTX witness in `../Witness.md`.

Assumed: initialization is visible to both warps; each producer iteration passes
one uniform successful EMPTY gate before either election, arms once with 8192
bytes and issues one copy to the selected stage and its FULL. The election
winners need not agree. We allow either arm/issue order, even when the particular
warp schedule restricts it. Each issue has one matching async payload effect and
one 8192-byte completion after that effect, possibly delayed past producer
progress. The 32 consumer lanes each pass their own FULL wait and return one
EMPTY ticket; lane zero executes the two loads in order before its arrival.
There are no other accesses to these barrier objects or transactions against them.

Each endpoint starts at tile zero and visits tiles in order, with the PTX cursor
update given by `cursorAt`. A true wait requires parity different from the current
barrier parity; we prove that this test names the intended previous phase, not
an arbitrary phase with the same parity. Initial EMPTY parity 1 is credited
without a release by assumption: the witness uses this convention, but PTX
9.4 describes phases starting at zero and does not explicitly describe this
initial wait; it is not synchronization with a fictitious prior arrival.
False polls and other irrelevant instructions stutter. Barrier transitions
have their own nodes; this permits postponement after readiness and includes
immediate transitions.
Natural counters are ghost counts over finite prefixes; for a fixed admissible
launch restrict the tile labels to its loop bound. This is not an ISA decoder,
progress guarantee, or claim of PTX proxy/visibility ordering. -/
namespace Warpdrive.TmaPhase

abbrev Stage := Fin 2
abbrev Lane := Fin 32

def slot (tile : Nat) : Stage := ⟨tile % 2, Nat.mod_lt _ (by decide)⟩
def phase (tile : Nat) : Nat := tile / 2

theorem tileIdentity (tile : Nat) : (slot tile).val + 2 * phase tile = tile := by
  simp [slot, phase]; omega

/-- Number of visits to this stage in the half-open prefix `[0, cursor)`. -/
def visits (stage : Stage) (cursor : Nat) : Nat := (cursor + (1 - stage.val)) / 2

@[simp] theorem visits_zero (stage : Stage) : visits stage 0 = 0 := by
  have := stage.isLt; simp [visits]; omega

theorem visits_mono (stage : Stage) {a b : Nat} (h : a ≤ b) : visits stage a ≤ visits stage b := by
  unfold visits; omega

@[simp] theorem visits_slot (tile : Nat) : visits (slot tile) tile = phase tile := by
  simp [visits, slot, phase]; omega

theorem visits_succ (stage : Stage) (tile : Nat) :
    visits stage (tile + 1) = visits stage tile + if stage = slot tile then 1 else 0 := by
  have bound := stage.isLt
  by_cases h : stage = slot tile
  · simp [h, visits, slot]; omega
  · have ne : stage.val ≠ tile % 2 := fun eq => h (Fin.ext eq)
    simp [h, visits]; omega

private def update {ι α : Type} [DecidableEq ι] (f : ι → α) (i : ι) (a : α) : ι → α :=
  fun j => if j = i then a else f j

/-- Endpoint counters track the next tile for each static instruction site.
Async and barrier counters track the next generation of each physical stage. -/
structure State where
  producer : Nat := 0
  armed : Nat := 0
  issued : Nat := 0
  written : Stage → Nat := fun _ => 0
  completed : Stage → Nat := fun _ => 0
  published : Stage → Nat := fun _ => 0
  consumer : Lane → Nat := fun _ => 0
  first : Nat := 0
  last : Nat := 0
  arrived : Lane → Nat := fun _ => 0
  released : Stage → Nat := fun _ => 0

def initial : State := {}

inductive Event where
  | producerWait (tile : Nat)
  | arm (tile : Nat) (elected : Lane)
  | issue (tile : Nat) (elected : Lane)
  | write (tile : Nat)
  | complete (tile : Nat)
  | publish (tile : Nat)
  | consumerWait (tile : Nat) (lane : Lane)
  | readFirst (tile : Nat)
  | readLast (tile : Nat)
  | arrive (tile : Nat) (lane : Lane)
  | release (tile : Nat)
  | idle
  deriving DecidableEq, Repr

/-- Pending FULL arrival and signed transaction count in the current phase,
normalized using the single arm and single transaction of the witness. -/
def fullArmed (s : State) (stage : Stage) : Bool := decide (s.published stage < visits stage s.armed)
def fullDone (s : State) (stage : Stage) : Bool := decide (s.published stage < s.completed stage)
def fullPending (s : State) (stage : Stage) : Nat := if fullArmed s stage then 0 else 1

def fullTx (s : State) (stage : Stage) : Int :=
  (if fullArmed s stage then 8192 else 0) - (if fullDone s stage then 8192 else 0)

def emptyMissing (s : State) (stage : Stage) : List Lane :=
  (List.finRange 32).filter fun lane => decide (visits stage (s.arrived lane) ≤ s.released stage)

def emptyPending (s : State) (stage : Stage) : Nat := (emptyMissing s stage).length

@[simp] theorem mem_emptyMissing {s : State} {stage : Stage} {lane : Lane} :
    lane ∈ emptyMissing s stage ↔ visits stage (s.arrived lane) ≤ s.released stage := by
  have mem : lane ∈ List.finRange 32 := by
    have atLane : lane.val < (List.finRange 32).length := by simp
    have eq : (List.finRange 32)[lane.val]'atLane = lane := List.getElem_finRange atLane
    exact eq ▸ List.getElem_mem atLane
  simp [emptyMissing, mem]

@[simp] theorem emptyPending_initial (stage : Stage) : emptyPending initial stage = 32 := by
  simp [emptyPending, emptyMissing, initial]
  decide

theorem emptyReady {s : State} {stage : Stage} :
    emptyPending s stage = 0 ↔ ∀ lane, s.released stage < visits stage (s.arrived lane) := by
  simp [emptyPending, List.length_eq_zero_iff, List.eq_nil_iff_forall_not_mem, Nat.not_le]

private theorem fullAccounting (s : State) (stage : Stage) :
    Barrier.Full 8192 (fullArmed s stage) (fullDone s stage) (fullPending s stage) (fullTx s stage) := by
  unfold fullPending fullTx
  cases fullArmed s stage <;> cases fullDone s stage
  · exact .init
  · exact .complete .init
  · exact .arm .init
  · exact .complete (.arm .init)

theorem fullReady {s : State} {stage : Stage} :
    fullPending s stage = 0 ∧ fullTx s stage = 0 ↔
      s.published stage < visits stage s.armed ∧ s.published stage < s.completed stage := by
  simpa [fullArmed, fullDone] using Barrier.fullReady (fullAccounting s stage) (by decide)

/-- In particular wait guards take only the runtime parity, not an equality on
absolute generations; phase matching is an invariant of finite executions. -/
def enabled (s : State) : Event → Prop
  | .producerWait n => n = s.producer ∧ n = s.armed ∧ n = s.issued ∧
      s.released (slot n) % 2 ≠ (cursorAt 1 n).2
  | .arm n _ => n = s.armed ∧ n < s.producer
  | .issue n _ => n = s.issued ∧ n < s.producer
  | .write n => phase n = s.written (slot n) ∧ s.written (slot n) < visits (slot n) s.issued
  | .complete n => phase n = s.completed (slot n) ∧ s.completed (slot n) < s.written (slot n)
  | .publish n => phase n = s.published (slot n) ∧
      fullPending s (slot n) = 0 ∧ fullTx s (slot n) = 0
  | .consumerWait n lane => n = s.consumer lane ∧ n = s.arrived lane ∧
      s.published (slot n) % 2 ≠ (cursorAt 0 n).2
  | .readFirst n => n = s.first ∧ n < s.consumer 0
  | .readLast n => n = s.last ∧ n < s.first
  | .arrive n lane => n = s.arrived lane ∧ n < s.consumer lane ∧ (lane = 0 → n < s.last)
  | .release n => phase n = s.released (slot n) ∧ emptyPending s (slot n) = 0
  | .idle => True

instance (s : State) (e : Event) : Decidable (enabled s e) := by
  cases e <;> unfold enabled <;> infer_instance

def advance (s : State) : Event → State
  | .producerWait _ => {s with producer := s.producer + 1}
  | .arm _ _ => {s with armed := s.armed + 1}
  | .issue _ _ => {s with issued := s.issued + 1}
  | .write n => {s with written := update s.written (slot n) (s.written (slot n) + 1)}
  | .complete n => {s with completed := update s.completed (slot n) (s.completed (slot n) + 1)}
  | .publish n => {s with published := update s.published (slot n) (s.published (slot n) + 1)}
  | .consumerWait _ lane => {s with consumer := update s.consumer lane (s.consumer lane + 1)}
  | .readFirst _ => {s with first := s.first + 1}
  | .readLast _ => {s with last := s.last + 1}
  | .arrive _ lane => {s with arrived := update s.arrived lane (s.arrived lane + 1)}
  | .release n => {s with released := update s.released (slot n) (s.released (slot n) + 1)}
  | .idle => s

def Step (s : State) (e : Event) (t : State) : Prop := enabled s e ∧ t = advance s e

inductive Steps : State → List Event → State → Prop where
  | nil (s : State) : Steps s [] s
  | cons {s e t es u} : Step s e t → Steps t es u → Steps s (e :: es) u

def Reach (s : State) : Prop := ∃ trace, Steps initial trace s

/-- The per-slot safety window and the phases of the two endpoints inside it.
`consumer` and `arrived` are independent for each lane (no consumer warp-lockstep
assumption is needed). -/
structure Window (s : State) (stage : Stage) : Prop where
  releasedPublished : s.released stage ≤ s.published stage
  publishedCompleted : s.published stage ≤ s.completed stage
  completedWritten : s.completed stage ≤ s.written stage
  writtenIssued : s.written stage ≤ visits stage s.issued
  publishedArmed : s.published stage ≤ visits stage s.armed
  issuedProducer : visits stage s.issued ≤ visits stage s.producer
  armedProducer : visits stage s.armed ≤ visits stage s.producer
  producerReleased : visits stage s.producer ≤ s.released stage + 1
  releasedArrived : ∀ lane, s.released stage ≤ visits stage (s.arrived lane)
  arrivedConsumer : ∀ lane, visits stage (s.arrived lane) ≤ visits stage (s.consumer lane)
  consumerPublished : ∀ lane, visits stage (s.consumer lane) ≤ s.published stage
  arrivedLast : visits stage (s.arrived 0) ≤ visits stage s.last
  lastFirst : visits stage s.last ≤ visits stage s.first
  firstConsumer : visits stage s.first ≤ visits stage (s.consumer 0)

private theorem window_initial (stage : Stage) : Window initial stage := by
  constructor <;> simp [initial]

private theorem producerWindow {s n} (w : Window s (slot n)) (hp : n = s.producer)
    (hi : n = s.issued) :
    s.released (slot n) ≤ s.published (slot n) ∧ s.published (slot n) ≤ phase n ∧
      phase n ≤ s.released (slot n) + 1 := by
  have lower := w.producerReleased
  have issued := w.writtenIssued
  rw [← hp, visits_slot] at lower
  rw [← hi, visits_slot] at issued
  have := w.publishedCompleted
  have := w.completedWritten
  exact ⟨w.releasedPublished, by omega, lower⟩

private theorem consumerWindow {s n lane} (w : Window s (slot n)) (hc : n = s.consumer lane)
    (ha : n = s.arrived lane) :
    s.released (slot n) ≤ phase n ∧ phase n ≤ s.published (slot n) ∧
      s.published (slot n) ≤ s.released (slot n) + 1 := by
  have arrived := w.releasedArrived lane
  have published := w.consumerPublished lane
  rw [← ha, visits_slot] at arrived
  rw [← hc, visits_slot] at published
  have := w.publishedCompleted
  have := w.completedWritten
  have := w.writtenIssued
  have := w.issuedProducer
  have := w.producerReleased
  exact ⟨arrived, published, by omega⟩

private theorem producerExact {s n} (w : Window s (slot n)) (h : enabled s (.producerWait n)) :
    s.released (slot n) = phase n ∧ s.published (slot n) = phase n := by
  obtain ⟨hp, _, hi, parity⟩ := h
  obtain ⟨_, _, _⟩ := producerWindow w hp hi
  rw [cursorExact 1 n (by decide)] at parity
  unfold phase at *
  simp only at parity
  omega

private theorem consumerExact {s n lane} (w : Window s (slot n)) (h : enabled s (.consumerWait n lane)) :
    s.published (slot n) = phase n + 1 ∧ s.released (slot n) = phase n := by
  obtain ⟨hc, ha, parity⟩ := h
  obtain ⟨_, _, _⟩ := consumerWindow w hc ha
  rw [cursorExact 0 n (by decide)] at parity
  unfold phase at *
  simp only [Nat.zero_add] at parity
  omega

private theorem window_step {s : State} {e : Event} {t : State} (h : Step s e t)
    (w : ∀ stage, Window s stage) (stage : Stage) : Window t stage := by
  obtain ⟨ok, rfl⟩ := h
  cases e with
  | producerWait n =>
    have eq := (producerExact (w (slot n)) ok).1
    obtain ⟨hp, _, _, _⟩ := ok
    have old := w stage
    refine { old with issuedProducer := ?_, armedProducer := ?_, producerReleased := ?_ } <;>
      simp only [advance]
    · exact Nat.le_trans old.issuedProducer (visits_mono stage (by omega))
    · exact Nat.le_trans old.armedProducer (visits_mono stage (by omega))
    · rw [← hp, visits_succ]
      by_cases same : stage = slot n
      · simp [same, eq]
      · rw [if_neg same, Nat.add_zero, hp]; exact old.producerReleased
  | arm n elected =>
    obtain ⟨ha, credit⟩ := ok
    have old := w stage
    refine { old with publishedArmed := ?_, armedProducer := ?_ } <;>
      simp only [advance]
    · exact Nat.le_trans old.publishedArmed (visits_mono stage (by omega))
    · exact visits_mono stage (by omega)
  | issue n elected =>
    obtain ⟨hi, credit⟩ := ok
    have old := w stage
    refine { old with writtenIssued := ?_, issuedProducer := ?_ } <;>
      simp only [advance]
    · exact Nat.le_trans old.writtenIssued (visits_mono stage (by omega))
    · exact visits_mono stage (by omega)
  | write n =>
    have old := w stage
    refine { old with completedWritten := ?_, writtenIssued := ?_ } <;>
      simp only [advance, update]
    · have prior := old.completedWritten
      split
      · rename_i same; subst stage; omega
      · exact prior
    · obtain ⟨_, credit⟩ := ok
      split
      · rename_i same; simpa [same] using credit
      · exact old.writtenIssued
  | complete n =>
    have old := w stage
    refine { old with publishedCompleted := ?_, completedWritten := ?_ } <;>
      simp only [advance, update]
    · have prior := old.publishedCompleted
      split
      · rename_i same; subst stage; omega
      · exact prior
    · obtain ⟨_, credit⟩ := ok
      split
      · rename_i same; simpa [same] using credit
      · exact old.completedWritten
  | publish n =>
    obtain ⟨_, ready⟩ := ok
    obtain ⟨armed, done⟩ := fullReady.mp ready
    have old := w stage
    refine { old with
      releasedPublished := ?_, publishedCompleted := ?_,
      publishedArmed := ?_, consumerPublished := ?_ } <;> simp only [advance, update]
    · have prior := old.releasedPublished
      split
      · rename_i same; subst stage; omega
      · exact prior
    · split
      · rename_i same; simpa [same] using done
      · exact old.publishedCompleted
    · split
      · rename_i same; simpa [same] using armed
      · exact old.publishedArmed
    · intro lane
      have prior := old.consumerPublished lane
      split
      · rename_i same; subst stage; omega
      · exact prior
  | consumerWait n lane =>
    have eq := (consumerExact (w (slot n)) ok).1
    obtain ⟨hc, _, _⟩ := ok
    have old := w stage
    refine { old with arrivedConsumer := ?_, consumerPublished := ?_, firstConsumer := ?_ } <;>
      simp only [advance, update]
    · intro other
      have prior := old.arrivedConsumer other
      split
      · rename_i same; subst other; exact Nat.le_trans prior (visits_mono stage (by omega))
      · exact prior
    · intro other
      split
      · rename_i same; subst other
        rw [← hc, visits_succ]
        by_cases here : stage = slot n
        · simp [here, eq]
        · rw [if_neg here, Nat.add_zero, hc]; exact old.consumerPublished lane
      · exact old.consumerPublished other
    · split
      · rename_i same; subst lane
        exact Nat.le_trans old.firstConsumer (visits_mono stage (by omega))
      · exact old.firstConsumer
  | readFirst n =>
    obtain ⟨hf, credit⟩ := ok
    have old := w stage
    refine { old with lastFirst := ?_, firstConsumer := ?_ } <;> simp only [advance]
    · exact Nat.le_trans old.lastFirst (visits_mono stage (by omega))
    · exact visits_mono stage (by omega)
  | readLast n =>
    obtain ⟨hl, credit⟩ := ok
    have old := w stage
    refine { old with arrivedLast := ?_, lastFirst := ?_ } <;> simp only [advance]
    · exact Nat.le_trans old.arrivedLast (visits_mono stage (by omega))
    · exact visits_mono stage (by omega)
  | arrive n lane =>
    obtain ⟨ha, credit, reader⟩ := ok
    have old := w stage
    refine { old with releasedArrived := ?_, arrivedConsumer := ?_, arrivedLast := ?_ } <;>
      simp only [advance, update]
    · intro other
      have prior := old.releasedArrived other
      split
      · rename_i same; subst other; exact Nat.le_trans prior (visits_mono stage (by omega))
      · exact prior
    · intro other
      split
      · rename_i same; subst other; exact visits_mono stage (by omega)
      · exact old.arrivedConsumer other
    · split
      · rename_i same; subst lane
        have := reader rfl
        exact visits_mono stage (by omega)
      · exact old.arrivedLast
  | release n =>
    obtain ⟨_, ready⟩ := ok
    have all := emptyReady.mp ready
    have old := w stage
    refine { old with releasedPublished := ?_, producerReleased := ?_, releasedArrived := ?_ } <;>
      simp only [advance, update]
    · split
      · rename_i same; subst stage
        have := all 0
        have := old.arrivedConsumer 0
        have := old.consumerPublished 0
        omega
      · exact old.releasedPublished
    · have prior := old.producerReleased
      split
      · rename_i same; subst stage; omega
      · exact prior
    · intro lane
      split
      · rename_i same; simpa [same] using all lane
      · exact old.releasedArrived lane
  | idle => exact w stage

theorem Steps.window {s trace t} (h : Steps s trace t) (base : ∀ stage, Window s stage) :
    ∀ stage, Window t stage := by
  induction h with
  | nil => exact base
  | cons step _ ih => exact ih (window_step step base)

theorem Reach.window {s} (h : Reach s) : ∀ stage, Window s stage := by
  obtain ⟨_, run⟩ := h
  exact run.window window_initial

theorem Steps.append {s xs t ys u} (left : Steps s xs t) (right : Steps t ys u) :
    Steps s (xs ++ ys) u := by
  induction left with
  | nil => exact right
  | cons step _ ih => exact .cons step (ih right)

theorem Reach.step {s e t} (h : Reach s) (step : Step s e t) : Reach t := by
  obtain ⟨trace, run⟩ := h
  exact ⟨trace ++ [e], run.append (.cons step (.nil _))⟩

theorem cursorIdentity {initialBit : Nat} (h : initialBit ≤ 1) (tile : Nat) :
    cursorAt initialBit tile = ((slot tile).val, (initialBit + phase tile) % 2) :=
  cursorExact initialBit tile h

/-- Even before a successful wait, the EMPTY operand names the current or
previous phase in the polling window (initial phase-zero credit excepted). -/
theorem producerPollWindow {s n} (reach : Reach s) (hp : n = s.producer) (hi : n = s.issued) :
    s.released (slot n) ≤ phase n ∧ phase n ≤ s.released (slot n) + 1 := by
  obtain ⟨_, _, _⟩ := producerWindow (reach.window (slot n)) hp hi
  omega

/-- The FULL operand names the current or previous phase on every poll. -/
theorem consumerPollWindow {s n lane} (reach : Reach s) (hc : n = s.consumer lane)
    (ha : n = s.arrived lane) : phase n ≤ s.published (slot n) ∧ s.published (slot n) ≤ phase n + 1 := by
  obtain ⟨_, _, _⟩ := consumerWindow (reach.window (slot n)) hc ha
  omega

/-- A true EMPTY wait observes the previous same-slot release, except when
`phase n = 0` and the initialized EMPTY provides credit without any release. -/
theorem producerWaitPhase {s n t} (reach : Reach s) (step : Step s (.producerWait n) t) :
    s.released (slot n) = phase n ∧ s.published (slot n) = phase n :=
  producerExact (reach.window (slot n)) step.1

/-- A true FULL wait observes publication of this tile, not merely a toggled
bit from some generation of the same stage. -/
theorem consumerWaitPhase {s n lane t} (reach : Reach s) (step : Step s (.consumerWait n lane) t) :
    s.published (slot n) = phase n + 1 ∧ s.released (slot n) = phase n :=
  consumerExact (reach.window (slot n)) step.1

private theorem publishPre {s n} (w : Window s (slot n)) (h : enabled s (.publish n)) :
    s.released (slot n) = s.published (slot n) := by
  have armed := (fullReady.mp h.2).1
  have := w.armedProducer
  have := w.producerReleased
  have := w.releasedPublished
  omega

private theorem releasePre {s n} (w : Window s (slot n)) (h : enabled s (.release n)) :
    s.published (slot n) = s.released (slot n) + 1 := by
  have := emptyReady.mp h.2 0
  have := w.arrivedConsumer 0
  have := w.consumerPublished 0
  have := w.publishedCompleted
  have := w.completedWritten
  have := w.writtenIssued
  have := w.issuedProducer
  have := w.producerReleased
  omega

private theorem parity_step {s e t} (step : Step s e t) (reach : Reach s) (stage : Stage)
    (prev : Reachable (s.published stage) (s.released stage)) :
    Reachable (t.published stage) (t.released stage) := by
  obtain ⟨ok, rfl⟩ := step
  cases e with
  | publish n =>
    simp only [advance, update]
    split
    · rename_i same; subst stage
      exact prev.publish (congrArg (· % 2) (publishPre (reach.window _) ok))
    · exact prev
  | release n =>
    simp only [advance, update]
    split
    · rename_i same; subst stage
      exact prev.release (by have := releasePre (reach.window _) ok; omega)
    · exact prev
  | _ => exact prev

/-- Concrete publication/release project to the original one-slot parity
machine; all other instruction and async events stutter in that projection. -/
theorem Reach.parity {s} (reach : Reach s) (stage : Stage) :
    Reachable (s.published stage) (s.released stage) := by
  obtain ⟨trace, run⟩ := reach
  have project {a xs b} (suffix : Steps a xs b) (ha : Reach a)
      (prev : Reachable (a.published stage) (a.released stage)) :
      Reachable (b.published stage) (b.released stage) := by
    induction suffix with
    | nil => exact prev
    | cons step _ ih => exact ih (ha.step step) (parity_step step ha stage prev)
  exact project run ⟨[], .nil _⟩ .init

/-- The whole grant-to-arrival interval is active, including any part of the
reader's two loads (lane zero). -/
def LaneActive (s : State) (stage : Stage) (lane : Lane) : Prop :=
  visits stage (s.arrived lane) < visits stage (s.consumer lane)

/-- From issue through completion, no old consumer still holds a credit and
no new consumer can acquire one for this stage. This is control exclusion,
not PTX ordering between conflicting effects in different proxies. -/
theorem inFlightExcludesReader {s stage} (reach : Reach s)
    (inFlight : s.completed stage < visits stage s.issued) (lane : Lane) :
    ¬ LaneActive s stage lane := by
  have w := reach.window stage
  have := w.publishedCompleted
  have := w.issuedProducer
  have := w.producerReleased
  have := w.releasedArrived lane
  have := w.consumerPublished lane
  unfold LaneActive
  omega

theorem writeExcludesReader {s n t} (reach : Reach s) (step : Step s (.write n) t) (lane : Lane) :
    ¬ LaneActive s (slot n) lane :=
  inFlightExcludesReader reach (Nat.lt_of_le_of_lt (reach.window _).completedWritten step.1.2) lane

/-- A lane arrival spends a matching ticket in this EMPTY phase, not a ticket
from a previous or future generation. -/
theorem arrivalPhase {s n lane t} (reach : Reach s) (step : Step s (.arrive n lane) t) :
    s.released (slot n) = phase n ∧ s.published (slot n) = phase n + 1 ∧
      lane ∈ emptyMissing s (slot n) ∧ lane ∉ emptyMissing t (slot n) := by
  obtain ⟨⟨ha, active, _⟩, rfl⟩ := step
  have w := reach.window (slot n)
  have hr := w.releasedArrived lane
  have credit := visits_mono (slot n) (show n + 1 ≤ s.consumer lane by omega)
  rw [← ha, visits_slot] at hr
  simp only [visits_succ, if_pos rfl, if_true, visits_slot] at credit
  have := w.consumerPublished lane
  have := w.publishedCompleted
  have := w.completedWritten
  have := w.writtenIssued
  have := w.issuedProducer
  have := w.producerReleased
  have eqR : s.released (slot n) = phase n := by omega
  have eqP : s.published (slot n) = phase n + 1 := by omega
  exact ⟨eqR, eqP, by simp [← ha, eqR], by simp [advance, update, ← ha, visits_succ, eqR]⟩

/-- Each count-one arrival removes exactly its bound lane's ticket. -/
theorem arrivalDecrementsPending {s n lane t} (reach : Reach s) (step : Step s (.arrive n lane) t) :
    emptyPending t (slot n) + 1 = emptyPending s (slot n) := by
  obtain ⟨_, _, owed, paid⟩ := arrivalPhase reach step
  have unique : (emptyMissing s (slot n)).Nodup := by
    have lanes : (List.finRange 32).Nodup := by decide
    exact List.Pairwise.filter _ lanes
  obtain ⟨_, rfl⟩ := step
  have eq : emptyMissing (advance s (.arrive n lane)) (slot n) =
      (emptyMissing s (slot n)).erase lane := by
    rw [unique.erase_eq_filter]
    unfold emptyMissing
    rw [List.filter_filter]
    apply List.filter_congr
    intro other _
    by_cases same : other = lane
    · subst other
      have noTicket := mt mem_emptyMissing.mpr paid
      simp [noTicket]
    · simp [advance, update, same]
  unfold emptyPending
  rw [eq, List.length_erase_of_mem owed]
  have pos := List.length_pos_iff.mpr (List.ne_nil_of_mem owed)
  omega

/-- Split an admitted trace around a predecessor event, preserving the states
on both sides for subsequent phase or ancestry arguments. -/
theorem Steps.locate {s trace t e} (run : Steps s trace t) (seen : e ∈ trace) :
    ∃ pre a b post, trace = pre ++ e :: post ∧ Steps s pre a ∧ Step a e b ∧ Steps b post t := by
  induction run with
  | nil => simp at seen
  | @cons s first mid rest t step tail ih =>
    rcases List.mem_cons.mp seen with rfl | later
    · exact ⟨[], s, mid, rest, rfl, .nil _, step, tail⟩
    · obtain ⟨pre, a, b, post, eq, lead, atEvent, finish⟩ := ih later
      exact ⟨first :: pre, a, b, post, by simp [eq], .cons step lead, atEvent, finish⟩

private inductive Site where
  | producer | arm | issue | write (stage : Stage) | complete (stage : Stage) | publish (stage : Stage)
  | consumer (lane : Lane) | first | last | arrive (lane : Lane) | release (stage : Stage)
  deriving DecidableEq

private def State.count (s : State) : Site → Nat
  | .producer => s.producer
  | .arm => s.armed
  | .issue => s.issued
  | .write stage => s.written stage
  | .complete stage => s.completed stage
  | .publish stage => s.published stage
  | .consumer lane => s.consumer lane
  | .first => s.first
  | .last => s.last
  | .arrive lane => s.arrived lane
  | .release stage => s.released stage

private def Event.site : Event → Option Site
  | .producerWait _ => some .producer
  | .arm _ _ => some .arm
  | .issue _ _ => some .issue
  | .write n => some (.write (slot n))
  | .complete n => some (.complete (slot n))
  | .publish n => some (.publish (slot n))
  | .consumerWait _ lane => some (.consumer lane)
  | .readFirst _ => some .first
  | .readLast _ => some .last
  | .arrive _ lane => some (.arrive lane)
  | .release n => some (.release (slot n))
  | .idle => none

private def Event.index : Event → Nat
  | .producerWait n | .arm n _ | .issue n _ | .consumerWait n _ | .readFirst n | .readLast n |
    .arrive n _ => n
  | .write n | .complete n | .publish n | .release n => phase n
  | .idle => 0

private theorem count_step (s : State) (e : Event) (site : Site) :
    (advance s e).count site = if e.site = some site then s.count site + 1 else s.count site := by
  cases e <;> cases site <;> simp [advance, update, Event.site, State.count, eq_comm] <;>
    split <;> simp_all

private theorem index_step {s e site} (ok : enabled s e) (hit : e.site = some site) :
    e.index = s.count site := by
  cases e <;> simp [Event.site] at hit <;> subst site <;>
    exact ok.1

private theorem Steps.monotone {s trace t} (run : Steps s trace t) (site : Site) :
    s.count site ≤ t.count site := by
  induction run with
  | nil => exact Nat.le_refl _
  | cons step _ ih =>
    obtain ⟨_, rfl⟩ := step
    rw [count_step] at ih
    split at ih <;> omega

private theorem Steps.crossed {s trace t} (run : Steps s trace t) {site : Site} {n : Nat}
    (before : s.count site ≤ n) (after : n < t.count site) :
    ∃ e ∈ trace, e.site = some site ∧ e.index = n := by
  induction run with
  | nil => omega
  | @cons s e mid tail t step _ ih =>
    by_cases h : mid.count site ≤ n
    · obtain ⟨prev, seen, key, eq⟩ := ih h after
      exact ⟨prev, List.mem_cons_of_mem _ seen, key, eq⟩
    · obtain ⟨ok, rfl⟩ := step
      rw [count_step] at h
      have hit : e.site = some site := by
        by_cases same : e.site = some site
        · exact same
        · rw [if_neg same] at h; omega
      simp only [hit, if_true] at h
      exact ⟨e, by simp, hit, by have := index_step ok hit; omega⟩

private theorem Steps.seen {trace s} {site : Site} {n : Nat} (run : Steps initial trace s)
    (after : n < s.count site) : ∃ e ∈ trace, e.site = some site ∧ e.index = n :=
  run.crossed (by cases site <;> exact Nat.zero_le _) after

/-- A granted tile cannot take a second successful producer wait, even after
arbitrarily many intervening events and ring wraps. -/
theorem noDuplicateProducerGrant {s n t trace u v} (grant : Step s (.producerWait n) t)
    (more : Steps t trace u) : ¬ Step u (.producerWait n) v := by
  obtain ⟨ok, rfl⟩ := grant
  have prev := ok.1
  have later := more.monotone .producer
  change s.producer + 1 ≤ u.producer at later
  intro dup
  have next := dup.1.1
  omega

/-- A granted tile cannot take a second successful FULL wait for the same lane. -/
theorem noDuplicateConsumerGrant {s n lane t trace u v} (grant : Step s (.consumerWait n lane) t)
    (more : Steps t trace u) : ¬ Step u (.consumerWait n lane) v := by
  obtain ⟨ok, rfl⟩ := grant
  have prev := ok.1
  have later := more.monotone (.consumer lane)
  change (update s.consumer lane (s.consumer lane + 1)) lane ≤ u.consumer lane at later
  simp [update] at later
  intro dup
  have next := dup.1.1
  omega

private theorem tileUnique {a b : Nat} (stage : slot a = slot b) (gen : phase a = phase b) : a = b := by
  rw [← tileIdentity a, ← tileIdentity b, stage, gen]

private theorem seenProducer {trace s n} (run : Steps initial trace s) (h : n < s.producer) :
    .producerWait n ∈ trace := by
  obtain ⟨e, mem, site, index⟩ := run.seen (site := .producer) h
  cases e <;> simp [Event.site, Event.index] at site index
  simpa [index] using mem

private theorem seenIssue {trace s n} (run : Steps initial trace s) (h : n < s.issued) :
    ∃ lane, .issue n lane ∈ trace := by
  obtain ⟨e, mem, site, index⟩ := run.seen (site := .issue) h
  cases e <;> simp [Event.site, Event.index] at site index
  exact ⟨_, index ▸ mem⟩

private theorem seenWrite {trace s n} (run : Steps initial trace s)
    (h : phase n < s.written (slot n)) : .write n ∈ trace := by
  obtain ⟨e, mem, site, index⟩ := run.seen (site := .write (slot n)) h
  cases e <;> simp [Event.site, Event.index] at site index
  simpa only [tileUnique site index] using mem

private theorem seenComplete {trace s n} (run : Steps initial trace s)
    (h : phase n < s.completed (slot n)) : .complete n ∈ trace := by
  obtain ⟨e, mem, site, index⟩ := run.seen (site := .complete (slot n)) h
  cases e <;> simp [Event.site, Event.index] at site index
  simpa only [tileUnique site index] using mem

private theorem seenPublish {trace s n} (run : Steps initial trace s)
    (h : phase n < s.published (slot n)) : .publish n ∈ trace := by
  obtain ⟨e, mem, site, index⟩ := run.seen (site := .publish (slot n)) h
  cases e <;> simp [Event.site, Event.index] at site index
  simpa only [tileUnique site index] using mem

private theorem seenConsumer {trace s n lane} (run : Steps initial trace s) (h : n < s.consumer lane) :
    .consumerWait n lane ∈ trace := by
  obtain ⟨e, mem, site, index⟩ := run.seen (site := .consumer lane) h
  cases e <;> simp [Event.site, Event.index] at site index
  simpa only [site, index] using mem

private theorem seenFirst {trace s n} (run : Steps initial trace s) (h : n < s.first) :
    .readFirst n ∈ trace := by
  obtain ⟨e, mem, site, index⟩ := run.seen (site := .first) h
  cases e <;> simp [Event.site, Event.index] at site index
  simpa only [index] using mem

private theorem seenLast {trace s n} (run : Steps initial trace s) (h : n < s.last) :
    .readLast n ∈ trace := by
  obtain ⟨e, mem, site, index⟩ := run.seen (site := .last) h
  cases e <;> simp [Event.site, Event.index] at site index
  simpa only [index] using mem

private theorem seenArrival {trace s n lane} (run : Steps initial trace s) (h : n < s.arrived lane) :
    .arrive n lane ∈ trace := by
  obtain ⟨e, mem, site, index⟩ := run.seen (site := .arrive lane) h
  cases e <;> simp [Event.site, Event.index] at site index
  simpa only [site, index] using mem

private theorem seenRelease {trace s n} (run : Steps initial trace s)
    (h : phase n < s.released (slot n)) : .release n ∈ trace := by
  obtain ⟨e, mem, site, index⟩ := run.seen (site := .release (slot n)) h
  cases e <;> simp [Event.site, Event.index] at site index
  simpa only [tileUnique site index] using mem

private theorem passed_tile {n cursor : Nat} :
    phase n < visits (slot n) cursor ↔ n < cursor := by
  constructor
  · intro h
    by_cases lt : n < cursor
    · exact lt
    · have le := visits_mono (slot n) (Nat.le_of_not_gt lt)
      rw [visits_slot] at le
      omega
  · intro h
    have le := visits_mono (slot n) (show n + 1 ≤ cursor by omega)
    simpa [visits_succ] using le

/-! The local predecessor lemmas operate on a prefix strictly before the
specified step. Use `Steps.locate` repeatedly to obtain an ordered path,
not just membership of multiple events in the same prefix. -/

theorem issuePredecessor {trace s n elected t} (run : Steps initial trace s)
    (step : Step s (.issue n elected) t) : .producerWait n ∈ trace :=
  seenProducer run step.1.2

theorem writePredecessor {trace s n t} (run : Steps initial trace s)
    (step : Step s (.write n) t) : ∃ elected, .issue n elected ∈ trace :=
  seenIssue run (passed_tile.mp (step.1.1 ▸ step.1.2))

theorem completePredecessor {trace s n t} (run : Steps initial trace s)
    (step : Step s (.complete n) t) : .write n ∈ trace :=
  seenWrite run (step.1.1 ▸ step.1.2)

theorem publishPredecessors {trace s n t} (run : Steps initial trace s)
    (step : Step s (.publish n) t) : .complete n ∈ trace ∧ ∃ elected, .arm n elected ∈ trace := by
  obtain ⟨armed, done⟩ := fullReady.mp step.1.2
  have arm : n < s.armed := passed_tile.mp (step.1.1 ▸ armed)
  refine ⟨seenComplete run (step.1.1 ▸ done), ?_⟩
  obtain ⟨e, mem, site, index⟩ := run.seen (site := .arm) arm
  cases e <;> simp [Event.site, Event.index] at site index
  exact ⟨_, index ▸ mem⟩

theorem fullWaitPredecessor {trace s n lane t} (run : Steps initial trace s)
    (step : Step s (.consumerWait n lane) t) : .publish n ∈ trace := by
  have observed := (consumerWaitPhase ⟨trace, run⟩ step).1
  exact seenPublish run (by omega)

theorem readFirstPredecessor {trace s n t} (run : Steps initial trace s)
    (step : Step s (.readFirst n) t) : .consumerWait n 0 ∈ trace :=
  seenConsumer run step.1.2

theorem readLastPredecessor {trace s n t} (run : Steps initial trace s)
    (step : Step s (.readLast n) t) : .readFirst n ∈ trace :=
  seenFirst run step.1.2

theorem arrivalPredecessors {trace s n lane t} (run : Steps initial trace s)
    (step : Step s (.arrive n lane) t) :
    .consumerWait n lane ∈ trace ∧ (lane = 0 → .readLast n ∈ trace) :=
  ⟨seenConsumer run step.1.2.1, fun reader => seenLast run (step.1.2.2 reader)⟩

theorem releasePredecessor {trace s n t} (run : Steps initial trace s)
    (step : Step s (.release n) t) (lane : Lane) : .arrive n lane ∈ trace :=
  seenArrival run (passed_tile.mp (step.1.1 ▸ emptyReady.mp step.1.2 lane))

theorem emptyWaitPredecessor {trace s n t} (run : Steps initial trace s)
    (step : Step s (.producerWait n) t) (reuse : 2 ≤ n) : .release (n - 2) ∈ trace := by
  have same : slot (n - 2) = slot n := by apply Fin.ext; simp [slot]; omega
  have next : phase (n - 2) + 1 = phase n := by unfold phase; omega
  have observed := (producerWaitPhase ⟨trace, run⟩ step).1
  exact seenRelease run (by rw [same, observed]; omega)

theorem fullWaitCompletionPredecessor {trace s n lane t} (run : Steps initial trace s)
    (step : Step s (.consumerWait n lane) t) : .complete n ∈ trace := by
  obtain ⟨pre, _, _, post, eq, lead, publish, _⟩ := run.locate (fullWaitPredecessor run step)
  have complete := (publishPredecessors lead publish).1
  simp [eq, complete]

theorem refillWaitArrivalPredecessor {trace s n t} (run : Steps initial trace s)
    (step : Step s (.producerWait (n + 2)) t) (lane : Lane) : .arrive n lane ∈ trace := by
  have release : .release n ∈ trace := by
    simpa using emptyWaitPredecessor run step (by omega)
  obtain ⟨pre, _, _, post, eq, lead, release, _⟩ := run.locate release
  have arrival := releasePredecessor lead release lane
  simp [eq, arrival]

/-- Before a FULL arrive-on in the next same-slot phase, the preceding phase
has already had a true wait (in fact by every bound consumer lane). -/
theorem nextFullArmWaited {trace s n elected t} (run : Steps initial trace s)
    (step : Step s (.arm (n + 2) elected) t) (lane : Lane) : .consumerWait n lane ∈ trace := by
  obtain ⟨_, _, _, _, eq, lead, grant, _⟩ := run.locate (seenProducer run step.1.2)
  obtain ⟨_, _, _, _, eq', lead', arrival, _⟩ :=
    lead.locate (refillWaitArrivalPredecessor lead grant lane)
  have wait := (arrivalPredecessors lead' arrival).1
  simp [eq, eq', wait]

/-- Before an EMPTY arrive-on in the next same-slot phase, the producer has
already waited successfully on its preceding phase. For the first visit this
is only the initialized precredit. -/
theorem emptyArrivalWaited {trace s n lane t} (run : Steps initial trace s)
    (step : Step s (.arrive n lane) t) : .producerWait n ∈ trace := by
  have w := run.window window_initial (slot n)
  have c := passed_tile.mpr step.1.2.1
  have := w.consumerPublished lane
  have := w.publishedCompleted
  have := w.completedWritten
  have := w.writtenIssued
  have := w.issuedProducer
  exact seenProducer run (passed_tile.mp (by omega))

private def execute (s : State) : List Event → Option State
  | [] => some s
  | e :: es => if enabled s e then execute (advance s e) es else none

private theorem execute_sound {s trace t} (h : execute s trace = some t) : Steps s trace t := by
  induction trace generalizing s with
  | nil => simp [execute] at h; subst t; exact .nil _
  | cons e es ih =>
    simp only [execute] at h
    split at h
    · rename_i ok; exact .cons ⟨ok, rfl⟩ (ih h)
    · simp at h

private def submit (n : Nat) : List Event := [.producerWait n, .arm n 0, .issue n 1]

private def fill (n : Nat) : List Event := [.write n, .complete n, .publish n]

private def consume (n : Nat) : List Event :=
  (List.finRange 32).map (.consumerWait n ·) ++ [.readFirst n, .readLast n] ++
  (List.finRange 32).map (.arrive n ·) ++ [.release n]

set_option maxRecDepth 4096 in
set_option maxHeartbeats 2000000 in
/-- Both initial credits can be taken before either completion. Stage one can
publish before stage zero; stage zero is then filled and released a second time. -/
theorem reuseNonvacuous : ∃ trace s, Steps initial trace s ∧
    .write 0 ∈ trace ∧ .readLast 0 ∈ trace ∧ .write 2 ∈ trace ∧ .readLast 2 ∈ trace ∧
    s.released 0 = 2 ∧ s.released 1 = 1 := by
  let trace := submit 0 ++ submit 1 ++ fill 1 ++ fill 0 ++ consume 0 ++ consume 1 ++
    submit 2 ++ fill 2 ++ consume 2
  let check := (execute initial trace).map fun s => (s.released 0, s.released 1)
  have result : check = some (2, 1) := by decide
  cases h : execute initial trace with
  | none => simp [check, h] at result
  | some s =>
    have epochs : (s.released 0, s.released 1) = (2, 1) := by simpa [check, h] using result
    exact ⟨trace, s, execute_sound h, by decide, by decide, by decide, by decide,
      congrArg Prod.fst epochs, congrArg Prod.snd epochs⟩

/-- In the relaxed model, completion before arming produces the signed
intermediate count without publishing the FULL phase. -/
theorem completionBeforeArmNonvacuous : ∃ s,
    Steps initial [.producerWait 0, .issue 0 1, .write 0, .complete 0] s ∧
      fullPending s 0 = 1 ∧ fullTx s 0 = -8192 := by
  let trace := [Event.producerWait 0, .issue 0 1, .write 0, .complete 0]
  let check := (execute initial trace).map fun s => (fullPending s 0, fullTx s 0)
  have result : check = some (1, -8192) := by decide
  cases h : execute initial trace with
  | none => simp [check, h] at result
  | some s =>
    have counts : (fullPending s 0, fullTx s 0) = (1, -8192) := by simpa [check, h] using result
    exact ⟨s, execute_sound h, congrArg Prod.fst counts, congrArg Prod.snd counts⟩

end Warpdrive.TmaPhase
