import Warpdrive.Actors
import Warpdrive.BarrierLowering
import Warpdrive.Transactions
import Warpdrive.BulkModel

/-! Small-step operational fragment after CTA initialization. Local role PCs,
once-only copy callbacks and physical register contents are the only enables.
In particular this machine has neither absolute barrier epochs nor a predicate
that requires an effect or a signal to be ordered with another role's accesses. -/
namespace Warpdrive.Device
open TmaPhase (Event Stage slot phase)

structure State where
  actors : Actors.State := Actors.initial
  queues : Transactions.Engine := Transactions.initial
  bars : BarrierLowering.State := BarrierLowering.initial

def initial : State := {}

inductive Action where
  | role (op : Actors.Action) | write (cookie : Nat) | complete (cookie : Nat)
  | full (stage : Stage) | empty (stage : Stage) | stutter

/-- Stage-only completion notifications: the device does not know which
logical generation to assign to a phase transition. -/
def effect (d : State) : Action → Event
  | .role a => Actors.emit d.actors a
  | .write n => .write n | .complete n => .complete n
  | .full j => .publish j.val | .empty j => .release j.val | .stutter => .idle

def waitOK (d : State) : Event → Prop
  | .producerWait n => (d.bars.empty (slot n)).wait (cursorAt 1 n).2
  | .consumerWait n _ => (d.bars.full (slot n)).wait (cursorAt 0 n).2
  | _ => True

def enabled (iterations : Nat) (d : State) : Action → Prop
  | .role a => Actors.atPC iterations d.actors a ∧ waitOK d (Actors.emit d.actors a)
  | .write n => d.queues.pending n | .complete n => d.queues.finishing n
  | .full j => (d.bars.full j).ready | .empty j => (d.bars.empty j).ready
  | .stutter => True

instance (n : Nat) (d : State) (a : Action) : Decidable (enabled n d a) := by
  cases a with
  | role op => cases op <;> simp only [enabled, Actors.atPC, Actors.emit, waitOK] <;> infer_instance
  | _ => unfold enabled; infer_instance

def advance (d : State) (a : Action) : State :=
  ⟨match a with | .role op => Actors.advance d.actors op | _ => d.actors,
   Transactions.applyEvent d.queues (effect d a), BarrierLowering.applyEvent d.bars (effect d a)⟩

inductive Run (iterations : Nat) : State → List Action → State → Prop where
  | stop (d) : Run iterations d [] d
  | step {d a actions final} : enabled iterations d a → Run iterations (advance d a) actions final →
      Run iterations d (a :: actions) final

structure Related (d : State) (s : TmaPhase.State) : Prop where
  actors : Actors.Agrees d.actors s
  queues : Transactions.Agrees d.queues s
  bars : BarrierLowering.Relation d.bars s

theorem related_initial : Related initial TmaPhase.initial :=
  ⟨Actors.initial_agrees, Transactions.initial_agrees, BarrierLowering.relation_initial⟩

private def label (d : State) (s : TmaPhase.State) : Action → Event
  | .full j => .publish (2 * s.published j + j.val)
  | .empty j => .release (2 * s.released j + j.val)
  | a => effect d a

private theorem stageOf (g : Nat) (j : Stage) : slot (2*g + j.val) = j := by
  apply Fin.ext; simp [slot, Nat.mod_eq_of_lt j.isLt]

private theorem generationOf (g : Nat) (j : Stage) : phase (2*g + j.val) = g := by
  have := j.isLt; unfold phase; omega

private theorem guarded {iterations d s a} (r : Related d s) (reach : TmaPhase.Reach s)
    (ok : enabled iterations d a) : TmaPhase.enabled s (label d s a) := by
  cases a with
  | role a =>
    apply Actors.enabled r.actors ok.1
    have h := ok.2
    cases a with
    | acquire => exact (r.bars.emptyWait _ _).mp h
    | consume l => exact (r.bars.fullWait _ _).mp h
    | _ => trivial
  | write n => exact Transactions.enabledWrite reach r.queues ok
  | complete n => exact Transactions.enabledComplete reach r.queues ok
  | full j => simpa only [label, TmaPhase.enabled, stageOf, generationOf, true_and] using
        And.intro (generationOf (s.published j) j) ((r.bars.fullReady j).mp ok)
  | empty j => simpa only [label, TmaPhase.enabled, stageOf, generationOf, true_and] using
        And.intro (generationOf (s.released j) j) ((r.bars.emptyReady j).mp ok)
  | stutter => trivial

private theorem sameBarEffect (d : State) (s : TmaPhase.State) (a : Action) :
    BarrierLowering.applyEvent d.bars (effect d a) = BarrierLowering.applyEvent d.bars (label d s a) := by
  cases a <;> try rfl
  all_goals rename_i j; have eq : slot j.val = j := Fin.ext (Nat.mod_eq_of_lt j.isLt)
  all_goals simp [effect, label, BarrierLowering.applyEvent, stageOf, eq]

private theorem preserved {iterations d s a} (r : Related d s) (reach : TmaPhase.Reach s)
    (ok : enabled iterations d a) : Related (advance d a) (TmaPhase.advance s (label d s a)) := by
  have abstractOK := guarded r reach ok
  constructor
  · cases a with
    | role op => exact Actors.preserves r.actors ok.1
    | _ => exact Actors.other r.actors _ trivial
  · have same : Transactions.applyEvent d.queues (effect d a) = Transactions.applyEvent d.queues (label d s a) := by
      cases a <;> rfl
    change Transactions.Agrees (Transactions.applyEvent _ _) _
    rw [same]; exact Transactions.preserves reach r.queues abstractOK
  · change BarrierLowering.Relation (BarrierLowering.applyEvent _ _) _
    rw [sameBarEffect]; exact BarrierLowering.step_preserves reach r.bars ⟨abstractOK,rfl⟩

theorem step_projects {iterations d s a} (r : Related d s) (reach : TmaPhase.Reach s)
    (ok : enabled iterations d a) : ∃ e t, TmaPhase.Step s e t ∧ Related (advance d a) t :=
  ⟨label d s a, _, ⟨guarded r reach ok,rfl⟩, preserved r reach ok⟩

/-- Project only data effects, not the address of the barrier. A write represents
all 4,096 elements in the issued transfer; the logical cookie is an issue identity. -/
def payloadEvent : Event → Option Event
  | .write n => some (.write n) | .readFirst n => some (.readFirst n)
  | .readLast n => some (.readLast n) | _ => none

def payloadTrace : State → List Action → List Event
  | _, [] => []
  | d, a :: rest => (payloadEvent (effect d a)).toList ++ payloadTrace (advance d a) rest

/-- Physical → logical simulation (the direction needed for safety). A phase
trace is produced, not supplied by the caller. No action is dropped from the
payload log, even in a prefix ending with an in-flight transaction. -/
theorem Run.simulates {n d cmds final} (run : Run n d cmds final) {s}
    (reach : TmaPhase.Reach s) (r : Related d s) : ∃ es t,
    TmaPhase.Steps s es t ∧ Related final t ∧ es.filterMap payloadEvent = payloadTrace d cmds := by
  induction run generalizing s with
  | stop => exact ⟨[],s,.nil _,r,rfl⟩
  | @step d a cmds final ok _ ih =>
    have step : TmaPhase.Step s (label d s a) (TmaPhase.advance s (label d s a)) := ⟨guarded r reach ok,rfl⟩
    obtain ⟨es,t,suffix,rel,log⟩ := ih (reach.step step) (preserved r reach ok)
    refine ⟨label d s a :: es,t,.cons step suffix,rel,?_⟩
    have same : payloadEvent (label d s a) = payloadEvent (effect d a) := by cases a <;> rfl
    simp only [List.filterMap_cons, same, payloadTrace]; rw [← log]; cases payloadEvent (effect d a) <;> rfl

/-- Native payload occurrence in a device log, before attaching absolute
generations to phase notifications. All destination elements of a tensor
transaction share the copy identity, but are distinct scalar memory effects. -/
def eventOf (a : TmaPayload.Access) : Event := match a.op with
  | .fill _ => .write a.tile | .first => .readFirst a.tile | .last => .readLast a.tile

private theorem executed_iff (es : List Event) (a : TmaPayload.Access) :
    TmaWitness.executed es a ↔ eventOf a ∈ es.filterMap payloadEvent := by
  have tile := TmaPhase.tileIdentity a.tile
  have idTile : 2 * (a.tile / 2) + a.tile % 2 = a.tile := by simpa [slot, phase, Nat.add_comm] using tile
  have seen : TmaWitness.executed es a ↔ eventOf a ∈ es := by
    have same (l : TmaPhase.Lane) : TmaWitness.mark (slot a.tile) a.node l = eventOf a := by
      cases a with | mk n op =>
        cases op with
        | fill _ => exact congrArg Event.write idTile
        | first => exact congrArg Event.readFirst idTile
        | last => exact congrArg Event.readLast idTile
    change (∃ l, TmaWitness.mark (slot a.tile) a.node l ∈ es) ↔ _
    simp [same]
  rw [seen, List.mem_filterMap]
  constructor
  · intro h; exact ⟨eventOf a,h,by cases a with | mk _ op => cases op <;> rfl⟩
  · rintro ⟨e,h,eq⟩; cases e <;> simp_all [payloadEvent]

/-- No phase-run premise. For each finite physical run construct a single
phase witness that accounts for the whole native payload and orders every
represented conflict. The protection relation is the restricted PTX fragment. -/
theorem safe {iterations cmds final} (run : Run iterations initial cmds final) : ∃ es s,
    TmaPhase.Steps TmaPhase.initial es s ∧ Related final s ∧
    es.filterMap payloadEvent = payloadTrace initial cmds ∧
    OrderedConflicts TmaPayload.scalar (fun a b => BulkModel.Protected true (slot a.tile) es
      true a.element a.node b.node) (fun a => eventOf a ∈ payloadTrace initial cmds) := by
  obtain ⟨es,s,h,rel,log⟩ := run.simulates ⟨[],.nil _⟩ related_initial
  refine ⟨es,s,h,rel,log,?_⟩
  intro a b ha hb ne shared wr
  rw [← log, ← executed_iff] at ha hb
  exact BulkModel.baseline h a b ha hb ne shared wr

/-- Finite replay checks only the physical machine, independent of the proof
that *all* its schedules project. Rejection never executes an invalid action. -/
def replay (iterations : Nat) (d : State) : List Action → Option State
  | [] => some d
  | a :: rest => if enabled iterations d a then replay iterations (advance d a) rest else none

theorem replay_sound {n d cmds final} (ok : replay n d cmds = some final) : Run n d cmds final := by
  induction cmds generalizing d with
  | nil => simp [replay] at ok; subst final; exact .stop _
  | cons a rest ih =>
    simp only [replay] at ok
    split at ok
    · rename_i allow; exact .step allow (ih ok)
    · contradiction

end Warpdrive.Device
