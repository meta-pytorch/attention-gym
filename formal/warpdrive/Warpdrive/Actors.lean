import Warpdrive.TmaPhase

/-! Role-local protocol counters are *derived* from held handles. A role never
consults another role's cursor. Wait success is checked separately by the
barrier file; this module concerns participation, including independent lanes. -/
namespace Warpdrive.Actors
open TmaPhase (Lane Event)

inductive FillPC where | wait | elected | needIssue | needArm deriving DecidableEq
inductive UsePC where | wait | first | last | arrive deriving DecidableEq

structure Producer where
  tile : Nat := 0
  pc : FillPC := .wait
structure Consumer where
  tile : Nat := 0
  pc : UsePC := .wait
structure State where
  fill : Producer := {}
  use : Lane → Consumer := fun _ => {}

def initial : State := {}

def Producer.grants (p : Producer) := p.tile + if p.pc = .wait then 0 else 1
def Producer.arms (p : Producer) := p.tile + if p.pc = .needIssue then 1 else 0
def Producer.issues (p : Producer) := p.tile + if p.pc = .needArm then 1 else 0

def Consumer.grants (c : Consumer) := c.tile + if c.pc = .wait then 0 else 1
def Consumer.firsts (c : Consumer) := c.tile + match c.pc with | .last | .arrive => 1 | _ => 0
def Consumer.lasts (c : Consumer) := c.tile + if c.pc = .arrive then 1 else 0

structure Agrees (c : State) (s : TmaPhase.State) : Prop where
  grant : s.producer = c.fill.grants
  arm : s.armed = c.fill.arms
  issue : s.issued = c.fill.issues
  held : ∀ l, s.consumer l = (c.use l).grants
  spent : ∀ l, s.arrived l = (c.use l).tile
  first : s.first = (c.use 0).firsts
  last : s.last = (c.use 0).lasts

theorem initial_agrees : Agrees initial TmaPhase.initial := by constructor <;> intros <;> rfl

/-- One invocation per bound role per iteration. Producer elections are separate;
their order is not assumed. A false poll/stalled instruction does not advance a PC. -/
inductive Action where
  | acquire | arm (elected : Lane) | issue (elected : Lane) | consume (lane : Lane)
  | first | last | arrive (lane : Lane)

def emit (c : State) : Action → Event
  | .acquire => .producerWait c.fill.tile
  | .arm l => .arm c.fill.tile l
  | .issue l => .issue c.fill.tile l
  | .consume l => .consumerWait (c.use l).tile l
  | .first => .readFirst (c.use 0).tile
  | .last => .readLast (c.use 0).tile
  | .arrive l => .arrive (c.use l).tile l

def atPC (tiles : Nat) (c : State) : Action → Prop
  | .acquire => c.fill.pc = .wait ∧ c.fill.tile < tiles
  | .arm _ => c.fill.pc = .elected ∨ c.fill.pc = .needArm
  | .issue _ => c.fill.pc = .elected ∨ c.fill.pc = .needIssue
  | .consume l => (c.use l).pc = .wait ∧ (c.use l).tile < tiles
  | .first => (c.use 0).pc = .first
  | .last => (c.use 0).pc = .last
  | .arrive l => (c.use l).pc = .arrive

private def setLane (c : State) (l : Lane) (next : Consumer) : State :=
  {c with use := fun k => if k = l then next else c.use k}

def advance (c : State) : Action → State
  | .acquire => {c with fill.pc := .elected}
  | .arm _ => {c with fill := if c.fill.pc = .elected then {c.fill with pc := .needIssue} else ⟨c.fill.tile + 1,.wait⟩}
  | .issue _ => {c with fill := if c.fill.pc = .elected then {c.fill with pc := .needArm} else ⟨c.fill.tile + 1,.wait⟩}
  | .consume l => setLane c l {c.use l with pc := if l = 0 then .first else .arrive}
  | .first => setLane c 0 {c.use 0 with pc := .last}
  | .last => setLane c 0 {c.use 0 with pc := .arrive}
  | .arrive l => setLane c l ⟨(c.use l).tile + 1,.wait⟩

/-- Isolate the two wait responses from the role-local instruction sequence. -/
def success (s : TmaPhase.State) : Event → Prop
  | .producerWait n => s.released (TmaPhase.slot n) % 2 ≠ (cursorAt 1 n).2
  | .consumerWait n _ => s.published (TmaPhase.slot n) % 2 ≠ (cursorAt 0 n).2
  | _ => True

theorem enabled {tiles c s a} (rep : Agrees c s) (pc : atPC tiles c a)
    (ok : success s (emit c a)) : TmaPhase.enabled s (emit c a) := by
  cases a with
  | acquire | consume _ =>
    obtain ⟨atWait, _⟩ := pc
    simp [emit, TmaPhase.enabled, success, rep.grant, rep.arm, rep.issue, rep.held, rep.spent,
      Producer.grants, Producer.arms, Producer.issues, Consumer.grants, atWait] at *
    assumption
  | arm l | issue l =>
    rcases pc with atPC | atPC <;> simp [emit, TmaPhase.enabled, rep.grant, rep.arm, rep.issue,
      Producer.grants, Producer.arms, Producer.issues, atPC]
  | first | last =>
    simp [emit, TmaPhase.enabled, rep.first, rep.last, rep.held, Consumer.grants, Consumer.firsts,
      Consumer.lasts, atPC] at pc ⊢
    simp [pc]
  | arrive l =>
    change (c.use l).pc = .arrive at pc
    simp [emit, TmaPhase.enabled, rep.spent, rep.held, Consumer.grants, pc]
    rintro rfl; simp [rep.last, Consumer.lasts, pc]

theorem other {c s} (r : Agrees c s) (e : Event) (h : match e with
    | .idle | .write _ | .complete _ | .publish _ | .release _ => True | _ => False) :
    Agrees c (TmaPhase.advance s e) := by
  cases e <;> first | contradiction | exact ⟨r.grant,r.arm,r.issue,r.held,r.spent,r.first,r.last⟩

private theorem fillStep {c s tiles a} (r : Agrees c s) (pc : atPC tiles c a)
    (h : a = .acquire ∨ (∃ l, a = .arm l ∨ a = .issue l)) :
    Agrees (advance c a) (TmaPhase.advance s (emit c a)) := by
  rcases h with rfl | ⟨l, rfl | rfl⟩
  all_goals
    unfold atPC at pc
    first | obtain ⟨atPC,_⟩ := pc | rcases pc with atPC | atPC
    all_goals
      constructor <;> simp [advance, emit, TmaPhase.advance, r.grant, r.arm, r.issue, r.held,
        r.spent, r.first, r.last, Producer.grants, Producer.arms, Producer.issues, atPC]

private theorem useStep {c s tiles a} (r : Agrees c s) (pc : atPC tiles c a)
    (h : (∃ l, a = .consume l ∨ a = .arrive l) ∨ a = .first ∨ a = .last) :
    Agrees (advance c a) (TmaPhase.advance s (emit c a)) := by
  rcases h with ⟨l, rfl | rfl⟩ | rfl | rfl
  all_goals
    unfold atPC at pc
    try obtain ⟨pc,_⟩ := pc
    constructor
    all_goals first | exact r.grant | exact r.arm | exact r.issue | skip
    all_goals
      try intro k
      try by_cases kl : k = l
      all_goals try by_cases lz : l = 0
      all_goals try by_cases kz : k = 0
      all_goals subst_vars
      all_goals simp_all [advance, emit, TmaPhase.advance, TmaPhase.update, setLane,
        r.held, r.spent, r.first, r.last, Consumer.grants, Consumer.firsts, Consumer.lasts, Ne.symm]

theorem preserves {c s tiles a} (r : Agrees c s) (pc : atPC tiles c a) :
    Agrees (advance c a) (TmaPhase.advance s (emit c a)) := by
  cases a with
  | acquire => exact fillStep r pc (.inl rfl)
  | arm l => exact fillStep r pc (.inr ⟨l,.inl rfl⟩)
  | issue l => exact fillStep r pc (.inr ⟨l,.inr rfl⟩)
  | consume l => exact useStep r pc (.inl ⟨l,.inl rfl⟩)
  | arrive l => exact useStep r pc (.inl ⟨l,.inr rfl⟩)
  | first => exact useStep r pc (.inr (.inl rfl))
  | last => exact useStep r pc (.inr (.inr rfl))

end Warpdrive.Actors
