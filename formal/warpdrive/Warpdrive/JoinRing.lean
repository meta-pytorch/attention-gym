import Warpdrive.FanoutPaths
import Warpdrive.Storage

/-! Lift the joined stage protocol to a ring of arbitrary positive depth. One
cursor per endpoint, not one global tile counter: a fast reader can advance to
the next stage while a slow reader still holds the previous one. Return order
across *different* physical stages need not match acquisition order. -/
namespace Warpdrive.JoinRing
open Fanout (Action Window)

structure Cursor (d : Nat) where
  stage : Fin d
  lap : Nat

def Cursor.next {d : Nat} (c : Cursor d) : Cursor d :=
  if h : c.stage.val + 1 < d then ⟨⟨c.stage.val + 1,h⟩,c.lap⟩
  else ⟨⟨0,Nat.zero_lt_of_lt c.stage.isLt⟩,c.lap + 1⟩

def Cursor.tile (c : Cursor d) := d * c.lap + c.stage.val

theorem Cursor.next_tile (c : Cursor d) : c.next.tile = c.tile + 1 := by
  have bound := c.stage.isLt
  unfold next tile
  split <;> simp [Nat.mul_add] <;> omega

/-- Number of successful takes by this endpoint of this physical stage. -/
def Cursor.visits (c : Cursor d) (j : Fin d) := c.lap + if j.val < c.stage.val then 1 else 0

theorem Cursor.next_visits (c : Cursor d) (j : Fin d) :
    c.next.visits j = c.visits j + if j = c.stage then 1 else 0 := by
  have := j.isLt; have := c.stage.isLt
  simp only [next, visits, Fin.ext_iff]
  split <;> dsimp only
  all_goals by_cases lt : j.val < c.stage.val
  all_goals by_cases eq : j.val = c.stage.val
  all_goals by_cases le : j.val < c.stage.val + 1
  all_goals simp [lt,eq,le] <;> omega

/-- The scheduled action is indexed by *physical* stage. Only a take or FULL
acquire consumes the corresponding advancing cursor. -/
structure Command (R : Type) (d : Nat) where
  stage : Fin d
  op : Action R
  deriving DecidableEq

structure State (R : Type) (d : Nat) where
  slots : Fin d → Fanout.State R
  producer : Cursor d
  reader : R → Cursor d

def initial {R d} [NeZero d] : State R d := ⟨fun _ => Fanout.initial,⟨0,0⟩,fun _ => ⟨0,0⟩⟩

def enabled {R d} (s : State R d) (c : Command R d) : Prop :=
  Fanout.enabled (fun _ => True) (s.slots c.stage) c.op ∧ match c.op with
    | .take => s.producer.stage = c.stage
    | .acquire r => (s.reader r).stage = c.stage
    | _ => True

def advance {R d} [DecidableEq R] (s : State R d) (c : Command R d) : State R d :=
  { slots := fun j => if j = c.stage then Fanout.advance (s.slots j) c.op else s.slots j
    producer := match c.op with | .take => s.producer.next | _ => s.producer
    reader := match c.op with
      | .acquire r => fun q => if q = r then (s.reader q).next else s.reader q
      | _ => s.reader }

structure Event (R : Type) (d : Nat) where
  stage : Fin d
  event : Fanout.Event R

def label (s : State R d) (c : Command R d) : Event R d := ⟨c.stage, Fanout.label (s.slots c.stage) c.op⟩

inductive Run [DecidableEq R] : State R d → List (Event R d) → State R d → Prop where
  | stop (s) : Run s [] s
  | step {s c es final} : enabled s c → Run (advance s c) es final → Run s (label s c :: es) final

def stageTrace (j : Fin d) (es : List (Event R d)) := es.filterMap fun e =>
  if e.stage = j then some e.event else none

theorem Run.project [DecidableEq R] {s es t} (run : Run s es t) (j : Fin d) :
    Fanout.Joined (R := R) (s.slots j) (stageTrace j es) (t.slots j) := by
  induction run with
  | stop => exact .stop _
  | @step s c es final h _ ih =>
    by_cases hit : c.stage = j
    · subst j
      simpa [stageTrace, label, advance] using Fanout.Run.step h.1 (by simpa [advance] using ih :
        Fanout.Joined (Fanout.advance (s.slots c.stage) c.op) (stageTrace c.stage es) (final.slots c.stage))
    · simpa [stageTrace,label,hit] using (by simpa [advance,Ne.symm hit] using ih :
        Fanout.Joined (s.slots j) (stageTrace j es) (final.slots j))

structure Aligned (s : State R d) : Prop where
  producer : ∀ j, (s.slots j).taken = s.producer.visits j
  reader : ∀ r j, (s.slots j).acquired r = (s.reader r).visits j

private theorem aligned_initial [NeZero d] : Aligned (initial (R := R) (d := d)) := by
  constructor <;> intros <;> simp [initial, Cursor.visits,Fanout.initial]

private theorem aligned_step [DecidableEq R] {s : State R d} (rep : Aligned s) {c} (h : enabled s c) :
    Aligned (advance s c) := by
  obtain ⟨j, op⟩ := c
  cases op with
  | take =>
    have right : s.producer.stage = j := h.2
    constructor
    · intro k; by_cases eq : k = j <;> simp [advance, Cursor.next_visits, right, eq, Fanout.advance, rep.producer]
    · intro r k; by_cases eq : k = j <;> simp [advance,eq,Fanout.advance,rep.reader]
  | acquire r =>
    have right : (s.reader r).stage = j := h.2
    constructor
    · intro k; by_cases eq : k = j <;> simp [advance,eq,Fanout.advance,rep.producer]
    · intro q k; by_cases who : q = r <;> by_cases which : k = j <;>
        simp [advance,who,which,Cursor.next_visits,right,Fanout.advance,rep.reader]
  | _ => constructor <;> intros <;> simp only [advance] <;> split <;> simp [Fanout.advance,rep.producer,rep.reader]

theorem Run.aligned [DecidableEq R] {s es t} (run : Run (R := R) (d := d) s es t) (h : Aligned s) : Aligned t := by
  induction run with | stop => exact h | step e _ ih => exact ih (aligned_step h e)

/-- A real successful acquire in this ring names the endpoint's own lap and
published tile, even if the other readers are at different cursors. -/
theorem acquireNamesTile [DecidableEq R] [Inhabited R] [NeZero d] {es s} (run : Run (initial (R := R)) es s)
    {j : Fin d} {r} (ok : enabled s ⟨j,.acquire r⟩) :
    (s.slots j).published = (s.reader r).lap + 1 ∧
    (s.reader r).tile = d * ((s.slots j).published - 1) + j.val := by
  have exactPhase := (Fanout.readerExact (Fanout.invariant (run.project j)) ok.1).1
  have cur := (run.aligned aligned_initial).reader r j
  have pos : (s.reader r).stage = j := ok.2
  simp [Cursor.visits,pos] at cur
  simp [cur] at exactPhase; simp [exactPhase,Cursor.tile,pos]

theorem takeNamesTile [DecidableEq R] [Inhabited R] [NeZero d] {es s} (run : Run (initial (R := R)) es s)
    {j : Fin d} (ok : enabled s ⟨j,.take⟩) :
    (s.slots j).released = s.producer.lap ∧ s.producer.tile = d * (s.slots j).released + j.val := by
  have exactPhase := Fanout.producerExact (Fanout.invariant (run.project j)) ok.1
  have cur := (run.aligned aligned_initial).producer j
  have pos : s.producer.stage = j := ok.2
  simp [Cursor.visits,pos] at cur
  simp [cur] at exactPhase; simp [exactPhase,Cursor.tile,pos]

/-- Given two reached accesses and a physical overlap witness, reduce the
cross-stage question using the memory plan, then discharge the within-stage
control question using every consumer's actual grants/returns. No scope,
proxy or address translation property is obtained from the order of the log. -/
theorem sharedCell [DecidableEq R] [Inhabited R] [NeZero d] {s t xs mid} {a b : Command R d}
    (pre : Run initial xs s) (first : enabled s a) (between : Run (advance s a) mid t)
    (last : enabled t b) (pair : Fanout.Hazard a.op b.op) (layout : StageLayout)
    (fits : layout.width ≤ layout.stride) {byte : Nat}
    (left : layout.contains a.stage.val byte) (right : layout.contains b.stage.val byte) :
    a.stage = b.stage ∧ Fanout.Evidence (stageTrace a.stage mid) (label s a).event (label t b).event := by
  have same : a.stage = b.stage := by
    rcases Nat.lt_trichotomy a.stage.val b.stage.val with lt | eq | gt
    · exact False.elim (layout.apart fits lt left right)
    · exact Fin.ext eq
    · exact False.elim (layout.apart fits gt right left)
  have inner := between.project a.stage
  simp only [advance, if_pos rfl] at inner
  refine ⟨same,?_⟩
  have later : Fanout.enabled (fun _ => True) (t.slots a.stage) b.op := same ▸ last.1
  have p := Fanout.handoff (Fanout.invariant (pre.project a.stage)) first.1 inner later pair
  simpa only [label, ← same] using p

end Warpdrive.JoinRing
