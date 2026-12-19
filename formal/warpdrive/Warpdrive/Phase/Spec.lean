import Warpdrive.RingFifo.Spec

/-! # Phase contract: safety of one physical mbarrier across a finite schedule

Definitions only. One word = one destination, allocation, side and stage for its whole
lifetime. Generation `g` labels epoch `stage + g * depth`; `g+1` is the next lap, not
necessarily the next item. Each unit contribution has a distinguished issue and delivery.
The hardware model uses a single current join, **not** a separate counter per generation.
Generation tags on deliveries are ghost information and never gate their execution. -/
namespace Warpdrive.Phase
open RingFifo

/-- A projected pair of endpoints of an external handoff. For a join, several pairs
may project the same send or receive. Pair copies need not execute simultaneously. -/
structure Hop where
  channel : Nat
  generation : Nat
  sender : Nat
  receiver : Nat
  deriving DecidableEq, Repr

inductive Node where
  | issue (g payer : Nat)
  | pass (g waiter : Nat)
  | fresh (waiter : Nat)
  | send (hop : Hop)
  | receive (hop : Hop)
  deriving DecidableEq, Repr

structure Participant where
  cta : Nat
  lane : Nat
  deriving DecidableEq

inductive Scope | cta | cluster deriving DecidableEq

/-- An external hop ID names a particular contribution and matching successful wait
(including destination, stage and generation). Different contributions to a joined
handoff may all be predecessors of the same subsequent operation. -/
structure Plan where
  depth : Nat
  stage : Nat
  phases : Nat
  payers : Nat
  waiters : Nat → Nat
  operand : Nat → Nat → Nat := fun g _ => g % 2
  bootstrap : Nat := 0
  terminal : Nat → Prop := fun _ => False
  async : Nat → Nat → Bool := fun _ _ => false
  hops : List Hop := []
  owner : Node → Participant
  release : Hop → Scope := fun _ => .cta
  acquire : Hop → Scope := fun _ => .cta
  wordRelease : Nat → Nat → Scope := fun _ _ => .cta
  wordAcquire : Nat → Nat → Scope := fun _ _ => .cta
  prior : Node → List Node

def Plan.epoch (p : Plan) (g : Nat) := p.stage + g * p.depth

def Plan.live (p : Plan) : Node → Prop
  | .issue g i => g < p.phases ∧ i < p.payers
  | .pass g w => g < p.phases ∧ w < p.waiters g
  | .fresh w => w < p.bootstrap
  | .send h | .receive h => h ∈ p.hops

/-- Only local program order and certified *external* passing waits gate role events.
No edge from issue order to delivery order, nor from a queried lap inequality. -/
def Plan.needs (p : Plan) (n : Node) : List Node :=
  match n with
  | .receive h => .send h :: p.prior n
  | _ => p.prior n

/-- Physical participant and scope binding is a separate lowering obligation. A projected
collective needs a refinement to its participating lanes; same role alone is not enough. -/
structure ScopeCompatible (p : Plan) : Prop where
  localOrder : ∀ a b, p.live b → a ∈ p.prior b → p.owner a = p.owner b
  join : ∀ g i w, p.live (.issue g i) → p.live (.pass g w) →
    (p.owner (.issue g i)).cta = (p.owner (.pass g w)).cta ∨
    (p.wordRelease g i = .cluster ∧ p.wordAcquire g w = .cluster)
  handoff : ∀ h, h ∈ p.hops → (p.owner (.send h)).cta = (p.owner (.receive h)).cta ∨
    (p.release h = .cluster ∧ p.acquire h = .cluster)

/-- Intended dependency graph. The join edge abbreviates issue → delivery → completion
→ pass. It is **not** a concrete guard on a probe. -/
inductive Edge (p : Plan) : Node → Node → Prop where
  | direct {a b} : a ∈ p.needs b → Edge p a b
  | join {g i w} : i < p.payers → Edge p (.issue g i) (.pass g w)

inductive Path (p : Plan) (a : Node) : Node → Prop where
  | one {b} : Edge p a b → Path p a b
  | more {b c} : Path p a b → Edge p b c → Path p a c

/-- The last edge must precede entry to the poll loop. The polled phase's own
completion cannot be used to establish a lower bound for the first attempt. -/
def BeforeProbe (p : Plan) (a b : Node) : Prop :=
  ∃ x ∈ p.needs b, a = x ∨ Path p a x

/-- A finite schedule certificate, independent of any execution. In this profile the
lower-bound witness starts at a passing wait on the preceding generation. -/
structure PlanWitness (p : Plan) : Prop where
  stage : p.stage < p.depth
  positive : 0 < p.payers
  inputs : ∀ a b, p.live b → a ∈ p.needs b → p.live a
  dag : ∃ rank : Node → Nat, ∀ a b, p.live b → Edge p a b → rank a < rank b
  parity : ∀ g w, p.live (.pass g w) → p.operand g w = g % 2
  balance : ∀ g, g < p.phases → 0 < p.waiters g ∨ p.terminal g
  suffix : ∀ g, g < p.phases → p.terminal g → g + 1 = p.phases
  lap : ∀ g i, p.live (.issue (g+1) i) → 0 < p.waiters g ∧
    ∀ w, w < p.waiters g → Path p (.pass g w) (.issue (g+1) i)
  lower : ∀ g w, p.live (.pass (g+1) w) →
    ∃ v, v < p.waiters g ∧ BeforeProbe p (.pass g v) (.pass (g+1) w)
  first : ∀ w, w < p.bootstrap → ∀ i, p.live (.issue 0 i) → Path p (.fresh w) (.issue 0 i)

/-- `Barrier` supplies PTX ISA 9.5 §9.7.15.16.19 on documented operands only. -/
structure IsaLaws where
  barrier : Barrier

structure Bootstrap (p : Plan) (isa : IsaLaws) : Prop where
  fresh : 0 < p.bootstrap → FreshPasses isa.barrier

structure State where
  done : List Node := []
  delivered : List (Nat × Nat) := []
  completed : Nat := 0
  paid : List Nat := []

/-- An unsupported cross-participant order cannot hold up a concrete event. Only a
matching external wait with sufficient scope can enforce that dependency. -/
def Enforced (p : Plan) (a b : Node) : Prop :=
  p.owner a = p.owner b ∨ ∃ h, a = .send h ∧ b = .receive h ∧
    ((p.owner a).cta = (p.owner b).cta ∨ (p.release h = .cluster ∧ p.acquire h = .cluster))

def Ready (p : Plan) (s : State) (n : Node) : Prop :=
  p.live n ∧ n ∉ s.done ∧ ∀ a ∈ p.needs n, Enforced p a n → a ∈ s.done

def Pending (p : Plan) (s : State) (g i : Nat) : Prop :=
  p.live (.issue g i) ∧ Node.issue g i ∈ s.done ∧ (g, i) ∉ s.delivered

def State.mark (s : State) (n : Node) := { s with done := n :: s.done }

/-- One arrival per payer. Reset the shared join on the last delivery. No test of `g`
against the hardware phase, and no ordering between independently pending deliveries. -/
def land (p : Plan) (s : State) (g i : Nat) : State :=
  let t := { s with delivered := (g,i) :: s.delivered, paid := i :: s.paid }
  if ∀ j : Fin p.payers, j.val ∈ t.paid then
    { t with completed := s.completed + 1, paid := [] }
  else t

/-- A failed retry does not discharge a dependency. A successful external wait is
projected as `receive`; matching and exactness on those other words are premises. -/
inductive Step (p : Plan) (isa : IsaLaws) : State → State → Prop where
  | issue {s g i} : Ready p s (.issue g i) → Step p isa s (s.mark (.issue g i))
  | send {s h} : Ready p s (.send h) → Step p isa s (s.mark (.send h))
  | receive {s h} : Ready p s (.receive h) → Step p isa s (s.mark (.receive h))
  | deliver {s g i} : Pending p s g i → Step p isa s (land p s g i)
  | pass {s g w} : Ready p s (.pass g w) → isa.barrier.passes s.completed (p.operand g w) →
      Step p isa s (s.mark (.pass g w))
  | retry {s g w} : Ready p s (.pass g w) → ¬ isa.barrier.passes s.completed (p.operand g w) →
      Step p isa s s
  | fresh {s w} : Ready p s (.fresh w) → isa.barrier.passes s.completed 1 → Step p isa s (s.mark (.fresh w))

inductive Reachable (p : Plan) (isa : IsaLaws) : State → Prop where
  | init : Reachable p isa {}
  | step {s t} : Reachable p isa s → Step p isa s t → Reachable p isa t

/-- Exit is a cut after *all* scheduled role events and synchronous payments, never
an item boundary. An external retirement rule must separately cover deferred commits. -/
def AtExit (p : Plan) (s : State) : Prop :=
  (∀ n, p.live n → n ∈ s.done) ∧ ∀ g i, Pending p s g i → p.async g i = true

structure AtRetirement (p : Plan) (s : State) : Prop where
  exit : AtExit p s
  noPendingCommit : ∀ g i, p.async g i = true → ¬ Pending p s g i

def Observed (s : State) (g : Nat) : Prop := ∃ w, Node.pass g w ∈ s.done

/-- Fixed tickets only. Dynamic TMA byte debt (`TmaBytesExact`) is a separate extension. -/
structure CountsAndTargetsExact (p : Plan) (s : State) : Prop where
  bound : s.completed ≤ p.phases
  counts : ∀ g i, i < p.payers →
    ((g,i) ∈ s.delivered ↔ g < s.completed ∨ (g = s.completed ∧ i ∈ s.paid))
  exactDelivery : ∀ g i, Pending p s g i → g = s.completed ∧ i ∉ s.paid

def TerminalSafe (p : Plan) (s : State) : Prop := s.completed = p.phases ∧
  ∀ g, g < s.completed → ¬ Observed s g → p.terminal g ∧ g + 1 = p.phases

/-- Statements about `Ready` include *every* enabled attempt, not just successful steps.
The reuse check is before issue, even if the contribution would deliver much later. -/
structure Safe (p : Plan) (isa : IsaLaws) (s : State) : Prop where
  tickets : CountsAndTargetsExact p s
  probe : ∀ g w, Ready p s (.pass g w) → Targets s.completed (p.operand g w) g ∧
    (isa.barrier.passes s.completed (p.operand g w) ↔ s.completed = g + 1)
  retry : ∀ g w, Ready p s (.pass g w) → ¬ isa.barrier.passes s.completed (p.operand g w) →
    s.completed = g
  bootstrap : ∀ w, Ready p s (.fresh w) → s.completed = 0 ∧ isa.barrier.passes s.completed 1
  reuse : ∀ g i, Ready p s (.issue (g+1) i) → g < s.completed ∧ Observed s g ∧
    ∀ w, w < p.waiters g → Node.pass g w ∈ s.done
  exit : AtRetirement p s → TerminalSafe p s

def PhaseContract : Prop := ∀ p isa, ScopeCompatible p → Bootstrap p isa → PlanWitness p →
  ∀ s, Reachable p isa s → Safe p isa s

end Warpdrive.Phase
