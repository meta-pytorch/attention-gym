import Warpdrive.GradeF.Action
import Warpdrive.Verified

namespace Warpdrive.GradeF

/-- A dynamic instruction occurrence. Occurrence numbers count uses of the same
resource by this lane, starting at zero. An engine beat inherits its issue's ID. -/
structure Node where
  tid : Thread
  op : Action
  seq : Nat
  beat : Option (Fin 4096) := none
  deriving DecidableEq, Repr

/-- Local instruction order and the extra dependencies imposed by synchronization. -/
structure Graph where
  live : Node → Prop
  prior : Node → Node → Prop
  ready : (Node → Prop) → Node → Prop

structure Launch where
  n : Nat
  base : Nat
  out : Nat
  input : Nat
  tile : Nat → Nat → BitVec 16

def Launch.args (l : Launch) (leader : Fin 32) : Args := ⟨l.n, l.base, l.out, leader⟩

inductive Event where
  | done (x : Node)
  | timeout (x : Node)
  deriving DecidableEq, Repr

abbrev Trace := List Event

def retired (tr : Trace) (x : Node) : Prop := Event.done x ∈ tr

structure State where
  launch : Launch
  graph : Graph
  tr : Trace

def Graph.eligible (g : Graph) (d : Node → Prop) (x : Node) : Prop :=
  g.live x ∧ ¬ d x ∧ ∀ y, g.prior y x → d y

def Graph.enabled (g : Graph) (d : Node → Prop) (x : Node) : Prop :=
  g.eligible d x ∧ g.ready d x

inductive Step : State → Event → State → Prop
  | fire {s : State} {x : Node} : s.graph.enabled (retired s.tr) x →
    Step s (.done x) {s with tr := s.tr ++ [.done x]}
  | poll {s : State} {x : Node} {addr p : Nat} : x.op = .wait addr p →
    s.graph.eligible (retired s.tr) x → ¬ s.graph.ready (retired s.tr) x →
    Step s (.timeout x) {s with tr := s.tr ++ [.timeout x]}

def Final (s : State) : Prop := ∀ x, s.graph.live x → retired s.tr x

def Fair (s : Nat → State) (e : Nat → Event) : Prop :=
  ∀ x k, (∀ m, k ≤ m → (s m).graph.enabled (retired (s m).tr) x) →
    ∃ m, k ≤ m ∧ e m = .done x

/-- Sufficient condition for termination. A rank is proof evidence, not a scheduling rule. -/
structure Ranked (g : Graph) : Prop where
  finite : ∃ xs : List Node, ∀ x, g.live x → x ∈ xs
  order : ∃ r : Node → Nat, ∀ d : Node → Prop, ∀ x, g.live x → ¬ d x →
    (∀ y, g.live y → r y < r x → d y) → g.enabled d x

end Warpdrive.GradeF
