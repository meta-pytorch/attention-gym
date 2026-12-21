import Warpdrive.GradeF.Machine
namespace Warpdrive.GradeF

abbrev Book := Thread → List Node

def Node.issue (x : Node) := {x with beat := none}

def Node.engine (x : Node) : Prop := ∃ d b u v, x.op = .copy d b u v

def Node.vis (x : Node) : Prop := x.op ≠ .localStep
instance (x : Node) : Decidable x.vis := inferInstanceAs (Decidable (x.op ≠ .localStep))

def erase (b : Book) : Book := fun i => (b i).filter (fun x => decide x.vis)

def Live (b : Book) (x : Node) := x.issue ∈ b x.tid ∧ (x.beat ≠ none → x.engine)

def Before (b : Book) (y x : Node) :=
  ∃ i pre mid post, b i = pre ++ y :: mid ++ x :: post

def Peer (y z : Node) :=
  y.op = z.op ∧ y.seq = z.seq ∧ y.beat = none ∧
  (z.op = .sync ∨ ((∃ k, z.op = .shuffle k ∨ z.op = .elect k) ∧ y.tid.val / 32 = z.tid.val / 32))

def Prior (b : Book) (y x : Node) :=
  (x.beat ≠ none ∧ y = x.issue) ∨ (x.beat = none ∧
    (Before b y x ∨ ∃ z, Before b z x ∧ Peer y z))

def GraphOf (b : Book) (ready : (Node → Prop) → Node → Prop) : Graph :=
  ⟨Live b, Prior b, ready⟩

structure Proper (b : Book) : Prop where
  nodup : ∀ i, (b i).Nodup
  lane : ∀ i x, x ∈ b i → x.tid = i ∧ x.beat = none

def ByRank (g : Graph) (r : Node → Nat) (k : Nat) :=
  ∀ d : Node → Prop, ∀ x, g.live x → r x < k → ¬ d x →
    (∀ y, g.live y → r y < r x → d y) → g.enabled d x

end Warpdrive.GradeF
