import Warpdrive.GradeF.Code

namespace Warpdrive.GradeF

/-- Canonical actions retain only the opcode and its synchronization resource. -/
def Action.key : Action → Action
  | .init b _ => .init b 0
  | .wait b _ => .wait b 0
  | .arrive b _ => .arrive b 0
  | .arm b _ => .arm b 0
  | .copy _ b _ _ => .copy 0 b 0 0
  | .load _ => .load 0
  | .store _ => .store 0
  | op => op

def bump (counts : Action → Nat) (op : Action) (k : Action) :=
  if op.key = k then counts k + 1 else counts k

def stampFrom (i : Thread) (counts : Action → Nat) : List Action → List Node
  | [] => []
  | op :: ops => ⟨i, op, counts op.key, none⟩ :: stampFrom i (bump counts op) ops

def stamp (f : Thread → List Action) : Book := fun i => stampFrom i (fun _ => 0) (f i)

end Warpdrive.GradeF
