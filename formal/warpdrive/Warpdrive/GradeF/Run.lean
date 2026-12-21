import Warpdrive.GradeF.Barrier
import Warpdrive.GradeF.Rank

namespace Warpdrive.GradeF

def Clean (v : Variant) := v ≠ .noGuard ∧ v ≠ .noFlip

def cut (v : Variant) (a : Args) :=
  if v = .noGuard then 8 else if v = .noFlip then 40 else 16 + 32*a.n

/-- Each attempted instruction has all its program-order and collective prerequisites.
A successfully retired instruction also passed its dynamic readiness test. -/
structure History (b : Book) (tr : Trace) : Prop where
  step : ∀ i e, tr[i]? = some e →
    (machine b).eligible (past tr i) e.node ∧
    (e = .done e.node → Ready (past tr i) e.node) ∧
    (e = .timeout e.node → ∃ a p, e.node.op = .wait a p)
  unique : ∀ i x, tr[i]? = some (.done x) → time tr x = i

def Bound (b : Book) (v : Variant) (a : Args) := Proper b ∧ erase b = names v a

def Conforms (l : Launch) (a : Args) := Fits a ∧ l.n = a.n ∧ l.base = a.base ∧ l.out = a.out ∧
  l.base % 1024 = 0 ∧ l.out % 4 = 0

end Warpdrive.GradeF
