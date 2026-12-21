import Warpdrive.GradeF.Contract
import Warpdrive.GradeF.Stamp

namespace Warpdrive.GradeF

/-- Reading a current bulk destination requires its completion to have been
observed; just seeing one landed beat is not enough. -/
def Covered (tr : Trace) : Prop :=
  ∀ x y dst b u v addr, x.op = .copy dst b u v → x.beat = none → y.op = .load addr →
    retired tr x → retired tr y → time tr x < time tr y → span dst 8192 addr →
    ∃ acq, Pairs x acq ∧ PO tr acq y

def Legal (s : State) := (∀ i e, s.tr[i]? = some e → Valid s.launch (past s.tr i) e.node) ∧ Covered s.tr

def start (run : Script) (l : Launch) (winner : Fin 32) : State :=
  ⟨l, machine (stamp (run (l.args winner))), []⟩

open Warpdrive.Verified

def semantics {P : Type} (parser : String → Option P) (run : P → Script) : Semantics where
  Bytes := String
  Program := P
  Launch := GradeF.Launch
  State := GradeF.State
  Event := GradeF.Event
  Cell := GradeF.Cell
  Observation := GradeF.Observation
  decode := parser
  init k l s := ∃ winner, s = start (run k) l winner
  step := Step
  reads := reads
  writes := writes
  orders := orders
  exempt := exempt
  undefined s := ¬ Legal s
  final := Final
  fair := Fair
  observe := observe

def contract {P : Type} (parser : String → Option P) (run : P → Script) : Contract (semantics parser run) :=
  ⟨Domain,MayWrite,Reference⟩

end Warpdrive.GradeF
