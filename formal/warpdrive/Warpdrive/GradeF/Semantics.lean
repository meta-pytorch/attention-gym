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

/-- Bind the physical source base to engine reads. Order depends on the
instruction/beat and its position, not on the value of this launch parameter. -/
structure Located where
  input : Nat
  event : Event

def located (l : Launch) (tr : Trace) := tr.map (Located.mk l.input)

@[simp] theorem unlocate (l : Launch) (tr : Trace) :
    (located l tr).map Located.event = tr := by simp [located,Function.comp_def]

open Warpdrive.Verified

def semantics {P : Type} (parser : String → Option P) (run : P → Script) : Semantics where
  Bytes := String
  Program := P
  Launch := GradeF.Launch
  State := GradeF.State
  Event := Located
  Cell := GradeF.Cell
  Observation := GradeF.Observation
  decode := parser
  init k l s := ∃ winner, s = start (run k) l winner
  step s e t := e.input = s.launch.input ∧ Step s e.event t
  reads e := reads e.input e.event
  writes e := writes e.event
  orders tr := orders (tr.map Located.event)
  exempt tr := exempt (tr.map Located.event)
  undefined s := ¬ Legal s
  final := Final
  fair s e := Fair s (fun n => (e n).event)
  observe := observe

def contract {P : Type} (parser : String → Option P) (run : P → Script) : Contract (semantics parser run) :=
  ⟨Domain,MayWrite,Reference⟩

end Warpdrive.GradeF
