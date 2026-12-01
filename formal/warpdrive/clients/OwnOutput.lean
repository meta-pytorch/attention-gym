import Capture

/-! Optional kernel-author proof for an output-enabled module emitted as Capture.lean.
The ring handoff is already Capture.handoff; nothing below re-proves it. -/
namespace OwnOutput
open Warpdrive.OutputUse

-- My algorithm, not the ring API, requires the store on turn i to target out[i].
theorem placed : Follows id Capture.outputSlots := by decide

-- The rest follows from the library, even for a different concrete launch size.
theorem writtenOnce (slot : Nat) (valid : slot < Capture.iterations) :
    ∃ turn : Nat, Capture.outputSlots[turn]? = some slot ∧
      ∀ other : Nat, Capture.outputSlots[other]? = some slot → other = turn :=
  (placed.identity Capture.storeCount).2 slot valid

end OwnOutput
