import GemmCapture
import Warpdrive.MmaObservedPhase

/-! A kernel author's optional claim about the corner CTA in the emitted capture.
Stage 0's B tile begins at CTA byte 51200. Is byte 51311 in the *fourth* K16's
operand, the one lost by an early commit? No need to repeat the swizzle proof. -/
namespace LastK16
open Warpdrive.MmaBytes

-- A SW128 descriptor with start 51296: 96 bytes (three K16s) into the first row.
def lastB : Binding := ⟨0x4000404000010000 + 51296 / 16, 0x08400490, 256, 51200, 3⟩
theorem captured : GemmCapture.operands[7]? = some lastB := by decide
-- The wrap does not merely reuse a barrier: the fourth B slice is the same physical box.
theorem revisited : GemmCapture.operands[31]? = some lastB := by decide
theorem mayRead51311 : MayRead lastB.rows lastB.descriptor 51311 :=
  ⟨0, 0, 15, by decide, by decide, by decide, by decide⟩

theorem inStageZero : lastB.fillBase ≤ 51311 ∧ 51311 < lastB.fillBase + 128*lastB.rows :=
  GemmCapture.insideFill (List.mem_of_getElem? captured) mayRead51311

/-- A possible old reader of 51311 vs. a reached B refill. The input does not say which
commit this successful poll observed or whether that commit covered K16 #3: the former
follows from the phase/byte counts, the latter is decided on the captured program. -/
theorem fourthReadRetired {t : Warpdrive.MmaObservedPhase.Timeline}
    (h : Warpdrive.MmaObservedPhase.Laws t) (exclusive : t.extraSignals = 0)
    (passed : Warpdrive.MmaObservedPhase.TrueEmpty t)
    (c : Warpdrive.MmaObservedPhase.Completion t (GemmCapture.program.tracked 0))
    {write : Nat} (issued : Warpdrive.MmaObservedPhase.Prior t t.laterB write)
    (reached : write < t.stop) :
    MayRead lastB.rows lastB.descriptor 51311 ∧ c.lastRead (0,3) < write :=
  ⟨mayRead51311, GemmCapture.beforeRefill h exclusive passed c 3 (Or.inr rfl) issued reached⟩

/-- The copy uses arena-relative addresses; the descriptor uses absolute CTA bytes. -/
theorem refillHits : GemmCapture.manifest.MayWrite 3 1 (51311-1024) :=
  ⟨.b, 0, rfl, by decide⟩

open Warpdrive.MmaHandoff in
/-- No clock witness is needed for the event-log formulation. Cut *any* run of the
accepted program at the stage-0 B overwrite. The fourth old B operand has already
finished reading in that prefix, not just issued an MMA. -/
theorem fourthInPrefix {es pre post : List (Event 3)} {s : State 3}
    (run : Run .ptx GemmCapture.program es s) (write : es = pre ++ .write 3 1 :: post) :
    .read 0 3 .b ∈ pre := by
  exact GemmCapture.protectedRead run 0 3 true captured mayRead51311 refillHits (by decide) write

end LastK16
