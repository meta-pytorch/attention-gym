import Lean
import Warpdrive.GradeF.Spec
import Warpdrive.GradeF.Plan

namespace Warpdrive.GradeF

def reuseAfterReleaseBytes : String := include_str ".." / ".." / "fixtures" / "reuse-after-release.ptx"

private def render : List String → String
  | [] => ""
  | [s] => s
  | s :: t :: rest => s ++ "\n" ++ render (t :: rest)

private def dropLine (line : String) : String :=
  render ((Parse.lines reuseSecondBytes).filter (· != line))

def bytes : Variant → String
  | .good => reuseSecondBytes
  | .late => reuseAfterReleaseBytes
  | .noFence => dropLine "\tfence.proxy.async.shared::cta;"
  | .noGuard => dropLine "\t@%p6 bra \t$L__BB0_8;"
  | .noFlip => dropLine "\txor.b32 \t%r36, %r36, %r26;"

open Lean RingFifo.PtxInt
deriving instance ToExpr for Arg
deriving instance ToExpr for Bin
deriving instance ToExpr for Logic
deriving instance ToExpr for Cmp
deriving instance ToExpr for Instr
deriving instance ToExpr for Addr
deriving instance ToExpr for Op
deriving instance ToExpr for Line
deriving instance ToExpr for Chunk
deriving instance ToExpr for Program

local elab "ptx% " src:term : term => do
  let some k ← unsafe Elab.Term.evalTerm (Option Program) (toTypeExpr (Option Program)) src
    | throwError "decoding failed"
  return toExpr k

def kernel : Variant → Program
  | .good => ptx% (Warpdrive.GradeF.decode (bytes .good))
  | .late => ptx% (Warpdrive.GradeF.decode (bytes .late))
  | .noFence => ptx% (Warpdrive.GradeF.decode (bytes .noFence))
  | .noGuard => ptx% (Warpdrive.GradeF.decode (bytes .noGuard))
  | .noFlip => ptx% (Warpdrive.GradeF.decode (bytes .noFlip))

set_option maxRecDepth 50000
set_option maxHeartbeats 5000000

/-- Reification only caches intermediate values; both equalities are kernel-checked. -/
local elab "lines% " src:term : term => do
  let xs ← unsafe Elab.Term.evalTerm (List String) (toTypeExpr (List String)) src
  return toExpr xs

private def physical : Variant → List String
  | .good => lines% (Parse.lines (bytes .good))
  | .late => lines% (Parse.lines (bytes .late))
  | .noFence => lines% (Parse.lines (bytes .noFence))
  | .noGuard => lines% (Parse.lines (bytes .noGuard))
  | .noFlip => lines% (Parse.lines (bytes .noFlip))

private theorem original : Parse.lines reuseSecondBytes = physical .good := by decide +kernel

private theorem split (v : Variant) : Parse.lines (bytes v) = physical v := by
  cases v
  · exact original
  · decide +kernel
  all_goals rw [bytes, dropLine, original]; decide +kernel

theorem decoded (v : Variant) : Warpdrive.GradeF.decode (bytes v) = some (kernel v) := by
  rw [Warpdrive.GradeF.decode, Parse.parse, split]
  cases v <;> decide +kernel

/-- This mutation removes all EMPTY signals. Check its script at the
counterexample launch rather than extend the ranked plan to a missing signal. -/
def noArriveBytes := dropLine "\tmbarrier.arrive.shared.b64 %rd5, [%r8+16], %r32;"
def noArriveKernel : Program := ptx% (Warpdrive.GradeF.decode noArriveBytes)
private def noArriveLines := lines% (Parse.lines noArriveBytes)

theorem decodedNoArrive : Warpdrive.GradeF.decode noArriveBytes = some noArriveKernel := by
  have lines : Parse.lines noArriveBytes = noArriveLines := by
    rw [noArriveBytes, dropLine, original]; decide +kernel
  rw [Warpdrive.GradeF.decode, Parse.parse, lines]
  decide +kernel

#print axioms decoded

end Warpdrive.GradeF
