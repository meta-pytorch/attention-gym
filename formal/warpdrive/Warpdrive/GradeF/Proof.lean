import Warpdrive.GradeF.LocalProof
import Warpdrive.GradeF.Verification

namespace Warpdrive.GradeF
open Warpdrive.Verified

theorem decode_bytes (v : Variant) : S.decode (bytes v) = some (kernel v) := by
  rw [show S.decode = decode from rfl]
  exact decoded v

/-- All six clauses, for the captured module itself and every admitted launch. -/
theorem verified : VerifiedArtifact (S := S) reuseSecondBytes interiorContract := by
  refine ⟨kernel .good, decode_bytes .good, ?_⟩
  exact verify (parser := decode) (run := script) (k := kernel .good) (binding_all .good)

#print axioms verified

end Warpdrive.GradeF
