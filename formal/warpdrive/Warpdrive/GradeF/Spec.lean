import Warpdrive.GradeF.Interpreter
import Warpdrive.GradeF.Semantics

/-! The claim concerns one exact PTX module, not the source or a family of kernels.
Neither the interpreter nor the execution semantics imports the proof's lane plan. -/
namespace Warpdrive.GradeF
open Warpdrive.Verified

def reuseSecondBytes : String := include_str ".." / ".." / "fixtures" / "reuse-second.ptx"

def S : Semantics := semantics decode script

def interiorContract : Contract S := contract decode script

def Claim : Prop := VerifiedArtifact (S := S) reuseSecondBytes interiorContract

end Warpdrive.GradeF
