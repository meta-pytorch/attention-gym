import Warpdrive.GradeF.Proof
import Warpdrive.GradeF.Counterexamples

namespace Warpdrive.GradeF
open Warpdrive.Verified

private theorem witness (v : Variant) : Matches (script (kernel v)) v (exampleLaunch.args 0) :=
  binding_all v _ (accepted.conforms 0).1

/-- The independently compiled use-after-release module, not a rewritten plan. -/
theorem afterRelease : S.decode reuseAfterReleaseBytes = some (kernel .late) ∧
    ¬ Verified.RaceFree (kernel .late) interiorContract :=
  ⟨decode_bytes .late, race (parser := decode) (run := script) (k := kernel .late) (witness _) (.inl rfl)⟩

theorem noFence : S.decode (bytes .noFence) = some (kernel .noFence) ∧
    ¬ Verified.RaceFree (kernel .noFence) interiorContract :=
  ⟨decode_bytes .noFence, race (parser := decode) (run := script) (k := kernel .noFence) (witness _) (.inr rfl)⟩

theorem noGuard : S.decode (bytes .noGuard) = some (kernel .noGuard) ∧
    ¬ Defined (kernel .noGuard) interiorContract :=
  ⟨decode_bytes .noGuard, undefined (parser := decode) (run := script) (k := kernel .noGuard) (witness _) (.inl rfl)⟩

theorem noFlip : S.decode (bytes .noFlip) = some (kernel .noFlip) ∧
    ¬ Defined (kernel .noFlip) interiorContract :=
  ⟨decode_bytes .noFlip, undefined (parser := decode) (run := script) (k := kernel .noFlip) (witness _) (.inr rfl)⟩

#print axioms afterRelease
#print axioms noFence
#print axioms noGuard
#print axioms noFlip

end Warpdrive.GradeF
