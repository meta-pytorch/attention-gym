import Warpdrive.GradeF.NoArrive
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

theorem noArrive : S.decode noArriveBytes = some noArriveKernel ∧
    ¬ Terminates noArriveKernel interiorContract := by
  rw [show S.decode = decode from rfl]
  refine ⟨decodedNoArrive, ?_⟩
  intro terminates
  obtain ⟨states,events,run,fair⟩ := noArriveRun (witness .good)
  exact terminates.2 exampleLaunch states events accepted run fair

/-- Same domain, footprint and widening policy, but one BF16 element to the left. -/
def wrongElementContract : Contract S :=
  ⟨Domain, MayWrite, fun l o => ∀ t, t < l.n → ∀ v, o (l.out + 4*t) v ↔ Widen (l.tile t 1092) v⟩

theorem wrongElement : S.decode reuseSecondBytes = some (kernel .good) ∧
    ¬ Correct (kernel .good) wrongElementContract := by
  have decodedGood : S.decode reuseSecondBytes = some (kernel .good) := decode_bytes .good
  refine ⟨decodedGood, ?_⟩
  intro wrong
  obtain ⟨k, hk, ok⟩ := verified
  rw [decodedGood] at hk
  cases hk
  let l := {exampleLaunch with tile := fun _ i => if i = 1093 then 0x7fc1 else 0}
  obtain ⟨s,tr,hr,hf⟩ := ok.inhabited.2 l accepted
  have first : 0 < l.n := by change 0 < 3; decide
  have actual := ok.correct l s tr accepted hr hf 0 first 0xffc00001
  have other := wrong l s tr accepted hr hf 0 first 0xffc00001
  have nan : Widen 0x7fc1 0xffc00001 := by unfold Widen isF32NaN; decide
  have zero : ¬ Widen 0 0xffc00001 := by unfold Widen isF32NaN; decide
  exact zero (other.mp (actual.mpr nan))

#print axioms afterRelease
#print axioms noFence
#print axioms noGuard
#print axioms noFlip
#print axioms noArrive
#print axioms wrongElement

end Warpdrive.GradeF
