import Warpdrive.Arrival.Proof

namespace Warpdrive.Arrival.Controls

set_option maxRecDepth 4096

private def cuda := joined ⟨.threads, ⟨8, 4⟩⟩ [0]
private def epi := joined ⟨.threads, ⟨0, 4⟩⟩ [0]
private def mma := joined ⟨.umma, ⟨5, 1⟩⟩ [0]

/-- JointGemm EMPTY: the UMMA commit is a separate ticket, not one of the 128 lanes. -/
theorem joinedCompletion :
    programmed [cuda, mma] 0 = 129 ∧ (arrivals 1 [cuda, mma]).count 0 = 129 ∧
    programmed [cuda] 0 < (arrivals 1 [cuda, mma]).count 0 := by decide

/-- GEMM launches eight warps. Crediting idle warps 6 and 7 overcounts ACC EMPTY. -/
theorem countedPadding :
    let padding := joined ⟨.threads, ⟨6, 2⟩⟩ [0]
    RolePlacement.dispatch RolePlacement.Gemm.rows 6 = [] ∧
    RolePlacement.dispatch RolePlacement.Gemm.rows 7 = [] ∧
    programmed [epi] 0 = 128 ∧ programmed [epi, padding] 0 = 192 ∧
    (arrivals 1 [epi]).count 0 < programmed [epi, padding] 0 := by decide

private def pairCommit := joined ⟨.umma, ⟨5, 1⟩⟩ [0, 1]

/-- Number the recipient bits from one instead of zero. Rank 0 loses its ticket
and bit 2 points outside this pair; checking only the popcount would miss both. -/
theorem shiftedMask :
    let wrong := commitMask 2 pairCommit.targets <<< 1
    let reached := (List.range 2).filter wrong.testBit
    programmed [pairCommit] 0 = 1 ∧ arrivals 2 [pairCommit] = [0, 1] ∧
    (emit pairCommit.payer reached).count 0 = 0 ∧ wrong.testBit 2 = true := by decide

/-- One elected lane per warp may rotate with a single UMMA commit; the two
owners have different physical spans. TMA arms once even in an MMA pair. -/
theorem differentOwner :
    let rotate : Site := ⟨⟨.warps, ⟨4, 1⟩⟩, ⟨.umma, ⟨5, 1⟩⟩, [0]⟩
    let arm := joined ⟨.tma, ⟨6, 1⟩⟩ [0]
    Admitted 2 rotate ∧ Admitted 2 arm ∧ Admitted 2 pairCommit ∧ Admitted 2 epi ∧
    arrivals 2 [rotate] = [0] ∧ arrivals 2 [arm] = [0] := by
  dsimp only
  refine ⟨?_, ?_, ?_, ?_, by decide⟩ <;> constructor <;> decide

/-- Programmed and delivered tickets in a one-CTA cluster. -/
private def tickets (s : Site) (d : Nat := 0) : Nat × Nat :=
  (programmed [s] d, (arrivals 1 [s]).count d)

private def one : Role := ⟨.warps, ⟨0, 1⟩⟩
private def two : Role := ⟨.warps, ⟨0, 2⟩⟩
private def lanes : Role := ⟨.threads, ⟨0, 1⟩⟩

theorem unequalWidth : tickets ⟨two, one, [0]⟩ = (2, 1) := by decide

theorem unequalParticipation : tickets ⟨one, lanes, [0]⟩ = (1, 32) := by decide

/-- A two-warp TMA role breaks the joined count. In a rotation it is the initial
role's one-ticket credit, not the payer's validity alone, that matters for equality. -/
theorem wideArm :
    let arm : Role := ⟨.tma, ⟨0, 2⟩⟩
    tickets (joined arm [0]) = (1, 2) ∧ tickets ⟨arm, two, [0]⟩ = (1, 2) ∧
    tickets ⟨two, arm, [0]⟩ = (2, 2) := by decide

/-- Threads pay per entry, but a UMMA mask collapses duplicate destinations. -/
theorem duplicateTarget :
    tickets (joined lanes [0, 0]) = (32, 64) ∧
    tickets { mma with targets := [0, 0] } = (1, 1) := by decide

theorem outsideCluster : tickets { mma with targets := [3] } 3 = (1, 0) := by decide

end Warpdrive.Arrival.Controls
