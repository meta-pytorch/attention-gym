import Warpdrive.Fence.Proof

namespace Warpdrive.Fence.Controls
open FencePolicy

/-- A model that does not give away either the lane fence or the remote scope.
Refusals below are about this interpretation, not GPU executions. -/
private def strict : ProxyLaws where
  ordered a _ f scope := scope = true ∧ (a.agent = .threads → f = true)
  explicitProxy _ _ _ _ := ⟨rfl, fun _ => rfl⟩
  bulkCompletion _ := ⟨rfl, by simp [fill]⟩
  mmaReuse _ := ⟨rfl, by simp [mma]⟩

private def operand : Channel := ⟨.warps, [.umma], true, none⟩
private def copy : Channel := ⟨.tma, [.threads], false, none⟩
private def mixed : Channel := ⟨.tma, [.umma, .warps], true, none⟩

theorem witnesses :
    Covers strict operand .umma true false (select operand .umma false) ∧
    Covers strict copy .threads false true (select copy .threads true) ∧
    select mixed .umma false = ⟨false, false, false⟩ ∧
    select mixed .warps false = ⟨false, true, false⟩ :=
  ⟨fenceContract _ _ _ _ _ (by decide) (by decide),
   fenceContract _ _ _ _ _ (by decide) (by decide), rfl, rfl⟩

theorem dropCommit :
    ¬ Covers strict operand .umma true false { select operand .umma false with commit := false } := by
  intro h
  exact Bool.noConfusion ((h.publish rfl (.inr rfl) rfl (by decide)).2 rfl)

theorem swapSides :
    let p := select copy .threads true
    ¬ Covers strict copy .threads false true { p with commit := p.release, release := p.commit } := by
  intro p h
  exact Bool.noConfusion ((h.refill rfl (.inl rfl) (by decide)).2 rfl)

theorem ctaOnly :
    ¬ Covers strict operand .umma true false { select operand .umma false with cluster := false } := by
  intro h
  exact Bool.noConfusion (h.publish rfl (.inr rfl) rfl (by decide)).1

end Warpdrive.Fence.Controls
