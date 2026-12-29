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
    select operand .umma false = ⟨true, false, .relaxedCluster true true, .cta⟩ ∧
    Covers strict operand .umma true false (select operand .umma false) ∧
    Covers strict copy .threads false true (select copy .threads true) ∧
    select mixed .umma false = ⟨false, false, .cta, .cta⟩ ∧
    select mixed .warps false = ⟨false, true, .cta, .cta⟩ :=
  ⟨rfl, fenceContract _ _ _ _ _ (by decide), fenceContract _ _ _ _ _ (by decide), rfl, rfl⟩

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
    ¬ Covers strict operand .umma true false { select operand .umma false with full := .cta } := by
  intro h
  exact Bool.noConfusion (h.publish rfl (.inr rfl) rfl (by decide)).1

/-- Keep the proxy fence, relaxed cluster arrive/wait and restricted acquire. -/
theorem dropRestrictedRelease :
    ¬ Covers strict operand .umma true false
      { select operand .umma false with full := .relaxedCluster false true } := by
  intro h
  exact Bool.noConfusion (h.publish rfl (.inr rfl) rfl (by decide)).1

/-- The same remote handoff cannot publish GMEM or writes to another CTA's SMEM.
The channel cannot infer these accesses; the caller must request full cluster scope. -/
theorem gmemOrPeerWrite :
    Scope.cluster.full.sufficient true (localSmemOnly := false) = true ∧
    Scope.cluster_smem.full.sufficient true (localSmemOnly := false) = false := by decide

private def sharedOperand : Channel := ⟨.threads, [.umma, .threads], true, none⟩

theorem mixedNeedsCluster :
    select sharedOperand .umma false = ⟨true, false, .cluster, .cluster⟩ ∧
    ¬ Covers strict sharedOperand .umma true false
      { select sharedOperand .umma false with empty := .cta } := by
  refine ⟨rfl, fun h => ?_⟩
  exact Bool.noConfusion (h.reuse rfl (.inl rfl) rfl rfl).1

/-- Even a local publication fails under `strict` when the producer is external. -/
theorem externalProducer :
    let c := { operand with external := some .producer }
    let p := select c .umma false
    ¬ strict.ordered wr mma p.commit (p.full.sufficient false true) := by
  intro _ _ h
  exact Bool.noConfusion (h.2 rfl)

theorem externalConsumer :
    let c := { copy with external := some .consumer }
    let p := select c .threads false
    ¬ strict.ordered rd fill p.release (emptySufficient p false false) := by
  intro _ _ h
  exact Bool.noConfusion (h.2 rfl)

private def noReuse (a b : Access) (f scope : Bool) : Prop :=
  strict.ordered a b f scope ∧ a.agent ≠ .umma

/-- X1a and X1b alone allow a refusal of the managed operand's reuse edge. -/
theorem missingMmaReuse :
    (∀ a b : Access, a.agent = .threads → (b.agent = .tma ∨ b.agent = .umma) → noReuse a b true true) ∧
    (∀ f, noReuse fill rd f true) ∧
    (let p := select operand .umma false; ¬ noReuse mma wr p.release (emptySufficient p false true)) := by
  refine ⟨fun a b ha hb => ⟨strict.explicitProxy a b ha hb, ?_⟩,
    fun f => ⟨strict.bulkCompletion f, by decide⟩, fun h => h.2 rfl⟩
  simp [ha]

end Warpdrive.Fence.Controls
