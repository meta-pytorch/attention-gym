import Warpdrive.Fence.Spec

namespace Warpdrive.Fence
open FencePolicy

private theorem nonempty {ks : List Kind} (h : .smemAsync ∈ ks) : ks.isEmpty = false := by
  cases ks <;> simp_all

theorem fenceContract : FenceContract := by
  intro l c m pair multicast member
  have writer (s : c.smem = true) (g : generic c.producer) (u : m = .umma)
      (managed : c.external ≠ some .producer) :
      (select c m multicast).commit = true ∧
      (select c m multicast).full.sufficient pair (commitOnly c) = true ∧
      emptySufficient (select c m multicast) pair (commitOnly c) = true := by
    -- One MMA operand suffices, regardless of any other consumer mechanisms.
    have h : .smemAsync ∈ (derived c).1 := by
      simp only [derived, s, Bool.true_eq_false, and_false, if_false, if_neg managed]
      apply mem_required.mpr
      refine ⟨_, List.mem_singleton.mpr rfl, _, List.mem_map.mpr ⟨.umma, u ▸ member, rfl⟩, ?_⟩
      rcases g with hp | hp <;> rw [hp] <;> decide
    have ne : c.consumers ≠ [] := List.ne_nil_of_mem member
    unfold generic at g
    cases hc : commitOnly c <;>
      simp [select, Channel.emits, Channel.fences, remoteScope, nonempty h, h, hc, g, ne,
        Full.sufficient, emptySufficient, Scope.full, Scope.empty]
  have reader (t : c.producer = .tma) (g : generic m) (managed : c.external ≠ some .consumer) :
      (select c m multicast).release = true ∧
      (select c m multicast).full.sufficient multicast false = true ∧
      emptySufficient (select c m multicast) multicast false = true := by
    have h := (release_iff c).mpr ⟨managed, t, by rcases g with rfl | rfl <;> simp [member]⟩
    rcases g with rfl | rfl <;> cases multicast <;>
      cases hd : (derived c).1.isEmpty <;>
      simp [select, Channel.emits, Channel.fences, remoteScope, nonempty h, h, hd,
        Full.sufficient, emptySufficient, Scope.full, Scope.empty, t]
  constructor
  · intro s g u managed
    obtain ⟨fence, scope, _⟩ := writer s g u managed
    rw [fence, scope]
    exact l.explicitProxy _ _ rfl (by decide)
  · intro s g u managed
    rw [(writer s g u (by simp [managed])).2.2]
    exact l.mmaReuse _
  · intro t g managed
    rw [(reader t g (by simp [managed])).2.1]
    exact l.bulkCompletion _
  · intro t g managed
    obtain ⟨fence, _, scope⟩ := reader t g managed
    rw [fence, scope]
    exact l.explicitProxy _ _ rfl (by decide)

#print axioms fenceContract
end Warpdrive.Fence
