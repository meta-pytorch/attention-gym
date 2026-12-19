import Warpdrive.Fence.Spec

namespace Warpdrive.Fence
open FencePolicy

private theorem nonempty {ks : List Kind} (h : .smemAsync ∈ ks) : ks.isEmpty = false := by
  cases ks <;> simp_all

theorem fenceContract : FenceContract := by
  intro l c m pair multicast member
  have writer (s : c.smem = true) (g : generic c.producer) (u : m = .umma)
      (managed : c.external ≠ some .producer) :
      (select c m multicast).commit = true ∧ sufficient (select c m multicast) pair = true := by
    -- One MMA operand suffices, regardless of any other consumer mechanisms.
    have h : .smemAsync ∈ (derived c).1 := by
      simp only [derived, s, Bool.true_eq_false, and_false, if_false, if_neg managed]
      apply mem_required.mpr
      refine ⟨_, List.mem_singleton.mpr rfl, _, List.mem_map.mpr ⟨.umma, u ▸ member, rfl⟩, ?_⟩
      rcases g with hp | hp <;> rw [hp] <;> decide
    simp [select, Channel.emits, Channel.fences, sufficient, clusterDefault, nonempty h, h]
  have reader (t : c.producer = .tma) (g : generic m) (managed : c.external ≠ some .consumer) :
      (select c m multicast).release = true ∧ sufficient (select c m multicast) multicast = true := by
    have h := (release_iff c).mpr ⟨managed, t, by rcases g with rfl | rfl <;> simp [member]⟩
    rcases g with rfl | rfl <;> cases multicast <;>
      simp [select, Channel.emits, Channel.fences, sufficient, clusterDefault, nonempty h, h]
  constructor
  · intro s g u managed
    obtain ⟨fence, scope⟩ := writer s g u managed
    rw [fence, scope]
    exact l.explicitProxy _ _ rfl (by decide)
  · intro s g u managed
    rw [(writer s g u (by simp [managed])).2]
    exact l.mmaReuse _
  · intro t g managed
    rw [(reader t g (by simp [managed])).2]
    exact l.bulkCompletion _
  · intro t g managed
    obtain ⟨fence, scope⟩ := reader t g managed
    rw [fence, scope]
    exact l.explicitProxy _ _ rfl (by decide)

#print axioms fenceContract
end Warpdrive.Fence
