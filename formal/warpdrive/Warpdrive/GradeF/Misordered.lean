import Warpdrive.GradeF.Evidence

namespace Warpdrive.GradeF

variable {v : Variant} {a : Args} {tr : Trace}

private theorem first_release (h : Evidence v a tr) (hv : v ≠ .noGuard) (hn : a.n = 3)
    {rel : Node} (hb : Bridge tr rel (cp a 2)) :
    ∃ n, rel.op = .arrive (empty a 0) n ∧ rel.seq = 0 := by
  obtain ⟨⟨b,n,hr⟩,acq,⟨addr,p,ha,hw,hs⟩,po⟩ := hb
  simp [hr, barrierAddr] at ha
  subst addr
  have named := h.all.name po.2.2.2.1 (by simp [Node.vis, hw])
  cases named <;> try contradiction
  case pw i t _ hlt hg =>
    have : t = 2 := by have := hg.resolve_right hv; omega
    subst t
    simp [pw, hv] at hw hs
    exact ⟨n, by rw [hr, ← hw.1]; rfl, hs⟩
  case cw i t hi _ =>
    have ht : i = leader a := po.1
    rw [ht] at hi
    exact Nat.not_le_of_lt a.leader.isLt hi |>.elim

private theorem no_reverse (h : Evidence v a tr) (hv : v = .late ∨ v = .noFence) (hn : a.n = 3)
    {f rel : Node} (hf : f.op = .fence) (hl : PO tr (ld a 0) f) (hr : PO tr f rel)
    (hb : Bridge tr rel (cp a 2)) : False := by
  have vf : f.vis := by simp [Node.vis, hf]
  have named := h.all.name hr.2.2.2.1 vf
  have late : v = .late := by
    rcases hv with hv|hv
    · exact hv
    · subst v; cases named <;> contradiction
  subst v
  obtain ⟨n,hop,hs⟩ := first_release h (by decide) hn hb
  have lt := Nat.lt_trans (h.increasing hl (by intro e; cases e) vf)
    (h.increasing hr vf (by simp [Node.vis, hop]))
  simp [tick, ld, hop, hs, empty, full, consRank, prodRank] at lt
  omega

private theorem no_forward (h : Evidence v a tr) {acq : Node}
    (hp : Pairs (cp a 2 (some 1093)) acq) (ho : PO tr acq (ld a 0)) : False := by
  obtain ⟨b,p,hb,hw,hs⟩ := hp
  change some (full a 2) = some b at hb
  cases hb
  have lt := h.increasing ho (by simp [Node.vis, hw]) (by intro e; cases e)
  have ht : acq.tid = readLane := ho.1
  simp [tick, hw, ← hs, ht, show ¬ readLane.val < 32 by decide, cp, ld, full, consRank, prodRank] at lt
  omega

theorem misordered (inputBase : Nat) {v : Variant} {a : Args} {tr : Trace} (h : Evidence v a tr)
    (hv : v = .late ∨ v = .noFence) (hn : a.n = 3) (hf : ∀ x, Named v a x → retired tr x) :
    ∃ (i j : Nat) (e f : Event) (c : Cell), tr[i]? = some e ∧ tr[j]? = some f ∧ i ≠ j ∧
      reads inputBase e c ∧ writes f c ∧ ¬ Exempt e.node f.node ∧ ¬ Ordered tr i j e.node f.node ∧
      ¬ Ordered tr j i f.node e.node := by
  have hl := h.at_time (hf _ (.ld 0 (by omega)))
  have hc := h.at_time (hf _ (.cp 2 (some 1093) (by omega)))
  refine ⟨_,_,_,_,.shared (dest a 0 + 2186),hl,hc,?_,?_,?_,?_,?_,?_⟩
  · intro eq
    rw [eq,hc] at hl
    simp [cp, ld] at hl
  · exact .inr (.inl ⟨_,_,rfl,rfl,Nat.le_refl _,by omega⟩)
  · exact .inr (.inl ⟨dest a 0 + 2186,_,⟨_,_,_,_,1093,rfl,rfl,rfl⟩,rfl,Nat.le_refl _,by omega⟩)
  · simp [Exempt, Event.node, atomic, ld, cp]
  · intro ord
    cases ord <;> try contradiction
    case init => obtain ⟨_,_,he⟩ := ‹initializes _›; contradiction
    case reverse f rel _ hop hl' hr hb => exact no_reverse h hv hn hop hl' hr hb
  · intro ord
    cases ord <;> try contradiction
    case init => obtain ⟨_,_,he⟩ := ‹initializes _›; contradiction
    case forward acq _ _ hp ho => exact no_forward h hp ho

end Warpdrive.GradeF
