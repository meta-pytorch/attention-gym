import Warpdrive.GradeF.Handoff
import Warpdrive.GradeF.Contract

namespace Warpdrive.GradeF

variable {a : Args} {tr : Trace} {t : Nat}

private theorem lastUnique (h : Evidence .good a tr) {P : Node → Prop} {bound : Nat} {x y : Node}
    (hx : Last tr P bound x) (hy : Last tr P bound y) : x = y := by
  have eq := Nat.le_antisymm (hy.2.2 x hx.1 hx.2.1) (hx.2.2 y hy.1 hy.2.1)
  have atX := h.at_time hx.2.1.1
  rw [eq, h.at_time hy.2.1.1] at atX
  exact Event.done.inj (Option.some.inj atX.symm)

private theorem lastStore (h : Evidence .good a tr) (hs : retired tr (st a t)) :
    Last tr (fun z => z.op = .store (a.out + 4*t)) tr.length (st a t) := by
  refine ⟨rfl, ⟨hs, List.idxOf_lt_length hs⟩, ?_⟩
  intro x hx hp
  have hn := h.all.name hp.1 (by intro e; rw [hx] at e; cases e)
  cases hn <;> simp [sh, fi, ei, pub, join, pw, el, arm, cp, cw, ld, st, fx, ar] at hx
  case st u _ =>
    have : u = t := by omega
    subst u; exact Nat.le_refl _

private theorem lastLoad (h : Evidence .good a tr) (ht : t < a.n) (hs : retired tr (st a t)) :
    Last tr (fun z => z.tid = (st a t).tid ∧ ∃ p, z.op = .load p) (time tr (st a t)) (ld a t) := by
  have hl := (h.front hs (by intro e; cases e)).po (.ld t ht) rfl rfl rfl (by simp)
  refine ⟨⟨rfl, _, rfl⟩, hl, ?_⟩
  rintro x ⟨-, p, hx⟩ hp
  have hn := h.all.name hp.1 (by intro e; rw [hx] at e; cases e)
  cases hn <;> simp [sh, fi, ei, pub, join, pw, el, arm, cp, cw, ld, st, fx, ar] at hx
  case ld u hu =>
    have hlt := h.increasing (x := ld a u) (y := st a t) ⟨rfl,rfl,rfl,hp.1,hs,hp.2⟩
      (by intro e; cases e) (by intro e; cases e)
    by_cases he : u = t
    · subst u; exact Nat.le_refl _
    · exact Nat.le_of_lt ((h.front hl.1 (by intro e; cases e)).po (.ld u hu) rfl rfl rfl
        (by simp [consRank, prodRank] at hlt ⊢; omega)).2

private theorem sameSlot {x : Node} (hn : Named .good a x) (hx : beatAt x (dest a t + 2186)) :
    ∃ u, u < a.n ∧ t%2 = u%2 ∧ x = cp a u (some 1093) := by
  obtain ⟨dst,b,i,y,k,hop,hk,hr⟩ := hx
  cases hn <;> simp [sh, fi, ei, pub, join, pw, el, arm, cp, cw, ld, st, fx, ar] at hop
  case cp u beat hu =>
    obtain ⟨rfl,_,_,_⟩ := hop
    change beat = some k at hk
    unfold dest at hr
    have he : t%2 = u%2 := by omega
    have hv : k.val = 1093 := by omega
    have : k = 1093 := Fin.ext hv
    subst beat k
    exact ⟨u,hu,he,rfl⟩

private theorem lastBeat (h : Evidence .good a tr) (ht : t < a.n) (hl : retired tr (ld a t)) :
    Last tr (fun z => beatAt z (dest a t + 2186)) (time tr (ld a t)) (cp a t (some 1093)) := by
  have hb := h.beatBeforeLoad (Nat.le_refl t) ht 1093 hl
  refine ⟨⟨_,_,_,_,_,rfl,rfl,rfl⟩, hb, ?_⟩
  intro x hx hp
  have hv : x.vis := by
    obtain ⟨_,_,_,_,_,hop,_⟩ := hx
    intro e; rw [hop] at e; cases e
  obtain ⟨u, hu, he, rfl⟩ := sameSlot (h.all.name hp.1 hv) hx
  rcases Nat.lt_trichotomy u t with hlt | rfl | hgt
  · have hr := h.loadBeforeBeat hlt ht he.symm 1093 hb.1
    exact Nat.le_of_lt (Nat.lt_trans (h.beatBeforeLoad (Nat.le_refl u) hu 1093 hr.1).2 hr.2)
  · exact Nat.le_refl _
  · exact (Nat.lt_asymm hp.2 (h.loadBeforeBeat hgt hu he 1093 hp.1).2).elim

private theorem cvt_iff (x : BitVec 16) (v : BitVec 32) : cvt x v ↔ Widen x v := by
  have shift : x.zeroExtend 32 <<< 16 = x ++ 0#16 := by
    apply BitVec.eq_of_toNat_eq
    rw [BitVec.toNat_shiftLeft, BitVec.zeroExtend_eq_setWidth, BitVec.toNat_setWidth, BitVec.toNat_append]
    simp [Nat.shiftLeft_eq]
    omega
  simp only [cvt, Widen, shift, gt_iff_lt, ← BitVec.not_le, ite_not]

theorem correct {a : Args} {s : State} (h : Evidence .good a s.tr) (ha : Conforms s.launch a)
    (hf : ∀ x, Named .good a x → retired s.tr x) : Reference s.launch (observe s) := by
  intro t ht value
  rw [ha.2.1] at ht
  rw [ha.2.2.2.1, ← cvt_iff]
  have hs := lastStore h (hf _ (.st t ht))
  have hl := lastLoad h ht hs.2.1.1
  have hb := lastBeat h ht hl.2.1.1
  have idx : 64*t/64 = t := by omega
  constructor
  · rintro ⟨store,load,beat,r,dst,b,u,y,k,st',ld',hr,cp',hop,hk,hv⟩
    obtain rfl := lastUnique h st' hs
    obtain rfl := lastUnique h ld' hl
    obtain rfl := Action.load.inj hr
    obtain rfl := lastUnique h cp' hb
    obtain ⟨rfl,rfl,rfl,rfl⟩ := Action.copy.inj hop
    obtain rfl := Option.some.inj hk
    simpa only [idx, Nat.zero_add] using hv
  · intro hv
    refine ⟨_,_,_,_,_,_,_,_,_,hs,hl,rfl,hb,rfl,rfl,?_⟩
    rw [idx, Nat.zero_add]
    exact hv

end Warpdrive.GradeF
