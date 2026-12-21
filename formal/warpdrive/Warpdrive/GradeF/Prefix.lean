import Warpdrive.GradeF.Run
import Warpdrive.GradeF.Lift
import Warpdrive.GradeF.Sorted
import Warpdrive.GradeF.Layout

namespace Warpdrive.GradeF

/-- Project a cut onto named instruction occurrences. The rank only recovers
program order *within* a lane; it is not an order imposed between lanes. -/
structure Front (v : Variant) (a : Args) (d : Done) (x : Node) : Prop where
  name : Named v a x
  prior : ∀ y, Prior (names v a) y x → d y

structure Prefix (v : Variant) (a : Args) (d : Done) : Prop where
  get : ∀ {x}, d x → x.vis → Front v a d x ∧ Ready d x

variable {v : Variant} {a : Args} {d : Done} {x y : Node} {b : Book}

theorem Bound.front (h : Bound b v a) (hx : Live b x) (hv : x.vis)
    (hp : ∀ y, Prior b y x → d y) : Front v a d x := by
  constructor
  · rw [← live_names, ← h.2, live_erase]; exact ⟨hx,hv⟩
  · rw [← h.2]; exact fun y p => hp y (prior_of_erase p)

theorem Front.po (h : Front v a d x) (hy : Named v a y) (ht : y.tid = x.tid)
    (by' : y.beat = none) (bx : x.beat = none) (hlt : tick v a y < tick v a x) : d y := by
  have mem := mem_names hy by'
  rw [ht] at mem
  exact h.prior y (.inr ⟨bx,.inl (before_names mem (mem_names h.name bx) hlt)⟩)

theorem Front.group (h : Front v a d x) {z : Node} (hz : Named v a z) (ht : z.tid = x.tid)
    (bz : z.beat = none) (bx : x.beat = none) (hlt : tick v a z < tick v a x) (hp : Peer y z) : d y := by
  have mem := mem_names hz bz
  rw [ht] at mem
  exact h.prior y (.inr ⟨bx,.inr ⟨z,before_names mem (mem_names h.name bx) hlt,hp⟩⟩)

theorem Prefix.name (h : Prefix v a d) (hx : d x) (hv : x.vis) : Named v a x :=
  (h.get hx hv).1.name

theorem Prefix.front (h : Prefix v a d) (hx : d x) (hv : x.vis) : Front v a d x :=
  (h.get hx hv).1

theorem Prefix.init (h : Prefix v a d) {addr n} (hi : Init d addr n) :
    (∃ i, i.val < 2 ∧ addr = full a i.val ∧ n = 1 ∧ d (fi a i)) ∨
    (∃ i, i.val < 2 ∧ addr = empty a i.val ∧ n = 32 ∧ d (ei a i)) := by
  obtain ⟨i,hi⟩ := hi
  have hn := h.name hi (by intro h; cases h)
  generalize he : (⟨i, .init addr n, 0, none⟩ : Node) = z at hn
  cases hn <;> simp [sh, fi, ei, pub, join, pw, el, arm, cp, cw, ld, st, fx, ar] at he
  · obtain ⟨rfl,rfl,rfl⟩ := he; exact .inl ⟨_,by assumption,rfl,rfl,hi⟩
  · obtain ⟨rfl,rfl,rfl⟩ := he; exact .inr ⟨_,by assumption,rfl,rfl,hi⟩

theorem Prefix.full (h : Prefix v a d) {t : Nat} (hc : Complete d (GradeF.full a t) (t/2)) :
    d (arm a t) ∧ ∀ k, d (cp a t (some k)) := by
  rcases hc with ⟨_,i,dst,u,y,ha,hb⟩ | ⟨hi,_⟩
  · have hn := h.name (hb 0) (by intro h; cases h)
    generalize he : (⟨i, .copy dst (GradeF.full a t) u y, t/2, some 0⟩ : Node) = z at hn
    cases hn <;> simp [sh, fi, ei, pub, join, pw, el, arm, cp, cw, ld, st, fx, ar] at he
    case cp s b hs =>
      obtain ⟨rfl,⟨rfl,he,rfl,rfl⟩,hq,_⟩ := he
      unfold GradeF.full at he
      have : s = t := by omega
      subst s; exact ⟨ha,hb⟩
  · rcases h.init hi with ⟨_,_,_,he,_⟩ | ⟨_,_,he,_⟩
    · contradiction
    · unfold empty GradeF.full at he; omega

theorem Prefix.empty (h : Prefix v a d) {t : Nat} (hc : Complete d (GradeF.empty a t) (t/2))
    (i : Thread) (hi : 32 ≤ i.val) : d (ar a i t) := by
  rcases hc with ⟨hi',_⟩ | ⟨_,w,hw⟩
  · rcases h.init hi' with ⟨_,_,he,_⟩ | ⟨_,_,_,he,_⟩
    · unfold GradeF.empty GradeF.full at he; omega
    · contradiction
  · let j : Thread := ⟨32*w.val, by omega⟩
    have hj := hw j (by dsimp [j]; omega)
    have hn := h.name hj (by intro h; cases h)
    generalize he : (⟨j, .arrive (GradeF.empty a t) 1, t/2, none⟩ : Node) = z at hn
    cases hn <;> simp [sh, fi, ei, pub, join, pw, el, arm, cp, cw, ld, st, fx, ar] at he
    case ar k s hk hs =>
      obtain ⟨rfl,_⟩ := he
      dsimp [j] at hk
      exact hw i (by omega)


variable {t : Nat} {i : Thread}

theorem Prefix.cw (h : Prefix v a d) (hx : d (GradeF.cw a i t)) :
    Complete d (GradeF.full a t) (t/2) :=
  ((h.get hx (by intro e; cases e)).2 : _ ∧ Complete d _ _).2

theorem Prefix.pw (h : Prefix v a d) (hv : Clean v) (ht : 2 ≤ t) (hx : d (GradeF.pw v a i t)) :
    Complete d (GradeF.empty a (t-2)) ((t-2)/2) := by
  have hc := (h.get hx (by intro e; cases e)).2
  simp only [Ready, GradeF.pw, hv.1, if_false] at hc
  rw [show GradeF.empty a (t-2) = GradeF.empty a t by unfold GradeF.empty GradeF.full; omega,
    show (t-2)/2 = t/2-1 by omega]
  exact hc.2

theorem Front.producer (h : Front v a d (arm a t)) (ht : t < a.n) (ht' : 2 ≤ t)
    (p : Prefix v a d) (i : Thread) (hi : i.val < 32) : d (GradeF.pw v a i t) := by
  have hl : (leader a).val < 32 := a.leader.isLt
  have he : d (el i t 0) := h.group (.el (leader a) t 0 hl ht (by decide)) rfl rfl rfl
    (by simp) ⟨rfl,rfl,rfl,.inr ⟨⟨0,.inr rfl⟩,by change i.val/32 = (leader a).val/32; omega⟩⟩
  exact (p.front he (by intro e; cases e)).po (.pw i t hi ht (.inl ht')) rfl rfl rfl
    (by rw [tick_pw hi (.inl ht'), tick_el]; omega)

theorem Front.consumer (h : Front v a d (ar a i t)) (hi : 32 ≤ i.val) (ht : t < a.n) :
    d (GradeF.cw a i t) :=
  h.po (.cw i t hi ht) rfl rfl rfl (by rw [tick_cw hi, tick_ar]; split <;> omega)

theorem Prefix.acquired (h : Prefix v a d) (hv : Clean v) (ht : t < a.n) (ht' : 2 ≤ t)
    (ha : d (arm a t)) (i : Thread) (hi : 32 ≤ i.val) : d (ar a i (t-2)) := by
  have hl : (leader a).val < 32 := a.leader.isLt
  have hw := (h.front ha (by intro e; cases e)).producer ht ht' h _ hl
  exact h.empty (h.pw hv ht' hw) i hi

theorem Prefix.issued (h : Prefix v a d) {k : Fin 4096} (hx : d (cp a t (some k))) :
    d (cp a t none) := (h.front hx (by intro e; cases e)).prior _ (.inl ⟨by simp [cp],rfl⟩)

theorem Prefix.armed (h : Prefix v a d) (ht : t < a.n) (hx : d (cp a t none)) :
    d (arm a t) := (h.front hx (by intro e; cases e)).po (.arm t ht) rfl rfl rfl (by simp)

end Warpdrive.GradeF
