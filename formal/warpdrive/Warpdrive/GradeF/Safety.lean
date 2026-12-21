import Warpdrive.GradeF.Semantics
import Warpdrive.GradeF.Handoff
import Warpdrive.GradeF.Defined

namespace Warpdrive.GradeF

variable {a : Args} {tr : Trace} {i j : Nat} {x y : Node}

theorem Evidence.covered (h : Evidence .good a tr) : Covered tr := by
  intro x y dst b u v addr hop hb hy hx hr lt span'
  have nx := h.all.name hx (by intro e; simp [e] at hop)
  have ny := h.all.name hr (by intro e; simp [e] at hy)
  cases nx <;> simp [sh,fi,ei,pub,join,pw,el,arm,cp,cw,ld,st,fx,ar] at hop
  case cp s beat hs =>
    change beat = none at hb
    obtain ⟨rfl,rfl,rfl,rfl⟩ := hop
    subst beat
    cases ny <;> simp [sh,fi,ei,pub,join,pw,el,arm,cp,cw,ld,st,fx,ar] at hy
    case ld t ht =>
      subst addr
      have le : s ≤ t := by
        apply Classical.byContradiction; intro hn
        unfold span dest at span'
        have p := h.cut (time tr (ld a t))
        have ha := p.armed hs ⟨hx,lt⟩
        have hret := p.acquired ⟨by decide,by decide⟩ hs (by omega) ha readLane (by decide)
        have hl := (p.front hret (by intro e; cases e)).po (.ld t ht) rfl rfl rfl
          (by simp [consRank,prodRank]; omega)
        exact (Nat.lt_irrefl _ hl.2)
      refine ⟨cw a readLane s,⟨_,_,rfl,rfl,rfl⟩,?_⟩
      exact h.po hr (by intro e; cases e) (.cw _ _ (by decide) hs) rfl rfl rfl
        (by rw [tick_cw (by decide : 32 ≤ readLane.val),tick_ld]; simp [consRank,prodRank]; omega)

theorem Evidence.legal {s : State} (h : Evidence .good a s.tr) (hd : Conforms s.launch a) : Legal s := by
  refine ⟨?_,h.covered⟩
  intro i e he
  by_cases hv : e.node.vis
  · obtain ⟨f,hn⟩ := h.attempt he hv
    exact valid_good hd (h.cut i) f hn
  · have hl : e.node.op = .localStep := Classical.byContradiction (fun hh => hv hh)
    simp [Valid, hl]

private theorem afterJoin (h : Evidence .good a tr) (hy : Front .good a (past tr j) y)
    (ha : atomic y) (i : Thread) : past tr j (join i) := by
  have hi : 6 < tick .good a y := by
    have hn := hy.name
    cases hn <;> simp [atomic,sh,fi,ei,pub,join,pw,el,arm,cp,cw,ld,st,fx,ar] at ha
    all_goals simp (disch := assumption) [prodRank,consRank] <;> (repeat' split) <;> omega
  by_cases hb : y.beat = none
  · exact hy.group (.join y.tid) rfl rfl hb hi ⟨rfl,rfl,rfl,.inl rfl⟩
  have issued := hy.prior y.issue (.inl ⟨hb,rfl⟩)
  have hn := hy.name
  cases hn <;> try exact (hb rfl).elim
  · rename_i t b ht
    have f := (h.cut j).front issued (by intro e; cases e)
    exact f.group (.join (leader a)) rfl rfl rfl
      (by change 6 < tick .good a (cp a t none); simp [prodRank]; omega) ⟨rfl,rfl,rfl,.inl rfl⟩

theorem Evidence.published (h : Evidence .good a tr) (nx : Named .good a x)
    (hy : Front .good a (past tr j) y) (init : initializes x) (ha : atomic y) :
    Ordered tr i j x y := by
  have p := afterJoin h hy ha x.tid
  have q := afterJoin h hy ha y.tid
  have hs := h.po p.1 (by intro e; cases e) (.pub x.tid) rfl rfl rfl (by simp)
  have hf : x.beat = none ∧ tick .good a x < 5 := by
    obtain ⟨b,n,hi⟩ := init
    cases nx <;> simp [sh,fi,ei,pub,join,pw,el,arm,cp,cw,ld,st,fx,ar] at hi
    all_goals exact ⟨rfl,by simp⟩
  refine .init _ _ (join y.tid) init rfl rfl rfl
    (h.po hs.2.2.2.1 (by intro e; cases e) nx rfl hf.1 rfl hf.2) hs rfl q.1 rfl q.2 ?_
  intro beat
  have issued := (hy.prior y.issue (.inl ⟨beat,rfl⟩)).1
  have hn := hy.name
  cases hn <;> try exact (beat rfl).elim
  · rename_i t b ht
    exact h.po issued (by intro e; cases e) (.join _) rfl rfl rfl
      (by change 6 < tick .good a (cp a t none); simp [prodRank]; omega)

end Warpdrive.GradeF
