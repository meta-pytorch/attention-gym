import Warpdrive.GradeF.Safety
import Warpdrive.GradeF.Correct
import Warpdrive.GradeF.Footprint
import Warpdrive.GradeF.Schedule
import Warpdrive.GradeF.StampProof

namespace Warpdrive.GradeF

variable {a : Args} {tr : Trace} {i j : Nat} {e f : Event}

private theorem overlap_order (h : Evidence .good a tr) (he : tr[i]? = some e) (hf : tr[j]? = some f)
    (ho : Overlap a e.node f.node) : orders tr i j ∨ orders tr j i := by
  suffices Ordered tr i j e.node f.node ∨ Ordered tr j i f.node e.node from
    this.imp (fun p => ⟨e,f,he,hf,p⟩) (fun p => ⟨f,e,hf,he,p⟩)
  generalize hx : e.node = x at ho ⊢
  generalize hy : f.node = y at ho ⊢
  cases ho with
  | init hi ha =>
    subst x y
    have vx : e.node.vis := by obtain ⟨_,_,hop⟩ := hi; simp [Node.vis,hop]
    have vy : f.node.vis := by intro eq; simp [atomic,eq] at ha
    exact .inl (h.published (h.attempt he vx).1.name (h.attempt hf vy).1 hi ha)
  | load t u k ht hu hp =>
    have hw := (h.done he (by simp [hx,cp])).2.1
    have hr := (h.done hf (by simp [hy,ld])).2.1
    rw [hx] at hw; rw [hy] at hr
    exact h.loadOrder ht hu hp k hw hr
  | refill t u k ht hu hp =>
    have hw := (h.done hf (by simp [hy,cp])).2.1
    rw [hy] at hw
    exact .inl (h.refillOrder ht hu hp k hw)

private theorem ordered {l : Launch} {c : Cell} (h : Evidence .good a tr) (hd : Domain l)
    (ha : Conforms l a) (he : tr[i]? = some e) (hf : tr[j]? = some f) (ne : i ≠ j)
    (hw : writes e c) (hy : reads f c ∨ writes f c) : exempt tr i j ∨ orders tr i j ∨ orders tr j i := by
  rcases classify h hd ha he hf ne hw hy with ex | o | o
  · exact .inl ⟨e,f,he,hf,ex⟩
  · exact .inr (overlap_order h he hf o)
  · exact .inr (overlap_order h hf he o).symm

private theorem exempt_symm (h : exempt tr j i) : exempt tr i j := by
  obtain ⟨f,e,hf,he,ex⟩ := h
  refine ⟨e,f,he,hf,?_⟩
  rcases ex with ⟨x,y,eq⟩ | ⟨x,y,t,eq⟩
  · exact .inl ⟨y,x,eq.symm⟩
  · exact .inr ⟨y,x,t.symm,eq.symm⟩

open Warpdrive.Verified

variable {P : Type} {parser : String → Option P} {run : P → Script} {k : P}
  {l : Launch} {s : State} {v : Variant}

abbrev Matches (script : Script) (v : Variant) (a : Args) :=
  ∀ i, visible (script a i) = plan v a i

theorem matches_bound {script : Script} (hm : Matches script v a) : Bound (stamp (script a)) v a :=
  ⟨proper_stamp _,stamp_plan v a _ hm⟩

theorem follows (w : Fin 32) (hp : Path (start (run k) l w) s) :
    Reach (semantics parser run) k l s s.tr := by
  induction hp with
  | refl => exact .init ⟨w,rfl⟩
  | step _ st ih => cases st <;> exact .step ih (by first | apply Step.fire; assumption | apply Step.poll <;> assumption)

theorem reached (hr : Reach (semantics parser run) k l s tr) :
    ∃ w, Path (start (run k) l w) s ∧ s.tr = tr := by
  induction hr with
  | init h => obtain ⟨w,rfl⟩ := h; exact ⟨w,.refl,rfl⟩
  | step _ st ih =>
    obtain ⟨w,hp,rfl⟩ := ih
    exact ⟨w,.step hp st,by cases st <;> rfl⟩

theorem Domain.conforms (hd : Domain l) (w : Fin 32) : Conforms l (l.args w) :=
  ⟨⟨hd.1,hd.2.1,hd.2.2.1⟩,rfl,rfl,rfl,hd.2.2.2.1,hd.2.2.2.2.1⟩

theorem extract (hd : Domain l) (hr : Reach (semantics parser run) k l s tr)
    (hm : ∀ a, Fits a → Matches (run k) v a) :
    s.launch = l ∧ s.tr = tr ∧ ∃ a, Conforms l a ∧ Evidence v a tr ∧
      (Clean v → Ranked s.graph) ∧ (Final s → ∀ x, Named v a x → retired tr x) := by
  obtain ⟨w,hp,rfl⟩ := reached hr
  obtain ⟨hh,hg,hl⟩ := History.path hp
  have hb := matches_bound (hm _ (hd.conforms w).1)
  refine ⟨hl,rfl,l.args w,hd.conforms w,⟨_,hb,hh⟩,hg.symm ▸ hb.ranked,?_⟩
  intro hf x hx
  apply hf; rw [hg]
  have hn := live_names.mpr hx
  rw [← hb.2,live_erase] at hn
  exact hn.1

def exampleLaunch : Launch := ⟨3,0,0,inputBase,fun _ _ => 0⟩
theorem accepted : Domain exampleLaunch := by unfold Domain; decide

theorem verify (hm : ∀ a, Fits a → Matches (run k) .good a) :
    Verified.Verified k (contract parser run) := by
  have clean : Clean .good := ⟨by decide,by decide⟩
  refine ⟨⟨⟨⟨exampleLaunch,accepted⟩,?_⟩,?_,?_,?_⟩,⟨?_,?_⟩,?_⟩
  · intro l hd
    have h := matches_bound (hm _ (Domain.conforms hd 0).1)
    obtain ⟨s,hp,hf⟩ := Ranked.complete (s := start (run k) l 0) (h.ranked clean)
    exact ⟨s,s.tr,follows 0 hp,hf⟩
  · intro l s tr hd hr
    obtain ⟨hl,ht,a,ha,h,_⟩ := extract hd hr hm
    exact fun bad => bad ((ht.symm ▸ h : Evidence .good a s.tr).legal (hl.symm ▸ ha))
  · intro l s tr hd hr i j hc
    obtain ⟨_,_,a,ha,h,_⟩ := extract hd hr hm
    obtain ⟨hi,hj,ne,c,ai,aj,wi|wj⟩ := hc
    · exact ordered h hd ha (List.getElem?_eq_getElem hi) (List.getElem?_eq_getElem hj) ne wi aj
    · exact (ordered h hd ha (List.getElem?_eq_getElem hj) (List.getElem?_eq_getElem hi) ne.symm wj ai).imp
        exempt_symm Or.symm
  · intro l s tr hd hr i hi c hw
    obtain ⟨_,_,a,ha,h,_⟩ := extract hd hr hm
    exact confined h hd ha (List.getElem?_eq_getElem hi) hw
  · intro l s tr hd hr nf
    obtain ⟨_,_,_,_,_,rk,_⟩ := extract hd hr hm
    exact (rk clean).progress nf
  · intro l states events hd hr
    obtain ⟨⟨w,h0⟩,steps⟩ := hr
    have h := matches_bound (hm _ (Domain.conforms hd w).1)
    apply Ranked.terminates (s := states) _ steps
    rw [h0]; exact h.ranked clean
  · intro l s tr hd hr hf
    obtain ⟨hl,ht,a,ha,h,_,fin⟩ := extract hd hr hm
    have goal := correct (s := s) (a := a) (ht.symm ▸ h) (hl.symm ▸ ha) (ht.symm ▸ fin hf)
    rw [hl] at goal; exact goal

end Warpdrive.GradeF
