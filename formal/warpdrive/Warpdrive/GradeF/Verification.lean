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
    (hw : writes e c) (hy : reads l.input f c ∨ writes f c) : exempt tr i j ∨ orders tr i j ∨ orders tr j i := by
  rcases classify h hd ha he hf ne hw hy with ex | o | o
  · exact .inl ⟨e,f,he,hf,ex⟩
  · exact .inr (overlap_order h he hf o)
  · exact .inr (overlap_order h hf he o).symm

private theorem exempt_symm (h : exempt tr j i) : exempt tr i j := by
  obtain ⟨f,e,hf,he,ex⟩ := h
  refine ⟨e,f,he,hf,?_⟩
  rcases ex with ⟨x,y,eq,no⟩ | ⟨x,y,t,eq⟩
  · exact .inl ⟨y,x,eq.symm,by
    rintro ⟨p,q,j,hp,hq,sp,sq⟩; exact no ⟨q,p,j,hq,hp,sq,sp⟩⟩
  · exact .inr ⟨y,x,t.symm,eq.symm⟩

open Warpdrive.Verified

variable {P : Type} {parser : String → Option P} {run : P → Script} {k : P}
  {l : Launch} {s : State} {v : Variant}

abbrev Matches (script : Script) (v : Variant) (a : Args) :=
  ∀ i, visible (script a i) = plan v a i

theorem matches_bound {script : Script} (hm : Matches script v a) : Bound (stamp (script a)) v a :=
  ⟨proper_stamp _,stamp_plan v a _ hm⟩

theorem follows (w : Fin 32) (hp : Path (start (run k) l w) s) :
    Reach (semantics parser run) k l s (located l s.tr) := by
  induction hp with
  | refl => exact .init ⟨w,rfl⟩
  | @step s t e hp st ih =>
    have hl := (History.path hp).2.2
    have eq : located l t.tr = located l s.tr ++ [⟨l.input,e⟩] := by
      cases st <;> simp [located]
    rw [eq]; exact .step ih ⟨congrArg Launch.input hl.symm,st⟩

theorem reached {events : List Located} (hr : Reach (semantics parser run) k l s events) :
    ∃ w, Path (start (run k) l w) s ∧ events = located l s.tr := by
  induction hr with
  | init h => obtain ⟨w,rfl⟩ := h; exact ⟨w,.refl,rfl⟩
  | @step s tr ev t _ st ih =>
    obtain ⟨w,hp,rfl⟩ := ih
    obtain ⟨i,e⟩ := ev
    obtain ⟨hi,hs⟩ := st
    have hl := (History.path hp).2.2
    refine ⟨w,.step hp hs,?_⟩
    change i = s.launch.input at hi
    rw [hl] at hi; subst i
    change Step s e t at hs
    cases hs <;> simp [located]

theorem Domain.conforms (hd : Domain l) (w : Fin 32) : Conforms l (l.args w) :=
  ⟨⟨hd.1,hd.2.1,hd.2.2.1⟩,rfl,rfl,rfl,hd.2.2.2.1,hd.2.2.2.2.1⟩

theorem extract {events : List Located} (hd : Domain l) (hr : Reach (semantics parser run) k l s events)
    (hm : ∀ a, Fits a → Matches (run k) v a) :
    s.launch = l ∧ events = located l s.tr ∧ ∃ a, Conforms l a ∧ Evidence v a s.tr ∧
      (Clean v → Ranked s.graph) ∧ (Final s → ∀ x, Named v a x → retired s.tr x) := by
  obtain ⟨w,hp,rfl⟩ := reached hr
  obtain ⟨hh,hg,hl⟩ := History.path hp
  have hb := matches_bound (hm _ (hd.conforms w).1)
  refine ⟨hl,rfl,l.args w,hd.conforms w,⟨_,hb,hh⟩,hg.symm ▸ hb.ranked,?_⟩
  intro hf x hx
  apply hf; rw [hg]
  have hn := live_names.mpr hx
  rw [← hb.2,live_erase] at hn
  exact hn.1

def exampleLaunch : Launch := ⟨3,0,0,65536,fun _ _ => 0⟩
theorem accepted : Domain exampleLaunch := by simp [Domain, exampleLaunch]

/-- The descriptor's signed height bound is the only restriction on trip count. -/
theorem admits (n : Nat) (hn : 64*n < 2^31) : ∃ l, Domain l ∧ l.n = n := by
  refine ⟨⟨n,0,4096,2^40,fun _ _ => 0⟩,?_,rfl⟩
  unfold Domain
  dsimp only
  refine ⟨hn, by simp, ?_, by simp, by simp, by simp, ?_, by simp, by simp, .inl ?_⟩ <;> omega

theorem located_conflict (l : Launch) (tr : Trace) (i j : Nat) :
    Conflict (S := semantics parser run) (located l tr) i j ↔
    ∃ (hi : i < tr.length) (hj : j < tr.length), i ≠ j ∧ ∃ c,
      (reads l.input tr[i] c ∨ writes tr[i] c) ∧ (reads l.input tr[j] c ∨ writes tr[j] c) ∧
      (writes tr[i] c ∨ writes tr[j] c) := by
  change (∃ (hi : i < (located l tr).length) (hj : j < (located l tr).length), i ≠ j ∧ ∃ c,
      (reads (located l tr)[i].input (located l tr)[i].event c ∨ writes (located l tr)[i].event c) ∧
      (reads (located l tr)[j].input (located l tr)[j].event c ∨ writes (located l tr)[j].event c) ∧
      (writes (located l tr)[i].event c ∨ writes (located l tr)[j].event c)) ↔ _
  simp only [located,List.length_map,List.getElem_map]

theorem verify (hm : ∀ a, Fits a → Matches (run k) .good a) :
    Verified.Verified k (contract parser run) := by
  have clean : Clean .good := ⟨by decide,by decide⟩
  refine ⟨⟨⟨⟨exampleLaunch,accepted⟩,?_⟩,?_,?_,?_⟩,⟨?_,?_⟩,?_⟩
  · intro l hd
    have h := matches_bound (hm _ (Domain.conforms hd 0).1)
    obtain ⟨s,hp,hf⟩ := Ranked.complete (s := start (run k) l 0) (h.ranked clean)
    exact ⟨s,_,follows 0 hp,hf⟩
  · intro l s tr hd hr
    obtain ⟨hl,ht,a,ha,h,_⟩ := extract hd hr hm
    exact fun bad => bad (h.legal (hl.symm ▸ ha))
  · intro l s tr hd hr i j hc
    obtain ⟨_,rfl,a,ha,h,_⟩ := extract hd hr hm
    change exempt ((located l s.tr).map Located.event) i j ∨ orders ((located l s.tr).map Located.event) i j ∨
      orders ((located l s.tr).map Located.event) j i
    rw [unlocate]
    rw [located_conflict] at hc
    obtain ⟨hi,hj,ne,c,ai,aj,wi|wj⟩ := hc
    · exact ordered h hd ha (List.getElem?_eq_getElem hi) (List.getElem?_eq_getElem hj) ne wi aj
    · exact (ordered h hd ha (List.getElem?_eq_getElem hj) (List.getElem?_eq_getElem hi) ne.symm wj ai).imp
        exempt_symm Or.symm
  · intro l s tr hd hr i hi c hw
    obtain ⟨_,rfl,a,ha,h,_⟩ := extract hd hr hm
    change writes (located l s.tr)[i].event c at hw
    simp only [located,List.length_map,List.getElem_map] at hw hi
    exact confined h hd ha (List.getElem?_eq_getElem hi) hw
  · intro l s tr hd hr nf
    obtain ⟨_,_,_,_,_,rk,_⟩ := extract hd hr hm
    obtain ⟨e,t,st⟩ := (rk clean).progress nf
    exact ⟨⟨s.launch.input,e⟩,t,rfl,st⟩
  · intro l states events hd hr
    obtain ⟨⟨w,h0⟩,steps⟩ := hr
    have h := matches_bound (hm _ (Domain.conforms hd w).1)
    apply Ranked.terminates (s := states) (e := fun n => (events n).event) _ (fun n => (steps n).2)
    rw [h0]; exact h.ranked clean
  · intro l s tr hd hr hf
    obtain ⟨hl,ht,a,ha,h,_,fin⟩ := extract hd hr hm
    have goal := correct (s := s) (a := a) h (hl.symm ▸ ha) (fin hf)
    rw [hl] at goal; exact goal

end Warpdrive.GradeF
