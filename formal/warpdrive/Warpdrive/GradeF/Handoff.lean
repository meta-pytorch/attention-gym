import Warpdrive.GradeF.Evidence

/-! Recover the observed handoffs from instruction histories. This is where the
physical phase matches, the counted warp and the reader's *own* fence matter. -/
namespace Warpdrive.GradeF

variable {a : Args} {tr : Trace} {t u : Nat} {x y : Node} {i j : Nat}

private theorem reader : 32 ≤ readLane.val := by decide
private theorem writer : (leader a).val < 32 := a.leader.isLt

private theorem acquire (h : Evidence .good a tr) (ht : t ≤ u) (hu : u < a.n)
    (hr : retired tr (ld a u)) : PO tr (cw a readLane t) (ld a u) :=
  h.po hr (by intro e; cases e) (.cw readLane t reader (by omega)) rfl rfl rfl
    (by rw [tick_cw reader,tick_ld]; simp [consRank,prodRank]; omega)

theorem Evidence.beatBeforeLoad (h : Evidence .good a tr) (ht : t ≤ u) (hu : u < a.n)
    (k : Fin 4096) (hr : retired tr (ld a u)) : past tr (time tr (ld a u)) (cp a t (some k)) := by
  have hp := acquire h ht hu hr
  have hc := (h.cut (time tr (ld a u)))
  exact (hc.full (hc.cw ⟨hp.2.2.2.1,hp.2.2.2.2.2⟩)).2 k

private theorem reuse (h : Evidence .good a tr) (hu : u < a.n) (hu' : 2 ≤ u)
    {k : Fin 4096} (hw : retired tr (cp a u (some k))) :
    past tr (time tr (cp a u (some k))) (ar a readLane (u-2)) ∧
    Bridge tr (ar a readLane (u-2)) (cp a u none) := by
  have p := h.cut (time tr (cp a u (some k)))
  have issued : past tr (time tr (cp a u (some k))) (cp a u none) :=
    (h.front hw (by intro e; cases e)).prior _ (.inl ⟨by simp [cp],rfl⟩)
  refine ⟨p.acquired (by unfold Clean; decide) hu hu' (p.armed hu issued) _ reader, ⟨_,_,rfl⟩, pw .good a (leader a) u, ?_, ?_⟩
  · refine ⟨empty a (u-2), (u/2+1)%2, rfl, ?_, ?_⟩
    · simp [pw,empty,full]; omega
    · simp [pw,ar]; omega
  · exact h.po issued.1 (by intro e; cases e) (.pw _ _ writer hu (.inl hu')) rfl rfl rfl
      (by rw [tick_pw writer (.inl hu'),tick_cp]; simp)

theorem Evidence.loadBeforeBeat (h : Evidence .good a tr) (ht : t < u) (hu : u < a.n)
    (he : t%2 = u%2) (k : Fin 4096) (hw : retired tr (cp a u (some k))) :
    past tr (time tr (cp a u (some k))) (ld a t) := by
  have hr := (reuse h hu (by omega) hw).1
  exact ((h.cut _).front hr (by intro e; cases e)).po (.ld t (by omega)) rfl rfl rfl
    (by simp [consRank,prodRank]; omega)

theorem Evidence.loadOrder (h : Evidence .good a tr) (ht : t < a.n) (hu : u < a.n)
    (he : t%2 = u%2) (k : Fin 4096) (hw : retired tr (cp a t (some k))) (hr : retired tr (ld a u)) :
    Ordered tr i j (cp a t (some k)) (ld a u) ∨ Ordered tr j i (ld a u) (cp a t (some k)) := by
  by_cases le : t ≤ u
  · exact .inl (.forward (cw a readLane t) (by simp [cp]) rfl ⟨_,_,rfl,rfl,rfl⟩ (acquire h le hu hr))
  obtain ⟨ha,hb⟩ := reuse h ht (by omega) hw
  have p := h.po ha.1 (by intro e; cases e) (.fx readLane u reader hu (by decide)) rfl rfl rfl
    (by simp [consRank,prodRank]; omega)
  exact .inr (.reverse _ _ (by simp [cp]) rfl
    (h.po p.2.2.2.1 (by intro e; cases e) (.ld u hu) rfl rfl rfl (by simp)) p hb)

theorem Evidence.refillOrder (h : Evidence .good a tr) (ht : t < u) (hu : u < a.n)
    (he : t%2 = u%2) (k : Fin 4096) (hw : retired tr (cp a u (some k))) :
    Ordered tr i j (cp a t (some k)) (cp a u (some k)) := by
  obtain ⟨ha,hb⟩ := reuse h hu (by omega) hw
  have p := h.po ha.1 (by intro e; cases e) (.cw readLane t reader (by omega)) rfl rfl rfl
    (by rw [tick_cw reader, tick_ar]; simp [consRank,prodRank]; omega)
  exact .async (cw a readLane t) _ (by simp [cp]) (by simp [cp]) ⟨_,_,rfl,rfl,rfl⟩ p hb

end Warpdrive.GradeF
