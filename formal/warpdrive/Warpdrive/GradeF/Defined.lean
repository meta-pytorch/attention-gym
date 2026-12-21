import Warpdrive.GradeF.Prefix

/-! Operational safety of the baseline. A subsequent phase cannot complete until
all lanes waiting on the current phase have observed it, even at a failed poll. -/
namespace Warpdrive.GradeF

variable {a : Args} {d : Done} {x : Node} {t : Nat} {i : Thread}

private theorem initialized (p : Prefix .good a d) (h : Front .good a d x)
    (hb : x.beat = none) (hr : 6 < tick .good a x) (t : Nat) :
    Init d (full a t) 1 ∧ Init d (empty a t) 32 := by
  let j : Thread := ⟨t % 2, by omega⟩
  have hj : j.val < 2 := Nat.mod_lt _ (by decide)
  have hjn : d (join j) := h.group (.join x.tid) rfl rfl hb hr ⟨rfl, rfl, rfl, .inl rfl⟩
  have f := p.front hjn (by intro e; cases e)
  have he : full a j.val = full a t := by simp [j, full]
  refine ⟨⟨j, ?_⟩, ⟨j, ?_⟩⟩
  · simpa only [fi, he] using f.po (.fi j hj) rfl rfl rfl (by simp)
  · simpa only [ei, empty, he] using f.po (.ei j hj) rfl rfl rfl (by simp)

private theorem armInfo (p : Prefix .good a d)
    (hx : d ⟨i, .arm (full a t) 8192, t/2, none⟩) : i = leader a ∧ t < a.n := by
  have hn := p.name hx (by intro e; cases e)
  generalize he : (⟨i, .arm (full a t) 8192, t/2, none⟩ : Node) = z at hn
  cases hn <;> simp [sh, fi, ei, pub, join, pw, el, arm, cp, cw, ld, st, fx, ar] at he
  case arm s hs =>
    unfold full at he
    exact ⟨he.1, by omega⟩

private theorem copyUnique (p : Prefix .good a d) {dst u y : Nat}
    (hx : d ⟨leader a, .copy dst (full a t) u y, t/2, none⟩) : d (cp a t none) := by
  have hn := p.name hx (by intro e; cases e)
  generalize he : (⟨leader a, .copy dst (full a t) u y, t/2, none⟩ : Node) = z at hn
  cases hn <;> simp [sh, fi, ei, pub, join, pw, el, arm, cp, cw, ld, st, fx, ar] at he
  case cp s b hs =>
    obtain ⟨⟨rfl,he,rfl,rfl⟩,hq,_⟩ := he
    unfold full at he
    have : s = t := by omega
    subst s
    exact hx

private theorem arrivalLane (p : Prefix .good a d) (hx : d (ar a i t)) : 32 ≤ i.val := by
  have hn := p.name hx (by intro e; cases e)
  generalize he : ar a i t = z at hn
  cases hn <;> simp [sh, fi, ei, pub, join, pw, el, arm, cp, cw, ld, st, fx, ar] at he
  case ar j s hj hs => obtain ⟨rfl, _⟩ := he; exact hj

private theorem producersWaited (p : Prefix .good a d) (ht : 2 ≤ t)
    (hc : Complete d (full a t) (t/2)) (hi : i.val < 32) : d (pw .good a i t) := by
  have ha := (p.full hc).1
  exact (p.front ha (by intro e; cases e)).producer (armInfo p ha).2 ht p i hi

private theorem previousFull (p : Prefix .good a d) (h : Front .good a d (arm a t))
    (ht : t < a.n) (ht2 : 2 ≤ t) (hi : 32 ≤ i.val) : d (cw a i (t-2)) := by
  have hw := h.producer ht ht2 p (leader a) a.leader.isLt
  have ha := p.empty (p.pw ⟨by decide, by decide⟩ ht2 hw) i hi
  exact (p.front ha (by intro e; cases e)).consumer hi (by omega)

private theorem producerWindow (p : Prefix .good a d) (h : Front .good a d (pw .good a i t))
    (hn : ¬ d (pw .good a i t)) (hi : i.val < 32) (ht : t < a.n) (ht2 : 2 ≤ t) :
    Window d (empty a t) (t/2-1) ((t/2+1)%2) := by
  refine ⟨by omega, ?_, ?_⟩
  · by_cases h4 : 4 ≤ t
    · right
      have hw := h.po (.pw i (t-2) hi (by omega) (.inl (by omega))) rfl rfl rfl
        (by rw [tick_pw hi (.inl (by omega)), tick_pw hi (.inl ht2)]; unfold prodRank; omega)
      have hc := p.pw ⟨by decide, by decide⟩ (by omega) hw
      rwa [show empty a (t-2-2) = empty a t by unfold empty full; omega,
        show (t-2-2)/2 = t/2-1-1 by omega] at hc
    · left; omega
  · rw [show t/2-1+1 = t/2 by omega]
    intro hc
    have ha := p.empty hc readLane (by decide)
    have hw := (p.front ha (by intro e; cases e)).consumer (by decide) ht
    exact hn (producersWaited p ht2 (p.cw hw) hi)

private theorem consumerWindow (p : Prefix .good a d) (h : Front .good a d (cw a i t))
    (hn : ¬ d (cw a i t)) (hi : 32 ≤ i.val) (ht : t < a.n) :
    Window d (full a t) (t/2) (t/2%2) := by
  refine ⟨rfl, ?_, ?_⟩
  · by_cases ht2 : 2 ≤ t
    · right
      have hw := h.po (.cw i (t-2) hi (by omega)) rfl rfl rfl
        (by rw [tick_cw hi, tick_cw hi]; simp [consRank, prodRank]; omega)
      have hc := p.cw hw
      rwa [show full a (t-2) = full a t by unfold full; omega,
        show (t-2)/2 = t/2-1 by omega] at hc
    · left; omega
  · intro hc
    rw [← show full a (t+2) = full a t by unfold full; omega,
      ← show (t+2)/2 = t/2+1 by omega] at hc
    have ha := (p.full hc).1
    have hw := previousFull p (p.front ha (by intro e; cases e)) (armInfo p ha).2 (by omega) hi
    exact hn (by simpa using hw)

private theorem armSignal (p : Prefix .good a d) (h : Front .good a d (arm a t))
    (hn : ¬ d (arm a t)) (ht : t < a.n) : CanSignal d (full a t) (t/2) := by
  refine ⟨?_, fun hc => hn (p.full hc).1⟩
  by_cases ht2 : 2 ≤ t
  · right
    refine ⟨readLane, ?_⟩
    have hw := previousFull p h ht ht2 (i := readLane) (by decide)
    simpa only [cw, show full a (t-2) = full a t by unfold full; omega,
      show (t-2)/2 = t/2-1 by omega] using hw
  · left; omega

private theorem arrivalSignal (p : Prefix .good a d) (h : Front .good a d (ar a i t))
    (hn : ¬ d (ar a i t)) (hi : 32 ≤ i.val) (ht : t < a.n) : CanSignal d (empty a t) (t/2) := by
  refine ⟨?_, fun hc => hn (p.empty hc i hi)⟩
  by_cases ht2 : 2 ≤ t
  · right
    refine ⟨leader a, ?_⟩
    have hw := producersWaited p ht2 (p.cw (h.consumer hi ht)) (i := leader a) a.leader.isLt
    simpa only [pw, show (t/2+1)%2 = (t/2-1)%2 by omega, if_neg (by decide : Variant.good ≠ .noFlip),
      if_neg (by decide : Variant.good ≠ .noGuard)] using hw
  · left; omega

theorem valid_good {a : Args} {l : Launch} {d : Done} {x : Node} (hd : Conforms l a)
    (p : Prefix .good a d) (h : Front .good a d x) (hn : ¬ d x) : Valid l d x := by
  obtain ⟨_, hlen, hbase, hout, halign, hoalign⟩ := hd
  have hx := h.name
  cases hx with
  | fi i hi =>
    refine ⟨?_, ?_, ?_, .inl rfl, ?_⟩
    · unfold full; omega
    · unfold full; omega
    · unfold full; omega
    · rintro ⟨m, hm⟩
      rcases p.init hm with ⟨j, hj, he, _, hf⟩ | ⟨_, _, he, _⟩
      · have : j = i := by apply Fin.ext; unfold full at he; omega
        exact hn (this ▸ hf)
      · unfold empty full at he; omega
  | ei i hi =>
    refine ⟨?_, ?_, ?_, .inr rfl, ?_⟩
    · unfold empty full; omega
    · unfold empty full; omega
    · unfold empty full; omega
    · rintro ⟨m, hm⟩
      rcases p.init hm with ⟨_, _, he, _⟩ | ⟨j, hj, he, _, hf⟩
      · unfold empty full at he; omega
      · have : j = i := by apply Fin.ext; unfold empty full at he; omega
        exact hn (this ▸ hf)
  | pw i t hi ht hg =>
    have ht2 := hg.resolve_right (by decide)
    have init := initialized p h rfl (by rw [tick_pw hi hg]; unfold prodRank; omega) t
    exact ⟨⟨32, init.2⟩, producerWindow p h hn hi ht ht2⟩
  | arm t ht =>
    have init := initialized p h rfl (by simp [prodRank]; omega) t
    refine ⟨init.1, rfl, armSignal p h hn ht, ?_⟩
    rintro ⟨i, hx⟩
    have he := (armInfo p (t := t) hx).1
    subst i
    exact hn hx
  | cp t b ht =>
    have ha : d (arm a t) := by
      cases b with
      | none => exact h.po (.arm t ht) rfl rfl rfl (by simp)
      | some k => exact p.armed ht (h.prior _ (.inl ⟨by simp [cp], rfl⟩))
    refine ⟨ha, ?_, ?_, ?_, rfl, ?_, ?_, ?_⟩
    · unfold dest; omega
    · unfold dest; omega
    · unfold dest; omega
    · omega
    · omega
    · intro hb
      change b = none at hb
      subst b
      rintro ⟨dst, u, y, hx⟩
      exact hn (copyUnique p hx)
  | cw i t hi ht =>
    have init := initialized p h rfl (by rw [tick_cw hi]; simp [consRank, prodRank]; omega) t
    exact ⟨⟨1, init.1⟩, consumerWindow p h hn hi ht⟩
  | ld t ht => simp only [Valid, ld, dest]; exact ⟨by omega, by omega, by omega⟩
  | st t ht => simp only [Valid, st]; exact ⟨by omega, by omega, by omega⟩
  | ar i t hi ht =>
    have init := initialized p h rfl (by simp [consRank, prodRank]) t
    refine ⟨init.2, rfl, arrivalSignal p h hn hi ht, ?_⟩
    intro j hj
    have := arrivalLane p (i := j) (t := t) hj
    change j.val / 32 = i.val / 32
    omega
  | _ => exact True.intro

end Warpdrive.GradeF
