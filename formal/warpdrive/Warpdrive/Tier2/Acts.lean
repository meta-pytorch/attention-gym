import Warpdrive.Tier2.Signals

/-! # What `Plan.perform` accepts keeps `Core`, and every covered access has its Tier 1 use -/
namespace Warpdrive.Tier2
open FencePolicy (Side)

def Act.accesses : Act → Cell → Prop
  | .load a n, .smem x | .store a n, .smem x | .cp a n, .smem x | .copy a n _, .smem x | .bulkStore a n, .smem x => within a n x
  | .init w, .smem x => within w 8 x
  | .mma a na b nb, .smem x => within a na x ∨ within b nb x
  | .mma .., .tmem | .tmemLoad, .tmem | .tmemStore, .tmem => True
  | _, _ => False

def Plan.Touches (C : Plan) (a : Act) : Prop := ∃ c, C.profile.cover.has c ∧ a.accesses c

/-- Every covered access is a use in the Tier 1 trace. -/
def Covers (C : Plan) (tr : List Event) (cs : Cert.State) (pos : Nat → Nat) : Prop :=
  ∀ {i t : Nat} {a : Act}, tr[i]? = some (.step t a) → C.Touches a → ∃ x ∈ cs.tr, pos x.time = i ∧ ∃ s e, x.act = .use s e

variable {C : Plan} {l : Launch} {T : Nat} {tr : List Event} {word word' : Nat → Word} {fl : List Flight} {gh gh' : Nat → Ghost}
  {cs cs' : Cert.State} {pos pos' : Nat → Nat} {R : Ring}

theorem Covers.step (V : Covers C tr cs pos) (ex : Ext cs pos cs' pos') {t a}
    (h : C.Touches a → ∃ x ∈ cs'.tr, pos' x.time = tr.length ∧ ∃ s e, x.act = .use s e) :
    Covers C (tr ++ [.step t a]) cs' pos' := by
  intro i t' a' g tc
  rcases at_snoc.mp g with g | ⟨rfl, q⟩
  · obtain ⟨x, xm, xp, u⟩ := V g tc
    exact ⟨x, ex.1 xm, (ex.2 x xm).trans xp, u⟩
  · cases q; exact h tc

theorem Covers.land (V : Covers C tr cs pos) {i t a g} : Covers C (tr ++ [.land i t a g]) cs pos := by
  intro i' t' a' g' tc
  rcases at_snoc.mp g' with g' | ⟨-, g'⟩
  · exact V g' tc
  · cases g'

theorem apart_misses {a n x : Nat} (h : C.apart a n = true) (w : within a n x) : ¬ C.profile.cover.has (.smem x) := by
  rintro ⟨r, m, h1, h2⟩
  obtain ⟨b, bm, rfl⟩ := List.mem_map.mp m
  unfold Plan.apart at h; rw [List.all_eq_true] at h
  have := h b bm
  simp only [Bool.or_eq_true, decide_eq_true_eq] at this
  unfold within at w
  dsimp only at h1 h2
  omega

/-! ## The cases of `perform` -/

/-- What lane `t` of the crew `s` does to the channel. -/
inductive Plan.Acts (C : Plan) (t : Nat) (s : Side) (g : Ghost) : Act → Ghost → Prop where
  | fence {a f c} : a.completion = some f → seek (.fence f) g.cont = some c → C.Acts t s g a { g with cont := c }
  | use {a e g1 g'} : a.word = none → e ≠ fill → C.lease s g = .ok g1 → g1.use s e = .ok g' →
      a.Fresh g1.copied → C.Does t s e (C.slot g1) a → C.Acts t s g a { g' with copied := a.record g'.copied }
  | copy {bs b g1 g'} : C.mech s t = .tma → g.held = true → g.todo = some bs → b ∈ bs → g.use s fill = .ok g1 →
      (if bs.erase b = [] then C.close s g1 else .ok { g1 with todo := some (bs.erase b) }) = .ok g' →
      C.Acts t s g (.copy (b.at (C.slot g)) b.bytes (C.word s (C.slot g))) g'
  | commit {a g'} : Delayed (C.mech s t) (C.word s (C.slot g)) a → g.held = true → C.close s g = .ok g' → C.Acts t s g a g'

theorem free_ne {w : Nat} (h : C.free w = true) (s : Side) (i : Nat) (hi : i < C.depth) : w ≠ C.word s i := by
  rintro rfl; rw [not_free hi] at h; cases h

theorem perform_cases {t sd g g' a} (h : C.perform t sd g a = .ok g') :
    (g' = g ∧ ¬ C.Touches a ∧ (∀ w c, a ≠ .pass w c) ∧ ∀ w, a.word = some w → C.free w = true) ∨
      ∃ s, sd = some s ∧ C.Acts t s g a g' := by
  have no_tmem : C.tmem = false → ¬ C.profile.cover.has .tmem := fun h => by simp [Cover.has, Plan.profile, h]
  cases a with
  | quiet | init | pass | arrive | expect | rally | disperse => cases h
  | fence | group | drain =>
    simp only [Plan.perform] at h
    split at h
    · split at h <;> cases h
      · exact .inr ⟨_, rfl, .fence ‹_› ‹_›⟩
      · exact .inl ⟨rfl, by rintro ⟨c, -, h⟩; cases c <;> exact h, by simp, by simp [Act.word]⟩
    · cases h; exact .inl ⟨rfl, by rintro ⟨c, -, h⟩; cases c <;> exact h, by simp, by simp [Act.word]⟩
  | cp x n =>
    simp only [Plan.perform, bind, Except.bind, pure, Except.pure] at h
    split at h; · cases h
    split at h
    · cases h
      refine .inl ⟨rfl, ?_, by simp, by simp [Act.word]⟩
      rintro ⟨c, hc, h⟩; cases c
      · exact apart_misses ‹_› h hc
      · exact h
    split at h
    · split at h; · cases h
      rename_i m
      split at h; · cases h
      rename_i g1 ls
      split at h; · cases h
      rename_i i
      split at h; · cases h
      rename_i o
      split at h; · cases h
      rename_i fr
      split at h <;> cases h
      rename_i g2 us
      simp only [bne_iff_ne, ne_eq, Decidable.not_not, Bool.not_eq_true', Bool.not_eq_false,
        List.all_eq_true, Bool.or_eq_true, decide_eq_true_eq] at m i o fr
      have eq : g2.copied = g1.copied := by unfold Ghost.use Ghost.run at us; split at us <;> cases us; rfl
      rw [← eq]
      exact .inr ⟨_, rfl, .use rfl (by simp [fill]) ls us (by rintro _ _ ⟨⟩; exact fr) ⟨rfl, m, i, rfl, o⟩⟩
    · cases h
  | store x n =>
    simp only [Plan.perform] at h
    split at h; · cases h
    split at h
    · cases h
      refine .inl ⟨rfl, ?_, by simp, by simp [Act.word]⟩
      rintro ⟨c, hc, h⟩; cases c
      · exact apart_misses ‹_› h hc
      · exact h
    split at h
    · split at h; · cases h
      rename_i m
      cases e : C.lease .producer g with
      | error => rw [e] at h; cases h
      | ok g1 =>
      rw [e] at h
      dsimp only [bind, Except.bind] at h
      split at h; · cases h
      rename_i i
      split at h; · cases h
      rename_i o
      simp only [bne_iff_ne, ne_eq, Decidable.not_not, Bool.not_eq_true', Bool.not_eq_false] at m i o
      exact .inr ⟨_, rfl, .use rfl (by simp [fill]) e h (by rintro _ _ ⟨⟩) ⟨rfl, m, i, rfl, o⟩⟩
    · cases h
  | load x n =>
    simp only [Plan.perform] at h
    split at h; · cases h
    split at h
    · cases h
      refine .inl ⟨rfl, ?_, by simp, by simp [Act.word]⟩
      rintro ⟨c, hc, h⟩; cases c
      · exact apart_misses ‹_› h hc
      · exact h
    split at h; · cases h
    · cases h
    rename_i s np
    split at h; · cases h
    rename_i m
    split at h; · cases h
    rename_i hd
    split at h; · cases h
    rename_i i
    simp only [bne_iff_ne, ne_eq, Decidable.not_not, Bool.not_eq_true', Bool.not_eq_false] at m hd i
    have sc : s = .consumer := by cases s; exact absurd rfl np; rfl
    exact .inr ⟨_, rfl, .use rfl (by simp [fill]) (by simp [Plan.lease, hd]) h (by rintro _ _ ⟨⟩) ⟨rfl, m, i, sc⟩⟩
  | tmemStore =>
    simp only [Plan.perform] at h
    split at h
    · rename_i t; cases h
      refine .inl ⟨rfl, ?_, by simp, by simp [Act.word]⟩
      rintro ⟨c, hc, h⟩; cases c
      · exact h
      · exact no_tmem (by simpa using t) hc
    · cases h
  | bulkStore x n =>
    simp only [Plan.perform] at h
    split at h; · cases h
    split at h
    · cases h
      refine .inl ⟨rfl, ?_, by simp, by simp [Act.word]⟩
      rintro ⟨c, hc, h⟩; cases c
      · exact apart_misses ‹_› h hc
      · exact h
    split at h; · cases h
    · cases h
    rename_i s np
    split at h; · cases h
    rename_i m
    split at h; · cases h
    rename_i hd
    split at h; · cases h
    rename_i i
    simp only [bne_iff_ne, ne_eq, Decidable.not_not, Bool.not_eq_true', Bool.not_eq_false] at m hd i
    have sc : s = .consumer := by cases s; exact absurd rfl np; rfl
    exact .inr ⟨_, rfl, .use rfl (by simp [fill]) (by simp [Plan.lease, hd]) h (by rintro _ _ ⟨⟩) ⟨rfl, m, i, sc⟩⟩
  | tmemLoad =>
    simp only [Plan.perform] at h
    split at h
    · rename_i t; cases h
      refine .inl ⟨rfl, ?_, by simp, by simp [Act.word]⟩
      rintro ⟨c, hc, h⟩; cases c
      · exact h
      · exact no_tmem (by simpa using t) hc
    rename_i t
    split at h; · cases h
    split at h; · cases h
    rename_i m
    split at h; · cases h
    rename_i hd
    simp only [bne_iff_ne, ne_eq, Decidable.not_not, Bool.not_eq_true', Bool.not_eq_false] at m hd t
    exact .inr ⟨_, rfl, .use rfl (by simp [fill]) (by simp [Plan.lease, hd]) h (by rintro _ _ ⟨⟩) ⟨rfl, m, t⟩⟩
  | mma x nx y ny =>
    simp only [Plan.perform] at h
    split at h; · cases h
    split at h
    · rename_i q; cases h
      simp only [Bool.and_eq_true, Bool.not_eq_true'] at q
      refine .inl ⟨rfl, ?_, by simp, by simp [Act.word]⟩
      rintro ⟨c, hc, h⟩; cases c
      · rcases h with h | h
        · exact apart_misses q.1.2 h hc
        · exact apart_misses q.2 h hc
      · exact no_tmem q.1.1 hc
    split at h; · cases h
    rename_i s
    split at h; · cases h
    rename_i m
    simp only [bne_iff_ne, ne_eq, Decidable.not_not] at m
    cases e : C.lease s g with
    | error => rw [e] at h; cases h
    | ok g1 =>
    rw [e] at h
    dsimp only [bind, Except.bind] at h
    split at h
    · exact .inr ⟨_, rfl, .use rfl (by simp [fill]) e h (by rintro _ _ ⟨⟩) ⟨m, .inl ⟨‹_›, rfl⟩⟩⟩
    · rename_i t
      split at h; · cases h
      rename_i q
      simp only [Bool.not_eq_true', Bool.not_eq_false, Bool.and_eq_true, Bool.or_eq_true] at q
      exact .inr ⟨_, rfl, .use rfl (by simp [fill]) e h (by rintro _ _ ⟨⟩) ⟨m, .inr ⟨eq_false_of_ne_true t, rfl, q.1, q.2⟩⟩⟩
  | copy x n w =>
    simp only [Plan.perform] at h
    split at h; · cases h
    split at h
    · rename_i f
      split at h <;> cases h
      refine .inl ⟨rfl, ?_, by simp, fun w e => Option.some.inj e ▸ f⟩
      rintro ⟨c, hc, h⟩; cases c
      · exact apart_misses ‹_› h hc
      · exact h
    split at h; · cases h
    rename_i s
    split at h; · cases h
    rename_i bs td
    split at h; · cases h
    rename_i m
    split at h; · cases h
    rename_i hd
    split at h; · cases h
    rename_i hw
    split at h; · cases h
    rename_i b fb
    simp only [bne_iff_ne, ne_eq, Decidable.not_not, Bool.not_eq_true', Bool.not_eq_false] at m hd hw
    have fs := List.find?_some fb
    simp only [Bool.and_eq_true, beq_iff_eq] at fs
    obtain ⟨rfl, rfl⟩ := fs
    subst hw
    cases e : g.use s fill with
    | error => rw [e] at h; cases h
    | ok g1 =>
    rw [e] at h
    exact .inr ⟨_, rfl, .copy m hd td (List.mem_of_find?_eq_some fb) e h⟩
  | commit w =>
    simp only [Plan.perform] at h
    split at h
    · rename_i f; cases h
      refine .inl ⟨rfl, ?_, by simp, fun w e => Option.some.inj e ▸ f⟩
      rintro ⟨c, -, h⟩; cases c <;> exact h
    split at h; · cases h
    split at h; · cases h
    rename_i m
    split at h; · cases h
    rename_i hd
    split at h; · cases h
    rename_i hw
    simp only [bne_iff_ne, ne_eq, Decidable.not_not, Bool.not_eq_true', Bool.not_eq_false] at m hd hw
    subst hw
    exact .inr ⟨_, rfl, .commit (.inl ⟨m,rfl⟩) hd h⟩

  | cpArrive w =>
    simp only [Plan.perform] at h
    split at h
    · rename_i f; cases h
      refine .inl ⟨rfl, ?_, by simp, fun w e => Option.some.inj e ▸ f⟩
      rintro ⟨c, -, h⟩; cases c <;> exact h
    split at h; · cases h
    split at h; · cases h
    rename_i m
    split at h; · cases h
    rename_i hd
    split at h; · cases h
    rename_i hw
    simp only [bne_iff_ne, ne_eq, Decidable.not_not, Bool.not_eq_true', Bool.not_eq_false] at m hd hw
    subst hw
    exact .inr ⟨_, rfl, .commit (.inr ⟨m,rfl⟩) hd h⟩

/-! ## What is owed -/

theorem run_due {g g' : Ghost} {o m} (h : g.run o m = .ok g') : g'.due = g.due := by
  unfold Ghost.run at h; split at h <;> cases h; rfl

theorem take_due {s g g'} (h : C.take s g = .ok g') : g'.due = g.due := by
  unfold Plan.take at h
  simp only [bind, Except.bind, pure, Except.pure] at h
  split at h; · cases h
  split at h; · cases h
  split at h; · cases h
  split at h; · cases h
  rename_i e
  cases h
  have d := run_due e
  exact d

theorem lease_due {s g g'} (h : C.lease s g = .ok g') : g'.due = g.due := by
  unfold Plan.lease at h
  split at h
  · cases h; rfl
  split at h
  · exact take_due h
  · cases h

theorem perform_due {t sd g g' a} (h : C.perform t sd g a = .ok g') : g'.due = g.due := by
  rcases perform_cases h with ⟨rfl, -⟩ | ⟨s, -, h⟩
  · rfl
  cases h with
  | fence => rfl
  | use _ _ ls us => exact (run_due us).trans (lease_due ls)
  | copy _ _ _ _ us fin =>
    split at fin
    · exact (close_due fin).trans (run_due us)
    · cases fin; have d := run_due us; exact d
  | commit _ _ cl => exact close_due cl

/-! ## Preservation -/

theorem setg_id {t : Nat} : setg gh t (gh t) = gh := by funext u; unfold setg; split <;> simp [*]

/-- The held stage, or a first-lap one. -/
theorem Core.lease (B : Core C l tr word fl gh cs pos R) (F : C.Fit l T) {s t p a g} (m : t ∈ C.lanes l s)
    (len : tr.length = p + 1)
    (last : tr[p]? = some (.step t a)) (h : C.lease s (gh t) = .ok g) :
    g.held = true ∧ ∃ cs' pos' R', Core C l tr word fl (setg gh t g) cs' pos' R' ∧ Keeps C cs pos R cs' pos' R' := by
  unfold Plan.lease at h
  split at h
  · rename_i hd; cases h
    exact ⟨hd, cs, pos, R, by rw [setg_id]; exact B, .refl⟩
  split at h
  · rename_i q
    simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at q
    obtain ⟨rfl, lt⟩ := q
    have tk : R.taken .producer t < C.depth := by
      rcases (B.ties _ t m).near with ⟨e, -⟩ | ⟨h, -⟩ <;> omega
    have z : R.taken .producer t / C.depth = 0 := Nat.div_eq_of_lt tk
    obtain ⟨hd, -, cs', pos', R', B', ex, -⟩ := B.take F m len last h (by simp only [z, ahead]; omega)
      (fun h => by simp only [z, ahead] at h; omega)
    exact ⟨hd, cs', pos', R', B', ex⟩
  · cases h

/-- What a lane does by an accepted act. -/
theorem Core.perform (B : Core C l tr word fl gh cs pos R) (F : C.Fit l T) (V : Covers C tr cs pos) {t a g}
    (h : C.perform t (C.side t (l.lead t)) (gh t) a = .ok g) :
    ∃ cs' pos' R', Core C l (tr ++ [.step t a]) word (if a.async then fl ++ [⟨tr.length, t, a⟩] else fl)
    (setg gh t g) cs' pos' R' ∧
      Covers C (tr ++ [.step t a]) cs' pos' ∧ Grown C cs pos R cs' pos' R' (tr.length + 1) := by
  have len : (tr ++ [Event.step t a]).length = tr.length + 1 := by simp
  have last : (tr ++ [Event.step t a])[tr.length]? = some (.step t a) := by simp
  rcases perform_cases h with ⟨rfl, nt, np, nw⟩ | ⟨s, sd, h⟩
  · obtain ⟨R', B', sh⟩ := B.event F t a (fun s i hi e => free_ne (nw _ e) s i hi rfl) (fun w c e => absurd e (np w c))
      (fun _ _ _ => ⟨rfl, rfl, rfl⟩) (fun _ _ _ => rfl)
    exact ⟨cs, pos, R', by rw [setg_id]; exact B', V.step .refl fun h => absurd h nt, .refl,
      fun _ _ _ => by rw [sh], fun _ _ h _ _ => h, .inl .refl⟩
  have m := F.side.mpr sd
  cases h with
  | @fence _ f c cp sk =>
    obtain ⟨R', B', sh⟩ := B.event F t a (by cases a <;> cases cp <;> simp [Act.word]) (by rintro w c rfl; cases cp)
      (fun _ _ _ => ⟨rfl, rfl, rfl⟩) (fun _ _ _ => rfl)
    obtain ⟨cs', pos', B'', ex⟩ := B'.fence F m len last cp sk
    refine ⟨cs', pos', R', B'', V.step ex.ext ?_, ex.ext, fun s u h => by rw [ex.shut s u h, sh], ex.closes, len ▸ ex.groups⟩
    rintro ⟨c, -, h⟩; cases a <;> cases cp <;> cases c <;> exact h.elim
  | @use _ e g1 g2 nw nf ls us fresh dz =>
    obtain ⟨R', B', sh⟩ := B.event F t a (by simp [nw]) (by rintro w c rfl; exact dz.elim) (fun _ _ _ => ⟨rfl, rfl, rfl⟩)
      (fun _ _ _ => rfl)
    obtain ⟨hd, c1, p1, R1, B1, ex1⟩ := B'.lease F m len last ls
    have eq : g2.copied = g1.copied := by unfold Ghost.use Ghost.run at us; split at us <;> cases us; rfl
    obtain ⟨-, c2, p2, B2, ex2, u⟩ := B1.use F m len last (g := g2) (e := e) (by rw [setg_self]; exact hd)
      (by rw [setg_self]; exact us) nf (by rw [setg_self]; exact fresh) (by rw [setg_self]; exact dz)
    rw [setg_setg, setg_self, ← eq] at B2
    exact ⟨c2, p2, R1, B2, V.step (ex1.trans ex2).ext fun _ => u, (ex1.trans ex2).ext,
      fun s u h => by rw [(ex1.trans ex2).shut s u h, sh], (ex1.trans ex2).closes, .inl (ex1.trans ex2).calm⟩
  | copy mech hd td bm us fin =>
    obtain ⟨c1, p1, R1, B1, ex, u⟩ := B.copy F m mech hd td bm us fin
    exact ⟨c1, p1, R1, B1, V.step ex.ext fun _ => u, ex.grown⟩
  | commit mech hd cl =>
    obtain ⟨c1, p1, R1, B1, ex⟩ := B.commit F m mech hd cl
    have as : a.async = true := by rcases mech with ⟨-,rfl⟩ | ⟨-,rfl⟩ <;> rfl
    rw [if_pos as]
    refine ⟨c1, p1, R1, B1, V.step ex.ext ?_, ex.grown⟩
    rintro ⟨c, -, h⟩; rcases mech with ⟨-,rfl⟩ | ⟨-,rfl⟩ <;> cases c <;> exact h.elim

end Warpdrive.Tier2
