import Warpdrive.Tier2.Groups

/-! # Tier 1 order becomes PTX order -/
namespace Warpdrive.Tier2
open FencePolicy (Side)
open Cert (Effect)

variable {C : Plan} {l : Launch} {T : Nat} {tr : List Event} {word : Nat → Word} {fl : List Flight} {gh : Nat → Ghost}
  {cs : Cert.State} {pos : Nat → Nat} {R : Ring}

/-- `x` is a signal an engine delivers. -/
def Late (C : Plan) (x : Cert.Event) : Prop := ∃ s, x.act = .close s ∧ C.view.chan.signals s x.who.role (·.async) = true

/-- Where a Tier 1 event sits in the happens-before graph of the PTX trace. -/
def Img (C : Plan) (tr : List Event) (pos : Nat → Nat) (R : Ring) (x : Cert.Event) : Node → Prop
  | .at j => (x.async = false ∧ ¬ Late C x ∧ j = pos x.time) ∨
      (x.async = true ∧ ∃ t a g, tr[j]? = some (.land (pos x.time) t a g))
  | .phase w g => ∃ s, x.act = .close s ∧ C.view.chan.signals s x.who.role (·.async) = true ∧ w = C.word s (x.epoch % C.depth) ∧ g = x.epoch / C.depth ∧
      g < (R.word s (x.epoch % C.depth)).phase

theorem late_iff {x : Cert.Event} : C.view.chan.asyncSignal x = true ↔ Late C x := by
  unfold Cert.Chan.asyncSignal Late
  split
  · rename_i s e; simp [e]
  · rename_i ne; simp; exact fun s h => False.elim (ne s h)

/-- An engine's effect whose phase completed has landed. -/
theorem Core.landing (B : Core C l tr word fl gh cs pos R) (F : C.Fit l T) {x s} (m : x ∈ cs.tr) (sd : C.Sends s x)
    (done : x.epoch / C.depth < (R.word s (x.epoch % C.depth)).phase) :
    ∃ t ∈ C.lanes l s, ∃ (a : Act) (j : Nat), x.who = C.part s t ∧ tr[pos x.time]? = some (.step t a) ∧
    a.word = some (C.word s (x.epoch % C.depth)) ∧
      tr[j]? = some (.land (pos x.time) t a (x.epoch / C.depth)) := by
  obtain ⟨t, tm, w, a, g, aw, as⟩ := (B.ledger.shows x m).sends F sd
  rcases B.log.all g as with f | ⟨j, g', h⟩
  · have := B.ledger.flying x m s sd _ f rfl
    omega
  · have := B.ledger.label x m s sd h; subst this
    exact ⟨t, tm, a, j, w, g, aw, h⟩

theorem Core.same_lane (_ : Core C l tr word fl gh cs pos R) (F : C.Fit l T) {s s' t t'} (m : t ∈ C.lanes l s)
    (m' : t' ∈ C.lanes l s')
    (h : C.part s t = C.part s' t') : s' = s ∧ t' = t := by
  apply Classical.byContradiction; intro ne
  exact (F.part_ne m m' ne).2.1 h.symm

theorem hb_mem {P V g es} {e f : Cert.Event} (h : Cert.HB P V g es e f) : e ∈ es := by
  induction h with
  | po a _ _ _ _ => exact a
  | sync a _ _ => exact a
  | trans _ _ _ ih _ => exact ih

/-- **Transfer.** Each step of Tier 1 order is an order of the PTX trace. -/
theorem Core.transfer (B : Core C l tr word fl gh cs pos R) (F : C.Fit l T) (D : Drains C l tr cs pos) {g : Bool} {e f : Cert.Event}
    (h : Cert.HB C.policy C.view g cs.tr e f) : ∀ y, Img C tr pos R f y →
    ∃ x, Img C tr pos R e x ∧ (x = y ∨ HB C.policy tr x y) := by
  induction h with
  | @po e f em fm who lt fo =>
    intro y hy
    have she := B.ledger.shows e em; have shf := B.ledger.shows f fm
    have le := B.ledger.mono (Nat.le_of_lt lt) (B.ledger.time f fm)
    obtain ⟨s, t, m, w, a, ga, ma⟩ := id she
    obtain ⟨s', t', m', w', a', ga', ma'⟩ := id shf
    obtain ⟨rfl, rfl⟩ := B.same_lane F m m' (by rw [← w, ← w', who])
    rcases fo with ⟨as, ns, rel⟩ | ⟨as, sg, ep, s1, x1, ue, cf⟩ | ⟨⟨s1, x1, ue, br⟩, -, -, n, fa, h⟩
    · have ne : ¬ Late C e := fun h => by rw [late_iff.mpr h] at ns; cases ns
      refine ⟨.at (pos e.time), .inl ⟨as, ne, rfl⟩, ?_⟩
      cases y with
      | «at» j =>
        rcases hy with ⟨-, -, rfl⟩ | ⟨-, t2, a2, g2, h2⟩
        · rcases Nat.lt_or_eq_of_le le with h | h
          · exact .inr (.one (.po ga ga' h))
          · exact .inl (by rw [h])
        · have q := (B.log.landed h2).2.1
          rw [ga'] at q; cases q
          exact .inr (.one (.issue ga h2 le))
      | phase w g =>
        obtain ⟨s2, cf, nm, rfl, rfl, dn⟩ := hy
        have rel := rel.resolve_right (by rw [late_iff.mpr ⟨s2, cf, nm⟩]; simp)
        obtain ⟨t2, -, a2, j, -, g2, aw, h2⟩ := B.landing F fm ⟨.inr cf, nm⟩ dn
        rw [ga'] at g2; cases g2
        exact .inr (.one (.relay rel ga h2 aw le))
    · obtain ⟨s2, cf2, nm⟩ := late_iff.mp sg
      rw [cf] at cf2; cases cf2
      unfold Plan.Means at ma ma'
      rw [ue] at ma; rw [cf] at ma'
      obtain ⟨rfl, dz⟩ := ma
      obtain ⟨-, ma'⟩ := ma'
      cases y with
      | «at» j =>
        rcases hy with ⟨-, nl, -⟩ | ⟨q, -⟩
        · exact absurd ⟨_, cf, nm⟩ nl
        · simp [Cert.Event.async, cf] at q
      | phase w g =>
        obtain ⟨s2, cf2, -, rfl, rfl, dn⟩ := hy
        rw [cf] at cf2; cases cf2
        have eng := nm
        rw [w', F.signal m] at eng
        have hw : C.mech s1 t' = .tma ∨ C.mech s1 t' = .umma ∨ C.mech s1 t' = .cpasync := by
          revert eng; cases C.mech s1 t' <;> simp [FencePolicy.Mech.async]
        rcases hw with mech | mech | mech
        · have x1f : x1 = fill := by
            cases a <;> simp only [Plan.Does, mech, FencePolicy.Mech.manual, Bool.false_eq_true, reduceCtorEq, false_and, and_false] at dz
            exact dz.1
          subst x1f
          rw [ep] at dn ⊢
          obtain ⟨t2, -, a2, j, -, g2, aw, h2⟩ := B.landing F em ⟨.inl ue, by rw [who]; exact nm⟩ dn
          rw [ga] at g2; cases g2
          refine ⟨.at j, .inr ⟨as, _, _, _, h2⟩, .inr (.one ?_)⟩
          cases a <;> simp only [Plan.Does, mech, FencePolicy.Mech.manual, Bool.false_eq_true, reduceCtorEq, false_and, and_false] at dz
          cases aw; exact .fill h2
        · rw [mech] at ma'; dsimp only at ma'; subst ma'
          obtain ⟨t2, -, a2, j, -, g2, aw, h2⟩ := B.landing F fm ⟨.inr cf, nm⟩ dn
          rw [ga'] at g2; cases g2
          cases a <;> simp only [Plan.Does, mech, FencePolicy.Mech.manual, Bool.false_eq_true, reduceCtorEq, false_and, and_false] at dz
          have lt : pos e.time < pos f.time := by
            rcases Nat.lt_or_eq_of_le le with h | h
            · exact h
            · rw [h, ga'] at ga; cases ga
          obtain ⟨j', g', h'⟩ := B.log.prior h2 ga lt trivial
          exact ⟨.at j', .inr ⟨as, _, _, _, h'⟩, .inr (.one (.commit h' h2 lt))⟩
        · rw [mech] at ma'; dsimp only at ma'; subst ma'
          obtain ⟨t2, -, a2, j, -, g2, aw, h2⟩ := B.landing F fm ⟨.inr cf, nm⟩ dn
          rw [ga'] at g2; cases g2
          cases a <;> simp only [Plan.Does, mech, FencePolicy.Mech.manual, Bool.false_eq_true, reduceCtorEq, false_and, and_false] at dz
          have lt : pos e.time < pos f.time := by
            rcases Nat.lt_or_eq_of_le le with h | h
            · exact h
            · rw [h, ga'] at ga; cases ga
          obtain ⟨j', g', h'⟩ := B.log.prior h2 ga lt trivial
          exact ⟨.at j', .inr ⟨as, _, _, _, h'⟩, .inr (.one (.cp h' h2 lt))⟩
    · unfold Plan.Means at ma
      rw [ue] at ma
      obtain ⟨rfl, dz⟩ := ma
      have as : e.async = true := by
        simp only [Cert.Effect.isBulkRead, beq_iff_eq] at br; subst br
        unfold Cert.Event.async; rw [ue]; rfl
      unfold Plan.Means at ma'; rw [fa] at ma'; dsimp only at ma'; subst ma'
      obtain ⟨d, j, a', b, g', h'⟩ := D _ _ m' f fm n fa w' e em ⟨_, _, ue, br⟩ who lt h
      refine ⟨.at j, .inr ⟨as, _, _, _, h'⟩, .inr ?_⟩
      cases y with
      | «at» i =>
        rcases hy with ⟨-, -, rfl⟩ | ⟨q, -⟩
        · exact .one (.drain h' ga' d)
        · simp [Cert.Event.async, fa] at q
      | phase => obtain ⟨s2, cf, -⟩ := hy; rw [fa] at cf; cases cf
  | @sync e f em fm sy =>
    intro y hy
    obtain ⟨sd, ce, tf, aw, -⟩ := sy
    have she := B.ledger.shows e em; have shf := B.ledger.shows f fm
    obtain ⟨s, t, m, w, a, ga, ma⟩ := id she
    obtain ⟨s', t', m', w', a', ga', ma'⟩ := id shf
    unfold Plan.Means at ma ma'
    rw [ce] at ma; rw [tf] at ma'
    obtain ⟨rfl, ma⟩ := ma
    obtain ⟨rfl, ma'⟩ := ma'
    have num : f.epoch % C.depth = e.epoch % C.depth ∧ f.epoch / C.depth + 1 - ahead sd = e.epoch / C.depth + 1 := by
      have d := F.depth
      cases sd
      · change e.epoch + C.depth = f.epoch at aw
        rw [← aw, Nat.add_mod_right, Nat.add_div_right _ d]; exact ⟨rfl, rfl⟩
      · change e.epoch = f.epoch at aw
        rw [aw]; exact ⟨rfl, rfl⟩
    rw [num.1, num.2] at ma'
    have pa := ma' (Nat.le_add_left 1 _)
    subst pa
    have hi : e.epoch % C.depth < C.depth := Nat.mod_lt _ F.depth
    have seen := B.ledger.passes ga' sd.flip _ hi rfl
    have yy : y = .at (pos f.time) := by
      cases y with
      | «at» j =>
        rcases hy with ⟨-, -, rfl⟩ | ⟨q, -⟩
        · rfl
        · simp [Cert.Event.async, tf] at q
      | phase => obtain ⟨s2, cf, -⟩ := hy; rw [tf] at cf; cases cf
    subst yy
    have edge : Edge C.policy tr (.phase (C.word sd.flip (e.epoch % C.depth)) (e.epoch / C.depth)) (.at (pos f.time)) := .sync ga'
    have sig := F.signal m (·.async)
    rw [← w] at sig
    cases mech : (C.mech sd.flip t).manual with
    | true =>
      have sent : e.epoch < R.sent sd.flip t := by
        refine lt_of_laps F.depth ?_
        have low := (B.good.base (s := sd.flip) hi t m).1
        rw [B.good.signaled hi m (F.counted m mech)] at low
        exact Nat.lt_of_lt_of_le seen low
      refine ⟨.at (pos e.time), .inl ⟨by simp [Cert.Event.async, ce], ?_, rfl⟩,
        .inr (.trans (B.relayed _ t mech m e em ce w sent) trivial (.one edge))⟩
      rintro ⟨s2, e2, h⟩; rw [ce] at e2; cases e2; rw [sig] at h
      revert h mech; cases C.mech sd.flip t <;> simp [FencePolicy.Mech.async, FencePolicy.Mech.manual]
    | false =>
      refine ⟨.phase _ _, ⟨_, ce, ?_, rfl, rfl, seen⟩, .inr (.one edge)⟩
      rw [sig]; revert mech; cases C.mech sd.flip t <;> simp [FencePolicy.Mech.async, FencePolicy.Mech.manual]
  | @trans e f g' h1 as h2 ih1 ih2 =>
    intro y hy
    obtain ⟨x2, i2, h2'⟩ := ih2 y hy
    obtain ⟨x, i1, h1'⟩ := ih1 x2 i2
    refine ⟨x, i1, ?_⟩
    have th : x2.through tr := by
      cases x2 with
      | «at» j =>
        rcases i2 with ⟨-, -, rfl⟩ | ⟨q, -⟩
        · have fm := hb_mem h2
          obtain ⟨s, t, m, w, a, ga, -⟩ := B.ledger.shows f fm
          exact ⟨t, a, ga⟩
        · rw [as] at q; cases q
      | phase => trivial
    rcases h1' with rfl | h1'
    · exact h2'
    · rcases h2' with rfl | h2'
      · exact .inr h1'
      · exact .inr (.trans h1' th h2')

/-! ## Covered accesses -/

def Act.writes : Act → Cell → Prop
  | .store a n, .smem x | .cp a n, .smem x | .copy a n _, .smem x => within a n x
  | .init w, .smem x => within w 8 x
  | .mma .., .tmem | .tmemStore, .tmem => True
  | _, _ => False

/-- The effect the fence rules see. An MMA has two; `Does` picks the channel's. -/
structure Used (C : Plan) (l : Launch) (tr : List Event) (pos : Nat → Nat) (R : Ring) (es : List Cert.Event) (i : Nat)
    (ev : Event) (c : Cell)
    (x : Cert.Event) (s : Side) (t : Nat) (e : Effect) (a : Act) : Prop where
  mem : x ∈ es
  act : x.act = .use s e
  lane : t ∈ C.lanes l s
  who : x.who = C.part s t
  issued : tr[pos x.time]? = some (.step t a)
  does : C.Does t s e (x.epoch % C.depth) a
  hits : a.accesses c
  image : Img C tr pos R x (.at i)
  event : (ev = .step t a ∧ i = pos x.time ∧ a.async = false) ∨ ∃ g, ev = .land (pos x.time) t a g ∧ a.async = true

theorem Core.used (B : Core C l tr word fl gh cs pos R) (V : Covers C tr cs pos) {i ev c} (h : tr[i]? = some ev)
    (cov : C.profile.cover.has c) (ac : ev.reads c ∨ ev.writes c) :
    ∃ x s t e a, Used C l tr pos R cs.tr i ev c x s t e a ∧ (ev.writes c ↔ a.writes c) := by
  have base : ∀ {j t : Nat} {a : Act}, tr[j]? = some (.step t a) → a.accesses c → ∃ x ∈ cs.tr, pos x.time = j ∧
    ∃ s, ∃ t' ∈ C.lanes l s, ∃ e, x.act = .use s e ∧
      x.who = C.part s t' ∧ t = t' ∧ C.Does t s e (x.epoch % C.depth) a := by
    intro j t a g ha
    obtain ⟨x, xm, xp, s, e, xa⟩ := V g ⟨c, cov, ha⟩
    obtain ⟨s', t', m, w, a', g', ma⟩ := B.ledger.shows x xm
    rw [xp, g] at g'; cases g'
    unfold Plan.Means at ma; rw [xa] at ma
    obtain ⟨rfl, dz⟩ := ma
    exact ⟨x, xm, xp, s, t, m, e, xa, w, rfl, dz⟩
  have sync : ∀ {t s e i a} {x : Cert.Event}, x.act = .use s e → C.Does t s e i a → x.async = a.async := by
    intro t s e i a x xa dz
    unfold Cert.Event.async; rw [xa]
    cases a <;> simp only [Plan.Does] at dz
    · obtain ⟨rfl, -⟩ := dz; rfl
    · obtain ⟨rfl, -⟩ := dz; rfl
    · obtain ⟨rfl, -⟩ := dz; rfl
    · obtain ⟨rfl, -⟩ := dz; rfl
    · obtain ⟨rfl, -⟩ := dz; rfl
    · obtain ⟨rfl, -⟩ := dz; rfl
    · rcases dz.2 with ⟨-, rfl⟩ | ⟨-, rfl, -⟩ <;> rfl
  cases ev with
  | step t a =>
    have ha : a.accesses c ∧ a.async = false := by
      rcases ac with h | h <;> cases a <;> cases c <;> first | exact ⟨h, rfl⟩ | exact h.elim
    obtain ⟨x, xm, rfl, s, t', m, e, xa, w, rfl, dz⟩ := base h ha.1
    refine ⟨x, s, t, e, a, ⟨xm, xa, m, w, h, dz, ha.1, .inl ⟨(sync xa dz).trans ha.2, ?_, rfl⟩, .inl ⟨rfl, rfl, ha.2⟩⟩, ?_⟩
    · rintro ⟨s2, e2, -⟩; rw [xa] at e2; cases e2
    · have := ha.2
      cases a <;> cases c <;> first | exact Iff.rfl | cases this
  | land k t a g =>
    obtain ⟨-, g1, as, -⟩ := B.log.landed h
    have ha : a.accesses c := by
      rcases ac with h | h <;> cases a <;> cases c <;> first | exact h | exact h.elim
    obtain ⟨x, xm, rfl, s, t', m, e, xa, w, rfl, dz⟩ := base g1 ha
    refine ⟨x, s, t, e, a, ⟨xm, xa, m, w, g1, dz, ha, .inr ⟨(sync xa dz).trans as, _, _, _, h⟩, .inr ⟨g, rfl, as⟩⟩, ?_⟩
    cases a <;> cases c <;> first | exact Iff.rfl | cases as

def Cell.storage : Cell → FencePolicy.Storage
  | .smem _ => .smem
  | .tmem => .tmem

/-- Which cell a use touches, whether it writes it, and in which stage. -/
theorem does_cell (F : C.Fit l T) {t s e i a c} (dz : C.Does t s e i a) (ha : a.accesses c) (cov : C.profile.cover.has c) :
    e.storage = c.storage ∧ (e.access.write = true ↔ a.writes c) ∧
    ∀ y, c = .smem y → ∃ b ∈ C.bufs, b.1 + b.2 * i ≤ y ∧ y < b.1 + b.2 * i + b.2 := by
  have stage : ∀ {x n y}, C.inStage i x n = true → within x n y → ∃ b ∈ C.bufs, b.1 + b.2 * i ≤ y ∧ y < b.1 + b.2 * i + b.2 := by
    intro x n y h w
    unfold Plan.inStage at h; rw [List.any_eq_true] at h
    obtain ⟨b, bm, h⟩ := h
    simp only [Bool.and_eq_true, decide_eq_true_eq] at h
    unfold within at w; exact ⟨b, bm, by omega, by omega⟩
  have notm : C.tmem = true → ∀ y, ¬ C.profile.cover.has (.smem y) := by
    rintro h y ⟨r, m, -⟩
    simp [Plan.profile, (F.tmem h).1] at m
  cases a <;> simp only [Plan.Does] at dz
  case store x n | cp x n =>
    obtain ⟨rfl, -, h, -⟩ := dz
    cases c
    · exact ⟨rfl, ⟨fun _ => ha, fun _ => rfl⟩, fun y e => by cases e; exact stage h ha⟩
    · exact ha.elim
  case load x n =>
    obtain ⟨rfl, -, h, -⟩ := dz
    cases c
    · exact ⟨rfl, by simp [Act.writes], fun y e => by cases e; exact stage h ha⟩
    · exact ha.elim
  case tmemLoad =>
    obtain ⟨rfl, -, h⟩ := dz
    cases c
    · exact ha.elim
    · exact ⟨rfl, by simp [Act.writes], fun y e => by cases e⟩
  case bulkStore x n =>
    obtain ⟨rfl, -, h, -⟩ := dz
    cases c
    · exact ⟨rfl, by simp [Act.writes], fun y e => by cases e; exact stage h ha⟩
    · exact ha.elim
  case copy x n w =>
    obtain ⟨rfl, -, -, f, fm, rfl, rfl⟩ := dz
    cases c
    · refine ⟨rfl, ⟨fun _ => ha, fun _ => rfl⟩, fun y e => ?_⟩
      cases e
      obtain ⟨bm, -, le⟩ := F.parts f fm
      unfold Act.accesses within Fill.at at ha
      exact ⟨f.buf, bm, by omega, by omega⟩
    · exact ha.elim
  case mma x nx y ny =>
    rcases dz.2 with ⟨h, rfl⟩ | ⟨h, rfl, h1, h2⟩
    · cases c
      · exact absurd cov (notm h _)
      · exact ⟨rfl, by simp [Act.writes], fun y e => by cases e⟩
    · cases c
      · refine ⟨rfl, by simp [Act.writes], fun y e => ?_⟩
        cases e
        rcases ha with ha | ha
        · exact stage (h1.resolve_right fun h => apart_misses h ha cov) ha
        · exact stage (h2.resolve_right fun h => apart_misses h ha cov) ha
      · simp [Cover.has, Plan.profile, h] at cov

theorem same_stage (F : C.Fit l T) {b b' : Nat × Nat} {i i' y} (hi : i < C.depth) (hi' : i' < C.depth) (m : b ∈ C.bufs)
    (m' : b' ∈ C.bufs)
    (h : b.1 + b.2 * i ≤ y ∧ y < b.1 + b.2 * i + b.2) (h' : b'.1 + b'.2 * i' ≤ y ∧ y < b'.1 + b'.2 * i' + b'.2) : i = i' := by
  have up : ∀ {b : Nat × Nat} {i}, i < C.depth → b.2 * i + b.2 ≤ b.2 * C.depth := by
    intro b i h; rw [← Nat.mul_succ]; exact Nat.mul_le_mul_left _ h
  have e : b = b' := by
    apply Classical.byContradiction; intro ne
    have := F.bufs_apart m m' ne; have := up (b := b) hi; have := up (b := b') hi'
    omega
  subst e
  rcases Nat.lt_trichotomy i i' with h1 | h1 | h1
  · have := Nat.mul_le_mul_left b.2 (Nat.succ_le_of_lt h1); rw [Nat.mul_succ] at this; omega
  · exact h1
  · have := Nat.mul_le_mul_left b.2 (Nat.succ_le_of_lt h1); rw [Nat.mul_succ] at this; omega

def isStore : Act → Bool
  | .store .. => true
  | _ => false

/-- The one lane that stores the word around byte `z`. -/
theorem owned {t a n z} (h : C.owns t a n = true) (w : within a n z) : C.owners.lookup (z / 4) = some t := by
  unfold Plan.owns at h; rw [List.all_eq_true] at h
  have := h (z - a) (List.mem_range.mpr (by unfold within at w; omega))
  rw [beq_iff_eq, show a + (z - a) = z by unfold within at w; omega] at this; exact this

def isMma : Act → Bool
  | .mma .. => true
  | _ => false

/-- Two events have at most the one clash of the channel. -/
theorem clash_unique {q q' i i' s s' e e' a a'} {t t' k k' g g' : Nat} {x y : Event} (d : C.Does q s e i a)
    (d' : C.Does q' s' e' i' a') (cl : Cert.Clash e e')
    (hx : (x = .step t a ∧ a.async = false) ∨ (x = .land k t a g ∧ a.async = true))
    (hy : (y = .step t' a' ∧ a'.async = false) ∨ (y = .land k' t' a' g' ∧ a'.async = true)) :
    ∀ u ∈ x.effects, ∀ v ∈ y.effects, Cert.Clash u v → u = e ∧ v = e' := by
  intro u hu v hv c
  have one : ∀ {q i s e a} {t k g : Nat} {x : Event}, C.Does q s e i a → isMma a = false →
      ((x = .step t a ∧ a.async = false) ∨ (x = .land k t a g ∧ a.async = true)) → x.effects = [e] := by
    intro q i s e a t k g x d n h
    cases a <;> simp only [Plan.Does] at d <;> simp only [isMma, reduceCtorEq] at n <;> obtain ⟨rfl, -⟩ := d <;>
      rcases h with ⟨rfl, h⟩ | ⟨rfl, h⟩ <;> first | rfl | cases h
  have two : ∀ {q i s e a} {t k g : Nat} {x : Event}, C.Does q s e i a → isMma a = true →
      ((x = .step t a ∧ a.async = false) ∨ (x = .land k t a g ∧ a.async = true)) →
      ∀ u ∈ x.effects, u.storage = e.storage → u = e := by
    intro q i s e a t k g x d n h u hu q
    cases a <;> simp only [isMma, reduceCtorEq, Bool.false_eq_true] at n
    rcases h with ⟨rfl, h⟩ | ⟨rfl, h⟩
    · cases h
    · simp only [Event.effects, List.mem_cons, List.not_mem_nil, or_false] at hu
      rcases d.2 with ⟨-, rfl⟩ | ⟨-, rfl, -⟩ <;> rcases hu with rfl | rfl <;> first | rfl | cases q
  cases m : isMma a <;> cases m' : isMma a'
  · rw [one d m hx, List.mem_singleton] at hu; rw [one d' m' hy, List.mem_singleton] at hv; exact ⟨hu, hv⟩
  · rw [one d m hx, List.mem_singleton] at hu; subst hu
    exact ⟨rfl, two d' m' hy v hv (c.1.symm.trans cl.1)⟩
  · rw [one d' m' hy, List.mem_singleton] at hv; subst hv
    exact ⟨two d m hx u hu (c.1.trans cl.1.symm), rfl⟩
  · have tm : ∀ {q i s e a} {t k g : Nat} {x : Event}, isMma a = true → C.Does q s e i a →
        ((x = .step t a ∧ a.async = false) ∨ (x = .land k t a g ∧ a.async = true)) →
        (∀ u ∈ x.effects, u.access.write = true → u.storage = .tmem) ∧
          (∀ u ∈ x.effects, u.storage = .tmem → u.access.write = true) ∧ (e.access.write = true → e.storage = .tmem) := by
      intro q i s e a t k g x n d h
      cases a <;> simp only [isMma, reduceCtorEq, Bool.false_eq_true] at n
      rcases h with ⟨rfl, h⟩ | ⟨rfl, h⟩
      · cases h
      · refine ⟨?_, ?_, ?_⟩
        · simp [Event.effects]
        · simp [Event.effects]
        · rcases d.2 with ⟨-, rfl⟩ | ⟨-, rfl, -⟩ <;> simp
    obtain ⟨a1, -, a3⟩ := tm m d hx
    obtain ⟨b1, -, b3⟩ := tm m' d' hy
    have q : e.storage = .tmem := cl.2.elim a3 fun h => cl.1.trans (b3 h)
    have q' : u.storage = .tmem := c.2.elim (a1 u hu) fun h => c.1.trans (b1 v hv h)
    exact ⟨two d m hx u hu (q'.trans q.symm), two d' m' hy v hv ((c.1.symm.trans q').trans (q.symm.trans cl.1))⟩

/-- Tier 1's protection of a pair orders its PTX events. -/
theorem Core.orders (B : Core C l tr word fl gh cs pos R) (F : C.Fit l T) (D : Drains C l tr cs pos) {i j ei ej c x s t e a y s' t' e' a'}
    (hi : tr[i]? = some ei) (hj : tr[j]? = some ej) (ne : i ≠ j) (U : Used C l tr pos R cs.tr i ei c x s t e a)
    (U' : Used C l tr pos R cs.tr j ej c y s' t' e' a') (cl : Cert.Clash e e')
    (nf : C.once = true → e.access.agent ≠ .threads)
    (p : Cert.Protects C.policy C.view cs.tr 0 s e e' x y) : Orders C.policy tr i j := by
  have fun_ : ∀ {n}, Img C tr pos R x n → n = .at i := by
    intro n hn
    have xa := U.act
    cases n with
    | «at» j' =>
      rcases hn with ⟨q, -, rfl⟩ | ⟨q, _, _, _, h⟩ <;> rcases U.image with ⟨q', -, rfl⟩ | ⟨q', _, _, _, h'⟩
      · rfl
      · rw [q] at q'; cases q'
      · rw [q] at q'; cases q'
      · rw [B.log.once h h']
    | phase => obtain ⟨_, h, -⟩ := hn; rw [xa] at h; cases h
  have ord : ∀ {g}, Cert.HB C.policy C.view g cs.tr x y → HB C.policy tr (.at i) (.at j) := by
    intro g h
    obtain ⟨n, hn, h⟩ := B.transfer F D h _ U'.image
    rw [fun_ hn] at h
    rcases h with h | h
    · injection h with h; exact absurd h ne
    · exact h
  have shape : ∀ {i ev x s t e a}, Used C l tr pos R cs.tr i ev c x s t e a →
      ∃ g, (ev = .step t a ∧ a.async = false) ∨ (ev = .land (pos x.time) t a g ∧ a.async = true) := by
    intro i ev x s t e a U
    rcases U.event with ⟨h, -, h'⟩ | ⟨g, h⟩
    · exact ⟨0, .inl ⟨h, h'⟩⟩
    · exact ⟨g, .inr h⟩
  obtain ⟨g1, s1⟩ := shape U
  obtain ⟨g2, s2⟩ := shape U'
  refine .inr ⟨ord p.ordered, ei, ej, hi, hj, fun u hu v hv c' => ?_⟩
  obtain ⟨rfl, rfl⟩ := clash_unique U.does U'.does cl s1 s2 u hu v hv c'
  refine ⟨fun k rk => ?_, p.mma⟩
  obtain ⟨ag, f, fm, ⟨fw, h⟩, hb⟩ := p.fenced k rk
  obtain ⟨fa, lt⟩ := h.resolve_right (by rw [F.waitSt]; simp)
  simp only [Cert.Event.async, U.act, bne_eq_false_iff_eq] at ag
  have at_i : i = pos x.time ∧ ei = .step t a := by
    rcases U.image with ⟨-, -, h⟩ | ⟨q, -⟩
    · rcases U.event with ⟨h', -, -⟩ | ⟨g, h', -⟩
      · exact ⟨h, h'⟩
      · subst h; rw [U.issued] at hi; rw [h'] at hi; cases hi
    · simp [Cert.Event.async, U.act, ag] at q
  obtain ⟨rfl, rfl⟩ := at_i
  obtain ⟨sf, tf, mf, wf, af, gf, mean⟩ := B.ledger.shows f fm
  obtain ⟨rfl, rfl⟩ := B.same_lane F U.lane mf (by rw [← U.who, ← wf, fw])
  unfold Plan.Means at mean; rw [fa] at mean
  have af' := mean.resolve_left fun o => nf o ag
  subst af'
  have le := B.ledger.mono (Nat.le_of_lt lt) (B.ledger.time f fm)
  have isf : Img C tr pos R f (.at (pos f.time)) :=
    .inl ⟨by simp [Cert.Event.async, fa], (by rintro ⟨_, h, -⟩; rw [fa] at h; cases h), rfl⟩
  refine ⟨pos f.time, tf, a, U.issued, gf, ?_, ?_⟩
  · rcases Nat.lt_or_eq_of_le le with h | h
    · exact h
    · rw [← h, U.issued] at gf; cases gf; exact U.does.elim
  · obtain ⟨n, hn, h⟩ := B.transfer F D hb _ U'.image
    have : n = .at (pos f.time) := by
      cases n with
      | «at» j' =>
        rcases hn with ⟨-, -, rfl⟩ | ⟨q, -⟩
        · rfl
        · simp [Cert.Event.async, fa] at q
      | phase => obtain ⟨_, h, -⟩ := hn; rw [fa] at h; cases h
    subst this
    rcases h with h | h
    · injection h with h; subst h
      rw [gf] at hj; cases hj
      rcases U'.event with ⟨h, -, -⟩ | ⟨g, h, -⟩
      · cases h; exact U'.does.elim
      · cases h
    · exact h

theorem touch (F : C.Fit l T) (e : Effect) : 0 ∈ C.view.chan.touches e 0 := by
  unfold Cert.Chan.touches; rw [F.tables.2.2.1, F.tables.2.2.2]
  split
  · exact .head _
  · split <;> exact .head _

theorem writer (F : C.Fit l T) {c t s e i a} (m : t ∈ C.lanes l s) (d : C.Does t s e i a) (w : a.writes c)
    (cov : C.profile.cover.has c) : s = .producer := by
  cases s; · rfl
  have cm := F.layout.2.2.2.2 _ (F.member m).1
  cases a <;> simp only [Plan.Does, reduceCtorEq, false_and, and_false] at d
  · cases c <;> exact w.elim
  · cases c <;> exact w.elim
  · exact absurd d.2.1 cm.1
  · cases c <;> exact w.elim
  · cases c
    · exact w.elim
    · exact absurd (show C.tmem = true from cov) (by rw [cm.2.2 d.1]; decide)

/-- **V2 on one trace.** Two accesses of a covered cell, one of them a write, are ordered. -/
theorem Core.raceFree (B : Core C l tr word fl gh cs pos R) (F : C.Fit l T) (V : Covers C tr cs pos) (D : Drains C l tr cs pos)
    {i j ei ej c} (hi : tr[i]? = some ei) (hj : tr[j]? = some ej) (ne : i ≠ j) (cov : C.profile.cover.has c)
    (ai : ei.reads c ∨ ei.writes c) (aj : ej.reads c ∨ ej.writes c) (w : ei.writes c ∨ ej.writes c) :
    Orders C.policy tr i j ∨ Orders C.policy tr j i := by
  obtain ⟨x, s, t, e, a, U, wi⟩ := B.used V hi cov ai
  obtain ⟨y, s', t', e', a', U', wj⟩ := B.used V hj cov aj
  rw [wi, wj] at w
  have d1 : x.epoch % C.depth < C.depth := Nat.mod_lt _ F.depth
  have d2 : y.epoch % C.depth < C.depth := Nat.mod_lt _ F.depth
  obtain ⟨st, wr, ce⟩ := does_cell F U.does U.hits cov
  obtain ⟨st', wr', ce'⟩ := does_cell F U'.does U'.hits cov
  have cl : Cert.Clash e e' := ⟨by rw [st, st'], w.imp wr.mpr wr'.mpr⟩
  have cl' : Cert.Clash e' e := ⟨cl.1.symm, cl.2.symm⟩
  -- MMAs of one side are one lane's, and execute in order.
  by_cases mm : s = s' ∧ isMma a = true ∧ isMma a' = true
  · obtain ⟨rfl, m1, m2⟩ := mm
    cases a <;> simp only [isMma, reduceCtorEq, Bool.false_eq_true] at m1
    cases a' <;> simp only [isMma, reduceCtorEq, Bool.false_eq_true] at m2
    have prod : s = .producer := w.elim (fun h => writer F U.lane U.does h cov) (fun h => writer F U'.lane U'.does h cov)
    subst prod
    obtain ⟨u, cu⟩ := F.elected U.lane (by simp [Crew.elected, show (C.crew .producer t).mech = _ from U.does.1])
    have h1 := U.lane; have h2 := U'.lane
    rw [cu, List.mem_singleton] at h1 h2; subst h1; subst h2
    rcases U.event with ⟨-, -, h⟩ | ⟨g1, rfl, -⟩
    · cases h
    rcases U'.event with ⟨-, -, h⟩ | ⟨g2, rfl, -⟩
    · cases h
    rcases Nat.lt_trichotomy (pos x.time) (pos y.time) with h | h | h
    · exact .inl (.inl ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, hi, hj, h⟩)
    · rw [h] at hi; exact absurd (B.log.once hi hj) ne
    · exact .inr (.inl ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, hj, hi, h⟩)
  -- Stores are of one lane, which are in program order, or of two, which own different words.
  by_cases ss : isStore a = true ∧ isStore a' = true
  · obtain ⟨m1, m2⟩ := ss
    cases a <;> simp only [isStore, reduceCtorEq, Bool.false_eq_true] at m1
    cases a' <;> simp only [isStore, reduceCtorEq, Bool.false_eq_true] at m2
    obtain ⟨rfl, -, -⟩ := U.event.resolve_right (by rintro ⟨_, -, h⟩; cases h)
    obtain ⟨rfl, -, -⟩ := U'.event.resolve_right (by rintro ⟨_, -, h⟩; cases h)
    have tt : t = t' := by
      cases c with
      | tmem => exact U.hits.elim
      | smem z =>
        have h := (owned U.does.2.2.2.2 U.hits).symm.trans (owned U'.does.2.2.2.2 U'.hits)
        exact Option.some.inj h
    subst tt
    have po : ∀ {i j : Nat} {x n x' n' : Nat}, tr[i]? = some (.step t (.store x n)) →
      tr[j]? = some (.step t (.store x' n')) → i < j → Orders C.policy tr i j := by
      intro i j x n x' n' hi hj lt
      refine .inr ⟨.one (.po hi hj lt), _, _, hi, hj, fun u hu v hv _ => ?_⟩
      simp only [Event.effects, List.mem_singleton] at hu hv; subst hu; subst hv
      refine ⟨fun k h => ?_, fun h => ?_⟩
      · cases k <;> cases h
      · cases h
    exact (Nat.lt_or_gt_of_ne ne).imp (po hi hj) (po hj hi)
  have slot : x.epoch % C.depth = y.epoch % C.depth := by
    cases c with
    | smem z =>
      obtain ⟨b, bm, h⟩ := ce z rfl
      obtain ⟨b', bm', h'⟩ := ce' z rfl
      exact same_stage F d1 d2 bm bm' h h'
    | tmem => have := (F.tmem cov).2; omega
  -- A joined consumer side only reads. A joined producer side still needs byte-level exclusion.
  have away : ¬(s = s' ∧ x.epoch = y.epoch) := by
    rintro ⟨rfl, ep⟩
    have prod : s = .producer := w.elim (fun h => writer F U.lane U.does h cov) (fun h => writer F U'.lane U'.does h cov)
    subst prod
    have same := F.produce U.lane U'.lane
    have d := U.does; have d' := U'.does
    have cp : ∀ {t e i a}, C.Does t .producer e i a → C.mech .producer t = .cpasync → e = cpWrite ∧ ∃ x n, a = .cp x n := by
      intro t e i a d h
      cases a <;> simp only [Plan.Does, h, FencePolicy.Mech.manual, Bool.false_eq_true, reduceCtorEq, false_and, and_false] at d
      exact ⟨d.1, _, _, rfl⟩
    by_cases cp1 : C.mech .producer t = .cpasync
    · obtain ⟨rfl, a, n, rfl⟩ := cp d cp1
      obtain ⟨rfl, b, k, rfl⟩ := cp d' (same.trans cp1)
      cases c with
      | tmem => exact U.hits
      | smem z =>
        have eq := Option.some.inj ((owned d.2.2.2.2 U.hits).symm.trans (owned d'.2.2.2.2 U'.hits))
        subst eq
        have pn : pos x.time ≠ pos y.time := by
          rcases U.event with ⟨-, -, h⟩ | ⟨g1, rfl, -⟩
          · cases h
          rcases U'.event with ⟨-, -, h⟩ | ⟨g2, rfl, -⟩
          · cases h
          intro h; rw [h] at hi; exact ne (B.log.once hi hj)
        have far := B.copies.apart t U.lane x a n y b k ⟨U.mem,U.act,U.who,U.issued⟩ ⟨U'.mem,U'.act,U'.who,U'.issued⟩ ep pn
        have h := U.hits; have h' := U'.hits
        unfold Act.accesses within at h h'; omega
    have um : ∀ {t e i a}, C.Does t .producer e i a → C.mech .producer t = .umma → isMma a = true := by
      intro t e i a d h
      cases a <;> simp only [Plan.Does,h,FencePolicy.Mech.manual,Bool.false_eq_true,reduceCtorEq,false_and,and_false] at d
      rfl
    by_cases um1 : C.mech .producer t = .umma
    · exact mm ⟨rfl, um d um1, um d' (same.trans um1)⟩
    have tx : C.mech .producer t = .tma := by
      apply Classical.byContradiction; intro nt
      have st : ∀ {t e i a}, C.Does t .producer e i a → C.mech .producer t ≠ .tma → C.mech .producer t ≠ .umma →
          C.mech .producer t ≠ .cpasync → isStore a = true ∨ a = .tmemLoad := by
        intro t e i a d x y z
        cases a <;> simp only [Plan.Does, x, y, z, reduceCtorEq, false_and, and_false] at d
        · exact .inl rfl
        · exact .inr rfl
      rcases st d nt um1 cp1 with h | h <;> rcases st d' (by rwa [same]) (by rwa [same]) (by rwa [same]) with h' | h'
      · exact ss ⟨h,h'⟩
      · subst h'; cases a <;> cases h; cases c <;> first | exact U.hits.elim | exact U'.hits.elim
      · subst h; cases a' <;> cases h'; cases c <;> first | exact U.hits.elim | exact U'.hits.elim
      · subst h h'; cases c <;> exact w.elim (·.elim) (·.elim)
    have fillOnly : ∀ {t e i a}, C.Does t .producer e i a → C.mech .producer t = .tma → e = fill ∧ ∃ x n w, a = .copy x n w := by
      intro t e i a d h
      cases a <;> simp only [Plan.Does, h, FencePolicy.Mech.manual, Bool.false_eq_true, reduceCtorEq, false_and, and_false] at d
      exact ⟨d.1, _, _, _, rfl⟩
    obtain ⟨rfl, x1, n1, w1, rfl⟩ := fillOnly d tx
    obtain ⟨rfl, x2, n2, w2, rfl⟩ := fillOnly d' (same.trans tx)
    have pn : pos x.time ≠ pos y.time := by
      rcases U.event with ⟨-, -, h⟩ | ⟨g1, rfl, -⟩
      · cases h
      rcases U'.event with ⟨-, -, h⟩ | ⟨g2, rfl, -⟩
      · cases h
      intro h; rw [h] at hi; exact ne (B.log.once hi hj)
    have far := B.ledger.fills x U.mem y U'.mem .producer U.act U'.act ep pn U.issued U'.issued
    cases c with
    | tmem => exact U.hits
    | smem z =>
      have h := U.hits; have h' := U'.hits
      unfold Act.accesses within at h h'; omega
  by_cases o : C.once = true
  · -- The producer's epochs are the first lap, so a pair is a fill or MMA and the consumer's access of that epoch.
    have first : ∀ {z e}, z ∈ cs.tr → z.act = .use .producer e → ∀ {t}, t ∈ C.lanes l .producer →
      z.who = C.part .producer t → z.epoch < C.depth := by
      intro z e zm za t tm zw
      have := use_taken F B.reach zm tm za zw
      rw [(B.ties _ t tm).taken] at this
      exact Nat.lt_of_lt_of_le this (B.once o t tm)
    have inv := Cert.inv F.check B.reach
    have seat : Cert.Seated C.policy C.view := by
      have ok := F.check; simp only [Cert.View.check, Bool.and_eq_true] at ok; exact Cert.seated ok.1.1
    -- What a consumer accesses was filled.
    have second : ∀ {z e}, z ∈ cs.tr → z.act = .use .consumer e → z.epoch < C.depth := by
      intro z e zm za
      obtain ⟨-, ⟨y, ym, ya, yw, ye, -⟩, -⟩ := inv.uses z zm _ _ za
      obtain ⟨-, g, -⟩ := inv.takes y ym _ ya
      obtain ⟨q, qm⟩ := List.exists_mem_of_length_pos (F.crewed .producer)
      obtain ⟨q', qm', wc⟩ : ∃ q' ∈ C.lanes l .consumer, y.who = C.part .consumer q' := by
        obtain ⟨s2, t2, m2, w2, a2, -, h2⟩ := B.ledger.shows y ym
        unfold Plan.Means at h2; rw [ya] at h2; obtain ⟨rfl, -⟩ := h2; exact ⟨t2, m2, w2⟩
      have own : C.view.owns .producer (C.part .producer q) y.epoch :=
        ⟨F.live qm, _, F.seat qm, rfl, y.epoch, by simp [Crew.seat]⟩
      obtain ⟨v, vm, va, vw, ve⟩ := g (C.part .producer q) y.epoch rfl own (by
        rw [wc]; show 0 ∈ C.view.chan.fullTo.getD 0 []; rw [F.tables.1]; exact .head _)
      obtain ⟨u, um, ua, uw, ue, -⟩ := inv.closes v vm _ va
      obtain ⟨-, -, h⟩ := inv.takes u um _ ua
      obtain ⟨j, lt, e⟩ := h _ (F.seat qm)
        (by rw [uw, vw]; rfl)
      rw [uw, vw] at lt
      change j < cs.taken .producer _ at lt
      rw [(B.ties _ q qm).taken] at lt
      have := B.once o q qm
      rw [ue, ve] at e; simp only [Crew.seat, Nat.zero_add, Nat.one_mul] at e; omega
    have go : ∀ {i j ei ej x t e a y t' e' a'}, tr[i]? = some ei → tr[j]? = some ej → i ≠ j →
      Used C l tr pos R cs.tr i ei c x .producer t e a →
        Used C l tr pos R cs.tr j ej c y .consumer t' e' a' → Cert.Clash e e' → x.epoch % C.depth = y.epoch % C.depth →
        Orders C.policy tr i j := by
      intro i j ei ej x t e a y t' e' a' hi hj ne U U' cl slot
      rw [Nat.mod_eq_of_lt (first U.mem U.act U.lane U.who), Nat.mod_eq_of_lt (second U'.mem U'.act)] at slot
      have ax := (inv.uses x U.mem _ _ U.act).1; have ay := (inv.uses y U'.mem _ _ U'.act).1
      simp only [Cert.Chan.admits, Bool.and_eq_true, List.contains_iff_mem] at ax ay
      have rk : ∀ s, 0 ∈ C.view.ranks s := by
        intro s
        obtain ⟨t,m⟩ := List.exists_mem_of_length_pos (F.crewed s)
        exact List.mem_flatMap.mpr ⟨_, F.seat m, (F.live m).1⟩
      have ex : x.who.cta = 0 := by rw [U.who]; rfl
      have ey : y.who.cta = 0 := by rw [U'.who]; rfl
      have lk := Cert.linked F.check ax.1 ay.1 cl (rk .producer) (rk .consumer) (r := 0) (touch F _) (touch F _)
      refine B.orders F D hi hj ne U U' cl (fun _ h => ?_)
        (Cert.opposite seat inv (k := 0) U.mem U'.mem U.act U'.act cl (by rw [ex, ey]; exact lk) (by
        show x.epoch + 0 * _ = y.epoch; omega))
      have d := U.does
      have nt : ¬ (C.mech .producer t).manual = true := by
        rw [show (C.mech .producer t).manual = false from (F.layout.2.2.2.1 _ (F.member U.lane).1).2.1 o]; decide
      cases a <;> simp only [Plan.Does] at d
      · exact nt d.2.1
      · exact nt d.2.1
      · exact nt d.2.1
      · rw [d.1] at h; cases h
      · rw [d.1] at h; cases h
      · exact nt d.2.1
      · rcases d.2 with ⟨-, rfl⟩ | ⟨-, rfl, -⟩ <;> cases h
    cases s <;> cases s'
    · exact absurd ⟨rfl, by
        rw [← Nat.mod_eq_of_lt (first U.mem U.act U.lane U.who), ← Nat.mod_eq_of_lt (first U'.mem U'.act U'.lane U'.who)]
        exact slot⟩ away
    · exact .inl (go hi hj ne U U' cl slot)
    · exact .inr (go hj hi ne.symm U' U cl' slot.symm)
    · exact absurd ⟨rfl, by
        rw [← Nat.mod_eq_of_lt (second U.mem U.act), ← Nat.mod_eq_of_lt (second U'.mem U'.act)]; exact slot⟩ away
  · have ex : x.who.cta = 0 := by rw [U.who]; rfl
    have ey : y.who.cta = 0 := by rw [U'.who]; rfl
    exact ((Cert.certContract _ _ F.check).raceFree cs B.reach x U.mem y U'.mem 0 s s' e e'
      ⟨U.act, U'.act, cl, slot, away, by rw [ex]; exact touch F _, by rw [ey]; exact touch F _⟩).imp
      (B.orders F D hi hj ne U U' cl fun h => absurd h o) (B.orders F D hj hi ne.symm U' U cl' fun h => absurd h o)

end Warpdrive.Tier2
