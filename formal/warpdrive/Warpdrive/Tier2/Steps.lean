import Warpdrive.Tier2.Core

/-! # `Core` is preserved -/
namespace Warpdrive.Tier2
open FencePolicy (Side)
open Cert (upd)

variable {C : Plan} {l : Launch} {T : Nat} {tr : List Event} {word word' : Nat → Word} {fl : List Flight} {gh gh' : Nat → Ghost}
  {cs : Cert.State} {pos : Nat → Nat} {R : Ring}

theorem Core.keepCopies (B : Core C l tr word fl gh cs pos R) {cs' : Cert.State} {pos' : Nat → Nat} {R' : Ring}
    {tr' : List Event}
    (old : ∀ x ∈ cs'.tr, x.act = .use .producer cpWrite → x ∈ cs.tr)
    (at_ : ∀ x ∈ cs.tr, pos' x.time = pos x.time) (earlier : ∀ x ∈ cs.tr, tr'[pos x.time]? = tr[pos x.time]?)
    (held : ∀ t ∈ C.lanes l .producer, R.shut .producer t < R'.shut .producer t ∨
      (R'.shut .producer t = R.shut .producer t ∧ (gh' t).copied = (gh t).copied)) : Copies C l tr' gh' cs' pos' R' := by
  have back : ∀ {t x a n}, CopyAt C tr' cs' pos' t x a n → CopyAt C tr cs pos t x a n := by
    rintro t x a n ⟨m,h,w,g⟩; have xm := old x m h
    rw [at_ x xm, earlier x xm] at g; exact ⟨xm,h,w,g⟩
  constructor
  · intro t tm x a n h
    have cur := B.copies.current t tm x a n (back h)
    rcases held t tm with lt | ⟨eq,e⟩
    · left; rcases cur with lt | ⟨eq,-⟩ <;> omega
    · rw [eq,e]; exact cur
  · intro t tm x a n y b k xh yh ep ne
    have hx := back xh; have hy := back yh
    rw [at_ x hx.1, at_ y hy.1] at ne
    exact B.copies.apart t tm x a n y b k hx hy ep ne

theorem Core.copiesStep (B : Core C l tr word fl gh cs pos R) {R' : Ring} {e : Event}
    (sh : R'.shut = R.shut) (hg : ∀ t ∈ C.lanes l .producer, gh' t = gh t) : Copies C l (tr ++ [e]) gh' cs pos R' :=
  B.keepCopies (fun _ m _ => m) (fun _ _ => rfl) (fun x m => List.getElem?_append_left (B.ledger.bound (B.ledger.time x m)))
    (fun t m => .inr ⟨by rw [sh], by rw [hg t m]⟩)

/-- Counting ignores a barrier's arrival count. -/
theorem Good.recount {S : Shape} {R : Ring} (G : Good S R) {w : Side → Nat → Word}
    (h : ∀ s, ∀ i < S.depth, (w s i).phase = (R.word s i).phase ∧ (w s i).arrived = (R.word s i).arrived ∧
      (w s i).debt = (R.word s i).debt) :
    Good S { R with word := w } := by
  refine ⟨G.pos, G.nodup, G.crew, G.single, G.heads, G.span, G.armed, ?_, G.sends, fun s i hi => ?_⟩
  · intro s t m i hi; dsimp only; rw [(h _ _ hi).1]; exact G.lead s t m i hi
  have g := G.slot s i hi
  obtain ⟨a, b, c⟩ := h s i hi
  unfold Slot at g ⊢
  simp only [a, b, c]
  exact g

theorem Plan.Tie.congr {R' : Ring} {g s t} (H : C.Tie l cs R g s t) (a : R'.taken = R.taken) (b : R'.shut = R.shut)
    (c : R'.sent = R.sent) : C.Tie l cs R' g s t := by
  obtain ⟨h1, h2, h3, h4, h5, h6⟩ := H
  exact ⟨h1, by rw [a]; exact h2, by rw [a]; exact h3, by rw [a, b]; exact h4, by rw [a, b]; exact h5,
    ⟨h6.held, by rw [b, c]; exact h6.even, by rw [b, c]; exact h6.behind⟩⟩

/-- An instruction that signals no barrier of the channel. -/
theorem Core.event (B : Core C l tr word fl gh cs pos R) (F : C.Fit l T) (t : Nat) (a : Act)
    (hw : ∀ s, ∀ i < C.depth, a.word ≠ some (C.word s i))
    (hp : ∀ w c, a = .pass w c → ∀ s, ∀ i < C.depth, w = C.word s i → c ≤ (word w).phase)
    (same : ∀ s, ∀ i < C.depth, (word' (C.word s i)).phase = (word (C.word s i)).phase ∧
      (word' (C.word s i)).arrived = (word (C.word s i)).arrived ∧ (word' (C.word s i)).debt = (word (C.word s i)).debt)
    (hg : ∀ s, ∀ t ∈ C.lanes l s, gh' t = gh t) :
    ∃ R', Core C l (tr ++ [.step t a]) word' (if a.async then fl ++ [⟨tr.length, t, a⟩] else fl) gh' cs pos R' ∧
      R'.shut = R.shut := by
  have mem : ∀ {f}, f ∈ (if a.async then fl ++ [⟨tr.length, t, a⟩] else fl) → f ∈ fl ∨ f = ⟨tr.length, t, a⟩ := by
    intro f; split
    · simp
    · exact .inl
  have ph : ∀ s, ∀ i < C.depth, (word' (C.word s i)).phase = (R.word s i).phase := fun s i hi => by
    rw [(same s i hi).1, B.wired s i hi]
  refine ⟨{ R with word := fun s i => word' (C.word s i) }, ⟨B.log.step t a, B.good.recount fun s i hi => ?_,
    fun _ _ _ => rfl, ?_, ?_,
    B.reach, ?_, ?_, B.norest, ?_, B.closes, ?_, ?_, B.once,
    fun s t m tm x xm a w e => (B.relayed s t m tm x xm a w e).mono (List.prefix_append ..),
    B.copiesStep rfl (hg _)⟩, rfl⟩
  · rw [B.wired s i hi]; exact same s i hi
  · intro s i hi
    refine (B.air s i hi).trans (.of_eq ?_)
    split
    · rw [List.filterMap_append]
      have : a.due (C.word s i) = none := Act.due_none.mpr (hw s i hi)
      simp [this]
    · rfl
  · intro f m s i hi e
    rcases mem m with m | rfl
    · exact B.kinds f m s i hi e
    · exact absurd e (hw s i hi)
  · intro s t m; rw [hg s t m]; exact (B.ties s t m).congr rfl rfl rfl
  · intro t m h; rw [hg _ t m]; exact B.rest t m h
  · intro t m; rw [hg _ t m]; exact B.todo t m
  · refine B.ledger.event B.log F _ (fun f m => (mem m).imp id fun h => by rw [h]) (fun s i hi => .inl (ph s i hi)) ?_ ?_
    · intro t w c e s i hi q
      cases e
      dsimp only; rw [(same s i hi).1, ← q]; exact hp w c rfl s i hi q
    · intro i t a g e; cases e
  · intro t m h tk x xm xa xe
    obtain ⟨bs, e, h⟩ := B.left t m h tk x xm xa xe
    refine ⟨bs, by rw [hg _ t m]; exact e, fun {t' a n w} g => ?_⟩
    rcases at_snoc.mp g with g | ⟨g, -⟩
    · exact h g
    · exact absurd g (Nat.ne_of_lt (B.ledger.bound (B.ledger.time x xm)))

/-- An asynchronous effect lands. -/
theorem Core.land (B : Core C l tr word fl gh cs pos R) (F : C.Fit l T) {f : Flight} (m : f ∈ fl)
    (ready : ∀ g ∈ fl, g.tid = f.tid → g.pos < f.pos → ¬ f.act.awaits g.act)
    (cnt : ∀ s, ∀ i < C.depth, f.act.word = some (C.word s i) → (word (C.word s i)).count = C.heads l s) :
    ∃ R', Core C l (tr ++ [.land f.pos f.tid f.act (f.act.word.elim 0 fun w => (word w).phase)])
      (fun w => if f.act.word = some w then (word w).land f.act else word w) (fl.erase f) gh cs pos R' ∧
      R'.shut = R.shut := by
  have L := B.log.land m (f.act.word.elim 0 fun w => (word w).phase) ready
  have sub : ∀ {g}, g ∈ fl.erase f → g ∈ fl := List.mem_of_mem_erase
  have perm : ∀ w, (fl.filterMap fun f => f.act.due w).Perm (((f.act.due w).toList) ++
    (fl.erase f).filterMap fun f => f.act.due w) := by
    intro w
    refine ((List.perm_cons_erase m).filterMap _).trans (.of_eq ?_)
    rw [List.filterMap_cons]; cases f.act.due w <;> rfl
  have hland : ∀ i t a g, Event.land f.pos f.tid f.act (f.act.word.elim 0 fun w => (word w).phase) = .land i t a g →
      ∀ x ∈ cs.tr, ∀ s, C.Sends s x → pos x.time = i → g = x.epoch / C.depth := by
    intro i t a g e x xm s sd p
    injection e with e1 e2 e3 e4
    obtain ⟨t', -, -, a', g', w, -⟩ := (B.ledger.shows x xm).sends F sd
    have := (B.log.flying f m).1
    rw [e1, ← p, g'] at this
    simp only [Option.some.injEq, Event.step.injEq] at this
    have hi := Nat.mod_lt x.epoch F.depth
    have b := B.ledger.flying x xm s sd f m (e1.trans p.symm)
    rw [← e4, ← this.2, w]
    dsimp only [Option.elim] at b ⊢
    rw [← b, B.wired s _ hi]
  have left : ∀ t ∈ C.lanes l .producer, C.byBytes .producer = true → R.taken .producer t = R.shut .producer t + 1 →
      ∀ x ∈ cs.tr, x.act = .use .producer fill → x.epoch = R.shut .producer t → ∃ bs, (gh t).todo = some bs ∧
      ∀ {t' a n w : Nat}, (tr ++ [Event.land f.pos f.tid f.act (f.act.word.elim 0 fun w => (word w).phase)])[pos x.time]? =
        some (.step t' (.copy a n w)) → ∀ b ∈ bs, a + n ≤ b.at (x.epoch % C.depth) ∨ b.at (x.epoch % C.depth) + b.bytes ≤ a := by
    intro t m h tk x xm xa xe
    obtain ⟨bs, e, h⟩ := B.left t m h tk x xm xa xe
    refine ⟨bs, e, fun {t' a n w} g => ?_⟩
    rcases at_snoc.mp g with g | ⟨-, g⟩
    · exact h g
    · cases g
  by_cases cov : ∃ s, ∃ i < C.depth, f.act.word = some (C.word s i)
  · obtain ⟨s, i, hi, e⟩ := cov
    have k := B.kinds f m s i hi e
    have others : ∀ s', ∀ i' < C.depth, ¬(s' = s ∧ i' = i) → C.word s i ≠ C.word s' i' := by
      intro s' i' hi' ne h
      obtain ⟨rfl, rfl⟩ := F.word_inj hi hi' h; exact ne ⟨rfl, rfl⟩
    have c1 : (R.word s i).count = C.heads l s := by rw [B.wired s i hi, cnt s i hi e]
    obtain ⟨x, dx, act⟩ : ∃ x, f.act.due (C.word s i) = some x ∧
        ((C.byBytes s = true ∧ (word (C.word s i)).land f.act = { R.word s i with debt := (R.word s i).debt - x }.settle) ∨
        (C.byBytes s = false ∧ (word (C.word s i)).land f.act = (R.word s i).arrive 1)) := by
      rw [B.wired s i hi]
      rcases k with ⟨h, a, n, q⟩ | ⟨h, q | q⟩ <;> rw [q]
      · exact ⟨n, by simp [Act.due], .inl ⟨h, rfl⟩⟩
      all_goals exact ⟨0, by simp [Act.due], .inr ⟨h, rfl⟩⟩
    have pm : (R.fly s i).Perm (x :: (fl.erase f).filterMap fun f => f.act.due (C.word s i)) := by
      have := (B.air s i hi).trans (perm (C.word s i)); rw [dx] at this; exact this
    obtain ⟨⟨done, G⟩, ph⟩ := B.good.landed (s := s) (i := i) (x := x) hi pm c1 act
    have nw : ∀ s', ∀ i' < C.depth, ¬(s' = s ∧ i' = i) → f.act.word ≠ some (C.word s' i') := fun s' i' hi' ne h =>
      others s' i' hi' ne (Option.some.inj (e.symm.trans h))
    refine ⟨_, ⟨L, G, ?_, ?_, fun g gm => B.kinds g (sub gm), B.reach, fun s t m => (B.ties s t m).congr rfl rfl rfl, B.rest,
      B.norest, B.todo, B.closes, ?_, left, B.once,
      fun s t m tm x xm a w e => (B.relayed s t m tm x xm a w e).mono (List.prefix_append ..),
    B.copiesStep rfl (fun _ _ => rfl)⟩, rfl⟩
    · intro s' i' hi'
      by_cases q : s' = s ∧ i' = i
      · obtain ⟨rfl, rfl⟩ := q; simp [e]
      · dsimp only; rw [set2_other q, if_neg (nw s' i' hi' q)]; exact B.wired s' i' hi'
    · intro s' i' hi'
      by_cases q : s' = s ∧ i' = i
      · obtain ⟨rfl, rfl⟩ := q; simp
      · dsimp only; rw [set2_other q]
        have := perm (C.word s' i')
        rw [Act.due_none.mpr (nw s' i' hi' q)] at this
        exact (B.air s' i' hi').trans this
    · refine B.ledger.event B.log F _ (fun g gm => .inl (sub gm)) (fun s' i' hi' => ?_) (by simp) hland
      by_cases q : s' = s ∧ i' = i
      · obtain ⟨rfl, rfl⟩ := q
        dsimp only; rw [set2_self]
        rcases ph with ph | ph
        · exact .inl ph
        · refine .inr ⟨?_, fun g gm _ h => ?_⟩
          · rcases act with ⟨-, h⟩ | ⟨-, h⟩ <;> rw [h] <;> simp only [Word.arrive, Word.settle] <;> split <;> simp
          · have : (g.act.due (C.word s' i')).isSome = true := by
              rcases B.kinds g (sub gm) s' i' hi' h with ⟨-, a, n, q⟩ | ⟨-, q | q⟩ <;> rw [q] <;> simp [Act.due]
            obtain ⟨y, hy⟩ := Option.isSome_iff_exists.mp this
            have : y ∈ (fl.erase f).filterMap fun f => f.act.due (C.word s' i') := List.mem_filterMap.mpr ⟨g, gm, hy⟩
            rw [ph] at this; cases this
      · dsimp only; rw [set2_other q]; exact .inl rfl
  · have nw : ∀ s', ∀ i' < C.depth, f.act.word ≠ some (C.word s' i') := fun s' i' hi' h => cov ⟨s', i', hi', h⟩
    refine ⟨R, ⟨L, B.good, ?_, ?_, fun g gm => B.kinds g (sub gm), B.reach, B.ties, B.rest, B.norest, B.todo, B.closes,
      ?_, left, B.once, fun s t m tm x xm a w e => (B.relayed s t m tm x xm a w e).mono (List.prefix_append ..),
    B.copiesStep rfl (fun _ _ => rfl)⟩, rfl⟩
    · intro s' i' hi'; rw [if_neg (nw s' i' hi')]; exact B.wired s' i' hi'
    · intro s' i' hi'
      have := perm (C.word s' i')
      rw [Act.due_none.mpr (nw s' i' hi')] at this
      exact (B.air s' i' hi').trans this
    · exact B.ledger.event B.log F _ (fun g gm => .inl (sub gm)) (fun _ _ _ => .inl rfl) (by simp) hland

/-! ## Operations of a crew lane at the end of the trace -/

/-- No landing of the newest instruction. -/
theorem Log.fresh (L : Log tr fl) {p : Nat} (len : tr.length = p + 1) {j t g : Nat} {a : Act} :
    tr[j]? ≠ some (.land p t a g) := by
  intro h; have := lt_of_get h; have := (L.landed h).1; omega

theorem upd_self {α} {f : Side → Cert.Part → α} {s p a} : upd f s p a s p = a := by simp [upd]
theorem upd_other {α} {f : Side → Cert.Part → α} {s p a s' p'} (h : ¬(s' = s ∧ p' = p)) : upd f s p a s' p' = f s' p' := by
  simp [upd, h]

/-- The Tier 1 trace grew, and `pos` still places its older events. -/
def Ext (cs : Cert.State) (pos : Nat → Nat) (cs' : Cert.State) (pos' : Nat → Nat) : Prop :=
  cs.tr ⊆ cs'.tr ∧ ∀ x ∈ cs.tr, pos' x.time = pos x.time

theorem Ext.refl : Ext cs pos cs pos := ⟨List.Subset.refl _, fun _ _ => rfl⟩
theorem Ext.trans {c1 c2 c3 p1 p2 p3} (a : Ext c1 p1 c2 p2) (b : Ext c2 p2 c3 p3) : Ext c1 p1 c3 p3 :=
  ⟨List.Subset.trans a.1 b.1, fun x m => (b.2 x (a.1 m)).trans (a.2 x m)⟩

/-- The event completes bulk stores, or closes a group of them. -/
def _root_.Warpdrive.Cert.Act.groups : Cert.Act → Bool
  | .fence .bulkCommit | .fence (.bulkWait _) => true
  | _ => false

/-- The newer events are none about groups. -/
def Calm (cs cs' : Cert.State) : Prop :=
  ∃ es, cs'.tr = es ++ cs.tr ∧ ∀ x ∈ es, x.act.groups = false ∧ cs.tr.length ≤ x.time

theorem Calm.refl : Calm cs cs := ⟨[], rfl, by simp⟩
theorem Calm.trans {c1 c2 c3} (a : Calm c1 c2) (b : Calm c2 c3) : Calm c1 c3 := by
  obtain ⟨es, e, h⟩ := a; obtain ⟨es', e', h'⟩ := b
  refine ⟨es' ++ es, by rw [e', e, List.append_assoc], fun x m => ?_⟩
  rcases List.mem_append.mp m with m | m
  · have := h' x m; rw [e, List.length_append] at this; exact ⟨this.1, by omega⟩
  · exact h x m
theorem Calm.one {c1 c2 : Cert.State} {x} (e : c2.tr = x :: c1.tr) (h : x.act.groups = false) (le : c1.tr.length ≤ x.time) :
    Calm c1 c2 := ⟨[x], e, fun y m => by rw [List.mem_singleton] at m; subst m; exact ⟨h, le⟩⟩

/-- No lane of a warp that signals through its elected one gave a stage back. -/
structure Keeps (C : Plan) (cs : Cert.State) (pos : Nat → Nat) (R : Ring) (cs' : Cert.State) (pos' : Nat → Nat) (R' : Ring) :
    Prop where
  ext : Ext cs pos cs' pos'
  shut : ∀ s t, C.mech s t = .warps → R'.shut s t = R.shut s t
  closes : ∀ s, ∀ x ∈ cs'.tr, x.act = .close s → C.view.chan.signals s x.who.role (· == .warps) = true → x ∈ cs.tr
  calm : Calm cs cs'

theorem Keeps.refl : Keeps C cs pos R cs pos R := ⟨.refl, fun _ _ _ => rfl, fun _ _ h _ _ => h, .refl⟩
theorem Keeps.trans {c1 c2 c3 p1 p2 p3 R1 R2 R3} (a : Keeps C c1 p1 R1 c2 p2 R2) (b : Keeps C c2 p2 R2 c3 p3 R3) :
    Keeps C c1 p1 R1 c3 p3 R3 :=
  ⟨a.ext.trans b.ext, fun s t h => (b.shut s t h).trans (a.shut s t h),
    fun s x m c w => a.closes s x (b.closes s x m c w) c w,
    a.calm.trans b.calm⟩

theorem Keeps.other {cs' pos'} {R' : Ring} {s t v} (F : C.Fit l T) (m : t ∈ C.lanes l s)
    (ex : Ext cs pos cs' pos') (ne : C.mech s t ≠ .warps)
    (sh : R'.shut = set2 R.shut s t v) (cx : ∀ x ∈ cs'.tr, ∀ s', x.act = .close s' → x ∈ cs.tr ∨ (s' = s ∧ x.who = C.part s t))
    (cm : Calm cs cs') : Keeps C cs pos R cs' pos' R' := by
  refine ⟨ex, fun s' u h => ?_, fun s' x xm c w => ?_, cm⟩
  · rw [sh]; exact set2_other (by rintro ⟨rfl,rfl⟩; contradiction)
  · rcases cx x xm s' c with old | ⟨rfl, who⟩
    · exact old
    · rw [who, F.signal m] at w; exact absurd (eq_of_beq w) ne

/-- What a lane's step does to the Tier 1 trace: no lane of a warp gave a stage back, and an event about groups is the
only new one, of the newest instruction. -/
structure Grown (C : Plan) (cs : Cert.State) (pos : Nat → Nat) (R : Ring) (cs' : Cert.State) (pos' : Nat → Nat) (R' : Ring)
    (n : Nat) : Prop where
  ext : Ext cs pos cs' pos'
  shut : ∀ s t, C.mech s t = .warps → R'.shut s t = R.shut s t
  closes : ∀ s, ∀ x ∈ cs'.tr, x.act = .close s → C.view.chan.signals s x.who.role (· == .warps) = true → x ∈ cs.tr
  groups : Calm cs cs' ∨ ∃ x, cs'.tr = x :: cs.tr ∧ x.time = cs.tr.length ∧ pos' x.time + 1 = n

theorem Keeps.grown {cs' pos'} {R' : Ring} {n} (K : Keeps C cs pos R cs' pos' R') : Grown C cs pos R cs' pos' R' n :=
  ⟨K.ext, K.shut, K.closes, .inl K.calm⟩

/-- A lane takes its next epoch at the newest instruction: a wait that passed, or a first-lap access, which awaits
nothing. -/
theorem Core.take (B : Core C l tr word fl gh cs pos R) (F : C.Fit l T) {s t p a g} (m : t ∈ C.lanes l s)
    (len : tr.length = p + 1)
    (last : tr[p]? = some (.step t a)) (tk : C.take s (gh t) = .ok g)
    (all : R.taken s t / C.depth + 1 ≤ (R.word s.flip (R.taken s t % C.depth)).phase + ahead s)
    (saw : 1 ≤ R.taken s t / C.depth + 1 - ahead s →
      a = .pass (C.word s.flip (R.taken s t % C.depth)) (R.taken s t / C.depth + 1 - ahead s)) :
    g.held = true ∧ g.todo = none ∧ ∃ cs' pos' R', Core C l tr word fl (setg gh t g) cs' pos' R' ∧ Keeps C cs pos R cs' pos' R' ∧
      R'.shut s t = R.taken s t := by
  unfold Plan.take at tk
  split at tk
  · cases tk
  rename_i nh; replace nh := eq_false_of_ne_true nh
  split at tk
  · cases tk
  rename_i nd; replace nd : (gh t).due = 0 := Decidable.not_not.mp nd
  split at tk
  · cases tk
  rename_i on
  unfold Ghost.run at tk
  cases sk : seek (.take s) (gh t).cont with
  | none => rw [sk] at tk; cases tk
  | some k =>
  rw [sk] at tk; cases tk
  obtain ⟨t1, t2, t3, -, t5, t6⟩ := B.ties s t m
  obtain ⟨i1, i2, i3⟩ := t5 nh
  rw [← t1] at sk
  obtain ⟨cs', r', ⟨ct, etr⟩, tk', hd'⟩ := do_take B.reach sk (F.seat m) rfl rfl rfl t2 (B.grant F all)
  refine ⟨rfl, rfl, cs', fun i => if i = cs.tr.length then p else pos i,
    { R with taken := set2 R.taken s t (R.taken s t + 1) }, ⟨B.log, B.good.take m rfl i1.symm all, B.wired, B.air,
    B.kinds, r', ?_, ?_, B.norest, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩, ⟨⟨?_, ?_⟩, fun _ _ _ => rfl, ?_, .one etr rfl (Nat.le_refl _)⟩, i1.symm⟩
  · refine ties_update F m B.ties ⟨by simp [ct], ?_, ?_, ?_, by simp, ⟨fun _ => nd, t6.even, t6.behind⟩⟩ (fun q h => by simp [ct, h])
      (fun s' q h => by rw [tk', upd_other h])
      (fun s' q h => by rw [hd', upd_other h]) (fun s' t' h => set2_other h) (fun _ _ _ => rfl)
      (fun _ _ _ _ => rfl)
    · rw [tk', upd_self]; simp
    · simp only [set2_self]; exact t3.next F.depth
    · intro _; rw [hd', upd_self, i2]; simp [i1]
  · intro t' m' h
    by_cases e : t' = t
    · subst e
      have := B.rest t' m' h
      rw [setg_self]; rw [this]
      by_cases sp : s = .producer
      · subst sp; rw [i3]
      · exact absurd (F.part_ne m m' (fun c => sp c.1.symm)).2.2 (by simp)
    · rw [setg_ne e]; exact B.rest t' m' h
  · intro t' m' bs h
    by_cases e : t' = t
    · subst e; rw [setg_self] at h; cases h
    · rw [setg_ne e] at h; exact B.todo t' m' bs h
  · intro s' t' m' n h
    obtain ⟨x, xm, h⟩ := B.closes s' t' m' n h
    exact ⟨x, by rw [etr]; exact .tail _ xm, h⟩
  · rw [etr]
    refine B.ledger.log len rfl ⟨s, t, m, rfl, a, last, rfl, by simpa using saw⟩ (fun s' sd => ?_) (B.log.fresh len)
      (fun s' h => ?_)
    · rcases sd.1 with h | h <;> cases h
    · cases h
  · intro t' m' h tk2 x xm xa xe
    rw [etr] at xm
    rcases List.mem_cons.mp xm with rfl | xo
    · cases xa
    clear xm
    have px : (if x.time = cs.tr.length then p else pos x.time) = pos x.time := if_neg (Nat.ne_of_lt (B.ledger.time x xo))
    dsimp only at tk2 xe ⊢; rw [px]
    by_cases e : Side.producer = s ∧ t' = t
    · obtain ⟨rfl, rfl⟩ := e
      obtain ⟨s', t', m2, w, a', -, h'⟩ := B.ledger.shows x xo
      unfold Plan.Means at h'; rw [xa] at h'
      obtain ⟨rfl, -⟩ := h'
      obtain ⟨u, cu⟩ := F.single .producer h
      rw [cu, List.mem_singleton] at m2 m'; subst m2 m'
      have := use_taken F B.reach xo m xa w
      rw [t2, xe, ← i1] at this
      exact absurd this (Nat.lt_irrefl _)
    · rw [set2_other e] at tk2
      rw [setg_ne (F.part_ne m m' e).2.2]; exact B.left t' m' h tk2 x xo xa xe
  · intro o t' m'
    by_cases e : Side.producer = s ∧ t' = t
    · obtain ⟨rfl, rfl⟩ := e
      simp only [set2_self]
      simp only [o, beq_self_eq_true, Bool.and_self, Bool.true_and, Bool.not_eq_true', decide_eq_false_iff_not,
        Decidable.not_not] at on
      rcases t3 with ⟨e, -⟩ | ⟨h, -⟩
      · omega
      · omega
    · dsimp only; rw [set2_other e]; exact B.once o t' m'
  · intro s' t' man m' x xm xa xw xe
    rw [etr] at xm
    rcases List.mem_cons.mp xm with rfl | xm
    · cases xa
    rw [if_neg (Nat.ne_of_lt (B.ledger.time x xm))]
    exact B.relayed s' t' man m' x xm xa xw xe
  · refine B.keepCopies ?_ (fun x xm => if_neg (Nat.ne_of_lt (B.ledger.time x xm))) (fun _ _ => rfl) ?_
    · intro x xm xa; rw [etr] at xm; rcases List.mem_cons.mp xm with rfl | xm
      · cases xa
      · exact xm
    · intro u _; right; refine ⟨rfl, ?_⟩; by_cases e : u = t <;> simp [setg, e]
  · rw [etr]; exact List.subset_cons_self ..
  · intro x xm; exact if_neg (Nat.ne_of_lt (B.ledger.time x xm))
  · intro s' x xm xa _
    rw [etr] at xm
    rcases List.mem_cons.mp xm with rfl | xm
    · cases xa
    · exact xm

theorem setg_todo {g : Ghost} {t : Nat} (h : g.todo = (gh t).todo) (t' : Nat) : (setg gh t g t').todo = (gh t').todo := by
  unfold setg; split
  · rename_i e; rw [e, h]
  · rfl

def Act.record (a : Act) (xs : List (Nat × Nat)) : List (Nat × Nat) :=
  match a with
  | .cp x n => (x, n) :: xs
  | _ => xs

def Act.Fresh (a : Act) (xs : List (Nat × Nat)) : Prop :=
  ∀ x n, a = .cp x n → ∀ b ∈ xs, x + n ≤ b.1 ∨ b.1 + b.2 ≤ x

theorem Core.record (B : Core C l tr word fl gh cs pos R) {p a t n k ac} {cs' : Cert.State} {pos' : Nat → Nat}
    {s} (last : tr[p]? = some (.step t a))
    (etr : cs'.tr = ⟨cs.tr.length, C.part s t, ac, n⟩ :: cs.tr) (px : ∀ x ∈ cs.tr, pos' x.time = pos x.time)
    (pn : pos' cs.tr.length = p) (fresh : a.Fresh (gh t).copied) (ep : ac = .use .producer cpWrite → n = R.shut .producer t) :
    Copies C l tr (setg gh t { gh t with cont := k, copied := a.record (gh t).copied }) cs' pos' R := by
  have back : ∀ {u x v w}, CopyAt C tr cs' pos' u x v w →
      (CopyAt C tr cs pos u x v w ∧ pos' x.time = pos x.time) ∨
      (u = t ∧ x.epoch = R.shut .producer t ∧ a = .cp v w ∧ pos' x.time = p) := by
    rintro u x v w ⟨xm, xa, xw, h⟩
    rw [etr] at xm
    rcases List.mem_cons.mp xm with rfl | xm
    · dsimp only at h; rw [pn, last] at h; cases h; exact .inr ⟨rfl, ep xa, rfl, pn⟩
    · rw [px x xm] at h; exact .inl ⟨⟨xm,xa,xw,h⟩,px x xm⟩
  constructor
  · intro u um x v w h
    rcases back h with ⟨h,-⟩ | ⟨rfl,e,rfl,-⟩
    · rcases B.copies.current _ um _ _ _ h with lt | ⟨e, hm⟩
      · exact .inl lt
      · refine .inr ⟨e, ?_⟩
        by_cases eq : u = t
        · subst eq; rw [setg_self]; cases a <;> simp [Act.record, hm]
        · rw [setg_ne eq]; exact hm
    · exact .inr ⟨e, by simp [Act.record]⟩
  · intro u um x v w y b j hx hy eq ne
    rcases back hx with ⟨h,xp⟩ | ⟨rfl,e,rfl,xp⟩ <;> rcases back hy with ⟨h',yp⟩ | ⟨e',e2,ha,yp⟩
    · exact B.copies.apart u um _ _ _ _ _ _ h h' eq (by rwa [xp,yp] at ne)
    · subst e'; have cur := B.copies.current _ um _ _ _ h
      exact (fresh _ _ ha _ (cur.resolve_left (by omega)).2).symm
    · have cur := B.copies.current _ um _ _ _ h'
      exact fresh _ _ rfl _ (cur.resolve_left (by omega)).2
    · exact absurd (xp.trans yp.symm) ne

/-- The newest instruction makes one more Tier 1 event, which neither takes, fills nor closes. -/
theorem Core.also (B : Core C l tr word fl gh cs pos R) (F : C.Fit l T) {s t p a n k} {ac : Cert.Act} {cs' : Cert.State}
    (m : t ∈ C.lanes l s) (len : tr.length = p + 1) (last : tr[p]? = some (.step t a)) (r' : Cert.Reach C.view cs')
    (dd : Did cs cs' (C.part s t) k ac n) (tk : cs'.taken = cs.taken) (hd : cs'.held = cs.held)
    (fresh : a.Fresh (gh t).copied) (ep : ac = .use .producer cpWrite → n = R.shut .producer t)
    (nf : ∀ s', ac ≠ .use s' fill) (nc : ∀ s', ac ≠ .close s') (mean : C.Means t s ⟨cs.tr.length, C.part s t, ac, n⟩ a) :
    ∃ pos', Core C l tr word fl (setg gh t { gh t with cont := k, copied := a.record (gh t).copied }) cs' pos' R ∧ (ac.groups = false → Keeps C cs pos R cs' pos' R) ∧
      Ext cs pos cs' pos' ∧ pos' cs.tr.length = p := by
  obtain ⟨ct, etr⟩ := dd
  have td : ∀ t', (setg gh t { gh t with cont := k, copied := a.record (gh t).copied } t').todo = (gh t').todo := setg_todo rfl
  have px : ∀ x ∈ cs.tr, (if x.time = cs.tr.length then p else pos x.time) = pos x.time := fun x xm =>
    if_neg (Nat.ne_of_lt (B.ledger.time x xm))
  refine ⟨fun i => if i = cs.tr.length then p else pos i, ⟨B.log, B.good, B.wired, B.air, B.kinds, r', ?_, ?_, B.norest,
    ?_, ?_, ?_, ?_, B.once, ?_, B.record last etr px (if_pos rfl) fresh ep⟩, fun cm => ⟨⟨by rw [etr]; exact List.subset_cons_self .., px⟩, fun _ _ _ => rfl, ?_,
    .one etr cm (Nat.le_refl _)⟩, ⟨by rw [etr]; exact List.subset_cons_self .., px⟩, if_pos rfl⟩
  · obtain ⟨t1, t2, t3, t4, t5, t6⟩ := B.ties s t m
    exact ties_update F m B.ties ⟨by simp [ct], by rw [tk]; exact t2, t3, by rw [hd]; exact t4, by rw [hd]; exact t5,
        ⟨t6.held, t6.even, t6.behind⟩⟩
      (fun q h => by simp [ct, h])
      (fun s' q h => by rw [tk]) (fun s' q h => by rw [hd]) (fun _ _ _ => rfl) (fun _ _ _ => rfl)
      (fun _ _ _ _ => rfl)
  · intro t' m' h; rw [td]; exact B.rest t' m' h
  · intro t' m' bs h; rw [td] at h; exact B.todo t' m' bs h
  · intro s' t' m' n h
    obtain ⟨x, xm, h⟩ := B.closes s' t' m' n h
    exact ⟨x, by rw [etr]; exact .tail _ xm, h⟩
  · rw [etr]
    refine B.ledger.log len rfl ⟨s, t, m, rfl, a, last, mean⟩ (fun s' sd => ?_) (B.log.fresh len) (fun s' h => absurd h (nf s'))
    rcases sd.1 with h | h
    · exact absurd h (nf s')
    · exact absurd h (nc s')
  · intro t' m' h tk x xm xa xe
    rw [etr] at xm
    rcases List.mem_cons.mp xm with rfl | xm
    · exact absurd xa (nf _)
    dsimp only; rw [px x xm, td]
    exact B.left t' m' h tk x xm xa xe
  · intro s' t' man m' x xm xa xw xe
    rw [etr] at xm
    rcases List.mem_cons.mp xm with rfl | xm
    · exact absurd xa (nc _)
    rw [px x xm]
    exact B.relayed s' t' man m' x xm xa xw xe
  · intro s' x xm xa _
    rw [etr] at xm
    rcases List.mem_cons.mp xm with rfl | xm
    · exact absurd xa (nc _)
    · exact xm

/-- A lane uses the stage it holds, other than to fill it. -/
theorem Core.use (B : Core C l tr word fl gh cs pos R) (F : C.Fit l T) {s t p a g e} (m : t ∈ C.lanes l s)
    (len : tr.length = p + 1)
    (last : tr[p]? = some (.step t a)) (hd : (gh t).held = true) (u : (gh t).use s e = .ok g) (nf : e ≠ fill)
    (fresh : a.Fresh (gh t).copied) (dz : C.Does t s e (C.slot (gh t)) a) :
    g.held = true ∧ ∃ cs' pos', Core C l tr word fl (setg gh t { g with copied := a.record (gh t).copied }) cs' pos' R ∧ Keeps C cs pos R cs' pos' R ∧
      ∃ x ∈ cs'.tr, pos' x.time = p ∧ ∃ s e, x.act = .use s e := by
  unfold Ghost.use Ghost.run at u
  cases sk : seek (.use s 0 e) (gh t).cont with
  | none => rw [sk] at u; cases u
  | some k =>
  rw [sk] at u; cases u
  have tie := B.ties s t m
  obtain ⟨b1, b2⟩ := tie.busy hd
  rw [← tie.cont] at sk
  obtain ⟨cs', r', dd, tk', hd'⟩ := do_use B.reach sk b2
  obtain ⟨pos', B', ex, -, px⟩ := B.also F m len last r' dd tk' hd' fresh (by rintro ⟨⟩; rfl) (fun s' h => by injection h with _ h; exact nf h) (by simp)
    ⟨rfl, by dsimp only; rw [← tie.slot F.depth hd]; exact dz⟩
  exact ⟨hd, cs', pos', B', ex rfl, _, by rw [dd.tr]; exact .head _, px, s, e, rfl⟩

/-- A lane fences, closes a group of bulk stores, or waits for some. -/
theorem Core.fence (B : Core C l tr word fl gh cs pos R) (F : C.Fit l T) {s t p a f c} (m : t ∈ C.lanes l s)
    (len : tr.length = p + 1)
    (last : tr[p]? = some (.step t a)) (cp : a.completion = some f) (sk : seek (.fence f) (gh t).cont = some c) :
    ∃ cs' pos', Core C l tr word fl (setg gh t { gh t with cont := c }) cs' pos' R ∧
      Grown C cs pos R cs' pos' R tr.length := by
  rw [← (B.ties s t m).cont] at sk
  obtain ⟨cs', r', dd, tk', hd'⟩ := do_fence B.reach sk
  obtain ⟨pos', B', -, ex, px⟩ := B.also F m len last r' dd tk' hd' (by rintro x n rfl; cases cp) (by simp) (by simp) (by simp)
    (by cases a <;> cases cp <;> first | exact .inr rfl | rfl)
  have e : a.record (gh t).copied = (gh t).copied := by cases a <;> cases cp <;> rfl
  rw [e] at B'
  refine ⟨cs', pos', B', ex, fun _ _ _ => rfl, fun _ x xm xa _ => ?_, .inr ⟨_, dd.tr, rfl, by dsimp only; rw [px, len]⟩⟩
  rw [dd.tr] at xm
  rcases List.mem_cons.mp xm with rfl | xm
  · cases xa
  · exact xm

/-! ## Signals -/

theorem close_sound {p : Cert.Part} {s g g' n} (r : Cert.Reach C.view cs) (ct : cs.cont p = g.cont)
    (hd : cs.held s p = [n]) (h : C.close s g = .ok g') :
    g'.held = false ∧ g'.todo = none ∧ g'.taken = g.taken ∧ g'.due = g.due ∧ ∃ cs', Cert.Reach C.view cs' ∧
      cs'.cont = (fun q => if q = p then g'.cont else cs.cont q) ∧ cs'.taken = cs.taken ∧ cs'.held = upd cs.held s p [] ∧
      ∃ es, (es = cs.tr ∨ (C.once = true ∧ ∃ k, es = ⟨cs.tr.length, p, .fence (.run k), 0⟩ :: cs.tr)) ∧
        cs'.tr = ⟨es.length, p, .close s, n⟩ :: es := by
  unfold Plan.close Ghost.run at h
  rw [← ct] at h
  cases sk : seek (.close s 0) (cs.cont p) with
  | some k =>
    rw [sk] at h; cases h
    obtain ⟨cs', r', dd, tk, hd'⟩ := do_close r sk hd
    exact ⟨rfl, rfl, rfl, rfl, cs', r', dd.cont, tk, hd', cs.tr, .inl rfl, dd.tr⟩
  | none =>
    rw [sk] at h
    dsimp only at h
    split at h
    · rename_i o
      simp only [Bool.and_eq_true] at o
      cases s1 : seek (.fence (.run .tmemLoad)) (cs.cont p) with
      | none => rw [s1] at h; cases h
      | some k1 =>
      rw [s1] at h
      dsimp only [bind, Except.bind] at h
      cases s2 : seek (.close s 0) k1 with
      | none => rw [s2] at h; cases h
      | some k2 =>
      rw [s2] at h; cases h
      obtain ⟨c1, r1, d1, t1, h1⟩ := do_fence r s1
      obtain ⟨cs', r', dd, tk, hd'⟩ := do_close (p := p) (s := s) (k := k2) (n := n)
        r1 (by rw [d1.cont]; simpa using s2) (by rw [h1]; exact hd)
      refine ⟨rfl, rfl, rfl, rfl, cs', r', ?_, tk.trans t1, by rw [hd', h1], _, .inr ⟨o.1, .tmemLoad, rfl⟩, by rw [dd.tr, d1.tr]⟩
      rw [dd.cont, d1.cont]; funext q; dsimp only; split <;> rfl
    · cases h

namespace Plan.Ledger
/-- Barriers complete phases; the traces stay. -/
theorem phase {es : List Cert.Event} {ph ph' : Side → Nat → Nat} (B : C.Ledger l tr fl es pos ph) (L : Log tr fl)
    (F : C.Fit l T)
    (hph : ∀ s, ∀ i < C.depth, ph' s i = ph s i ∨ (ph s i ≤ ph' s i ∧ ∀ f ∈ fl, f.act.word ≠ some (C.word s i))) :
    C.Ledger l tr fl es pos ph' := by
  refine ⟨B.shows, B.time, B.mono, B.bound, ?_, B.label, ?_, B.fills⟩
  · intro x m s sd f fm fp
    have b := B.flying x m s sd f fm fp
    rcases hph s _ (Nat.mod_lt x.epoch F.depth) with h | ⟨-, h⟩
    · rw [h, b]
    · obtain ⟨t, -, -, a, g, w, -⟩ := (B.shows x m).sends F sd
      have := (L.flying f fm).1
      rw [fp, g] at this
      simp only [Option.some.injEq, Event.step.injEq] at this
      exact absurd (this.2 ▸ w) (h f fm)
  · intro j t w c h s i hi e
    rcases hph s i hi with h' | ⟨h', -⟩
    · rw [h']; exact B.passes h s i hi e
    · exact Nat.le_trans (B.passes h s i hi e) h'

/-- The newest instruction closes an epoch, perhaps after a completion that `once` lets it skip. -/
theorem shut {es0 es : List Cert.Event} {ph : Side → Nat → Nat} (B : C.Ledger l tr fl es0 pos ph) (L : Log tr fl) (F : C.Fit l T) {s t p a n}
    (m : t ∈ C.lanes l s) (len : tr.length = p + 1) (last : tr[p]? = some (.step t a))
    (ee : es = es0 ∨ (C.once = true ∧ ∃ k, es = ⟨es0.length, C.part s t, .fence (.run k), 0⟩ :: es0))
    (mean : ∀ tm, C.Means t s ⟨tm, C.part s t, .close s, n⟩ a)
    (hfly : (C.mech s t).manual = false → ph s (n % C.depth) = n / C.depth) :
    ∃ pos', C.Ledger l tr fl (⟨es.length, C.part s t, .close s, n⟩ :: es) pos' ph ∧ (∀ x ∈ es0, pos' x.time = pos x.time) ∧
      pos' es.length = p := by
  have one : ∀ {es pos}, C.Ledger l tr fl es pos ph → C.Ledger l tr fl (⟨es.length, C.part s t, .close s, n⟩ :: es)
    (fun i => if i = es.length then p else pos i) ph := by
    intro es pos B
    refine B.log len rfl ⟨s, t, m, rfl, a, last, mean _⟩ (fun s' sd => ?_) (L.fresh len) (fun s' h => by cases h)
    rcases sd.1 with h | h <;> cases h
    have h := sd.2; dsimp only at h; rw [F.signal m] at h
    exact hfly (by revert h; cases C.mech s t <;> simp [FencePolicy.Mech.manual, FencePolicy.Mech.async])
  rcases ee with rfl | ⟨o, k, rfl⟩
  · exact ⟨_, one B, fun x xm => if_neg (Nat.ne_of_lt (B.time x xm)), if_pos rfl⟩
  · have B1 := B.log (x := ⟨es0.length, C.part s t, .fence (.run k), 0⟩) len rfl ⟨s, t, m, rfl, a, last, .inl o⟩
      (fun s' sd => by rcases sd.1 with h | h <;> cases h) (L.fresh len) (fun s' h => by cases h)
    refine ⟨_, one B1, fun x xm => ?_, if_pos rfl⟩
    have := B.time x xm
    rw [if_neg (by simp; omega), if_neg (by omega)]
end Plan.Ledger

/-- A lane closes the epoch it holds. `cs1` is the Tier 1 state after the access the same instruction may have made. A
lane whose arrivals count then owes one. -/
theorem Core.finish (B : Core C l tr word fl gh cs pos R) (F : C.Fit l T) {s t p a k1 td g due} {tr' : List Event}
    {fl' : List Flight} {R' : Ring}
    {cs1 : Cert.State} {pos1 : Nat → Nat} (m : t ∈ C.lanes l s) (hd : (gh t).held = true) (len : tr'.length = p + 1)
    (last : tr'[p]? = some (.step t a))
    (old : ∀ x ∈ cs.tr, tr'[pos x.time]? = tr[pos x.time]?) (L' : Log tr' fl') (G' : Good (C.shape l) R')
    (wired : ∀ s, ∀ i < C.depth, R'.word s i = word' (C.word s i))
    (air : ∀ s, ∀ i < C.depth, (R'.fly s i).Perm (fl'.filterMap fun f => f.act.due (C.word s i)))
    (kinds : ∀ f ∈ fl', ∀ s, ∀ i < C.depth, f.act.word = some (C.word s i) →
      C.Kind s i f.act)
    (sh : R'.shut = set2 R.shut s t (R.shut s t + 1)) (tk : R'.taken = R.taken) (se : R'.sent = if C.byBytes s || (C.mech s t).manual then R.sent else set2 R.sent s t (R.shut s t + 1)) (grow : tr <+: tr')
    (owe : C.head l s t = t → C.byBytes s = false → (due ≠ 0 ↔ (C.mech s t).manual = true))
    (rs : R'.rest = if C.byBytes s = true then none else R.rest)
    (r1 : Cert.Reach C.view cs1) (c1 : cs1.cont = fun q => if q = C.part s t then k1 else cs.cont q) (t1 : cs1.taken = cs.taken)
    (h1 : cs1.held = cs.held) (cl : C.close s { gh t with cont := k1, todo := td } = .ok g)
    (led : C.Ledger l tr' fl' cs1.tr pos1 fun s i => (R'.word s i).phase) (ex : Ext cs pos cs1 pos1)
    (new : ∀ x ∈ cs1.tr, x ∈ cs.tr ∨ (C.byBytes s = true ∧ x.act = .use s fill))
    (nc : ∀ x ∈ cs1.tr, ∀ s', x.act = .close s' → x ∈ cs.tr)
    (mean : ∀ tm, C.Means t s ⟨tm, C.part s t, .close s, R.shut s t⟩ a)
    (ph : (C.mech s t).manual = false → (R'.word s (R.shut s t % C.depth)).phase = R.shut s t / C.depth) :
    ∃ cs' pos', Core C l tr' word' fl' (setg gh t { g with due }) cs' pos' R' ∧ Ext cs1 pos1 cs' pos' ∧ Calm cs1 cs' ∧
      ∀ x ∈ cs'.tr, ∀ s', x.act = .close s' → x ∈ cs1.tr ∨
        (s' = s ∧ x.who = C.part s t ∧ x.epoch = R.shut s t ∧ pos' x.time = p) := by
  obtain ⟨t1', t2, t3, t4, -, t6⟩ := B.ties s t m
  obtain ⟨b1, b2⟩ := t4 hd
  obtain ⟨g1, g2, g3, -, cs', r', c', tk', hd', es, ee, etr⟩ := close_sound (p := C.part s t) (n := R.shut s t)
    r1 (by rw [c1]; simp) (by rw [h1]; exact b2) cl
  obtain ⟨pos', led', px, pp⟩ := led.shut L' F (es := es) m len last ee mean ph
  have g4 : ({ g with due } : Ghost).due = due := rfl
  change ({ g with due } : Ghost).held = _ at g1
  change ({ g with due } : Ghost).todo = _ at g2
  change ({ g with due } : Ghost).taken = _ at g3
  change cs'.cont = (fun q => if q = C.part s t then ({ g with due } : Ghost).cont else cs1.cont q) at c'
  generalize ({ g with due } : Ghost) = g at *
  have sub : cs1.tr ⊆ es := by
    rcases ee with rfl | ⟨-, k, rfl⟩
    · exact List.Subset.refl _
    · exact List.subset_cons_self ..
  have mem : ∀ x ∈ cs'.tr, (∃ s' e, x.act = .use s' e) → x ∈ cs1.tr := by
    intro x xm ⟨s', _, xa⟩
    rw [etr] at xm
    rcases List.mem_cons.mp xm with rfl | xm
    · cases xa
    · rcases ee with rfl | ⟨-, k, rfl⟩
      · exact xm
      · rcases List.mem_cons.mp xm with rfl | xm
        · cases xa
        · exact xm
  have sub' : cs1.tr ⊆ cs'.tr := by rw [etr]; exact List.Subset.trans sub (List.subset_cons_self ..)
  refine ⟨cs', pos', ⟨L', G', wired, air, kinds, r', ?_, ?_, ?_, ?_, ?_, by rw [etr]; exact led', ?_, ?_, ?_, ?_⟩, ⟨sub', px⟩, ?_, fun x xm s' xa => ?_⟩
  · refine ties_update F m B.ties ⟨by rw [c']; simp, by rw [tk', t1, t2, tk], by rw [g3, tk]; exact t3, by simp [g1],
      ?_, ?_⟩ ?_ ?_ ?_ ?_ ?_ (fun _ _ ne _ => by rw [se]; split; rfl; exact set2_other ne)
    · intro _; rw [tk, sh, set2_self, hd', upd_self]; exact ⟨b1, rfl, g2⟩
    · refine ⟨by simp [g1], fun h b d => ?_, fun h b d => ?_⟩
      · have nm : (C.mech s t).manual ≠ true := fun z => (owe h b).mpr z (g4 ▸ d)
        simp [sh, se, b, eq_false_of_ne_true nm]
      · have man := (owe h b).mp (by rwa [g4] at d)
        simp [sh, se, man, t6.even h b (t6.held hd)]
    · intro q h; rw [c', c1]; simp [h]
    · intro s' q h; rw [tk', t1]
    · intro s' q h; rw [hd', upd_other h, h1]
    · intro s' t' h; rw [tk]
    · intro s' t' h; rw [sh, set2_other h]
  · intro t' m' h
    by_cases e : Side.producer = s ∧ t' = t
    · obtain ⟨rfl, rfl⟩ := e
      rw [rs, if_pos h, setg_self, g2]; rfl
    · have ne : t' ≠ t := (F.part_ne m m' e).2.2
      rw [setg_ne ne, rs]
      cases s with
      | producer =>
        obtain ⟨u, cu⟩ := F.single .producer h
        rw [cu, List.mem_singleton] at m m'; exact absurd (m'.trans m.symm) ne
      | consumer =>
        rw [if_neg (fun h => by cases F.producer h)]; exact B.rest t' m' h
  · intro h; rw [rs]; split
    · rfl
    · exact B.norest h
  · intro t' m' bs h
    by_cases e : t' = t
    · subst e; rw [setg_self, g2] at h; cases h
    · rw [setg_ne e] at h; exact B.todo t' m' bs h
  · intro s' t' m' n h
    by_cases e : s' = s ∧ t' = t
    · obtain ⟨rfl, rfl⟩ := e
      rw [sh, set2_self] at h
      by_cases q : n = R.shut s' t'
      · subst q; exact ⟨_, by rw [etr]; exact .head _, rfl, rfl, rfl⟩
      · obtain ⟨x, xm, h⟩ := B.closes s' t' m' n (by omega)
        exact ⟨x, sub' (ex.1 xm), h⟩
    · rw [sh, set2_other e] at h
      obtain ⟨x, xm, h⟩ := B.closes s' t' m' n h
      exact ⟨x, sub' (ex.1 xm), h⟩
  · intro t' m' h tk2 x xm xa xe
    rw [tk, sh] at tk2; rw [sh] at xe
    by_cases e : Side.producer = s ∧ t' = t
    · obtain ⟨rfl, rfl⟩ := e
      rw [set2_self] at tk2; omega
    · rw [set2_other e] at tk2 xe
      have ne : t' ≠ t := (F.part_ne m m' e).2.2
      have x1 := mem x xm ⟨_, _, xa⟩
      have x0 : x ∈ cs.tr := by
        rcases new x x1 with h' | ⟨h',-⟩
        · exact h'
        · cases s with
          | producer =>
            obtain ⟨u, cu⟩ := F.single .producer h
            rw [cu, List.mem_singleton] at m m'; exact absurd (m'.trans m.symm) ne
          | consumer => cases F.producer h'
      obtain ⟨bs, e1, e2⟩ := B.left t' m' h tk2 x x0 xa xe
      refine ⟨bs, by rw [setg_ne ne]; exact e1, fun {t2 a2 n2 w2} g2 => ?_⟩
      rw [px x x1, ex.2 x x0, old x x0] at g2
      exact e2 g2
  · intro o t' m'; rw [tk]; exact B.once o t' m'
  · intro s' t' man m' x xm xa xw xe
    have same : R'.sent s' t' = R.sent s' t' := by
      rw [se]; split; rfl
      exact set2_other (by rintro ⟨rfl,rfl⟩; simp [man] at *)
    rw [same] at xe
    rw [etr] at xm
    have old : x ∈ cs1.tr → HB C.policy tr' (.at (pos' x.time)) (.phase (C.word s' (x.epoch % C.depth)) (x.epoch / C.depth)) :=
      fun x1 => by
        have x0 := nc x x1 s' xa
        rw [px x x1, ex.2 x x0]
        exact (B.relayed s' t' man m' x x0 xa xw xe).mono grow
    rcases List.mem_cons.mp xm with rfl | xm
    · cases xa
      obtain rfl := F.inj m m' xw
      exact absurd (B.good.sends s (F.counted m man) t m).1 (by dsimp only at xe; omega)
    · rcases ee with rfl | ⟨-, k, rfl⟩
      · exact old xm
      · rcases List.mem_cons.mp xm with rfl | xm
        · cases xa
        · exact old xm
  · refine B.keepCopies ?_ (fun x xm => (px x (ex.1 xm)).trans (ex.2 x xm)) old ?_
    · intro x xm xa
      rcases new x (mem x xm ⟨_, _, xa⟩) with h | ⟨_,e⟩
      · exact h
      · rw [xa] at e; cases e
    · intro u um; rw [sh]
      by_cases e : Side.producer = s ∧ u = t
      · obtain ⟨rfl,rfl⟩ := e; exact .inl (by simp)
      · rw [set2_other e, setg_ne (F.part_ne m um e).2.2]; exact .inr ⟨rfl,rfl⟩
  · rcases ee with rfl | ⟨-, k, rfl⟩
    · exact .one etr rfl (Nat.le_refl _)
    · exact (Calm.one (c2 := { cs1 with tr := _ }) rfl rfl (Nat.le_refl _)).trans (.one etr rfl (Nat.le_refl _))
  · rw [etr] at xm
    rcases List.mem_cons.mp xm with rfl | xm
    · cases xa; exact .inr ⟨rfl, rfl, rfl, pp⟩
    · rcases ee with rfl | ⟨-, k, rfl⟩
      · exact .inl xm
      · rcases List.mem_cons.mp xm with rfl | xm
        · cases xa
        · exact .inl xm

end Warpdrive.Tier2
