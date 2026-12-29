import Warpdrive.Tier2.Steps

/-! # `Core` under arrivals, commits, armed barriers and fills -/
namespace Warpdrive.Tier2

variable {C : Plan} {l : Launch} {T : Nat} {tr : List Event} {word word' : Nat → Word} {fl : List Flight} {gh gh' : Nat → Ghost}
  {cs : Cert.State} {pos : Nat → Nat} {R : Ring}

theorem setg_setg {t : Nat} {g g' : Ghost} : setg (setg gh t g) t g' = setg gh t g' := by funext u; unfold setg; split <;> rfl

/-- What a crew lane that holds a stage knows of its barrier. -/
theorem Core.stage (B : Core C l tr word fl gh cs pos R) (F : C.Fit l T) {s t} (m : t ∈ C.lanes l s) (hd : (gh t).held = true) :
    C.slot (gh t) = R.shut s t % C.depth ∧ R.taken s t = R.shut s t + 1 ∧
    (R.word s (R.shut s t % C.depth)).phase = R.shut s t / C.depth ∧
    R.word s (R.shut s t % C.depth) = word (C.word s (R.shut s t % C.depth)) := by
  have tie := B.ties s t m
  have b := (tie.busy hd).1
  exact ⟨tie.slot F.depth hd, b, (B.good.held m b).1, B.wired s _ (Nat.mod_lt _ F.depth)⟩

/-- Change the barrier of stage `i` on side `s`. -/
theorem wired_set (F : C.Fit l T) (B : Core C l tr word fl gh cs pos R) {s i v} (hi : i < C.depth) :
    ∀ s', ∀ i' < C.depth, set2 R.word s i v s' i' = (fun w => if w = C.word s i then v else word w) (C.word s' i') := by
  intro s' i' hi'
  dsimp only
  by_cases e : s' = s ∧ i' = i
  · obtain ⟨rfl, rfl⟩ := e; simp
  · rw [set2_other e, if_neg (fun h => e ⟨(F.word_inj hi' hi h).1, (F.word_inj hi' hi h).2⟩)]; exact B.wired s' i' hi'

/-- A lane whose arrivals count is done with the stage it holds, and owes the signal. -/
theorem Core.close (B : Core C l tr word fl gh cs pos R) (F : C.Fit l T) {s t p a g due} (m : t ∈ C.lanes l s)
    (man : (C.mech s t).manual = true) (hd : (gh t).held = true) (len : tr.length = p + 1) (last : tr[p]? = some (.step t a))
    (cl : C.close s (gh t) = .ok g) (owe : C.head l s t = t → due ≠ 0)
    (mean : ∀ tm, C.Means t s ⟨tm, C.part s t, .close s, R.shut s t⟩ a) :
    ∃ cs' pos' R', Core C l tr word fl (setg gh t { g with due }) cs' pos' R' ∧ Ext cs pos cs' pos' ∧ Calm cs cs' ∧
      R'.shut = set2 R.shut s t (R.shut s t + 1) ∧ R'.sent = R.sent ∧
      ∀ x ∈ cs'.tr, ∀ s', x.act = .close s' → x ∈ cs.tr ∨
        (s' = s ∧ x.who = C.part s t ∧ x.epoch = R.shut s t ∧ pos' x.time = p) := by
  have nt := F.counted m man
  obtain ⟨cs', pos', B', ex, cm, cx⟩ := B.finish F (g := g) (k1 := (gh t).cont) (td := (gh t).todo) (due := due) m hd len last
    (fun _ _ => rfl) B.log (B.good.close (s := s) nt m (B.stage F m hd).2.1 rfl) (word' := word) B.wired B.air B.kinds rfl rfl (by simp [man])
    List.prefix_rfl (fun h _ => by simp [man, owe h]) (by simp [nt]) B.reach
    (by rw [← (B.ties s t m).cont]; funext q; split <;> simp [*]) rfl rfl cl B.ledger Ext.refl (fun _ h => .inl h)
    (fun _ h _ _ => h) mean (fun h => by rw [man] at h; cases h)
  exact ⟨cs', pos', _, B', ex, cm, rfl, rfl, cx⟩

/-- The signal of head `t` for the stage that it and its lanes gave back. -/
theorem Core.send (B : Core C l tr word fl gh cs pos R) (F : C.Fit l T) {s t} (m : t ∈ C.lanes l s)
    (man : (C.mech s t).manual = true) (hd : C.head l s t = t) (due : (gh t).due ≠ 0)
    (all : ∀ u ∈ C.lanes l s, C.head l s u = t → R.sent s t + 1 ≤ R.shut s u)
    (cnt : (word (C.word s (R.sent s t % C.depth))).count = C.heads l s)
    (hb : ∀ u ∈ C.lanes l s, C.head l s u = t → ∀ x ∈ cs.tr, x.act = .close s → x.who = C.part s u → x.epoch = R.sent s t →
      HB C.policy tr (.at (pos x.time)) (.phase (C.word s (x.epoch % C.depth)) (x.epoch / C.depth))) :
    ∃ R', Core C l tr (fun w => if w = C.word s (R.sent s t % C.depth) then
      (word (C.word s (R.sent s t % C.depth))).arrive 1 else word w) fl (setg gh t { gh t with due := 0 }) cs pos R' ∧
      R'.shut = R.shut := by
  have hi := Nat.mod_lt (R.sent s t) F.depth
  have wd := B.wired s _ hi
  have nt := F.counted m man
  have own := (B.ties s t m).owes.behind hd nt due
  obtain ⟨done, G, settled⟩ := B.good.send (s := s) (t := t) nt m hd rfl
    (by have := B.good.span s t m; omega) all (by show (R.word s (_ % C.depth)).count = _; rw [wd]; exact cnt)
  simp only [show (C.shape l).depth = C.depth from rfl, show (C.shape l).head = C.head l from rfl] at G settled
  have led := B.ledger.phase
    (ph' := fun s' i => (set2 R.word s (R.sent s t % C.depth) ((R.word s (R.sent s t % C.depth)).arrive 1) s' i).phase)
    B.log F (by
    intro s' i hi'
    by_cases e : s' = s ∧ i = R.sent s t % C.depth
    · obtain ⟨rfl, rfl⟩ := e
      dsimp only; rw [set2_self]
      rcases settled with h | h
      · exact .inl h
      · refine .inr ⟨?_, fun f fm eq => ?_⟩
        · simp only [Word.arrive, Word.settle]; split <;> simp
        · have air := B.air s' _ hi; rw [h] at air
          have ne : f.act.due (C.word s' (R.sent s' t % C.depth)) ≠ none := fun h => Act.due_none.mp h eq
          obtain ⟨n, hn⟩ := Option.ne_none_iff_exists'.mp ne
          have mem := air.symm.subset (List.mem_filterMap.mpr ⟨f, fm, hn⟩); cases mem
    · dsimp only; rw [set2_other e]; exact .inl rfl)
  have td := setg_todo (gh := gh) (t := t) (g := { gh t with due := 0 }) rfl
  refine ⟨_, ⟨B.log, G, by rw [← wd]; exact wired_set F B hi, B.air, B.kinds, B.reach, ?_, ?_, B.norest, ?_, B.closes, led,
    ?_, B.once, ?_, B.keepCopies (fun _ m _ => m) (fun _ _ => rfl) (fun _ _ => rfl)
      (fun u _ => .inr ⟨rfl, by by_cases e : u = t <;> simp [setg, e]⟩)⟩, rfl⟩
  · obtain ⟨t1, t2, t3, t4, t5, t6⟩ := B.ties s t m
    refine ties_update F m B.ties ⟨t1, t2, t3, t4, t5, ⟨fun _ => rfl, fun _ _ _ => ?_, fun _ _ h => absurd rfl h⟩⟩ (fun _ _ => rfl)
      (fun _ _ _ => rfl) (fun _ _ _ => rfl) (fun _ _ _ => rfl) (fun _ _ _ => rfl) (fun s' t' ne h => ?_)
    · dsimp only; rw [if_pos ⟨rfl, hd⟩]; exact own.symm
    · dsimp only; exact if_neg fun c => ne ⟨c.1, by rw [← h, c.1]; exact c.2⟩
  · intro t' m' h; rw [td]; exact B.rest t' m' h
  · intro t' m' bs h; rw [td] at h; exact B.todo t' m' bs h
  · intro t' m' h tk x xm xa xe; rw [td]; exact B.left t' m' h tk x xm xa xe
  · intro s' t' man' m' x xm xa xw xe
    dsimp only at xe
    split at xe
    · rename_i c
      obtain ⟨rfl, c⟩ := c
      rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ xe) with lt | e
      · refine B.relayed s' t' man' m' x xm xa xw ?_
        rw [← (B.good.sends s' nt t' m').2]; exact (show R.sent s' (C.head l s' t') = _ by rw [c]) ▸ lt
      · exact hb t' m' c x xm xa xw e
    · exact B.relayed s' t' man' m' x xm xa xw xe

/-- The elected lane left the `bar.warp.sync`. -/
theorem Core.leave (B : Core C l tr word fl gh cs pos R) (t : Nat) {d : Nat} (h : d = 0 ↔ (gh t).due = 0) :
    Core C l tr word fl (setg gh t { gh t with due := d }) cs pos R := by
  have td := setg_todo (gh := gh) (t := t) (g := { gh t with due := d }) rfl
  refine ⟨B.log, B.good, B.wired, B.air, B.kinds, B.reach, fun s u m => ?_, ?_, B.norest, ?_, B.closes, B.ledger, ?_, B.once,
    B.relayed, B.keepCopies (fun _ m _ => m) (fun _ _ => rfl) (fun _ _ => rfl)
      (fun u _ => .inr ⟨rfl, by by_cases e : u = t <;> simp [setg, e]⟩)⟩
  · by_cases e : u = t
    · subst e; rw [setg_self]
      obtain ⟨t1, t2, t3, t4, t5, t6⟩ := B.ties s u m
      exact ⟨t1, t2, t3, t4, t5, fun q => h.mpr (t6.held q), fun q r z => t6.even q r (h.mp z),
        fun q r z => t6.behind q r fun e => z (h.mpr e)⟩
    · rw [setg_ne e]; exact B.ties s u m
  · intro t' m' h; rw [td]; exact B.rest t' m' h
  · intro t' m' bs h; rw [td] at h; exact B.todo t' m' bs h
  · intro t' m' h tk x xm xa xe; rw [td]; exact B.left t' m' h tk x xm xa xe

theorem close_due {s g g'} (h : C.close s g = .ok g') : g'.due = g.due := by
  unfold Plan.close Ghost.run at h
  simp only [bind, Except.bind, pure, Except.pure] at h
  split at h
  · rename_i e; split at e <;> cases e; cases h; rfl
  split at h
  · split at h; · cases h
    rename_i e
    split at h; · cases h
    rename_i e'
    split at e <;> cases e
    split at e' <;> cases e'
    cases h; rfl
  · cases h

/-- A lane gives back the stage it holds by its own arrival. -/
theorem Core.arrive (B : Core C l tr word fl gh cs pos R) (F : C.Fit l T) {s t p g} (m : t ∈ C.lanes l s)
    (mech : C.mech s t = .threads)
    (hd : (gh t).held = true) (len : tr.length = p + 1)
    (last : tr[p]? = some (.step t (.arrive (C.word s (C.slot (gh t))) (word (C.word s (C.slot (gh t)))).phase)))
    (cnt : (word (C.word s (C.slot (gh t)))).count = C.heads l s) (cl : C.close s (gh t) = .ok g) :
    ∃ cs' pos' R', Core C l tr (fun w => if w = C.word s (C.slot (gh t)) then (word (C.word s (C.slot (gh t)))).arrive 1
      else word w) fl
      (setg gh t g) cs' pos' R' ∧ Keeps C cs pos R cs' pos' R' := by
  obtain ⟨sl, tk, ph, wd⟩ := B.stage F m hd
  rw [sl] at last cnt ⊢
  have man : (C.mech s t).manual = true := by rw [mech]; rfl
  have self : C.head l s t = t := by simp [Plan.head, mech]
  have solo := F.solo (s := s) (t := t) (by simp [mech])
  have ow := (B.ties s t m).owes
  have even := ow.even self (F.counted m man) (ow.held hd)
  obtain ⟨cs', pos', R1, B1, ex, cm, sh, sn, cx⟩ := B.close F m man hd len last (due := 1) cl (fun _ => by simp)
    (fun tm => ⟨rfl, by rw [mech]; dsimp only; rw [← ph, wd]⟩)
  have st : R1.sent s t = R.shut s t := by rw [sn, even]
  obtain ⟨R2, B2, sh2⟩ := B1.send F m man self (by rw [setg_self]; simp)
    (fun u um e => by have e := solo u um e; rw [e, st, sh, set2_self]; exact Nat.le_refl _) (by rw [st]; exact cnt)
    (fun u um e x xm xa xw _ => by
      have ut := solo u um e
      obtain ⟨s', t', mt, wt, a, ga, ma⟩ := B1.ledger.shows x xm
      unfold Plan.Means at ma; rw [xa] at ma
      obtain ⟨rfl, ma⟩ := ma
      have tt := F.inj mt um (wt.symm.trans xw)
      rw [tt, ut, mech] at ma; dsimp only at ma; subst ma
      exact .one (.arrive ga))
  rw [st, setg_self, setg_setg] at B2
  have : ({ g with due := 0 } : Ghost) = g := by
    have := close_due cl; rw [ow.held hd] at this; cases g; simp_all
  dsimp only at B2; rw [this] at B2
  exact ⟨cs', pos', R2, B2, (.other F m ex (by simp [mech]) (sh2.trans sh)
    (fun x xm s' xa => (cx x xm s' xa).imp id fun h => ⟨h.1,h.2.1⟩) cm)⟩

/-- A new flight toward a stage's barrier. -/
theorem air_push (F : C.Fit l T) (B : Core C l tr word fl gh cs pos R) {s i x} {f : Flight} (hi : i < C.depth)
    (due : f.act.due (C.word s i) = some x)
    (wd : f.act.word = some (C.word s i)) :
    ∀ s', ∀ i' < C.depth, (set2 R.fly s i (R.fly s i ++ [x]) s' i').Perm
    ((fl ++ [f]).filterMap fun f => f.act.due (C.word s' i')) := by
  intro s' i' hi'
  rw [List.filterMap_append]
  by_cases e : s' = s ∧ i' = i
  · obtain ⟨rfl, rfl⟩ := e
    rw [set2_self]
    exact (B.air s' i' hi').append (.of_eq (by simp [due]))
  · rw [set2_other e]
    have : f.act.due (C.word s' i') = none := Act.due_none.mpr fun h => by
      rw [wd] at h
      have := F.word_inj hi hi' (Option.some.inj h)
      exact e ⟨this.1.symm, this.2.symm⟩
    simpa [this] using B.air s' i' hi'

/-- A delayed arrival issued at the end of the lease, for just this lane. -/
def Delayed (m : FencePolicy.Mech) (w : Nat) (a : Act) : Prop :=
  (m = .umma ∧ a = .commit w) ∨ (m = .cpasync ∧ a = .cpArrive w)

theorem Core.commit (B : Core C l tr word fl gh cs pos R) (F : C.Fit l T) {s t g a} (m : t ∈ C.lanes l s)
    (d : Delayed (C.mech s t) (C.word s (C.slot (gh t))) a)
    (hd : (gh t).held = true) (cl : C.close s (gh t) = .ok g) :
    ∃ cs' pos' R', Core C l (tr ++ [.step t a]) word
      (fl ++ [⟨tr.length, t, a⟩]) (setg gh t g) cs' pos' R' ∧ Keeps C cs pos R cs' pos' R' := by
  obtain ⟨sl, tk, ph, wd⟩ := B.stage F m hd
  rw [sl] at d
  have hi := Nat.mod_lt (R.shut s t) F.depth
  have nm : (C.mech s t).manual = false := by rcases d with ⟨h,-⟩ | ⟨h,-⟩ <;> rw [h] <;> rfl
  have nt : C.byBytes s = false := eq_false_of_ne_true fun e => by
    have b := (F.bytes m).mp e; rcases d with ⟨h,-⟩ | ⟨h,-⟩ <;> rw [h] at b <;> cases b
  have nw : C.mech s t ≠ .warps := fun e => by rw [e] at nm; cases nm
  have self : C.head l s t = t := by simp [Plan.head, nw]
  have ow := (B.ties s t m).owes
  obtain ⟨done,G⟩ := B.good.commit (s := s) (t := t) (n := R.shut s t) nt m self (F.solo nw) tk rfl
    (ow.even self nt (ow.held hd))
  simp only [show (C.shape l).depth = C.depth from rfl] at G
  have as : a.async = true := by rcases d with ⟨-,rfl⟩ | ⟨-,rfl⟩ <;> rfl
  have aw : a.word = some (C.word s (R.shut s t % C.depth)) := by rcases d with ⟨-,rfl⟩ | ⟨-,rfl⟩ <;> rfl
  have L := B.log.step t a; rw [if_pos as] at L
  have led := B.ledger.event (fl' := fl ++ [⟨tr.length, t, a⟩]) (ph' := fun s i => (R.word s i).phase)
    B.log F (.step t a) (by simp; intro f h; rcases h with h | rfl; exact .inl h; exact .inr rfl)
    (fun _ _ _ => .inl rfl) (by rcases d with ⟨-,rfl⟩ | ⟨-,rfl⟩ <;> simp) (by simp)
  have air := air_push F B (x := 0) (f := ⟨tr.length,t,a⟩) hi (by rcases d with ⟨-,rfl⟩ | ⟨-,rfl⟩ <;> simp [Act.due]) aw
  obtain ⟨cs', pos', B', ex, cm, cx⟩ := B.finish F (g := g) (due := g.due) (k1 := (gh t).cont) (td := (gh t).todo) (p := tr.length)
    (a := a) m hd (by simp) (by simp)
    (fun x xm => List.getElem?_append_left (B.ledger.bound (B.ledger.time x xm))) L G
    (word' := word) B.wired air (fun f fm s' i' hi' h => by
      rcases List.mem_append.mp fm with fm | fm
      · exact B.kinds f fm s' i' hi' h
      · rw [List.mem_singleton] at fm; subst fm
        obtain ⟨rfl, rfl⟩ := F.word_inj hi hi' (Option.some.inj (aw.symm.trans h))
        exact .inr ⟨nt, d.imp And.right And.right⟩) rfl rfl (by simp [nt,nm]) (List.prefix_append ..)
    (fun _ _ => by simp [close_due cl, ow.held hd, nm]) (by simp [nt]) B.reach
    (by rw [← (B.ties s t m).cont]; funext q; split <;> simp [*]) rfl rfl cl led Ext.refl (fun _ h => .inl h)
    (fun _ h _ _ => h) (fun tm => by refine ⟨rfl, ?_⟩; rcases d with ⟨e,rfl⟩ | ⟨e,rfl⟩ <;> rw [e]) (fun _ => ph)
  exact ⟨cs', pos', _, B', .other F m ex nw rfl (fun x xm s' xa => (cx x xm s' xa).imp id fun h => ⟨h.1,h.2.1⟩) cm⟩

/-! ## TMA fills -/

theorem perm_erase {α} [BEq α] [LawfulBEq α] {a : α} : ∀ {l : List α}, a ∈ l → l.Perm (a :: l.erase a)
  | b :: l, m => by
    rw [List.erase_cons]
    split
    · rename_i e; rw [eq_of_beq e]
    · rename_i e
      rcases List.mem_cons.mp m with rfl | m
      · exact absurd (beq_self_eq_true a) e
      · exact ((perm_erase m).cons b).trans (.swap ..)

theorem bytes_erase {bs : List Fill} {b} (m : b ∈ bs) : bytesOf bs = b.bytes + bytesOf (bs.erase b) := by
  have := sum_perm ((perm_erase m).map (·.bytes))
  simpa [bytesOf] using this

theorem bytes_pos {bs : List Fill} (h : ∀ b ∈ bs, 0 < b.bytes) : bytesOf bs = 0 ↔ bs = [] := by
  constructor
  · intro z
    cases bs with
    | nil => rfl
    | cons b bs => have := h b (.head _); simp [bytesOf] at z; omega
  · rintro rfl; rfl

/-- What holds of any two different members, whatever their order. -/
theorem pairwise_ne {α} {r : α → α → Prop} (sym : ∀ {a b}, r a b → r b a) {l : List α} (h : l.Pairwise r) {a b}
    (m : a ∈ l) (m' : b ∈ l) (ne : a ≠ b) : r a b := by
  induction h with
  | nil => cases m
  | cons h _ ih =>
    rcases List.mem_cons.mp m with rfl | m1 <;> rcases List.mem_cons.mp m' with rfl | m2
    · exact absurd rfl ne
    · exact h _ m2
    · exact sym (h _ m1)
    · exact ih m1 m2

/-- Distinct buffers do not overlap. -/
theorem Plan.Fit.bufs_apart (F : C.Fit l T) {b b' : Nat × Nat} (m : b ∈ C.bufs) (m' : b' ∈ C.bufs) (ne : b ≠ b') :
    b.1 + b.2 * C.depth ≤ b'.1 ∨ b'.1 + b'.2 * C.depth ≤ b.1 :=
  pairwise_ne (fun h => h.symm) (List.pairwise_map.mp F.disjoint) m m' ne

/-- Nor do distinct parts of a stage. -/
theorem Plan.Fit.fills_apart (F : C.Fit l T) {f f' : Fill} {i} (hi : i < C.depth) (m : f ∈ C.fills) (m' : f' ∈ C.fills)
    (ne : f ≠ f') :
    f.at i + f.bytes ≤ f'.at i ∨ f'.at i + f'.bytes ≤ f.at i := by
  obtain ⟨b, -, le⟩ := F.parts f m
  obtain ⟨b', -, le'⟩ := F.parts f' m'
  unfold Fill.at
  by_cases e : f.buf = f'.buf
  · have h := pairwise_ne (fun h => h.elim (fun h => .inl h.symm) fun h => .inr h.symm) F.separate m m' ne
    rcases h.resolve_left (· e) with h | h <;> rw [e] <;> omega
  · have h := F.bufs_apart b b' e
    have a := Nat.mul_le_mul_left f.buf.2 (Nat.succ_le_of_lt hi)
    have a' := Nat.mul_le_mul_left f'.buf.2 (Nat.succ_le_of_lt hi)
    rw [Nat.mul_succ] at a a'
    omega

theorem Plan.Fit.fills_nodup (F : C.Fit l T) : C.fills.Nodup := by
  refine List.Pairwise.imp_of_mem ?_ F.separate
  intro f f' m _ h e
  subst e
  have := (F.parts f m).2.1
  simp only [ne_eq, not_true_eq_false, false_or] at h; omega

/-- The TMA lane arms the barrier of the stage it holds, at the newest instruction. -/
theorem Core.arm (B : Core C l tr word fl gh cs pos R) (F : C.Fit l T) {s t} (m : t ∈ C.lanes l s) (mech : C.mech s t = .tma)
    (hd : (gh t).held = true) (td : (gh t).todo = none) (cnt : (word (C.word s (C.slot (gh t)))).count = 1) :
    ∃ R', Core C l tr (fun w => if w = C.word s (C.slot (gh t)) then (word (C.word s (C.slot (gh t)))).expect C.total
      else word w) fl
      (setg gh t { gh t with todo := some C.fills }) cs pos R' ∧ R'.shut = R.shut := by
  obtain ⟨sl, tk, ph, wd⟩ := B.stage F m hd
  rw [sl] at cnt ⊢
  have hi := Nat.mod_lt (R.shut s t) F.depth
  have byTx := (F.bytes m).mpr mech
  obtain rfl := F.producer byTx
  obtain ⟨u, cu⟩ := F.single .producer byTx
  have : t = u := by rw [cu, List.mem_singleton] at m; exact m
  subst this
  have tot : 0 < C.total := by
    exact Nat.pos_of_ne_zero fun z => F.fed byTx ((bytes_pos fun f m => (F.parts f m).2.1).mp z)
  have rest := B.rest t m byTx
  rw [td] at rest
  have G := B.good.expect (s := .producer) (t := t) (n := R.shut .producer t)
    (r := C.total) byTx (fun s' h => F.producer h) cu tk rfl rest tot
    (by show (R.word .producer (_ % C.depth)).count = _; rw [wd]; exact cnt)
  simp only [show (C.shape l).depth = C.depth from rfl] at G
  have same : ((R.word .producer (R.shut .producer t % C.depth)).expect C.total).phase =
      (R.word .producer (R.shut .producer t % C.depth)).phase := by
    simp only [Word.expect, Word.settle]; rw [if_neg (by omega)]
  refine ⟨_, ⟨B.log, G, by rw [← wd]; exact wired_set F B hi, B.air, B.kinds, B.reach, ?_, ?_, fun h => absurd byTx h,
    ?_, B.closes, ?_, ?_, B.once, B.relayed, B.keepCopies (fun _ m _ => m) (fun _ _ => rfl) (fun _ _ => rfl)
      (fun u _ => .inr ⟨rfl, by by_cases e : u = t <;> simp [setg, e]⟩)⟩, rfl⟩
  · obtain ⟨t1, t2, t3, t4, t5, t6⟩ := B.ties _ t m
    exact ties_update F m B.ties ⟨t1, t2, t3, t4, by simp [hd], ⟨t6.held, t6.even, t6.behind⟩⟩ (fun _ _ => rfl)
      (fun _ _ _ => rfl) (fun _ _ _ => rfl) (fun _ _ _ => rfl) (fun _ _ _ => rfl) (fun _ _ _ _ => rfl)
  · intro t' m' _
    rw [cu, List.mem_singleton] at m'; subst m'; rw [setg_self]; rfl
  · intro t' m' bs h
    rw [cu, List.mem_singleton] at m'; subst m'; rw [setg_self] at h; cases h
    exact ⟨fun _ h => h, F.fills_nodup⟩
  · refine B.ledger.phase B.log F fun s' i hi' => .inl ?_
    by_cases e : s' = .producer ∧ i = R.shut .producer t % C.depth
    · obtain ⟨rfl, rfl⟩ := e; dsimp only; rw [set2_self]; exact same
    · dsimp only; rw [set2_other e]
  · intro t' m' h tk' x xm xa xe
    rw [cu, List.mem_singleton] at m'; subst m'
    obtain ⟨bs, e, -⟩ := B.left t' m h tk' x xm xa xe
    rw [td] at e; cases e

/-- The TMA lane fills a part it still owes; the last fill closes the epoch. -/
theorem Core.copy (B : Core C l tr word fl gh cs pos R) (F : C.Fit l T) {s t bs b g1 g} (m : t ∈ C.lanes l s)
    (mech : C.mech s t = .tma)
    (hd : (gh t).held = true) (td : (gh t).todo = some bs) (bm : b ∈ bs) (us : (gh t).use s fill = .ok g1)
    (fin : (if bs.erase b = [] then C.close s g1 else .ok { g1 with todo := some (bs.erase b) }) = .ok g) :
    ∃ cs' pos' R', Core C l (tr ++ [.step t (.copy (b.at (C.slot (gh t))) b.bytes (C.word s (C.slot (gh t))))]) word
      (fl ++ [⟨tr.length, t, .copy (b.at (C.slot (gh t))) b.bytes (C.word s (C.slot (gh t)))⟩])
        (setg gh t g) cs' pos' R' ∧ Keeps C cs pos R cs' pos' R' ∧
      ∃ x ∈ cs'.tr, pos' x.time = tr.length ∧ ∃ s e, x.act = .use s e := by
  obtain ⟨sl, tk, ph, wd⟩ := B.stage F m hd
  rw [sl]
  have hi := Nat.mod_lt (R.shut s t) F.depth
  have byTx := (F.bytes m).mpr mech
  obtain rfl := F.producer byTx
  obtain ⟨u, cu⟩ := F.single .producer byTx
  have : t = u := by rw [cu, List.mem_singleton] at m; exact m
  subst this
  obtain ⟨bb, nd⟩ := B.todo t m bs td
  have rest := B.rest t m byTx
  rw [td, Option.map_some', bytes_erase bm] at rest
  have G := B.good.fill (s := .producer) (t := t) (n := R.shut .producer t) byTx (fun s' h => F.producer h)
    cu tk rfl rest (F.parts b (bb b bm)).2.1
  simp only [show (C.shape l).depth = C.depth from rfl] at G
  have zero : bytesOf (bs.erase b) = 0 ↔ bs.erase b = [] :=
    bytes_pos fun c cm => (F.parts c (bb c (List.mem_of_mem_erase cm))).2.1
  generalize act : Act.copy (b.at (R.shut .producer t % C.depth)) b.bytes (C.word .producer (R.shut .producer t % C.depth)) = a
  have as : a.async = true := by rw [← act]; rfl
  have aw : a.word = some (C.word .producer (R.shut .producer t % C.depth)) := by rw [← act]; rfl
  have L' := B.log.step t a
  rw [if_pos as] at L'
  have len : (tr ++ [Event.step t a]).length = tr.length + 1 := by simp
  have last : (tr ++ [Event.step t a])[tr.length]? = some (.step t a) := by simp
  have air := air_push F B (x := b.bytes) (f := ⟨tr.length, t, a⟩) hi (by rw [← act]; simp [Act.due]) aw
  have kinds : ∀ f ∈ fl ++ [⟨tr.length, t, a⟩], ∀ s, ∀ i < C.depth, f.act.word = some (C.word s i) →
      C.Kind s i f.act := by
    intro f fm s' i' hi' h
    rcases List.mem_append.mp fm with fm | fm
    · exact B.kinds f fm s' i' hi' h
    · rw [List.mem_singleton] at fm; subst fm
      dsimp only at h ⊢; rw [aw] at h
      obtain ⟨rfl, rfl⟩ := F.word_inj hi hi' (Option.some.inj h)
      exact .inl ⟨byTx, _, _, act.symm⟩
  -- The access.
  unfold Ghost.use Ghost.run at us
  cases sk : seek (.use .producer 0 fill) (gh t).cont with
  | none => rw [sk] at us; cases us
  | some k =>
  rw [sk] at us; cases us
  have tie := B.ties .producer t m
  obtain ⟨b1, b2⟩ := tie.busy hd
  rw [← tie.cont] at sk
  obtain ⟨cs1, r1, dd, t1, h1⟩ := do_use B.reach sk b2
  have led0 := B.ledger.event (fl' := fl ++ [⟨tr.length, t, a⟩]) (ph' := fun s i => (R.word s i).phase)
    B.log F (.step t a) (by simp; intro f h; rcases h with h | rfl; exact .inl h; exact .inr rfl)
    (fun _ _ _ => .inl rfl) (by rw [← act]; simp) (by simp)
  have led1 := led0.log (p := tr.length)
    (x := ⟨cs.tr.length, C.part .producer t, .use .producer fill, R.shut .producer t⟩) len rfl
    ⟨.producer, t, m, rfl, a, last, rfl, by rw [← act]; exact ⟨rfl, mech, rfl, b, bb b bm, rfl, rfl⟩⟩
    (fun s' sd => by rcases sd.1 with h | h <;> cases h; exact ph) (L'.fresh len)
    (by
      intro s' h y ym ya ye _ t0 a0 n0 w0 t' a' n' w' h0 h'
      cases h
      rw [last, ← act] at h0
      simp only [Option.some.injEq, Event.step.injEq, Act.copy.injEq] at h0
      obtain ⟨-, rfl, rfl, -⟩ := h0
      obtain ⟨bs', e, far⟩ := B.left t m byTx tk y ym ya ye
      rw [td] at e; cases e
      rw [List.getElem?_append_left (B.ledger.bound (B.ledger.time y ym))] at h'
      have := far h' b bm
      rw [ye] at this; exact this)
  rw [← dd.tr] at led1
  have px : ∀ x ∈ cs.tr, (if x.time = cs.tr.length then tr.length else pos x.time) = pos x.time := fun x xm =>
    if_neg (Nat.ne_of_lt (B.ledger.time x xm))
  have ex1 : Ext cs pos cs1 (fun i => if i = cs.tr.length then tr.length else pos i) :=
    ⟨by rw [dd.tr]; exact List.subset_cons_self .., px⟩
  have new1 : (⟨cs.tr.length, C.part .producer t, .use .producer fill, R.shut .producer t⟩ : Cert.Event) ∈ cs1.tr := by
    rw [dd.tr]; exact .head _
  have old : ∀ x ∈ cs.tr, (tr ++ [Event.step t a])[pos x.time]? = tr[pos x.time]? := fun x xm =>
    List.getElem?_append_left (B.ledger.bound (B.ledger.time x xm))
  have nc1 : ∀ x ∈ cs1.tr, ∀ s', x.act = .close s' → x ∈ cs.tr := fun x xm s' xa => by
    rw [dd.tr] at xm
    rcases List.mem_cons.mp xm with rfl | xm
    · cases xa
    · exact xm
  have cm1 : Calm cs cs1 := .one dd.tr rfl (Nat.le_refl _)
  by_cases z : bs.erase b = []
  · rw [if_pos z] at fin
    rw [if_pos (zero.mpr z), if_pos (zero.mpr z)] at G
    obtain ⟨cs', pos', B', ex, cm, cx⟩ := B.finish F (g := g) (due := g.due) (k1 := k) (td := (gh t).todo)
      (word' := word) m hd len last old L' G B.wired air kinds rfl rfl (by simp [byTx])
      (List.prefix_append ..) (fun _ h => by rw [byTx] at h; cases h) (by simp [byTx]) r1 dd.cont t1 h1 fin led1 ex1
      (fun x xm => by rw [dd.tr] at xm; rcases List.mem_cons.mp xm with rfl | h; exact .inr ⟨byTx,rfl⟩; exact .inl h) nc1
      (fun tm => by refine ⟨rfl, ?_⟩; rw [mech]; exact ⟨_, _, act.symm⟩) (fun _ => ph)
    exact ⟨cs', pos', _, B', .other F m (ex1.trans ex) (by simp [mech]) rfl (fun x xm s' xa =>
      (cx x xm s' xa).imp (fun h => nc1 x h s' xa) (fun h => ⟨h.1,h.2.1⟩)) (cm1.trans cm), _, ex.1 new1, (ex.2 _ new1).trans (if_pos rfl), _, _, rfl⟩
  · rw [if_neg z] at fin; cases fin
    have z' := fun h => z (zero.mp h)
    rw [if_neg z', if_neg z'] at G
    refine ⟨cs1, _, _, ⟨L', G, B.wired, air, kinds, r1, ?_, ?_, fun h => absurd byTx h, ?_, ?_, led1, ?_, B.once,
      fun s' t' h m' x xm xa xw xe => ?_, ?_⟩, ⟨ex1, fun _ _ _ => rfl, fun s' x xm xa _ => nc1 x xm s' xa, cm1⟩,
      _, new1, if_pos rfl, _, _, rfl⟩
    · obtain ⟨u1, u2, u3, u4, u5, u6⟩ := tie
      exact ties_update F m B.ties ⟨by rw [dd.cont]; simp, by rw [t1]; exact u2, u3, by rw [h1]; exact u4, by simp [hd],
        ⟨u6.held, u6.even, u6.behind⟩⟩
        (fun q h => by rw [dd.cont]; simp [h]) (fun _ _ _ => by rw [t1]) (fun _ _ _ => by rw [h1]) (fun _ _ _ => rfl)
        (fun _ _ _ => rfl) (fun _ _ _ _ => rfl)
    · intro t' m' _
      rw [cu, List.mem_singleton] at m'; subst m'; rw [setg_self]; rfl
    · intro t' m' bs' h
      rw [cu, List.mem_singleton] at m'; subst m'; rw [setg_self] at h; cases h
      exact ⟨fun c h => bb c (List.mem_of_mem_erase h), nd.erase _⟩
    · intro s' t' m' n h
      obtain ⟨x, xm, h⟩ := B.closes s' t' m' n h; exact ⟨x, ex1.1 xm, h⟩
    · intro t' m' h tk' x xm xa xe
      rw [cu, List.mem_singleton] at m'; subst m'
      refine ⟨bs.erase b, by rw [setg_self], fun {t2 a2 n2 w2} g2 c cm => ?_⟩
      have cb := (nd.mem_erase_iff.mp cm)
      rw [dd.tr] at xm
      rcases List.mem_cons.mp xm with rfl | xo
      · dsimp only at g2; rw [if_pos rfl, last, ← act] at g2
        simp only [Option.some.injEq, Event.step.injEq, Act.copy.injEq] at g2
        obtain ⟨-, rfl, rfl, -⟩ := g2
        exact F.fills_apart hi (bb b bm) (bb c cb.2) cb.1.symm
      · rw [px x xo, old x xo] at g2
        obtain ⟨bs', e, far⟩ := B.left t' m byTx tk x xo xa xe
        rw [td] at e; cases e
        exact far g2 c cb.2
    · rw [dd.tr] at xm
      rcases List.mem_cons.mp xm with rfl | xm
      · cases xa
      rw [px x xm]
      exact (B.relayed s' t' h m' x xm xa xw xe).mono (List.prefix_append ..)

    · refine B.keepCopies ?_ px old (fun u _ => .inr ⟨rfl, by by_cases e : u = t <;> simp [setg, e]⟩)
      intro x xm xa; rw [dd.tr] at xm
      rcases List.mem_cons.mp xm with rfl | h
      · cases xa
      · exact h

end Warpdrive.Tier2
