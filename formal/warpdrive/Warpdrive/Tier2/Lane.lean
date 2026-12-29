import Warpdrive.Tier2.Acts
import Warpdrive.Tier2.Values

/-! # What an abstract lane state says of the machine

`Fits` ties one `Abs` to one lane. Values, offsets and decoded acts transfer along it, and what the checker
accepts is no fault. -/
namespace Warpdrive.Tier2

variable {C : Plan} {l : Launch} {k : Program}

/-! ## Environments -/

abbrev Env := List (Nat × AVal)

def Env.sound (l : Launch) (size : Nat) (env : Env) (q : Lane) : Prop :=
  ∀ r v, env.lookup r = some v → v.holds l size (q.reg r)

theorem lookup_filter {p : Nat → Bool} {r v} : ∀ {env : Env}, (env.filter fun x => p x.1).lookup r = some v →
    env.lookup r = some v ∧ p r = true
  | [], h => by simp at h
  | (r', v') :: env, h => by
    rw [List.filter_cons] at h
    by_cases e : r = r'
    · subst e
      cases q : p r
      · simp only [q, Bool.false_eq_true, if_false] at h
        have := (lookup_filter h).2; rw [q] at this; cases this
      · simp only [q, if_true, List.lookup_cons, beq_self_eq_true] at h ⊢
        exact ⟨h, trivial⟩
    · have e' : (r == r') = false := by simpa using e
      rw [List.lookup_cons, e']
      split at h
      · rw [List.lookup_cons, e'] at h; exact lookup_filter h
      · exact lookup_filter h

theorem lookup_mem {α} {n : Nat} {v : α} : ∀ {xs : List (Nat × α)}, xs.lookup n = some v → (n, v) ∈ xs
  | [], h => by simp at h
  | (m, w) :: xs, h => by
    rw [List.lookup_cons] at h
    split at h
    · rename_i e; cases h; rw [eq_of_beq e]; exact .head _
    · exact .tail _ (lookup_mem h)

/-! ## Lanes -/

/-- What the lane knows of its `tcgen05.fence::*_thread_sync`. -/
structure Fenced (C : Plan) (a : Abs) (q : Lane) : Prop where
  waited : a.waited = false → ∀ w ∈ q.waited, w ∉ C.words
  loaded : a.loaded = q.loaded

/-- `g` is the lane's ghost. Barrier facts are about the channel's own mbarriers. -/
structure Fits (C : Plan) (l : Launch) (s : State) (g : Ghost) (t : Nat) (a : Abs) : Prop where
  env : Env.sound l C.size a.env (s.lane t)
  seen : ∀ w ∈ a.seen, w ∈ C.words ∧ 1 ≤ (s.word w).phase
  inited : ∀ w ∈ C.words, C.initBy.lookup w = some t → (w ∈ a.inited ↔ (s.word w).count ≠ 0)
  synced : a.synced = true ↔ 0 < (s.lane t).syncs

  fenced : Fenced C a (s.lane t)
  ghost : a.ghost = g

/-- One of the states that follow each value apart stands for the lane. -/
theorem Fits.split {s g t} : ∀ {rs : List Nat} {a : Abs}, Fits C l s g t a → ∃ b ∈ a.split rs, Fits C l s g t b
  | [], a, H => ⟨a, .head _, H⟩
  | r :: rs, a, H => by
    unfold Abs.split
    split
    · rename_i f cs e
      obtain ⟨c, m, h⟩ := H.env r _ e
      obtain ⟨b, bm, H'⟩ := Fits.split (rs := rs) (a := a.put r (some (f.at c))) ⟨fun r' v e' => by
        simp only [Abs.put, List.lookup_cons] at e'
        split at e'
        · rename_i q; cases e'; rw [eq_of_beq q]; exact Form.at_holds.mpr h
        · exact H.env _ _ e', H.seen, H.inited, H.synced, ⟨H.fenced.1, H.fenced.2⟩, H.ghost⟩
      exact ⟨b, List.mem_flatMap.mpr ⟨c, m, bm⟩, H'⟩
    · exact H.split

/-- A state stands for every lane that one it covers stands for. -/
theorem Fits.covers {s g t} {a b : Abs} (H : Fits C l s g t b) (h : a.covers b = true) : Fits C l s g t a := by
  unfold Abs.covers at h
  simp only [Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at h
  obtain ⟨e, h⟩ := h
  have e : a = { b with env := a.env } := by
    cases a; cases b; simp only [Abs.mk.injEq, true_and] at e ⊢; exact e
  have env : Env.sound l C.size a.env (s.lane t) := by
    intro r v m
    have c := h _ (lookup_mem m)
    cases q : b.env.lookup r with
    | none => simp [q] at c
    | some u => exact AVal.holds_covers (by simpa only [q, Option.any_some] using c) (H.env r u q)
  rw [e]
  exact ⟨env, H.seen, H.inited, H.synced, ⟨H.fenced.1, H.fenced.2⟩, H.ghost⟩

section
variable {s : State} {g : Ghost} {t : Nat} {a : Abs}

theorem val_sound (sz : 0 < C.size) (H : Env.sound l C.size a.env (s.lane t)) (x : Src) :
    Knows l C.size (a.val t x) (x.eval l t (s.lane t)) := by
  intro v h
  cases x <;> simp only [Abs.val, Option.some.injEq] at h
  · exact H _ _ h
  case launch => split at h <;> cases h; subst_vars; rfl
  all_goals subst h; first | rfl | exact ⟨rfl, sz⟩

theorem vals_sound (sz : 0 < C.size) (H : Env.sound l C.size a.env (s.lane t)) :
    ∀ xs : List Src, KnowsAll l C.size (xs.map (a.val t)) (xs.map (Src.eval l t (s.lane t)))
  | [] => trivial
  | x :: xs => ⟨val_sound sz H x, vals_sound sz H xs⟩

theorem number_sound (sz : 0 < C.size) (H : Env.sound l C.size a.env (s.lane t)) {x : Src} {n} (h : a.number t x = .ok n) :
    x.eval l t (s.lane t) = n := by
  unfold Abs.number at h
  split at h
  · rename_i m e; cases h; exact val_sound sz H x _ e
  · cases h

theorem offset_sound (W : Window l C.size) (sz : 0 < C.size) (H : Env.sound l C.size a.env (s.lane t)) {x : Addr} {w}
    (h : C.offset t a x = .ok w) :
    x.eval l t (s.lane t) = l.base + w ∧ x.off l t (s.lane t) = w ∧ w < C.size := by
  unfold Plan.offset at h
  split at h
  · rename_i c e
    split at h
    · rename_i lt; cases h
      obtain ⟨v, -⟩ := val_sound sz H _ _ e
      have := W.fits
      have q : x.eval l t (s.lane t) = l.base + (c + x.disp) % 2 ^ 32 := by
        unfold Addr.eval; omega
      exact ⟨q, by unfold Addr.off; rw [q]; omega, lt⟩
    · cases h
  · cases h

theorem datum_sound (W : Window l C.size) (sz : 0 < C.size) (H : Env.sound l C.size a.env (s.lane t)) {x : Addr} {n w}
    (h : C.datum t a x n = .ok w) :
    C.offset t a x = .ok w ∧ x.eval l t (s.lane t) % n = 0 := by
  unfold Plan.datum at h
  simp only [bind, Except.bind, pure, Except.pure] at h
  split at h; · cases h
  rename_i v hv
  split at h <;> cases h
  rename_i q
  simp only [not_or, ne_eq, Decidable.not_not] at q
  refine ⟨hv, ?_⟩
  rw [(offset_sound W sz H hv).1]
  exact Nat.mod_eq_zero_of_dvd (Nat.dvd_add (Nat.dvd_trans (Nat.dvd_of_mod_eq_zero q.2)
    (Nat.dvd_of_mod_eq_zero W.aligned)) (Nat.dvd_of_mod_eq_zero q.1))

theorem barrier_sound (W : Window l C.size) (sz : 0 < C.size) (H : Env.sound l C.size a.env (s.lane t)) {x : Addr} {w}
    (h : C.barrier t a x = .ok w) :
    C.offset t a x = .ok w ∧ C.apart w 8 = true ∧ ¬ Stray C.profile l (x.eval l t (s.lane t)) := by
  unfold Plan.barrier at h
  simp only [bind, Except.bind, pure, Except.pure] at h
  split at h; · cases h
  rename_i v hv
  obtain ⟨hv, al⟩ := datum_sound W sz H hv
  split at h; · cases h
  rename_i le
  split at h <;> cases h
  rename_i ap
  refine ⟨hv, ap, ?_⟩
  have e := (offset_sound W sz H hv).1
  rintro (h | h | h | ⟨r, m, h1, h2⟩)
  · omega
  · simp only [Plan.profile] at h; omega
  · exact h al
  · rw [e, Nat.add_sub_cancel_left] at h1 h2
    obtain ⟨b, bm, rfl⟩ := List.mem_map.mp m
    unfold Plan.apart at ap; rw [List.all_eq_true] at ap
    have := ap b bm
    simp only [Bool.or_eq_true, decide_eq_true_eq] at this
    dsimp only at h1 h2
    omega

theorem operand_sound (W : Window l C.size) (sz : 0 < C.size) (H : Env.sound l C.size a.env (s.lane t)) {x : Src} {w}
    {span mn} (h : C.operandAt t span a mn x = .ok w) :
    operand span (x.eval l t (s.lane t)) = l.base + w ∧ operandOff l span (x.eval l t (s.lane t)) = w ∧
      ¬ OffRow span mn (inAtom span (x.eval l t (s.lane t))) := by
  have al := W.aligned
  have ft := W.fits
  suffices q : operand span (x.eval l t (s.lane t)) = l.base + w ∧ ¬ OffRow span mn (inAtom span (x.eval l t (s.lane t))) from
    ⟨q.1, by unfold operandOff; rw [q.1]; omega, q.2⟩
  unfold Plan.operandAt at h
  have k := val_sound sz H x
  split at h
  · rename_i c e
    split at h; · cases h
    split at h
    · split at h; · cases h
      split at h <;> cases h
    cases h; rename_i nr
    obtain ⟨v, -⟩ := k _ e
    have p : inAtom span (x.eval l t (s.lane t)) = 16 * c % atom span := by unfold inAtom; rw [v]; unfold atom; split <;> omega
    rw [p]; exact ⟨by unfold operand; rw [v]; unfold atom; split <;> omega, nr⟩
  · rename_i c e
    split at h; · cases h
    split at h
    · split at h; · cases h
      split at h <;> cases h
    cases h; rename_i nr
    obtain ⟨v, -⟩ := k _ e
    have v : x.eval l t (s.lane t) % 2 ^ 14 = l.base / 16 + c := by rw [v, Nat.mod_eq_of_lt (by omega)]
    have p : inAtom span (x.eval l t (s.lane t)) = 16 * c % atom span := by unfold inAtom; rw [v]; unfold atom; split <;> omega
    rw [p]; exact ⟨by unfold operand; rw [v]; unfold atom; split <;> omega, nr⟩
  · cases h

theorem operands_sound (W : Window l C.size) (sz : 0 < C.size) (H : Env.sound l C.size a.env (s.lane t)) {x y desc : Src}
    {pc : Nat} {n w : Nat × Nat} (h : C.operands t pc n a x y desc = .ok w) :
    let mn bit := mnMajor (desc.eval l t (s.lane t)) bit && !C.kMajor.contains pc
    (operand n.1 (x.eval l t (s.lane t)) = l.base + w.1 ∧ operandOff l n.1 (x.eval l t (s.lane t)) = w.1 ∧
      ¬ OffRow n.1 (mn 15) (inAtom n.1 (x.eval l t (s.lane t)))) ∧
    (operand n.2 (y.eval l t (s.lane t)) = l.base + w.2 ∧ operandOff l n.2 (y.eval l t (s.lane t)) = w.2 ∧
      ¬ OffRow n.2 (mn 16) (inAtom n.2 (y.eval l t (s.lane t)))) := by
  unfold Plan.operands at h
  simp only [bind, Except.bind, pure, Except.pure] at h
  split at h; · cases h
  rename_i u hu
  split at h <;> cases h
  rename_i v hv
  obtain ⟨x1, x2, x3⟩ := operand_sound W sz H hu
  obtain ⟨y1, y2, y3⟩ := operand_sound W sz H hv
  -- What the check took for MN-major covers what is.
  have weaken : ∀ {mn mn' : Bool} {n p : Nat}, (mn' = true → mn = true) → ¬ OffRow n mn p → ¬ OffRow n mn' p := by
    intro mn mn' n p imp h
    cases mn <;> cases mn' <;> by_cases sn : n < 1024 <;> simp [OffRow, sn] at h ⊢ <;> simp_all
  have may (bit : Nat) : (mnMajor (desc.eval l t (s.lane t)) bit && !C.kMajor.contains pc) = true →
      (match a.number t desc with | .ok v => mnMajor v bit | .error _ => !C.kMajor.contains pc) = true := by
    intro h
    rw [Bool.and_eq_true] at h
    split
    · rename_i e; rw [← number_sound sz H e]; exact h.1
    · exact h.2
  exact ⟨⟨x1, x2, weaken (may 15) x3⟩, ⟨y1, y2, weaken (may 16) y3⟩⟩

theorem put_sound {q : Lane} {d x : Nat} {v : Option AVal} (H : Env.sound l C.size a.env q) (k : Knows l C.size v x) :
    Env.sound l C.size (a.put d v).env (q.put d x) := by
  intro r u h
  unfold Abs.put at h
  show u.holds l C.size (if r = d then x else q.reg r)
  cases v with
  | none =>
    obtain ⟨h, n⟩ := lookup_filter (p := fun r => r != d) h
    rw [if_neg (by simpa using n)]; exact H _ _ h
  | some v =>
    simp only [List.lookup_cons] at h
    split at h
    · rename_i e; rw [if_pos (by simpa using e)]; cases h; exact k _ rfl
    · rename_i e; rw [if_neg (by simpa using e)]; exact H _ _ h

theorem kill_sound {q q' : Lane} {ds : List Nat} (H : Env.sound l C.size a.env q) (h : ∀ r, r ∉ ds → q'.reg r = q.reg r) :
    Env.sound l C.size (a.kill ds).env q' := by
  intro r u e
  obtain ⟨e, n⟩ := lookup_filter (p := fun r => !ds.contains r) e
  rw [h r (by simpa using n)]; exact H _ _ e

end

/-! ## What `Plan.step` checked -/

section
variable {t pc : Nat} {lead : Bool} {a : Abs} {next : List (Nat × Abs)}

theorem step_wait {p x y} (hi : k.code[pc]? = some (.wait p x y)) (h : C.step k t lead pc a = .ok next) :
    ∃ w, C.barrier t a x = .ok w ∧ ((C.free w = true ∧
      next = [(pc + 1, a.put p (some (.const 0))), (pc + 1, a.put p (some (.const 1)))]) ∨
      (w ∈ C.words ∧ a.synced = true ∧ ∃ v, a.number t y = .ok v ∧ v < 2 ∧ (v = 1 → w ∈ a.seen ∨ C.fresh = true) ∧
        ∃ g, next = [(pc + 1, a.put p (some (.const 0))), (pc + 1, { a.put p (some (.const 1)) with
            waited := true, seen := if v = 0 then C.words.filter fun u => u = w || a.seen.contains u else a.seen, ghost := g })] ∧
          ((C.side t lead = none ∧ g = a.ghost) ∨
            ∃ s, C.side t lead = some s ∧ C.awaited s a.ghost.taken = (w, v) ∧ C.take s a.ghost = .ok g))) := by
  unfold Plan.step at h
  rw [hi] at h
  simp only [bind, Except.bind, pure, Except.pure] at h
  split at h; · cases h
  rename_i w hw
  refine ⟨w, hw, ?_⟩
  split at h
  · rename_i f; cases h; exact .inl ⟨f, rfl⟩
  split at h; · cases h
  rename_i m
  split at h; · cases h
  rename_i sy
  split at h; · cases h
  rename_i v hv
  split at h; · cases h
  rename_i lt
  split at h; · cases h
  rename_i sn
  refine .inr ⟨by simpa using m, by simpa using sy, v, hv, by omega, ?_, ?_⟩
  · intro e; subst e
    by_cases q : w ∈ a.seen
    · exact .inl q
    · right; simpa [q] using sn
  split at h
  · rename_i sd; cases h; exact ⟨_, rfl, .inl ⟨sd, rfl⟩⟩
  rename_i s sd
  split at h; · cases h
  rename_i aw
  split at h; · cases h
  rename_i g tk
  cases h
  exact ⟨g, rfl, .inr ⟨s, sd, by simpa using aw, tk⟩⟩

theorem step_arrive {ds x n} (hi : k.code[pc]? = some (.arrive ds x n)) (h : C.step k t lead pc a = .ok next) :
    ∃ w, C.barrier t a x = .ok w ∧ ((C.free w = true ∧ next = [(pc + 1, a.kill ds)]) ∨
      (w ∈ C.words ∧ a.synced = true ∧ (C.tmem = true → a.loaded = false) ∧ ∃ s g, C.side t lead = some s ∧
        (C.mech s t).manual = true ∧ a.number t n = .ok 1 ∧ C.send t s lead a.ghost w = .ok g ∧
        next = [(pc + 1, { a.kill ds with ghost := g })])) := by
  unfold Plan.step at h
  rw [hi] at h
  simp only [bind, Except.bind, pure, Except.pure] at h
  split at h; · cases h
  rename_i w hw
  refine ⟨w, hw, ?_⟩
  split at h
  · rename_i f; cases h; exact .inl ⟨f, rfl⟩
  split at h; · cases h
  rename_i m
  split at h; · cases h
  rename_i sy
  split at h; · cases h
  rename_i nl
  split at h; · cases h
  rename_i s sd
  split at h; · cases h
  rename_i mc
  split at h; · cases h
  rename_i v hv
  split at h; · cases h
  rename_i one
  split at h; · cases h
  rename_i g cl
  cases h
  have : v = 1 := by simpa using one
  subst this
  exact .inr ⟨by simpa using m, by simpa using sy, fun h => by simpa [h] using nl, s, g, sd, by simpa using mc, hv, cl, rfl⟩

/-- A signal is for the stage the lane holds, or for the one its warp gave back. -/
theorem send_cases {s g g' w} (h : C.send t s lead g w = .ok g') : w = C.word s (C.slot g) ∧
    ((C.mech s t ≠ .warps ∧ g.held = true ∧ C.close s g = .ok g') ∨
      (C.mech s t = .warps ∧ lead = true ∧ 1 < g.due ∧ g' = { g with due := 0 })) := by
  unfold Plan.send at h
  dsimp only at h
  split at h; · cases h
  rename_i c1
  split at h; · cases h
  rename_i c2
  split at h; · cases h
  rename_i c3
  split at h; · cases h
  rename_i c4
  split at h; · cases h
  rename_i c5
  refine ⟨Decidable.not_not.mp c5, ?_⟩
  split at h
  · rename_i w; cases h
    refine .inr ⟨w, by simpa [w] using c1, ?_, rfl⟩
    have : g.due ≠ 0 := fun e => c2 ⟨w, e⟩
    have : g.due ≠ 1 := fun e => c3 ⟨w, e⟩
    omega
  · rename_i w
    exact .inl ⟨w, by simpa [w] using c4, h⟩

theorem step_rally (hi : k.code[pc]? = some .rally) (h : C.step k t lead pc a = .ok next) :
    ∃ g, C.rally t lead pc a.ghost = .ok g ∧ next = [(pc + 1, { a with ghost := g })] := by
  unfold Plan.step at h
  rw [hi] at h
  simp only [bind, Except.bind, pure, Except.pure] at h
  split at h; · cases h
  rename_i g hg
  cases h; exact ⟨g, hg, rfl⟩

theorem rally_cases {g g'} (h : C.rally t lead pc g = .ok g') :
    (g' = g ∧ ∀ s, C.side t lead = some s → C.mech s t = .warps → C.rallies.contains pc = false) ∨
    ∃ s g1, C.side t lead = some s ∧ C.mech s t = .warps ∧ C.rallies.contains pc = true ∧ g.held = true ∧
      C.close s g = .ok g1 ∧ g' = { g1 with due := if lead then 1 else 0 } := by
  unfold Plan.rally at h
  split at h
  · rename_i sd; cases h; exact .inl ⟨rfl, fun s e => by rw [sd] at e; cases e⟩
  rename_i s sd
  split at h
  · rename_i c; cases h
    refine .inl ⟨rfl, fun s' e w => ?_⟩
    rw [sd] at e; cases e
    simpa [w] using c
  rename_i c
  split at h; · cases h
  rename_i hd
  simp only [bind, Except.bind, pure, Except.pure] at h
  split at h; · cases h
  rename_i g1 cl
  cases h
  simp only [not_or, Bool.not_eq_true', Bool.not_eq_false] at c hd
  exact .inr ⟨s, g1, sd, Decidable.not_not.mp c.1, c.2, hd, cl, rfl⟩

theorem step_expect {ds x n} (hi : k.code[pc]? = some (.expect ds x n)) (h : C.step k t lead pc a = .ok next) :
    ∃ w, C.barrier t a x = .ok w ∧ ((C.free w = true ∧ next = [(pc + 1, a.kill ds)]) ∨
      (w ∈ C.words ∧ a.synced = true ∧ ∃ s g, C.side t lead = some s ∧ C.mech s t = .tma ∧
        C.lease s a.ghost = .ok g ∧ g.todo = none ∧
        w = C.word s (C.slot g) ∧ a.number t n = .ok C.total ∧
        next = [(pc + 1, { a.kill ds with ghost := { g with todo := some C.fills } })])) := by
  unfold Plan.step at h
  rw [hi] at h
  simp only [bind, Except.bind, pure, Except.pure] at h
  split at h; · cases h
  rename_i w hw
  refine ⟨w, hw, ?_⟩
  split at h
  · rename_i f; cases h; exact .inl ⟨f, rfl⟩
  split at h; · cases h
  rename_i m
  split at h; · cases h
  rename_i sy
  split at h; · cases h
  rename_i s sd
  split at h; · cases h
  rename_i mc
  split at h; · cases h
  rename_i g ls
  split at h; · cases h
  rename_i td
  split at h; · cases h
  rename_i ww
  split at h; · cases h
  rename_i v hv
  split at h
  · split at h <;> cases h
  rename_i tot
  cases h
  have : v = C.total := by simpa using tot
  subst this
  exact .inr ⟨by simpa using m, by simpa using sy, s, g, sd, by simpa using mc, ls, by simpa using td, by simpa using ww, hv, rfl⟩

theorem step_init {x n} (hi : k.code[pc]? = some (.init x n)) (h : C.step k t lead pc a = .ok next) :
    ∃ w, C.barrier t a x = .ok w ∧ ((C.free w = true ∧ next = [(pc + 1, a)]) ∨
      (w ∈ C.words ∧ a.synced = false ∧ w ∉ a.inited ∧ C.initBy.lookup w = some t ∧
        a.number t n = .ok (if C.words.idxOf w < C.depth then C.signals .producer else C.signals .consumer) ∧
        next = [(pc + 1, { a with inited := C.words.filter fun v => v = w || a.inited.contains v })])) := by
  unfold Plan.step at h
  rw [hi] at h
  simp only [bind, Except.bind, pure, Except.pure] at h
  split at h; · cases h
  rename_i w hw
  refine ⟨w, hw, ?_⟩
  split at h
  · rename_i f; cases h; exact .inl ⟨f, rfl⟩
  split at h; · cases h
  rename_i m
  split at h; · cases h
  rename_i q
  split at h; · cases h
  rename_i v hv
  simp only [Bool.or_eq_true, not_or, Bool.not_eq_true, List.contains_eq_mem, decide_eq_false_iff_not, decide_eq_true_eq,
    Decidable.not_not, ne_eq] at q
  have ct : v = (if C.words.idxOf w < C.depth then C.signals .producer else C.signals .consumer) ∧
      next = [(pc + 1, { a with inited := C.words.filter fun v => v = w || a.inited.contains v })] := by
    split at h <;> (rename_i c; split at h) <;> try (split at h <;> cases h)
    all_goals rename_i ct; cases h; simp only [c, if_true, if_false]; exact ⟨by simpa using ct, trivial⟩
  exact .inr ⟨by simpa using m, q.1.1, q.1.2, q.2, by rw [hv, ct.1], ct.2⟩

/-- Instructions that `Instr.act` describes. -/
def Instr.acts : Instr → Bool
  | .cp .. | .cpArrive _ | .copy .. | .bulkStore .. | .mma .. | .commit _ | .fence _ | .group | .drain _ | .tmemLoad _ | .tmemStore | .load .. | .store .. => true
  | _ => false

theorem step_act {i} (hi : k.code[pc]? = some i) (ha : i.acts = true) (h : C.step k t lead pc a = .ok next) :
    ∃ b g, C.act t pc a i = .ok b ∧ C.perform t (C.side t lead) a.ghost b = .ok g ∧ (g ≠ a.ghost → a.synced = true) ∧
      next = [(pc + 1, { a.kill i.defs with ghost := g, loaded := a.loaded || i.loads })] := by
  unfold Plan.step at h
  rw [hi] at h
  cases i <;> simp only [Instr.acts, Bool.false_eq_true] at ha
  all_goals
    simp only [bind, Except.bind, pure, Except.pure] at h
    split at h; · cases h
    rename_i b hb
    split at h; · cases h
    rename_i g hg
    split at h; · cases h
    rename_i sy
    cases h
    refine ⟨b, g, hb, hg, fun ne => ?_, rfl⟩
    simpa [ne] using sy

end

/-! ## Acts -/

theorem moved_sound {s : State} {t : Nat} {a : Abs} {x : Option Src} {n : Nat}
    (D : Domain C.size C.steady C.bytes C.spans l) (sz : 0 < C.size)
    (H : Env.sound l C.size a.env (s.lane t)) (h : C.moved t (s.lane t).pc a x = .ok n) :
    l.moved t (s.lane t) x = n ∧ ¬ Uneven l t (s.lane t) x := by
  cases x with
  | some x =>
    simp only [Plan.moved, bind, Except.bind, pure, Except.pure] at h
    split at h; · cases h
    rename_i m hm
    split at h <;> cases h
    rename_i even
    have e := number_sound sz H hm
    refine ⟨e, ?_⟩
    rintro ⟨_, ⟨⟩, odd⟩
    exact even (e ▸ odd)
  | none =>
    simp only [Plan.moved] at h
    split at h <;> cases h
    rename_i hn; exact ⟨D.copies _ (lookup_mem hn), nofun⟩

theorem act_sound {s : State} {t : Nat} {a : Abs} {i : Instr} {b : Act} (D : Domain C.size C.steady C.bytes C.spans l)
    (sz : 0 < C.size)
    (H : Env.sound l C.size a.env (s.lane t)) (h : C.act t (s.lane t).pc a i = .ok b) : i.act l t (s.lane t) = some b := by
  have W : Window l C.size := ⟨D.aligned, D.fits⟩
  cases i <;> simp only [Plan.act, bind, Except.bind, pure, Except.pure, reduceCtorEq] at h
  case copy d w n =>
    split at h; · cases h
    rename_i n hn
    split at h; · cases h
    rename_i x hx
    split at h <;> cases h
    rename_i y hy
    simp only [Instr.act, (offset_sound W sz H hx).2.1, (offset_sound W sz H (barrier_sound W sz H hy).1).2.1,
      (moved_sound D sz H hn).1]
  case bulkStore x n =>
    split at h; · cases h
    rename_i n hn
    split at h <;> cases h
    rename_i y hy
    simp only [Instr.act, (offset_sound W sz H hy).2.1, (moved_sound D sz H hn).1]
  case mma x y desc =>
    split at h; · cases h
    split at h <;> try cases h
    rename_i n hn
    split at h <;> cases h
    rename_i w hw
    obtain ⟨hx, hy⟩ := operands_sound W sz H hw
    simp only [Instr.act, hx.2.1, hy.2.1, D.operands _ (lookup_mem hn)]
  case commit w | cpArrive w =>
    split at h <;> cases h
    rename_i x hx; simp only [Instr.act, (offset_sound W sz H (barrier_sound W sz H hx).1).2.1]
  case cp d n src =>
    cases src with
    | none => simp only [Nat.lt_irrefl, if_false] at h; split at h <;> cases h
              rename_i x hx; simp only [Instr.act, (offset_sound W sz H (datum_sound W sz H hx).1).2.1]
    | some v =>
      dsimp only at h
      split at h; · cases h
      split at h; · cases h
      split at h <;> cases h
      rename_i x hx; simp only [Instr.act, (offset_sound W sz H (datum_sound W sz H hx).1).2.1]
  case load ds x n =>
    split at h <;> cases h
    rename_i x hx; simp only [Instr.act, (offset_sound W sz H (datum_sound W sz H hx).1).2.1]
  case store x n =>
    split at h <;> cases h
    rename_i x hx; simp only [Instr.act, (offset_sound W sz H (datum_sound W sz H hx).1).2.1]
  case tmemLoad | tmemStore => split at h <;> cases h; rfl
  all_goals cases h; rfl

/-! ## No fault -/

theorem clear_span {v x n : Nat} (e : v = l.base + x) (h : C.clear x n = true) : ¬ BadSpan C.profile l v n := by
  subst e
  unfold Plan.clear at h
  simp only [Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true, Bool.or_eq_true] at h
  rintro (h' | h' | ⟨o, m, h1, h2⟩)
  · omega
  · have := h.1; simp only [Plan.profile] at h'; omega
  · have := h.2 o m; omega

theorem close_held {s g g'} (h : C.close s g = .ok g') : g'.held = false := by
  unfold Plan.close at h
  simp only [bind, Except.bind, pure, Except.pure] at h
  split at h
  · cases h; rfl
  split at h
  · split at h; · cases h
    split at h <;> cases h
    rfl
  · cases h

/-- An accepted copy or commit signals a free barrier, or moves the ghost. -/
theorem perform_word {t sd g g' b w} (F : 0 < C.depth) (h : C.perform t sd g b = .ok g') (e : b.word = some w) :
    C.free w = true ∨ (w ∈ C.words ∧ g' ≠ g) := by
  have slot : C.slot g < C.depth := Nat.mod_lt _ F
  rcases perform_cases h with ⟨-, -, -, h⟩ | ⟨s, -, h⟩
  · exact .inl (h w e)
  cases h with
  | fence cp => cases b <;> cases cp <;> cases e
  | use nw => rw [nw] at e; cases e
  | @copy bs b g1 _ mech hd td bm us fin =>
    cases e
    refine .inr ⟨mem_words.mpr ⟨_, _, slot, rfl⟩, ?_⟩
    rintro rfl
    split at fin
    · have := close_held fin; rw [hd] at this; cases this
    · cases fin
      have := congrArg List.length (Option.some.inj td)
      rw [List.length_erase_of_mem bm] at this
      have := List.length_pos_of_mem bm; omega
  | commit mech hd cl =>
    rcases mech with ⟨-,rfl⟩ | ⟨-,rfl⟩ <;> cases e <;>
      refine .inr ⟨mem_words.mpr ⟨_, _, slot, rfl⟩, ?_⟩
    all_goals rintro rfl; have := close_held cl; rw [hd] at this; cases this

theorem perform_clear {t sd g g' b} (h : C.perform t sd g b = .ok g') :
    match b with
    | .load x n | .store x n | .cp x n | .copy x n _ | .bulkStore x n => C.clear x n = true
    | .mma x nx y ny => C.clear x nx = true ∧ C.clear y ny = true
    | _ => True := by
  cases b <;> simp only [Plan.perform] at h <;> try trivial
  all_goals
    split at h; · cases h
    rename_i c; simpa using c

/-- The warp of lane `t` keeps together at its next instruction, if that one needs it. `Script.sound` shows it. -/
def Together (k : Program) (s : State) (t : Nat) : Prop :=
  match k.code[(s.lane t).pc]? with
  | some .ret => ∀ u < k.threads, u / 32 = t / 32 → (s.lane u).turns <+: (s.lane t).turns
  | some .meet | some (.cast ..) | some .rally => ¬ Astray k s t ((s.lane t).turns ++ [((s.lane t).pc, true)])
  | some (.steer p _ _) => ¬ Astray k s t ((s.lane t).turns ++ [((s.lane t).pc, decide ((s.lane t).reg p ≠ 0))])
  | _ => True

/-- What the checker lets a lane run is defined. -/
theorem step_safe {s : State} {g : Ghost} {t : Nat} {a : Abs} {lead next} (D : Domain C.size C.steady C.bytes C.spans l)
    (sz : 0 < C.size) (dp : 0 < C.depth)
    (sl : s.launch = l) (H : Fits C l s g t a)
    (warp : Together k s t) (cnt : 0 < (s.lane t).syncs → ∀ w ∈ C.words, (s.word w).count ≠ 0)
    (h : C.step k t lead (s.lane t).pc a = .ok next) : ¬ Fault C.profile k s t := by
  have W : Window l C.size := ⟨D.aligned, D.fits⟩
  have good : ∀ {x : Addr} {w}, C.barrier t a x = .ok w → C.free w = true ∨ (w ∈ C.words ∧ a.synced = true) →
    ¬ BadWord C.profile s t x := by
    intro x w hw c
    obtain ⟨hw, -, ns⟩ := barrier_sound W sz H.env hw
    unfold BadWord; rw [sl, (offset_sound W sz H.env hw).2.1]
    rintro (h | ⟨h1, h2⟩)
    · exact ns h
    · rcases c with c | ⟨m, sy⟩
      · exact free_misses c h1
      · exact h2.elim (fun h => h m) (cnt (H.synced.mp sy) w m)
  unfold Fault
  dsimp only
  split
  · rename_i hi; unfold Plan.step at h; rw [hi] at h; cases h
  · rename_i hi; unfold Plan.step at h; rw [hi] at h; cases h
  · rename_i hi
    rw [Together, hi] at warp
    rintro ⟨u, hu, uw, np⟩
    exact np (warp u hu uw)
  · rename_i hi
    rw [Together, hi] at warp; exact warp
  · rename_i hi
    rw [Together, hi] at warp; exact warp
  · rename_i hi
    rw [Together, hi] at warp; exact warp
  · rename_i p b n hi
    rw [Together, hi] at warp; exact warp
  · rename_i g n hi
    unfold Plan.step at h; rw [hi] at h; dsimp only at h
    split at h; · cases h
    rename_i u; simp only [Bool.true_and, Bool.not_eq_true', Bool.not_eq_false] at u
    simp [Plan.profile, u]
  · rename_i x hi
    unfold Plan.step at h; rw [hi] at h
    simp only [bind, Except.bind, pure, Except.pure] at h
    split at h; · cases h
    rename_i v hv
    split at h; · cases h
    rw [sl, number_sound sz H.env hv]; assumption
  · rename_i x n hi
    obtain ⟨w, hw, c⟩ := step_init hi h
    obtain ⟨hw, -, ns⟩ := barrier_sound W sz H.env hw
    rw [sl, (offset_sound W sz H.env hw).2.1]
    rintro (h | ⟨h1, h2⟩)
    · exact ns h
    · rcases c with ⟨c, -⟩ | ⟨m, -, ni, ib, -⟩
      · exact free_misses c h1
      · exact h2.elim (fun h => h m) fun h => ni ((H.inited w m ib).mpr h)
  · rename_i p x y hi
    obtain ⟨w, hw, c⟩ := step_wait hi h
    have e2 := (offset_sound W sz H.env (barrier_sound W sz H.env hw).1).2.1
    rintro (h | ⟨h1, h2, h3, h4⟩)
    · exact good hw (c.imp And.left fun c => ⟨c.1, c.2.1⟩) h
    · rw [sl] at h1 h3 h4; rw [e2] at h1 h4
      rcases c with ⟨c, -⟩ | ⟨m, -, v, hv, lt, sn, -⟩
      · obtain ⟨s', i, hi, rfl⟩ := mem_words.mp h1
        rw [not_free hi] at c; cases c
      · rw [number_sound sz H.env hv] at h3
        rcases sn (by omega) with h | h
        · have := (H.seen w h).2; omega
        · rw [show C.profile.fresh = C.fresh from rfl, h] at h2; cases h2
  · rename_i hi
    obtain ⟨w, hw, c⟩ := step_arrive hi h
    rintro (h | ⟨h1, h2, h3⟩)
    · exact good hw (c.imp And.left fun c => ⟨c.1, c.2.1⟩) h
    · rw [sl, (offset_sound W sz H.env (barrier_sound W sz H.env hw).1).2.1] at h3
      rcases c with ⟨c, -⟩ | ⟨-, -, nl, -⟩
      · obtain ⟨s', i, hi, rfl⟩ := mem_words.mp h3
        rw [not_free hi] at c; cases c
      · rw [← H.fenced.loaded, nl h1] at h2; cases h2
  · rename_i hi
    obtain ⟨w, hw, c⟩ := step_expect hi h
    exact good hw (c.imp And.left fun c => ⟨c.1, c.2.1⟩)
  · rename_i x hi
    obtain ⟨b, g', hb, hg, sy, -⟩ := step_act hi rfl h
    simp only [Plan.act, bind, Except.bind, pure, Except.pure] at hb
    split at hb <;> cases hb
    rename_i w hw
    exact good hw ((perform_word dp hg rfl).imp id fun c => ⟨c.1, sy c.2⟩)
  · rename_i x hi
    obtain ⟨b, g', hb, hg, sy, -⟩ := step_act hi rfl h
    simp only [Plan.act, bind, Except.bind, pure, Except.pure] at hb
    split at hb <;> cases hb
    rename_i w hw
    exact good hw ((perform_word dp hg rfl).imp id fun c => ⟨c.1, sy c.2⟩)
  · rename_i ds hi
    obtain ⟨b, g', hb, -⟩ := step_act hi rfl h
    rintro ⟨h1, w, h, m⟩
    simp only [Plan.act, show C.tmem = true from h1, Bool.true_and] at hb
    split at hb; · cases hb
    rename_i nw
    exact H.fenced.waited (eq_false_of_ne_true nw) w h m
  · rename_i hi
    obtain ⟨b, g', hb, -⟩ := step_act hi rfl h
    rintro ⟨h1, w, h, m⟩
    simp only [Plan.act, show C.tmem = true from h1, Bool.true_and] at hb
    split at hb; · cases hb
    rename_i nw
    exact H.fenced.waited (eq_false_of_ne_true nw) w h m
  · rename_i x n src hi
    obtain ⟨b, g', hb, hg, -, -⟩ := step_act hi rfl h
    have valid : ∃ w, C.datum t a x n = .ok w ∧ b = .cp w n ∧ ∀ v, src = some v → v.eval l t (s.lane t) ≤ n := by
      cases src <;> simp only [Plan.act, bind, Except.bind, pure, Except.pure, Nat.lt_irrefl, if_false] at hb
      · split at hb <;> cases hb; exact ⟨_, ‹_›, rfl, nofun⟩
      · split at hb; · cases hb
        rename_i m hm
        split at hb; · cases hb
        split at hb <;> cases hb
        refine ⟨_, ‹_›, rfl, ?_⟩; rintro v ⟨⟩; rw [number_sound sz H.env hm]; omega
    obtain ⟨_, hw, rfl, valid⟩ := valid
    obtain ⟨hw, al⟩ := datum_sound W sz H.env hw
    rw [sl]
    rintro (h | h | ⟨v,e,h⟩)
    · exact clear_span (offset_sound W sz H.env hw).1 (perform_clear hg) h
    · exact h al
    · exact Nat.not_lt_of_le (valid v e) h
  · rename_i x _ hi
    obtain ⟨b, g', hb, hg, -, -⟩ := step_act hi rfl h
    simp only [Plan.act, bind, Except.bind, pure, Except.pure] at hb
    split at hb; · cases hb
    rename_i n hn
    split at hb <;> cases hb
    rename_i y hy
    obtain ⟨size, even⟩ := moved_sound D sz H.env hn
    rw [sl, size]
    exact fun h => h.elim (clear_span (offset_sound W sz H.env hy).1 (perform_clear hg)) even
  · rename_i d x _ hi
    obtain ⟨b, g', hb, hg, sy, -⟩ := step_act hi rfl h
    simp only [Plan.act, bind, Except.bind, pure, Except.pure] at hb
    split at hb; · cases hb
    rename_i n hn
    split at hb; · cases hb
    rename_i y hy
    split at hb <;> cases hb
    rename_i w hw
    obtain ⟨size, even⟩ := moved_sound D sz H.env hn
    rintro (h | h | h)
    · exact good hw ((perform_word dp hg rfl).imp id fun c => ⟨c.1, sy c.2⟩) h
    · rw [sl, size] at h
      exact clear_span (offset_sound W sz H.env hy).1 (perform_clear hg) h
    · rw [sl] at h; exact even h
  · rename_i x y desc hi
    obtain ⟨b, g', hb, hg, -, -⟩ := step_act hi rfl h
    simp only [Plan.act, bind, Except.bind, pure, Except.pure] at hb
    split at hb; · cases hb
    rename_i nw
    split at hb <;> try cases hb
    rename_i n hn
    split at hb <;> cases hb
    rename_i w hw
    have c := perform_clear hg
    obtain ⟨hx, hy⟩ := operands_sound W sz H.env hw
    simp only [sl, D.operands _ (lookup_mem hn)]
    rintro (h | h | ⟨w, h, m⟩ | h | h)
    · exact clear_span hx.1 c.1 h
    · exact clear_span hy.1 c.2 h
    · exact H.fenced.waited (eq_false_of_ne_true nw) w h m
    · exact hx.2.2 h
    · exact hy.2.2 h
  · rename_i ds x n hi
    obtain ⟨b, g', hb, hg, -, -⟩ := step_act hi rfl h
    simp only [Plan.act, bind, Except.bind, pure, Except.pure] at hb
    split at hb <;> cases hb
    rename_i w hw
    obtain ⟨hw, al⟩ := datum_sound W sz H.env hw
    rw [sl]; exact fun h => h.elim (clear_span (offset_sound W sz H.env hw).1 (perform_clear hg)) fun h => h al
  · rename_i x n hi
    obtain ⟨b, g', hb, hg, -, -⟩ := step_act hi rfl h
    simp only [Plan.act, bind, Except.bind, pure, Except.pure] at hb
    split at hb <;> cases hb
    rename_i w hw
    obtain ⟨hw, al⟩ := datum_sound W sz H.env hw
    rw [sl]; exact fun h => h.elim (clear_span (offset_sound W sz H.env hw).1 (perform_clear hg)) fun h => h al
  · exact id

end Warpdrive.Tier2
