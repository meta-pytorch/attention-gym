import Warpdrive.Tier2.Script

/-! # The script check is sound

What the lanes of a warp share after the turns `h` is a function of `h`: the registers the script claims (`past`) and
the next turn (`Path`). So the turns of two lanes of a warp are always one a prefix of the other. -/
namespace Warpdrive.Tier2

/-! ## Formulas -/

theorem Sym.eval_flat {l : Launch} {t u : Nat} {h : List Turn} {P : Nat → Nat} (e : t / 32 = u / 32) :
    ∀ {x : Sym}, x.flat = true → x.eval l t h P = x.eval l u h P := by
  intro x
  induction x <;> simp_all [Sym.flat, Sym.eval]

theorem Sym.eval_ground {l : Launch} {t : Nat} {h : List Turn} {P : Nat → Nat} :
    ∀ {x : Sym}, x.ground = true → x.eval l t h P = x.of t := by
  intro x
  induction x <;> simp_all [Sym.ground, Sym.eval, Sym.of]

theorem Sym.eval_even {l : Launch} {n t : Nat} {h : List Turn} {P : Nat → Nat} (lt : t < n) :
    ∀ {x : Sym}, x.even n = true → x.eval l (32 * (t / 32)) h P = x.eval l t h P := by
  intro x
  have base : ∀ {x : Sym}, (x.flat || (x.ground && (List.range n).all fun t => x.of t == x.of (32 * (t / 32)))) = true →
      x.eval l (32 * (t / 32)) h P = x.eval l t h P := by
    intro x e
    rcases Bool.or_eq_true _ _ ▸ e with e | e
    · exact Sym.eval_flat (by omega) e
    · rw [Bool.and_eq_true, List.all_eq_true] at e
      rw [Sym.eval_ground e.1, Sym.eval_ground e.1]
      exact (eq_of_beq (e.2 t (List.mem_range.mpr lt))).symm
  induction x with
  | one _ x ih =>
    intro e; unfold Sym.even at e; rcases Bool.or_eq_true _ _ ▸ e with e | e
    · exact base e
    · simp only [Sym.eval, ih e]
  | two _ x y ih1 ih2 =>
    intro e; unfold Sym.even at e; rcases Bool.or_eq_true _ _ ▸ e with e | e
    · exact base e
    · rw [Bool.and_eq_true] at e; simp only [Sym.eval, ih1 e.1, ih2 e.2]
  | three _ x y z ih1 ih2 ih3 | app _ x y z ih1 ih2 ih3 =>
    intro e; unfold Sym.even at e; rcases Bool.or_eq_true _ _ ▸ e with e | e
    · exact base e
    · simp only [Bool.and_eq_true] at e; simp only [Sym.eval, ih1 e.1.1, ih2 e.1.2, ih3 e.2]
  | _ =>
    intro e; unfold Sym.even at e; rcases Bool.or_eq_true _ _ ▸ e with e | e
    · exact base e
    · cases e

theorem Sym.eval_closed {l : Launch} {t : Nat} {h h' : List Turn} {P P' : Nat → Nat} :
    ∀ {x : Sym}, x.closed = true → x.eval l t h P = x.eval l t h' P' := by
  intro x
  induction x <;> simp_all [Sym.closed, Sym.eval]

theorem Sym.eval_fold {l : Launch} {t : Nat} {h : List Turn} {P : Nat → Nat} (x : Sym) :
    x.fold.eval l t h P = x.eval l t h P := by
  unfold Sym.fold; split <;> rfl

namespace Fact

/-- What `f` claims of lane `t` is true. `P`: the registers at its last turn. -/
structure Holds (l : Launch) (t : Nat) (P : Nat → Nat) (f : Fact) (q : Lane) : Prop where
  env : ∀ {r e}, f.env.lookup r = some e → q.reg r = e.eval l t q.turns P
  reads : ∀ {n}, f.reads = some n → q.reads = n

variable {l : Launch} {t : Nat} {P : Nat → Nat} {f g : Fact} {q q' : Lane}

theorem mem_of_lookup {r : Nat} {e : Sym} : ∀ {xs : List (Nat × Sym)}, xs.lookup r = some e → (r, e) ∈ xs
  | [], h => by cases h
  | (a, b) :: xs, h => by
    rw [List.lookup_cons] at h
    split at h
    · rename_i c; cases h; rw [eq_of_beq c]; exact .head _
    · exact .tail _ (mem_of_lookup h)

theorem lookup_kill {ds : List Nat} {r : Nat} {e : Sym} : (f.kill ds).env.lookup r = some e →
    r ∉ ds ∧ f.env.lookup r = some e := by
  unfold kill
  simp only
  induction f.env with
  | nil => intro h; cases h
  | cons x xs ih =>
    obtain ⟨a, b⟩ := x
    rw [List.filter_cons, List.lookup_cons]
    split
    · rename_i c
      rw [List.lookup_cons]
      split
      · rename_i y; intro h; rw [eq_of_beq y]; exact ⟨by simpa using c, h⟩
      · exact ih
    · rename_i c
      intro h
      have := ih h
      split
      · rename_i y; rw [eq_of_beq y] at this; exact absurd this.1 (by simpa using c)
      · exact this

theorem Holds.val (H : f.Holds l t P q) {x : Src} {e : Sym} (h : f.val x = some e) : x.eval l t q = e.eval l t q.turns P := by
  cases x <;> simp only [Fact.val, Option.some.injEq] at h
  case reg r => exact H.env h
  all_goals subst h; rfl

/-- Registers outside `ds` are as before. -/
theorem Holds.kill (H : f.Holds l t P q) {ds : List Nat} (regs : ∀ r, r ∉ ds → q'.reg r = q.reg r) (turns : q'.turns = q.turns)
    (reads : q'.reads = q.reads) : (f.kill ds).Holds l t P q' where
  env h := by obtain ⟨n, h⟩ := lookup_kill h; rw [regs _ n, turns]; exact H.env h
  reads h := by rw [reads]; exact H.reads h

theorem Holds.put (H : f.Holds l t P q) {d : Nat} {v : Option Sym} (regs : ∀ r, r ≠ d → q'.reg r = q.reg r)
    (turns : q'.turns = q.turns)
    (reads : q'.reads = q.reads) (val : ∀ e, v = some e → q'.reg d = e.eval l t q.turns P) : (f.put d v).Holds l t P q' := by
  cases v with
  | none => exact H.kill (fun r n => regs r (by simpa using n)) turns reads
  | some v =>
    refine ⟨fun {r e} h => ?_, fun h => by rw [reads]; exact H.reads h⟩
    simp only [Fact.put, List.lookup_cons] at h
    rw [turns]
    split at h
    · rename_i c; cases h; rw [eq_of_beq c]; exact val _ rfl
    · rename_i c; rw [regs r (by simpa using c)]; exact H.env h

theorem Holds.covers (H : f.Holds l t P q) (c : g.covers f = true) : g.Holds l t P q := by
  simp only [Fact.covers, Bool.and_eq_true, List.all_eq_true, Bool.or_eq_true, beq_iff_eq] at c
  refine ⟨fun h => H.env (c.1 _ (mem_of_lookup h)), fun h => H.reads ?_⟩
  rcases c.2 with e | e
  · rw [e] at h; cases h
  · rw [← e]; exact h

theorem form_sound {op : Alu} {xs : List Src} (H : f.Holds l t P q) {e : Sym} (h : op.form (xs.map f.val) = some e) :
    op.eval (xs.map (Src.eval l t q)) = e.eval l t q.turns P := by
  match xs with
  | [] | _ :: _ :: _ :: _ :: _ => simp [Alu.form] at h
  | [x] =>
    cases a : f.val x <;> simp only [Alu.form, List.map_cons, List.map_nil, a, Option.some.injEq, reduceCtorEq] at h
    subst h; simp [Sym.eval_fold, Sym.eval, H.val a]
  | [x, y] =>
    cases a : f.val x <;> cases b : f.val y <;>
      simp only [Alu.form, List.map_cons, List.map_nil, a, b, Option.some.injEq, reduceCtorEq] at h
    subst h; simp [Sym.eval_fold, Sym.eval, H.val a, H.val b]
  | [x, y, z] =>
    cases a : f.val x <;> cases b : f.val y <;> cases c : f.val z <;>
      simp only [Alu.form, List.map_cons, List.map_nil, a, b, c, Option.some.injEq, reduceCtorEq] at h
    subst h; simp [Sym.eval_fold, Sym.eval, H.val a, H.val b, H.val c]

theorem Holds.load (H : f.Holds l t P q) {steady : Bool} (hs : steady = true → l.steady = true) {ds : List Nat} {a : Addr}
    (hv : Havoc ds q q') (rd : l.Reads t ds a q q') {b : Bool} :
    (f.load steady q.pc ds a).Holds l t P { q' with loaded := b, reads := q.reads + 1 } := by
  obtain ⟨-, -, -, regs, -, -, turns, -⟩ := hv
  have all : ∀ {g : Fact}, g.Holds l t P { q' with loaded := b, reads := q.reads } →
      ({ g with reads := f.reads.map (· + 1) } : Fact).Holds l t P { q' with loaded := b, reads := q.reads + 1 } := by
    intro g G
    refine ⟨G.env, fun {n} h => ?_⟩
    obtain ⟨m, e, rfl⟩ := Option.map_eq_some'.mp h
    simp [H.reads e]
  unfold Fact.load
  apply all
  split
  · rename_i d
    refine H.put (fun r n => regs r (by simpa using n)) turns rfl fun e h => ?_
    split at h
    · rename_i d' n x c hr hx
      split at h <;> cases h
      cases c
      rename_i st
      have := rd (hs st) d rfl
      simp only [this, Sym.eval, H.reads hr, H.val hx]
    · cases h
  · exact H.kill regs turns rfl

end Fact

namespace Script

/-! ## What a warp shares -/

section
variable (S : Script) (k : Program) (l : Launch) (w : Nat)

/-- What register `r` holds at the turn at `pc` after the turns `h` (last first), if its formula there is flat. -/
def value (P : Nat → Nat) (h : List Turn) (pc r : Nat) : Nat :=
  match (S.fact (index h) pc).bind (·.env.lookup r) with
  | some e => e.eval l (32 * w) h.reverse P
  | none => 0

/-- Broadcasts among the turns. -/
def casts : List Turn → Nat
  | [] => 0
  | (pc, _) :: h => match k.code[pc]? with
    | some (.cast ..) => casts h + 1
    | _ => casts h

/-- The registers right after the turns `h` (last first), where the script claims them. -/
def past : List Turn → Nat → Nat
  | [], _ => 0
  | (pc, _) :: h, r => match k.code[pc]? with
    | some (.cast d _) => if r = d then l.air w (casts k h) else S.value l w (past h) h pc r
    | _ => S.value l w (past h) h pc r

/-- The way the warp goes at the turn at `pc`. -/
def way (h : List Turn) (pc : Nat) : Bool :=
  match k.code[pc]? with
  | some (.steer p _ _) => decide (S.value l w (S.past k l w h) h pc p ≠ 0)
  | _ => true

/-- Turns (last first) as the script has them. Each is a function of those before. -/
inductive Path : List Turn → Prop
  | nil : Path []
  | cons {h pc} : Path h → S.next (index h) = some (some pc) → Path ((pc, S.way k l w h pc) :: h)
end

variable {S : Script} {k : Program} {l : Launch} {w : Nat}

theorem suffix_cases {α} {g h : List α} (s : g <:+ h) : g = h ∨ ∃ y, y :: g <:+ h := by
  obtain ⟨t, rfl⟩ := s
  rcases List.eq_nil_or_concat t with rfl | ⟨t, y, rfl⟩
  · exact .inl rfl
  · exact .inr ⟨y, t, by simp⟩

theorem Path.after {g h : List Turn} {y : Turn} (p : S.Path k l w h) (s : y :: g <:+ h) :
    ∃ pc, S.next (index g) = some (some pc) ∧ y = (pc, S.way k l w g pc) := by
  induction p with
  | nil => exact absurd (List.suffix_nil.mp s) (by simp)
  | cons _ n ih =>
    rcases List.suffix_cons_iff.mp s with e | s
    · cases e; exact ⟨_, n, rfl⟩
    · exact ih s

/-- Two lanes of a warp took the same turns, as far as both went. -/
theorem Path.comparable {g h : List Turn} (p : S.Path k l w g) (p' : S.Path k l w h) : g <:+ h ∨ h <:+ g := by
  induction p' with
  | nil => exact .inr List.nil_suffix
  | cons _ n ih =>
    rcases ih with s | s
    · exact .inl (s.trans (List.suffix_cons ..))
    · rcases suffix_cases s with rfl | ⟨y, s⟩
      · exact .inl (List.suffix_cons ..)
      · obtain ⟨pc, n', rfl⟩ := p.after s
        rw [n] at n'; cases n'
        exact .inr s

/-! ## One lane -/

/-- Lane `t` is where the script says. -/
structure Follows (S : Script) (k : Program) (l : Launch) (t : Nat) (q : Lane) : Prop where
  path : S.Path k l (t / 32) q.turns.reverse
  casts : q.casts = casts k q.turns.reverse
  fact : ∃ f, S.fact (index q.turns.reverse) q.pc = some f ∧ f.Holds l t (S.past k l (t / 32) q.turns.reverse) q

theorem value_eq {P : Nat → Nat} {t pc r : Nat} {q : Lane} {f : Fact} {e : Sym} (H : f.Holds l t P q)
    (at_ : S.fact (index q.turns.reverse) pc = some f) (h : f.env.lookup r = some e)
    (ev : e.eval l (32 * (t / 32)) q.turns P = e.eval l t q.turns P) :
    S.value l (t / 32) P q.turns.reverse pc r = q.reg r := by
  unfold value
  simp only [at_, Option.some_bind, h, List.reverse_reverse]
  rw [H.env h]; exact ev

variable {steady : Bool}

theorem ok_step (ok : S.ok k steady = true) {i pc : Nat} {f : Fact} (h : S.fact i pc = some f) :
    (S.step k steady i pc f).isOk = true := by
  unfold fact at h
  obtain ⟨R, hR, h⟩ := Option.bind_eq_some.mp h
  split at h
  · cases h
  rename_i lt
  simp only [Script.ok, Bool.and_eq_true, List.all_eq_true, List.mem_range] at ok
  have hi : i < S.size := by
    apply Decidable.byContradiction; intro n
    rw [Array.getElem?_eq_none (by omega)] at hR; cases hR
  have hj : pc - R.first < R.facts.size := by
    apply Decidable.byContradiction; intro n
    rw [Array.getElem?_eq_none (by omega)] at h; cases h
  have := ok.2 i hi
  rw [hR] at this
  have := List.all_eq_true.mp this _ (List.mem_range.mpr hj)
  rw [h] at this
  rwa [show R.first + (pc - R.first) = pc by omega] at this

theorem of_any {α} {o : Option α} {p : α → Bool} (h : o.any p = true) : ∃ x, o = some x ∧ p x = true := by
  cases o with
  | none => cases h
  | some x => exact ⟨x, rfl, h⟩

theorem ite_ok {c : Prop} [Decidable c] {m : String}
    (h : (if c then .ok () else .error m : Except String Unit).isOk = true) : c := by
  apply Decidable.byContradiction; intro n
  rw [if_neg n] at h; cases h

/-- A step that is no turn. -/
theorem Follows.advance {t : Nat} {q q' : Lane} (F : S.Follows k l t q) (ok : S.ok k steady = true) {i : Instr}
    (code : k.code[q.pc]? = some i)
    (plain : (∀ d a, i ≠ .cast d a) ∧ (i ≠ .meet ∧ i ≠ .rally) ∧ i ≠ .ret ∧ (∀ p b n, i ≠ .steer p b n) ∧ ∀ y, i ≠ .bad y)
    (turns : q'.turns = q.turns) (casts : q'.casts = q.casts) (goes : q'.pc ∈ i.successors q.pc)
    (holds : ∀ {f : Fact} {P}, f.Holds l t P q → (f.step steady q.pc i).Holds l t P q') : S.Follows k l t q' := by
  obtain ⟨path, cs, f, hf, H⟩ := F
  have st := ok_step ok hf
  refine ⟨turns ▸ path, by rw [casts, turns]; exact cs, ?_⟩
  unfold step at st
  simp only [code] at st
  obtain ⟨p1, ⟨p2, p2'⟩, p3, p4, p5⟩ := plain
  split at st
  · contradiction
  · rename_i e; cases e; exact absurd rfl (p5 _)
  · rename_i e; cases e; contradiction
  · rename_i e; cases e; contradiction
  · rename_i e; cases e; contradiction
  · rename_i e; cases e; exact absurd rfl (p1 _ _)
  · rename_i e; cases e; exact absurd rfl (p4 _ _ _)
  · rename_i e; cases e
    have := List.all_eq_true.mp (ite_ok st) _ goes
    obtain ⟨g, hg, c⟩ := of_any this
    exact ⟨g, turns ▸ hg, (turns ▸ holds H).covers c⟩

/-- After a turn the lane still knows what the script claims there. -/
theorem enter {t : Nat} {q q' : Lane} {f g : Fact} {cast : Option Nat} {pc : Nat} {P P' : Nat → Nat} (H : f.Holds l t P q)
    (at_ : S.fact (index q.turns.reverse) pc = some f) (c : g.enters f cast = true) (reads : q'.reads = 0)
    (regs : ∀ r, cast ≠ some r → q'.reg r = q.reg r ∧ P' r = S.value l (t / 32) P q.turns.reverse pc r)
    (sent : ∀ r, cast = some r → q'.reg r = P' r) : g.Holds l t P' q' := by
  simp only [Fact.enters, Bool.and_eq_true, List.all_eq_true, Bool.or_eq_true, beq_iff_eq] at c
  refine ⟨fun {r e} h => ?_, fun {n} h => ?_⟩
  · have := c.1 _ (Fact.mem_of_lookup h)
    simp only at this
    split at this
    · rename_i o
      subst o
      by_cases x : cast = some r
      · exact sent r x
      · simp only [Bool.or_eq_true, beq_iff_eq, x, false_or] at this
        obtain ⟨e, he, fl⟩ := of_any this
        rw [(regs r x).1, Sym.eval, (regs r x).2, value_eq H at_ he (Sym.eval_flat (by omega) fl)]
    · simp only [Bool.and_eq_true, bne_iff_ne, ne_eq, beq_iff_eq] at this
      rw [(regs r this.1.1).1, H.env this.2]
      exact Sym.eval_closed this.1.2
  · rcases c.2 with e | e
    · rw [e] at h; cases h
    · rw [e] at h; cases h; exact reads

/-- A turn keeps the lane on the script. -/
theorem Follows.turn {t : Nat} {q q' : Lane} (F : S.Follows k l t q) (ht : t < k.threads) (ok : S.ok k steady = true) {i : Instr}
    (code : k.code[q.pc]? = some i)
    (h : match i with
      | .meet | .rally => q' = q.turn true (q.pc + 1)
      | .cast d _ => q' = q.cast d (l.air (t / 32) q.casts)
      | .steer p b n => q' = q.turn (decide (q.reg p ≠ 0)) (if decide (q.reg p ≠ 0) = b then n else q.pc + 1)
      | _ => False) : S.Follows k l t q' := by
  obtain ⟨path, cs, f, hf, H⟩ := F
  have st := ok_step ok hf
  unfold step at st
  simp only [code] at st
  cases i <;> try exact h.elim
  case meet | rally =>
    subst h
    have st := ite_ok st
    simp only [Bool.and_eq_true, decide_eq_true_eq] at st
    obtain ⟨g, hg, c⟩ := of_any st.2
    have w : S.way k l (t / 32) q.turns.reverse q.pc = true := by simp [way, code]
    refine ⟨?_, ?_, g, ?_, enter H hf c rfl (fun r _ => ⟨rfl, ?_⟩) (fun r h => by cases h)⟩
    · have := path.cons st.1; rw [w] at this; simpa [Lane.turn] using this
    · simpa [Lane.turn, Script.casts, code] using cs
    · simpa [Lane.turn, index] using hg
    · simp [Lane.turn, past, code]
  case cast d a =>
    subst h
    have st := ite_ok st
    simp only [Bool.and_eq_true, decide_eq_true_eq] at st
    obtain ⟨g, hg, c⟩ := of_any st.2
    have w : S.way k l (t / 32) q.turns.reverse q.pc = true := by simp [way, code]
    refine ⟨?_, ?_, g, ?_, enter H hf c rfl (fun r n => ?_) (fun r h => ?_)⟩
    · have := path.cons st.1; rw [w] at this; simpa [Lane.cast] using this
    · simpa [Lane.cast, Script.casts, code] using cs
    · simpa [Lane.cast, Lane.put, index] using hg
    · have n : r ≠ d := fun e => n (by rw [e])
      simp [Lane.cast, Lane.put, past, code, n]
    · cases h; simp [Lane.cast, Lane.put, past, code, cs]
  case steer p b n =>
    subst h
    dsimp only at st
    split at st
    · cases st
    rename_i e he
    have st := ite_ok st
    simp only [Bool.and_eq_true, decide_eq_true_eq] at st
    obtain ⟨⟨fl, nx⟩, all⟩ := st
    have v := value_eq H hf he (Sym.eval_even ht fl)
    have w : S.way k l (t / 32) q.turns.reverse q.pc = decide (q.reg p ≠ 0) := by simp only [way, code, v]
    have := List.all_eq_true.mp all (decide (q.reg p ≠ 0)) (by
      split
      · have := H.env he; rw [this]; exact .head _
      · cases decide (q.reg p ≠ 0) <;> simp)
    obtain ⟨g, hg, c⟩ := of_any this
    refine ⟨?_, ?_, g, ?_, enter H hf c rfl (fun r _ => ⟨rfl, ?_⟩) (fun r h => by cases h)⟩
    · have := path.cons nx; rw [w] at this; simpa [Lane.turn] using this
    · simpa [Lane.turn, Script.casts, code] using cs
    · simpa [Lane.turn, index] using hg
    · simp [Lane.turn, past, code]

theorem start (ok : S.ok k steady = true) {t : Nat} {q : Lane} (pc : q.pc = 0) (casts : q.casts = 0) (turns : q.turns = [])
    (reads : q.reads = 0) : S.Follows k l t q := by
  simp only [Script.ok, Bool.and_eq_true] at ok
  obtain ⟨f, hf, e⟩ := of_any ok.1.1
  have r := ok.1.2
  rw [hf] at r
  refine ⟨turns ▸ .nil, by rw [casts, turns]; rfl, f, by rw [turns, pc]; exact hf, fun h => ?_, fun h => ?_⟩
  · rw [List.isEmpty_iff.mp e] at h; cases h
  · simp only [Option.any_some, Bool.or_eq_true, beq_iff_eq, h, reduceCtorEq, false_or, Option.some.injEq] at r
    rw [reads, r]

theorem Follows.local {t : Nat} {i : Instr} {q q' : Lane} (F : S.Follows k l t q) (ht : t < k.threads) (ok : S.ok k steady = true)
    (hs : steady = true → l.steady = true)
    (code : k.code[q.pc]? = some i) (st : Local l t i q q') : S.Follows k l t q' := by
  cases st with
  | meet => exact F.turn ht ok code rfl
  | steer => exact F.turn ht ok code rfl
  | alu =>
    exact F.advance ok code (by simp) rfl rfl (.head _) fun H =>
      H.put (fun r n => by simp [Lane.put, n]) rfl rfl fun e h => by simpa [Lane.put] using Fact.form_sound H h
  | app =>
    refine F.advance ok code (by simp) rfl rfl (.head _) fun H =>
      H.put (fun r n => by simp [Lane.put, n]) rfl rfl fun e h => ?_
    simp only [bind, Option.bind_eq_some, pure, Option.some.injEq] at h
    obtain ⟨x, hx, y, hy, z, hz, rfl⟩ := h
    simp [Lane.put, Sym.eval, H.val hx, H.val hy, H.val hz]
  | havoc h =>
    exact F.advance ok code (by simp) h.2.2.2.2.2.2.1 h.2.2.1 (by simp [h.1, Instr.successors]) fun H =>
      H.kill h.2.2.2.1 h.2.2.2.2.2.2.1 h.2.2.2.2.2.2.2.1
  | fetch h r =>
    exact F.advance ok code (by simp) h.2.2.2.2.2.2.1 h.2.2.1 (by simp [h.1, Instr.successors]) fun H =>
      H.load hs h r (b := _)
  | @elect ds p _ _ h r =>
    refine F.advance ok code (by simp) h.2.2.2.2.2.2.1 h.2.2.1 (by simp [h.1, Instr.successors]) fun {f _} H => ?_
    show ((f.kill (p :: ds)).put p (some .lead)).Holds ..
    refine (H.kill h.2.2.2.1 h.2.2.2.2.2.2.1 h.2.2.2.2.2.2.2.1).put (fun _ _ => rfl) rfl rfl fun e h => ?_
    cases h; exact r
  | timeout =>
    exact F.advance ok code (by simp) rfl rfl (.head _) fun H =>
      H.kill (fun r n => by simp at n; simp [Lane.put, n]) rfl rfl
  | nop | named | after | before | goto | fall =>
    exact F.advance ok code (by simp) rfl rfl (by simp [Instr.successors])
      fun H => ⟨H.env, H.reads⟩
  | jump => exact F.advance ok code (by simp) rfl rfl (by simp [Instr.successors]) fun H => ⟨H.env, H.reads⟩

/-! ## All lanes -/

/-- Every reachable lane follows the script. -/
theorem follows (ok : S.ok k steady = true) (hs : steady = true → l.steady = true) {decode F} {s : Program × State} {tr}
    (reach : Verified.Reach (semantics decode F) k l s tr) : s.1 = k ∧ s.2.launch = l ∧ ∀ t, S.Follows k l t (s.2.lane t) := by
  induction reach with
  | init h =>
    obtain ⟨q, h, rfl⟩ := h
    exact ⟨rfl, rfl, fun t => start ok (h t).1 (h t).2.2.1 (h t).2.2.2.2.2.1 (h t).2.2.2.2.2.2.1⟩
  | @step s tr e s' _ st ih =>
    obtain ⟨k', s⟩ := s
    obtain ⟨k'', s'⟩ := s'
    obtain ⟨rfl, rfl, ih⟩ := ih
    obtain ⟨eq, st⟩ := st
    simp only at eq st ih ⊢
    refine ⟨eq, ?_⟩
    have move : ∀ {t q}, S.Follows k' s.launch t q → ∀ u, S.Follows k' s.launch u (if u = t then q else s.lane u) := by
      intro t q h u; split
      · rename_i e; exact e ▸ h
      · exact ih u
    cases st with
    | loc ht c h => exact ⟨rfl, move ((ih _).local ht ok hs c h)⟩
    | sync _ c _ => exact ⟨rfl, move ((ih _).advance ok c (by simp) rfl rfl (.head _) fun H => ⟨H.env, H.reads⟩)⟩
    | cast ht c _ | rally ht c => exact ⟨rfl, move ((ih _).turn ht ok c rfl)⟩
    | disperse _ c _ => exact ⟨rfl, move ((ih _).advance ok c (by simp) rfl rfl (.head _) fun H => ⟨H.env, H.reads⟩)⟩
    | init _ c => exact ⟨rfl, move ((ih _).advance ok c (by simp) rfl rfl (.head _) fun H => ⟨H.env, H.reads⟩)⟩
    | pass _ c _ =>
      exact ⟨rfl, move ((ih _).advance ok c (by simp) rfl rfl (.head _) fun H =>
        H.kill (fun r n => by simp at n; simp [Lane.put, n]) rfl rfl)⟩
    | arrive _ c h | expect _ c h =>
      exact ⟨rfl, move ((ih _).advance ok c (by simp) h.2.2.2.2.2.2.1 h.2.2.1 (by simp [h.1, Instr.successors])
        fun H => H.kill h.2.2.2.1 h.2.2.2.2.2.2.1 h.2.2.2.2.2.2.2.1)⟩
    | @act t i a q _ c a h r =>
      refine ⟨rfl, move ?_⟩
      obtain ⟨hp, -, hc, hr, -, -, ht, hn, -⟩ := id h
      cases i <;> try cases a
      case load.refl ds a n =>
        exact (ih _).advance ok c (by simp) ht hc (by simp [hp, Instr.successors]) fun H =>
          hn ▸ H.load hs h r
      case tmemLoad.refl ds => exact (ih _).advance ok c (by simp) ht hc (by simp [hp, Instr.successors]) fun H => H.kill hr ht hn
      all_goals exact (ih _).advance ok c (by simp) ht hc (by simp [hp, Instr.successors]) fun H =>
        ⟨fun h => by simp only [hr _ List.not_mem_nil, ht]; exact H.env h, fun h => by simp only [hn]; exact H.reads h⟩
    | land => exact ⟨rfl, ih⟩

/-- How a step changes a lane's turns. -/
theorem turned {s s' : State} {e : Event} (st : Step k s e s') (u : Nat) : (s'.lane u).turns = (s.lane u).turns ∨
    ∃ d, (s'.lane u).turns = (s.lane u).turns ++ [((s.lane u).pc, d)] ∧
      ∀ x a, k.code[(s.lane u).pc]? = some (.cast x (some a)) → u % 32 = 0 →
        (s.lane u).reg a = s.launch.air (u / 32) (s.lane u).casts := by
  have move : ∀ {t q}, (q.turns = (s.lane t).turns ∨ ∃ d, q.turns = (s.lane t).turns ++ [((s.lane t).pc, d)] ∧
      ∀ x a, k.code[(s.lane t).pc]? = some (.cast x (some a)) → t % 32 = 0 →
        (s.lane t).reg a = s.launch.air (t / 32) (s.lane t).casts) →
      (if u = t then q else s.lane u).turns = (s.lane u).turns ∨
      ∃ d, (if u = t then q else s.lane u).turns = (s.lane u).turns ++ [((s.lane u).pc, d)] ∧
        ∀ x a, k.code[(s.lane u).pc]? = some (.cast x (some a)) → u % 32 = 0 →
          (s.lane u).reg a = s.launch.air (u / 32) (s.lane u).casts := by
    intro t q h; split
    · rename_i e; exact e ▸ h
    · exact .inl rfl
  cases st with
  | loc _ c h =>
    refine move ?_
    cases h with
    | meet | steer => exact .inr ⟨_, rfl, fun _ _ c' => by rw [c] at c'; cases c'⟩
    | havoc h | fetch h | elect h => exact .inl h.2.2.2.2.2.2.1
    | _ => exact .inl rfl
  | rally _ c => exact move (.inr ⟨_, rfl, fun _ _ c' => by rw [c] at c'; cases c'⟩)
  | cast _ c air => exact move (.inr ⟨_, rfl, fun x a c' z => by rw [c] at c'; cases c'; have := air a rfl; rwa [if_pos z] at this⟩)
  | arrive _ _ h | expect _ _ h => exact move (.inl h.2.2.2.2.2.2.1)
  | act _ _ _ h => exact move (.inl h.2.2.2.2.2.2.1)
  | land => exact .inl rfl
  | _ => exact move (.inl rfl)

/-- The turns of a step that is no `bar.warp.sync`. -/
theorem unrallied {s s' : State} {e : Event} (st : Step k s e s') (ne : ∀ t n, e ≠ .step t (.rally n)) (u : Nat) :
    (s'.lane u).turns = (s.lane u).turns ∨
    ∃ y, (s'.lane u).turns = (s.lane u).turns ++ [y] ∧ k.code[y.1]? ≠ some .rally := by
  rcases turned st u with h | ⟨d, h, -⟩
  · exact .inl h
  by_cases c : k.code[(s.lane u).pc]? = some .rally
  · -- Then lane `u` did not move.
    left
    have off : ∀ {t q i}, k.code[(s.lane t).pc]? = some i → i ≠ .rally → (if u = t then q else s.lane u).turns = (s.lane u).turns := by
      intro t q i c' n
      rw [if_neg]; rintro rfl; rw [c] at c'; exact n (Option.some.inj c').symm
    cases st with
    | rally => exact absurd rfl (ne _ _)
    | land => rfl
    | loc _ c' h' => exact off c' (by rintro rfl; cases h')
    | act _ c' h' => exact off c' (by intro e; rw [e] at h'; simp [Instr.act] at h')
    | sync _ c' | cast _ c' | disperse _ c' | init _ c' | pass _ c' | arrive _ c' | expect _ c' => exact off c' (by simp)
  · exact .inr ⟨_, h, c⟩

theorem shares_even {pc x r i : Nat} {f : Fact} (h : S.shares k pc = true) (c : k.code[pc]? = some (.cast x (some r)))
    (at_ : S.fact i pc = some f) : ∃ e, f.env.lookup r = some e ∧ e.even k.threads = true := by
  unfold shares at h
  simp only [c, List.all_eq_true, List.mem_range] at h
  have lt : i < S.size := by
    apply Decidable.byContradiction; intro n
    unfold fact at at_; rw [Array.getElem?_eq_none (by omega)] at at_; cases at_
  have h := h i lt
  rw [at_] at h
  exact of_any h

/-- What lane 0 of a warp broadcast is what the script says of its register. -/
theorem sent (ok : S.ok k steady = true) (hs : steady = true → l.steady = true) {decode F} {s : Program × State} {tr}
    (reach : Verified.Reach (semantics decode F) k l s tr) {w : Nat} (hw : 32 * w < k.threads) {h : List Turn} {pc x r : Nat} {b : Bool} :
    (pc, b) :: h <:+ (s.2.lane (32 * w)).turns.reverse → k.code[pc]? = some (.cast x (some r)) → S.shares k pc = true →
      S.value l w (S.past k l w h) h pc r = l.air w (casts k h) := by
  induction reach with
  | init h0 =>
    obtain ⟨q, h0, rfl⟩ := h0
    intro sf; dsimp only at sf; rw [(h0 _).2.2.2.2.2.1] at sf; simp at sf
  | @step s tr e s' reach st ih =>
    obtain ⟨eq, la, all⟩ := follows ok hs reach
    intro sf c sh
    have st := st.2
    rw [eq] at st
    rcases turned st (32 * w) with e | ⟨d, e, air⟩
    · rw [e] at sf; exact ih sf c sh
    · rw [e, List.reverse_append] at sf
      rcases List.suffix_cons_iff.mp sf with e | sf
      · obtain ⟨e1, rfl⟩ := List.cons.inj e
        obtain ⟨rfl, -⟩ := Prod.mk.inj e1
        obtain ⟨-, cs, f, hf, H⟩ := all (32 * w)
        obtain ⟨e, he, ev⟩ := shares_even sh c hf
        have v := value_eq H hf he (Sym.eval_even hw ev)
        have a := air x r c (by omega)
        rw [show 32 * w / 32 = w by omega] at v a
        exact v.trans (a.trans (by rw [la, cs]; rfl))
      · exact ih sf c sh

/-- So every lane receives what it has. -/
theorem shared (ok : S.ok k steady = true) (hs : steady = true → l.steady = true) {decode F} {s : Program × State} {tr}
    (reach : Verified.Reach (semantics decode F) k l s tr) {t} (ht : t < k.threads) {x r : Nat}
    (c : k.code[(s.2.lane t).pc]? = some (.cast x (some r))) (sh : S.shares k (s.2.lane t).pc = true)
    (air : if t % 32 = 0 then (s.2.lane t).reg r = l.air (t / 32) (s.2.lane t).casts
      else (s.2.lane t).casts < (s.2.lane (32 * (t / 32))).casts) :
    (s.2.lane t).reg r = l.air (t / 32) (s.2.lane t).casts := by
  split at air
  · exact air
  obtain ⟨-, -, all⟩ := follows ok hs reach
  obtain ⟨p, cs, f, hf, H⟩ := all t
  obtain ⟨p0, cs0, -⟩ := all (32 * (t / 32))
  have z : 32 * (t / 32) / 32 = t / 32 := by omega
  rw [z] at p0
  have grow : ∀ {g h : List Turn}, g <:+ h → casts k g ≤ casts k h := by
    intro g h s
    induction h with
    | nil => rw [List.suffix_nil.mp s]; exact Nat.le_refl _
    | cons y h ih =>
      rcases List.suffix_cons_iff.mp s with e | s
      · rw [e]; exact Nat.le_refl _
      · refine Nat.le_trans (ih s) ?_
        obtain ⟨pc, _⟩ := y
        simp only [casts]; split <;> omega
  have st := ok_step ok hf
  simp only [step, c] at st
  have st := ite_ok st
  simp only [Bool.and_eq_true, decide_eq_true_eq] at st
  rcases p.comparable p0 with s' | s'
  · rcases suffix_cases s' with e | ⟨y, s'⟩
    · rw [cs, cs0, e] at air; omega
    · obtain ⟨pc, n, rfl⟩ := p0.after s'
      rw [st.1] at n; cases n
      have v := sent ok hs reach (by omega) s' c sh
      obtain ⟨e, he, ev⟩ := shares_even sh c hf
      rw [value_eq H hf he (Sym.eval_even ht ev)] at v
      rw [v, cs]
  · have := grow s'; omega

theorem locked (ok : S.ok k steady = true) (hs : steady = true → l.steady = true) {decode F} {s : Program × State} {tr}
    (reach : Verified.Reach (semantics decode F) k l s tr) {t u : Nat} (w : t / 32 = u / 32) :
    (s.2.lane t).turns <+: (s.2.lane u).turns ∨ (s.2.lane u).turns <+: (s.2.lane t).turns := by
  obtain ⟨-, -, all⟩ := follows ok hs reach
  exact ((w ▸ (all t).path).comparable (all u).path).imp List.reverse_suffix.mp List.reverse_suffix.mp

/-- At a turn, and at the return, the lanes of a warp agree. So `Script.ok` rules out the faults that compare turns. -/
theorem sound (ok : S.ok k steady = true) (hs : steady = true → l.steady = true)
    {decode F} {s : Program × State} {tr} (reach : Verified.Reach (semantics decode F) k l s tr) {t} (ht : t < k.threads) :
    match k.code[(s.2.lane t).pc]? with
    | some .ret => ∀ u < k.threads, u / 32 = t / 32 → (s.2.lane u).turns <+: (s.2.lane t).turns
    | some .meet | some (.cast ..) | some .rally => ¬ Astray k s.2 t ((s.2.lane t).turns ++ [((s.2.lane t).pc, true)])
    | some (.steer p _ _) => ¬ Astray k s.2 t ((s.2.lane t).turns ++ [((s.2.lane t).pc, decide ((s.2.lane t).reg p ≠ 0))])
    | _ => True := by
  obtain ⟨-, -, all⟩ := follows ok hs reach
  -- What a lane at a return, or at a turn, knows of the script.
  have ret : ∀ u, k.code[(s.2.lane u).pc]? = some .ret → S.next (index (s.2.lane u).turns.reverse) = some none := by
    intro u c
    obtain ⟨-, -, f, hf, -⟩ := all u
    have st := ok_step ok hf
    simp only [step, c] at st
    exact ite_ok st
  have turn : ∀ q', S.Follows k l t q' → q'.turns = (s.2.lane t).turns ++ [((s.2.lane t).pc, q'.turns.getLast?.elim true (·.2))] →
      ¬ Astray k s.2 t q'.turns := by
    intro q' F e ⟨u, _, w, no, or⟩
    have p := F.path; have pu := w ▸ (all u).path
    have s' : (s.2.lane u).turns <+: (s.2.lane t).turns := by
      rcases p.comparable pu with s | s
      · exact absurd (List.reverse_suffix.mp s) no
      · rcases suffix_cases s with e' | ⟨y, s⟩
        · exact absurd (List.reverse_inj.mp e' ▸ List.prefix_rfl) no
        · rw [e, List.reverse_append] at s
          exact List.reverse_suffix.mp ((List.suffix_cons_iff.mp s).elim (fun e => (List.cons.inj e).2 ▸ List.suffix_rfl)
            fun s => (List.suffix_cons ..).trans s)
    refine or.elim (· s') fun c => ?_
    have n := ret u c
    rcases suffix_cases ((List.reverse_suffix.mpr s').trans (by rw [e, List.reverse_append]; exact List.suffix_cons ..) :
      (s.2.lane u).turns.reverse <:+ q'.turns.reverse) with e' | ⟨y, s⟩
    · exact no (List.reverse_inj.mp e' ▸ List.prefix_rfl)
    · obtain ⟨_, n', -⟩ := p.after s
      rw [n] at n'; cases n'
  split
  · rename_i c
    intro u _ w
    rcases (w ▸ (all u).path).comparable (all t).path with s | s
    · exact List.reverse_suffix.mp s
    · rcases suffix_cases s with e | ⟨y, s⟩
      · rw [List.reverse_inj.mp e]; exact List.prefix_rfl
      · obtain ⟨_, n, -⟩ := (all u).path.after s
        rw [ret t c] at n; cases n
  · rename_i c; exact turn _ ((all t).turn ht ok c rfl) (by simp [Lane.turn])
  · rename_i c; exact turn _ ((all t).turn ht ok c rfl) (by simp [Lane.cast])
  · rename_i c; exact turn _ ((all t).turn ht ok c rfl) (by simp [Lane.turn])
  · rename_i c; exact turn _ ((all t).turn ht ok c rfl) (by simp [Lane.turn])
  · trivial

end Script
end Warpdrive.Tier2
