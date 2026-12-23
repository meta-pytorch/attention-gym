import Warpdrive.Tier2.Trace

/-! # Tier 1 steps behind the ghost steps of `Plan` -/
namespace Warpdrive.Tier2
open FencePolicy (Side)
open Cert (Stmt Op View Effect upd)

inductive Taus : List Stmt → List Stmt → Prop where
  | refl {a} : Taus a a
  | step {a b c} : Cert.Local a none b → Taus b c → Taus a c

theorem or_some {α} {a b : Option α} {x : α} (h : a.or b = some x) : a = some x ∨ b = some x := by
  cases a
  · exact .inr h
  · exact .inl h

theorem Taus.trans {a b c} (h : Taus a b) (h' : Taus b c) : Taus a c := by
  induction h with
  | refl => exact h'
  | step l _ ih => exact .step l (ih h')

/-- A part that skips can be left without an operation. -/
theorem skips_sound {s : Stmt} (h : s.skips = true) : ∀ k, Taus (s :: k) k := by
  induction s with
  | skip => exact fun k => .step .skip .refl
  | op => cases h
  | seq a b iha ihb =>
    simp only [Stmt.skips, Bool.and_eq_true] at h
    exact fun k => .step .seq ((iha h.1 _).trans (ihb h.2 _))
  | loop => exact fun k => .step .exit .refl
  | branch a b iha ihb =>
    simp only [Stmt.skips, Bool.or_eq_true] at h
    exact fun k => h.elim (fun h => .step .left (iha h k)) fun h => .step .right (ihb h k)

theorem past_sound {o : Op} {s : Stmt} : ∀ {k k'}, s.past o k = some k' → ∃ k0, Taus (s :: k) k0 ∧ Cert.Local k0 (some o) k' := by
  induction s with
  | skip => intro k k' h; cases h
  | op p =>
    intro k k' h
    rw [Stmt.past] at h; split at h
    · cases h; subst p; exact ⟨_, .refl, .op⟩
    · cases h
  | seq a b iha ihb =>
    intro k k' h
    rw [Stmt.past] at h
    rcases or_some h with h | h
    · obtain ⟨k0, x, y⟩ := iha h; exact ⟨k0, .step .seq x, y⟩
    · split at h
      · obtain ⟨k0, x, y⟩ := ihb h; exact ⟨k0, .step .seq ((skips_sound ‹_› _).trans x), y⟩
      · cases h
  | loop b ih =>
    intro k k' h
    obtain ⟨k0, x, y⟩ := ih h; exact ⟨k0, .step .iter x, y⟩
  | branch a b iha ihb =>
    intro k k' h
    rcases or_some h with h | h
    · obtain ⟨k0, x, y⟩ := iha h; exact ⟨k0, .step .left x, y⟩
    · obtain ⟨k0, x, y⟩ := ihb h; exact ⟨k0, .step .right x, y⟩

theorem seek_sound {o : Op} : ∀ {ks k'}, seek o ks = some k' → ∃ k0, Taus ks k0 ∧ Cert.Local k0 (some o) k'
  | [], _, h => by cases h
  | s :: k, k', h => by
    rw [seek] at h
    rcases or_some h with h | h
    · exact past_sound h
    · split at h
      · obtain ⟨k0, x, y⟩ := seek_sound h; exact ⟨k0, (skips_sound ‹_› _).trans x, y⟩
      · cases h

theorem taus_reach {V : View} {p : Cert.Part} : ∀ {ks k0 : List Stmt}, Taus ks k0 →
    ∀ {cs : Cert.State}, Cert.Reach V cs → cs.cont p = ks →
    Cert.Reach V (cs.goto p k0) := by
  intro ks k0 h
  induction h with
  | refl =>
    intro cs r e
    have : cs.goto p (cs.cont p) = cs := by
      unfold Cert.State.goto; congr; funext q; split
      · rename_i h; rw [h]
      · rfl
    rw [← e, this]; exact r
  | @step a b c l _ ih =>
    intro cs r e
    have := ih (cs := cs.goto p b) (r.step (.tau (e ▸ l))) (by simp [Cert.State.goto])
    have q : (cs.goto p b).goto p c = cs.goto p c := by
      unfold Cert.State.goto; congr; funext q; split <;> simp [*]
    rw [← q]; exact this

/-- One operation of the Tier 1 lane `p`, logged as `a` on epoch `n`. -/
structure Did (cs cs' : Cert.State) (p : Cert.Part) (k : List Stmt) (a : Cert.Act) (n : Nat) : Prop where
  cont : cs'.cont = fun q => if q = p then k else cs.cont q
  tr : cs'.tr = ⟨cs.tr.length, p, a, n⟩ :: cs.tr

variable {V : View} {cs : Cert.State} {p : Cert.Part} {k : List Stmt} {s : Side} {n : Nat}

theorem did (o : Op) (r : Cert.Reach V cs) (h : seek o (cs.cont p) = some k) :
    ∃ c0 : Cert.State, Cert.Reach V c0 ∧ Cert.Local (c0.cont p) (some o) k ∧ c0.taken = cs.taken ∧ c0.held = cs.held ∧
    c0.tr = cs.tr ∧
      ∀ k, (c0.goto p k).cont = fun q => if q = p then k else cs.cont q := by
  obtain ⟨k0, a, b⟩ := seek_sound h
  refine ⟨cs.goto p k0, taus_reach a r rfl, by simpa [Cert.State.goto] using b, rfl, rfl, rfl, fun k => ?_⟩
  unfold Cert.State.goto; funext q; dsimp only; split <;> rfl

theorem do_take (r : Cert.Reach V cs) (h : seek (.take s) (cs.cont p) = some k) {seat : Cert.Seat}
    (m : seat ∈ V.chan.seats s) (e : seat.role = p.role) (e1 : seat.first = 0) (e2 : seat.stride = 1) (tk : cs.taken s p = n)
    (g : Cert.Grant V cs.tr s p n) :
    ∃ cs', Cert.Reach V cs' ∧ Did cs cs' p k (.take s) n ∧ cs'.taken = upd cs.taken s p (n + 1) ∧
      cs'.held = upd cs.held s p (cs.held s p ++ [n]) := by
  obtain ⟨c0, r0, l0, t0, h0, tr0, ct⟩ := did _ r h
  have eq : seat.first + seat.stride * c0.taken s p = n := by rw [t0, e1, e2, tk]; omega
  refine ⟨_, r0.step (.take l0 m e (by rw [eq, tr0]; exact g)), ⟨ct k, ?_⟩, ?_, ?_⟩
  · simp [Cert.State.log, Cert.State.goto, tr0, eq]
  · simp [t0, tk]
  · simp [h0, eq]

theorem do_close (r : Cert.Reach V cs) (h : seek (.close s 0) (cs.cont p) = some k) (hd : cs.held s p = [n]) :
    ∃ cs', Cert.Reach V cs' ∧ Did cs cs' p k (.close s) n ∧ cs'.taken = cs.taken ∧ cs'.held = upd cs.held s p [] := by
  obtain ⟨c0, r0, l0, t0, h0, tr0, ct⟩ := did _ r h
  refine ⟨_, r0.step (.close (n := n) l0 (by rw [h0, hd]; rfl)), ⟨ct k, ?_⟩, ?_, ?_⟩
  · simp [Cert.State.log, Cert.State.goto, tr0]
  · exact t0
  · simp [h0, hd]

theorem do_use (r : Cert.Reach V cs) {e : Effect} (h : seek (.use s 0 e) (cs.cont p) = some k) (hd : cs.held s p = [n]) :
    ∃ cs', Cert.Reach V cs' ∧ Did cs cs' p k (.use s e) n ∧ cs'.taken = cs.taken ∧ cs'.held = cs.held := by
  obtain ⟨c0, r0, l0, t0, h0, tr0, ct⟩ := did _ r h
  refine ⟨_, r0.step (.use (n := n) l0 (by rw [h0, hd]; rfl)), ⟨ct k, ?_⟩, t0, h0⟩
  simp [Cert.State.log, Cert.State.goto, tr0]

theorem do_fence (r : Cert.Reach V cs) {f : Cert.Fence} (h : seek (.fence f) (cs.cont p) = some k) :
    ∃ cs', Cert.Reach V cs' ∧ Did cs cs' p k (.fence f) 0 ∧ cs'.taken = cs.taken ∧ cs'.held = cs.held := by
  obtain ⟨c0, r0, l0, t0, h0, tr0, ct⟩ := did _ r h
  refine ⟨_, r0.step (.fence l0), ⟨ct k, ?_⟩, t0, h0⟩
  simp [Cert.State.log, Cert.State.goto, tr0]

/-! ## The cursor -/

/-- `a` stands for `n` epochs: exactly below two laps, then modulo two laps. -/
def Near (d a n : Nat) : Prop := (a = n ∧ a < 4 * d) ∨ (2 * d ≤ a ∧ 2 * d ≤ n ∧ a < 4 * d ∧ ∃ q, n = a + 2 * d * q)

theorem Near.mod {d a n : Nat} (h : Near d a n) : a % d = n % d ∧ (0 < d → a / d % 2 = n / d % 2) := by
  rcases h with ⟨rfl, -⟩ | ⟨-, -, -, q, rfl⟩
  · exact ⟨rfl, fun _ => rfl⟩
  · have e : a + 2 * d * q = a + d * (2 * q) := by rw [Nat.mul_comm 2 d, Nat.mul_assoc]
    rw [e]
    exact ⟨by rw [Nat.add_mul_mod_self_left], fun p => by rw [Nat.add_mul_div_left _ _ p]; omega⟩

theorem Near.next {C : Plan} {a n : Nat} (pos : 0 < C.depth) (h : Near C.depth a n) : Near C.depth (C.next a) (n + 1) := by
  unfold Plan.next
  have step : ∀ q, n = a + 2 * C.depth * q → 2 * C.depth ≤ a → 2 * C.depth ≤ n → a < 4 * C.depth →
      Near C.depth (if a + 1 < 4 * C.depth then a + 1 else a + 1 - 2 * C.depth) (n + 1) := by
    intro q e h1 h2 h3
    split
    · exact .inr ⟨by omega, by omega, by omega, q, by omega⟩
    · refine .inr ⟨by omega, by omega, by omega, q + 1, ?_⟩
      rw [Nat.mul_add]; omega
  rcases h with ⟨rfl, l⟩ | ⟨h1, h2, h3, q, e⟩
  · by_cases lt : a + 1 < 4 * C.depth
    · rw [if_pos lt]; exact .inl ⟨rfl, lt⟩
    · exact step 0 (by simp) (by omega) (by omega) l
  · exact step q e h1 h2 h3

/-! ## Barrier words -/

variable {C : Plan} {l : Launch} {T : Nat}

theorem Plan.Fit.word_inj (F : C.Fit l T) {s s' : Side} {i i' : Nat} (h : i < C.depth) (h' : i' < C.depth)
    (e : C.word s i = C.word s' i') : s = s' ∧ i = i' := by
  have := F.apart
  cases s <;> cases s' <;> simp only [Plan.word] at e <;> first | exact ⟨rfl, by omega⟩ | (exfalso; omega)

theorem mem_words {C : Plan} {w : Nat} : w ∈ C.words ↔ ∃ s, ∃ i < C.depth, w = C.word s i := by
  unfold Plan.words
  simp only [List.mem_append, List.mem_map, List.mem_range]
  constructor
  · rintro (⟨i, h, rfl⟩ | ⟨i, h, rfl⟩)
    · exact ⟨_, i, h, rfl⟩
    · exact ⟨_, i, h, rfl⟩
  · rintro ⟨s, i, h, rfl⟩
    cases s
    · exact .inl ⟨i, h, rfl⟩
    · exact .inr ⟨i, h, rfl⟩

theorem not_free {C : Plan} {s : Side} {i : Nat} (h : i < C.depth) : C.free (C.word s i) = false := by
  have m : C.word s i ∈ C.words := mem_words.mpr ⟨s, i, h, rfl⟩
  cases e : C.free (C.word s i)
  · rfl
  · unfold Plan.free at e; rw [List.all_eq_true] at e; have := e _ m
    simp only [Bool.or_eq_true, decide_eq_true_eq] at this; omega

theorem free_misses {C : Plan} {w : Nat} (h : C.free w = true) : ¬ C.profile.cover.hits w := by
  rintro ⟨o, m, a, b⟩
  unfold Plan.free at h; rw [List.all_eq_true] at h
  have := h o m
  simp only [Bool.or_eq_true, decide_eq_true_eq] at this
  omega

end Warpdrive.Tier2
