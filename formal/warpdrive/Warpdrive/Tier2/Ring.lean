import Warpdrive.Tier2.Check

/-! # Why a passing wait observed what it awaits

The counting argument behind `Cert.Grant`, on barrier words alone: joined crews of any size, any depth,
and signals that arrive late. `Good` is inductive under each barrier operation of the machine, and
`Good.passes` reads the grant off a parity test. No PTX here. -/
namespace Warpdrive.Tier2
open FencePolicy (Mech Side)

/-- Epochs below `k` that use stage `i` of `d`. -/
def laps (d k i : Nat) : Nat := k / d + if i < k % d then 1 else 0

theorem laps_at {d k : Nat} : laps d k (k % d) = k / d := by simp [laps]

theorem laps_zero {d i : Nat} : laps d 0 i = 0 := by simp [laps]

theorem laps_succ {d k i : Nat} (pos : 0 < d) (h : i < d) : laps d (k + 1) i = laps d k i + if k % d = i then 1 else 0 := by
  have r := Nat.mod_lt k pos
  have e := Nat.div_add_mod k d
  unfold laps
  by_cases w : k % d + 1 = d
  · have e' : k + 1 = d * (k / d + 1) := by rw [Nat.mul_add]; omega
    rw [e', Nat.mul_div_cancel_left _ pos, Nat.mul_mod_right]
    split <;> split <;> split <;> omega
  · have e' : k + 1 = (k % d + 1) + d * (k / d) := by omega
    have a : (k + 1) / d = k / d := by
      rw [e', Nat.add_mul_div_left _ _ pos, Nat.div_eq_of_lt (by omega)]; omega
    have b : (k + 1) % d = k % d + 1 := by
      rw [e', Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt (by omega)]
    rw [a, b]
    split <;> split <;> split <;> omega

theorem laps_mono {d i a b : Nat} (pos : 0 < d) (h : i < d) (le : a ≤ b) : laps d a i ≤ laps d b i := by
  induction le with
  | refl => exact Nat.le_refl _
  | step _ ih => rw [laps_succ pos h]; exact Nat.le_trans ih (Nat.le_add_right ..)

/-- A producer's wait awaits the return one lap earlier. -/
def ahead : Side → Nat
  | .producer => 1
  | .consumer => 0

theorem ahead_flip (s : Side) : ahead s + ahead s.flip = 1 := by cases s <;> rfl
theorem flip_flip (s : Side) : s.flip.flip = s := by cases s <;> rfl

structure Shape where
  depth : Nat
  crew : Side → List Nat
  mech : Side → Mech
  /-- The lane that signals for a lane: itself, or its warp's elected one. -/
  head : Side → Nat → Nat

structure Ring where
  /-- Epochs each lane took and closed. -/
  taken : Side → Nat → Nat
  shut : Side → Nat → Nat
  /-- Epochs its head has signaled for it. -/
  sent : Side → Nat → Nat
  /-- Signals of a lane that reached a stage's barrier. -/
  done : Side → Nat → Nat → Nat
  word : Side → Nat → Word
  /-- Signals under way to a barrier: the bytes of a copy, or 0 for a commit. -/
  fly : Side → Nat → List Nat
  /-- Once the TMA lane armed its stage, the bytes it still has to issue. -/
  rest : Option Nat

variable (S : Shape) (R : Ring)

def Slot (s : Side) (i : Nat) : Prop :=
  let w := R.word s i
  (∀ b ∈ S.crew s, w.phase ≤ R.done s i b ∧ R.done s i b ≤ w.phase + 1 ∧ R.done s i b ≤ laps S.depth (R.shut s b) i) ∧
  (∃ b ∈ S.crew s, R.done s i b = w.phase) ∧
  match S.mech s with
  | .cpasync => False  -- excluded by Plan.ok
  | .threads | .warps => w.debt = 0 ∧
      w.arrived = (S.crew s).countP (fun b => S.head s b == b && R.done s i b == w.phase + 1) ∧ R.fly s i = [] ∧
      ∀ b ∈ S.crew s, R.done s i b = laps S.depth (R.sent s b) i
  | .umma => w.debt = 0 ∧ w.arrived = 0 ∧ ((R.fly s i = [] ∧ ∀ b ∈ S.crew s, laps S.depth (R.shut s b) i = w.phase) ∨
      (R.fly s i = [0] ∧ ∀ b ∈ S.crew s, laps S.depth (R.shut s b) i = w.phase + 1))
  | .tma => (∀ x ∈ R.fly s i, 0 < x) ∧
      ((R.fly s i = [] ∧ w.arrived = 0 ∧ w.debt = 0 ∧ ∀ b ∈ S.crew s, laps S.depth (R.shut s b) i = w.phase ∧
          (R.rest = none ∨ R.shut s b % S.depth ≠ i)) ∨
       (w.arrived = 1 ∧ 0 < w.debt ∧ ∃ r, w.debt = r + (R.fly s i).sum ∧ ∀ b ∈ S.crew s,
          (R.rest = some r ∧ R.shut s b % S.depth = i ∧ laps S.depth (R.shut s b) i = w.phase) ∨
          (r = 0 ∧ laps S.depth (R.shut s b) i = w.phase + 1 ∧ (R.rest = none ∨ R.shut s b % S.depth ≠ i))))

structure Good : Prop where
  pos : 0 < S.depth
  nodup : ∀ s, (S.crew s).Nodup
  single : ∀ s, (S.mech s).manual = false → ∃ t, S.crew s = [t]
  heads : ∀ s, ∀ t ∈ S.crew s, S.head s t ∈ S.crew s ∧ S.head s (S.head s t) = S.head s t
  span : ∀ s, ∀ t ∈ S.crew s, R.taken s t = R.shut s t ∨ R.taken s t = R.shut s t + 1
  armed : ∀ r, R.rest = some r → 0 < r ∧ ∀ s, S.mech s = .tma → ∀ t ∈ S.crew s, R.taken s t = R.shut s t + 1
  lead : ∀ s, ∀ t ∈ S.crew s, ∀ b ∈ S.crew s.flip, ∀ i < S.depth,
    laps S.depth (R.taken s t) i ≤ R.done s.flip i b + ahead s
  sends : ∀ s, (S.mech s).manual = true → ∀ t ∈ S.crew s, R.sent s t ≤ R.shut s t ∧ R.sent s (S.head s t) = R.sent s t
  slot : ∀ s, ∀ i < S.depth, Slot S R s i

variable {S R}

theorem slot_manual {s i} (h : (S.mech s).manual = true) : Slot S R s i ↔
    (∀ b ∈ S.crew s, (R.word s i).phase ≤ R.done s i b ∧ R.done s i b ≤ (R.word s i).phase + 1 ∧
      R.done s i b ≤ laps S.depth (R.shut s b) i) ∧ (∃ b ∈ S.crew s, R.done s i b = (R.word s i).phase) ∧
    (R.word s i).debt = 0 ∧
    (R.word s i).arrived = (S.crew s).countP (fun b => S.head s b == b && R.done s i b == (R.word s i).phase + 1) ∧
    R.fly s i = [] ∧ ∀ b ∈ S.crew s, R.done s i b = laps S.depth (R.sent s b) i := by
  unfold Slot
  cases e : S.mech s <;> first | exact Iff.rfl | (rw [e] at h; cases h)

theorem Good.base (G : Good S R) {s i} (h : i < S.depth) :
    (∀ b ∈ S.crew s, (R.word s i).phase ≤ R.done s i b ∧ R.done s i b ≤ (R.word s i).phase + 1 ∧
      R.done s i b ≤ laps S.depth (R.shut s b) i) ∧ ∃ b ∈ S.crew s, R.done s i b = (R.word s i).phase :=
  ⟨(G.slot s i h).1, (G.slot s i h).2.1⟩

theorem Good.shut_le (G : Good S R) {s t i} (h : i < S.depth) (m : t ∈ S.crew s) :
    laps S.depth (R.shut s t) i ≤ laps S.depth (R.taken s t) i :=
  laps_mono G.pos h (by rcases G.span s t m with e | e <;> omega)

/-- **The grant.** A lane that holds nothing and waits for its next epoch `n` passes only once every lane of
the other side signaled the lap it awaits; the phase it observes is that lap's. -/
theorem Good.passes (G : Good S R) {s t n} (m : t ∈ S.crew s) (tk : R.taken s t = n) (sh : R.shut s t = n)
    (pass : (R.word s.flip (n % S.depth)).phase % 2 ≠ (n / S.depth + ahead s) % 2) :
    (R.word s.flip (n % S.depth)).phase + ahead s = n / S.depth + 1 ∧
    ∀ b ∈ S.crew s.flip, n / S.depth + 1 ≤ R.done s.flip (n % S.depth) b + ahead s := by
  have h : n % S.depth < S.depth := Nat.mod_lt _ G.pos
  obtain ⟨all, b, bm, be⟩ := G.base (s := s.flip) h
  have low := G.lead s t m b bm _ h
  rw [tk, laps_at] at low
  have up := G.lead s.flip b bm t (by rw [flip_flip]; exact m) _ h
  rw [flip_flip] at up
  have mine := ((G.base (s := s) h).1 t m).2.2
  rw [sh, laps_at] at mine
  have theirs := Nat.le_trans (all b bm).2.2 (G.shut_le h bm)
  have fl := ahead_flip s
  have a1 : ahead s ≤ 1 := by omega
  have e : (R.word s.flip (n % S.depth)).phase + ahead s = n / S.depth + 1 := by omega
  exact ⟨e, fun c cm => by have := (all c cm).1; omega⟩

/-- While a lane has epoch `n` and has not signaled it, that stage's barrier has completed exactly the laps before it. -/
theorem Good.holding (G : Good S R) {s t n} (m : t ∈ S.crew s) (tk : n + 1 ≤ R.taken s t)
    (mine : R.done s (n % S.depth) t ≤ n / S.depth) :
    (R.word s (n % S.depth)).phase = n / S.depth ∧ R.done s (n % S.depth) t = n / S.depth := by
  have h : n % S.depth < S.depth := Nat.mod_lt _ G.pos
  obtain ⟨all, b, bm, be⟩ := G.base (s := s) h
  obtain ⟨all', x, xm, -⟩ := G.base (s := s.flip) h
  have one := Nat.le_trans (laps_mono G.pos h tk) (G.lead s t m x xm _ h)
  rw [laps_succ G.pos h, laps_at, if_pos rfl] at one
  have two := G.lead s.flip x xm b (by rw [flip_flip]; exact bm) _ h
  rw [flip_flip] at two
  have three := Nat.le_trans (all' x xm).2.2 (G.shut_le h xm)
  have low := all t m
  have fl := ahead_flip s
  omega

theorem Good.held (G : Good S R) {s t} (m : t ∈ S.crew s) (tk : R.taken s t = R.shut s t + 1) :
    (R.word s (R.shut s t % S.depth)).phase = R.shut s t / S.depth ∧
    R.done s (R.shut s t % S.depth) t = R.shut s t / S.depth :=
  G.holding m (Nat.le_of_eq tk.symm) (by
    have := ((G.base (s := s) (i := R.shut s t % S.depth) (Nat.mod_lt _ G.pos)).1 t m).2.2; rwa [laps_at] at this)

/-! ## The barrier operations -/

def set2 {α} (f : Side → Nat → α) (s : Side) (t : Nat) (v : α) : Side → Nat → α :=
  fun s' t' => if s' = s ∧ t' = t then v else f s' t'

@[simp] theorem set2_self {α} {f : Side → Nat → α} {s t v} : set2 f s t v s t = v := by simp [set2]
theorem set2_other {α} {f : Side → Nat → α} {s t v s' t'} (h : ¬(s' = s ∧ t' = t)) : set2 f s t v s' t' = f s' t' := by
  simp [set2, h]

/-- Taking an epoch whose awaited signals are all in. -/
theorem Good.take (G : Good S R) {s t n} (m : t ∈ S.crew s) (tk : R.taken s t = n) (sh : R.shut s t = n)
    (grant : ∀ b ∈ S.crew s.flip, n / S.depth + 1 ≤ R.done s.flip (n % S.depth) b + ahead s) :
    Good S { R with taken := set2 R.taken s t (n + 1) } := by
  have none : S.mech s = .tma → R.rest = none := by
    intro h
    cases r : R.rest with
    | none => rfl
    | some r' => have := (G.armed r' r).2 s h t m; omega
  refine ⟨G.pos, G.nodup, G.single, G.heads, ?_, ?_, ?_, G.sends, G.slot⟩
  · intro s' t' m'
    by_cases e : s' = s ∧ t' = t
    · obtain ⟨rfl, rfl⟩ := e; simp [sh]
    · simpa only [set2_other e] using G.span s' t' m'
  · intro r h
    refine ⟨(G.armed r h).1, fun s' h' t' m' => ?_⟩
    by_cases e : s' = s ∧ t' = t
    · obtain ⟨rfl, rfl⟩ := e; simp [sh]
    · simpa only [set2_other e] using (G.armed r h).2 s' h' t' m'
  · intro s' t' m' b bm i h
    by_cases e : s' = s ∧ t' = t
    · obtain ⟨rfl, rfl⟩ := e
      simp only [set2_self]
      rw [laps_succ G.pos h]
      split
      · rename_i e; subst e; rw [laps_at]; exact grant b bm
      · rw [← tk]; exact G.lead s' t' m' b bm i h
    · simpa only [set2_other e] using G.lead s' t' m' b bm i h

/-- Whatever changes only one side's barriers and closes keeps the rest. -/
theorem Good.of_slot (G : Good S R) {s : Side} {shut sent : Side → Nat → Nat} {done : Side → Nat → Nat → Nat} {word fly} {rest}
    (sh : ∀ s', s' ≠ s → shut s' = R.shut s' ∧ sent s' = R.sent s' ∧ done s' = R.done s' ∧ word s' = R.word s' ∧ fly s' = R.fly s')
    (other : ∀ s', s' ≠ s → S.mech s' = .tma → rest = R.rest)
    (span : ∀ t ∈ S.crew s, R.taken s t = shut s t ∨ R.taken s t = shut s t + 1)
    (armed : ∀ r, rest = some r → 0 < r ∧ ∀ s, S.mech s = .tma → ∀ t ∈ S.crew s, R.taken s t = shut s t + 1)
    (up : ∀ i b, R.done s i b ≤ done s i b)
    (sends : (S.mech s).manual = true → ∀ t ∈ S.crew s, sent s t ≤ shut s t ∧ sent s (S.head s t) = sent s t)
    (slot : ∀ i < S.depth, Slot S ⟨R.taken, shut, sent, done, word, fly, rest⟩ s i) :
    Good S ⟨R.taken, shut, sent, done, word, fly, rest⟩ := by
  refine ⟨G.pos, G.nodup, G.single, G.heads, ?_, armed, ?_, ?_, ?_⟩
  · intro s' t m
    by_cases e : s' = s
    · subst e; exact span t m
    · simp only [(sh s' e).1]; exact G.span s' t m
  · intro s' t m b bm i h
    refine Nat.le_trans (G.lead s' t m b bm i h) (Nat.add_le_add_right ?_ _)
    by_cases e : s'.flip = s
    · subst e; exact up i b
    · simp only [(sh _ e).2.2.1]; exact Nat.le_refl _
  · intro s' h
    by_cases e : s' = s
    · subst e; exact sends h
    · simp only [(sh s' e).1, (sh s' e).2.1]; exact G.sends s' h
  · intro s' i h
    by_cases e : s' = s
    · subst e; exact slot i h
    · have g := G.slot s' i h
      obtain ⟨a, a', b, c, d⟩ := sh s' e
      unfold Slot at g ⊢
      simp only [a, a', b, c, d]
      revert g
      cases t : S.mech s' <;> try exact id
      rw [other s' e t]; exact id

theorem laps_other {d k i : Nat} (pos : 0 < d) (h : i < d) (n : i ≠ k % d) : laps d (k + 1) i = laps d k i := by
  rw [laps_succ pos h, if_neg (Ne.symm n)]; rfl

theorem laps_here {d k : Nat} (pos : 0 < d) : laps d (k + 1) (k % d) = k / d + 1 := by
  rw [laps_succ pos (Nat.mod_lt _ pos), laps_at, if_pos rfl]

theorem sum_append (a b : List Nat) : (a ++ b).sum = a.sum + b.sum := by
  induction a with
  | nil => simp
  | cons x a ih => simp [ih]; omega

theorem sum_perm {a b : List Nat} (h : a.Perm b) : a.sum = b.sum := by
  induction h with
  | nil => rfl
  | cons _ _ ih => simp [ih]
  | swap => simp; omega
  | trans _ _ a b => exact a.trans b

/-- A lane that signals by `mbarrier.arrive`, itself or through its warp's head, is done with the epoch it holds. -/
theorem Good.close (G : Good S R) {s t n} (man : (S.mech s).manual = true) (m : t ∈ S.crew s)
    (tk : R.taken s t = n + 1) (sh : R.shut s t = n) : Good S { R with shut := set2 R.shut s t (n + 1) } := by
  have le : ∀ b, R.shut s b ≤ set2 R.shut s t (n + 1) s b := by
    intro b
    by_cases e : b = t
    · subst e; rw [set2_self, sh]; exact Nat.le_succ _
    · rw [set2_other (by simp [e])]; exact Nat.le_refl _
  refine G.of_slot (s := s) (fun s' e => ⟨?_, rfl, rfl, rfl, rfl⟩) (fun _ _ _ => rfl) ?_ ?_ (fun _ _ => Nat.le_refl _)
    (fun h b bm => ⟨Nat.le_trans (G.sends s h b bm).1 (le b), (G.sends s h b bm).2⟩) ?_
  · funext x; exact set2_other (fun c => e c.1)
  · intro b bm
    by_cases e : b = t
    · subst e; simp [tk]
    · rw [set2_other (by simp [e])]; exact G.span s b bm
  · intro r hr
    refine ⟨(G.armed r hr).1, fun s' h' b bm => ?_⟩
    have : s' ≠ s := by rintro rfl; rw [h'] at man; cases man
    rw [set2_other (by simp [this])]; exact (G.armed r hr).2 s' h' b bm
  · intro i hi
    have g := G.slot s i hi
    rw [slot_manual man] at g ⊢
    exact ⟨fun b bm => ⟨(g.1 b bm).1, (g.1 b bm).2.1, Nat.le_trans (g.1 b bm).2.2 (laps_mono G.pos hi (le b))⟩, g.2⟩

theorem countP_le {α} {p q : α → Bool} : ∀ L : List α, L.countP (fun b => p b && q b) ≤ L.countP p
  | [] => Nat.le_refl _
  | a :: L => by
    have := countP_le (p := p) (q := q) L
    rw [List.countP_cons, List.countP_cons]; cases p a <;> cases q a <;> simp <;> omega

theorem countP_full {α} {p q : α → Bool} : ∀ {L : List α}, L.countP (fun b => p b && q b) = L.countP p →
    ∀ b ∈ L, p b = true → q b = true
  | a :: L, h, b, m, pb => by
    have le := countP_le (p := p) (q := q) L
    rw [List.countP_cons, List.countP_cons] at h
    rcases List.mem_cons.mp m with rfl | m
    · cases qb : q b
      · simp only [pb, qb, Bool.and_false, Bool.false_eq_true, if_false, if_true] at h; omega
      · rfl
    · refine countP_full (L := L) ?_ b m pb
      cases q' : p a <;> cases q'' : q a <;> simp [q', q''] at h <;> omega

/-- The head `t` signals epoch `n` for its lanes, once they are all done with it. -/
theorem Good.send (G : Good S R) {s t n} (man : (S.mech s).manual = true) (m : t ∈ S.crew s) (hd : S.head s t = t)
    (sn : R.sent s t = n) (tk : n + 1 ≤ R.taken s t) (all : ∀ b ∈ S.crew s, S.head s b = t → n + 1 ≤ R.shut s b)
    (cnt : (R.word s (n % S.depth)).count = (S.crew s).countP fun b => S.head s b == b) :
    ∃ done, Good S { R with
      sent := fun s' b => if s' = s ∧ S.head s b = t then n + 1 else R.sent s' b
      done, word := set2 R.word s (n % S.depth) ((R.word s (n % S.depth)).arrive 1) } := by
  have h : n % S.depth < S.depth := Nat.mod_lt _ G.pos
  have sl := G.slot s _ h
  rw [slot_manual man] at sl
  obtain ⟨low, _, debt, arr, fl, eq⟩ := sl
  have snt : ∀ b ∈ S.crew s, S.head s b = t → R.sent s b = n := fun b bm e => by
    have := (G.sends s man b bm).2; rw [e, sn] at this; exact this.symm
  have old : ∀ b ∈ S.crew s, S.head s b = t → R.done s (n % S.depth) b = n / S.depth := fun b bm e => by
    rw [eq b bm, snt b bm e, laps_at]
  have ph := (G.holding m tk (Nat.le_of_eq (old t m hd))).1
  let done : Side → Nat → Nat → Nat := fun s' i b =>
    if s' = s ∧ i = n % S.depth ∧ S.head s b = t ∧ b ∈ S.crew s then n / S.depth + 1 else R.done s' i b
  have d1 : ∀ b ∈ S.crew s, S.head s b = t → done s (n % S.depth) b = n / S.depth + 1 := fun b bm e => by simp [done, e, bm]
  have d2 : ∀ b, S.head s b ≠ t → done s (n % S.depth) b = R.done s (n % S.depth) b := fun b e => by simp [done, e]
  refine ⟨done, G.of_slot (s := s) (fun s' e => ⟨rfl, ?_, ?_, ?_, rfl⟩) (fun _ _ _ => rfl) (G.span s) G.armed ?_ ?_ ?_⟩
  · funext x; simp [e]
  · funext i b; simp [done, e]
  · funext x; exact set2_other (fun c => e c.1)
  · intro i b
    simp only [done]; split
    · rename_i c; obtain ⟨-, rfl, e, bm⟩ := c; rw [old b bm e]; exact Nat.le_succ _
    · exact Nat.le_refl _
  · intro _ b bm
    have hh := G.heads s b bm
    simp only [eq_self, true_and, hh.2]
    split
    · rename_i e; exact ⟨all b bm e, rfl⟩
    · exact G.sends s man b bm
  · intro i hi
    rw [slot_manual man]
    by_cases ei : i = n % S.depth
    · subst ei
      have eq' : ∀ b ∈ S.crew s, done s (n % S.depth) b =
          laps S.depth (if True ∧ S.head s b = t then n + 1 else R.sent s b) (n % S.depth) := by
        intro b bm
        by_cases e : S.head s b = t
        · rw [d1 b bm e, if_pos ⟨trivial, e⟩, laps_here G.pos]
        · rw [d2 b e, if_neg (fun c => e c.2)]; exact eq b bm
      have cp : (S.crew s).countP (fun b => S.head s b == b && done s (n % S.depth) b == n / S.depth + 1) =
          (S.crew s).countP (fun b => S.head s b == b && R.done s (n % S.depth) b == n / S.depth + 1) + 1 := by
        have nd := G.nodup s
        have dt := d1 t m hd
        have ot := old t m hd
        have dn : ∀ b, b ≠ t → (S.head s b == b && done s (n % S.depth) b == n / S.depth + 1) =
            (S.head s b == b && R.done s (n % S.depth) b == n / S.depth + 1) := by
          intro b ne
          by_cases e : S.head s b = b
          · rw [d2 b (by rw [e]; exact ne)]
          · rw [beq_eq_false_iff_ne.mpr e]; rfl
        clear all arr eq eq' cnt low old snt d1 d2
        generalize S.crew s = L at m nd
        induction L with
        | nil => cases m
        | cons a L ih =>
          rw [List.nodup_cons] at nd
          rw [List.countP_cons, List.countP_cons]
          by_cases e : a = t
          · subst e
            have : L.countP (fun b => S.head s b == b && done s (n % S.depth) b == n / S.depth + 1) =
                L.countP (fun b => S.head s b == b && R.done s (n % S.depth) b == n / S.depth + 1) :=
              List.countP_congr fun b bm => by rw [dn b (by rintro rfl; exact nd.1 bm)]
            rw [this, dt, ot, hd]; simp
          · have := ih (by rcases List.mem_cons.mp m with r | r; exact absurd r.symm e; exact r) nd.2
            rw [this, dn a e]; omega
      rw [ph] at arr low
      have near : ∀ b ∈ S.crew s, n / S.depth ≤ done s (n % S.depth) b ∧ done s (n % S.depth) b ≤ n / S.depth + 1 := by
        intro b bm
        by_cases e : S.head s b = t
        · rw [d1 b bm e]; omega
        · rw [d2 b e]; exact ⟨(low b bm).1, (low b bm).2.1⟩
      have top : ∀ b ∈ S.crew s, done s (n % S.depth) b ≤ laps S.depth (R.shut s b) (n % S.depth) := by
        intro b bm
        by_cases e : S.head s b = t
        · rw [d1 b bm e, ← laps_here G.pos]; exact laps_mono G.pos h (all b bm e)
        · rw [d2 b e]; exact (low b bm).2.2
      simp only [set2_self, fl]
      by_cases full : (S.crew s).countP (fun b => S.head s b == b && done s (n % S.depth) b == n / S.depth + 1) =
          (S.crew s).countP fun b => S.head s b == b
      · have every : ∀ b ∈ S.crew s, done s (n % S.depth) b = n / S.depth + 1 := by
          intro b bm
          have hh := G.heads s b bm
          have := countP_full full _ hh.1 (by simp [hh.2])
          rw [beq_iff_eq, eq' _ hh.1, hh.2] at this
          rw [eq' b bm, ← this]
          by_cases e : S.head s b = t
          · simp [e]
          · simp only [e, and_false, if_false]; rw [(G.sends s man b bm).2]
        have w : (R.word s (n % S.depth)).arrive 1 = { R.word s (n % S.depth) with phase := n / S.depth + 1, arrived := 0 } := by
          simp only [Word.arrive, Word.settle]
          rw [if_pos ⟨by rw [arr, cnt, ← full, cp], debt⟩, ph]
        rw [w]
        refine ⟨fun b bm => ⟨?_, ?_, top b bm⟩, ⟨t, m, d1 t m hd⟩, debt, ?_, trivial, eq'⟩
        · rw [every b bm]; exact Nat.le_refl _
        · rw [every b bm]; exact Nat.le_succ _
        · symm; rw [List.countP_eq_zero]; intro b bm; simp [every b bm]
      · have w : (R.word s (n % S.depth)).arrive 1 = { R.word s (n % S.depth) with
            arrived := (S.crew s).countP (fun b => S.head s b == b && done s (n % S.depth) b == n / S.depth + 1) } := by
          simp only [Word.arrive, Word.settle]
          rw [if_neg (by rintro ⟨a, -⟩; apply full; rw [cp, ← arr, a, cnt]), cp, arr]
        rw [w]
        refine ⟨fun b bm => ⟨?_, ?_, top b bm⟩, ?_, debt, by simp only [ph], trivial, eq'⟩
        · simp only [ph]; exact (near b bm).1
        · simp only [ph]; exact (near b bm).2
        · simp only [ph]
          apply Classical.byContradiction; intro no
          apply full; refine List.countP_congr fun b bm => ?_
          have := near b bm
          have : done s (n % S.depth) b ≠ n / S.depth := fun e => no ⟨b, bm, e⟩
          have : done s (n % S.depth) b = n / S.depth + 1 := by omega
          simp [this]
    · have g := G.slot s i hi
      rw [slot_manual man] at g
      have e1 : ∀ b ∈ S.crew s, laps S.depth (if True ∧ S.head s b = t then n + 1 else R.sent s b) i =
          laps S.depth (R.sent s b) i := by
        intro b bm
        by_cases e : S.head s b = t
        · rw [if_pos ⟨trivial, e⟩, laps_other G.pos hi ei, snt b bm e]
        · rw [if_neg (fun c => e c.2)]
      have e2 : ∀ b, done s i b = R.done s i b := fun b => by simp [done, ei]
      simp only [e2, set2_other (f := R.word) (s := s) (t := n % S.depth) (s' := s) (t' := i) (by simp [ei])]
      exact ⟨g.1, g.2.1, g.2.2.1, g.2.2.2.1, g.2.2.2.2.1, fun b bm => by rw [e1 b bm]; exact g.2.2.2.2.2 b bm⟩

/-- The TMA lane arms the barrier of the epoch it holds. -/
theorem Good.expect (G : Good S R) {s t n r} (mech : S.mech s = .tma) (only : ∀ s', S.mech s' = .tma → s' = s)
    (crew : S.crew s = [t]) (tk : R.taken s t = n + 1) (sh : R.shut s t = n) (rest : R.rest = none) (pos : 0 < r)
    (cnt : (R.word s (n % S.depth)).count = 1) :
    Good S { R with rest := some r, word := set2 R.word s (n % S.depth) ((R.word s (n % S.depth)).expect r) } := by
  have h : n % S.depth < S.depth := Nat.mod_lt _ G.pos
  have m : t ∈ S.crew s := by simp [crew]
  obtain ⟨ph, dn⟩ := G.held m (by rw [tk, sh])
  rw [sh] at ph dn
  refine G.of_slot (s := s) (fun s' e => ⟨rfl, rfl, rfl, ?_, rfl⟩) (fun s' e t => absurd (only s' t) e)
    (G.span s) ?_ (fun _ _ => Nat.le_refl _) (G.sends s) ?_
  · funext x; exact set2_other (fun c => e c.1)
  · rintro r' ⟨⟩
    refine ⟨pos, fun s' h' b bm => ?_⟩
    obtain rfl := only s' h'
    rw [crew, List.mem_singleton] at bm; subst bm; rw [tk, sh]
  · intro i hi
    have g := G.slot s i hi
    by_cases ei : i = n % S.depth
    · subst ei
      simp only [Slot, mech, crew, List.mem_singleton, forall_eq, exists_eq_left, rest, sh, ph, laps_at, reduceCtorEq,
        false_and, false_or, set2_self] at g ⊢
      obtain ⟨-, -, fpos, ⟨fl, ar, db, -⟩ | ⟨-, -, r', -, -, bad, -⟩⟩ := g
      · have w : (R.word s (n % S.depth)).expect r = { R.word s (n % S.depth) with arrived := 1, debt := r } := by
          simp only [Word.expect, Word.settle, ar, db]
          rw [if_neg (by rintro ⟨-, z⟩; omega)]; simp
        rw [w]
        simp only [ph, fl, dn, laps_at]
        exact ⟨by omega, trivial, by simp, .inr ⟨trivial, pos, r, by simp, .inl ⟨rfl, trivial, trivial⟩⟩⟩
      · omega
    · simp only [Slot, mech, crew, List.mem_singleton, forall_eq, exists_eq_left, rest, sh, reduceCtorEq, false_and,
        false_or, true_or, and_true,
        set2_other (f := R.word) (s := s) (t := n % S.depth) (s' := s) (t' := i) (by simp [ei])] at g ⊢
      obtain ⟨a, b, c, ⟨d1, d2, d3, d4⟩ | ⟨d1, d2, r', d3, d4⟩⟩ := g
      · exact ⟨a, b, c, .inl ⟨d1, d2, d3, d4, Ne.symm ei⟩⟩
      · exact ⟨a, b, c, .inr ⟨d1, d2, r', d3, .inr ⟨d4.1, d4.2, Ne.symm ei⟩⟩⟩

/-- The TMA lane issues a copy of `x` of the `x + r` bytes its stage still misses; the last one closes the epoch. -/
theorem Good.fill (G : Good S R) {s t n x r} (mech : S.mech s = .tma) (only : ∀ s', S.mech s' = .tma → s' = s)
    (crew : S.crew s = [t]) (tk : R.taken s t = n + 1) (sh : R.shut s t = n) (rest : R.rest = some (x + r)) (pos : 0 < x) :
    Good S { R with
      rest := if r = 0 then none else some r
      shut := if r = 0 then set2 R.shut s t (n + 1) else R.shut
      fly := set2 R.fly s (n % S.depth) (R.fly s (n % S.depth) ++ [x]) } := by
  have h : n % S.depth < S.depth := Nat.mod_lt _ G.pos
  have m : t ∈ S.crew s := by simp [crew]
  have sh' : (if r = 0 then set2 R.shut s t (n + 1) else R.shut) s t = if r = 0 then n + 1 else n := by split <;> simp [sh]
  refine G.of_slot (s := s) (fun s' e => ⟨?_, rfl, rfl, rfl, ?_⟩) (fun s' e t => absurd (only s' t) e) ?_ ?_
    (fun _ _ => Nat.le_refl _) (fun h => by rw [mech] at h; cases h) ?_
  · split
    · funext x; exact set2_other (fun c => e c.1)
    · rfl
  · funext x; exact set2_other (fun c => e c.1)
  · rw [crew]; intro b bm; rw [List.mem_singleton] at bm; subst bm; rw [sh', tk]; split <;> simp
  · intro r' hr
    split at hr
    · cases hr
    · cases hr; refine ⟨by omega, fun s' h' b bm => ?_⟩
      obtain rfl := only s' h'
      rw [crew, List.mem_singleton] at bm; subst bm; rw [sh', if_neg ‹_›, tk]
  · intro i hi
    have g := G.slot s i hi
    by_cases ei : i = n % S.depth
    · subst ei
      obtain ⟨ph, dn⟩ := G.held m (by rw [tk, sh])
      rw [sh] at ph dn
      simp only [Slot, mech, crew, List.mem_singleton, forall_eq, exists_eq_left, rest, sh, sh', ph, laps_at,
        reduceCtorEq, false_or, set2_self,
        Option.some.injEq, ne_eq, not_true_eq_false, and_false, or_false] at g ⊢
      obtain ⟨a, b, c, d1, d2, r', d3, d4, -⟩ := g
      subst d4
      refine ⟨⟨a.1, a.2.1, ?_⟩, b, ?_, .inr ⟨d1, d2, r, ?_, ?_⟩⟩
      · split
        · rw [laps_here G.pos]; omega
        · rw [laps_at]; exact a.2.2
      · intro y ym; rcases List.mem_append.mp ym with ym | ym
        · exact c y ym
        · rw [List.mem_singleton] at ym; omega
      · rw [d3, sum_append]; simp; omega
      · by_cases z : r = 0
        · rw [if_pos z, if_pos z]; exact .inr ⟨z, laps_here G.pos, .inl rfl⟩
        · rw [if_neg z, if_neg z]; exact .inl ⟨rfl, rfl, laps_at⟩
    · have e1 : laps S.depth (if r = 0 then n + 1 else n) i = laps S.depth n i := by
        split
        · exact laps_other G.pos hi ei
        · rfl
      simp only [Slot, mech, crew, List.mem_singleton, forall_eq, exists_eq_left, rest, sh, sh', e1, reduceCtorEq,
        false_or, ne_eq,
        Ne.symm ei, not_false_eq_true, and_true, false_and, and_false, or_true,
        set2_other (f := R.fly) (s := s) (t := n % S.depth) (s' := s) (t' := i) (by simp [ei])] at g ⊢
      obtain ⟨a, b, c, ⟨d1, d2, d3, d4⟩ | ⟨d1, d2, r', d3, d4⟩⟩ := g
      · refine ⟨a, b, c, .inl ⟨d1, d2, d3, d4, ?_⟩⟩
        split
        · exact .inl rfl
        · exact .inr (Ne.symm ei)
      · refine ⟨a, b, c, .inr ⟨d1, d2, r', d3, .inr ⟨d4.1, d4.2, ?_⟩⟩⟩
        split
        · exact .inl rfl
        · exact .inr (Ne.symm ei)

/-- The tcgen05 lane issues the commit of the epoch it holds. -/
theorem Good.commit (G : Good S R) {s t n} (mech : S.mech s = .umma) (crew : S.crew s = [t])
    (tk : R.taken s t = n + 1) (sh : R.shut s t = n) :
    Good S { R with shut := set2 R.shut s t (n + 1), fly := set2 R.fly s (n % S.depth) (R.fly s (n % S.depth) ++ [0]) } := by
  have h : n % S.depth < S.depth := Nat.mod_lt _ G.pos
  have m : t ∈ S.crew s := by simp [crew]
  refine G.of_slot (s := s) (fun s' e => ⟨?_, rfl, rfl, rfl, ?_⟩) (fun _ _ _ => rfl) ?_ ?_ (fun _ _ => Nat.le_refl _)
    (fun h => by rw [mech] at h; cases h) ?_
  · funext x; exact set2_other (fun c => e c.1)
  · funext x; exact set2_other (fun c => e c.1)
  · rw [crew]; intro b bm; rw [List.mem_singleton] at bm; subst bm; simp [tk]
  · intro r hr
    refine ⟨(G.armed r hr).1, fun s' h' b bm => ?_⟩
    have : s' ≠ s := by rintro rfl; rw [mech] at h'; cases h'
    rw [set2_other (by simp [this])]; exact (G.armed r hr).2 s' h' b bm
  · intro i hi
    have g := G.slot s i hi
    by_cases ei : i = n % S.depth
    · subst ei
      obtain ⟨ph, dn⟩ := G.held m (by rw [tk, sh])
      rw [sh] at ph dn
      simp only [Slot, mech, crew, List.mem_singleton, forall_eq, exists_eq_left, sh, ph, laps_at, set2_self,
        laps_here G.pos] at g ⊢
      obtain ⟨a, b, c, d, ⟨e, -⟩ | ⟨-, bad⟩⟩ := g
      · exact ⟨⟨a.1, a.2.1, by omega⟩, b, c, d, .inr ⟨by simp [e], trivial⟩⟩
      · omega
    · simp only [Slot, mech, crew, List.mem_singleton, forall_eq, exists_eq_left, sh, set2_self, laps_other G.pos hi ei,
        set2_other (f := R.fly) (s := s) (t := n % S.depth) (s' := s) (t' := i) (by simp [ei])] at g ⊢
      exact g

/-- A signal under way reaches its barrier. Afterwards nothing is under way there if the phase completed. -/
theorem Good.landed (G : Good S R) {s t i x fly} (hi : i < S.depth) (crew : S.crew s = [t]) (perm : (R.fly s i).Perm (x :: fly))
    (cnt : (R.word s i).count = 1) {w : Word}
    (act : (S.mech s = .tma ∧ w = { R.word s i with debt := (R.word s i).debt - x }.settle) ∨
      (S.mech s = .umma ∧ w = (R.word s i).arrive 1)) :
    (∃ done, Good S { R with done, word := set2 R.word s i w, fly := set2 R.fly s i fly }) ∧
      (w.phase = (R.word s i).phase ∨ fly = []) := by
  have m : t ∈ S.crew s := by simp [crew]
  have g := G.slot s i hi
  -- What the new barrier has to satisfy.
  have key : ∀ dn, R.done s i t ≤ dn → Slot S { R with
        done := fun s' j b => if s' = s ∧ j = i then dn else R.done s' j b, word := set2 R.word s i w,
        fly := set2 R.fly s i fly } s i →
      ∃ done, Good S { R with done, word := set2 R.word s i w, fly := set2 R.fly s i fly } := by
    intro dn le sl
    refine ⟨fun s' j b => if s' = s ∧ j = i ∧ b = t then dn else R.done s' j b, G.of_slot (s := s)
      (fun s' e => ⟨rfl, rfl, ?_, ?_, ?_⟩) (fun _ _ _ => rfl) (G.span s) G.armed ?_ (G.sends s) ?_⟩
    · funext j b; simp [e]
    · funext x; exact set2_other (fun c => e c.1)
    · funext x; exact set2_other (fun c => e c.1)
    · intro j b; simp only; split
      · rename_i c; obtain ⟨-, rfl, rfl⟩ := c; exact le
      · exact Nat.le_refl _
    · intro j hj
      by_cases e : j = i
      · subst e; revert sl; simp only [Slot, crew, List.mem_singleton, forall_eq, exists_eq_left, true_and, and_self, if_true]
        rcases act with ⟨h, -⟩ | ⟨h, -⟩ <;> rw [h] <;> exact id
      · have g := G.slot s j hj
        simp only [Slot, e, and_false, false_and, if_false,
          set2_other (f := R.fly) (s := s) (t := i) (s' := s) (t' := j) (by simp [e]),
          set2_other (f := R.word) (s := s) (t := i) (s' := s) (t' := j) (by simp [e])] at g ⊢
        exact g
  have ne : R.fly s i ≠ [] := by intro z; rw [z] at perm; simpa using perm.length_eq
  rcases act with ⟨mech, rfl⟩ | ⟨mech, rfl⟩
  · simp only [Slot, mech, crew, List.mem_singleton, forall_eq, exists_eq_left, ne, false_and, false_or] at g
    obtain ⟨a, b, c, d1, d2, r, d3, d4⟩ := g
    have sum := sum_perm perm
    rw [List.sum_cons] at sum
    have pos : ∀ y ∈ fly, 0 < y := fun y ym => c y (perm.symm.subset (.tail _ ym))
    have xp : 0 < x := c x (perm.symm.subset (.head _))
    by_cases z : r + fly.sum = 0
    · have f0 : fly = [] := by
        cases fly with
        | nil => rfl
        | cons y l => have := pos y (.head _); simp at z; omega
      have r0 : r = 0 := by omega
      subst f0 r0
      have w : Word.settle { R.word s i with debt := (R.word s i).debt - x } =
          { R.word s i with phase := (R.word s i).phase + 1, arrived := 0, debt := 0 } := by
        have : (R.word s i).debt - x = 0 := by simp at sum; omega
        simp only [Word.settle, this, d1, cnt, and_self, if_true]
      rw [w] at key ⊢
      refine ⟨key ((R.word s i).phase + 1) (by omega) ?_, .inr rfl⟩
      rcases d4 with ⟨bad, -⟩ | ⟨-, l, q⟩
      · exact absurd (G.armed _ bad).1 (Nat.lt_irrefl _)
      · simp only [Slot, mech, crew, List.mem_singleton, forall_eq, exists_eq_left, set2_self, and_self, if_true, l]
        exact ⟨by omega, trivial, by simp, .inl ⟨trivial, trivial, trivial, trivial, q⟩⟩
    · have w : Word.settle { R.word s i with debt := (R.word s i).debt - x } = { R.word s i with debt := r + fly.sum } := by
        have : (R.word s i).debt - x = r + fly.sum := by omega
        simp only [Word.settle, this]; rw [if_neg (by rintro ⟨-, h⟩; exact z h)]
      rw [w] at key ⊢
      refine ⟨key (R.done s i t) (Nat.le_refl _) ?_, .inl rfl⟩
      simp only [Slot, mech, crew, List.mem_singleton, forall_eq, exists_eq_left, set2_self, and_self, if_true]
      exact ⟨a, b, pos, .inr ⟨d1, by omega, r, rfl, d4⟩⟩
  · simp only [Slot, mech, crew, List.mem_singleton, forall_eq, exists_eq_left, ne, false_and, false_or] at g
    obtain ⟨a, b, d1, d2, fl, l⟩ := g
    have f0 : fly = [] := by
      have := perm.length_eq; rw [fl] at this; simp at this; exact this
    subst f0
    have w : Word.arrive (R.word s i) 1 = { R.word s i with phase := (R.word s i).phase + 1, arrived := 0 } := by
      simp only [Word.arrive, Word.settle, d1, d2, cnt]; simp
    rw [w] at key ⊢
    refine ⟨key ((R.word s i).phase + 1) (by omega) ?_, .inr rfl⟩
    simp only [Slot, mech, crew, List.mem_singleton, forall_eq, exists_eq_left, set2_self, and_self, if_true, l]
    exact ⟨by omega, trivial, d1, trivial, .inl trivial⟩

end Warpdrive.Tier2
