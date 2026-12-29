import Warpdrive.Tier2.Check

/-! # Why a passing wait observed what it awaits

The counting argument behind `Cert.Grant`, on barrier words alone: joined crews of any size, any depth,
and signals that arrive late. `Good` is inductive under each barrier operation of the machine, and
`Good.passes` reads the grant off a parity test. No PTX here. -/
namespace Warpdrive.Tier2
open FencePolicy (Side)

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
  byBytes : Side → Bool
  /-- The lane that signals for a lane: itself, or its warp's elected one. -/
  head : Side → Nat → Nat

structure Ring where
  /-- Epochs each lane took and closed. -/
  taken : Side → Nat → Nat
  shut : Side → Nat → Nat
  /-- Epochs its head has signaled for it. -/
  sent : Side → Nat → Nat
  /-- Signals credited to a lane at a stage: on issue for counted heads, on completion for TMA. -/
  done : Side → Nat → Nat → Nat
  word : Side → Nat → Word
  /-- Signals under way to a barrier: the bytes of a copy, or 0 for a delayed arrival. -/
  fly : Side → Nat → List Nat
  /-- Once the TMA lane armed its stage, the bytes it still has to issue. -/
  rest : Option Nat

variable (S : Shape) (R : Ring)

/-- A counted head can signal now or later. Count it once on issue; only arrivals advance the phase.
For a TMA stage the outstanding work is measured in bytes instead. -/
def Slot (s : Side) (i : Nat) : Prop :=
  let w := R.word s i
  (∀ b ∈ S.crew s, w.phase ≤ R.done s i b ∧ R.done s i b ≤ w.phase + 1 ∧ R.done s i b ≤ laps S.depth (R.shut s b) i) ∧
  match S.byBytes s with
  | false => w.debt = 0 ∧
      w.arrived + (R.fly s i).length = (S.crew s).countP (fun b => S.head s b == b && R.done s i b == w.phase + 1) ∧
      ∀ b ∈ S.crew s, R.done s i b = laps S.depth (R.sent s b) i
  | true => (∀ x ∈ R.fly s i, 0 < x) ∧
      ((R.fly s i = [] ∧ w.arrived = 0 ∧ w.debt = 0 ∧ ∀ b ∈ S.crew s, laps S.depth (R.shut s b) i = w.phase ∧
          (R.rest = none ∨ R.shut s b % S.depth ≠ i)) ∨
       (w.arrived = 1 ∧ 0 < w.debt ∧ ∃ r, w.debt = r + (R.fly s i).sum ∧ ∀ b ∈ S.crew s,
          (R.rest = some r ∧ R.shut s b % S.depth = i ∧ laps S.depth (R.shut s b) i = w.phase) ∨
          (r = 0 ∧ laps S.depth (R.shut s b) i = w.phase + 1 ∧ (R.rest = none ∨ R.shut s b % S.depth ≠ i))))

structure Good : Prop where
  pos : 0 < S.depth
  nodup : ∀ s, (S.crew s).Nodup
  crew : ∀ s, 0 < (S.crew s).length
  single : ∀ s, S.byBytes s = true → ∃ t, S.crew s = [t]
  heads : ∀ s, ∀ t ∈ S.crew s, S.head s t ∈ S.crew s ∧ S.head s (S.head s t) = S.head s t
  span : ∀ s, ∀ t ∈ S.crew s, R.taken s t = R.shut s t ∨ R.taken s t = R.shut s t + 1
  armed : ∀ r, R.rest = some r → 0 < r ∧ ∀ s, S.byBytes s = true → ∀ t ∈ S.crew s, R.taken s t = R.shut s t + 1
  lead : ∀ s, ∀ t ∈ S.crew s, ∀ i < S.depth,
    laps S.depth (R.taken s t) i ≤ (R.word s.flip i).phase + ahead s
  sends : ∀ s, S.byBytes s = false → ∀ t ∈ S.crew s, R.sent s t ≤ R.shut s t ∧ R.sent s (S.head s t) = R.sent s t
  slot : ∀ s, ∀ i < S.depth, Slot S R s i

variable {S R}

theorem Good.base (G : Good S R) {s i} (h : i < S.depth) :
    (∀ b ∈ S.crew s, (R.word s i).phase ≤ R.done s i b ∧ R.done s i b ≤ (R.word s i).phase + 1 ∧
      R.done s i b ≤ laps S.depth (R.shut s b) i) :=
  (G.slot s i h).1

theorem Good.signaled (G : Good S R) {s t i} (h : i < S.depth) (m : t ∈ S.crew s) (man : S.byBytes s = false) :
    R.done s i t = laps S.depth (R.sent s t) i := by
  have g := (G.slot s i h).2
  rw [man] at g
  exact g.2.2 t m

theorem Good.shut_le (G : Good S R) {s t i} (h : i < S.depth) (m : t ∈ S.crew s) :
    laps S.depth (R.shut s t) i ≤ laps S.depth (R.taken s t) i :=
  laps_mono G.pos h (by rcases G.span s t m with e | e <;> omega)

/-- Either side's phase is bounded by the other side, even if all its heads have already issued. -/
private theorem Good.phase_le_flip (G : Good S R) (s : Side) {i} (h : i < S.depth) :
    (R.word s i).phase ≤ (R.word s.flip i).phase + ahead s := by
  obtain ⟨t, m⟩ := List.exists_mem_of_length_pos (G.crew s)
  have b := G.base h t m
  exact Nat.le_trans b.1 (Nat.le_trans b.2.2 (Nat.le_trans (G.shut_le h m) (G.lead s t m i h)))

/-- **The grant.** A lane that holds nothing and waits for its next epoch `n` passes only once every lane of
the other side signaled the lap it awaits; the phase it observes is that lap's. -/
theorem Good.passes (G : Good S R) {s t n} (m : t ∈ S.crew s) (tk : R.taken s t = n) (sh : R.shut s t = n)
    (pass : (R.word s.flip (n % S.depth)).phase % 2 ≠ (n / S.depth + ahead s) % 2) :
    (R.word s.flip (n % S.depth)).phase + ahead s = n / S.depth + 1 ∧
    n / S.depth + 1 ≤ (R.word s.flip (n % S.depth)).phase + ahead s := by
  have h : n % S.depth < S.depth := Nat.mod_lt _ G.pos
  have low := G.lead s t m _ h
  rw [tk, laps_at] at low
  have up := G.phase_le_flip s.flip h
  rw [flip_flip] at up
  have mine := G.base h t m
  rw [sh, laps_at] at mine
  have fl := ahead_flip s
  omega

/-- While a lane has epoch `n` and has not signaled it, that stage's barrier has completed exactly the laps before it. -/
theorem Good.holding (G : Good S R) {s t n} (m : t ∈ S.crew s) (tk : n + 1 ≤ R.taken s t)
    (mine : R.done s (n % S.depth) t ≤ n / S.depth) :
    (R.word s (n % S.depth)).phase = n / S.depth ∧ R.done s (n % S.depth) t = n / S.depth := by
  have h : n % S.depth < S.depth := Nat.mod_lt _ G.pos
  have one := Nat.le_trans (laps_mono G.pos h tk) (G.lead s t m _ h)
  rw [laps_succ G.pos h, laps_at, if_pos rfl] at one
  have two := G.phase_le_flip s.flip h
  rw [flip_flip] at two
  have low := G.base h t m
  have fl := ahead_flip s
  omega

theorem Good.held (G : Good S R) {s t} (m : t ∈ S.crew s) (tk : R.taken s t = R.shut s t + 1) :
    (R.word s (R.shut s t % S.depth)).phase = R.shut s t / S.depth ∧
    R.done s (R.shut s t % S.depth) t = R.shut s t / S.depth :=
  G.holding m (Nat.le_of_eq tk.symm) (by
    have := (G.base (i := R.shut s t % S.depth) (Nat.mod_lt _ G.pos) t m).2.2; rwa [laps_at] at this)

/-! ## The barrier operations -/

def set2 {α} (f : Side → Nat → α) (s : Side) (t : Nat) (v : α) : Side → Nat → α :=
  fun s' t' => if s' = s ∧ t' = t then v else f s' t'

@[simp] theorem set2_self {α} {f : Side → Nat → α} {s t v} : set2 f s t v s t = v := by simp [set2]
theorem set2_other {α} {f : Side → Nat → α} {s t v s' t'} (h : ¬(s' = s ∧ t' = t)) : set2 f s t v s' t' = f s' t' := by
  simp [set2, h]

private theorem set2_side {α} {f : Side → Nat → α} {s i v s'} (h : s' ≠ s) : set2 f s i v s' = f s' := by
  funext j; exact set2_other (fun c => h c.1)

private theorem set2_phase {f : Side → Nat → Word} {s i} {w : Word} (up : (f s i).phase ≤ w.phase) :
    ∀ j, (f s j).phase ≤ (set2 f s i w s j).phase := by
  intro j
  by_cases e : j = i
  · subst e; rw [set2_self]; exact up
  · rw [set2_other (by simp [e])]; exact Nat.le_refl _

/-- Taking an epoch whose awaited signals are all in. -/
theorem Good.take (G : Good S R) {s t n} (m : t ∈ S.crew s) (tk : R.taken s t = n) (sh : R.shut s t = n)
    (grant : n / S.depth + 1 ≤ (R.word s.flip (n % S.depth)).phase + ahead s) :
    Good S { R with taken := set2 R.taken s t (n + 1) } := by
  refine ⟨G.pos, G.nodup, G.crew, G.single, G.heads, ?_, ?_, ?_, G.sends, G.slot⟩
  · intro s' t' m'
    by_cases e : s' = s ∧ t' = t
    · obtain ⟨rfl, rfl⟩ := e; simp [sh]
    · simpa only [set2_other e] using G.span s' t' m'
  · intro r h
    refine ⟨(G.armed r h).1, fun s' h' t' m' => ?_⟩
    by_cases e : s' = s ∧ t' = t
    · obtain ⟨rfl, rfl⟩ := e; simp [sh]
    · simpa only [set2_other e] using (G.armed r h).2 s' h' t' m'
  · intro s' t' m' i h
    by_cases e : s' = s ∧ t' = t
    · obtain ⟨rfl, rfl⟩ := e
      simp only [set2_self]
      rw [laps_succ G.pos h]
      split
      · rename_i e; subst e; rw [laps_at]; exact grant
      · rw [← tk]; exact G.lead s' t' m' i h
    · simpa only [set2_other e] using G.lead s' t' m' i h

/-- Whatever changes only one side's barriers and closes keeps the rest. -/
theorem Good.of_slot (G : Good S R) {s : Side} {shut sent : Side → Nat → Nat}
    {done : Side → Nat → Nat → Nat} {word : Side → Nat → Word} {fly rest}
    (sh : ∀ s', s' ≠ s → shut s' = R.shut s' ∧ sent s' = R.sent s' ∧ done s' = R.done s' ∧ word s' = R.word s' ∧ fly s' = R.fly s')
    (other : ∀ s', s' ≠ s → S.byBytes s' = true → rest = R.rest)
    (span : ∀ t ∈ S.crew s, R.taken s t = shut s t ∨ R.taken s t = shut s t + 1)
    (armed : ∀ r, rest = some r → 0 < r ∧ ∀ s, S.byBytes s = true → ∀ t ∈ S.crew s, R.taken s t = shut s t + 1)
    (up : ∀ i, (R.word s i).phase ≤ (word s i).phase)
    (sends : S.byBytes s = false → ∀ t ∈ S.crew s, sent s t ≤ shut s t ∧ sent s (S.head s t) = sent s t)
    (slot : ∀ i < S.depth, Slot S ⟨R.taken, shut, sent, done, word, fly, rest⟩ s i) :
    Good S ⟨R.taken, shut, sent, done, word, fly, rest⟩ := by
  refine ⟨G.pos, G.nodup, G.crew, G.single, G.heads, ?_, armed, ?_, ?_, ?_⟩
  · intro s' t m
    by_cases e : s' = s
    · subst e; exact span t m
    · simp only [(sh s' e).1]; exact G.span s' t m
  · intro s' t m i h
    refine Nat.le_trans (G.lead s' t m i h) (Nat.add_le_add_right ?_ _)
    by_cases e : s'.flip = s
    · subst e; exact up i
    · simp only [(sh _ e).2.2.2.1]; exact Nat.le_refl _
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
      cases t : S.byBytes s' <;> try exact id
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

/-- A counted lane is done with the epoch it holds. Its head can signal once every lane it represents closes. -/
theorem Good.close (G : Good S R) {s t n} (man : S.byBytes s = false) (m : t ∈ S.crew s)
    (tk : R.taken s t = n + 1) (sh : R.shut s t = n) : Good S { R with shut := set2 R.shut s t (n + 1) } := by
  have le : ∀ b, R.shut s b ≤ set2 R.shut s t (n + 1) s b := by
    intro b
    by_cases e : b = t
    · subst e; rw [set2_self, sh]; exact Nat.le_succ _
    · rw [set2_other (by simp [e])]; exact Nat.le_refl _
  refine G.of_slot (s := s) (fun s' e => ⟨set2_side e, rfl, rfl, rfl, rfl⟩) (fun _ _ _ => rfl) ?_ ?_ (fun _ => Nat.le_refl _)
    (fun h b bm => ⟨Nat.le_trans (G.sends s h b bm).1 (le b), (G.sends s h b bm).2⟩) ?_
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
    simp only [Slot, man] at g ⊢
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

private theorem countP_add {α} {p q : α → Bool} {t : α} {L : List α} (nd : L.Nodup) (m : t ∈ L)
    (old : p t = false) (new : q t = true) (same : ∀ b ∈ L, b ≠ t → q b = p b) : L.countP q = L.countP p + 1 := by
  induction L with
  | nil => cases m
  | cons a L ih =>
    rw [List.nodup_cons] at nd
    rw [List.countP_cons, List.countP_cons]
    by_cases e : a = t
    · subst e
      have eq : L.countP q = L.countP p :=
        List.countP_congr fun b bm => by rw [same b (.tail _ bm) (by rintro rfl; exact nd.1 bm)]
      simp [eq, old, new]
    · have mt : t ∈ L := (List.mem_cons.mp m).resolve_left (Ne.symm e)
      rw [ih nd.2 mt (fun b bm => same b (.tail _ bm)), same a (.head _) e]; omega

private theorem set2_same {α} {f : Side → Nat → α} {s i} : set2 f s i (f s i) = f := by
  funext a b
  by_cases e : a = s ∧ b = i
  · obtain ⟨rfl, rfl⟩ := e; exact set2_self
  · exact set2_other e

private theorem set2_twice {α} {f : Side → Nat → α} {s i x y} : set2 (set2 f s i x) s i y = set2 f s i y := by
  funext a b; by_cases e : a = s ∧ b = i <;> simp [set2, e]

/-- A single barrier changes without another issue. -/
private theorem Good.replace (G : Good S R) {s i} {w : Word} {fly : List Nat} {dn : Nat → Nat}
    (up : (R.word s i).phase ≤ w.phase)
    (slot : Slot S { R with done := set2 R.done s i dn, word := set2 R.word s i w, fly := set2 R.fly s i fly } s i) :
    Good S { R with done := set2 R.done s i dn, word := set2 R.word s i w, fly := set2 R.fly s i fly } := by
  refine G.of_slot (s := s) (fun s' e => ⟨rfl, rfl, set2_side e, set2_side e, set2_side e⟩)
    (fun _ _ _ => rfl) (G.span s) G.armed (set2_phase up) (G.sends s) ?_
  · intro j hj
    by_cases e : j = i
    · subst e; exact slot
    · simpa only [Slot, set2, e, and_false, if_false] using G.slot s j hj

/-- Both an immediate signal and a landing settle the word after adding one arrival.
If the count is full, every head has signaled and no arrival is still in flight. -/
private theorem Good.settle (G : Good S R) {s i} (hi : i < S.depth) (man : S.byBytes s = false)
    (cnt : (R.word s i).count = (S.crew s).countP fun b => S.head s b == b) :
    Good S { R with word := set2 R.word s i (R.word s i).settle } ∧
      ((R.word s i).settle.phase = (R.word s i).phase ∨ R.fly s i = []) := by
  have g := G.slot s i hi
  simp only [Slot, man] at g
  obtain ⟨base, debt, arr, eq⟩ := g
  unfold Word.settle
  split
  · rename_i h
    have le := countP_le (p := fun b => S.head s b == b) (q := fun b => R.done s i b == (R.word s i).phase + 1) (S.crew s)
    have fl : R.fly s i = [] := List.length_eq_zero_iff.mp (by omega)
    rw [fl, List.length_nil, Nat.add_zero, h.1, cnt] at arr
    have every : ∀ b ∈ S.crew s, R.done s i b = (R.word s i).phase + 1 := by
      intro b bm
      have hh := G.heads s b bm
      have done := countP_full arr.symm _ hh.1 (by simp [hh.2])
      rw [beq_iff_eq, eq _ hh.1, (G.sends s man b bm).2] at done
      rw [eq b bm]; exact done
    refine ⟨?_, .inr fl⟩
    suffices out : Good S { R with
        done := set2 R.done s i (R.done s i)
        word := set2 R.word s i { R.word s i with phase := (R.word s i).phase + 1, arrived := 0 },
        fly := set2 R.fly s i (R.fly s i) } by simpa only [set2_same] using out
    refine G.replace (Nat.le_succ _) ?_
    simp only [Slot, man, set2_self, fl, List.length_nil, Nat.add_zero]
    refine ⟨fun b bm => ⟨?_, ?_, (base b bm).2.2⟩, debt, ?_, eq⟩
    · rw [every b bm]; exact Nat.le_refl _
    · rw [every b bm]; exact Nat.le_succ _
    · symm; rw [List.countP_eq_zero]; intro b bm; simp [every b bm]
  · rw [set2_same]; exact ⟨G, .inl rfl⟩

/-- Credit one head and its lanes. The signal is either included in `arrived` already or appended to `fly`. -/
private theorem Good.issue (G : Good S R) {s t n} (man : S.byBytes s = false) (m : t ∈ S.crew s) (hd : S.head s t = t)
    (sn : R.sent s t = n) (tk : n + 1 ≤ R.taken s t) (all : ∀ b ∈ S.crew s, S.head s b = t → n + 1 ≤ R.shut s b)
    {sent : Side → Nat → Nat} (other : ∀ s', s' ≠ s → sent s' = R.sent s')
    (send : ∀ b ∈ S.crew s, sent s b = if S.head s b = t then n + 1 else R.sent s b)
    {arrived : Nat} {fly : List Nat}
    (acc : arrived + fly.length = (R.word s (n % S.depth)).arrived + (R.fly s (n % S.depth)).length + 1) :
    ∃ done, Good S { R with
      sent, done
      word := set2 R.word s (n % S.depth) { R.word s (n % S.depth) with arrived }
      fly := set2 R.fly s (n % S.depth) fly } := by
  have h : n % S.depth < S.depth := Nat.mod_lt _ G.pos
  have snt : ∀ b ∈ S.crew s, S.head s b = t → R.sent s b = n := fun b bm e => by
    have := (G.sends s man b bm).2; rw [e, sn] at this; exact this.symm
  have old : R.done s (n % S.depth) t = n / S.depth := by rw [G.signaled h m man, sn, laps_at]
  have ph := (G.holding m tk (Nat.le_of_eq old)).1
  let dn := fun b => laps S.depth (sent s b) (n % S.depth)
  have upd : ∀ b ∈ S.crew s, dn b = if S.head s b = t then n / S.depth + 1 else R.done s (n % S.depth) b := by
    intro b bm
    unfold dn
    rw [send b bm, G.signaled h bm man]
    split
    · exact laps_here G.pos
    · rfl
  have sends : ∀ b ∈ S.crew s, sent s b ≤ R.shut s b ∧ sent s (S.head s b) = sent s b := by
    intro b bm
    have hh := G.heads s b bm
    rw [send b bm, send _ hh.1, hh.2]
    split
    · exact ⟨all b bm ‹_›, rfl⟩
    · exact G.sends s man b bm
  refine ⟨set2 R.done s (n % S.depth) dn, G.of_slot (s := s)
    (fun s' e => ⟨rfl, other s' e, set2_side e, set2_side e, set2_side e⟩)
    (fun _ _ _ => rfl) (G.span s) G.armed ?_ (fun _ => sends) ?_⟩
  · exact set2_phase (Nat.le_refl _)
  · intro i hi
    have g := G.slot s i hi
    by_cases ei : i = n % S.depth
    · subst ei
      simp only [Slot, man, set2_self, ph] at g ⊢
      obtain ⟨base, debt, arr, -⟩ := g
      refine ⟨fun b bm => ⟨?_, ?_, laps_mono G.pos h (sends b bm).1⟩, debt, ?_, fun _ _ => rfl⟩
      · rw [upd b bm]; split
        · exact Nat.le_succ _
        · exact (base b bm).1
      · rw [upd b bm]; split
        · exact Nat.le_refl _
        · exact (base b bm).2.1
      · rw [acc, arr]; symm
        refine countP_add (G.nodup s) m ?_ ?_ ?_
        · simp [old]
        · simp [upd t m, hd]
        · intro b bm ne
          by_cases e : S.head s b = b
          · simp [upd b bm, e, ne]
          · rw [beq_eq_false_iff_ne.mpr e]; rfl
    · simp only [Slot, man, set2, ei, and_false, if_false] at g ⊢
      refine ⟨g.1, g.2.1, g.2.2.1, fun b bm => ?_⟩
      rw [g.2.2.2 b bm, send b bm]
      split
      · rw [laps_other G.pos hi ei, snt b bm ‹_›]
      · rfl

/-- The head `t` signals epoch `n` for its lanes, once they are all done with it. -/
theorem Good.send (G : Good S R) {s t n} (man : S.byBytes s = false) (m : t ∈ S.crew s) (hd : S.head s t = t)
    (sn : R.sent s t = n) (tk : n + 1 ≤ R.taken s t) (all : ∀ b ∈ S.crew s, S.head s b = t → n + 1 ≤ R.shut s b)
    (cnt : (R.word s (n % S.depth)).count = (S.crew s).countP fun b => S.head s b == b) :
    ∃ done, Good S { R with
      sent := fun s' b => if s' = s ∧ S.head s b = t then n + 1 else R.sent s' b
      done, word := set2 R.word s (n % S.depth) ((R.word s (n % S.depth)).arrive 1) } ∧
      (((R.word s (n % S.depth)).arrive 1).phase = (R.word s (n % S.depth)).phase ∨ R.fly s (n % S.depth) = []) := by
  obtain ⟨done, g⟩ := G.issue man m hd sn tk all
    (sent := fun s' b => if s' = s ∧ S.head s b = t then n + 1 else R.sent s' b)
    (fun s' e => by funext b; simp [e]) (fun b _ => by simp)
    (arrived := (R.word s (n % S.depth)).arrived + 1) (fly := R.fly s (n % S.depth)) (by omega)
  have out := g.settle (Nat.mod_lt n G.pos) man (by simp only [set2_self, cnt])
  exact ⟨done, by simpa only [set2_self, set2_twice, set2_same, Word.arrive] using out⟩

/-- A head signaling only for itself closes and issues a delayed arrival in one step. -/
theorem Good.commit (G : Good S R) {s t n} (man : S.byBytes s = false) (m : t ∈ S.crew s) (hd : S.head s t = t)
    (solo : ∀ b ∈ S.crew s, S.head s b = t → b = t)
    (tk : R.taken s t = n + 1) (sh : R.shut s t = n) (sn : R.sent s t = n) :
    ∃ done, Good S { R with
      shut := set2 R.shut s t (n + 1), sent := set2 R.sent s t (n + 1), done
      fly := set2 R.fly s (n % S.depth) (R.fly s (n % S.depth) ++ [0]) } := by
  have closed := G.close man m tk sh
  have all : ∀ b ∈ S.crew s, S.head s b = t → n + 1 ≤ set2 R.shut s t (n + 1) s b := by
    intro b bm e; rw [solo b bm e, set2_self]; exact Nat.le_refl _
  have send : ∀ b ∈ S.crew s, set2 R.sent s t (n + 1) s b = if S.head s b = t then n + 1 else R.sent s b := by
    intro b bm
    have eq : S.head s b = t ↔ b = t := ⟨solo b bm, fun e => e ▸ hd⟩
    simp [set2, eq]
  have out := closed.issue man m hd sn (Nat.le_of_eq tk.symm) all (sent := set2 R.sent s t (n + 1))
    (fun _ e => set2_side e) send
    (arrived := (R.word s (n % S.depth)).arrived) (fly := R.fly s (n % S.depth) ++ [0]) (by simp [Nat.add_assoc])
  simpa only [set2_same] using out

/-- The TMA lane arms the barrier of the epoch it holds. -/
theorem Good.expect (G : Good S R) {s t n r} (mech : S.byBytes s = true) (only : ∀ s', S.byBytes s' = true → s' = s)
    (crew : S.crew s = [t]) (tk : R.taken s t = n + 1) (sh : R.shut s t = n) (rest : R.rest = none) (pos : 0 < r)
    (cnt : (R.word s (n % S.depth)).count = 1) :
    Good S { R with rest := some r, word := set2 R.word s (n % S.depth) ((R.word s (n % S.depth)).expect r) } := by
  have h : n % S.depth < S.depth := Nat.mod_lt _ G.pos
  have m : t ∈ S.crew s := by simp [crew]
  obtain ⟨ph, dn⟩ := G.held m (by rw [tk, sh])
  rw [sh] at ph dn
  refine G.of_slot (s := s) (fun s' e => ⟨rfl, rfl, rfl, set2_side e, rfl⟩) (fun s' e t => absurd (only s' t) e)
    (G.span s) ?_ ?_ (G.sends s) ?_
  · rintro r' ⟨⟩
    refine ⟨pos, fun s' h' b bm => ?_⟩
    obtain rfl := only s' h'
    rw [crew, List.mem_singleton] at bm; subst bm; rw [tk, sh]
  · apply set2_phase; simp only [Word.expect, Word.settle]; split <;> simp
  · intro i hi
    have g := G.slot s i hi
    by_cases ei : i = n % S.depth
    · subst ei
      simp only [Slot, mech, crew, List.mem_singleton, forall_eq, rest, sh, ph, laps_at, reduceCtorEq,
        false_and, false_or, set2_self] at g ⊢
      obtain ⟨-, fpos, ⟨fl, ar, db, -⟩ | ⟨-, -, r', -, -, bad, -⟩⟩ := g
      · have w : (R.word s (n % S.depth)).expect r = { R.word s (n % S.depth) with arrived := 1, debt := r } := by
          simp only [Word.expect, Word.settle, ar, db]
          rw [if_neg (by rintro ⟨-, z⟩; omega)]; simp
        rw [w]
        simp only [ph, fl, dn, laps_at]
        exact ⟨by omega, by simp, .inr ⟨trivial, pos, r, by simp, .inl ⟨rfl, trivial, trivial⟩⟩⟩
      · omega
    · simp only [Slot, mech, crew, List.mem_singleton, forall_eq, rest, sh, reduceCtorEq, false_and,
        false_or, true_or, and_true,
        set2_other (f := R.word) (s := s) (t := n % S.depth) (s' := s) (t' := i) (by simp [ei])] at g ⊢
      obtain ⟨a, c, ⟨d1, d2, d3, d4⟩ | ⟨d1, d2, r', d3, d4⟩⟩ := g
      · exact ⟨a, c, .inl ⟨d1, d2, d3, d4, Ne.symm ei⟩⟩
      · exact ⟨a, c, .inr ⟨d1, d2, r', d3, .inr ⟨d4.1, d4.2, Ne.symm ei⟩⟩⟩

/-- The TMA lane issues a copy of `x` of the `x + r` bytes its stage still misses; the last one closes the epoch. -/
theorem Good.fill (G : Good S R) {s t n x r} (mech : S.byBytes s = true) (only : ∀ s', S.byBytes s' = true → s' = s)
    (crew : S.crew s = [t]) (tk : R.taken s t = n + 1) (sh : R.shut s t = n) (rest : R.rest = some (x + r)) (pos : 0 < x) :
    Good S { R with
      rest := if r = 0 then none else some r
      shut := if r = 0 then set2 R.shut s t (n + 1) else R.shut
      fly := set2 R.fly s (n % S.depth) (R.fly s (n % S.depth) ++ [x]) } := by
  have h : n % S.depth < S.depth := Nat.mod_lt _ G.pos
  have m : t ∈ S.crew s := by simp [crew]
  have sh' : (if r = 0 then set2 R.shut s t (n + 1) else R.shut) s t = if r = 0 then n + 1 else n := by split <;> simp [sh]
  refine G.of_slot (s := s) (fun s' e => ⟨?_, rfl, rfl, rfl, set2_side e⟩) (fun s' e t => absurd (only s' t) e) ?_ ?_
    (fun _ => Nat.le_refl _) (fun h => by rw [mech] at h; cases h) ?_
  · split
    · exact set2_side e
    · rfl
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
      simp only [Slot, mech, crew, List.mem_singleton, forall_eq, rest, sh, sh', ph, laps_at,
        reduceCtorEq, false_or, set2_self,
        Option.some.injEq, ne_eq, not_true_eq_false, and_false, or_false] at g ⊢
      obtain ⟨a, c, d1, d2, r', d3, d4, -⟩ := g
      subst d4
      refine ⟨⟨a.1, a.2.1, ?_⟩, ?_, .inr ⟨d1, d2, r, ?_, ?_⟩⟩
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
      simp only [Slot, mech, crew, List.mem_singleton, forall_eq, rest, sh, sh', e1, reduceCtorEq,
        false_or, ne_eq,
        Ne.symm ei, not_false_eq_true, and_true, false_and, and_false, or_true,
        set2_other (f := R.fly) (s := s) (t := n % S.depth) (s' := s) (t' := i) (by simp [ei])] at g ⊢
      obtain ⟨a, c, ⟨d1, d2, d3, d4⟩ | ⟨d1, d2, r', d3, d4⟩⟩ := g
      · refine ⟨a, c, .inl ⟨d1, d2, d3, d4, ?_⟩⟩
        split
        · exact .inl rfl
        · exact .inr (Ne.symm ei)
      · refine ⟨a, c, .inr ⟨d1, d2, r', d3, .inr ⟨d4.1, d4.2, ?_⟩⟩⟩
        split
        · exact .inl rfl
        · exact .inr (Ne.symm ei)

/-- A signal under way reaches its barrier. Afterwards nothing is under way there if the phase completed. -/
theorem Good.landed (G : Good S R) {s i x fly} (hi : i < S.depth) (perm : (R.fly s i).Perm (x :: fly))
    (cnt : (R.word s i).count = (S.crew s).countP fun b => S.head s b == b) {w : Word}
    (act : (S.byBytes s = true ∧ w = { R.word s i with debt := (R.word s i).debt - x }.settle) ∨
      (S.byBytes s = false ∧ w = (R.word s i).arrive 1)) :
    (∃ done, Good S { R with done, word := set2 R.word s i w, fly := set2 R.fly s i fly }) ∧
      (w.phase = (R.word s i).phase ∨ fly = []) := by
  have g := G.slot s i hi
  rcases act with ⟨mech, rfl⟩ | ⟨man, rfl⟩
  · obtain ⟨t, crew⟩ := G.single s mech
    have hd := (G.heads s t (by simp [crew])).1
    rw [crew, List.mem_singleton] at hd
    simp [crew, hd] at cnt
    have ne : R.fly s i ≠ [] := by intro z; rw [z] at perm; simpa using perm.length_eq
    simp only [Slot, mech, crew, List.mem_singleton, forall_eq, ne, false_and, false_or] at g
    obtain ⟨a, c, d1, d2, r, d3, d4⟩ := g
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
      rw [w]
      refine ⟨⟨set2 R.done s i (fun _ => (R.word s i).phase + 1), G.replace (Nat.le_succ _) ?_⟩, .inr rfl⟩
      rcases d4 with ⟨bad, -⟩ | ⟨-, l, q⟩
      · exact absurd (G.armed _ bad).1 (Nat.lt_irrefl _)
      · simp only [Slot, mech, crew, List.mem_singleton, forall_eq, set2_self, and_self, if_true, l]
        exact ⟨by omega, by simp, .inl ⟨trivial, trivial, trivial, trivial, q⟩⟩
    · have w : Word.settle { R.word s i with debt := (R.word s i).debt - x } = { R.word s i with debt := r + fly.sum } := by
        have : (R.word s i).debt - x = r + fly.sum := by omega
        simp only [Word.settle, this]; rw [if_neg (by rintro ⟨-, h⟩; exact z h)]
      rw [w]
      refine ⟨⟨set2 R.done s i (R.done s i), G.replace (Nat.le_refl _) ?_⟩, .inl rfl⟩
      simp only [Slot, mech, crew, List.mem_singleton, forall_eq, set2_self]
      exact ⟨a, pos, .inr ⟨d1, by omega, r, rfl, d4⟩⟩
  · have raw : Good S { R with
        done := set2 R.done s i (R.done s i)
        word := set2 R.word s i { R.word s i with arrived := (R.word s i).arrived + 1 }
        fly := set2 R.fly s i fly } := by
      refine G.replace (Nat.le_refl _) ?_
      simp only [Slot, man, set2_self] at g ⊢
      obtain ⟨base, debt, arr, eq⟩ := g
      refine ⟨base, debt, ?_, eq⟩
      rw [perm.length_eq, List.length_cons] at arr; omega
    have out := raw.settle hi man (by simp only [set2_self, cnt])
    simp only [set2_self, set2_twice, set2_same] at out
    exact ⟨⟨R.done, out.1⟩, out.2⟩

end Warpdrive.Tier2
