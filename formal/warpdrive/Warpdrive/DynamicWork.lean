/-! Claimed work indices: `AtomicPersistent` in `attn_gym/warpdrive/scheduling.py`, for every
interleaving of the launched work units. `ClusterLaunchControl` is in `Warpdrive.CancelWork`.

A work unit is a CTA or a cluster; lane 0 of its scheduler warp (on cluster rank 0) is its only
claimer. `scheduler_role` takes the unit's launch index, then calls `claim_next` while the last
index it got is valid, including past valid indices a filtering map drops, and stops at the
first terminal one. The theorems count **proposed** indices. Whether a proposed index is
published, and what a role does with it, is the work ring's part: `roleLoop` states what the
ring needs from the scheduler (valid indices, then one terminal index) and assumes each role
receives the published indices in order, once.

Premises that are not derived here:

* `atomicAdd` on `workspace[0]` returns the value before its own increment as one step
  (PTX 9.4 §8.10.3, atomicity of read-modify-write operations).
* Operations on the two workspace words interleave in one order that respects each scheduler's
  program order. The two `fence.acq_rel.gpu` in `_report_finished` are the kernel's argument
  for that across the two words; it is not checked against the PTX memory model.
* Both words are zero when the launch starts and nothing else writes them until it ends. That
  needs every earlier launch's reset to be complete and visible, and no concurrent launch on
  the same words. It is an obligation of whoever binds the workspace, never a consequence of
  which tensor a cache returned.

Not modelled: ring back-pressure on claims, decoding, payload words, role bodies, the compiled
kernel, or any device run. -/
namespace Warpdrive.DynamicWork

/-! ## Sums over launched work units -/

/-- The sum of `f u` over `u < n`. -/
def sum (f : Nat → Nat) : Nat → Nat
  | 0 => 0
  | n + 1 => sum f n + f n

def set {α : Type} (f : Nat → α) (u : Nat) (v : α) : Nat → α := fun w => if w = u then v else f w

@[simp] theorem set_same {α : Type} (f : Nat → α) (u : Nat) (v : α) : set f u v u = v := by
  simp [set]

theorem set_other {α : Type} (f : Nat → α) {u w : Nat} (v : α) (h : w ≠ u) :
    set f u v w = f w := by simp [set, h]

theorem sum_congr {f g : Nat → Nat} {n : Nat} (h : ∀ u, u < n → f u = g u) :
    sum f n = sum g n := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [sum]; rw [ih fun u hu => h u (by omega), h n (by omega)]

theorem sum_mono {f g : Nat → Nat} {n : Nat} (h : ∀ u, u < n → f u ≤ g u) :
    sum f n ≤ sum g n := by
  induction n with
  | zero => exact Nat.le_refl _
  | succ n ih =>
    simp only [sum]
    have := ih fun u hu => h u (by omega)
    have := h n (by omega)
    omega

theorem sum_const (c n : Nat) : sum (fun _ => c) n = n * c := by
  induction n with
  | zero => simp [sum]
  | succ n ih => simp only [sum, ih, Nat.succ_mul]

/-- Changing one unit's state moves the sum by that unit's weight alone. -/
theorem sum_set {α : Type} (f : Nat → α) (weight : Nat → α → Nat) {u n : Nat} (h : u < n)
    (v : α) : sum (fun w => weight w (set f u v w)) n + weight u (f u) =
      sum (fun w => weight w (f w)) n + weight u v := by
  induction n with
  | zero => omega
  | succ n ih =>
    simp only [sum]
    by_cases hu : u = n
    · subst hu
      have same : sum (fun w => weight w (set f u v w)) u = sum (fun w => weight w (f w)) u :=
        sum_congr fun w hw => by rw [set_other f v (by omega)]
      rw [same, set_same]
      omega
    · have := ih (by omega)
      rw [set_other f v (Ne.symm hu)]
      omega

theorem sum_below (total n : Nat) : sum (fun u => if u < total then 1 else 0) n = min n total := by
  induction n with
  | zero => simp [sum]
  | succ n ih => simp only [sum, ih]; split <;> omega

/-- A 0/1 count that reaches `n` includes every unit. -/
theorem sum_full {f : Nat → Nat} {n : Nat} (h : ∀ u, u < n → f u ≤ 1) (full : sum f n = n) :
    ∀ u, u < n → f u = 1 := by
  induction n with
  | zero => intro u hu; omega
  | succ n ih =>
    have le := sum_mono (g := fun _ => 1) (n := n) fun u hu => h u (by omega)
    rw [sum_const] at le
    have := h n (by omega)
    simp only [sum] at full
    intro u hu
    by_cases last : u = n
    · subst last; omega
    · exact ih (fun u hu => h u (by omega)) (by omega) u (by omega)

theorem filter_lt_range' (b n a : Nat) :
    (List.range' a n).filter (· < b) = List.range' a (min n (b - a)) := by
  induction n generalizing a with
  | zero => simp
  | succ n ih =>
    rw [List.range'_succ, List.filter_cons, ih]
    by_cases lt : a < b
    · have more : min (n + 1) (b - a) = min n (b - (a + 1)) + 1 := by omega
      rw [more, List.range'_succ]
      simp [lt]
    · have none : min (n + 1) (b - a) = 0 := by omega
      have rest : min n (b - (a + 1)) = 0 := by omega
      rw [none, rest]
      simp [lt]

theorem eq_of_nodup_map {α β : Type} {f : α → β} {l : List α} (nodup : (l.map f).Nodup)
    {a b : α} (ha : a ∈ l) (hb : b ∈ l) (same : f a = f b) : a = b := by
  induction l with
  | nil => cases ha
  | cons x rest ih =>
    obtain ⟨fresh, nodup⟩ := List.nodup_cons.mp nodup
    rcases List.mem_cons.mp ha with rfl | inRest
    · rcases List.mem_cons.mp hb with rfl | other
      · rfl
      · exact absurd (List.mem_map.mpr ⟨b, other, same.symm⟩) fresh
    · rcases List.mem_cons.mp hb with rfl | other
      · exact absurd (List.mem_map.mpr ⟨a, inRest, same⟩) fresh
      · exact ih nodup inRest other

private theorem signedWord {n : Nat} (h : n < 2^31) : (BitVec.ofNat 32 n).toInt = (n : Int) := by
  have exactNat : (BitVec.ofNat 32 n).toNat = n := by
    rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt (show n < 2^32 by omega)]
  rw [BitVec.toInt_eq_toNat_of_lt (by rw [exactNat]; omega), exactNat]

/-! ## What a role does with the indices its unit publishes -/

inductive Outcome where
  | exited (ran unread : List Nat)
  | blocked (ran : List Nat)
  deriving DecidableEq, Repr

/-- `while work.valid: body(work.item); work.advance()` over the indices a role's ring end
delivers in order. The first terminal index is received and ends the loop. -/
def roleLoop (total : Nat) : List Nat → Outcome
  | [] => .blocked []
  | index :: rest =>
    if index < total then
      match roleLoop total rest with
      | .exited ran unread => .exited (index :: ran) unread
      | .blocked ran => .blocked (index :: ran)
    else .exited [] rest

/-- What reaches the roles under a mapping that keeps `keep`: `_publish_kept` claims past a
dropped valid index without publishing it, and always publishes the terminal one. -/
def published (total : Nat) (keep : Nat → Bool) (indices : List Nat) : List Nat :=
  indices.filter fun i => decide (total ≤ i) || keep i

theorem roleLoop_terminal {total t : Nat} {work : List Nat} (valid : ∀ i ∈ work, i < total)
    (terminal : total ≤ t) : roleLoop total (work ++ [t]) = .exited work [] := by
  induction work with
  | nil => simp [roleLoop, Nat.not_lt.mpr terminal]
  | cons i rest ih =>
    simp [roleLoop, valid i (by simp), ih fun j hj => valid j (by simp [hj])]

/-! ## AtomicPersistent -/
namespace Atomic

/-- The next shared-memory operation of one unit's scheduler. `loaded` exists only in the
variant whose fetch and add are separate steps. -/
inductive Pc where
  | claiming | loaded (old : Nat) | reporting | resetClaims | resetFinished | done | trapped
  deriving DecidableEq, Repr

/-- The choices the proof depends on, so a control can change exactly one. -/
structure Variant where
  /-- `workspace[0]` when the launch starts. -/
  seed : Nat
  /-- `workspace[1]` when the launch starts. -/
  finishedSeed : Nat
  /-- Added to the fetched value: `problem.units()`. -/
  offset : Nat
  /-- The fetched `finished` value on which a reporter resets: `grid - 1`. -/
  resetAt : Nat
  /-- The fetch and the add are one step. -/
  atomic : Bool

/-- `_claim_atomic` and `_report_finished` on a zeroed workspace. -/
def faithful (grid : Nat) : Variant := ⟨0, 0, grid, grid - 1, true⟩

structure State where
  /-- `workspace[0]`. -/
  claims : Nat
  /-- `workspace[1]`. -/
  finished : Nat
  pc : Nat → Pc
  /-- Every `(unit, index)` returned by a claim, newest first. -/
  log : List (Nat × Nat)

/-- Unit `u` holds launch index `u`: it claims if that is valid and only reports otherwise. -/
def init (total grid : Nat) (v : Variant) : State where
  claims := v.seed
  finished := v.finishedSeed
  pc := fun u => if u < grid then (if u < total then .claiming else .reporting) else .done
  log := []

def claimed (total : Nat) (v : Variant) (s : State) (u old : Nat) : State :=
  { s with
    claims := old + 1
    pc := set s.pc u (if old + v.offset < total then .claiming else .reporting)
    log := (u, old + v.offset) :: s.log }

/-- Unit `u` performs its next operation. Units outside the grid and finished ones do nothing,
so a schedule is any list of unit numbers. -/
def step (total grid : Nat) (v : Variant) (s : State) (u : Nat) : State :=
  match s.pc u with
  | .claiming =>
    if v.atomic then claimed total v s u s.claims
    else { s with pc := set s.pc u (.loaded s.claims) }
  | .loaded old => claimed total v s u old
  | .reporting =>
    { s with
      finished := s.finished + 1
      pc := set s.pc u (if s.finished = v.resetAt then .resetClaims
        else if grid ≤ s.finished then .trapped else .done) }
  | .resetClaims => { s with claims := 0, pc := set s.pc u .resetFinished }
  | .resetFinished => { s with finished := 0, pc := set s.pc u .done }
  | .done | .trapped => s

def run (total grid : Nat) (v : Variant) (schedule : List Nat) : State :=
  schedule.foldl (step total grid v) (init total grid v)

/-- The indices unit `u` claimed, newest first. -/
def stream (log : List (Nat × Nat)) (u : Nat) : List Nat :=
  (log.filter (·.1 == u)).map Prod.snd

def isDone (pc : Pc) : Nat := if pc = .done then 1 else 0

def stopped (total u : Nat) (pc : Pc) : Nat := if u < total ∧ pc ≠ .claiming then 1 else 0

/-- Where the launch is in the counter's lifetime. While any unit claims or reports, `claims`
counts the claims and `finished` the reports; the last reporter then zeroes one word at a time. -/
inductive Phase (grid : Nat) (s : State) : Prop
  | running (claims : s.claims = s.log.length)
      (finished : s.finished = sum (fun u => isDone (s.pc u)) grid) (unfinished : s.finished < grid)
      (pcs : ∀ u, s.pc u = .claiming ∨ s.pc u = .reporting ∨ s.pc u = .done)
  | resetClaims (r : Nat) (claims : s.claims = s.log.length) (finished : s.finished = grid)
      (last : s.pc r = .resetClaims) (rest : ∀ u, u ≠ r → s.pc u = .done)
  | resetFinished (r : Nat) (claims : s.claims = 0) (finished : s.finished = grid)
      (last : s.pc r = .resetFinished) (rest : ∀ u, u ≠ r → s.pc u = .done)
  | clean (claims : s.claims = 0) (finished : s.finished = 0) (all : ∀ u, s.pc u = .done)

def StreamOk (total grid u : Nat) (claiming : Prop) (indices : List Nat) : Prop :=
  (claiming → ∀ i ∈ indices, i < total) ∧
  (¬ claiming → u < grid → u < total →
    ∃ t rest, indices = t :: rest ∧ total ≤ t ∧ ∀ i ∈ rest, i < total) ∧
  (total ≤ u → indices = [])

/-- What holds in every state reachable from a zeroed workspace. `logExact`: the `k`-th claim
returned `grid + k`. `terminals`: the claims past the last valid index are one per unit that
stopped claiming. -/
structure Inv (total grid : Nat) (s : State) : Prop where
  outside : ∀ u, grid ≤ u → s.pc u = .done
  claimingValid : ∀ u, s.pc u = .claiming → u < total
  logExact : s.log.map Prod.snd = (List.range' grid s.log.length).reverse
  logUnits : ∀ p ∈ s.log, p.1 < grid
  terminals : s.log.length - (total - grid) = sum (fun u => stopped total u (s.pc u)) grid
  streams : ∀ u, StreamOk total grid u (s.pc u = .claiming) (stream s.log u)
  phase : Phase grid s

theorem Phase.running_of {grid : Nat} {s : State} {u : Nat} (ph : Phase grid s)
    (h : s.pc u = .claiming ∨ s.pc u = .reporting) :
    s.claims = s.log.length ∧ s.finished = sum (fun u => isDone (s.pc u)) grid ∧
      s.finished < grid ∧ ∀ w, s.pc w = .claiming ∨ s.pc w = .reporting ∨ s.pc w = .done := by
  cases ph with
  | running claims finished unfinished pcs => exact ⟨claims, finished, unfinished, pcs⟩
  | resetClaims r _ _ last rest =>
    by_cases e : u = r
    · subst e; simp [last] at h
    · simp [rest u e] at h
  | resetFinished r _ _ last rest =>
    by_cases e : u = r
    · subst e; simp [last] at h
    · simp [rest u e] at h
  | clean _ _ all => simp [all u] at h

theorem Phase.known {grid : Nat} {s : State} (ph : Phase grid s) (u : Nat) :
    s.pc u ≠ .trapped ∧ ∀ old, s.pc u ≠ .loaded old := by
  cases ph with
  | running _ _ _ pcs => rcases pcs u with h | h | h <;> simp [h]
  | resetClaims r _ _ last rest =>
    by_cases e : u = r
    · subst e; simp [last]
    · simp [rest u e]
  | resetFinished r _ _ last rest =>
    by_cases e : u = r
    · subst e; simp [last]
    · simp [rest u e]
  | clean _ _ all => simp [all u]

theorem Inv.within {total grid : Nat} {s : State} (inv : Inv total grid s) {u : Nat}
    (busy : s.pc u ≠ .done) : u < grid :=
  Nat.lt_of_not_le fun h => busy (inv.outside u h)

/-- A step that touches neither the log nor any unit's claiming status. -/
theorem Inv.relabel {total grid : Nat} {s : State} (inv : Inv total grid s) {u : Nat} {v : Pc}
    (c f : Nat) (was : s.pc u ≠ .claiming) (busy : s.pc u ≠ .done) (now : v ≠ .claiming)
    (phase : Phase grid { s with claims := c, finished := f, pc := set s.pc u v }) :
    Inv total grid { s with claims := c, finished := f, pc := set s.pc u v } := by
  have within := inv.within busy
  have same : ∀ w, (set s.pc u v w = .claiming) = (s.pc w = .claiming) := by
    intro w
    by_cases e : w = u
    · subst e; simp [was, now]
    · rw [set_other _ _ e]
  refine ⟨?_, ?_, inv.logExact, inv.logUnits, ?_, ?_, phase⟩
  · intro w hw
    show set s.pc u v w = .done
    rw [set_other _ _ (by omega)]
    exact inv.outside w hw
  · intro w hw
    exact inv.claimingValid w ((same w).mp hw)
  · refine inv.terminals.trans (sum_congr fun w _ => ?_)
    show stopped total w (s.pc w) = stopped total w (set s.pc u v w)
    simp only [stopped, ne_eq, same w]
  · intro w
    show StreamOk total grid w (set s.pc u v w = .claiming) (stream s.log w)
    rw [same w]
    exact inv.streams w

theorem stream_cons (log : List (Nat × Nat)) (u index w : Nat) :
    stream ((u, index) :: log) w = if u = w then index :: stream log w else stream log w := by
  by_cases e : u = w <;> simp [stream, List.filter_cons, e]

theorem claimed_inv {total grid : Nat} {s : State} (inv : Inv total grid s) {u : Nat}
    (hpc : s.pc u = .claiming) : Inv total grid (claimed total (faithful grid) s u s.claims) := by
  obtain ⟨claims, finished, unfinished, pcs⟩ := inv.phase.running_of (.inl hpc)
  have within := inv.within (u := u) (by simp [hpc])
  have valid := inv.claimingValid u hpc
  have other : ∀ w next, w ≠ u → set s.pc u next w = s.pc w := fun w next e => set_other _ _ e
  simp only [claimed, faithful]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro w hw
    show set s.pc u _ w = .done
    rw [other w _ (by omega)]
    exact inv.outside w hw
  · intro w hw
    by_cases e : w = u
    · exact e ▸ valid
    · exact inv.claimingValid w ((other w _ e).symm.trans hw)
  · show (s.claims + grid) :: s.log.map Prod.snd = (List.range' grid (s.log.length + 1)).reverse
    rw [List.range'_concat, List.reverse_append, inv.logExact, claims]
    simp [Nat.add_comm]
  · intro p hp
    rcases List.mem_cons.mp hp with rfl | hp
    · exact within
    · exact inv.logUnits p hp
  · show s.log.length + 1 - (total - grid) = sum (fun w => stopped total w
      (set s.pc u (if s.claims + grid < total then Pc.claiming else Pc.reporting) w)) grid
    have old := inv.terminals
    have before : stopped total u (s.pc u) = 0 := by simp [stopped, hpc]
    by_cases lt : s.claims + grid < total
    · have moved := sum_set s.pc (stopped total) within Pc.claiming
      have after : stopped total u Pc.claiming = 0 := by simp [stopped]
      rw [if_pos lt]
      rw [before, after] at moved
      omega
    · have moved := sum_set s.pc (stopped total) within Pc.reporting
      have after : stopped total u Pc.reporting = 1 := by simp [stopped, valid]
      rw [if_neg lt]
      rw [before, after] at moved
      omega
  · intro w
    show StreamOk total grid w (set s.pc u _ w = .claiming)
      (stream ((u, s.claims + grid) :: s.log) w)
    rw [stream_cons]
    by_cases e : u = w
    · subst e
      obtain ⟨allValid, _, _⟩ := inv.streams u
      simp only [set_same, if_true]
      refine ⟨?_, ?_, fun h => absurd valid (by omega)⟩
      · intro stay i hi
        rcases List.mem_cons.mp hi with rfl | hi
        · by_cases lt : s.claims + grid < total
          · exact lt
          · simp [lt] at stay
        · exact allValid hpc i hi
      · intro leave _ _
        refine ⟨_, _, rfl, ?_, allValid hpc⟩
        by_cases lt : s.claims + grid < total
        · simp [lt] at leave
        · omega
    · simp only [e, if_false]
      rw [other w _ (Ne.symm e)]
      exact inv.streams w
  · refine .running ?_ ?_ unfinished ?_
    · show s.claims + 1 = s.log.length + 1
      rw [claims]
    · refine finished.trans (sum_congr fun w _ => ?_)
      show isDone (s.pc w) = isDone (set s.pc u _ w)
      by_cases e : w = u
      · subst e; rw [set_same, hpc]; split <;> rfl
      · rw [other w _ e]
    · intro w
      show set s.pc u _ w = .claiming ∨ set s.pc u _ w = .reporting ∨ set s.pc u _ w = .done
      by_cases e : w = u
      · subst e; rw [set_same]; split <;> simp
      · rw [other w _ e]; exact pcs w

section Steps
variable {total grid : Nat} {s : State} {u : Nat}

theorem step_claiming (hpc : s.pc u = .claiming) :
    step total grid (faithful grid) s u = claimed total (faithful grid) s u s.claims := by
  simp [step, hpc, faithful]

theorem step_reporting (hpc : s.pc u = .reporting) :
    step total grid (faithful grid) s u = { s with
      finished := s.finished + 1
      pc := set s.pc u (if s.finished = grid - 1 then .resetClaims
        else if grid ≤ s.finished then .trapped else .done) } := by
  simp [step, hpc, faithful]

theorem step_resetClaims (hpc : s.pc u = .resetClaims) (v : Variant) :
    step total grid v s u = { s with claims := 0, pc := set s.pc u .resetFinished } := by
  simp [step, hpc]

theorem step_resetFinished (hpc : s.pc u = .resetFinished) (v : Variant) :
    step total grid v s u = { s with finished := 0, pc := set s.pc u .done } := by
  simp [step, hpc]

theorem step_done (hpc : s.pc u = .done) (v : Variant) : step total grid v s u = s := by
  simp [step, hpc]

end Steps

theorem step_inv {total grid : Nat} {s : State} (inv : Inv total grid s) (u : Nat) :
    Inv total grid (step total grid (faithful grid) s u) := by
  cases hpc : s.pc u with
  | claiming => rw [step_claiming hpc]; exact claimed_inv inv hpc
  | loaded old => exact absurd hpc ((inv.phase.known u).2 old)
  | trapped => exact absurd hpc (inv.phase.known u).1
  | done => rw [step_done hpc]; exact inv
  | reporting =>
    obtain ⟨claims, finished, unfinished, pcs⟩ := inv.phase.running_of (.inr hpc)
    have within := inv.within (u := u) (by simp [hpc])
    have counted := sum_set s.pc (fun _ => isDone) within .done
    have before : isDone (s.pc u) = 0 := by simp [isDone, hpc]
    have after : isDone Pc.done = 1 := rfl
    rw [before, after] at counted
    rw [step_reporting hpc]
    refine inv.relabel (u := u) _ _ (by simp [hpc]) (by simp [hpc])
      (by split <;> (try split) <;> simp) ?_
    by_cases last : s.finished = grid - 1
    · rw [if_pos last]
      refine .resetClaims u claims (by show s.finished + 1 = grid; omega) (set_same _ _ _) ?_
      intro w e
      show set s.pc u _ w = .done
      rw [set_other _ _ e]
      by_cases out : grid ≤ w
      · exact inv.outside w out
      · have full := sum_full (f := fun w => isDone (set s.pc u .done w)) (n := grid)
          (fun w _ => by simp only [isDone]; split <;> omega)
          (by omega) w (by omega)
        simp only [isDone, set_other _ _ e] at full
        by_cases d : s.pc w = .done
        · exact d
        · simp [d] at full
    · have notTrap : ¬ grid ≤ s.finished := by omega
      rw [if_neg last, if_neg notTrap]
      refine .running claims ?_ (by show s.finished + 1 < grid; omega) ?_
      · show s.finished + 1 = sum (fun w => isDone (set s.pc u .done w)) grid
        omega
      · intro w
        show set s.pc u .done w = .claiming ∨ set s.pc u .done w = .reporting ∨
          set s.pc u .done w = .done
        by_cases e : w = u
        · subst e; simp
        · rw [set_other _ _ e]; exact pcs w
  | resetClaims =>
    rw [step_resetClaims hpc]
    refine inv.relabel (u := u) _ _ (by simp [hpc]) (by simp [hpc]) (by simp) ?_
    cases inv.phase with
    | running _ _ _ pcs => rcases pcs u with h | h | h <;> simp [hpc] at h
    | resetClaims r _ finished last rest =>
      have e : u = r := Classical.byContradiction fun e => by simp [rest u e] at hpc
      subst e
      exact .resetFinished u rfl finished (set_same _ _ _)
        fun w e => (set_other _ _ e).trans (rest w e)
    | resetFinished r _ _ last rest =>
      by_cases e : u = r
      · subst e; simp [last] at hpc
      · simp [rest u e] at hpc
    | clean _ _ all => simp [all u] at hpc
  | resetFinished =>
    rw [step_resetFinished hpc]
    refine inv.relabel (u := u) _ _ (by simp [hpc]) (by simp [hpc]) (by simp) ?_
    cases inv.phase with
    | running _ _ _ pcs => rcases pcs u with h | h | h <;> simp [hpc] at h
    | resetClaims r _ _ last rest =>
      by_cases e : u = r
      · subst e; simp [last] at hpc
      · simp [rest u e] at hpc
    | resetFinished r claims _ last rest =>
      have e : u = r := Classical.byContradiction fun e => by simp [rest u e] at hpc
      subst e
      refine .clean claims rfl fun w => ?_
      show set s.pc u .done w = .done
      by_cases e : w = u
      · subst e; simp
      · exact (set_other _ _ e).trans (rest w e)
    | clean _ _ all => simp [all u] at hpc

theorem init_inv (total grid : Nat) : Inv total grid (init total grid (faithful grid)) := by
  have pc : ∀ u, (init total grid (faithful grid)).pc u =
      if u < grid then (if u < total then Pc.claiming else .reporting) else .done := fun _ => rfl
  refine ⟨?_, ?_, rfl, ?_, ?_, ?_, ?_⟩
  · intro u hu
    rw [pc, if_neg (by omega)]
  · intro u hu
    rw [pc] at hu
    by_cases a : u < grid <;> by_cases b : u < total <;> simp [a, b] at hu ⊢
  · intro p hp
    cases hp
  · show 0 - (total - grid) = _
    rw [sum_congr (g := fun _ => 0), sum_const]
    · omega
    · intro u hu
      rw [pc]
      by_cases b : u < total <;> simp [stopped, hu, b]
  · intro u
    refine ⟨fun _ i hi => (nomatch hi), fun busy a b => ?_, fun _ => rfl⟩
    exact absurd (by rw [pc]; simp [a, b]) busy
  · by_cases none : grid = 0
    · exact .clean rfl rfl fun u => by rw [pc, if_neg (by omega)]
    · refine .running rfl ?_ (by show 0 < grid; omega) fun u => ?_
      · show 0 = _
        rw [sum_congr (g := fun _ => 0), sum_const]
        · omega
        · intro u hu
          rw [pc]
          by_cases b : u < total <;> simp [isDone, hu, b]
      · rw [pc]
        by_cases a : u < grid <;> by_cases b : u < total <;> simp [a, b]

theorem foldl_inv {total grid : Nat} (schedule : List Nat) {s : State} (inv : Inv total grid s) :
    Inv total grid (schedule.foldl (step total grid (faithful grid)) s) := by
  induction schedule generalizing s with
  | nil => exact inv
  | cons u rest ih => exact ih (step_inv inv u)

/-- Every state of every interleaving from a zeroed workspace. -/
theorem reachable (total grid : Nat) (schedule : List Nat) :
    Inv total grid (run total grid (faithful grid) schedule) :=
  foldl_inv schedule (init_inv total grid)

section Consequences
variable {total grid : Nat} {s : State}

theorem Inv.stoppedBound (_ : Inv total grid s) (pc : Nat → Pc) :
    sum (fun u => stopped total u (pc u)) grid ≤ min grid total := by
  rw [← sum_below]
  refine sum_mono fun u _ => ?_
  by_cases lt : u < total <;> simp only [stopped, lt, true_and, false_and, if_false, if_true]
  · split <;> omega
  · omega

theorem Inv.claimCount (inv : Inv total grid s) : s.log.length ≤ total := by
  have := inv.stoppedBound s.pc
  have := inv.terminals
  omega

/-- A scheduler that may still claim has not seen the last valid index returned. -/
theorem Inv.room (inv : Inv total grid s) {u : Nat} (hpc : s.pc u = .claiming) :
    s.claims = s.log.length ∧ s.log.length < total := by
  have within := inv.within (u := u) (by simp [hpc])
  have valid := inv.claimingValid u hpc
  have moved := sum_set s.pc (stopped total) within .reporting
  have before : stopped total u (s.pc u) = 0 := by simp [stopped, hpc]
  have after : stopped total u .reporting = 1 := by simp [stopped, valid]
  rw [before, after] at moved
  have := inv.stoppedBound (set s.pc u .reporting)
  have := inv.terminals
  exact ⟨(inv.phase.running_of (.inl hpc)).1, by omega⟩

theorem Inv.counters (inv : Inv total grid s) : s.claims ≤ total ∧ s.finished ≤ grid := by
  have := inv.claimCount
  cases inv.phase with
  | running claims _ unfinished _ => omega
  | resetClaims _ claims finished _ _ => omega
  | resetFinished _ claims finished _ _ => omega
  | clean claims finished _ => omega

theorem Inv.noTrap (inv : Inv total grid s) (u : Nat) : s.pc u ≠ .trapped :=
  (inv.phase.known u).1

end Consequences

/-- The valid indices proposed so far: each unit's launch index, then the claims in the order
of the atomic increments. -/
def proposedValid (total grid : Nat) (s : State) : List Nat :=
  (List.range grid ++ (s.log.map Prod.snd).reverse).filter (· < total)

/-- The indices unit `u`'s scheduler proposed, oldest first: its launch index, then its claims. -/
def proposed (s : State) (u : Nat) : List Nat := u :: (stream s.log u).reverse

theorem mem_stream {log : List (Nat × Nat)} {u w : Nat} : w ∈ stream log u ↔ (u, w) ∈ log := by
  simp [stream]

theorem mem_proposed {s : State} {u w : Nat} : w ∈ proposed s u ↔ w = u ∨ (u, w) ∈ s.log := by
  simp [proposed, mem_stream]

section Results
variable {total grid : Nat} {s : State}

theorem Inv.chronological (inv : Inv total grid s) :
    List.range grid ++ (s.log.map Prod.snd).reverse = List.range' 0 (grid + s.log.length) := by
  rw [inv.logExact, List.reverse_reverse, List.range_eq_range']
  simpa using List.range'_append_1 (s := 0) (m := grid) (n := s.log.length)

/-- Safety in every reachable state: no valid index has been proposed twice. -/
theorem Inv.neverTwice (inv : Inv total grid s) : (proposedValid total grid s).Nodup := by
  rw [proposedValid, inv.chronological]
  exact List.Nodup.sublist List.filter_sublist List.nodup_range'

theorem Inv.completed (inv : Inv total grid s) (gridPos : 0 < grid) (all : ∀ u, s.pc u = .done) :
    s.claims = 0 ∧ s.finished = 0 ∧ s.log.length = total := by
  have len : s.log.length = total := by
    have bound := sum_below total grid
    have eq : sum (fun u => stopped total u (s.pc u)) grid =
        sum (fun u => if u < total then 1 else 0) grid :=
      sum_congr fun u _ => by simp [stopped, all u]
    have := inv.terminals
    omega
  cases inv.phase with
  | running _ finished unfinished _ =>
    rw [sum_congr (g := fun _ => 1) (fun u _ => by simp [isDone, all u]), sum_const] at finished
    omega
  | resetClaims r _ _ last _ => simp [all r] at last
  | resetFinished r _ _ last _ => simp [all r] at last
  | clean claims finished _ => exact ⟨claims, finished, len⟩

theorem Inv.exactlyOnce (inv : Inv total grid s) (gridPos : 0 < grid)
    (all : ∀ u, s.pc u = .done) : proposedValid total grid s = List.range total := by
  rw [proposedValid, inv.chronological, (inv.completed gridPos all).2.2, filter_lt_range',
    List.range_eq_range']
  congr 1
  omega

theorem Inv.claimRange (inv : Inv total grid s) {v w : Nat} (h : (v, w) ∈ s.log) :
    grid ≤ w ∧ w < grid + s.log.length := by
  have : w ∈ s.log.map Prod.snd := List.mem_map.mpr ⟨(v, w), h, rfl⟩
  rw [inv.logExact] at this
  simpa using this

/-- Every valid index was proposed to exactly one launched unit. -/
theorem Inv.oneOwner (inv : Inv total grid s) (gridPos : 0 < grid) (all : ∀ u, s.pc u = .done)
    {w : Nat} (hw : w < total) :
    ∃ u, u < grid ∧ w ∈ proposed s u ∧ ∀ v, v < grid → w ∈ proposed s v → v = u := by
  have len := (inv.completed gridPos all).2.2
  by_cases low : w < grid
  · refine ⟨w, low, by simp [proposed], fun v _ hv => ?_⟩
    rcases mem_proposed.mp hv with rfl | hv
    · rfl
    · have := (inv.claimRange hv).1
      omega
  · have claimed : w ∈ s.log.map Prod.snd := by
      rw [inv.logExact]
      simp
      omega
    obtain ⟨⟨u, w'⟩, hp, rfl⟩ := List.mem_map.mp claimed
    refine ⟨u, inv.logUnits _ hp, mem_proposed.mpr (.inr hp), fun v hv hm => ?_⟩
    rcases mem_proposed.mp hm with same | hm
    · simp only at same low
      omega
    · have nodup : (s.log.reverse.map Prod.snd).Nodup := by
        rw [List.map_reverse, inv.logExact, List.reverse_reverse]
        exact List.nodup_range'
      exact congrArg Prod.fst
        (eq_of_nodup_map nodup (List.mem_reverse.mpr hm) (List.mem_reverse.mpr hp) rfl)

theorem published_terminal {total t : Nat} {work : List Nat} (keep : Nat → Bool)
    (valid : ∀ i ∈ work, i < total) (terminal : total ≤ t) :
    roleLoop total (published total keep (work ++ [t])) = .exited (work.filter keep) [] := by
  have kept : work.filter (fun i => decide (total ≤ i) || keep i) = work.filter keep :=
    List.filter_congr fun i hi => by simp [Nat.not_le.mpr (valid i hi)]
  rw [published, List.filter_append, kept]
  simp only [List.filter_cons, terminal, decide_true, Bool.true_or, if_true, List.filter_nil]
  exact roleLoop_terminal (fun i hi => valid i (List.mem_filter.mp hi).1) terminal

/-- Once a scheduler stops claiming, the indices it proposed are valid ones followed by exactly
one terminal index. A role that receives the published ones in order runs the kept work, exits,
and leaves nothing unread. Dropped indices were proposed and run by no role. -/
theorem Inv.rolesExit (inv : Inv total grid s) {u : Nat} (within : u < grid)
    (stopped : s.pc u ≠ .claiming) (keep : Nat → Bool) :
    ∃ work t, proposed s u = work ++ [t] ∧ (∀ i ∈ work, i < total) ∧ total ≤ t ∧
      roleLoop total (published total keep (proposed s u)) = .exited (work.filter keep) [] := by
  obtain ⟨_, shape, none⟩ := inv.streams u
  have close : ∀ work t, proposed s u = work ++ [t] → (∀ i ∈ work, i < total) → total ≤ t →
      ∃ work t, proposed s u = work ++ [t] ∧ (∀ i ∈ work, i < total) ∧ total ≤ t ∧
        roleLoop total (published total keep (proposed s u)) = .exited (work.filter keep) [] :=
    fun work t eq valid terminal =>
      ⟨work, t, eq, valid, terminal, eq ▸ published_terminal keep valid terminal⟩
  by_cases lt : u < total
  · obtain ⟨t, rest, eq, terminal, valid⟩ := shape stopped within lt
    refine close (u :: rest.reverse) t (by simp [proposed, eq]) (fun i hi => ?_) terminal
    rcases List.mem_cons.mp hi with rfl | hi
    · exact lt
    · exact valid i (List.mem_reverse.mp hi)
  · exact close [] u (by simp [proposed, none (by omega)]) (fun i hi => nomatch hi) (by omega)

/-- `old + units` and the `valid` comparison in Int32 agree with the model wherever a claim can
happen, given the launch bound `IndexSchedule.index_limit`. -/
theorem Inv.int32Claim (inv : Inv total grid s) (admitted : total + grid - 1 < 2^31) {u : Nat}
    (hpc : s.pc u = .claiming) :
    (BitVec.ofNat 32 s.claims + BitVec.ofNat 32 grid).toInt = ((s.claims + grid : Nat) : Int) ∧
      ((BitVec.ofNat 32 s.claims + BitVec.ofNat 32 grid).toInt < (BitVec.ofNat 32 total).toInt ↔
        s.claims + grid < total) := by
  obtain ⟨claims, room⟩ := inv.room hpc
  have within := inv.within (u := u) (by simp [hpc])
  have exactIndex := signedWord (show s.claims + grid < 2^31 by omega)
  have exactTotal := signedWord (show total < 2^31 by omega)
  rw [← BitVec.ofNat_add, exactIndex, exactTotal]
  exact ⟨rfl, Int.ofNat_lt⟩

/-! Progress of the claim protocol itself: no step waits for another unit. -/

def rank : Pc → Nat
  | .claiming | .loaded _ => 4
  | .reporting => 3
  | .resetClaims => 2
  | .resetFinished => 1
  | .done | .trapped => 0

def fuel (total grid : Nat) (s : State) : Nat :=
  (total - s.log.length) + sum (fun u => rank (s.pc u)) grid

theorem Inv.step_fuel (inv : Inv total grid s) {u : Nat} (busy : s.pc u ≠ .done) :
    fuel total grid (step total grid (faithful grid) s u) < fuel total grid s := by
  have moved := fun v => sum_set s.pc (fun _ => rank) (inv.within busy) v
  cases hpc : s.pc u with
  | done => exact absurd hpc busy
  | loaded old => exact absurd hpc ((inv.phase.known u).2 old)
  | trapped => exact absurd hpc (inv.phase.known u).1
  | claiming =>
    have room := (inv.room hpc).2
    have moved := moved (if s.claims + grid < total then Pc.claiming else Pc.reporting)
    have top : rank (s.pc u) = 4 := by rw [hpc]; rfl
    have next : rank (if s.claims + grid < total then Pc.claiming else Pc.reporting) ≤ 4 := by
      split <;> decide
    rw [step_claiming hpc]
    show total - (s.log.length + 1) + sum (fun w => rank (set s.pc u
      (if s.claims + grid < total then Pc.claiming else Pc.reporting) w)) grid <
        total - s.log.length + sum (fun w => rank (s.pc w)) grid
    omega
  | reporting =>
    have moved := moved (if s.finished = grid - 1 then Pc.resetClaims
      else if grid ≤ s.finished then .trapped else .done)
    have top : rank (s.pc u) = 3 := by rw [hpc]; rfl
    have next : rank (if s.finished = grid - 1 then Pc.resetClaims
        else if grid ≤ s.finished then .trapped else .done) < 3 := by
      split <;> (try split) <;> decide
    rw [step_reporting hpc]
    show total - s.log.length + sum (fun w => rank (set s.pc u (if s.finished = grid - 1
      then Pc.resetClaims else if grid ≤ s.finished then .trapped else .done) w)) grid <
        total - s.log.length + sum (fun w => rank (s.pc w)) grid
    omega
  | resetClaims =>
    have moved := moved .resetFinished
    have top : rank (s.pc u) = 2 := by rw [hpc]; rfl
    have next : rank .resetFinished = 1 := rfl
    rw [step_resetClaims hpc]
    show total - s.log.length + sum (fun w => rank (set s.pc u .resetFinished w)) grid <
      total - s.log.length + sum (fun w => rank (s.pc w)) grid
    omega
  | resetFinished =>
    have moved := moved .done
    have top : rank (s.pc u) = 1 := by rw [hpc]; rfl
    have next : rank .done = 0 := rfl
    rw [step_resetFinished hpc]
    show total - s.log.length + sum (fun w => rank (set s.pc u .done w)) grid <
      total - s.log.length + sum (fun w => rank (s.pc w)) grid
    omega

end Results

/-- Scheduled steps that did something. -/
def effective (total grid : Nat) (s : State) : List Nat → Nat
  | [] => 0
  | u :: rest =>
    (if s.pc u = .done then 0 else 1) +
      effective total grid (step total grid (faithful grid) s u) rest

theorem effective_fuel {total grid : Nat} (schedule : List Nat) {s : State}
    (inv : Inv total grid s) : effective total grid s schedule ≤ fuel total grid s := by
  induction schedule generalizing s with
  | nil => exact Nat.zero_le _
  | cons u rest ih =>
    have next := ih (step_inv inv u)
    simp only [effective]
    by_cases idle : s.pc u = .done
    · rw [step_done idle] at next ⊢
      simp only [idle, if_true]
      omega
    · have := inv.step_fuel idle
      simp only [idle, if_false]
      omega

/-! ### The statements about launches -/

section Launch
variable {total grid : Nat}

/-- **Exactly once, for every interleaving.** When every scheduler has finished, the valid
indices proposed are `0, …, total - 1`, each once, and the workspace is zero again. -/
theorem exactlyOnce (gridPos : 0 < grid) (schedule : List Nat)
    (complete : ∀ u, (run total grid (faithful grid) schedule).pc u = .done) :
    proposedValid total grid (run total grid (faithful grid) schedule) = List.range total ∧
      (run total grid (faithful grid) schedule).claims = 0 ∧
      (run total grid (faithful grid) schedule).finished = 0 :=
  have inv := reachable total grid schedule
  have done := inv.completed gridPos complete
  ⟨inv.exactlyOnce gridPos complete, done.1, done.2.1⟩

/-- **No repeat and no trap in any prefix.** -/
theorem neverTwice (schedule : List Nat) :
    (proposedValid total grid (run total grid (faithful grid) schedule)).Nodup ∧
      ∀ u, (run total grid (faithful grid) schedule).pc u ≠ .trapped :=
  ⟨(reachable total grid schedule).neverTwice, (reachable total grid schedule).noTrap⟩

/-- **Bounded work.** Over any schedule, at most `total + 4 * grid` steps change anything, and a
scheduled unit that has not finished always takes one. -/
theorem waitFree (schedule : List Nat) :
    effective total grid (init total grid (faithful grid)) schedule ≤ total + 4 * grid := by
  refine Nat.le_trans (effective_fuel schedule (init_inv total grid)) ?_
  have : sum (fun u => rank ((init total grid (faithful grid)).pc u)) grid ≤
      sum (fun _ => 4) grid :=
    sum_mono fun u _ => by cases (init total grid (faithful grid)).pc u <;> simp [rank]
  rw [sum_const] at this
  simp only [fuel]
  omega

/-- **Completion is always in reach.** Every prefix extends to a schedule in which all
schedulers have finished, so the hypothesis of `exactlyOnce` is satisfiable from any state. -/
theorem canFinish (schedule : List Nat) :
    ∃ rest, ∀ u, (run total grid (faithful grid) (schedule ++ rest)).pc u = .done := by
  suffices bounded : ∀ n schedule, fuel total grid (run total grid (faithful grid) schedule) ≤ n →
      ∃ rest, ∀ u, (run total grid (faithful grid) (schedule ++ rest)).pc u = .done from
    bounded _ schedule (Nat.le_refl _)
  intro n
  induction n with
  | zero =>
    intro schedule small
    refine ⟨[], fun u => Classical.byContradiction fun busy => ?_⟩
    have := (reachable total grid schedule).step_fuel (by simpa using busy)
    omega
  | succ n ih =>
    intro schedule small
    by_cases all : ∀ u, (run total grid (faithful grid) schedule).pc u = .done
    · exact ⟨[], by simpa using all⟩
    · obtain ⟨u, busy⟩ := Classical.not_forall.mp all
      have less := (reachable total grid schedule).step_fuel busy
      have next : run total grid (faithful grid) (schedule ++ [u]) =
          step total grid (faithful grid) (run total grid (faithful grid) schedule) u := by
        simp [run, List.foldl_append]
      obtain ⟨rest, done⟩ := ih (schedule ++ [u]) (by rw [next]; omega)
      exact ⟨u :: rest, by simpa [List.append_assoc] using done⟩

end Launch

/-! ### Controls

Each mutant is the same machine with one field of the faithful variant changed. -/

def workspace (s : State) : Nat × Nat := (s.claims, s.finished)

def allDone (grid : Nat) (s : State) : Bool := (List.range grid).all fun u => s.pc u = .done

/-- Two interleavings of five items on two units: different owners, the same exact cover, and a
zeroed workspace afterwards. -/
theorem interleavings_agree :
    let greedy := run 5 2 (faithful 2) [0, 0, 0, 0, 1, 0, 1, 1, 1]
    let fair := run 5 2 (faithful 2) [0, 1, 0, 1, 0, 1, 0, 0, 0]
    proposed greedy 0 = [0, 2, 3, 4, 5] ∧ proposed greedy 1 = [1, 6] ∧
      proposed fair 0 = [0, 2, 4, 6] ∧ proposed fair 1 = [1, 3, 5] ∧
      proposedValid 5 2 greedy = [0, 1, 2, 3, 4] ∧ proposedValid 5 2 fair = [0, 1, 2, 3, 4] ∧
      workspace greedy = (0, 0) ∧ workspace fair = (0, 0) ∧
      allDone 2 greedy = true ∧ allDone 2 fair = true := by decide

/-- Without atomicity both units read counter 0, both get index 2, and one increment is lost. -/
theorem split_fetch_add_repeats :
    let s := run 5 2 { faithful 2 with atomic := false } [0, 1, 0, 1]
    proposedValid 5 2 s = [0, 1, 2, 2] ∧ s.claims = 1 := by decide

/-- Without `+ units` the first claim returns unit 0's launch index. -/
theorem missing_offset_repeats :
    proposedValid 5 2 (run 5 2 { faithful 2 with offset := 0 } [0]) = [0, 1, 0] := by decide

/-- A workspace that starts at `[1, 0]`: one unit, two items. Item 1 is never proposed, no trap
fires, and the launch still leaves `[0, 0]` behind. -/
theorem dirty_claims_lose_work_silently :
    let s := run 2 1 { faithful 1 with seed := 1 } [0, 0, 0, 0]
    proposedValid 2 1 s = [0] ∧ allDone 1 s = true ∧ workspace s = (0, 0) := by decide

/-- A stale `finished` word makes the first reporter reset the counter while unit 1 still
claims: index 2 is proposed twice. With one unit the same seed traps instead. -/
theorem dirty_finished_repeats_or_traps :
    proposedValid 5 2 (run 5 2 { faithful 2 with finishedSeed := 1 } [0, 0, 0, 0, 0, 0, 1]) =
        [0, 1, 2, 3, 4, 2] ∧
      (run 1 1 { faithful 1 with finishedSeed := 1 } [0, 0]).pc 0 = .trapped := by decide

/-- Resetting on the first report instead of the last has the same effect from a clean seed. -/
theorem early_reset_repeats :
    proposedValid 5 2 (run 5 2 { faithful 2 with resetAt := 0 } [0, 0, 0, 0, 0, 0, 1]) =
      [0, 1, 2, 3, 4, 2] := by decide

/-- One past the launch bound, the last terminal claim wraps negative and tests as valid. -/
theorem width_bound_is_tight :
    let total := 2^31 - 1
    let old := total - 1
    total + 2 - 1 = 2^31 ∧ ¬ old + 2 < total ∧
      (BitVec.ofNat 32 old + BitVec.ofNat 32 2).toInt < (BitVec.ofNat 32 total).toInt := by decide

/-- Why one scheduler claims and the roles receive: let two roles of one CTA (`units = 1`) each
call the counter. Every claim is still distinct, but with three items the first role runs
`[0, 1]` and the second `[0, 2]`. -/
theorem claims_per_role_disagree :
    let s := run 3 2 { faithful 2 with offset := 1 } [0, 1, 0, 1]
    (s.log.map Prod.snd).reverse = [1, 2, 3, 4] ∧
      roleLoop 3 (0 :: (stream s.log 0).reverse) = .exited [0, 1] [] ∧
      roleLoop 3 (0 :: (stream s.log 1).reverse) = .exited [0, 2] [] := by decide

/-- A unit that publishes no terminal index leaves its roles waiting; one that publishes after
it leaves an item unread. -/
theorem terminal_is_published_once :
    roleLoop 3 [0, 1] = .blocked [0, 1] ∧ roleLoop 3 [0, 3, 1] = .exited [0] [1] := by decide

end Atomic

end Warpdrive.DynamicWork
