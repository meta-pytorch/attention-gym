import Warpdrive.Cert.Compose
import Warpdrive.Cert.Controls

/-! # Controls for the coupled machine

`play` executes a schedule of lanes and deliveries, and `play_reach` maps it to `Compose.Reach`. `wraps` wraps its ring
twice with two leases in flight, and its arrivals land out of order. `laps_with_accesses` also uses the stages. Each mutant
drops one hypothesis of `every_take_granted` and reaches a wait that passes without its grant. -/
namespace Warpdrive.Cert.Compose.Controls
open FencePolicy (Side Mech)
open RingFifo (Barrier)
open Cert.Controls (parts seek mem_parts)

/-- The documented phase rule, with a wait on the current phase's parity failing. -/
def words : Barrier := ⟨fun completed operand => completed % 2 ≠ operand, fun _ _ _ _ => Iff.rfl⟩

/-! ## Executing a schedule -/

def wholeB (V : View) (tr : List Event) (s : Side) (x : Seat) (p : Part) (n : Nat) : Bool :=
  (parts V).all fun q => decide (payer x q ≠ payer x p) || tr.any fun e => e.act == .close s && e.who == q && e.epoch == n

theorem live_of_parts {V : View} {p : Part} (h : p ∈ parts V) : V.live p := by
  simp only [parts, List.mem_flatMap, List.mem_range, List.mem_map] at h
  obtain ⟨r, _, c, cm, l, lt, rfl⟩ := h
  exact ⟨cm, lt⟩

theorem whole_iff {V : View} {tr s x p n} : wholeB V tr s x p n = true ↔ Whole V tr s x p n := by
  simp only [wholeB, List.all_eq_true, Bool.or_eq_true, decide_eq_true_eq, List.any_eq_true, Bool.and_eq_true, beq_iff_eq]
  constructor
  · intro h q live e
    rcases h q (mem_parts live) with ne | ⟨y, m, ⟨a, b⟩, c⟩
    · exact absurd e ne
    · exact ⟨y, m, a, b, c⟩
  · intro h q m
    by_cases e : payer x q = payer x p
    · obtain ⟨y, ym, a, b, c⟩ := h q (live_of_parts m) e; exact .inr ⟨y, ym, ⟨a, b⟩, c⟩
    · exact .inl e

def act (V : View) (st : State) (p : Part) (o : Op) (k : List Stmt) : Option State :=
  match o with
  | .take sd => match (V.chan.seats sd).find? (·.role == p.role) with
    | none => none
    | some x =>
      let n := x.first + x.stride * st.run.taken sd p
      let c := cursor V.chan.depth (parity sd) n
      if st.done sd.flip p.cta c.1 % 2 ≠ c.2 ∨ sd = .producer ∧ n < V.chan.depth then
        some { st with run := taking st.run p k sd n } else none
  | .close sd i => match (st.run.held sd p)[i]?, (V.chan.seats sd).find? (·.role == p.role) with
    | some n, some x =>
      if wholeB V (closing st.run p k sd i n).tr sd x p n then some { st with
        run := closing st.run p k sd i n
        flying := (V.chan.sent sd p.cta).map (fun r =>
          ⟨sd, r, n % V.chan.depth, n / V.chan.depth, payer x p⟩) ++ st.flying }
      else some { st with run := closing st.run p k sd i n }
    | _, _ => none
  | .retire sd i => if i < (st.run.held sd p).length then
      some { st with run := { st.run.goto p k with held := upd st.run.held sd p ((st.run.held sd p).eraseIdx i) } } else none
  | .use sd i e => match (st.run.held sd p)[i]? with
    | some n => some { st with run := (st.run.goto p k).log p (.use sd e) n }
    | none => none
  | .fence f => some { st with run := (st.run.goto p k).log p (.fence f) 0 }

/-- A lane's next `n` operations with its loop and branch answers, or the delivery of the `i`-th arrival in flight. -/
inductive Move where
  | lane (p : Part) (n : Nat) (turns : List Bool)
  | land (i : Nat)

def turn (V : View) (p : Part) : Nat → List Bool → State → Option State
  | 0, _, st => some st
  | n + 1, ts, st => match seek 64 ts (st.run.cont p) with
    | none => none
    | some (ts, o, k) => match act V st p o k with
      | none => none
      | some su => turn V p n ts su

def move (V : View) (size : Completions) (st : State) : Move → Option State
  | .lane p n ts => turn V p n ts st
  | .land i => match st.flying[i]? with
    | some t => some (st.land size t (st.flying.take i ++ st.flying.drop (i + 1)))
    | none => none

def play (V : View) (size : Completions) (ms : List Move) : Option State :=
  ms.foldlM (move V size) { run := Cert.Controls.start V }

section Sound
variable {V : View} {size : Completions}

theorem seek_local {n ts k ts' o k'} (h : seek n ts k = some (ts', o, k')) {st : State} {p}
    (r : Reach V words size st) (c : st.run.cont p = k) : ∃ s : Cert.State, Reach V words size { st with run := s } ∧
      Local (s.cont p) (some o) k' ∧ s.taken = st.run.taken ∧ s.held = st.run.held ∧ s.tr = st.run.tr ∧
      s.goto p k' = st.run.goto p k' := by
  induction n generalizing ts k st with
  | zero => cases h
  | succ n ih =>
    have go : ∀ {ts k2}, Local k none k2 → seek n ts k2 = some (ts', o, k') → ∃ s : Cert.State,
        Reach V words size { st with run := s } ∧ Local (s.cont p) (some o) k' ∧ s.taken = st.run.taken ∧
        s.held = st.run.held ∧ s.tr = st.run.tr ∧ s.goto p k' = st.run.goto p k' := by
      intro ts k2 l h
      obtain ⟨s, rs, ls, a, b, c', d⟩ := ih h (.step r (.tau (c ▸ l))) (by simp [State.goto])
      refine ⟨s, rs, ls, a, b, c', d.trans ?_⟩
      simp only [State.goto, Cert.State.mk.injEq, and_true]; funext q; split <;> rfl
    cases k with
    | nil => simp [seek] at h
    | cons a k => cases a with
      | skip => exact go (ts := ts) .skip (by simpa only [seek] using h)
      | seq a b => exact go (ts := ts) .seq (by simpa only [seek] using h)
      | op o' => simp only [seek, Option.some.injEq, Prod.mk.injEq] at h; obtain ⟨_, rfl, rfl⟩ := h
                 exact ⟨st.run, r, c ▸ .op, rfl, rfl, rfl, rfl⟩
      | loop b => cases ts with
        | nil => cases h
        | cons t ts => cases t with
          | true => exact go .iter h
          | false => exact go .exit h
      | branch a b => cases ts with
        | nil => cases h
        | cons t ts => cases t with
          | true => exact go .left h
          | false => exact go .right h

theorem act_step {st su : State} {s : Cert.State} {p o k} (h : act V st p o k = some su)
    (l : Local (s.cont p) (some o) k) (a : s.taken = st.run.taken) (b : s.held = st.run.held)
    (d : s.goto p k = st.run.goto p k) : Step V words size { st with run := s } su := by
  have took : ∀ sd n, taking st.run p k sd n = taking s p k sd n := fun _ _ => by simp only [taking, a, b, d]
  have shut : ∀ sd i n, closing st.run p k sd i n = closing s p k sd i n := fun _ _ _ => by simp only [closing, b, d]
  cases o with
  | take sd =>
    simp only [act] at h
    split at h
    · cases h
    · rename_i x sx
      split at h <;> simp only [Option.some.injEq, reduceCtorEq] at h
      rename_i g; subst h
      rw [took]
      exact .take (st := { st with run := s }) l (List.mem_of_find?_eq_some sx) (by simpa using List.find?_some sx)
        (by rw [a]) g
  | close sd i =>
    simp only [act] at h
    split at h
    · rename_i n x g sx
      have xm := List.mem_of_find?_eq_some sx
      have xr : x.role = p.role := by simpa using List.find?_some sx
      rw [← b] at g
      split at h <;> rename_i w <;> simp only [Option.some.injEq] at h <;> subst h <;> rw [shut] at w ⊢
      · exact .arrive (st := { st with run := s }) l g xm xr (whole_iff.mp w)
      · exact .close (st := { st with run := s }) l g xm xr fun h => w (whole_iff.mpr h)
    · cases h
  | retire sd i =>
    simp only [act] at h
    split at h <;> simp only [Option.some.injEq, reduceCtorEq] at h
    rename_i g; subst h
    rw [← b, ← d]; exact .retire (st := { st with run := s }) l (by rw [b]; exact g)
  | use sd i e =>
    simp only [act] at h
    split at h <;> simp only [Option.some.injEq, reduceCtorEq] at h
    rename_i n g; subst h
    rw [← d]; exact .use (st := { st with run := s }) l (by rw [b]; exact g)
  | fence f =>
    simp only [act, Option.some.injEq] at h
    subst h; rw [← d]; exact .fence (st := { st with run := s }) l

theorem turn_reach {p n ts st su} (r : Reach V words size st) (h : turn V p n ts st = some su) :
    Reach V words size su := by
  induction n generalizing ts st with
  | zero => simp only [turn, Option.some.injEq] at h; exact h ▸ r
  | succ n ih =>
    simp only [turn] at h
    split at h
    · cases h
    · rename_i sk
      split at h
      · cases h
      · rename_i ac
        obtain ⟨s, rs, l, a, b, _, d⟩ := seek_local sk r rfl
        exact ih (.step rs (act_step ac l a b d)) h

theorem move_reach {st su m} (r : Reach V words size st) (h : move V size st m = some su) : Reach V words size su := by
  cases m with
  | lane => exact turn_reach r h
  | land i =>
    simp only [move] at h
    split at h <;> simp only [Option.some.injEq, reduceCtorEq] at h
    rename_i t e; subst h
    obtain ⟨lt, e⟩ := List.getElem?_eq_some_iff.mp e
    exact .step r (.land (by rw [← e, ← List.drop_eq_getElem_cons lt, List.take_append_drop]))

theorem play_reach {ms su} (h : play V size ms = some su) : Reach V words size su := by
  have : ∀ (ms : List Move) st, Reach V words size st → ms.foldlM (move V size) st = some su →
      Reach V words size su := by
    intro ms
    induction ms with
    | nil => intro st r h; simp only [List.foldlM_nil, pure, Option.some.injEq] at h; exact h ▸ r
    | cons m ms ih =>
      intro st r h
      simp only [List.foldlM_cons, bind, Option.bind_eq_some] at h
      obtain ⟨u, hu, h⟩ := h
      exact ih u (move_reach r hu) h
  exact this ms _ (by rw [Cert.Controls.start_init]; exact .init) h

end Sound

theorem of_any {α} {o : Option α} {f : α → Bool} (h : o.any f = true) : ∃ a, o = some a ∧ f a = true := by
  cases o with
  | none => cases h
  | some a => exact ⟨a, rfl, h⟩

/-! ## A run -/

/-- The words that `Counted` asks for. -/
def right (V : View) : Completions := fun s r i => (payers V s r i).length

theorem right_counted (V : View) : Counted V (right V) := fun _ _ _ _ => rfl

/-- `take; close` forever, or with two leases held. -/
def one (s : Side) : Stmt := .loop (.seq (.op (.take s)) (.op (.close s 0)))
def two (s : Side) : Stmt :=
  .loop (.seq (.op (.take s)) (.seq (.op (.take s)) (.seq (.op (.close s 0)) (.op (.close s 0)))))

/-- Two CTAs fill two stages for each other, two lanes per producer; an MMA in each returns them. -/
def pair : View where
  chan := {
    depth := 2, producers := [{ role := 0, mech := .threads }], consumers := [{ role := 1, mech := .umma }]
    writes := [], reads := [], fullTo := [[0, 1], [0, 1]], emptyTo := [[0, 1], [0, 1]] }
  roles := [⟨[0, 1], 2, two .producer⟩, ⟨[0, 1], 1, one .consumer⟩]

/-- Every producer lane fills both stages. The arrivals land newest first, so each word of stage 1 completes before
stage 0's. Then every consumer drains both, and the next lap runs the same way. -/
def lap : List Move :=
  let fill := [0, 1].flatMap fun c => [0, 1].map fun l => Move.lane ⟨0, c, l⟩ 4 [true]
  let drain := [0, 1].map fun c => Move.lane ⟨1, c, 0⟩ 4 [true, true]
  fill ++ List.replicate 16 (.land 0) ++ drain ++ List.replicate 8 (.land 0)

theorem pair_wired : Wired pair := by decide

/-- **The hypotheses hold together and the run is not empty**: three laps complete, and all 36 waits passed. -/
theorem wraps : ∃ st, Reach pair words (right pair) st ∧ st.done .producer 1 0 = 3 ∧ st.done .consumer 0 1 = 3 ∧
    (st.run.tr.filter fun e => e.act = .take .producer ∨ e.act = .take .consumer).length = 36 := by
  have h : (play pair (right pair) (lap ++ lap ++ lap)).any (fun st => st.done .producer 1 0 = 3 ∧
      st.done .consumer 0 1 = 3 ∧ (st.run.tr.filter fun e => e.act = .take .producer ∨ e.act = .take .consumer).length = 36)
      = true := by decide +kernel
  obtain ⟨st, e, h⟩ := of_any h
  exact ⟨st, play_reach e, of_decide_eq_true h⟩

/-! ## A run with accesses -/

/-- `Cert.Controls.detours` with two lanes per role: a producer that may give up its stage, and a consumer that
bulk-stores from it on one path. -/
def busy : View := { Cert.Controls.detours with roles := Cert.Controls.detours.roles.map ({ · with lanes := 2 }) }

/-- Both lanes of each role run one lap: every stage is filled, and only the first is bulk-stored from. -/
def busyLap : List Move :=
  [0, 1].map (fun l => Move.lane ⟨0, 0, l⟩ 8 [true, true, true, true]) ++ List.replicate 4 (.land 0) ++
  [0, 1].map (fun l => Move.lane ⟨1, 0, l⟩ 7 [true, true, true, false]) ++ List.replicate 4 (.land 0)

/-- **`coupled_race_free` speaks of runs with accesses**, under `{}`. Two laps of a certified, wired view complete, and
a producer lane then retires its fifth stage. The trace has a proxy fence, a bulk wait and both arms of each branch, and
a bulk store of lap 0 conflicts with the other role's store to that stage in lap 1. -/
theorem laps_with_accesses : busy.check {} = true ∧ Wired busy ∧ ∃ st, Reach busy words (right busy) st ∧
    st.done .producer 0 0 = 2 ∧ st.done .consumer 0 0 = 2 ∧
    st.run.taken .producer ⟨0, 0, 0⟩ = 5 ∧ st.run.held .producer ⟨0, 0, 0⟩ = [] ∧
    (st.run.tr.map (·.act)).count (.close .producer) = 8 ∧
    (st.run.tr.map (·.act)).count (.use .consumer Cert.Controls.bulk) = 4 ∧
    (st.run.tr.map (·.act)).count (.close .consumer) = 8 ∧
    .fence (.run .smemAsync) ∈ st.run.tr.map (·.act) ∧ .fence (.bulkWait 0) ∈ st.run.tr.map (·.act) ∧
    ∃ u ∈ st.run.tr, ∃ v ∈ st.run.tr, u.epoch = 0 ∧ v.epoch = 2 ∧
      Conflict busy 0 .consumer .producer Cert.Controls.bulk Cert.Controls.store u v ∧
      (Protects {} busy st.run.tr 0 .consumer Cert.Controls.bulk Cert.Controls.store u v ∨
        Protects {} busy st.run.tr 0 .producer Cert.Controls.store Cert.Controls.bulk v u) := by
  have ok : busy.check {} = true := by decide +kernel
  have wired : Wired busy := by decide
  refine ⟨ok, wired, ?_⟩
  have h : (play busy (right busy) (busyLap ++ busyLap ++ [.lane ⟨0, 0, 0⟩ 2 [true, false]])).any (fun st =>
      decide (st.done .producer 0 0 = 2 ∧ st.done .consumer 0 0 = 2 ∧
        st.run.taken .producer ⟨0, 0, 0⟩ = 5 ∧ st.run.held .producer ⟨0, 0, 0⟩ = [] ∧
        (st.run.tr.map (·.act)).count (.close .producer) = 8 ∧
        (st.run.tr.map (·.act)).count (.use .consumer Cert.Controls.bulk) = 4 ∧
        (st.run.tr.map (·.act)).count (.close .consumer) = 8 ∧
        .fence (.run .smemAsync) ∈ st.run.tr.map (·.act) ∧ .fence (.bulkWait 0) ∈ st.run.tr.map (·.act) ∧
        ∃ u ∈ st.run.tr, ∃ v ∈ st.run.tr, u.epoch = 0 ∧ v.epoch = 2 ∧ u.act = .use .consumer Cert.Controls.bulk ∧
          v.act = .use .producer Cert.Controls.store ∧ u.who.cta = 0 ∧ v.who.cta = 0)) = true := by decide +kernel
  obtain ⟨st, e, h⟩ := of_any h
  obtain ⟨a, b, c, d, f, g, i, j, k, u, um, v, vm, ue, ve, ua, va, uc, vc⟩ := of_decide_eq_true h
  have r := play_reach e
  have x : Conflict busy 0 .consumer .producer Cert.Controls.bulk Cert.Controls.store u v :=
    ⟨ua, va, clash_iff.mp (by decide), by rw [ue, ve]; decide, (nomatch ·.1), by rw [uc]; decide,
      by rw [vc]; decide⟩
  exact ⟨st, r, a, b, c, d, f, g, i, j, k, u, um, v, vm, ue, ve, x,
    coupled_race_free wired (right_counted busy) ok r u um v vm _ _ _ _ _ x⟩

/-! ## Mutants -/

/-- The wait at the head of `st`'s trace had passed without what `Grant` says. -/
def Ungranted (V : View) (st : State) : Prop :=
  ∃ x ∈ st.run.tr, ∃ sd, x.act = .take sd ∧ ¬ Grant V (st.run.tr.filter (·.time < x.time)) sd x.who x.epoch

/-- `q` owed the close that a consumer's wait in `st` awaited, and had not made it. -/
def early (V : View) (q : Part) (st : State) : Bool :=
  st.run.tr.any fun x => x.act == .take .consumer && Cert.Controls.ownsB V .producer q x.epoch &&
    (V.chan.sent .producer q.cta).contains x.who.cta && (parts V).contains q &&
    (st.run.tr.filter (·.time < x.time)).all fun y => !(y.act == .close .producer && y.who == q && y.epoch == x.epoch)

theorem owns_of {V : View} {s p m} (h : Cert.Controls.ownsB V s p m = true) (live : V.live p) : V.owns s p m := by
  simp only [Cert.Controls.ownsB, List.any_eq_true, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at h
  obtain ⟨x, xm, ⟨xr, le⟩, dvd⟩ := h
  refine ⟨live, x, xm, xr, (m - x.first) / x.stride, ?_⟩
  have := Nat.mod_add_div (m - x.first) x.stride
  omega

theorem early_ungranted {V : View} {q st} (h : early V q st = true) : Ungranted V st := by
  simp only [early, List.any_eq_true, Bool.and_eq_true, beq_iff_eq, List.contains_iff_mem, List.all_eq_true,
    Bool.not_eq_true', Bool.and_eq_false_iff, beq_eq_false_iff_ne] at h
  obtain ⟨x, xm, ⟨⟨⟨a, own⟩, go⟩, live⟩, none⟩ := h
  refine ⟨x, xm, .consumer, a, fun g => ?_⟩
  obtain ⟨y, ym, ya, yq, yn⟩ := g q x.epoch rfl (owns_of own (live_of_parts live)) go
  rcases none y ym with (n | n) | n
  · exact n ya
  · exact n yq
  · exact n yn

/-- One CTA, a producer of two lanes, one stage. -/
def solo : View where
  chan := { depth := 1, producers := [{ role := 0, mech := .threads }], consumers := [{ role := 1, mech := .threads }],
            writes := [], reads := [] }
  roles := [⟨[0], 2, one .producer⟩, ⟨[0], 1, one .consumer⟩]

/-- **A count that misses a payer breaks the grant**: programmed with 1, the word completes on the first lane. -/
theorem miscounted : Wired solo ∧ ∃ st, Reach solo words (fun _ _ _ => 1) st ∧ Ungranted solo st := by
  refine ⟨by decide, ?_⟩
  have h : (play solo (fun _ _ _ => 1) [.lane ⟨0, 0, 0⟩ 2 [true], .land 0, .lane ⟨1, 0, 0⟩ 1 [true]]).any
      (early solo ⟨0, 0, 1⟩) = true := by decide +kernel
  obtain ⟨st, e, h⟩ := of_any h
  exact ⟨st, play_reach e, early_ungranted h⟩

/-- Two independent noinc tickets. One landing is not enough to grant a wait, but the second is. -/
def copies : View :=
  let v := Cert.Controls.copied
  { v with roles := v.roles.modify 0 fun r => { r with lanes := 2 } }

theorem copy_tickets : copies.check {} = true ∧ Wired copies ∧ right copies .producer 0 0 = 2 ∧
    ∃ st, Reach copies words (right copies) st ∧ st.done .producer 0 0 = 1 ∧ st.run.taken .consumer ⟨1, 0, 0⟩ = 1 := by
  refine ⟨by decide +kernel, by decide, by decide, ?_⟩
  have h : (play copies (right copies) [.lane ⟨0, 0, 0⟩ 3 [true], .lane ⟨0, 0, 1⟩ 3 [true], .land 0, .land 0,
      .lane ⟨1, 0, 0⟩ 2 [true]]).any (fun st => st.done .producer 0 0 = 1 ∧ st.run.taken .consumer ⟨1, 0, 0⟩ = 1)
      = true := by decide +kernel
  obtain ⟨st, e, h⟩ := of_any h
  exact ⟨st, play_reach e, of_decide_eq_true h⟩

/-- The wide site pays per thread in both the host account and the instruction account. -/
theorem copy_two_warps :
    let wide := { copies with roles := copies.roles.modify 0 fun r => { r with lanes := 64 } }
    right wide .producer 0 0 = 64 ∧ Arrival.programmed (sites wide .producer 0) 0 = 64 ∧
    (Arrival.arrivals 1 (sites wide .producer 0)).count 0 = 64 := by decide +kernel

/-- Counting a CpAsync warp like an elected commit grants a wait before the second lane even issues. -/
theorem copy_miscounted : ∃ st, Reach copies words (fun _ _ _ => 1) st ∧ Ungranted copies st := by
  have h : (play copies (fun _ _ _ => 1) [.lane ⟨0, 0, 0⟩ 3 [true], .land 0, .lane ⟨1, 0, 0⟩ 1 [true]]).any
      (early copies ⟨0, 0, 1⟩) = true := by decide +kernel
  obtain ⟨st, e, h⟩ := of_any h
  exact ⟨st, play_reach e, early_ungranted h⟩

/-- CTA 1 pays both FULL words but only its own consumer returns stages to it. -/
def deaf : View where
  chan := { depth := 1, producers := [{ role := 0, mech := .threads }], consumers := [{ role := 1, mech := .threads }],
            writes := [], reads := [], fullTo := [[0], [0, 1]], emptyTo := [[0], [1]] }
  roles := [⟨[0, 1], 1, one .producer⟩, ⟨[0, 1], 1, one .consumer⟩]

/-- **A payer that does not wait for a rank it pays breaks the grant**, with every word programmed right: CTA 1 pays
CTA 0's word twice in one phase, and the word takes the second for CTA 0's own fill. -/
theorem unheard : ¬ Wired deaf ∧ ∃ st, Reach deaf words (right deaf) st ∧ Ungranted deaf st := by
  refine ⟨by decide, ?_⟩
  have h : (play deaf (right deaf) [.lane ⟨0, 1, 0⟩ 2 [true], .land 0, .land 0, .lane ⟨1, 1, 0⟩ 2 [true], .land 0,
      .lane ⟨0, 1, 0⟩ 2 [true], .land 0, .lane ⟨1, 0, 0⟩ 1 [true]]).any (early deaf ⟨0, 0, 0⟩) = true := by
    decide +kernel
  obtain ⟨st, e, h⟩ := of_any h
  exact ⟨st, play_reach e, early_ungranted h⟩

end Warpdrive.Cert.Compose.Controls
