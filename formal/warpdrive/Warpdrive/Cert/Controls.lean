import Warpdrive.Cert.Explain
import Warpdrive.Cert.Grant

/-! # Controls for the certificate contract

`play` executes a schedule of a view; `play_reach` maps each executed step to a constructor of the
original `Step`. The witnesses reach wraps, two held stages, out-of-order returns, rotation and a
cross-CTA handoff. Each mutant changes one thing and then *reaches* a violation of the statement
itself, not merely a refusal by the checker. -/
namespace Warpdrive.Cert.Controls
open FencePolicy (Agent Access Storage Kind Mech Side pairRequires)

/-! ## Executing a schedule -/

def parts (V : View) : List Part :=
  (List.range V.roles.length).flatMap fun r =>
    (V.role r).ranks.flatMap fun c => (List.range (V.role r).lanes).map fun l => ⟨r, c, l⟩

def ownsB (V : View) (s : Side) (p : Part) (m : Nat) : Bool :=
  (V.chan.seats s).any fun x => x.role == p.role && x.first ≤ m && (m - x.first) % x.stride == 0

def grantB (V : View) (tr : List Event) (s : Side) (p : Part) (n : Nat) : Bool :=
  let due := match s with
    | .consumer => some n
    | .producer => if V.chan.depth ≤ n then some (n - V.chan.depth) else none
  match due with
  | none => true
  | some m => (parts V).all fun q => !ownsB V s.flip q m || !(V.chan.sent s.flip q.cta).contains p.cta ||
      tr.any fun x => x.act == .close s.flip && x.who == q && x.epoch == m

/-- Run silent control steps up to the lane's next operation. `turns` answers each loop (again?)
and branch (left?) in order. -/
def seek : Nat → List Bool → List Stmt → Option (List Bool × Op × List Stmt)
  | 0, _, _ => none
  | _ + 1, _, [] => none
  | n + 1, ts, .skip :: k => seek n ts k
  | _ + 1, ts, .op o :: k => some (ts, o, k)
  | n + 1, ts, .seq a b :: k => seek n ts (a :: b :: k)
  | _ + 1, [], .loop _ :: _ | _ + 1, [], .branch _ _ :: _ => none
  | n + 1, t :: ts, .loop b :: k => seek n ts (if t then b :: .loop b :: k else k)
  | n + 1, t :: ts, .branch a b :: k => seek n ts ((if t then a else b) :: k)

def seat (V : View) (s : Side) (p : Part) : Option Seat := (V.chan.seats s).find? (·.role == p.role)

def act (V : View) (s : State) (p : Part) (o : Op) (k : List Stmt) : Option State :=
  match o with
  | .take sd => match seat V sd p with
    | none => none
    | some x =>
      let n := x.first + x.stride * s.taken sd p
      if grantB V s.tr sd p n then some { (s.goto p k).log p (.take sd) n with
        taken := upd s.taken sd p (s.taken sd p + 1), held := upd s.held sd p (s.held sd p ++ [n]) }
      else none
  | .close sd i => match (s.held sd p)[i]? with
    | some n => some { (s.goto p k).log p (.close sd) n with held := upd s.held sd p ((s.held sd p).eraseIdx i) }
    | none => none
  | .retire sd i =>
    if i < (s.held sd p).length then
      some { s.goto p k with held := upd s.held sd p ((s.held sd p).eraseIdx i) } else none
  | .use sd i e => match (s.held sd p)[i]? with
    | some n => some ((s.goto p k).log p (.use sd e) n)
    | none => none
  | .fence f => some ((s.goto p k).log p (.fence f) 0)

/-- One lane's turn: its loop and branch answers, then how many operations it runs. -/
abbrev Turn := Part × Nat × List Bool

def turn (V : View) (p : Part) : Nat → List Bool → State → Option State
  | 0, _, s => some s
  | n + 1, ts, s => match seek 64 ts (s.cont p) with
    | none => none
    | some (ts, o, k) => match act V s p o k with
      | none => none
      | some t => turn V p n ts t

def start (V : View) : State where
  cont p := if p.cta ∈ (V.role p.role).ranks ∧ p.lane < (V.role p.role).lanes then [(V.role p.role).body] else []

def play (V : View) (ts : List Turn) : Option State :=
  ts.foldlM (fun s (p, n, bs) => turn V p n bs s) (start V)

theorem start_init (V : View) : start V = V.init := by
  simp only [start, View.init, State.mk.injEq, and_true]
  funext p; by_cases h : V.live p
  · exact (if_pos h).trans (if_pos h).symm
  · exact (if_neg h).trans (if_neg h).symm

theorem mem_parts {V : View} {p : Part} (h : V.live p) : p ∈ parts V := by
  have l : p.role < V.roles.length := by
    rcases Nat.lt_or_ge p.role V.roles.length with l | l
    · exact l
    · simp [View.live, View.role, List.getD, List.getElem?_eq_none l] at h
  simp only [parts, List.mem_flatMap, List.mem_range, List.mem_map]
  exact ⟨p.role, l, p.cta, h.1, p.lane, h.2, rfl⟩

theorem grantB_iff {V : View} {tr s p n} (h : grantB V tr s p n = true) : Grant V tr s p n := by
  intro q m aw ⟨live, x, xm, xr, j, e⟩ go
  have own : ownsB V s.flip q m = true := by
    simp only [ownsB, List.any_eq_true]
    exact ⟨x, xm, by simp [xr, e, Nat.add_sub_cancel_left]⟩
  have : ∀ due, due = some m → (match due with
      | none => true
      | some m => (parts V).all fun q => !ownsB V s.flip q m || !(V.chan.sent s.flip q.cta).contains p.cta ||
        tr.any fun x => x.act == .close s.flip && x.who == q && x.epoch == m) = true →
      ∃ x ∈ tr, x.act = .close s.flip ∧ x.who = q ∧ x.epoch = m := by
    rintro _ rfl g
    simp only [List.all_eq_true, Bool.or_eq_true, Bool.not_eq_true', List.any_eq_true, Bool.and_eq_true,
      beq_iff_eq] at g
    rcases g q (mem_parts live) with (h | h) | ⟨x, m, ⟨a, b⟩, c⟩
    · rw [own] at h; cases h
    · simp [go] at h
    · exact ⟨x, m, a, b, c⟩
  refine this _ ?_ h
  cases s <;> simp only [Awaits] at aw ⊢
  · subst aw; simp
  · rw [aw]

theorem seek_local {V : View} {n ts k ts' o k'} (h : seek n ts k = some (ts', o, k')) {s : State} {p}
    (r : Reach V s) (c : s.cont p = k) : ∃ t : State, Reach V t ∧ Local (t.cont p) (some o) k' ∧
      t.taken = s.taken ∧ t.held = s.held ∧ t.tr = s.tr ∧ t.goto p k' = s.goto p k' := by
  induction n generalizing ts k s with
  | zero => cases h
  | succ n ih =>
    have go : ∀ {ts k2}, Local k none k2 → seek n ts k2 = some (ts', o, k') →
        ∃ t : State, Reach V t ∧ Local (t.cont p) (some o) k' ∧
          t.taken = s.taken ∧ t.held = s.held ∧ t.tr = s.tr ∧ t.goto p k' = s.goto p k' := by
      intro ts k2 l h
      obtain ⟨t, rt, lt, a, b, c', d⟩ := ih h (.step r (.tau (c ▸ l))) (by simp [State.goto])
      refine ⟨t, rt, lt, a, b, c', d.trans ?_⟩
      simp only [State.goto, State.mk.injEq, and_true]; funext q; split <;> rfl
    cases k with
    | nil => simp [seek] at h
    | cons a k => cases a with
      | skip => exact go (ts := ts) .skip (by simpa only [seek] using h)
      | seq a b => exact go (ts := ts) .seq (by simpa only [seek] using h)
      | op o' => simp only [seek, Option.some.injEq, Prod.mk.injEq] at h; obtain ⟨_, rfl, rfl⟩ := h
                 exact ⟨s, r, c ▸ .op, rfl, rfl, rfl, rfl⟩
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

theorem act_step {V : View} {s t u : State} {p o k} (h : act V s p o k = some u) (l : Local (t.cont p) (some o) k)
    (a : t.taken = s.taken) (b : t.held = s.held) (c : t.tr = s.tr) (d : t.goto p k = s.goto p k) : Step V t u := by
  cases o with
  | take sd =>
    simp only [act] at h
    split at h
    · cases h
    · rename_i x sx
      split at h <;> simp only [Option.some.injEq, reduceCtorEq] at h
      rename_i g; subst h
      have xr : x.role = p.role := by simpa using List.find?_some sx
      rw [← a, ← b, ← d]
      have := Step.take (V := V) l (List.mem_of_find?_eq_some sx) xr (by rw [a, c]; exact grantB_iff g)
      exact this
  | close sd i =>
    simp only [act] at h
    split at h <;> simp only [Option.some.injEq, reduceCtorEq] at h
    rename_i n g; subst h
    rw [← b, ← d]; exact .close l (by rw [b]; exact g)
  | retire sd i =>
    simp only [act] at h
    split at h <;> simp only [Option.some.injEq, reduceCtorEq] at h
    rename_i g; subst h
    rw [← b, ← d]; exact .retire l (by rw [b]; exact g)
  | use sd i e =>
    simp only [act] at h
    split at h <;> simp only [Option.some.injEq, reduceCtorEq] at h
    rename_i n g; subst h
    rw [← d]; exact .use l (by rw [b]; exact g)
  | fence f =>
    simp only [act, Option.some.injEq] at h
    subst h; rw [← d]; exact .fence l

theorem turn_reach {V : View} {p n ts s t} (r : Reach V s) (h : turn V p n ts s = some t) : Reach V t := by
  induction n generalizing ts s with
  | zero => simp only [turn, Option.some.injEq] at h; exact h ▸ r
  | succ n ih =>
    simp only [turn] at h
    split at h
    · cases h
    · rename_i sk
      split at h
      · cases h
      · rename_i u ac
        obtain ⟨m, rm, l, a, b, c, d⟩ := seek_local sk r rfl
        exact ih (.step rm (act_step ac l a b c d)) h

theorem play_reach {V : View} {ts t} (h : play V ts = some t) : Reach V t := by
  have : ∀ (ts : List Turn) s, Reach V s → ts.foldlM (fun s (p, n, bs) => turn V p n bs s) s = some t → Reach V t := by
    intro ts
    induction ts with
    | nil => intro s r h; simp only [List.foldlM_nil, pure, Option.some.injEq] at h; exact h ▸ r
    | cons x ts ih =>
      intro s r h
      simp only [List.foldlM_cons, bind, Option.bind_eq_some] at h
      obtain ⟨u, hu, h⟩ := h
      exact ih u (turn_reach r hu) h
  exact this ts _ (by rw [start_init]; exact .init) h

/-! ## Refuting the statement on a reached state -/

def syncB (P : Policy) (V : View) (g : Bool) (e f : Event) : Bool :=
  sides.any fun s => e.act == .close s.flip && f.act == .take s &&
    (match s with | .consumer => e.epoch == f.epoch | .producer => e.epoch + V.chan.depth == f.epoch) &&
    (V.chan.sent s.flip e.who.cta).contains f.who.cta && (!g || e.who.cta == f.who.cta || V.chan.wide P s.flip) &&
    (!V.chan.signals s.flip e.who.role (· == .warps) || P.electedLane)

theorem syncB_of {P V g e f} (h : Syncs P V g e f) : syncB P V g e f = true := by
  obtain ⟨s, a, b, c, d, w, l⟩ := h
  simp only [syncB, List.any_eq_true]
  refine ⟨s, by cases s <;> simp [sides], ?_⟩
  simp only [a, b, beq_self_eq_true, Bool.true_and, Bool.and_eq_true, List.contains_iff_mem, Bool.or_eq_true,
    Bool.not_eq_true', beq_iff_eq]
  refine ⟨⟨⟨by cases s <;> simpa [Awaits] using c, d⟩, ?_⟩, ?_⟩
  · cases g with
    | false => exact .inl (.inl rfl)
    | true => exact (w rfl).elim (fun x => .inl (.inr x)) .inr
  · cases h : V.chan.signals s.flip e.who.role (· == .warps) with
    | false => exact .inl rfl
    | true => exact .inr (l h)

def drainedB (tr : List Event) (u f : Event) : Bool :=
  f.who == u.who && u.time < f.time && match f.act with
    | .fence (.bulkWait n) => n < groups tr u f.time
    | _ => false

theorem drainedB_of {tr u f} (h : Drained tr u f) : drainedB tr u f = true := by
  obtain ⟨w, t, n, a, l⟩ := h
  simp [drainedB, w, t, a, l]

def followsB (P : Policy) (V : View) (tr : List Event) (e f : Event) : Bool :=
  (!e.async && !V.chan.asyncSignal e && (P.asyncRelay || !V.chan.asyncSignal f)) ||
  (e.async && V.chan.asyncSignal f && f.epoch == e.epoch && match e.act, f.act with
    | .use s _, .close t => s == t
    | _, _ => false) ||
  ((match e.act with | .use _ x => x.isBulkRead | _ => false) && drainedB tr e f)

theorem followsB_of {P V tr e f} (h : Follows P V tr e f) : followsB P V tr e f = true := by
  rcases h with ⟨a, a', b⟩ | ⟨a, b, c, s, x, d, k⟩ | ⟨⟨s, x, d, k⟩, l⟩
  · rcases b with b | b <;> simp [followsB, a, a', b]
  · simp only [followsB, a, b, c, d, k]; simp
  · simp only [followsB, d, k, drainedB_of l]; simp

def edgeB (P : Policy) (V : View) (g : Bool) (tr : List Event) (e f : Event) : Bool :=
  (e.who == f.who && e.time < f.time && followsB P V tr e f) || syncB P V g e f

/-- A path from `u` may continue through `e`. -/
def passes (u e : Event) : Bool := e == u || !e.async

/-- Everything `u` happens before, by `n` rounds of closure. -/
def after (P : Policy) (V : View) (g : Bool) (tr : List Event) (u : Event) : Nat → List Event
  | 0 => [u]
  | n + 1 => let s := after P V g tr u n
    tr.filter fun f => s.contains f || s.any fun e => passes u e && edgeB P V g tr e f

/-- `v` is outside a set that contains `u` and is closed under every edge a path may take. -/
def apart (P : Policy) (V : View) (g : Bool) (tr : List Event) (u v : Event) : Bool :=
  let s := after P V g tr u tr.length
  s.contains u && !s.contains v &&
    s.all fun e => !passes u e || tr.all fun f => !edgeB P V g tr e f || s.contains f

theorem apart_no_hb {P V g tr u v} (h : apart P V g tr u v = true) : ¬ HB P V g tr u v := by
  simp only [apart, Bool.and_eq_true, Bool.not_eq_true', List.all_eq_true, Bool.or_eq_true, List.contains_iff_mem] at h
  obtain ⟨⟨hu, hv⟩, closed⟩ := h
  have stay : ∀ {e f}, HB P V g tr e f → e ∈ after P V g tr u tr.length → passes u e = true →
      f ∈ after P V g tr u tr.length := by
    intro e f hb
    induction hb with
    | @po e f _ fm w l a =>
      refine fun m p => ((closed e m).resolve_left (by simp [p]) f fm).resolve_left ?_
      simp [edgeB, w, l, followsB_of a]
    | @sync e f _ fm sy =>
      exact fun m p => ((closed e m).resolve_left (by simp [p]) f fm).resolve_left (by simp [edgeB, syncB_of sy])
    | trans _ mid _ a b =>
      refine fun m p => b (a m p) ?_
      simp [passes, mid]
  intro hb
  exact absurd (stay hb hu (by simp [passes])) (by simpa using hv)

def fencedB (P : Policy) (tr : List Event) (k : Kind) (u f : Event) : Bool :=
  f.who == u.who && ((f.act == .fence (.run k) && u.time < f.time) ||
    (P.waitSt && k == .tmemLoad && f.act == .fence (.run .tmemStore) && tr.any fun w => w.who == u.who &&
      (match w.act with | .use _ x => x == ⟨.tmem, .threads, true⟩ | _ => false) &&
      u.time < w.time && w.time < f.time))

theorem fencedB_of {P tr k u f} (h : Fenced P tr k u f) : fencedB P tr k u f = true := by
  obtain ⟨w, ⟨a, t⟩ | ⟨p, rfl, a, x, m, xw, ⟨s, xa⟩, t1, t2⟩⟩ := h
  · simp [fencedB, w, a, t]
  · have : (tr.any fun w => w.who == u.who &&
        (match w.act with | .use _ x => x == ⟨.tmem, .threads, true⟩ | _ => false) &&
        u.time < w.time && w.time < f.time) = true :=
      List.any_eq_true.mpr ⟨x, m, by simp [xw, xa, t1, t2]⟩
    simp only [fencedB, w, p, a, this]; simp

/-- Some clause of `Protects` fails for `u` before `v`: the order itself, a completion that no fence
of the trace supplies in time, the bytes landing on another word, or a pair only `mmaReuse` orders. -/
def exposed (P : Policy) (V : View) (tr : List Event) (r : Nat) (su : Side) (eu ev : Effect) (u v : Event) : Bool :=
  let late := fun f => apart P V (eu.generic || ev.generic) tr f v
  late u ||
  ((V.chan.seats su).any fun x => x.role == u.who.role && !publishes x.mech eu) ||
  ([Kind.tmemStore, .tmemLoad, .smemAsync].any fun k => pairRequires eu.storage k eu.access ev.access &&
    (u.async || tr.all fun f => !fencedB P tr k u f || late f)) ||
  (eu.isBulkRead && tr.all fun f => !drainedB tr u f || late f) ||
  (eu.isFill && tr.all fun t => t.act != .take .consumer || t.epoch != u.epoch || V.chan.word[r]? != some t.who.cta ||
    late t) ||
  (mmaPair eu ev && !P.mmaReuse)

theorem exposed_unprotected {P V tr r su eu ev u v} (h : exposed P V tr r su eu ev u v = true) :
    ¬ Protects P V tr r su eu ev u v := by
  intro H
  simp only [exposed, Bool.or_eq_true] at h
  rcases h with ((((h | h) | h) | h) | h) | h
  · exact apart_no_hb h H.ordered
  · simp only [List.any_eq_true, Bool.and_eq_true, beq_iff_eq, Bool.not_eq_true'] at h
    obtain ⟨x, m, a, b⟩ := h
    rw [H.published x m a] at b; cases b
  · simp only [List.any_eq_true, Bool.and_eq_true, List.all_eq_true, Bool.or_eq_true] at h
    obtain ⟨k, _, need, none⟩ := h
    obtain ⟨sync, f, fm, w, hb⟩ := H.fenced k need
    exact apart_no_hb ((none.resolve_left (by simp [sync]) f fm).resolve_left (by simp [fencedB_of w])) hb
  · simp only [Bool.and_eq_true, List.all_eq_true, Bool.or_eq_true] at h
    obtain ⟨f, fm, w, hb⟩ := H.drained h.1
    exact apart_no_hb ((h.2 f fm).resolve_left (by simp [drainedB_of w])) hb
  · simp only [Bool.and_eq_true, List.all_eq_true, Bool.or_eq_true, bne_iff_ne] at h
    obtain ⟨t, tm, a, b, c, hb⟩ := H.landed h.1
    exact apart_no_hb ((h.2 t tm).resolve_left fun h => h.elim (·.elim (· a) (· b)) (· c)) hb
  · simp only [Bool.and_eq_true, Bool.not_eq_true'] at h
    rw [H.mma h.1] at h; cases h.2

/-- After `ts`, the events at times `i` and `j` conflict on rank `r`'s copy and neither order protects them. -/
def racy (P : Policy) (V : View) (ts : List Turn) (i j r : Nat) : Bool :=
  match play V ts with
  | none => false
  | some s => match s.tr.find? (·.time == i), s.tr.find? (·.time == j) with
    | some u, some v => match u.act, v.act with
      | .use su eu, .use sv ev => clash eu ev && u.epoch % V.chan.depth == v.epoch % V.chan.depth &&
        !(su == sv && u.epoch == v.epoch) && (V.chan.touches eu u.who.cta).contains r &&
        (V.chan.touches ev v.who.cta).contains r && exposed P V s.tr r su eu ev u v &&
        exposed P V s.tr r sv ev eu v u
      | _, _ => false
    | _, _ => false

theorem racy_not_raceFree {P V ts i j r} (h : racy P V ts i j r = true) : ¬ RaceFree P V := by
  intro free
  simp only [racy] at h
  split at h
  · cases h
  rename_i s hs
  split at h
  · rename_i u v hu hv
    split at h
    · rename_i su eu sv ev ua va
      simp only [Bool.and_eq_true, Bool.not_eq_true', Bool.and_eq_false_imp, beq_iff_eq, List.contains_iff_mem] at h
      obtain ⟨⟨⟨⟨⟨⟨cl, slot⟩, ne⟩, ru⟩, rv⟩, p⟩, q⟩ := h
      rcases free s (play_reach hs) u (List.mem_of_find?_eq_some hu) v (List.mem_of_find?_eq_some hv) r su sv eu ev
        ⟨ua, va, clash_iff.mp cl, slot, fun ⟨a, b⟩ => by simpa [b] using ne a, ru, rv⟩ with w | w
      · exact exposed_unprotected p w
      · exact exposed_unprotected q w
    · cases h
  · cases h

/-- After `ts`, lane `p`'s next operation names a lease it does not hold. -/
def stray (V : View) (ts : List Turn) (p : Part) (bs : List Bool) : Bool :=
  match play V ts with
  | none => false
  | some s => match seek 64 bs (s.cont p) with
    | some (_, .close sd i, _) | some (_, .retire sd i, _) | some (_, .use sd i _, _) => (s.held sd p).length ≤ i
    | _ => false

theorem stray_not_leased {V ts p bs} (h : stray V ts p bs = true) : ¬ Leased V := by
  intro leased
  simp only [stray] at h
  split at h
  · cases h
  rename_i s hs
  split at h <;> first
    | cases h
    | (rename_i sk
       obtain ⟨t, r, l, _, b, _, _⟩ := seek_local sk (play_reach hs) rfl
       have := leased t r p _ _ l
       simp only [b, decide_eq_true_eq] at h this; omega)

/-! ## Witnesses -/

def copy : Effect := ⟨.smem, .cpAsync, true⟩
def fill : Effect := ⟨.smem, .tma, true⟩
def load : Effect := ⟨.smem, .threads, false⟩
def store : Effect := ⟨.smem, .threads, true⟩
def mma : Effect := ⟨.smem, .umma, false⟩
def bulk : Effect := ⟨.smem, .tma, false⟩
def acc : Effect := ⟨.tmem, .umma, true⟩
def ld : Effect := ⟨.tmem, .threads, false⟩
def st : Effect := ⟨.tmem, .threads, true⟩

abbrev block := Stmt.block
def ops (l : List Op) : Stmt := block (l.map .op)
def proxy : Op := .fence (.run .smemAsync)

/-- `Ring(2, Tma, Threads)`. The consumer holds both stages and returns the newer first. -/
def pairwise (body : List Op) : View where
  chan := { depth := 2, producers := [{ role := 0, mech := .tma }], consumers := [{ role := 1, mech := .threads }],
            writes := [fill], reads := [load] }
  roles := [{ lanes := 1, body := .loop (ops [.take .producer, .use .producer 0 fill, .close .producer 0]) },
            { lanes := 2, body := .loop (ops body) }]

def returns : List Op := [.take .consumer, .take .consumer, .use .consumer 0 load, .use .consumer 1 load, proxy,
  .close .consumer 1, .close .consumer 0]

def fills (n : Nat) : Turn := (⟨0, 0, 0⟩, 3 * n, List.replicate n true)
def reads (lane n : Nat) : Turn := (⟨1, 0, lane⟩, n, [true])

/-- The certified ring reaches its second lap with two leases held and returned out of order. -/
theorem held_twice : (pairwise returns).check {} = true ∧ ∃ s, Reach (pairwise returns) s ∧
    s.held .consumer ⟨1, 0, 0⟩ = [2, 3] ∧ s.tr.length = 28 := by
  refine ⟨by decide +kernel, ?_⟩
  have h : (play (pairwise returns) [fills 2, reads 0 7, reads 1 7, fills 2, reads 0 2]).any
      (fun s => s.held .consumer ⟨1, 0, 0⟩ == [2, 3] && s.tr.length == 28) = true := by decide +kernel
  cases hs : play (pairwise returns) [fills 2, reads 0 7, reads 1 7, fills 2, reads 0 2] with
  | none => rw [hs] at h; cases h
  | some s =>
    rw [hs] at h
    exact ⟨s, play_reach hs, by simpa [Option.any] using h⟩

/-- A lane issues a non-bulk copy and commits without waiting. Consumers may reuse the storage. -/
def copied (write : Effect := copy) (read : Effect := load) : View where
  chan := { depth := 1, producers := [{ role := 0, mech := .cpasync }], consumers := [{ role := 1, mech := .threads }],
            writes := [write], reads := [read] }
  roles := [{ lanes := 1, body := .loop (ops [.take .producer, .use .producer 0 write, .close .producer 0]) },
            { lanes := 2, body := .loop (ops [.take .consumer, .use .consumer 0 read, .close .consumer 0]) }]

theorem copy_handoff : (copied).check {} = true ∧ copy.generic = true ∧ Mech.async .cpasync = true := by
  decide +kernel

/-- Substituting an ordinary store breaks publication, even granting a relay of prior observations. -/
theorem copy_not_store : (copied store).check .all = false ∧ ¬ RaceFree .all (copied store) :=
  ⟨by decide +kernel, racy_not_raceFree (ts := [fills 1, reads 0 2]) (i := 1) (j := 4) (r := 0) (by decide +kernel)⟩

/-- The next copy's completion does not relay the preceding EMPTY acquire to the next writer. -/
theorem copy_not_relay : (copied copy store).check { asyncRelay := true } = true ∧
    ¬ RaceFree {} (copied copy store) :=
  ⟨by decide +kernel, racy_not_raceFree (ts := [fills 1, reads 0 3, reads 1 3, fills 1, reads 1 2]) (i := 4) (j := 13)
    (r := 0) (by decide +kernel)⟩

/-- Neither a larger scope nor hardware assumptions give a copy a remote target or an async-proxy reader. -/
theorem copy_local_only :
    let v := copied
    ({ v with chan := { v.chan with scope := .cluster, fullTo := [[0, 1]] } } : View).check .all = false ∧
    ({ v with chan := { v.chan with consumers := [{ role := 1, mech := .cpasync }] } } : View).check .all = false ∧
    ({ v with chan := { v.chan with consumers := [{ role := 1, mech := .umma }] } } : View).check .all = false ∧
    (copied copy bulk).check .all = false := by decide +kernel

/-- A copy to the async proxy. The consumer drains its bulk store before it returns the stage. -/
def crossed (read : Effect) (fence : List Op) : View where
  chan := { depth := 1, producers := [{ role := 0, mech := .cpasync }],
            consumers := [{ role := 1, mech := if read = mma then .umma else .threads }], writes := [copy], reads := [read] }
  roles := [{ lanes := 1, body := .loop (ops (.take .producer :: .use .producer 0 copy :: fence ++ [.close .producer 0])) },
            { lanes := 1, body := .loop (ops ([.take .consumer, .use .consumer 0 read] ++
                (if read = bulk then [.fence .bulkCommit, .fence (.bulkWait 0)] else []) ++ [.close .consumer 0])) }]

/-- The guarantee itself, not only the checker, refuses such a pair, with every assumption and also behind a proxy fence
of the copying lane, which does not wait for the copy. -/
theorem copy_not_proxy : ∀ read ∈ [mma, bulk], ∀ fence ∈ [[], [proxy]],
    (crossed read fence).check .all = false ∧ ¬ RaceFree .all (crossed read fence) := by
  intro read r fence f
  simp only [List.mem_cons, List.not_mem_nil, or_false] at r f
  rcases r with rfl | rfl <;> rcases f with rfl | rfl
  · exact ⟨by decide +kernel, racy_not_raceFree (ts := [fills 1, reads 0 2]) (i := 1) (j := 4) (r := 0) (by decide +kernel)⟩
  · exact ⟨by decide +kernel, racy_not_raceFree (ts := [(⟨0, 0, 0⟩, 4, [true]), reads 0 2]) (i := 1) (j := 5) (r := 0) (by decide +kernel)⟩
  · exact ⟨by decide +kernel, racy_not_raceFree (ts := [fills 1, reads 0 2]) (i := 1) (j := 4) (r := 0) (by decide +kernel)⟩
  · exact ⟨by decide +kernel, racy_not_raceFree (ts := [(⟨0, 0, 0⟩, 4, [true]), reads 0 2]) (i := 1) (j := 5) (r := 0) (by decide +kernel)⟩

/-- `fa4`'s score slot: the reader overwrites what it loaded, so one `wait::st` completes both. -/
def scores (body : List Op) (lanes : Nat := 1) : View where
  chan := { depth := 1, producers := [{ role := 0, mech := .umma }], consumers := [{ role := 1, mech := .threads }],
            writes := [acc], reads := [ld, st] }
  roles := [{ lanes := 1, body := .loop (ops [.take .producer, .use .producer 0 acc, .close .producer 0]) },
            { lanes, body := .loop (ops (.take .consumer :: body ++ [.close .consumer 0])) }]

theorem load_then_store : (scores [.use .consumer 0 ld, .use .consumer 0 st, .fence (.run .tmemStore)]).check
    { asyncRelay := true, waitSt := true } = true := by decide +kernel

theorem store_then_load : ¬ RaceFree .all (scores [.use .consumer 0 st, .use .consumer 0 ld, .fence (.run .tmemStore)]) :=
  racy_not_raceFree (ts := [fills 1, reads 0 5, fills 1]) (i := 5) (j := 9) (r := 0) (by decide +kernel)

/-- Two bulk stores in flight: `wait_group 1` completes the older, `wait_group 0` the newer. -/
def stores (first second : Nat) : View where
  chan := { depth := 2, producers := [{ role := 0, mech := .threads }], consumers := [{ role := 1, mech := .threads }],
            writes := [store], reads := [bulk] }
  roles := [{ lanes := 1, body := .loop (ops [.take .producer, .use .producer 0 store, proxy, .close .producer 0]) },
            { lanes := 1, body := .loop (ops [.take .consumer, .use .consumer 0 bulk, .fence .bulkCommit,
              .take .consumer, .use .consumer 1 bulk, .fence .bulkCommit, .fence (.bulkWait first), .close .consumer 0,
              .fence (.bulkWait second), .close .consumer 0]) }]

theorem bulk_groups : (stores 1 0).check {} = true := by decide +kernel

/-- Waiting for one group too few leaves the older store's source read open at its return. -/
theorem older_group_open : ¬ RaceFree .all (stores 2 0) :=
  racy_not_raceFree (ts := [(⟨0, 0, 0⟩, 8, [true, true]), reads 0 8, (⟨0, 0, 0⟩, 2, [true])]) (i := 9) (j := 17)
    (r := 0) (by decide +kernel)

theorem newer_group_open : ¬ RaceFree .all (stores 1 1) :=
  racy_not_raceFree (ts := [(⟨0, 0, 0⟩, 8, [true, true]), reads 0 10, (⟨0, 0, 0⟩, 6, [true, true])]) (i := 12) (j := 23)
    (r := 0) (by decide +kernel)

/-- A producer that may give up its stage, and a consumer that bulk-stores from it on one path. -/
def detours : View where
  chan := { (stores 1 0).chan with depth := 2 }
  roles := [{ lanes := 1, body := .loop (.branch
                (ops [.take .producer, .use .producer 0 store, proxy, .close .producer 0])
                (ops [.take .producer, .retire .producer 0])) },
            { lanes := 1, body := .loop (block [.op (.take .consumer),
                .branch (ops [.use .consumer 0 bulk, .fence .bulkCommit, .fence (.bulkWait 0)]) .skip,
                .op (.close .consumer 0)]) }]

/-- Both arms of a branch, a bulk wait and a retired lease are reached in a certified view. -/
theorem detours_reached : detours.check {} = true ∧ ∃ s, Reach detours s ∧ s.taken .producer ⟨0, 0, 0⟩ = 2 ∧
    s.held .producer ⟨0, 0, 0⟩ = [] ∧ (s.tr.map (·.act)).count (.close .producer) = 1 ∧
    .fence (.bulkWait 0) ∈ s.tr.map (·.act) := by
  refine ⟨by decide +kernel, ?_⟩
  let ts : List Turn := [(⟨0, 0, 0⟩, 4, [true, true]), (⟨1, 0, 0⟩, 5, [true, true]), (⟨0, 0, 0⟩, 2, [true, false])]
  have h : (play detours ts).any (fun s => s.taken .producer ⟨0, 0, 0⟩ == 2 && s.held .producer ⟨0, 0, 0⟩ == [] &&
      (s.tr.map (·.act)).count (.close .producer) == 1 && (s.tr.map (·.act)).contains (.fence (.bulkWait 0))) = true := by
    decide +kernel
  cases hs : play detours ts with
  | none => rw [hs] at h; cases h
  | some s =>
    rw [hs] at h
    simp only [Option.any, Bool.and_eq_true, beq_iff_eq, List.contains_iff_mem] at h
    exact ⟨s, play_reach hs, h.1.1.1, h.1.1.2, h.1.2, h.2⟩

/-- Two readers take turns on a depth-2 ring. -/
def turns (second : Nat) : View where
  chan := { depth := 2, producers := [{ role := 0, mech := .tma }],
            consumers := [⟨1, 0, 2, .threads⟩, ⟨2, second, 2, .threads⟩], writes := [fill], reads := [load] }
  roles := { lanes := 2, body := .loop (ops [.take .producer, .use .producer 0 fill, .close .producer 0]) } ::
    List.replicate 2 { lanes := 1, body := .loop (ops [.take .consumer, .use .consumer 0 load, proxy, .close .consumer 0]) }

/-- A pair: threads in both CTAs fill their own copy; the leader's MMA reads both and its commit
releases both. -/
def pair (scope : Scope) (fullTo : List (List Nat)) : View where
  chan := { depth := 1, producers := [{ role := 0, mech := .threads }], consumers := [{ role := 1, mech := .umma }],
            writes := [store], reads := [mma], fullTo, emptyTo := [[0, 1], []], fill := [[0], [1]], word := [0, 1],
            pair := [[0, 1], [0, 1]], scope }
  roles := [{ ranks := [0, 1], lanes := 1,
              body := .loop (ops [.take .producer, .use .producer 0 store, proxy, .close .producer 0]) },
            { lanes := 1, body := .loop (ops [.take .consumer, .use .consumer 0 mma, .close .consumer 0]) }]

/-- A pair-scoped TMA ring: bytes for both copies count down on the leader's word. -/
def landing (word : List Nat) : View where
  chan := { depth := 1, producers := [{ role := 0, mech := .tma }], consumers := [{ role := 1, mech := .umma }],
            writes := [fill], reads := [mma], fullTo := [[0], [0]], emptyTo := [[0, 1], []], fill := [[0], [1]],
            word, pair := [[0, 1], [0, 1]] }
  roles := [{ ranks := [0, 1], lanes := 1,
              body := .loop (ops [.take .producer, .use .producer 0 fill, .close .producer 0]) },
            { lanes := 1, body := .loop (ops [.take .consumer, .use .consumer 0 mma, .close .consumer 0]) }]

/-- The assumptions of a channel whose MMA reads what threads or fills wrote. -/
def operand : Policy := { asyncRelay := true, mmaReuse := true }

theorem baselines : (turns 1).check {} = true ∧ (pair .clusterSmem [[0], [0]]).check operand = true ∧
    (pair .cluster [[0], [0]]).check operand = true ∧ (landing [0, 0]).check operand = true := by decide +kernel

/-! ## Assumptions: each flag of `Policy` separates a certified view from a race

The view stays the same. With the flag it checks, so it is `Certified`; without it, a race is reached. -/

/-- `scores` whose reader only stores, from `lanes` lanes. -/
def crew : View := scores [.use .consumer 0 st, .fence (.run .tmemStore)] 2

/-- Lane 0's store and lane 1's store one lap later meet only through the MMA's commit, which in PTX
does not say that its issuer had observed lane 0's signal (X2). -/
theorem async_relay : crew.check { asyncRelay := true } = true ∧ ¬ RaceFree {} crew :=
  ⟨by decide +kernel, racy_not_raceFree (ts := [fills 1, reads 0 4, reads 1 4, fills 1, reads 1 2]) (i := 4) (j := 15)
    (r := 0) (by decide +kernel)⟩

/-- `Threads → Umma`: two lanes store an operand that an MMA reads. -/
def operands : View where
  chan := { depth := 1, producers := [{ role := 0, mech := .threads }], consumers := [{ role := 1, mech := .umma }],
            writes := [store], reads := [mma] }
  roles := [{ lanes := 2, body := .loop (ops [.take .producer, .use .producer 0 store, proxy, .close .producer 0]) },
            { lanes := 1, body := .loop (ops [.take .consumer, .use .consumer 0 mma, .close .consumer 0]) }]

theorem async_relay_operands : operands.check operand = true ∧ ¬ RaceFree { mmaReuse := true } operands :=
  ⟨by decide +kernel, racy_not_raceFree (ts := [(⟨0, 0, 0⟩, 4, [true]), (⟨0, 0, 1⟩, 4, [true]), reads 0 3,
    (⟨0, 0, 1⟩, 2, [true])]) (i := 1) (j := 12) (r := 0) (by decide +kernel)⟩

/-- `Tma → Umma` with one lane per side. -/
def refilled : View where
  chan := { depth := 1, producers := [{ role := 0, mech := .tma }], consumers := [{ role := 1, mech := .umma }],
            writes := [fill], reads := [mma] }
  roles := [{ lanes := 1, body := .loop (ops [.take .producer, .use .producer 0 fill, .close .producer 0]) },
            { lanes := 1, body := .loop (ops [.take .consumer, .use .consumer 0 mma, .close .consumer 0]) }]

/-- One lane does not help here: a refill follows the previous fill only through the MMA role's
wait, which again its commit does not carry. -/
theorem async_relay_refill : refilled.check operand = true ∧ ¬ RaceFree { mmaReuse := true } refilled :=
  ⟨by decide +kernel, racy_not_raceFree (ts := [fills 1, reads 0 3, fills 1]) (i := 1) (j := 7) (r := 0)
    (by decide +kernel)⟩

theorem mma_reuse : refilled.check operand = true ∧ ¬ RaceFree { asyncRelay := true } refilled :=
  ⟨by decide +kernel, racy_not_raceFree (ts := [fills 1, reads 0 3, fills 1]) (i := 4) (j := 7) (r := 0)
    (by decide +kernel)⟩

/-- `pairwise` whose two readers are lanes of one warp. -/
def warp : View :=
  let V := pairwise [.take .consumer, .use .consumer 0 load, proxy, .close .consumer 0]
  { V with chan := { V.chan with consumers := [{ role := 1, mech := .warps }] } }

theorem elected_lane : warp.check { electedLane := true } = true ∧ ¬ RaceFree {} warp :=
  ⟨by decide +kernel, racy_not_raceFree (ts := [fills 1, reads 0 4, reads 1 4, fills 2]) (i := 4) (j := 15) (r := 0)
    (by decide +kernel)⟩

/-- The view of `load_then_store`. -/
theorem wait_st : ¬ RaceFree { asyncRelay := true }
    (scores [.use .consumer 0 ld, .use .consumer 0 st, .fence (.run .tmemStore)]) :=
  racy_not_raceFree (ts := [fills 1, reads 0 5, fills 1]) (i := 4) (j := 9) (r := 0) (by decide +kernel)

/-! ## Mutants: each changes one thing and reaches a violation, even with every assumption -/

/-- Dropped wait: the read names a lease that was never taken. -/
theorem dropped_wait : ¬ Leased (pairwise [.use .consumer 0 load, proxy, .close .consumer 0]) :=
  stray_not_leased (ts := []) (p := ⟨1, 0, 0⟩) (bs := [true]) (by decide +kernel)

/-- Access after return. -/
theorem late_access : ¬ Leased (pairwise [.take .consumer, proxy, .close .consumer 0, .use .consumer 0 load]) :=
  stray_not_leased (ts := [fills 1, reads 0 3]) (p := ⟨1, 0, 0⟩) (bs := []) (by decide +kernel)

/-- Dropped return: the producer then waits forever, which is a hang and not a race, so the
statement does not refute it. The checker still refuses: the loop leaks a lease per trip. -/
theorem dropped_return : (pairwise [.take .consumer, .use .consumer 0 load, proxy]).check .all = false := by decide +kernel

/-- A preview and its adopting wait are one take, guarded together with the read and return.
Splitting the guard, omitting the take or leaving the lease open at role exit must fail. -/
theorem guarded_preview :
    let withReader := fun body => { warp with roles := warp.roles.modify 1 fun r => { r with body } }
    let take := Stmt.op (.take .consumer)
    let release := ops [.use .consumer 0 load, proxy, .close .consumer 0]
    (withReader (.branch (.seq take release) .skip)).check .all = true ∧
    (withReader (.seq (.branch take .skip) (.branch release .skip))).check .all = false ∧
    (withReader (.branch release .skip)).check .all = false ∧
    (withReader take).check .all = false := by decide +kernel

/-- Dropped `fence.proxy.async`: the refill races with a generic read of the previous lap. -/
theorem dropped_proxy_fence : ¬ RaceFree .all (pairwise [.take .consumer, .use .consumer 0 load, .close .consumer 0]) :=
  racy_not_raceFree (ts := [fills 1, reads 0 3, reads 1 3, fills 2]) (i := 4) (j := 13) (r := 0) (by decide +kernel)

/-- Dropped `tcgen05.wait::ld` (issue 1304): the next MMA races with the load. -/
theorem dropped_load_wait : ¬ RaceFree .all (scores [.use .consumer 0 ld]) :=
  racy_not_raceFree (ts := [fills 1, reads 0 3, fills 1]) (i := 4) (j := 7) (r := 0) (by decide +kernel)

theorem dropped_store_wait : ¬ RaceFree .all (scores [.use .consumer 0 st]) :=
  racy_not_raceFree (ts := [fills 1, reads 0 3, fills 1]) (i := 4) (j := 7) (r := 0) (by decide +kernel)

/-- A load after the lane's last store is not covered by `wait::st`; the statement says so too. -/
theorem load_after_store_unfenced : ¬ Fenced .all [⟨2, ⟨1, 0, 0⟩, .fence (.run .tmemStore), 0⟩, ⟨1, ⟨1, 0, 0⟩, .use .consumer ld, 0⟩,
      ⟨0, ⟨1, 0, 0⟩, .use .consumer st, 0⟩] .tmemLoad ⟨1, ⟨1, 0, 0⟩, .use .consumer ld, 0⟩
      ⟨2, ⟨1, 0, 0⟩, .fence (.run .tmemStore), 0⟩ := by
  simp [Fenced, ld, st]

/-- Dropped bulk wait: the refill races with the store's source read. -/
def unwaited : View := { stores 1 0 with roles := (stores 1 0).roles.modify 1 fun r =>
  { r with body := .loop (ops [.take .consumer, .use .consumer 0 bulk, .fence .bulkCommit, .close .consumer 0]) } }
theorem dropped_bulk_wait : ¬ RaceFree .all unwaited :=
  racy_not_raceFree (ts := [(⟨0, 0, 0⟩, 8, [true, true]), reads 0 4, (⟨0, 0, 0⟩, 4, [true])]) (i := 9) (j := 13)
    (r := 0) (by decide +kernel)

/-- An epoch nobody owns: both readers take the even ones, so lap 1's fill never waits for a reader
of epoch 1, and another producer lane may still be filling it. -/
theorem ownership_hole : ¬ RaceFree .all (turns 0) :=
  racy_not_raceFree (ts := [(⟨0, 0, 0⟩, 6, [true, true]), (⟨0, 0, 1⟩, 6, [true, true]), (⟨1, 0, 0⟩, 4, [true]),
    (⟨2, 0, 0⟩, 4, [true]), (⟨0, 0, 1⟩, 6, [true, true])]) (i := 4) (j := 24) (r := 0) (by decide +kernel)

/-- `remote_scope="cta"`: the peer's stores are not published to the leader (issue 1227). -/
theorem narrow_scope : ¬ RaceFree .all (pair .cta [[0], [0]]) :=
  racy_not_raceFree (ts := [(⟨0, 0, 0⟩, 4, [true]), (⟨0, 1, 0⟩, 4, [true]), (⟨1, 0, 0⟩, 2, [true])]) (i := 5) (j := 9)
    (r := 1) (by decide +kernel)

/-- The peer pays its own word instead of the leader's. -/
theorem wrong_target : ¬ RaceFree .all (pair .clusterSmem [[0], [1]]) :=
  racy_not_raceFree (ts := [(⟨0, 0, 0⟩, 4, [true]), (⟨1, 0, 0⟩, 2, [true]), (⟨0, 1, 0⟩, 2, [true])]) (i := 5) (j := 7)
    (r := 1) (by decide +kernel)

/-- The peer copy's bytes count down on a word the leader does not wait on. -/
theorem wrong_word : ¬ RaceFree .all (landing [0, 1]) :=
  racy_not_raceFree (ts := [(⟨0, 0, 0⟩, 3, [true]), (⟨0, 1, 0⟩, 3, [true]), (⟨1, 0, 0⟩, 2, [true])]) (i := 4) (j := 7)
    (r := 1) (by decide +kernel)

/-- The MMA role stores the stage with ordinary stores, which its `tcgen05.commit` does not publish. -/
def elected : View where
  chan := { depth := 1, producers := [{ role := 0, mech := .umma }], consumers := [{ role := 1, mech := .threads }],
            writes := [store], reads := [load] }
  roles := [{ lanes := 1, body := .loop (ops [.take .producer, .use .producer 0 store, .close .producer 0]) },
            { lanes := 1, body := .loop (ops [.take .consumer, .use .consumer 0 load, .close .consumer 0]) }]
theorem elected_commit : ¬ RaceFree .all elected :=
  racy_not_raceFree (ts := [fills 1, reads 0 2]) (i := 1) (j := 4) (r := 0) (by decide +kernel)

/-- A checker that skips the fences would violate the contract. -/
theorem contract_discriminates : ¬ CertContract fun P V => V.seated P && V.links P := fun h =>
  dropped_proxy_fence (h _ _ (by decide +kernel)).raceFree

/-- Without a consumer wait, an asynchronous commit does not order its effect before the issuer's
next access on the same lane, even with `asyncRelay := true`. -/
def solo : View where
  chan := { depth := 1, producers := [{ role := 0, mech := .umma }], consumers := [],
            writes := [acc, st], reads := [] }
  roles := [{ lanes := 1, body := ops [.take .producer, .use .producer 0 acc, .close .producer 0,
                                       .take .producer, .use .producer 0 st, .close .producer 0] }]

theorem issuer_reuse : ¬ RaceFree .all solo :=
  racy_not_raceFree (ts := [(⟨0, 0, 0⟩, 6, [])]) (i := 1) (j := 4) (r := 0) (by decide +kernel)

end Warpdrive.Cert.Controls
