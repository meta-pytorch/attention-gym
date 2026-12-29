import Warpdrive.Tier2.Moves
import Warpdrive.Cert.Proof

/-! # The invariant that ties a PTX trace to a Tier 1 execution

`Core` relates the machine (trace, barrier words, flights) and the lanes' ghosts to a reachable
`Cert.State`: `pos` sends each Tier 1 event to the trace position of the instruction that made it. The
lemmas here preserve it for each thing a lane or an engine does to the channel. -/
namespace Warpdrive.Tier2
open FencePolicy (Side)
open Cert (Effect)

abbrev fill : Effect := ⟨.smem, .tma, true⟩

abbrev cpWrite : Effect := ⟨.smem, .cpAsync, true⟩

namespace Plan
variable (C : Plan) (l : Launch)

/-- Instruction `a` of lane `t` makes the access `e` to stage `i` for side `s`. -/
def Does (t : Nat) (s : Side) (e : Effect) (i : Nat) : Act → Prop
  | .cp x n => e = cpWrite ∧ C.mech s t = .cpasync ∧ C.inStage i x n = true ∧ s = .producer ∧ C.owns t x n = true
  | .store x n => e = ⟨.smem, .threads, true⟩ ∧ (C.mech s t).manual = true ∧ C.inStage i x n = true ∧ s = .producer ∧
      C.owns t x n = true
  | .load x n => e = ⟨.smem, .threads, false⟩ ∧ (C.mech s t).manual = true ∧ C.inStage i x n = true ∧ s = .consumer
  | .tmemLoad => e = ⟨.tmem, .threads, false⟩ ∧ (C.mech s t).manual = true ∧ C.tmem = true
  | .mma x nx y ny => C.mech s t = .umma ∧ ((C.tmem = true ∧ e = ⟨.tmem, .umma, true⟩) ∨
      (C.tmem = false ∧ e = ⟨.smem, .umma, false⟩ ∧ (C.inStage i x nx = true ∨ C.apart x nx = true) ∧
        (C.inStage i y ny = true ∨ C.apart y ny = true)))
  | .bulkStore x n => e = ⟨.smem, .tma, false⟩ ∧ (C.mech s t).manual = true ∧ C.inStage i x n = true ∧ s = .consumer
  | .copy x n w => e = fill ∧ C.mech s t = .tma ∧ w = C.word s i ∧ ∃ f ∈ C.fills, x = f.at i ∧ n = f.bytes
  | _ => False

/-- Instruction `a` of lane `t` on side `s` makes the Tier 1 event `x`. -/
def Means (t : Nat) (s : Side) (x : Cert.Event) (a : Act) : Prop :=
  match x.act with
  | .take s' => s' = s ∧ (1 ≤ x.epoch / C.depth + 1 - ahead s →
      a = .pass (C.word s.flip (x.epoch % C.depth)) (x.epoch / C.depth + 1 - ahead s))
  | .close s' => s' = s ∧ match C.mech s t with
      | .threads => a = .arrive (C.word s (x.epoch % C.depth)) (x.epoch / C.depth)
      | .umma => a = .commit (C.word s (x.epoch % C.depth))
      | .tma => ∃ b n, a = .copy b n (C.word s (x.epoch % C.depth))
      | .warps => ∃ n, a = .rally n
      | .cpasync => a = .cpArrive (C.word s (x.epoch % C.depth))
  | .use s' e => s' = s ∧ C.Does t s e (x.epoch % C.depth) a
  | .fence (.run k) => C.once = true ∨ a = .fence k
  | .fence .bulkCommit => a = .group
  | .fence (.bulkWait n) => a = .drain n

def Shows (tr : List Event) (i : Nat) (x : Cert.Event) : Prop :=
  ∃ s, ∃ t ∈ C.lanes l s, x.who = C.part s t ∧ ∃ a, tr[i]? = some (.step t a) ∧ C.Means t s x a

/-- `x` reaches the barrier of its stage only when an engine is done. -/
def Sends (s : Side) (x : Cert.Event) : Prop := (x.act = .use s fill ∨ x.act = .close s) ∧
  C.view.chan.signals s x.who.role (·.async) = true

/-- `ph s i`: completed phases of the barrier that side `s` signals for stage `i`. -/
structure Ledger (tr : List Event) (fl : List Flight) (es : List Cert.Event) (pos : Nat → Nat) (ph : Side → Nat → Nat) :
    Prop where
  shows : ∀ x ∈ es, C.Shows l tr (pos x.time) x
  time : ∀ x ∈ es, x.time < es.length
  mono : ∀ {i j}, i ≤ j → j < es.length → pos i ≤ pos j
  bound : ∀ {i}, i < es.length → pos i < tr.length
  flying : ∀ x ∈ es, ∀ s, C.Sends s x → ∀ f ∈ fl, f.pos = pos x.time → ph s (x.epoch % C.depth) = x.epoch / C.depth
  label : ∀ x ∈ es, ∀ s, C.Sends s x → ∀ {j t g : Nat} {a : Act}, tr[j]? = some (.land (pos x.time) t a g) → g = x.epoch / C.depth
  passes : ∀ {j t w c : Nat}, tr[j]? = some (.step t (.pass w c)) → ∀ s, ∀ i < C.depth, w = C.word s i → c ≤ ph s i
  fills : ∀ x ∈ es, ∀ y ∈ es, ∀ s, x.act = .use s fill → y.act = .use s fill → x.epoch = y.epoch → pos x.time ≠ pos y.time →
    ∀ {t a n w t' a' n' w' : Nat}, tr[pos x.time]? = some (.step t (.copy a n w)) →
    tr[pos y.time]? = some (.step t' (.copy a' n' w')) → a + n ≤ a' ∨ a' + n' ≤ a

/-- What lane `t` owes in signals, if it signals for itself or for its warp. -/
structure Owes (R : Ring) (g : Ghost) (s : Side) (t : Nat) : Prop where
  held : g.held = true → g.due = 0
  even : C.head l s t = t → C.byBytes s = false → g.due = 0 → R.sent s t = R.shut s t
  behind : C.head l s t = t → C.byBytes s = false → g.due ≠ 0 → R.shut s t = R.sent s t + 1

structure Tie (cs : Cert.State) (R : Ring) (g : Ghost) (s : Side) (t : Nat) : Prop where
  cont : cs.cont (C.part s t) = g.cont
  taken : cs.taken s (C.part s t) = R.taken s t
  near : Near C.depth g.taken (R.taken s t)
  busy : g.held = true → R.taken s t = R.shut s t + 1 ∧ cs.held s (C.part s t) = [R.shut s t]
  idle : g.held = false → R.taken s t = R.shut s t ∧ cs.held s (C.part s t) = [] ∧ g.todo = none
  owes : C.Owes l R g s t

end Plan

def bytesOf (bs : List Fill) : Nat := (bs.map (·.bytes)).sum

/-- What a flight brings to the barrier at `w`. -/
def Act.due (w : Nat) : Act → Option Nat
  | .copy _ n w' => if w' = w then some n else none
  | .commit w' | .cpArrive w' => if w' = w then some 0 else none
  | _ => none

theorem Act.due_none {w : Nat} {a : Act} : a.due w = none ↔ a.word ≠ some w := by
  cases a <;> simp [Act.due, Act.word]

/-- Flights bring either bytes of a TMA stage or one delayed arrival. -/
def Plan.Kind (C : Plan) (s : Side) (i : Nat) (a : Act) : Prop :=
  (C.byBytes s = true ∧ ∃ x n, a = .copy x n (C.word s i)) ∨
  (C.byBytes s = false ∧ (a = .commit (C.word s i) ∨ a = .cpArrive (C.word s i)))

/-- Non-bulk copies of one lane in the same epoch are not ordered, so require disjoint destinations. -/
def CopyAt (C : Plan) (tr : List Event) (cs : Cert.State) (pos : Nat → Nat) (t : Nat) (x : Cert.Event) (a n : Nat) : Prop :=
  x ∈ cs.tr ∧ x.act = .use .producer cpWrite ∧ x.who = C.part .producer t ∧ tr[pos x.time]? = some (.step t (.cp a n))

structure Copies (C : Plan) (l : Launch) (tr : List Event) (gh : Nat → Ghost) (cs : Cert.State) (pos : Nat → Nat)
    (R : Ring) : Prop where
  current : ∀ t ∈ C.lanes l .producer, ∀ x a n, CopyAt C tr cs pos t x a n →
    x.epoch < R.shut .producer t ∨ (x.epoch = R.shut .producer t ∧ (a, n) ∈ (gh t).copied)
  apart : ∀ t ∈ C.lanes l .producer, ∀ x a n y b k, CopyAt C tr cs pos t x a n → CopyAt C tr cs pos t y b k →
    x.epoch = y.epoch → pos x.time ≠ pos y.time → a + n ≤ b ∨ b + k ≤ a

structure Core (C : Plan) (l : Launch) (tr : List Event) (word : Nat → Word) (fl : List Flight) (gh : Nat → Ghost)
    (cs : Cert.State) (pos : Nat → Nat) (R : Ring) : Prop where
  log : Log tr fl
  good : Good (C.shape l) R
  wired : ∀ s, ∀ i < C.depth, R.word s i = word (C.word s i)
  air : ∀ s, ∀ i < C.depth, (R.fly s i).Perm (fl.filterMap fun f => f.act.due (C.word s i))
  kinds : ∀ f ∈ fl, ∀ s, ∀ i < C.depth, f.act.word = some (C.word s i) →
    C.Kind s i f.act
  reach : Cert.Reach C.view cs
  ties : ∀ s, ∀ t ∈ C.lanes l s, C.Tie l cs R (gh t) s t
  rest : ∀ t ∈ C.lanes l .producer, C.byBytes .producer = true → R.rest = (gh t).todo.map bytesOf
  norest : C.byBytes .producer ≠ true → R.rest = none
  todo : ∀ t ∈ C.lanes l .producer, ∀ bs, (gh t).todo = some bs → (∀ b ∈ bs, b ∈ C.fills) ∧ bs.Nodup
  closes : ∀ s, ∀ t ∈ C.lanes l s, ∀ n < R.shut s t, ∃ x ∈ cs.tr, x.act = .close s ∧ x.who = C.part s t ∧ x.epoch = n
  ledger : C.Ledger l tr fl cs.tr pos fun s i => (R.word s i).phase
  left : ∀ t ∈ C.lanes l .producer, C.byBytes .producer = true → R.taken .producer t = R.shut .producer t + 1 →
    ∀ x ∈ cs.tr, x.act = .use .producer fill → x.epoch = R.shut .producer t → ∃ bs, (gh t).todo = some bs ∧
      ∀ {t' a n w : Nat}, tr[pos x.time]? = some (.step t' (.copy a n w)) → ∀ b ∈ bs,
        a + n ≤ b.at (x.epoch % C.depth) ∨ b.at (x.epoch % C.depth) + b.bytes ≤ a
  once : C.once = true → ∀ t ∈ C.lanes l .producer, R.taken .producer t ≤ C.depth
  /-- A signaled stage was given back before its phase completed, by every lane that the signal is for. -/
  relayed : ∀ s t, (C.mech s t).manual = true → t ∈ C.lanes l s → ∀ x ∈ cs.tr, x.act = .close s → x.who = C.part s t →
    x.epoch < R.sent s t → HB C.policy tr (.at (pos x.time)) (.phase (C.word s (x.epoch % C.depth)) (x.epoch / C.depth))

  copies : Copies C l tr gh cs pos R

variable {C : Plan} {l : Launch} {T : Nat}

theorem Edge.mono {P : Cert.Policy} {tr tr' : List Event} (h : tr <+: tr') {x y : Node} (e : Edge P tr x y) : Edge P tr' x y := by
  obtain ⟨u, rfl⟩ := h
  have up : ∀ {i : Nat} {a : Event}, tr[i]? = some a → (tr ++ u)[i]? = some a := fun h => by
    rw [List.getElem?_append_left (lt_of_get h)]; exact h
  cases e with
  | po a b c => exact .po (up a) (up b) c
  | issue a b c => exact .issue (up a) (up b) c
  | warp p w a b c => exact .warp p w (up a) (up b) c
  | drain a b c => exact .drain (up a) (up b) (by rwa [groups_append (Nat.le_of_lt (lt_of_get b))])
  | arrive a => exact .arrive (up a)
  | expect a => exact .expect (up a)
  | fill a => exact .fill (up a)
  | cp a b c => exact .cp (up a) (up b) c
  | commit a b c => exact .commit (up a) (up b) c
  | relay p a b c d => exact .relay p (up a) (up b) c d
  | sync a => exact .sync (up a)

theorem HB.mono {P : Cert.Policy} {tr tr' : List Event} (h : tr <+: tr') {x y : Node} (e : HB P tr x y) : HB P tr' x y := by
  induction e with
  | one e => exact .one (e.mono h)
  | @trans x y z _ t _ a b =>
    refine .trans a ?_ b
    cases y with
    | «at» i =>
      obtain ⟨t', a', g⟩ := t
      obtain ⟨u, rfl⟩ := h
      exact ⟨t', a', by rw [List.getElem?_append_left (lt_of_get g)]; exact g⟩
    | phase => trivial

/-! ## The ledger -/

theorem Plan.Shows.snoc {tr : List Event} {i x} (e : Event) (h : C.Shows l tr i x) : C.Shows l (tr ++ [e]) i x := by
  obtain ⟨s, t, m, w, a, g, h⟩ := h
  exact ⟨s, t, m, w, a, at_snoc.mpr (.inl g), h⟩

theorem Plan.Shows.sends {tr : List Event} {i x s} (h : C.Shows l tr i x) (F : C.Fit l T) (sd : C.Sends s x) :
    ∃ t ∈ C.lanes l s, x.who = C.part s t ∧ ∃ a, tr[i]? = some (.step t a) ∧
    a.word = some (C.word s (x.epoch % C.depth)) ∧ a.async = true := by
  obtain ⟨s', t, m, w, a, g, h⟩ := h
  obtain ⟨h1, h2⟩ := sd
  unfold Plan.Means at h
  rcases h1 with h1 | h1 <;> rw [h1] at h <;> obtain ⟨rfl, h⟩ := h <;> refine ⟨t, m, w, a, g, ?_⟩
  · cases a with
    | copy b n w' => obtain ⟨-, -, rfl, -⟩ := h; exact ⟨rfl, rfl⟩
    | _ => exact absurd h (by simp [Plan.Does, fill])
  · rw [w, F.signal m] at h2
    split at h <;> rename_i e <;> (try (rw [e] at h2; cases h2))
    · subst h; exact ⟨rfl, rfl⟩
    · obtain ⟨b, n, rfl⟩ := h; exact ⟨rfl, rfl⟩
    · subst h; exact ⟨rfl, rfl⟩

namespace Plan.Ledger
variable {tr : List Event} {fl fl' : List Flight} {es : List Cert.Event} {pos : Nat → Nat} {ph ph' : Side → Nat → Nat}

/-- The machine moves on; the Tier 1 trace stays. -/
theorem event (B : C.Ledger l tr fl es pos ph) (L : Log tr fl) (F : C.Fit l T) (e : Event)
    (hfl : ∀ f ∈ fl', f ∈ fl ∨ f.pos = tr.length)
    (hph : ∀ s, ∀ i < C.depth, ph' s i = ph s i ∨ (ph s i ≤ ph' s i ∧ ∀ f ∈ fl', f ∈ fl → f.act.word ≠ some (C.word s i)))
    (hpass : ∀ t w c, e = .step t (.pass w c) → ∀ s, ∀ i < C.depth, w = C.word s i → c ≤ ph' s i)
    (hland : ∀ i t a g, e = .land i t a g → ∀ x ∈ es, ∀ s, C.Sends s x → pos x.time = i → g = x.epoch / C.depth) :
    C.Ledger l (tr ++ [e]) fl' es pos ph' := by
  have old : ∀ x ∈ es, ∀ {y}, (tr ++ [e])[pos x.time]? = some y → tr[pos x.time]? = some y := by
    intro x m y h
    rcases at_snoc.mp h with h | ⟨h, -⟩
    · exact h
    · exact absurd h (Nat.ne_of_lt (B.bound (B.time x m)))
  refine ⟨fun x m => (B.shows x m).snoc e, B.time, B.mono, fun h => ?_, ?_, ?_, ?_, ?_⟩
  · have := B.bound h; simp; omega
  · intro x m s sd f fm fp
    rcases hfl f fm with fm' | h
    · have b := B.flying x m s sd f fm' fp
      rcases hph s _ (Nat.mod_lt x.epoch F.depth) with h | ⟨-, h⟩
      · rw [h, b]
      · obtain ⟨t, -, -, a, g, w, -⟩ := (B.shows x m).sends F sd
        have := (L.flying f fm').1
        rw [fp, g] at this
        simp only [Option.some.injEq, Event.step.injEq] at this
        exact absurd (this.2 ▸ w) (h f fm fm')
    · have := B.bound (B.time x m); omega
  · intro x m s sd j t a g h
    rcases at_snoc.mp h with h | ⟨-, h⟩
    · exact B.label x m s sd h
    · exact hland _ _ _ _ h x m s sd rfl
  · intro j t w c h s i hi e'
    rcases at_snoc.mp h with h | ⟨-, h⟩
    · have := B.passes h s i hi e'
      rcases hph s i hi with h | ⟨h, -⟩
      · rw [h]; exact this
      · exact Nat.le_trans this h
    · exact hpass _ _ _ h s i hi e'
  · intro x m y m' s a a' ep ne t b n w t' b' n' w' h h'
    exact B.fills x m y m' s a a' ep ne (old x m h) (old y m' h')

/-- A Tier 1 event of the instruction at the end of the trace. -/
theorem log {p : Nat} (B : C.Ledger l tr fl es pos ph) (len : tr.length = p + 1) {x : Cert.Event} (tm : x.time = es.length)
    (sh : C.Shows l tr p x) (hfly : ∀ s, C.Sends s x → ph s (x.epoch % C.depth) = x.epoch / C.depth)
    (nl : ∀ {j t g : Nat} {a : Act}, tr[j]? ≠ some (.land p t a g))
    (hfill : ∀ s, x.act = .use s fill → ∀ y ∈ es, y.act = .use s fill → y.epoch = x.epoch → pos y.time ≠ p →
      ∀ {t a n w t' a' n' w' : Nat}, tr[p]? = some (.step t (.copy a n w)) →
      tr[pos y.time]? = some (.step t' (.copy a' n' w')) → a' + n' ≤ a ∨ a + n ≤ a') :
    C.Ledger l tr fl (x :: es) (fun i => if i = es.length then p else pos i) ph := by
  have at_ : ∀ y ∈ es, (if y.time = es.length then p else pos y.time) = pos y.time := fun y m =>
    if_neg (Nat.ne_of_lt (B.time y m))
  have ax : (if x.time = es.length then p else pos x.time) = p := if_pos tm
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, B.passes, ?_⟩
  · intro y m
    rcases List.mem_cons.mp m with rfl | m
    · rw [ax]; exact sh
    · rw [at_ y m]; exact B.shows y m
  · intro y m
    rcases List.mem_cons.mp m with rfl | m
    · simp [tm]
    · have := B.time y m; simp; omega
  · intro i j le lt
    simp only [List.length_cons] at lt
    dsimp only
    split <;> split
    · exact Nat.le_refl _
    · omega
    · have := B.bound (i := i) (by omega); omega
    · exact B.mono le (by omega)
  · intro i lt
    simp only [List.length_cons] at lt
    dsimp only
    split
    · omega
    · exact B.bound (by omega)
  · intro y m s sd f fm fp
    rcases List.mem_cons.mp m with rfl | m
    · exact hfly s sd
    · rw [at_ y m] at fp; exact B.flying y m s sd f fm fp
  · intro y m s sd j t a g h
    rcases List.mem_cons.mp m with rfl | m
    · rw [ax] at h; exact absurd h nl
    · rw [at_ y m] at h; exact B.label y m s sd h
  · intro y m z m' s a a' ep ne t b n w t' b' n' w' h h'
    rcases List.mem_cons.mp m with rfl | my <;> rcases List.mem_cons.mp m' with rfl | mz
    · exact absurd rfl ne
    · rw [ax, at_ z mz] at ne; rw [ax] at h; rw [at_ z mz] at h'
      exact (hfill s a z mz a' ep.symm ne.symm h h').symm
    · rw [ax, at_ y my] at ne; rw [ax] at h'; rw [at_ y my] at h
      exact hfill s a' y my a ep ne h' h
    · rw [at_ y my, at_ z mz] at ne; rw [at_ y my] at h; rw [at_ z mz] at h'
      exact B.fills y my z mz s a a' ep ne h h'

end Plan.Ledger

/-! ## Lanes -/

theorem Plan.Fit.counted (F : C.Fit l T) {s t} (m : t ∈ C.lanes l s) (h : (C.mech s t).manual = true) :
    C.byBytes s = false := by
  apply eq_false_of_ne_true; intro b
  rw [(F.bytes m).mp b] at h; cases h

def setg (gh : Nat → Ghost) (t : Nat) (g : Ghost) : Nat → Ghost := fun u => if u = t then g else gh u
@[simp] theorem setg_self {gh t g} : setg gh t g t = g := by simp [setg]
theorem setg_ne {gh t g t'} (h : t' ≠ t) : setg gh t g t' = gh t' := if_neg h

theorem Plan.Fit.part_ne (F : C.Fit l T) {s s' t t'} (m : t ∈ C.lanes l s) (m' : t' ∈ C.lanes l s') (ne : ¬(s' = s ∧ t' = t)) :
    ¬(s' = s ∧ C.part s' t' = C.part s t) ∧ C.part s' t' ≠ C.part s t ∧ t' ≠ t := by
  have h : C.part s' t' ≠ C.part s t := fun e => ne (F.uniq m' m e)
  refine ⟨fun c => h c.2, h, ?_⟩
  rintro rfl
  have a := F.side.mp m; have b := F.side.mp m'
  rw [a] at b; exact ne ⟨(Option.some.inj b).symm, rfl⟩

/-- A step of one crew lane leaves the ties of the others. -/
theorem ties_update (F : C.Fit l T) {cs cs' : Cert.State} {R R' : Ring} {gh : Nat → Ghost} {g : Ghost} {s t} (m : t ∈ C.lanes l s)
    (old : ∀ s, ∀ t ∈ C.lanes l s, C.Tie l cs R (gh t) s t) (new : C.Tie l cs' R' g s t)
    (cont : ∀ q, q ≠ C.part s t → cs'.cont q = cs.cont q)
    (taken : ∀ s' q, ¬(s' = s ∧ q = C.part s t) → cs'.taken s' q = cs.taken s' q)
    (held : ∀ s' q, ¬(s' = s ∧ q = C.part s t) → cs'.held s' q = cs.held s' q)
    (rt : ∀ s' t', ¬(s' = s ∧ t' = t) → R'.taken s' t' = R.taken s' t')
    (rs : ∀ s' t', ¬(s' = s ∧ t' = t) → R'.shut s' t' = R.shut s' t')
    (rn : ∀ s' t', ¬(s' = s ∧ t' = t) → C.head l s' t' = t' → R'.sent s' t' = R.sent s' t') :
    ∀ s, ∀ t' ∈ C.lanes l s, C.Tie l cs' R' (setg gh t g t') s t' := by
  intro s' t' m'
  by_cases e : s' = s ∧ t' = t
  · obtain ⟨rfl, rfl⟩ := e; rw [setg_self]; exact new
  · obtain ⟨a, b, c⟩ := F.part_ne m m' e
    obtain ⟨o1, o2, o3, o4, o5, o6⟩ := old s' t' m'
    have : setg gh t g t' = gh t' := by simp [setg, c]
    rw [this]
    refine ⟨(cont _ b).trans o1, ?_, ?_, ?_, ?_, o6.held, fun h m d => ?_, fun h m d => ?_⟩
    · rw [taken _ _ a, rt _ _ e]; exact o2
    · rw [rt _ _ e]; exact o3
    · rw [rt _ _ e, rs _ _ e, held _ _ a]; exact o4
    · rw [rt _ _ e, rs _ _ e, held _ _ a]; exact o5
    · rw [rn _ _ e h, rs _ _ e]; exact o6.even h m d
    · rw [rn _ _ e h, rs _ _ e]; exact o6.behind h m d

/-- The stage of the last epoch a lane took. -/
theorem Near.slot {g : Ghost} {n : Nat} (pos : 0 < C.depth) (h : Near C.depth g.taken (n + 1)) : C.slot g = n % C.depth := by
  unfold Plan.slot
  rcases h with ⟨e, -⟩ | ⟨h1, h2, -, q, e⟩
  · rw [e]; rfl
  · have : n = (g.taken - 1) + C.depth * (2 * q) := by
      have e' : 2 * C.depth * q = C.depth * (2 * q) := by rw [Nat.mul_comm 2 C.depth, Nat.mul_assoc]
      omega
    rw [this, Nat.add_mul_mod_self_left]

theorem Plan.Tie.slot {cs R g s t} (pos : 0 < C.depth) (H : C.Tie l cs R g s t) (h : g.held = true) :
    C.slot g = R.shut s t % C.depth := by
  exact Near.slot pos ((H.busy h).1 ▸ H.near)

/-- Every use is of an epoch its lane took. -/
theorem use_taken (F : C.Fit l T) {cs : Cert.State} (r : Cert.Reach C.view cs) {x : Cert.Event} (m : x ∈ cs.tr) {s e t} (tm : t ∈ C.lanes l s)
    (a : x.act = .use s e) (w : x.who = C.part s t) : x.epoch < cs.taken s (C.part s t) := by
  have i := Cert.inv F.check r
  obtain ⟨-, ⟨y, ym, ya, yw, ye, -⟩, -⟩ := i.uses x m s e a
  obtain ⟨-, -, h⟩ := i.takes y ym s ya
  have := h _ (F.seat tm) (by rw [yw, w]; rfl)
  obtain ⟨j, lt, e⟩ := this
  rw [yw, w] at lt
  rw [← ye, e]; simpa [Crew.seat] using lt

/-! ## Grants -/

theorem lt_of_laps {d k m : Nat} (pos : 0 < d) (h : m / d < laps d k (m % d)) : m < k := by
  rcases Nat.lt_or_ge m k with h' | h'
  · exact h'
  · have := laps_mono (i := m % d) pos (Nat.mod_lt _ pos) h'
    rw [laps_at] at this; omega

theorem Core.grant {tr word fl gh cs pos R} (B : Core C l tr word fl gh cs pos R) (F : C.Fit l T) {s t n}
    (all : n / C.depth + 1 ≤ (R.word s.flip (n % C.depth)).phase + ahead s) :
    Cert.Grant C.view cs.tr s (C.part s t) n := by
  intro q m aw own _
  obtain ⟨⟨live, lane⟩, seat, sm, role, -⟩ := own
  obtain ⟨b, bm, qe⟩ := F.covers sm role ⟨live, lane⟩
  have hi : n % C.depth < C.depth := Nat.mod_lt _ F.depth
  have dn := B.good.base (s := s.flip) hi b bm
  have al := all
  have lt : m < R.shut s.flip b := by
    have ap := F.depth
    cases s <;> simp only [Cert.Awaits, ahead, Side.flip, Plan.shape] at *
    · change m + C.depth = n at aw
      subst aw
      rw [Nat.add_mod_right] at dn al
      rw [Nat.add_div_right _ ap] at al
      exact lt_of_laps ap (by omega)
    · subst aw
      exact lt_of_laps ap (by omega)
  obtain ⟨x, xm, xa, xw, xe⟩ := B.closes _ b bm m lt
  exact ⟨x, xm, xa, xw.trans qe.symm, xe⟩

end Warpdrive.Tier2
