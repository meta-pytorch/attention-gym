/-! # CTA named barriers as counted rounds

`NamedBarrier`, `NamedBarriers` and `sync="named"` channels in `attn_gym/warpdrive/named.py`
and `channels.py` lower to `barrier.cta.sync id, n` and `barrier.cta.arrive id, n`. The
machine below is a reading of PTX 9.4 §9.7.15.1 (assumptions NB1-NB7 in ../NamedRound.md):
an ID is an arrival counter that completes and reinitializes at its `n`-th arrival, whoever
made it; `sync` returns only once the generation its own arrival joined has completed;
`arrive` returns at once.

`Bar.Sound.arrive` is the reusable step: with the count equal to the number of enrolled
threads, an arrival by an enrolled thread that is not yet in the open generation keeps every
completed generation equal to the enrolled set, once each. `SyncOnly.exact` and `Handshake`
derive that freshness from blocking, `Bar.Reach.oneShot` from single use; the controls at the
end drop one premise each.

Not covered: the extraction of a program from Python or PTX, `barrier.red`, threads that
exit, lanes of one warp that execute different instructions, different counts on one ID,
memory (NB6 is applied in prose), cross-CTA use, the turnstile, and hardware scheduling. -/
namespace Warpdrive.NamedRound

variable {T B : Type}

/-! ## One ID -/

/-- NB1. `cur`: arrivals of the open generation, newest first. `log`: completed generations,
newest first. There is no participant set and no phase. -/
structure Bar (T : Type) where
  cur : List T := []
  log : List (List T) := []
  deriving DecidableEq

namespace Bar

def gen (b : Bar T) : Nat := b.log.length

/-- The `n`-th arrival completes the generation and reinitializes the barrier. -/
def arrive (n : Nat) (b : Bar T) (t : T) : Bar T :=
  if n ≤ b.cur.length + 1 then ⟨[], (t :: b.cur) :: b.log⟩ else ⟨t :: b.cur, b.log⟩

theorem arrive_cases (n : Nat) (b : Bar T) (t : T) :
    (n ≤ b.cur.length + 1 ∧ b.arrive n t = ⟨[], (t :: b.cur) :: b.log⟩) ∨
      (b.cur.length + 1 < n ∧ b.arrive n t = ⟨t :: b.cur, b.log⟩) := by
  unfold arrive; split
  · exact .inl ⟨‹_›, rfl⟩
  · exact .inr ⟨by omega, rfl⟩

end Bar

private theorem short [DecidableEq T] : ∀ {l m : List T}, l.Nodup → (∀ a ∈ l, a ∈ m) →
    l.length ≤ m.length
  | [], _, _, _ => Nat.zero_le _
  | a :: l, m, nd, sub => by
    obtain ⟨fresh, nd⟩ := List.nodup_cons.mp nd
    have mem := sub a List.mem_cons_self
    have := short (m := m.erase a) nd fun b hb =>
      (List.mem_erase_of_ne (by rintro rfl; exact fresh hb)).mpr (sub b (List.mem_cons_of_mem _ hb))
    have := List.length_erase_of_mem mem
    have := List.length_pos_of_mem mem
    simp only [List.length_cons]; omega

/-- Pigeonhole: distinct arrivals drawn from `m`, at least as many as `m` has, include it. -/
private theorem covers [DecidableEq T] : ∀ {l m : List T}, l.Nodup → (∀ a ∈ l, a ∈ m) →
    m.length ≤ l.length → ∀ a ∈ m, a ∈ l
  | [], m, _, _, le => by
    intro a h; have := List.length_pos_of_mem h; simp only [List.length_nil] at le; omega
  | a :: l, m, nd, sub, le => by
    obtain ⟨fresh, nd⟩ := List.nodup_cons.mp nd
    have mem := sub a List.mem_cons_self
    have rest := covers (m := m.erase a) nd
      (fun b hb => (List.mem_erase_of_ne (by rintro rfl; exact fresh hb)).mpr
        (sub b (List.mem_cons_of_mem _ hb)))
      (by
        have := List.length_erase_of_mem mem
        have := List.length_pos_of_mem mem
        simp only [List.length_cons] at le; omega)
    intro b hb
    by_cases eq : b = a
    · exact eq ▸ List.mem_cons_self
    · exact List.mem_cons_of_mem _ (rest b ((List.mem_erase_of_ne eq).mpr hb))

/-- A generation in which every enrolled thread arrived, once. -/
def Exact (members g : List T) : Prop := g.Nodup ∧ ∀ t, t ∈ g ↔ t ∈ members

/-- The count is the number of distinct enrolled threads. -/
structure Enrolled (members : List T) (n : Nat) : Prop where
  distinct : members.Nodup
  size : members.length = n

/-- What one arrival owes: an enrolled thread that is not yet in the open generation. -/
def Fresh (members : List T) (b : Bar T) (t : T) : Prop := t ∈ members ∧ t ∉ b.cur

structure Bar.Sound (members : List T) (b : Bar T) : Prop where
  distinct : b.cur.Nodup
  enrolled : ∀ t ∈ b.cur, t ∈ members
  logged : ∀ g ∈ b.log, Exact members g

theorem Bar.Sound.arrive [DecidableEq T] {members : List T} {n : Nat} {b : Bar T} {t : T}
    (e : Enrolled members n) (ok : b.Sound members) (f : Fresh members b t) :
    (b.arrive n t).Sound members := by
  have nd : (t :: b.cur).Nodup := List.nodup_cons.mpr ⟨f.2, ok.distinct⟩
  have sub : ∀ u ∈ t :: b.cur, u ∈ members := by
    intro u h
    rcases List.mem_cons.mp h with rfl | h
    · exact f.1
    · exact ok.enrolled u h
  rcases Bar.arrive_cases n b t with ⟨full, eq⟩ | ⟨_, eq⟩ <;> rw [eq]
  · refine ⟨List.nodup_nil, by simp, ?_⟩
    intro g h
    rcases List.mem_cons.mp h with rfl | h
    · exact ⟨nd, fun u => ⟨sub u, covers nd sub (by rw [e.size]; simpa using full) u⟩⟩
    · exact ok.logged g h
  · exact ⟨nd, sub, ok.logged⟩

/-- States reached by arrivals that each satisfy `ok`. -/
inductive Bar.Reach (n : Nat) (ok : Bar T → T → Prop) : Bar T → Prop
  | init : Reach n ok {}
  | arrive {b t} : Reach n ok b → ok b t → Reach n ok (b.arrive n t)

/-- The author's obligation in `named.py`, stated on the counter alone. -/
theorem Bar.Reach.exact [DecidableEq T] {members : List T} {n : Nat} {b : Bar T}
    (e : Enrolled members n) (r : Bar.Reach n (Fresh members) b) : b.Sound members := by
  induction r with
  | init => exact ⟨List.nodup_nil, by simp, by simp⟩
  | arrive _ f ih => exact ih.arrive e f

/-- One-shot use: the arriving thread has not arrived on this ID before in the launch. -/
def Unused (members : List T) (b : Bar T) (t : T) : Prop :=
  t ∈ members ∧ t ∉ b.cur ∧ ∀ g ∈ b.log, t ∉ g

/-- A one-shot flag has at most one generation, and it is the enrolled set: `arrive`-only
publishers need no acknowledgement because there is no second generation to join. -/
theorem Bar.Reach.oneShot [DecidableEq T] {members : List T} {n : Nat} {b : Bar T}
    (e : Enrolled members n) (r : Bar.Reach n (Unused members) b) :
    b.Sound members ∧ b.gen ≤ 1 := by
  suffices h : b.Sound members ∧ (b.log = [] ∨ ∃ g, b.log = [g]) by
    refine ⟨h.1, ?_⟩
    rcases h.2 with e | ⟨g, e⟩ <;> simp [Bar.gen, e]
  induction r with
  | init => exact ⟨⟨List.nodup_nil, by simp, by simp⟩, .inl rfl⟩
  | @arrive b t _ f ih =>
    obtain ⟨sound, single⟩ := ih
    have empty : b.log = [] := by
      rcases single with e | ⟨g, e⟩
      · exact e
      · exact absurd (((sound.logged g (by simp [e])).2 t).mpr f.1) (f.2.2 g (by simp [e]))
    refine ⟨sound.arrive e ⟨f.1, f.2.1⟩, ?_⟩
    rcases Bar.arrive_cases n b t with ⟨_, to⟩ | ⟨_, to⟩ <;> rw [to, empty]
    · exact .inr ⟨_, rfl⟩
    · exact .inl rfl

/-! ## Threads -/

def upd {A V : Type} [DecidableEq A] (f : A → V) (a : A) (v : V) : A → V :=
  fun x => if x = a then v else f x

/-- The barrier instructions of one launch, per thread and in program order. -/
structure Prog (T B : Type) where
  len : T → Nat
  bar : T → Nat → B
  /-- `sync` (true) or `arrive` (false). -/
  waits : T → Nat → Bool
  /-- NB4: one count per ID. -/
  count : B → Nat

/-- `pc`: barrier instructions issued. `ticket`: the ID and generation a blocked `sync`
joined (NB3). -/
structure Sys (T B : Type) where
  bars : B → Bar T
  pc : T → Nat
  ticket : T → Option (B × Nat)

namespace Sys
variable [DecidableEq T] [DecidableEq B]

def init : Sys T B := ⟨fun _ => {}, fun _ => 0, fun _ => none⟩

/-- Thread `t` executes its next barrier instruction. -/
def issue (P : Prog T B) (s : Sys T B) (t : T) : Sys T B :=
  let id := P.bar t (s.pc t)
  { bars := upd s.bars id ((s.bars id).arrive (P.count id) t)
    pc := upd s.pc t (s.pc t + 1)
    ticket := if P.waits t (s.pc t) then upd s.ticket t (some (id, (s.bars id).gen)) else s.ticket }

/-- A `sync` returns. -/
def ret (s : Sys T B) (t : T) : Sys T B := { s with ticket := upd s.ticket t none }

end Sys

inductive Reach [DecidableEq T] [DecidableEq B] (P : Prog T B) : Sys T B → Prop
  | init : Reach P .init
  | issue {s} (t : T) : Reach P s → s.pc t < P.len t → s.ticket t = none → Reach P (s.issue P t)
  | ret {s} (t : T) (id : B) (g : Nat) : Reach P s → s.ticket t = some (id, g) →
      g < (s.bars id).gen → Reach P (s.ret t)

section Shapes
variable [DecidableEq T] [DecidableEq B] {P : Prog T B} {s : Sys T B} {id : B}
  {members : List T}

/-! ## Reusable rendezvous: only `sync` -/

/-- Every instruction on `id` is a `sync` by an enrolled thread. Other IDs are unconstrained. -/
structure SyncOnly (P : Prog T B) (id : B) (members : List T) : Prop where
  enrolled : Enrolled members (P.count id)
  member : ∀ t i, i < P.len t → P.bar t i = id → t ∈ members
  waits : ∀ t i, i < P.len t → P.bar t i = id → P.waits t i = true

/-- A thread in the open generation is still blocked on it, so it cannot arrive again: every
generation is the enrolled set, with no obligation left to the author. -/
theorem SyncOnly.exact (h : SyncOnly P id members) (r : Reach P s) :
    (s.bars id).Sound members ∧
      ∀ t ∈ (s.bars id).cur, s.ticket t = some (id, (s.bars id).gen) := by
  induction r with
  | init => exact ⟨⟨List.nodup_nil, by simp [Sys.init], by simp [Sys.init]⟩, by simp [Sys.init]⟩
  | @issue s t _ more free ih =>
    obtain ⟨sound, blocked⟩ := ih
    by_cases eq : P.bar t (s.pc t) = id
    · have fresh : Fresh members (s.bars id) t :=
        ⟨h.member t _ more eq, fun m => by simp [blocked t m] at free⟩
      have next := sound.arrive h.enrolled fresh
      simp only [Sys.issue, eq, upd, if_true, h.waits t _ more eq]
      refine ⟨next, fun u m => ?_⟩
      rcases Bar.arrive_cases (P.count id) (s.bars id) t with ⟨_, to⟩ | ⟨_, to⟩ <;>
        rw [to] at m ⊢
      · simp at m
      · by_cases same : u = t
        · simp [same, Bar.gen]
        · simp only [same, if_false, Bar.gen]
          exact blocked u (by simpa [same] using m)
    · have other : id ≠ P.bar t (s.pc t) := fun e => eq e.symm
      simp only [Sys.issue, upd, other, if_false]
      refine ⟨sound, fun u m => ?_⟩
      have ne : u ≠ t := by rintro rfl; simp [blocked u m] at free
      split
      · simpa [upd, ne] using blocked u m
      · exact blocked u m
  | @ret s t id' g _ held done ih =>
    obtain ⟨sound, blocked⟩ := ih
    refine ⟨sound, fun u m => ?_⟩
    have ne : u ≠ t := by
      rintro rfl
      have := blocked u m
      simp only [held, Option.some.injEq, Prod.mk.injEq] at this
      obtain ⟨rfl, rfl⟩ := this
      omega
    simpa [Sys.ret, upd, ne] using blocked u m

/-! ## Runs -/

inductive Ev (T : Type) where
  | go (t : T)
  | back (t : T)

def Sys.step (P : Prog T B) (s : Sys T B) : Ev T → Option (Sys T B)
  | .go t => if s.pc t < P.len t ∧ s.ticket t = none then some (s.issue P t) else none
  | .back t =>
    match s.ticket t with
    | some (id, g) => if g < (s.bars id).gen then some (s.ret t) else none
    | none => none

def Sys.exec (P : Prog T B) (s : Sys T B) : List (Ev T) → Option (Sys T B)
  | [] => some s
  | e :: es => (s.step P e).bind (·.exec P es)

/-- The state after `es` from launch. -/
def after (P : Prog T B) (es : List (Ev T)) : Sys T B := (Sys.init.exec P es).getD .init

private theorem Reach.step (r : Reach P s) {e : Ev T} {s' : Sys T B}
    (h : s.step P e = some s') : Reach P s' := by
  cases e with
  | go t =>
    simp only [Sys.step] at h
    split at h
    · cases h; exact r.issue t ‹_ ∧ _›.1 ‹_ ∧ _›.2
    · cases h
  | back t =>
    simp only [Sys.step] at h
    split at h
    · split at h
      · cases h; exact r.ret t _ _ ‹_› ‹_›
      · cases h
    · cases h

private theorem Reach.exec : ∀ {es : List (Ev T)} {s s' : Sys T B}, Reach P s →
    s.exec P es = some s' → Reach P s'
  | [], _, _, r, h => by cases h; exact r
  | e :: es, s, _, r, h => by
    simp only [Sys.exec] at h
    cases to : s.step P e with
    | none => simp [to] at h
    | some mid => exact Reach.exec (r.step to) (by simpa [to] using h)

/-- An accepted event list is a run of the machine. -/
theorem ran {P : Prog T B} {es : List (Ev T)} (ok : (Sys.init.exec P es).isSome = true) :
    Reach P (after P es) := by
  unfold after
  cases to : Sys.init.exec P es with
  | none => simp [to] at ok
  | some s => exact Reach.init.exec to

end Shapes

/-! ## Handshake: two IDs used alternately

`false` is the ID every thread uses first (a named channel slot's EMPTY barrier, FA4's
`pv_issued`), `true` the other (FULL, `qk_issued`). A producer is `sync false; arrive true`
repeated; a consumer is the seed `arrive false`, then `sync true; arrive false` repeated. -/

def bit : Bool → Nat
  | true => 1
  | false => 0

/-- Index of the instruction that joins the generation now open on `b`. -/
def rnd (s : Sys T Bool) (b : Bool) : Nat := 2 * (s.bars b).gen + bit b

theorem rnd_false (s : Sys T Bool) : rnd s false = 2 * (s.bars false).gen := rfl
theorem rnd_true (s : Sys T Bool) : rnd s true = 2 * (s.bars true).gen + 1 := rfl

/-- Every thread is enrolled on both IDs with the same count, its instructions alternate
between them starting on `false`, and it never executes two `arrive`s in a row. -/
structure Handshake (P : Prog T Bool) (members : List T) (n : Nat) : Prop where
  enrolled : Enrolled members n
  total : ∀ t, t ∈ members
  pos : 0 < n
  count : ∀ b, P.count b = n
  bar : ∀ t i, P.bar t i = decide (i % 2 = 1)
  alternate : ∀ t i, P.waits t i = true ∨ P.waits t (i + 1) = true

section Hand
variable [DecidableEq T] {P : Prog T Bool} {s : Sys T Bool} {members : List T} {n : Nat}

structure Inv (P : Prog T Bool) (members : List T) (n : Nat) (s : Sys T Bool) : Prop where
  skew : rnd s true ≤ rnd s false + 1 ∧ rnd s false ≤ rnd s true + 1
  sound : ∀ b, (s.bars b).Sound members
  room : ∀ b, (s.bars b).cur.length < n
  joined : ∀ b t, t ∈ (s.bars b).cur ↔ rnd s b < s.pc t
  floor : ∀ b t, rnd s b ≤ s.pc t + 1
  ceil : ∀ b t, s.pc t ≤ rnd s b + 2
  /-- An unblocked thread in an open generation got there by `arrive`. -/
  free : ∀ t, s.ticket t = none → ∀ b, rnd s b < s.pc t → P.waits t (rnd s b) = false
  held : ∀ t b g, s.ticket t = some (b, g) → s.pc t = 2 * g + bit b + 1

private theorem both {p : Bool → Prop} (b : Bool) (hb : p b) (ho : p (!b)) : ∀ x, p x := by
  intro x; cases b <;> cases x <;> assumption

omit [DecidableEq T] in
private theorem Inv.joins (h : Handshake P members n) (inv : Inv P members n s) {t : T}
    (free : s.ticket t = none) : rnd s (P.bar t (s.pc t)) = s.pc t := by
  have sk := inv.skew
  have f0 := inv.free t free false
  have f1 := inv.free t free true
  have fl0 := inv.floor false t
  have fl1 := inv.floor true t
  have c0 := inv.ceil false t
  have c1 := inv.ceil true t
  have notBoth : ¬ (rnd s false < s.pc t ∧ rnd s true < s.pc t) := by
    rintro ⟨a, b⟩
    have w0 := f0 a
    have w1 := f1 b
    have adj : rnd s true = rnd s false + 1 ∨ rnd s false = rnd s true + 1 := by
      simp only [rnd_false, rnd_true] at sk ⊢; omega
    rcases adj with e | e
    · rcases h.alternate t (rnd s false) with w | w
      · simp [w0] at w
      · rw [← e] at w; simp [w1] at w
    · rcases h.alternate t (rnd s true) with w | w
      · simp [w1] at w
      · rw [← e] at w; simp [w0] at w
  rw [h.bar]
  by_cases odd : s.pc t % 2 = 1
  · simp only [odd, decide_true]
    simp only [rnd_false, rnd_true] at sk fl0 fl1 c0 c1 notBoth ⊢; omega
  · simp only [odd, decide_false]
    simp only [rnd_false, rnd_true] at sk fl0 fl1 c0 c1 notBoth ⊢; omega

omit [DecidableEq T] in
private theorem Inv.init (h : Handshake P members n) : Inv P members n Sys.init where
  skew := by simp [rnd, Sys.init, Bar.gen, bit]
  sound := fun _ => ⟨List.nodup_nil, by simp [Sys.init], by simp [Sys.init]⟩
  room := fun _ => h.pos
  joined := fun b t => by simp [Sys.init]
  floor := fun b t => by cases b <;> simp [rnd, Sys.init, Bar.gen, bit]
  ceil := fun b t => by simp [Sys.init]
  free := fun t _ b lt => by simp [Sys.init] at lt
  held := fun t b g e => by simp [Sys.init] at e

private theorem Inv.ret (inv : Inv P members n s) {t : T} {b : Bool} {g : Nat}
    (held : s.ticket t = some (b, g)) (done : g < (s.bars b).gen) : Inv P members n (s.ret t) where
  skew := inv.skew
  sound := inv.sound
  room := inv.room
  joined := inv.joined
  floor := inv.floor
  ceil := inv.ceil
  free := by
    intro u fu b0 lt
    by_cases ut : u = t
    · subst ut
      exfalso
      have at_ := inv.held u b g held
      have sk := inv.skew
      change rnd s b0 < s.pc u at lt
      cases b <;> cases b0 <;> simp only [rnd_false, rnd_true, bit] at sk lt at_ <;> omega
    · exact inv.free u (by simpa [Sys.ret, upd, ut] using fu) b0 lt
  held := by
    intro u b0 g0 hu
    by_cases ut : u = t
    · simp [Sys.ret, upd, ut] at hu
    · exact inv.held u b0 g0 (by simpa [Sys.ret, upd, ut] using hu)

private theorem Inv.issue (h : Handshake P members n) (inv : Inv P members n s) {t : T}
    (free : s.ticket t = none) : Inv P members n (s.issue P t) := by
  have join := inv.joins h free
  obtain ⟨b, hb⟩ : ∃ b, P.bar t (s.pc t) = b := ⟨_, rfl⟩
  rw [hb] at join
  have adj : rnd s (!b) = rnd s b + 1 ∨ rnd s (!b) + 1 = rnd s b := by
    have sk := inv.skew
    cases b <;> simp only [Bool.not_false, Bool.not_true, rnd_false, rnd_true] at sk ⊢ <;> omega
  have fresh : t ∉ (s.bars b).cur := fun m => by have := (inv.joined b t).mp m; omega
  have next := (inv.sound b).arrive h.enrolled ⟨h.total t, fresh⟩
  have pcT : (s.issue P t).pc t = s.pc t + 1 := by simp [Sys.issue, upd]
  have pcU : ∀ u, u ≠ t → (s.issue P t).pc u = s.pc u := fun u ne => by simp [Sys.issue, upd, ne]
  have same : (s.issue P t).bars (!b) = s.bars (!b) := by simp [Sys.issue, upd, hb]
  have here : (s.issue P t).bars b = (s.bars b).arrive n t := by
    simp [Sys.issue, upd, hb, h.count]
  have tick : ∀ u, (s.issue P t).ticket u =
      if u = t ∧ P.waits t (s.pc t) = true then some (b, (s.bars b).gen) else s.ticket u := by
    intro u
    simp only [Sys.issue, hb]
    by_cases w : P.waits t (s.pc t) = true <;> simp [w, upd]
  have rO : rnd (s.issue P t) (!b) = rnd s (!b) := by simp only [rnd, same]
  have unblocked : ∀ u, u ≠ t → (s.issue P t).ticket u = none → s.ticket u = none := by
    intro u ne fu; rw [tick] at fu; simpa [ne] using fu
  have held : ∀ u b0 g, (s.issue P t).ticket u = some (b0, g) →
      (s.issue P t).pc u = 2 * g + bit b0 + 1 := by
    intro u b0 g hu
    rw [tick] at hu
    split at hu
    · rename_i c
      obtain ⟨rfl, _⟩ := c
      simp only [Option.some.injEq, Prod.mk.injEq] at hu
      obtain ⟨rfl, rfl⟩ := hu
      rw [pcT]; unfold rnd at join; omega
    · have ne : u ≠ t := by rintro rfl; simp [free] at hu
      rw [pcU u ne]; exact inv.held u b0 g hu
  generalize s.issue P t = s' at *
  have pcs : ∀ u, s'.pc u = s.pc u + 1 ∧ u = t ∨ s'.pc u = s.pc u ∧ u ≠ t := fun u => by
    by_cases ut : u = t
    · exact .inl ⟨ut ▸ pcT, ut⟩
    · exact .inr ⟨pcU u ut, ut⟩
  -- The other ID keeps its state; only this thread's pc moved past it.
  have soundO : (s'.bars (!b)).Sound members := by rw [same]; exact inv.sound _
  have roomO : (s'.bars (!b)).cur.length < n := by rw [same]; exact inv.room _
  have joinedO : ∀ u, u ∈ (s'.bars (!b)).cur ↔ rnd s' (!b) < s'.pc u := fun u => by
    rw [same, rO, inv.joined (!b) u]
    rcases pcs u with ⟨e, rfl⟩ | ⟨e, _⟩ <;> omega
  have floorO : ∀ u, rnd s' (!b) ≤ s'.pc u + 1 := fun u => by
    have := inv.floor (!b) u
    rcases pcs u with ⟨e, rfl⟩ | ⟨e, _⟩ <;> omega
  have ceilO : ∀ u, s'.pc u ≤ rnd s' (!b) + 2 := fun u => by
    have := inv.ceil (!b) u
    rcases pcs u with ⟨e, rfl⟩ | ⟨e, _⟩ <;> omega
  have freeO : ∀ u, s'.ticket u = none → rnd s' (!b) < s'.pc u →
      P.waits u (rnd s' (!b)) = false := fun u fu => by
    rw [rO]; intro lt
    rcases pcs u with ⟨e, rfl⟩ | ⟨e, ne⟩
    · exact inv.free u free (!b) (by omega)
    · exact inv.free u (unblocked u ne fu) (!b) (by omega)
  rcases Bar.arrive_cases n (s.bars b) t with ⟨full, to⟩ | ⟨open_, to⟩ <;> rw [to] at here next
  · -- The generation completes: it was the earlier of the two open ones.
    have rB : rnd s' b = rnd s b + 2 := by
      simp only [rnd, here, Bar.gen, List.length_cons]; omega
    have ahead : ∀ u, u ≠ t → rnd s b < s.pc u := fun u ne => by
      have all := ((next.logged (t :: (s.bars b).cur) (by simp)).2 u).mpr (h.total u)
      rcases List.mem_cons.mp all with e | m
      · exact absurd e ne
      · exact (inv.joined b u).mp m
    have first : rnd s (!b) = rnd s b + 1 := by
      rcases adj with e | e
      · exact e
      · exfalso
        have inO : ∀ u ∈ members, u ∈ (s.bars (!b)).cur := fun u _ => by
          refine (inv.joined (!b) u).mpr ?_
          by_cases ut : u = t
          · subst ut; omega
          · have := ahead u ut; omega
        have := short h.enrolled.distinct inO
        have := inv.room (!b)
        have := h.enrolled.size
        omega
    refine ⟨?_, both b ?_ soundO, both b ?_ roomO, both b ?_ joinedO, both b ?_ floorO,
      both b ?_ ceilO, fun u fu => both b ?_ (freeO u fu), held⟩
    · cases b <;> simp only [Bool.not_false, Bool.not_true] at rO rB first <;> omega
    · rw [here]; exact next
    · rw [here]; exact h.pos
    · intro u
      rw [here, rB]
      have := inv.ceil b u
      refine ⟨fun m => by simp at m, fun lt => ?_⟩
      rcases pcs u with ⟨e, rfl⟩ | ⟨e, _⟩ <;> omega
    · intro u
      rw [rB]
      rcases pcs u with ⟨e, rfl⟩ | ⟨e, ne⟩
      · omega
      · have := ahead u ne; omega
    · intro u
      rw [rB]
      have := inv.ceil b u
      rcases pcs u with ⟨e, rfl⟩ | ⟨e, _⟩ <;> omega
    · rw [rB]; intro lt; exfalso
      have := inv.ceil b u
      rcases pcs u with ⟨e, rfl⟩ | ⟨e, _⟩ <;> omega
  · have rB : rnd s' b = rnd s b := by simp only [rnd, here, Bar.gen]
    refine ⟨?_, both b ?_ soundO, both b ?_ roomO, both b ?_ joinedO, both b ?_ floorO,
      both b ?_ ceilO, fun u fu => both b ?_ (freeO u fu), held⟩
    · have sk := inv.skew
      cases b <;> simp only [Bool.not_false, Bool.not_true] at rO rB <;> omega
    · rw [here]; exact next
    · rw [here]; simpa using open_
    · intro u
      rw [here, rB]
      rcases pcs u with ⟨e, rfl⟩ | ⟨e, ne⟩
      · exact ⟨fun _ => by omega, fun _ => List.mem_cons_self⟩
      · rw [e, List.mem_cons]; simp only [ne, false_or]; exact inv.joined b u
    · intro u
      rw [rB]
      have := inv.floor b u
      rcases pcs u with ⟨e, rfl⟩ | ⟨e, _⟩ <;> omega
    · intro u
      rw [rB]
      have := inv.ceil b u
      rcases pcs u with ⟨e, rfl⟩ | ⟨e, _⟩ <;> omega
    · rw [rB]; intro lt
      rcases pcs u with ⟨e, rfl⟩ | ⟨e, ne⟩
      · rw [join]
        rw [tick] at fu
        by_cases w : P.waits u (s.pc u) = true
        · simp [w] at fu
        · simpa using w
      · exact inv.free u (unblocked u ne fu) b (by omega)

private theorem Handshake.inv (h : Handshake P members n) (r : Reach P s) :
    Inv P members n s := by
  induction r with
  | init => exact Inv.init h
  | issue t _ _ free ih => exact ih.issue h free
  | ret t id g _ held done ih => exact ih.ret held done

/-- Every generation of both IDs is the enrolled set, once each. -/
theorem Handshake.exact (h : Handshake P members n) (r : Reach P s) (b : Bool) :
    (s.bars b).Sound members := (h.inv r).sound b

/-- Current generation: the `i`-th instruction of any thread, `sync` or `arrive`, joins
generation `i / 2` of its ID and is that thread's only arrival in it. Freshness is derived
from blocking, not assumed. -/
theorem Handshake.joins (h : Handshake P members n) (r : Reach P s) {t : T}
    (free : s.ticket t = none) :
    (s.bars (P.bar t (s.pc t))).gen = s.pc t / 2 ∧
      Fresh members (s.bars (P.bar t (s.pc t))) t := by
  have inv := h.inv r
  have join := inv.joins h free
  refine ⟨?_, h.total t, fun m => ?_⟩
  · have : bit (P.bar t (s.pc t)) ≤ 1 := by cases P.bar t (s.pc t) <;> simp [bit]
    unfold rnd at join; omega
  · have := (inv.joined _ t).mp m; omega

/-- A thread that has returned from a `sync` is ahead of nobody: every thread has issued
all the instructions that precede that `sync`'s successor. For a named channel slot, a
producer past its `i`-th acquire has every consumer's earlier release behind it, and a
consumer past a wait has every producer's commit behind it. -/
theorem Handshake.window (h : Handshake P members n) (r : Reach P s) {t : T} {i : Nat}
    (free : s.ticket t = none) (last : s.pc t = i + 1) (sync : P.waits t i = true) :
    ∀ u, s.pc t ≤ s.pc u := by
  have inv := h.inv r
  have sk := inv.skew
  have c0 := inv.ceil false t
  have c1 := inv.ceil true t
  have f0 := inv.free t free false
  have f1 := inv.free t free true
  have n0 : ¬ rnd s false < s.pc t := by
    intro lt
    by_cases e : rnd s false = i
    · have := f0 lt; rw [e] at this; simp [sync] at this
    · have e1 : rnd s true = i := by
        simp only [rnd_false, rnd_true] at sk c0 c1 lt e ⊢; omega
      have := f1 (by omega); rw [e1] at this; simp [sync] at this
  have n1 : ¬ rnd s true < s.pc t := by
    intro lt
    by_cases e : rnd s true = i
    · have := f1 lt; rw [e] at this; simp [sync] at this
    · have e0 : rnd s false = i := by
        simp only [rnd_false, rnd_true] at sk c0 c1 lt e ⊢; omega
      have := f0 (by omega); rw [e0] at this; simp [sync] at this
  intro u
  have := inv.floor false u
  have := inv.floor true u
  simp only [rnd_false, rnd_true] at *
  omega

end Hand

/-! ## Controls -/

/-- Three arrival units on one ID with count 3, each looping `rounds` times. -/
def meet (rounds : Nat) : Prog (Fin 3) Unit :=
  ⟨fun _ => rounds, fun _ _ => (), fun _ _ => true, fun _ => 3⟩

private theorem all3 : ∀ t : Fin 3, t ∈ [(0 : Fin 3), 1, 2] := by decide

theorem meet_syncOnly (rounds : Nat) : SyncOnly (meet rounds) () [0, 1, 2] where
  enrolled := ⟨by decide, rfl⟩
  member := fun t _ _ _ => all3 t
  waits := fun _ _ _ _ => rfl

/-- The premises hold and the machine moves: two generations complete, in different arrival
orders, and both are the enrolled set. -/
theorem meetTwice :
    let s := after (meet 2)
      [.go 0, .go 1, .go 2, .back 2, .back 0, .go 2, .back 1, .go 0, .go 1, .back 1]
    Reach (meet 2) s ∧ (s.bars ()).log = [[1, 0, 2], [2, 1, 0]] ∧ (s.bars ()).cur = [] ∧
      s.ticket 1 = none := by
  refine ⟨ran (by decide), by decide, by decide, by decide⟩

/-- The one-shot done flag of `channels.md` put in a loop: units 0 and 1 publish with
`arrive`, unit 2 waits with `sync`. -/
def flag (rounds : Nat) : Prog (Fin 3) Unit :=
  ⟨fun _ => rounds, fun _ _ => (), fun t _ => t = 2, fun _ => 3⟩

/-- The count is right and only enrolled units arrive, yet the fast publisher's second
arrival completes generation 0: the waiter's `sync` has returned and publisher 1 has not
executed its `arrive`, nor anything before it. -/
theorem flagReused :
    let s := after (flag 2) [.go 0, .go 2, .go 0, .back 2]
    Enrolled [0, 1, 2] ((flag 2).count ()) ∧ Reach (flag 2) s ∧
      (s.bars ()).log = [[0, 2, 0]] ∧ s.ticket 2 = none ∧ s.pc 2 = 1 ∧ s.pc 1 = 0 := by
  refine ⟨⟨by decide, rfl⟩, ran (by decide), by decide, by decide, by decide, by decide⟩

/-- A one-slot named channel: producers 0 and 1 (`sync EMPTY; arrive FULL`), consumer 2
(seed `arrive EMPTY`, then `sync FULL; arrive EMPTY`). -/
def mailbox (len : Nat) : Prog (Fin 3) Bool :=
  ⟨fun _ => len, fun _ i => decide (i % 2 = 1),
    fun t i => decide (i % 2 = 1) == decide (t = 2), fun _ => 3⟩

theorem mailbox_handshake (len : Nat) : Handshake (mailbox len) [0, 1, 2] 3 where
  enrolled := ⟨by decide, rfl⟩
  total := all3
  pos := by decide
  count := fun _ => rfl
  bar := fun _ _ => rfl
  alternate := fun t i => by
    by_cases c : t = 2 <;> by_cases o : i % 2 = 1 <;> simp [mailbox, c, o] <;> omega

/-- The handshake premises hold and the machine moves: seed, acquire, commit, wait, release
and the next acquire complete EMPTY twice and FULL once. -/
theorem mailboxRuns :
    let s := after (mailbox 4)
      [.go 2, .go 0, .go 1, .back 0, .back 1, .go 0, .go 2, .go 1, .back 2, .go 2, .go 0, .go 1]
    Reach (mailbox 4) s ∧ (s.bars false).log = [[1, 0, 2], [1, 0, 2]] ∧
      (s.bars true).log = [[1, 2, 0]] := by
  refine ⟨ran (by decide), by decide, by decide⟩

/-- The mailbox without the consumer's seed: the consumer starts with `sync FULL`. -/
def unseeded : Prog (Fin 3) Bool :=
  ⟨fun _ => 4, fun t i => decide (i % 2 = 1) != decide (t = 2), fun _ i => decide (i % 2 = 0),
    fun _ => 3⟩

/-- Counts and IDs are right, no generation ever completes: every thread is blocked. -/
theorem unseededStuck :
    let s := after unseeded [.go 0, .go 1, .go 2]
    Reach unseeded s ∧ (s.bars false).gen = 0 ∧ (s.bars true).gen = 0 ∧
      ([.go 0, .go 1, .go 2, .back 0, .back 1, .back 2].all
        fun e => (s.step unseeded e).isNone) = true := by
  refine ⟨ran (by decide), by decide, by decide, by decide⟩

/-- FA4's QKIssued/PVIssued shape run for two items, one round each, one arrival unit per
warp: QK (0) is `sync pv; arrive qk`, PV (1) is `arrive pv; sync qk; arrive pv`. PV's last
arrival of an item is unmatched and its next item starts with another. -/
def issuedTwice : Prog (Fin 2) Bool where
  len t := if t = 0 then 4 else 6
  bar t i := if t = 0 then decide (i % 2 = 1) else decide (i % 3 = 1)
  waits t i := if t = 0 then decide (i % 2 = 0) else decide (i % 3 = 1)
  count _ := 2

/-- The first item is exact. The unmatched arrival and the next item's first one then
complete a `pv_issued` generation without QK, and both warps block for good. -/
theorem unmatchedTail :
    let s := after issuedTwice
      [.go 1, .go 0, .back 0, .go 0, .go 1, .back 1, .go 1, .go 1, .go 1, .go 0]
    Reach issuedTwice s ∧ (s.bars false).log = [[1, 1], [0, 1]] ∧ (s.bars true).log = [[1, 0]] ∧
      ([.go 0, .go 1, .back 0, .back 1].all fun e => (s.step issuedTwice e).isNone) = true := by
  refine ⟨ran (by decide), by decide, by decide, by decide⟩

/-- A count one short of the threads that can arrive (three enrolled, or two round-robin
producer instances sharing a slot with one consumer): the generation completes without
unit 2, whose arrival then opens the next one. -/
theorem shortCount : ((({} : Bar Nat).arrive 2 0).arrive 2 1).arrive 2 2 = ⟨[2], [[1, 0]]⟩ := by
  decide

/-- A unit outside `[0, 1, 2]` on the same ID (a raw call, a hand-picked ID, a
`NamedBarriers` runtime index one past its group) stands in for unit 2. -/
theorem bystander : ((({} : Bar Nat).arrive 3 9).arrive 3 0).arrive 3 1 = ⟨[], [[1, 0, 9]]⟩ ∧
    ¬ Fresh [0, 1, 2] ({} : Bar Nat) 9 := by
  refine ⟨by decide, fun f => by have m := f.1; simp at m⟩

end Warpdrive.NamedRound
