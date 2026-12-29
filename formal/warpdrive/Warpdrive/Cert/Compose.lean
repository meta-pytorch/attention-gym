import Warpdrive.Arrival.Proof
import Warpdrive.Cert.Grant

/-! # A channel's roles coupled to its barrier words

`Cert.Step.take` assumes `Grant`. This module runs the same roles against explicit mbarrier words and proves that
assumption: `Step` has no guard that mentions an epoch, a lap or another lane's progress. A wait polls one word with
its lane's own cursor (`RingFifo.advance`), and passes as `RingFifo.Barrier` says. A close sends an arrival, which lands
at any later time, in any order. A word counts anonymous arrivals up to the number that the host programmed
(`Arrival.programmed`).

* `reach_cert`: a coupled run is a `Cert.Reach` run, so every theorem about those holds of it.
* `every_take_granted`: every wait that passed in it had observed what `Grant` says.
* `coupled_race_free`: so the checker's guarantee holds of it with no grant assumed.

They hold for any depth, seats, lanes and ranks that satisfy `Wired`, a finite condition on the channel's tables, and
`Counted`, the programmed counts. Not claimed: that the emitted PTX implements these steps, or that a wait ever passes.

A CpAsync close sends one ticket per lane, not per warp or per copy. Its landing stands for completion of that
lane's copies. A TMA fill's arrival stands for its `expect_tx` ticket and all its bytes: it lands when the last of them does. Two CTAs
that fill one word are two payers, though the word is programmed with one ticket and the bytes of both. That the
declared bytes are the ones that land stays a premise. -/
namespace Warpdrive.Cert.Compose
open FencePolicy (Side Mech)
open RingFifo (Barrier Targets advance)

/-! ## The machine -/

/-- The source of one arrival: a lane, or a group of lanes that arrives once (`Arrival.credits`). -/
structure Payer where
  role : Nat
  cta : Nat
  unit : Nat
  deriving DecidableEq

def unit : Mech → Nat → Nat
  | .threads, lane | .cpasync, lane => lane
  | .warps, lane => lane / 32
  | .tma, _ | .umma, _ => 0

def units : Mech → Nat → Nat
  | .threads, lanes | .cpasync, lanes => lanes
  | .warps, lanes => (lanes + 31) / 32
  | .tma, _ | .umma, _ => 1

def payer (x : Seat) (p : Part) : Payer := ⟨p.role, p.cta, unit x.mech p.lane⟩

/-- An arrival on slot `slot` of side `side`'s word in rank `rank`. `lap` and `payer` are ghost: the word sees neither. -/
structure Ticket where
  side : Side
  rank : Nat
  slot : Nat
  lap : Nat
  payer : Payer
  deriving DecidableEq

structure State where
  run : Cert.State
  /-- Completed phases of each word. -/
  done : Completions := fun _ _ _ => 0
  /-- Arrivals in each word's current phase. -/
  got : Completions := fun _ _ _ => 0
  /-- Arrivals issued and not yet counted. -/
  flying : List Ticket := []
  /-- Ghost: arrivals counted so far. -/
  landed : List Ticket := []

/-- A lane's (stage, parity) after `n` advances of its `PipelineState`, which starts at parity `b`. -/
def cursor (d b : Nat) : Nat → Nat × Nat
  | 0 => (0, b)
  | n + 1 => advance d (cursor d b n).1 (cursor d b n).2

/-- Consumers first poll for parity 0 and producers for parity 1. -/
def parity : Side → Nat
  | .consumer => 0
  | .producer => 1

def Closed (tr : List Event) (s : Side) (p : Part) (n : Nat) : Prop :=
  ∃ x ∈ tr, x.act = .close s ∧ x.who = p ∧ x.epoch = n

/-- Every lane that arrives together with `p` has closed epoch `n`. -/
def Whole (V : View) (tr : List Event) (s : Side) (x : Seat) (p : Part) (n : Nat) : Prop :=
  ∀ q, V.live q → payer x q = payer x p → Closed tr s q n

def set (f : Completions) (t : Ticket) (a : Nat) : Completions := fun s r i =>
  if s = t.side ∧ r = t.rank ∧ i = t.slot then a else f s r i

/-- A word counts one more arrival. At the programmed count its phase completes and the count restarts. -/
def State.land (size : Completions) (st : State) (t : Ticket) (rest : List Ticket) : State :=
  let n := st.got t.side t.rank t.slot + 1
  let full := n = size t.side t.rank t.slot
  { st with
    done := if full then set st.done t (st.done t.side t.rank t.slot + 1) else st.done
    got := set st.got t (if full then 0 else n)
    flying := rest
    landed := t :: st.landed }

def taking (s : Cert.State) (p : Part) (k : List Stmt) (sd : Side) (n : Nat) : Cert.State :=
  { (s.goto p k).log p (.take sd) n with
    taken := upd s.taken sd p (s.taken sd p + 1), held := upd s.held sd p (s.held sd p ++ [n]) }

def closing (s : Cert.State) (p : Part) (k : List Stmt) (sd : Side) (i n : Nat) : Cert.State :=
  { (s.goto p k).log p (.close sd) n with held := upd s.held sd p ((s.held sd p).eraseIdx i) }

/-- One step of a lane or of a word. `take` does not poll in a producer's first lap when `wait="reuse"`; the
other lowerings poll then too, and nothing here depends on whether that poll passes. The lanes of a warp, or of a
role that arms or commits once, arrive with the last of them to close: the elected lane arrives after
`bar.warp.sync` or `elect.sync`, which waits for all of them. A fill's bytes may really land before its lanes reach
the end of their lease. The view closes the lease first, and the lanes do nothing to the stage in between. -/
inductive Step (V : View) (B : Barrier) (size : Completions) : State → State → Prop where
  | tau {st p k} : Local (st.run.cont p) none k → Step V B size st { st with run := st.run.goto p k }
  | use {st p k sd i e n} : Local (st.run.cont p) (some (.use sd i e)) k → (st.run.held sd p)[i]? = some n →
      Step V B size st { st with run := (st.run.goto p k).log p (.use sd e) n }
  | fence {st p k f} : Local (st.run.cont p) (some (.fence f)) k →
      Step V B size st { st with run := (st.run.goto p k).log p (.fence f) 0 }
  | retire {st p k sd i} : Local (st.run.cont p) (some (.retire sd i)) k → i < (st.run.held sd p).length →
      Step V B size st { st with run :=
        { st.run.goto p k with held := upd st.run.held sd p ((st.run.held sd p).eraseIdx i) } }
  | take {st p k sd x n} : Local (st.run.cont p) (some (.take sd)) k → x ∈ V.chan.seats sd → x.role = p.role →
      n = x.first + x.stride * st.run.taken sd p →
      (B.passes (st.done sd.flip p.cta (cursor V.chan.depth (parity sd) n).1) (cursor V.chan.depth (parity sd) n).2 ∨
        sd = .producer ∧ n < V.chan.depth) →
      Step V B size st { st with run := taking st.run p k sd n }
  | close {st p k sd i n x} : Local (st.run.cont p) (some (.close sd i)) k → (st.run.held sd p)[i]? = some n →
      x ∈ V.chan.seats sd → x.role = p.role → ¬ Whole V (closing st.run p k sd i n).tr sd x p n →
      Step V B size st { st with run := closing st.run p k sd i n }
  | arrive {st p k sd i n x} : Local (st.run.cont p) (some (.close sd i)) k → (st.run.held sd p)[i]? = some n →
      x ∈ V.chan.seats sd → x.role = p.role → Whole V (closing st.run p k sd i n).tr sd x p n →
      Step V B size st { st with
        run := closing st.run p k sd i n
        flying := (V.chan.sent sd p.cta).map (fun r =>
          ⟨sd, r, n % V.chan.depth, n / V.chan.depth, payer x p⟩) ++ st.flying }
  | land {st a t b} : st.flying = a ++ t :: b → Step V B size st (st.land size t (a ++ b))

inductive Reach (V : View) (B : Barrier) (size : Completions) : State → Prop where
  | init : Reach V B size { run := V.init }
  | step {s t} : Reach V B size s → Step V B size s t → Reach V B size t

/-! ## What the channel's tables must satisfy -/

/-- Rank `c` runs a lane that owns the epochs of slot `i` on side `s`. -/
def Hosts (V : View) (s : Side) (c i : Nat) : Prop :=
  ∃ x ∈ V.chan.seats s, x.first = i % x.stride ∧ c ∈ (V.role x.role).ranks ∧ 0 < (V.role x.role).lanes

/-- A finite condition on one channel. It excludes what lets a word count an arrival in the wrong phase: a rotation
that does not divide the depth, and a payer that does not wait for the ranks it pays. -/
structure Wired (V : View) : Prop where
  depth : 0 < V.chan.depth
  single : ∀ s, ∀ x ∈ V.chan.seats s, ∀ y ∈ V.chan.seats s, x.role = y.role → x = y
  walk : ∀ s, ∀ x ∈ V.chan.seats s, x.first < x.stride ∧ V.chan.depth % x.stride = 0
  once : ∀ s, ∀ x ∈ V.chan.seats s, ∀ c ∈ (V.role x.role).ranks, (V.chan.sent s c).Nodup
  /-- Every signalled rank signals back and hosts, for each slot, a lane that waits. -/
  back : ∀ s, ∀ x ∈ V.chan.seats s, ∀ c ∈ (V.role x.role).ranks, ∀ r ∈ V.chan.sent s c,
    c ∈ V.chan.sent s.flip r ∧ ∀ i < V.chan.depth, Hosts V s.flip r i

/-- The payers of slot `i` of side `s`'s word in rank `r`. -/
def payers (V : View) (s : Side) (r i : Nat) : List Payer :=
  (V.chan.seats s).flatMap fun x => if x.first = i % x.stride then
    (V.role x.role).ranks.flatMap fun c => if r ∈ V.chan.sent s c then
      (List.range (units x.mech (V.role x.role).lanes)).map fun u => ⟨x.role, c, u⟩ else [] else []

/-- Each word is programmed with the number of its payers. -/
def Counted (V : View) (size : Completions) : Prop :=
  ∀ s r i, i < V.chan.depth → size s r i = (payers V s r i).length

/-! ## Arithmetic of a slot -/

theorem slot_lap {d i g : Nat} (lt : i < d) : (i + g * d) % d = i ∧ (i + g * d) / d = g := by
  have pos : 0 < d := by omega
  exact ⟨by rw [Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt lt],
    by rw [Nat.add_mul_div_right _ _ pos, Nat.div_eq_of_lt lt, Nat.zero_add]⟩

theorem lap_slot (d n : Nat) : n % d + n / d * d = n := by
  rw [Nat.mul_comm]; exact Nat.mod_add_div n d

/-- The cursor's stage and parity after `n` advances are those of epoch `n`. -/
theorem cursor_eq {d b : Nat} (pos : 0 < d) (lt : b < 2) (n : Nat) : cursor d b n = (n % d, (b + n / d) % 2) := by
  induction n with
  | zero => simp [cursor, Nat.mod_eq_of_lt lt]
  | succ n ih =>
    have r := Nat.mod_lt n pos
    have split := lap_slot d n
    simp only [cursor, ih, advance]
    by_cases w : n % d + 1 = d
    · have e : n + 1 = 0 + (n / d + 1) * d := by rw [Nat.add_mul]; omega
      obtain ⟨a, b'⟩ := slot_lap (d := d) (i := 0) (g := n / d + 1) pos
      rw [if_pos w, e, a, b']
      exact Prod.ext rfl (by simp only; omega)
    · obtain ⟨a, b'⟩ := slot_lap (d := d) (i := n % d + 1) (g := n / d) (by omega)
      have e : n + 1 = n % d + 1 + n / d * d := by omega
      rw [if_neg w, e, a, b']

section Lists
variable {α : Type} [DecidableEq α]

theorem nodup_length {l : List α} (nd : l.Nodup) : ∀ {m : List α}, (∀ a ∈ l, a ∈ m) → l.length ≤ m.length := by
  induction l with
  | nil => intro m _; exact Nat.zero_le _
  | cons a l ih =>
    intro m sub
    have ⟨out, nd'⟩ := List.nodup_cons.mp nd
    have am := sub a (.head _)
    have := ih nd' (m := m.erase a) fun b bm =>
      (List.mem_erase_of_ne fun e => out (by subst e; exact bm)).mpr (sub b (.tail _ bm))
    rw [List.length_erase_of_mem am] at this
    have := List.length_pos_of_mem am
    simp only [List.length_cons]; omega

/-- A duplicate-free part of a list that misses one of its members is shorter. -/
theorem nodup_shorter {l m : List α} {b : α} (nd : l.Nodup) (sub : ∀ a ∈ l, a ∈ m) (bm : b ∈ m) (out : b ∉ l) :
    l.length < m.length :=
  nodup_length (l := b :: l) (List.nodup_cons.mpr ⟨out, nd⟩) fun a h => by
    rcases List.mem_cons.mp h with rfl | h
    · exact bm
    · exact sub a h

end Lists

/-! ## Owners, hosts and payers -/

section Tables
variable {V : View} (W : Wired V)
include W

theorem owner_slot {s p n} (own : V.owns s p n) :
    V.live p ∧ ∃ x ∈ V.chan.seats s, x.role = p.role ∧ x.first = n % V.chan.depth % x.stride := by
  obtain ⟨live, x, xm, xr, j, e⟩ := own
  have ⟨lt, dvd⟩ := W.walk s x xm
  refine ⟨live, x, xm, xr, ?_⟩
  rw [Nat.mod_mod_of_dvd _ (Nat.dvd_of_mod_eq_zero dvd), e, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt lt]

theorem host_owns {s c i} (h : Hosts V s c i) (g : Nat) :
    ∃ q, V.owns s q (i + g * V.chan.depth) ∧ q.cta = c := by
  obtain ⟨x, xm, e, cm, pos⟩ := h
  have ⟨_, dvd⟩ := W.walk s x xm
  refine ⟨⟨x.role, c, 0⟩, ⟨⟨cm, pos⟩, x, xm, rfl, (i + g * V.chan.depth) / x.stride, ?_⟩, rfl⟩
  have : (i + g * V.chan.depth) % x.stride = x.first := by
    obtain ⟨k, hk⟩ := Nat.dvd_of_mod_eq_zero dvd
    rw [e, hk, Nat.mul_comm x.stride k, ← Nat.mul_assoc, Nat.add_mul_mod_self_right]
  conv => lhs; rw [← Nat.mod_add_div (i + g * V.chan.depth) x.stride, this]

omit W in
theorem seat_live {s p n} (own : V.owns s p n) : ∃ x ∈ V.chan.seats s, x.role = p.role ∧ p.cta ∈ (V.role x.role).ranks :=
  have ⟨live, x, xm, xr, _⟩ := own; ⟨x, xm, xr, xr ▸ live.1⟩

/-- A signalled rank runs a lane that waits for epoch `m`, and signals back. -/
theorem back {s p n r} (own : V.owns s p n) (to : r ∈ V.chan.sent s p.cta) (i g : Nat) (lt : i < V.chan.depth) :
    ∃ q, V.owns s.flip q (i + g * V.chan.depth) ∧ q.cta = r ∧ p.cta ∈ V.chan.sent s.flip r := by
  obtain ⟨x, xm, _, cm⟩ := seat_live own
  obtain ⟨b, h⟩ := W.back s x xm _ cm r to
  obtain ⟨q, o, e⟩ := host_owns W (h i lt) g
  exact ⟨q, o, e, b⟩

omit W in
theorem unit_lt {m : Mech} {lane lanes : Nat} (lt : lane < lanes) : unit m lane < units m lanes := by
  cases m <;> simp only [unit, units] <;> omega

omit W in
theorem payer_mem {s p n r x} (live : V.live p) (xm : x ∈ V.chan.seats s) (xr : x.role = p.role)
    (own : x.first = n % V.chan.depth % x.stride) (to : r ∈ V.chan.sent s p.cta) :
    payer x p ∈ payers V s r (n % V.chan.depth) := by
  refine List.mem_flatMap.mpr ⟨x, xm, ?_⟩
  rw [if_pos own]
  refine List.mem_flatMap.mpr ⟨p.cta, xr ▸ live.1, ?_⟩
  rw [if_pos to]
  exact List.mem_map.mpr ⟨_, List.mem_range.mpr (unit_lt (xr ▸ live.2)), by rw [xr]; rfl⟩

end Tables

/-! ## The invariant -/

/-- A sent arrival is a payer's, whose lanes have all closed the epoch it stands for. -/
def Good (V : View) (tr : List Event) (t : Ticket) : Prop :=
  t.slot < V.chan.depth ∧ t.payer ∈ payers V t.side t.rank t.slot ∧
  ∀ x ∈ V.chan.seats t.side, ∀ q, V.live q → q.role = x.role → payer x q = t.payer →
    Closed tr t.side q (t.slot + t.lap * V.chan.depth)

structure Inv (V : View) (st : State) : Prop where
  live : ∀ p, st.run.cont p ≠ [] → V.live p
  epochs : ∀ s p n, n ∈ st.run.held s p ∨ Closed st.run.tr s p n →
    V.live p ∧ ∃ x ∈ V.chan.seats s, x.role = p.role ∧ ∃ j < st.run.taken s p, n = x.first + x.stride * j
  fresh : ∀ s p, (st.run.held s p).Nodup ∧ ∀ n ∈ st.run.held s p, ¬ Closed st.run.tr s p n
  passed : ∀ s p, ∀ x ∈ V.chan.seats s, x.role = p.role → ∀ j < st.run.taken s p,
    Passed V st.done s p.cta (x.first + x.stride * j)
  good : ∀ t, t ∈ st.flying ∨ t ∈ st.landed → Good V st.run.tr t
  apart : st.flying.Nodup ∧ st.landed.Nodup ∧ ∀ t ∈ st.flying, t ∉ st.landed
  window : ∀ t ∈ st.flying, t.lap = st.done t.side t.rank t.slot
  past : ∀ t ∈ st.landed, t.lap ≤ st.done t.side t.rank t.slot
  full : ∀ s r i g P, i < V.chan.depth → g < st.done s r i → P ∈ payers V s r i → ⟨s, r, i, g, P⟩ ∈ st.landed
  count : ∀ s r i, st.got s r i =
    (st.landed.filter fun t => t.side = s ∧ t.rank = r ∧ t.slot = i ∧ t.lap = st.done s r i).length

section Safety
variable {V : View} {st : State} (W : Wired V) (I : Inv V st)
include W I

/-- A completed phase was paid by every lane that owes it. -/
theorem Inv.paid : Paid V st.run.tr st.done := by
  intro s q r i g lt own to done
  obtain ⟨live, x, xm, xr, e⟩ := owner_slot W own
  have mem := payer_mem live xm xr e to
  rw [(slot_lap lt).1] at mem
  exact (I.good _ (.inr (I.full s r i g _ lt done mem))).2.2 x xm q live xr.symm rfl

omit W in
theorem Inv.closed_passed {s p n} (c : Closed st.run.tr s p n) : Passed V st.done s p.cta n := by
  obtain ⟨_, x, xm, xr, j, lt, rfl⟩ := I.epochs s p n (.inr c)
  exact I.passed s p x xm xr j lt

/-- The epoch that a lane takes next is new to it. -/
theorem Inv.next_new {s p x} (xm : x ∈ V.chan.seats s) (xr : x.role = p.role) :
    ∀ n, n ∈ st.run.held s p ∨ Closed st.run.tr s p n → n ≠ x.first + x.stride * st.run.taken s p := by
  intro n h e
  obtain ⟨_, y, ym, yr, j, lt, e'⟩ := I.epochs s p n h
  obtain rfl := W.single s x xm y ym (xr.trans yr.symm)
  have pos : 0 < x.stride := by have := (W.walk s x xm).1; omega
  have := Nat.eq_of_mul_eq_mul_left pos (show x.stride * j = x.stride * st.run.taken s p by omega)
  omega

omit I in
/-- One lap before the epoch that a lane takes next, it took the same slot. -/
theorem lap_before {s} {x : Seat} {k : Nat} (xm : x ∈ V.chan.seats s) (le : V.chan.depth ≤ x.first + x.stride * k) :
    ∃ j < k, x.first + x.stride * k = x.first + x.stride * j + V.chan.depth := by
  have ⟨lt, dvd⟩ := W.walk s x xm
  obtain ⟨c, hc⟩ := Nat.dvd_of_mod_eq_zero dvd
  have cpos : 0 < c := by
    rcases Nat.eq_zero_or_pos c with rfl | h
    · have := W.depth; simp at hc; omega
    · exact h
  have : c < k + 1 := Nat.lt_of_mul_lt_mul_left (a := x.stride) (by rw [Nat.mul_add, ← hc]; omega)
  refine ⟨k - c, by omega, ?_⟩
  rw [hc, Nat.add_assoc, ← Nat.mul_add, Nat.sub_add_cancel (by omega)]

/-- **A wait that passes is right**: the lap it awaits is complete. The lane's previous wait on this slot saw the lap
before complete, so the word's count is at least the awaited lap, and parity excludes equality. -/
theorem Inv.take_passed {B : Barrier} {s p x n} (xm : x ∈ V.chan.seats s) (xr : x.role = p.role)
    (e : n = x.first + x.stride * st.run.taken s p)
    (pass : B.passes (st.done s.flip p.cta (cursor V.chan.depth (parity s) n).1) (cursor V.chan.depth (parity s) n).2 ∨
      s = .producer ∧ n < V.chan.depth) : Passed V st.done s p.cta n := by
  have pos := W.depth
  have before : V.chan.depth ≤ n → Passed V st.done s p.cta (n - V.chan.depth) := by
    intro le
    obtain ⟨j, lt, h⟩ := lap_before W (k := st.run.taken s p) xm (by omega)
    have := I.passed s p x xm xr j lt
    rwa [show n - V.chan.depth = x.first + x.stride * j by omega]
  have slot := Nat.mod_lt n pos
  have lap : V.chan.depth ≤ n → 1 ≤ n / V.chan.depth ∧
      n - V.chan.depth = n % V.chan.depth + (n / V.chan.depth - 1) * V.chan.depth := by
    intro le
    have g := Nat.div_pos le pos
    have := lap_slot V.chan.depth n
    have := Nat.mul_le_mul_right V.chan.depth g
    refine ⟨g, ?_⟩
    rw [Nat.sub_mul, Nat.one_mul]; omega
  cases s with
  | consumer =>
    rw [cursor_eq pos (by decide)] at pass
    simp only [reduceCtorEq, false_and, or_false, parity, Side.flip, Nat.zero_add] at pass
    have low : n / V.chan.depth ≤ st.done .producer p.cta (n % V.chan.depth) := by
      rcases Nat.lt_or_ge n V.chan.depth with lt | le
      · rw [Nat.div_eq_of_lt lt]; exact Nat.zero_le _
      · have b := before le
        rw [(lap le).2] at b
        simp only [Passed, Side.flip, (slot_lap slot).1, (slot_lap slot).2] at b; omega
    have doc : RingFifo.Documented (st.done .producer p.cta (n % V.chan.depth)) (n / V.chan.depth % 2) := by
      rcases Nat.eq_zero_or_pos (st.done .producer p.cta (n % V.chan.depth)) with z | z
      · exact .inr (by rw [Nat.le_zero.mp (Nat.le_trans low (Nat.le_of_eq z))])
      · exact .inl z
    have := (B.documented _ _ (Nat.mod_lt _ (by decide)) doc).mp pass
    simp only [Passed]; omega
  | producer =>
    intro le
    obtain ⟨g, e'⟩ := lap le
    rw [cursor_eq pos (by decide)] at pass
    simp only [parity, Side.flip, true_and, Nat.not_lt.mpr le, or_false] at pass
    have low : n / V.chan.depth - 1 ≤ st.done .consumer p.cta (n % V.chan.depth) := by
      rcases Nat.lt_or_ge (n / V.chan.depth) 2 with lt | two
      · omega
      · have b := before le
        rw [e'] at b
        simp only [Passed, (slot_lap slot).1, (slot_lap slot).2] at b
        have := Nat.mul_le_mul_right V.chan.depth (show 1 ≤ n / V.chan.depth - 1 by omega)
        have := b (by omega)
        omega
    have doc : RingFifo.Documented (st.done .consumer p.cta (n % V.chan.depth)) ((1 + n / V.chan.depth) % 2) := by
      simp only [RingFifo.Documented]; omega
    have := (B.documented _ _ (Nat.mod_lt _ (by decide)) doc).mp pass
    omega

/-- An arrival is issued into the phase it is meant for: the lap of the word it pays is the current one. -/
theorem Inv.issue_window {s p x n r} (h : n ∈ st.run.held s p) (xm : x ∈ V.chan.seats s) (xr : x.role = p.role)
    (to : r ∈ V.chan.sent s p.cta) : n / V.chan.depth = st.done s r (n % V.chan.depth) := by
  have pos := W.depth
  have slot := Nat.mod_lt n pos
  have paid := I.paid W
  obtain ⟨live, y, ym, yr, j, lt, e⟩ := I.epochs s p n (.inl h)
  obtain rfl := W.single s x xm y ym (xr.trans yr.symm)
  have own : V.owns s p n := ⟨live, x, xm, xr, j, e⟩
  have took := I.passed s p x xm xr j lt
  rw [← e] at took
  refine Nat.le_antisymm ?_ (Nat.le_of_not_lt fun early => ?_)
  · cases s with
    | producer =>
      rcases Nat.lt_or_ge n V.chan.depth with small | le
      · rw [Nat.div_eq_of_lt small]; exact Nat.zero_le _
      · have g := Nat.div_pos le pos
        obtain ⟨q, qo, rfl, qp⟩ := back W own to _ (n / V.chan.depth - 1) slot
        have := I.closed_passed (paid _ q _ _ _ slot qo qp (took le))
        simp only [Passed, Side.flip, (slot_lap slot).1, (slot_lap slot).2] at this; omega
    | consumer =>
      obtain ⟨q, qo, rfl, qp⟩ := back W own to _ (n / V.chan.depth) slot
      have := I.closed_passed (paid _ q _ _ _ slot qo qp took)
      simp only [Passed, Side.flip, (slot_lap slot).1, (slot_lap slot).2] at this
      rcases Nat.lt_or_ge n V.chan.depth with small | le
      · rw [Nat.div_eq_of_lt small]; exact Nat.zero_le _
      · have := this (by rw [lap_slot]; exact le)
        omega
  · obtain ⟨_, z, zm, zr, ze⟩ := owner_slot W own
    obtain rfl := W.single s x xm z zm (xr.trans zr.symm)
    have mem := payer_mem live xm xr ze to
    have := (I.good _ (.inr (I.full s r _ _ _ slot early mem))).2.2 x xm p live xr.symm rfl
    simp only [lap_slot] at this
    exact (I.fresh s p).2 n h this

end Safety

/-! ## Every step keeps the invariant -/

theorem set_at (f : Completions) (t : Ticket) (a : Nat) : set f t a t.side t.rank t.slot = a := by simp [set]

theorem set_other {f : Completions} {t : Ticket} {a s r i} (h : ¬ (s = t.side ∧ r = t.rank ∧ i = t.slot)) :
    set f t a s r i = f s r i := if_neg h

theorem Passed.mono {V : View} {f g : Completions} {s r n} (le : ∀ s r i, f s r i ≤ g s r i) (h : Passed V f s r n) :
    Passed V g s r n := by
  cases s with
  | consumer => exact Nat.lt_of_lt_of_le h (le ..)
  | producer => exact fun x => Nat.lt_of_lt_of_le (h x) (le ..)

theorem Closed.cons {tr s p n} (a : Event) : Closed tr s p n → Closed (a :: tr) s p n
  | ⟨x, m, h⟩ => ⟨x, .tail _ m, h⟩

theorem closed_other {tr : List Event} {a : Event} {s p n} (h : a.act ≠ .close s) :
    Closed (a :: tr) s p n ↔ Closed tr s p n :=
  ⟨fun ⟨x, m, c, w⟩ => by
    rcases List.mem_cons.mp m with rfl | m
    · exact absurd c h
    · exact ⟨x, m, c, w⟩, .cons a⟩

theorem Good.mono {V : View} {tr tr' : List Event} {t} (h : ∀ s p n, Closed tr s p n → Closed tr' s p n)
    (g : Good V tr t) : Good V tr' t :=
  ⟨g.1, g.2.1, fun x xm q lq qr e => h _ _ _ (g.2.2 x xm q lq qr e)⟩

theorem local_nonempty {k : List Stmt} {o k'} (l : Local k o k') : k ≠ [] := by cases l <;> simp

section Steps
variable {V : View} {st : State} (I : Inv V st)
include I

theorem Inv.goto_live {p : Part} {o k} (l : Local (st.run.cont p) o k) :
    ∀ q, (if q = p then k else st.run.cont q) ≠ [] → V.live q := by
  intro q h
  by_cases e : q = p
  · exact e ▸ I.live p (local_nonempty l)
  · rw [if_neg e] at h; exact I.live q h

/-- A step of a lane that neither waits nor signals. -/
theorem Inv.idle (u : Cert.State) (live : ∀ p, u.cont p ≠ [] → V.live p) (taken : u.taken = st.run.taken)
    (held : ∀ s p, (u.held s p).Sublist (st.run.held s p))
    (closed : ∀ s p n, Closed u.tr s p n ↔ Closed st.run.tr s p n) : Inv V { st with run := u } where
  live := live
  epochs s p n h := by
    simp only [closed, taken] at h ⊢
    exact I.epochs s p n (h.imp ((held s p).subset ·) id)
  fresh s p := ⟨(I.fresh s p).1.sublist (held s p), fun n m c => (I.fresh s p).2 n ((held s p).subset m) ((closed ..).mp c)⟩
  passed s p x xm xr j lt := I.passed s p x xm xr j (by simpa only [taken] using lt)
  good t h := (I.good t h).mono fun s p n => (closed s p n).mpr
  apart := I.apart
  window := I.window
  past := I.past
  full := I.full
  count := I.count

theorem Inv.take (W : Wired V) {B : Barrier} {p k sd x n} (l : Local (st.run.cont p) (some (.take sd)) k)
    (xm : x ∈ V.chan.seats sd) (xr : x.role = p.role) (e : n = x.first + x.stride * st.run.taken sd p)
    (pass : B.passes (st.done sd.flip p.cta (cursor V.chan.depth (parity sd) n).1) (cursor V.chan.depth (parity sd) n).2 ∨
      sd = .producer ∧ n < V.chan.depth) : Inv V { st with run := taking st.run p k sd n } := by
  have live := I.live p (local_nonempty l)
  have closed : ∀ s q m, Closed (taking st.run p k sd n).tr s q m ↔ Closed st.run.tr s q m :=
    fun s q m => closed_other (by simp)
  have new := I.next_new W xm xr
  constructor
  case live => exact I.goto_live l
  case epochs =>
    intro s q m h
    rw [closed] at h
    simp only [taking, upd] at h ⊢
    by_cases c : s = sd ∧ q = p
    · obtain ⟨rfl, rfl⟩ := c
      simp only [and_self, if_true, List.mem_append, List.mem_singleton] at h ⊢
      rcases h with (h | rfl) | h
      · obtain ⟨a, y, ym, yr, j, lt, z⟩ := I.epochs s q m (.inl h); exact ⟨a, y, ym, yr, j, by omega, z⟩
      · exact ⟨live, x, xm, xr, _, Nat.lt_succ_self _, e⟩
      · obtain ⟨a, y, ym, yr, j, lt, z⟩ := I.epochs s q m (.inr h); exact ⟨a, y, ym, yr, j, by omega, z⟩
    · simp only [if_neg c] at h ⊢; exact I.epochs s q m h
  case fresh =>
    intro s q
    have old := I.fresh s q
    simp only [closed]
    simp only [taking, upd]
    by_cases c : s = sd ∧ q = p
    · obtain ⟨rfl, rfl⟩ := c
      simp only [and_self, if_true, List.mem_append, List.mem_singleton]
      refine ⟨List.pairwise_append.mpr ⟨old.1, by simp, ?_⟩, ?_⟩
      · intro a am b bm; rw [List.mem_singleton.mp bm, e]; exact new a (.inl am)
      · intro m h z
        rcases h with h | h
        · exact old.2 m h z
        · exact new _ (.inr z) (h.trans e)
    · simp only [if_neg c]; exact old
  case passed =>
    intro s q y ym yr j lt
    simp only [taking, upd] at lt
    by_cases c : s = sd ∧ q = p
    · obtain ⟨rfl, rfl⟩ := c
      simp only [and_self, if_true] at lt
      obtain rfl := W.single s x xm y ym (xr.trans yr.symm)
      rcases Nat.lt_succ_iff_lt_or_eq.mp lt with lt | rfl
      · exact I.passed s q x xm xr j lt
      · exact e ▸ I.take_passed W xm xr e pass
    · rw [if_neg c] at lt; exact I.passed s q y ym yr j lt
  case good => exact fun t h => (I.good t h).mono fun s q m => (closed s q m).mpr
  case apart => exact I.apart
  case window => exact I.window
  case past => exact I.past
  case full => exact I.full
  case count => exact I.count

theorem Inv.close {p k sd i n} (l : Local (st.run.cont p) (some (.close sd i)) k)
    (h : (st.run.held sd p)[i]? = some n) : Inv V { st with run := closing st.run p k sd i n } := by
  have mem := List.mem_of_getElem? h
  have closed : ∀ s q m, Closed (closing st.run p k sd i n).tr s q m →
      Closed st.run.tr s q m ∨ s = sd ∧ q = p ∧ m = n := by
    rintro s q m ⟨x, xm, a, b, c⟩
    rcases List.mem_cons.mp xm with rfl | xm
    · exact .inr ⟨by simpa using a.symm, b.symm, c.symm⟩
    · exact .inl ⟨x, xm, a, b, c⟩
  have grows : ∀ s q m, Closed st.run.tr s q m → Closed (closing st.run p k sd i n).tr s q m := fun _ _ _ => .cons _
  have sub : ∀ s q, ((closing st.run p k sd i n).held s q).Sublist (st.run.held s q) := by
    intro s q
    simp only [closing, upd]
    split
    · rename_i c; obtain ⟨rfl, rfl⟩ := c; exact List.eraseIdx_sublist _ _
    · exact List.Sublist.refl _
  constructor
  case live => exact I.goto_live l
  case epochs =>
    intro s q m c
    rcases c with c | c
    · exact I.epochs s q m (.inl ((sub s q).subset c))
    · rcases closed s q m c with c | ⟨rfl, rfl, rfl⟩
      · exact I.epochs s q m (.inr c)
      · exact I.epochs s q m (.inl mem)
  case fresh =>
    intro s q
    have old := I.fresh s q
    refine ⟨old.1.sublist (sub s q), fun m mm c => ?_⟩
    rcases closed s q m c with c | ⟨rfl, rfl, rfl⟩
    · exact old.2 m ((sub s q).subset mm) c
    · simp only [closing, upd, and_self, if_true] at mm
      obtain ⟨j, ne, e⟩ := List.mem_eraseIdx_iff_getElem?.mp mm
      exact ne (List.getElem?_inj (List.getElem?_eq_some_iff.mp e).1 old.1 (e.trans h.symm))
  case passed => exact I.passed
  case good => exact fun t c => (I.good t c).mono grows
  case apart => exact I.apart
  case window => exact I.window
  case past => exact I.past
  case full => exact I.full
  case count => exact I.count

/-- New arrivals join the ones in flight. -/
theorem Inv.send {ts : List Ticket} (nd : ts.Nodup) (new : ∀ t ∈ ts, t ∉ st.flying ∧ t ∉ st.landed)
    (good : ∀ t ∈ ts, Good V st.run.tr t) (window : ∀ t ∈ ts, t.lap = st.done t.side t.rank t.slot) :
    Inv V { st with flying := ts ++ st.flying } :=
  { I with
    good := fun t h => (or_assoc.mp (h.imp_left List.mem_append.mp)).elim (good t) (I.good t)
    apart := ⟨List.pairwise_append.mpr ⟨nd, I.apart.1, fun a am _ bm e => (new a am).1 (e ▸ bm)⟩, I.apart.2.1,
      fun t h => (List.mem_append.mp h).elim (fun h => (new t h).2) (I.apart.2.2 t)⟩
    window := fun t h => (List.mem_append.mp h).elim (window t) (I.window t) }

end Steps

theorem ticket_ext {a b : Ticket} (s : a.side = b.side) (r : a.rank = b.rank) (i : a.slot = b.slot) (g : a.lap = b.lap)
    (p : a.payer = b.payer) : a = b := by cases a; cases b; simp_all

/-- Distinct arrivals for one phase of one word come from distinct payers. -/
theorem distinct {s r i g} (ts : List Ticket) (nd : ts.Nodup)
    (word : ∀ t ∈ ts, t.side = s ∧ t.rank = r ∧ t.slot = i ∧ t.lap = g) : (ts.map Ticket.payer).Nodup :=
  List.pairwise_map.mpr (List.Pairwise.imp_of_mem (fun {a b} am bm ne e => by
    have ⟨a1, a2, a3, a4⟩ := word a am
    have ⟨b1, b2, b3, b4⟩ := word b bm
    exact ne (ticket_ext (a1.trans b1.symm) (a2.trans b2.symm) (a3.trans b3.symm) (a4.trans b4.symm) e)) nd)

section Arrivals
variable {V : View} {st : State} (W : Wired V) (I : Inv V st)
include W I

theorem Inv.arrive {p k sd i n x} (l : Local (st.run.cont p) (some (.close sd i)) k)
    (h : (st.run.held sd p)[i]? = some n) (xm : x ∈ V.chan.seats sd) (xr : x.role = p.role)
    (whole : Whole V (closing st.run p k sd i n).tr sd x p n) : Inv V { st with
      run := closing st.run p k sd i n
      flying := (V.chan.sent sd p.cta).map (fun r =>
        ⟨sd, r, n % V.chan.depth, n / V.chan.depth, payer x p⟩) ++ st.flying } := by
  have mem := List.mem_of_getElem? h
  have live := (I.epochs sd p n (.inl mem)).1
  obtain ⟨_, y, ym, yr, j, _, e⟩ := I.epochs sd p n (.inl mem)
  obtain ⟨_, z, zm, zr, ze⟩ := owner_slot W (⟨live, y, ym, yr, j, e⟩ : V.owns sd p n)
  obtain rfl := W.single sd x xm z zm (xr.trans zr.symm)
  have ranks : p.cta ∈ (V.role x.role).ranks := xr ▸ live.1
  refine (I.close l h).send ?_ ?_ ?_ ?_
  · exact List.pairwise_map.mpr ((W.once sd x xm _ ranks).imp fun ne e => ne (congrArg Ticket.rank e))
  · intro t tm
    obtain ⟨r, _, rfl⟩ := List.mem_map.mp tm
    have old : ¬ Good V st.run.tr ⟨sd, r, n % V.chan.depth, n / V.chan.depth, payer x p⟩ := fun g => by
      have := g.2.2 x xm p live xr.symm rfl
      simp only [lap_slot] at this
      exact (I.fresh sd p).2 n mem this
    exact ⟨fun m => old (I.good _ (.inl m)), fun m => old (I.good _ (.inr m))⟩
  · intro t tm
    obtain ⟨r, rm, rfl⟩ := List.mem_map.mp tm
    refine ⟨Nat.mod_lt n W.depth, payer_mem live xm xr ze rm, fun y ym q lq qr e => ?_⟩
    have role : q.role = p.role := congrArg Payer.role e
    obtain rfl := W.single sd x xm y ym (xr.trans (role.symm.trans qr))
    simp only [lap_slot]
    exact whole q lq e
  · intro t tm
    obtain ⟨r, rm, rfl⟩ := List.mem_map.mp tm
    exact I.issue_window W mem xm xr rm

omit W in
theorem Inv.land {size a t b} (C : Counted V size) (split : st.flying = a ++ t :: b) :
    Inv V (st.land size t (a ++ b)) := by
  have perm : st.flying.Perm (t :: (a ++ b)) := split ▸ List.perm_middle
  have tm : t ∈ st.flying := perm.mem_iff.mpr (.head _)
  have ⟨tout, rest⟩ := List.nodup_cons.mp (perm.nodup_iff.mp I.apart.1)
  have sub : ∀ u ∈ a ++ b, u ∈ st.flying := fun u h => perm.mem_iff.mpr (.tail _ h)
  have new := I.apart.2.2 t tm
  have now := I.window t tm
  have ⟨slot, tp, _⟩ := I.good t (.inl tm)
  -- The arrivals of this phase, with the new one.
  let word := fun u : Ticket => u.side = t.side ∧ u.rank = t.rank ∧ u.slot = t.slot ∧ u.lap = st.done t.side t.rank t.slot
  let here := t :: st.landed.filter fun u => word u
  have inHere : ∀ u ∈ here, word u ∧ (u = t ∨ u ∈ st.landed) := by
    intro u h
    rcases List.mem_cons.mp h with rfl | h
    · exact ⟨⟨rfl, rfl, rfl, now⟩, .inl rfl⟩
    · have := List.mem_filter.mp h; exact ⟨of_decide_eq_true this.2, .inr this.1⟩
  have nd : here.Nodup := List.nodup_cons.mpr
    ⟨fun h => new (List.mem_filter.mp h).1, I.apart.2.1.sublist List.filter_sublist⟩
  have len : here.length = st.got t.side t.rank t.slot + 1 := by
    simp only [here, List.length_cons, I.count, word]
  have nd' := distinct (s := t.side) (r := t.rank) (i := t.slot) here nd fun u h => (inHere u h).1
  have pay : ∀ P ∈ here.map Ticket.payer, P ∈ payers V t.side t.rank t.slot := by
    intro P h
    obtain ⟨u, um, rfl⟩ := List.mem_map.mp h
    obtain ⟨⟨a, b, c, _⟩, f⟩ := inHere u um
    have := (I.good u (f.imp (fun e => by rw [e]; exact tm) id)).2.1
    rwa [a, b, c] at this
  -- A full count leaves no payer out.
  have all : st.got t.side t.rank t.slot + 1 = size t.side t.rank t.slot →
      ∀ P ∈ payers V t.side t.rank t.slot, ∃ u ∈ here, u.payer = P := by
    intro full P Pm
    refine Classical.byContradiction fun no => ?_
    have := nodup_shorter nd' pay Pm fun h => no (List.mem_map.mp h)
    rw [List.length_map, len, full, C _ _ _ slot] at this
    exact Nat.lt_irrefl _ this
  have grow : ∀ s r i, st.done s r i ≤ (st.land size t (a ++ b)).done s r i := by
    intro s r i
    simp only [State.land]
    split
    · by_cases c : s = t.side ∧ r = t.rank ∧ i = t.slot
      · obtain ⟨rfl, rfl, rfl⟩ := c; rw [set_at]; exact Nat.le_succ _
      · rw [set_other c]; exact Nat.le_refl _
    · exact Nat.le_refl _
  have same : ∀ s r i, ¬ (s = t.side ∧ r = t.rank ∧ i = t.slot) →
      (st.land size t (a ++ b)).done s r i = st.done s r i := by
    intro s r i c
    simp only [State.land]
    split
    · exact set_other c
    · rfl
  constructor
  case live => exact I.live
  case epochs => exact I.epochs
  case fresh => exact I.fresh
  case passed => exact fun s p x xm xr j lt => Passed.mono grow (I.passed s p x xm xr j lt)
  case good =>
    intro u h
    rcases h with h | h
    · exact I.good u (.inl (sub u h))
    · rcases List.mem_cons.mp h with rfl | h
      · exact I.good u (.inl tm)
      · exact I.good u (.inr h)
  case apart =>
    refine ⟨rest, List.nodup_cons.mpr ⟨new, I.apart.2.1⟩, fun u h m => ?_⟩
    rcases List.mem_cons.mp m with rfl | m
    · exact tout h
    · exact I.apart.2.2 u (sub u h) m
  case window =>
    intro u h
    have uw := I.window u (sub u h)
    by_cases c : u.side = t.side ∧ u.rank = t.rank ∧ u.slot = t.slot
    · by_cases full : st.got t.side t.rank t.slot + 1 = size t.side t.rank t.slot
      · have um := (I.good u (.inl (sub u h))).2.1
        obtain ⟨c1, c2, c3⟩ := c
        rw [c1, c2, c3] at um uw
        obtain ⟨v, vm, e⟩ := all full _ um
        obtain ⟨⟨v1, v2, v3, v4⟩, f⟩ := inHere v vm
        obtain rfl : u = v := ticket_ext (c1.trans v1.symm) (c2.trans v2.symm) (c3.trans v3.symm) (uw.trans v4.symm) e.symm
        rcases f with rfl | f
        · exact absurd h tout
        · exact absurd f (I.apart.2.2 u (sub u h))
      · simp only [State.land, if_neg full]; exact uw
    · rw [same _ _ _ c]; exact uw
  case past =>
    intro u h
    refine Nat.le_trans ?_ (grow ..)
    rcases List.mem_cons.mp h with rfl | h
    · exact Nat.le_of_eq now
    · exact I.past u h
  case full =>
    intro s r i g P lt done Pm
    by_cases old : g < st.done s r i
    · exact .tail _ (I.full s r i g P lt old Pm)
    · by_cases c : s = t.side ∧ r = t.rank ∧ i = t.slot
      · obtain ⟨rfl, rfl, rfl⟩ := c
        simp only [State.land] at done
        split at done
        · rename_i full
          rw [set_at] at done
          obtain ⟨u, um, e⟩ := all full P Pm
          obtain ⟨⟨u1, u2, u3, u4⟩, f⟩ := inHere u um
          obtain rfl : u = ⟨t.side, t.rank, t.slot, g, P⟩ :=
            ticket_ext u1 u2 u3 (u4.trans (by simp only; omega)) e
          exact List.mem_cons.mpr f
        · exact absurd done old
      · rw [same _ _ _ c] at done; exact absurd done old
  case count =>
    intro s r i
    by_cases c : s = t.side ∧ r = t.rank ∧ i = t.slot
    · obtain ⟨rfl, rfl, rfl⟩ := c
      by_cases full : st.got t.side t.rank t.slot + 1 = size t.side t.rank t.slot
      · simp only [State.land, if_pos full, set_at]
        refine (List.length_eq_zero_iff.mpr (List.filter_eq_nil_iff.mpr fun u h => ?_)).symm
        simp only [decide_eq_true_eq]
        rintro ⟨u1, u2, u3, u4⟩
        rcases List.mem_cons.mp h with rfl | h
        · omega
        · have := I.past u h; rw [u1, u2, u3] at this; omega
      · simp only [State.land, if_neg full, set_at]
        rw [List.filter_cons_of_pos (by simp [now]), ← len]
    · have other : ¬ (t.side = s ∧ t.rank = r ∧ t.slot = i ∧ t.lap = st.done s r i) :=
        fun ⟨a, b, d, _⟩ => c ⟨a.symm, b.symm, d.symm⟩
      rw [same _ _ _ c]
      simp only [State.land, set_other c]
      rw [List.filter_cons_of_neg (by simpa using other)]
      exact I.count s r i

end Arrivals

theorem inv_init (V : View) : Inv V { run := V.init } where
  live p h := by
    simp only [View.init] at h
    by_cases l : V.live p
    · exact l
    · rw [if_neg l] at h; exact absurd rfl h
  epochs s p n h := by rcases h with h | ⟨_, h, _⟩ <;> simp [View.init] at h
  fresh s p := ⟨List.nodup_nil, fun _ h => by simp [View.init] at h⟩
  passed s p x xm xr j lt := by simp [View.init] at lt
  good t h := by rcases h with h | h <;> simp at h
  apart := ⟨List.nodup_nil, List.nodup_nil, fun _ h => by simp at h⟩
  window t h := by simp at h
  past t h := by simp at h
  full s r i g P _ lt := by simp at lt
  count s r i := rfl

/-! ## The theorems -/

section Main
variable {V : View} {B : Barrier} {size : Completions} {st su : State} (W : Wired V) (C : Counted V size)
include W C

theorem Inv.step (I : Inv V st) (h : Step V B size st su) : Inv V su := by
  have same : ∀ s p, (st.run.held s p).Sublist (st.run.held s p) := fun _ _ => List.Sublist.refl _
  cases h with
  | tau l => exact I.idle _ (I.goto_live l) rfl same fun _ _ _ => Iff.rfl
  | use l _ => exact I.idle _ (I.goto_live l) rfl same fun _ _ _ => closed_other (by simp)
  | fence l => exact I.idle _ (I.goto_live l) rfl same fun _ _ _ => closed_other (by simp)
  | retire l _ =>
    refine I.idle _ (I.goto_live l) rfl (fun s q => ?_) fun _ _ _ => Iff.rfl
    simp only [upd]
    split
    · rename_i c; obtain ⟨rfl, rfl⟩ := c; exact List.eraseIdx_sublist _ _
    · exact same s q
  | take l xm xr e pass => exact I.take W l xm xr e pass
  | close l h => exact I.close l h
  | arrive l h xm xr whole => exact I.arrive W l h xm xr whole
  | land split => exact I.land C split

theorem Reach.inv (r : Reach V B size st) : Inv V st := by
  induction r with
  | init => exact inv_init V
  | step _ h ih => exact ih.step W C h

/-- **A coupled wait that passes observed what `Grant` says.** -/
theorem take_grant (r : Reach V B size st) {sd p x n} (xm : x ∈ V.chan.seats sd) (xr : x.role = p.role)
    (e : n = x.first + x.stride * st.run.taken sd p)
    (pass : B.passes (st.done sd.flip p.cta (cursor V.chan.depth (parity sd) n).1) (cursor V.chan.depth (parity sd) n).2 ∨
      sd = .producer ∧ n < V.chan.depth) : Grant V st.run.tr sd p n :=
  grant_of_words W.depth ((r.inv W C).paid W) ((r.inv W C).take_passed W xm xr e pass)

/-- **A coupled run is a run of `Cert.Reach`**, whatever the interleaving and the order of deliveries. -/
theorem reach_cert (r : Reach V B size st) : Cert.Reach V st.run := by
  induction r with
  | init => exact .init
  | step r h ih =>
    cases h with
    | tau l => exact ih.step (.tau l)
    | use l h => exact ih.step (.use l h)
    | fence l => exact ih.step (.fence l)
    | retire l h => exact ih.step (.retire l h)
    | take l xm xr e pass =>
      have g := take_grant W C r xm xr e pass
      subst e; exact ih.step (.take l xm xr g)
    | close l h => exact ih.step (.close l h)
    | arrive l h => exact ih.step (.close l h)
    | land => exact ih

omit W C in
/-- Every wait in a run's trace had observed what `Grant` says when it passed. -/
theorem granted {s : Cert.State} (r : Cert.Reach V s) : (∀ x ∈ s.tr, x.time < s.tr.length) ∧
    ∀ x ∈ s.tr, ∀ sd, x.act = .take sd → Grant V (s.tr.filter (·.time < x.time)) sd x.who x.epoch := by
  induction r with
  | init => constructor <;> intro x h <;> simp [View.init] at h
  | step r h ih =>
    rename_i s t
    have log : ∀ (p : Part) (a : Act) (n : Nat), (∀ sd, a = .take sd → Grant V s.tr sd p n) →
        (∀ x ∈ (⟨s.tr.length, p, a, n⟩ :: s.tr : List Event), x.time < s.tr.length + 1) ∧
        ∀ x ∈ (⟨s.tr.length, p, a, n⟩ :: s.tr : List Event), ∀ sd, x.act = .take sd →
          Grant V ((⟨s.tr.length, p, a, n⟩ :: s.tr : List Event).filter (·.time < x.time)) sd x.who x.epoch := by
      intro p a n g
      refine ⟨fun x h => ?_, fun x h sd e => ?_⟩
      · rcases List.mem_cons.mp h with rfl | h
        · exact Nat.lt_succ_self _
        · exact Nat.lt_succ_of_lt (ih.1 x h)
      · rcases List.mem_cons.mp h with rfl | h
        · rw [List.filter_cons_of_neg (by simp), List.filter_eq_self.mpr fun y m => by simpa using ih.1 y m]
          exact g sd e
        · rw [List.filter_cons_of_neg (by have := ih.1 x h; simp; omega)]
          exact ih.2 x h sd e
    cases h with
    | tau | retire => exact ih
    | take _ _ _ g => exact log _ _ _ fun sd e => by cases e; exact g
    | close | use | fence => exact log _ _ _ fun sd e => by cases e

/-- **Every wait that passes in a coupled run satisfies `Grant`** on the events before it. -/
theorem every_take_granted (r : Reach V B size st) : ∀ x ∈ st.run.tr, ∀ sd, x.act = .take sd →
    Grant V (st.run.tr.filter (·.time < x.time)) sd x.who x.epoch :=
  (granted (reach_cert W C r)).2

/-- **The certificate holds of coupled runs**: conflicting accesses are ordered and fenced, with no grant assumed. -/
theorem coupled_race_free {P : Policy} (ok : V.check P = true) (r : Reach V B size st) : ∀ u ∈ st.run.tr,
    ∀ v ∈ st.run.tr, ∀ c su sv eu ev, Conflict V c su sv eu ev u v →
      Protects P V st.run.tr c su eu ev u v ∨ Protects P V st.run.tr c sv ev eu v u :=
  (certContract P V ok).raceFree _ (reach_cert W C r)

end Main

/-! ## The programmed counts are the payers -/

def kind : Mech → Arrival.Kind
  | .threads => .threads
  | .cpasync => .cpasync
  | .warps => .warps
  | .tma => .tma
  | .umma => .umma

/-- The rows of `Arrival.Site` for the word of slot `i`: one per owning role and rank. Where two CTAs fill one word,
only one of them arms it, and these rows count fills, not tickets. -/
def sites (V : View) (s : Side) (i : Nat) : List Arrival.Site :=
  (V.chan.seats s).flatMap fun x => if x.first = i % x.stride then
    (V.role x.role).ranks.map fun c =>
      let warps := if x.mech == .tma || x.mech == .umma then 1 else (V.role x.role).lanes / 32
      Arrival.joined ⟨kind x.mech, 0, warps⟩ (V.chan.sent s c) else []

theorem programmed_flatMap {α} (l : List α) (f : α → List Arrival.Site) (r : Nat) :
    Arrival.programmed (l.flatMap f) r = (l.map fun x => Arrival.programmed (f x) r).sum := by
  induction l with
  | nil => rfl
  | cons a l ih =>
    rw [List.flatMap_cons, List.map_cons, List.sum_cons, ← ih]
    simp only [Arrival.programmed, List.map_append]
    induction (f a) with
    | nil => simp
    | cons b m ih => simp only [List.map_cons, List.cons_append, List.sum_cons, ih, Nat.add_assoc]

/-- **`Arrival.programmed` counts each word's payers.** -/
theorem counted_programmed {V : View} (warps : ∀ r ∈ V.roles, 32 ∣ r.lanes) :
    Counted V fun s r i => Arrival.programmed (sites V s i) r := by
  intro s r i _
  simp only [sites, payers, programmed_flatMap, List.length_flatMap]
  congr 1
  refine List.map_congr_left fun x _ => ?_
  split
  · simp only [Arrival.programmed, List.map_map, List.length_flatMap]
    congr 1
    refine List.map_congr_left fun c _ => ?_
    have ⟨w, hw⟩ : 32 ∣ (V.role x.role).lanes := by
      simp only [View.role, List.getD_eq_getElem?_getD]
      cases e : V.roles[x.role]? with
      | none => exact ⟨0, rfl⟩
      | some r => exact warps r (List.mem_of_getElem? e)
    simp only [Function.comp, Arrival.joined]
    split
    · simp only [List.length_map, List.length_range, hw]
      cases x.mech <;> simp [Arrival.credits, kind, units] <;> omega
    · rfl
  · rfl

/-- The same for the arrivals that `Arrival.arrivalContract` counts instruction by instruction. -/
theorem counted_arrivals {V : View} {n : Nat} (warps : ∀ r ∈ V.roles, 32 ∣ r.lanes)
    (admitted : ∀ s i, ∀ x ∈ sites V s i, Arrival.Admitted n x) :
    Counted V fun s r i => (Arrival.arrivals n (sites V s i)).count r := fun s r i lt =>
  (Arrival.arrivalContract n _ (admitted s i) r).1.symm.trans (counted_programmed warps s r i lt)

/-! ## Deciding `Wired` -/

deriving instance DecidableEq for Seat

instance {P : Side → Prop} [∀ s, Decidable (P s)] : Decidable (∀ s, P s) :=
  decidable_of_iff (P .producer ∧ P .consumer) ⟨fun h s => match s with | .producer => h.1 | .consumer => h.2, fun h => ⟨h _, h _⟩⟩

instance (V : View) (s : Side) (c i : Nat) : Decidable (Hosts V s c i) := by unfold Hosts; infer_instance

instance (V : View) : Decidable (Wired V) :=
  decidable_of_iff (0 < V.chan.depth ∧
    (∀ s, ∀ x ∈ V.chan.seats s, ∀ y ∈ V.chan.seats s, x.role = y.role → x = y) ∧
    (∀ s, ∀ x ∈ V.chan.seats s, x.first < x.stride ∧ V.chan.depth % x.stride = 0) ∧
    (∀ s, ∀ x ∈ V.chan.seats s, ∀ c ∈ (V.role x.role).ranks, (V.chan.sent s c).Nodup) ∧
    ∀ s, ∀ x ∈ V.chan.seats s, ∀ c ∈ (V.role x.role).ranks, ∀ r ∈ V.chan.sent s c,
      c ∈ V.chan.sent s.flip r ∧ ∀ i < V.chan.depth, Hosts V s.flip r i)
    ⟨fun ⟨a, b, c, d, e⟩ => ⟨a, b, c, d, e⟩, fun h => ⟨h.depth, h.single, h.walk, h.once, h.back⟩⟩

end Warpdrive.Cert.Compose
