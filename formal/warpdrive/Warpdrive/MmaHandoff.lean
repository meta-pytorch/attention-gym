import Warpdrive.JointGemm

/-! Operand lifetime on a TMA(A+B) → UMMA ring: does the EMPTY signal of one turn cover the
*operand reads* of every MMA micro-op of that turn before the same stage is refilled?

The machine below is chronological and physical. The load warp and the MMA warp have
independent program counters. An issued tcgen05.mma is only an issue: its two shared-memory
operand reads and its completion are later events. A tcgen05.commit is only an issue as well;
its arrive-on is a later event that waits for the micro-ops *initiated earlier by the thread
that executes the commit*. Whether a turn's last MMA is one of those is computed from the
chronological order and the elected-thread identities, never supplied. A TMA copy's payload
effect and its complete_tx are separate events after its issue; mbarrier phase transitions are
separate from the last arrival. See ../MmaHandoffModel.md for the ISA sentences behind each
law and for what remains assumed. -/
namespace Warpdrive.MmaHandoff
open JoinRing (Cursor)

inductive Operand where | a | b deriving DecidableEq, Repr
inductive Side where | full | empty deriving DecidableEq, Repr

/-- One mbarrier object of the ring. -/
structure BarId (d : Nat) where
  side : Side
  stage : Fin d
  deriving DecidableEq

/-- One cp.async.bulk.tensor issue: the stage slab it fills, the barrier its complete_tx
targets and the bytes it reports. -/
structure Copy (d : Nat) where
  operand : Operand
  slab : Fin d
  bar : BarId d
  bytes : Nat

/-- One trip of the load warp in program order: true EMPTY wait, arrive.expect_tx, copies. -/
structure PTurn (d : Nat) where
  wait : BarId d
  parity : Nat
  arm : BarId d
  armBytes : Nat
  copies : List (Copy d)

/-- One tcgen05.mma issue: the electing thread and the stage slab each operand descriptor
starts in. -/
structure Mma (d : Nat) where
  issuer : Nat
  a : Fin d
  b : Fin d

def Mma.slab (u : Mma d) : Operand → Fin d | .a => u.a | .b => u.b

/-- One trip of the MMA warp: true FULL wait, then the issues and one commit in chronological
order. `before` issues precede the commit; the rest follow it. -/
structure CTurn (d : Nat) where
  wait : BarId d
  parity : Nat
  mmas : List (Mma d)
  before : Nat
  issuer : Nat
  commit : BarId d

/-- Program counter value at which issue `q` executes: 0 is the wait, the commit sits after
`before` issues, and the last value is the loop back-edge. -/
def CTurn.pos (t : CTurn d) (q : Nat) : Nat := if q < t.before then q + 1 else q + 2
def CTurn.commitPos (t : CTurn d) : Nat := min t.before t.mmas.length + 1

/-- Bytes reported by copy `q`; a positive default keeps the ticket model total. -/
def PTurn.size (t : PTurn d) (q : Nat) : Nat := (t.copies[q]?.map (·.bytes)).getD 1

structure Program (d : Nat) where
  count : BarId d → Nat
  prod : Nat → Option (PTurn d)
  cons : Nat → Option (CTurn d)

/-- The micro-ops a commit tracks (§9.7.18.12.1): every tcgen05.mma initiated before it by
the thread that executes it, in this turn and in all earlier ones. -/
def Program.tracked (p : Program d) (n : Nat) : List (Nat × Nat) :=
  match p.cons n with
  | none => []
  | some t => (List.range (n + 1)).flatMap fun k => match p.cons k with
    | none => []
    | some u => ((List.range u.mmas.length).filter fun q =>
        (decide (k < n) || decide (q < t.before)) &&
          (u.mmas[q]?.map (·.issuer) == some t.issuer)).map fun q => (k, q)

/-- Physical-event laws, one switch each, so that every theorem names the ones it uses and
the controls can withdraw one at a time. -/
structure Laws where
  /-- Each operand read of a tcgen05.mma is over when that micro-op completes. -/
  reads : Bool
  /-- A commit's arrive-on waits for the completion of every micro-op it tracks. -/
  tracks : Bool
  /-- A copy's complete_tx follows that copy's own payload effect. -/
  lands : Bool

def Laws.ptx : Laws := ⟨true, true, true⟩

/-- `phase` counts completed phases and a wait reads its low bit only. `pending` and `tx` are
the arrival count and the signed transaction bytes of the current phase. Flags are per dynamic
occurrence: (trip, index). -/
structure State (d : Nat) where
  pturn : Nat
  pstep : Nat
  cturn : Nat
  cstep : Nat
  phase : BarId d → Nat
  pending : BarId d → Nat
  tx : BarId d → Int
  written : Nat → Nat → Bool
  landed : Nat → Nat → Bool
  read : Nat → Nat → Operand → Bool
  done : Nat → Nat → Bool
  arrived : Nat → Bool

def initial (p : Program d) : State d :=
  ⟨0, 0, 0, 0, fun _ => 0, p.count, fun _ => 0, fun _ _ => false, fun _ _ => false,
    fun _ _ _ => false, fun _ _ => false, fun _ => false⟩

def upd {ι α : Type} [DecidableEq ι] (f : ι → α) (i : ι) (v : α) : ι → α :=
  fun k => if k = i then v else f k

def mark (f : Nat → Nat → Bool) (m q : Nat) : Nat → Nat → Bool :=
  fun i k => if i = m ∧ k = q then true else f i k

/-- The load warp has entered trip `m` (passed its EMPTY wait). -/
def State.began (s : State d) (m : Nat) : Prop := m < s.pturn ∨ (m = s.pturn ∧ 1 ≤ s.pstep)
def State.armed (s : State d) (m : Nat) : Prop := m < s.pturn ∨ (m = s.pturn ∧ 2 ≤ s.pstep)
def State.copied (s : State d) (m q : Nat) : Prop := m < s.pturn ∨ (m = s.pturn ∧ q + 2 < s.pstep)
def State.issued (s : State d) (t : CTurn d) (n q : Nat) : Prop :=
  n < s.cturn ∨ (n = s.cturn ∧ t.pos q < s.cstep)
def State.committed (s : State d) (t : CTurn d) (n : Nat) : Prop :=
  n < s.cturn ∨ (n = s.cturn ∧ t.commitPos < s.cstep)

inductive Event (d : Nat) where
  /-- Next instruction of the load warp: true wait, arm, one copy issue, or the back-edge. -/
  | producer
  /-- Next instruction of the MMA warp: true wait, one issue or the commit, or the back-edge. -/
  | consumer
  /-- Payload effect of copy `q` of load trip `m`. -/
  | write (m q : Nat)
  /-- complete_tx of that copy. -/
  | land (m q : Nat)
  /-- Last shared-memory read of operand `x` by micro-op `q` of MMA trip `n`. -/
  | read (n q : Nat) (x : Operand)
  /-- Overall completion of that micro-op. -/
  | finish (n q : Nat)
  /-- arrive-on of the commit of MMA trip `n`. -/
  | arrive (n : Nat)
  /-- Phase transition of one mbarrier. -/
  | flip (b : BarId d)
  deriving DecidableEq

/-- A wait is shown only when it returns true: its operand differs from the phase bit.
Issues need nothing. Every asynchronous event needs its own issue; the three switchable laws
add the remaining premises. A phase completes at zero pending arrivals and zero bytes. -/
def enabled (laws : Laws) (p : Program d) (s : State d) : Event d → Prop
  | .producer => ∃ t, p.prod s.pturn = some t ∧ (s.pstep = 0 → s.phase t.wait % 2 ≠ t.parity)
  | .consumer => ∃ t, p.cons s.cturn = some t ∧ (s.cstep = 0 → s.phase t.wait % 2 ≠ t.parity)
  | .write m q => ∃ t, p.prod m = some t ∧ ∃ c, t.copies[q]? = some c ∧
      s.copied m q ∧ s.written m q = false
  | .land m q => ∃ t, p.prod m = some t ∧ ∃ c, t.copies[q]? = some c ∧
      s.copied m q ∧ s.landed m q = false ∧ (laws.lands = true → s.written m q = true)
  | .read n q x => ∃ t, p.cons n = some t ∧ ∃ u, t.mmas[q]? = some u ∧
      s.issued t n q ∧ s.read n q x = false
  | .finish n q => ∃ t, p.cons n = some t ∧ ∃ u, t.mmas[q]? = some u ∧
      s.issued t n q ∧ s.done n q = false ∧
      (laws.reads = true → s.read n q .a = true ∧ s.read n q .b = true)
  | .arrive n => ∃ t, p.cons n = some t ∧ s.committed t n ∧ s.arrived n = false ∧
      (laws.tracks = true → ∀ k ∈ p.tracked n, s.done k.1 k.2 = true)
  | .flip b => s.pending b = 0 ∧ s.tx b = 0

def advance (p : Program d) (s : State d) : Event d → State d
  | .producer => match p.prod s.pturn with
    | none => s
    | some t =>
      if s.pstep = t.copies.length + 2 then {s with pturn := s.pturn + 1, pstep := 0}
      else if s.pstep = 1 then {s with
        pstep := 2
        pending := upd s.pending t.arm (s.pending t.arm - 1)
        tx := upd s.tx t.arm (s.tx t.arm + t.armBytes)}
      else {s with pstep := s.pstep + 1}
  | .consumer => match p.cons s.cturn with
    | none => s
    | some t =>
      if s.cstep = t.mmas.length + 2 then {s with cturn := s.cturn + 1, cstep := 0}
      else {s with cstep := s.cstep + 1}
  | .write m q => {s with written := mark s.written m q}
  | .land m q => match p.prod m with
    | none => s
    | some t => match t.copies[q]? with
      | none => s
      | some c => {s with landed := mark s.landed m q, tx := upd s.tx c.bar (s.tx c.bar - c.bytes)}
  | .read n q x => {s with
      read := fun i k y => if i = n ∧ k = q ∧ y = x then true else s.read i k y}
  | .finish n q => {s with done := mark s.done n q}
  | .arrive n => match p.cons n with
    | none => s
    | some t => {s with
        arrived := fun i => if i = n then true else s.arrived i
        pending := upd s.pending t.commit (s.pending t.commit - 1)}
  | .flip b => {s with
      phase := upd s.phase b (s.phase b + 1)
      pending := upd s.pending b (p.count b)
      tx := upd s.tx b 0}

/-- Every finite chronological log the machine admits, with the state it reaches. -/
inductive Run (laws : Laws) (p : Program d) : List (Event d) → State d → Prop where
  | init : Run laws p [] (initial p)
  | step {es s e} : Run laws p es s → enabled laws p s e → Run laws p (es ++ [e]) (advance p s e)

private instance decSome {α : Type} (o : Option α) (P : α → Prop) [∀ a, Decidable (P a)] :
    Decidable (∃ a, o = some a ∧ P a) :=
  match o with
  | none => isFalse (by simp)
  | some a => if h : P a then isTrue ⟨a, rfl, h⟩ else isFalse (by simpa using h)

instance (laws : Laws) (p : Program d) (s : State d) (e : Event d) :
    Decidable (enabled laws p s e) := by
  cases e <;> unfold enabled State.copied State.issued State.committed <;> infer_instance

def replay (laws : Laws) (p : Program d) (s : State d) : List (Event d) → Option (State d)
  | [] => some s
  | e :: es => if enabled laws p s e then replay laws p (advance p s e) es else none

/-! ### Cursor: which stage and lap a trip names -/

section Ring
variable {d : Nat} [NeZero d]

/-- Both endpoints walk the ring with the existing cursor model; trip `n` uses stage
`(cur d n).stage` for the `(cur d n).lap`-th time. -/
def cur (d : Nat) [NeZero d] : Nat → Cursor d
  | 0 => ⟨0, 0⟩
  | n + 1 => (cur d n).next

private theorem visits_self (n : Nat) : (cur d n).visits (cur d n).stage = (cur d n).lap := by
  simp [Cursor.visits]

private theorem visits_mono {a b : Nat} (h : a ≤ b) (j : Fin d) :
    (cur d a).visits j ≤ (cur d b).visits j := by
  induction h with
  | refl => exact Nat.le_refl _
  | step _ ih => rw [cur, Cursor.next_visits]; omega

/-- Visits to stage `j` by an endpoint in trip `t`; `hit` says whether it has passed the
instruction being counted in that trip. -/
def seen (t : Nat) (hit : Bool) (j : Fin d) : Nat :=
  (cur d t).visits j + if hit = true ∧ j = (cur d t).stage then 1 else 0

private theorem seen_false (t : Nat) (j : Fin d) : seen t false j = (cur d t).visits j := by
  simp [seen]

private theorem seen_true (t : Nat) (j : Fin d) :
    seen t true j = (cur d t).visits j + if j = (cur d t).stage then 1 else 0 := by simp [seen]

private theorem seen_next (t : Nat) (j : Fin d) : seen (t + 1) false j = seen t true j := by
  rw [seen_false, seen_true, cur, Cursor.next_visits]

private theorem seen_le (t : Nat) (hit : Bool) (j : Fin d) :
    seen t false j ≤ seen t hit j ∧ seen t hit j ≤ seen t true j := by
  cases hit <;> simp [seen]

/-- The one fact about cursors the proof uses: a trip is counted on its own stage exactly
when the endpoint is past it. -/
private theorem lap_lt_seen {m t : Nat} {hit : Bool} :
    (cur d m).lap < seen t hit (cur d m).stage ↔ m < t ∨ (m = t ∧ hit = true) := by
  constructor
  · intro h
    rcases Nat.lt_trichotomy m t with lt | eq | gt
    · exact .inl lt
    · subst eq; cases hit
      · rw [seen_false, visits_self] at h; omega
      · exact .inr ⟨rfl, rfl⟩
    · have a := (seen_le t hit (cur d m).stage).2
      rw [← seen_next, seen_false] at a
      have b := visits_mono (d := d) (show t + 1 ≤ m from gt) (cur d m).stage
      rw [visits_self] at b; omega
  · rintro (lt | ⟨rfl, rfl⟩)
    · have a := visits_mono (d := d) (show m + 1 ≤ t from lt) (cur d m).stage
      have b : (cur d (m + 1)).visits (cur d m).stage = (cur d m).lap + 1 := by
        rw [cur, Cursor.next_visits, visits_self]; simp
      have c := (seen_le t hit (cur d m).stage).1
      rw [seen_false] at c; omega
    · rw [seen_true, visits_self]; simp

private theorem lap_lt {n k : Nat} (same : (cur d n).stage = (cur d k).stage) (lt : n < k) :
    (cur d n).lap < (cur d k).lap := by
  have h := (lap_lt_seen (d := d) (hit := false)).mpr (.inl lt)
  rwa [seen_false, same, visits_self] at h

private theorem lap_le {n k : Nat} (same : (cur d n).stage = (cur d k).stage) (le : n ≤ k) :
    (cur d n).lap ≤ (cur d k).lap := by
  rcases Nat.lt_or_eq_of_le le with lt | rfl
  · exact Nat.le_of_lt (lap_lt same lt)
  · exact Nat.le_refl _

private theorem trip_unique {n k : Nat} (same : (cur d n).stage = (cur d k).stage)
    (lap : (cur d n).lap = (cur d k).lap) : n = k := by
  rcases Nat.lt_trichotomy n k with lt | eq | gt
  · have := lap_lt same lt; omega
  · exact eq
  · have := lap_lt same.symm gt; omega

/-! ### What a checked program is -/

/-- The load trip names its own stage on all three barrier operands and the cursor's parity,
and arms exactly the bytes its copies report. -/
def PTurn.Fits (c : Cursor d) (t : PTurn d) : Prop :=
  t.wait = ⟨.empty, c.stage⟩ ∧ t.parity = (c.lap + 1) % 2 ∧ t.arm = ⟨.full, c.stage⟩ ∧
  t.armBytes = ((List.range t.copies.length).map t.size).sum ∧
  ∀ x ∈ t.copies, x.slab = c.stage ∧ x.bar = ⟨.full, c.stage⟩ ∧ 0 < x.bytes

/-- The MMA trip waits on its stage's FULL with the cursor's parity; its commit targets that
stage's EMPTY, comes after every issue and is executed by the thread that issued them. -/
def CTurn.Fits (c : Cursor d) (t : CTurn d) : Prop :=
  t.wait = ⟨.full, c.stage⟩ ∧ t.parity = c.lap % 2 ∧ t.commit = ⟨.empty, c.stage⟩ ∧
  t.before = t.mmas.length ∧ ∀ u ∈ t.mmas, u.issuer = t.issuer ∧ u.a = c.stage ∧ u.b = c.stage

instance (c : Cursor d) (t : PTurn d) : Decidable (t.Fits c) := by unfold PTurn.Fits; infer_instance
instance (c : Cursor d) (t : CTurn d) : Decidable (t.Fits c) := by unfold CTurn.Fits; infer_instance

structure Sound (p : Program d) : Prop where
  count : ∀ b, p.count b = 1
  prod : ∀ m t, p.prod m = some t → t.Fits (cur d m)
  cons : ∀ n t, p.cons n = some t → t.Fits (cur d n)

/-! ### Reached-state invariant -/

def taken (s : State d) (j : Fin d) : Nat := seen s.pturn (decide (1 ≤ s.pstep)) j
def armedCount (s : State d) (j : Fin d) : Nat := seen s.pturn (decide (2 ≤ s.pstep)) j
def acquired (s : State d) (j : Fin d) : Nat := seen s.cturn (decide (1 ≤ s.cstep)) j

/-- Control projection of one stage onto the existing joined-stage model. Its single member is
the commit's completion ticket; its issue and write counters are instantiated by the arm,
because byte-level publication is carried by `FullTransactions` instead. -/
def ring (s : State d) (j : Fin d) : Fanout.State Unit where
  taken := taken s j
  issued := armedCount s j
  written := armedCount s j
  published := s.phase ⟨.full, j⟩
  released := s.phase ⟨.empty, j⟩
  acquired := fun _ => acquired s j
  returned := fun _ => s.phase ⟨.empty, j⟩ + 1 - s.pending ⟨.empty, j⟩

/-- Ticket inventory of the FULL phase a load trip is filling: unissued copies, copies in
flight, the arm flag and the signed byte counter, in the existing transaction model. -/
def Filling (s : State d) (m : Nat) (t : PTurn d) : Prop :=
  ∃ armed todo live, FullTransactions.Phase t.size (List.range t.copies.length) t.armBytes armed
      (s.tx ⟨.full, (cur d m).stage⟩) todo live ∧
    (armed = true ↔ s.armed m) ∧
    (∀ q, q < t.copies.length → ¬ s.copied m q → q ∈ todo) ∧
    (∀ q, q < t.copies.length → s.copied m q → s.landed m q = false → q ∈ live)

structure Inv (laws : Laws) (p : Program d) (s : State d) : Prop where
  entered : ∀ m, s.began m → ∃ t, p.prod m = some t
  bound : ∀ t, p.prod s.pturn = some t → s.pstep ≤ t.copies.length + 2
  ticket : ∀ j, s.pending ⟨.empty, j⟩ ≤ 1
  returned : ∀ j, s.phase ⟨.empty, j⟩ + 1 ≤ acquired s j + s.pending ⟨.empty, j⟩
  granted : ∀ j, acquired s j ≤ s.phase ⟨.full, j⟩
  published : ∀ j, s.phase ⟨.full, j⟩ ≤ armedCount s j
  oneLap : ∀ j, taken s j ≤ s.phase ⟨.empty, j⟩ + 1
  armedBar : ∀ j, s.phase ⟨.full, j⟩ < armedCount s j → s.pending ⟨.full, j⟩ = 0
  unarmedBar : ∀ j, armedCount s j ≤ s.phase ⟨.full, j⟩ → s.pending ⟨.full, j⟩ = 1
  arrivals : ∀ n, s.arrived n = true ↔
    (cur d n).lap + s.pending ⟨.empty, (cur d n).stage⟩ < s.phase ⟨.empty, (cur d n).stage⟩ + 1
  filled : ∀ m t, p.prod m = some t → (cur d m).lap < s.phase ⟨.full, (cur d m).stage⟩ →
    ∀ q, q < t.copies.length → s.landed m q = true
  filling : ∀ m t, p.prod m = some t → (cur d m).lap = s.phase ⟨.full, (cur d m).stage⟩ →
    Filling s m t
  landed : ∀ m q, s.landed m q = true → s.copied m q
  lands : laws.lands = true → ∀ m q, s.landed m q = true → s.written m q = true
  reads : laws.reads = true → ∀ n q, s.done n q = true → ∀ x, s.read n q x = true
  tracks : laws.tracks = true → ∀ n, s.arrived n = true → ∀ k ∈ p.tracked n, s.done k.1 k.2 = true

private theorem armed_le_taken (s : State d) (j : Fin d) : armedCount s j ≤ taken s j := by
  unfold armedCount taken seen
  by_cases h : 2 ≤ s.pstep
  · have : 1 ≤ s.pstep := by omega
    simp [h, this]
  · simp [h]

private theorem start {laws : Laws} {p : Program d} (ok : Sound p) : Inv laws p (initial p) := by
  have zero (j : Fin d) : seen 0 false j = 0 := by simp [seen, cur, Cursor.visits]
  constructor <;> intros <;>
    simp_all [initial, State.began, State.armed, State.copied, taken, armedCount, acquired,
      ok.count]
  · rename_i m t ht hl
    exact ⟨false, _, [], .init, by simp [State.armed], fun q hq _ => by simpa using hq,
      by simp [State.copied]⟩

/-! ### Preservation, one physical event at a time -/

private theorem mark_true {f : Nat → Nat → Bool} {m q i k : Nat} (h : f i k = true) :
    mark f m q i k = true := by unfold mark; split <;> simp_all

private theorem mark_iff {f : Nat → Nat → Bool} {m q i k : Nat} :
    mark f m q i k = true ↔ (i = m ∧ k = q) ∨ f i k = true := by unfold mark; split <;> simp_all

omit [NeZero d] in
private theorem upd_full {α : Type} (f : BarId d → α) (j k : Fin d) (v : α) :
    upd f ⟨.full, j⟩ v ⟨.full, k⟩ = if k = j then v else f ⟨.full, k⟩ := by simp [upd]

omit [NeZero d] in
private theorem upd_empty {α : Type} (f : BarId d → α) (j k : Fin d) (v : α) :
    upd f ⟨.empty, j⟩ v ⟨.empty, k⟩ = if k = j then v else f ⟨.empty, k⟩ := by simp [upd]

private theorem Filling.congr {s s' : State d} {m : Nat} {t : PTurn d} (h : Filling s m t)
    (tx : s'.tx ⟨.full, (cur d m).stage⟩ = s.tx ⟨.full, (cur d m).stage⟩)
    (armed : s'.armed m ↔ s.armed m)
    (copied : ∀ q, q < t.copies.length → (s'.copied m q ↔ s.copied m q))
    (landed : ∀ q, s'.landed m q = false → s.landed m q = false) : Filling s' m t := by
  obtain ⟨a, todo, live, ph, ha, ht, hv⟩ := h
  refine ⟨a, todo, live, by rw [tx]; exact ph, ha.trans armed.symm, ?_, ?_⟩
  · exact fun q hq hc => ht q hq (fun c => hc ((copied q hq).mpr c))
  · exact fun q hq hc hl => hv q hq ((copied q hq).mp hc) (landed q hl)

variable {laws : Laws} {p : Program d} {s : State d}

/-- Everything between the two barriers of one stage, from the window alone. -/
private theorem squeeze (inv : Inv laws p s) (j : Fin d) :
    acquired s j ≤ s.phase ⟨.full, j⟩ ∧ s.phase ⟨.full, j⟩ ≤ armedCount s j ∧
    armedCount s j ≤ taken s j ∧ taken s j ≤ s.phase ⟨.empty, j⟩ + 1 ∧
    s.phase ⟨.empty, j⟩ + 1 ≤ acquired s j + s.pending ⟨.empty, j⟩ ∧ s.pending ⟨.empty, j⟩ ≤ 1 :=
  ⟨inv.granted j, inv.published j, armed_le_taken s j, inv.oneLap j, inv.returned j, inv.ticket j⟩

private theorem began_lap (inv : Inv laws p s) {m : Nat} (h : s.began m) :
    (cur d m).lap ≤ s.phase ⟨.full, (cur d m).stage⟩ := by
  have a : (cur d m).lap < taken s (cur d m).stage :=
    lap_lt_seen.mpr (by unfold State.began at h; simpa using h)
  have := squeeze inv (cur d m).stage; omega

private theorem armed_of (h : (cur d m).lap < armedCount s (cur d m).stage) : s.armed m := by
  have := lap_lt_seen.mp h; unfold State.armed; simpa using this

private theorem size_pos (ok : Sound p) {m : Nat} {t : PTurn d} (hm : p.prod m = some t) (q : Nat) :
    0 < t.size q := by
  unfold PTurn.size
  cases h : t.copies[q]? with
  | none => simp
  | some c => simpa using ((ok.prod m t hm).2.2.2.2 c (List.mem_of_getElem? h)).2.2

private theorem keepWrite (inv : Inv laws p s) (m q : Nat) :
    Inv laws p (advance p s (.write m q)) :=
  { inv with lands := fun on i k h => mark_true (inv.lands on i k h) }

private theorem keepRead (inv : Inv laws p s) (n q : Nat) (x : Operand) :
    Inv laws p (advance p s (.read n q x)) :=
  { inv with
    reads := fun on i k h y => by
      have old := inv.reads on i k h y
      show (if i = n ∧ k = q ∧ y = x then true else s.read i k y) = true
      split <;> simp_all }

private theorem keepFinish (inv : Inv laws p s) {n q : Nat} (h : enabled laws p s (.finish n q)) :
    Inv laws p (advance p s (.finish n q)) :=
  { inv with
    reads := fun on i k hd y => by
      rcases mark_iff.mp hd with ⟨rfl, rfl⟩ | old
      · obtain ⟨_, -, _, -, -, -, both⟩ := h
        cases y
        · exact (both on).1
        · exact (both on).2
      · exact inv.reads on i k old y
    tracks := fun on i hi k hk => mark_true (inv.tracks on i hi k hk) }

private theorem keepFlipEmpty (ok : Sound p) (inv : Inv laws p s) (j : Fin d)
    (hp : s.pending ⟨.empty, j⟩ = 0) : Inv laws p (advance p s (.flip ⟨.empty, j⟩)) := by
  have sq := squeeze inv j
  refine { inv with ticket := ?_, returned := ?_, oneLap := ?_, arrivals := ?_ }
  · intro k; show upd s.pending ⟨.empty, j⟩ (p.count _) ⟨.empty, k⟩ ≤ 1
    rw [upd_empty, ok.count]; split
    · omega
    · exact inv.ticket k
  · intro k
    show upd s.phase ⟨.empty, j⟩ _ ⟨.empty, k⟩ + 1 ≤
      acquired s k + upd s.pending ⟨.empty, j⟩ (p.count _) ⟨.empty, k⟩
    rw [upd_empty, upd_empty, ok.count]; split
    · subst k; omega
    · exact inv.returned k
  · intro k; show taken s k ≤ upd s.phase ⟨.empty, j⟩ _ ⟨.empty, k⟩ + 1
    rw [upd_empty]; split
    · subst k; omega
    · exact inv.oneLap k
  · intro n
    show s.arrived n = true ↔ (cur d n).lap + upd s.pending ⟨.empty, j⟩ (p.count _) ⟨.empty, _⟩ <
      upd s.phase ⟨.empty, j⟩ _ ⟨.empty, _⟩ + 1
    rw [upd_empty, upd_empty, ok.count, inv.arrivals n]; split
    · rename_i e; rw [e, hp]; omega
    · exact Iff.rfl

private theorem keepFlipFull (ok : Sound p) (inv : Inv laws p s) (j : Fin d)
    (hp : s.pending ⟨.full, j⟩ = 0) (htx : s.tx ⟨.full, j⟩ = 0) :
    Inv laws p (advance p s (.flip ⟨.full, j⟩)) := by
  have sq := squeeze inv j
  have lt : s.phase ⟨.full, j⟩ < armedCount s j := by
    apply Nat.lt_of_not_le; intro le; have := inv.unarmedBar j le; omega
  refine { inv with granted := ?_, published := ?_, armedBar := ?_, unarmedBar := ?_,
                    filled := ?_, filling := ?_ }
  · intro k; show acquired s k ≤ upd s.phase ⟨.full, j⟩ _ ⟨.full, k⟩
    rw [upd_full]; split
    · subst k; omega
    · exact inv.granted k
  · intro k; show upd s.phase ⟨.full, j⟩ _ ⟨.full, k⟩ ≤ armedCount s k
    rw [upd_full]; split
    · subst k; omega
    · exact inv.published k
  · intro k
    show upd s.phase ⟨.full, j⟩ _ ⟨.full, k⟩ < armedCount s k →
      upd s.pending ⟨.full, j⟩ _ ⟨.full, k⟩ = 0
    rw [upd_full, upd_full]; split
    · subst k; omega
    · exact inv.armedBar k
  · intro k
    show armedCount s k ≤ upd s.phase ⟨.full, j⟩ _ ⟨.full, k⟩ →
      upd s.pending ⟨.full, j⟩ (p.count _) ⟨.full, k⟩ = 1
    rw [upd_full, upd_full, ok.count]; split
    · exact fun _ => rfl
    · exact inv.unarmedBar k
  · intro m t hm
    show (cur d m).lap < upd s.phase ⟨.full, j⟩ _ ⟨.full, _⟩ → _
    rw [upd_full]; split
    · rename_i e; intro hl q hq
      by_cases old : (cur d m).lap < s.phase ⟨.full, (cur d m).stage⟩
      · exact inv.filled m t hm old q hq
      · have eq : (cur d m).lap = s.phase ⟨.full, (cur d m).stage⟩ := by rw [e] at old ⊢; omega
        obtain ⟨armed, todo, live, ph, ha, ht, hv⟩ := inv.filling m t hm eq
        have on : armed = true := ha.mpr (armed_of (by rw [e]; omega))
        have ready := (FullTransactions.ready_iff ph (size_pos ok hm) (ok.prod m t hm).2.2.2.1).mp
          ⟨on, by rw [e]; exact htx⟩
        by_cases c : s.copied m q
        · cases l : s.landed m q with
          | true => exact l
          | false => have := hv q hq c l; rw [ready.2.2] at this; cases this
        · have := ht q hq c; rw [ready.2.1] at this; cases this
    · exact inv.filled m t hm
  · intro m t hm
    show (cur d m).lap = upd s.phase ⟨.full, j⟩ _ ⟨.full, _⟩ → _
    rw [upd_full]; split
    · rename_i e; intro hl
      have fresh : ¬ s.began m := fun b => by have := began_lap inv b; rw [e] at this; omega
      have zero : (advance p s (.flip ⟨.full, j⟩)).tx ⟨.full, (cur d m).stage⟩ = 0 := by
        show upd s.tx ⟨.full, j⟩ _ ⟨.full, _⟩ = 0
        rw [upd_full, if_pos e]
      refine ⟨false, List.range t.copies.length, [], by rw [zero]; exact .init, ?_, ?_, ?_⟩
      · constructor
        · intro h; cases h
        · intro a; have a' : s.armed m := a
          exact (fresh (by unfold State.armed at a'; unfold State.began; omega)).elim
      · exact fun q hq _ => List.mem_range.mpr hq
      · intro q _ c; have c' : s.copied m q := c
        exact (fresh (by unfold State.copied at c'; unfold State.began; omega)).elim
    · rename_i e; intro hl
      exact (inv.filling m t hm hl).congr
        (by show upd s.tx ⟨.full, j⟩ _ ⟨.full, _⟩ = _; rw [upd_full, if_neg e])
        Iff.rfl (fun _ _ => Iff.rfl) (fun _ h => h)

local macro "pc" : tactic => `(tactic| (
  try dsimp only [State.began, State.armed, State.copied, State.issued, State.committed] at *
  omega))

private theorem keepArrive (ok : Sound p) (inv : Inv laws p s) {n : Nat}
    (h : enabled laws p s (.arrive n)) : Inv laws p (advance p s (.arrive n)) := by
  obtain ⟨t, hn, hc, ha, htr⟩ := h
  have fit := ok.cons n t hn
  have sq := squeeze inv (cur d n).stage
  have aq : (cur d n).lap < acquired s (cur d n).stage :=
    lap_lt_seen.mpr (by unfold State.committed at hc; simp only [decide_eq_true_eq]; omega)
  have off : ¬ ((cur d n).lap + s.pending ⟨.empty, (cur d n).stage⟩ <
      s.phase ⟨.empty, (cur d n).stage⟩ + 1) := fun x => by
    have := (inv.arrivals n).mpr x; rw [ha] at this; cases this
  have one : s.pending ⟨.empty, (cur d n).stage⟩ = 1 := by omega
  have lap : (cur d n).lap = s.phase ⟨.empty, (cur d n).stage⟩ := by omega
  have e : advance p s (.arrive n) = {s with
      arrived := fun i => if i = n then true else s.arrived i
      pending := upd s.pending ⟨.empty, (cur d n).stage⟩
        (s.pending ⟨.empty, (cur d n).stage⟩ - 1)} := by
    simp [advance, hn, fit.2.2.1]
  rw [e]
  refine { inv with ticket := ?_, returned := ?_, arrivals := ?_, tracks := ?_ }
  · intro k; show upd s.pending ⟨.empty, _⟩ _ ⟨.empty, k⟩ ≤ 1
    rw [upd_empty]; split
    · omega
    · exact inv.ticket k
  · intro k; show s.phase ⟨.empty, k⟩ + 1 ≤ acquired s k + upd s.pending ⟨.empty, _⟩ _ ⟨.empty, k⟩
    rw [upd_empty]; split
    · subst k; omega
    · exact inv.returned k
  · intro i
    show (if i = n then true else s.arrived i) = true ↔
      (cur d i).lap + upd s.pending ⟨.empty, _⟩ _ ⟨.empty, _⟩ <
        s.phase ⟨.empty, (cur d i).stage⟩ + 1
    rw [upd_empty]
    by_cases hi : i = n
    · subst hi; rw [if_pos rfl, if_pos rfl]; constructor
      · intro _; omega
      · intro _; rfl
    · rw [if_neg hi, inv.arrivals i]; split
      · rename_i same
        have ne : (cur d i).lap ≠ (cur d n).lap := fun l => hi (trip_unique same l)
        rw [same]; omega
      · exact Iff.rfl
  · intro on i hi k hk
    by_cases x : i = n
    · subst x; exact htr on k hk
    · exact inv.tracks on i (by simpa [x] using hi) k hk

private theorem keepLand (ok : Sound p) (inv : Inv laws p s) {m q : Nat}
    (h : enabled laws p s (.land m q)) : Inv laws p (advance p s (.land m q)) := by
  obtain ⟨t, hm, c, hc, hcop, hl, hw⟩ := h
  have fit := ok.prod m t hm
  have hq : q < t.copies.length := (List.getElem?_eq_some_iff.mp hc).1
  have bar : c.bar = ⟨.full, (cur d m).stage⟩ := (fit.2.2.2.2 c (List.mem_of_getElem? hc)).2.1
  have size : t.size q = c.bytes := by simp [PTurn.size, hc]
  have here : (cur d m).lap = s.phase ⟨.full, (cur d m).stage⟩ := by
    have up := began_lap inv (m := m) (by pc)
    rcases Nat.lt_or_eq_of_le up with lt | eq
    · have := inv.filled m t hm lt q hq; rw [hl] at this; cases this
    · exact eq
  have e : advance p s (.land m q) = {s with
      landed := mark s.landed m q
      tx := upd s.tx ⟨.full, (cur d m).stage⟩ (s.tx ⟨.full, (cur d m).stage⟩ - c.bytes)} := by
    simp [advance, hm, hc, bar]
  rw [e]
  refine { inv with filled := ?_, filling := ?_, landed := ?_, lands := ?_ }
  · exact fun i u hi lt k hk => mark_true (inv.filled i u hi lt k hk)
  · intro i u hi hl'
    by_cases same : i = m
    · subst same
      obtain rfl : t = u := Option.some.inj (hm.symm.trans hi)
      obtain ⟨a, todo, live, ph, ha, ht, hv⟩ := inv.filling i t hi hl'
      have qin := hv q hq hcop hl
      refine ⟨a, todo, live.erase q, ?_, ha, ht, ?_⟩
      · show FullTransactions.Phase _ _ _ a (upd s.tx _ _ ⟨.full, _⟩) _ _
        rw [upd_full, if_pos rfl, ← size]
        exact ph.complete (List.perm_cons_erase qin)
      · intro k hk ck lk
        have ne : k ≠ q := fun x => by subst x; simp [mark] at lk
        exact (List.mem_erase_of_ne ne).mpr (hv k hk ck (by simpa [mark, ne] using lk))
    · have other : (cur d i).stage ≠ (cur d m).stage := fun st =>
        same (trip_unique st (by rw [hl', here, st]))
      exact (inv.filling i u hi hl').congr
        (by show upd s.tx _ _ ⟨.full, _⟩ = _; rw [upd_full, if_neg other])
        Iff.rfl (fun _ _ => Iff.rfl) (fun k lk => by simpa [mark, same] using lk)
  · intro i k hk
    rcases mark_iff.mp hk with ⟨rfl, rfl⟩ | old
    · exact hcop
    · exact inv.landed i k old
  · intro on i k hk
    rcases mark_iff.mp hk with ⟨rfl, rfl⟩ | old
    · exact hw on
    · exact inv.lands on i k old

private theorem keepConsumer (ok : Sound p) (inv : Inv laws p s) (h : enabled laws p s .consumer) :
    Inv laws p (advance p s .consumer) := by
  obtain ⟨t, hN, hw⟩ := h
  have fit := ok.cons _ t hN
  by_cases loop : s.cstep = t.mmas.length + 2
  · have e : advance p s .consumer = {s with cturn := s.cturn + 1, cstep := 0} := by
      simp [advance, hN, loop]
    have same (k : Fin d) :
        acquired {s with cturn := s.cturn + 1, cstep := 0} k = acquired s k := by
      simp [acquired, loop, seen_next]
    rw [e]
    exact { inv with
      returned := fun k => by rw [same]; exact inv.returned k
      granted := fun k => by rw [same]; exact inv.granted k }
  · by_cases w : s.cstep = 0
    · have e : advance p s .consumer = {s with cstep := 1} := by simp [advance, hN, w]
      have now (k : Fin d) : acquired {s with cstep := 1} k = seen s.cturn true k := by
        simp [acquired]
      have was (k : Fin d) : acquired s k = seen s.cturn false k := by simp [acquired, w]
      have sq := squeeze inv (cur d s.cturn).stage
      have bit := hw w
      rw [fit.1, fit.2.1] at bit
      rw [was, seen_false, visits_self] at sq
      rw [e]
      refine { inv with returned := ?_, granted := ?_ }
      · intro k; have old := inv.returned k; rw [was] at old; dsimp only; rw [now]
        have := (seen_le s.cturn true k).1; omega
      · intro k; have old := inv.granted k; rw [was, seen_false] at old
        dsimp only; rw [now, seen_true]; split
        · subst k; rw [visits_self]; omega
        · omega
    · have e : advance p s .consumer = {s with cstep := s.cstep + 1} := by simp [advance, hN, loop]
      have same (k : Fin d) : acquired {s with cstep := s.cstep + 1} k = acquired s k := by
        have : 1 ≤ s.cstep := by omega
        simp [acquired, this]
      rw [e]
      exact { inv with
        returned := fun k => by rw [same]; exact inv.returned k
        granted := fun k => by rw [same]; exact inv.granted k }

private theorem keepProducer (ok : Sound p) (inv : Inv laws p s) (h : enabled laws p s .producer) :
    Inv laws p (advance p s .producer) := by
  obtain ⟨t, hT, hw⟩ := h
  have fit := ok.prod _ t hT
  have bd := inv.bound t hT
  have sq := squeeze inv (cur d s.pturn).stage
  by_cases loop : s.pstep = t.copies.length + 2
  · have e : advance p s .producer = {s with pturn := s.pturn + 1, pstep := 0} := by
      simp [advance, hT, loop]
    have sameT (k : Fin d) : taken {s with pturn := s.pturn + 1, pstep := 0} k = taken s k := by
      simp [taken, loop, seen_next]
    have sameA (k : Fin d) :
        armedCount {s with pturn := s.pturn + 1, pstep := 0} k = armedCount s k := by
      simp [armedCount, loop, seen_next]
    rw [e]
    refine { inv with entered := ?_, bound := ?_, published := ?_, oneLap := ?_, armedBar := ?_,
                      unarmedBar := ?_, filling := ?_, landed := ?_ }
    · intro m b
      by_cases x : m = s.pturn
      · subst x; exact ⟨t, hT⟩
      · exact inv.entered m (by pc)
    · intro u _; exact Nat.zero_le _
    · intro k; rw [sameA]; exact inv.published k
    · intro k; rw [sameT]; exact inv.oneLap k
    · intro k; rw [sameA]; exact inv.armedBar k
    · intro k; rw [sameA]; exact inv.unarmedBar k
    · intro m u hm hl
      refine (inv.filling m u hm hl).congr rfl (by pc) (fun q hq => ?_) (fun _ l => l)
      by_cases x : m = s.pturn
      · subst x; obtain rfl : t = u := Option.some.inj (hT.symm.trans hm); pc
      · pc
    · intro m q l; have := inv.landed m q l; pc
  · by_cases w : s.pstep = 0
    · have e : advance p s .producer = {s with pstep := 1} := by simp [advance, hT, w]
      have nowT (k : Fin d) : taken {s with pstep := 1} k = seen s.pturn true k := by simp [taken]
      have wasT (k : Fin d) : taken s k = seen s.pturn false k := by simp [taken, w]
      have sameA (k : Fin d) : armedCount {s with pstep := 1} k = armedCount s k := by
        simp [armedCount, w]
      have bit := hw w
      rw [fit.1, fit.2.1] at bit
      rw [wasT, seen_false, visits_self] at sq
      rw [e]
      refine { inv with entered := ?_, bound := ?_, published := ?_, oneLap := ?_, armedBar := ?_,
                        unarmedBar := ?_, filling := ?_, landed := ?_ }
      · intro m b
        by_cases x : m = s.pturn
        · subst x; exact ⟨t, hT⟩
        · exact inv.entered m (by pc)
      · intro u _; show 1 ≤ _; omega
      · intro k; rw [sameA]; exact inv.published k
      · intro k; have old := inv.oneLap k; rw [wasT, seen_false] at old
        dsimp only; rw [nowT, seen_true]; split
        · subst k; rw [visits_self]; omega
        · omega
      · intro k; rw [sameA]; exact inv.armedBar k
      · intro k; rw [sameA]; exact inv.unarmedBar k
      · intro m u hm hl
        exact (inv.filling m u hm hl).congr rfl (by pc) (fun q hq => by pc) (fun _ l => l)
      · intro m q l; have := inv.landed m q l; pc
    · by_cases a : s.pstep = 1
      · have ne : ¬ (1 = t.copies.length + 2) := by omega
        have e : advance p s .producer = {s with
            pstep := 2
            pending := upd s.pending ⟨.full, (cur d s.pturn).stage⟩
              (s.pending ⟨.full, (cur d s.pturn).stage⟩ - 1)
            tx := upd s.tx ⟨.full, (cur d s.pturn).stage⟩
              (s.tx ⟨.full, (cur d s.pturn).stage⟩ + t.armBytes)} := by
          simp [advance, hT, a, ne, fit.2.2.1]
        have sameT (k : Fin d) : taken {s with pstep := 2} k = taken s k := by simp [taken, a]
        have nowA (k : Fin d) : armedCount {s with pstep := 2} k = seen s.pturn true k := by
          simp [armedCount]
        have wasA (k : Fin d) : armedCount s k = seen s.pturn false k := by simp [armedCount, a]
        have wasT (k : Fin d) : taken s k = seen s.pturn true k := by simp [taken, a]
        rw [wasA, wasT, seen_false, seen_true, visits_self, if_pos rfl] at sq
        have here : (cur d s.pturn).lap = s.phase ⟨.full, (cur d s.pturn).stage⟩ := by omega
        rw [e]
        refine { inv with entered := ?_, bound := ?_, published := ?_, oneLap := ?_, armedBar := ?_,
                          unarmedBar := ?_, filling := ?_, landed := ?_ }
        · intro m b
          by_cases x : m = s.pturn
          · subst x; exact ⟨t, hT⟩
          · exact inv.entered m (by pc)
        · intro u _; show 2 ≤ _; omega
        · intro k; have old := inv.published k; rw [wasA] at old
          show s.phase ⟨.full, k⟩ ≤ armedCount {s with pstep := 2} k; rw [nowA]
          have := (seen_le s.pturn true k).1; omega
        · intro k; show taken {s with pstep := 2} k ≤ _; rw [sameT]; exact inv.oneLap k
        · intro k
          show s.phase ⟨.full, k⟩ < armedCount {s with pstep := 2} k →
            upd s.pending ⟨.full, _⟩ _ ⟨.full, k⟩ = 0
          rw [upd_full, nowA, seen_true]; split
          · subst k; intro _
            have := inv.unarmedBar (cur d s.pturn).stage
              (by rw [wasA, seen_false, visits_self]; omega)
            omega
          · have old := inv.armedBar k; rw [wasA, seen_false] at old; simpa using old
        · intro k
          show armedCount {s with pstep := 2} k ≤ s.phase ⟨.full, k⟩ →
            upd s.pending ⟨.full, _⟩ _ ⟨.full, k⟩ = 1
          rw [upd_full, nowA, seen_true]; split
          · subst k; rw [visits_self]; intro le; omega
          · have old := inv.unarmedBar k; rw [wasA, seen_false] at old; simpa using old
        · intro m u hm hl
          by_cases x : m = s.pturn
          · subst x
            obtain rfl : t = u := Option.some.inj (hT.symm.trans hm)
            obtain ⟨arm, todo, live, ph, ha, ht, hv⟩ := inv.filling _ t hT hl
            have off : arm = false := by
              cases arm with
              | false => rfl
              | true => have := ha.mp rfl; pc
            subst off
            refine ⟨true, todo, live, ?_, ?_, ?_, ?_⟩
            · show FullTransactions.Phase _ _ _ true (upd s.tx _ _ ⟨.full, _⟩) _ _
              rw [upd_full, if_pos rfl]; exact ph.arm
            · exact ⟨fun _ => by pc, fun _ => rfl⟩
            · intro q hq c; exact ht q hq (fun c' => c (by pc))
            · intro q hq c l; exact hv q hq (by pc) l
          · have other : (cur d m).stage ≠ (cur d s.pturn).stage := fun st =>
              x (trip_unique st (by rw [hl, here, st]))
            exact (inv.filling m u hm hl).congr
              (by show upd s.tx _ _ ⟨.full, _⟩ = _; rw [upd_full, if_neg other])
              (by pc) (fun q hq => by pc) (fun _ l => l)
        · intro m q l; have := inv.landed m q l; pc
      · have e : advance p s .producer = {s with pstep := s.pstep + 1} := by
          simp [advance, hT, loop, a]
        have one : 1 ≤ s.pstep := by omega
        have two : 2 ≤ s.pstep := by omega
        have sameT (k : Fin d) : taken {s with pstep := s.pstep + 1} k = taken s k := by
          simp [taken, one]
        have sameA (k : Fin d) : armedCount {s with pstep := s.pstep + 1} k = armedCount s k := by
          simp [armedCount, one, two]
        rw [e]
        refine { inv with entered := ?_, bound := ?_, published := ?_, oneLap := ?_, armedBar := ?_,
                          unarmedBar := ?_, filling := ?_, landed := ?_ }
        · intro m b
          by_cases x : m = s.pturn
          · subst x; exact ⟨t, hT⟩
          · exact inv.entered m (by pc)
        · intro u hu; obtain rfl : t = u := Option.some.inj (hT.symm.trans hu)
          show s.pstep + 1 ≤ _; omega
        · intro k; rw [sameA]; exact inv.published k
        · intro k; rw [sameT]; exact inv.oneLap k
        · intro k; rw [sameA]; exact inv.armedBar k
        · intro k; rw [sameA]; exact inv.unarmedBar k
        · intro m u hm hl
          by_cases x : m = s.pturn
          · subst x
            obtain rfl : t = u := Option.some.inj (hT.symm.trans hm)
            obtain ⟨arm, todo, live, ph, ha, ht, hv⟩ := inv.filling _ t hT hl
            have kin : s.pstep - 2 ∈ todo := ht _ (by omega) (by pc)
            refine ⟨arm, todo.erase (s.pstep - 2), (s.pstep - 2) :: live,
              ph.issue (List.perm_cons_erase kin), ha.trans (by pc), ?_, ?_⟩
            · intro q hq c
              have ne : q ≠ s.pstep - 2 := fun x => c (by pc)
              exact (List.mem_erase_of_ne ne).mpr (ht q hq (fun c' => c (by pc)))
            · intro q hq c l
              by_cases x : q = s.pstep - 2
              · rw [x]; exact List.mem_cons_self
              · exact List.mem_cons_of_mem _ (hv q hq (by pc) l)
          · exact (inv.filling m u hm hl).congr rfl (by pc) (fun q hq => by pc) (fun _ l => l)
        · intro m q l; have := inv.landed m q l; pc

/-- The invariant holds in every reached state of a checked program, under any choice of the
switchable laws: the control window does not depend on them. -/
private theorem Run.inv {es : List (Event d)} (ok : Sound p) (run : Run laws p es s) :
    Inv laws p s := by
  induction run with
  | init => exact start ok
  | @step _ s e _ h ih =>
    cases e with
    | producer => exact keepProducer ok ih h
    | consumer => exact keepConsumer ok ih h
    | write m q => exact keepWrite ih m q
    | land m q => exact keepLand ok ih h
    | read n q x => exact keepRead ih n q x
    | finish n q => exact keepFinish ih h
    | arrive n => exact keepArrive ok ih h
    | flip b =>
      obtain ⟨side, j⟩ := b
      cases side with
      | full => exact keepFlipFull ok ih j h.1 h.2
      | empty => exact keepFlipEmpty ok ih j h.1

/-! ### What every reached state of a checked program satisfies -/

omit [NeZero d] in
/-- Attachment is computed, not assumed: an issue is tracked by its trip's commit when it
precedes the commit and was initiated by the commit's thread. -/
theorem Program.tracked_own {p : Program d} {n q : Nat} {t : CTurn d} {u : Mma d}
    (hn : p.cons n = some t) (hu : t.mmas[q]? = some u) (thread : u.issuer = t.issuer)
    (earlier : q < t.before) : (n, q) ∈ p.tracked n := by
  have hq : q < t.mmas.length := (List.getElem?_eq_some_iff.mp hu).1
  unfold Program.tracked; simp only [hn]
  refine List.mem_flatMap.mpr ⟨n, List.mem_range.mpr (by omega), ?_⟩
  simp only [hn]
  exact List.mem_map.mpr
    ⟨q, List.mem_filter.mpr ⟨List.mem_range.mpr hq, by simp [earlier, hu, thread]⟩, rfl⟩

/-- **Return.** Let a later load trip `k` use the stage of MMA trip `n`. In every reached
state in which one of its copies may perform its payload effect, the commit of trip `n` has
signalled, every micro-op of that trip has completed and both of its operand reads are over.
The chain is: effect needs issue; the issue follows the trip's true EMPTY wait; that wait names
exactly this release because of the one-lap window; the single-count phase completed on the
arrive-on of trip `n`'s commit; the commit tracks the micro-op because it was issued earlier
by the same thread; completion follows the reads. -/
theorem Sound.returned (ok : Sound p) {es : List (Event d)} (run : Run laws p es s)
    (reads : laws.reads = true) (tracks : laws.tracks = true)
    {n q : Nat} {t : CTurn d} {u : Mma d} (hn : p.cons n = some t) (hu : t.mmas[q]? = some u)
    {k c : Nat} (refill : enabled laws p s (.write k c))
    (stage : (cur d n).stage = (cur d k).stage) (earlier : n < k) :
    s.arrived n = true ∧ s.done n q = true ∧ ∀ x, s.read n q x = true := by
  obtain ⟨_, -, _, -, cop, -⟩ := refill
  have inv := run.inv ok
  have sq := squeeze inv (cur d k).stage
  have entered : (cur d k).lap < taken s (cur d k).stage :=
    lap_lt_seen.mpr (by unfold State.copied at cop; simp only [decide_eq_true_eq]; omega)
  have laps := lap_lt stage earlier
  have arrived : s.arrived n = true := (inv.arrivals n).mpr (by rw [stage]; omega)
  have fit := ok.cons n t hn
  have hq : q < t.mmas.length := (List.getElem?_eq_some_iff.mp hu).1
  have done : s.done n q = true := inv.tracks tracks n arrived (n, q)
    (p.tracked_own hn hu (fit.2.2.2.2 u (List.mem_of_getElem? hu)).1
      (by rw [fit.2.2.2.1]; exact hq))
  exact ⟨arrived, done, inv.reads reads n q done⟩

/-- **Publication.** In every reached state in which a micro-op of MMA trip `n` may read an
operand, the load trip `n` exists, and each copy of it and of every earlier load trip of that
stage has performed its payload effect and its complete_tx. Uses the byte accounting of the
FULL phase, not the order of the log. -/
theorem Sound.published (ok : Sound p) {es : List (Event d)} (run : Run laws p es s)
    (lands : laws.lands = true) {n q : Nat} {x : Operand} (use : enabled laws p s (.read n q x)) :
    (∃ t, p.prod n = some t) ∧
    ∀ k t, p.prod k = some t → (cur d k).stage = (cur d n).stage → k ≤ n →
      ∀ c, c < t.copies.length → s.landed k c = true ∧ s.written k c = true := by
  obtain ⟨_, -, _, -, iss, -⟩ := use
  have inv := run.inv ok
  have sq := squeeze inv (cur d n).stage
  have got : (cur d n).lap < acquired s (cur d n).stage :=
    lap_lt_seen.mpr (by unfold State.issued at iss; simp only [decide_eq_true_eq]; omega)
  have armed : s.armed n := armed_of (by omega)
  refine ⟨inv.entered n (by pc), fun k t hk stage le c hc => ?_⟩
  have laps := lap_le stage le
  have landed := inv.filled k t hk (by rw [stage]; omega) c hc
  exact ⟨landed, inv.lands lands k c landed⟩

/-- The single completion ticket of a stage's EMPTY register. -/
def ticket : JoinCounter.Binding Unit := ⟨[()], by simp, fun _ => by simp⟩

/-- Each stage of a reached state projects into the window of the joined-stage model, under
any choice of the switchable laws. -/
theorem Sound.window (ok : Sound p) {es : List (Event d)} (run : Run laws p es s) (j : Fin d) :
    Fanout.Window (ring s j) := by
  have sq := squeeze (run.inv ok) j
  constructor <;> simp only [ring] <;> intros <;> omega

/-- The physical EMPTY arrival count is the pending count of that model's one ticket. -/
theorem Sound.register (ok : Sound p) {es : List (Event d)} (run : Run laws p es s) (j : Fin d) :
    s.pending ⟨.empty, j⟩ = JoinCounter.pending ticket (ring s j) := by
  have sq := squeeze (run.inv ok) j
  show _ = (([()] : List Unit).filter fun r =>
    decide ((ring s j).returned r ≤ (ring s j).released)).length
  simp only [ring, List.filter]
  split <;> rename_i h <;> simp only [decide_eq_true_eq, decide_eq_false_iff_not] at h <;>
    simp only [List.length_cons, List.length_nil] <;> omega

/-! ### Chronological form -/

omit [NeZero d] in
private theorem advance_read {p : Program d} {s : State d} {e : Event d} {n q : Nat} {x : Operand}
    (h : (advance p s e).read n q x = true) : s.read n q x = true ∨ e = .read n q x := by
  cases e <;> simp only [advance] at h <;> (repeat' split at h) <;> simp_all

omit [NeZero d] in
/-- A read flag is set only by that read's own event. -/
theorem Run.logged {es : List (Event d)} (run : Run laws p es s) {n q : Nat} {x : Operand}
    (h : s.read n q x = true) : .read n q x ∈ es := by
  induction run with
  | init => cases h
  | step _ _ ih =>
    rcases advance_read h with old | rfl
    · exact List.mem_append_left _ (ih old)
    · simp

omit [NeZero d] in
/-- Every event of a log was enabled in the state its prefix reaches. -/
theorem Run.cut {es : List (Event d)} (run : Run laws p es s) {pre post : List (Event d)}
    {e : Event d} (eq : es = pre ++ e :: post) :
    ∃ s₀, Run laws p pre s₀ ∧ enabled laws p s₀ e := by
  induction run generalizing post with
  | init => cases pre <;> cases eq
  | @step es' s₁ e' prior h ih =>
    rcases List.eq_nil_or_concat post with rfl | ⟨init, last, rfl⟩
    · obtain ⟨rfl, x⟩ := List.append_inj' eq rfl
      cases x; exact ⟨s₁, prior, h⟩
    · have eq' : es' ++ [e'] = (pre ++ e :: init) ++ [last] := by simpa using eq
      exact ih (List.append_inj' eq' rfl).1

/-- The same statement about logs: in every admitted log, the last operand reads of the old
micro-op are earlier entries than the payload effect of a later same-stage copy. -/
theorem Sound.readPrecedesOverwrite (ok : Sound p) {es : List (Event d)} (run : Run laws p es s)
    (reads : laws.reads = true) (tracks : laws.tracks = true)
    {n q : Nat} {t : CTurn d} {u : Mma d} (hn : p.cons n = some t) (hu : t.mmas[q]? = some u)
    {k c : Nat} (stage : (cur d n).stage = (cur d k).stage) (earlier : n < k)
    {pre post : List (Event d)} (eq : es = pre ++ .write k c :: post) (x : Operand) :
    .read n q x ∈ pre := by
  obtain ⟨s₀, before, refill⟩ := run.cut eq
  exact before.logged ((ok.returned before reads tracks hn hu refill stage earlier).2.2 x)

end Ring

/-! ### Public manifest: physical words and bytes as extracted, and its check -/

/-- Chronological event of the MMA warp after a true FULL wait. Offsets are bytes from the
CTA's shared base; `a` and `b` are the start bytes of the two shared-memory descriptors. -/
inductive ConsumerEvent where
  | mma (issuer a b : Nat)
  | commit (issuer word : Nat)
  deriving DecidableEq, Repr

structure ConsumerTurn where
  word : Nat
  parity : Nat
  events : List ConsumerEvent
  deriving DecidableEq, Repr

structure CopyIssue where
  operand : Operand
  dest : Nat
  word : Nat
  deriving DecidableEq, Repr

structure ProducerTurn where
  word : Nat
  parity : Nat
  armWord : Nat
  armBytes : Nat
  copies : List CopyIssue
  deriving DecidableEq, Repr

/-- One launch of a depth-`d` ring: stage `j` has its FULL word at `full + 8 * j`, its EMPTY word
at `empty + 8 * j` and its operand slabs at the two layouts. One list entry per loop trip. -/
structure Manifest (d : Nat) where
  full : Nat
  empty : Nat
  fullCount : Nat
  emptyCount : Nat
  a : StageLayout
  b : StageLayout
  producer : List ProducerTurn
  consumer : List ConsumerTurn

/-- Two half-open byte ranges `[lo, lo + len)` do not meet. -/
def apart (lo len lo' len' : Nat) : Prop := lo + len ≤ lo' ∨ lo' + len' ≤ lo

instance (l : StageLayout) (j byte : Nat) : Decidable (l.contains j byte) := by
  unfold StageLayout.contains; infer_instance

instance (lo len lo' len' : Nat) : Decidable (apart lo len lo' len') := by
  unfold apart; infer_instance

def Manifest.layout (m : Manifest d) : Operand → StageLayout | .a => m.a | .b => m.b

/-- The ring barrier at a byte offset, if any. -/
def Manifest.bar? (m : Manifest d) (w : Nat) : Option (BarId d) :=
  if h : m.full ≤ w ∧ (w - m.full) % 8 = 0 ∧ (w - m.full) / 8 < d then
    some ⟨.full, ⟨(w - m.full) / 8, h.2.2⟩⟩
  else if h : m.empty ≤ w ∧ (w - m.empty) % 8 = 0 ∧ (w - m.empty) / 8 < d then
    some ⟨.empty, ⟨(w - m.empty) / 8, h.2.2⟩⟩
  else none

/-- The stage whose slab contains a byte, if any. -/
def slab? (l : StageLayout) (d byte : Nat) : Option (Fin d) :=
  if h : (byte - l.base) / l.stride < d ∧ l.contains ((byte - l.base) / l.stride) byte then
    some ⟨(byte - l.base) / l.stride, h.1⟩
  else none

theorem slab?_contains {l : StageLayout} {d byte : Nat} {j : Fin d} (h : slab? l d byte = some j) :
    l.contains j.val byte := by
  unfold slab? at h; split at h
  · rename_i ok; cases h; exact ok.2
  · cases h

def all? {α β : Type} (f : α → Option β) : List α → Option (List β)
  | [] => some []
  | x :: xs => match f x, all? f xs with
    | some y, some ys => some (y :: ys)
    | _, _ => none

def Manifest.copy? (m : Manifest d) (c : CopyIssue) : Option (Copy d) :=
  match slab? (m.layout c.operand) d c.dest, m.bar? c.word with
  | some slab, some bar => some ⟨c.operand, slab, bar, (m.layout c.operand).width⟩
  | _, _ => none

def Manifest.producer? (m : Manifest d) (t : ProducerTurn) : Option (PTurn d) :=
  match m.bar? t.word, m.bar? t.armWord, all? m.copy? t.copies with
  | some wait, some arm, some copies => some ⟨wait, t.parity, arm, t.armBytes, copies⟩
  | _, _, _ => none

def ConsumerEvent.isMma : ConsumerEvent → Bool | .mma .. => true | .commit .. => false

def Manifest.mma? (m : Manifest d) : ConsumerEvent → Option (Mma d)
  | .mma issuer a b => match slab? m.a d a, slab? m.b d b with
    | some ja, some jb => some ⟨issuer, ja, jb⟩
    | _, _ => none
  | .commit .. => none

/-- A trip decodes when it has exactly one commit; the number of issues listed before that
commit is kept, so a commit that is not last still runs in the machine. -/
def Manifest.consumer? (m : Manifest d) (t : ConsumerTurn) : Option (CTurn d) :=
  match t.events.filter (!·.isMma) with
  | [.commit issuer word] =>
    match m.bar? t.word, m.bar? word, all? m.mma? (t.events.filter (·.isMma)) with
    | some wait, some commit, some mmas =>
      some ⟨wait, t.parity, mmas, (t.events.takeWhile (·.isMma)).length, issuer, commit⟩
    | _, _, _ => none
  | _ => none

/-- The machine program a manifest denotes. Decoding only resolves words and bytes to ring
objects; it does not repair anything. A trip that does not decode ends its warp's program. -/
def Manifest.program (m : Manifest d) : Program d where
  count := fun b => match b.side with | .full => m.fullCount | .empty => m.emptyCount
  prod := fun n => m.producer[n]?.bind m.producer?
  cons := fun n => m.consumer[n]?.bind m.consumer?

/-- Launch-independent facts: one arrival per phase on either side, slabs no wider than their
stride, 8-byte aligned barrier words, and the four regions (A slabs, B slabs, FULL words,
EMPTY words) pairwise disjoint. -/
def Manifest.frame (m : Manifest d) : Bool := decide (
  m.fullCount = 1 ∧ m.emptyCount = 1 ∧
  0 < m.a.width ∧ m.a.width ≤ m.a.stride ∧ 0 < m.b.width ∧ m.b.width ≤ m.b.stride ∧
  apart m.a.base (d * m.a.stride) m.b.base (d * m.b.stride) ∧
  apart m.full (8 * d) m.empty (8 * d) ∧ m.full % 8 = 0 ∧ m.empty % 8 = 0 ∧
  apart m.full (8 * d) m.a.base (d * m.a.stride) ∧ apart m.full (8 * d) m.b.base (d * m.b.stride) ∧
  apart m.empty (8 * d) m.a.base (d * m.a.stride) ∧ apart m.empty (8 * d) m.b.base (d * m.b.stride))

section Check
variable {d : Nat} [NeZero d]

/-- A load trip at cursor `c`: fits the cursor, copies A and B once each, each to the first
byte of its slab. -/
def Manifest.fitsP (m : Manifest d) (c : Cursor d) (t : ProducerTurn) : Bool :=
  match m.producer? t with
  | none => false
  | some pt => decide (pt.Fits c) && (t.copies.map (·.operand) == [.a, .b] ||
        t.copies.map (·.operand) == [.b, .a]) &&
      t.copies.all fun x =>
        x.dest == (m.layout x.operand).base + c.stage.val * (m.layout x.operand).stride

/-- An MMA trip at cursor `c`: fits the cursor, which includes the commit being last and
executed by the thread of every issue. -/
def Manifest.fitsC (m : Manifest d) (c : Cursor d) (t : ConsumerTurn) : Bool :=
  match m.consumer? t with
  | none => false
  | some ct => decide (ct.Fits c)

def Manifest.checkP (m : Manifest d) : Cursor d → List ProducerTurn → Bool
  | _, [] => true
  | c, t :: ts => m.fitsP c t && m.checkP c.next ts

def Manifest.checkC (m : Manifest d) : Cursor d → List ConsumerTurn → Bool
  | _, [] => true
  | c, t :: ts => m.fitsC c t && m.checkC c.next ts

/-- Kernel-reducible. Both warps are walked with the ring cursor from trip zero. -/
def check (m : Manifest d) : Bool :=
  m.frame && m.checkP (cur d 0) m.producer && m.checkC (cur d 0) m.consumer

/-- MMA trips whose commit precedes one of their own issues, for a specific refusal. -/
def Manifest.earlyCommits (m : Manifest d) : List Nat :=
  (List.range m.consumer.length).filter fun n => match m.program.cons n with
    | some t => decide (t.before < t.mmas.length)
    | none => false

private theorem checkP_at {m : Manifest d} {ts : List ProducerTurn} {k n : Nat} {t : ProducerTurn}
    (h : m.checkP (cur d k) ts = true) (at_ : ts[n]? = some t) :
    m.fitsP (cur d (k + n)) t = true := by
  induction ts generalizing k n with
  | nil => cases at_
  | cons x xs ih =>
    simp only [Manifest.checkP, Bool.and_eq_true] at h
    cases n with
    | zero => cases at_; exact h.1
    | succ n =>
      rw [show k + (n + 1) = (k + 1) + n by omega]
      exact ih (k := k + 1) h.2 (by simpa using at_)

private theorem checkC_at {m : Manifest d} {ts : List ConsumerTurn} {k n : Nat} {t : ConsumerTurn}
    (h : m.checkC (cur d k) ts = true) (at_ : ts[n]? = some t) :
    m.fitsC (cur d (k + n)) t = true := by
  induction ts generalizing k n with
  | nil => cases at_
  | cons x xs ih =>
    simp only [Manifest.checkC, Bool.and_eq_true] at h
    cases n with
    | zero => cases at_; exact h.1
    | succ n =>
      rw [show k + (n + 1) = (k + 1) + n by omega]
      exact ih (k := k + 1) h.2 (by simpa using at_)

theorem sound_of_check {m : Manifest d} (h : check m = true) : Sound m.program := by
  simp only [check, Bool.and_eq_true] at h
  obtain ⟨⟨frame, hp⟩, hc⟩ := h
  simp only [Manifest.frame, decide_eq_true_eq] at frame
  refine ⟨?_, ?_, ?_⟩
  · intro b; obtain ⟨side, j⟩ := b
    cases side <;> simp [Manifest.program, frame.1, frame.2.1]
  · intro n pt eq
    obtain ⟨t, at_, dec⟩ := Option.bind_eq_some.mp eq
    have fits := checkP_at (k := 0) hp at_
    simp only [Manifest.fitsP, dec, Bool.and_eq_true, decide_eq_true_eq, Nat.zero_add] at fits
    exact fits.1.1
  · intro n ct eq
    obtain ⟨t, at_, dec⟩ := Option.bind_eq_some.mp eq
    have fits := checkC_at (k := 0) hc at_
    simp only [Manifest.fitsC, dec, decide_eq_true_eq, Nat.zero_add] at fits
    exact fits

end Check

/-! ### Certificate -/

section Certificate
variable {d : Nat} [NeZero d]

/-- What `check` establishes: the denoted program is sound for the machine, and two slabs
share a byte only when they are the same operand's same stage. -/
structure Certified (m : Manifest d) : Prop where
  sound : Sound m.program
  apart : ∀ {x y : Operand} {j k : Fin d} {byte : Nat},
    (m.layout x).contains j.val byte → (m.layout y).contains k.val byte → x = y ∧ j = k

omit [NeZero d] in
private theorem region {l : StageLayout} (fits : l.width ≤ l.stride) {j : Fin d} {byte : Nat}
    (h : l.contains j.val byte) : l.base ≤ byte ∧ byte < l.base + d * l.stride := by
  have := Nat.mul_le_mul_right l.stride (show j.val + 1 ≤ d from j.isLt)
  rw [Nat.succ_mul] at this
  unfold StageLayout.contains at h; omega

omit [NeZero d] in
private theorem sameStage {l : StageLayout} (fits : l.width ≤ l.stride) {j k : Fin d} {byte : Nat}
    (a : l.contains j.val byte) (b : l.contains k.val byte) : j = k := by
  rcases Nat.lt_trichotomy j.val k.val with lt | eq | gt
  · exact (l.apart fits lt a b).elim
  · exact Fin.ext eq
  · exact (l.apart fits gt b a).elim

theorem of_check {m : Manifest d} (h : check m = true) : Certified m := by
  refine ⟨sound_of_check h, ?_⟩
  simp only [check, Bool.and_eq_true, Manifest.frame, decide_eq_true_eq] at h
  obtain ⟨-, -, -, fa, -, fb, ab, -⟩ := h.1.1
  intro x y j k byte hx hy
  cases x <;> cases y
  · exact ⟨rfl, sameStage fa hx hy⟩
  · have := region fa hx; have := region fb hy; simp only [Manifest.layout, apart] at *; omega
  · have := region fb hx; have := region fa hy; simp only [Manifest.layout, apart] at *; omega
  · exact ⟨rfl, sameStage fb hx hy⟩

/-- Stage slab in which operand `x` of micro-op `q` of MMA trip `n` starts. -/
def Manifest.readSlab? (m : Manifest d) (n q : Nat) (x : Operand) : Option (Fin d) :=
  (m.program.cons n).bind fun t => t.mmas[q]?.map (·.slab x)

/-- Operand and stage slab that copy `c` of load trip `k` fills. -/
def Manifest.copySlab? (m : Manifest d) (k c : Nat) : Option (Operand × Fin d) :=
  (m.program.prod k).bind fun t => t.copies[c]?.map fun y => (y.operand, y.slab)

/-- Bytes the operand read may touch: the slab its descriptor starts in. That a decoded
footprint stays inside is the adapter's separate obligation (`MmaBytes.inFill`). -/
def Manifest.MayRead (m : Manifest d) (n q : Nat) (x : Operand) (byte : Nat) : Prop :=
  ∃ j, m.readSlab? n q x = some j ∧ (m.layout x).contains j.val byte

/-- Bytes the copy may write: the slab it starts at, whose width is its reported size. -/
def Manifest.MayWrite (m : Manifest d) (k c byte : Nat) : Prop :=
  ∃ y j, m.copySlab? k c = some (y, j) ∧ (m.layout y).contains j.val byte

variable {m : Manifest d} {laws : Laws} {s : State d} {es : List (Event d)}

private theorem Certified.conflict (cert : Certified m) {n q k c byte : Nat} {x : Operand}
    (rd : m.MayRead n q x byte) (wr : m.MayWrite k c byte) :
    ∃ t u tk, m.program.cons n = some t ∧ t.mmas[q]? = some u ∧ m.program.prod k = some tk ∧
      c < tk.copies.length ∧ (cur d n).stage = (cur d k).stage := by
  obtain ⟨j, hj, cj⟩ := rd
  obtain ⟨y, j', hy, cy⟩ := wr
  obtain ⟨t, hn, mapped⟩ := Option.bind_eq_some.mp hj
  obtain ⟨u, hu, rfl⟩ := Option.map_eq_some'.mp mapped
  obtain ⟨tk, hk, paired⟩ := Option.bind_eq_some.mp hy
  obtain ⟨cp, hc, eq⟩ := Option.map_eq_some'.mp paired
  cases eq
  obtain ⟨rfl, same⟩ := cert.apart cj cy
  have fu := (cert.sound.cons n t hn).2.2.2.2 u (List.mem_of_getElem? hu)
  have fc := (cert.sound.prod k tk hk).2.2.2.2 cp (List.mem_of_getElem? hc)
  refine ⟨t, u, tk, hn, hu, hk, (List.getElem?_eq_some_iff.mp hc).1, ?_⟩
  have own (y : Operand) : u.slab y = (cur d n).stage := by
    cases y
    · exact fu.2.1
    · exact fu.2.2
  rw [← fc.1, ← same, own]

/-- **Read before refill**, in bytes. If operand `x` of micro-op `(n, q)` and copy `(k, c)` of a
later load trip can touch one byte, then in every reached state where that copy's payload
effect is enabled the operand read is over. -/
theorem Certified.readBeforeRefill (cert : Certified m) (run : Run laws m.program es s)
    (reads : laws.reads = true) (tracks : laws.tracks = true)
    {n q k c byte : Nat} {x : Operand} (rd : m.MayRead n q x byte) (wr : m.MayWrite k c byte)
    (earlier : n < k) (refill : enabled laws m.program s (.write k c)) : s.read n q x = true := by
  obtain ⟨t, u, _, hn, hu, -, -, stage⟩ := cert.conflict rd wr
  exact (cert.sound.returned run reads tracks hn hu refill stage earlier).2.2 x

/-- The same about logs: the read's event is an earlier entry than the overwrite's. -/
theorem Certified.readPrecedesOverwrite (cert : Certified m) (run : Run laws m.program es s)
    (reads : laws.reads = true) (tracks : laws.tracks = true)
    {n q k c byte : Nat} {x : Operand} (rd : m.MayRead n q x byte) (wr : m.MayWrite k c byte)
    (earlier : n < k) {pre post : List (Event d)} (eq : es = pre ++ .write k c :: post) :
    .read n q x ∈ pre := by
  obtain ⟨t, u, _, hn, hu, -, -, stage⟩ := cert.conflict rd wr
  exact cert.sound.readPrecedesOverwrite run reads tracks hn hu stage earlier eq x

/-- **Fill before read**, in bytes: a copy of the same or an earlier load trip that can touch
a byte of an enabled operand read has performed its payload effect and its complete_tx. -/
theorem Certified.fillBeforeRead (cert : Certified m) (run : Run laws m.program es s)
    (lands : laws.lands = true)
    {n q k c byte : Nat} {x : Operand} (rd : m.MayRead n q x byte) (wr : m.MayWrite k c byte)
    (le : k ≤ n) (use : enabled laws m.program s (.read n q x)) :
    s.written k c = true ∧ s.landed k c = true := by
  obtain ⟨_, _, tk, -, -, hk, hc, stage⟩ := cert.conflict rd wr
  exact ((cert.sound.published run lands use).2 k tk hk stage.symm le c hc).symm

end Certificate

/-! ### Replay and controls -/

theorem replay_sound {laws : Laws} {p : Program d} {es pre : List (Event d)} {s t : State d}
    (run : Run laws p pre s) (h : replay laws p s es = some t) : Run laws p (pre ++ es) t := by
  induction es generalizing pre s with
  | nil => simp only [replay, Option.some.injEq] at h; subst h; simpa using run
  | cons e es ih =>
    simp only [replay] at h; split at h
    · rename_i ok; simpa using ih (run.step ok) h
    · cases h

namespace Control

/-- One stage, two load trips, two micro-ops per MMA trip: the second load trip refills the
slab the first MMA trip read. -/
def toy (first : List ConsumerEvent) (refillParity : Nat) (aBase : Nat := 16) : Manifest 1 where
  full := 0
  empty := 8
  fullCount := 1
  emptyCount := 1
  a := ⟨aBase, 32, 32⟩
  b := ⟨48, 64, 64⟩
  producer := [⟨8, 1, 0, 96, [⟨.a, aBase, 0⟩, ⟨.b, 48, 0⟩]⟩,
    ⟨8, refillParity, 0, 96, [⟨.a, aBase, 0⟩, ⟨.b, 48, 0⟩]⟩]
  consumer := [⟨0, 0, first⟩]

def good : Manifest 1 := toy [.mma 5 16 48, .mma 5 16 48, .commit 5 8] 0
/-- The commit is issued before the trip's last micro-op. Same words, counts and operands. -/
def early : Manifest 1 := toy [.mma 5 16 48, .commit 5 8, .mma 5 16 48] 0
/-- The last micro-op is issued by a thread other than the one that commits. -/
def stranger : Manifest 1 := toy [.mma 5 16 48, .mma 6 16 48, .commit 5 8] 0
/-- The refill's EMPTY wait carries the parity of the phase before the release. -/
def stale : Manifest 1 := toy [.mma 5 16 48, .mma 5 16 48, .commit 5 8] 1
/-- Slab A laid over the EMPTY word: the same protocol on aliased storage. -/
def aliased : Manifest 1 := toy [.mma 5 8 48, .mma 5 8 48, .commit 5 8] 0 (aBase := 8)

private def fill : List (Event 1) :=
  [.producer, .producer, .producer, .producer, .write 0 0, .write 0 1, .land 0 0, .land 0 1,
    .flip ⟨.full, 0⟩]
private def issue : List (Event 1) := [.consumer, .consumer, .consumer, .consumer]
private def finishFirst : List (Event 1) := [.read 0 0 .a, .read 0 0 .b, .finish 0 0]
private def finishLast : List (Event 1) := [.read 0 1 .a, .read 0 1 .b, .finish 0 1]
private def release : List (Event 1) := [.arrive 0, .flip ⟨.empty, 0⟩]
private def refill : List (Event 1) := [.producer, .producer, .producer, .producer]

example : check good = true := by decide
example : check aliased = false := by decide

/-- The certificate is not vacuous: the checked program reaches the refill of its own slab,
with the EMPTY parity having wrapped, and there both reads of the last micro-op are over. -/
theorem wraps : ∃ es s, Run Laws.ptx good.program es s ∧
    enabled Laws.ptx good.program s (.write 1 0) ∧ s.read 0 1 .a = true ∧ s.read 0 1 .b = true := by
  let log := fill ++ issue ++ finishFirst ++ finishLast ++ release ++ refill
  let s := log.foldl (advance good.program) (initial good.program)
  have ok : replay Laws.ptx good.program (initial good.program) log = some s := by rfl
  exact ⟨log, s, by simpa using replay_sound .init ok, by decide, by decide, by decide⟩

/-- Early commit, every law in force. The commit tracks only the first micro-op, so its
arrive-on fires, the EMPTY phase completes, the refill's true wait passes and its payload
effect is enabled while the last issue is still live with both operand reads pending. -/
theorem earlyCommit : check early = false ∧ early.earlyCommits = [0] ∧
    early.program.tracked 0 = [(0, 0)] ∧ ∃ es s, Run Laws.ptx early.program es s ∧
    enabled Laws.ptx early.program s (.write 1 0) ∧ s.phase ⟨.empty, 0⟩ = 1 ∧
    s.done 0 1 = false ∧ s.read 0 1 .a = false ∧ s.read 0 1 .b = false := by
  let log := fill ++ issue ++ finishFirst ++ release ++ refill
  let s := log.foldl (advance early.program) (initial early.program)
  have ok : replay Laws.ptx early.program (initial early.program) log = some s := by rfl
  exact ⟨by decide, by decide, by decide, log, s, by simpa using replay_sound .init ok,
    by decide, by decide, by decide, by decide, by decide⟩

/-- Wrong identity: the commit is last but another thread issued the last micro-op. -/
theorem wrongIssuer : check stranger = false ∧ stranger.program.tracked 0 = [(0, 0)] ∧
    ∃ es s, Run Laws.ptx stranger.program es s ∧
    enabled Laws.ptx stranger.program s (.write 1 0) ∧ s.read 0 1 .a = false := by
  let log := fill ++ issue ++ finishFirst ++ release ++ refill
  let s := log.foldl (advance stranger.program) (initial stranger.program)
  have ok : replay Laws.ptx stranger.program (initial stranger.program) log = some s := by rfl
  exact ⟨by decide, by decide, log, s, by simpa using replay_sound .init ok, by decide, by decide⟩

/-- Wrong phase: the stale parity makes the refill's wait true on the unreleased phase, with
no commit signalled at all. -/
theorem wrongParity : check stale = false ∧ ∃ es s, Run Laws.ptx stale.program es s ∧
    enabled Laws.ptx stale.program s (.write 1 0) ∧ s.phase ⟨.empty, 0⟩ = 0 ∧
    s.arrived 0 = false ∧ s.read 0 0 .a = false := by
  let log := fill ++ issue ++ refill
  let s := log.foldl (advance stale.program) (initial stale.program)
  have ok : replay Laws.ptx stale.program (initial stale.program) log = some s := by rfl
  exact ⟨by decide, log, s, by simpa using replay_sound .init ok, by decide, by decide, by decide,
    by decide⟩

/-- Each switchable law is needed by the checked program itself. Without "reads end by
completion" a micro-op completes unread; without "commit tracks its issuer's micro-ops" the
signal fires at once; without "complete_tx follows the effect" FULL opens on unwritten bytes. -/
theorem lawsNeeded :
    (∃ es s, Run ⟨false, true, true⟩ good.program es s ∧
      enabled ⟨false, true, true⟩ good.program s (.write 1 0) ∧ s.read 0 1 .a = false) ∧
    (∃ es s, Run ⟨true, false, true⟩ good.program es s ∧
      enabled ⟨true, false, true⟩ good.program s (.write 1 0) ∧ s.read 0 1 .a = false) ∧
    (∃ es s, Run ⟨true, true, false⟩ good.program es s ∧
      enabled ⟨true, true, false⟩ good.program s (.read 0 0 .a) ∧ s.written 0 0 = false) := by
  let unread := fill ++ issue ++ [.finish 0 0, .finish 0 1] ++ release ++ refill
  let untracked := fill ++ issue ++ release ++ refill
  let unwritten : List (Event 1) := [.producer, .producer, .producer, .producer, .land 0 0,
    .land 0 1, .flip ⟨.full, 0⟩, .consumer, .consumer]
  let s₁ := unread.foldl (advance good.program) (initial good.program)
  let s₂ := untracked.foldl (advance good.program) (initial good.program)
  let s₃ := unwritten.foldl (advance good.program) (initial good.program)
  have ok₁ : replay ⟨false, true, true⟩ good.program (initial good.program) unread = some s₁ := rfl
  have ok₂ : replay ⟨true, false, true⟩ good.program (initial good.program) untracked = some s₂ := rfl
  have ok₃ : replay ⟨true, true, false⟩ good.program (initial good.program) unwritten = some s₃ := rfl
  exact ⟨⟨unread, s₁, by simpa using replay_sound .init ok₁, by decide, by decide⟩,
    ⟨untracked, s₂, by simpa using replay_sound .init ok₂, by decide, by decide⟩,
    ⟨unwritten, s₃, by simpa using replay_sound .init ok₃, by decide, by decide⟩⟩

end Control

end Warpdrive.MmaHandoff
