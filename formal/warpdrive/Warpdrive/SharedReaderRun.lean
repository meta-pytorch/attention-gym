import Warpdrive.SharedReader

/-! Phase-level witness for a reader with any load list, on the two-stage TMA ring.

`TmaPhase` is reused unchanged. Its two lane-zero read sites carry no footprint here:
`readFirst n` is the program point where the reading lane has passed its true FULL
wait for tile `n`, and `readLast n` the point where it has finished every listed load
and proceeds to its fence and arrival. The loads are separate events in between. Erasing
them leaves an admitted `TmaPhase` run, so every phase, parity and window result applies,
and the predecessor theorems locate each certificate step in the executed prefix. -/
namespace Warpdrive.SharedReader
open TmaPhase (Lane)

namespace Machine

inductive Event where
  | protocol (e : TmaPhase.Event)
  | load (tile index : Nat)
  deriving DecidableEq

/-- `done` counts the loads of the tile the reading lane has open. -/
structure State where
  phase : TmaPhase.State := {}
  done : Nat := 0

def initial : State := {}

/-- A load needs the lane's own grant for exactly this tile and comes in list
order; the lane may not leave before all `K` loads. Nothing here orders a load
against another role: that is what the phase machine has to provide. -/
def enabled (K : Nat) (s : State) : Event → Prop
  | .protocol e => TmaPhase.enabled s.phase e ∧ match e with | .readLast _ => s.done = K | _ => True
  | .load n k => n = s.phase.last ∧ n < s.phase.first ∧ k = s.done ∧ k < K

def advance (s : State) : Event → State
  | .protocol e => ⟨TmaPhase.advance s.phase e, match e with | .readLast _ => 0 | _ => s.done⟩
  | .load _ _ => {s with done := s.done + 1}

def Step (K : Nat) (s : State) (e : Event) (t : State) : Prop := enabled K s e ∧ t = advance s e

inductive Steps (K : Nat) : State → List Event → State → Prop where
  | nil (s : State) : Steps K s [] s
  | cons {s e t es u} : Step K s e t → Steps K t es u → Steps K s (e :: es) u

/-- The protocol events of a run, in order. -/
def control (es : List Event) : List TmaPhase.Event :=
  es.filterMap fun | .protocol e => some e | .load _ _ => none

theorem mem_control {es : List Event} {e : TmaPhase.Event} : e ∈ control es ↔ .protocol e ∈ es := by
  simp only [control, List.mem_filterMap]
  constructor
  · rintro ⟨x, mem, eq⟩
    cases x <;> simp at eq
    exact eq ▸ mem
  · exact fun h => ⟨_, h, rfl⟩

theorem Step.phase {K s e t} (h : Step K s (.protocol e) t) : TmaPhase.Step s.phase e t.phase :=
  ⟨h.1.1, by rw [h.2]; rfl⟩

/-- Loads refine stuttering: the control projection is an admitted phase run. -/
theorem Steps.control {K s es t} (run : Steps K s es t) :
    TmaPhase.Steps s.phase (control es) t.phase := by
  induction run with
  | nil => exact .nil _
  | @cons s e t es u step _ ih =>
    obtain ⟨ok, rfl⟩ := step
    cases e with
    | protocol e => exact .cons ⟨ok.1, rfl⟩ ih
    | load n k => exact ih

theorem Steps.locate {K s trace t e} (run : Steps K s trace t) (seen : e ∈ trace) :
    ∃ pre a b post, trace = pre ++ e :: post ∧ Steps K s pre a ∧ Step K a e b ∧ Steps K b post t := by
  induction run with
  | nil => simp at seen
  | @cons s first mid rest t step tail ih =>
    rcases List.mem_cons.mp seen with rfl | later
    · exact ⟨[], s, mid, rest, rfl, .nil _, step, tail⟩
    · obtain ⟨pre, a, b, post, eq, lead, atEvent, finish⟩ := ih later
      exact ⟨first :: pre, a, b, post, by simp [eq], .cons step lead, atEvent, finish⟩

/-- Every load already counted for the open tile is in the prefix. -/
theorem Steps.recorded {K s es t} (run : Steps K s es t) (pre : List Event)
    (base : ∀ j, j < s.done → Event.load s.phase.last j ∈ pre) :
    ∀ j, j < t.done → Event.load t.phase.last j ∈ pre ++ es := by
  induction run generalizing pre with
  | nil => simpa using base
  | @cons s e t es u step _ ih =>
    obtain ⟨ok, rfl⟩ := step
    have next : ∀ j, j < (advance s e).done → Event.load (advance s e).phase.last j ∈ pre ++ [e] := by
      cases e with
      | protocol e =>
        cases e <;> intro j hj <;> first
          | exact absurd hj (Nat.not_lt_zero j)
          | exact List.mem_append_left _ (base j hj)
      | load n k =>
        intro j hj
        obtain ⟨last, _, eq, _⟩ := ok
        by_cases old : j < s.done
        · exact List.mem_append_left _ (base j old)
        · have : j = k := by simp only [advance] at hj; omega
          subst this; simp [advance, last]
    simpa using ih (pre ++ [e]) next

theorem Steps.append {K s xs t ys u} (left : Steps K s xs t) (right : Steps K t ys u) :
    Steps K s (xs ++ ys) u := by
  induction left with
  | nil => exact right
  | cons step _ ih => exact .cons step (ih right)

/-- Inside its grant the lane can always take every remaining listed load. -/
private theorem finish {K n} (p : TmaPhase.State) (last : n = p.last) (opened : n < p.first) :
    ∀ m d, K - d = m → d ≤ K → ∃ es, Steps K ⟨p, d⟩ es ⟨p, K⟩ ∧ control es = [] ∧
      ∀ k, d ≤ k → k < K → Event.load n k ∈ es := by
  intro m
  induction m with
  | zero =>
    intro d eq le
    obtain rfl : d = K := by omega
    exact ⟨[], .nil _, rfl, fun k _ _ => by omega⟩
  | succ m ih =>
    intro d eq le
    obtain ⟨es, run, quiet, all⟩ := ih (d + 1) (by omega) (by omega)
    refine ⟨.load n d :: es, .cons ⟨⟨last, opened, rfl, by omega⟩, rfl⟩ run, quiet, ?_⟩
    intro k lower upper
    by_cases here : k = d
    · simp [here]
    · exact List.mem_cons_of_mem _ (all k (by omega) upper)

private theorem plain {K s d e} (ok : TmaPhase.enabled s e) (other : ∀ n, e ≠ .readLast n) :
    Step K ⟨s, d⟩ (.protocol e) ⟨TmaPhase.advance s e, d⟩ := by
  cases e <;> first | exact ⟨⟨ok, trivial⟩, rfl⟩ | exact absurd rfl (other _)

/-- Non-vacuity for every list length: any admitted phase schedule, with any
interleaving and number of wraps, is the control projection of a run in which
the reading lane takes all its loads for each tile it finishes. -/
theorem lift (K : Nat) {p es q} (run : TmaPhase.Steps p es q) :
    ∃ es', Steps K ⟨p, 0⟩ es' ⟨q, 0⟩ ∧ control es' = es ∧
      ∀ n, .readLast n ∈ es → ∀ k, k < K → Event.load n k ∈ es' := by
  induction run with
  | nil s => exact ⟨[], .nil _, rfl, fun _ h => by simp at h⟩
  | @cons s e t es u step _ ih =>
    obtain ⟨ok, rfl⟩ := step
    obtain ⟨rest, tail, same, loaded⟩ := ih
    by_cases leaving : ∃ n, e = .readLast n
    · obtain ⟨n, rfl⟩ := leaving
      obtain ⟨loads, taken, quiet, all⟩ := finish (K := K) s ok.1 ok.2 K 0 rfl (Nat.zero_le K)
      refine ⟨loads ++ .protocol (.readLast n) :: rest,
        taken.append (.cons ⟨⟨ok, rfl⟩, rfl⟩ tail), ?_, ?_⟩
      · have split : control (loads ++ .protocol (.readLast n) :: rest) =
            control loads ++ .readLast n :: control rest := by simp [control]
        rw [split, quiet, same]; rfl
      · intro m seen k listed
        rcases List.mem_cons.mp seen with eq | later
        · cases eq; exact List.mem_append_left _ (all k (Nat.zero_le k) listed)
        · exact List.mem_append_right _ (List.mem_cons_of_mem _ (loaded m later k listed))
    · refine ⟨.protocol e :: rest, .cons (plain ok fun n eq => leaving ⟨n, eq⟩) tail, ?_, ?_⟩
      · rw [← same]; rfl
      · intro m seen k listed
        rcases List.mem_cons.mp seen with eq | later
        · exact absurd ⟨m, eq.symm⟩ leaving
        · exact List.mem_cons_of_mem _ (loaded m later k listed)

end Machine

/-- Tile of a stage's generation on the two-stage ring. -/
def tileOf (stage : Fin 2) (gen : Nat) : Nat := 2 * gen + stage.val

/-- The reader is lane zero. The fence, when present, is expanded immediately
before that lane's arrival, as in `TmaWitness.mark`. -/
def mark (stage : Fin 2) (n : Node) (elected : Lane) : Machine.Event :=
  let t := tileOf stage n.generation
  match n.site with
  | .issue => .protocol (.issue t elected) | .write => .protocol (.write t)
  | .complete => .protocol (.complete t) | .fullWait => .protocol (.consumerWait t 0)
  | .load k => .load t k | .fence | .arrive => .protocol (.arrive t 0)
  | .emptyWait => .protocol (.producerWait t)

def Seen (stage : Fin 2) (es : List Machine.Event) (n : Node) : Prop := ∃ l, mark stage n l ∈ es

/-- Two ordered microsteps of a single abstract release at a fence site. -/
def WithArrival (f : Bool) (a b : Node) : Prop :=
  f = true ∧ a.site = .fence ∧ b = ⟨a.generation,.arrive⟩

private theorem unrecorded {j : Nat} {e : Machine.Event} (h : j < Machine.initial.done) : e ∈ [] :=
  absurd h (Nat.not_lt_zero j)

/-- The lane cannot arrive before its wait and, when it has loads, its last one. -/
private theorem beforeExit {K stage g es state after}
    (run : Machine.Steps K Machine.initial es state)
    (target : TmaPhase.Step state.phase (.arrive (tileOf stage g) 0) after) :
    Seen stage es ⟨g,.after K⟩ := by
  obtain ⟨waited, finished⟩ := TmaPhase.arrivalPredecessors run.control target
  cases K with
  | zero => exact ⟨0, Machine.mem_control.mp waited⟩
  | succ k =>
    obtain ⟨pre, a, b, post, eq, lead, atLast, _⟩ := run.locate (Machine.mem_control.mp (finished rfl))
    have all : a.done = k + 1 := atLast.1.2
    have here := lead.recorded [] (fun _ => unrecorded) k (by omega)
    rw [← atLast.1.1.1] at here
    have listed : Machine.Event.load (tileOf stage g) k ∈ es := by simp [eq]; left; simpa using here
    exact ⟨0, listed⟩

private theorem prior {K f stage a b es state after l} (e : SharedReader.Step K f a b)
    (run : Machine.Steps K Machine.initial es state)
    (target : Machine.Step K state (mark stage b l) after) :
    Seen stage es a ∨ WithArrival f a b := by
  have phases := run.control
  cases e with
  | issueWrite g =>
    obtain ⟨elected, seen⟩ := TmaPhase.writePredecessor phases target.phase
    exact .inl ⟨elected, Machine.mem_control.mp seen⟩
  | writeComplete g =>
    exact .inl ⟨0, Machine.mem_control.mp (TmaPhase.completePredecessor phases target.phase)⟩
  | observeFull g =>
    exact .inl ⟨0, Machine.mem_control.mp (TmaPhase.fullWaitCompletionPredecessor phases target.phase)⟩
  | next g p listed =>
    obtain ⟨last, opened, count, _⟩ := target.1
    cases p with
    | zero =>
      have close : TmaPhase.Step state.phase (.readLast (tileOf stage g)) _ := ⟨⟨last, opened⟩, rfl⟩
      obtain ⟨pre, _, _, post, eq, lead, atFirst, _⟩ :=
        phases.locate (TmaPhase.readLastPredecessor phases close)
      have waited := TmaPhase.readFirstPredecessor lead atFirst
      exact .inl ⟨0, Machine.mem_control.mp (by simp [eq, waited])⟩
    | succ q =>
      have here := run.recorded [] (fun _ => unrecorded) q (by omega)
      rw [← last] at here
      have earlier : Machine.Event.load (tileOf stage g) q ∈ es := by simpa using here
      exact .inl ⟨0, earlier⟩
  | leave g => exact .inl (beforeExit run target.phase)
  | fences g _ => exact .inl (beforeExit run target.phase)
  | fencedArrive g on => exact .inr ⟨on, rfl, rfl⟩
  | observeEmpty g =>
    have wait := target.phase
    change TmaPhase.Step state.phase (.producerWait (tileOf stage (g+1))) _ at wait
    rw [show tileOf stage (g+1) = tileOf stage g + 2 by unfold tileOf; omega] at wait
    exact .inl ⟨0, Machine.mem_control.mp (TmaPhase.refillWaitArrivalPredecessor phases wait 0)⟩
  | refill g =>
    exact .inl ⟨0, Machine.mem_control.mp (TmaPhase.issuePredecessor phases target.phase)⟩

/-- Not an order inferred from a trace position: require both the named
instruction clause and its two matching dynamic occurrences. -/
structure SupportedStep (K : Nat) (f : Bool) (stage : Fin 2) (es : List Machine.Event)
    (a b : Node) : Prop where
  instruction : SharedReader.Step K f a b
  witnessed : ∃ pre post l, es = pre ++ mark stage b l :: post ∧
    (Seen stage pre a ∨ WithArrival f a b)

abbrev SupportedPath (K : Nat) (f : Bool) (stage : Fin 2) (es : List Machine.Event) :=
  Relation.TransGen (SupportedStep K f stage es)

theorem stepAt {K f stage a b es t} (run : Machine.Steps K Machine.initial es t)
    (e : SharedReader.Step K f a b) (seen : Seen stage es b) :
    Seen stage es a ∧ SupportedStep K f stage es a b := by
  obtain ⟨l, seen⟩ := seen
  obtain ⟨pre, _, _, post, eq, prefixRun, target, _⟩ := run.locate seen
  have dep := prior e prefixRun target
  refine ⟨?_, ⟨e, pre, post, l, eq, dep⟩⟩
  rcases dep with ⟨la, earlier⟩ | ⟨_, af, bf⟩
  · exact ⟨la, by simp [eq, earlier]⟩
  · cases a with | mk i site => cases af; subst b; exact ⟨l, seen⟩

theorem liftPath {K f stage a b es t} (run : Machine.Steps K Machine.initial es t)
    (path : Path K f a b) (seen : Seen stage es b) :
    Seen stage es a ∧ SupportedPath K f stage es a b := by
  induction path with
  | single e => obtain ⟨prev, base⟩ := stepAt run e seen; exact ⟨prev, .single base⟩
  | tail _ e ih =>
    obtain ⟨mid, last⟩ := stepAt run e seen
    obtain ⟨prev, p⟩ := ih mid
    exact ⟨prev, p.tail last⟩

/-- Occurrence of a described effect. A fill names one destination element of
the copy; as in `Beats`, the phase run is the witness for that physical cell. -/
def executed (r : Ring) (es : List Machine.Event) (a : Access) : Prop :=
  Seen (TmaPhase.slot a.tile) es (r.node a)

private theorem ownTile (n : Nat) : tileOf (TmaPhase.slot n) (n / 2) = n := by
  simp [tileOf, TmaPhase.slot]; omega

theorem executed_fill {r : Ring} (two : r.depth = 2) {es : List Machine.Event} {n i : Nat} :
    executed r es ⟨n, .fill i⟩ ↔ .protocol (.write n) ∈ es := by
  simp [executed, Seen, mark, Ring.node, Ring.generation, two, ownTile]

theorem executed_load {r : Ring} (two : r.depth = 2) {es : List Machine.Event} {n k : Nat} :
    executed r es ⟨n, .load k⟩ ↔ .load n k ∈ es := by
  simp [executed, Seen, mark, Ring.node, Ring.generation, two, ownTile]

def ProtectedBy (r : Ring) (loads : List Nat) (f : Bool) (es : List Machine.Event) (a b : Access) : Prop :=
  r.slot a = r.slot b ∧ element loads a = element loads b ∧
    CertificateOn f (SupportedPath loads.length f (TmaPhase.slot a.tile) es) (r.node a) (r.node b)

/-- For every finite prefix of the phase machine extended with this load list,
all described same-cell conflicts carry positive, phase-matched,
instruction-specific paths. No future completion is used and no progress
premise is needed; the prefix may stop between two loads. -/
theorem certified {r : Ring} {loads : List Nat} (two : r.depth = 2) (valid : r.Valid)
    (adm : Admissible r loads) {es t} (run : Machine.Steps loads.length Machine.initial es t) :
    OrderedConflicts (scalar r loads id) (ProtectedBy r loads true es)
      (fun a => covers r loads a ∧ executed r es a) := by
  have realize {a b : Access} (c : Certified r loads true a b) (ran : executed r es b) :
      ProtectedBy r loads true es a b := by
    obtain ⟨stage, same, cert⟩ := c
    have eq : TmaPhase.slot a.tile = TmaPhase.slot b.tile :=
      Fin.ext (by simpa [Ring.slot, two] using stage)
    exact ⟨stage, same, cert.realize (occurs := Seen (TmaPhase.slot a.tile) es)
      (fun p h => liftPath run p h) (eq ▸ ran)⟩
  intro a b ha hb ne overlap wr
  exact (certifiedPrefix valid adm a b ha.1 hb.1 ne overlap wr).imp (realize · hb.2) (realize · ha.2)

/-! ### Conditional PTX endpoint interpretation

`Ptx94` with the reader's two sites replaced by the load list. The control path
contains only program order and matched synchronization. Issue→effect and
effect→completion cap a path at payload endpoints and never enter its closure.
The direction of each conflicting pair is derived from the executed prefix; it is
not an input. See ../OrderAudit.md for the instruction-prose rules X1a–X6. -/

private def readerIndex (K : Nat) : Site → Option Nat
  | .fullWait => some 0 | .load k => some (k + 1) | .fence => some (K + 1)
  | .arrive => some (K + 2) | _ => none

/-- The reader is one fixed lane. Its loop assigns a strict program order to
its own dynamic instruction sites, independent of completion timing. -/
def ReaderPO (K : Nat) (a b : Node) : Prop :=
  ∃ x y, readerIndex K a.site = some x ∧ readerIndex K b.site = some y ∧
    (a.generation < b.generation ∨ (a.generation = b.generation ∧ x < y))

/-- One owner CTA, one physical stage and one aligned BF16 element. The run does
not prove these laws; an extractor's address mapping has to justify the
per-element reading of each listed load. -/
structure Interpretation (K : Nat) (es : List Machine.Event) (stage : Fin 2) (element : Nat) where
  po : Node → Node → Prop
  sync : Node → Node → Prop
  causal : Node → Node → Prop
  issued : Node → Node → Prop
  completed : Node → Node → Prop
  covers : Node → Prop  -- fence covers this shared cell in its state space
  reader : ∀ {a b}, Seen stage es a → Seen stage es b → ReaderPO K a b → po a b
  issuer : ∀ {g}, SupportedStep K true stage es ⟨g+1,.emptyWait⟩ ⟨g+1,.issue⟩ →
    po ⟨g+1,.emptyWait⟩ ⟨g+1,.issue⟩
  issueEffect : ∀ {g}, SupportedStep K true stage es ⟨g,.issue⟩ ⟨g,.write⟩ → issued ⟨g,.issue⟩ ⟨g,.write⟩
  effectComplete : ∀ {g}, SupportedStep K true stage es ⟨g,.write⟩ ⟨g,.complete⟩ →
    completed ⟨g,.write⟩ ⟨g,.complete⟩
  observeFull : ∀ {g}, SupportedStep K true stage es ⟨g,.complete⟩ ⟨g,.fullWait⟩ →
    sync ⟨g,.complete⟩ ⟨g,.fullWait⟩
  observeEmpty : ∀ {g}, SupportedStep K true stage es ⟨g,.arrive⟩ ⟨g+1,.emptyWait⟩ →
    sync ⟨g,.arrive⟩ ⟨g+1,.emptyWait⟩
  sharedFence : ∀ {g}, Seen stage es ⟨g,.fence⟩ → covers ⟨g,.fence⟩

abbrev Control {K es s i} (m : Interpretation K es s i) :=
  Relation.TransGen (fun a b => m.po a b ∨ m.sync a b)

/-- Only these endpoints may use the listed transitions. A load occurrence is
credited only for the element it reads. -/
structure ProxyLaws (loads : List Nat) {es s i} (m : Interpretation loads.length es s i) : Prop where
  -- §8.9.5 same proxy + same CTA, with same-cell async attribution/order X2/X3/X6.
  sameAsync : ∀ {g h}, m.completed ⟨g,.write⟩ ⟨g,.complete⟩ → Control m ⟨g,.complete⟩ ⟨h,.issue⟩ →
    m.issued ⟨h,.issue⟩ ⟨h,.write⟩ → m.causal ⟨g,.write⟩ ⟨h,.write⟩
  -- X1b: only the result of the copy whose completion the reading lane observes.
  implicitProxy : ∀ {g h k}, loads[k]? = some i → m.completed ⟨g,.write⟩ ⟨g,.complete⟩ →
    m.sync ⟨g,.complete⟩ ⟨g,.fullWait⟩ → m.po ⟨g,.fullWait⟩ ⟨h,.load k⟩ → m.causal ⟨g,.write⟩ ⟨h,.load k⟩
  -- X1a: the reading lane fences its own load in the covered state space.
  explicitProxy : ∀ {g h k}, loads[k]? = some i → m.po ⟨g,.load k⟩ ⟨g,.fence⟩ → m.covers ⟨g,.fence⟩ →
    Control m ⟨g,.fence⟩ ⟨h,.issue⟩ → m.issued ⟨h,.issue⟩ ⟨h,.write⟩ → m.causal ⟨g,.load k⟩ ⟨h,.write⟩

private theorem forward {K f stage es a b} (p : SupportedPath K f stage es a b) : Earlier K a b := by
  have path : Path K f a b := by
    induction p with
    | single e => exact .single e.instruction
    | tail _ e ih => exact ih.tail e.instruction
  exact path.earlier

private theorem lastSeen {K f stage es a b} (h : SupportedPath K f stage es a b) : Seen stage es b := by
  have finish {x y} (st : SupportedStep K f stage es x y) : Seen stage es y := by
    obtain ⟨pre, post, l, eq, _⟩ := st.witnessed
    exact ⟨l, by simp [eq]⟩
  cases h with | single st | tail _ st => exact finish st

private theorem firstSeen {K f stage es a b} (h : SupportedPath K f stage es a b)
    (real : a.site ≠ .fence) : Seen stage es a := by
  induction h with
  | single st =>
    obtain ⟨pre, post, l, eq, dep⟩ := st.witnessed
    rcases dep with ⟨la, earlier⟩ | ⟨_, fence, _⟩
    · exact ⟨la, by simp [eq, earlier]⟩
    · exact absurd fence real
  | tail _ _ ih => exact ih

/-- From a later fill, recover the *last* matching release and its acquiring
issuer. Across many generations, jump in the reading lane's own program order
rather than propagating unrelated operations through intervening completions. -/
private theorem toRefill {K es state stage i src h}
    (run : Machine.Steps K Machine.initial es state) (m : Interpretation K es stage i)
    (source : Seen stage es src) (fill : Seen stage es ⟨h+1,.write⟩)
    (prior : ReaderPO K src ⟨h,.arrive⟩) :
    Control m src ⟨h+1,.issue⟩ ∧ m.issued ⟨h+1,.issue⟩ ⟨h+1,.write⟩ := by
  obtain ⟨issue, effect⟩ := stepAt run (SharedReader.Step.issueWrite (fenced := true) _) fill
  obtain ⟨empty, wait⟩ := stepAt run (SharedReader.Step.refill _) issue
  obtain ⟨arrival, sync⟩ := stepAt run (SharedReader.Step.observeEmpty _) empty
  exact ⟨.tail (.tail (.single (.inl (m.reader source arrival prior))) (.inr (m.observeEmpty sync)))
      (.inl (m.issuer wait)), m.issueEffect effect⟩

private theorem completed {K es state stage i g} (run : Machine.Steps K Machine.initial es state)
    (m : Interpretation K es stage i) (seen : Seen stage es ⟨g,.fullWait⟩) :
    m.completed ⟨g,.write⟩ ⟨g,.complete⟩ ∧ m.sync ⟨g,.complete⟩ ⟨g,.fullWait⟩ := by
  obtain ⟨done, obs⟩ := stepAt run (SharedReader.Step.observeFull (fenced := true) _) seen
  exact ⟨m.effectComplete (stepAt run (SharedReader.Step.writeComplete _) done).2, m.observeFull obs⟩

/-- A load occurrence may only stand for the element it is listed with. -/
def CellOK (loads : List Nat) (a : Node) (i : Nat) : Prop := match a.site with
  | .load k => loads[k]? = some i | _ => True

private theorem interpret {loads es state stage i a b}
    (run : Machine.Steps loads.length Machine.initial es state)
    (m : Interpretation loads.length es stage i) (laws : ProxyLaws loads m)
    (ac : CellOK loads a i) (bc : CellOK loads b i)
    (c : CertificateOn true (SupportedPath loads.length true stage es) a b) : m.causal a b := by
  cases c with
  | @sameProxy g h p q =>
    have lt := forward q; simp [Earlier, rank] at lt
    cases h with
    | zero => omega
    | succ h =>
      have full := lastSeen p
      obtain ⟨copy, obs⟩ := completed run m full
      have pre : ReaderPO loads.length ⟨g,.fullWait⟩ ⟨h,.arrive⟩ := by
        simp [ReaderPO, readerIndex]; omega
      obtain ⟨tail, issued⟩ := toRefill run m full (lastSeen q) pre
      exact laws.sameAsync copy ((Relation.TransGen.single (.inr obs)).trans tail) issued
  | @published g h k p q =>
    have lt := forward q; simp [Earlier, rank] at lt
    have pre : ReaderPO loads.length ⟨g,.fullWait⟩ ⟨h,.load k⟩ := by
      simp [ReaderPO, readerIndex]; omega
    obtain ⟨copy, obs⟩ := completed run m (lastSeen p)
    exact laws.implicitProxy bc copy obs (m.reader (lastSeen p) (lastSeen q) pre)
  | @returned g h k _ p q =>
    have lt := forward q; simp [Earlier, rank] at lt
    have listed := forward p; simp [Earlier, rank] at listed
    cases h with
    | zero => omega
    | succ h =>
      have fence := lastSeen p
      have pre : ReaderPO loads.length ⟨g,.fence⟩ ⟨h,.arrive⟩ := by
        simp [ReaderPO, readerIndex]; omega
      obtain ⟨tail, issued⟩ := toRefill run m fence (lastSeen q) pre
      have seq : ReaderPO loads.length ⟨g,.load k⟩ ⟨g,.fence⟩ := by simp [ReaderPO, readerIndex, listed]
      exact laws.explicitProxy ac (m.reader (firstSeen p (by simp)) fence seq) (m.sharedFence fence)
        tail issued

private theorem ownCell {r : Ring} {loads : List Nat} {a : Access} (c : covers r loads a) :
    CellOK loads (r.node a) (element loads a) := by
  rcases a with ⟨t, op⟩
  cases op with
  | fill i => trivial
  | load k =>
    have listed : k < loads.length := c
    simp [CellOK, Ring.node, element, List.getD_eq_getElem?_getD, listed]

/-- Conditional payload guarantee for an arbitrary load list: all described
conflicts of every finite run, including partial runs, are causally ordered in
any interpretation satisfying the endpoint laws. Which endpoint comes first is
concluded, not assumed. -/
theorem admitted {r : Ring} {loads : List Nat} (two : r.depth = 2) (valid : r.Valid)
    (adm : Admissible r loads) {es state} (run : Machine.Steps loads.length Machine.initial es state)
    (m : ∀ stage i, Interpretation loads.length es stage i) (laws : ∀ stage i, ProxyLaws loads (m stage i)) :
    OrderedConflicts (scalar r loads id)
      (fun a b => (m (TmaPhase.slot a.tile) (element loads a)).causal (r.node a) (r.node b))
      (fun a => covers r loads a ∧ executed r es a) := by
  have transfer {a b : Access} (ca : covers r loads a) (cb : covers r loads b)
      (p : ProtectedBy r loads true es a b) :
      (m (TmaPhase.slot a.tile) (element loads a)).causal (r.node a) (r.node b) := by
    obtain ⟨_, equal, cert⟩ := p
    exact interpret run _ (laws _ _) (ownCell ca) (equal ▸ ownCell cb) cert
  intro a b ha hb ne shared wr
  exact (certified two valid adm run a b ha hb ne shared wr).imp (transfer ha.1 hb.1) (transfer hb.1 ha.1)

/-! ### The restricted bulk fragment, with no caller-supplied relation -/

section Bulk
variable (loads : List Nat) (fenced : Bool) (stage : Fin 2) (es : List Machine.Event)

inductive PO : Node → Node → Prop where
  | reader {a b} : Seen stage es a → Seen stage es b → ReaderPO loads.length a b → PO a b
  | issuer {g} : SupportedStep loads.length fenced stage es ⟨g+1,.emptyWait⟩ ⟨g+1,.issue⟩ →
      PO ⟨g+1,.emptyWait⟩ ⟨g+1,.issue⟩

inductive Sync : Node → Node → Prop where
  | full {g} : SupportedStep loads.length fenced stage es ⟨g,.complete⟩ ⟨g,.fullWait⟩ →
      Sync ⟨g,.complete⟩ ⟨g,.fullWait⟩
  | empty {g} : SupportedStep loads.length fenced stage es ⟨g,.arrive⟩ ⟨g+1,.emptyWait⟩ →
      Sync ⟨g,.arrive⟩ ⟨g+1,.emptyWait⟩

abbrev Base := Relation.TransGen (fun a b => PO loads fenced stage es a b ∨ Sync loads fenced stage es a b)

/-- Only positive endpoint rules, as in `BulkModel.Protected`. Withholding a rule
does not produce a hardware race; it tests whether this route justifies the pair. -/
inductive Protected (bulkVisibility : Bool) (i : Nat) : Node → Node → Prop where
  | sameAsync {g h} : SupportedStep loads.length fenced stage es ⟨g,.write⟩ ⟨g,.complete⟩ →
      Base loads fenced stage es ⟨g,.complete⟩ ⟨h,.issue⟩ →
      SupportedStep loads.length fenced stage es ⟨h,.issue⟩ ⟨h,.write⟩ →
      Protected bulkVisibility i ⟨g,.write⟩ ⟨h,.write⟩
  | published {g h k} : bulkVisibility = true → loads[k]? = some i →
      SupportedStep loads.length fenced stage es ⟨g,.write⟩ ⟨g,.complete⟩ →
      Sync loads fenced stage es ⟨g,.complete⟩ ⟨g,.fullWait⟩ →
      PO loads fenced stage es ⟨g,.fullWait⟩ ⟨h,.load k⟩ →
      Protected bulkVisibility i ⟨g,.write⟩ ⟨h,.load k⟩
  | returned {g h k} : fenced = true → loads[k]? = some i →
      PO loads fenced stage es ⟨g,.load k⟩ ⟨g,.fence⟩ → Seen stage es ⟨g,.fence⟩ →
      Base loads fenced stage es ⟨g,.fence⟩ ⟨h,.issue⟩ →
      SupportedStep loads.length fenced stage es ⟨h,.issue⟩ ⟨h,.write⟩ →
      Protected bulkVisibility i ⟨g,.load k⟩ ⟨h,.write⟩

def interpretation (i : Nat) : Interpretation loads.length es stage i where
  po := PO loads true stage es
  sync := Sync loads true stage es
  causal := Protected loads true stage es true i
  issued := SupportedStep loads.length true stage es
  completed := SupportedStep loads.length true stage es
  covers := Seen stage es
  reader := .reader
  issuer := .issuer
  issueEffect := id
  effectComplete := id
  observeFull := .full
  observeEmpty := .empty
  sharedFence := id

theorem laws (i : Nat) : ProxyLaws loads (interpretation loads stage es i) where
  sameAsync := .sameAsync
  implicitProxy := .published rfl
  explicitProxy := fun cell po fence tail issue => .returned rfl cell po fence tail issue

/-- Controls on the exact direction being credited: neither kind of fence
supplies the other kind, whatever was executed. -/
theorem noReturn (g h k i : Nat) : ¬ Protected loads false stage es true i ⟨g,.load k⟩ ⟨h,.write⟩ := by
  intro p
  cases p with | returned no => cases no

theorem noPublication (g h k i : Nat) :
    ¬ Protected loads true stage es false i ⟨g,.write⟩ ⟨h,.load k⟩ := by
  intro p
  cases p with | published no => cases no

end Bulk

/-- Kernel-checked statement with no caller-supplied ordering relation or proxy
laws: every finite run of the phase machine with this load list satisfies the
bulk fragment. Extraction and hardware conformance are not proved here. -/
theorem baseline {r : Ring} {loads : List Nat} (two : r.depth = 2) (valid : r.Valid)
    (adm : Admissible r loads) {es state} (run : Machine.Steps loads.length Machine.initial es state) :
    OrderedConflicts (scalar r loads id)
      (fun a b => Protected loads true (TmaPhase.slot a.tile) es true (element loads a) (r.node a) (r.node b))
      (fun a => covers r loads a ∧ executed r es a) :=
  admitted two valid adm run (fun s i => interpretation loads s es i) (fun s i => laws loads s es i)

/-- What a checker cites for an accepted description on the two-stage ring. -/
theorem checkedRun {r : Ring} {rd : Reader} (ok : assess r rd = .conditional) (two : r.depth = 2)
    {es state} (run : Machine.Steps rd.loads.length Machine.initial es state) :
    OrderedConflicts (scalar r rd.loads id)
      (fun a b => Protected rd.loads true (TmaPhase.slot a.tile) es true (element rd.loads a)
        (r.node a) (r.node b))
      (fun a => covers r rd.loads a ∧ executed r es a) :=
  have ⟨valid, adm, _⟩ := conditional_iff.mp ok
  baseline two valid adm run

/-- The refused direction is exercised at a real wrap, for every listed load:
stage zero is filled, loaded, returned and refilled, and both stages were in
flight. The run does not depend on the fence; only the certificate does. No
claim about a hardware outcome. -/
theorem mutantAtWrap (loads : List Nat) {k : Nat} (listed : k < loads.length) :
    ∃ es state, Machine.Steps loads.length Machine.initial es state ∧
      .load 0 k ∈ es ∧ .protocol (.write 2) ∈ es ∧ .load 2 k ∈ es ∧
      ∀ i, ¬ Protected loads false 0 es true i ⟨0,.load k⟩ ⟨1,.write⟩ := by
  obtain ⟨trace, state, run, _, left, refill, again, _⟩ := TmaPhase.reuseNonvacuous
  obtain ⟨es, lifted, same, loaded⟩ := Machine.lift loads.length run
  exact ⟨es, ⟨state, 0⟩, lifted, loaded 0 left k listed,
    Machine.mem_control.mp (same ▸ refill), loaded 2 again k listed,
    fun i => noReturn loads 0 es 0 1 k i⟩

end Warpdrive.SharedReader
