import Warpdrive.Protocol

/-! The finite graph criterion behind `attn_gym/warpdrive/liveness.py`.

A node is a one-shot normalized operation. An edge means its source must finish before
its target can finish. The managed graph below covers ordinary, non-named channels with
matched acquire/commit/wait/release operations; it contracts the Python join hubs into
all-to-all dependencies. Trace extraction, full normalization validation, dynamic control,
TMA, and named rendezvous are outside this model. A run counts only node completions:
no claim about PTX, asynchronous or user-code progress, scheduling, or fairness follows. -/
namespace Warpdrive.Liveness

abbrev Graph (n : Nat) := Fin n → Fin n → Bool

namespace Graph

abbrev Edge (g : Graph n) (source target : Fin n) : Prop := g source target = true

def initial (n : Nat) : List (Fin n) := List.finRange n

private theorem mem_initial (e : Fin n) : e ∈ initial n := by
  simp [initial, List.finRange, List.mem_ofFn]

private theorem initial_nodup (n : Nat) : (initial n).Nodup := by
  unfold initial
  induction n with
  | zero => simp
  | succ n ih =>
    rw [List.finRange_succ, List.nodup_cons]
    refine ⟨?_, ?_⟩
    · simp [Fin.succ_ne_zero]
    · simpa [List.Nodup, List.pairwise_map, Fin.succ_inj] using ih

/-- An event is enabled when it is pending and none of its predecessors are. -/
def Enabled (g : Graph n) (pending : List (Fin n)) (event : Fin n) : Prop :=
  event ∈ pending ∧ ∀ pred ∈ pending, g pred event = false

instance (g : Graph n) (pending : List (Fin n)) (event : Fin n) :
    Decidable (g.Enabled pending event) := by
  unfold Enabled
  infer_instance

def Stuck (g : Graph n) (pending : List (Fin n)) : Prop :=
  pending ≠ [] ∧ ∀ event, ¬ g.Enabled pending event

instance (g : Graph n) (pending : List (Fin n)) : Decidable (g.Stuck pending) := by
  unfold Stuck
  infer_instance

/-- Every chosen step completes one enabled event. Stuttering is not a step. -/
inductive Run (g : Graph n) : List (Fin n) → List (Fin n) → List (Fin n) → Prop where
  | stop (pending) : Run g pending [] pending
  | step {pending event rest remaining} : g.Enabled pending event →
      Run g (pending.erase event) rest remaining → Run g pending (event :: rest) remaining

variable {n : Nat} {g : Graph n} {pending trace remaining : List (Fin n)} {a b c e : Fin n}

/-- From the duplicate-free initial state, every node occurs exactly once across completed
and pending events. In particular, a step never completes a node twice. -/
theorem Run.perm (run : g.Run pending trace remaining) : (trace ++ remaining).Perm pending := by
  induction run with
  | stop _ => simp
  | step enabled _ ih =>
    exact (ih.cons _).trans (List.perm_cons_erase enabled.1).symm

theorem Run.count (run : g.Run pending trace remaining) :
    trace.length + remaining.length = pending.length := by
  simpa using run.perm.length_eq

/-- Every prefix from the initial state takes at most `n` completion steps. -/
theorem Run.bounded (run : g.Run (initial n) trace remaining) : trace.length ≤ n := by
  have count := run.count
  simp [initial] at count
  omega

/-- Any finite state admits a maximal run, which need not finish if the graph has a cycle. -/
theorem maximalRun (g : Graph n) (pending : List (Fin n)) :
    ∃ trace remaining, g.Run pending trace remaining ∧ ∀ event, ¬ g.Enabled remaining event := by
  cases next : pending.find? (fun event => decide (g.Enabled pending event)) with
  | none =>
    refine ⟨[], pending, .stop _, fun event enabled => ?_⟩
    exact List.find?_eq_none.mp next event enabled.1 (decide_eq_true enabled)
  | some event =>
    have enabled : g.Enabled pending event := of_decide_eq_true
      (List.find?_some (p := fun e => decide (g.Enabled pending e)) next)
    obtain ⟨trace, remaining, run, terminal⟩ := g.maximalRun (pending.erase event)
    exact ⟨event :: trace, remaining, .step enabled run, terminal⟩
termination_by pending.length
decreasing_by
  have shrink := List.length_erase_of_mem enabled.1
  have positive := List.length_pos_iff.mpr (List.ne_nil_of_mem enabled.1)
  omega

/-- A certificate need not impose an order between independent events. -/
structure Certificate (g : Graph n) where
  rank : Fin n → Nat
  increases : ∀ source target, g.Edge source target → rank source < rank target

def checkRanks (g : Graph n) (rank : Fin n → Nat) : Bool :=
  decide (∀ source target, g.Edge source target → rank source < rank target)

def Certificate.ofCheck {g : Graph n} {rank : Fin n → Nat}
    (ok : g.checkRanks rank = true) : g.Certificate :=
  ⟨rank, of_decide_eq_true ok⟩

private theorem exists_min_rank (rank : Fin n → Nat) {pending : List (Fin n)}
    (nonempty : pending ≠ []) : ∃ e ∈ pending, ∀ p ∈ pending, rank e ≤ rank p := by
  induction pending with
  | nil => contradiction
  | cons a as ih =>
    by_cases empty : as = []
    · subst as; simp
    · obtain ⟨b, mem, least⟩ := ih empty
      by_cases le : rank a ≤ rank b
      · refine ⟨a, by simp, fun p hp => ?_⟩
        exact (List.mem_cons.mp hp).elim (fun h => h ▸ Nat.le_refl _)
          (fun h => Nat.le_trans le (least p h))
      · refine ⟨b, List.mem_cons_of_mem _ mem, fun p hp => ?_⟩
        exact (List.mem_cons.mp hp).elim (fun h => h ▸ Nat.le_of_lt (Nat.not_le.mp le)) (least p)

/-- This holds for every nonempty pending list, in particular after any legal prefix. -/
theorem Certificate.progress (c : g.Certificate) (nonempty : pending ≠ []) :
    ∃ event, g.Enabled pending event := by
  obtain ⟨e, mem, least⟩ := exists_min_rank c.rank nonempty
  refine ⟨e, mem, fun p hp => Bool.eq_false_iff.mpr (fun edge => ?_)⟩
  exact Nat.not_lt_of_ge (least p hp) (c.increases p e edge)

theorem Certificate.terminalIsEmpty (c : g.Certificate)
    (terminal : ∀ event, ¬ g.Enabled pending event) : pending = [] := by
  by_cases done : pending = []
  · exact done
  · obtain ⟨event, enabled⟩ := c.progress done
    exact False.elim (terminal event enabled)

theorem Certificate.completeFrom (c : g.Certificate) (pending : List (Fin n)) :
    ∃ trace, g.Run pending trace [] ∧ trace.length = pending.length := by
  obtain ⟨trace, remaining, run, terminal⟩ := g.maximalRun pending
  have done := c.terminalIsEmpty terminal
  subst remaining
  exact ⟨trace, run, by simpa using run.count⟩

/-- A completed run itself proves the graph is acyclic. -/
private theorem Run.ranks (run : g.Run pending trace remaining)
    (done : remaining = []) (unique : pending.Nodup) :
    ∃ rank : Fin n → Nat, ∀ a ∈ pending, ∀ b ∈ pending, g.Edge a b → rank a < rank b := by
  induction run with
  | stop _ => exact ⟨fun _ => 0, by simp [done]⟩
  | @step pending event rest remaining enabled _ ih =>
    obtain ⟨rank, ordered⟩ := ih done (unique.erase event)
    refine ⟨fun x => if x = event then 0 else rank x + 1, fun a ha b hb edge => ?_⟩
    by_cases sameB : b = event
    · subst b
      simp [Graph.Edge, enabled.2 a ha] at edge
    · by_cases sameA : a = event
      · simp [sameA, sameB]
      · have lt := ordered a (unique.mem_erase_iff.mpr ⟨sameA, ha⟩)
          b (unique.mem_erase_iff.mpr ⟨sameB, hb⟩) edge
        simpa [sameA, sameB] using lt

theorem complete_iff (g : Graph n) :
    (∃ trace, g.Run (initial n) trace []) ↔ Nonempty g.Certificate := by
  constructor
  · rintro ⟨_, run⟩
    obtain ⟨rank, increases⟩ := run.ranks rfl (initial_nodup n)
    exact ⟨⟨rank, fun a b edge => increases a (mem_initial a) b (mem_initial b) edge⟩⟩
  · rintro ⟨c⟩
    obtain ⟨trace, run, _⟩ := c.completeFrom (initial n)
    exact ⟨trace, run⟩

/-- The certificate characterizes all legal prefixes, not just one successful run. -/
theorem deadlockFree_iff (g : Graph n) :
    (∀ trace remaining, g.Run (initial n) trace remaining → ¬ g.Stuck remaining) ↔
      Nonempty g.Certificate := by
  constructor
  · intro noStuck
    obtain ⟨trace, remaining, run, terminal⟩ := g.maximalRun (initial n)
    by_cases done : remaining = []
    · exact g.complete_iff.mp ⟨trace, done ▸ run⟩
    · exact False.elim (noStuck trace remaining run ⟨done, terminal⟩)
  · rintro ⟨cert⟩ _ _ _ ⟨nonempty, terminal⟩
    exact nonempty (cert.terminalIsEmpty terminal)

/-- Nonempty dependency paths; rank comparisons alone are not dependency edges. -/
inductive Path (g : Graph n) : Fin n → Fin n → Prop where
  | single {source target : Fin n} : g.Edge source target → g.Path source target
  | cons {source middle target : Fin n} :
      g.Edge source middle → g.Path middle target → g.Path source target

theorem Path.trans (ab : g.Path a b) (bc : g.Path b c) : g.Path a c := by
  induction ab with
  | single edge => exact .cons edge bc
  | cons edge _ ih => exact .cons edge (ih bc)

theorem Certificate.pathRank (c : g.Certificate) (path : g.Path a b) : c.rank a < c.rank b := by
  induction path with
  | single edge => exact c.increases _ _ edge
  | cons edge _ ih => exact Nat.lt_trans (c.increases _ _ edge) ih

/-- Reuse the abstract protocol order type for dependency paths, not memory protection. -/
def Certificate.toOrder (c : g.Certificate) : Order (Fin n) where
  before := g.Path
  trans := Path.trans
  irrefl := fun e path => Nat.lt_irrefl (c.rank e) (c.pathRank path)

private theorem exists_path_minimal (acyclic : ∀ e, ¬ g.Path e e) (nonempty : pending ≠ []) :
    ∃ e ∈ pending, ∀ p ∈ pending, ¬ g.Path p e := by
  classical
  induction pending with
  | nil => contradiction
  | cons x xs ih =>
    by_cases empty : xs = []
    · subst xs; simpa using acyclic x
    · obtain ⟨y, mem, minimal⟩ := ih empty
      by_cases xy : g.Path x y
      · refine ⟨x, by simp, fun p hp path => ?_⟩
        rcases List.mem_cons.mp hp with eq | hp
        · exact acyclic x (eq ▸ path)
        · exact minimal p hp (path.trans xy)
      · refine ⟨y, List.mem_cons_of_mem _ mem, fun p hp => ?_⟩
        exact (List.mem_cons.mp hp).elim (fun eq => eq ▸ xy) (minimal p)

/-- Checking the graph for directed cycles and checking a topological certificate
have the same success condition. This does not verify Python's DFS implementation. -/
theorem acyclic_iff (g : Graph n) : (∀ e, ¬ g.Path e e) ↔ Nonempty g.Certificate := by
  constructor
  · intro acyclic
    apply g.deadlockFree_iff.mp
    intro _ _ _ stuck
    obtain ⟨event, mem, minimal⟩ := exists_path_minimal acyclic stuck.1
    exact stuck.2 event ⟨mem, fun pred hp =>
      Bool.eq_false_iff.mpr (fun edge => minimal pred hp (.single edge))⟩
  · rintro ⟨cert⟩
    exact cert.toOrder.irrefl

/-- A cycle has a reachable nonterminal maximal prefix, possibly the empty prefix. -/
theorem cycleStalls (cycle : g.Path e e) :
    ∃ trace remaining, g.Run (initial n) trace remaining ∧ g.Stuck remaining := by
  obtain ⟨trace, remaining, run, terminal⟩ := g.maximalRun (initial n)
  refine ⟨trace, remaining, run, fun done => ?_, terminal⟩
  subst remaining
  obtain ⟨c⟩ := g.complete_iff.mp ⟨trace, run⟩
  exact c.toOrder.irrefl e cycle

end Graph

inductive Kind where
  | acquire | commit | wait | release
  deriving DecidableEq

inductive Side where
  | producer | consumer

private def Kind.side : Kind → Side
  | .acquire | .commit => .producer
  | .wait | .release => .consumer

structure Event (channels : Nat) where
  role : Nat
  kind : Kind
  channel : Fin channels
  epoch : Nat
  slot : Option Nat := none

structure Channel where
  stages : Nat
  positive : 0 < stages
  fixed : Bool
  owners : Side → Option Nat → Nat → List Nat

/-- Event IDs follow normalized trace order. Fixed-slot channels group by slot;
advancing rings have slot `none` and use `stages` as their reuse distance. -/
structure Managed (nodes channels : Nat) where
  event : Fin nodes → Event channels
  channel : Fin channels → Channel

def Managed.graph (m : Managed n k) : Graph n := fun a b =>
  let x := m.event a
  let y := m.event b
  let program := a < b ∧ x.role = y.role ∧
    ∀ c : Fin n, a < c → c < b → (m.event c).role ≠ x.role
  let matched := x.channel = y.channel ∧ x.slot = y.slot
  let full := x.kind = .commit ∧ y.kind = .wait ∧ x.epoch = y.epoch
  let chan := m.channel x.channel
  let lap := if chan.fixed then 1 else chan.stages
  let empty := x.kind = .release ∧ y.kind = .acquire ∧ x.epoch + lap = y.epoch
  decide program || decide (matched ∧ (full ∨ empty))

/-- A separate sanity check: each present group has exactly one event per expected
participant for each operation kind. This is not an acyclicity check. -/
def Managed.balanced (m : Managed n k) : Bool :=
  let events := (List.finRange n).map m.event
  events.all fun group =>
    let chan := m.channel group.channel
    ([.acquire, .commit, .wait, .release] : List Kind).all fun kind =>
      let actual := events.filterMap fun e =>
        if e.channel = group.channel ∧ e.slot = group.slot ∧ e.epoch = group.epoch ∧ e.kind = kind
        then some e.role else none
      actual.isPerm (chan.owners kind.side group.slot group.epoch).eraseDups

/-- The graph assumes epochs start at zero and are contiguous per channel/slot.
Check that condition separately. A completely unused channel has no required group. -/
def Managed.contiguous (m : Managed n k) : Bool :=
  let events := (List.finRange n).map m.event
  events.all fun e => e.epoch == 0 || events.any fun prev =>
    decide (prev.channel = e.channel ∧ prev.slot = e.slot ∧ prev.epoch + 1 = e.epoch)

namespace Examples

private def channel (producer consumer : Nat) (stages : Nat := 1)
    (positive : 0 < stages := by decide) : Channel :=
  ⟨stages, positive, false, fun side _ _ => match side with
    | .producer => [producer]
    | .consumer => [consumer]⟩

private def op (role : Nat) (kind : Kind) (channel : Fin k) (epoch : Nat := 0) : Event k :=
  ⟨role, kind, channel, epoch, none⟩

private def managed (events : Array (Event k)) (channels : Fin k → Channel) : Managed events.size k :=
  ⟨fun i => events[i], channels⟩

-- All controls are normalized inputs from test_warpdrive_liveness.py.
example : ∃ trace, Graph.Run (n := 0) (fun _ _ => false) (Graph.initial 0) trace [] :=
  ⟨[], .stop _⟩

-- test_balanced_straight_line_is_verified
private def handoff : Managed 4 1 :=
  managed #[op 0 .acquire 0, op 0 .commit 0, op 1 .wait 0, op 1 .release 0] fun _ => channel 0 1

example : handoff.balanced = true := by decide

private def handoffCertificate : handoff.graph.Certificate :=
  .ofCheck (rank := Fin.val) (by decide)

example : ∃ trace, handoff.graph.Run (Graph.initial 4) trace [] ∧ trace.length = 4 :=
  handoffCertificate.completeFrom _

-- A complete exchange mislabelled epoch 1 has a valid order graph and is
-- balanced, but it did not supply a contiguous protocol from epoch zero.
private def missingFirst : Managed 4 1 :=
  managed #[op 0 .acquire 0 1, op 0 .commit 0 1, op 1 .wait 0 1, op 1 .release 0 1] fun _ => channel 0 1

example : handoff.contiguous = true ∧ missingFirst.balanced = true ∧ missingFirst.contiguous = false := by decide
example : Nonempty missingFirst.graph.Certificate := ⟨.ofCheck (rank := Fin.val) (by decide)⟩

-- test_cross_role_wait_cycle: p takes b before publishing a; q takes a before publishing b.
private def crossed : Managed 8 2 :=
  managed #[op 0 .wait 1, op 0 .release 1, op 0 .acquire 0, op 0 .commit 0,
            op 1 .wait 0, op 1 .release 0, op 1 .acquire 1, op 1 .commit 1] fun id =>
    if id = 0 then channel 0 1 else channel 1 0

example : crossed.balanced = true ∧ crossed.graph.Stuck (Graph.initial 8) := by decide

-- test_ring_reuse_needs_release_before_acquire: b must be consumed before a[0] is released.
private def reuse (stages : Nat) (positive : 0 < stages) : Managed 12 2 :=
  managed #[op 0 .acquire 0, op 0 .commit 0, op 0 .acquire 0 1, op 0 .commit 0 1,
            op 0 .acquire 1, op 0 .commit 1,
            op 1 .wait 0, op 1 .wait 1, op 1 .release 1, op 1 .release 0,
            op 1 .wait 0 1, op 1 .release 0 1] fun id =>
    if id = 0 then channel 0 1 stages positive else channel 0 1

private def oneStage := reuse 1 (by decide)
private def twoStages := reuse 2 (by decide)

example : oneStage.balanced = true ∧ twoStages.balanced = true := by decide

private theorem reuseCycle : oneStage.graph.Path 9 9 := by
  refine .cons (middle := 2) (by decide) ?_
  refine .cons (middle := 3) (by decide) ?_
  refine .cons (middle := 4) (by decide) ?_
  refine .cons (middle := 5) (by decide) ?_
  refine .cons (middle := 7) (by decide) ?_
  refine .cons (middle := 8) (by decide) ?_
  exact .single (by decide)

example : ¬∃ trace, oneStage.graph.Run (Graph.initial 12) trace [] := by
  rintro ⟨trace, run⟩
  obtain ⟨cert⟩ := oneStage.graph.complete_iff.mp ⟨trace, run⟩
  exact cert.toOrder.irrefl 9 reuseCycle

example : oneStage.graph.Run (Graph.initial 12) [0, 1, 6] [2, 3, 4, 5, 7, 8, 9, 10, 11] ∧
    oneStage.graph.Stuck [2, 3, 4, 5, 7, 8, 9, 10, 11] :=
  ⟨.step (by decide) (.step (by decide) (.step (by decide) (.stop _))), by decide⟩

private def reuseCertificate : twoStages.graph.Certificate :=
  .ofCheck (rank := Fin.val) (by decide)

example : ∃ trace, twoStages.graph.Run (Graph.initial 12) trace [] ∧ trace.length = 12 :=
  reuseCertificate.completeFrom _

-- The consumer can run before the next producer acquire even though it has higher rank.
example : twoStages.graph.Run (Graph.initial 12) [0, 1, 6] [2, 3, 4, 5, 7, 8, 9, 10, 11] ∧
    twoStages.graph.Enabled [2, 3, 4, 5, 7, 8, 9, 10, 11] 2 :=
  ⟨.step (by decide) (.step (by decide) (.step (by decide) (.stop _))), by decide⟩

end Examples
end Warpdrive.Liveness
