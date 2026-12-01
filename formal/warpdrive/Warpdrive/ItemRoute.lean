import Warpdrive.SharedReaderRun

/-! Input selection for a two-stage `SharedReader` ring. A producer issue records
its source work-item ID; this is independent of the destination turn that advances
its ring cursor. Erasing source IDs gives the existing phase machine unchanged.
The ID must describe the actual source operand (an extraction obligation). It is
not a payload value, a proof of the kernel's computation, or a PTX ordering edge. -/
namespace Warpdrive.ItemRoute
open SharedReader
open TmaPhase (slot phase)

/-- Ordered observations, not a set of IDs: repeated selections can be intentional. -/
def check (expected observed : List Nat) : Bool := decide (expected = observed)

theorem check_iff (expected observed : List Nat) :
    check expected observed = true ↔ expected = observed := by simp [check]

/-- `none` outside the list is significant: neither missing nor extra turns pass. -/
theorem check_iff_turns (expected observed : List Nat) :
    check expected observed = true ↔ ∀ turn : Nat, observed[turn]? = expected[turn]? := by
  rw [check_iff]
  exact ⟨fun eq _ => eq ▸ rfl, fun h => (List.ext_getElem? h).symm⟩

/-- Only the issuing instruction has a source operand. In particular, a load
cannot supply an independent assertion about the producer it read from. -/
def Operand : Machine.Event → Type
  | .protocol (.issue _ _) => Nat
  | _ => Unit

structure Entry where
  event : Machine.Event
  operand : Operand event

def Entry.source? : Entry → Option Nat
  | ⟨.protocol (.issue _ _), src⟩ => some src
  | _ => none

def sources (log : List Entry) := log.filterMap Entry.source?

/-- The selected copy actually issued, its write occurred, and no later write to
that stage intervened before the load. Other stages may publish out of order. -/
def Origin (log : List Entry) (turn src : Nat) : Prop :=
  ∃ pre middle post lane, log = pre ++ ⟨.protocol (.issue turn lane), src⟩ ::
    (middle ++ ⟨.protocol (.write turn), ()⟩ :: post) ∧
    ∀ m, slot m = slot turn → Machine.Event.protocol (.write m) ∉ post.map Entry.event

private theorem locate {K s log t e} (run : Machine.Steps K s (log.map Entry.event) t)
    (seen : e ∈ log.map Entry.event) : ∃ pre post op a b,
    log = pre ++ ⟨e, op⟩ :: post ∧ Machine.Steps K s (pre.map Entry.event) a ∧
    Machine.Step K a e b ∧ Machine.Steps K b (post.map Entry.event) t := by
  obtain ⟨left, a, b, right, eq, lead, step, tail⟩ := run.locate seen
  obtain ⟨pre, rest, rfl, rfl, h⟩ := List.map_eq_append_iff.mp eq
  obtain ⟨⟨_, op⟩, post, rfl, rfl, rfl⟩ := List.map_eq_cons_iff.mp h
  exact ⟨pre, post, op, a, b, rfl, lead, step, tail⟩

/-- Issues are ordered by the producer cursor, even when writes are reordered. -/
private theorem issueCount {K s t} (log : List Entry) (run : Machine.Steps K s (log.map Entry.event) t) :
    t.phase.issued = s.phase.issued + (sources log).length := by
  induction log generalizing s with
  | nil => cases run; simp [sources]
  | cons e es ih =>
    cases run with | cons step tail =>
      obtain ⟨_, rfl⟩ := step
      have rest := ih tail
      obtain ⟨event, op⟩ := e
      cases event with
      | load => simpa [Machine.advance, sources, Entry.source?] using rest
      | protocol p =>
        cases p <;> simp [sources, Entry.source?, Machine.advance, TmaPhase.advance] at rest ⊢ <;> omega

private def writes (j : TmaPhase.Stage) : TmaPhase.Event → Bool
  | .write n => slot n == j
  | _ => false

private theorem writeCount {s es t} (run : TmaPhase.Steps s es t) (j : TmaPhase.Stage) :
    t.written j = s.written j + (es.filter (writes j)).length := by
  induction run with
  | nil => simp
  | @cons s e a es t st _ ih =>
    obtain ⟨_, rfl⟩ := st
    cases e with
    | write n =>
      by_cases hit : j = slot n
      · subst j; simp [writes, TmaPhase.advance, TmaPhase.update] at ih ⊢; omega
      · simpa [writes, TmaPhase.advance, TmaPhase.update, List.filter_cons, hit, Ne.symm hit] using ih
    | _ => simpa [writes, TmaPhase.advance] using ih

private theorem writeBeforeLoad {K es s n k t}
    (run : Machine.Steps K Machine.initial es s) (read : Machine.Step K s (.load n k) t) :
    Machine.Event.protocol (.write n) ∈ es := by
  have phases := run.control
  obtain ⟨atTurn, opened, _, _⟩ := read.1
  have first := TmaPhase.readLastPredecessor phases (t := TmaPhase.advance _ _)
    (show TmaPhase.Step s.phase (.readLast n) _ from ⟨⟨atTurn, opened⟩, rfl⟩)
  obtain ⟨_, _, _, _, eq, p, atFirst, _⟩ := phases.locate first
  obtain ⟨_, _, _, _, eq', q, wait, _⟩ := p.locate (TmaPhase.readFirstPredecessor p atFirst)
  obtain ⟨_, _, _, _, eq'', r, complete, _⟩ := q.locate (TmaPhase.fullWaitCompletionPredecessor q wait)
  exact Machine.mem_control.mp (by simp [eq, eq', eq'', TmaPhase.completePredecessor r complete])

private theorem lastWrite {K es s n k t a b post}
    (run : Machine.Steps K Machine.initial es s) (read : Machine.Step K s (.load n k) t)
    (write : Machine.Step K a (.protocol (.write n)) b) (tail : Machine.Steps K b post s) :
    ∀ m, slot m = slot n → Machine.Event.protocol (.write m) ∉ post := by
  have w := (show TmaPhase.Reach s.phase from ⟨_, run.control⟩).window (slot n)
  have last := w.arrivedLast
  rw [← read.1.1, TmaPhase.visits_slot] at last
  have := w.releasedArrived 0; have := w.producerReleased
  have := w.writtenIssued; have := w.issuedProducer
  have limit : s.phase.written (slot n) ≤ phase n + 1 := by omega
  have tally := writeCount tail.control (slot n)
  obtain ⟨allow, next⟩ := write.phase
  have atGen := allow.1
  simp [next, TmaPhase.advance, TmaPhase.update] at tally
  have quiet : ((Machine.control post).filter (writes (slot n))).length = 0 := by omega
  intro m same seen
  have hit : writes (slot n) (.write m) = true := by simp [writes, same]
  have mem := List.mem_filter.mpr ⟨Machine.mem_control.mpr seen, hit⟩
  exact List.not_mem_nil (List.length_eq_zero_iff.mp quiet ▸ mem)

/-- Start at an actual consumer load, without assuming a turn/epoch equation
between two endpoints. The source is recovered from the prior producer issue. -/
theorem readOrigin {K log s turn k t} (run : Machine.Steps K Machine.initial (log.map Entry.event) s)
    (read : Machine.Step K s (.load turn k) t) :
    ∃ src, (sources log)[turn]? = some src ∧ Origin log turn src := by
  obtain ⟨p, post, ⟨⟩, _, _, splitWrite, beforeWrite, write, tail⟩ := locate run (writeBeforeLoad run read)
  have ⟨lane, seen⟩ := TmaPhase.writePredecessor beforeWrite.control write.phase
  obtain ⟨pre, middle, src, a, _, splitIssue, beforeIssue, issue, _⟩ :=
    locate beforeWrite (Machine.mem_control.mp seen)
  have index : turn = (sources pre).length := issue.phase.1.1.trans
    (by simpa [Machine.initial, TmaPhase.initial] using issueCount pre beforeIssue)
  refine ⟨src, ?_, pre, middle, post, lane, ?_, lastWrite run read write tail⟩
  · rw [splitWrite, splitIssue, index]
    simp [sources, Entry.source?, List.append_assoc, List.getElem?_append_right]
  · simp [splitWrite, splitIssue, List.append_assoc]

/-- Any finite prefix consistent with these observed issue operands has a latest
producer write for each actual load; its issued source is the intended item.
No requirement to finish the schedule or drain the ring. -/
def MatchedReads (expected observed : List Nat) : Prop :=
  ∀ {K log s turn k t}, Machine.Steps K Machine.initial (log.map Entry.event) s →
    Machine.Step K s (.load turn k) t → (sources log).IsPrefix observed →
    ∃ src, expected[turn]? = some src ∧ Origin log turn src

theorem of_check {expected observed : List Nat} (h : check expected observed = true) :
    MatchedReads expected observed := by
  intro K log s turn k t run read recorded
  obtain ⟨src, found, origin⟩ := readOrigin run read
  obtain ⟨rest, eq⟩ := recorded
  refine ⟨src, ?_, origin⟩
  rw [(check_iff ..).mp h, ← eq, List.getElem?_append_left (List.getElem?_eq_some_iff.mp found).1]
  exact found

example : check [5, 5, 2] [5, 5, 2] ∧ !check [5, 5, 2] [5, 2, 5] ∧
    !check [5, 5, 2] [5, 2] ∧ !check [5] [5, 5] := by decide

section Controls

private def fill (n src : Nat) : List Entry :=
  [⟨.protocol (.producerWait n), ()⟩, ⟨.protocol (.arm n 0), ()⟩,
   ⟨.protocol (.issue n 0), src⟩, ⟨.protocol (.write n), ()⟩,
   ⟨.protocol (.complete n), ()⟩, ⟨.protocol (.publish n), ()⟩]

private def drain (n : Nat) : List Entry :=
  (List.finRange 32).map (fun l => ⟨.protocol (.consumerWait n l), ()⟩) ++
  [⟨.protocol (.readFirst n), ()⟩, ⟨.load n 0, ()⟩, ⟨.protocol (.readLast n), ()⟩] ++
  (List.finRange 32).map (fun l => ⟨.protocol (.arrive n l), ()⟩) ++ [⟨.protocol (.release n), ()⟩]

/-- Lane zero opens turn 2 after the wrap, then delays its load until the producer
has filled turn 3. Changing the issue operands affects none of these gates. -/
private def delayed (src1 src2 : Nat) : List Entry :=
  fill 0 9 ++ fill 1 src1 ++ drain 0 ++ drain 1 ++ fill 2 src2 ++
    [⟨.protocol (.consumerWait 2 0), ()⟩, ⟨.protocol (.readFirst 2), ()⟩] ++ fill 3 5

private instance (s : Machine.State) (e : Machine.Event) : Decidable (Machine.enabled 1 s e) := by
  cases e with
  | protocol p => cases p <;> unfold Machine.enabled <;> infer_instance
  | load => unfold Machine.enabled; infer_instance

private def replay (s : Machine.State) : (es : List Machine.Event) → Option {t // Machine.Steps 1 s es t}
  | [] => some ⟨s, .nil _⟩
  | e :: es => if h : Machine.enabled 1 s e then
      (replay (Machine.advance s e) es).map fun t => ⟨t.val, .cons ⟨h, rfl⟩ t.property⟩
    else none

-- The wrong source even has the same slot and parity as the intended source,
-- and the two routes cover the same IDs. The observed issue is what tells them apart.
example : check [9, 6, 2, 5] (sources (delayed 6 2)) = true ∧
    check [9, 6, 2, 5] (sources (delayed 2 6)) = false ∧
    slot 2 = slot 6 ∧ phase 2 % 2 = phase 6 % 2 := by decide

set_option maxRecDepth 4096 in
set_option maxHeartbeats 2000000 in
example : ∃ s t,
    Machine.Steps 1 Machine.initial ((delayed 6 2).map Entry.event) s ∧
    Machine.Steps 1 Machine.initial ((delayed 2 6).map Entry.event) s ∧
    Machine.Step 1 s (.load 2 0) t ∧ Origin (delayed 6 2) 2 2 ∧ Origin (delayed 2 6) 2 6 ∧
    ¬ MatchedReads [9, 6, 2, 5] (sources (delayed 2 6)) := by
  let result := replay Machine.initial ((delayed 6 2).map Entry.event)
  have ok : (result.map fun s => decide (Machine.enabled 1 s.val (.load 2 0))) = some true := by decide
  cases eq : result with
  | none => simp [eq] at ok
  | some reached =>
    have read : Machine.Step 1 reached.val (.load 2 0) _ := ⟨by simpa [eq] using ok, rfl⟩
    have wrong : Machine.Steps 1 Machine.initial ((delayed 2 6).map Entry.event) reached.val := reached.property
    obtain ⟨x, goodSrc, goodOrigin⟩ := readOrigin reached.property read
    obtain ⟨y, badSrc, badOrigin⟩ := readOrigin wrong read
    change some 2 = some x at goodSrc
    change some 6 = some y at badSrc
    refine ⟨_, _, reached.property, wrong, read, Option.some.inj goodSrc ▸ goodOrigin,
      Option.some.inj badSrc ▸ badOrigin, ?_⟩
    intro claimed
    obtain ⟨src, eqSrc, pre, middle, post, lane, splitLog, _⟩ := claimed wrong read ⟨[], by simp⟩
    obtain rfl : 2 = src := Option.some.inj eqSrc
    -- No issuing lane selected source 2 for turn 2 in this history.
    let issued : Entry → Option (Nat × Nat)
      | ⟨.protocol (.issue n _), item⟩ => some (n, item)
      | _ => none
    have absent : (2, 2) ∉ (delayed 2 6).filterMap issued := by decide
    exact absent (by simp [splitLog, issued])

end Controls
end Warpdrive.ItemRoute
