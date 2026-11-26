import Warpdrive.Device

/-! Two PTX conformance questions distinct from the ring proof (see Bootstrap.md).
No hardware execution, no claim that different lanes actually get different
answers on a particular device. CUTLASS's first EMPTY convention is explicit. -/
namespace Warpdrive.Bootstrap
open Device

/-- §9.7.15.16: a parity operand must name the current incomplete phase or the
immediately preceding completed phase; phase numbers start at zero. This
captures operand validity, not liveness or which answer a timed poll returns. -/
def NamesPhase (current operand : Nat) : Prop := ∃ target,
  (target = current ∨ target + 1 = current) ∧ target % 2 = operand

theorem firstEmptyUncovered : ¬ NamesPhase 0 1 := by
  rintro ⟨target, eq | prev, parity⟩ <;> omega

theorem reuseOperandValid {s n} (reach : TmaPhase.Reach s) (pc : n = s.producer)
    (issued : n = s.issued) (reused : 2 ≤ n) :
    NamesPhase (s.released (TmaPhase.slot n)) (cursorAt 1 n).2 := by
  obtain ⟨lower,upper⟩ := TmaPhase.producerPollWindow reach pc issued
  refine ⟨TmaPhase.phase n - 1, ?_, ?_⟩
  · unfold TmaPhase.phase at *; omega
  · rw [cursorExact 1 _ (by decide)]; simp [TmaPhase.phase]; omega

theorem fullOperandValid {s n lane} (reach : TmaPhase.Reach s) (pc : n = s.consumer lane)
    (arrived : n = s.arrived lane) : NamesPhase (s.published (TmaPhase.slot n)) (cursorAt 0 n).2 := by
  obtain ⟨lower,upper⟩ := TmaPhase.consumerPollWindow reach pc arrived
  exact ⟨TmaPhase.phase n, by omega, by simp [cursorExact 0 n (by decide), TmaPhase.phase]⟩

/-- Skipping the EMPTY instruction on the first trip to *each physical slot*
needs no acquired release. Its synthetic grant in the upper machine is valid
from init, not evidence of a cross-thread synchronization operation. -/
theorem virginCredit {d s n} (rel : Related d s) (reach : TmaPhase.Reach s)
    (pc : Actors.atPC n d.actors .acquire) (virgin : d.actors.fill.tile < 2) :
    (d.bars.empty (TmaPhase.slot d.actors.fill.tile)).phase.val = 0 ∧ Device.enabled n d (.role .acquire) := by
  have waiting := pc.1
  have hp := rel.actors.grant; have hi := rel.actors.issue
  simp [Actors.Producer.grants, Actors.Producer.issues, waiting] at hp hi
  obtain ⟨upper, _⟩ := TmaPhase.producerPollWindow reach hp.symm hi.symm
  have gen : TmaPhase.phase d.actors.fill.tile = 0 := Nat.div_eq_of_lt virgin
  have releases : s.released (TmaPhase.slot d.actors.fill.tile) = 0 := by omega
  have bit := rel.bars.emptyPhase (TmaPhase.slot d.actors.fill.tile)
  rw [releases] at bit
  refine ⟨bit,pc,?_⟩
  change (d.bars.empty _).phase.val ≠ (cursorAt 1 d.actors.fill.tile).2
  rw [bit, cursorExact 1 _ (by decide), show d.actors.fill.tile / 2 = 0 from gen]; simp

/-- The opt-in reuse lowering, unlike the original witness, avoids the
underspecified phase -1 convention. After the prologue it keeps a real wait. -/
def skipVirginEnabled (n : Nat) (d : State) (a : Action) : Prop := match a with
  | .role .acquire => Actors.atPC n d.actors .acquire ∧
      (d.actors.fill.tile < 2 ∨ Device.waitOK d (Actors.emit d.actors .acquire))
  | _ => Device.enabled n d a

theorem skipVirginRefines {n d s a} (rel : Related d s) (reach : TmaPhase.Reach s)
    (ok : skipVirginEnabled n d a) : Device.enabled n d a := by
  cases a with
  | role op =>
    cases op with
    | acquire =>
      obtain ⟨pc, first | wait⟩ := ok
      · exact (virginCredit rel reach pc first).2
      · exact ⟨pc,wait⟩
    | _ => exact ok
  | _ => exact ok

/-- The producer carries one sticky bit, not an unbounded device trip count.
On a two-stage ring, crossing the last stage of the first lap sets it forever. -/
def wrapped : Nat → Bool
  | 0 => false
  | n + 1 => wrapped n || decide (n % 2 = 1)

theorem wrapped_iff (n : Nat) : wrapped n = true ↔ 2 ≤ n := by
  induction n with
  | zero => decide
  | succ n ih => simp only [wrapped, Bool.or_eq_true, decide_eq_true_eq, ih]; omega

/-- Any EMPTY wait actually reached by this lowering has a current/previous
phase operand. The true first-use grants instead follow from virginCredit. -/
theorem wrappedOperandValid {s n} (reach : TmaPhase.Reach s) (pc : n = s.producer)
    (issued : n = s.issued) (waited : wrapped n = true) :
    NamesPhase (s.released (TmaPhase.slot n)) (cursorAt 1 n).2 :=
  reuseOperandValid reach pc issued ((wrapped_iff n).mp waited)

private def issueOne : List Action := [.role .acquire,.role (.arm 0),.role (.issue 1)]

/-- At a reached FULL transition the same parity operand can give False
before, True after. If a backend exposes per-lane polling at distinct times,
address/phase equality alone cannot prove the guard of a following bra.uni
uniform. The fragment does not specify PTX warp scheduling. -/
theorem mixedSamples : ∃ d, Run 1 initial (issueOne ++ [.write 0,.complete 0]) d ∧
    Device.enabled 1 d (.full 0) ∧ ¬ (d.bars.full 0).wait 0 ∧
    ((Device.advance d (.full 0)).bars.full 0).wait 0 := by
  let cmds := issueOne ++ [.write 0,.complete 0]
  let d := cmds.foldl Device.advance initial
  have ok : Device.replay 1 initial cmds = some d := by rfl
  exact ⟨d,replay_sound ok,by decide,by decide,by decide⟩

private def finish (n : Nat) : List Action := [.write n,.complete n,.full (TmaPhase.slot n)]
private def retire (n : Nat) : List Action :=
  (List.finRange 32).map (fun l => .role (.consume l)) ++ [.role .first,.role .last] ++
  (List.finRange 32).map (fun l => .role (.arrive l)) ++ [.empty (TmaPhase.slot n)]

/-- Accepted physical run: both copies outstanding, out-of-issue-order
completion, every EMPTY ticket, then a same-slot overwrite on the third tile. -/
private def wraps := issueOne ++ issueOne ++ finish 1 ++ finish 0 ++ retire 0 ++ retire 1 ++ issueOne ++ finish 2

set_option maxRecDepth 8192 in
set_option maxHeartbeats 2000000 in
theorem physicalWrap : ∃ d, Run 3 initial wraps d ∧
    payloadTrace initial wraps = [.write 1,.write 0,.readFirst 0,.readLast 0,.readFirst 1,.readLast 1,.write 2] := by
  let d := wraps.foldl Device.advance initial
  have ok : Device.replay 3 initial wraps = some d := by rfl
  exact ⟨d,replay_sound ok,by decide⟩

/-- A different stage can finish first, but duplicate callbacks and an EMPTY
with only 31 tickets cannot masquerade as a legal run. -/
example : (Device.replay 1 initial (issueOne ++ [.write 0,.write 0])).isNone := by decide
set_option maxRecDepth 4096 in
example : (Device.replay 1 initial (issueOne ++ finish 0 ++
    ((List.finRange 32).drop 1).flatMap (fun l => [.role (.consume l),.role (.arrive l)]) ++ [.empty 0])).isNone := by decide

end Warpdrive.Bootstrap
