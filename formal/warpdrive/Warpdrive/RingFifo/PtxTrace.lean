import Warpdrive.RingFifo.PtxLoop

/-! Lift the completed local-turn theorem to finite prefixes of arbitrary length. The
specification replays only the FIFO cursor and wrapped bit (and the lane's choices),
not countdown, address temporaries, branch predicates, or payload data registers. -/
namespace Warpdrive.RingFifo.PtxTrace
open PtxInt PtxCursor PtxEvents PtxLoop

/-- A sequence of completed per-lane turns. Only a taken decoded backedge can enter
another turn. The prefix can stop at either exit or backedge, including before any turn. -/
inductive Turns (r : Role) : Regs → List (Choices × List Event) → Regs → Prop where
  | nil (s) : Turns r s [] s
  | cons {s o t rest last} : turn reuse r o s = some t → (rest ≠ [] → t.again = true) →
      Turns r t.regs rest last → Turns r s ((o, t.events) :: rest) last

structure Cursor where
  base : Nat
  position : Nat × Nat
  wrapped : Bool
  deriving DecidableEq, Repr

def header (r : Role) (s : Regs) : Cursor := ⟨(s.r 1).toNat, nats (r.profile.cursor s), s.p 19⟩

def Cursor.Valid (c : Cursor) : Prop := c.base + 32 ≤ 2^32 ∧ c.position.1 < 2 ∧ c.position.2 < 2

def Cursor.step (c : Cursor) (r : Role) : Cursor := {c with
  position := advance 2 c.position.1 c.position.2
  wrapped := c.wrapped || decide (r = .producer ∧ c.position.1 + 1 = 2)}

def Cursor.events (c : Cursor) (r : Role) (o : Choices) : List Event :=
  let site (k : Point) := k.operands c.base c.position.1 c.position.2
  (marks r c.wrapped o).map fun m => match m with
    | .poll k => .polls o.failedPolls (site k) | .issue k => .issued (site k) | .fence => .proxyFence

def replay (r : Role) (c : Cursor) : List Choices → List (List Event) × Cursor
  | [] => ([],c)
  | o :: rest => let (logs,last) := replay r (c.step r) rest; (c.events r o :: logs, last)

private theorem stepValid (r : Role) {c : Cursor} (hc : c.Valid) : (c.step r).Valid := by
  obtain ⟨base,i,p⟩ := hc
  refine ⟨base, ?_⟩
  simp only [Cursor.step, advance]
  split <;> simp_all <;> omega

private theorem traceAt (r : Role) (s : Regs) (o : Choices) :
    (marks r (s.p 19) o).map (eventFor s o) = (header r s).events r o := by
  cases r with
  | producer =>
    cases hw : s.p 19 <;> cases ha : o.elected 7 <;> cases hc : o.elected 9 <;>
      simp [Cursor.events, header, marks, hw, ha, hc, eventFor, expected, Point.index, Point.operands,
        Role.profile, Profile.cursor, nats]
  | consumer => rfl

/-- For any number of completed turns, the exact local issue traces and final carried
state equal a replay on the mathematical FIFO cursor, using the *initial* arena base.
This is a prefix property, not a bound on retries and not a proof that the kernel exits. -/
theorem prefixReplay {r : Role} {s last : Regs} {log : List (Choices × List Event)}
    (run : Turns r s log last) (valid : (header r s).Valid) :
    (log.map Prod.snd, header r last) = replay r (header r s) (log.map Prod.fst) := by
  induction run with
  | nil => rfl
  | @cons s o t rest last ran _ _ ih =>
    have snap := reuseTurn r o s valid.1 valid.2.1 valid.2.2
    rw [ran] at snap
    have result := Option.some.inj snap
    have base := congrArg View.base result
    have pos := congrArg View.cursor result
    have flag := congrArg View.wrapped result
    have events : t.events = (header r s).events r o := (congrArg View.events result).trans (traceAt r s o)
    have next : header r t.regs = (header r s).step r := by
      cases r <;> simp_all only [header, Cursor.step, Role.profile, Profile.cursor, view, nextWrapped, nats,
        View.mk.injEq, and_true, true_and, reduceCtorEq, false_and, decide_false, Bool.or_false]
    have cont := ih (next ▸ stepValid r valid)
    simp only [List.map_cons, replay, ← next, ← cont, events]

#print axioms prefixReplay

end Warpdrive.RingFifo.PtxTrace
