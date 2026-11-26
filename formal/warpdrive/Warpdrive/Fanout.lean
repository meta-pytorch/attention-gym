import Warpdrive.Parity
import Warpdrive.Protocol

/-! One physical stage shared by *all* joined consumers. Each member advances
independently; they need not read disjoint locations. A member can stand for
one thread ticket, one converged warp ticket, or one asynchronous completion.
Returning is the end of that member's use, not merely an instruction issue.
The two barrier objects are distinct; only successful polls are shown. Payload
effects refer to one physical cell at a time, so fills of unrelated cells are
not assumed atomic. This is a stage protocol, not a proof of a PTX decoder. -/
namespace Warpdrive.Fanout

structure State (R : Type) where
  taken : Nat := 0
  issued : Nat := 0
  written : Nat := 0
  published : Nat := 0
  released : Nat := 0
  acquired : R → Nat := fun _ => 0
  returned : R → Nat := fun _ => 0

inductive Action (R : Type) where
  | take | issue | write | publish | acquire (r : R) | read (r : R) | give (r : R) | release
  deriving DecidableEq, Repr

variable {R : Type}

def initial : State R := {}

/-- `counts` is a mask only so that the *same* machine can exhibit the
short-count mutant. The theorems use all declared members. First-use credit
skips the virgin EMPTY poll, instead of assuming a phase −1. -/
def enabled (counts : R → Prop) (s : State R) : Action R → Prop
  | .take => s.taken = s.published ∧ (s.taken = 0 ∨ s.released % 2 ≠ (s.taken + 1) % 2)
  | .issue => s.issued < s.taken
  | .write => s.written < s.issued
  | .publish => s.published < s.written
  | .acquire r => s.acquired r = s.returned r ∧ s.published % 2 ≠ s.acquired r % 2
  | .read r | .give r => s.returned r < s.acquired r
  | .release => ∀ r, counts r → s.released < s.returned r

def advance [DecidableEq R] (s : State R) : Action R → State R
  | .take => {s with taken := s.taken + 1}
  | .issue => {s with issued := s.issued + 1}
  | .write => {s with written := s.written + 1}
  | .publish => {s with published := s.published + 1}
  | .acquire r => {s with acquired := fun q => s.acquired q + if q = r then 1 else 0}
  | .read _ => s
  | .give r => {s with returned := fun q => s.returned q + if q = r then 1 else 0}
  | .release => {s with released := s.released + 1}

/-- A generation label records the identity established by the machine. It is
not inspected by a parity wait. Read occurrences can repeat within a lease. -/
structure Event (R : Type) where
  op : Action R
  gen : Nat
  deriving DecidableEq, Repr

def label (s : State R) (op : Action R) : Event R := ⟨op, match op with
  | .take => s.taken | .issue => s.issued | .write => s.written | .publish => s.published
  | .release => s.released | .acquire r => s.acquired r | .read r | .give r => s.returned r⟩

inductive Run [DecidableEq R] (counts : R → Prop) : State R → List (Event R) → State R → Prop where
  | stop (s) : Run counts s [] s
  | step {s op es final} : enabled counts s op → Run counts (advance s op) es final →
      Run counts s (label s op :: es) final

abbrev Joined [DecidableEq R] := Run (fun _ : R => True)

structure Window (s : State R) : Prop where
  emptyFull : s.released ≤ s.published
  fullWrite : s.published ≤ s.written
  writeIssue : s.written ≤ s.issued
  issueTake : s.issued ≤ s.taken
  oneLap : s.taken ≤ s.released + 1
  joined : ∀ r, s.released ≤ s.returned r
  ticket : ∀ r, s.returned r ≤ s.acquired r
  granted : ∀ r, s.acquired r ≤ s.published

theorem Window.writeTake {s : State R} (w : Window s) : s.written ≤ s.taken := Nat.le_trans w.writeIssue w.issueTake

private theorem start : Window (initial : State R) := by constructor <;> simp [initial]

/-- The producer can use this slot once, not lap a delayed consumer. -/
theorem producerExact {s : State R} (w : Window s) (h : enabled (fun _ => True) s .take) :
    s.released = s.taken := by
  obtain ⟨_,_,_,_,_,_,_,_⟩ := w
  obtain ⟨full, zero | bit⟩ := h <;> omega

/-- A successful reader wait names exactly one new publication, not an old
phase with the same bit. This is per member, not per role in trace order. -/
theorem readerExact {s : State R} (w : Window s) {r : R} (h : enabled (fun _ => True) s (.acquire r)) :
    s.published = s.acquired r + 1 ∧ s.released = s.acquired r := by
  have := w.joined r; have := w.granted r; have := w.oneLap; have := w.fullWrite; have := w.writeTake
  obtain ⟨ticket,bit⟩ := h; omega

private theorem preserve [DecidableEq R] [Inhabited R] {s : State R} (w : Window s) {op : Action R}
    (h : enabled (fun _ => True) s op) : Window (advance s op) := by
  cases op with
  | take =>
    have eq := producerExact w h
    exact { w with issueTake := Nat.le.step w.issueTake, oneLap := by simp [advance,eq] }
  | issue => exact {w with writeIssue := Nat.le.step w.writeIssue, issueTake := h}
  | write => exact {w with fullWrite := Nat.le.step w.fullWrite, writeIssue := h}
  | publish =>
    exact { w with emptyFull := Nat.le.step w.emptyFull, fullWrite := h,
                   granted := fun r => Nat.le.step (w.granted r) }
  | acquire r =>
    have eq := (readerExact w h).1
    refine { w with ticket := ?_, granted := ?_ }
    · intro q; have := w.ticket q
      by_cases e : q = r <;> simp [advance,e] at * <;> omega
    · intro q; by_cases e : q = r
      · simp [advance,e,eq]
      · simpa [advance,e] using w.granted q
  | read => exact w
  | give r =>
    refine { w with joined := ?_, ticket := ?_ }
    · intro q; by_cases e : q = r <;> simp [advance,e] <;> first | exact w.joined _ | exact Nat.le.step (w.joined _)
    · intro q; by_cases e : q = r <;> simp [advance,e,w.ticket]; exact h
  | release =>
    have credit := h default trivial
    have := w.ticket default; have := w.granted default
    exact {w with emptyFull := by simp only [advance]; omega, oneLap := Nat.le.step w.oneLap,
                  joined := fun r => h r trivial}

theorem Run.window [DecidableEq R] [Inhabited R] {s es t} (run : Joined (R := R) s es t) (w : Window s) : Window t := by
  induction run with | stop => exact w | step h _ ih => exact ih (preserve w h)

theorem invariant [DecidableEq R] [Inhabited R] {es t} (run : Joined (R := R) initial es t) : Window t := run.window start

/-- When even one member is using the stage, the producer has no pending
write to this cell. No constraint orders this member's reads with peer reads. -/
theorem heldExcludesWrite {s : State R} (w : Window s) {r : R} (held : s.returned r < s.acquired r) :
    ¬ enabled (fun _ => True) s .write := by
  have := w.joined r; have := w.granted r; have := w.fullWrite; have := w.oneLap
  have := w.issueTake; change ¬ s.written < s.issued; omega

end Warpdrive.Fanout
