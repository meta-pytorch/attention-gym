import Warpdrive.JoinCounter
import Warpdrive.JoinRing

/-! Schedule one independent pending-count register per stage, alongside the
role-local ring actions. Only the register's number enables EMPTY. The
logical all-readers join is a conclusion of the forward simulation. -/
namespace Warpdrive.CountRing

variable {R : Type} [DecidableEq R] {d : Nat}

def enabled (p : Fin d → Nat) (s : JoinRing.State R d) (c : JoinRing.Command R d) :=
  JoinCounter.enabled (p c.stage) (s.slots c.stage) c.op ∧ match c.op with
    | .take => s.producer.stage = c.stage
    | .acquire r => (s.reader r).stage = c.stage
    | _ => True

def tick (n : Nat) (p : Fin d → Nat) (c : JoinRing.Command R d) := fun j =>
  if j = c.stage then JoinCounter.update n (p j) c.op else p j

inductive Run (b : JoinCounter.Binding R) :
    (Fin d → Nat) → JoinRing.State R d → List (JoinRing.Event R d) → (Fin d → Nat) → JoinRing.State R d → Prop where
  | stop (p s) : Run b p s [] p s
  | step {p s c es q t} : enabled p s c → Run b (tick b.members.length p c) (JoinRing.advance s c) es q t →
      Run b p s (JoinRing.label s c :: es) q t

structure Represents (b : JoinCounter.Binding R) (p : Fin d → Nat) (s : JoinRing.State R d) : Prop where
  window : ∀ j, Fanout.Window (s.slots j)
  count : ∀ j, p j = JoinCounter.pending b (s.slots j)

omit [DecidableEq R] in
theorem Represents.allow {b : JoinCounter.Binding R} {s p} (r : Represents (d := d) b p s)
    {c} (h : enabled p s c) : JoinRing.enabled s c :=
  ⟨(JoinCounter.guards (r.count c.stage)).mp h.1,h.2⟩

theorem Represents.step [Inhabited R] {b : JoinCounter.Binding R} {s p} (r : Represents (d := d) b p s)
    {c} (h : enabled p s c) : Represents b (tick b.members.length p c) (JoinRing.advance s c) := by
  have w' := (Fanout.Run.step (r.allow h).1 (Fanout.Run.stop _) : Fanout.Joined _ _ _).window (r.window c.stage)
  constructor <;> intro j <;> by_cases same : j = c.stage
  · subst j; simpa only [JoinRing.advance,if_pos rfl] using w'
  · simpa only [JoinRing.advance,if_neg same] using r.window j
  · subst j; simpa only [tick,JoinRing.advance,if_pos rfl] using
      JoinCounter.preserves b (r.window c.stage) (r.count c.stage) h.1
  · simpa only [tick,JoinRing.advance,if_neg same] using r.count j

theorem Run.refines [Inhabited R] {b : JoinCounter.Binding R} {s p xs q t} (run : Run (d := d) b p s xs q t)
    (r : Represents b p s) : JoinRing.Run s xs t ∧ Represents b q t := by
  induction run with
  | stop => exact ⟨.stop _,r⟩
  | step h _ ih => obtain ⟨suffix,final⟩ := ih (r.step h); exact ⟨.step (r.allow h) suffix,final⟩

theorem Run.project [Inhabited R] [NeZero d] {b : JoinCounter.Binding R} {es q t}
    (run : Run b (fun _ => b.members.length) (JoinRing.initial (d := d)) es q t) :
    JoinRing.Run JoinRing.initial es t ∧ Represents b q t :=
  run.refines ⟨fun _ => Fanout.invariant (Fanout.Run.stop _), fun _ => by
    symm; apply List.length_filter_eq_length_iff.mpr; intros; rfl⟩

end Warpdrive.CountRing
