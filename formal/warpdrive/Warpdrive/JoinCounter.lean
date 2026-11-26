import Warpdrive.Fanout

/-! Bridge one physical EMPTY pending count to the joined ticket set for an
arbitrary finite role binding. The register never stores ticket identities.
Each .give must really be one return by that bound participant, and no raw
arrivals may target the barrier. An async ticket is paid at completion. -/
namespace Warpdrive.JoinCounter
open Fanout (State Action Window)

structure Binding (R : Type) where
  members : List R
  unique : members.Nodup
  total : ∀ r, r ∈ members

def Binding.lanes (n : Nat) : Binding (Fin n) where
  members := List.finRange n
  unique := by
    rw [List.Nodup, List.pairwise_iff_getElem]; intro i j hi hj lt eq
    have h := congrArg Fin.val eq; simp only [List.getElem_finRange] at h; exact Nat.ne_of_lt lt h
  total := by intro r; simp [List.finRange,List.mem_ofFn]

/-- Add one independently completing async side. `none` is the dedicated
completion ticket, not a lane that happened to issue its instruction. -/
def Binding.withCompletion (b : Binding R) : Binding (Option R) where
  members := none :: b.members.map some
  unique := by
    simp only [List.nodup_cons,List.mem_map,Option.some_ne_none,and_false,exists_false,not_false_eq_true,true_and]
    apply List.pairwise_map.mpr
    exact b.unique.imp (fun h eq => h (Option.some.inj eq))
  total := by intro r; cases r <;> simp [b.total]

private def owed (b : Binding R) (s : State R) := b.members.filter (fun r => s.returned r ≤ s.released)

def pending (b : Binding R) (s : State R) := (owed b s).length

theorem zero_iff (b : Binding R) (s : State R) : pending b s = 0 ↔ ∀ r, s.released < s.returned r := by
  simp [pending,owed,List.length_eq_zero_iff,List.filter_eq_nil_iff,b.total]

private theorem paid [DecidableEq R] (b : Binding R) {s : State R} (w : Window s) {r}
    (h : Fanout.enabled (fun _ => True) s (.give r)) :
    pending b (Fanout.advance s (.give r)) + 1 = pending b s := by
  have lower := w.joined r; have upper := w.granted r; have cap := w.oneLap
  have := w.fullWrite; have := w.writeTake
  change s.returned r < s.acquired r at h
  have eq : s.returned r = s.released := by omega
  have mem : r ∈ owed b s := by simp [owed,eq,b.total]
  have nd : (owed b s).Nodup := List.Pairwise.filter (fun r => decide (s.returned r ≤ s.released)) b.unique
  have erased : owed b (Fanout.advance s (.give r)) = (owed b s).erase r := by
    rw [nd.erase_eq_filter]; unfold owed; rw [List.filter_filter]; apply List.filter_congr
    intro other _; by_cases same : other = r
    · subst other; simp [Fanout.advance,eq]
    · simp [Fanout.advance,same]
  have pos := List.length_pos_of_mem mem
  simp only [pending,erased,List.length_erase_of_mem mem]; omega

/-- A register reset restores the original count, not the number of one
role's lanes or the number of entries still missing on the old phase. -/
private theorem reset [DecidableEq R] (b : Binding R) {s : State R} (w : Window s) :
    pending b (Fanout.advance s .release) = b.members.length := by
  unfold pending owed; apply List.length_filter_eq_length_iff.mpr
  intro r _; have := w.ticket r; have := w.granted r; have := w.oneLap; have := w.writeTake; have := w.fullWrite
  simp [Fanout.advance]; omega

/-- Device guard for EMPTY is solely numeric. Other operations retain the
local protocol guards of Fanout, including cyclic parity, not a reads log. -/
def enabled (p : Nat) (s : State R) : Action R → Prop
  | .release => p = 0
  | op => Fanout.enabled (fun _ => True) s op

def update (total pending : Nat) : Action R → Nat
  | .give _ => pending-1 | .release => total | _ => pending

theorem guards {b : Binding R} {s : State R} {p op} (rel : p = pending b s) :
    enabled p s op ↔ Fanout.enabled (fun _ => True) s op := by
  cases op <;> try rfl
  simp [enabled,Fanout.enabled,rel,zero_iff]

theorem preserves [DecidableEq R] (b : Binding R) {s : State R} (w : Window s)
    {p op} (rel : p = pending b s) (ok : enabled p s op) :
    update b.members.length p op = pending b (Fanout.advance s op) := by
  cases op with
  | give r => have delta := paid b w ok; simp [update]; omega
  | release => exact (reset b w).symm
  | _ => exact rel

inductive Run [DecidableEq R] (b : Binding R) : Nat → State R → List (Fanout.Event R) → Nat → State R → Prop where
  | stop (p s) : Run b p s [] p s
  | step {p s op rest q t} : enabled p s op → Run b (update b.members.length p op) (Fanout.advance s op) rest q t →
      Run b p s (Fanout.label s op :: rest) q t

/-- Reads may be interleaved across roles. For *every* physical run infer
the all-participant join, never assuming it as the register's enabling guard. -/
theorem Run.projects [DecidableEq R] [Inhabited R] {b : Binding R} {es p t}
    (run : Run b b.members.length Fanout.initial es p t) : Fanout.Joined Fanout.initial es t ∧ p = pending b t := by
  have lift {n s pre q u} (part : Run b n s pre q u) (w : Window s) (rel : n = pending b s) :
      Fanout.Joined s pre u ∧ q = pending b u := by
    induction part with
    | stop => exact ⟨.stop _,rel⟩
    | step ok _ ih =>
      have allow := (guards rel).mp ok
      have next := (Fanout.Run.step allow (Fanout.Run.stop _) : Fanout.Joined _ _ _).window w
      obtain ⟨suffix, up⟩ := ih next (preserves b w rel ok)
      exact ⟨.step allow suffix,up⟩
  exact lift run (Fanout.invariant (Fanout.Run.stop _)) (by symm; apply List.length_filter_eq_length_iff.mpr; intros; rfl)

end Warpdrive.JoinCounter
