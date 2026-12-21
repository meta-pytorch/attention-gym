import Warpdrive.SysComm.Proof

/-! Replay the very same guards and updates as the statement, including on bad paths. -/
namespace Warpdrive.SysComm.Controls
open Action

abbrev Script := List (Nat × Action)

def play (s : State) : Script → State
  | [] => s
  | (i,e) :: rest => play (run s i e) rest

def legal (d n : Nat) (p : Plan) (s : State) : Script → Prop
  | [] => True
  | (i,e) :: rest => Can d n p s i e ∧ legal d n p (run s i e) rest

theorem replay {d n : Nat} {p : Plan} {s : State} (r : Reachable d n p s)
    (xs : Script) (h : legal d n p s xs) : Reachable d n p (play s xs) := by
  induction xs generalizing s with
  | nil => exact r
  | cons a xs ih => exact ih (r.step h.1) h.2

def send (i : Nat) : Script := [(i, issue), (i, writeX), (i, writeY), (i, publish)]
def recv (i : Nat) : Script := [(i, readX), (i, readY), (i, release)]

/-- An actual write to X, then an executed conflicting read without payload order.
The flag was observed, and the first sample even returned the right value. -/
def ReadRace (p : Plan) : Prop :=
  ∃ s, Reachable 1 1 p s ∧ (s.slot 0).x = 1 ∧ Can 1 1 p s 0 .readX ∧
    ¬ Ordered p (s.slot 0) .readX ∧ Reachable 1 1 p (run s 0 .readX) ∧
    ((run s 0 .readX).slot 0).a = 1

theorem readRace (p : Plan) (bad : ¬ (Sync p.ready ∧ ObservesStore p ∧ IntoPayload p p.beforeLoad)) :
    ReadRace p := by
  have r := replay (d := 1) (n := 1) (p := p) .init (send 0) (by
    simp [send, legal, Can, AtCursor, Enabled, run, advance])
  have can : Can 1 1 p (play {} (send 0)) 0 .readX := by
    simp [send, play, Can, AtCursor, Enabled, run, advance]
  exact ⟨_, r, rfl, can, fun h => bad ((h (by decide)).2), r.step can, rfl⟩

theorem senderGpu : ReadRace { payload := .generic, ready := { store := .gpu } } := by
  apply readRace; simp [Sync, MorallyStrong]

theorem receiverGpu : ReadRace { payload := .generic, ready := { load := .gpu } } := by
  apply readRace; simp [Sync, MorallyStrong]

theorem bareRelaxed : ReadRace { payload := .generic, ready := { release := .relaxed } } := by
  apply readRace; simp [Sync]

theorem missingLoadFence : ReadRace { payload := .async, beforeLoad := false } := by
  apply readRace; simp [IntoPayload]

/-- READY between the two destination beats. The consumer actually retires (1,0),
not (1,1); the late write to Y then conflicts with that read. -/
def Early (drain : Drain) : Prop :=
  let p : Plan := { payload := .async, drain }
  ∃ s, Reachable 1 1 p s ∧ s.out = [(0,1,0)] ∧ Can 1 1 p s 0 .writeY ∧
    ¬ Ordered p (s.slot 0) .writeY ∧ Reachable 1 1 p (run s 0 .writeY)

theorem early (drain : Drain) (bad : drain ≠ .full) : Early drain := by
  let p : Plan := { payload := .async, drain }
  have r := replay (d := 1) (n := 1) (p := p) .init
    ([(0, issue), (0, writeX), (0, publish)] ++ recv 0) (by
      simp [recv, legal, Can, AtCursor, Enabled, run, advance, ObservesStore, p, bad])
  refine ⟨_, r, rfl, ?_, ?_, r.step ?_⟩
  all_goals simp [recv, play, Can, AtCursor, Enabled, run, advance, Ordered, WriteOrdered]

theorem omittedWait : Early .omitted := early _ (by decide)
theorem readOnlyWait : Early .sourceOnly := early _ (by decide)

/-- The reader holds X. A second write to X on the same slot lands before FREE;
Y then changes too, so the consumer actually retires a torn item. -/
theorem skippedFree :
    let p : Plan := { payload := .generic, waitFree := false }
    ∃ s, Reachable 1 2 p s ∧ (s.slot 0).rx = 1 ∧ (s.slot 0).free = 0 ∧
      Can 1 2 p s 0 .writeX ∧ ¬ Ordered p (s.slot 0) .writeX ∧
      ∃ t, Reachable 1 2 p t ∧ t.out = [(0,1,2)] := by
  intro p
  have r := replay (d := 1) (n := 2) (p := p) .init (send 0 ++ [(0, readX), (0, issue)]) (by
    simp [send, legal, Can, AtCursor, Enabled, run, advance, p])
  have t := replay r [(0, writeX), (0, writeY), (0, readY), (0, release)] (by
    simp [send, play, legal, Can, AtCursor, Enabled, run, advance])
  refine ⟨_, r, rfl, rfl, ?_, ?_, _, t, rfl⟩
  all_goals simp [send, play, Can, AtCursor, Enabled, run, advance, Ordered, WriteOrdered, p]

/-- Even a correctly counted FREE does not order the next write if its scope or
its generic-to-async bridge is lost. -/
def RefillRace (p : Plan) : Prop :=
  ∃ s, Reachable 1 2 p s ∧ (s.slot 0).rx = 1 ∧ (s.slot 0).returned = 1 ∧
    Can 1 2 p s 0 .writeX ∧ ¬ Ordered p (s.slot 0) .writeX ∧
    Reachable 1 2 p (run s 0 .writeX) ∧ ((run s 0 .writeX).slot 0).x = 2

theorem refillRace (p : Plan) (bad : ¬ (Sync p.free ∧ IntoPayload p p.beforeStore)) :
    RefillRace p := by
  have r := replay (d := 1) (n := 2) (p := p) .init (send 0 ++ recv 0 ++ [(0, issue)]) (by
    simp [send, recv, legal, Can, AtCursor, Enabled, run, advance])
  refine ⟨_, r, rfl, rfl, ?_, fun h => bad (h.2 (by decide)).2.2, r.step ?_, rfl⟩
  all_goals simp [send, recv, play, Can, AtCursor, Enabled, run, advance]

theorem missingStoreFence : RefillRace { payload := .async, beforeStore := false } := by
  apply refillRace; simp [IntoPayload]

theorem freeCluster : RefillRace { payload := .generic, free := { store := .cluster } } := by
  apply refillRace; simp [Sync, MorallyStrong]

theorem freeCta : RefillRace { payload := .generic, free := { load := .cta } } := by
  apply refillRace; simp [Sync, MorallyStrong]

theorem barePoll : RefillRace { payload := .generic, free := { acquire := .relaxed } } := by
  apply refillRace; simp [Sync]

theorem wrap : ∃ s, Reachable 1 2 (managed .generic .fenced .fenced) s ∧
    s.out = [(0,1,1), (0,2,2)] ∧ (s.slot 0).free = 2 := by
  refine ⟨_, replay .init (send 0 ++ recv 0 ++ send 0 ++ recv 0) ?_, rfl, rfl⟩
  simp [send, recv, legal, Can, AtCursor, Enabled, run, advance]

theorem outOfOrder :
    let p := managed .async .direct .direct
    ∃ s, Reachable 2 2 p s ∧ (s.slot 0).issued = 1 ∧ (s.slot 0).y = 0 ∧ (s.slot 1).ready = 1 ∧
      ∃ t, Reachable 2 2 p t ∧ t.out = [(0,1,1), (1,1,1)] := by
  intro p
  have r := replay (d := 2) (n := 2) (p := p) .init ([(0, issue)] ++ send 1) (by
    simp [send, legal, Can, AtCursor, Enabled, run, advance])
  have t := replay r ([(0, writeX), (0, writeY), (0, publish)] ++ recv 0 ++ recv 1) (by
    simp [send, recv, play, legal, Can, AtCursor, Enabled, run, advance])
  exact ⟨_, r, rfl, rfl, rfl, _, t, rfl⟩

end Warpdrive.SysComm.Controls
