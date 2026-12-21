import Std

/-! # One directed symmetric-memory ring between two different GPUs

Statement only. See SysCommContract.md for the PTX 9.5 interpretation and exclusions.
Each slot has an independent issuing context. Issue and retirement follow FIFO cursors;
store beats and publication on distinct slots may complete in either order. Poll failures
stutter. Only the successful signal read is represented, reading the current epoch.
-/
namespace Warpdrive.SysComm

inductive Scope | cta | cluster | gpu | sys deriving DecidableEq
inductive Proxy | generic | async deriving DecidableEq
inductive Pattern | direct | fenced | relaxed deriving DecidableEq
inductive Drain | full | sourceOnly | omitted deriving DecidableEq

/-- A direct release/acquire or a relaxed operation with a preceding/following fence
of the same scope. Same aligned generic word and complete overlap by construction. -/
structure Link where
  store : Scope := .sys
  load : Scope := .sys
  release : Pattern := .direct
  acquire : Pattern := .direct

/-- §§8.5, 8.7, 8.9.2: for a reads-from pair here only system scope includes the peer. -/
def MorallyStrong (l : Link) := l.store = .sys ∧ l.load = .sys

/-- §§8.8, 8.9.4: bare relaxed access can observe the epoch without synchronizing. -/
def Sync (l : Link) := MorallyStrong l ∧ l.release ≠ .relaxed ∧ l.acquire ≠ .relaxed

structure Plan where
  payload : Proxy
  ready : Link := {}
  free : Link := {}
  drain : Drain := .full
  beforeLoad : Bool := true
  beforeStore : Bool := true
  waitFree : Bool := true

/-- Full observation includes the implicit proxy fence (§9.7.10.28.2). Generic stores
are synchronous. The receiving bulk load always completes before FREE. -/
def ObservesStore (p : Plan) := p.payload = .generic ∨ p.drain = .full

def IntoPayload (p : Plan) (fence : Bool) := p.payload = .generic ∨ fence = true

/-- Item identity is (slot, one-based lap). The two physical cells carry independent
version tags; 0 is unwritten. x/y change only on actual write beats; rx/ry count read
beats, a/b remember their results. issued is the slot-local producer cursor. -/
structure Slot where
  issued : Nat := 0
  -- Signal snapshots at issue (used only if waiting) and first read, not later pad values.
  returned : Nat := 0
  seen : Nat := 0
  x : Nat := 0
  y : Nat := 0
  ready : Nat := 0
  rx : Nat := 0
  ry : Nat := 0
  a : Nat := 0
  b : Nat := 0
  free : Nat := 0

inductive Action | issue | writeX | writeY | publish | readX | readY | release
  deriving DecidableEq

/-- Each operation has two ordered beats in this projection. readX includes the
successful READY poll; readY includes load completion observation. Neither read tests
payload freshness. The store drain is local to this issuer, not a global drain. -/
def Enabled (p : Plan) (v : Slot) : Action → Prop
  | .issue => v.ready = v.issued ∧ (p.waitFree = true → v.free = v.issued)
  | .writeX => v.x < v.issued
  | .writeY => v.y < v.x
  | .publish => v.ready < v.issued ∧ (ObservesStore p → v.y = v.issued)
  | .readX => v.rx = v.free ∧ v.ready = v.free + 1
  | .readY => v.ry < v.rx
  | .release => v.free < v.ry

def advance (v : Slot) : Action → Slot
  | .issue => { v with issued := v.issued + 1, returned := v.free }
  | .writeX => { v with x := v.x + 1 }
  | .writeY => { v with y := v.y + 1 }
  | .publish => { v with ready := v.issued }
  | .readX => { v with rx := v.rx + 1, a := v.x, seen := v.ready }
  | .readY => { v with ry := v.ry + 1, b := v.y }
  | .release => { v with free := v.free + 1 }

abbrev Sample := Nat × Nat × Nat

structure State where
  sent : Nat := 0
  taken : Nat := 0
  slot : Nat → Slot := fun _ => {}
  out : List Sample := []

def AtCursor (d n : Nat) (s : State) (i : Nat) : Action → Prop
  | .issue => s.sent < n ∧ i = s.sent % d
  | .readX | .readY | .release => s.taken < n ∧ i = s.taken % d
  | _ => True

def Can (d n : Nat) (p : Plan) (s : State) (i : Nat) (e : Action) :=
  i < d ∧ AtCursor d n s i e ∧ Enabled p (s.slot i) e

def run (s : State) (i : Nat) (e : Action) : State :=
  let v := s.slot i
  { slot := fun j => if j = i then advance v e else s.slot j
    sent := if e = .issue then s.sent + 1 else s.sent
    taken := if e = .release then s.taken + 1 else s.taken
    out := if e = .release then s.out ++ [(i, v.a, v.b)] else s.out }

inductive Reachable (d n : Nat) (p : Plan) : State → Prop where
  | init : Reachable d n p {}
  | step {s i e} : Reachable d n p s → Can d n p s i e → Reachable d n p (run s i e)

/-! Conflict order at the next actual beat. The counters summarize *all* prior accesses
on this physical cell, not just the last adjacent event in the interleaving. Weak payload
operations get no moral-strength exemption. See SysCommContract.md for proxy composition. -/

def ReadOrdered (p : Plan) (seen writes : Nat) :=
  writes > 0 → writes ≤ seen ∧ Sync p.ready ∧ ObservesStore p ∧ IntoPayload p p.beforeLoad

def WriteOrdered (p : Plan) (v : Slot) (writes reads : Nat) :=
  (writes > 0 → writes ≤ v.ready ∧ ObservesStore p) ∧
  (reads > 0 → reads ≤ v.returned ∧ p.waitFree = true ∧ Sync p.free ∧ IntoPayload p p.beforeStore)

def Ordered (p : Plan) (v : Slot) : Action → Prop
  | .readX => ReadOrdered p v.ready v.x
  | .readY => ReadOrdered p v.seen v.y
  | .writeX => WriteOrdered p v v.x v.rx
  | .writeY => WriteOrdered p v v.y v.ry
  | _ => True

def expected (d k : Nat) : Sample := (k % d, k / d + 1, k / d + 1)

structure Safe (d n : Nat) (p : Plan) (s : State) : Prop where
  ordered : ∀ i e, Can d n p s i e → Ordered p (s.slot i) e
  reuse : ∀ i, Can d n p s i .issue → (s.slot i).free = (s.slot i).issued
  window : ∀ i, (s.slot i).free ≤ (s.slot i).issued ∧ (s.slot i).issued ≤ (s.slot i).free + 1
  complete : ∀ i, Can d n p s i .readX → (s.slot i).y = (s.slot i).free + 1
  intact : ∀ i, Can d n p s i .release → (i, (s.slot i).a, (s.slot i).b) = expected d s.taken
  delivered : s.out = (List.range s.taken).map (expected d)
  bound : s.taken ≤ n ∧ s.sent ≤ n

def managed (mode : Proxy) (rel acq : Pattern) : Plan :=
  let link : Link := { release := rel, acquire := acq }
  { payload := mode, ready := link, free := link }

/-- All finite prefixes, and at least one complete execution for every trip count.
No scheduler, fairness, hardware, or lowering theorem. -/
def SysCommContract : Prop :=
  ∀ d n mode rel acq, 0 < d → rel ≠ .relaxed → acq ≠ .relaxed →
    let p := managed mode rel acq
    (∀ s, Reachable d n p s → Safe d n p s) ∧
    ∃ s, Reachable d n p s ∧ s.taken = n ∧ s.out = (List.range n).map (expected d)

end Warpdrive.SysComm
