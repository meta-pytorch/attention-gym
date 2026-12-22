import Warpdrive.Cert.Spec

/-! # The certificate checker

`View.check` decides one channel from data alone: `links` checks placement, ownership and
signal scope once per effect pair; `run` walks each role body with the leases it holds and the
completions each still owes. The checker is not trusted: `Cert/Proof.lean` proves it sound. -/
namespace Warpdrive.Cert
open FencePolicy (Agent Access Storage Kind Mech Side pairRequires)

/-! ## Completions owed by an open lease -/

/-- `load`: 0 nothing owed, 1 owed but a later store of the lane covers it (`wait::st` or
`wait::ld` settles it), 2 only `wait::ld` settles it. `bulk`: groups closed since the newest
bulk store that reads the stage. -/
structure Lease where
  async : Bool := false
  store : Bool := false
  load : Nat := 0
  bulk : Option Nat := none
  deriving DecidableEq, Repr

structure Held where
  producer : List Lease := []
  consumer : List Lease := []
  deriving DecidableEq, Repr

def Held.at (h : Held) : Side → List Lease
  | .producer => h.producer
  | .consumer => h.consumer

def Held.set (h : Held) : Side → List Lease → Held
  | .producer, l => { h with producer := l }
  | .consumer, l => { h with consumer := l }

def Held.map (h : Held) (f : Lease → Lease) : Held := ⟨h.producer.map f, h.consumer.map f⟩

def Lease.clear (l : Lease) : Bool := !l.async && !l.store && l.load == 0 && l.bulk.isNone

/-- `a` owes at most what `b` does. -/
def Lease.le (a b : Lease) : Bool :=
  (!a.async || b.async) && (!a.store || b.store) && a.load ≤ b.load &&
    match a.bulk, b.bulk with
    | none, _ => true
    | some x, some y => y ≤ x
    | some _, none => false

def lesl : List Lease → List Lease → Bool
  | [], [] => true
  | a :: s, b :: t => a.le b && lesl s t
  | _, _ => false

def Held.le (h k : Held) : Bool := lesl h.producer k.producer && lesl h.consumer k.consumer

def Lease.join (a b : Lease) : Lease where
  async := a.async || b.async
  store := a.store || b.store
  load := max a.load b.load
  bulk := match a.bulk, b.bulk with
    | none, y => y
    | x, none => x
    | some x, some y => some (min x y)

def Held.join (h k : Held) : Held :=
  ⟨List.zipWith .join h.producer k.producer, List.zipWith .join h.consumer k.consumer⟩

def Lease.fence (f : Fence) (l : Lease) : Lease :=
  match f with
  | .run .smemAsync => { l with async := false }
  | .run .tmemStore => { l with store := false, load := if l.load = 1 then 0 else l.load }
  | .run .tmemLoad => { l with load := 0 }
  | .bulkCommit => { l with bulk := l.bulk.map (· + 1) }
  | .bulkWait n => { l with bulk := l.bulk.filter fun g => g ≤ n }

/-! ## Walking a role body -/

def clash (e f : Effect) : Bool := e.storage == f.storage && (e.access.write || f.access.write)

def Chan.all (c : Chan) : List Effect := c.writes ++ c.reads

/-- Some access that can conflict with `e` needs completion `k` of it first. -/
def Chan.asks (c : Chan) (e : Effect) (k : Kind) : Bool :=
  c.all.any fun f => clash e f && pairRequires e.storage k e.access f.access

def Lease.add (c : Chan) (e : Effect) (l : Lease) : Lease where
  async := l.async || c.asks e .smemAsync
  store := l.store || c.asks e .tmemStore
  load := if c.asks e .tmemLoad then 2 else l.load
  bulk := if e.isBulkRead then some 0 else l.bulk

/-- A `tcgen05.st` of the lane puts its earlier loads within reach of `wait::st`. -/
def Lease.stored (e : Effect) (l : Lease) : Lease :=
  if e = ⟨.tmem, .threads, true⟩ then { l with load := min l.load 1 } else l

def Chan.admits (c : Chan) (role : Nat) (s : Side) (e : Effect) : Bool :=
  (c.effects s).contains e && (c.seats s).all fun x => x.role != role || publishes x.mech e

def Held.op (c : Chan) (role : Nat) (h : Held) : Op → Option Held
  | .take s => if (c.seats s).any (·.role == role) then some (h.set s (h.at s ++ [{}])) else none
  | .close s i => if (h.at s)[i]?.any (·.clear) then some (h.set s ((h.at s).eraseIdx i)) else none
  | .retire s i => if i < (h.at s).length then some (h.set s ((h.at s).eraseIdx i)) else none
  | .use s i e =>
    let h := h.map (.stored e)
    match (h.at s)[i]? with
    | some l => if c.admits role s e then some (h.set s ((h.at s).set i (l.add c e))) else none
    | none => none
  | .fence f => some (h.map (.fence f))

/-- `j` is a loop invariant reached from `h`. -/
def settles (body : Held → Option Held) (h j : Held) : Bool :=
  h.le j && match body j with
    | some k => k.le j
    | none => false

def widen (body : Held → Option Held) (h : Held) : Held :=
  match body h with
  | some k => h.join k
  | none => h

/-- Loop invariants are searched for by widening twice; the result is verified, not trusted. -/
def Held.run (c : Chan) (role : Nat) : Stmt → Held → Option Held
  | .skip, h => some h
  | .op o, h => h.op c role o
  | .seq a b, h => match Held.run c role a h with
    | some k => Held.run c role b k
    | none => none
  | .loop b, h =>
    if settles (Held.run c role b) h h then some h else
    let j := widen (Held.run c role b) h
    if settles (Held.run c role b) h j then some j else
    let j := widen (Held.run c role b) j
    if settles (Held.run c role b) h j then some j else none
  | .branch a b, h => match Held.run c role a h, Held.run c role b h with
    | some x, some y => let j := x.join y; if x.le j && y.le j then some j else none
    | _, _ => none

/-! ## Placement, ownership and scope -/

def View.ranks (V : View) (s : Side) : List Nat :=
  (V.chan.seats s).flatMap fun x => (V.role x.role).ranks

/-- Every epoch of side `s` has an owner in rank `r`. Ownership repeats with `period`. -/
def View.covered (V : View) (s : Side) (r : Nat) : Bool :=
  let period := (V.chan.seats s).foldl (fun n x => n * x.stride) 1
  (List.range period).all fun n => (V.chan.seats s).any fun x =>
    n % x.stride == x.first && (V.role x.role).ranks.contains r && 0 < (V.role x.role).lanes

/-- Ranks `a` (side `s`) and `b` (the other side) hand stages back and forth. -/
def View.joined (V : View) (generic : Bool) (s : Side) (a b : Nat) : Bool :=
  V.covered s a && V.covered s.flip b && (V.chan.sent s a).contains b && (V.chan.sent s.flip b).contains a &&
    (!generic || a == b || (V.chan.wide s && V.chan.wide s.flip))

def View.linked (V : View) (su sv : Side) (eu ev : Effect) (a b r : Nat) : Bool :=
  let generic := eu.generic || ev.generic
  let lands := fun c => !eu.isFill || (su == .producer && V.chan.word[r]? == some c)
  if su = sv then
    (V.ranks su.flip).any fun c => V.joined generic su a c && V.joined generic su b c && lands c
  else V.joined generic su a b && lands b

def sides : List Side := [.producer, .consumer]

def View.links (V : View) : Bool :=
  sides.all fun su => sides.all fun sv =>
  (V.chan.effects su).all fun eu => (V.chan.effects sv).all fun ev => !clash eu ev ||
    (V.ranks su).all fun a => (V.ranks sv).all fun b => (V.chan.touches eu a).all fun r =>
      !(V.chan.touches ev b).contains r || V.linked su sv eu ev a b r

/-- Each role holds one seat per side: a second would share its epoch count. -/
def distinct : List Seat → Bool
  | [] => true
  | x :: l => l.all (·.role != x.role) && distinct l

def View.seated (V : View) : Bool :=
  0 < V.chan.depth && sides.all fun s =>
    distinct (V.chan.seats s) && (V.chan.seats s).all fun x => 0 < x.stride && x.first < x.stride

def View.check (V : View) : Bool :=
  V.seated && V.links && (List.range V.roles.length).all fun r =>
    (Held.run V.chan r (V.role r).body {}).isSome

end Warpdrive.Cert
