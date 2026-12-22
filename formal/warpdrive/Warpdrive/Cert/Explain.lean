import Warpdrive.Cert.Proof

/-! # Why a channel was refused

Diagnostics for `certify.py`. Nothing here is trusted or proved: a wrong explanation can only
misplace a message, never certify a channel. -/
namespace Warpdrive.Cert
open FencePolicy (Agent Access Storage Kind Mech Side)

/-- Operations of a body, which `fault` numbers in source order. -/
def Stmt.size : Stmt → Nat
  | .skip => 0
  | .op _ => 1
  | .seq a b | .branch a b => a.size + b.size
  | .loop b => b.size

def firstOf (a : Option α) (b : Unit → Option α) : Option α :=
  match a with
  | some x => some x
  | none => b ()

/-- The first operation the checker refuses, with the leases held there. -/
def Stmt.fault (chan : Chan) (role : Nat) : Stmt → Nat → Held → Option (Nat × Held)
  | .skip, _, _ => none
  | .op o, i, h => if (h.op chan role o).isNone then some (i, h) else none
  | .seq a b, i, h => firstOf (a.fault chan role i h) fun _ =>
    match Held.run chan role a h with
    | some k => b.fault chan role (i + a.size) k
    | none => none
  | .loop b, i, h =>
    let step := widen (Held.run chan role b)
    firstOf (b.fault chan role i h) fun _ =>
    firstOf (b.fault chan role i (step h)) fun _ => b.fault chan role i (step (step h))
  | .branch a b, i, h => firstOf (a.fault chan role i h) fun _ => b.fault chan role (i + a.size) h

def Effect.show (e : Effect) : String :=
  (if e.storage = .smem then "smem " else "tmem ") ++
  (match e.access.agent with | .threads => "threads " | .tma => "tma " | .umma => "umma ") ++
  if e.access.write then "write" else "read"

def Lease.show (l : Lease) : String :=
  " ".intercalate <| (if l.async then ["smem_async"] else []) ++ (if l.store then ["tmem_store"] else []) ++
    (if l.load = 0 then [] else ["tmem_load"]) ++ (if l.bulk.isSome then ["bulk_wait"] else [])

/-- The first unlinked pair: side and effect of each access, their ranks and the shared copy. -/
def View.unlinked (V : View) : Option String :=
  (sides.flatMap fun su => sides.flatMap fun sv =>
    (V.chan.effects su).flatMap fun eu => (V.chan.effects sv).flatMap fun ev =>
    if !clash eu ev then [] else
    (V.ranks su).flatMap fun a => (V.ranks sv).flatMap fun b => (V.chan.touches eu a).filterMap fun r =>
      if !(V.chan.touches ev b).contains r || V.linked su sv eu ev a b r then none else
      some s!"{eu.show} in rank {a} and {ev.show} in rank {b} share rank {r}'s stage").head?

/-- One line per fault of view number `c`: `c|role|operation|owed`; `-` where nothing specific
applies. Empty when the view checks. -/
def View.explain (c : Nat) (V : View) : List String :=
  if V.check then [] else
  let links := match V.unlinked with
    | some s => [s!"{c}|-|-|{s}"]
    | none => []
  let faults := (List.range V.roles.length).flatMap fun r =>
    if (Held.run V.chan r (V.role r).body {}).isSome then [] else
    match (V.role r).body.fault V.chan r 0 {} with
    | some (i, h) => [s!"{c}|{r}|{i}|{", ".intercalate (((h.producer ++ h.consumer).map Lease.show).filter (!·.isEmpty))}"]
    | none => [s!"{c}|{r}|-|a loop or branch leaves different leases open on its paths"]
  if links.isEmpty && faults.isEmpty then [s!"{c}|-|-|the channel's seats or depth are malformed"] else links ++ faults

/-! ## Mutation testing -/

/-- Replace operation number `i`. -/
def Stmt.put : Stmt → Nat → Stmt → Stmt
  | .skip, _, _ => .skip
  | .op o, i, new => if i = 0 then new else .op o
  | .seq a b, i, new => if i < a.size then .seq (a.put i new) b else .seq a (b.put (i - a.size) new)
  | .branch a b, i, new => if i < a.size then .branch (a.put i new) b else .branch a (b.put (i - a.size) new)
  | .loop b, i, new => .loop (b.put i new)

/-- Which edits `(role, operation, replacement)` leave a view that still checks. -/
def View.survivors (V : View) (edits : List (Nat × Nat × Stmt)) : List Nat :=
  (List.range edits.length).filter fun k => match edits[k]? with
    | some (r, i, new) =>
      ({ V with roles := V.roles.modify r fun role => { role with body := role.body.put i new } } : View).check
    | none => false

end Warpdrive.Cert
