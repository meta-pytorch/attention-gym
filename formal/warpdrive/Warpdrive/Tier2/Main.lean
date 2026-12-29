import Lean.Data.Json
import Warpdrive.Cert.Explain
import Warpdrive.Tier2.Proof
import Warpdrive.Tier2.Search

/-! # `wdcheck kernel.ptx kernel.cert.json`

Prints one verdict per channel. The line `verified` is printed for an `Accepted` channel only, and that holds the
conclusion of `wdcheck_sound` for the text that was read. Everything else here is reporting. -/
open Lean (Json FromJson fromJson?)
open Warpdrive Warpdrive.Tier2
open FencePolicy (Agent Storage Mech Side)

/-! ## The certificate file -/

def field {α : Type} [FromJson α] (j : Json) (k : String) : Except String α :=
  (j.getObjValAs? α k).mapError fun e => s!"{k}: {e}"

def items {α : Type} (j : Json) (k : String) (f : Json → Except String α) : Except String (List α) := do
  (← field (α := List Json) j k).mapM f

def agent : String → Except String Agent
  | "cpAsync" => .ok .cpAsync | "threads" => .ok .threads | "tma" => .ok .tma | "umma" => .ok .umma | s => .error s!"agent {s}"
def mech : String → Except String Mech
  | "cpasync" => .ok .cpasync | "threads" => .ok .threads | "warps" => .ok .warps | "tma" => .ok .tma | "umma" => .ok .umma | s => .error s!"mechanism {s}"
def side : String → Except String Side
  | "producer" => .ok .producer | "consumer" => .ok .consumer | s => .error s!"side {s}"

def effect (j : Json) : Except String Cert.Effect := do
  let storage ← match (← field j "storage" : String) with
    | "smem" => pure Storage.smem | "tmem" => pure .tmem | s => .error s!"storage {s}"
  return ⟨storage, ← agent (← field j "agent"), ← field j "write"⟩

def fence (j : Json) : Except String Cert.Fence := do
  match (← field j "fence" : String) with
  | "smem_async" => return .run .smemAsync | "tmem_store" => return .run .tmemStore | "tmem_load" => return .run .tmemLoad
  | "bulk_commit" => return .bulkCommit | "bulk_wait" => return .bulkWait (← field j "groups")
  | s => .error s!"fence {s}"

partial def stmt (j : Json) : Except String Cert.Stmt := do
  let kind : String ← field j "kind"
  match kind with
  | "block" => return .block (← items j "body" stmt)
  | "loop" => return .loop (.block (← items j "body" stmt))
  | "maybe" => return .branch (.block (← items j "body" stmt)) .skip
  | "fence" => return .op (.fence (← fence j))
  | _ =>
    let s ← side (← field j "side")
    match kind with
    | "take" => return .op (.take s)
    | "close" => return .op (.close s (← field j "lease"))
    | "retire" => return .op (.retire s (← field j "lease"))
    | "use" => return .op (.use s (← field j "lease") (← effect (← j.getObjVal? "effect")))
    | _ => .error s!"operation {kind}"

def seat (j : Json) : Except String Cert.Seat := do
  return ⟨← field j "role", ← field j "first", ← field j "stride", ← mech (← field j "mech")⟩

def view (j : Json) : Except String Cert.View := do
  let c ← j.getObjVal? "chan"
  let roles ← items j "roles" fun r => do
    return (⟨← field r "ranks", ← field r "lanes", ← stmt (← r.getObjVal? "body")⟩ : Cert.Role)
  let scope ← match (← field c "scope" : String) with
    | "cta" => pure Cert.Scope.cta | "cluster" => pure .cluster | "cluster_smem" => pure .clusterSmem | s => .error s!"scope {s}"
  return { roles, chan := {
    depth := ← field c "depth", producers := ← items c "producers" seat, consumers := ← items c "consumers" seat
    writes := ← items c "writes" effect, reads := ← items c "reads" effect, scope
    fullTo := ← field c "fullTo", emptyTo := ← field c "emptyTo", fill := ← field c "fill", word := ← field c "word"
    pair := ← field c "pair" } }

structure Channel where
  name : String
  plan : Plan
  /-- Whether the ring's lowering waits with parity 1 before the first return (`wait="suspend"`). -/
  fresh : Bool
  /-- The bytes a TMA producer declares, for a ring that names no buffer. -/
  tx : Option Nat

def channel (size : Nat) (j : Json) : Except String Channel := do
  let V ← view (← j.getObjVal? "view")
  let crew (c : Json) : Except String Crew := do
    return ⟨← field c "role", ← field c "first", ← field c "lanes", ← mech (← field c "mech")⟩
  let p ← items j "producer" crew
  let c ← items j "consumer" crew
  let V := refine V ((p ++ c).filterMap fun c => if c.elected then some c.role else none)
  return { name := ← field j "name", fresh := ← field j "fresh", tx := ← field j "tx", plan := {
    view := V, policy := { V.policy with waitSt := false }, size
    full := ← field j "full", empty := ← field j "empty", bufs := ← field j "bufs", tmem := ← field j "tmem"
    producer := p, consumer := c } }

/-! ## Verdicts -/

def assumptions (C : Plan) : List String :=
  C.policy.flags ++ (if C.fresh then ["freshParity"] else []) ++ (if C.uniform then ["uniformWait"] else []) ++
    if C.steady then ["steadyLoads"] else []

/-- A script, with steady loads assumed only if it needs them and the certificate allows it. -/
def together (k : Program) (steady : Bool) : Except (Nat × String) (Script × Bool) :=
  match Search.script k false with
  | .ok S => .ok (S, false)
  | .error e => if steady then (Search.script k true).map (·, true) else .error e

/-- Try the plan with as few assumptions as it needs: exact, for a channel whose stages are never reused, and then
with the first-wait assumption when the certificate says the lowering relies on it. -/
def attempt (bufs : Search.Buffers) (T : Search.Ties) (S : Search.Sites) (steady : Bool)
    (shared : List Nat) (k : Program)
    (fresh : Search.Fresh) (c : Channel) :
    Except (Nat × Nat × String) (Search.Found k) := do
  let uniform := k.code.any fun | .br (some _) true _ => true | _ => false
  let base := { c.plan with uniform, steady, shared }
  let (base, bufs) ← match c.tx with
    | none => pure (base, bufs)
    | some tx =>
      let C ← Search.place k T S base tx
      pure ({ C with size := max C.size base.size }, C.bufs.map fun b => (b.1, b.2, C.depth))
  let tries := (if c.fresh then [false, true] else [false]).flatMap fun fresh => [false, true].map fun once =>
    { base with fresh, once }
  let mut last := (0, 0, "")
  for C in tries do
    match Search.run bufs T S k fresh C with
    | .ok f => return f
    -- The last try assumes the most, unless its one-lap assumption is what fails.
    | .error e => if e.2.2 != Plan.twice && (last.1, last.2.1) != (e.1, e.2.1) then last := e
  throw last

def at_ (k : Program) (pc : Nat) : String :=
  match k.source[pc]? with
  | some (line, text) => s!"line {line}: {text.map fun c => if c.isWhitespace then ' ' else c}"
  | none => "end of program"

/-- A channel of the program in `text` with a proof of what its verdict claims. -/
structure Accepted (text : String) (entry : Option String) (k : Program) where
  plan : Plan
  states : Nat
  claim : Tier2.ptx entry text = some k ∧ (∃ l, Domain plan.size plan.steady plan.bytes plan.spans l) ∧
    Verified.Defined k (contract (Tier2.ptx entry) plan.profile plan.bytes plan.spans) ∧
    Verified.RaceFree k (contract (Tier2.ptx entry) plan.profile plan.bytes plan.spans)

def judge {text : String} {entry : Option String} {k : Program} (read : Ptx.decode text entry = .ok k) (bufs : Search.Buffers) (T : Search.Ties)
    (S : Search.Sites) (shared : List Nat)
    (script : Except (Nat × String) (Script × Bool)) (fresh : Search.Fresh) (c : Channel) :
    Except (String × List String) (Accepted text entry k) :=
  let refused (why : List String) := .error ("refused", why)
  if !(c.plan.view.check c.plan.policy) then
    refused ((c.plan.view.explain c.plan.policy).map ("the certificate itself fails: " ++ ·)) else
  if !c.plan.tmem && c.plan.bufs.isEmpty && c.tx.isNone then
    refused ["the certificate names no storage for this channel, so a verdict would cover none"] else
  match script with
  | .error (pc, why) => refused [at_ k pc, s!"lane 0: {why}"]
  | .ok (script, steady) =>
  match attempt bufs T S steady shared k fresh c with
  | .error (pc, t, why) =>
    if why == Search.layouts then
      let mech := if c.plan.producer.any (·.mech == .warps) then "Warps" else "Threads"
      .error ("uncovered", [s!"its producer side signals through {mech}, and {why}", at_ k pc])
    else refused [at_ k pc, s!"lane {t}: {why}"]
  | .ok f =>
    if h : script.ok k f.plan.steady = true ∧ f.plan.shared.all (script.shares k) = true then
      if ok : f.plan.sane = true ∧ f.plan.ok k = true then
        .ok ⟨f.plan, f.states, wdcheck_sound read h.1 h.2 ok.1 ok.2 f.closed⟩
      else refused ["Plan.ok rejects the layout"]
    else refused ["Script.ok rejects the script"]

/-- The storage a claim is about. -/
def coverage (C : Plan) : List String :=
  let list (xs : List String) := ", ".intercalate xs
  let words (s : Side) := list ((List.range C.depth).map fun i => toString (C.word s i))
  [s!"covers the FULL mbarriers at SMEM offsets {words .producer} and the EMPTY ones at {words .consumer}",
    "covers " ++ if C.tmem then "the TMEM allocation" else
      s!"SMEM bytes {list (C.profile.cover.smem.map fun (a, n) => s!"[{a}, {a + n})")}, in {C.depth} stages"]

def Accepted.report {text entry k} (A : Accepted text entry k) : List String :=
  let C := A.plan
  let line pc := (k.source[pc]?.getD (0, "")).1
  s!"assumes {if (assumptions C).isEmpty then "nothing beyond the PTX fragment" else ", ".intercalate (assumptions C)}" ::
    (if C.once then ["one lap: the producer takes each stage at most once, so no return is awaited"] else []) ++
    coverage C ++
    C.bytes.map (fun (pc, n) => s!"premise: the copy at line {line pc} moves {n} bytes") ++
    C.spans.map (fun (pc, m, n) =>
      s!"premise: the MMA at line {line pc} reads at most {m} and {n} bytes of its operands, " ++
        if atom m = atom n then s!"with {atom m / 8}-byte swizzle"
        else s!"with {atom m / 8}- and {atom n / 8}-byte swizzle respectively") ++
    C.kMajor.map (fun pc =>
      s!"premise: the MMA at line {line pc} has no MN-major operand; " ++
        "its instruction descriptor is computed, and not known here") ++
    [s!"premise: the SMEM window has {C.size} bytes", s!"{A.states} lane states"]

/-- What each instruction is to the semantics. -/
def Warpdrive.Tier2.Instr.kind (i : Instr) (text : String) : String :=
  match i with
  | .alu .. | .havoc _ | .app .. | .fetch .. => if (text.splitOn ".global").length > 1 then "global memory" else "register"
  | .br .. | .steer .. | .ret => "control"
  | .meet | .disperse => "part of another"
  | .nop => if (text.splitOn ".global").length > 1 then "global memory" else "no effect here"
  | .bad _ => "unmodeled"
  | _ => "synchronization and SMEM/TMEM"

def inventory (k : Program) : List String :=
  let kinds := (k.code.zip k.source).map fun (i, s) => i.kind s.2
  ["synchronization and SMEM/TMEM", "register", "control", "no effect here", "global memory", "unmodeled"].filterMap fun n =>
    let c := kinds.countP (· == n)
    if c == 0 then none else some s!"{c} {n}"

structure Input where
  bufs : List (Nat × Nat × Nat)
  channels : List (String × List Channel)
  uncovered : List (String × String)
  /-- The kernel's author says that nobody writes what its guards load (`Launch.steady`). -/
  steady : Bool

def input (source : String) : Except String Input := do
  let j ← Json.parse source
  let uncovered ← items j "uncovered" fun u => do return (← field u "name", ← field u "why")
  let bufs ← items j "buffers" fun b => do
    let [o, n, d] ← fromJson? (α := List Nat) b | .error "a buffer is [offset, stage bytes, stages]"
    return (o, n, d)
  let read := channel (← field j "size")
  let channels ← items j "channels" fun c => do
    let parts ← match c.getObjVal? "parts" with
      | .ok _ => items c "parts" read
      | .error _ => pure [← read c]
    if parts.isEmpty then throw "a channel has no parts"
    return (← field (α := String) c "name", parts)
  return { bufs, channels, uncovered, steady := ← field j "steadyLoads" }

/-- Read it all again. On its own, or the compiler would reuse what `main` has read. -/
@[noinline] def fresh (text source : String) (entry : Option String) (i j : Nat) : Search.Fresh := fun _ => do
  let k ← Ptx.decode text entry
  let some (_, cs) := (← input source).channels[i]? | .error "no channel"
  let some c := cs[j]? | .error "no part"
  return (k, c.plan)

/-- A bundled launch can include other kernels. Select by the certificate's CTA size only
when that determines a unique entry, and report its exact name. Otherwise keep the decoder's
single-entry check and diagnostic. -/
def selectEntry (text source : String) : Option String := do
  let threads : Nat ← ((Json.parse source).bind (field · "threads")).toOption
  let entries ← (Ptx.entries text).toOption
  guard (entries.length > 1)
  let [(name, _)] := entries.filter (·.2 == threads) | none
  return name

def main (args : List String) : IO UInt32 := do
  let [ptx, cert] := args | IO.eprintln "usage: wdcheck KERNEL.ptx KERNEL.cert.json"; return 2
  let text ← IO.FS.readFile ptx
  let source ← IO.FS.readFile cert
  let entry := selectEntry text source
  match read : Ptx.decode text entry, input source with
  | .error e, _ => IO.eprintln s!"{ptx}: {e}"; return 2
  | _, .error e => IO.eprintln s!"{cert}: {e}"; return 2
  | .ok k, .ok { bufs, channels, uncovered, steady } =>
    if let some name := entry then IO.println s!"selected .entry {name} (other entries are not checked)"
    let size := k.code.countP fun i => i != .meet && i != .disperse
    IO.println s!"{size} instructions, {k.threads} lanes: {", ".intercalate (inventory k)}"
    let ties := Search.ties k.code (Search.live k.code (Search.needs fun _ => true) Search.exact)
    let script := together k steady
    let shared := script.toOption.elim [] fun S => (List.range k.code.size).filter (S.1.shares k)
    let sites := Search.sites k ties shared
    let tasks ← channels.mapIdxM fun i (name, parts) => IO.asTask do
      let start ← IO.monoMsNow
      -- For a projected ring we claim only the conjunction of the reported covers.
      -- Each physical stage has a separate proof for the entire program.
      let checks := parts.mapIdx fun j c => Task.spawn fun _ =>
        judge read bufs ties sites shared script (fresh text source entry i j) c
      -- Join every task, including when an earlier part failed.
      let (verdict, out) := match (checks.map (·.get)).mapM id with
        | .ok accepted => ("verified", (accepted.flatMap Accepted.report).eraseDups)
        | .error e => e
      return (verdict, s!"{name}: {verdict}" :: out.map ("  " ++ ·) ++ [s!"  {(← IO.monoMsNow) - start} ms"])
    let mut verdicts := uncovered.map fun _ => "uncovered"
    for t in tasks do
      let (verdict, out) ← IO.ofExcept t.get
      verdicts := verdict :: verdicts
      out.forM IO.println
    for (name, why) in uncovered do IO.println s!"{name}: uncovered\n  {why}"
    IO.println (", ".intercalate ((["verified", "refused", "uncovered"] : List String).map fun v => s!"{verdicts.count v} {v}"))
    return if verdicts.contains "refused" then 1 else 0
