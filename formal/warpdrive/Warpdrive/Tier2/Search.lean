import Warpdrive.Tier2.Check

/-! # Finding what `Plan.check` checks

Untrusted. The search walks every lane through `Plan.step` and records the states it meets. Along the
way it fills the plan's tables: who initializes each mbarrier, what lane 0 broadcasts, what a warp runs together,
how many bytes a copy brings. A mistake here can only make `Plan.check` refuse. -/
namespace Warpdrive.Tier2.Search
open FencePolicy (Side)

abbrev Regs := Std.HashSet Nat

def srcs (xs : List Src) : List Nat := xs.filterMap fun | .reg r => some r | _ => none

/-- Registers whose values an instruction's meaning depends on. -/
def needs : Instr → List Nat
  | .wait _ a x | .arrive _ a x | .expect _ a x | .init a x => srcs [a.reg, x]
  | .copy a w => srcs [a.reg, w.reg]
  | .mma a b => srcs [a, b]
  | .commit a | .load _ a _ | .store a _ => srcs [a.reg]
  | .br (some (p, _)) .. | .steer p .. => [p]
  | .cast _ a => [a]
  | _ => []

def defs : Instr → List Nat
  | .alu d .. | .cast d _ => [d]
  | .havoc ds => ds
  | .elect ds p => p :: ds
  | .wait p .. => [p]
  | i => i.defs

/-- Registers that a deciding branch's guard is computed from. -/
def tracked (code : Array Instr) : List Nat := Id.run do
  let mut out : Regs := code.foldl (fun s i => match i with | .steer p .. => s.insert p | _ => s) {}
  let mut old := 0
  while out.size != old do
    old := out.size
    for i in code.reverse do
      match i with
      | .alu d _ xs => if out.contains d then out := (srcs xs).foldl .insert out
      | .cast d a => if out.contains d then out := out.insert a
      | _ => pure ()
  return out.toList

/-- Live registers at each instruction, following only values that reach an address, a parity or a branch. Products
matter in formulas alone, so other ones are not followed. -/
partial def live (code : Array Instr) (track : List Nat) : Array Regs := go (Array.replicate (code.size + 1) {})
where
  go (l : Array Regs) : Array Regs := Id.run do
    let mut l := l
    let mut grew := false
    for j in [0:code.size] do
      let pc := code.size - 1 - j
      let i := code[pc]!
      let out := (i.successors pc).foldl (fun (s : Regs) n => s.union (l[n]?.getD {})) {}
      let use := match i with
        | .alu d (.mad _) xs => if out.contains d && track.contains d then srcs xs else []
        | .alu d _ xs => if out.contains d then srcs xs else []
        | i => needs i
      let new := use.foldl .insert ((defs i).foldl .erase out)
      if new.size != l[pc]!.size then
        l := l.set! pc new
        grew := true
    return if grew then go l else l

/-- Why the search stopped. -/
inductive Stop where
  | refused (pc : Nat) (t : Nat) (why : String)
  /-- This register runs through too many values; forget it. -/
  | counter (r : Nat)

structure Table where
  states : Array (List Abs)
  size : Nat := 0

def bound : Nat := 64

/-- The register with the most values among `xs`. -/
def busiest (xs : List Abs) : Option Nat :=
  let regs := (xs.flatMap fun a => a.env.map (·.1)).eraseDups
  let count r := (xs.map fun a => a.env.lookup r).eraseDups.length
  (regs.foldl (init := (none, 8)) fun best r => let n := count r; if n > best.2 then (some r, n) else best).1

/-- The stage buffer an address starts in. -/
def bufferAt (bufs : List (Nat × Nat × Nat)) (x : Nat) : Option Nat :=
  (bufs.find? fun (o, b, d) => o ≤ x && x < o + b * d).map (·.2.1)

/-- What the warp of lane `t` does next, unless another lane said so before. -/
def agree (C : Plan) (t : Nat) (a : Abs) (x : Option (Nat × Sym)) : Plan :=
  if (C.turn (t / 32) a.turns).isSome then C else
  { C with turns := (C.turns ++ List.replicate (t / 32 + 1 - C.turns.length) []).modify (t / 32) ((a.turns, x) :: ·) }

/-- Fill the plan's tables for the instruction a lane is about to run. `bufs`: offset, stage bytes and
stages of every SMEM buffer of the kernel. -/
def learn (bufs : List (Nat × Nat × Nat)) (k : Program) (C : Plan) (t pc : Nat) (a : Abs) : Plan :=
  match k.code[pc]? with
  | some (.init x _) => match C.offset t a x with
    | .ok w => if C.words.contains w && (C.initBy.lookup w).isNone then { C with initBy := (w, t) :: C.initBy } else C
    | _ => C
  | some .ret => agree C t a none
  | some .meet => agree C t a (some (pc, .const 1))
  | some (.steer p ..) => match (a.env.lookup p).bind AVal.sym? with
    | some g => agree C t a (some (pc, g))
    | none => C
  | some (.cast _ r) =>
    let row := C.casts.getD (t / 32) []
    if t % 32 == 0 && row.length == a.casts then match a.env.lookup r with
      | some v => { C with casts := (C.casts ++ List.replicate (t / 32 + 1 - C.casts.length) []).set (t / 32) (row ++ [v]) }
      | none => C
    else C
  | some (.copy d _) => if (C.bytes.lookup pc).isSome then C else match C.offset t a d with
    | .ok x => match bufferAt bufs x with | some n => { C with bytes := (pc, n) :: C.bytes } | none => C
    | _ => C
  | some (.mma x y) => if (C.spans.lookup pc).isSome then C else match C.operandAt t a x, C.operandAt t a y with
    | .ok x, .ok y => match bufferAt bufs x, bufferAt bufs y with
      | some m, some n => { C with spans := (pc, m, n) :: C.spans }
      | _, _ => C
    | _, _ => C
  | _ => C

def lane (bufs : List (Nat × Nat × Nat)) (k : Program) (keep : Array (List Nat)) (C : Plan) (t : Nat) (lead : Bool) :
    Except Stop (Plan × Table) := do
  let mut C := C
  let mut T : Array (List Abs) := Array.replicate k.code.size []
  let start := C.start t lead
  T := T.set! 0 [start]
  let mut work := #[(0, start)]
  let mut i := 0
  while i < work.size do
    let (pc, a) := work[i]?.getD (0, start)
    i := i + 1
    C := learn bufs k C t pc a
    match C.step k t lead pc a with
    | .error why => throw (.refused pc t why)
    | .ok next =>
      for (pc', a') in next do
        let a' := a'.keep (keep[pc']?.getD [])
        let xs := T[pc']?.getD []
        if xs.contains a' then continue
        if xs.length ≥ bound then
          match busiest xs with
          | some r => throw (.counter r)
          | none => throw (.refused pc' t "too many states")
        T := T.set! pc' (a' :: xs)
        work := work.push (pc', a')
  return (C, { states := T, size := work.size })

/-- The buffer of a TMA ring that names none: `tx` bytes per stage, placed by the first copy its producer issues. -/
def place (k : Program) (C : Plan) (tx : Nat) : Except (Nat × Nat × String) Plan := do
  let track := tracked k.code
  let keep := (live k.code track).map (·.toList.mergeSort)
  -- The stage lies past the window, so any address passes here; the search that follows checks the result.
  let base := C
  let mut C := { C with track, bufs := [(2 ^ 18, tx)], size := 2 ^ 18, fresh := true }
  let mut worst := (0, C.producer.first, "no copy places this channel's stages")
  let mut work := #[(0, C.start C.producer.first true)]
  let mut i := 0
  while i < work.size && i < 100 * k.code.size do
    let some (pc, a) := work[i]? | throw worst
    i := i + 1
    C := learn [] k C C.producer.first pc a
    if let some (.copy d _) := k.code[pc]? then
      let x ← (C.offset C.producer.first a d).mapError (pc, C.producer.first, ·)
      let o := x - tx * C.slot a.ghost
      return { base with bufs := [(o, tx)], size := o + tx * C.depth }
    match C.step k C.producer.first true pc a with
    | .error why => if pc ≥ worst.1 then worst := (pc, C.producer.first, why)
    | .ok next =>
      for (pc', a') in next do
        let s := (pc', a'.keep (keep[pc']?.getD []))
        if !work.contains s then work := work.push s
  throw worst

structure Found where
  plan : Plan
  keep : Array (List Nat)
  tables : Array Table  -- lane 2t: elected, 2t + 1: not

partial def run (bufs : List (Nat × Nat × Nat)) (k : Program) (C : Plan) : Except (Nat × Nat × String) Found :=
  let track := tracked k.code
  go { C with track } (live k.code track) 0
where
  go (C : Plan) (l : Array Regs) (tries : Nat) : Except (Nat × Nat × String) Found := do
    let keep := l.map (·.toList.mergeSort)
    match lanes C keep with
    | .ok f => .ok f
    | .error (.refused pc t why) => .error (pc, t, why)
    | .error (.counter r) =>
      if tries > 200 then .error (0, 0, "too many counters") else go C (l.map (·.erase r)) (tries + 1)
  lanes (C : Plan) (keep : Array (List Nat)) : Except Stop Found := do
    let mut C := C
    let mut tables := #[]
    for t in [0:k.threads] do
      for lead in [true, false] do
        let (C', T) ← lane bufs k keep C t lead
        C := C'
        tables := tables.push T
    return { plan := C, keep, tables }

def Found.table (f : Found) (t : Nat) (lead : Bool) : Array (List Abs) :=
  (f.tables[2 * t + if lead then 0 else 1]?.map (·.states)).getD #[]

end Warpdrive.Tier2.Search
