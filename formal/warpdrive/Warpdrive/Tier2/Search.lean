import Warpdrive.Tier2.Check
import Warpdrive.Tier2.Script
import Warpdrive.Tier2.Ptx

/-! # Finding what `Plan.closed` and `Script.ok` check

Untrusted. One search follows what a warp's lanes share from turn to turn and builds the `Script`. The other walks every
lane through `Plan.step` and records the states it meets. Along the way it fills the plan's tables: who initializes each
mbarrier, how many bytes a copy brings. A mistake here can only make a check refuse. -/
namespace Warpdrive.Tier2.Search
open Ptx (srcs defs uses)

abbrev Regs := Std.HashSet Nat

/-- What an instruction computes its result from, a broadcast as well. -/
def sources : Instr → List Nat
  | .cast _ a => a.toList
  | i => uses i

/-- Live registers at each instruction, following those that an instruction `needs` and, back through the operations that
`follow` lets, what they are computed from. -/
partial def live (code : Array Instr) (needs : Nat → Instr → List Nat) (follow : Instr → Bool) : Array Regs :=
  go (Array.replicate (code.size + 1) {})
where
  go (l : Array Regs) : Array Regs := Id.run do
    let mut l := l
    let mut grew := false
    for j in [0:code.size] do
      let pc := code.size - 1 - j
      let i := code[pc]!
      let out := (i.successors pc).foldl (fun (s : Regs) n => s.union (l[n]?.getD {})) {}
      let use := needs pc i ++ if follow i && (defs i).any out.contains then sources i else []
      let new := use.foldl .insert ((defs i).foldl .erase out)
      if new.size != l[pc]!.size then
        l := l.set! pc new
        grew := true
    return if grew then go l else l

/-! ## The script -/

/-- What the lanes know at the start of a region, from another turn into it. A value that differs is still what the
register held then. -/
def join (old new : Fact) : Fact where
  env := old.env.filterMap fun (r, e) => match new.env.lookup r with
    | none => none
    | some e' => if e == e' then some (r, e) else if e.flat && e'.flat then some (r, .old r) else none
  reads := some 0

def meet (old new : Fact) : Fact where
  env := old.env.filter fun (r, e) => new.env.lookup r == some e
  reads := if old.reads == new.reads then old.reads else none

/-- What a turn makes of a fact. -/
def pass (f : Fact) (cast : Option Nat) : Fact where
  env := (cast.toList.map fun d => (d, Sym.old d)) ++ f.env.filterMap fun (r, e) =>
    if cast == some r then none else if e.closed then some (r, e) else if e.flat then some (r, .old r) else none
  reads := some 0

def Sym.size : Sym → Nat
  | .seen _ _ x _ | .one _ x => size x + 1
  | .two _ x y => size x + size y + 1
  | .three _ x y z | .app _ x y z => size x + size y + size z + 1
  | _ => 1

/-- Keep what matters at `pc`, once each and in one order. -/
def trim (live : Array (List Nat)) (pc : Nat) (f : Fact) : Fact :=
  { f with env := (live[pc]?.getD []).filterMap fun r => (f.env.lookup r).bind fun e =>
      if Sym.size e ≤ 1000 then some (r, e) else none }

/-- Follow one region from its entry: its facts, its next turn, and what each way out of that turn starts with. -/
def region (k : Program) (steady : Bool) (live : Array (List Nat)) (pc : Nat) (f : Fact) :
    Except (Nat × String) (Region × List (Nat × Nat × Fact)) := do
  let mut facts : Std.HashMap Nat Fact := {}
  facts := facts.insert pc f
  let mut work := [pc]
  let mut next := none
  while !work.isEmpty do
    let pc := work.head!
    work := work.tail!
    let some f := facts[pc]? | continue
    match k.code[pc]? with
    | none | some (.bad _) | some .ret => continue
    | some .meet | some .rally | some (.cast ..) | some (.steer ..) =>
      if next.any (· != pc) then throw (pc, Script.apart)
      next := some pc
    | some i =>
      let g := f.step steady pc i
      for n in i.successors pc do
        let g := trim live n g
        match facts[n]? with
        | none => facts := facts.insert n g; work := n :: work
        | some old =>
          let m := meet old g
          if m.env.length != old.env.length || m.reads != old.reads then
            facts := facts.insert n m
            work := n :: work
  let first := facts.fold (fun m pc _ => min m pc) pc
  let last := facts.fold (fun m pc _ => max m pc) pc
  let R : Region := { next, first, facts := (Array.range (last + 1 - first)).map fun i => facts[first + i]? }
  let some pc := next | return (R, [])
  let f := facts[pc]?.getD {}
  let out (d : Bool) (cast : Option Nat) (n : Nat) := (index [(pc, d)], n, trim live n (pass f cast))
  match k.code[pc]? with
  | some (.cast d _) => return (R, [out true (some d) (pc + 1)])
  | some (.steer p b n) => match f.env.lookup p with
    | none => throw (pc, Script.unclear)
    | some g =>
      if !g.even k.threads then throw (pc, Script.parted)
      return (R, (match g with | .const v => [decide (v ≠ 0)] | _ => [true, false]).map fun d =>
        out d none (if d = b then n else pc + 1))
  | _ => return (R, [out true none (pc + 1)])

def script (k : Program) (steady : Bool) : Except (Nat × String) Script := do
  let live := (live k.code (fun _ i => match i with | .steer p .. => [p] | .cast _ a => a.toList | _ => []) fun _ => true).map (·.toList)
  let mut starts : Std.HashMap Nat (Nat × Fact) := {}
  starts := starts.insert 0 (0, {})
  let mut S : Script := Array.replicate (2 * k.code.size + 1) none
  let mut work := [0]
  let mut failed := none
  while !work.isEmpty do
    let i := work.head!
    work := work.tail!
    let some (pc, f) := starts[i]? | continue
    let (R, outs) ← match region k steady live pc f with
      | .ok r => pure r
      | .error e => failed := failed.or (some e); continue
    S := S.set! i (some R)
    for (j, n, g) in outs do
      match starts[j]? with
      | none => starts := starts.insert j (n, g); work := j :: work
      | some (_, old) =>
        let m := join old g
        if m.env != old.env then
          starts := starts.insert j (n, m)
          work := j :: work.erase j
  if let some (pc, why) := failed then
    -- Lanes that do part, on any way here, are the better reason.
    let parted (p : Nat) := S.any (·.any (·.facts.any (·.any fun f => (f.env.lookup p).any (!·.flat))))
    throw (pc, match k.code[pc]? with
      | some (.steer p ..) => if parted p then Script.parted else why
      | _ => why)
  return S

/-! ## Walking lanes -/

/-- Why the search stopped. -/
inductive Stop where
  | refused (pc : Nat) (t : Nat) (why : String)
  /-- This register runs through too many values; forget it. -/
  | counter (r : Nat)

structure Table where
  states : Array (List Abs)
  size : Nat := 0

def bound : Nat := 256

/-- The register with the most values among `xs`. -/
def busiest (xs : List Abs) : Option Nat :=
  let regs := (xs.flatMap fun a => a.env.map (·.1)).eraseDups
  let count r := (xs.map fun a => a.env.lookup r).eraseDups.length
  (regs.foldl (init := (none, 8)) fun best r => let n := count r; if n > best.2 then (some r, n) else best).1

/-- Pairs of registers whose values are still to meet in one operation, or of a guard and what is live past its branch. While
they are, it matters which value of one goes with which of the other. A guard's pairs end where the guard is computed. -/
structure Ties where
  id : Std.HashMap Nat Nat
  pairs : Array Regs
  guards : Array Regs

def Ties.key (id : Std.HashMap Nat Nat) (a b : Nat) : Nat :=
  let a := id.getD a 0; let b := id.getD b 0
  if a ≤ b then a * 2 ^ 20 + b else b * 2 ^ 20 + a

def Ties.has (T : Ties) (pc a b : Nat) : Bool :=
  (T.pairs[pc]?.getD {}).contains (key T.id a b) || (T.guards[pc]?.getD {}).contains (key T.id a b)

partial def ties (code : Array Instr) (live : Array Regs) : Ties :=
  let id := live.foldl (init := ({} : Std.HashMap Nat Nat)) fun m rs =>
    rs.fold (fun m r => if m.contains r then m else m.insert r (m.size + 1)) m
  let none := Array.replicate (code.size + 1) {}
  { id, pairs := go id false none, guards := go id true none }
where
  go (id : Std.HashMap Nat Nat) (guards : Bool) (E : Array Regs) : Array Regs := Id.run do
    let key := Ties.key id
    let mut E := E
    let mut grew := false
    for j in [0:code.size] do
      let pc := code.size - 1 - j
      let i := code[pc]!
      let out := (i.successors pc).foldl (fun (s : Regs) n => s.union (E[n]?.getD {})) {}
      let ds := (defs i).map fun d => id.getD d 0
      let mut new := if ds.isEmpty then out else out.filter fun x => !ds.contains (x / 2 ^ 20) && !ds.contains (x % 2 ^ 20)
      match i with
      | .alu d _ xs => if !guards && (live[pc + 1]?.getD {}).contains d then
          let d := id.getD d 0
          let us := (srcs xs).eraseDups
          for x in out do
            if x / 2 ^ 20 == d || x % 2 ^ 20 == d then
              let s := x / 2 ^ 20 + x % 2 ^ 20 - d
              for u in us do
                let u := id.getD u 0
                if u != s && s != d then new := new.insert (if u ≤ s then u * 2 ^ 20 + s else s * 2 ^ 20 + u)
          for u in us do for v in us do if u < v then new := new.insert (key u v)
      | .br (some (p, _)) .. | .steer p .. => if guards then for s in live[pc]! do if s != p then new := new.insert (key p s)
      | _ => pure ()
      if new.size != E[pc]!.size then
        E := E.set! pc new
        grew := true
    return if grew then go id guards E else E

/-- How to walk: the registers to keep at each instruction, those to tell apart there, those whose values may not be
merged, and the pairs that may not be merged at once. -/
structure Guide where
  keep : Array (List Nat)
  split : Array (List Nat)
  tight : Array Regs
  ties : Ties

def guide (code : Array Instr) (ties : Ties) (live : Array Regs) (needs : Nat → Instr → List Nat) (tight : Array Regs) :
    Guide where
  keep := live.map (·.toList.mergeSort)
  split := (Array.range code.size).map fun pc =>
    let i := code[pc]!
    needs pc i ++ if (defs i).any fun d => (i.successors pc).any fun n => (live[n]?.getD {}).contains d then sources i else []
  tight
  ties

def Guide.loose (G : Guide) (pc r : Nat) : Bool := !(G.tight[pc]?.getD {}).contains r

/-- Keep what matters at `pc`, in order of the registers. An environment out of a step is in order but for a few new values
in front. -/
def Guide.trim (G : Guide) (pc : Nat) (a : Abs) : Abs :=
  { a with env := both (G.keep[pc]?.getD []) (a.env.foldr insert []) }
where
  insert (x : Nat × AVal) : List (Nat × AVal) → List (Nat × AVal)
    | [] => [x]
    | y :: ys => if x.1 < y.1 then x :: y :: ys else if x.1 == y.1 then x :: ys else y :: insert x ys
  both : List Nat → List (Nat × AVal) → List (Nat × AVal)
    | [], _ | _, [] => []
    | r :: rs, x :: xs => if r < x.1 then both rs (x :: xs) else if r == x.1 then x :: both rs xs else both (r :: rs) xs
  termination_by rs xs => rs.length + xs.length

/-- One state for both, if they differ in loose registers only, whose values are done meeting. A register with too many
values becomes unknown, and is named. -/
def Guide.merge? (G : Guide) (pc : Nat) (a b : Abs) : Option (Abs × List Nat) := do
  guard ({ a with env := [] } = { b with env := [] })
  let (env, differ, many) ← both a.env b.env
  guard (differ.all fun r => differ.all fun s => r ≤ s || !G.ties.has pc r s)
  return ({ a with env }, many)
where
  /-- The environment, the registers that differ, and those with too many values. -/
  both : List (Nat × AVal) → List (Nat × AVal) → Option (List (Nat × AVal) × List Nat × List Nat)
    | [], ys => if ys.all fun y => G.loose pc y.1 then some ([], ys.map (·.1), []) else none
    | xs, [] => if xs.all fun x => G.loose pc x.1 then some ([], xs.map (·.1), []) else none
    | x :: xs, y :: ys =>
      if x == y then (both xs ys).map fun (env, d) => (x :: env, d)
      else if x.1 < y.1 then if G.loose pc x.1 then (both xs (y :: ys)).map fun (env, d, m) => (env, x.1 :: d, m) else none
      else if y.1 < x.1 then if G.loose pc y.1 then (both (x :: xs) ys).map fun (env, d, m) => (env, y.1 :: d, m) else none
      else if !G.loose pc x.1 then none
      else (both xs ys).map fun (env, d, m) =>
        let cs := y.2.all.2.foldl (fun cs c => cs.insert c) x.2.all.2
        if x.2.all.1 != y.2.all.1 then (env, x.1 :: d, m)
        else if cs.length > 8 then (env, x.1 :: d, x.1 :: m)
        else ((x.1, .any x.2.all.1 cs) :: env, x.1 :: d, m)
  termination_by xs ys => xs.length + ys.length

/-- Walk lane `t` through `step`, which may also learn, the first instruction with a new state first. Also returns the
registers that took too many values. -/
@[specialize] def walk {α} (k : Program) (G : Guide) (t : Nat) (start : Abs) (s : α)
    (step : α → Nat → Abs → α × Except String (List (Nat × Abs))) : Except Stop (α × Table × List Nat) := Id.run do
  let mut s := s
  let mut T : Array (List Abs) := Array.replicate k.code.size []
  let mut work := T
  let mut lost := []
  let mut n := 0
  T := T.set! 0 [start]
  work := work.set! 0 [start]
  let mut pc := 0
  while pc < work.size do
    let todo := work[pc]!
    if todo.isEmpty then
      pc := pc + 1
      continue
    work := work.set! pc []
    let now := pc
    for a in todo do
      -- A state may have been merged into another since.
      if !T[now]!.contains a then continue
      for a in a.split (G.split[now]?.getD []) do
        let (s', out) := step s now a
        s := s'
        match out with
        | .error why => return .error (.refused now t why)
        | .ok next =>
          for (pc', a') in next do
            let a' := G.trim pc' a'
            let xs := T[pc']?.getD []
            if xs.any (·.covers a') then continue
            let old := xs.findSome? fun x => (G.merge? pc' x a').map (x, ·)
            let (xs, a') := match old with
              | some (x, m, _) => (xs.erase x, m)
              | none => (xs, a')
            if let some (_, _, many) := old then lost := many ++ lost
            if xs.length ≥ bound then
              match busiest xs with
              | some r => return .error (.counter r)
              | none => return .error (.refused pc' t "too many states")
            n := n + 1
            if n > 1000000 then return .error (.refused pc' t "too many states")
            T := T.set! pc' (a' :: xs)
            work := work.modify pc' (a' :: ·)
            pc := min pc pc'
  return .ok (s, { states := T, size := T.foldl (fun n xs => n + xs.length) 0 }, lost)

/-- Registers a lane walk must know at an instruction: SMEM addresses, instruction descriptors, branches, and
the parity and the count at a barrier that `ours` names. -/
def needs (ours : Nat → Bool) (pc : Nat) : Instr → List Nat
  | .init a x | .bulkStore a (some x) => srcs [a.reg, x]
  | .wait _ a x | .arrive _ a x | .expect _ a x => srcs (if ours pc then [a.reg, x] else [a.reg])
  | .named x => srcs [x]
  | .cp a _ n => srcs (a.reg :: n.toList)
  | .cpArrive a => srcs [a.reg]
  | .copy a w n => srcs ([a.reg, w.reg] ++ n.toList)
  | .mma a b desc => srcs [a, b, desc]
  | .commit a | .bulkStore a _ | .load _ a _ | .store a _ => srcs [a.reg]
  | .br (some (p, _)) .. | .steer p .. => [p]
  | _ => []

/-- Lane walks compute with `Instr.alu` and shared broadcasts alone. -/
def exact : Instr → Bool
  | .alu .. | .cast .. => true
  | _ => false

/-- Fill the plan's tables for the instruction a lane is about to run. -/
def learn (k : Program) (C : Plan) (t pc : Nat) (a : Abs) : Plan :=
  match k.code[pc]? with
  | some (.init x _) => match C.offset t a x with
    | .ok w => if C.words.contains w && (C.initBy.lookup w).isNone then { C with initBy := (w, t) :: C.initBy } else C
    | _ => C
  | some (.store x n) | some (.cp x n _) => match C.offset t a x with
    | .ok x => if C.apart x n then C else
      { C with owners := (List.range ((n + 3) / 4)).foldl (fun os i =>
        if (os.lookup (x / 4 + i)).isSome then os else (x / 4 + i, t) :: os) C.owners }
    | _ => C
  -- Assume what an unknown descriptor makes of the operands only where it matters.
  | some (.mma x y desc) =>
    if C.kMajor.contains pc || (a.number t desc).isOk || (C.operands t pc ((C.spans.lookup pc).getD (0, 0)) a x y desc).isOk then C
    else { C with kMajor := pc :: C.kMajor }
  | _ => C

/-! ## What the elected lanes do, whatever the channel -/

/-- Offsets seen at each program counter: of copies, bulk stores, barriers, and loads and stores, and pairs for MMA
operands. -/
structure Sites where
  data : List (Nat × Nat) := []
  copies : List (Nat × Nat) := []
  stores : List (Nat × Nat) := []
  words : List (Nat × Nat) := []
  mmas : List (Nat × Nat × Nat) := []
  deriving Inhabited

/-- A plan for no channel, where every barrier is another's. -/
def nobody (k : Program) : Plan where
  view := {
    chan := {
      depth := 0, producers := [], consumers := [], writes := [], reads := [], scope := .cta
      fullTo := [], emptyTo := [], fill := [], word := [], pair := [] }
    roles := [] }
  uniform := true
  -- A ring that names no buffer lies past the window the certificate knows, so the window is as large as can be.
  size := 2 ^ 18
  full := 0
  empty := 0
  bufs := []
  tmem := false
  producer := []
  consumer := []
  bytes := (which fun i => i matches .copy .. | .bulkStore ..).map (·, 0)
  spans := (which fun i => i matches .mma ..).map (·, 0, 0)
where
  which (p : Instr → Bool) : List Nat := (List.range k.code.size).filter fun pc => k.code[pc]?.any p

def Sites.see (S : Sites) (C : Plan) (t pc : Nat) (a : Abs) (i : Option Instr) : Sites :=
  let seen (x : Addr) (add : Nat → Sites) := match C.offset t a x with
    | .ok x => add x
    | .error _ => S
  match i with
  | some (.copy d _ _) => seen d fun x => { S with copies := S.copies.insert (pc, x) }
  | some (.bulkStore d _) => seen d fun x => { S with stores := S.stores.insert (pc, x) }
  | some (.wait _ x _) | some (.arrive _ x _) | some (.expect _ x _) | some (.init x _) | some (.commit x) | some (.cpArrive x) =>
      seen x fun x => { S with words := S.words.insert (pc, x) }
  | some (.load _ x _) | some (.store x _) | some (.cp x _ _) => seen x fun x => { S with data := S.data.insert (pc, x) }
  | some (.mma x y _) =>
    -- Collect starts before the span (and hence the swizzle) is known. Plan.act checks both.
    let start (x : Src) := match a.val t x with
      | some (.wide c) | some (.dsc c) => some (16 * c)
      | _ => none
    match start x, start y with
    | some x, some y => { S with mmas := S.mmas.insert (pc, x, y) }
    | _, _ => S
  | _ => S

/-- Walk the first lane of each warp, elected, past whatever stops it. -/
partial def sites (k : Program) (T : Ties) (shared : List Nat) : Sites :=
  let l := live k.code (needs fun _ => false) exact
  let walks := (List.range ((k.threads + 31) / 32)).map fun w => Task.spawn fun _ => go (32 * w) l 100
  walks.foldl (init := {}) fun S w => let S' := w.get
    { copies := S.copies ++ S'.copies, stores := S.stores ++ S'.stores, words := S.words ++ S'.words,
      data := S.data ++ S'.data, mmas := S.mmas ++ S'.mmas }
where
  go (t : Nat) (l : Array Regs) (tries : Nat) : Sites :=
    match walk k (guide k.code T l (needs fun _ => false) #[]) t { ghost := { cont := [] } } (({} : Sites), { nobody k with shared }, 0)
      fun (S, C, n) pc a =>
      let C := learn k C t pc a
      -- What a long walk has seen so far will do.
      ((S.see C t pc a k.code[pc]?, C, n + 1), .ok <| if n > 50000 then [] else match C.step k t true pc a with
        | .ok next => next
        | .error _ => (k.code[pc]?.elim [] (·.successors pc)).map (·, a.kill (k.code[pc]?.elim [] defs))) with
    | .ok ((S, _), _) => S
    | .error (.counter r) => if tries = 0 then {} else go t (l.map (·.erase r)) (tries - 1)
    | .error _ => {}

/-- Offset, bytes per stage and stages of every SMEM buffer of the kernel. -/
abbrev Buffers := List (Nat × Nat × Nat)

def bufferAt (bufs : Buffers) (x : Nat) : Option (Nat × Nat × Nat) := bufs.find? fun (o, b, d) => o ≤ x && x < o + b * d

/-- Where the pieces of a buffer's stage start that these offsets begin; one that is alone is the whole stage. -/
def cuts (seen : List (Nat × Nat)) : Nat × Nat × Nat → List Nat
  | (o, b, d) =>
    let xs := (seen.filterMap fun (_, x) => if o ≤ x && x < o + b * d then some ((x - o) % b) else none).eraseDups.mergeSort
    if xs.length ≤ 1 then [0] else xs

/-- From each start to the next one. -/
def pieces (b : Nat) : List Nat → List (Nat × Nat)
  | x :: y :: xs => (x, y - x) :: pieces b (y :: xs)
  | [x] => [(x, b - x)]
  | [] => []

/-- The sizes of these copies: each brings a piece. -/
def sizes (bufs : Buffers) (seen : List (Nat × Nat)) : List (Nat × Nat) :=
  (seen.map (·.1)).eraseDups.filterMap fun pc =>
    let ns := (seen.filter (·.1 == pc)).filterMap fun (_, x) => (bufferAt bufs x).map fun (o, b, d) =>
      ((pieces b (cuts seen (o, b, d))).lookup ((x - o) % b)).getD b
    match ns.eraseDups with
    | [n] => some (pc, n)
    | _ => none

/-- An operand may reach to the end of its stage. -/
def extents (bufs : Buffers) (S : Sites) : List (Nat × Nat × Nat) :=
  (S.mmas.map (·.1)).eraseDups.filterMap fun pc =>
    let rest x := (bufferAt bufs x).map fun (o, b, _) => b - (x - o) % b / 1024 * 1024
    let ns := (S.mmas.filter (·.1 == pc)).map fun (_, x, y) => (rest x, rest y)
    let most (xs : List (Option Nat)) : Option Nat := do return (← xs.mapM id).foldl max 0
    do return (pc, ← most (ns.map (·.1)), ← most (ns.map (·.2)))

/-! ## One channel -/

/-- Whether the barrier at `pc` may be the channel's. -/
def ours (S : Sites) (C : Plan) (pc : Nat) : Bool :=
  let ws := S.words.filter (·.1 == pc)
  ws.isEmpty || ws.any fun x => C.words.contains x.2

/-- What the channel's own barriers, parities and stage addresses are computed from. -/
def precise (k : Program) (S : Sites) (C : Plan) : Array Regs :=
  let inside (x : Nat) := !C.apart x 1
  let near : Regs := .ofList <| (S.data ++ S.copies ++ S.stores).filterMap (fun (pc, x) => if inside x then some pc else none) ++
    S.mmas.filterMap fun (pc, x, y) => if inside x || inside y then some pc else none
  let own (pc : Nat) : Instr → Bool
    | .wait .. | .arrive .. | .expect .. | .init .. | .commit _ | .cpArrive _ => ours S C pc
    | .cp .. | .copy .. | .bulkStore .. | .mma .. | .load .. | .store .. => near.contains pc
    | _ => false
  -- Keep a bounded loop's induction variable correlated with its other cursors, even if the
  -- comparison only bounds a read in another channel.
  let back (pc p n : Nat) : Bool := n < pc && match k.code[pc-1]? with
    | some (.alu r (.cmp ..) [.reg _, .imm _]) => r == p
    | _ => false
  live k.code (fun pc i => if own pc i then needs (fun _ => true) pc i else match i with
    | .br (some (p, _)) _ n | .steer p _ n => if back pc p n then [p] else []
    | _ => []) exact

/-- The last `bar.warp.sync` before each arrival of a side whose elected lanes signal. -/
def rallies (k : Program) (S : Sites) (C : Plan) : List Nat :=
  let words := [FencePolicy.Side.producer, .consumer].flatMap fun s =>
    if (C.crews s).any (·.mech == .warps) then (List.range C.depth).map (C.word s) else []
  let arrives := S.words.filterMap fun (pc, x) =>
    if words.contains x && k.code[pc]?.any (· matches .arrive ..) then some pc else none
  (arrives.eraseDups.filterMap fun pc => (List.range pc).reverse.find? fun i => k.code[i]? == some .rally).eraseDups

/-- The buffer of a TMA ring that names none: `tx` bytes per stage, placed by the first copy its producer issues. -/
def place (k : Program) (T : Ties) (S : Sites) (C : Plan) (tx : Nat) : Except (Nat × Nat × String) Plan := do
  let G := guide k.code T (live k.code (needs (ours S C)) exact) (needs (ours S C)) #[]
  -- The stage lies past the window, so any address passes here; the search that follows checks the result.
  let some producer := C.producer.head? | throw (0, 0, "no producer")
  let base := C
  let mut C := { C with bufs := [(2 ^ 18, tx)], fills := [⟨(2 ^ 18, tx), 0, tx⟩], size := 2 ^ 18, fresh := true }
  let mut worst := (0, producer.first, "no copy places this channel's stages")
  let mut work := #[(0, C.start producer.first true)]
  let mut i := 0
  while i < work.size && i < 100 * k.code.size do
    let some (pc, a) := work[i]? | throw worst
    i := i + 1
    C := learn k C producer.first pc a
    if let some (.copy d _ _) := k.code[pc]? then
      let x ← (C.offset producer.first a d).mapError (pc, producer.first, ·)
      let o := x - tx * C.slot a.ghost
      return { base with bufs := [(o, tx)], size := o + tx * C.depth }
    match C.step k producer.first true pc a with
    | .error why => if pc ≥ worst.1 then worst := (pc, producer.first, why)
    | .ok next =>
      for (pc', a') in next do
        let s := (pc', G.trim pc' a')
        if !work.contains s then work := work.push s
  throw worst

/-! ## All lanes at once

An object two tasks can reach costs each an atomic count at every use, so each task works on copies of its own. `shown`
compares the copies with the originals. -/

@[noinline] private def pair {α β} (a : α) (b : β) : α × β := (a, b)
private def pairs (xs : List (Nat × Nat)) : List (Nat × Nat) := xs.map fun x => pair x.1 x.2
@[noinline] private def fill (b : Nat × Nat) (x n : Nat) : Fill := ⟨b, x, n⟩
@[noinline] private def any (f : Form) (cs : List Nat) : AVal := .any f cs
private def value : AVal → AVal
  | .any f cs => any f (cs.map (·))
  | v => v.all.1.at (v.all.2.headD 0)

def _root_.Warpdrive.Tier2.Plan.copy (C fresh : Plan) : Plan := { C with
  view := fresh.view
  policy := fresh.policy
  producer := fresh.producer
  consumer := fresh.consumer
  bufs := pairs C.bufs
  initBy := pairs C.initBy
  bytes := pairs C.bytes
  spans := C.spans.map fun x => pair x.1 (pair x.2.1 x.2.2)
  rallies := C.rallies.map (·)
  shared := C.shared.map (·)
  fills := C.fills.map fun f => fill (pair f.buf.1 f.buf.2) f.start f.bytes
  owners := pairs C.owners
  kMajor := C.kMajor.map (·) }

def Guide.copy (G : Guide) : Guide where
  keep := G.keep.map (·.map (·))
  split := G.split.map (·.map (·))
  tight := G.tight.map regs
  ties := {
    id := .ofList (G.ties.id.fold (fun xs a b => pair a b :: xs) [])
    pairs := G.ties.pairs.map regs
    guards := G.ties.guards.map regs }
where
  regs (rs : Regs) : Regs := .ofList rs.toList

/-- Walk one lane. This also gives the plan the walk fills in and the registers with too many values. -/
def one (k : Program) (G : Guide) (C : Plan) (t : Nat) (lead : Bool) : Except Stop (Plan × Table × List Nat) :=
  walk k G t (C.start t lead) C fun C pc a => let C := learn k C t pc a; (C, C.step k t lead pc a)

/-- `owners` gives a byte one lane for all epochs. -/
def layouts : String := "two lanes store the same byte from different instructions (layout limit or possible race): " ++
  "wdcheck gives every byte one lane for all epochs, and has not shown that these stores are in different ones"

/-- Two lanes that store the same bytes at one instruction overlap. If the owner stores them at others only, the epochs
may differ, and the plan is what cannot say so. -/
def disputed (k : Program) (G : Guide) (C : Plan) : Stop → Stop
  | .refused pc t why => Id.run do
    let some (w, u) := C.owners.find? fun (w, _) => (List.range 4).any fun i => why == Plan.taken (4 * w + i)
      | return .refused pc t why
    let here := walk k G u (C.start u true) false fun hit pc' a =>
      (hit || pc' == pc && match k.code[pc]? with
        | some (.store x n) | some (.cp x n _) => (C.offset u a x).toOption.any fun x => x / 4 ≤ w && w < (x + n + 3) / 4
        | _ => true, C.step k u true pc' a)
    return match here with
      | .ok (false, _) => if u == t then .refused pc t why else .refused pc t layouts
      | _ => .refused pc t why
  | stop => stop

/-- The instructions before an `mbarrier.init`. -/
partial def early (code : Array Instr) (E : Array Bool := .replicate code.size false) : Array Bool :=
  let E' := (Array.range code.size).foldr (init := E) fun pc E =>
    E.set! pc (code[pc]! matches .init .. || (code[pc]!.successors pc).any fun n => E[n]?.getD false)
  if E' == E then E else early code E'

/-- Note which mbarriers lane `t` initializes. -/
def inits (k : Program) (G : Guide) (E : Array Bool) (C : Plan) (t : Nat) : Plan :=
  match walk k G t (C.start t true) C fun C pc a =>
    let C := learn k C t pc a; (C, if E[pc]?.getD false then C.step k t true pc a else .ok []) with
  | .ok (C, _) => C
  | .error _ => C

/-- Lanes whose walks are all closed, and how many states those have. -/
abbrev Shown (k : Program) (C : Plan) (split : Array (List Nat)) :=
  { x : List Nat × Nat // ∀ t ∈ x.1, ∀ lead, ∃ T, C.closed k t lead split T = true }

def shown (k : Program) (C : Plan) (G : Guide) : List Nat → Except Stop (Shown k C G.split)
  | [] => .ok ⟨([], 0), nofun⟩
  | t :: ts => do
    let (_, T, _) ← one k G C t true
    -- Elected or not, a lane that meets no `elect.sync` and is no engine's lane does the same.
    let same := C.start t true = C.start t false && (List.range T.states.size).all fun pc =>
      T.states[pc]!.isEmpty || !(k.code[pc]! matches .elect ..)
    let F ← if same then pure T else (one k G C t false).map (·.2.1)
    if h : C.closed k t true G.split T.states = true ∧ C.closed k t false G.split F.states = true then
      let size := T.size + F.size
      let ⟨(us, n), rest⟩ ← shown k C G ts
      return ⟨(t :: us, n + size), fun u m lead => by
        rcases List.mem_cons.1 m with rfl | m
        · cases lead
          · exact ⟨_, h.2⟩
          · exact ⟨_, h.1⟩
        · exact rest u m lead⟩
    else throw (.refused 0 t "Plan.closed rejects the lane states")

structure Found (k : Program) where
  plan : Plan
  split : Array (List Nat)
  states : Nat
  closed : ∀ t < k.threads, ∀ lead, ∃ T, plan.closed k t lead split T = true

/-- Reads the program and the channel's plan once more. -/
abbrev Fresh := Unit → Except String (Program × Plan)

def everyone (k : Program) (C : Plan) (G : Guide) (fresh : Fresh) : Except Stop (Found k) := do
  let tasks := (List.range 32).map fun i => Task.spawn fun _ => show Except Stop (Shown k C G.split) from do
    let (k', C') ← (fresh ()).mapError (.refused 0 0)
    let G' := G.copy
    let C' := C.copy C'
    let r ← shown k' C' G' ((List.range k'.threads).filter (· % 32 = i))
    if h : k' = k ∧ C' = C ∧ G'.split = G.split then return h.1 ▸ h.2.1 ▸ h.2.2 ▸ r
    else throw (.refused 0 0 "a task's copy differs")
  let mut worst : Option (Nat × Nat × String) := none
  let mut all : Shown k C G.split := ⟨([], 0), nofun⟩
  for t in tasks do
    match (t.get : Except Stop (Shown k C G.split)) with
    | .ok r => all := ⟨(r.1.1 ++ all.1.1, r.1.2 + all.1.2), fun u m => (List.mem_append.1 m).elim (r.2 u) (all.2 u)⟩
    | .error (.counter r) => throw (.counter r)
    | .error (.refused pc t why) => if worst.all fun w => t < w.2.1 then worst := some (pc, t, why)
  if let some (pc, t, why) := worst then throw (.refused pc t why)
  if h : ∀ t < k.threads, t ∈ all.1.1 then
    return { plan := C, split := G.split, states := all.1.2, closed := fun t l => all.2 t (h t l) }
  else throw (.refused 0 0 "a lane was not walked")

partial def run (bufs : Buffers) (T : Ties) (S : Sites) (k : Program) (fresh : Fresh) (C : Plan) :
    Except (Nat × Nat × String) (Found k) :=
  -- Where the instruction gives its size, the plan has nothing to assume.
  let mapped (seen : List (Nat × Nat)) := seen.filter fun x => k.code[x.1]?.any (· matches .copy _ _ none | .bulkStore _ none)
  go { C with
    bytes := sizes bufs (mapped S.copies) ++ sizes bufs (mapped S.stores)
    spans := extents bufs S
    rallies := rallies k S C
    fills := C.bufs.flatMap fun b => (pieces b.2 (cuts S.copies (b.1, b.2, C.depth))).map fun (x, n) => ⟨b, x, n⟩ }
    (live k.code (needs (ours S C)) exact) 0
where
  tight := precise k S C
  go (C : Plan) (l : Array Regs) (tries : Nat) : Except (Nat × Nat × String) (Found k) := do
    match lanes C (guide k.code T l (needs (ours S C)) tight) with
    | .ok f => .ok f
    | .error (.refused pc t why) => .error (pc, t, why)
    | .error (.counter r) =>
      if tries > 200 then .error (0, 0, "too many counters") else go C (l.map (·.erase r)) (tries + 1)
  /-- The first lane of each warp shows which registers count without end, and a crew of
  threads who stores what. -/
  lanes (C : Plan) (G : Guide) : Except Stop (Found k) := do
    let mut C := (List.range k.threads).foldl (inits k G (early k.code)) C
    let mut G := G
    -- The crews first: an assumption that is missing shows there.
    let warps := (List.range ((k.threads + 31) / 32)).map (32 * ·)
    let stores := C.producer.flatMap fun c => if c.elected then [] else List.range' c.first c.lanes
    let firsts := ((C.producer ++ C.consumer).map Crew.first ++ stores ++ warps).eraseDups
    for t in firsts do
      let (C', _, lost) ← (one k G C t true).mapError (disputed k G C)
      C := C'
      if !lost.isEmpty then G := { G with keep := G.keep.map (·.filter (!lost.contains ·)) }
    (everyone k C G fresh).mapError (disputed k G C)

end Warpdrive.Tier2.Search
