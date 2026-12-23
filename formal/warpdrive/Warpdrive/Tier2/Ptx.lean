import Warpdrive.Tier2.Spec

/-! # Decoding PTX text

One entry, one statement per line, as NVVM prints it. The decoder is part of the semantics: it is
trusted, and it runs only as compiled code. It is closed under refusal. A line it cannot split fails
the whole module; an instruction it does not model becomes `Instr.bad`, which is undefined to reach.

An operation that only writes registers may be left inexact (`havoc`): the table `registerOps` names those.
Operations in `inert` do nothing in this semantics, and `Tier2.md` says why each may be ignored. -/
namespace Warpdrive.Tier2.Ptx
open FencePolicy (Kind)

/-! ## Lexing -/

/-- A form feed separates tokens for `ptxas`, though not for `Char.isWhitespace`. So `String.trim` keeps one, and a token
with it matches nothing the decoder knows. From such a token the decoder may only know less: never let a check pass
because a token is not something. -/
def blank (c : Char) : Bool := c.isWhitespace || c == '\x0c' || c == '\x0b'

/-- An identifier (PTX ISA 9.5 §4.4). -/
def identifier (s : String) : Bool :=
  let follow (c : Char) := c.isAlphanum || c == '_' || c == '$'
  match s.toList with
  | [] => false
  | c :: cs => cs.all follow && (c.isAlpha || ((c == '_' || c == '$' || c == '%') && !cs.isEmpty))

/-- Split at top-level commas: `{..}` and `[..]` keep theirs. -/
def operands (s : String) : List String :=
  let (cur, out, _) := s.foldl (init := ("", #[], 0)) fun (cur, out, depth) c =>
    if c == ',' && depth == 0 then ("", out.push cur, depth)
    else (cur.push c, out, if c == '{' || c == '[' then depth + 1 else if c == '}' || c == ']' then depth - 1 else depth)
  (out.push cur).toList.map String.trim |>.filter (!·.isEmpty)

def inside (l r s : String) : Option String :=
  if s.startsWith l && s.endsWith r && s.length ≥ l.length + r.length then
    some ((s.drop l.length).dropRight r.length).trim
  else none

/-- Integer literals of PTX that kernels use. `w` is the width of the context. -/
def literal (w : Nat) (s : String) : Option Nat := do
  let n ← if s.startsWith "0x" then
      let ds := (s.drop 2).toList
      if ds.isEmpty then none else
      (ds.foldlM (init := 0) fun (n : Nat) (c : Char) =>
        if c.isDigit then some (n * 16 + (c.toNat - '0'.toNat))
        else if 'a' ≤ c && c ≤ 'f' then some (n * 16 + (c.toNat - 'a'.toNat + 10))
        else if 'A' ≤ c && c ≤ 'F' then some (n * 16 + (c.toNat - 'A'.toNat + 10)) else none).map Int.ofNat
    else s.toInt?
  guard (-(2 ^ w : Int) < n && n < (2 ^ w : Int))
  -- A leading zero would be octal.
  guard (!((s.startsWith "0" && !s.startsWith "0x" && s.length > 1) || s.startsWith "-0"))
  return (n % (2 ^ w : Int)).toNat

/-! ## Registers

Every register of the module, of any type, gets its own number. -/

structure Names where
  locals : List (String × Nat) := []

def files : List (String × Nat) :=
  [("%rd", 0), ("%rs", 1), ("%rq", 2), ("%fd", 3), ("%r", 4), ("%p", 5), ("%f", 6), ("%h", 7), ("%b", 8)]

def Names.reg (n : Names) (s : String) : Option Nat :=
  if let some r := n.locals.lookup s then some r else
  files.findSome? fun (pre, i) => do
    guard (s.startsWith pre)
    let ds := s.drop pre.length
    -- `%r07` is another name than `%r7` and may not share its number.
    guard (!ds.isEmpty && ds.all Char.isDigit && (ds == "0" || !ds.startsWith "0"))
    return 16 * (← ds.toNat?) + i

def Names.isPred (n : Names) (s : String) : Bool := (n.locals.lookup s).isSome || ((n.reg s).any (· % 16 == 5))

/-- Destinations: `r`, `r|p`, `{r, r}`; `_` discards. -/
def Names.dests (n : Names) (s : String) : Option (List Nat) :=
  let names := match inside "{" "}" s with
    | some b => operands b
    | none => (s.splitOn "|").map String.trim
  (names.filter (· != "_")).mapM n.reg

def shmem : String := "__dynamic_shmem__0"

def Names.src (n : Names) (w : Nat) (s : String) : Option Src :=
  if s == shmem then some .base
  else if let some r := n.reg s then some (.reg r)
  else (literal w s).map .imm

def Names.addr (n : Names) (s : String) : Option Addr := do
  let body ← inside "[" "]" s
  match (body.splitOn "+").map String.trim with
  | [r] => return ⟨← n.src 32 r, 0⟩
  | [r, d] => return ⟨← n.src 32 r, ← literal 32 d⟩
  | _ => none

/-! ## Instructions -/

/-- Operations that write their first operand and nothing else. Their results may be left arbitrary. `shfl` and `vote`
are not among them: the lanes of a warp meet there, and the semantics pairs them up for `Instr.cast` alone. -/
def registerOps : List String := ["abs", "add", "addc", "and", "bfe", "bfi", "bfind", "bmsk", "brev", "clz", "cnot", "copysign",
  "cos", "cvt", "cvta", "div", "dp2a", "dp4a", "ex2", "fma", "lg2", "lop3", "mad", "madc", "max", "min", "mov", "mul",
  "mul24", "neg", "not", "or", "popc", "prmt", "rcp", "rem", "rsqrt", "sad", "selp", "set", "setp", "shf", "shl", "shr",
  "sin", "slct", "sqrt", "sub", "subc", "szext", "tanh", "testp", "xor"]

/-- Prefixes of operations this semantics gives no effect: they only add order (so leaving them out adds
races), end a resource's lifetime, change a register budget or touch global memory. -/
def inert : List String := ["setmaxnreg.dec.", "setmaxnreg.inc.", "fence.mbarrier_init.", "fence.proxy.", "fence.acq_rel.", "fence.sc.",
  "membar.", "bar.warp.sync", "barrier.sync", "barrier.cta.sync", "bar.sync", "bar.cta.sync", "st.global.",
  "tcgen05.relinquish_alloc_permit.", "tcgen05.dealloc."]

def bits (op : String) : Option Nat :=
  match op.splitOn "." |>.getLast? with
  | some "b16" | some "u16" | some "s16" => some 16
  | some "b32" | some "u32" | some "s32" => some 32
  | some "b64" | some "u64" | some "s64" => some 64
  | some "b8" | some "u8" | some "s8" => some 8
  | some "f32" => some 32
  | some "f64" => some 64
  | some "b128" => some 128
  | _ => none

def width (op : String) : Option Nat := do
  let parts := op.splitOn "."
  return (if parts.contains "v2" then 2 else if parts.contains "v4" then 4 else 1) * ((← bits op) / 8)

def comparison : String → Option Cmp
  | "eq" => some .eq | "ne" => some .ne | "lt" => some .lt | "le" => some .le | "gt" => some .gt | "ge" => some .ge
  | _ => none

/-- Special registers with one value in the whole CTA. -/
def ctaWide : List String := ["%ctaid.x", "%ctaid.y", "%ctaid.z", "%nctaid.x", "%nctaid.y", "%nctaid.z", "%ntid.x", "%ntid.y", "%ntid.z"]

/-- Register operations modeled exactly. -/
def exact (n : Names) (op : String) (args : List String) : Option (List Instr) := do
  let un (f : Alu) (w : Nat) (d a : String) := do return [Instr.alu (← n.reg d) f [← n.src w a]]
  let bin (f : Alu) (w : Nat) (d a b : String) (v := w) := do
    return [Instr.alu (← n.reg d) f [← n.src w a, ← n.src v b]]
  let ty := (op.splitOn ".").getLast?.getD ""
  let integer := ["b32", "u32", "s32", "b64", "u64", "s64"].contains ty
  match op.splitOn ".", args with
  | ["mov", "pred"], [d, a] => if n.isPred a then return [.alu (← n.reg d) .por [.reg (← n.reg a), .imm 0]] else un (.mov 1) 1 d a
  | ["mov", _], [d, "%tid.x"] => return [.alu (← n.reg d) (.mov 32) [.tid]]
  | ["mov", _], [d, "%laneid"] => return [.alu (← n.reg d) (.mov 32) [.laneid]]
  | ["mov", _], [d, a] =>
    guard integer
    let w ← bits op
    if ctaWide.contains a then return [.alu (← n.reg d) (.mov w) [.launch a]]
    if let some parts := inside "{" "}" a then
      guard (w == 64)
      let [x, y] := operands parts | none
      return [.alu (← n.reg d) .pack [← n.src 32 x, ← n.src 32 y]]
    if let some parts := inside "{" "}" d then
      guard (w == 64)
      let [x, y] := operands parts | none
      let half (f : Alu) (r : String) := do if r == "_" then return [] else return [Instr.alu (← n.reg r) f [← n.src 64 a]]
      return (← half .lo x) ++ (← half .hi y)
    un (.mov w) w d a
  | [f, _], [d, a, b] =>
    guard (integer || ty == "pred")
    if ty == "pred" then
      match f with
      | "and" => bin .pand 1 d a b | "or" => bin .por 1 d a b | "xor" => bin .pxor 1 d a b | _ => none
    else
      let w ← bits op
      match f with
      | "add" => bin (.add w) w d a b | "sub" => bin (.sub w) w d a b
      | "and" => bin .and w d a b | "or" => bin .or w d a b | "xor" => bin .xor w d a b
      | "shl" => bin (.shl w) w d a b (v := 32)
      | "shr" => guard (ty.startsWith "u" || ty.startsWith "b"); bin (.shr w) w d a b (v := 32)
      | _ => none
  | ["mad", "lo", _], [d, a, b, c] => guard integer; let w ← bits op; return [.alu (← n.reg d) (.mad w) [← n.src w a, ← n.src w b, ← n.src w c]]
  | ["mul", "lo", _], [d, a, b] => guard integer; let w ← bits op; return [.alu (← n.reg d) (.mad w) [← n.src w a, ← n.src w b, .imm 0]]
  | ["neg", _], [d, a] => guard integer; let w ← bits op; return [.alu (← n.reg d) (.sub w) [.imm 0, ← n.src w a]]
  | ["not", "pred"], [d, a] => un .pnot 1 d a
  | ["selp", _], [d, a, b, p] =>
    guard integer
    let w ← bits op
    return [.alu (← n.reg d) .sel [← n.src w a, ← n.src w b, .reg (← n.reg p)]]
  | ["setp", c, _], [d, a, b] =>
    guard integer
    let w ← bits op
    bin (.cmp (← comparison c) (ty.startsWith "s") w) w d a b
  | ["cvt", "u64", "u32"], [d, a] => un (.mov 32) 32 d a
  | ["shfl", "sync", "idx", "b32"], [d, a, "0", "31", "-1"] => return [.cast (← n.reg d) (← n.reg a)]
  | _, _ => none

/-- `ld.param` from a constant address: each register gets a value of the launch. The address must be a
name. It is not enough that it is no register, or `[\faddr]` would pass for a register `addr`. -/
def parameter (n : Names) (op : String) (args : List String) : Option (List Instr) := do
  guard (op.startsWith "ld.param.")
  let [d, a] := args | none
  let w ← bits op
  let x ← ((← inside "[" "]" a).splitOn "+").head?
  guard (identifier x.trim && !x.trim.startsWith "%" && (n.reg x.trim).isNone)
  let ds := match inside "{" "}" d with | some b => operands b | none => [d]
  (ds.mapIdx fun i r => (i, r)).filter (·.2 != "_") |>.mapM fun (i, r) => return .alu (← n.reg r) (.mov w) [.launch s!"{op} {a} {i}"]

def bulkCopy (op : String) : Bool :=
  (List.range 5).any fun d => op.startsWith
    s!"cp.async.bulk.tensor.{d + 1}d.shared::cta.global.tile.mbarrier::complete_tx::bytes"

/-- Memory and synchronization. -/
def effectful (n : Names) (op : String) (args : List String) : Option (List Instr) := do
  let a0 := args.head?.getD ""
  match op, args with
  | "bar.sync", ["0"] | "bar.cta.sync", ["0"] | "barrier.sync", ["0"] | "barrier.cta.sync", ["0"] => return [.sync]
  | "elect.sync", [d, "-1"] =>
    let [x, p] := (d.splitOn "|").map String.trim | none
    return [.elect (← n.dests x) (← n.reg p)]
  | "mbarrier.init.shared.b64", [a, c] | "mbarrier.init.shared::cta.b64", [a, c] => return [.init (← n.addr a) (← n.src 32 c)]
  | "mbarrier.try_wait.parity.shared.b64", p :: a :: x :: _ | "mbarrier.test_wait.parity.shared.b64", p :: a :: x :: _ =>
    return [.wait (← n.reg p) (← n.addr a) (← n.src 32 x)]
  | "mbarrier.arrive.shared.b64", [d, a, c] => return [.arrive (← n.dests d) (← n.addr a) (← n.src 32 c)]
  | "mbarrier.arrive.expect_tx.shared.b64", [d, a, c] => return [.expect (← n.dests d) (← n.addr a) (← n.src 32 c)]
  | "fence.proxy.async", [] | "fence.proxy.async.shared::cta", [] => return [.fence .smemAsync]
  | "tcgen05.fence::after_thread_sync", [] => return [.tfence true]
  | "tcgen05.fence::before_thread_sync", [] => return [.tfence false]
  | "tcgen05.wait::ld.sync.aligned", [] => return [.fence .tmemLoad]
  | "tcgen05.wait::st.sync.aligned", [] => return [.fence .tmemStore]
  | "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64", [a]
  | "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cta.b64", [a] => return [.commit (← n.addr a)]
  | _, _ =>
    if bulkCopy op then
      let (d :: _ :: w :: _) := args | none
      return [.copy (← n.addr d) (← n.addr w)]
    if op.startsWith "tcgen05.mma.cta_group::1." then
      let (_ :: a :: b :: _) := args | none
      return [.mma (.reg (← n.reg a)) (.reg (← n.reg b))]
    if op.startsWith "tcgen05.ld.sync.aligned." then return [.tmemLoad (← n.dests a0)]
    if op.startsWith "tcgen05.alloc.cta_group::1." then return [.store (← n.addr a0) 4]
    if op.startsWith "ld.shared." then
      let [d, a] := args | none
      return [.load (← n.dests d) (← n.addr a) (← width op)]
    if op.startsWith "st.shared." then
      let [a, _] := args | none
      return [.store (← n.addr a) (← width op)]
    if op.startsWith "ld.param." || op.startsWith "ld.global." || op.startsWith "ld.const." then return [.havoc (← n.dests a0)]
    if inert.any op.startsWith then return [.nop]
    none

def decodeOp (n : Names) (op : String) (args : List String) : List Instr :=
  if let some is := exact n op args then is
  else if let some is := parameter n op args then is
  else if let some is := effectful n op args then is
  else if registerOps.contains ((op.splitOn ".").head?.getD "") then
    match n.dests (args.head?.getD "") with
    | some ds => [.havoc ds]
    | none => [.bad s!"unreadable operands of {op}"]
  else [.bad s!"unmodeled instruction {op}"]

/-- A lane that runs this needs the rest of its warp: PTX defines `bar.sync` as `barrier.cta.sync.aligned`. -/
def together (op : String) : Bool := (op.splitOn ".").contains "aligned" || op.startsWith "bar.sync" || op.startsWith "bar.cta.sync"

/-! ## The module -/

/-- An instruction whose branch target is still a label. -/
inductive Item where
  | op (i : Instr)
  | jump (guard : Option (Nat × Bool)) (uni : Bool) (label : String)

structure Body where
  items : Array (Item × Nat × String) := #[]
  labels : Std.HashMap String Nat := {}
  /-- Enclosing `{ }` blocks, innermost first. -/
  blocks : List (Nat × List (String × Nat)) := []
  opened : Nat := 0
  closed : Bool := false

def Body.names (b : Body) : Names := ⟨b.blocks.flatMap (·.2)⟩

def scopeLabel (blocks : List (Nat × List (String × Nat))) (l : String) : String :=
  if l.startsWith "$" then l else s!"{(blocks.head?.map (·.1)).getD 0}/{l}"

def Body.instruction (b : Body) (line : Nat) (text : String) : Except String Body := do
  let (guard, rest) ← if text.startsWith "@" then
      let p := (text.drop 1).takeWhile (!blank ·)
      let (neg, p) := if p.startsWith "!" then (true, p.drop 1) else (false, p)
      match b.names.reg p with
      | some r => pure (some (r, !neg), (text.dropWhile (!blank ·)).trim)
      | none => .error s!"line {line}: unknown guard {p}"
    else pure (none, text)
  let op := rest.takeWhile (!blank ·)
  let tail := rest.drop op.length
  -- `ptxas` takes `bar.sync .aligned` and `add.s32%r1, ...`.
  -- Split at the blank, they would lose a modifier or an operand.
  let joint (c : Char) := c == '.' || c == ':'
  if joint op.back || joint (tail.dropWhile blank).front || !op.all fun c => c.isAlphanum || c == '_' || joint c then
    .error s!"line {line}: cannot tell the opcode from the operands of {text}"
  let args := operands tail
  let push (is : List Item) := { b with items := is.foldl (fun a i => a.push (i, line, text)) b.items }
  match op, args with
  | "bra", [l] => return push [.jump guard false (scopeLabel b.blocks l)]
  | "bra.uni", [l] => return push [.jump guard true (scopeLabel b.blocks l)]
  | "ret", [] | "exit", [] => return push [.op (if guard.isSome then .bad "guarded return" else .ret)]
  | _, _ =>
    let is := decodeOp b.names op args
    if together op then
      return push (if guard.isNone then .op .meet :: is.map .op else [.op (.bad s!"guarded {op}, which a warp must run together")])
    if guard.isNone then return push (is.map .op)
    -- A guarded register write may or may not happen; anything else guarded, a broadcast too, is not modeled.
    return push (is.map fun
      | .alu d _ _ => .op (.havoc [d])
      | .havoc ds => .op (.havoc ds)
      | .nop => .op .nop
      | _ => .op (.bad s!"guarded {op}"))

/-- `%r<N>`, for a prefix in `files`. -/
def range (s : String) : Bool :=
  files.any fun (pre, _) => (inside (pre ++ "<") ">" s).any fun n => (literal 32 n).isSome

/-- Whether a nested block may declare the register `s`. The decoder reads the SMEM window and the special registers by
name in every scope, so no declaration may take such a name. Of the names with a `%`, only those in `files` are known
to be no special register. -/
def declarable (s : String) : Bool :=
  identifier s && s != shmem && (!s.startsWith "%" || (({} : Names).reg s).isSome)

/-- `.reg .type name, ...;`. The entry may declare ranges only: `Names.reg` numbers their registers by name. A nested
block may declare single registers only: a range there would shadow the entry's. -/
def Body.declare (b : Body) (k : Nat) (s : String) : Except String Body := do
  let words := ((s.dropRight 1).splitOn ",").flatMap fun x => (x.split blank).filter (!·.isEmpty)
  let _ :: type :: names := words | .error s!"line {k}: cannot read {s}"
  if !type.startsWith "." || names.isEmpty then .error s!"line {k}: cannot read {s}"
  match b.blocks with
  | [] =>
    if let some r := names.find? (!range ·) then
      .error s!"line {k}: the entry may declare only register ranges like %r<8>, not {r}"
    return b
  | (id, regs) :: rest =>
    if s.any (· == '<') then .error s!"line {k}: a parameterized register declaration in a nested block is not modeled"
    if let some r := names.find? (!declarable ·) then .error s!"line {k}: a nested block may not declare {r}"
    let fresh := names.mapIdx fun i r => (r, 16 * (1000000 * id + regs.length + i) + 15)
    return { b with blocks := (id, fresh ++ regs) :: rest }

/-- `.pragma "...";` with one string. -/
def pragma (s : String) : Bool :=
  (inside ".pragma" ";" s).any fun a => (inside "\"" "\"" a).any fun a => !a.any (· == '"')

/-- `.loc` with numbers only. -/
def loc (s : String) : Bool :=
  s.takeWhile (!blank ·) == ".loc" && (s.drop 4).all fun c => c.isDigit || blank c

def Body.line (b : Body) (k : Nat) (s : String) : Except String Body := do
  if b.closed then .error s!"line {k}: text after the entry" else
  -- Ahead of every other case, or a declaration or a label could hide a statement.
  if (s.dropRight 1).any (· == ';') then .error s!"line {k}: cannot read {s}" else
  let head := s.takeWhile (!blank ·)
  if s == "{" then return { b with blocks := (b.opened + 1, []) :: b.blocks, opened := b.opened + 1 }
  if s == "}" then
    match b.blocks with
    | [] => return { b with closed := true }
    | _ :: rest => return { b with blocks := rest }
  if head == ".reg" && s.endsWith ";" then return ← b.declare k s
  if pragma s || loc s then return b
  if s.endsWith ":" && (s.dropRight 1).all (fun c => c.isAlphanum || c == '_' || c == '$' || c == '%') then
    let l := scopeLabel b.blocks (s.dropRight 1)
    if b.labels.contains l then .error s!"line {k}: duplicate label {l}"
    return { b with labels := b.labels.insert l b.items.size }
  -- Anything else, such as `.shared` or a `.reg` behind a label, may declare a name. As an unmodeled instruction it would
  -- pass where no lane reaches it, and the name would be lost.
  if s.endsWith ";" && (s.front == '@' || s.front.isLower) && !(s.replace "::" "").any (· == ':') then
    b.instruction k (s.dropRight 1).trim
  else .error s!"line {k}: cannot read {s}"

def Body.link (b : Body) : Except String (Array Instr) :=
  b.items.mapM fun (i, line, _) => match i with
    | .op i => .ok i
    | .jump g u l => match b.labels[l]? with
      | some n => .ok (.br g u n)
      | none => .error s!"line {line}: no label {l}"

/-! ## Branches that decide about aligned instructions

Such a branch can lead a lane past the instruction to `ret` on one side but not on the other: the instruction is
control dependent on it. What such a branch depends on decides as well. Any other branch rejoins first,
like the poll loop of a wait or an `elect.sync` block. -/

/-- The instructions from which some path returns without running `x`. -/
def returns (code : Array Instr) (before : Array (List Nat)) (x : Nat) : Array Bool := Id.run do
  let mut out := Array.replicate code.size false
  let mut work := #[]
  for i in [0:code.size] do
    if i != x && code[i]! == .ret then
      out := out.set! i true
      work := work.push i
  while !work.isEmpty do
    let i := work.back!
    work := work.pop
    for j in before[i]! do
      if j != x && !out[j]! then
        out := out.set! j true
        work := work.push j
  return out

/-- Turn the deciding branches into `Instr.steer`. Every instruction must be able to return, or a path that never does
could avoid an aligned instruction unnoticed; the error is one that cannot. -/
def steer (code : Array Instr) : Except Nat (Array Instr) := do
  let mut before := Array.replicate code.size []
  for i in [0:code.size] do
    for j in code[i]!.successors i do before := before.modify j (i :: ·)
  if let some i := (returns code before code.size).findIdx? (!·) then throw i
  let forks := (Array.range code.size).filter fun i => code[i]! matches .br (some _) ..
  let mut code := code
  let mut work := (Array.range code.size).filter fun i => code[i]! == .meet
  while !work.isEmpty do
    let out := returns code before work.back!
    work := work.pop
    for i in forks do
      if let .br (some (p, b)) _ n := code[i]! then
        if out.getD n false != out.getD (i + 1) false then
          code := code.set! i (.steer p b n)
          work := work.push i
  return code

/-- A line, split at its quotes, without its comment. Every other part is the inside of a string: there `//` starts no
comment, and a backslash escapes no quote. A string that holds `//` or a line break is not modeled. -/
def uncomment : List String → Option String
  | [] => some ""
  | code :: strings =>
    match code.splitOn "//", strings with
    | [_], [] => some code
    | [_], [_] => none
    | [_], s :: rest => do
      guard ((s.splitOn "//").length == 1)
      return code ++ "\"" ++ s ++ "\"" ++ (← uncomment rest)
    | parts, _ => parts.head?

/-- Numbered lines without comments. -/
def lines (text : String) : Except String (List (Nat × String)) := do
  let ls ← ((text.splitOn "\n").mapIdx fun i s => (i + 1, s)).mapM fun (k, s) =>
    match uncomment (s.splitOn "\"") with
    | some code => .ok (k, code.trim)
    | none => .error s!"line {k}: cannot read {s.trim}"
  return ls.filter (!·.2.isEmpty)

def threads (s : String) : Option Nat := do
  let [x, y, z] ← (operands (s.drop ".reqntid ".length)).mapM (literal 32) | none
  guard (y == 1 && z == 1 && 0 < x)
  return x

def window : String := s!".extern .shared .align 1024 .b8 {shmem}[];"

/-- `.param .u32 name` or `.param .align 64 .b8 name[128]`, with or without a comma. -/
def param (s : String) : Bool :=
  let number (n : String) := (literal 32 n).isSome
  let named (type name : String) := (type.splitOn ".").length == 2 && type.startsWith "." && (bits type).isSome &&
    match name.splitOn "[" with
    | [x] => identifier x
    | [x, n] => identifier x && (inside "" "]" n).any number
    | _ => false
  match (((inside "" "," s).getD s).split blank).filter (!·.isEmpty) with
  | [".param", type, name] => named type name
  | [".param", ".align", n, type, name] => number n && named type name
  | _ => false

/-- `.visible .entry name(`, with or without `.visible`. -/
def entry (s : String) : Bool :=
  (inside ".entry" "" ((inside ".visible" "" s).getD s)).any fun rest =>
    ["", "(", "()"].any fun r => (inside "" r rest).any identifier

/-- The lines that may stand ahead of the entry's `{`. Each form covers its whole line and has room for one directive
only, so nothing can follow it unread. -/
def header (s : String) : Bool :=
  let head := s.takeWhile (!blank ·)
  let rest := s.drop head.length
  let plain (s : String) := s.all fun c => c.isAlphanum || c == '_' || c == ',' || blank c
  if [".target", ".address_size", ".reqntid", ".maxntid", ".minnctapersm", ".maxnreg"].contains head then plain rest
  else if head == ".version" then rest.all fun c => c.isDigit || c == '.' || blank c
  else if head == ".file" then
    match rest.split (· == '"') with
    | [n, _, stamp] => plain n && plain stamp
    | _ => false
  else s == window || entry s || param s || pragma s || loc s || ["(", ")", ",", ";"].contains s

def decode (text : String) : Except String Program := do
  if (text.splitOn "/*").length > 1 then .error "block comments are not modeled"
  let ls ← lines text
  let head := ls.takeWhile (·.2 != "{")
  -- `ptxas` takes a second `.reqntid` or window. Count without blanks, so that no layout hides one.
  let count (directive : String) (ls := head) :=
    (("".intercalate (ls.flatMap fun l => l.2.split blank)).splitOn directive).length - 1
  for directive in [".entry", ".reqntid", ".extern.shared"] do
    if count directive != 1 then .error s!"expected one {directive}, not {count directive}"
  if count ".maxntid" > 1 then .error "expected at most one .maxntid"
  -- With one entry, no function and no earlier brace, the body read below is the entry's.
  if let some (k, _) := ls.find? fun l => count ".func" [l] != 0 then .error s!"line {k}: functions are not modeled"
  if let some (k, s) := head.find? (·.2.any fun c => c == '{' || c == '}') then
    .error s!"line {k}: a brace ahead of the entry's body: {s}"
  let some n := head.findSome? fun l => if l.2.startsWith ".reqntid " then threads l.2 else none
    | .error "no one-dimensional .reqntid"
  if !(head.any (·.2 == window)) then .error "no 1 KiB-aligned dynamic SMEM window"
  -- A parameter or a variable of the module could also take a name that the decoder reads by itself.
  if let some (k, s) := head.find? fun l => l.2.any (· == '%') || (l.2 != window && (l.2.splitOn shmem).length > 1) then
    .error s!"line {k}: takes the name of a register or of the SMEM window: {s}"
  if let some (k, s) := head.find? (!header ·.2) then .error s!"line {k}: cannot read {s} in the module header"
  let body ← (ls.drop (head.length + 1)).foldlM (fun b (k, s) => b.line k s) ({} : Body)
  if !body.closed then .error "the entry is not closed"
  let source := body.items.map (·.2)
  let code ← (steer (← body.link)).mapError fun i => s!"line {(source.getD i (0, "")).1}: no path from here returns"
  return { threads := n, code, source }

end Warpdrive.Tier2.Ptx
