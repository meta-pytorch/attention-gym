import Std

/-! A straight-line PTX 9.4 register fragment. One instruction per line, unpredicated,
with numeric `%rN` and `%pN` registers and decimal immediates. Decoding is partial;
unsupported syntax is not a no-op. There is no memory, branch or other thread here. -/
namespace Warpdrive.RingFifo.PtxInt

abbrev Word := BitVec 32

structure Regs where
  r : Nat → Word
  p : Nat → Bool

inductive Arg where
  | reg (id : Nat)
  | imm (v : Word)
  deriving DecidableEq, Repr

inductive Bin where
  | add | sub | and | or | xor | shl | shr | sar
  deriving DecidableEq, Repr

inductive Logic where
  | and | or | xor
  deriving DecidableEq, Repr

inductive Cmp where
  | eq | ne | lt | le | gt | ge
  deriving DecidableEq, Repr

inductive Instr where
  | mov (dst : Nat) (src : Arg)
  | not (dst : Nat) (src : Arg)
  | bin (op : Bin) (dst : Nat) (a b : Arg)
  | selp (dst : Nat) (yes no : Arg) (guard : Nat)
  | setp (op : Cmp) (signed : Bool) (dst : Nat) (a b : Arg)
  | movPred (dst : Nat) (v : Bool)
  | copyPred (dst src : Nat)
  | notPred (dst src : Nat)
  | logic (op : Logic) (dst a b : Nat)
  deriving DecidableEq, Repr

def Regs.write (s : Regs) (d : Nat) (v : Word) : Regs :=
  { s with r := fun i => if i = d then v else s.r i }

def Regs.writeP (s : Regs) (d : Nat) (v : Bool) : Regs :=
  { s with p := fun i => if i = d then v else s.p i }

def Arg.val (s : Regs) : Arg → Word
  | .reg i => s.r i | .imm v => v

def Bin.eval (op : Bin) (a b : Word) : Word := match op with
  | .add => a + b | .sub => a - b | .and => a &&& b | .or => a ||| b | .xor => a ^^^ b
  | .shl => a <<< min b.toNat 32 | .shr => a >>> min b.toNat 32 | .sar => a.sshiftRight (min b.toNat 32)

def Cmp.eval (op : Cmp) (signed : Bool) (a b : Word) : Bool :=
  let val (w : Word) := if signed then w.toInt else (w.toNat : Int)
  match op with
  | .eq => a == b | .ne => a != b | .lt => val a < val b | .le => val a ≤ val b
  | .gt => val a > val b | .ge => val a ≥ val b

def exec (s : Regs) : Instr → Regs
  | .mov d a => s.write d (a.val s)
  | .not d a => s.write d (~~~(a.val s))
  | .bin op d a b => s.write d (op.eval (a.val s) (b.val s))
  | .selp d a b p => s.write d (if s.p p then a.val s else b.val s)
  | .setp op signed d a b => s.writeP d (op.eval signed (a.val s) (b.val s))
  | .movPred d v => s.writeP d v
  | .copyPred d p => s.writeP d (s.p p)
  | .notPred d p => s.writeP d (!(s.p p))
  | .logic op d a b => s.writeP d (match op with
      | .and => s.p a && s.p b | .or => s.p a || s.p b | .xor => xor (s.p a) (s.p b))

def run (s : Regs) (code : List Instr) : Regs := code.foldl exec s

private def decimal (cs : List Char) : Option Nat := do
  guard (!cs.isEmpty && !(cs.head? == some '0' && cs.length > 1))
  cs.foldlM (init := 0) fun n c => do
    guard c.isDigit
    return n * 10 + (c.toNat - '0'.toNat)

def reg (pre s : String) : Option Nat := do
  guard (pre.toList.isPrefixOf s.toList)
  decimal (s.toList.drop pre.length)

private def arg (s : String) : Option Arg := do
  if let some r := reg "%r" s then return .reg r
  if let '-' :: digits := s.toList then
    let n ← decimal digits
    guard (n ≤ 2^31)
    return .imm (-(BitVec.ofNat 32 n))
  let n ← decimal s.toList
  guard (n < 2^32)
  return .imm (BitVec.ofNat 32 n)

private def trim (cs : List Char) := (cs.dropWhile Char.isWhitespace).reverse.dropWhile Char.isWhitespace |>.reverse

/-- Structural character splitting keeps the parser reducible in the Lean kernel. -/
def fields (sep : Char) (cs : List Char) : List (List Char) :=
  let (first, rest) := cs.foldr (fun c (field, rest) =>
    if c = sep then ([], field :: rest) else (c :: field, rest)) ([], [])
  first :: rest

/-- Split a single, semicolon-terminated instruction, preserving operand boundaries. -/
def operands (line : String) : Option (String × List String) := do
  guard (!line.toList.contains '\n')
  let ';' :: rev := (trim line.toList).reverse | none
  let cs := rev.reverse
  let op := cs.takeWhile (!·.isWhitespace)
  return (String.mk op, (fields ',' (cs.drop op.length)).map (String.mk ∘ trim))

private def binOp : String → Option Bin
  | "add.s32" | "add.u32" => some .add | "sub.s32" | "sub.u32" => some .sub
  | "and.b32" => some .and | "or.b32" => some .or | "xor.b32" => some .xor
  | "shl.b32" => some .shl | "shr.b32" | "shr.u32" => some .shr | "shr.s32" => some .sar
  | _ => none

private def logicOp : String → Option Logic
  | "and.pred" => some .and | "or.pred" => some .or | "xor.pred" => some .xor | _ => none

private def comparison (mnemonic : String) : Option (Cmp × Bool) := do
  let ["setp", op, ty] := (fields '.' mnemonic.toList).map String.mk | none
  let test ← match op with
    | "eq" => some Cmp.eq | "ne" => some .ne | "lt" => some .lt | "le" => some .le
    | "gt" => some .gt | "ge" => some .ge | _ => none
  guard (ty == "u32" || ty == "s32" || (ty == "b32" && (test == .eq || test == .ne)))
  return (test, ty == "s32")

def decode (line : String) : Option Instr := do
  let (op, args) ← operands line
  let r := reg "%r"
  let p := reg "%p"
  match op, args with
  | "mov.b32", [d,a] | "mov.u32", [d,a] | "mov.s32", [d,a] => return .mov (← r d) (← arg a)
  | "not.b32", [d,a] => return .not (← r d) (← arg a)
  | "selp.b32", [d,a,b,c] | "selp.u32", [d,a,b,c] | "selp.s32", [d,a,b,c] =>
    return .selp (← r d) (← arg a) (← arg b) (← p c)
  | "mov.pred", [d,a] =>
    if a == "0" then return .movPred (← p d) false
    if a == "1" || a == "-1" then return .movPred (← p d) true
    return .copyPred (← p d) (← p a)
  | "not.pred", [d,a] => return .notPred (← p d) (← p a)
  | _, [d,a,b] =>
    if let some f := binOp op then return .bin f (← r d) (← arg a) (← arg b)
    if let some f := logicOp op then return .logic f (← p d) (← p a) (← p b)
    let (test, signed) ← comparison op
    return .setp test signed (← p d) (← arg a) (← arg b)
  | _, _ => none

def decodeRun (lines : List String) (s : Regs) : Option Regs :=
  (lines.mapM decode).map (run s)

-- Wrong types, widths, extra statements, predication and ambiguous literals fail closed.
example : ["add.b32 %r1, %r2, 1;", "xor.b32 %p2, 1, 1;", "mov.b64 %r1, 0;",
    "mov.b32 %r1, 1; ret;", "@%p1 mov.b32 %r1, 0;", "mov.b32 %r1, 010;",
    "setp.lt.b32 %p1, %r2, 42;"].all (fun l => (decode l).isNone) = true := by decide +kernel

example : (decodeRun ["mov.s32 %r1, -1;", "sub.u32 %r2, 0, 1;", "shr.s32 %r3, %r1, 40;",
    "shr.u32 %r4, %r2, 40;", "setp.lt.s32 %p1, %r3, %r4;", "setp.lt.u32 %p2, %r3, %r4;",
    "xor.pred %p3, %p1, %p2;"] ⟨fun _ => 0, fun _ => false⟩).map
    (fun s => (s.r 3, s.r 4, s.p 1, s.p 2, s.p 3)) = some (-1, 0, true, false, true) := by decide +kernel

end Warpdrive.RingFifo.PtxInt
