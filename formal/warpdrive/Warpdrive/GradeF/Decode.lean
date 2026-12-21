import Warpdrive.GradeF.Action
import Warpdrive.RingFifo.PtxInt

/-! PTX 9.4, one sm_100a entry, one instruction per line. The scoped P1 wait
and the two instructions in its retry loop are inseparable. Other loops are marked
by nounroll, are not nested, and end with a conditional jump to the header. -/
namespace Warpdrive.GradeF
open RingFifo.PtxInt

structure Addr where
  base : Nat
  disp : Nat
  deriving Repr, DecidableEq

inductive Op where
  | alu (i : Instr)
  | paramMap (d : Nat) | paramOut (d : Nat) | paramN (d : Nat) | shared (d : Nat)
  | tid (d : Nat) | lane (d : Nat)
  | shfl (site d src : Nat)
  | init (bar : Addr) (count : Nat)
  | initFence | sync
  | retry (bar : Addr) (phase timeout : Nat)
  | elect (site d p : Nat)
  | arm (d : Nat) (bar : Addr) (bytes : Nat)
  | cvta (d src : Nat) | imm64 (d n : Nat)
  | copy (dest : Addr) (map x y : Nat) (bar : Addr) (hint : Nat)
  | load (d : Nat) (addr : Addr) | cvt (d src : Nat) | store (ptr src : Nat)
  | fence | arrive (d : Nat) (bar : Addr) (count : Nat)
  | add64 (d src n : Nat)
  deriving Repr, DecidableEq

inductive Line where
  | act (op : Op) | label (n : Nat) | jump (p label : Nat)
  deriving Repr, DecidableEq

inductive Chunk where
  | straight (code : List Line)
  | loop (code : List Line) (back : Nat)
  deriving Repr, DecidableEq

/-- A straight-line warp prefix, followed by scalar code and an implicit final ret. -/
structure Program where
  entry : String
  boot : List Op
  code : List Chunk
  deriving Repr, DecidableEq

namespace Parse

def trim (s : String) := String.mk ((s.toList.dropWhile Char.isWhitespace).reverse.dropWhile Char.isWhitespace).reverse

def strip (s : String) (l r : String) : Option String := do
  guard (l.toList.isPrefixOf s.toList)
  let t := (s.toList.drop l.length).reverse
  guard (r.toList.reverse.isPrefixOf t)
  return String.mk (t.drop r.length).reverse

private def addr (s : String) : Option Addr := do
  let inner ← strip s "[" "]"
  match (fields '+' inner.toList).map String.mk with
  | [r] => return ⟨← reg "%r" r, 0⟩
  | [r,off] =>
    let n ← reg "" off
    guard (n < 2^31)
    return ⟨← reg "%r" r, n⟩
  | _ => none

private def branch (s : String) : Option Line := do
  let text ← strip s "" ";"
  let [p,"bra",label] := ((fields ' ' (text.toList.map (fun c => if c.isWhitespace then ' ' else c))).map
    String.mk).filter (!·.isEmpty) | none
  return .jump (← reg "@%p" p) (← reg "$L__BB0_" label)

private def instruction (entry : String) (s : String) : Option Op := do
  if let some i := RingFifo.PtxInt.decode s then return .alu i
  let (op,args) ← operands s
  let r := reg "%r"
  let d := reg "%rd"
  match op,args with
  | "mov.b64", [x,y] =>
    if y == entry ++ "_param_0" then return .paramMap (← d x)
    let n ← reg "" y
    guard (n < 2^64)
    return .imm64 (← d x) n
  | "ld.param.b64", [x,y] =>
    guard (y == "[" ++ entry ++ "_param_2]")
    return .paramOut (← d x)
  | "ld.param.b32", [x,y] =>
    guard (y == "[" ++ entry ++ "_param_3]")
    return .paramN (← r x)
  | "mov.b32", [x,"__dynamic_shmem__0"] => return .shared (← r x)
  | "mov.u32", [x,"%tid.x"] => return .tid (← r x)
  | "mov.u32", [x,"%laneid"] => return .lane (← r x)
  | "neg.s32", [x,y] => return .alu (.bin .sub (← r x) (.imm 0) (.reg (← r y)))
  | "shfl.sync.idx.b32", [x,y,"0","31","-1"] => return .shfl 0 (← r x) (← r y)
  | "mbarrier.init.shared.b64", [a,n] => return .init (← addr a) (← r n)
  | "fence.mbarrier_init.release.cluster", [""] => return .initFence
  | "bar.sync", ["0"] => return .sync
  | "elect.sync", [outs,"-1"] =>
    let [x,p] := (fields '|' outs.toList).map String.mk | none
    return .elect 0 (← r x) (← reg "%p" p)
  | "mbarrier.arrive.expect_tx.shared.b64", [x,a,n] => return .arm (← d x) (← addr a) (← r n)
  | "cvta.param.u64", [x,y] => return .cvta (← d x) (← d y)
  | "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint",
      [a,m,x,y,b,h] =>
    return .copy (← addr a) (← d (← strip m "[" "")) (← r (← strip x "{" ""))
      (← r (← strip y "" "}]")) (← addr b) (← d h)
  | "ld.shared.b16", [x,a] => return .load (← reg "%rs" x) (← addr a)
  | "cvt.f32.bf16", [x,y] => return .cvt (← r x) (← reg "%rs" y)
  | "st.global.b32", [a,x] => return .store (← d (← strip a "[" "]")) (← r x)
  | "fence.proxy.async.shared::cta", [""] => return .fence
  | "mbarrier.arrive.shared.b64", [x,a,n] => return .arrive (← d x) (← addr a) (← r n)
  | "add.s64", [x,y,n] =>
    let v ← reg "" n
    guard (v < 2^63)
    return .add64 (← d x) (← d y) v
  | _,_ => none

private def poll (s : String) : Option Op := do
  let ("mbarrier.try_wait.parity.shared.b64", ["P1",a,p,t]) ← operands s | none
  let timeout ← reg "" t
  guard (timeout < 2^32)
  return .retry (← addr a) (← reg "%r" p) timeout

private inductive Token where
  | line (l : Line) | header (label : Nat)

private def tokens (entry : String) : List String → Option (List Token)
  | ["ret;", "}"] => some []
  | "{" :: ".reg .pred P1;" :: "LAB_WAIT:" :: s :: "@!P1 bra LAB_WAIT;" :: "}" :: rest => do
    return .line (.act (← poll s)) :: (← tokens entry rest)
  | label :: ".pragma \"nounroll\";" :: rest => do
    return .header (← reg "$L__BB0_" (← strip label "" ":")) :: (← tokens entry rest)
  | s :: rest => do
    let l ← if let some label := strip s "" ":" then pure (.label (← reg "$L__BB0_" label) : Line)
      else if let some br := branch s then pure br else pure (.act (← instruction entry s))
    return .line l :: (← tokens entry rest)
  | [] => none

private def number : List Token → Nat → Nat → List Token
  | [], _, _ => []
  | .line (.act (.shfl _ d r)) :: ts, s, e => .line (.act (.shfl s d r)) :: number ts (s+1) e
  | .line (.act (.elect _ d p)) :: ts, s, e => .line (.act (.elect e d p)) :: number ts s (e+1)
  | t :: ts, s, e => t :: number ts s e

private def bootstrap : List Token → List Op × List Token
  | .line (.act op) :: rest =>
    let (ops,ts) := bootstrap rest
    (op :: ops,ts)
  | ts => ([],ts)

private structure Scan where
  chunks : List Chunk := []
  lines : List Line := []
  header : Option Nat := none

private def Scan.flush (s : Scan) := if s.lines.isEmpty then s.chunks else .straight s.lines.reverse :: s.chunks

private def scan (s : Scan) (t : Token) : Option Scan := do
  match t with
  | .header n =>
    guard s.header.isNone
    return {chunks := s.flush, header := some n}
  | .line (.act (.shfl ..)) => none -- only the straight prefix can shuffle
  | .line l =>
    if let .jump p target := l then
      if s.header == some target then return {chunks := .loop s.lines.reverse p :: s.chunks}
    return {s with lines := l :: s.lines}

private def labels (ts : List Token) : List Nat := ts.filterMap fun
  | .header n | .line (.label n) => some n
  | _ => none

private def check (ls : List Line) (targets : List Nat) : Option (List Nat) :=
  ls.reverse.foldlM (init := targets) fun names line => do
    match line with
    | .label n => return n :: names
    | .jump _ t => guard (names.contains t); return names
    | .act _ => return names

private def link (entry : String) (ts : List Token) : Option Program := do
  guard (labels ts).Nodup
  let (boot,rest) := bootstrap (number ts 0 0)
  let s ← rest.foldlM scan {}
  guard s.header.isNone
  let _ ← s.flush.foldlM (init := []) fun names chunk => do
    match chunk with
    | .straight ls => check ls names
    | .loop ls _ => let _ ← check ls []; return names
  return ⟨entry,boot,s.flush.reverse⟩

private def decl (s ty pre : String) : Option Nat := do
  let n ← reg "" (← strip s (".reg " ++ ty ++ " \t" ++ pre ++ "<") ">;")
  guard (n > 0)
  return n

private def moduleBody : List String → Option Program
  | ".version 9.4" :: ".target sm_100a" :: ".address_size 64" ::
    ".extern .shared .align 1024 .b8 __dynamic_shmem__0[];" :: name :: p0 :: p1 :: p2 :: p3 ::
    ")" :: ".reqntid 64, 1, 1" :: "{" :: pred :: half :: word :: wide :: rest => do
    let entry ← strip name ".visible .entry " "("
    guard (!entry.isEmpty && entry.toList.all (fun c => c.isAlphanum || c == '_'))
    guard (p0 == ".param .align 64 .b8 " ++ entry ++ "_param_0[128]," &&
      p1 == ".param .align 4 .b8 " ++ entry ++ "_param_1[4]," &&
      p2 == ".param .align 8 .b8 " ++ entry ++ "_param_2[16]," &&
      p3 == ".param .u32 " ++ entry ++ "_param_3")
    let _ ← decl pred ".pred" "%p"
    let _ ← decl half ".b16" "%rs"
    let _ ← decl word ".b32" "%r"
    let _ ← decl wide ".b64" "%rd"
    link entry (← tokens entry rest)
  | _ => none

def lines (bytes : String) : List String := (fields '\n' bytes.toList).map String.mk

def parse (bytes : String) : Option Program :=
  moduleBody (((lines bytes).map trim).filter fun s => !s.isEmpty && !"//".toList.isPrefixOf s.toList)

end Parse

def decode (bytes : String) : Option Program := Parse.parse bytes

end Warpdrive.GradeF
