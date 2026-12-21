import Warpdrive.GradeF.Decode

/-! Per-thread instruction traces. Integer operands and branches never depend on payload data
in this fragment. The only supported use of a shared load is a BF16 widening followed by a
store, so the data register is symbolic; the machine supplies the value at the actual load.
A missing definition, mistyped use, overwritten result or exhausted loop budget emits a fault. -/
namespace Warpdrive.GradeF
open RingFifo.PtxInt

namespace Local

inductive Tag where
  | undef | param | descriptor | bits | token
  deriving BEq

structure File where
  w : Regs := ⟨fun _ => 0, fun _ => false⟩
  rOK : Nat → Bool := fun _ => false
  pOK : Nat → Bool := fun _ => false
  d : Nat → BitVec 64 := fun _ => 0
  kind : Nat → Tag := fun _ => .undef
  half : Option Nat := none
  widened : Option Nat := none

def set (f : Nat → α) (n : Nat) (x : α) := fun i => if i = n then x else f i

def File.mark (s : File) (n : Nat) : File :=
  {s with rOK := set s.rOK n true, widened := if s.widened == some n then none else s.widened}

def File.word (s : File) (n : Nat) (x : Word) : File :=
  {s.mark n with w := s.w.write n x}

def File.wide (s : File) (n : Nat) (k : Tag) (x : BitVec 64 := 0) : File :=
  {s with d := set s.d n x, kind := set s.kind n k}

def File.alu (s : File) (i : Instr) : File :=
  let t := {s with w := exec s.w i}
  match i with
  | .mov d _ | .not d _ | .bin _ d .. | .selp d .. => t.mark d
  | .setp _ _ p .. | .movPred p _ | .copyPred p _ | .notPred p _ | .logic _ p .. =>
    {t with pOK := set s.pOK p true}

def File.valid (s : File) (i : Instr) : Bool :=
  let arg : Arg → Bool := fun | .imm _ => true | .reg n => s.rOK n
  match i with
  | .mov _ a | .not _ a => arg a
  | .bin _ _ a b | .setp _ _ _ a b => arg a && arg b
  | .selp _ a b p => arg a && arg b && s.pOK p
  | .movPred .. => true
  | .copyPred _ p | .notPred _ p => s.pOK p
  | .logic _ _ p q => s.pOK p && s.pOK q

def File.addr (s : File) (a : Addr) : Nat := (s.w.r a.base + BitVec.ofNat 32 a.disp).toNat

structure Effect where
  file : File
  op : Action := .localStep
  ok : Bool := true

/-- The mask is full and shuffles select lane zero. During the straight prefix, z is
that lane's register file immediately before this instruction. -/
def issue (a : Args) (tid : Nat) (s z : File) : Op → Effect
  | .alu i => ⟨s.alu i, .localStep, s.valid i⟩
  | .paramMap d => {file := s.wide d .param}
  | .paramOut d => {file := s.wide d .bits (BitVec.ofNat 64 a.out)}
  | .paramN d => {file := s.word d (BitVec.ofNat 32 a.n)}
  | .shared d => {file := s.word d (BitVec.ofNat 32 a.base)}
  | .tid d => {file := s.word d (BitVec.ofNat 32 tid)}
  | .lane d => {file := s.word d (BitVec.ofNat 32 (tid % 32))}
  | .shfl site d r => ⟨s.word d (z.w.r r), .shuffle site, z.rOK r⟩
  | .init b r => ⟨s, .init (s.addr b) (s.w.r r).toNat, s.rOK b.base && s.rOK r⟩
  | .initFence => {file := s, op := .initFence}
  | .sync => {file := s, op := .sync}
  | .retry b r _ => ⟨s, .wait (s.addr b) (s.w.r r).toNat, s.rOK b.base && s.rOK r⟩
  | .elect site d p =>
    let t := s.word d (BitVec.ofNat 32 a.leader.val)
    {file := {t with w := t.w.writeP p (tid % 32 == a.leader.val), pOK := set t.pOK p true}, op := .elect site}
  | .arm d b r => ⟨s.wide d .token, .arm (s.addr b) (s.w.r r).toNat, s.rOK b.base && s.rOK r⟩
  | .cvta d r => ⟨s.wide d .descriptor, .localStep, s.kind r == .param⟩
  | .imm64 d n => {file := s.wide d .bits (BitVec.ofNat 64 n)}
  | .copy dst m x y b h =>
    ⟨s, .copy (s.addr dst) (s.addr b) (s.w.r x).toNat (s.w.r y).toNat,
      s.rOK dst.base && s.kind m == .descriptor && s.rOK x && s.rOK y && s.rOK b.base &&
      s.kind h == .bits && s.d h == 0⟩
  | .load d b => ⟨{s with half := some d, widened := none}, .load (s.addr b), s.rOK b.base⟩
  | .cvt d r => ⟨{s with widened := some d, rOK := set s.rOK d false}, .localStep, s.half == some r⟩
  | .store d r => ⟨s, .store (s.d d).toNat, s.kind d == .bits && s.widened == some r⟩
  | .fence => {file := s, op := .fence}
  | .arrive d b r => ⟨s.wide d .token, .arrive (s.addr b) (s.w.r r).toNat, s.rOK b.base && s.rOK r⟩
  | .add64 d r n => ⟨s.wide d .bits (s.d r + BitVec.ofNat 64 n), .localStep, s.kind r == .bits⟩

structure Result where
  file : File
  jump : Option Nat := none
  actions : List Action := []

def Result.prepend (xs : List Action) (r : Result) : Result := {r with actions := xs ++ r.actions}

def Effect.actions (e : Effect) : List Action :=
  if e.ok then match e.op with
    | .wait .. => [e.op, .localStep] -- scoped @!P1 retry branch
    | _ => [e.op]
  else [.fault]

def boot (a : Args) (i : Thread) : List Op → File → File → Result
  | [], s, _ => {file := s}
  | op :: rest, s, z =>
    let e := issue a i.val s z op
    let lane0 := issue a (i.val / 32 * 32) z z op
    (boot a i rest e.file lane0.file).prepend e.actions

def block (a : Args) (i : Thread) : List Line → File → Option Nat → Result
  | [], s, j => {file := s, jump := j}
  | .label n :: rest, s, j => block a i rest s (if j == some n then none else j)
  | _ :: rest, s, some j => block a i rest s (some j)
  | .act op :: rest, s, none =>
    let e := issue a i.val s {} op
    (block a i rest e.file none).prepend e.actions
  | .jump p t :: rest, s, none =>
    (block a i rest s (if s.w.p p then some t else none)).prepend [if s.pOK p then .localStep else .fault]

/-- Fuel counts loop turns, not polls. A trip beyond the launch count faults
rather than silently truncating; each backedge is still tested and executed. -/
def repeatBlock (a : Args) (i : Thread) (body : List Line) (p : Nat) : Nat → File → Result
  | 0, s => {file := s, actions := [.fault]}
  | fuel+1, s =>
    let r := block a i body s none
    let tail := if r.file.w.p p then repeatBlock a i body p fuel r.file else {file := r.file}
    tail.prepend (r.actions ++ [if r.file.pOK p then .localStep else .fault])

def run (a : Args) (i : Thread) : List Chunk → File → Option Nat → List Action
  | [], _, j => [if j.isNone then .localStep else .fault] -- ret
  | .straight lines :: rest, s, j =>
    let r := block a i lines s j
    r.actions ++ run a i rest r.file r.jump
  | .loop body p :: rest, s, none =>
    let r := repeatBlock a i body p a.n s
    r.actions ++ run a i rest r.file none
  | .loop .. :: rest, s, some j => run a i rest s (some j)

end Local

def script (k : Program) : Script := fun a i =>
  let r := Local.boot a i k.boot {} {}
  r.actions ++ Local.run a i k.code r.file none

end Warpdrive.GradeF
