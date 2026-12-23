import Warpdrive.Tier2.Spec

/-! # What the lanes of a warp do together

An aligned instruction is undefined unless the whole warp runs it, so the lanes must take the same turns: the aligned
instructions they run, and the ways they go at branches that decide about one. A `Script` shows that for every warp of
the kernel at once. It says what a lane knows after its last turn, up to its next one, as formulas over what the warp
shares: the launch, the registers at the last turn, and what the lanes read since. The next turn is one instruction,
and if it is a branch, its guard has a formula without lane-dependent parts. Hence two lanes with the same turns so far
take the same next one.

The script comes from an untrusted search, and `Script.ok` checks it. No channel appears here. `Warp.lean` proves the
check sound. -/
namespace Warpdrive.Tier2

/-- What a lane computed, as a formula. -/
inductive Sym where
  | const (n : Nat)
  | launch (name : String)
  | base
  | tid
  | laneid
  /-- Whether `elect.sync` picks this lane. -/
  | lead
  /-- What register `r` held at the last turn. -/
  | old (r : Nat)
  /-- What the load at `pc` from address `x + disp` read, the `n`-th since the last turn. -/
  | seen (n pc : Nat) (x : Sym) (disp : Nat)
  | one (op : Alu) (x : Sym)
  | two (op : Alu) (x y : Sym)
  | three (op : Alu) (x y z : Sym)
  | app (f : String) (x y z : Sym)
  deriving DecidableEq, Repr

/-- `past`: the registers at the last of the turns `h`. -/
def Sym.eval (l : Launch) (t : Nat) (h : List Turn) (past : Nat → Nat) : Sym → Nat
  | .const n => n
  | .launch n => l.fixed n
  | .base => l.base
  | .tid => t
  | .laneid => t % 32
  | .lead => if l.leader (t / 32) = t then 1 else 0
  | .old r => past r
  | .seen n pc x d => l.read (t / 32) h n pc (x.eval l t h past + d)
  | .one op x => op.eval [x.eval l t h past]
  | .two op x y => op.eval [x.eval l t h past, y.eval l t h past]
  | .three op x y z => op.eval [x.eval l t h past, y.eval l t h past, z.eval l t h past]
  | .app f x y z => l.fn f (x.eval l t h past) (y.eval l t h past) (z.eval l t h past)

/-- The lanes of a warp agree on it. -/
def Sym.flat : Sym → Bool
  | .const _ | .launch _ | .base | .old _ => true
  | .tid | .laneid | .lead => false
  | .seen _ _ x _ | .one _ x => x.flat
  | .two _ x y => x.flat && y.flat
  | .three _ x y z | .app _ x y z => x.flat && y.flat && z.flat

/-- A formula over the lane's number alone. -/
def Sym.ground : Sym → Bool
  | .const _ | .tid | .laneid => true
  | .one _ x => x.ground
  | .two _ x y => x.ground && y.ground
  | .three _ x y z => x.ground && y.ground && z.ground
  | _ => false

/-- What such a formula is for lane `t`. -/
def Sym.of (t : Nat) : Sym → Nat
  | .const n => n
  | .tid => t
  | .laneid => t % 32
  | .one op x => op.eval [x.of t]
  | .two op x y => op.eval [x.of t, y.of t]
  | .three op x y z => op.eval [x.of t, y.of t, z.of t]
  | _ => 0

/-- Among `n` lanes, those of one warp agree on it: it is flat, or tells only warps apart, as `%tid / 128` does. The
latter is tried out for each lane. -/
def Sym.even (n : Nat) (x : Sym) : Bool :=
  x.flat || (x.ground && (List.range n).all fun t => x.of t == x.of (32 * (t / 32))) || match x with
    | .one _ x => x.even n
    | .two _ x y => x.even n && y.even n
    | .three _ x y z | .app _ x y z => x.even n && y.even n && z.even n
    | _ => false

/-- It means the same after another turn. -/
def Sym.closed : Sym → Bool
  | .const _ | .launch _ | .base | .tid | .laneid | .lead => true
  | .old _ | .seen .. => false
  | .one _ x => x.closed
  | .two _ x y => x.closed && y.closed
  | .three _ x y z | .app _ x y z => x.closed && y.closed && z.closed

/-- Compute with constants. -/
def Sym.fold : Sym → Sym
  | .one op (.const a) => .const (op.eval [a])
  | .two op (.const a) (.const b) => .const (op.eval [a, b])
  | .three op (.const a) (.const b) (.const c) => .const (op.eval [a, b, c])
  | e => e

def Alu.form (op : Alu) : List (Option Sym) → Option Sym
  | [some x] => some (Sym.one op x).fold
  | [some x, some y] => some (Sym.two op x y).fold
  | [some x, some y, some z] => some (Sym.three op x y z).fold
  | _ => none

/-- What a lane knows at an instruction. -/
structure Fact where
  env : List (Nat × Sym) := []
  /-- Loads since the last turn, if every way here has as many. -/
  reads : Option Nat := some 0

namespace Fact

def val (f : Fact) : Src → Option Sym
  | .reg r => f.env.lookup r
  | .imm n => some (.const n)
  | .base => some .base
  | .tid => some .tid
  | .laneid => some .laneid
  | .launch n => some (.launch n)

def kill (f : Fact) (ds : List Nat) : Fact := { f with env := f.env.filter fun x => !ds.contains x.1 }
def put (f : Fact) (d : Nat) (v : Option Sym) : Fact :=
  match v with
  | some v => { f with env := (d, v) :: f.env }
  | none => f.kill [d]

/-- After a load into `ds` that `pc` makes. -/
def load (f : Fact) (steady : Bool) (pc : Nat) (ds : List Nat) (a : Addr) : Fact :=
  let v := match ds, f.reads, f.val a.reg with
    | [_], some n, some x => if steady then some (Sym.seen n pc x a.disp) else none
    | _, _, _ => none
  { (match ds with | [d] => f.put d v | _ => f.kill ds) with reads := f.reads.map (· + 1) }

/-- After an instruction that is no turn. -/
def step (f : Fact) (steady : Bool) (pc : Nat) : Instr → Fact
  | .alu d op xs => f.put d (op.form (xs.map f.val))
  | .app d g x y z => f.put d (do return .app g (← f.val x) (← f.val y) (← f.val z))
  | .fetch ds a | .load ds a _ => f.load steady pc ds a
  | .havoc ds | .tmemLoad ds | .arrive ds _ _ | .expect ds _ _ => f.kill ds
  | .wait p _ _ => f.kill [p]
  | .elect ds p => (f.kill (p :: ds)).put p (some .lead)
  | _ => f

/-- `g` claims no more. -/
def covers (g f : Fact) : Bool := g.env.all (fun x => f.env.lookup x.1 == some x.2) && (g.reads == none || g.reads == f.reads)

/-- `g` claims no more than what `f` becomes by a turn, which broadcasts register `cast` if any. -/
def enters (g f : Fact) (cast : Option Nat) : Bool :=
  g.env.all (fun x => if x.2 = .old x.1 then cast == some x.1 || (f.env.lookup x.1).any (·.flat)
    else cast != some x.1 && x.2.closed && f.env.lookup x.1 == some x.2) && (g.reads == none || g.reads == some 0)

end Fact

/-- From one turn to the next. -/
structure Region where
  /-- The next turn's instruction, or `none` if the lanes return first. -/
  next : Option Nat
  /-- `facts[i]` is about the instruction at `first + i`. -/
  first : Nat
  facts : Array (Option Fact)

/-- Where the region after a turn is in the script. The start is no turn. -/
def index : List Turn → Nat
  | [] => 0
  | (pc, d) :: _ => 2 * pc + 1 + d.toNat

abbrev Script := Array (Option Region)

namespace Script

def next (S : Script) (i : Nat) : Option (Option Nat) := (S[i]?.join).map (·.next)
def fact (S : Script) (i pc : Nat) : Option Fact :=
  (S[i]?.join).bind fun R => if pc < R.first then none else (R.facts[pc - R.first]?).join

-- The search gives these messages too.
def apart : String := "the warp's lanes do not run this aligned instruction together"
def parted : String := "the warp's lanes part here, and this branch decides whether they run an aligned instruction"
def unclear : String :=
  "cannot show that the warp's lanes go the same way here, " ++
    "and this branch decides whether they run an aligned instruction"

/-- Why the instruction at `pc` breaks the script of region `i`, where a lane knows `f`. -/
def step (S : Script) (k : Program) (steady : Bool) (i pc : Nat) (f : Fact) : Except String Unit :=
  let enter (d : Bool) (cast : Option Nat) (n : Nat) : Bool := (S.fact (index [(pc, d)]) n).any (·.enters f cast)
  match k.code[pc]? with
  -- A lane that gets to one of these is refused by itself.
  | none | some (.bad _) => .ok ()
  | some .ret =>
    if S.next i = some none then .ok ()
    else .error "returns while other lanes of its warp go on to an aligned instruction"
  | some .meet | some .rally => if S.next i = some (some pc) && enter true none (pc + 1) then .ok () else .error apart
  | some (.cast d _) =>
    if S.next i = some (some pc) && enter true (some d) (pc + 1) then .ok () else .error apart
  | some (.steer p b n) => match f.env.lookup p with
    | none => .error unclear
    | some g =>
      if g.even k.threads && S.next i = some (some pc) &&
          (match g with | .const v => [decide (v ≠ 0)] | _ => [true, false]).all fun d =>
            enter d none (if d = b then n else pc + 1)
      then .ok () else .error parted
  | some i' =>
    if (i'.successors pc).all fun n => (S.fact i n).any (·.covers (f.step steady pc i')) then .ok ()
    else .error "the script is not closed"

/-- `steady`: loads may be taken as steady (`Launch.steady`). -/
def ok (S : Script) (k : Program) (steady : Bool) : Bool :=
  (S.fact 0 0).any (·.env.isEmpty) && ((S.fact 0 0).any fun f => f.reads == none || f.reads == some 0) &&
  (List.range S.size).all fun i => match S[i]?.join with
    | none => true
    | some R => (List.range R.facts.size).all fun j => match R.facts[j]?.join with
      | none => true
      | some f => (S.step k steady i (R.first + j) f).isOk

/-- Lane 0 broadcasts what every lane of the warp has in that register, so for each the broadcast at `pc` is a move. -/
def shares (S : Script) (k : Program) (pc : Nat) : Bool :=
  match k.code[pc]? with
  | some (.cast _ (some r)) => (List.range S.size).all fun i => (S.fact i pc).all fun f =>
      (f.env.lookup r).any (·.even k.threads)
  | _ => false

end Script
end Warpdrive.Tier2
