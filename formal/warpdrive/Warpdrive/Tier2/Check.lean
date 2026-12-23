import Warpdrive.Tier2.Spec
import Warpdrive.Cert.Check

/-! # The translation checker

`Plan` is one channel of a certificate with where it lives in SMEM. `Plan.check` compares every lane
with the role program of the Tier 1 `View`:

1. `Plan.ok` checks the layout and re-runs `Cert.View.check` on the view.
2. `Plan.closed` checks a table of abstract lane states: it holds the initial one, and each step from
   one of its states (`Plan.step`) lands in it. The table comes from an untrusted search.

An abstract value is exact: a constant, or a constant offset from the SMEM base in one of the forms
descriptors use. A ring cursor therefore runs through its finitely many values, however LLVM encodes
it. A value computed from parameters is a formula over them, kept only where `Plan.track` asks for it, since every
lane of a warp must agree on it. Everything else is unknown. Unknown branches fork. Neither this file nor the search is
trusted; `Proof.lean` proves `Plan.check` sound. -/
namespace Warpdrive.Tier2
open FencePolicy (Agent Access Storage Kind Mech Side)
open Cert (Effect Policy View Stmt Op)

/-! ## Abstract values -/

/-- A formula over what the launch fixes. -/
inductive Sym where
  | launch (name : String)
  | const (n : Nat)
  | one (op : Alu) (x : Sym)
  | two (op : Alu) (x y : Sym)
  | three (op : Alu) (x y z : Sym)
  deriving DecidableEq, Repr

def Sym.eval (l : Launch) : Sym → Nat
  | .launch n => l.fixed n
  | .const n => n
  | .one op x => op.eval [x.eval l]
  | .two op x y => op.eval [x.eval l, y.eval l]
  | .three op x y z => op.eval [x.eval l, y.eval l, z.eval l]

def Sym.size : Sym → Nat
  | .launch _ | .const _ => 1
  | .one _ x => x.size + 1
  | .two _ x y => x.size + y.size + 1
  | .three _ x y z => x.size + y.size + z.size + 1

inductive AVal where
  | const (n : Nat)
  /-- `base + c` -/
  | ptr (c : Nat)
  /-- `base / 16 + c` -/
  | dsc (c : Nat)
  /-- The low 14 bits, a descriptor's address field, are `base / 16 + c`. -/
  | wide (c : Nat)
  | sym (e : Sym)
  deriving DecidableEq, Repr

/-- The value as a formula, if it does not depend on the SMEM base. -/
def AVal.sym? : AVal → Option Sym
  | .const n => some (.const n)
  | .sym e => some e
  | _ => none

/-- The offset stays in the window. -/
def AVal.fits (size : Nat) : AVal → Bool
  | .const _ | .sym _ => true
  | .ptr c => c < size
  | .dsc c | .wide c => 16 * c < size

def consts : List (Option AVal) → Option (List Nat)
  | [] => some []
  | some (.const n) :: xs => (consts xs).map (n :: ·)
  | _ => none

def Alu.known : Alu → List (Option AVal) → Option AVal
  | .mov w, [some v] => if 32 ≤ w ∧ v.sym? = none then some v else none
  | .add w, [some (.ptr c), some (.const n)] | .add w, [some (.const n), some (.ptr c)] =>
    if 32 ≤ w then some (.ptr (c + n)) else none
  | .add w, [some (.dsc c), some (.const n)] | .add w, [some (.const n), some (.dsc c)] =>
    if 32 ≤ w then some (.dsc (c + n)) else none
  | .add w, [some (.wide c), some (.const n)] | .add w, [some (.const n), some (.wide c)] =>
    if 32 ≤ w then some (.wide (c + n)) else none
  | .shr w, [some (.ptr c), some (.const 4)] => if 32 ≤ w ∧ c % 16 = 0 then some (.dsc (c / 16)) else none
  | .and, [some (.dsc c), some (.const 16320)] => if c % 64 = 0 then some (.dsc c) else none
  | .or, [some (.dsc c), some (.const n)] => if n % 2 ^ 14 = 0 then some (.wide c) else none
  | .lo, [some (.wide c)] | .pack, [some (.wide c), _] | .pack, [some (.dsc c), _] => some (.wide c)
  | .pand, [some (.const 0), _] | .pand, [_, some (.const 0)] => some (.const 0)
  | .por, [some (.const n), _] | .por, [_, some (.const n)] => if n ≠ 0 then some (.const 1) else none
  | .sel, [x, y, some (.const p)] => if p ≠ 0 then x else y
  | _, _ => none

def Alu.sym (op : Alu) : List (Option AVal) → Option Sym
  | [x] => return .one op (← x.bind AVal.sym?)
  | [x, y] => return .two op (← x.bind AVal.sym?) (← y.bind AVal.sym?)
  | [x, y, z] => return .three op (← x.bind AVal.sym?) (← y.bind AVal.sym?) (← z.bind AVal.sym?)
  | _ => none

/-- `track`: keep a formula. A long one is dropped. -/
def Alu.abs (size : Nat) (track : Bool) (op : Alu) (xs : List (Option AVal)) : Option AVal :=
  match consts xs with
  | some ns => some (.const (op.eval ns))
  | none => ((op.known xs).filter (·.fits size)).or
      (if track then ((op.sym xs).filter fun e => e.size ≤ 100).map .sym else none)

/-! ## The plan -/

/-- The lanes that hold a side's leases: all of `[first, first + lanes)`, or for the TMA and tcgen05 the
elected lane of the warp that starts at `first`. -/
structure Crew where
  role : Nat
  first : Nat
  lanes : Nat
  mech : Mech

structure Plan where
  view : View
  policy : Policy := {}
  fresh : Bool := false
  uniform : Bool := false
  /-- The producer never takes a stage twice, so no return is ever awaited. -/
  once : Bool := false
  size : Nat
  /-- Offsets of the first FULL and the first EMPTY mbarrier. -/
  full : Nat
  empty : Nat
  /-- Each buffer's offset and bytes per stage; stages are contiguous. -/
  bufs : List (Nat × Nat)
  tmem : Bool
  producer : Crew
  consumer : Crew
  /-- The lane that initializes each mbarrier, and the program counters' copy sizes and MMA extents. -/
  initBy : List (Nat × Nat) := []
  bytes : List (Nat × Nat) := []
  spans : List (Nat × Nat × Nat) := []
  /-- What lane 0 of each warp broadcasts, in order. -/
  casts : List (List AVal) := []
  /-- For each warp, what its lanes do together after the given turns: an aligned instruction or a deciding branch,
  with the value of its guard, or `none` to return. -/
  turns : List (List (List Turn × Option (Nat × Sym))) := []
  /-- Registers whose formulas are worth keeping. -/
  track : List Nat := []

def Crew.elected (c : Crew) : Bool := c.mech != .threads
def Crew.count (c : Crew) : Nat := if c.elected then 1 else c.lanes
def Crew.has (c : Crew) (t : Nat) (lead : Bool) : Bool :=
  if c.elected then t / 32 == c.first / 32 && lead else c.first ≤ t && t < c.first + c.lanes
def Crew.stop (c : Crew) : Nat := c.first + if c.elected then 32 else c.lanes

namespace Plan

def depth (C : Plan) : Nat := C.view.chan.depth
def crew (C : Plan) : Side → Crew
  | .producer => C.producer
  | .consumer => C.consumer
/-- The mbarrier of stage `i` that side `s` signals. -/
def word (C : Plan) (s : Side) (i : Nat) : Nat := (match s with | .producer => C.full | .consumer => C.empty) + 8 * i
def words (C : Plan) : List Nat :=
  (List.range C.depth).map (C.word .producer) ++ (List.range C.depth).map (C.word .consumer)
def side (C : Plan) (t : Nat) (lead : Bool) : Option Side :=
  if C.producer.has t lead then some .producer else if C.consumer.has t lead then some .consumer else none
def total (C : Plan) : Nat := (C.bufs.map (·.2)).sum
def turn (C : Plan) (warp : Nat) (h : List Turn) : Option (Option (Nat × Sym)) := (C.turns.getD warp []).lookup h

def profile (C : Plan) : Profile where
  size := C.size
  cover := { words := C.words, smem := C.bufs.map fun b => (b.1, b.2 * C.depth), tmem := C.tmem }
  policy := C.policy
  fresh := C.fresh
  uniform := C.uniform

/-! ## Ghost steps -/

end Plan

deriving instance DecidableEq for Cert.Stmt

/-- Where a crew lane is in its role program. `taken` stands for the number of epochs it took: exact below
two laps, then modulo two laps. `todo`: once the barrier is armed, the buffers still to fill. -/
structure Ghost where
  cont : List Stmt
  taken : Nat := 0
  held : Bool := false
  todo : Option (List (Nat × Nat)) := none
  deriving DecidableEq

structure Abs where
  env : List (Nat × AVal) := []
  /-- Mbarriers this lane knows to have completed a phase. -/
  seen : List Nat := []
  inited : List Nat := []
  casts : Nat := 0
  synced : Bool := false
  /-- A wait on the channel passed since the last `after_thread_sync`; a `tcgen05.ld` ran since the last `before_thread_sync`. -/
  waited : Bool := false
  loaded : Bool := false
  ghost : Ghost
  turns : List Turn := []
  deriving DecidableEq

/-- Run local steps of a role program up to operation `o`, and past it. -/
def seek (o : Op) : Nat → List Stmt → Option (List Stmt)
  | 0, _ | _, [] => none
  | f + 1, .skip :: k => seek o f k
  | _ + 1, .op p :: k => if p = o then some k else none
  | f + 1, .seq a b :: k => seek o f (a :: b :: k)
  | f + 1, .loop b :: k => (seek o f (b :: .loop b :: k)).or (seek o f k)
  | f + 1, .branch a b :: k => (seek o f (a :: k)).or (seek o f (b :: k))

def fuel : Nat := 100

namespace Plan
variable (C : Plan)

def next (a : Nat) : Nat := if a + 1 < 4 * C.depth then a + 1 else a + 1 - 2 * C.depth
/-- The stage a lane holds. -/
def slot (g : Ghost) : Nat := (g.taken - 1) % C.depth

def inStage (i a n : Nat) : Bool := C.bufs.any fun b => b.1 + b.2 * i ≤ a && a + n ≤ b.1 + b.2 * i + b.2
def apart (a n : Nat) : Bool := C.bufs.all fun b => a + n ≤ b.1 || b.1 + b.2 * C.depth ≤ a
/-- An access inside the window that misses the channel's mbarriers. -/
def clear (a n : Nat) : Bool := a + n ≤ C.size && C.words.all fun w => a + n ≤ w || w + 8 ≤ a
def free (w : Nat) : Bool := C.words.all fun o => w + 8 ≤ o || o + 8 ≤ w

def _root_.Warpdrive.Tier2.Ghost.run (g : Ghost) (o : Op) (what : String) : Except String Ghost :=
  match seek o fuel g.cont with
  | some k => .ok { g with cont := k }
  | none => .error s!"{what} is not the certified role's next operation"

def take (s : Side) (g : Ghost) : Except String Ghost := do
  if g.held then .error "waits again while it holds a stage" else
  if C.once && s == .producer && !(g.taken < C.depth) then .error "a one-lap channel's producer takes a stage twice" else
  let g ← g.run (.take s) "a wait"
  return { g with taken := C.next g.taken, held := true, todo := none }

/-- The held lease, or a first-lap one, which awaits nothing. -/
def lease (s : Side) (g : Ghost) : Except String Ghost :=
  if g.held then .ok g
  else if s == .producer && g.taken < C.depth then C.take s g
  else .error "touches the channel without holding a stage"

def _root_.Warpdrive.Tier2.Ghost.use (g : Ghost) (s : Side) (e : Effect) : Except String Ghost := g.run (.use s 0 e) "this access"

/-- Give the stage back. With `once` nothing awaits a return, so a missing `tcgen05.wait::ld` is allowed. -/
def close (s : Side) (g : Ghost) : Except String Ghost := do
  let g ← match g.run (.close s 0) "a signal" with
    | .ok g => .ok g
    | .error e =>
      if C.once && s == .consumer then do Ghost.run (← g.run (.fence (.run .tmemLoad)) "a signal") (.close s 0) "a signal"
      else .error s!"{e}; an access or a completion it owes is missing"
  return { g with held := false, todo := none }

/-- What the crew lane `side` does by `a`, an act on known offsets. -/
def perform (side : Option Side) (g : Ghost) (a : Act) : Except String Ghost :=
  match a with
  | .quiet | .init _ | .pass .. | .arrive .. | .expect .. => .error "not an access"
  | .fence k => match side with
    | none => .ok g
    | some _ => match seek (.fence (.run k)) fuel g.cont with
      | some c => .ok { g with cont := c }
      | none => .ok g
  | .store x n => if !C.clear x n then .error "store leaves the SMEM window or hits an mbarrier" else
    if C.apart x n then .ok g else .error "generic store into the channel's stages"
  | .load x n => if !C.clear x n then .error "load leaves the SMEM window or hits an mbarrier" else
    if C.apart x n then .ok g else match side with
    | none => .error "a lane of neither side loads the channel's stage"
    | some s =>
      if (C.crew s).mech != .threads then .error "this side makes no generic accesses" else
      if !g.held then .error "loads the channel's stage without holding it" else
      if !C.inStage (C.slot g) x n then .error s!"load at offset {x} is outside held stage {C.slot g}" else
      g.use s ⟨.smem, .threads, false⟩
  | .tmemLoad => if !C.tmem then .ok g else match side with
    | none => .error "a lane of neither side loads TMEM"
    | some s =>
      if (C.crew s).mech != .threads then .error "this side makes no tcgen05.ld" else
      if !g.held then .error "loads TMEM without holding it" else g.use s ⟨.tmem, .threads, false⟩
  | .mma x nx y ny => if !C.clear x nx || !C.clear y ny then .error "MMA operand leaves the SMEM window or hits an mbarrier" else
    if !C.tmem && C.apart x nx && C.apart y ny then .ok g else match side with
    | none => .error "a lane of neither side issues an MMA on the channel"
    | some s => do
      if (C.crew s).mech != .umma then .error "this side issues no MMA" else
      let g ← C.lease s g
      if C.tmem then g.use s ⟨.tmem, .umma, true⟩ else
      if !((C.inStage (C.slot g) x nx || C.apart x nx) && (C.inStage (C.slot g) y ny || C.apart y ny)) then
        .error s!"MMA operands at offsets {x} and {y} are outside held stage {C.slot g}" else
      g.use s ⟨.smem, .umma, false⟩
  | .copy x n w => if !C.clear x n then .error "copy leaves the SMEM window or hits an mbarrier" else
    if C.free w then if C.apart x n then .ok g else .error "another barrier's copy fills the channel's stage" else match side with
    | none => .error "a lane of neither side fills the channel"
    | some s => match g.todo with
      | none => .error "copy before mbarrier.arrive.expect_tx"
      | some bs => do
        if (C.crew s).mech != .tma then .error "this side issues no copy" else
        if !g.held then .error "copy without a stage" else
        if w ≠ C.word s (C.slot g) then .error s!"copy completes on the mbarrier at {w}, not its stage's {C.word s (C.slot g)}" else
        match bs.find? fun b => b.1 + b.2 * C.slot g == x && b.2 == n with
        | none => .error s!"copy of {n} bytes to offset {x} fills no missing buffer of stage {C.slot g}"
        | some b =>
          let g ← g.use s ⟨.smem, .tma, true⟩
          if bs.erase b = [] then C.close s g else return { g with todo := some (bs.erase b) }
  | .commit w => if C.free w then .ok g else match side with
    | none => .error "a lane of neither side signals the channel"
    | some s => do
      if (C.crew s).mech != .umma then .error "this side signals by no tcgen05.commit" else
      if !g.held then .error "signals a stage it does not hold" else
      if w ≠ C.word s (C.slot g) then .error s!"signals the mbarrier at {w}, not its stage's {C.word s (C.slot g)}" else
      C.close s g

/-! ## One abstract step -/

/-- The mbarrier and parity side `s` waits for with `a` epochs taken. -/
def awaited (s : Side) (a : Nat) : Nat × Nat :=
  (C.word s.flip (a % C.depth), (a / C.depth + match s with | .producer => 1 | .consumer => 0) % 2)

end Plan

def Abs.val (a : Abs) (t : Nat) : Src → Option AVal
  | .reg r => a.env.lookup r
  | .imm n => some (.const n)
  | .base => some (.ptr 0)
  | .tid => some (.const t)
  | .laneid => some (.const (t % 32))
  | .launch n => some (.sym (.launch n))

def Abs.put (a : Abs) (d : Nat) (v : Option AVal) : Abs :=
  { a with env := match v with | some v => (d, v) :: a.env | none => a.env.filter (·.1 != d) }
def Abs.kill (a : Abs) (ds : List Nat) : Abs := { a with env := a.env.filter fun x => !ds.contains x.1 }
/-- Forget every register but `rs`, in a canonical order. -/
def Abs.keep (a : Abs) (rs : List Nat) : Abs := { a with env := rs.filterMap fun r => (a.env.lookup r).map (r, ·) }

namespace Plan
variable (C : Plan)

def offset (t : Nat) (a : Abs) (x : Addr) : Except String Nat :=
  match a.val t x.reg with
  | some (.ptr c) => if c + x.disp < C.size then .ok (c + x.disp) else .error "address leaves the SMEM window"
  | _ => .error "cannot derive this SMEM address"

/-- An access to `n` bytes there. The base is aligned to 1024. -/
def datum (t : Nat) (a : Abs) (x : Addr) (n : Nat) : Except String Nat := do
  let w ← C.offset t a x
  if w % n ≠ 0 ∨ 1024 % n ≠ 0 then .error s!"offset {w} is not aligned to {n} bytes" else return w

/-- An mbarrier there, clear of the channel's stages. -/
def barrier (t : Nat) (a : Abs) (x : Addr) : Except String Nat := do
  let w ← C.datum t a x 8
  if C.size < w + 8 then .error s!"the mbarrier at offset {w} leaves the SMEM window" else
  if C.apart w 8 then return w else .error s!"the mbarrier at offset {w} overlaps the channel's stages"

def operandAt (t : Nat) (a : Abs) (x : Src) : Except String Nat :=
  match a.val t x with
  | some (.wide c) | some (.dsc c) =>
    if C.size ≤ 16 * c then .error "operand leaves the SMEM window" else
    if OffRow (16 * c % 1024) then
      .error s!"the MMA operand at offset {16 * c} starts at byte {16 * c % 1024} of its 1 KiB swizzle atom, so its 32-byte K slice is not in row 0"
    else .ok (16 * c / 1024 * 1024)
  | _ => .error "cannot derive the SMEM address in this operand descriptor"

/-- `Instr.act` on known values. -/
def act (t pc : Nat) (a : Abs) : Instr → Except String Act
  | .copy d w => do
    let some n := C.bytes.lookup pc | .error "no size for this copy"
    return .copy (← C.offset t a d) n (← C.barrier t a w)
  | .mma x y => do
    if a.waited then .error "no tcgen05.fence::after_thread_sync since the channel's wait"
    let u ← C.operandAt t a x
    let v ← C.operandAt t a y
    let some n := C.spans.lookup pc | .error "no operand extents for this MMA"
    return .mma u n.1 v n.2
  | .commit w => return .commit (← C.barrier t a w)
  | .fence k => return .fence k
  | .tmemLoad _ => if C.tmem && a.waited then .error "no tcgen05.fence::after_thread_sync since the channel's wait" else .ok .tmemLoad
  | .load _ x n => return .load (← C.datum t a x n) n
  | .store x n => return .store (← C.datum t a x n) n
  | _ => .error "not an access"

def _root_.Warpdrive.Tier2.Abs.number (a : Abs) (t : Nat) (x : Src) : Except String Nat :=
  match a.val t x with
  | some (.const n) => .ok n
  | _ => .error "cannot derive this operand"

/-- The states lane `t` can be in after the instruction at `pc`, or why it is refused. -/
def step (k : Program) (t : Nat) (lead : Bool) (pc : Nat) (a : Abs) : Except String (List (Nat × Abs)) :=
  match k.code[pc]? with
  | none => .error "control leaves the program"
  | some i => match i with
    | .bad why => .error why
    | .ret => if C.turn (t / 32) a.turns ≠ some none then .error "returns while other lanes of its warp go on to an aligned instruction" else .ok []
    | .meet =>
      if C.turn (t / 32) a.turns ≠ some (some (pc, .const 1)) then .error "the warp's lanes do not run this aligned instruction together"
      else .ok [(pc + 1, { a with turns := a.turns ++ [(pc, true)] })]
    | .steer p b n => match (a.env.lookup p).bind AVal.sym? with
      | none => .error "cannot show that the warp's lanes go the same way here, and this branch decides whether they run an aligned instruction"
      | some g =>
        if C.turn (t / 32) a.turns ≠ some (some (pc, g)) then .error "the warp's lanes part here, and this branch decides whether they run an aligned instruction"
        else .ok ((match g with | .const v => [decide (v ≠ 0)] | _ => [true, false]).map fun d =>
          (if d = b then n else pc + 1, { a with turns := a.turns ++ [(pc, d)] }))
    | .nop => .ok [(pc + 1, a)]
    | .tfence true => .ok [(pc + 1, { a with waited := false })]
    | .tfence false => .ok [(pc + 1, { a with loaded := false })]
    | .alu d op xs => .ok [(pc + 1, a.put d (op.abs C.size (C.track.contains d) (xs.map (a.val t))))]
    | .havoc ds => .ok [(pc + 1, a.kill ds)]
    | .br none _ n => .ok [(n, a)]
    | .br (some (p, b)) uni n =>
      if uni && !C.uniform then .error "guarded bra.uni needs the assumption that its guard is uniform" else
      match a.env.lookup p with
      | some (.const v) => .ok [(if decide (v ≠ 0) = b then n else pc + 1, a)]
      | _ => .ok [(n, a), (pc + 1, a)]
    | .elect ds p => .ok [(pc + 1, (a.kill (p :: ds)).put p (some (.const (if lead then 1 else 0))))]
    | .cast d r => match (C.casts.getD (t / 32) [])[a.casts]? with
      | none => .ok [(pc + 1, a.put d none)]
      | some v =>
        if t % 32 = 0 && a.env.lookup r ≠ some v then .error "broadcasts another value than planned"
        else .ok [(pc + 1, { a.put d (some v) with casts := a.casts + 1 })]
    | .sync =>
      if a.synced || C.words.all fun w => C.initBy.lookup w ≠ some t || a.inited.contains w
      then .ok [(pc + 1, { a with synced := true })] else .error "reaches bar.sync before initializing its mbarriers"
    | .init x n => do
      let w ← C.barrier t a x
      if C.free w then return [(pc + 1, a)]
      if !C.words.contains w then .error "initializes a misaligned mbarrier"
      if a.synced || a.inited.contains w || C.initBy.lookup w ≠ some t then .error "initializes an mbarrier twice or after bar.sync"
      let c := if C.words.idxOf w < C.depth then C.crew .producer else C.crew .consumer
      if (← a.number t n) ≠ c.count then .error s!"the mbarrier at {w} counts {← a.number t n} arrivals, but {c.count} lanes signal it"
      return [(pc + 1, { a with inited := C.words.filter fun v => v = w || a.inited.contains v })]
    | .wait p x y => do
      let w ← C.barrier t a x
      let miss := (pc + 1, a.put p (some (.const 0)))
      let hit := a.put p (some (.const 1))
      if C.free w then return [miss, (pc + 1, hit)]
      if !C.words.contains w then .error "waits on a misaligned mbarrier"
      if !a.synced then .error "waits before bar.sync"
      let v ← a.number t y
      if v ≥ 2 then .error "parity is not 0 or 1"
      if v = 1 && !a.seen.contains w && !C.fresh then .error "waits with parity 1 on an mbarrier that has completed no phase"
      let hit := { hit with waited := true, seen := if v = 0 then C.words.filter fun u => u = w || a.seen.contains u else a.seen }
      match C.side t lead with
      | none => return [miss, (pc + 1, hit)]
      | some s =>
        if C.awaited s a.ghost.taken ≠ (w, v) then
          .error s!"waits for parity {v} at {w}, but its next stage needs parity {(C.awaited s a.ghost.taken).2} at {(C.awaited s a.ghost.taken).1}"
        return [miss, (pc + 1, { hit with ghost := ← C.take s a.ghost })]
    | .arrive ds x n => do
      let w ← C.barrier t a x
      let q := a.kill ds
      if C.free w then return [(pc + 1, q)]
      if !C.words.contains w then .error "signals a misaligned mbarrier"
      if !a.synced then .error "signals before bar.sync"
      if C.tmem && a.loaded then .error "no tcgen05.fence::before_thread_sync since a tcgen05.ld"
      match C.side t lead with
      | none => .error "a lane of neither side signals the channel"
      | some s =>
        if (C.crew s).mech != .threads then .error "this side signals by no mbarrier.arrive"
        if (← a.number t n) ≠ 1 then .error "arrives for more than one lane"
        if !a.ghost.held then .error "signals a stage it does not hold"
        if w ≠ C.word s (C.slot a.ghost) then .error s!"signals the mbarrier at {w}, not its stage's {C.word s (C.slot a.ghost)}"
        return [(pc + 1, { q with ghost := ← C.close s a.ghost })]
    | .expect ds x n => do
      let w ← C.barrier t a x
      let q := a.kill ds
      if C.free w then return [(pc + 1, q)]
      if !C.words.contains w then .error "arms a misaligned mbarrier"
      if !a.synced then .error "arms before bar.sync"
      match C.side t lead with
      | none => .error "a lane of neither side arms the channel"
      | some s =>
        if (C.crew s).mech != .tma then .error "this side arms no mbarrier"
        let g ← C.lease s a.ghost
        if g.todo ≠ none then .error "arms its stage twice"
        if w ≠ C.word s (C.slot g) then .error s!"arms the mbarrier at {w}, not its stage's {C.word s (C.slot g)}"
        if (← a.number t n) ≠ C.total then .error s!"expects {← a.number t n} bytes, but its copies bring {C.total}"
        return [(pc + 1, { q with ghost := { g with todo := some C.bufs } })]
    | .copy .. | .mma .. | .commit _ | .fence _ | .tmemLoad _ | .load .. | .store .. => do
      let g ← C.perform (C.side t lead) a.ghost (← C.act t pc a i)
      if g ≠ a.ghost && !a.synced then .error "uses the channel before bar.sync"
      return [(pc + 1, { a.kill i.defs with ghost := g, loaded := a.loaded || i.loads })]

/-! ## The whole check -/

def start (t : Nat) (lead : Bool) : Abs where
  ghost := { cont := match C.side t lead with | some s => [(C.view.role (C.crew s).role).body] | none => [] }

def closed (k : Program) (t : Nat) (lead : Bool) (keep : Array (List Nat)) (T : Array (List Abs)) : Bool :=
  (T[0]?.getD []).contains (C.start t lead) && (List.range T.size).all fun pc => (T[pc]?.getD []).all fun a =>
    match C.step k t lead pc a with
    | .error _ => false
    | .ok next => next.all fun x => (T[x.1]?.getD []).contains (x.2.keep (keep[x.1]?.getD []))

def disjoint : List (Nat × Nat) → Bool
  | [] => true
  | b :: bs => bs.all (fun c => b.1 + b.2 ≤ c.1 || c.1 + c.2 ≤ b.1) && disjoint bs

/-- The layout and the view, on their own. The channel stays in one CTA, each side is one role that joins
every epoch, producers signal by bytes or commits and consumers by commits or arrivals.
TMEM is one cell, so a channel over it has one stage. -/
def ok (k : Program) : Bool :=
  let V := C.view
  let seat (c : Crew) (l : List Cert.Seat) := match l with
    | [x] => x.role == c.role && x.first == 0 && x.stride == 1 && x.mech == c.mech
    | _ => false
  let lanes (c : Crew) := (V.role c.role).ranks == [0] && (V.role c.role).lanes == c.count && 0 < c.count &&
    c.stop ≤ k.threads && (!c.elected || c.first % 32 == 0)
  0 < C.depth && seat C.producer V.chan.producers && seat C.consumer V.chan.consumers &&
  C.producer.role != C.consumer.role && lanes C.producer && lanes C.consumer &&
  (C.producer.stop ≤ C.consumer.first || C.consumer.stop ≤ C.producer.first) &&
  (C.producer.mech == .tma || C.producer.mech == .umma) && (C.consumer.mech == .umma || C.consumer.mech == .threads) &&
  V.chan.fullTo == [[0]] && V.chan.emptyTo == [[0]] && V.chan.fill == [[0]] && V.chan.pair == [[0]] &&
  (C.full + 8 * C.depth ≤ C.empty || C.empty + 8 * C.depth ≤ C.full) &&
  C.bufs.all (fun b => 0 < b.2) && disjoint (C.bufs.map fun b => (b.1, b.2 * C.depth)) &&
  (C.producer.mech != .tma || C.bufs != []) && (!C.tmem || (C.bufs == [] && C.depth == 1)) &&
  C.words.all (fun w => (C.initBy.lookup w).any (· < k.threads)) && !C.policy.waitSt && V.check C.policy

/-- No key has two values. -/
def _root_.Warpdrive.Tier2.keyed {α} [BEq α] (xs : List (Nat × α)) : Bool := xs.all fun x => xs.lookup x.1 == some x.2

/-- Some launch has these sizes. -/
def sane : Bool := 0 < C.size && C.size ≤ 2 ^ 18 && keyed C.bytes && keyed C.spans

/-- Accept one channel, given what the search found for each lane, elected or not. -/
def check (k : Program) (keep : Array (List Nat)) (T : Nat → Bool → Array (List Abs)) : Bool :=
  C.sane && C.ok k && (List.range k.threads).all fun t => C.closed k t true keep (T t true) && C.closed k t false keep (T t false)

end Plan

/-! ## The view a plan uses -/

/-- The emitter writes one operation where a role may access its stage any number of times. -/
def again : Stmt → Stmt
  | .op (.use s i e) => .loop (.op (.use s i e))
  | .seq a b => .seq (again a) (again b)
  | .loop b => .loop (again b)
  | .branch a b => .branch (again a) (again b)
  | b => b

/-- A certificate's view with zero or more accesses for each one, and one lane, the elected one, in each role of `elected`.
`Plan.ok` checks the result, so nothing depends on this translation. -/
def refine (V : View) (elected : List Nat) : View :=
  { V with roles := V.roles.mapIdx fun r x =>
      { x with body := again x.body, lanes := if elected.contains r then 1 else x.lanes } }

end Warpdrive.Tier2
