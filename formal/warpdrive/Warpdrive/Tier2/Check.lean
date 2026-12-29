import Warpdrive.Tier2.Spec
import Warpdrive.Cert.Check

/-! # The translation checker

`Plan` is one channel of a certificate with where it lives in SMEM. Three checks compare every lane
with the role program of the Tier 1 `View`:

1. `Plan.sane` checks that some launch has the sizes the plan claims.
2. `Plan.ok` checks the layout and re-runs `Cert.View.check` on the view.
3. `Plan.closed` checks a table of abstract lane states: it covers the initial one, and what each step from
   one of its states (`Plan.step`) leads to. The table comes from an untrusted search.

An abstract value is exact: a constant, or a constant offset from the SMEM base in one of the forms descriptors use. A
ring cursor therefore runs through its finitely many values, however LLVM encodes it. One that does not matter to the
channel may be one of several (`AVal.any`), so that the cursors of other rings do not multiply the states; the lane is
followed for each once the value is read. Everything else is unknown. Unknown branches fork. That the lanes of a warp
stay together where they must is not checked here but by `Script.ok`, for all channels at once. Neither this file nor
the search is trusted; `Proof.lean` proves the checks sound. -/
namespace Warpdrive.Tier2
open FencePolicy (Mech Side)
open Cert (Effect Policy View Stmt Op)

deriving instance DecidableEq for Program, Cert.Seat, Cert.Chan, Stmt, Cert.Role, View

/-- Whether `mbarrier.arrive` signals, and generic instructions access the stage. -/
def _root_.Warpdrive.FencePolicy.Mech.manual : Mech → Bool
  | .threads | .warps => true
  | _ => false

/-! ## Abstract values -/

/-- How a value depends on the SMEM base. -/
inductive Form where
  | const | ptr | dsc | wide | oct | rank
  deriving DecidableEq, Repr

inductive AVal where
  | const (n : Nat)
  /-- `base + c` -/
  | ptr (c : Nat)
  /-- `base / 16 + c` -/
  | dsc (c : Nat)
  /-- The low 14 bits, a descriptor's address field, are `base / 16 + c`. -/
  | wide (c : Nat)
  /-- `base / 8 + c`, from which an address swizzle takes bits. -/
  | oct (c : Nat)
  /-- The low 32 bits are those of `ownRank`. -/
  | rank
  /-- One of these. -/
  | any (f : Form) (cs : List Nat)
  deriving DecidableEq, Repr

def Form.at : Form → Nat → AVal
  | .const => .const | .ptr => .ptr | .dsc => .dsc | .wide => .wide | .oct => .oct | .rank => fun _ => .rank

/-- The values it stands for. -/
def AVal.all : AVal → Form × List Nat
  | .const n => (.const, [n])
  | .ptr c => (.ptr, [c])
  | .dsc c => (.dsc, [c])
  | .wide c => (.wide, [c])
  | .oct c => (.oct, [c])
  | .rank => (.rank, [0])
  | .any f cs => (f, cs)

/-- The offset stays in the window. -/
def AVal.fits (size : Nat) : AVal → Bool
  | .const _ | .rank | .any .. => true
  | .ptr c => c < size
  | .oct c => 8 * c < size
  | .dsc c | .wide c => 16 * c < size

def consts : List (Option AVal) → Option (List Nat)
  | [] => some []
  | some (.const n) :: xs => (consts xs).map (n :: ·)
  | _ => none

/-- The steps of an SMEM swizzle: it takes bits of the address over 8, and flips some below 1024 by them. And whether a rank is
this CTA's own. -/
def Alu.swizzle : Alu → List (Option AVal) → Option AVal
  | .shr w, [some (.ptr c), some (.const 3)] => if 32 ≤ w then some (.oct (c / 8)) else none
  | .and, [some (.oct c), some (.const n)] => if n < 128 then some (.const (c % 128 &&& n)) else none
  | .xor, [some (.const n), some (.ptr c)] => if n < 1024 then some (.ptr (c / 1024 * 1024 + (n ^^^ c % 1024))) else none
  | .and, [none, some (.const n)] => if n = 2 ^ n.log2 then some (.any .const [0, n]) else none
  | .sel, [some (.const x), some (.const y), none] => some (.any .const [x, y])
  | .cmp .eq false 32, [some .rank, some .rank] => some (.const 1)
  | _, _ => none

def Alu.known : Alu → List (Option AVal) → Option AVal
  -- `consts` has the constants; a set of one is no constant to it, and may be too large for `w`.
  | .mov w, [some v] => if 32 ≤ w ∧ v.all.1 ≠ .const ∧ v.all.2.length = 1 then some v else none
  | .add w, [some (.ptr c), some (.const n)] | .add w, [some (.const n), some (.ptr c)] =>
    if 32 ≤ w then some (.ptr ((c + n) % 2 ^ w)) else none
  | .mad w, [some (.const m), some (.const n), some (.ptr c)] => if 32 ≤ w then some (.ptr ((c + m * n) % 2 ^ w)) else none
  | .add w, [some (.dsc c), some (.const n)] | .add w, [some (.const n), some (.dsc c)] =>
    if 32 ≤ w then some (if c + n < 2 ^ 14 then .dsc (c + n) else .wide ((c + n) % 2 ^ 14)) else none
  | .add w, [some (.wide c), some (.const n)] | .add w, [some (.const n), some (.wide c)] =>
    if 32 ≤ w then some (.wide ((c + n) % 2 ^ 14)) else none
  | .sub w, [some (.ptr c), some (.const n)] => if 32 ≤ w ∧ n ≤ c then some (.ptr (c - n)) else none
  | .shr w, [some (.ptr c), some (.const 4)] => if 32 ≤ w ∧ c % 16 = 0 then some (.dsc (c / 16)) else none
  | .and, [some (.dsc c), some (.const n)] =>
    if ((n = 16320 ∨ n = 32704) ∧ c % 64 = 0) ∨ (n = 16352 ∧ c % 32 = 0) ∨ (n = 16368 ∧ c % 16 = 0) then some (.dsc c)
    else none

  | .or, [some (.dsc c), some (.const n)] => 
    if n % 2 ^ 14 = 0 ∨ c % 64 = 0 ∧ n % 2 ^ 14 < 64 then some (.wide (c + n % 2 ^ 14)) else none
  | .lo, [some (.wide c)] | .pack, [some (.wide c), _] | .pack, [some (.dsc c), _] => some (.wide c)
  | .pand, [some (.const 0), _] | .pand, [_, some (.const 0)] => some (.const 0)
  | .por, [some (.const n), _] | .por, [_, some (.const n)] => if n ≠ 0 then some (.const 1) else none
  | .sel, [x, y, some (.const p)] => if p ≠ 0 then x else y
  | op, xs => op.swizzle xs

def Alu.abs (size : Nat) (op : Alu) (xs : List (Option AVal)) : Option AVal :=
  match consts xs with
  | some ns => some (.const (op.eval ns))
  | none => (op.known xs).filter (·.fits size)

/-! ## The plan -/

/-- The lanes that hold a side's leases: all of `[first, first + lanes)`, or for the TMA and tcgen05 the
elected lane of the warp that starts at `first`. -/
structure Crew where
  role : Nat
  first : Nat
  lanes : Nat
  mech : Mech
  deriving DecidableEq

/-- A part of a stage: a buffer of `Plan.bufs`, where the part starts in its stage, and the bytes. -/
structure Fill where
  buf : Nat × Nat
  start : Nat
  bytes : Nat
  deriving DecidableEq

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
  producer : List Crew
  consumer : List Crew
  /-- The lane that initializes each mbarrier, and the program counters' copy sizes and MMA extents. -/
  initBy : List (Nat × Nat) := []
  bytes : List (Nat × Nat) := []
  spans : List (Nat × Nat × Nat) := []
  /-- The `bar.warp.sync` instructions where the lanes of a warp that signals through its elected one give a stage back. -/
  rallies : List Nat := []
  /-- The broadcasts of a register that the lanes of a warp agree on (`Script.shares`). -/
  shared : List Nat := []
  /-- What the copies of one stage bring: a buffer, and an offset and a size within its stage. -/
  fills : List Fill := []
  /-- Which producer lane stores the 4 bytes at an offset over 4. -/
  owners : List (Nat × Nat) := []
  /-- Assume `Launch.steady`. -/
  steady : Bool := false
  /-- MMAs, by program counter, assumed to have no MN-major operand where their instruction descriptor is unknown. -/
  kMajor : List Nat := []
  deriving DecidableEq

def Crew.seat (c : Crew) : Cert.Seat := ⟨c.role, 0, 1, c.mech⟩
def Crew.elected (c : Crew) : Bool := c.mech == .tma || c.mech == .umma
def Crew.count (c : Crew) : Nat := if c.elected then 1 else c.lanes
/-- Arrivals that complete a phase. -/
def Crew.signals (c : Crew) : Nat := if c.mech = .warps then c.lanes / 32 else c.count
def Crew.has (c : Crew) (t : Nat) (lead : Bool) : Bool :=
  if c.elected then t / 32 == c.first / 32 && lead else c.first ≤ t && t < c.first + c.lanes
def Crew.stop (c : Crew) : Nat := c.first + if c.elected then 32 else c.lanes

namespace Plan

def twice : String := "a one-lap channel's producer takes a stage twice"

def depth (C : Plan) : Nat := C.view.chan.depth
def crews (C : Plan) : Side → List Crew
  | .producer => C.producer
  | .consumer => C.consumer
/-- Resolve the role by its physical range. Only `side` decides whether a lane participates. -/
def crew (C : Plan) (s : Side) (t : Nat) : Crew :=
  ((C.crews s).find? fun c => c.first ≤ t && t < c.stop).getD ⟨0, 0, 0, .threads⟩
def mech (C : Plan) (s : Side) (t : Nat) : Mech := (C.crew s t).mech
def signals (C : Plan) (s : Side) : Nat := ((C.crews s).map Crew.signals).sum
def byBytes (C : Plan) (s : Side) : Bool := (C.crews s).any (·.mech == .tma)
/-- The mbarrier of stage `i` that side `s` signals. -/
def word (C : Plan) (s : Side) (i : Nat) : Nat := (match s with | .producer => C.full | .consumer => C.empty) + 8 * i
def words (C : Plan) : List Nat :=
  (List.range C.depth).map (C.word .producer) ++ (List.range C.depth).map (C.word .consumer)
def side (C : Plan) (t : Nat) (lead : Bool) : Option Side :=
  if C.producer.any (·.has t lead) then some .producer else if C.consumer.any (·.has t lead) then some .consumer else none
def total (C : Plan) : Nat := (C.fills.map (·.bytes)).sum
/-- Where part `f` of stage `i` is. -/
def _root_.Warpdrive.Tier2.Fill.at (f : Fill) (i : Nat) : Nat := f.buf.1 + f.buf.2 * i + f.start

def profile (C : Plan) : Profile where
  size := C.size
  cover := { words := C.words, smem := C.bufs.map fun b => (b.1, b.2 * C.depth), tmem := C.tmem }
  policy := C.policy
  fresh := C.fresh
  uniform := C.uniform
  steady := C.steady
  kMajor := C.kMajor

/-! ## Ghost steps -/

end Plan


/-- Where a crew lane is in its role program. `taken` stands for the number of epochs it took: exact below
two laps, then modulo two laps. `todo`: once the barrier is armed, the copies still to come. -/
structure Ghost where
  taken : Nat := 0
  held : Bool := false
  todo : Option (List Fill) := none
  /-- A signal the elected lane owes for its warp: 1 from the `bar.warp.sync` on, 2 once it left that. -/
  due : Nat := 0
  /-- Non-bulk copies already issued under this lease. Even copies of the same lane must not overlap. -/
  copied : List (Nat × Nat) := []
  cont : List Stmt
  deriving DecidableEq

structure Abs where
  env : List (Nat × AVal) := []
  /-- Mbarriers this lane knows to have completed a phase. -/
  seen : List Nat := []
  inited : List Nat := []
  synced : Bool := false
  /-- A wait on the channel passed since the last `after_thread_sync`; a `tcgen05.ld` ran since the last
    `before_thread_sync`. -/
  waited : Bool := false
  loaded : Bool := false
  ghost : Ghost
  deriving DecidableEq

/-- Whether a role program can get past this part without an operation. -/
def _root_.Warpdrive.Cert.Stmt.skips : Stmt → Bool
  | .skip | .loop _ => true
  | .op _ => false
  | .seq a b => a.skips && b.skips
  | .branch a b => a.skips || b.skips

/-- What is left after `o`, the first operation run in this part; `k` follows it. -/
def _root_.Warpdrive.Cert.Stmt.past (o : Op) (k : List Stmt) : Stmt → Option (List Stmt)
  | .skip => none
  | .op p => if p = o then some k else none
  | .seq a b => (a.past o (b :: k)).or (if a.skips then b.past o k else none)
  | .loop b => b.past o (.loop b :: k)
  | .branch a b => (a.past o k).or (b.past o k)

/-- Run a role program up to operation `o`, and past it. -/
def seek (o : Op) : List Stmt → Option (List Stmt)
  | [] => none
  | s :: k => (s.past o k).or (if s.skips then seek o k else none)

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
  match seek o g.cont with
  | some k => .ok { g with cont := k }
  | none => .error s!"{what} is not the certified role's next operation"

def take (s : Side) (g : Ghost) : Except String Ghost := do
  if g.held then .error "waits again while it holds a stage" else
  if g.due ≠ 0 then .error "waits again while it owes its warp's signal" else
  if C.once && s == .producer && !(g.taken < C.depth) then .error twice else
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
  return { g with held := false, todo := none, copied := [] }

/-- Why a store is refused whose bytes `owners` gives to another lane. -/
def taken (x : Nat) : String := s!"another lane also stores the bytes at offset {x}"

/-- Lane `t` alone stores these bytes, in every lap. -/
def owns (t a n : Nat) : Bool := (List.range n).all fun i => C.owners.lookup ((a + i) / 4) == some t

/-- The completion it is to Tier 1. -/
def _root_.Warpdrive.Tier2.Act.completion : Act → Option Cert.Fence
  | .fence k => some (.run k)
  | .group => some .bulkCommit
  | .drain n => some (.bulkWait n)
  | _ => none

/-- What lane `t` of the crew `side` does by `a`, an act on known offsets. -/
def perform (t : Nat) (side : Option Side) (g : Ghost) (a : Act) : Except String Ghost :=
  match a with
  | .quiet | .init _ | .pass .. | .arrive .. | .expect .. | .rally _ | .disperse _ => .error "not an access"
  | .fence _ | .group | .drain _ => match side, a.completion with
    | some _, some f => match seek (.fence f) g.cont with
      | some c => .ok { g with cont := c }
      | none => .ok g
    | _, _ => .ok g
  | .cp x n => if !C.clear x n then .error "cp.async leaves the SMEM window or hits an mbarrier" else
    if C.apart x n then .ok g else match side with
    | some .producer => do
      if C.mech .producer t != .cpasync then .error "this producer issues no cp.async" else
      let g ← C.lease .producer g
      if !C.inStage (C.slot g) x n then .error s!"cp.async at offset {x} is outside held stage {C.slot g}" else
      if !C.owns t x n then .error (taken x) else
      if !g.copied.all (fun b => x + n ≤ b.1 || b.1 + b.2 ≤ x) then .error "overlapping cp.async writes in one stage" else
      return { ← g.use .producer ⟨.smem, .cpAsync, true⟩ with copied := (x, n) :: g.copied }
    | _ => .error "cp.async into the channel's stages outside its producer"
  | .store x n => if !C.clear x n then .error "store leaves the SMEM window or hits an mbarrier" else
    if C.apart x n then .ok g else match side with
    | some .producer =>
      if !(C.mech .producer t).manual then .error "generic store into the channel's stages" else do
      let g ← C.lease .producer g
      if !C.inStage (C.slot g) x n then .error s!"store at offset {x} is outside held stage {C.slot g}" else
      if !C.owns t x n then .error (taken x) else
      g.use .producer ⟨.smem, .threads, true⟩
    | _ => .error "generic store into the channel's stages"
  | .load x n => if !C.clear x n then .error "load leaves the SMEM window or hits an mbarrier" else
    if C.apart x n then .ok g else match side with
    | none => .error "a lane of neither side loads the channel's stage"
    | some .producer => .error "the producer loads the channel's stage"
    | some s =>
      if !(C.mech s t).manual then .error "this side makes no generic accesses" else
      if !g.held then .error "loads the channel's stage without holding it" else
      if !C.inStage (C.slot g) x n then .error s!"load at offset {x} is outside held stage {C.slot g}" else
      g.use s ⟨.smem, .threads, false⟩
  | .tmemLoad => if !C.tmem then .ok g else match side with
    | none => .error "a lane of neither side loads TMEM"
    | some s =>
      if !(C.mech s t).manual then .error "this side makes no tcgen05.ld" else
      if !g.held then .error "loads TMEM without holding it" else g.use s ⟨.tmem, .threads, false⟩
  | .tmemStore => if !C.tmem then .ok g else .error "tcgen05.st into the channel's TMEM"
  | .bulkStore x n => if !C.clear x n then .error "bulk copy leaves the SMEM window or hits an mbarrier" else
    if C.apart x n then .ok g else match side with
    | none => .error "a lane of neither side copies the channel's stage out"
    | some .producer => .error "the producer copies the channel's stage out"
    | some s =>
      if !(C.mech s t).manual then .error "this side makes no bulk copies" else
      if !g.held then .error "copies the channel's stage out without holding it" else
      if !C.inStage (C.slot g) x n then .error s!"copy out of offset {x} is outside held stage {C.slot g}" else
      g.use s ⟨.smem, .tma, false⟩
  | .mma x nx y ny => if !C.clear x nx || !C.clear y ny then .error "MMA operand leaves the SMEM window or hits an mbarrier" else
    if !C.tmem && C.apart x nx && C.apart y ny then .ok g else match side with
    | none => .error "a lane of neither side issues an MMA on the channel"
    | some s => do
      if C.mech s t != .umma then .error "this side issues no MMA" else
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
        if C.mech s t != .tma then .error "this side issues no copy" else
        if !g.held then .error "copy without a stage" else
        if w ≠ C.word s (C.slot g) then
          .error s!"copy completes on the mbarrier at {w}, not its stage's {C.word s (C.slot g)}" else
        match bs.find? fun b => b.at (C.slot g) == x && b.bytes == n with
        | none => .error s!"copy of {n} bytes to offset {x} fills no missing buffer of stage {C.slot g}"
        | some b =>
          let g ← g.use s ⟨.smem, .tma, true⟩
          if bs.erase b = [] then C.close s g else return { g with todo := some (bs.erase b) }
  | .cpArrive w => if C.free w then .ok g else match side with
    | none => .error "a lane of neither side signals the channel"
    | some s =>
      if C.mech s t != .cpasync then .error "this side signals by no cp.async.mbarrier.arrive.noinc" else
      if !g.held then .error "signals a stage it does not hold" else
      if w ≠ C.word s (C.slot g) then .error s!"signals the mbarrier at {w}, not its stage's {C.word s (C.slot g)}" else
      C.close s g
  | .commit w => if C.free w then .ok g else match side with
    | none => .error "a lane of neither side signals the channel"
    | some s => do
      if C.mech s t != .umma then .error "this side signals by no tcgen05.commit" else
      if !g.held then .error "signals a stage it does not hold" else
      if w ≠ C.word s (C.slot g) then .error s!"signals the mbarrier at {w}, not its stage's {C.word s (C.slot g)}" else
      C.close s g

/-- The signal of lane `t` at the barrier `w`. -/
def send (t : Nat) (s : Side) (lead : Bool) (g : Ghost) (w : Nat) : Except String Ghost :=
  let warps := C.mech s t = .warps
  if warps ∧ !lead then .error "signals for its warp without being elected" else
  if warps ∧ g.due = 0 then .error "signals a stage that its warp has not given back by a bar.warp.sync" else
  if warps ∧ g.due = 1 then .error "signals before it left its bar.warp.sync" else
  if ¬warps ∧ !g.held then .error "signals a stage it does not hold" else
  if w ≠ C.word s (C.slot g) then .error s!"signals the mbarrier at {w}, not its stage's {C.word s (C.slot g)}" else
  if warps then .ok { g with due := 0 } else C.close s g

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
  | .launch x => if x = ownRank then some .rank else none

def Abs.put (a : Abs) (d : Nat) (v : Option AVal) : Abs :=
  { a with env := match v with | some v => (d, v) :: a.env | none => a.env.filter (·.1 != d) }
def Abs.kill (a : Abs) (ds : List Nat) : Abs := { a with env := a.env.filter fun x => !ds.contains x.1 }

/-- Follow each value that one of these registers may have. -/
def Abs.split (a : Abs) : List Nat → List Abs
  | [] => [a]
  | r :: rs => match a.env.lookup r with
    | some (.any f cs) => cs.flatMap fun c => (a.put r (some (f.at c))).split rs
    | _ => a.split rs

/-- `a` stands for every lane that `b` does. -/
def Abs.covers (a b : Abs) : Bool :=
  { a with env := [] } = { b with env := [] } && a.env.all fun (r, v) => (b.env.lookup r).any fun u =>
    v == u || (v.all.1 == u.all.1 && u.all.2.all v.all.2.contains)

namespace Plan
variable (C : Plan)

def offset (t : Nat) (a : Abs) (x : Addr) : Except String Nat :=
  match a.val t x.reg with
  -- A displacement may be negative.
  | some (.ptr c) =>
    if (c + x.disp) % 2 ^ 32 < C.size then .ok ((c + x.disp) % 2 ^ 32) else .error "address leaves the SMEM window"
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

def operandAt (t span : Nat) (a : Abs) (mn : Bool) (x : Src) : Except String Nat :=
  match a.val t x with
  | some (.wide c) | some (.dsc c) =>
    if C.size ≤ 16 * c then .error "operand leaves the SMEM window" else
    if OffRow span mn (16 * c % atom span) then
      if span < 1024 then .error s!"the MMA operand at offset {16 * c} misses its 256-byte swizzle atom" else
      if mn then
        .error <| s!"the MMA operand at offset {16 * c} starts at byte {16 * c % 1024} of its 1 KiB swizzle atom, " ++
          "and the instruction descriptor may make it MN-major" else
      .error <| s!"the MMA operand at offset {16 * c} starts at byte {16 * c % 1024} of its 1 KiB swizzle atom, " ++
        "so its 32-byte K slice is not in row 0"
    else .ok (16 * c / atom span * atom span)
  | _ => .error "cannot derive the SMEM address in this operand descriptor"

def _root_.Warpdrive.Tier2.Abs.number (a : Abs) (t : Nat) (x : Src) : Except String Nat :=
  match a.val t x with
  | some (.const n) => .ok n
  | _ => .error "cannot derive this operand"

/-- Where both operands of an MMA start. One may be MN-major if the descriptor `desc` says so, or if it is unknown and the
plan assumes nothing about it. -/
def operands (t pc : Nat) (n : Nat × Nat) (a : Abs) (x y desc : Src) : Except String (Nat × Nat) := do
  let mn bit := match a.number t desc with
    | .ok v => mnMajor v bit
    | .error _ => !C.kMajor.contains pc
  return (← C.operandAt t n.1 a (mn 15) x, ← C.operandAt t n.2 a (mn 16) y)

/-- `Launch.moved`: by the instruction, which must not be `Uneven`, or by the plan. -/
def moved (t pc : Nat) (a : Abs) : Option Src → Except String Nat
  | some n => do
    let n ← a.number t n
    if n % 16 ≠ 0 then .error s!"a bulk copy of {n} bytes, which is no multiple of 16" else return n
  | none => match C.bytes.lookup pc with
    | some n => .ok n
    | none => .error "no size for this copy"

/-- `Instr.act` on known values. -/
def act (t pc : Nat) (a : Abs) : Instr → Except String Act
  | .cp d n src => do
    let m ← match src with | none => .ok n | some v => a.number t v
    if n < m then .error s!"cp.async source size {m} exceeds {n} bytes" else
    return .cp (← C.datum t a d n) n
  | .cpArrive w => return .cpArrive (← C.barrier t a w)
  | .copy d w n => do
    let n ← C.moved t pc a n
    return .copy (← C.offset t a d) n (← C.barrier t a w)
  | .bulkStore x n => do
    let n ← C.moved t pc a n
    return .bulkStore (← C.offset t a x) n
  | .mma x y desc => do
    if a.waited then .error "no tcgen05.fence::after_thread_sync since the channel's wait"
    let some n := C.spans.lookup pc | .error "no operand extents for this MMA"
    let (u, v) ← C.operands t pc n a x y desc
    return .mma u n.1 v n.2
  | .commit w => return .commit (← C.barrier t a w)
  | .fence k => return .fence k
  | .group => return .group
  | .drain n => return .drain n
  | .tmemLoad _ =>
    if C.tmem && a.waited then .error "no tcgen05.fence::after_thread_sync since the channel's wait" else .ok .tmemLoad
  | .tmemStore =>
    if C.tmem && a.waited then .error "no tcgen05.fence::after_thread_sync since the channel's wait" else .ok .tmemStore
  | .load _ x n => return .load (← C.datum t a x n) n
  | .store x n => return .store (← C.datum t a x n) n
  | _ => .error "not an access"

/-- Lane `t` reaches the `bar.warp.sync` at `pc`. -/
def rally (t : Nat) (lead : Bool) (pc : Nat) (g : Ghost) : Except String Ghost :=
  match C.side t lead with
  | none => .ok g
  | some s =>
    if C.mech s t ≠ .warps ∨ !C.rallies.contains pc then .ok g else
    if !g.held then .error "reaches the bar.warp.sync of a stage it does not hold" else do
    let g ← C.close s g
    return { g with due := if lead then 1 else 0 }

/-- Lane `t` has initialized every mbarrier that is its to initialize. -/
def paid (t : Nat) (a : Abs) : Bool :=
  a.synced || C.words.all fun w => C.initBy.lookup w ≠ some t || a.inited.contains w

/-- The states lane `t` can be in after the instruction at `pc`, or why it is refused. -/
def step (k : Program) (t : Nat) (lead : Bool) (pc : Nat) (a : Abs) : Except String (List (Nat × Abs)) :=
  match k.code[pc]? with
  | none => .error "control leaves the program"
  | some i => match i with
    | .bad why => .error why
    -- `bar.sync` does not wait for a lane that returned, so the others would use what this one owes.
    | .ret => if C.paid t a then
        if a.ghost.copied.isEmpty then .ok [] else .error "returns without cp.async.mbarrier.arrive.noinc"
      else .error "returns before bar.sync without initializing its mbarriers"
    | .nop | .meet => .ok [(pc + 1, a)]
    | .named x => do
      let id ← a.number t x
      if id = 0 ∨ 16 ≤ id then .error s!"computed barrier {id} is not in 1..15" else return [(pc + 1, a)]
    | .rally => do return [(pc + 1, { a with ghost := ← C.rally t lead pc a.ghost })]
    | .disperse => .ok [(pc + 1, { a with ghost := { a.ghost with due := if a.ghost.due = 0 then 0 else 2 } })]
    | .tfence true => .ok [(pc + 1, { a with waited := false })]
    | .tfence false => .ok [(pc + 1, { a with loaded := false })]
    | .alu d op xs => .ok [(pc + 1, a.put d (op.abs C.size (xs.map (a.val t))))]
    | .havoc ds | .fetch ds _ => .ok [(pc + 1, a.kill ds)]
    | .app d .. => .ok [(pc + 1, a.kill [d])]
    | .br none _ n => .ok [(n, a)]
    | .br (some (p, b)) uni n =>
      if uni && !C.uniform then .error "guarded bra.uni needs the assumption that its guard is uniform" else
      match a.env.lookup p with
      | some (.const v) => .ok [(if decide (v ≠ 0) = b then n else pc + 1, a)]
      | _ => .ok [(n, a), (pc + 1, a)]
    | .steer p b n => match a.env.lookup p with
      | some (.const v) => .ok [(if decide (v ≠ 0) = b then n else pc + 1, a)]
      | _ => .ok [(n, a), (pc + 1, a)]
    | .elect ds p => .ok [(pc + 1, (a.kill (p :: ds)).put p (some (.const (if lead then 1 else 0))))]
    | .cast d r => .ok [(pc + 1, a.put d (if C.shared.contains pc then r.bind a.env.lookup else none))]
    | .sync =>
      if C.paid t a then .ok [(pc + 1, { a with synced := true })]
      else .error "reaches bar.sync before initializing its mbarriers"
    | .init x n => do
      let w ← C.barrier t a x
      if C.free w then return [(pc + 1, a)]
      if !C.words.contains w then .error "initializes a misaligned mbarrier"
      if a.synced || a.inited.contains w || C.initBy.lookup w ≠ some t then
        .error "initializes an mbarrier twice or after bar.sync"
      let c := if C.words.idxOf w < C.depth then C.signals .producer else C.signals .consumer
      if (← a.number t n) ≠ c then
        .error s!"the mbarrier at {w} counts {← a.number t n} arrivals, but {c} lanes signal it"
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
          .error <| s!"waits for parity {v} at {w}, but its next stage " ++
            s!"needs parity {(C.awaited s a.ghost.taken).2} at {(C.awaited s a.ghost.taken).1}"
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
        if !(C.mech s t).manual then .error "this side signals by no mbarrier.arrive"
        if (← a.number t n) ≠ 1 then .error "arrives for more than one lane"
        return [(pc + 1, { q with ghost := ← C.send t s lead a.ghost w })]
    | .expect ds x n => do
      let w ← C.barrier t a x
      let q := a.kill ds
      if C.free w then return [(pc + 1, q)]
      if !C.words.contains w then .error "arms a misaligned mbarrier"
      if !a.synced then .error "arms before bar.sync"
      match C.side t lead with
      | none => .error "a lane of neither side arms the channel"
      | some s =>
        if C.mech s t != .tma then .error "this side arms no mbarrier"
        let g ← C.lease s a.ghost
        if g.todo ≠ none then .error "arms its stage twice"
        if w ≠ C.word s (C.slot g) then .error s!"arms the mbarrier at {w}, not its stage's {C.word s (C.slot g)}"
        if (← a.number t n) ≠ C.total then .error s!"expects {← a.number t n} bytes, but its copies bring {C.total}"
        return [(pc + 1, { q with ghost := { g with todo := some C.fills } })]
    | .cp .. | .cpArrive _ | .copy .. | .bulkStore .. | .mma .. | .commit _ | .fence _ | .group | .drain _ | .tmemLoad _ | .tmemStore | .load .. | .store .. => do
      let g ← C.perform t (C.side t lead) a.ghost (← C.act t pc a i)
      if g ≠ a.ghost && !a.synced then .error "uses the channel before bar.sync"
      return [(pc + 1, { a.kill i.defs with ghost := g, loaded := a.loaded || i.loads })]

/-! ## The whole check -/

def start (t : Nat) (lead : Bool) : Abs where
  ghost := { cont := match C.side t lead with | some s => [(C.view.role (C.crew s t).role).body] | none => [] }

def closed (k : Program) (t : Nat) (lead : Bool) (split : Array (List Nat)) (T : Array (List Abs)) : Bool :=
  (T[0]?.getD []).any (·.covers (C.start t lead)) && (List.range T.size).all fun pc => (T[pc]?.getD []).all fun a =>
    (a.split (split[pc]?.getD [])).all fun a => match C.step k t lead pc a with
      | .error _ => false
      | .ok next => next.all fun x => (T[x.1]?.getD []).any (·.covers x.2)

def disjoint : List (Nat × Nat) → Bool
  | [] => true
  | b :: bs => bs.all (fun c => b.1 + b.2 ≤ c.1 || c.1 + c.2 ≤ b.1) && disjoint bs

/-- No two parts of a stage overlap. -/
def separate : List Fill → Bool
  | [] => true
  | f :: fs => fs.all (fun g => f.buf != g.buf || f.start + f.bytes ≤ g.start || g.start + g.bytes ≤ f.start) && separate fs

def CrewOK (threads : Nat) (c : Crew) : Prop :=
  (C.view.role c.role).ranks = [0] ∧ (C.view.role c.role).lanes = c.count ∧ 0 < c.count ∧ c.stop ≤ threads ∧
  (c.elected = true → c.first % 32 = 0) ∧
  (c.mech = .warps → c.first % 32 = 0 ∧ c.lanes % 32 = 0 ∧ C.tmem = false)

instance (threads : Nat) (c : Crew) : Decidable (C.CrewOK threads c) := by unfold CrewOK; infer_instance

def SeparateCrews (a b : Crew) : Prop := a.role ≠ b.role ∧ (a.stop ≤ b.first ∨ b.stop ≤ a.first)

instance (a b : Crew) : Decidable (SeparateCrews a b) := by unfold SeparateCrews; infer_instance

/-- Each seat joins every epoch. Warpdrive gives a producer side one mechanism, and an elected
producer (TMA or MMA) one warp. Consumer roles may each signal differently. Only a consumer
may read SMEM with an MMA; only a producer may write the channel's TMEM with it. -/
def Layout (threads : Nat) : Prop :=
  (∀ s ∈ Cert.sides, C.crews s ≠ [] ∧ C.view.chan.seats s = (C.crews s).map Crew.seat) ∧
  (C.producer ++ C.consumer).Pairwise SeparateCrews ∧
  (∀ c ∈ C.producer ++ C.consumer, C.CrewOK threads c) ∧
  (∀ c ∈ C.producer, (c.elected = true → C.producer = [c]) ∧ (C.once = true → c.mech.manual = false) ∧
    (c.mech = .umma → C.tmem = true) ∧ (∀ d ∈ C.producer, d.mech = c.mech)) ∧
  (∀ c ∈ C.consumer, c.mech ≠ .tma ∧ c.mech ≠ .cpasync ∧ (c.mech = .umma → C.tmem = false))

instance (threads : Nat) : Decidable (C.Layout threads) := by unfold Layout; infer_instance

/-- The layout and the view, on their own. TMEM is one cell, so a channel over it has one
stage. A channel without storage would make the claim empty. -/
def ok (k : Program) : Bool :=
  let V := C.view
  0 < C.depth && decide (C.Layout k.threads) &&
  V.chan.fullTo == [[0]] && V.chan.emptyTo == [[0]] && V.chan.fill == [[0]] && V.chan.pair == [[0]] &&
  (C.full + 8 * C.depth ≤ C.empty || C.empty + 8 * C.depth ≤ C.full) &&
  C.bufs.all (fun b => 0 < b.2) && disjoint (C.bufs.map fun b => (b.1, b.2 * C.depth)) &&
  C.fills.all (fun f => C.bufs.contains f.buf && 0 < f.bytes && f.start + f.bytes ≤ f.buf.2) && separate C.fills &&
  (!C.byBytes .producer || C.fills != []) && (!C.tmem || (C.bufs == [] && C.depth == 1)) && (C.tmem || C.bufs != []) &&
  C.rallies.all (fun pc => k.code[pc]? == some .rally) && C.words.all (fun w => (C.initBy.lookup w).any (· < k.threads)) &&
  !C.policy.waitSt && V.check C.policy

/-- No key has two values. -/
def _root_.Warpdrive.Tier2.keyed {α} [BEq α] (xs : List (Nat × α)) : Bool := xs.all fun x => xs.lookup x.1 == some x.2

/-- Some launch has these sizes. -/
def sane : Bool := 0 < C.size && C.size ≤ 2 ^ 18 && keyed C.bytes && keyed C.spans &&
  C.spans.all fun (_, m, n) => 0 < m && 0 < n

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
