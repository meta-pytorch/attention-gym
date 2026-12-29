import Warpdrive.Verified
import Warpdrive.Cert.Spec

/-! # A lane-level semantics for decoded PTX, and what `wdcheck` proves about it

Definitions only. `Ptx.lean` decodes text into `Program`; the machine here runs every lane of one
CTA over it, together with the cp.async, TMA and tcgen05 effects those lanes issue. It is a semantics of the
**PTX fragment**, fixed independently of any kernel: `Profile` only selects which channel's words
and payload cells the clauses V1 and V2 speak about, and under which named assumptions.

Over-approximations, each of which only adds behaviors or conflicts:

* registers start arbitrary, and an instruction decoded as `havoc` writes arbitrary values;
* a load returns an arbitrary value, unless `Launch.steady` ties it to what the rest of the warp reads;
* lanes interleave freely; `elect.sync` and the barriers 1 to 15 of the CTA make nobody wait, and no `barrier.sync` orders
  anything;
* the CTA's TMEM allocation is one cell, which every `tcgen05.ld` and `tcgen05.mma` touches.

Lanes that interleave freely never converge, so what `.aligned` asks of a warp is a condition on histories:
its lanes run the same aligned instructions and take the same way at each branch that decides whether one runs
(`Astray`).

`Tier2.md` lists what is outside: global memory, TMEM lifetime, descriptor contents, liveness. -/
namespace Warpdrive.Tier2
open FencePolicy (Kind pairRequires)
open Cert (Effect Policy mmaPair)

/-! ## Programs -/

/-- An operand. `base` is the address of `__dynamic_shmem__0`. `launch` names a value that every lane of the CTA
reads alike: a kernel parameter, or a special register such as `%ctaid.x`. -/
inductive Src where
  | reg (r : Nat) | imm (n : Nat) | base | tid | laneid | launch (name : String)
  deriving DecidableEq, Repr

inductive Cmp where
  | eq | ne | lt | le | gt | ge
  deriving DecidableEq, Repr

/-- Register operations with an exact meaning; `w` is the width in bits. A predicate holds a number
that is true when nonzero. -/
inductive Alu where
  | mov (w : Nat) | add (w : Nat) | sub (w : Nat) | mad (w : Nat) | shl (w : Nat) | shr (w : Nat)
  | sar (w : Nat) | sext (src dst : Nat) | mulWide (w : Nat)
  | and | or | xor
  | pand | por | pxor | pnot
  | sel | cmp (c : Cmp) (signed : Bool) (w : Nat)
  /-- The halves of a 64-bit register, and `mov.b64 %rd, {lo, hi}`. -/
  | lo | hi | pack
  deriving DecidableEq, Repr

structure Addr where
  reg : Src
  disp : Nat
  deriving DecidableEq, Repr

inductive Instr where
  | alu (d : Nat) (op : Alu) (args : List Src)
  /-- A register operation whose results are left arbitrary, e.g. a load from global memory. -/
  | havoc (ds : List Nat)
  /-- A register operation the semantics does not interpret: `d` is some function `f` of the operands. -/
  | app (d : Nat) (f : String) (x y z : Src)
  /-- A load from global memory. -/
  | fetch (ds : List Nat) (a : Addr)
  | nop
  /-- A named rendezvous with a computed ID. Barrier 0 has separate semantics. -/
  | named (id : Src)
  | ret
  /-- `guard = (p, b)`: taken when `p` is `b`. `uni`: written `bra.uni`. -/
  | br (guard : Option (Nat × Bool)) (uni : Bool) (target : Nat)
  /-- The start of an `.aligned` instruction (`bar.sync` is one): every lane of the warp runs it, together. -/
  | meet
  /-- A branch taken when `p` is `b`, on which it depends whether a lane reaches some `meet` or what the guard of such
  a branch is made of. -/
  | steer (p : Nat) (b : Bool) (target : Nat)
  | sync
  | elect (ds : List Nat) (p : Nat)
  /-- `shfl.sync.idx d, a, 0` over the whole warp: every lane gets lane 0's value. Without `a`, as from
  `vote.sync`, every lane gets the same value, but nothing says which. -/
  | cast (d : Nat) (a : Option Nat)
  /-- Where a lane reaches `bar.warp.sync -1`, which every lane of the warp runs, together, and where it leaves. -/
  | rally
  | disperse
  /-- `cp.async.bulk.commit_group`, and `cp.async.bulk.wait_group[.read] n`. -/
  | group
  | drain (n : Nat)
  | init (w : Addr) (count : Src)
  | wait (p : Nat) (w : Addr) (parity : Src)
  | arrive (ds : List Nat) (w : Addr) (n : Src)
  | expect (ds : List Nat) (w : Addr) (bytes : Src)
  /-- A bulk copy into SMEM that completes on `w`. `bytes` is what it moves if the instruction says so, and nothing if
  its tensor map does. -/
  | copy (dst w : Addr) (bytes : Option Src)
  /-- Non-bulk global-to-shared copy. Any suffix beyond the source size is zero-filled. -/
  | cp (dst : Addr) (n : Nat) (srcSize : Option Src)
  | cpArrive (w : Addr)
  /-- A bulk copy out of SMEM. -/
  | bulkStore (src : Addr) (bytes : Option Src)
  /-- `a`, `b`: the SMEM operand descriptors, twice the same if the other operand is in TMEM. `desc`: the instruction
  descriptor. -/
  | mma (a b desc : Src)
  | commit (w : Addr)
  | fence (k : Kind)
  /-- `tcgen05.fence::after_thread_sync`, or `::before_thread_sync`. -/
  | tfence (after : Bool)
  | tmemLoad (ds : List Nat)
  | tmemStore
  | load (ds : List Nat) (a : Addr) (n : Nat)
  | store (a : Addr) (n : Nat)
  /-- Anything the decoder does not model. Reaching it is undefined. -/
  | bad (why : String)
  deriving DecidableEq, Inhabited

/-- Where control can go from the instruction at `pc`. -/
def Instr.successors (pc : Nat) : Instr → List Nat
  | .ret => []
  | .br none _ n => [n]
  | .br (some _) _ n | .steer _ _ n => [n, pc + 1]
  | _ => [pc + 1]

structure Program where
  threads : Nat
  code : Array Instr
  /-- Source line and text of each instruction, for messages. -/
  source : Array (Nat × String)

/-! ## Machine state -/

/-- What a launch fixes and PTX does not show. -/
structure Launch where
  /-- The address of `__dynamic_shmem__0`. -/
  base : Nat
  /-- The lane each warp's `elect.sync` picks: the same one every time (PTX ISA 9.5 §9.7.15.15). -/
  leader : Nat → Nat
  /-- Bytes the copy at a program counter moves: its tensor map's box. -/
  bytes : Nat → Nat
  /-- Extents of the A and B operands of the MMA at a program counter. -/
  span : Nat → Nat × Nat
  /-- The values `Src.launch` names. -/
  fixed : String → Nat
  /-- The functions `Instr.app` names. -/
  fn : String → Nat → Nat → Nat → Nat
  /-- What a warp's lanes receive together, by warp and position: a broadcast of lane 0, or the result of a vote. A launch
  fixes it ahead of the run, and a broadcast of another value does not run. A claim about every launch covers every run,
  since one launch foresees it. -/
  air : Nat → Nat → Nat
  /-- The lanes of a warp that run the same load from the same address after the same turns read the same value: `read`,
  by warp, turns, loads since the last turn, program counter and address. -/
  steady : Bool
  read : Nat → List (Nat × Bool) → Nat → Nat → Nat → Nat

/-- An aligned instruction a lane ran, or a branch that decides about one with whether its guard held. -/
abbrev Turn := Nat × Bool

structure Lane where
  pc : Nat
  reg : Nat → Nat
  /-- `bar.sync 0` instructions passed. -/
  syncs : Nat := 0
  /-- Broadcasts received. -/
  casts : Nat := 0
  /-- Mbarriers whose wait passed since the last `tcgen05.fence::after_thread_sync`. -/
  waited : List Nat := []
  /-- A `tcgen05.ld` ran since the last `tcgen05.fence::before_thread_sync`. -/
  loaded : Bool := false
  /-- In order. -/
  turns : List Turn := []
  /-- When it closed each group of bulk stores, the newest first. -/
  groups : List Nat := []
  /-- Loads from global memory and SMEM since the last turn. -/
  reads : Nat := 0

/-- An mbarrier: completed phases, arrivals to the current one, and bytes it still expects. A zero
`count` means it was never initialized. -/
structure Word where
  count : Nat := 0
  phase : Nat := 0
  arrived : Nat := 0
  debt : Nat := 0
  deriving DecidableEq

/-- What an instruction did. Addresses are byte offsets from `Launch.base`. -/
inductive Act where
  | quiet
  /-- `mbarrier.init` writes the 8 bytes at `w`. -/
  | init (w : Nat)
  /-- A wait that returned true after `c` completed phases. -/
  | pass (w c : Nat)
  /-- An arrival to phase `g`. -/
  | arrive (w g : Nat)
  | expect (w g : Nat)
  /-- The lane reached its `n`-th `bar.warp.sync`, or left it. -/
  | rally (n : Nat)
  | disperse (n : Nat)
  | fence (k : Kind)
  /-- The lane closed a group of bulk stores, or waited for all but its newest `n` groups. -/
  | group
  | drain (n : Nat)
  | load (a n : Nat)
  | store (a n : Nat)
  | tmemLoad
  | tmemStore
  | copy (a n w : Nat)
  | cp (a n : Nat)
  | cpArrive (w : Nat)
  | bulkStore (a n : Nat)
  | mma (a na b nb : Nat)
  | commit (w : Nat)
  deriving DecidableEq

/-- Instructions whose effect happens later. -/
def Act.async : Act → Bool
  | .copy .. | .cp .. | .cpArrive _ | .bulkStore .. | .mma .. | .commit _ => true
  | _ => false

/-- The barrier an asynchronous effect signals. -/
def Act.word : Act → Option Nat
  | .copy _ _ w | .commit w | .cpArrive w => some w
  | _ => none

inductive Event where
  | step (t : Nat) (a : Act)
  /-- The effect of the instruction `a` that lane `t` ran at trace position `i`. `g` is the phase of
  `a.word` it counts toward. -/
  | land (i t : Nat) (a : Act) (g : Nat)
  deriving DecidableEq

structure Flight where
  pos : Nat
  tid : Nat
  act : Act
  deriving DecidableEq

structure State where
  launch : Launch
  lane : Nat → Lane
  word : Nat → Word := fun _ => {}
  flight : List Flight := []
  now : Nat := 0

/-! ## Local steps -/

def Src.eval (l : Launch) (t : Nat) (q : Lane) : Src → Nat
  | .reg r => q.reg r
  | .imm n => n
  | .base => l.base
  | .tid => t
  | .laneid => t % 32
  | .launch n => l.fixed n

def toInt (w x : Nat) : Int := if 2 * (x % 2 ^ w) < 2 ^ w then (x % 2 ^ w : Nat) else (x % 2 ^ w : Nat) - (2 ^ w : Nat)

def ofBool (b : Bool) : Nat := if b then 1 else 0

def Cmp.holds (c : Cmp) (x y : Int) : Bool :=
  match c with
  | .eq => x == y | .ne => x != y | .lt => x < y | .le => x ≤ y | .gt => y < x | .ge => y ≤ x

/-- The special register with this CTA's place in its cluster. -/
def ownRank : String := "%cluster_ctarank"

def Alu.eval : Alu → List Nat → Nat
  | .mov w, [x] => x % 2 ^ w
  | .add w, [x, y] => (x + y) % 2 ^ w
  | .sub w, [x, y] => (x + (2 ^ w - y % 2 ^ w)) % 2 ^ w
  | .mad w, [x, y, z] => (x * y + z) % 2 ^ w
  | .shl w, [x, y] => (x <<< y) % 2 ^ w
  | .shr w, [x, y] => (x % 2 ^ w) >>> y
  | .sar w, [x, y] => (toInt w x / (2 ^ min w y) % 2 ^ w).toNat
  | .sext src dst, [x] => (toInt src x % 2 ^ dst).toNat
  | .mulWide w, [x, y] => (toInt w x * toInt w y % 2 ^ (2 * w)).toNat
  | .and, [x, y] => x &&& y
  | .or, [x, y] => x ||| y
  | .xor, [x, y] => x ^^^ y
  | .pand, [x, y] => ofBool (x != 0 && y != 0)
  | .por, [x, y] => ofBool (x != 0 || y != 0)
  | .pxor, [x, y] => ofBool ((x != 0) != (y != 0))
  | .pnot, [x] => ofBool (x == 0)
  | .sel, [x, y, p] => if p ≠ 0 then x else y
  | .cmp c s w, [x, y] => ofBool (c.holds (if s then toInt w x else (x % 2 ^ w : Nat))
      (if s then toInt w y else (y % 2 ^ w : Nat)))
  | .lo, [x] => x % 2 ^ 32
  | .hi, [x] => x / 2 ^ 32 % 2 ^ 32
  | .pack, [x, y] => x % 2 ^ 32 + 2 ^ 32 * (y % 2 ^ 32)
  | _, _ => 0

def Lane.put (q : Lane) (d v : Nat) : Lane := { q with pc := q.pc + 1, reg := fun r => if r = d then v else q.reg r }

/-- `q'` is `q` one instruction later with arbitrary values in `ds`. -/
def Havoc (ds : List Nat) (q q' : Lane) : Prop :=
  q'.pc = q.pc + 1 ∧ q'.syncs = q.syncs ∧ q'.casts = q.casts ∧ (∀ r, r ∉ ds → q'.reg r = q.reg r) ∧
    q'.waited = q.waited ∧ q'.loaded = q.loaded ∧ q'.turns = q.turns ∧ q'.reads = q.reads ∧ q'.groups = q.groups

/-- `q` after another turn, at `n`. -/
def Lane.turn (q : Lane) (d : Bool) (n : Nat) : Lane := { q with pc := n, turns := q.turns ++ [(q.pc, d)], reads := 0 }

/-- `q` after a broadcast of `v`, which is a turn. -/
def Lane.cast (q : Lane) (d v : Nat) : Lane :=
  { q.put d v with turns := q.turns ++ [(q.pc, true)], reads := 0, casts := q.casts + 1 }

/-- What a load of lane `t` from `a` into `ds` took `q` to. Of a vector's elements nothing is said. -/
def Launch.Reads (l : Launch) (t : Nat) (ds : List Nat) (a : Addr) (q q' : Lane) : Prop :=
  l.steady = true → ∀ d, ds = [d] → q'.reg d = l.read (t / 32) q.turns q.reads q.pc (a.reg.eval l t q + a.disp)

/-- Instructions that touch only their lane. A timed wait may always time out. -/
inductive Local (l : Launch) (t : Nat) : Instr → Lane → Lane → Prop where
  | alu {d op xs q} : Local l t (.alu d op xs) q (q.put d (op.eval (xs.map (Src.eval l t q))))
  | havoc {ds q q'} : Havoc ds q q' → Local l t (.havoc ds) q q'
  | app {d f x y z q} : Local l t (.app d f x y z) q (q.put d (l.fn f (x.eval l t q) (y.eval l t q) (z.eval l t q)))
  | fetch {ds a q q'} : Havoc ds q q' → l.Reads t ds a q q' → Local l t (.fetch ds a) q { q' with reads := q.reads + 1 }
  | named {id q} : Local l t (.named id) q { q with pc := q.pc + 1 }
  | nop {q} : Local l t .nop q { q with pc := q.pc + 1 }
  | after {q} : Local l t (.tfence true) q { q with pc := q.pc + 1, waited := [] }
  | before {q} : Local l t (.tfence false) q { q with pc := q.pc + 1, loaded := false }
  | goto {u n q} : Local l t (.br none u n) q { q with pc := n }
  | jump {p b u n q} : decide (q.reg p ≠ 0) = b → Local l t (.br (some (p, b)) u n) q { q with pc := n }
  | fall {p b u n q} : decide (q.reg p ≠ 0) ≠ b → Local l t (.br (some (p, b)) u n) q { q with pc := q.pc + 1 }
  | meet {q} : Local l t .meet q (q.turn true (q.pc + 1))
  | steer {p b n q} : Local l t (.steer p b n) q
      (q.turn (decide (q.reg p ≠ 0)) (if decide (q.reg p ≠ 0) = b then n else q.pc + 1))
  | elect {ds p q q'} : Havoc (p :: ds) q q' → q'.reg p = (if l.leader (t / 32) = t then 1 else 0) →
      Local l t (.elect ds p) q q'
  | timeout {p w x q} : Local l t (.wait p w x) q (q.put p 0)

/-- The 32-bit address an operand names, and its offset in the SMEM window. -/
def Addr.eval (l : Launch) (t : Nat) (q : Lane) (a : Addr) : Nat := (a.reg.eval l t q + a.disp) % 2 ^ 32
def Addr.off (l : Launch) (t : Nat) (q : Lane) (a : Addr) : Nat := a.eval l t q - l.base

/-- The size operand of a bulk copy is no multiple of 16, for which "the behavior is undefined" (PTX ISA 9.5 §9.7.10.28.4.1,
and §9.7.10.28.4.2 for `cp.reduce.async.bulk`). A tensor copy has none. -/
def Uneven (l : Launch) (t : Nat) (q : Lane) (size : Option Src) : Prop := ∃ n, size = some n ∧ n.eval l t q % 16 ≠ 0

/-- What the copy about to run moves. -/
def Launch.moved (l : Launch) (t : Nat) (q : Lane) : Option Src → Nat
  | some n => n.eval l t q
  | none => l.bytes q.pc

/-- The operand span premise includes its swizzle: 32-byte rows (256-byte atoms) for spans
under 1 KiB, 128-byte rows (1 KiB atoms) otherwise. This is a layout hypothesis, *not* a
consequence of the size or a decoding of the high descriptor bits. -/
def atom (span : Nat) : Nat := if span < 1024 then 256 else 1024

/-- Bits 0..13 of an SMEM operand descriptor hold its address over 16. The footprint starts at
the beginning of its first swizzle atom. -/
def operand (span v : Nat) : Nat := 16 * (v % 2 ^ 14) / atom span * atom span
def operandOff (l : Launch) (span v : Nat) : Nat := operand span v - l.base

/-- Bit 15 or 16 of an instruction descriptor makes A or B MN-major. -/
def mnMajor (desc bit : Nat) : Bool := desc / 2 ^ bit % 2 ≠ 0

/-- Where in its first atom the operand starts. -/
def inAtom (span v : Nat) : Nat := 16 * (v % 2 ^ 14) % atom span
/-- One MMA reads 32 bytes along K of each row (`GemmOperand.md`). If the first slice, at byte `x` of its
atom, is not in row 0, some row of every atom falls into the next one, and at the end past the atoms `operand` counts.
An MN-major operand, or one with 32-byte rows, must start with its atom. -/
def OffRow (span : Nat) (mn : Bool) (x : Nat) : Prop := if mn || span < 1024 then x ≠ 0 else 128 < x + 32
instance (span : Nat) (mn : Bool) (x : Nat) : Decidable (OffRow span mn x) := by unfold OffRow; infer_instance

/-- The instructions that leave more than registers behind, other than the barrier's own. -/
def Instr.act (l : Launch) (t : Nat) (q : Lane) : Instr → Option Act
  | .cp d n _ => some (.cp (d.off l t q) n)
  | .cpArrive w => some (.cpArrive (w.off l t q))
  | .copy d w n => some (.copy (d.off l t q) (l.moved t q n) (w.off l t q))
  | .bulkStore a n => some (.bulkStore (a.off l t q) (l.moved t q n))
  | .mma a b _ =>
    let (m, n) := l.span q.pc
    some (.mma (operandOff l m (a.eval l t q)) m (operandOff l n (b.eval l t q)) n)
  | .commit w => some (.commit (w.off l t q))
  | .fence k => some (.fence k)
  | .group => some .group
  | .drain n => some (.drain n)
  | .tmemLoad _ => some .tmemLoad
  | .tmemStore => some .tmemStore
  | .load _ a n => some (.load (a.off l t q) n)
  | .store a n => some (.store (a.off l t q) n)
  | _ => none

/-- Whether it is a generic access to TMEM. -/
def Instr.loads : Instr → Bool
  | .tmemLoad _ | .tmemStore => true
  | _ => false

/-- The groups after it ran at `now`. -/
def Instr.groups (now : Nat) (gs : List Nat) : Instr → List Nat
  | .group => now :: gs
  | _ => gs

def Instr.reads : Instr → Nat
  | .load .. => 1
  | _ => 0

def Instr.Steady (l : Launch) (t : Nat) (q q' : Lane) : Instr → Prop
  | .load ds a _ => l.Reads t ds a q q'
  | _ => True

def Instr.defs : Instr → List Nat
  | .tmemLoad ds | .load ds _ _ | .arrive ds _ _ | .expect ds _ _ => ds
  | _ => []

/-! ## Transitions -/

/-- A phase completes when every arrival and every expected byte is in. -/
def Word.settle (w : Word) : Word :=
  if w.arrived = w.count ∧ w.debt = 0 then { w with phase := w.phase + 1, arrived := 0 } else w

def Word.arrive (w : Word) (n : Nat) : Word := settle { w with arrived := w.arrived + n }
def Word.expect (w : Word) (n : Nat) : Word := settle { w with arrived := w.arrived + 1, debt := w.debt + n }
/-- An asynchronous effect reaches its barrier: a copy pays its bytes, a commit arrives. -/
def Word.land (w : Word) : Act → Word
  | .copy _ n _ => settle { w with debt := w.debt - n }
  | .commit _ | .cpArrive _ => w.arrive 1
  | _ => w

def State.move (s : State) (t : Nat) (q : Lane) : State :=
  { s with lane := fun u => if u = t then q else s.lane u, now := s.now + 1 }

def State.set (s : State) (w : Nat) (v : Word) : State :=
  { s with word := fun u => if u = w then v else s.word u }

/-- A commit must follow the issuing lane's earlier MMAs, a non-bulk arrival its earlier non-bulk
copies. Neither engine waits for the other. -/
def Act.awaits : Act → Act → Prop
  | .commit _, .mma .. | .mma .., .mma .. | .cpArrive _, .cp .. => True
  | _, _ => False

def State.ready (s : State) (f : Flight) : Prop :=
  ∀ g ∈ s.flight, g.tid = f.tid → g.pos < f.pos → ¬ f.act.awaits g.act

/-- What lane `t` waits for before `a`: the bulk stores that it issued before it closed a group, once `n` newer groups
are closed. It waits "until only N or fewer of the most recent bulk async-groups are pending and all the prior bulk
async-groups committed by the executing threads are complete" (PTX ISA 9.5 §9.7.10.28.6.2). -/
def State.drained (s : State) (t : Nat) (a : Act) : Prop :=
  ∀ n p, a = .drain n → (s.lane t).groups[n]? = some p →
    ∀ f ∈ s.flight, f.tid = t → (∃ x m, f.act = .bulkStore x m) → p ≤ f.pos

/-- How many `bar.warp.sync` a lane with the turns `h` reached. -/
def rallied (k : Program) (h : List Turn) : Nat := h.countP fun x => k.code[x.1]? == some .rally

inductive Step (k : Program) : State → Event → State → Prop where
  | loc {s t i q} : t < k.threads → k.code[(s.lane t).pc]? = some i → Local s.launch t i (s.lane t) q →
      Step k s (.step t .quiet) (s.move t q)
  /-- `bar.sync 0`: every lane of the CTA has reached this one or a later one, or has returned. "Barriers exclusively
  waiting on arrivals from exited threads are always released" (PTX ISA 9.5 §9.7.14.7). -/
  | sync {s t} : t < k.threads → k.code[(s.lane t).pc]? = some .sync →
      (∀ u < k.threads, (s.lane t).syncs < (s.lane u).syncs ∨
        ((s.lane u).syncs = (s.lane t).syncs ∧ k.code[(s.lane u).pc]? = some .sync) ∨ k.code[(s.lane u).pc]? = some .ret) →
      Step k s (.step t .quiet)
        (s.move t { s.lane t with pc := (s.lane t).pc + 1, syncs := (s.lane t).syncs + 1 })
  /-- Lane 0 of a warp broadcasts `a`; the others receive after it did. -/
  | cast {s t d a} : t < k.threads → k.code[(s.lane t).pc]? = some (.cast d a) →
      (∀ r, a = some r → if t % 32 = 0 then (s.lane t).reg r = s.launch.air (t / 32) (s.lane t).casts
        else (s.lane t).casts < (s.lane (32 * (t / 32))).casts) →
      Step k s (.step t .quiet) (s.move t ((s.lane t).cast d (s.launch.air (t / 32) (s.lane t).casts)))
  | rally {s t} : t < k.threads → k.code[(s.lane t).pc]? = some .rally →
      Step k s (.step t (.rally (rallied k (s.lane t).turns + 1))) (s.move t ((s.lane t).turn true ((s.lane t).pc + 1)))
  /-- Every lane of the warp has reached this `bar.warp.sync`, or has returned. -/
  | disperse {s t} : t < k.threads → k.code[(s.lane t).pc]? = some .disperse →
      (∀ u < k.threads, u / 32 = t / 32 → rallied k (s.lane t).turns ≤ rallied k (s.lane u).turns ∨
        k.code[(s.lane u).pc]? = some .ret) →
      Step k s (.step t (.disperse (rallied k (s.lane t).turns))) (s.move t { s.lane t with pc := (s.lane t).pc + 1 })
  | init {s t a n} : t < k.threads → k.code[(s.lane t).pc]? = some (.init a n) →
      Step k s (.step t (.init (a.off s.launch t (s.lane t)))) ((s.move t { s.lane t with pc := (s.lane t).pc + 1 }).set
        (a.off s.launch t (s.lane t)) { count := n.eval s.launch t (s.lane t) })
  /-- `try_wait.parity` returns true when the last completed phase has that parity. On a barrier with
  no completed phase, parity 1 passes; PTX does not document that case (`Profile.fresh`). -/
  | pass {s t p a x} : t < k.threads → k.code[(s.lane t).pc]? = some (.wait p a x) →
      (s.word (a.off s.launch t (s.lane t))).phase % 2 ≠ x.eval s.launch t (s.lane t) % 2 →
      Step k s (.step t (.pass (a.off s.launch t (s.lane t)) (s.word (a.off s.launch t (s.lane t))).phase))
        (s.move t { (s.lane t).put p 1 with waited := a.off s.launch t (s.lane t) :: (s.lane t).waited })
  | arrive {s t ds a n q} : t < k.threads → k.code[(s.lane t).pc]? = some (.arrive ds a n) → Havoc ds (s.lane t) q →
      Step k s (.step t (.arrive (a.off s.launch t (s.lane t)) (s.word (a.off s.launch t (s.lane t))).phase))
        ((s.move t q).set (a.off s.launch t (s.lane t))
          ((s.word (a.off s.launch t (s.lane t))).arrive (n.eval s.launch t (s.lane t))))
  | expect {s t ds a n q} : t < k.threads → k.code[(s.lane t).pc]? = some (.expect ds a n) → Havoc ds (s.lane t) q →
      Step k s (.step t (.expect (a.off s.launch t (s.lane t)) (s.word (a.off s.launch t (s.lane t))).phase))
        ((s.move t q).set (a.off s.launch t (s.lane t))
          ((s.word (a.off s.launch t (s.lane t))).expect (n.eval s.launch t (s.lane t))))
  | act {s t i a q} : t < k.threads → k.code[(s.lane t).pc]? = some i → i.act s.launch t (s.lane t) = some a →
      Havoc i.defs (s.lane t) q → i.Steady s.launch t (s.lane t) q → s.drained t a →
      Step k s (.step t a)
        { s.move t { q with loaded := q.loaded || i.loads, reads := q.reads + i.reads, groups := i.groups s.now q.groups } with
          flight := if a.async then s.flight ++ [⟨s.now, t, a⟩] else s.flight }
  | land {s f} : f ∈ s.flight → s.ready f →
      Step k s (.land f.pos f.tid f.act (f.act.word.elim 0 fun w => (s.word w).phase))
        { s with
          flight := s.flight.erase f
          now := s.now + 1
          word := fun w => if f.act.word = some w then (s.word w).land f.act else s.word w }

/-! ## Memory order -/

/-- The accesses of an event, in the vocabulary of the fence rules. -/
def Event.effects : Event → List Effect
  | .step _ (.load ..) => [⟨.smem, .threads, false⟩]
  | .step _ (.store ..) | .step _ (.init _) => [⟨.smem, .threads, true⟩]
  | .step _ .tmemLoad => [⟨.tmem, .threads, false⟩]
  | .step _ .tmemStore => [⟨.tmem, .threads, true⟩]
  | .land _ _ (.cp ..) _ => [⟨.smem, .cpAsync, true⟩]
  | .land _ _ (.copy ..) _ => [⟨.smem, .tma, true⟩]
  | .land _ _ (.bulkStore ..) _ => [⟨.smem, .tma, false⟩]
  | .land _ _ (.mma ..) _ => [⟨.smem, .umma, false⟩, ⟨.tmem, .umma, true⟩]
  | _ => []

/-- How many groups lane `t` closed between the positions `i` and `j`. -/
def groups (tr : List Event) (t i j : Nat) : Nat :=
  (List.range j).countP fun m => i < m ∧ tr[m]? = some (.step t .group)

/-- A point of the happens-before graph: a trace position, or the completion of a barrier's phase. -/
inductive Node where
  | at (i : Nat)
  | phase (w g : Nat)

/-- Base order. An asynchronous effect comes after what its issuer did before it, but it is "not part of the program order"
(PTX ISA 9.5 §8.9.1.1). Order leaves it only toward a completion that covers it: the phase that counts a copy (`fill`) or
that a later commit of the lane signals (`commit`), and for a bulk store the wait for its group (`drain`). Only
`asyncRelay` lets a phase carry what the effect's issuer did before. -/
inductive Edge (P : Policy) (tr : List Event) : Node → Node → Prop where
  | po {i j t : Nat} {a b : Act} : tr[i]? = some (.step t a) → tr[j]? = some (.step t b) → i < j → Edge P tr (.at i) (.at j)
  | issue {i j k t g : Nat} {a b : Act} : tr[i]? = some (.step t a) → tr[j]? = some (.land k t b g) → i ≤ k →
      Edge P tr (.at i) (.at j)
  /-- `bar.warp.sync` orders what a lane did before it reached one before what another does after it left that one, for
  "memory ordering among threads participating in barrier" (PTX ISA 9.5 §9.7.15.2). §8.9.4 does not list it among what
  synchronizes, so this is the assumption `electedLane`. -/
  | warp {i j t u n n' : Nat} : P.electedLane = true → u / 32 = t / 32 → tr[i]? = some (.step u (.rally n)) →
      tr[j]? = some (.step t (.disperse n')) → n ≤ n' → Edge P tr (.at i) (.at j)
  /-- `cp.async.bulk.wait_group` returns once the bulk stores of a group are done (`State.drained`). -/
  | drain {i j k t x m g n : Nat} : tr[i]? = some (.land k t (.bulkStore x m) g) → tr[j]? = some (.step t (.drain n)) →
      n < groups tr t k j → Edge P tr (.at i) (.at j)
  | arrive {i t w g} : tr[i]? = some (.step t (.arrive w g)) → Edge P tr (.at i) (.phase w g)
  | expect {i t w g} : tr[i]? = some (.step t (.expect w g)) → Edge P tr (.at i) (.phase w g)
  | fill {i k t a n w g} : tr[i]? = some (.land k t (.copy a n w) g) → Edge P tr (.at i) (.phase w g)
  /-- `tcgen05.commit` signals after its lane's earlier MMAs. -/
  | commit {i j k k' t a na b nb w g g' : Nat} : tr[i]? = some (.land k t (.mma a na b nb) g') →
      tr[j]? = some (.land k' t (.commit w) g) → k < k' → Edge P tr (.at i) (.phase w g)
  /-- Only the issuer's earlier non-bulk copies are published by this hardware arrival. -/
  | cp {i j k k' t a n w g g' : Nat} : tr[i]? = some (.land k t (.cp a n) g') →
      tr[j]? = some (.land k' t (.cpArrive w) g) → k < k' → Edge P tr (.at i) (.phase w g)
  | relay {i j k t w g : Nat} {a b : Act} : P.asyncRelay = true → tr[i]? = some (.step t a) → tr[j]? = some (.land k t b g) →
      b.word = some w → i ≤ k → Edge P tr (.at i) (.phase w g)
  /-- A true wait observes the phase that completed last. -/
  | sync {j t w g : Nat} : tr[j]? = some (.step t (.pass w (g + 1))) → Edge P tr (.phase w g) (.at j)

/-- Not an asynchronous effect, so order passes through it. -/
def Node.through (tr : List Event) : Node → Prop
  | .at i => ∃ t a, tr[i]? = some (.step t a)
  | .phase .. => True

inductive HB (P : Policy) (tr : List Event) : Node → Node → Prop where
  | one {x y : Node} : Edge P tr x y → HB P tr x y
  | trans {x y z : Node} : HB P tr x y → y.through tr → HB P tr y z → HB P tr x z

/-- The event at `i` is complete, and visible to the one at `j`. For each pair of their accesses that
clash, the lane of `i` ran the completion `FenceRules` asks for, and an MMA operand's order rests on
`mmaReuse`. The MMAs of one lane execute in order. -/
def Orders (P : Policy) (tr : List Event) (i j : Nat) : Prop :=
  (∃ k k' t a na b nb g a' na' b' nb' g', tr[i]? = some (.land k t (.mma a na b nb) g) ∧
    tr[j]? = some (.land k' t (.mma a' na' b' nb') g') ∧ k < k') ∨
  (HB P tr (.at i) (.at j) ∧ ∃ x y, tr[i]? = some x ∧ tr[j]? = some y ∧
    ∀ e ∈ x.effects, ∀ f ∈ y.effects, Cert.Clash e f →
      (∀ k, pairRequires e.storage k e.access f.access = true →
        ∃ m t a, tr[i]? = some (.step t a) ∧ tr[m]? = some (.step t (.fence k)) ∧ i < m ∧ HB P tr (.at m) (.at j)) ∧
      (mmaPair e f = true → P.mmaReuse = true))

/-! ## Scope of a claim -/

/-- One channel's storage: its mbarriers, its stages, and whether it hands over the TMEM allocation. -/
structure Cover where
  words : List Nat
  smem : List (Nat × Nat)
  tmem : Bool

/-- What a claim is about and what it assumes beyond the machine. -/
structure Profile where
  /-- Bytes of the SMEM window. -/
  size : Nat
  cover : Cover
  policy : Policy
  /-- A parity-1 wait on a barrier with no completed phase is defined, and passes. -/
  fresh : Bool
  /-- A guarded `bra.uni` is taken uniformly. -/
  uniform : Bool
  /-- `Launch.steady` holds. -/
  steady : Bool
  /-- The MMAs, by program counter, whose instruction descriptor is taken to make no operand MN-major. -/
  kMajor : List Nat

inductive Cell where
  | smem (x : Nat)
  | tmem
  deriving DecidableEq

def Cover.has (c : Cover) : Cell → Prop
  | .smem x => ∃ r ∈ c.smem, r.1 ≤ x ∧ x < r.1 + r.2
  | .tmem => c.tmem = true

def within (a n x : Nat) : Prop := a ≤ x ∧ x < a + n

def Event.reads : Event → Cell → Prop
  | .step _ (.load a n), .smem x => within a n x
  | .step _ .tmemLoad, .tmem => True
  | .land _ _ (.bulkStore a n) _, .smem x => within a n x
  | .land _ _ (.mma a na b nb) _, .smem x => within a na x ∨ within b nb x
  | .land _ _ (.mma ..) _, .tmem => True
  | _, _ => False

def Event.writes : Event → Cell → Prop
  | .step _ (.store a n), .smem x => within a n x
  | .step _ (.init w), .smem x => within w 8 x
  | .step _ .tmemStore, .tmem => True
  | .land _ _ (.cp a n) _, .smem x | .land _ _ (.copy a n _) _, .smem x => within a n x
  | .land _ _ (.mma ..) _, .tmem => True
  | _, _ => False

/-- An 8-byte barrier operand that touches a covered mbarrier. -/
def Cover.hits (c : Cover) (w : Nat) : Prop := ∃ o ∈ c.words, o < w + 8 ∧ w < o + 8
def Cover.touches (c : Cover) (a n : Nat) : Prop := ∃ o ∈ c.words, o < a + n ∧ a < o + 8

/-- The 8-byte mbarrier at address `v` leaves the window, is misaligned, or overlaps a covered stage. -/
def Stray (F : Profile) (l : Launch) (v : Nat) : Prop :=
  v < l.base ∨ l.base + F.size < v + 8 ∨ v % 8 ≠ 0 ∨ ∃ r ∈ F.cover.smem, r.1 < v - l.base + 8 ∧ v - l.base < r.1 + r.2

/-- A barrier instruction is misplaced: on no mbarrier's place, or not on an initialized covered mbarrier
although it touches one. -/
def BadWord (F : Profile) (s : State) (t : Nat) (a : Addr) : Prop :=
  Stray F s.launch (a.eval s.launch t (s.lane t)) ∨ (F.cover.hits (a.off s.launch t (s.lane t)) ∧
    (a.off s.launch t (s.lane t) ∉ F.cover.words ∨ (s.word (a.off s.launch t (s.lane t))).count = 0))

/-- An access leaves the window or overlaps a covered mbarrier. -/
def BadSpan (F : Profile) (l : Launch) (v n : Nat) : Prop :=
  v < l.base ∨ l.base + F.size < v + n ∨ F.cover.touches (v - l.base) n

/-- Lane `t` is about to add to its turns, which makes them `h`, and a lane of its warp went or ended elsewhere.
PTX leaves an `.aligned` instruction undefined unless all lanes of the warp run it together. -/
def Astray (k : Program) (s : State) (t : Nat) (h : List Turn) : Prop :=
  ∃ u < k.threads, u / 32 = t / 32 ∧ ¬ h <+: (s.lane u).turns ∧
    (¬ (s.lane u).turns <+: (s.lane t).turns ∨ k.code[(s.lane u).pc]? = some .ret)

/-- A covered mbarrier's wait passed, and no `tcgen05.fence::after_thread_sync` followed. PTX gives a tcgen05
operation no order after that wait; here it is undefined. -/
def Unfenced (F : Profile) (q : Lane) : Prop := ∃ w ∈ q.waited, w ∈ F.cover.words

/-- Lane `t` is about to do something the semantics leaves undefined. -/
def Fault (F : Profile) (k : Program) (s : State) (t : Nat) : Prop :=
  let q := s.lane t
  let l := s.launch
  match k.code[q.pc]? with
  | none | some (.bad _) => True
  | some .ret => ∃ u < k.threads, u / 32 = t / 32 ∧ ¬ (s.lane u).turns <+: q.turns
  | some .meet | some (.cast ..) | some .rally => Astray k s t (q.turns ++ [(q.pc, true)])
  | some (.steer p _ _) => Astray k s t (q.turns ++ [(q.pc, decide (q.reg p ≠ 0))])
  | some (.br (some _) true _) => F.uniform = false
  | some (.named x) => x.eval l t q = 0 ∨ 16 ≤ x.eval l t q
  | some (.init a _) => Stray F l (a.eval l t q) ∨ (F.cover.hits (a.off l t q) ∧
      (a.off l t q ∉ F.cover.words ∨ (s.word (a.off l t q)).count ≠ 0))
  | some (.wait _ a x) => BadWord F s t a ∨ (a.off l t q ∈ F.cover.words ∧ F.fresh = false ∧
      x.eval l t q % 2 = 1 ∧ (s.word (a.off l t q)).phase = 0)
  -- A signal gives an earlier `tcgen05.ld` no order without `tcgen05.fence::before_thread_sync`; a commit fences itself.
  | some (.arrive _ a _) => BadWord F s t a ∨ (F.cover.tmem = true ∧ q.loaded = true ∧ a.off l t q ∈ F.cover.words)
  | some (.expect _ a _) | some (.commit a) | some (.cpArrive a) => BadWord F s t a
  | some (.tmemLoad _) | some .tmemStore => F.cover.tmem = true ∧ Unfenced F q
  | some (.cp a n src) => BadSpan F l (a.eval l t q) n ∨ a.eval l t q % n ≠ 0 ∨
      ∃ v, src = some v ∧ n < v.eval l t q
  | some (.bulkStore a n) => BadSpan F l (a.eval l t q) (l.moved t q n) ∨ Uneven l t q n
  | some (.copy d w n) => BadWord F s t w ∨ BadSpan F l (d.eval l t q) (l.moved t q n) ∨ Uneven l t q n
  | some (.mma a b desc) =>
    let mn bit := mnMajor (desc.eval l t q) bit && !F.kMajor.contains q.pc
    let (m, n) := l.span q.pc
    BadSpan F l (operand m (a.eval l t q)) m ∨ BadSpan F l (operand n (b.eval l t q)) n ∨ Unfenced F q ∨
      OffRow m (mn 15) (inAtom m (a.eval l t q)) ∨ OffRow n (mn 16) (inAtom n (b.eval l t q))
  -- PTX requires natural alignment.
  | some (.load _ a n) | some (.store a n) => BadSpan F l (a.eval l t q) n ∨ a.eval l t q % n ≠ 0
  | _ => False

/-- Launches with a 1 KiB-aligned SMEM window inside the 256 KiB a descriptor can address, a leader
in each warp, the copy and operand sizes in the tables, and steady loads if that is assumed. -/
structure Domain (size : Nat) (steady : Bool) (bytes : List (Nat × Nat)) (spans : List (Nat × Nat × Nat)) (l : Launch) :
    Prop where
  aligned : l.base % 1024 = 0
  fits : l.base + size ≤ 2 ^ 18
  leader : ∀ w, l.leader w / 32 = w
  copies : ∀ x ∈ bytes, l.bytes x.1 = x.2
  operands : ∀ x ∈ spans, l.span x.1 = x.2
  steadies : steady = true → l.steady = true

/-- The semantics for one channel. Only V1 and V2 are claimed, so completion, fairness and
observation are placeholders. -/
def semantics (decode : String → Option Program) (F : Profile) : Verified.Semantics where
  Bytes := String
  Program := Program
  Launch := Launch
  State := Program × State
  Event := Event
  Cell := Cell
  Observation := Unit
  decode := decode
  init k l s := ∃ q : Nat → Lane, (∀ t, (q t).pc = 0 ∧ (q t).syncs = 0 ∧ (q t).casts = 0 ∧ (q t).waited = [] ∧
    (q t).loaded = false ∧ (q t).turns = [] ∧ (q t).reads = 0 ∧ (q t).groups = []) ∧ s = (k, { launch := l, lane := q })
  step s e s' := s'.1 = s.1 ∧ Step s.1 s.2 e s'.2
  reads e c := F.cover.has c ∧ e.reads c
  writes e c := F.cover.has c ∧ e.writes c
  orders := Orders F.policy
  exempt _ _ _ := False
  undefined s := ∃ t < s.1.threads, Fault F s.1 s.2 t
  final _ := False
  fair _ _ := True
  observe _ := ()

def contract (decode : String → Option Program) (F : Profile) (bytes : List (Nat × Nat))
    (spans : List (Nat × Nat × Nat)) : Verified.Contract (semantics decode F) where
  domain := Domain F.size F.steady bytes spans
  mayWrite _ _ := True
  spec _ _ := True

end Warpdrive.Tier2
