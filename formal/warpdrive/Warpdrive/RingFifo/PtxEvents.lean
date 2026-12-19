import Warpdrive.RingFifo.PtxCursor

/-! Operand binding in the two-stage reuse fixture. A site is an *issued instruction*,
not a barrier completion. Polls can time out, the two elections are modeled as
independent (an over-approximation: PTX gives one leader per warp and mask),
and an issued copy need not have landed yet. -/
namespace Warpdrive.RingFifo.PtxEvents
open PtxInt PtxCursor

structure Addr where
  base : Nat
  disp : Nat := 0
  deriving DecidableEq, Repr

private def addr (s : String) : Option Addr := do
  let '[' :: rest := s.toList | none
  let ']' :: rev := rest.reverse | none
  match (fields '+' rev.reverse).map String.mk with
  | [r] => return ⟨← reg "%r" r, 0⟩
  | [r, off] => do
    let disp ← reg "" off
    guard (disp < 2^31)  -- PTX displacements are signed 32-bit
    return ⟨← reg "%r" r, disp⟩
  | _ => none

inductive Site where
  | init (bar : Addr) (count : Nat)
  | initFence
  | poll (bar : Addr) (phase timeout : Nat)
  | arm (bar : Addr) (bytes : Nat)
  | copy (bar : Addr)
  | arrive (bar : Addr) (count : Nat)
  deriving DecidableEq, Repr

/-- Barrier operand grammar of this profile. Pin the opaque, non-barrier operands of
its TMA copy; in particular this does not interpret a tensor map or derive its extent. -/
def decodeSite (line : String) : Option Site := do
  let (op, args) ← operands line
  match op, args with
  | "mbarrier.init.shared.b64", [a,n] => return .init (← addr a) (← reg "%r" n)
  | "fence.mbarrier_init.release.cluster", [""] => return .initFence
  | "mbarrier.try_wait.parity.shared.b64", ["P1",a,p,t] => do
    let timeout ← reg "" t
    guard (timeout < 2^32)  -- the suspend-time hint is a .u32
    return .poll (← addr a) (← reg "%r" p) timeout
  | "mbarrier.arrive.expect_tx.shared.b64", [d,a,n] =>
    let _ ← reg "%rd" d; return .arm (← addr a) (← reg "%r" n)
  | "mbarrier.arrive.shared.b64", [d,a,n] =>
    let _ ← reg "%rd" d; return .arrive (← addr a) (← reg "%r" n)
  | "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint",
      ["[%r5+128]", "[%rd3", "{%r24", "%r34}]", a, "%rd4"] => return .copy (← addr a)
  | _, _ => none

private def contains (key : List Char) : List Char → Bool
  | [] => key.isEmpty
  | c :: cs => key.isPrefixOf (c :: cs) || contains key cs

/-- Include the init publication fence and the TMA instruction that names a barrier,
not just instructions with an `mbarrier.` prefix. An unrecognized candidate fails. -/
def inventory (source : List String) : Option (List (Nat × Site)) :=
  (source.zipIdx.filter (fun (line, _) => contains "mbarrier".toList line.toList)).mapM fun (line, n) => do
    return (n+1, ← decodeSite line)

/-- Controls: a timeout or displacement too wide for its 32-bit operand is rejected. -/
example : decodeSite "\tmbarrier.try_wait.parity.shared.b64 P1, [%r19], %r36, 10000000;" ≠ none := by
  decide
example : decodeSite "\tmbarrier.try_wait.parity.shared.b64 P1, [%r19], %r36, 4294967296;" = none := by
  decide
example : decodeSite "\tmbarrier.try_wait.parity.shared.b64 P1, [%r19+2147483648], %r36, 1;" = none := by
  decide

theorem reuseInventory : inventory reuse = some [
    (46, .init ⟨15,0⟩ 16), (48, .init ⟨15,16⟩ 17), (50, .initFence),
    (73, .poll ⟨19,0⟩ 36 10000000), (82, .arm ⟨4,0⟩ 21), (92, .copy ⟨4,0⟩),
    (124, .poll ⟨8,0⟩ 39 10000000), (139, .arrive ⟨8,16⟩ 32)] := by decide +kernel

/-- Operand values in CTA-relative shared bytes; `poll` reports an attempt, not success. -/
inductive Issue where
  | init (bar count : Nat) | initFence | poll (bar parity timeout : Nat)
  | arm (bar bytes : Nat) | copy (bar : Nat) | arrive (bar count : Nat)
  deriving DecidableEq, Repr

private def Addr.value (a : Addr) (s : Regs) : Nat :=
  (s.r a.base + BitVec.ofNat 32 a.disp).toNat

def Site.issue (s : Regs) : Site → Issue
  | .init a n => .init (a.value s) (s.r n).toNat
  | .initFence => .initFence
  | .poll a p t => .poll (a.value s) (s.r p).toNat t
  | .arm a n => .arm (a.value s) (s.r n).toNat
  | .copy a => .copy (a.value s)
  | .arrive a n => .arrive (a.value s) (s.r n).toNat

inductive Point where
  | initFull | initEmpty | initFence | emptyPoll | armFull | issueFull | fullPoll | returnEmpty
  deriving DecidableEq, Repr

def Point.line : Point → Nat
  | .initFull => 46 | .initEmpty => 48 | .initFence => 50 | .emptyPoll => 73
  | .armFull => 82 | .issueFull => 92 | .fullPoll => 124 | .returnEmpty => 139

def Point.prelude : Point → List Nat
  | .initFull => [43,44,45] | .initEmpty => [43,44,47] | .initFence => []
  | .emptyPoll => [64,65,68] | .armFull => [64,65,81] | .issueFull => [64,65]
  | .fullPoll => [118,119] | .returnEmpty => [118,119,138]

def Point.index (s : Regs) : Point → Word
  | .initFull | .initEmpty => s.r 3 -- initializing lane
  | .initFence => 0
  | .emptyPoll | .armFull | .issueFull => s.r 37
  | .fullPoll | .returnEmpty => s.r 40

def atSite (src : List String) (k : Point) (s : Regs) : Option Issue := do
  let site ← decodeSite (← src[k.line - 1]?)
  project src k.prelude s (fun t => site.issue t)

def Point.operands (k : Point) (base index phase : Nat) : Issue :=
  let full := base + 8 * index
  let empty := full + 16
  match k with
  | .initFull => .init full 1 | .initEmpty => .init empty 32 | .initFence => .initFence
  | .emptyPoll => .poll empty phase 10000000
  | .armFull => .arm full 8192 | .issueFull => .copy full
  | .fullPoll => .poll full phase 10000000 | .returnEmpty => .arrive empty 1

def expected (k : Point) (s : Regs) : Issue :=
  let phase := match k with
    | .emptyPoll => (s.r 36).toNat | .fullPoll => (s.r 39).toNat | _ => 0
  k.operands (s.r 1).toNat (k.index s).toNat phase

private theorem stageAddress (b i : Word) (off : Nat) (fit : b.toNat + 32 ≤ 2^32)
    (hi : i.toNat < 2) (ho : off ≤ 16) :
    ((b + (i <<< 3)) + BitVec.ofNat 32 off).toNat = b.toNat + 8 * i.toNat + off := by
  have shift : (i <<< 3).toNat = 8 * i.toNat := by
    have : i.toNat = 0 ∨ i.toNat = 1 := by omega
    rcases this with h | h
    · rw [show i = 0 from BitVec.eq_of_toNat_eq h]; decide
    · rw [show i = 1 from BitVec.eq_of_toNat_eq h]; decide
  simp only [BitVec.toNat_add, BitVec.toNat_ofNat, shift]
  rw [Nat.mod_eq_of_lt (show b.toNat + 8 * i.toNat < 2^32 by omega),
      Nat.mod_eq_of_lt (show off < 2^32 by omega), Nat.mod_eq_of_lt (by omega)]

/-- Exact FULL/EMPTY byte address, parity, init/contribution count or transaction size,
for *every* legal index and base that fits the 32-byte arena. -/
theorem reuseSiteOperands (k : Point) (s : Regs) (fit : (s.r 1).toNat + 32 ≤ 2^32)
    (hi : (k.index s).toNat < 2) : atSite reuse k s = some (expected k s) := by
  cases k with
  | initFull =>
    apply congrArg (fun a => some (Issue.init a 1)); exact stageAddress _ _ 0 fit hi (by decide)
  | initEmpty =>
    apply congrArg (fun a => some (Issue.init a 32)); exact stageAddress _ _ 16 fit hi (by decide)
  | initFence => rfl
  | emptyPoll =>
    apply congrArg (fun a => some (Issue.poll a (s.r 36).toNat 10000000))
    change ((_ + BitVec.ofNat 32 0) : Word).toNat = _
    rw [show BitVec.ofNat 32 0 = 0#32 by rfl, BitVec.add_zero]
    exact stageAddress _ _ 16 fit hi (by decide)
  | armFull =>
    apply congrArg (fun a => some (Issue.arm a 8192)); exact stageAddress _ _ 0 fit hi (by decide)
  | issueFull =>
    apply congrArg (fun a => some (Issue.copy a)); exact stageAddress _ _ 0 fit hi (by decide)
  | fullPoll =>
    apply congrArg (fun a => some (Issue.poll a (s.r 39).toNat 10000000)); exact stageAddress _ _ 0 fit hi (by decide)
  | returnEmpty =>
    apply congrArg (fun a => some (Issue.arrive a 1)); exact stageAddress _ _ 16 fit hi (by decide)

/-- These still decode, but poll FULL instead of EMPTY, or poll with the index as parity. -/
theorem wrongPollOperands :
    let s : Regs := ⟨fun r => if r = 37 then 1 else 0, fun _ => true⟩
    expected .emptyPoll s = .poll 24 0 10000000 ∧
    atSite (reuse.set 72 "mbarrier.try_wait.parity.shared.b64 P1, [%r4], %r36, 10000000;")
      .emptyPoll s = some (.poll 8 0 10000000) ∧
    atSite (reuse.set 72 "mbarrier.try_wait.parity.shared.b64 P1, [%r19], %r37, 10000000;")
      .emptyPoll s = some (.poll 24 1 10000000) := by decide +kernel

#print axioms reuseInventory
#print axioms reuseSiteOperands

end Warpdrive.RingFifo.PtxEvents
