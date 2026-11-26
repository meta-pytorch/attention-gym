import Warpdrive.WitnessDecode
import Warpdrive.TmaPhase

/-! Fixed-width execution of the arithmetic slice of both admitted PTX listings.
`cursorCode`, `waitOperands`, `branchOperands` and `stageAddress` come from the
exact renderer. Iteration means a local turn in which the wait (and the consumer's
delay) has returned; elections and the reader guard only select whether the optional
arithmetic runs. Nothing here executes a PTX memory operation or proves a wait succeeds. -/
namespace Warpdrive.CursorLowering

open WitnessDecode

abbrev Word := BitVec 32
private abbrev word := BitVec.ofNat 32

structure Registers where
  r : Reg32 → Word
  p : Pred → Bool

private def Registers.write (s : Registers) (d : Reg32) (value : Word) : Registers :=
  { s with r := fun r => if r = d then value else s.r r }

private def Registers.writePred (s : Registers) (d : Pred) (value : Bool) : Registers :=
  { s with p := fun p => if p = d then value else s.p p }

private def value (s : Registers) : Operand32 → Word
  | .reg r => s.r r
  | .imm n => word n

private def compare (test : Compare32) (a b : Word) : Bool :=
  match test with
  | .eq => a == b
  | .ne => a != b
  | .ltSigned => decide (a.toInt < b.toInt)

def execute (s : Registers) : Instr32 → Registers
  | .mov d v => s.write d (value s v)
  | .neg d r => s.write d (-s.r r)
  | .add d l r => s.write d (s.r l + value s r)
  | .shl d r bits => s.write d (s.r r <<< bits.val)
  | .setp c d l r => s.writePred d (compare c (s.r l) (value s r))
  | .orPred d l r => s.writePred d (s.p l || s.p r)
  | .select d y n p => s.write d (value s (if s.p p then y else n))
  | .xor d l r => s.write d (s.r l ^^^ s.r r)

def exec (s : Registers) (b : Block) : Registers := (cursorCode b).foldl execute s

/-- Effective CTA-relative byte address of a typed shared-memory operand. -/
def address (s : Registers) (a : Address32) : Word := s.r a.base + word a.displacement

def accessed (s : Registers) (site : StageAccess) : Nat := (address s (stageAddress site)).toNat

def waitInput (s : Registers) (b : Block) : Option (Nat × Nat) :=
  (waitOperands b).map fun (addr, parity) => ((address s addr).toNat, (s.r parity).toNat)

def takenTarget (s : Registers) (b : Block) : Option Block := do
  let (p, target) ← branchOperands b
  if s.p p then some target else none

inductive Endpoint where
  | producer | consumer

private def Endpoint.start : Endpoint → Block
  | .producer => .startProducer | .consumer => .startConsumer

def Endpoint.waitBlock : Endpoint → Block
  | .producer => .emptyWait | .consumer => .fullWait

def Endpoint.addrBlock : Endpoint → Block
  | .producer => .emptyAddr | .consumer => .fullAddr

def Endpoint.stepBlock : Endpoint → Block
  | .producer => .stepProducer | .consumer => .stepConsumer

def Endpoint.backedge : Endpoint → Block
  | .producer => .emptyAddr | .consumer => .clockStart

def Endpoint.initialParity : Endpoint → Nat
  | .producer => 1 | .consumer => 0

private def Endpoint.stageReg : Endpoint → Reg32
  | .producer => 40 | .consumer => 43

private def Endpoint.parityReg : Endpoint → Reg32
  | .producer => 39 | .consumer => 42

private def Endpoint.indexReg : Endpoint → Reg32
  | .producer => 41 | .consumer => 44

private def delta (n tile : Nat) : Word := BitVec.ofInt 32 ((tile : Int) - n)

/-- The live register invariant at the entrance to a turn; temporary registers and
predicates are unconstrained. The producer has a separate negative-to-zero counter. -/
structure At (e : Endpoint) (base n tile : Nat) (s : Registers) : Prop where
  baseReg : s.r 1 = word base
  boundReg : s.r 7 = word n
  stage : s.r e.stageReg = word (TmaPhase.slot tile).val
  parity : s.r e.parityReg = word ((e.initialParity + TmaPhase.phase tile) % 2)
  index : s.r e.indexReg = word tile
  countdown : e = .producer → s.r 38 = delta n tile

private theorem signedWord {n : Nat} (h : n < 2^31) : (word n).toInt = (n : Int) := by
  refine (BitVec.toInt_eq_toNat_of_lt ?_).trans ?_
  · rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt (show n < 2^32 by omega)]; omega
  · rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt (show n < 2^32 by omega)]

private theorem signedDelta {n tile : Nat} (hn : n < 2^31) (ht : tile ≤ n) :
    (delta n tile).toInt = (tile : Int) - n := by
  unfold delta
  apply BitVec.toInt_ofInt_eq_self (by decide) <;> omega

private theorem deltaZero (n : Nat) : delta n 0 = -word n := by
  simp [delta, BitVec.ofInt_neg]

private theorem deltaSucc (n tile : Nat) : delta n tile + 1#32 = delta n (tile + 1) := by
  unfold delta
  rw [show (((tile + 1 : Nat) : Int) - n) = ((tile : Int) - n) + 1 by omega, BitVec.ofInt_add]
  rfl

private theorem indexSucc (tile : Nat) : word tile + 1#32 = word (tile + 1) :=
  (BitVec.ofNat_add tile 1).symm

private theorem zeroDelta {n tile : Nat} (hn : n < 2^31) (ht : tile ≤ n) :
    delta n tile = word 0 ↔ tile = n := by
  constructor
  · intro eq
    have hs := signedDelta hn ht
    rw [eq] at hs
    change (0 : Int) = (tile : Int) - n at hs
    omega
  · rintro rfl; simp [delta]

private theorem eqIndex {a b : Nat} (ha : a < 2^32) (hb : b < 2^32) :
    word a = word b ↔ a = b := by
  constructor
  · intro eq
    simpa [Nat.mod_eq_of_lt ha, Nat.mod_eq_of_lt hb] using congrArg BitVec.toNat eq
  · exact congrArg word

private theorem startAt (e : Endpoint) {s : Registers} {base n : Nat}
    (hb : s.r 1 = word base) (hn : s.r 7 = word n) : At e base n 0 (exec s e.start) := by
  cases e <;> constructor <;>
    simp (config := { decide := true }) [Endpoint.start, Endpoint.stageReg, Endpoint.parityReg,
      Endpoint.indexReg, Endpoint.initialParity, exec, cursorCode, execute, Registers.write,
      value, TmaPhase.slot, TmaPhase.phase, hb, hn, deltaZero]

/-- With the role and bound registers loaded, zero tiles skip both loops. The signed
entry compares a nonnegative `n < 2^31` against one, not an unsigned `%r7`. -/
theorem entryBranches {s : Registers} {n : Nat} (hn : n < 2^31) (bound : s.r 7 = word n) :
    (s.r 2 = 0 → takenTarget (exec s .chooseProducer) .chooseProducer =
      if n = 0 then some .chooseConsumer else none) ∧
    (s.r 2 = 1 → takenTarget (exec s .chooseConsumer) .chooseConsumer = none) ∧
    takenTarget (exec s .hasTiles) .hasTiles = if n = 0 then some .exit else none := by
  have hz : ((n : Int) < 1) ↔ n = 0 := by omega
  constructor
  · intro role
    simp (config := { decide := true }) [takenTarget, branchOperands, exec, cursorCode, execute,
      Registers.writePred, compare, value, role, bound, signedWord hn, hz]
  constructor
  · intro role
    simp (config := { decide := true }) [takenTarget, branchOperands, exec, cursorCode, execute,
      Registers.writePred, compare, value, role]
  · simp (config := { decide := true }) [takenTarget, branchOperands, exec, cursorCode, execute,
      Registers.writePred, compare, value, bound, signedWord hn, hz]

/-- Local arithmetic along the selected successful-wait path. `active` denotes an
issue election on the producer or a lane-zero read on the consumer. Arming does
not write registers used by this slice. The consumer's fence choice is irrelevant
here: neither the fence nor the EMPTY arrival changes its cursor registers. -/
def turn (e : Endpoint) (active : Bool) (s : Registers) : Registers :=
  match e with
  | .producer =>
    let a := exec s .emptyAddr
    exec (if active then exec a .copy else a) .stepProducer
  | .consumer =>
    let a := exec s .fullAddr
    exec (exec (if active then exec a .readTile else a) .joinReaders) .stepConsumer

attribute [local simp] Endpoint.stageReg Endpoint.parityReg Endpoint.indexReg
  Endpoint.initialParity Endpoint.backedge Endpoint.stepBlock Endpoint.addrBlock Endpoint.waitBlock
  exec cursorCode execute Registers.write Registers.writePred value compare

set_option maxHeartbeats 600000 in
theorem turnAt (e : Endpoint) (active : Bool) {s : Registers} {base n tile : Nat}
    (bound : n < 2^31) (tileIn : tile < n) (h : At e base n tile s) :
    At e base n (tile + 1) (turn e active s) ∧
    takenTarget (turn e active s) e.stepBlock = if tile + 1 < n then some e.backedge else none := by
  have hprod := zeroDelta bound (show tile + 1 ≤ n by omega)
  have hcons := eqIndex (a := tile + 1) (b := n) (by omega) (by omega)
  have hnext : tile + 1 = n ↔ ¬tile + 1 < n := by omega
  have st : (TmaPhase.slot tile).val = tile % 4 % 2 := by
    change tile % 2 = tile % 4 % 2
    omega
  have st' : (TmaPhase.slot (tile + 1)).val = (tile % 4 + 1) % 2 := by
    change (tile + 1) % 2 = (tile % 4 + 1) % 2
    omega
  have bit (initial : Nat) : (initial + TmaPhase.phase tile) % 2 =
      (initial + tile % 4 / 2) % 2 := by unfold TmaPhase.phase; omega
  have bit' (initial : Nat) : (initial + TmaPhase.phase (tile + 1)) % 2 =
      (initial + (tile % 4 + 1) / 2) % 2 := by unfold TmaPhase.phase; omega
  have bit'₀ := by simpa only [Nat.zero_add] using bit' 0
  have residues : tile % 4 = 0 ∨ tile % 4 = 1 ∨ tile % 4 = 2 ∨ tile % 4 = 3 := by omega
  cases e <;> cases active <;>
    obtain ⟨baseReg, boundReg, stage, parity, index, countdown⟩ := h <;>
    simp only [Endpoint.stageReg, Endpoint.parityReg, Endpoint.indexReg,
      Endpoint.initialParity, st, bit] at stage parity index <;>
    constructor
  all_goals first
    | (constructor <;> rcases residues with res | res | res | res <;>
        simp (config := { decide := true }) [turn, baseReg, boundReg, stage, parity, index,
          countdown, indexSucc, deltaSucc, st', bit', bit'₀, res])
    | (by_cases last : tile + 1 < n <;>
        simp (config := { decide := true }) [turn, takenTarget, branchOperands,
          boundReg, index, countdown, indexSucc, deltaSucc, hprod, hcons, hnext, last])

/-- Replay any prefix of successful local turns after the actual cursor setup.
The list records the optional issue/read choice for each completed turn. -/
def replay (e : Endpoint) (path : List Bool) (s : Registers) : Registers :=
  path.foldl (fun regs active => turn e active regs) (exec s e.start)

private theorem foldAt (e : Endpoint) (path : List Bool) {s : Registers} {base n tile : Nat}
    (bound : n < 2^31) (within : tile + path.length ≤ n) (h : At e base n tile s) :
    At e base n (tile + path.length) (path.foldl (fun regs active => turn e active regs) s) := by
  induction path generalizing s tile with
  | nil => simpa
  | cons active path ih =>
    simp only [List.length_cons, List.foldl_cons] at within ⊢
    rw [show tile + (path.length + 1) = tile + 1 + path.length by omega]
    exact ih (by omega) (turnAt e active bound (by omega) h).1

theorem prefixAt (e : Endpoint) (path : List Bool) {s : Registers} {base n : Nat}
    (baseReg : s.r 1 = word base) (boundReg : s.r 7 = word n) (bound : n < 2^31)
    (prefixIn : path.length ≤ n) : At e base n path.length (replay e path s) := by
  simpa only [Nat.zero_add] using foldAt e path bound (by simpa) (startAt e baseReg boundReg)


/-- The loop index never reaches the sign bit, including after the final step.
The producer's PTX negation and subsequent increments represent `tile - n` in
signed 32 bits (they need not be nonnegative in the unsigned interpretation). -/
theorem indicesExact {e base n tile s} (h : At e base n tile s) (bound : n < 2^31)
    (within : tile ≤ n) :
    (s.r e.indexReg).toInt = (tile : Int) ∧
    (e = .producer → (s.r 38).toInt = (tile : Int) - n) := by
  refine ⟨?_, ?_⟩
  · rw [h.index, signedWord (show tile < 2^31 by omega)]
  · intro producer
    rw [h.countdown producer, signedDelta bound within]

/-- Start offsets in the dynamic shared-memory allocation, not generic virtual addresses. -/
def fullOffset (stage : TmaPhase.Stage) := 8 * stage.val
def emptyOffset (stage : TmaPhase.Stage) := 16 + fullOffset stage
def payloadOffset (stage : TmaPhase.Stage) := 128 + 8192 * stage.val

def sharedBytes : Nat := 16512

/-- Highest exclusive endpoint of the three objects is `sharedBytes`; fitting this
interval in the CTA-relative address space suffices even at its last byte. The
larger runtime questions of backed allocation and shared-space mapping are separate. -/
theorem stageExtents (stage : TmaPhase.Stage) :
    fullOffset stage + 8 ≤ sharedBytes ∧ emptyOffset stage + 8 ≤ sharedBytes ∧
    payloadOffset stage + 8192 ≤ sharedBytes := by
  have := stage.isLt
  simp only [emptyOffset, fullOffset, payloadOffset, sharedBytes]
  omega

private theorem shift3 : (3 : Fin 32).val = 3 := rfl
private theorem shift13 : (13 : Fin 32).val = 13 := rfl

set_option maxHeartbeats 400000 in
theorem waitAt (e : Endpoint) {s : Registers} {base n tile : Nat} (h : At e base n tile s)
    (fits : base + sharedBytes ≤ 2^32) :
    waitInput (exec s e.addrBlock) e.waitBlock =
      some (base + (match e with
        | .producer => emptyOffset (TmaPhase.slot tile)
        | .consumer => fullOffset (TmaPhase.slot tile)),
        (e.initialParity + TmaPhase.phase tile) % 2) := by
  have small := (TmaPhase.slot tile).isLt
  unfold sharedBytes at fits
  cases e <;>
    have stage := h.stage <;> have parity := h.parity <;> simp only [Endpoint.stageReg,
      Endpoint.parityReg, Endpoint.initialParity] at stage parity <;>
    simp (config := { decide := true }) [waitInput, waitOperands, address, h.baseReg, stage,
      parity, fullOffset, emptyOffset, Nat.shiftLeft_eq, shift3] <;>
    omega

/-- The decoded parity operand is exactly the operand of `TmaPhase.enabled`
(via `cursorAt`); this says nothing about the barrier's actual phase. -/
theorem waitParity (e : Endpoint) (tile : Nat) :
    (e.initialParity + TmaPhase.phase tile) % 2 = (cursorAt e.initialParity tile).2 := by
  rw [cursorExact _ _ (by cases e <;> decide)]
  rfl

/-- The two initializing lanes supply their lane number as the physical stage. -/
theorem initAddresses {s : Registers} (stage : TmaPhase.Stage) {base : Nat}
    (hb : s.r 1 = word base) (lane : s.r 3 = word stage.val) (fits : base + sharedBytes ≤ 2^32) :
    accessed (exec s .init) .initFull = base + fullOffset stage ∧
    accessed (exec s .init) .initEmpty = base + emptyOffset stage := by
  have small := stage.isLt
  unfold sharedBytes at fits
  simp (config := { decide := true }) [accessed, address, stageAddress, hb, lane,
    fullOffset, emptyOffset, Nat.shiftLeft_eq, shift3]
  omega

set_option maxHeartbeats 400000 in
/-- Arming and the TMA completion operand use the same FULL object, regardless of
which lanes were elected. The destination is the first byte of the staged payload. -/
theorem producerAddresses {s : Registers} {base n tile : Nat} (h : At .producer base n tile s)
    (fits : base + sharedBytes ≤ 2^32) :
    let armed := exec (exec s .emptyAddr) .arm
    let copied := exec (exec s .emptyAddr) .copy
    let stage := TmaPhase.slot tile
    accessed armed .armFull = base + fullOffset stage ∧
    accessed copied .issueFull = base + fullOffset stage ∧
    accessed copied .issuePayload = base + payloadOffset stage := by
  have small := (TmaPhase.slot tile).isLt
  have stage := h.stage
  simp only [Endpoint.stageReg] at stage
  unfold sharedBytes at fits
  simp (config := { decide := true }) [accessed, address, stageAddress, h.baseReg, stage,
    fullOffset, payloadOffset, Nat.shiftLeft_eq, shift3, shift13]
  omega

set_option maxHeartbeats 400000 in
/-- If executed, the loads address the first and last BF16 of the produced tile.
Both reader paths, with either fence profile, arrive on that stage's EMPTY object. -/
theorem consumerAddresses {s : Registers} {base n tile : Nat} (h : At .consumer base n tile s)
    (fits : base + sharedBytes ≤ 2^32) (reader : Bool) (shape : Shape) :
    let addr := exec s .fullAddr
    let read := exec addr .readTile
    let joined := exec (if reader then read else addr) .joinReaders
    let arrived := exec (if shape.releaseFence then exec joined .proxyFence else joined) .arriveEmpty
    let stage := TmaPhase.slot tile
    accessed read .readFirst = base + payloadOffset stage ∧
    accessed read .readLast = base + payloadOffset stage + 8190 ∧
    accessed arrived .arriveEmpty = base + emptyOffset stage := by
  have small := (TmaPhase.slot tile).isLt
  have stage := h.stage
  simp only [Endpoint.stageReg] at stage
  unfold sharedBytes at fits
  obtain ⟨fence⟩ := shape
  cases reader <;> cases fence <;>
    simp (config := { decide := true }) [accessed, address, stageAddress, h.baseReg, stage,
      fullOffset, emptyOffset, payloadOffset, Nat.shiftLeft_eq, shift3, shift13] <;> omega

end Warpdrive.CursorLowering
