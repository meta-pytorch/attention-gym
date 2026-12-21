import Warpdrive.GradeF.LocalLoop

/-! From the very first instruction to ret, including the warp-zero broadcast,
initialization, role selection and the empty launch. -/
namespace Warpdrive.GradeF.Local
open RingFifo.PtxInt

/-- Live values on the edge to the consumer dispatch. The buggy fixture was
separately compiled, so its count register is different. -/
structure Input where
  base : Word
  warp : Word
  n : Word
  ptr : BitVec 64
  valid : Bool

def input (v : Variant) (s : File) : Input :=
  let r := if v = .late then 8 else 9
  ⟨s.w.r 1, s.w.r 2, s.w.r r, s.d 6, s.rOK 1 && s.rOK 2 && s.rOK r && s.kind 6 == .bits⟩

def initial (a : Args) (i : Thread) : Input :=
  ⟨w32 a.base, if i.val < 32 then 0 else 1, w32 a.n, w64 a.out, true⟩

def enter (v : Variant) (a : Args) (i : Thread) : Result :=
  let b := boot a i (kernel v).boot {} {}
  (block a i (parts v).dispatch b.file none).prepend b.actions

private theorem warp (i : Thread) : Bin.shr.eval (w32 (i.val / 32 * 32)) 5#32 =
    if i.val < 32 then 0 else 1 := by
  split
  · rw [show i.val / 32 = 0 by omega]; rfl
  · rw [show i.val / 32 = 1 by omega]; rfl

theorem positive (h : Fits a) : Cmp.lt.eval true (w32 a.n) 1#32 = decide (a.n = 0) := by
  have hn := h.1
  change decide ((w32 a.n).toInt < 1) = _
  have nn : (w32 a.n).toNat = a.n := by rw [w32, BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by omega)]
  rw [BitVec.toInt_eq_toNat_of_lt (show 2 * (w32 a.n).toNat < 2^32 by rw [nn]; omega), nn, Bool.eq_iff_iff]
  simp; omega

variable {i : Thread}

private theorem smallLane (hi : i.val < 32) :
    Cmp.gt.eval false (w32 (i.val % 32)) 1#32 = decide (2 ≤ i.val) := by
  change decide ((↑(w32 (i.val%32)).toNat : Int) > 1) = _
  rw [Nat.mod_eq_of_lt hi, w32, BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by omega), Bool.eq_iff_iff]
  simp; omega

private theorem initSites (h : Fits a) (hi : i.val < 2) :
    let p := Bin.add.eval (w32 a.base) (Bin.shl.eval (w32 (i.val%32)) 3#32)
    p.toNat = full a i.val ∧ (p + 16#32).toNat = empty a i.val := by
  have b := addresses h i.val
  rw [Nat.mod_eq_of_lt hi] at b
  rw [Nat.mod_eq_of_lt (show i.val < 32 by omega)]
  exact ⟨b.1,b.2.1⟩

def Dispatch (v : Variant) (a : Args) (i : Thread) (r : Result) : Prop :=
  visible r.actions = setup a i ∧
  if i.val < 32 ∧ 0 < a.n then r.jump = none ∧ prod r.file = producer v a 0
  else r.jump = some 13 ∧ input v r.file = initial a i

set_option maxHeartbeats 3000000
set_option maxRecDepth 4000

theorem dispatch (v : Variant) (h : Fits a) (i : Thread) : Dispatch v a i (enter v a i) := by
  have sign := positive h
  by_cases hp : i.val < 32
  case' neg => have hi : ¬i.val < 2 := by omega
  case' pos =>
    have hl := smallLane hp
    by_cases hi : i.val < 2
    case' pos =>
      have hle : ¬2 ≤ i.val := by omega
      obtain ⟨hf,he⟩ := initSites h hi
    case' neg => have hle : 2 ≤ i.val := by omega
  all_goals
    by_cases hn : a.n = 0
    case' neg => have hn' : 0 < a.n := by omega
  all_goals cases v
  all_goals
    simp (config := { decide := true }) only [Dispatch, enter, setup, initial, parts, kernel, boot, block,
      issue, File.alu, File.word, File.wide, File.mark, File.valid, File.addr, set,
      show ∀ w : Word, w + 0#32 = w from fun w => BitVec.add_zero w, Regs.write, Regs.writeP, exec,
      Arg.val, Effect.actions, Result.prepend, prod, input, warp, *, decide_false, decide_true,
      ↓reduceIte, Bool.and_true, Bool.true_and, and_self, true_and, and_true, Bool.true_or,
      Bool.false_or] <;> first | exact ⟨rfl,rfl⟩ | rfl

end Warpdrive.GradeF.Local
