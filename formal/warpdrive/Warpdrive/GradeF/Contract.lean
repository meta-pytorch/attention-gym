import Warpdrive.GradeF.Memory

namespace Warpdrive.GradeF

def Domain (l : Launch) : Prop :=
  64*l.n < 2^31 ∧ l.base + 16512 ≤ 2^32 ∧ l.out + 4*l.n ≤ 2^64 ∧
  l.base % 1024 = 0 ∧ l.out % 4 = 0 ∧ l.input % 16 = 0 ∧ l.input + 8192*l.n ≤ 2^64 ∧
  l.out < 2^64 ∧ l.input < 2^64 ∧
  (l.out + 4*l.n ≤ l.input ∨ l.input + 8192*l.n ≤ l.out)

def MayWrite (l : Launch) : Cell → Prop
  | .shared j => span l.base 16512 j
  | .global j => span l.out (4*l.n) j

/-- BF16 has the FP32 sign and exponent and seven fraction bits. Widening
appends sixteen zero fraction bits, except that any NaN may represent a NaN. -/
def Widen (x : BitVec 16) (v : BitVec 32) : Prop :=
  if (x &&& 0x7fff) ≤ 0x7f80 then v = x ++ 0#16 else isF32NaN v

def Reference (l : Launch) (o : Observation) : Prop :=
  ∀ t, t < l.n → ∀ value, o (l.out + 4*t) value ↔ Widen (l.tile t 1093) value

end Warpdrive.GradeF
