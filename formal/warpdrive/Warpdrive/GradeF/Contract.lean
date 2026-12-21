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

def Reference (l : Launch) (o : Observation) : Prop :=
  ∀ t, t < l.n → ∀ value, o (l.out + 4*t) value ↔ value = cvt (l.tile t 1093)

end Warpdrive.GradeF
