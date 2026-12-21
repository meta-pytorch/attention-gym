import Std

namespace Warpdrive.GradeF

/-- Values exposed by the supported ABI, with shared and global byte addresses. -/
structure Args where
  n : Nat
  base : Nat
  out : Nat
  leader : Fin 32

/-- Local instructions after register evaluation. The supported data path has a single
live BF16 load and stores its FP32 widening. Poll is followed by a retry branch. -/
inductive Action where
  | localStep
  | shuffle (site : Nat)
  | init (addr count : Nat)
  | initFence
  | sync
  | elect (site : Nat)
  | wait (addr parity : Nat)
  | arm (addr bytes : Nat)
  | copy (dest bar x y : Nat)
  | load (addr : Nat)
  | store (addr : Nat)
  | fence
  | arrive (addr count : Nat)
  | fault
  deriving DecidableEq, Repr

abbrev Thread := Fin 64
abbrev Script := Args → Thread → List Action

def full (a : Args) (t : Nat) := a.base + 8 * (t % 2)
def empty (a : Args) (t : Nat) := full a t + 16
def dest (a : Args) (t : Nat) := a.base + 8192 * (t % 2) + 128

def Fits (a : Args) : Prop := 64 * a.n < 2^31 ∧ a.base + 16512 ≤ 2^32 ∧ a.out + 4 * a.n ≤ 2^64

def visible (xs : List Action) := xs.filter (· != .localStep)

end Warpdrive.GradeF
