import Warpdrive.SmemPlan

/-! # One buffer's stage family

`storage.allocate` certifies a stride only for one non-unit stage leaf. Work in the
static, zero-offset, byte-element fragment of `SmemPlan`. The root address is supplied,
not predicted. `align` is the required alignment of each stage start, **not** necessarily
`SmemBuffer.align` (which applies only to the allocation). -/
namespace Warpdrive.SmemStages
open SmemPlan

/-- Input facts in element and byte units. A padded tile may have holes. SW128 must
preserve whole 128-byte blocks, as in `storage._swizzle_block_bytes`. -/
structure Profile (v : View) (m : Mode) (align : Nat) : Prop where
  stage : v.layout.stage = [m]
  depth : 1 < m.extent
  pitch : maxOffset v.layout.tile < m.stride
  fit : v.layout.bytes v.dtype ≤ v.root.bytes
  positive : 0 < align
  base : align ∣ v.root.base
  step : align ∣ m.stride * v.dtype.bytes
  swizzle : match v.layout.swizzle with
    | .plain => True
    | .sw343 => 128 ∣ align ∧ 128 ∣ (maxOffset v.layout.tile + 1) * v.dtype.bytes ∧
        v.dtype.bytes ∣ v.root.base
    | .unsupported => False

/-- Every stage gets a nonempty, aligned interval inside the allocation, covering
all its modeled physical bytes. Intervals are in stage order and cannot intersect. -/
structure Contract (v : View) (depth align : Nat) : Prop where
  spans : ∀ i, i < depth → ∃ r, v.span? i = some r ∧ align ∣ r.lo ∧
    v.root.base ≤ r.lo ∧ r.lo < r.hi ∧ r.hi ≤ v.root.base + v.root.bytes ∧
    ∀ a, v.touches i a → r.contains a
  ordered : ∀ i j r s, i < j → v.span? i = some r → v.span? j = some s → r.hi ≤ s.lo
  outside : ∀ i, depth ≤ i → v.span? i = none

def StageContract : Prop := ∀ v m align, Profile v m align → Contract v m.extent align

end Warpdrive.SmemStages
