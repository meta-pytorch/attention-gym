import Warpdrive.SmemPlan

/-! Physical byte bounds for the default GEMM's K-major SW128 descriptors only.
The ISA-to-layout interpretation and host tensor map are separate premises; a transaction
on every possible byte is neither required nor claimed. Addresses here are *absolute* CTA
shared addresses; a TMA destination includes the relocated dynamic-shared root. -/
namespace Warpdrive.MmaBytes

/-- Encoded start field of a shared-memory matrix descriptor, in units of 16 bytes. -/
def start (descriptor : Nat) : Nat := descriptor % 16384 * 16

/-- Each K16 BF16 slice takes two 16-byte chunks per 128-byte K-major row.
Swizzling acts on the address in shared memory, not on the source tensor's global index. -/
def MayRead (rows descriptor byte : Nat) : Prop :=
  ∃ row chunk lane : Nat, row < rows ∧ chunk < 2 ∧ lane < 16 ∧
    byte = SmemPlan.swizzleBytePtr (start descriptor + 128*row + 16*chunk) + lane

/-- Confinement without enumerating bytes. The real descriptor start, not a nominal
slot number, must put this slice in the TMA box. A 16-byte chunk cannot escape its
swizzled 128-byte row, including its last byte. -/
theorem inFill {rows descriptor byte base slice : Nat} (aligned : base % 128 = 0)
    (selected : start descriptor = base + 32 * slice) (valid : slice < 4)
    (reads : MayRead rows descriptor byte) : base ≤ byte ∧ byte < base + 128 * rows := by
  obtain ⟨r, c, l, hr, hc, hl, rfl⟩ := reads
  rw [selected]
  have block := SmemPlan.sw343_block (base + 32 * slice + 128*r + 16*c)
  have low := SmemPlan.sw343_low (base + 32 * slice + 128*r + 16*c)
  omega

/-- Half-open TMA boxes that do not overlap cannot both contain this read. -/
theorem notOther {rows descriptor byte base slice other size : Nat} (aligned : base % 128 = 0)
    (selected : start descriptor = base + 32 * slice) (valid : slice < 4)
    (apart : other + size ≤ base ∨ base + 128*rows ≤ other) (reads : MayRead rows descriptor byte) :
    ¬ (other ≤ byte ∧ byte < other + size) := by
  have hit := inFill aligned selected valid reads
  omega

/-- One operand of one dynamic MMA paired with the selected TMA destination. Both
numeric addresses come from the capture and launch; A and B have different sizes. -/
structure Binding where
  descriptor : Nat
  instruction : Nat
  rows : Nat
  fillBase : Nat
  slice : Nat
  deriving Repr, DecidableEq

/-- The start is the only varying field of either matrix descriptor in this profile.
The instruction word is the observed BF16 × BF16 → FP32, K-major, 128×256×16 case. -/
def Binding.check (b : Binding) : Bool := decide
    (b.fillBase % 128 = 0 ∧ start b.descriptor = b.fillBase + 32*b.slice ∧ b.slice < 4 ∧
     b.descriptor / 16384 = 0x4000404000010000 / 16384 ∧ b.instruction = 0x08400490 ∧
     (b.rows = 128 ∨ b.rows = 256))

theorem boundReads {xs : List Binding} (checked : xs.all Binding.check = true)
    {b : Binding} (seen : b ∈ xs) {byte : Nat} (hit : MayRead b.rows b.descriptor byte) :
    b.fillBase ≤ byte ∧ byte < b.fillBase + 128*b.rows := by
  have ok := (List.all_eq_true.mp checked) b seen
  simp only [Binding.check, decide_eq_true_eq] at ok
  exact inFill ok.1 ok.2.1 ok.2.2.1 hit

end Warpdrive.MmaBytes
