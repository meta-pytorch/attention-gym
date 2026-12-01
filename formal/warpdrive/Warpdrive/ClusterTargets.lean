import Std

/-! CTA targeting for PersistentGemm's A/B stage: TMA writes one line per
operand; the MMA leader releases every writer whose line intersects its pair.
This is a model of the unoverridden host rules, not a device memory model. -/
namespace Warpdrive.ClusterTargets

/-- `groupsM = cluster.m / width`, `groupsN = cluster.n`. A group is one MMA,
so its width in hardware CTA ranks is 1 or 2, not `cluster.m`. -/
structure Grid where
  paired : Bool
  groupsM : Nat
  groupsN : Nat

def Grid.width (g : Grid) := if g.paired then 2 else 1
abbrev Grid.groups (g : Grid) := g.groupsM * g.groupsN
def Grid.size (g : Grid) := g.width * g.groups
abbrev Group (g : Grid) := Fin g.groups

inductive Axis where | m | n

/-- `Cluster.line`: a copy never changes `v` (CTA within its MMA group).
Along N it preserves the MMA's M coordinate; along M it preserves N. -/
def Grid.line (g : Grid) (axis : Axis) (p d : Nat) : Bool :=
  p % g.width == d % g.width && match axis with
    | .n => p / g.width % g.groupsM == d / g.width % g.groupsM
    | .m => p / g.width / g.groupsM == d / g.width / g.groupsM

/-- `Cluster.reach` for the A/B stage. An extent-one line is just the
issuing CTA; including it models a local copy without a multicast operand. -/
def Grid.writes (g : Grid) (p d : Nat) := g.line .n p d || g.line .m p d

/-- `_tma_targets`: the consumer at rank `width * c` reads all destinations
in group `c`. All CTAs produce, so every destination is written. The
consumer's signal unit and its set of completing destinations are the same. -/
def Grid.emptyTarget (g : Grid) (c : Group g) (p : Nat) : Bool :=
  (List.range g.size).any fun d => g.writes p d && d / g.width == c.val

/-- `_masks`: add `1 << rank` once per selected rank, in rank order. -/
def mask (select : Nat → Bool) : Nat → Nat
  | 0 => 0
  | n+1 => 2^n * (if select n then 1 else 0) + mask select n

private theorem mask_lt (select : Nat → Bool) (n : Nat) : mask select n < 2^n := by
  induction n with
  | zero => simp [mask]
  | succ n ih =>
    rw [mask, Nat.pow_succ]
    split <;> simp <;> omega

private theorem mask_bit (select : Nat → Bool) (n p : Nat) :
    (mask select n).testBit p = true ↔ p < n ∧ select p = true := by
  induction n with
  | zero => simp [mask]
  | succ n ih =>
    rw [mask, Nat.testBit_two_pow_mul_add _ (mask_lt select n)]
    by_cases before : p < n
    · rw [if_pos before, ih]
      simp [before, Nat.lt_succ_of_lt before]
    · rw [if_neg before]
      by_cases eq : p = n
      · subst p; cases bit : select n <;> simp [bit]
      · have hi : ¬ p < n + 1 := by omega
        have diff : p - n ≠ 0 := by omega
        cases select n <;> simp [hi, Nat.testBit_one_eq_true_iff_self_eq_zero, diff]

/-- The operand's actual *recipient set* (including self), normalized to a
mask even when the device API uses `None` for a non-multicast copy. -/
def Grid.copyMask (g : Grid) (axis : Axis) (p : Nat) := mask (g.line axis p) g.size

theorem copyMask_bit (g : Grid) (axis : Axis) (p d : Nat) :
    (g.copyMask axis p).testBit d = true ↔ d < g.size ∧ p % g.width = d % g.width ∧
      match axis with
      | .n => p / g.width % g.groupsM = d / g.width % g.groupsM
      | .m => p / g.width / g.groupsM = d / g.width / g.groupsM := by
  cases axis <;> simp [Grid.copyMask, mask_bit, Grid.line]

def Grid.emptyMask (g : Grid) (c : Group g) := mask (g.emptyTarget c) g.size

private theorem width_pos (g : Grid) : 0 < g.width := by
  unfold Grid.width; split <;> decide

/-- Eliminate the write/read-set intersection from the channel rule. In the
reverse direction the witness is the destination in `c` with *the writer's*
`v`, not necessarily the leader that issues the consumer's commit. -/
theorem emptyTarget_iff (g : Grid) (c : Group g) (p : Nat) :
    g.emptyTarget c p = true ↔
      p / g.width % g.groupsM = c.val % g.groupsM ∨
      p / g.width / g.groupsM = c.val / g.groupsM := by
  simp only [Grid.emptyTarget, List.any_eq_true, List.mem_range, Bool.and_eq_true,
    beq_iff_eq, Grid.writes, Bool.or_eq_true, Grid.line]
  constructor
  · rintro ⟨d, _, h, group⟩
    rcases h with h | h
    · exact Or.inl (group ▸ h.2)
    · exact Or.inr (group ▸ h.2)
  · intro h
    let v := p % g.width
    have hv : v < g.width := Nat.mod_lt _ (width_pos g)
    let d := g.width * c.val + v
    have sameV : d % g.width = v := by simp [d, Nat.mod_eq_of_lt hv]
    have sameGroup : d / g.width = c.val := by
      simp [d, Nat.mul_add_div (width_pos g), Nat.div_eq_of_lt hv]
    have bound : d < g.size := calc
      d < g.width * (c.val + 1) := by simp [d, Nat.mul_succ, hv]
      _ ≤ g.size := Nat.mul_le_mul_left _ c.isLt
    refine ⟨d, bound, ?_, sameGroup⟩
    rw [sameGroup, sameV]
    exact h.elim (fun m => Or.inl ⟨rfl, m⟩) (fun n => Or.inr ⟨rfl, n⟩)

/-- Exact bit contract: an EMPTY commit reaches *both* CTAs in each sharing
pair, and no CTA in a diagonally opposite pair or beyond the cluster. -/
theorem emptyMask_bit (g : Grid) (c : Group g) (p : Nat) :
    (g.emptyMask c).testBit p = true ↔ p < g.size ∧
      (p / g.width % g.groupsM = c.val % g.groupsM ∨
       p / g.width / g.groupsM = c.val / g.groupsM) := by
  rw [Grid.emptyMask, mask_bit, emptyTarget_iff]

/-- `CtaPair()`: no A or B line crosses CTAs, yet the leader commit must
reach the peer producer as well as itself. -/
theorem ctaPair : let g := Grid.mk true 1 1
    g.copyMask .n 1 = 0b10 ∧ g.copyMask .m 1 = 0b10 ∧ g.emptyMask 0 = 0b11 := by decide

/-- `Cluster(4, 2, pair=True)` has a 2×2 grid of MMA groups. Returning
only to the CTAs on either copy line would miss the other `v` in each pair. -/
theorem pairedCross : let g := Grid.mk true 2 2
    g.emptyMask 0 = 0b00111111 ∧ g.emptyMask 1 = 0b11001111 ∧
    g.emptyMask 2 = 0b11110011 ∧ g.emptyMask 3 = 0b11111100 := by decide

/-- Wrong A axis at rank 1: both masks have two recipients. The mutated
copy reaches rank 3 instead of the required same-M, same-`v` rank 5. -/
theorem wrongAxis : let g := Grid.mk true 2 2
    g.copyMask .n 1 = 0b00100010 ∧ g.copyMask .m 1 = 0b00001010 ∧
    (g.copyMask .n 1).testBit 5 = true ∧ (g.copyMask .m 1).testBit 5 = false := by decide

/-- Misindex the EMPTY mask table by swapping the entries for leader ranks
2 and 6. Each CTA still counts three distinct commits. Rank 1 now gets one
from the diagonal leader 6 in place of the reader at rank 2. -/
theorem balancedWrongReturn : let g := Grid.mk true 2 2
    let right := g.emptyMask
    let wrong := fun (c : Group g) => right (if c = 1 then 3 else if c = 3 then 1 else c)
    let count := fun (table : Group g → Nat) (p : Nat) =>
      ((List.finRange g.groups).filter fun c => (table c).testBit p).length
    (∀ p : Fin g.size, count right p = 3 ∧ count wrong p = 3) ∧
    (right 1).testBit 1 = true ∧ (wrong 1).testBit 1 = false ∧
    (right 3).testBit 1 = false ∧ (wrong 3).testBit 1 = true := by decide

end Warpdrive.ClusterTargets
