import Warpdrive.Storage

/-! Source-level payload model of \_TmaToyAll in plain SingleCta mode
(test/warpdrive/test_warpdrive_hardening.py). Not an extraction from PTX. -/
namespace Warpdrive.TmaToy

inductive Op where | fill | first | last
  deriving DecidableEq

structure Effect where
  tile : Nat
  op : Op

/-- 64 × 64 BF16 values, contiguous within each of two stages. -/
def layout : StageLayout := ⟨0, 8192, 8192⟩

def slot (e : Effect) := e.tile % 2

def leaseIdx (e : Effect) := 2 * (e.tile / 2) + (if e.op = .fill then 0 else 1)

/-- Offsets relative to the shared tile allocation (not the barrier array). -/
def memory {P : Type} (point : Effect → P) : Memory Effect Nat P where
  point := point
  writes e := e.op = .fill
  touches e byte := let start := 8192 * slot e
    match e.op with
    | .fill => start ≤ byte ∧ byte < start + 8192
    | .first => start ≤ byte ∧ byte < start + 2
    | .last => start + 8190 ≤ byte ∧ byte < start + 8192

private theorem contained {P} {point : Effect → P} (e : Effect) (b : Nat)
    (h : (memory point).touches e b) : layout.contains (slot e) b := by
  cases e with | mk t op =>
    cases op <;> simp [memory, layout, slot, StageLayout.contains, Nat.mul_comm] at * <;> omega

private theorem leaseOK {P} (point : Effect → P) (tiles stage idx : Nat) :
    Lease (memory point) (fun e => (e.tile < tiles ∧ slot e = stage) ∧ leaseIdx e = idx) := by
  by_cases even : idx % 2 = 0
  · right
    rintro ⟨a, ak⟩ ⟨b, bk⟩ _ ⟨⟨_, sa⟩, ea⟩ ⟨⟨_, sb⟩, eb⟩ _ _
    cases ak <;> cases bk <;> simp_all [slot, leaseIdx] <;> omega
  · left
    rintro ⟨a, ak⟩ ⟨_, ea⟩
    cases ak <;> simp_all [leaseIdx, memory] <;> omega

/-- What this kernel can inherit once the primitive supplies (sound!) stage
handoffs. No pair enumeration, special case for ring wrap, or per-kernel proof
of barrier ordering. Only shared payload effects are represented here. -/
theorem payloadSafe {P} (o : Order P) (point : Effect → P) (tiles : Nat)
    (edges : ∀ s : Fin 2, Handoffs (memory point) o (fun e => e.tile < tiles ∧ slot e = s.val))
    (matchEpoch : ∀ s e, (edges s).epoch e = leaseIdx e) :
    RaceFree (memory point) o (fun e => e.tile < tiles) := by
  have localSafe (s : Fin 2) : RaceFree (memory point) o (fun e => e.tile < tiles ∧ slot e = s.val) := by
    apply Slot.raceFree
    refine { toHandoffs := edges s, lease := ?_ }
    simpa only [matchEpoch] using leaseOK point tiles s.val
  have sep := layout.separate (m := memory point) (o := o) id (i := 0) (j := 1)
    (left := fun e => e.tile < tiles ∧ slot e = 0) (right := fun e => e.tile < tiles ∧ slot e = 1)
    (by decide) (by decide)
    (fun e c h t => h.2 ▸ contained e c t) (fun e c h t => h.2 ▸ contained e c t)
  have combined := compose (localSafe 0) (localSafe 1) sep
  have side (e : Effect) (h : e.tile < tiles) :
      (e.tile < tiles ∧ slot e = 0) ∨ (e.tile < tiles ∧ slot e = 1) := by
    unfold slot; omega
  intro a b ha hb
  exact combined a b (side a ha) (side b hb)

end Warpdrive.TmaToy
