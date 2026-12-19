import Warpdrive.SmemStages.Proof

namespace Warpdrive.SmemStages.Controls
open SmemPlan

/-- Three FP32 tiles with 128-byte payloads. The last stage has no trailing padding. -/
private def tiles (pitch : Nat) : View :=
  ⟨⟨"X", 128, 640, 128⟩, .b32, ⟨[⟨32,1⟩], [⟨3,pitch⟩], .plain⟩⟩

theorem padded : Profile (tiles 64) ⟨3,64⟩ 128 ∧
    (tiles 64).span? 2 = some ⟨640,768⟩ ∧ (tiles 64).span? 3 = none := by
  exact ⟨by constructor <;> first | trivial | decide, rfl, rfl⟩

/-- Requiring adjacent spans to abut would reject the valid padded layout. -/
theorem notContiguous :
    ¬ (∀ i r s, (tiles 64).span? i = some r → (tiles 64).span? (i+1) = some s → r.hi = s.lo) := by
  intro h
  exact absurd (h 0 ⟨128,256⟩ ⟨384,512⟩ rfl rfl) (by decide)

/-- Using the allocation's alignment alone misses the middle stage. -/
theorem baseOnly : (tiles 48).root.base % 128 = 0 ∧ (tiles 48).span? 1 = some ⟨320,448⟩ ∧
    ¬ Contract (tiles 48) 3 128 := by
  refine ⟨rfl, rfl, fun c => ?_⟩
  obtain ⟨r, hr, aligned, _⟩ := c.spans 1 (by decide)
  have : r = ⟨320,448⟩ := Option.some.inj hr.symm
  subst r
  exact absurd aligned (by decide)

/-- Checking only the first two stages would accept a root short by one byte. -/
theorem shortRoot : let v := { tiles 64 with root := { (tiles 64).root with bytes := 639 } }
    v.span? 1 = some ⟨384,512⟩ ∧ v.span? 2 = none ∧ ¬ Contract v 3 128 := by
  refine ⟨rfl, rfl, fun c => ?_⟩
  obtain ⟨_, hr, _⟩ := c.spans 2 (by decide)
  contradiction

/-- Using the byte stride divided by four twice makes byte 192 shared. -/
theorem shortPitch : (tiles 16).touches 0 192 ∧ (tiles 16).touches 1 192 ∧
    (tiles 16).span? 0 = none := by
  exact ⟨⟨16,16,0,192,0, .cons (by decide) .nil, .cons (by decide) .nil, rfl, by decide, rfl⟩,
    ⟨0,0,16,192,0, .cons (by decide) .nil, .cons (by decide) .nil, rfl, by decide, rfl⟩, rfl⟩

private def sw128 : View :=
  ⟨⟨"S",128,256,128⟩, .b8, ⟨[⟨128,1⟩], [⟨2,128⟩], .sw343⟩⟩

theorem wholeBlocks : Profile sw128 ⟨2,128⟩ 128 ∧ Contract sw128 2 128 := by
  have h : Profile sw128 ⟨2,128⟩ 128 := by
    constructor <;> first | decide | exact ⟨by decide, by decide, by decide⟩
  exact ⟨h, stageContract _ _ _ h⟩

/-- Dropping the whole-block rule would certify the plain interval [128,144),
but SW128 moves the first element pointer to byte 144. -/
theorem partialBlock :
    let v : View := ⟨⟨"S",128,128,128⟩, .b8, ⟨[⟨16,1⟩], [⟨8,16⟩], .sw343⟩⟩
    v.span? 0 = none ∧ v.touches 0 144 ∧ ¬ (Span.mk 128 144).contains 144 := by
  exact ⟨rfl, ⟨0,0,0,144,0, .cons (by decide) .nil, .cons (by decide) .nil, rfl, by decide, rfl⟩,
    fun h => Nat.lt_irrefl _ h.2⟩

end Warpdrive.SmemStages.Controls
