import Warpdrive.TmaPayload

/-! Launch contract for the *plain* `_TmaToyAll(SingleCta())` kernel. The static
box is a semantic schema, not a decoder for the driver's 128-byte object. -/
namespace Warpdrive.TmaLaunch
open TmaPayload

abbrev Dim3 := Nat × Nat × Nat

/-- Tiled BF16 bit-copy schema, PTX coordinate order (column, row). No swizzle,
interleaving, sub-byte packing or dtype conversion. `rowBytes` is in bytes. -/
structure Bf16TileMap where
  base : Nat
  dims : Nat × Nat
  rowBytes : Nat
  box : Nat × Nat
  traversal : Nat × Nat
  deriving DecidableEq

def schema (base rows : Nat) : Bf16TileMap := ⟨base, (64, rows), 128, (64, 64), (1, 1)⟩

structure Launch where
  grid : Dim3
  block : Dim3
  cluster : Dim3
  n : Nat
  tiles : Nat
  rows : Nat
  smemBase : Nat
  smemBytes : Nat
  srcBase : Nat
  srcBytes : Nat
  outBase : Nat
  outBytes : Nat
  map : Bf16TileMap

/-- A sufficient, not maximal, domain for the signed shape and loop arithmetic.
Global ranges denote distinct live allocations; `smemBase` is a CTA address. -/
structure Launch.Valid (l : Launch) : Prop where
  grid : l.grid = (1, 1, 1)
  block : l.block = (64, 1, 1)
  cluster : l.cluster = (1, 1, 1)
  count : l.n < 2^31
  divisor : 0 < l.tiles
  shape : l.rows = 64 * l.tiles
  rowsFit : l.rows < 2^31
  descriptor : l.map = schema l.srcBase l.rows
  smemAlign : l.smemBase % 1024 = 0
  smemCapacity : 16512 ≤ l.smemBytes
  smemLimit : l.smemBase + l.smemBytes ≤ 2^32
  srcAlign : l.srcBase % 16 = 0
  srcCapacity : 128 * l.rows ≤ l.srcBytes
  srcLimit : l.srcBase + l.srcBytes ≤ 2^64
  outAlign : l.outBase % 4 = 0
  outCapacity : 4 * l.n ≤ l.outBytes
  outLimit : l.outBase + l.outBytes ≤ 2^64
  separate : l.srcBase + l.srcBytes ≤ l.outBase ∨ l.outBase + l.outBytes ≤ l.srcBase

/-- `denotes` is the external driver/ABI interpretation of parameter zero. No
instance is supplied by PTX decoding or by the concrete metadata example. -/
def MapBound (denotes : BitVec 1024 → Bf16TileMap → Prop) (arg : BitVec 1024) (l : Launch) :=
  denotes arg l.map

inductive Object where | full | empty | payload
  deriving DecidableEq

def Object.layout : Object → StageLayout
  | .full => ⟨0, 8, 8⟩ | .empty => ⟨16, 8, 8⟩ | .payload => ⟨128, 8192, 8192⟩

theorem nonoverlap {x y : Object} {s t : Fin 2} {c : Nat}
    (hx : x.layout.contains s.val c) (hy : y.layout.contains t.val c) : x = y ∧ s = t := by
  have hs := s.isLt; have ht := t.isLt
  cases x <;> cases y <;> simp_all [Object.layout, StageLayout.contains, Fin.ext_iff] <;> omega

theorem sharedBounds {l : Launch} (v : l.Valid) {x : Object} {s : Fin 2} {c : Nat}
    (h : x.layout.contains s.val c) : c < 16512 ∧ c < l.smemBytes ∧ l.smemBase + c < 2^32 := by
  have := s.isLt; have := v.smemCapacity; have := v.smemLimit
  cases x <;> simp [Object.layout, StageLayout.contains] at h <;> omega

theorem sharedAlignment {l : Launch} (v : l.Valid) (s : Fin 2) :
    (l.smemBase + 8 * s.val) % 8 = 0 ∧ (l.smemBase + 16 + 8 * s.val) % 8 = 0 ∧
    (l.smemBase + 128 + 8192 * s.val) % 128 = 0 := by
  have := v.smemAlign; omega

/-- Physical byte operand: row/column indexing for the unswizzled async fill;
consumer endpoints are the two immediate displacements on `ld.shared.b16`. -/
def physicalStart (a : Access) : Nat := 8192 * (a.tile % 2) + match a.op with
  | .fill e => 128 + 128 * (e.val / 64) + 2 * (e.val % 64)
  | .first => 128 | .last => 8318

theorem physicalFootprint (a : Access) (c : Nat) :
    (physicalStart a ≤ c ∧ c < physicalStart a + 2) ↔
    ∃ p, c = 128 + p ∧ scalar.touches a p := by
  have eq : physicalStart a = 128 + a.offset := by
    obtain ⟨t, op⟩ := a
    cases op <;> simp [physicalStart, Access.offset, Access.element] <;> omega
  rw [eq]; change _ ↔ ∃ p, c = 128 + p ∧ a.offset ≤ p ∧ p < a.offset + 2
  constructor
  · intro h; exact ⟨c - 128, by omega, by omega, by omega⟩
  · rintro ⟨p, rfl, h⟩; omega

theorem accessInStage {a : Access} {c : Nat}
    (h : physicalStart a ≤ c ∧ c < physicalStart a + 2) :
    Object.payload.layout.contains (a.tile % 2) c := by
  obtain ⟨t, op⟩ := a
  cases op <;> simp_all [physicalStart, Object.layout, StageLayout.contains] <;> omega

/-- No holes in either 8192-byte transfer; not just an upper bound on its span. -/
theorem fillCoverage (t c : Nat) : Object.payload.layout.contains (t % 2) c ↔
    ∃ e : Fin 4096, physicalStart ⟨t, .fill e⟩ ≤ c ∧ c < physicalStart ⟨t, .fill e⟩ + 2 := by
  simp only [Object.layout, StageLayout.contains, physicalStart]
  constructor
  · intro h
    let k := (c - (128 + 8192 * (t % 2))) / 2
    refine ⟨⟨k, ?_⟩, ?_, ?_⟩ <;> dsimp [k] <;> omega
  · rintro ⟨⟨k, h⟩, lo, hi⟩; dsimp at *; omega

def rowStart (l : Launch) (i : Nat) := 64 * (i % l.tiles)

/-- Model of the `.s32` remainder and `.b32` left shift feeding the second
coordinate. The first coordinate is immediate zero. -/
def rowRegister (i tiles : Nat) : BitVec 32 :=
  (BitVec.ofNat 32 i).srem (BitVec.ofNat 32 tiles) <<< 6

private theorem positiveWord {x : Nat} (h : x < 2^31) :
    (BitVec.ofNat 32 x).toNat = x ∧ (BitVec.ofNat 32 x).msb = false := by
  have eq : (BitVec.ofNat 32 x).toNat = x := Nat.mod_eq_of_lt (by omega)
  exact ⟨eq, BitVec.msb_eq_false_iff_two_mul_lt.mpr (by rw [eq]; omega)⟩

theorem transferBytes {l : Launch} (v : l.Valid) :
    l.map.box.1 * l.map.box.2 * 2 = 8192 := by simp [v.descriptor, schema]

theorem coordinate {l : Launch} (v : l.Valid) {i : Nat} (hi : i < l.n) :
    (rowRegister i l.tiles).toInt = rowStart l i := by
  have := v.count; have := v.rowsFit; have := v.shape
  obtain ⟨ii, si⟩ := positiveWord (x := i) (by omega)
  obtain ⟨tt, st⟩ := positiveWord (x := l.tiles) (by omega)
  have rem := Nat.mod_lt i v.divisor
  have eq : (rowRegister i l.tiles).toNat = rowStart l i := by
    simp only [rowRegister, BitVec.toNat_shiftLeft, BitVec.srem_eq, si, st, BitVec.toNat_umod,
      ii, tt, Nat.shiftLeft_eq, rowStart]
    omega
  rw [BitVec.toInt_eq_toNat_of_lt, eq]
  rw [eq]; unfold rowStart; omega

def sourceAddress (l : Launch) (i : Nat) (r c : Fin 64) :=
  l.map.base + l.map.rowBytes * (rowStart l i + r.val) + 2 * c.val

theorem sourceBounds {l : Launch} (v : l.Valid) (i : Nat) (r c : Fin 64) :
    c.val < l.map.dims.1 ∧ rowStart l i + r.val < l.map.dims.2 ∧
    (sourceAddress l i 0 0) % 16 = 0 ∧
    l.srcBase ≤ sourceAddress l i r c ∧ sourceAddress l i r c + 2 ≤ l.srcBase + l.srcBytes ∧
    sourceAddress l i r c + 2 ≤ 2^64 := by
  have := v.srcAlign; have := v.srcCapacity; have := v.srcLimit; have := v.shape
  have := Nat.mod_lt i v.divisor; have := r.isLt; have := c.isLt
  simp [sourceAddress, schema, v.descriptor, rowStart]; omega

/-- Single CTA rank zero: `mul.wide.u32 i,4; add.s64 out,offset; st.global.b32`. -/
def resultRegister (l : Launch) (i : Nat) : BitVec 64 :=
  BitVec.ofNat 64 l.outBase + (BitVec.ofNat 32 i).zeroExtend 64 * 4

theorem resultBounds {l : Launch} (v : l.Valid) {i : Nat} (hi : i < l.n) :
    (resultRegister l i).toNat = l.outBase + 4*i ∧
    (l.outBase + 4*i) % 4 = 0 ∧ l.outBase + 4*i + 4 ≤ l.outBase + l.outBytes ∧
    l.outBase + 4*i + 4 ≤ 2^64 := by
  have := v.count; have := v.outAlign; have := v.outCapacity; have := v.outLimit
  simp only [resultRegister, BitVec.toNat_add, BitVec.toNat_mul, BitVec.toNat_ofNat,
    BitVec.toNat_setWidth, show (4 : BitVec 64).toNat = 4 from rfl]; omega

theorem sourceResultApart {l : Launch} (v : l.Valid) (t : Nat) (r c : Fin 64)
    {i : Nat} (hi : i < l.n) :
    sourceAddress l t r c + 2 ≤ (resultRegister l i).toNat ∨
    (resultRegister l i).toNat + 4 ≤ sourceAddress l t r c := by
  obtain ⟨_, _, _, low, high, _⟩ := sourceBounds v t r c
  obtain ⟨eq, _, limit, _⟩ := resultBounds v hi
  rcases v.separate with so | os <;> omega

/-- `test_tma_check_accepts_matching_atoms[single]`: `run_tma_toy` defaults,
14 allocated FP32 results for 7 writes. Bases below are illustrative, not captured. -/
def fixture : Launch where
  grid := (1,1,1); block := (64,1,1); cluster := (1,1,1)
  n := 7; tiles := 3; rows := 192
  smemBase := 0; smemBytes := 16512
  srcBase := 65536; srcBytes := 24576; outBase := 131072; outBytes := 56
  map := schema 65536 192

theorem fixtureValid : fixture.Valid := by constructor <;> decide

/-- One byte short loses the second byte of the last BF16 in stage one. -/
example : ¬ ({ fixture with smemBytes := 16511 } : Launch).Valid := by
  intro h; have := h.smemCapacity; contradiction

/-- A padded row is a different transfer schema even if the whole first tile fits. -/
example : ¬ ({ fixture with map := { fixture.map with rowBytes := 144 } } : Launch).Valid := by
  intro h; have stride := congrArg Bf16TileMap.rowBytes h.descriptor; contradiction

end Warpdrive.TmaLaunch
