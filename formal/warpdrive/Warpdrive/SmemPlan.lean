import Warpdrive.Storage

/-! Spatial certificates for the static, nonnegative affine fragment of `storage.py`.
Root addresses are inputs in **one CTA byte-address space**; neither a plan's name nor
its declaration order is a physical address. Unsupported layouts produce no certificate.
`View.touches` describes a declared tensor element, not a TMA/MMA instruction. -/

namespace Warpdrive.SmemPlan

/-- Only the element width matters for a spatial claim (e.g. FP32 and Int32 both use b32).
Sub-byte and special packed types are not admitted. -/
inductive DType | b8 | b16 | b32 | b64 | b128 deriving Repr, DecidableEq

def DType.bytes : DType → Nat
  | .b8 => 1 | .b16 => 2 | .b32 => 4 | .b64 => 8 | .b128 => 16

structure Mode where
  extent : Nat
  stride : Nat  -- elements
  deriving Repr, DecidableEq

/-- A hierarchical CuTe mode is supplied in `cute.flatten` leaf order. The ordinal is
colexicographic; its physical element offset is the stride inner product, not its ordinal. -/
inductive Coord : List Mode → Nat → Nat → Prop where
  | nil : Coord [] 0 0
  | cons {m : Mode} (hi : i < m.extent) (tail : Coord ms j off) :
      Coord (m :: ms) (i + m.extent * j) (i * m.stride + off)

def maxOffset : List Mode → Nat
  | [] => 0
  | m :: ms => (m.extent - 1) * m.stride + maxOffset ms

theorem Coord.bound (h : Coord ms j off) : off ≤ maxOffset ms := by
  induction h with
  | nil => exact Nat.le_refl _
  | @cons i ms j off m hi _ ih =>
    exact Nat.add_le_add (Nat.mul_le_mul_right _ (show i ≤ m.extent - 1 by omega)) ih

inductive Swizzle | plain | sw343 | unsupported deriving Repr, DecidableEq

/-- CuTe position-dependent pointer swizzle S<3,4,3>: XOR byte-address bits 7:9
into bits 4:6. This acts on the dereferenced element pointer, BEFORE adding its byte lane. -/
def swizzleBytePtr (x : Nat) := x ^^^ ((x >>> 3) &&& 112)

theorem sw343_block (x : Nat) : swizzleBytePtr x / 128 = x / 128 := by
  change (x ^^^ ((x >>> 3) &&& 112)) / 2^7 = x / 2^7
  rw [Nat.xor_div_two_pow, Nat.div_eq_of_lt (show (x >>> 3 &&& 112) < 2^7 by
    exact Nat.lt_of_le_of_lt Nat.and_le_right (by decide)), Nat.xor_zero]

theorem sw343_low (x : Nat) : swizzleBytePtr x % 16 = x % 16 := by
  change (x ^^^ ((x >>> 3) &&& 112)) % 2^4 = x % 2^4
  rw [Nat.xor_mod_two_pow, Nat.and_mod_two_pow]
  simp

/-- Unknown transforms impose NO address restriction, rather than vacuously touching nothing. -/
def Swizzle.maps : Swizzle → Nat → Nat → Prop
  | .plain, x, y => y = x
  | .sw343, x, y => y = swizzleBytePtr x
  | .unsupported, _, _ => True

structure Layout where
  modes : List (List Mode)  -- one list per top-level mode, joint shape/stride leaves
  swizzle : Swizzle := .plain
  deriving Repr, DecidableEq

/-- Flatten all non-stage modes and drop unit leaves of the designated stage mode,
matching `_stage_stride`. Top-level modes still matter when normalizing `stage_axis`. -/
structure Slice where
  tile : List Mode
  stage : List Mode
  swizzle : Swizzle
  deriving Repr, DecidableEq

def Layout.project? (l : Layout) (axis : Int) : Option Slice := do
  let k := if axis < 0 then axis + l.modes.length else axis
  guard (0 ≤ k)
  let stage ← l.modes[k.toNat]?
  guard (l.modes.all fun m => !m.isEmpty && m.all fun d => d.extent > 0)
  return ⟨(l.modes.eraseIdx k.toNat).flatten, stage.filter (·.extent != 1), l.swizzle⟩

def Slice.bytes (l : Slice) (d : DType) := (maxOffset l.tile + 1 + maxOffset l.stage) * d.bytes

structure Root where
  name : String
  base : Nat  -- measured address, or a parameter with an explicit alignment hypothesis
  bytes : Nat
  align : Nat
  deriving Repr, DecidableEq

structure View where
  root : Root
  dtype : DType
  layout : Slice
  deriving Repr, DecidableEq

/-- A root carries its placement witness. An alias names an already declared buffer in
*this* plan. External Python objects, dynamic layout facts, and nonzero composition offsets
are not encoded as successful local references/static layouts. -/
inductive Binding | owned (base : Nat) | overlaps (parent : String) deriving Repr

structure Decl where
  name : String
  dtype : DType
  align : Nat
  binding : Binding
  layout : Option Layout
  stageAxis : Int := -1
  deriving Repr

abbrev Table := List (String × View)

def resolveOne (table : Table) (d : Decl) : Option View := do
  guard (!d.name.isEmpty && (table.lookup d.name).isNone)
  guard (d.align > 0 && (d.align &&& (d.align - 1)) = 0)
  let l ← d.layout >>= (·.project? d.stageAxis)
  let n := l.bytes d.dtype
  let root ← match d.binding with
    | .owned base => do
        guard (base % d.align = 0 && base % d.dtype.bytes = 0)
        -- Root placements must be consistent with coexisting distinct allocations.
        guard (table.all fun (_, v) =>
          base + n ≤ v.root.base || v.root.base + v.root.bytes ≤ base)
        pure ⟨d.name, base, n, d.align⟩
    | .overlaps parent => do
        let v ← table.lookup parent
        -- Fit and declared alignment are checked against the ROOT, not the immediate parent.
        guard (v.root.align % d.align = 0 && n ≤ v.root.bytes)
        guard (v.root.base % d.dtype.bytes = 0)
        pure v.root
  return ⟨root, d.dtype, l⟩

/-- Every accepted alias inherits the exact root of an earlier local buffer, including
across arbitrary chains. Its first byte is unchanged; its own layout determines its stride. -/
theorem resolveOne_alias_root (alias : d.binding = .overlaps parent)
    (ok : resolveOne table d = some w) : ∃ v, table.lookup parent = some v ∧ w.root = v.root := by
  simp only [resolveOne, alias, bind, Option.bind_eq_some, pure, Pure.pure, Option.some.injEq] at ok
  obtain ⟨_, _, _, _, _, _, v, hit, _, _, _, _, _, rfl, rfl⟩ := ok
  exact ⟨v, hit, rfl⟩

def resolve (ds : List Decl) : Option Table := ds.foldlM (fun table d => do
  let v ← resolveOne table d
  return (d.name, v) :: table) []

structure Span where
  lo : Nat
  hi : Nat
  deriving Repr, DecidableEq

def Span.contains (r : Span) (x : Nat) := r.lo ≤ x ∧ x < r.hi

def View.touches (v : View) (stage addr : Nat) : Prop :=
  ∃ i t s p lane, Coord v.layout.tile i t ∧ Coord v.layout.stage stage s ∧
    v.layout.swizzle.maps (v.root.base + (s+t)*v.dtype.bytes) p ∧
    lane < v.dtype.bytes ∧ addr = p + lane

/-- `storage.allocate` computes `stage_bytes = nbytes - (stages-1)*stage_stride`.
For exactly one non-unit stage leaf, this is the non-stage cosize in bytes, including holes. -/
theorem residual_width (l : Slice) (d : DType) (h : l.stage = [m]) :
    l.bytes d - (m.extent - 1) * (m.stride*d.bytes) = (maxOffset l.tile + 1)*d.bytes := by
  simp [Slice.bytes, h, maxOffset, Nat.add_mul, Nat.mul_assoc]

def Swizzle.admits : Swizzle → Nat → Nat → Nat → DType → Bool
  | .plain, _, _, _, _ => true
  | .sw343, lo, hi, base, dt => lo % 128 = 0 && hi % 128 = 0 && base % dt.bytes = 0
  | .unsupported, _, _, _, _ => false

/-- More conservative than `ResolvedBuffer.stage_span`: check the slot, root capacity
and the effect of the pointer swizzle on the entire interval, not just its outer layout. -/
def View.span? (v : View) (stage : Nat) : Option Span :=
  match v.layout.stage with
  | [m] =>
    let step := m.stride * v.dtype.bytes
    let width := (maxOffset v.layout.tile + 1) * v.dtype.bytes
    let lo := v.root.base + stage * step
    let hi := lo + width
    if stage < m.extent ∧ 0 < width ∧ width ≤ step ∧ hi ≤ v.root.base + v.root.bytes ∧
        v.layout.swizzle.admits lo hi v.root.base v.dtype then some ⟨lo, hi⟩ else none
  | _ => none

private theorem single_stage (hs : Coord [m] j s) : s = j*m.stride ∧ j < m.extent := by
  cases hs with
  | cons hi tail => cases tail; simpa using hi

private theorem mapped_bounds (dt : DType) (sw : Swizzle) (root off lo hi p lane : Nat)
    (mapped : sw.maps (root + off*dt.bytes) p) (hb : lane < dt.bytes)
    (low : lo ≤ root + off*dt.bytes) (high : root + off*dt.bytes + dt.bytes ≤ hi)
    (ok : sw.admits lo hi root dt = true) : lo ≤ p + lane ∧ p + lane < hi := by
  cases sw with
  | plain => change p = _ at mapped; omega
  | unsupported => contradiction
  | sw343 =>
    change p = _ at mapped
    subst p
    simp [Swizzle.admits] at ok
    have block := sw343_block (root + off*dt.bytes)
    have bits := sw343_low (root + off*dt.bytes)
    cases dt <;> simp only [DType.bytes] at * <;> omega

/-- Success excludes every actual *modeled element byte* outside the returned interval.
Quantified over all layouts, roots, dtypes, slots, logical coordinates and byte lanes. -/
theorem View.span_sound (v : View) (ok : v.span? j = some r) (hc : v.touches j a) :
    r.contains a ∧ v.root.base ≤ a ∧ a < v.root.base + v.root.bytes := by
  obtain ⟨i, t, s, p, lane, ht, hs, hm, hb, rfl⟩ := hc
  unfold span? at ok
  split at ok <;> try contradiction
  rename_i m hstage
  rw [hstage] at hs
  rw [(single_stage hs).1] at hm
  dsimp only at ok
  split at ok <;> try contradiction
  rename_i checks
  cases ok
  have bound := Nat.mul_le_mul_right v.dtype.bytes ht.bound
  let lo := v.root.base + j*(m.stride*v.dtype.bytes)
  let hi := lo + (maxOffset v.layout.tile + 1)*v.dtype.bytes
  have low : lo ≤ v.root.base + (j*m.stride + t)*v.dtype.bytes := by
    dsimp [lo]; rw [Nat.add_mul, Nat.mul_assoc]; omega
  have high : v.root.base + (j*m.stride + t)*v.dtype.bytes + v.dtype.bytes ≤ hi := by
    dsimp [hi, lo]; simp only [Nat.add_mul, Nat.mul_assoc, Nat.one_mul]; omega
  have b := mapped_bounds v.dtype v.layout.swizzle v.root.base (j*m.stride+t) lo hi p lane
    hm hb low high checks.2.2.2.2
  exact ⟨b, Nat.le_trans (Nat.le_add_right ..) b.1, Nat.lt_of_lt_of_le b.2 checks.2.2.2.1⟩

/-- `true` certifies separation in a COMMON numeric address space. `false` means
unknown/not separated; intersecting bounding intervals alone are not a collision witness. -/
def separate (a : View) (i : Nat) (b : View) (j : Nat) : Bool :=
  match a.span? i, b.span? j with
  | some x, some y => x.hi ≤ y.lo || y.hi ≤ x.lo
  | _, _ => false

theorem separate_sound (h : separate a i b j = true)
    (ha : a.touches i x) (hb : b.touches j x) : False := by
  unfold separate at h
  split at h <;> try contradiction
  rename_i p q hp hq
  have := (a.span_sound hp ha).1
  have := (b.span_sound hq hb).1
  simp only [Span.contains] at *
  simp at h; omega

/-- Import a spatial result into `Warpdrive.compose`. The caller still owes coverage of
actual effects; resolving a declaration does not establish those two premises. -/
theorem separation_of_views {E C P : Type} {mem : Memory E C P} {order : Order P}
    {left right : E → Prop} (addr : C → Nat) (ok : separate a i b j = true)
    (lc : ∀ e c, left e → mem.touches e c → a.touches i (addr c))
    (rc : ∀ e c, right e → mem.touches e c → b.touches j (addr c)) :
    Separation (m := mem) (o := order) left right :=
  .disjoint fun e f c he hf ec fc => separate_sound ok (lc e c he ec) (rc f c hf fc)

/-- The spatial part of sharing a ring: no pair of DISTINCT stages shares any byte.
Unlike assuming the stage layouts coincide, this also accepts differently padded views
if their checked intervals suffice. This says nothing about same-stage reuse. -/
def otherStagesSeparate (a b : View) : Bool :=
  match a.layout.stage, b.layout.stage with
  | [m], [n] => decide (1 < m.extent ∧ m.extent = n.extent ∧
      ∀ i j : Fin m.extent, i ≠ j → separate a i b j = true)
  | _, _ => false

theorem otherStagesSeparate_sound (ok : otherStagesSeparate a b = true) (hne : i ≠ j)
    (ha : a.touches i x) (hb : b.touches j x) : False := by
  unfold otherStagesSeparate at ok
  split at ok <;> try contradiction
  rename_i m n hm hn
  have checks := of_decide_eq_true ok
  have valid {v : View} {leaf : Mode} {slot addr : Nat} (eqn : v.layout.stage = [leaf])
      (touch : v.touches slot addr) : slot < leaf.extent := by
    obtain ⟨_, _, _, _, _, _, hs, _⟩ := touch
    rw [eqn] at hs
    exact (single_stage hs).2
  have hi := valid hm ha
  have hj := checks.2.1 ▸ valid hn hb
  exact separate_sound (checks.2.2 ⟨i, hi⟩ ⟨j, hj⟩ (fun e => hne (congrArg Fin.val e))) ha hb

namespace FA4

/-- `FlashAttentionForward()` (single CTA, tile_n = head_dim = 128). Each inner list
is ONE top-level mode of the observed `layout.outer`; all four have S<3,4,3> o 0. -/
def oLayout : Layout := ⟨[[⟨8,64⟩, ⟨16,512⟩], [⟨64,1⟩, ⟨2,8192⟩], [⟨1,0⟩, ⟨2,16384⟩]], .sw343⟩

def qkLayout (stages : Nat) : Layout :=
  ⟨[[⟨128,64⟩, ⟨16,1⟩], [⟨1,0⟩], [⟨4,16⟩, ⟨2,8192⟩], [⟨stages,16384⟩]], .sw343⟩

def vLayout : Layout := ⟨[[⟨64,1⟩, ⟨2,8192⟩, ⟨16,64⟩], [⟨1,0⟩], [⟨8,1024⟩], [⟨3,16384⟩]], .sw343⟩

def plan (oBase qBase kBase : Nat) : List Decl := [
  ⟨"O", .b16, 1024, .owned oBase, oLayout, -1⟩,
  ⟨"Q", .b16, 1024, .owned qBase, qkLayout 2, -1⟩,
  ⟨"K", .b16, 1024, .owned kBase, qkLayout 3, -1⟩,
  ⟨"V", .b16, 1024, .overlaps "K", vLayout, -1⟩]

def k (base : Nat) : View :=
  ⟨⟨"K", base, 98304, 1024⟩, .b16, ((qkLayout 3).project? (-1)).get (by decide)⟩

def v (base : Nat) : View :=
  ⟨(k base).root, .b16, (vLayout.project? (-1)).get (by decide)⟩

/-- One admissible placement for the entire declared plan, NOT offsets in compiled PTX.
The stage theorem below does not require this particular placement. -/
example : (resolve (plan 0 65536 131072) >>= (·.lookup "K")) = some (k 131072) ∧
    (resolve (plan 0 65536 131072) >>= (·.lookup "V")) = some (v 131072) := by decide

def interval (base stage : Nat) : Span :=
  ⟨base + stage * 32768, base + stage * 32768 + 32768⟩

theorem kv_spans (aligned : base % 1024 = 0) (i : Fin 3) :
    (k base).span? i = some (interval base i) ∧ (v base).span? i = some (interval base i) := by
  have inRange := i.isLt
  have ok : i.val < 3 ∧ 0 < 32768 ∧ 32768 ≤ 32768 ∧
      base + i.val * 32768 + 32768 ≤ base + 98304 ∧ Swizzle.sw343.admits
        (base + i.val * 32768) (base + i.val * 32768 + 32768) base .b16 = true := by
    simp only [Swizzle.admits, DType.bytes, Bool.and_eq_true, decide_eq_true_eq]; omega
  have cert (x : View) (stage : x.layout.stage = [⟨3,16384⟩]) (tile : maxOffset x.layout.tile = 16383)
      (sz : x.dtype = .b16) (sw : x.layout.swizzle = .sw343) (rt : x.root = (k base).root) :
      x.span? i = some (interval base i) := by
    simp only [View.span?, stage, tile, sz, sw, rt, DType.bytes, k]
    exact if_pos ok
  exact ⟨cert _ rfl rfl rfl rfl rfl, cert _ rfl rfl rfl rfl rfl⟩

/-- Every modeled K element byte at slot i is disjoint from every modeled V element
byte at another slot, for ANY suitably aligned K allocation, not only base zero. -/
theorem kv_different_stages (aligned : base % 1024 = 0) (i j : Fin 3) (hne : i ≠ j)
    (hk : (k base).touches i addr) (hv : (v base).touches j addr) : False := by
  apply separate_sound (a := k base) (b := v base) (i := i) (j := j) _ hk hv
  unfold separate
  rw [(kv_spans aligned i).1, (kv_spans aligned j).2]
  have : i.val ≠ j.val := fun e => hne (Fin.ext e)
  simp [interval]; omega

/-- Replace V alone by a legal smaller view of the SAME root. Its stages are internally
disjoint but its slot 1 lies inside K's slot 0. No interval-only false positive: the
specific scalar coordinate of K with final non-stage leaf 1 and Vhalf's first element
both touch byte 16384 at this base. -/
def halfLayout : Layout := ⟨[[⟨8192,1⟩], [⟨3,8192⟩]], .plain⟩

def half : View := ⟨(k 0).root, .b16, (halfLayout.project? (-1)).get (by decide)⟩

example : (resolve [⟨"K", .b16, 1024, .owned 0, qkLayout 3, -1⟩,
    ⟨"Vhalf", .b16, 1024, .overlaps "K", halfLayout, -1⟩] >>= (·.lookup "Vhalf")) = some half := by
  decide

example : otherStagesSeparate (k 0) (v 0) = true ∧ otherStagesSeparate (k 0) half = false := by
  decide

theorem cross_stage_collision : (k 0).touches 0 16384 ∧ half.touches 1 16384 ∧
    separate (k 0) 0 half 1 = false := by
  have zero (m : Mode) (h : 0 < m.extent) {ms j off} (hc : Coord ms j off) :
      Coord (m :: ms) (m.extent * j) off := by simpa using Coord.cons h hc
  have one (m : Mode) (h : 1 < m.extent) : Coord [m] 1 m.stride := by
    simpa using Coord.cons h Coord.nil
  constructor
  · refine ⟨8192, 8192, 0, 16384, 0, ?_, ?_, rfl, by decide, rfl⟩
    · exact zero _ (by decide) (zero _ (by decide) (zero _ (by decide)
        (zero _ (by decide) (one _ (by decide)))))
    · exact zero _ (by decide) Coord.nil
  constructor
  · exact ⟨0, 0, 8192, 16384, 0, zero _ (by decide) Coord.nil, one _ (by decide), rfl, by decide, rfl⟩
  · decide

end FA4

namespace Controls

example : swizzleBytePtr 128 = 144 ∧ swizzleBytePtr 1024 = 1024 := by decide

/-- Nested aliases may widen or strengthen alignment relative to the immediate parent:
Python checks both against the original root, unlike `TmemPlan` sub-slicing. -/
def dense (n : Nat) : Layout := ⟨[[⟨n,1⟩], [⟨3,n⟩]], .plain⟩

def three : List Decl := [⟨"A", .b16, 128, .owned 128, dense 32, -1⟩,
  ⟨"B", .b8, 8, .overlaps "A", dense 8, -1⟩,
  ⟨"C", .b32, 64, .overlaps "B", dense 16, -1⟩]

example : ((resolve three >>= (·.lookup "C")).map (fun x => (x.root, x.span? 2))) =
    some (⟨"A",128,192,128⟩, some ⟨256,320⟩) := by decide

example : resolve (three ++ [⟨"D", .b32, 256, .overlaps "C", dense 16, -1⟩]) = none ∧
    resolve (three ++ [⟨"D", .b32, 64, .overlaps "C", dense 17, -1⟩]) = none ∧
    resolve [⟨"D", .b32, 64, .overlaps "C", dense 16, -1⟩] = none := by decide

/-- Root names from independent plans do not establish separation. Actual coordinates
must share an address space; even differently named roots can have identical bases. -/
example : let other := resolve [⟨"A2", .b32, 64, .owned 128, dense 16, -1⟩]
    let other' := resolve [⟨"A2", .b32, 64, .owned 320, dense 16, -1⟩]
    let compare := fun t => do
      let x ← resolve three >>= (·.lookup "C")
      let y ← t >>= (fun (rows : Table) => rows.lookup "A2")
      pure (separate x 2 y 2)
    compare other = some false ∧ compare other' = some true := by decide

/-- Dynamic facts, ambiguous/interleaved stage stride, unavailable swizzle semantics,
a swizzled span cutting a 128-byte block, and out-of-range stage are never a proof. -/
example : let ask := fun (l : Option Layout) (j : Nat) => do
      let t ← resolve [⟨"x", .b16, 128, .owned 0, l, -1⟩]
      let x ← t.lookup "x"
      x.span? j
    ask none 0 = none ∧ ask (some ⟨[[⟨4,1⟩], [⟨2,4⟩, ⟨2,8⟩]], .plain⟩) 0 = none ∧
      ask (some ⟨[[⟨4,2⟩], [⟨2,1⟩]], .plain⟩) 0 = none ∧
      ask (some {dense 64 with swizzle := .unsupported}) 0 = none ∧
      ask (some {dense 32 with swizzle := .sw343}) 0 = none ∧
      ask (some (dense 64)) 3 = none := by decide

end Controls
end Warpdrive.SmemPlan
