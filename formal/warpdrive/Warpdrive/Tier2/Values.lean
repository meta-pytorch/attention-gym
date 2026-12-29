import Warpdrive.Tier2.Check

/-! # Abstract values are exact -/
namespace Warpdrive.Tier2

/-- What the abstract values assume of the SMEM window. -/
structure Window (l : Launch) (size : Nat) : Prop where
  aligned : l.base % 1024 = 0
  fits : l.base + size ≤ 2 ^ 18

/-- `v` has form `f` with constant `c`. -/
def Form.holds (l : Launch) (size : Nat) (f : Form) (c v : Nat) : Prop :=
  match f with
  | .const => v = c
  | .ptr => v = l.base + c ∧ c < size
  | .dsc => v = l.base / 16 + c ∧ 16 * c < size
  | .wide => v % 2 ^ 14 = l.base / 16 + c ∧ 16 * c < size
  | .oct => v = l.base / 8 + c ∧ 8 * c < size
  | .rank => v % 2 ^ 32 = l.fixed ownRank % 2 ^ 32

def AVal.holds (l : Launch) (size : Nat) : AVal → Nat → Prop
  | .const n, v => Form.const.holds l size n v
  | .ptr c, v => Form.ptr.holds l size c v
  | .dsc c, v => Form.dsc.holds l size c v
  | .wide c, v => Form.wide.holds l size c v
  | .oct c, v => Form.oct.holds l size c v
  | .rank, v => Form.rank.holds l size 0 v
  | .any f cs, v => ∃ c ∈ cs, f.holds l size c v

/-- What is known of a value, if anything, is true. -/
def Knows (l : Launch) (size : Nat) (a : Option AVal) (v : Nat) : Prop := ∀ x, a = some x → x.holds l size v

variable {l : Launch} {size : Nat}

/-- A value is one of those it stands for. -/
theorem AVal.holds_all {a : AVal} {v : Nat} : a.holds l size v ↔ ∃ c ∈ a.all.2, a.all.1.holds l size c v := by
  cases a <;> simp [AVal.holds, Form.holds, AVal.all]

theorem Form.at_holds {f : Form} {c v : Nat} : (f.at c).holds l size v ↔ f.holds l size c v := by cases f <;> exact Iff.rfl

def KnowsAll (l : Launch) (size : Nat) : List (Option AVal) → List Nat → Prop
  | [], [] => True
  | a :: as, v :: vs => Knows l size a v ∧ KnowsAll l size as vs
  | _, _ => False

theorem consts_sound : ∀ {as : List (Option AVal)} {vs ns : List Nat}, KnowsAll l size as vs → consts as = some ns → vs = ns
  | [], [], ns, _, c => by simp [consts] at c; exact c.symm
  | [], _ :: _, _, h, _ | _ :: _, [], _, h, _ => h.elim
  | a :: as, v :: vs, ns, ⟨k, h⟩, c => by
    match a with
    | none | some (.ptr _) | some (.dsc _) | some (.wide _) | some (.oct _) | some .rank | some (.any ..) =>
      simp [consts] at c
    | some (.const n) =>
      simp only [consts, Option.map_eq_some'] at c
      obtain ⟨ms, e, rfl⟩ := c
      have := k _ rfl
      simp only [AVal.holds, Form.holds] at this
      rw [this, consts_sound h e]

private theorem pow_le {w : Nat} (h : 32 ≤ w) : 2 ^ 32 ≤ 2 ^ w := Nat.pow_le_pow_right (by omega) h

private theorem small {w x : Nat} (h : 32 ≤ w) (s : x < 2 ^ 32) : x % 2 ^ w = x :=
  Nat.mod_eq_of_lt (Nat.lt_of_lt_of_le s (pow_le h))

private theorem mod14 {w : Nat} (h : 32 ≤ w) (x : Nat) : x % 2 ^ w % 2 ^ 14 = x % 2 ^ 14 :=
  Nat.mod_mod_of_dvd _ (Nat.pow_dvd_pow 2 (by omega))

private theorem one {a : Option AVal} {vs} (h : KnowsAll l size [a] vs) : ∃ v, vs = [v] ∧ Knows l size a v := by
  match vs, h with | [v], ⟨k, _⟩ => exact ⟨v, rfl, k⟩
private theorem two {a b : Option AVal} {vs} (h : KnowsAll l size [a, b] vs) :
    ∃ v w, vs = [v, w] ∧ Knows l size a v ∧ Knows l size b w := by
  match vs, h with | [v, w], ⟨k, k', _⟩ => exact ⟨v, w, rfl, k, k'⟩
private theorem three {a b c : Option AVal} {vs} (h : KnowsAll l size [a, b, c] vs) :
    ∃ v w u, vs = [v, w, u] ∧ Knows l size a v ∧ Knows l size b w ∧ Knows l size c u := by
  match vs, h with | [v, w, u], ⟨k, k', k'', _⟩ => exact ⟨v, w, u, rfl, k, k', k''⟩

/-- Adding a constant, perhaps a negative one, to an address. -/
private theorem ptr_sound (W : Window l size) {w v n c : Nat} (hw : 32 ≤ w) (k : (AVal.ptr c).holds l size v)
    (f : (AVal.ptr ((c + n) % 2 ^ w)).fits size = true) : (AVal.ptr ((c + n) % 2 ^ w)).holds l size ((v + n) % 2 ^ w) := by
  have ft := W.fits
  simp only [AVal.fits, decide_eq_true_eq, AVal.holds, Form.holds] at f k ⊢
  refine ⟨?_, f⟩
  rw [k.1, Nat.add_assoc, ← Nat.add_mod_mod, small hw (by omega)]

/-- Adding a constant to an address over 16. Only the low 14 bits matter to a descriptor. -/
private theorem dsc_sound (W : Window l size) {w v n c : Nat} (hw : 32 ≤ w) (k : (AVal.dsc c).holds l size v) :
    let z : AVal := if c + n < 2 ^ 14 then .dsc (c + n) else .wide ((c + n) % 2 ^ 14)
    z.fits size = true → z.holds l size ((v + n) % 2 ^ w) := by
  have ft := W.fits
  intro z f
  simp only [z] at f ⊢
  split at f <;> rename_i h <;> simp only [h, if_true, if_false] <;>
    simp only [AVal.fits, decide_eq_true_eq, AVal.holds, Form.holds] at f k ⊢
  · rw [small hw (by omega)]; omega
  · rw [mod14 hw]; omega

private theorem wide_sound (W : Window l size) {w v n c : Nat} (hw : 32 ≤ w) (k : (AVal.wide c).holds l size v)
    (f : (AVal.wide ((c + n) % 2 ^ 14)).fits size = true) : (AVal.wide ((c + n) % 2 ^ 14)).holds l size ((v + n) % 2 ^ w) := by
  have ft := W.fits
  simp only [AVal.fits, decide_eq_true_eq, AVal.holds, Form.holds] at f k ⊢
  rw [mod14 hw]; omega

private theorem masked (x k : Nat) : x &&& 2^k = 0 ∨ x &&& 2^k = 2^k := by
  cases hx : x.testBit k
  · left; apply Nat.eq_of_testBit_eq; intro i
    by_cases h : k = i
    · subst i; simp [hx]
    · simp [Nat.testBit_two_pow, h]
  · right; apply Nat.eq_of_testBit_eq; intro i
    by_cases h : k = i
    · subst i; simp [hx]
    · simp [Nat.testBit_two_pow, h]

theorem swizzle_sound (W : Window l size) {op : Alu} {as : List (Option AVal)} {vs : List Nat}
    (h : KnowsAll l size as vs) {x : AVal} (e : op.swizzle as = some x) (f : x.fits size = true) :
    x.holds l size (op.eval vs) := by
  have al := W.aligned
  have ft := W.fits
  unfold Alu.swizzle at e
  split at e
  · -- the shift of a swizzle
    obtain ⟨v, w, rfl, k, k'⟩ := two h
    split at e <;> cases e
    rename_i hw
    have k := k _ rfl; have k' := k' _ rfl
    simp only [AVal.holds, Form.holds, Alu.eval, AVal.fits, decide_eq_true_eq] at k k' f ⊢
    subst k'
    rw [small hw (by omega), Nat.shiftRight_eq_div_pow]; omega
  · -- its mask
    obtain ⟨v, w, rfl, k, k'⟩ := two h
    split at e <;> cases e
    rename_i hn
    have k := k _ rfl; have k' := k' _ rfl
    simp only [AVal.holds, Form.holds, Alu.eval] at k k' ⊢
    subst k'
    have lt : v &&& w < 2 ^ 7 := Nat.and_lt_two_pow _ hn
    rw [← Nat.mod_eq_of_lt lt, Nat.and_mod_two_pow, Nat.mod_eq_of_lt (show w < 2 ^ 7 from hn)]
    congr 1; omega
  · -- its xor
    rename_i c
    obtain ⟨v, w, rfl, k, k'⟩ := two h
    split at e <;> cases e
    rename_i hn
    have k := k _ rfl; have k' := k' _ rfl
    simp only [AVal.holds, Form.holds, Alu.eval, AVal.fits, decide_eq_true_eq] at k k' f ⊢
    subst k
    refine ⟨?_, f⟩
    have d := Nat.xor_div_two_pow (a := v) (b := w) (n := 10)
    have m := Nat.xor_mod_two_pow (a := v) (b := w) (n := 10)
    rw [Nat.mod_eq_of_lt (show v < 2 ^ 10 from hn), show w % 2 ^ 10 = c % 1024 by omega] at m
    rw [Nat.div_eq_of_lt (show v < 2 ^ 10 from hn), Nat.zero_xor] at d
    omega
  · obtain ⟨v, w, rfl, -, k⟩ := two h
    split at e <;> cases e
    rename_i mask
    have a := k _ rfl
    simp only [AVal.holds, Form.holds] at a
    simp only [AVal.holds, Form.holds, Alu.eval, a]
    rw [mask]
    simp
    exact masked v _
  · obtain ⟨v, w, u, rfl, k1, k2, -⟩ := three h
    cases e
    have a := k1 _ rfl; have b := k2 _ rfl
    simp only [AVal.holds, Form.holds] at a b
    by_cases p : u = 0 <;> simp [AVal.holds, Form.holds, Alu.eval, a, b, p]
  · -- this CTA's rank against itself
    obtain ⟨v, w, rfl, k, k'⟩ := two h
    cases e
    have k := k _ rfl; have k' := k' _ rfl
    simp only [AVal.holds, Form.holds] at k k'
    simp [AVal.holds, Form.holds, Alu.eval, ofBool, Cmp.holds, k, k']
  · cases e

theorem known_sound (W : Window l size) {op : Alu} {as : List (Option AVal)} {vs : List Nat}
    (h : KnowsAll l size as vs) (nc : consts as = none) {x : AVal} (e : op.known as = some x) (f : x.fits size = true) :
    x.holds l size (op.eval vs) := by
  have al := W.aligned
  have ft := W.fits
  unfold Alu.known at e
  split at e
  · -- mov
    obtain ⟨v, rfl, k⟩ := one h
    split at e <;> cases e
    rename_i hw
    obtain ⟨hw, nk, -⟩ := hw
    obtain ⟨c, cm, k⟩ := AVal.holds_all.mp (k _ rfl)
    refine AVal.holds_all.mpr ⟨c, cm, ?_⟩
    generalize x.all.1 = g at *
    cases g <;> simp only [Form.holds, Alu.eval] at k ⊢
    · exact absurd rfl nk
    · rw [small hw (by omega)]; exact k
    · rw [small hw (by omega)]; exact k
    · rw [mod14 hw]; exact k
    · rw [small hw (by omega)]; exact k
    · rw [Nat.mod_mod_of_dvd _ (Nat.pow_dvd_pow 2 hw)]; exact k
  · obtain ⟨v, w, rfl, k, k'⟩ := two h
    split at e <;> cases e
    have := k' _ rfl; simp only [AVal.holds, Form.holds] at this; subst this
    exact ptr_sound W ‹_› (k _ rfl) f
  · obtain ⟨v, w, rfl, k, k'⟩ := two h
    split at e <;> cases e
    have := k _ rfl; simp only [AVal.holds, Form.holds] at this; subst this
    simp only [Alu.eval]; rw [Nat.add_comm v w]
    exact ptr_sound W ‹_› (k' _ rfl) f
  · -- mad
    obtain ⟨v, w, u, rfl, k, k', k''⟩ := three h
    split at e <;> cases e
    have := k _ rfl; simp only [AVal.holds, Form.holds] at this; subst this
    have := k' _ rfl; simp only [AVal.holds, Form.holds] at this; subst this
    simp only [Alu.eval]; rw [Nat.add_comm (v * w) u]
    exact ptr_sound W ‹_› (k'' _ rfl) f
  · obtain ⟨v, w, rfl, k, k'⟩ := two h
    split at e <;> cases e
    have := k' _ rfl; simp only [AVal.holds, Form.holds] at this; subst this
    exact dsc_sound W ‹_› (k _ rfl) f
  · obtain ⟨v, w, rfl, k, k'⟩ := two h
    split at e <;> cases e
    have := k _ rfl; simp only [AVal.holds, Form.holds] at this; subst this
    simp only [Alu.eval]; rw [Nat.add_comm v w]
    exact dsc_sound W ‹_› (k' _ rfl) f
  · obtain ⟨v, w, rfl, k, k'⟩ := two h
    split at e <;> cases e
    have := k' _ rfl; simp only [AVal.holds, Form.holds] at this; subst this
    exact wide_sound W ‹_› (k _ rfl) f
  · obtain ⟨v, w, rfl, k, k'⟩ := two h
    split at e <;> cases e
    have := k _ rfl; simp only [AVal.holds, Form.holds] at this; subst this
    simp only [Alu.eval]; rw [Nat.add_comm v w]
    exact wide_sound W ‹_› (k' _ rfl) f
  · -- sub
    obtain ⟨v, w, rfl, k, k'⟩ := two h
    split at e <;> cases e
    rename_i hw
    have k := k _ rfl; have k' := k' _ rfl
    simp only [AVal.holds, Form.holds, Alu.eval, AVal.fits, decide_eq_true_eq] at k k' f ⊢
    subst k'
    have := pow_le hw.1
    have q : ∀ p, w < p → v + (p - w) = v - w + p := by omega
    rw [Nat.mod_eq_of_lt (show w < _ by omega), q _ (by omega), Nat.add_mod_right, small hw.1 (by omega)]
    omega
  · -- shr
    obtain ⟨v, w, rfl, k, k'⟩ := two h
    split at e <;> cases e
    rename_i hw
    have k := k _ rfl; have k' := k' _ rfl
    simp only [AVal.holds, Form.holds, Alu.eval, AVal.fits, decide_eq_true_eq] at k k' f ⊢
    subst k'
    rw [small hw.1 (by omega), Nat.shiftRight_eq_div_pow]; omega
  · -- and
    obtain ⟨v, w, rfl, k, k'⟩ := two h
    split at e <;> cases e
    have k := k _ rfl; have k' := k' _ rfl
    simp only [AVal.holds, Form.holds, Alu.eval, AVal.fits, decide_eq_true_eq] at k k' f ⊢
    subst k'
    suffices v &&& w = v by omega
    rename_i hm
    rcases hm with ⟨rfl | rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩
    · have table : ∀ y < 256, (64 * y) &&& 16320 = 64 * y := by decide +kernel
      have := table (v / 64) (by omega)
      rwa [show 64 * (v / 64) = v by omega] at this
    · have table : ∀ y < 256, (64 * y) &&& 32704 = 64 * y := by decide +kernel
      have := table (v / 64) (by omega)
      rwa [show 64 * (v / 64) = v by omega] at this
    · have table : ∀ y < 512, (32 * y) &&& 16352 = 32 * y := by decide +kernel
      have := table (v / 32) (by omega)
      rwa [show 32 * (v / 32) = v by omega] at this
    · have table : ∀ y < 1024, (16 * y) &&& 16368 = 16 * y := by decide +kernel
      have := table (v / 16) (by omega)
      rwa [show 16 * (v / 16) = v by omega] at this
  · -- or
    obtain ⟨v, w, rfl, k, k'⟩ := two h
    split at e <;> cases e
    rename_i hn
    have k := k _ rfl; have k' := k' _ rfl
    simp only [AVal.holds, Form.holds, Alu.eval, AVal.fits, decide_eq_true_eq] at k k' f ⊢
    subst k'
    have al := W.aligned
    rw [Nat.or_mod_two_pow, Nat.mod_eq_of_lt (a := v) (by omega)]
    rcases hn with hn | ⟨hc, hn⟩
    · rw [hn, Nat.or_zero]; omega
    · have := Nat.two_pow_add_eq_or_of_lt (i := 6) hn (v / 64)
      rw [show 2 ^ 6 * (v / 64) = v by omega] at this
      omega
  · -- lo
    obtain ⟨v, rfl, k⟩ := one h
    cases e
    have k := k _ rfl
    simp only [AVal.holds, Form.holds, Alu.eval] at k ⊢
    rw [mod14 (by omega)]; exact k
  · obtain ⟨v, w, rfl, k, _⟩ := two h
    cases e
    have k := k _ rfl
    simp only [AVal.holds, Form.holds, Alu.eval] at k ⊢
    omega
  · obtain ⟨v, w, rfl, k, _⟩ := two h
    cases e
    have k := k _ rfl
    simp only [AVal.holds, Form.holds, Alu.eval] at k ⊢
    omega
  · obtain ⟨v, w, rfl, k, _⟩ := two h
    cases e
    have k := k _ rfl
    simp only [AVal.holds, Form.holds] at k; subst k
    simp [AVal.holds, Form.holds, Alu.eval, ofBool]
  · obtain ⟨v, w, rfl, _, k⟩ := two h
    cases e
    have k := k _ rfl
    simp only [AVal.holds, Form.holds] at k; subst k
    simp [AVal.holds, Form.holds, Alu.eval, ofBool]
  · obtain ⟨v, w, rfl, k, _⟩ := two h
    split at e <;> cases e
    have k := k _ rfl
    simp only [AVal.holds, Form.holds] at k; subst k
    simp [AVal.holds, Form.holds, Alu.eval, ofBool, *]
  · obtain ⟨v, w, rfl, _, k⟩ := two h
    split at e <;> cases e
    have k := k _ rfl
    simp only [AVal.holds, Form.holds] at k; subst k
    simp [AVal.holds, Form.holds, Alu.eval, ofBool, *]
  · -- sel
    obtain ⟨v, w, u, rfl, k1, k2, k3⟩ := three h
    have k3 := k3 _ rfl
    simp only [AVal.holds, Form.holds] at k3; subst k3
    simp only [Alu.eval]
    split at e
    · rw [if_pos ‹_›]; exact k1 _ e
    · rw [if_neg ‹_›]; exact k2 _ e
  · exact swizzle_sound W h e f

theorem Alu.abs_sound (W : Window l size) (op : Alu) {as : List (Option AVal)} {vs : List Nat}
    (h : KnowsAll l size as vs) : Knows l size (op.abs size as) (op.eval vs) := by
  intro x e
  unfold Alu.abs at e
  split at e
  · rename_i ns c
    cases e; rw [consts_sound h c]; rfl
  · rename_i nc
    obtain ⟨q, f⟩ := Option.filter_eq_some.mp e
    exact known_sound W h nc q f

/-- What covers it stands for its values too. -/
theorem AVal.holds_covers {a b : AVal} {v : Nat} (h : (a == b || (a.all.1 == b.all.1 && b.all.2.all a.all.2.contains)) = true)
    (k : b.holds l size v) : a.holds l size v := by
  simp only [Bool.or_eq_true, beq_iff_eq, Bool.and_eq_true, List.all_eq_true, List.contains_iff_mem] at h
  rcases h with rfl | ⟨e, h⟩
  · exact k
  · obtain ⟨c, m, k⟩ := AVal.holds_all.mp k
    exact AVal.holds_all.mpr ⟨c, h c m, e ▸ k⟩

end Warpdrive.Tier2
