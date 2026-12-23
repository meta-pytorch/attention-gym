import Warpdrive.Tier2.Check

/-! # Abstract values are exact -/
namespace Warpdrive.Tier2

/-- What the abstract values assume of the SMEM window. -/
structure Window (l : Launch) (size : Nat) : Prop where
  aligned : l.base % 1024 = 0
  fits : l.base + size ≤ 2 ^ 18

def AVal.holds (l : Launch) (size : Nat) : AVal → Nat → Prop
  | .const n, v => v = n
  | .ptr c, v => v = l.base + c ∧ c < size
  | .dsc c, v => v = l.base / 16 + c ∧ 16 * c < size
  | .wide c, v => v % 2 ^ 14 = l.base / 16 + c ∧ 16 * c < size
  | .sym e, v => v = e.eval l

/-- What is known of a value, if anything, is true. -/
def Knows (l : Launch) (size : Nat) (a : Option AVal) (v : Nat) : Prop := ∀ x, a = some x → x.holds l size v

variable {l : Launch} {size : Nat}

def KnowsAll (l : Launch) (size : Nat) : List (Option AVal) → List Nat → Prop
  | [], [] => True
  | a :: as, v :: vs => Knows l size a v ∧ KnowsAll l size as vs
  | _, _ => False

theorem consts_sound : ∀ {as : List (Option AVal)} {vs ns : List Nat}, KnowsAll l size as vs → consts as = some ns → vs = ns
  | [], [], ns, _, c => by simp [consts] at c; exact c.symm
  | [], _ :: _, _, h, _ | _ :: _, [], _, h, _ => h.elim
  | a :: as, v :: vs, ns, ⟨k, h⟩, c => by
    match a with
    | none | some (.ptr _) | some (.dsc _) | some (.wide _) | some (.sym _) => simp [consts] at c
    | some (.const n) =>
      simp only [consts, Option.map_eq_some'] at c
      obtain ⟨ms, e, rfl⟩ := c
      have := k _ rfl
      simp only [AVal.holds] at this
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

/-- Adding a constant to a based value. -/
private theorem add_sound (W : Window l size) {w v n : Nat} (hw : 32 ≤ w) {y z : AVal}
    (r : (∃ c, y = .ptr c ∧ z = .ptr (c + n)) ∨ (∃ c, y = .dsc c ∧ z = .dsc (c + n)) ∨ ∃ c, y = .wide c ∧ z = .wide (c + n))
    (k : y.holds l size v) (f : z.fits size = true) : z.holds l size ((v + n) % 2 ^ w) := by
  have ft := W.fits
  rcases r with ⟨c, rfl, rfl⟩ | ⟨c, rfl, rfl⟩ | ⟨c, rfl, rfl⟩ <;>
    simp only [AVal.fits, decide_eq_true_eq, AVal.holds] at f k ⊢
  · rw [small hw (by omega)]; omega
  · rw [small hw (by omega)]; omega
  · rw [mod14 hw]; omega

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
    obtain ⟨hw, ns⟩ := hw
    have := k _ rfl
    cases x <;> simp only [AVal.holds, Alu.eval, AVal.fits, decide_eq_true_eq] at this f ⊢
    · simp [consts] at nc
    · rw [small hw (by omega)]; exact this
    · rw [small hw (by omega)]; exact this
    · rw [mod14 hw]; exact this
    · simp [AVal.sym?] at ns
  · obtain ⟨v, w, rfl, k, k'⟩ := two h
    split at e <;> cases e
    have := k' _ rfl; simp only [AVal.holds] at this; subst this
    exact add_sound W ‹_› (.inl ⟨_, rfl, rfl⟩) (k _ rfl) f
  · obtain ⟨v, w, rfl, k, k'⟩ := two h
    split at e <;> cases e
    have := k _ rfl; simp only [AVal.holds] at this; subst this
    simp only [Alu.eval]; rw [Nat.add_comm v w]
    exact add_sound W ‹_› (.inl ⟨_, rfl, rfl⟩) (k' _ rfl) f
  · obtain ⟨v, w, rfl, k, k'⟩ := two h
    split at e <;> cases e
    have := k' _ rfl; simp only [AVal.holds] at this; subst this
    exact add_sound W ‹_› (.inr (.inl ⟨_, rfl, rfl⟩)) (k _ rfl) f
  · obtain ⟨v, w, rfl, k, k'⟩ := two h
    split at e <;> cases e
    have := k _ rfl; simp only [AVal.holds] at this; subst this
    simp only [Alu.eval]; rw [Nat.add_comm v w]
    exact add_sound W ‹_› (.inr (.inl ⟨_, rfl, rfl⟩)) (k' _ rfl) f
  · obtain ⟨v, w, rfl, k, k'⟩ := two h
    split at e <;> cases e
    have := k' _ rfl; simp only [AVal.holds] at this; subst this
    exact add_sound W ‹_› (.inr (.inr ⟨_, rfl, rfl⟩)) (k _ rfl) f
  · obtain ⟨v, w, rfl, k, k'⟩ := two h
    split at e <;> cases e
    have := k _ rfl; simp only [AVal.holds] at this; subst this
    simp only [Alu.eval]; rw [Nat.add_comm v w]
    exact add_sound W ‹_› (.inr (.inr ⟨_, rfl, rfl⟩)) (k' _ rfl) f
  · -- shr
    obtain ⟨v, w, rfl, k, k'⟩ := two h
    split at e <;> cases e
    rename_i hw
    have k := k _ rfl; have k' := k' _ rfl
    simp only [AVal.holds, Alu.eval, AVal.fits, decide_eq_true_eq] at k k' f ⊢
    subst k'
    rw [small hw.1 (by omega), Nat.shiftRight_eq_div_pow]; omega
  · -- and
    obtain ⟨v, w, rfl, k, k'⟩ := two h
    split at e <;> cases e
    have k := k _ rfl; have k' := k' _ rfl
    simp only [AVal.holds, Alu.eval, AVal.fits, decide_eq_true_eq] at k k' f ⊢
    subst k'
    have table : ∀ y < 256, (64 * y) &&& 16320 = 64 * y := by decide +kernel
    have := table (v / 64) (by omega)
    rw [show 64 * (v / 64) = v by omega] at this
    omega
  · -- or
    obtain ⟨v, w, rfl, k, k'⟩ := two h
    split at e <;> cases e
    rename_i hn
    have k := k _ rfl; have k' := k' _ rfl
    simp only [AVal.holds, Alu.eval, AVal.fits, decide_eq_true_eq] at k k' f ⊢
    subst k'
    rw [Nat.or_mod_two_pow, hn, Nat.or_zero, Nat.mod_eq_of_lt (by omega)]
    exact k
  · -- lo
    obtain ⟨v, rfl, k⟩ := one h
    cases e
    have k := k _ rfl
    simp only [AVal.holds, Alu.eval] at k ⊢
    rw [mod14 (by omega)]; exact k
  · obtain ⟨v, w, rfl, k, _⟩ := two h
    cases e
    have k := k _ rfl
    simp only [AVal.holds, Alu.eval] at k ⊢
    omega
  · obtain ⟨v, w, rfl, k, _⟩ := two h
    cases e
    have k := k _ rfl
    simp only [AVal.holds, Alu.eval] at k ⊢
    omega
  · obtain ⟨v, w, rfl, k, _⟩ := two h
    cases e
    have k := k _ rfl
    simp only [AVal.holds] at k; subst k
    simp [AVal.holds, Alu.eval, ofBool]
  · obtain ⟨v, w, rfl, _, k⟩ := two h
    cases e
    have k := k _ rfl
    simp only [AVal.holds] at k; subst k
    simp [AVal.holds, Alu.eval, ofBool]
  · obtain ⟨v, w, rfl, k, _⟩ := two h
    split at e <;> cases e
    have k := k _ rfl
    simp only [AVal.holds] at k; subst k
    simp [AVal.holds, Alu.eval, ofBool, *]
  · obtain ⟨v, w, rfl, _, k⟩ := two h
    split at e <;> cases e
    have k := k _ rfl
    simp only [AVal.holds] at k; subst k
    simp [AVal.holds, Alu.eval, ofBool, *]
  · -- sel
    obtain ⟨v, w, u, rfl, k1, k2, k3⟩ := three h
    have k3 := k3 _ rfl
    simp only [AVal.holds] at k3; subst k3
    simp only [Alu.eval]
    split at e
    · rw [if_pos ‹_›]; exact k1 _ e
    · rw [if_neg ‹_›]; exact k2 _ e
  · cases e

theorem Knows.sym_sound {a : Option AVal} {v e} (k : Knows l size a v) (h : ∃ x, a = some x ∧ x.sym? = some e) : v = e.eval l := by
  obtain ⟨x, rfl, h⟩ := h
  cases x <;> cases h <;> exact k _ rfl

theorem Alu.sym_sound {op : Alu} {as : List (Option AVal)} {vs : List Nat} (h : KnowsAll l size as vs) {e} (s : op.sym as = some e) :
    op.eval vs = e.eval l := by
  unfold Alu.sym at s
  split at s
  · obtain ⟨v, rfl, k⟩ := one h
    simp only [bind, Option.bind_eq_some, pure, Option.some.injEq] at s
    obtain ⟨x, hx, rfl⟩ := s
    rw [k.sym_sound hx]; rfl
  · obtain ⟨v, w, rfl, k, k'⟩ := two h
    simp only [bind, Option.bind_eq_some, pure, Option.some.injEq] at s
    obtain ⟨x, hx, y, hy, rfl⟩ := s
    rw [k.sym_sound hx, k'.sym_sound hy]; rfl
  · obtain ⟨v, w, u, rfl, k, k', k''⟩ := three h
    simp only [bind, Option.bind_eq_some, pure, Option.some.injEq] at s
    obtain ⟨x, hx, y, hy, z, hz, rfl⟩ := s
    rw [k.sym_sound hx, k'.sym_sound hy, k''.sym_sound hz]; rfl
  · cases s

theorem Alu.abs_sound (W : Window l size) {track : Bool} (op : Alu) {as : List (Option AVal)} {vs : List Nat}
    (h : KnowsAll l size as vs) : Knows l size (op.abs size track as) (op.eval vs) := by
  intro x e
  unfold Alu.abs at e
  split at e
  · rename_i ns c
    cases e; rw [consts_sound h c]; rfl
  · rename_i nc
    rcases Option.or_eq_some.mp e with q | ⟨-, q⟩
    · obtain ⟨q, f⟩ := Option.filter_eq_some.mp q
      exact known_sound W h nc q f
    · split at q
      · obtain ⟨y, q', rfl⟩ := Option.map_eq_some'.mp q
        exact Alu.sym_sound h (Option.filter_eq_some.mp q').1
      · cases q

end Warpdrive.Tier2
