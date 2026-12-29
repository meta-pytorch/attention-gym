import Warpdrive.Tier2.Ring
import Warpdrive.Tier2.Crews

/-! # Issues and landings of asynchronous effects -/
namespace Warpdrive.Tier2
open FencePolicy (Side)

def Plan.shape (C : Plan) (l : Launch) : Shape := ⟨C.depth, C.lanes l, C.byBytes, C.head l⟩

theorem at_snoc {α} {l : List α} {e x : α} {i : Nat} : (l ++ [e])[i]? = some x ↔ l[i]? = some x ∨ (i = l.length ∧ e = x) := by
  rcases Nat.lt_trichotomy i l.length with h | rfl | h
  · rw [List.getElem?_append_left h]; exact ⟨.inl, fun | .inl h => h | .inr h' => by omega⟩
  · have : l[l.length]? = none := List.getElem?_eq_none (Nat.le_refl _)
    simp [this]
  · rw [List.getElem?_eq_none (by simp; omega)]
    simp only [reduceCtorEq, false_iff, not_or]
    exact ⟨by rw [List.getElem?_eq_none (by omega)]; simp, by omega⟩

theorem lt_of_get {α} {l : List α} {i : Nat} {x : α} (h : l[i]? = some x) : i < l.length := (List.getElem?_eq_some_iff.mp h).1

/-- Every asynchronous instruction is in flight or landed once, after it was issued. -/
structure Log (tr : List Event) (fl : List Flight) : Prop where
  flying : ∀ f ∈ fl, tr[f.pos]? = some (.step f.tid f.act) ∧ f.act.async = true
  distinct : fl.Pairwise fun f g => f.pos ≠ g.pos
  landed : ∀ {j i t : Nat} {a : Act} {g : Nat}, tr[j]? = some (.land i t a g) →
    i < j ∧ tr[i]? = some (.step t a) ∧ a.async = true ∧ ∀ f ∈ fl, f.pos ≠ i
  once : ∀ {j j' i t : Nat} {a : Act} {g t' : Nat} {a' : Act} {g' : Nat}, tr[j]? = some (.land i t a g) →
    tr[j']? = some (.land i t' a' g') → j = j'
  all : ∀ {i t : Nat} {a : Act}, tr[i]? = some (.step t a) → a.async = true → ⟨i, t, a⟩ ∈ fl ∨
    ∃ j g : Nat, tr[j]? = some (.land i t a g)
  prior : ∀ {j k t g : Nat} {a b : Act}, tr[j]? = some (.land k t a g) →
    ∀ {i : Nat}, tr[i]? = some (.step t b) → i < k → a.awaits b → ∃ j' g' : Nat, tr[j']? = some (.land i t b g')

theorem groups_append {tr u : List Event} {t i j : Nat} (h : j ≤ tr.length) : groups (tr ++ u) t i j = groups tr t i j := by
  refine List.countP_congr fun m hm => ?_
  rw [List.mem_range] at hm
  rw [List.getElem?_append_left (by omega)]

theorem Log.nil : Log [] [] := by constructor <;> simp

theorem Log.step {tr fl} (L : Log tr fl) (t : Nat) (a : Act) :
    Log (tr ++ [.step t a]) (if a.async then fl ++ [⟨tr.length, t, a⟩] else fl) := by
  have mem : ∀ {f}, f ∈ (if a.async then fl ++ [⟨tr.length, t, a⟩] else fl) ↔ f ∈ fl ∨
    (a.async = true ∧ f = ⟨tr.length, t, a⟩) := by
    intro f; split <;> simp [*]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro f m
    rcases mem.mp m with m | ⟨h, rfl⟩
    · exact ⟨at_snoc.mpr (.inl (L.flying f m).1), (L.flying f m).2⟩
    · exact ⟨at_snoc.mpr (.inr ⟨rfl, rfl⟩), h⟩
  · split
    · refine List.pairwise_append.mpr ⟨L.distinct, by simp, fun f m g n => ?_⟩
      rw [List.mem_singleton] at n; subst n
      exact Nat.ne_of_lt (lt_of_get (L.flying f m).1)
    · exact L.distinct
  · intro j i t' a' g h
    rcases at_snoc.mp h with h | ⟨_, h⟩
    · obtain ⟨lt, st, as, no⟩ := L.landed h
      refine ⟨lt, at_snoc.mpr (.inl st), as, fun f m => ?_⟩
      rcases mem.mp m with m | ⟨_, rfl⟩
      · exact no f m
      · exact Ne.symm (Nat.ne_of_lt (lt_of_get st))
    · cases h
  · intro j j' i t' a' g t'' a'' g' h h'
    rcases at_snoc.mp h with h | ⟨_, h⟩ <;> rcases at_snoc.mp h' with h' | ⟨_, h'⟩ <;>
      first | (exact L.once h h') | cases h | cases h'
  · intro i t' a' h as
    rcases at_snoc.mp h with h | ⟨rfl, q⟩
    · rcases L.all h as with m | ⟨j, g, h⟩
      · exact .inl (mem.mpr (.inl m))
      · exact .inr ⟨j, g, at_snoc.mpr (.inl h)⟩
    · cases q; exact .inl (mem.mpr (.inr ⟨as, rfl⟩))
  · intro j k t' g a b h i h' lt wait
    rcases at_snoc.mp h with h | ⟨_, h⟩
    · rcases at_snoc.mp h' with h' | ⟨rfl, _⟩
      · obtain ⟨j', g', x⟩ := L.prior h h' lt wait; exact ⟨j', g', at_snoc.mpr (.inl x)⟩
      · have := lt_of_get (L.landed h).2.1; omega
    · cases h

theorem Log.pos_inj {tr fl} (L : Log tr fl) {f g : Flight} (hf : f ∈ fl) (hg : g ∈ fl) (e : f.pos = g.pos) : f = g := by
  have a := (L.flying f hf).1; have b := (L.flying g hg).1
  rw [e, b] at a
  cases f; cases g; simp_all

theorem Log.mem_erase {fl : List Flight} {tr} (L : Log tr fl) {f g : Flight} : g ∈ fl.erase f ↔ g ∈ fl ∧ g ≠ f := by
  have nd : fl.Nodup := L.distinct.imp fun h e => h (by rw [e])
  rw [nd.mem_erase_iff]; exact And.comm

theorem Log.land {tr fl} (L : Log tr fl) {f : Flight} (m : f ∈ fl) (g : Nat)
    (ready : ∀ g ∈ fl, g.tid = f.tid → g.pos < f.pos → ¬ f.act.awaits g.act) :
    Log (tr ++ [.land f.pos f.tid f.act g]) (fl.erase f) := by
  obtain ⟨fi, fa⟩ := L.flying f m
  have fl' := lt_of_get fi
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro x hx
    have := L.flying x (List.mem_of_mem_erase hx)
    exact ⟨at_snoc.mpr (.inl this.1), this.2⟩
  · exact L.distinct.sublist (List.erase_sublist ..)
  · intro j i t a g' h
    rcases at_snoc.mp h with h | ⟨rfl, q⟩
    · obtain ⟨lt, st, as, no⟩ := L.landed h
      exact ⟨lt, at_snoc.mpr (.inl st), as, fun x hx => no x (List.mem_of_mem_erase hx)⟩
    · cases q
      refine ⟨fl', at_snoc.mpr (.inl fi), fa, fun x hx e => ?_⟩
      obtain ⟨hx, ne⟩ := L.mem_erase.mp hx
      exact ne (L.pos_inj hx m e)
  · intro j j' i t a g t' a' g' h h'
    rcases at_snoc.mp h with h | ⟨rfl, q⟩ <;> rcases at_snoc.mp h' with h' | ⟨rfl, q'⟩
    · exact L.once h h'
    · cases q'; exact absurd rfl ((L.landed h).2.2.2 f m)
    · cases q; exact absurd rfl ((L.landed h').2.2.2 f m)
    · rfl
  · intro i t a h as
    rcases at_snoc.mp h with h | ⟨rfl, q⟩
    · rcases L.all h as with x | ⟨j, g', h⟩
      · by_cases e : (⟨i, t, a⟩ : Flight) = f
        · subst e; exact .inr ⟨tr.length, g, at_snoc.mpr (.inr ⟨rfl, rfl⟩)⟩
        · exact .inl (L.mem_erase.mpr ⟨x, e⟩)
      · exact .inr ⟨j, g', at_snoc.mpr (.inl h)⟩
    · cases q
  · intro j k t g' a b h i h' lt wait
    rcases at_snoc.mp h' with h' | ⟨_, h'⟩
    · rcases at_snoc.mp h with h | ⟨_, h⟩
      · obtain ⟨j', g'', x⟩ := L.prior h h' lt wait; exact ⟨j', g'', at_snoc.mpr (.inl x)⟩
      · injection h with e1 e2 e3 _
        have ab : b.async = true := by cases a <;> cases b <;> first | rfl | cases wait
        rcases L.all h' ab with x | ⟨j', g'', x⟩
        · exact False.elim (ready _ x e2.symm (e1 ▸ lt) (e3 ▸ wait))
        · exact ⟨j', g'', at_snoc.mpr (.inl x)⟩
    · cases h'

end Warpdrive.Tier2
