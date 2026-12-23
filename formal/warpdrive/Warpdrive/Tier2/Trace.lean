import Warpdrive.Tier2.Ring

/-! # Issues and landings, and the layout `Plan.ok` checks -/
namespace Warpdrive.Tier2
open FencePolicy (Side)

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
  mmas : ∀ {j k t w g : Nat}, tr[j]? = some (.land k t (.commit w) g) →
    ∀ {i a na b nb : Nat}, tr[i]? = some (.step t (.mma a na b nb)) →
    i < k → ∃ j' g' : Nat, tr[j']? = some (.land i t (.mma a na b nb) g')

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
  · intro j k t' w g h i a' na b nb h' lt
    rcases at_snoc.mp h with h | ⟨_, h⟩
    · rcases at_snoc.mp h' with h' | ⟨rfl, _⟩
      · obtain ⟨j', g', x⟩ := L.mmas h h' lt; exact ⟨j', g', at_snoc.mpr (.inl x)⟩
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
    (ready : ∀ w, f.act = .commit w → ∀ g ∈ fl, g.tid = f.tid → g.pos < f.pos → ∀ a na b nb, g.act ≠ .mma a na b nb) :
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
  · intro j k t w g' h i a na b nb h' lt
    rcases at_snoc.mp h' with h' | ⟨_, h'⟩
    · rcases at_snoc.mp h with h | ⟨_, h⟩
      · obtain ⟨j', g'', x⟩ := L.mmas h h' lt; exact ⟨j', g'', at_snoc.mpr (.inl x)⟩
      · injection h with e1 e2 e3 _
        rcases L.all h' rfl with x | ⟨j', g'', x⟩
        · exact absurd rfl (ready w e3 _ x e2.symm (e1 ▸ lt) a na b nb)
        · exact ⟨j', g'', at_snoc.mpr (.inl x)⟩
    · cases h'

/-! ## The layout -/

def Launch.lead (l : Launch) (t : Nat) : Bool := l.leader (t / 32) = t

namespace Plan
variable (C : Plan) (l : Launch)

def lanes (s : Side) : List Nat :=
  if (C.crew s).elected then [l.leader ((C.crew s).first / 32)] else List.range' (C.crew s).first (C.crew s).lanes

/-- The Tier 1 lane that stands for lane `t`. -/
def part (s : Side) (t : Nat) : Cert.Part := ⟨(C.crew s).role, 0, if (C.crew s).elected then 0 else t - (C.crew s).first⟩

/-- The lane that signals for lane `t`. -/
def head (s : Side) (t : Nat) : Nat := if (C.crew s).mech = .warps then l.leader (t / 32) else t
def heads (s : Side) : Nat := (C.lanes l s).countP fun t => C.head l s t == t

def shape : Shape := ⟨C.depth, C.lanes l, fun s => (C.crew s).mech, C.head l⟩

/-- What `Plan.ok` checks, as facts. -/
structure Fit (threads : Nat) : Prop where
  depth : 0 < C.depth
  check : C.view.check C.policy = true
  waitSt : C.policy.waitSt = false
  seats : ∀ s, C.view.chan.seats s = [⟨(C.crew s).role, 0, 1, (C.crew s).mech⟩]
  live : ∀ s, (C.view.role (C.crew s).role).ranks = [0] ∧ (C.view.role (C.crew s).role).lanes = (C.lanes l s).length
  roles : C.producer.role ≠ C.consumer.role
  side : ∀ {s t}, t ∈ C.lanes l s ↔ C.side t (l.lead t) = some s
  nodup : ∀ s, (C.lanes l s).Nodup
  crewed : ∀ s, 0 < (C.lanes l s).length
  single : ∀ s, (C.crew s).mech.manual = false → ∃ t, C.lanes l s = [t]
  headed : ∀ s, ∀ t ∈ C.lanes l s, C.head l s t ∈ C.lanes l s ∧ C.head l s (C.head l s t) = C.head l s t
  covers : ∀ s, ∀ j < (C.lanes l s).length, ∃ t ∈ C.lanes l s, C.part s t = ⟨(C.crew s).role, 0, j⟩
  within : ∀ {s t}, t ∈ C.lanes l s → (C.part s t).lane < (C.lanes l s).length
  inj : ∀ {s t t'}, t ∈ C.lanes l s → t' ∈ C.lanes l s → C.part s t = C.part s t' → t = t'
  count : ∀ s, (C.crew s).signals = C.heads l s
  tables : C.view.chan.fullTo = [[0]] ∧ C.view.chan.emptyTo = [[0]] ∧ C.view.chan.fill = [[0]] ∧ C.view.chan.pair = [[0]]
  produces : C.producer.mech = .tma ∨ C.producer.mech = .umma ∨ (C.producer.mech.manual = true ∧ C.once = false)
  consumes : C.consumer.mech = .umma ∨ C.consumer.mech.manual = true
  warped : ∀ s, (C.crew s).mech = .warps → C.tmem = false
  apart : C.full + 8 * C.depth ≤ C.empty ∨ C.empty + 8 * C.depth ≤ C.full
  disjoint : (C.bufs.map fun b => (b.1, b.2 * C.depth)).Pairwise fun b c => b.1 + b.2 ≤ c.1 ∨ c.1 + c.2 ≤ b.1
  parts : ∀ f ∈ C.fills, f.buf ∈ C.bufs ∧ 0 < f.bytes ∧ f.start + f.bytes ≤ f.buf.2
  separate : C.fills.Pairwise fun f g => f.buf ≠ g.buf ∨ f.start + f.bytes ≤ g.start ∨ g.start + g.bytes ≤ f.start
  fed : C.producer.mech = .tma → C.fills ≠ []
  tmem : C.tmem = true → C.bufs = [] ∧ C.depth = 1
  inits : ∀ w ∈ C.words, ∃ t < threads, C.initBy.lookup w = some t
  bound : ∀ s, ∀ t ∈ C.lanes l s, t < threads

theorem disjoint_sound : ∀ {bs : List (Nat × Nat)}, Plan.disjoint bs = true →
    bs.Pairwise fun b c => b.1 + b.2 ≤ c.1 ∨ c.1 + c.2 ≤ b.1
  | [], _ => .nil
  | b :: bs, h => by
    simp only [Plan.disjoint, Bool.and_eq_true, List.all_eq_true, Bool.or_eq_true, decide_eq_true_eq] at h
    exact .cons h.1 (disjoint_sound h.2)

theorem separate_sound : ∀ {fs : List Fill}, Plan.separate fs = true →
    fs.Pairwise fun f g => f.buf ≠ g.buf ∨ f.start + f.bytes ≤ g.start ∨ g.start + g.bytes ≤ f.start
  | [], _ => .nil
  | f :: fs, h => by
    simp only [Plan.separate, Bool.and_eq_true, List.all_eq_true, Bool.or_eq_true, decide_eq_true_eq, bne_iff_ne, or_assoc] at h
    exact .cons h.1 (separate_sound h.2)

theorem one_hit {a : Nat} : ∀ {L : List Nat}, L.Nodup → a ∈ L → L.countP (fun t => a == t) = 1
  | b :: L, nd, m => by
    rw [List.nodup_cons] at nd
    rw [List.countP_cons]
    rcases List.mem_cons.mp m with rfl | m
    · rw [List.countP_eq_zero.mpr fun t tm h => nd.1 (by rw [beq_iff_eq] at h; exact h ▸ tm)]; simp
    · rw [one_hit nd.2 m, if_neg (fun h => nd.1 (by rw [beq_iff_eq] at h; exact h ▸ m))]

/-- Each warp has one elected lane. -/
theorem elect_one (leader : ∀ w, l.leader w / 32 = w) : ∀ (n f : Nat), f % 32 = 0 →
    (List.range' f (32 * n)).countP (fun t => l.leader (t / 32) == t) = n
  | 0, f, _ => rfl
  | n + 1, f, z => by
    have a := leader (f / 32)
    rw [show 32 * (n + 1) = 32 + 32 * n by omega, ← List.range'_append_1, List.countP_append, elect_one leader n (f + 32) (by omega)]
    have : (List.range' f 32).countP (fun t => l.leader (t / 32) == t) = (List.range' f 32).countP (l.leader (f / 32) == ·) := by
      refine List.countP_congr fun t m => ?_
      rw [List.mem_range'_1] at m
      rw [show t / 32 = f / 32 by omega]
    rw [this, one_hit (List.nodup_range' ..) (by rw [List.mem_range'_1]; omega)]; omega

theorem fit {k : Program} (ok : C.ok k = true) (leader : ∀ w, l.leader w / 32 = w) : C.Fit l k.threads := by
  unfold Plan.ok at ok
  simp only [Bool.and_eq_true, decide_eq_true_eq, Bool.or_eq_true, List.all_eq_true, Bool.not_eq_true', beq_iff_eq,
    bne_iff_ne, Bool.or_assoc] at ok
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨dp, sp⟩, sc⟩, rl⟩, lp⟩, lc⟩, sep⟩, mp⟩, mc⟩, t1⟩, t2⟩, t3⟩, t4⟩, ap⟩, -⟩, dj⟩, pt⟩, sp'⟩,
    fd⟩, tm⟩, -⟩, -⟩, it⟩, ws⟩, ck⟩ := ok
  have sd : ∀ s, C.view.chan.seats s = [⟨(C.crew s).role, 0, 1, (C.crew s).mech⟩] := by
    intro s
    have one : ∀ (c : Crew) (x : List Cert.Seat), (match x with
        | [x] => x.role == c.role && x.first == 0 && x.stride == 1 && x.mech == c.mech
        | _ => false) = true → x = [⟨c.role, 0, 1, c.mech⟩] := by
      intro c x h
      split at h
      · rename_i y
        simp only [Bool.and_eq_true, beq_iff_eq] at h
        obtain ⟨⟨⟨a, b⟩, c'⟩, d⟩ := h
        cases y; simp_all
      · cases h
    cases s
    · exact one _ _ sp
    · exact one _ _ sc
  have cnt : ∀ s, (C.crew s).count = (C.lanes l s).length := by
    intro s; unfold Crew.count lanes; split <;> simp
  have lv : ∀ s, (((((C.view.role (C.crew s).role).ranks = [0] ∧ (C.view.role (C.crew s).role).lanes = (C.crew s).count) ∧
      0 < (C.crew s).count) ∧ (C.crew s).stop ≤ k.threads) ∧ ((C.crew s).mech = .threads ∨ (C.crew s).first % 32 = 0)) ∧
      (¬(C.crew s).mech = .warps ∨ (C.crew s).lanes % 32 = 0 ∧ C.tmem = false) := by
    intro s; cases s
    · exact lp
    · exact lc
  have within : ∀ {s t}, t ∈ C.lanes l s → (C.crew s).first ≤ t ∧ t < (C.crew s).stop := by
    intro s t h
    have a := (lv s).1.2
    unfold lanes at h; unfold Crew.stop
    split at h
    · rename_i e
      rw [List.mem_singleton] at h
      have := leader ((C.crew s).first / 32)
      rw [← h] at this
      rw [if_pos e]
      have := a.resolve_left (by intro h; simp [Crew.elected, h, FencePolicy.Mech.manual] at e)
      omega
    · rename_i e
      rw [List.mem_range'_1] at h
      rw [if_neg e]; omega
  have has : ∀ s t, (C.crew s).has t (l.lead t) = true ↔ t ∈ C.lanes l s := by
    intro s t
    unfold Crew.has lanes Launch.lead
    split
    · simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq, List.mem_singleton]
      constructor
      · rintro ⟨a, b⟩; rw [← a, b]
      · rintro rfl; have := leader ((C.crew s).first / 32); exact ⟨this, by rw [this]⟩
    · simp [List.mem_range'_1]
  refine ⟨dp, ck, ws, sd, fun s => ?_, rl, ?_, ?_, fun s => cnt s ▸ (lv s).1.1.1.2, ?_, ?_, ?_, ?_, ?_, ?_, ⟨t1, t2, t3, t4⟩,
    mp, mc, fun s h => ((lv s).2.resolve_left (· h)).2, ap, disjoint_sound dj,
    fun f m => ?_, separate_sound sp', fun h => ?_, fun h => ?_, ?_,
    fun s t m => Nat.lt_of_lt_of_le (within m).2 (lv s).1.1.2⟩
  · have := (lv s).1.1.1.1; rw [cnt] at this; exact this
  · intro s t
    unfold side
    have p := has .producer t; have c := has .consumer t
    simp only [crew] at p c
    cases s
    · rw [← p]; split <;> simp [*]
    · split
      · rename_i h
        simp only [Option.some.injEq, reduceCtorEq, iff_false]
        intro h'
        have a := within (p.mp h); have b := within h'
        simp only [crew] at a b
        rcases sep with h | h <;> omega
      · rw [← c]; split <;> simp [*]
  · intro s; unfold lanes; split
    · simp
    · exact List.nodup_range' ..
  · intro s h; exact ⟨_, by unfold lanes; rw [if_pos (by simp [Crew.elected, h])]⟩
  · intro s t h
    unfold head
    split
    · rename_i w
      have a := leader (t / 32)
      have b := ((lv s).2.resolve_left (· w)).1
      have c := (lv s).1.2.resolve_left (by simp [w])
      refine ⟨?_, by rw [a]⟩
      unfold lanes at h ⊢
      have e : (C.crew s).elected = false := by simp [Crew.elected, w, FencePolicy.Mech.manual]
      rw [e, if_neg (by simp), List.mem_range'_1] at h ⊢
      omega
    · exact ⟨h, rfl⟩
  · intro s j h
    unfold lanes part at *
    split at h
    · rename_i e; simp only [e, if_true]; exact ⟨_, .head _, by simp at h; simp [h]⟩
    · rename_i e; simp only [e, if_false, Bool.false_eq_true]
      simp only [List.length_range'] at h
      exact ⟨(C.crew s).first + j, by rw [List.mem_range'_1]; omega, by simp; omega⟩
  · intro s t h
    unfold lanes part at *
    split at h
    · rename_i e; simp [e]
    · rename_i e; simp only [e, if_false, Bool.false_eq_true, List.length_range']; rw [List.mem_range'_1] at h; omega
  · intro s t t' h h' e
    unfold lanes part at *
    split at h
    · rename_i c; rw [if_pos c] at h'; rw [List.mem_singleton] at h h'; rw [h, h']
    · rename_i c; rw [if_neg c] at h'; rw [List.mem_range'_1] at h h'; simp [c] at e; omega
  · intro s
    unfold heads head Crew.signals
    split
    · rename_i w
      have b := ((lv s).2.resolve_left (· w)).1
      have c := (lv s).1.2.resolve_left (by simp [w])
      have e : (C.crew s).elected = false := by simp [Crew.elected, w, FencePolicy.Mech.manual]
      unfold lanes
      rw [e, if_neg (by simp)]
      have := elect_one (l := l) leader ((C.crew s).lanes / 32) (C.crew s).first c
      rw [show 32 * ((C.crew s).lanes / 32) = (C.crew s).lanes by omega] at this; exact this.symm
    · rw [cnt]; simp
  · have := pt f m; simp only [List.contains_iff_mem] at this; exact ⟨this.1.1, this.1.2, this.2⟩
  · exact fd.resolve_left (· h)
  · exact tm.resolve_left (by simp [h])
  · intro w m
    have := it w m
    cases e : C.initBy.lookup w with
    | none => simp [e] at this
    | some t => exact ⟨t, by simpa [e] using this, rfl⟩

end Plan

theorem Plan.Fit.heads_pos {C : Plan} {l T} (F : C.Fit l T) (s : Side) : 0 < C.heads l s := by
  obtain ⟨t, m⟩ := List.exists_mem_of_length_pos (F.crewed s)
  exact List.countP_pos_iff.mpr ⟨_, (F.headed s t m).1, by simp [(F.headed s t m).2]⟩

theorem Plan.Fit.heads_one {C : Plan} {l T} (F : C.Fit l T) {s : Side} (h : (C.crew s).mech.manual = false) : C.heads l s = 1 := by
  obtain ⟨t, c⟩ := F.single s h
  have := (F.headed s t (by rw [c]; exact .head _)).1
  rw [c, List.mem_singleton] at this
  simp [Plan.heads, c, this]

end Warpdrive.Tier2
