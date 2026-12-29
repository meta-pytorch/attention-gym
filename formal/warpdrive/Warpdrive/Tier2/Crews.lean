import Warpdrive.Tier2.Check

/-! # The physical lanes behind the seats of a single-CTA ring -/
namespace Warpdrive.Tier2
open FencePolicy (Side)

def Launch.lead (l : Launch) (t : Nat) : Bool := l.leader (t / 32) = t

namespace Plan
variable (C : Plan) (l : Launch)


def members (l : Launch) (c : Crew) :=
  if c.elected then [l.leader (c.first / 32)] else List.range' c.first c.lanes

def lanes (s : Side) : List Nat := (C.crews s).flatMap (members l)

/-- The Tier 1 lane that stands for lane `t`. -/
def part (s : Side) (t : Nat) : Cert.Part :=
  let c := C.crew s t
  ⟨c.role, 0, if c.elected then 0 else t - c.first⟩

def head (s : Side) (t : Nat) : Nat := if C.mech s t = .warps then l.leader (t / 32) else t
def heads (s : Side) : Nat := (C.lanes l s).countP fun t => C.head l s t == t

/-- What `Plan.ok` checks, as facts. -/
structure Fit (threads : Nat) : Prop where
  depth : 0 < C.depth
  check : C.view.check C.policy = true
  waitSt : C.policy.waitSt = false
  leader : ∀ w, l.leader w / 32 = w
  layout : C.Layout threads
  tables : C.view.chan.fullTo = [[0]] ∧ C.view.chan.emptyTo = [[0]] ∧ C.view.chan.fill = [[0]] ∧ C.view.chan.pair = [[0]]
  apart : C.full + 8 * C.depth ≤ C.empty ∨ C.empty + 8 * C.depth ≤ C.full
  disjoint : (C.bufs.map fun b => (b.1, b.2 * C.depth)).Pairwise fun b c => b.1 + b.2 ≤ c.1 ∨ c.1 + c.2 ≤ b.1
  parts : ∀ f ∈ C.fills, f.buf ∈ C.bufs ∧ 0 < f.bytes ∧ f.start + f.bytes ≤ f.buf.2
  separate : C.fills.Pairwise fun f g => f.buf ≠ g.buf ∨ f.start + f.bytes ≤ g.start ∨ g.start + g.bytes ≤ f.start
  fed : C.byBytes .producer = true → C.fills ≠ []
  tmem : C.tmem = true → C.bufs = [] ∧ C.depth = 1
  inits : ∀ w ∈ C.words, ∃ t < threads, C.initBy.lookup w = some t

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
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨dp, lay⟩, t1⟩, t2⟩, t3⟩, t4⟩, ap⟩, -⟩, dj⟩, pt⟩, sp⟩,
    fd⟩, tm⟩, -⟩, -⟩, it⟩, ws⟩, ck⟩ := ok
  refine ⟨dp, ck, ws, leader, lay, ⟨t1, t2, t3, t4⟩, ap, disjoint_sound dj, fun f m => ?_, separate_sound sp,
    fun h => ?_, fun h => ?_, ?_⟩
  · have := pt f m; simp only [List.contains_iff_mem] at this; exact ⟨this.1.1, this.1.2, this.2⟩
  · exact fd.resolve_left (by simp [h])
  · exact tm.resolve_left (by simp [h])
  · intro w m
    have := it w m
    cases e : C.initBy.lookup w with
    | none => simp [e] at this
    | some t => exact ⟨t, by simpa [e] using this, rfl⟩

private theorem either {a b : Crew} : ∀ {xs : List Crew}, xs.Pairwise SeparateCrews → a ∈ xs → b ∈ xs →
    a = b ∨ SeparateCrews a b
  | x :: xs, h, ha, hb => by
    rw [List.pairwise_cons] at h
    rcases List.mem_cons.mp ha with rfl | ha <;> rcases List.mem_cons.mp hb with rfl | hb
    · exact .inl rfl
    · exact .inr (h.1 _ hb)
    · have p := h.1 _ ‹a ∈ xs›; exact .inr ⟨Ne.symm p.1, p.2.symm⟩
    · exact either h.2 ha hb

namespace Fit
variable {C l} {T : Nat} (F : Plan.Fit C l T) {s : Side} {c : Crew} {t u : Nat}
include F

theorem seats (s : Side) : C.view.chan.seats s = (C.crews s).map Crew.seat :=
  (F.layout.1 s (by cases s <;> simp [Cert.sides])).2

theorem okCrew (m : c ∈ C.crews s) : C.CrewOK T c :=
  F.layout.2.2.1 _ (List.mem_append.mpr (by cases s; exact .inl m; exact .inr m))

theorem within (m : c ∈ C.crews s) (h : t ∈ members l c) : c.first ≤ t ∧ t < c.stop := by
  unfold members at h; unfold Crew.stop
  split at h
  · rename_i e
    have := (F.okCrew m).2.2.2.2.1 e
    rw [List.mem_singleton] at h; rw [if_pos e, h]; have := F.leader (c.first / 32); omega
  · rename_i e; rw [List.mem_range'_1] at h; rw [if_neg e]; omega

theorem resolve (m : c ∈ C.crews s) (h : t ∈ members l c) : C.crew s t = c := by
  have b := F.within m h
  unfold crew

  cases e : (C.crews s).find? (fun d => d.first ≤ t && t < d.stop) with
  | none => exact absurd (by simp [b.1,b.2]) (List.find?_eq_none.mp e c m)
  | some d =>
    have sep : ∀ a ∈ C.crews s, ∀ b ∈ C.crews s, a = b ∨ SeparateCrews a b := fun a ma b mb =>
      either F.layout.2.1 (List.mem_append.mpr (by cases s; exact .inl ma; exact .inr ma))
        (List.mem_append.mpr (by cases s; exact .inl mb; exact .inr mb))
    rcases sep d (List.mem_of_find?_eq_some e) c m with e | ⟨-, h⟩
    · exact e
    · have := List.find?_some e; simp only [Bool.and_eq_true, decide_eq_true_eq] at this; omega

theorem member (h : t ∈ C.lanes l s) : C.crew s t ∈ C.crews s ∧ t ∈ members l (C.crew s t) := by
  obtain ⟨c, m, hm⟩ := List.mem_flatMap.mp h
  rw [F.resolve m hm]; exact ⟨m, hm⟩

theorem seat (h : t ∈ C.lanes l s) : (C.crew s t).seat ∈ C.view.chan.seats s := by
  rw [F.seats]; exact List.mem_map_of_mem (F.member h).1

theorem bound (s : Side) (t : Nat) (h : t ∈ C.lanes l s) : t < T :=
  Nat.lt_of_lt_of_le (F.within (F.member h).1 (F.member h).2).2 (F.okCrew (F.member h).1).2.2.2.1

theorem nodup (s : Side) : (C.lanes l s).Nodup := by
  have p : (C.crews s).Pairwise SeparateCrews := by
    have a := List.pairwise_append.mp F.layout.2.1; cases s; exact a.1; exact a.2.1
  refine List.pairwise_flatMap.mpr ⟨fun c _ => ?_, p.imp_of_mem ?_⟩
  · unfold members; split; simp; exact List.nodup_range' ..
  · intro a b ma mb sep x mx y my e
    have : a = b := by rw [← F.resolve ma mx, ← F.resolve mb my, e]
    exact sep.1 (congrArg Crew.role this)

theorem crewed (s : Side) : 0 < (C.lanes l s).length := by
  obtain ⟨c, m⟩ := List.exists_mem_of_ne_nil _ (F.layout.1 s (by cases s <;> simp [Cert.sides])).1
  have h : 0 < (members l c).length := by
    have := (F.okCrew m).2.2.1; unfold members; unfold Crew.count at this; split <;> simp_all
  obtain ⟨t, tm⟩ := List.exists_mem_of_length_pos h
  exact List.length_pos_of_mem (List.mem_flatMap.mpr ⟨c, m, tm⟩)

theorem side : t ∈ C.lanes l s ↔ C.side t (l.lead t) = some s := by
  have has : ∀ c : Crew, c.has t (l.lead t) = true ↔ t ∈ members l c := by
    intro c
    unfold Crew.has members Launch.lead
    split
    · simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq, List.mem_singleton]
      constructor
      · rintro ⟨a, b⟩; rw [← a, b]
      · rintro rfl; have := F.leader (c.first / 32); exact ⟨this, by rw [this]⟩
    · simp [List.mem_range'_1]
  have sep : t ∈ C.lanes l .producer → t ∉ C.lanes l .consumer := by
    intro p q
    obtain ⟨a, ma, ha⟩ := List.mem_flatMap.mp p
    obtain ⟨b, mb, hb⟩ := List.mem_flatMap.mp q
    have := F.within ma ha; have := F.within mb hb
    have := ((List.pairwise_append.mp F.layout.2.1).2.2 a ma b mb).2
    omega
  have eq (s : Side) : (C.crews s).any (·.has t (l.lead t)) = true ↔ t ∈ C.lanes l s := by
    simp [lanes, has]
  have p := eq .producer; have q := eq .consumer
  simp only [crews] at p q
  unfold Plan.side
  by_cases a : t ∈ C.lanes l .producer
  · rw [if_pos (p.mpr a)]; cases s <;> simp [a, sep a]
  · rw [if_neg (mt p.mp a)]; cases s <;> split <;> simp_all

theorem headed (s : Side) (t : Nat) (m : t ∈ C.lanes l s) : C.head l s t ∈ C.lanes l s ∧
    C.mech s (C.head l s t) = C.mech s t := by
  unfold head
  split
  · rename_i w
    obtain ⟨cm, tm⟩ := F.member m
    have al := (F.okCrew cm).2.2.2.2.2 w
    have e : (C.crew s t).elected = false := by simp [Crew.elected, show (C.crew s t).mech = _ from w]
    have hm : l.leader (t / 32) ∈ members l (C.crew s t) := by
      have := F.leader (t / 32)
      simp only [members, e, Bool.false_eq_true, if_false, List.mem_range'_1] at tm ⊢
      omega
    exact ⟨List.mem_flatMap.mpr ⟨_, cm, hm⟩, by unfold mech; rw [F.resolve cm hm]⟩
  · exact ⟨m, rfl⟩

theorem heads (s : Side) (t : Nat) (m : t ∈ C.lanes l s) : C.head l s t ∈ C.lanes l s ∧
    C.head l s (C.head l s t) = C.head l s t := by
  refine ⟨(F.headed s t m).1, ?_⟩
  rw [head, (F.headed s t m).2, head]; split <;> simp [F.leader]

theorem solo (h : C.mech s t ≠ .warps) (u : Nat) (m : u ∈ C.lanes l s) (e : C.head l s u = t) : u = t := by
  have eq := (F.headed s u m).2; rw [e] at eq
  rwa [head, ← eq, if_neg h] at e

theorem count (s : Side) : C.signals s = C.heads l s := by
  unfold signals Plan.heads lanes
  rw [List.countP_flatMap]
  refine congrArg List.sum (List.map_congr_left fun c m => ?_)
  have eq : (members l c).countP (fun t => C.head l s t == t) =
      (members l c).countP (fun t => if c.mech = .warps then l.leader (t / 32) == t else true) := by
    refine List.countP_congr fun t tm => ?_
    by_cases h : c.mech = .warps <;> simp [head, mech, F.resolve m tm, h]
  simp only [Function.comp_apply, eq, Crew.signals]
  split
  · rename_i w
    obtain ⟨a,b,-⟩ := (F.okCrew m).2.2.2.2.2 w
    have e : c.elected = false := by simp [Crew.elected, w]
    simp only [members, e, Bool.false_eq_true, if_false]
    have := elect_one l F.leader (c.lanes / 32) c.first a
    rw [show 32 * (c.lanes / 32) = c.lanes by omega] at this; exact this.symm
  · simp [members, Crew.count]; split <;> simp

theorem produce (h : t ∈ C.lanes l .producer) (m : u ∈ C.lanes l .producer) :
    C.mech .producer u = C.mech .producer t := (F.layout.2.2.2.1 _ (F.member h).1).2.2.2 _ (F.member m).1

theorem producer (h : C.byBytes s = true) : s = .producer := by
  obtain ⟨c, m, e⟩ := List.any_eq_true.mp h
  cases s
  · rfl
  · exact absurd (eq_of_beq e) (F.layout.2.2.2.2 _ m).1

theorem bytes (m : t ∈ C.lanes l s) : C.byBytes s = true ↔ C.mech s t = .tma := by
  constructor
  · intro h
    obtain rfl := F.producer h
    obtain ⟨c, cm, e⟩ := List.any_eq_true.mp h
    exact ((F.layout.2.2.2.1 c cm).2.2.2 _ (F.member m).1).trans (eq_of_beq e)
  · exact fun e => List.any_eq_true.mpr ⟨_, (F.member m).1, beq_iff_eq.mpr e⟩

theorem elected (m : t ∈ C.lanes l .producer) (h : (C.crew .producer t).elected = true) : ∃ u, C.lanes l .producer = [u] := by
  have eq := (F.layout.2.2.2.1 _ (F.member m).1).1 h
  simp only [lanes, show C.crews .producer = _ from eq, List.flatMap_singleton, members, h, if_true]; exact ⟨_, rfl⟩

theorem single (s : Side) (h : C.byBytes s = true) : ∃ t, C.lanes l s = [t] := by
  obtain rfl := F.producer h
  obtain ⟨t, m⟩ := List.exists_mem_of_length_pos (F.crewed .producer)
  exact F.elected m (by simp [Crew.elected, show (C.crew .producer t).mech = _ from (F.bytes m).mp h])


theorem live (h : t ∈ C.lanes l s) : C.view.live (C.part s t) := by
  obtain ⟨m, tm⟩ := F.member h
  obtain ⟨r, e, -⟩ := F.okCrew m
  unfold Cert.View.live part; dsimp only; rw [r, e]
  refine ⟨.head _, ?_⟩
  unfold members at tm; unfold Crew.count; split
  · simp
  · rename_i e; rw [if_neg e, List.mem_range'_1] at tm; omega

theorem covers {p : Cert.Part} {x : Cert.Seat} (m : x ∈ C.view.chan.seats s) (r : x.role = p.role)
    (h : C.view.live p) : ∃ t ∈ C.lanes l s, p = C.part s t := by
  rw [F.seats] at m
  obtain ⟨c, cm, rfl⟩ := List.mem_map.mp m
  obtain ⟨rk, cnt, -⟩ := F.okCrew cm
  obtain ⟨p, a, j⟩ := p
  change c.role = p at r; subst p
  obtain ⟨r, h⟩ := h
  dsimp only at r h; rw [rk, List.mem_singleton] at r; rw [cnt] at h; subst r
  have go : ∀ t ∈ members l c, (if c.elected then 0 else t - c.first) = j → ∃ u ∈ C.lanes l s, (⟨c.role, 0, j⟩ : Cert.Part) = C.part s u :=
    fun t tm e => ⟨t, List.mem_flatMap.mpr ⟨c, cm, tm⟩, by simp [part, F.resolve cm tm, e]⟩
  unfold Crew.count at h
  by_cases e : c.elected = true
  · exact go (l.leader (c.first / 32)) (by simp [members,e]) (by simp [e] at h ⊢; omega)
  · rw [if_neg e] at h
    exact go (c.first + j) (by simp [members, e, List.mem_range'_1]; omega) (by simp [e]; omega)

theorem uniq {s'} (m : t ∈ C.lanes l s) (m' : u ∈ C.lanes l s') (eq : C.part s t = C.part s' u) : s = s' ∧ t = u := by
  obtain ⟨a, b⟩ := F.member m
  obtain ⟨a', b'⟩ := F.member m'
  have e : (C.crew s t).role = (C.crew s' u).role := congrArg Cert.Part.role eq
  have same : s = s' := by
    have p := (List.pairwise_append.mp F.layout.2.1).2.2
    cases s <;> cases s' <;> first | rfl | exact absurd e (p _ a _ a').1 | exact absurd e.symm (p _ a' _ a).1
  subst same
  have p : (C.crews s).Pairwise SeparateCrews := by
    have z := List.pairwise_append.mp F.layout.2.1; cases s; exact z.1; exact z.2.1
  have q := (either p a a').resolve_right (fun h => h.1 e)
  unfold part at eq; dsimp only at eq; rw [← q] at b' eq
  unfold members at b b'; refine ⟨rfl, ?_⟩
  split at b
  · rename_i z; rw [if_pos z] at b'; rw [List.mem_singleton] at b b'; exact b.trans b'.symm
  · rename_i z; rw [if_neg z] at b'; rw [List.mem_range'_1] at b b'; simp [z] at eq; omega

theorem inj (m : t ∈ C.lanes l s) (m' : u ∈ C.lanes l s) (eq : C.part s t = C.part s u) : t = u := (F.uniq m m' eq).2

theorem signal (m : t ∈ C.lanes l s) (p : FencePolicy.Mech → Bool) :
    C.view.chan.signals s (C.part s t).role p = p (C.mech s t) := by
  unfold Cert.Chan.signals
  apply Bool.eq_iff_iff.mpr
  rw [List.any_eq_true]
  constructor
  · rintro ⟨x, xm, h⟩
    rw [F.seats] at xm
    obtain ⟨c, cm, rfl⟩ := List.mem_map.mp xm
    have a : (C.crews s).Pairwise SeparateCrews := by
      have z := List.pairwise_append.mp F.layout.2.1; cases s; exact z.1; exact z.2.1
    have eq := (either a cm (F.member m).1).resolve_right fun q => q.1 (eq_of_beq (Bool.and_eq_true_iff.mp h).1)
    subst c; exact (Bool.and_eq_true_iff.mp h).2
  · exact fun h => ⟨_, F.seat m, Bool.and_eq_true_iff.mpr ⟨beq_self_eq_true _, h⟩⟩

end Fit
end Plan

theorem Plan.Fit.heads_pos {C : Plan} {l T} (F : C.Fit l T) (s : Side) : 0 < C.heads l s := by
  obtain ⟨t, m⟩ := List.exists_mem_of_length_pos (F.crewed s)
  exact List.countP_pos_iff.mpr ⟨_, (F.heads s t m).1, by simp [(F.heads s t m).2]⟩

theorem Plan.Fit.heads_one {C : Plan} {l T} (F : C.Fit l T) {s : Side} (h : C.byBytes s = true) : C.heads l s = 1 := by
  obtain ⟨t, c⟩ := F.single s h
  have := (F.heads s t (by rw [c]; exact .head _)).1
  rw [c, List.mem_singleton] at this
  simp [Plan.heads, c, this]

end Warpdrive.Tier2
