import Warpdrive.Tier2.Bridge
import Warpdrive.Tier2.Lane
import Warpdrive.Tier2.Race

/-! # The invariant of every reachable machine state

`Inv` says that each lane is in a state of its table, and that the machine as a whole has a Tier 1
execution behind it (`Core`). Every transition keeps it. -/
namespace Warpdrive.Tier2
open FencePolicy (Mech Side Kind)

variable {C : Plan} {l : Launch} {k : Program}

/-! ## Tables -/

abbrev Tables := Nat → Bool → Array (List Abs)

/-- `T` holds every start state and is closed under `Plan.step`. -/
structure Closed (C : Plan) (k : Program) (T : Tables) : Prop where
  start : ∀ t < k.threads, ∀ b, C.start t b ∈ (T t b)[0]?.getD []
  step : ∀ t < k.threads, ∀ b pc, ∀ a ∈ (T t b)[pc]?.getD [], ∃ next, C.step k t b pc a = .ok next ∧
    ∀ x ∈ next, ∃ rs, x.2.keep rs ∈ (T t b)[x.1]?.getD []

theorem closed_sound {keep : Array (List Nat)} {T : Tables}
    (h : ∀ t < k.threads, C.closed k t true keep (T t true) = true ∧ C.closed k t false keep (T t false) = true) : Closed C k T := by
  have h : ∀ t < k.threads, ∀ b, C.closed k t b keep (T t b) = true := fun t lt b => by
    cases b
    · exact (h t lt).2
    · exact (h t lt).1
  refine ⟨fun t lt b => ?_, fun t lt b pc a m => ?_⟩ <;> have h := h t lt b <;>
    simp only [Plan.closed, Bool.and_eq_true, List.all_eq_true, List.mem_range, List.contains_iff_mem] at h
  · exact h.1
  · have lt : pc < (T t b).size := by
      apply Classical.byContradiction; intro ge
      rw [Array.getElem?_eq_none (by omega)] at m; cases m
    have := h.2 pc lt a m
    split at this
    · cases this
    · rename_i next e
      simp only [List.all_eq_true, List.contains_iff_mem] at this
      exact ⟨next, e, fun x xm => ⟨_, this x xm⟩⟩

/-! ## The invariant -/

structure Inv (C : Plan) (k : Program) (l : Launch) (T : Tables) (s : State) (tr : List Event) (gh : Nat → Ghost)
    (cs : Cert.State) (pos : Nat → Nat) (R : Ring) : Prop where
  launch : s.launch = l
  now : s.now = tr.length
  core : Core C l tr s.word s.flight gh cs pos R
  covers : Covers C tr cs pos
  lanes : ∀ t < k.threads, ∃ a ∈ (T t (l.lead t))[(s.lane t).pc]?.getD [], Fits C l s (gh t) t a
  /-- An mbarrier of the channel is untouched or counts its side's lanes. -/
  made : ∀ sd, ∀ i < C.depth, s.word (C.word sd i) = {} ∨ (s.word (C.word sd i)).count = (C.lanes l sd).length
  /-- After `bar.sync` they are all initialized. -/
  ready : ∀ t < k.threads, 0 < (s.lane t).syncs → ∀ w ∈ C.words, (s.word w).count ≠ 0
  flew : ∀ f ∈ s.flight, ∀ w ∈ C.words, f.act.word = some w → (s.word w).count ≠ 0
  sent : ∀ {w j : Nat} {v : AVal} {x : Nat}, (C.casts.getD w [])[j]? = some v → (s.sent w)[j]? = some x → v.holds l C.size x
  casts : ∀ t < k.threads, t % 32 = 0 → (s.sent (t / 32)).length = (s.lane t).casts

def Holds (C : Plan) (k : Program) (l : Launch) (T : Tables) (s : State) (tr : List Event) : Prop :=
  ∃ gh cs pos R, Inv C k l T s tr gh cs pos R

variable {T : Tables} {s s' : State} {tr : List Event} {gh gh' : Nat → Ghost} {cs cs' : Cert.State} {pos pos' : Nat → Nat} {R R' : Ring}

theorem Inv.count (I : Inv C k l T s tr gh cs pos R) {sd i} (hi : i < C.depth) (h : (s.word (C.word sd i)).count ≠ 0) :
    (s.word (C.word sd i)).count = (C.lanes l sd).length := by
  rcases I.made sd i hi with e | e
  · rw [e] at h; exact absurd rfl h
  · exact e

/-- What a barrier operation of lane `t` may do to the channel's mbarriers. -/
structure Moves (C : Plan) (l : Launch) (t : Nat) (s s' : State) : Prop where
  phase : ∀ w ∈ C.words, (s.word w).phase ≤ (s'.word w).phase
  count : ∀ w ∈ C.words, C.initBy.lookup w = some t ∨ (s'.word w).count = (s.word w).count
  keeps : ∀ w ∈ C.words, (s.word w).count ≠ 0 → (s'.word w).count ≠ 0
  made : ∀ sd, ∀ i < C.depth, s'.word (C.word sd i) = {} ∨ (s'.word (C.word sd i)).count = (C.lanes l sd).length

theorem Moves.same (I : Inv C k l T s tr gh cs pos R) {t} (h : ∀ w ∈ C.words, s'.word w = s.word w) : Moves C l t s s' :=
  ⟨fun w m => by rw [h w m]; exact Nat.le_refl _, fun w m => .inr (by rw [h w m]), fun w m => by rw [h w m]; exact id,
    fun sd i hi => by rw [h _ (mem_words.mpr ⟨sd, i, hi, rfl⟩)]; exact I.made sd i hi⟩

/-- One lane moved, and the channel's part of the state has been dealt with. -/
theorem Inv.next (I : Inv C k l T s tr gh cs pos R) {e : Event} {t : Nat} {q : Lane} {a : Abs} (ht : t < k.threads)
    (lane : s'.lane = fun u => if u = t then q else s.lane u) (launch : s'.launch = s.launch) (now : s'.now = s.now + 1)
    (core : Core C l (tr ++ [e]) s'.word s'.flight gh' cs' pos' R') (covers : Covers C (tr ++ [e]) cs' pos')
    (gne : ∀ u, u ≠ t → gh' u = gh u) (mv : Moves C l t s s')
    (mem : ∃ rs, a.keep rs ∈ (T t (l.lead t))[q.pc]?.getD []) (fit : Fits C l s' (gh' t) t a)
    (ready : 0 < q.syncs → 0 < (s.lane t).syncs ∨ ∀ w ∈ C.words, (s.word w).count ≠ 0)
    (flew : ∀ f ∈ s'.flight, f ∈ s.flight ∨ ∀ w ∈ C.words, f.act.word = some w → (s.word w).count ≠ 0)
    (sent : ∀ {w j : Nat} {v : AVal} {x : Nat}, (C.casts.getD w [])[j]? = some v → (s'.sent w)[j]? = some x → v.holds l C.size x)
    (casts : ∀ u < k.threads, u % 32 = 0 → (s'.sent (u / 32)).length = (s'.lane u).casts) :
    Holds C k l T s' (tr ++ [e]) := by
  have at_ : s'.lane t = q := by rw [lane]; exact if_pos rfl
  have off : ∀ u, u ≠ t → s'.lane u = s.lane u := fun u h => by rw [lane]; exact if_neg h
  refine ⟨gh', cs', pos', R', launch.trans I.launch, by rw [now, I.now]; simp, core, covers, ?_, mv.made, ?_, ?_, sent, casts⟩
  · intro u hu
    by_cases eu : u = t
    · subst eu; obtain ⟨rs, m⟩ := mem; rw [at_]; exact ⟨_, m, fit.keep⟩
    · obtain ⟨b, bm, H⟩ := I.lanes u hu
      rw [off u eu, gne u eu]
      refine ⟨b, bm, by rw [off u eu]; exact H.env, fun w m => ⟨(H.seen w m).1, Nat.le_trans (H.seen w m).2 (mv.phase w (H.seen w m).1)⟩, ?_,
        by rw [off u eu]; exact H.synced, by rw [off u eu]; exact H.casts, by rw [off u eu]; exact H.fenced, H.ghost, H.planned⟩
      intro w m ib
      rcases mv.count w m with h | h
      · rw [ib] at h; exact absurd (Option.some.inj h) eu
      · rw [h]; exact H.inited w m ib
  · intro u hu sy w m
    by_cases eu : u = t
    · subst eu; rw [at_] at sy
      rcases ready sy with h | h
      · exact mv.keeps w m (I.ready _ hu h w m)
      · exact mv.keeps w m (h w m)
    · rw [off u eu] at sy; exact mv.keeps w m (I.ready u hu sy w m)
  · intro f fm w m fw
    rcases flew f fm with h | h
    · exact mv.keeps w m (I.flew f h w m fw)
    · exact mv.keeps w m (h w m fw)

theorem Fits.congr {g g' : Ghost} {t : Nat} {a a' : Abs} (H : Fits C l s g t a) (env : Env.sound l C.size a'.env (s'.lane t))
    (seen : a'.seen = a.seen) (inited : a'.inited = a.inited) (syn : a'.synced = a.synced) (cas : a'.casts = a.casts) (fenced : Fenced C a' (s'.lane t)) (ghost : a'.ghost = g')
    (planned : C.Planned l (t / 32) a'.turns)
    (syncs : (s'.lane t).syncs = (s.lane t).syncs) (casts : (s'.lane t).casts = (s.lane t).casts)
    (phase : ∀ w ∈ C.words, (s.word w).phase ≤ (s'.word w).phase) (count : ∀ w ∈ C.words, (s'.word w).count = (s.word w).count) :
    Fits C l s' g' t a' :=
  ⟨env, fun w m => by rw [seen] at m; exact ⟨(H.seen w m).1, Nat.le_trans (H.seen w m).2 (phase w (H.seen w m).1)⟩,
    fun w m ib => by rw [inited, count w m]; exact H.inited w m ib, by rw [syn, syncs]; exact H.synced, by rw [cas, casts]; exact H.casts, fenced, ghost, planned⟩

/-! ## Local instructions -/

theorem local_sound {t : Nat} {i : Instr} {q : Lane} {a : Abs} {next} {lead : Bool} (W : Window l C.size) (sz : 0 < C.size)
    (L : Local l t i (s.lane t) q) (hl : lead = l.lead t) (hi : k.code[(s.lane t).pc]? = some i)
    (H : Env.sound l C.size a.env (s.lane t)) (Fe : Fenced C a (s.lane t))
    (Pl : C.Planned l (t / 32) a.turns) (h : C.step k t lead (s.lane t).pc a = .ok next) :
    ∃ a', (q.pc, a') ∈ next ∧ Env.sound l C.size a'.env q ∧ Fenced C a' q ∧ a'.seen = a.seen ∧ a'.inited = a.inited ∧ a'.synced = a.synced ∧ a'.casts = a.casts ∧
      a'.ghost = a.ghost ∧ C.Planned l (t / 32) a'.turns ∧ q.syncs = (s.lane t).syncs ∧ q.casts = (s.lane t).casts := by
  by_cases wt : ∃ p x y, i = .wait p x y
  · obtain ⟨p, x, y, rfl⟩ := wt
    cases L
    have : (((s.lane t).put p 0).pc, a.put p (some (.const 0))) ∈ next := by
      obtain ⟨w, -, ⟨-, rfl⟩ | ⟨-, -, v, -, -, -, g, rfl, -⟩⟩ := step_wait hi h <;> exact .head _
    exact ⟨_, this, put_sound H (fun x e => by cases e; rfl), ⟨Fe.1, Fe.2⟩, rfl, rfl, rfl, rfl, rfl, Pl, rfl, rfl⟩
  unfold Plan.step at h
  rw [hi] at h
  cases L with
  | alu =>
    cases h
    exact ⟨_, .head _, put_sound H (Alu.abs_sound W _ (vals_sound sz H _)), ⟨Fe.1, Fe.2⟩, rfl, rfl, rfl, rfl, rfl, Pl, rfl, rfl⟩
  | havoc v =>
    cases h
    obtain ⟨v1, v2, v3, v4, v5, v6, v7⟩ := v
    exact ⟨_, by rw [v1]; exact .head _, kill_sound H v4, ⟨by rw [v5]; exact Fe.1, by rw [v6, v7]; exact Fe.2⟩, rfl, rfl, rfl, rfl, rfl, Pl, v2, v3⟩
  | after => cases h; exact ⟨_, .head _, H, ⟨fun _ _ h => (by cases h), Fe.2⟩, rfl, rfl, rfl, rfl, rfl, Pl, rfl, rfl⟩
  | before => cases h; exact ⟨_, .head _, H, ⟨Fe.1, rfl, Fe.2.2⟩, rfl, rfl, rfl, rfl, rfl, Pl, rfl, rfl⟩
  | nop => cases h; exact ⟨_, .head _, H, ⟨Fe.1, Fe.2⟩, rfl, rfl, rfl, rfl, rfl, Pl, rfl, rfl⟩
  | meet =>
    obtain ⟨e, rfl⟩ := step_meet hi (show C.step k t lead (s.lane t).pc a = .ok next by unfold Plan.step; rw [hi]; exact h)
    exact ⟨_, .head _, H, ⟨Fe.1, Fe.2.1, congrArg (· ++ _) Fe.2.2⟩, rfl, rfl, rfl, rfl, rfl, Pl.snoc (g := .const 1) e, rfl, rfl⟩
  | @steer p b n _ =>
    obtain ⟨g, hg, e, m⟩ := step_steer (l := l) hi (show C.step k t lead (s.lane t).pc a = .ok next by unfold Plan.step; rw [hi]; exact h)
    have v := (show Knows l C.size (a.env.lookup p) ((s.lane t).reg p) from H p).sym_sound (Option.bind_eq_some.mp hg)
    rw [v]
    exact ⟨_, m, H, ⟨Fe.1, Fe.2.1, congrArg (· ++ _) Fe.2.2⟩, rfl, rfl, rfl, rfl, rfl, Pl.snoc e, rfl, rfl⟩
  | goto => cases h; exact ⟨_, .head _, H, ⟨Fe.1, Fe.2⟩, rfl, rfl, rfl, rfl, rfl, Pl, rfl, rfl⟩
  | @jump p b u n _ e =>
    dsimp only at h
    split at h; · cases h
    refine ⟨a, ?_, H, ⟨Fe.1, Fe.2⟩, rfl, rfl, rfl, rfl, rfl, Pl, rfl, rfl⟩
    split at h <;> cases h
    · rename_i v hv
      have := H p _ hv; simp only [AVal.holds] at this
      rw [this] at e; rw [if_pos e]; exact .head _
    · exact .head _
  | @fall p b u n _ e =>
    dsimp only at h
    split at h; · cases h
    refine ⟨a, ?_, H, ⟨Fe.1, Fe.2⟩, rfl, rfl, rfl, rfl, rfl, Pl, rfl, rfl⟩
    split at h <;> cases h
    · rename_i v hv
      have := H p _ hv; simp only [AVal.holds] at this
      rw [this] at e; rw [if_neg e]; exact .head _
    · exact .tail _ (.head _)
  | @elect ds p _ _ v e =>
    cases h
    obtain ⟨v1, v2, v3, v4, v5, v6, v7⟩ := v
    refine ⟨(a.kill (p :: ds)).put p (some (.const (if lead then 1 else 0))), by rw [v1]; exact .head _, ?_,
      ⟨by rw [v5]; exact Fe.1, by rw [v6, v7]; exact Fe.2⟩, rfl, rfl, rfl, rfl, rfl, Pl, v2, v3⟩
    intro r u hu
    simp only [Abs.put, List.lookup_cons] at hu
    split at hu
    · rename_i q; cases hu
      rw [eq_of_beq q, e, hl]; unfold Launch.lead
      by_cases c : l.leader (t / 32) = t <;> simp [c, AVal.holds]
    · exact kill_sound (a := a) H v4 r u hu
  | timeout => exact absurd ⟨_, _, _, rfl⟩ wt

/-! ## Barrier words -/

theorem settle_count (w : Word) : w.settle.count = w.count := by unfold Word.settle; split <;> rfl
theorem settle_phase (w : Word) : w.phase ≤ w.settle.phase := by unfold Word.settle; split <;> simp

theorem arrive_word (w : Word) (n : Nat) : (w.arrive n).count = w.count ∧ w.phase ≤ (w.arrive n).phase :=
  ⟨settle_count _, settle_phase { w with arrived := w.arrived + n }⟩
theorem expect_word (w : Word) (n : Nat) : (w.expect n).count = w.count ∧ w.phase ≤ (w.expect n).phase :=
  ⟨settle_count _, settle_phase { w with arrived := w.arrived + 1, debt := w.debt + n }⟩
theorem land_word (w : Word) (a : Act) : (w.land a).count = w.count ∧ w.phase ≤ (w.land a).phase := by
  cases a with
  | copy a n _ => exact ⟨settle_count _, settle_phase { w with debt := w.debt - n }⟩
  | commit => exact arrive_word w 1
  | _ => exact ⟨rfl, Nat.le_refl _⟩

/-- An operation on an initialized mbarrier keeps its count. -/
theorem Moves.signal (I : Inv C k l T s tr gh cs pos R) {t}
    (h : ∀ w ∈ C.words, s'.word w = s.word w ∨ ((s.word w).count ≠ 0 ∧ (s'.word w).count = (s.word w).count ∧ (s.word w).phase ≤ (s'.word w).phase)) :
    Moves C l t s s' ∧ (∀ w ∈ C.words, (s'.word w).count = (s.word w).count) := by
  have cnt : ∀ w ∈ C.words, (s'.word w).count = (s.word w).count := fun w m => by
    rcases h w m with h | ⟨-, h, -⟩
    · rw [h]
    · exact h
  refine ⟨⟨fun w m => ?_, fun w m => .inr (cnt w m), fun w m => by rw [cnt w m]; exact id, fun sd i hi => ?_⟩, cnt⟩
  · rcases h w m with h | ⟨-, -, h⟩
    · rw [h]; exact Nat.le_refl _
    · exact h
  · have m : C.word sd i ∈ C.words := mem_words.mpr ⟨sd, i, hi, rfl⟩
    rcases h _ m with h | ⟨h, h', -⟩
    · rw [h]; exact I.made sd i hi
    · exact .inr (h'.trans (I.count hi h))

theorem initial_count (F : C.Fit l k.threads) {sd i} (hi : i < C.depth) :
    (if C.words.idxOf (C.word sd i) < C.depth then C.crew .producer else C.crew .consumer).count = (C.lanes l sd).length := by
  rw [← F.count]
  have len : ((List.range C.depth).map (C.word .producer)).length = C.depth := by simp
  unfold Plan.words
  rw [List.idxOf_append]
  cases sd with
  | producer =>
    have m : C.word .producer i ∈ (List.range C.depth).map (C.word .producer) := List.mem_map.mpr ⟨i, List.mem_range.mpr hi, rfl⟩
    rw [if_pos m, if_pos (by have := List.idxOf_lt_length m; omega)]
  | consumer =>
    have m : C.word .consumer i ∉ (List.range C.depth).map (C.word .producer) := fun h => by
      obtain ⟨j, hj, e⟩ := List.mem_map.mp h
      exact absurd (F.word_inj (List.mem_range.mp hj) hi e).1 (by simp)
    rw [if_neg m, if_neg (by omega)]

end Warpdrive.Tier2
