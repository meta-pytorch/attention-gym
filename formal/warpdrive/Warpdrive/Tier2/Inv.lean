import Warpdrive.Tier2.Bridge
import Warpdrive.Tier2.Lane
import Warpdrive.Tier2.Race

/-! # The invariant of every reachable machine state

`Inv` says that each lane is in a state of its table, and that the machine as a whole has a Tier 1
execution behind it (`Core`). Every transition keeps it. -/
namespace Warpdrive.Tier2

variable {C : Plan} {l : Launch} {k : Program}

/-! ## Tables -/

abbrev Tables := Nat → Bool → Array (List Abs)

/-- `T` covers every start state, and what `Plan.step` leads to from its states once their values are told apart. -/
structure Closed (C : Plan) (k : Program) (T : Tables) : Prop where
  start : ∀ t < k.threads, ∀ b, ∃ a ∈ (T t b)[0]?.getD [], a.covers (C.start t b) = true
  step : ∀ t < k.threads, ∀ b pc, ∀ a ∈ (T t b)[pc]?.getD [], ∃ rs, ∀ a' ∈ a.split rs, ∃ next, C.step k t b pc a' = .ok next ∧
    ∀ x ∈ next, ∃ c ∈ (T t b)[x.1]?.getD [], c.covers x.2 = true

theorem closed_sound {split : Array (List Nat)} {T : Tables}
    (h : ∀ t < k.threads, ∀ b, C.closed k t b split (T t b) = true) : Closed C k T := by
  refine ⟨fun t lt b => ?_, fun t lt b pc a m => ?_⟩ <;> have h := h t lt b <;>
    simp only [Plan.closed, Bool.and_eq_true, List.all_eq_true, List.mem_range, List.any_eq_true] at h
  · exact h.1
  · have lt : pc < (T t b).size := by
      apply Classical.byContradiction; intro ge
      rw [Array.getElem?_eq_none (by omega)] at m; cases m
    refine ⟨split[pc]?.getD [], fun a' m' => ?_⟩
    have := h.2 pc lt a m a' m'
    split at this
    · cases this
    · rename_i next e
      simp only [List.all_eq_true, List.any_eq_true] at this
      exact ⟨next, e, this⟩

/-! ## The invariant -/

structure Inv (C : Plan) (k : Program) (l : Launch) (T : Tables) (s : State) (tr : List Event) (gh : Nat → Ghost)
    (cs : Cert.State) (pos : Nat → Nat) (R : Ring) : Prop where
  launch : s.launch = l
  now : s.now = tr.length
  core : Core C l tr s.word s.flight gh cs pos R
  covers : Covers C tr cs pos
  lanes : ∀ t < k.threads, ∃ a ∈ (T t (l.lead t))[(s.lane t).pc]?.getD [], Fits C l s (gh t) t a
  /-- An mbarrier of the channel is untouched or counts its side's lanes. -/
  made : ∀ sd, ∀ i < C.depth, s.word (C.word sd i) = {} ∨ (s.word (C.word sd i)).count = C.heads l sd
  /-- After `bar.sync` they are all initialized. -/
  ready : ∀ t < k.threads, 0 < (s.lane t).syncs → ∀ w ∈ C.words, (s.word w).count ≠ 0
  flew : ∀ f ∈ s.flight, ∀ w ∈ C.words, f.act.word = some w → (s.word w).count ≠ 0

/-- How often a lane with the turns `h` gave a stage back at a `bar.warp.sync`. -/
def Plan.shuts (C : Plan) (h : List Turn) : Nat := h.countP fun x => C.rallies.contains x.1

/-- For a side of warps, each of which signals through its elected lane: what the turns of its lanes say about their stages. -/
structure Joined (C : Plan) (k : Program) (l : Launch) (s : State) (tr : List Event) (gh : Nat → Ghost) (cs : Cert.State)
    (pos : Nat → Nat) (R : Ring) : Prop where
  tally : ∀ sd t, C.mech sd t = .warps → t ∈ C.lanes l sd → R.shut sd t = C.shuts (s.lane t).turns
  stamp : ∀ sd t, C.mech sd t = .warps → t ∈ C.lanes l sd → ∀ x ∈ cs.tr, x.act = .close sd → x.who = C.part sd t →
    ∃ P y, P ++ [y] <+: (s.lane t).turns ∧ C.shuts P = x.epoch ∧ C.rallies.contains y.1 = true ∧
      tr[pos x.time]? = some (.step t (.rally (rallied k (P ++ [y]))))
  /-- The elected lane left the `bar.warp.sync`, so the others reached it. -/
  left : ∀ sd t, C.mech sd t = .warps → t ∈ C.lanes l sd → 1 < (gh t).due →
    (∃ (j : Nat) (P : List Turn), P <+: (s.lane t).turns ∧ C.shuts P = R.shut sd t ∧ tr[j]? = some (.step t (.disperse (rallied k P)))) ∧
    ∀ u ∈ C.lanes l sd, C.mech sd u = .warps → u / 32 = t / 32 → R.shut sd t ≤ R.shut sd u

def Holds (C : Plan) (k : Program) (l : Launch) (T : Tables) (s : State) (tr : List Event) : Prop :=
  ∃ gh cs pos R, Inv C k l T s tr gh cs pos R ∧ Joined C k l s tr gh cs pos R ∧ Grouped C l tr cs pos

/-- The invariant after a step at `bar.warp.sync`. -/
def Met (C : Plan) (k : Program) (l : Launch) (T : Tables) (cs : Cert.State) (pos : Nat → Nat) (s' : State) (tr' : List Event) :
    Prop :=
  ∃ gh' cs' pos' R', Inv C k l T s' tr' gh' cs' pos' R' ∧ Joined C k l s' tr' gh' cs' pos' R' ∧ Ext cs pos cs' pos' ∧
    Calm cs cs'

/-- The invariant after a step that is neither a `bar.warp.sync` nor a warp's signal. -/
def Moved (C : Plan) (k : Program) (l : Launch) (T : Tables) (gh : Nat → Ghost) (cs : Cert.State) (pos : Nat → Nat) (R : Ring)
    (s' : State) (tr' : List Event) : Prop :=
  ∃ gh' cs' pos' R', Inv C k l T s' tr' gh' cs' pos' R' ∧ Grown C cs pos R cs' pos' R' tr'.length ∧ ∀ u, 1 < (gh' u).due → 1 < (gh u).due

variable {T : Tables} {s s' : State} {tr : List Event} {gh gh' : Nat → Ghost} {cs cs' : Cert.State}
  {pos pos' : Nat → Nat} {R R' : Ring}

theorem Inv.count (I : Inv C k l T s tr gh cs pos R) {sd i} (hi : i < C.depth) (h : (s.word (C.word sd i)).count ≠ 0) :
    (s.word (C.word sd i)).count = C.heads l sd := by
  rcases I.made sd i hi with e | e
  · rw [e] at h; exact absurd rfl h
  · exact e

/-- Turns that are none of the plan's leave what is joined. -/
theorem Joined.next (J : Joined C k l s tr gh cs pos R) (F : C.Fit l k.threads) (led : ∀ x ∈ cs.tr, pos x.time < tr.length) {e : Event}
    (turns : ∀ sd u, C.mech sd u = .warps → u ∈ C.lanes l sd → (s'.lane u).turns = (s.lane u).turns ∨
      ∃ y, (s'.lane u).turns = (s.lane u).turns ++ [y] ∧ C.rallies.contains y.1 = false)
    {n} (keep : Grown C cs pos R cs' pos' R' n) (due : ∀ u, 1 < (gh' u).due → 1 < (gh u).due) :
    Joined C k l s' (tr ++ [e]) gh' cs' pos' R' := by
  have pre : ∀ sd u, C.mech sd u = .warps → u ∈ C.lanes l sd → (s.lane u).turns <+: (s'.lane u).turns := fun sd u w m => by
    rcases turns sd u w m with h | ⟨y, h, -⟩ <;> rw [h]
    · exact List.prefix_rfl
    · exact List.prefix_append ..
  have same : ∀ sd u, C.mech sd u = .warps → u ∈ C.lanes l sd →
      C.shuts (s'.lane u).turns = C.shuts (s.lane u).turns := fun sd u w m => by
    rcases turns sd u w m with h | ⟨y, h, n⟩ <;> rw [h]
    rw [Plan.shuts, List.countP_append, List.countP_cons, n]; rfl
  refine ⟨fun sd t w m => ?_, fun sd t w m x xm xa xw => ?_, fun sd t w m d => ?_⟩
  · rw [keep.shut sd t w, same sd t w m]; exact J.tally sd t w m
  · have x0 := keep.closes sd x xm xa (by rw [xw, F.signal m, w]; rfl)
    obtain ⟨P, y, p, c, r, g⟩ := J.stamp sd t w m x x0 xa xw
    exact ⟨P, y, p.trans (pre sd t w m), c, r, by rw [keep.ext.2 x x0, List.getElem?_append_left (led x x0)]; exact g⟩
  · obtain ⟨⟨j, P, p, c, g⟩, a⟩ := J.left sd t w m (due t d)
    rw [keep.shut sd t w]
    exact ⟨⟨j, P, p.trans (pre sd t w m), c, by rw [List.getElem?_append_left (lt_of_get g)]; exact g⟩,
      fun u um uw eq => by rw [keep.shut sd u uw]; exact a u um uw eq⟩

/-- What a barrier operation of lane `t` may do to the channel's mbarriers. -/
structure Moves (C : Plan) (l : Launch) (t : Nat) (s s' : State) : Prop where
  phase : ∀ w ∈ C.words, (s.word w).phase ≤ (s'.word w).phase
  count : ∀ w ∈ C.words, C.initBy.lookup w = some t ∨ (s'.word w).count = (s.word w).count
  keeps : ∀ w ∈ C.words, (s.word w).count ≠ 0 → (s'.word w).count ≠ 0
  made : ∀ sd, ∀ i < C.depth, s'.word (C.word sd i) = {} ∨ (s'.word (C.word sd i)).count = C.heads l sd

theorem Moves.same (I : Inv C k l T s tr gh cs pos R) {t} (h : ∀ w ∈ C.words, s'.word w = s.word w) : Moves C l t s s' :=
  ⟨fun w m => by rw [h w m]; exact Nat.le_refl _, fun w m => .inr (by rw [h w m]), fun w m => by rw [h w m]; exact id,
    fun sd i hi => by rw [h _ (mem_words.mpr ⟨sd, i, hi, rfl⟩)]; exact I.made sd i hi⟩

/-- One lane moved, and the channel's part of the state has been dealt with. -/
theorem Inv.move (I : Inv C k l T s tr gh cs pos R) {e : Event} {t : Nat} {q : Lane} {a : Abs} (ht : t < k.threads)
    (lane : s'.lane = fun u => if u = t then q else s.lane u) (launch : s'.launch = s.launch) (now : s'.now = s.now + 1)
    (core : Core C l (tr ++ [e]) s'.word s'.flight gh' cs' pos' R') (covers : Covers C (tr ++ [e]) cs' pos')
    (gne : ∀ u, u ≠ t → gh' u = gh u) (mv : Moves C l t s s')
    (mem : ∃ c ∈ (T t (l.lead t))[q.pc]?.getD [], c.covers a = true) (fit : Fits C l s' (gh' t) t a)
    (ready : 0 < q.syncs → 0 < (s.lane t).syncs ∨ ∀ w ∈ C.words, (s.word w).count ≠ 0)
    (flew : ∀ f ∈ s'.flight, f ∈ s.flight ∨ ∀ w ∈ C.words, f.act.word = some w → (s.word w).count ≠ 0)
    : Inv C k l T s' (tr ++ [e]) gh' cs' pos' R' := by
  have at_ : s'.lane t = q := by rw [lane]; exact if_pos rfl
  have off : ∀ u, u ≠ t → s'.lane u = s.lane u := fun u h => by rw [lane]; exact if_neg h
  refine ⟨launch.trans I.launch, by rw [now, I.now]; simp, core, covers, ?_, mv.made, ?_, ?_⟩
  · intro u hu
    by_cases eu : u = t
    · subst eu; obtain ⟨c, m, cv⟩ := mem; rw [at_]; exact ⟨c, m, fit.covers cv⟩
    · obtain ⟨b, bm, H⟩ := I.lanes u hu
      rw [off u eu, gne u eu]
      refine ⟨b, bm, by rw [off u eu]; exact H.env,
        fun w m => ⟨(H.seen w m).1, Nat.le_trans (H.seen w m).2 (mv.phase w (H.seen w m).1)⟩, ?_,
        by rw [off u eu]; exact H.synced, by rw [off u eu]; exact H.fenced, H.ghost⟩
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

theorem Inv.next (I : Inv C k l T s tr gh cs pos R) {e : Event} {t : Nat} {q : Lane} {a : Abs} (ht : t < k.threads)
    (lane : s'.lane = fun u => if u = t then q else s.lane u) (launch : s'.launch = s.launch) (now : s'.now = s.now + 1)
    (core : Core C l (tr ++ [e]) s'.word s'.flight gh' cs' pos' R') (covers : Covers C (tr ++ [e]) cs' pos')
    (gne : ∀ u, u ≠ t → gh' u = gh u) (mv : Moves C l t s s')
    (mem : ∃ c ∈ (T t (l.lead t))[q.pc]?.getD [], c.covers a = true) (fit : Fits C l s' (gh' t) t a)
    (ready : 0 < q.syncs → 0 < (s.lane t).syncs ∨ ∀ w ∈ C.words, (s.word w).count ≠ 0)
    (flew : ∀ f ∈ s'.flight, f ∈ s.flight ∨ ∀ w ∈ C.words, f.act.word = some w → (s.word w).count ≠ 0)
    (keep : Grown C cs pos R cs' pos' R' (tr.length + 1)) (due : 1 < (gh' t).due → 1 < (gh t).due) :
    Moved C k l T gh cs pos R s' (tr ++ [e]) := by
  refine ⟨gh', cs', pos', R', I.move ht lane launch now core covers gne mv mem fit ready flew, by simpa using keep, fun u d => ?_⟩
  by_cases eu : u = t
  · subst eu; exact due d
  · rwa [gne u eu] at d

theorem Fits.congr {g g' : Ghost} {t : Nat} {a a' : Abs} (H : Fits C l s g t a) (env : Env.sound l C.size a'.env (s'.lane t))
    (seen : a'.seen = a.seen) (inited : a'.inited = a.inited) (syn : a'.synced = a.synced)
    (fenced : Fenced C a' (s'.lane t)) (ghost : a'.ghost = g')
    (syncs : (s'.lane t).syncs = (s.lane t).syncs)
    (phase : ∀ w ∈ C.words, (s.word w).phase ≤ (s'.word w).phase) (count : ∀ w ∈ C.words, (s'.word w).count = (s.word w).count) :
    Fits C l s' g' t a' :=
  ⟨env, fun w m => by rw [seen] at m; exact ⟨(H.seen w m).1, Nat.le_trans (H.seen w m).2 (phase w (H.seen w m).1)⟩,
    fun w m ib => by rw [inited, count w m]; exact H.inited w m ib, by rw [syn, syncs]; exact H.synced,
    fenced, ghost⟩

/-! ## Local instructions -/

theorem local_sound {t : Nat} {i : Instr} {q : Lane} {a : Abs} {next} {lead : Bool} (W : Window l C.size) (sz : 0 < C.size)
    (L : Local l t i (s.lane t) q) (hl : lead = l.lead t) (hi : k.code[(s.lane t).pc]? = some i)
    (H : Env.sound l C.size a.env (s.lane t)) (Fe : Fenced C a (s.lane t))
    (h : C.step k t lead (s.lane t).pc a = .ok next) :
    ∃ a', (q.pc, a') ∈ next ∧ Env.sound l C.size a'.env q ∧ Fenced C a' q ∧ a'.seen = a.seen ∧ a'.inited = a.inited ∧
    a'.synced = a.synced ∧ a'.ghost = a.ghost ∧ q.syncs = (s.lane t).syncs := by
  by_cases wt : ∃ p x y, i = .wait p x y
  · obtain ⟨p, x, y, rfl⟩ := wt
    cases L
    have : (((s.lane t).put p 0).pc, a.put p (some (.const 0))) ∈ next := by
      obtain ⟨w, -, ⟨-, rfl⟩ | ⟨-, -, v, -, -, -, g, rfl, -⟩⟩ := step_wait hi h <;> exact .head _
    exact ⟨_, this, put_sound H (fun x e => by cases e; rfl), ⟨Fe.1, Fe.2⟩, rfl, rfl, rfl, rfl, rfl⟩
  unfold Plan.step at h
  rw [hi] at h
  cases L with
  | alu =>
    cases h
    exact ⟨_, .head _, put_sound H (Alu.abs_sound W _ (vals_sound sz H _)), ⟨Fe.1, Fe.2⟩, rfl, rfl, rfl, rfl, rfl⟩
  | havoc v =>
    cases h
    obtain ⟨v1, v2, v3, v4, v5, v6, -, -⟩ := v
    exact ⟨_, by rw [v1]; exact .head _, kill_sound H v4, ⟨by rw [v5]; exact Fe.1, by rw [v6]; exact Fe.2⟩, rfl, rfl, rfl, rfl, v2⟩
  | after => cases h; exact ⟨_, .head _, H, ⟨fun _ _ h => (by cases h), Fe.2⟩, rfl, rfl, rfl, rfl, rfl⟩
  | before => cases h; exact ⟨_, .head _, H, ⟨Fe.1, rfl⟩, rfl, rfl, rfl, rfl, rfl⟩
  | named =>
    simp only [bind, Except.bind, pure, Except.pure] at h
    split at h; · cases h
    split at h <;> cases h; exact ⟨_, .head _, H, ⟨Fe.1, Fe.2⟩, rfl, rfl, rfl, rfl, rfl⟩
  | nop => cases h; exact ⟨_, .head _, H, ⟨Fe.1, Fe.2⟩, rfl, rfl, rfl, rfl, rfl⟩
  | app =>
    cases h
    exact ⟨_, .head _, kill_sound H fun r n => if_neg (by simpa using n), ⟨Fe.1, Fe.2⟩, rfl, rfl, rfl, rfl, rfl⟩
  | fetch v =>
    cases h
    obtain ⟨v1, v2, v3, v4, v5, v6, -, -⟩ := v
    exact ⟨_, by dsimp only; rw [v1]; exact .head _, kill_sound H v4,
      ⟨by dsimp only; rw [v5]; exact Fe.1, by dsimp only; rw [v6]; exact Fe.2⟩, rfl, rfl, rfl, rfl, v2⟩
  | meet => cases h; exact ⟨_, .head _, H, ⟨Fe.1, Fe.2⟩, rfl, rfl, rfl, rfl, rfl⟩
  | @steer p b n _ =>
    dsimp only at h
    refine ⟨a, ?_, H, ⟨Fe.1, Fe.2⟩, rfl, rfl, rfl, rfl, rfl⟩
    show (if decide ((s.lane t).reg p ≠ 0) = b then n else (s.lane t).pc + 1, a) ∈ next
    split at h <;> cases h
    · rename_i v hv
      have : (s.lane t).reg p = v := H p _ hv
      rw [this]; exact .head _
    · split
      · exact .head _
      · exact .tail _ (.head _)
  | goto => cases h; exact ⟨_, .head _, H, ⟨Fe.1, Fe.2⟩, rfl, rfl, rfl, rfl, rfl⟩
  | @jump p b u n _ e =>
    dsimp only at h
    split at h; · cases h
    refine ⟨a, ?_, H, ⟨Fe.1, Fe.2⟩, rfl, rfl, rfl, rfl, rfl⟩
    split at h <;> cases h
    · rename_i v hv
      have := H p _ hv; simp only [AVal.holds, Form.holds] at this
      rw [this] at e; rw [if_pos e]; exact .head _
    · exact .head _
  | @fall p b u n _ e =>
    dsimp only at h
    split at h; · cases h
    refine ⟨a, ?_, H, ⟨Fe.1, Fe.2⟩, rfl, rfl, rfl, rfl, rfl⟩
    split at h <;> cases h
    · rename_i v hv
      have := H p _ hv; simp only [AVal.holds, Form.holds] at this
      rw [this] at e; rw [if_neg e]; exact .head _
    · exact .tail _ (.head _)
  | @elect ds p _ _ v e =>
    cases h
    obtain ⟨v1, v2, v3, v4, v5, v6, -, -⟩ := v
    refine ⟨(a.kill (p :: ds)).put p (some (.const (if lead then 1 else 0))), by rw [v1]; exact .head _, ?_,
      ⟨by rw [v5]; exact Fe.1, by rw [v6]; exact Fe.2⟩, rfl, rfl, rfl, rfl, v2⟩
    intro r u hu
    simp only [Abs.put, List.lookup_cons] at hu
    split at hu
    · rename_i q; cases hu
      rw [eq_of_beq q, e, hl]; unfold Launch.lead
      by_cases c : l.leader (t / 32) = t <;> simp [c, AVal.holds, Form.holds]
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
  | commit | cpArrive => exact arrive_word w 1
  | _ => exact ⟨rfl, Nat.le_refl _⟩

/-- An operation on an initialized mbarrier keeps its count. -/
theorem Moves.signal (I : Inv C k l T s tr gh cs pos R) {t}
    (h : ∀ w ∈ C.words, s'.word w = s.word w ∨
      ((s.word w).count ≠ 0 ∧ (s'.word w).count = (s.word w).count ∧ (s.word w).phase ≤ (s'.word w).phase)) :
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
    (if C.words.idxOf (C.word sd i) < C.depth then C.signals .producer else C.signals .consumer) = C.heads l sd := by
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
