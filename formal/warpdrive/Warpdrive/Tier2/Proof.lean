import Warpdrive.Tier2.Inv
import Warpdrive.Tier2.Ptx

/-! # `Plan.check` is sound

`wdcheck_sound` is the theorem behind a `verified` line of `wdcheck`: the PTX text decodes, no reachable
state is undefined (V1), and conflicting accesses of the channel's cells are ordered (V2). -/
namespace Warpdrive.Tier2
open FencePolicy (Mech Side Kind)

variable {C : Plan} {l : Launch} {k : Program} {T : Tables}

/-! ## The start -/

theorem start_good (F : C.Fit l k.threads) :
    Good (C.shape l) ⟨fun _ _ => 0, fun _ _ => 0, fun _ _ _ => 0, fun _ _ => {}, fun _ _ => [], none⟩ := by
  refine ⟨F.depth, F.nodup, F.single, fun _ _ _ => .inl rfl, by simp, fun _ _ _ _ _ _ _ => by simp [laps_zero], fun s i hi => ?_⟩
  obtain ⟨b, bm⟩ := List.exists_mem_of_length_pos (F.crewed s)
  refine ⟨fun _ _ => by simp [laps_zero], ⟨b, bm, rfl⟩, ?_⟩
  cases m : (C.shape l).mech s with
  | threads => simp [laps_zero, List.countP_eq_zero]
  | umma => simp [laps_zero]
  | tma => simp [laps_zero]
  | warps =>
    have m : (C.crew s).mech = .warps := m
    cases s
    · rcases F.produces with h | h <;> rw [show (C.crew .producer).mech = C.producer.mech from rfl, h] at m <;> cases m
    · rcases F.consumes with h | h <;> rw [show (C.crew .consumer).mech = C.consumer.mech from rfl, h] at m <;> cases m

theorem start_holds (F : C.Fit l k.threads) (H : Closed C k T) {q : Nat → Lane}
    (q0 : ∀ t, (q t).pc = 0 ∧ (q t).syncs = 0 ∧ (q t).casts = 0 ∧ (q t).waited = [] ∧ (q t).loaded = false ∧ (q t).turns = []) :
    Holds C k l T { launch := l, lane := q } [] := by
  refine ⟨fun t => (C.start t (l.lead t)).ghost, C.view.init, id, _, rfl, rfl,
    ⟨Log.nil, start_good F, fun _ _ _ => rfl, fun _ _ _ => .refl _, by simp, .init, ?_, ?_, fun _ => rfl, by simp [Plan.start], by simp, ?_, ?_, ?_⟩,
    ?_, ?_, fun _ _ _ => .inl rfl, ?_, by simp, by simp, ?_⟩
  · intro s t m
    refine ⟨?_, rfl, .inl ⟨rfl, by have := F.depth; show 0 < _; omega⟩, by simp [Plan.start], fun _ => ⟨rfl, rfl, rfl⟩⟩
    have lv : C.view.live (C.part s t) := by
      obtain ⟨a, b⟩ := F.live s
      refine ⟨?_, ?_⟩
      · show 0 ∈ (C.view.role (C.crew s).role).ranks; rw [a]; exact .head _
      · show _ < (C.view.role (C.crew s).role).lanes; rw [b]; exact F.within m
    simp only [Cert.View.init, if_pos lv, Plan.start, F.side.mp m]; rfl
  · intro t _ _; rfl
  · constructor <;> simp [Cert.View.init]
  · intro t m _ h; simp at h
  · intro _ t _; exact Nat.zero_le _
  · intro i t a h; simp at h
  · intro t ht
    refine ⟨C.start t (l.lead t), by show _ ∈ (T t _)[(q t).pc]?.getD []; rw [(q0 t).1]; exact H.start t ht _, ?_⟩
    exact ⟨fun _ _ h => by simp [Plan.start] at h, by simp [Plan.start], by simp [Plan.start], by simp [Plan.start, (q0 t).2.1],
      .inl (by simp [Plan.start, (q0 t).2.2.1]), ⟨fun _ => by simp [(q0 t).2.2.2.1], by simp [Plan.start, (q0 t).2.2.2.2]⟩, rfl, .nil⟩
  · intro t _ h; simp [(q0 t).2.1] at h
  · intro t _ _; simp [(q0 t).2.2.1]

/-! ## The steps -/

variable {s s' : State} {tr : List Event} {gh gh' : Nat → Ghost} {cs cs' : Cert.State} {pos pos' : Nat → Nat} {R R' : Ring}

theorem quiet_core (I : Inv C k l T s tr gh cs pos R) (F : C.Fit l k.threads) (t : Nat) {a : Act} (nt : ¬ C.Touches a) (as : a.async = false)
    (nw : a.word = none) (np : ∀ w c, a = .pass w c → c = (s.word w).phase) {word : Nat → Word}
    (same : ∀ w ∈ C.words, (word w).phase = (s.word w).phase ∧ (word w).arrived = (s.word w).arrived ∧ (word w).debt = (s.word w).debt) :
    ∃ R', Core C l (tr ++ [.step t a]) word s.flight gh cs pos R' ∧ Covers C (tr ++ [.step t a]) cs pos := by
  obtain ⟨R', B⟩ := I.core.event F t a (word' := word) (gh' := gh) (by simp [nw]) (fun w c e s i hi q => by rw [np w c e]; exact Nat.le_refl _)
    (fun s i hi => same _ (mem_words.mpr ⟨s, i, hi, rfl⟩)) (fun _ _ _ => rfl)
  rw [as] at B
  have V : Covers C tr cs pos := I.covers
  exact ⟨R', B, V.step .refl fun h => absurd h nt⟩

theorem untouched {a : Act} (h : ∀ c, ¬ a.accesses c) : ¬ C.Touches a := fun ⟨c, _, x⟩ => h c x

/-- The lane whose turn it is, its abstract state and what the checker computed from it. -/
theorem Inv.lane (I : Inv C k l T s tr gh cs pos R) (H : Closed C k T) {t} (ht : t < k.threads) :
    ∃ a next, Fits C l s (gh t) t a ∧ C.step k t (l.lead t) (s.lane t).pc a = .ok next ∧
      ∀ {n a'}, (n, a') ∈ next → ∃ rs, a'.keep rs ∈ (T t (l.lead t))[n]?.getD [] := by
  obtain ⟨a, am, fit⟩ := I.lanes t ht
  obtain ⟨next, e, h⟩ := H.step t ht _ _ a am
  exact ⟨a, next, fit, e, fun m => h _ m⟩

section
variable (I : Inv C k l T s tr gh cs pos R) (F : C.Fit l k.threads) (D : Domain C.size C.bytes C.spans l) (sz : 0 < C.size)

/-- Casts of lanes that do not broadcast now. -/
theorem Inv.casts_keep (I : Inv C k l T s tr gh cs pos R) {t q} (lane : s'.lane = fun u => if u = t then q else s.lane u) (sent : s'.sent = s.sent)
    (h : q.casts = (s.lane t).casts) : ∀ u < k.threads, u % 32 = 0 → (s'.sent (u / 32)).length = (s'.lane u).casts := by
  intro u hu z
  rw [sent, lane, I.casts u hu z]; dsimp only
  split
  · rename_i e; rw [e, h]
  · rfl

include I F D sz

theorem step_loc {t i q} (H : Closed C k T) (ht : t < k.threads) (hi : k.code[(s.lane t).pc]? = some i) (L : Local s.launch t i (s.lane t) q) :
    Holds C k l T (s.move t q) (tr ++ [.step t .quiet]) := by
  obtain ⟨a, next, fit, e, mem⟩ := I.lane H ht
  rw [I.launch] at L
  obtain ⟨a', m, env, fe, h1, h2, h3, h4, h5, pl, h6, h7⟩ := local_sound ⟨D.aligned, D.fits⟩ sz L rfl hi fit.env fit.fenced fit.planned e
  obtain ⟨R', B, V⟩ := quiet_core I F t (a := .quiet) (word := s.word) (untouched fun c => by cases c <;> exact id) rfl rfl (by simp) (fun _ _ => ⟨rfl, rfl, rfl⟩)
  exact I.next ht rfl rfl rfl B V (fun _ _ => rfl) (.same I fun _ _ => rfl) (mem m)
    (fit.congr (by simpa [State.move] using env) h1 h2 h3 h4 (by simpa [State.move] using fe) (h5.trans fit.ghost) pl (by simpa [State.move] using h6) (by simpa [State.move] using h7)
      (fun _ _ => Nat.le_refl _) fun _ _ => rfl)
    (fun h => .inl (h6 ▸ h)) (fun f fm => .inl fm) I.sent (I.casts_keep rfl rfl h7)

omit D sz in
theorem step_sync {t} (H : Closed C k T) (ht : t < k.threads) (hi : k.code[(s.lane t).pc]? = some .sync)
    (all : ∀ u < k.threads, (s.lane t).syncs < (s.lane u).syncs ∨ ((s.lane u).syncs = (s.lane t).syncs ∧ k.code[(s.lane u).pc]? = some .sync)) :
    Holds C k l T (s.move t { s.lane t with pc := (s.lane t).pc + 1, syncs := (s.lane t).syncs + 1 }) (tr ++ [.step t .quiet]) := by
  have made : 0 < (s.lane t).syncs ∨ ∀ w ∈ C.words, (s.word w).count ≠ 0 := by
    refine (Nat.eq_zero_or_pos _).symm.imp id fun z w m => ?_
    obtain ⟨u, hu, ib⟩ := F.inits w m
    by_cases p : 0 < (s.lane u).syncs
    · exact I.ready u hu p w m
    · have pc := ((all u hu).resolve_left (by omega)).2
      obtain ⟨a, next, fit, e, -⟩ := I.lane H hu
      unfold Plan.step at e; rw [pc] at e; dsimp only at e
      split at e
      · rename_i c
        have ns : a.synced = false := eq_false_of_ne_true fun h => p (fit.synced.mp h)
        simp only [ns, Bool.false_or, List.all_eq_true, Bool.or_eq_true, decide_eq_true_eq, List.contains_iff_mem] at c
        exact (fit.inited w m ib).mp ((c w m).resolve_left fun h => h ib)
      · cases e
  obtain ⟨a, next, fit, e, mem⟩ := I.lane H ht
  obtain ⟨R', B, V⟩ := quiet_core I F t (a := .quiet) (word := s.word) (untouched fun c => by cases c <;> exact id) rfl rfl (by simp) (fun _ _ => ⟨rfl, rfl, rfl⟩)
  unfold Plan.step at e; rw [hi] at e; dsimp only at e
  split at e <;> cases e
  refine I.next (a := { a with synced := true }) ht rfl rfl rfl B V (fun _ _ => rfl) (.same I fun _ _ => rfl) (mem (.head _)) ?_ (fun _ => made) (fun f fm => .inl fm) I.sent
    (I.casts_keep rfl rfl rfl)
  exact ⟨by simpa [State.move] using fit.env, fit.seen, fit.inited, by simp [State.move], by simpa [State.move] using fit.casts, 
    ⟨by simpa [State.move] using fit.fenced.1, by simpa [State.move] using fit.fenced.2⟩, fit.ghost, fit.planned⟩

omit D sz in
theorem step_send {t d x} (H : Closed C k T) (ht : t < k.threads) (hi : k.code[(s.lane t).pc]? = some (.cast d x)) (z : t % 32 = 0) :
    Holds C k l T { s.move t { (s.lane t).put d ((s.lane t).reg x) with casts := (s.lane t).casts + 1 } with
      sent := fun w => if w = t / 32 then s.sent w ++ [(s.lane t).reg x] else s.sent w } (tr ++ [.step t .quiet]) := by
  obtain ⟨a, next, fit, e, mem⟩ := I.lane H ht
  obtain ⟨R', B, V⟩ := quiet_core I F t (a := .quiet) (word := s.word) (untouched fun c => by cases c <;> exact id) rfl rfl (by simp) (fun _ _ => ⟨rfl, rfl, rfl⟩)
  have len := I.casts t ht z
  have casts : ∀ u < k.threads, u % 32 = 0 → ((fun w => if w = t / 32 then s.sent w ++ [(s.lane t).reg x] else s.sent w) (u / 32)).length =
      ((fun u => if u = t then { (s.lane t).put d ((s.lane t).reg x) with casts := (s.lane t).casts + 1 } else s.lane u) u).casts := by
    intro u hu zu
    by_cases e : u = t
    · subst e; simp [len]
    · have : u / 32 ≠ t / 32 := by omega
      simp only [if_neg e, if_neg this]; exact I.casts u hu zu
  have sent : ∀ (new : ∀ v, (C.casts.getD (t / 32) [])[(s.lane t).casts]? = some v → v.holds l C.size ((s.lane t).reg x)) {w j : Nat} {v : AVal} {y : Nat},
      (C.casts.getD w [])[j]? = some v → ((fun w => if w = t / 32 then s.sent w ++ [(s.lane t).reg x] else s.sent w) w)[j]? = some y → v.holds l C.size y := by
    intro new w j v y hv hy
    dsimp only at hy; split at hy
    · rename_i ew; subst ew
      rcases at_snoc.mp hy with hy | ⟨rfl, rfl⟩
      · exact I.sent hv hy
      · rw [len] at hv; exact new v hv
    · exact I.sent hv hy
  unfold Plan.step at e; rw [hi] at e; dsimp only at e
  split at e
  · rename_i none
    cases e
    have ge := List.getElem?_eq_none_iff.mp none
    have q : (C.casts.getD (t / 32) []).length ≤ (s.lane t).casts := by rcases fit.casts with h | h <;> omega
    refine I.next (a := a.put d Option.none) ht rfl rfl rfl B V (fun _ _ => rfl) (.same I fun _ _ => rfl) (mem (.head _)) ?_ (fun h => .inl h) (fun f fm => .inl fm)
      (sent fun v hv => by rw [List.getElem?_eq_none q] at hv; cases hv) casts
    exact ⟨by simpa [State.move] using put_sound (a := a) (d := d) (v := Option.none) fit.env (fun _ h => by cases h), fit.seen, fit.inited,
      by simpa [State.move] using fit.synced, .inr ⟨ge, by simp only [State.move, if_true]; omega⟩,
      ⟨by simpa [State.move] using fit.fenced.1, by simpa [State.move] using fit.fenced.2⟩, fit.ghost, fit.planned⟩
  · rename_i v hv
    split at e; · cases e
    rename_i c
    cases e
    have c : a.env.lookup x = some v := by simpa [z] using c
    have eq : a.casts = (s.lane t).casts := by
      have := lt_of_get hv; rcases fit.casts with h | h <;> omega
    have val := fit.env x v c
    refine I.next (a := { a.put d (some v) with casts := a.casts + 1 }) ht rfl rfl rfl B V (fun _ _ => rfl) (.same I fun _ _ => rfl) (mem (.head _)) ?_ (fun h => .inl h) (fun f fm => .inl fm)
      (sent fun v' hv' => by rw [← eq, hv] at hv'; cases hv'; exact val) casts
    exact ⟨by simpa [State.move] using put_sound (a := a) (d := d) (v := some v) fit.env (fun _ h => by cases h; exact val), fit.seen, fit.inited,
      by simpa [State.move] using fit.synced, .inl (by simp [State.move, eq]),
      ⟨by simpa [State.move] using fit.fenced.1, by simpa [State.move] using fit.fenced.2⟩, fit.ghost, fit.planned⟩

omit D sz in
theorem step_recv {t d x v} (H : Closed C k T) (ht : t < k.threads) (hi : k.code[(s.lane t).pc]? = some (.cast d x)) (nz : t % 32 ≠ 0)
    (got : (s.sent (t / 32))[(s.lane t).casts]? = some v) :
    Holds C k l T (s.move t { (s.lane t).put d v with casts := (s.lane t).casts + 1 }) (tr ++ [.step t .quiet]) := by
  obtain ⟨a, next, fit, e, mem⟩ := I.lane H ht
  obtain ⟨R', B, V⟩ := quiet_core I F t (a := .quiet) (word := s.word) (untouched fun c => by cases c <;> exact id) rfl rfl (by simp) (fun _ _ => ⟨rfl, rfl, rfl⟩)
  have casts : ∀ u < k.threads, u % 32 = 0 → (s.sent (u / 32)).length =
      ((fun u => if u = t then { (s.lane t).put d v with casts := (s.lane t).casts + 1 } else s.lane u) u).casts := by
    intro u hu zu
    have : u ≠ t := by rintro rfl; exact nz zu
    simp only [if_neg this]; exact I.casts u hu zu
  unfold Plan.step at e; rw [hi] at e; dsimp only at e
  split at e
  · rename_i none
    cases e
    have ge := List.getElem?_eq_none_iff.mp none
    refine I.next (a := a.put d Option.none) ht rfl rfl rfl B V (fun _ _ => rfl) (.same I fun _ _ => rfl) (mem (.head _)) ?_ (fun h => .inl h) (fun f fm => .inl fm) I.sent casts
    exact ⟨by simpa [State.move] using put_sound (a := a) (d := d) (v := Option.none) fit.env (fun _ h => by cases h), fit.seen, fit.inited,
      by simpa [State.move] using fit.synced, .inr ⟨ge, by simp only [State.move, if_true]; rcases fit.casts with h | h <;> omega⟩,
      ⟨by simpa [State.move] using fit.fenced.1, by simpa [State.move] using fit.fenced.2⟩, fit.ghost, fit.planned⟩
  · rename_i u hu
    split at e; · cases e
    cases e
    have eq : a.casts = (s.lane t).casts := by
      have := lt_of_get hu; rcases fit.casts with h | h <;> omega
    refine I.next (a := { a.put d (some u) with casts := a.casts + 1 }) ht rfl rfl rfl B V (fun _ _ => rfl) (.same I fun _ _ => rfl) (mem (.head _)) ?_ (fun h => .inl h) (fun f fm => .inl fm) I.sent casts
    exact ⟨by simpa [State.move] using put_sound (a := a) (d := d) (v := some u) fit.env (fun _ h => by cases h; exact I.sent (eq ▸ hu) got), fit.seen, fit.inited,
      by simpa [State.move] using fit.synced, .inl (by simp [State.move, eq]),
      ⟨by simpa [State.move] using fit.fenced.1, by simpa [State.move] using fit.fenced.2⟩, fit.ghost, fit.planned⟩

theorem step_made {t x n} (H : Closed C k T) (ht : t < k.threads) (hi : k.code[(s.lane t).pc]? = some (.init x n)) :
    Holds C k l T ((s.move t { s.lane t with pc := (s.lane t).pc + 1 }).set (x.off s.launch t (s.lane t)) { count := n.eval s.launch t (s.lane t) })
      (tr ++ [.step t (.init (x.off s.launch t (s.lane t)))]) := by
  obtain ⟨a, next, fit, e, mem⟩ := I.lane H ht
  have W : Window l C.size := ⟨D.aligned, D.fits⟩
  obtain ⟨w, hw, c⟩ := step_init hi e
  obtain ⟨hw, ap, -⟩ := barrier_sound W sz fit.env hw
  rw [I.launch, (offset_sound W sz fit.env hw).2.1]
  have nt : ¬ C.Touches (.init w) := by
    rintro ⟨c, hc, h⟩; cases c
    · exact apart_misses ap h hc
    · exact h
  rcases c with ⟨f, rfl⟩ | ⟨m, ns, ni, ib, hn, rfl⟩
  · have same : ∀ u ∈ C.words, ((s.move t { s.lane t with pc := (s.lane t).pc + 1 }).set w { count := n.eval l t (s.lane t) }).word u = s.word u := by
      intro u um; obtain ⟨sd, i, hi, rfl⟩ := mem_words.mp um
      exact if_neg fun h => free_ne f sd i hi h.symm
    obtain ⟨R', B, V⟩ := quiet_core I F t (a := .init _) (word := ((s.move t { s.lane t with pc := (s.lane t).pc + 1 }).set w { count := n.eval l t (s.lane t) }).word)
      nt rfl rfl (by simp) (fun u um => by rw [same u um]; exact ⟨rfl, rfl, rfl⟩)
    exact I.next ht rfl rfl rfl B V (fun _ _ => rfl) (.same I same) (mem (.head _))
      (fit.congr (by simpa [State.move, State.set] using fit.env) rfl rfl rfl rfl
        ⟨by simpa [State.move, State.set] using fit.fenced.1, by simpa [State.move, State.set] using fit.fenced.2⟩ fit.ghost fit.planned (by simp [State.move, State.set]) (by simp [State.move, State.set])
        (fun u um => by rw [same u um]; exact Nat.le_refl _) fun u um => by rw [same u um])
      (fun h => .inl h) (fun f fm => .inl fm) I.sent (I.casts_keep rfl rfl rfl)
  · obtain ⟨sd, i, hi, rfl⟩ := mem_words.mp m
    rw [number_sound sz fit.env hn, initial_count F hi]
    have z : s.word (C.word sd i) = {} := (I.made sd i hi).resolve_right fun h => by
      refine ni ((fit.inited _ m ib).mpr ?_)
      rw [h]; exact Nat.ne_of_gt (F.crewed sd)
    have at_ : ∀ u, ((s.move t { s.lane t with pc := (s.lane t).pc + 1 }).set (C.word sd i) { count := (C.lanes l sd).length }).word u =
      if u = C.word sd i then { count := (C.lanes l sd).length } else s.word u := fun _ => rfl
    have same : ∀ u, u ≠ C.word sd i → ((s.move t { s.lane t with pc := (s.lane t).pc + 1 }).set (C.word sd i) { count := (C.lanes l sd).length }).word u = s.word u :=
      fun u h => if_neg h
    obtain ⟨R', B, V⟩ := quiet_core I F t (a := .init _) (word := ((s.move t { s.lane t with pc := (s.lane t).pc + 1 }).set (C.word sd i) { count := (C.lanes l sd).length }).word)
      nt rfl rfl (by simp) (fun u um => by
        rw [at_]; split
        · rename_i e; rw [e, z]; exact ⟨rfl, rfl, rfl⟩
        · exact ⟨rfl, rfl, rfl⟩)
    have mv : Moves C l t s ((s.move t { s.lane t with pc := (s.lane t).pc + 1 }).set (C.word sd i) { count := (C.lanes l sd).length }) := by
      refine ⟨fun u um => ?_, fun u um => ?_, fun u um h => ?_, fun sd' i' hi' => ?_⟩
      · rw [at_]; split
        · rename_i e; rw [e, z]; exact Nat.le_refl _
        · exact Nat.le_refl _
      · by_cases e : u = C.word sd i
        · exact .inl (e ▸ ib)
        · exact .inr (by rw [same u e])
      · rw [at_]; split
        · exact Nat.ne_of_gt (F.crewed sd)
        · exact h
      · rw [at_]; split
        · rename_i e; obtain ⟨rfl, rfl⟩ := F.word_inj hi' hi e; exact .inr rfl
        · exact I.made sd' i' hi'
    refine I.next (a := { a with inited := C.words.filter fun v => v = C.word sd i || a.inited.contains v }) ht rfl rfl rfl B V (fun _ _ => rfl) mv (mem (.head _)) ?_ (fun h => .inl h)
      (fun f fm => .inl fm) I.sent (I.casts_keep rfl rfl rfl)
    refine ⟨by simpa [State.move, State.set] using fit.env, fun u um => ⟨(fit.seen u um).1, Nat.le_trans (fit.seen u um).2 (mv.phase u (fit.seen u um).1)⟩, ?_,
      by simpa [State.move, State.set] using fit.synced, by simpa [State.move, State.set] using fit.casts,
      ⟨by simpa [State.move, State.set] using fit.fenced.1, by simpa [State.move, State.set] using fit.fenced.2⟩, fit.ghost, fit.planned⟩
    intro u um ub
    simp only [List.mem_filter, um, true_and, Bool.or_eq_true, decide_eq_true_eq, List.contains_iff_mem]
    rw [at_]; split
    · rename_i e; exact ⟨fun _ => Nat.ne_of_gt (F.crewed sd), fun _ => .inl e⟩
    · rename_i e; rw [← fit.inited u um ub]; exact ⟨fun h => h.resolve_left e, .inr⟩

theorem step_pass {t p x y} (H : Closed C k T) (ht : t < k.threads) (hi : k.code[(s.lane t).pc]? = some (.wait p x y))
    (ps : (s.word (x.off s.launch t (s.lane t))).phase % 2 ≠ y.eval s.launch t (s.lane t) % 2) :
    Holds C k l T (s.move t { (s.lane t).put p 1 with waited := x.off s.launch t (s.lane t) :: (s.lane t).waited }) (tr ++ [.step t (.pass (x.off s.launch t (s.lane t)) (s.word (x.off s.launch t (s.lane t))).phase)]) := by
  obtain ⟨a, next, fit, e, mem⟩ := I.lane H ht
  have W : Window l C.size := ⟨D.aligned, D.fits⟩
  obtain ⟨w, hw, c⟩ := step_wait hi e
  have hw := (barrier_sound W sz fit.env hw).1
  rw [I.launch, (offset_sound W sz fit.env hw).2.1] at ps ⊢
  have env : Env.sound l C.size (a.put p (some (.const 1))).env ((s.lane t).put p 1) := put_sound fit.env (fun _ h => by cases h; rfl)
  obtain ⟨R', B, V⟩ := quiet_core I F t (a := .pass w (s.word w).phase) (word := s.word) (untouched fun c => by cases c <;> exact id) rfl rfl
    (fun w c e => by cases e; rfl) (fun _ _ => ⟨rfl, rfl, rfl⟩)
  have go : ∀ {gh' cs' pos' R' a'}, Core C l (tr ++ [.step t (.pass w (s.word w).phase)]) s.word s.flight gh' cs' pos' R' →
      Covers C (tr ++ [.step t (.pass w (s.word w).phase)]) cs' pos' → (∀ u, u ≠ t → gh' u = gh u) → ((s.lane t).pc + 1, a') ∈ next →
      a'.env = (a.put p (some (.const 1))).env → (∀ u ∈ a'.seen, u ∈ C.words ∧ 1 ≤ (s.word u).phase) → a'.inited = a.inited → a'.synced = a.synced →
      a'.casts = a.casts → a'.ghost = gh' t → (a'.waited = false → C.free w = true ∧ a.waited = false) → a'.loaded = a.loaded ∧ a'.turns = a.turns →
      Holds C k l T (s.move t { (s.lane t).put p 1 with waited := w :: (s.lane t).waited }) (tr ++ [.step t (.pass w (s.word w).phase)]) := by
    intro gh' cs' pos' R' a' B V gne m e1 e2 e3 e4 e5 e6 e7 e8
    refine I.next ht rfl rfl rfl B V gne (.same I fun _ _ => rfl) (mem m) ?_ (fun h => .inl h) (fun f fm => .inl fm) I.sent (I.casts_keep rfl rfl rfl)
    refine ⟨by rw [e1]; simpa [State.move] using env, e2, by rw [e3]; exact fit.inited, by rw [e4]; simpa [State.move, Lane.put] using fit.synced,
      by rw [e5]; simpa [State.move, Lane.put] using fit.casts, ⟨fun h u um => ?_, by rw [e8.1, e8.2]; simpa [State.move, Lane.put] using fit.fenced.2⟩, e6, e8.2 ▸ fit.planned⟩
    obtain ⟨f, h⟩ := e7 h
    simp only [State.move, if_true, List.mem_cons] at um
    rcases um with rfl | um
    · intro m; obtain ⟨sd, i, hi, rfl⟩ := mem_words.mp m; exact absurd rfl (free_ne f sd i hi)
    · exact fit.fenced.1 h u um
  rcases c with ⟨f, rfl⟩ | ⟨m, sy, v, hv, lt, -, g, rfl, c⟩
  · exact go B V (fun _ _ => rfl) (.tail _ (.head _)) rfl fit.seen rfl rfl rfl fit.ghost (fun h => ⟨f, h⟩) ⟨rfl, rfl⟩
  rw [number_sound sz fit.env hv] at ps
  have seen : ∀ u ∈ (if v = 0 then C.words.filter fun u => u = w || a.seen.contains u else a.seen), u ∈ C.words ∧ 1 ≤ (s.word u).phase := by
    intro u um
    split at um
    · rename_i z; subst z
      simp only [List.mem_filter, Bool.or_eq_true, decide_eq_true_eq, List.contains_iff_mem] at um
      rcases um.2 with h | h
      · subst h; exact ⟨um.1, by omega⟩
      · exact fit.seen u h
    · exact fit.seen u um
  rcases c with ⟨-, rfl⟩ | ⟨sd, side, aw, tk⟩
  · exact go B V (fun _ _ => rfl) (.tail _ (.head _)) rfl seen rfl rfl rfl fit.ghost (fun h => by cases h) ⟨rfl, rfl⟩
  have mt := F.side.mpr side
  rw [fit.ghost] at aw tk
  -- The wait is the one the lane's next epoch needs.
  have tie := B.ties sd t mt
  have nh : (gh t).held = false := by
    unfold Plan.take at tk; split at tk
    · cases tk
    · exact eq_false_of_ne_true ‹_›
  have sh := (tie.idle nh).1
  obtain ⟨n1, n2⟩ := tie.near.mod
  have n2 := n2 F.depth
  have hm : R'.taken sd t % C.depth < C.depth := Nat.mod_lt _ F.depth
  unfold Plan.awaited at aw
  rw [n1] at aw
  obtain ⟨rfl, rfl⟩ := Prod.mk.inj aw
  have wd := B.wired sd.flip _ hm
  have par : (R'.word sd.flip (R'.taken sd t % C.depth)).phase % 2 ≠ (R'.taken sd t / C.depth + ahead sd) % 2 := by
    rw [wd]; intro h; apply ps; rw [h]
    cases sd <;> dsimp only [ahead] <;> omega
  obtain ⟨ph, all⟩ := B.good.passes (s := sd) (t := t) (n := R'.taken sd t) mt rfl sh.symm par
  have ph : (s.word (C.word sd.flip (R'.taken sd t % C.depth))).phase + ahead sd = R'.taken sd t / C.depth + 1 := by rw [← wd]; exact ph
  obtain ⟨-, -, cs', pos', R'', B', ex, -⟩ := B.take F mt (p := tr.length) (a := .pass (C.word sd.flip (R'.taken sd t % C.depth)) (s.word (C.word sd.flip (R'.taken sd t % C.depth))).phase)
    (by simp) (by simp) tk all (fun _ => by
    rw [show (s.word (C.word sd.flip (R'.taken sd t % C.depth))).phase = R'.taken sd t / C.depth + 1 - ahead sd by omega])
  refine go B' (fun {i t' b} h tc => ?_) (fun u h => setg_ne h) (.tail _ (.head _)) rfl seen rfl rfl rfl setg_self.symm (fun h => by cases h) ⟨rfl, rfl⟩
  obtain ⟨z, zm, zp, u⟩ := V h tc
  exact ⟨z, ex.1 zm, (ex.2 z zm).trans zp, u⟩

omit F D sz in
/-- A lane operates on a barrier `w`: the machine side of `arrive` and `expect`. -/
theorem Inv.signal {t w : Nat} {q : Lane} {e : Event} {v : Word} {a a' : Abs} {ds next} (ht : t < k.threads) (h : Havoc ds (s.lane t) q)
    (fit : Fits C l s (gh t) t a) (mem : ∃ rs, a'.keep rs ∈ (T t (l.lead t))[(s.lane t).pc + 1]?.getD next) (nx : next = [])
    (wd : C.free w = true ∨ ((s.word w).count ≠ 0 ∧ v.count = (s.word w).count ∧ (s.word w).phase ≤ v.phase))
    (B : Core C l (tr ++ [e]) (fun u => if u = w then v else s.word u) s.flight gh' cs' pos' R') (V : Covers C (tr ++ [e]) cs' pos')
    (gne : ∀ u, u ≠ t → gh' u = gh u) (e1 : a'.env = (a.kill ds).env) (e2 : a'.seen = a.seen) (e3 : a'.inited = a.inited) (e4 : a'.synced = a.synced)
    (e5 : a'.casts = a.casts) (e7 : a'.waited = a.waited) (e8 : a'.loaded = a.loaded) (e9 : a'.turns = a.turns) (e6 : a'.ghost = gh' t) : Holds C k l T ((s.move t q).set w v) (tr ++ [e]) := by
  subst nx
  obtain ⟨h1, h2, h3, h4, h5, h6, h7⟩ := h
  obtain ⟨mv, cnt⟩ := Moves.signal (s' := (s.move t q).set w v) (t := t) I (fun u um => by
    by_cases q : u = w
    · subst q
      rcases wd with f | c
      · obtain ⟨sd, i, hi, rfl⟩ := mem_words.mp um; exact absurd rfl (free_ne f sd i hi)
      · right; simpa [State.set] using c
    · exact .inl (if_neg q))
  refine I.next ht rfl rfl rfl B V gne mv (by rw [h1]; exact mem)
    (fit.congr (by rw [e1]; simpa [State.move, State.set] using kill_sound fit.env h4) e2 e3 e4 e5
      ⟨by simpa [State.move, State.set, e7, h5] using fit.fenced.1, by simpa [State.move, State.set, e8, e9, h6, h7] using fit.fenced.2⟩ e6 (e9 ▸ fit.planned) (by simpa [State.move, State.set] using h2)
      (by simpa [State.move, State.set] using h3) mv.phase cnt)
    (fun h => .inl (h2 ▸ h)) (fun f fm => .inl fm) I.sent (I.casts_keep rfl rfl h3)

theorem step_arrives {t ds x n q} (H : Closed C k T) (ht : t < k.threads) (hi : k.code[(s.lane t).pc]? = some (.arrive ds x n)) (hv : Havoc ds (s.lane t) q) :
    Holds C k l T ((s.move t q).set (x.off s.launch t (s.lane t)) ((s.word (x.off s.launch t (s.lane t))).arrive (n.eval s.launch t (s.lane t))))
      (tr ++ [.step t (.arrive (x.off s.launch t (s.lane t)) (s.word (x.off s.launch t (s.lane t))).phase)]) := by
  obtain ⟨a, next, fit, e, mem⟩ := I.lane H ht
  obtain ⟨w, hw, c⟩ := step_arrive hi e
  rw [I.launch, (offset_sound ⟨D.aligned, D.fits⟩ sz fit.env (barrier_sound ⟨D.aligned, D.fits⟩ sz fit.env hw).1).2.1]
  have nt : ¬ C.Touches (.arrive w (s.word w).phase) := untouched fun c => by cases c <;> exact id
  rcases c with ⟨f, rfl⟩ | ⟨m, sy, -, sd, g, side, mc, hn, hd, rfl, cl, rfl⟩
  · obtain ⟨R', B, V⟩ := quiet_core I F t (a := .arrive w (s.word w).phase) (word := fun u => if u = w then (s.word w).arrive (n.eval l t (s.lane t)) else s.word u) nt rfl rfl (by simp)
      (fun u um => by
        obtain ⟨sd, i, hi, rfl⟩ := mem_words.mp um
        dsimp only; rw [if_neg fun h => free_ne f sd i hi h.symm]; exact ⟨rfl, rfl, rfl⟩)
    exact I.signal ht hv fit (mem (.head _)) rfl (.inl f) B V (fun _ _ => rfl) rfl rfl rfl rfl rfl rfl rfl rfl fit.ghost
  · have mt := F.side.mpr side
    rw [number_sound sz fit.env hn]
    rw [fit.ghost] at hd cl m nt ⊢
    have hs : C.slot (gh t) < C.depth := Nat.mod_lt _ F.depth
    have ct := I.ready t ht (fit.synced.mp sy) _ m
    obtain ⟨R', B, V⟩ := quiet_core I F t (a := .arrive _ (s.word (C.word sd (C.slot (gh t)))).phase) (word := s.word) nt rfl rfl (by simp) (fun _ _ => ⟨rfl, rfl, rfl⟩)
    obtain ⟨cs', pos', R'', B', ex⟩ := B.arrive F mt mc hd (p := tr.length) (by simp) (by simp) (I.count hs ct) cl
    refine I.signal ht hv fit (mem (.head _)) rfl (.inr ⟨ct, arrive_word _ _⟩) B' (fun {i t' b} h tc => ?_) (fun u h => setg_ne h) rfl rfl rfl rfl rfl rfl rfl rfl setg_self.symm
    obtain ⟨z, zm, zp, u⟩ := V h tc
    exact ⟨z, ex.1 zm, (ex.2 z zm).trans zp, u⟩

theorem step_expects {t ds x n q} (H : Closed C k T) (ht : t < k.threads) (hi : k.code[(s.lane t).pc]? = some (.expect ds x n)) (hv : Havoc ds (s.lane t) q) :
    Holds C k l T ((s.move t q).set (x.off s.launch t (s.lane t)) ((s.word (x.off s.launch t (s.lane t))).expect (n.eval s.launch t (s.lane t))))
      (tr ++ [.step t (.expect (x.off s.launch t (s.lane t)) (s.word (x.off s.launch t (s.lane t))).phase)]) := by
  obtain ⟨a, next, fit, e, mem⟩ := I.lane H ht
  obtain ⟨w, hw, c⟩ := step_expect hi e
  rw [I.launch, (offset_sound ⟨D.aligned, D.fits⟩ sz fit.env (barrier_sound ⟨D.aligned, D.fits⟩ sz fit.env hw).1).2.1]
  have nt : ¬ C.Touches (.expect w (s.word w).phase) := untouched fun c => by cases c <;> exact id
  rcases c with ⟨f, rfl⟩ | ⟨m, sy, sd, g, side, mc, ls, td, rfl, hn, rfl⟩
  · obtain ⟨R', B, V⟩ := quiet_core I F t (a := .expect w (s.word w).phase) (word := fun u => if u = w then (s.word w).expect (n.eval l t (s.lane t)) else s.word u) nt rfl rfl (by simp)
      (fun u um => by
        obtain ⟨sd, i, hi, rfl⟩ := mem_words.mp um
        dsimp only; rw [if_neg fun h => free_ne f sd i hi h.symm]; exact ⟨rfl, rfl, rfl⟩)
    exact I.signal ht hv fit (mem (.head _)) rfl (.inl f) B V (fun _ _ => rfl) rfl rfl rfl rfl rfl rfl rfl rfl fit.ghost
  · have mt := F.side.mpr side
    rw [number_sound sz fit.env hn]
    rw [fit.ghost] at ls
    have hs : C.slot g < C.depth := Nat.mod_lt _ F.depth
    have ct := I.ready t ht (fit.synced.mp sy) _ m
    obtain ⟨R', B, V⟩ := quiet_core I F t (a := .expect _ (s.word (C.word sd (C.slot g))).phase) (word := s.word) nt rfl rfl (by simp) (fun _ _ => ⟨rfl, rfl, rfl⟩)
    obtain ⟨hd, cs', pos', R1, B1, ex⟩ := B.lease F mt (p := tr.length) (a := .expect (C.word sd (C.slot g)) (s.word (C.word sd (C.slot g))).phase) (by simp) (by simp) ls
    have one : (C.lanes l sd).length = 1 := by
      obtain ⟨u, cu⟩ := F.single sd (by simp [mc]); rw [cu]; rfl
    obtain ⟨R2, B2⟩ := B1.arm F mt mc (by rw [setg_self]; exact hd) (by rw [setg_self]; exact td) (by rw [setg_self]; exact (I.count hs ct).trans one)
    rw [setg_self, setg_setg] at B2
    refine I.signal ht hv fit (mem (.head _)) rfl (.inr ⟨ct, expect_word _ _⟩) B2 (fun {i t' b} h tc => ?_) (fun u h => setg_ne h) rfl rfl rfl rfl rfl rfl rfl rfl setg_self.symm
    obtain ⟨z, zm, zp, u⟩ := V h tc
    exact ⟨z, ex.1 zm, (ex.2 z zm).trans zp, u⟩

theorem step_acts {t i b q} (H : Closed C k T) (ht : t < k.threads) (hi : k.code[(s.lane t).pc]? = some i) (ha : i.act s.launch t (s.lane t) = some b)
    (hv : Havoc i.defs (s.lane t) q) :
    Holds C k l T { s.move t { q with loaded := q.loaded || i.loads } with flight := if b.async then s.flight ++ [⟨s.now, t, b⟩] else s.flight } (tr ++ [.step t b]) := by
  obtain ⟨a, next, fit, e, mem⟩ := I.lane H ht
  have ac : i.acts = true := by cases i <;> first | rfl | (simp [Instr.act] at ha)
  obtain ⟨b', g, hb, hp, sy, rfl⟩ := step_act hi ac e
  have := act_sound D sz fit.env hb
  rw [I.launch, this] at ha; cases ha
  have hp' := hp
  rw [fit.ghost] at hp'
  have V0 : Covers C tr cs pos := I.covers
  obtain ⟨cs', pos', R', B, V⟩ := I.core.perform F V0 hp'
  obtain ⟨h1, h2, h3, h4, h5, h6, h7⟩ := hv
  refine I.next (a := { a.kill i.defs with ghost := g, loaded := a.loaded || i.loads }) ht rfl rfl rfl (by rw [I.now]; exact B) V (fun u h => setg_ne h) (.same I fun _ _ => rfl) (by rw [h1]; exact mem (.head _)) ?_
    (fun h => .inl (h2 ▸ h)) (fun f fm => ?_) I.sent (I.casts_keep rfl rfl h3)
  · exact fit.congr (by simpa [State.move] using kill_sound fit.env h4) rfl rfl rfl rfl
      ⟨by simpa [State.move, h5] using fit.fenced.1, by simp [State.move, h6, fit.fenced.same.1], by simpa [State.move, h7] using fit.fenced.same.2⟩ setg_self.symm fit.planned (by simpa [State.move] using h2) (by simpa [State.move] using h3)
      (fun _ _ => Nat.le_refl _) (fun _ _ => rfl)
  · dsimp only at fm
    split at fm
    · rcases List.mem_append.mp fm with fm | fm
      · exact .inl fm
      · rw [List.mem_singleton] at fm; subst fm
        refine .inr fun w m fw => ?_
        rcases perform_word F.depth hp fw with f | ⟨-, ne⟩
        · obtain ⟨sd, i, hi, rfl⟩ := mem_words.mp m; exact absurd rfl (free_ne f sd i hi)
        · exact I.ready t ht (fit.synced.mp (sy ne)) w m
    · exact .inl fm

omit D sz in
theorem step_land {f} (m : f ∈ s.flight) (rd : s.ready f) :
    Holds C k l T { s with flight := s.flight.erase f, now := s.now + 1, word := fun w => if f.act.word = some w then (s.word w).land f.act else s.word w }
      (tr ++ [.land f.pos f.tid f.act (f.act.word.elim 0 fun w => (s.word w).phase)]) := by
  have V0 : Covers C tr cs pos := I.covers
  obtain ⟨R', B⟩ := I.core.land F m (fun w e => by unfold State.ready at rd; rw [e] at rd; exact rd)
    (fun sd i hi e => I.count hi (I.flew f m _ (mem_words.mpr ⟨sd, i, hi, rfl⟩) e))
  have cnt : ∀ w, (if f.act.word = some w then (s.word w).land f.act else s.word w).count = (s.word w).count := fun w => by
    split
    · exact (land_word _ _).1
    · rfl
  have phase : ∀ w, (s.word w).phase ≤ (if f.act.word = some w then (s.word w).land f.act else s.word w).phase := fun w => by
    split
    · exact (land_word _ _).2
    · exact Nat.le_refl _
  refine ⟨gh, cs, pos, R', I.launch, by simp [I.now], B, Covers.land V0, fun t ht => ?_, fun sd i hi => ?_, fun t ht sy w wm => ?_, fun g gm w wm e => ?_, I.sent, I.casts⟩
  · obtain ⟨a, am, fit⟩ := I.lanes t ht
    exact ⟨a, am, fit.congr fit.env rfl rfl rfl rfl fit.fenced fit.ghost fit.planned rfl rfl (fun w _ => phase w) fun w _ => cnt w⟩
  · dsimp only
    by_cases e : f.act.word = some (C.word sd i)
    · exact .inr ((cnt _).trans (I.count hi (I.flew f m _ (mem_words.mpr ⟨sd, i, hi, rfl⟩) e)))
    · rw [if_neg e]; exact I.made sd i hi
  · dsimp only; rw [cnt]; exact I.ready t ht sy w wm
  · dsimp only; rw [cnt]; exact I.flew g (List.mem_of_mem_erase gm) w wm e

/-- Every transition keeps the invariant. -/
theorem Inv.step (H : Closed C k T) {e} (h : Step k s e s') : Holds C k l T s' (tr ++ [e]) := by
  cases h with
  | loc ht hi L => exact step_loc I F D sz H ht hi L
  | sync ht hi all => exact step_sync I F H ht hi all
  | send ht hi z => exact step_send I F H ht hi z
  | recv ht hi nz got => exact step_recv I F H ht hi nz got
  | init ht hi => exact step_made I F D sz H ht hi
  | pass ht hi ps => exact step_pass I F D sz H ht hi ps
  | arrive ht hi hv => exact step_arrives I F D sz H ht hi hv
  | expect ht hi hv => exact step_expects I F D sz H ht hi hv
  | act ht hi ha hv => exact step_acts I F D sz H ht hi ha hv
  | land m rd => exact step_land I F m rd

end

/-! ## Soundness -/

theorem holds_step (F : C.Fit l k.threads) (D : Domain C.size C.bytes C.spans l) (sz : 0 < C.size) (H : Closed C k T) {s s' tr e}
    (I : Holds C k l T s tr) (h : Step k s e s') : Holds C k l T s' (tr ++ [e]) := by
  obtain ⟨gh, cs, pos, R, I⟩ := I
  exact I.step F D sz H h

theorem reach_holds {decode : String → Option Program} (F : C.Fit l k.threads) (D : Domain C.size C.bytes C.spans l) (sz : 0 < C.size)
    (H : Closed C k T) {s tr} (h : Verified.Reach (semantics decode C.profile) k l s tr) : s.1 = k ∧ Holds C k l T s.2 tr := by
  induction h with
  | init h => obtain ⟨q, q0, rfl⟩ := h; exact ⟨rfl, start_holds F H q0⟩
  | step _ h ih =>
    obtain ⟨rfl, I⟩ := ih
    exact ⟨h.1, holds_step F D sz H I h.2⟩

theorem keyed_sound {α} [BEq α] [LawfulBEq α] {xs : List (Nat × α)} (h : keyed xs = true) : ∀ x ∈ xs, xs.lookup x.1 = some x.2 := by
  intro x m
  unfold keyed at h; rw [List.all_eq_true] at h
  exact eq_of_beq (h x m)

/-- An accepted channel is defined (V1) and race free (V2) on every launch in its domain, and there is one. -/
theorem check_sound {keep : Array (List Nat)} (ok : C.check k keep T = true) (decode : String → Option Program) :
    (∃ l, Domain C.size C.bytes C.spans l) ∧ Verified.Defined k (contract decode C.profile C.bytes C.spans) ∧
      Verified.RaceFree k (contract decode C.profile C.bytes C.spans) := by
  unfold Plan.check Plan.sane at ok
  simp only [Bool.and_eq_true, List.all_eq_true, List.mem_range, decide_eq_true_eq] at ok
  obtain ⟨⟨⟨⟨⟨sz, top⟩, kb⟩, ks⟩, lay⟩, cl⟩ := ok
  have H := closed_sound cl
  refine ⟨⟨⟨0, fun w => 32 * w, fun pc => (C.bytes.lookup pc).getD 0, fun pc => (C.spans.lookup pc).getD (0, 0), fun _ => 0⟩, rfl, by simpa using top, fun w => by simp,
    fun x m => by dsimp only; rw [keyed_sound kb x m]; rfl, fun x m => by dsimp only; rw [keyed_sound ks x m]; rfl⟩, ?_, ?_⟩
  · rintro l ⟨k', s⟩ tr D reach ⟨t, ht, fault⟩
    have F := C.fit l lay D.leader
    obtain ⟨rfl, gh, cs, pos, R, I⟩ := reach_holds F D sz H reach
    obtain ⟨a, next, fit, e, -⟩ := I.lane H ht
    refine step_safe D sz F.depth I.launch fit (fun u hu w => ?_) (I.ready t ht) e fault
    obtain ⟨a', next', fit', e', -⟩ := I.lane H hu
    have q := fit'.fenced.same.2
    exact ⟨w ▸ q ▸ fit'.planned, fun r => w ▸ q ▸ step_ret r e'⟩
  · refine raceFree_of_cells fun l s tr D reach i j hi hj ne c ai aj w => .inr ?_
    have F := C.fit l lay D.leader
    obtain ⟨rfl, gh, cs, pos, R, I⟩ := reach_holds F D sz H reach
    have cov : C.profile.cover.has c := ai.elim And.left And.left
    exact (I.core.raceFree F I.covers (List.getElem?_eq_getElem hi) (List.getElem?_eq_getElem hj) ne cov
      (ai.imp And.right And.right) (aj.imp And.right And.right) (w.imp And.right And.right)).imp id .inl

/-- The decoder `wdcheck` runs. -/
def ptx (text : String) : Option Program := (Ptx.decode text).toOption

/-- **What `verified` means.** `wdcheck` prints it for a channel after it computed both premises. -/
theorem wdcheck_sound {text : String} {keep : Array (List Nat)} (read : Ptx.decode text = .ok k) (ok : C.check k keep T = true) :
    ptx text = some k ∧ (∃ l, Domain C.size C.bytes C.spans l) ∧ Verified.Defined k (contract ptx C.profile C.bytes C.spans) ∧
      Verified.RaceFree k (contract ptx C.profile C.bytes C.spans) :=
  ⟨by unfold ptx; rw [read]; rfl, check_sound ok ptx⟩

#print axioms wdcheck_sound

end Warpdrive.Tier2
