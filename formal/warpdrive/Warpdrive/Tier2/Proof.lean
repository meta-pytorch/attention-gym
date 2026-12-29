import Warpdrive.Tier2.Inv
import Warpdrive.Tier2.Warp
import Warpdrive.Tier2.Ptx

/-! # `wdcheck` is sound

`wdcheck_sound` is the theorem behind a `verified` line of `wdcheck`: the PTX text decodes, no reachable
state is undefined (V1), and conflicting accesses of the channel's cells are ordered (V2). -/
namespace Warpdrive.Tier2

variable {C : Plan} {l : Launch} {k : Program} {T : Tables}

/-! ## The start -/

theorem start_good (F : C.Fit l k.threads) :
    Good (C.shape l) ⟨fun _ _ => 0, fun _ _ => 0, fun _ _ => 0, fun _ _ _ => 0, fun _ _ => {}, fun _ _ => [], none⟩ := by
  refine ⟨F.depth, F.nodup, F.single, F.headed, fun _ _ _ => .inl rfl, by simp, fun _ _ _ _ _ _ _ => by simp [laps_zero],
    fun _ _ _ _ => ⟨Nat.le_refl _, rfl⟩, fun s i hi => ?_⟩
  obtain ⟨b, bm⟩ := List.exists_mem_of_length_pos (F.crewed s)
  refine ⟨fun _ _ => by simp [laps_zero], ⟨b, bm, rfl⟩, ?_⟩
  cases m : (C.shape l).mech s with
  | threads | warps => simp [laps_zero, List.countP_eq_zero]
  | umma => simp [laps_zero]
  | tma => simp [laps_zero]
  | cpasync =>
    change (C.crew s).mech = .cpasync at m
    have h := F.engine (s := s) (by rw [m]; rfl)
    simp [m] at h

theorem start_holds (F : C.Fit l k.threads) (H : Closed C k T) {q : Nat → Lane}
    (q0 : ∀ t, (q t).pc = 0 ∧ (q t).syncs = 0 ∧ (q t).casts = 0 ∧ (q t).waited = [] ∧ (q t).loaded = false ∧
      (q t).turns = [] ∧ (q t).reads = 0 ∧ (q t).groups = []) :
    Holds C k l T { launch := l, lane := q } [] := by
  refine ⟨fun t => (C.start t (l.lead t)).ghost, C.view.init, id, _, ⟨rfl, rfl,
    ⟨Log.nil, start_good F, fun _ _ _ => rfl, fun _ _ _ => .refl _,
      by simp, .init, ?_, ?_, fun _ => rfl, by simp [Plan.start], by simp, ?_, ?_, ?_, by simp [Cert.View.init]⟩,
    ?_, ?_, fun _ _ _ => .inl rfl, ?_, by simp⟩, ⟨fun _ _ t _ => by simp [(q0 t).2.2.2.2.2.1, Plan.shuts],
    by simp [Cert.View.init], fun _ _ _ _ h => by simp [Plan.start] at h⟩,
    ⟨by simp [Cert.View.init], by simp [Drains, Cert.View.init]⟩⟩
  · intro s t m
    refine ⟨?_, rfl, .inl ⟨rfl, by have := F.depth; show 0 < _; omega⟩, by simp [Plan.start], fun _ => ⟨rfl, rfl, rfl⟩,
      fun _ => rfl, fun _ _ _ => rfl, fun _ _ h => absurd rfl h⟩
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
    obtain ⟨a, m, c⟩ := H.start t ht (l.lead t)
    refine ⟨a, by show _ ∈ (T t _)[(q t).pc]?.getD []; rw [(q0 t).1]; exact m, Fits.covers ?_ c⟩
    exact ⟨fun _ _ h => by simp [Plan.start] at h, by simp [Plan.start], by simp [Plan.start], by simp [Plan.start, (q0 t).2.1],
      ⟨fun _ => by simp [(q0 t).2.2.2.1], by simp [Plan.start, (q0 t).2.2.2.2.1]⟩, rfl⟩
  · intro t _ h; simp [(q0 t).2.1] at h

/-! ## The steps -/

theorem act_plain {i : Instr} {t q a u n} (h : i.act l t q = some a) : Event.step t a ≠ .step u (.rally n) := by
  rintro ⟨⟩; cases i <;> simp [Instr.act] at h

/-- What the lanes of a warp share, by the script. -/
structure Warped (C : Plan) (k : Program) (l : Launch) (s : State) (tr : List Event) : Prop where
  shared : ∀ {t x r}, t < k.threads → k.code[(s.lane t).pc]? = some (.cast x (some r)) → (s.lane t).pc ∈ C.shared →
    (if t % 32 = 0 then (s.lane t).reg r = l.air (t / 32) (s.lane t).casts
      else (s.lane t).casts < (s.lane (32 * (t / 32))).casts) → (s.lane t).reg r = l.air (t / 32) (s.lane t).casts
  comparable : ∀ {t u}, t / 32 = u / 32 → (s.lane t).turns <+: (s.lane u).turns ∨ (s.lane u).turns <+: (s.lane t).turns
  ended : ∀ {t}, t < k.threads → k.code[(s.lane t).pc]? = some .ret → ∀ u < k.threads, u / 32 = t / 32 →
    (s.lane u).turns <+: (s.lane t).turns
  rallies : ∀ pc, C.rallies.contains pc = true → k.code[pc]? = some .rally
  queued : ∀ t, (s.lane t).groups = queue tr t

theorem queued {decode F} {s : Program × State} {tr} (reach : Verified.Reach (semantics decode F) k l s tr) :
    s.2.now = tr.length ∧ ∀ t, (s.2.lane t).groups = queue tr t := by
  induction reach with
  | init h => obtain ⟨q, q0, rfl⟩ := h; exact ⟨rfl, fun t => (q0 t).2.2.2.2.2.2.2⟩
  | @step s tr e s' _ st ih =>
    obtain ⟨k', s⟩ := s
    obtain ⟨k'', s'⟩ := s'
    obtain ⟨n, ih⟩ := ih
    have st := st.2
    dsimp only at n ih st ⊢
    have go : ∀ {t q}, (∀ u, e ≠ .step u .group) → q.groups = (s.lane t).groups →
        ∀ u, (if u = t then q else s.lane u).groups = queue (tr ++ [e]) u := fun {t q} ne h u => by
      rw [queue_snoc, if_neg (ne u), ← ih u]; split
      · rename_i e; rw [e, h]
      · rfl
    refine ⟨by cases st <;> simp [State.move, State.set, n], ?_⟩
    cases st with
    | loc _ _ h =>
      refine go nofun ?_
      cases h <;> first | rfl | (rename_i h _ _; exact h.2.2.2.2.2.2.2.2) |
        (rename_i h _; exact h.2.2.2.2.2.2.2.2) | (rename_i h; exact h.2.2.2.2.2.2.2.2)
    | sync | cast | rally | disperse | init | pass => exact go nofun rfl
    | arrive _ _ h | expect _ _ h => exact go nofun h.2.2.2.2.2.2.2.2
    | @act t i a q _ _ ha h =>
      replace h := h.2.2.2.2.2.2.2.2
      cases i <;> cases ha
      case group.refl =>
        intro u; rw [queue_snoc]; dsimp only [State.move, Instr.groups]
        by_cases c : u = t
        · subst c; simp [h, ih, n]
        · simp [c, ih, Ne.symm c]
      all_goals exact go nofun h
    | land => intro u; rw [queue_snoc, if_neg nofun]; exact ih u

theorem warped {S : Script} (ok : S.ok k C.steady = true) (sh : C.shared.all (S.shares k) = true)
    (lay : C.ok k = true) (D : Domain C.size C.steady C.bytes C.spans l) {decode F} {s : Program × State} {tr}
    (reach : Verified.Reach (semantics decode F) k l s tr) : Warped C k l s.2 tr where
  shared ht c m air := Script.shared ok D.steadies reach ht c (List.all_eq_true.mp sh _ m) air
  queued := (queued reach).2
  comparable w := Script.locked ok D.steadies reach w
  ended ht c := by have h := Script.sound ok D.steadies reach ht; rw [c] at h; exact h
  rallies pc m := by
    simp only [Plan.ok, Bool.and_eq_true] at lay
    obtain ⟨⟨⟨⟨-, h⟩, -⟩, -⟩, -⟩ := lay
    exact eq_of_beq (List.all_eq_true.mp h pc (List.contains_iff_mem.mp m))

theorem shuts_mono {P Q : List Turn} (h : P <+: Q) : C.shuts P ≤ C.shuts Q := h.sublist.countP_le ..

/-- No `bar.warp.sync` between them, so no stage was given back there. -/
theorem shuts_tight {P Q : List Turn} (rs : ∀ pc, C.rallies.contains pc = true → k.code[pc]? = some .rally) (h : P <+: Q)
    (r : rallied k Q ≤ rallied k P) : C.shuts Q ≤ C.shuts P := by
  obtain ⟨S, rfl⟩ := h
  unfold rallied at r; unfold Plan.shuts
  rw [List.countP_append] at r ⊢
  have z : S.countP (fun x => k.code[x.1]? == some .rally) = 0 := by omega
  have : S.countP (fun x => C.rallies.contains x.1) = 0 := List.countP_eq_zero.mpr fun x m c =>
    List.countP_eq_zero.mp z x m (by rw [rs _ c]; rfl)
  omega

variable {s s' : State} {tr : List Event} {gh gh' : Nat → Ghost} {cs cs' : Cert.State} {pos pos' : Nat → Nat} {R R' : Ring}

theorem quiet_core (I : Inv C k l T s tr gh cs pos R) (F : C.Fit l k.threads) (t : Nat) {a : Act} (nt : ¬ C.Touches a)
    (as : a.async = false)
    (nw : a.word = none) (np : ∀ w c, a = .pass w c → c = (s.word w).phase) {word : Nat → Word}
    (same : ∀ w ∈ C.words, (word w).phase = (s.word w).phase ∧ (word w).arrived = (s.word w).arrived ∧
      (word w).debt = (s.word w).debt) :
    ∃ R', Core C l (tr ++ [.step t a]) word s.flight gh cs pos R' ∧ Covers C (tr ++ [.step t a]) cs pos ∧
      Keeps C cs pos R cs pos R' := by
  obtain ⟨R', B, sh⟩ := I.core.event F t a (word' := word) (gh' := gh) (by simp [nw])
    (fun w c e s i hi q => by rw [np w c e]; exact Nat.le_refl _)
    (fun s i hi => same _ (mem_words.mpr ⟨s, i, hi, rfl⟩)) (fun _ _ _ => rfl)
  rw [as] at B
  have V : Covers C tr cs pos := I.covers
  exact ⟨R', B, V.step .refl fun h => absurd h nt, .refl, fun _ _ => by rw [sh], fun _ _ _ h _ => h, .refl⟩

theorem untouched {a : Act} (h : ∀ c, ¬ a.accesses c) : ¬ C.Touches a := fun ⟨c, _, x⟩ => h c x

/-- The lane whose turn it is, its abstract state and what the checker computed from it. -/
theorem Inv.lane (I : Inv C k l T s tr gh cs pos R) (H : Closed C k T) {t} (ht : t < k.threads) :
    ∃ a next, Fits C l s (gh t) t a ∧ C.step k t (l.lead t) (s.lane t).pc a = .ok next ∧
      ∀ {n a'}, (n, a') ∈ next → ∃ c ∈ (T t (l.lead t))[n]?.getD [], c.covers a' = true := by
  obtain ⟨a, am, fit⟩ := I.lanes t ht
  obtain ⟨rs, h⟩ := H.step t ht _ _ a am
  obtain ⟨b, bm, fit⟩ := fit.split (rs := rs)
  obtain ⟨next, e, h⟩ := h b bm
  exact ⟨b, next, fit, e, fun m => h _ m⟩

section
variable (I : Inv C k l T s tr gh cs pos R) (F : C.Fit l k.threads) (D : Domain C.size C.steady C.bytes C.spans l)
  (sz : 0 < C.size)

include I F D sz

theorem step_loc {t i q} (H : Closed C k T) (ht : t < k.threads) (hi : k.code[(s.lane t).pc]? = some i)
    (L : Local s.launch t i (s.lane t) q) :
    Moved C k l T gh cs pos R (s.move t q) (tr ++ [.step t .quiet]) := by
  obtain ⟨a, next, fit, e, mem⟩ := I.lane H ht
  rw [I.launch] at L
  obtain ⟨a', m, env, fe, h1, h2, h3, h5, h6⟩ := local_sound ⟨D.aligned, D.fits⟩ sz L rfl hi fit.env fit.fenced e
  obtain ⟨R', B, V, K⟩ := quiet_core I F t (a := .quiet) (word := s.word)
    (untouched fun c => by cases c <;> exact id) rfl rfl (by simp) (fun _ _ => ⟨rfl, rfl, rfl⟩)
  exact I.next ht rfl rfl rfl B V (fun _ _ => rfl) (.same I fun _ _ => rfl) (mem m)
    (fit.congr (by simpa [State.move] using env) h1 h2 h3 (by simpa [State.move] using fe) (h5.trans fit.ghost)
      (by simpa [State.move] using h6)
      (fun _ _ => Nat.le_refl _) fun _ _ => rfl)
    (fun h => .inl (h6 ▸ h)) (fun f fm => .inl fm) K.grown id

omit D sz in
theorem step_sync {t} (H : Closed C k T) (ht : t < k.threads) (hi : k.code[(s.lane t).pc]? = some .sync)
    (all : ∀ u < k.threads, (s.lane t).syncs < (s.lane u).syncs ∨
      ((s.lane u).syncs = (s.lane t).syncs ∧ k.code[(s.lane u).pc]? = some .sync) ∨ k.code[(s.lane u).pc]? = some .ret) :
    Moved C k l T gh cs pos R (s.move t { s.lane t with pc := (s.lane t).pc + 1, syncs := (s.lane t).syncs + 1 })
      (tr ++ [.step t .quiet]) := by
  have made : 0 < (s.lane t).syncs ∨ ∀ w ∈ C.words, (s.word w).count ≠ 0 := by
    refine (Nat.eq_zero_or_pos _).symm.imp id fun z w m => ?_
    obtain ⟨u, hu, ib⟩ := F.inits w m
    by_cases p : 0 < (s.lane u).syncs
    · exact I.ready u hu p w m
    · obtain ⟨a, next, fit, e, -⟩ := I.lane H hu
      -- At `bar.sync` and at `ret` alike, the check asks what the lane owes.
      have c : C.paid u a = true := by
        unfold Plan.step at e
        rcases (all u hu).resolve_left (by omega) with ⟨-, pc⟩ | pc <;> rw [pc] at e <;> dsimp only at e <;> split at e <;>
          first | assumption | cases e
      · have ns : a.synced = false := eq_false_of_ne_true fun h => p (fit.synced.mp h)
        simp only [Plan.paid, ns, Bool.false_or, List.all_eq_true, Bool.or_eq_true, decide_eq_true_eq, List.contains_iff_mem] at c
        exact (fit.inited w m ib).mp ((c w m).resolve_left fun h => h ib)
  obtain ⟨a, next, fit, e, mem⟩ := I.lane H ht
  obtain ⟨R', B, V, K⟩ := quiet_core I F t (a := .quiet) (word := s.word)
    (untouched fun c => by cases c <;> exact id) rfl rfl (by simp) (fun _ _ => ⟨rfl, rfl, rfl⟩)
  unfold Plan.step at e; rw [hi] at e; dsimp only at e
  split at e <;> cases e
  refine I.next (a := { a with synced := true }) ht rfl rfl rfl B V (fun _ _ => rfl) (.same I fun _ _ => rfl)
    (mem (.head _)) ?_ (fun _ => made) (fun f fm => .inl fm) K.grown id
  exact ⟨by simpa [State.move] using fit.env, fit.seen, fit.inited, by simp [State.move],
    ⟨by simpa [State.move] using fit.fenced.1, by simpa [State.move] using fit.fenced.2⟩, fit.ghost⟩

omit D sz in
/-- A broadcast that is shared moves a register. -/
theorem step_cast {t d x} (H : Closed C k T) (ht : t < k.threads) (hi : k.code[(s.lane t).pc]? = some (.cast d x))
    (air : ∀ r, x = some r → (s.lane t).pc ∈ C.shared → (s.lane t).reg r = l.air (t / 32) (s.lane t).casts) :
    Moved C k l T gh cs pos R (s.move t ((s.lane t).cast d (s.launch.air (t / 32) (s.lane t).casts))) (tr ++ [.step t .quiet]) := by
  obtain ⟨a, next, fit, e, mem⟩ := I.lane H ht
  obtain ⟨R', B, V, K⟩ := quiet_core I F t (a := .quiet) (word := s.word)
    (untouched fun c => by cases c <;> exact id) rfl rfl (by simp) (fun _ _ => ⟨rfl, rfl, rfl⟩)
  rw [I.launch]
  unfold Plan.step at e; rw [hi] at e; cases e
  refine I.next ht rfl rfl rfl B V (fun _ _ => rfl) (.same I fun _ _ => rfl) (mem (.head _)) ?_ (fun h => .inl h)
    (fun f fm => .inl fm) K.grown id
  have val : Knows l C.size (if C.shared.contains (s.lane t).pc then x.bind a.env.lookup else none)
      (l.air (t / 32) (s.lane t).casts) := by
    intro v h
    split at h
    · rename_i sh
      obtain ⟨r, rfl, h⟩ := Option.bind_eq_some.mp h
      rw [← air r rfl (by simpa using sh)]; exact fit.env r v h
    · cases h
  exact ⟨by rw [show (s.move t _).lane t = _ from if_pos rfl]; exact put_sound (a := a) (d := d) fit.env val,
    fit.seen, fit.inited, by simpa [State.move, Lane.cast, Lane.put] using fit.synced,
    ⟨by simpa [State.move, Lane.cast, Lane.put] using fit.fenced.1,
      by simpa [State.move, Lane.cast, Lane.put] using fit.fenced.2⟩, fit.ghost⟩

theorem step_made {t x n} (H : Closed C k T) (ht : t < k.threads) (hi : k.code[(s.lane t).pc]? = some (.init x n)) :
    Moved C k l T gh cs pos R ((s.move t { s.lane t with pc := (s.lane t).pc + 1 }).set (x.off s.launch t (s.lane t))
      { count := n.eval s.launch t (s.lane t) })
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
  · have same : ∀ u ∈ C.words, ((s.move t { s.lane t with pc := (s.lane t).pc + 1 }).set w
      { count := n.eval l t (s.lane t) }).word u = s.word u := by
      intro u um; obtain ⟨sd, i, hi, rfl⟩ := mem_words.mp um
      exact if_neg fun h => free_ne f sd i hi h.symm
    obtain ⟨R', B, V, K⟩ := quiet_core I F t (a := .init _)
      (word := ((s.move t { s.lane t with pc := (s.lane t).pc + 1 }).set w { count := n.eval l t (s.lane t) }).word)
      nt rfl rfl (by simp) (fun u um => by rw [same u um]; exact ⟨rfl, rfl, rfl⟩)
    exact I.next ht rfl rfl rfl B V (fun _ _ => rfl) (.same I same) (mem (.head _))
      (fit.congr (by simpa [State.move, State.set] using fit.env) rfl rfl rfl
        ⟨by simpa [State.move, State.set] using fit.fenced.1, by simpa [State.move, State.set] using fit.fenced.2⟩
          fit.ghost (by simp [State.move, State.set])
        (fun u um => by rw [same u um]; exact Nat.le_refl _) fun u um => by rw [same u um])
      (fun h => .inl h) (fun f fm => .inl fm) K.grown id
  · obtain ⟨sd, i, hi, rfl⟩ := mem_words.mp m
    rw [number_sound sz fit.env hn, initial_count F hi]
    have z : s.word (C.word sd i) = {} := (I.made sd i hi).resolve_right fun h => by
      refine ni ((fit.inited _ m ib).mpr ?_)
      rw [h]; exact Nat.ne_of_gt (F.heads_pos sd)
    have at_ : ∀ u, ((s.move t { s.lane t with pc := (s.lane t).pc + 1 }).set (C.word sd i)
      { count := C.heads l sd }).word u =
      if u = C.word sd i then { count := C.heads l sd } else s.word u := fun _ => rfl
    have same : ∀ u, u ≠ C.word sd i → ((s.move t { s.lane t with pc := (s.lane t).pc + 1 }).set (C.word sd i)
      { count := C.heads l sd }).word u = s.word u :=
      fun u h => if_neg h
    obtain ⟨R', B, V, K⟩ := quiet_core I F t (a := .init _)
      (word := ((s.move t { s.lane t with pc := (s.lane t).pc + 1 }).set (C.word sd i) { count := C.heads l sd }).word)
      nt rfl rfl (by simp) (fun u um => by
        rw [at_]; split
        · rename_i e; rw [e, z]; exact ⟨rfl, rfl, rfl⟩
        · exact ⟨rfl, rfl, rfl⟩)
    have mv : Moves C l t s ((s.move t { s.lane t with pc := (s.lane t).pc + 1 }).set (C.word sd i)
      { count := C.heads l sd }) := by
      refine ⟨fun u um => ?_, fun u um => ?_, fun u um h => ?_, fun sd' i' hi' => ?_⟩
      · rw [at_]; split
        · rename_i e; rw [e, z]; exact Nat.le_refl _
        · exact Nat.le_refl _
      · by_cases e : u = C.word sd i
        · exact .inl (e ▸ ib)
        · exact .inr (by rw [same u e])
      · rw [at_]; split
        · exact Nat.ne_of_gt (F.heads_pos sd)
        · exact h
      · rw [at_]; split
        · rename_i e; obtain ⟨rfl, rfl⟩ := F.word_inj hi' hi e; exact .inr rfl
        · exact I.made sd' i' hi'
    refine I.next (a := { a with inited := C.words.filter fun v => v = C.word sd i || a.inited.contains v })
      ht rfl rfl rfl B V (fun _ _ => rfl) mv (mem (.head _)) ?_ (fun h => .inl h)
      (fun f fm => .inl fm) K.grown id
    refine ⟨by simpa [State.move, State.set] using fit.env,
      fun u um => ⟨(fit.seen u um).1, Nat.le_trans (fit.seen u um).2 (mv.phase u (fit.seen u um).1)⟩, ?_,
      by simpa [State.move, State.set] using fit.synced,
      ⟨by simpa [State.move, State.set] using fit.fenced.1, by simpa [State.move, State.set] using fit.fenced.2⟩, fit.ghost⟩
    intro u um ub
    simp only [List.mem_filter, um, true_and, Bool.or_eq_true, decide_eq_true_eq, List.contains_iff_mem]
    rw [at_]; split
    · rename_i e; exact ⟨fun _ => Nat.ne_of_gt (F.heads_pos sd), fun _ => .inl e⟩
    · rename_i e; rw [← fit.inited u um ub]; exact ⟨fun h => h.resolve_left e, .inr⟩

theorem step_pass {t p x y} (H : Closed C k T) (ht : t < k.threads) (hi : k.code[(s.lane t).pc]? = some (.wait p x y))
    (ps : (s.word (x.off s.launch t (s.lane t))).phase % 2 ≠ y.eval s.launch t (s.lane t) % 2) :
    Moved C k l T gh cs pos R (s.move t { (s.lane t).put p 1 with waited := x.off s.launch t (s.lane t) :: (s.lane t).waited })
    (tr ++ [.step t (.pass (x.off s.launch t (s.lane t)) (s.word (x.off s.launch t (s.lane t))).phase)]) := by
  obtain ⟨a, next, fit, e, mem⟩ := I.lane H ht
  have W : Window l C.size := ⟨D.aligned, D.fits⟩
  obtain ⟨w, hw, c⟩ := step_wait hi e
  have hw := (barrier_sound W sz fit.env hw).1
  rw [I.launch, (offset_sound W sz fit.env hw).2.1] at ps ⊢
  have env : Env.sound l C.size (a.put p (some (.const 1))).env ((s.lane t).put p 1) :=
    put_sound fit.env (fun _ h => by cases h; rfl)
  obtain ⟨R', B, V, K⟩ := quiet_core I F t (a := .pass w (s.word w).phase) (word := s.word)
    (untouched fun c => by cases c <;> exact id) rfl rfl
    (fun w c e => by cases e; rfl) (fun _ _ => ⟨rfl, rfl, rfl⟩)
  have go : ∀ {gh' cs' pos' R' a'}, Core C l (tr ++ [.step t (.pass w (s.word w).phase)]) s.word s.flight gh' cs' pos' R' →
      Covers C (tr ++ [.step t (.pass w (s.word w).phase)]) cs' pos' → (∀ u, u ≠ t → gh' u = gh u) →
      ((s.lane t).pc + 1, a') ∈ next →
      a'.env = (a.put p (some (.const 1))).env → (∀ u ∈ a'.seen, u ∈ C.words ∧ 1 ≤ (s.word u).phase) →
      a'.inited = a.inited → a'.synced = a.synced →
      a'.ghost = gh' t → (a'.waited = false → C.free w = true ∧ a.waited = false) → a'.loaded = a.loaded →
      Grown C cs pos R cs' pos' R' (tr.length + 1) → (1 < (gh' t).due → 1 < (gh t).due) →
      Moved C k l T gh cs pos R (s.move t { (s.lane t).put p 1 with waited := w :: (s.lane t).waited })
      (tr ++ [.step t (.pass w (s.word w).phase)]) := by
    intro gh' cs' pos' R' a' B V gne m e1 e2 e3 e4 e6 e7 e8 keep due
    refine I.next ht rfl rfl rfl B V gne (.same I fun _ _ => rfl) (mem m) ?_ (fun h => .inl h) (fun f fm => .inl fm) keep due
    refine ⟨by rw [e1]; simpa [State.move] using env, e2, by rw [e3]; exact fit.inited,
      by rw [e4]; simpa [State.move, Lane.put] using fit.synced,
      ⟨fun h u um => ?_, by rw [e8]; simpa [State.move, Lane.put] using fit.fenced.2⟩, e6⟩
    obtain ⟨f, h⟩ := e7 h
    simp only [State.move, if_true, List.mem_cons] at um
    rcases um with rfl | um
    · intro m; obtain ⟨sd, i, hi, rfl⟩ := mem_words.mp m; exact absurd rfl (free_ne f sd i hi)
    · exact fit.fenced.1 h u um
  rcases c with ⟨f, rfl⟩ | ⟨m, sy, v, hv, lt, -, g, rfl, c⟩
  · exact go B V (fun _ _ => rfl) (.tail _ (.head _)) rfl fit.seen rfl rfl fit.ghost (fun h => ⟨f, h⟩) rfl K.grown id
  rw [number_sound sz fit.env hv] at ps
  have seen : ∀ u ∈ (if v = 0 then C.words.filter fun u => u = w || a.seen.contains u else a.seen), u ∈ C.words ∧
    1 ≤ (s.word u).phase := by
    intro u um
    split at um
    · rename_i z; subst z
      simp only [List.mem_filter, Bool.or_eq_true, decide_eq_true_eq, List.contains_iff_mem] at um
      rcases um.2 with h | h
      · subst h; exact ⟨um.1, by omega⟩
      · exact fit.seen u h
    · exact fit.seen u um
  rcases c with ⟨-, rfl⟩ | ⟨sd, side, aw, tk⟩
  · exact go B V (fun _ _ => rfl) (.tail _ (.head _)) rfl seen rfl rfl fit.ghost (fun h => by cases h) rfl K.grown id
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
  have ph : (s.word (C.word sd.flip (R'.taken sd t % C.depth))).phase + ahead sd = R'.taken sd t / C.depth + 1 := by
    rw [← wd]; exact ph
  obtain ⟨-, -, cs', pos', R'', B', ex, -⟩ := B.take F mt (p := tr.length)
    (a := .pass (C.word sd.flip (R'.taken sd t % C.depth)) (s.word (C.word sd.flip (R'.taken sd t % C.depth))).phase)
    (by simp) (by simp) tk all (fun _ => by
    rw [show (s.word (C.word sd.flip (R'.taken sd t % C.depth))).phase = R'.taken sd t / C.depth + 1 - ahead sd by omega])
  refine go B' (fun {i t' b} h tc => ?_) (fun u h => setg_ne h) (.tail _ (.head _)) rfl seen rfl rfl setg_self.symm
    (fun h => by cases h) rfl (K.trans ex).grown (by rw [setg_self, take_due tk]; exact id)
  obtain ⟨z, zm, zp, u⟩ := V h tc
  exact ⟨z, ex.ext.1 zm, (ex.ext.2 z zm).trans zp, u⟩

omit F D sz in
/-- A lane operates on a barrier `w`: the machine side of `arrive` and `expect`. -/
theorem Inv.signal {t w : Nat} {q : Lane} {e : Event} {v : Word} {a a' : Abs} {ds} (ht : t < k.threads)
    (h : Havoc ds (s.lane t) q)
    (fit : Fits C l s (gh t) t a) (mem : ∃ c ∈ (T t (l.lead t))[(s.lane t).pc + 1]?.getD [], c.covers a' = true)
    (wd : C.free w = true ∨ ((s.word w).count ≠ 0 ∧ v.count = (s.word w).count ∧ (s.word w).phase ≤ v.phase))
    (B : Core C l (tr ++ [e]) (fun u => if u = w then v else s.word u) s.flight gh' cs' pos' R')
    (V : Covers C (tr ++ [e]) cs' pos')
    (gne : ∀ u, u ≠ t → gh' u = gh u) (e1 : a'.env = (a.kill ds).env) (e2 : a'.seen = a.seen)
    (e3 : a'.inited = a.inited) (e4 : a'.synced = a.synced)
    (e7 : a'.waited = a.waited) (e8 : a'.loaded = a.loaded) (e6 : a'.ghost = gh' t)
    (keep : Grown C cs pos R cs' pos' R' (tr.length + 1)) (due : 1 < (gh' t).due → 1 < (gh t).due) :
    Moved C k l T gh cs pos R ((s.move t q).set w v) (tr ++ [e]) := by
  obtain ⟨h1, h2, h3, h4, h5, h6, -, -⟩ := h
  obtain ⟨mv, cnt⟩ := Moves.signal (s' := (s.move t q).set w v) (t := t) I (fun u um => by
    by_cases q : u = w
    · subst q
      rcases wd with f | c
      · obtain ⟨sd, i, hi, rfl⟩ := mem_words.mp um; exact absurd rfl (free_ne f sd i hi)
      · right; simpa [State.set] using c
    · exact .inl (if_neg q))
  refine I.next ht rfl rfl rfl B V gne mv (by rw [h1]; exact mem)
    (fit.congr (by rw [e1]; simpa [State.move, State.set] using kill_sound fit.env h4) e2 e3 e4
      ⟨by simpa [State.move, State.set, e7, h5] using fit.fenced.1,
        by simpa [State.move, State.set, e8, h6] using fit.fenced.2⟩ e6 (by simpa [State.move, State.set] using h2)
      mv.phase cnt)
    (fun h => .inl (h2 ▸ h)) (fun f fm => .inl fm) keep due

theorem step_arrives {t ds x n q} (J : Joined C k l s tr gh cs pos R) (W : Warped C k l s tr) (H : Closed C k T) (ht : t < k.threads)
    (hi : k.code[(s.lane t).pc]? = some (.arrive ds x n)) (hv : Havoc ds (s.lane t) q) :
    Moved C k l T gh cs pos R ((s.move t q).set (x.off s.launch t (s.lane t))
      ((s.word (x.off s.launch t (s.lane t))).arrive (n.eval s.launch t (s.lane t))))
      (tr ++ [.step t (.arrive (x.off s.launch t (s.lane t)) (s.word (x.off s.launch t (s.lane t))).phase)]) := by
  obtain ⟨a, next, fit, e, mem⟩ := I.lane H ht
  obtain ⟨w, hw, c⟩ := step_arrive hi e
  rw [I.launch, (offset_sound ⟨D.aligned, D.fits⟩ sz fit.env (barrier_sound ⟨D.aligned, D.fits⟩ sz fit.env hw).1).2.1]
  have nt : ¬ C.Touches (.arrive w (s.word w).phase) := untouched fun c => by cases c <;> exact id
  rcases c with ⟨f, rfl⟩ | ⟨m, sy, -, sd, g, side, mc, hn, snd, rfl⟩
  · obtain ⟨R', B, V, K⟩ := quiet_core I F t (a := .arrive w (s.word w).phase)
      (word := fun u => if u = w then (s.word w).arrive (n.eval l t (s.lane t)) else s.word u) nt rfl rfl (by simp)
      (fun u um => by
        obtain ⟨sd, i, hi, rfl⟩ := mem_words.mp um
        dsimp only; rw [if_neg fun h => free_ne f sd i hi h.symm]; exact ⟨rfl, rfl, rfl⟩)
    exact I.signal ht hv fit (mem (.head _)) (.inl f) B V (fun _ _ => rfl) rfl rfl rfl rfl rfl rfl fit.ghost K.grown id
  · have mt := F.side.mpr side
    rw [number_sound sz fit.env hn]
    rw [fit.ghost] at snd
    obtain ⟨rfl, way⟩ := send_cases snd
    have hs : C.slot (gh t) < C.depth := Nat.mod_lt _ F.depth
    have ct := I.ready t ht (fit.synced.mp sy) _ m
    obtain ⟨R', B, V, K⟩ := quiet_core I F t (a := .arrive _ (s.word (C.word sd (C.slot (gh t)))).phase)
      (word := s.word) nt rfl rfl (by simp) (fun _ _ => ⟨rfl, rfl, rfl⟩)
    rcases way with ⟨nw, hd, cl⟩ | ⟨mw, ld, du, rfl⟩
    · have th : (C.crew sd).mech = .threads := by revert mc nw; cases (C.crew sd).mech <;> simp [FencePolicy.Mech.manual]
      obtain ⟨cs', pos', R'', B', ex⟩ := B.arrive F mt th hd (p := tr.length) (by simp) (by simp) (I.count hs ct) cl
      refine I.signal ht hv fit (mem (.head _)) (.inr ⟨ct, arrive_word _ _⟩) B' (fun {i t' b} h tc => ?_)
        (fun u h => setg_ne h) rfl rfl rfl rfl rfl rfl setg_self.symm (K.trans ex).grown (by rw [setg_self, close_due cl]; exact id)
      obtain ⟨z, zm, zp, u⟩ := V h tc
      exact ⟨z, ex.ext.1 zm, (ex.ext.2 z zm).trans zp, u⟩
    -- The elected lane signals for its warp.
    have hh : C.head l sd t = t := by unfold Plan.head; rw [if_pos mw]; simpa [Launch.lead] using ld
    have hw : ∀ {u}, C.head l sd u = t → u / 32 = t / 32 := fun {u} h => by
      unfold Plan.head at h; rw [if_pos mw] at h; rw [← h]; exact (D.leader _).symm
    have tie := B.ties sd t mt
    have nh : (gh t).held = false := eq_false_of_ne_true fun h => by have := tie.owes.held h; omega
    have own := tie.owes.behind hh mc (by omega)
    have sl : C.slot (gh t) = R'.sent sd t % C.depth := Near.slot F.depth (own ▸ (tie.idle nh).1 ▸ tie.near)
    have own' : R.shut sd t = R'.sent sd t + 1 := by rw [← K.shut sd mw]; exact own
    obtain ⟨⟨j, Q, pq, cq, gj⟩, all⟩ := J.left sd mw t mt du
    obtain ⟨R2, B2, sh⟩ := B.send F mt mc hh (by omega)
      (fun u um hu => by rw [K.shut sd mw, ← own']; exact all u um (hw hu))
      (by rw [← sl]; exact I.count hs ct) fun u um hu x xm xa xw xe => by
        obtain ⟨P, y, pp, cp, ry, gi⟩ := J.stamp sd mw u um x xm xa xw
        have le : rallied k (P ++ [y]) ≤ rallied k Q := by
          have go : P ++ [y] <+: Q ∨ Q <+: P ++ [y] := by
            rcases W.comparable (hw hu) with h | h
            · exact List.prefix_or_prefix_of_prefix (pp.trans h) pq
            · exact List.prefix_or_prefix_of_prefix pp (pq.trans h)
          rcases go with h | h
          · exact h.sublist.countP_le ..
          rcases List.prefix_concat_iff.mp h with rfl | h
          · exact Nat.le_refl _
          · have := shuts_mono (C := C) h; omega
        have el : C.policy.electedLane = true := by
          have ok := F.check; simp only [Cert.View.check, Bool.and_eq_true] at ok
          exact (Cert.seated ok.1.1).elect sd _ (by rw [F.seats]; exact .head _) mw
        have up : ∀ {i : Nat} {a : Event}, tr[i]? = some a →
            (tr ++ [Event.step t (.arrive (C.word sd (C.slot (gh t))) (s.word (C.word sd (C.slot (gh t)))).phase)])[i]? = some a :=
          fun h => by rw [List.getElem?_append_left (lt_of_get h)]; exact h
        have last := List.getElem?_concat_length (l := tr)
          (a := Event.step t (.arrive (C.word sd (C.slot (gh t))) (s.word (C.word sd (C.slot (gh t)))).phase))
        have ph : (s.word (C.word sd (C.slot (gh t)))).phase = x.epoch / C.depth := by
          have hi := Nat.mod_lt (R'.sent sd t) F.depth
          have man : ((C.shape l).mech sd).manual = true := mc
          obtain ⟨-, -, -, -, -, eq⟩ := (slot_manual man).mp (B.good.slot sd _ hi)
          rw [sl, ← B.wired sd _ hi, xe]
          exact (B.good.holding mt (show R'.sent sd t + 1 ≤ R'.taken sd t by rw [(tie.idle nh).1]; omega)
            (Nat.le_of_eq ((eq t mt).trans (laps_at ..)))).1
        refine .trans (.one (.warp el (hw hu) (up gi) (up gj) le)) ⟨_, _, up gj⟩
          (.trans (.one (.po (up gj) last (lt_of_get gj))) ⟨_, _, last⟩ (.one ?_))
        rw [xe, ← sl, ← xe, ← ph]
        exact .arrive last
    rw [← sl] at B2
    exact I.signal ht hv fit (mem (.head _)) (.inr ⟨ct, arrive_word _ _⟩) B2 V (fun u h => setg_ne h) rfl rfl rfl rfl rfl rfl
      setg_self.symm ⟨K.ext, fun s w => by rw [sh]; exact K.shut s w, K.closes, .inl K.calm⟩ (by simp)

theorem step_expects {t ds x n q} (H : Closed C k T) (ht : t < k.threads)
    (hi : k.code[(s.lane t).pc]? = some (.expect ds x n)) (hv : Havoc ds (s.lane t) q) :
    Moved C k l T gh cs pos R ((s.move t q).set (x.off s.launch t (s.lane t))
      ((s.word (x.off s.launch t (s.lane t))).expect (n.eval s.launch t (s.lane t))))
      (tr ++ [.step t (.expect (x.off s.launch t (s.lane t)) (s.word (x.off s.launch t (s.lane t))).phase)]) := by
  obtain ⟨a, next, fit, e, mem⟩ := I.lane H ht
  obtain ⟨w, hw, c⟩ := step_expect hi e
  rw [I.launch, (offset_sound ⟨D.aligned, D.fits⟩ sz fit.env (barrier_sound ⟨D.aligned, D.fits⟩ sz fit.env hw).1).2.1]
  have nt : ¬ C.Touches (.expect w (s.word w).phase) := untouched fun c => by cases c <;> exact id
  rcases c with ⟨f, rfl⟩ | ⟨m, sy, sd, g, side, mc, ls, td, rfl, hn, rfl⟩
  · obtain ⟨R', B, V, K⟩ := quiet_core I F t (a := .expect w (s.word w).phase)
      (word := fun u => if u = w then (s.word w).expect (n.eval l t (s.lane t)) else s.word u) nt rfl rfl (by simp)
      (fun u um => by
        obtain ⟨sd, i, hi, rfl⟩ := mem_words.mp um
        dsimp only; rw [if_neg fun h => free_ne f sd i hi h.symm]; exact ⟨rfl, rfl, rfl⟩)
    exact I.signal ht hv fit (mem (.head _)) (.inl f) B V (fun _ _ => rfl) rfl rfl rfl rfl rfl rfl fit.ghost K.grown id
  · have mt := F.side.mpr side
    rw [number_sound sz fit.env hn]
    rw [fit.ghost] at ls
    have hs : C.slot g < C.depth := Nat.mod_lt _ F.depth
    have ct := I.ready t ht (fit.synced.mp sy) _ m
    obtain ⟨R', B, V, K⟩ := quiet_core I F t (a := .expect _ (s.word (C.word sd (C.slot g))).phase)
      (word := s.word) nt rfl rfl (by simp) (fun _ _ => ⟨rfl, rfl, rfl⟩)
    obtain ⟨hd, cs', pos', R1, B1, ex⟩ := B.lease F mt (p := tr.length)
      (a := .expect (C.word sd (C.slot g)) (s.word (C.word sd (C.slot g))).phase) (by simp) (by simp) ls
    have one : C.heads l sd = 1 := F.heads_one (by rw [mc]; rfl)
    obtain ⟨R2, B2, sh⟩ := B1.arm F mt mc (by rw [setg_self]; exact hd) (by rw [setg_self]; exact td)
      (by rw [setg_self]; exact (I.count hs ct).trans one)
    rw [setg_self, setg_setg] at B2
    have K := K.trans ex
    refine I.signal ht hv fit (mem (.head _)) (.inr ⟨ct, expect_word _ _⟩) B2 (fun {i t' b} h tc => ?_)
      (fun u h => setg_ne h) rfl rfl rfl rfl rfl rfl setg_self.symm
      ⟨K.ext, fun s w => by rw [sh]; exact K.shut s w, K.closes, .inl K.calm⟩ (by rw [setg_self, ← lease_due ls]; exact id)
    obtain ⟨z, zm, zp, u⟩ := V h tc
    exact ⟨z, ex.ext.1 zm, (ex.ext.2 z zm).trans zp, u⟩

theorem step_acts {t i b q} (H : Closed C k T) (ht : t < k.threads) (hi : k.code[(s.lane t).pc]? = some i)
    (ha : i.act s.launch t (s.lane t) = some b)
    (hv : Havoc i.defs (s.lane t) q) :
    Moved C k l T gh cs pos R { s.move t { q with loaded := q.loaded || i.loads, reads := q.reads + i.reads, groups := i.groups s.now q.groups } with
        flight := if b.async then s.flight ++ [⟨s.now, t, b⟩] else s.flight }
      (tr ++ [.step t b]) := by
  obtain ⟨a, next, fit, e, mem⟩ := I.lane H ht
  have ac : i.acts = true := by cases i <;> first | rfl | (simp [Instr.act] at ha)
  obtain ⟨b', g, hb, hp, sy, rfl⟩ := step_act hi ac e
  have := act_sound D sz fit.env hb
  rw [I.launch, this] at ha; cases ha
  have hp' := hp
  rw [fit.ghost] at hp'
  have V0 : Covers C tr cs pos := I.covers
  obtain ⟨cs', pos', R', B, V, K⟩ := I.core.perform F V0 hp'
  obtain ⟨h1, h2, h3, h4, h5, h6, -, -⟩ := hv
  refine I.next (a := { a.kill i.defs with ghost := g, loaded := a.loaded || i.loads }) ht rfl rfl rfl
    (by rw [I.now]; exact B) V (fun u h => setg_ne h) (.same I fun _ _ => rfl) (by rw [h1]; exact mem (.head _)) ?_
    (fun h => .inl (h2 ▸ h)) (fun f fm => ?_) K (by rw [setg_self, perform_due hp']; exact id)
  · exact fit.congr (by simpa [State.move] using kill_sound fit.env h4) rfl rfl rfl
      ⟨by simpa [State.move, h5] using fit.fenced.1, by simp [State.move, h6, fit.fenced.loaded]⟩ setg_self.symm
        (by simpa [State.move] using h2)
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
    Moved C k l T gh cs pos R { s with
        flight := s.flight.erase f, now := s.now + 1
        word := fun w => if f.act.word = some w then (s.word w).land f.act else s.word w }
      (tr ++ [.land f.pos f.tid f.act (f.act.word.elim 0 fun w => (s.word w).phase)]) := by
  have V0 : Covers C tr cs pos := I.covers
  obtain ⟨R', B, sh⟩ := I.core.land F m (fun w e => by unfold State.ready at rd; rw [e] at rd; exact rd)
    (fun sd i hi e => I.count hi (I.flew f m _ (mem_words.mpr ⟨sd, i, hi, rfl⟩) e))
  have cnt : ∀ w, (if f.act.word = some w then (s.word w).land f.act else s.word w).count = (s.word w).count := fun w => by
    split
    · exact (land_word _ _).1
    · rfl
  have phase : ∀ w, (s.word w).phase ≤ (if f.act.word = some w then (s.word w).land f.act else s.word w).phase := fun w => by
    split
    · exact (land_word _ _).2
    · exact Nat.le_refl _
  refine ⟨gh, cs, pos, R', ⟨I.launch, by simp [I.now], B, Covers.land V0, fun t ht => ?_, fun sd i hi => ?_,
    fun t ht sy w wm => ?_, fun g gm w wm e => ?_⟩, ⟨.refl, fun _ _ => by rw [sh], fun _ _ _ h _ => h, .inl .refl⟩, fun _ => id⟩
  · obtain ⟨a, am, fit⟩ := I.lanes t ht
    exact ⟨a, am, fit.congr fit.env rfl rfl rfl fit.fenced fit.ghost rfl (fun w _ => phase w) fun w _ => cnt w⟩
  · dsimp only
    by_cases e : f.act.word = some (C.word sd i)
    · exact .inr ((cnt _).trans (I.count hi (I.flew f m _ (mem_words.mpr ⟨sd, i, hi, rfl⟩) e)))
    · rw [if_neg e]; exact I.made sd i hi
  · dsimp only; rw [cnt]; exact I.ready t ht sy w wm
  · dsimp only; rw [cnt]; exact I.flew g (List.mem_of_mem_erase gm) w wm e

omit D sz in
/-- The lanes of a warp give a stage back where they meet. -/
theorem step_rallies {t} (J : Joined C k l s tr gh cs pos R) (H : Closed C k T) (ht : t < k.threads)
    (hi : k.code[(s.lane t).pc]? = some .rally) :
    Met C k l T cs pos (s.move t ((s.lane t).turn true ((s.lane t).pc + 1)))
      (tr ++ [.step t (.rally (rallied k (s.lane t).turns + 1))]) := by
  obtain ⟨a, next, fit, e, mem⟩ := I.lane H ht
  obtain ⟨g', hg, rfl⟩ := step_rally hi e
  rw [fit.ghost] at hg
  obtain ⟨R', B, V, K⟩ := quiet_core I F t (a := .rally (rallied k (s.lane t).turns + 1)) (word := s.word)
    (untouched fun c => by cases c <;> exact id) rfl rfl (by simp) (fun _ _ => ⟨rfl, rfl, rfl⟩)
  have led : ∀ x ∈ cs.tr, pos x.time < tr.length := fun x xm => I.core.ledger.bound (I.core.ledger.time x xm)
  have off : ∀ u, u ≠ t → ((s.move t ((s.lane t).turn true ((s.lane t).pc + 1))).lane u).turns = (s.lane u).turns :=
    fun u h => by simp [State.move, h]
  have on : ((s.move t ((s.lane t).turn true ((s.lane t).pc + 1))).lane t).turns = (s.lane t).turns ++ [((s.lane t).pc, true)] := by
    simp [State.move, Lane.turn]
  have fit' : ∀ {gh' : Nat → Ghost}, g' = gh' t → Fits C l (s.move t ((s.lane t).turn true ((s.lane t).pc + 1))) (gh' t) t
      { a with ghost := g' } := fun h => fit.congr (by simpa [State.move, Lane.turn] using fit.env) rfl rfl rfl
    ⟨by simpa [State.move, Lane.turn] using fit.fenced.1, by simpa [State.move, Lane.turn] using fit.fenced.2⟩ h
    (by simp [State.move, Lane.turn]) (fun _ _ => Nat.le_refl _) fun _ _ => rfl
  rcases rally_cases hg with ⟨rfl, far⟩ | ⟨sd, g1, side, mw, ry, hd, cl, rfl⟩
  · refine ⟨gh, cs, pos, R', I.move ht rfl rfl rfl B V (fun _ _ => rfl) (.same I fun _ _ => rfl) (mem (.head _)) (fit' rfl)
      (fun h => .inl h) (fun f fm => .inl fm), J.next led (fun sd w u m => ?_) (K.grown (n := 0)) fun _ => id, K.ext, K.calm⟩
    by_cases eu : u = t
    · subst eu; exact .inr ⟨_, on, far sd (F.side.mp m) w⟩
    · exact .inl (off u eu)
  have mt := F.side.mpr side
  obtain ⟨cs', pos', R2, B2, ex, cm, sh, -, cx⟩ := B.close F mt (by rw [mw]; rfl) hd (p := tr.length)
    (a := .rally (rallied k (s.lane t).turns + 1)) (by simp) (by simp)
    (due := if l.lead t then 1 else 0) cl (fun h => by
      unfold Plan.head at h; rw [if_pos mw] at h; simp [Launch.lead, h])
    (fun tm => ⟨rfl, by dsimp only; rw [mw]; exact ⟨_, rfl⟩⟩)
  rw [K.shut sd mw] at sh cx
  have sh' : ∀ sd', (C.crew sd').mech = .warps → ∀ u, u ≠ t → R2.shut sd' u = R.shut sd' u := fun sd' w u h => by
    rw [sh, set2_other fun c => h c.2, K.shut sd' w]
  have st : R2.shut sd t = R.shut sd t + 1 := by rw [sh]; simp
  have one : ∀ {sd'}, t ∈ C.lanes l sd' → sd' = sd := fun m => by
    have := F.side.mp m; rw [side] at this; exact (Option.some.inj this).symm
  have more : C.shuts ((s.lane t).turns ++ [((s.lane t).pc, true)]) = C.shuts (s.lane t).turns + 1 := by
    rw [Plan.shuts, List.countP_append, List.countP_cons, ry]; rfl
  have pre : ∀ u, (s.lane u).turns <+: ((s.move t ((s.lane t).turn true ((s.lane t).pc + 1))).lane u).turns := fun u => by
    by_cases eu : u = t
    · subst eu; rw [on]; exact List.prefix_append ..
    · rw [off u eu]; exact List.prefix_rfl
  refine ⟨_, cs', pos', R2, I.move ht rfl rfl rfl B2 (fun {i t' b} h tc => ?_) (fun u h => setg_ne h) (.same I fun _ _ => rfl)
    (mem (.head _)) (fit' setg_self.symm) (fun h => .inl h) (fun f fm => .inl fm),
    ⟨fun sd' w u m => ?_, fun sd' w u m x xm xa xw => ?_, fun sd' w u m d => ?_⟩, ex, cm⟩
  · obtain ⟨z, zm, zp, u⟩ := V h tc
    exact ⟨z, ex.1 zm, (ex.2 z zm).trans zp, u⟩
  · by_cases eu : u = t
    · subst eu; obtain rfl := one m
      rw [st, on, more, J.tally _ w u m]
    · rw [sh' sd' w u eu, off u eu]; exact J.tally sd' w u m
  · rcases cx x xm sd' xa with x0 | ⟨rfl, w', e', p'⟩
    · obtain ⟨P, y, p, c, r, g⟩ := J.stamp sd' w u m x x0 xa xw
      exact ⟨P, y, p.trans (pre u), c, r, by rw [ex.2 x x0, List.getElem?_append_left (led x x0)]; exact g⟩
    · obtain rfl := F.inj m mt (xw.symm.trans w')
      refine ⟨_, _, by rw [on]; exact List.prefix_rfl, by rw [e', J.tally _ w u m], ry, ?_⟩
      rw [p', show rallied k ((s.lane u).turns ++ [((s.lane u).pc, true)]) = rallied k (s.lane u).turns + 1 by
        rw [rallied, List.countP_append, List.countP_cons, hi]; rfl]
      simp
  · by_cases eu : u = t
    · subst eu; rw [setg_self] at d; dsimp only at d; split at d <;> omega
    · rw [setg_ne eu] at d
      obtain ⟨⟨j, P, p, c, g⟩, all⟩ := J.left sd' w u m d
      rw [sh' sd' w u eu]
      refine ⟨⟨j, P, p.trans (pre u), c, by rw [List.getElem?_append_left (lt_of_get g)]; exact g⟩, fun v vm vw => ?_⟩
      have := all v vm vw
      by_cases ev : v = t
      · subst ev; obtain rfl := one vm; omega
      · rw [sh' sd' w v ev]; exact this

omit D sz in
theorem step_disperses {t} (J : Joined C k l s tr gh cs pos R) (W : Warped C k l s tr) (H : Closed C k T) (ht : t < k.threads)
    (hi : k.code[(s.lane t).pc]? = some .disperse)
    (all : ∀ u < k.threads, u / 32 = t / 32 → rallied k (s.lane t).turns ≤ rallied k (s.lane u).turns ∨
      k.code[(s.lane u).pc]? = some .ret) :
    Met C k l T cs pos (s.move t { s.lane t with pc := (s.lane t).pc + 1 })
      (tr ++ [.step t (.disperse (rallied k (s.lane t).turns))]) := by
  obtain ⟨a, next, fit, e, mem⟩ := I.lane H ht
  obtain ⟨R', B, V, K⟩ := quiet_core I F t (a := .disperse (rallied k (s.lane t).turns)) (word := s.word)
    (untouched fun c => by cases c <;> exact id) rfl rfl (by simp) (fun _ _ => ⟨rfl, rfl, rfl⟩)
  unfold Plan.step at e; rw [hi] at e; cases e
  have same : ∀ u, ((s.move t { s.lane t with pc := (s.lane t).pc + 1 }).lane u).turns = (s.lane u).turns := fun u => by
    by_cases h : u = t
    · subst h; simp [State.move]
    · simp [State.move, h]
  have J1 := J.next (s' := s.move t { s.lane t with pc := (s.lane t).pc + 1 })
    (e := .step t (.disperse (rallied k (s.lane t).turns))) (fun x xm => I.core.ledger.bound (I.core.ledger.time x xm))
    (fun _ _ u _ => .inl (same u)) (K.grown (n := 0)) fun _ => id
  refine ⟨_, cs, pos, R', I.move ht rfl rfl rfl (B.leave t (d := if (gh t).due = 0 then 0 else 2) (by split <;> simp [*])) V
    (fun u h => setg_ne h) (.same I fun _ _ => rfl) (mem (.head _)) ?_ (fun h => .inl h) (fun f fm => .inl fm),
    ⟨J1.tally, J1.stamp, fun sd w u m d => ?_⟩, K.ext, K.calm⟩
  · rw [setg_self, ← fit.ghost]
    exact fit.congr (by simpa [State.move] using fit.env) rfl rfl rfl
      ⟨by simpa [State.move] using fit.fenced.1, by simpa [State.move] using fit.fenced.2⟩ rfl (by simp [State.move])
      (fun _ _ => Nat.le_refl _) fun _ _ => rfl
  by_cases eu : u = t
  · subst eu
    refine ⟨⟨tr.length, _, by rw [same]; exact List.prefix_rfl, by rw [K.shut sd w]; exact (J.tally sd w u m).symm, by simp⟩,
      fun v vm vw => ?_⟩
    rw [K.shut sd w, J.tally sd w u m, J.tally sd w v vm]
    rcases all v (F.bound sd v vm) vw with r | r
    · rcases W.comparable vw with h | h
      · exact shuts_tight W.rallies h r
      · exact shuts_mono h
    · exact shuts_mono (W.ended (F.bound sd v vm) r u ht vw.symm)
  · rw [setg_ne eu] at d; exact J1.left sd w u m d

/-- Every transition keeps the invariant. -/
theorem Inv.step (H : Closed C k T) {e} (h : Step k s e s') (J : Joined C k l s tr gh cs pos R) (G : Grouped C l tr cs pos)
    (W : Warped C k l s tr) : Holds C k l T s' (tr ++ [e]) := by
  have grp : ∀ {gh' cs' pos' R'}, Inv C k l T s' (tr ++ [e]) gh' cs' pos' R' → Ext cs pos cs' pos' →
      (Calm cs cs' ∨ ∃ x, cs'.tr = x :: cs.tr ∧ x.time = cs.tr.length ∧ pos' x.time + 1 = tr.length + 1) →
      Grouped C l (tr ++ [e]) cs' pos' := fun I' ext new => by
    refine G.next F I.core.log I.core.ledger I'.core.ledger ext new fun t n p ee gp => ?_
    rw [← W.queued t] at gp
    cases h with
    | act _ _ _ _ _ d => cases ee; exact d n p rfl gp
    | _ => cases ee
  have met : Met C k l T cs pos s' (tr ++ [e]) → Holds C k l T s' (tr ++ [e]) := by
    rintro ⟨gh', cs', pos', R', I', J', ext, calm⟩; exact ⟨gh', cs', pos', R', I', J', grp I' ext (.inl calm)⟩
  have go : Moved C k l T gh cs pos R s' (tr ++ [e]) → (∀ t n, e ≠ .step t (.rally n)) → Holds C k l T s' (tr ++ [e]) := by
    rintro ⟨gh', cs', pos', R', I', K, due⟩ ne
    refine ⟨gh', cs', pos', R', I', J.next (fun x xm => I.core.ledger.bound (I.core.ledger.time x xm)) (fun sd w u m => ?_) K due,
      grp I' K.ext (by simpa using K.groups)⟩
    exact (Script.unrallied h ne u).imp id fun ⟨y, e, n⟩ => ⟨y, e, eq_false_of_ne_true fun c => n (W.rallies _ c)⟩
  cases h with
  | rally ht hi => exact met (step_rallies I F J H ht hi)
  | disperse ht hi all => exact met (step_disperses I F J W H ht hi all)
  | loc ht hi L => exact go (step_loc I F D sz H ht hi L) (by simp)
  | sync ht hi all => exact go (step_sync I F H ht hi all) (by simp)
  | cast ht hi air => exact go (step_cast I F H ht hi fun r e m => W.shared ht (e ▸ hi) m (I.launch ▸ air r e)) (by simp)
  | init ht hi => exact go (step_made I F D sz H ht hi) (by simp)
  | pass ht hi ps => exact go (step_pass I F D sz H ht hi ps) (by simp)
  | arrive ht hi hv => exact go (step_arrives I F D sz J W H ht hi hv) (by simp)
  | expect ht hi hv => exact go (step_expects I F D sz H ht hi hv) (by simp)
  | act ht hi ha hv _ _ => exact go (step_acts I F D sz H ht hi ha hv) (fun _ _ e => act_plain ha e)
  | land m rd => exact go (step_land I F m rd) (by simp)

end

/-! ## Soundness -/

theorem reach_holds {decode : String → Option Program} (F : C.Fit l k.threads)
    (D : Domain C.size C.steady C.bytes C.spans l) (sz : 0 < C.size) (H : Closed C k T) (lay : C.ok k = true) {S : Script}
    (script : S.ok k C.steady = true) (shared : C.shared.all (S.shares k) = true) {s tr}
    (h : Verified.Reach (semantics decode C.profile) k l s tr) : s.1 = k ∧ Holds C k l T s.2 tr := by
  induction h with
  | init h => obtain ⟨q, q0, rfl⟩ := h; exact ⟨rfl, start_holds F H q0⟩
  | step r h ih =>
    obtain ⟨rfl, gh, cs, pos, R, I, J, G⟩ := ih
    exact ⟨h.1, I.step F D sz H h.2 J G (warped script shared lay D r)⟩

theorem keyed_sound {α} [BEq α] [LawfulBEq α] {xs : List (Nat × α)} (h : keyed xs = true) :
    ∀ x ∈ xs, xs.lookup x.1 = some x.2 := by
  intro x m
  unfold keyed at h; rw [List.all_eq_true] at h
  exact eq_of_beq (h x m)

/-- The decoder `wdcheck` runs. -/
def ptx (text : String) : Option Program := (Ptx.decode text).toOption

/-- **What `verified` means.** `wdcheck` prints it for a channel after it computed the premises: an accepted channel is
defined (V1) and race free (V2) on every launch in its domain, and there is one. -/
theorem wdcheck_sound {text : String} {split : Array (List Nat)} {S : Script} (read : Ptx.decode text = .ok k)
    (script : S.ok k C.steady = true) (shared : C.shared.all (S.shares k) = true) (sane : C.sane = true) (lay : C.ok k = true)
    (closed : ∀ t < k.threads, ∀ lead, ∃ T, C.closed k t lead split T = true) :
    ptx text = some k ∧ (∃ l, Domain C.size C.steady C.bytes C.spans l) ∧
    Verified.Defined k (contract ptx C.profile C.bytes C.spans) ∧
      Verified.RaceFree k (contract ptx C.profile C.bytes C.spans) := by
  unfold Plan.sane at sane
  simp only [Bool.and_eq_true, decide_eq_true_eq] at sane
  obtain ⟨⟨⟨sz, top⟩, kb⟩, ks⟩ := sane
  obtain ⟨T, cl⟩ : ∃ T : Tables, ∀ t < k.threads, ∀ b, C.closed k t b split (T t b) = true := by
    classical
    refine ⟨fun t b => if h : ∃ T, C.closed k t b split T = true then h.choose else #[], fun t lt b => ?_⟩
    dsimp only; rw [dif_pos (closed t lt b)]; exact (closed t lt b).choose_spec
  have H := closed_sound cl
  refine ⟨by unfold ptx; rw [read]; rfl, ⟨⟨0, fun w => 32 * w, fun pc => (C.bytes.lookup pc).getD 0,
    fun pc => (C.spans.lookup pc).getD (0, 0),
    fun _ => 0, fun _ _ _ _ => 0, fun _ _ => 0, true, fun _ _ _ _ _ => 0⟩, rfl, by simpa using top, fun w => by simp,
    fun x m => by dsimp only; rw [keyed_sound kb x m]; rfl, fun x m => by dsimp only; rw [keyed_sound ks x m]; rfl,
    fun _ => rfl⟩, ?_, ?_⟩
  · rintro l ⟨k', s⟩ tr D reach ⟨t, ht, fault⟩
    have F := C.fit l lay D.leader
    obtain ⟨rfl, gh, cs, pos, R, I, -, G⟩ := reach_holds F D sz H lay script shared reach
    obtain ⟨a, next, fit, e, -⟩ := I.lane H ht
    exact step_safe D sz F.depth I.launch fit (Script.sound script D.steadies reach ht) (I.ready t ht) e fault
  · refine raceFree_of_cells fun l s tr D reach i j hi hj ne c ai aj w => .inr ?_
    have F := C.fit l lay D.leader
    obtain ⟨rfl, gh, cs, pos, R, I, -, G⟩ := reach_holds F D sz H lay script shared reach
    have cov : C.profile.cover.has c := ai.elim And.left And.left
    exact (I.core.raceFree F I.covers G.drains (List.getElem?_eq_getElem hi) (List.getElem?_eq_getElem hj) ne cov
      (ai.imp And.right And.right) (aj.imp And.right And.right) (w.imp And.right And.right)).imp id .inl

#print axioms wdcheck_sound

end Warpdrive.Tier2
