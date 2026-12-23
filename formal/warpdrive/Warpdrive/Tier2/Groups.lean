import Warpdrive.Tier2.Acts

/-! # Groups of bulk stores

Tier 1 counts the groups its trace shows, the machine every one that the lane closed. A lane may close more than the
certificate says, and a wait then covers no less. -/
namespace Warpdrive.Tier2
open FencePolicy (Side)

/-! ## The machine's side -/

/-- When lane `t` closed a group, the newest first. -/
def queue (tr : List Event) (t : Nat) : List Nat :=
  ((List.range tr.length).filter fun m => tr[m]? = some (.step t .group)).reverse

theorem queue_snoc {tr : List Event} {e : Event} {t : Nat} :
    queue (tr ++ [e]) t = if e = .step t .group then tr.length :: queue tr t else queue tr t := by
  have old : (List.range tr.length).filter (fun m => (tr ++ [e])[m]? = some (.step t .group)) =
      (List.range tr.length).filter fun m => tr[m]? = some (.step t .group) :=
    List.filter_congr fun m h => by rw [List.getElem?_append_left (List.mem_range.mp h)]
  unfold queue
  rw [List.length_append, List.length_singleton, List.range_succ, List.filter_append, old]
  split <;> simp [*]

theorem groups_queue {tr : List Event} {t i : Nat} : groups tr t i tr.length = (queue tr t).countP (i < ·) := by
  unfold groups queue
  rw [List.countP_reverse, List.countP_filter]
  exact List.countP_congr fun m _ => by simp

theorem queue_desc {tr : List Event} {t : Nat} : (queue tr t).Pairwise (· > ·) := by
  unfold queue; rw [List.pairwise_reverse]; exact List.pairwise_lt_range.filter _

/-- The newest entries are those above `i`. -/
theorem nth_above : ∀ {xs : List Nat} {i n : Nat}, xs.Pairwise (· > ·) → n < xs.countP (i < ·) → ∃ p, xs[n]? = some p ∧ i < p
  | [], _, _, _, h => by simp at h
  | x :: xs, i, n, d, h => by
    rw [List.pairwise_cons] at d
    have up : i < x := by
      apply Classical.byContradiction; intro le
      have : (x :: xs).countP (i < ·) = 0 := List.countP_eq_zero.mpr fun y m => by
        rcases List.mem_cons.mp m with rfl | m
        · simpa using le
        · have := d.1 y m; simp; omega
      omega
    cases n with
    | zero => exact ⟨x, rfl, up⟩
    | succ n =>
      rw [List.countP_cons_of_pos (by simpa using up)] at h
      exact nth_above (n := n) d.2 (by omega)

theorem groups_snoc {tr : List Event} {e : Event} {t i : Nat} : groups (tr ++ [e]) t i (tr.length + 1) =
    groups tr t i tr.length + if i < tr.length ∧ e = .step t .group then 1 else 0 := by
  rw [← groups_append (u := [e]) (Nat.le_refl _)]
  unfold groups
  rw [List.range_succ, List.countP_append]
  simp [List.countP_cons]

/-! ## Both sides -/

/-- The groups that `u`'s lane closed after `u`. -/
def closed (es : List Cert.Event) (u : Cert.Event) : Nat :=
  es.countP fun c => c.act = .fence .bulkCommit ∧ c.who = u.who ∧ u.time < c.time

theorem groups_closed {es : List Cert.Event} {u : Cert.Event} {n : Nat} : Cert.groups es u n ≤ closed es u := by
  unfold Cert.groups closed
  rw [← List.countP_eq_length_filter]
  exact List.countP_mono_left fun c _ h => by simp only [decide_eq_true_eq] at h ⊢; exact ⟨h.1, h.2.1, h.2.2.1⟩

variable {C : Plan} {l : Launch} {T : Nat} {tr : List Event} {fl fl' : List Flight} {cs cs' : Cert.State} {pos pos' : Nat → Nat}

/-- A bulk store that a Tier 1 wait completes has read its source, and a wait of the lane covers it. -/
def Drains (C : Plan) (l : Launch) (tr : List Event) (cs : Cert.State) (pos : Nat → Nat) : Prop :=
  ∀ sd, ∀ t ∈ C.lanes l sd, ∀ x ∈ cs.tr, ∀ n, x.act = .fence (.bulkWait n) → x.who = C.part sd t →
    ∀ u ∈ cs.tr, (∃ s e, u.act = .use s e ∧ e.isBulkRead = true) → u.who = x.who → u.time < x.time →
      n < Cert.groups cs.tr u x.time → n < groups tr t (pos u.time) (pos x.time) ∧
        ∃ j a m g : Nat, tr[j]? = some (.land (pos u.time) t (.bulkStore a m) g)

structure Grouped (C : Plan) (l : Launch) (tr : List Event) (cs : Cert.State) (pos : Nat → Nat) : Prop where
  tally : ∀ sd, ∀ t ∈ C.lanes l sd, ∀ u ∈ cs.tr, u.who = C.part sd t → closed cs.tr u ≤ groups tr t (pos u.time) tr.length
  drains : Drains C l tr cs pos

theorem Grouped.next (G : Grouped C l tr cs pos) (F : C.Fit l T) (L : Log tr fl) {e : Event} {ph ph'}
    (led : C.Ledger l tr fl cs.tr pos ph) (led' : C.Ledger l (tr ++ [e]) fl' cs'.tr pos' ph')
    (ext : Ext cs pos cs' pos') (new : Calm cs cs' ∨ ∃ x, cs'.tr = x :: cs.tr ∧ x.time = cs.tr.length ∧ pos' x.time + 1 = tr.length + 1)
    (wait : ∀ t n p, e = .step t (.drain n) → (queue tr t)[n]? = some p →
      ∀ f ∈ fl, f.tid = t → (∃ x m, f.act = .bulkStore x m) → p ≤ f.pos) :
    Grouped C l (tr ++ [e]) cs' pos' := by
  have at_ : ∀ u ∈ cs.tr, pos' u.time = pos u.time ∧ pos u.time < tr.length := fun u m => ⟨ext.2 u m, led.bound (led.time u m)⟩
  have len : (tr ++ [e]).length = tr.length + 1 := by simp
  have more : ∀ {t i}, groups tr t i tr.length ≤ groups (tr ++ [e]) t i (tr ++ [e]).length := by
    intro t i; rw [len, groups_snoc]; exact Nat.le_add_right ..
  -- What is old stays.
  have keep : ∀ {x u n}, x ∈ cs.tr → u ∈ cs.tr → Cert.groups cs'.tr u x.time = Cert.groups cs.tr u x.time →
      ∀ sd, ∀ t ∈ C.lanes l sd, x.act = .fence (.bulkWait n) → x.who = C.part sd t →
      (∃ s e, u.act = .use s e ∧ e.isBulkRead = true) → u.who = x.who → u.time < x.time → n < Cert.groups cs'.tr u x.time →
      n < groups (tr ++ [e]) t (pos' u.time) (pos' x.time) ∧
        ∃ j a m g : Nat, (tr ++ [e])[j]? = some (.land (pos' u.time) t (.bulkStore a m) g) := by
    intro x u n xm um same sd t m xa xw ue uw lt h
    obtain ⟨g, j, a, b, c, d⟩ := G.drains sd t m x xm n xa xw u um ue uw lt (same ▸ h)
    rw [(at_ x xm).1, (at_ u um).1, groups_append (Nat.le_of_lt (at_ x xm).2)]
    exact ⟨g, j, a, b, c, by rw [List.getElem?_append_left (lt_of_get d)]; exact d⟩
  rcases new with ⟨es, etr, calm⟩ | ⟨x0, etr, x0t, x0p⟩
  · have mem : ∀ u ∈ cs'.tr, u.time < cs.tr.length → u ∈ cs.tr := fun u um lt => by
      rw [etr] at um
      exact (List.mem_append.mp um).resolve_left fun h => absurd (calm u h).2 (by omega)
    have none : ∀ c ∈ es, c.act ≠ .fence .bulkCommit := fun c cm h => by have := (calm c cm).1; rw [h] at this; cases this
    have same : ∀ u, closed cs'.tr u = closed cs.tr u := fun u => by
      unfold closed
      rw [etr, List.countP_append, List.countP_eq_zero.mpr fun c cm h => none c cm (by simp at h; exact h.1), Nat.zero_add]
    have same' : ∀ u n, Cert.groups cs'.tr u n = Cert.groups cs.tr u n := fun u n => by
      unfold Cert.groups
      rw [etr, List.filter_append, List.filter_eq_nil_iff.mpr fun c cm h => none c cm (by simp at h; exact h.1), List.nil_append]
    refine ⟨fun sd t m u um uw => ?_, fun sd t m x xm n xa xw u um ue uw lt h => ?_⟩
    · rw [same]
      by_cases o : u.time < cs.tr.length
      · have um := mem u um o
        rw [(at_ u um).1]; exact Nat.le_trans (G.tally sd t m u um uw) more
      · have : closed cs.tr u = 0 := List.countP_eq_zero.mpr fun c cm h => by
          have := led.time c cm; simp at h; omega
        omega
    · have xm : x ∈ cs.tr := by
        rw [etr] at xm
        exact (List.mem_append.mp xm).resolve_left fun h => by have := (calm x h).1; rw [xa] at this; cases this
      exact keep xm (mem u um (Nat.lt_trans lt (led.time x xm))) (same' ..) sd t m xa xw ue uw lt h
  · have x0m : x0 ∈ cs'.tr := by rw [etr]; exact .head _
    obtain ⟨s, t0, m0, w0, a0, g0, me⟩ := led'.shows x0 x0m
    have p0 : pos' x0.time = tr.length := by omega
    rw [p0] at g0
    have ee : e = .step t0 a0 := by simpa using g0
    have old : ∀ u ∈ cs'.tr, u.time < cs.tr.length → u ∈ cs.tr := fun u um lt => by
      rw [etr] at um
      rcases List.mem_cons.mp um with rfl | um
      · omega
      · exact um
    have lane : ∀ {sd t}, t ∈ C.lanes l sd → x0.who = C.part sd t → t = t0 := fun {sd t} m w => by
      apply Classical.byContradiction; intro ne
      exact (F.part_ne m0 m fun h => ne h.2).2.1 (w.symm.trans w0)
    refine ⟨fun sd t m u um uw => ?_, fun sd t m x xm n xa xw u um ue uw lt h => ?_⟩
    · have low : ∀ c ∈ cs.tr, c.time < cs.tr.length := led.time
      by_cases o : u.time < cs.tr.length
      · have um := old u um o
        have T0 := G.tally sd t m u um uw
        rw [(at_ u um).1, etr, closed, List.countP_cons, len, groups_snoc]
        change closed cs.tr u + _ ≤ _
        refine Nat.add_le_add T0 ?_
        split
        · rename_i c
          simp only [decide_eq_true_eq] at c
          obtain rfl := lane m (c.2.1.trans uw)
          unfold Plan.Means at me; rw [c.1] at me
          rw [if_pos ⟨(at_ u um).2, by rw [ee, me]⟩]; exact Nat.le_refl _
        · exact Nat.zero_le _
      · have : closed cs'.tr u = 0 := List.countP_eq_zero.mpr fun c cm h => by
          simp only [decide_eq_true_eq] at h
          have : c.time ≤ cs.tr.length := by
            rw [etr] at cm
            rcases List.mem_cons.mp cm with rfl | cm
            · omega
            · exact Nat.le_of_lt (low c cm)
          omega
        omega
    · have um : u ∈ cs.tr := by
        refine old u um (Nat.lt_of_lt_of_le lt ?_)
        have := led'.time x xm; rw [etr, List.length_cons] at this; omega
      rw [etr] at xm
      rcases List.mem_cons.mp xm with rfl | xm
      · obtain rfl := lane m xw
        unfold Plan.Means at me; rw [xa] at me; dsimp only at me
        have c0 : closed cs'.tr u = closed cs.tr u := by
          rw [etr, closed, List.countP_cons_of_neg (by simp [xa])]; rfl
        have n1 := Nat.lt_of_lt_of_le h (Nat.le_trans groups_closed (c0 ▸ G.tally sd t m u um (uw.trans xw)))
        rw [p0, (at_ u um).1, groups_append (Nat.le_refl _)]
        refine ⟨n1, ?_⟩
        rw [groups_queue] at n1
        obtain ⟨p, gp, lp⟩ := nth_above queue_desc n1
        obtain ⟨s1, e1, ua, br⟩ := ue
        obtain ⟨s2, t2, m2, w2, a2, g2, me2⟩ := led.shows u um
        have tt : t2 = t := by
          apply Classical.byContradiction; intro ne
          exact (F.part_ne m m2 fun h => ne h.2).2.1 (w2.symm.trans (uw.trans xw))
        subst tt
        have st : ∃ y b, a2 = .bulkStore y b := by
          unfold Plan.Means at me2; rw [ua] at me2
          obtain ⟨-, dz⟩ := me2
          simp only [Cert.Effect.isBulkRead, beq_iff_eq] at br; subst br
          cases a2 <;> simp [Plan.Does, fill] at dz
          exact ⟨_, _, rfl⟩
        obtain ⟨y, b, rfl⟩ := st
        rcases L.all g2 rfl with f | ⟨j, g, h⟩
        · have := wait _ n p (ee.trans (by rw [me])) gp _ f rfl ⟨y, b, rfl⟩
          dsimp only at this; omega
        · exact ⟨j, y, b, g, by rw [List.getElem?_append_left (lt_of_get h)]; exact h⟩
      · refine keep xm um ?_ sd t m xa xw ue uw lt h
        unfold Cert.groups
        rw [etr, List.filter_cons_of_neg]
        have := led.time x xm; simp only [decide_eq_true_eq]; omega

end Warpdrive.Tier2
