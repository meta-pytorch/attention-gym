import Warpdrive.GradeF.Code

/-! Restore local steps to a ranked visible graph. Each rank has room before its
visible nodes for a whole lane of local steps, ordered by their lane positions. -/

namespace Warpdrive.GradeF

theorem finiteLive (b : Book) : ∃ xs : List Node, ∀ x, Live b x → x ∈ xs := by
  refine ⟨(List.finRange 64).flatMap fun i => (b i).flatMap fun x =>
    x :: (List.finRange 4096).map fun j => {x with beat := some j}, ?_⟩
  intro x hx
  refine List.mem_flatMap.mpr ⟨x.tid, List.mem_ofFn.mpr ⟨_, rfl⟩, ?_⟩
  refine List.mem_flatMap.mpr ⟨x.issue, hx.1, ?_⟩
  cases x with
  | mk t op s beat =>
    cases beat with
    | none => exact List.mem_cons_self
    | some j => exact List.mem_cons_of_mem _ (List.mem_map.mpr ⟨j, List.mem_ofFn.mpr ⟨_, rfl⟩, rfl⟩)

@[simp] theorem live_erase {b : Book} {x : Node} : Live (erase b) x ↔ Live b x ∧ x.vis := by
  simp [Live, erase, Node.vis, Node.issue, and_assoc, and_left_comm, and_comm]

private theorem before_iff_sublist {b : Book} {x y : Node} :
    Before b y x ↔ ∃ i, [y, x].Sublist (b i) := by
  constructor
  · rintro ⟨i, pre, mid, post, h⟩
    exact ⟨i, List.cons_sublist_iff.mpr ⟨_, _, h, by simp, List.singleton_sublist.mpr (by simp)⟩⟩
  · rintro ⟨i, h⟩
    obtain ⟨l, r, he, hl, hr⟩ := List.cons_sublist_iff.mp h
    obtain ⟨pre, a, rfl⟩ := List.mem_iff_append.mp hl
    obtain ⟨c, post, rfl⟩ := List.mem_iff_append.mp (List.singleton_sublist.mp hr)
    exact ⟨i, pre, a ++ c, post, by simpa [List.append_assoc] using he⟩

@[simp] theorem before_erase {b : Book} {x y : Node} :
    Before (erase b) y x ↔ Before b y x ∧ y.vis ∧ x.vis := by
  rw [before_iff_sublist, before_iff_sublist]
  constructor
  · rintro ⟨i, h⟩
    refine ⟨⟨i, h.trans List.filter_sublist⟩, ?_, ?_⟩
    · exact of_decide_eq_true (List.mem_filter.mp (h.subset (by simp : y ∈ [y, x]))).2
    · exact of_decide_eq_true (List.mem_filter.mp (h.subset (by simp : x ∈ [y, x]))).2
  · rintro ⟨⟨i, h⟩, hy, hx⟩
    exact ⟨i, by simpa [erase, hy, hx] using h.filter (fun z => decide z.vis)⟩

theorem prior_of_erase {b : Book} {x y : Node} : Prior (erase b) y x → Prior b y x := by
  rintro (h | ⟨hx, h | ⟨z, h, hy⟩⟩)
  · exact .inl h
  · exact .inr ⟨hx, .inl (before_erase.mp h).1⟩
  · exact .inr ⟨hx, .inr ⟨z, (before_erase.mp h).1, hy⟩⟩

private def upper {α : Type} (f : α → Nat) (xs : List α) :=
  xs.foldr (fun a n => max (f a) n) 0

private theorem upper_le {α : Type} {f : α → Nat} {xs : List α} {n : Nat} :
    upper f xs ≤ n ↔ ∀ a ∈ xs, f a ≤ n := by
  induction xs with
  | nil => simp [upper]
  | cons a xs ih =>
    change max (f a) (upper f xs) ≤ n ↔ _
    simp [Nat.max_le, ih]

private theorem idx_split {α : Type} [DecidableEq α] {xs pre post : List α} {x : α}
    (hn : xs.Nodup) (he : xs = pre ++ x :: post) : xs.idxOf x = pre.length := by
  subst xs
  have hx : x ∉ pre := fun h => (List.pairwise_append.mp hn).2.2 x h x List.mem_cons_self rfl
  simp [List.idxOf_append, hx]

private def pos (b : Book) (x : Node) := (b x.tid).idxOf x

private def earlier (b : Book) (x : Node) := (b x.tid).take (pos b x)

private theorem split_lane {b : Book} (hp : Proper b) {i : Thread} {x : Node} {pre post : List Node}
    (he : b i = pre ++ x :: post) :
    Live b x ∧ pos b x = pre.length ∧ earlier b x = pre := by
  have hm : x ∈ b i := by rw [he]; simp
  obtain ⟨ht, hb⟩ := hp.lane _ _ hm
  have issue : x.issue = x := by simp [Node.issue, ← hb]
  have hi : pos b x = pre.length := by
    unfold pos
    rw [ht]
    exact idx_split (hp.nodup i) he
  exact ⟨⟨by rwa [issue, ht], fun h => (h hb).elim⟩, hi, by rw [earlier, hi, ht, he, List.take_left]⟩

private theorem before_data {b : Book} (hp : Proper b) {y x : Node} (h : Before b y x) :
    Live b y ∧ pos b y < pos b x ∧ y ∈ earlier b x ∧ earlier b y ⊆ earlier b x := by
  obtain ⟨i, pre, mid, post, he⟩ := h
  obtain ⟨_, ix, ex⟩ := split_lane hp he
  rw [List.append_assoc, List.cons_append] at he
  obtain ⟨hy, iy, ey⟩ := split_lane hp he
  rw [ix, iy, ex, ey]
  exact ⟨hy, by simp, by simp, fun _ hm => List.mem_append_left _ hm⟩

private theorem earlier_before {b : Book} (hp : Proper b) {x y : Node} (hx : Live b x)
    (hb : x.beat = none) (hy : y ∈ earlier b x) : Before b y x := by
  have issue : x.issue = x := by simp [Node.issue, ← hb]
  have hm := hx.1
  rw [issue] at hm
  obtain ⟨pre, post, he⟩ := List.mem_iff_append.mp hm
  rw [(split_lane hp he).2.2] at hy
  obtain ⟨a, c, rfl⟩ := List.mem_iff_append.mp hy
  exact ⟨_, a, c, post, he⟩

/-- The first tier strictly above every earlier visible node, or zero if there are none. -/
private def gap (b : Book) (r : Node → Nat) (x : Node) :=
  upper (fun y => if y.vis then r y + 1 else 0) (earlier b x)

private theorem gap_le {b : Book} {r : Node → Nat} {x : Node} {n : Nat} :
    gap b r x ≤ n ↔ ∀ y ∈ earlier b x, y.vis → r y < n := by
  rw [gap, upper_le]
  apply forall_congr'
  intro y
  by_cases h : y.vis <;> simp [h] <;> rfl

private theorem pure_issue {b : Book} {x : Node} (hx : Live b x) (hv : ¬ x.vis) :
    x.beat = none := by
  by_cases h : x.beat = none
  · exact h
  obtain ⟨d, a, u, v, he⟩ := hx.2 h
  exact (hv (by simp [Node.vis, he])).elim

private theorem peer_vis {y z : Node} (h : Peer y z) : y.vis ∧ z.vis := by
  have hz : z.vis := by
    rcases h.2.2.2 with he | ⟨⟨k, he | he⟩, _⟩ <;> simp [Node.vis, he]
  exact ⟨by rwa [Node.vis, h.1], hz⟩

theorem liftRank {b : Book} {ready : (Node → Prop) → Node → Prop}
    (hp : Proper b) (hs : ∀ d x, ¬ x.vis → ready d x) {r : Node → Nat} {k : Nat}
    (hr : ByRank (GraphOf (erase b) ready) r k)
    (hc : ∀ z x y, Before b z x → Peer y z → Live b y ∧ r y = r z)
    (hi : ∀ z x, Before (erase b) z x → r z < r x) :
    ∃ R K, ByRank (GraphOf b ready) R K ∧
      (∀ x, Live b x → x.vis → (R x < K ↔ r x < k)) ∧
      (∀ x, Live b x → ¬ x.vis → (∀ y, Prior b y x → y.vis → r y < k) → R x < K) := by
  obtain ⟨xs, cover⟩ := finiteLive b
  let width := upper (fun x => pos b x + 1) xs
  have fits (x : Node) (hx : Live b x) : pos b x < width :=
    upper_le.mp (Nat.le_refl width) x (cover x hx)
  let base (n : Nat) := n * (width + 1)
  let mark (n : Nat) := base n + width
  let R (x : Node) := if x.vis then mark (r x) else base (gap b r x) + pos b x
  have mono {m n : Nat} (h : m ≤ n) : base m ≤ base n := Nat.mul_le_mul_right _ h
  have sep {m n : Nat} (h : m < n) : mark m < base n := by
    have h' := mono (m := m + 1) h
    rw [show base (m + 1) = base m + (width + 1) by simp [base, Nat.add_mul]] at h'
    unfold mark
    omega
  have marks {m n : Nat} : mark m < mark n ↔ m < n := by
    constructor
    · intro h
      exact Nat.lt_of_not_ge fun hn => Nat.not_lt_of_ge (Nat.add_le_add_right (mono hn) _) h
    · intro h
      exact Nat.lt_of_lt_of_le (sep h) (Nat.le_add_right _ _)
  have visible (x : Node) (hv : x.vis) : R x = mark (r x) := if_pos hv
  have below (x : Node) (hx : Live b x) (hn : ¬ x.vis) {n : Nat} (h : gap b r x ≤ n) :
      R x < mark n := by
    rw [show R x = _ from if_neg hn]
    exact Nat.add_lt_add_of_le_of_lt (mono h) (fits x hx)
  have ordered (y x : Node) (hx : Live b x) (h : Before b y x) (hb : x.beat = none) : R y < R x := by
    obtain ⟨hy, lt, mem, sub⟩ := before_data hp h
    have lower := gap_le.mp (Nat.le_refl (gap b r x))
    have hgap : gap b r y ≤ gap b r x := gap_le.mpr fun z hz => lower z (sub hz)
    by_cases vx : x.vis
    · rw [visible x vx]
      by_cases vy : y.vis
      · rw [visible y vy, marks]
        exact hi y x (before_erase.mpr ⟨h, vy, vx⟩)
      · apply below y hy vy
        apply gap_le.mpr
        intro z hz vz
        have hzx := earlier_before hp hx hb (sub hz)
        exact hi z x (before_erase.mpr ⟨hzx, vz, vx⟩)
    · simp only [R, if_neg vx]
      split
      · next vy => exact Nat.lt_of_lt_of_le (sep (lower y mem vy)) (Nat.le_add_right _ _)
      · exact Nat.add_lt_add_of_le_of_lt (mono hgap) lt
  refine ⟨R, mark k, ?_, ?_, ?_⟩
  · intro d x hx hk hn done
    change Live b x at hx
    have erased (vx : x.vis) : (GraphOf (erase b) ready).enabled d x := by
      rw [visible x vx, marks] at hk
      apply hr d x (live_erase.mpr ⟨hx, vx⟩) hk hn
      intro y hy lt
      obtain ⟨hy, vy⟩ := live_erase.mp hy
      exact done y hy (by rwa [visible x vx, visible y vy, marks])
    refine ⟨⟨hx, hn, ?_⟩, ?_⟩
    · intro y prior
      rcases prior with ⟨hb, rfl⟩ | ⟨hb, h | ⟨z, h, peer⟩⟩
      · have vx : x.vis := Classical.byContradiction fun nv => hb (pure_issue hx nv)
        exact (erased vx).1.2.2 _ (.inl ⟨hb, rfl⟩)
      · exact done y (before_data hp h).1 (ordered y x hx h hb)
      · obtain ⟨hy, eq⟩ := hc z x y h peer
        obtain ⟨vy, vz⟩ := peer_vis peer
        apply done y hy
        rw [visible y vy, eq, ← visible z vz]
        exact ordered z x hx h hb
    · by_cases vx : x.vis
      · exact (erased vx).2
      · exact hs d x vx
  · intro x _ vx
    rw [visible x vx, marks]
  · intro x hx nv prior
    have hb := pure_issue hx nv
    apply below x hx nv
    exact gap_le.mpr fun y hy => prior y (.inr ⟨hb, .inl (earlier_before hp hx hb hy)⟩)

end Warpdrive.GradeF
