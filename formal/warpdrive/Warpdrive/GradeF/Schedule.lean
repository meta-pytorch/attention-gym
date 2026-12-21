import Warpdrive.GradeF.Run
import Warpdrive.GradeF.Layout
import Warpdrive.GradeF.Sorted
import Warpdrive.GradeF.Lift
import Warpdrive.GradeF.Progress

/-! Schedule the visible instructions by tick, then restore lane-local steps. The
cut stops before a faulty producer wait without assuming the wait is ready. -/
namespace Warpdrive.GradeF

variable {b : Book} {v : Variant} {a : Args} {x y z : Node}

private theorem readyBelow {d : Done} (hx : Named v a x) (hk : tick v a x < cut v a)
    (lower : ∀ y, Named v a y → tick v a y < tick v a x → d y) : Ready d x := by
  cases hx with
  | cw i t hi ht =>
    simp only [tick_cw hi] at lower
    let j : Thread := ⟨t % 2, by omega⟩
    have hj : j.val < 2 := Nat.mod_lt _ (by decide)
    have he : full a j.val = full a t := by simp [j, full]
    refine ⟨rfl, .inl ⟨⟨j, ?_⟩, leader a, dest a t, 0, 64*t, ?_, fun k => ?_⟩⟩
    · have h := lower _ (.fi j hj) (by simp [consRank, prodRank])
      simpa only [fi, he] using h
    · exact lower (arm a t) (.arm t ht) (by simp [consRank, prodRank]; omega)
    · exact lower (cp a t (some k)) (.cp t (some k) ht) (by simp [consRank, prodRank]; omega)
  | pw i t hi ht hg =>
    simp only [tick_pw hi hg] at hk lower
    have guard : v ≠ .noGuard := by
      rintro rfl
      simp [cut, prodRank] at hk
      omega
    have ht2 := hg.resolve_right guard
    have flip : v ≠ .noFlip := by
      rintro rfl
      simp [cut, prodRank] at hk
      omega
    simp only [consRank, guard, flip, or_self, if_false, Nat.add_zero] at *
    let j : Thread := ⟨t % 2, by omega⟩
    have hj : j.val < 2 := Nat.mod_lt _ (by decide)
    have he : empty a j.val = empty a t := by simp [j, empty, full]
    simp only [Ready, pw, guard, flip, if_false]
    refine ⟨by omega, .inr ⟨⟨j, ?_⟩, 1, fun u hu => ?_⟩⟩
    · have h := lower _ (.ei j hj) (by simp [prodRank]; omega)
      simpa only [ei, he] using h
    · change u.val / 32 = 1 at hu
      have h := lower _ (.ar u (t-2) (by omega) (by omega)) (by
        simp [consRank, guard, flip, prodRank]; split <;> omega)
      have hb : empty a (t-2) = empty a t := by unfold empty full; omega
      simpa only [ar, hb, show (t-2)/2 = t/2-1 by omega] using h
  | _ => exact True.intro

private theorem Bound.named (h : Bound b v a) : Named v a x ↔ Live b x ∧ x.vis := by
  rw [← live_names, ← h.2, live_erase]

private theorem beforeLive (hp : Proper b) (h : Before b y x) : Live b y := by
  obtain ⟨i, pre, mid, post, he⟩ := h
  have hm : y ∈ b i := by rw [he]; simp
  obtain ⟨hi, hb⟩ := hp.lane _ _ hm
  have issue : y.issue = y := by simp [Node.issue, ← hb]
  exact ⟨by rwa [issue, hi], fun hn => (hn hb).elim⟩

private theorem peerVisible (hp : Peer y z) : z.vis := by
  rcases hp.2.2.2 with he | ⟨⟨k, he | he⟩, _⟩ <;> simp [Node.vis, he]

private theorem Bound.peerTick (h : Bound b v a) (hb : Before b z x) (hp : Peer y z) :
    Named v a y ∧ tick v a y = tick v a z :=
  peers (h.named.mpr ⟨beforeLive h.1 hb, peerVisible hp⟩) hp

private theorem Bound.earlier (h : Bound b v a) (hb : Before b y x) (vy : y.vis) (vx : x.vis) :
    tick v a y < tick v a x := by
  apply names_sorted
  rw [← h.2]
  exact before_erase.mpr ⟨hb, vy, vx⟩

private theorem Bound.visibleRank (h : Bound b v a) :
    ByRank (GraphOf (erase b) Ready) (tick v a) (cut v a) := by
  intro d x hx hk hn lower
  have named := h.named.mpr (live_erase.mp hx)
  have vx := (live_erase.mp hx).2
  have done (y : Node) (hy : Named v a y) := lower y (live_erase.mpr (h.named.mp hy))
  refine ⟨⟨hx, hn, ?_⟩, readyBelow named hk done⟩
  intro y hy
  rcases hy with ⟨hb, rfl⟩ | ⟨_, hb | ⟨z, hb, hp⟩⟩
  · cases named with
    | cp t beat ht =>
      change beat ≠ none at hb
      exact done (cp a t none) (.cp t none ht) (by simp [hb])
    | _ => exact (hb rfl).elim
  · obtain ⟨before, vy, _⟩ := before_erase.mp hb
    exact lower _ (live_erase.mpr ⟨beforeLive h.1 before, vy⟩) (h.earlier before vy vx)
  · obtain ⟨before, vz, _⟩ := before_erase.mp hb
    obtain ⟨ny, eq⟩ := h.peerTick before hp
    exact done _ ny (eq ▸ h.earlier before vz vx)

private theorem Bound.lifted (h : Bound b v a) :
    ∃ R K, ByRank (machine b) R K ∧
      (∀ x, Live b x → x.vis → (R x < K ↔ tick v a x < cut v a)) ∧
      (∀ x, Live b x → ¬ x.vis → (∀ y, Prior b y x → y.vis → tick v a y < cut v a) → R x < K) := by
  apply liftRank h.1 _ h.visibleRank
  · intro z x y hb hp
    obtain ⟨hy, eq⟩ := h.peerTick hb hp
    exact ⟨(h.named.mp hy).1, eq⟩
  · rw [h.2]
    exact fun _ _ => names_sorted
  · intro d x hx
    have hop : x.op = .localStep := Classical.byContradiction hx
    simp [Ready, hop]

theorem Bound.ranked (h : Bound b v a) (hv : Clean v) : Ranked (machine b) := by
  obtain ⟨R, K, rank, visible, localRank⟩ := h.lifted
  refine ⟨finiteLive b, R, fun d x hx => rank d x hx ?_⟩
  have below (y : Node) (hy : Live b y) (vy : y.vis) : tick v a y < cut v a := by
    rw [cut, if_neg hv.1, if_neg hv.2]
    exact tick_bound (h.named.mpr ⟨hy, vy⟩)
  by_cases vx : x.vis
  · exact (visible x hx vx).mpr (below x hx vx)
  apply localRank x hx vx
  intro y hy vy
  rcases hy with ⟨hb, rfl⟩ | ⟨_, hb | ⟨z, hb, hp⟩⟩
  · exact (vx vy).elim
  · exact below y (beforeLive h.1 hb) vy
  · exact below y (h.named.mp (h.peerTick hb hp).1).1 vy

private theorem beforeTrans (hp : Proper b) (hzy : Before b z y) (hyx : Before b y x) :
    Before b z x := by
  obtain ⟨i, pre, mid, post, he⟩ := hzy
  obtain ⟨j, left, gap, right, hf⟩ := hyx
  have hi := (hp.lane i y (by rw [he]; simp)).1
  have hj := (hp.lane j y (by rw [hf]; simp)).1
  subst i j
  rw [List.append_assoc, List.cons_append] at hf
  have idx {p q : List Node} (e : b y.tid = p ++ y :: q) : (b y.tid).idxOf y = p.length := by
    have hn := hp.nodup y.tid
    rw [e] at hn ⊢
    have hy : y ∉ p := fun hm => (List.pairwise_append.mp hn).2.2 y hm y List.mem_cons_self rfl
    simp [List.idxOf_append, hy]
  have eq := List.append_inj_left (he.symm.trans hf) ((idx he).symm.trans (idx hf))
  rw [← eq] at hf
  exact ⟨_, pre, mid ++ y :: gap, right, by simpa [List.append_assoc] using hf⟩

theorem Bound.atCut (h : Bound b v a) (l : Launch) :
    ∃ s, Path ⟨l, machine b, []⟩ s ∧
      (∀ x, x.vis → (retired s.tr x ↔ Named v a x ∧ tick v a x < cut v a)) ∧
      ∀ x, Named v a x → tick v a x = cut v a → x.beat = none → (machine b).eligible (retired s.tr) x := by
  obtain ⟨R, K, rank, visible, localRank⟩ := h.lifted
  obtain ⟨s, path, done⟩ := Ranked.untilRankBelow (s := ⟨l, machine b, []⟩) (r := R) (finiteLive b) K rank rfl
  have spec (x : Node) (vx : x.vis) : retired s.tr x ↔ Named v a x ∧ tick v a x < cut v a := by
    rw [done, h.named, and_iff_left vx]
    exact and_congr_right fun hx => visible x hx vx
  refine ⟨s, path, spec, ?_⟩
  intro x nx eq bx
  obtain ⟨hx, vx⟩ := h.named.mp nx
  refine ⟨hx, fun hr => (Nat.ne_of_lt ((spec x vx).mp hr).2) eq, ?_⟩
  have earlier {y : Node} (hb : Before b y x) (vy : y.vis) : tick v a y < cut v a :=
    eq ▸ h.earlier hb vy vx
  have peer {y z : Node} (hb : Before b z x) (hp : Peer y z) : Named v a y ∧ tick v a y < cut v a := by
    obtain ⟨ny, same⟩ := h.peerTick hb hp
    exact ⟨ny, same ▸ earlier hb (peerVisible hp)⟩
  intro y hy
  rcases hy with ⟨hn, _⟩ | ⟨_, hb | ⟨z, hb, hp⟩⟩
  · exact (hn bx).elim
  · have ly := beforeLive h.1 hb
    refine (done y).mpr ⟨ly, ?_⟩
    by_cases vy : y.vis
    · exact (visible y ly vy).mpr (earlier hb vy)
    apply localRank y ly vy
    intro z hz vz
    rcases hz with ⟨_, rfl⟩ | ⟨_, hzy | ⟨w, hwy, hp⟩⟩
    · exact (vy vz).elim
    · exact earlier (beforeTrans h.1 hzy hb) vz
    · exact (peer (beforeTrans h.1 hwy hb) hp).2
  · have py := peer hb hp
    exact (spec y (h.named.mp py.1).2).mpr py

end Warpdrive.GradeF
