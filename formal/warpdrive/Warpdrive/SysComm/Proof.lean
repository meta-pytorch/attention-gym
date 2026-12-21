import Warpdrive.SysComm.Spec

namespace Warpdrive.SysComm

variable {d n i : Nat} {s : State} {p : Plan} {v : Slot} {e : Action}

/-- Pointwise frontier of the two beats on each side. -/
def Chain (v : Slot) : Prop :=
  v.free ≤ v.ry ∧ v.ry ≤ v.rx ∧ v.rx ≤ v.ready ∧ v.ready ≤ v.y ∧ v.y ≤ v.x ∧
  v.x ≤ v.issued ∧ v.issued ≤ v.free + 1 ∧ v.a = v.rx ∧ v.b = v.ry ∧
  v.seen = v.rx ∧ (v.issued = 0 ∨ v.returned + 1 = v.issued)

structure Valid (p : Plan) : Prop where
  ready : Sync p.ready
  free : Sync p.free
  observed : ObservesStore p
  loadFence : IntoPayload p p.beforeLoad
  storeFence : IntoPayload p p.beforeStore
  waits : p.waitFree = true

theorem Chain.step (ok : Valid p) (h : Chain v) (en : Enabled p v e) : Chain (advance v e) := by
  cases e <;> simp only [Enabled, ok.waits, ok.observed, true_implies, Chain, advance] at * <;> omega

theorem Chain.ordered (ok : Valid p) (h : Chain v) (en : Enabled p v e) : Ordered p v e := by
  cases e <;> simp only [Enabled, Ordered, ReadOrdered, WriteOrdered, ok.ready, ok.free,
    ok.observed, ok.loadFence, ok.storeFence, ok.waits, and_true, Chain] at * <;> omega

/-- Visits to slot i in the first k iterations of a stride-one cursor. -/
def visits (d k i : Nat) := k / d + if i < k % d then 1 else 0

theorem visits_next (hd : 0 < d) (k : Nat) (hi : i < d) :
    visits d (k+1) i = if i = k % d then visits d k i + 1 else visits d k i := by
  have hr := Nat.mod_lt k hd
  have he := Nat.div_add_mod k d
  have hm := Nat.mod_add_mod k d 1
  unfold visits
  by_cases wrap : k % d + 1 = d
  · have q : (k+1) / d = k / d + 1 := by
      apply Nat.div_eq_of_lt_le <;> simp only [Nat.succ_mul, Nat.mul_comm (k / d) d] <;> omega
    rw [q, ← hm, wrap, Nat.mod_self]; repeat' first | omega | split
  · have q : (k+1) / d = k / d := by
      apply Nat.div_eq_of_lt_le <;> simp only [Nat.succ_mul, Nat.mul_comm (k / d) d] <;> omega
    rw [q, ← hm, Nat.mod_eq_of_lt (show k % d + 1 < d by omega)]; repeat' first | omega | split

structure Inv (d n : Nat) (s : State) : Prop where
  chain : ∀ j, Chain (s.slot j)
  issued : ∀ j, j < d → (s.slot j).issued = visits d s.sent j
  freed : ∀ j, j < d → (s.slot j).free = visits d s.taken j
  output : s.out = (List.range s.taken).map (expected d)
  bound : s.taken ≤ n ∧ s.sent ≤ n

theorem Inv.intact (h : Inv d n s) (can : Can d n p s i .release) :
    (i, (s.slot i).a, (s.slot i).b) = expected d s.taken := by
  obtain ⟨hi, ⟨_, rfl⟩, en⟩ := can
  have ch := h.chain (s.taken % d)
  have f := h.freed _ hi
  simp [Chain, Enabled, visits, expected] at ch en f ⊢
  omega

theorem Inv.step (hd : 0 < d) (ok : Valid p) (h : Inv d n s) (can : Can d n p s i e) :
    Inv d n (run s i e) := by
  have cur := can.2.1
  constructor
  · intro j
    simp only [run]; split
    · exact Chain.step ok (h.chain i) can.2.2
    · exact h.chain j
  · intro j hj
    have old := h.issued j hj
    by_cases eq : j = i
    · subst j
      cases e <;> simp [run, advance, old, visits_next hd _ hj, AtCursor] at cur ⊢
      simp [cur.2]
    · cases e <;> simp [run, advance, old, visits_next hd _ hj, eq, AtCursor] at cur ⊢
      simp [← cur.2, eq]
  · intro j hj
    have old := h.freed j hj
    by_cases eq : j = i
    · subst j
      cases e <;> simp [run, advance, old, visits_next hd _ hj, AtCursor] at cur ⊢
      simp [cur.2]
    · cases e <;> simp [run, advance, old, visits_next hd _ hj, eq, AtCursor] at cur ⊢
      simp [← cur.2, eq]
  · by_cases eq : e = .release
    · subst e; simp [run, h.output, List.range_succ, h.intact can]
    · simp [run, eq, h.output]
  · have := h.bound
    cases e <;> simp [run, AtCursor] at cur ⊢ <;> omega

theorem invariant (hd : 0 < d) (ok : Valid p) (r : Reachable d n p s) : Inv d n s := by
  induction r with
  | init => constructor <;> simp [Chain, visits]
  | step _ can ih => exact ih.step hd ok can

theorem Inv.safe (ok : Valid p) (h : Inv d n s) : Safe d n p s := by
  refine ⟨fun i _ can => (h.chain i).ordered ok can.2.2,
    fun _ can => can.2.2.2 ok.waits, ?_, ?_, fun _ can => h.intact can, h.output, h.bound⟩
  · intro j; have := h.chain j; unfold Chain at this; omega
  · intro j can
    have ch := h.chain j
    have en := can.2.2
    simp only [Chain, Enabled] at ch en; omega

/-- A serial schedule suffices for existence. The safety proof does not require it. -/
theorem roundTrip (hd : 0 < d) (ok : Valid p) (r : Reachable d n p s)
    (same : s.sent = s.taken) (more : s.taken < n) :
    ∃ t, Reachable d n p t ∧ t.sent = t.taken ∧ t.taken = s.taken + 1 := by
  let j := s.taken % d
  have hj : j < d := Nat.mod_lt _ hd
  have h := invariant hd ok r
  have ch := h.chain j
  unfold Chain at ch
  have idle : (s.slot j).issued = (s.slot j).free := by rw [h.issued j hj, h.freed j hj, same]
  have r1 := r.step (i := j) (e := .issue) ⟨hj, by simp [AtCursor, same, more, j], by simp [Enabled, ok.waits]; omega⟩
  have r2 := r1.step (i := j) (e := .writeX) ⟨hj, trivial, by simp [run, Enabled, advance]; omega⟩
  have r3 := r2.step (i := j) (e := .writeY) ⟨hj, trivial, by simp [run, Enabled, advance]; omega⟩
  have r4 := r3.step (i := j) (e := .publish) ⟨hj, trivial, by simp [run, Enabled, advance]; omega⟩
  have r5 := r4.step (i := j) (e := .readX) ⟨hj, by simp [run, AtCursor, more, j], by simp [run, Enabled, advance]; omega⟩
  have r6 := r5.step (i := j) (e := .readY) ⟨hj, by simp [run, AtCursor, more, j], by simp [run, Enabled, advance]; omega⟩
  have r7 := r6.step (i := j) (e := .release) ⟨hj, by simp [run, AtCursor, more, j], by simp [run, Enabled, advance]; omega⟩
  exact ⟨_, r7, by simp [run, same], rfl⟩

theorem serial (hd : 0 < d) (ok : Valid p) (k : Nat) (hk : k ≤ n) :
    ∃ s, Reachable d n p s ∧ s.sent = s.taken ∧ s.taken = k := by
  induction k with
  | zero => exact ⟨_, .init, rfl, rfl⟩
  | succ k ih =>
    obtain ⟨s, r, same, eq⟩ := ih (by omega)
    rw [← eq]; exact roundTrip hd ok r same (by omega)

theorem sysCommContract : SysCommContract := by
  intro d n mode rel acq hd hr ha p
  have ok : Valid p := by
    constructor <;> simp [p, managed, Sync, MorallyStrong, ObservesStore, IntoPayload, hr, ha]
  refine ⟨fun _ r => (invariant hd ok r).safe ok, ?_⟩
  obtain ⟨s, r, _, eq⟩ := serial hd ok n (Nat.le_refl n)
  exact ⟨s, r, eq, by rw [(invariant hd ok r).output, eq]⟩

#print axioms sysCommContract

end Warpdrive.SysComm
