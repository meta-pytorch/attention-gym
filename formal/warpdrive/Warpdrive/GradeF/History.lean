import Warpdrive.GradeF.Run
import Warpdrive.GradeF.Progress

namespace Warpdrive.GradeF

structure Closed (b : Book) (d : Done) : Prop where
  fired : ∀ x, d x → Live b x ∧ (∀ y, Prior b y x → d y) ∧ Ready d x

private theorem past_length (tr : Trace) : past tr tr.length = retired tr := by
  funext x
  exact propext ⟨And.left, fun hx => ⟨hx, List.idxOf_lt_length hx⟩⟩

private theorem past_append {tr : Trace} {i : Nat} (hi : i ≤ tr.length) (e : Event) :
    past (tr ++ [e]) i = past tr i := by
  funext x
  unfold past retired time
  by_cases hx : Event.done x ∈ tr
  · simp [List.idxOf_append, hx]
  · have h : ¬ [e].idxOf (.done x) + tr.length < i := by omega
    simp only [List.idxOf_append, if_false, h, hx, and_false, false_and]

private theorem split_last {tr : Trace} {i : Nat} {e f : Event} (he : (tr ++ [e])[i]? = some f) :
    (i < tr.length ∧ tr[i]? = some f) ∨ (i = tr.length ∧ e = f) := by
  by_cases hi : i < tr.length
  · exact .inl ⟨hi, by rwa [List.getElem?_append_left hi] at he⟩
  · obtain ⟨lt, _⟩ := List.getElem?_eq_some_iff.mp he
    simp only [List.length_append, List.length_cons, List.length_nil] at lt
    have eq : i = tr.length := by omega
    subst i
    exact .inr ⟨rfl, Option.some.inj (List.getElem?_concat_length.symm.trans he)⟩

private theorem History.append {b : Book} {tr : Trace} (h : History b tr) (e : Event)
    (eligible : (machine b).eligible (retired tr) e.node)
    (ready : e = .done e.node → Ready (retired tr) e.node)
    (wait : e = .timeout e.node → ∃ a p, e.node.op = .wait a p) : History b (tr ++ [e]) := by
  constructor
  · intro i f hf
    rcases split_last hf with ⟨lt, prev⟩ | ⟨rfl, rfl⟩
    · rw [past_append (Nat.le_of_lt lt)]
      exact h.step i f prev
    · rw [past_append (Nat.le_refl _), past_length]
      exact ⟨eligible, ready, wait⟩
  · intro i x hx
    rcases split_last hx with ⟨_, prev⟩ | ⟨rfl, rfl⟩
    · have mem := List.mem_iff_getElem?.mpr ⟨i, prev⟩
      rw [time, List.idxOf_append, if_pos mem]
      exact h.unique i x prev
    · have fresh : Event.done x ∉ tr := eligible.2.1
      simp [time, List.idxOf_append, fresh]

theorem History.path {b : Book} {l : Launch} {s : State} (hp : Path ⟨l, machine b, []⟩ s) :
    History b s.tr ∧ s.graph = machine b ∧ s.launch = l := by
  induction hp with
  | refl => exact ⟨⟨by simp, by simp⟩, rfl, rfl⟩
  | step _ st ih =>
    obtain ⟨h, hg, hl⟩ := ih
    cases st with
    | fire en =>
      rw [hg] at en
      exact ⟨h.append (.done _) en.1 (fun _ => en.2) (by simp), hg, hl⟩
    | poll op el _ =>
      rw [hg] at el
      exact ⟨h.append (.timeout _) el (by simp) (fun _ => ⟨_, _, op⟩), hg, hl⟩

theorem History.at_time {b : Book} {tr : Trace} (h : History b tr) {x : Node} (hx : retired tr x) :
    tr[time tr x]? = some (.done x) := by
  obtain ⟨i, hi⟩ := List.mem_iff_getElem?.mp hx
  rwa [h.unique i x hi]

theorem History.retire {b : Book} {tr : Trace} (h : History b tr) {x : Node} (hx : retired tr x) :
    (machine b).enabled (past tr (time tr x)) x := by
  obtain ⟨el, ready, _⟩ := h.step _ _ (h.at_time hx)
  exact ⟨el, ready rfl⟩

private theorem ready_mono {d d' : Done} (le : ∀ y, d y → d' y) {x : Node} (h : Ready d x) :
    Ready d' x := by
  unfold Ready at *
  split at * <;> try trivial
  refine ⟨h.1, ?_⟩
  rcases h.2 with ⟨⟨i, init⟩, j, dst, u, v, arm, beats⟩ | ⟨⟨i, init⟩, w, joined⟩
  · exact .inl ⟨⟨i, le _ init⟩, j, dst, u, v, le _ arm, fun k => le _ (beats k)⟩
  · exact .inr ⟨⟨i, le _ init⟩, w, fun j hj => le _ (joined j hj)⟩

theorem History.closed {b : Book} {tr : Trace} (h : History b tr) (i : Nat) : Closed b (past tr i) := by
  constructor
  intro x hx
  obtain ⟨⟨live, _, prior⟩, ready⟩ := h.retire hx.1
  have le : ∀ y, past tr (time tr x) y → past tr i y :=
    fun _ hy => ⟨hy.1, Nat.lt_trans hy.2 hx.2⟩
  exact ⟨live, fun y hy => le y (prior y hy), ready_mono le ready⟩

theorem History.all {b : Book} {tr : Trace} (h : History b tr) : Closed b (retired tr) := by
  rw [← past_length]
  exact h.closed _

end Warpdrive.GradeF
