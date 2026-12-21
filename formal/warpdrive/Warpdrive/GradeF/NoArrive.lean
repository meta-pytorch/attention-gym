import Warpdrive.GradeF.Verification
import Warpdrive.GradeF.Binding

/-! Removing the EMPTY arrival leaves the producer's reuse wait live but impossible
to retire. Exhaust all enabled occurrences, then repeat a failed poll forever.
No occurrence remains enabled, so this infinite execution is weakly fair. -/
namespace Warpdrive.GradeF

private def RunsFairly (s : State) := ∃ states events, states 0 = s ∧
  (∀ n : Nat, Step (states n) (events n) (states (n+1))) ∧ Fair states events

private theorem prefixFair {s t : State} (hp : Path s t) (suffix : RunsFairly t) : RunsFairly s := by
  induction hp with
  | refl => exact suffix
  | @step u v e _ st ih =>
    obtain ⟨states,events,first,steps,fair⟩ := suffix
    let ss : Nat → State := fun | 0 => u | n+1 => states n
    let es : Nat → Event := fun | 0 => e | n+1 => events n
    apply ih
    refine ⟨ss,es,rfl,?_,?_⟩
    · rintro (_|n)
      · simpa only [ss,es,first] using st
      · exact steps n
    · intro x k en
      obtain ⟨n,le,he⟩ := fair x k (fun n hn => en (n+1) (Nat.le_succ_of_le hn))
      exact ⟨n+1,Nat.le_succ_of_le le,he⟩

private theorem pollForever {s : State} {x : Node} {b p : Nat} (op : x.op = .wait b p)
    (el : s.graph.eligible (retired s.tr) x)
    (halt : ∀ y, ¬ s.graph.enabled (retired s.tr) y) : RunsFairly s := by
  let ss := fun n => {s with tr := s.tr ++ List.replicate n (Event.timeout x)}
  have same (n : Nat) : retired (ss n).tr = retired s.tr := by
    funext y; simp [ss,retired,List.mem_replicate]
  refine ⟨ss,fun _ => .timeout x,by simp [ss],?_,?_⟩
  · intro n
    have h : Step (ss n) (.timeout x) {(ss n) with tr := (ss n).tr ++ [.timeout x]} := by
      apply Step.poll op
      · rw [same]; exact el
      · rw [same]; exact fun ready => halt x ⟨el,ready⟩
    simpa [ss,List.replicate_succ'] using h
  · intro y k en
    have h := en k (Nat.le_refl k)
    rw [same] at h
    exact (halt y h).elim

private def keep : Action → Bool
  | .arrive .. => false
  | _ => true

private def withoutArrivals (b : Book) : Book := fun i => (b i).filter (fun x => keep x.op)

private theorem stamp_omit (f : Thread → List Action) :
    stamp (fun i => (f i).filter keep) = withoutArrivals (stamp f) := by
  funext i
  suffices ∀ (xs : List Action) (c d : Action → Nat), (∀ k, keep k → c k = d k) →
      stampFrom i c (xs.filter keep) = (stampFrom i d xs).filter (fun x => keep x.op) from
    this (f i) _ _ (fun _ _ => rfl)
  intro xs
  induction xs with
  | nil => intros; rfl
  | cons a xs ih =>
    intro c d h
    have hk : keep a.key = keep a := by cases a <;> rfl
    cases ha : keep a with
    | false =>
      simp only [stampFrom,List.filter_cons,ha,Bool.false_eq_true,↓reduceIte]
      apply ih
      intro k he
      have ne : a.key ≠ k := by rintro rfl; simp [hk, ha] at he
      simp [bump, ne, h k he]
    | true =>
      simp only [stampFrom,List.filter_cons,ha,↓reduceIte,h a.key (hk.trans ha)]
      congr 1
      apply ih
      intro k he; simp [bump,h k he]

private theorem live_omit {b : Book} {x : Node} : Live (withoutArrivals b) x ↔ Live b x ∧ keep x.op := by
  simp [Live,withoutArrivals, Node.issue,and_assoc,and_comm,and_left_comm]

private theorem prior_omit {b : Book} {x y : Node} (hx : keep x.op)
    (h : Prior (withoutArrivals b) y x) : Prior b y x ∧ keep y.op := by
  have before {z : Node} (hz : Before (withoutArrivals b) z x) : Before b z x ∧ keep z.op := by
    obtain ⟨i,sub⟩ := before_iff_sublist.mp hz
    exact ⟨before_iff_sublist.mpr ⟨i,sub.trans List.filter_sublist⟩,
      (List.mem_filter.mp (sub.subset List.mem_cons_self)).2⟩
  rcases h with ⟨hb,rfl⟩ | ⟨hb,h | ⟨z,h,hp⟩⟩
  · exact ⟨.inl ⟨hb,rfl⟩,hx⟩
  · exact ⟨.inr ⟨hb,.inl (before h).1⟩,(before h).2⟩
  · exact ⟨.inr ⟨hb,.inr ⟨z,(before h).1,hp⟩⟩,by rw [hp.1]; exact (before h).2⟩

/-- Deletion preserves the static dependency order, not dynamic readiness. -/
private theorem eligible {b : Book} {d : Done} (ranked : Ranked (machine b))
    {w : Node} (hw : Live (withoutArrivals b) w) (missing : ¬ d w) :
    ∃ x, (machine (withoutArrivals b)).eligible d x := by
  -- In the original rank argument, count the deleted instructions as retired.
  -- Every remaining static predecessor must then really have retired.
  obtain ⟨r,order⟩ := ranked.order
  apply Classical.byContradiction
  intro noEligible
  apply missing
  clear missing
  induction w using (measure r).wf.induction with
  | h x ih =>
    apply Classical.byContradiction
    intro hn
    obtain ⟨live,hx⟩ := live_omit.mp hw
    have en := order (fun y => keep y.op → d y) x live (fun h => hn (h hx))
      (fun y hy lt keepY => ih y lt (live_omit.mpr ⟨hy, keepY⟩))
    apply noEligible
    refine ⟨x,hw,hn,?_⟩
    intro y hy
    obtain ⟨prior,keepY⟩ := prior_omit hx hy
    exact en.1.2.2 y prior keepY

private abbrev args := exampleLaunch.args 0
private def reuseWait : Node := ⟨0,.wait 16 0,0,none⟩

private theorem neverRetired {b : Book} (hb : Bound b .good args) {tr : Trace}
    (hh : History (withoutArrivals b) tr) : ¬ retired tr reuseWait := by
  intro hd
  have ready : Ready (retired tr) reuseWait := (hh.all.fired _ hd).2.2
  rcases ready.2 with ⟨⟨i,hi⟩,_⟩ | ⟨_,w,all⟩
  · have live := (live_omit.mp (hh.all.fired _ hi).1).1
    have wrong : Live (erase b) ⟨i,.init 16 1,0,none⟩ := live_erase.mpr ⟨live,by intro e; cases e⟩
    rw [hb.2,live_names] at wrong
    generalize h : (⟨i,.init 16 1,0,none⟩ : Node) = x at wrong
    cases wrong <;> simp [sh, fi, ei, pub, join, pw, el, arm, cp, cw, ld, st, fx, ar, full, args,
      Launch.args,exampleLaunch] at h
    omega
  · let i : Thread := ⟨32*w.val,by omega⟩
    have hi := all i (by dsimp [i]; omega)
    cases (live_omit.mp (hh.all.fired _ hi).1).2

private theorem fairPolling {b : Book} (hb : Bound b .good args) :
    RunsFairly ⟨exampleLaunch,machine (withoutArrivals b),[]⟩ := by
  obtain ⟨s,path,halt⟩ := quiescent ⟨exampleLaunch,machine (withoutArrivals b),[]⟩ (finiteLive _)
  obtain ⟨hh,hg,_⟩ := History.path path
  have hw : Live (withoutArrivals b) reuseWait := by
    have name : Named .good args reuseWait := .pw 0 2 (by decide) (by decide) (.inl (by decide))
    rw [← live_names, ← hb.2,live_erase] at name
    exact live_omit.mpr ⟨name.1,rfl⟩
  obtain ⟨x,hx⟩ := eligible (hb.ranked ⟨by decide,by decide⟩) hw (neverRetired hb hh)
  have el : s.graph.eligible (retired s.tr) x := hg.symm ▸ hx
  have blocked : ¬ Ready (retired s.tr) x := fun ready => halt x ⟨el,by rw [hg]; exact ready⟩
  have wait : ∃ addr p, x.op = .wait addr p := by
    unfold Ready at blocked
    split at blocked
    · rename_i addr p eq; exact ⟨addr,p,eq⟩
    · exact (blocked trivial).elim
  obtain ⟨_,_,op⟩ := wait
  exact prefixFair path (pollForever op el halt)

open Warpdrive.Verified

set_option maxHeartbeats 5000000 in
set_option maxRecDepth 50000 in
private theorem scripts : ∀ i : Thread, script noArriveKernel args i =
    (script (kernel .good) args i).filter keep := by decide +kernel

/-- The missing release admits a fair infinite execution of the decoded mutant. -/
theorem noArriveRun (hm : Matches (script (kernel .good)) .good (exampleLaunch.args 0)) :
    ∃ states events, InfiniteRun (S := S) noArriveKernel exampleLaunch states events ∧ S.fair states events := by
  have eq : stamp (script noArriveKernel args) = withoutArrivals (stamp (script (kernel .good) args)) := by
    rw [← stamp_omit,funext scripts]
  have run : RunsFairly (start (script noArriveKernel) exampleLaunch 0) := by
    unfold start; rw [eq]; exact fairPolling (matches_bound hm)
  obtain ⟨ss,es,first,steps,fair⟩ := run
  exact ⟨ss,fun n => Located.mk (ss n).launch.input (es n),⟨⟨0,first⟩,fun n => ⟨rfl,steps n⟩⟩,fair⟩

end Warpdrive.GradeF
