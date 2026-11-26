import Std

/-! The CTA-local `Warps` EMPTY handoff for one physical stage and one generation.
Each bound warp contributes one counted arrival, but every lane participates in
its warp's memory-ordering rendezvous. Time in the trace is not PTX causality.
The bridge below separates occurrence evidence from its PTX interpretation. -/
namespace Warpdrive.WarpReturn

abbrev Lane := Fin 32

def fullMask : UInt32 := 0xffffffff

/-- `reads` counts tracked read occurrences in each lane, not distinct addresses.
`fenced` selects the managed per-accessing-lane proxy fence. -/
structure Plan (warps : Nat) where
  reads : Fin warps → Lane → Nat
  fenced : Bool

/-- `done` is a ghost cut at which the lane's listed reads have completed.
`enter` and `sync` are entry and retirement of the same dynamic warp barrier.
The last three events are the matching acquire and the *next* fill's issue/effect. -/
inductive Event (warps : Nat) where
  | read (w : Fin warps) (lane : Lane) (index : Nat)
  | done (w : Fin warps) (lane : Lane)
  | fence (w : Fin warps) (lane : Lane)
  | enter (w : Fin warps) (lane : Lane) (mask : UInt32)
  | sync (w : Fin warps)
  | arrive (w : Fin warps) (elected : Lane)
  | release | acquire | issue | write
  deriving DecidableEq, Repr

variable {warps : Nat}

private def Event.equal : Event warps → Event warps → Bool
  | .read w l k, .read v m j => w == v && l == m && k == j
  | .done w l, .done v m | .fence w l, .fence v m | .arrive w l, .arrive v m => w == v && l == m
  | .enter w l mask, .enter v m other => w == v && l == m && mask == other
  | .sync w, .sync v => w == v
  | .release, .release | .acquire, .acquire | .issue, .issue | .write, .write => true
  | _, _ => false

instance : BEq (Event warps) := ⟨Event.equal⟩

instance : LawfulBEq (Event warps) where
  eq_of_beq := by
    intro a b eq
    cases a <;> cases b <;> simp_all [BEq.beq, instBEqEvent, Event.equal]
  rfl := by
    intro a
    cases a <;> simp [BEq.beq, instBEqEvent, Event.equal]

private def spend (left : List (Fin warps)) : Event warps → List (Fin warps)
  | .arrive w _ => left.erase w
  | _ => left

private def remaining (es : List (Event warps)) : List (Fin warps) :=
  es.foldl spend (List.finRange warps)

/-- Pending units before the physical reset. Warp identities are ghost tickets;
the hardware register stores only their count. EMPTY uses no tx credits. -/
def pending (es : List (Event warps)) : Nat := (remaining es).length

@[simp] theorem pending_initial : pending ([] : List (Event warps)) = warps :=
  List.length_finRange

private theorem finRange_nodup (n : Nat) : (List.finRange n).Nodup := by
  rw [List.Nodup, List.pairwise_iff_getElem]
  intro i j hi hj lt eq
  have vals := congrArg Fin.val eq
  simp only [List.getElem_finRange] at vals
  change i = j at vals
  omega

private theorem remaining_snoc (es : List (Event warps)) (e : Event warps) :
    remaining (es ++ [e]) = spend (remaining es) e := by simp [remaining]

private theorem foldTickets {left : List (Fin warps)} (nd : left.Nodup)
    (es : List (Event warps)) (w : Fin warps) :
    w ∈ es.foldl spend left ↔ w ∈ left ∧ ∀ l, Event.arrive w l ∉ es := by
  induction es generalizing left with
  | nil => simp
  | cons e es ih =>
    cases e <;> simp only [List.foldl_cons, spend]
    case arrive v l =>
      rw [ih (nd.erase v), nd.mem_erase_iff]
      by_cases eq : w = v
      · subst v
        exact ⟨fun h => False.elim (h.1.1 rfl), fun h => False.elim (h.2 l (by simp))⟩
      · simp [eq]
    all_goals rw [ih nd]; simp

private theorem mem_remaining (es : List (Event warps)) (w : Fin warps) :
    w ∈ remaining es ↔ ∀ l, Event.arrive w l ∉ es := by
  rw [remaining, foldTickets (finRange_nodup warps)]
  simp [List.finRange, List.mem_ofFn]

/-- Counter readiness, not a synchronization edge. -/
theorem pending_zero (es : List (Event warps)) :
    pending es = 0 ↔ ∀ w, ∃ l, Event.arrive w l ∈ es := by
  classical
  constructor
  · intro zero w
    apply Classical.byContradiction
    intro none
    have ticket := (mem_remaining es w).mpr (fun l found => none ⟨l, found⟩)
    have empty : remaining es = [] := List.length_eq_zero_iff.mp zero
    simp [empty] at ticket
  · intro all
    apply List.length_eq_zero_iff.mpr
    apply List.eq_nil_iff_forall_not_mem.mpr
    intro w ticket
    obtain ⟨l, seen⟩ := all w
    exact (mem_remaining es w).mp ticket l seen

def Enabled (p : Plan warps) (pre : List (Event warps)) : Event warps → Prop
  | .read w l k => k < p.reads w l
  | .done w l => ∀ k, k < p.reads w l → Event.read w l k ∈ pre
  | .fence w l => Event.done w l ∈ pre
  | .enter w l m => m = fullMask ∧ Event.done w l ∈ pre ∧
      (p.fenced = true → 0 < p.reads w l → Event.fence w l ∈ pre)
  | .sync w => ∀ l, Event.enter w l fullMask ∈ pre
  | .arrive w _ => Event.sync w ∈ pre ∧ ∀ l, Event.arrive w l ∉ pre
  | .release => 0 < warps ∧ pending pre = 0
  | .acquire => .release ∈ pre
  | .issue => .acquire ∈ pre
  | .write => .issue ∈ pre

private def enabled? (p : Plan warps) (pre : List (Event warps)) : Event warps → Bool
  | .read w l k => k < p.reads w l
  | .done w l => (List.range (p.reads w l)).all fun k => pre.contains (.read w l k)
  | .fence w l => pre.contains (.done w l)
  | .enter w l m => m == fullMask && pre.contains (.done w l) &&
      (!p.fenced || p.reads w l == 0 || pre.contains (.fence w l))
  | .sync w => (List.finRange 32).all fun l => pre.contains (.enter w l fullMask)
  | .arrive w _ => pre.contains (.sync w) &&
      (List.finRange 32).all fun l => !pre.contains (.arrive w l)
  | .release => decide (0 < warps) && pending pre == 0
  | .acquire => pre.contains .release
  | .issue => pre.contains .acquire
  | .write => pre.contains .issue

private theorem enabled_iff {p : Plan warps} {pre : List (Event warps)} {e : Event warps} :
    enabled? p pre e = true ↔ Enabled p pre e := by
  have allLanes (l : Lane) : l ∈ List.finRange 32 := List.mem_ofFn.mpr ⟨l, rfl⟩
  cases e <;> simp [enabled?, Enabled, List.all_eq_true, allLanes]
  case enter w l m =>
    cases hf : p.fenced <;> cases hr : p.reads w l <;>
      simp [hf, hr, and_assoc]

private def runFrom (p : Plan warps) (pre : List (Event warps)) : List (Event warps) → Prop
  | [] => True
  | e :: es => (e ∉ pre ∧ Enabled p pre e) ∧ runFrom p (pre ++ [e]) es

/-- Any finite event prefix; a partial rendezvous, incomplete warp count or absent
refill is allowed. No fairness, final drain, or progress premise. -/
def Run (p : Plan warps) (es : List (Event warps)) : Prop := runFrom p [] es

private theorem enabled_reverse {p : Plan warps} {pre : List (Event warps)} {e : Event warps} :
    Enabled p pre.reverse e ↔ Enabled p pre e := by
  cases e <;> simp [Enabled, pending_zero]

private def checkFrom (p : Plan warps) (rev : List (Event warps)) : List (Event warps) → Bool
  | [] => true
  | e :: es => !rev.contains e && enabled? p rev e && checkFrom p (e :: rev) es

private theorem checkFrom_iff {p : Plan warps} {rev es : List (Event warps)} :
    checkFrom p rev es = true ↔ runFrom p rev.reverse es := by
  induction es generalizing rev with
  | nil => simp [checkFrom, runFrom]
  | cons e es ih => simp [checkFrom, runFrom, enabled_iff, enabled_reverse, ih]

instance (p : Plan warps) (es : List (Event warps)) : Decidable (Run p es) :=
  decidable_of_iff (checkFrom p [] es = true) checkFrom_iff

private theorem runFrom_append {p : Plan warps} {pre xs ys : List (Event warps)} :
    runFrom p pre (xs ++ ys) ↔ runFrom p pre xs ∧ runFrom p (pre ++ xs) ys := by
  induction xs generalizing pre with
  | nil => simp [runFrom]
  | cons e xs ih => simp only [List.cons_append, runFrom, ih, List.append_assoc,
      List.singleton_append, List.nil_append, and_assoc]

theorem Run.snoc {p : Plan warps} {es : List (Event warps)} {e : Event warps} :
    Run p (es ++ [e]) ↔ Run p es ∧ e ∉ es ∧ Enabled p es e := by
  simp [Run, runFrom_append, runFrom]

theorem Run.enabledAt {p : Plan warps} {pre post : List (Event warps)} {e : Event warps}
    (run : Run p (pre ++ e :: post)) : e ∉ pre ∧ Enabled p pre e := by
  exact ((runFrom_append.mp run).2).1

/-- Every modeled read is one of the plan's occurrences. Completeness with
respect to the kernel's actual reads is still the caller's obligation. -/
theorem Run.readListed {p : Plan warps} {es : List (Event warps)} {w l k}
    (run : Run p es) (seen : Event.read w l k ∈ es) : k < p.reads w l := by
  obtain ⟨pre, post, loc⟩ := List.append_of_mem seen
  exact (Run.enabledAt (loc ▸ run)).2

private theorem Run.nodup {p : Plan warps} {es : List (Event warps)} (run : Run p es) :
    es.Nodup := by
  have aux : ∀ pre es, runFrom p pre es → es.Nodup ∧ ∀ e ∈ pre, e ∉ es := by
    intro pre es
    induction es generalizing pre with
    | nil => simp
    | cons a es ih =>
      intro run
      obtain ⟨nd, absent⟩ := ih _ run.2
      refine ⟨List.nodup_cons.mpr ⟨absent a (by simp), nd⟩, ?_⟩
      intro e mem
      exact fun present => (List.mem_cons.mp present).elim
        (fun eq => run.1.1 (eq ▸ mem)) (absent e (List.mem_append_left _ mem))
  exact (aux [] es run).1

/-- Every admitted arrival consumes one ticket; electing another lane from the
same warp cannot consume an extra ticket. -/
theorem arrivalDecrements {p : Plan warps} {es : List (Event warps)} {w : Fin warps} {l : Lane}
    (enabled : Enabled p es (.arrive w l)) :
    pending (es ++ [.arrive w l]) + 1 = pending es := by
  have mem := (mem_remaining es w).mpr enabled.2
  have pos := List.length_pos_of_mem mem
  simp only [pending, remaining_snoc, spend, List.length_erase_of_mem mem]
  omega

def Event.isArrival : Event warps → Bool
  | .arrive _ _ => true
  | _ => false

/-- Erase the warp identities: every counted arrival consumed exactly one unit
of the physical pre-reset counter. -/
theorem counterExact {p : Plan warps} {es : List (Event warps)} (run : Run p es) :
    pending es + es.countP Event.isArrival = warps := by
  have aux : ∀ xs : List (Event warps), Run p xs.reverse →
      pending xs.reverse + xs.reverse.countP Event.isArrival = warps := by
    intro xs
    induction xs with
    | nil => simp
    | cons e xs ih =>
      simp only [List.reverse_cons, Run.snoc]
      rintro ⟨prev, _, enabled⟩
      have old := ih prev
      cases e with
      | arrive w l =>
        have delta := arrivalDecrements enabled
        rw [List.countP_append, show [Event.arrive w l].countP Event.isArrival = 1 by rfl]
        omega
      | _ => simpa [pending, remaining_snoc, spend, Event.isArrival] using old
  have reversed : Run p es.reverse.reverse := by simpa using run
  simpa using aux es.reverse reversed

/-- For one generation this records the phase flip once; the concrete register
immediately resets to its expected count. This is not a liveness claim. -/
theorem releaseExactlyOnce {p : Plan warps} {es : List (Event warps)}
    (run : Run p es) (released : Event.release ∈ es) : es.count .release = 1 := by
  obtain ⟨pre, post, rfl⟩ := List.append_of_mem released
  have absentPre := run.enabledAt.1
  have absentPost := (List.nodup_cons.mp (List.pairwise_append.mp run.nodup).2.1).1
  simp [List.count_eq_zero_of_not_mem absentPre, List.count_eq_zero_of_not_mem absentPost]

/-- The final arrival enables exactly one phase transition for a bound epoch.
A prefix may stop at the zero-count cut, before this administrative marker. -/
theorem releaseReady {p : Plan warps} {es : List (Event warps)} (run : Run p es)
    (bound : 0 < warps) (ready : pending es = 0) (fresh : Event.release ∉ es) :
    Run p (es ++ [.release]) ∧ (es ++ [Event.release]).count Event.release = 1 := by
  have step : Run p (es ++ [.release]) := Run.snoc.mpr ⟨run, fresh, bound, ready⟩
  exact ⟨step, releaseExactlyOnce step (by simp)⟩

/-- `a` is in the strict prefix of the (reached) event `b`. This relation records
occurrences, not a license to infer a memory edge from arbitrary trace order. -/
def Before (es : List (Event warps)) (a b : Event warps) : Prop :=
  b ∈ es ∧ ∀ pre post, es = pre ++ b :: post → a ∈ pre

theorem Before.source {es : List (Event warps)} {a b : Event warps} (h : Before es a b) : a ∈ es := by
  obtain ⟨pre, post, eq⟩ := List.append_of_mem h.1
  rw [eq]
  exact List.mem_append_left _ (h.2 _ _ eq)

theorem Before.trans {es : List (Event warps)} {a b c : Event warps}
    (first : Before es a b) (last : Before es b c) : Before es a c := by
  refine ⟨last.1, ?_⟩
  intro pre post split
  obtain ⟨lead, middle, eq⟩ := List.append_of_mem (last.2 _ _ split)
  have loc : es = lead ++ b :: (middle ++ c :: post) := by simp [split, eq, List.append_assoc]
  rw [eq]
  exact List.mem_append_left _ (first.2 _ _ loc)

theorem before {p : Plan warps} {es : List (Event warps)} {a b : Event warps}
    (run : Run p es) (seen : b ∈ es) (prior : ∀ pre, Enabled p pre b → a ∈ pre) :
    Before es a b :=
  ⟨seen, fun pre _ eq => prior pre (Run.enabledAt (eq ▸ run)).2⟩

private theorem sameOccurrence {es pre post pre' post' : List (Event warps)}
    {a b : Event warps} (first : es = pre ++ a :: post) (second : es = pre' ++ b :: post')
    (left : b ∉ pre) (right : a ∉ pre') : pre = pre' ∧ a = b := by
  rcases List.append_eq_append_iff.mp (first.symm.trans second) with ⟨tail, eq, rest⟩ | ⟨tail, eq, rest⟩
  · cases tail with
    | nil => exact ⟨by simpa using eq.symm, (List.cons.inj rest).1⟩
    | cons e tail =>
      have same := (List.cons.inj rest).1
      exact False.elim (right (by simp [eq, same]))
  · cases tail with
    | nil => exact ⟨by simpa using eq, (List.cons.inj rest).1.symm⟩
    | cons e tail =>
      have same := (List.cons.inj rest).1
      exact False.elim (left (by simp [eq, same]))

/-- Electing a different lane later cannot recycle this warp's spent ticket. -/
theorem uniqueArrival {p : Plan warps} {es : List (Event warps)} {w : Fin warps} {l m : Lane}
    (run : Run p es) (first : Event.arrive w l ∈ es) (second : Event.arrive w m ∈ es) : l = m := by
  obtain ⟨pre, post, loc⟩ := List.append_of_mem first
  obtain ⟨pre', post', loc'⟩ := List.append_of_mem second
  have a : Enabled p pre (.arrive w l) := (Run.enabledAt (loc ▸ run)).2
  have b : Enabled p pre' (.arrive w m) := (Run.enabledAt (loc' ▸ run)).2
  have eq := (sameOccurrence loc loc' (a.2 m) (b.2 l)).2
  cases eq
  rfl

/-- At a release, each bound warp has supplied an actual elected arrival;
a counter reaching zero is not itself a cross-lane memory edge. -/
theorem releaseNeedsWarp {p : Plan warps} {es : List (Event warps)}
    (run : Run p es) (released : Event.release ∈ es) (w : Fin warps) :
    ∃ elected, Before es (.arrive w elected) .release := by
  obtain ⟨pre, post, eq⟩ := List.append_of_mem released
  have atRelease : Enabled p pre .release := (Run.enabledAt (eq ▸ run)).2
  obtain ⟨l, came⟩ := (pending_zero pre).mp atRelease.2 w
  refine ⟨l, released, fun _ _ loc => ?_⟩
  have same := (sameOccurrence eq loc (Run.enabledAt (eq ▸ run)).1
    (Run.enabledAt (loc ▸ run)).1).1
  exact same ▸ came

/-- A returned warp has an entry from every lane, all at the same full mask. -/
theorem arrivalNeedsLane {p : Plan warps} {es : List (Event warps)} {w : Fin warps} {elected : Lane}
    (run : Run p es) (arrived : Event.arrive w elected ∈ es) (l : Lane) :
    Before es (.enter w l fullMask) (.sync w) ∧ Before es (.sync w) (.arrive w elected) := by
  have synced := before run arrived (fun _ ok => ok.1)
  exact ⟨before run synced.source (fun _ ok => ok l), synced⟩

private theorem refillControl {p : Plan warps} {es : List (Event warps)}
    (run : Run p es) (written : Event.write ∈ es) :
    Before es .release .acquire ∧ Before es .acquire .issue ∧ Before es .issue .write := by
  have effect := before run written (fun _ ok => ok)
  have issue := before run effect.source (fun _ ok => ok)
  exact ⟨before run issue.source (fun _ ok => ok), issue, effect⟩

/-- A refill cannot be issued before every listed reader in this generation.
This occurrence result still holds if the proxy fence is omitted. -/
theorem refillNeedsRead {p : Plan warps} {es : List (Event warps)} {w l k}
    (run : Run p es) (written : Event.write ∈ es) (listed : k < p.reads w l) :
    Before es (.read w l k) .write := by
  obtain ⟨release, issue, effect⟩ := refillControl run written
  obtain ⟨_, arrive⟩ := releaseNeedsWarp run release.source w
  obtain ⟨entry, sync⟩ := arrivalNeedsLane run arrive.source l
  have done := before run entry.source (fun _ ok => ok.2.1)
  have read := before run done.source (fun _ ok => ok k listed)
  exact read.trans (done.trans (entry.trans (sync.trans (arrive.trans (release.trans (issue.trans effect))))))

/-- Supported endpoint path, retaining the actual reader's own fence and the
matching elected arrival. No causality/ordering assertion is a trace premise. -/
structure Certificate (es : List (Event warps)) (w : Fin warps) (l : Lane) (k : Nat) : Prop where
  readDone : Before es (.read w l k) (.done w l)
  doneFence : Before es (.done w l) (.fence w l)
  fenceEnter : Before es (.fence w l) (.enter w l fullMask)
  converged : ∀ lane, Before es (.enter w lane fullMask) (.sync w)
  throughArrival : ∃ elected, Before es (.sync w) (.arrive w elected) ∧
    Before es (.arrive w elected) .release
  releaseAcquire : Before es .release .acquire
  acquireIssue : Before es .acquire .issue
  issueWrite : Before es .issue .write

/-- Per-generation join/read→refill bridge for an enclosing stage ring. The
caller matches the projected generation and extends it with the actual next
issue and write; no predecessor is inferred from bare parity or bootstrap. -/
theorem readToRefill {p : Plan warps} {es : List (Event warps)} {w l k}
    (run : Run p es) (fenced : p.fenced = true) (written : Event.write ∈ es)
    (listed : k < p.reads w l) : Certificate es w l k := by
  obtain ⟨release, issue, effect⟩ := refillControl run written
  obtain ⟨elected, arrive⟩ := releaseNeedsWarp run release.source w
  obtain ⟨entry, sync⟩ := arrivalNeedsLane run arrive.source l
  have fencedEntry := before run entry.source (fun _ ok => ok.2.2 fenced (by omega))
  have done := before run fencedEntry.source (fun _ ok => ok)
  have read := before run done.source (fun _ ok => ok k listed)
  exact ⟨read, done, fencedEntry, fun lane => (arrivalNeedsLane run arrive.source lane).1,
    ⟨elected, sync, arrive⟩, release, issue, effect⟩

namespace Ptx94

/-- Only program order and instruction-specific synchronization compose here.
An async issue→effect edge is an endpoint premise, not a `Control` edge. -/
abbrev Control (po sync : Event warps → Event warps → Prop) :=
  Relation.TransGen (fun a b => po a b ∨ sync a b)

/-- Interpretation obligations for a matched CTA-local, v0 EMPTY generation.
`covers` includes the fence state space and the same physical cell in the next
copy. See `WarpReturn.md` for the PTX clauses and the residual assumptions. -/
structure Laws (es : List (Event warps)) (po sync issued causal : Event warps → Event warps → Prop)
    (covers : Fin warps → Lane → Nat → Prop) : Prop where
  laneOrder : ∀ {w l k}, Before es (.read w l k) (.fence w l) → po (.read w l k) (.fence w l)
  warpMemory : ∀ {w l elected}, Before es (.fence w l) (.enter w l fullMask) →
    (∀ lane, Before es (.enter w lane fullMask) (.sync w)) →
    Before es (.sync w) (.arrive w elected) → Control po sync (.fence w l) (.arrive w elected)
  observe : ∀ {w elected}, Before es (.arrive w elected) .release → Before es .release .acquire →
    sync (.arrive w elected) .acquire
  issuerOrder : Before es .acquire .issue → po .acquire .issue
  issueEffect : Before es .issue .write → issued .issue .write
  explicitProxy : ∀ {w l k}, covers w l k → po (.read w l k) (.fence w l) →
    Control po sync (.fence w l) .issue → issued .issue .write → causal (.read w l k) .write

/-- Read→async refill ordering, conditional on the named PTX interpretations.
This never treats election, trace order, or the numerical count as a memory edge. -/
theorem interpret {es : List (Event warps)} {w l k po sync issued causal covers}
    (laws : Laws es po sync issued causal covers) (cell : covers w l k)
    (cert : Certificate es w l k) : causal (.read w l k) .write := by
  obtain ⟨elected, synced, counted⟩ := cert.throughArrival
  have gathered := laws.warpMemory cert.fenceEnter cert.converged synced
  have acquired := laws.observe counted cert.releaseAcquire
  exact laws.explicitProxy cell (laws.laneOrder (cert.readDone.trans cert.doneFence))
    ((gathered.tail (.inr acquired)).tail (.inl (laws.issuerOrder cert.acquireIssue)))
    (laws.issueEffect cert.issueWrite)

end Ptx94

namespace Controls
set_option maxRecDepth 4096

private def plan (fenced : Bool) : Plan 2 :=
  ⟨fun w l => if l = 1 then (if w = 0 then 2 else 1) else 0, fenced⟩

private def entries (w : Fin 2) : List (Event 2) :=
  (List.finRange 32).flatMap fun l =>
    let reads := (plan true).reads w l
    (List.range reads).map (.read w l) ++ [.done w l] ++
      (if l = 0 ∨ 0 < reads then [.fence w l] else []) ++ [.enter w l fullMask]

private def returned (w : Fin 2) : List (Event 2) := entries w ++ [.sync w, .arrive w 0]
private def refill : List (Event 2) := [.release, .acquire, .issue, .write]
private def good : List (Event 2) := returned 0 ++ returned 1 ++ refill

private theorem goodRun : Run (plan true) good := by decide +kernel

/-- Two warps return to one EMPTY epoch, while the tracked readers are not the
leaders. The first reader has two distinct occurrences in the same lane. -/
theorem inhabited : ∃ es, Run (plan true) es ∧ es.count .release = 1 ∧
    Certificate es 0 1 0 ∧ Certificate es 0 1 1 ∧ Certificate es 1 1 0 := by
  have written : Event.write ∈ good := by decide
  exact ⟨good, goodRun, releaseExactlyOnce goodRun (by decide),
    readToRefill goodRun rfl written (by decide), readToRefill goodRun rfl written (by decide),
    readToRefill goodRun rfl written (by decide)⟩

-- The reader's first occurrence has finished, but its second has not.
example : Run (plan true) [.read 0 1 0] ∧
    ¬ Run (plan true) [.read 0 1 0, .done 0 1] := by decide

private def missingLanePrefix := (entries 0).erase (.enter 0 1 fullMask)

/-- The lane did its reads and fence but did not reach the rendezvous. -/
example : Run (plan true) missingLanePrefix ∧
    ¬ Run (plan true) (missingLanePrefix ++ [.sync 0]) := by decide +kernel

/-- The lane enters under an inconsistent mask that still names itself. -/
example : ¬ Run (plan true) (missingLanePrefix ++ [.enter 0 1 0xfffffffe]) := by decide +kernel

/-- The other warp returned, but no release (or substitute second election
from that warp) is admitted while the second warp is missing. -/
example : Run (plan true) (returned 0) ∧ pending (returned 0) = 1 ∧
    ¬ Run (plan true) (returned 0 ++ [.release]) ∧
    ¬ Run (plan true) (returned 0 ++ [.arrive 0 1]) := by decide +kernel

private def electionsOnly := (good.erase (.sync 0)).erase (.sync 1)

/-- Both elections still decrement the bare count, but election by itself
supplies no documented warp memory-ordering edge. -/
theorem electionNotAggregation : electionsOnly.countP Event.isArrival = 2 ∧
    Event.write ∈ electionsOnly ∧ ¬ Run (plan true) electionsOnly ∧
    ¬ Certificate electionsOnly 0 1 0 := by
  refine ⟨by decide, by decide, by decide +kernel, fun c => ?_⟩
  exact (show Event.sync 0 ∉ electionsOnly by decide) (c.converged 1).1

private def missingFence := good.erase (.fence 0 1)

/-- Removing just the non-elected reader's proxy fence preserves the control
schedule (with fences not required), but loses the read→refill certificate. -/
theorem readerFenceNotLeaderFence : Run (plan false) missingFence ∧
    Event.fence 0 0 ∈ missingFence ∧ ¬ Run (plan true) missingFence ∧
    Before missingFence (.read 0 1 0) .write ∧ ¬ Certificate missingFence 0 1 0 := by
  have run : Run (plan false) missingFence := by decide +kernel
  refine ⟨run, by decide, by decide +kernel, refillNeedsRead run (by decide) (by decide), fun c => ?_⟩
  exact (show Event.fence 0 1 ∉ missingFence by decide) c.doneFence.1

end Controls
end Warpdrive.WarpReturn
