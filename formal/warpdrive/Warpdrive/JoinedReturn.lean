import Warpdrive.FanoutPaths
import Warpdrive.JoinCounter
import Warpdrive.WarpReturn

/-! Composition on a common stage history. Every physical warp arrival has
two interpretations: an elected-lane instruction at the fine level and one
reader ticket at the outer ring. Neither projection invents an arrival. -/
namespace Warpdrive.JoinedReturn
open WarpReturn (Lane)

inductive Mark (w : Nat) where
  | control (e : Fanout.Event (Fin w))
  | lane (generation : Nat) (e : WarpReturn.Event w)

def roleOnly : WarpReturn.Event w → Prop
  | .release | .acquire | .issue | .write => False
  | _ => True

/-- No coarse return/read is permitted without its actual lane instruction;
the role projection cannot forge a phase flip or a producer operation. -/
def Mark.valid : Mark w → Prop
  | .control ⟨.give _,_⟩ | .control ⟨.read _,_⟩ => False
  | .control _ => True
  | .lane _ e => roleOnly e

def Mark.outer : Mark w → Option (Fanout.Event (Fin w))
  | .control e => some e
  | .lane g (.arrive r _) => some ⟨.give r,g⟩
  | .lane g (.read r _ _) => some ⟨.read r,g⟩
  | _ => none

def Mark.body (g : Nat) : Mark w → Option (WarpReturn.Event w)
  | .lane k e => if g = k then some e else none
  | .control _ => none

private theorem only {xs : List (Mark w)} (valid : ∀ m ∈ xs, m.valid) {g e}
    (hit : e ∈ xs.filterMap (Mark.body g)) : roleOnly e := by
  obtain ⟨m,hm,eq⟩ := List.mem_filterMap.mp hit
  have ok := valid m hm
  cases m with
  | control => contradiction
  | lane k op =>
    change (if g = k then some op else none) = some e at eq
    split at eq <;> cases eq; exact ok

private theorem contributor {xs : List (Mark w)} (valid : ∀ m ∈ xs, m.valid) {g warp}
    (hit : Fanout.Event.mk (.give warp) g ∈ xs.filterMap Mark.outer) :
    ∃ l, WarpReturn.Event.arrive warp l ∈ xs.filterMap (Mark.body g) := by
  obtain ⟨m,hm,eq⟩ := List.mem_filterMap.mp hit
  have ok := valid m hm
  cases m with
  | control e => cases eq; exact False.elim ok
  | lane k op =>
    cases op <;> simp [Mark.outer] at eq
    obtain ⟨rfl,rfl⟩ := eq
    rename_i warp elected
    exact ⟨elected,List.mem_filterMap.mpr ⟨_,hm,by simp [Mark.body]⟩⟩

/-- A verifier of a single stage need only check the coarse ring and each
local epoch's *role instructions*. From those, derive the all-warp release,
its matching EMPTY grant and the next refill for every lane-level read.
The coarse subsequence pins the three appended control milestones to this
particular reuse; the final write is the stipulated next enabled event. This
certificate is on the projected role slice plus the matched boundary. It is
not a PTX ordering verdict on arbitrary chronological events. -/
theorem atRefill [NeZero w] {xs : List (Mark w)} {s g} {p : WarpReturn.Plan w}
    (valid : ∀ m ∈ xs, m.valid)
    (outer : Fanout.Joined Fanout.initial (xs.filterMap Mark.outer) s)
    (writing : Fanout.enabled (fun _ => True) s .write) (generation : s.written = g+1)
    (body : WarpReturn.Run p (xs.filterMap (Mark.body g))) (fenced : p.fenced = true) :
    (∀ warp, [⟨.give warp,g⟩,⟨.release,g⟩,⟨.take,g+1⟩,⟨.issue,g+1⟩].Sublist (xs.filterMap Mark.outer)) ∧
    ∀ warp lane k, k < p.reads warp lane →
      WarpReturn.Certificate (xs.filterMap (Mark.body g) ++ [.release,.acquire,.issue,.write]) warp lane k := by
  have path := Fanout.refillWitness outer writing generation
  refine ⟨path,?_⟩
  let log := xs.filterMap (Mark.body g)
  have zero : WarpReturn.pending log = 0 := WarpReturn.pending_zero log |>.mpr fun warp =>
    contributor valid ((path warp).subset (by simp))
  have fresh {e : WarpReturn.Event w} (notBody : ¬ roleOnly e) : e ∉ log :=
    fun hit => notBody (only valid hit)
  have atRelease : WarpReturn.Run p (log ++ [.release]) := WarpReturn.Run.snoc.mpr
    ⟨body,fresh (by simp [roleOnly]),Nat.pos_of_ne_zero (NeZero.ne w),zero⟩
  have atAcquire : WarpReturn.Run p ((log ++ [.release]) ++ [.acquire]) := by
    apply WarpReturn.Run.snoc.mpr
    exact ⟨atRelease, by simp [fresh (e := .acquire) (by simp [roleOnly])], by simp [WarpReturn.Enabled]⟩
  have atIssue : WarpReturn.Run p (((log ++ [.release]) ++ [.acquire]) ++ [.issue]) := by
    apply WarpReturn.Run.snoc.mpr
    exact ⟨atAcquire, by simp [fresh (e := .issue) (by simp [roleOnly])], by simp [WarpReturn.Enabled]⟩
  have atWrite : WarpReturn.Run p ((((log ++ [.release]) ++ [.acquire]) ++ [.issue]) ++ [.write]) := by
    apply WarpReturn.Run.snoc.mpr
    exact ⟨atIssue, by simp [fresh (e := .write) (by simp [roleOnly])], by simp [WarpReturn.Enabled]⟩
  intro warp lane k listed
  exact WarpReturn.readToRefill (by simpa [log] using atWrite) fenced (by simp) listed

/-- Recover the original-record boundary of a subsequence, without treating
an arbitrary before/after position as a synchronization primitive. -/
private theorem firstSource {xs : List α} {f : α → Option β} {b ys}
    (sub : (b :: ys).Sublist (xs.filterMap f)) : ∃ pre x post,
    xs = pre ++ x :: post ∧ f x = some b ∧ ys.Sublist (post.filterMap f) := by
  induction xs with
  | nil => simp at sub
  | cons x xs ih =>
    have later (h : (b :: ys).Sublist (xs.filterMap f)) : ∃ pre a q,
        x :: xs = pre ++ a :: q ∧ f a = some b ∧ ys.Sublist (q.filterMap f) := by
      obtain ⟨pre,a,post,eq,hit,rest⟩ := ih h
      exact ⟨x :: pre,a,post,by simp [eq],hit,rest⟩
    cases hx : f x with
    | none => exact later (by simpa [hx] using sub)
    | some v =>
      simp only [List.filterMap_cons,hx] at sub
      cases sub with
      | cons _ h => exact later h
      | cons₂ _ h => exact ⟨[],x,xs,rfl,hx,h⟩

private theorem bodyHit {pre : List (Mark w)} {e : WarpReturn.Event w} {g : Nat}
    (h : e ∈ pre.filterMap (Mark.body g)) : Mark.lane g e ∈ pre := by
  obtain ⟨m,mem,eq⟩ := List.mem_filterMap.mp h
  cases m with
  | control => contradiction
  | lane gen ev =>
    change (if g = gen then some ev else none) = some e at eq
    split at eq
    · rename_i same; cases eq; exact same ▸ mem
    · contradiction

/-- Complement to the projected certificate: in the *original merged history*
the actual reader's read and fence occur before the very elected arrival whose
following coarse events pay for the next refill. This does not infer the reader's
footprint, or a PTX proxy edge, from positions in that history. -/
theorem mergedReadReturn [NeZero w] {xs : List (Mark w)} {s g} {p : WarpReturn.Plan w}
    (valid : ∀ m ∈ xs, m.valid) (outer : Fanout.Joined Fanout.initial (xs.filterMap Mark.outer) s)
    (writing : Fanout.enabled (fun _ => True) s .write) (generation : s.written = g+1)
    (body : WarpReturn.Run p (xs.filterMap (Mark.body g))) (fenced : p.fenced = true)
    (warp lane k) (listed : k < p.reads warp lane) : ∃ pre elected post,
      xs = pre ++ .lane g (.arrive warp elected) :: post ∧
      Mark.lane g (.read warp lane k) ∈ pre ∧ Mark.lane g (.fence warp lane) ∈ pre ∧
      [Fanout.Event.mk .release g,⟨.take,g+1⟩,⟨.issue,g+1⟩].Sublist (post.filterMap Mark.outer) := by
  have path := Fanout.refillWitness outer writing generation warp
  obtain ⟨pre,m,post,eq,enc,tail⟩ := firstSource path
  have vm := valid m (by simp [eq])
  have shape : ∃ elected, m = .lane g (.arrive warp elected) := by
    cases m with
    | control c => cases enc; exact False.elim vm
    | lane gen op =>
      cases op <;> simp [Mark.outer] at enc
      obtain ⟨rfl,rfl⟩ := enc; exact ⟨_,rfl⟩
  obtain ⟨elected,rfl⟩ := shape
  have loc : xs.filterMap (Mark.body g) = pre.filterMap (Mark.body g) ++ .arrive warp elected :: post.filterMap (Mark.body g) := by
    simp [eq,Mark.body]
  have arrived : WarpReturn.Event.arrive warp elected ∈ xs.filterMap (Mark.body g) := by simp [loc]
  obtain ⟨ent,sync⟩ := WarpReturn.arrivalNeedsLane body arrived lane
  have atEnter := ent.trans sync
  have f : WarpReturn.Before _ (.fence warp lane) (.enter warp lane WarpReturn.fullMask) :=
    WarpReturn.before body atEnter.source (fun _ ok => ok.2.2 fenced (by omega))
  have fenceBefore := f.trans atEnter
  have doneBefore : WarpReturn.Before _ (.done warp lane) (.fence warp lane) :=
    WarpReturn.before body fenceBefore.source (fun _ ok => ok)
  have readBefore : WarpReturn.Before _ (.read warp lane k) (.done warp lane) :=
    WarpReturn.before body doneBefore.source (fun _ ok => ok k listed)
  exact ⟨pre,elected,post,eq,bodyHit ((readBefore.trans (doneBefore.trans fenceBefore)).2 _ _ loc),
    bodyHit (fenceBefore.2 _ _ loc),tail⟩

/-- The outer machine may use a numeric EMPTY guard, not an all-warps
predicate. Enrolling one return per warp is the physical binding (not one
arrival per lane). Derive its joined history, then interpret the local return.
All actual load debts and fence coverage must be mapped to this one slice. -/
theorem countedRefill [NeZero w] {xs : List (Mark w)} {s g count} {p : WarpReturn.Plan w}
    (valid : ∀ m ∈ xs, m.valid)
    (counter : JoinCounter.Run (JoinCounter.Binding.lanes w) w Fanout.initial (xs.filterMap Mark.outer) count s)
    (writing : Fanout.enabled (fun _ => True) s .write) (generation : s.written = g+1)
    (body : WarpReturn.Run p (xs.filterMap (Mark.body g))) (fenced : p.fenced = true)
    {warp lane k po sync issued causal covers} (listed : k < p.reads warp lane)
    (laws : WarpReturn.Ptx94.Laws (xs.filterMap (Mark.body g) ++ [.release,.acquire,.issue,.write]) po sync issued causal covers)
    (cell : covers warp lane k) : causal (.read warp lane k) .write := by
  have outer : JoinCounter.Run (JoinCounter.Binding.lanes w) (JoinCounter.Binding.lanes w).members.length
      Fanout.initial (xs.filterMap Mark.outer) count s := by simpa [JoinCounter.Binding.lanes] using counter
  exact WarpReturn.Ptx94.interpret laws cell ((atRefill valid outer.projects.1 writing generation body fenced).2 warp lane k listed)

end Warpdrive.JoinedReturn
