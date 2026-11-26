import Warpdrive.Fanout

/-! Matched witnesses on one physical stage. Endpoints are actual *occurrences*:
a prefix reaches the earlier access, then a finite middle contains the witnesses,
then the later access is enabled. This also covers repeated loads of the same
cell by the same reader. Chronology alone is not a synchronization edge. -/
namespace Warpdrive.Fanout
variable {R : Type} [DecidableEq R]

private def count (s : State R) (op : Action R) := (label s op).gen
private def tracked : Action R → Prop | .read _ => False | _ => True

private theorem increment (op act : Action R) (s : State R) (hok : tracked op) :
    count (advance s act) op = count s op + if op = act then 1 else 0 := by
  cases op <;> cases act <;> simp_all [tracked,count,label,advance,eq_comm]

private theorem mono {s es t : _} (h : Joined (R := R) s es t) (op : Action R) (ok : tracked op) :
    count s op ≤ count t op := by
  induction h with
  | stop => exact Nat.le_refl _
  | step _ _ ih => rw [increment _ _ _ ok] at ih; split at ih <;> omega

/-- Cut at the *particular* generation that the counter crossed. We keep
both pieces as admitted executions, not just a set of seen event kinds. -/
private theorem cut {s es t : _} (h : Joined (R := R) s es t) (op : Action R) (ok : tracked op)
    {g : Nat} (lo : count s op ≤ g) (hi : g < count t op) : ∃ pre a post,
    es = pre ++ ⟨op,g⟩ :: post ∧ Joined s pre a ∧ enabled (fun _ => True) a op ∧
    count a op = g ∧ Joined (advance a op) post t := by
  induction h with
  | stop => omega
  | @step s act rest final allow _ ih =>
    by_cases remains : count (advance s act) op ≤ g
    · obtain ⟨p,a,q,eq,left,en,atG,right⟩ := ih remains hi
      exact ⟨label s act :: p,a,q,by simp [eq],.step allow left,en,atG,right⟩
    · rw [increment _ _ _ ok] at remains
      split at remains
      · rename_i eq; subst act
        have atG : count s op = g := by omega
        exact ⟨[],s,rest,by simp [count] at atG; simp [← atG,label],.stop _,allow,atG,by assumption⟩
      · omega

omit [DecidableEq R] in
private theorem beforeRead (s : State R) (w : Window s) {r : R} (h : enabled (fun _ => True) s (.read r)) :
    s.released = s.returned r ∧ s.published = s.returned r + 1 ∧ s.acquired r = s.returned r + 1 := by
  change s.returned r < s.acquired r at h
  have := w.joined r; have := w.ticket r; have := w.granted r
  have := w.oneLap; have := w.writeTake; have := w.fullWrite; omega

omit [DecidableEq R] in
private theorem beforeWrite (s : State R) (w : Window s) (h : enabled (fun _ => True) s .write) :
    s.released = s.written ∧ s.taken = s.written + 1 ∧ s.published = s.written := by
  change s.written < s.issued at h
  have := w.issueTake; have := w.emptyFull; have := w.fullWrite; have := w.oneLap; omega

omit [DecidableEq R] in
/-- Ordered subsequence of the finite middle, permitting unrelated work by any
reader(s). Never use transitivity of PTX causality to infer endpoint protection. -/
private theorem extend {es pre post : List (Event R)} {a fixed : Event R} {earlier : List (Event R)}
    (eq : es = pre ++ fixed :: post) (h : earlier.Sublist pre) (last : a = fixed) :
    (earlier ++ [a]).Sublist es := by
  subst a; subst es
  exact h.append (List.Sublist.cons₂ _ (List.nil_sublist _))

theorem publicationPath [Inhabited R] {s mid t r} (w : Window (R := R) s)
    (write : enabled (fun _ => True) s .write) (run : Joined (advance s .write) mid t)
    (read : enabled (fun _ => True) t (.read r)) :
    s.written ≤ t.returned r ∧
    [⟨.publish,s.written⟩, ⟨.acquire r,s.written⟩].Sublist mid := by
  have next : Window (advance s .write) := (Run.step write (Run.stop _) : Joined s _ _).window w
  have after := beforeRead _ (run.window next) read
  have init := beforeWrite _ w write
  have bound := mono run .write trivial
  change s.written + 1 ≤ t.written at bound
  have localWindow := run.window next
  have := localWindow.oneLap; have := localWindow.writeTake
  have gen : s.written ≤ t.returned r := by omega
  have lo := w.granted r
  obtain ⟨pre,a,post,eq,lead,en,atG,_⟩ := cut run (.acquire r) trivial (g := s.written)
    (show s.acquired r ≤ s.written by omega) (show s.written < t.acquired r by omega)
  have matched := readerExact (lead.window next) en
  change a.acquired r = s.written at atG
  obtain ⟨p,_,q,eq',_,_,_,_⟩ := cut lead .publish trivial (g := s.written)
    w.fullWrite (show s.written < a.published by omega)
  refine ⟨gen, extend (earlier := [⟨.publish,s.written⟩]) eq ?_ rfl⟩
  rw [eq']; exact List.singleton_sublist.mpr (by simp)

/-- Cut backwards from an actual refill to a particular reader's last ticket.
All *four* milestones are in the same admitted execution. Preserve the
prefix ending just before give, so a preceding publication path can be attached
without chaining through an intervening copy's completion. -/
private theorem reclaimControl [Inhabited R] {s mid t g} (w : Window (R := R) s)
    (run : Joined s mid t) (endWrite : enabled (fun _ => True) t .write) (gen : t.written = g+1)
    (r : R) (loTake : s.taken ≤ g+1) (loEmpty : s.released ≤ g) (loRet : s.returned r ≤ g) :
    ∃ pre a, Joined s pre a ∧ enabled (fun _ => True) a (.give r) ∧
      ∀ {xs : List (Event R)}, xs.Sublist pre →
        (xs ++ [Event.mk (.give r) g,Event.mk .release g,Event.mk .take (g+1),Event.mk .issue (g+1)]).Sublist mid := by
  change t.written < t.issued at endWrite
  have fromIssue := w.issueTake
  obtain ⟨preI,i,_,ei,pi,issue,gi,_⟩ := cut run .issue trivial (g := g+1)
    (show s.issued ≤ g+1 by omega) (show g+1 < t.issued by omega)
  change i.issued = g+1 at gi; change i.issued < i.taken at issue
  obtain ⟨preT,take,_,et,pt,taken,gt,_⟩ := cut pi .take trivial loTake (show g+1 < i.taken by omega)
  change take.taken = g+1 at gt
  have matched := producerExact (pt.window w) taken
  obtain ⟨preR,rel,_,er,pr,all,gr,_⟩ := cut pt .release trivial loEmpty (show g < take.released by omega)
  change rel.released = g at gr; have ticket := all r trivial
  obtain ⟨preG,a,_,eg,pg,given,_,_⟩ := cut pr (.give r) trivial loRet (show g < rel.returned r by omega)
  refine ⟨preG,a,pg,given,?_⟩
  intro xs h
  simpa [List.append_assoc] using extend ei (extend et (extend er (extend eg h rfl) rfl) rfl) rfl

/-- The EMPTY acquisition for the later fill follows this reader's ticket for
the immediately previous generation. A peer may have returned before this
read. For a distant refill, only this reader's program order spans the gap. -/
theorem returnPath [Inhabited R] {s mid t r} (w : Window (R := R) s)
    (read : enabled (fun _ => True) s (.read r)) (run : Joined s mid t)
    (write : enabled (fun _ => True) t .write) : s.returned r < t.written ∧
    [⟨.give r,t.written-1⟩,⟨.release,t.written-1⟩,⟨.take,t.written⟩,⟨.issue,t.written⟩].Sublist mid := by
  have readGen := beforeRead _ w read
  have monotone := mono run .write trivial
  change s.written ≤ t.written at monotone
  have := w.fullWrite; have := w.oneLap
  have gen : s.returned r < t.written := by omega
  have h : t.written - 1 + 1 = t.written := by omega
  obtain ⟨_,_,_,_,close⟩ := reclaimControl w run write h.symm r (by omega) (by omega) (by omega)
  exact ⟨gen, by simpa only [List.nil_append,h] using close (List.nil_sublist _)⟩

/-- Even when a reader performs zero loads, a later refill has a control bridge
through its obtain/return protocol. No abstract path through an unrelated
async completion is credited. -/
theorem refillPath [Inhabited R] {s mid t} (w : Window (R := R) s) (first : enabled (fun _ => True) s .write)
    (run : Joined (advance s .write) mid t) (second : enabled (fun _ => True) t .write) (r : R) :
    s.written < t.written ∧
    [⟨.publish,s.written⟩,⟨.acquire r,s.written⟩,⟨.give r,t.written-1⟩,
     ⟨.release,t.written-1⟩,⟨.take,t.written⟩,⟨.issue,t.written⟩].Sublist mid := by
  have next : Window (advance s .write) := (Run.step first (Run.stop _) : Joined s _ _).window w
  have atStart := beforeWrite _ w first
  have inc := mono run .write trivial
  change s.written + 1 ≤ t.written at inc
  have h : t.written - 1 + 1 = t.written := by omega
  have := w.ticket r; have := w.granted r
  obtain ⟨_,_,prior,given,close⟩ := reclaimControl next run second h.symm r
    (show s.taken ≤ t.written-1+1 by omega) (show s.released ≤ t.written-1 by omega)
    (show s.returned r ≤ t.written-1 by omega)
  have earlier := (publicationPath w first prior (r := r) given).2
  exact ⟨inc,by simpa [h] using close earlier⟩

/-- From an entire stage history, reconstruct every contributor, the common
EMPTY flip, the successful grant, and this copy's issue. -/
theorem refillWitness [Inhabited R] {es t} (run : Joined (R := R) initial es t)
    (write : enabled (fun _ => True) t .write) {g : Nat} (later : t.written = g+1) (r : R) :
    [⟨.give r,g⟩,⟨.release,g⟩,⟨.take,g+1⟩,⟨.issue,g+1⟩].Sublist es := by
  obtain ⟨_,_,_,_,close⟩ := reclaimControl (invariant (Run.stop initial)) run write later r
    (Nat.zero_le _) (Nat.zero_le _) (Nat.zero_le _)
  exact close (List.nil_sublist _)

/-- Named handoff evidence. Multiple readers can share a cell without
ordering their reads. In each constructor, the *same* ticket holder links
the two endpoint protocols. Two unrelated roles in one CTA do not suffice. -/
inductive Evidence (es : List (Event R)) : Event R → Event R → Prop where
  | publication {g h r} : g ≤ h → [⟨.publish,g⟩,⟨.acquire r,g⟩].Sublist es →
      Evidence es ⟨.write,g⟩ ⟨.read r,h⟩
  | returned {g h r} : g < h → [⟨.give r,h-1⟩,⟨.release,h-1⟩,⟨.take,h⟩,⟨.issue,h⟩].Sublist es →
      Evidence es ⟨.read r,g⟩ ⟨.write,h⟩
  | overwritten {g h r} : g < h → [⟨.publish,g⟩,⟨.acquire r,g⟩,⟨.give r,h-1⟩,
      ⟨.release,h-1⟩,⟨.take,h⟩,⟨.issue,h⟩].Sublist es → Evidence es ⟨.write,g⟩ ⟨.write,h⟩

/-- Endpoint kinds of a conflicting pair on one cell. This excludes the
read/read case rather than imposing a total order on all readers. -/
inductive Hazard : Action R → Action R → Prop where
  | raw (r) : Hazard .write (.read r)
  | war (r) : Hazard (.read r) .write
  | waw : Hazard .write .write

theorem handoff [Inhabited R] {s mid t a b} (w : Window (R := R) s) (first : enabled (fun _ => True) s a)
    (run : Joined (advance s a) mid t) (last : enabled (fun _ => True) t b) (pair : Hazard a b) :
    Evidence mid (label s a) (label t b) := by
  cases pair with
  | raw r => obtain ⟨gen,p⟩ := publicationPath w first run last; exact .publication gen p
  | war r => obtain ⟨gen,p⟩ := returnPath w first run last; exact .returned gen p
  | waw => obtain ⟨gen,p⟩ := refillPath w first run last default; exact .overwritten gen p

end Warpdrive.Fanout
