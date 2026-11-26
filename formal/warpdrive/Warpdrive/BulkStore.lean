import Warpdrive.Barrier

/-! A finite-prefix contract for CTA shared → global tensor stores (`.bulk_group`).
A ticket's group is fixed at issue by the number of *that thread's* previous commits.
The engine may read sources and finish writes independently of commits and waits. Only
an observed wait transfers credit back to a thread. See `../BulkStore.md` for the PTX
rules, matched handoff assumptions, physical-cell convention and FA4 evidence. -/
namespace Warpdrive.BulkStore

abbrev Thread := Nat
abbrev Cell := Nat

structure Version where
  writer : Thread
  stamp : Nat
  deriving DecidableEq

structure Ticket where
  issuer : Thread
  group : Nat
  stamp : Nat
  cells : List Cell
  deriving DecidableEq

inductive Kind where | source | full deriving DecidableEq

inductive Event where
  | write (lane : Thread) (cell : Cell)
  | fence (lane : Thread)
  | signal (cell : Cell) (v : Version) -- writer's release of this FULL phase
  | acquire (lane : Thread) (cell : Cell) (v : Version) -- true acquire of that phase
  | issue (lane : Thread) (cells : List Cell)
  | read (ticket : Nat) -- descriptor and *all* sources read by this transfer
  | finish (ticket : Nat) -- destination writes complete and visible to the issuer
  | commit (lane : Thread)
  | wait (lane : Thread) (kind : Kind) (keep : Nat) -- returning, not polling
  | handBack (issuer writer : Thread) (cell : Cell) -- matched EMPTY release/acquire
  | exitCTA
  deriving DecidableEq

/-- Newest first; a frame pairs an occurrence with its *strictly earlier* history. -/
abbrev Trace := List Event

def frames : Trace → List (Event × Trace)
  | [] => [] | e :: t => (e,t) :: frames t

private theorem earlier_mem {t pre : Trace} {e a : Event} (atEvent : (e,pre) ∈ frames t)
    (h : a ∈ pre) : a ∈ t := by
  induction t with
  | nil => simp [frames] at atEvent
  | cons b t ih =>
    obtain same | past := List.mem_cons.mp atEvent
    · cases same; exact List.mem_cons_of_mem _ h
    · exact List.mem_cons_of_mem _ (ih past)

def latest : Trace → Cell → Option Version
  | [], _ => none
  | .write i c :: t, d => if c = d then some ⟨i,t.length⟩ else latest t d
  | _ :: t, d => latest t d

def FencedSignal (t : Trace) (c : Cell) (v : Version) : Prop :=
  ∃ sg ∈ frames t, sg.1 = .signal c v ∧
    ∃ f ∈ frames sg.2, f.1 = .fence v.writer ∧ latest f.2 c = some v

instance (t c v) : Decidable (FencedSignal t c v) := by unfold FencedSignal; infer_instance

/-- The last write to the physical cell, the *writer's* fence, release, true acquire
by the *issuer*, in that order. Other lanes' fences and later writes cannot substitute. -/
def Published (t : Trace) (i : Thread) (c : Cell) : Prop :=
  match latest t c with
  | none => False
  | some v => ∃ ac ∈ frames t, ac.1 = .acquire i c v ∧ FencedSignal ac.2 c v

instance (t i c) : Decidable (Published t i c) := by
  unfold Published; split <;> infer_instance

/-- Lift the existing arrival-ticket join to all input cells of one stage. Each
arriving lane must supply its own fenced release for the cells it wrote. Project
the issuer's true wait on that very phase onto each such cell. -/
theorem joinedPublication {bound remaining seen : List Thread} {t : Trace} {cells : List Cell}
    (join : Barrier.Arrivals bound 0 remaining seen)
    (owners : ∀ c ∈ cells, ∃ v, latest t c = some v ∧ v.writer ∈ bound)
    (releases : ∀ w ∈ seen, ∀ c ∈ cells, ∀ v, latest t c = some v → v.writer = w →
      FencedSignal t c v) (i : Thread) :
    ∀ c ∈ cells, ∃ v, latest t c = some v ∧ Published (.acquire i c v :: t) i c := by
  intro c hc
  obtain ⟨v,current,boundWriter⟩ := owners c hc
  refine ⟨v,current,?_⟩
  simp only [Published,latest,current]
  exact ⟨(_, _),List.mem_cons_self,rfl,releases _ (Barrier.allArrived join _ boundWriter)
    c hc v current rfl⟩

def commits (t : Trace) (i : Thread) := t.count (.commit i)

def issues : Trace → List Ticket
  | [] => []
  | .issue i cs :: t => ⟨i,commits t i,t.length,cs⟩ :: issues t
  | _ :: t => issues t

/-- Zero-based group numbers. The open group has number `commits t i` and is never
included, even in `wait_group 0`. Empty commits also advance the group number. -/
def Covered (t : Trace) (i : Thread) (keep : Nat) (x : Ticket) : Prop :=
  x ∈ issues t ∧ x.issuer = i ∧ x.group + keep < commits t i

instance (t i keep x) : Decidable (Covered t i keep x) := by unfold Covered; infer_instance

def Kind.effect : Kind → Nat → Event | .source => .read | .full => .finish

/-- Observer-side credit, not actual engine progress. -/
def Observed (t : Trace) (need : Kind) (x : Ticket) : Prop :=
  ∃ f ∈ frames t, match f.1 with
    | .wait i kind keep => (need = .source ∨ kind = .full) ∧ Covered f.2 i keep x
    | _ => False

instance (t k x) : Decidable (Observed t k x) := by
  unfold Observed
  have (f : Event × Trace) : Decidable (match f.1 with
    | .wait i kind n => (k = .source ∨ kind = .full) ∧ Covered f.2 i n x
    | _ => False) := by split <;> infer_instance
  infer_instance

def Returned (t : Trace) (writer : Thread) (c : Cell) (x : Ticket) : Prop :=
  ∃ f ∈ frames t, f.1 = .handBack x.issuer writer c ∧ Observed f.2 .source x

instance (t w c x) : Decidable (Returned t w c x) := by unfold Returned; infer_instance

def ExitReady (t : Trace) := ∀ x ∈ issues t, Observed t .source x

def CanWrite (t : Trace) (writer : Thread) (c : Cell) :=
  ∀ x ∈ issues t, c ∈ x.cells → Returned t writer c x

/-- `cap` is the profile's upper bound on the committed, potentially incomplete group
suffix per issuer, *not* a universal ISA limit. A commit may need earlier groups to
have completed, but completion for this resource check grants no observable credit. -/
def enabled (cap : Nat) (t : Trace) : Event → Prop
  | .write w c => CanWrite t w c
  | .issue i cs => cs ≠ [] ∧ ∀ c ∈ cs, Published t i c
  | .read id => (∃ x ∈ issues t, x.stamp = id) ∧ .read id ∉ t
  | .finish id => .read id ∈ t ∧ .finish id ∉ t
  | .commit i => 0 < cap ∧ ∀ x ∈ issues t, x.issuer = i →
      x.group + cap < commits t i + 1 → .finish x.stamp ∈ t
  | .wait i k keep => keep < cap ∧ ∀ x ∈ issues t, Covered t i keep x → k.effect x.stamp ∈ t
  | .exitCTA => ExitReady t
  | _ => True

instance (cap t e) : Decidable (enabled cap t e) := by
  cases e <;> simp only [enabled, CanWrite, ExitReady] <;> infer_instance

def Run (cap : Nat) : Trace → Prop
  | [] => True
  | e :: t => Run cap t ∧ .exitCTA ∉ t ∧ enabled cap t e

instance decRun (cap) : (t : Trace) → Decidable (Run cap t)
  | [] => isTrue trivial
  | e :: t => let _ := decRun cap t; inferInstanceAs (Decidable (Run cap t ∧ _ ∧ enabled cap t e))

private theorem atFrame {cap t e p} (run : Run cap t) (f : (e,p) ∈ frames t) :
    Run cap p ∧ enabled cap p e := by
  induction t with
  | nil => simp [frames] at f
  | cons a t ih =>
    obtain same | past := List.mem_cons.mp f
    · cases same; exact ⟨run.1,run.2.2⟩
    · exact ih run.1 past

private theorem eventFrame {e : Event} {t : Trace} (h : e ∈ t) : ∃ p, (e,p) ∈ frames t := by
  induction t with
  | nil => simp at h
  | cons a t ih =>
    rcases List.mem_cons.mp h with rfl | past
    · exact ⟨_,List.mem_cons_self⟩
    · obtain ⟨p,hp⟩ := ih past; exact ⟨p,List.mem_cons_of_mem _ hp⟩

theorem finishedRead {cap t id} (run : Run cap t) (done_ : .finish id ∈ t) : .read id ∈ t := by
  obtain ⟨p,f⟩ := eventFrame done_
  exact earlier_mem f (atFrame run f).2.1

/-- Soundness at *every finite prefix*: a credited source/destination observation has
that transfer's actual asynchronous effect in the history, including a source observation
obtained from a full wait. Merely issuing, committing or finishing a neighbour is not enough. -/
theorem observedEffect {cap t need x} (run : Run cap t) (obs : Observed t need x) :
    need.effect x.stamp ∈ t := by
  obtain ⟨⟨e,p⟩,at_,match_⟩ := obs
  cases e <;> try contradiction
  rename_i i k keep
  obtain ⟨strong,covered⟩ := match_
  obtain ⟨pr,_,all⟩ := atFrame run at_
  have done_ := all x covered.1 covered
  apply earlier_mem at_
  cases k <;> cases need <;> first | exact done_ | exact finishedRead pr done_ | simp at strong

theorem reuseSafe {cap t c i} (run : Run cap (.write i c :: t)) {x : Ticket}
    (issued : x ∈ issues t) (touch : c ∈ x.cells) : .read x.stamp ∈ t := by
  obtain ⟨⟨_,p⟩,f,_,obs⟩ := run.2.2 x issued touch
  exact earlier_mem f (observedEffect (atFrame run.1 f).1 obs)

theorem exitSourceSafe {cap t} (run : Run cap (.exitCTA :: t)) {x : Ticket}
    (issued : x ∈ issues t) : .read x.stamp ∈ t :=
  observedEffect run.1 (run.2.2 x issued)

private theorem issueFrame {x : Ticket} {t : Trace} (issued : x ∈ issues t) :
    ∃ p, (.issue x.issuer x.cells,p) ∈ frames t ∧ x.group = commits p x.issuer ∧ x.stamp = p.length := by
  induction t with
  | nil => simp [issues] at issued
  | cons e t ih =>
    have lift (h : x ∈ issues t) : ∃ p, (.issue x.issuer x.cells,p) ∈ frames (e :: t) ∧
        x.group = commits p x.issuer ∧ x.stamp = p.length := by
      obtain ⟨p,f,h⟩ := ih h; exact ⟨p,List.mem_cons_of_mem _ f,h⟩
    cases e <;> first | exact lift issued | skip
    rcases List.mem_cons.mp issued with rfl | past
    · exact ⟨_,List.mem_cons_self,rfl,rfl⟩
    · exact lift past

/-- The engine cannot read an unissued cookie. Every cell that transfer reads was
published by the right writer to this issuer, before this (possibly still open) group. -/
theorem sourcePublished {cap t id} (run : Run cap (.read id :: t)) :
    ∃ x ∈ issues t, x.stamp = id ∧ ∃ p, (.issue x.issuer x.cells,p) ∈ frames t ∧
      x.group = commits p x.issuer ∧ ∀ c ∈ x.cells, Published p x.issuer c := by
  obtain ⟨x,h,rfl⟩ := run.2.2.1
  obtain ⟨p,f,g,_⟩ := issueFrame h
  exact ⟨x,h,rfl,p,f,g,(atFrame run.1 f).2.2⟩

/-- Between issue and asynchronous source read, a different version of a touched
cell cannot be substituted. A rewrite would already require this very ticket's read. -/
theorem pendingVersion {cap t x} (run : Run cap t) (issued : x ∈ issues t)
    (pending : .read x.stamp ∉ t) {c : Cell} (touch : c ∈ x.cells) :
    ∃ p, (.issue x.issuer x.cells,p) ∈ frames t ∧ x.stamp = p.length ∧
      latest t c = latest p c ∧ Published p x.issuer c := by
  induction t with
  | nil => simp [issues] at issued
  | cons e t ih =>
    by_cases old : x ∈ issues t
    · obtain ⟨p,f,id,same,pub⟩ := ih run.1 old (fun h => pending (List.mem_cons_of_mem _ h))
      refine ⟨p,List.mem_cons_of_mem _ f,id,?_,pub⟩
      apply Eq.trans _ same
      cases e <;> try rfl
      rename_i w d
      by_cases hit : d = c
      · subst d; exact False.elim (pending (List.mem_cons_of_mem _ (reuseSafe run old touch)))
      · simp [latest,hit]
    · cases e <;> first | exact False.elim (old issued) | skip
      rcases List.mem_cons.mp issued with rfl | h
      · exact ⟨t,List.mem_cons_self,rfl,rfl,run.2.2.2 c touch⟩
      · exact False.elim (old h)

/-- A sufficient rule to hand the stage back, rather than an assumption that it is safe
already. Every transfer touching this cell must belong to the observed group prefix;
the most recent `keep` groups and uncommitted copies may still use *other* cells.
The appended handBack represents a matched EMPTY release/acquire supplied by the
channel; the bulk wait alone does not synchronize the next writer. -/
theorem reuseAfterWait {cap t issuer kind keep c} (waited : Run cap (.wait issuer kind keep :: t))
    (covered : ∀ x ∈ issues t, c ∈ x.cells → x.issuer = issuer ∧ x.group + keep < commits t issuer)
    (writer : Thread) : Run cap (.write writer c :: .handBack issuer writer c ::
      .wait issuer kind keep :: t) := by
  refine ⟨⟨waited,by simp [waited.2.1],trivial⟩,by simp [waited.2.1],?_⟩
  intro x issued touch
  obtain ⟨rfl,older⟩ := covered x issued touch
  exact ⟨(_, _),List.mem_cons_self,rfl,(_, _),List.mem_cons_self,Or.inl rfl,issued,rfl,older⟩

/-! Executable witnesses. Four normalized pieces of O, two transfers per group;
all tables below use strict event positions, not arbitrary transfer names. -/
section Examples
private def publishFour : List Event :=
  ([0,1,2,3].map (.write 4)) ++ [.fence 4] ++ ([0,1,2,3].flatMap fun c =>
    [.signal c ⟨4,c⟩, .acquire 13 c ⟨4,c⟩])

private def twoGroups : Trace := (publishFour ++ [Event.issue 13 [0], .issue 13 [1], .commit 13,
    .issue 13 [2], .issue 13 [3], .commit 13]).reverse

private def afterFirst : Trace :=
  [.wait 13 .source 1, .read 13, .read 14, .read 16] ++ twoGroups

private def afterBoth : Trace := [.wait 13 .source 0, .read 17, .write 4 0,
    .handBack 13 4 0] ++ afterFirst

private def oldest : Ticket := ⟨13,0,13,[0]⟩
private def younger : Ticket := ⟨13,1,16,[2]⟩

/-- A younger copy read first; a wait retaining one group credits precisely the older
one, not the younger read. Releasing/rewriting the older source needs no global write. -/
theorem twoOutstanding : ¬ Run 2 (.wait 13 .source 1 :: .read 13 :: twoGroups) ∧
    Run 2 afterFirst ∧ Observed afterFirst .source oldest ∧ ¬ Observed afterFirst .source younger ∧
    ¬ Run 2 (.write 4 2 :: .handBack 13 4 2 :: afterFirst) ∧ ¬ Observed afterFirst .full oldest ∧
    Run 2 (.exitCTA :: afterBoth) ∧ .finish oldest.stamp ∉ afterBoth := by decide

/-- Same physical cell in both groups: retiring the older copy is not a
permit to overwrite the younger copy's still-live source. Its own read and
observing wait are required even though the old handback names this cell. -/
theorem overlappingSources :
    let copies := (publishFour ++ [Event.issue 13 [0],.commit 13,.issue 13 [0],.commit 13]).reverse
    let handed := [.handBack 13 4 0,.wait 13 .source 1,.read 13] ++ copies
    Run 2 handed ∧ ¬ Run 2 (.write 4 0 :: handed) ∧
      Run 2 (.write 4 0 :: .handBack 13 4 0 :: .wait 13 .source 0 :: .read 15 :: handed) := by decide

/-- A full wait is instead blocked until *every* covered copy has finished. It grants
issuer-visible destination credit as well as source credit, before any CTA exit. -/
private def fullyDone : Trace := [.wait 13 .full 0, .finish 13, .finish 17,
    .finish 14, .finish 16] ++ afterBoth

theorem fullDrain : ¬ Run 2 (.wait 13 .full 0 :: .finish 13 :: afterBoth) ∧ Run 2 fullyDone ∧
    Observed fullyDone .full oldest ∧ Observed fullyDone .full younger := by decide

/-- Keep the cross-thread FULL handoff, but remove only the writer's proxy fence.
A fence by the receiving lane alone does not rescue it. -/
theorem missingFence : let pre := [Event.acquire 13 0 ⟨4,0⟩, .signal 0 ⟨4,0⟩];
    (Run 2 (pre ++ [.write 4 0]) ∧ ¬ Run 2 (.issue 13 [0] :: pre ++ [.write 4 0])) ∧
    ¬ Run 2 (.issue 13 [0] :: pre ++ [.fence 13, .write 4 0]) ∧
    Run 2 (.issue 13 [0] :: pre ++ [.fence 4, .write 4 0]) := by decide

private def openCopy : Trace := .issue 13 [0] :: publishFour.reverse

/-- Lane 7's empty commit and returning full wait are valid but cannot retire lane
13's copy. Even after 13 commits, a wait by 7 still gives no source-release credit. -/
theorem mismatchedIssuer :
    let wrong := [.wait 7 .full 0, .commit 7, .read 13] ++ openCopy
    let otherWait := [.wait 7 .source 0, .commit 13] ++ wrong
    Run 2 otherWait ∧ Run 2 (.wait 13 .full 0 :: wrong) ∧
      ¬ Run 2 (.exitCTA :: .wait 13 .full 0 :: wrong) ∧ ¬ Run 2 (.exitCTA :: otherWait) ∧
      ¬ Run 2 (.write 4 0 :: .handBack 7 4 0 :: otherWait) := by decide

/-- Same issuer, correct wait, *later uncommitted issue*. The earlier group can be
observed; the later ticket is still open even though its source was physically read. -/
theorem uncommittedTail :
    let t := [.wait 13 .source 0, .read 16, .issue 13 [1], .commit 13, .read 13] ++ openCopy
    Run 2 t ∧ ¬ Run 2 (.exitCTA :: t) ∧
      Run 2 (.exitCTA :: .wait 13 .source 0 :: .commit 13 :: t) := by decide

/-- The configured two-group window is per issuer. A third commit there cannot
push a pending group outside it; an empty commit in another lane consumes no slot there. -/
theorem groupBudget : Run 2 twoGroups ∧ ¬ Run 2 (.commit 13 :: twoGroups) ∧
    Run 2 (.commit 7 :: twoGroups) ∧ ¬ Run 2 (.wait 13 .source 2 :: twoGroups) ∧
    Run 2 (.commit 13 :: .finish 13 :: .finish 14 :: afterFirst) := by decide

end Examples
end Warpdrive.BulkStore
