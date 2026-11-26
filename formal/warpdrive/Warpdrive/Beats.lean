import Warpdrive.Device

/-! A copy has 4,096 independently schedulable BF16 destination effects. Completion
retires the copy only after every effect. To reuse the device proof, observe one
physical BF16 at a time; there need not be a single abstract write position for
all elements of a transfer. -/
namespace Warpdrive.Beats
open TmaPhase (Stage Event slot)
open TmaPayload (Access)

abbrev Element := Fin 4096

structure Cell where
  stage : Stage
  element : Element
  deriving DecidableEq

def cellOf (a : Access) : Cell := ⟨slot a.tile, match a.op with
  | .fill i => i | .first => 0 | .last => 4095⟩

theorem sameCell {a b : Access} {byte : Nat} (ha : TmaPayload.scalar.touches a byte)
    (hb : TmaPayload.scalar.touches b byte) : cellOf a = cellOf b := by
  have value (x : Access) : (cellOf x).element.val = x.element := by
    cases x with | mk n op => cases op <;> rfl
  have bounds (x : Access) := (cellOf x).element.isLt
  have := bounds a; have := bounds b
  simp only [TmaPayload.scalar, TmaPayload.Access.offset, ← value] at ha hb
  have stage : a.tile % 2 = b.tile % 2 := by omega
  have element : (cellOf a).element = (cellOf b).element := Fin.ext (by omega)
  have stages : (cellOf a).stage = (cellOf b).stage := Fin.ext stage
  cases h : cellOf a; cases h' : cellOf b; simp_all

/-- A live issue cookie owns its own bitmap; a set bit records one completed beat. -/
abbrev Copies := Nat → Option (Element → Bool)

structure State where
  actors : Actors.State := Actors.initial
  bars : BarrierLowering.State := BarrierLowering.initial
  copies : Copies := fun _ => none

def initial : State := {}

inductive Action where
  | role (op : Actors.Action) | beat (cookie : Nat) (i : Element) | complete (cookie : Nat)
  | full (j : Stage) | empty (j : Stage) | stutter

private def event (s : State) : Action → Event
  | .role op => Actors.emit s.actors op | .beat n _ => .write n | .complete n => .complete n
  | .full j => .publish j.val | .empty j => .release j.val | .stutter => .idle

private def setCopy (q : Copies) (n : Nat) (v : Option (Element → Bool)) : Copies :=
  fun k => if k = n then v else q k

private def update (s : State) : Action → Copies
  | .role (.issue _) => setCopy s.copies s.actors.fill.tile (some fun _ => false)
  | .beat n i => setCopy s.copies n ((s.copies n).map fun bits j => j == i || bits j)
  | .complete n => setCopy s.copies n none
  | _ => s.copies

def advance (s : State) (a : Action) : State :=
  ⟨match a with | .role op => Actors.advance s.actors op | _ => s.actors,
   BarrierLowering.applyEvent s.bars (event s a), update s a⟩

private def shell (s : State) : Device.State := ⟨s.actors, Transactions.initial, s.bars⟩

def enabled (tiles : Nat) (s : State) : Action → Prop
  | .beat n i => ∃ bits, s.copies n = some bits ∧ bits i = false
  | .complete n => ∃ bits, s.copies n = some bits ∧ ∀ i, bits i = true
  | .role op => Device.enabled tiles (shell s) (.role op) ∧ match op with
      | .issue _ => s.copies s.actors.fill.tile = none | _ => True
  | .full j => (s.bars.full j).ready | .empty j => (s.bars.empty j).ready | .stutter => True

inductive Run (tiles : Nat) : State → List Action → State → Prop where
  | stop (s) : Run tiles s [] s
  | step {s a rest t} : enabled tiles s a → Run tiles (advance s a) rest t → Run tiles s (a :: rest) t

/-- Native occurrences, even in prefixes ending midway through an issued copy. -/
def payload (s : State) : Action → Option Access
  | .beat n i => some ⟨n, .fill i⟩
  | .role .first => some ⟨(s.actors.use 0).tile, .first⟩
  | .role .last => some ⟨(s.actors.use 0).tile, .last⟩
  | _ => none

def trace : State → List Action → List Access
  | _, [] => []
  | s, a :: rest => (payload s a).toList ++ trace (advance s a) rest

private def queue (c : Cell) (copies : Copies) : Transactions.Engine :=
  ⟨fun n => (copies n).any fun bits => !(slot n == c.stage && bits c.element),
   fun n => (copies n).any fun bits => slot n == c.stage && bits c.element⟩

def view (c : Cell) (s : State) : Device.State := ⟨s.actors, queue c s.copies, s.bars⟩

/-- Beats outside the cell stutter. The opposite stage still needs a write token
for `Device.complete`; emit its unobserved abstract write at retirement. -/
def project (c : Cell) : Action → List Device.Action
  | .beat n i => if (⟨slot n, i⟩ : Cell) = c then [.write n] else [.stutter]
  | .complete n => if slot n = c.stage then [.complete n] else [.write n, .complete n]
  | .role op => [.role op] | .full j => [.full j] | .empty j => [.empty j] | .stutter => [.stutter]

private theorem engine_ext {x y : Transactions.Engine} (p : ∀ n, x.pending n = y.pending n)
    (f : ∀ n, x.finishing n = y.finishing n) : x = y := by
  cases x; cases y; congr <;> funext n <;> first | exact p n | exact f n

private theorem issue_queue {s : State} (c : Cell) (l : TmaPhase.Lane)
    (fresh : s.copies s.actors.fill.tile = none) :
    Transactions.applyEvent (queue c s.copies) (.issue s.actors.fill.tile l) =
      queue c (update s (.role (.issue l))) := by
  apply engine_ext <;> intro k <;> by_cases h : k = s.actors.fill.tile <;>
    simp [Transactions.applyEvent, queue, update, setCopy, h, fresh]

private theorem beat_queue {s : State} {n : Nat} {bits : Element → Bool} {i : Element}
    (c : Cell) (live : s.copies n = some bits) (fresh : bits i = false) :
    (if (⟨slot n, i⟩ : Cell) = c then Transactions.applyEvent (queue c s.copies) (.write n)
     else queue c s.copies) = queue c (update s (.beat n i)) := by
  obtain ⟨j,e⟩ := c
  apply engine_ext <;> intro k <;> by_cases hk : k = n <;> by_cases hj : slot n = j <;>
    by_cases he : i = e <;> subst_vars <;>
    simp_all [Transactions.applyEvent, queue, update, setCopy, bne, Ne.symm]
  all_goals simp [beq_false_of_ne hj]

private theorem complete_queue {s : State} {n : Nat} {bits : Element → Bool}
    (c : Cell) (live : s.copies n = some bits) (done_ : ∀ i, bits i = true) :
    Transactions.applyEvent (if slot n = c.stage then queue c s.copies
      else Transactions.applyEvent (queue c s.copies) (.write n)) (.complete n) =
      queue c (update s (.complete n)) := by
  apply engine_ext <;> intro k <;> by_cases h : k = n <;> by_cases j : slot n = c.stage <;>
    simp [Transactions.applyEvent, queue, update, setCopy, h, j, live, done_, bne]
  simp [beq_false_of_ne h]

private theorem stop_eq {n d t} (eq : d = t) : Device.Run n d [] t := eq ▸ .stop _

theorem project_step {tiles s a} (ok : enabled tiles s a) (c : Cell) :
    Device.Run tiles (view c s) (project c a) (view c (advance s a)) := by
  cases a with
  | beat n i =>
    obtain ⟨bits,live,fresh⟩ := ok
    have eq := beat_queue c live fresh
    by_cases hit : (⟨slot n, i⟩ : Cell) = c
    · subst c
      simp only [project, ↓reduceIte] at eq ⊢
      refine .step ?_ (stop_eq (congrArg (fun q => Device.State.mk s.actors q s.bars) eq))
      simp [Device.enabled, view, queue, live, fresh]
    · simp only [project, hit, if_false] at eq ⊢
      exact .step trivial (stop_eq (congrArg (fun q => Device.State.mk s.actors q s.bars) eq))
  | complete n =>
    obtain ⟨bits,live,done_⟩ := ok
    have eq := complete_queue c live done_
    by_cases hit : slot n = c.stage
    · simp only [project, hit, if_true] at eq ⊢
      refine .step ?_ (stop_eq (congrArg (fun q => Device.State.mk s.actors q
        (BarrierLowering.applyEvent s.bars (.complete n))) eq))
      simp [Device.enabled, view, queue, live, hit, done_]
    · simp only [project, hit, if_false] at eq ⊢
      refine .step ?_ (.step ?_ (stop_eq (congrArg (fun q => Device.State.mk s.actors q
        (BarrierLowering.applyEvent s.bars (.complete n))) eq)))
      · simp [Device.enabled, view, queue, live, hit]
      · simp [Device.enabled, Device.advance, Device.effect, Transactions.applyEvent]
  | role op =>
    cases op <;> refine .step ok.1 ?_ <;> first | exact .stop _ | skip
    rename_i l
    exact stop_eq (congrArg (fun q => Device.State.mk (Actors.advance s.actors (.issue l)) q s.bars)
      (issue_queue c l ok.2))
  | full j | empty j | stutter => exact .step ok (.stop _)

/-- Which events in this cell's abstract trace actually touch it? An abstract
write in this stage is precisely the selected beat; endpoint reads have fixed offsets. -/
def Cell.observes (c : Cell) : Event → Bool
  | .write n => slot n == c.stage
  | .readFirst n => decide ((⟨slot n, 0⟩ : Cell) = c)
  | .readLast n => decide ((⟨slot n, 4095⟩ : Cell) = c)
  | _ => false

def Cell.tag (c : Cell) (a : Access) : Option Event :=
  if cellOf a = c then some (Device.eventOf a) else none

private theorem project_log (s : State) (c : Cell) (a : Action) :
    (Device.payloadTrace (view c s) (project c a)).filter c.observes =
      (payload s a).toList.filterMap c.tag := by
  obtain ⟨stage,e⟩ := c
  cases a with
  | beat n i =>
    by_cases hit : (⟨slot n,i⟩ : Cell) = ⟨stage,e⟩
    · cases hit; simp [project, Device.payloadTrace, Device.effect, Device.payloadEvent, Cell.observes,
        payload, Cell.tag, cellOf, Device.eventOf]
    · simp [project, hit, Device.payloadTrace, Device.effect, Device.payloadEvent, payload, Cell.tag, cellOf]
  | complete n =>
    by_cases hit : slot n = stage <;> simp [project, hit, Device.payloadTrace, Device.effect,
      Device.payloadEvent, Cell.observes, payload]
  | role op =>
    cases op <;> simp [project, Device.payloadTrace, Device.effect, Actors.emit, Device.payloadEvent,
      Cell.observes, payload, Cell.tag, cellOf, Device.eventOf, view]
    all_goals simp only [List.filter_cons, List.filterMap_cons, Cell.observes, Cell.tag, cellOf,
      Device.eventOf, decide_eq_true_eq]
    all_goals split <;> simp_all
  | _ => rfl

private theorem append_run {n d xs t} (pre : Device.Run n d xs t) {ys u} (post : Device.Run n t ys u) :
    Device.Run n d (xs ++ ys) u ∧ Device.payloadTrace d (xs ++ ys) =
      Device.payloadTrace d xs ++ Device.payloadTrace t ys := by
  induction pre with
  | stop => exact ⟨post,rfl⟩
  | step ok _ ih =>
    obtain ⟨joined,log⟩ := ih post
    exact ⟨.step ok joined, by simp [Device.payloadTrace, log, List.append_assoc]⟩

/-- Forward simulation for every finite prefix, including the exact sequence of
writes and reads at the chosen cell. No progress or scheduling premise. -/
theorem Run.simulates {tiles s cmds t} (run : Run tiles s cmds t) (c : Cell) :
    Device.Run tiles (view c s) (cmds.flatMap (project c)) (view c t) ∧
    (Device.payloadTrace (view c s) (cmds.flatMap (project c))).filter c.observes =
      (trace s cmds).filterMap c.tag := by
  induction run with
  | stop => exact ⟨.stop _,rfl⟩
  | @step s a rest t ok _ ih =>
    obtain ⟨joined,log⟩ := append_run (project_step ok c) ih.1
    exact ⟨joined, by rw [List.flatMap_cons, log, List.filter_append, project_log, ih.2,
      trace, List.filterMap_append]⟩

/-- At each physical cell, one phase witness protects every conflict in its
native log. The witness may differ between cells of the very same transfer. -/
theorem safe {tiles cmds t} (run : Run tiles initial cmds t) (c : Cell) : ∃ es phase,
    TmaPhase.Steps TmaPhase.initial es phase ∧
    (es.filterMap Device.payloadEvent).filter c.observes = (trace initial cmds).filterMap c.tag ∧
    OrderedConflicts TmaPayload.scalar (fun a b => BulkModel.Protected true (slot a.tile) es
      true a.element a.node b.node) (fun a => a ∈ trace initial cmds ∧ cellOf a = c) := by
  obtain ⟨physical,log⟩ := run.simulates c
  change Device.Run tiles Device.initial _ _ at physical
  change (Device.payloadTrace Device.initial _).filter c.observes = _ at log
  obtain ⟨es,phase,steps,_,events,safety⟩ := Device.safe physical
  refine ⟨es,phase,steps,events ▸ log,?_⟩
  intro a b ha hb ne shared wr
  have observed {x : Access} (h : x ∈ trace initial cmds ∧ cellOf x = c) :
      Device.eventOf x ∈ Device.payloadTrace Device.initial (cmds.flatMap (project c)) := by
    have present : Device.eventOf x ∈ (trace initial cmds).filterMap c.tag :=
      List.mem_filterMap.mpr ⟨x,h.1,by simp [Cell.tag,h.2]⟩
    rw [← log, List.mem_filter] at present
    exact present.1
  exact safety a b (observed ha) (observed hb) ne shared wr

/-- The last BF16 may be written *first*. That is a real occurrence, not a tile
write: the first BF16 remains enabled, the last cannot repeat, and the copy
cannot retire. -/
theorem partialTransfer :
    let cmds : List Action := [.role .acquire, .role (.issue 0), .beat 0 4095]
    ∃ s, Run 1 initial cmds s ∧ trace initial cmds = [⟨0,.fill 4095⟩] ∧
      enabled 1 s (.beat 0 0) ∧ ¬enabled 1 s (.beat 0 4095) ∧ ¬enabled 1 s (.complete 0) := by
  let issued := advance (advance initial (.role .acquire)) (.role (.issue 0))
  refine ⟨advance issued (.beat 0 4095),.step ⟨by decide,trivial⟩
    (.step ⟨by decide,rfl⟩ (.step ⟨_,rfl,rfl⟩ (.stop _))),rfl,⟨_,rfl,rfl⟩,?_,?_⟩
  · rintro ⟨_,live,missing⟩; cases live; contradiction
  · rintro ⟨_,live,done_⟩; cases live; exact Bool.false_ne_true (done_ 0)

end Warpdrive.Beats
