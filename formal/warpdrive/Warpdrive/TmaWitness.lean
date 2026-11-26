import Warpdrive.TmaPayload
import Warpdrive.TmaPhase

namespace Warpdrive.TmaWitness
open TmaOrder
open TmaPhase (Event Lane Steps initial)

private def tile (stage : Fin 2) (gen : Nat) := 2 * gen + stage.val

/-- Reader means lane zero of warp one. All producer lanes go through EMPTY
before the copy election. Only the issue event depends on its winning lane.
The fence, when enabled, is expanded immediately before the lane-zero arrival;
a prefix stopped between them may omit the fence, as it has not enabled reuse. -/
def mark (stage : Fin 2) (n : Node) (elected : Lane) : Event :=
  let t := tile stage n.generation
  match n.site with
  | .issue => .issue t elected | .write => .write t | .complete => .complete t
  | .fullWait => .consumerWait t 0 | .first => .readFirst t | .last => .readLast t
  | .fence | .arrive => .arrive t 0 | .emptyWait => .producerWait t

/-- Membership in the phase projection; for a fence this names the *candidate*
release occurrence. Only a decoded fenced profile may expand a fence microstep. -/
def Seen (stage : Fin 2) (events : List Event) (n : Node) := ∃ l, mark stage n l ∈ events

/-- Two ordered microsteps of a single abstract release at a decoded fence site. -/
def WithArrival (f : Bool) (a b : Node) :=
  f = true ∧ a.site = .fence ∧ b = ⟨a.generation,.arrive⟩

private theorem prior {f stage a b es state after l} (e : TmaOrder.Step f a b)
    (run : Steps initial es state) (target : TmaPhase.Step state (mark stage b l) after) :
    Seen stage es a ∨ WithArrival f a b := by
  cases e with
  | issueWrite g => exact .inl (TmaPhase.writePredecessor run target)
  | writeComplete g => exact .inl ⟨0, TmaPhase.completePredecessor run target⟩
  | observeFull g => exact .inl ⟨0, TmaPhase.fullWaitCompletionPredecessor run target⟩
  | readFirst g => exact .inl ⟨0, TmaPhase.readFirstPredecessor run target⟩
  | readLast g => exact .inl ⟨0, TmaPhase.readLastPredecessor run target⟩
  | readerArrives g => exact .inl ⟨0, (TmaPhase.arrivalPredecessors run target).2 rfl⟩
  | readerFences g _ => exact .inl ⟨0, (TmaPhase.arrivalPredecessors run target).2 rfl⟩
  | fencedArrive g enabled => exact .inr ⟨enabled,rfl,rfl⟩
  | observeEmpty g =>
    change TmaPhase.Step state (.producerWait (tile stage (g+1))) after at target
    rw [show tile stage (g+1) = tile stage g + 2 by unfold tile; omega] at target
    exact .inl ⟨0, TmaPhase.refillWaitArrivalPredecessor run target 0⟩
  | refill g => exact .inl ⟨0, TmaPhase.issuePredecessor run target⟩

/-- Not an order inferred from a trace timestamp: require both the named
instruction clause and its two matching dynamic occurrences. -/
structure SupportedStep (f : Bool) (stage : Fin 2) (es : List Event) (a b : Node) : Prop where
  instruction : TmaOrder.Step f a b
  witnessed : ∃ pre post l, es = pre ++ mark stage b l :: post ∧
    (Seen stage pre a ∨ WithArrival f a b)

abbrev SupportedPath (f : Bool) (stage : Fin 2) (es : List Event) :=
  Relation.TransGen (SupportedStep f stage es)

theorem stepAt {f stage a b es t} (run : Steps initial es t) (e : TmaOrder.Step f a b)
    (seen : Seen stage es b) : Seen stage es a ∧ SupportedStep f stage es a b := by
  obtain ⟨l, seen⟩ := seen
  obtain ⟨pre, _, _, post, eq, prefixRun, target, _⟩ := run.locate seen
  have dep := prior e prefixRun target
  refine ⟨?_, ⟨e, pre, post, l, eq, dep⟩⟩
  rcases dep with ⟨la, earlier⟩ | ⟨_, af, bf⟩
  · exact ⟨la, by simp [eq, earlier]⟩
  · cases a with | mk i site => cases af; subst b; exact ⟨l, seen⟩

private theorem liftPath {f stage a b es t} (run : Steps initial es t) (path : Path f a b)
    (seen : Seen stage es b) : Seen stage es a ∧ SupportedPath f stage es a b := by
  induction path with
  | single e => obtain ⟨prev, base⟩ := stepAt run e seen; exact ⟨prev,.single base⟩
  | tail _ e ih =>
    obtain ⟨mid, last⟩ := stepAt run e seen
    obtain ⟨prev, p⟩ := ih mid
    exact ⟨prev, p.tail last⟩

def executed (es : List Event) (a : TmaPayload.Access) :=
  Seen (TmaPhase.slot a.tile) es a.node

def ProtectedBy (f : Bool) (es : List Event) (a b : TmaPayload.Access) :=
  a.tile % 2 = b.tile % 2 ∧ a.element = b.element ∧
    CertificateOn f (SupportedPath f (TmaPhase.slot a.tile) es) a.node b.node

/-- For every finite prefix of the admitted phase machine, all represented
same-cell conflicts carry positive, phase-matched, instruction-specific paths.
No future completion is used and no progress premise is needed. -/
theorem certified {es t} (run : Steps initial es t) :
    OrderedConflicts TmaPayload.scalar (ProtectedBy true es) (executed es) := by
  have realize {a b : TmaPayload.Access} (c : TmaPayload.Certified true a b) (ran : executed es b) :
      ProtectedBy true es a b := by
    obtain ⟨stage, same, cert⟩ := c
    have eq : TmaPhase.slot a.tile = TmaPhase.slot b.tile := Fin.ext stage
    refine ⟨stage, same, CertificateOn.realize (source := Path true)
      (target := SupportedPath true (TmaPhase.slot a.tile) es)
      (occurs := Seen (TmaPhase.slot a.tile) es) (fun p h => liftPath run p h) cert ?_⟩
    exact eq ▸ ran
  intro a b ha hb ne overlap wr
  let tiles := max a.tile b.tile + 1
  have syntactic := TmaPayload.certifiedPrefix tiles (fun e => e.tile < tiles) (fun _ h => h)
  exact (syntactic a b (by dsimp [tiles]; omega) (by dsimp [tiles]; omega) ne overlap wr).imp
    (realize · hb) (realize · ha)

end Warpdrive.TmaWitness
