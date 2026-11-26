import Warpdrive.TmaToy
import Warpdrive.Refinement

/-! Positive ordering certificates for a CTA-local bulk load ring. These are paths
in an instruction-specific proof calculus, not a definition of PTX causality.
The logical generation on a wait is the *matched successful phase*, not its parity.
Only the payload cell common to the two endpoints matters. Each instantiation is
for one physical stage, under one shared-memory address mapping. -/
namespace Warpdrive.TmaOrder

inductive Site where
  | issue | write | complete | fullWait | first | last | fence | arrive | emptyWait
  deriving DecidableEq

structure Node where
  generation : Nat
  site : Site
  deriving DecidableEq

/-- Positive premise names for one lap. FULL wait is the lane that reads;
EMPTY wait is the issuer of the next transfer. The read-lane arrival is one of
all arrivals required by EMPTY. Initial EMPTY credit is not a payload edge. -/
inductive Step (fenced : Bool) : Node → Node → Prop where
  | issueWrite g : Step fenced ⟨g,.issue⟩ ⟨g,.write⟩
  | writeComplete g : Step fenced ⟨g,.write⟩ ⟨g,.complete⟩
  | observeFull g : Step fenced ⟨g,.complete⟩ ⟨g,.fullWait⟩
  | readFirst g : Step fenced ⟨g,.fullWait⟩ ⟨g,.first⟩
  | readLast g : Step fenced ⟨g,.first⟩ ⟨g,.last⟩
  | readerArrives g : Step fenced ⟨g,.last⟩ ⟨g,.arrive⟩
  | readerFences g : fenced = true → Step fenced ⟨g,.last⟩ ⟨g,.fence⟩
  | fencedArrive g : fenced = true → Step fenced ⟨g,.fence⟩ ⟨g,.arrive⟩
  | observeEmpty g : Step fenced ⟨g,.arrive⟩ ⟨g+1,.emptyWait⟩
  | refill g : Step fenced ⟨g+1,.emptyWait⟩ ⟨g+1,.issue⟩

abbrev Path (fenced : Bool) := Relation.TransGen (Step fenced)

private theorem one {f a b} (s : Step f a b) : Path f a b := .single s

private theorem publish {f} (g) : Path f ⟨g,.write⟩ ⟨g,.fullWait⟩ :=
  .tail (one (.writeComplete g)) (.observeFull g)

private theorem recycle {f} (g) : Path f ⟨g,.arrive⟩ ⟨g+1,.write⟩ :=
  .tail (.tail (one (.observeEmpty g)) (.refill g)) (.issueWrite (g+1))

private theorem lap {f} (g) : Path f ⟨g,.write⟩ ⟨g+1,.write⟩ :=
  ((publish g |>.tail (.readFirst g) |>.tail (.readLast g) |>.tail (.readerArrives g))).trans
    (recycle g)

private theorem advance {f a : _} {i j : Nat} (h : Path f a ⟨i,.write⟩) (le : i ≤ j) :
    Path f a ⟨j,.write⟩ := by
  induction le with
  | refl => exact h
  | step _ ih => exact ih.trans (lap _)

inductive Reader where | first | last deriving DecidableEq

def Reader.site : Reader → Site | .first => .first | .last => .last

private theorem readAfter {f} (g) (r : Reader) : Path f ⟨g,.fullWait⟩ ⟨g,r.site⟩ := by
  cases r with
  | first => exact one (.readFirst g)
  | last => exact .tail (one (.readFirst g)) (.readLast g)

private theorem fenceAfter (g) (r : Reader) : Path true ⟨g,r.site⟩ ⟨g,.fence⟩ := by
  cases r with
  | first => exact .tail (one (.readLast g)) (.readerFences g rfl)
  | last => exact one (.readerFences g rfl)

/-- Deliberately no transitivity constructor. The first case is same proxy and
address in one CTA. The second carries the producing copy's own completion
observation. The third needs a matching generic→async fence on the path. A proof
consumer must interpret each case under the ISA, not equate Path with causality. -/
inductive CertificateOn (f : Bool) (path : Node → Node → Prop) : Node → Node → Prop where
  | sameProxy {g h} : path ⟨g,.write⟩ ⟨g,.fullWait⟩ → path ⟨g,.fullWait⟩ ⟨h,.write⟩ →
      CertificateOn f path ⟨g,.write⟩ ⟨h,.write⟩
  | published {g h} {r : Reader} : path ⟨g,.write⟩ ⟨g,.fullWait⟩ →
      path ⟨g,.fullWait⟩ ⟨h,r.site⟩ → CertificateOn f path ⟨g,.write⟩ ⟨h,r.site⟩
  | returned {g h} {r : Reader} : f = true → path ⟨g,r.site⟩ ⟨g,.fence⟩ →
      path ⟨g,.fence⟩ ⟨h,.write⟩ → CertificateOn f path ⟨g,r.site⟩ ⟨h,.write⟩

abbrev Certificate (f : Bool) := CertificateOn f (Path f)

/-- Transfer a syntactic certificate to the paths actually supported by a given
prefix. No assumption of progress or of future occurrences: start from the
observed endpoint and work *backwards* through required predecessors. -/
theorem CertificateOn.realize {f : Bool} {source target : Node → Node → Prop} {occurs : Node → Prop}
    (lift : ∀ {a b}, source a b → occurs b → occurs a ∧ target a b)
    {a b} (c : CertificateOn f source a b) (hb : occurs b) : CertificateOn f target a b := by
  cases c with
  | sameProxy p q =>
    obtain ⟨middle, last⟩ := lift q hb
    exact .sameProxy (lift p middle).2 last
  | published p q =>
    obtain ⟨middle, last⟩ := lift q hb
    exact .published (lift p middle).2 last
  | returned fence p q =>
    obtain ⟨middle, last⟩ := lift q hb
    exact .returned fence (lift p middle).2 last

theorem writesOrdered {f} {g h : Nat} (lt : g < h) : Certificate f ⟨g,.write⟩ ⟨h,.write⟩ :=
  .sameProxy (publish g) (advance (((readAfter g .last).tail (.readerArrives g)).trans (recycle g)) lt)

theorem readPublished {f} {g h : Nat} (le : g ≤ h) (r : Reader) :
    Certificate f ⟨g,.write⟩ ⟨h,r.site⟩ := by
  refine .published (publish g) ?_
  rcases Nat.eq_or_lt_of_le le with rfl | lt
  · exact readAfter g r
  · have next := ((readAfter (f := f) g .last).tail (.readerArrives g)).trans (recycle g)
    exact ((advance next lt).trans (publish h)).trans (readAfter h r)

theorem readReturned {g h : Nat} (lt : g < h) (r : Reader) :
    Certificate true ⟨g,r.site⟩ ⟨h,.write⟩ :=
  .returned rfl (fenceAfter g r) (advance ((one (.fencedArrive g rfl)).trans (recycle g)) lt)

/-- This rejection is a missing *certificate*, not a hardware counterexecution. -/
theorem missingFence (g h) (r : Reader) : ¬ Certificate false ⟨g,r.site⟩ ⟨h,.write⟩ := by
  have guard {a b : Node} (c : Certificate false a b) :
      b.site = .write → a.site = .write := by
    cases c with
    | sameProxy => simp
    | @published _ _ q _ _ => cases q <;> simp [Reader.site]
    | returned h _ _ => contradiction
  intro c
  have eq := guard c rfl
  cases r <;> contradiction

end Warpdrive.TmaOrder
