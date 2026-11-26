import Warpdrive.TmaWitness
import Warpdrive.WitnessDecode

/-! Conditional interpretation of the CTA-local, single-descriptor witness. The
control path contains only po and sync. Issue→effect and effect→completion are
*endpoint* rules: a transfer does not publish unrelated prior issuer activity.
The instruction-specific interpretations needed in addition to §8 are enumerated
in ../OrderAudit.md. This file does not claim to implement NVIDIA PTX. -/
namespace Warpdrive.Ptx94
open TmaOrder TmaWitness

/-- The reader is one fixed lane. Its loop assigns a strict program order to
its own dynamic instruction sites, independent of completion timing. -/
private def readerIndex : Site → Option Nat
  | .fullWait => some 0 | .first => some 1 | .last => some 2
  | .fence => some 3 | .arrive => some 4 | _ => none

def ReaderPO (a b : Node) := ∃ x y, readerIndex a.site = some x ∧ readerIndex b.site = some y ∧
  (a.generation < b.generation ∨ (a.generation = b.generation ∧ x < y))

def readsCell (r : Reader) (element : Nat) := element = match r with | .first => 0 | .last => 4095

/-- One owner CTA, one physical stage and one aligned BF16 element. Decoding
does not prove these laws. In particular the descriptor extent and address
mapping justify the per-element interpretation, including the last BF16 load. -/
structure Interpretation (es : List TmaPhase.Event) (stage : Fin 2) (element : Nat) where
  po : Node → Node → Prop
  sync : Node → Node → Prop
  causal : Node → Node → Prop
  issued : Node → Node → Prop
  completed : Node → Node → Prop
  covers : Node → Prop  -- fence covers this shared cell in its state space
  reader : ∀ {a b}, Seen stage es a → Seen stage es b → ReaderPO a b → po a b
  issuer : ∀ {g}, SupportedStep true stage es ⟨g+1,.emptyWait⟩ ⟨g+1,.issue⟩ → po ⟨g+1,.emptyWait⟩ ⟨g+1,.issue⟩
  issueEffect : ∀ {g}, SupportedStep true stage es ⟨g,.issue⟩ ⟨g,.write⟩ → issued ⟨g,.issue⟩ ⟨g,.write⟩
  effectComplete : ∀ {g}, SupportedStep true stage es ⟨g,.write⟩ ⟨g,.complete⟩ → completed ⟨g,.write⟩ ⟨g,.complete⟩
  observeFull : ∀ {g}, SupportedStep true stage es ⟨g,.complete⟩ ⟨g,.fullWait⟩ → sync ⟨g,.complete⟩ ⟨g,.fullWait⟩
  observeEmpty : ∀ {g}, SupportedStep true stage es ⟨g,.arrive⟩ ⟨g+1,.emptyWait⟩ → sync ⟨g,.arrive⟩ ⟨g+1,.emptyWait⟩
  sharedFence : ∀ {g}, Seen stage es ⟨g,.fence⟩ → covers ⟨g,.fence⟩

abbrev Control {es s i} (m : Interpretation es s i) :=
  Relation.TransGen (fun a b => m.po a b ∨ m.sync a b)

/-- Only these endpoints may use the listed transitions. Neither completion
nor a generic-async proxy bridge is a transitive edge of Control. -/
structure ProxyLaws {es s i} (m : Interpretation es s i) : Prop where
  -- §8.9.5 same proxy + same CTA, with same-cell async attribution/order X2/X3/X6.
  sameAsync : ∀ {g h}, m.completed ⟨g,.write⟩ ⟨g,.complete⟩ → Control m ⟨g,.complete⟩ ⟨h,.issue⟩ →
    m.issued ⟨h,.issue⟩ ⟨h,.write⟩ → m.causal ⟨g,.write⟩ ⟨h,.write⟩
  -- X1b: only the result of the copy whose completion the reader observes.
  implicitProxy : ∀ {g h r}, readsCell r i → m.completed ⟨g,.write⟩ ⟨g,.complete⟩ →
    m.sync ⟨g,.complete⟩ ⟨g,.fullWait⟩ → m.po ⟨g,.fullWait⟩ ⟨h,r.site⟩ → m.causal ⟨g,.write⟩ ⟨h,r.site⟩
  -- X1a: the reading lane fences its own access in the covered state space.
  explicitProxy : ∀ {g h r}, readsCell r i → m.po ⟨g,r.site⟩ ⟨g,.fence⟩ → m.covers ⟨g,.fence⟩ →
    Control m ⟨g,.fence⟩ ⟨h,.issue⟩ → m.issued ⟨h,.issue⟩ ⟨h,.write⟩ → m.causal ⟨g,r.site⟩ ⟨h,.write⟩

private def tick (n : Node) := 10 * n.generation + match n.site with
  | .emptyWait => 0 | .issue => 1 | .write => 2 | .complete => 3 | .fullWait => 4
  | .first => 5 | .last => 6 | .fence => 7 | .arrive => 8

private theorem tickLt {f stage es a b} (p : SupportedPath f stage es a b) : tick a < tick b := by
  have one {x y} (st : SupportedStep f stage es x y) : tick x < tick y := by
    cases st.instruction <;> simp [tick] <;> omega
  induction p with
  | single e => exact one e
  | tail _ e ih => exact Nat.lt_trans ih (one e)

private theorem lastSeen {es stage f a b} (h : SupportedPath f stage es a b) : Seen stage es b := by
  have finish {x y} (st : SupportedStep f stage es x y) : Seen stage es y := by
    obtain ⟨pre,post,l,eq,_⟩ := st.witnessed
    exact ⟨l, by simp [eq]⟩
  cases h with | single st | tail _ st => exact finish st

/-- From a later fill, recover the *last* matching release and its acquiring
issuer. Across many generations, jump in the same reader's po rather than
propagating unrelated operations through intervening completions. -/
private theorem toRefill {es state stage i src h} (run : TmaPhase.Steps TmaPhase.initial es state)
    (m : Interpretation es stage i) (source : Seen stage es src) (fill : Seen stage es ⟨h+1,.write⟩)
    (prior : ReaderPO src ⟨h,.arrive⟩) : Control m src ⟨h+1,.issue⟩ ∧ m.issued ⟨h+1,.issue⟩ ⟨h+1,.write⟩ := by
  obtain ⟨issue, effect⟩ := stepAt run (TmaOrder.Step.issueWrite (fenced := true) _) fill
  obtain ⟨empty, wait⟩ := stepAt run (TmaOrder.Step.refill _) issue
  obtain ⟨arrival, sync⟩ := stepAt run (TmaOrder.Step.observeEmpty _) empty
  exact ⟨.tail (.tail (.single (.inl (m.reader source arrival prior))) (.inr (m.observeEmpty sync)))
      (.inl (m.issuer wait)), m.issueEffect effect⟩

private theorem completed {es state stage i g} (run : TmaPhase.Steps TmaPhase.initial es state)
    (m : Interpretation es stage i) (seen : Seen stage es ⟨g,.fullWait⟩) :
    m.completed ⟨g,.write⟩ ⟨g,.complete⟩ ∧ m.sync ⟨g,.complete⟩ ⟨g,.fullWait⟩ := by
  obtain ⟨done, obs⟩ := stepAt run (TmaOrder.Step.observeFull (fenced := true) _) seen
  exact ⟨m.effectComplete (stepAt run (TmaOrder.Step.writeComplete _) done).2, m.observeFull obs⟩

def CellOK (a : Node) (i : Nat) : Prop := match a.site with
  | .first => i = 0 | .last => i = 4095 | _ => True

private theorem readerOK {r : Reader} {g i} (ok : CellOK ⟨g,r.site⟩ i) : readsCell r i := by
  cases r <;> exact ok

private theorem interpret {es state stage i a b} (run : TmaPhase.Steps TmaPhase.initial es state)
    (m : Interpretation es stage i) (laws : ProxyLaws m) (ac : CellOK a i) (bc : CellOK b i)
    (c : CertificateOn true (SupportedPath true stage es) a b) : m.causal a b := by
  cases c with
  | @sameProxy g h p q =>
    have lt := tickLt q; simp [tick] at lt
    cases h with
    | zero => omega
    | succ h =>
      have full := lastSeen p
      obtain ⟨copy, obs⟩ := completed run m full
      have pre : ReaderPO ⟨g,.fullWait⟩ ⟨h,.arrive⟩ := by simp [ReaderPO, readerIndex]; omega
      obtain ⟨tail, issued⟩ := toRefill run m full (lastSeen q) pre
      exact laws.sameAsync copy ((Relation.TransGen.single (.inr obs)).trans tail) issued
  | @published g h r p q =>
    have lt := tickLt q
    have pre : ReaderPO ⟨g,.fullWait⟩ ⟨h,r.site⟩ := by cases r <;> simp_all [tick, ReaderPO, Reader.site, readerIndex] <;> omega
    obtain ⟨copy, obs⟩ := completed run m (lastSeen p)
    exact laws.implicitProxy (readerOK bc) copy obs (m.reader (lastSeen p) (lastSeen q) pre)
  | @returned g h r _ p q =>
    have lt := tickLt q; simp [tick] at lt
    cases h with
    | zero => omega
    | succ h =>
      have fence := lastSeen p
      have pre : ReaderPO ⟨g,.fence⟩ ⟨h,.arrive⟩ := by simp [ReaderPO, readerIndex]; omega
      obtain ⟨tail, issued⟩ := toRefill run m fence (lastSeen q) pre
      have seen {r : Reader} : Seen stage es ⟨g,r.site⟩ := by
        have last := (stepAt run (.readerFences g rfl) fence).1
        cases r with | last => exact last | first => exact (stepAt run (.readLast (fenced := true) _) last).1
      have seq : ReaderPO ⟨g,r.site⟩ ⟨g,.fence⟩ := by cases r <;> simp [ReaderPO, Reader.site, readerIndex]
      exact laws.explicitProxy (readerOK ac) (m.reader seen fence seq) (m.sharedFence fence) tail issued

private theorem ownCell (a : TmaPayload.Access) : CellOK a.node a.element := by
  cases a with | mk t op => cases op <;> trivial

/-- Conditional payload guarantee, not an automatic semantics of arbitrary PTX.
All represented conflicts of every admitted finite run, including partial runs. -/
theorem admitted {ptx es state} (recognized : WitnessDecode.decode ptx = some ⟨true⟩)
    (run : TmaPhase.Steps TmaPhase.initial es state) (m : ∀ stage i, Interpretation es stage i)
    (laws : ∀ stage i, ProxyLaws (m stage i)) :
    ptx = WitnessDecode.render ⟨true⟩ ∧ OrderedConflicts TmaPayload.scalar
      (fun a b => (m (TmaPhase.slot a.tile) a.element).causal a.node b.node) (executed es) := by
  refine ⟨WitnessDecode.exact recognized, ?_⟩
  have transfer {a b : TmaPayload.Access} (p : ProtectedBy true es a b) :
      (m (TmaPhase.slot a.tile) a.element).causal a.node b.node := by
    obtain ⟨_, equal, cert⟩ := p
    exact interpret run _ (laws _ _) (ownCell a) (equal ▸ ownCell b) cert
  intro a b ha hb ne shared wr
  exact ((certified run) a b ha hb ne shared wr).imp transfer transfer

end Warpdrive.Ptx94
