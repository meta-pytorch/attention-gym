import Warpdrive.Ptx94

/-! Executable-profile instantiation of the three positive rules from OrderAudit.md.
The physical assumptions here are fixed: one CTA and allocation, a valid 64×64
BF16 descriptor, one effect per destination element, one matching 8192-byte
completion. This is a restricted, prose-based interpretation, not a complete
implementation of the NVIDIA axiomatic consistency predicate. -/
namespace Warpdrive.BulkModel
open TmaOrder TmaWitness Ptx94

variable (fenced : Bool) (stage : Fin 2) (es : List TmaPhase.Event)

inductive PO : Node → Node → Prop where
  | reader {a b} : Seen stage es a → Seen stage es b → ReaderPO a b → PO a b
  | issuer {g} : SupportedStep fenced stage es ⟨g+1,.emptyWait⟩ ⟨g+1,.issue⟩ →
      PO ⟨g+1,.emptyWait⟩ ⟨g+1,.issue⟩

inductive Sync : Node → Node → Prop where
  | full {g} : SupportedStep fenced stage es ⟨g,.complete⟩ ⟨g,.fullWait⟩ → Sync ⟨g,.complete⟩ ⟨g,.fullWait⟩
  | empty {g} : SupportedStep fenced stage es ⟨g,.arrive⟩ ⟨g+1,.emptyWait⟩ → Sync ⟨g,.arrive⟩ ⟨g+1,.emptyWait⟩

abbrev Base := Relation.TransGen (fun a b => PO fenced stage es a b ∨ Sync fenced stage es a b)

/-- Only positive endpoint rules. Neither a complete-tx nor a proxy fence
becomes an untyped transitive edge. Withholding a rule does not produce an
actual hardware race; it tests whether this proof route can justify the pair. -/
inductive Protected (bulkVisibility : Bool) (i : Nat) : Node → Node → Prop where
  | sameAsync {g h} : SupportedStep fenced stage es ⟨g,.write⟩ ⟨g,.complete⟩ →
      Base fenced stage es ⟨g,.complete⟩ ⟨h,.issue⟩ → SupportedStep fenced stage es ⟨h,.issue⟩ ⟨h,.write⟩ →
      Protected bulkVisibility i ⟨g,.write⟩ ⟨h,.write⟩
  | published {g h r} : bulkVisibility = true → readsCell r i → SupportedStep fenced stage es ⟨g,.write⟩ ⟨g,.complete⟩ →
      Sync fenced stage es ⟨g,.complete⟩ ⟨g,.fullWait⟩ → PO fenced stage es ⟨g,.fullWait⟩ ⟨h,r.site⟩ →
      Protected bulkVisibility i ⟨g,.write⟩ ⟨h,r.site⟩
  | returned {g h r} : fenced = true → readsCell r i → PO fenced stage es ⟨g,r.site⟩ ⟨g,.fence⟩ →
      Seen stage es ⟨g,.fence⟩ → Base fenced stage es ⟨g,.fence⟩ ⟨h,.issue⟩ →
      SupportedStep fenced stage es ⟨h,.issue⟩ ⟨h,.write⟩ → Protected bulkVisibility i ⟨g,r.site⟩ ⟨h,.write⟩

def interpretation (i : Nat) : Interpretation es stage i where
  po := PO true stage es
  sync := Sync true stage es
  causal := Protected true stage es true i
  issued := SupportedStep true stage es
  completed := SupportedStep true stage es
  covers := Seen stage es
  reader := .reader
  issuer := .issuer
  issueEffect := id
  effectComplete := id
  observeFull := .full
  observeEmpty := .empty
  sharedFence := id

theorem laws (i : Nat) : ProxyLaws (interpretation stage es i) where
  sameAsync := .sameAsync
  implicitProxy := .published rfl
  explicitProxy := fun cell po fence tail issue => .returned rfl cell po fence tail issue

/-- Kernel-checked statement with no caller-supplied ordering relation or
proxy laws: all admitted phase runs of the recognized profile satisfy the
specified bulk fragment. Hardware/extraction conformance is not a premise proved here. -/
theorem baseline {es state} (run : TmaPhase.Steps TmaPhase.initial es state) :
    OrderedConflicts TmaPayload.scalar (fun a b => Protected true (TmaPhase.slot a.tile) es
      true a.element a.node b.node) (executed es) :=
  (Ptx94.admitted WitnessDecode.baselineDecoded run (fun s i => interpretation s es i)
    (fun s i => laws s es i)).2

/-- Controls on the exact direction being credited: neither kind of fence
supplies the other kind. Keep every control fact available to the checker. -/
theorem noReturn (seen : List TmaPhase.Event) (g h i) (s : Fin 2) :
    ¬ Protected false s seen true i ⟨g,.last⟩ ⟨h,.write⟩ := by
  have impossible {a b} (p : Protected false s seen true i a b) : a.site ≠ .write → b.site = .write → False := by
    cases p with | sameAsync | published => simp | returned no => cases no
  intro p; exact impossible p (by simp) rfl

theorem noPublication (seen : List TmaPhase.Event) (g h i) (s : Fin 2) :
    ¬ Protected true s seen false i ⟨g,.write⟩ ⟨h,.first⟩ := by
  have impossible {a b} (p : Protected true s seen false i a b) : a.site = .write → b.site ≠ .write → False := by
    cases p with | sameAsync | returned => simp | published no => cases no
  intro p; exact impossible p rfl (by simp)

/-- The refused direction is exercised at a real wrap of the phase machine,
not just a type mismatch on a static profile. Both control-only profiles use
the same valid finite phase trace. No claim about a hardware outcome. -/
theorem mutantAtWrap : WitnessDecode.decode WitnessDecode.noFence = some ⟨false⟩ ∧
    ∃ es state, TmaPhase.Steps TmaPhase.initial es state ∧ .readLast 0 ∈ es ∧ .write 2 ∈ es ∧
      ¬ Protected false 0 es true 4095 ⟨0,.last⟩ ⟨1,.write⟩ := by
  obtain ⟨es, state, run, _, last, refill, _⟩ := TmaPhase.reuseNonvacuous
  exact ⟨WitnessDecode.noFenceDecoded, es, state, run, last, refill, noReturn es 0 1 4095 0⟩

end Warpdrive.BulkModel
