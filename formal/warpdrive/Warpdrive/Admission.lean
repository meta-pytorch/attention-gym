import Warpdrive.ProducerPoll
import Warpdrive.CursorLowering
import Warpdrive.TmaLaunch

/-! The two cases an admission report must not conflate: ordering under the
explicit witness model, and unqualified conformance to the published ISA. -/
namespace Warpdrive.Admission
open CursorLowering

/-- Directly execute the admitted producer's register slice. For any legal
positive loop bound, on entry the first EMPTY operand is outside the two cases
named in PTX 9.4, even though the implementation convention grants the slot. -/
theorem firstWaitOutsideWindow {s : Registers} {l : TmaLaunch.Launch} (v : l.Valid)
    (positive : 0 < l.n) (base : s.r 1 = BitVec.ofNat 32 l.smemBase)
    (bound : s.r 7 = BitVec.ofNat 32 l.n) (role : s.r 2 = 0) :
    takenTarget (exec s .chooseProducer) .chooseProducer = none ∧
    let start := CursorLowering.replay .producer [] s
    waitInput (exec start .emptyAddr) .emptyWait = some (l.smemBase + 16, 1) ∧
      ¬ ∃ addr operand, waitInput (exec start .emptyAddr) .emptyWait = some (addr,operand) ∧
        Bootstrap.NamesPhase 0 operand := by
  have enters := (entryBranches v.count bound).1 role
  have fit : l.smemBase + sharedBytes ≤ 2^32 := by
    have := v.smemCapacity; have := v.smemLimit; unfold sharedBytes; omega
  have atZero := prefixAt .producer [] base bound v.count (by simp)
  have wait := waitAt _ atZero fit
  change waitInput (exec (CursorLowering.replay .producer [] s) .emptyAddr) .emptyWait =
    some (l.smemBase + 16, 1) at wait
  refine ⟨by simpa [Nat.ne_of_gt positive] using enters,wait,?_⟩
  rintro ⟨addr, operand, eq, valid⟩; rw [wait] at eq; cases eq
  exact Bootstrap.firstEmptyUncovered valid

inductive Report where
  | conditional | missingFence | unsupported
  deriving DecidableEq, Repr

private def classify : Option WitnessDecode.Shape → Report
  | some ⟨true⟩ => .conditional | some ⟨false⟩ => .missingFence | none => .unsupported

def assess (text : String) : Report := classify (WitnessDecode.decode text)

attribute [local irreducible] WitnessDecode.baseline WitnessDecode.noFence WitnessDecode.render WitnessDecode.decode

theorem conditional_iff {text} : assess text = .conditional ↔ text = WitnessDecode.baseline := by
  constructor
  · intro h
    unfold assess classify at h
    split at h
    next shape => exact (WitnessDecode.exact shape).trans (WitnessDecode.exact WitnessDecode.baselineDecoded).symm
    all_goals contradiction
  · rintro rfl; exact congrArg classify WitnessDecode.baselineDecoded

theorem noFence_report : assess WitnessDecode.noFence = .missingFence := by
  exact congrArg classify WitnessDecode.noFenceDecoded

/-- Top-level conditional result, in physical CTA-relative bytes. Each
physical byte in the payload is in bounds and has one phase witness that orders
all conflicting accesses to it. Different elements need not agree on one total
order. The actual runtime tensor map and the PTX→operational interpretation
remain the caller's assumptions; exact decoding does not supply either. -/
theorem checkedPayload {text l cmds t} (recognizes : assess text = .conditional) (v : TmaLaunch.Launch.Valid l)
    (run : ProducerPoll.Run false l.n Beats.initial (fun _ => false) cmds t) : text = WitnessDecode.baseline ∧
    ∀ (byte : Nat) (a b : TmaPayload.Access), a ∈ Beats.trace Beats.initial (cmds.map ProducerPoll.project) →
      b ∈ Beats.trace Beats.initial (cmds.map ProducerPoll.project) →
      a ≠ b → (TmaPayload.scalar.writes a ∨ TmaPayload.scalar.writes b) →
      (TmaLaunch.physicalStart a ≤ byte ∧ byte < TmaLaunch.physicalStart a + 2) →
      (TmaLaunch.physicalStart b ≤ byte ∧ byte < TmaLaunch.physicalStart b + 2) →
      byte < l.smemBytes ∧ l.smemBase + byte < 2^32 ∧ ∃ es phase,
        TmaPhase.Steps TmaPhase.initial es phase ∧
        (es.filterMap Device.payloadEvent).filter (Beats.cellOf a).observes =
          (Beats.trace Beats.initial (cmds.map ProducerPoll.project)).filterMap (Beats.cellOf a).tag ∧
        (BulkModel.Protected true (TmaPhase.slot a.tile) es true a.element a.node b.node ∨
         BulkModel.Protected true (TmaPhase.slot b.tile) es true b.element b.node a.node) := by
  refine ⟨conditional_iff.mp recognizes, ?_⟩
  intro byte a b ha hb ne writes ac bc
  have within := TmaLaunch.sharedBounds v (x := .payload) (s := TmaPhase.slot a.tile) (TmaLaunch.accessInStage ac)
  obtain ⟨i, ea, touchedA⟩ := (TmaLaunch.physicalFootprint a byte).mp ac
  obtain ⟨j, eb, touchedB⟩ := (TmaLaunch.physicalFootprint b byte).mp bc
  obtain rfl : i = j := by omega
  have cell := Beats.sameCell touchedA touchedB
  obtain ⟨es,phase,steps,log,safe⟩ := Beats.safe run.projected (Beats.cellOf a)
  exact ⟨within.2.1,within.2.2,es,phase,steps,log,
    safe a b ⟨ha,rfl⟩ ⟨hb,cell.symm⟩ ne ⟨_,touchedA,touchedB⟩ writes⟩

end Warpdrive.Admission
