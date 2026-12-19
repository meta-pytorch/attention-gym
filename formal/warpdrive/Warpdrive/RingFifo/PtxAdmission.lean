import Warpdrive.RingFifo.PtxLoop

/-! The successful local poll (or first-lap producer skip) enables the corresponding
*admission* step of `RingFifo`. This is conditional on an interpretation of successful
polls at the synchronization instant. No issue site is relabeled as an async completion. -/
namespace Warpdrive.RingFifo.PtxAdmission
open PtxInt PtxCursor PtxEvents PtxLoop

def ringCursor : Role → State → Nat × Nat
  | .producer, q => (q.pIndex, q.pPhase) | .consumer, q => (q.cIndex, q.cPhase)

/-- The loop's live-ins describe the slot about to be taken. This relation is *not*
required to hold instruction-by-instruction between a take and its matching close. -/
structure Header (r : Role) (s : Regs) (q : State) : Prop where
  cursor : nats (r.profile.cursor s) = ringCursor r q
  wrapped : r = .producer → s.p 19 = q.wrapped
  indexBound : (r.profile.cursor s).1.toNat < 2
  phaseBit : (r.profile.cursor s).2.toNat < 2

/-- Semantic obligation, not proved by recognizing an opcode: the *successful* last
attempt of a packet observes the relevant physical barrier as `B.passes` at `q`. -/
structure InterpretsPoll (B : Barrier) (q : State) (base : Nat) (events : List Event) : Prop where
  full : ∀ i < 2, ∀ p n timeout, .polls n (.poll (base + 8*i) p timeout) ∈ events → B.passes (q.full i) p
  empty : ∀ i < 2, ∀ p n timeout, .polls n (.poll (base + 8*i + 16) p timeout) ∈ events → B.passes (q.empty i) p

def admitted (B : Barrier) (q : State) : Role → Prop
  | .producer => Step 2 B .reuse q {q with holdP := true, wrapped := q.wrapped || decide (q.pIndex + 1 = 2)}
  | .consumer => Step 2 B .reuse q {q with holdC := true, reads := q.reads ++ [q.slot q.cIndex]}

/-- Every completed local path admits `Step.acquire`/`Step.wait` under the stated poll
interpretation. On the producer's first lap it needs no poll premise at all. -/
theorem ringAdmission {B : Barrier} {q : State} {r : Role} {o : Choices} {s : Regs} {t : Result}
    (fit : (s.r 1).toNat + 32 ≤ 2^32) (hdr : Header r s q)
    (free : (if r = .producer then q.holdP else q.holdC) = false)
    (ran : turn reuse r o s = some t) (poll : InterpretsPoll B q (s.r 1).toNat t.events) : admitted B q r := by
  have trace := reuseTurn r o s fit hdr.indexBound hdr.phaseBit
  rw [ran] at trace
  have log := congrArg View.events (Option.some.inj trace)
  change t.events = (marks r (s.p 19) o).map (eventFor s o) at log
  have idx := congrArg Prod.fst hdr.cursor
  have phase := congrArg Prod.snd hdr.cursor
  cases r with
  | producer =>
    change (s.r 37).toNat = q.pIndex at idx
    change (s.r 36).toNat = q.pPhase at phase
    apply Step.acquire free
    intro wrapped
    change q.wrapped = true at wrapped
    have seen : .polls o.failedPolls (expected .emptyPoll s) ∈ t.events := by
      rw [log]; apply List.mem_map.mpr
      exact ⟨.poll .emptyPoll, by simp [marks, hdr.wrapped rfl, wrapped], rfl⟩
    exact poll.empty _ (idx ▸ hdr.indexBound) _ _ _ (by simpa [expected, Point.operands, Point.index, idx, phase] using seen)
  | consumer =>
    change (s.r 40).toNat = q.cIndex at idx
    change (s.r 39).toNat = q.cPhase at phase
    apply Step.wait free
    have seen : .polls o.failedPolls (expected .fullPoll s) ∈ t.events := by
      rw [log]; exact List.mem_map.mpr ⟨.poll .fullPoll, by simp [marks], rfl⟩
    exact poll.full _ (idx ▸ hdr.indexBound) _ _ _ (by simpa [expected, Point.operands, Point.index, idx, phase] using seen)

#print axioms ringAdmission

end Warpdrive.RingFifo.PtxAdmission
