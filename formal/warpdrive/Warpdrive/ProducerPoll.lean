import Warpdrive.Bootstrap
import Warpdrive.Beats

/-! Lower the uniform producer grant to each participant's own successful
EMPTY poll, followed by reunion at the elect.sync membermask. A partial prefix
may stop after any subset of returns. This does not discharge the separate
bra.uni condition on unsuccessful polls in the actual capture. -/
namespace Warpdrive.ProducerPoll
open TmaPhase (Lane slot)

private abbrev acquire : Device.Action := .role .acquire

private theorem stable {n d s op} (rel : Device.Related d s) (reach : TmaPhase.Reach s)
    (credit : Device.enabled n d acquire) (notGrant : op ≠ acquire) (ok : Device.enabled n d op) :
    Device.enabled n (Device.advance d op) acquire := by
  obtain ⟨pc, wait⟩ := credit
  have atWait := pc.1
  cases op with
  | role a =>
    cases a with
    | acquire => exact False.elim (notGrant rfl)
    | arm _ | issue _ => obtain ⟨guard, _⟩ := ok; rcases guard with h | h <;> simp_all
    | arrive l =>
      refine ⟨pc,?_⟩
      -- A ticket decrements a count, not a phase bit. Empty reset is separate.
      change ((BarrierLowering.applyEvent d.bars (.arrive (d.actors.use l).tile l)).empty (slot d.actors.fill.tile)).phase.val ≠ (cursorAt 1 d.actors.fill.tile).2
      rw [show ((BarrierLowering.applyEvent d.bars (.arrive (d.actors.use l).tile l)).empty (slot d.actors.fill.tile)).phase =
        (d.bars.empty (slot d.actors.fill.tile)).phase by
          change ((if slot d.actors.fill.tile = slot (d.actors.use l).tile then _ else _) : BarrierLowering.Register).phase = _; split <;> rfl]
      exact wait
    | _ => exact ⟨pc,wait⟩
  | empty j =>
    by_cases same : j = slot d.actors.fill.tile
    · subst j
      have grant := Actors.enabled rel.actors pc ((rel.bars.emptyWait _ _).mp wait)
      have matched := TmaPhase.producerWaitPhase reach ⟨grant,rfl⟩
      have all := (TmaPhase.emptyReady.mp ((rel.bars.emptyReady _).mp ok)) 0
      have w := reach.window (slot d.actors.fill.tile)
      have := w.arrivedConsumer 0; have := w.consumerPublished 0; omega
    · refine ⟨pc,?_⟩
      have idJ : slot j.val = j := Fin.ext (Nat.mod_eq_of_lt j.isLt)
      change ((BarrierLowering.applyEvent d.bars (.release j.val)).empty (slot d.actors.fill.tile)).wait _
      have eq : (BarrierLowering.applyEvent d.bars (.release j.val)).empty (slot d.actors.fill.tile) =
          d.bars.empty (slot d.actors.fill.tile) := by
        change (if slot d.actors.fill.tile = slot j.val then _ else _) = _
        rw [idJ, if_neg (Ne.symm same)]
      rw [eq]; exact wait
  | _ => exact ⟨pc,wait⟩

inductive Action where
  | poll (lane : Lane) | join | device (op : Beats.Action)

def project : Action → Beats.Action
  | .poll _ => .stutter | .join => .role .acquire | .device op => op

abbrev Tickets := Lane → Bool

def update (t : Tickets) : Action → Tickets
  | .poll l => fun k => k == l || t k
  | .join => fun _ => false
  | .device _ => t

-- All cell projections have the same barriers and PCs. The selected cell's
-- engine bitmap is irrelevant to testing an EMPTY credit.
private def monitor := Beats.view ⟨0,0⟩

/-- In the portable candidate, initial acquires are skipped in software. The
captured profile polls on all laps. Both use the same post-bootstrap argument. -/
def allowed (skipVirgin : Bool) (n : Nat) (d : Beats.State) (t : Tickets) : Action → Prop
  | .poll l => t l = false ∧ if skipVirgin then Bootstrap.skipVirginEnabled n (monitor d) acquire
                                            else Device.enabled n (monitor d) acquire
  | .join => ∀ l, t l = true
  | .device op => op ≠ .role .acquire ∧ Beats.enabled n d op

inductive Run (skipVirgin : Bool) (n : Nat) : Beats.State → Tickets → List Action → Beats.State → Prop where
  | stop (d t) : Run skipVirgin n d t [] d
  | step {d t a cmds final} : allowed skipVirgin n d t a →
      Run skipVirgin n (Beats.advance d (project a)) (update t a) cmds final →
      Run skipVirgin n d t (a::cmds) final

private def Sound (n : Nat) (d : Device.State) (t : Tickets) := ∀ l, t l = true → Device.enabled n d acquire

private theorem carry {n d cmds final s} (rel : Device.Related d s) (reach : TmaPhase.Reach s)
    (run : Device.Run n d cmds final) : ∃ u, Device.Related final u ∧ TmaPhase.Reach u ∧
      (acquire ∉ cmds → Device.enabled n d acquire → Device.enabled n final acquire) := by
  induction run generalizing s with
  | stop => exact ⟨s,rel,reach,fun _ => id⟩
  | step h _ ih =>
    obtain ⟨_,_,st,rel'⟩ := Device.step_projects rel reach h
    obtain ⟨u,r,hu,later⟩ := ih rel' (reach.step st)
    refine ⟨u,r,hu,?_⟩
    simp only [List.mem_cons, not_or]
    rintro ⟨ne,no⟩ issued; exact later no (stable rel reach issued (Ne.symm ne) h)

private theorem noAcquire {op : Beats.Action} (ne : op ≠ .role .acquire) :
    acquire ∉ Beats.project ⟨0,0⟩ op := by
  cases op with
  | role a => cases a <;> simp_all [Beats.project,acquire]
  | beat _ _ | complete _ => simp only [Beats.project]; split <;> simp [acquire]
  | _ => simp [Beats.project,acquire]

private theorem simulates {skip n d t cmds final} (run : Run skip n d t cmds final) {s}
    (rel : Device.Related (monitor d) s) (reach : TmaPhase.Reach s) (tickets : Sound n (monitor d) t) :
    Beats.Run n d (cmds.map project) final := by
  induction run generalizing s with
  | stop => exact .stop _
  | @step d t a cmds final ok _ ih =>
    have can : Beats.enabled n d (project a) := by
      cases a with
      | poll => trivial
      | join => exact ⟨tickets 0 (ok 0),trivial⟩
      | device => exact ok.2
    obtain ⟨u,rel',hu,stableNow⟩ := carry rel reach (Beats.project_step can ⟨0,0⟩)
    apply Beats.Run.step can (ih rel' hu ?_)
    cases a with
    | poll l =>
      have got : Device.enabled n (monitor d) acquire := by
        cases skip with | false => exact ok.2 | true => exact Bootstrap.skipVirginRefines rel reach ok.2
      exact fun _ _ => got
    | join => intro _ h; contradiction
    | device op => exact fun l h => stableNow (noAcquire ok.1) (tickets l h)

theorem Run.projected {skip n cmds final}
    (run : Run skip n Beats.initial (fun _ => false) cmds final) :
    Beats.Run n Beats.initial (cmds.map project) final :=
  simulates run Device.related_initial ⟨[],.nil _⟩ (by intro _ h; contradiction)

end Warpdrive.ProducerPoll
