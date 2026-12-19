import Warpdrive.RingFifo.PtxEvents

/-! One completed per-lane turn of either reuse loop, *from the loop header*. Decode the
whole interval, resolve forward branches, and treat only a checked, scoped, side-effect-free
wait/retry gadget as a repeated poll. Elections, read data and poll timeouts are inputs. The
observations are local issues, not a global trace of async effects or a progress claim. -/
namespace Warpdrive.RingFifo.PtxLoop
open PtxInt PtxCursor PtxEvents

inductive Role where
  | producer | consumer
  deriving DecidableEq, Repr

private def Role.bounds : Role → Nat × Nat
  | .producer => (62,105) | .consumer => (115,146)

private def Role.header : Role → Nat
  | .producer => 6 | .consumer => 16

def Role.profile : Role → Profile
  | .producer => .reuseP | .consumer => .reuseC

/-- These are precisely the effects visible to a per-lane word/predicate and ring-site
projection. The decoder pins the omitted 16-bit, 64-bit, load and store forms. -/
inductive Local where
  | int (i : Instr) | ring (site : Site) | retry (bar : Addr) (phase timeout : Nat)
  | elect (dst pred : Nat) | readData (dst : Nat) | proxyFence | silent
  deriving DecidableEq, Repr

inductive Token where
  | act (x : Local) | label (n : Nat) | branch (p target : Nat)
  deriving DecidableEq, Repr

inductive Code where
  | act (x : Local) (next : Code)
  | branch (p : Nat) (taken fall : Code)
  | backedge (p : Nat)
  deriving DecidableEq, Repr

private def clean (s : String) := String.mk ((s.toList.dropWhile Char.isWhitespace).reverse.dropWhile Char.isWhitespace).reverse

private def withoutEnd (s : String) (c : Char) : Option String := do
  let last :: rest := s.toList.reverse | none
  guard (last == c)
  return String.mk rest.reverse

private def branch? (s : String) : Option Token := do
  let text ← withoutEnd s ';'
  let [guardText, "bra", dst] := ((fields ' ' (text.toList.map (fun c => if c.isWhitespace then ' ' else c))).map
    String.mk).filter (!·.isEmpty) | none
  return .branch (← reg "@%p" guardText) (← reg "$L__BB0_" dst)

private def decodeLine (s : String) : Option Token := do
  if let some name := withoutEnd s ':' then return .label (← reg "$L__BB0_" name)
  if let some br := branch? s then return br
  if let some i := decode s then return .act (.int i)
  if let some site := decodeSite s then
    match site with
    | .arm .. | .copy .. | .arrive .. => return .act (.ring site)
    | _ => none -- a poll is legal only inside the scoped gadget below
  else
    let (op, args) ← operands s
    match op, args with
    | "elect.sync", [outs, "-1"] =>
      let [r,p] := (fields '|' outs.toList).map String.mk | none
      return .act (.elect (← reg "%r" r) (← reg "%p" p))
    | "fence.proxy.async.shared::cta", [""] => return .act .proxyFence
    | "cvt.f32.bf16", [r,"%rs1"] => return .act (.readData (← reg "%r" r))
    | ".pragma", ["\"nounroll\""] | "cvta.param.u64", ["%rd3", "%rd1"]
    | "mov.b64", ["%rd4", "0"] | "ld.shared.b16", ["%rs1", "[%r29+2314]"]
    | "st.global.b32", ["[%rd6]", "%r30"] | "add.s64", ["%rd6", "%rd6", "4"] => return .act .silent
    | _, _ => none

private def tokenize : List String → Option (List Token)
  | [] => some []
  | "// begin inline asm" :: "{" :: ".reg .pred P1;" :: "LAB_WAIT:" :: poll :: "@!P1 bra LAB_WAIT;" ::
      "}" :: "// end inline asm" :: tail => do
    let .poll a p t ← decodeSite poll | none
    return .act (.retry a p t) :: (← tokenize tail)
  | line :: tail => do return (← decodeLine line) :: (← tokenize tail)

/-- The final edge may repeat the turn. All other branches must resolve to unique,
forward, in-region labels. There is no fall-through on an unresolved target. -/
private def link (header : Nat) (tokens : List Token) : Option Code := do
  let .label start :: body := tokens | none
  let .branch p target :: rev := body.reverse | none
  guard (start == header && target == header)
  let (code, _) ← rev.foldlM (init := (Code.backedge p, ([] : List (Nat × Code)))) fun (fall, labels) t => do
    match t with
    | .act (.silent) => return (fall, labels)
    | .act a => return (.act a fall, labels)
    | .branch q dst => return (.branch q (← labels.lookup dst) fall, labels)
    | .label n =>
      guard (n != header && (labels.lookup n).isNone)
      return (fall, (n,fall) :: labels)
  return code

def decodeTurn (src : List String) (r : Role) : Option Code := do
  let (first, last) := r.bounds
  let lines ← slice src ((List.range (last-first+1)).map (first + ·))
  link r.header (← tokenize (lines.map clean))

/-- Independent choices for this *one* lane. The static destination identifies the
election or opaque data value (no site is re-executed within a completed turn). -/
structure Choices where
  elected : Nat → Bool
  word : Nat → Word
  failedPolls : Nat

/-- Small steps of the only poll gadget accepted by `tokenize`. `probe` writes the local
predicate; the following ordinary branch retries on `!P1`, without another register effect. -/
inductive PollPC where
  | probe | branch (p : Bool) | exit

inductive PollRun : PollPC → List Bool → Prop where
  | done : PollRun .exit []
  | probe (p) : PollRun (.branch p) xs → PollRun .probe (p :: xs)
  | branch (p) : PollRun (if !p then .probe else .exit) xs → PollRun (.branch p) xs

private def packet (xs : List Bool) := ∃ n, xs = List.replicate n false ++ [true]

/-- Exactly the finite executions that exit the scoped retry loop. There need not be one. -/
theorem completedPolls {xs : List Bool} : PollRun .probe xs ↔ ∃ n, xs = List.replicate n false ++ [true] := by
  have sound {pc ys} (run : PollRun pc ys) : match pc with
      | .probe | .branch false => packet ys | .exit | .branch true => ys = [] := by
    induction run with
    | done => rfl
    | branch p _ ih => cases p <;> exact ih
    | probe p _ ih =>
      cases p with
      | false => obtain ⟨n,rfl⟩ := ih; exact ⟨n+1, by rw [List.replicate_succ]; rfl⟩
      | true => exact ⟨0, congrArg (true :: ·) ih⟩
  constructor
  · exact sound
  · rintro ⟨n,rfl⟩
    induction n with
    | zero => exact .probe true (.branch true .done)
    | succ n ih => exact .probe false (.branch false ih)

inductive Event where
  | polls (failures : Nat) (attempt : Issue) -- same operands for all failures and the final pass
  | issued (i : Issue) | proxyFence
  deriving DecidableEq, Repr

structure Result where
  regs : Regs
  events : List Event
  again : Bool

private def Local.effect (o : Choices) (s : Regs) : Local → Regs × Option Event
  | .int i => (exec s i, none)
  | .elect d p => ((s.write d (o.word d)).writeP p (o.elected p), none)
  | .readData d => (s.write d (o.word d), none)
  | .ring site => (s, some (.issued (site.issue s)))
  | .retry a p t => (s, some (.polls o.failedPolls ((Site.poll a p t).issue s)))
  | .proxyFence => (s, some .proxyFence)
  | .silent => (s, none)

def interpret (o : Choices) (s : Regs) : Code → Result
  | .backedge p => ⟨s, [], s.p p⟩
  | .branch p yes no => if s.p p then interpret o s yes else interpret o s no
  | .act a k =>
    let (s', mark) := a.effect o s
    let t := interpret o s' k
    {t with events := mark.toList ++ t.events}

def turn (src : List String) (r : Role) (o : Choices) (s : Regs) : Option Result :=
  (decodeTurn src r).map (interpret o s)

inductive Mark where
  | poll (k : Point) | issue (k : Point) | fence
  deriving DecidableEq, Repr

/-- The event language of one *lane*: the arm and the copy have independent elections.
Only the producer skip is decided by the old wrapped bit. -/
def marks (r : Role) (wrapped : Bool) (o : Choices) : List Mark := match r with
  | .producer => (if wrapped then [.poll .emptyPoll] else []) ++
      (if o.elected 7 then [.issue .armFull] else []) ++ (if o.elected 9 then [.issue .issueFull] else [])
  | .consumer => [.poll .fullPoll, .fence, .issue .returnEmpty]

private def materialize (o : Choices) (site : Point → Option Issue) : Mark → Option Event
  | .poll k => (site k).map (.polls o.failedPolls)
  | .issue k => (site k).map .issued
  | .fence => some .proxyFence

structure View where
  base : Nat
  cursor : Nat × Nat
  wrapped : Bool -- on the consumer this register is untouched
  events : List Event
  again : Bool
  deriving DecidableEq, Repr

def view (r : Role) (t : Result) : View :=
  ⟨(t.regs.r 1).toNat, nats (r.profile.cursor t.regs), t.regs.p 19, t.events, t.again⟩

def continues (r : Role) (s : Regs) := (s.r (if r = .producer then 35 else 38) + 1) != 0

private def sliced (r : Role) (s : Regs) (o : Choices) : Option View := do
  let cursor ← (project reuse r.profile.sites s r.profile.cursor).map nats
  let wrapped ← project reuse r.profile.sites s (fun t => t.p 19)
  let events ← (marks r (s.p 19) o).mapM (materialize o (atSite reuse · s))
  return ⟨(s.r 1).toNat, cursor, wrapped, events, continues r s⟩

-- Normalize closed parser applications once, letting `simp` see constructor-headed
-- branches. Kernel checking, not trust in this proof optimization, links them to `reuse`.
section
open Lean Meta
local elab "decoded_turn% " src:term : term => do
  let e ← Elab.Term.elabTerm src (some (mkApp (mkConst ``Option [.zero]) (mkConst ``Code)))
  withTransparency .all (reduce e)

set_option maxRecDepth 2000
set_option maxHeartbeats 1000000 in
private def producerCode := decoded_turn% (decodeTurn reuse .producer)
set_option maxHeartbeats 1000000 in
private def consumerCode := decoded_turn% (decodeTurn reuse .consumer)
end

set_option maxRecDepth 2000 in
set_option maxHeartbeats 2000000 in
private theorem completeSlices (r : Role) (s : Regs) (o : Choices) :
    (turn reuse r o s).map (view r) = sliced r s o := by
  cases r with
  | producer =>
    change (producerCode.map (interpret o s)).map (view .producer) = _
    have flag : project reuse Profile.reuseP.sites s (fun t => t.p 19) = some ((s.r 37 == 1) || s.p 19) := rfl
    cases hw : s.p 19 <;> cases ha : o.elected 7 <;> cases hc : o.elected 9 <;>
      simp (config := { decide := true }) only [producerCode, Option.map, interpret, Local.effect,
        exec, Regs.write, Regs.writeP, Arg.val, Bool.not_false, Bool.not_true, hw, ha, hc,
        ↓reduceIte, sliced, Role.profile, marks, view, flag, Option.toList] <;> rfl
  | consumer =>
    change (consumerCode.map (interpret o s)).map (view .consumer) = _
    cases hr : s.r 7 != (⟨⟨0, by decide⟩⟩ : Word) <;>
      simp (config := { decide := true }) only [consumerCode, Option.map, interpret, Local.effect,
        exec, Regs.write, Regs.writeP, Arg.val, Cmp.eval, ne_eq, hr, ↓reduceIte, sliced,
        marks, view, Option.toList] <;> rfl

def eventFor (s : Regs) (o : Choices) : Mark → Event
  | .poll k => .polls o.failedPolls (expected k s)
  | .issue k => .issued (expected k s)
  | .fence => .proxyFence

private theorem sitesMatch (r : Role) (o : Choices) (s : Regs) (fit : (s.r 1).toNat + 32 ≤ 2^32)
    (hi : (r.profile.cursor s).1.toNat < 2) :
    (marks r (s.p 19) o).mapM (materialize o (atSite reuse · s)) =
      some ((marks r (s.p 19) o).map (eventFor s o)) := by
  cases r with
  | producer =>
    have poll := reuseSiteOperands .emptyPoll s fit hi
    have arm := reuseSiteOperands .armFull s fit hi
    have copy := reuseSiteOperands .issueFull s fit hi
    cases hw : s.p 19 <;> cases ha : o.elected 7 <;> cases hc : o.elected 9 <;>
      simp [marks, hw, ha, hc, materialize, eventFor, List.mapM, List.mapM.loop, poll, arm, copy]
  | consumer =>
    have poll := reuseSiteOperands .fullPoll s fit hi
    have arrive := reuseSiteOperands .returnEmpty s fit hi
    simp [marks, materialize, eventFor, List.mapM, List.mapM.loop, poll, arrive]

def nextWrapped (r : Role) (s : Regs) := match r with
  | .producer => s.p 19 || decide ((s.r 37).toNat + 1 = 2)
  | .consumer => s.p 19

/-- Every completed local path from either header: old-stage issues in order, one cursor
advance and the actual backedge predicate. `failedPolls` is arbitrary, not a retry bound. -/
theorem reuseTurn (r : Role) (o : Choices) (s : Regs) (fit : (s.r 1).toNat + 32 ≤ 2^32)
    (hi : (r.profile.cursor s).1.toNat < 2) (hp : (r.profile.cursor s).2.toNat < 2) :
    (turn reuse r o s).map (view r) = some
      ⟨(s.r 1).toNat, advance 2 (r.profile.cursor s).1.toNat (r.profile.cursor s).2.toNat, nextWrapped r s,
       (marks r (s.p 19) o).map (eventFor s o), continues r s⟩ := by
  have depth : r.profile.depth = 2 := by cases r <;> rfl
  have cur := cursorAdvance r.profile s (depth ▸ hi) hp
  rw [depth] at cur
  have flag : project reuse r.profile.sites s (fun t => t.p 19) = some (nextWrapped r s) := by
    cases r with
    | producer => exact reuseWrapped s hi
    | consumer => rfl
  have src : r.profile.source = reuse := by cases r <;> rfl
  rw [src] at cur
  rw [completeSlices, sliced, cur, flag, sitesMatch r o s fit hi]; rfl

-- A retry that falls through on timeout cannot borrow the completed-poll interpretation.
example : (decodeTurn (reuse.set 73 "@P1 bra LAB_WAIT;") .producer).isNone = true := by decide +kernel
example : (decodeTurn (reuse.set 127 "@%p16 bra $L__BB0_19;") .consumer).isNone = true := by decide +kernel

private def first : Regs := ⟨fun r => if r = 36 then 1 else 0, fun _ => false⟩
private def elected : Choices := ⟨fun _ => true, fun _ => 0, 3⟩

/-- Invert the skip by copying instead of negating `%p19`: the first acquire now polls
parity 1 on the fresh EMPTY barrier. The program decodes; the local trace is wrong. -/
theorem wrongSkip :
    (turn (reuse.set 65 "mov.pred %p6, %p19;") .producer elected first).map Result.events =
      some [.polls 3 (.poll 16 1 10000000), .issued (.arm 0 8192), .issued (.copy 0)] ∧
    (turn reuse .producer elected first).map Result.events = some [.issued (.arm 0 8192), .issued (.copy 0)] := by
  decide +kernel

/-- An instruction *outside* the cursor slice clobbers the phase on the elected copy
path only. The slice still passes; the complete-turn result changes. -/
theorem hiddenClobber :
    let bad := reuse.set 90 "mov.b32 %r36, 0;"
    project bad Profile.reuseP.sites first Profile.reuseP.cursor = some (1,1) ∧
    (turn bad .producer elected first).map (fun t => Profile.reuseP.cursor t.regs) = some (1,0) ∧
    (turn bad .producer {elected with elected := fun _ => false} first).map
      (fun t => Profile.reuseP.cursor t.regs) = some (1,1) := by decide +kernel

#print axioms completedPolls
#print axioms reuseTurn

end Warpdrive.RingFifo.PtxLoop
