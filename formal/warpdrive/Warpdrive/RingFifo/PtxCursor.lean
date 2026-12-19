import Warpdrive.RingFifo.PtxInt
import Warpdrive.RingFifo.Spec
import Lean

/-! Local induction steps for the two cursors. A selection is a list of **one-based**
physical line numbers. No assumptions on the other registers enter the arithmetic proof. -/
namespace Warpdrive.RingFifo.PtxCursor
open PtxInt

open Lean
local elab "fixture_lines% " src:term : term => do
  let e ← Elab.Term.elabTerm src (some (mkConst ``String))
  let .lit (.strVal text) := e.consumeMData | throwError "expected include_str literal"
  return toExpr (text.splitOn "\n")

def reuse := fixture_lines% (include_str ".." / ".." / "fixtures" / "reuse-second.ptx")
def gemm := fixture_lines% (include_str ".." / ".." / "fixtures" / "gemm-default.ptx")

def slice (source : List String) (sites : List Nat) : Option (List String) :=
  sites.mapM fun n => do
    guard (0 < n)
    source[n - 1]?

def program (source : List String) (sites : List Nat) : Option (List Instr) := do
  let lines ← slice source sites
  lines.mapM decode

def joinLines : List String → String
  | [] => "" | [s] => s | s :: t :: ts => s ++ "\n" ++ joinLines (t :: ts)

set_option maxRecDepth 20000 in
set_option maxHeartbeats 2000000 in
theorem reuseText : joinLines reuse = (include_str ".." / ".." / "fixtures" / "reuse-second.ptx") := by decide +kernel

-- Compare long literals without building a nested `DecidableEq` proof per character.
private def sameChars : List Char → List Char → Bool
  | [], [] => true
  | c :: cs, d :: ds => if c == d then sameChars cs ds else false
  | _, _ => false

private theorem sameChars_eq {a b : List Char} (h : sameChars a b = true) : a = b := by
  induction a generalizing b with
  | nil => cases b <;> simp_all [sameChars]
  | cons a as ih =>
    cases b with
    | nil => contradiction
    | cons b bs => by_cases eq : a = b <;> simp_all [sameChars]; exact ih h

set_option maxRecDepth 8000 in
set_option maxHeartbeats 15000000 in
theorem gemmText : joinLines gemm = (include_str ".." / ".." / "fixtures" / "gemm-default.ptx") := by
  apply String.ext; apply sameChars_eq; decide +kernel

set_option maxRecDepth 8000 in
set_option maxHeartbeats 2000000 in
theorem physicalLines : [reuse, gemm].all (fun ls => ls.all (fun l => !l.toList.contains '\n')) = true := by
  decide +kernel

/-- A block comment can span selected lines and hide them; line selection cannot see it.
Require that the source opens none. PTX has no string literals, so any `/*` opens one. -/
def opensComment : List Char → Bool
  | '/' :: '*' :: _ => true
  | _ :: cs => opensComment cs
  | [] => false

set_option maxRecDepth 8000 in
set_option maxHeartbeats 15000000 in
theorem noBlockComments : [reuse, gemm].all (fun ls => ls.all (fun l => !opensComment l.toList)) = true := by
  decide +kernel

/-- Control: commenting out the producer loop (lines 61–106) leaves every selected line
intact but is rejected. -/
example : (reuse.set 60 "/*").all (fun l => !opensComment l.toList) = false := by decide +kernel

inductive Profile where
  | reuseP | reuseC | gemmP | gemmC
  deriving DecidableEq, Repr

def Profile.source : Profile → List String
  | .reuseP | .reuseC => reuse | .gemmP | .gemmC => gemm

def Profile.sites : Profile → List Nat
  | .reuseP => [94,95,99,100,101,102,103,104]
  | .reuseC => [135,136,143,144,145]
  | .gemmP => [2755,2756,2760,2761,2762]
  | .gemmC => [2798,2878,2881,2882,2883]

def Profile.depth : Profile → Nat
  | .reuseP | .reuseC => 2 | .gemmP | .gemmC => 3

def Profile.cursor (k : Profile) (s : Regs) : Word × Word := match k with
  | .reuseP => (s.r 37, s.r 36) | .reuseC => (s.r 40, s.r 39)
  | .gemmP => (s.r 1056, s.r 1055) | .gemmC => (s.r 1059, s.r 1058)

def project (src : List String) (sites : List Nat) (s : Regs) (f : Regs → α) : Option α :=
  (program src sites).map (fun code => f (run s code))

private def next (d : Nat) (v : Word × Word) : Word × Word :=
  let i := v.1 + 1
  let wrap := i == BitVec.ofNat 32 d
  (if wrap then 0 else i, v.2 ^^^ (if wrap then 1 else 0))

set_option maxRecDepth 10000 in
set_option maxHeartbeats 1000000 in
private theorem cursorBits (k : Profile) (s : Regs) :
    project k.source k.sites s k.cursor = some (next k.depth (k.cursor s)) := by
  cases k <;> rfl

def nats (v : Word × Word) : Nat × Nat := (v.1.toNat, v.2.toNat)

private theorem bitCases (p : Word) (hp : p.toNat < 2) : p = 0 ∨ p = 1 := by
  simp only [BitVec.toNat_eq]; change p.toNat = 0 ∨ p.toNat = 1; omega

private theorem nextNat {d : Nat} {i p : Word} (hd : d < 2^32) (hi : i.toNat < d) (hp : p.toNat < 2) :
    nats (next d (i,p)) = advance d i.toNat p.toNat := by
  have inc : (i + 1).toNat = i.toNat + 1 := by
    rw [BitVec.toNat_add, Nat.mod_eq_of_lt (by change i.toNat + 1 < 2^32; omega)]; rfl
  have eq : (i + 1 = BitVec.ofNat 32 d) ↔ i.toNat + 1 = d := by
    rw [BitVec.toNat_eq, inc, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hd]
  by_cases h : i.toNat + 1 = d
  · have wrap := eq.mpr h
    rcases bitCases p hp with rfl | rfl <;>
      simp only [advance, next, nats, beq_iff_eq, h, wrap, if_true] <;> rfl
  · have no := mt eq.mp h
    simp only [next, nats, advance, beq_iff_eq, no, h, if_false, inc]
    simp

/-- For every register file in range, executing the decoded sites advances the two
cursor words exactly once. No concrete trip count or simulation bound. -/
theorem cursorAdvance (k : Profile) (s : Regs) (hi : (k.cursor s).1.toNat < k.depth)
    (hp : (k.cursor s).2.toNat < 2) :
    (project k.source k.sites s k.cursor).map nats =
      some (advance k.depth (k.cursor s).1.toNat (k.cursor s).2.toNat) := by
  rw [cursorBits]; exact congrArg some (nextNat (by cases k <;> decide) hi hp)

/-- The producer's loop-carried predicate agrees with `Step.acquire` at the next turn. -/
theorem reuseWrapped (s : Regs) (hi : (s.r 37).toNat < 2) :
    project reuse Profile.reuseP.sites s (fun t => t.p 19) =
      some (s.p 19 || decide ((s.r 37).toNat + 1 = 2)) := by
  change some ((s.r 37 == 1) || s.p 19) = _
  rcases bitCases _ hi with h | h <;> simp [h]

/-- The executed initialization slices establish the two different starting phases. -/
theorem reuseStarts (s : Regs) :
    project reuse [58,59,60] s (fun t => (Profile.reuseP.cursor t, t.p 19)) = some ((0,1), false) ∧
    project reuse [112,114] s Profile.reuseC.cursor = some (0,0) := by constructor <;> rfl

/-- Both edits decode and execute, but at a legal wrapping input neither implements `advance`. -/
theorem wrongAtWrap :
    let s : Regs := ⟨fun _ => 1, fun _ => false⟩
    let after (src : List String) := (project src Profile.reuseP.sites s Profile.reuseP.cursor).map nats
    after (reuse.set 99 "mov.b32 %r36, %r36;") = some (0,1) ∧
    after (reuse.set 94 "setp.eq.b32 %p11, %r25, 3;") = some (2,1) ∧
    advance 2 1 1 = (0,0) := by decide +kernel

#print axioms cursorAdvance
#print axioms reuseWrapped

end Warpdrive.RingFifo.PtxCursor
