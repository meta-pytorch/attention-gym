import Warpdrive.GradeF.Interpreter
import Warpdrive.GradeF.Binding

namespace Warpdrive.GradeF.Local
open RingFifo.PtxInt

/-- Split at the two backedges, retaining all labels and both dispatch paths. -/
structure Parts where
  dispatch : List Line
  prod : List Line
  choose : List Line
  cons : List Line

def parts (v : Variant) : Parts := match (kernel v).code with
  | [.straight d, .loop p 12, .straight q, .loop c 18, .straight [.label 19]] => ⟨d,p,q,c⟩
  | _ => ⟨[],[],[],[]⟩

theorem layout (v : Variant) : (kernel v).code = [.straight (parts v).dispatch,
    .loop (parts v).prod 12, .straight (parts v).choose, .loop (parts v).cons 18,
    .straight [.label 19]] := by cases v <;> rfl

abbrev w32 := BitVec.ofNat 32
abbrev w64 := BitVec.ofNat 64

structure Prod where
  base : Word
  warp : Word
  y : Word
  count : Word
  phase : Word
  idx : Word
  wrapped : Bool
  valid : Bool

def prod (s : File) : Prod :=
  ⟨s.w.r 1, s.w.r 2, s.w.r 34, s.w.r 35, s.w.r 36, s.w.r 37, s.w.p 19,
    s.rOK 1 && s.rOK 2 && s.rOK 34 && s.rOK 35 && s.rOK 36 && s.rOK 37 && s.pOK 19 && s.kind 1 == .param⟩

structure Cons where
  base : Word
  lane : Word
  count : Word
  phase : Word
  idx : Word
  ptr : BitVec 64
  valid : Bool

def cons (s : File) : Cons :=
  ⟨s.w.r 1, s.w.r 7, s.w.r 38, s.w.r 39, s.w.r 40, s.d 6,
    s.rOK 1 && s.rOK 7 && s.rOK 38 && s.rOK 39 && s.rOK 40 && s.kind 6 == .bits⟩

def nextIdx (i : Word) := if i + 1 == 2 then (0 : Word) else i + 1

def nextPhase (i p : Word) := p ^^^ (if i + 1 == 2 then (1 : Word) else 0)

def wordProd (v : Variant) (leader : Bool) (s : Prod) : List Action :=
  let bar := s.base + (s.idx <<< 3)
  (if !s.wrapped && v != .noGuard then [] else [.wait (bar+16).toNat s.phase.toNat]) ++
  [.elect 0] ++ (if leader then [.arm bar.toNat 8192] else []) ++
  [.elect 1] ++ (if leader then [.copy (s.base + (s.idx <<< 13) + 128).toNat bar.toNat 0 s.y.toNat] else [])

def advanceProd (v : Variant) (s : Prod) : Prod :=
  {s with
    idx := nextIdx s.idx, phase := if v = .noFlip then s.phase else nextPhase s.idx s.phase,
    count := s.count + 1, y := s.y + 64, wrapped := s.idx == 1 || s.wrapped}

def wordCons (v : Variant) (s : Cons) : List Action :=
  let bar := s.base + (s.idx <<< 3)
  let payload : List Action := if s.lane != 0 then [] else
    [.load (s.base + (s.idx <<< 13) + 2314).toNat, .store s.ptr.toNat]
  let release : List Action := (if v = .noFence then [] else [.fence]) ++ [.arrive (bar+16).toNat 1]
  [.wait bar.toNat s.phase.toNat] ++ if v = .late then release ++ payload else payload ++ release

def advanceCons (s : Cons) : Cons :=
  {s with
    idx := nextIdx s.idx, phase := nextPhase s.idx s.phase,
    count := s.count + 1, ptr := s.ptr + 4}

structure Tail (α : Type) where
  live : α
  again : Bool
  valid : Bool
  actions : List Action

def project (view : File → α) (p : Nat) (r : Result) : Tail α :=
  ⟨view r.file, r.file.w.p p, r.file.pOK p, visible r.actions⟩

set_option maxHeartbeats 2000000
set_option maxRecDepth 4000

theorem consumerStep (v : Variant) (a : Args) (i : Thread) (s : File) (h : (cons s).valid = true) :
    project cons 18 (block a i (parts v).cons s none) =
      ⟨advanceCons (cons s), (cons s).count + 1 != 0, true, wordCons v (cons s)⟩ := by
  simp only [cons, Bool.and_eq_true] at h
  obtain ⟨⟨⟨⟨⟨h1,h7⟩,h38⟩,h39⟩,h40⟩,h6⟩ := h
  cases v <;> cases hl : s.w.r 7 != 0 <;>
    simp (config := { decide := true }) only [parts, kernel, block, issue, File.alu, File.word, File.wide,
      File.mark, File.valid, File.addr, set, show ∀ w : Word, w + 0 = w from fun w => BitVec.add_zero w,
      show BitVec.ofNat 32 0 = (0 : Word) from rfl, Regs.write, Regs.writeP, exec, Arg.val, Cmp.eval,
      Effect.actions, Result.prepend,
      project, cons, h1,h7,h38,h39,h40,h6,hl, ↓reduceIte, Bool.and_true, Bool.true_and, wordCons] <;> rfl

theorem producerStep (v : Variant) (a : Args) (i : Thread) (s : File) (h : (prod s).valid = true) :
    project prod 12 (block a i (parts v).prod s none) =
      ⟨advanceProd v (prod s), (prod s).count + 1 != 0, true, wordProd v (i.val % 32 == a.leader.val) (prod s)⟩ := by
  simp only [prod, Bool.and_eq_true] at h
  obtain ⟨⟨⟨⟨⟨⟨⟨h1,h2⟩,h34⟩,h35⟩,h36⟩,h37⟩,hp⟩,hd⟩ := h
  cases v <;> cases hw : s.w.p 19 <;> cases he : i.val % 32 == a.leader.val <;>
    simp (config := { decide := true }) only [parts, kernel, block, issue, File.alu, File.word, File.wide,
      File.mark, File.valid, File.addr, set, show ∀ w : Word, w + 0 = w from fun w => BitVec.add_zero w,
      show BitVec.ofNat 32 0 = (0 : Word) from rfl, Regs.write, Regs.writeP, exec, Arg.val,
      Cmp.eval, Effect.actions, Result.prepend, project, prod, h1,h2,h34,h35,h36,h37,hp,hd,hw,he,
      Bool.not_false, Bool.not_true, ↓reduceIte, Bool.and_true, Bool.true_and, wordProd] <;> rfl

end Warpdrive.GradeF.Local
