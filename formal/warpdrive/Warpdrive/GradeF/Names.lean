import Warpdrive.GradeF.Code
import Warpdrive.GradeF.Plan
namespace Warpdrive.GradeF

def leader (a : Args) : Thread := ⟨a.leader.val, by omega⟩
def readLane : Thread := 32

def sh (i : Thread) (k : Nat) : Node := ⟨i, .shuffle k, 0, none⟩
def fi (a : Args) (i : Thread) : Node := ⟨i, .init (full a i.val) 1, 0, none⟩
def ei (a : Args) (i : Thread) : Node := ⟨i, .init (empty a i.val) 32, 0, none⟩
def pub (i : Thread) : Node := ⟨i, .initFence, 0, none⟩
def join (i : Thread) : Node := ⟨i, .sync, 0, none⟩
def pw (v : Variant) (a : Args) (i : Thread) (t : Nat) : Node :=
  ⟨i, .wait (empty a t) (if v = .noFlip then 1 else (t / 2 + 1) % 2),
    if v = .noGuard then t / 2 else t / 2 - 1, none⟩
def el (i : Thread) (t k : Nat) : Node := ⟨i, .elect k, t, none⟩
def arm (a : Args) (t : Nat) : Node := ⟨leader a, .arm (full a t) 8192, t/2, none⟩
def cp (a : Args) (t : Nat) (b : Option (Fin 4096) := none) : Node :=
  ⟨leader a, .copy (dest a t) (full a t) 0 (64*t), t/2, b⟩
def cw (a : Args) (i : Thread) (t : Nat) : Node := ⟨i, .wait (full a t) (t/2%2), t/2, none⟩
def ld (a : Args) (t : Nat) : Node := ⟨readLane, .load (dest a t + 2186), t, none⟩
def st (a : Args) (t : Nat) : Node := ⟨readLane, .store (a.out + 4*t), t, none⟩
def fx (i : Thread) (t : Nat) : Node := ⟨i, .fence, t, none⟩
def ar (a : Args) (i : Thread) (t : Nat) : Node := ⟨i, .arrive (empty a t) 1, t/2, none⟩

def startNodes (a : Args) (i : Thread) :=
  [sh i 0, sh i 1, sh i 2] ++ (if i.val < 2 then [fi a i, ei a i] else []) ++ [pub i, join i]

def turnNodes (v : Variant) (a : Args) (i : Thread) (t : Nat) :=
  if i.val < 32 then
    (if t < 2 ∧ v ≠ .noGuard then [] else [pw v a i t]) ++
    [el i t 0] ++ (if i = leader a then [arm a t] else []) ++
    [el i t 1] ++ (if i = leader a then [cp a t] else [])
  else
    let payload := if i = readLane then [ld a t, st a t] else []
    let release := (if v = .noFence then [] else [fx i t]) ++ [ar a i t]
    [cw a i t] ++ if v = .late then release ++ payload else payload ++ release

def names (v : Variant) (a : Args) : Book := fun i =>
  startNodes a i ++ (List.range a.n).flatMap (turnNodes v a i)

end Warpdrive.GradeF
