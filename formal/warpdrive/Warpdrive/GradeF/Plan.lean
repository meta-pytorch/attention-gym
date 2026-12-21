import Warpdrive.GradeF.Action

namespace Warpdrive.GradeF

inductive Variant where
  | good | late | noFence | noGuard | noFlip
  deriving DecidableEq, Repr

def setup (a : Args) (i : Thread) : List Action :=
  [.shuffle 0, .shuffle 1, .shuffle 2] ++
  (if i.val < 2 then [.init (full a i.val) 1, .init (empty a i.val) 32] else []) ++
  [.initFence, .sync]

def produce (v : Variant) (a : Args) (i : Thread) (t : Nat) : List Action :=
  (if t < 2 ∧ v ≠ .noGuard then [] else
    [.wait (empty a t) (if v = .noFlip then 1 else (t / 2 + 1) % 2)]) ++
  [.elect 0] ++ (if i.val = a.leader.val then [.arm (full a t) 8192] else []) ++
  [.elect 1] ++ (if i.val = a.leader.val then [.copy (dest a t) (full a t) 0 (64*t)] else [])

def consume (v : Variant) (a : Args) (i : Thread) (t : Nat) : List Action :=
  let payload : List Action := if i.val = 32 then [.load (dest a t + 2186), .store (a.out + 4*t)] else []
  let release : List Action := (if v = .noFence then [] else [.fence]) ++ [.arrive (empty a t) 1]
  [.wait (full a t) (t / 2 % 2)] ++ if v = .late then release ++ payload else payload ++ release

def turn (v : Variant) (a : Args) (i : Thread) (t : Nat) : List Action :=
  if i.val < 32 then produce v a i t else consume v a i t

def plan (v : Variant) (a : Args) (i : Thread) :=
  setup a i ++ (List.range a.n).flatMap (turn v a i)

end Warpdrive.GradeF
