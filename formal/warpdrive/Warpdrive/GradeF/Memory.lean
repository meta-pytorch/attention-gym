import Warpdrive.GradeF.Barrier

namespace Warpdrive.GradeF

inductive Cell where
  | shared (byte : Nat)
  | global (byte : Nat)
  deriving DecidableEq, Repr

def span (addr len byte : Nat) := addr ≤ byte ∧ byte < addr + len

def barrierAddr : Action → Option Nat
  | .init b _ | .wait b _ | .arrive b _ | .arm b _ | .copy _ b _ _ => some b
  | _ => none

def word (x : Node) (c : Cell) :=
  ∃ b j, barrierAddr x.op = some b ∧ c = .shared j ∧ span b 8 j

def atomic (x : Node) := match x.op with
  | .wait .. | .arrive .. | .arm .. => True
  | .copy .. => x.beat ≠ none
  | _ => False

def initializes (x : Node) := ∃ b n, x.op = .init b n

def beatAt (x : Node) (addr : Nat) :=
  ∃ dst b u y k, x.op = .copy dst b u y ∧ x.beat = some k ∧ addr = dst + 2*k.val

def reads (inputBase : Nat) (e : Event) (c : Cell) : Prop :=
  let x := e.node
  (atomic x ∧ word x c) ∨
  (∃ addr j, x.op = .load addr ∧ c = .shared j ∧ span addr 2 j) ∨
  (∃ dst b u y k j, x.op = .copy dst b u y ∧ x.beat = some k ∧ c = .global j ∧
    span (inputBase + 2*(64*y + u + k.val)) 2 j)

def writes (e : Event) (c : Cell) : Prop :=
  let x := e.node
  ((initializes x ∨ (atomic x ∧ ¬ ∃ b p, x.op = .wait b p)) ∧ word x c) ∨
  (∃ addr j, beatAt x addr ∧ c = .shared j ∧ span addr 2 j) ∨
  (∃ addr j, x.op = .store addr ∧ c = .global j ∧ span addr 4 j)

def PO (tr : Trace) (x y : Node) :=
  x.tid = y.tid ∧ x.beat = none ∧ y.beat = none ∧ retired tr x ∧ retired tr y ∧ time tr x < time tr y

def Pairs (x y : Node) := ∃ b p, barrierAddr x.op = some b ∧ y.op = .wait b p ∧ x.seq = y.seq

def Bridge (tr : Trace) (rel issue : Node) :=
  (∃ b n, rel.op = .arrive b n) ∧ ∃ acq, Pairs rel acq ∧ PO tr acq issue

/-- X1a: the reading lane itself must execute a covering proxy fence. X1b:
completion observed by a true wait includes the implicit async-to-generic fence.
X2: async operations enter only at endpoints, never as transitive PO edges. -/
inductive Ordered (tr : Trace) (i j : Nat) (x y : Node) : Prop where
  | generic : x.beat = none → y.beat = none → x.tid = y.tid → i < j → Ordered tr i j x y
  | init (f s t : Node) : initializes x → f.op = .initFence → s.op = .sync → t.op = .sync →
      PO tr x f → PO tr f s → s.seq = t.seq → retired tr t → t.tid = y.tid → time tr t < j →
      (y.beat ≠ none → PO tr t y.issue) → Ordered tr i j x y
  | forward (acq : Node) : x.beat ≠ none → y.beat = none → Pairs x acq → PO tr acq y → Ordered tr i j x y
  | reverse (f rel : Node) : y.beat ≠ none → f.op = .fence → PO tr x f → PO tr f rel →
      Bridge tr rel y.issue → Ordered tr i j x y
  | async (acq rel : Node) : x.beat ≠ none → y.beat ≠ none → Pairs x acq → PO tr acq rel →
      Bridge tr rel y.issue → Ordered tr i j x y

def OnTrace (P : Node → Node → Prop) (tr : Trace) (i j : Nat) :=
  ∃ e f, tr[i]? = some e ∧ tr[j]? = some f ∧ P e.node f.node

def orders (tr : Trace) (i j : Nat) := OnTrace (Ordered tr i j) tr i j

/-- An engine beat also contributes to a barrier word. Atomicity of the
contribution cannot excuse a race on the payload of that same pair of events. -/
def sharedPayload (x y : Node) :=
  ∃ p q j, beatAt x p ∧ beatAt y q ∧ span p 2 j ∧ span q 2 j

def Exempt (x y : Node) :=
  (atomic x ∧ atomic y ∧ barrierAddr x.op = barrierAddr y.op ∧ ¬ sharedPayload x y) ∨
  (x.beat = none ∧ y.beat = none ∧ x.tid = y.tid ∧ x.op = y.op)

def exempt (tr : Trace) (i j : Nat) := OnTrace Exempt tr i j

def isF32NaN (v : BitVec 32) : Prop :=
  (v &&& 0x7f800000) = 0x7f800000 ∧ (v &&& 0x007fffff) ≠ 0

/-- PTX §9.7.10.24: a NaN input yields an unspecified NaN. -/
def cvt (x : BitVec 16) (v : BitVec 32) : Prop :=
  if (x &&& 0x7fff) > 0x7f80 then isF32NaN v else v = x.zeroExtend 32 <<< 16

/-- Which write is last in a given prefix? Race freedom is proved *separately*;
linearizing an unordered write in the value semantics never orders it for V2. -/
def Last (tr : Trace) (P : Node → Prop) (bound : Nat) (x : Node) :=
  P x ∧ past tr bound x ∧ ∀ y, P y → past tr bound y → time tr y ≤ time tr x

abbrev Observation := Nat → BitVec 32 → Prop

def observe (s : State) : Observation := fun addr value =>
  ∃ store load beat r dst b u y k,
    Last s.tr (fun z => z.op = .store addr) s.tr.length store ∧
    Last s.tr (fun z => z.tid = store.tid ∧ ∃ p, z.op = .load p) (time s.tr store) load ∧
    load.op = .load r ∧ Last s.tr (fun z => beatAt z r) (time s.tr load) beat ∧
    beat.op = .copy dst b u y ∧ beat.beat = some k ∧
    cvt (s.launch.tile (y/64) (u + k.val)) value

end Warpdrive.GradeF
