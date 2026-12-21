import Warpdrive.GradeF.Code

/-! The single-CTA fragment has two fixed-participation barrier modes. Each lane
numbers its uses independently per *physical word*; the checks below reject a
signal outside its phase or a wait outside its two-phase window. -/
namespace Warpdrive.GradeF

abbrev Done := Node → Prop

def Init (d : Done) (b n : Nat) := ∃ i, d ⟨i, .init b n, 0, none⟩

def Transfer (d : Done) (b q : Nat) :=
  ∃ i dst x y, d ⟨i, .arm b 8192, q, none⟩ ∧
    ∀ k : Fin 4096, d ⟨i, .copy dst b x y, q, some k⟩

def Joined (d : Done) (b q : Nat) :=
  ∃ w : Fin 2, ∀ i : Thread, i.val / 32 = w.val → d ⟨i, .arrive b 1, q, none⟩

/-- Each BF16 beat discharges two bytes. Completion requires the entire set, not
just the issue, and the arm counts as the one required arrive-on. -/
def Complete (d : Done) (b q : Nat) :=
  (Init d b 1 ∧ Transfer d b q) ∨ (Init d b 32 ∧ Joined d b q)

def Ready (d : Done) (x : Node) := match x.op with
  | .wait b p => p = x.seq % 2 ∧ Complete d b x.seq
  | _ => True

def machine (b : Book) := GraphOf b Ready

def Observed (d : Done) (b q : Nat) := ∃ i, d ⟨i, .wait b (q % 2), q, none⟩

def Window (d : Done) (b q p : Nat) :=
  p = q % 2 ∧ (q = 0 ∨ Complete d b (q-1)) ∧ ¬ Complete d b (q+1)

def CanSignal (d : Done) (b q : Nat) :=
  (q = 0 ∨ Observed d b (q-1)) ∧ ¬ Complete d b q

def time (tr : Trace) (x : Node) : Nat := tr.idxOf (.done x)
def past (tr : Trace) (i : Nat) (x : Node) := retired tr x ∧ time tr x < i

def Event.node : Event → Node
  | .done x | .timeout x => x

/-- Operational restrictions and errors for one attempt, including unsuccessful
polls. The profile uses a dedicated aligned 32-byte barrier arena. -/
def Valid (l : Launch) (d : Done) (x : Node) : Prop := match x.op with
  | .localStep | .shuffle _ | .elect _ | .sync | .initFence | .fence => True
  | .fault => False
  | .init b n => l.base ≤ b ∧ b + 8 ≤ l.base + 32 ∧ b % 8 = 0 ∧
      (n = 1 ∨ n = 32) ∧ ¬ ∃ m, Init d b m
  | .wait b p => (∃ n, Init d b n) ∧ Window d b x.seq p
  | .arm b n => Init d b 1 ∧ n = 8192 ∧ CanSignal d b x.seq ∧
      ¬ ∃ i, d ⟨i, .arm b n, x.seq, none⟩
  | .copy dst b u y => d ⟨x.tid, .arm b 8192, x.seq, none⟩ ∧
      l.base + 32 ≤ dst ∧ dst + 8192 ≤ l.base + 16512 ∧ dst % 128 = 0 ∧
      u = 0 ∧ y % 64 = 0 ∧ y + 64 ≤ 64*l.n ∧
      (x.beat = none → ¬ ∃ a c e, d ⟨x.tid, .copy a b c e, x.seq, none⟩)
  | .load a => l.base + 32 ≤ a ∧ a + 2 ≤ l.base + 16512 ∧ a % 2 = 0
  | .store a => l.out ≤ a ∧ a + 4 ≤ l.out + 4*l.n ∧ a % 4 = 0
  | .arrive b n => Init d b 32 ∧ n = 1 ∧ CanSignal d b x.seq ∧
      ∀ i : Thread, d ⟨i, .arrive b 1, x.seq, none⟩ → i.val / 32 = x.tid.val / 32

end Warpdrive.GradeF
