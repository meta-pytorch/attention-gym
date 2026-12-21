import Warpdrive.GradeF.LocalTransfer

/-! Loop induction after the checked symbolic one-turn execution. All arithmetic in
LocalTransfer is on PTX bitvectors. Here we justify the natural-number addresses,
phase operands and exact trip count under the ABI bounds. -/
namespace Warpdrive.GradeF.Local
open RingFifo.PtxInt

def count (a : Args) (t : Nat) : Word := 0 - w32 (a.n - t)

def producer (v : Variant) (a : Args) (t : Nat) : Prod :=
  ⟨w32 a.base, 0, w32 (64*t), count a t, w32 (if v = .noFlip then 1 else (t/2+1)%2),
   w32 (t%2), decide (2 ≤ t), true⟩

def consumer (a : Args) (i : Thread) (t : Nat) : Cons :=
  ⟨w32 a.base, w32 (i.val%32), count a t, w32 (t/2%2), w32 (t%2), w64 (a.out + 4*t), true⟩

private theorem countdown (h : Fits a) (ht : t < a.n) : count a t + 1 = count a (t+1) ∧
    (count a t + 1 != 0) = decide (t+1 < a.n) := by
  have hn := h.1
  apply And.intro
  · simp only [count, w32, BitVec.toNat_eq, BitVec.toNat_add, BitVec.toNat_sub, BitVec.toNat_ofNat]
    simp; omega
  · rw [Bool.eq_iff_iff]
    simp only [bne_iff_ne, decide_eq_true_eq, ne_eq, count, w32,
      BitVec.toNat_eq, BitVec.toNat_add, BitVec.toNat_sub, BitVec.toNat_ofNat]
    simp; omega

private theorem idx (t : Nat) : nextIdx (w32 (t%2)) = w32 ((t+1)%2) := by
  rcases show t%2 = 0 ∨ t%2 = 1 by omega with h | h
  · rw [h, show (t+1)%2 = 1 by omega]; rfl
  · rw [h, show (t+1)%2 = 0 by omega]; rfl

private theorem phase (t k : Nat) : nextPhase (w32 (t%2)) (w32 ((t/2+k)%2)) =
    w32 (((t+1)/2+k)%2) := by
  rcases show t%2 = 0 ∨ t%2 = 1 by omega with hi | hi <;>
    rcases show (t/2+k)%2 = 0 ∨ (t/2+k)%2 = 1 by omega with hp | hp
  · rw [hi,hp, show ((t+1)/2+k)%2 = 0 by omega]; rfl
  · rw [hi,hp, show ((t+1)/2+k)%2 = 1 by omega]; rfl
  · rw [hi,hp, show ((t+1)/2+k)%2 = 1 by omega]; rfl
  · rw [hi,hp, show ((t+1)/2+k)%2 = 0 by omega]; rfl

private theorem wrapped (t : Nat) : ((w32 (t%2) == 1) || decide (2 ≤ t)) = decide (2 ≤ t+1) := by
  rw [Bool.eq_iff_iff]; simp [BitVec.toNat_eq, w32]; omega

private theorem pnext (v : Variant) (h : Fits a) (ht : t < a.n) :
    advanceProd v (producer v a t) = producer v a (t+1) := by
  have shift : w32 (64*t) + 64 = w32 (64*(t+1)) := by
    rw [Nat.mul_add, Nat.mul_one]; exact BitVec.ofNat_add_ofNat ..
  simp only [advanceProd, producer, (countdown h ht).1, idx, wrapped, shift]
  by_cases hv : v = .noFlip <;> simp only [hv, ↓reduceIte, phase]

private theorem cnext (i : Thread) (h : Fits a) (ht : t < a.n) :
    advanceCons (consumer a i t) = consumer a i (t+1) := by
  have shift : w64 (a.out + 4*t) + 4 = w64 (a.out + 4*(t+1)) := by
    rw [Nat.mul_add, Nat.mul_one, ← Nat.add_assoc]; exact BitVec.ofNat_add_ofNat ..
  simp only [advanceCons, consumer, (countdown h ht).1, idx, shift]
  rw [show nextPhase (w32 (t%2)) (w32 (t/2%2)) = w32 ((t+1)/2%2) from phase t 0]

theorem addresses (h : Fits a) (t : Nat) :
    let bar := w32 a.base + (w32 (t%2) <<< 3)
    let ptr := w32 a.base + (w32 (t%2) <<< 13)
    bar.toNat = full a t ∧ (bar + 16).toNat = empty a t ∧
    (ptr + 128).toNat = dest a t ∧ (ptr + 2314).toNat = dest a t + 2186 := by
  have hb := h.2.1
  simp only [full, empty, dest, w32, BitVec.toNat_add, BitVec.toNat_shiftLeft, BitVec.toNat_ofNat,
    Nat.shiftLeft_eq]
  simp; omega

private theorem paction (v : Variant) (h : Fits a) (hi : i.val < 32) (ht : t < a.n) :
    wordProd v (i.val % 32 == a.leader.val) (producer v a t) = turn v a i t := by
  have hn := h.1
  obtain ⟨hb,he,hd,_⟩ := addresses h t
  have phaseBits : (w32 (if v = .noFlip then 1 else (t/2+1)%2)).toNat =
      (if v = .noFlip then 1 else (t/2+1)%2) := by
    rw [w32, BitVec.toNat_ofNat, Nat.mod_eq_of_lt]; split <;> omega
  have coord : (w32 (64*t)).toNat = 64*t := by rw [w32, BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by omega)]
  simp only [turn, hi, if_true, produce, wordProd, producer, hb, he, hd, phaseBits, coord, Nat.mod_eq_of_lt hi]
  simp

private theorem caction (v : Variant) (h : Fits a) (hi : 32 ≤ i.val) (ht : t < a.n) :
    wordCons v (consumer a i t) = turn v a i t := by
  obtain ⟨hb,he,_,hl⟩ := addresses h t
  have lane : w32 (i.val%32) = 0 ↔ i.val = 32 := by
    simp [BitVec.toNat_eq, w32]; omega
  have out : (w64 (a.out + 4*t)).toNat = a.out + 4*t := by
    have ho := h.2.2
    rw [w64, BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by omega)]
  have phaseBits : (w32 (t/2%2)).toNat = t/2%2 := by
    rw [w32, BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by omega)]
  simp only [turn, Nat.not_lt.mpr hi, if_false, consume, wordCons, consumer, hb, he, hl,
    phaseBits, out, bne_iff_ne, ne_eq, lane, ite_not]

theorem visAppend (x y : List Action) : visible (x ++ y) = visible x ++ visible y :=
  List.filter_append ..

/-- The backedge predicate, not the fuel, selects the return path. -/
private theorem iterate (a : Args) (i : Thread) (body : List Line) (p : Nat)
    (view : File → α) (inv : Nat → α) (ops : Nat → List Action)
    (step : ∀ t s, t < a.n → view s = inv t →
      project view p (block a i body s none) = ⟨inv (t+1), decide (t+1 < a.n), true, ops t⟩)
    (fuel t : Nat) (s : File) (pos : 0 < fuel) (eq : t + fuel = a.n) (init : view s = inv t) :
    let r := repeatBlock a i body p fuel s
    view r.file = inv a.n ∧ visible r.actions = (List.range' t fuel).flatMap ops := by
  induction fuel generalizing t s with
  | zero => omega
  | succ fuel ih =>
    have facts := step t s (by omega) init
    simp only [project, Tail.mk.injEq] at facts
    obtain ⟨live, again, valid, actions⟩ := facts
    rw [repeatBlock, List.range'_succ, List.flatMap_cons]
    simp only [again, valid, decide_eq_true_eq, if_true, Result.prepend, visAppend, actions,
      show visible [.localStep] = [] from rfl, List.append_nil]
    by_cases ha : t+1 < a.n
    · rw [if_pos ha]
      have rec := ih (t+1) _ (by omega) (by omega) live
      exact ⟨rec.1, congrArg (ops t ++ ·) rec.2⟩
    · rw [if_neg ha]
      have hf : fuel = 0 := by omega
      simp [hf, show t+1 = a.n by omega] at live ⊢
      exact ⟨live, rfl⟩

theorem producerLoop (v : Variant) (h : Fits a) (hi : i.val < 32) (hn : 0 < a.n)
    (s : File) (init : prod s = producer v a 0) :
    let r := repeatBlock a i (parts v).prod 12 a.n s
    prod r.file = producer v a a.n ∧ visible r.actions = (List.range a.n).flatMap (turn v a i) := by
  rw [List.range_eq_range']
  refine iterate a i _ _ prod (producer v a) (turn v a i) ?_ _ 0 _ hn (Nat.zero_add _) init
  intro t u ht hu
  rw [producerStep v a i u (by rw [hu]; rfl), hu, pnext v h ht, paction v h hi ht]
  exact congrArg (fun b => Tail.mk (producer v a (t+1)) b true (turn v a i t)) (countdown h ht).2

theorem consumerLoop (v : Variant) (h : Fits a) (hi : 32 ≤ i.val) (hn : 0 < a.n)
    (s : File) (init : cons s = consumer a i 0) :
    let r := repeatBlock a i (parts v).cons 18 a.n s
    cons r.file = consumer a i a.n ∧ visible r.actions = (List.range a.n).flatMap (turn v a i) := by
  rw [List.range_eq_range']
  refine iterate a i _ _ cons (consumer a i) (turn v a i) ?_ _ 0 _ hn (Nat.zero_add _) init
  intro t u ht hu
  rw [consumerStep v a i u (by rw [hu]; rfl), hu, cnext i h ht, caction v h hi ht]
  exact congrArg (fun b => Tail.mk (consumer a i (t+1)) b true (turn v a i t)) (countdown h ht).2

end Warpdrive.GradeF.Local
