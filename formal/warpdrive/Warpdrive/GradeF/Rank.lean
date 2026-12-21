import Warpdrive.GradeF.Names
namespace Warpdrive.GradeF

inductive Named (v : Variant) (a : Args) : Node → Prop where
  | sh (i : Thread) (k : Nat) : k < 3 → Named v a (GradeF.sh i k)
  | fi (i : Thread) : i.val < 2 → Named v a (GradeF.fi a i)
  | ei (i : Thread) : i.val < 2 → Named v a (GradeF.ei a i)
  | pub (i : Thread) : Named v a (GradeF.pub i)
  | join (i : Thread) : Named v a (GradeF.join i)
  | pw (i : Thread) (t : Nat) : i.val < 32 → t < a.n → (2 ≤ t ∨ v = .noGuard) → Named v a (GradeF.pw v a i t)
  | el (i : Thread) (t k : Nat) : i.val < 32 → t < a.n → k < 2 → Named v a (GradeF.el i t k)
  | arm (t : Nat) : t < a.n → Named v a (GradeF.arm a t)
  | cp (t : Nat) (b : Option (Fin 4096)) : t < a.n → Named v a (GradeF.cp a t b)
  | cw (i : Thread) (t : Nat) : 32 ≤ i.val → t < a.n → Named v a (GradeF.cw a i t)
  | ld (t : Nat) : t < a.n → Named v a (GradeF.ld a t)
  | st (t : Nat) : t < a.n → Named v a (GradeF.st a t)
  | fx (i : Thread) (t : Nat) : 32 ≤ i.val → t < a.n → v ≠ .noFence → Named v a (GradeF.fx i t)
  | ar (i : Thread) (t : Nat) : 32 ≤ i.val → t < a.n → Named v a (GradeF.ar a i t)

def prodRank (t : Nat) := 8 + 16 * t
def consRank (v : Variant) (a : Args) (t : Nat) :=
  prodRank t + if v = .noGuard ∨ v = .noFlip then 16*a.n else 0

def tick (v : Variant) (a : Args) (x : Node) : Nat :=
  let idx := fun b => 2*x.seq + ((b - a.base)/8)%2
  match x.op with
  | .shuffle k => k
  | .init _ c => if c = 1 then 3 else 4
  | .initFence => 5
  | .sync => 6
  | .wait b _ => if x.tid.val < 32 then prodRank (idx b + if v = .noGuard then 0 else 2)
                 else consRank v a (idx b) + 6
  | .elect k => prodRank x.seq + 1 + 2*k
  | .arm b _ => prodRank (idx b) + 2
  | .copy _ b _ _ => prodRank (idx b) + if x.beat = none then 4 else 5
  | .load _ => consRank v a x.seq + 9
  | .store _ => consRank v a x.seq + 10
  | .fence => consRank v a x.seq + if v = .late then 7 else 11
  | .arrive b _ => consRank v a (idx b) + if v = .late then 8 else 12
  | _ => 0

variable {v : Variant} {a : Args} {i : Thread} {t k : Nat} {b : Option (Fin 4096)}
@[simp] theorem tick_sh : tick v a (sh i k) = k := rfl
@[simp] theorem tick_fi : tick v a (fi a i) = 3 := rfl
@[simp] theorem tick_ei : tick v a (ei a i) = 4 := rfl
@[simp] theorem tick_pub : tick v a (pub i) = 5 := rfl
@[simp] theorem tick_join : tick v a (join i) = 6 := rfl
@[simp] theorem tick_pw (hi : i.val < 32) (ht : 2 ≤ t ∨ v = .noGuard) :
    tick v a (pw v a i t) = prodRank t := by
  simp only [tick, pw, hi, if_true, empty, full]
  congr 1
  by_cases h : v = .noGuard <;> simp [h] at * <;> omega
@[simp] theorem tick_el : tick v a (el i t k) = prodRank t + 1 + 2*k := rfl
@[simp] theorem tick_arm : tick v a (arm a t) = prodRank t + 2 := by
  simp only [tick, arm, full, prodRank]; omega
@[simp] theorem tick_cp : tick v a (cp a t b) = prodRank t + if b = none then 4 else 5 := by
  simp only [tick, cp, full, prodRank]; omega
@[simp] theorem tick_cw (hi : 32 ≤ i.val) : tick v a (cw a i t) = consRank v a t + 6 := by
  simp only [tick, cw, Nat.not_lt.mpr hi, if_false, full, consRank, prodRank]; omega
@[simp] theorem tick_ld : tick v a (ld a t) = consRank v a t + 9 := rfl
@[simp] theorem tick_st : tick v a (st a t) = consRank v a t + 10 := rfl
@[simp] theorem tick_fx : tick v a (fx i t) = consRank v a t + if v = .late then 7 else 11 := rfl
@[simp] theorem tick_ar : tick v a (ar a i t) = consRank v a t + if v = .late then 8 else 12 := by
  simp only [tick, ar, empty, full, consRank, prodRank]; omega

end Warpdrive.GradeF
