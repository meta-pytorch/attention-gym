import Warpdrive.GradeF.Stamp
import Warpdrive.GradeF.Names

namespace Warpdrive.GradeF

private theorem mem_stampFrom (i : Thread) (c : Action → Nat) (xs : List Action) (x : Node)
    (h : x ∈ stampFrom i c xs) : x.tid = i ∧ x.beat = none ∧ c x.op.key ≤ x.seq := by
  induction xs generalizing c with
  | nil => simp [stampFrom] at h
  | cons op xs ih =>
    simp only [stampFrom, List.mem_cons] at h
    rcases h with rfl | h
    · simp
    obtain ⟨ht, hb, hs⟩ := ih _ h
    exact ⟨ht, hb, Nat.le_trans (by unfold bump; split <;> omega) hs⟩

theorem proper_stamp (f : Thread → List Action) : Proper (stamp f) := by
  constructor
  · intro i
    suffices ∀ xs c, (stampFrom i c xs).Nodup from this (f i) _
    intro xs
    induction xs with
    | nil => simp [stampFrom]
    | cons op xs ih =>
      intro c
      rw [stampFrom, List.nodup_cons]
      refine ⟨fun h => ?_, ih _⟩
      have hs := (mem_stampFrom _ _ _ _ h).2.2
      simp [bump] at hs
      omega
  · intro i x h
    obtain ⟨ht, hb, _⟩ := mem_stampFrom i (fun _ => 0) (f i) x h
    exact ⟨ht, hb⟩

private theorem erase_lane (i : Thread) (xs : List Action) (c d : Action → Nat)
    (h : ∀ k, k ≠ .localStep → c k = d k) :
    (stampFrom i c xs).filter (fun x => decide x.vis) = stampFrom i d (visible xs) := by
  induction xs generalizing c d with
  | nil => rfl
  | cons op xs ih =>
    simp [Node.vis, visible] at ih
    by_cases hl : op = .localStep
    · subst op
      simp [stampFrom, Node.vis, visible, List.filter_cons]
      apply ih
      intro k hk
      simp [bump, Action.key, Ne.symm hk, h k hk]
    · have hk : op.key ≠ .localStep := by cases op <;> simp [Action.key] at *
      simp [stampFrom, Node.vis, visible, List.filter_cons, hl, h _ hk]
      apply ih
      intro k hn
      simp [bump, h k hn]

private def hits (xs : List Action) (k : Action) := xs.countP (fun op => decide (op.key = k))

private theorem stamp_append (i : Thread) (xs ys : List Action) (c : Action → Nat) :
    stampFrom i c (xs ++ ys) = stampFrom i c xs ++ stampFrom i (fun k => c k + hits xs k) ys := by
  induction xs generalizing c with
  | nil => simp [stampFrom, hits]
  | cons op xs ih =>
    simp only [List.cons_append, stampFrom, ih, List.cons.injEq, true_and]
    congr 2
    funext k
    simp [hits, List.countP_cons, bump]
    split <;> omega

private def throughTurns (v : Variant) (a : Args) (i : Thread) (t : Nat) :=
  setup a i ++ (List.range t).flatMap (turn v a i)

private theorem throughTurns_succ (v : Variant) (a : Args) (i : Thread) (t : Nat) :
    throughTurns v a i (t+1) = throughTurns v a i t ++ turn v a i t := by
  simp [throughTurns, List.range_succ, List.append_assoc]

private theorem hits_append (xs ys : List Action) (k : Action) :
    hits (xs ++ ys) k = hits xs k + hits ys k := List.countP_append

private theorem hits_ite (p : Prop) [Decidable p] (xs ys : List Action) (k : Action) :
    hits (if p then xs else ys) k = if p then hits xs k else hits ys k := by split <;> rfl

private theorem hits_cons (op : Action) (xs : List Action) (k : Action) :
    hits (op :: xs) k = hits xs k + if op.key = k then 1 else 0 := by
  simp [hits, List.countP_cons]

private theorem hits_nil (k : Action) : hits [] k = 0 := rfl

private theorem every_turn {v : Variant} {a : Args} {i : Thread} {k : Action} (t : Nat)
    (start : hits (setup a i) k = 0) (step : ∀ s, hits (turn v a i s) k = 1) :
    hits (throughTurns v a i t) k = t := by
  induction t with
  | zero => simpa [throughTurns] using start
  | succ t ih => rw [throughTurns_succ, hits_append, ih, step]

/-- Each barrier is used every other turn. Guarded waits skip the first use of each barrier. -/
private theorem alternating {v : Variant} {a : Args} {i : Thread} {k : Action} (t skip : Nat)
    (start : hits (setup a i) k = 0)
    (step : ∀ s, hits (turn v a i s) k = if s / 2 < skip then 0 else if s % 2 = t % 2 then 1 else 0) :
    hits (throughTurns v a i t) k = t / 2 - skip := by
  suffices ∀ n, hits (throughTurns v a i n) k = (n + 1 - t % 2) / 2 - skip by rw [this]; omega
  intro n
  induction n with
  | zero => simp [throughTurns, start]; omega
  | succ n ih =>
    rw [throughTurns_succ, hits_append, ih, step]
    split
    · omega
    · split <;> omega

attribute [local simp] hits_nil hits_cons hits_append hits_ite Action.key

private theorem full_eq (a : Args) (s t : Nat) : full a s = full a t ↔ s % 2 = t % 2 := by
  unfold full; omega

private theorem empty_eq (a : Args) (s t : Nat) : empty a s = empty a t ↔ s % 2 = t % 2 := by
  simp [empty, full_eq]

private theorem stamp_produce (v : Variant) (a : Args) (i : Thread) (t : Nat) (hi : i.val < 32) :
    stampFrom i (hits (throughTurns v a i t)) (produce v a i t) = turnNodes v a i t := by
  let c := hits (throughTurns v a i t)
  have he (j : Nat) (hj : j = 0 ∨ j = 1) : c (.elect j) = t := by
    apply every_turn
    · simp [setup]
    · intro s; rcases hj with rfl | rfl <;> simp [turn, hi, produce]
  have hw : c (.wait (empty a t) 0) = (if v = .noGuard then t/2 else t/2 - 1) := by
    unfold c
    rw [alternating (v := v) (a := a) (i := i) (k := .wait (empty a t) 0) t
      (if v = .noGuard then 0 else 1)]
    · split <;> simp
    · simp [setup]
    · intro s
      by_cases hv : v = .noGuard
      · simp [turn, hi, produce, hv, empty_eq]
      · simp [turn, hi, produce, hv, empty_eq, show s / 2 < 1 ↔ s < 2 by omega]
  have ha (hl : i.val = a.leader.val) : c (.arm (full a t) 0) = t/2 := by
    apply alternating t 0
    · simp [setup]
    · intro s; simp [turn, hi, produce, hl, full_eq, show a.leader.val < 32 from a.leader.isLt]
  have hc (hl : i.val = a.leader.val) : c (.copy 0 (full a t) 0 0) = t/2 := by
    apply alternating t 0
    · simp [setup]
    · intro s; simp [turn, hi, produce, hl, full_eq, show a.leader.val < 32 from a.leader.isLt]
  change stampFrom i c _ = _
  have lead : i.val = a.leader.val ↔ i = leader a := by rw [Fin.ext_iff]; rfl
  simp only [turnNodes, hi, if_true, produce, lead]
  by_cases hl : i = leader a
  · have h := lead.mpr hl
    by_cases hg : t < 2 ∧ v ≠ .noGuard <;>
      simp [hl, hg, stampFrom, bump, el, arm, cp, pw, he, hw, ha h, hc h]
  · by_cases hg : t < 2 ∧ v ≠ .noGuard <;>
      simp [hl, hg, stampFrom, bump, el, pw, he, hw]

private theorem stamp_consume (v : Variant) (a : Args) (i : Thread) (t : Nat) (hi : ¬ i.val < 32) :
    stampFrom i (hits (throughTurns v a i t)) (consume v a i t) = turnNodes v a i t := by
  let c := hits (throughTurns v a i t)
  have hw : c (.wait (full a t) 0) = t/2 := by
    apply alternating t 0
    · simp [setup]
    · intro s; simp [turn, hi, consume, full_eq]
  have ha : c (.arrive (empty a t) 0) = t/2 := by
    apply alternating t 0
    · simp [setup]
    · intro s; simp [turn, hi, consume, empty_eq]
  have hf (hv : v ≠ .noFence) : c .fence = t := by
    apply every_turn
    · simp [setup]
    · intro s; simp [turn, hi, consume, hv]
  have hl (hr : i.val = 32) : c (.load 0) = t := by
    apply every_turn
    · simp [setup]
    · intro s; simp [turn, hi, consume, hr]
  have hs (hr : i.val = 32) : c (.store 0) = t := by
    apply every_turn
    · simp [setup]
    · intro s; simp [turn, hi, consume, hr]
  change stampFrom i c _ = _
  have read : i.val = 32 ↔ i = readLane := by rw [Fin.ext_iff]; rfl
  simp only [turnNodes, if_neg hi, consume, read]
  by_cases hr : i = readLane
  · have h := read.mpr hr
    by_cases hv : v = .noFence <;> by_cases late : v = .late <;>
      simp [hr, hv, late, stampFrom, bump, cw, ar, ld, st, fx, hw, ha, hl h, hs h, hf]
  · by_cases hv : v = .noFence <;>
      simp [hr, hv, stampFrom, bump, cw, ar, fx, hw, ha, hf]

private theorem stamp_setup (a : Args) (i : Thread) :
    stampFrom i (fun _ => 0) (setup a i) = startNodes a i := by
  by_cases hi : i.val < 2 <;>
    simp [hi, setup, startNodes, stampFrom, bump, sh, fi, ei, pub, join, empty]

private theorem stamp_turns (v : Variant) (a : Args) (i : Thread) (n : Nat) :
    stampFrom i (fun _ => 0) (throughTurns v a i n) =
      startNodes a i ++ (List.range n).flatMap (turnNodes v a i) := by
  induction n with
  | zero => simp [throughTurns, stamp_setup]
  | succ n ih =>
    rw [throughTurns_succ, stamp_append, ih, List.range_succ, List.flatMap_append]
    simp only [Nat.zero_add, List.flatMap_cons, List.flatMap_nil, List.append_nil, List.append_assoc]
    by_cases hi : i.val < 32
    · rw [turn, if_pos hi, stamp_produce v a i n hi]
    · rw [turn, if_neg hi, stamp_consume v a i n hi]

theorem stamp_plan (v : Variant) (a : Args) (f : Thread → List Action)
    (h : ∀ i, visible (f i) = plan v a i) : erase (stamp f) = names v a := by
  funext i
  unfold erase stamp
  rw [erase_lane i (f i) _ (fun _ => 0) (by intros; rfl), h i]
  exact stamp_turns v a i a.n

end Warpdrive.GradeF
