import Warpdrive.Phase.Proof

/-! Projections of the two repaired words in `6542a1ec`. Each cg lane is a distinct
participant. External handoff pairs are independent copies, not a lockstep assumption:
the same real send (receive) supplies all of its projected send (receive) events.
Only dependencies needed by this word survive projection. -/
namespace Warpdrive.Phase

structure Item where
  chunks : Nat
  /-- Static `use_dstate_in`, not the per-item `seed`. Mixed lists overapproximate a CTA. -/
  seeded : Bool
  deriving Repr

/-- cg2 writes the seed, if any, then the nonfinal updates. cg0 releases precisely
for `rev + dstate_in0 ≥ 1`. Empty items neither pay nor reset a cursor. -/
def writes (x : Item) := (if x.seeded && x.chunks > 0 then 1 else 0) + (x.chunks - 1)
def releases (x : Item) := x.chunks - (if x.seeded then 0 else 1)

/-- cg1 consumes the first scale outside the seed guard, and capture consumes the rest. -/
def scaleWaits (x : Item) := (if x.chunks > 0 then 1 else 0) + (x.chunks - 1)

theorem gdn_balance (xs : List Item) : (xs.map writes).sum = (xs.map releases).sum := by
  suffices writes = releases by rw [this]
  funext x
  unfold writes releases
  cases hs : x.seeded <;> simp <;> split <;> omega

theorem kda_balance (xs : List Item) : (xs.map scaleWaits).sum = (xs.map Item.chunks).sum := by
  suffices scaleWaits = Item.chunks by rw [this]
  funext x
  unfold scaleWaits
  split <;> omega

/-- Run the item-local sites with a carried base; a zero trip leaves the base unchanged. -/
def stream (advance : Item → Nat) (sites : Nat → Item → List Nat) : Nat → List Item → List Nat
  | _, [] => []
  | base, x :: xs => sites base x ++ stream advance sites (base + advance x) xs

private theorem dense {advance sites} (localSites : ∀ b x, sites b x = List.range' b (advance x))
    (xs : List Item) (b : Nat) :
    stream advance sites b xs = List.range' b (xs.map advance).sum := by
  induction xs generalizing b with
  | nil => simp [stream]
  | cons x xs ih => simp [stream, localSites, ih]

def gdnSites (base : Nat) (x : Item) :=
  if x.seeded && x.chunks > 0 then base :: List.range' (base + 1) (x.chunks - 1)
  else List.range' base (x.chunks - 1)

def kdaSites (base : Nat) (x : Item) :=
  if x.chunks > 0 then base :: List.range' (base + 1) (x.chunks - 1) else []

theorem gdn_stream (xs : List Item) :
    stream writes gdnSites 0 xs = List.range (xs.map releases).sum := by
  rw [← gdn_balance, List.range_eq_range']
  apply dense
  intro b x
  simp only [gdnSites, writes]
  split <;> simp [Nat.add_comm 1, List.range'_succ]

theorem kda_stream (xs : List Item) :
    stream Item.chunks kdaSites 0 xs = List.range (xs.map Item.chunks).sum := by
  rw [List.range_eq_range']
  apply dense
  intro b x
  cases h : x.chunks <;> simp [kdaSites, h, List.range'_succ]

/-- Pair IDs index the *projected* word's generation. For SCALE stage `j` the NBDY
instance at `g` is chunk `j+2*g`, and decay EMPTY is stage `j`, generation `g`. -/
private def pairs (channel turns senders receivers : Nat) : List Hop :=
  (List.range turns).flatMap fun g => (List.range senders).flatMap fun w =>
    (List.range receivers).map fun i => ⟨channel, g, w, i⟩

@[simp] private theorem mem_pairs {c n l r : Nat} {h : Hop} :
    h ∈ pairs c n l r ↔ h.channel = c ∧ h.generation < n ∧ h.sender < l ∧ h.receiver < r := by
  cases h
  simp [pairs, eq_comm, and_assoc, and_left_comm, and_comm]

/-- Discharge the local and external edges separately so that neither proof can add a
queried lap edge. All physical participants in these two projections are in one CTA. -/
private structure Ordered (p : Plan) (rank : Node → Nat) : Prop where
  localCTA : ∀ n, (p.owner n).cta = 0
  prior : ∀ a b, p.live b → a ∈ p.prior b →
    p.live a ∧ p.owner a = p.owner b ∧ rank a < rank b
  transfer : ∀ h, h ∈ p.hops → rank (.send h) < rank (.receive h)
  join : ∀ g i w, rank (.issue g i) < rank (.pass g w)

private theorem Ordered.scope {p rank} (o : Ordered p rank) : ScopeCompatible p where
  localOrder := fun _ _ live mem => (o.prior _ _ live mem).2.1
  handoff := fun _ _ => .inl (by rw [o.localCTA, o.localCTA])

private theorem Ordered.direct {p rank} (o : Ordered p rank) (a b : Node)
    (live : p.live b) (m : a ∈ p.needs b) : p.live a ∧ rank a < rank b := by
  have localEdge (mem : a ∈ p.prior b) := (o.prior a b live mem).imp_right And.right
  cases b with
  | receive h =>
    rcases List.mem_cons.mp m with rfl | prev
    · exact ⟨live, o.transfer _ live⟩
    · exact localEdge prev
  | _ => exact localEdge m

private theorem Ordered.dag {p rank} (o : Ordered p rank) :
    ∃ f : Node → Nat, ∀ a b, p.live b → Edge p a b → f a < f b := by
  refine ⟨rank, ?_⟩
  intro a b live edge
  cases edge with
  | direct m => exact (o.direct _ _ live m).2
  | join _ => exact o.join _ _ _

/-- Open the projection to externally reported successful waits. Unlike `Step.receive`,
`external` does not require the matching send. `reports s h` names a possible external
success at cut `s`, projected once per contributing lane. Both plans have no local
predecessors on these copies. Ordinary steps retain the closed model's guards. -/
inductive OpenRun (p : Plan) (isa : IsaLaws) (reports : State → Hop → Prop) : State → Prop where
  | init : OpenRun p isa reports {}
  | step {s t} : OpenRun p isa reports s → Step p isa s t → OpenRun p isa reports t
  | external {s h} : OpenRun p isa reports s → h ∈ p.hops → Node.receive h ∉ s.done →
      p.prior (.receive h) = [] → reports s h → OpenRun p isa reports (s.mark (.receive h))

/-- Prefix obligation on the reporting system, not a consequence of the plan DAG. -/
def Matched (p : Plan) (isa : IsaLaws) (reports : State → Hop → Prop) (channel : Nat) : Prop :=
  ∀ s h, OpenRun p isa reports s → h ∈ p.hops → h.channel = channel → reports s h →
    Node.send h ∈ s.done

private theorem OpenRun.close {p isa reports s} (run : OpenRun p isa reports s)
    (matched : ∀ h ∈ p.hops, Matched p isa reports h.channel) : Reachable p isa s := by
  induction run with
  | init => exact .init
  | step _ st ih => exact ih.step st
  | external run live new prior report ih =>
    apply ih.step (.receive ⟨live, new, ?_⟩)
    intro a need _
    simp [Plan.needs, prior] at need
    subst a
    exact matched _ live _ _ run live rfl report

namespace Gdn

/-- `state_dot_done` (EMPTY). k=0 waits fresh. cg2's k-th write pays
`dstate_smem_full` to every waiting cg0 lane before cg0 releases k. -/
def empty (n width : Nat) : Plan where
  depth := 1
  stage := 0
  phases := n
  payers := width
  waiters g := if g+1 < n then width else 0
  -- `RawSignals` starts at one and flips after the seed/first write and every later wait.
  operand g _ := 1 - (g+1) % 2
  bootstrap := if 0 < n then width else 0
  terminal g := g + 1 = n
  hops := pairs 0 n width width
  owner a := ⟨0, match a with
    | .issue _ i => i
    | .pass _ w | .fresh w => 256 + w
    | .send h => 256 + h.sender
    | .receive h => h.receiver⟩
  prior
    | .issue g i => (List.range width).map fun w => .receive ⟨0,g,w,i⟩
    | .send h => [if h.generation = 0 then .fresh h.sender else .pass (h.generation-1) h.sender]
    | .pass 0 w => [.fresh w]
    | .pass (g+1) w => [.pass g w]
    | _ => []

private def rank : Node → Nat
  | .fresh _ => 0
  | .send h => 4*h.generation + 1
  | .receive h => 4*h.generation + 2
  | .issue g _ => 4*g + 3
  | .pass g _ => 4*g + 4

private theorem ordered (n width : Nat) : Ordered (empty n width) rank where
  localCTA := fun _ => rfl
  transfer := by intros; simp [rank]
  join := by intros; simp [rank]
  prior := by
    intro a b live m
    cases b with
    | fresh | receive => simp [empty] at m
    | issue g i =>
      simp [empty] at m
      obtain ⟨w, hw, rfl⟩ := m
      simp [Plan.live, empty, rank] at live ⊢
      exact ⟨live.1, hw, live.2⟩
    | send h =>
      simp [Plan.live, empty] at live m
      subst a
      by_cases eq : h.generation = 0 <;> simp [Plan.live, empty, rank, eq] <;>
        split <;> omega
    | pass g w =>
      cases g <;> simp [Plan.live, empty] at m live <;> subst a <;>
        simp [Plan.live, empty, rank] <;> split <;> split at live <;> omega

private theorem viaFull {n width g w i : Nat} (hw : w < width) :
    Path (empty n width) (if g = 0 then .fresh w else .pass (g-1) w) (.issue g i) := by
  let h : Hop := ⟨0,g,w,i⟩
  have a : Edge (empty n width) (if g = 0 then .fresh w else .pass (g-1) w) (.send h) :=
    .direct (List.mem_cons_self ..)
  have b : Edge (empty n width) (.send h) (.receive h) := .direct (List.mem_cons_self ..)
  exact .more (.more (.one a) b) (.direct (List.mem_map.mpr ⟨w, List.mem_range.mpr hw, rfl⟩))

theorem witness (n width : Nat) (pos : 0 < width) : PlanWitness (empty n width) where
  positive := pos
  inputs := fun a b live m => ((ordered n width).direct a b live m).1
  dag := (ordered n width).dag
  parity := by intros; simp [empty]; omega
  balance := by
    intro g valid
    simp [empty] at valid ⊢
    split <;> omega
  suffix := fun _ _ last => last
  lap := by
    intro g i live
    have lt : g+1 < n := live.1
    simp only [empty, if_pos lt]
    exact ⟨pos, fun w hw => viaFull (g := g+1) (i := i) (n := n) hw⟩
  lower := by
    intro g w live
    have prev : w < (empty n width).waiters g := by
      simp [Plan.live, empty] at live ⊢
      split <;> split at live <;> omega
    exact ⟨w, prev, .pass g w, List.mem_cons_self .., .inl rfl⟩
  first := by
    intro w hw i _
    have bound : w < width := by simp [empty] at hw; split at hw <;> omega
    exact viaFull (g := 0) (i := i) (n := n) bound

/-- One CTA lifetime, including any zero-length items between live items. -/
def plan (xs : List Item) := empty (xs.map writes).sum 128

theorem scope (n width : Nat) : ScopeCompatible (empty n width) := (ordered _ _).scope

theorem certified (xs : List Item) : ScopeCompatible (plan xs) ∧ PlanWitness (plan xs) :=
  ⟨scope _ _, witness _ _ (by decide)⟩

/-- Open two-word induction (6542a1ec): cg0's FULL success (:1067) must cover all
cg2 sends for this generation. The next send itself relies on cg2's EMPTY wait
(:1891). A physical proof must also account for FULL waiters cg1 (:1379) and MMA
(:810), which are not nodes in this projection. Only the cg0 consequence is used. -/
def FullAfterEmpty (xs : List Item) (isa : IsaLaws) (reports : State → Hop → Prop) :=
  Matched (plan xs) isa reports 0

theorem safe (xs : List Item) (isa : IsaLaws) {reports : State → Hop → Prop}
    (full : FullAfterEmpty xs isa reports) (s : State) (run : OpenRun (plan xs) isa reports s) :
    Safe (plan xs) isa s := by
  apply phaseContract _ isa (certified xs).1 (certified xs).2 s (run.close ?_)
  intro h live
  simp [plan, empty] at live
  rw [live.1]
  exact full

end Gdn

namespace Kda

/-- Only NBDY and decay handoffs on the return paths of *reused* SCALE stages are
needed. The release is the MMA contribution, not the epilogue's earlier payment. -/
def scale (stage n width : Nat) : Plan where
  depth := 2
  stage := stage
  phases := n
  payers := width
  waiters _ := width
  operand g _ := ((stage + 2*g) / 2) % 2
  hops := pairs 0 (n-1) width 1 ++ pairs 1 (n-1) 1 width
  owner a := ⟨0, match a with
    | .issue _ i => i
    | .pass _ w => 128 + w
    -- A distinguished participating lane in warp 13, not the epilogue (warp 15).
    | .send h => if h.channel = 0 then 128 + h.sender else 416
    | .receive h => if h.channel = 0 then 416 else h.receiver
    | .fresh _ => 0⟩
  prior
    | .issue (g+1) i => [.receive ⟨1,g,0,i⟩]
    | .pass (g+1) w => [.pass g w]
    | .send h => if h.channel = 0 then [.pass h.generation h.sender] else
        (List.range width).map fun w => .receive ⟨0,h.generation,w,0⟩
    | _ => []

private def rank : Node → Nat
  | .fresh _ => 0
  | .issue g _ => 6*g
  | .pass g _ => 6*g + 1
  | .send h => 6*h.generation + 2*h.channel + 2
  | .receive h => 6*h.generation + 2*h.channel + 3

private theorem ordered (j n width : Nat) : Ordered (scale j n width) rank where
  localCTA := fun _ => rfl
  transfer := by intros; simp [rank]
  join := by intros; simp [rank]
  prior := by
    intro a b live m
    cases b with
    | fresh | receive => simp [scale] at m
    | issue g i | pass g i =>
      cases g <;> simp [Plan.live, scale] at live m
      subst a
      simp [Plan.live, scale, rank]
      omega
    | send h =>
      simp [Plan.live, scale] at live m
      split at m <;> simp at m
      · subst a
        simp [Plan.live, scale, rank, *]
        omega
      · obtain ⟨w, hw, rfl⟩ := m
        simp [Plan.live, scale, rank, *]
        omega

/-- cg1 W SCALE(n) → NBDY_IN(n) → MMA wait → decay release → cg0 acquire(n+2)
→ I SCALE(n+2). The observer and the next issuer are independently quantified. -/
theorem viaDecay {j n width g w i : Nat} (hw : w < width) :
    Path (scale j n width) (.pass g w) (.issue (g+1) i) := by
  let nbdy : Hop := ⟨0,g,w,0⟩
  let decay : Hop := ⟨1,g,0,i⟩
  let p := scale j n width
  have a : Edge p (.pass g w) (.send nbdy) := .direct (List.mem_cons_self ..)
  have b : Edge p (.send nbdy) (.receive nbdy) := .direct (List.mem_cons_self ..)
  have c : Edge p (.receive nbdy) (.send decay) :=
    .direct (List.mem_map.mpr ⟨w, List.mem_range.mpr hw, rfl⟩)
  have d : Edge p (.send decay) (.receive decay) := .direct (List.mem_cons_self ..)
  have e : Edge p (.receive decay) (.issue (g+1) i) := .direct (List.mem_cons_self ..)
  exact .more (.more (.more (.more (.one a) b) c) d) e

theorem witness (j n width : Nat) (stage : j < 2) (pos : 0 < width) :
    PlanWitness (scale j n width) where
  positive := pos
  inputs := fun a b live m => ((ordered j n width).direct a b live m).1
  dag := (ordered j n width).dag
  parity := by intros; simp [scale]; omega
  balance := fun _ _ => .inl pos
  suffix := by simp [scale]
  lap := fun _ _ _ => ⟨pos, fun _ hw => viaDecay hw⟩
  lower := fun g w live => ⟨w, live.2, .pass g w, List.mem_cons_self .., .inl rfl⟩
  first := by simp [scale]

/-- One instance per physical word. Stage zero takes the odd trailing chunk, if any. -/
def plan (xs : List Item) (j : Fin 2) := scale j (((xs.map Item.chunks).sum + 1 - j.val) / 2) 128

theorem stage_epoch (xs : List Item) (n : Nat) (live : n < (xs.map Item.chunks).sum) :
    let j : Fin 2 := ⟨n % 2, by omega⟩
    (plan xs j).epoch (n / 2) = n ∧ n / 2 < (plan xs j).phases := by
  simp [plan, scale, Plan.epoch]
  omega

theorem live_epoch (xs : List Item) (j : Fin 2) (g : Nat) :
    g < (plan xs j).phases ↔ (plan xs j).epoch g < (xs.map Item.chunks).sum := by
  simp [plan, scale, Plan.epoch]
  omega

theorem scope (j n width : Nat) : ScopeCompatible (scale j n width) := (ordered _ _ _).scope

theorem certified (xs : List Item) (j : Fin 2) :
    ScopeCompatible (plan xs j) ∧ PlanWitness (plan xs j) :=
  ⟨scope _ _ _, witness _ _ _ j.isLt (by decide)⟩

/-- Open return-path obligations: MMA's NBDY_IN success (:2469) covers every cg1
payment after SCALE; cg0's decay EMPTY acquire (:935) covers the MMA release
(:2548), not merely an epilogue payment. Both require the correct lap. -/
structure ReturnPath (xs : List Item) (j : Fin 2) (isa : IsaLaws) (reports : State → Hop → Prop) : Prop where
  nbdyIn : Matched (plan xs j) isa reports 0
  decayEmpty : Matched (plan xs j) isa reports 1

theorem safe (xs : List Item) (j : Fin 2) (isa : IsaLaws) {reports : State → Hop → Prop}
    (path : ReturnPath xs j isa reports) (s : State) (run : OpenRun (plan xs j) isa reports s) :
    Safe (plan xs j) isa s := by
  apply phaseContract _ isa (certified xs j).1 (certified xs j).2 s (run.close ?_)
  intro h live
  simp [plan, scale] at live
  rcases live with live | live
  · rw [live.1]; exact path.nbdyIn
  · rw [live.1]; exact path.decayEmpty

end Kda
end Warpdrive.Phase
