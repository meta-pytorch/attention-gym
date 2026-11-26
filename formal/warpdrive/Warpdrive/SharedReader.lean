import Warpdrive.Storage
import Warpdrive.TmaPhase

/-! One ring handoff proof for *any* single-lane reader footprint.

A kernel contributes only data: the ordered list of BF16 elements its reader lane
loads from each tile, and whether that lane fences before returning the stage.
The occurrence at list position `k` is a distinct effect, so one element may be
loaded more than once. No user proves anything about barriers or ring wraps.

Read-specific obligations of an extractor, not proved here:
* each load is an ordinary generic-proxy, two-byte `ld.shared` of an aligned BF16 at
  the listed static element of the tile's *own* stage, the same list for every tile;
* one lane executes the true FULL wait, every load, the fence and the EMPTY arrival
  of an iteration, in that program order on every path;
* the fence is a `fence.proxy.async` whose state space covers the loaded bytes.
Everything else (phase matching, publication, return, refill) is the primitive's. -/
namespace Warpdrive.SharedReader

/-- Geometry of the managed ring: `depth` physical stages laid out in bytes, each
filled by one copy of `elements` BF16 values. -/
structure Ring where
  depth : Nat
  layout : StageLayout
  elements : Nat

/-- A nonempty ring whose stages hold a whole tile and do not overlap. -/
structure Ring.Valid (r : Ring) : Prop where
  deep : 0 < r.depth
  nonempty : 0 < r.elements
  payload : 2 * r.elements ≤ r.layout.width
  fits : r.layout.width ≤ r.layout.stride

instance (r : Ring) : Decidable r.Valid :=
  decidable_of_iff (0 < r.depth ∧ 0 < r.elements ∧ 2 * r.elements ≤ r.layout.width ∧
      r.layout.width ≤ r.layout.stride)
    ⟨fun ⟨a, b, c, d⟩ => ⟨a, b, c, d⟩, fun ⟨a, b, c, d⟩ => ⟨a, b, c, d⟩⟩

/-- The two-stage 64 × 64 BF16 ring of the checked TMA primitive. -/
def witnessRing (base : Nat) : Ring := ⟨2, ⟨base, 8192, 8192⟩, 4096⟩

/-- A fill is one effect per destination element; a load names its occurrence. -/
inductive Op where
  | fill (element : Nat) | load (index : Nat)
  deriving DecidableEq

structure Access where
  tile : Nat
  op : Op
  deriving DecidableEq

def Ring.slot (r : Ring) (a : Access) : Nat := a.tile % r.depth
def Ring.generation (r : Ring) (a : Access) : Nat := a.tile / r.depth

def element (loads : List Nat) (a : Access) : Nat := match a.op with
  | .fill i => i | .load k => loads.getD k 0

/-- Every listed load stays inside the tile. This is the only footprint check. -/
def Admissible (r : Ring) (loads : List Nat) : Prop := ∀ i ∈ loads, i < r.elements

instance (r : Ring) (loads : List Nat) : Decidable (Admissible r loads) :=
  inferInstanceAs (Decidable (∀ i ∈ loads, _))

/-- Effects the description accounts for; anything else is not certified. -/
def covers (r : Ring) (loads : List Nat) (a : Access) : Prop := match a.op with
  | .fill i => i < r.elements | .load k => k < loads.length

/-- Physical bytes, relative to the root of `r.layout`. -/
def scalar {P : Type} (r : Ring) (loads : List Nat) (point : Access → P) : Memory Access Nat P where
  point := point
  touches a c := let start := r.layout.base + r.slot a * r.layout.stride + 2 * element loads a
    start ≤ c ∧ c < start + 2
  writes a := match a.op with | .fill _ => True | .load _ => False

section Plan
variable {r : Ring} {loads : List Nat}

private theorem bounded (adm : Admissible r loads) {a : Access} (c : covers r loads a) :
    element loads a < r.elements := by
  rcases a with ⟨t, op⟩
  cases op with
  | fill i => exact c
  | load k =>
    have inList : k < loads.length := c
    have eq : element loads ⟨t, .load k⟩ = loads[k] := by simp [element, List.getD_eq_getElem?_getD, inList]
    rw [eq]; exact adm _ (List.getElem_mem inList)

/-- Aligned in-tile BF16 effects overlap only on one element of one stage. -/
private theorem precise {P} {point : Access → P} (valid : r.Valid) {a b : Access} {c : Nat}
    (ea : element loads a < r.elements) (eb : element loads b < r.elements)
    (ha : (scalar r loads point).touches a c) (hb : (scalar r loads point).touches b c) :
    r.slot a = r.slot b ∧ element loads a = element loads b := by
  have payload := valid.payload
  have fits := valid.fits
  have inStage {x : Access} (ex : element loads x < r.elements)
      (hx : (scalar r loads point).touches x c) : r.layout.contains (r.slot x) c := by
    simp only [scalar] at hx; unfold StageLayout.contains; omega
  have same : r.slot a = r.slot b := by
    rcases Nat.lt_trichotomy (r.slot a) (r.slot b) with lt | eq | gt
    · exact absurd (inStage eb hb) (r.layout.apart fits lt (inStage ea ha))
    · exact eq
    · exact absurd (inStage ea ha) (r.layout.apart fits gt (inStage eb hb))
  simp only [scalar, same] at ha hb
  exact ⟨same, by omega⟩

private theorem sameTile {d a b : Nat} (s : a % d = b % d) (g : a / d = b / d) : a = b := by
  rw [← Nat.div_add_mod a d, ← Nat.div_add_mod b d, s, g]

/-- Producer and consumer leases alternate on a stage: fill of generation `g`,
then every load of that tile, then the next fill. -/
def Ring.lease (r : Ring) (a : Access) : Nat :=
  2 * r.generation a + match a.op with | .fill _ => 0 | .load _ => 1

private theorem leaseOK {P} (point : Access → P) (valid : r.Valid) (adm : Admissible r loads)
    (uses : Access → Prop) (cov : ∀ a, uses a → covers r loads a) (stage idx : Nat) :
    Lease (scalar r loads point) (fun e => (uses e ∧ r.slot e = stage) ∧ r.lease e = idx) := by
  by_cases even : idx % 2 = 0
  · right
    intro a b c ⟨⟨ua, sa⟩, la⟩ ⟨⟨ub, sb⟩, lb⟩ ac bc
    have cell := (precise valid (bounded adm (cov a ua)) (bounded adm (cov b ub)) ac bc).2
    rcases a with ⟨ta, opa⟩; rcases b with ⟨tb, opb⟩
    cases opa <;> cases opb <;> simp only [Ring.lease, Ring.generation, Ring.slot, element] at * <;>
      first
      | omega
      | (have tile : ta = tb := sameTile (sa.trans sb.symm) (by omega)
         subst tile; subst cell; rfl)
  · left
    rintro ⟨_, op⟩ ⟨_, la⟩
    cases op <;> simp_all [Ring.lease, scalar] <;> omega

/-- Generalises `TmaToy.payloadSafe` to any ring depth and any load list. The
stages are separated by the layout; each stage inherits the shared ring result
from sound handoffs. No pair enumeration and no per-kernel ordering argument. -/
theorem planSafe {P} (valid : r.Valid) (adm : Admissible r loads) (o : Order P) (point : Access → P)
    (uses : Access → Prop) (cov : ∀ a, uses a → covers r loads a)
    (edges : ∀ stage, Handoffs (scalar r loads point) o (fun e => uses e ∧ r.slot e = stage))
    (matchEpoch : ∀ stage e, (edges stage).epoch e = r.lease e) :
    RaceFree (scalar r loads point) o uses := by
  intro a b ha hb ne shared wr
  obtain ⟨c, ac, bc⟩ := shared
  have same := (precise valid (bounded adm (cov a ha)) (bounded adm (cov b hb)) ac bc).1
  have stageSafe : RaceFree (scalar r loads point) o (fun e => uses e ∧ r.slot e = r.slot a) := by
    apply Slot.raceFree
    refine { toHandoffs := edges (r.slot a), lease := ?_ }
    simpa only [matchEpoch] using leaseOK point valid adm uses cov (r.slot a)
  exact stageSafe a b ⟨ha, rfl⟩ ⟨hb, same.symm⟩ ne ⟨c, ac, bc⟩ wr

end Plan

/-! ### Ordering certificates

Positive paths in an instruction-specific calculus for one physical stage, as in
`TmaOrder`, with the reader's two fixed sites replaced by `K` load occurrences. -/

inductive Site where
  | issue | write | complete | fullWait | load (index : Nat) | fence | arrive | emptyWait
  deriving DecidableEq

structure Node where
  generation : Nat
  site : Site
  deriving DecidableEq

/-- Reader-lane program point after `p` loads of the tile: its true FULL wait,
or load occurrence `p - 1`. -/
def Site.after : Nat → Site
  | 0 => .fullWait
  | p + 1 => .load p

/-- Premise names for one lap. The reading lane owns its FULL wait, all `K` loads,
the fence and its arrival; a lane with no loads still returns. EMPTY wait is the
issuer of the next transfer. Initial EMPTY credit is not a payload edge. -/
inductive Step (K : Nat) (fenced : Bool) : Node → Node → Prop where
  | issueWrite g : Step K fenced ⟨g,.issue⟩ ⟨g,.write⟩
  | writeComplete g : Step K fenced ⟨g,.write⟩ ⟨g,.complete⟩
  | observeFull g : Step K fenced ⟨g,.complete⟩ ⟨g,.fullWait⟩
  | next g p : p < K → Step K fenced ⟨g,.after p⟩ ⟨g,.after (p+1)⟩
  | leave g : Step K fenced ⟨g,.after K⟩ ⟨g,.arrive⟩
  | fences g : fenced = true → Step K fenced ⟨g,.after K⟩ ⟨g,.fence⟩
  | fencedArrive g : fenced = true → Step K fenced ⟨g,.fence⟩ ⟨g,.arrive⟩
  | observeEmpty g : Step K fenced ⟨g,.arrive⟩ ⟨g+1,.emptyWait⟩
  | refill g : Step K fenced ⟨g+1,.emptyWait⟩ ⟨g+1,.issue⟩

abbrev Path (K : Nat) (fenced : Bool) := Relation.TransGen (Step K fenced)

section Calculus
variable {K : Nat} {f : Bool}

private theorem publish (g : Nat) : Path K f ⟨g,.write⟩ ⟨g,.fullWait⟩ :=
  .tail (.single (.writeComplete g)) (.observeFull g)

private theorem enter (g : Nat) {p : Nat} (pos : 0 < p) (le : p ≤ K) :
    Path K f ⟨g,.fullWait⟩ ⟨g,.after p⟩ := by
  induction p with
  | zero => omega
  | succ p ih =>
    by_cases first : p = 0
    · subst first; exact .single (.next g 0 le)
    · exact .tail (ih (by omega) (by omega)) (.next g p le)

/-- Every remaining load lies between a program point and the lane's exit. -/
private theorem exit (g : Nat) {x : Node} (last : Step K f ⟨g,.after K⟩ x) {p : Nat} (le : p ≤ K) :
    Path K f ⟨g,.after p⟩ x := by
  have all : ∀ n p, K - p = n → p ≤ K → Path K f ⟨g,.after p⟩ x := by
    intro n
    induction n with
    | zero => intro p eq le; obtain rfl : p = K := by omega
              exact .single last
    | succ n ih => intro p eq le
                   exact (Relation.TransGen.single (.next g p (by omega))).trans
                     (ih (p+1) (by omega) (by omega))
  exact all _ p rfl le

private theorem recycle (g : Nat) : Path K f ⟨g,.arrive⟩ ⟨g+1,.write⟩ :=
  .tail (.tail (.single (.observeEmpty g)) (.refill g)) (.issueWrite (g+1))

private theorem handBack (g : Nat) : Path K f ⟨g,.fullWait⟩ ⟨g+1,.write⟩ :=
  (exit g (.leave g) (Nat.zero_le K)).trans (recycle g)

private theorem advance {a : Node} {i j : Nat} (h : Path K f a ⟨i,.write⟩) (le : i ≤ j) :
    Path K f a ⟨j,.write⟩ := by
  induction le with
  | refl => exact h
  | step _ ih => exact ih.trans ((publish _).trans (handBack _))

/-- Deliberately no transitivity constructor; see `TmaOrder.CertificateOn`. The
first case is same proxy and address in one CTA. The second carries the producing
copy's own completion observation. The third needs the reading lane's
generic→async fence on the path. Only the third depends on the reader's fence. -/
inductive CertificateOn (f : Bool) (path : Node → Node → Prop) : Node → Node → Prop where
  | sameProxy {g h} : path ⟨g,.write⟩ ⟨g,.fullWait⟩ → path ⟨g,.fullWait⟩ ⟨h,.write⟩ →
      CertificateOn f path ⟨g,.write⟩ ⟨h,.write⟩
  | published {g h k} : path ⟨g,.write⟩ ⟨g,.fullWait⟩ → path ⟨g,.fullWait⟩ ⟨h,.load k⟩ →
      CertificateOn f path ⟨g,.write⟩ ⟨h,.load k⟩
  | returned {g h k} : f = true → path ⟨g,.load k⟩ ⟨g,.fence⟩ → path ⟨g,.fence⟩ ⟨h,.write⟩ →
      CertificateOn f path ⟨g,.load k⟩ ⟨h,.write⟩

abbrev Certificate (K : Nat) (f : Bool) := CertificateOn f (Path K f)

/-- Transfer a syntactic certificate to the paths supported by a given prefix,
working backwards from the observed endpoint. No progress assumption. -/
theorem CertificateOn.realize {source target : Node → Node → Prop} {occurs : Node → Prop}
    (lift : ∀ {a b}, source a b → occurs b → occurs a ∧ target a b)
    {a b} (c : CertificateOn f source a b) (hb : occurs b) : CertificateOn f target a b := by
  cases c with
  | sameProxy p q =>
    obtain ⟨middle, last⟩ := lift q hb
    exact .sameProxy (lift p middle).2 last
  | published p q =>
    obtain ⟨middle, last⟩ := lift q hb
    exact .published (lift p middle).2 last
  | returned fence p q =>
    obtain ⟨middle, last⟩ := lift q hb
    exact .returned fence (lift p middle).2 last

/-- Fill versus refill, any number of laps apart. -/
theorem writesOrdered {g h : Nat} (lt : g < h) : Certificate K f ⟨g,.write⟩ ⟨h,.write⟩ :=
  .sameProxy (publish g) (advance (handBack g) lt)

/-- Fill versus any load occurrence of the same or a later generation. -/
theorem readPublished {g h k : Nat} (le : g ≤ h) (listed : k < K) :
    Certificate K f ⟨g,.write⟩ ⟨h,.load k⟩ := by
  refine .published (publish g) ?_
  rcases Nat.eq_or_lt_of_le le with rfl | lt
  · exact enter g (Nat.succ_pos k) listed
  · exact ((advance (handBack g) lt).trans (publish h)).trans (enter h (Nat.succ_pos k) listed)

/-- Any load occurrence versus a later refill, through the reading lane's fence. -/
theorem readReturned {g h k : Nat} (lt : g < h) (listed : k < K) :
    Certificate K true ⟨g,.load k⟩ ⟨h,.write⟩ :=
  .returned rfl (exit g (.fences g rfl) listed)
    (advance ((Relation.TransGen.single (.fencedArrive g rfl)).trans (recycle g)) lt)

/-- This rejection is a missing *certificate*, not a hardware counterexecution. -/
theorem missingFence (g h k : Nat) : ¬ Certificate K false ⟨g,.load k⟩ ⟨h,.write⟩ := by
  intro c
  cases c with | returned no => cases no

/-- Position of a site within one lap of its stage. -/
def rank (K : Nat) : Site → Nat
  | .emptyWait => 0 | .issue => 1 | .write => 2 | .complete => 3 | .fullWait => 4
  | .load k => 5 + k | .fence => 5 + K | .arrive => 6 + K

/-- Generation first, then position in the lap. Paths only move forward. -/
def Earlier (K : Nat) (a b : Node) : Prop :=
  a.generation < b.generation ∨ (a.generation = b.generation ∧ rank K a.site < rank K b.site)

private theorem rank_after (p : Nat) : rank K (.after p) = 4 + p := by
  cases p <;> simp [Site.after, rank]; omega

theorem Path.earlier {a b : Node} (p : Path K f a b) : Earlier K a b := by
  have one {x y} (st : Step K f x y) : Earlier K x y := by
    cases st <;> simp only [Earlier, rank_after] <;> simp [rank] <;> omega
  induction p with
  | single e => exact one e
  | tail _ e ih => have := one e; unfold Earlier at *; omega

/-- Without the fence, a load and the next refill of its stage have no
certificate in either direction: the model cannot order the pair at all. -/
theorem unfencedUnordered {g h k : Nat} (lt : g < h) :
    ¬ Certificate K false ⟨g,.load k⟩ ⟨h,.write⟩ ∧ ¬ Certificate K false ⟨h,.write⟩ ⟨g,.load k⟩ := by
  refine ⟨missingFence g h k, fun c => ?_⟩
  cases c with
  | published _ q => have := q.earlier; simp [Earlier] at this; omega

end Calculus

/-! ### Every described conflict has a certificate -/

def Ring.node (r : Ring) (a : Access) : Node :=
  ⟨r.generation a, match a.op with | .fill _ => .write | .load k => .load k⟩

/-- One common physical element of one physical stage, and an endpoint-specific
certificate. No order is inferred between different stages. -/
def Certified (r : Ring) (loads : List Nat) (fenced : Bool) (a b : Access) : Prop :=
  r.slot a = r.slot b ∧ element loads a = element loads b ∧
    Certificate loads.length fenced (r.node a) (r.node b)

section Prefix
variable {r : Ring} {loads : List Nat}

private def clock (r : Ring) (a : Access) : Nat := 3 * r.lease a + 1
private def ltOrder : Order Nat := ⟨(· < ·), Nat.lt_trans, Nat.lt_irrefl⟩

/-- Abstract bookends built from lease indices, as in `TmaPayload`. This order is
only a plan; it becomes meaningful for a pair through the certificate below. -/
private def handoffs (r : Ring) (loads : List Nat) (tiles stage : Nat) :
    Handoffs (scalar r loads (clock r)) ltOrder
      (fun e => (covers r loads e ∧ e.tile < tiles) ∧ r.slot e = stage) where
  count := 2 * tiles
  epoch := r.lease
  opened i := 3 * i
  closed i := 3 * i + 2
  bounded := by
    rintro ⟨t, op⟩ ⟨⟨_, bound⟩, _⟩
    have := Nat.div_le_self t r.depth
    cases op <;> simp only [Ring.lease, Ring.generation] at * <;> omega
  starts _ _ := by simp [scalar, ltOrder, clock]
  ends _ _ _ := by simp [scalar, ltOrder, clock]
  span _ _ := by simp [ltOrder]
  handoff _ _ := by simp [ltOrder]; omega

private theorem certify (valid : r.Valid) (adm : Admissible r loads) {a b : Access} {c : Nat}
    (ca : covers r loads a) (cb : covers r loads b)
    (ha : (scalar r loads (clock r)).touches a c) (hb : (scalar r loads (clock r)).touches b c)
    (wr : (scalar r loads (clock r)).writes a ∨ (scalar r loads (clock r)).writes b)
    (lt : clock r a < clock r b) : Certified r loads true a b := by
  obtain ⟨stage, cell⟩ := precise valid (bounded adm ca) (bounded adm cb) ha hb
  refine ⟨stage, cell, ?_⟩
  rcases a with ⟨ta, opa⟩; rcases b with ⟨tb, opb⟩
  cases opa <;> cases opb <;> simp only [clock, Ring.lease, Ring.generation, scalar] at lt wr
  · exact writesOrdered (by simp only [Ring.node, Ring.generation]; omega)
  · exact readPublished (by simp only [Ring.node, Ring.generation]; omega) cb
  · exact readReturned (by simp only [Ring.node, Ring.generation]; omega) ca
  · exact absurd wr (by simp)

/-- All three payload orders for every described effect in any tile, at any ring
depth and across any number of wraps. The paths are syntactic: to interpret them,
locate the predecessors of each executed endpoint (`certified` below). -/
theorem certifiedPrefix (valid : r.Valid) (adm : Admissible r loads) :
    OrderedConflicts (scalar r loads id) (Certified r loads true) (covers r loads) := by
  intro a b ha hb ne shared wr
  obtain ⟨c, ac, bc⟩ := shared
  let tiles := max a.tile b.tile + 1
  have planned := planSafe valid adm ltOrder (clock r) (fun e => covers r loads e ∧ e.tile < tiles)
    (fun _ h => h.1) (handoffs r loads tiles) (fun _ _ => rfl)
  exact (planned a b ⟨ha, by dsimp only [tiles]; omega⟩ ⟨hb, by dsimp only [tiles]; omega⟩ ne ⟨c, ac, bc⟩ wr).imp
    (certify valid adm ha hb ac bc wr) (certify valid adm hb ha bc ac wr.symm)

/-- An unfenced reader is rejected for *every* nonempty load list: its first tile's
load and the first refill of that stage cannot be ordered by this proof route. -/
theorem unfencedRejected (valid : r.Valid) (adm : Admissible r loads) (some : loads ≠ []) : ¬ OrderedConflicts (scalar r loads id) (Certified r loads false) (covers r loads) := by
  intro safe
  have listed : 0 < loads.length := List.length_pos_iff.mpr some
  let load : Access := ⟨0, .load 0⟩
  let refill : Access := ⟨r.depth, .fill (element loads load)⟩
  have inTile : covers r loads refill := bounded adm (a := load) listed
  have gens : r.generation load < r.generation refill := by
    simp [load, refill, Ring.generation, Nat.div_self valid.deep]
  have overlap : ∃ c, (scalar r loads id).touches load c ∧ (scalar r loads id).touches refill c :=
    ⟨r.layout.base + 2 * element loads load, by simp [scalar, Ring.slot, load, refill, element]⟩
  have none := unfencedUnordered (K := loads.length) (k := 0) gens
  rcases safe load refill listed inTile (by simp [load, refill]) overlap (Or.inr trivial) with p | p
  · exact none.1 p.2.2
  · exact none.2 p.2.2

end Prefix

/-! ### What a checker consumes -/

/-- The whole per-kernel input: BF16 element indices in the reading lane's program
order (duplicates allowed), and whether that lane fences before its EMPTY arrival. -/
structure Reader where
  loads : List Nat
  fenced : Bool

inductive Report where
  | conditional | missingFence | outsideTile | badRing
  deriving DecidableEq, Repr

/-- Fail closed. An unfenced reader is refused even with no loads to protect. -/
def assess (r : Ring) (rd : Reader) : Report :=
  if ¬ r.Valid then .badRing
  else if ¬ Admissible r rd.loads then .outsideTile
  else if rd.fenced then .conditional else .missingFence

theorem conditional_iff {r : Ring} {rd : Reader} :
    assess r rd = .conditional ↔ r.Valid ∧ Admissible r rd.loads ∧ rd.fenced = true := by
  unfold assess
  by_cases valid : r.Valid <;> by_cases adm : Admissible r rd.loads <;> cases rd.fenced <;> simp [valid, adm]

theorem missingFence_iff {r : Ring} {rd : Reader} :
    assess r rd = .missingFence ↔ r.Valid ∧ Admissible r rd.loads ∧ rd.fenced = false := by
  unfold assess
  by_cases valid : r.Valid <;> by_cases adm : Admissible r rd.loads <;> cases rd.fenced <;> simp [valid, adm]

/-- The reusable result: an accepted description needs no further proof. -/
theorem checked {r : Ring} {rd : Reader} (ok : assess r rd = .conditional) :
    OrderedConflicts (scalar r rd.loads id) (Certified r rd.loads true) (covers r rd.loads) :=
  have ⟨valid, adm, _⟩ := conditional_iff.mp ok
  certifiedPrefix valid adm

/-- A refused description with at least one load really lacks a certificate. -/
theorem refused {r : Ring} {rd : Reader} (no : assess r rd = .missingFence) (some : rd.loads ≠ []) :
    ¬ OrderedConflicts (scalar r rd.loads id) (Certified r rd.loads rd.fenced) (covers r rd.loads) := by
  obtain ⟨valid, adm, open_⟩ := missingFence_iff.mp no
  rw [open_]; exact unfencedRejected valid adm some

/-- The existing fixture's two loads, a different single halfword, and a repeat. -/
example : assess (witnessRing 128) ⟨[0, 4095], true⟩ = .conditional ∧
    assess (witnessRing 128) ⟨[1093], true⟩ = .conditional ∧
    assess (witnessRing 128) ⟨[7, 7, 1093, 7], true⟩ = .conditional ∧
    assess (witnessRing 128) ⟨[1093], false⟩ = .missingFence ∧
    assess (witnessRing 128) ⟨[0, 4096], true⟩ = .outsideTile ∧
    assess ⟨0, ⟨0, 8192, 8192⟩, 4096⟩ ⟨[0], true⟩ = .badRing ∧
    assess ⟨2, ⟨0, 4, 8⟩, 4⟩ ⟨[0], true⟩ = .badRing := by decide

end Warpdrive.SharedReader
