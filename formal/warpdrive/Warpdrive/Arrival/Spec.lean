import Warpdrive.ClusterTargets
import Warpdrive.RolePlacement

/-! One FULL or EMPTY slot, one phase. Inputs are the resolved sending roles, one row
per instance and source CTA after placement, slot binding and the TMA arming predicate.
The host counts a representative owner; the body may dispatch a different owner on
that turn. No raw signals, overrides, named barriers or transaction-byte accounting. -/
namespace Warpdrive.Arrival

inductive Kind | threads | warps | tma | umma | cpasync deriving DecidableEq

/-- Every lane pays, even one that issued no copies before its noinc arrive. -/
def Kind.perThread (k : Kind) : Bool := k == .threads || k == .cpasync

structure Role where
  kind : Kind
  span : RolePlacement.Span

/-- JOIN has the same role twice. For a rotating or exclusive seat, `initial` is the
representative in `Channel.slot_counts`, `payer` the owner of this phase. Such seats
are CTA-local, so owner selection cannot change the destination list. -/
structure Site where
  initial : Role
  payer : Role
  targets : List Nat

def joined (r : Role) (targets : List Nat) : Site := ⟨r, r, targets⟩

/-- `_check_signal_once`, the width/contribution checks for owned epochs, and the
sorted sets of destination ranks in `derive_scope`. One row per arming or committing
CTA on a cross-CTA TMA or UMMA side (not one per CTA whose data lands there). -/
abbrev Role.valid (r : Role) : Prop := 0 < r.span.warps ∧
  (r.kind = .tma ∨ r.kind = .umma → r.span.warps = 1)

structure Admitted (size : Nat) (s : Site) : Prop where
  initial : s.initial.valid
  payer : s.payer.valid
  width : s.initial.span.warps = s.payer.span.warps
  lanes : s.initial.kind.perThread = true ↔ s.payer.kind.perThread = true
  unique : s.targets.Nodup
  inside : ∀ d ∈ s.targets, d < size

/-- `channels.arrivals` and `cluster.derive_scope.counts` before the unused-rank
placeholder. A rank with no participating waiter has no phase to account for. -/
def credits (r : Role) : Nat :=
  let threads := r.span.warps * 32
  match r.kind with
  | .threads | .cpasync => threads
  | .warps => threads / 32
  | .tma | .umma => 1

def programmed (sites : List Site) (d : Nat) : Nat :=
  (sites.map fun s => if d ∈ s.targets then credits s.initial else 0).sum

/-- `_End._arrive`: a UMMA commit pays each selected bit, not one ticket for the
entire mask. Normalize a local commit to a singleton mask. A CpAsync site has only its own CTA as target. Other mechanisms issue
one operation per target (`_thread_arrive`, `_arm_targets`). -/
def commitMask (size : Nat) (targets : List Nat) :=
  ClusterTargets.mask (fun d => targets.contains d) size

def recipients (size : Nat) (s : Site) : List Nat :=
  if s.payer.kind = .umma then (List.range size).filter (commitMask size s.targets).testBit
  else s.targets

/-- One destination entry per unit arrival, not per instruction. Each dispatched
warp issues from all lanes or one elected lane. Lane identity is erased. -/
def emit (r : Role) (destinations : List Nat) : List Nat :=
  let lanes := if r.kind.perThread then List.range 32 else [0]
  (List.range' r.span.first r.span.warps).flatMap fun _ => lanes.flatMap fun _ => destinations

def arrivals (size : Nat) (sites : List Site) : List Nat :=
  sites.flatMap fun s => emit s.payer (recipients size s)

/-- Every target is an in-cluster rank and every rank receives exactly its count.
A zero here denotes no signal, not an instruction to initialize a zero count. -/
def ArrivalContract : Prop := ∀ size sites, (∀ s ∈ sites, Admitted size s) →
  ∀ d, programmed sites d = (arrivals size sites).count d ∧
    (d ∈ arrivals size sites → d < size) ∧
    ∀ s ∈ sites, (commitMask size s.targets).testBit d = true ↔ d ∈ s.targets

end Warpdrive.Arrival
